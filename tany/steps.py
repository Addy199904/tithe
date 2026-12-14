"""The steps from a model folder to a .tithe file. Every step saves its result, so an interrupted run continues where it stopped."""
import gc
import json
import os
import re
import time
import zlib

import numpy as np
import torch

from . import ROOT, card, core, measure, samples, table, words
from .codec import pack
from .hf import Files, Model, Unsupported

SAME = 1e-3                  # settings this close give the same file size, so coded layers can be reused


def real(loss):
    """The forecast treats every matrix on its own. Together the errors do more damage: this is the distance to expect on new texts before
    tuning, fitted to Qwen2.5-Coder 1.5B compressed 4.5 and 7 times (tests/sizes.py)."""
    return 4.64 * loss ** 1.139


def expert(name):
    """The number of the expert a matrix belongs to, or None."""
    m = re.search(r"\.experts\.(\d+)\.", name)
    return int(m.group(1)) if m else None


def stays(name, experts):
    """Is this matrix still part of the model when only these experts are left (None: all)?"""
    return experts is None or expert(name) is None or expert(name) in experts


class Step:
    """Progress lines with the time."""

    def __init__(self, say=print):
        self.t0, self.out = time.time(), say

    def __call__(self, s):
        t = int(time.time() - self.t0)
        self.out(f"[{t // 60:3d}:{t % 60:02d}] {s}", flush=True)


def crc(x):
    """Short fingerprint of text, bytes or a tensor."""
    return f"{zlib.crc32(x.encode('utf-8') if isinstance(x, str) else x if isinstance(x, bytes) else x.contiguous().numpy().tobytes()):08x}"


class Job:
    """One model with one profile. Everything in between is kept in the work folder."""

    def __init__(self, model, profile="english-code", code=None, trim=True, protect=None, say=print):
        self.model, self.prof, self.code, self.trim = os.path.abspath(model), samples.profile(profile), code, trim
        for f in ("config.json", "tokenizer.json"):
            if not os.path.exists(os.path.join(self.model, f)):
                raise Unsupported(f"{self.model} is not a complete Hugging Face model folder: {f} is missing.")
        if code and not os.path.isdir(code):
            raise ValueError(f"There is no folder {code}.")
        folder = os.path.abspath(code) if code else ""
        tag = os.path.basename(self.model) + "." + os.path.basename(profile).replace(".json", "") + (f".{re.sub(r'[^0-9A-Za-z]+', '-', os.path.basename(folder))}-{crc(folder.lower())[:4]}" if code else "") + ("" if trim else ".allwords")
        self.dir = os.path.join(ROOT, "work", tag)
        os.makedirs(self.dir, exist_ok=True)
        self.say = Step(say)
        self.fingerprint()
        card.limit()
        self.tok, self.small = words.load_tok(self.model), samples.small_files(self.model)
        self.chat = samples.Chat(self.small, self.tok)
        self.protect = [os.path.join(ROOT, "profiles", "protect.txt")] + ([protect] if protect else [])
        self._own, self.amount = None, 1.0               # amount: share of the usual sample text, for quick trials
        self.remove = 0.0                                # mixture of experts: share of the experts left out in every layer

    def fingerprint(self):
        """The work folder must belong to exactly this model."""
        now = dict(model=crc(open(os.path.join(self.model, "config.json"), "rb").read()) + f"-{Files(self.model).total}", profile=crc(json.dumps(self.prof, sort_keys=True)))
        old = json.load(open(self.path("model.json"))) if self.have("model.json") else now
        if old["model"] != now["model"]:
            raise ValueError(f"{self.dir} belongs to another model with the same folder name. Rename the model folder, or delete that work folder.")
        if old["profile"] != now["profile"]:
            self.say(f"The profile was changed, but the sample texts are still the old ones. To make new ones, save the profile under a new name or delete {self.dir}.")
        json.dump(old, open(self.path("model.json"), "w"))

    def path(self, name):
        return os.path.join(self.dir, name)

    def have(self, name):
        return os.path.exists(self.path(name))

    def save(self, x, name):
        torch.save(x, self.path(name) + ".part")
        os.replace(self.path(name) + ".part", self.path(name))
        return x

    def load(self, name, **k):
        return torch.load(self.path(name), weights_only=False, **k)

    def own(self):
        """The user's source files, for a folder profile."""
        if self._own is None:
            self._own = words.files(words.walk(self.code), 30) if self.code else []
            if self.code and not self._own:
                raise ValueError(f"I found no text or source files in {self.code}.")
        return self._own

    # ------------------------------------------------------------ 1. conversations
    def sample(self, n_chat=950, n_code=900):
        """The original model answers the prompts of the profile."""
        if self.have("talks.pt"):
            return self.load("talks.pt")
        M = Model(self.model)
        M.check()
        ps = samples.prompts(self.prof, round(n_chat * self.amount), round(n_code * self.amount), self.own())
        ids = [self.chat.ids(m) for _, m, _ in ps]
        use = [i for i, x in enumerate(ids) if len(x) <= 480]
        bits = M.fits()
        if not bits:
            self.say("the original is too large for this card, so conversations written by people are used instead of its own answers")
            return self.save(self.human(ps), "talks.pt")
        if bits == 8:
            self.say("the original does not fit the card in 16 bits, so it writes its answers with 8-bit weights")
        w, out = samples.Writer(M.whole(bits), M.cfg, self.chat), []
        for kinds, new, seed in (((samples.CHAT,), 384, 1), ((samples.CODE, samples.OWN), 480, 2)):
            ix = [i for i in use if ps[i][0] in kinds]
            part = f"answers{seed}.pt"
            done, t = self.load(part) if self.have(part) else {}, time.time()
            for done in w.many([ids[i] for i in ix], new, seed, say=self.say, done=done):
                if time.time() - t > 60:
                    self.save(done, part)
                    t = time.time()
            self.save(done, part)
            out += [(ps[i][0], ps[i][2], done[j], len(ids[i])) for j, i in enumerate(ix)]
        self.save(out, "talks.pt")
        for seed in (1, 2):
            os.remove(self.path(f"answers{seed}.pt"))
        return out

    def human(self, ps):
        """Conversations and programming answers written by people, in the model's format."""
        out, stop = [], self.tok.decode([min(self.chat.stop)], skip_special_tokens=False) if self.chat.stop else ""
        talks = [(samples.CHAT, t) for t in samples.threads() if len(t) > 1]
        for s, t in words.pile(400, 10000):
            if s == "StackExchange" and t.startswith("Q:") and "A:" in t:
                q, a = t[2:].split("A:", 1)
                talks.append((samples.CODE, [dict(role="user", content=q.strip()), dict(role="assistant", content=a.strip())]))
        for k, t in talks:
            t = t[:-1] if t[-1]["role"] == "user" else t
            p = self.chat.ids(t[:-1])
            x = p + self.tok.encode(t[-1]["content"] + stop, add_special_tokens=False).ids
            if len(p) <= 700:
                out.append((k, t[0]["content"], x[:1400], len(p)))
        return out

    # ------------------------------------------------------------ 2. words and sample texts
    def prepare(self):
        """Which words stay, and the texts everything else learns from and is tested on."""
        must = words.read_protect(*self.protect)
        key = crc(f"{words.RULES} {' '.join(must)}")
        if self.have("text.pt"):
            t = self.load("text.pt")
            return t if t["report"] is None or t["must"] == key else self.choose_again(t, must, key)
        self.own()
        talks = self.sample()
        W = words.Words(self.tok)
        self.say("counting words")
        fn = os.path.join(ROOT, "work", f"counts-{zlib.crc32(open(os.path.join(self.model, 'tokenizer.json'), 'rb').read()):08x}.npz")      # the same for all models with this word list
        if self.code or not os.path.exists(fn):
            counts = {k: W.count(v) for k, v in words.corpora(self.code).items()}
            if not self.code:
                np.savez_compressed(fn, **counts)
        else:
            counts = dict(np.load(fn))
        counts["talks"] = np.bincount(np.concatenate([x for _, _, x, _ in talks]), minlength=W.n)[:W.n]
        M = Model(self.model)
        V = M.emb.weight.shape[0]
        keep, report, lang = np.arange(min(W.n, V)), None, None
        if self.trim and self.prof.get("words") and W.can_trim:
            keep, report, lang = words.choose(W, counts, lambda i: M.emb.weight[torch.as_tensor(i, device="cuda")].float(), must)
            keep = keep[keep < V]
        t = samples.build(talks, self.prof, words.Words(self.tok, keep), self.chat, round(660 * self.amount), max(8, round(80 * self.amount)), self.own())
        return self.save(dict(keep=torch.from_numpy(keep), report=report, counts=counts, lang=lang, must=key, V=V, **t), "text.pt")

    def choose_again(self, t, must, key):
        """The protect list or the rules have changed. The sample texts stay, and so does every word in them."""
        self.say("the protect list or the rules have changed, so the words are chosen again")
        used = np.unique(np.concatenate([t[k]["ids"].numpy().ravel() for k in ("fit", "test")]))
        keep, report, _ = words.choose(words.Words(self.tok), t["counts"], None, must, t["lang"], used)
        return self.save(dict(t, keep=torch.from_numpy(keep[keep < t["V"]]), report=report, must=key), "text.pt")

    # ------------------------------------------------------------ 3. statistics
    def special(self):
        return torch.tensor(sorted(self.tok.get_added_tokens_decoder()) or [-1])

    def measure(self, n=128):
        """Sensitivity of every output and statistics of every input."""
        n = max(16, round(n * self.amount))
        if self.have("teacher.pt"):
            return self.load("sensitivity.pt")
        f = self.prepare()["fit"]
        M = Model(self.model)
        if not self.have("sensitivity.pt"):
            g, ix = torch.Generator().manual_seed(1), []
            for k in range(4):
                i = torch.nonzero((f["kind"] == k) & ~f["held"])[:, 0]
                ix.append(i[torch.randperm(len(i), generator=g)[:round(n * len(i) / int((~f["held"]).sum()))]])
            ix = torch.cat(ix)
            ix = ix[torch.randperm(len(ix), generator=g)]
            self.save(measure.outputs(M, f["ids"][ix], f["mask"][ix], self.special(), say=self.say), "sensitivity.pt")
        S = self.load("sensitivity.pt")
        te = measure.inputs(M, f["ids"], f["mask"], f["held"], self.special(), S, self.path("stats"), say=self.say)
        self.save(S, "sensitivity.pt")
        self.save(te, "teacher.pt")
        return S

    # ------------------------------------------------------------ 4. forecast
    def tables(self, M, S):
        """Coders for the word table, and for a separate output table if the model has one."""
        t = self.prepare()
        V = M.emb.weight.shape[0]
        f = table.usage(self.prof, t["counts"], t["fit"], self.load("teacher.pt"), t["keep"], self.special().tolist(), V)
        away = M.emb.weight.device.type == "cpu"                # a 7B's tables wait in RAM; start() runs the stubbed model, head included
        if away:
            M.tables_to(M.device)
        h, _ = M.start(t["fit"]["ids"][:1].long())
        e = M.emb.weight[t["fit"]["ids"][0].long().cuda()].float()
        if away:
            M.tables_to("cpu")
        scale = ((h[0].float() * e).sum() / e.pow(2).sum()).item()             # some models multiply the table by a constant
        if (h[0].float() - scale * e).norm() > .02 * h.float().norm():
            raise Unsupported("This model does more with its word table than scaling it, which is not supported yet.")
        src = [M.emb.weight, M.head.weight] if not M.tied else [M.emb.weight]
        return [table.Coder(lambda i, w=w: w[i.to(w.device)].cuda(), t["keep"], r) for w, r in zip(src, table.metrics(S, f, scale, M.tied))]

    def kept(self, S, remove=None):
        """Experts that stay, per layer: those with the highest REAP scores, the same number in every layer (Lasby et al. 2025).
        None: not a mixture of experts, or none removed."""
        remove = self.remove if remove is None else remove
        if not S.get("moe") or not remove:
            return None
        out = []
        for x in S["moe"]:
            if x is None:                   # a layer without experts
                out.append(None)
                continue
            E = len(x["reap"])
            n = max(x["per_word"] or 1, E - round(remove * E))
            out.append(sorted(x["reap"].argsort(descending=True)[:n].tolist()))
        return out

    def rest(self, M, S):
        """Weights that stay as they are: norms, biases and other small tensors. {name: shape}."""
        coded = {f"{M.lname}.{l}.{n}.weight" for l in range(M.NL) for q in S["layers"][l] for n in q["names"]}
        tab = {id(M.emb.weight)} | ({id(M.head.weight)} if M.head is not None else set())
        return {k: p.shape for k, p in M.m.named_parameters() if k not in coded and id(p) not in tab}

    def plan(self):
        """Size and expected loss for many settings, without compressing anything yet except two layers as a check."""
        p, key = json.load(open(self.path("plan.json"))) if self.have("plan.json") else {}, crc(self.prepare()["keep"])
        if p.get("words") == key:
            return self.without(p)
        S, M = self.measure(), Model(self.model)
        if M.big_tables:                          # 7B: the layers need the card; the table coders fetch their rows from RAM
            M.tables_to("cpu")
        lams = [1e-14 * 2 ** (i / 2) for i in range(50)]
        self.say("forecasting the size")
        tab = sum(torch.tensor(c.forecast(lams), dtype=torch.double) for c in self.tables(M, S))
        rest = sum(torch.Size(s).numel() for s in self.rest(M, S).values()) * 2 + os.path.getsize(os.path.join(self.model, "tokenizer.json")) * .25
        if "layers" not in p:                     # they do not depend on the word list
            lay, ex = [], []                  # per setting: bits of the integers, loss, bits of the side information
            for l in range(M.NL):
                L, t, e = M.load(l), torch.zeros(len(lams), 3, dtype=torch.double), {}
                for k, q in enumerate(S["layers"][l]):
                    f = torch.tensor(core.Group(L, q, S, self.path(f"stats/h{l}_{k}.pt"), shape=False).forecast(S, lams), dtype=torch.double)
                    t += f
                    if (n := expert(q["names"][0])) is not None:            # each expert on its own, so that removing some needs no new forecast
                        e[n] = e.get(n, 0) + f
                M.drop(l)
                lay.append(t)
                ex.append(e)
            i = min(range(len(lams)), key=lambda i: abs((sum(lay)[i, 0] + sum(lay)[i, 2] + tab[i, 0]).item() / 8 + rest - M.files.base / 5.5))
            some = {M.NL // 4, M.NL * 3 // 4}
            real, est = [x for l in some for x in self.layer(M, S, l, lams[i], keep=False)], sum(lay[l][i] for l in some)
            p["side"] = 8 * sum(pack.nbytes(pk) - pk["words"].nbytes for pk, _ in real) / est[2].item()        # only shown: the side information is counted, not fitted
            p["check"] = [8 * sum(pk["words"].nbytes for pk, _ in real) / est[0].item(), sum(s["loss"] for _, s in real) / est[1].item()]
            cal = lambda t: torch.stack([t[:, 0] * p["check"][0] + t[:, 2], t[:, 1] * p["check"][1]], 1).tolist()
            p["layers"] = cal(sum(lay))
            if M.moe:
                p["experts"] = [{str(n): cal(v) for n, v in e.items()} for e in ex]
                p["row"] = 2 * M.cfg.hidden_size              # bytes of one router row
            text = sum(M.files.nbytes(k) for u, v in M.unit.items() if u is not None for k in v)
            p.update(original=M.files.total, base=M.files.base, text=text, other=M.files.base - text)
        p["rows"] = [dict(lam=x, bytes=(a[0] + b[0]) / 8 + rest, loss=a[1] + b[1], words=b[0] / 8) for x, a, b in zip(lams, p["layers"], tab.tolist())]
        p["words"] = key
        json.dump(p, open(self.path("plan.json"), "w"), indent=1)
        return self.without(p)

    def without(self, p):
        """The plan with the removed experts taken out: their matrices and router rows. The loss column then lacks what removing them
        costs, which no forecast knows; only a test can tell."""
        keep = self.kept(self.measure()) if p.get("experts") and self.remove else None
        if not keep:
            return p
        drop, rows = np.zeros((len(p["rows"]), 2)), 0
        for k, e in zip(keep, p["experts"]):
            for n, v in e.items():
                if k is not None and int(n) not in k:
                    drop, rows = drop + np.array(v), rows + 1
        return dict(p, removed=rows, rows=[dict(r, bytes=r["bytes"] - d[0] / 8 - rows * p["row"], loss=r["loss"] - d[1]) for r, d in zip(p["rows"], drop)])

    def pick(self, times):
        """The setting that makes the file so many times smaller."""
        r = self.plan()
        want = np.log(r["base"] / times)
        b = np.log([x["bytes"] for x in r["rows"]])
        if not b.min() < want < b.max():
            raise ValueError(f"This model can be made {r['base'] / np.exp(b.max()):.1f} to {r['base'] / np.exp(b.min()):.0f} times smaller, not {times:g} times.")
        at = lambda k: float(np.exp(np.interp(-want, -b, np.log([x[k] for x in r["rows"]]))))
        return dict(lam=at("lam"), bytes=float(np.exp(want)), loss=at("loss"), words=at("words"))

    def auto(self):
        """--times auto: the smallest of the usual sizes whose expected loss is at most 0.035, the level at which Qwen 1.5B (5.5x) and OLMoE (4.5x)
        tested well. Graphics memory plays no part: the file may be meant for another computer. If every size loses more, the largest file."""
        sizes = [dict(times=x, loss=real(self.pick(x)["loss"])) for x in (4, 4.5, 5, 5.5, 6, 7)]
        good = [s for s in sizes if s["loss"] <= .035]
        return (good[-1] if good else sizes[0])["times"]

    # ------------------------------------------------------------ 5. compressing
    def layer(self, M, S, l, lam, keep=True, experts=None):
        """Codes one layer. [(packed matrix, statistics)]. experts: the experts that stay (None: all)."""
        fn = f"core/{l}.pt"
        if self.have(fn):
            o = self.load(fn)
            if abs(o["lam"] / lam - 1) < SAME and o.get("experts") == experts:
                return o["out"]
        L, out, gs = M.load(l), [], S["layers"][l]
        if sum(p.numel() for p in L.parameters()) > 2 * core.trellis.BIG:     # 7B: the groups copy their weights to the card one by one
            L.to("cpu")
        for k, q in enumerate(gs):
            if not stays(q["names"][0], experts):
                continue
            kw = {}
            if q.get("mlp"):
                d = q["mlp"][2]
                o = next((x for x in gs if x["names"] == [d] and "G" in x), None)
                if o is not None and self.have(f"stats/x{l}.pt"):
                    kw = dict(X=torch.load(self.path(f"stats/x{l}.pt")), down=L.get_submodule(d).weight.float().cuda(), Go=measure.expand(o["G"]) / S["n"])
            for kw in (kw, {}) if kw else (kw,):
                try:
                    p, s = core.Group(L, q, S, self.path(f"stats/h{l}_{k}.pt"), shape=bool(kw)).code(S, lam, **kw)
                    break
                except torch.cuda.OutOfMemoryError:       # shaping across neurons needs the most memory; very wide layers go without it
                    if not kw:
                        raise
                kw.clear()
                gc.collect()
                torch.cuda.empty_cache()
            out.append((p, dict(s, bytes=pack.nbytes(p))))
            kw = None
            torch.cuda.empty_cache()
        M.drop(l)
        if keep:
            os.makedirs(self.path("core"), exist_ok=True)
            self.save(dict(lam=lam, out=out, experts=experts), fn)
        return out

    def compress(self, times=5.5):
        """All layers and the word table with one setting."""
        s = self.pick(times)
        S, M, by, n = self.measure(), Model(self.model), 0, 0
        if M.big_tables:                          # 7B: as in plan()
            M.tables_to("cpu")
        keep = self.kept(S) or [None] * M.NL
        for l in range(M.NL):
            o = [x for _, x in self.layer(M, S, l, s["lam"], experts=keep[l])]
            by, n = by + sum(x["bytes"] for x in o), n + sum(x["n"] for x in o)
            kinds = {}                    # all experts of a layer in one number per part
            for x in o:
                a = kinds.setdefault(measure.part(x["names"][0]).split(".")[-1], [0, 0])
                a[0], a[1] = a[0] + x["bytes"], a[1] + x["n"]
            self.say(f"layer {l + 1} of {M.NL}: " + " ".join(f"{k} {8 * b / w:.2f}" for k, (b, w) in kinds.items()) + f" bits | so far {8 * by / n:.2f} bits per weight, {by / 1e6:.0f} MB")
        c = self.load("words.pt") if self.have("words.pt") else None
        if not c or abs(c["lam"] / s["lam"] - 1) > SAME or not torch.equal(c["tables"][0]["ids"], self.prepare()["keep"]):
            t = [c.code(s["lam"]) for c in self.tables(M, S)]
            self.save(dict(lam=s["lam"], tables=t), "words.pt")
            self.say(f"word table: {sum(map(table.nbytes, t)) / 1e6:.1f} MB")
        return s

    # ------------------------------------------------------------ 6. tuning
    def tune(self, minutes=20, **kw):
        """Adjusts row steps, norms and biases so that the compressed model predicts like the original."""
        from . import tune
        from .run import WordsIn
        M, c = Model(self.model), self.load("words.pt")
        n = M.NL
        layers, keep = self.coded(M, c)
        M.cut(keep)
        key = self.key(c, keep)
        if self.have("tuned.pt") and self.load("tuned.pt")["key"] == key:
            return
        if sum(x["n"] for l in layers for _, x in l["out"]) > .62 * card.limit():
            self.say("tuning is skipped: the model is too large for this card")
            return
        t = self.prepare()
        V = M.emb.weight.shape[0]
        emb = WordsIn(table.Table(c["tables"][0], V), M.emb)
        T = tune.Tuner(M, [l["out"] for l in layers], c["tables"], emb, t["fit"], self.load("teacher.pt"), t["keep"], say=self.say)
        T.fit(minutes, save=lambda r: self.save(dict(r, key=None), "tuned.pt"), **kw)
        self.save(dict(T.result(), key=key), "tuned.pt")

    def coded(self, M, c):
        """The coded layers, checked to belong to the same setting and the same experts. (layers, experts kept per layer or None)"""
        S = self.load("sensitivity.pt")
        keep = self.kept(S)
        layers = [self.load(f"core/{l}.pt") for l in range(M.NL)]
        if any(abs(x["lam"] / c["lam"] - 1) > 2 * SAME for x in layers):
            raise ValueError("The layers were not all compressed with the same setting. Run the compression step again.")
        if any(x.get("experts") != (keep[l] if keep else None) for l, x in enumerate(layers)):
            raise ValueError("The layers were compressed with another share of experts removed. Run the compression step again.")
        return layers, keep

    def key(self, c, keep):
        """What tuning results belong to: the setting, the word list and the experts that stay."""
        return [c["lam"], crc(c["tables"][0]["ids"])] + ([crc(json.dumps(keep))] if keep else [])

    def renumber(self, M, S, layers, rest, keep):
        """The experts that stay get the numbers 0, 1, 2, ... in every layer, and the router loses the rows of the removed ones.
        The file then holds an ordinary model that has fewer experts. Returns (layers, rest, small files, MoE entry of the file)."""
        E = M.moe["experts"]
        keep = keep or [None if x is None else list(range(E)) for x in S["moe"]]
        moe = dict(experts=E, per_word=M.moe["per_word"], rescaled=M.moe["rescaled"], kept=keep, count=[])
        for l, k in enumerate(keep):
            if k is None:
                moe["count"].append(None)
                continue
            new = {e: j for j, e in enumerate(k)}
            ren = lambda n: re.sub(r"\.experts\.(\d+)\.", lambda m: f".experts.{new[int(m.group(1))]}.", n)
            layers[l] = [(p, dict(s, names=[ren(n) for n in s["names"]])) for p, s in layers[l]]
            for n in [n for n in rest if n.startswith(f"{M.lname}.{l}.") and expert(n) is not None]:
                x = rest.pop(n)
                if expert(n) in new:
                    rest[ren(n)] = x
            gate = M.experts(l)[0]
            g = next(f"{M.lname}.{l}.{n}.weight" for n, x in M.real[l].named_modules() if x is gate)
            rest[g] = rest[g][torch.tensor(k)]
            moe["count"].append(S["moe"][l]["count"][k].long().tolist())        # how often each one was chosen in the sample texts
        n = len(next(k for k in keep if k is not None))
        cfg = json.loads(self.small["config.json"])
        for x in ("num_experts", "num_local_experts", "n_routed_experts"):
            if x in cfg:
                cfg[x] = n
        return layers, rest, dict(self.small, **{"config.json": json.dumps(cfg, indent=2)}), moe

    # ------------------------------------------------------------ 7. file
    def write(self, path, tuned=True):
        """Everything into one .tithe file."""
        from . import run
        M, c = Model(self.model), self.load("words.pt")
        layers, keep = self.coded(M, c)
        layers = [x["out"] for x in layers]
        S = self.load("sensitivity.pt")
        names = self.rest(M, S)
        rest = {}
        for l in range(-1, M.NL):
            if l >= 0:
                M.load(l)
            rest.update({k: p.detach().cpu() for k, p in M.m.named_parameters() if k in names and not p.is_meta and (k.startswith(f"{M.lname}.{l}.") if l >= 0 else not k.startswith(M.lname + "."))})
            if l >= 0:
                M.drop(l)
        t = self.load("tuned.pt") if tuned and self.have("tuned.pt") else None
        t = t if t and t["key"] == self.key(c, keep) else None             # from another setting, or stopped halfway
        if t:
            rest.update(t["rest"])
            layers = [[(pack.rescale(p, t["steps"][f"{l}.{k}"].cuda()), s) for k, (p, s) in enumerate(x)] for l, x in enumerate(layers)]
        about = dict(model=os.path.basename(self.model), profile=self.prof["name"], original=M.files.base, lam=c["lam"], tuned=bool(t))
        small, moe = self.small, None
        if M.moe:
            layers, rest, small, moe = self.renumber(M, S, layers, rest, keep)
            about["experts_removed"] = self.remove if keep else 0
        V = M.emb.weight.shape[0]
        n = run.write(path, small, os.path.join(self.model, "tokenizer.json"), M.lname, layers, c["tables"], rest, V, about, moe)
        self.say(f"{os.path.basename(path)}: {n / 1e6:.1f} MB, {M.files.base / n:.2f} times smaller than the original ({M.files.base / 1e6:.0f} MB" + (" with 16 bits per number)" if M.files.base < M.files.total else ")"))
        return n
