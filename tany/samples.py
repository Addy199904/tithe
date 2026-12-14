"""Sample text for a profile. The original model writes the answers itself, because its own answers show best what must survive."""
import json
import os
import random
import time
import zlib

import numpy as np
import torch

from . import ROOT, card, words
from .hf import new_cache
from .text import Chat  # noqa: F401

T = 1024                    # tokens per sample text
CHAT, CODE, TEXT, OWN = 0, 1, 2, 3
KINDS = ("chat", "coding", "text", "own files")
DOC = ["Summarize this text in a few sentences:", "What is this about? Explain simply:", "List the key points:", "Continue this text:", "Rewrite this more clearly:"]


def profile(name):
    """A preset from the profiles folder, or the path of a .json file."""
    p = name if name.endswith(".json") else os.path.join(ROOT, "profiles", name + ".json")
    if not os.path.exists(p):
        have = ", ".join(f[:-5] for f in os.listdir(os.path.join(ROOT, "profiles")) if f.endswith(".json"))
        raise ValueError(f"There is no profile called {name}. Presets: {have}.")
    return json.load(open(p, encoding="utf-8"))


def small_files(folder):
    """The text files that travel with a model."""
    names = ("config.json", "generation_config.json", "tokenizer_config.json", "chat_template.jinja")
    return {n: open(os.path.join(folder, n), encoding="utf-8").read() for n in names if os.path.exists(os.path.join(folder, n))}


# ---------------------------------------------------------------- prompts
def threads():
    """English conversations written by people, best-rated replies first."""
    d = words.table("OpenAssistant_oasst1__data_train.parquet", "message_id", "parent_id", "text", "role", "rank", "lang", "deleted")
    kids = {}
    for i in range(len(d["text"])):
        if not d["deleted"][i]:
            kids.setdefault(d["parent_id"][i], []).append(i)
    out = []
    for i in kids[None]:
        if d["lang"][i] != "en":
            continue
        t = []
        while i is not None:
            t.append(dict(role="user" if d["role"][i] == "prompter" else "assistant", content=d["text"][i].strip()))
            k = sorted(kids.get(d["message_id"][i], []), key=lambda j: (d["rank"][j] is None, d["rank"][j] or 0))
            i = k[0] if k else None
        out.append(t)
    return out


def prompts(prof, n_chat, n_code, own=(), seed=3):
    """[(kind, messages, subject)]. A subject is used either for learning or for testing, never for both."""
    r, out = random.Random(seed), []
    user = lambda t, s=None: ([dict(role="system", content=s)] if s else []) + [dict(role="user", content=t.strip())]
    P = words.pile(400, 10000)
    if n_chat:
        th = threads()
        ask = [t[0]["content"] for t in th if 8 < len(t[0]["content"]) < 900]
        long = [t[:-1] if t[-1]["role"] == "assistant" else t for t in th if len(t) > 2]
        long = [t for t in long if len(t) > 1 and 400 < sum(len(m["content"]) for m in t) < 2200]
        maths = words.table("openai_gsm8k__main_train.parquet", "question")["question"]
        q = words.table("cais_mmlu__all_dev.parquet", "question", "choices")
        quiz = [a + "\n" + "\n".join(f"{c}. {x}" for c, x in zip("ABCD", b)) for a, b in zip(q["question"], q["choices"])]
        doc = [t for _, t in P if len(t) > 900]
        for x in (ask, long, maths, quiz, doc):
            r.shuffle(x)
        sysm = [None] * 8 + ["You are a helpful assistant.", "Answer concisely."]
        for i in range(int(n_chat * .52)):
            out.append((CHAT, user(ask[i % len(ask)], r.choice(sysm)), ask[i % len(ask)]))
        for i in range(int(n_chat * .10)):
            out.append((CHAT, long[i % len(long)], long[i % len(long)][0]["content"]))
        for i in range(int(n_chat * .14)):
            out.append((CHAT, user(maths[i % len(maths)]), maths[i % len(maths)]))
        for i in range(int(n_chat * .08)):
            out.append((CHAT, user(quiz[i % len(quiz)] + r.choice(["\nAnswer with the letter only.", "\nExplain briefly, then give the letter.", ""])), quiz[i % len(quiz)]))
        for i in range(int(n_chat * .16)):
            out.append((CHAT, user(f"{r.choice(DOC)}\n\n{doc[i % len(doc)][:r.randint(500, 1500)]}"), doc[i % len(doc)][:200]))
    if n_code:
        ls = [l for l, k in prof["languages"].items() for _ in range(k)]
        sysm = [None] * 9 + ["You are a senior software engineer. Be concise."]
        gh = [("pile", t) for s, t in P if s == "Github"]
        gh = [("own", t) for t in own] * max(1, len(gh) // max(1, len(own))) + gh if own else gh
        se = [t for s, t in P if s == "StackExchange" and t.startswith("Q:") and "A:" in t]
        talk = list(prof["questions"])
        for x in (gh, se, talk):
            r.shuffle(x)
        for i in range(int(n_code * .46)):
            l, w = r.choice(ls), r.choice(prof["tasks"])
            f = r.choice(prof["ask_two"] if r.random() < .08 else prof["ask"])
            out.append((CODE, user(f.format(l=l, w=w, m=r.choice([x for x in ls if x != l] or ls)), r.choice(sysm)), w))
        for t in se[:int(n_code * .2)]:
            t = t[2:t.index("A:")].strip()[:1400]
            out.append((CODE, user(t), t))
        for i in range(int(n_code * .26)):
            src, t = gh[i % len(gh)]
            k = r.randint(300, 1500)
            a = r.choice([0, r.randint(0, max(0, len(t) - k))])
            out.append((OWN if src == "own" else CODE, user(f"{r.choice(prof['ask_snippet'])}\n\n```\n{t[a:a + k]}\n```"), t[:300]))
        n = n_code - sum(k in (CODE, OWN) for k, _, _ in out)
        out += [(CODE, user(t), t) for t in (talk * (n // max(1, len(talk)) + 1))[:n]]
    r.shuffle(out)
    return out


def for_testing(subject):
    return zlib.crc32(subject.encode("utf-8", "ignore")) % 8 == 0


# ---------------------------------------------------------------- writing answers
def cache_bytes(cfg):
    """Graphics memory one token of conversation needs, for choosing the batch size."""
    c = cfg.get_text_config()
    heads = getattr(c, "num_attention_heads", 1)
    hd = getattr(c, "head_dim", None) or c.hidden_size // heads
    return 4 * c.num_hidden_layers * (getattr(c, "num_key_value_heads", None) or heads) * hd


class Writer:
    """Batched answers from any transformers model."""

    def __init__(self, m, cfg, chat):
        self.m, self.cfg, self.chat = m, cfg, chat
        self.dev = next(m.parameters()).device
        empty = [i for i in range(cfg.get_text_config().vocab_size) if chat.tok.id_to_token(i) is None]      # many tables have spare rows without a word
        self.ban = torch.tensor(empty, device=self.dev) if empty else None
        self.room = card.limit()

    def batch(self, longest):
        """How many conversations of this length fit at once."""
        torch.cuda.empty_cache()
        free = self.room - torch.cuda.memory_allocated() - 300e6
        return max(1, int(free / (cache_bytes(self.cfg) * longest * 1.05)))

    @torch.inference_mode()
    def run(self, prompts, max_new=384, seed=0, temperature=1.0, top_p=.95, top_k=64, stop_text=None):
        """prompts: lists of token numbers -> prompt + answer, as lists. temperature 0 = always the most likely word."""
        B, P = len(prompts), -(-max(map(len, prompts)) // 32) * 32
        n = P + -(-max_new // 32) * 32
        ids, see = torch.zeros(B, n, dtype=torch.long, device=self.dev), torch.ones(B, n, dtype=torch.long, device=self.dev)
        for i, p in enumerate(prompts):
            ids[i, P - len(p):P] = torch.tensor(p, device=self.dev)
            see[i, :P - len(p)] = 0
        pos = (see.cumsum(1) - 1).clamp(min=0)
        cache = new_cache(self.cfg, n)
        g = torch.Generator(self.dev).manual_seed(seed)
        stop = torch.tensor(sorted(self.chat.stop), device=self.dev)
        done, at, w = torch.zeros(B, dtype=torch.bool, device=self.dev), 0, max(16, 1024 // B // 16 * 16)
        end = torch.full((B,), n, device=self.dev)
        while True:
            e = min(P, at + w) if at < P else at + 1
            z = self.m(input_ids=ids[:, at:e], attention_mask=see[:, :e], position_ids=pos[:, at:e], cache=cache, use_cache=True, logits_to_keep=1).logits[:, -1].float()
            at = e
            if at < P:
                continue
            if self.ban is not None:
                z[:, self.ban] = -torch.inf
            if temperature:
                v, ix = (z / temperature).topk(top_k or 64)
                pr = v.softmax(-1)
                pr = pr * (pr.cumsum(-1) - pr <= top_p)
                nx = ix.gather(1, torch.multinomial(pr, 1, generator=g))[:, 0]
            else:
                nx = z.argmax(-1)
            ids[:, at] = torch.where(done, 0, nx)
            new = torch.isin(nx, stop) & ~done
            end[new] = at + 1
            done |= new
            if at + 1 >= n or (at % 8 == 0 and bool(done.all())):
                break
            if stop_text and at % 16 == 0:
                done |= torch.tensor([any(s in self.chat.tok.decode(r[P:at + 1].tolist()) for s in stop_text) for r in ids], device=self.dev)
        ids, end = ids.cpu(), end.clamp(max=at + 1).tolist()
        return [ids[i, P - len(p):end[i]].tolist() for i, p in enumerate(prompts)]

    def safe(self, prompts, *a, **kw):
        """run(), in halves when the card is full."""
        try:
            return self.run(prompts, *a, **kw)
        except torch.cuda.OutOfMemoryError:
            if len(prompts) == 1:
                raise
        torch.cuda.empty_cache()             # only works after the failed attempt is completely gone
        h = len(prompts) // 2
        return self.safe(prompts[:h], *a, **kw) + self.safe(prompts[h:], *a, **kw)

    def many(self, prompts, max_new=384, seed=0, say=None, done=None, most=64, **kw):
        """Any number of prompts, similar lengths together. done: answers from an earlier, interrupted run. Yields after every batch."""
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        out, t0, tk, i = dict(done or {}), time.time(), 0, 0
        order = [x for x in order if x not in out]
        parts = []
        while i < len(order):
            longest = -(-len(prompts[order[min(len(order), i + most) - 1]]) // 32) * 32 + max_new
            k = min(most, self.batch(longest))
            parts.append(order[i:i + k])
            i += k
        random.Random(seed).shuffle(parts)
        for j, b in enumerate(parts):
            o = self.safe([prompts[x] for x in b], max_new, seed * 1000 + j, **kw)
            out.update(zip(b, o))
            tk += sum(len(y) - len(prompts[x]) for x, y in zip(b, o))
            if say:
                el = time.time() - t0
                say(f"{len(out)} of {len(prompts)} answers, {tk / el:.0f} tokens/s, about {el / (j + 1) * (len(parts) - j - 1) / 60:.0f} min left")
            yield out


class Layered:
    """Answers from a model that does not fit the card (an hf.Model), always the most likely word. For every word, all prompts go through
    the model one layer at a time: a layer is read once for all of them, and the conversation memory of every layer stays on the card."""

    def __init__(self, M, cfg, chat):
        self.M, self.cfg, self.chat = M, cfg, chat
        empty = [i for i in range(cfg.get_text_config().vocab_size) if chat.tok.id_to_token(i) is None]
        self.ban = torch.tensor(empty, device="cuda") if empty else None
        big = max(sum(M.files.nbytes(k) for k in M.unit[l]) for l in range(M.NL))
        self.room = card.limit() - big - 600e6          # the largest layer and some work space stay free

    @torch.inference_mode()
    def run(self, prompts, max_new, say=None):
        M, B, P = self.M, len(prompts), -(-max(map(len, prompts)) // 32) * 32
        n = P + -(-max_new // 32) * 32
        ids, see = torch.zeros(B, P, dtype=torch.long, device="cuda"), torch.zeros(B, n, dtype=torch.long, device="cuda")
        for i, p in enumerate(prompts):
            ids[i, P - len(p):], see[i, P - len(p):P] = torch.tensor(p, device="cuda"), 1
        pos, cache = (see[:, :P].cumsum(1) - 1).clamp(min=0), new_cache(self.cfg, n)
        stop = torch.tensor(sorted(self.chat.stop), device="cuda")
        done, out, x, t0 = torch.zeros(B, dtype=torch.bool, device="cuda"), [[] for _ in prompts], ids, time.time()
        for k in range(n - P):                                         # like Writer: the answer length rounded up to 32
            h, calls = M.start(x, attention_mask=see[:, :P + k], position_ids=pos, cache=cache, use_cache=True)
            for l in range(M.NL):
                M.load(l)
                h = M.layer(l, h, calls[l])
                M.drop(l)
            z = M.finish(h[:, -1])
            if self.ban is not None:
                z[:, self.ban] = -torch.inf
            nx = z.argmax(-1)
            for i in torch.nonzero(~done)[:, 0].tolist():
                out[i].append(int(nx[i]))
            done |= torch.isin(nx, stop)
            if bool(done.all()):
                break
            x, pos = nx[:, None], pos[:, -1:] + 1
            see[:, P + k] = 1
            if say and k % 20 == 19:
                s = (time.time() - t0) / (k + 1)
                say(f"word {k + 1} of at most {n - P} for {B} prompts at once, {s:.1f} s per word, at most {s * (n - P - k - 1) / 60:.0f} min left")
        return [p + o for p, o in zip(prompts, out)]

    def many(self, prompts, max_new=384, say=None, temperature=0, **kw):
        """Like Writer.many. As many prompts as the card holds memory for go together, because every group reads all layers again."""
        if temperature:
            raise ValueError("Layer by layer the model only takes its most likely word.")
        order, out, i = sorted(range(len(prompts)), key=lambda i: len(prompts[i])), {}, 0
        while i < len(order):
            k = 1
            while i + k < len(order) and (k + 1) * (-(-len(prompts[order[i + k]]) // 32) * 32 + max_new) * cache_bytes(self.cfg) * 1.1 < self.room:
                k += 1
            b = order[i:i + k]
            out.update(zip(b, self.run([prompts[x] for x in b], max_new, say)))
            i += k
            if say:
                say(f"{len(out)} of {len(prompts)} answers written layer by layer")
            yield out


# ---------------------------------------------------------------- sequences
def rows_of(talks, W, r):
    """[(token numbers, prompt length)] -> rows of T tokens, and which positions precede a word the model wrote itself."""
    rows, masks, buf, mk = [], [], [], []
    for i in r.permutation(len(talks)):
        x, p = talks[i]
        a, b = W.fix(x[:p]), W.fix(x[p:])
        buf += a + b
        mk += [0] * (len(a) - 1) + [1] * len(b) + [0]
        if len(buf) >= T:
            rows.append(buf[:T])
            masks.append(mk[:T])
            buf, mk = [], []                  # every row starts with a fresh conversation
    return torch.tensor(rows, dtype=torch.int32).view(-1, T), torch.tensor(masks, dtype=torch.bool).view(-1, T)


def plain(docs, n, W, start, seed):
    """n rows of running text."""
    d = [t[:12000] for t in docs if len(t) > 600] or list(docs)
    np.random.default_rng(seed).shuffle(d)
    rows, buf = [], list(start)
    for t in d:
        buf += W.enc(t)
        while len(buf) >= T and len(rows) < n:
            rows.append(buf[:T])
            buf = list(start) + buf[T:]
        if len(rows) >= n:
            break
    x = torch.tensor(rows, dtype=torch.int32).view(-1, T)
    m = torch.ones(x.shape, dtype=torch.bool)
    m[:, -1] = False
    return x, m


def text_rows(prof, n, test, W, start, own=()):
    """Plain English and source code. Testing uses other documents than learning."""
    P = words.pile(*((0, 400) if test else (400, 10000)))
    w = "".join(words.table(f"Salesforce_wikitext__wikitext-2-raw-v1_{'test' if test else 'train'}.parquet", "text")["text"])
    talk = ("StackExchange", "HackerNews", "Ubuntu IRC")
    src = [([t for s, t in P if s == "Github"], .39), ([t for s, t in P if s in talk], .23), ([t for s, t in P if s not in talk + ("Github", "EuroParl")], .27), ([w[i:i + 12000] for i in range(0, len(w), 12000)], .11)]
    out = [plain(d, max(1, round(n * f)), W, start, 2 if test else 1) for d, f in src]
    k = torch.full((sum(len(x) for x, _ in out),), TEXT)
    if own:
        o = plain(own, max(1, round(n * .6)), W, start, 1)
        out.append(o)
        k = torch.cat([k, torch.full((len(o[0]),), OWN)])
    return torch.cat([x for x, _ in out]), torch.cat([m for _, m in out]), k


def build(talks, prof, W, chat, n=660, n_test=80, own=()):
    """talks: [(kind, subject, token numbers, prompt length)]. own: the user's files. Returns everything the later steps learn and test on."""
    r, share = np.random.default_rng(7), prof["share"]
    own_test, own = [t for t in own if for_testing(t[:300])], [t for t in own if not for_testing(t[:300])]
    out = {}
    for test, total in ((False, n), (True, n_test)):
        X, M, S = [], [], []
        for kinds, name in (((CHAT,), "chat"), ((CODE, OWN), "coding")):
            t = [(x, p) for k, s, x, p in talks if k in kinds and for_testing(s) == test]
            x, m = rows_of(t, W, r)
            c = round(total * share[name])
            X.append(x[:c]); M.append(m[:c]); S.append(torch.full((len(x[:c]),), kinds[0]))
        x, m, s = text_rows(prof, round(total * share["text"]), test, W, chat.start, own_test if test else own)
        out["test" if test else "fit"] = dict(ids=torch.cat(X + [x]), mask=torch.cat(M + [m]), kind=torch.cat(S + [s]))
    f = out["fit"]
    f["held"] = torch.rand(len(f["ids"]), generator=torch.Generator().manual_seed(5)) < .08       # only for checking the tuning
    return out
