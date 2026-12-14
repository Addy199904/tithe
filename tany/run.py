"""Writing a .tithe file and running it with PyTorch.

Two ways to run: "small" keeps the matrices compressed in graphics memory and decodes them while multiplying,
"fast" unpacks them to 16 bits when loading.
"""
import json
import os
import time

import numpy as np
import torch
from tokenizers import Tokenizer
from torch import nn
from transformers import AutoConfig

from . import card, samples, table, words
from .codec import container, pack
from .hf import Experts, Model, Unsupported, fused_experts, new_cache, skeleton

DT = torch.bfloat16
LONG = 48                   # from this many vectors on it is faster to unpack a matrix once than to decode it for every 16


# ---------------------------------------------------------------- file
def write(path, small, tokenizer, lname, layers, tables, rest, V, about, moe=None):
    """layers: per layer [(packed matrix, statistics)]. rest: {name: tensor} that stay 16-bit. moe: experts per layer, which of the
    original ones were kept, and how often each was chosen. Returns the size in bytes."""
    w = container.Writer(path + ".part")
    for n, t in small.items():
        w.add("F/" + n, t.encode("utf-8"), small=True)
    t = json.load(open(tokenizer, encoding="utf-8"))
    w.add("F/tokenizer.json", json.dumps(t, ensure_ascii=False, separators=(",", ":")).encode("utf-8"), small=True)
    w.meta.update(kind="any", lname=lname, V=V, about=about, groups=[[dict(names=s["names"], sizes=s["sizes"]) for _, s in l] for l in layers], tables=[len(t["packs"]) for t in tables])
    if moe:
        w.meta["moe"] = moe
    for l, ps in enumerate(layers):
        for k, (p, _) in enumerate(ps):
            pack.add(w, f"{l}.{k}", p)
    for i, t in enumerate(tables):
        for k, p in enumerate(t["packs"]):
            pack.add(w, f"T{i}.{k}", p)
        w.add(f"T{i}/R8", t["R8"].numpy(), small=True)
        w.add(f"T{i}/rs", t["rs"].numpy(), small=True)
    have = np.zeros(V, np.uint8)
    have[tables[0]["ids"].numpy()] = 1
    w.add("words", np.packbits(have), small=True)
    for n, t in rest.items():
        w.add("R/" + n, t.to(DT).contiguous().view(torch.int16).cpu().numpy(), small=True)
    n = w.close()
    os.replace(path + ".part", path)
    return n


# ---------------------------------------------------------------- modules
class Box:
    """A stacked matrix; its parts are asked for one after the other with the same input."""

    def __init__(self, p, last):
        self.M, self.end, self.x = pack.Mat(p), last, None

    def get(self, x, a, b):
        if self.x is not x:
            v = x.reshape(-1, x.shape[-1])
            if not len(v):                       # an expert that no word chose
                y = v.new_zeros(0, self.M.m)
            elif len(v) >= LONG:
                W = self.M.dense16()
                y = nn.functional.linear(v.to(DT), W)
                del W
            else:
                y = self.M.mul(v)
            self.x, self.y = x, y.to(x.dtype).view(*x.shape[:-1], y.shape[-1])
        y = self.y[..., a:b]
        if b >= self.end:
            self.x = self.y = None
        return y


class Part(nn.Module):
    """Stands in for one matrix of the original model."""

    def __init__(self, box, a, b, bias):
        super().__init__()
        self.box, self.a, self.b, self.bias = box, a, b, bias
        self.in_features, self.out_features, self.weight = box.M.n, b - a, torch.empty(0, device="cuda", dtype=DT)

    def forward(self, x):
        y = self.box.get(x, self.a, self.b)
        return y if self.bias is None else y + self.bias


class WordsIn(nn.Module):
    def __init__(self, t, old=None):
        super().__init__()
        self.t, self.scale, self.weight = t, getattr(old, "embed_scale", None), torch.empty(0, device="cuda", dtype=DT)

    def forward(self, ids, *a):
        y = self.t.embed(ids)
        return (y if self.scale is None else y * self.scale.to(y)).to(DT)


class WordsOut(nn.Module):
    """Scores for all words; dropped ones can never be chosen."""

    def __init__(self, t, bias=None):
        super().__init__()
        self.t, self.bias, self.weight = t, bias, torch.empty(0, device="cuda", dtype=DT)

    def forward(self, x):
        z = self.t.scores(x.reshape(-1, x.shape[-1]))
        if self.bias is not None:
            z = z + self.bias[self.t.ids].float()
        if self.t.n < self.t.V:
            z = torch.full((len(z), self.t.V), -torch.inf, device="cuda").index_copy_(1, self.t.ids, z)
        return z.view(*x.shape[:-1], -1)


def put(top, name, mod):
    a, _, b = name.rpartition(".")
    setattr(top.get_submodule(a) if a else top, b, mod)


# ---------------------------------------------------------------- running
class Talk:
    """Conversations with a loaded transformers model: self.m, cfg, tok, small, chat, W."""

    def prompt(self, msgs, **kw):
        return self.W.fix(self.chat.ids(msgs, **kw))

    @torch.inference_mode()
    def answer(self, msgs, max_new=1024, temperature=None, top_p=None, top_k=None, seed=None, **kw):
        """Yields the answer piece by piece."""
        s = self.chat.sampling
        temperature, top_p, top_k = (x if x is not None else s.get(k, d) for x, k, d in ((temperature, "temperature", .7), (top_p, "top_p", .9), (top_k, "top_k", 40)))
        ids = self.prompt(msgs, **kw)
        n = -(-(len(ids) + max_new) // 32) * 32
        cache, g, x = new_cache(self.cfg, n), torch.Generator("cuda"), torch.tensor([ids], device="cuda")
        g.manual_seed(int(time.time() * 1000) % 2 ** 31 if seed is None else seed)
        out, shown, at = [], "", 0
        for _ in range(max_new):
            for i in range(0, x.shape[1], 512):              # long prompts in pieces
                q = x[:, i:i + 512]
                z = self.m(input_ids=q, position_ids=torch.arange(at, at + q.shape[1], device="cuda")[None], attention_mask=torch.ones(1, at + q.shape[1], dtype=torch.long, device="cuda"), cache=cache, use_cache=True, logits_to_keep=1).logits[0, -1].float()
                at += q.shape[1]
            if s.get("repetition_penalty", 1) != 1:
                u = torch.tensor(sorted(set(ids[-256:] + out)), device="cuda")
                z[u] = torch.where(z[u] > 0, z[u] / s["repetition_penalty"], z[u] * s["repetition_penalty"])
            if temperature:
                v, ix = (z / temperature).topk(top_k)
                p = v.softmax(-1)
                t = int(ix[torch.multinomial(p * (p.cumsum(-1) - p <= top_p), 1, generator=g)])
            else:
                t = int(z.argmax())
            if t in self.chat.stop:
                break
            out.append(t)
            text = self.tok.decode(out)
            if not text.endswith("�"):
                yield text[len(shown):]
                shown = text
            x = torch.tensor([[t]], device="cuda")


class Original(Talk):
    """A model folder without compression, for comparison. self.m is None if it does not fit the card. exact: 8-bit weights are not good enough."""

    def __init__(self, folder, exact=False):
        t0, self.M = time.time(), Model(folder)
        self.bits, self.cfg = self.M.fits(), self.M.cfg
        if exact and self.bits == 8:
            self.bits = 0
        self.m = self.M.whole(self.bits) if self.bits else None
        self.tok, self.small = words.load_tok(folder), samples.small_files(folder)
        self.chat, self.W = samples.Chat(self.small, self.tok), words.Words(self.tok)
        self.loaded = time.time() - t0


def best_mode(path):
    """"fast" if the layers fit the card unpacked to 16 bits, else "small"."""
    r = container.Reader(path)
    n = 2 * sum(x["m"] * x["n"] for k, x in r.meta.get("M", {}).items() if not k.startswith("T")) + sum(r[k].nbytes for k in r.names() if k.startswith(("T", "R", "M/T")))        # the word table stays compressed
    return "fast" if n + 600e6 < card.limit() else "small"


class Runner(Talk):
    """A .tithe file as an ordinary transformers model (self.m)."""

    def __init__(self, path, mode="small"):
        t0, r = time.time(), container.Reader(path)
        if r.meta.get("kind") != "any":
            raise Unsupported("This .tithe file was made by the Gemma version of TITHE. Open it with that program.")
        self.r, self.path, self.mode = r, path, mode
        self.small = {n[2:]: bytes(r[n]).decode("utf-8") for n in r.names() if n.startswith("F/")}
        c = json.loads(self.small["config.json"])
        self.cfg = AutoConfig.for_model(c.pop("model_type"), **c)
        self.m, V = skeleton(self.cfg), r.meta["V"]
        for n, x in fused_experts(self.m):          # mixture of experts: one module per expert, as the file stores them
            with torch.device("meta"):
                put(self.m, n, Experts(x, DT))
        rest = {n[2:]: torch.from_numpy(np.array(r[n])).view(DT).cuda() for n in r.names() if n.startswith("R/")}
        ids = torch.from_numpy(np.nonzero(np.unpackbits(r["words"])[:V])[0])
        for l, gs in enumerate(r.meta["groups"]):
            for k, g in enumerate(gs):
                p, o = pack.get(r, f"{l}.{k}"), 0
                box = Box(p, sum(g["sizes"]))
                W = box.M.dense16() if mode == "fast" else None
                for n, m in zip(g["names"], g["sizes"]):
                    n = f"{r.meta['lname']}.{l}.{n}"
                    b = rest.pop(n + ".bias", None)
                    if W is None:
                        put(self.m, n, Part(box, o, o + m, b))
                    else:
                        q = self.m.get_submodule(n)
                        q.weight, q.bias = nn.Parameter(W[o:o + m], False), None if b is None else nn.Parameter(b, False)
                    o += m
                del box
        t = [table.Table(dict(packs=[pack.get(r, f"T{i}.{k}") for k in range(n)], R8=torch.from_numpy(r[f"T{i}/R8"].copy()), rs=torch.from_numpy(r[f"T{i}/rs"].copy()), ids=ids), V) for i, n in enumerate(r.meta["tables"])]
        head = next((n for n, x in self.m.named_modules() if x is self.m.get_output_embeddings()), None)
        self.buffers()                       # before the swap: the old word table may own a scale
        self.m.set_input_embeddings(WordsIn(t[0], self.m.get_input_embeddings()))
        self.m.set_output_embeddings(WordsOut(t[-1], rest.pop(f"{head}.bias", None)))
        for n, x in rest.items():
            a, _, b = n.rpartition(".")
            mod = self.m.get_submodule(a)
            mod._parameters[b] = nn.Parameter(x, False)
        left = [n for n, p in self.m.named_parameters() if p.is_meta]
        if left:
            raise Unsupported(f"the file has no values for {left[0]}")
        self.tok = Tokenizer.from_str(self.small["tokenizer.json"])
        self.W = words.Words(self.tok, ids.tolist() if len(ids) < min(V, self.tok.get_vocab_size()) else None)
        self.chat, self.table = samples.Chat(self.small, self.tok), t
        torch.cuda.empty_cache()
        self.loaded = time.time() - t0

    @torch.no_grad()
    def buffers(self):
        """Constants that are computed, not stored (rotary frequencies and the like)."""
        from transformers import initialization as hf_init
        for x in self.m.modules():
            own = [(n, b) for n, b in x.named_buffers(recurse=False) if b is not None and b.is_meta]
            for n, b in own:
                x._buffers[n] = torch.zeros(b.shape, dtype=b.dtype, device="cuda")
            if own:
                with hf_init.guard_torch_init_functions():
                    for p in x.parameters(recurse=False):
                        p._is_hf_initialized = True
                    self.m._init_weights(x)
