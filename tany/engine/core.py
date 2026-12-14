"""The engine: runs a .tithe file on the graphics card without PyTorch.

A model is a list of blocks (attention, feed-forward or mixture of experts). Each block finds its normalized input in "a", adds its instructions
to a program and returns the vector that the next normalization adds to the running state.
"""
import ctypes
import json
import os
import re

import numpy as np

from .. import Unsupported, card
from ..codec import container, read
from ..codec import cudrv as cu
from ..codec.cudrv import P
from . import ops
from .mats import Arena, Far, Loader
from .spec import Spec

HERE = os.path.dirname(os.path.abspath(__file__))
CODEC = os.path.join(os.path.dirname(HERE), "codec")
LOT = 256                      # tokens side by side while reading prompts, as in kernels.cu
SPARE = 150 << 20              # what else must fit the card, for the conversation and for other programs
FEW = {True: 8, False: 4}      # up to this many tokens go one by one (fast, small)


def kernels(cx):
    r = lambda d, f: open(os.path.join(d, f), encoding="utf-8").read()
    src = "#define TH0 5\n#define TH1 2\n" + r(CODEC, "stream.cuh") + r(CODEC, "fast.cuh") + ops.header() + r(HERE, "kernels.cu").replace('#include "slab.cuh"', r(HERE, "slab.cuh"))
    return cu.cached_module(cx, src, tuple(os.environ.get("TITHE_TIMES", "").split()), tag="engine", cache_dir=os.path.join(CODEC, "cubin"), portable=(8, 0))  # RTX 30 or newer


# ---------------------------------------------------------------- blocks
class Program:
    """The instructions for one step: a single token, or many at once (prompts)."""

    def __init__(self, e, many):
        self.e, self.many, self.ops, self.steps, self.first = e, many, [], [], 0

    def op(self, name, **kw):
        self.ops.append(ops.make(name, **kw))

    def call(self, fn, *a):
        """A launch of its own between the instructions."""
        self.cut()
        self.steps.append((fn, a))

    def cut(self):
        if len(self.ops) > self.first:
            self.steps.append((self.e.vm, (self.first, len(self.ops))))
            self.first = len(self.ops)

    def mul(self, M, x, y):
        """Matrix times vector. Returns how many partial sums the result has."""
        if self.many:
            self.call(self.e.dense, M, x, y)
            return M.split
        if M.fast:
            src, o, kw = 0, self.ops[-1], dict(act=0, g=ops.Sum(), u=ops.Sum(), nh=0, nk=0, hd=0)
            if len(self.ops) > self.first and getattr(o, "out", 0) == x:     # a small step that only makes the input of this matrix becomes part of it
                if isinstance(o, ops.KINDS["GLU"]):
                    src, kw = 1, dict(kw, act=o.act, g=o.g, u=o.u)
                elif isinstance(o, ops.KINDS["JOIN"]):
                    src, kw = 2, dict(kw, nh=o.nh, nk=o.nk, hd=o.hd, g=ops.Sum(y=getattr(o, "in")), u=ops.Sum(y=o.mz))
                if src:
                    self.ops.pop()
            self.op("MUL", M=M.slab, x=x, col=M.col, y=y, src=src, **kw)
        else:
            for q in M.packs:
                self.op("PREP", n=M.n, x=x, col=M.col, colc=q.colc, out=self.e.X)
                self.call(self.e.mv1, q, y)
                y += 4 * q.m * M.ns
        return M.parts

    def parts(self, l, names, sizes=None, last=False):
        """Multiplies "a" with the named matrices of layer l. One matrix may hold several results one after the other: then sizes says how long they are.
        last: the result of the block. It gets a place of its own, because the small step in front may still read from "y"."""
        e, done, y, out = self.e, {}, self.e.y2 if last else self.e.y, []
        for n in names:
            M, at, m = e.where[l, n]
            if id(M) not in done:
                done[id(M)] = y, self.mul(M, e.a, y)
                y += 4 * M.m * (LOT * M.split if self.many else M.parts)
            b, p = done[id(M)]
            for k in sizes or [m]:
                out.append(ops.Sum(y=b + 4 * at * (LOT if self.many else 1), bias=e.bias(l, n, at - e.where[l, n][1]), parts=p, stride=M.m))
                at += k
        return out


def attention(p, l):
    e, s = p.e, p.e.spec
    nq, nv = s.nh * s.hd, s.nk * s.hd
    q, k, v = p.parts(l, s.qkv, [nq, nv, nv] if len(s.qkv) == 1 else None)
    f, _ = s.turns[s.rope[l]]
    c = e.kv + l * e.kvsize
    p.op("QKV", nh=s.nh, nk=s.nk, hd=s.hd, rd=2 * len(f), q=q, k=k, v=v, qn=e.vec(l, "self_attn.q_norm.weight") if s.qknorm else 0, kn=e.vec(l, "self_attn.k_norm.weight") if s.qknorm else 0, rope=e.rope[s.rope[l]], out=e.q, cache=c, eps=s.eps, cap=e.cap, whole=int(s.whole))
    p.op("ATT", nh=s.nh, nk=s.nk, hd=s.hd, window=s.window[l], cap=e.cap, q=e.q, cache=c, out=e.y, mz=e.mz, scale=s.scale)
    p.op("JOIN", nh=s.nh, nk=s.nk, hd=s.hd, mz=e.mz, **{"in": e.y}, out=e.a)
    return p.parts(l, ["self_attn.o_proj"], last=True)[0]


def feed_forward(p, l):
    e, s = p.e, p.e.spec
    n = e.where[l, "mlp.down_proj"][0].n
    g, u = p.parts(l, s.gate, [n, n] if len(s.gate) == 1 else None)
    p.op("GLU", n=n, act=ops.ACTS[s.act], g=g, u=u, out=e.a)
    return p.parts(l, ["mlp.down_proj"], last=True)[0]


def moe_block(p, l):
    """Mixture of experts. The router's scores are worked out on the card; one token chooses its experts there too, many tokens on the processor."""
    e, s = p.e, p.e.spec
    p.op("ROUTE", D=s.D, E=e.nx[l], W=e.vec(l, "mlp.gate.weight"), x=e.a, z=e.rz)
    if p.many:
        p.call(e.grouped, l)
        return ops.Sum(y=e.mo, bias=0, parts=1, stride=s.D)
    k, T = ops.Pick(z=e.rz, E=e.nx[l], k=s.k, norm=int(s.topnorm), out=e.pick + 64 * l), e.xtab[l]        # every layer writes its choice to a slot of its own
    (Mg, ga, I), (_, ua, _), (Md, _, _) = (e.where[l, f"mlp.experts.0.{n}"] for n in ("gate_proj", "up_proj", "down_proj"))
    gs, ds, act, no = 4 * Mg.parts * Mg.m, 4 * Md.parts * Md.m, ops.ACTS[s.act], ops.Sum()     # bytes per expert
    g, u = (ops.Sum(y=e.y + 4 * a, bias=0, parts=Mg.parts, stride=Mg.m) for a in (ga, ua))
    if Mg.fast:
        p.op("XMUL", tab=T["gu"], k=k, x=e.a, y=e.y, ystep=gs, src=0, act=0, g=no, u=no, gstep=0)
        p.op("XMUL", tab=T["down"], k=k, x=0, y=e.y2, ystep=ds, src=1, act=act, g=g, u=u, gstep=gs)
    else:
        p.op("XPREP", n=Mg.n, tab=T["gu"], k=k, x=e.a, out=e.X, ostep=e.xstep, src=0, act=0, g=no, u=no, gstep=0)
        p.call(e.xmv1, Mg, T["gu"], T["nc"], e.pick + 64 * l, e.y, gs)
        p.op("XPREP", n=Md.n, tab=T["down"], k=k, x=0, out=e.X, ostep=e.xstep, src=1, act=act, g=g, u=u, gstep=gs)
        p.call(e.xmv1, Md, T["down"], T["nc"], e.pick + 64 * l, e.y2, ds)
    p.op("MIX", D=s.D, k=k, y=ops.Sum(y=e.y2, bias=0, parts=Md.parts, stride=Md.m), ystep=ds, out=e.y)
    return ops.Sum(y=e.y, bias=0, parts=1, stride=s.D)


# ---------------------------------------------------------------- engine
class Engine:
    """mode "small": the matrices stay compressed on the card. "fast" or "auto": unpacked to about 4 bits per weight, if that fits. self.mode says what it became.
    experts: MB of graphics memory for the experts of a mixture-of-experts model, None for all. The most used ones go onto the card, the others
    stay in main memory, where the card reads them directly (only the large part of each; in fast mode unpacked as well).
    self.placed says how many bytes of experts went where."""

    def __init__(self, path, mode="auto", batch=LOT, room=1024, experts=None):
        self.r = r = container.Reader(path)
        if r.meta.get("kind") != "any":
            raise ValueError("This .tithe file was made by the Gemma version of TITHE. Open it with that program.")
        self.small = {n[2:]: bytes(r[n]).decode("utf-8") for n in r.names() if n.startswith("F/")}
        self.spec, self.batch, self.V = Spec(json.loads(self.small["config.json"])), min(batch, LOT), r.meta["V"]
        s, names = self.spec, set(r.names())
        self.nx = [sum(bool(re.fullmatch(r"mlp\.experts\.\d+\.down_proj", n)) for g in gs for n in g["names"]) for gs in r.meta["groups"]]       # experts per layer
        self.blocks = [[attention, moe_block if x else feed_forward] for x in self.nx]
        self.check(names)
        self.cx = cx = cu.Context()
        if cx.arch < (8, 0):
            cx.close()
            raise Unsupported("the fast engine needs a graphics card of the RTX 30 series or newer")
        self.mod, self.held = kernels(cx), {}
        self.xlimit, self.far = None if experts is None else experts * card.MB, None
        self.ids = np.nonzero(np.unpackbits(r["words"])[:self.V])[0]
        self.row = np.full(self.V, -1, np.int32)
        self.row[self.ids] = np.arange(len(self.ids))
        L, free = self.collect(names, mode != "small"), (card.smi("memory.free") or 1 << 20) * card.MB
        if mode != "small" and self.arena.n + SPARE > free:       # Windows would silently put the rest into slow main memory
            L = self.collect(names, False)
        if self.arena.n + SPARE > free and any(self.nx) and self.xlimit is None:     # still too large: the least used experts go to main memory
            self.xlimit = max(0, self.placed[0] - (self.arena.n + 2 * SPARE - free))
            L = self.collect(names, False)
        L.finish()
        self.tabulate()
        b = self.arena.base
        self.vecs = {k: b + o for k, o in self.vecs.items()}
        self.basis = [(b + x, b + y) for x, y in self.basis]
        if self.tables[0].packs:                                             # for looking up single rows
            self.held["list"] = cx.alloc(128 * len(self.tables[0].packs) + 8)
            cx.h2d(self.held["list"], np.frombuffer(b"".join(bytes(q.d) for q in self.tables[0].packs) + np.array([q.colc for q in self.tables[0].packs], np.uint64).tobytes(), np.uint8).copy())
        self.held["bar"] = cx.alloc(512 + 8 * 4096)
        self.epoch = 1 << 40
        self.host, d = cx.host_alloc(4 * len(self.ids) + 4096)
        self.err = np.ctypeslib.as_array((ctypes.c_uint32 * 64).from_address(self.host))
        self.scores = np.ctypeslib.as_array((ctypes.c_float * len(self.ids)).from_address(self.host + 4096))
        self.err[:] = 0
        self.errp, self.outp = d, self.host + 4096
        self.cap, self.log = 0, None                                         # log: a list, to keep the choices of grouped()
        self.grow(room)

    def collect(self, names, fast):
        """Plans what goes onto the card. Nothing is allocated yet."""
        r, s, self.mode = self.r, self.spec, "fast" if fast else "small"
        if self.far:
            self.far.free()
        self.arena, self.vecs, self.where, self.far, self.placed = Arena(self.cx), {}, {}, Far(self.cx), [0, 0]
        for n in names:                                                      # vectors: normalizations and biases
            if n.startswith("R/"):
                x = (np.array(r[n]).view(np.uint16).astype(np.uint32) << 16).view(np.float32)
                self.vecs[n[2:]] = self.arena.put(x + 1 if s.plus and n.endswith("norm.weight") else x, 64)
        L, later = Loader(self.cx, self.mod, self.arena, fast), {}
        for l, gs in enumerate(r.meta["groups"]):
            for k, g in enumerate(gs):
                x = re.match(r"mlp\.experts\.(\d+)\.", g["names"][0])
                if x:
                    later.setdefault((l, int(x[1])), []).append(k)
                else:
                    self.put(L, l, k, g)
        use = (r.meta.get("moe") or {}).get("count")                         # how often each expert was chosen while measuring
        full = False
        for l, x in sorted(later, key=lambda a: -use[a[0]][a[1]] if use else 0):          # the most used experts first
            m, a = self.arena.mark(), self.arena.n
            if not full:
                for k in later[l, x]:
                    self.put(L, l, k, r.meta["groups"][l][k])
                full = self.xlimit is not None and self.placed[0] + self.arena.n - a > self.xlimit
                if not full:
                    self.placed[0] += self.arena.n - a
                    continue
                self.arena.back(m)
                L.mats = L.mats[:-len(later[l, x])]
            a = self.far.n
            for k in later[l, x]:
                self.put(L, l, k, r.meta["groups"][l][k], self.far)
            self.placed[1] += self.far.n - a
        t = [[read.get(r, f"T{i}.{k}") for k in range(n)] for i, n in enumerate(r.meta["tables"])]
        self.tables = [L.add(x, fast and i == len(t) - 1) for i, x in enumerate(t)]                  # a separate input table only gives single rows: it stays compressed
        self.basis = [(self.arena.put(r[f"T{i}/R8"], 64), self.arena.put(np.asarray(r[f"T{i}/rs"], np.float32), 64)) for i in range(len(t))]
        return L

    def check(self, names):
        """Is there anything in the file that this engine would ignore?"""
        s, l = self.spec, self.r.meta["lname"]
        self.top = l.rpartition(".")[0] + ".norm.weight"
        have = [{n for g in gs for n in g["names"]} for gs in self.r.meta["groups"]]
        dense = {*s.qkv, "self_attn.o_proj", *s.gate, "mlp.down_proj"}
        need = [{*s.qkv, "self_attn.o_proj", *(f"mlp.experts.{i}.{n}" for i in range(x) for n in ("gate_proj", "up_proj", "down_proj"))} if x else dense for x in self.nx]
        norms = [n + ".weight" for x in s.norms for n in x if n] + ["self_attn.q_norm.weight", "self_attn.k_norm.weight"] * s.qknorm
        known = {f"R/{l}.{i}.{n}" for i in range(s.NL) for n in norms} | {"R/" + self.top} | {f"R/{l}.{i}.mlp.gate.weight" for i, x in enumerate(self.nx) if x}
        bias = {f"R/{l}.{i}.{n}.bias" for i in range(s.NL) for n in dense}
        rest = {n for n in names if n.startswith("R/")}
        if len(have) != s.NL or any(h != n for h, n in zip(have, need)) or known - rest or rest - known - bias:
            raise Unsupported("this model has parts that the engine does not know")
        if any(self.nx) and not (0 < s.k <= min(x for x in self.nx if x) and max(self.nx) <= 256):
            raise Unsupported("this mixture of experts")

    def tabulate(self):
        """Tables of the expert matrices of every layer, on the card: the instructions look up the chosen experts there."""
        self.xtab, put = {}, []
        for l, x in enumerate(self.nx):
            if not x:
                continue
            ms = [[self.where[l, f"mlp.experts.{i}.{n}"][0] for i in range(x)] for n in ("gate_proj", "down_proj")]
            if ms[0][0].fast:
                t = [b"".join(bytes(ops.Expert(M=M.slab, col=M.col)) for M in m) for m in ms]
            else:
                t = [b"".join(bytes(ops.XSmall(d=M.packs[0].d, col=M.col, colc=M.packs[0].colc)) for M in m) for m in ms]
            self.xtab[l] = dict(nc=max(M.packs[0].nc for m in ms for M in m) if not ms[0][0].fast else 0)
            for k, b in zip(("gu", "down"), t):
                self.xtab[l][k] = sum(len(x) for x in put)
                put.append(b.ljust(-(-len(b) // 256) * 256, bytes(1)))
        if put:
            self.held["xt"] = d = self.cx.alloc(sum(len(x) for x in put), "experts")
            self.cx.h2d(d, np.frombuffer(b"".join(put), np.uint8).copy())
            for t in self.xtab.values():
                t["gu"] += d
                t["down"] += d

    def put(self, L, l, k, g, far=None):
        M, o = L.add([read.get(self.r, f"{l}.{k}")], far=far), 0
        for n, m in zip(g["names"], g["sizes"]):
            self.where[l, n] = M, o, m
            o += m

    def vec(self, l, n):
        return self.vecs[f"{self.r.meta['lname']}.{l}.{n}"]

    def bias(self, l, n, at):
        o = self.vecs.get(f"{self.r.meta['lname']}.{l}.{n}.bias")
        return o + 4 * at if o else 0

    # ---------------------------------------------------------------- memory for the conversation
    def grow(self, n):
        """Room for n tokens. What has been read so far stays."""
        s, cx = self.spec, self.cx
        n = min(s.ctx, max(n, 64))
        if n <= self.cap:
            return
        cx.sync()
        old, cap, size = self.held.get("kv"), self.cap, getattr(self, "kvsize", 0)
        row = [s.hd, s.hd, s.hd // 2, s.hd // 16, s.hd // 16]                  # bytes per token and kv head: keys, values, lower bits of the keys, steps of both
        self.cap, self.kvsize = n, -(-s.nk * n * sum(row) // 256) * 256
        kv = cx.alloc(self.kvsize * s.NL, "conversation")
        if old:
            x = np.empty(size, np.uint8)
            for l in range(s.NL):
                cx.d2h(x, old + l * size)
                a = b = 0
                for k in row:
                    for g in range(s.nk):
                        cx.h2d(kv + l * self.kvsize + b, x[a:a + cap * k].copy())
                        a, b = a + cap * k, b + n * k
            cx.free(old)
        self.held["kv"] = self.kv = kv
        for k in ("buf", "prog"):
            if k in self.held:
                cx.free(self.held.pop(k))
        A, nq, ffn = Arena(cx), s.nh * s.hd, max(M.n for (_, n), (M, _, _) in self.where.items() if n.endswith("down_proj"))
        ms, att = {id(M): M for M, _, _ in self.where.values()}.values(), max(k * self.teams(k)[1] for k in range(1, LOT + 1))
        xs = {id(M): M for (_, n), (M, _, _) in self.where.items() if ".experts." in n}.values()                     # one token keeps the results of all its experts
        kx, E = s.k if xs else 0, max(self.nx)
        self.xstep = -(-(8 * max([M.n for M in xs] or [0]) + 256) // 256) * 256
        room, top = max(10 << 20, 256 * cx.sms * (s.D + 31 & ~31)), max(M.m for M in ms)                     # room for opened weights while reading prompts: at least 128 rows per core group
        for M in ms:
            M.bite, M.split = self.cut(M, room, top)
        head = self.tables[-1]
        y = max([LOT * M.split * M.m for M in ms] + [M.parts * M.m for M in [*ms, head]] + [kx * M.parts * M.m for M in xs] + [att * nq] + [LOT * s.D, cx.sms * s.D])
        o = dict(x=A.space(4 * LOT * s.D), a=A.space(4 * LOT * (max(s.D, nq, ffn) + 127 & ~127)), f=A.space(4 * LOT), q=A.space(4 * LOT * nq), c=A.space(4 * LOT * s.D + 1024), y=A.space(4 * y + 64), y2=A.space(4 * max(max(LOT * M.split, M.parts * (kx if ".experts." in n else 1)) * M.m for (_, n), (M, _, _) in self.where.items() if n.endswith(("o_proj", "down_proj"))) + 64), mz=A.space(8 * s.nh * att),
                 X=A.space(max(8 * max(M.n for M in [*ms, head]) + 256, kx * self.xstep)), rz=A.space(4 * LOT * E + 64), pick=A.space(64 * s.NL), xg=A.space(4 * LOT * s.D * bool(kx)), xh=A.space(4 * LOT * ffn * bool(kx)),
                 mo=A.space(4 * LOT * s.D * bool(kx)), xl=A.space(8 * LOT * 16 * bool(kx)), rows=A.space(8 * LOT), z=A.space(4 * len(self.ids)), W=A.space(room + 4096), **{f"rope{i}": A.space(8 * n * len(f)) for i, (f, _) in enumerate(s.turns)})
        A.fill()
        self.held["buf"] = A.base
        for k, v in o.items():
            setattr(self, k, A.base + v)
        self.rope = [A.base + o[f"rope{i}"] for i in range(len(s.turns))]
        for p, (f, c) in zip(self.rope, s.turns):
            t = np.arange(n)[:, None] * f[None]
            cx.h2d(p, np.stack([np.cos(t) * c, np.sin(t) * c], 2).astype(np.float32))
        self.build()

    def build(self):
        self.one, self.lot, text = self.program(False), self.program(True), b""
        for p in (self.one, self.lot):
            p.base = len(text) // ops.SIZE
            text += b"".join(map(ops.text, p.ops))
        self.held["prog"] = self.prog = self.cx.alloc(len(text), "program")
        self.cx.h2d(self.prog, np.frombuffer(text, np.uint8).copy())

    def program(self, many):
        p, s, T = Program(self, many), self.spec, self.tables[0]
        if T.fast:
            p.op("ROW", M=T.slab, out=self.c)
        else:
            p.call(self.lookup)
        n = 1 if many else self.cx.sms
        p.op("EMBED", D=s.D, parts=n, R=self.basis[0][0], rs=self.basis[0][1], **{"in": self.c}, out=self.y, mul=s.emb)
        t, after, fresh = ops.Sum(y=self.y, bias=0, parts=n, stride=s.D), None, 1
        for l, blocks in enumerate(self.blocks):
            for block, (a, b) in zip(blocks, s.norms):
                w = self.vec(l, a + ".weight") if a else 0
                p.op("NORM", D=s.D, fresh=fresh, t=t, x=self.x, out=self.a, f=self.f if many else 0, post=after or 0, w=w, eps=s.eps)
                if many:
                    p.op("LAY", D=s.D, x=self.x, f=self.f, w=w, out=self.a)
                t, after, fresh = block(p, l), self.vec(l, b + ".weight") if b else None, 0
        p.op("NORM", D=s.D, fresh=0, t=t, x=self.x, out=self.a, f=0, post=after or 0, w=self.vecs[self.top], eps=s.eps)
        p.cut()
        p.body = len(p.steps)
        if not many:                                                         # scores of all words, for one token
            M, (R, rs) = self.tables[-1], self.basis[-1]
            p.op("BASIS", D=s.D, R=R, rs=rs, **{"in": self.a}, out=self.c)
            k, y, o = p.mul(M, self.c, self.y), self.y, 0
            for m in [M.m] if M.fast else [q.m for q in M.packs]:
                n = min(m, len(self.ids) - o)
                p.op("OUT", n=n, z=ops.Sum(y=y, bias=0, parts=k, stride=m), cap=s.cap, out=self.z + 4 * o)
                y, o = y + 4 * m * k, o + m
            p.cut()
        return p

    # ---------------------------------------------------------------- launches
    def teams(self, nb):
        """For the attention: how many tokens work together, and into how many pieces their past is cut, so that every core group has work."""
        s = self.spec
        t = min(nb, max(1, min(32, 512 // s.hd * 8) // (s.nh // s.nk)))
        return t, -(-self.cx.sms // (-(-nb // t) * s.nk))

    def vm(self, a, b):
        if self.epoch * self.cx.sms > 1 << 31:
            self.cx.sync()
            self.cx.memset8(self.held["bar"], 0, 512)
            self.epoch = 0
        self.mod.launch("vmn" if self.nb > 1 else "vm1", self.cx.sms, 512, P(self.prog), self.base + a, self.base + b, self.nb, self.pos, *self.teams(self.nb), self.r0, P(self.rows), self.at, P(self.held["bar"]), self.epoch, P(self.errp), shared=49152)
        self.epoch += b - a

    def mv1(self, q, y):
        g, b = q.shape(self.cx.sms)
        self.mod.launch("mv1", g, b, q.d, P(self.X), P(y), shared=q.nc * 520)

    def xmv1(self, M, tab, nc, pick, y, ystep):
        """Small mode, one token: the compressed matrices of the chosen experts."""
        g, b = M.packs[0].shape(self.cx.sms)
        self.mod.launch("xmv1", (g, self.spec.k), b, P(tab), P(pick), P(self.X), self.xstep, P(y), ystep, shared=nc * 520)

    def chosen(self):
        """The experts that the last single token chose, in every layer with experts: [layers, k]. For tests and statistics."""
        self.cx.sync()
        x = self.cx.d2h(np.empty((self.spec.NL, 16), np.int32), self.pick)
        return x[[l for l, n in enumerate(self.nx) if n], :self.spec.k]

    def grouped(self, l):
        """Many tokens through the experts of layer l: the processor reads the router's scores and sorts the tokens by expert. Every chosen
        expert then works on its own tokens only, and adds its weighted result to "mo"."""
        s, cx, nb, E = self.spec, self.cx, self.nb, self.nx[l]
        cx.sync()
        z = cx.d2h(np.empty((nb, E), np.float32), self.rz)
        best = np.argsort(-z, 1, kind="stable")[:, :s.k]                       # the softmax keeps the order; ties go to the lower number
        m = z.max(1, keepdims=True)
        w = np.exp(np.take_along_axis(z, best, 1) - m) / np.exp(z - m).sum(1, keepdims=True)
        if s.topnorm:
            w /= w.sum(1, keepdims=True)
        if self.log is not None:
            self.log.append((l, best))
        o = np.argsort(best.ravel(), kind="stable")
        ex, tok, wt = best.ravel()[o], np.repeat(np.arange(nb), s.k)[o], w.ravel()[o]
        cx.h2d(self.xl, tok.astype(np.int32))
        cx.h2d(self.xl + 4 * LOT * 16, wt.astype(np.float32))
        cx.memset8(self.mo, 0, 4 * LOT * s.D)
        at, act, go = np.searchsorted(ex, np.arange(E + 1)), ops.ACTS[s.act], lambda n: min(4 * cx.sms, -(-n // 256))
        for x in range(E):
            a, n = int(at[x]), int(at[x + 1] - at[x])
            if not n:
                continue
            (Mg, ga, I), (_, ua, _), (Md, _, _) = (self.where[l, f"mlp.experts.{x}.{k}"] for k in ("gate_proj", "up_proj", "down_proj"))
            self.mod.launch("xgather", go(s.D * n), 256, P(self.a), P(self.xl + 4 * a), n, s.D, P(self.xg))
            self.nb = n
            self.dense(Mg, self.xg, self.y)
            self.mod.launch("xglu", go(I * n), 256, P(self.y), Mg.split, Mg.m, ga, ua, I, n, act, P(self.xh))
            self.dense(Md, self.xh, self.y2)
            self.mod.launch("xscatter", go(s.D * n), 256, P(self.y2), Md.split, s.D, n, P(self.xl + 4 * a), P(self.xl + 4 * LOT * 16 + 4 * a), P(self.mo))
        self.nb = nb

    def lookup(self):
        n = len(self.tables[0].packs)
        self.mod.launch("rowdec", self.nb, 32, P(self.held["list"]), P(self.held["list"] + n * 72), P(self.rows), P(self.c), self.nb)

    def cut(self, M, room, top):
        """For "dense": how many rows to open at a time, and into how many parts to cut the columns. A launch should keep every core group busy, each with 128 rows.
        The partial sums may not need more memory than the result of the biggest matrix, which has top rows."""
        wide, best = -(-M.n // 32) * 32, None
        w0 = -(-M.m // max(32, room // (2 * wide) // 32 * 32))
        for w in range(w0, 2 * w0 + 2):
            rows = -(-M.m // (32 * w)) * 32
            for parts in [k for k in (1, 2, 4) if k == 1 or k * M.m <= top]:
                time = w * (-(-(-(-rows // 128) * parts) // self.cx.sms) * wide / parts + 50) + M.m * parts / 13           # in columns; 50: a launch. 13: writing and adding up the parts
                best = min(best or (time, rows, parts), (time, rows, parts))
        return best[1:]

    def dense(self, M, x, y):
        """Many vectors at once: open some rows of the matrix as 16-bit floats, multiply, go on."""
        wide, most, r = -(-M.n // 32) * 32, M.bite, 0
        for q, st in zip(M.packs or [None], M.step if M.packs else [None]):
            m = q.m if q else M.m
            for r0 in range(0, m, most):
                k = min(most, m - r0)
                if q:
                    self.mod.launch("open_small", *q.shape(self.cx.sms, k), q.d, P(q.colc), P(M.col), P(st), P(self.W), r0, k, wide, M.big, shared=q.nc * 520)
                else:
                    self.mod.launch("open_fast", -(-(k // 32 * M.C) // 8), 256, M.slab, P(M.col), P(self.W), r0, k, wide, M.big)
                self.mod.launch("gemm", -(-k // 128) * M.split, 512, P(self.W), P(0 if q else M.slab.rowid), P(x), P(y), r + r0, k, wide, M.m, self.nb, M.split, 1 / M.big)
            r += m

    # ---------------------------------------------------------------- running
    def step(self, ids, pos, want=True):
        """Reads a few tokens at once. Leaves their final states in "a"; want: also the scores after the last one."""
        rows = self.row[ids]
        if rows.min() < 0:
            raise ValueError("this text contains a word piece that the compressed model no longer has")
        T = self.tables[0]
        rows = T.slot[rows].astype(np.int32) if T.fast else np.stack([rows // T.packs[0].m, rows % T.packs[0].m], 1).astype(np.int32)
        self.nb, self.pos, self.at = len(ids), pos, len(ids) - 1
        p = self.lot if self.nb > 1 else self.one
        self.base, self.r0 = p.base, int(rows.flat[0])
        if self.nb > 1 or not T.fast:
            self.cx.h2d(self.rows, np.ascontiguousarray(rows))
        for f, a in p.steps[:p.body]:
            f(*a)
        if want:
            self.head(self.at)

    def head(self, at):
        self.base, self.nb, self.at = self.one.base, 1, at
        for f, a in self.one.steps[self.one.body:]:
            f(*a)
        self.cx.d2h_later(self.outp, self.z, 4 * len(self.ids))

    def start(self, ids, pos):
        """Lets the card read the tokens ids from place pos on, without waiting for it."""
        if pos + len(ids) > self.spec.ctx:
            raise ValueError("the conversation is too long for this model")
        if pos + len(ids) > self.cap:
            self.grow(max(pos + len(ids) + 256, 2 * self.cap))
        ids, i = np.asarray(ids, np.int64), 0
        while i < len(ids):
            k = min(self.batch, len(ids) - i)
            k = 1 if k <= FEW[self.mode == "fast"] else k
            self.step(ids[i:i + k], pos + i, i + k == len(ids))
            i += k

    def wait(self):
        """The scores of the kept words (self.ids) after the last token. The array is reused by the next step."""
        self.cx.sync()
        self.ok()
        return self.scores

    def feed(self, ids, pos):
        self.start(ids, pos)
        return self.wait()

    def ok(self):
        if self.err[0]:
            raise RuntimeError("the graphics card did not finish a step")

    def close(self):
        if self.far:
            self.far.free()
        self.cx.close()
