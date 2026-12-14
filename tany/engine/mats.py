"""Matrices on the graphics card: compressed as in the file ("small"), or unpacked to about 4 bits per weight ("fast")."""
import ctypes
import math

import numpy as np

from ..codec import read
from ..codec.cudrv import P
from .ops import Slab

NW = 16                        # widths of a tile, 1 to 16 bits
PRICE = 20                     # what an exception counts when the widths are chosen, in bits. It needs 16 bits and some time


class Arena:
    """One piece of graphics memory for everything that stays. First the sizes are collected, then it is allocated."""

    def __init__(self, cx):
        self.cx, self.n, self.todo, self.base = cx, 0, [], None

    def space(self, n, align=256):
        self.n = -(-self.n // align) * align
        self.n += int(n)
        return self.n - int(n)

    def put(self, x, pad=0):
        x = np.ascontiguousarray(x)
        o = self.space(x.nbytes + pad)
        self.todo.append((o, x))
        return o

    def fill(self):
        self.base = self.cx.alloc(self.n + 256, "model")
        for o, x in self.todo:
            self.cx.h2d(self.base + o, x)
        self.todo = []

    def mark(self):
        return self.n, len(self.todo)

    def back(self, m):
        """Forgets everything put in since mark()."""
        self.n, self.todo = m[0], self.todo[:m[1]]


class Far(Arena):
    """The same in page-locked main memory. The card reads it directly, more slowly: for experts that are rarely used."""

    def fill(self):
        self.host, self.base = self.cx.host_alloc(self.n + 256)
        for o, x in self.todo:
            ctypes.memmove(self.host + o, x.ctypes.data, x.nbytes)
        self.todo = []

    def free(self):
        if self.base is not None:
            self.cx.host_free(self.host)
            self.base = None


class Packed:
    """A compressed matrix. Its parts lie in "arena", for good or only while it is unpacked."""

    def __init__(self, p, arena, far=None):
        """far: an arena in main memory for the coded bits, the large part."""
        self.m, self.n, self.seg, self.nc = p["m"], p["n"], p["seg"], len(p["freq"]) // 2
        self.ns, self.info, self.arena, self.far = -(-self.n // self.seg), (p["flags"], p["scale"]), arena, far or arena
        self.o = {k: (self.far if k == "words" else arena).put(x, 512 if k == "words" else 0) for k, x in read.tables(p).items()}
        self.cc = arena.put(p["colc"], 16)

    def ready(self):
        self.d = read.MatD(*[(self.far if k == "words" else self.arena).base + self.o[k] for k in ("words", "toff", "states", "rowc", "tab")], 0, self.m, self.n, self.seg, *self.info, self.nc)
        self.colc = self.arena.base + self.cc

    def shape(self, groups, rows=None):
        return read.shape((rows or self.m) // 32 * self.ns, groups, 32)


class Mat:
    """One matrix of the model, or several stacked ones (the word table). Multiplying leaves partial sums y[parts][m]."""

    def __init__(self, ps):
        self.ps, self.m, self.n, self.seg = ps, sum(p["m"] for p in ps), ps[0]["n"], ps[0]["seg"]
        self.factor = [np.exp2(p["colb"].astype(np.float32) / 16 - 8).astype(np.float32) for p in ps]
        self.slab, self.packs, self.big = None, [], 1.0
        self.C, self.ns = -(-self.n // 256), -(-self.n // self.seg)
        if any(p["n"] != self.n or p["seg"] != self.seg for p in ps) or any((f != self.factor[0]).any() for f in self.factor):
            raise ValueError("the parts of a word table differ")

    def bound(self, peak):
        """16-bit floats hold the weights best when the largest is near 32768."""
        self.big = 2.0 ** math.floor(math.log2(32768 / max(float(peak.max()), 1e-30)))


def choose(cnt, groups):
    """Widths and places of all tiles, and which core group works on which. cnt: [rows, slices, widths] exceptions."""
    m, C, _ = cnt.shape
    cost = 256 * np.arange(1, NW + 1, dtype=np.int32) + PRICE * cnt.astype(np.int32)
    order = np.argsort(cost.min(2).sum(1), kind="stable")
    n = cnt[order].reshape(m // 32, 32, C, NW).astype(np.int32)
    tot = n.sum(1)
    c = cost[order].reshape(m // 32, 32, C, NW).sum(1)
    c[tot > 8191] = 1 << 30
    w = c.argmin(2)
    n, tot = np.take_along_axis(n, w[:, None, :, None], 3)[..., 0], np.take_along_axis(tot, w[..., None], 2)[..., 0]
    size = (1024 * (w.astype(np.int64) + 1) + 64 + 2 * tot + 63) // 64
    end = size.T.cumsum().reshape(C, -1).T                                          # tiles of a slice lie next to each other
    work = (1024 * (w + 1.5) * np.where(w > 6, 3, 1) + 4 * tot).T.ravel().cumsum()       # reading, table lookups, exceptions
    cut = np.searchsorted(work, work[-1] * np.arange(1, groups) / groups)
    cut, off = np.concatenate([[0], cut, [w.size]]), np.concatenate([[0], end.T.ravel()])
    runs = np.stack([cut[:-1], cut[1:], off[cut[:-1]], off[cut[1:]] - off[cut[:-1]]], 1).astype(np.int32)
    start = np.empty((m, C), np.uint16)
    start[order] = (n.cumsum(1) - n).reshape(m, C)
    slot = np.empty(m, np.uint32)
    slot[order] = np.arange(m, dtype=np.uint32)
    return dict(order=order.astype(np.uint32), runs=runs, slot=slot, start=start, toff=((end - size) | (w + 1) << 27).astype(np.uint32), bytes=int(size.sum()) * 64, exceptions=int(tot.sum()))


class Loader:
    """Brings the matrices of a file onto the card. Unpacking goes through the file twice: first to measure, then to write."""

    def __init__(self, cx, mod, arena, fast):
        self.cx, self.mod, self.arena, self.fast, self.mats = cx, mod, arena, fast, []

    def add(self, ps, fast=None, far=None):
        """far: an arena in main memory for the large part of the matrix."""
        M = Mat(ps)
        M.fast, M.far = self.fast if fast is None else fast, far
        self.mats.append(M)
        M.co = self.arena.put(M.factor[0], 1024)
        if M.fast:
            def look(q, i, rows, tmp):
                k = len(rows)
                a, s, pk = tmp(rows.size * M.C * NW * 2), tmp(k * M.ns * 4), tmp(k * M.ns * 4)
                self.survey(q, tmp.col, a, s, pk)
                return self.cx.d2h(np.empty((k, M.C, NW), np.uint16), a), self.cx.d2h(np.empty((M.ns, k), np.float32), s), self.cx.d2h(np.empty((M.ns, k), np.float32), pk)
            r = self.each(M, look)
            M.bound(np.concatenate([x[2] for x in r], 1))
            M.plan = choose(np.concatenate([x[0] for x in r]), self.cx.sms)
            M.step = np.concatenate([x[1] for x in r], 1)[:, M.plan["order"]]
            M.o = {k: self.arena.put(M.plan[k]) for k in ("toff", "order", "runs")} | dict(step=self.arena.put(M.step), data=(far or self.arena).space(M.plan["bytes"]))
        else:
            M.packs = [Packed(p, self.arena, far) for p in ps]
            M.so = [self.arena.space(4 * p["m"] * M.ns) for p in ps]
        return M

    def survey(self, q, col, cnt, step, peak):
        g, b = q.shape(self.cx.sms)
        self.mod.launch("survey", g, b, q.d, P(q.colc), P(col), P(cnt), P(step), P(peak), shared=q.nc * 520)

    def each(self, M, fn):
        """Puts the compressed parts of M on the card one by one and calls fn(part, number, its rows, temporary memory)."""
        out, at = [], 0
        for i, p in enumerate(M.ps):
            a, held = Arena(self.cx), []
            q, co = Packed(p, a), a.put(M.factor[i], 64)
            a.fill()
            q.ready()

            def tmp(n):
                held.append(self.cx.alloc(n))
                return held[-1]
            tmp.col = a.base + co
            out.append(fn(q, i, np.arange(at, at + p["m"]), tmp))
            self.cx.sync()
            for h in held + [a.base]:
                self.cx.free(h)
            at += p["m"]
        return out

    def finish(self):
        """Everything is known now: fill the memory."""
        self.arena.fill()
        for f in {id(M.far): M.far for M in self.mats if M.far}.values():
            f.fill()
        b = self.arena.base
        for M in self.mats:
            M.col = b + M.co
            if M.fast:
                add = int(M.C > 16 and M.m <= 12280 - 8192 - 256 - 1024)           # small results are summed up inside the core groups
                M.slab, M.parts = Slab(data=(M.far or self.arena).base + M.o["data"], toff=b + M.o["toff"], step=b + M.o["step"], rowid=b + M.o["order"], runs=b + M.o["runs"], m=M.m, n=M.n, G=M.m // 32, C=M.C, seg=M.seg, add=add), self.cx.sms if add else M.C

                def write(q, i, rows, tmp):
                    s, t = tmp(4 * len(rows)), tmp(2 * len(rows) * M.C)
                    self.cx.h2d(s, M.plan["slot"][rows])
                    self.cx.h2d(t, M.plan["start"][rows])
                    g, k = q.shape(self.cx.sms)
                    self.mod.launch("unpack", g, k, q.d, P(q.colc), P(s), P(t), P(M.slab.toff), P(M.slab.data), shared=q.nc * 520)
                self.each(M, write)
                M.slot = M.plan["slot"]
                M.plan = M.plan["bytes"], M.plan["exceptions"]
            else:
                M.parts, M.step = M.ns, [b + o for o in M.so]
                peaks = []
                for q, s in zip(M.packs, M.step):
                    q.ready()
                    t = self.cx.alloc(4 * q.m * M.ns)
                    self.survey(q, M.col, 0, s, t)
                    peaks.append(self.cx.d2h(np.empty(q.m * M.ns, np.float32), t))
                    self.cx.free(t)
                M.bound(np.concatenate(peaks))
            M.ps = M.factor = None
