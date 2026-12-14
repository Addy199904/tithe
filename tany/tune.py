"""Fine adjustment after coding. The integers stay fixed. Row steps, norms and biases are trained until the compressed model
predicts the next word like the original. None of this makes the file larger: the row steps hide in the coder states."""
import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .codec import pack

DT = torch.bfloat16


class Ints(nn.Module):
    """A stacked matrix: step[row, segment] * integer * column step."""

    def __init__(self, p):
        super().__init__()
        M = pack.Mat(p)
        Z, self.seg, self.m, self.n = M.dense(1), p["seg"], p["m"], p["n"]
        self.ns = -(-self.n // self.seg)
        self.r0 = M.dense(2)[:, ::self.seg].T.clone()
        q = Z.clamp(-127, 127)
        i = (Z != q).nonzero()
        self.ov = (i[:, 0], i[:, 1], (Z - q)[i[:, 0], i[:, 1]]) if len(i) else None       # the few that need more than 8 bits
        self.big = (Z - q).to(DT) if len(i) > 4096 else None                               # many of them: as a matrix, picking them one by one would need far more memory
        self.ov = None if self.big is not None else self.ov
        self.Z = q.to(torch.int8)
        self.c0 = torch.exp2(torch.from_numpy(p["colb"].astype(np.float32)).cuda() / 16 - 8)
        self.d = nn.Parameter(torch.zeros(self.ns, self.m, device="cuda"))

    def steps(self):
        return self.r0 * (1 + self.d)

    def forward(self, x):
        x, R, y = x * self.c0.to(DT), self.steps(), 0
        for s in range(self.ns):
            a, b = s * self.seg, min(self.n, s * self.seg + self.seg)
            u = F.linear(x[..., a:b], self.Z[:, a:b].to(DT) if self.big is None else self.Z[:, a:b].to(DT) + self.big[:, a:b])
            if self.ov is not None:
                k = (self.ov[1] >= a) & (self.ov[1] < b)
                u = u.index_add(-1, self.ov[0][k], x[..., self.ov[1][k]] * self.ov[2][k].to(DT))
            y = y + u * R[s].to(DT)
        return y


class Part(nn.Module):
    """One of the original matrices: some rows of a stack, plus a bias that may be trained."""
    last = [None, None, None]           # several parts share one product

    def __init__(self, box, a, b, bias, free):
        super().__init__()
        self.__dict__["box"], self.a, self.b, self.b0 = box, a, b, None if bias is None else bias.detach().float()
        self.d = nn.Parameter(torch.zeros(b - a, device="cuda")) if free or bias is not None else None
        self.size = None

    def forward(self, x):
        l = Part.last
        if l[0] is not self.box or l[1] is not x:
            l[:] = [self.box, x, self.box(x)]
        y = l[2][..., self.a:self.b]
        if self.b >= self.box.last:
            l[:] = [None] * 3
        if self.d is None:
            return y
        if self.size is None and y.numel():           # an expert may get no words in a batch
            self.size = y.detach().float().pow(2).mean().sqrt().clamp(min=1e-6).item()        # biases move in units of the output size
        return y + self.bias().to(DT)

    def bias(self):
        return self.d * (self.size or 0) + (0 if self.b0 is None else self.b0)


class Rel:
    """A norm (or another small vector) trained as w * (1 + d)."""

    def __init__(self, mod, name, w):
        self.mod, self.name, self.w = mod, name, w.detach().float()
        self.d = torch.zeros_like(self.w, requires_grad=True)
        del mod._parameters[name]
        self.set()

    def value(self):
        return self.w * (1 + self.d)

    def set(self):
        setattr(self.mod, self.name, self.value().to(DT))


class Head:
    """The output table with its integers. Nothing is kept for the backward pass."""

    def __init__(self, t, block=32768):
        self.R, self.b, Z, a, ov, o = (t["R8"].float() * t["rs"][:, None]).cuda(), block, [], [], [], 0
        for p in t["packs"]:
            M = pack.Mat(p)
            z = M.dense(1)
            q = z.clamp(-127, 127)
            i, j = (z != q).nonzero().T
            ov.append((i + o, j, (z - q)[i, j]))
            Z.append(q.to(torch.int8))
            a.append(M.dense(2)[:, 0].clone())
            o += p["m"]
            del z, q, M
            torch.cuda.empty_cache()
        self.n = len(t["ids"])
        self.Z, self.a = torch.cat(Z), torch.cat(a)
        self.ov = [torch.cat(x) for x in zip(*ov)]

    def fwd(self, x):
        c = x.float() @ self.R.T
        s = c.abs().amax().clamp(min=1e-9)
        h = (c / s).half()
        z = torch.cat([F.linear(h, self.Z[i:i + self.b].half()).float() for i in range(0, len(self.Z), self.b)], 1) * s
        i, j, v = self.ov
        return (z.index_add_(1, i, c[:, j] * v) * self.a)[:, :self.n]

    def bwd(self, g):
        g = F.pad(g, (0, len(self.Z) - self.n)) * self.a
        c = torch.zeros(len(g), len(self.R), device="cuda")
        for i in range(0, len(self.Z), self.b):
            c += (g[:, i:i + self.b].to(DT) @ self.Z[i:i + self.b].to(DT)).float()
        i, j, v = self.ov
        return c.index_add_(1, j, g[:, i] * v) @ self.R


class HeadFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, H):
        ctx.H = H
        ctx.dt = x.dtype
        return H.fwd(x)

    @staticmethod
    def backward(ctx, g):
        return ctx.H.bwd(g.float()).to(ctx.dt), None


class HeadMod(nn.Module):
    def __init__(self, H, bias=None):
        super().__init__()
        self.H, self.weight = H, torch.empty(0, device="cuda", dtype=DT)

    def forward(self, x):
        return HeadFn.apply(x.reshape(-1, x.shape[-1]), self.H).view(*x.shape[:-1], -1)


class Tuner:
    """M: the original model's frame. layers: coded matrices. fit, te: sample texts and the original's predictions on them."""

    def __init__(self, M, layers, tables, embed, fit, te, keep, say=print, bs=2, seed=0):
        self.M, self.say, self.bs = M, say, bs
        D = M.emb.weight.shape[1]
        self.boxes, self.parts, self.rels = {}, {}, {}
        for l in range(M.NL):
            L = M.load(l)
            for k, (p, s) in enumerate(layers[l]):
                box, o = Ints(p), 0
                box.last = sum(s["sizes"])
                for n, m in zip(s["names"], s["sizes"]):
                    old = L.get_submodule(n)
                    q = Part(box, o, o + m, old.bias, m == D and len(s["names"]) == 1 and ".experts." not in n)     # experts get no new bias
                    setattr(L.get_submodule(n.rpartition(".")[0]) if "." in n else L, n.rpartition(".")[2], q)
                    self.parts[f"{M.lname}.{l}.{n}"] = q
                    o += m
                self.boxes[f"{l}.{k}"] = box
            for n, m in list(L.named_modules()):
                for a, w in list(m._parameters.items()):
                    if w is not None and w.dim() == 1 and not isinstance(m, (Part, Ints)):
                        self.rels.setdefault(l, {})[f"{M.lname}.{l}.{n}.{a}"] = Rel(m, a, w)
            torch.cuda.empty_cache()
        for n, m in list(M.m.named_modules()):
            if not n.startswith(M.lname + "."):
                for a, w in list(m._parameters.items()):
                    if w is not None and w.dim() == 1 and m is not M.head:
                        self.rels.setdefault(-1, {})[f"{n}.{a}"] = Rel(m, a, w)
        M.m.set_input_embeddings(embed)
        M.m.set_output_embeddings(HeadMod(Head(tables[-1])))
        M.emb = M.head = None
        M.any_id = int(keep[0])
        torch.cuda.empty_cache()
        self.ids, self.mask, self.kind = fit["ids"].long(), fit["mask"], fit["kind"]
        self.tr = torch.nonzero(~fit["held"] & (te["at"][1:] > te["at"][:-1]))[:, 0]
        self.held = {}
        for name, k, n in (("chat", (0,), 6), ("coding", (1,), 6), ("text", (2, 3), 4)):
            i = torch.nonzero(fit["held"] & torch.isin(self.kind, torch.tensor(k)))[:n, 0]
            if len(i):
                self.held[name] = i
        pos = torch.full((int(max(keep.max(), te["i"].max())) + 1,), -1)
        pos[keep] = torch.arange(len(keep))
        i, v = pos[te["i"].long()], te["l"].float()
        lost = (v.exp() * (i < 0)).sum(1, keepdim=True).clamp(max=.9)                # what the original gives to dropped words is spread over the others
        self.te = dict(i=i.clamp(min=0).int(), l=torch.where(i < 0, -60., v - torch.log1p(-lost)).half(), at=te["at"])
        self.rng, self.order = np.random.default_rng(seed), []
        n = [sum(p.numel() for p in g) for g in self.groups()]
        say(f"tuning {n[0] / 1e6:.2f} M row steps, {n[1] / 1e6:.2f} M norm values and {n[2] / 1e6:.2f} M biases; {torch.cuda.memory_allocated() >> 20} MB on the card")

    def groups(self):
        return [b.d for b in self.boxes.values()], [r.d for g in self.rels.values() for r in g.values()], [p.d for p in self.parts.values() if p.d is not None]

    def set(self, l):
        for r in self.rels.get(l, {}).values():
            r.set()

    def step(self, ix, train=True):
        """One pass over some texts, and the gradients layer by layer. Returns the summed loss and the number of scored words."""
        M, a = self.M, self.te["at"]
        m = self.mask[ix].cuda()
        ti, tl = (torch.cat([self.te[k][a[i]:a[i + 1]] for i in ix.tolist()]).cuda() for k in "il")
        with torch.no_grad():
            self.set(-1)
            h, calls = M.start(self.ids[ix])
            hs = []
            for l in range(M.NL):
                self.set(l)
                hs.append(h)
                h = M.layer(l, h, calls[l])
        kl, gx = self.loss(h[m].float(), ti, tl, train)
        if train:
            g = torch.zeros(h.shape, device="cuda")
            g[m] = gx
            for l in range(M.NL - 1, -1, -1):
                x = hs.pop().detach().requires_grad_(True)
                with torch.enable_grad():
                    self.set(l)
                    y = M.layer(l, x, calls[l])
                    (y.float() * g).sum().backward()
                g = x.grad.float()
        return kl, len(ti)

    def loss(self, x, ti, tl, train, chunk=64):
        """KL(original || compressed) on the original's most likely words plus one bucket for the rest."""
        tot, gx = 0.0, torch.zeros_like(x)
        for i in range(0, len(x), chunk):
            u = x[i:i + chunk].detach().requires_grad_(train)
            with torch.set_grad_enabled(train):
                self.set(-1)
                z = self.M.finish(u)
                t = tl[i:i + chunk].float()
                q, p = z.gather(1, ti[i:i + chunk].long()) - z.logsumexp(1, keepdim=True), t.exp()
                a, b = (1 - p.sum(1)).clamp(min=1e-6), (1 - q.exp().sum(1)).clamp(min=1e-6)
                l = ((p * (t - q)).sum(1) + a * (a.log() - b.log())).sum()
                if train:
                    (l / len(x)).backward()
                    gx[i:i + chunk] = u.grad
            tot += l.item()
        return tot, gx

    def check(self):
        """Loss on texts that are not trained on."""
        r = {}
        for k, ix in self.held.items():
            o = [self.step(ix[i:i + self.bs], False) for i in range(0, len(ix), self.bs)]
            r[k] = sum(a for a, _ in o) / sum(b for _, b in o)
        return r

    def fit(self, minutes=20, lr=(3e-4, 3e-4, 3e-4), warm=20, every=100, save=None, steps=None):
        gs = [dict(params=list(p), lr=r, base=r) for p, r in zip(self.groups(), lr)]
        opt, t0, k, run = torch.optim.Adam(gs, betas=(.9, .98), eps=1e-12), time.time(), 0, None
        show = lambda r: ", ".join(f"{a} {b:.4f}" for a, b in r.items())
        first = last = self.check()
        self.say(f"loss on unseen texts before tuning: {show(first)}")
        t0 = time.time()
        while (time.time() - t0 < minutes * 60) if steps is None else k < steps:
            if len(self.order) < self.bs:
                self.order = self.rng.permutation(len(self.tr)).tolist()
            part = (time.time() - t0) / (minutes * 60) if steps is None else k / steps
            for g in opt.param_groups:
                g["lr"] = g["base"] * min(1, (k + 1) / warm) * .5 * (1 + math.cos(math.pi * min(1, part)))
            opt.zero_grad()
            kl, n = self.step(self.tr[[self.order.pop() for _ in range(self.bs)]])
            opt.step()
            k += 1
            run = kl / max(1, n) if run is None else .95 * run + .05 * kl / max(1, n)
            if k % every == 0:
                last = self.check()
                self.say(f"step {k} ({(time.time() - t0) / k:.1f} s each): training loss {run:.4f}; unseen texts: {show(last)}")
                if save:
                    save(self.result())
        last = self.check()
        self.say(f"after {k} steps: {show(last)} (before: {show(first)}); most graphics memory used {torch.cuda.max_memory_allocated() >> 20} MB")
        if save:
            save(self.result())
        return first, last

    @torch.no_grad()
    def result(self):
        """New row steps per matrix, and the trained small tensors."""
        return dict(steps={k: b.steps().reshape(-1).cpu() for k, b in self.boxes.items()}, rest={k: r.value().cpu() for g in self.rels.values() for k, r in g.items()} | {k + ".bias": p.bias().cpu() for k, p in self.parts.items() if p.d is not None})
