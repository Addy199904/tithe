"""What matters to the model.

A backward pass over some texts shows how strongly the next-word prediction reacts to every matrix output (G).
A forward pass over all texts shows what the inputs look like (H). An error E in a matrix then costs about tr(G E H E^T) / 2.
"""
import os
import re

import torch
import torch.nn.functional as F

from . import card
from .hf import Experts, Unsupported, routed
from .codec.trellis import WIDE

FULL = 4096                 # up to this many outputs the full matrix G is kept, beyond it only its diagonal
CAP = 400_000               # positions used for very wide inputs
NX = 10240                  # inputs of the MLP kept for shaping across neurons
TOP = 48                    # most likely next words kept per position, as the target for tuning
BLEND = 256                 # an expert's input statistics are mixed with those of all experts as if from this many more words


def part(n):
    """The same matrix in all experts of a layer gets one name: mlp.experts.N.up_proj."""
    return re.sub(r"\.experts\.\d+\.", ".experts.N.", n)


def classes(ids, mask, special):
    """0 = first token, 1 = chat format, 2 = prompt, 3 = position whose next word is scored."""
    s = torch.isin(ids, special)
    t = s.clone()
    t[:, 1:] |= s[:, :-1]
    t[:, 2:] |= s[:, :-2]
    c = torch.where(mask, 3, 2)
    c[t & ~mask] = 1
    c[:, 0] = 0
    return c


def squeeze(H):
    """A symmetric matrix for storage: correlations in half precision, upper triangle only, and the diagonal in single precision."""
    d, n = H.diagonal().clamp(min=1e-30).sqrt(), len(H)
    return dict(n=n, d=d.cpu(), rows=[(H[i:i + 512, i:] / d[i:i + 512, None] / d[None, i:]).half().cpu() for i in range(0, n, 512)])


def expand(f, flip=False):
    """The full matrix again, on the card. flip: both indices reversed, as the factorisation wants it."""
    n, d = f["n"], f["d"].cuda()
    H = torch.empty(n, n, device="cuda")
    for k, r in enumerate(f["rows"]):
        i, j = k * 512, len(r)
        x = r.cuda().float() * d[i:i + j, None] * d[None, i:]
        x[:, :j] = torch.triu(x[:, :j]) + torch.triu(x[:, :j], 1).T
        a, b = slice(i, i + j), slice(i, n)
        if flip:
            x, a, b = x.flip(0, 1), slice(n - i - j, n - i), slice(0, n - i)
        H[a, b] = x
        H[b, a] = x.T
    return H


class Tap:
    """Watches the inputs or outputs of some matrices during a pass."""

    def __init__(self, layer, names, fn, inputs):
        self.h = []
        for n in names:
            m = layer.get_submodule(n)
            self.h.append(m.register_forward_pre_hook(lambda m, a, n=n: fn(n, a[0])) if inputs else m.register_forward_hook(lambda m, a, y, n=n: fn(n, y)))

    def __enter__(self):
        return self

    def __exit__(self, *a):
        for h in self.h:
            h.remove()


def same(a, b):
    """Are two sets of layer arguments equal?"""
    if torch.is_tensor(a):
        return torch.is_tensor(b) and a.shape == b.shape and torch.equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return isinstance(b, (list, tuple)) and len(a) == len(b) and all(map(same, a, b))
    return a is b or a == b


def gated(layer, names):
    """(gate, up, down, activation) if these two matrices form an MLP down(act(gate(x)) * up(x)). Found out by trying."""
    top = {n.rpartition(".")[0] for n in names}
    if len(names) != 2 or len(top) != 1:
        return None
    box = layer.get_submodule(top := top.pop())
    rest = [n for n, m in box.named_children() if isinstance(m, torch.nn.Linear) and f"{top}.{n}" not in names]
    if len(rest) != 1:
        return None
    a, b, d = (layer.get_submodule(n) for n in (*names, f"{top}.{rest[0]}"))
    x = torch.randn(1, 8, a.in_features, device="cuda", dtype=a.weight.dtype, generator=torch.Generator("cuda").manual_seed(0))
    with torch.no_grad():
        try:
            y = box(x).float()
            for f in ACT:
                for g, u, k in ((a, b, names), (b, a, names[::-1])):
                    if (d(ACT[f](g(x)) * u(x)).float() - y).norm() < .03 * y.norm():
                        return (*k, f"{top}.{rest[0]}", f)
        except (TypeError, RuntimeError):
            pass
    return None


ACT = {"silu": F.silu, "gelu_tanh": lambda x: F.gelu(x, approximate="tanh"), "gelu": F.gelu, "relu": F.relu}


def begin(M, ids, parts, h):
    """Hidden states before the first layer go to h. The layers' arguments usually depend only on the shape, then they are kept once."""
    calls = []
    for b in parts:
        x, c = M.start(ids[b].long())
        h[b] = x.cpu()
        calls.append(next((o for o in calls[:1] + calls[-1:] if same(o[0], c[0]) and same(o[-1], c[-1])), c))
    return calls


# ---------------------------------------------------------------- backward
class HeadTap:
    """Input and output of the output head."""

    def __init__(self, M):
        self.k = M.head.register_forward_hook(self.grab)

    def grab(self, m, a, y):
        self.x = a[0].detach()
        self.y = y


def react(M, l, L, gs, G, x, call, gy, cb):
    """Backward pass of some texts through layer l. Adds to the statistics in gs and G, returns the gradient at the layer's input."""
    out = {}

    def grab(n, y):
        y.retain_grad()
        out[n] = y, routed(L, n)
    x = x.cuda().detach().requires_grad_(True)
    with Tap(L, [n for q in gs for n in q["names"]], grab, False):
        y = M.layer(l, x, call)
    (y.float() * gy.cuda()).sum().backward()
    del y
    for k, q in enumerate(gs):
        got = [out.pop(n) for n in q["names"]]
        rows = got[0][1]                                    # an expert sees only the words sent to it
        c = cb if rows is None else cb[rows]
        gr = [(y.grad if y.grad is not None else torch.zeros_like(y)).float().flatten(0, -2) for y, _ in got]
        e = sum(a.pow(2).sum(1) / a.pow(2).sum().clamp(min=1e-30) for a in gr)          # every matrix of the group counts the same
        q["e"] = q.get("e", 0) + torch.zeros(4, device="cuda").index_add_(0, c, e)
        q["c"] = q.get("c", 0) + torch.bincount(c, minlength=4)
        gr = torch.cat(gr, 1)
        q["g"] = q.get("g", 0) + gr.pow(2).sum(0)
        if gr.shape[1] <= FULL and rows is None:          # experts keep only the diagonal: dozens of full matrices per layer would not fit
            G[k] = G[k] + gr.T @ gr
        del gr
    return x.grad.float().cpu()


def at_once(M, ids, most):
    """How many texts fit the card at once in a backward pass. Tried out with one and two texts in the largest layer."""
    l, use, room = max(range(M.NL), key=lambda l: sum(p.numel() for p in M.real[l].parameters())), [], card.limit()
    L = M.load(l)
    try:
        for n in (1, 2):
            x, c = M.start(ids[:n].long())
            gs = [dict(names=g) for g in M.groups(l, x, c[l])]
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            react(M, l, L, gs, [0] * len(gs), x, c[l], torch.ones(x.shape), torch.zeros(x.shape[0] * x.shape[1], dtype=torch.long, device="cuda"))
            use.append(torch.cuda.max_memory_allocated())
    except torch.cuda.OutOfMemoryError:
        pass
    M.drop(l)
    torch.cuda.empty_cache()
    if not use:
        raise Unsupported("The layers of this model are too large for this graphics card.")
    return 1 if len(use) < 2 else max(1, min(most, 1 + int((.9 * room - 150e6 - use[0]) / max(1, use[1] - use[0]))))


def outputs(M, ids, mask, special, batch=4, say=print, seed=0):
    """Reactions of the loss. Labels are drawn from the model's own prediction, so the result is its true curvature."""
    N, T = ids.shape
    cl = classes(ids, mask, special)
    S = dict(n=int(mask.sum()), layers=[None] * M.NL, h0=0, hh=0, nh=0, z=0)
    rng = torch.Generator("cuda").manual_seed(seed)
    one = M.start(ids[:1].long())
    D = one[0].shape[-1]
    per = max(1, int(.3 * card.ram_free() / (T * D * 2 * (M.NL + 1))))           # texts whose hidden states fit into RAM for all layers
    batch = min(per, at_once(M, ids, batch))
    per = per // batch * batch
    for lo in range(0, N, per):
        hi = min(N, lo + per)
        n, idp, mp, clp = hi - lo, ids[lo:hi], mask[lo:hi], cl[lo:hi]
        hs = torch.empty(M.NL + 1, n, T, D, dtype=torch.bfloat16)
        bt = [slice(i, min(n, i + batch)) for i in range(0, n, batch)]
        with torch.no_grad():
            calls = begin(M, idp, bt, hs[0])
            for l in range(M.NL):
                M.load(l)
                for b, c in zip(bt, calls):
                    hs[l + 1, b] = M.layer(l, hs[l, b].cuda(), c[l]).cpu()
                if S["layers"][l] is None:
                    S["layers"][l] = [dict(names=g) for g in M.groups(l, hs[l, :1].cuda(), one[1][l])]
                M.drop(l)
        g = torch.zeros(n, T, D)
        hd = HeadTap(M)
        for b in bt:
            m = mp[b]
            x, gx = hs[M.NL, b][m].cuda().float(), []
            for j in range(0, len(x), 128):
                xx = x[j:j + 128].detach().requires_grad_(True)
                z = M.finish(xx)
                p = z.detach().softmax(-1)
                y = torch.multinomial(p, 1, generator=rng)[:, 0]
                slope = torch.autograd.grad(z.sum(), hd.y, retain_graph=True)[0].float() if z.shape == hd.y.shape[1:] else 1
                F.cross_entropy(z, y, reduction="sum").backward()
                gx.append(xx.grad.cpu())
                S["z"] = S["z"] + (p * (1 - p) * (slope[0] if torch.is_tensor(slope) else slope) ** 2).sum(0)
                u = hd.x.reshape(-1, hd.x.shape[-1]).float()
                S["hh"] = S["hh"] + u.T @ u
                S["nh"] += len(u)
                del z, p, xx, u, slope
            k = torch.zeros(len(m), T, D)
            k[m] = torch.cat(gx)
            g[b] = k
        hd.k.remove()
        hd = None
        torch.cuda.empty_cache()
        for l in range(M.NL - 1, -1, -1):
            L, gs = M.load(l), S["layers"][l]
            G = [expand(q["G"]) if "G" in q else 0 for q in gs]
            for b, c in zip(bt, calls):
                torch.cuda.empty_cache()                # Windows has no expandable segments: free blocks left in pieces made a 7B batch fail (14 Dec); same numbers
                g[b] = react(M, l, L, gs, G, hs[l, b], c[l], g[b], clp[b].cuda().flatten())
            for q, x in zip(gs, G):
                if torch.is_tensor(x):
                    q["G"] = squeeze(x)
            M.drop(l)
            x = G = None
        for b in bt:
            x = g[b].cuda().view(-1, D)
            S["h0"] = S["h0"] + x.T @ x
        say(f"sensitivity: {hi} of {N} texts")
    for gs in S["layers"]:
        pool = {}                       # the experts of a layer share the weights of the classes: a rarely chosen one sees too few words
        for q in gs:
            if (p := part(q["names"][0])) != q["names"][0]:
                s = pool.setdefault(p, [0, 0])
                s[0], s[1] = s[0] + q["e"], s[1] + q["c"]
        for q in gs:
            e, c = pool.get(part(q["names"][0]), (q["e"], q["c"]))
            q.pop("e")
            e = e / c.clamp(min=1)
            mean = (e * c).sum() / c.sum().clamp(min=1)
            q["w"] = (e / mean if mean > 0 else torch.ones_like(e)).cpu()         # how much a position of each class counts
            q["g"], q["c"] = q["g"].cpu(), q["c"].cpu()
    for k in ("h0", "hh", "z"):
        S[k] = S[k].cpu()
    return S


# ---------------------------------------------------------------- forward
class Acc:
    """X^T X, upper blocks only, multiplied in half precision with every column scaled to the same size, and summed in single precision.
    dev "cpu": the sum is kept in main memory (experts: 64 of them per layer would not fit the card); the card still multiplies."""

    def __init__(self, n, dev="cuda"):
        self.n, self.H, self.c, self.b = n, torch.zeros(n, n, device=dev), 0, 512 if n > WIDE else 3072      # smaller pieces beside a wide H

    def add(self, X, count):
        s = X.norm(dim=0).clamp(min=1e-12) / 100
        Y = (X / s).half()
        self.c += count
        for i in range(0, self.n, self.b):
            self.H[i:i + self.b, i:] += ((Y[:, i:i + self.b].T @ Y[:, i:]).float() * s[i:i + self.b, None] * s[None, i:]).to(self.H.device)

    def get(self):
        return self.H.div_(max(1, self.c))           # only the upper triangle is right


def inputs(M, ids, mask, held, special, S, folder, batch=8, say=print):
    """Second moments of every matrix input, one layer at a time. Returns the most likely next words at all scored positions.
    Very wide models use fewer texts, so that the hidden states fit into RAM."""
    os.makedirs(folder, exist_ok=True)
    D, T = M.start(ids[:1].long())[0].shape[-1], ids.shape[1]
    batch = max(1, min(batch, 32768 // D))
    F = max(M.real[0].get_submodule(n).weight.shape[1] for n in M.linears(0))
    if F > WIDE:                                    # the MLP's activations of a batch must leave room for the F x F statistics
        batch = max(1, min(batch, int(4e8 // (8 * T * F))))
    fit, test = torch.nonzero(~held)[:, 0], torch.nonzero(held)[:, 0]
    room = max(48, int(.45 * card.ram_free() / (T * D * 2)) - len(test))
    if room < len(fit):
        say(f"only {room} of {len(fit)} sample texts are used, because more would not fit into RAM")
        fit = fit[torch.randperm(len(fit), generator=torch.Generator().manual_seed(0))[:room].sort()[0]]
    order = torch.cat([fit, test])
    where = torch.full((len(ids),), -1)
    where[order] = torch.arange(len(order))
    ids, mask = ids[order].long(), mask[order]
    nf, N = len(fit), len(order)
    cl = classes(ids, mask, special)
    rng = torch.Generator("cuda").manual_seed(0)
    bt = [slice(i, min(nf, i + batch)) for i in range(0, nf, batch)] + [slice(i, min(N, i + batch)) for i in range(nf, N, batch)]
    with torch.no_grad():
        h = torch.empty(N, T, D, dtype=torch.bfloat16)
        calls = begin(M, ids, bt, h)
        tables = [M.emb] + ([M.head] if M.head is not None and not M.tied else [])
        for x in tables:                # not needed until finish(): a 7B's word table and head take 2.2 GB beside an 18944-wide H (14 Dec)
            x.to("cpu")
        torch.cuda.empty_cache()
        for l in range(M.NL):
            L, acc, xs = M.load(l), {}, []
            first = {q["names"][0]: q for q in S["layers"][l]}
            for q in first.values():
                q["mlp"] = gated(L, q["names"])
            ex, tally = next((x for x in L.modules() if isinstance(x, Experts)), None), {}

            def grab(n, x):
                if x.shape[-1] > WIDE and routed(L, n) is None and not first[n].get("mlp"):
                    return grab_wide(n, x)
                q, X, rows = first[n], x.flatten(0, -2).float(), routed(L, n)
                w = q["w"].cuda()[cb if rows is None else cb[rows]]
                k = torch.ones(len(X), dtype=torch.bool, device="cuda") if X.shape[1] <= 4096 else torch.rand(len(X), device="cuda", generator=rng) < CAP / (nf * T)
                if n not in acc:
                    acc[n] = Acc(X.shape[1], "cuda" if rows is None else "cpu")
                acc[n].add(X[k] * w[k].sqrt()[:, None], int(k.sum()))
                if q.get("mlp") and rows is None and sum(map(len, xs)) < NX * 1.3:
                    xs.append(X[torch.rand(len(X), device="cuda", generator=rng) < w * NX * 1.1 / (nf * T)].half().cpu())
            def grab_wide(n, x):
                """The same sums for inputs wider than WIDE (the 18944 of Qwen 7B), without single-precision copies of the whole
                batch: the rows are chosen first, with the same random draw, and added 1024 at a time."""
                X = x.flatten(0, -2)
                w = first[n]["w"].cuda()[cb]
                k = torch.nonzero(torch.rand(len(X), device="cuda", generator=rng) < CAP / (nf * T))[:, 0]
                if n not in acc:
                    acc[n] = Acc(X.shape[1])
                for i in range(0, len(k), 1024):
                    j = k[i:i + 1024]
                    acc[n].add(X[j].float() * w[j].sqrt()[:, None], len(j))

            for b, c in zip(bt, calls):
                cb = cl[b].cuda().flatten()
                if ex is not None:
                    ex.tally = tally if b.start < nf else None
                if b.start < nf:
                    with Tap(L, first, grab, True):
                        h[b] = M.layer(l, h[b].cuda(), c[l]).cpu()
                else:
                    h[b] = M.layer(l, h[b].cuda(), c[l]).cpu()
            if ex is not None:
                ex.tally = None
                S.setdefault("moe", [None] * M.NL)[l] = dict(count=tally["count"].cpu(), reap=(tally["reap"] / tally["count"].clamp(min=1)).cpu(), words=tally["words"],
                                                       per_word=M.moe["per_word"])
            mix = {}                    # all experts of a layer together: what an expert that saw few words falls back on
            for n, a in acc.items():
                if part(n) != n:
                    s = mix.setdefault(part(n), [0, 0])
                    s[0], s[1] = s[0] + a.H, s[1] + a.c
            for k, n in enumerate(first):
                a = acc.pop(n)
                if part(n) in mix:
                    H, c = mix[part(n)]
                    if n.rpartition(".")[2] in ("gate_proj", "up_proj"):         # all experts read the same hidden states
                        a.H.add_(H, alpha=BLEND / max(1, c))
                    else:                                                       # its own neurons: only their typical size is shared
                        a.H.diagonal().add_(H.diagonal().mean() * BLEND / max(1, c))
                    a.c += BLEND
                torch.save(squeeze(a.get()), os.path.join(folder, f"h{l}_{k}.pt"))
            mix = a = None              # a would keep the last (widest) statistics of this layer on the card during the next one
            if xs:
                torch.save(torch.cat(xs)[:NX], os.path.join(folder, f"x{l}.pt"))
            M.drop(l)
            torch.cuda.empty_cache()
            say(f"inputs: layer {l + 1} of {M.NL}")
        for x in tables:
            x.to(M.device)
        I, V, at = [], [], [0]
        for i in where.tolist():                # back in the original order
            x = h[i][mask[i]] if i >= 0 else h[0][:0]
            for j in range(0, len(x), 256):
                v, ix = M.finish(x[j:j + 256].cuda().float()).log_softmax(-1).topk(TOP)
                I.append(ix.int().cpu())
                V.append(v.half().cpu())
            at.append(at[-1] + len(x))
    return dict(i=torch.cat(I), l=torch.cat(V), at=torch.tensor(at))
