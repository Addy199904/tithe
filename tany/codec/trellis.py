"""Trellis quantizer for weight matrices.

Every weight becomes a small integer. The choice weighs the bits it costs against the damage it does, and earlier
rounding errors are cancelled along the inputs (H) and across the outputs (G).
"""
import math
import os

import torch

from . import C0, CPO, ESCB, KM, MU, NCTX, NOISE, NSYM, RAWB, kernels, ptr, sigma

B, LOOK = 96, 32             # columns per search window, of which the last 32 only look ahead
WIDE = 12288                 # matrices wider than this are factored in place (two copies of an 18944-wide one do not fit 4 GB)
BIG = 50_000_000             # coded matrices with more numbers than this avoid full-size temporaries (7B: 68 and 136 million; 1.5B at most 27.5)


def chol_(A, block=1024):
    """Lower Cholesky factor of the symmetric matrix A, written over A, which is used up (also when it fails).
    One copy plus one panel of memory instead of two copies. Right-looking blocks: factor the diagonal block, solve the
    panel below it, subtract the panel's product from the rest, one column block at a time. Falls back to the CPU when
    the card has no room even for the panel (or with TITHE_CHOL_CPU=1). Raises ArithmeticError if A is not positive definite."""
    n = len(A)
    free = torch.cuda.mem_get_info(A.device)[0] + torch.cuda.memory_reserved(A.device) - torch.cuda.memory_allocated(A.device) if A.is_cuda else 0
    if not A.is_cuda or os.environ.get("TITHE_CHOL_CPU") or free < 3 * 4 * block * n + (64 << 20):
        L, info = torch.linalg.cholesky_ex(A.cpu())
        if int(info):
            raise ArithmeticError("not positive definite")
        A.copy_(L)
        return A
    for k in range(0, n, block):
        e = min(n, k + block)
        L, info = torch.linalg.cholesky_ex(A[k:e, k:e])
        if int(info):
            raise ArithmeticError("not positive definite")
        A[k:e, k:e] = L
        A[k:e, e:] = 0
        if e < n:
            X = torch.linalg.solve_triangular(L.T, A[e:, k:e], upper=True, left=False)      # X L^T = panel
            A[e:, k:e] = X
            for j in range(e, n, block):
                f = min(n, j + block)
                A[j:, j:f] -= X[j - e:] @ X[j - e:f - e].T
            del X
    return A


def flip_(C, step=1024):
    """C.flip(0, 1) in place, block rows swapped pairwise (an even number of rows)."""
    m = len(C)
    for i in range(0, m // 2, step):
        e = min(m // 2, i + step)
        t = C[i:e].flip(0, 1).clone()
        C[i:e] = C[m - e:m - i].flip(0, 1)
        C[m - e:m - i] = t
    return C


class UDU:
    """H = U diag(D) U^T, kept as the Cholesky factor of the index-reversed matrix so that large ones need no flipped copies."""

    def __init__(self, Hrev):
        if len(Hrev) > WIDE:
            L = chol_(Hrev)                     # Hrev is used up
        else:
            L, info = torch.linalg.cholesky_ex(Hrev)
            if int(info):
                raise ArithmeticError("not positive definite")
        self.L, self.n = L, L.shape[0]
        self.d = L.diagonal().flip(0).clone()
        self.D = self.d ** 2

    def block(self, l0, l1, j0, j1):
        n = self.n
        return self.L[n - l1:n - l0, n - j1:n - j0].flip(0, 1) / self.d[None, j0:j1]

    def fbpower(self, b):
        """How much quantization noise is fed forward into each column."""
        out = torch.zeros(self.n, device=b.device)
        for j in range(0, self.n, 1024):
            e = min(self.n, j + 1024)
            out[j:e] = (torch.triu(self.block(0, e, j, e), 1 - j) * b[:e, None] / b[None, j:e]).pow(2).sum(0)
        return out


class RowFB:
    """Shaping across outputs. G = V Gamma V^T in blocks of rows; a block aims at its weights plus the errors earlier blocks left."""

    def __init__(self, G, rb=64, shrink=0.3, seed=0):
        m = len(G)
        self.rb = rb
        self.perm = p = torch.randperm(m, generator=torch.Generator().manual_seed(seed)).to(G.device)
        d = G.diagonal().double().clone()
        G = G.double()[p][:, p] * (1 - shrink)
        G.diagonal().copy_(d[p] * (1 + 1e-6) + 1e-30)
        L, info = torch.linalg.cholesky_ex(G.flip(0, 1))
        if int(info):
            raise ArithmeticError("not positive definite")
        Uc = L.flip(0, 1)
        dd = Uc.diagonal().clone()
        V, gam = Uc / dd[None], dd ** 2
        out, g2 = torch.zeros_like(V), torch.empty_like(dd)
        for s in range(0, m, rb):        # rows of one block run in parallel, so their couplings are folded into their weights
            e = min(m, s + rb)
            T = V[s:e, s:e]
            g2[s:e] = ((T * gam[None, s:e]) @ T.T).diagonal()
            if s:
                out[:s, s:e] = torch.linalg.solve_triangular(T, V[:s, s:e], upper=True, left=False)
        self.V = out.float()
        self.g = torch.empty(m, device=G.device)
        self.g[p] = g2.float()

    def prep(self, a):
        self.Vn = self.V * a[:, None] / a[None, :]

    def power(self):
        return self.Vn.pow(2).sum(0)

    def feed(self, r0, r1, E):
        return self.Vn[:r0, r0:r1].T @ E[:r0]


class NeuronFB:
    """RowFB for thousands of neurons in single precision. C: normalised coupling (unit diagonal, rows in the order perm, consumed)."""

    def __init__(self, C, g, perm, rb=128):
        m = len(g)
        self.rb, self.perm = rb, perm
        for i in range(0, m // 2, 1024):
            e = min(m // 2, i + 1024)
            t = C[i:e].flip(0, 1).clone()
            C[i:e] = C[m - e:m - i].flip(0, 1)
            C[m - e:m - i] = t
        if m > WIDE:                            # factored in place, then flipped back: the same V without a second copy
            V = flip_(chol_(C))
        else:
            L, info = torch.linalg.cholesky_ex(C)
            if int(info):
                raise ArithmeticError("not positive definite")
            V = C
            for i in range(0, m, 1024):
                V[i:i + 1024] = L[m - min(m, i + 1024):m - i].flip(0, 1)
            del L
        dd = V.diagonal().clone()
        V /= dd[None]
        gam, g2 = dd ** 2, torch.empty_like(dd)
        for s in range(0, m, rb):
            e = min(m, s + rb)
            T = V[s:e, s:e].clone()
            g2[s:e] = ((T * gam[None, s:e]) @ T.T).diagonal()
            if s:
                V[:s, s:e] = torch.linalg.solve_triangular(T, V[:s, s:e], upper=True, left=False)
            V[s:, s:e] = 0
        if m > WIDE:                            # an 18944-wide V (0.68 GB in half precision) waits in pinned RAM; blocks go to the card when used
            V = V.cpu()
            del C
            torch.cuda.empty_cache()
            self.V = V.half().pin_memory()
        else:
            self.V = V.half()
        self.s = g[perm].sqrt()
        self.g = torch.empty(m, device=g.device)
        self.g[perm] = g[perm] * g2

    def prep(self, a):
        self.r = self.s * a

    def v(self, r0, c0, c1):
        """V[:r0, c0:c1] on the card, in single precision."""
        return self.V[:r0, c0:c1].to(self.r.device).float()

    def power(self):
        b, m = self.rb, len(self.r)
        return torch.cat([(self.v(m, i, i + b) * self.r[:, None]).pow(2).sum(0) / self.r[i:i + b] ** 2 for i in range(0, m, b)])

    def feed(self, r0, r1, E):
        return ((self.v(r0, r0, r1) * self.r[:r0, None]).T @ E[:r0]) / self.r[r0:r1, None]


_rates = {}


def prior_rates(beta=1.6, device="cuda"):
    """Code lengths [class * 2 + quantizer, symbol] for values with a generalized Gaussian spread of the class scale."""
    if beta not in _rates:
        x = torch.linspace(-40, 40, 160001, device=device, dtype=torch.float64)
        al = math.sqrt(math.gamma(1 / beta) / math.gamma(3 / beta))
        c = torch.cumsum(torch.exp(-(x.abs() / al) ** beta), 0)
        c = c / c[-1]
        F = lambda v: c[((v.clamp(-39.9, 39.9) + 40) * 2000).round().long()]
        out = torch.zeros(NCTX * 2, NSYM, device=device, dtype=torch.float64)
        hi = torch.arange(-KM, KM + 1, device=device, dtype=torch.float64)
        for k in range(NCTX):
            s, b = sigma(k), RAWB[k]
            for q in (0, 1):
                p = F(((hi + 1) * (1 << b) * 2 - 1 - q) / s) - F((hi * (1 << b) * 2 - 1 - q) / s)
                out[k * 2 + q, :-1] = p
                out[k * 2 + q, -1] = (1 - p.sum()).clamp(min=0)
        out = out.clamp(min=2e-5)
        _rates[beta] = (-torch.log2(out / out.sum(1, keepdim=True))).float()
    return _rates[beta]


def states(K, seg=None):
    """Quantizer type (0 or 1) in force at every position, replaying the trellis along each row."""
    m, n = K.shape
    Q = torch.empty(m, n, dtype=torch.int8, device=K.device)
    kernels("trellis").launch("tq_states", (m + 127) // 128, 128, *ptr(K, Q), m, n, seg or n)
    return Q


def _ms(X, r=None, c=None, dim=1, step=512):
    """Mean of squares of X / r[:, None] / c[None] along dim, 512 rows at a time (no full-size temporaries)."""
    out = torch.zeros(len(X) if dim == 1 else X.shape[1], device=X.device)
    for i in range(0, len(X), step):
        x = X[i:i + step]
        if r is not None:
            x = x / r[i:i + step, None]
        if c is not None:
            x = x / c[None]
        if dim == 1:
            out[i:i + step] = x.pow(2).mean(1)
        else:
            out += x.pow(2).sum(0)
    return out if dim == 1 else out / len(X)


def _twokq(K, Q, step=1024):
    """2 K - Q in single precision, 1024 rows at a time (exact: both are small integers)."""
    Z = torch.empty(K.shape, device=K.device)
    for i in range(0, len(K), step):
        Z[i:i + step] = 2 * K[i:i + step].float() - Q[i:i + step].float()
    return Z


def classes_wide(X, it=3, rpow=0.0, cpow=0.0, colfix=None):
    """classes() for matrices with more than BIG numbers, the same model with the means taken in pieces."""
    if colfix is not None:
        c2 = 2.0 ** ((colfix.float() - C0) * 2 / CPO)
        r2 = _ms(X, c=c2.sqrt()) + (rpow / c2.mean() if torch.is_tensor(rpow) else 0)
        top = min(48, NCTX - 1 - int(colfix.max()))
        return torch.round(CPO * 0.5 * torch.log2(r2.clamp(min=1e-12))).clamp(0, top).to(torch.uint8), colfix
    r = _ms(X).sqrt().clamp(min=1e-4)
    for _ in range(it):
        c = _ms(X, r=r, dim=0).sqrt().clamp(min=1e-4)
        r = _ms(X, c=c).sqrt().clamp(min=1e-4)
    if torch.is_tensor(rpow) or torch.is_tensor(cpow):
        r2, c2 = r ** 2, c ** 2
        r, c = (r2 + rpow / c2.mean()).sqrt(), (c2 + cpow / r2.mean()).sqrt()
    mx = r.max()
    rowc = torch.round(CPO * torch.log2(r / mx) + 40).clamp(0, 40)
    colc = torch.round(CPO * torch.log2(c * mx) + C0 - 40).clamp(0, NCTX - 41)
    colc = torch.maximum(colc, colc.max() - 50)
    return rowc.to(torch.uint8), colc.to(torch.uint8)


def classes(X, it=3, rpow=0.0, cpow=0.0, colfix=None):
    """Separable scale model sigma_ij = r_i c_j of the integers to be coded, on a quarter-octave grid: (row class, column class)."""
    if X.numel() > BIG:
        return classes_wide(X, it, rpow, cpow, colfix)
    if colfix is not None:           # columns already fixed by a stacked partner matrix
        c2 = 2.0 ** ((colfix.float() - C0) * 2 / CPO)
        r2 = (X.pow(2) / c2[None]).mean(1) + (rpow / c2.mean() if torch.is_tensor(rpow) else 0)
        top = min(48, NCTX - 1 - int(colfix.max()))
        return torch.round(CPO * 0.5 * torch.log2(r2.clamp(min=1e-12))).clamp(0, top).to(torch.uint8), colfix
    r = X.pow(2).mean(1).sqrt().clamp(min=1e-4)
    for _ in range(it):
        c = (X / r[:, None]).pow(2).mean(0).sqrt().clamp(min=1e-4)
        r = (X / c[None]).pow(2).mean(1).sqrt().clamp(min=1e-4)
    if torch.is_tensor(rpow) or torch.is_tensor(cpow):
        r2, c2 = r ** 2, c ** 2
        r, c = (r2 + rpow / c2.mean()).sqrt(), (c2 + cpow / r2.mean()).sqrt()
    mx = r.max()
    rowc = torch.round(CPO * torch.log2(r / mx) + 40).clamp(0, 40)
    colc = torch.round(CPO * torch.log2(c * mx) + C0 - 40).clamp(0, NCTX - 41)
    colc = torch.maximum(colc, colc.max() - 50)          # at most 92 classes, so that the lookup tables fit the card's fast memory
    return rowc.to(torch.uint8), colc.to(torch.uint8)


def histogram(K, Q, rowc, colc):
    """Symbol counts per class and the number of raw bits."""
    h = torch.zeros(NCTX * 2 * NSYM, device=K.device)
    raw, tb = 0, torch.tensor(RAWB, device=K.device)
    st = max(1, (1 << 22) // K.shape[1])
    for i in range(0, len(K), st):
        ctx = (rowc[i:i + st].long()[:, None] + colc.long()[None]).clamp(max=NCTX - 1)
        rb = tb[ctx]
        hi = K[i:i + st].long() >> rb
        esc = hi.abs() > KM
        sym = torch.where(esc, NSYM - 1, hi + KM)
        h += torch.bincount(((ctx * 2 + Q[i:i + st].long()) * NSYM + sym).flatten(), minlength=NCTX * 2 * NSYM)
        raw += (rb * ~esc).sum().item() + esc.sum().item() * ESCB
    return h.view(NCTX * 2, NSYM), raw


def hist_bits(h, raw=0.0):
    p = h / h.sum(1, keepdim=True).clamp(min=1)
    return -(h * torch.log2(p.clamp(min=1e-12))).sum().item() + raw


def hist_rates(h, prior, w=8.0):
    """Code lengths from counts, smoothed towards the prior."""
    p = (h + w * 2.0 ** (-prior)) / (h.sum(1, keepdim=True) + w)
    return -torch.log2(p.clamp(min=6e-5))


class Result:
    pass


@torch.no_grad()
def quantize(W, UD, a, b, seg=None, passes=2, rows=None, colfix=None, mu=MU):
    """W: m x n weights; the step of weight (i, j) is a_i b_j. rows: shaping across outputs, or None."""
    m, n = W.shape
    dev, seg = a.device, seg or n
    p = rows.perm if rows else None
    ap = a[p] if rows else a
    W = W.to(dev)                     # a 7B matrix may wait in RAM; its card copy lives only for the next line
    Wn = (W[p] if rows else W) / ap[:, None] / b[None]
    del W
    rb = rows.rb if rows else m
    nb = (m + rb - 1) // rb
    if rows:
        rows.prep(ap)
    wins, j = [], 0
    while j < n:                      # (first column, width, columns to commit, trellis restarts here)
        end = min(n, (j // seg + 1) * seg)
        B1 = min(B, end - j)
        cm = B1 if j + B1 == end else min(B - LOOK, B1)
        wins.append((j, B1, cm, int(j % seg == 0)))
        j += cm
    nw = len(wins)
    Ub = torch.zeros(nw, B, B, device=dev)
    wt = torch.tensor(wins, dtype=torch.int32, device=dev)
    for c, (j, B1, cm, _) in enumerate(wins):
        Ub[c, :B1, :B1] = torch.triu(UD.block(j, j + B1, j, j + B1) * b[j:j + B1, None] / b[None, j:j + B1], 1)
    rawb, rates = torch.tensor(RAWB, dtype=torch.uint8, device=dev), prior_rates(device=dev)
    rowc, colc = classes(Wn, rpow=NOISE * rows.power() if rows else 0.0, cpow=NOISE * UD.fbpower(b), colfix=colfix)
    T, F, Eo = (torch.empty(m, B, device=dev) for _ in range(3))
    Ko = torch.empty(m, B, dtype=torch.int16, device=dev)
    st = torch.zeros(m, dtype=torch.uint8, device=dev)
    K = torch.empty(m, n, dtype=torch.int16, device=dev)
    Es = torch.empty(m, n, device=dev)
    Et = torch.empty(m, n, device=dev) if rows else None
    mod = kernels("trellis")
    for ps in range(passes):
        for t in range(nw + 2 * (nb - 1)):          # a wave: later row blocks follow two windows behind
            A = [(k, t - 2 * k) for k in range(nb) if 0 <= t - 2 * k < nw]
            act, X = [-1] * nb, {}
            for k, c in A:
                r0, r1, (j, B1, cm, _) = k * rb, min(m, k * rb + rb), wins[c]
                act[k] = c
                T[r0:r1, :B1] = Wn[r0:r1, j:j + B1]
                if k:
                    X[k] = rows.feed(r0, r1, Et[:, j:j + B1])
                    T[r0:r1, :B1] += X[k]
                F[r0:r1, :B1] = Es[r0:r1, :j] @ (UD.block(0, j, j, j + B1) * b[:j, None] / b[None, j:j + B1]) if j else 0
            at = torch.tensor(act, dtype=torch.int32, device=dev)
            mod.launch("tq_wave", (m + 127) // 128, 128, *ptr(T, F, Ub, wt, at, rates, rowc, colc, rawb, st, Ko, Eo), m, rb, NCTX, float(mu))
            for k, c in A:
                r0, r1, (j, B1, cm, _) = k * rb, min(m, k * rb + rb), wins[c]
                K[r0:r1, j:j + cm] = Ko[r0:r1, :cm]
                Es[r0:r1, j:j + cm] = Eo[r0:r1, :cm]
                if rows:
                    Et[r0:r1, j:j + cm] = Eo[r0:r1, :cm] - (X[k][:, :cm] if k else 0)
        Q = states(K, seg)
        if ps < passes - 1:
            if m * n > BIG:                           # in place: on a 4 GB card every m x n copy of a 7B matrix counts
                torch.cuda.empty_cache()
                Z = _twokq(K, Q)
                rowc, colc = classes(Z, colfix=colfix)
                del Z
            else:
                rowc, colc = classes(2 * K.float() - Q.float(), colfix=colfix)
            rates = hist_rates(histogram(K, Q, rowc, colc)[0], prior_rates(device=dev))
    R = Result()
    R.hist, R.raw = histogram(K, Q, rowc, colc)
    if m * n > BIG:
        torch.cuda.empty_cache()
        What = _twokq(K, Q).mul_(ap[:, None]).mul_(b[None])
    else:
        What = (2 * K.float() - Q.float()) * ap[:, None] * b[None]
    if rows:
        ip = torch.argsort(p)
        K, Q, rowc, What = K[ip], Q[ip], rowc[ip], What[ip]
    R.K, R.Q, R.rowc, R.colc, R.What = K, Q, rowc, colc, What
    return R


@torch.no_grad()
def quantize_table(X, passes=4, mu=MU):
    """Independent rows without error feedback, for word tables. X: m x n in units of the step."""
    m, n = X.shape
    K = torch.empty(m, n, dtype=torch.int16, device="cuda")
    Q = torch.zeros(m, n, dtype=torch.int8, device="cuda")
    raw, rates, X = torch.tensor(RAWB, dtype=torch.uint8, device="cuda"), prior_rates(), X.contiguous()
    rowc, colc = classes(X)
    for p in range(passes):
        kernels("table").launch("tab", (m + 127) // 128, 128, *ptr(X, None, rates, rowc, colc, raw, K, Q), m, n, NCTX, float(mu), 0)
        torch.cuda.synchronize()
        if p < passes - 1:
            rowc, colc = classes(2 * K.float() - Q.float())
            rates = hist_rates(histogram(K, Q, rowc, colc)[0], prior_rates())
    h, rw = histogram(K, Q, rowc, colc)
    return K, Q, rowc, colc, 2 * K.float() - Q.float(), hist_bits(h, rw)
