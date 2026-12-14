"""Coding the matrices of the layers. One setting, lam, says how much extra loss one saved bit is worth, and it is the same everywhere."""
import math

import numpy as np
import torch

from . import measure
from .codec import C0, CPO, MU, NCTX, NOISE, TOPLEVEL, pack, trellis

DAMP, RDAMP, GFLOOR, SHRINK = .01, .01, .05, .3


def segment(m, n):
    """Columns per independently coded stretch. Short ones keep small matrices fast to decode."""
    return n if n <= 256 else 256 if m <= 256 else 512 if m <= 4608 and n <= 4096 else 1536


def colq(D):
    """Column steps on a 1/16-octave grid around the median: (steps, codes)."""
    b = D.rsqrt()
    c = torch.round(16 * torch.log2(b / b.median()) + 128).clamp(0, 255)
    return 2 ** (c / 16 - 8), c.to(torch.uint8)


def half(a):
    """Row steps as they are stored: half precision relative to their median."""
    s = a.median().item()
    return torch.from_numpy((a / s).clamp(1e-3, 1e4).cpu().numpy().astype(np.float16).astype(np.float32)).cuda() * s, s


class Group:
    """Matrices that share one input, stacked: their weights, how sensitive every output is, and the factorised input statistics."""

    def __init__(self, layer, q, S, hpath, shape=True):
        self.q, self.names = q, list(q["names"])
        self.mlp = q.get("mlp") if shape else None
        if self.mlp:
            self.names = list(self.mlp[:2])               # gate first
        W = [layer.get_submodule(n).weight.detach().float().cuda() for n in self.names]      # a 7B layer waits in RAM while it is coded
        self.sizes = [len(w) for w in W]
        g, o = {}, 0
        for n in q["names"]:
            k = layer.get_submodule(n).weight.shape[0]
            x = q["g"][o:o + k].cuda().float() / S["n"]
            g[n] = torch.maximum(x, GFLOOR * x.mean()).clamp(min=1e-20)
            o += k
        self.g = torch.cat([g[n] for n in self.names])
        self.pad = -sum(self.sizes) % 32
        self.W = torch.nn.functional.pad(torch.cat(W), (0, 0, 0, self.pad))
        self.g = torch.nn.functional.pad(self.g, (0, self.pad), value=self.g.mean().item())
        self.m, self.n = self.W.shape
        H = measure.expand(torch.load(hpath), flip=True)
        d = H.diagonal().clone()
        more = (2 if self.mlp or (self.n <= 4096 and len(self.names) == 2) else 1) * DAMP * d.mean() + 1e-12 + RDAMP * d
        while True:
            H.diagonal().copy_(d + more)
            try:
                self.UD = trellis.UDU(H)
                break
            except ArithmeticError:                       # rounding of the stored correlations
                more = more + torch.maximum(more, .01 * d)
                if self.n > trellis.WIDE:                 # a wide one was factored in place and is used up
                    H = measure.expand(torch.load(hpath), flip=True)
        self.more = more
        self.b, self.colb = colq(self.UD.D)
        self.med = (self.b * self.UD.D.sqrt()).median()

    def rows(self, S):
        """Shaping across the outputs, where the full curvature was measured."""
        if "G" not in self.q:
            return None
        k = self.m - self.pad
        G = torch.zeros(self.m, self.m, device="cuda")
        G[:k, :k] = measure.expand(self.q["G"]) / S["n"]
        G.diagonal().copy_(self.g)
        for s in (SHRINK, .6, .9):
            try:
                return trellis.RowFB(G, rb=128 if len(self.names) > 2 else 64, shrink=s)
            except ArithmeticError:
                pass
        return None

    def steps(self, g, lam, W=None):
        """Row steps. W: weights of these rows, to keep the integers small enough to be stored."""
        a = math.sqrt(2 * lam / MU) / g.sqrt() / self.med
        return a if W is None else torch.maximum(a, (W.abs() / self.b).amax(1) / (.75 * TOPLEVEL))

    # ------------------------------------------------------------ forecast
    def forecast(self, S, lams):
        """Expected (bits, loss) at every lam, from how large the integers will be."""
        r = self.rows(S)
        g = r.g if r else self.g
        a = self.steps(g, 1.0)
        if r:
            r.prep((a[r.perm]))
        X = self.W / a[:, None] / self.b[None]
        u = X.pow(2).mean(1).sqrt().clamp(min=1e-30)
        for _ in range(3):
            c = (X / u[:, None]).pow(2).mean(0).sqrt().clamp(min=1e-30)
            u = (X / c[None]).pow(2).mean(1).sqrt().clamp(min=1e-30)
        rp = torch.zeros(self.m, device="cuda")
        if r:
            rp[r.perm] = NOISE * r.power()
        return forecast(u ** 2, c ** 2, rp, NOISE * self.UD.fbpower(self.b), lams, shape=(self.m, self.n))

    # ------------------------------------------------------------ coding
    def code(self, S, lam, X=None, down=None, Go=None):
        """Returns (packed matrix, statistics). X, down, Go: samples and surroundings for shaping across neurons."""
        if self.mlp:
            return self.code_mlp(lam, X, down, Go)
        r = self.rows(S)
        a, s = half(self.steps(r.g if r else self.g, lam, self.W))
        seg = segment(self.m, self.n)
        big = self.m * self.n > trellis.BIG
        if big:                                   # 7B down_proj: the weights wait in RAM while the coder works on its scaled copy
            self.W = self.W.cpu()
            torch.cuda.empty_cache()
        R = trellis.quantize(self.W, self.UD, a, self.b, seg=seg, rows=r)
        if big:
            self.W = self.W.cuda()
        u = self.unshrink(self.W, R.What)
        a, R.What = a * u, R.What * u[:, None]
        p = pack.encode(R.K, R.Q, R.rowc, R.colc, a.repeat(-(-self.n // seg)), self.colb, s, seg)
        return p, self.result(R.What, self.cost(self.W - R.What, r))

    def code_mlp(self, lam, X, down, Go):
        """Gate and up rows, with the errors of neurons that fire together steered against each other."""
        m, seg = self.sizes[0], segment(self.m, self.n)
        W = self.W[:m], self.W[m:2 * m]
        perm = torch.randperm(m, generator=torch.Generator().manual_seed(1)).cuda()
        R, A, dist, colc, s = [], [], 0.0, None, None
        for k in (0, 1):
            for shrink in (SHRINK, .6, .9):
                try:
                    r = trellis.NeuronFB(coupling(X, *W, down, Go, shrink, perm, k, measure.ACT[self.mlp[3]]), self.g[k * m:k * m + m], perm)
                    break
                except ArithmeticError:
                    pass
            a = self.steps(r.g, lam, W[k])
            s = s or a.median().item()
            a = torch.from_numpy((a / s).clamp(1e-3, 1e4).cpu().numpy().astype(np.float16).astype(np.float32)).cuda() * s
            x = trellis.quantize(W[k], self.UD, a, self.b, seg=seg, rows=r, colfix=colc)
            colc = x.colc
            u = self.unshrink(W[k], x.What)
            a, x.What = a * u, x.What * u[:, None]
            dist += self.cost(W[k] - x.What, r)
            if m > trellis.WIDE:                # 7B: the gate's results wait in RAM, so the up rows find the card in one piece
                x.K, x.Q, x.What = x.K.cpu(), x.Q.cpu(), x.What.cpu()
            R.append(x)
            A.append(a)
            del r
            torch.cuda.empty_cache()
        K, Q, rowc, What = (torch.cat([getattr(x, z).cuda() for x in R]) for z in ("K", "Q", "rowc", "What"))
        del R
        if self.pad:
            K, Q, What = (torch.nn.functional.pad(x, (0, 0, 0, self.pad)) for x in (K, Q, What))
            rowc = torch.cat([rowc, rowc.min().expand(self.pad)])
            A.append(torch.full((self.pad,), s, device="cuda"))
            Q[-self.pad:] = trellis.states(K[-self.pad:].contiguous(), seg)
        return pack.encode(K, Q, rowc, colc, torch.cat(A).repeat(-(-self.n // seg)), self.colb, s, seg), self.result(What, dist)

    def unshrink(self, W, V):
        """Rounding towards cheap numbers makes every row a little too small, and all layers together feel that. Returns the factor per row that undoes it."""
        o = []
        for i in range(0, len(W), 2048):
            x, y = W[i:i + 2048].flip(1) @ self.UD.L, V[i:i + 2048].flip(1) @ self.UD.L
            o.append(x.pow(2).sum(1) / (x * y).sum(1))
        return torch.cat(o).nan_to_num(1.0, 1.0, 1.0).clamp(.9, 1.15)

    def cost(self, E, r):
        """Predicted loss tr(G E H E^T) / 2 of an error, through the block factorisation when there is one."""
        if r is None:
            return .5 * sum((((x := E[i:i + 2048].flip(1)) @ self.UD.L).pow(2).sum(1) - (x.pow(2) * self.more).sum(1)).mul(self.g[i:i + 2048]).sum().item() for i in range(0, len(E), 2048))
        E, g, tot = E[r.perm], r.g[r.perm], 0.0
        r.prep(torch.ones(len(E), device="cuda"))
        for i in range(0, len(E), r.rb):
            j = min(len(E), i + r.rb)
            x = (E[i:j] + (r.feed(i, j, E) if i else 0)).flip(1)
            tot += (((x @ self.UD.L).pow(2).sum(1) - (x.pow(2) * self.more).sum(1)) * g[i:j]).sum().item()
        return .5 * tot

    def result(self, What, dist):
        W, E = self.W, self.W - What
        return dict(names=self.names, sizes=self.sizes, n=sum(self.sizes) * self.n, loss=dist, error=(E.pow(2).sum() / W.pow(2).sum()).item())


@torch.no_grad()
def coupling(X, Wg, Wu, Dn, Go, shrink, perm, up, act, chunk=2048):
    """Normalised curvature between the outputs of different gate rows (or up rows). Errors of neurons that fire together and
    write in related directions can be made to cancel after the down matrix. X: MLP inputs at positions that matter."""
    wide = len(Wg) > trellis.WIDE           # 7B: no permuted copies of the three matrices; each piece of results is permuted instead
    if wide:
        chunk = 1024
        pr = lambda z: z[:, perm]
    else:
        Wg, Wu, Dn = Wg[perm], Wu[perm], Dn[:, perm]
        pr = lambda z: z
    n = len(Wg)
    M = torch.zeros(n, n, device="cuda")
    for i in range(0, len(X), chunk):
        x = X[i:i + chunk].cuda().float()
        y = pr(x @ Wg.T)
        if up:
            p = act(y)
        else:
            with torch.enable_grad():
                y.requires_grad_(True)
                p = torch.autograd.grad(act(y).sum(), y)[0]
            p = p * pr(x @ Wu.T)
        s = p.norm(dim=0).clamp(min=1e-20) / 100
        h = (p / s).half()
        del p, y
        for j in range(0, n, 3072):
            M[j:j + 3072] += (h[:, j:j + 3072].T @ h).float() * s[j:j + 3072, None] * s[None]
        del h
    del Wg, Wu                          # only Dn is needed from here on (7B: 259 MB each)
    for jit in (1e-9, 1e-6, 1e-4, 1e-2):     # more damping only if the first try fails (few sample texts: a curvature of low rank)
        Lo, info = torch.linalg.cholesky_ex(Go.double() + jit * Go.diagonal().mean() * torch.eye(len(Go), device="cuda"))
        if not int(info):
            break
    else:
        raise ArithmeticError("output curvature not positive definite")
    R = Dn.T @ Lo.float()
    if wide:
        R = R[perm]
    for j in range(0, n, 3072):
        M[j:j + 3072] *= R[j:j + 3072] @ R.T
    d = M.diagonal().clamp(min=1e-30).rsqrt()
    M *= d[:, None]
    M *= d[None]
    M *= 1 - shrink
    M.diagonal().fill_(1 + 1e-4)
    return M


# ---------------------------------------------------------------- forecast
# Bits and squared error (in squared steps) of the trellis coder for Gaussian values, per scale class from class 24 on. Measured by tests/curve.py.
BITS = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0006, 0.0131, 0.3605, 0.7089, 0.9445, 1.1999, 1.466, 1.7345, 2.0012, 2.2637, 2.5232, 2.7802, 3.035, 3.2886, 3.5414, 3.7946, 4.0459, 4.2963, 4.5471, 4.8035, 5.0535, 5.3014, 5.5512, 5.8089, 6.0578, 6.3045, 6.5535, 6.8118, 7.0598, 7.3063, 7.5536, 7.8018, 8.0514, 8.31, 8.6028, 8.9759, 9.465, 10.0768, 10.7741, 11.4992, 12.2022, 12.8521, 13.4247, 13.9166, 14.3275, 14.6687, 14.9482, 15.1732, 15.3543]
ERR = [1.53e-05, 2.16e-05, 3.05e-05, 4.32e-05, 6.11e-05, 8.64e-05, 0.000122, 0.000173, 0.000244, 0.000346, 0.000489, 0.000691, 0.000978, 0.00138, 0.00196, 0.00276, 0.00391, 0.00553, 0.00782, 0.0111, 0.0156, 0.0221, 0.0313, 0.0442, 0.0626, 0.0885, 0.1251, 0.1769, 0.2502, 0.3501, 0.3566, 0.3167, 0.3099, 0.3019, 0.2931, 0.285, 0.2782, 0.2735, 0.2699, 0.2673, 0.2656, 0.2642, 0.2635, 0.2644, 0.2639, 0.263, 0.2626, 0.2629, 0.2626, 0.2622, 0.2618, 0.262, 0.2618, 0.2616, 0.2615, 0.2615, 0.2614, 0.2613, 0.2612, 0.2611, 0.2612, 0.2612, 0.2615, 0.2617, 0.2621, 0.2624, 0.2626, 0.2626, 0.2625, 0.2622, 0.2621, 0.2619, 0.2617, 0.2616, 0.2614, 0.2613, 0.2612]


def side(a, b, m, n, bits):
    """Bits a packed matrix needs besides the integers: coder states and counts per tile, class codes, and a frequency table per scale
    class in use. a, b: variances of rows and columns in units of the step, split as trellis.classes splits them. bits: of the integers.
    The coder picks its classes again from the integers it wrote; when nearly all of them are 0, they spread over all 91 classes."""
    r, c = a.sqrt().clamp(min=1e-4), b.sqrt().clamp(min=1e-4)
    rowc = torch.round(CPO * torch.log2(r / r.max()) + 40).clamp(0, 40)
    colc = torch.round(CPO * torch.log2(c * r.max()) + C0 - 40).clamp(0, NCTX - 41)
    colc = torch.maximum(colc, colc.max() - 50)
    nc = (colc.max() + rowc.max() - colc.min() - rowc.min() + 1).item()
    nt = (m // 32) * -(-n // segment(m, n))
    return 8 * (130 * nt + m + 2 * n + 96 * nc)


def forecast(r2, c2, rp, cp, lams, shape=None):
    """Integer sizes are modelled as rows x columns, plus the noise that the error feedback adds. [(bits, loss)] for every lam.
    shape: (rows, columns) of a packed matrix; then [(bits of the integers, loss, bits of everything else)]."""
    out = []
    bits, err = torch.tensor(BITS, dtype=torch.double), torch.tensor(ERR, dtype=torch.double)
    for lam in lams:
        a, b = (r2 / lam).double(), c2.double()
        a, b = a + rp / b.mean(), b + cp / a.mean()
        f = lambda x: torch.round(CPO * torch.log2(x.clamp(min=1e-40))).long()        # half classes; padding rows are all zero
        i, j = f(a), f(b)
        i0, j0 = int(i.min()), int(j.min())
        u, v = torch.bincount(i - i0).double().cpu(), torch.bincount(j - j0).double().cpu()
        n = torch.nn.functional.conv1d(u[None, None], v.flip(0)[None, None], padding=len(v) - 1)[0, 0]
        c = (torch.arange(len(n)) + i0 + j0) / 2 + C0 - 24
        lo = c.clamp(0, len(BITS) - 1.001)
        k, t = lo.floor().long(), lo - lo.floor()
        over = (c - lo).clamp(min=0) / CPO
        x = (n * (bits[k] * (1 - t) + bits[k + 1] * t + over)).sum().item()
        out.append((x, lam / MU * (n * (err[k] * (1 - t) + err[k + 1] * t)).sum().item()) + ((side(a, b, *shape, x),) if shape else ()))
    return out
