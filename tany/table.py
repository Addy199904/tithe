"""The word table. Rows are turned into a basis where every unit of error costs the same; often used words get smaller steps.

Many models use one table twice: to read words and to score the next word. Others have a separate output table, coded the same way.
"""
import math

import numpy as np
import torch

from .codec import MU, TOPLEVEL, pack, trellis
from .core import forecast, half

CHUNK = 16384


def expected(te, rows, V, heat=1.0):
    """Expected next-word counts under the original's own predictions on some texts."""
    f, at = torch.zeros(V, dtype=torch.double), te["at"]
    for i in rows.tolist():
        a, b = int(at[i]), int(at[i + 1])
        if b > a:
            l = te["l"][a:b].float() / heat
            f.index_add_(0, te["i"][a:b].long().reshape(-1), (l.exp() if heat == 1 else l.softmax(1)).double().reshape(-1))
    return f


def usage(prof, counts, fit, te, keep, special, V, floor=2e-8):
    """How often every word will be used: the sample conversations, the original's expected next words, and collected text."""
    n = lambda x: x / x.sum().clamp(min=1e-30)
    c = {k: n(torch.nn.functional.pad(torch.from_numpy(v.astype(np.float64)), (0, V - len(v)))) for k, v in counts.items()}
    share, f = prof["share"], 0

    def seen(kind):
        rows = torch.nonzero(torch.isin(fit["kind"], torch.tensor(kind)) & ~fit["held"])[:, 0]
        if not len(rows):
            return 0
        return .2 * n(torch.bincount(fit["ids"][rows].flatten().long(), minlength=V).double()) + .6 * n(expected(te, rows, V)) + .2 * n(expected(te, rows, V, 2.0))
    src = .24 * c["python"] + .24 * c["cpp"] + .2 * c.get("java", c["cpp"]) + .2 * c["github"] + .12 * c["stack"]
    gen = .6 * c["pile"] + .2 * c["wiki"] + .2 * c["stack"]
    if "own" in c:
        src = .5 * src + .5 * c["own"]
    f = share["chat"] * (.6 * seen([0]) + .4 * (.8 * c["oasst"] + .2 * gen)) + share["coding"] * (.6 * seen([1]) + .4 * src) + share["text"] * (.3 * seen([2, 3]) + .4 * gen + .3 * src)
    g = torch.full((V,), 1e-12, dtype=torch.double)
    g[keep] = f[keep] + floor
    s = torch.tensor([x for x in special if x < V])
    g[s] = g[s].clamp(min=3e-4)                  # markers for tools or code completion may be missing from the samples
    return g / g.sum()


def metrics(S, f, scale, tied, kappa=1.0):
    """[(role, error metric between columns, weight per word)]."""
    A, B = (S["h0"] / S["n"]).double() * scale ** 2, (S["hh"] / S["nh"]).double()
    phi = torch.nn.functional.pad((S["z"] / S["n"]).double(), (0, len(f) - len(S["z"])))
    phi = .6 * phi + .4 * phi.sum() * f                                             # rare words were hardly seen in the sample
    least = lambda w: w + kappa * w[f > 1e-10].mean() * (f > 1e-10)                 # a word that fails completely costs more than its curvature says
    return [("both", (A, B), (f, phi), least)] if tied else [("read", (A, None), (f, None), least), ("score", (None, B), (None, phi), least)]


class Coder:
    """Transform and row weights of one table."""

    def __init__(self, E, keep, role):
        """E: token numbers -> rows of the original table (on the card)."""
        self.name, (A, B), (f, phi), least = role
        self.E, self.ids = E, keep
        w = f if f is not None else phi
        u = torch.argsort(w, descending=True)[:60000]
        u = u[torch.isin(u, keep)]
        X, t = E(u).float(), (w[u] / w[u].max()).float().cuda() ** .25
        if X.numel() > 100_000_000:             # 7B (60,000 x 3,584): one weighted copy in place instead of two; the same numbers
            X.mul_(t[:, None])
            Sig = (X.T @ X / t.pow(2).sum()).double()
        else:
            Sig = ((X * t[:, None]).T @ (X * t[:, None]) / t.pow(2).sum()).double()
        del X
        if A is not None and B is not None:
            A, B = A.cuda(), B.cuda()
            rho, a, b = (f.sum() / phi.sum()).item(), (A * Sig).sum().item(), (B * Sig).sum().item()
            M, w = A * rho + B, (f * a + phi * b) / (rho * a + b)
        else:
            M = (A if A is not None else B).cuda()
        self.w = least(w)[keep]
        e, v = torch.linalg.eigh(M)
        e = e.clamp(min=e.max() * 1e-9)
        Mh, Mi = (v * e.sqrt()) @ v.T, (v / e.sqrt()) @ v.T
        _, q = torch.linalg.eigh(Mh @ Sig @ Mh)
        R = (q.flip(1).T @ Mi).float()
        s = R.abs().amax(-1, keepdim=True) / 31
        self.R8, self.rs = torch.round(R / s).to(torch.int8), s[:, 0]
        self.T = torch.linalg.inv((self.R8.float() * self.rs[:, None]).double()).float()       # fitted to the rounded basis, so coarse rounding costs almost nothing

    def rows(self, i):
        """Coefficients of one chunk of words, padded to a multiple of 32 rows, with their weights."""
        X, w = self.E(self.ids[i:i + CHUNK]).float() @ self.T, self.w[i:i + CHUNK].cuda().float()
        p = -len(X) % 32
        return torch.nn.functional.pad(X, (0, 0, 0, p)), torch.nn.functional.pad(w, (0, p), value=w.min().item())

    def forecast(self, lams):
        tot = torch.zeros(len(lams), 2, dtype=torch.double)
        for i in range(0, len(self.ids), CHUNK):
            X, w = self.rows(i)
            X = X * w.sqrt()[:, None] / math.sqrt(2 / MU)
            u = X.pow(2).mean(1).sqrt().clamp(min=1e-30)
            for _ in range(3):
                c = (X / u[:, None]).pow(2).mean(0).sqrt().clamp(min=1e-30)
                u = (X / c[None]).pow(2).mean(1).sqrt().clamp(min=1e-30)
            tot += torch.tensor(forecast(u ** 2, c ** 2, 0, 0, lams), dtype=torch.double)
        return [tuple(x) for x in tot.tolist()]

    def code(self, lam):
        """Returns (packed chunks, expected loss)."""
        out, loss, cb = [], 0.0, torch.full((self.T.shape[0],), 128, dtype=torch.uint8, device="cuda")
        for i in range(0, len(self.ids), CHUNK):
            X, w = self.rows(i)
            a = torch.maximum(math.sqrt(2 * lam / MU) / w.sqrt(), X.abs().amax(1) / (.98 * TOPLEVEL))          # the most used words would need larger numbers than can be stored
            s = a.median().item()
            a = torch.from_numpy((a / s).clamp(7e-5, 6e4).cpu().numpy().astype(np.float16).astype(np.float32)).cuda() * s
            K, Q, rowc, colc, Y, _ = trellis.quantize_table(X / a[:, None])
            loss += .5 * ((X - Y * a[:, None]).pow(2).sum(1) * w).sum().item()
            out.append(pack.encode(K, Q, rowc, colc, a, cb, s, X.shape[1]))
            del X, Y, K, Q
            torch.cuda.empty_cache()
        return dict(packs=out, R8=self.R8.cpu(), rs=self.rs.cpu(), ids=self.ids, loss=loss)


# ---------------------------------------------------------------- reading
class Table:
    """A coded word table in graphics memory."""

    def __init__(self, t, V):
        self.R = (t["R8"].float() * t["rs"][:, None]).cuda()
        self.mats = [pack.Mat(p) for p in t["packs"]]
        self.get, self.n, self.V = pack.Rows(self.mats).get, len(t["ids"]), V
        self.ids = t["ids"].cuda()
        self.pos = torch.full((V,), -1, device="cuda")
        self.pos[self.ids] = torch.arange(self.n, device="cuda")
        self.bytes = sum(m.bytes for m in self.mats) + self.R.numel() * 4 + 12 * V

    def embed(self, ids):
        """Rows of any shape of token numbers. Dropped words must have been replaced before."""
        u, inv = torch.unique(self.pos[ids.reshape(-1)], return_inverse=True)
        if int(u[0]) < 0:
            raise ValueError("this text contains a word piece that the compressed model no longer has")
        return (self.get(u) @ self.R)[inv].view(*ids.shape, -1)

    def scores(self, x):
        """x: [N, D] -> scores of the kept words [N, n]."""
        c = x.float() @ self.R.T
        return torch.cat([m.mul(c) for m in self.mats], 1)[:, :self.n]


def nbytes(t):
    return sum(map(pack.nbytes, t["packs"])) + t["R8"].numel() * .65 + 4 * len(t["rs"])
