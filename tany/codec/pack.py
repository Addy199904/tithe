"""Compressed matrices: writing the bitstream, storing it in a file, and multiplying with it on the graphics card."""
import numpy as np
import torch

from . import NSYM, RAWB, alias, kernels, ptr
from .read import MatD, get, shape, tables  # noqa: F401

# ---------------------------------------------------------------- writing


def encode(K, Q, rowc, colc, a, colb, scale, seg):
    """K, Q: m x n levels and quantizer type. rowc, colc: scale classes. a: step of every row segment [nseg * m]. colb: column step codes."""
    m, n = K.shape
    assert m % 32 == 0 and n % 4 == 0, "a compressed matrix needs a multiple of 32 rows and of 4 columns"
    dev, ns = K.device, (n + seg - 1) // seg
    c0, nc = int(colc.min()) + int(rowc.min()), int(colc.max()) + int(rowc.max()) - int(colc.min()) - int(rowc.min()) + 1
    raw_all = torch.tensor(RAWB, device=dev)
    h = torch.zeros(nc * 64, dtype=torch.long, device=dev)
    anyesc, st = False, max(32, (1 << 24) // n)
    for i in range(0, m, st):
        ctx = rowc[i:i + st].int()[:, None] + colc.int()[None]
        hi = K[i:i + st].int() >> raw_all[ctx].int()
        esc = hi.abs() > NSYM // 2 - 1
        anyesc |= bool(esc.any())
        sym = torch.where(esc, 31, hi + 15)
        h += torch.bincount((((ctx - c0) * 2 + Q[i:i + st].int()) * 32 + sym).flatten(), minlength=nc * 64)
    h = h.view(nc * 2, 32).cpu().numpy()
    empty = np.eye(32, dtype=np.int32)[0] * 4095 + np.eye(32, dtype=np.int32)[1]
    F = np.stack([alias.normalize(x) if x.sum() else empty for x in h])
    _, th, al = alias.build(F)
    slot, cum = alias.slots(F, th, al)
    g = lambda x: torch.from_numpy(x).to(dev)
    f_t, c_t, s_t = g(F.astype(np.int32)), g(cum), g(slot.view(np.int16).copy())
    pay = g((a / scale).float().cpu().numpy().astype(np.float16).view(np.int16).copy())     # the row steps hide in the coder's starting state
    rc2, cc2 = (rowc.int() - int(rowc.min())).to(torch.uint8), (colc.int() - int(colc.min())).to(torch.uint8)
    rawb = raw_all[c0:c0 + nc].to(torch.uint8)
    nt, cap = (m // 32) * ns, min(seg, n) * 32
    step = max(1, min(nt, (192 << 20) // (cap * 2)))
    words, cnts, sts = [], [], []
    Kc, Qc = K.contiguous(), Q.to(torch.uint8).contiguous()
    buf, col = torch.empty(step * cap, dtype=torch.int16, device=dev), torch.arange(cap, device=dev)
    for t0 in range(0, nt, step):
        k = min(step, nt - t0)
        cnt, s = torch.zeros(k, dtype=torch.int32, device=dev), torch.zeros(k * 32, dtype=torch.int32, device=dev)
        kernels("rans").launch("rans_enc", (k + 3) // 4, 128, *ptr(Kc, Qc, rc2, cc2, rawb, f_t, c_t, s_t, pay, buf, cnt, s), m, n, seg, cap, t0, k)
        torch.cuda.synchronize()
        assert int(cnt.max()) <= cap
        words.append(buf[:k * cap].view(k, cap)[col[None] >= cap - cnt[:, None]].cpu().numpy().view(np.uint16).copy())
        cnts.append(cnt.cpu().numpy())
        sts.append(s.cpu().numpy().view(np.uint32).copy())
    return dict(words=np.concatenate(words), cnt=np.concatenate(cnts), states=np.concatenate(sts), rowc=rc2.cpu().numpy(), colc=cc2.cpu().numpy(),
                colb=colb.cpu().numpy(), freq=F.astype(np.uint16), m=m, n=n, seg=seg, flags=(1 if int(rawb.max()) > 0 else 0) | (2 if anyesc else 0), scale=float(scale), c0=c0)


def rescale(p, a):
    """The same integers with new row steps: only the numbers hidden in the coder states change."""
    v = Mat(p).dense(1).round().int()
    q = v & 1
    k = ((v + q) >> 1).to(torch.int16)
    t = lambda x: torch.from_numpy(np.array(x)).cuda()
    s = a.median().item()
    return encode(k, q.to(torch.int8), t(p["rowc"]).int() + p["c0"], t(p["colc"]).int(), (a / s).clamp(7e-5, 6e4) * s, t(p["colb"]), s, p["seg"])


def nbytes(p):
    """Size in the file, before the small tables are squeezed."""
    return p["words"].nbytes + p["states"].nbytes + 2 * len(p["cnt"]) + p["m"] + 2 * p["n"] + int(p["freq"].size * 1.5)


def add(w, name, p):
    """Write one matrix into a container."""
    f = p["freq"].reshape(-1, 2).astype(np.uint32)
    assert p["freq"].max() < 4096
    w.add(f"M/{name}/words", p["words"], small=False)
    w.add(f"M/{name}/states", p["states"], small=False)
    w.add(f"M/{name}/cnt", p["cnt"].astype(np.uint16 if p["cnt"].max() < 65536 else np.uint32), small=True)
    w.add(f"M/{name}/freq", np.stack([f[:, 0] & 255, f[:, 0] >> 8 | (f[:, 1] & 15) << 4, f[:, 1] >> 4], 1).astype(np.uint8), small=True)     # 12 bits each
    for k in ("rowc", "colc", "colb"):
        w.add(f"M/{name}/{k}", p[k], small=True)
    w.meta.setdefault("M", {})[name] = {**{k: p[k] for k in ("m", "n", "seg", "flags", "scale", "c0")}, "nt": len(p["freq"])}


# ---------------------------------------------------------------- multiplying


_sms = [0]


def core_groups():
    if not _sms[0]:
        _sms[0] = torch.cuda.get_device_properties(0).multi_processor_count
    return _sms[0]


class Mat:
    """A compressed matrix in graphics memory. It is decoded inside the registers while it is multiplied, never stored unpacked."""

    def __init__(self, p):
        self.m, self.n, self.seg = p["m"], p["n"], p["seg"]
        self.ns = -(-self.n // self.seg)
        up = lambda x, pad=0: torch.from_numpy(np.frombuffer(np.ascontiguousarray(x).tobytes() + b"\0" * pad, np.uint8).copy()).cuda()
        self.t = {k: up(x, 512 if k == "words" else 0) for k, x in tables(p).items()}
        self.colb, self.colc = up(p["colb"], 16), up(p["colc"], 16)
        self.d = MatD(*[self.t[k].data_ptr() for k in ("words", "toff", "states", "rowc", "tab")], 0, self.m, self.n, self.seg, p["flags"], p["scale"], len(p["freq"]) // 2)
        self.bytes = sum(x.numel() for x in self.t.values()) + 2 * self.n + 32

    def _shape(self, most):
        return (*shape(self.m // 32 * self.ns, core_groups(), most), self.d.nc * 520)

    def mul(self, x):
        """x: [N, n] -> [N, m] in 32-bit, decoding and multiplying at once."""
        x, n, N = x.float().contiguous(), self.n, len(x)
        run, out = kernels("run"), []
        if N == 1:
            X, Y = torch.empty(2 * n + 32, device="cuda"), torch.empty(self.ns, self.m, device="cuda")
            run.launch("xprep1", (n + 255) // 256, 256, *ptr(x, self.colb, self.colc, X), n)
            g, b, sh = self._shape(32)
            run.launch("mv1", g, b, self.d, *ptr(X, Y), shared=sh)
            return Y.sum(0, keepdim=True)
        g, b, sh = self._shape(24)
        X, Y = torch.empty(16 * n + 256, dtype=torch.int16, device="cuda"), torch.empty(16, self.ns, self.m, device="cuda")
        for i in range(0, N, 16):
            k = min(16, N - i)
            run.launch("xprep16", (n + 255) // 256, 256, *ptr(x[i:i + k], self.colb, X), n, k)
            run.launch("mv16", g, b, self.d, *ptr(X, self.colc, Y), shared=sh)
            out.append(Y[:k].sum(1))
        return torch.cat(out)

    def dense(self, raw=0):
        """The whole matrix in 32-bit. raw=1: integers, raw=2: step of each row segment."""
        out = torch.empty(self.m, self.n, device="cuda")
        g, b, sh = self._shape(32)
        kernels("run").launch("dense32", g, b, self.d, *ptr(self.colb, self.colc, out), raw, shared=sh)
        return out

    def dense16(self):
        out = torch.empty(self.m, self.n, dtype=torch.bfloat16, device="cuda")
        g, b, sh = self._shape(32)
        kernels("run").launch("dense16", g, b, self.d, *ptr(self.colb, self.colc, out), shared=sh)
        return out


class Rows:
    """Single rows out of a list of stacked matrices with equal row counts (the word table)."""

    def __init__(self, mats):
        self.m, self.n = mats[0].m, mats[0].n
        self.ds = torch.from_numpy(np.frombuffer(b"".join(bytes(x.d) for x in mats), np.uint8).copy()).cuda()
        self.cc = torch.tensor([x.colc.data_ptr() for x in mats], dtype=torch.int64, device="cuda")

    def get(self, rows):
        """rows: 1-D cuda tensor of row numbers -> [len, n] integers times row steps (column steps are 1 in word tables)."""
        q = torch.stack([rows // self.m, rows % self.m], 1).int().contiguous()
        out = torch.empty(len(rows), self.n, device="cuda")
        kernels("run").launch("rowdec", len(rows), 32, *ptr(self.ds, self.cc, q, out), len(rows))
        return out
