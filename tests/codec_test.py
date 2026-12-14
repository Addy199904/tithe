"""The codec alone: what is written must decode to exactly the same numbers, and the fused products must match plain ones."""
import math, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from tany.codec import MU, pack, trellis as tq
torch.manual_seed(0)
for m, n, seg in ((2048, 1536, 512), (64, 256, 256), (1536, 8960, 1536), (96, 100, 100)):
    W = torch.randn(m, n, device="cuda") * torch.exp(torch.randn(m, 1, device="cuda") * .3)
    W[0, 0] = 400                                          # an outlier, to exercise the escape code
    A = torch.randn(3 * n, n, device="cuda") * torch.exp(torch.randn(1, n, device="cuda") * .7)
    H = A.T @ A / len(A) + .05 * torch.eye(n, device="cuda"); UD = tq.UDU(H.flip(0, 1)); b = UD.D.rsqrt(); b /= b.median()
    c = torch.round(16 * torch.log2(b) + 128).clamp(0, 255); b = 2 ** (c / 16 - 8); t = time.time()
    G = torch.randn(m, 2 * m, device="cuda"); G = G @ G.T / m
    rows = tq.RowFB(G) if m >= 96 else None
    a = torch.full((m,), .35, device="cuda").half().float()
    r = tq.quantize(W, UD, a, b, seg=seg, rows=rows); ns = -(-n // seg)
    P = pack.encode(r.K, r.Q, r.rowc, r.colc, a.repeat(ns), c.to(torch.uint8), 1.0, seg); M = pack.Mat(P); t = time.time() - t
    e1 = (M.dense() - r.What).abs().max().item(); e2 = ((M.dense16().float() - r.What).norm() / r.What.norm()).item(); out = []
    for N in (1, 5, 33):
        x = torch.randn(N, n, device="cuda"); y = x @ r.What.T; out.append(((M.mul(x) - y).norm() / y.norm()).item())
    bits = tq.hist_bits(r.hist, r.raw) / m / n
    print(f"{m} x {n}: {bits:.3f} bits by count, {8 * pack.nbytes(P) / m / n:.3f} in the file, {t:.1f}s | decode error {e1:.1e}, 16-bit {e2:.1e} | product errors {' '.join(f'{v:.1e}' for v in out)} | classes {M.d.nc} flags {P['flags']}")
    assert e1 < 1e-4 * r.What.abs().max() and e2 < 3e-3 and max(out) < 4e-3
    p2 = pack.rescale(P, (a * 1.1).repeat(ns)); e = (pack.Mat(p2).dense() / 1.1 - r.What).abs().max().item(); assert e < 1e-2 * r.What.abs().max(), e
X = torch.randn(2048, 512, device="cuda") * 8; K, Q, rc, cc, Y, bt = tq.quantize_table(X); P = pack.encode(K, Q, rc, cc, torch.ones(2048, device="cuda"), torch.full((512,), 128, dtype=torch.uint8), 1.0, 512); M = pack.Mat(P)
i = torch.randint(0, 4096, (40,), device="cuda"); R = pack.Rows([M, M]); assert (R.get(i) - torch.cat([Y, Y])[i]).abs().max() == 0
print("word table rows ok;", "speed: %.0f ms per product with 1.33 G weights" % 0 if 0 else "all codec checks passed")
