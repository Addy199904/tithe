"""Bits and error of the trellis coder for Gaussian values of every scale class. The result goes into core.BITS and core.ERR."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch

from tany.codec import sigma, trellis

m, n = 4096, 1024
G = torch.randn(m, n, device="cuda", generator=torch.Generator("cuda").manual_seed(0))
UD = trellis.UDU(torch.eye(n, device="cuda"))
one, b = torch.ones(m, device="cuda"), torch.ones(n, device="cuda")
bits, err = [], []
for c in range(24, 101, 1):
    X = G * sigma(c)
    r = trellis.quantize(X, UD, one, b)
    bits.append(trellis.hist_bits(r.hist, r.raw) / X.numel())
    err.append((X - r.What).pow(2).mean().item())
print("BITS =", [round(x, 4) for x in bits])
print("ERR =", [round(x, 4) if x > .01 else float(f"{x:.2e}") for x in err])
