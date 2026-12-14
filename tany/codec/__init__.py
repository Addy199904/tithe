"""The TITHE codec: trellis-coded, entropy-coded matrices. Same bitstream as the Gemma version of TITHE."""
import math
import os

from . import cudrv as cu
from .cudrv import P

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "cubin")

NSYM, KM = 32, 15             # symbols per table, largest level coded directly (bigger ones use an escape)
NCTX, C0, CPO = 112, 56, 4    # scale classes, class of sigma = 1, classes per octave
NS, TAP0, TAP1 = 8, 5, 2      # trellis states and feedback taps
MU = 0.37                     # price of a bit inside the trellis search, in squared steps
NOISE = 0.27                  # quantization noise power, in squared steps
ESCB = 16                     # raw bits of an escaped level
TOPLEVEL = 64000              # largest integer (2 x level) that can be stored


def sigma(c):
    return 2.0 ** ((c - C0) / CPO)


RAWB = [min(4, max(0, math.ceil(math.log2(max(1e-9, sigma(c) * 4.5 / 2 / KM))))) for c in range(NCTX)]   # raw low bits per class

_modules = {}


def kernels(name):
    """Compiled GPU kernels, built once and cached on disk."""
    if name not in _modules:
        import torch
        torch.zeros(1, device="cuda")
        p = torch.cuda.get_device_properties(0)

        class Ctx:
            arch = (p.major, p.minor)
        read = lambda f: open(os.path.join(HERE, f), encoding="utf-8").read()
        taps = f"#define TH0 {TAP0}\n#define TH1 {TAP1}\n"
        src, opts = {
            "trellis": (read("trellis.cu"), (f"-DNS={NS}", "-DBMAX=96", f"-DH0={TAP0}", f"-DH1={TAP1}")),
            "table": (read("table.cu"), (f"-DNS={NS}", f"-DH0={TAP0}", f"-DH1={TAP1}")),
            "rans": (read("rans.cu"), ()),
            "run": (taps + read("stream.cuh") + read("fast.cuh") + read("run.cu"), ()),
        }[name]
        _modules[name] = cu.cached_module(Ctx, src, opts, tag=name, cache_dir=CACHE)
    return _modules[name]


def ptr(*tensors):
    return [P(t.data_ptr() if t is not None else 0) for t in tensors]
