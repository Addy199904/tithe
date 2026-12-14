"""In-place Cholesky for wide matrices (codec/trellis.chol_, 13 December): the same factor as torch.linalg.cholesky,
on the card and on the CPU fallback, with about one copy of memory; and UDU / NeuronFB give the same results either way.

    python tests/wide.py [n ...]        default 4096 18944
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import torch

from tany.codec import trellis


def spd(n, seed=0):
    """A symmetric positive definite matrix shaped like stored input statistics: correlated columns, uneven scales."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    X = torch.randn(n + 512, n, device="cuda", generator=g) @ (torch.eye(n, device="cuda") + .2 / n ** .5 * torch.randn(n, n, device="cuda", generator=g)) if n <= 8192 else None
    if X is None:                                   # too big to build that way on 4 GB: low-rank plus diagonal, in blocks
        F = torch.randn(n, 2048, device="cuda", generator=g)
        A = torch.empty(n, n, device="cuda")
        for i in range(0, n, 2048):
            A[i:i + 2048] = F[i:i + 2048] @ F.T
        del F
        A.diagonal().add_(torch.rand(n, device="cuda", generator=g) * 50 + 10)
    else:
        A = X.T @ X / len(X)
        del X
    s = torch.exp(torch.randn(n, device="cuda", generator=g))
    A *= s[:, None]
    A *= s[None]
    d = A.diagonal()
    d += .01 * d.mean() + .01 * d                     # the damping core.Group adds before factoring (DAMP, RDAMP)
    return A


def check(n):
    A = spd(n)
    if n <= 8192:
        ref = torch.linalg.cholesky(A)
    else:                                            # the reference needs a second copy: it is made on the CPU below
        ref = None
    Acpu = A.cpu()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    L = trellis.chol_(A)
    peak = torch.cuda.max_memory_allocated() - base
    ok = True
    if ref is None:
        ref = torch.linalg.cholesky(Acpu)               # CPU, single precision
        diff = max(((L[i:i + 2048].cpu() - ref[i:i + 2048]).abs().max().item()) for i in range(0, n, 2048))
        scale = ref.abs().max().item()
    else:
        diff, scale = (L - ref).abs().max().item(), ref.abs().max().item()
    rel = diff / scale
    upper = max(torch.triu(L[i:i + 2048], 1 + i).abs().max().item() for i in range(0, n, 2048))
    print(f"n={n}: largest difference to torch.linalg.cholesky {rel:.2e} of the largest entry; upper triangle {upper}; "
          f"extra card memory {peak / 2 ** 20:.0f} MB (one copy is {4 * n * n / 2 ** 20:.0f} MB)")
    ok &= rel < 1e-4 and upper == 0 and peak < .2 * 4 * n * n + (200 << 20)
    del L, ref
    torch.cuda.empty_cache()
    os.environ["TITHE_CHOL_CPU"] = "1"                   # the fallback gives the same factor
    B = Acpu.cuda()
    trellis.chol_(B)
    ref = torch.linalg.cholesky(Acpu)
    rel2 = max(((B[i:i + 2048].cpu() - ref[i:i + 2048]).abs().max().item()) for i in range(0, n, 2048)) / ref.abs().max().item()
    del os.environ["TITHE_CHOL_CPU"], B
    torch.cuda.empty_cache()
    print(f"n={n}: CPU fallback, difference {rel2:.2e}")
    ok &= rel2 < 1e-5
    bad = -torch.eye(64, device="cuda")                  # not positive definite: must raise, on both paths
    for env in ("", "1"):
        os.environ["TITHE_CHOL_CPU"] = env
        try:
            trellis.chol_(bad.clone())
            ok = False
            print("not positive definite was not noticed")
        except ArithmeticError:
            pass
    os.environ.pop("TITHE_CHOL_CPU")
    return ok


def same_udu(n=4096):
    """UDU and NeuronFB through the in-place path give the same numbers as the ordinary one (forced by lowering WIDE)."""
    A = spd(n, 1)
    g = torch.rand(n, device="cuda") + .5
    perm = torch.randperm(n, device="cuda")
    C = A / A.diagonal().sqrt()[:, None] / A.diagonal().sqrt()[None]
    out = []
    for wide in (10 ** 9, 0):
        trellis.WIDE = wide
        u = trellis.UDU(A.clone())
        f = trellis.NeuronFB(C.clone(), g, perm)
        out.append((u.L.clone(), u.D.clone(), f.V.float().cuda(), f.g.clone()))       # a wide V waits in RAM
    trellis.WIDE = 12288
    r = [((a - b).abs().max() / a.abs().max().clamp(min=1e-30)).item() for a, b in zip(*out)]
    print(f"UDU and NeuronFB, ordinary against in place: largest relative differences {', '.join(f'{x:.1e}' for x in r)}")
    return max(r) < 1e-3


if __name__ == "__main__":
    ok = True
    for n in map(int, sys.argv[1:] or ["4096", "18944"]):
        ok &= check(n)
    ok &= same_udu()
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)
