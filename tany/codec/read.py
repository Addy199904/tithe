"""Reading compressed matrices. No PyTorch in here: the engine uses it too."""
import ctypes as C

import numpy as np

from . import RAWB, alias


def get(r, name):
    """Read one matrix back from a container."""
    i = r.meta["M"][name]
    b = r[f"M/{name}/freq"].reshape(-1, 3).astype(np.uint16)
    f = np.stack([b[:, 0] | (b[:, 1] & 15) << 8, b[:, 1] >> 4 | b[:, 2] << 4], 1).reshape(-1, 32)
    return dict(words=r[f"M/{name}/words"], states=r[f"M/{name}/states"], cnt=r[f"M/{name}/cnt"], freq=f, **{k: r[f"M/{name}/{k}"] for k in ("rowc", "colc", "colb")}, **{k: i[k] for k in ("m", "n", "seg", "flags", "scale", "c0")})


class MatD(C.Structure):
    _fields_ = [(k, C.c_uint64) for k in ("words", "toff", "states", "rowc", "tab", "rawb")] + [(k, C.c_int) for k in ("m", "n", "seg", "flags")] + [("scale", C.c_float), ("nc", C.c_int)]


def quick(F, raw):
    """Lookup tables as fast.cuh wants them: per class 2 x 32 of [threshold or offset:13][2k:7][frequency:12] pairs, then (raw bit count, mask)."""
    e = alias.build(F)[0]
    u = np.uint64
    lo, hi, lev = (e & u(0xffffffff)).astype(np.int64), (e >> u(32)).astype(np.int64), lambda sy: (2 * (sy - 15)) & 127
    a = (lo & 255) << 19 | lev(np.arange(32)[None]) << 12 | (lo >> 8 & 8191)
    b = ((hi >> 13) - 4096 & 8191) << 19 | lev(lo >> 21 & 31) << 12 | (hi & 8191)
    r = raw.astype(np.int64)
    return np.concatenate([(a.astype(u) | b.astype(u) << u(32)).reshape(-1, 64), (r.astype(u) | ((1 << r) - 1).astype(u) << u(32))[:, None]], 1)


def tables(p):
    """The parts of a matrix as the kernels want them: words, offset of every tile, states, row classes, lookup tables."""
    nc = len(p["freq"]) // 2
    toff = np.concatenate([[0], np.cumsum(p["cnt"].astype(np.int64))[:-1]]).astype(np.uint32)
    return dict(words=p["words"], toff=toff, states=p["states"], rowc=p["rowc"], tab=quick(p["freq"], np.array(RAWB[p["c0"]:p["c0"] + nc])))


def shape(tiles, groups, most):
    """Spreads tiles evenly over the card's core groups, one block each: (blocks, threads per block)."""
    k = groups * -(-tiles // (groups * most))
    w = -(-tiles // k)
    return -(-tiles // w), 32 * w
