"""Integer alias tables for rANS symbol lookup: 32 symbols, 12-bit probabilities, one 8-byte entry per bucket."""
import numpy as np
NSYM, PB, M = 32, 12, 4096
SL = M // NSYM  # 128 slots per bucket


def normalize(h):
    """Counts -> 12-bit frequencies. Used symbols get >= 1; result always sums to 4096 and never uses a single symbol."""
    h = np.asarray(h, np.float64); t = h.sum()
    if t == 0: h = np.ones(NSYM); t = h.sum()
    f = np.where(h > 0, np.maximum(1, np.round(h * M / t)), 0).astype(np.int64)
    if (f > 0).sum() < 2: f[(int(f.argmax()) + 1) % NSYM] = 1
    d = int(f.sum()) - M
    while d != 0:  # adjust where it costs the fewest bits
        if d > 0:
            c = np.where(f > 1, h * np.log2(np.maximum(f, 1) / np.maximum(f - 1, 1)), np.inf); i = int(c.argmin()); f[i] -= 1; d -= 1
        else:
            c = np.where(f > 0, h * np.log2((f + 1) / np.maximum(f, 1)), -1); i = int(c.argmax()); f[i] += 1; d += 1
    return f.astype(np.int32)


def build(f):
    """Decoder entries for many tables at once. f: [T][32] frequencies that sum to 4096. Returns (uint64[T][32], th, al)."""
    f = np.asarray(f, np.int64); T = len(f); r = np.arange(T); rem = f.copy(); th = np.full((T, NSYM), -1, np.int64); al = np.tile(np.arange(NSYM), (T, 1)); done = np.zeros((T, NSYM), bool)
    for _ in range(NSYM):                       # each round settles one bucket per table
        lo = np.where(done, M * 2, rem); s = lo.argmin(1); g = np.where(done, -1, rem).argmax(1); need = SL - rem[r, s]; same = (s == g) | (need <= 0)
        th[r, s] = np.minimum(rem[r, s], SL); al[r, s] = np.where(same, s, g); rem[r, g] -= np.where(same, 0, need); done[r, s] = True
        assert (~same | (rem[r, s] == SL)).all()
    used = np.minimum(th, f).copy(); e = np.zeros((T, NSYM), np.uint64); base = np.zeros((T, NSYM), np.int64)
    for b in range(NSYM):
        a, t = al[:, b], th[:, b]; n = SL - t; base[:, b] = used[r, a] - t; used[r, a] += n
        lo = t | (f[:, b] << 8) | (a << 21); hi = f[r, a] | ((base[:, b] + 4096) << 13); e[:, b] = lo.astype(np.uint64) | (hi.astype(np.uint64) << np.uint64(32))
    assert (used == f).all(); return e, th, al


def slots(f, th, al):
    """Encoder side: for every table, slot number of each (symbol, offset) pair, laid out by cumulative frequency."""
    f = np.asarray(f, np.int64); T = len(f); cum = np.concatenate([np.zeros((T, 1), np.int64), np.cumsum(f, 1)[:, :-1]], 1); out = np.zeros((T, M), np.uint16)
    for k in range(T):
        used = np.minimum(th[k], f[k]).copy()
        for b in range(NSYM): out[k, cum[k, b]:cum[k, b] + th[k, b]] = b * SL + np.arange(th[k, b])
        for b in range(NSYM):
            a, t = al[k, b], th[k, b]; n = SL - t
            if n: p = cum[k, a] + used[a]; out[k, p:p + n] = b * SL + t + np.arange(n); used[a] += n
    return out, cum.astype(np.int32)


if __name__ == "__main__":
    rng = np.random.default_rng(0); F = np.stack([normalize(rng.gamma(0.3, 1, 32) * (rng.random(32) < 0.8) * 1000) for _ in range(2000)]); e, th, al = build(F); sl, cum = slots(F[:200], th[:200], al[:200])
    for k in range(200):
        assert len(np.unique(sl[k])) == M
        for x in range(0, M, 7):                # decode every 7th slot and check that it maps back
            b, lo = x >> 7, x & 127; w = int(e[k, b]); a, h = w & 0xffffffff, w >> 32
            if lo < (a & 255): sy, fr, off = b, (a >> 8) & 8191, lo
            else: sy, fr, off = (a >> 21) & 31, h & 8191, lo + (h >> 13) - 4096
            assert fr == F[k, sy] and 0 <= off < fr and sl[k, cum[k, sy] + off] == x
    print("alias tables ok")
