"""TITHE container: one file. Big bitstreams are aligned and memory-mapped; small side tables share one LZMA block."""
import json, lzma, mmap, struct
import numpy as np
MAGIC = b"TITHE01\n"


class Writer:
    def __init__(self, path):
        self.f = open(path, "wb"); self.f.write(MAGIC + struct.pack("<QQQ", 0, 0, 0)); self.idx = {}; self.meta = {}; self.small = []; self.so = 0; self.path = path

    def add(self, name, arr, small=None):
        """numpy array or raw bytes. Arrays under 64 KB go to the shared compressed block unless told otherwise."""
        raw = isinstance(arr, (bytes, bytearray)); a = np.frombuffer(bytes(arr), np.uint8) if raw else np.ascontiguousarray(arr); small = a.nbytes < 65536 if small is None else small
        e = ["raw" if raw else a.dtype.str, list(a.shape)]
        if small: self.small.append(a.tobytes() if a.dtype.itemsize == 1 else a.reshape(-1).view(np.uint8).reshape(-1, a.dtype.itemsize).T.tobytes()); self.idx[name] = e + [self.so, 1]; self.so += a.nbytes; return
        pos = self.f.tell(); pad = -pos % 16; self.f.write(b"\0" * pad); self.f.write(a.tobytes()); self.idx[name] = e + [pos + pad, 0]

    def close(self):
        lz = lambda b: lzma.compress(b, preset=9 | lzma.PRESET_EXTREME); s = lz(b"".join(self.small)); h = lz(json.dumps({"tensors": self.idx, "meta": self.meta}, separators=(",", ":")).encode()); pos = self.f.tell(); self.f.write(s + h)
        n = self.f.tell(); self.f.seek(len(MAGIC)); self.f.write(struct.pack("<QQQ", pos, len(s), len(h))); self.f.close(); return n


class Reader:
    def __init__(self, path):
        self.f = open(path, "rb")
        if self.f.read(8) != MAGIC: raise ValueError(f"{path} is not a .tithe file.")
        pos, ns, nh = struct.unpack("<QQQ", self.f.read(24))
        self.f.seek(pos); self.small = lzma.decompress(self.f.read(ns)); h = json.loads(lzma.decompress(self.f.read(nh))); self.idx, self.meta = h["tensors"], h["meta"]; self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)

    def __contains__(self, k): return k in self.idx
    def names(self): return self.idx.keys()
    def size(self, k): d, sh, _, _ = self.idx[k]; return int(np.prod(sh)) * (1 if d == "raw" else np.dtype(d).itemsize)

    def __getitem__(self, k):
        d, sh, pos, sm = self.idx[k]; n = self.size(k)
        if d == "raw": return self.small[pos:pos + n] if sm else self.mm[pos:pos + n]
        dt = np.dtype(d)
        if sm: b = np.frombuffer(self.small, np.uint8, n, pos); return (b if dt.itemsize == 1 else np.ascontiguousarray(b.reshape(dt.itemsize, -1).T)).reshape(-1).view(dt).reshape(sh)
        return np.frombuffer(self.mm, dt, n // dt.itemsize, pos).reshape(sh)
