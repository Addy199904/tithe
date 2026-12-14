"""The instructions of the engine's card program. This list serves both sides: the C structs in kernels.cu are written from it."""
import ctypes as C
import re

SIZE = 256                     # bytes per instruction

STRUCTS = {
    # an unpacked matrix, see slab.cuh
    "Slab": "const u32* data, const u32* toff, const float* step, const u32* rowid, const int4* runs, int m, int n, int G, int C, int seg, int add",
    # a vector that still consists of partial sums: number i = sum over p of y[p * stride + i], plus bias[i]. Of many tokens: y[(p * stride + i) * 256 + token]
    "Sum": "const float* y, const float* bias, int parts, int stride",
    # the router's choice: scores z[E] of all experts -> the best k, with their weights. out: where to write the chosen numbers for later launches, or 0
    "Pick": "const float* z, int E, int k, int norm, int* out",
    # one expert matrix in a table on the card: unpacked ("fast"), or compressed ("small", MatD of codec/stream.cuh)
    "Expert": "Slab M, const float* col",
    "XSmall": "MatD d, const float* col, const u8* colc",
}
OPS = {
    "ROW": "Slab M, float* out",                                                                            # rows of an unpacked word table
    "EMBED": "int D, int parts, const signed char* R, const float* rs, const float* in, float* out, float mul",       # in x basis of the word table
    "BASIS": "int D, const signed char* R, const float* rs, const float* in, float* out",                   # basis of the word table x in
    # x += t, out = normalized x. Many tokens: f only gets the factor of each token, and LAY writes the result in the order "gemm" needs
    "NORM": "int D, int fresh, Sum t, float* x, float* out, float* f, const float* post, const float* w, float eps",
    "LAY": "int D, const float* x, const float* f, const float* w, float* out",
    # unpacked matrix x vector. src 0: the vector is x. 1: it is act(g) * u. 2: it is the result of the attention (g.y, u.y as in and mz of JOIN)
    "MUL": "Slab M, const float* x, const float* col, float* y, int src, int act, Sum g, Sum u, int nh, int nk, int hd",
    "QKV": "int nh, int nk, int hd, int rd, Sum q, Sum k, Sum v, const float* qn, const float* kn, const float2* rope, float* out, signed char* cache, float eps, int cap, int whole",
    "ATT": "int nh, int nk, int hd, int window, int cap, const float* q, const signed char* cache, float* out, float2* mz, float scale",
    "JOIN": "int nh, int nk, int hd, const float* in, const float2* mz, float* out",
    "GLU": "int n, int act, Sum g, Sum u, float* out",
    "PREP": "int n, const float* x, const float* col, const u8* colc, float2* out",                         # input of a compressed matrix
    "OUT": "int n, Sum z, float cap, float* out",                                                           # scores of the words
    # mixture of experts. ROUTE: scores of all experts z[token][E] = W x. The others choose the best k themselves from z
    "ROUTE": "int D, int E, const float* W, const float* x, float* z",
    # MUL for each chosen expert i: matrix tab[pick i], result at y + i * ystep. The input of src 1 (act(g) * u) moves by gstep bytes per expert
    "XMUL": "const Expert* tab, Pick k, const float* x, float* y, int ystep, int src, int act, Sum g, Sum u, int gstep",
    # PREP for each chosen expert of a compressed table, into out + i * ostep; src as in XMUL. Also writes the choice to k.out for the launches that follow
    "XPREP": "int n, const XSmall* tab, Pick k, const float* x, float2* out, int ostep, int src, int act, Sum g, Sum u, int gstep",
    # out = sum over the chosen experts of weight * result (y moves by ystep bytes per expert)
    "MIX": "int D, Pick k, Sum y, int ystep, float* out",
}
ACTS = {"silu": 0, "swish": 0, "gelu_pytorch_tanh": 1, "gelu_fast": 1, "gelu": 2, "relu": 3}


def _fields(text):
    out = []
    for d in text.split(","):
        t, n = re.fullmatch(r"\s*(.+?[\s*])(\w+)", d).groups()
        t = t.strip()
        out.append((n, C.c_uint64 if t.endswith("*") else C.c_int if t == "int" else C.c_float if t == "float" else KINDS[t]))
    return out


from ..codec.read import MatD
KINDS = {"MatD": MatD}
for _n, _t in STRUCTS.items():
    KINDS[_n] = type(_n, (C.Structure,), dict(_fields_=_fields(_t)))
for _i, (_n, _t) in enumerate(OPS.items()):
    KINDS[_n] = type(_n, (C.Structure,), dict(_fields_=[("code", C.c_int)] + _fields(_t), number=_i + 1))
    assert C.sizeof(KINDS[_n]) <= SIZE
Slab, Sum, Pick, Expert, XSmall = (KINDS[k] for k in ("Slab", "Sum", "Pick", "Expert", "XSmall"))


def make(name, **kw):
    """One instruction."""
    k = KINDS[name]
    if set(kw) != {f for f, _ in k._fields_[1:]}:
        raise TypeError(f"{name}: {sorted(set(kw) ^ {f for f, _ in k._fields_[1:]})}")
    return k(code=k.number, **kw)


def text(op):
    """An instruction as the card reads it."""
    return bytes(op).ljust(SIZE, bytes(1))


def header():
    """The same list as C source."""
    s = [f"#define OPSIZE {SIZE}"]
    s += [f"struct {n} {{ {t.replace(',', ';')}; }};" for n, t in STRUCTS.items()]
    s += [f"struct {n}Op {{ int code; {t.replace(',', ';')}; }};" for n, t in OPS.items()]
    s.append("enum { END, " + ", ".join(OPS) + " };")
    return "\n".join(s) + "\n"
