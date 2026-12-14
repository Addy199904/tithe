// The TITHE bitstream: 32 interleaved rANS coders per tile, alias tables with 12-bit probabilities, trellis-selected quantizers.
// Plain decoder, used to unpack whole matrices; fast.cuh holds the version the engine multiplies with.
typedef unsigned char u8; typedef unsigned short u16; typedef unsigned int u32; typedef unsigned long long u64;
#define NSYM 32
#define KM 15
#ifndef TH0                   // trellis feedback taps, stored in the container: next = (s >> 1) ^ (s & 1 ? TH0 : 0) ^ (odd level ? TH1 : 0)
#define TH0 5
#define TH1 2
#endif
__device__ __forceinline__ u32 lanelt() { return (1u << (threadIdx.x & 31)) - 1u; }
__device__ __forceinline__ float h2f(u32 h) {           // IEEE half -> float, normal numbers and zero only
    return (h & 0x7fffu) ? __uint_as_float(((h & 0x8000u) << 16) | (((h & 0x7fffu) << 13) + 0x38000000u)) : 0.f;
}
struct MatD {                 // one compressed matrix (or several stacked ones that share an input vector)
    const u16* words; const u32* toff; const u32* states; const u8* rowc; const uint2* tab; const u8* rawb;
    int m, n, seg, flags;     // flags: 1 = some class carries raw low bits, 2 = escapes present
    float scale; int nc;       // nc: number of scale classes
};
struct Dec {
    u32 x; const u16* p; int st;
    __device__ __forceinline__ void refill(bool need) {
        u32 mk = __ballot_sync(0xffffffffu, need);
        if (need) x = (x << 16) | p[__popc(mk & lanelt())];
        p += __popc(mk);
    }
    template <int FL> __device__ __forceinline__ int next(const uint2* tab, int c, const u8* rawb) {
        int q = st & 1; u32 sl = x & 4095u, bk = sl >> 7, lo = sl & 127u; uint2 e = tab[(c * 2 + q) * NSYM + bk];
        u32 sy, f, off;
        if (lo < (e.x & 255u)) { sy = bk; f = (e.x >> 8) & 8191u; off = lo; }
        else { sy = (e.x >> 21) & 31u; f = e.y & 8191u; off = lo + (e.y >> 13) - 4096u; }
        x = f * (x >> 12) + off; int k = (int)sy - KM;
        if (FL & 1) { if (sy != NSYM - 1) { int b = rawb[c]; k = (k << b) | (int)(x & ((1u << b) - 1u)); x >>= b; } }
        refill(x < 65536u);
        if (FL & 2) { bool es = sy == NSYM - 1; if (__ballot_sync(0xffffffffu, es)) { if (es) { k = (int)(x & 65535u) - 32768; x >>= 16; } refill(x < 65536u); } }
        st = (st >> 1) ^ (-q & TH0) ^ (-(k & 1) & TH1);
        return 2 * k - q;
    }
};
