// Warp-interleaved rANS encoder (runs backwards). One warp = one tile of 32 rows x one column segment.
typedef unsigned char u8; typedef unsigned short u16; typedef unsigned int u32;
#define NSYM 32
#define KM 15
__device__ __forceinline__ u32 lt() { return (1u << (threadIdx.x & 31)) - 1u; }
struct Em { u16* base; int pos; };
__device__ __forceinline__ void push(u32& x, u32 xmax_hi, u32 f, u32 shift, Em& e, bool active) {
    // emit one word if x >= f << shift
    bool need = active && ((unsigned long long)x >= ((unsigned long long)f << shift));
    u32 mk = __ballot_sync(0xffffffffu, need); e.pos -= __popc(mk);
    if (need) { e.base[e.pos + __popc(mk & lt())] = (u16)x; x >>= 16; }
}
extern "C" __global__ void rans_enc(
    const short* __restrict__ K, const u8* __restrict__ Q, const u8* __restrict__ rowc, const u8* __restrict__ colc, const u8* __restrict__ rawb,
    const int* __restrict__ freq, const int* __restrict__ cum, const u16* __restrict__ slot,   // [ctx2][32], [ctx2][32], [ctx2][4096]
    const u16* __restrict__ payload,    // [nseg][m]
    u16* __restrict__ out, u32* __restrict__ cnt, u32* __restrict__ states,
    int m, int n, int seg, int cap, int tile0, int ntiles)
{
    int w = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; if (w >= ntiles) return;
    int lane = threadIdx.x & 31, t = tile0 + w, tr = m / 32, s = t / tr, r = (t % tr) * 32 + lane;
    int j0 = s * seg, j1 = min(n, j0 + seg); u32 x = 0x10000u | payload[(size_t)s * m + r]; Em e = {out + (size_t)w * cap, cap};
    int rc = rowc[r];
    for (int j = j1 - 1; j >= j0; j--) {
        int k = K[(size_t)r * n + j], c = rc + colc[j], b = rawb[c], q = Q[(size_t)r * n + j], hi = k >> b; c = c * 2 + q;
        bool esc = hi < -KM || hi > KM; int sy = esc ? NSYM - 1 : hi + KM;
        // escape: 16 raw bits (k + 32768) coded after the symbol, so pushed first here
        if (__ballot_sync(0xffffffffu, esc)) { push(x, 0, 1, 16, e, esc); if (esc) x = (x << 16) | (u32)(k + 32768); }
        u32 f = freq[c * NSYM + sy]; int bb = esc ? 0 : b;
        push(x, 0, f, 20 - bb, e, true);
        if (bb) x = (x << bb) | (u32)(k & ((1 << bb) - 1));
        x = ((x / f) << 12) | slot[c * 4096 + cum[c * NSYM + sy] + x % f];
    }
    states[(size_t)w * 32 + lane] = x; if (lane == 0) cnt[w] = cap - e.pos;
}
