// The engine's inner loop. Same bitstream as mv.cuh, with the lookup tables rearranged at load time so that the main path has no branches.
// One class = 65 entries of 8 bytes (520 bytes): 32 buckets for each of the two quantizers, then (raw bit count, raw bit mask).
// entry.x (the bucket's own symbol): [threshold:13][2k:7][frequency:12]    entry.y (its alias): [offset:13 signed][2k:7][frequency:12]
// The 8-state trellis is a recurrence: q[t+1] = q[t] ^ q[t-2] ^ parity(k[t-1])
#if TH0 != 5 || TH1 != 2
#error "this engine expects the 8-state trellis"
#endif
#define CLS 520u
struct Fast {
    u32 x; const u16* p; u32 q0, q1, q2; int vp, mx;         // q*: quantizer of this and the two previous steps (0 or 2); vp: previous 2k; mx: largest table level seen (32 marks an escape)
    __device__ __forceinline__ Fast(u32 state, const u16* words) { x = state; p = words; q0 = q1 = q2 = 0; vp = mx = 0; }
    __device__ __forceinline__ void refill(u32 lt) {
        bool need = x < 65536u; u32 mk = __ballot_sync(0xffffffffu, need);
        if (need) x = (x << 16) | p[__popc(mk & lt)];
        p += __popc(mk);
    }
    // One weight, as twice its integer level 2k - q. a = T + (row class + column class) * 520. The fast form (SLOW 0) ignores escapes and only records them in mx.
    template <int SLOW> __device__ __forceinline__ int next(const char* a, u32 lt) {
        u32 lo = x & 127u, off = lo; uint2 e = *(const uint2*)(a + (((x >> 4) & 0xF8u) + (q0 << 7))), rw = *(const uint2*)(a + 512); u32 u = e.x;
        if (lo >= (e.x >> 19)) { u = e.y; off = lo + (u32)((int)e.y >> 19); }
        x = (u & 4095u) * (x >> 12) + off; int V = (int)(u << 13) >> 25;
        if (SLOW) {
            bool es = V == 32; if (!es) { V = (V << rw.x) + 2 * (int)(x & rw.y); x >>= rw.x; }
            refill(lt); if (__any_sync(0xffffffffu, es)) { if (es) { V = 2 * ((int)(x & 65535u) - 32768); x >>= 16; } refill(lt); }
        } else { mx = max(mx, V); V = (V << rw.x) + 2 * (int)(x & rw.y); x >>= rw.x; refill(lt); }
        int r = V + V - (int)q0; u32 qn = ((u32)vp ^ q0 ^ q2) & 2u; q2 = q1; q1 = q0; q0 = qn; vp = V; return r;
    }
    // Four weights at once: decode without checking, then redo the group (well under 1% of the time) if some lane met an escape. Finally ask for the bytes needed a few groups later.
    __device__ __forceinline__ void four(const char* T, const u32* c, float* v, u32 lt, int lane) {
        Fast s = *this; mx = 0;
        #pragma unroll
        for (int k = 0; k < 4; k++) v[k] = (float)next<0>(T + c[k], lt);
        if (__any_sync(0xffffffffu, mx == 32)) { *this = s; for (int k = 0; k < 4; k++) v[k] = (float)next<1>(T + c[k], lt); }
        asm volatile("prefetch.global.L1 [%0];" :: "l"(p + 96 + lane));
    }
};
// A block is as large as a whole GPU core group can hold, so that one copy of the tables in shared memory serves all of it.
#define TILE extern __shared__ uint2 TT[]; for (int i = threadIdx.x; i < M.nc * 65; i += blockDim.x) TT[i] = M.tab[i]; __syncthreads(); \
    int tr = M.m >> 5, t = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), ns = (M.n + M.seg - 1) / M.seg; if (t >= tr * ns) return; \
    int lane = threadIdx.x & 31, s = t / tr, r = (t - s * tr) * 32 + lane, j0 = s * M.seg, j1 = min(M.n, j0 + M.seg); u32 lt = lanelt(), rc = M.rowc[r] * CLS; const char* T = (const char*)TT; Fast d(M.states[t * 32 + lane], M.words + M.toff[t]);
// Y[seg][m] partial sums for one input vector; X[j] = (scaled input, column class * 520), fetched one group ahead
extern "C" __global__ __launch_bounds__(1024, 1) void mv1(MatD M, const float2* __restrict__ X, float* __restrict__ Y) {
    TILE float acc = 0.f; const float4* X4 = (const float4*)(X + j0); float4 a = X4[0], b = X4[1];
    for (int j = j0; j < j1; j += 4) {
        X4 += 2; float4 a1 = X4[0], b1 = X4[1]; u32 c[4] = { rc + __float_as_uint(a.y), rc + __float_as_uint(a.w), rc + __float_as_uint(b.y), rc + __float_as_uint(b.w) }; float v[4]; d.four(T, c, v, lt, lane);
        acc += a.x * v[0]; acc += a.z * v[1]; acc += b.x * v[2]; acc += b.z * v[3]; a = a1; b = b1;
    }
    Y[s * M.m + r] = acc * h2f(d.x & 65535u) * (M.scale * .5f);
}
// Sixteen input vectors at once: X[j][16] in bfloat16
extern "C" __global__ __launch_bounds__(768, 1) void mv16(MatD M, const uint4* __restrict__ X, const u8* __restrict__ colc, float* __restrict__ Y) {
    TILE float a[16]; for (int b = 0; b < 16; b++) a[b] = 0.f;
    X += 2 * j0; colc += j0; uint4 p = X[0], q = X[1]; u32 cc = *(const u32*)colc;
    for (int j = j0; j < j1; j += 4) {
        colc += 4; u32 c1 = *(const u32*)colc, c[4] = { rc + (cc & 255u) * CLS, rc + ((cc >> 8) & 255u) * CLS, rc + ((cc >> 16) & 255u) * CLS, rc + (cc >> 24) * CLS }; float v[4]; d.four(T, c, v, lt, lane); cc = c1;
        #define LO(z) __uint_as_float(z << 16)
        #define HI(z) __uint_as_float(z & 0xffff0000u)
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            X += 2; uint4 p1 = X[0], q1 = X[1]; float w = v[k];
            a[0] += w * LO(p.x); a[1] += w * HI(p.x); a[2] += w * LO(p.y); a[3] += w * HI(p.y); a[4] += w * LO(p.z); a[5] += w * HI(p.z); a[6] += w * LO(p.w); a[7] += w * HI(p.w);
            a[8] += w * LO(q.x); a[9] += w * HI(q.x); a[10] += w * LO(q.y); a[11] += w * HI(q.y); a[12] += w * LO(q.z); a[13] += w * HI(q.z); a[14] += w * LO(q.w); a[15] += w * HI(q.w);
            p = p1; q = q1;
        }
    }
    float c = h2f(d.x & 65535u) * (M.scale * .5f); for (int b = 0; b < 16; b++) Y[((size_t)b * ns + s) * M.m + r] = a[b] * c;
}
// Rows of compressed matrices: one warp per requested row (its 31 neighbours are decoded and dropped). want[w] = (matrix, row)
extern "C" __global__ void rowdec(const MatD* Ms, const u64* colcs, const int2* want, float* out, int nr) {
    int w = blockIdx.x; if (w >= nr) return;
    int2 q = want[w]; MatD M = Ms[q.x]; const u8* colc = (const u8*)colcs[q.x]; int r = q.y, lane = threadIdx.x, tr = M.m >> 5; bool me = lane == (r & 31); float* o = out + (size_t)w * M.n; u32 lt = lanelt(), rc = M.rowc[(r & ~31) + lane] * CLS;
    for (int j0 = 0, t = r >> 5; j0 < M.n; j0 += M.seg, t += tr) {
        Fast d(M.states[t * 32 + lane], M.words + M.toff[t]); int j1 = min(M.n, j0 + M.seg);
        for (int j = j0; j < j1; j += 4) { u32 cc = *(const u32*)(colc + j), c[4] = { rc + (cc & 255u) * CLS, rc + ((cc >> 8) & 255u) * CLS, rc + ((cc >> 16) & 255u) * CLS, rc + (cc >> 24) * CLS }; float v[4]; d.four((const char*)M.tab, c, v, lt, lane); if (me) for (int k = 0; k < 4; k++) o[j + k] = v[k]; }
        float a = h2f(d.x & 65535u) * (M.scale * .5f); if (me) for (int j = j0; j < j1; j++) o[j] *= a;
    }
}
// scaled inputs for the products: pairs (value, column class * 520), or bfloat16 in rows of 16
extern "C" __global__ void xprep1(const float* x, const u8* colb, const u8* colc, float2* X, int n) {
    int j = blockIdx.x * blockDim.x + threadIdx.x; if (j >= n) return;
    X[j] = make_float2(x[j] * exp2f(colb[j] * 0.0625f - 8.f), __uint_as_float(colc[j] * CLS));
}
__device__ __forceinline__ void putx(float* X, int i, int b, float v, const u8* colc, int batched) {
    if (batched) ((u16*)X)[(size_t)i * 16 + b] = (u16)((__float_as_uint(v) + 0x8000u) >> 16); else { X[i * 2] = v; X[i * 2 + 1] = __uint_as_float(colc[i] * CLS); }
}
__device__ __forceinline__ float getx(const float* X, int i, int b, int batched) { return batched ? __uint_as_float((u32)((const u16*)X)[(size_t)i * 16 + b] << 16) : X[i * 2]; }
