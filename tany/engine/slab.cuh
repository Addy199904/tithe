// Unpacked matrices of the "fast" mode.
//
// Every tile of 32 rows x 256 columns has its own width w (bits per weight). Rows are sorted so that similar ones share a tile; rowid gives their place.
// A weight is r * step(row, segment) * col(column) with r = 4h - 2P - Q. Stored are bit planes: plane 0 is S, planes 1 .. w-1 are the bits of h + 2^(w-2) - 1.
// P and Q, the trellis part, follow from S alone: Q[i] = S[i-2], P[i] = S[i] ^ S[i-1] ^ S[i-3]. With w = 1 there is no h plane and r = 2P - Q.
// Levels that do not fit the width stand in a list of 16-bit exceptions: (correction of h) << 8 | column.
// Tile in memory: words [2w][lane][4] (word i of a lane = 32 columns i / w, plane i % w), u16 [32] = end of the lane's exceptions | first S bits << 13, then the exceptions.
// toff[g * C + s] = offset / 64 | w << 27
//
// Multiplying by table lookup: for every 8 columns a table holds the sums of all 256 subsets of the 8 inputs. One byte of a plane then stands for 8 weights.
#define NW 16                                    // largest width
#define LK(o, e) (*(const float*)(T + (o) + ((e) & 0x3fcu)))
#define SUM32(a, u) { u32 z = u; float l0 = LK(cw * 4096, z << 2), l1 = LK(cw * 4096 + 1024, z >> 6), l2 = LK(cw * 4096 + 2048, z >> 14), l3 = LK(cw * 4096 + 3072, z >> 22); a += (l0 + l1) + (l2 + l3); }
#define QP(S) u32 Q = __funnelshift_l(ps, S, 2), P = S ^ __funnelshift_l(ps, S, 1) ^ __funnelshift_l(ps, S, 3); ps = S;
#define VW(i) (((i) & 3) == 0 ? b[(i) >> 2].x : ((i) & 3) == 1 ? b[(i) >> 2].y : ((i) & 3) == 2 ? b[(i) >> 2].z : b[(i) >> 2].w)
__device__ __forceinline__ int low(int w) { return w >= 2 ? (1 << (w - 2)) - 1 : 0; }       // stored value of h = 0

template <int W> __device__ __forceinline__ float tile(const u32* d, u32 first, const char* T, float all) {
    uint4 b[2 * W]; float a[W + 1];
    #pragma unroll
    for (int i = 0; i < 2 * W; i++) b[i] = *(const uint4*)(d + i * 128);
    #pragma unroll
    for (int i = 0; i <= W; i++) a[i] = 0.f;
    u32 ps = first << 29;
    #pragma unroll
    for (int cw = 0; cw < 8; cw++) {
        u32 S = VW(cw * W); QP(S) SUM32(a[0], Q) SUM32(a[1], P)
        #pragma unroll
        for (int h = 1; h < W; h++) SUM32(a[h + 1], VW(cw * W + h))
    }
    float y = 0.f;
    #pragma unroll
    for (int h = W; h >= 2; h--) y = y * 2.f + a[h];
    return 4.f * y + (W == 1 ? 2.f : -2.f) * a[1] - a[0] - 4.f * low(W) * all;
}
// any width, for the rare wide tiles (frequent words)
__device__ __noinline__ float tile_any(int w, const u32* d, u32 first, const char* T, float all) {
    float y = 0.f, q = 0.f, p = 0.f; u32 ps = first << 29;
    for (int cw = 0; cw < 8; cw++) {
        int i = cw * w; u32 S = d[(i >> 2) * 128 + (i & 3)]; QP(S) SUM32(q, Q) SUM32(p, P)
        for (int h = 1; h < w; h++) { i++; float a = 0.f; SUM32(a, d[(i >> 2) * 128 + (i & 3)]) y += a * (float)(1 << (h - 1)); }
    }
    return 4.f * y - 2.f * p - q - 4.f * low(w) * all;
}
#define TILES 8192                               // floats of shared memory for the tables, then 256 inputs and 1024 for building
#define ROOM (12280 - TILES - 256 - 1024)        // rows that fit behind them
// y = M (x * col). Every core group has its own run of tiles, about equal in work. Result: partial sums y[slice][m], or y[core group][m] when M.add
__device__ __forceinline__ float4 input4(const MULOp& o, int parts, int j);
__device__ void slab_mul(const MULOp& q, int parts, float* T) {
    Slab M = q.M; float *xs = T + TILES, *nb = xs + 256, *A = nb + 1024, *Y = q.y; int tid = threadIdx.x, nt = blockDim.x, wp = tid >> 5, lane = tid & 31;
    int4 run = M.runs[blockIdx.x]; int t0 = run.x, t1 = run.y;
    if (M.add) for (int i = tid; i < M.m; i += nt) A[i] = 0.f;
    while (t0 < t1) {
        int s = t0 / M.G, ga = t0 - s * M.G, gb = min(M.G, ga + t1 - t0); t0 += gb - ga;
        for (int i = tid * 4; i < 256; i += nt * 4) {
            int j = s * 256 + i; float4 x = make_float4(0.f, 0.f, 0.f, 0.f);
            if (j < M.n) { float4 c = *(const float4*)(q.col + j); x = input4(q, parts, j); x.x *= c.x; x.y *= c.y; x.z *= c.z; x.w *= c.w; }
            *(float4*)(xs + i) = x;
        }
        __syncthreads();
        for (int i = tid; i < 1024; i += nt) { const float* q = xs + (i >> 4) * 4; float a = i & 1 ? q[0] : 0.f; if (i & 2) a += q[1]; if (i & 4) a += q[2]; if (i & 8) a += q[3]; nb[i] = a; }
        __syncthreads();
        float X = nb[lane * 32 + 15] + nb[lane * 32 + 31];                   // sum of all inputs
        #pragma unroll
        for (int i = 16; i; i >>= 1) X += __shfl_xor_sync(0xffffffffu, X, i);
        for (int i = tid * 4; i < 8192; i += nt * 4) { const float* p = nb + (i >> 8) * 32; float4 a = *(const float4*)(p + (i & 15)); float b = p[16 + (i >> 4 & 15)]; *(float4*)(T + i) = make_float4(a.x + b, a.y + b, a.z + b, a.w + b); }
        __syncthreads();
        u32 on = M.toff[min(ga + wp, gb - 1) * M.C + s];                      // where the next tile lies, always read one tile ahead
        for (int g = ga + wp; g < gb; g += nt >> 5) {
            u32 o = on; int r = g * 32 + lane; on = M.toff[min(g + (nt >> 5), gb - 1) * M.C + s]; float st = M.step[(size_t)(s * 256 / M.seg) * M.m + r]; u32 id = M.rowid[r]; int w = o >> 27; const u32* d = M.data + (size_t)(o & 0x7ffffffu) * 16; const u16* hd = (const u16*)(d + w * 256); u32 h = hd[lane]; d += lane * 4; float y;
            #define CASE(w) case w: y = tile<w>(d, h >> 13, (const char*)T, X); break;
            switch (w) { CASE(1) CASE(2) CASE(3) CASE(4) CASE(5) CASE(6) CASE(7) default: y = tile_any(w, d, h >> 13, (const char*)T, X); }
            int e1 = h & 8191, e0 = __shfl_sync(0xffffffffu, e1, (lane + 31) & 31); if (lane == 0) e0 = 0; float z = 0.f;
            for (const u16 *e = hd + 32 + e0, *f = hd + 32 + e1; e < f; e += 4) {
                u32 q[4]; float v[4];
                #pragma unroll
                for (int k = 0; k < 4; k++) q[k] = e + k < f ? e[k] : 0u;
                #pragma unroll
                for (int k = 0; k < 4; k++) v[k] = xs[q[k] & 255];
                #pragma unroll
                for (int k = 0; k < 4; k++) z += (float)((int)(q[k] << 16) >> 24) * v[k];
            }
            y = (y + 4.f * z) * st; if (M.add) A[id] += y; else Y[(size_t)s * M.m + id] = y;
        }
        __syncthreads();
    }
    if (M.add) for (int i = tid; i < M.m; i += nt) Y[(size_t)blockIdx.x * M.m + i] = A[i];
}
// one row r (in sorted order) -> out[n], integers times row steps
__device__ void slab_row(const Slab& M, int r, float* out, int* v) {
    int g = r >> 5, lane = r & 31;
    for (int j = threadIdx.x; j < M.C * 256; j += blockDim.x) {
        u32 o = M.toff[g * M.C + (j >> 8)]; int w = o >> 27, cw = (j >> 5) & 7, c = j & 31, i = cw * w; const u32* d = M.data + (size_t)(o & 0x7ffffffu) * 16; u32 ps = ((const u16*)(d + w * 256))[lane] >> 13 << 29; d += lane * 4;
        #define AT(i) d[((i) >> 2) * 128 + ((i) & 3)]
        if (cw) ps = AT(i - w);
        u32 S = AT(i); QP(S) int h = -low(w); for (int k = 1; k < w; k++) h += (int)((AT(i + k) >> c) & 1u) << (k - 1);
        v[j] = 4 * h + (w == 1 ? 2 : -2) * (int)((P >> c) & 1u) - (int)((Q >> c) & 1u);
    }
    __syncthreads();
    for (int s = 0; s < M.C; s++) {
        u32 o = M.toff[g * M.C + s]; int w = o >> 27; const u16* hd = (const u16*)(M.data + (size_t)(o & 0x7ffffffu) * 16 + w * 256); int e0 = lane ? hd[lane - 1] & 8191 : 0, e1 = hd[lane] & 8191;
        for (int e = e0 + threadIdx.x; e < e1; e += blockDim.x) { u32 q = hd[32 + e]; atomicAdd(v + s * 256 + (q & 255), 4 * ((int)(q << 16) >> 24)); }
    }
    __syncthreads();
    for (int j = threadIdx.x; j < M.n; j += blockDim.x) out[j] = (float)v[j] * M.step[(size_t)(j / M.seg) * M.m + r];
    __syncthreads();
}
