// Trellis quantizer for tables with a diagonal error metric: whole rows in one launch, optional weight per entry.
#ifndef NS
#define NS 8
#endif
#define B 128
#define COMMIT 96
#define NSYM 32
#define KM 15
#define INF 1e30f
#ifndef H0
#define H0 5
#define H1 2
#endif
#define NEXT(s, p) (((s) >> 1) ^ (((s) & 1) ? H0 : 0) ^ ((p) ? H1 : 0))
__device__ __forceinline__ float bits(const float* rate, int c, int k, int b) { int hi = k >> b; return (hi < -KM || hi > KM) ? rate[c * NSYM + NSYM - 1] + 16.f : rate[c * NSYM + hi + KM] + (float)b; }
// mode 0: even / odd integers.  mode 1: zero belongs to both quantizers (even integers | zero and odd integers).  mode 2: plain scalar, even integers only
__device__ __forceinline__ float rec(int k, int q, int mode) { return (float)(q ? (mode ? 2 * k - (k > 0) + (k < 0) : 2 * k - 1) : 2 * k); }
extern "C" __global__ void tab(const float* __restrict__ T, const float* __restrict__ Wt, const float* __restrict__ rate, const unsigned char* __restrict__ rowc, const unsigned char* __restrict__ colc, const unsigned char* __restrict__ rawb, short* __restrict__ K, signed char* __restrict__ Q, int m, int n, int nctx, float mu, int mode)
{
    int r = blockIdx.x * blockDim.x + threadIdx.x; if (r >= m) return;
    const float* t = T + (size_t)r * n; const float* wt = Wt ? Wt + (size_t)r * n : 0; int rc = rowc[r], s0 = 0; short kk[B][NS]; unsigned char fr[B][NS];
    for (int j0 = 0; j0 < n;) {
        int len = n - j0 < B ? n - j0 : B, cm = j0 + len == n ? len : COMMIT; float cost[NS], nc[NS]; for (int s = 0; s < NS; s++) cost[s] = INF; cost[s0] = 0.f;
        for (int b = 0; b < len; b++) {
            int c = rc + colc[j0 + b]; if (c >= nctx) c = nctx - 1; int rb = rawb[c]; float x = t[j0 + b], w = wt ? wt[j0 + b] : 1.f; for (int s = 0; s < NS; s++) nc[s] = INF;
            for (int q = 0; q < (mode == 2 ? 1 : 2); q++) {
                float a = fabsf(x), bc[2] = {INF, INF}; int bk[2] = {0, 0}, sg = x < 0.f ? -1 : 1;
                int k0 = (int)floorf((mode || !q ? a + (float)q : fabsf(x + 1.f)) * 0.5f + 0.5f); if (k0 > 32000) k0 = 32000; if (!mode && q) sg = x + 1.f < 0.f ? -1 : 1;
                for (int u = 0; u < 6; u++) {
                    int km = u < 4 ? k0 + 1 - u : u - 4; if (km < 0) continue;
                    int k = sg * km; float d = x - rec(k, q, mode), c1 = w * d * d + mu * bits(rate, c * 2 + q, k, rb); int p = k & 1; if (c1 < bc[p]) { bc[p] = c1; bk[p] = k; }
                }
                if (mode == 2) { int p = bc[1] < bc[0]; nc[0] = cost[0] + bc[p]; kk[b][0] = (short)bk[p]; fr[b][0] = 0; break; }
                for (int s = q; s < NS; s += 2) { if (cost[s] >= INF) continue; for (int p = 0; p < 2; p++) { int s2 = NEXT(s, p); float c1 = cost[s] + bc[p]; if (c1 < nc[s2]) { nc[s2] = c1; kk[b][s2] = (short)bk[p]; fr[b][s2] = (unsigned char)s; } } }
            }
            for (int s = 0; s < NS; s++) cost[s] = nc[s];
        }
        int s = 0; for (int i = 1; i < NS; i++) if (cost[i] < cost[s]) s = i;
        int keep = s;
        for (int b = len - 1; b >= 0; b--) { if (b == cm - 1) keep = s; int f = fr[b][s]; if (b < cm) { K[(size_t)r * n + j0 + b] = kk[b][s]; Q[(size_t)r * n + j0 + b] = (signed char)(mode == 2 ? 0 : f & 1); } s = f; }
        s0 = keep; j0 += cm;
    }
}
