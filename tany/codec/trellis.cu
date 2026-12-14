// Entropy-constrained trellis quantizer with per-survivor noise feedback, run as a wavefront over blocks of rows.
// One thread = one matrix row. A window of B columns is searched with a Viterbi trellis in which every survivor
// carries its own error history, so the Hessian feedback each branch sees is its own.
// Different row blocks work on different column windows in the same launch: a later row block already knows the
// errors that earlier row blocks made in its columns (output-side shaping is applied to T by the host).
#ifndef NS
#define NS 8            // trellis states
#endif
#ifndef BMAX
#define BMAX 96         // columns per window (committed + look-ahead)
#endif
#define NSYM 32         // 31 regular symbols (-15..15) + escape (index 31)
#define KM 15
#define ESCBITS 16.0f
#define INF 1e30f
#ifndef H0
#define H0 5            // feedback taps: next = (s >> 1) ^ (s & 1 ? H0 : 0) ^ (parity ? H1 : 0)
#define H1 2
#endif
#define QOF(s) ((s) & 1)
#define NEXT(s, p) (((s) >> 1) ^ (((s) & 1) ? H0 : 0) ^ ((p) ? H1 : 0))

// code length in bits of level k in context c (c already includes the quantizer type), with b raw low bits
__device__ __forceinline__ float bits(const float* rate, int c, int k, int b) {
    int hi = k >> b;
    if (hi < -KM || hi > KM) return rate[c * NSYM + NSYM - 1] + ESCBITS;
    return rate[c * NSYM + hi + KM] + (float)b;
}
// quantizer 0 = even integers, quantizer 1 = odd integers; the parity of k then selects a true mod-4 coset
__device__ __forceinline__ float rec(int k, int q) { return (float)(2 * k - q); }
struct Win { int j, B, commit, reset; };     // column window: first column, width, columns to commit, trellis restarts here

extern "C" __global__ void tq_wave(
    const float* __restrict__ T,      // m x BMAX  targets (units of the local step) for each row's current window
    const float* __restrict__ F,      // m x BMAX  input-side feedback from all earlier columns
    const float* __restrict__ U,      // [window][BMAX][BMAX] in-window feedback (row = source column)
    const Win* __restrict__ wins, const int* __restrict__ act,   // act[row block] = window index or -1
    const float* __restrict__ rate,   // [nctx*2][NSYM]
    const unsigned char* __restrict__ rowc, const unsigned char* __restrict__ colc, const unsigned char* __restrict__ rawb,
    unsigned char* __restrict__ st,   // trellis state per row, in/out
    short* __restrict__ Kout, float* __restrict__ Eout,          // m x BMAX, committed part valid
    int m, int rb, int nctx, float mu)
{
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= m) return;
    int wi = act[r / rb]; if (wi < 0) return;
    Win w0 = wins[wi]; int B = w0.B, commit = w0.commit; const float* Uw = U + (size_t)wi * BMAX * BMAX; const unsigned char* cc = colc + w0.j;
    float err[2][NS][BMAX]; short kk[2][NS][BMAX];
    float cost[NS]; int s0 = w0.reset ? 0 : st[r];
    for (int s = 0; s < NS; s++) cost[s] = INF;
    cost[s0] = 0.f;
    unsigned char stc[2][NS];                       // trellis state right after the last committed column
    int cur = 0; int rc = rowc[r];
    for (int s = 0; s < NS; s++) stc[0][s] = (unsigned char)s0;
    for (int b = 0; b < B; b++) {
        int c = rc + cc[b]; if (c >= nctx) c = nctx - 1;
        int rbt = rawb[c]; float w = T[(size_t)r * BMAX + b], t0 = w + F[(size_t)r * BMAX + b];
        float nc[NS]; int from[NS]; int nk[NS]; float ne[NS];
        for (int s = 0; s < NS; s++) { nc[s] = INF; from[s] = 0; nk[s] = 0; ne[s] = 0.f; }
        for (int s = 0; s < NS; s++) {
            if (cost[s] >= INF) continue;
            float t = t0; const float* e = err[cur][s];
            for (int l = 0; l < b; l++) t += e[l] * Uw[l * BMAX + b];
            int q = QOF(s);
            float u0 = t + (float)q, a = fabsf(u0); int k0 = (int)floorf(a * 0.5f + 0.5f);
            if (k0 > 32000) k0 = 32000;
            int sg = u0 < 0.f ? -1 : 1;
            float bc[2] = {INF, INF}; int bk[2] = {0, 0};
            for (int u = 0; u < 5; u++) {
                int km = u < 3 ? k0 + 1 - u : (u == 3 ? 0 : 1);
                if (km < 0) continue;
                int k = sg * km; float d = t - rec(k, q); float c1 = d * d + mu * bits(rate, c * 2 + q, k, rbt);
                int p = k & 1; if (c1 < bc[p]) { bc[p] = c1; bk[p] = k; }
            }
            for (int p = 0; p < 2; p++) {
                int s2 = NEXT(s, p); float c1 = cost[s] + bc[p];
                if (c1 < nc[s2]) { nc[s2] = c1; from[s2] = s; nk[s2] = bk[p]; ne[s2] = w - rec(bk[p], q); }
            }
        }
        int nx = cur ^ 1;
        for (int s = 0; s < NS; s++) {
            cost[s] = nc[s];
            if (nc[s] >= INF) continue;
            int f = from[s];
            for (int l = 0; l < b; l++) { err[nx][s][l] = err[cur][f][l]; kk[nx][s][l] = kk[cur][f][l]; }
            err[nx][s][b] = ne[s]; kk[nx][s][b] = (short)nk[s];
            stc[nx][s] = b == commit - 1 ? (unsigned char)s : stc[cur][f];
        }
        cur = nx;
    }
    int bs = 0; for (int s = 1; s < NS; s++) if (cost[s] < cost[bs]) bs = s;
    for (int b = 0; b < commit; b++) { Kout[(size_t)r * BMAX + b] = kk[cur][bs][b]; Eout[(size_t)r * BMAX + b] = err[cur][bs][b]; }
    st[r] = stc[cur][bs];
}

// replay the trellis to find which quantizer (0/1) is in force at each position
extern "C" __global__ void tq_states(const short* K, signed char* Q, int m, int n, int seg) {
    int r = blockIdx.x * blockDim.x + threadIdx.x; if (r >= m) return;
    int s = 0;
    for (int j = 0; j < n; j++) { if (j % seg == 0) s = 0; Q[(size_t)r * n + j] = (signed char)QOF(s); s = NEXT(s, K[(size_t)r * n + j] & 1); }
}
