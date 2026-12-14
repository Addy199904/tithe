// The engine's card programs. codec/stream.cuh, codec/fast.cuh and the instruction structs (ops.py) are put in front of this file.
//
// vm1 and vmn (one token, many tokens): one launch works through a list of instructions. There is one block per core group, and all of them meet after every instruction.
// That costs about 1 us per instruction; a launch of its own for each would cost 12 us of processor time.
#define NT 512                                   // threads per block
#define all32 0xffffffffu
typedef signed char s8;

// ---------------------------------------------------------------- helpers
// c[0]: arrivals so far, c[32]: finished meetings, c[64]: something went wrong (err tells the processor). False: give up, which is better than a hanging display driver
__device__ __forceinline__ bool meet(volatile u32* c, u32 k, volatile u32* ok, volatile u32* err) {
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence(); u32 good = 1;
        if (atomicAdd((u32*)c, 1u) % gridDim.x == gridDim.x - 1) c[32] = k + 1;
        else for (int n = 0; (int)(c[32] - (k + 1)) < 0; n++) if (n > 2000000 || c[64]) { c[64] = 1; *err = 1; good = 0; break; }
        __threadfence(); *ok = good;
    }
    __syncthreads(); return *ok != 0;
}
// sum or largest value over all threads of the block
__device__ __forceinline__ float total(float v, float* tmp, bool most = false) {
    #pragma unroll
    for (int i = 16; i; i >>= 1) { float u = __shfl_xor_sync(all32, v, i); v = most ? fmaxf(v, u) : v + u; }
    if ((threadIdx.x & 31) == 0) tmp[threadIdx.x >> 5] = v;
    __syncthreads(); v = tmp[0];
    #pragma unroll
    for (int i = 1; i < NT / 32; i++) v = most ? fmaxf(v, tmp[i]) : v + tmp[i];
    __syncthreads(); return v;
}
__device__ __forceinline__ float4 add(float4 a, float4 b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }
// Numbers of a single token lie in a row. Of many tokens they lie as [number][token], with LOT tokens side by side: that suits "gemm", which works on many tokens at once
#define LOT 256
// four neighbouring numbers of token b's vector, which still consists of partial sums [part][stride numbers]
__device__ __forceinline__ float4 sum4(const Sum& s, int nb, int b, int i) {
    float4 r = make_float4(0.f, 0.f, 0.f, 0.f), v[8];
    if (nb > 1) {
        const float* y = s.y + (size_t)i * LOT + b;
        for (int p = 0; p < s.parts; p++, y += (size_t)s.stride * LOT) r = add(r, make_float4(y[0], y[LOT], y[2 * LOT], y[3 * LOT]));
    } else for (int p = 0; p < s.parts; p += 8) {
        #pragma unroll
        for (int q = 0; q < 8; q++) { v[q] = make_float4(0.f, 0.f, 0.f, 0.f); if (p + q < s.parts) v[q] = *(const float4*)(s.y + (size_t)(p + q) * s.stride + i); }
        r = add(r, add(add(add(v[0], v[1]), add(v[2], v[3])), add(add(v[4], v[5]), add(v[6], v[7]))));
    }
    if (s.bias) r = add(r, *(const float4*)(s.bias + i));
    return r;
}
// bytes -128 .. 127 of a word as floats (a + 384) / 256, without the slow conversion instruction. First flip the top bits: w ^ 0x80808080
#define FB0(w) __uint_as_float((((w) << 15) & 0x7f8000u) | 0x3f800000u)
#define FB1(w) __uint_as_float((((w) << 7) & 0x7f8000u) | 0x3f800000u)
#define FB2(w) __uint_as_float((((w) >> 1) & 0x7f8000u) | 0x3f800000u)
#define FB3(w) __uint_as_float((((w) >> 9) & 0x7f8000u) | 0x3f800000u)
#define FLIP 0x80808080u
__device__ __forceinline__ float bf(u16 v) { return __uint_as_float((u32)v << 16); }
__device__ __forceinline__ int dot4(u32 a, u32 b, int c) { int d; asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d; }

// a / b for whole numbers, a < 2^20. The ordinary division takes several times longer
__device__ __forceinline__ int quo(int a, int b) { float r; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"((float)b)); return (int)(((float)a + .5f) * r); }

#include "slab.cuh"

// ---------------------------------------------------------------- words
// out[j] = sum over i of in[i] rs[i] R[i][j]. One token: every block takes some i and leaves a partial sum. Several tokens: one block each
__device__ void embed(const EMBEDOp& o, int nb, float* S) {
    int tid = threadIdx.x;
    for (int b = o.parts > 1 ? 0 : blockIdx.x; b < nb; b += o.parts > 1 ? 1 : gridDim.x) {
        int p = o.parts > 1 ? blockIdx.x : 0, i0 = (int)((long long)o.D * p / o.parts), i1 = (int)((long long)o.D * (p + 1) / o.parts); const float* in = o.in + (size_t)b * o.D;
        for (int i = i0 + tid; i < i1; i += NT) S[i - i0] = in[i] * o.rs[i] * o.mul;
        __syncthreads();
        for (int j = tid * 4; j < o.D; j += NT * 4) {
            float a[4] = { 0.f, 0.f, 0.f, 0.f }, s = 0.f;
            for (int i = i0; i < i1; i += 4) {
                u32 w[4];
                #pragma unroll
                for (int k = 0; k < 4; k++) w[k] = i + k < i1 ? *(const u32*)(o.R + (size_t)(i + k) * o.D + j) ^ FLIP : 0u;
                #pragma unroll
                for (int k = 0; k < 4; k++) if (i + k < i1) { float c = S[i + k - i0]; s += c; a[0] += c * FB0(w[k]); a[1] += c * FB1(w[k]); a[2] += c * FB2(w[k]); a[3] += c * FB3(w[k]); }
            }
            #pragma unroll
            for (int k = 0; k < 4; k++) a[k] = 256.f * a[k] - 384.f * s;
            if (nb == 1) *(float4*)(o.out + (size_t)p * o.D + j) = make_float4(a[0], a[1], a[2], a[3]);
            else for (int k = 0; k < 4; k++) o.out[(size_t)(j + k) * LOT + b] = a[k];
        }
        __syncthreads();
    }
}
// out[i] = rs[i] * sum over j of R[i][j] x[j], for one token
__device__ void basis(const BASISOp& o, int at, float* S) {
    const float* x = o.in + (size_t)at * o.D; float all = 0.f;
    for (int j = threadIdx.x; j < o.D; j += NT) S[j] = x[j];
    __syncthreads();
    for (int j = threadIdx.x; j < o.D; j += NT) all += S[j];
    all = total(all, S + o.D);
    for (int i = blockIdx.x * NT + threadIdx.x; i < o.D; i += gridDim.x * NT) {
        const s8* R = o.R + (size_t)i * o.D; float a = 0.f;
        for (int j = 0; j < o.D; j += 64) {
            uint4 u[4];
            #pragma unroll
            for (int k = 0; k < 4; k++) { u[k] = make_uint4(0u, 0u, 0u, 0u); if (j + 16 * k < o.D) u[k] = *(const uint4*)(R + j + 16 * k); }
            #define W4(word, p) { u32 z_ = (word) ^ FLIP; float4 f_ = *(const float4*)(p); a += f_.x * FB0(z_); a += f_.y * FB1(z_); a += f_.z * FB2(z_); a += f_.w * FB3(z_); }
            #pragma unroll
            for (int k = 0; k < 4; k++) if (j + 16 * k < o.D) { const float* q = S + j + 16 * k; W4(u[k].x, q) W4(u[k].y, q + 4) W4(u[k].z, q + 8) W4(u[k].w, q + 12) }
        }
        o.out[i] = o.rs[i] * (256.f * a - 384.f * all);
    }
}
__device__ void scores(const OUTOp& o) {
    for (int i = (blockIdx.x * NT + threadIdx.x) * 4; i < o.n; i += gridDim.x * NT * 4) {
        float4 z = sum4(o.z, 1, 0, i); float v[4] = { z.x, z.y, z.z, z.w };
        for (int k = 0; k < 4; k++) if (i + k < o.n) o.out[i + k] = o.cap > 0.f ? o.cap * tanhf(v[k] / o.cap) : v[k];
    }
}

// ---------------------------------------------------------------- layers
// The input of a matrix: f(token, column), four columns and four tokens per thread
template <class F> __device__ __forceinline__ void spread(float* out, int n, int nb, F f) {
    int me = blockIdx.x * NT + threadIdx.x, c = (n + 31 & ~31) / 4; float4 no = make_float4(0.f, 0.f, 0.f, 0.f);
    if (nb == 1) for (int j = me * 4; j < n; j += gridDim.x * NT * 4) *(float4*)(out + j) = f(0, j);
    else for (int i = me; i < (nb + 7) / 8 * 2 * c; i += gridDim.x * NT) {
        int b = i / c * 4, j = i % c * 4; bool in = j < n; float4 v0 = in && b < nb ? f(b, j) : no, v1 = in && b + 1 < nb ? f(b + 1, j) : no, v2 = in && b + 2 < nb ? f(b + 2, j) : no, v3 = in && b + 3 < nb ? f(b + 3, j) : no;
        float* o = out + (size_t)j * LOT + b;
        *(float4*)o = make_float4(v0.x, v1.x, v2.x, v3.x); *(float4*)(o + LOT) = make_float4(v0.y, v1.y, v2.y, v3.y); *(float4*)(o + 2 * LOT) = make_float4(v0.z, v1.z, v2.z, v3.z); *(float4*)(o + 3 * LOT) = make_float4(v0.w, v1.w, v2.w, v3.w);
    }
}
__device__ __forceinline__ float shrink(const float* v, int n, float eps, float* tmp) {       // 1 / sqrt(mean(v^2) + eps)
    float s = 0.f; for (int i = threadIdx.x; i < n; i += NT) s += v[i] * v[i];
    return rsqrtf(total(s, tmp) / n + eps);
}
__device__ void norm(const NORMOp& o, int nb, float* S) {
    for (int b = blockIdx.x; b < nb; b += gridDim.x) {
        float* x = o.x + (size_t)b * o.D;
        for (int i = threadIdx.x * 4; i < o.D; i += NT * 4) *(float4*)(S + i) = sum4(o.t, nb, b, i);
        __syncthreads();
        if (o.post) { float s = shrink(S, o.D, o.eps, S + o.D); for (int i = threadIdx.x; i < o.D; i += NT) S[i] *= s * o.post[i]; }
        for (int i = threadIdx.x; i < o.D; i += NT) { float v = o.fresh ? S[i] : S[i] + x[i]; x[i] = v; S[i] = v; }
        __syncthreads();
        float s = shrink(S, o.D, o.eps, S + o.D);
        if (o.f) { if (threadIdx.x == 0) o.f[b] = s; }
        else for (int i = threadIdx.x; i < o.D; i += NT) o.out[(size_t)b * o.D + i] = o.w ? S[i] * s * o.w[i] : S[i];
        __syncthreads();
    }
}
__device__ void lay(const LAYOp& o, int nb) {
    spread(o.out, o.D, nb, [&](int b, int j) { float s = o.w ? o.f[b] : 1.f; float4 v = *(const float4*)(o.x + (size_t)b * o.D + j), w = o.w ? *(const float4*)(o.w + j) : make_float4(1.f, 1.f, 1.f, 1.f); return make_float4(v.x * s * w.x, v.y * s * w.y, v.z * s * w.z, v.w * s * w.w); });
}
// The cache of a layer. Values have 8 bits, keys 12 (with 8, one next word in 60 changes). 32 neighbouring numbers share a bfloat16 step.
// k: upper 8 bits of the keys [kv head][place][hd], v: values, kl: lower 4 bits of the keys (byte i of 16: numbers i and i + 16), ks and vs: steps
struct Cache {
    s8 *k, *v; u8* kl; u16 *ks, *vs;
    __device__ __forceinline__ Cache(const s8* c, int nk, int cap, int hd) { size_t n = (size_t)nk * cap * hd; k = (s8*)c; v = k + n; kl = (u8*)(v + n); ks = (u16*)(kl + n / 2); vs = ks + n / 32; }
};
// number i of a list of heads, turned by its position
__device__ __forceinline__ float turn(const float* v, int i, int hd, int half, const float2* rope) {
    int d = i % hd; float r = v[i]; if (d >= 2 * half) return r;
    float2 c = rope[d < half ? d : d - half]; return d < half ? r * c.x - v[i + half] * c.y : r * c.x + v[i - half] * c.y;
}
// questions (kept as floats), keys and values (into the cache) of the new tokens: adds up, normalizes, turns by position
__device__ void qkv(const QKVOp& o, int nb, int pos, float* S) {
    int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5, hd = o.hd, nq = o.nh * hd, nv = o.nk * hd, gw = hd / 32, whole = nq + 2 * nv <= 12280; Cache C(o.cache, o.nk, o.cap, hd);
    for (int b = blockIdx.x; b < nb; b += gridDim.x) for (int part = 0; part < (whole ? 1 : 3); part++) {
        bool dq = whole || part == 0, dk = whole || part == 1, dv = whole || part == 2; float *Q = S, *K = whole ? Q + nq : S, *V = whole ? K + nv : S;
        if (dq) for (int i = tid * 4; i < nq; i += NT * 4) *(float4*)(Q + i) = sum4(o.q, nb, b, i);
        if (dk) for (int i = tid * 4; i < nv; i += NT * 4) *(float4*)(K + i) = sum4(o.k, nb, b, i);
        if (dv) for (int i = tid * 4; i < nv; i += NT * 4) *(float4*)(V + i) = sum4(o.v, nb, b, i);
        __syncthreads();
        if (o.qn && o.whole) {                                                            // all questions together, all keys together
            float* tmp = S + (whole ? nq + 2 * nv : max(nq, nv));
            if (dq) { float s = shrink(Q, nq, o.eps, tmp); for (int i = tid; i < nq; i += NT) Q[i] *= s * o.qn[i]; }
            if (dk) { float s = shrink(K, nv, o.eps, tmp); for (int i = tid; i < nv; i += NT) K[i] *= s * o.kn[i]; }
            __syncthreads();
        } else if (o.qn) {                                                                // every head normalized by itself
            for (int h = wp; h < o.nh + o.nk; h += NT / 32) {
                bool q = h < o.nh; if (!(q ? dq : dk)) continue;
                float *v = q ? Q + h * hd : K + (h - o.nh) * hd, s = 0.f; const float* w = q ? o.qn : o.kn;
                for (int i = lane; i < hd; i += 32) s += v[i] * v[i];
                for (int i = 16; i; i >>= 1) s += __shfl_xor_sync(all32, s, i);
                s = rsqrtf(s / hd + o.eps); for (int i = lane; i < hd; i += 32) v[i] *= s * w[i];
            }
            __syncthreads();
        }
        int half = o.rd / 2; const float2* rope = o.rope + (size_t)(pos + b) * half;
        if (dq) for (int i = tid; i < nq; i += NT) o.out[(size_t)b * nq + i] = turn(Q, i, hd, half, rope);
        for (int w = wp; w < 2 * o.nk * gw; w += NT / 32) {                               // 32 numbers of a key or value per warp
            bool k = w < o.nk * gw; if (!(k ? dk : dv)) continue;
            int u = k ? w : w - o.nk * gw, i = u * 32 + lane, g = u / gw, c = u % gw; float v = k ? turn(K, i, hd, half, rope) : V[i], m = fabsf(v);
            for (int j = 16; j; j >>= 1) m = fmaxf(m, __shfl_xor_sync(all32, m, j));
            int top = k ? 2047 : 127; u16 st = (u16)((__float_as_uint(m / top) + 0xffffu) >> 16); float f = bf(st); int q = f > 0.f ? __float2int_rn(v / f) : 0; q = max(-top, min(top, q));
            size_t at = (size_t)g * o.cap + pos + b; (k ? C.k : C.v)[at * hd + c * 32 + lane] = (s8)(k ? q >> 4 : q); if (lane == 0) (k ? C.ks : C.vs)[at * gw + c] = st;
            int q2 = __shfl_xor_sync(all32, q, 16); if (k && lane < 16) C.kl[at * hd / 2 + c * 16 + lane] = (u8)((q & 15) | (q2 & 15) << 4);
        }
        __syncthreads();
    }
}
// Attention. A job is (some neighbouring tokens: a team, kv head, piece of the past). All its questions (token, head) meet the same keys and values, so that these are fetched and
// unpacked only once. The job goes through its piece in stretches, and keeps a running softmax for every question: largest score, sum of the weights, weighted sum of the values.
// "join" puts the pieces together. The core groups work on different tokens but on the same past at the same time, so that most of it comes from the cache.
#define NIB(x) ((x) & 0x0f0f0f0fu)
#define DOT8(a, b, c, d) dot4(a.x, c.x, dot4(a.y, c.y, dot4(a.z, c.z, dot4(a.w, c.w, dot4(b.x, d.x, dot4(b.y, d.y, dot4(b.z, d.z, dot4(b.w, d.w, 0))))))))
#define EACH(i, n) _Pragma("unroll") for (int i = 0; i < n; i++)
// every lane brings 8 numbers; lane l gets the sum (or the largest) of number l % 8 over the warp. Each round halves what is left to do
__device__ __forceinline__ float fold8(const float* s, bool most) {
    int lane = threadIdx.x & 31; float a[4], b[2], c, t; bool x = lane & 4, y = lane & 2, z = lane & 1;
    #define FOLD(to, p, q, up, d) { t = __shfl_xor_sync(all32, up ? p : q, d); to = up ? q : p; to = most ? fmaxf(to, t) : to + t; }
    EACH(i, 4) FOLD(a[i], s[i], s[i + 4], x, 4)
    EACH(i, 2) FOLD(b[i], a[i], a[i + 2], y, 2)
    FOLD(c, b[0], b[1], z, 1) FOLD(c, c, c, z, 8) FOLD(c, c, c, z, 16) return c;
}
__device__ void attention(const ATTOp& o, int nb, int pos, int team, int parts, float* S) {
    int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5, hd = o.hd, gw = hd >> 5, HG = quo(o.nh, o.nk), tj = quo(nb + team - 1, team), NQ = team * HG, QG = (NQ + 7) >> 3, QN = QG * 8; Cache C(o.cache, o.nk, o.cap, hd);
    int wk = quo(16, QG), qg = quo(wp, wk), q0 = qg * 8, len = wk * 32, me = tid - qg * len; bool on = qg < QG;                                 // scores: a thread has 8 questions and one place
    int roles = gw * QG, subs = quo(16, roles), sub = quo(wp, roles), v0 = quo(wp - sub * roles, gw), d0 = (wp - sub * roles - v0 * gw) * 32 + (lane >> 2) * 4; v0 *= 8;         // values: 8 questions, 4 numbers, every (4 subs)th place
    // shared memory: weights [place][question], later sums of the values; questions as 16-bit integers, split into two byte planes, and their steps; running sums, largest scores, sums of the weights; what the last round shrinks by
    float *E = S, *QS = S + 6144, *RV = S + 6272, *RM = S + 10368, *RZ = RM + 32, *FO = RZ + 32, *tmp = FO + 32; u32 *QW = (u32*)(S + 4096), tk[2] = { 0u, 0u };
    int tt = quo(q0, HG), th = q0 - tt * HG;
    EACH(i, 8) { tk[i >> 2] |= (u32)tt << (i & 3) * 8; if (++th == HG) { th = 0; tt++; } }                // the token of each question
    for (int it = blockIdx.x; it < tj * o.nk * parts; it += gridDim.x) {
        int gp = quo(it, tj), t0 = (it - gp * tj) * team, T1 = min(team, nb - t0), g = quo(gp, parts), p = gp - g * parts, end = pos + t0 + T1, lo = o.window ? max(0, pos + t0 + 1 - o.window) : 0;
        int each = quo(end - lo, parts), rest = end - lo - each * parts, a = lo + p * each + min(p, rest), a1 = a + each + (p < rest);
        for (int w = wp; w < T1 * HG * gw; w += NT / 32) {
            int q = quo(w, gw), k = w - q * gw, t1 = quo(q, HG); float v = o.q[((size_t)(t0 + t1) * o.nh + (g - t1) * HG + q) * hd + k * 32 + lane], m = fabsf(v);
            for (int j = 16; j; j >>= 1) m = fmaxf(m, __shfl_xor_sync(all32, m, j));
            float f = m * (1.f / 32512.f); int i = f > 0.f ? __float2int_rn(v / f) : 0, hi = (i + 128) >> 8; s8* t = (s8*)(QW + q * (hd >> 1) + k * 16) + (lane >> 4) * 32 + (lane & 15);
            t[0] = (s8)hi; t[16] = (s8)(i - 256 * hi); if (lane == 0) QS[q * gw + k] = f * 16.f * o.scale;          // [16 high bytes][16 low bytes], twice per 32 numbers
        }
        for (int i = tid; i < QN * hd; i += NT) RV[i] = 0.f;
        if (tid < QN) { RM[tid] = -1e30f; RZ[tid] = 0.f; }
        __syncthreads();
        for (int j0 = a; j0 < a1; j0 += len) {
            int n = min(len, a1 - j0); size_t at = (size_t)g * o.cap + j0; float s[8];
            EACH(i, 8) s[i] = 0.f;
            if (on && me < n) {
                const uint4 *k = (const uint4*)(C.k + (at + me) * hd), *kl = (const uint4*)(C.kl + (at + me) * (hd >> 1)); const u16* ks = C.ks + (at + me) * gw;
                for (int w = 0; w < gw; w++) {
                    uint4 k0 = k[2 * w], k1 = k[2 * w + 1], e = kl[w], e0 = make_uint4(NIB(e.x), NIB(e.y), NIB(e.z), NIB(e.w)), e1 = make_uint4(NIB(e.x >> 4), NIB(e.y >> 4), NIB(e.z >> 4), NIB(e.w >> 4)); float st = bf(ks[w]);
                    EACH(i, 8) if (q0 + i < NQ) {
                        const uint4* t = (const uint4*)(QW + (q0 + i) * (hd >> 1) + w * 16); uint4 h0 = t[0], l0 = t[1], h1 = t[2], l1 = t[3];
                        int H = DOT8(k0, k1, h0, h1), L = DOT8(k0, k1, l0, l1), M = DOT8(e0, e1, h0, h1); s[i] += (float)(H * 256 + L + M * 16) * QS[(q0 + i) * gw + w] * st;       // (16 key + low) (256 high + low), without low times low
                    }
                }
            }
            EACH(i, 8) { int t = (tk[i >> 2] >> (i & 3) * 8) & 255, e = pos + t0 + t + 1, x = j0 + me; if (me >= n || t >= T1 || x >= e || (o.window && x < e - o.window)) s[i] = -1e30f; }
            float f = fold8(s, true); if (lane < 8) tmp[wp * 8 + lane] = f;
            __syncthreads();
            if (on && me < 8) {                                                                   // the largest score so far
                float old = RM[q0 + me], m = old; for (int w = wp; w < wp + len / 32; w++) m = fmaxf(m, tmp[w * 8 + me]);
                FO[q0 + me] = expf(old - m); RM[q0 + me] = m;
            }
            __syncthreads();
            if (on) {
                float4 *m = (float4*)(RM + q0), *e = (float4*)(E + me * QN + q0), a = m[0], b = m[1]; float m8[8] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
                EACH(i, 8) s[i] = me < n ? expf(s[i] - m8[i]) : 0.f;
                e[0] = make_float4(s[0], s[1], s[2], s[3]); e[1] = make_float4(s[4], s[5], s[6], s[7]);
            }
            f = fold8(s, false); if (lane < 8) tmp[wp * 8 + lane] = f;
            __syncthreads();
            if (on && me < 8) { float z = RZ[q0 + me] * FO[q0 + me]; for (int w = wp; w < wp + len / 32; w++) z += tmp[w * 8 + me]; RZ[q0 + me] = z; }
            float v[32];
            EACH(i, 32) v[i] = 0.f;
            if (sub < subs) for (int j = sub * 4 + (lane & 3); j < n; j += 16 * subs) {
                u32 w[4], ws[4];                                                                  // four places ahead, because all threads would wait for each of them
                EACH(i, 4) { int x = j + i * 4 * subs; w[i] = FLIP; ws[i] = 0u; if (x < n) { w[i] = *(const u32*)(C.v + (at + x) * hd + d0); ws[i] = C.vs[(at + x) * gw + (d0 >> 5)]; } }
                EACH(i, 4) {
                    u32 y = w[i] ^ FLIP; int x = j + i * 4 * subs; if (x >= n) break;
                    float st = bf((u16)ws[i]), f[4] = { FB0(y), FB1(y), FB2(y), FB3(y) }; const float4* e = (const float4*)(E + x * QN + v0); float4 e0 = e[0], e1 = e[1];
                    EACH(k, 4) { float x = f[k] * (256.f * st) - 384.f * st, *u = v + k * 8; u[0] += x * e0.x; u[1] += x * e0.y; u[2] += x * e0.z; u[3] += x * e0.w; u[4] += x * e1.x; u[5] += x * e1.y; u[6] += x * e1.z; u[7] += x * e1.w; }
                }
            }
            for (int j = 1; j < 4; j <<= 1) EACH(i, 32) v[i] += __shfl_xor_sync(all32, v[i], j);
            __syncthreads();
            if (sub < subs && (lane & 3) == 0) EACH(i, 8) *(float4*)(S + (sub * QN + v0 + i) * hd + d0) = make_float4(v[i], v[8 + i], v[16 + i], v[24 + i]);
            __syncthreads();
            for (int i = tid * 4; i < QN * hd; i += NT * 4) {
                float4* x = (float4*)(RV + i); float f = FO[quo(i, hd)]; float4 y = make_float4(x->x * f, x->y * f, x->z * f, x->w * f);
                for (int u = 0; u < subs; u++) y = add(y, *(const float4*)(S + u * QN * hd + i));
                *x = y;
            }
        }
        __syncthreads();
        for (int i = tid * 4; i < T1 * HG * hd; i += NT * 4) { int q = quo(i, hd), t = quo(q, HG); *(float4*)(o.out + (((size_t)(t0 + t) * parts + p) * o.nh + (g - t) * HG + q) * hd + i - q * hd) = *(const float4*)(RV + i); }
        if (tid < T1 * HG) { int t = quo(tid, HG); o.mz[((size_t)(t0 + t) * parts + p) * o.nh + (g - t) * HG + tid] = make_float2(RM[tid], RZ[tid]); }
        __syncthreads();
    }
}
// numbers i .. i + 3 of token b's attention result, put together from all pieces
__device__ __forceinline__ float4 join4(const float* in, const float2* mz, int nh, int hd, int parts, int b, int i) {
    int h = quo(i, hd), d = i - h * hd; float m = -1e30f, z = 0.f; float4 t = make_float4(0.f, 0.f, 0.f, 0.f), v[8]; float2 c[8];
    for (int p0 = 0; p0 < parts; p0 += 8) {                                 // the largest score decides the weight of each piece
        #pragma unroll
        for (int k = 0; k < 8; k++) { c[k].x = -1e30f; if (p0 + k < parts) c[k] = mz[((size_t)b * parts + p0 + k) * nh + h]; }
        #pragma unroll
        for (int k = 0; k < 8; k++) m = fmaxf(m, c[k].x);
    }
    for (int p0 = 0; p0 < parts; p0 += 8) {
        #pragma unroll
        for (int k = 0; k < 8; k++) { c[k] = make_float2(-1e30f, 0.f); v[k] = make_float4(0.f, 0.f, 0.f, 0.f); if (p0 + k < parts) { size_t id = ((size_t)b * parts + p0 + k) * nh + h; c[k] = mz[id]; v[k] = *(const float4*)(in + id * hd + d); } }
        #pragma unroll
        for (int k = 0; k < 8; k++) { float w = expf(c[k].x - m); z += w * c[k].y; t.x += w * v[k].x; t.y += w * v[k].y; t.z += w * v[k].z; t.w += w * v[k].w; }
    }
    z = 1.f / z; return make_float4(t.x * z, t.y * z, t.z * z, t.w * z);
}
__device__ void join(const JOINOp& o, int nb, int parts) {
    spread(o.out, o.nh * o.hd, nb, [&](int b, int j) { return join4(o.in, o.mz, o.nh, o.hd, parts, b, j); });
}
__device__ __forceinline__ float bend(float g, int act) {
    if (act == 0) return g / (1.f + expf(-g));
    if (act == 1) return .5f * g * (1.f + tanhf(.7978845608f * (g + .044715f * g * g * g)));
    if (act == 2) return .5f * g * (1.f + erff(g * .7071067812f));
    return fmaxf(g, 0.f);
}
__device__ __forceinline__ float4 gate4(float4 g, float4 u, int act) { return make_float4(bend(g.x, act) * u.x, bend(g.y, act) * u.y, bend(g.z, act) * u.z, bend(g.w, act) * u.w); }
__device__ __forceinline__ float4 four(const Sum& s, int b, int i) {                              // number i of four tokens
    float c = s.bias ? s.bias[i] : 0.f; float4 r = make_float4(c, c, c, c);
    for (int p = 0; p < s.parts; p++) r = add(r, *(const float4*)(s.y + ((size_t)p * s.stride + i) * LOT + b));
    return r;
}
__device__ void glu(const GLUOp& o, int nb) {
    int me = blockIdx.x * NT + threadIdx.x, n = o.n + 31 & ~31, c = (nb + 7) / 8 * 2;
    if (nb == 1) for (int j = me * 4; j < o.n; j += gridDim.x * NT * 4) *(float4*)(o.out + j) = gate4(sum4(o.g, 1, 0, j), sum4(o.u, 1, 0, j), o.act);
    else for (int i = me; i < n * c; i += gridDim.x * NT) {
        int j = i / c, b = i % c * 4; float4 v = make_float4(0.f, 0.f, 0.f, 0.f); if (j < o.n) v = gate4(four(o.g, b, j), four(o.u, b, j), o.act);
        *(float4*)(o.out + (size_t)j * LOT + b) = v;
    }
}
// the input of a matrix. Small steps in front of a matrix are done right here, which saves a meeting
__device__ __forceinline__ float4 input4(const MULOp& o, int parts, int j) {
    return o.src == 0 ? *(const float4*)(o.x + j) : o.src == 1 ? gate4(sum4(o.g, 1, 0, j), sum4(o.u, 1, 0, j), o.act) : join4(o.g.y, (const float2*)o.u.y, o.nh, o.hd, parts, 0, j);
}
__device__ void prep(const PREPOp& o) { for (int j = blockIdx.x * NT + threadIdx.x; j < o.n; j += gridDim.x * NT) o.out[j] = make_float2(o.x[j] * o.col[j], __uint_as_float(o.colc[j] * CLS)); }

// ---------------------------------------------------------------- mixture of experts
// z[b][e] = W[e] . x(b): one warp per (token, expert)
__device__ void route(const ROUTEOp& o, int nb) {
    int lane = threadIdx.x & 31;
    for (int t = blockIdx.x * (NT / 32) + (threadIdx.x >> 5); t < nb * o.E; t += gridDim.x * (NT / 32)) {
        int b = t / o.E, e = t - b * o.E; const float* w = o.W + (size_t)e * o.D; float s = 0.f;
        for (int j = lane * 4; j < o.D; j += 128) {
            float4 a = *(const float4*)(w + j), x = nb > 1 ? make_float4(o.x[(size_t)j * LOT + b], o.x[(size_t)(j + 1) * LOT + b], o.x[(size_t)(j + 2) * LOT + b], o.x[(size_t)(j + 3) * LOT + b]) : *(const float4*)(o.x + j);
            s += a.x * x.x + a.y * x.y + a.z * x.z + a.w * x.w;
        }
        for (int i = 16; i; i >>= 1) s += __shfl_xor_sync(all32, s, i);
        if (lane == 0) o.z[t] = s;
    }
}
// The best k experts of one token, by every block for itself (they all get the same): softmax over all E, the k largest, scaled to add up to 1 if p.norm.
// Ties go to the lower number. id[i], wt[i] for i < k; sh: 32 floats of shared memory
__device__ __forceinline__ void choose(const Pick& p, float* sh, int* id, float* wt) {
    if (threadIdx.x < 32) {
        int lane = threadIdx.x; float v[8], m = -1e30f, z = 0.f, all = 0.f;
        #pragma unroll
        for (int i = 0; i < 8; i++) { int e = lane + 32 * i; v[i] = e < p.E ? p.z[e] : -1e30f; m = fmaxf(m, v[i]); }
        for (int i = 16; i; i >>= 1) m = fmaxf(m, __shfl_xor_sync(all32, m, i));
        #pragma unroll
        for (int i = 0; i < 8; i++) if (lane + 32 * i < p.E) z += expf(v[i] - m);
        for (int i = 16; i; i >>= 1) z += __shfl_xor_sync(all32, z, i);
        for (int r = 0; r < p.k; r++) {
            float b = -2e30f; int bi = 1 << 30;
            #pragma unroll
            for (int i = 0; i < 8; i++) if (v[i] > b) { b = v[i]; bi = lane + 32 * i; }
            for (int i = 16; i; i >>= 1) { float c = __shfl_xor_sync(all32, b, i); int ci = __shfl_xor_sync(all32, bi, i); if (c > b || (c == b && ci < bi)) { b = c; bi = ci; } }
            #pragma unroll
            for (int i = 0; i < 8; i++) if (lane + 32 * i == bi) v[i] = -2e30f;
            float w = expf(b - m) / z; all += w;
            if (lane == 0) { sh[r] = __int_as_float(bi); sh[16 + r] = w; }
        }
        if (lane == 0 && p.norm) for (int r = 0; r < p.k; r++) sh[16 + r] /= all;
    }
    __syncthreads();
    for (int r = 0; r < p.k; r++) { id[r] = __float_as_int(sh[r]); wt[r] = sh[16 + r]; }
    __syncthreads();
}
__device__ __forceinline__ Sum moved(Sum s, int i, int step) { s.y = (const float*)((const char*)s.y + (size_t)i * step); return s; }
// small mode: the inputs of the chosen experts' compressed matrices
__device__ void xprep(const XPREPOp& o, float* S) {
    int id[16]; float wt[16]; choose(o.k, S, id, wt);
    if (blockIdx.x == 0 && threadIdx.x < o.k.k) o.k.out[threadIdx.x] = id[threadIdx.x];
    for (int i = 0; i < o.k.k; i++) {
        XSmall t = o.tab[id[i]]; float2* out = (float2*)((char*)o.out + (size_t)i * o.ostep); Sum g = moved(o.g, i, o.gstep), u = moved(o.u, i, o.gstep);
        for (int j = (blockIdx.x * NT + threadIdx.x) * 4; j < o.n; j += gridDim.x * NT * 4) {
            float4 v = o.src == 0 ? *(const float4*)(o.x + j) : gate4(sum4(g, 1, 0, j), sum4(u, 1, 0, j), o.act), c = *(const float4*)(t.col + j); u32 cc = *(const u32*)(t.colc + j);
            out[j] = make_float2(v.x * c.x, __uint_as_float((cc & 255u) * CLS)); out[j + 1] = make_float2(v.y * c.y, __uint_as_float(((cc >> 8) & 255u) * CLS));
            out[j + 2] = make_float2(v.z * c.z, __uint_as_float(((cc >> 16) & 255u) * CLS)); out[j + 3] = make_float2(v.w * c.w, __uint_as_float((cc >> 24) * CLS));
        }
    }
}
// out = sum of weight * result over the chosen experts
__device__ void mix(const MIXOp& o, float* S) {
    int id[16]; float wt[16]; choose(o.k, S, id, wt);
    for (int j = (blockIdx.x * NT + threadIdx.x) * 4; j < o.D; j += gridDim.x * NT * 4) {
        float4 r = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int i = 0; i < o.k.k; i++) { float4 v = sum4(moved(o.y, i, o.ystep), 1, 0, j); float w = wt[i]; r = make_float4(r.x + w * v.x, r.y + w * v.y, r.z + w * v.z, r.w + w * v.w); }
        *(float4*)(o.out + j) = r;
    }
}
// MUL, or XMUL: the same for every chosen expert. One place for both, so that the compiler keeps one copy of slab_mul
__device__ __forceinline__ void multiply(const char* op, int parts, float* S) {
    const XMULOp& x = *(const XMULOp*)op; bool ex = x.code == XMUL; int n = 1, id[16]; float wt[16];
    if (ex) { n = x.k.k; choose(x.k, S, id, wt); if (x.k.out && blockIdx.x == 0 && threadIdx.x < n) x.k.out[threadIdx.x] = id[threadIdx.x]; }
    for (int i = 0; i < n; i++) {
        MULOp c;
        if (ex) { Expert t = x.tab[id[i]]; c.M = t.M; c.x = x.x; c.col = t.col; c.y = (float*)((char*)x.y + (size_t)i * x.ystep); c.src = x.src; c.act = x.act; c.g = moved(x.g, i, x.gstep); c.u = moved(x.u, i, x.gstep); c.nh = c.nk = c.hd = 0; }
        else c = *(const MULOp*)op;
        slab_mul(c, parts, S);
        if (ex) __syncthreads();
    }
}

// ---------------------------------------------------------------- the program
// nb tokens from place pos on. team, parts: for the attention, see there. row: word table row of a single token; several tokens: rows[]. at: which token the scores are for
template <bool many> __device__ __forceinline__ void work(const char* ops, int first, int last, int nb, int pos, int team, int parts, int row, const int* rows, int at, volatile u32* bar, u32 epoch, volatile u32* err) {
    if (!many) nb = 1;
    extern __shared__ float S[]; volatile u32* ok = (volatile u32*)(S + 12284);
    for (int k = first; k < last; k++) {
        const char* o = ops + (size_t)k * OPSIZE;
        #define DO(name, when, ...) case name: if (when) { const name##Op& q = *(const name##Op*)o; __VA_ARGS__; } break;
        switch (*(const int*)o) {
            case MUL: case XMUL: if (!many) multiply(o, parts, S); break;
            DO(ROW, true, Slab M = q.M; for (int b = blockIdx.x; b < nb; b += gridDim.x) slab_row(M, nb > 1 ? rows[b] : row, q.out + (size_t)b * M.n, (int*)S))
            DO(EMBED, true, EMBEDOp c = q; embed(c, nb, S))
            DO(BASIS, !many, BASISOp c = q; basis(c, at, S))
            DO(NORM, true, NORMOp c = q; norm(c, nb, S))
            DO(LAY, many, LAYOp c = q; lay(c, nb))
            DO(QKV, true, QKVOp c = q; qkv(c, nb, pos, S))
            DO(ATT, true, ATTOp c = q; attention(c, nb, pos, team, parts, S))
            DO(JOIN, true, JOINOp c = q; join(c, nb, parts))
            DO(GLU, true, GLUOp c = q; glu(c, nb))
            DO(PREP, !many, PREPOp c = q; prep(c))
            DO(OUT, !many, OUTOp c = q; scores(c))
            DO(ROUTE, true, ROUTEOp c = q; route(c, nb))
            DO(XPREP, !many, XPREPOp c = q; xprep(c, S))
            DO(MIX, !many, MIXOp c = q; mix(c, S))
        }
        if (!meet(bar, epoch + k - first, ok, err)) return;
        #ifdef TIMES
        if (blockIdx.x == 0 && threadIdx.x == 0) ((long long*)(bar + 128))[k - first] = clock64();
        #endif
    }
}
// two versions, so that the steps for many tokens cannot slow down those for a single one: the compiler has to share out the registers within each of them
extern "C" __global__ __launch_bounds__(NT, 1) void vm1(const char* ops, int first, int last, int nb, int pos, int team, int parts, int row, const int* rows, int at, volatile u32* bar, u32 epoch, volatile u32* err) { work<false>(ops, first, last, nb, pos, team, parts, row, rows, at, bar, epoch, err); }
extern "C" __global__ __launch_bounds__(NT, 1) void vmn(const char* ops, int first, int last, int nb, int pos, int team, int parts, int row, const int* rows, int at, volatile u32* bar, u32 epoch, volatile u32* err) { work<true>(ops, first, last, nb, pos, team, parts, row, rows, at, bar, epoch, err); }

// ---------------------------------------------------------------- loading: compressed -> slab
__device__ __forceinline__ int split(float v2, int& P) { int r = __float2int_rn(v2 * .5f), k = (r + (r & 1)) >> 1; P = k & 1; return (k + P) >> 1; }       // twice the level -> h and P
__device__ __forceinline__ int excess(int h, int P, int w) { if (w == 1) return h - P; int l = low(w); return h < -l ? h + l : h > l + 1 ? h - l - 1 : 0; }
#define COLS(j) u32 cc = *(const u32*)(colc + (j)), c[4] = { rc + (cc & 255u) * CLS, rc + ((cc >> 8) & 255u) * CLS, rc + ((cc >> 16) & 255u) * CLS, rc + (cc >> 24) * CLS }; float v[4]; d.four(T, c, v, lt, lane);
// cnt[row][slice][w - 1]: exceptions a row would have with width w (only if asked for). step[segment][row], and the largest weight of each row segment
extern "C" __global__ __launch_bounds__(1024, 1) void survey(MatD M, const u8* colc, const float* col, u16* cnt, float* step, float* peak) {
    TILE int C = (M.n + 255) >> 8; float most = 0.f;
    for (int j = j0; j < j1;) {
        int e = min(j1, j + 256), x[NW];
        #pragma unroll
        for (int w = 0; w < NW; w++) x[w] = 0;
        for (; j < e; j += 4) {
            COLS(j) for (int k = 0; k < 4; k++) most = fmaxf(most, fabsf(v[k]) * col[j + k]);
            if (cnt) for (int k = 0; k < 4; k++) {
                int P, h = split(v[k], P);
                #pragma unroll
                for (int w = 0; w < NW; w++) { int t = abs(excess(h, P, w + 1)); x[w] += t > 127 ? (t + 126) / 127 : t > 0; }
            }
        }
        if (cnt) {
            u16* o = cnt + ((size_t)r * C + ((j - 1) >> 8)) * NW;
            #pragma unroll
            for (int w = 0; w < NW; w++) o[w] = (u16)min(x[w], 65535);
        }
    }
    float a = h2f(d.x & 65535u) * M.scale; step[(size_t)s * M.m + r] = a; peak[(size_t)s * M.m + r] = fabsf(a) * .5f * most;
}
// slot[row]: place in the sorted order. start[row][slice]: where the row's exceptions begin
extern "C" __global__ __launch_bounds__(1024, 1) void unpack(MatD M, const u8* colc, const u32* slot, const u16* start, const u32* toff, u32* data) {
    TILE int C = (M.n + 255) >> 8, g = slot[r] >> 5, l = slot[r] & 31; u32 S = 0;                // S: the last bits of plane 0, newest on top
    for (int j = j0; j < j1;) {
        u32 o = toff[g * C + (j >> 8)]; int w = o >> 27, e = min(j1, j + 256), n = start[r * C + (j >> 8)]; u32* t = data + (size_t)(o & 0x7ffffffu) * 16; u16* hd = (u16*)(t + w * 256); u32 first = S >> 29; t += l * 4;
        for (int cw = 0; j < e; cw++) {
            u32 b[NW];
            #pragma unroll
            for (int k = 0; k < NW; k++) b[k] = 0;
            for (int i = 0; i < 32 && j < e; i += 4, j += 4) {
                COLS(j)
                for (int k = 0; k < 4; k++) {
                    int P, h = split(v[k], P), x = excess(h, P, w), u = (w == 1 ? 0 : h - x + low(w)); u32 s = ((u32)P ^ (S >> 31) ^ (S >> 29)) & 1u; S = (S >> 1) | s << 31; b[0] |= s << (i + k);
                    #pragma unroll
                    for (int q = 1; q < NW; q++) b[q] |= ((u32)(u >> (q - 1)) & 1u) << (i + k);
                    while (x) { int y = max(-127, min(127, x)); hd[32 + n++] = (u16)((y & 255) << 8 | ((j + k) & 255)); x -= y; }
                }
            }
            #pragma unroll
            for (int k = 0; k < NW; k++) if (k < w) { int i = cw * w + k; t[(i >> 2) * 128 + (i & 3)] = b[k]; }
        }
        hd[l] = (u16)(n | first << 13);
    }
}

// ---------------------------------------------------------------- prompts: open a stretch of a matrix as 16-bit floats, then multiply many vectors at once
__device__ __forceinline__ u16 f2h(float v) { u16 h; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(v)); return h; }
__device__ __forceinline__ float hf(u32 h) { float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"((u16)h)); return f; }
// Opened weights lie as [8 rows][8 columns][row][column], so that the 8 rows that "gemm" works on are one stream
#define WAT(q, c) ((size_t)((q) & ~7) * wide + ((c) & ~7) * 8 + ((q) & 7) * 8 + ((c) & 7))
__device__ __forceinline__ void store32(const u32* w, u16* W, int q, int c, int wide) {         // 32 numbers of a row, 16 bytes at a time
    #pragma unroll
    for (int k = 0; k < 4; k++) *(uint4*)(W + WAT(q, c + 8 * k)) = make_uint4(w[4 * k], w[4 * k + 1], w[4 * k + 2], w[4 * k + 3]);
}
// compressed matrix, rows r0 .. r0 + nr -> W = weight * big
extern "C" __global__ __launch_bounds__(1024, 1) void open_small(MatD M, const u8* colc, const float* col, const float* step, u16* W, int r0, int nr, int wide, float big) {
    extern __shared__ uint2 TT[]; for (int i = threadIdx.x; i < M.nc * 65; i += blockDim.x) TT[i] = M.tab[i]; __syncthreads();
    int tr = nr >> 5, u = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), ns = (M.n + M.seg - 1) / M.seg; if (u >= tr * ns) return;
    int lane = threadIdx.x & 31, s = u / tr, q = (u - s * tr) * 32 + lane, r = r0 + q, t = s * (M.m >> 5) + (r >> 5), j = s * M.seg, j1 = min(M.n, j + M.seg); u32 lt = lanelt(), rc = M.rowc[r] * CLS; const char* T = (const char*)TT; Fast d(M.states[t * 32 + lane], M.words + M.toff[t]);
    float a = step[(size_t)s * M.m + r] * .5f * big;
    while (j < j1) {
        u32 w[16];
        #pragma unroll
        for (int i = 0; i < 16; i += 2) {
            w[i] = w[i + 1] = 0u;
            if (j < j1) { COLS(j) float4 f = *(const float4*)(col + j); w[i] = f2h(v[0] * a * f.x) | (u32)f2h(v[1] * a * f.y) << 16; w[i + 1] = f2h(v[2] * a * f.z) | (u32)f2h(v[3] * a * f.w) << 16; }
            j += 4;
        }
        store32(w, W, q, j - 32, wide);
    }
}
#define SWAP(i, k, s, m) { u32 t_ = ((b[i] >> s) ^ b[k]) & m; b[k] ^= t_; b[i] ^= t_ << s; }
// the same from an unpacked matrix; rows in sorted order, all columns
extern "C" __global__ void open_fast(Slab M, const float* col, u16* W, int r0, int nr, int wide, float big) {
    int u = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31; if (u >= (nr >> 5) * M.C) return;
    int s = u % M.C, q = u / M.C * 32 + lane, r = r0 + q, g = r >> 5; u32 o = M.toff[g * M.C + s]; int w = o >> 27; const u32* d = M.data + (size_t)(o & 0x7ffffffu) * 16; const u16* hd = (const u16*)(d + w * 256); u32 h = hd[lane], ps = h >> 13 << 29; d += lane * 4;
    int e1 = h & 8191, e0 = __shfl_sync(all32, e1, (lane + 31) & 31), n = min(256, wide - s * 256), real = min(256, M.n - s * 256); if (lane == 0) e0 = 0;
    float a = M.step[(size_t)(s * 256 / M.seg) * M.m + r] * big, k1 = 256.f * a, k0 = -(256.f + (w == 1 ? 1 : 3 + 4 * low(w))) * a; const float* f = col + s * 256;
    for (int cw = 0; cw * 32 < n; cw++) {
        u32 b[8], S = AT(cw * w); QP(S) float y[32];
        if (w < 8) {                                                         // the planes of r + 3 + 4 low as a bit matrix, turned into bytes: b[c] then holds columns c, c + 8, c + 16, c + 24
            b[0] = ~Q; b[1] = w == 1 ? P : ~P;
            #pragma unroll
            for (int k = 1; k < 7; k++) b[k + 1] = k < w ? AT(cw * w + k) : 0u;
            SWAP(0, 4, 4, 0x0f0f0f0fu) SWAP(1, 5, 4, 0x0f0f0f0fu) SWAP(2, 6, 4, 0x0f0f0f0fu) SWAP(3, 7, 4, 0x0f0f0f0fu) SWAP(0, 2, 2, 0x33333333u) SWAP(1, 3, 2, 0x33333333u) SWAP(4, 6, 2, 0x33333333u) SWAP(5, 7, 2, 0x33333333u)
            SWAP(0, 1, 1, 0x55555555u) SWAP(2, 3, 1, 0x55555555u) SWAP(4, 5, 1, 0x55555555u) SWAP(6, 7, 1, 0x55555555u)
            #pragma unroll
            for (int c = 0; c < 8; c++) { y[c] = FB0(b[c]) * k1 + k0; y[c + 8] = FB1(b[c]) * k1 + k0; y[c + 16] = FB2(b[c]) * k1 + k0; y[c + 24] = FB3(b[c]) * k1 + k0; }
        } else {
            int v[32];
            #pragma unroll
            for (int c = 0; c < 32; c++) v[c] = -4 * low(w) - 2 * (int)((P >> c) & 1u) - (int)((Q >> c) & 1u);
            for (int k = 1; k < w; k++) {
                u32 z = AT(cw * w + k);
                #pragma unroll
                for (int c = 0; c < 32; c++) v[c] += (int)((z >> c) & 1u) << (k + 1);
            }
            #pragma unroll
            for (int c = 0; c < 32; c++) y[c] = (float)v[c] * a;
        }
        u32 v[16];
        #pragma unroll
        for (int c = 0; c < 32; c += 4) {
            float4 fc = make_float4(0.f, 0.f, 0.f, 0.f); if (cw * 32 + c < real) fc = *(const float4*)(f + cw * 32 + c);
            v[c / 2] = f2h(y[c] * fc.x) | (u32)f2h(y[c + 1] * fc.y) << 16; v[c / 2 + 1] = f2h(y[c + 2] * fc.z) | (u32)f2h(y[c + 3] * fc.w) << 16;
        }
        store32(v, W, q, s * 256 + cw * 32, wide);
    }
    for (; e0 < e1; e0++) { u32 x = hd[32 + e0]; int c = x & 255; u16* t = W + WAT(q, s * 256 + c); *t = f2h(hf(*t) + (float)((int)(x << 16) >> 24) * 4.f * a * f[c]); }
}
// Y[part][rowid[r0 + q]][b] = small * sum over some of the columns j of W[q][j] x[j][b]. Every thread keeps the sums of 8 rows and 8 vectors in its registers; a block works on 128 rows.
// The lanes of a warp share their rows, and the warps their vectors. With fewer than 256 vectors, the lanes share out the columns as well
extern "C" __global__ __launch_bounds__(512, 1) void gemm(const u16* W, const u32* rowid, const float* x, float* Y, int r0, int nr, int wide, int m, int nb, int parts, float small) {
    int lane = threadIdx.x & 31, vg = 1; while (vg * 8 < nb) vg *= 2;
    int rb = (nr + 127) / 128, pt = blockIdx.x / rb, r = (blockIdx.x % rb * 16 + (threadIdx.x >> 5)) * 8, b = lane % vg * 8, cp = 32 / vg * parts, len = (wide / 8 + cp - 1) / cp * 8, j = min(wide, (pt * (32 / vg) + lane / vg) * len), n = min(len, wide - j); float a[64];
    const uint2* p = (const uint2*)(W + (size_t)r * wide + j * 8); const float4* z = (const float4*)(x + (size_t)j * LOT + b); if (b >= nb || r >= nr) n = 0;
    #pragma unroll
    for (int i = 0; i < 64; i++) a[i] = 0.f;
    for (int k = 0; k < n; k += 4, z += LOT) {
        uint2 q[8]; const uint2* t0 = p + ((k >> 2) & 1);
        #pragma unroll
        for (int i = 0; i < 8; i++) q[i] = t0[i * 2];
        if (k & 4) p += 16;
        #pragma unroll
        for (int c = 0; c < 4; c++) {
            float4 s = z[c * (LOT / 4)], t = z[c * (LOT / 4) + 1];
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                u32 k = c < 2 ? q[i].x : q[i].y; float f = hf(c & 1 ? k >> 16 : k & 65535u), *e = a + i * 8;
                e[0] += f * s.x; e[1] += f * s.y; e[2] += f * s.z; e[3] += f * s.w; e[4] += f * t.x; e[5] += f * t.y; e[6] += f * t.z; e[7] += f * t.w;
            }
        }
    }
    for (int d = 16; d >= vg; d >>= 1) {
        #pragma unroll
        for (int i = 0; i < 64; i++) a[i] += __shfl_xor_sync(all32, a[i], d);
    }
    if (lane >= vg || b >= nb || r >= nr) return;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        int row = rowid ? rowid[r0 + r + i] : r0 + r + i; float4* o = (float4*)(Y + ((size_t)pt * m + row) * LOT + b); const float* e = a + i * 8;
        o[0] = make_float4(e[0] * small, e[1] * small, e[2] * small, e[3] * small); o[1] = make_float4(e[4] * small, e[5] * small, e[6] * small, e[7] * small);
    }
}

// ---------------------------------------------------------------- mixture of experts, outside the instruction lists
// small mode, one token: mv1 for the chosen experts, blockIdx.y = which. pick: their numbers, written by XPREP
extern "C" __global__ __launch_bounds__(1024, 1) void xmv1(const XSmall* tab, const int* pick, const float2* __restrict__ X0, int xstep, float* __restrict__ Y0, int ystep) {
    MatD M = tab[pick[blockIdx.y]].d; const float2* X = (const float2*)((const char*)X0 + (size_t)blockIdx.y * xstep); float* Y = (float*)((char*)Y0 + (size_t)blockIdx.y * ystep);
    TILE float acc = 0.f; const float4* X4 = (const float4*)(X + j0); float4 a = X4[0], b = X4[1];
    for (int j = j0; j < j1; j += 4) {
        X4 += 2; float4 a1 = X4[0], b1 = X4[1]; u32 c[4] = { rc + __float_as_uint(a.y), rc + __float_as_uint(a.w), rc + __float_as_uint(b.y), rc + __float_as_uint(b.w) }; float v[4]; d.four(T, c, v, lt, lane);
        acc += a.x * v[0]; acc += a.z * v[1]; acc += b.x * v[2]; acc += b.z * v[3]; a = a1; b = b1;
    }
    Y[s * M.m + r] = acc * h2f(d.x & 65535u) * (M.scale * .5f);
}
// many tokens: the words of one expert, side by side. out[j][b] = a[j][tok[b]]
extern "C" __global__ void xgather(const float* a, const int* tok, int n, int D, float* out) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < D * n; i += gridDim.x * blockDim.x) { int j = i / n, b = i - j * n; out[(size_t)j * LOT + b] = a[(size_t)j * LOT + tok[b]]; }
}
// act(gate) * up from the partial sums y[part][row][LOT] of gemm. Gate rows from g0, up rows from u0
extern "C" __global__ void xglu(const float* y, int parts, int m, int g0, int u0, int I, int n, int act, float* out) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < I * n; i += gridDim.x * blockDim.x) {
        int j = i / n, b = i - j * n; float g = 0.f, u = 0.f;
        for (int p = 0; p < parts; p++) { g += y[((size_t)p * m + g0 + j) * LOT + b]; u += y[((size_t)p * m + u0 + j) * LOT + b]; }
        out[(size_t)j * LOT + b] = bend(g, act) * u;
    }
}
// out[j][tok[b]] += wt[b] * result of the expert. The experts take turns, so nothing is added at the same time
extern "C" __global__ void xscatter(const float* y, int parts, int D, int n, const int* tok, const float* wt, float* out) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < D * n; i += gridDim.x * blockDim.x) {
        int j = i / n, b = i - j * n; float v = 0.f;
        for (int p = 0; p < parts; p++) v += y[((size_t)p * D + j) * LOT + b];
        out[(size_t)j * LOT + tok[b]] += wt[b] * v;
    }
}
