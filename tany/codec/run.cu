// Kernels PyTorch calls on compressed matrices. stream.cuh (bitstream) and fast.cuh (products) are put in front of this file.
__device__ __forceinline__ u16 to_bf(float v) { return (u16)((__float_as_uint(v) + 0x8000u) >> 16); }
__device__ __forceinline__ float of_bf(u16 v) { return __uint_as_float((u32)v << 16); }

// up to 16 input vectors x[b][n] -> X[n][16] for mv16
extern "C" __global__ void xprep16(const float* x, const u8* colb, u16* X, int n, int nb) {
    int j = blockIdx.x * blockDim.x + threadIdx.x; if (j >= n) return;
    float c = exp2f(colb[j] * 0.0625f - 8.f);
    for (int b = 0; b < 16; b++) X[(size_t)j * 16 + b] = b < nb ? to_bf(x[(size_t)b * n + j] * c) : (u16)0;
}
// whole matrix in bfloat16
extern "C" __global__ __launch_bounds__(1024, 1) void dense16(MatD M, const u8* colb, const u8* colc, u16* out) {
    TILE u16* o = out + (size_t)r * M.n;
    for (int j = j0; j < j1; j += 4) {
        u32 cc = *(const u32*)(colc + j), c[4] = { rc + (cc & 255u) * CLS, rc + ((cc >> 8) & 255u) * CLS, rc + ((cc >> 16) & 255u) * CLS, rc + (cc >> 24) * CLS };
        float v[4]; d.four(T, c, v, lt, lane); for (int k = 0; k < 4; k++) o[j + k] = to_bf(v[k]);
    }
    float a = h2f(d.x & 65535u) * (M.scale * .5f);
    for (int j = j0; j < j1; j++) o[j] = to_bf(of_bf(o[j]) * a * exp2f(colb[j] * 0.0625f - 8.f));
}
// the parts of a matrix in 32-bit. raw: 0 = weights, 1 = integers, 2 = step of each row segment
extern "C" __global__ __launch_bounds__(1024, 1) void dense32(MatD M, const u8* colb, const u8* colc, float* out, int raw) {
    TILE float* o = out + (size_t)r * M.n;
    for (int j = j0; j < j1; j += 4) {
        u32 cc = *(const u32*)(colc + j), c[4] = { rc + (cc & 255u) * CLS, rc + ((cc >> 8) & 255u) * CLS, rc + ((cc >> 16) & 255u) * CLS, rc + (cc >> 24) * CLS };
        float v[4]; d.four(T, c, v, lt, lane); for (int k = 0; k < 4; k++) o[j + k] = v[k] * .5f;
    }
    float a = h2f(d.x & 65535u) * M.scale;
    if (raw == 0) for (int j = j0; j < j1; j++) o[j] *= a * exp2f(colb[j] * 0.0625f - 8.f);
    if (raw == 2) for (int j = j0; j < j1; j++) o[j] = a;
}
