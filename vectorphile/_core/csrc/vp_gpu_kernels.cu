/* GPU kernels of vectorphile, compiled to PTX (scripts/build_vp_gpu_win.bat). The driver turns the PTX into code for the GPU at hand,
 * so one file serves every NVIDIA GPU from Turing on. Host side: vp_gpu.c. All values are float32. */
typedef long long L;
#define ND 6
/* Element positions: shape and strides (in elements) of up to ND merged dimensions, outermost first */
struct Pos { int nd, pad; L shape[ND], a[ND], b[ND], c[ND]; };

/* ------------------------------------------------------------------ matrix product */
/* C[m,n] = A[m,k] B[k,n] for every batch. A block of threads computes one tile of C, every thread a part of it that stays in registers.
 * Pieces of A and B, DEEP values of k at a time, pass through shared memory; the next piece is fetched while the current one is used.
 * Elements are found through strides, so transposed operands need no copy. Two sizes: large tiles read each value of A and B from the
 * GPU's memory less often (that is what limits large products), small ones waste less on small matrices. The sizes were chosen by timing. */
#define DEEP 8
struct Mat { L ab, ar, ac, bb, br, bc; int m, k, n, batch; };

/* A thread holds RI x RJ values; a block has TI x TJ threads */
template <int RI, int RJ, int TI, int TJ> __device__ __forceinline__ void product(const float *__restrict__ A, const float *__restrict__ B, float *__restrict__ C,
        const Mat &p, float4 (*sa)[DEEP][TI * RI / 4], float4 (*sb)[DEEP][TJ * RJ / 4]) {
    enum { T = TI * TJ, M = TI * RI, N = TJ * RJ, NA = M * DEEP / T, NB = N * DEEP / T };
    const int t = threadIdx.x, r0 = blockIdx.y * M, c0 = blockIdx.x * N, ti = t / TJ, tj = t % TJ;
    const bool ka = p.ac == 1, kb = p.br == 1;                      /* threads share the loads in the order of the memory */
    float acc[RI][RJ], ra[NA], rb[NB];
    A += blockIdx.z * p.ab + r0 * p.ar; B += blockIdx.z * p.bb + c0 * p.bc;
    #pragma unroll
    for (int i = 0; i < RI; i++)
        #pragma unroll
        for (int j = 0; j < RJ; j++) acc[i][j] = 0.f;
    for (int k0 = -DEEP, w = 0; k0 < p.k; k0 += DEEP, w ^= 1) {     /* the first round only fetches */
        const int next = k0 + DEEP; const bool more = next < p.k;
        if (more) {
            #pragma unroll
            for (int s = 0; s < NA; s++) { const int e = s * T + t, k = next + (ka ? e % DEEP : e / M), r = ka ? e / DEEP : e % M; ra[s] = r0 + r < p.m && k < p.k ? A[r * p.ar + k * p.ac] : 0.f; }
            #pragma unroll
            for (int s = 0; s < NB; s++) { const int e = s * T + t, k = next + (kb ? e % DEEP : e / N), r = kb ? e / DEEP : e % N; rb[s] = c0 + r < p.n && k < p.k ? B[r * p.bc + k * p.br] : 0.f; }
        }
        if (k0 >= 0)
            #pragma unroll
            for (int k = 0; k < DEEP; k++) {
                float4 a[RI / 4], b[RJ / 4];
                #pragma unroll
                for (int i = 0; i < RI / 4; i++) a[i] = sa[w][k][RI / 4 * ti + i];
                #pragma unroll
                for (int j = 0; j < RJ / 4; j++) b[j] = sb[w][k][RJ / 4 * tj + j];
                #pragma unroll
                for (int i = 0; i < RI; i++)
                    #pragma unroll
                    for (int j = 0; j < RJ; j++) acc[i][j] = fmaf(((float *)a)[i], ((float *)b)[j], acc[i][j]);
            }
        if (more) {
            #pragma unroll
            for (int s = 0; s < NA; s++) { const int e = s * T + t; ((float *)sa[w ^ 1])[ka ? e % DEEP * M + e / DEEP : e] = ra[s]; }
            #pragma unroll
            for (int s = 0; s < NB; s++) { const int e = s * T + t; ((float *)sb[w ^ 1])[kb ? e % DEEP * N + e / DEEP : e] = rb[s]; }
        }
        __syncthreads();
    }
    C += (L)blockIdx.z * p.m * p.n;
    #pragma unroll
    for (int i = 0; i < RI; i++) {
        const int r = r0 + RI * ti + i;
        if (r < p.m)
            #pragma unroll
            for (int j = 0; j < RJ; j++) { const int c = c0 + RJ * tj + j; if (c < p.n) C[(L)r * p.n + c] = acc[i][j]; }
    }
}
extern "C" __global__ void vp_gemm128(const float *A, const float *B, float *C, Mat p) { __shared__ float4 a[2][DEEP][32], b[2][DEEP][32]; product<16, 8, 8, 16>(A, B, C, p, a, b); }
extern "C" __global__ void vp_gemm64(const float *A, const float *B, float *C, Mat p) { __shared__ float4 a[2][DEEP][16], b[2][DEEP][16]; product<8, 8, 8, 8>(A, B, C, p, a, b); }

/* ------------------------------------------------------------------ element by element */
__device__ __forceinline__ void find(const Pos &p, L i, L &a, L &b, L &c) {
    if (p.nd == 1) { a = i * p.a[0]; b = i * p.b[0]; c = i * p.c[0]; return; }
    a = b = c = 0;
    for (int d = p.nd - 1; d > 0; d--) { const L q = i / p.shape[d], r = i - q * p.shape[d]; a += r * p.a[d]; b += r * p.b[d]; c += r * p.c[d]; i = q; }
    a += i * p.a[0]; b += i * p.b[0]; c += i * p.c[0];
}
#define EACH const L i = (L)blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return; L a, b, c; find(p, i, a, b, c)

/* A null operand is the number given with it */
#define BINARY(name, expr) \
extern "C" __global__ void vp_b_##name(const float *A, const float *B, float *C, float u, float v, L n, Pos p) { \
    EACH; const float x = A ? A[a] : u, y = B ? B[b] : v; C[i] = expr; }
__device__ __forceinline__ float py_mod(float x, float y) { float r = fmodf(x, y); return r != 0.f && (r < 0.f) != (y < 0.f) ? r + y : r == 0.f ? copysignf(0.f, y) : r; }
BINARY(add, x + y)
BINARY(sub, x - y)
BINARY(mul, x * y)
BINARY(div, x / y)
BINARY(pow, y == 2.f ? x * x : powf(x, y))
BINARY(mod, py_mod(x, y))
BINARY(max, x != x || x > y ? x : y)          /* a NaN in either operand is passed on */
BINARY(min, x != x || x < y ? x : y)
BINARY(atan2, atan2f(x, y))
BINARY(eq, x == y ? 1.f : 0.f)
BINARY(ne, x != y ? 1.f : 0.f)
BINARY(lt, x < y ? 1.f : 0.f)
BINARY(le, x <= y ? 1.f : 0.f)
BINARY(gt, x > y ? 1.f : 0.f)
BINARY(ge, x >= y ? 1.f : 0.f)

extern "C" __global__ void vp_where(const float *M, const float *A, const float *B, float *C, float u, float v, L n, Pos p) {
    EACH; C[i] = M[c] != 0.f ? (A ? A[a] : u) : (B ? B[b] : v); }

#define UNARY(name, expr) \
extern "C" __global__ void vp_u_##name(const float *A, float *C, float u, float v, L n, Pos p) { EACH; const float x = A[a]; C[i] = expr; }
UNARY(copy, x)
UNARY(neg, -x)
UNARY(abs, fabsf(x))
UNARY(exp, expf(x))
UNARY(expm1, expm1f(x))
UNARY(log, logf(x))
UNARY(log1p, log1pf(x))
UNARY(sqrt, sqrtf(x))
UNARY(rsqrt, rsqrtf(x))
UNARY(sin, sinf(x))
UNARY(cos, cosf(x))
UNARY(tanh, tanhf(x))
UNARY(erf, erff(x))
UNARY(sigmoid, x >= 0.f ? 1.f / (1.f + expf(-x)) : expf(x) / (1.f + expf(x)))
UNARY(relu, x != x || x > 0.f ? x : 0.f)
UNARY(gelu, 0.5f * x * erfcf(-x * 0.70710678118654752f))
UNARY(gelu_tanh, 0.5f * x * (1.f + tanhf(0.79788456080286536f * (x + 0.044715f * x * x * x))))
UNARY(silu, x >= 0.f ? x / (1.f + expf(-x)) : x * expf(x) / (1.f + expf(x)))
UNARY(softplus, x > 0.f ? x + log1pf(expf(-x)) : log1pf(expf(x)))
UNARY(floor, floorf(x))
UNARY(ceil, ceilf(x))
UNARY(round, rintf(x))
UNARY(sign, x > 0.f ? 1.f : x < 0.f ? -1.f : x)      /* NaN stays NaN */
UNARY(clip, x < u ? u : x > v ? v : x)

/* ------------------------------------------------------------------ reductions */
/* The input is seen as outer x len values. A block of 256 threads reduces up to CHUNK values of one row to one; the host repeats that until
 * one value per row is left. Short rows are done by one thread each. */
#define CHUNK 8192
struct Sum { __device__ static float zero() { return 0.f; } __device__ static float join(float x, float y) { return x + y; } };
struct Max { __device__ static float zero() { return -__int_as_float(0x7f800000); } __device__ static float join(float x, float y) { return x != x || x > y ? x : y; } };
struct Min { __device__ static float zero() { return __int_as_float(0x7f800000); } __device__ static float join(float x, float y) { return x != x || x < y ? x : y; } };
struct Prod { __device__ static float zero() { return 1.f; } __device__ static float join(float x, float y) { return x * y; } };

template <class F> __device__ __forceinline__ float over_block(float x, float *s) {
    #pragma unroll
    for (int d = 16; d; d >>= 1) x = F::join(x, __shfl_xor_sync(0xffffffffu, x, d));
    const int w = threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0) s[w] = x;
    __syncthreads();
    x = s[0];
    #pragma unroll
    for (int i = 1; i < 8; i++) x = F::join(x, s[i]);
    return x;
}

template <class F> __device__ __forceinline__ void reduce(const float *A, float *C, L outer, L len, const Pos &p) {
    __shared__ float s[8];
    const L chunks = (len + CHUNK - 1) / CHUNK, id = blockIdx.x, o = id / chunks, from = (id - o * chunks) * CHUNK;
    const L to = from + CHUNK < len ? from + CHUNK : len;
    float x = F::zero(); L a, b, c;
    for (L j = from + threadIdx.x; j < to; j += 256) { find(p, o * len + j, a, b, c); x = F::join(x, A[a]); }
    x = over_block<F>(x, s);
    if (threadIdx.x == 0) C[id] = x;
}
template <class F> __device__ __forceinline__ void reduce_short(const float *A, float *C, L outer, L len, const Pos &p) {
    const L o = (L)blockIdx.x * blockDim.x + threadIdx.x; if (o >= outer) return;
    float x = F::zero(); L a, b, c;
    for (L j = 0; j < len; j++) { find(p, o * len + j, a, b, c); x = F::join(x, A[a]); }
    C[o] = x;
}
#define REDUCE(name, F) \
extern "C" __global__ void vp_r_##name(const float *A, float *C, L outer, L len, Pos p) { reduce<F>(A, C, outer, len, p); } \
extern "C" __global__ void vp_s_##name(const float *A, float *C, L outer, L len, Pos p) { reduce_short<F>(A, C, outer, len, p); }
REDUCE(sum, Sum)
REDUCE(max, Max)
REDUCE(min, Min)
REDUCE(prod, Prod)

/* ------------------------------------------------------------------ softmax over rows, one block a row */
extern "C" __global__ void vp_softmax(const float *A, float *C, L cols, int logs) {
    __shared__ float s[8];
    A += blockIdx.x * cols; C += blockIdx.x * cols;
    float m = Max::zero(), t = 0.f;
    for (L j = threadIdx.x; j < cols; j += 256) m = Max::join(m, A[j]);
    m = over_block<Max>(m, s);
    __syncthreads();
    for (L j = threadIdx.x; j < cols; j += 256) t += expf(A[j] - m);
    t = over_block<Sum>(t, s);
    const float g = logs ? logf(t) : 1.f / t;
    for (L j = threadIdx.x; j < cols; j += 256) C[j] = logs ? A[j] - m - g : expf(A[j] - m) * g;
}
