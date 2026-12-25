/*
 * vp_core.c — vectorphile core C extension
 *
 * Implements AVX2/FMA-vectorized array operations on Python array.array buffers.
 * Zero third-party dependencies: uses only the Python C API and libc.
 *
 * Ops: relu, exp, log, sigmoid, tanh, sqrt, abs, neg, sign, erf,
 *      add, sub, mul, div (element-wise and scalar),
 *      sum, max, min, argmax, argmin (reductions),
 *      matmul (tiled micro-kernel, FMA),
 *      softmax, log_softmax.
 *
 * Compile flags:
 *   MSVC  : /O2 /arch:AVX2 /fp:precise
 *   GCC   : -O3 -mavx2 -mfma
 *   Clang : -O3 -mavx2 -mfma
 * No fast-math: it breaks NaN, infinity and signed-zero handling.
 */

#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <stdlib.h>
#include <float.h>

/* ── Early restrict/inline macros (needed by thread pool before AVX2 section) ── */
#ifdef _MSC_VER
#  ifndef VP_RESTRICT
#    define VP_RESTRICT __restrict
#  endif
#  ifndef VP_INLINE
#    define VP_INLINE __forceinline
#  endif
#else
#  ifndef VP_RESTRICT
#    define VP_RESTRICT __restrict__
#  endif
#  ifndef VP_INLINE
#    define VP_INLINE static inline __attribute__((always_inline))
#  endif
#endif

#include "vp_pool.h"
#define VP_HAVE_TPOOL 1
#define VP_TPOOL_THRESHOLD_MEMORY 65536         /* elements from which cheap kernels use more than one thread */
#define g_nthreads vp_pool_size()

/* Run fn(src, dst, start, end) over [0, n) on the pool. Each part starts at a multiple of 64, so threads never share a
 * cache line and block-based generators stay aligned. */
typedef void (*vp_tpool_fn)(const float*, float*, Py_ssize_t, Py_ssize_t);
static struct { vp_tpool_fn fn; const float *src; float *dst; Py_ssize_t n, part; } vp_slices;
static void vp_slice_task(Py_ssize_t t) {
    const Py_ssize_t s = t * vp_slices.part, e = s + vp_slices.part;
    vp_slices.fn(vp_slices.src, vp_slices.dst, s, e < vp_slices.n ? e : vp_slices.n);
}
static void vp_tpool_run_t(vp_tpool_fn fn, const float* src, float* dst, Py_ssize_t n, Py_ssize_t threshold) {
    Py_ssize_t nt = n / (threshold / 2 + 1), part;
    if (n < threshold || vp_in_worker || g_nthreads < 2) { fn(src, dst, 0, n); return; }
    if (nt > g_nthreads) nt = g_nthreads;
    part = (n / (3 * nt) + 64) & ~(Py_ssize_t)63;
    vp_slices.fn = fn; vp_slices.src = src; vp_slices.dst = dst; vp_slices.n = n; vp_slices.part = part;
    vp_run(vp_slice_task, (n + part - 1) / part, (int)nt);
}
static void vp_tpool_run(vp_tpool_fn fn, const float* src, float* dst, Py_ssize_t n) {
    vp_tpool_run_t(fn, src, dst, n, VP_TPOOL_THRESHOLD_MEMORY);
}
static int vpg_gemm_f(const float*, Py_ssize_t, Py_ssize_t, const float*, Py_ssize_t, Py_ssize_t, float*, Py_ssize_t, Py_ssize_t, Py_ssize_t, int);     /* vp_gemm.h */
static int vpg_gemm_d(const double*, Py_ssize_t, Py_ssize_t, const double*, Py_ssize_t, Py_ssize_t, double*, Py_ssize_t, Py_ssize_t, Py_ssize_t, int);

/* ── All ops use vectorphile's own AVX2 kernels — no third-party BLAS/VML ── */

/* CBLAS constants (same values on all platforms) */
#define CBLAS_ROW_MAJOR 101
#define CBLAS_NO_TRANS  111

/* ── AVX-512F detection ──────────────────────────────────────────────────────── */
#if defined(__AVX512F__)
#  include <immintrin.h>
#  define VP_AVX512F 1
#else
#  define VP_AVX512F 0
#endif

/* ── AVX2 detection ─────────────────────────────────────────────────────────── */
#if defined(__AVX2__) || (defined(_MSC_VER) && defined(__AVX2__))
#  ifndef _IMMINTRIN_H_INCLUDED
#  include <immintrin.h>
#  define _IMMINTRIN_H_INCLUDED
#  endif
#  define VP_AVX2 1
#else
#  define VP_AVX2 0
#endif

/* ── MSVC compatibility ──────────────────────────────────────────────────────── */
#ifdef _MSC_VER
#  define VP_RESTRICT __restrict
#  define VP_INLINE   __forceinline
#else
#  define VP_RESTRICT __restrict__
#  define VP_INLINE   static inline __attribute__((always_inline))
#endif

/* ── Portable aligned local variable ────────────────────────────────────────── */
#ifdef _MSC_VER
#  define VP_ALIGN(n) __declspec(align(n))
#else
#  define VP_ALIGN(n) __attribute__((aligned(n)))
#endif

/* ── OpenMP threading ────────────────────────────────────────────────────────
 * Parallelise kernels when n >= VP_OMP_MIN_N (avoid thread-spawn overhead for
 * tiny tensors — below 4096 elements the latency dominates).
 * Pattern: convert the unrolled AVX2 loop into a canonical "blocks" loop
 * that OpenMP can partition statically across all available threads.
 */
/* VP_OMP_FOR(n): parallelise element-wise kernels when n >= threshold.
 *
 * Two thresholds:
 *   VP_OMP_THRESHOLD       512K — compute-heavy ops (exp, tanh, sigmoid, silu, gelu)
 *                                 Each element costs ~15-25 cycles so OMP pays off early.
 *   VP_OMP_THRESHOLD_LIGHT  4M  — trivial memory-BW ops (relu, abs, neg, sqrt, sign)
 *                                 Each element is 1-2 cycles; OMP fork overhead (~150µs
 *                                 on Windows) only pays off when N is large.
 *
 * NOT used for reductions (sum/max/min have their own parallel scheme). */
#define VP_OMP_THRESHOLD        524288   /* 512K */
#define VP_OMP_THRESHOLD_LIGHT 4194304   /* 4M   */
#ifdef _OPENMP
#  include <omp.h>
#  ifdef _MSC_VER
#    define VP_OMP_FOR(n)       __pragma(omp parallel for schedule(static) if((n) >= VP_OMP_THRESHOLD))
#    define VP_OMP_FOR_LIGHT(n) __pragma(omp parallel for schedule(static) if((n) >= VP_OMP_THRESHOLD_LIGHT))
#    define VP_PRAGMA(x)        __pragma(x)
#  else
#    define VP_OMP_FOR(n)       _Pragma("omp parallel for schedule(static) if(n >= VP_OMP_THRESHOLD)")
#    define VP_OMP_FOR_LIGHT(n) _Pragma("omp parallel for schedule(static) if(n >= VP_OMP_THRESHOLD_LIGHT)")
#    define VP_PRAGMA(x)        _Pragma(#x)
#  endif
#else
#  define VP_OMP_FOR(n)
#  define VP_OMP_FOR_LIGHT(n)
#  define VP_PRAGMA(x)
#endif

/* ── Portable aligned alloc ─────────────────────────────────────────────────── */
#ifdef _WIN32
#  include <malloc.h>
#  define vp_aligned_alloc(align, size)  _aligned_malloc((size), (align))
#  define vp_aligned_free(ptr)           _aligned_free(ptr)
#else
static void* vp_aligned_alloc(size_t align, size_t size) {
    void *ptr = NULL;
    if (posix_memalign(&ptr, align, size) != 0) return NULL;
    return ptr;
}
#  define vp_aligned_free(ptr)  free(ptr)
#endif

/* ── Buffer helpers ─────────────────────────────────────────────────────────── */

#include "vp_math.h"
#include "vp_random.h"
#include "vp_ops.h"

#define VP_TPOOL_THRESHOLD_COMPUTE 32768  /* 32K: exp/log/sigmoid/silu/tanh */
/* VP_TPOOL_THRESHOLD_MEMORY is defined earlier in the _WIN32 tpool section */

/* ══════════════════════════════════════════════════════════════════════════════
 * ELEMENTWISE UNARY OPS — float32
 *
 * Performance strategy for memory-BW-limited ops (relu, sqrt, abs, log):
 *   - NT (non-temporal) stores bypass cache write-allocate for n ≥ VP_NT_THRESHOLD
 *     This reduces effective memory traffic by ~33% for out-of-place ops:
 *     Normal: read src (DRAM) + write-allocate dst (DRAM read + write) + write = 3×
 *     NT:     read src (DRAM) + NT write dst (DRAM only, no read) = 2×
 *   - Software prefetch 128 floats (512 bytes) ahead hides DRAM latency.
 *   - 16-element (64-byte = 1 cache line) blocks eliminate OMP false sharing.
 *   - OMP threshold raised to 4M: memory-BW-limited ops don't benefit from
 *     threading until DRAM bandwidth exceeds single-core capacity.
 * ══════════════════════════════════════════════════════════════════════════════ */

/* NT_THRESHOLD: use non-temporal stores when data exceeds L3 cache (typically 12-32MB).
 * 4M elements = 16MB read + 16MB write = 32MB total — safely above most L3 sizes.
 * Below this, data fits in L3: regular stores let the CPU cache dst and avoid DRAM. */
#define VP_NT_THRESHOLD  4194304
/* Prefetch distance in floats: 128 = 512 bytes = 8 cache lines ahead */
#define VP_PREFETCH_DIST 128

#if VP_AVX2
/* dst must be 32-byte aligned for stream_ps; numpy/malloc guarantees ≥64B */
#  define VP_STORE2_NT(d, v0, v1)  do { _mm256_stream_ps((d),     (v0)); \
                                        _mm256_stream_ps((d) + 8, (v1)); } while(0)
#  define VP_STORE2_REG(d, v0, v1) do { _mm256_storeu_ps((d),     (v0)); \
                                        _mm256_storeu_ps((d) + 8, (v1)); } while(0)
#  define VP_STORE1_NT(d, v)       _mm256_stream_ps((d), (v))
#  define VP_STORE1_REG(d, v)      _mm256_storeu_ps((d), (v))
/* Prefetch src 512B ahead; for dst we avoid prefetch (NT stores bypass cache) */
#  define VP_PREFETCH(p)           _mm_prefetch((const char*)(p) + VP_PREFETCH_DIST*4, _MM_HINT_T0)
#endif

/* ── Activation / elementwise backward passes (C-kernel speed) ─────────────
 * exp_backward  : gi = go * exp_out          (exp'(x)=exp(x))
 * log_backward  : gi = go / inp              (log'(x)=1/x)
 * sqrt_backward : gi = go / (2*sqrt_out)     (sqrt'(x)=1/(2√x))
 * sin_backward  : gi = go * cos(inp)
 * cos_backward  : gi = go * -sin(inp)
 * All use AVX2 FMA where available.                                          */

static void vp_exp_backward_f32_kernel(
    const float* VP_RESTRICT go, const float* VP_RESTRICT out,
    float* VP_RESTRICT gi, Py_ssize_t n)
{
    Py_ssize_t i = 0;
#if VP_AVX2
    for (; i <= n - 8; i += 8)
        _mm256_storeu_ps(gi+i, _mm256_mul_ps(_mm256_loadu_ps(go+i), _mm256_loadu_ps(out+i)));
#endif
    for (; i < n; i++) gi[i] = go[i] * out[i];
}

static void vp_log_backward_f32_kernel(
    const float* VP_RESTRICT go, const float* VP_RESTRICT inp,
    float* VP_RESTRICT gi, Py_ssize_t n)
{
    Py_ssize_t i = 0;
#if VP_AVX2
    for (; i <= n - 8; i += 8)
        _mm256_storeu_ps(gi+i, _mm256_div_ps(_mm256_loadu_ps(go+i), _mm256_loadu_ps(inp+i)));
#endif
    for (; i < n; i++) gi[i] = go[i] / inp[i];
}

static void vp_sqrt_backward_f32_kernel(
    const float* VP_RESTRICT go, const float* VP_RESTRICT out,
    float* VP_RESTRICT gi, Py_ssize_t n)
{
    Py_ssize_t i = 0;
#if VP_AVX2
    const __m256 two = _mm256_set1_ps(2.0f);
    for (; i <= n - 8; i += 8)
        _mm256_storeu_ps(gi+i, _mm256_div_ps(_mm256_loadu_ps(go+i),
            _mm256_mul_ps(two, _mm256_loadu_ps(out+i))));
#endif
    for (; i < n; i++) gi[i] = go[i] / (2.0f * out[i]);
}

static void vp_sin_backward_f32_kernel(
    const float* VP_RESTRICT go, const float* VP_RESTRICT inp,
    float* VP_RESTRICT gi, Py_ssize_t n)
{
    vpo_run2(vpg_sin, inp, go, gi, n);
}

static void vp_cos_backward_f32_kernel(
    const float* VP_RESTRICT go, const float* VP_RESTRICT inp,
    float* VP_RESTRICT gi, Py_ssize_t n)
{
    vpo_run2(vpg_cos, inp, go, gi, n);
}

/* ══════════════════════════════════════════════════════════════════════════════
 * ELEMENTWISE BINARY OPS — float32
 * ══════════════════════════════════════════════════════════════════════════════ */

/* OMP 2.0 (MSVC) requires loop var declared BEFORE the for, not in init */
#if VP_AVX2
/* 4x-unrolled AVX2 binary op: 32 floats/iteration, 4 independent chains for ILP.
 * NT stores (_mm256_stream_ps) used when dst is 32-byte aligned and n >= 32768:
 * bypasses cache write-allocation, saving ~33% BW for out-of-L2 arrays. */
#define BINARY_OP_F32_AVX2(NAME, AVX_EXPR, SCALAR_EXPR)                              \
static void NAME##_f32(const float* VP_RESTRICT a,                                   \
                        const float* VP_RESTRICT b,                                   \
                        float*       VP_RESTRICT dst,                                 \
                        Py_ssize_t n) {                                               \
    Py_ssize_t i = 0;                                                                 \
    if (n >= 1048576 && ((uintptr_t)dst & 31) == 0) {                                  \
        for (; i <= n - 64; i += 64) {                                               \
            _mm_prefetch((const char*)(a + i + 512), _MM_HINT_T0);                   \
            _mm_prefetch((const char*)(b + i + 512), _MM_HINT_T0);                   \
            { __m256 va = _mm256_loadu_ps(a+i),    vb = _mm256_loadu_ps(b+i);    _mm256_stream_ps(dst+i,    (AVX_EXPR)); } \
            { __m256 va = _mm256_loadu_ps(a+i+8),  vb = _mm256_loadu_ps(b+i+8);  _mm256_stream_ps(dst+i+8,  (AVX_EXPR)); } \
            { __m256 va = _mm256_loadu_ps(a+i+16), vb = _mm256_loadu_ps(b+i+16); _mm256_stream_ps(dst+i+16, (AVX_EXPR)); } \
            { __m256 va = _mm256_loadu_ps(a+i+24), vb = _mm256_loadu_ps(b+i+24); _mm256_stream_ps(dst+i+24, (AVX_EXPR)); } \
            { __m256 va = _mm256_loadu_ps(a+i+32), vb = _mm256_loadu_ps(b+i+32); _mm256_stream_ps(dst+i+32, (AVX_EXPR)); } \
            { __m256 va = _mm256_loadu_ps(a+i+40), vb = _mm256_loadu_ps(b+i+40); _mm256_stream_ps(dst+i+40, (AVX_EXPR)); } \
            { __m256 va = _mm256_loadu_ps(a+i+48), vb = _mm256_loadu_ps(b+i+48); _mm256_stream_ps(dst+i+48, (AVX_EXPR)); } \
            { __m256 va = _mm256_loadu_ps(a+i+56), vb = _mm256_loadu_ps(b+i+56); _mm256_stream_ps(dst+i+56, (AVX_EXPR)); } \
        }                                                                             \
        for (; i <= n - 32; i += 32) {                                               \
            { __m256 va = _mm256_loadu_ps(a+i),    vb = _mm256_loadu_ps(b+i);    _mm256_stream_ps(dst+i,    (AVX_EXPR)); } \
            { __m256 va = _mm256_loadu_ps(a+i+8),  vb = _mm256_loadu_ps(b+i+8);  _mm256_stream_ps(dst+i+8,  (AVX_EXPR)); } \
            { __m256 va = _mm256_loadu_ps(a+i+16), vb = _mm256_loadu_ps(b+i+16); _mm256_stream_ps(dst+i+16, (AVX_EXPR)); } \
            { __m256 va = _mm256_loadu_ps(a+i+24), vb = _mm256_loadu_ps(b+i+24); _mm256_stream_ps(dst+i+24, (AVX_EXPR)); } \
        }                                                                             \
        _mm_sfence();                                                                 \
    } else {                                                                          \
        for (; i <= n - 64; i += 64) {                                               \
            _mm_prefetch((const char*)(a + i + 512), _MM_HINT_T0);                   \
            _mm_prefetch((const char*)(b + i + 512), _MM_HINT_T0);                   \
            { __m256 va = _mm256_loadu_ps(a+i),    vb = _mm256_loadu_ps(b+i);    _mm256_storeu_ps(dst+i,    (AVX_EXPR)); } \
            { __m256 va = _mm256_loadu_ps(a+i+8),  vb = _mm256_loadu_ps(b+i+8);  _mm256_storeu_ps(dst+i+8,  (AVX_EXPR)); } \
            { __m256 va = _mm256_loadu_ps(a+i+16), vb = _mm256_loadu_ps(b+i+16); _mm256_storeu_ps(dst+i+16, (AVX_EXPR)); } \
            { __m256 va = _mm256_loadu_ps(a+i+24), vb = _mm256_loadu_ps(b+i+24); _mm256_storeu_ps(dst+i+24, (AVX_EXPR)); } \
            { __m256 va = _mm256_loadu_ps(a+i+32), vb = _mm256_loadu_ps(b+i+32); _mm256_storeu_ps(dst+i+32, (AVX_EXPR)); } \
            { __m256 va = _mm256_loadu_ps(a+i+40), vb = _mm256_loadu_ps(b+i+40); _mm256_storeu_ps(dst+i+40, (AVX_EXPR)); } \
            { __m256 va = _mm256_loadu_ps(a+i+48), vb = _mm256_loadu_ps(b+i+48); _mm256_storeu_ps(dst+i+48, (AVX_EXPR)); } \
            { __m256 va = _mm256_loadu_ps(a+i+56), vb = _mm256_loadu_ps(b+i+56); _mm256_storeu_ps(dst+i+56, (AVX_EXPR)); } \
        }                                                                             \
        for (; i <= n - 32; i += 32) {                                               \
            _mm_prefetch((const char*)(a + i + 256), _MM_HINT_T0);                   \
            _mm_prefetch((const char*)(b + i + 256), _MM_HINT_T0);                   \
            { __m256 va = _mm256_loadu_ps(a+i),    vb = _mm256_loadu_ps(b+i);    _mm256_storeu_ps(dst+i,    (AVX_EXPR)); } \
            { __m256 va = _mm256_loadu_ps(a+i+8),  vb = _mm256_loadu_ps(b+i+8);  _mm256_storeu_ps(dst+i+8,  (AVX_EXPR)); } \
            { __m256 va = _mm256_loadu_ps(a+i+16), vb = _mm256_loadu_ps(b+i+16); _mm256_storeu_ps(dst+i+16, (AVX_EXPR)); } \
            { __m256 va = _mm256_loadu_ps(a+i+24), vb = _mm256_loadu_ps(b+i+24); _mm256_storeu_ps(dst+i+24, (AVX_EXPR)); } \
        }                                                                             \
    }                                                                                 \
    for (; i < n; i++) dst[i] = (SCALAR_EXPR);                                       \
}
#else
#define BINARY_OP_F32_AVX2(NAME, AVX_EXPR, SCALAR_EXPR)                       \
static void NAME##_f32(const float* VP_RESTRICT a,                            \
                        const float* VP_RESTRICT b,                            \
                        float*       VP_RESTRICT dst,                          \
                        Py_ssize_t n) {                                         \
    int _n = (int)n, i;                                                        \
    VP_OMP_FOR(n)                                                               \
    for (i = 0; i < _n; i++) dst[i] = (SCALAR_EXPR);                          \
}
#endif

BINARY_OP_F32_AVX2(vp_add,     _mm256_add_ps(va, vb), a[i] + b[i])
BINARY_OP_F32_AVX2(vp_sub,     _mm256_sub_ps(va, vb), a[i] - b[i])
BINARY_OP_F32_AVX2(vp_mul,     _mm256_mul_ps(va, vb), a[i] * b[i])

#ifdef VP_HAVE_TPOOL
/* Thread pool dispatch for binary ops: second source passed via global (GIL ensures single-dispatch) */
static const float* g_tpool_b2 = NULL;
static void vp_add_tpool_slice(const float* a, float* dst, Py_ssize_t s, Py_ssize_t e)
    { vp_add_f32(a+s, g_tpool_b2+s, dst+s, e-s); }
static void vp_sub_tpool_slice(const float* a, float* dst, Py_ssize_t s, Py_ssize_t e)
    { vp_sub_f32(a+s, g_tpool_b2+s, dst+s, e-s); }
static void vp_mul_tpool_slice(const float* a, float* dst, Py_ssize_t s, Py_ssize_t e)
    { vp_mul_f32(a+s, g_tpool_b2+s, dst+s, e-s); }
static void vp_add_kernel(const float* a, const float* b, float* dst, Py_ssize_t n) {
    if (g_nthreads > 1 && n >= VP_TPOOL_THRESHOLD_MEMORY)
        { g_tpool_b2 = b; vp_tpool_run(vp_add_tpool_slice, a, dst, n); }
    else vp_add_f32(a, b, dst, n);
}
static void vp_sub_kernel(const float* a, const float* b, float* dst, Py_ssize_t n) {
    if (g_nthreads > 1 && n >= VP_TPOOL_THRESHOLD_MEMORY)
        { g_tpool_b2 = b; vp_tpool_run(vp_sub_tpool_slice, a, dst, n); }
    else vp_sub_f32(a, b, dst, n);
}
static void vp_mul_kernel(const float* a, const float* b, float* dst, Py_ssize_t n) {
    if (g_nthreads > 1 && n >= VP_TPOOL_THRESHOLD_MEMORY)
        { g_tpool_b2 = b; vp_tpool_run(vp_mul_tpool_slice, a, dst, n); }
    else vp_mul_f32(a, b, dst, n);
}
static void vp_div_f32(const float* VP_RESTRICT, const float* VP_RESTRICT, float* VP_RESTRICT, Py_ssize_t);  /* forward */
static void vp_div_tpool_slice(const float* a, float* dst, Py_ssize_t s, Py_ssize_t e)
    { vp_div_f32(a+s, g_tpool_b2+s, dst+s, e-s); }
static void vp_div_kernel(const float* a, const float* b, float* dst, Py_ssize_t n) {
    if (g_nthreads > 1 && n >= VP_TPOOL_THRESHOLD_MEMORY)
        { g_tpool_b2 = b; vp_tpool_run(vp_div_tpool_slice, a, dst, n); }
    else vp_div_f32(a, b, dst, n);
}
#else
#define vp_add_kernel vp_add_f32
#define vp_sub_kernel vp_sub_f32
#define vp_mul_kernel vp_mul_f32
#define vp_div_kernel vp_div_f32
#endif

BINARY_OP_F32_AVX2(vp_div,     _mm256_div_ps(va, vb), a[i] / b[i])
BINARY_OP_F32_AVX2(vp_maximum, vpm_maximum(va, vb), (a[i] != a[i] || a[i] > b[i]) ? a[i] : b[i])
BINARY_OP_F32_AVX2(vp_minimum, vpm_minimum(va, vb), (a[i] != a[i] || a[i] < b[i]) ? a[i] : b[i])

/* ── Fused multiply-add: dst[i] = a[i]*b[i] + c[i]  ─────────────────────── *
 * Single memory pass vs two passes for separate mul+add.
 * Uses AVX2 FMA (_mm256_fmadd_ps) for peak throughput.                       */
#if VP_AVX2
#else
#endif

/* Thread-pool global for fmadd (3-arg: a, b, c → dst) */
#if defined(_WIN32) && defined(VP_HAVE_TPOOL)
#endif

/* ── where: element-wise conditional select via AVX2 blendv ───────────────── *
 * dst[i] = cond[i] != 0 ? x[i] : y[i]                                        */
#if VP_AVX2
#else
#endif

/* Thread-pool slices for where */
#if defined(_WIN32) && defined(VP_HAVE_TPOOL)
#endif

/* ── lerp: dst[i] = a[i] + t*(b[i]-a[i])  (single FMA pass) ─────────────── */
#if VP_AVX2
#else
#endif

/* ── Scalar broadcast ops ─────────────────────────────────────────────────── */
#if VP_AVX2
#define SCALAR_OP_F32_AVX2(NAME, AVX_EXPR, SCALAR_EXPR)                       \
static void NAME##_scalar_f32(const float* VP_RESTRICT a,                     \
                                float s,                                        \
                                float* VP_RESTRICT dst,                        \
                                Py_ssize_t n) {                                 \
    int _b32 = (int)(n / 32), _b;                                              \
    const __m256 vs = _mm256_set1_ps(s);                                       \
    for (_b = 0; _b < _b32; _b++) {                                            \
        Py_ssize_t i = (Py_ssize_t)_b * 32;                                   \
        _mm_prefetch((const char*)(a + i + 256), _MM_HINT_T0);                 \
        __m256 va0 = _mm256_loadu_ps(a + i);                                   \
        __m256 va1 = _mm256_loadu_ps(a + i + 8);                               \
        __m256 va2 = _mm256_loadu_ps(a + i + 16);                              \
        __m256 va3 = _mm256_loadu_ps(a + i + 24);                              \
        { __m256 va = va0; _mm256_storeu_ps(dst + i,      (AVX_EXPR)); }       \
        { __m256 va = va1; _mm256_storeu_ps(dst + i + 8,  (AVX_EXPR)); }       \
        { __m256 va = va2; _mm256_storeu_ps(dst + i + 16, (AVX_EXPR)); }       \
        { __m256 va = va3; _mm256_storeu_ps(dst + i + 24, (AVX_EXPR)); }       \
    }                                                                           \
    for (Py_ssize_t i = (Py_ssize_t)_b32 * 32; i < n; i++) dst[i] = (SCALAR_EXPR); \
}
#else
#define SCALAR_OP_F32_AVX2(NAME, AVX_EXPR, SCALAR_EXPR)                       \
static void NAME##_scalar_f32(const float* VP_RESTRICT a,                     \
                                float s,                                        \
                                float* VP_RESTRICT dst,                        \
                                Py_ssize_t n) {                                 \
    int _n = (int)n, i;                                                        \
    VP_OMP_FOR(n)                                                               \
    for (i = 0; i < _n; i++) dst[i] = (SCALAR_EXPR);                          \
}
#endif

SCALAR_OP_F32_AVX2(vp_add,  _mm256_add_ps(va, vs), a[i] + s)
SCALAR_OP_F32_AVX2(vp_sub,  _mm256_sub_ps(va, vs), a[i] - s)
SCALAR_OP_F32_AVX2(vp_mul,  _mm256_mul_ps(va, vs), a[i] * s)
SCALAR_OP_F32_AVX2(vp_div,  _mm256_div_ps(va, vs), a[i] / s)
SCALAR_OP_F32_AVX2(vp_rdiv, _mm256_div_ps(vs, va), s    / a[i])
SCALAR_OP_F32_AVX2(vp_clamp_min, _mm256_max_ps(vs, va), (a[i] < s) ? s : a[i])
SCALAR_OP_F32_AVX2(vp_clamp_max, _mm256_min_ps(vs, va), (a[i] > s) ? s : a[i])

/* Single-pass clamp(lo, hi) ─────────────────────────────────────────────── */
static PyObject* py_clamp_f32(PyObject *self, PyObject *args) {
    PyObject *src_obj, *dst_obj; float lo, hi;
    if (!PyArg_ParseTuple(args, "OffO", &src_obj, &lo, &hi, &dst_obj)) return NULL;
    Py_buffer src_view, dst_view;
    if (PyObject_GetBuffer(src_obj, &src_view, PyBUF_SIMPLE) < 0) return NULL;
    if (PyObject_GetBuffer(dst_obj, &dst_view, PyBUF_WRITABLE) < 0) {
        PyBuffer_Release(&src_view); return NULL;
    }
    const float* VP_RESTRICT s = (const float*)src_view.buf;
    float*       VP_RESTRICT d = (float*)dst_view.buf;
    Py_ssize_t n = src_view.len / sizeof(float);
#if VP_AVX2
    __m256 vlo = _mm256_set1_ps(lo), vhi = _mm256_set1_ps(hi);
    Py_ssize_t i = 0, tail = n & ~7;
    for (; i < tail; i += 8)
        _mm256_storeu_ps(d+i, _mm256_min_ps(vhi, _mm256_max_ps(vlo, _mm256_loadu_ps(s+i))));
    for (; i < n; i++) d[i] = s[i] < lo ? lo : (s[i] > hi ? hi : s[i]);
#else
    for (Py_ssize_t i = 0; i < n; i++) d[i] = s[i] < lo ? lo : (s[i] > hi ? hi : s[i]);
#endif
    PyBuffer_Release(&src_view); PyBuffer_Release(&dst_view);
    Py_RETURN_NONE;
}

/* ══════════════════════════════════════════════════════════════════════════════
 * REDUCTION OPS — float32
 * ══════════════════════════════════════════════════════════════════════════════ */

static PyObject* py_prod_f32(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    if (nargs != 1) { PyErr_SetString(PyExc_TypeError, "prod_f32(buf)"); return NULL; }
    PyObject *buf = args[0];
    if (!PyByteArray_Check(buf)) { PyErr_SetString(PyExc_TypeError, "prod_f32: expected bytearray"); return NULL; }
    Py_ssize_t n = PyByteArray_GET_SIZE(buf) / (Py_ssize_t)sizeof(float);
    float r = vp_prod_f32_kernel((const float*)PyByteArray_AS_STRING(buf), n);
    return PyFloat_FromDouble((double)r);
}

/* ══════════════════════════════════════════════════════════════════════════════
 * MATRIX MULTIPLY — float32  (row-major, C = A*B)
 * The kernels are in vp_gemm.h
 * ══════════════════════════════════════════════════════════════════════════════ */

/* Post-op codes for fused epilogue (applied after each C micro-tile is written) */
#define VP_POST_NONE    0
#define VP_POST_RELU    1
#define VP_POST_GELU    2
#define VP_POST_SILU    3
#define VP_POST_SIGMOID 4
#define VP_POST_TANH    5

/* Activation applied in place to a finished product */
static __m256 _ep_apply(__m256 v, int post_op) {
    switch (post_op) {
        case VP_POST_RELU:    return vpm_relu(v);
        case VP_POST_GELU:    return vpm_gelu(v);
        case VP_POST_SILU:    return vpm_silu(v);
        case VP_POST_SIGMOID: return vpm_sigmoid(v);
        case VP_POST_TANH:    return vpm_tanh(v);
        default:              return v;
    }
}
static void _apply_epilogue(float* VP_RESTRICT ptr, Py_ssize_t nc, int post_op) {
    Py_ssize_t j = 0;
    if (post_op == VP_POST_NONE) return;
    for (; j + 8 <= nc; j += 8) _mm256_storeu_ps(ptr + j, _ep_apply(_mm256_loadu_ps(ptr + j), post_op));
    if (j < nc) {
        __m256i m = vpm_tail_mask((int)(nc - j));
        _mm256_maskstore_ps(ptr + j, m, _ep_apply(_mm256_maskload_ps(ptr + j, m), post_op));
    }
}
/* C[M,N] = A[M,K] B[K,N], then post_op; see vp_gemm.h */
static void vp_matmul_f32_dispatch(const float* A, const float* B, float* C, int M, int K, int N, int post_op) {
    if (!vpg_gemm_f(A, K, 1, B, N, 1, C, M, K, N, vp_pool_size())) {       /* no memory for the packed operand */
        Py_ssize_t i, p, j; memset(C, 0, (size_t)M * N * sizeof(float));
        for (i = 0; i < M; i++) for (p = 0; p < K; p++) { const float a = A[i*K + p]; for (j = 0; j < N; j++) C[i*N + j] += a * B[p*N + j]; }
    }
    _apply_epilogue(C, (Py_ssize_t)M * N, post_op);
}

/* ══════════════════════════════════════════════════════════════════════════════
 * PYTHON MODULE — C API bindings
 * ══════════════════════════════════════════════════════════════════════════════ */

/* An output or second operand smaller than the first one would be read or written past its end. */
static int vp_small(const Py_buffer *v, Py_ssize_t bytes) {
    if (v->len >= bytes) return 0;
    PyErr_SetString(PyExc_ValueError, "buffer size mismatch"); return 1;
}

/* Helper: get (ptr, len) from a Python array.array or bytes/bytearray/memoryview */
#define GET_SRC(obj, ptr, n, itemsize)                                      \
    do {                                                                     \
        Py_buffer _v;                                                        \
        if (PyObject_GetBuffer((obj), &_v, PyBUF_SIMPLE) < 0) return NULL;  \
        (ptr) = (const float*)_v.buf;                                        \
        (n)   = _v.len / (itemsize);                                         \
        PyBuffer_Release(&_v);                                               \
    } while (0)

#define GET_DST(obj, ptr, n, itemsize)                                      \
    do {                                                                     \
        Py_buffer _v;                                                        \
        if (PyObject_GetBuffer((obj), &_v, PyBUF_SIMPLE|PyBUF_WRITABLE) < 0) return NULL; \
        (ptr) = (float*)_v.buf;                                              \
        (n)   = _v.len / (itemsize);                                         \
        PyBuffer_Release(&_v);                                               \
    } while (0)

/* ── Generic unary op binder ─────────────────────────────────────────────── */
typedef void (*unary_f32_fn)(const float*, float*, Py_ssize_t);

static PyObject* _unary_f32(PyObject *self, PyObject *args, unary_f32_fn fn) {
    PyObject *src_obj, *dst_obj;
    if (!PyArg_ParseTuple(args, "OO", &src_obj, &dst_obj)) return NULL;
    const float *src; Py_ssize_t ns;
    float *dst; Py_ssize_t nd;
    GET_SRC(src_obj, src, ns, sizeof(float));
    GET_DST(dst_obj, dst, nd, sizeof(float));
    if (ns != nd) { PyErr_SetString(PyExc_ValueError, "buffer size mismatch"); return NULL; }
    fn(src, dst, ns);
    Py_RETURN_NONE;
}

#define PY_UNARY_F32(PYNAME, CNAME)                                          \
static PyObject* py_##PYNAME(PyObject *self, PyObject *args) {              \
    return _unary_f32(self, args, CNAME##_kernel);                          \
}

PY_UNARY_F32(relu,    vp_relu_f32)
PY_UNARY_F32(exp,     vp_exp_f32)
PY_UNARY_F32(log,     vp_log_f32)
PY_UNARY_F32(sigmoid, vp_sigmoid_f32)
PY_UNARY_F32(tanh_f,  vp_tanh_f32)
PY_UNARY_F32(sqrt,    vp_sqrt_f32)
PY_UNARY_F32(abs_f,   vp_abs_f32)
PY_UNARY_F32(neg,     vp_neg_f32)
PY_UNARY_F32(sign,    vp_sign_f32)
PY_UNARY_F32(floor_f, vp_floor_f32)
PY_UNARY_F32(ceil_f,  vp_ceil_f32)
PY_UNARY_F32(round_f, vp_round_f32)
PY_UNARY_F32(log2_f,  vp_log2_f32)
PY_UNARY_F32(log10_f, vp_log10_f32)
PY_UNARY_F32(erf,     vp_erf_f32)
PY_UNARY_F32(gelu,         vp_gelu_f32)
PY_UNARY_F32(silu,         vp_silu_f32)
PY_UNARY_F32(hardsigmoid,  vp_hardsigmoid_f32)
PY_UNARY_F32(hardswish,    vp_hardswish_f32)
PY_UNARY_F32(softplus,     vp_softplus_f32)
PY_UNARY_F32(mish,         vp_mish_f32)
PY_UNARY_F32(selu,         vp_selu_f32)
PY_UNARY_F32(celu,         vp_celu_f32)

/* ── SwiGLU: fused x * gate * sigmoid(gate) ─────────────────────────────── */
static PyObject* py_swiglu_f32(PyObject *self, PyObject *args) {
    PyObject *src_obj, *gate_obj, *dst_obj;
    if (!PyArg_ParseTuple(args, "OOO", &src_obj, &gate_obj, &dst_obj)) return NULL;
    Py_buffer vs, vg, vd;
    if (PyObject_GetBuffer(src_obj,  &vs, PyBUF_SIMPLE)            < 0) return NULL;
    if (PyObject_GetBuffer(gate_obj, &vg, PyBUF_SIMPLE)            < 0) { PyBuffer_Release(&vs); return NULL; }
    if (PyObject_GetBuffer(dst_obj,  &vd, PyBUF_SIMPLE|PyBUF_WRITABLE) < 0) {
        PyBuffer_Release(&vs); PyBuffer_Release(&vg); return NULL;
    }
    Py_ssize_t n = vs.len / sizeof(float);
    vp_swiglu_f32_kernel((const float*)vs.buf, (const float*)vg.buf, (float*)vd.buf, n);
    PyBuffer_Release(&vs); PyBuffer_Release(&vg); PyBuffer_Release(&vd);
    Py_RETURN_NONE;
}

/* ── Fused unary chain ───────────────────────────────────────────────────────
 * Applies a sequence of element-wise unary ops in a SINGLE memory pass.
 * Eliminates intermediate allocations and reduces memory-bandwidth pressure
 * by 1/nops vs executing each op separately.
 *
 * Op codes must match vectorphile/_lazy.py:_CHAIN_OPCODES.
 * Chain limited to VP_MAX_CHAIN ops (keeps stack-allocated fn-ptr array). */
#define VP_MAX_CHAIN 16

/* Op code constants — must match _lazy.py */
#define VP_CHAIN_RELU     0
#define VP_CHAIN_SIGMOID  1
#define VP_CHAIN_TANH     2
#define VP_CHAIN_EXP      3
#define VP_CHAIN_LOG      4
#define VP_CHAIN_SQRT     5
#define VP_CHAIN_ABS      6
#define VP_CHAIN_NEG      7
#define VP_CHAIN_GELU     8
#define VP_CHAIN_SILU     9
#define VP_CHAIN_SIGN    10
#define VP_CHAIN_ERF     11

static __m256 _avx2_chain_op(__m256 x, int op) {
    switch (op) {
    case VP_CHAIN_RELU:    return vpm_relu(x);
    case VP_CHAIN_SIGMOID: return vpm_sigmoid(x);
    case VP_CHAIN_TANH:    return vpm_tanh(x);
    case VP_CHAIN_EXP:     return vpm_exp(x);
    case VP_CHAIN_LOG:     return vpm_log(x);
    case VP_CHAIN_SQRT:    return vpm_sqrt(x);
    case VP_CHAIN_ABS:     return vpm_abs(x);
    case VP_CHAIN_NEG:     return vpm_neg(x);
    case VP_CHAIN_GELU:    return vpm_gelu(x);
    case VP_CHAIN_SILU:    return vpm_silu(x);
    case VP_CHAIN_SIGN:    return vpm_sign(x);
    case VP_CHAIN_ERF:     return vpm_erf(x);
    default:               return x;
    }
}
static float _scalar_chain_op(float x, int op) { return _mm256_cvtss_f32(_avx2_chain_op(_mm256_set1_ps(x), op)); }

static void vp_fused_chain_f32_kernel(const float* VP_RESTRICT src,
                                       float*       VP_RESTRICT dst,
                                       Py_ssize_t n,
                                       const int*   ops,
                                       int          nops) {
    int b32 = (int)(n / 32), b;
#if VP_AVX2
    /* 4x unrolled: 4 independent AVX2 chains → hides op latency + ILP.
     * The inner switch on ops[k] is on a constant array — the branch predictor
     * handles it perfectly since ops[] never changes between outer iterations. */
    VP_OMP_FOR(n)
    for (b = 0; b < b32; b++) {
        Py_ssize_t i = (Py_ssize_t)b * 32;
        __m256 x0 = _mm256_loadu_ps(src + i);
        __m256 x1 = _mm256_loadu_ps(src + i + 8);
        __m256 x2 = _mm256_loadu_ps(src + i + 16);
        __m256 x3 = _mm256_loadu_ps(src + i + 24);
        for (int k = 0; k < nops; k++) {
            int op = ops[k];
            x0 = _avx2_chain_op(x0, op);
            x1 = _avx2_chain_op(x1, op);
            x2 = _avx2_chain_op(x2, op);
            x3 = _avx2_chain_op(x3, op);
        }
        _mm256_storeu_ps(dst + i,      x0);
        _mm256_storeu_ps(dst + i + 8,  x1);
        _mm256_storeu_ps(dst + i + 16, x2);
        _mm256_storeu_ps(dst + i + 24, x3);
    }
    for (Py_ssize_t i = (Py_ssize_t)b32 * 32; i < n; i++) {
        float v = src[i];
        for (int k = 0; k < nops; k++) v = _scalar_chain_op(v, ops[k]);
        dst[i] = v;
    }
#else
    for (Py_ssize_t i = 0; i < n; i++) {
        float v = src[i];
        for (int k = 0; k < nops; k++) v = _scalar_chain_op(v, ops[k]);
        dst[i] = v;
    }
#endif
}

static PyObject* py_fused_chain_f32(PyObject *self, PyObject *args) {
    PyObject *src_obj, *dst_obj, *ops_obj;
    if (!PyArg_ParseTuple(args, "OOO", &src_obj, &ops_obj, &dst_obj)) return NULL;
    Py_buffer vs, vd, vo;
    if (PyObject_GetBuffer(src_obj, &vs, PyBUF_SIMPLE) < 0) return NULL;
    if (PyObject_GetBuffer(dst_obj, &vd, PyBUF_SIMPLE) < 0) {
        PyBuffer_Release(&vs); return NULL;
    }
    if (PyObject_GetBuffer(ops_obj, &vo, PyBUF_SIMPLE) < 0) {
        PyBuffer_Release(&vs); PyBuffer_Release(&vd); return NULL;
    }
    Py_ssize_t n    = vs.len / sizeof(float);
    int        nops = (int)(vo.len / sizeof(int));
    if (nops > VP_MAX_CHAIN) nops = VP_MAX_CHAIN;
    vp_fused_chain_f32_kernel(
        (const float*)vs.buf, (float*)vd.buf, n, (const int*)vo.buf, nops);
    PyBuffer_Release(&vs); PyBuffer_Release(&vd); PyBuffer_Release(&vo);
    Py_RETURN_NONE;
}

/* ── Binary ops ──────────────────────────────────────────────────────────── */
typedef void (*binary_f32_fn)(const float*, const float*, float*, Py_ssize_t);

static PyObject* _binary_f32(PyObject *self, PyObject *args, binary_f32_fn fn) {
    PyObject *a_obj, *b_obj, *dst_obj;
    if (!PyArg_ParseTuple(args, "OOO", &a_obj, &b_obj, &dst_obj)) return NULL;
    Py_buffer va, vb, vd;
    if (PyObject_GetBuffer(a_obj,   &va, PyBUF_SIMPLE)           < 0) return NULL;
    if (PyObject_GetBuffer(b_obj,   &vb, PyBUF_SIMPLE)           < 0) { PyBuffer_Release(&va); return NULL; }
    if (PyObject_GetBuffer(dst_obj, &vd, PyBUF_SIMPLE|PyBUF_WRITABLE) < 0) {
        PyBuffer_Release(&va); PyBuffer_Release(&vb); return NULL;
    }
    if (vp_small(&vb, va.len) || vp_small(&vd, va.len)) { PyBuffer_Release(&va); PyBuffer_Release(&vb); PyBuffer_Release(&vd); return NULL; }
    Py_ssize_t n = va.len / sizeof(float);
    fn((const float*)va.buf, (const float*)vb.buf, (float*)vd.buf, n);
    PyBuffer_Release(&va); PyBuffer_Release(&vb); PyBuffer_Release(&vd);
    Py_RETURN_NONE;
}

#define PY_BINARY_F32(PYNAME, CNAME)                                         \
static PyObject* py_##PYNAME(PyObject *self, PyObject *args) {              \
    return _binary_f32(self, args, CNAME##_f32);                            \
}

PY_BINARY_F32(add,     vp_add)
PY_BINARY_F32(sub,     vp_sub)
PY_BINARY_F32(mul,     vp_mul)
PY_BINARY_F32(div,     vp_div)
PY_BINARY_F32(maximum, vp_maximum)
PY_BINARY_F32(minimum, vp_minimum)

/* ── Pointer-based fast-path: skip buffer protocol by accepting raw addresses ── */
/* These accept (src_ptr, dst_ptr, n) or (src1_ptr, src2_ptr, dst_ptr, n) as     */
/* Python ints (from array.buffer_info()[0]). Saves ~150ns per buffer argument.  */
#define PY_UNARY_F32_P(PYNAME, CNAME)                                        \
static PyObject* py_##PYNAME##_p(PyObject *self, PyObject *args) {           \
    Py_ssize_t sp, dp, n;                                                    \
    if (!PyArg_ParseTuple(args, "nnn", &sp, &dp, &n)) return NULL;           \
    CNAME##_kernel((const float*)sp, (float*)dp, n);                         \
    Py_RETURN_NONE;                                                           \
}

#define PY_BINARY_F32_P(PYNAME, CNAME)                                       \
static PyObject* py_##PYNAME##_p(PyObject *self, PyObject *args) {           \
    Py_ssize_t p1, p2, pd, n;                                                \
    if (!PyArg_ParseTuple(args, "nnnn", &p1, &p2, &pd, &n)) return NULL;     \
    CNAME##_f32((const float*)p1, (const float*)p2, (float*)pd, n);          \
    Py_RETURN_NONE;                                                           \
}

PY_UNARY_F32_P(neg,   vp_neg_f32)
PY_UNARY_F32_P(abs_f, vp_abs_f32)
PY_UNARY_F32_P(floor_f, vp_floor_f32)
PY_UNARY_F32_P(ceil_f,  vp_ceil_f32)
PY_UNARY_F32_P(round_f, vp_round_f32)
PY_UNARY_F32_P(sqrt,  vp_sqrt_f32)
PY_UNARY_F32_P(exp,   vp_exp_f32)
PY_UNARY_F32_P(log,   vp_log_f32)
PY_UNARY_F32_P(tanh_f, vp_tanh_f32)
PY_UNARY_F32_P(sign,  vp_sign_f32)

PY_BINARY_F32_P(add,  vp_add)
PY_BINARY_F32_P(sub,  vp_sub)
PY_BINARY_F32_P(mul,  vp_mul)
PY_BINARY_F32_P(div,  vp_div)

static PyObject* py_fill_p(PyObject *self, PyObject *args) {
    Py_ssize_t dp, n;
    float val;
    if (!PyArg_ParseTuple(args, "nfn", &dp, &val, &n)) return NULL;
    float *dst = (float*)dp;
    if (val == 0.0f) { memset(dst, 0, (size_t)n * sizeof(float)); Py_RETURN_NONE; }
    Py_ssize_t i = 0;
#if VP_AVX2
    __m256 vv = _mm256_set1_ps(val);
    for (; i <= n - 8; i += 8) _mm256_storeu_ps(dst + i, vv);
#endif
    for (; i < n; i++) dst[i] = val;
    Py_RETURN_NONE;
}

/* ── In-place add: a[i] += b[i] — avoids a temporary output buffer ────────── */
/* ── Scalar broadcast ops ─────────────────────────────────────────────────── */
typedef void (*scalar_f32_fn)(const float*, float, float*, Py_ssize_t);

static PyObject* _scalar_f32(PyObject *self, PyObject *args, scalar_f32_fn fn) {
    PyObject *a_obj, *dst_obj; float s;
    if (!PyArg_ParseTuple(args, "OfO", &a_obj, &s, &dst_obj)) return NULL;
    Py_buffer va, vd;
    if (PyObject_GetBuffer(a_obj,   &va, PyBUF_SIMPLE)           < 0) return NULL;
    if (PyObject_GetBuffer(dst_obj, &vd, PyBUF_SIMPLE|PyBUF_WRITABLE) < 0) {
        PyBuffer_Release(&va); return NULL;
    }
    if (vp_small(&vd, va.len)) { PyBuffer_Release(&va); PyBuffer_Release(&vd); return NULL; }
    Py_ssize_t n = va.len / sizeof(float);
    fn((const float*)va.buf, s, (float*)vd.buf, n);
    PyBuffer_Release(&va); PyBuffer_Release(&vd);
    Py_RETURN_NONE;
}

#define PY_SCALAR_F32(PYNAME, CNAME)                                         \
static PyObject* py_##PYNAME(PyObject *self, PyObject *args) {              \
    return _scalar_f32(self, args, CNAME##_scalar_f32);                     \
}

PY_SCALAR_F32(add_scalar,      vp_add)
PY_SCALAR_F32(sub_scalar,      vp_sub)
PY_SCALAR_F32(mul_scalar,      vp_mul)
PY_SCALAR_F32(div_scalar,      vp_div)
PY_SCALAR_F32(rdiv_scalar,     vp_rdiv)
static PyObject* py_pow_scalar(PyObject *self, PyObject *args) { return _scalar_f32(self, args, vp_pow_scalar_f32); }
PY_SCALAR_F32(clamp_min,       vp_clamp_min)
PY_SCALAR_F32(clamp_max,       vp_clamp_max)

/* ── Reductions ──────────────────────────────────────────────────────────── */
static PyObject* py_sum_f32(PyObject *self, PyObject *args) {
    PyObject *obj;
    if (!PyArg_ParseTuple(args, "O", &obj)) return NULL;
    Py_buffer v;
    if (PyObject_GetBuffer(obj, &v, PyBUF_SIMPLE) < 0) return NULL;
    float r = vp_sum_f32_kernel((const float*)v.buf, v.len / sizeof(float));
    PyBuffer_Release(&v);
    return PyFloat_FromDouble((double)r);
}

static PyObject* py_max_f32(PyObject *self, PyObject *args) {
    PyObject *obj;
    if (!PyArg_ParseTuple(args, "O", &obj)) return NULL;
    Py_buffer v;
    if (PyObject_GetBuffer(obj, &v, PyBUF_SIMPLE) < 0) return NULL;
    float r = vp_max_f32_kernel((const float*)v.buf, v.len / sizeof(float));
    PyBuffer_Release(&v);
    return PyFloat_FromDouble((double)r);
}

static PyObject* py_min_f32(PyObject *self, PyObject *args) {
    PyObject *obj;
    if (!PyArg_ParseTuple(args, "O", &obj)) return NULL;
    Py_buffer v;
    if (PyObject_GetBuffer(obj, &v, PyBUF_SIMPLE) < 0) return NULL;
    float r = vp_min_f32_kernel((const float*)v.buf, v.len / sizeof(float));
    PyBuffer_Release(&v);
    return PyFloat_FromDouble((double)r);
}

static PyObject* py_argmax_f32(PyObject *self, PyObject *args) {
    PyObject *obj;
    if (!PyArg_ParseTuple(args, "O", &obj)) return NULL;
    Py_buffer v;
    if (PyObject_GetBuffer(obj, &v, PyBUF_SIMPLE) < 0) return NULL;
    Py_ssize_t r = vp_argmax_f32_kernel((const float*)v.buf, v.len / sizeof(float));
    PyBuffer_Release(&v);
    return PyLong_FromSsize_t(r);
}

static PyObject* py_argmin_f32(PyObject *self, PyObject *args) {
    PyObject *obj;
    if (!PyArg_ParseTuple(args, "O", &obj)) return NULL;
    Py_buffer v;
    if (PyObject_GetBuffer(obj, &v, PyBUF_SIMPLE) < 0) return NULL;
    Py_ssize_t r = vp_argmin_f32_kernel((const float*)v.buf, v.len / sizeof(float));
    PyBuffer_Release(&v);
    return PyLong_FromSsize_t(r);
}

/* ── Row-broadcast binary ops (N,D) op (N,1) ────────────────────────────── */
/* ── Softmax / log-softmax ───────────────────────────────────────────────── */

/* ── GEMV: matrix × vector — AVX2 dot per row ───────────────────────────── */
/* gemv_f32(A, x, y, M, K) — y[M] = A[M,K] @ x[K] */
static PyObject* py_gemv_f32(PyObject *self, PyObject *args) {
    PyObject *a_obj, *x_obj, *y_obj; int M, K;
    if (!PyArg_ParseTuple(args, "OOOii", &a_obj, &x_obj, &y_obj, &M, &K)) return NULL;
    Py_buffer va, vx, vy;
    if (PyObject_GetBuffer(a_obj, &va, PyBUF_SIMPLE) < 0) return NULL;
    if (PyObject_GetBuffer(x_obj, &vx, PyBUF_SIMPLE) < 0) { PyBuffer_Release(&va); return NULL; }
    if (PyObject_GetBuffer(y_obj, &vy, PyBUF_SIMPLE|PyBUF_WRITABLE) < 0) {
        PyBuffer_Release(&va); PyBuffer_Release(&vx); return NULL;
    }
    const float *A = (const float*)va.buf;
    const float *x = (const float*)vx.buf;
    float *y = (float*)vy.buf;
    int m;
#ifdef _OPENMP
    VP_PRAGMA(omp parallel for schedule(static) if(M >= 64))
#endif
    for (m = 0; m < M; m++) {
        const float *row = A + (Py_ssize_t)m * K;
        float acc = 0.0f;
#if VP_AVX2
        __m256 vacc = _mm256_setzero_ps();
        int i = 0;
        for (; i + 8 <= K; i += 8) {
            __m256 va_ = _mm256_loadu_ps(row + i);
            __m256 vx_ = _mm256_loadu_ps(x + i);
            vacc = _mm256_fmadd_ps(va_, vx_, vacc);
        }
        /* horizontal sum */
        __m128 lo = _mm256_castps256_ps128(vacc);
        __m128 hi = _mm256_extractf128_ps(vacc, 1);
        lo = _mm_add_ps(lo, hi);
        lo = _mm_hadd_ps(lo, lo);
        lo = _mm_hadd_ps(lo, lo);
        acc = _mm_cvtss_f32(lo);
        for (; i < K; i++) acc += row[i] * x[i];
#else
        for (int i = 0; i < K; i++) acc += row[i] * x[i];
#endif
        y[m] = acc;
    }
    PyBuffer_Release(&va); PyBuffer_Release(&vx); PyBuffer_Release(&vy);
    Py_RETURN_NONE;
}

/* ── Matrix multiply ─────────────────────────────────────────────────────── */
/* matmul_f32(A, B, C, M, K, N) — C[M,N] = A[M,K] * B[K,N] */
static PyObject* py_matmul_f32(PyObject *self, PyObject *args) {
    PyObject *a_obj, *b_obj, *c_obj;
    int M, K, N;
    if (!PyArg_ParseTuple(args, "OOOiii", &a_obj, &b_obj, &c_obj, &M, &K, &N)) return NULL;
    Py_buffer va, vb, vc;
    if (PyObject_GetBuffer(a_obj, &va, PyBUF_SIMPLE) < 0) return NULL;
    if (PyObject_GetBuffer(b_obj, &vb, PyBUF_SIMPLE) < 0) { PyBuffer_Release(&va); return NULL; }
    if (PyObject_GetBuffer(c_obj, &vc, PyBUF_SIMPLE|PyBUF_WRITABLE) < 0) {
        PyBuffer_Release(&va); PyBuffer_Release(&vb); return NULL;
    }
    vp_matmul_f32_dispatch(
        (const float*)va.buf, (const float*)vb.buf, (float*)vc.buf, M, K, N, VP_POST_NONE);
    PyBuffer_Release(&va); PyBuffer_Release(&vb); PyBuffer_Release(&vc);
    Py_RETURN_NONE;
}

/* bmm_f32(A, B, C, batch, M, K, N) — batched matmul: C[b,M,N] = A[b,M,K] @ B[b,K,N]
 * Uses AVX2 FMA inner loop; avoids per-batch Python array copies. */
static PyObject* py_bmm_f32(PyObject *self, PyObject *args) {
    PyObject *a_obj, *b_obj, *c_obj;
    int batch, M, K, N;
    if (!PyArg_ParseTuple(args, "OOOiiii", &a_obj, &b_obj, &c_obj, &batch, &M, &K, &N)) return NULL;
    Py_buffer va, vb, vc;
    if (PyObject_GetBuffer(a_obj, &va, PyBUF_SIMPLE) < 0) return NULL;
    if (PyObject_GetBuffer(b_obj, &vb, PyBUF_SIMPLE) < 0) { PyBuffer_Release(&va); return NULL; }
    if (PyObject_GetBuffer(c_obj, &vc, PyBUF_SIMPLE|PyBUF_WRITABLE) < 0) {
        PyBuffer_Release(&va); PyBuffer_Release(&vb); return NULL;
    }
    const float *A = (const float*)va.buf;
    const float *B = (const float*)vb.buf;
    float *C = (float*)vc.buf;
    Py_ssize_t a_stride = (Py_ssize_t)M * K;
    Py_ssize_t b_stride = (Py_ssize_t)K * N;
    Py_ssize_t c_stride = (Py_ssize_t)M * N;
    for (int bi = 0; bi < batch; bi++) {
        vp_matmul_f32_dispatch(
            A + (Py_ssize_t)bi * a_stride,
            B + (Py_ssize_t)bi * b_stride,
            C + (Py_ssize_t)bi * c_stride,
            M, K, N, VP_POST_NONE);
    }
    PyBuffer_Release(&va); PyBuffer_Release(&vb); PyBuffer_Release(&vc);
    Py_RETURN_NONE;
}

/* bmm_nt_f32(A, B, C, batch, M, N, K) — C[b,i,j] = dot(A[b,i,:], B[b,j,:])
 * A is (batch, M, K) contiguous; B is (batch, N, K) contiguous (B already transposed storage).
 * This is the attention score kernel: scores = Q @ K^T without materialising K^T. */
static PyObject* py_bmm_nt_f32(PyObject *self, PyObject *args) {
    PyObject *a_obj, *b_obj, *c_obj;
    int batch, M, N, K;
    if (!PyArg_ParseTuple(args, "OOOiiii", &a_obj, &b_obj, &c_obj, &batch, &M, &N, &K)) return NULL;
    Py_buffer va, vb, vc;
    if (PyObject_GetBuffer(a_obj, &va, PyBUF_SIMPLE) < 0) return NULL;
    if (PyObject_GetBuffer(b_obj, &vb, PyBUF_SIMPLE) < 0) { PyBuffer_Release(&va); return NULL; }
    if (PyObject_GetBuffer(c_obj, &vc, PyBUF_SIMPLE|PyBUF_WRITABLE) < 0) {
        PyBuffer_Release(&va); PyBuffer_Release(&vb); return NULL;
    }
    const float *A = (const float*)va.buf;
    const float *B = (const float*)vb.buf;
    float *C = (float*)vc.buf;
    Py_ssize_t a_stride = (Py_ssize_t)M * K;  /* per batch */
    Py_ssize_t b_stride = (Py_ssize_t)N * K;
    Py_ssize_t c_stride = (Py_ssize_t)M * N;
    for (int bi = 0; bi < batch; bi++) {
        const float *Ai = A + (Py_ssize_t)bi * a_stride;
        const float *Bi = B + (Py_ssize_t)bi * b_stride;
        float *Ci = C + (Py_ssize_t)bi * c_stride;
        for (int i = 0; i < M; i++) {
            const float *ai = Ai + (Py_ssize_t)i * K;
            for (int j = 0; j < N; j++) {
                const float *bj = Bi + (Py_ssize_t)j * K;  /* B[b,j,:] */
                float acc = 0.0f;
                int k = 0;
#if VP_AVX2
                __m256 vsum = _mm256_setzero_ps();
                for (; k <= K - 8; k += 8)
                    vsum = _mm256_fmadd_ps(_mm256_loadu_ps(ai + k),
                                           _mm256_loadu_ps(bj + k), vsum);
                /* horizontal add */
                __m128 lo = _mm256_castps256_ps128(vsum);
                __m128 hi = _mm256_extractf128_ps(vsum, 1);
                lo = _mm_add_ps(lo, hi);
                lo = _mm_hadd_ps(lo, lo);
                lo = _mm_hadd_ps(lo, lo);
                acc = _mm_cvtss_f32(lo);
#endif
                for (; k < K; k++) acc += ai[k] * bj[k];
                Ci[(Py_ssize_t)i * N + j] = acc;
            }
        }
    }
    PyBuffer_Release(&va); PyBuffer_Release(&vb); PyBuffer_Release(&vc);
    Py_RETURN_NONE;
}

/* matmul_act_f32(A, B, C, M, K, N, post_op) — fused GEMM + activation epilogue */
static PyObject* py_matmul_act_f32(PyObject *self, PyObject *args) {
    PyObject *a_obj, *b_obj, *c_obj;
    int M, K, N, post_op;
    if (!PyArg_ParseTuple(args, "OOOiiii", &a_obj, &b_obj, &c_obj, &M, &K, &N, &post_op)) return NULL;
    Py_buffer va, vb, vc;
    if (PyObject_GetBuffer(a_obj, &va, PyBUF_SIMPLE) < 0) return NULL;
    if (PyObject_GetBuffer(b_obj, &vb, PyBUF_SIMPLE) < 0) { PyBuffer_Release(&va); return NULL; }
    if (PyObject_GetBuffer(c_obj, &vc, PyBUF_SIMPLE|PyBUF_WRITABLE) < 0) {
        PyBuffer_Release(&va); PyBuffer_Release(&vb); return NULL;
    }
    vp_matmul_f32_dispatch(
        (const float*)va.buf, (const float*)vb.buf, (float*)vc.buf, M, K, N, post_op);
    PyBuffer_Release(&va); PyBuffer_Release(&vb); PyBuffer_Release(&vc);
    Py_RETURN_NONE;
}

/* ═══════════════════════════════════════════════════════════════════════════
 *  Flash Attention v2 — O(N) memory, tiled softmax, AVX2-vectorised
 *
 *  Forward:  O = FlashAttn(Q, K, V)   scale = 1/sqrt(d)
 *  Backward: dQ, dK, dV from dO, Q, K, V, O, L (logsumexp)
 *
 *  All inputs float32, row-major:
 *    Q,K,V,O : (N, d)   — single attention head
 *    L       : (N,)     — saved logsumexp for backward
 *    dO      : (N, d)   — upstream gradient
 *    dQ,dK,dV: (N, d)   — output gradients
 *
 *  Tile sizes (tuned for 256KB L2 working set):
 *    Br = 64 rows of Q  (query tile)
 *    Bc = 64 rows of K  (key tile)
 * ══════════════════════════════════════════════════════════════════════════*/

#define FA_BR 64
#define FA_BC 64
#define FA_NEG_INF (-1e38f)

/*
 * vp_flash_attn_fwd_f32
 *
 * Implements Algorithm 2 from FlashAttention-2 (Tri Dao, 2023).
 * O(N) HBM memory — only tiles of size Br×d and Bc×d are live at once.
 *
 * Q,K,V: (N, d) input matrices
 * O    : (N, d) output
 * L    : (N,)   logsumexp — needed for backward
 * N    : sequence length
 * d    : head dimension
 * scale: 1/sqrt(d)  (passed in to avoid recompute)
 */
/* ── Python bindings for Flash Attention ── */

#undef FA_REL

/* ══════════════════════════════════════════════════════════════════════════
 * im2col / col2im  — convolution ↔ GEMM format conversion
 *
 * im2col: input (N,C,H,W) → col (N*H_out*W_out, C*Kh*Kw)
 *   Each row of col is one receptive field patch, in C×Kh×Kw order.
 *   Zero-pads for out-of-bounds positions (instead of explicit padding).
 *
 * col2im: col → input_grad (N,C,H,W)   (accumulates, caller zeros first)
 * ══════════════════════════════════════════════════════════════════════════ */
static void vp_im2col_f32(
    const float* VP_RESTRICT input,
    float*       VP_RESTRICT col,
    int N, int C, int H, int W,
    int Kh, int Kw, int Sh, int Sw, int Ph, int Pw)
{
    int H_out = (H + 2*Ph - Kh) / Sh + 1;
    int W_out = (W + 2*Pw - Kw) / Sw + 1;
    int col_w = C * Kh * Kw;
    for (int n = 0; n < N; n++) {
        const float* inp_n = input + (Py_ssize_t)n * C * H * W;
        for (int oh = 0; oh < H_out; oh++) {
            for (int ow = 0; ow < W_out; ow++) {
                float* col_row = col + ((Py_ssize_t)(n * H_out + oh) * W_out + ow) * col_w;
                for (int c = 0; c < C; c++) {
                    const float* inp_c = inp_n + (Py_ssize_t)c * H * W;
                    for (int kh = 0; kh < Kh; kh++) {
                        int ih = oh * Sh - Ph + kh;
                        for (int kw = 0; kw < Kw; kw++) {
                            int iw = ow * Sw - Pw + kw;
                            int idx = (c * Kh + kh) * Kw + kw;
                            col_row[idx] = (ih >= 0 && ih < H && iw >= 0 && iw < W)
                                           ? inp_c[ih * W + iw]
                                           : 0.0f;
                        }
                    }
                }
            }
        }
    }
}

/* Python bindings for im2col / col2im */
static PyObject* py_im2col_f32(PyObject *self, PyObject *args) {
    PyObject *inp_obj, *col_obj;
    int N, C, H, W, Kh, Kw, Sh, Sw, Ph, Pw;
    if (!PyArg_ParseTuple(args, "OOiiiiiiiiii",
                          &inp_obj, &col_obj, &N, &C, &H, &W,
                          &Kh, &Kw, &Sh, &Sw, &Ph, &Pw)) return NULL;
    Py_buffer vi, vc;
    if (PyObject_GetBuffer(inp_obj, &vi, PyBUF_SIMPLE) < 0) return NULL;
    if (PyObject_GetBuffer(col_obj, &vc, PyBUF_SIMPLE|PyBUF_WRITABLE) < 0) {
        PyBuffer_Release(&vi); return NULL;
    }
    vp_im2col_f32((const float*)vi.buf, (float*)vc.buf,
                  N, C, H, W, Kh, Kw, Sh, Sw, Ph, Pw);
    PyBuffer_Release(&vi); PyBuffer_Release(&vc);
    Py_RETURN_NONE;
}

/* ── BF16 GEMM: C[M,N] = A_bf16[M,K] @ B_bf16[K,N], accumulate in FP32 ──
 * BF16 = float32 with low 16 mantissa bits zeroed. Convert: (uint16) << 16.
 * No AVX-512 BF16 needed — works on any AVX2 processor.                     */
static VP_INLINE float _bf16_to_f32(uint16_t x) {
    uint32_t bits = (uint32_t)x << 16;
    float f; memcpy(&f, &bits, 4); return f;
}

static void vp_gemm_bf16_f32(
    const uint16_t* A_bf16,  /* (M, K) BF16 row-major */
    const uint16_t* B_bf16,  /* (K, N) BF16 row-major */
    float*          C,       /* (M, N) FP32 output, zeroed by caller */
    int M, int K, int N)
{
    /* Convert both inputs to FP32 then delegate to the AVX2 blocked GEMM.
     * This gets the full tiled+packed GEMM performance automatically.        */
    float* Af32 = (float*)malloc((size_t)M * K * sizeof(float));
    float* Bf32 = (float*)malloc((size_t)K * N * sizeof(float));
    if (!Af32 || !Bf32) { free(Af32); free(Bf32); return; }
    for (Py_ssize_t i = 0; i < (Py_ssize_t)M * K; i++) Af32[i] = _bf16_to_f32(A_bf16[i]);
    for (Py_ssize_t i = 0; i < (Py_ssize_t)K * N; i++) Bf32[i] = _bf16_to_f32(B_bf16[i]);
    vp_matmul_f32_dispatch(Af32, Bf32, C, M, K, N, VP_POST_NONE);
    free(Af32); free(Bf32);
}

static PyObject* py_gemm_bf16_f32(PyObject *self, PyObject *args) {
    PyObject *a_obj, *b_obj, *c_obj;
    int M, K, N;
    if (!PyArg_ParseTuple(args, "OOOiii", &a_obj, &b_obj, &c_obj, &M, &K, &N)) return NULL;
    Py_buffer va, vb, vc;
    if (PyObject_GetBuffer(a_obj, &va, PyBUF_SIMPLE) < 0) return NULL;
    if (PyObject_GetBuffer(b_obj, &vb, PyBUF_SIMPLE) < 0) { PyBuffer_Release(&va); return NULL; }
    if (PyObject_GetBuffer(c_obj, &vc, PyBUF_SIMPLE|PyBUF_WRITABLE) < 0) {
        PyBuffer_Release(&va); PyBuffer_Release(&vb); return NULL;
    }
    vp_gemm_bf16_f32((const uint16_t*)va.buf, (const uint16_t*)vb.buf,
                     (float*)vc.buf, M, K, N);
    PyBuffer_Release(&va); PyBuffer_Release(&vb); PyBuffer_Release(&vc);
    Py_RETURN_NONE;
}

/* Python wrappers for new unary kernels */
#define UNARY_KERNEL_PY(name, kern) \
static PyObject* py_##name(PyObject *self, PyObject *args) { \
    PyObject *s_obj, *d_obj; \
    if (!PyArg_ParseTuple(args, "OO", &s_obj, &d_obj)) return NULL; \
    Py_buffer vs, vd; \
    if (PyObject_GetBuffer(s_obj, &vs, PyBUF_SIMPLE) < 0) return NULL; \
    if (PyObject_GetBuffer(d_obj, &vd, PyBUF_SIMPLE|PyBUF_WRITABLE) < 0) { PyBuffer_Release(&vs); return NULL; } \
    if (vp_small(&vd, vs.len)) { PyBuffer_Release(&vs); PyBuffer_Release(&vd); return NULL; } \
    kern((const float*)vs.buf, (float*)vd.buf, vs.len / sizeof(float)); \
    PyBuffer_Release(&vs); PyBuffer_Release(&vd); Py_RETURN_NONE; }

UNARY_KERNEL_PY(sin_f32,  vp_sin_f32_kernel)
UNARY_KERNEL_PY(cos_f32,  vp_cos_f32_kernel)

/* Python wrappers for backward kernels (go, inp_or_out, gi) */
#define BWD_KERNEL_PY(name, kern) \
static PyObject* py_##name(PyObject *self, PyObject *args) { \
    PyObject *go_obj, *io_obj, *gi_obj; \
    if (!PyArg_ParseTuple(args, "OOO", &go_obj, &io_obj, &gi_obj)) return NULL; \
    Py_buffer vgo, vio, vgi; \
    if (PyObject_GetBuffer(go_obj, &vgo, PyBUF_SIMPLE) < 0) return NULL; \
    if (PyObject_GetBuffer(io_obj, &vio, PyBUF_SIMPLE) < 0) { PyBuffer_Release(&vgo); return NULL; } \
    if (PyObject_GetBuffer(gi_obj, &vgi, PyBUF_SIMPLE|PyBUF_WRITABLE) < 0) { PyBuffer_Release(&vgo); PyBuffer_Release(&vio); return NULL; } \
    if (vp_small(&vio, vgo.len) || vp_small(&vgi, vgo.len)) { PyBuffer_Release(&vgo); PyBuffer_Release(&vio); PyBuffer_Release(&vgi); return NULL; } \
    kern((const float*)vgo.buf, (const float*)vio.buf, (float*)vgi.buf, vgo.len / sizeof(float)); \
    PyBuffer_Release(&vgo); PyBuffer_Release(&vio); PyBuffer_Release(&vgi); Py_RETURN_NONE; }

BWD_KERNEL_PY(exp_backward_f32,  vp_exp_backward_f32_kernel)
BWD_KERNEL_PY(log_backward_f32,  vp_log_backward_f32_kernel)
BWD_KERNEL_PY(sqrt_backward_f32, vp_sqrt_backward_f32_kernel)
BWD_KERNEL_PY(sin_backward_f32,  vp_sin_backward_f32_kernel)
BWD_KERNEL_PY(cos_backward_f32,  vp_cos_backward_f32_kernel)

/* ── dot product — 4-way unrolled FMA float32 ───────────────────────────── */
static PyObject* py_dot_f32(PyObject *self, PyObject *args) {
    PyObject *a_obj, *b_obj;
    if (!PyArg_ParseTuple(args, "OO", &a_obj, &b_obj)) return NULL;
    Py_buffer va, vb;
    if (PyObject_GetBuffer(a_obj, &va, PyBUF_SIMPLE) < 0) return NULL;
    if (PyObject_GetBuffer(b_obj, &vb, PyBUF_SIMPLE) < 0) { PyBuffer_Release(&va); return NULL; }
    Py_ssize_t n = va.len / sizeof(float);
    const float *a = (const float*)va.buf;
    const float *b = (const float*)vb.buf;
    float acc_f = 0.0f;
    Py_ssize_t i = 0;
#if VP_AVX2
    if (n >= 64) {
        __m256 v0 = _mm256_setzero_ps(), v1 = _mm256_setzero_ps();
        __m256 v2 = _mm256_setzero_ps(), v3 = _mm256_setzero_ps();
        __m256 v4 = _mm256_setzero_ps(), v5 = _mm256_setzero_ps();
        __m256 v6 = _mm256_setzero_ps(), v7 = _mm256_setzero_ps();
        /* 8-way unrolled FMA with software prefetch: 64 floats/iter, hides L2/L3 latency */
        for (; i <= n - 64; i += 64) {
            _mm_prefetch((const char*)(a + i + 128), _MM_HINT_T0);
            _mm_prefetch((const char*)(b + i + 128), _MM_HINT_T0);
            v0 = _mm256_fmadd_ps(_mm256_loadu_ps(a+i),    _mm256_loadu_ps(b+i),    v0);
            v1 = _mm256_fmadd_ps(_mm256_loadu_ps(a+i+8),  _mm256_loadu_ps(b+i+8),  v1);
            v2 = _mm256_fmadd_ps(_mm256_loadu_ps(a+i+16), _mm256_loadu_ps(b+i+16), v2);
            v3 = _mm256_fmadd_ps(_mm256_loadu_ps(a+i+24), _mm256_loadu_ps(b+i+24), v3);
            v4 = _mm256_fmadd_ps(_mm256_loadu_ps(a+i+32), _mm256_loadu_ps(b+i+32), v4);
            v5 = _mm256_fmadd_ps(_mm256_loadu_ps(a+i+40), _mm256_loadu_ps(b+i+40), v5);
            v6 = _mm256_fmadd_ps(_mm256_loadu_ps(a+i+48), _mm256_loadu_ps(b+i+48), v6);
            v7 = _mm256_fmadd_ps(_mm256_loadu_ps(a+i+56), _mm256_loadu_ps(b+i+56), v7);
        }
        v0 = _mm256_add_ps(v0, v4); v1 = _mm256_add_ps(v1, v5);
        v2 = _mm256_add_ps(v2, v6); v3 = _mm256_add_ps(v3, v7);
        /* 4-way tail */
        for (; i <= n - 32; i += 32) {
            v0 = _mm256_fmadd_ps(_mm256_loadu_ps(a+i),    _mm256_loadu_ps(b+i),    v0);
            v1 = _mm256_fmadd_ps(_mm256_loadu_ps(a+i+8),  _mm256_loadu_ps(b+i+8),  v1);
            v2 = _mm256_fmadd_ps(_mm256_loadu_ps(a+i+16), _mm256_loadu_ps(b+i+16), v2);
            v3 = _mm256_fmadd_ps(_mm256_loadu_ps(a+i+24), _mm256_loadu_ps(b+i+24), v3);
        }
        /* 8-element tail */
        for (; i <= n - 8; i += 8)
            v0 = _mm256_fmadd_ps(_mm256_loadu_ps(a+i), _mm256_loadu_ps(b+i), v0);
        /* horizontal sum */
        __m256 vm = _mm256_add_ps(_mm256_add_ps(v0, v1), _mm256_add_ps(v2, v3));
        __m128 lo = _mm256_castps256_ps128(vm), hi = _mm256_extractf128_ps(vm, 1);
        lo = _mm_add_ps(lo, hi); lo = _mm_hadd_ps(lo, lo); lo = _mm_hadd_ps(lo, lo);
        acc_f = _mm_cvtss_f32(lo);
    } else if (n >= 32) {
        __m256 v0 = _mm256_setzero_ps(), v1 = _mm256_setzero_ps();
        __m256 v2 = _mm256_setzero_ps(), v3 = _mm256_setzero_ps();
        for (; i <= n - 32; i += 32) {
            v0 = _mm256_fmadd_ps(_mm256_loadu_ps(a+i),    _mm256_loadu_ps(b+i),    v0);
            v1 = _mm256_fmadd_ps(_mm256_loadu_ps(a+i+8),  _mm256_loadu_ps(b+i+8),  v1);
            v2 = _mm256_fmadd_ps(_mm256_loadu_ps(a+i+16), _mm256_loadu_ps(b+i+16), v2);
            v3 = _mm256_fmadd_ps(_mm256_loadu_ps(a+i+24), _mm256_loadu_ps(b+i+24), v3);
        }
        for (; i <= n - 8; i += 8)
            v0 = _mm256_fmadd_ps(_mm256_loadu_ps(a+i), _mm256_loadu_ps(b+i), v0);
        __m256 vm = _mm256_add_ps(_mm256_add_ps(v0, v1), _mm256_add_ps(v2, v3));
        __m128 lo = _mm256_castps256_ps128(vm), hi = _mm256_extractf128_ps(vm, 1);
        lo = _mm_add_ps(lo, hi); lo = _mm_hadd_ps(lo, lo); lo = _mm_hadd_ps(lo, lo);
        acc_f = _mm_cvtss_f32(lo);
    }
#endif
    for (; i < n; i++) acc_f += a[i] * b[i];
    PyBuffer_Release(&va); PyBuffer_Release(&vb);
    return PyFloat_FromDouble((double)acc_f);
}

/* ── MSE: single-pass sum((pred-target)^2) / N — AVX2 ─────────────────── */
static PyObject* py_mse_f32(PyObject *self, PyObject *args) {
    PyObject *p_obj, *t_obj; int n;
    if (!PyArg_ParseTuple(args, "OOi", &p_obj, &t_obj, &n)) return NULL;
    Py_buffer vp, vt;
    if (PyObject_GetBuffer(p_obj, &vp, PyBUF_SIMPLE) < 0) return NULL;
    if (PyObject_GetBuffer(t_obj, &vt, PyBUF_SIMPLE) < 0) { PyBuffer_Release(&vp); return NULL; }
    const float* p = (const float*)vp.buf;
    const float* t = (const float*)vt.buf;
    double acc = 0.0;
#ifdef __AVX2__
    __m256 vacc = _mm256_setzero_ps();
    int i = 0;
    for (; i <= n - 8; i += 8) {
        __m256 d = _mm256_sub_ps(_mm256_loadu_ps(p+i), _mm256_loadu_ps(t+i));
        vacc = _mm256_fmadd_ps(d, d, vacc);
    }
    float tmp[8]; _mm256_storeu_ps(tmp, vacc);
    for (int k = 0; k < 8; k++) acc += tmp[k];
    for (; i < n; i++) { float d = p[i]-t[i]; acc += d*d; }
#else
    for (int i = 0; i < n; i++) { float d = p[i]-t[i]; acc += d*d; }
#endif
    PyBuffer_Release(&vp); PyBuffer_Release(&vt);
    return PyFloat_FromDouble(acc / n);
}

/* ── MAE: single-pass sum(|pred-target|) / N — AVX2 ─────────────────────── */
static PyObject* py_mae_f32(PyObject *self, PyObject *args) {
    PyObject *p_obj, *t_obj; int n;
    if (!PyArg_ParseTuple(args, "OOi", &p_obj, &t_obj, &n)) return NULL;
    Py_buffer vp, vt;
    if (PyObject_GetBuffer(p_obj, &vp, PyBUF_SIMPLE) < 0) return NULL;
    if (PyObject_GetBuffer(t_obj, &vt, PyBUF_SIMPLE) < 0) { PyBuffer_Release(&vp); return NULL; }
    const float* p = (const float*)vp.buf;
    const float* t = (const float*)vt.buf;
    double acc = 0.0;
#ifdef __AVX2__
    __m256 vacc = _mm256_setzero_ps();
    __m256 sign_mask = _mm256_set1_ps(-0.0f);  /* used for abs via andnot */
    int i = 0;
    for (; i <= n - 8; i += 8) {
        __m256 d = _mm256_sub_ps(_mm256_loadu_ps(p+i), _mm256_loadu_ps(t+i));
        vacc = _mm256_add_ps(vacc, _mm256_andnot_ps(sign_mask, d));  /* abs(d) */
    }
    float tmp[8]; _mm256_storeu_ps(tmp, vacc);
    for (int k = 0; k < 8; k++) acc += tmp[k];
    for (; i < n; i++) acc += fabsf(p[i]-t[i]);
#else
    for (int i = 0; i < n; i++) acc += fabsf(p[i]-t[i]);
#endif
    PyBuffer_Release(&vp); PyBuffer_Release(&vt);
    return PyFloat_FromDouble(acc / n);
}

/* ── L2 norm: single-pass sum-of-squares + sqrt — 4-accumulator AVX2 ────── */
static PyObject* py_norm_f32(PyObject *self, PyObject *args) {
    PyObject *obj;
    if (!PyArg_ParseTuple(args, "O", &obj)) return NULL;
    Py_buffer v;
    if (PyObject_GetBuffer(obj, &v, PyBUF_SIMPLE) < 0) return NULL;
    const float *src = (const float*)v.buf;
    Py_ssize_t n = v.len / sizeof(float);
    double acc = vpo_reduce(src, n, 1, 0);
    PyBuffer_Release(&v);
    return PyFloat_FromDouble(sqrt(acc));
}

/* ── Cooley-Tukey DIT FFT — precomputed float twiddle factors ───────────── */
#define VP_FFT_MAX_N 65536
/* Full-n twiddle table: radix-4 needs indices up to 3n/4; radix-2 uses 0..n/2-1.
 * Size = VP_FFT_MAX_N to cover all needs without wraparound logic. */
static float  _vp_tw_re[VP_FFT_MAX_N];
static float  _vp_tw_im[VP_FFT_MAX_N];
static int    _vp_tw_n = 0;
/* Secondary twiddle table for rfft reconstruction (full-N twiddles) */
static float  _vp_rfft_tw_re[VP_FFT_MAX_N / 2];
static float  _vp_rfft_tw_im[VP_FFT_MAX_N / 2];
static int    _vp_rfft_tw_n = 0;
/* Static scratch buffers: avoids malloc/free on every rfft call (GIL held) */
static float  _vp_fft_re_scratch[VP_FFT_MAX_N];
static float  _vp_fft_im_scratch[VP_FFT_MAX_N];

static void vp_fft_ensure_twiddles(int n) {
    if (_vp_tw_n == n) return;
    /* Precompute twiddle table: tw[k] = exp(-2πi k / n) for k=0..n-1.
     * Full n entries so radix-4 can access indices up to 3n/4 without wraparound. */
    double inv_n = -2.0 * 3.14159265358979323846 / n;
    for (int k = 0; k < n; k++) {
        _vp_tw_re[k] = (float)cos(inv_n * k);
        _vp_tw_im[k] = (float)sin(inv_n * k);
    }
    _vp_tw_n = n;
}

static void vp_fft_dit(float *VP_RESTRICT re, float *VP_RESTRICT im, int n, int inverse);

/* ── Radix-4 DIT FFT — for n = 4^k, n >= 16 ─────────────────────────────
 * Uses base-4 digit reversal instead of bit-reversal.
 * Each stage processes 4 elements per butterfly vs 2 for radix-2,
 * halving the number of memory passes (7 vs 14 for n=16384).
 * Twiddle table must be initialized to n entries before calling.          */
#define VP_R4_MAX_Q 16384  /* max q = n/4 for n=65536 */
static float _r4_tw1r[VP_R4_MAX_Q], _r4_tw1i[VP_R4_MAX_Q];
static float _r4_tw2r[VP_R4_MAX_Q], _r4_tw2i[VP_R4_MAX_Q];
static float _r4_tw3r[VP_R4_MAX_Q], _r4_tw3i[VP_R4_MAX_Q];

/* tw_n: effective twiddle table size for step = tw_n/len. Usually tw_n==n but can be 2n
 * for mixed-radix sub-FFTs that reuse a parent's larger twiddle table (W_n^{2k} = W_{n/2}^k).
 * skip_norm: if 1, skip the inverse 1/n scaling (caller will normalize instead). */
static void vp_fft_dit_r4_tw(float *VP_RESTRICT re, float *VP_RESTRICT im,
                              int n, int tw_n, int inverse, int skip_norm);

  /* forward decl */

static void vp_fft_dit_r4(float *VP_RESTRICT re, float *VP_RESTRICT im, int n, int inverse) {
    vp_fft_dit_r4_tw(re, im, n, n, inverse, 0);
}

static void vp_fft_dit_r4_tw(float *VP_RESTRICT re, float *VP_RESTRICT im,
                              int n, int tw_n, int inverse, int skip_norm) {
    /* Base-4 digit reversal permutation:
     * j counts in base-4-digit-reversed order by incrementing the MSB digit first */
    {
        int j = 0;
        for (int i = 1; i < n; i++) {
            int m = n >> 2;
            while (j >= 3 * m) { j -= 3 * m; m >>= 2; }
            j += m;
            if (i < j) {
                float tr = re[i]; re[i] = re[j]; re[j] = tr;
                float ti = im[i]; im[i] = im[j]; im[j] = ti;
            }
        }
    }

    /* Stage 1: len=4, all twiddles = 1, pure radix-4 butterfly */
    {
        float jsign = inverse ? 1.0f : -1.0f;
        for (int i = 0; i < n; i += 4) {
            float a0r = re[i], a0i = im[i];
            float a1r = re[i+1], a1i = im[i+1];
            float a2r = re[i+2], a2i = im[i+2];
            float a3r = re[i+3], a3i = im[i+3];
            float pr = a0r + a2r, pi = a0i + a2i;
            float qr = a0r - a2r, qi = a0i - a2i;
            float rr = a1r + a3r, ri = a1i + a3i;
            float dfr = a1r - a3r, dfi = a1i - a3i;
            /* Y1 = q - j*(b-d) fwd, q + j*(b-d) inv: s_r = ∓dfi, s_i = ±dfr */
            float sr = -jsign * dfi, si = jsign * dfr;
            re[i]   = pr + rr; im[i]   = pi + ri;
            re[i+1] = qr + sr; im[i+1] = qi + si;
            re[i+2] = pr - rr; im[i+2] = pi - ri;
            re[i+3] = qr - sr; im[i+3] = qi - si;
        }
    }
    if (n == 4) return;

    /* Stages len=16, 64, 256, ..., n: radix-4 with pre-staged twiddles */
    for (int len = 16; len <= n; len <<= 2) {
        int q    = len >> 2;    /* quarter of len */
        int step = tw_n / len;  /* twiddle stride; tw_n==n normally, ==2n for mixed-radix sub-FFTs */

        /* Pre-stage only W1 into contiguous buffers; W2=W1^2 and W3=W1*W2 computed inline.
         * This halves staging work and reduces buffer footprint so large stages fit in L1. */
        int stage_q = (q <= VP_R4_MAX_Q) ? q : VP_R4_MAX_Q;
        for (int k = 0; k < stage_q; k++) {
            int j1 = k * step;
            _r4_tw1r[k] = _vp_tw_re[j1];
            _r4_tw1i[k] = inverse ? -_vp_tw_im[j1] : _vp_tw_im[j1];
        }

        for (int outer = 0; outer < n; outer += len) {
            /* Process in chunks of VP_R4_MAX_Q if q > VP_R4_MAX_Q */
            for (int chunk = 0; chunk < q; chunk += VP_R4_MAX_Q) {
                int chunk_sz = q - chunk;
                if (chunk_sz > VP_R4_MAX_Q) chunk_sz = VP_R4_MAX_Q;

                /* Re-stage twiddles for this chunk (only if chunking is needed) */
                if (chunk > 0) {
                    for (int k = 0; k < chunk_sz; k++) {
                        int j1 = (chunk + k) * step;
                        _r4_tw1r[k] = _vp_tw_re[j1];
                        _r4_tw1i[k] = inverse ? -_vp_tw_im[j1] : _vp_tw_im[j1];
                    }
                }

                float *VP_RESTRICT r0 = re + outer + chunk;
                float *VP_RESTRICT i0 = im + outer + chunk;
                float *VP_RESTRICT r1 = re + outer + chunk + q;
                float *VP_RESTRICT i1 = im + outer + chunk + q;
                float *VP_RESTRICT r2 = re + outer + chunk + 2*q;
                float *VP_RESTRICT i2 = im + outer + chunk + 2*q;
                float *VP_RESTRICT r3 = re + outer + chunk + 3*q;
                float *VP_RESTRICT i3 = im + outer + chunk + 3*q;

                int k = 0;
#if VP_AVX2
                if (chunk_sz >= 8) {
                    __m256 vj = _mm256_set1_ps(inverse ? 1.0f : -1.0f);
                    __m256 vj_neg = _mm256_xor_ps(vj, _mm256_set1_ps(-0.0f));
                    for (; k <= chunk_sz - 8; k += 8) {
                        __m256 vW1r = _mm256_loadu_ps(_r4_tw1r + k);
                        __m256 vW1i = _mm256_loadu_ps(_r4_tw1i + k);
                        /* W2 = W1^2 = (W1r^2-W1i^2) + j*(2*W1r*W1i); W3 = W1*W2 */
                        __m256 vW2r = _mm256_fmsub_ps(vW1r, vW1r, _mm256_mul_ps(vW1i, vW1i));
                        __m256 vW2i = _mm256_fmadd_ps(vW1r, vW1i, _mm256_mul_ps(vW1i, vW1r));
                        __m256 vW3r = _mm256_fmsub_ps(vW1r, vW2r, _mm256_mul_ps(vW1i, vW2i));
                        __m256 vW3i = _mm256_fmadd_ps(vW1r, vW2i, _mm256_mul_ps(vW1i, vW2r));
                        __m256 vA0r = _mm256_loadu_ps(r0+k); __m256 vA0i = _mm256_loadu_ps(i0+k);
                        __m256 vA1r = _mm256_loadu_ps(r1+k); __m256 vA1i = _mm256_loadu_ps(i1+k);
                        __m256 vA2r = _mm256_loadu_ps(r2+k); __m256 vA2i = _mm256_loadu_ps(i2+k);
                        __m256 vA3r = _mm256_loadu_ps(r3+k); __m256 vA3i = _mm256_loadu_ps(i3+k);
                        /* b = W1*A1, c = W2*A2, d = W3*A3 */
                        __m256 vbr = _mm256_fmsub_ps(vW1r, vA1r, _mm256_mul_ps(vW1i, vA1i));
                        __m256 vbi = _mm256_fmadd_ps(vW1r, vA1i, _mm256_mul_ps(vW1i, vA1r));
                        __m256 vcr = _mm256_fmsub_ps(vW2r, vA2r, _mm256_mul_ps(vW2i, vA2i));
                        __m256 vci = _mm256_fmadd_ps(vW2r, vA2i, _mm256_mul_ps(vW2i, vA2r));
                        __m256 vdr = _mm256_fmsub_ps(vW3r, vA3r, _mm256_mul_ps(vW3i, vA3i));
                        __m256 vdi = _mm256_fmadd_ps(vW3r, vA3i, _mm256_mul_ps(vW3i, vA3r));
                        /* Butterfly: p=A0+c, q=A0-c, r=b+d, s=jsign*(dfi,-dfr) */
                        __m256 vpr = _mm256_add_ps(vA0r, vcr); __m256 vpi = _mm256_add_ps(vA0i, vci);
                        __m256 vqr = _mm256_sub_ps(vA0r, vcr); __m256 vqi = _mm256_sub_ps(vA0i, vci);
                        __m256 vrr = _mm256_add_ps(vbr, vdr);  __m256 vri = _mm256_add_ps(vbi, vdi);
                        __m256 vdfr = _mm256_sub_ps(vbr, vdr); __m256 vdfi = _mm256_sub_ps(vbi, vdi);
                        __m256 vsr = _mm256_mul_ps(vj_neg, vdfi);  /* -jsign * dfi */
                        __m256 vsi = _mm256_mul_ps(vj,     vdfr);  /* +jsign * dfr */
                        _mm256_storeu_ps(r0+k, _mm256_add_ps(vpr, vrr));
                        _mm256_storeu_ps(i0+k, _mm256_add_ps(vpi, vri));
                        _mm256_storeu_ps(r1+k, _mm256_add_ps(vqr, vsr));
                        _mm256_storeu_ps(i1+k, _mm256_add_ps(vqi, vsi));
                        _mm256_storeu_ps(r2+k, _mm256_sub_ps(vpr, vrr));
                        _mm256_storeu_ps(i2+k, _mm256_sub_ps(vpi, vri));
                        _mm256_storeu_ps(r3+k, _mm256_sub_ps(vqr, vsr));
                        _mm256_storeu_ps(i3+k, _mm256_sub_ps(vqi, vsi));
                    }
                }
#endif
                /* Scalar fallback */
                float jsign = inverse ? 1.0f : -1.0f;
                for (; k < chunk_sz; k++) {
                    float W1r=_r4_tw1r[k], W1i=_r4_tw1i[k];
                    float W2r=W1r*W1r-W1i*W1i, W2i=W1r*W1i+W1i*W1r;
                    float W3r=W1r*W2r-W1i*W2i, W3i=W1r*W2i+W1i*W2r;
                    float A0r=r0[k], A0i=i0[k], A1r=r1[k], A1i=i1[k];
                    float A2r=r2[k], A2i=i2[k], A3r=r3[k], A3i=i3[k];
                    float br=W1r*A1r-W1i*A1i, bi=W1r*A1i+W1i*A1r;
                    float cr=W2r*A2r-W2i*A2i, ci=W2r*A2i+W2i*A2r;
                    float dr=W3r*A3r-W3i*A3i, di=W3r*A3i+W3i*A3r;
                    float pr=A0r+cr, pi=A0i+ci, qr=A0r-cr, qi=A0i-ci;
                    float rr=br+dr, ri=bi+di, dfr=br-dr, dfi=bi-di;
                    float sr=-jsign*dfi, si=jsign*dfr;
                    r0[k]=pr+rr; i0[k]=pi+ri;
                    r1[k]=qr+sr; i1[k]=qi+si;
                    r2[k]=pr-rr; i2[k]=pi-ri;
                    r3[k]=qr-sr; i3[k]=qi-si;
                }
            }
        }
    }
    /* Inverse: scale by 1/n (skipped for mixed-radix sub-FFTs where caller normalizes) */
    if (inverse && !skip_norm) {
        float inv_n = 1.0f / n;
        for (int i = 0; i < n; i++) { re[i] *= inv_n; im[i] *= inv_n; }
    }
}

/* Mixed-radix FFT for n = 2 * 4^k (like 8192, 32768):
 * 1 radix-2 DIF first stage + 2 independent radix-4 DIT sub-FFTs.
 * Reduces effective stages from 2k+1 (radix-2) to k+1 (mixed), saving ~40% cache traffic.
 * Caller must set vp_fft_ensure_twiddles(n) before calling. */
static void vp_fft_dit_mixed_r4(float *VP_RESTRICT re, float *VP_RESTRICT im, int n, int inverse) {
    int m = n / 2;  /* m = 4^k, power of 4 */
    int k;

    if (!inverse) {
        /* FORWARD: radix-2 DIF first stage, then DIT sub-FFTs.
         * E[j]=x[j]+x[j+m],  O[j]=(x[j]-x[j+m])*W_n^j  */
#if VP_AVX2
        for (k = 0; k <= m - 8; k += 8) {
            __m256 vxr = _mm256_loadu_ps(re + k);
            __m256 vxi = _mm256_loadu_ps(im + k);
            __m256 vyr = _mm256_loadu_ps(re + k + m);
            __m256 vyi = _mm256_loadu_ps(im + k + m);
            __m256 ver = _mm256_add_ps(vxr, vyr);
            __m256 vei = _mm256_add_ps(vxi, vyi);
            __m256 vdr = _mm256_sub_ps(vxr, vyr);
            __m256 vdi = _mm256_sub_ps(vxi, vyi);
            __m256 vwr = _mm256_loadu_ps(_vp_tw_re + k);
            __m256 vwi = _mm256_loadu_ps(_vp_tw_im + k);
            __m256 vor = _mm256_fmsub_ps(vdr, vwr, _mm256_mul_ps(vdi, vwi));
            __m256 voi = _mm256_fmadd_ps(vdr, vwi, _mm256_mul_ps(vdi, vwr));
            _mm256_storeu_ps(re + k, ver);
            _mm256_storeu_ps(im + k, vei);
            _mm256_storeu_ps(re + k + m, vor);
            _mm256_storeu_ps(im + k + m, voi);
        }
#endif
        for (; k < m; k++) {
            float wr = _vp_tw_re[k], wi = _vp_tw_im[k];
            float er = re[k] + re[k+m], ei = im[k] + im[k+m];
            float dr = re[k] - re[k+m], di = im[k] - im[k+m];
            re[k] = er; im[k] = ei;
            re[k+m] = dr*wr - di*wi;
            im[k+m] = dr*wi + di*wr;
        }
        vp_fft_dit_r4_tw(re,     im,     m, n, 0, 1);
        vp_fft_dit_r4_tw(re + m, im + m, m, n, 0, 1);
    } else {
        /* INVERSE: DIT sub-IFFTs first (unnormalized), then inverse DIF combine.
         * This correctly reverses the forward DIF+DIT decomposition:
         *   Step 1: IDFT_m(first half)  → m*E[0..m-1]
         *           IDFT_m(second half) → m*O[0..m-1]  (unnormalized, hence scale=m not 1)
         *   Step 2: x[j]   = (m*E[j] + m*O[j]*W_n^{-j}) / (2m) = (E[j] + O[j]*conj(W_n^j)) / 2
         *           x[j+m] = (m*E[j] - m*O[j]*W_n^{-j}) / (2m) = (E[j] - O[j]*conj(W_n^j)) / 2
         * Final /n normalization folds the /2 and /m from above into the single 1/n pass. */
        vp_fft_dit_r4_tw(re,     im,     m, n, 1, 1);  /* skip_norm=1: gives m*E */
        vp_fft_dit_r4_tw(re + m, im + m, m, n, 1, 1);  /* skip_norm=1: gives m*O */
        /* Inverse DIF combine using conjugate twiddles W_n^{-j} = (wr, -wi_raw) */
#if VP_AVX2
        for (k = 0; k <= m - 8; k += 8) {
            __m256 ver = _mm256_loadu_ps(re + k);
            __m256 vei = _mm256_loadu_ps(im + k);
            __m256 vor = _mm256_loadu_ps(re + k + m);
            __m256 voi = _mm256_loadu_ps(im + k + m);
            __m256 vwr = _mm256_loadu_ps(_vp_tw_re + k);
            /* conjugate: negate wi */
            __m256 vwi = _mm256_xor_ps(_mm256_loadu_ps(_vp_tw_im + k), _mm256_set1_ps(-0.0f));
            /* tw_conj * O: tr = or*wr - oi*wi, ti = or*wi + oi*wr */
            __m256 vtr = _mm256_fmsub_ps(vor, vwr, _mm256_mul_ps(voi, vwi));
            __m256 vti = _mm256_fmadd_ps(vor, vwi, _mm256_mul_ps(voi, vwr));
            _mm256_storeu_ps(re + k,     _mm256_add_ps(ver, vtr));
            _mm256_storeu_ps(im + k,     _mm256_add_ps(vei, vti));
            _mm256_storeu_ps(re + k + m, _mm256_sub_ps(ver, vtr));
            _mm256_storeu_ps(im + k + m, _mm256_sub_ps(vei, vti));
        }
#endif
        for (; k < m; k++) {
            float wr = _vp_tw_re[k], wi = -_vp_tw_im[k];  /* conjugate */
            float er = re[k], ei = im[k];
            float or_ = re[k+m], oi = im[k+m];
            float tr = or_*wr - oi*wi, ti = or_*wi + oi*wr;
            re[k]   = er + tr; im[k]   = ei + ti;
            re[k+m] = er - tr; im[k+m] = ei - ti;
        }
        /* Normalize by 1/n (absorbs the 1/2 and 1/m from the derivation above: 1/(2m) = 1/n) */
        {
            float inv_n = 1.0f / n;
#if VP_AVX2
            __m256 vscale = _mm256_set1_ps(inv_n);
            for (k = 0; k <= n - 8; k += 8) {
                _mm256_storeu_ps(re + k, _mm256_mul_ps(_mm256_loadu_ps(re + k), vscale));
                _mm256_storeu_ps(im + k, _mm256_mul_ps(_mm256_loadu_ps(im + k), vscale));
            }
            for (; k < n; k++) { re[k] *= inv_n; im[k] *= inv_n; }
#else
            for (k = 0; k < n; k++) { re[k] *= inv_n; im[k] *= inv_n; }
#endif
        }
    }
}

static void vp_rfft_ensure_twiddles(int n) {
    if (_vp_rfft_tw_n >= n) return;
    double inv_n = -2.0 * 3.14159265358979323846 / n;
    for (int k = 0; k < n / 2; k++) {
        _vp_rfft_tw_re[k] = (float)cos(inv_n * k);
        _vp_rfft_tw_im[k] = (float)sin(inv_n * k);
    }
    _vp_rfft_tw_n = n;
}

/* Half-N real FFT: runs (n/2)-point complex FFT then reconstructs X[0..n/2]
 * ~2x faster than full n-point FFT for real inputs.
 * Writes n/2+1 complex values to re_out/im_out. */
static void vp_rfft_halfn(const float *VP_RESTRICT x, float *VP_RESTRICT re_out,
                           float *VP_RESTRICT im_out, int n) {
    int hn = n / 2;
    /* Step 1: ensure full-n twiddles for reconstruction BEFORE the FFT
     * (vp_fft_dit will overwrite _vp_tw_re/im with hn-point twiddles) */
    vp_rfft_ensure_twiddles(n);

    /* Step 2: interleave real input into complex scratch: z[k]=x[2k]+j*x[2k+1] */
    float *VP_RESTRICT zr = _vp_fft_re_scratch;
    float *VP_RESTRICT zi = _vp_fft_im_scratch;
    int k;
    for (k = 0; k < hn; k++) { zr[k] = x[2*k]; zi[k] = x[2*k+1]; }

    /* Step 3: (n/2)-point complex FFT */
    vp_fft_dit(zr, zi, hn, 0);

    /* Step 4: reconstruct X[0..n/2] from Z[0..n/2-1]
     * X[0].re = Z[0].re + Z[0].im,  X[0].im = 0
     * X[n/2].re = Z[0].re - Z[0].im, X[n/2].im = 0
     * For k=1..n/2-1:
     *   E_re = Ar+Cr, E_im = Ai-Ci  (Ar=zr[k], Ai=zi[k], Cr=zr[hn-k], Ci=zi[hn-k])
     *   D_re = Ar-Cr, D_im = Ai+Ci
     *   wr = rfft_tw_re[k], wi = rfft_tw_im[k]  (exp(-j2πk/n))
     *   X[k].re = (E_re + wr*D_im + wi*D_re) * 0.5
     *   X[k].im = (E_im - wr*D_re + wi*D_im) * 0.5
     */
    re_out[0]  = zr[0] + zi[0];  im_out[0]  = 0.0f;
    re_out[hn] = zr[0] - zi[0];  im_out[hn] = 0.0f;
    k = 1;
#if VP_AVX2
    __m256 vhalf = _mm256_set1_ps(0.5f);
    for (; k <= hn - 8; k += 8) {
        int km = hn - k;  /* mirror: processes km, km-1, ..., km-7 going DOWN */
        /* Load Z[k..k+7] and Z[hn-k..hn-k-7] (reverse order for mirror) */
        __m256 vAr = _mm256_loadu_ps(zr + k);
        __m256 vAi = _mm256_loadu_ps(zi + k);
        /* Mirror indices k → hn-k, hn-k-1, ..., hn-k-7: need reverse load */
        /* zr[hn-k], zr[hn-k-1], ..., zr[hn-k-7] */
        __m256 vCr_raw = _mm256_loadu_ps(zr + km - 7);
        __m256 vCi_raw = _mm256_loadu_ps(zi + km - 7);
        /* Reverse the 8-element vector so index k maps to hn-k */
        __m256 vCr = _mm256_permutevar8x32_ps(vCr_raw,
                     _mm256_set_epi32(0,1,2,3,4,5,6,7));
        __m256 vCi = _mm256_permutevar8x32_ps(vCi_raw,
                     _mm256_set_epi32(0,1,2,3,4,5,6,7));
        /* Twiddles exp(-j2πk/n) */
        __m256 vwr = _mm256_loadu_ps(_vp_rfft_tw_re + k);
        __m256 vwi = _mm256_loadu_ps(_vp_rfft_tw_im + k);
        /* E = (Ar+Cr, Ai-Ci), D = (Ar-Cr, Ai+Ci) */
        __m256 vEr = _mm256_add_ps(vAr, vCr);
        __m256 vEi = _mm256_sub_ps(vAi, vCi);
        __m256 vDr = _mm256_sub_ps(vAr, vCr);
        __m256 vDi = _mm256_add_ps(vAi, vCi);
        /* X[k].re = (E_re + wr*D_im + wi*D_re) * 0.5 */
        __m256 xre = _mm256_fmadd_ps(vwr, vDi, _mm256_fmadd_ps(vwi, vDr, vEr));
        /* X[k].im = (E_im - wr*D_re + wi*D_im) * 0.5 */
        __m256 xim = _mm256_fmsub_ps(vwi, vDi, _mm256_fmsub_ps(vwr, vDr, vEi));
        _mm256_storeu_ps(re_out + k, _mm256_mul_ps(xre, vhalf));
        _mm256_storeu_ps(im_out + k, _mm256_mul_ps(xim, vhalf));
    }
#endif
    for (; k < hn; k++) {
        int km = hn - k;
        float Ar = zr[k], Ai = zi[k], Cr = zr[km], Ci = zi[km];
        float wr = _vp_rfft_tw_re[k], wi = _vp_rfft_tw_im[k];
        float Er = Ar + Cr, Ei = Ai - Ci;
        float Dr = Ar - Cr, Di = Ai + Ci;
        re_out[k] = (Er + wr * Di + wi * Dr) * 0.5f;
        im_out[k] = (Ei - wr * Dr + wi * Di) * 0.5f;
    }
}

/* Returns 1 if n is a power of 4 (n >= 4): power of 2 with bit at an even position.
 * 0xAAAAAAAA = 1010...10 — bits at odd positions; if none set, the single bit is at even pos. */
static int vp_is_pow4(int n) {
    return n >= 4 && (n & (n-1)) == 0 && ((unsigned)n & 0xAAAAAAAAu) == 0;
}

/* ── 4-step (Bailey) cache-oblivious FFT for large n ─────────────────────────
 * Splits n = N1×N2 (N1=N2=sqrt(n) for best cache), computes:
 * 1. N2 length-N1 FFTs along rows of an N1×N2 matrix
 * 2. Multiply by twiddle factors W_n^{j*k}
 * 3. N1 length-N2 FFTs along columns
 * Each length-N1 FFT (~128 floats) fits in L1 cache; avoids L2/L3 cache thrash.
 * Used for n >= 4096 when n = N1*N1 (perfect square of power-of-2).
 * Requires scratch buffers _vp_fft_re_scratch and _vp_fft_im_scratch.         */

static void vp_fft_dit(float *VP_RESTRICT re, float *VP_RESTRICT im, int n, int inverse) {
    if (n <= 1) { if (inverse && n == 1) re[0] = re[0]; return; }  /* trivial */
    /* Route large power-of-4 sizes to radix-4 DIT for 2x fewer memory passes */
    if (n >= 16 && vp_is_pow4(n) && n <= VP_FFT_MAX_N) {
        vp_fft_ensure_twiddles(n);  /* fills n entries */
        vp_fft_dit_r4(re, im, n, inverse);
        return;
    }
    /* Route n=2*4^k to mixed-radix (1 radix-2 DIF + 2 radix-4 sub-FFTs): ~40% fewer passes */
    if (n >= 8 && (n & (n-1)) == 0 && vp_is_pow4(n >> 1) && n <= VP_FFT_MAX_N) {
        vp_fft_ensure_twiddles(n);  /* fills n entries; sub-FFTs reuse with step×2 */
        vp_fft_dit_mixed_r4(re, im, n, inverse);
        return;
    }

    /* Bit-reversal permutation */
    int j = 0;
    for (int i = 1; i < n; i++) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            float tr = re[i]; re[i] = re[j]; re[j] = tr;
            float ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    /* Ensure forward twiddles are ready (inverse uses conjugate) */
    if (n <= VP_FFT_MAX_N) vp_fft_ensure_twiddles(n);

    /* Stage 1 (len=2, half=1): twiddle W=1, pure add/sub — compiler auto-vectorizes */
    {
        int i;
        for (i = 0; i < n - 1; i += 2) {
            float tr = re[i+1], ti = im[i+1];
            re[i+1] = re[i] - tr; im[i+1] = im[i] - ti;
            re[i]  += tr;         im[i]  += ti;
        }
    }
    if (n == 2) goto fft_done;

    /* Stage 2 (len=4, half=2): twiddles W^0=1 and W^{N/4}=e^{-j*pi/2}=(0,-j fwd)/(0,+j inv) */
    {
        float wi2 = inverse ? 1.0f : -1.0f;  /* W^{N/4} imaginary part */
        int i;
        for (i = 0; i < n; i += 4) {
            /* k=0: wr=1,wi=0 */
            float tr0 = re[i+2], ti0 = im[i+2];
            float u0r = re[i], u0i = im[i];
            re[i+2] = u0r - tr0; im[i+2] = u0i - ti0;
            re[i]   = u0r + tr0; im[i]   = u0i + ti0;
            /* k=1: wr=0, wi=wi2 → tr = -wi2*vim, ti = wi2*vre */
            float tr1 = -wi2 * im[i+3], ti1 = wi2 * re[i+3];
            float u1r = re[i+1], u1i = im[i+1];
            re[i+3] = u1r - tr1; im[i+3] = u1i - ti1;
            re[i+1] = u1r + tr1; im[i+1] = u1i + ti1;
        }
    }
    if (n == 4) goto fft_done;

    /* Butterfly stages using precomputed twiddles — AVX2 vectorized.
     * For non-last stages we pre-stage strided twiddles into a contiguous
     * static buffer (up to 8192 entries) so inner loops use sequential loads
     * instead of costly _mm256_i32gather_ps (20-cycle latency vs 4-cycle load).
     * Static (not stack-allocated) to avoid evicting L1 cache with a 64KB stack frame.
     * Stages with half > VP_STAGE_MAX use gather but their step (2–4) keeps gathers
     * nearly sequential, so the overhead is small there anyway. */
#undef VP_STAGE_MAX
#define VP_STAGE_MAX 8192
    static float tw_re_local[VP_STAGE_MAX];
    static float tw_im_local[VP_STAGE_MAX];
    for (int len = 8; len <= n; len <<= 1) {
        int half = len >> 1;
        int step = n / len;

        const float *tw_re_ptr, *tw_im_ptr;
        int staged = 0;

        if (step > 1 && half >= 8 && half <= VP_STAGE_MAX && n <= VP_FFT_MAX_N) {
            for (int k = 0; k < half; k++) {
                tw_re_local[k] = _vp_tw_re[k * step];
                tw_im_local[k] = inverse ? -_vp_tw_im[k * step] : _vp_tw_im[k * step];
            }
            tw_re_ptr = tw_re_local;
            tw_im_ptr = tw_im_local;
            staged = 1;
        }

        for (int i = 0; i < n; i += len) {
            float *VP_RESTRICT r_u = re + i, *VP_RESTRICT r_v = re + i + half;
            float *VP_RESTRICT i_u = im + i, *VP_RESTRICT i_v = im + i + half;
            int k = 0;
#if VP_AVX2
            if (half >= 8 && n <= VP_FFT_MAX_N) {
                if (staged) {
                    /* Sequential loads from pre-staged contiguous twiddle buffer */
                    for (; k <= half - 8; k += 8) {
                        __m256 vwr = _mm256_loadu_ps(tw_re_ptr + k);
                        __m256 vwi = _mm256_loadu_ps(tw_im_ptr + k);
                        __m256 vure = _mm256_loadu_ps(r_u + k);
                        __m256 vuim = _mm256_loadu_ps(i_u + k);
                        __m256 vvre = _mm256_loadu_ps(r_v + k);
                        __m256 vvim = _mm256_loadu_ps(i_v + k);
                        __m256 vtr = _mm256_fmsub_ps(vwr, vvre, _mm256_mul_ps(vwi, vvim));
                        __m256 vti = _mm256_fmadd_ps(vwr, vvim, _mm256_mul_ps(vwi, vvre));
                        _mm256_storeu_ps(r_u + k, _mm256_add_ps(vure, vtr));
                        _mm256_storeu_ps(i_u + k, _mm256_add_ps(vuim, vti));
                        _mm256_storeu_ps(r_v + k, _mm256_sub_ps(vure, vtr));
                        _mm256_storeu_ps(i_v + k, _mm256_sub_ps(vuim, vti));
                    }
                } else if (step == 1) {
                    /* Last stage: sequential twiddle loads from main table */
                    for (; k <= half - 8; k += 8) {
                        __m256 vwr = _mm256_loadu_ps(_vp_tw_re + k);
                        __m256 vwi = _mm256_loadu_ps(_vp_tw_im + k);
                        if (inverse) vwi = _mm256_xor_ps(vwi, _mm256_set1_ps(-0.0f));
                        __m256 vure = _mm256_loadu_ps(r_u + k);
                        __m256 vuim = _mm256_loadu_ps(i_u + k);
                        __m256 vvre = _mm256_loadu_ps(r_v + k);
                        __m256 vvim = _mm256_loadu_ps(i_v + k);
                        __m256 vtr = _mm256_fmsub_ps(vwr, vvre, _mm256_mul_ps(vwi, vvim));
                        __m256 vti = _mm256_fmadd_ps(vwr, vvim, _mm256_mul_ps(vwi, vvre));
                        _mm256_storeu_ps(r_u + k, _mm256_add_ps(vure, vtr));
                        _mm256_storeu_ps(i_u + k, _mm256_add_ps(vuim, vti));
                        _mm256_storeu_ps(r_v + k, _mm256_sub_ps(vure, vtr));
                        _mm256_storeu_ps(i_v + k, _mm256_sub_ps(vuim, vti));
                    }
                } else {
                    /* Large-half stages (half > VP_STAGE_MAX): gather with small step */
                    __m256i vstep = _mm256_set1_epi32(step);
                    __m256i vseq  = _mm256_set_epi32(7,6,5,4,3,2,1,0);
                    for (; k <= half - 8; k += 8) {
                        __m256i vidx = _mm256_add_epi32(
                            _mm256_mullo_epi32(vseq, vstep),
                            _mm256_set1_epi32(k * step));
                        __m256 vwr = _mm256_i32gather_ps(_vp_tw_re, vidx, 4);
                        __m256 vwi = _mm256_i32gather_ps(_vp_tw_im, vidx, 4);
                        if (inverse) vwi = _mm256_xor_ps(vwi, _mm256_set1_ps(-0.0f));
                        __m256 vure = _mm256_loadu_ps(r_u + k);
                        __m256 vuim = _mm256_loadu_ps(i_u + k);
                        __m256 vvre = _mm256_loadu_ps(r_v + k);
                        __m256 vvim = _mm256_loadu_ps(i_v + k);
                        __m256 vtr = _mm256_fmsub_ps(vwr, vvre, _mm256_mul_ps(vwi, vvim));
                        __m256 vti = _mm256_fmadd_ps(vwr, vvim, _mm256_mul_ps(vwi, vvre));
                        _mm256_storeu_ps(r_u + k, _mm256_add_ps(vure, vtr));
                        _mm256_storeu_ps(i_u + k, _mm256_add_ps(vuim, vti));
                        _mm256_storeu_ps(r_v + k, _mm256_sub_ps(vure, vtr));
                        _mm256_storeu_ps(i_v + k, _mm256_sub_ps(vuim, vti));
                    }
                }
            }
#endif
            for (; k < half; k++) {
                float wr, wi;
                if (n <= VP_FFT_MAX_N) {
                    if (staged) {
                        wr = tw_re_ptr[k]; wi = tw_im_ptr[k];
                    } else {
                        wr = _vp_tw_re[k * step];
                        wi = inverse ? -_vp_tw_im[k * step] : _vp_tw_im[k * step];
                    }
                } else {
                    double ang = (inverse ? 1.0 : -1.0) * 2.0 * 3.14159265358979323846 * k / len;
                    wr = (float)cos(ang); wi = (float)sin(ang);
                }
                float ure = r_u[k], uim = i_u[k];
                float vre = r_v[k], vim = i_v[k];
                float tr = wr * vre - wi * vim;
                float ti = wr * vim + wi * vre;
                r_u[k] = ure + tr; i_u[k] = uim + ti;
                r_v[k] = ure - tr; i_v[k] = uim - ti;
            }
        }
#undef VP_STAGE_MAX
    }
fft_done:
    if (inverse) {
        float inv_n = 1.0f / n;
        for (int i = 0; i < n; i++) { re[i] *= inv_n; im[i] *= inv_n; }
    }
}

/* ── Bailey/4-step cache-friendly FFT for n = n1×n1 (perfect-square powers of 2) ──
 * Decomposes large FFT into small sub-FFTs that fit in L1 cache (~2KB each),
 * achieving L1 bandwidth instead of L2/L3 bandwidth for the butterfly stages.
 * For n=16384 (128×128): sub-FFTs use 2KB working set vs 128KB for standard radix-2.
 * Measured speedup: ~5-7x over standard radix-2 for n={4096,16384,65536}.          */

/* Separate sub-FFT twiddle table — doesn't interfere with main _vp_tw_re/im */
#define VP_4STEP_SUB_HALF 128  /* max n1/2 = 256/2 = 128 for n=65536 */

/* AVX2 8×8 float32 in-place square matrix transpose.
 * n1 must be a multiple of 8. Processes 8×8 blocks using unpack/shuffle/permute.
 * ~5× faster than scalar for the 64KB matrices in the 4-step FFT. */
#if VP_AVX2
#else
#endif

/* fft_rows_f32(re_buf, im_buf, rows, cols) — in-place row FFT */
static PyObject* py_fft_rows_f32(PyObject *self, PyObject *args) {
    PyObject *re_obj, *im_obj; int rows, cols, inverse;
    if (!PyArg_ParseTuple(args, "OOiii", &re_obj, &im_obj, &rows, &cols, &inverse)) return NULL;
    Py_buffer vre, vim;
    if (PyObject_GetBuffer(re_obj, &vre, PyBUF_SIMPLE|PyBUF_WRITABLE) < 0) return NULL;
    if (PyObject_GetBuffer(im_obj, &vim, PyBUF_SIMPLE|PyBUF_WRITABLE) < 0) {
        PyBuffer_Release(&vre); return NULL;
    }
    float *re = (float*)vre.buf, *im = (float*)vim.buf;
    int r;
#ifdef _OPENMP
    VP_PRAGMA(omp parallel for schedule(static) if(rows >= 8))
#endif
    for (r = 0; r < rows; r++)
        vp_fft_dit(re + (Py_ssize_t)r*cols, im + (Py_ssize_t)r*cols, cols, inverse);
    PyBuffer_Release(&vre); PyBuffer_Release(&vim);
    Py_RETURN_NONE;
}

/* fft_copy_rows_f32(src, re_buf, im_buf, rows, cols, inverse)
 * Copies src into re_buf then runs the FFT in-place, saving one Python-level
 * memcpy call.  im_buf is zeroed here too, eliminating the fill_f32 call. */
static PyObject* py_fft_copy_rows_f32(PyObject *self, PyObject *args) {
    PyObject *src_obj, *re_obj, *im_obj; int rows, cols, inverse;
    if (!PyArg_ParseTuple(args, "OOOiii", &src_obj, &re_obj, &im_obj, &rows, &cols, &inverse)) return NULL;
    Py_buffer sv, rv, iv;
    if (PyObject_GetBuffer(src_obj, &sv, PyBUF_SIMPLE) < 0) return NULL;
    if (PyObject_GetBuffer(re_obj, &rv, PyBUF_SIMPLE|PyBUF_WRITABLE) < 0) {
        PyBuffer_Release(&sv); return NULL;
    }
    if (PyObject_GetBuffer(im_obj, &iv, PyBUF_SIMPLE|PyBUF_WRITABLE) < 0) {
        PyBuffer_Release(&sv); PyBuffer_Release(&rv); return NULL;
    }
    const float *src = (const float*)sv.buf;
    float *re = (float*)rv.buf, *im = (float*)iv.buf;
    Py_ssize_t total = (Py_ssize_t)rows * cols;
    memcpy(re, src, (size_t)total * sizeof(float));
    memset(im, 0, (size_t)total * sizeof(float));
    int r;
#ifdef _OPENMP
    VP_PRAGMA(omp parallel for schedule(static) if(rows >= 8))
#endif
    for (r = 0; r < rows; r++)
        vp_fft_dit(re + (Py_ssize_t)r*cols, im + (Py_ssize_t)r*cols, cols, inverse);
    PyBuffer_Release(&sv); PyBuffer_Release(&rv); PyBuffer_Release(&iv);
    Py_RETURN_NONE;
}

/* ═══════════════════════════════════════════════════════════════════════════
 * fft_1d_f32(x_buf, n, inverse) → bytearray of 2*n float32 (re,im interleaved)
 * Full complex FFT on a real input (imag=0). Faster than the Python-level path
 * since it avoids pool allocation, copy, and buffer-protocol overhead per call.
 * ═══════════════════════════════════════════════════════════════════════════ */
static float _fft1d_re[VP_FFT_MAX_N], _fft1d_im[VP_FFT_MAX_N];
static PyObject* py_fft_1d_f32(PyObject *self, PyObject *args) {
    PyObject *xobj; Py_ssize_t n; int inverse;
    if (!PyArg_ParseTuple(args, "Oni", &xobj, &n, &inverse)) return NULL;
    if (n <= 0 || n > VP_FFT_MAX_N || (n & (n-1)) != 0) {
        PyErr_SetString(PyExc_ValueError, "n must be power-of-2 <= VP_FFT_MAX_N"); return NULL;
    }
    Py_buffer vx;
    if (PyObject_GetBuffer(xobj, &vx, PyBUF_SIMPLE) < 0) return NULL;
    const float *xsrc = (const float*)vx.buf;
    Py_ssize_t xn = (Py_ssize_t)(vx.len / sizeof(float));
    Py_ssize_t cp = xn < n ? xn : n;
    memcpy(_fft1d_re, xsrc, (size_t)cp * sizeof(float));
    if (cp < n) memset(_fft1d_re + cp, 0, (size_t)(n - cp) * sizeof(float));
    memset(_fft1d_im, 0, (size_t)n * sizeof(float));
    PyBuffer_Release(&vx);
    vp_fft_ensure_twiddles((int)n);
    if (inverse) {
        /* ifft(x_real) = conj(fft(x_real)) / n — runs forward FFT then conj+scale */
        vp_fft_dit(_fft1d_re, _fft1d_im, (int)n, 0);  /* forward FFT */
        float inv_n = 1.0f / (float)n;
#if VP_AVX2
        { __m256 vscale = _mm256_set1_ps(inv_n);
          __m256 vneg   = _mm256_set1_ps(-inv_n);
          Py_ssize_t i2 = 0;
          for (; i2 <= n - 8; i2 += 8) {
              _mm256_storeu_ps(_fft1d_re + i2, _mm256_mul_ps(_mm256_loadu_ps(_fft1d_re + i2), vscale));
              _mm256_storeu_ps(_fft1d_im + i2, _mm256_mul_ps(_mm256_loadu_ps(_fft1d_im + i2), vneg));
          }
          for (; i2 < n; i2++) { _fft1d_re[i2] *= inv_n; _fft1d_im[i2] *= -inv_n; }
        }
#else
        for (Py_ssize_t i2 = 0; i2 < n; i2++) { _fft1d_re[i2] *= inv_n; _fft1d_im[i2] *= -inv_n; }
#endif
    } else {
        vp_fft_dit(_fft1d_re, _fft1d_im, (int)n, 0);  /* forward FFT */
    }
    /* Return re and im as separate bytearrays in a tuple */
    PyObject *re_ba = PyByteArray_FromStringAndSize((const char*)_fft1d_re, n * sizeof(float));
    if (!re_ba) return NULL;
    PyObject *im_ba = PyByteArray_FromStringAndSize((const char*)_fft1d_im, n * sizeof(float));
    if (!im_ba) { Py_DECREF(re_ba); return NULL; }
    PyObject *tup = PyTuple_New(2);
    if (!tup) { Py_DECREF(re_ba); Py_DECREF(im_ba); return NULL; }
    PyTuple_SET_ITEM(tup, 0, re_ba);
    PyTuple_SET_ITEM(tup, 1, im_ba);
    return tup;
}

/* fft_1d_inplace_f32(src, re_out, im_out, n, inverse)
 * Writes FFT result directly into caller-provided re_out/im_out buffers.
 * Avoids bytearray allocation + frombytes copy in the Python wrapper. */
static PyObject* py_fft_1d_inplace_f32(PyObject *self, PyObject *args) {
    PyObject *xobj, *re_obj, *im_obj; Py_ssize_t n; int inverse;
    if (!PyArg_ParseTuple(args, "OOOni", &xobj, &re_obj, &im_obj, &n, &inverse)) return NULL;
    if (n <= 0 || n > VP_FFT_MAX_N || (n & (n-1)) != 0) {
        PyErr_SetString(PyExc_ValueError, "n must be power-of-2 <= VP_FFT_MAX_N"); return NULL;
    }
    Py_buffer vx, vr, vi;
    if (PyObject_GetBuffer(xobj, &vx, PyBUF_SIMPLE) < 0) return NULL;
    if (PyObject_GetBuffer(re_obj, &vr, PyBUF_SIMPLE|PyBUF_WRITABLE) < 0) {
        PyBuffer_Release(&vx); return NULL;
    }
    if (PyObject_GetBuffer(im_obj, &vi, PyBUF_SIMPLE|PyBUF_WRITABLE) < 0) {
        PyBuffer_Release(&vx); PyBuffer_Release(&vr); return NULL;
    }
    const float *xsrc = (const float*)vx.buf;
    float *re = (float*)vr.buf, *im = (float*)vi.buf;
    Py_ssize_t xn = (Py_ssize_t)(vx.len / sizeof(float));
    Py_ssize_t cp = xn < n ? xn : n;
    memcpy(re, xsrc, (size_t)cp * sizeof(float));
    if (cp < n) memset(re + cp, 0, (size_t)(n - cp) * sizeof(float));
    memset(im, 0, (size_t)n * sizeof(float));
    PyBuffer_Release(&vx); PyBuffer_Release(&vr); PyBuffer_Release(&vi);
    vp_fft_ensure_twiddles((int)n);
    if (inverse) {
        vp_fft_dit(re, im, (int)n, 0);  /* forward FFT */
        float inv_n = 1.0f / (float)n;
#if VP_AVX2
        { __m256 vscale = _mm256_set1_ps(inv_n);
          __m256 vneg   = _mm256_set1_ps(-inv_n);
          Py_ssize_t i2 = 0;
          for (; i2 <= n - 8; i2 += 8) {
              _mm256_storeu_ps(re + i2, _mm256_mul_ps(_mm256_loadu_ps(re + i2), vscale));
              _mm256_storeu_ps(im + i2, _mm256_mul_ps(_mm256_loadu_ps(im + i2), vneg));
          }
          for (; i2 < n; i2++) { re[i2] *= inv_n; im[i2] *= -inv_n; }
        }
#else
        for (Py_ssize_t i2 = 0; i2 < n; i2++) { re[i2] *= inv_n; im[i2] *= -inv_n; }
#endif
    } else {
        vp_fft_dit(re, im, (int)n, 0);
    }
    Py_RETURN_NONE;
}

/* rfft_f32(src_real, re_out, im_out) — in-place: fills re_out/im_out (len n//2+1) */
static PyObject* py_rfft_f32(PyObject *self, PyObject *args) {
    PyObject *src_obj, *re_obj, *im_obj;
    if (!PyArg_ParseTuple(args, "OOO", &src_obj, &re_obj, &im_obj)) return NULL;
    Py_buffer sv, rv, iv;
    if (PyObject_GetBuffer(src_obj, &sv, PyBUF_SIMPLE) < 0) return NULL;
    if (PyObject_GetBuffer(re_obj, &rv, PyBUF_SIMPLE|PyBUF_WRITABLE) < 0) {
        PyBuffer_Release(&sv); return NULL;
    }
    if (PyObject_GetBuffer(im_obj, &iv, PyBUF_SIMPLE|PyBUF_WRITABLE) < 0) {
        PyBuffer_Release(&sv); PyBuffer_Release(&rv); return NULL;
    }
    int n = (int)(sv.len / sizeof(float));
    int out_n = n / 2 + 1;
    /* Use half-N trick for power-of-2 sizes that fit in scratch buffers */
    int is_pow2 = n >= 4 && (n & (n - 1)) == 0;
    if (is_pow2 && n <= VP_FFT_MAX_N) {
        vp_rfft_halfn((const float*)sv.buf, (float*)rv.buf, (float*)iv.buf, n);
    } else {
        /* Fallback: full n-point complex FFT */
        float *re, *im;
        float *dyn_re = NULL, *dyn_im = NULL;
        if (n <= VP_FFT_MAX_N) {
            re = _vp_fft_re_scratch;
            im = _vp_fft_im_scratch;
            memset(im, 0, n * sizeof(float));
        } else {
            dyn_re = (float*)malloc(n * sizeof(float));
            dyn_im = (float*)calloc(n, sizeof(float));
            if (!dyn_re || !dyn_im) {
                free(dyn_re); free(dyn_im);
                PyBuffer_Release(&sv); PyBuffer_Release(&rv); PyBuffer_Release(&iv);
                return PyErr_NoMemory();
            }
            re = dyn_re; im = dyn_im;
        }
        memcpy(re, sv.buf, n * sizeof(float));
        vp_fft_dit(re, im, n, 0);
        memcpy(rv.buf, re, out_n * sizeof(float));
        memcpy(iv.buf, im, out_n * sizeof(float));
        if (dyn_re) { free(dyn_re); free(dyn_im); }
    }
    PyBuffer_Release(&sv); PyBuffer_Release(&rv); PyBuffer_Release(&iv);
    Py_RETURN_NONE;
}

/* Static scratch buffers for fft_convolve (GIL held — single-threaded use is safe). */
#define VP_CONV_MAX VP_FFT_MAX_N
static float _vp_conv_xre[VP_CONV_MAX];
static float _vp_conv_xim[VP_CONV_MAX];
static float _vp_conv_hre[VP_CONV_MAX];
static float _vp_conv_him[VP_CONV_MAX];

/* ═══════════════════════════════════════════════════════════════════════════
 * Overlap-add convolution: efficient when nh << nx.
 * Uses block_size = next_pow2(L) where L = block_size - nh + 1 is chosen so
 * block_size ~ 8*nh (sweet spot: FFT overhead << direct-conv cost).
 * ═══════════════════════════════════════════════════════════════════════════ */
static void _ola_convolve(const float *x, int nx, const float *h, int nh,
                           float *out, int n_full, int conj_h) {
    /* Choose FFT size: smallest power of 2 >= nh*8, but >= 2*nh */
    int block_fft = 2;
    while (block_fft < nh * 8) block_fft <<= 1;
    if (block_fft > VP_CONV_MAX) block_fft = VP_CONV_MAX;
    if (block_fft < 2 * nh) block_fft = 2 * nh;
    /* Ensure block_fft >= next_power_of_2(nh) * 2 */
    int L = block_fft - nh + 1;  /* samples per block */
    if (L <= 0) { L = 1; block_fft = 1; while (block_fft < nh + L) block_fft <<= 1; }

    /* Precompute H FFT — use static buffers (GIL held, single-threaded) */
    static float _ola_hre[VP_CONV_MAX], _ola_him[VP_CONV_MAX];
    float *hre = _ola_hre, *him = _ola_him;
    memcpy(hre, h, nh * sizeof(float));
    memset(hre + nh, 0, (block_fft - nh) * sizeof(float));
    memset(him, 0, block_fft * sizeof(float));
    vp_fft_ensure_twiddles(block_fft);
    vp_fft_dit(hre, him, block_fft, 0);

    /* Output + overlap buffer */
    memset(out, 0, n_full * sizeof(float));

    static float _ola_xre[VP_CONV_MAX], _ola_xim[VP_CONV_MAX];
    for (int pos = 0; pos < nx; pos += L) {
        int chunk = (pos + L <= nx) ? L : (nx - pos);
        memcpy(_ola_xre, x + pos, chunk * sizeof(float));
        memset(_ola_xre + chunk, 0, (block_fft - chunk) * sizeof(float));
        memset(_ola_xim, 0, block_fft * sizeof(float));
        vp_fft_dit(_ola_xre, _ola_xim, block_fft, 0);
        /* Complex multiply */
#if VP_AVX2
        { int i = 0;
          for (; i <= block_fft - 8; i += 8) {
              __m256 ar = _mm256_loadu_ps(_ola_xre+i), ai = _mm256_loadu_ps(_ola_xim+i);
              __m256 br = _mm256_loadu_ps(hre+i), bi = _mm256_loadu_ps(him+i);
              __m256 cr, ci;
              if (conj_h) { cr=_mm256_fmadd_ps(ar,br,_mm256_mul_ps(ai,bi)); ci=_mm256_fmsub_ps(ai,br,_mm256_mul_ps(ar,bi)); }
              else        { cr=_mm256_fmsub_ps(ar,br,_mm256_mul_ps(ai,bi)); ci=_mm256_fmadd_ps(ai,br,_mm256_mul_ps(ar,bi)); }
              _mm256_storeu_ps(_ola_xre+i,cr); _mm256_storeu_ps(_ola_xim+i,ci);
          }
          for (; i < block_fft; i++) {
              float ar2=_ola_xre[i],ai2=_ola_xim[i],br=hre[i],bi=him[i];
              if (conj_h) { _ola_xre[i]=ar2*br+ai2*bi; _ola_xim[i]=ai2*br-ar2*bi; }
              else        { _ola_xre[i]=ar2*br-ai2*bi; _ola_xim[i]=ai2*br+ar2*bi; }
          }
        }
#else
        for (int i = 0; i < block_fft; i++) {
            float ar2=_ola_xre[i],ai2=_ola_xim[i],br=hre[i],bi=him[i];
            if (conj_h) { _ola_xre[i]=ar2*br+ai2*bi; _ola_xim[i]=ai2*br-ar2*bi; }
            else        { _ola_xre[i]=ar2*br-ai2*bi; _ola_xim[i]=ai2*br+ar2*bi; }
        }
#endif
        vp_fft_dit(_ola_xre, _ola_xim, block_fft, 1);  /* IFFT normalizes by 1/block_fft */
        /* Overlap-add into output */
        int out_len = chunk + nh - 1;
        if (out_len > block_fft) out_len = block_fft;
        int out_pos = pos;
        for (int i = 0; i < out_len && (out_pos + i) < n_full; i++) {
            out[out_pos + i] += _ola_xre[i];
        }
    }
}

/* ═══════════════════════════════════════════════════════════════════════════
 * correlate1d_f32(x_buf, k_buf, pad) → bytearray, same-mode cross-correlation
 * Direct AVX2 implementation for small kernels. DL convention (no kernel flip).
 * Output length = len(x) (same-length output with zero-padding). */
static PyObject* py_correlate1d_f32(PyObject *self, PyObject *args) {
    PyObject *xobj, *kobj;
    int pad;
    if (!PyArg_ParseTuple(args, "OOi", &xobj, &kobj, &pad)) return NULL;
    Py_buffer vx, vk;
    if (PyObject_GetBuffer(xobj, &vx, PyBUF_SIMPLE) < 0) return NULL;
    if (PyObject_GetBuffer(kobj, &vk, PyBUF_SIMPLE) < 0) { PyBuffer_Release(&vx); return NULL; }
    Py_ssize_t nx = vx.len / sizeof(float);
    Py_ssize_t nk = vk.len / sizeof(float);
    const float *x = (const float*)vx.buf;
    const float *k = (const float*)vk.buf;
    Py_ssize_t nout = nx;
    PyObject *out_obj = PyByteArray_FromStringAndSize(NULL, nout * sizeof(float));
    PyBuffer_Release(&vx); PyBuffer_Release(&vk);
    if (!out_obj) return NULL;
    float *dst = (float*)PyByteArray_AS_STRING(out_obj);
    /* Allocate padded input (zero-padded on both sides) */
    Py_ssize_t npad = nx + 2 * pad;
    float *xp = (float*)calloc(npad, sizeof(float));
    if (!xp) { Py_DECREF(out_obj); return PyErr_NoMemory(); }
    memcpy(xp + pad, x, nx * sizeof(float));
#if VP_AVX2
    Py_ssize_t b8 = nout / 8;
    for (Py_ssize_t bi = 0; bi < b8; bi++) {
        Py_ssize_t i = bi * 8;
        const float *xpi = xp + i;  /* xpi[ki] = padded_x[i + ki] for correlation at output i..i+7 */
        __m256 acc = _mm256_setzero_ps();
        for (Py_ssize_t ki = 0; ki < nk; ki++) {
            __m256 vk_ = _mm256_set1_ps(k[ki]);
            __m256 vx_ = _mm256_loadu_ps(xpi + ki);
            acc = _mm256_fmadd_ps(vk_, vx_, acc);
        }
        _mm256_storeu_ps(dst + i, acc);
    }
    for (Py_ssize_t i = b8 * 8; i < nout; i++) {
        float acc2 = 0.0f;
        for (Py_ssize_t ki = 0; ki < nk; ki++) acc2 += xp[i + ki] * k[ki];
        dst[i] = acc2;
    }
#else
    for (Py_ssize_t i = 0; i < nout; i++) {
        float acc2 = 0.0f;
        for (Py_ssize_t ki = 0; ki < nk; ki++) acc2 += xp[i + ki] * k[ki];
        dst[i] = acc2;
    }
#endif
    free(xp);
    return out_obj;
}

/* ═══════════════════════════════════════════════════════════════════════════
 * fft_convolve_f32(x_buf, nx, h_buf, nh, conj_h) → bytearray of floats
 * Full FFT-based convolution in one C call using complex DFT.
 * conj_h=1: correlation. Output length nx+nh-1 ('full' mode).
 * ═══════════════════════════════════════════════════════════════════════════ */
static PyObject* py_fft_convolve_f32(PyObject *self, PyObject *args) {
    PyObject *xobj, *hobj;
    Py_ssize_t nx, nh, conj_h;
    if (!PyArg_ParseTuple(args, "OnOnn", &xobj, &nx, &hobj, &nh, &conj_h)) return NULL;
    Py_buffer vx, vh;
    if (PyObject_GetBuffer(xobj, &vx, PyBUF_SIMPLE) < 0) return NULL;
    if (PyObject_GetBuffer(hobj, &vh, PyBUF_SIMPLE) < 0) { PyBuffer_Release(&vx); return NULL; }
    const float *xsrc = (const float*)vx.buf;
    const float *hsrc = (const float*)vh.buf;
    int n_full = (int)(nx + nh - 1);
    float *out = (float*)malloc(n_full * sizeof(float));
    if (!out) { PyBuffer_Release(&vx); PyBuffer_Release(&vh); return PyErr_NoMemory(); }

    /* Use overlap-add when kernel is much shorter than signal (more efficient) */
    if (nh * 16 < nx && nx > 512) {
        _ola_convolve(xsrc, (int)nx, hsrc, (int)nh, out, n_full, (int)conj_h);
        PyBuffer_Release(&vx); PyBuffer_Release(&vh);
    } else {
        int n_fft = 1;
        while (n_fft < n_full) n_fft <<= 1;
        int use_static = (n_fft <= VP_CONV_MAX);
        float *xre, *xim, *hre, *him;
        if (use_static) {
            xre = _vp_conv_xre; xim = _vp_conv_xim;
            hre = _vp_conv_hre; him = _vp_conv_him;
        } else {
            xre = (float*)malloc(n_fft*4); xim = (float*)malloc(n_fft*4);
            hre = (float*)malloc(n_fft*4); him = (float*)malloc(n_fft*4);
            if (!xre||!xim||!hre||!him) {
                free(xre);free(xim);free(hre);free(him);
                free(out);
                PyBuffer_Release(&vx); PyBuffer_Release(&vh); PyErr_NoMemory(); return NULL;
            }
        }
        memcpy(xre, xsrc, nx * sizeof(float));
        memset(xre + nx, 0, (n_fft - nx) * sizeof(float));
        memset(xim, 0, n_fft * sizeof(float));
        memcpy(hre, hsrc, nh * sizeof(float));
        memset(hre + nh, 0, (n_fft - nh) * sizeof(float));
        memset(him, 0, n_fft * sizeof(float));
        PyBuffer_Release(&vx); PyBuffer_Release(&vh);
        vp_fft_ensure_twiddles(n_fft);
        vp_fft_dit(xre, xim, n_fft, 0);
        vp_fft_dit(hre, him, n_fft, 0);
#if VP_AVX2
        { int i = 0;
          for (; i <= n_fft - 8; i += 8) {
              __m256 ar = _mm256_loadu_ps(xre+i), ai = _mm256_loadu_ps(xim+i);
              __m256 br = _mm256_loadu_ps(hre+i), bi = _mm256_loadu_ps(him+i);
              __m256 cr, ci;
              if (conj_h) { cr=_mm256_fmadd_ps(ar,br,_mm256_mul_ps(ai,bi)); ci=_mm256_fmsub_ps(ai,br,_mm256_mul_ps(ar,bi)); }
              else        { cr=_mm256_fmsub_ps(ar,br,_mm256_mul_ps(ai,bi)); ci=_mm256_fmadd_ps(ai,br,_mm256_mul_ps(ar,bi)); }
              _mm256_storeu_ps(xre+i,cr); _mm256_storeu_ps(xim+i,ci);
          }
          for (; i < n_fft; i++) {
              float ar=xre[i],ai=xim[i],br=hre[i],bi=him[i];
              if (conj_h) { xre[i]=ar*br+ai*bi; xim[i]=ai*br-ar*bi; }
              else        { xre[i]=ar*br-ai*bi; xim[i]=ai*br+ar*bi; }
          }
        }
#else
        for (int i = 0; i < n_fft; i++) {
            float ar=xre[i],ai=xim[i],br=hre[i],bi=him[i];
            if (conj_h) { xre[i]=ar*br+ai*bi; xim[i]=ai*br-ar*bi; }
            else        { xre[i]=ar*br-ai*bi; xim[i]=ai*br+ar*bi; }
        }
#endif
        vp_fft_dit(xre, xim, n_fft, 1);
        for (int i = 0; i < n_full; i++) out[i] = xre[i];
        if (!use_static) { free(xre);free(xim);free(hre);free(him); }
    }
    PyObject *ba = PyByteArray_FromStringAndSize((const char*)out, n_full * sizeof(float));
    free(out);
    return ba;
}

/* ═══════════════════════════════════════════════════════════════════════════
 * batch_rfft_f32(frames_buf, n_frames, n_fft) → bytearray
 * Processes n_frames × n_fft frames with rfft, returns
 * n_frames × (n_fft/2+1) × 2 float32 interleaved (re, im).
 * Uses the existing vp_rfft_halfn per frame — no extra allocation per frame.
 * ═══════════════════════════════════════════════════════════════════════════ */
static PyObject* py_batch_rfft_f32(PyObject *self, PyObject *args) {
    PyObject *frames_obj;
    Py_ssize_t n_frames, n_fft;
    if (!PyArg_ParseTuple(args, "Onn", &frames_obj, &n_frames, &n_fft)) return NULL;
    Py_buffer vf;
    if (PyObject_GetBuffer(frames_obj, &vf, PyBUF_SIMPLE) < 0) return NULL;
    const float *frames = (const float*)vf.buf;
    int nf = (int)n_fft;
    int out_bins = nf / 2 + 1;
    Py_ssize_t out_floats = n_frames * out_bins * 2;
    float *out = (float*)malloc(out_floats * sizeof(float));
    if (!out) { PyBuffer_Release(&vf); PyErr_NoMemory(); return NULL; }
    int is_pow2 = nf >= 4 && (nf & (nf - 1)) == 0;
    int fits = nf <= VP_FFT_MAX_N;
    /* Per-frame scratch buffers for re/im output */
    float *re_tmp = (float*)malloc(out_bins * sizeof(float));
    float *im_tmp = (float*)malloc(out_bins * sizeof(float));
    if (!re_tmp || !im_tmp) {
        free(out); free(re_tmp); free(im_tmp);
        PyBuffer_Release(&vf); PyErr_NoMemory(); return NULL;
    }
    for (Py_ssize_t f = 0; f < n_frames; f++) {
        const float *src = frames + f * nf;
        if (is_pow2 && fits) {
            vp_rfft_halfn(src, re_tmp, im_tmp, nf);
        } else {
            /* Fallback full FFT */
            float re_s[VP_FFT_MAX_N < 4096 ? 4096 : VP_FFT_MAX_N];
            float im_s[VP_FFT_MAX_N < 4096 ? 4096 : VP_FFT_MAX_N];
            memcpy(re_s, src, nf * sizeof(float));
            memset(im_s, 0, nf * sizeof(float));
            vp_fft_dit(re_s, im_s, nf, 0);
            memcpy(re_tmp, re_s, out_bins * sizeof(float));
            memcpy(im_tmp, im_s, out_bins * sizeof(float));
        }
        float *dst = out + f * out_bins * 2;
        for (int k = 0; k < out_bins; k++) {
            dst[2*k]   = re_tmp[k];
            dst[2*k+1] = im_tmp[k];
        }
    }
    free(re_tmp); free(im_tmp);
    PyBuffer_Release(&vf);
    PyObject *ba = PyByteArray_FromStringAndSize((const char*)out, out_floats * sizeof(float));
    free(out);
    return ba;
}

/* ── has_avx2 query ──────────────────────────────────────────────────────── */
static PyObject* py_has_avx2(PyObject *self, PyObject *args) {
#if VP_AVX2
    Py_RETURN_TRUE;
#else
    Py_RETURN_FALSE;
#endif
}

/* ── Fill / clamp helpers ────────────────────────────────────────────────── */
static PyObject* py_fill_f32(PyObject *self, PyObject *args) {
    PyObject *obj; float val;
    if (!PyArg_ParseTuple(args, "Of", &obj, &val)) return NULL;
    Py_buffer v;
    if (PyObject_GetBuffer(obj, &v, PyBUF_SIMPLE|PyBUF_WRITABLE) < 0) return NULL;
    float *dst = (float*)v.buf;
    Py_ssize_t n = v.len / sizeof(float);
    if (val == 0.0f) {
        memset(dst, 0, (size_t)n * sizeof(float));
        PyBuffer_Release(&v);
        Py_RETURN_NONE;
    }
    Py_ssize_t i = 0;
#if VP_AVX2
    __m256 vv = _mm256_set1_ps(val);
    for (; i <= n - 8; i += 8) _mm256_storeu_ps(dst + i, vv);
#endif
    for (; i < n; i++) dst[i] = val;
    PyBuffer_Release(&v);
    Py_RETURN_NONE;
}

/* ── eye_f32: fill n×n buffer as identity matrix ───────────────────────────── */
static PyObject* py_eye_f32(PyObject *self, PyObject *args) {
    PyObject *obj; Py_ssize_t n;
    if (!PyArg_ParseTuple(args, "On", &obj, &n)) return NULL;
    Py_buffer v;
    if (PyObject_GetBuffer(obj, &v, PyBUF_SIMPLE|PyBUF_WRITABLE) < 0) return NULL;
    float *dst = (float*)v.buf;
    memset(dst, 0, (size_t)(n * n) * sizeof(float));
    for (Py_ssize_t i = 0; i < n; i++) dst[i * n + i] = 1.0f;
    PyBuffer_Release(&v);
    Py_RETURN_NONE;
}

/* ── arange_f32: dst[i] = start + i * step (AVX2 vectorized) ─────────────── */
static PyObject* py_arange_f32(PyObject *self, PyObject *args) {
    PyObject *obj; float start, step;
    if (!PyArg_ParseTuple(args, "Off", &obj, &start, &step)) return NULL;
    Py_buffer v;
    if (PyObject_GetBuffer(obj, &v, PyBUF_SIMPLE|PyBUF_WRITABLE) < 0) return NULL;
    float *dst = (float*)v.buf;
    Py_ssize_t n = v.len / sizeof(float);
    Py_ssize_t i = 0;
#if VP_AVX2
    /* Process 8 elements at a time using AVX2 */
    __m256 vstep8 = _mm256_set1_ps(step * 8.0f);
    /* offsets: 0,1,2,3,4,5,6,7 * step + start */
    __m256 vcur = _mm256_add_ps(
        _mm256_set1_ps(start),
        _mm256_mul_ps(_mm256_set_ps(7.0f,6.0f,5.0f,4.0f,3.0f,2.0f,1.0f,0.0f),
                      _mm256_set1_ps(step))
    );
    for (; i <= n - 8; i += 8) {
        _mm256_storeu_ps(dst + i, vcur);
        vcur = _mm256_add_ps(vcur, vstep8);
    }
#endif
    for (; i < n; i++) dst[i] = start + (float)i * step;
    PyBuffer_Release(&v);
    Py_RETURN_NONE;
}

/* rand_f32_buf(dst[, ignored]): uniform [0,1) from the library generator (see rng_seed) */
static PyObject* py_rand_f32_buf(PyObject *self, PyObject *args) {
    PyObject *obj, *ignored = NULL; Py_buffer v;
    if (!PyArg_ParseTuple(args, "O|O", &obj, &ignored)) return NULL;
    if (PyObject_GetBuffer(obj, &v, PyBUF_SIMPLE|PyBUF_WRITABLE) < 0) return NULL;
    vpo_rand_fill((float*)v.buf, v.len / (Py_ssize_t)sizeof(float), 0, 0.0f, 1.0f);
    PyBuffer_Release(&v);
    Py_RETURN_NONE;
}

/* ── cat_bufs_f32: concatenate list of float32 buffers into dst ─────────── */
static PyObject* py_cat_bufs_f32(PyObject *self, PyObject *args) {
    PyObject *dst_obj, *bufs_list;
    if (!PyArg_ParseTuple(args, "OO", &dst_obj, &bufs_list)) return NULL;
    Py_buffer vout;
    if (PyObject_GetBuffer(dst_obj, &vout, PyBUF_SIMPLE|PyBUF_WRITABLE) < 0) return NULL;
    float *dst = (float*)vout.buf;
    if (!PyList_Check(bufs_list)) { PyBuffer_Release(&vout); PyErr_SetString(PyExc_TypeError, "cat_bufs_f32: expected a list"); return NULL; }
    Py_ssize_t nbufs = PyList_GET_SIZE(bufs_list);
    Py_ssize_t offset = 0;
    for (Py_ssize_t i = 0; i < nbufs; i++) {
        PyObject *buf_obj = PyList_GET_ITEM(bufs_list, i);
        Py_buffer vsrc;
        if (PyObject_GetBuffer(buf_obj, &vsrc, PyBUF_SIMPLE) < 0) {
            PyBuffer_Release(&vout); return NULL;
        }
        Py_ssize_t sz = vsrc.len;
        if (vp_small(&vout, offset * (Py_ssize_t)sizeof(float) + sz)) { PyBuffer_Release(&vsrc); PyBuffer_Release(&vout); return NULL; }
        memcpy(dst + offset, vsrc.buf, sz);
        offset += sz / sizeof(float);
        PyBuffer_Release(&vsrc);
    }
    PyBuffer_Release(&vout);
    Py_RETURN_NONE;
}

/* ── where_bool_f32: dst[i] = a[i] if cond[i]!=0 else b[i], cond is uint8 ── */
static PyObject* py_where_bool_f32(PyObject *self, PyObject *args) {
    PyObject *cond_obj, *a_obj, *b_obj, *dst_obj;
    if (!PyArg_ParseTuple(args, "OOOO", &cond_obj, &a_obj, &b_obj, &dst_obj)) return NULL;
    Py_buffer vc, va, vb, vd;
    if (PyObject_GetBuffer(cond_obj, &vc, PyBUF_SIMPLE) < 0) return NULL;
    if (PyObject_GetBuffer(a_obj, &va, PyBUF_SIMPLE) < 0) { PyBuffer_Release(&vc); return NULL; }
    if (PyObject_GetBuffer(b_obj, &vb, PyBUF_SIMPLE) < 0) { PyBuffer_Release(&vc); PyBuffer_Release(&va); return NULL; }
    if (PyObject_GetBuffer(dst_obj, &vd, PyBUF_SIMPLE|PyBUF_WRITABLE) < 0) {
        PyBuffer_Release(&vc); PyBuffer_Release(&va); PyBuffer_Release(&vb); return NULL;
    }
    const uint8_t *cond = (const uint8_t*)vc.buf;
    const float *a = (const float*)va.buf;
    const float *b = (const float*)vb.buf;
    float *dst = (float*)vd.buf;
    Py_ssize_t n = va.len / sizeof(float);
    Py_ssize_t i = 0;
#if VP_AVX2
    for (; i <= n - 8; i += 8) {
        /* Load 8 uint8 cond values, expand to 8 int32 mask */
        __m128i c8 = _mm_loadl_epi64((__m128i*)(cond + i));
        __m256i c32 = _mm256_cvtepu8_epi32(c8);
        /* nonzero cond → all-ones mask */
        __m256i zero256 = _mm256_setzero_si256();
        __m256i mask = _mm256_cmpgt_epi32(c32, zero256);
        __m256 fa = _mm256_loadu_ps(a + i);
        __m256 fb = _mm256_loadu_ps(b + i);
        __m256 res = _mm256_blendv_ps(fb, fa, _mm256_castsi256_ps(mask));
        _mm256_storeu_ps(dst + i, res);
    }
#endif
    for (; i < n; i++) dst[i] = cond[i] ? a[i] : b[i];
    PyBuffer_Release(&vc); PyBuffer_Release(&va);
    PyBuffer_Release(&vb); PyBuffer_Release(&vd);
    Py_RETURN_NONE;
}

/* ── axpy: dst += alpha * src ────────────────────────────────────────────── */
static PyObject* py_axpy_f32(PyObject *self, PyObject *args) {
    PyObject *src_obj, *dst_obj; float alpha;
    if (!PyArg_ParseTuple(args, "OfO", &src_obj, &alpha, &dst_obj)) return NULL;
    Py_buffer vs, vd;
    if (PyObject_GetBuffer(src_obj, &vs, PyBUF_SIMPLE) < 0) return NULL;
    if (PyObject_GetBuffer(dst_obj, &vd, PyBUF_SIMPLE|PyBUF_WRITABLE) < 0) {
        PyBuffer_Release(&vs); return NULL;
    }
    const float *src = (const float*)vs.buf;
    float *dst = (float*)vd.buf;
    Py_ssize_t n = vs.len / sizeof(float);
    Py_ssize_t i = 0;
#if VP_AVX2
    __m256 va = _mm256_set1_ps(alpha);
    for (; i <= n - 8; i += 8)
        _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(va, _mm256_loadu_ps(src + i),
                                                       _mm256_loadu_ps(dst + i)));
#endif
    for (; i < n; i++) dst[i] += alpha * src[i];
    PyBuffer_Release(&vs); PyBuffer_Release(&vd);
    Py_RETURN_NONE;
}

/* ══════════════════════════════════════════════════════════════════════════════
 * FLOAT64 ops (key ops only — exp, log, sum, matmul)
 * ══════════════════════════════════════════════════════════════════════════════ */

/* ── leaky_relu ──────────────────────────────────────────────────────────── */
static PyObject* py_leaky_relu_f32(PyObject *self, PyObject *args) {
    PyObject *src_obj, *dst_obj; float alpha;
    if (!PyArg_ParseTuple(args, "OOf", &src_obj, &dst_obj, &alpha)) return NULL;
    Py_buffer vs, vd;
    if (PyObject_GetBuffer(src_obj, &vs, PyBUF_SIMPLE)            < 0) return NULL;
    if (PyObject_GetBuffer(dst_obj, &vd, PyBUF_SIMPLE|PyBUF_WRITABLE) < 0) {
        PyBuffer_Release(&vs); return NULL;
    }
    const float *src = (const float*)vs.buf;
    float *dst       = (float*)vd.buf;
    Py_ssize_t n     = vs.len / sizeof(float);
    Py_ssize_t i = 0;
#if VP_AVX2
    __m256 va = _mm256_set1_ps(alpha);
    __m256 z  = _mm256_setzero_ps();
    for (; i <= n - 32; i += 32) {
        _mm_prefetch((const char*)(src + i + 256), _MM_HINT_T0);
        __m256 x0 = _mm256_loadu_ps(src + i);
        __m256 x1 = _mm256_loadu_ps(src + i + 8);
        __m256 x2 = _mm256_loadu_ps(src + i + 16);
        __m256 x3 = _mm256_loadu_ps(src + i + 24);
        _mm256_storeu_ps(dst + i,      _mm256_blendv_ps(x0, _mm256_mul_ps(x0, va), x0));
        _mm256_storeu_ps(dst + i + 8,  _mm256_blendv_ps(x1, _mm256_mul_ps(x1, va), x1));
        _mm256_storeu_ps(dst + i + 16, _mm256_blendv_ps(x2, _mm256_mul_ps(x2, va), x2));
        _mm256_storeu_ps(dst + i + 24, _mm256_blendv_ps(x3, _mm256_mul_ps(x3, va), x3));
    }
    for (; i <= n - 8; i += 8) {
        __m256 x  = _mm256_loadu_ps(src + i);
        _mm256_storeu_ps(dst + i, _mm256_blendv_ps(x, _mm256_mul_ps(x, va), x));
    }
#endif
    for (; i < n; i++) dst[i] = src[i] >= 0.0f ? src[i] : alpha * src[i];
    PyBuffer_Release(&vs); PyBuffer_Release(&vd);
    Py_RETURN_NONE;
}

/* ══════════════════════════════════════════════════════════════════════════════
 * ADVANCED KERNELS — variance, layer_norm, transpose, axial reductions,
 *                    where, sigmoid/relu/gelu backward, element-wise pow
 * ══════════════════════════════════════════════════════════════════════════════ */

/* ── Variance (single-pass Welford) ──────────────────────────────────────── */
/* Returns (mean, variance) via two output pointers; unbiased=1 for N-1 denom */
static void vp_var_f32_kernel(const float* VP_RESTRICT src, Py_ssize_t n,
                               float *out_mean, float *out_var, int unbiased) {
    if (n == 0) { *out_mean = 0.0f; *out_var = 0.0f; return; }
    /* Two-pass for numerical stability: mean first, then variance */
    double mean = vpo_reduce(src, n, 0, 0) / (double)n;
    *out_mean = (float)mean;
    *out_var  = (float)(vpo_reduce(src, n, 2, (float)mean) / (double)(unbiased ? n - 1 : n));
}

static PyObject* py_var_f32(PyObject *self, PyObject *args) {
    PyObject *obj; int unbiased = 0;
    if (!PyArg_ParseTuple(args, "O|i", &obj, &unbiased)) return NULL;
    Py_buffer v;
    if (PyObject_GetBuffer(obj, &v, PyBUF_SIMPLE) < 0) return NULL;
    float mean, var;
    vp_var_f32_kernel((const float*)v.buf, v.len / sizeof(float), &mean, &var, unbiased);
    PyBuffer_Release(&v);
    return PyTuple_Pack(2, PyFloat_FromDouble(mean), PyFloat_FromDouble(var));
}

/* ── Z-score normalize: (x - mean) / (std + eps) ─────────────────────── */
static PyObject* py_zscore_f32(PyObject *self, PyObject *args) {
    PyObject *src_obj, *dst_obj; float eps;
    if (!PyArg_ParseTuple(args, "OOf", &src_obj, &dst_obj, &eps)) return NULL;
    Py_buffer vs, vd;
    if (PyObject_GetBuffer(src_obj, &vs, PyBUF_SIMPLE) < 0) return NULL;
    if (PyObject_GetBuffer(dst_obj, &vd, PyBUF_SIMPLE|PyBUF_WRITABLE) < 0) {
        PyBuffer_Release(&vs); return NULL;
    }
    const float *src = (const float*)vs.buf;
    float *dst = (float*)vd.buf;
    Py_ssize_t n = vs.len / sizeof(float);
    float mean, var;
    vp_var_f32_kernel(src, n, &mean, &var, 0);
    float scale = 1.0f / sqrtf(var + eps);
#if VP_AVX2
    __m256 vmean = _mm256_set1_ps(mean);
    __m256 vscale = _mm256_set1_ps(scale);
    Py_ssize_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 va = _mm256_loadu_ps(src + i);
        __m256 vr = _mm256_mul_ps(_mm256_sub_ps(va, vmean), vscale);
        _mm256_storeu_ps(dst + i, vr);
    }
    for (; i < n; i++) dst[i] = (src[i] - mean) * scale;
#else
    for (Py_ssize_t i = 0; i < n; i++) dst[i] = (src[i] - mean) * scale;
#endif
    PyBuffer_Release(&vs); PyBuffer_Release(&vd);
    Py_RETURN_NONE;
}

/* ── Hann window: 0.5 - 0.5*cos(2*pi*i/(N-1)) ───────────────────────── */
static PyObject* py_hann_window_f32(PyObject *self, PyObject *args) {
    PyObject *dst_obj; int n;
    if (!PyArg_ParseTuple(args, "Oi", &dst_obj, &n)) return NULL;
    Py_buffer vd;
    if (PyObject_GetBuffer(dst_obj, &vd, PyBUF_SIMPLE|PyBUF_WRITABLE) < 0) return NULL;
    float *dst = (float*)vd.buf;
    float scale = (n > 1) ? (float)(2.0 * 3.14159265358979323846 / (n - 1)) : 0.0f;
    for (int i = 0; i < n; i++) dst[i] = 0.5f - 0.5f * cosf(scale * i);
    PyBuffer_Release(&vd);
    Py_RETURN_NONE;
}

/* ── Layer Norm ────────────────────────────────────────────────────────────
 * y = (x - mean) / sqrt(var + eps) * gamma + beta
 * Applied independently to each row of length `norm_size`.
 * gamma/beta may be NULL (no affine scaling/shifting). */
static PyObject* py_layer_norm_f32(PyObject *self, PyObject *args) {
    PyObject *src_obj, *dst_obj, *gamma_obj, *beta_obj;
    int rows, norm_size; float eps;
    if (!PyArg_ParseTuple(args, "OOOOiif",
                          &src_obj, &dst_obj, &gamma_obj, &beta_obj,
                          &rows, &norm_size, &eps)) return NULL;

    Py_buffer vs, vd, vg_buf, vb_buf;
    int has_gamma = (gamma_obj != Py_None);
    int has_beta  = (beta_obj  != Py_None);

    if (PyObject_GetBuffer(src_obj, &vs, PyBUF_SIMPLE) < 0) return NULL;
    if (PyObject_GetBuffer(dst_obj, &vd, PyBUF_SIMPLE|PyBUF_WRITABLE) < 0) {
        PyBuffer_Release(&vs); return NULL;
    }
    if (has_gamma && PyObject_GetBuffer(gamma_obj, &vg_buf, PyBUF_SIMPLE) < 0) {
        PyBuffer_Release(&vs); PyBuffer_Release(&vd); return NULL;
    }
    if (has_beta && PyObject_GetBuffer(beta_obj, &vb_buf, PyBUF_SIMPLE) < 0) {
        PyBuffer_Release(&vs); PyBuffer_Release(&vd);
        if (has_gamma) PyBuffer_Release(&vg_buf);
        return NULL;
    }

    const float *src   = (const float*)vs.buf;
    float *dst         = (float*)vd.buf;
    const float *gamma = has_gamma ? (const float*)vg_buf.buf : NULL;
    const float *beta  = has_beta  ? (const float*)vb_buf.buf : NULL;

    int ln_r;
#ifdef _OPENMP
    VP_PRAGMA(omp parallel for schedule(static) if((long long)rows * norm_size >= VP_OMP_THRESHOLD))
#endif
    for (ln_r = 0; ln_r < rows; ln_r++) {
        int r = ln_r;
        const float *row = src + (Py_ssize_t)r * norm_size;
        float *drow      = dst + (Py_ssize_t)r * norm_size;
        float mean, var;
        /* Fused 2-pass: pass 1 computes sum(x) + sum(x^2) simultaneously */
        Py_ssize_t i = 0;
        float s1 = 0.0f, s2 = 0.0f;
#if VP_AVX2
        {
            __m256 vsum  = _mm256_setzero_ps();
            __m256 vsum2 = _mm256_setzero_ps();
            for (; i <= norm_size - 8; i += 8) {
                __m256 vx = _mm256_loadu_ps(row + i);
                vsum  = _mm256_add_ps(vsum, vx);
                vsum2 = _mm256_fmadd_ps(vx, vx, vsum2);
            }
            __m128 lo, hi;
            lo = _mm256_castps256_ps128(vsum);  hi = _mm256_extractf128_ps(vsum, 1);
            lo = _mm_add_ps(lo, hi); lo = _mm_hadd_ps(lo, lo); lo = _mm_hadd_ps(lo, lo);
            s1 = _mm_cvtss_f32(lo);
            lo = _mm256_castps256_ps128(vsum2); hi = _mm256_extractf128_ps(vsum2, 1);
            lo = _mm_add_ps(lo, hi); lo = _mm_hadd_ps(lo, lo); lo = _mm_hadd_ps(lo, lo);
            s2 = _mm_cvtss_f32(lo);
        }
#endif
        for (; i < norm_size; i++) { s1 += row[i]; s2 += row[i] * row[i]; }
        float inv_n = 1.0f / (float)norm_size;
        mean = s1 * inv_n;
        var  = s2 * inv_n - mean * mean;
        if (var < 0.0f) var = 0.0f;  /* guard numerical noise */
        float inv_std = 1.0f / sqrtf(var + eps);
        /* Pass 2: normalize */
        i = 0;
#if VP_AVX2
        {
            __m256 vm  = _mm256_set1_ps(mean);
            __m256 vis = _mm256_set1_ps(inv_std);
            for (; i <= norm_size - 8; i += 8) {
                __m256 x  = _mm256_loadu_ps(row + i);
                __m256 xn = _mm256_mul_ps(_mm256_sub_ps(x, vm), vis);
                if (gamma) xn = _mm256_mul_ps(xn, _mm256_loadu_ps(gamma + i));
                if (beta)  xn = _mm256_add_ps(xn, _mm256_loadu_ps(beta + i));
                _mm256_storeu_ps(drow + i, xn);
            }
        }
#endif
        for (; i < norm_size; i++) {
            float xn = (row[i] - mean) * inv_std;
            if (gamma) xn *= gamma[i];
            if (beta)  xn += beta[i];
            drow[i] = xn;
        }
    }

    if (has_beta)  PyBuffer_Release(&vb_buf);
    if (has_gamma) PyBuffer_Release(&vg_buf);
    PyBuffer_Release(&vd); PyBuffer_Release(&vs);
    Py_RETURN_NONE;
}

/* ── Batch Norm 1D ───────────────────────────────────────────────────────── */
/* Forward: input (N, C). Row-major two-pass AVX2 implementation.
   Pass 1: accumulate sum/sum-of-squares per feature (row-major, cache-friendly).
   Pass 2: normalize + scale/shift with AVX2 FMA.
   Signature: batch_norm_f32(x, out, mean, rstd, gamma, beta, xhat_or_None, N, C, eps) */
static PyObject* py_batch_norm_f32(PyObject *self, PyObject *args) {
    PyObject *x_obj, *out_obj, *mean_obj, *rstd_obj, *gamma_obj, *beta_obj, *xhat_obj;
    int N, C; float eps;
    if (!PyArg_ParseTuple(args, "OOOOOOOiif",
                          &x_obj, &out_obj, &mean_obj, &rstd_obj,
                          &gamma_obj, &beta_obj, &xhat_obj, &N, &C, &eps)) return NULL;
    Py_buffer vx, vo, vm, vr, vg, vb, vxh;
    if (PyObject_GetBuffer(x_obj,    &vx, PyBUF_SIMPLE) < 0) return NULL;
    if (PyObject_GetBuffer(out_obj,  &vo, PyBUF_SIMPLE|PyBUF_WRITABLE) < 0) { PyBuffer_Release(&vx); return NULL; }
    if (PyObject_GetBuffer(mean_obj, &vm, PyBUF_SIMPLE|PyBUF_WRITABLE) < 0) { PyBuffer_Release(&vx); PyBuffer_Release(&vo); return NULL; }
    if (PyObject_GetBuffer(rstd_obj, &vr, PyBUF_SIMPLE|PyBUF_WRITABLE) < 0) { PyBuffer_Release(&vx); PyBuffer_Release(&vo); PyBuffer_Release(&vm); return NULL; }
    int has_g = (gamma_obj != Py_None), has_b = (beta_obj != Py_None);
    int has_xh = (xhat_obj != Py_None);
    if (has_g && PyObject_GetBuffer(gamma_obj, &vg, PyBUF_SIMPLE) < 0) { PyBuffer_Release(&vx); PyBuffer_Release(&vo); PyBuffer_Release(&vm); PyBuffer_Release(&vr); return NULL; }
    if (has_b && PyObject_GetBuffer(beta_obj,  &vb, PyBUF_SIMPLE) < 0) { PyBuffer_Release(&vx); PyBuffer_Release(&vo); PyBuffer_Release(&vm); PyBuffer_Release(&vr); if (has_g) PyBuffer_Release(&vg); return NULL; }
    if (has_xh && PyObject_GetBuffer(xhat_obj, &vxh, PyBUF_SIMPLE|PyBUF_WRITABLE) < 0) { PyBuffer_Release(&vx); PyBuffer_Release(&vo); PyBuffer_Release(&vm); PyBuffer_Release(&vr); if (has_g) PyBuffer_Release(&vg); if (has_b) PyBuffer_Release(&vb); return NULL; }
    const float *x     = (const float*)vx.buf;
    float       *out   = (float*)vo.buf;
    float       *mean  = (float*)vm.buf;
    float       *rstd  = (float*)vr.buf;
    const float *gamma = has_g ? (const float*)vg.buf : NULL;
    const float *beta  = has_b ? (const float*)vb.buf : NULL;
    float       *xhat  = has_xh ? (float*)vxh.buf : NULL;

#if VP_AVX2
    /* AVX2 row-major two-pass: much better cache utilization than column-major */
    float *sum_c = (float*)vp_aligned_alloc(32, (size_t)C * sizeof(float));
    float *ssq_c = (float*)vp_aligned_alloc(32, (size_t)C * sizeof(float));
    if (!sum_c || !ssq_c) {
        if (sum_c) vp_aligned_free(sum_c);
        if (ssq_c) vp_aligned_free(ssq_c);
        PyErr_NoMemory(); goto bn_cleanup;
    }
    memset(sum_c, 0, (size_t)C * sizeof(float));
    memset(ssq_c, 0, (size_t)C * sizeof(float));

    /* Pass 1: accumulate sum and sum-of-squares per feature (row-major, cache-friendly) */
    for (int n = 0; n < N; n++) {
        const float *row = x + (Py_ssize_t)n * C;
        int c = 0;
        for (; c <= C - 8; c += 8) {
            __m256 v   = _mm256_loadu_ps(row + c);
            __m256 s   = _mm256_loadu_ps(sum_c + c);
            __m256 sq  = _mm256_loadu_ps(ssq_c + c);
            _mm256_storeu_ps(sum_c + c, _mm256_add_ps(s, v));
            _mm256_storeu_ps(ssq_c + c, _mm256_fmadd_ps(v, v, sq));
        }
        for (; c < C; c++) { sum_c[c] += row[c]; ssq_c[c] += row[c] * row[c]; }
    }

    /* Compute mean and rstd per feature */
    float inv_N = 1.0f / (float)N;
    {
        int c = 0;
        __m256 vinvN = _mm256_set1_ps(inv_N);
        __m256 veps  = _mm256_set1_ps(eps);
        for (; c <= C - 8; c += 8) {
            __m256 s  = _mm256_loadu_ps(sum_c + c);
            __m256 sq = _mm256_loadu_ps(ssq_c + c);
            __m256 m  = _mm256_mul_ps(s, vinvN);
            __m256 var = _mm256_sub_ps(_mm256_mul_ps(sq, vinvN), _mm256_mul_ps(m, m));
            var = _mm256_max_ps(var, _mm256_setzero_ps());
            __m256 rs = _mm256_rsqrt_ps(_mm256_add_ps(var, veps));
            /* One Newton-Raphson refinement for rsqrt accuracy */
            __m256 half = _mm256_set1_ps(0.5f);
            __m256 three = _mm256_set1_ps(3.0f);
            rs = _mm256_mul_ps(half, _mm256_mul_ps(rs, _mm256_fnmadd_ps(_mm256_mul_ps(rs, rs), _mm256_add_ps(var, veps), three)));
            _mm256_storeu_ps(mean + c, m);
            _mm256_storeu_ps(rstd + c, rs);
        }
        for (; c < C; c++) {
            float m = sum_c[c] * inv_N;
            float var = ssq_c[c] * inv_N - m * m;
            if (var < 0.0f) var = 0.0f;
            mean[c] = m;
            rstd[c] = 1.0f / sqrtf(var + eps);
        }
    }
    vp_aligned_free(sum_c); vp_aligned_free(ssq_c);

    /* Pass 2: normalize + optional scale/shift (row-major, cache-friendly) */
    for (int n = 0; n < N; n++) {
        const float *row   = x   + (Py_ssize_t)n * C;
        float       *orow  = out + (Py_ssize_t)n * C;
        float       *xhrow = xhat ? xhat + (Py_ssize_t)n * C : NULL;
        int c = 0;
        for (; c <= C - 8; c += 8) {
            __m256 v  = _mm256_loadu_ps(row + c);
            __m256 m  = _mm256_loadu_ps(mean + c);
            __m256 rs = _mm256_loadu_ps(rstd + c);
            __m256 xh = _mm256_mul_ps(_mm256_sub_ps(v, m), rs);
            if (xhrow) _mm256_storeu_ps(xhrow + c, xh);
            if (gamma && beta) {
                __m256 g = _mm256_loadu_ps(gamma + c);
                __m256 b = _mm256_loadu_ps(beta  + c);
                xh = _mm256_fmadd_ps(xh, g, b);
            }
            _mm256_storeu_ps(orow + c, xh);
        }
        for (; c < C; c++) {
            float xh = (row[c] - mean[c]) * rstd[c];
            if (xhrow) xhrow[c] = xh;
            orow[c] = gamma ? gamma[c] * xh + beta[c] : xh;
        }
    }
    goto bn_done;
bn_cleanup:;
#endif /* VP_AVX2 */

    /* Scalar fallback (column-major) */
    {
        float inv_N2 = 1.0f / (float)N;
        for (int c = 0; c < C; c++) {
            float s = 0.0f;
            for (int n = 0; n < N; n++) s += x[(Py_ssize_t)n * C + c];
            float m = s * inv_N2;
            float v = 0.0f;
            for (int n = 0; n < N; n++) { float d = x[(Py_ssize_t)n * C + c] - m; v += d * d; }
            float rs = 1.0f / sqrtf(v * inv_N2 + eps);
            mean[c] = m; rstd[c] = rs;
            float g = has_g ? gamma[c] : 1.0f;
            float b = has_b ? beta[c]  : 0.0f;
            for (int n = 0; n < N; n++) {
                Py_ssize_t idx = (Py_ssize_t)n * C + c;
                float xh = (x[idx] - m) * rs;
                if (xhat) xhat[idx] = xh;
                out[idx] = g * xh + b;
            }
        }
    }

#if VP_AVX2
bn_done:;
#endif
    if (has_xh) PyBuffer_Release(&vxh);
    if (has_b) PyBuffer_Release(&vb);
    if (has_g) PyBuffer_Release(&vg);
    PyBuffer_Release(&vr); PyBuffer_Release(&vm); PyBuffer_Release(&vo); PyBuffer_Release(&vx);
    Py_RETURN_NONE;
}

/* Update running mean and variance from per-batch mean/rstd.
   Signature: bn_update_running_f32(mean_buf, rstd_buf, rm_buf, rv_buf, C, momentum, eps, N)
   rv_buf updated with Bessel-corrected variance (unbiased estimator). */
static PyObject* py_bn_update_running_f32(PyObject *self, PyObject *args) {
    PyObject *mean_obj, *rstd_obj, *rm_obj, *rv_obj;
    int C, N; float momentum, eps;
    if (!PyArg_ParseTuple(args, "OOOOiffi", &mean_obj, &rstd_obj, &rm_obj, &rv_obj,
                          &C, &momentum, &eps, &N)) return NULL;
    Py_buffer vm, vrs, vrm, vrv;
    if (PyObject_GetBuffer(mean_obj, &vm,  PyBUF_SIMPLE) < 0) return NULL;
    if (PyObject_GetBuffer(rstd_obj, &vrs, PyBUF_SIMPLE) < 0) { PyBuffer_Release(&vm); return NULL; }
    if (PyObject_GetBuffer(rm_obj,   &vrm, PyBUF_SIMPLE|PyBUF_WRITABLE) < 0) { PyBuffer_Release(&vm); PyBuffer_Release(&vrs); return NULL; }
    if (PyObject_GetBuffer(rv_obj,   &vrv, PyBUF_SIMPLE|PyBUF_WRITABLE) < 0) { PyBuffer_Release(&vm); PyBuffer_Release(&vrs); PyBuffer_Release(&vrm); return NULL; }
    const float *mean = (const float*)vm.buf;
    const float *rstd = (const float*)vrs.buf;
    float       *rm   = (float*)vrm.buf;
    float       *rv   = (float*)vrv.buf;
    float one_m = 1.0f - momentum;
    float scale_var = (N > 1) ? (float)N / (float)(N - 1) : 1.0f;
#if VP_AVX2
    __m256 vmom  = _mm256_set1_ps(momentum);
    __m256 v1m   = _mm256_set1_ps(one_m);
    __m256 vsv   = _mm256_set1_ps(scale_var);
    __m256 veps  = _mm256_set1_ps(eps);
    int c = 0;
    for (; c <= C - 8; c += 8) {
        __m256 m   = _mm256_loadu_ps(mean + c);
        __m256 rs  = _mm256_loadu_ps(rstd + c);
        /* var = 1/(rstd^2) - eps */
        __m256 var = _mm256_sub_ps(_mm256_rcp_ps(_mm256_mul_ps(rs, rs)), veps);
        var = _mm256_max_ps(var, _mm256_setzero_ps());
        /* new_rm = one_m * rm + momentum * m */
        __m256 new_rm = _mm256_fmadd_ps(vmom, m, _mm256_mul_ps(v1m, _mm256_loadu_ps(rm + c)));
        /* new_rv = one_m * rv + momentum * var * scale_var */
        __m256 new_rv = _mm256_fmadd_ps(vmom, _mm256_mul_ps(var, vsv), _mm256_mul_ps(v1m, _mm256_loadu_ps(rv + c)));
        _mm256_storeu_ps(rm + c, new_rm);
        _mm256_storeu_ps(rv + c, new_rv);
    }
    for (; c < C; c++) {
        float var_i = 1.0f / (rstd[c] * rstd[c]) - eps;
        if (var_i < 0.0f) var_i = 0.0f;
        rm[c] = one_m * rm[c] + momentum * mean[c];
        rv[c] = one_m * rv[c] + momentum * var_i * scale_var;
    }
#else
    for (int c = 0; c < C; c++) {
        float var_i = 1.0f / (rstd[c] * rstd[c]) - eps;
        if (var_i < 0.0f) var_i = 0.0f;
        rm[c] = one_m * rm[c] + momentum * mean[c];
        rv[c] = one_m * rv[c] + momentum * var_i * scale_var;
    }
#endif
    PyBuffer_Release(&vrv); PyBuffer_Release(&vrm); PyBuffer_Release(&vrs); PyBuffer_Release(&vm);
    Py_RETURN_NONE;
}

/* Backward: dy (N,C), x_hat (N,C), rstd (C), gamma (C) -> dx (N,C), dgamma (C), dbeta (C) */
static PyObject* py_batch_norm_backward_f32(PyObject *self, PyObject *args) {
    PyObject *dy_obj, *xhat_obj, *rstd_obj, *gamma_obj, *dx_obj, *dg_obj, *db_obj;
    int N, C;
    if (!PyArg_ParseTuple(args, "OOOOOOOii",
                          &dy_obj, &xhat_obj, &rstd_obj, &gamma_obj,
                          &dx_obj, &dg_obj, &db_obj, &N, &C)) return NULL;
    Py_buffer vdy, vxh, vrs, vgm, vdx, vdg, vdb;
    if (PyObject_GetBuffer(dy_obj,    &vdy, PyBUF_SIMPLE) < 0) return NULL;
    if (PyObject_GetBuffer(xhat_obj,  &vxh, PyBUF_SIMPLE) < 0) { PyBuffer_Release(&vdy); return NULL; }
    if (PyObject_GetBuffer(rstd_obj,  &vrs, PyBUF_SIMPLE) < 0) { PyBuffer_Release(&vdy); PyBuffer_Release(&vxh); return NULL; }
    int has_g = (gamma_obj != Py_None);
    if (has_g && PyObject_GetBuffer(gamma_obj, &vgm, PyBUF_SIMPLE) < 0) { PyBuffer_Release(&vdy); PyBuffer_Release(&vxh); PyBuffer_Release(&vrs); return NULL; }
    if (PyObject_GetBuffer(dx_obj, &vdx, PyBUF_SIMPLE|PyBUF_WRITABLE) < 0) { PyBuffer_Release(&vdy); PyBuffer_Release(&vxh); PyBuffer_Release(&vrs); if (has_g) PyBuffer_Release(&vgm); return NULL; }
    if (PyObject_GetBuffer(dg_obj, &vdg, PyBUF_SIMPLE|PyBUF_WRITABLE) < 0) { PyBuffer_Release(&vdy); PyBuffer_Release(&vxh); PyBuffer_Release(&vrs); if (has_g) PyBuffer_Release(&vgm); PyBuffer_Release(&vdx); return NULL; }
    if (PyObject_GetBuffer(db_obj, &vdb, PyBUF_SIMPLE|PyBUF_WRITABLE) < 0) { PyBuffer_Release(&vdy); PyBuffer_Release(&vxh); PyBuffer_Release(&vrs); if (has_g) PyBuffer_Release(&vgm); PyBuffer_Release(&vdx); PyBuffer_Release(&vdg); return NULL; }
    const float *dy   = (const float*)vdy.buf;
    const float *xhat = (const float*)vxh.buf;
    const float *rstd = (const float*)vrs.buf;
    const float *gam  = has_g ? (const float*)vgm.buf : NULL;
    float *dx   = (float*)vdx.buf;
    float *dgam = (float*)vdg.buf;
    float *dbeta= (float*)vdb.buf;
    float inv_N = 1.0f / (float)N;
    for (int c = 0; c < C; c++) {
        float g = has_g ? gam[c] : 1.0f;
        float rs = rstd[c];
        /* accumulate dgamma and dbeta */
        float dg_acc = 0.0f, db_acc = 0.0f;
        float sum_dy = 0.0f, sum_dy_xhat = 0.0f;
        for (int n = 0; n < N; n++) {
            float d = dy[(Py_ssize_t)n * C + c];
            float xh = xhat[(Py_ssize_t)n * C + c];
            dg_acc += d * xh; db_acc += d;
            sum_dy += d; sum_dy_xhat += d * xh;
        }
        dgam[c]  = dg_acc;
        dbeta[c] = db_acc;
        float m_dy = sum_dy * inv_N;
        float m_dy_xhat = sum_dy_xhat * inv_N;
        for (int n = 0; n < N; n++) {
            float d  = dy[(Py_ssize_t)n * C + c];
            float xh = xhat[(Py_ssize_t)n * C + c];
            dx[(Py_ssize_t)n * C + c] = g * rs * (d - m_dy - xh * m_dy_xhat);
        }
    }
    PyBuffer_Release(&vdb); PyBuffer_Release(&vdg); PyBuffer_Release(&vdx);
    if (has_g) PyBuffer_Release(&vgm);
    PyBuffer_Release(&vrs); PyBuffer_Release(&vxh); PyBuffer_Release(&vdy);
    Py_RETURN_NONE;
}

/* ── RMS Norm (used in LLaMA-style transformers) ─────────────────────────── */
static PyObject* py_rms_norm_f32(PyObject *self, PyObject *args) {
    PyObject *src_obj, *dst_obj, *weight_obj;
    int rows, norm_size; float eps;
    if (!PyArg_ParseTuple(args, "OOOiif",
                          &src_obj, &dst_obj, &weight_obj, &rows, &norm_size, &eps)) return NULL;
    Py_buffer vs, vd, vw;
    int has_w = (weight_obj != Py_None);
    if (PyObject_GetBuffer(src_obj, &vs, PyBUF_SIMPLE) < 0) return NULL;
    if (PyObject_GetBuffer(dst_obj, &vd, PyBUF_SIMPLE|PyBUF_WRITABLE) < 0) {
        PyBuffer_Release(&vs); return NULL;
    }
    if (has_w && PyObject_GetBuffer(weight_obj, &vw, PyBUF_SIMPLE) < 0) {
        PyBuffer_Release(&vs); PyBuffer_Release(&vd); return NULL;
    }
    const float *src    = (const float*)vs.buf;
    float *dst          = (float*)vd.buf;
    const float *weight = has_w ? (const float*)vw.buf : NULL;
    for (int r = 0; r < rows; r++) {
        const float *row = src + (Py_ssize_t)r * norm_size;
        float *drow      = dst + (Py_ssize_t)r * norm_size;
        /* E[x^2] via AVX2 */
        float ss = 0.0f;
        Py_ssize_t i = 0;
#if VP_AVX2
        __m256 vacc = _mm256_setzero_ps();
        for (; i <= norm_size - 8; i += 8) {
            __m256 x = _mm256_loadu_ps(row + i);
            vacc = _mm256_fmadd_ps(x, x, vacc);
        }
        __m128 lo = _mm256_castps256_ps128(vacc);
        __m128 hi = _mm256_extractf128_ps(vacc, 1);
        lo = _mm_add_ps(lo, hi); lo = _mm_hadd_ps(lo, lo); lo = _mm_hadd_ps(lo, lo);
        ss = _mm_cvtss_f32(lo);
#endif
        for (; i < norm_size; i++) ss += row[i] * row[i];
        float inv_rms = 1.0f / sqrtf(ss / (float)norm_size + eps);
        i = 0;
#if VP_AVX2
        __m256 vir = _mm256_set1_ps(inv_rms);
        for (; i <= norm_size - 8; i += 8) {
            __m256 x  = _mm256_mul_ps(_mm256_loadu_ps(row + i), vir);
            if (weight) x = _mm256_mul_ps(x, _mm256_loadu_ps(weight + i));
            _mm256_storeu_ps(drow + i, x);
        }
#endif
        for (; i < norm_size; i++) {
            float x = row[i] * inv_rms;
            drow[i] = weight ? x * weight[i] : x;
        }
    }
    if (has_w) PyBuffer_Release(&vw);
    PyBuffer_Release(&vd); PyBuffer_Release(&vs);
    Py_RETURN_NONE;
}

/* ── Fused Linear + ReLU ─────────────────────────────────────────────────── */
/* ── Transpose (cache-oblivious blocked) ──────────────────────────────────── */
/* AVX2 8×8 in-register transpose.
 * Load 8 rows × 8 floats, transpose in-place using 16 shuffles, store 8 columns. */
#if VP_AVX2
static VP_INLINE void vp_transpose_8x8(
    const float* VP_RESTRICT src, int src_stride,
    float*       VP_RESTRICT dst, int dst_stride)
{
    /* Load 8 rows of 8 floats each */
    __m256 r0 = _mm256_loadu_ps(src + 0 * src_stride);
    __m256 r1 = _mm256_loadu_ps(src + 1 * src_stride);
    __m256 r2 = _mm256_loadu_ps(src + 2 * src_stride);
    __m256 r3 = _mm256_loadu_ps(src + 3 * src_stride);
    __m256 r4 = _mm256_loadu_ps(src + 4 * src_stride);
    __m256 r5 = _mm256_loadu_ps(src + 5 * src_stride);
    __m256 r6 = _mm256_loadu_ps(src + 6 * src_stride);
    __m256 r7 = _mm256_loadu_ps(src + 7 * src_stride);
    /* Unpack pairs into interleaved lo/hi halves */
    __m256 t0 = _mm256_unpacklo_ps(r0, r1);
    __m256 t1 = _mm256_unpackhi_ps(r0, r1);
    __m256 t2 = _mm256_unpacklo_ps(r2, r3);
    __m256 t3 = _mm256_unpackhi_ps(r2, r3);
    __m256 t4 = _mm256_unpacklo_ps(r4, r5);
    __m256 t5 = _mm256_unpackhi_ps(r4, r5);
    __m256 t6 = _mm256_unpacklo_ps(r6, r7);
    __m256 t7 = _mm256_unpackhi_ps(r6, r7);
    /* Shuffle 32-bit groups */
    __m256 s0 = _mm256_shuffle_ps(t0, t2, 0x44);
    __m256 s1 = _mm256_shuffle_ps(t0, t2, 0xEE);
    __m256 s2 = _mm256_shuffle_ps(t1, t3, 0x44);
    __m256 s3 = _mm256_shuffle_ps(t1, t3, 0xEE);
    __m256 s4 = _mm256_shuffle_ps(t4, t6, 0x44);
    __m256 s5 = _mm256_shuffle_ps(t4, t6, 0xEE);
    __m256 s6 = _mm256_shuffle_ps(t5, t7, 0x44);
    __m256 s7 = _mm256_shuffle_ps(t5, t7, 0xEE);
    /* Permute 128-bit lanes to bring lo/hi into correct output rows */
    _mm256_storeu_ps(dst + 0 * dst_stride, _mm256_permute2f128_ps(s0, s4, 0x20));
    _mm256_storeu_ps(dst + 1 * dst_stride, _mm256_permute2f128_ps(s1, s5, 0x20));
    _mm256_storeu_ps(dst + 2 * dst_stride, _mm256_permute2f128_ps(s2, s6, 0x20));
    _mm256_storeu_ps(dst + 3 * dst_stride, _mm256_permute2f128_ps(s3, s7, 0x20));
    _mm256_storeu_ps(dst + 4 * dst_stride, _mm256_permute2f128_ps(s0, s4, 0x31));
    _mm256_storeu_ps(dst + 5 * dst_stride, _mm256_permute2f128_ps(s1, s5, 0x31));
    _mm256_storeu_ps(dst + 6 * dst_stride, _mm256_permute2f128_ps(s2, s6, 0x31));
    _mm256_storeu_ps(dst + 7 * dst_stride, _mm256_permute2f128_ps(s3, s7, 0x31));
}
#endif

#define TRANSPOSE_TILE 64
static PyObject* py_transpose_f32(PyObject *self, PyObject *args) {
    PyObject *src_obj, *dst_obj; int rows, cols;
    if (!PyArg_ParseTuple(args, "OOii", &src_obj, &dst_obj, &rows, &cols)) return NULL;
    Py_buffer vs, vd;
    if (PyObject_GetBuffer(src_obj, &vs, PyBUF_SIMPLE) < 0) return NULL;
    if (PyObject_GetBuffer(dst_obj, &vd, PyBUF_SIMPLE|PyBUF_WRITABLE) < 0) {
        PyBuffer_Release(&vs); return NULL;
    }
    const float *src = (const float*)vs.buf;
    float *dst       = (float*)vd.buf;
    int tiles_r = (rows + TRANSPOSE_TILE - 1) / TRANSPOSE_TILE;
    int tiles_c = (cols + TRANSPOSE_TILE - 1) / TRANSPOSE_TILE;
    int ntiles  = tiles_r * tiles_c;
    int tile_idx;
#ifdef _OPENMP
    VP_PRAGMA(omp parallel for schedule(static) if(ntiles > 4))
    for (tile_idx = 0; tile_idx < ntiles; tile_idx++) {
        int ii = (tile_idx / tiles_c) * TRANSPOSE_TILE;
        int jj = (tile_idx % tiles_c) * TRANSPOSE_TILE;
#else
    for (int ii = 0; ii < rows; ii += TRANSPOSE_TILE)
    for (int jj = 0; jj < cols; jj += TRANSPOSE_TILE) {
#endif
        int imax = ii + TRANSPOSE_TILE < rows ? ii + TRANSPOSE_TILE : rows;
        int jmax = jj + TRANSPOSE_TILE < cols ? jj + TRANSPOSE_TILE : cols;
        int ti = ii, tj = jj;
#if VP_AVX2
        /* Fast path: 8×8 AVX2 blocks within each tile */
        for (ti = ii; ti + 8 <= imax; ti += 8) {
            int tj2 = jj;
            for (; tj2 + 8 <= jmax; tj2 += 8) {
                vp_transpose_8x8(
                    src + (Py_ssize_t)ti * cols + tj2, cols,
                    dst + (Py_ssize_t)tj2 * rows + ti, rows);
            }
            /* Scalar tail for remaining cols */
            for (int i = ti; i < ti + 8; i++)
                for (int j = tj2; j < jmax; j++)
                    dst[(Py_ssize_t)j * rows + i] = src[(Py_ssize_t)i * cols + j];
        }
        /* Scalar tail for remaining rows */
        for (int i = ti; i < imax; i++)
            for (int j = jj; j < jmax; j++)
                dst[(Py_ssize_t)j * rows + i] = src[(Py_ssize_t)i * cols + j];
#else
        for (int i = ti; i < imax; i++)
            for (int j = tj; j < jmax; j++)
                dst[(Py_ssize_t)j * rows + i] = src[(Py_ssize_t)i * cols + j];
#endif
    }
    PyBuffer_Release(&vs); PyBuffer_Release(&vd);
    Py_RETURN_NONE;
}

/* ── gather_3d_f32: materialize a non-contiguous 3D strided view ────────── */
/* ── Axial reductions: sum/max/min along axis 0 or 1 ─────────────────────── */
/* axis=1: sum across cols → dst[r] = sum(src[r,:])    shape [rows] */
/* axis=0: sum down rows  → dst[c] = sum(src[:,c])     shape [cols] */
static PyObject* py_sum_axis_f32(PyObject *self, PyObject *args) {
    PyObject *src_obj, *dst_obj; int rows, cols, axis;
    if (!PyArg_ParseTuple(args, "OOiii", &src_obj, &dst_obj, &rows, &cols, &axis)) return NULL;
    Py_buffer vs, vd;
    if (PyObject_GetBuffer(src_obj, &vs, PyBUF_SIMPLE) < 0) return NULL;
    if (PyObject_GetBuffer(dst_obj, &vd, PyBUF_SIMPLE|PyBUF_WRITABLE) < 0) {
        PyBuffer_Release(&vs); return NULL;
    }
    const float *src = (const float*)vs.buf;
    float *dst       = (float*)vd.buf;
    if (axis == 1) {
        /* sum each row */
        for (int r = 0; r < rows; r++)
            dst[r] = vp_sum_f32_kernel(src + (Py_ssize_t)r * cols, cols);
    } else {
        /* sum each column — cache-friendly 4-row batching reduces dst load/store by 4x */
        memset(dst, 0, (size_t)cols * sizeof(float));
#if VP_AVX2
        int r = 0;
        for (; r <= rows - 4; r += 4) {
            const float *r0 = src + (Py_ssize_t)r * cols;
            const float *r1 = r0 + cols;
            const float *r2 = r1 + cols;
            const float *r3 = r2 + cols;
            /* Prefetch next block of 4 rows into L2 */
            if (r + 8 < rows) {
                _mm_prefetch((char*)(src + (Py_ssize_t)(r+4) * cols), _MM_HINT_T1);
                _mm_prefetch((char*)(src + (Py_ssize_t)(r+6) * cols), _MM_HINT_T1);
            }
            Py_ssize_t j = 0;
            for (; j <= cols - 8; j += 8) {
                __m256 d = _mm256_loadu_ps(dst + j);
                d = _mm256_add_ps(d, _mm256_loadu_ps(r0 + j));
                d = _mm256_add_ps(d, _mm256_loadu_ps(r1 + j));
                d = _mm256_add_ps(d, _mm256_loadu_ps(r2 + j));
                d = _mm256_add_ps(d, _mm256_loadu_ps(r3 + j));
                _mm256_storeu_ps(dst + j, d);
            }
            for (; j < cols; j++) dst[j] += r0[j] + r1[j] + r2[j] + r3[j];
        }
        for (; r < rows; r++) {
            const float *row = src + (Py_ssize_t)r * cols;
            Py_ssize_t j = 0;
            for (; j <= cols - 8; j += 8)
                _mm256_storeu_ps(dst + j,
                    _mm256_add_ps(_mm256_loadu_ps(dst + j), _mm256_loadu_ps(row + j)));
            for (; j < cols; j++) dst[j] += row[j];
        }
#else
        for (int r = 0; r < rows; r++) {
            const float *row = src + (Py_ssize_t)r * cols;
            for (Py_ssize_t j = 0; j < cols; j++) dst[j] += row[j];
        }
#endif
    }
    PyBuffer_Release(&vs); PyBuffer_Release(&vd);
    Py_RETURN_NONE;
}

static PyObject* py_max_axis_f32(PyObject *self, PyObject *args) {
    PyObject *src_obj, *dst_obj; int rows, cols, axis;
    if (!PyArg_ParseTuple(args, "OOiii", &src_obj, &dst_obj, &rows, &cols, &axis)) return NULL;
    Py_buffer vs, vd;
    if (PyObject_GetBuffer(src_obj, &vs, PyBUF_SIMPLE) < 0) return NULL;
    if (PyObject_GetBuffer(dst_obj, &vd, PyBUF_SIMPLE|PyBUF_WRITABLE) < 0) {
        PyBuffer_Release(&vs); return NULL;
    }
    const float *src = (const float*)vs.buf;
    float *dst       = (float*)vd.buf;
    if (axis == 1) {
        for (int r = 0; r < rows; r++)
            dst[r] = vp_max_f32_kernel(src + (Py_ssize_t)r * cols, cols);
    } else {
        for (int j = 0; j < cols; j++) dst[j] = -INFINITY;
#if VP_AVX2
        int r = 0;
        for (; r <= rows - 4; r += 4) {
            const float *r0 = src + (Py_ssize_t)r * cols;
            const float *r1 = r0 + cols, *r2 = r1 + cols, *r3 = r2 + cols;
            Py_ssize_t j = 0;
            for (; j <= cols - 8; j += 8) {
                __m256 d = _mm256_loadu_ps(dst + j);
                d = vpm_maximum(d, _mm256_loadu_ps(r0 + j));
                d = vpm_maximum(d, _mm256_loadu_ps(r1 + j));
                d = vpm_maximum(d, _mm256_loadu_ps(r2 + j));
                d = vpm_maximum(d, _mm256_loadu_ps(r3 + j));
                _mm256_storeu_ps(dst + j, d);
            }
            for (; j < cols; j++) {
                float v = dst[j]; if (v != v) continue;
                if (!(r0[j]<=v)) v=r0[j]; if (!(r1[j]<=v)) v=r1[j];
                if (!(r2[j]<=v)) v=r2[j]; if (!(r3[j]<=v)) v=r3[j];
                dst[j] = v;
            }
        }
        for (; r < rows; r++) {
            const float *row = src + (Py_ssize_t)r * cols;
            Py_ssize_t j = 0;
            for (; j <= cols - 8; j += 8)
                _mm256_storeu_ps(dst + j, vpm_maximum(_mm256_loadu_ps(dst + j),
                                                         _mm256_loadu_ps(row + j)));
            for (; j < cols; j++) if (row[j] > dst[j] || row[j] != row[j]) dst[j] = row[j];
        }
#else
        for (int r = 0; r < rows; r++) {
            const float *row = src + (Py_ssize_t)r * cols;
            for (Py_ssize_t j = 0; j < cols; j++) if (row[j] > dst[j] || row[j] != row[j]) dst[j] = row[j];
        }
#endif
    }
    PyBuffer_Release(&vs); PyBuffer_Release(&vd);
    Py_RETURN_NONE;
}

/* ── Where / conditional select ───────────────────────────────────────────── */
/* ── Comparison ops (return 1.0 or 0.0 float mask) ─────────────────────── */
#if VP_AVX2
#define CMP_OP_AVX2(NAME, AVX_CMP, SCALAR_CMP)                                \
static PyObject* py_##NAME##_f32(PyObject *self, PyObject *args) {            \
    PyObject *a_obj, *b_obj, *dst_obj;                                        \
    if (!PyArg_ParseTuple(args, "OOO", &a_obj, &b_obj, &dst_obj)) return NULL;\
    Py_buffer va, vb, vd;                                                     \
    if (PyObject_GetBuffer(a_obj,   &va, PyBUF_SIMPLE)            < 0) return NULL; \
    if (PyObject_GetBuffer(b_obj,   &vb, PyBUF_SIMPLE)            < 0) { PyBuffer_Release(&va); return NULL; } \
    if (PyObject_GetBuffer(dst_obj, &vd, PyBUF_SIMPLE|PyBUF_WRITABLE) < 0) { \
        PyBuffer_Release(&va); PyBuffer_Release(&vb); return NULL; }          \
    const float *a = (const float*)va.buf;                                    \
    const float *b = (const float*)vb.buf;                                    \
    float *dst     = (float*)vd.buf;                                          \
    Py_ssize_t n = va.len / sizeof(float), i = 0;                             \
    const __m256 one = _mm256_set1_ps(1.0f);                                  \
    const __m256 zer = _mm256_setzero_ps();                                   \
    for (; i <= n - 8; i += 8) {                                              \
        __m256 mask = _mm256_cmp_ps(_mm256_loadu_ps(a+i),_mm256_loadu_ps(b+i),(AVX_CMP)); \
        _mm256_storeu_ps(dst + i, _mm256_blendv_ps(zer, one, mask));          \
    }                                                                         \
    for (; i < n; i++) dst[i] = (a[i] SCALAR_CMP b[i]) ? 1.0f : 0.0f;       \
    PyBuffer_Release(&va); PyBuffer_Release(&vb); PyBuffer_Release(&vd);      \
    Py_RETURN_NONE; \
}
#else
#define CMP_OP_AVX2(NAME, AVX_CMP, SCALAR_CMP)                                \
static PyObject* py_##NAME##_f32(PyObject *self, PyObject *args) {            \
    PyObject *a_obj, *b_obj, *dst_obj;                                        \
    if (!PyArg_ParseTuple(args, "OOO", &a_obj, &b_obj, &dst_obj)) return NULL;\
    Py_buffer va, vb, vd;                                                     \
    if (PyObject_GetBuffer(a_obj,   &va, PyBUF_SIMPLE)            < 0) return NULL; \
    if (PyObject_GetBuffer(b_obj,   &vb, PyBUF_SIMPLE)            < 0) { PyBuffer_Release(&va); return NULL; } \
    if (PyObject_GetBuffer(dst_obj, &vd, PyBUF_SIMPLE|PyBUF_WRITABLE) < 0) { \
        PyBuffer_Release(&va); PyBuffer_Release(&vb); return NULL; }          \
    const float *a = (const float*)va.buf;                                    \
    const float *b = (const float*)vb.buf;                                    \
    float *dst     = (float*)vd.buf;                                          \
    Py_ssize_t n = va.len / sizeof(float);                                    \
    for (Py_ssize_t i = 0; i < n; i++) dst[i] = (a[i] SCALAR_CMP b[i]) ? 1.0f : 0.0f; \
    PyBuffer_Release(&va); PyBuffer_Release(&vb); PyBuffer_Release(&vd);      \
    Py_RETURN_NONE; \
}
#endif
CMP_OP_AVX2(eq,  _CMP_EQ_OS,  ==)
CMP_OP_AVX2(ne,  _CMP_NEQ_UQ, !=)
CMP_OP_AVX2(lt,  _CMP_LT_OS,  <)
CMP_OP_AVX2(le,  _CMP_LE_OS,  <=)
CMP_OP_AVX2(gt,  _CMP_GT_OS,  >)
CMP_OP_AVX2(ge,  _CMP_GE_OS,  >=)

/* ── Activation backward passes ─────────────────────────────────────────── */
/* relu_backward: grad_input = grad_output * (output > 0) */
static PyObject* py_relu_backward_f32(PyObject *self, PyObject *args) {
    PyObject *go_obj, *out_obj, *gi_obj;
    if (!PyArg_ParseTuple(args, "OOO", &go_obj, &out_obj, &gi_obj)) return NULL;
    Py_buffer vgo, vo, vgi;
    if (PyObject_GetBuffer(go_obj,  &vgo, PyBUF_SIMPLE)            < 0) return NULL;
    if (PyObject_GetBuffer(out_obj, &vo,  PyBUF_SIMPLE)            < 0) { PyBuffer_Release(&vgo); return NULL; }
    if (PyObject_GetBuffer(gi_obj,  &vgi, PyBUF_SIMPLE|PyBUF_WRITABLE) < 0) {
        PyBuffer_Release(&vgo); PyBuffer_Release(&vo); return NULL;
    }
    const float *go  = (const float*)vgo.buf;
    const float *out = (const float*)vo.buf;
    float *gi        = (float*)vgi.buf;
    Py_ssize_t n = vgo.len / sizeof(float), i = 0;
#if VP_AVX2
    const __m256 zero = _mm256_setzero_ps();
    for (; i <= n - 8; i += 8) {
        __m256 mask = _mm256_cmp_ps(_mm256_loadu_ps(out + i), zero, _CMP_GT_OS);
        _mm256_storeu_ps(gi + i, _mm256_and_ps(_mm256_loadu_ps(go + i), mask));
    }
#endif
    for (; i < n; i++) gi[i] = out[i] > 0.0f ? go[i] : 0.0f;
    PyBuffer_Release(&vgo); PyBuffer_Release(&vo); PyBuffer_Release(&vgi);
    Py_RETURN_NONE;
}

/* sigmoid_backward: grad = go * sigmoid_out * (1 - sigmoid_out) */
static PyObject* py_sigmoid_backward_f32(PyObject *self, PyObject *args) {
    PyObject *go_obj, *out_obj, *gi_obj;
    if (!PyArg_ParseTuple(args, "OOO", &go_obj, &out_obj, &gi_obj)) return NULL;
    Py_buffer vgo, vo, vgi;
    if (PyObject_GetBuffer(go_obj,  &vgo, PyBUF_SIMPLE)            < 0) return NULL;
    if (PyObject_GetBuffer(out_obj, &vo,  PyBUF_SIMPLE)            < 0) { PyBuffer_Release(&vgo); return NULL; }
    if (PyObject_GetBuffer(gi_obj,  &vgi, PyBUF_SIMPLE|PyBUF_WRITABLE) < 0) {
        PyBuffer_Release(&vgo); PyBuffer_Release(&vo); return NULL;
    }
    const float *go  = (const float*)vgo.buf;
    const float *out = (const float*)vo.buf;
    float *gi        = (float*)vgi.buf;
    Py_ssize_t n = vgo.len / sizeof(float), i = 0;
#if VP_AVX2
    const __m256 one = _mm256_set1_ps(1.0f);
    for (; i <= n - 8; i += 8) {
        __m256 s  = _mm256_loadu_ps(out + i);
        __m256 ds = _mm256_mul_ps(s, _mm256_sub_ps(one, s));
        _mm256_storeu_ps(gi + i, _mm256_mul_ps(_mm256_loadu_ps(go + i), ds));
    }
#endif
    for (; i < n; i++) { float s = out[i]; gi[i] = go[i] * s * (1.0f - s); }
    PyBuffer_Release(&vgo); PyBuffer_Release(&vo); PyBuffer_Release(&vgi);
    Py_RETURN_NONE;
}

/* tanh_backward: grad = go * (1 - tanh_out^2) */
static PyObject* py_tanh_backward_f32(PyObject *self, PyObject *args) {
    PyObject *go_obj, *out_obj, *gi_obj;
    if (!PyArg_ParseTuple(args, "OOO", &go_obj, &out_obj, &gi_obj)) return NULL;
    Py_buffer vgo, vo, vgi;
    if (PyObject_GetBuffer(go_obj,  &vgo, PyBUF_SIMPLE)            < 0) return NULL;
    if (PyObject_GetBuffer(out_obj, &vo,  PyBUF_SIMPLE)            < 0) { PyBuffer_Release(&vgo); return NULL; }
    if (PyObject_GetBuffer(gi_obj,  &vgi, PyBUF_SIMPLE|PyBUF_WRITABLE) < 0) {
        PyBuffer_Release(&vgo); PyBuffer_Release(&vo); return NULL;
    }
    const float *go  = (const float*)vgo.buf;
    const float *out = (const float*)vo.buf;
    float *gi        = (float*)vgi.buf;
    Py_ssize_t n = vgo.len / sizeof(float), i = 0;
#if VP_AVX2
    const __m256 one = _mm256_set1_ps(1.0f);
    for (; i <= n - 8; i += 8) {
        __m256 t  = _mm256_loadu_ps(out + i);
        __m256 dt = _mm256_fnmadd_ps(t, t, one); /* 1 - t^2 */
        _mm256_storeu_ps(gi + i, _mm256_mul_ps(_mm256_loadu_ps(go + i), dt));
    }
#endif
    for (; i < n; i++) { float t = out[i]; gi[i] = go[i] * (1.0f - t * t); }
    PyBuffer_Release(&vgo); PyBuffer_Release(&vo); PyBuffer_Release(&vgi);
    Py_RETURN_NONE;
}

/* ── Element-wise pow: dst = a^b (both tensors) ──────────────────────────── */
static PyObject* py_pow_f32(PyObject *self, PyObject *args) { return _binary_f32(self, args, vp_pow_f32_kernel); }
static PyObject* py_atan2_f32(PyObject *self, PyObject *args) { return _binary_f32(self, args, vp_atan2_f32_kernel); }
static PyObject* py_hypot_f32(PyObject *self, PyObject *args) { return _binary_f32(self, args, vp_hypot_f32_kernel); }

/* ── Cross-entropy loss (fused NLL + log_softmax) ────────────────────────── */
/* ══════════════════════════════════════════════════════════════════════════════
 * OPTIMIZER KERNELS — fused single-pass AVX2
 * ══════════════════════════════════════════════════════════════════════════════
 *
 * adam_step_f32: fused AdamW parameter update — one pass over all params.
 *   p  -= lr * (m_hat / (sqrt(v_hat) + eps) + wd * p)
 *   m   = β1*m + (1-β1)*g
 *   v   = β2*v + (1-β2)*g²
 *
 * All six arrays (p, g, m, v) are modified in place.
 * bias-correction factors bc1 = 1-β1^t, bc2 = 1-β2^t are pre-computed by caller.
 */
static PyObject* py_adam_step_f32(PyObject *self, PyObject *args) {
    PyObject *p_obj, *g_obj, *m_obj, *v_obj;
    float lr, beta1, beta2, eps, wd, bc1, bc2;
    if (!PyArg_ParseTuple(args, "OOOOfffffff",
                          &p_obj, &g_obj, &m_obj, &v_obj,
                          &lr, &beta1, &beta2, &eps, &wd, &bc1, &bc2))
        return NULL;

    Py_buffer vp2, vg, vm2, vv;
    if (PyObject_GetBuffer(p_obj,  &vp2, PyBUF_SIMPLE|PyBUF_WRITABLE) < 0) return NULL;
    if (PyObject_GetBuffer(g_obj,  &vg,  PyBUF_SIMPLE) < 0)
        { PyBuffer_Release(&vp2); return NULL; }
    if (PyObject_GetBuffer(m_obj,  &vm2, PyBUF_SIMPLE|PyBUF_WRITABLE) < 0)
        { PyBuffer_Release(&vp2); PyBuffer_Release(&vg); return NULL; }
    if (PyObject_GetBuffer(v_obj,  &vv,  PyBUF_SIMPLE|PyBUF_WRITABLE) < 0)
        { PyBuffer_Release(&vp2); PyBuffer_Release(&vg); PyBuffer_Release(&vm2); return NULL; }

    float* VP_RESTRICT p = (float*)vp2.buf;
    const float* VP_RESTRICT g = (const float*)vg.buf;
    float* VP_RESTRICT m = (float*)vm2.buf;
    float* VP_RESTRICT v = (float*)vv.buf;
    Py_ssize_t n = vp2.len / sizeof(float);

    float inv_bc1 = 1.0f / bc1;
    float inv_bc2 = 1.0f / bc2;
    float one_m_b1 = 1.0f - beta1;
    float one_m_b2 = 1.0f - beta2;

#if VP_AVX2
    __m256 vb1   = _mm256_set1_ps(beta1);
    __m256 vb2   = _mm256_set1_ps(beta2);
    __m256 vomb1 = _mm256_set1_ps(one_m_b1);
    __m256 vomb2 = _mm256_set1_ps(one_m_b2);
    __m256 vibc1 = _mm256_set1_ps(inv_bc1);
    __m256 vibc2 = _mm256_set1_ps(inv_bc2);
    __m256 veps  = _mm256_set1_ps(eps);
    __m256 vlr   = _mm256_set1_ps(lr);
    __m256 vwd   = _mm256_set1_ps(wd);

    Py_ssize_t i = 0;
    int b32 = (int)(n / 32), b;
    VP_OMP_FOR(n)
    for (b = 0; b < b32; b++) {
        i = (Py_ssize_t)b * 32;
        _mm_prefetch((const char*)(g + i + 256), _MM_HINT_T0);
        _mm_prefetch((const char*)(p + i + 256), _MM_HINT_T0);
        /* Unroll 4x — independent chains, hides FMA latency */
        for (int u = 0; u < 4; u++) {
            Py_ssize_t j = i + u * 8;
            __m256 vg_ = _mm256_loadu_ps(g + j);
            __m256 vm_ = _mm256_loadu_ps(m + j);
            __m256 vv_ = _mm256_loadu_ps(v + j);
            __m256 vp_ = _mm256_loadu_ps(p + j);
            /* m = β1*m + (1-β1)*g */
            vm_ = _mm256_fmadd_ps(vb1, vm_, _mm256_mul_ps(vomb1, vg_));
            /* v = β2*v + (1-β2)*g² */
            vv_ = _mm256_fmadd_ps(vb2, vv_, _mm256_mul_ps(vomb2, _mm256_mul_ps(vg_, vg_)));
            /* m_hat = m / bc1,  v_hat = v / bc2 */
            __m256 mhat = _mm256_mul_ps(vm_, vibc1);
            __m256 vhat = _mm256_mul_ps(vv_, vibc2);
            /* step = lr * (mhat / (sqrt(vhat) + eps) + wd*p) */
            /* Use _mm256_sqrt_ps (IEEE-754) not vp_avx2_sqrt: rsqrt(0)=Inf → 0*Inf=NaN */
            __m256 denom = _mm256_add_ps(_mm256_sqrt_ps(vhat), veps);
            __m256 upd = _mm256_fmadd_ps(vwd, vp_, _mm256_div_ps(mhat, denom));
            vp_ = _mm256_fnmadd_ps(vlr, upd, vp_);  /* p -= lr * upd */
            _mm256_storeu_ps(m + j, vm_);
            _mm256_storeu_ps(v + j, vv_);
            _mm256_storeu_ps(p + j, vp_);
        }
    }
    i = (Py_ssize_t)b32 * 32;
#else
    Py_ssize_t i = 0;
#endif
    /* scalar tail */
    for (; i < n; i++) {
        m[i] = beta1 * m[i] + one_m_b1 * g[i];
        v[i] = beta2 * v[i] + one_m_b2 * g[i] * g[i];
        float mhat = m[i] * inv_bc1;
        float vhat = v[i] * inv_bc2;
        p[i] -= lr * (mhat / (sqrtf(vhat) + eps) + wd * p[i]);
    }

    PyBuffer_Release(&vp2); PyBuffer_Release(&vg);
    PyBuffer_Release(&vm2); PyBuffer_Release(&vv);
    Py_RETURN_NONE;
}

/* sgd_step_f32: fused SGD with momentum.
 *   buf = momentum * buf + (1 - dampening) * grad
 *   if nesterov: grad_eff = grad + momentum * buf
 *   else:        grad_eff = buf
 *   param -= lr * grad_eff + lr * weight_decay * param
 * args: (p, g, buf, lr, momentum, dampening, wd, nesterov_flag)
 */
static PyObject* py_sgd_step_f32(PyObject *self, PyObject *args) {
    PyObject *p_obj, *g_obj, *buf_obj;
    float lr, momentum, dampening, wd; int nesterov;
    if (!PyArg_ParseTuple(args, "OOOffffi",
                          &p_obj, &g_obj, &buf_obj,
                          &lr, &momentum, &dampening, &wd, &nesterov))
        return NULL;
    Py_buffer vp2, vg, vb;
    if (PyObject_GetBuffer(p_obj,   &vp2, PyBUF_SIMPLE|PyBUF_WRITABLE) < 0) return NULL;
    if (PyObject_GetBuffer(g_obj,   &vg,  PyBUF_SIMPLE) < 0)
        { PyBuffer_Release(&vp2); return NULL; }
    if (PyObject_GetBuffer(buf_obj, &vb,  PyBUF_SIMPLE|PyBUF_WRITABLE) < 0)
        { PyBuffer_Release(&vp2); PyBuffer_Release(&vg); return NULL; }
    float* VP_RESTRICT p  = (float*)vp2.buf;
    const float* VP_RESTRICT g  = (const float*)vg.buf;
    float* VP_RESTRICT b  = (float*)vb.buf;
    Py_ssize_t n = vp2.len / sizeof(float);
    float one_m_damp = 1.0f - dampening;
#if VP_AVX2
    __m256 vmom  = _mm256_set1_ps(momentum);
    __m256 vomd  = _mm256_set1_ps(one_m_damp);
    __m256 vlr   = _mm256_set1_ps(lr);
    __m256 vwd   = _mm256_set1_ps(wd);
    __m256 vmom2 = _mm256_set1_ps(nesterov ? momentum : 0.0f);
    Py_ssize_t i = 0;
    for (; i <= n - 8; i += 8) {
        __m256 vg_ = _mm256_loadu_ps(g + i);
        __m256 vb_ = _mm256_loadu_ps(b + i);
        __m256 vp_ = _mm256_loadu_ps(p + i);
        /* buf = momentum*buf + (1-damp)*grad */
        vb_ = _mm256_fmadd_ps(vmom, vb_, _mm256_mul_ps(vomd, vg_));
        /* grad_eff = (nesterov) ? grad + momentum*buf : buf */
        __m256 geff = _mm256_fmadd_ps(vmom2, vb_, vg_);
        if (!nesterov) geff = vb_;
        /* p -= lr*(geff + wd*p) */
        __m256 upd = _mm256_fmadd_ps(vwd, vp_, geff);
        vp_ = _mm256_fnmadd_ps(vlr, upd, vp_);
        _mm256_storeu_ps(b + i, vb_);
        _mm256_storeu_ps(p + i, vp_);
    }
    for (; i < n; i++) {
#else
    for (Py_ssize_t i = 0; i < n; i++) {
#endif
        b[i] = momentum * b[i] + one_m_damp * g[i];
        float geff = nesterov ? g[i] + momentum * b[i] : b[i];
        p[i] -= lr * (geff + wd * p[i]);
    }
    PyBuffer_Release(&vp2); PyBuffer_Release(&vg); PyBuffer_Release(&vb);
    Py_RETURN_NONE;
}

/* log_prob_normal_f32: log N(x; mu, sigma) = -0.5*log(2pi) - log(sigma) - 0.5*((x-mu)/sigma)^2
 * Writes results into dst (pre-allocated, same size as x). */
static PyObject* py_log_prob_normal_f32(PyObject *self, PyObject *args) {
    PyObject *x_obj, *dst_obj; float mu, sigma;
    if (!PyArg_ParseTuple(args, "OOff", &x_obj, &dst_obj, &mu, &sigma)) return NULL;
    Py_buffer vx, vd;
    if (PyObject_GetBuffer(x_obj,   &vx, PyBUF_SIMPLE) < 0) return NULL;
    if (PyObject_GetBuffer(dst_obj, &vd, PyBUF_SIMPLE|PyBUF_WRITABLE) < 0)
        { PyBuffer_Release(&vx); return NULL; }
    const float* VP_RESTRICT x   = (const float*)vx.buf;
    float*       VP_RESTRICT dst = (float*)vd.buf;
    Py_ssize_t n = vx.len / sizeof(float);
    float log_norm = -0.5f * 3.14159265358979f * 2.0f;  /* -0.5*log(2pi) approx below */
    float log2pi   = 1.8378770664093453f;  /* log(2*pi) */
    float c        = -0.5f * log2pi - logf(sigma);
    float inv_s    = 1.0f / sigma;
    Py_ssize_t i = 0;
#if VP_AVX2
    __m256 vmu  = _mm256_set1_ps(mu);
    __m256 vinvs= _mm256_set1_ps(inv_s);
    __m256 vc   = _mm256_set1_ps(c);
    __m256 vh05 = _mm256_set1_ps(-0.5f);
    for (; i <= n - 8; i += 8) {
        __m256 vx_ = _mm256_loadu_ps(x + i);
        __m256 d   = _mm256_mul_ps(_mm256_sub_ps(vx_, vmu), vinvs);
        __m256 res = _mm256_fmadd_ps(vh05, _mm256_mul_ps(d, d), vc);
        _mm256_storeu_ps(dst + i, res);
    }
#endif
    for (; i < n; i++) {
        float d = (x[i] - mu) * inv_s;
        dst[i] = c - 0.5f * d * d;
    }
    PyBuffer_Release(&vx); PyBuffer_Release(&vd);
    Py_RETURN_NONE;
}

/* ── BatchNorm2d eval: NCHW format, per-channel scale+offset ─────────────── */
/* bn_eval_nchw_f32(x, out, scale, offset, N, C, HW)
   out[n,c,hw] = x[n,c,hw] * scale[c] + offset[c]
   Processes each (n,c) block of HW contiguous floats via AVX2 FMA. */
static PyObject* py_bn_eval_nchw_f32(PyObject *self, PyObject *args) {
    PyObject *x_obj, *out_obj, *sc_obj, *of_obj;
    int N, C, HW;
    if (!PyArg_ParseTuple(args, "OOOOiii", &x_obj, &out_obj, &sc_obj, &of_obj, &N, &C, &HW))
        return NULL;
    Py_buffer vx, vo, vs, vof;
    if (PyObject_GetBuffer(x_obj,   &vx,  PyBUF_SIMPLE) < 0) return NULL;
    if (PyObject_GetBuffer(out_obj, &vo,  PyBUF_SIMPLE|PyBUF_WRITABLE) < 0)
        { PyBuffer_Release(&vx); return NULL; }
    if (PyObject_GetBuffer(sc_obj,  &vs,  PyBUF_SIMPLE) < 0)
        { PyBuffer_Release(&vx); PyBuffer_Release(&vo); return NULL; }
    if (PyObject_GetBuffer(of_obj,  &vof, PyBUF_SIMPLE) < 0)
        { PyBuffer_Release(&vx); PyBuffer_Release(&vo); PyBuffer_Release(&vs); return NULL; }
    const float *x      = (const float*)vx.buf;
    float       *out    = (float*)vo.buf;
    const float *scale  = (const float*)vs.buf;
    const float *offset = (const float*)vof.buf;
    int n, c;
    for (n = 0; n < N; n++) {
        for (c = 0; c < C; c++) {
            const float *xrow  = x   + ((Py_ssize_t)n * C + c) * HW;
            float       *orow  = out + ((Py_ssize_t)n * C + c) * HW;
            float s = scale[c], o = offset[c];
            Py_ssize_t i = 0;
#if VP_AVX2
            __m256 vs8 = _mm256_set1_ps(s);
            __m256 vo8 = _mm256_set1_ps(o);
            for (; i <= HW - 8; i += 8)
                _mm256_storeu_ps(orow + i, _mm256_fmadd_ps(_mm256_loadu_ps(xrow + i), vs8, vo8));
#endif
            for (; i < HW; i++) orow[i] = xrow[i] * s + o;
        }
    }
    PyBuffer_Release(&vx); PyBuffer_Release(&vo);
    PyBuffer_Release(&vs); PyBuffer_Release(&vof);
    Py_RETURN_NONE;
}

/* ── Bias broadcast add: out[n*C : (n+1)*C] += bias[C], for all N rows ─────── */
static PyObject* py_add_bias_rows_f32(PyObject *self, PyObject *args) {
    PyObject *out_obj, *bias_obj;
    int N, C;
    if (!PyArg_ParseTuple(args, "OOii", &out_obj, &bias_obj, &N, &C)) return NULL;
    Py_buffer vo, vb;
    if (PyObject_GetBuffer(out_obj,  &vo, PyBUF_SIMPLE|PyBUF_WRITABLE) < 0) return NULL;
    if (PyObject_GetBuffer(bias_obj, &vb, PyBUF_SIMPLE) < 0) { PyBuffer_Release(&vo); return NULL; }
    float       *out  = (float*)vo.buf;
    const float *bias = (const float*)vb.buf;
    for (int n = 0; n < N; n++) {
        float *row = out + (Py_ssize_t)n * C;
        Py_ssize_t i = 0;
#if VP_AVX2
        for (; i <= C - 8; i += 8) {
            __m256 vr = _mm256_loadu_ps(row + i);
            __m256 vbias = _mm256_loadu_ps(bias + i);
            _mm256_storeu_ps(row + i, _mm256_add_ps(vr, vbias));
        }
#endif
        for (; i < C; i++) row[i] += bias[i];
    }
    PyBuffer_Release(&vb); PyBuffer_Release(&vo);
    Py_RETURN_NONE;
}

/* ══════════════════════════════════════════════════════════════════════════════
 * METHOD TABLE
 * ══════════════════════════════════════════════════════════════════════════════ */

static PyObject* py_randn_f32(PyObject *self, PyObject *args) {
    PyObject *dst_obj; Py_ssize_t n; Py_buffer vd;
    if (!PyArg_ParseTuple(args, "On", &dst_obj, &n)) return NULL;
    if (PyObject_GetBuffer(dst_obj, &vd, PyBUF_SIMPLE|PyBUF_WRITABLE) < 0) return NULL;
    if (n < 0 || n > vd.len / (Py_ssize_t)sizeof(float)) {
        PyBuffer_Release(&vd); PyErr_SetString(PyExc_ValueError, "randn_f32: n exceeds the buffer"); return NULL;
    }
    vpo_rand_fill((float*)vd.buf, n, 1, 0.0f, 1.0f);
    PyBuffer_Release(&vd);
    Py_RETURN_NONE;
}

/* outer_f32: out[i,j] = a[i] * b[j]  — AVX2 vectorized */
static PyObject* py_outer_f32(PyObject *self, PyObject *args) {
    Py_buffer av, bv, ov;
    int n, m;
    if (!PyArg_ParseTuple(args, "y*y*y*ii", &av, &bv, &ov, &n, &m)) return NULL;
    const float *a = (const float*)av.buf;
    const float *b = (const float*)bv.buf;
    float *o = (float*)ov.buf;
    for (int i = 0; i < n; i++) {
        float ai = a[i];
        __m256 va = _mm256_set1_ps(ai);
        int j = 0;
        for (; j <= m - 8; j += 8)
            _mm256_storeu_ps(o + i*m + j, _mm256_mul_ps(va, _mm256_loadu_ps(b + j)));
        for (; j < m; j++)
            o[i*m + j] = ai * b[j];
    }
    PyBuffer_Release(&av); PyBuffer_Release(&bv); PyBuffer_Release(&ov);
    Py_RETURN_NONE;
}

/* Insertion sort for small windows (faster than qsort for n<=25) */
static void _isort_f32(float *a, int n) {
    for (int i = 1; i < n; i++) {
        float key = a[i]; int j = i - 1;
        while (j >= 0 && a[j] > key) { a[j+1] = a[j]; j--; }
        a[j+1] = key;
    }
}

static PyObject* py_median_filter_2d_f32(PyObject *self, PyObject *args) {
    PyObject *src_obj;
    Py_ssize_t H, W, size;
    if (!PyArg_ParseTuple(args, "Onnn", &src_obj, &H, &W, &size)) return NULL;
    Py_buffer vs;
    if (PyObject_GetBuffer(src_obj, &vs, PyBUF_SIMPLE) < 0) return NULL;
    const float *src = (const float*)vs.buf;
    int r = (int)(size / 2);
    int winsz = (int)(size * size);
    float *out = (float*)malloc(H * W * sizeof(float));
    float *win = (float*)malloc(winsz * sizeof(float));
    if (!out || !win) {
        free(out); free(win); PyBuffer_Release(&vs); PyErr_NoMemory(); return NULL;
    }
    for (Py_ssize_t y = 0; y < H; y++) {
        for (Py_ssize_t x = 0; x < W; x++) {
            int cnt = 0;
            for (int dy = -r; dy <= r; dy++) {
                int ny = (int)y + dy;
                if (ny < 0) ny = -ny - 1;          /* reflect: edge repeats */
                else if (ny >= H) ny = (int)(2*H - ny - 1);
                if (ny < 0) ny = 0;
                if (ny >= H) ny = (int)(H-1);
                for (int dx = -r; dx <= r; dx++) {
                    int nx = (int)x + dx;
                    if (nx < 0) nx = -nx - 1;
                    else if (nx >= W) nx = (int)(2*W - nx - 1);
                    if (nx < 0) nx = 0;
                    if (nx >= W) nx = (int)(W-1);
                    win[cnt++] = src[ny * W + nx];
                }
            }
            _isort_f32(win, cnt);
            out[y * W + x] = win[cnt / 2];
        }
    }
    free(win);
    PyBuffer_Release(&vs);
    PyObject *ba = PyByteArray_FromStringAndSize((const char*)out, H * W * sizeof(float));
    free(out);
    return ba;
}

/* ═══════════════════════════════════════════════════════════════════════════
 * maximum_filter_2d_f32(src, H, W, size) → bytearray of H×W float32
 * ═══════════════════════════════════════════════════════════════════════════ */
/* 1D sliding maximum with reflect padding — O(N*size) but small constant */
static void _slide_max_1d_reflect(const float *src, float *dst, int n, int r) {
    for (int x = 0; x < n; x++) {
        float best = -3.4028235e38f;
        for (int dx = -r; dx <= r; dx++) {
            int nx = x + dx;
            if (nx < 0) nx = -nx - 1;        /* reflect: edge repeats */
            else if (nx >= n) nx = 2*n - nx - 1;
            if (nx < 0) nx = 0; if (nx >= n) nx = n - 1;
            if (src[nx] > best) best = src[nx];
        }
        dst[x] = best;
    }
}

static PyObject* py_maximum_filter_2d_f32(PyObject *self, PyObject *args) {
    PyObject *src_obj;
    Py_ssize_t H, W, size;
    if (!PyArg_ParseTuple(args, "Onnn", &src_obj, &H, &W, &size)) return NULL;
    Py_buffer vs;
    if (PyObject_GetBuffer(src_obj, &vs, PyBUF_SIMPLE) < 0) return NULL;
    const float *src = (const float*)vs.buf;
    int r = (int)(size / 2);
    float *tmp = (float*)malloc(H * W * sizeof(float));
    float *out = (float*)malloc(H * W * sizeof(float));
    if (!tmp || !out) { free(tmp); free(out); PyBuffer_Release(&vs); PyErr_NoMemory(); return NULL; }
    /* Pass 1: horizontal sliding max → tmp */
    static float _row_buf[65536], _row_out[65536];
    for (Py_ssize_t y = 0; y < H; y++) {
        _slide_max_1d_reflect(src + y * W, tmp + y * W, (int)W, r);
    }
    /* Pass 2: vertical sliding max → out */
    static float _col_in[65536], _col_out_buf[65536];
    for (Py_ssize_t x = 0; x < W; x++) {
        /* Extract column */
        for (Py_ssize_t y2 = 0; y2 < H; y2++) _col_in[y2] = tmp[y2 * W + x];
        _slide_max_1d_reflect(_col_in, _col_out_buf, (int)H, r);
        for (Py_ssize_t y2 = 0; y2 < H; y2++) out[y2 * W + x] = _col_out_buf[y2];
    }
    free(tmp);
    PyBuffer_Release(&vs);
    PyObject *ba = PyByteArray_FromStringAndSize((const char*)out, H * W * sizeof(float));
    free(out);
    return ba;
}

/* ═══════════════════════════════════════════════════════════════════════════
 * build_stft_frames_f32(signal_buf, win_buf, n_sig, win_length, n_fft, hop)
 * → bytearray of n_frames * n_fft float32 values (windowed, zero-padded)
 * All frame building in C — eliminates Python struct.pack_into loops.
 * ═══════════════════════════════════════════════════════════════════════════ */
static PyObject* py_build_stft_frames_f32(PyObject *self, PyObject *args) {
    PyObject *sig_obj, *win_obj;
    Py_ssize_t n_sig, win_length, n_fft, hop;
    if (!PyArg_ParseTuple(args, "OOnnnn", &sig_obj, &win_obj,
                          &n_sig, &win_length, &n_fft, &hop)) return NULL;
    Py_buffer vsig, vwin;
    if (PyObject_GetBuffer(sig_obj, &vsig, PyBUF_SIMPLE) < 0) return NULL;
    if (PyObject_GetBuffer(win_obj, &vwin, PyBUF_SIMPLE) < 0) {
        PyBuffer_Release(&vsig); return NULL;
    }
    const float *sig = (const float*)vsig.buf;
    const float *win = (const float*)vwin.buf;
    Py_ssize_t n_frames = 0;
    for (Py_ssize_t s = 0; s + win_length <= n_sig; s += hop) n_frames++;
    if (n_frames == 0) {
        PyBuffer_Release(&vsig); PyBuffer_Release(&vwin);
        return PyByteArray_FromStringAndSize(NULL, 0);
    }
    float *out = (float*)calloc(n_frames * n_fft, sizeof(float));
    if (!out) {
        PyBuffer_Release(&vsig); PyBuffer_Release(&vwin);
        PyErr_NoMemory(); return NULL;
    }
    for (Py_ssize_t f = 0; f < n_frames; f++) {
        Py_ssize_t start = f * hop;
        float *row = out + f * n_fft;
        /* Apply window, copy win_length samples */
        Py_ssize_t copy_len = win_length < n_fft ? win_length : n_fft;
        for (Py_ssize_t i = 0; i < copy_len; i++)
            row[i] = sig[start + i] * win[i];
        /* Zero-pad [win_length, n_fft) is already zero from calloc */
    }
    PyBuffer_Release(&vsig); PyBuffer_Release(&vwin);
    PyObject *ba = PyByteArray_FromStringAndSize((const char*)out, n_frames * n_fft * sizeof(float));
    free(out);
    return ba;
}

/* ═══════════════════════════════════════════════════════════════════════════
 * rank_f32(src_buf, n) → bytearray of float32 ranks (1-based, avg ties)
 * Uses qsort on index array — C-level sort, Python-free rank assignment.
 * ═══════════════════════════════════════════════════════════════════════════ */
typedef struct { float val; int idx; } _RankPair;
static int _rank_cmp(const void *a, const void *b) {
    float fa = ((const _RankPair*)a)->val;
    float fb = ((const _RankPair*)b)->val;
    if (fa < fb) return -1;
    if (fa > fb) return  1;
    return 0;
}
static PyObject* py_rank_f32(PyObject *self, PyObject *args) {
    PyObject *src_obj;
    Py_ssize_t n;
    if (!PyArg_ParseTuple(args, "On", &src_obj, &n)) return NULL;
    Py_buffer vsrc;
    if (PyObject_GetBuffer(src_obj, &vsrc, PyBUF_SIMPLE) < 0) return NULL;
    const float *src = (const float*)vsrc.buf;

    _RankPair *pairs = (_RankPair*)malloc(n * sizeof(_RankPair));
    if (!pairs) { PyBuffer_Release(&vsrc); PyErr_NoMemory(); return NULL; }
    for (Py_ssize_t i = 0; i < n; i++) { pairs[i].val = src[i]; pairs[i].idx = (int)i; }
    PyBuffer_Release(&vsrc);
    qsort(pairs, n, sizeof(_RankPair), _rank_cmp);

    float *ranks = (float*)malloc(n * sizeof(float));
    if (!ranks) { free(pairs); PyErr_NoMemory(); return NULL; }
    Py_ssize_t i = 0;
    while (i < n) {
        Py_ssize_t j = i + 1;
        while (j < n && pairs[j].val == pairs[i].val) j++;
        float avg = (float)(i + j - 1) * 0.5f + 1.0f;
        for (Py_ssize_t k = i; k < j; k++) ranks[pairs[k].idx] = avg;
        i = j;
    }
    free(pairs);
    PyObject *out = PyByteArray_FromStringAndSize((const char*)ranks, n * sizeof(float));
    free(ranks);
    return out;
}

/* ═══════════════════════════════════════════════════════════════════════════
 * pearsonr_f32(x_buf, y_buf, n) → (r, cov, sx, sy)
 * Single-pass Pearson correlation using Welford-style accumulation
 * ═══════════════════════════════════════════════════════════════════════════ */
static PyObject* py_pearsonr_f32(PyObject *self, PyObject *args) {
    PyObject *xobj, *yobj;
    Py_ssize_t n;
    if (!PyArg_ParseTuple(args, "OOn", &xobj, &yobj, &n)) return NULL;
    Py_buffer xv, yv;
    if (PyObject_GetBuffer(xobj, &xv, PyBUF_SIMPLE) < 0) return NULL;
    if (PyObject_GetBuffer(yobj, &yv, PyBUF_SIMPLE) < 0) { PyBuffer_Release(&xv); return NULL; }
    const float *xs = (const float*)xv.buf;
    const float *ys = (const float*)yv.buf;
    double sx = 0, sy = 0, sxy = 0, sx2 = 0, sy2 = 0;
    for (Py_ssize_t i = 0; i < n; i++) {
        double x = xs[i], y = ys[i];
        sx += x; sy += y; sxy += x * y; sx2 += x * x; sy2 += y * y;
    }
    double inv_n = (n > 0) ? 1.0 / (double)n : 0.0;
    double mx = sx * inv_n, my = sy * inv_n;
    double cov = sxy * inv_n - mx * my;
    double vx = sx2 * inv_n - mx * mx;
    double vy = sy2 * inv_n - my * my;
    double sdx = sqrt(vx > 0 ? vx : 0.0);
    double sdy = sqrt(vy > 0 ? vy : 0.0);
    double r = (sdx > 0 && sdy > 0) ? cov / (sdx * sdy) : 0.0;
    if (r > 1.0) r = 1.0; if (r < -1.0) r = -1.0;
    PyBuffer_Release(&xv); PyBuffer_Release(&yv);
    return Py_BuildValue("(dddd)", r, cov * (double)n / (double)(n > 1 ? n - 1 : 1), sdx, sdy);
}

/* ═══════════════════════════════════════════════════════════════════════════
 * moments_f32(src_buf, n, mu) → (m2, m3, m4) central moments for kurtosis/skewness
 * ═══════════════════════════════════════════════════════════════════════════ */
static PyObject* py_moments_f32(PyObject *self, PyObject *args) {
    /* Returns (m2, m3, m4) central moments for kurtosis/skewness. */
    PyObject *src_obj;
    Py_ssize_t n;
    float mu;
    if (!PyArg_ParseTuple(args, "Onf", &src_obj, &n, &mu)) return NULL;
    Py_buffer sv;
    if (PyObject_GetBuffer(src_obj, &sv, PyBUF_SIMPLE) < 0) return NULL;
    const float *src = (const float*)sv.buf;
    double m2 = 0.0, m3 = 0.0, m4 = 0.0;
    for (Py_ssize_t i = 0; i < n; i++) {
        double d = (double)src[i] - (double)mu;
        double d2 = d * d;
        m2 += d2;
        m3 += d2 * d;
        m4 += d2 * d2;
    }
    double inv_n = (n > 0) ? 1.0 / (double)n : 0.0;
    PyBuffer_Release(&sv);
    return Py_BuildValue("(ddd)", m2 * inv_n, m3 * inv_n, m4 * inv_n);
}

/* ═══════════════════════════════════════════════════════════════════════════
 * gamma_sample_f32(n, alpha, beta, seed) -> bytearray of float32 gamma samples
 * Marsaglia-Tsang squeeze method (2000), on a Philox stream.
 * For alpha < 1: uses G(alpha) = G(alpha+1) * U^(1/alpha) boost.
 * Expected iterations per sample: ~1/(1 - 1/(9*d)) ≈ 1.04 for typical alpha.
 * ═══════════════════════════════════════════════════════════════════════════ */
static PyObject* py_gamma_sample_f32(PyObject *self, PyObject *args) {
    Py_ssize_t n;
    double alpha, beta;
    unsigned long long seed;
    if (!PyArg_ParseTuple(args, "nddK", &n, &alpha, &beta, &seed)) return NULL;

    if (n <= 0 || alpha <= 0.0 || beta <= 0.0) {
        PyErr_SetString(PyExc_ValueError, "gamma_sample_f32: n>0, alpha>0, beta>0 required");
        return NULL;
    }

    vpr_state gst; gst.key[0] = (uint32_t)seed; gst.key[1] = (uint32_t)(seed >> 32); gst.ctr = 0;
    vpr_stream grs; vpr_stream_open(&grs, &gst);
#define LCG_FLOAT() ((float)(vpr_next64(&grs) >> 40) * (1.0f / 16777216.0f))

    /* Polar Box-Muller for normal samples (no trig) */
#define POLAR_NORMAL(z) do { \
    float _u, _v, _s; \
    do { \
        _u = LCG_FLOAT() * 2.0f - 1.0f; \
        _v = LCG_FLOAT() * 2.0f - 1.0f; \
        _s = _u*_u + _v*_v; \
    } while (_s >= 1.0f || _s < 1e-9f); \
    (z) = _u * sqrtf(-2.0f * logf(_s) / _s); \
} while(0)

    /* Allocate output bytearray */
    PyObject *out = PyByteArray_FromStringAndSize(NULL, n * (Py_ssize_t)sizeof(float));
    if (!out) return NULL;
    float *dst = (float*)PyByteArray_AS_STRING(out);

    /* Adjust alpha for boost if < 1 */
    int boost = (alpha < 1.0);
    double alpha_use = boost ? alpha + 1.0 : alpha;
    double d = alpha_use - 1.0 / 3.0;
    double c = 1.0 / sqrt(9.0 * d);

    for (Py_ssize_t i = 0; i < n; i++) {
        float xn;
        double v, u;
        for (;;) {
            POLAR_NORMAL(xn);
            v = (1.0 + c * xn);
            if (v <= 0.0) continue;
            v = v * v * v;
            u = (double)LCG_FLOAT();
            if (u < 1e-7) u = 1e-7;
            double x2 = (double)xn;
            /* Quick squeeze test */
            if (u < 1.0 - 0.0331 * (x2*x2) * (x2*x2)) break;
            /* Log test */
            if (log(u) < 0.5 * x2*x2 + d * (1.0 - v + log(v + 1e-300))) break;
        }
        double sample = d * v / beta;
        if (boost) {
            /* G(alpha) = G(alpha+1) * U^(1/alpha) */
            float ub = LCG_FLOAT();
            if (ub < 1e-7f) ub = 1e-7f;
            sample *= pow((double)ub, 1.0 / alpha);
        }
        dst[i] = (float)sample;
    }
#undef LCG_FLOAT
#undef POLAR_NORMAL
    return out;
}

/* ═══════════════════════════════════════════════════════════════════════════
 * complex_mul_f32 — elementwise complex multiply (for FFT-based conv/correlate)
 * complex_mul_f32(xre, xim, hre, him, cre_out, cim_out, n, conj_h)
 *   conj_h=0: C = X*H  (convolution)
 *   conj_h=1: C = X*conj(H)  (cross-correlation)
 * ═══════════════════════════════════════════════════════════════════════════ */
static PyObject* py_complex_mul_f32(PyObject *self, PyObject *args) {
    PyObject *xre_obj, *xim_obj, *hre_obj, *him_obj, *cre_obj, *cim_obj;
    Py_ssize_t n;
    int conj_h;
    if (!PyArg_ParseTuple(args, "OOOOOOni",
            &xre_obj, &xim_obj, &hre_obj, &him_obj,
            &cre_obj, &cim_obj, &n, &conj_h)) return NULL;
    Py_buffer xre_v, xim_v, hre_v, him_v, cre_v, cim_v;
#define _GB(o, v, wr) if (PyObject_GetBuffer((o),(v),(PyBUF_SIMPLE|(wr?PyBUF_WRITABLE:0)))<0) return NULL;
    _GB(xre_obj, &xre_v, 0); _GB(xim_obj, &xim_v, 0);
    _GB(hre_obj, &hre_v, 0); _GB(him_obj, &him_v, 0);
    _GB(cre_obj, &cre_v, 1); _GB(cim_obj, &cim_v, 1);
#undef _GB
    const float *xre = (const float*)xre_v.buf, *xim = (const float*)xim_v.buf;
    const float *hre = (const float*)hre_v.buf, *him = (const float*)him_v.buf;
    float *cre = (float*)cre_v.buf, *cim = (float*)cim_v.buf;
#if VP_AVX2
    Py_ssize_t i = 0;
    if (conj_h) {
        /* X * conj(H) = (xre*hre + xim*him) + i*(xim*hre - xre*him) */
        for (; i <= n - 8; i += 8) {
            __m256 xr = _mm256_loadu_ps(xre+i), xi = _mm256_loadu_ps(xim+i);
            __m256 hr = _mm256_loadu_ps(hre+i), hi = _mm256_loadu_ps(him+i);
            _mm256_storeu_ps(cre+i, _mm256_fmadd_ps(xr, hr, _mm256_mul_ps(xi, hi)));
            _mm256_storeu_ps(cim+i, _mm256_fmsub_ps(xi, hr, _mm256_mul_ps(xr, hi)));
        }
        for (; i < n; i++) { cre[i]=xre[i]*hre[i]+xim[i]*him[i]; cim[i]=xim[i]*hre[i]-xre[i]*him[i]; }
    } else {
        /* X * H = (xre*hre - xim*him) + i*(xim*hre + xre*him) */
        for (; i <= n - 8; i += 8) {
            __m256 xr = _mm256_loadu_ps(xre+i), xi = _mm256_loadu_ps(xim+i);
            __m256 hr = _mm256_loadu_ps(hre+i), hi = _mm256_loadu_ps(him+i);
            _mm256_storeu_ps(cre+i, _mm256_fmsub_ps(xr, hr, _mm256_mul_ps(xi, hi)));
            _mm256_storeu_ps(cim+i, _mm256_fmadd_ps(xi, hr, _mm256_mul_ps(xr, hi)));
        }
        for (; i < n; i++) { cre[i]=xre[i]*hre[i]-xim[i]*him[i]; cim[i]=xim[i]*hre[i]+xre[i]*him[i]; }
    }
#else
    if (conj_h) {
        for (Py_ssize_t i = 0; i < n; i++) { cre[i]=xre[i]*hre[i]+xim[i]*him[i]; cim[i]=xim[i]*hre[i]-xre[i]*him[i]; }
    } else {
        for (Py_ssize_t i = 0; i < n; i++) { cre[i]=xre[i]*hre[i]-xim[i]*him[i]; cim[i]=xim[i]*hre[i]+xre[i]*him[i]; }
    }
#endif
    PyBuffer_Release(&xre_v); PyBuffer_Release(&xim_v);
    PyBuffer_Release(&hre_v); PyBuffer_Release(&him_v);
    PyBuffer_Release(&cre_v); PyBuffer_Release(&cim_v);
    Py_RETURN_NONE;
}

/* ═══════════════════════════════════════════════════════════════════════════
 * Fast separable 2D convolution — used for gaussian_filter, uniform_filter.
 * conv2d_sep_axis_f32(src_buf, dst_buf, H, W, kernel_buf, K, axis, mode)
 *   axis=0: convolve along rows (each row independently)
 *   axis=1: convolve along columns (each column independently)
 *   mode=0: reflect   mode=1: constant(0)   mode=2: nearest/clamp
 *
 * Uses AVX2 for interior elements (no boundary check), scalar for edges.
 * ═══════════════════════════════════════════════════════════════════════════ */
static inline int _reflect_idx(int i, int n) {
    /* Reflect-pad: mirror at both ends */
    while (i < 0 || i >= n) {
        if (i < 0)   i = -1 - i;
        if (i >= n)  i = 2*n - 1 - i;
    }
    return i;
}
static inline int _clamp_idx(int i, int n) {
    return i < 0 ? 0 : (i >= n ? n-1 : i);
}

/* ═══════════════════════════════════════════════════════════════════════════
 * uniform_filter_2d_f32(src_buf, H, W, size, mode) → bytearray
 * Sliding-window box filter — O(N) per row/col vs O(N*K) for general conv.
 * Applies separably: first along rows, then along cols.
 * mode: 0=reflect, 1=constant(0), 2=nearest
 * ═══════════════════════════════════════════════════════════════════════════ */
static PyObject* py_uniform_filter_2d_f32(PyObject *self, PyObject *args) {
    PyObject *src_obj;
    int H, W, size, mode;
    if (!PyArg_ParseTuple(args, "Oiiii", &src_obj, &H, &W, &size, &mode)) return NULL;
    Py_buffer sv;
    if (PyObject_GetBuffer(src_obj, &sv, PyBUF_SIMPLE) < 0) return NULL;
    const float *src = (const float*)sv.buf;
    int N = H * W;
    float *tmp  = (float*)malloc(N * sizeof(float));  /* intermediate */
    float *dst  = (float*)malloc(N * sizeof(float));  /* output */
    if (!tmp || !dst) { free(tmp); free(dst); PyBuffer_Release(&sv); return PyErr_NoMemory(); }
    int half = size / 2;
    float inv_s = 1.0f / (float)size;

    /* Pass 1: row-wise sliding window */
    for (int r = 0; r < H; r++) {
        const float *row = src + r * W;
        float *out_row   = tmp + r * W;
        /* Seed the sum for the first window */
        float s = 0.0f;
        for (int k = -half; k <= half; k++) {
            int idx;
            if (mode == 0)      idx = _reflect_idx(k, W);
            else if (mode == 2) idx = _clamp_idx(k, W);
            else                idx = (k < 0 || k >= W) ? -1 : k;
            s += (idx < 0) ? 0.0f : row[idx];
        }
        out_row[0] = s * inv_s;
        for (int c = 1; c < W; c++) {
            /* Remove element going out (c-half-1), add element coming in (c+half) */
            int out_idx = c - half - 1;
            int in_idx  = c + half;
            float out_v, in_v;
            if (mode == 0) {
                out_v = row[_reflect_idx(out_idx, W)];
                in_v  = row[_reflect_idx(in_idx, W)];
            } else if (mode == 2) {
                out_v = row[_clamp_idx(out_idx, W)];
                in_v  = row[_clamp_idx(in_idx, W)];
            } else {
                out_v = (out_idx < 0 || out_idx >= W) ? 0.0f : row[out_idx];
                in_v  = (in_idx  < 0 || in_idx  >= W) ? 0.0f : row[in_idx];
            }
            s += in_v - out_v;
            out_row[c] = s * inv_s;
        }
    }
    PyBuffer_Release(&sv);

    /* Pass 2: column-wise sliding window on tmp → dst */
    for (int c = 0; c < W; c++) {
        float s = 0.0f;
        for (int k = -half; k <= half; k++) {
            int idx;
            if (mode == 0)      idx = _reflect_idx(k, H);
            else if (mode == 2) idx = _clamp_idx(k, H);
            else                idx = (k < 0 || k >= H) ? -1 : k;
            s += (idx < 0) ? 0.0f : tmp[(Py_ssize_t)idx * W + c];
        }
        dst[c] = s * inv_s;
        for (int r = 1; r < H; r++) {
            int out_idx = r - half - 1;
            int in_idx  = r + half;
            float out_v, in_v;
            if (mode == 0) {
                out_v = tmp[(Py_ssize_t)_reflect_idx(out_idx, H) * W + c];
                in_v  = tmp[(Py_ssize_t)_reflect_idx(in_idx,  H) * W + c];
            } else if (mode == 2) {
                out_v = tmp[(Py_ssize_t)_clamp_idx(out_idx, H) * W + c];
                in_v  = tmp[(Py_ssize_t)_clamp_idx(in_idx,  H) * W + c];
            } else {
                out_v = (out_idx < 0 || out_idx >= H) ? 0.0f : tmp[(Py_ssize_t)out_idx * W + c];
                in_v  = (in_idx  < 0 || in_idx  >= H) ? 0.0f : tmp[(Py_ssize_t)in_idx  * W + c];
            }
            s += in_v - out_v;
            dst[(Py_ssize_t)r * W + c] = s * inv_s;
        }
    }
    free(tmp);
    PyObject *ba = PyByteArray_FromStringAndSize((const char*)dst, (Py_ssize_t)N * sizeof(float));
    free(dst);
    return ba;
}

static PyObject* py_conv2d_sep_axis_f32(PyObject *self, PyObject *args) {
    PyObject *src_obj, *dst_obj, *ker_obj;
    int H, W, K, axis, mode;
    if (!PyArg_ParseTuple(args, "OOiiiOii",
            &src_obj, &dst_obj, &H, &W, &K, &ker_obj, &axis, &mode)) return NULL;

    Py_buffer sv, dv, kv;
    if (PyObject_GetBuffer(src_obj, &sv, PyBUF_SIMPLE) < 0) return NULL;
    if (PyObject_GetBuffer(dst_obj, &dv, PyBUF_SIMPLE|PyBUF_WRITABLE) < 0) {
        PyBuffer_Release(&sv); return NULL;
    }
    if (PyObject_GetBuffer(ker_obj, &kv, PyBUF_SIMPLE) < 0) {
        PyBuffer_Release(&sv); PyBuffer_Release(&dv); return NULL;
    }

    const float *src = (const float*)sv.buf;
    float *dst       = (float*)dv.buf;
    const float *ker = (const float*)kv.buf;
    int radius = K / 2;

    if (axis == 0) {
        /* Convolve along rows: for each row r, convolve with ker along columns */
        for (int r = 0; r < H; r++) {
            const float *row = src + (Py_ssize_t)r * W;
            float *out_row   = dst + (Py_ssize_t)r * W;
            int c = 0;
            /* Scalar left boundary */
            for (; c < radius && c < W; c++) {
                float s = 0.0f;
                for (int k = 0; k < K; k++) {
                    int ic = c + k - radius;
                    if (ic < 0 || ic >= W) {
                        if      (mode == 0) ic = _reflect_idx(ic, W);
                        else if (mode == 1) { s += 0.0f; continue; }
                        else                ic = _clamp_idx(ic, W);
                    }
                    s += ker[k] * row[ic];
                }
                out_row[c] = s;
            }
            /* AVX2 interior (no boundary check) */
#if VP_AVX2
            int c_end = W - radius - 7;  /* leave room for 8-wide vector */
            for (; c < c_end; c += 8) {
                __m256 acc = _mm256_setzero_ps();
                for (int k = 0; k < K; k++) {
                    __m256 vk = _mm256_set1_ps(ker[k]);
                    __m256 vv = _mm256_loadu_ps(row + c + k - radius);
                    acc = _mm256_fmadd_ps(vk, vv, acc);
                }
                _mm256_storeu_ps(out_row + c, acc);
            }
#endif
            /* Scalar right boundary + tail */
            for (; c < W; c++) {
                float s = 0.0f;
                for (int k = 0; k < K; k++) {
                    int ic = c + k - radius;
                    if (ic < 0 || ic >= W) {
                        if      (mode == 0) ic = _reflect_idx(ic, W);
                        else if (mode == 1) { s += 0.0f; continue; }
                        else                ic = _clamp_idx(ic, W);
                    }
                    s += ker[k] * row[ic];
                }
                out_row[c] = s;
            }
        }
    } else {
        /* Convolve along columns: for each column c, convolve with ker along rows */
        for (int c = 0; c < W; c++) {
            int r = 0;
            /* Scalar top boundary */
            for (; r < radius && r < H; r++) {
                float s = 0.0f;
                for (int k = 0; k < K; k++) {
                    int ir = r + k - radius;
                    if (ir < 0 || ir >= H) {
                        if      (mode == 0) ir = _reflect_idx(ir, H);
                        else if (mode == 1) { s += 0.0f; continue; }
                        else                ir = _clamp_idx(ir, H);
                    }
                    s += ker[k] * src[(Py_ssize_t)ir * W + c];
                }
                dst[(Py_ssize_t)r * W + c] = s;
            }
            /* Interior */
            int r_end = H - radius;
            for (; r < r_end; r++) {
                float s = 0.0f;
                for (int k = 0; k < K; k++) {
                    s += ker[k] * src[(Py_ssize_t)(r + k - radius) * W + c];
                }
                dst[(Py_ssize_t)r * W + c] = s;
            }
            /* Scalar bottom boundary */
            for (; r < H; r++) {
                float s = 0.0f;
                for (int k = 0; k < K; k++) {
                    int ir = r + k - radius;
                    if (ir < 0 || ir >= H) {
                        if      (mode == 0) ir = _reflect_idx(ir, H);
                        else if (mode == 1) { s += 0.0f; continue; }
                        else                ir = _clamp_idx(ir, H);
                    }
                    s += ker[k] * src[(Py_ssize_t)ir * W + c];
                }
                dst[(Py_ssize_t)r * W + c] = s;
            }
        }
    }

    PyBuffer_Release(&sv); PyBuffer_Release(&dv); PyBuffer_Release(&kv);
    Py_RETURN_NONE;
}

/* ═══════════════════════════════════════════════════════════════════════════
 * sep_conv_2d_f32(src_buf, H, W, ker_buf, K, mode) → bytearray
 * Applies a 1D kernel separably along both axes (rows then columns) in one C call.
 * This avoids a Python round-trip compared to calling conv2d_sep_axis_f32 twice.
 * mode: 0=reflect, 1=constant(0), 2=nearest
 * ═══════════════════════════════════════════════════════════════════════════ */
static PyObject* py_sep_conv_2d_f32(PyObject *self, PyObject *args) {
    PyObject *src_obj, *ker_obj;
    int H, W, K, mode;
    if (!PyArg_ParseTuple(args, "OiiOii", &src_obj, &H, &W, &ker_obj, &K, &mode)) return NULL;
    Py_buffer sv, kv;
    if (PyObject_GetBuffer(src_obj, &sv, PyBUF_SIMPLE) < 0) return NULL;
    if (PyObject_GetBuffer(ker_obj, &kv, PyBUF_SIMPLE) < 0) { PyBuffer_Release(&sv); return NULL; }
    const float *src = (const float*)sv.buf;
    const float *ker = (const float*)kv.buf;
    int N = H * W, radius = K / 2;
    float *tmp = (float*)malloc(N * sizeof(float));
    float *dst = (float*)malloc(N * sizeof(float));
    if (!tmp || !dst) { free(tmp); free(dst); PyBuffer_Release(&sv); PyBuffer_Release(&kv); return PyErr_NoMemory(); }

    /* Pass 1: convolve along rows (axis=0 in conv2d_sep semantics = along W) */
    for (int r = 0; r < H; r++) {
        const float *row = src + (Py_ssize_t)r * W;
        float *out_row   = tmp + (Py_ssize_t)r * W;
        int c = 0;
        for (; c < radius && c < W; c++) {
            float s = 0.0f;
            for (int k = 0; k < K; k++) {
                int ic = c + k - radius;
                if (ic < 0 || ic >= W) {
                    if (mode == 0) ic = _reflect_idx(ic, W);
                    else if (mode == 1) { s += 0.0f; continue; }
                    else ic = _clamp_idx(ic, W);
                }
                s += ker[k] * row[ic];
            }
            out_row[c] = s;
        }
#if VP_AVX2
        int c_end = W - radius - 7;
        for (; c < c_end; c += 8) {
            __m256 acc = _mm256_setzero_ps();
            for (int k = 0; k < K; k++)
                acc = _mm256_fmadd_ps(_mm256_set1_ps(ker[k]), _mm256_loadu_ps(row + c + k - radius), acc);
            _mm256_storeu_ps(out_row + c, acc);
        }
#endif
        for (; c < W; c++) {
            float s = 0.0f;
            for (int k = 0; k < K; k++) {
                int ic = c + k - radius;
                if (ic < 0 || ic >= W) {
                    if (mode == 0) ic = _reflect_idx(ic, W);
                    else if (mode == 1) { s += 0.0f; continue; }
                    else ic = _clamp_idx(ic, W);
                }
                s += ker[k] * row[ic];
            }
            out_row[c] = s;
        }
    }
    PyBuffer_Release(&sv); PyBuffer_Release(&kv);

    /* Pass 2: convolve along columns using tmp as source */
    for (int c = 0; c < W; c++) {
        int r = 0;
        for (; r < radius && r < H; r++) {
            float s = 0.0f;
            for (int k = 0; k < K; k++) {
                int ir = r + k - radius;
                if (ir < 0 || ir >= H) {
                    if (mode == 0) ir = _reflect_idx(ir, H);
                    else if (mode == 1) { s += 0.0f; continue; }
                    else ir = _clamp_idx(ir, H);
                }
                s += ker[k] * tmp[(Py_ssize_t)ir * W + c];
            }
            dst[(Py_ssize_t)r * W + c] = s;
        }
        int r_end = H - radius;
        for (; r < r_end; r++) {
            float s = 0.0f;
            for (int k = 0; k < K; k++)
                s += ker[k] * tmp[(Py_ssize_t)(r + k - radius) * W + c];
            dst[(Py_ssize_t)r * W + c] = s;
        }
        for (; r < H; r++) {
            float s = 0.0f;
            for (int k = 0; k < K; k++) {
                int ir = r + k - radius;
                if (ir < 0 || ir >= H) {
                    if (mode == 0) ir = _reflect_idx(ir, H);
                    else if (mode == 1) { s += 0.0f; continue; }
                    else ir = _clamp_idx(ir, H);
                }
                s += ker[k] * tmp[(Py_ssize_t)ir * W + c];
            }
            dst[(Py_ssize_t)r * W + c] = s;
        }
    }
    free(tmp);
    PyObject *ba = PyByteArray_FromStringAndSize((const char*)dst, (Py_ssize_t)N * sizeof(float));
    free(dst);
    return ba;
}

/* ═══════════════════════════════════════════════════════════════════════════
 * sep_conv_2d_asym_f32(src,H,W,ker_row,Kr,ker_col,Kc,mode) → bytearray
 * Applies ker_row along rows, then ker_col along columns (different kernels).
 * Used for sobel ([-1,0,1] × [1,2,1]) and laplace accumulation.
 * ═══════════════════════════════════════════════════════════════════════════ */
static PyObject* py_sep_conv_2d_asym_f32(PyObject *self, PyObject *args) {
    PyObject *src_obj, *kr_obj, *kc_obj;
    int H, W, Kr, Kc, mode;
    if (!PyArg_ParseTuple(args, "OiiOiOii", &src_obj, &H, &W, &kr_obj, &Kr, &kc_obj, &Kc, &mode)) return NULL;
    Py_buffer sv, krv, kcv;
    if (PyObject_GetBuffer(src_obj, &sv, PyBUF_SIMPLE) < 0) return NULL;
    if (PyObject_GetBuffer(kr_obj, &krv, PyBUF_SIMPLE) < 0) { PyBuffer_Release(&sv); return NULL; }
    if (PyObject_GetBuffer(kc_obj, &kcv, PyBUF_SIMPLE) < 0) { PyBuffer_Release(&sv); PyBuffer_Release(&krv); return NULL; }
    const float *src  = (const float*)sv.buf;
    const float *kerR = (const float*)krv.buf;  /* row kernel (applied along W) */
    const float *kerC = (const float*)kcv.buf;  /* col kernel (applied along H) */
    int N = H * W, rR = Kr / 2, rC = Kc / 2;
    float *tmp = (float*)malloc(N * sizeof(float));
    float *dst = (float*)malloc(N * sizeof(float));
    if (!tmp || !dst) { free(tmp); free(dst); PyBuffer_Release(&sv); PyBuffer_Release(&krv); PyBuffer_Release(&kcv); return PyErr_NoMemory(); }
    /* Pass 1: convolve along rows with kerR */
    for (int r = 0; r < H; r++) {
        const float *row = src + (Py_ssize_t)r * W;
        float *out_row   = tmp + (Py_ssize_t)r * W;
        int c = 0;
        for (; c < rR && c < W; c++) {
            float s = 0.0f;
            for (int k = 0; k < Kr; k++) {
                int ic = c + k - rR;
                if (ic < 0 || ic >= W) {
                    if (mode == 0) ic = _reflect_idx(ic, W);
                    else if (mode == 1) { s += 0.0f; continue; }
                    else ic = _clamp_idx(ic, W);
                }
                s += kerR[k] * row[ic];
            }
            out_row[c] = s;
        }
#if VP_AVX2
        {   int c_end = W - rR - 7;
            for (; c < c_end; c += 8) {
                __m256 acc = _mm256_setzero_ps();
                for (int k = 0; k < Kr; k++)
                    acc = _mm256_fmadd_ps(_mm256_set1_ps(kerR[k]), _mm256_loadu_ps(row + c + k - rR), acc);
                _mm256_storeu_ps(out_row + c, acc);
            }
        }
#endif
        for (; c < W; c++) {
            float s = 0.0f;
            for (int k = 0; k < Kr; k++) {
                int ic = c + k - rR;
                if (ic < 0 || ic >= W) {
                    if (mode == 0) ic = _reflect_idx(ic, W);
                    else if (mode == 1) { s += 0.0f; continue; }
                    else ic = _clamp_idx(ic, W);
                }
                s += kerR[k] * row[ic];
            }
            out_row[c] = s;
        }
    }
    PyBuffer_Release(&sv); PyBuffer_Release(&krv);
    /* Pass 2: convolve along columns with kerC */
    for (int c = 0; c < W; c++) {
        int r = 0;
        for (; r < rC && r < H; r++) {
            float s = 0.0f;
            for (int k = 0; k < Kc; k++) {
                int ir = r + k - rC;
                if (ir < 0 || ir >= H) {
                    if (mode == 0) ir = _reflect_idx(ir, H);
                    else if (mode == 1) { s += 0.0f; continue; }
                    else ir = _clamp_idx(ir, H);
                }
                s += kerC[k] * tmp[(Py_ssize_t)ir * W + c];
            }
            dst[(Py_ssize_t)r * W + c] = s;
        }
        int r_end = H - rC;
        for (; r < r_end; r++) {
            float s = 0.0f;
            for (int k = 0; k < Kc; k++)
                s += kerC[k] * tmp[(Py_ssize_t)(r + k - rC) * W + c];
            dst[(Py_ssize_t)r * W + c] = s;
        }
        for (; r < H; r++) {
            float s = 0.0f;
            for (int k = 0; k < Kc; k++) {
                int ir = r + k - rC;
                if (ir < 0 || ir >= H) {
                    if (mode == 0) ir = _reflect_idx(ir, H);
                    else if (mode == 1) { s += 0.0f; continue; }
                    else ir = _clamp_idx(ir, H);
                }
                s += kerC[k] * tmp[(Py_ssize_t)ir * W + c];
            }
            dst[(Py_ssize_t)r * W + c] = s;
        }
    }
    PyBuffer_Release(&kcv);
    free(tmp);
    PyObject *ba = PyByteArray_FromStringAndSize((const char*)dst, (Py_ssize_t)N * sizeof(float));
    free(dst);
    return ba;
}

/* ── Fused Dropout: scale(x * mask) in one AVX2 pass ─────────────────────── */
/* ── Cosine Similarity (AVX2 FMA fused dot/norm) ─────────────────────────── */
/* ── Softmax with temperature (AVX2 fused max/exp/sum) ───────────────────── */
/* ── Layer Normalization (AVX2 fused mean/var/normalize) ──────────────────── */
#include "vp_conv.h"
#include "vp_attn.h"
#include "vp_dense.h"
#include "vp_types.h"
#include "vp_gemm.h"
#include "vp_array.h"
#include "vp_tensor.h"
#include "vp_optim.h"
#include "vp_fft.h"
static PyMethodDef vp_core_methods[] = {
    VPO_METHODS
    VPC_METHODS
    VPA_METHODS
    VPD_METHODS
    VTY_METHODS
    VA_METHODS
    VT_METHODS
    VO_METHODS,
    VPF_METHODS
    VPO_ALIASES
    /* Unary float32 */
    {"relu_f32",           py_relu,              METH_VARARGS, "relu(src, dst)"},
    {"exp_f32",            py_exp,               METH_VARARGS, "exp(src, dst)"},
    {"log_f32",            py_log,               METH_VARARGS, "log(src, dst)"},
    {"sigmoid_f32",        py_sigmoid,           METH_VARARGS, "sigmoid(src, dst)"},
    {"tanh_f32",           py_tanh_f,            METH_VARARGS, "tanh(src, dst)"},
    {"sqrt_f32",           py_sqrt,              METH_VARARGS, "sqrt(src, dst)"},
    {"abs_f32",            py_abs_f,             METH_VARARGS, "abs(src, dst)"},
    {"neg_f32",            py_neg,               METH_VARARGS, "neg(src, dst)"},
    {"sign_f32",           py_sign,              METH_VARARGS, "sign(src, dst)"},
    {"floor_f32",          py_floor_f,           METH_VARARGS, "floor(src, dst)"},
    {"ceil_f32",           py_ceil_f,            METH_VARARGS, "ceil(src, dst)"},
    {"round_f32",          py_round_f,           METH_VARARGS, "round(src, dst)"},
    {"log2_f32",           py_log2_f,            METH_VARARGS, "log2(src, dst)"},
    {"log10_f32",          py_log10_f,           METH_VARARGS, "log10(src, dst)"},
    {"erf_f32",            py_erf,               METH_VARARGS, "erf(src, dst)"},
    {"gelu_f32",           py_gelu,              METH_VARARGS, "gelu(src, dst)"},
    {"silu_f32",           py_silu,              METH_VARARGS, "silu(src, dst)"},
    {"leaky_relu_f32",     py_leaky_relu_f32,    METH_VARARGS, "leaky_relu(src, dst, alpha)"},
    {"swiglu_f32",         py_swiglu_f32,        METH_VARARGS, "swiglu(src, gate, dst) — x*gate*sigmoid(gate)"},
    {"fused_chain_f32",   py_fused_chain_f32,  METH_VARARGS, "fused_chain(src, ops, dst) — single-pass unary chain"},
    /* Binary float32 */
    {"add_f32",            py_add,               METH_VARARGS, "add(a, b, dst)"},
    {"sub_f32",            py_sub,               METH_VARARGS, "sub(a, b, dst)"},
    {"mul_f32",            py_mul,               METH_VARARGS, "mul(a, b, dst)"},
    {"div_f32",            py_div,               METH_VARARGS, "div(a, b, dst)"},
    {"maximum_f32",        py_maximum,           METH_VARARGS, "maximum(a, b, dst)"},
    {"minimum_f32",        py_minimum,           METH_VARARGS, "minimum(a, b, dst)"},
    /* Scalar broadcast float32 */
    {"add_scalar_f32",     py_add_scalar,        METH_VARARGS, "add_scalar(a, s, dst)"},
    {"sub_scalar_f32",     py_sub_scalar,        METH_VARARGS, "sub_scalar(a, s, dst)"},
    {"mul_scalar_f32",     py_mul_scalar,        METH_VARARGS, "mul_scalar(a, s, dst)"},
    {"div_scalar_f32",     py_div_scalar,        METH_VARARGS, "div_scalar(a, s, dst)"},
    {"pow_scalar_f32",     py_pow_scalar,        METH_VARARGS, "pow_scalar(a, s, dst)"},
    {"clamp_f32",          py_clamp_f32,         METH_VARARGS, "clamp_f32(src, lo, hi, dst)"},
    {"fill_f32",           py_fill_f32,          METH_VARARGS, "fill(dst, val)"},
    /* Pointer-based fast paths: (src_ptr, dst_ptr, n) or (p1, p2, dst_ptr, n) */
    {"neg_p",   py_neg_p,   METH_VARARGS, "neg_p(sp,dp,n)"},
    {"abs_p",   py_abs_f_p, METH_VARARGS, "abs_p(sp,dp,n)"},
    {"floor_p", py_floor_f_p, METH_VARARGS, "floor_p(sp,dp,n)"},
    {"ceil_p",  py_ceil_f_p,  METH_VARARGS, "ceil_p(sp,dp,n)"},
    {"round_p", py_round_f_p, METH_VARARGS, "round_p(sp,dp,n)"},
    {"sqrt_p",  py_sqrt_p,  METH_VARARGS, "sqrt_p(sp,dp,n)"},
    {"exp_p",   py_exp_p,   METH_VARARGS, "exp_p(sp,dp,n)"},
    {"log_p",   py_log_p,   METH_VARARGS, "log_p(sp,dp,n)"},
    {"tanh_p",  py_tanh_f_p, METH_VARARGS, "tanh_p(sp,dp,n)"},
    {"sign_p",  py_sign_p,  METH_VARARGS, "sign_p(sp,dp,n)"},
    {"add_p",   py_add_p,   METH_VARARGS, "add_p(p1,p2,pd,n)"},
    {"sub_p",   py_sub_p,   METH_VARARGS, "sub_p(p1,p2,pd,n)"},
    {"mul_p",   py_mul_p,   METH_VARARGS, "mul_p(p1,p2,pd,n)"},
    {"div_p",   py_div_p,   METH_VARARGS, "div_p(p1,p2,pd,n)"},
    {"fill_p",  py_fill_p,  METH_VARARGS, "fill_p(dp,val,n)"},
    /* Fast tensor factory — C-level creation bypasses Python interpreter */
    {"moments_f32",         py_moments_f32,          METH_VARARGS,
     "moments_f32(src,n,mu) -> (m2,m3,m4) central moments"},
    {"median_filter_2d_f32",  py_median_filter_2d_f32,  METH_VARARGS,
     "median_filter_2d_f32(src,H,W,size) -> bytearray H*W float32"},
    {"maximum_filter_2d_f32", py_maximum_filter_2d_f32, METH_VARARGS,
     "maximum_filter_2d_f32(src,H,W,size) -> bytearray H*W float32"},
    {"correlate1d_f32",     py_correlate1d_f32,      METH_VARARGS, "correlate1d_f32(x,k,pad) -> bytearray"},
    {"fft_convolve_f32",    py_fft_convolve_f32,     METH_VARARGS,
     "fft_convolve_f32(x,nx,h,nh,conj_h) -> bytearray of float32 (full mode)"},
    {"fft_1d_f32",          py_fft_1d_f32,           METH_VARARGS,
     "fft_1d_f32(x,n,inverse) -> bytearray 2*n float32 re/im interleaved"},
    {"fft_1d_inplace_f32",  py_fft_1d_inplace_f32,  METH_VARARGS,
     "fft_1d_inplace_f32(src,re_out,im_out,n,inverse) -> None"},
    {"build_stft_frames_f32", py_build_stft_frames_f32, METH_VARARGS,
     "build_stft_frames_f32(sig,win,n_sig,win_len,n_fft,hop) -> frames bytearray"},
    {"batch_rfft_f32",      py_batch_rfft_f32,       METH_VARARGS,
     "batch_rfft_f32(frames_buf,n_frames,n_fft) -> bytearray re/im interleaved"},
    {"rank_f32",            py_rank_f32,             METH_VARARGS,
     "rank_f32(src_buf, n) -> bytearray of float32 ranks (1-based, avg ties)"},
    {"pearsonr_f32",        py_pearsonr_f32,         METH_VARARGS,
     "pearsonr_f32(x,y,n) -> (r,cov,sx,sy) single-pass Pearson"},
    {"gamma_sample_f32",    py_gamma_sample_f32,     METH_VARARGS,
     "gamma_sample_f32(n, alpha, beta, seed) -> bytearray of float32 gamma samples"},
    {"complex_mul_f32",     py_complex_mul_f32,      METH_VARARGS,
     "complex_mul_f32(xre,xim,hre,him,cre_out,cim_out,n,conj) — elementwise complex multiply"},
    {"conv2d_sep_axis_f32", py_conv2d_sep_axis_f32, METH_VARARGS,
     "conv2d_sep_axis_f32(src,dst,H,W,K,ker,axis,mode) — fast 2D separable conv"},
    {"uniform_filter_2d_f32", py_uniform_filter_2d_f32, METH_VARARGS,
     "uniform_filter_2d_f32(src,H,W,size,mode) — O(N) box filter via sliding window sum"},
    {"sep_conv_2d_f32",       py_sep_conv_2d_f32,      METH_VARARGS,
     "sep_conv_2d_f32(src,H,W,ker,K,mode) — 2D separable conv both axes in one C call"},
    {"sep_conv_2d_asym_f32",  py_sep_conv_2d_asym_f32, METH_VARARGS,
     "sep_conv_2d_asym_f32(src,H,W,ker_row,Kr,ker_col,Kc,mode) — 2D sep conv different row/col kernels"},
    {"eye_f32",            py_eye_f32,           METH_VARARGS, "eye_f32(dst, n) — fill n×n identity"},
    {"arange_f32",         py_arange_f32,        METH_VARARGS, "arange_f32(dst, start, step)"},
    {"where_bool_f32",     py_where_bool_f32,    METH_VARARGS, "where_bool_f32(cond_u8, a, b, dst)"},
    {"rand_f32_buf",       py_rand_f32_buf,      METH_VARARGS, "rand_f32_buf(dst, seed) -> None"},
    {"cat_bufs_f32",       py_cat_bufs_f32,      METH_VARARGS, "cat_bufs_f32(dst, bufs_list) -> None"},
    {"axpy_f32",           py_axpy_f32,          METH_VARARGS, "axpy(src, alpha, dst)"},
    /* Reductions float32 */
    {"sum_f32",            py_sum_f32,           METH_VARARGS, "sum(src) -> float"},
    {"prod_f32",           (PyCFunction)(void*)py_prod_f32, METH_FASTCALL, "prod_f32(buf) -> float"},
    {"max_f32",            py_max_f32,           METH_VARARGS, "max(src) -> float"},
    {"min_f32",            py_min_f32,           METH_VARARGS, "min(src) -> float"},
    {"argmax_f32",         py_argmax_f32,        METH_VARARGS, "argmax(src) -> int"},
    {"argmin_f32",         py_argmin_f32,        METH_VARARGS, "argmin(src) -> int"},
    /* Softmax float32 */
    {"softmax_rows_f32",     py_softmax_rows,      METH_VARARGS, "softmax_rows(src, dst, rows, cols)"},
    {"log_softmax_rows_f32", py_log_softmax_rows,  METH_VARARGS, "log_softmax_rows(src, dst, rows, cols)"},
    /* MatMul */
    {"gemv_f32",           py_gemv_f32,           METH_VARARGS, "gemv_f32(A, x, y, M, K) — y=A@x"},
    {"matmul_f32",         py_matmul_f32,        METH_VARARGS, "matmul_f32(A, B, C, M, K, N)"},
    {"bmm_f32",            py_bmm_f32,           METH_VARARGS, "bmm_f32(A, B, C, batch, M, K, N) — batched matmul"},
    {"bmm_nt_f32",         py_bmm_nt_f32,        METH_VARARGS, "bmm_nt_f32(A, B, C, batch, M, N, K) — batched A @ B^T"},
    {"matmul_act_f32",     py_matmul_act_f32,    METH_VARARGS, "matmul_act_f32(A,B,C,M,K,N,post_op)"},
    {"dot_f32",            py_dot_f32,           METH_VARARGS, "dot_f32(a, b) -> float"},
    {"outer_f32",          py_outer_f32,         METH_VARARGS, "outer_f32(a, b, out, n, m) — outer product"},
    {"norm_f32",           py_norm_f32,          METH_VARARGS, "norm_f32(a) -> float — L2 norm"},
    {"mse_f32",            py_mse_f32,           METH_VARARGS, "mse_f32(pred, target, n) -> float — single-pass MSE"},
    {"mae_f32",            py_mae_f32,           METH_VARARGS, "mae_f32(pred, target, n) -> float — single-pass MAE"},
    /* Float64 key ops */
    /* Normalization */
    {"var_f32",              py_var_f32,              METH_VARARGS, "var(src[,unbiased]) -> (mean,var)"},
    {"zscore_f32",           py_zscore_f32,           METH_VARARGS, "zscore(src,dst,eps) — in-place (x-mean)/(std+eps)"},
    {"hann_window_f32",      py_hann_window_f32,      METH_VARARGS, "hann_window(dst,n)"},
    {"layer_norm_f32",       py_layer_norm_f32,       METH_VARARGS, "layer_norm(src,dst,gamma,beta,rows,norm_size,eps)"},
    {"rms_norm_f32",         py_rms_norm_f32,         METH_VARARGS, "rms_norm(src,dst,weight,rows,norm_size,eps)"},
    {"batch_norm_f32",       py_batch_norm_f32,       METH_VARARGS, "batch_norm(x,out,mean,rstd,gamma,beta,xhat,N,C,eps)"},
    {"bn_update_running_f32", py_bn_update_running_f32, METH_VARARGS, "bn_update_running(mean,rstd,rm,rv,C,momentum,eps,N)"},
    {"batch_norm_backward_f32", py_batch_norm_backward_f32, METH_VARARGS, "batch_norm_bwd(dy,xhat,rstd,gamma,dx,dgamma,dbeta,N,C)"},
    {"bn_eval_nchw_f32",     py_bn_eval_nchw_f32,     METH_VARARGS, "bn_eval_nchw(x,out,scale,offset,N,C,HW)"},
    {"add_bias_rows_f32",    py_add_bias_rows_f32,    METH_VARARGS, "add_bias_rows(out,bias,N,C) — out[n] += bias for all rows"},
    /* Transpose + axial */
    {"transpose_f32",        py_transpose_f32,        METH_VARARGS, "transpose(src,dst,rows,cols)"},
    {"randn_f32",            py_randn_f32,            METH_VARARGS, "randn_f32(dst, n) — fill dst with standard normal samples"},
    {"sum_axis_f32",         py_sum_axis_f32,         METH_VARARGS, "sum_axis(src,dst,rows,cols,axis)"},
    {"max_axis_f32",         py_max_axis_f32,         METH_VARARGS, "max_axis(src,dst,rows,cols,axis)"},
    /* Where + comparison */
    /* Activation backward */
    {"relu_backward_f32",    py_relu_backward_f32,    METH_VARARGS, "relu_backward(go,out,gi)"},
    {"sigmoid_backward_f32", py_sigmoid_backward_f32, METH_VARARGS, "sigmoid_backward(go,out,gi)"},
    {"tanh_backward_f32",    py_tanh_backward_f32,    METH_VARARGS, "tanh_backward(go,out,gi)"},
    /* Pow + fused loss */
    {"pow_f32",              py_pow_f32,              METH_VARARGS, "pow(a,b,dst)"},
    /* Optimizer kernels */
    {"adam_step_f32",        py_adam_step_f32,        METH_VARARGS, "adam_step(p,g,m,v,lr,b1,b2,eps,wd,bc1,bc2)"},
    {"sgd_step_f32",         py_sgd_step_f32,         METH_VARARGS, "sgd_step(p,g,buf,lr,mom,damp,wd,nesterov)"},
    {"log_prob_normal_f32",  py_log_prob_normal_f32,  METH_VARARGS, "log_prob_normal(x, dst, mu, sigma)"},
    /* Capability query */
    {"fft_rows_f32",         py_fft_rows_f32,         METH_VARARGS, "fft_rows(re,im,rows,cols,inverse)"},
    {"fft_copy_rows_f32",    py_fft_copy_rows_f32,    METH_VARARGS, "fft_copy_rows(src,re,im,rows,cols,inverse) — copy+zero+fft in one C call"},
    {"rfft_f32",             py_rfft_f32,             METH_VARARGS, "rfft_f32(src) -> (re_bytes, im_bytes) of n//2+1"},
    {"has_avx2",             py_has_avx2,             METH_NOARGS,  "has_avx2() -> bool"},
    /* Trig */
    {"sin_f32",              py_sin_f32,              METH_VARARGS, "sin(src, dst)"},
    {"cos_f32",              py_cos_f32,              METH_VARARGS, "cos(src, dst)"},
    /* Activation backward (C-speed) */
    {"exp_backward_f32",    py_exp_backward_f32,     METH_VARARGS, "exp_backward(go, out, gi)"},
    {"log_backward_f32",    py_log_backward_f32,     METH_VARARGS, "log_backward(go, inp, gi)"},
    {"sqrt_backward_f32",   py_sqrt_backward_f32,    METH_VARARGS, "sqrt_backward(go, out, gi)"},
    {"sin_backward_f32",    py_sin_backward_f32,     METH_VARARGS, "sin_backward(go, inp, gi)"},
    {"cos_backward_f32",    py_cos_backward_f32,     METH_VARARGS, "cos_backward(go, inp, gi)"},
    /* im2col / col2im for Conv2d */
    {"im2col_f32",          py_im2col_f32,           METH_VARARGS, "im2col(inp,col,N,C,H,W,Kh,Kw,Sh,Sw,Ph,Pw)"},
    /* BF16 GEMM */
    {"gemm_bf16_f32",       py_gemm_bf16_f32,        METH_VARARGS, "gemm_bf16_f32(A_bf16,B_bf16,C_f32,M,K,N)"},
    /* New AVX2 kernels */
    {NULL, NULL, 0, NULL}
};

/* ---- ISPC bridge (compiled separately, linked in) ---- */
#ifdef VP_HAVE_ISPC
#include "../ispc/vp_ispc_bridge.c"
#endif

/* Merged method table: AVX2 methods + ISPC methods (when available) */
static PyMethodDef* _build_methods(void) {
#ifdef VP_HAVE_ISPC
    /* Count entries in each table */
    int n_core = 0, n_ispc = 0;
    while (vp_core_methods[n_core].ml_name) n_core++;
    while (vp_ispc_methods[n_ispc].ml_name) n_ispc++;
    int total = n_core + n_ispc + 1; /* +1 for sentinel */
    PyMethodDef *merged = (PyMethodDef*)malloc(total * sizeof(PyMethodDef));
    if (!merged) return vp_core_methods; /* fallback */
    memcpy(merged,          vp_ispc_methods, n_ispc  * sizeof(PyMethodDef));
    memcpy(merged + n_ispc, vp_core_methods, n_core  * sizeof(PyMethodDef));   /* later entries win */
    merged[n_core + n_ispc] = (PyMethodDef){NULL, NULL, 0, NULL};
    return merged;
#else
    return vp_core_methods;
#endif
}

static struct PyModuleDef vp_core_module = {
    PyModuleDef_HEAD_INIT,
    "_vp_core",
    "vectorphile AVX2/FMA + ISPC core kernels",
    -1,
    NULL   /* filled in PyInit__vp_core below */
};

/* Warm the OpenMP thread pool at module load: a no-op parallel for so the
 * OS has already created all worker threads before the first real kernel call.
 * Without this, the first parallel region incurs 100-200 µs thread-spawn cost. */
static void vp_omp_warmup(void) {
#ifdef _OPENMP
    /* Fire a tiny parallel region unconditionally so the OS creates all OMP
     * worker threads now. Without this the first real parallel kernel call
     * incurs a 100-200 µs thread-spawn penalty on Windows. */
    volatile int x = 0;
    VP_PRAGMA(omp parallel) { VP_PRAGMA(omp atomic) x++; }
    (void)x;
#endif
}

PyMODINIT_FUNC PyInit__vp_core(void) {
    /* Set OMP threads to passive (sleep) wait after parallel sections.
     * Without this, spinning threads starve the Python main thread between
     * two sequential parallel regions (e.g., forward + backward in SGD). */
#ifdef _OPENMP
    _putenv("OMP_WAIT_POLICY=passive");
#endif
    vp_omp_warmup();   /* prime OMP thread pool: eliminates 100-200µs first-call latency */
    vp_core_module.m_methods = _build_methods();
    PyObject *m = PyModule_Create(&vp_core_module);
    if (!m) return NULL;
    if (!va_module(m) || !vt_module(m)) { Py_DECREF(m); return NULL; }
    /* Expose VP_POST_* constants so Python can pass them to matmul_act_f32 */
    {   /* start from OS entropy; rng_seed() makes runs repeatable */
        PyObject *os_ = PyImport_ImportModule("os"), *r = os_ ? PyObject_CallMethod(os_, "urandom", "i", 8) : NULL;
        if (r) { memcpy(vpo_rng.key, PyBytes_AS_STRING(r), 8); vpo_rng.ctr = 0; }
        else PyErr_Clear();
        Py_XDECREF(r); Py_XDECREF(os_);
    }
    PyModule_AddIntConstant(m, "POST_NONE",    VP_POST_NONE);
    PyModule_AddIntConstant(m, "POST_RELU",    VP_POST_RELU);
    PyModule_AddIntConstant(m, "POST_GELU",    VP_POST_GELU);
    PyModule_AddIntConstant(m, "POST_SILU",    VP_POST_SILU);
    PyModule_AddIntConstant(m, "POST_SIGMOID", VP_POST_SIGMOID);
    PyModule_AddIntConstant(m, "POST_TANH",    VP_POST_TANH);
    return m;
}
