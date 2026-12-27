/*
 * vp_ops.h - element-wise operations, their gradients, reductions, random numbers and
 * linear solves, built on vp_math.h / vp_random.h and the thread pool in vp_core.c.
 *
 * Every element-wise operation is one row of vpo_table: a forward vector function, and a
 * gradient function g * f'(x). Python looks the row up once by name (op_id) and passes the index.
 */
#ifndef VP_OPS_H
#define VP_OPS_H
#if defined(_MSC_VER) && !defined(__clang__)
#pragma float_control(precise, on, push)
#endif

#define VPO_HEAVY 32768        /* elements worth threading: transcendental ops */
#define VPO_LIGHT 65536        /* ... and memory-bound ones */

typedef void (*vpo_slice)(const float*, float*, ptrdiff_t, ptrdiff_t);

static void vpo_par(vpo_slice fn, const float *src, float *dst, Py_ssize_t n, Py_ssize_t threshold) {
#ifdef VP_HAVE_TPOOL
    vp_tpool_run_t(fn, src, dst, n, threshold);
#elif defined(_OPENMP)
    if (n < threshold) { fn(src, dst, 0, n); return; }
#pragma omp parallel
    {
        Py_ssize_t nt = omp_get_num_threads(), t = omp_get_thread_num();
        Py_ssize_t c = (n + nt - 1) / nt; if (c >= 64) c = (c + 63) & ~(Py_ssize_t)63;
        Py_ssize_t s = t * c < n ? t * c : n, e = s + c < n ? s + c : n;
        if (s < e) fn(src, dst, s, e);
    }
#else
    (void)threshold; fn(src, dst, 0, n);
#endif
}

/* ── kernels with the names the rest of vp_core.c uses ─────────────────────────────────── */
#define VPO_KERNEL(OP, TH) \
static void vp_##OP##_f32_kernel(const float *src, float *dst, Py_ssize_t n) { vpo_par(vpm_##OP##_slice, src, dst, n, TH); }
VPO_KERNEL(relu, VPO_LIGHT)   VPO_KERNEL(abs, VPO_LIGHT)    VPO_KERNEL(neg, VPO_LIGHT)   VPO_KERNEL(sqrt, VPO_LIGHT)
VPO_KERNEL(sign, VPO_LIGHT)   VPO_KERNEL(floor, VPO_LIGHT)  VPO_KERNEL(ceil, VPO_LIGHT)  VPO_KERNEL(round, VPO_LIGHT)
VPO_KERNEL(hardsigmoid, VPO_LIGHT) VPO_KERNEL(hardswish, VPO_LIGHT)
VPO_KERNEL(exp, VPO_HEAVY)    VPO_KERNEL(log, VPO_HEAVY)    VPO_KERNEL(log2, VPO_HEAVY)  VPO_KERNEL(log10, VPO_HEAVY)
VPO_KERNEL(sigmoid, VPO_HEAVY) VPO_KERNEL(tanh, VPO_HEAVY)  VPO_KERNEL(silu, VPO_HEAVY)  VPO_KERNEL(gelu, VPO_HEAVY)
VPO_KERNEL(softplus, VPO_HEAVY) VPO_KERNEL(mish, VPO_HEAVY) VPO_KERNEL(selu, VPO_HEAVY)  VPO_KERNEL(celu, VPO_HEAVY)
VPO_KERNEL(erf, VPO_HEAVY)    VPO_KERNEL(sin, VPO_HEAVY)    VPO_KERNEL(cos, VPO_HEAVY)

/* ── operations taking a second (and third) input; the GIL makes the globals single-user ── */
static const float *vpo_y, *vpo_z;
static float vpo_p0, vpo_p1;

/* EXPR sees a = src[i..], b = y[i..], c = z[i..] */
#define VPO_MULTI(NAME, NIN, EXPR)                                                                  \
static void NAME(const float *src, float *dst, ptrdiff_t i, ptrdiff_t end) {                        \
    const float *y = vpo_y, *z = vpo_z; const __m256 p0 = _mm256_set1_ps(vpo_p0), p1 = _mm256_set1_ps(vpo_p1); \
    (void)y; (void)z; (void)p0; (void)p1;                                                           \
    for (; i <= end - 8; i += 8) {                                                                  \
        __m256 a = _mm256_loadu_ps(src + i);                                                        \
        __m256 b = (NIN) > 1 ? _mm256_loadu_ps(y + i) : a, c = (NIN) > 2 ? _mm256_loadu_ps(z + i) : a; \
        (void)b; (void)c; _mm256_storeu_ps(dst + i, (EXPR));                                        \
    }                                                                                               \
    if (i < end) {                                                                                  \
        __m256i m = vpm_tail_mask(end - i); __m256 a = _mm256_maskload_ps(src + i, m);              \
        __m256 b = (NIN) > 1 ? _mm256_maskload_ps(y + i, m) : a, c = (NIN) > 2 ? _mm256_maskload_ps(z + i, m) : a; \
        (void)b; (void)c; _mm256_maskstore_ps(dst + i, m, (EXPR));                                  \
    }                                                                                               \
}
#define VPO_ONE vF(1.0f)
#define VPO_MUL _mm256_mul_ps
#define VPO_ADD _mm256_add_ps
#define VPO_SUB _mm256_sub_ps
#define VPO_DIV _mm256_div_ps
#define VPO_LT(a, b) _mm256_cmp_ps(a, b, _CMP_LT_OQ)
#define VPO_GT(a, b) _mm256_cmp_ps(a, b, _CMP_GT_OQ)
#define VPO_0 _mm256_setzero_ps()

VPO_MULTI(vpo_swiglu_s, 2, VPO_MUL(a, vpm_silu(b)))
VPO_MULTI(vpo_add_relu_s, 2, vpm_relu(VPO_ADD(a, b)))
VPO_MULTI(vpo_pow_s, 2, vpm_pow(a, b))
VPO_MULTI(vpo_pows_s, 1, vpm_pow(a, p0))
VPO_MULTI(vpo_cube_s, 1, VPO_MUL(VPO_MUL(a, a), a))
VPO_MULTI(vpo_atan2_s, 2, vpm_atan2(a, b))
VPO_MULTI(vpo_hypot_s, 2, vpm_hypot(a, b))
VPO_MULTI(vpo_bce_s, 2, vpm_neg(VPO_ADD(VPO_MUL(b, _mm256_max_ps(vF(-100.0f), vpm_log(a))),
    VPO_MUL(VPO_SUB(VPO_ONE, b), _mm256_max_ps(vF(-100.0f), vpm_log1p(vpm_neg(a)))))))
static void vpo_run2(vpo_slice fn, const float *a, const float *b, float *dst, Py_ssize_t n) {
    vpo_y = b; vpo_par(fn, a, dst, n, VPO_HEAVY);
}
static void vp_swiglu_f32_kernel(const float *a, const float *g, float *d, Py_ssize_t n) { vpo_run2(vpo_swiglu_s, a, g, d, n); }
static void vp_add_relu_f32_kernel(const float *a, const float *b, float *d, Py_ssize_t n) { vpo_run2(vpo_add_relu_s, a, b, d, n); }
static void vp_pow_f32_kernel(const float *a, const float *b, float *d, Py_ssize_t n) { vpo_run2(vpo_pow_s, a, b, d, n); }
static void vp_atan2_f32_kernel(const float *a, const float *b, float *d, Py_ssize_t n) { vpo_run2(vpo_atan2_s, a, b, d, n); }
static void vp_hypot_f32_kernel(const float *a, const float *b, float *d, Py_ssize_t n) { vpo_run2(vpo_hypot_s, a, b, d, n); }
static void vp_bce_f32_kernel(const float *p, const float *t, float *d, Py_ssize_t n) { vpo_run2(vpo_bce_s, p, t, d, n); }
static void vp_pow_scalar_f32(const float *a, float s, float *d, Py_ssize_t n) {
    if (s == 2.0f)       vpo_par(vpm_square_slice, a, d, n, VPO_LIGHT);
    else if (s == -1.0f) vpo_par(vpm_recip_slice, a, d, n, VPO_LIGHT);
    else if (s == 3.0f)  vpo_par(vpo_cube_s, a, d, n, VPO_LIGHT);
    else if (s == 1.0f)  memcpy(d, a, (size_t)n * sizeof(float));
    else { vpo_p0 = s; vpo_par(vpo_pows_s, a, d, n, VPO_HEAVY); }
}

/* ── activations with parameters p0, p1 ─────────────────────────────────────────────────── */
VPO_MULTI(vpo_leaky_relu, 1, vpm_sel(VPO_LT(a, VPO_0), VPO_MUL(a, p0), a))
VPO_MULTI(vpo_elu, 1, vpm_elu(a, VPO_ONE, p0))
VPO_MULTI(vpo_celu, 1, vpm_sel(VPO_LT(a, VPO_0), VPO_MUL(p0, vpm_expm1(VPO_DIV(a, p0))), a))
VPO_MULTI(vpo_clamp, 1, _mm256_min_ps(p1, _mm256_max_ps(p0, a)))
VPO_MULTI(vpo_threshold, 1, vpm_sel(_mm256_cmp_ps(a, p0, _CMP_LE_OQ), p1, a))
VPO_MULTI(vpo_softshrink, 1, vpm_sel(VPO_GT(a, p0), VPO_SUB(a, p0), vpm_sel(VPO_LT(a, vpm_neg(p0)), VPO_ADD(a, p0), _mm256_and_ps(a, _mm256_cmp_ps(a, a, _CMP_UNORD_Q)))))
VPO_MULTI(vpo_hardshrink, 1, vpm_sel(_mm256_cmp_ps(vpm_abs(a), p0, _CMP_LE_OQ), VPO_0, a))
VPO_MULTI(vpo_softsign, 1, VPO_DIV(a, VPO_ADD(VPO_ONE, vpm_abs(a))))
VPO_MULTI(vpo_tanhshrink, 1, VPO_SUB(a, vpm_tanh(a)))
VPO_MULTI(vpo_logsigmoid, 1, vpm_neg(vpm_softplus(vpm_neg(a))))
/* p0 = beta, p1 = threshold on beta*x beyond which it is the identity */
VPO_MULTI(vpo_softplus, 1, vpm_sel(VPO_GT(VPO_MUL(a, p0), p1), a, VPO_DIV(vpm_softplus(VPO_MUL(a, p0)), p0)))

/* ── gradients: a = x, b = upstream gradient ────────────────────────────────────────────── */
VPM_FN __m256 vpo_dsig(__m256 x) { __m256 s = vpm_sigmoid(vpm_abs(x)), t = vpm_sigmoid(vpm_neg(vpm_abs(x))); return VPO_MUL(s, t); }
VPM_FN __m256 vpo_dsilu(__m256 x) { return VPO_ADD(vpm_sigmoid(x), VPO_MUL(x, vpo_dsig(x))); }
VPM_FN __m256 vpo_dtanh(__m256 x) { __m256 c = VPO_DIV(VPO_ONE, vpm_cosh(_mm256_min_ps(vF(80.0f), vpm_abs(x)))); 
    c = VPO_MUL(c, c); return _mm256_or_ps(c, _mm256_cmp_ps(x, x, _CMP_UNORD_Q)); }
VPM_FN __m256 vpo_dmish(__m256 x) {
    __m256 sp = vpm_softplus(x); return VPO_ADD(vpm_tanh(sp), VPO_MUL(VPO_MUL(x, vpo_dtanh(sp)), vpm_sigmoid(x))); }
#define VPO_GRAD(OP, D) VPO_MULTI(vpg_##OP, 2, VPO_MUL(b, (D)))
#define VPO_ZERO_IF(M, V) _mm256_andnot_ps(M, V)
VPO_MULTI(vpg_relu, 2, _mm256_and_ps(VPO_GT(a, VPO_0), b))
VPO_GRAD(abs, vpm_sign(a))
VPO_GRAD(neg, vF(-1.0f))
VPO_GRAD(sqrt, VPO_DIV(vF(0.5f), _mm256_sqrt_ps(a)))
VPO_MULTI(vpg_zero, 1, VPO_0)
VPO_GRAD(square, VPO_ADD(a, a))
VPO_GRAD(recip, vpm_neg(VPO_DIV(VPO_ONE, VPO_MUL(a, a))))
VPO_GRAD(rsqrt, VPO_DIV(vF(-0.5f), VPO_MUL(a, _mm256_sqrt_ps(a))))
VPO_MULTI(vpg_hardsigmoid, 2, _mm256_and_ps(VPO_LT(vpm_abs(a), vF(3.0f)), VPO_MUL(b, vF(1.0f / 6.0f))))
VPO_GRAD(hardswish, vpm_sel(_mm256_cmp_ps(a, vF(-3.0f), _CMP_LE_OQ), VPO_0, vpm_sel(_mm256_cmp_ps(a, vF(3.0f), _CMP_GE_OQ), VPO_ONE, _mm256_fmadd_ps(a, vF(1.0f / 3.0f), vF(0.5f)))))
VPO_GRAD(exp, vpm_exp(a))
VPO_GRAD(exp2, VPO_MUL(vF(0.6931471805599453f), vpm_exp2(a)))
VPO_MULTI(vpg_log, 2, VPO_DIV(b, a))
VPO_GRAD(log2, VPO_DIV(vF(1.4426950408889634f), a))
VPO_GRAD(log10, VPO_DIV(vF(0.4342944819032518f), a))
VPO_MULTI(vpg_log1p, 2, VPO_DIV(b, VPO_ADD(VPO_ONE, a)))
VPO_GRAD(sigmoid, vpo_dsig(a))
VPO_GRAD(silu, vpo_dsilu(a))
VPO_GRAD(tanh, vpo_dtanh(a))
VPO_GRAD(gelu, vpm_gelu_grad(a))
VPO_GRAD(gelu_tanh, vpm_gelu_tanh_grad(a))
VPO_GRAD(mish, vpo_dmish(a))
VPO_GRAD(selu, vpm_sel(VPO_GT(a, VPO_0), vF(1.0507009873554805f), VPO_MUL(vF(1.7580993408473766f), vpm_exp(_mm256_min_ps(VPO_0, a)))))
VPO_GRAD(erf, VPO_MUL(vF(1.1283791670955126f), vpm_exp(vpm_neg(VPO_MUL(a, a)))))
VPO_GRAD(erfc, VPO_MUL(vF(-1.1283791670955126f), vpm_exp(vpm_neg(VPO_MUL(a, a)))))
VPO_GRAD(sin, vpm_cos(a))
VPO_GRAD(cos, vpm_neg(vpm_sin(a)))
VPM_FN __m256 vpo_dtan(__m256 x) { __m256 t = vpm_tan(x); return _mm256_fmadd_ps(t, t, VPO_ONE); }
VPO_GRAD(tan, vpo_dtan(a))
VPO_GRAD(asin, VPO_DIV(VPO_ONE, _mm256_sqrt_ps(VPO_MUL(VPO_SUB(VPO_ONE, a), VPO_ADD(VPO_ONE, a)))))
VPO_GRAD(acos, VPO_DIV(vF(-1.0f), _mm256_sqrt_ps(VPO_MUL(VPO_SUB(VPO_ONE, a), VPO_ADD(VPO_ONE, a)))))
VPO_GRAD(atan, VPO_DIV(VPO_ONE, _mm256_fmadd_ps(a, a, VPO_ONE)))
VPO_GRAD(sinh, vpm_cosh(a))
VPO_GRAD(cosh, vpm_sinh(a))
VPO_GRAD(asinh, VPO_DIV(VPO_ONE, _mm256_sqrt_ps(_mm256_fmadd_ps(a, a, VPO_ONE))))
VPO_GRAD(acosh, VPO_DIV(VPO_ONE, _mm256_sqrt_ps(VPO_MUL(VPO_SUB(a, VPO_ONE), VPO_ADD(a, VPO_ONE)))))
VPO_GRAD(atanh, VPO_DIV(VPO_ONE, VPO_MUL(VPO_SUB(VPO_ONE, a), VPO_ADD(VPO_ONE, a))))
VPM_FN __m256 vpo_dcbrt(__m256 x) { __m256 c = vpm_cbrt(x); return VPO_DIV(vF(1.0f / 3.0f), VPO_MUL(c, c)); }
VPO_GRAD(cbrt, vpo_dcbrt(a))
VPO_GRAD(leaky_relu, vpm_sel(VPO_GT(a, VPO_0), VPO_ONE, p0))
VPO_GRAD(elu, vpm_sel(VPO_GT(a, VPO_0), VPO_ONE, VPO_MUL(p0, vpm_exp(_mm256_min_ps(VPO_0, a)))))
VPO_GRAD(celu, vpm_sel(VPO_GT(a, VPO_0), VPO_ONE, vpm_exp(VPO_DIV(_mm256_min_ps(VPO_0, a), p0))))
VPO_MULTI(vpg_hardtanh, 2, _mm256_and_ps(_mm256_and_ps(VPO_GT(a, p0), VPO_LT(a, p1)), b))
VPO_MULTI(vpg_threshold, 2, _mm256_and_ps(VPO_GT(a, p0), b))
VPO_MULTI(vpg_shrink, 2, _mm256_and_ps(VPO_GT(vpm_abs(a), p0), b))
VPM_FN __m256 vpo_dsoftsign(__m256 x) { __m256 d = VPO_ADD(VPO_ONE, vpm_abs(x)); return VPO_DIV(VPO_ONE, VPO_MUL(d, d)); }
VPO_GRAD(softsign, vpo_dsoftsign(a))
VPM_FN __m256 vpo_sqtanh(__m256 x) { __m256 t = vpm_tanh(x); return VPO_MUL(t, t); }
VPO_GRAD(tanhshrink, vpo_sqtanh(a))
VPO_GRAD(logsigmoid, vpm_sigmoid(vpm_neg(a)))
VPO_GRAD(softplus, vpm_sel(VPO_GT(VPO_MUL(a, p0), p1), VPO_ONE, vpm_sigmoid(VPO_MUL(a, p0))))
VPO_GRAD(expm1, vpm_exp(a))
VPO_GRAD(pow, VPO_MUL(p0, vpm_pow(a, VPO_SUB(p0, VPO_ONE))))
VPO_MULTI(vpg_clamp, 2, _mm256_and_ps(_mm256_and_ps(_mm256_cmp_ps(a, p0, _CMP_GE_OQ), _mm256_cmp_ps(a, p1, _CMP_LE_OQ)), b))
/* the derivatives of sigmoid and tanh as functions of their results */
VPO_MULTI(vpo_sigmoid_y, 1, VPO_MUL(a, VPO_SUB(VPO_ONE, a)))
VPO_GRAD(sigmoid_y, VPO_MUL(a, VPO_SUB(VPO_ONE, a)))
VPO_MULTI(vpo_tanh_y, 1, _mm256_fnmadd_ps(a, a, VPO_ONE))
VPO_GRAD(tanh_y, _mm256_fnmadd_ps(a, a, VPO_ONE))

typedef struct { const char *name; vpo_slice fwd, grad; } vpo_op;
#define R(N) {#N, vpm_##N##_slice, vpg_##N}
#define Z(N) {#N, vpm_##N##_slice, vpg_zero}
#define P(N, G) {#N, vpo_##N, vpg_##G}
static const vpo_op vpo_table[] = {
    R(relu), R(abs), R(neg), R(sqrt), R(square), R(recip), R(rsqrt), R(hardsigmoid), R(hardswish),
    Z(sign), Z(floor), Z(ceil), Z(round), Z(trunc), P(sigmoid_y, sigmoid_y), P(tanh_y, tanh_y),
    R(exp), R(exp2), R(expm1), R(log), R(log2), R(log10), R(log1p), R(sigmoid), R(silu), R(tanh),
    R(gelu), R(gelu_tanh), R(mish), R(selu), R(erf), R(erfc), R(sin), R(cos), R(tan), R(asin), R(acos),
    R(atan), R(sinh), R(cosh), R(asinh), R(acosh), R(atanh), R(cbrt),
    P(leaky_relu, leaky_relu), P(elu, elu), P(celu, celu), P(clamp, clamp), {"hardtanh", vpo_clamp, vpg_hardtanh},
    P(threshold, threshold), P(softshrink, shrink), P(hardshrink, shrink), P(softsign, softsign),
    P(tanhshrink, tanhshrink), P(logsigmoid, logsigmoid), P(softplus, softplus), {"pow", vpo_pows_s, vpg_pow},
};
#undef R
#undef Z
#undef P
#define VPO_NOPS ((int)(sizeof vpo_table / sizeof vpo_table[0]))
#define VPO_NLIGHT 16                                                      /* the cheap functions come first */

/* ── reductions. Sums add 1024-element blocks in float32 and the block totals in double.
 *    max/min/argmax/argmin return NaN (its position) if there is one, like NumPy and PyTorch. ── */
static double vpo_hsum(__m256 v) {
    __m256d d = _mm256_add_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(v)), _mm256_cvtps_pd(_mm256_extractf128_ps(v, 1)));
    __m128d q = _mm_add_pd(_mm256_castpd256_pd128(d), _mm256_extractf128_pd(d, 1));
    return _mm_cvtsd_f64(_mm_add_sd(q, _mm_unpackhi_pd(q, q)));
}
#define VPO_SUMLIKE(NAME, LOAD, SCALAR)                                                             \
static double NAME(const float *p, Py_ssize_t n, float k) {                                         \
    const __m256 vk = _mm256_set1_ps(k); double tot = 0.0; Py_ssize_t i = 0; (void)vk;              \
    while (n - i >= 64) {                                                                           \
        Py_ssize_t stop = i + 1024 < n - 63 ? i + 1024 : i + ((n - i) & ~(Py_ssize_t)63);            \
        __m256 s0 = VPO_0, s1 = VPO_0, s2 = VPO_0, s3 = VPO_0, s4 = VPO_0, s5 = VPO_0, s6 = VPO_0, s7 = VPO_0, x; \
        for (; i < stop; i += 64) {                                                                 \
            x = _mm256_loadu_ps(p+i);    s0 = LOAD(s0); x = _mm256_loadu_ps(p+i+8);  s1 = LOAD(s1); \
            x = _mm256_loadu_ps(p+i+16); s2 = LOAD(s2); x = _mm256_loadu_ps(p+i+24); s3 = LOAD(s3); \
            x = _mm256_loadu_ps(p+i+32); s4 = LOAD(s4); x = _mm256_loadu_ps(p+i+40); s5 = LOAD(s5); \
            x = _mm256_loadu_ps(p+i+48); s6 = LOAD(s6); x = _mm256_loadu_ps(p+i+56); s7 = LOAD(s7); \
        }                                                                                           \
        tot += vpo_hsum(VPO_ADD(VPO_ADD(VPO_ADD(s0,s1),VPO_ADD(s2,s3)), VPO_ADD(VPO_ADD(s4,s5),VPO_ADD(s6,s7)))); \
    }                                                                                               \
    for (; i < n; i++) { double x = p[i]; tot += (SCALAR); }                                        \
    return tot;                                                                                     \
}
#define VPO_L1(s) VPO_ADD(s, x)
#define VPO_L2(s) _mm256_fmadd_ps(x, x, s)
#define VPO_LD(s) vpo_sqdev(s, x, vk)
VPM_FN __m256 vpo_sqdev(__m256 s, __m256 x, __m256 k) { __m256 d = VPO_SUB(x, k); return _mm256_fmadd_ps(d, d, s); }
VPO_SUMLIKE(vpo_sum1, VPO_L1, x)
VPO_SUMLIKE(vpo_sum2, VPO_L2, x * x)
VPO_SUMLIKE(vpo_sumd, VPO_LD, (x - k) * (x - k))

static float vpo_max1(const float *p, Py_ssize_t n) {
    __m256 m0 = _mm256_set1_ps(-INFINITY), m1 = m0, m2 = m0, m3 = m0, u = VPO_0; Py_ssize_t i = 0; float r[8], best;
    for (; i <= n - 32; i += 32) {
        __m256 a = _mm256_loadu_ps(p+i), b = _mm256_loadu_ps(p+i+8), c = _mm256_loadu_ps(p+i+16), d = _mm256_loadu_ps(p+i+24);
        u = _mm256_or_ps(u, _mm256_or_ps(_mm256_cmp_ps(a, b, _CMP_UNORD_Q), _mm256_cmp_ps(c, d, _CMP_UNORD_Q)));
        m0 = _mm256_max_ps(a, m0); m1 = _mm256_max_ps(b, m1); m2 = _mm256_max_ps(c, m2); m3 = _mm256_max_ps(d, m3);
    }
    if (_mm256_movemask_ps(u)) return NAN;
    _mm256_storeu_ps(r, _mm256_max_ps(_mm256_max_ps(m0, m1), _mm256_max_ps(m2, m3)));
    best = r[0]; { int k; for (k = 1; k < 8; k++) if (r[k] > best) best = r[k]; }
    for (; i < n; i++) { if (p[i] != p[i]) return NAN; if (p[i] > best) best = p[i]; }
    return best;
}
static float vpo_min1(const float *p, Py_ssize_t n) {
    __m256 m0 = _mm256_set1_ps(INFINITY), m1 = m0, m2 = m0, m3 = m0, u = VPO_0; Py_ssize_t i = 0; float r[8], best;
    for (; i <= n - 32; i += 32) {
        __m256 a = _mm256_loadu_ps(p+i), b = _mm256_loadu_ps(p+i+8), c = _mm256_loadu_ps(p+i+16), d = _mm256_loadu_ps(p+i+24);
        u = _mm256_or_ps(u, _mm256_or_ps(_mm256_cmp_ps(a, b, _CMP_UNORD_Q), _mm256_cmp_ps(c, d, _CMP_UNORD_Q)));
        m0 = _mm256_min_ps(a, m0); m1 = _mm256_min_ps(b, m1); m2 = _mm256_min_ps(c, m2); m3 = _mm256_min_ps(d, m3);
    }
    if (_mm256_movemask_ps(u)) return NAN;
    _mm256_storeu_ps(r, _mm256_min_ps(_mm256_min_ps(m0, m1), _mm256_min_ps(m2, m3)));
    best = r[0]; { int k; for (k = 1; k < 8; k++) if (r[k] < best) best = r[k]; }
    for (; i < n; i++) { if (p[i] != p[i]) return NAN; if (p[i] < best) best = p[i]; }
    return best;
}
/* threaded: the pool hands out parts, each a multiple of 1024 elements */
#define VPO_PARTS 32
static const float *vpo_rsrc; static Py_ssize_t vpo_rn, vpo_rpart; static int vpo_rkind; static float vpo_rk;
static double vpo_rout[VPO_PARTS];
static void vpo_red_s(const float *a, float *b, ptrdiff_t s, ptrdiff_t e) {
    (void)a; (void)b;
    for (; s < e; s++) {
        Py_ssize_t o = s * vpo_rpart, m = vpo_rn - o < vpo_rpart ? vpo_rn - o : vpo_rpart;
        if (m <= 0) { vpo_rout[s] = vpo_rkind == 3 ? -INFINITY : vpo_rkind == 4 ? INFINITY : 0.0; continue; }
        vpo_rout[s] = vpo_rkind == 0 ? vpo_sum1(vpo_rsrc + o, m, 0) : vpo_rkind == 1 ? vpo_sum2(vpo_rsrc + o, m, 0)
                    : vpo_rkind == 2 ? vpo_sumd(vpo_rsrc + o, m, vpo_rk) : vpo_rkind == 3 ? vpo_max1(vpo_rsrc + o, m) : vpo_min1(vpo_rsrc + o, m);
    }
}
static double vpo_reduce(const float *p, Py_ssize_t n, int kind, float k) {
    int i; double r;
    if (n < 131072 || kind > 4)
        return kind == 0 ? vpo_sum1(p, n, 0) : kind == 1 ? vpo_sum2(p, n, 0) : kind == 2 ? vpo_sumd(p, n, k) : kind == 3 ? vpo_max1(p, n) : vpo_min1(p, n);
    vpo_rsrc = p; vpo_rn = n; vpo_rkind = kind; vpo_rk = k;
    vpo_rpart = ((n / VPO_PARTS) + 1024) & ~(Py_ssize_t)1023;
    vpo_par(vpo_red_s, NULL, NULL, VPO_PARTS, 2);
    r = vpo_rout[0];
    for (i = 1; i < VPO_PARTS; i++) {
        double v = vpo_rout[i];
        if (kind < 3) r += v;
        else if (r == r && (v != v || (kind == 3 ? v > r : v < r))) r = v;
    }
    return r;
}
static float vp_sum_f32_kernel(const float *p, Py_ssize_t n) { return (float)vpo_reduce(p, n, 0, 0); }
static float vp_max_f32_kernel(const float *p, Py_ssize_t n) { return (float)vpo_reduce(p, n, 3, 0); }
static float vp_min_f32_kernel(const float *p, Py_ssize_t n) { return (float)vpo_reduce(p, n, 4, 0); }
static float vp_prod_f32_kernel(const float *p, Py_ssize_t n) {
    __m256d a = _mm256_set1_pd(1.0), b = a, c = a, d = a; double r[4], t; Py_ssize_t i = 0;
    for (; i <= n - 16; i += 16) {      /* double: 1e-30 * 1e30 * ... must not underflow on the way */
        a = _mm256_mul_pd(a, _mm256_cvtps_pd(_mm_loadu_ps(p+i)));   b = _mm256_mul_pd(b, _mm256_cvtps_pd(_mm_loadu_ps(p+i+4)));
        c = _mm256_mul_pd(c, _mm256_cvtps_pd(_mm_loadu_ps(p+i+8))); d = _mm256_mul_pd(d, _mm256_cvtps_pd(_mm_loadu_ps(p+i+12)));
    }
    _mm256_storeu_pd(r, _mm256_mul_pd(_mm256_mul_pd(a, b), _mm256_mul_pd(c, d)));
    t = r[0] * r[1] * r[2] * r[3];
    for (; i < n; i++) t *= p[i];
    return (float)t;
}
static Py_ssize_t vpo_find(const float *p, Py_ssize_t n, float v) {        /* first p[i] == v, or first NaN if v is NaN */
    const __m256 k = _mm256_set1_ps(v); const int nan_ = v != v; Py_ssize_t i = 0;
    for (; i <= n - 8; i += 8) {
        __m256 x = _mm256_loadu_ps(p + i);
        int m = _mm256_movemask_ps(nan_ ? _mm256_cmp_ps(x, x, _CMP_UNORD_Q) : _mm256_cmp_ps(x, k, _CMP_EQ_OQ));
        if (m) { while (!(m & 1)) { m >>= 1; i++; } return i; }
    }
    for (; i < n; i++) if (nan_ ? p[i] != p[i] : p[i] == v) return i;
    return 0;
}
static Py_ssize_t vp_argmax_f32_kernel(const float *p, Py_ssize_t n) { return n ? vpo_find(p, n, vp_max_f32_kernel(p, n)) : -1; }
static Py_ssize_t vp_argmin_f32_kernel(const float *p, Py_ssize_t n) { return n ? vpo_find(p, n, vp_min_f32_kernel(p, n)) : -1; }

static int vpo_views(PyObject *args[], Py_buffer *v, int nv, Py_ssize_t *n) {    /* the last one is writable */
    int i;
    for (i = 0; i < nv; i++) {
        if (PyObject_GetBuffer(args[i], &v[i], i == nv - 1 ? PyBUF_WRITABLE : PyBUF_SIMPLE) < 0) goto fail;
        if (i && v[i].len != v[0].len) { PyErr_SetString(PyExc_ValueError, "buffer sizes differ"); i++; goto fail; }
    }
    *n = v[0].len / (Py_ssize_t)sizeof(float); return 1;
fail:
    while (--i >= 0) PyBuffer_Release(&v[i]);
    return 0;
}
/* ── softmax over rows: e^(x - max), totals per 1024 elements in double. log-softmax subtracts the
 *    maximum first, so results near 0 keep their digits. ─────────────────────────────────── */
static double vpo_exp_row(const float *x, float *d, Py_ssize_t n, float m) {    /* d = e^(x-m), or NULL; returns the sum */
    const __m256 vm = _mm256_set1_ps(m); double tot = 0.0; Py_ssize_t i = 0;
    while (i <= n - 8) {
        Py_ssize_t stop = i + 1024 < n - 7 ? i + 1024 : i + ((n - i) & ~(Py_ssize_t)7);
        __m256 a = VPO_0, b = VPO_0;
        for (; i <= stop - 16; i += 16) {
            __m256 e = vpm_exp_nonpos(VPO_SUB(_mm256_loadu_ps(x+i), vm)), f = vpm_exp_nonpos(VPO_SUB(_mm256_loadu_ps(x+i+8), vm));
            if (d) { _mm256_storeu_ps(d+i, e); _mm256_storeu_ps(d+i+8, f); }
            a = VPO_ADD(a, e); b = VPO_ADD(b, f);
        }
        for (; i < stop; i += 8) { __m256 e = vpm_exp_nonpos(VPO_SUB(_mm256_loadu_ps(x+i), vm)); if (d) _mm256_storeu_ps(d+i, e); a = VPO_ADD(a, e); }
        tot += vpo_hsum(VPO_ADD(a, b));
    }
    if (i < n) {
        __m256i k = vpm_tail_mask(n - i);
        __m256 e = _mm256_and_ps(vpm_exp_nonpos(VPO_SUB(_mm256_maskload_ps(x+i, k), vm)), _mm256_castsi256_ps(k));
        if (d) _mm256_maskstore_ps(d+i, k, e);
        tot += vpo_hsum(e);
    }
    return tot;
}
static void vp_softmax_row_f32(const float *x, float *d, Py_ssize_t n) {
    const __m256 k = _mm256_set1_ps((float)(1.0 / vpo_exp_row(x, d, n, vpo_max1(x, n)))); Py_ssize_t i = 0;
    for (; i <= n - 8; i += 8) _mm256_storeu_ps(d+i, VPO_MUL(k, _mm256_loadu_ps(d+i)));
    for (; i < n; i++) d[i] *= _mm256_cvtss_f32(k);
}
static void vp_log_softmax_row_f32(const float *x, float *d, Py_ssize_t n) {
    float m = vpo_max1(x, n), l = (float)log(vpo_exp_row(x, NULL, n, m)); Py_ssize_t i = 0;
    const __m256 vm = _mm256_set1_ps(m), vl = _mm256_set1_ps(l);
    for (; i <= n - 8; i += 8) _mm256_storeu_ps(d+i, VPO_SUB(VPO_SUB(_mm256_loadu_ps(x+i), vm), vl));
    for (; i < n; i++) d[i] = (x[i] - m) - l;
}
static Py_ssize_t vpo_cols; static int vpo_logsm;
static void vpo_softmax_s(const float *x, float *d, ptrdiff_t s, ptrdiff_t e) {
    for (; s < e; s++) if (vpo_logsm) vp_log_softmax_row_f32(x + s*vpo_cols, d + s*vpo_cols, vpo_cols);
                       else vp_softmax_row_f32(x + s*vpo_cols, d + s*vpo_cols, vpo_cols);
}
static PyObject* vpo_softmax_py(PyObject *args, int is_log) {
    PyObject *o[2]; Py_buffer v[2]; Py_ssize_t rows, cols, n;
    if (!PyArg_ParseTuple(args, "OOnn", &o[0], &o[1], &rows, &cols)) return NULL;
    if (!vpo_views(o, v, 2, &n)) return NULL;
    if (rows < 0 || cols < 1 || rows * cols > n) { PyErr_SetString(PyExc_ValueError, "softmax: rows * cols exceeds the buffer"); PyBuffer_Release(&v[0]); PyBuffer_Release(&v[1]); return NULL; }
    vpo_cols = cols; vpo_logsm = is_log;
    vpo_par(vpo_softmax_s, (const float*)v[0].buf, (float*)v[1].buf, rows, rows * cols >= 16384 ? 2 : rows + 1);
    PyBuffer_Release(&v[0]); PyBuffer_Release(&v[1]); Py_RETURN_NONE;
}
static PyObject* py_softmax_rows(PyObject *self, PyObject *a) { (void)self; return vpo_softmax_py(a, 0); }
static PyObject* py_log_softmax_rows(PyObject *self, PyObject *a) { (void)self; return vpo_softmax_py(a, 1); }

/* ── random numbers: one generator for the whole library ────────────────────────────────── */
static vpr_state vpo_rng;
static float vpo_rlo, vpo_rhi; static int vpo_rmode;
static void vpo_rand_s(const float *a, float *dst, ptrdiff_t s, ptrdiff_t e) {
    (void)a;
    if (vpo_rmode == 0) vpr_fill_uniform(&vpo_rng, dst, s, e, vpo_rlo, vpo_rhi);
    else if (vpo_rmode == 1) vpr_fill_normal(&vpo_rng, dst, s, e, vpo_rlo, vpo_rhi);
    else vpr_fill_bernoulli(&vpo_rng, dst, s, e, vpo_rlo, vpo_rhi);
}
/* mode 0: uniform on [p0, p0+p1); 1: normal(mean p0, std p1); 2: p1 with probability p0, else 0 */
static void vpo_rand_fill(float *dst, Py_ssize_t n, int mode, float p0, float p1) {
    vpo_rmode = mode; vpo_rlo = p0; vpo_rhi = p1;
    vpo_par(vpo_rand_s, NULL, dst, n, VPO_HEAVY);          /* parts are multiples of 64 elements */
    vpo_rng.ctr += vpr_blocks_for(n);
}

/* ── LU with partial pivoting, double precision, row-major ───────────────────────────────── */
static double *vpo_lu_a; static Py_ssize_t vpo_lu_n, vpo_lu_k, vpo_lu_kb;
static void vpo_axpy(double *y, const double *x, double f, Py_ssize_t n) {      /* y -= f x */
    const __m256d vf = _mm256_set1_pd(f); Py_ssize_t j = 0;
    for (; j <= n - 8; j += 8) {
        _mm256_storeu_pd(y+j,   _mm256_fnmadd_pd(vf, _mm256_loadu_pd(x+j),   _mm256_loadu_pd(y+j)));
        _mm256_storeu_pd(y+j+4, _mm256_fnmadd_pd(vf, _mm256_loadu_pd(x+j+4), _mm256_loadu_pd(y+j+4)));
    }
    for (; j < n; j++) y[j] -= f * x[j];
}
/* trailing update: rows [s, e) below the panel, 4 panel rows at a time, in column strips that fit L1 */
static void vpo_lu_s(const float *u, float *v, ptrdiff_t s, ptrdiff_t e) {
    double *A = vpo_lu_a; Py_ssize_t n = vpo_lu_n, k = vpo_lu_k, kb = vpo_lu_kb, c0 = k + kb, i, j, p, jc; (void)u; (void)v;
    for (jc = c0; jc < n; jc += 256) {
        Py_ssize_t je = jc + 256 < n ? jc + 256 : n;
        for (i = c0 + s; i < c0 + e; i++) {
            double *r = A + i * n;
            for (p = 0; p + 4 <= kb; p += 4) {
                const double *l = r + k + p, *u0 = A + (k+p)*n, *u1 = u0 + n, *u2 = u1 + n, *u3 = u2 + n;
                __m256d l0 = _mm256_set1_pd(l[0]), l1 = _mm256_set1_pd(l[1]), l2 = _mm256_set1_pd(l[2]), l3 = _mm256_set1_pd(l[3]);
                for (j = jc; j <= je - 4; j += 4) {
                    __m256d t = _mm256_loadu_pd(r + j);
                    t = _mm256_fnmadd_pd(l0, _mm256_loadu_pd(u0+j), t); t = _mm256_fnmadd_pd(l1, _mm256_loadu_pd(u1+j), t);
                    t = _mm256_fnmadd_pd(l2, _mm256_loadu_pd(u2+j), t); t = _mm256_fnmadd_pd(l3, _mm256_loadu_pd(u3+j), t);
                    _mm256_storeu_pd(r + j, t);
                }
                for (; j < je; j++) r[j] -= l[0]*u0[j] + l[1]*u1[j] + l[2]*u2[j] + l[3]*u3[j];
            }
            for (; p < kb; p++) vpo_axpy(r + jc, A + (k+p)*n + jc, r[k+p], je - jc);
        }
    }
}
/* returns the permutation sign, or 0 if a pivot is exactly zero. L's unit diagonal is implied. */
static int vpo_lu(double *A, Py_ssize_t *piv, Py_ssize_t n) {
    Py_ssize_t k, i, j, c; int sign = 1, singular = 0;
    for (k = 0; k < n; k += 48) {
        Py_ssize_t kb = n - k < 48 ? n - k : 48;
        for (c = k; c < k + kb; c++) {
            Py_ssize_t m = c; double best = fabs(A[c*n+c]), d;
            for (i = c + 1; i < n; i++) if (fabs(A[i*n+c]) > best) { best = fabs(A[i*n+c]); m = i; }
            piv[c] = m;
            if (m != c) { sign = -sign; for (j = 0; j < n; j++) { double t = A[c*n+j]; A[c*n+j] = A[m*n+j]; A[m*n+j] = t; } }
            d = A[c*n+c]; if (d == 0.0) { singular = 1; continue; }
            for (i = c + 1; i < n; i++) {
                double f = A[i*n+c] / d; A[i*n+c] = f;
                if (f != 0.0) vpo_axpy(A + i*n + c + 1, A + c*n + c + 1, f, k + kb - c - 1);
            }
        }
        for (c = k; c < k + kb; c++)                                   /* U12 = L11^-1 A12 */
            for (i = c + 1; i < k + kb; i++) vpo_axpy(A + i*n + k + kb, A + c*n + k + kb, A[i*n+c], n - k - kb);
        if (k + kb < n) {
            vpo_lu_a = A; vpo_lu_n = n; vpo_lu_k = k; vpo_lu_kb = kb;
            vpo_par(vpo_lu_s, NULL, NULL, n - k - kb, n >= 128 ? 32 : n + 1);
        }
    }
    return singular ? 0 : sign;
}
static void vpo_lu_solve(const double *A, const Py_ssize_t *piv, Py_ssize_t n, double *B, Py_ssize_t m) {
    Py_ssize_t i, j, c;
    for (i = 0; i < n; i++) if (piv[i] != i) for (c = 0; c < m; c++) { double t = B[i*m+c]; B[i*m+c] = B[piv[i]*m+c]; B[piv[i]*m+c] = t; }
    for (i = 1; i < n; i++) for (j = 0; j < i; j++) if (m == 1) B[i] -= A[i*n+j] * B[j]; else vpo_axpy(B + i*m, B + j*m, A[i*n+j], m);
    for (i = n - 1; i >= 0; i--) {
        for (j = i + 1; j < n; j++) if (m == 1) B[i] -= A[i*n+j] * B[j]; else vpo_axpy(B + i*m, B + j*m, A[i*n+j], m);
        for (c = 0; c < m; c++) B[i*m+c] /= A[i*n+i];
    }
}

/* ── Python entry points ────────────────────────────────────────────────────────────────── */
static PyObject* py_op_id(PyObject *self, PyObject *arg) {
    int i; const char *s = PyUnicode_AsUTF8(arg); (void)self; if (!s) return NULL;
    for (i = 0; i < VPO_NOPS; i++) if (!strcmp(s, vpo_table[i].name)) return PyLong_FromLong(i);
    PyErr_Format(PyExc_KeyError, "no element-wise operation named '%s'", s); return NULL;
}
/* unary_f32(op, src, dst, p0=0, p1=0) */
static PyObject* py_unary_f32(PyObject *self, PyObject *args) {
    int op, i; PyObject *o[2]; Py_buffer v[2]; Py_ssize_t n; float p0 = 0, p1 = 0; (void)self;
    if (!PyArg_ParseTuple(args, "iOO|ff", &op, &o[0], &o[1], &p0, &p1)) return NULL;
    if (op < 0 || op >= VPO_NOPS) { PyErr_SetString(PyExc_ValueError, "bad op id"); return NULL; }
    if (!vpo_views(o, v, 2, &n)) return NULL;
    vpo_p0 = p0; vpo_p1 = p1;
    vpo_par(vpo_table[op].fwd, (const float*)v[0].buf, (float*)v[1].buf, n, op < VPO_NLIGHT ? VPO_LIGHT : VPO_HEAVY);
    for (i = 0; i < 2; i++) PyBuffer_Release(&v[i]);
    Py_RETURN_NONE;
}
/* unary_grad_f32(op, x, g, dst, p0=0, p1=0): dst = g * f'(x) */
static PyObject* py_unary_grad_f32(PyObject *self, PyObject *args) {
    int op, i; PyObject *o[3]; Py_buffer v[3]; Py_ssize_t n; float p0 = 0, p1 = 0; (void)self;
    if (!PyArg_ParseTuple(args, "iOOO|ff", &op, &o[0], &o[1], &o[2], &p0, &p1)) return NULL;
    if (op < 0 || op >= VPO_NOPS) { PyErr_SetString(PyExc_ValueError, "bad op id"); return NULL; }
    if (!vpo_views(o, v, 3, &n)) return NULL;
    vpo_p0 = p0; vpo_p1 = p1; vpo_y = (const float*)v[1].buf;
    vpo_par(vpo_table[op].grad, (const float*)v[0].buf, (float*)v[2].buf, n, op < VPO_NLIGHT ? VPO_LIGHT : VPO_HEAVY);
    for (i = 0; i < 3; i++) PyBuffer_Release(&v[i]);
    Py_RETURN_NONE;
}
/* ── strided_copy(src, dst, itemsize, shape, src_strides, src_offset, dst_strides, dst_offset)
 *    Copies between any two strided layouts (strides and offsets in elements; a source stride of 0
 *    broadcasts). Both ranges are checked against their buffers before anything is written. ── */
#define VPO_MAXD 32
typedef struct { Py_ssize_t n, s, d; } vpo_dim;
#define VPO_CP(T) { const T *p = (const T*)s; T *q = (T*)d; for (i = 0; i < n; i++) q[i*dt] = p[i*st]; }
static void vpo_cp1(const char *s, char *d, Py_ssize_t n, Py_ssize_t st, Py_ssize_t dt, int sz) {
    Py_ssize_t i;
    if (st == 1 && dt == 1) { memcpy(d, s, (size_t)n * sz); return; }
    switch (sz) {
        case 1: VPO_CP(uint8_t) break;  case 2: VPO_CP(uint16_t) break;
        case 4: VPO_CP(uint32_t) break; default: VPO_CP(uint64_t)
    }
}
static void vpo_tr8(const float *s, Py_ssize_t ss, float *d, Py_ssize_t ds) {    /* d[j*ds+i] = s[i*ss+j] */
    __m256 r[8], t[8], u[8]; int i;
    for (i = 0; i < 8; i++) r[i] = _mm256_loadu_ps(s + i*ss);
    for (i = 0; i < 8; i += 2) { t[i] = _mm256_unpacklo_ps(r[i], r[i+1]); t[i+1] = _mm256_unpackhi_ps(r[i], r[i+1]); }
    for (i = 0; i < 8; i += 4) {
        u[i]   = _mm256_shuffle_ps(t[i], t[i+2], 0x44);   u[i+1] = _mm256_shuffle_ps(t[i], t[i+2], 0xEE);
        u[i+2] = _mm256_shuffle_ps(t[i+1], t[i+3], 0x44); u[i+3] = _mm256_shuffle_ps(t[i+1], t[i+3], 0xEE);
    }
    for (i = 0; i < 4; i++) {
        _mm256_storeu_ps(d + i*ds,     _mm256_permute2f128_ps(u[i], u[i+4], 0x20));
        _mm256_storeu_ps(d + (i+4)*ds, _mm256_permute2f128_ps(u[i], u[i+4], 0x31));
    }
}
/* rows a (source stride a.s, destination 1) by columns b (source stride 1, destination b.d), 4-byte items */
static void vpo_tr(const float *s, float *d, vpo_dim a, vpo_dim b) {
    Py_ssize_t i, j, I, J; const Py_ssize_t B = 64;
    for (J = 0; J < b.n; J += B) for (I = 0; I < a.n; I += B) {
        Py_ssize_t ie = I + B < a.n ? I + B : a.n, je = J + B < b.n ? J + B : b.n;
        for (i = I; i <= ie - 8; i += 8) {
            for (j = J; j <= je - 8; j += 8) vpo_tr8(s + i*a.s + j, a.s, d + j*b.d + i, b.d);
            for (; j < je; j++) { Py_ssize_t k; for (k = i; k < i + 8; k++) d[j*b.d + k] = s[k*a.s + j]; }
        }
        for (; i < ie; i++) for (j = J; j < je; j++) d[j*b.d + i] = s[i*a.s + j];
    }
}
static void vpo_cpn(const char *s, char *d, const vpo_dim *v, int nd, int sz) {
    Py_ssize_t i;
    if (nd == 0) { memcpy(d, s, sz); return; }
    if (nd == 1) { vpo_cp1(s, d, v[0].n, v[0].s, v[0].d, sz); return; }
    if (nd == 2 && sz == 4) {
        if (v[0].s == 1 && v[1].d == 1) { vpo_tr((const float*)s, (float*)d, v[1], v[0]); return; }
        if (v[1].s == 1 && v[0].d == 1) { vpo_tr((const float*)s, (float*)d, v[0], v[1]); return; }
    }
    if (nd == 2 && v[1].s != 1 && v[0].n > 16 && v[1].n > 16) {          /* across the rows of the source: in blocks, so that lines are used while cached */
        Py_ssize_t I, J, ie, k;
#define VPO_BLOCK(T) for (J = 0; J < v[1].n; J += 16) for (I = 0; I < v[0].n; I += 16) { k = J + 16 < v[1].n ? 16 : v[1].n - J; ie = I + 16 < v[0].n ? I + 16 : v[0].n; \
        for (i = I; i < ie; i++) { const T *p = (const T*)s + i*v[0].s + J*v[1].s; T *q = (T*)d + i*v[0].d + J*v[1].d; Py_ssize_t j; for (j = 0; j < k; j++) q[j*v[1].d] = p[j*v[1].s]; } } return;
        switch (sz) { case 1: VPO_BLOCK(uint8_t) case 2: VPO_BLOCK(uint16_t) case 4: VPO_BLOCK(uint32_t) default: VPO_BLOCK(uint64_t) }
#undef VPO_BLOCK
    }
    for (i = 0; i < v[0].n; i++) vpo_cpn(s + i*v[0].s*sz, d + i*v[0].d*sz, v + 1, nd - 1, sz);
}
static struct { const char *s; char *d; const vpo_dim *v; int nd, sz; Py_ssize_t part; } vpo_cj;
static void vpo_copy_task(Py_ssize_t t) {
    vpo_dim v[VPO_MAXD]; Py_ssize_t i = t * vpo_cj.part; memcpy(v, vpo_cj.v, vpo_cj.nd * sizeof(vpo_dim));
    v[0].n = v[0].n - i < vpo_cj.part ? v[0].n - i : vpo_cj.part;
    vpo_cpn(vpo_cj.s + i*v[0].s*vpo_cj.sz, vpo_cj.d + i*v[0].d*vpo_cj.sz, v, vpo_cj.nd, vpo_cj.sz);
}
/* d[i . ds] = s[i . ss] for every index i of the shape n; strides in elements of sz bytes, a source stride of 0 repeats */
static void vpo_copy(const char *s, const Py_ssize_t *ss, char *d, const Py_ssize_t *ds, int nd, const Py_ssize_t *n, int sz) {
    vpo_dim v[VPO_MAXD]; int i, m = 0; Py_ssize_t total = 1;
    for (i = 0; i < nd; i++) {
        vpo_dim q; q.n = n[i]; q.s = ss[i]; q.d = ds[i]; total *= q.n;
        if (q.n == 1) continue;
        if (m && v[m-1].s == q.n * q.s && v[m-1].d == q.n * q.d) { v[m-1].n *= q.n; v[m-1].s = q.s; v[m-1].d = q.d; }
        else v[m++] = q;
    }
    if (total <= 0) return;
    if (total * sz < 262144) { vpo_cpn(s, d, v, m, sz); return; }
    vpo_cj.s = s; vpo_cj.d = d; vpo_cj.v = v; vpo_cj.nd = m; vpo_cj.sz = sz;
    vpo_cj.part = (v[0].n / 32 + 64) & ~(Py_ssize_t)63; if (m > 2 || v[0].n < 256) vpo_cj.part = v[0].n / 32 + 1;
    vp_run_work(vpo_copy_task, (v[0].n + vpo_cj.part - 1) / vpo_cj.part, (double)total * (m > 1 ? 1 : 0.25));
}
static PyObject* py_strided_copy(PyObject *self, PyObject *args) {
    PyObject *so, *dobj, *t[3]; Py_buffer a, b; Py_ssize_t soff, doff, x[3][VPO_MAXD], lo[2], hi[2], e; int sz, i, j, nd, ok = 1; (void)self;
    if (!PyArg_ParseTuple(args, "OOiO!O!nO!n", &so, &dobj, &sz, &PyTuple_Type, &t[0], &PyTuple_Type, &t[1], &soff, &PyTuple_Type, &t[2], &doff)) return NULL;
    nd = (int)PyTuple_GET_SIZE(t[0]);
    if (nd > VPO_MAXD || PyTuple_GET_SIZE(t[1]) != nd || PyTuple_GET_SIZE(t[2]) != nd || (sz != 1 && sz != 2 && sz != 4 && sz != 8)) {
        PyErr_SetString(PyExc_ValueError, "strided_copy: bad shape, strides or item size"); return NULL; }
    lo[0] = hi[0] = soff; lo[1] = hi[1] = doff;
    for (i = 0; i < nd; i++) {
        for (j = 0; j < 3; j++) x[j][i] = PyLong_AsSsize_t(PyTuple_GET_ITEM(t[j], i));
        if (PyErr_Occurred()) return NULL;
        if (x[0][i] <= 0) Py_RETURN_NONE;                                 /* nothing to copy */
        for (j = 0; j < 2; j++) { e = (x[0][i] - 1) * x[j+1][i]; if (e < 0) lo[j] += e; else hi[j] += e; }
    }
    if (PyObject_GetBuffer(so, &a, PyBUF_SIMPLE) < 0) return NULL;
    if (PyObject_GetBuffer(dobj, &b, PyBUF_WRITABLE) < 0) { PyBuffer_Release(&a); return NULL; }
    if (lo[0] < 0 || lo[1] < 0 || hi[0] >= a.len / sz || hi[1] >= b.len / sz) { PyErr_SetString(PyExc_IndexError, "strided_copy: view lies outside its buffer"); ok = 0; }
    else vpo_copy((const char*)a.buf + soff*sz, x[1], (char*)b.buf + doff*sz, x[2], nd, x[0], sz);
    PyBuffer_Release(&a); PyBuffer_Release(&b);
    if (!ok) return NULL;
    Py_RETURN_NONE;
}
/* ── row kernels: each works on `rows` rows of n elements. Types are array.array codes. ───────── */
#define VPR_TYPES(X) X('f', float) X('d', double) X('i', int32_t) X('q', int64_t) X('B', uint8_t) X('b', int8_t) X('h', int16_t) X('H', uint16_t) X('I', uint32_t) X('Q', uint64_t)
static int vpr_code(int c) { return c == 'l' ? (sizeof(long) == 8 ? 'q' : 'i') : c == 'L' ? (sizeof(long) == 8 ? 'Q' : 'I') : c == '?' ? 'B' : c; }
static int vpr_size(int c) {
#define X(K, T) if (c == K) return (int)sizeof(T);
    VPR_TYPES(X)
#undef X
    return 0;
}
static int vpr_get(PyObject *o, Py_buffer *v, int wr, Py_ssize_t bytes) {
    if (PyObject_GetBuffer(o, v, wr ? PyBUF_WRITABLE : PyBUF_SIMPLE) < 0) return 0;
    if (v->len >= bytes) return 1;
    PyBuffer_Release(v); PyErr_SetString(PyExc_ValueError, "buffer size mismatch"); return 0;
}
/* cum_rows(src, dst, type, rows, n, op): op 0 sum, 1 product, 2 maximum, 3 minimum; +4 runs from the end */
static PyObject* py_cum_rows(PyObject *self, PyObject *args) {
    PyObject *so, *dobj; int c, op, sz; Py_ssize_t rows, n, r, i; Py_buffer a, b; (void)self;
    if (!PyArg_ParseTuple(args, "OOCnni", &so, &dobj, &c, &rows, &n, &op)) return NULL;
    c = vpr_code(c); sz = vpr_size(c);
    if (!sz || rows < 0 || n < 0) { PyErr_SetString(PyExc_TypeError, "cum_rows: unsupported type or size"); return NULL; }
    if (!vpr_get(so, &a, 0, rows * n * sz)) return NULL;
    if (!vpr_get(dobj, &b, 1, rows * n * sz)) { PyBuffer_Release(&a); return NULL; }
#define X(K, T) if (c == K) for (r = 0; r < rows && n; r++) { \
        const T *x = (const T*)a.buf + r*n; T *y = (T*)b.buf + r*n; Py_ssize_t st = op & 4 ? -1 : 1, k = op & 4 ? n-1 : 0; \
        if ((op & 3) == 0 && K == 'f') { double t = 0; for (i = 0; i < n; i++, k += st) { t += (double)x[k]; y[k] = (T)t; } } \
        else { T t = x[k]; y[k] = t; k += st; for (i = 1; i < n; i++, k += st) { T v = x[k]; switch (op & 3) { \
            case 0: t = (T)(t + v); break; case 1: t = (T)(t * v); break; \
            case 2: if (v > t || v != v) t = v; break; default: if (v < t || v != v) t = v; } y[k] = t; } } }
    VPR_TYPES(X)
#undef X
    PyBuffer_Release(&a); PyBuffer_Release(&b); Py_RETURN_NONE;
}
/* argsort_rows(src, idx, type, rows, n, descending): stable; NaN counts as the largest value. idx is int32 or int64 */
#define VPR_SORT(NAME, T) \
static void vpr_sort_##NAME(const T *x, int64_t *p, int64_t *q, Py_ssize_t n, int desc) { \
    Py_ssize_t w, i; \
    for (i = 0; i < n; i++) p[i] = i; \
    for (i = 0; i < n; i += 16) { Py_ssize_t e = i + 16 < n ? i + 16 : n, j, k; \
        for (j = i + 1; j < e; j++) { int64_t t = p[j]; for (k = j; k > i && VPR_LT(x[t], x[p[k-1]]); k--) p[k] = p[k-1]; p[k] = t; } } \
    for (w = 16; w < n; w *= 2) { int64_t *s = p; \
        for (i = 0; i < n; i += 2*w) { Py_ssize_t m = i + w < n ? i + w : n, e = i + 2*w < n ? i + 2*w : n, a = i, b = m, k = i; \
            while (a < m && b < e) q[k++] = VPR_LT(x[s[b]], x[s[a]]) ? s[b++] : s[a++]; \
            while (a < m) q[k++] = s[a++]; while (b < e) q[k++] = s[b++]; } \
        memcpy(s, q, (size_t)n * sizeof *s); } }
#define VPR_LT(A, B) (desc ? ((A) > (B) || ((A) != (A) && (B) == (B))) : ((A) < (B) || ((B) != (B) && (A) == (A))))
VPR_SORT(f, float) VPR_SORT(d, double) VPR_SORT(i, int32_t) VPR_SORT(q, int64_t) VPR_SORT(B, uint8_t) VPR_SORT(b, int8_t) VPR_SORT(h, int16_t) VPR_SORT(H, uint16_t) VPR_SORT(I, uint32_t) VPR_SORT(Q, uint64_t)
/* Rows of 64+ values: a stable LSD radix sort on unsigned keys that keep the order (11-bit digits, passes where every key
 * has the same digit skipped). Floats: -0.0 is keyed as 0.0 and every NaN as the largest key, so NaN goes last (first when
 * descending, where the keys are complemented) and the order of equal values is kept, as in the merge sort above. */
static inline uint64_t vpr_key_d(double v) { uint64_t u; if (v != v) return ~0ULL; if (v == 0) v = 0.0; memcpy(&u, &v, 8);
    return (u >> 63) ? ~u : (u | 0x8000000000000000ULL); }
static inline uint64_t vpr_key_f(float v) { uint32_t u; if (v != v) return 0xFFFFFFFFu; if (v == 0) v = 0.0f; memcpy(&u, &v, 4);
    return (u >> 31) ? (uint32_t)~u : (u | 0x80000000u); }
static int64_t* vpr_radix(uint64_t *k, uint64_t *k2, int64_t *p, int64_t *p2, Py_ssize_t n, int bits) {
    enum { D = 11, B = 1 << D };
    int passes = (bits + D - 1) / D, ps; Py_ssize_t i;
    Py_ssize_t *hist = (Py_ssize_t*)calloc((size_t)passes * B, sizeof *hist);
    if (!hist) return NULL;
    for (i = 0; i < n; i++) { uint64_t v = k[i]; for (ps = 0; ps < passes; ps++) hist[ps * B + ((v >> (ps * D)) & (B - 1))]++; }
    for (ps = 0; ps < passes; ps++) {
        Py_ssize_t *h = hist + (size_t)ps * B, sum = 0, t; int sh = ps * D; uint64_t *kt; int64_t *pt;
        if (h[(k[0] >> sh) & (B - 1)] == n) continue;
        for (t = 0; t < B; t++) { Py_ssize_t c = h[t]; h[t] = sum; sum += c; }
        for (i = 0; i < n; i++) { uint64_t v = k[i]; Py_ssize_t o = h[(v >> sh) & (B - 1)]++; k2[o] = v; p2[o] = p[i]; }
        kt = k; k = k2; k2 = kt; pt = p; p = p2; p2 = pt;
    }
    free(hist);
    return p;
}
static int vpr_radix_row(const void *x, int c, Py_ssize_t n, int desc, uint64_t *k, int64_t *p, int64_t **out) {
    Py_ssize_t i; int bits = 64; uint64_t flip = desc ? ~0ULL : 0;
    switch (c) {
        case 'd': for (i = 0; i < n; i++) k[i] = vpr_key_d(((const double*)x)[i]) ^ flip; break;
        case 'f': bits = 32; for (i = 0; i < n; i++) k[i] = (vpr_key_f(((const float*)x)[i]) ^ flip) & 0xFFFFFFFFu; break;
        case 'q': for (i = 0; i < n; i++) k[i] = ((uint64_t)((const int64_t*)x)[i] ^ 0x8000000000000000ULL) ^ flip; break;
        case 'Q': for (i = 0; i < n; i++) k[i] = ((const uint64_t*)x)[i] ^ flip; break;
        case 'i': bits = 32; for (i = 0; i < n; i++) k[i] = (((uint32_t)((const int32_t*)x)[i] ^ 0x80000000u) ^ (uint32_t)flip); break;
        case 'I': bits = 32; for (i = 0; i < n; i++) k[i] = (((const uint32_t*)x)[i] ^ (uint32_t)flip); break;
        case 'h': bits = 16; for (i = 0; i < n; i++) k[i] = (((uint16_t)((const int16_t*)x)[i] ^ 0x8000u) ^ (uint16_t)flip); break;
        case 'H': bits = 16; for (i = 0; i < n; i++) k[i] = (((const uint16_t*)x)[i] ^ (uint16_t)flip); break;
        case 'b': bits = 8; for (i = 0; i < n; i++) k[i] = (((uint8_t)((const int8_t*)x)[i] ^ 0x80u) ^ (uint8_t)flip); break;
        default:  bits = 8; for (i = 0; i < n; i++) k[i] = (((const uint8_t*)x)[i] ^ (uint8_t)flip);
    }
    for (i = 0; i < n; i++) p[i] = i;
    *out = vpr_radix(k, k + n, p, p + n, n, bits);
    return *out != NULL;
}
static PyObject* py_argsort_rows(PyObject *self, PyObject *args) {
    PyObject *so, *dobj; int c, desc, sz, isz; Py_ssize_t rows, n, r, i; Py_buffer a, b; int64_t *t, *res; uint64_t *keys = NULL; (void)self;
    if (!PyArg_ParseTuple(args, "OOCnni", &so, &dobj, &c, &rows, &n, &desc)) return NULL;
    c = vpr_code(c); sz = vpr_size(c);
    if (!sz || rows < 0 || n < 0) { PyErr_SetString(PyExc_TypeError, "argsort_rows: unsupported type or size"); return NULL; }
    if (rows == 0 || n == 0) Py_RETURN_NONE;
    if (!vpr_get(so, &a, 0, rows * n * sz)) return NULL;
    if (!vpr_get(dobj, &b, 1, rows * n * 4)) { PyBuffer_Release(&a); return NULL; }
    isz = b.len >= rows * n * 8 ? 8 : 4;
    t = (int64_t*)malloc((size_t)n * 2 * sizeof *t);
    if (n >= 64) keys = (uint64_t*)malloc((size_t)n * 2 * sizeof *keys);
    if (!t || (n >= 64 && !keys)) { free(t); free(keys); PyBuffer_Release(&a); PyBuffer_Release(&b); return PyErr_NoMemory(); }
    for (r = 0; r < rows; r++) {
        res = t;
        if (keys) {
            if (!vpr_radix_row((const char*)a.buf + (size_t)r * n * sz, c, n, desc, keys, t, &res)) {
                free(t); free(keys); PyBuffer_Release(&a); PyBuffer_Release(&b); return PyErr_NoMemory(); }
        } else switch (c) {
            case 'f': vpr_sort_f((const float*)a.buf + r*n, t, t + n, n, desc); break;
            case 'd': vpr_sort_d((const double*)a.buf + r*n, t, t + n, n, desc); break;
            case 'i': vpr_sort_i((const int32_t*)a.buf + r*n, t, t + n, n, desc); break;
            case 'q': vpr_sort_q((const int64_t*)a.buf + r*n, t, t + n, n, desc); break;
            case 'B': vpr_sort_B((const uint8_t*)a.buf + r*n, t, t + n, n, desc); break;
            case 'b': vpr_sort_b((const int8_t*)a.buf + r*n, t, t + n, n, desc); break;
            case 'H': vpr_sort_H((const uint16_t*)a.buf + r*n, t, t + n, n, desc); break;
            case 'I': vpr_sort_I((const uint32_t*)a.buf + r*n, t, t + n, n, desc); break;
            case 'Q': vpr_sort_Q((const uint64_t*)a.buf + r*n, t, t + n, n, desc); break;
            default:  vpr_sort_h((const int16_t*)a.buf + r*n, t, t + n, n, desc);
        }
        if (isz == 8) memcpy((int64_t*)b.buf + r*n, res, (size_t)n * 8);
        else for (i = 0; i < n; i++) ((int32_t*)b.buf)[r*n + i] = (int32_t)res[i];
    }
    free(t); free(keys); PyBuffer_Release(&a); PyBuffer_Release(&b); Py_RETURN_NONE;
}
/* rle_hybrid(buf, pos, end, width, count, out) -> (written, pos): Parquet's RLE / bit-packed hybrid (definition levels,
 * dictionary indices, booleans) into the int32 buffer out, at most count values. Stops at end; a short page writes fewer. */
static PyObject* py_rle_hybrid(PyObject *self, PyObject *args) {
    PyObject *bo, *oo; Py_ssize_t pos, end, count, k = 0, i; int width; Py_buffer b, o; const uint8_t *p; int32_t *out;
    uint32_t mask; int nbytes; (void)self;
    if (!PyArg_ParseTuple(args, "OnninO", &bo, &pos, &end, &width, &count, &oo)) return NULL;
    if (width < 0 || width > 32 || count < 0 || pos < 0) { PyErr_SetString(PyExc_ValueError, "rle_hybrid: bad width or count"); return NULL; }
    if (PyObject_GetBuffer(bo, &b, PyBUF_SIMPLE) < 0) return NULL;
    if (PyObject_GetBuffer(oo, &o, PyBUF_WRITABLE) < 0) { PyBuffer_Release(&b); return NULL; }
    if (o.len < count * 4) { PyErr_SetString(PyExc_ValueError, "rle_hybrid: output buffer too small"); goto fail; }
    p = (const uint8_t*)b.buf; out = (int32_t*)o.buf;
    if (end > b.len) end = b.len;
    mask = width == 32 ? 0xFFFFFFFFu : ((1u << width) - 1);
    nbytes = (width + 7) / 8;
    while (k < count && pos < end) {
        uint64_t h = 0; int s = 0;
        for (;;) { uint8_t c; if (pos >= end) goto done; c = p[pos++]; h |= (uint64_t)(c & 0x7F) << s; if (c < 0x80) break;
            s += 7; if (s > 56) { PyErr_SetString(PyExc_ValueError, "rle_hybrid: bad run header"); goto fail; } }
        if (h & 1) {                                                         /* bit-packed: groups of 8 values, LSB first */
            Py_ssize_t nvals = (Py_ssize_t)(h >> 1) * 8, q = pos; uint64_t acc = 0; int bits = 0;
            for (i = 0; i < nvals && k < count; i++) {
                while (bits < width) { acc |= (uint64_t)(q < end ? p[q] : 0) << bits; q++; bits += 8; }
                out[k++] = (int32_t)(acc & mask); acc >>= width; bits -= width;
            }
            pos += (Py_ssize_t)(h >> 1) * width;
        } else {                                                             /* run of one value */
            Py_ssize_t run = (Py_ssize_t)(h >> 1); uint32_t v = 0;
            for (i = 0; i < nbytes; i++) v |= (uint32_t)(pos + i < end ? p[pos + i] : 0) << (8 * i);
            pos += nbytes;
            for (i = 0; i < run && k < count; i++) out[k++] = (int32_t)v;
        }
    }
done:
    PyBuffer_Release(&b); PyBuffer_Release(&o);
    return Py_BuildValue("nn", k, pos);
fail:
    PyBuffer_Release(&b); PyBuffer_Release(&o); return NULL;
}
/* snappy_decompress(src) -> bytes: the raw Snappy block format (Parquet's SNAPPY codec). */
static PyObject* py_snappy_decompress(PyObject *self, PyObject *arg) {
    Py_buffer b; const uint8_t *src; Py_ssize_t p = 0, end, o = 0; uint64_t n = 0; int s = 0; PyObject *res; uint8_t *out; (void)self;
    if (PyObject_GetBuffer(arg, &b, PyBUF_SIMPLE) < 0) return NULL;
    src = (const uint8_t*)b.buf; end = b.len;
    for (;;) { uint8_t c; if (p >= end || s > 35) goto bad; c = src[p++]; n |= (uint64_t)(c & 0x7F) << s; if (c < 0x80) break; s += 7; }
    if (n > (uint64_t)end * 32 + 64) goto bad;                     /* more than Snappy can expand to: a corrupt header */
    res = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)n);
    if (!res) { PyBuffer_Release(&b); return NULL; }
    out = (uint8_t*)PyBytes_AS_STRING(res);
    while (p < end) {
        uint8_t tag = src[p++]; Py_ssize_t ln, off;
        if ((tag & 3) == 0) {                                                /* literal */
            ln = tag >> 2;
            if (ln >= 60) { int nb = (int)ln - 59, i; if (p + nb > end) goto bad_res; ln = 0;
                for (i = 0; i < nb; i++) ln |= (Py_ssize_t)src[p + i] << (8 * i); p += nb; }
            ln += 1;
            if (p + ln > end || o + ln > (Py_ssize_t)n) goto bad_res;
            memcpy(out + o, src + p, (size_t)ln); o += ln; p += ln;
            continue;
        }
        if ((tag & 3) == 1) { if (p >= end) goto bad_res; ln = ((tag >> 2) & 7) + 4; off = ((Py_ssize_t)(tag >> 5) << 8) | src[p]; p += 1; }
        else if ((tag & 3) == 2) { if (p + 2 > end) goto bad_res; ln = (tag >> 2) + 1; off = src[p] | ((Py_ssize_t)src[p + 1] << 8); p += 2; }
        else { if (p + 4 > end) goto bad_res; ln = (tag >> 2) + 1;
            off = (Py_ssize_t)((uint32_t)src[p] | ((uint32_t)src[p+1] << 8) | ((uint32_t)src[p+2] << 16) | ((uint32_t)src[p+3] << 24)); p += 4; }
        if (off == 0 || off > o || o + ln > (Py_ssize_t)n) goto bad_res;
        if (off >= ln) memcpy(out + o, out + o - off, (size_t)ln);
        else { Py_ssize_t i; for (i = 0; i < ln; i++) out[o + i] = out[o - off + i]; }   /* overlapping: repeats the pattern */
        o += ln;
    }
    if (o != (Py_ssize_t)n) goto bad_res;
    PyBuffer_Release(&b);
    return res;
bad_res:
    Py_DECREF(res);
bad:
    PyBuffer_Release(&b);
    PyErr_SetString(PyExc_ValueError, "corrupt Snappy data");
    return NULL;
}
/* hash_rows(cols, codes, n, mode, out) -> int: rows made of one value from each column buffer (types in codes, array.array
 * codes), hashed. Equal values compare equal across -0.0/0.0, and every NaN matches every NaN, as in pandas.
 * mode 0/1/2: out (bool) marks duplicate rows, keeping the first / the last / none; returns the number of distinct rows.
 * mode 3: out (int64) gets each row's group number, numbered in order of first appearance; returns the number of groups;
 * an optional int64 buffer `first` gets each group's first row. */
static inline uint64_t vph_key(const void *b, int c, Py_ssize_t i) {
    double d; uint64_t u;
    switch (c) {
        case 'd': d = ((const double*)b)[i]; break;
        case 'f': d = (double)((const float*)b)[i]; break;
        case 'q': return (uint64_t)((const int64_t*)b)[i];
        case 'Q': return ((const uint64_t*)b)[i];
        case 'i': return (uint64_t)(int64_t)((const int32_t*)b)[i];
        case 'I': return (uint64_t)((const uint32_t*)b)[i];
        case 'h': return (uint64_t)(int64_t)((const int16_t*)b)[i];
        case 'H': return (uint64_t)((const uint16_t*)b)[i];
        case 'b': return (uint64_t)(int64_t)((const int8_t*)b)[i];
        default:  return (uint64_t)((const uint8_t*)b)[i];
    }
    if (d != d) return 0x7FF8000000000000ULL;
    if (d == 0) d = 0.0;
    memcpy(&u, &d, 8);
    return u;
}
static inline uint64_t vph_mix(uint64_t h, uint64_t k) {
    k *= 0x9E3779B97F4A7C15ULL; k ^= k >> 29; h ^= k; h *= 0xBF58476D1CE4E5B9ULL; return h ^ (h >> 31);
}
static PyObject* py_hash_rows(PyObject *self, PyObject *args) {
    PyObject *cols, *oo, *fo = NULL; Py_buffer fb; int64_t *first = NULL; const char *codes; Py_ssize_t ncodes, n, k, i, j, cap = 16; int mode; (void)self;
    Py_buffer *bufs = NULL, o; int *cs = NULL; int64_t *table = NULL, *gid = NULL; uint64_t *hs = NULL; Py_ssize_t got = 0, groups = 0;
    if (!PyArg_ParseTuple(args, "Os#niO|O", &cols, &codes, &ncodes, &n, &mode, &oo, &fo)) return NULL;
    if (fo == Py_None) fo = NULL;
    if (!PyTuple_Check(cols) || PyTuple_GET_SIZE(cols) != ncodes || n < 0 || mode < 0 || mode > 3) {
        PyErr_SetString(PyExc_ValueError, "hash_rows: bad arguments"); return NULL; }
    k = ncodes;
    if (PyObject_GetBuffer(oo, &o, PyBUF_WRITABLE) < 0) return NULL;
    if (o.len < n * (mode == 3 ? 8 : 1)) { PyErr_SetString(PyExc_ValueError, "hash_rows: output too small"); PyBuffer_Release(&o); return NULL; }
    if (fo) {
        if (mode != 3 || PyObject_GetBuffer(fo, &fb, PyBUF_WRITABLE) < 0) {
            if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "hash_rows: first is for mode 3");
            PyBuffer_Release(&o); return NULL; }
        if (fb.len < n * 8) { PyErr_SetString(PyExc_ValueError, "hash_rows: first too small"); PyBuffer_Release(&fb); PyBuffer_Release(&o); return NULL; }
        first = (int64_t*)fb.buf;
    }
    bufs = (Py_buffer*)calloc((size_t)(k ? k : 1), sizeof *bufs); cs = (int*)calloc((size_t)(k ? k : 1), sizeof *cs);
    if (!bufs || !cs) { PyErr_NoMemory(); goto fail; }
    for (j = 0; j < k; j++) {
        int c = vpr_code(codes[j]), sz = vpr_size(c);
        if (!sz) { PyErr_SetString(PyExc_TypeError, "hash_rows: unsupported column type"); goto fail; }
        if (PyObject_GetBuffer(PyTuple_GET_ITEM(cols, j), &bufs[j], PyBUF_SIMPLE) < 0) goto fail;
        got = j + 1; cs[j] = c;
        if (bufs[j].len < n * sz) { PyErr_SetString(PyExc_ValueError, "hash_rows: column shorter than n"); goto fail; }
    }
    while (cap < 2 * n) cap *= 2;
    table = (int64_t*)malloc((size_t)cap * sizeof *table); hs = (uint64_t*)malloc((size_t)(n ? n : 1) * sizeof *hs);
    if (mode == 3) gid = (int64_t*)o.buf; else gid = (int64_t*)malloc((size_t)(n ? n : 1) * sizeof *gid);
    if (!table || !hs || !gid) { PyErr_NoMemory(); goto fail; }
    memset(table, 0xFF, (size_t)cap * sizeof *table);
    Py_BEGIN_ALLOW_THREADS
    for (i = 0; i < n; i++) { uint64_t h = 0x243F6A8885A308D3ULL; for (j = 0; j < k; j++) h = vph_mix(h, vph_key(bufs[j].buf, cs[j], i)); hs[i] = h; }
    {
        Py_ssize_t step, start = mode == 1 ? n - 1 : 0, stop = mode == 1 ? -1 : n; uint8_t *flag = mode == 3 ? NULL : (uint8_t*)o.buf;
        step = mode == 1 ? -1 : 1;
        if (flag) memset(flag, 0, (size_t)n);
        for (i = start; i != stop; i += step) {
            Py_ssize_t slot = (Py_ssize_t)(hs[i] & (uint64_t)(cap - 1));
            for (;;) {
                int64_t r = table[slot];
                if (r < 0) { table[slot] = i; if (first) first[groups] = i; gid[i] = groups++; break; }
                if (hs[r] == hs[i]) {
                    for (j = 0; j < k; j++) if (vph_key(bufs[j].buf, cs[j], r) != vph_key(bufs[j].buf, cs[j], i)) break;
                    if (j == k) {
                        gid[i] = gid[r];
                        if (flag) { flag[i] = 1; if (mode == 2) flag[r] = 1; }
                        break;
                    }
                }
                slot = (slot + 1) & (cap - 1);
            }
        }
    }
    Py_END_ALLOW_THREADS
    for (j = 0; j < got; j++) PyBuffer_Release(&bufs[j]);
    free(bufs); free(cs); free(table); free(hs); if (mode != 3) free(gid); PyBuffer_Release(&o);
    if (fo) PyBuffer_Release(&fb);
    return PyLong_FromSsize_t(groups);
fail:
    for (j = 0; j < got; j++) PyBuffer_Release(&bufs[j]);
    free(bufs); free(cs); free(table); free(hs); if (mode != 3 && gid) free(gid); PyBuffer_Release(&o);
    if (fo) PyBuffer_Release(&fb);
    return NULL;
}
/* kth_f64(src, n, ks) -> list: the ks-th smallest (0-based, ks ascending) of n float64 values with no NaN; src is not
 * changed. Quickselect on a copy (median of three; a range that stops shrinking is sorted instead), each k searched only
 * right of the one before. */
static int vpk_cmp(const void *a, const void *b) { double x = *(const double*)a, y = *(const double*)b; return (x > y) - (x < y); }
static void vpk_select(double *v, Py_ssize_t lo, Py_ssize_t hi, Py_ssize_t k) {   /* v[lo..hi] inclusive; v[k] ends in place */
    int budget = 64;
    while (hi > lo) {
        Py_ssize_t i, j, mid; double pv, t;
        if (hi - lo < 16 || --budget == 0) { qsort(v + lo, (size_t)(hi - lo + 1), sizeof *v, vpk_cmp); return; }
        mid = lo + (hi - lo) / 2;
        if (v[mid] < v[lo]) { t = v[mid]; v[mid] = v[lo]; v[lo] = t; }
        if (v[hi] < v[lo]) { t = v[hi]; v[hi] = v[lo]; v[lo] = t; }
        if (v[hi] < v[mid]) { t = v[hi]; v[hi] = v[mid]; v[mid] = t; }
        pv = v[mid]; i = lo; j = hi;
        while (i <= j) {
            while (v[i] < pv) i++;
            while (v[j] > pv) j--;
            if (i <= j) { t = v[i]; v[i] = v[j]; v[j] = t; i++; j--; }
        }
        if (k <= j) hi = j; else if (k >= i) lo = i; else return;
    }
}
static PyObject* py_kth_f64(PyObject *self, PyObject *args) {
    PyObject *so, *ks, *res; Py_ssize_t n, m, i, prev = 0; Py_buffer b; double *v; (void)self;
    if (!PyArg_ParseTuple(args, "OnO", &so, &n, &ks)) return NULL;
    if (!PyTuple_Check(ks)) { PyErr_SetString(PyExc_TypeError, "kth_f64: ks must be a tuple"); return NULL; }
    m = PyTuple_GET_SIZE(ks);
    if (PyObject_GetBuffer(so, &b, PyBUF_SIMPLE) < 0) return NULL;
    if (n <= 0 || b.len < n * 8) { PyBuffer_Release(&b); PyErr_SetString(PyExc_ValueError, "kth_f64: bad n"); return NULL; }
    v = (double*)malloc((size_t)n * sizeof *v);
    if (!v) { PyBuffer_Release(&b); return PyErr_NoMemory(); }
    memcpy(v, b.buf, (size_t)n * 8); PyBuffer_Release(&b);
    res = PyList_New(m);
    if (!res) { free(v); return NULL; }
    for (i = 0; i < m; i++) {
        Py_ssize_t k = PyLong_AsSsize_t(PyTuple_GET_ITEM(ks, i)); PyObject *f;
        if ((k == -1 && PyErr_Occurred()) || k < prev || k >= n) {
            if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "kth_f64: ks must ascend within [0, n)");
            Py_DECREF(res); free(v); return NULL; }
        vpk_select(v, prev, n - 1, k);
        f = PyFloat_FromDouble(v[k]);
        if (!f) { Py_DECREF(res); free(v); return NULL; }
        PyList_SET_ITEM(res, i, f);
        prev = k;
    }
    free(v);
    return res;
}
/* index_rows(x, idx, y, type, rows, n, m, mode): mode 0: y[r,j] = x[r,idx[r,j]]; 1: x[r,idx[r,j]] = y[r,j]; 2: +=
 * x has n columns, idx and y have m. Negative indices count from the end; any other index is an error. */
static PyObject* py_index_rows(PyObject *self, PyObject *args) {
    PyObject *xo, *io, *yo; int c, mode, sz, isz; Py_ssize_t rows, n, m, r, j; Py_buffer x, ix, y; (void)self;
    if (!PyArg_ParseTuple(args, "OOOCnnni", &xo, &io, &yo, &c, &rows, &n, &m, &mode)) return NULL;
    c = vpr_code(c); sz = vpr_size(c);
    if (!sz || rows < 0 || n < 0 || m < 0) { PyErr_SetString(PyExc_TypeError, "index_rows: unsupported type or size"); return NULL; }
    if (rows * m == 0) Py_RETURN_NONE;
    if (!vpr_get(xo, &x, mode != 0, rows * n * sz)) return NULL;
    if (!vpr_get(io, &ix, 0, rows * m * 4)) { PyBuffer_Release(&x); return NULL; }
    if (!vpr_get(yo, &y, mode == 0, rows * m * sz)) { PyBuffer_Release(&x); PyBuffer_Release(&ix); return NULL; }
    isz = (int)(ix.len / (rows * m));
    if (ix.len != rows * m * isz || (isz != 4 && isz != 8)) { PyErr_SetString(PyExc_TypeError, "index_rows: indices must be int32 or int64"); goto fail; }
#define VPR_AT(k) (isz == 8 ? (Py_ssize_t)((const int64_t*)ix.buf)[k] : (Py_ssize_t)((const int32_t*)ix.buf)[k])
    for (j = 0; j < rows * m; j++) { Py_ssize_t k = VPR_AT(j); if (k < -n || k >= n) {
        PyErr_Format(PyExc_IndexError, "index %zd is out of bounds for size %zd", k, n); goto fail; } }
#define X(K, T) if (c == K) for (r = 0; r < rows; r++) { T *p = (T*)x.buf + r*n, *q = (T*)y.buf + r*m; \
        for (j = 0; j < m; j++) { Py_ssize_t k = VPR_AT(r*m + j); if (k < 0) k += n; \
            if (mode == 0) q[j] = p[k]; else if (mode == 1) p[k] = q[j]; else p[k] = (T)(p[k] + q[j]); } }
    VPR_TYPES(X)
#undef X
    PyBuffer_Release(&x); PyBuffer_Release(&ix); PyBuffer_Release(&y); Py_RETURN_NONE;
fail:
    PyBuffer_Release(&x); PyBuffer_Release(&ix); PyBuffer_Release(&y); return NULL;
}
static PyObject* py_rng_seed(PyObject *self, PyObject *arg) {
    unsigned long long s = PyLong_AsUnsignedLongLongMask(arg); (void)self; if (PyErr_Occurred()) return NULL;
    vpo_rng.key[0] = (uint32_t)s; vpo_rng.key[1] = (uint32_t)(s >> 32); vpo_rng.ctr = 0; Py_RETURN_NONE;
}
static PyObject* py_rng_get_state(PyObject *self, PyObject *a) {
    (void)self; (void)a; return Py_BuildValue("(IIK)", vpo_rng.key[0], vpo_rng.key[1], (unsigned long long)vpo_rng.ctr);
}
static PyObject* py_rng_set_state(PyObject *self, PyObject *arg) {
    unsigned int a, b; unsigned long long c; (void)self;
    if (!PyArg_ParseTuple(arg, "IIK", &a, &b, &c)) return NULL;
    vpo_rng.key[0] = a; vpo_rng.key[1] = b; vpo_rng.ctr = c; Py_RETURN_NONE;
}
/* rng_fill_f32(dst, mode, p0, p1), modes as vpo_rand_fill */
static PyObject* py_rng_fill_f32(PyObject *self, PyObject *args) {
    PyObject *o; int mode; float p0, p1; Py_buffer v; (void)self;
    if (!PyArg_ParseTuple(args, "Oiff", &o, &mode, &p0, &p1)) return NULL;
    if (PyObject_GetBuffer(o, &v, PyBUF_WRITABLE) < 0) return NULL;
    vpo_rand_fill((float*)v.buf, v.len / 4, mode, p0, p1);
    PyBuffer_Release(&v); Py_RETURN_NONE;
}
/* rng_fill_i64(dst, lo, hi): integers in [lo, hi) */
static PyObject* py_rng_fill_i64(PyObject *self, PyObject *args) {
    PyObject *o; long long lo, hi; Py_buffer v; Py_ssize_t i, n; vpr_stream s; (void)self;
    if (!PyArg_ParseTuple(args, "OLL", &o, &lo, &hi)) return NULL;
    if (hi <= lo) { PyErr_SetString(PyExc_ValueError, "randint: high must be greater than low"); return NULL; }
    if (PyObject_GetBuffer(o, &v, PyBUF_WRITABLE) < 0) return NULL;
    n = v.len / 8; vpr_stream_open(&s, &vpo_rng);
    for (i = 0; i < n; i++) ((int64_t*)v.buf)[i] = (int64_t)((uint64_t)lo + vpr_below(&s, (uint64_t)hi - (uint64_t)lo));
    PyBuffer_Release(&v); Py_RETURN_NONE;
}
/* rng_permute_i64(dst): shuffle in place */
static PyObject* py_rng_permute_i64(PyObject *self, PyObject *o) {
    Py_buffer v; Py_ssize_t i; int64_t *p; vpr_stream s; (void)self;
    if (PyObject_GetBuffer(o, &v, PyBUF_WRITABLE) < 0) return NULL;
    p = (int64_t*)v.buf; vpr_stream_open(&s, &vpo_rng);
    for (i = v.len / 8 - 1; i > 0; i--) { Py_ssize_t j = (Py_ssize_t)vpr_below(&s, (uint64_t)i + 1); int64_t t = p[i]; p[i] = p[j]; p[j] = t; }
    PyBuffer_Release(&v); Py_RETURN_NONE;
}
static PyObject* py_rng_selftest(PyObject *self, PyObject *a) { (void)self; (void)a; return PyLong_FromLong(vpr_selftest()); }
/* lu_f64(A, n, B or None, m) -> (sign, log|det|). A and B are double buffers; A is overwritten with LU,
 * B (n x m) with the solution. sign is 0 for a singular matrix, and then B is left alone. */
static PyObject* py_lu_f64(PyObject *self, PyObject *args) {
    PyObject *ao, *bo; Py_ssize_t n, m, i, *piv; Py_buffer a, b; int sign; double ld = 0.0, *A; (void)self;
    if (!PyArg_ParseTuple(args, "OnOn", &ao, &n, &bo, &m)) return NULL;
    if (PyObject_GetBuffer(ao, &a, PyBUF_WRITABLE) < 0) return NULL;
    if (bo != Py_None && PyObject_GetBuffer(bo, &b, PyBUF_WRITABLE) < 0) { PyBuffer_Release(&a); return NULL; }
    if (n < 1 || a.len != n * n * 8 || (bo != Py_None && b.len != n * m * 8)) {
        PyBuffer_Release(&a); if (bo != Py_None) PyBuffer_Release(&b);
        PyErr_SetString(PyExc_ValueError, "lu_f64: buffer sizes do not match n and m"); return NULL;
    }
    piv = (Py_ssize_t*)malloc((size_t)n * sizeof *piv);
    if (!piv) { PyBuffer_Release(&a); if (bo != Py_None) PyBuffer_Release(&b); return PyErr_NoMemory(); }
    A = (double*)a.buf; sign = vpo_lu(A, piv, n);
    if (sign) for (i = 0; i < n; i++) { double d = A[i*n+i]; if (d < 0) sign = -sign; ld += log(fabs(d)); }
    if (sign && bo != Py_None) vpo_lu_solve(A, piv, n, (double*)b.buf, m);
    free(piv); PyBuffer_Release(&a); if (bo != Py_None) PyBuffer_Release(&b);
    return Py_BuildValue("(id)", sign, sign ? ld : -INFINITY);
}
/* names the Python layers use for these kernels */
#define VPO_ALIASES \
    {"ispc_relu_f32",             py_relu,             METH_VARARGS, "relu_f32"}, \
    {"ispc_sigmoid_f32",          py_sigmoid,          METH_VARARGS, "sigmoid_f32"}, \
    {"ispc_tanh_f32",             py_tanh_f,           METH_VARARGS, "tanh_f32"}, \
    {"ispc_gelu_f32",             py_gelu,             METH_VARARGS, "gelu_f32"}, \
    {"ispc_silu_f32",             py_silu,             METH_VARARGS, "silu_f32"}, \
    {"ispc_softmax_rows_f32",     py_softmax_rows,     METH_VARARGS, "softmax_rows_f32"}, \
    {"ispc_log_softmax_rows_f32", py_log_softmax_rows, METH_VARARGS, "log_softmax_rows_f32"},
#define VPO_METHODS \
    {"cum_rows",        py_cum_rows,         METH_VARARGS, "cum_rows(src, dst, type, rows, n, op)"}, \
    {"argsort_rows",    py_argsort_rows,     METH_VARARGS, "argsort_rows(src, idx, type, rows, n, descending)"}, \
    {"index_rows",      py_index_rows,       METH_VARARGS, "index_rows(x, idx, y, type, rows, n, m, mode)"}, \
    {"rle_hybrid",      py_rle_hybrid,       METH_VARARGS, "rle_hybrid(buf, pos, end, width, count, out) -> (written, pos)"}, \
    {"snappy_decompress", py_snappy_decompress, METH_O,    "snappy_decompress(src) -> bytes"}, \
    {"hash_rows",       py_hash_rows,        METH_VARARGS, "hash_rows(cols, codes, n, mode, out) -> distinct rows / groups"}, \
    {"kth_f64",         py_kth_f64,          METH_VARARGS, "kth_f64(src, n, ks) -> k-th smallest values"}, \
    {"strided_copy",    py_strided_copy,     METH_VARARGS, "strided_copy(src, dst, itemsize, shape, sstrides, soffset, dstrides, doffset)"}, \
    {"op_id",           py_op_id,            METH_O,       "op_id(name) -> index for unary_f32 / unary_grad_f32"}, \
    {"unary_f32",       py_unary_f32,        METH_VARARGS, "unary_f32(op, src, dst, p0=0, p1=0)"}, \
    {"unary_grad_f32",  py_unary_grad_f32,   METH_VARARGS, "unary_grad_f32(op, x, g, dst, p0=0, p1=0)"}, \
    {"atan2_f32",       py_atan2_f32,        METH_VARARGS, "atan2_f32(y, x, dst)"}, \
    {"hypot_f32",       py_hypot_f32,        METH_VARARGS, "hypot_f32(a, b, dst)"}, \
    {"rng_seed",        py_rng_seed,         METH_O,       "rng_seed(int)"}, \
    {"rng_get_state",   py_rng_get_state,    METH_NOARGS,  "state of the generator"}, \
    {"rng_set_state",   py_rng_set_state,    METH_O,       "restore a state from rng_get_state"}, \
    {"rng_fill_f32",    py_rng_fill_f32,     METH_VARARGS, "rng_fill_f32(dst, mode, p0, p1)"}, \
    {"rng_fill_i64",    py_rng_fill_i64,     METH_VARARGS, "rng_fill_i64(dst, lo, hi)"}, \
    {"rng_permute_i64", py_rng_permute_i64,  METH_O,       "shuffle an int64 buffer"}, \
    {"rng_selftest",    py_rng_selftest,     METH_NOARGS,  "0 if Philox matches its published test vectors"}, \
    {"lu_f64",          py_lu_f64,           METH_VARARGS, "lu_f64(A, n, B|None, m) -> (sign, logabsdet)"},

#if defined(_MSC_VER) && !defined(__clang__)
#pragma float_control(pop)
#endif
#endif /* VP_OPS_H */
