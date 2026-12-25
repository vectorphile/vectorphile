/*
 * vp_math.h - VectorPhile float32 math kernels (AVX2 + FMA), written from scratch.
 *
 * Polynomials: fitted for this library with a Remez exchange, then rounded to float32
 * one coefficient at a time. Nothing here is copied from another math library.
 *
 * Accuracy: tests/native/vp_math_exhaustive.c compares every function with a double
 * precision reference over ALL 2^32 float32 inputs. Run it after changing anything here.
 *
 * Special values follow IEEE-754 / C99: NaN in gives NaN out, log(0) = -inf, exp(-inf) = 0,
 * overflow gives inf, and subnormal inputs and results are handled.
 *
 * x86 detail relied on throughout: MINPS/MAXPS return the SECOND operand when either operand
 * is NaN, so `min(CONSTANT, x)` keeps a NaN in x while `min(x, CONSTANT)` silently drops it.
 *
 * The build uses /fp:fast (-ffast-math), which lets the compiler ignore NaN, inf and -0.0.
 * Everything between the pragmas below is compiled with precise semantics instead.
 */
#ifndef VP_MATH_H
#define VP_MATH_H

#include <immintrin.h>
#include <stdint.h>
#include <stddef.h>
#include <math.h>
#include <float.h>

#if defined(_MSC_VER) && !defined(__clang__)
#  pragma float_control(precise, on, push)
#  define VPM_FN static __forceinline
#else
#  define VPM_FN static inline __attribute__((always_inline))
#endif

#define vF(c) _mm256_set1_ps((float)(c))
#define vI(c) _mm256_set1_epi32((int)(c))
#define VPM_SIGNBIT _mm256_castsi256_ps(_mm256_set1_epi32((int)0x80000000u))
#define VPM_INF     _mm256_castsi256_ps(_mm256_set1_epi32(0x7f800000))

VPM_FN __m256 vpm_abs(__m256 x)            { return _mm256_andnot_ps(VPM_SIGNBIT, x); }
VPM_FN __m256 vpm_neg(__m256 x)            { return _mm256_xor_ps(VPM_SIGNBIT, x); }
VPM_FN __m256 vpm_signof(__m256 x)         { return _mm256_and_ps(VPM_SIGNBIT, x); }
VPM_FN __m256 vpm_sel(__m256 m, __m256 a, __m256 b) { return _mm256_blendv_ps(b, a, m); }  /* m ? a : b */

/* ── exp family ─────────────────────────────────────────────────────────────────────────
 * x = n ln2 + r, |r| <= ln2/2; e^x = 2^n (1 + p(r)). With FMA the first subtraction is exact,
 * so a two-part ln2 is enough. t carries n in its low mantissa bits (t = n + 1.5*2^23).    */
VPM_FN __m256 vpm_exp_reduce(__m256 x, __m256 *t_out) {
    const __m256 magic = vF(12582912.0f);
    __m256 t = _mm256_fmadd_ps(x, vF(1.4426950216293335f), magic);
    __m256 n = _mm256_sub_ps(t, magic);
    __m256 r = _mm256_fnmadd_ps(n, vF(0.6931471824645996f), x);
    *t_out = t;
    return _mm256_fnmadd_ps(n, vF(-1.9046542121259336e-09f), r);
}
/* e^r - 1 for |r| <= ln2/2 (fit error 2^-28) */
VPM_FN __m256 vpm_expm1_poly(__m256 r) {
    __m256 r2 = _mm256_mul_ps(r, r);
    __m256 a = _mm256_fmadd_ps(vF(0.1666652262210846f),   r, vF(0.4999999403953552f));
    __m256 b = _mm256_fmadd_ps(vF(0.00836868118494749f),  r, vF(0.04166819155216217f));
    b = _mm256_fmadd_ps(vF(0.0013831746764481068f), r2, b);
    a = _mm256_fmadd_ps(b, r2, a);
    return _mm256_fmadd_ps(a, r2, r);
}
/* 2^n as a float, for n in [-126, 127] held in the low bits of t */
VPM_FN __m256 vpm_pow2_from_t(__m256 t) {
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(_mm256_castps_si256(t), vI(127)), 23));
}
/* p * 2^(n+k) in two steps, so overflow, subnormal rounding and NaN all come out right */
VPM_FN __m256 vpm_scale2(__m256 p, __m256 t, int k) {
    __m256i n  = _mm256_add_epi32(_mm256_sub_epi32(_mm256_castps_si256(t), vI(0x4B400000)), vI(k));
    __m256i n1 = _mm256_srai_epi32(n, 1), n2 = _mm256_sub_epi32(n, n1);
    __m256 s1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(n1, vI(127)), 23));
    __m256 s2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(n2, vI(127)), 23));
    return _mm256_mul_ps(_mm256_mul_ps(p, s1), s2);
}
/* e^x * 2^k for every input */
VPM_FN __m256 vpm_exp_wide(__m256 x, int k) {
    __m256 t, r, p;
    x = _mm256_max_ps(vF(-104.0f), _mm256_min_ps(vF(90.0f), x));
    r = vpm_exp_reduce(x, &t);
    p = _mm256_add_ps(vpm_expm1_poly(r), vF(1.0f));
    return vpm_scale2(p, t, k);
}
VPM_FN __m256 vpm_exp(__m256 x) {
    __m256 t, r, p;
    if (_mm256_movemask_ps(_mm256_cmp_ps(vpm_abs(x), vF(87.0f), _CMP_NLE_UQ)))  /* |x|>87 or NaN */
        return vpm_exp_wide(x, 0);
    r = vpm_exp_reduce(x, &t);
    p = _mm256_add_ps(vpm_expm1_poly(r), vF(1.0f));
    return _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(p),
                                                _mm256_slli_epi32(_mm256_castps_si256(t), 23)));
}
/* e^x for x <= 0 where results below 2^-125 may flush to 0 (softmax). -inf gives exactly 0, NaN stays. */
VPM_FN __m256 vpm_exp_nonpos(__m256 x) {
    __m256 keep = _mm256_cmp_ps(x, vF(-87.0f), _CMP_NLT_UQ), t, r, p;
    r = vpm_exp_reduce(_mm256_max_ps(vF(-87.0f), x), &t);
    p = _mm256_add_ps(vpm_expm1_poly(r), vF(1.0f));
    return _mm256_and_ps(_mm256_mul_ps(p, vpm_pow2_from_t(t)), keep);
}
/* *E = e^x, returns m e^x, for x <= 90. The product is formed before scaling, so it keeps its
 * digits even where e^x itself is subnormal. */
VPM_FN __m256 vpm_exp_mul(__m256 x, __m256 m, __m256 *E) {
    __m256 t, r, p;
    if (_mm256_movemask_ps(_mm256_cmp_ps(vpm_abs(x), vF(87.0f), _CMP_NLE_UQ))) {
        r = vpm_exp_reduce(_mm256_max_ps(vF(-150.0f), _mm256_min_ps(vF(90.0f), x)), &t);
        p = _mm256_add_ps(vpm_expm1_poly(r), vF(1.0f));
        *E = vpm_scale2(p, t, 0);
        return vpm_scale2(_mm256_mul_ps(p, m), t, 0);
    }
    r = vpm_exp_reduce(x, &t);
    p = _mm256_add_ps(vpm_expm1_poly(r), vF(1.0f));
    *E = _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(p), _mm256_slli_epi32(_mm256_castps_si256(t), 23)));
    return _mm256_mul_ps(m, *E);
}
VPM_FN __m256 vpm_expm1(__m256 x) {
    __m256 t, r, s, y;
    __m256 xc = _mm256_max_ps(vF(-40.0f), _mm256_min_ps(vF(89.0f), x));
    r = vpm_exp_reduce(xc, &t);
    s = vpm_pow2_from_t(_mm256_castsi256_ps(_mm256_sub_epi32(_mm256_castps_si256(t), vI(1))));  /* 2^(n-1) */
    y = _mm256_fmadd_ps(vpm_expm1_poly(r), s, _mm256_sub_ps(s, vF(0.5f)));
    y = _mm256_add_ps(y, y);
    return _mm256_or_ps(y, vpm_signof(x));                       /* keeps expm1(-0.0) = -0.0 */
}
VPM_FN __m256 vpm_exp2(__m256 x) {
    const __m256 magic = vF(12582912.0f);
    __m256 xc = _mm256_max_ps(vF(-151.0f), _mm256_min_ps(vF(129.0f), x));
    __m256 t = _mm256_add_ps(xc, magic);
    __m256 f = _mm256_sub_ps(xc, _mm256_sub_ps(t, magic));                       /* exact */
    __m256 r = _mm256_mul_ps(f, vF(0.6931471824645996f));
    return vpm_scale2(_mm256_add_ps(vpm_expm1_poly(r), vF(1.0f)), t, 0);
}
VPM_FN __m256 vpm_exp10(__m256 x) {
    const __m256 magic = vF(12582912.0f);
    __m256 xc = _mm256_max_ps(vF(-46.0f), _mm256_min_ps(vF(39.0f), x));
    __m256 t = _mm256_fmadd_ps(xc, vF(3.321928024291992f), magic);
    __m256 n = _mm256_sub_ps(t, magic), r;
    r = _mm256_fnmadd_ps(n, vF(0.301025390625f), xc);
    r = _mm256_fnmadd_ps(n, vF(4.605039066518657e-06f), r);
    r = _mm256_mul_ps(r, vF(2.3025851249694824f));
    return vpm_scale2(_mm256_add_ps(vpm_expm1_poly(r), vF(1.0f)), t, 0);
}

/* ── log family ─────────────────────────────────────────────────────────────────────────
 * x = 2^e (1+f), f in [-1/3, 1/3]; ln(1+f) = f + tail(f).                                  */
VPM_FN __m256 vpm_log_tail(__m256 f) {
    __m256 f2 = _mm256_mul_ps(f, f), f4 = _mm256_mul_ps(f2, f2);
    __m256 a0 = _mm256_fmadd_ps(vF(-0.24999810755252838f), f, vF(0.3333321511745453f));
    __m256 a1 = _mm256_fmadd_ps(vF(-0.16680452227592468f), f, vF(0.20010454952716827f));
    __m256 a2 = _mm256_fmadd_ps(vF(-0.12183021754026413f), f, vF(0.14005692303180695f));
    __m256 a3 = _mm256_fmadd_ps(vF(-0.12897828221321106f), f, vF(0.13985984027385712f));
    a0 = _mm256_fmadd_ps(a1, f2, a0);
    a2 = _mm256_fmadd_ps(a3, f2, a2);
    a0 = _mm256_fmadd_ps(a2, f4, a0);
    return _mm256_mul_ps(f2, _mm256_fmsub_ps(a0, f, vF(0.5f)));
}
VPM_FN __m256 vpm_log_split(__m256 x, __m256 *e) {
    __m256i xi = _mm256_castps_si256(x);
    __m256i k  = _mm256_srai_epi32(_mm256_sub_epi32(xi, vI(0x3f2aaaab)), 23);
    *e = _mm256_cvtepi32_ps(k);
    return _mm256_sub_ps(_mm256_castsi256_ps(_mm256_sub_epi32(xi, _mm256_slli_epi32(k, 23))), vF(1.0f));
}
#define VPM_LN    0
#define VPM_LOG2  2
#define VPM_LOG10 10
/* hi carries the leading sum; its rounding error is recovered into lo */
VPM_FN __m256 vpm_log_join(__m256 f, __m256 e, const int base) {
    __m256 t = vpm_log_tail(f), hi, lo;
    if (base == VPM_LOG2) {
        hi = _mm256_add_ps(e, f);
        lo = _mm256_sub_ps(f, _mm256_sub_ps(hi, e));
        lo = _mm256_fmadd_ps(f, vF(0.4426950514316559f), lo);
        lo = _mm256_fmadd_ps(t, vF(1.4426950216293335f), lo);
        return _mm256_add_ps(hi, lo);
    } else if (base == VPM_LOG10) {
        __m256 p = _mm256_mul_ps(f, vF(0.4342944920063019f));
        hi = _mm256_fmadd_ps(e, vF(0.301025390625f), p);
        lo = _mm256_sub_ps(p, _mm256_fnmadd_ps(e, vF(0.301025390625f), hi));
        lo = _mm256_add_ps(lo, _mm256_fmsub_ps(f, vF(0.4342944920063019f), p));
        lo = _mm256_fmadd_ps(f, vF(-1.0103049952192578e-08f), lo);
        lo = _mm256_fmadd_ps(e, vF(4.605039066518657e-06f), lo);
        lo = _mm256_fmadd_ps(t, vF(0.4342944920063019f), lo);
        return _mm256_add_ps(hi, lo);
    }
    hi = _mm256_fmadd_ps(e, vF(0.693359375f), f);
    lo = _mm256_sub_ps(f, _mm256_fnmadd_ps(e, vF(0.693359375f), hi));
    lo = _mm256_fmadd_ps(e, vF(-0.00021219444170128554f), _mm256_add_ps(lo, t));
    return _mm256_add_ps(hi, lo);
}
VPM_FN __m256 vpm_log_base(__m256 x, const int base) {
    __m256 e, f, r;
    /* true only for positive normal finite x */
    __m256i ok = _mm256_cmpgt_epi32(vI(0xff000000u), _mm256_add_epi32(_mm256_castps_si256(x), vI(0x7f800000)));
    if (_mm256_movemask_ps(_mm256_castsi256_ps(ok)) == 0xff) {
        f = vpm_log_split(x, &e);
        return vpm_log_join(f, e, base);
    } else {
        __m256 sub = _mm256_cmp_ps(x, vF(FLT_MIN), _CMP_LT_OQ);
        f = vpm_log_split(vpm_sel(sub, _mm256_mul_ps(x, vF(33554432.0f)), x), &e);
        e = _mm256_sub_ps(e, _mm256_and_ps(sub, vF(25.0f)));
        r = vpm_log_join(f, e, base);
        r = vpm_sel(_mm256_cmp_ps(x, VPM_INF, _CMP_NLT_UQ), x, r);                              /* inf, NaN */
        r = vpm_sel(_mm256_cmp_ps(x, _mm256_setzero_ps(), _CMP_EQ_OQ), vpm_neg(VPM_INF), r);    /* 0 */
        return _mm256_or_ps(r, _mm256_cmp_ps(x, _mm256_setzero_ps(), _CMP_LT_OQ));              /* <0: NaN */
    }
}
VPM_FN __m256 vpm_log(__m256 x)   { return vpm_log_base(x, VPM_LN); }
VPM_FN __m256 vpm_log2(__m256 x)  { return vpm_log_base(x, VPM_LOG2); }
VPM_FN __m256 vpm_log10(__m256 x) { return vpm_log_base(x, VPM_LOG10); }

/* ln(1+y) for -1 < y < 2^125, accurate for tiny y. NaN stays NaN. */
VPM_FN __m256 vpm_log1p_core(__m256 y) {
    __m256i u = _mm256_castps_si256(_mm256_add_ps(y, vF(1.0f)));
    __m256i k = _mm256_srai_epi32(_mm256_sub_epi32(u, vI(0x3f2aaaab)), 23);
    __m256  s = _mm256_castsi256_ps(_mm256_sub_epi32(vI(0x3f800000), _mm256_slli_epi32(k, 23)));   /* 2^-k */
    __m256  f = _mm256_fmadd_ps(y, s, _mm256_sub_ps(s, vF(1.0f)));
    return vpm_log_join(f, _mm256_cvtepi32_ps(k), VPM_LN);
}
VPM_FN __m256 vpm_log1p(__m256 y) {
    __m256 ok = _mm256_and_ps(_mm256_cmp_ps(y, vF(-1.0f), _CMP_GT_OQ), _mm256_cmp_ps(y, vF(1e37f), _CMP_LT_OQ));
    __m256 r = vpm_log1p_core(y);
    if (_mm256_movemask_ps(ok) != 0xff) {
        r = vpm_sel(_mm256_cmp_ps(y, vF(1e37f), _CMP_NLT_UQ), vpm_log(y), r);
        r = vpm_sel(_mm256_cmp_ps(y, vF(-1.0f), _CMP_EQ_OQ), vpm_neg(VPM_INF), r);
        r = _mm256_or_ps(r, _mm256_cmp_ps(y, vF(-1.0f), _CMP_LT_OQ));
    }
    return _mm256_or_ps(r, vpm_signof(y));                       /* keeps log1p(-0.0) = -0.0 */
}

/* ── activations ───────────────────────────────────────────────────────────────────────── */
VPM_FN __m256 vpm_relu(__m256 x) { return _mm256_max_ps(_mm256_setzero_ps(), x); }

/* e^-|x| keeps the exponential in range on both sides, so negative x stays accurate too */
VPM_FN __m256 vpm_sigmoid(__m256 x) {
    __m256 e = vpm_exp(_mm256_or_ps(x, VPM_SIGNBIT));
    return _mm256_div_ps(_mm256_blendv_ps(vF(1.0f), e, x), _mm256_add_ps(vF(1.0f), e));
}
VPM_FN __m256 vpm_silu(__m256 x) {
    __m256 e, xe = vpm_exp_mul(_mm256_or_ps(x, VPM_SIGNBIT), _mm256_max_ps(vF(-200.0f), x), &e);
    return _mm256_div_ps(_mm256_blendv_ps(x, xe, x), _mm256_add_ps(vF(1.0f), e));
}

/* |x| < 0.625: odd polynomial. Otherwise 1 - 2/(e^(2|x|)+1). */
VPM_FN __m256 vpm_tanh(__m256 x) {
    __m256 a = vpm_abs(x), z = _mm256_mul_ps(x, x), p, t, r, e, big, small_;
    p = _mm256_fmadd_ps(vF(-0.0056922961957752705f), z, vF(0.02062816731631756f));
    p = _mm256_fmadd_ps(p, z, vF(-0.05373651534318924f));
    p = _mm256_fmadd_ps(p, z, vF(0.13331405818462372f));
    p = _mm256_fmadd_ps(p, z, vF(-0.3333328068256378f));
    small_ = _mm256_fmadd_ps(_mm256_mul_ps(x, z), p, x);
    e = _mm256_min_ps(vF(20.0f), _mm256_add_ps(a, a));           /* tanh rounds to 1 long before this */
    r = vpm_exp_reduce(e, &t);
    e = _mm256_mul_ps(_mm256_add_ps(vpm_expm1_poly(r), vF(1.0f)), vpm_pow2_from_t(t));
    big = _mm256_sub_ps(vF(1.0f), _mm256_div_ps(vF(2.0f), _mm256_add_ps(e, vF(1.0f))));
    big = _mm256_or_ps(big, vpm_signof(x));
    return vpm_sel(_mm256_cmp_ps(a, vF(0.625f), _CMP_LT_OQ), small_, big);
}

/* Normal tail: Phi(-a) = e^(-a^2/2) t S(w), a >= 0, with t = 1/(1 + c a), w = c a t, c = 0.3 and
 * S(0) = 1/2 exactly (fit error 2^-27.7). S is written in w, not t, because w is small and relatively
 * exact for small a, where a polynomial in t would magnify the rounding error of t.
 * Returns t S(w). `corr` receives the relative correction for the rounding of a^2, whose error the
 * exponential would magnify. ca = c a; the exponent is -k a^2. */
VPM_FN __m256 vpm_tail_poly(__m256 a, __m256 ca, __m256 k, __m256 *expo, __m256 *corr) {
    __m256 t  = _mm256_div_ps(vF(1.0f), _mm256_add_ps(vF(1.0f), ca)), w = _mm256_mul_ps(ca, t);
    __m256 w2 = _mm256_mul_ps(w, w), w4 = _mm256_mul_ps(w2, w2);
    __m256 a0 = _mm256_fmadd_ps(vF(-0.8298072814941406f),  w, vF(0.5f));
    __m256 a1 = _mm256_fmadd_ps(vF(-0.08105343580245972f), w, vF(0.6181485056877136f));
    __m256 a2 = _mm256_fmadd_ps(vF(0.02282048389315605f),  w, vF(-0.13955548405647278f));
    __m256 a3 = _mm256_fmadd_ps(vF(0.07006373256444931f),  w, vF(0.0111233526840806f));
    __m256 a4 = _mm256_fmadd_ps(vF(0.020454226061701775f), w, vF(-0.07250761985778809f));
    __m256 s  = _mm256_mul_ps(a, a), lo = _mm256_fmsub_ps(a, a, s);
    a2 = _mm256_fmadd_ps(a3, w2, a2);
    a2 = _mm256_fmadd_ps(a4, w4, a2);
    a0 = _mm256_fmadd_ps(a1, w2, a0);
    a0 = _mm256_fmadd_ps(a2, w4, a0);
    *expo = _mm256_mul_ps(s, vpm_neg(k));
    *corr = _mm256_mul_ps(lo, vpm_neg(k));
    return _mm256_mul_ps(a0, t);
}
/* gelu(x) = x Phi(x): x - |x| Phi(-|x|) for x > 0 and -|x| Phi(-|x|) otherwise, so no cancellation */
VPM_FN __m256 vpm_gelu(__m256 x) {
    __m256 a = _mm256_min_ps(vF(14.5f), vpm_abs(x)), y, k, E;
    __m256 m = _mm256_mul_ps(a, vpm_tail_poly(a, _mm256_mul_ps(a, vF(0.30000001192092896f)), vF(0.5f), &y, &k));
    m = vpm_exp_mul(y, _mm256_fmadd_ps(m, k, m), &E);
    return _mm256_sub_ps(_mm256_max_ps(vF(-0.0f), x), m);
}
/* d/dx gelu = Phi(x) + x phi(x) */
VPM_FN __m256 vpm_gelu_grad(__m256 x) {
    __m256 a = _mm256_min_ps(vF(14.5f), vpm_abs(x)), y, k, E;
    __m256 q = vpm_tail_poly(a, _mm256_mul_ps(a, vF(0.30000001192092896f)), vF(0.5f), &y, &k);
    /* x>0: 1 + e^y (a/sqrt(2 pi) - q);  x<0: e^y (q - a/sqrt(2 pi)) */
    __m256 g = _mm256_fmsub_ps(a, vF(0.3989422917366028f), q);
    g = vpm_exp_mul(y, _mm256_fmadd_ps(g, k, g), &E);
    return _mm256_blendv_ps(_mm256_add_ps(vF(1.0f), g), vpm_neg(g), x);
}
/* tanh form: x/2 (1 + tanh(u)) = x sigmoid(2u), u = sqrt(2/pi)(x + 0.044715 x^3) */
VPM_FN __m256 vpm_gelu_tanh(__m256 x) {
    __m256 xc = _mm256_max_ps(vF(-30.0f), _mm256_min_ps(vF(30.0f), x));
    __m256 u2 = _mm256_mul_ps(_mm256_mul_ps(xc, vF(1.5957691216057308f)),
                              _mm256_fmadd_ps(_mm256_mul_ps(xc, xc), vF(0.044715f), vF(1.0f)));
    return _mm256_mul_ps(_mm256_max_ps(vF(-30.0f), x), vpm_sigmoid(u2));
}
VPM_FN __m256 vpm_gelu_tanh_grad(__m256 x) {
    __m256 xc = _mm256_max_ps(vF(-30.0f), _mm256_min_ps(vF(30.0f), x)), x2 = _mm256_mul_ps(xc, xc);
    __m256 k  = vF(1.5957691216057308f);
    __m256 u2 = _mm256_mul_ps(_mm256_mul_ps(xc, k), _mm256_fmadd_ps(x2, vF(0.044715f), vF(1.0f)));
    __m256 du = _mm256_mul_ps(k, _mm256_fmadd_ps(x2, vF(0.134145f), vF(1.0f)));
    __m256 s  = vpm_sigmoid(u2), s1 = vpm_sigmoid(vpm_neg(u2));
    return _mm256_fmadd_ps(_mm256_mul_ps(_mm256_mul_ps(xc, du), s), s1, s);
}
/* log(1+e^x) = max(x,0) + log1p(e^-|x|) */
VPM_FN __m256 vpm_softplus(__m256 x) {
    __m256 y = vpm_log1p_core(vpm_exp(_mm256_or_ps(x, VPM_SIGNBIT)));
    return _mm256_add_ps(_mm256_max_ps(_mm256_setzero_ps(), x), y);
}
/* tanh(log(1+e)) = w/(w+2), w = e(e+2), e = e^x */
VPM_FN __m256 vpm_mish(__m256 x) {
    __m256 e, xe = vpm_exp_mul(_mm256_min_ps(vF(20.0f), x), _mm256_max_ps(vF(-200.0f), _mm256_min_ps(vF(20.0f), x)), &e);
    __m256 e2 = _mm256_add_ps(e, vF(2.0f)), w = _mm256_mul_ps(e, e2);
    __m256 q  = _mm256_div_ps(_mm256_blendv_ps(w, _mm256_mul_ps(xe, e2), x), _mm256_add_ps(w, vF(2.0f)));
    return _mm256_blendv_ps(_mm256_mul_ps(x, q), q, x);
}
VPM_FN __m256 vpm_elu(__m256 x, __m256 pos_scale, __m256 neg_scale) {
    __m256 n = _mm256_mul_ps(neg_scale, vpm_expm1(_mm256_min_ps(_mm256_setzero_ps(), x)));
    return vpm_sel(_mm256_cmp_ps(x, _mm256_setzero_ps(), _CMP_GT_OQ), _mm256_mul_ps(x, pos_scale), n);
}
VPM_FN __m256 vpm_selu(__m256 x) { return vpm_elu(x, vF(1.0507009873554805f), vF(1.7580993408473766f)); }
VPM_FN __m256 vpm_celu1(__m256 x) { return vpm_elu(x, vF(1.0f), vF(1.0f)); }
VPM_FN __m256 vpm_hardsigmoid(__m256 x) {
    __m256 v = _mm256_div_ps(_mm256_add_ps(x, vF(3.0f)), vF(6.0f));
    return _mm256_min_ps(vF(1.0f), _mm256_max_ps(_mm256_setzero_ps(), v));
}
VPM_FN __m256 vpm_hardswish(__m256 x) {
    __m256 v = _mm256_min_ps(vF(6.0f), _mm256_max_ps(_mm256_setzero_ps(), _mm256_add_ps(x, vF(3.0f))));
    return _mm256_mul_ps(_mm256_max_ps(vF(-1e30f), x), _mm256_div_ps(v, vF(6.0f)));      /* no overflow for large x */
}

/* ── erf family ────────────────────────────────────────────────────────────────────────── */
/* erf(x) - x for |x| <= 1 (fit error 2^-29) */
VPM_FN __m256 vpm_erf_small(__m256 x) {
    __m256 z = _mm256_mul_ps(x, x), p;
    p = _mm256_fmadd_ps(vF(7.806903158780187e-05f), z, vF(-0.0007997853099368513f));
    p = _mm256_fmadd_ps(p, z, vF(0.005187162198126316f));
    p = _mm256_fmadd_ps(p, z, vF(-0.026853347197175026f));
    p = _mm256_fmadd_ps(p, z, vF(0.11283578723669052f));
    p = _mm256_fmadd_ps(p, z, vF(-0.3761262595653534f));
    p = _mm256_fmadd_ps(p, z, vF(0.12837916612625122f));
    return _mm256_mul_ps(p, x);
}
/* erfc(a) = 2 Phi(-sqrt2 a) for a >= 0; 0.42426407.. = 0.3 sqrt2 in two parts */
VPM_FN __m256 vpm_erfc_pos(__m256 a) {
    __m256 ac = _mm256_min_ps(vF(10.25f), a), y, k, E;
    __m256 ca = _mm256_fmadd_ps(ac, vF(0.4242640733718872f), _mm256_mul_ps(ac, vF(1.2198780652283858e-08f)));
    __m256 m = vpm_tail_poly(ac, ca, vF(1.0f), &y, &k);
    m = _mm256_add_ps(m, m);
    return vpm_exp_mul(y, _mm256_fmadd_ps(m, k, m), &E);
}
VPM_FN __m256 vpm_erf(__m256 x) {
    __m256 a = vpm_abs(x), small_ = _mm256_add_ps(x, vpm_erf_small(x));
    __m256 big = _mm256_sub_ps(vF(1.0f), vpm_erfc_pos(_mm256_min_ps(vF(9.0f), a)));
    return vpm_sel(_mm256_cmp_ps(a, vF(1.0f), _CMP_LT_OQ), small_, _mm256_or_ps(big, vpm_signof(x)));
}
VPM_FN __m256 vpm_erfc(__m256 x) {
    __m256 a = vpm_abs(x), q = vpm_erfc_pos(a), s = vpm_erf_small(x), h, l;
    q = _mm256_blendv_ps(q, _mm256_sub_ps(vF(2.0f), q), x);
    h = _mm256_sub_ps(vF(1.0f), x);                               /* 1 - x - s with the error of 1 - x recovered */
    l = _mm256_sub_ps(_mm256_sub_ps(vF(1.0f), h), x);
    return vpm_sel(_mm256_cmp_ps(a, vF(0.75f), _CMP_LT_OQ), _mm256_add_ps(h, _mm256_sub_ps(l, s)), q);
}

/* ── trigonometric ─────────────────────────────────────────────────────────────────────── */
#define VPM_TRIG_LIMIT 100000.0f    /* beyond this the three-part pi/2 is no longer enough */
VPM_FN __m256 vpm_trig_reduce(__m256 x, __m256i *q) {
    const __m256 magic = vF(12582912.0f);
    __m256 t = _mm256_fmadd_ps(x, vF(0.6366197466850281f), magic);
    __m256 n = _mm256_sub_ps(t, magic), r;
    r = _mm256_fnmadd_ps(n, vF(1.5707963705062866f), x);
    r = _mm256_fnmadd_ps(n, vF(-4.371138828673793e-08f), r);
    *q = _mm256_castps_si256(t);
    return _mm256_fnmadd_ps(n, vF(-1.7151245100058819e-15f), r);
}
VPM_FN __m256 vpm_sin_poly(__m256 r, __m256 z) {
    __m256 p = _mm256_fmadd_ps(vF(2.8325100629444933e-06f), z, vF(-0.00019853064441122115f));
    p = _mm256_fmadd_ps(p, z, vF(0.008333379402756691f));
    p = _mm256_fmadd_ps(p, z, vF(-0.1666666716337204f));
    return _mm256_fmadd_ps(_mm256_mul_ps(r, z), p, r);
}
VPM_FN __m256 vpm_cos_poly(__m256 z) {
    __m256 p = _mm256_fmadd_ps(vF(2.4432327336398885e-05f), z, vF(-0.0013887309469282627f));
    p = _mm256_fmadd_ps(p, z, vF(0.04166664555668831f));
    p = _mm256_fmsub_ps(p, z, vF(0.5f));
    return _mm256_fmadd_ps(p, z, vF(1.0f));
}
/* huge, infinite or NaN arguments: libm in double does the exact reduction */
static __m256 vpm_trig_libm(__m256 x, int which) {
    float v[8]; int i;
    _mm256_storeu_ps(v, x);
    for (i = 0; i < 8; i++)
        v[i] = (float)(which == 0 ? sin((double)v[i]) : which == 1 ? cos((double)v[i]) : tan((double)v[i]));
    return _mm256_loadu_ps(v);
}
#define VPM_TRIG_BIG(x) _mm256_movemask_ps(_mm256_cmp_ps(vpm_abs(x), vF(VPM_TRIG_LIMIT), _CMP_NLT_UQ))
VPM_FN __m256 vpm_sin(__m256 x) {
    __m256i q; __m256 r, z, s, c, odd;
    if (VPM_TRIG_BIG(x)) return vpm_trig_libm(x, 0);
    r = vpm_trig_reduce(x, &q); z = _mm256_mul_ps(r, r);
    s = vpm_sin_poly(r, z); c = vpm_cos_poly(z);
    odd = _mm256_castsi256_ps(_mm256_slli_epi32(q, 31));                          /* bit 0 -> sign bit */
    s = _mm256_blendv_ps(s, c, odd);
    return _mm256_xor_ps(s, vpm_signof(_mm256_castsi256_ps(_mm256_slli_epi32(q, 30))));
}
VPM_FN __m256 vpm_cos(__m256 x) {
    __m256i q; __m256 r, z, s, c, odd;
    if (VPM_TRIG_BIG(x)) return vpm_trig_libm(x, 1);
    r = vpm_trig_reduce(x, &q); z = _mm256_mul_ps(r, r);
    s = vpm_sin_poly(r, z); c = vpm_cos_poly(z);
    odd = _mm256_castsi256_ps(_mm256_slli_epi32(q, 31));
    c = _mm256_blendv_ps(c, s, odd);
    return _mm256_xor_ps(c, vpm_signof(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(q, vI(1)), 30))));
}
VPM_FN __m256 vpm_tan(__m256 x) {
    __m256i q; __m256 r, z, s, c, odd;
    if (VPM_TRIG_BIG(x)) return vpm_trig_libm(x, 2);
    r = vpm_trig_reduce(x, &q); z = _mm256_mul_ps(r, r);
    s = vpm_sin_poly(r, z); c = vpm_cos_poly(z);
    odd = _mm256_castsi256_ps(_mm256_slli_epi32(q, 31));
    z = _mm256_div_ps(_mm256_blendv_ps(s, c, odd), _mm256_blendv_ps(c, s, odd));
    return _mm256_xor_ps(z, vpm_signof(odd));
}
VPM_FN __m256 vpm_atan_poly(__m256 r) {                                           /* |r| <= 1 */
    __m256 z = _mm256_mul_ps(r, r), z2 = _mm256_mul_ps(z, z), z4 = _mm256_mul_ps(z2, z2);
    __m256 a0 = _mm256_fmadd_ps(vF(0.1999852955341339f),   z, vF(-0.33333298563957214f));
    __m256 a1 = _mm256_fmadd_ps(vF(0.10950861126184464f),  z, vF(-0.1426401436328888f));
    __m256 a2 = _mm256_fmadd_ps(vF(0.05787891149520874f),  z, vF(-0.08399208635091782f));
    __m256 a3 = _mm256_fmadd_ps(vF(0.010866343043744564f), z, vF(-0.031093616038560867f));
    a0 = _mm256_fmadd_ps(a1, z2, a0);
    a2 = _mm256_fmadd_ps(a3, z2, a2);
    a2 = _mm256_fmadd_ps(vF(-0.0017821674700826406f), z4, a2);
    a0 = _mm256_fmadd_ps(a2, z4, a0);
    return _mm256_fmadd_ps(_mm256_mul_ps(r, z), a0, r);
}
VPM_FN __m256 vpm_atan(__m256 x) {
    __m256 a = vpm_abs(x), big = _mm256_cmp_ps(a, vF(1.0f), _CMP_GT_OQ);
    __m256 p = vpm_atan_poly(vpm_sel(big, _mm256_div_ps(vF(-1.0f), a), a));
    __m256 b = _mm256_add_ps(_mm256_add_ps(p, vF(-4.371138828673793e-08f)), vF(1.5707963705062866f));
    return _mm256_or_ps(vpm_sel(big, b, p), vpm_signof(x));
}
VPM_FN __m256 vpm_atan2(__m256 y, __m256 x) {
    __m256 ax = vpm_abs(x), ay = vpm_abs(y), swap = _mm256_cmp_ps(ay, ax, _CMP_GT_OQ);
    __m256 num = vpm_sel(swap, ax, ay), den = vpm_sel(swap, ay, ax);
    __m256 q = _mm256_div_ps(num, den), p, r, nan_;
    q = vpm_sel(_mm256_cmp_ps(den, _mm256_setzero_ps(), _CMP_EQ_OQ), _mm256_setzero_ps(), q);  /* 0/0 */
    q = vpm_sel(_mm256_cmp_ps(num, VPM_INF, _CMP_EQ_OQ), vF(1.0f), q);                         /* inf/inf */
    p = vpm_atan_poly(q);
    /* angle = k*pi/2 +- p, with the low part of the constant added first */
    r = vpm_sel(swap, _mm256_sub_ps(vF(1.5707963705062866f), _mm256_sub_ps(p, vF(-4.371138828673793e-08f))), p);
    p = vpm_sel(swap,
                _mm256_add_ps(vF(1.5707963705062866f), _mm256_add_ps(p, vF(-4.371138828673793e-08f))),
                _mm256_sub_ps(vF(3.1415927410125732f), _mm256_sub_ps(p, vF(-8.742277657347586e-08f))));
    r = _mm256_blendv_ps(r, p, x);
    nan_ = _mm256_cmp_ps(x, y, _CMP_UNORD_Q);
    return _mm256_or_ps(_mm256_or_ps(r, vpm_signof(y)), nan_);
}
VPM_FN __m256 vpm_asin_poly(__m256 s, __m256 z) {                                 /* s in [0, 0.71], z = s*s <= 1/4 */
    __m256 p = _mm256_fmadd_ps(vF(0.03769608587026596f), z, vF(0.014315489679574966f));
    p = _mm256_fmadd_ps(p, z, vF(0.03183893486857414f));
    p = _mm256_fmadd_ps(p, z, vF(0.044513385742902756f));
    p = _mm256_fmadd_ps(p, z, vF(0.07500521838665009f));
    p = _mm256_fmadd_ps(p, z, vF(0.16666659712791443f));
    return _mm256_mul_ps(_mm256_mul_ps(s, z), p);                                 /* asin(s) - s */
}
VPM_FN __m256 vpm_asin(__m256 x) {
    __m256 a = vpm_abs(x), big = _mm256_cmp_ps(a, vF(0.5f), _CMP_GT_OQ);
    __m256 z = vpm_sel(big, _mm256_mul_ps(_mm256_sub_ps(vF(1.0f), a), vF(0.5f)), _mm256_mul_ps(a, a));
    __m256 s = vpm_sel(big, _mm256_sqrt_ps(z), a), p = vpm_asin_poly(s, z);
    __m256 c = _mm256_mul_ps(_mm256_fnmadd_ps(s, s, z), _mm256_rsqrt_ps(_mm256_max_ps(vF(1e-30f), z)));  /* 2 (sqrt(z) - s) */
    __m256 w = _mm256_add_ps(_mm256_fmadd_ps(vF(2.0f), p, c), vF(4.371138828673793e-08f));
    __m256 b = _mm256_sub_ps(_mm256_fnmadd_ps(vF(2.0f), s, vF(1.5707963705062866f)), w);
    return _mm256_or_ps(vpm_sel(big, b, _mm256_add_ps(s, p)), vpm_signof(x));
}
VPM_FN __m256 vpm_acos(__m256 x) {
    __m256 a = vpm_abs(x), big = _mm256_cmp_ps(a, vF(0.5f), _CMP_GT_OQ);
    __m256 z = vpm_sel(big, _mm256_mul_ps(_mm256_sub_ps(vF(1.0f), a), vF(0.5f)), _mm256_mul_ps(a, a));
    __m256 s = vpm_sel(big, _mm256_sqrt_ps(z), a), p = vpm_asin_poly(s, z), v, r, sx = vpm_signof(x);
    /* |x| > 1/2: 2 asin(sqrt((1-|x|)/2)), reflected for x < 0 */
    v = _mm256_mul_ps(vF(2.0f), _mm256_add_ps(s, p));
    v = _mm256_blendv_ps(v, _mm256_sub_ps(vF(3.1415927410125732f), _mm256_sub_ps(v, vF(-8.742277657347586e-08f))), x);
    /* |x| <= 1/2: pi/2 - asin(x) */
    r = _mm256_xor_ps(p, sx);
    r = _mm256_sub_ps(vF(1.5707963705062866f), _mm256_add_ps(x, _mm256_sub_ps(r, vF(-4.371138828673793e-08f))));
    return vpm_sel(big, v, r);
}

/* ── hyperbolic ────────────────────────────────────────────────────────────────────────── */
VPM_FN __m256 vpm_sinh(__m256 x) {
    __m256 a = vpm_abs(x), z = _mm256_mul_ps(x, x), h, p, b;
    p = _mm256_fmadd_ps(vF(2.7822131869470468e-06f), z, vF(0.00019842895562760532f));
    p = _mm256_fmadd_ps(p, z, vF(0.00833331048488617f));
    p = _mm256_fmadd_ps(p, z, vF(0.1666666716337204f));
    p = _mm256_fmadd_ps(_mm256_mul_ps(x, z), p, x);
    h = vpm_exp_wide(a, -1);                                                       /* e^a / 2 */
    b = _mm256_or_ps(_mm256_sub_ps(h, _mm256_div_ps(vF(0.25f), h)), vpm_signof(x));
    return vpm_sel(_mm256_cmp_ps(a, vF(1.0f), _CMP_LT_OQ), p, b);
}
VPM_FN __m256 vpm_cosh(__m256 x) {
    __m256 h = vpm_exp_wide(vpm_abs(x), -1);
    return _mm256_add_ps(h, _mm256_div_ps(vF(0.25f), h));
}
VPM_FN __m256 vpm_asinh(__m256 x) {
    __m256 a = vpm_abs(x), big = _mm256_cmp_ps(a, vF(4096.0f), _CMP_GT_OQ);
    __m256 ac = vpm_sel(big, vF(1.0f), a), z = _mm256_mul_ps(ac, ac);
    __m256 y = _mm256_add_ps(ac, _mm256_div_ps(z, _mm256_add_ps(vF(1.0f), _mm256_sqrt_ps(_mm256_add_ps(z, vF(1.0f))))));
    __m256 r = vpm_log1p_core(y);
    if (_mm256_movemask_ps(big))
        r = vpm_sel(big, _mm256_add_ps(vpm_log(vpm_sel(big, a, vF(1.0f))), vF(0.6931471824645996f)), r);
    return _mm256_or_ps(r, vpm_signof(x));
}
VPM_FN __m256 vpm_acosh(__m256 x) {
    __m256 big = _mm256_cmp_ps(x, vF(4096.0f), _CMP_GT_OQ);
    __m256 t = _mm256_sub_ps(vpm_sel(big, vF(1.0f), x), vF(1.0f));
    __m256 r = vpm_log1p_core(_mm256_add_ps(t, _mm256_sqrt_ps(_mm256_fmadd_ps(t, t, _mm256_add_ps(t, t)))));
    if (_mm256_movemask_ps(big))
        r = vpm_sel(big, _mm256_add_ps(vpm_log(vpm_sel(big, x, vF(1.0f))), vF(0.6931471824645996f)), r);
    return _mm256_or_ps(r, _mm256_cmp_ps(x, vF(1.0f), _CMP_NGE_UQ));
}
VPM_FN __m256 vpm_atanh(__m256 x) {
    __m256 a = vpm_abs(x);
    __m256 r = vpm_log1p(_mm256_div_ps(_mm256_add_ps(a, a), _mm256_sub_ps(vF(1.0f), a)));
    r = _mm256_or_ps(_mm256_mul_ps(r, vF(0.5f)), vpm_signof(x));
    return _mm256_or_ps(r, _mm256_cmp_ps(a, vF(1.0f), _CMP_NLE_UQ));
}

/* ── roots, rounding, sign ─────────────────────────────────────────────────────────────── */
VPM_FN __m256 vpm_sqrt(__m256 x)  { return _mm256_sqrt_ps(x); }                    /* correctly rounded */
VPM_FN __m256 vpm_rsqrt(__m256 x) { return _mm256_div_ps(vF(1.0f), _mm256_sqrt_ps(x)); }
VPM_FN __m256 vpm_recip(__m256 x) { return _mm256_div_ps(vF(1.0f), x); }
VPM_FN __m256 vpm_square(__m256 x){ return _mm256_mul_ps(x, x); }
VPM_FN __m256 vpm_floor(__m256 x) { return _mm256_round_ps(x, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC); }
VPM_FN __m256 vpm_ceil(__m256 x)  { return _mm256_round_ps(x, _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC); }
VPM_FN __m256 vpm_round(__m256 x) { return _mm256_round_ps(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC); }
VPM_FN __m256 vpm_trunc(__m256 x) { return _mm256_round_ps(x, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC); }
VPM_FN __m256 vpm_sign(__m256 x) {                                                 /* +-1, 0 for +-0, NaN for NaN */
    __m256 nz = _mm256_cmp_ps(x, _mm256_setzero_ps(), _CMP_NEQ_OQ), nan_ = _mm256_cmp_ps(x, x, _CMP_UNORD_Q);
    return _mm256_or_ps(_mm256_and_ps(nz, _mm256_or_ps(vF(1.0f), vpm_signof(x))), _mm256_and_ps(nan_, x));
}
/* one half (4 lanes) of cbrt: Halley step in double from a ~4-digit start */
VPM_FN __m128 vpm_cbrt_half(__m128 a, __m128 y) {
    __m256d A = _mm256_cvtps_pd(a), Y = _mm256_cvtps_pd(y), c;
    c = _mm256_mul_pd(_mm256_mul_pd(Y, Y), Y);
    Y = _mm256_mul_pd(Y, _mm256_div_pd(_mm256_add_pd(c, _mm256_add_pd(A, A)), _mm256_add_pd(_mm256_add_pd(c, c), A)));
    return _mm256_cvtpd_ps(Y);
}
VPM_FN __m256 vpm_cbrt(__m256 x) {
    __m256 a = vpm_abs(x), y, c, plain, as;
    __m256 lo = _mm256_cmp_ps(a, vF(FLT_MIN), _CMP_LT_OQ), hi = _mm256_cmp_ps(a, vF(1e30f), _CMP_GT_OQ);
    as = _mm256_mul_ps(a, vpm_sel(lo, vF(16777216.0f), vpm_sel(hi, vF(5.9604644775390625e-08f), vF(1.0f))));  /* 2^+-24 */
    y = _mm256_castsi256_ps(_mm256_add_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(
            _mm256_cvtepi32_ps(_mm256_castps_si256(as)), vF(0.33333334f))), vI(709921077)));
    c = _mm256_mul_ps(_mm256_mul_ps(y, y), y);
    y = _mm256_mul_ps(y, _mm256_div_ps(_mm256_add_ps(c, _mm256_add_ps(as, as)), _mm256_add_ps(_mm256_add_ps(c, c), as)));
    y = _mm256_insertf128_ps(_mm256_castps128_ps256(
            vpm_cbrt_half(_mm256_castps256_ps128(as), _mm256_castps256_ps128(y))),
            vpm_cbrt_half(_mm256_extractf128_ps(as, 1), _mm256_extractf128_ps(y, 1)), 1);
    y = _mm256_mul_ps(y, vpm_sel(lo, vF(0.00390625f), vpm_sel(hi, vF(256.0f), vF(1.0f))));                   /* 2^-+8 */
    plain = _mm256_or_ps(_mm256_cmp_ps(a, _mm256_setzero_ps(), _CMP_EQ_OQ), _mm256_cmp_ps(a, VPM_INF, _CMP_NLT_UQ));
    return vpm_sel(plain, x, _mm256_or_ps(y, vpm_signof(x)));                       /* 0, inf, NaN map to themselves */
}

/* ── two-argument functions ────────────────────────────────────────────────────────────── */
/* NaN in either operand gives NaN */
VPM_FN __m256 vpm_maximum(__m256 a, __m256 b) {
    return _mm256_or_ps(_mm256_max_ps(a, b), _mm256_cmp_ps(a, a, _CMP_UNORD_Q));
}
VPM_FN __m256 vpm_minimum(__m256 a, __m256 b) {
    return _mm256_or_ps(_mm256_min_ps(a, b), _mm256_cmp_ps(a, a, _CMP_UNORD_Q));
}
/* one half of pow: a = m 2^e with m in [sqrt(1/2), sqrt 2); returns (float) 2^(b log2 a), in double */
VPM_FN __m128 vpm_pow_half(__m128 m4, __m128i e4, __m128 b4) {
    const __m256d one = _mm256_set1_pd(1.0), magic = _mm256_set1_pd(6755399441055744.0);
    __m256d m = _mm256_cvtps_pd(m4), b = _mm256_cvtps_pd(b4), s, z, q, y, t, f, p;
    s = _mm256_div_pd(_mm256_sub_pd(m, one), _mm256_add_pd(m, one));
    z = _mm256_mul_pd(s, s);
    q = _mm256_fmadd_pd(_mm256_set1_pd(0.2829014449004939), z, _mm256_set1_pd(0.31990561125301326));
    q = _mm256_fmadd_pd(q, z, _mm256_set1_pd(0.4122092543669401));
    q = _mm256_fmadd_pd(q, z, _mm256_set1_pd(0.5770779423460125));
    q = _mm256_fmadd_pd(q, z, _mm256_set1_pd(0.9617966941134056));
    q = _mm256_fmadd_pd(q, z, _mm256_set1_pd(2.88539008177785));
    y = _mm256_mul_pd(b, _mm256_fmadd_pd(q, s, _mm256_cvtepi32_pd(e4)));
    y = _mm256_max_pd(_mm256_set1_pd(-200.0), _mm256_min_pd(_mm256_set1_pd(200.0), y));
    t = _mm256_add_pd(y, magic);
    f = _mm256_sub_pd(y, _mm256_sub_pd(t, magic));
    p = _mm256_fmadd_pd(_mm256_set1_pd(1.5201900373394291e-05), f, _mm256_set1_pd(0.00015469316863698005));
    p = _mm256_fmadd_pd(p, f, _mm256_set1_pd(0.0013333922853080273));
    p = _mm256_fmadd_pd(p, f, _mm256_set1_pd(0.009618027174329094));
    p = _mm256_fmadd_pd(p, f, _mm256_set1_pd(0.055504103528401495));
    p = _mm256_fmadd_pd(p, f, _mm256_set1_pd(0.2402265119874006));
    p = _mm256_fmadd_pd(p, f, _mm256_set1_pd(0.6931471807287215));
    p = _mm256_fmadd_pd(p, f, one);
    p = _mm256_castsi256_pd(_mm256_add_epi64(_mm256_castpd_si256(p), _mm256_slli_epi64(_mm256_castpd_si256(t), 52)));
    return _mm256_cvtpd_ps(p);                                                     /* rounds, overflows, underflows */
}
static __m256 vpm_pow_libm(__m256 a, __m256 b) {
    float x[8], y[8]; int i;
    _mm256_storeu_ps(x, a); _mm256_storeu_ps(y, b);
    for (i = 0; i < 8; i++) x[i] = (float)pow((double)x[i], (double)y[i]);
    return _mm256_loadu_ps(x);
}
VPM_FN __m256 vpm_pow(__m256 a, __m256 b) {
    __m256 ax = vpm_abs(a), bad, m, isint, odd, r, neg;
    __m256i xi, k;
    /* |a| must be positive, normal and finite, and |b| < 2^24 so that it has a parity */
    __m256i ok = _mm256_cmpgt_epi32(vI(0xff000000u), _mm256_add_epi32(_mm256_castps_si256(ax), vI(0x7f800000)));
    bad = _mm256_or_ps(_mm256_cmp_ps(vpm_abs(b), vF(16777216.0f), _CMP_NLT_UQ),
                       _mm256_castsi256_ps(_mm256_xor_si256(ok, vI(-1))));
    if (_mm256_movemask_ps(bad)) return vpm_pow_libm(a, b);
    xi = _mm256_castps_si256(ax);
    k  = _mm256_srai_epi32(_mm256_sub_epi32(xi, vI(0x3f3504f3)), 23);
    m  = _mm256_castsi256_ps(_mm256_sub_epi32(xi, _mm256_slli_epi32(k, 23)));
    r  = _mm256_insertf128_ps(_mm256_castps128_ps256(
            vpm_pow_half(_mm256_castps256_ps128(m), _mm256_castsi256_si128(k), _mm256_castps256_ps128(b))),
            vpm_pow_half(_mm256_extractf128_ps(m, 1), _mm256_extracti128_si256(k, 1), _mm256_extractf128_ps(b, 1)), 1);
    if (_mm256_movemask_ps(a)) {                                                   /* some negative bases */
        neg   = _mm256_cmp_ps(a, _mm256_setzero_ps(), _CMP_LT_OQ);
        isint = _mm256_cmp_ps(b, vpm_trunc(b), _CMP_EQ_OQ);
        odd   = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvttps_epi32(b), 31));
        r = _mm256_or_ps(r, _mm256_and_ps(neg, odd));
        r = _mm256_or_ps(r, _mm256_andnot_ps(isint, neg));                         /* negative ^ non-integer: NaN */
    }
    return r;
}
VPM_FN __m128 vpm_hypot_half(__m128 a, __m128 b) {
    __m256d x = _mm256_cvtps_pd(a), y = _mm256_cvtps_pd(b);
    return _mm256_cvtpd_ps(_mm256_sqrt_pd(_mm256_fmadd_pd(x, x, _mm256_mul_pd(y, y))));
}
VPM_FN __m256 vpm_hypot(__m256 a, __m256 b) {
    __m256 inf_ = _mm256_or_ps(_mm256_cmp_ps(vpm_abs(a), VPM_INF, _CMP_EQ_OQ), _mm256_cmp_ps(vpm_abs(b), VPM_INF, _CMP_EQ_OQ));
    __m256 r = _mm256_insertf128_ps(_mm256_castps128_ps256(
            vpm_hypot_half(_mm256_castps256_ps128(a), _mm256_castps256_ps128(b))),
            vpm_hypot_half(_mm256_extractf128_ps(a, 1), _mm256_extractf128_ps(b, 1)), 1);
    return vpm_sel(inf_, VPM_INF, r);                                              /* C99: inf wins over NaN */
}

/* ── loops ─────────────────────────────────────────────────────────────────────────────────
 * The last 1-7 elements go through the same vector code with a mask, so an element's result
 * never depends on where it sits in the array.                                              */
static const int32_t vpm_mask_table[16] = {-1,-1,-1,-1,-1,-1,-1,-1, 0,0,0,0,0,0,0,0};
VPM_FN __m256i vpm_tail_mask(ptrdiff_t rem) {
    return _mm256_loadu_si256((const __m256i*)(vpm_mask_table + 8 - rem));
}
#define VPM_UNARY_SLICE(NAME, FN)                                                                  \
static void NAME(const float* src, float* dst, ptrdiff_t start, ptrdiff_t end) {                    \
    ptrdiff_t i = start;                                                                            \
    for (; i <= end - 16; i += 16) {                                                                \
        __m256 r0 = FN(_mm256_loadu_ps(src + i));                                                   \
        __m256 r1 = FN(_mm256_loadu_ps(src + i + 8));                                               \
        _mm256_storeu_ps(dst + i, r0); _mm256_storeu_ps(dst + i + 8, r1);                           \
    }                                                                                               \
    for (; i <= end - 8; i += 8) _mm256_storeu_ps(dst + i, FN(_mm256_loadu_ps(src + i)));           \
    if (i < end) {                                                                                  \
        __m256i m = vpm_tail_mask(end - i);                                                         \
        _mm256_maskstore_ps(dst + i, m, FN(_mm256_maskload_ps(src + i, m)));                        \
    }                                                                                               \
}
/* For cheap operations: non-temporal stores once a slice is far larger than cache */
#define VPM_LIGHT_SLICE(NAME, FN)                                                                  \
static void NAME(const float* src, float* dst, ptrdiff_t start, ptrdiff_t end) {                    \
    ptrdiff_t i = start;                                                                            \
    if (end - start >= 1048576 && ((uintptr_t)(dst + start) & 31) == 0 && src != dst) {             \
        for (; i <= end - 32; i += 32) {                                                            \
            _mm_prefetch((const char*)(src + i + 256), _MM_HINT_T0);                                \
            _mm256_stream_ps(dst + i,      FN(_mm256_loadu_ps(src + i)));                           \
            _mm256_stream_ps(dst + i + 8,  FN(_mm256_loadu_ps(src + i + 8)));                       \
            _mm256_stream_ps(dst + i + 16, FN(_mm256_loadu_ps(src + i + 16)));                      \
            _mm256_stream_ps(dst + i + 24, FN(_mm256_loadu_ps(src + i + 24)));                      \
        }                                                                                           \
        _mm_sfence();                                                                               \
    }                                                                                               \
    for (; i <= end - 32; i += 32) {                                                                \
        __m256 r0 = FN(_mm256_loadu_ps(src + i)),      r1 = FN(_mm256_loadu_ps(src + i + 8));       \
        __m256 r2 = FN(_mm256_loadu_ps(src + i + 16)), r3 = FN(_mm256_loadu_ps(src + i + 24));      \
        _mm256_storeu_ps(dst + i,      r0); _mm256_storeu_ps(dst + i + 8,  r1);                     \
        _mm256_storeu_ps(dst + i + 16, r2); _mm256_storeu_ps(dst + i + 24, r3);                     \
    }                                                                                               \
    for (; i <= end - 8; i += 8) _mm256_storeu_ps(dst + i, FN(_mm256_loadu_ps(src + i)));           \
    if (i < end) {                                                                                  \
        __m256i m = vpm_tail_mask(end - i);                                                         \
        _mm256_maskstore_ps(dst + i, m, FN(_mm256_maskload_ps(src + i, m)));                        \
    }                                                                                               \
}

VPM_LIGHT_SLICE(vpm_relu_slice,   vpm_relu)
VPM_LIGHT_SLICE(vpm_abs_slice,    vpm_abs)
VPM_LIGHT_SLICE(vpm_neg_slice,    vpm_neg)
VPM_LIGHT_SLICE(vpm_sqrt_slice,   vpm_sqrt)
VPM_LIGHT_SLICE(vpm_sign_slice,   vpm_sign)
VPM_LIGHT_SLICE(vpm_floor_slice,  vpm_floor)
VPM_LIGHT_SLICE(vpm_ceil_slice,   vpm_ceil)
VPM_LIGHT_SLICE(vpm_round_slice,  vpm_round)
VPM_LIGHT_SLICE(vpm_trunc_slice,  vpm_trunc)
VPM_LIGHT_SLICE(vpm_square_slice, vpm_square)
VPM_LIGHT_SLICE(vpm_recip_slice,  vpm_recip)
VPM_LIGHT_SLICE(vpm_rsqrt_slice,  vpm_rsqrt)
VPM_LIGHT_SLICE(vpm_hardsigmoid_slice, vpm_hardsigmoid)
VPM_LIGHT_SLICE(vpm_hardswish_slice,   vpm_hardswish)

VPM_UNARY_SLICE(vpm_exp_slice,      vpm_exp)
VPM_UNARY_SLICE(vpm_exp2_slice,     vpm_exp2)
VPM_UNARY_SLICE(vpm_exp10_slice,    vpm_exp10)
VPM_UNARY_SLICE(vpm_expm1_slice,    vpm_expm1)
VPM_UNARY_SLICE(vpm_log_slice,      vpm_log)
VPM_UNARY_SLICE(vpm_log2_slice,     vpm_log2)
VPM_UNARY_SLICE(vpm_log10_slice,    vpm_log10)
VPM_UNARY_SLICE(vpm_log1p_slice,    vpm_log1p)
VPM_UNARY_SLICE(vpm_sigmoid_slice,  vpm_sigmoid)
VPM_UNARY_SLICE(vpm_silu_slice,     vpm_silu)
VPM_UNARY_SLICE(vpm_tanh_slice,     vpm_tanh)
VPM_UNARY_SLICE(vpm_gelu_slice,     vpm_gelu)
VPM_UNARY_SLICE(vpm_gelu_tanh_slice, vpm_gelu_tanh)
VPM_UNARY_SLICE(vpm_softplus_slice, vpm_softplus)
VPM_UNARY_SLICE(vpm_mish_slice,     vpm_mish)
VPM_UNARY_SLICE(vpm_selu_slice,     vpm_selu)
VPM_UNARY_SLICE(vpm_celu_slice,     vpm_celu1)
VPM_UNARY_SLICE(vpm_erf_slice,      vpm_erf)
VPM_UNARY_SLICE(vpm_erfc_slice,     vpm_erfc)
VPM_UNARY_SLICE(vpm_sin_slice,      vpm_sin)
VPM_UNARY_SLICE(vpm_cos_slice,      vpm_cos)
VPM_UNARY_SLICE(vpm_tan_slice,      vpm_tan)
VPM_UNARY_SLICE(vpm_asin_slice,     vpm_asin)
VPM_UNARY_SLICE(vpm_acos_slice,     vpm_acos)
VPM_UNARY_SLICE(vpm_atan_slice,     vpm_atan)
VPM_UNARY_SLICE(vpm_sinh_slice,     vpm_sinh)
VPM_UNARY_SLICE(vpm_cosh_slice,     vpm_cosh)
VPM_UNARY_SLICE(vpm_asinh_slice,    vpm_asinh)
VPM_UNARY_SLICE(vpm_acosh_slice,    vpm_acosh)
VPM_UNARY_SLICE(vpm_atanh_slice,    vpm_atanh)
VPM_UNARY_SLICE(vpm_cbrt_slice,     vpm_cbrt)

/* one value through the vector code, for the scalar tails of older loops */
#define VPM_SCALAR(NAME, FN) \
static float NAME(float x) { return _mm256_cvtss_f32(FN(_mm256_set1_ps(x))); }
VPM_SCALAR(vpm_expf_1,     vpm_exp)
VPM_SCALAR(vpm_logf_1,     vpm_log)
VPM_SCALAR(vpm_sigmoidf_1, vpm_sigmoid)
VPM_SCALAR(vpm_tanhf_1,    vpm_tanh)
VPM_SCALAR(vpm_erff_1,     vpm_erf)
VPM_SCALAR(vpm_geluf_1,    vpm_gelu)
VPM_SCALAR(vpm_gelugradf_1, vpm_gelu_grad)

#if defined(_MSC_VER) && !defined(__clang__)
#  pragma float_control(pop)
#endif
#endif /* VP_MATH_H */
