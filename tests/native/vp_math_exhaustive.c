/*
 * Exhaustive accuracy test for vectorphile/_core/csrc/vp_math.h.
 * Every float32 bit pattern goes through each kernel and is compared with the C runtime's
 * double precision function. Reports the largest error in ULP and every special-value mismatch.
 *
 * Build with the SAME floating point flags as the extension (scripts/test_vp_math_win.bat):
 *   cl /O2 /arch:AVX2 /openmp /fp:fast vp_math_exhaustive.c
 * Usage: vp_math_exhaustive <stride> <name> [name...]      stride 1 = all 2^32 inputs
 * OMP_NUM_THREADS limits how much of the machine it uses.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>
#include "../../vectorphile/_core/csrc/vp_math.h"

#if defined(_MSC_VER) && !defined(__clang__)
#pragma float_control(precise, on)
#endif

#define PI 3.14159265358979323846
typedef void (*slice_fn)(const float*, float*, ptrdiff_t, ptrdiff_t);
typedef double (*ref_fn)(double);

static double r_sigmoid(double x){ return x < 0 ? exp(x)/(1+exp(x)) : 1/(1+exp(-x)); }
static double r_silu(double x){ return x == -INFINITY ? -0.0 : x*r_sigmoid(x); }
static double r_gelu(double x){ return x == -INFINITY ? -0.0 : x*0.5*erfc(-x/sqrt(2.0)); }
static double r_gelutanh(double x){ double u = sqrt(2/PI)*(x + 0.044715*x*x*x); return x == -INFINITY ? -0.0 : x*r_sigmoid(2*u); }
static double r_gelugrad(double x){ return x == INFINITY ? 1 : x == -INFINITY ? -0.0 : 0.5*erfc(-x/sqrt(2.0)) + x*exp(-0.5*x*x)/sqrt(2*PI); }
static double r_softplus(double x){ return x > 0 ? x + log1p(exp(-x)) : log1p(exp(x)); }
static double r_mish(double x){ return x == -INFINITY ? -0.0 : x*tanh(r_softplus(x)); }
static double r_selu(double x){ return x > 0 ? 1.0507009873554804934*x : 1.0507009873554804934*1.6732632423543772848*expm1(x); }
static double r_celu(double x){ return x > 0 ? x : expm1(x); }
static double r_relu(double x){ return x > 0 ? x : (x != x ? x : 0.0); }
static double r_sign(double x){ return x > 0 ? 1 : x < 0 ? -1 : (x != x ? x : 0.0); }
static double r_exp10(double x){ return pow(10.0, x); }
static double r_rsqrt(double x){ return 1/sqrt(x); }
static double r_recip(double x){ return 1/x; }
static double r_square(double x){ return x*x; }
static double r_neg(double x){ return -x; }
static double r_hsig(double x){ double v = (x+3)/6; return v != v ? v : v < 0 ? 0 : v > 1 ? 1 : v; }
/* x*min(max(x+3,0),6)/6 is -0 for x <= -3 */
static double r_hswish(double x){ return x != x ? x : x <= -3 ? -0.0 : x >= 3 ? x : x*(x+3)/6; }

VPM_UNARY_SLICE(gelugrad_slice, vpm_gelu_grad)
static const struct { const char *name; slice_fn f; ref_fn r; double limit, floor_; } T[] = {
    {"exp",vpm_exp_slice,exp,1.05},{"exp2",vpm_exp2_slice,exp2,1.05},{"exp10",vpm_exp10_slice,r_exp10,1.5},{"expm1",vpm_expm1_slice,expm1,1.6},
    {"log",vpm_log_slice,log,1.0},{"log2",vpm_log2_slice,log2,1.6},{"log10",vpm_log10_slice,log10,1.0},{"log1p",vpm_log1p_slice,log1p,1.6},
    {"sigmoid",vpm_sigmoid_slice,r_sigmoid,2.5},{"silu",vpm_silu_slice,r_silu,3.0},{"tanh",vpm_tanh_slice,tanh,1.5},
    {"gelu",vpm_gelu_slice,r_gelu,4.0},{"gelu_tanh",vpm_gelu_tanh_slice,r_gelutanh,200.0},{"softplus",vpm_softplus_slice,r_softplus,2.0},
    {"gelu_grad",gelugrad_slice,r_gelugrad,4.0,7.450580596923828e-09},{"mish",vpm_mish_slice,r_mish,4.5},{"selu",vpm_selu_slice,r_selu,2.6},{"celu",vpm_celu_slice,r_celu,1.6},
    {"erf",vpm_erf_slice,erf,1.5},{"erfc",vpm_erfc_slice,erfc,4.0},
    {"sin",vpm_sin_slice,sin,1.5},{"cos",vpm_cos_slice,cos,1.5},{"tan",vpm_tan_slice,tan,3.0},
    {"asin",vpm_asin_slice,asin,1.6},{"acos",vpm_acos_slice,acos,1.6},{"atan",vpm_atan_slice,atan,1.5},
    {"sinh",vpm_sinh_slice,sinh,2.0},{"cosh",vpm_cosh_slice,cosh,1.6},
    {"asinh",vpm_asinh_slice,asinh,2.5},{"acosh",vpm_acosh_slice,acosh,2.5},{"atanh",vpm_atanh_slice,atanh,2.5},
    {"cbrt",vpm_cbrt_slice,cbrt,0.501},{"sqrt",vpm_sqrt_slice,sqrt,0.501},{"rsqrt",vpm_rsqrt_slice,r_rsqrt,1.5},{"recip",vpm_recip_slice,r_recip,0.501},
    {"square",vpm_square_slice,r_square,0.501},{"relu",vpm_relu_slice,r_relu,0.0},{"abs",vpm_abs_slice,fabs,0.0},{"neg",vpm_neg_slice,r_neg,0.0},
    {"sign",vpm_sign_slice,r_sign,0.0},{"floor",vpm_floor_slice,floor,0.0},{"ceil",vpm_ceil_slice,ceil,0.0},{"round",vpm_round_slice,nearbyint,0.0},
    {"trunc",vpm_trunc_slice,trunc,0.0},{"hardsigmoid",vpm_hardsigmoid_slice,r_hsig,1.1},{"hardswish",vpm_hardswish_slice,r_hswish,2.0},
};
#ifdef _MSC_VER
#define VPM_ALIGNED __declspec(align(32))
#else
#define VPM_ALIGNED __attribute__((aligned(32)))
#endif
enum { NT = sizeof(T)/sizeof(T[0]), BLK = 1<<14 };

static int is_nan(uint32_t b) { return (b & 0x7fffffffu) > 0x7f800000u; }
static uint32_t bits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static int run(int k, uint32_t stride) {
    int nt = omp_get_max_threads(), t;
    double *we = (double*)calloc(nt, sizeof(double)); float *wx = (float*)calloc(nt, 4);
    long long bad = 0; uint32_t badx = 0; int fail;
    long long blocks = (((long long)1 << 32)/stride + BLK - 1)/BLK, bl;
    #pragma omp parallel for schedule(dynamic, 16) reduction(+:bad)
    for (bl = 0; bl < blocks; bl++) {
        int id = omp_get_thread_num(), i, n = 0;
        VPM_ALIGNED float in[BLK], out[BLK];
        for (i = 0; i < BLK; i++) {
            long long v = (bl*BLK + i)*stride; uint32_t u = (uint32_t)v;
            if (v >> 32) break;
            memcpy(&in[n++], &u, 4);
        }
        T[k].f(in, out, 0, n);
        for (i = 0; i < n; i++) {
            double r = T[k].r((double)in[i]); float rf = (float)r; uint32_t g = bits(out[i]), w = bits(rf);
            double ulp, e; int ex;
            if (g == w) continue;
            if (is_nan(w) || is_nan(g)) { if (is_nan(w) && is_nan(g)) continue; bad++; badx = bits(in[i]); continue; }
            if (r == 0.0 || (w & 0x7fffffffu) == 0x7f800000u || (g & 0x7fffffffu) == 0x7f800000u) {
                /* overflow boundary: one ULP either side is an ordinary rounding difference */
                if ((g > w ? g - w : w - g) <= 1) continue;
                if (r == 0.0 && out[i] == 0.0f && rf == 0.0f) { if ((g ^ w) >> 31) { bad++; badx = bits(in[i]); } continue; }
                if (rf == 0.0f && fabs((double)out[i]) <= 1.5e-45) continue;
                bad++; badx = bits(in[i]); continue;
            }
            frexp(r, &ex); ulp = ldexp(1.0, (ex - 24 < -149) ? -149 : ex - 24);
            if (ulp < T[k].floor_) ulp = T[k].floor_;
            e = fabs((double)out[i] - r)/ulp;
            if (e > we[id]) { we[id] = e; wx[id] = in[i]; }
        }
    }
    for (t = 1; t < nt; t++) if (we[t] > we[0]) { we[0] = we[t]; wx[0] = wx[t]; }
    fail = bad != 0 || we[0] > T[k].limit;
    printf("%-12s max error %8.4f ULP at x=%-15.9g special-value mismatches %lld", T[k].name, we[0], wx[0], bad);
    if (bad) { float bx, by; memcpy(&bx, &badx, 4); T[k].f(&bx, &by, 0, 1); printf(" (e.g. f(%.9g)=%.9g want %.9g)", bx, by, (float)T[k].r(bx)); }
    printf("  %s\n", fail ? "FAIL" : "ok"); fflush(stdout);
    free(we); free(wx);
    return fail;
}
int main(int argc, char **argv) {
    uint32_t stride = argc > 1 ? (uint32_t)strtoul(argv[1], 0, 10) : 1; int fails = 0, k, a;
    for (k = 0; k < NT; k++) {
        int want = argc <= 2;
        for (a = 2; a < argc; a++) want |= !strcmp(argv[a], T[k].name);
        if (want) fails += run(k, stride);
    }
    return fails;
}
