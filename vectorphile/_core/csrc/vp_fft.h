/*
 * vp_fft.h - discrete Fourier transforms of any length, in float and double, with real and imaginary parts in separate buffers.
 *
 * Lengths with prime factors up to 13 go through Stockham passes (radix 4, 2, 3, 5 and a general odd radix) that work on
 * several interleaved sequences at once; a long sequence is cut into n1 x n2 so that this holds for a single one too. Other
 * lengths are a convolution (Bluestein). The inverse is the forward transform with real and imaginary parts swapped.
 */
#ifndef VP_FFT_H
#define VP_FFT_H
#include <math.h>
#define VPF_RADIX 14                                                       /* more than the largest radix */
enum { VPF_DIRECT, VPF_TWO, VPF_CHIRP, VPF_HALF };
typedef struct vpf_plan { struct vpf_plan *p1, *p2; void *tw; Py_ssize_t n, n1, n2, ld, bytes; int kind, type, nf, f[40]; } vpf_plan;

static struct { const vpf_plan *P; const void *xr, *xi, *w; void *yr, *yi; Py_ssize_t pre, post, nin, nout, rows; double scale; int half; volatile int bad; } vpf;
static double vpf_unit[VPF_RADIX][VPF_RADIX][2];                           /* e^(2 pi i q / r) */

/* cos and sin of 2 pi a / n, reduced to the first octant so that they are exact to the last bit or two */
static void vpf_cs(int64_t a, int64_t n, double *c, double *s) {
    const int64_t u = 8 * (a % n), q = u / (2 * n); int64_t r = u % (2 * n); const int sw = r > n; double x, co, si, t;
    if (sw) r = 2 * n - r;
    x = (double)r * (0.78539816339744830962 / (double)n); co = cos(x); si = sin(x);
    if (sw) { t = co; co = si; si = t; }
    *c = q == 0 ? co : q == 1 ? -si : q == 2 ? -co : si; *s = q == 0 ? si : q == 1 ? co : q == 2 ? -si : -co;
}
static void *vpf_scratch(int slot, size_t bytes) {                         /* memory of this thread, kept for the next call */
    static VP_TLS void *p[3]; static VP_TLS size_t have[3];
    if (have[slot] < bytes) { free(p[slot]); p[slot] = malloc(bytes); have[slot] = p[slot] ? bytes : 0; }
    return p[slot];
}

#define V __m256
#define VW 8
#define FT float
#define FN(x) vpf_##x##_f
#define V_LD _mm256_loadu_ps
#define V_ST _mm256_storeu_ps
#define V_1 _mm256_set1_ps
#define V_0(v) _mm_cvtss_f32(_mm256_castps256_ps128(v))
#define V_ADD _mm256_add_ps
#define V_SUB _mm256_sub_ps
#define V_MUL _mm256_mul_ps
static void vpf_square_f(const float *x, Py_ssize_t lx, float *y, Py_ssize_t ly) {      /* y = transpose of an 8 x 8 block */
    __m256 r[8], t[8]; int i;
    for (i = 0; i < 4; i++) { r[i] = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(x + i*lx)), _mm_loadu_ps(x + (i+4)*lx), 1); r[i+4] = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(x + i*lx + 4)), _mm_loadu_ps(x + (i+4)*lx + 4), 1); }
    for (i = 0; i < 8; i += 4) { t[i] = _mm256_unpacklo_ps(r[i], r[i+1]); t[i+1] = _mm256_unpackhi_ps(r[i], r[i+1]); t[i+2] = _mm256_unpacklo_ps(r[i+2], r[i+3]); t[i+3] = _mm256_unpackhi_ps(r[i+2], r[i+3]); }
    for (i = 0; i < 8; i += 4) {
        _mm256_storeu_ps(y + i*ly, _mm256_shuffle_ps(t[i], t[i+2], 0x44)); _mm256_storeu_ps(y + (i+1)*ly, _mm256_shuffle_ps(t[i], t[i+2], 0xEE));
        _mm256_storeu_ps(y + (i+2)*ly, _mm256_shuffle_ps(t[i+1], t[i+3], 0x44)); _mm256_storeu_ps(y + (i+3)*ly, _mm256_shuffle_ps(t[i+1], t[i+3], 0xEE));
    }
}
static void vpf_split_f(const float *x, float *a, float *b, Py_ssize_t h) {              /* x[2i], x[2i+1] */
    Py_ssize_t i = 0; const __m256i p = _mm256_setr_epi32(0, 1, 4, 5, 2, 3, 6, 7);
    for (; i + 8 <= h; i += 8) { const __m256 u = _mm256_loadu_ps(x + 2*i), v = _mm256_loadu_ps(x + 2*i + 8);
        _mm256_storeu_ps(a + i, _mm256_permutevar8x32_ps(_mm256_shuffle_ps(u, v, 0x88), p)); _mm256_storeu_ps(b + i, _mm256_permutevar8x32_ps(_mm256_shuffle_ps(u, v, 0xDD), p)); }
    for (; i < h; i++) { a[i] = x[2*i]; b[i] = x[2*i+1]; }
}
#include "vp_fftk.h"
#undef V
#undef VW
#undef FT
#undef FN
#undef V_LD
#undef V_ST
#undef V_1
#undef V_0
#undef V_ADD
#undef V_SUB
#undef V_MUL
#define V __m256d
#define VW 4
#define FT double
#define FN(x) vpf_##x##_d
#define V_LD _mm256_loadu_pd
#define V_ST _mm256_storeu_pd
#define V_1 _mm256_set1_pd
#define V_0(v) _mm_cvtsd_f64(_mm256_castpd256_pd128(v))
#define V_ADD _mm256_add_pd
#define V_SUB _mm256_sub_pd
#define V_MUL _mm256_mul_pd
static void vpf_square_d(const double *x, Py_ssize_t lx, double *y, Py_ssize_t ly) {
    const __m256d a = _mm256_loadu_pd(x), b = _mm256_loadu_pd(x + lx), c = _mm256_loadu_pd(x + 2*lx), d = _mm256_loadu_pd(x + 3*lx);
    const __m256d e = _mm256_unpacklo_pd(a, b), f = _mm256_unpackhi_pd(a, b), g = _mm256_unpacklo_pd(c, d), h = _mm256_unpackhi_pd(c, d);
    _mm256_storeu_pd(y, _mm256_permute2f128_pd(e, g, 0x20)); _mm256_storeu_pd(y + ly, _mm256_permute2f128_pd(f, h, 0x20)); _mm256_storeu_pd(y + 2*ly, _mm256_permute2f128_pd(e, g, 0x31)); _mm256_storeu_pd(y + 3*ly, _mm256_permute2f128_pd(f, h, 0x31));
}
static void vpf_split_d(const double *x, double *a, double *b, Py_ssize_t h) { Py_ssize_t i; for (i = 0; i < h; i++) { a[i] = x[2*i]; b[i] = x[2*i+1]; } }
#include "vp_fftk.h"
#undef V
#undef VW
#undef FT
#undef FN
#undef V_LD
#undef V_ST
#undef V_1
#undef V_0
#undef V_ADD
#undef V_SUB
#undef V_MUL

/* ── plans, made once per length and type ── */
static vpf_plan *vpf_plans[64]; static int vpf_nplans; static size_t vpf_bytes;
static void vpf_forget(void) { while (vpf_nplans) { free(vpf_plans[--vpf_nplans]->tw); free(vpf_plans[vpf_nplans]); } vpf_bytes = 0; }
static int vpf_factor(Py_ssize_t n, int *f) {                              /* the radices of n, or 0 when a prime above 13 divides it */
    static const int r[] = {4, 2, 3, 5, 7, 11, 13}; int i, k = 0;
    for (i = 0; i < 7; i++) while (n % r[i] == 0 && n > 1) { f[k++] = r[i]; n /= r[i]; }
    return n > 1 ? 0 : k ? k : -1;
}
static vpf_plan *vpf_get(Py_ssize_t n, int type, int direct, int kind);
static vpf_plan *vpf_make(Py_ssize_t n, int type, int direct, int kind) {
    vpf_plan *P = (vpf_plan*)calloc(1, sizeof *P); const int w = type == 'f' ? 8 : 4, sz = type == 'f' ? 4 : 8; Py_ssize_t cnt = 0, d; int nf;
    if (!P) return NULL;
    nf = vpf_factor(n, P->f); P->n = n; P->type = type; P->nf = nf > 0 ? nf : 0; P->kind = kind == VPF_HALF ? VPF_HALF : nf ? VPF_DIRECT : VPF_CHIRP;
    if (P->kind == VPF_DIRECT && !direct && n >= 64) {                     /* the best n1 x n2 */
        double best = 1e300, root = sqrt((double)n);
        for (d = 2; d <= n / w; d++) { double c; const Py_ssize_t e = n / d; if (e * d != n || e < w) continue;
            c = (double)((e + w - 1) / w * w) / (double)e * (log2((double)d) + 2) + (double)((d + w - 1) / w * w) / (double)d * (log2((double)e) + 2) + (d > e ? (double)d : (double)e) / root * 0.5;
            if (c < best) { best = c; P->n1 = d; P->n2 = e; }
            if (d > 64 && (double)d > 16 * root) break; }
        if (P->n1) P->kind = VPF_TWO;
    }
    if (P->kind == VPF_DIRECT) { Py_ssize_t l = n; int i; for (i = 0; i < P->nf; i++) { l /= P->f[i]; cnt += 2 * (P->f[i] - 1) * l; } }
    else if (P->kind == VPF_HALF) cnt = 2 * (n / 2 + 1);
    else if (P->kind == VPF_TWO) { P->ld = (P->n2 + w - 1) / w * w; cnt = 2 * P->n1 * P->ld; if (!(P->p1 = vpf_get(P->n1, type, 1, 0)) || !(P->p2 = vpf_get(P->n2, type, 1, 0))) goto fail; }
    else { Py_ssize_t m = 2 * n - 1, k; for (;; m++) { if (m >= 64 && m % 16) continue; for (k = m; k % 2 == 0; k /= 2) ; for (; k % 3 == 0; k /= 3) ; for (; k % 5 == 0; k /= 5) ; if (k == 1) break; }
        cnt = 2 * n + 2 * m; if (!(P->p1 = vpf_get(m, type, 0, 0))) goto fail; }
    P->bytes = (cnt + 1) * sz; if (!(P->tw = malloc(P->bytes)) || !(type == 'f' ? vpf_prepare_f(P) : vpf_prepare_d(P))) goto fail;
    if (vpf_nplans >= 64) goto fail;
    vpf_bytes += P->bytes; return vpf_plans[vpf_nplans++] = P;
fail: free(P->tw); free(P); return NULL;
}
static vpf_plan *vpf_get(Py_ssize_t n, int type, int direct, int kind) {
    int i;
    for (i = 0; i < vpf_nplans; i++) { vpf_plan *P = vpf_plans[i]; if (P->n == n && P->type == type && (kind == VPF_HALF) == (P->kind == VPF_HALF) && (P->kind != VPF_TWO || !direct) && (P->kind != VPF_DIRECT || direct || n < 64)) return P; }
    return vpf_make(n, type, direct, kind);
}
/* fft(type, kind, xr, xi | None, yr, yi | None, pre, n, post, scale): transforms of length n over the middle axis.
 * kind 0: forward, 1: inverse, both (pre, n, post) -> (pre, n, post); 2: real numbers -> the first n/2+1 of the spectrum; 3: back */
static PyObject *py_vpf_fft(PyObject *self, PyObject *args) {
    PyObject *o[4]; Py_buffer v[4]; int type, kind, i, got = 0; Py_ssize_t pre, n, post, h, sz, k; double scale; (void)self;
    if (!PyArg_ParseTuple(args, "CiOOOOnnnd", &type, &kind, &o[0], &o[1], &o[2], &o[3], &pre, &n, &post, &scale)) return NULL;
    if ((type != 'f' && type != 'd') || kind < 0 || kind > 3 || pre < 0 || n < 1 || post < 0 || o[0] == Py_None || o[2] == Py_None || (kind == 3) != (o[3] == Py_None) || (kind == 3 && o[1] == Py_None) || (kind > 1 && post > 1)) { PyErr_SetString(PyExc_ValueError, "fft: invalid arguments"); return NULL; }
    if (!vpf_unit[2][0][0]) for (i = 1; i < VPF_RADIX; i++) { int q; for (q = 0; q < i; q++) vpf_cs(q, i, &vpf_unit[i][q][0], &vpf_unit[i][q][1]); }
    h = n / 2 + 1; sz = pre * post * (type == 'f' ? 4 : 8); memset(v, 0, sizeof v);
    for (i = 0; i < 4; i++) if (o[i] != Py_None) { if (!vpr_get(o[i], &v[i], i > 1, sz * ((i < 2 ? kind == 3 : kind == 2) ? h : n))) goto fail; got |= 1 << i; }
    if (sz) {
        const int half = kind == 2 && n % 2 == 0 ? 1 : kind == 3 ? (n % 2 ? 3 : 2) : 0; const Py_ssize_t N = half == 1 || half == 2 ? n / 2 : n;
        if (vpf_nplans > 48 || vpf_bytes > ((size_t)256 << 20)) vpf_forget();
        vpf.P = vpf_get(N, type, post > 1 || (pre > 3 && N <= 4096 && half < 3), 0); vpf.w = NULL;
        if (!vpf.P || ((half == 1 || half == 2) && !(vpf.w = vpf_get(n, type, 0, VPF_HALF)))) { PyErr_NoMemory(); goto fail; }
        if (vpf.w) vpf.w = ((const vpf_plan*)vpf.w)->tw;
        vpf.xr = v[0].buf; vpf.xi = v[1].buf; vpf.yr = v[2].buf; vpf.yi = v[3].buf; vpf.pre = pre; vpf.post = post; vpf.nin = kind == 3 ? h : n; vpf.nout = kind == 2 ? h : n; vpf.scale = scale; vpf.half = half; vpf.bad = 0;
        if (kind == 1 && v[1].buf) { vpf.xr = v[1].buf; vpf.xi = v[0].buf; vpf.yr = v[3].buf; vpf.yi = v[2].buf; }
        if (type == 'f') vpf_all_f(); else vpf_all_d();
        if (vpf.bad) { PyErr_NoMemory(); goto fail; }
        if (kind == 1 && !v[1].buf) { if (type == 'f') { float *y = (float*)v[3].buf; for (k = 0; k < pre * n * post; k++) y[k] = -y[k]; } else { double *y = (double*)v[3].buf; for (k = 0; k < pre * n * post; k++) y[k] = -y[k]; } }
    }
    for (i = 0; i < 4; i++) if (got >> i & 1) PyBuffer_Release(&v[i]);
    Py_RETURN_NONE;
fail:
    for (i = 0; i < 4; i++) if (got >> i & 1) PyBuffer_Release(&v[i]);
    return NULL;
}
#define VPF_METHODS {"fft", py_vpf_fft, METH_VARARGS, "fft(type, kind, xr, xi, yr, yi, pre, n, post, scale): kind 0 forward, 1 inverse, 2 from real, 3 to real"},
#endif
