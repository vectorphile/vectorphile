/*
 * vp_rng.c: random number generation for vectorphile.numpy.random.
 *
 * The bit generators here (MT19937, PCG64, PCG64DXSM, SFC64, Philox) and the Python
 * interface are vectorphile's own code, written to the published algorithms so that a
 * seed gives the same stream as NumPy. The distributions come from NumPy's sources,
 * included below from nprandom/ (BSD 3-Clause, see nprandom/LICENSE.txt): equal
 * numbers need the same operations in the same order.
 */
#ifdef _MSC_VER
#pragma fp_contract(off)
#pragma warning(disable: 4133 4244 4267 4146 4305)
#endif
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif

#include "nprandom/logfactorial.c"
#include "nprandom/distributions.c"
#include "nprandom/random_hypergeometric.c"
/* NumPy builds the legacy routines with C long as their integer type. */
#undef RAND_INT_TYPE
#undef RAND_INT_MAX
#define RAND_INT_TYPE long
#define RAND_INT_MAX LONG_MAX
#include "nprandom/legacy-distributions.c"

/* ------------------------------------------------------------------ bit generators */

enum { K_MT = 0, K_PCG = 1, K_DXSM = 2, K_SFC = 3, K_PHILOX = 4 };

typedef struct {
    PyObject_HEAD
    int kind;
    bitgen_t bg;
    aug_bitgen_t aug;
    binomial_t binom;
    int has32; uint32_t u32;
    uint32_t key[624]; int pos;                 /* MT19937 */
    uint64_t shi, slo, ihi, ilo;                /* PCG64 / PCG64DXSM */
    uint64_t sfc[4];                            /* SFC64 */
    uint64_t ctr[4], pkey[2], buf[4]; int bpos; /* Philox 4x64 */
} Gen;

static inline uint64_t mul64(uint64_t a, uint64_t b, uint64_t *hi) {
#if defined(_MSC_VER) && defined(_M_AMD64)
    return _umul128(a, b, hi);
#elif defined(__SIZEOF_INT128__)
    unsigned __int128 p = (unsigned __int128)a * b; *hi = (uint64_t)(p >> 64); return (uint64_t)p;
#else
    uint64_t a0 = a & 0xffffffffu, a1 = a >> 32, b0 = b & 0xffffffffu, b1 = b >> 32;
    uint64_t t = a0 * b0, w0 = t & 0xffffffffu, k = t >> 32;
    t = a1 * b0 + k; { uint64_t w1 = t & 0xffffffffu, w2 = t >> 32;
    t = a0 * b1 + w1; k = t >> 32; *hi = a1 * b1 + w2 + k; return (t << 32) + w0; }
#endif
}
static inline uint64_t rotr64(uint64_t v, unsigned r) { return (v >> r) | (v << ((64 - r) & 63)); }
static inline uint64_t rotl64(uint64_t v, unsigned r) { return (v << r) | (v >> ((64 - r) & 63)); }

/* MT19937 */
static void mt_gen(Gen *g) {
    uint32_t *k = g->key, y; int i;
    for (i = 0; i < 624 - 397; i++) { y = (k[i] & 0x80000000u) | (k[i + 1] & 0x7fffffffu); k[i] = k[i + 397] ^ (y >> 1) ^ (-(int32_t)(y & 1) & 0x9908b0dfu); }
    for (; i < 623; i++) { y = (k[i] & 0x80000000u) | (k[i + 1] & 0x7fffffffu); k[i] = k[i + (397 - 624)] ^ (y >> 1) ^ (-(int32_t)(y & 1) & 0x9908b0dfu); }
    y = (k[623] & 0x80000000u) | (k[0] & 0x7fffffffu); k[623] = k[396] ^ (y >> 1) ^ (-(int32_t)(y & 1) & 0x9908b0dfu);
    g->pos = 0;
}
static inline uint32_t mt_next(Gen *g) {
    uint32_t y;
    if (g->pos == 624) mt_gen(g);
    y = g->key[g->pos++];
    y ^= y >> 11; y ^= (y << 7) & 0x9d2c5680u; y ^= (y << 15) & 0xefc60000u; y ^= y >> 18;
    return y;
}
static uint64_t mt_u64(void *s) { Gen *g = (Gen *)s; uint64_t hi = mt_next(g); return (hi << 32) | mt_next(g); }
static uint32_t mt_u32(void *s) { return mt_next((Gen *)s); }
static double mt_dbl(void *s) { Gen *g = (Gen *)s; int32_t a = mt_next(g) >> 5, b = mt_next(g) >> 6; return (a * 67108864.0 + b) / 9007199254740992.0; }
static uint64_t mt_raw(void *s) { return (uint64_t)mt_next((Gen *)s); }
static void mt_seed(Gen *g, uint32_t seed) {
    int p;
    for (p = 0; p < 624; p++) { g->key[p] = seed; seed = 1812433253u * (seed ^ (seed >> 30)) + p + 1; }
    g->pos = 624;
}
static void mt_by_array(Gen *g, const uint32_t *init, Py_ssize_t len) {
    uint32_t *mt = g->key; Py_ssize_t i = 1, j = 0, k;
    mt_seed(g, 19650218u);
    for (k = (624 > len ? 624 : len); k; k--) {
        mt[i] = (mt[i] ^ ((mt[i - 1] ^ (mt[i - 1] >> 30)) * 1664525u)) + init[j] + (uint32_t)j;
        i++; j++;
        if (i >= 624) { mt[0] = mt[623]; i = 1; }
        if (j >= len) j = 0;
    }
    for (k = 623; k; k--) {
        mt[i] = (mt[i] ^ ((mt[i - 1] ^ (mt[i - 1] >> 30)) * 1566083941u)) - (uint32_t)i;
        i++;
        if (i >= 624) { mt[0] = mt[623]; i = 1; }
    }
    mt[0] = 0x80000000u;
}

/* PCG64 (XSL-RR 128/64) and PCG64DXSM */
#define PCG_MH 2549297995355413924ULL
#define PCG_ML 4865540595714422341ULL
#define PCG_CM 0xda942042e4dd58b5ULL
static inline void pcg_step(Gen *g) {
    uint64_t hi, lo = mul64(g->slo, PCG_ML, &hi);
    hi += g->shi * PCG_ML + g->slo * PCG_MH;
    lo += g->ilo; hi += g->ihi + (lo < g->ilo);
    g->slo = lo; g->shi = hi;
}
static inline void dxsm_step(Gen *g) {
    uint64_t hi, lo = mul64(g->slo, PCG_CM, &hi);
    hi += g->shi * PCG_CM;
    lo += g->ilo; hi += g->ihi + (lo < g->ilo);
    g->slo = lo; g->shi = hi;
}
static inline uint64_t pcg_next(Gen *g) { pcg_step(g); return rotr64(g->shi ^ g->slo, (unsigned)(g->shi >> 58)); }
static inline uint64_t dxsm_next(Gen *g) {
    uint64_t hi = g->shi, lo = g->slo | 1;
    hi ^= hi >> 32; hi *= PCG_CM; hi ^= hi >> 48; hi *= lo;
    dxsm_step(g);
    return hi;
}
/* SFC64 */
static inline uint64_t sfc_next(Gen *g) {
    uint64_t *s = g->sfc, t = s[0] + s[1] + s[3]++;
    s[0] = s[1] ^ (s[1] >> 11); s[1] = s[2] + (s[2] << 3); s[2] = rotl64(s[2], 24) + t;
    return t;
}
/* Philox 4x64, ten rounds */
static inline uint64_t philox_next(Gen *g) {
    uint64_t c[4], k0, k1; int i, r;
    if (g->bpos < 4) return g->buf[g->bpos++];
    for (i = 0; i < 4; i++) { g->ctr[i]++; if (g->ctr[i] != 0) break; }
    memcpy(c, g->ctr, sizeof c); k0 = g->pkey[0]; k1 = g->pkey[1];
    for (r = 0; r < 10; r++) {
        uint64_t hi0, hi1, lo0, lo1;
        if (r) { k0 += 0x9E3779B97F4A7C15ULL; k1 += 0xBB67AE8584CAA73BULL; }
        lo0 = mul64(0xD2E7470EE14C6C93ULL, c[0], &hi0); lo1 = mul64(0xCA5A826395121157ULL, c[2], &hi1);
        c[0] = hi1 ^ c[1] ^ k0; c[1] = lo1; c[2] = hi0 ^ c[3] ^ k1; c[3] = lo0;
    }
    memcpy(g->buf, c, sizeof c); g->bpos = 1;
    return g->buf[0];
}
#define WIDE(name, next) \
    static uint64_t name##_u64(void *s) { return next((Gen *)s); } \
    static uint32_t name##_u32(void *s) { Gen *g = (Gen *)s; uint64_t v; if (g->has32) { g->has32 = 0; return g->u32; } \
        v = next(g); g->has32 = 1; g->u32 = (uint32_t)(v >> 32); return (uint32_t)v; } \
    static double name##_dbl(void *s) { return (next((Gen *)s) >> 11) * (1.0 / 9007199254740992.0); }
WIDE(pcg, pcg_next)
WIDE(dxsm, dxsm_next)
WIDE(sfc, sfc_next)
WIDE(philox, philox_next)

static void gen_bind(Gen *g) {
    g->bg.state = g;
    switch (g->kind) {
    case K_MT: g->bg.next_uint64 = mt_u64; g->bg.next_uint32 = mt_u32; g->bg.next_double = mt_dbl; g->bg.next_raw = mt_raw; break;
    case K_PCG: g->bg.next_uint64 = pcg_u64; g->bg.next_uint32 = pcg_u32; g->bg.next_double = pcg_dbl; g->bg.next_raw = pcg_u64; break;
    case K_DXSM: g->bg.next_uint64 = dxsm_u64; g->bg.next_uint32 = dxsm_u32; g->bg.next_double = dxsm_dbl; g->bg.next_raw = dxsm_u64; break;
    case K_SFC: g->bg.next_uint64 = sfc_u64; g->bg.next_uint32 = sfc_u32; g->bg.next_double = sfc_dbl; g->bg.next_raw = sfc_u64; break;
    default: g->bg.next_uint64 = philox_u64; g->bg.next_uint32 = philox_u32; g->bg.next_double = philox_dbl; g->bg.next_raw = philox_u64; break;
    }
    g->aug.bit_generator = &g->bg;
}

/* ------------------------------------------------------------------ the Python type */

static PyObject *Gen_new(PyTypeObject *type, PyObject *args, PyObject *kw) {
    int kind = 0; Gen *g;
    if (!PyArg_ParseTuple(args, "|i", &kind)) return NULL;
    if (kind < 0 || kind > 4) { PyErr_SetString(PyExc_ValueError, "unknown bit generator"); return NULL; }
    g = (Gen *)type->tp_alloc(type, 0);
    if (!g) return NULL;
    g->kind = kind; g->pos = 624; g->bpos = 4; g->ilo = 1;
    gen_bind(g);
    return (PyObject *)g;
}

static int as_u64(PyObject *o, uint64_t *v) {
    unsigned long long x = PyLong_AsUnsignedLongLongMask(o);
    if (x == (unsigned long long)-1 && PyErr_Occurred()) return -1;
    *v = (uint64_t)x; return 0;
}

/* words(): the raw state as a list of integers; set_words(list) restores it. */
static Py_ssize_t gen_nwords(Gen *g) { return g->kind == K_MT ? 625 : g->kind == K_SFC ? 4 : g->kind == K_PHILOX ? 11 : 4; }
static PyObject *Gen_words(Gen *g, PyObject *noargs) {
    Py_ssize_t n = gen_nwords(g), i; PyObject *L = PyList_New(n + 2);
    if (!L) return NULL;
    for (i = 0; i < n; i++) {
        uint64_t v;
        if (g->kind == K_MT) v = i < 624 ? g->key[i] : (uint64_t)g->pos;
        else if (g->kind == K_SFC) v = g->sfc[i];
        else if (g->kind == K_PHILOX) v = i < 4 ? g->ctr[i] : i < 6 ? g->pkey[i - 4] : i < 10 ? g->buf[i - 6] : (uint64_t)g->bpos;
        else v = i == 0 ? g->shi : i == 1 ? g->slo : i == 2 ? g->ihi : g->ilo;
        PyList_SET_ITEM(L, i, PyLong_FromUnsignedLongLong(v));
    }
    PyList_SET_ITEM(L, n, PyLong_FromLong(g->has32));
    PyList_SET_ITEM(L, n + 1, PyLong_FromUnsignedLong(g->u32));
    return L;
}
static PyObject *Gen_set_words(Gen *g, PyObject *arg) {
    Py_ssize_t n = gen_nwords(g), i; PyObject *seq = PySequence_Fast(arg, "state must be a sequence");
    if (!seq) return NULL;
    if (PySequence_Fast_GET_SIZE(seq) != n + 2) { Py_DECREF(seq); PyErr_SetString(PyExc_ValueError, "state has the wrong length"); return NULL; }
    for (i = 0; i < n + 2; i++) {
        uint64_t v;
        if (as_u64(PySequence_Fast_GET_ITEM(seq, i), &v) < 0) { Py_DECREF(seq); return NULL; }
        if (i == n) g->has32 = v != 0;
        else if (i == n + 1) g->u32 = (uint32_t)v;
        else if (g->kind == K_MT) { if (i < 624) g->key[i] = (uint32_t)v; else g->pos = (int)v; }
        else if (g->kind == K_SFC) g->sfc[i] = v;
        else if (g->kind == K_PHILOX) { if (i < 4) g->ctr[i] = v; else if (i < 6) g->pkey[i - 4] = v; else if (i < 10) g->buf[i - 6] = v; else g->bpos = (int)v; }
        else { if (i == 0) g->shi = v; else if (i == 1) g->slo = v; else if (i == 2) g->ihi = v; else g->ilo = v; }
    }
    Py_DECREF(seq);
    if (g->kind == K_MT && (g->pos < 0 || g->pos > 624)) g->pos = 624;
    if (g->kind == K_PHILOX && (g->bpos < 0 || g->bpos > 4)) g->bpos = 4;
    g->binom.has_binomial = 0;
    Py_RETURN_NONE;
}
static PyObject *Gen_gauss(Gen *g, PyObject *noargs) { return Py_BuildValue("(id)", g->aug.has_gauss, g->aug.gauss); }
static PyObject *Gen_set_gauss(Gen *g, PyObject *args) {
    int h; double v;
    if (!PyArg_ParseTuple(args, "id", &h, &v)) return NULL;
    g->aug.has_gauss = h; g->aug.gauss = v; Py_RETURN_NONE;
}
static PyObject *Gen_mt_seed(Gen *g, PyObject *arg) {
    uint64_t v;
    if (as_u64(arg, &v) < 0) return NULL;
    mt_seed(g, (uint32_t)v); g->aug.has_gauss = 0; g->aug.gauss = 0.0; g->binom.has_binomial = 0; Py_RETURN_NONE;
}
static PyObject *Gen_mt_array(Gen *g, PyObject *arg) {
    PyObject *seq = PySequence_Fast(arg, "seed must be a sequence"); Py_ssize_t n, i; uint32_t *w;
    if (!seq) return NULL;
    n = PySequence_Fast_GET_SIZE(seq);
    if (n < 1) { Py_DECREF(seq); PyErr_SetString(PyExc_ValueError, "Seed must be non-empty"); return NULL; }
    w = (uint32_t *)PyMem_Malloc(n * sizeof(uint32_t));
    if (!w) { Py_DECREF(seq); return PyErr_NoMemory(); }
    for (i = 0; i < n; i++) { uint64_t v; if (as_u64(PySequence_Fast_GET_ITEM(seq, i), &v) < 0) { PyMem_Free(w); Py_DECREF(seq); return NULL; } w[i] = (uint32_t)v; }
    mt_by_array(g, w, n); g->pos = 624;
    PyMem_Free(w); Py_DECREF(seq);
    g->aug.has_gauss = 0; g->aug.gauss = 0.0; g->binom.has_binomial = 0;
    Py_RETURN_NONE;
}

/* ------------------------------------------------------------------ draws */

typedef struct { const char *name; int kind; void *fn; } Dist;
/* kind: number of parameters (0..3); +10 takes the legacy state; +100 gives integers;
   200.. are the special cases handled in draw(). */
static const Dist DISTS[] = {
    {"random", 0, (void *)random_standard_uniform}, {"standard_normal", 0, (void *)random_standard_normal},
    {"standard_exponential", 0, (void *)random_standard_exponential}, {"standard_cauchy", 0, (void *)random_standard_cauchy},
    {"uniform", 2, (void *)random_uniform}, {"normal", 2, (void *)random_normal}, {"exponential", 1, (void *)random_exponential},
    {"standard_gamma", 1, (void *)random_standard_gamma}, {"gamma", 2, (void *)random_gamma}, {"beta", 2, (void *)random_beta},
    {"chisquare", 1, (void *)random_chisquare}, {"f", 2, (void *)random_f}, {"noncentral_chisquare", 2, (void *)random_noncentral_chisquare},
    {"noncentral_f", 3, (void *)random_noncentral_f}, {"standard_t", 1, (void *)random_standard_t}, {"vonmises", 2, (void *)random_vonmises},
    {"pareto", 1, (void *)random_pareto}, {"weibull", 1, (void *)random_weibull}, {"power", 1, (void *)random_power},
    {"laplace", 2, (void *)random_laplace}, {"gumbel", 2, (void *)random_gumbel}, {"logistic", 2, (void *)random_logistic},
    {"lognormal", 2, (void *)random_lognormal}, {"rayleigh", 1, (void *)random_rayleigh}, {"wald", 2, (void *)random_wald},
    {"triangular", 3, (void *)random_triangular},
    {"negative_binomial", 102, (void *)random_negative_binomial}, {"poisson", 101, (void *)random_poisson}, {"zipf", 101, (void *)random_zipf},
    {"geometric", 101, (void *)random_geometric}, {"logseries", 101, (void *)random_logseries},
    {"l_standard_normal", 10, (void *)legacy_gauss}, {"l_standard_exponential", 10, (void *)legacy_standard_exponential},
    {"l_standard_cauchy", 10, (void *)legacy_standard_cauchy}, {"l_normal", 12, (void *)legacy_normal},
    {"l_exponential", 11, (void *)legacy_exponential}, {"l_standard_gamma", 11, (void *)legacy_standard_gamma}, {"l_gamma", 12, (void *)legacy_gamma},
    {"l_beta", 12, (void *)legacy_beta}, {"l_chisquare", 11, (void *)legacy_chisquare}, {"l_f", 12, (void *)legacy_f},
    {"l_noncentral_chisquare", 12, (void *)legacy_noncentral_chisquare}, {"l_noncentral_f", 13, (void *)legacy_noncentral_f},
    {"l_standard_t", 11, (void *)legacy_standard_t}, {"l_vonmises", 2, (void *)legacy_vonmises}, {"l_pareto", 11, (void *)legacy_pareto},
    {"l_weibull", 11, (void *)legacy_weibull}, {"l_power", 11, (void *)legacy_power}, {"l_lognormal", 12, (void *)legacy_lognormal},
    {"l_rayleigh", 1, (void *)legacy_rayleigh}, {"l_wald", 12, (void *)legacy_wald},
    {"l_negative_binomial", 112, (void *)legacy_negative_binomial}, {"l_poisson", 101, (void *)legacy_random_poisson},
    {"l_zipf", 101, (void *)legacy_random_zipf}, {"l_geometric", 101, (void *)legacy_random_geometric}, {"l_logseries", 101, (void *)legacy_logseries},
    {"binomial", 200, NULL}, {"l_binomial", 201, NULL}, {"hypergeometric", 202, NULL}, {"l_hypergeometric", 203, NULL},
    {"exponential_inv", 204, NULL}, {"tomaxint", 205, NULL}, {"raw", 206, NULL},
    {"random_f", 300, NULL}, {"standard_normal_f", 301, NULL}, {"standard_exponential_f", 302, NULL}, {"exponential_inv_f", 303, NULL},
    {"standard_gamma_f", 304, NULL},
    {NULL, 0, NULL}};

typedef struct { double v; const double *p; Py_buffer b; int held; } Par;
static int par_get(PyObject *o, Par *q, Py_ssize_t n) {
    q->held = 0; q->p = NULL; q->v = 0.0;
    if (o == NULL || o == Py_None) return 0;
    if (PyFloat_Check(o) || PyLong_Check(o)) { q->v = PyFloat_AsDouble(o); return (q->v == -1.0 && PyErr_Occurred()) ? -1 : 0; }
    if (PyObject_GetBuffer(o, &q->b, PyBUF_C_CONTIGUOUS) < 0) return -1;
    q->held = 1;
    if (q->b.itemsize != 8 || q->b.len != n * 8) { PyErr_SetString(PyExc_ValueError, "parameter arrays must be float64 with one value per draw"); return -1; }
    q->p = (const double *)q->b.buf;
    return 0;
}
#define PV(q, i) ((q).p ? (q).p[i] : (q).v)

/* draw(name, out, a=None, b=None, c=None): fill out (float64, float32 or int64) with draws. */
static PyObject *Gen_draw(Gen *g, PyObject *args) {
    const char *name; PyObject *oo, *ao = NULL, *bo = NULL, *co = NULL; Py_buffer ob; Par A, B, C; const Dist *d; Py_ssize_t n, i; int k, ok = 0;
    bitgen_t *s = &g->bg; aug_bitgen_t *L = &g->aug;
    if (!PyArg_ParseTuple(args, "sO|OOO", &name, &oo, &ao, &bo, &co)) return NULL;
    for (d = DISTS; d->name && strcmp(d->name, name); d++) ;
    if (!d->name) { PyErr_Format(PyExc_ValueError, "unknown distribution %s", name); return NULL; }
    if (PyObject_GetBuffer(oo, &ob, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) < 0) return NULL;
    k = d->kind;
    n = ob.len / ob.itemsize;
    A.held = B.held = C.held = 0;
    if ((k >= 300) != (ob.itemsize == 4) ) { PyErr_SetString(PyExc_ValueError, "output array has the wrong type for this draw"); goto done; }
    if (par_get(ao, &A, n) < 0 || par_get(bo, &B, n) < 0 || par_get(co, &C, n) < 0) goto done;
    if (k >= 300) {
        float *o = (float *)ob.buf;
        if (k == 300) for (i = 0; i < n; i++) o[i] = random_standard_uniform_f(s);
        else if (k == 301) for (i = 0; i < n; i++) o[i] = random_standard_normal_f(s);
        else if (k == 302) for (i = 0; i < n; i++) o[i] = random_standard_exponential_f(s);
        else if (k == 303) random_standard_exponential_inv_fill_f(s, n, o);
        else for (i = 0; i < n; i++) o[i] = random_standard_gamma_f(s, (float)PV(A, i));
    } else if (k >= 100) {
        int64_t *o = (int64_t *)ob.buf;
        switch (k) {
        case 101: { int64_t (*f)(bitgen_t *, double) = (int64_t (*)(bitgen_t *, double))d->fn; for (i = 0; i < n; i++) o[i] = f(s, PV(A, i)); break; }
        case 102: { int64_t (*f)(bitgen_t *, double, double) = (int64_t (*)(bitgen_t *, double, double))d->fn; for (i = 0; i < n; i++) o[i] = f(s, PV(A, i), PV(B, i)); break; }
        case 112: for (i = 0; i < n; i++) o[i] = legacy_negative_binomial(L, PV(A, i), PV(B, i)); break;
        case 200: for (i = 0; i < n; i++) o[i] = random_binomial(s, PV(B, i), (int64_t)PV(A, i), &g->binom); break;
        case 201: for (i = 0; i < n; i++) o[i] = legacy_random_binomial(s, PV(B, i), (int64_t)PV(A, i), &g->binom); break;
        case 202: for (i = 0; i < n; i++) o[i] = random_hypergeometric(s, (int64_t)PV(A, i), (int64_t)PV(B, i), (int64_t)PV(C, i)); break;
        case 203: for (i = 0; i < n; i++) o[i] = legacy_random_hypergeometric(s, (int64_t)PV(A, i), (int64_t)PV(B, i), (int64_t)PV(C, i)); break;
        case 205: for (i = 0; i < n; i++) o[i] = (int64_t)random_positive_int(s); break;
        case 206: for (i = 0; i < n; i++) o[i] = (int64_t)s->next_raw(s->state); break;
        default: { double *od = (double *)ob.buf; random_standard_exponential_inv_fill(s, n, od); }
        }
    } else {
        double *o = (double *)ob.buf;
        switch (k) {
        case 0: { double (*f)(bitgen_t *) = (double (*)(bitgen_t *))d->fn; for (i = 0; i < n; i++) o[i] = f(s); break; }
        case 1: { double (*f)(bitgen_t *, double) = (double (*)(bitgen_t *, double))d->fn; for (i = 0; i < n; i++) o[i] = f(s, PV(A, i)); break; }
        case 2: { double (*f)(bitgen_t *, double, double) = (double (*)(bitgen_t *, double, double))d->fn; for (i = 0; i < n; i++) o[i] = f(s, PV(A, i), PV(B, i)); break; }
        case 3: { double (*f)(bitgen_t *, double, double, double) = (double (*)(bitgen_t *, double, double, double))d->fn; for (i = 0; i < n; i++) o[i] = f(s, PV(A, i), PV(B, i), PV(C, i)); break; }
        case 10: { double (*f)(aug_bitgen_t *) = (double (*)(aug_bitgen_t *))d->fn; for (i = 0; i < n; i++) o[i] = f(L); break; }
        case 11: { double (*f)(aug_bitgen_t *, double) = (double (*)(aug_bitgen_t *, double))d->fn; for (i = 0; i < n; i++) o[i] = f(L, PV(A, i)); break; }
        case 12: { double (*f)(aug_bitgen_t *, double, double) = (double (*)(aug_bitgen_t *, double, double))d->fn; for (i = 0; i < n; i++) o[i] = f(L, PV(A, i), PV(B, i)); break; }
        default: { double (*f)(aug_bitgen_t *, double, double, double) = (double (*)(aug_bitgen_t *, double, double, double))d->fn; for (i = 0; i < n; i++) o[i] = f(L, PV(A, i), PV(B, i), PV(C, i)); break; }
        }
    }
    ok = 1;
done:
    if (A.held) PyBuffer_Release(&A.b);
    if (B.held) PyBuffer_Release(&B.b);
    if (C.held) PyBuffer_Release(&C.b);
    PyBuffer_Release(&ob);
    if (!ok) return NULL;
    Py_RETURN_NONE;
}

/* bounded(out_int64, low, rng, masked, width): out[i] = low + a draw in [0, rng], drawn as NumPy does for
   integers of that width (64, 32, 16, 8, or 1 for booleans). */
static PyObject *Gen_bounded(Gen *g, PyObject *args) {
    PyObject *oo, *lo_o, *rng_o; int masked, width; Py_buffer ob; uint64_t low, rng; int64_t *o; Py_ssize_t n, i; bitgen_t *s = &g->bg;
    if (!PyArg_ParseTuple(args, "OOOii", &oo, &lo_o, &rng_o, &masked, &width)) return NULL;
    if (as_u64(lo_o, &low) < 0 || as_u64(rng_o, &rng) < 0) return NULL;
    if (PyObject_GetBuffer(oo, &ob, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) < 0) return NULL;
    if (ob.itemsize != 8) { PyBuffer_Release(&ob); PyErr_SetString(PyExc_ValueError, "out must be int64"); return NULL; }
    o = (int64_t *)ob.buf; n = ob.len / 8;
    if (width == 64) random_bounded_uint64_fill(s, low, rng, n, masked != 0, (uint64_t *)o);
    else if (width == 32) {
        uint32_t *t = (uint32_t *)PyMem_Malloc((n ? n : 1) * sizeof(uint32_t));
        if (!t) { PyBuffer_Release(&ob); return PyErr_NoMemory(); }
        random_bounded_uint32_fill(s, 0, (uint32_t)rng, n, masked != 0, t);
        for (i = 0; i < n; i++) o[i] = (int64_t)(low + t[i]);
        PyMem_Free(t);
    } else if (width == 16) {
        uint16_t *t = (uint16_t *)PyMem_Malloc((n ? n : 1) * sizeof(uint16_t));
        if (!t) { PyBuffer_Release(&ob); return PyErr_NoMemory(); }
        random_bounded_uint16_fill(s, 0, (uint16_t)rng, n, masked != 0, t);
        for (i = 0; i < n; i++) o[i] = (int64_t)(low + t[i]);
        PyMem_Free(t);
    } else {
        uint8_t *t = (uint8_t *)PyMem_Malloc(n ? n : 1);
        if (!t) { PyBuffer_Release(&ob); return PyErr_NoMemory(); }
        if (width == 8) random_bounded_uint8_fill(s, 0, (uint8_t)rng, n, masked != 0, t);
        else random_bounded_bool_fill(s, 0, (npy_bool)(rng != 0), n, masked != 0, (npy_bool *)t);
        for (i = 0; i < n; i++) o[i] = (int64_t)(low + t[i]);
        PyMem_Free(t);
    }
    PyBuffer_Release(&ob);
    Py_RETURN_NONE;
}
/* bounded_each(out_int64, low_int64, rng_int64, masked): one range per element. */
static PyObject *Gen_bounded_each(Gen *g, PyObject *args) {
    PyObject *oo, *lo_o, *rng_o; int masked; Py_buffer ob, lb, rb; Py_ssize_t n, i; bitgen_t *s = &g->bg;
    if (!PyArg_ParseTuple(args, "OOOi", &oo, &lo_o, &rng_o, &masked)) return NULL;
    if (PyObject_GetBuffer(oo, &ob, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) < 0) return NULL;
    if (PyObject_GetBuffer(lo_o, &lb, PyBUF_C_CONTIGUOUS) < 0) { PyBuffer_Release(&ob); return NULL; }
    if (PyObject_GetBuffer(rng_o, &rb, PyBUF_C_CONTIGUOUS) < 0) { PyBuffer_Release(&ob); PyBuffer_Release(&lb); return NULL; }
    n = ob.len / 8;
    if (ob.itemsize != 8 || lb.len != ob.len || rb.len != ob.len) { PyErr_SetString(PyExc_ValueError, "arrays must be int64 and the same size"); n = -1; }
    for (i = 0; i < n; i++) {
        uint64_t r = ((uint64_t *)rb.buf)[i];
        ((int64_t *)ob.buf)[i] = (int64_t)random_bounded_uint64(s, ((uint64_t *)lb.buf)[i], r, masked ? gen_mask(r) : 0, masked != 0);
    }
    PyBuffer_Release(&ob); PyBuffer_Release(&lb); PyBuffer_Release(&rb);
    if (n < 0) return NULL;
    Py_RETURN_NONE;
}
/* shuffle(idx_int64, first, mode): swap idx[i] with idx[j] for i = n-1 .. first; j from random_interval (mode 0)
   or from the unmasked bounded draw NumPy's Generator uses for index arrays (mode 1). */
static PyObject *Gen_shuffle(Gen *g, PyObject *args) {
    PyObject *oo; Py_ssize_t first, n, i; int mode; Py_buffer ob; int64_t *o; bitgen_t *s = &g->bg;
    if (!PyArg_ParseTuple(args, "Oni", &oo, &first, &mode)) return NULL;
    if (PyObject_GetBuffer(oo, &ob, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) < 0) return NULL;
    if (ob.itemsize != 8) { PyBuffer_Release(&ob); PyErr_SetString(PyExc_ValueError, "index array must be int64"); return NULL; }
    o = (int64_t *)ob.buf; n = ob.len / 8;
    if (first < 1) first = 1;
    for (i = n - 1; i >= first; i--) {
        Py_ssize_t j = (Py_ssize_t)(mode ? random_bounded_uint64(s, 0, (uint64_t)i, 0, 0) : random_interval(s, (uint64_t)i));
        int64_t t = o[i]; o[i] = o[j]; o[j] = t;
    }
    PyBuffer_Release(&ob);
    Py_RETURN_NONE;
}
/* floyd(out_int64, pop, shuffle): distinct values from range(pop), by the method NumPy's Generator.choice uses. */
static PyObject *Gen_floyd(Gen *g, PyObject *args) {
    PyObject *oo; Py_ssize_t pop, size, j; int shuf; Py_buffer ob; int64_t *o; uint64_t set_size, mask, *hs, i, loc; bitgen_t *s = &g->bg;
    if (!PyArg_ParseTuple(args, "Oni", &oo, &pop, &shuf)) return NULL;
    if (PyObject_GetBuffer(oo, &ob, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) < 0) return NULL;
    o = (int64_t *)ob.buf; size = ob.len / 8;
    set_size = (uint64_t)(1.2 * size); mask = gen_mask(set_size); set_size = 1 + mask;
    hs = (uint64_t *)PyMem_Malloc(set_size * sizeof(uint64_t));
    if (!hs) { PyBuffer_Release(&ob); return PyErr_NoMemory(); }
    for (i = 0; i < set_size; i++) hs[i] = (uint64_t)-1;
    for (j = pop - size; j < pop; j++) {
        uint64_t val = random_bounded_uint64(s, 0, (uint64_t)j, 0, 0);
        loc = val & mask;
        while (hs[loc] != (uint64_t)-1 && hs[loc] != val) loc = (loc + 1) & mask;
        if (hs[loc] == (uint64_t)-1) { hs[loc] = val; o[j - pop + size] = (int64_t)val; }
        else {
            loc = (uint64_t)j & mask;
            while (hs[loc] != (uint64_t)-1) loc = (loc + 1) & mask;
            hs[loc] = (uint64_t)j; o[j - pop + size] = (int64_t)j;
        }
    }
    PyMem_Free(hs);
    if (shuf) for (j = size - 1; j >= 1; j--) { Py_ssize_t q = (Py_ssize_t)random_bounded_uint64(s, 0, (uint64_t)j, 0, 0); int64_t t = o[j]; o[j] = o[q]; o[q] = t; }
    PyBuffer_Release(&ob);
    Py_RETURN_NONE;
}
/* multinomial(out_int64 [rows*d], n_trials (int or int64 array of rows), pvals float64 [d or rows*d]) */
static PyObject *Gen_multinomial(Gen *g, PyObject *args) {
    PyObject *oo, *no, *po; Py_buffer ob, pb, nb; Py_ssize_t d, rows, r; int nheld = 0; int64_t nfix = 0;
    if (!PyArg_ParseTuple(args, "OOOn", &oo, &no, &po, &d)) return NULL;
    if (PyObject_GetBuffer(oo, &ob, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) < 0) return NULL;
    if (PyObject_GetBuffer(po, &pb, PyBUF_C_CONTIGUOUS) < 0) { PyBuffer_Release(&ob); return NULL; }
    if (PyLong_Check(no)) nfix = PyLong_AsLongLong(no);
    else { if (PyObject_GetBuffer(no, &nb, PyBUF_C_CONTIGUOUS) < 0) { PyBuffer_Release(&ob); PyBuffer_Release(&pb); return NULL; } nheld = 1; }
    rows = d > 0 ? ob.len / 8 / d : 0;
    memset(ob.buf, 0, ob.len);
    for (r = 0; r < rows; r++) {
        double *pix = (double *)pb.buf + (pb.len == ob.len ? r * d : 0);
        random_multinomial(&g->bg, nheld ? ((int64_t *)nb.buf)[r] : nfix, (int64_t *)ob.buf + r * d, pix, d, &g->binom);
    }
    if (nheld) PyBuffer_Release(&nb);
    PyBuffer_Release(&ob); PyBuffer_Release(&pb);
    Py_RETURN_NONE;
}
static PyObject *Gen_interval(Gen *g, PyObject *arg) {
    uint64_t m;
    if (as_u64(arg, &m) < 0) return NULL;
    return PyLong_FromUnsignedLongLong(random_interval(&g->bg, m));
}
static PyObject *Gen_bytes(Gen *g, PyObject *arg) {
    Py_ssize_t n = PyNumber_AsSsize_t(arg, PyExc_OverflowError), i; PyObject *r; unsigned char *p;
    if (n < 0) { if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "length must be non-negative"); return NULL; }
    r = PyBytes_FromStringAndSize(NULL, n);
    if (!r) return NULL;
    p = (unsigned char *)PyBytes_AS_STRING(r);
    for (i = 0; i < n; i += 4) {
        uint32_t v = g->bg.next_uint32(g->bg.state); Py_ssize_t j;
        for (j = 0; j < 4 && i + j < n; j++) p[i + j] = (unsigned char)(v >> (8 * j));
    }
    return r;
}
static PyObject *Gen_next64(Gen *g, PyObject *noargs) { return PyLong_FromUnsignedLongLong(g->bg.next_uint64(g->bg.state)); }
static PyObject *Gen_next32(Gen *g, PyObject *noargs) { return PyLong_FromUnsignedLong(g->bg.next_uint32(g->bg.state)); }
static PyObject *Gen_nextd(Gen *g, PyObject *noargs) { return PyFloat_FromDouble(g->bg.next_double(g->bg.state)); }
static PyObject *Gen_gaussd(Gen *g, PyObject *noargs) { return PyFloat_FromDouble(legacy_gauss(&g->aug)); }

static PyMethodDef Gen_methods[] = {
    {"words", (PyCFunction)Gen_words, METH_NOARGS, "The raw state as a list of integers."},
    {"set_words", (PyCFunction)Gen_set_words, METH_O, "Restore a state given by words()."},
    {"gauss", (PyCFunction)Gen_gauss, METH_NOARGS, "(has_gauss, gauss) of the legacy normal draw."},
    {"set_gauss", (PyCFunction)Gen_set_gauss, METH_VARARGS, "Set (has_gauss, gauss)."},
    {"mt_seed", (PyCFunction)Gen_mt_seed, METH_O, "Seed MT19937 from one 32-bit integer."},
    {"mt_array", (PyCFunction)Gen_mt_array, METH_O, "Seed MT19937 from a sequence of 32-bit integers."},
    {"draw", (PyCFunction)Gen_draw, METH_VARARGS, "draw(name, out, a, b, c): fill out with draws."},
    {"bounded", (PyCFunction)Gen_bounded, METH_VARARGS, "bounded(out, low, rng, masked, width)."},
    {"bounded_each", (PyCFunction)Gen_bounded_each, METH_VARARGS, "bounded_each(out, low, rng, masked)."},
    {"shuffle", (PyCFunction)Gen_shuffle, METH_VARARGS, "shuffle(idx, first, mode)."},
    {"floyd", (PyCFunction)Gen_floyd, METH_VARARGS, "floyd(out, pop, shuffle)."},
    {"multinomial", (PyCFunction)Gen_multinomial, METH_VARARGS, "multinomial(out, n, pvals, d)."},
    {"interval", (PyCFunction)Gen_interval, METH_O, "One integer in [0, max]."},
    {"bytes", (PyCFunction)Gen_bytes, METH_O, "Random bytes."},
    {"next64", (PyCFunction)Gen_next64, METH_NOARGS, "Next 64 bits."},
    {"next32", (PyCFunction)Gen_next32, METH_NOARGS, "Next 32 bits."},
    {"next_double", (PyCFunction)Gen_nextd, METH_NOARGS, "Next double in [0, 1)."},
    {"legacy_gauss", (PyCFunction)Gen_gaussd, METH_NOARGS, "Next legacy standard normal."},
    {NULL, NULL, 0, NULL}};

static PyTypeObject GenType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "_vp_rng.Gen", .tp_basicsize = sizeof(Gen), .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_doc = "A bit generator with NumPy's distributions.", .tp_methods = Gen_methods, .tp_new = Gen_new,
};
static PyModuleDef rngmodule = { PyModuleDef_HEAD_INIT, "_vp_rng", "vectorphile random numbers (NumPy-identical streams).", -1, NULL };
PyMODINIT_FUNC PyInit__vp_rng(void) {
    PyObject *m;
    if (PyType_Ready(&GenType) < 0) return NULL;
    m = PyModule_Create(&rngmodule);
    if (!m) return NULL;
    Py_INCREF(&GenType);
    if (PyModule_AddObject(m, "Gen", (PyObject *)&GenType) < 0) { Py_DECREF(&GenType); Py_DECREF(m); return NULL; }
    return m;
}
