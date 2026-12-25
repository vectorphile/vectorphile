/*
 * vp_types.h - arithmetic, comparisons, casts, functions, reductions and masks for every element type.
 *
 * Python picks the common type of an operation (PyTorch's promotion rules) and casts; the kernels here then see
 * operands of one type. Types are array.array codes; '?' is a bool, kept as a byte that is 0 or 1. Integers wrap.
 */
#ifndef VP_TYPES_H
#define VP_TYPES_H
#include <math.h>

#define VTY_INTS(X) X(b, int8_t, uint32_t) X(h, int16_t, uint32_t) X(i, int32_t, uint32_t) X(q, int64_t, uint64_t) \
                    X(B, uint8_t, uint32_t) X(H, uint16_t, uint32_t) X(I, uint32_t, uint32_t) X(Q, uint64_t, uint64_t)
#define VTY_FLOATS(X) X(f, float, float) X(d, double, double)
#define VTY_ALL(X) VTY_FLOATS(X) VTY_INTS(X)
#define VTY_C(K) (#K[0])
#define VTY_CHUNK 32768

static int vty_size(int c) {
    if (c == '?') return 1;
#define X(K, T, U) if (c == VTY_C(K)) return (int)sizeof(T);
    VTY_ALL(X)
#undef X
    return 0;
}
static int vty_code(int c) { return c == 'l' ? (sizeof(long) == 8 ? 'q' : 'i') : c == 'L' ? (sizeof(long) == 8 ? 'Q' : 'I') : c; }

/* ── one row: o = a op b, strides in elements ─────────────────────────────────────────────────── */
enum { VT_ADD, VT_SUB, VT_MUL, VT_DIV, VT_FDIV, VT_MOD, VT_FMOD, VT_POW, VT_MAX, VT_MIN, VT_AND, VT_OR, VT_XOR, VT_SHL, VT_SHR, VT_ATAN2, VT_HYPOT,
       VT_EQ = 20, VT_NE, VT_LT, VT_LE, VT_GT, VT_GE };
#define VTY_LOOP(T, R, E) { R *o = (R*)oo; \
    if (sa == 1 && sb == 1) for (i = 0; i < n; i++) { const T x = a[i], y = b[i]; o[i] = (R)(E); } \
    else if (sa == 1 && sb == 0) { const T y = *b; for (i = 0; i < n; i++) { const T x = a[i]; o[i] = (R)(E); } } \
    else if (sa == 0 && sb == 1) { const T x = *a; for (i = 0; i < n; i++) { const T y = b[i]; o[i] = (R)(E); } } \
    else for (i = 0; i < n; i++) { const T x = a[i*sa], y = b[i*sb]; o[i] = (R)(E); } return; }
#define VTY_COMPARE(T) case VT_EQ: VTY_LOOP(T, uint8_t, x == y) case VT_NE: VTY_LOOP(T, uint8_t, x != y) case VT_LT: VTY_LOOP(T, uint8_t, x < y) \
    case VT_LE: VTY_LOOP(T, uint8_t, x <= y) case VT_GT: VTY_LOOP(T, uint8_t, x > y) case VT_GE: VTY_LOOP(T, uint8_t, x >= y)

static double vty_mod_d(double x, double y) { double r = fmod(x, y); return r != 0 && (r < 0) != (y < 0) ? r + y : r; }
static double vty_fdiv_d(double x, double y) {
    double r, d, f; if (y == 0) return x / y;
    r = fmod(x, y); d = (x - r) / y; if (r != 0 && (y < 0) != (r < 0)) d -= 1;
    if (d == 0) return copysign(0.0, x / y);
    f = floor(d); return d - f > 0.5 ? f + 1 : f;
}
static float vty_mod_f(float x, float y) { float r = fmodf(x, y); return r != 0 && (r < 0) != (y < 0) ? r + y : r; }
static float vty_fdiv_f(float x, float y) {
    float r, d, f; if (y == 0) return x / y;
    r = fmodf(x, y); d = (x - r) / y; if (r != 0 && (y < 0) != (r < 0)) d -= 1;
    if (d == 0) return copysignf(0.0f, x / y);
    f = floorf(d); return d - f > 0.5f ? f + 1 : f;
}
#define VTY_FROW(K, T, S) \
static void vty_row_##K(int op, const void *aa, ptrdiff_t sa, const void *bb, ptrdiff_t sb, void *oo, ptrdiff_t n) { \
    const T *a = (const T*)aa, *b = (const T*)bb; ptrdiff_t i; \
    switch (op) { \
    case VT_ADD: VTY_LOOP(T, T, x + y) case VT_SUB: VTY_LOOP(T, T, x - y) case VT_MUL: VTY_LOOP(T, T, x * y) case VT_DIV: VTY_LOOP(T, T, x / y) \
    case VT_FDIV: VTY_LOOP(T, T, vty_fdiv_##K(x, y)) case VT_MOD: VTY_LOOP(T, T, vty_mod_##K(x, y)) case VT_FMOD: VTY_LOOP(T, T, fmod##S(x, y)) \
    case VT_POW: VTY_LOOP(T, T, pow##S(x, y)) case VT_ATAN2: VTY_LOOP(T, T, atan2##S(x, y)) case VT_HYPOT: VTY_LOOP(T, T, hypot##S(x, y)) \
    case VT_MAX: VTY_LOOP(T, T, x > y || x != x ? x : y) case VT_MIN: VTY_LOOP(T, T, x < y || x != x ? x : y) \
    VTY_COMPARE(T) } }
VTY_FROW(f, float, f)
VTY_FROW(d, double, )
#define VTY_NEG(T) ((T)-1 < (T)0)                                      /* a signed type; there x / -1 may overflow */
#define VTY_IROW(K, T, U) \
static T vty_q_##K(T x, T y) { T q; if (VTY_NEG(T) && y == (T)-1) return (T)((U)0 - (U)x); q = (T)(x / y); return VTY_NEG(T) && x % y != 0 && ((x < 0) != (y < 0)) ? (T)(q - 1) : q; } \
static T vty_m_##K(T x, T y) { T r; if (VTY_NEG(T) && y == (T)-1) return 0; r = (T)(x % y); return VTY_NEG(T) && r != 0 && ((r < 0) != (y < 0)) ? (T)(r + y) : r; } \
static T vty_r_##K(T x, T y) { return VTY_NEG(T) && y == (T)-1 ? 0 : (T)(x % y); } \
static T vty_p_##K(T x, T y) { U r = 1, b = (U)x; if (VTY_NEG(T) && y < 0) return (T)(x == 1 ? 1 : x == (T)-1 ? (y & 1 ? -1 : 1) : 0); \
    for (; y; y = (T)(y >> 1)) { if (y & 1) r *= b; b *= b; } return (T)r; } \
static void vty_row_##K(int op, const void *aa, ptrdiff_t sa, const void *bb, ptrdiff_t sb, void *oo, ptrdiff_t n) { \
    const T *a = (const T*)aa, *b = (const T*)bb; ptrdiff_t i; const int w = (int)sizeof(T) * 8; \
    switch (op) { \
    case VT_ADD: VTY_LOOP(T, T, (U)x + (U)y) case VT_SUB: VTY_LOOP(T, T, (U)x - (U)y) case VT_MUL: VTY_LOOP(T, T, (U)x * (U)y) \
    case VT_FDIV: VTY_LOOP(T, T, vty_q_##K(x, y)) case VT_MOD: VTY_LOOP(T, T, vty_m_##K(x, y)) case VT_FMOD: VTY_LOOP(T, T, vty_r_##K(x, y)) \
    case VT_POW: VTY_LOOP(T, T, vty_p_##K(x, y)) case VT_MAX: VTY_LOOP(T, T, x > y ? x : y) case VT_MIN: VTY_LOOP(T, T, x < y ? x : y) \
    case VT_AND: VTY_LOOP(T, T, x & y) case VT_OR: VTY_LOOP(T, T, x | y) case VT_XOR: VTY_LOOP(T, T, x ^ y) \
    case VT_SHL: VTY_LOOP(T, T, y < 0 || y >= w ? 0 : (U)x << y) case VT_SHR: VTY_LOOP(T, T, y < 0 || y >= w ? (x < 0 ? -1 : 0) : x >> y) \
    VTY_COMPARE(T) } }
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable: 4018 4146 4244 4245 4310 4389 4804 4805)
#endif
VTY_INTS(VTY_IROW)

/* ── comparisons of 4 and 8 byte types: 32 results at a time. A single operand is spread over a block that is not advanced ── */
#define VTY_PAIR(x, y) _mm256_permute4x64_epi64(_mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(x), _mm256_castsi256_ps(y), 0x88)), 0xD8)
#define VTC_f(P, k) _mm256_castps_si256(_mm256_cmp_ps(_mm256_loadu_ps(a + 8*(k)), _mm256_loadu_ps(b + 8*(k)), P))
#define VTC_d1(P, k) _mm256_castpd_si256(_mm256_cmp_pd(_mm256_loadu_pd(a + 4*(k)), _mm256_loadu_pd(b + 4*(k)), P))
#define VTC_d(P, k) VTY_PAIR(VTC_d1(P, 2*(k)), VTC_d1(P, 2*(k) + 1))
#define VTC_I(p) _mm256_loadu_si256((const __m256i*)(p))
#define VTC_i(P, k) _mm256_##P##_epi32(VTC_I(a + 8*(k)), VTC_I(b + 8*(k)))
#define VTC_q1(P, k) _mm256_##P##_epi64(VTC_I(a + 4*(k)), VTC_I(b + 4*(k)))
#define VTC_q(P, k) VTY_PAIR(VTC_q1(P, 2*(k)), VTC_q1(P, 2*(k) + 1))
#define VTC_RUN(K, P) for (; n >= 32; n -= 32, a += sa, b += sb, o += 32) { \
    const __m256i v = _mm256_packs_epi16(_mm256_packs_epi32(VTC_##K(P, 0), VTC_##K(P, 1)), _mm256_packs_epi32(VTC_##K(P, 2), VTC_##K(P, 3))); \
    _mm256_storeu_si256((__m256i*)o, _mm256_and_si256(_mm256_xor_si256(_mm256_permutevar8x32_epi32(v, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7)), flip), one)); } break;
#define VTC_HEAD(T, K) \
static void vty_cmp_##K(int op, const void *aa, ptrdiff_t sa, const void *bb, ptrdiff_t sb, void *oo, ptrdiff_t n) { \
    const T *a = (const T*)aa, *b = (const T*)bb; uint8_t *o = (uint8_t*)oo; T ta[32], tb[32]; const __m256i one = _mm256_set1_epi8(1); __m256i flip = _mm256_setzero_si256(); int i; \
    if (op < VT_EQ || n < 32 || (sa & ~1) || (sb & ~1)) { vty_row_##K(op, aa, sa, bb, sb, oo, n); return; } \
    if (!sa) { for (i = 0; i < 32; i++) ta[i] = *a; a = ta; } \
    if (!sb) { for (i = 0; i < 32; i++) tb[i] = *b; b = tb; } \
    sa *= 32; sb *= 32;
#define VTC_TAIL(K) if (n) vty_row_##K(op, a, sa / 32, b, sb / 32, o, n); }
#define VTC_FLOAT(T, K) VTC_HEAD(T, K) switch (op) { case VT_EQ: VTC_RUN(K, _CMP_EQ_OQ) case VT_NE: VTC_RUN(K, _CMP_NEQ_UQ) case VT_LT: VTC_RUN(K, _CMP_LT_OQ) \
    case VT_LE: VTC_RUN(K, _CMP_LE_OQ) case VT_GT: VTC_RUN(K, _CMP_GT_OQ) default: VTC_RUN(K, _CMP_GE_OQ) } VTC_TAIL(K)
/* integers have only == and >: x < y is y > x, and the others are the opposites */
#define VTC_INT(T, K) VTC_HEAD(T, K) if (op == VT_LT || op == VT_GE) { const T *c = a; const ptrdiff_t sc = sa; a = b; b = c; sa = sb; sb = sc; op = op == VT_LT ? VT_GT : VT_LE; } \
    if (op == VT_NE || op == VT_LE) flip = _mm256_set1_epi8(-1); \
    if (op == VT_EQ || op == VT_NE) switch (0) { default: VTC_RUN(K, cmpeq) } else switch (0) { default: VTC_RUN(K, cmpgt) } VTC_TAIL(K)
VTC_FLOAT(float, f) VTC_FLOAT(double, d) VTC_INT(int32_t, i) VTC_INT(int64_t, q)

typedef void (*vty_rowfn)(int, const void*, ptrdiff_t, const void*, ptrdiff_t, void*, ptrdiff_t);
static vty_rowfn vty_row(int c) {
    switch (c) { case '?': return vty_row_B; case 'f': return vty_cmp_f; case 'd': return vty_cmp_d; case 'i': return vty_cmp_i; case 'q': return vty_cmp_q; }
#define X(K, T, U) if (c == VTY_C(K)) return vty_row_##K;
    VTY_ALL(X)
#undef X
    return NULL;
}

/* ── broadcasting: axes are merged first; tasks are pieces of the outer axes ────────────────────── */
static struct { const char *a, *b; char *o; Py_ssize_t n[33], sa[33], sb[33], split, outer; int nd, op, sz, so; vty_rowfn f; } vty;
#define VTY_INTO(T, K) \
static int vty_into_##K(int op, T *a, const T *b, Py_ssize_t sb, Py_ssize_t n) { \
    Py_ssize_t i; const T y = *b; if (b > a - n && b < a + n && sb) return 0; \
    switch (op) { \
    case VT_ADD: if (sb) for (i = 0; i < n; i++) a[i] += b[i]; else for (i = 0; i < n; i++) a[i] += y; return 1; \
    case VT_SUB: if (sb) for (i = 0; i < n; i++) a[i] -= b[i]; else for (i = 0; i < n; i++) a[i] -= y; return 1; \
    case VT_MUL: if (sb) for (i = 0; i < n; i++) a[i] *= b[i]; else for (i = 0; i < n; i++) a[i] *= y; return 1; \
    case VT_DIV: if (sb) for (i = 0; i < n; i++) a[i] /= b[i]; else for (i = 0; i < n; i++) a[i] /= y; return 1; } \
    return 0; }
VTY_INTO(float, f) VTY_INTO(double, d)
static void vty_line(const char *a, Py_ssize_t sa, const char *b, Py_ssize_t sb, char *o, Py_ssize_t n) {
    if ((o == a && sa == 1) || (o == b && sb == 1)) {                      /* in place: compilers vectorise loops only when the result goes elsewhere */
        double t[512]; const Py_ssize_t m = (Py_ssize_t)sizeof(t) / vty.so;
        if (o == a && n > 0 && (sb == 1 || sb == 0) && (vty.f == vty_cmp_f ? vty_into_f(vty.op, (float*)o, (const float*)b, sb, n) : vty.f == vty_cmp_d && vty_into_d(vty.op, (double*)o, (const double*)b, sb, n))) return;
        for (; n > 0; n -= m, a += m*sa*vty.sz, b += m*sb*vty.sz, o += m*vty.so) { const Py_ssize_t k = n < m ? n : m; vty.f(vty.op, a, sa, b, sb, t, k); memcpy(o, t, k*vty.so); }
    } else vty.f(vty.op, a, sa, b, sb, o, n);
}
static void vty_task(Py_ssize_t t) {
    int d, nd = vty.nd - 1; Py_ssize_t n = vty.n[nd], ix[33], s = t * vty.split, e = s + vty.split, r, q, x = 0, y = 0, z = vty.sz;
    if (!nd) { if (e > n) e = n; vty_line(vty.a + s*vty.sa[0]*z, vty.sa[0], vty.b + s*vty.sb[0]*z, vty.sb[0], vty.o + s*vty.so, e - s); return; }
    if (e > vty.outer) e = vty.outer;
    for (q = s, d = nd - 1; d >= 0; d--) { ix[d] = q % vty.n[d]; q /= vty.n[d]; x += ix[d]*vty.sa[d]; y += ix[d]*vty.sb[d]; }
    for (r = s; r < e; r++) {
        vty_line(vty.a + x*z, vty.sa[nd], vty.b + y*z, vty.sb[nd], vty.o + r*n*vty.so, n);
        for (d = nd - 1; d >= 0; d--) { x += vty.sa[d]; y += vty.sb[d]; if (++ix[d] < vty.n[d]) break; x -= ix[d]*vty.sa[d]; y -= ix[d]*vty.sb[d]; ix[d] = 0; }
    }
}
/* o = a op b over the shape n[nd]; strides in elements, none negative. Comparisons write bytes. 0 with an error set when an integer is divided by zero */
static int vty_binary(int op, int c, const char *a, const Py_ssize_t *sa, const char *b, const Py_ssize_t *sb, char *o, int nd, const Py_ssize_t *n) {
    int i, j = 0, ok = 1; Py_ssize_t total = 1, eb = 1, k; const int isf = c == 'f' || c == 'd'; double w;
    for (i = 0; i < nd; i++) {
        total *= n[i]; if (n[i] == 1) continue;
        eb += (n[i]-1)*sb[i];
        if (j && vty.sa[j-1] == n[i]*sa[i] && vty.sb[j-1] == n[i]*sb[i]) { vty.n[j-1] *= n[i]; vty.sa[j-1] = sa[i]; vty.sb[j-1] = sb[i]; }
        else { vty.n[j] = n[i]; vty.sa[j] = sa[i]; vty.sb[j] = sb[i]; j++; }
    }
    if (!total) return 1;
    if (!j) { vty.n[0] = 1; vty.sa[0] = vty.sb[0] = 0; j = 1; }
    vty.sz = vty_size(c); vty.so = op >= VT_EQ ? 1 : vty.sz; vty.f = vty_row(c); vty.op = op; vty.nd = j; vty.outer = total / vty.n[j-1]; vty.a = a; vty.b = b; vty.o = o;
    if (!isf && op >= VT_FDIV && op <= VT_FMOD) {
#define X(K, T, U) if (c == VTY_C(K) || (VTY_C(K) == 'B' && c == '?')) for (k = 0; k < eb && ok; k++) ok = ((const T*)b)[k] != 0;
        VTY_INTS(X)
#undef X
        if (!ok) { PyErr_SetString(PyExc_ZeroDivisionError, "integer division or modulo by zero"); return 0; }
    }
    w = (double)total * (op == VT_POW || op == VT_ATAN2 || op == VT_HYPOT || (op >= VT_FDIV && op <= VT_FMOD) ? 4 : 0.25);
    vty.split = j == 1 ? VTY_CHUNK : VTY_CHUNK / vty.n[j-1] + 1; k = j == 1 ? total : vty.outer;
    vpc_run(vty_task, (k + vty.split - 1) / vty.split, w);
    return 1;
}
static int vty_op_ok(int op, int c) { const int isf = c == 'f' || c == 'd'; return vty_size(c) && op >= 0 && op <= VT_GE && (op <= VT_HYPOT || op >= VT_EQ) && !(isf ? op >= VT_AND && op <= VT_SHR : op == VT_DIV || op == VT_ATAN2 || op == VT_HYPOT); }

/* ── casts. Floats go to small integers through int64, which wraps like NumPy and PyTorch do on x86 ── */
static struct { const char *a, *b; const uint8_t *m; char *o; Py_ssize_t n; int c, t, sz; double p, q; int op, grad; } vtu;
#define VTY_TO(T, V) { const T *a = (const T*)vtu.a; for (i = s; i < e; i++) o[i] = V; return; }
#define VTY_CAST(K2, T2, U2) \
static void vty_cast_##K2(Py_ssize_t t) { Py_ssize_t i, s = t * VTY_CHUNK, e = s + VTY_CHUNK < vtu.n ? s + VTY_CHUNK : vtu.n; T2 *o = (T2*)vtu.o; const char f = #K2[0]; \
    switch (vtu.c) { \
    case 'f': if (f == 'd' || f == 'f' || f == 'i') VTY_TO(float, (T2)a[i]) VTY_TO(float, (T2)(int64_t)a[i]) \
    case 'd': if (f == 'd' || f == 'f' || f == 'i') VTY_TO(double, (T2)a[i]) VTY_TO(double, (T2)(int64_t)a[i]) \
    case 'b': VTY_TO(int8_t, (T2)a[i]) case 'h': VTY_TO(int16_t, (T2)a[i]) case 'i': VTY_TO(int32_t, (T2)a[i]) case 'q': VTY_TO(int64_t, (T2)a[i]) \
    case '?': case 'B': VTY_TO(uint8_t, (T2)a[i]) case 'H': VTY_TO(uint16_t, (T2)a[i]) case 'I': VTY_TO(uint32_t, (T2)a[i]) default: VTY_TO(uint64_t, (T2)a[i]) } }
VTY_ALL(VTY_CAST)
static void vty_cast_bool(Py_ssize_t t) {
    Py_ssize_t i, s = t * VTY_CHUNK, e = s + VTY_CHUNK < vtu.n ? s + VTY_CHUNK : vtu.n; uint8_t *o = (uint8_t*)vtu.o;
#define X(K, T, U) if (vtu.c == VTY_C(K) || (VTY_C(K) == 'B' && vtu.c == '?')) VTY_TO(T, a[i] != 0)
    VTY_ALL(X)
#undef X
}
static void vty_convert(const void *a, int c, void *o, int t, Py_ssize_t n) {          /* n elements of type c become type t */
    vpc_task f = vty_cast_bool;
#define X(K, T, U) if (t == VTY_C(K)) f = vty_cast_##K;
    VTY_ALL(X)
#undef X
    if (c == t || (t == 'B' && c == '?')) { memcpy(o, a, n * vty_size(c)); return; }
    vtu.a = (const char*)a; vtu.o = (char*)o; vtu.c = c; vtu.n = n;
    vpc_run(f, (n + VTY_CHUNK - 1) / VTY_CHUNK, 0.25 * (double)n);
}
static PyObject* py_vty_cast(PyObject *self, PyObject *args) {             /* cast(src, type, dst, type) */
    PyObject *so, *dobj; Py_buffer a, b; int c, t; (void)self;
    if (!PyArg_ParseTuple(args, "OCOC", &so, &c, &dobj, &t)) return NULL;
    c = vty_code(c); t = vty_code(t);
    if (!vty_size(c) || !vty_size(t)) { PyErr_SetString(PyExc_TypeError, "cast: unsupported type"); return NULL; }
    if (PyObject_GetBuffer(dobj, &b, PyBUF_WRITABLE) < 0) return NULL;
    if (!vpr_get(so, &a, 0, b.len / vty_size(t) * vty_size(c))) { PyBuffer_Release(&b); return NULL; }
    vty_convert(a.buf, c, b.buf, t, b.len / vty_size(t));
    PyBuffer_Release(&a); PyBuffer_Release(&b); Py_RETURN_NONE;
}

/* ── functions of one variable in double precision, with derivatives; names and parameters as in vpo_table ── */
#define T_SIG(v) (1.0 / (1.0 + exp(-(v))))
static double t_sp(double v) { return v > 0 ? v + log1p(exp(-v)) : log1p(exp(v)); }
static double t_sech2(double v) { double c = 1.0 / cosh(v); return v != v ? v : c * c; }
static double t_sign(double v) { return v != v ? v : (double)((v > 0) - (v < 0)); }
static double t_pdf(double v) { return 0.3989422804014326779 * exp(-0.5 * v * v); }
static double t_cdf(double v) { return 0.5 * erfc(-v * 0.70710678118654752440); }
#define T_K 0.79788456080286535588
static double t_gt(double v) { return isinf(v) ? (v > 0 ? v : 0.0) : 0.5 * v * (1.0 + tanh(T_K * (v + 0.044715 * v * v * v))); }
static double t_gtg(double v) { double u; if (fabs(v) > 1e100) return v > 0; u = T_K * (v + 0.044715 * v * v * v);
    return 0.5 * (1.0 + tanh(u)) + 0.5 * v * t_sech2(u) * T_K * (1.0 + 0.134145 * v * v); }
#define T_SA 1.6732632423543772848
#define T_SS 1.0507009873554804934
#define VTY_FUNCS(X) \
    X(relu, v > 0 || v != v ? v : 0.0, v > 0) X(abs, fabs(v), t_sign(v)) X(neg, -v, -1.0) X(square, v * v, 2.0 * v) X(recip, 1.0 / v, -1.0 / (v * v)) \
    X(sqrt, sqrt(v), 0.5 / sqrt(v)) X(rsqrt, 1.0 / sqrt(v), -0.5 / (v * sqrt(v))) X(cbrt, cbrt(v), 1.0 / (3.0 * cbrt(v) * cbrt(v))) \
    X(sign, t_sign(v), 0.0) X(floor, floor(v), 0.0) X(ceil, ceil(v), 0.0) X(round, nearbyint(v), 0.0) X(trunc, trunc(v), 0.0) \
    X(exp, exp(v), exp(v)) X(exp2, exp2(v), 0.69314718055994530942 * exp2(v)) X(expm1, expm1(v), exp(v)) \
    X(log, log(v), 1.0 / v) X(log2, log2(v), 1.4426950408889634074 / v) X(log10, log10(v), 0.43429448190325182765 / v) X(log1p, log1p(v), 1.0 / (1.0 + v)) \
    X(sin, sin(v), cos(v)) X(cos, cos(v), -sin(v)) X(tan, tan(v), 1.0 + tan(v) * tan(v)) \
    X(asin, asin(v), 1.0 / sqrt(1.0 - v * v)) X(acos, acos(v), -1.0 / sqrt(1.0 - v * v)) X(atan, atan(v), 1.0 / (1.0 + v * v)) \
    X(sinh, sinh(v), cosh(v)) X(cosh, cosh(v), sinh(v)) X(tanh, tanh(v), t_sech2(v)) \
    X(asinh, asinh(v), 1.0 / hypot(1.0, v)) X(acosh, acosh(v), 1.0 / sqrt(v * v - 1.0)) X(atanh, atanh(v), 1.0 / (1.0 - v * v)) \
    X(erf, erf(v), 1.12837916709551257390 * exp(-v * v)) X(erfc, erfc(v), -1.12837916709551257390 * exp(-v * v)) \
    X(sigmoid, T_SIG(v), T_SIG(v) * T_SIG(-v)) \
    X(silu, isinf(v) && v < 0 ? -0.0 : v * T_SIG(v), isinf(v) ? (double)(v > 0) : T_SIG(v) * (1.0 + v * T_SIG(-v))) \
    X(gelu, isinf(v) && v < 0 ? -0.0 : v * t_cdf(v), t_cdf(v) + (isinf(v) ? 0.0 : v * t_pdf(v))) X(gelu_tanh, t_gt(v), t_gtg(v)) \
    X(mish, isinf(v) && v < 0 ? -0.0 : v * tanh(t_sp(v)), isinf(v) ? (double)(v > 0) : tanh(t_sp(v)) + v * t_sech2(t_sp(v)) * T_SIG(v)) \
    X(selu, v > 0 ? T_SS * v : T_SS * T_SA * expm1(v), v > 0 ? T_SS : T_SS * T_SA * exp(v)) \
    X(hardsigmoid, v != v ? v : v <= -3 ? 0.0 : v >= 3 ? 1.0 : v / 6.0 + 0.5, v > -3 && v < 3 ? 1.0 / 6.0 : 0.0) \
    X(hardswish, v >= 3 ? v : v <= -3 ? -0.0 : v * (v + 3.0) / 6.0, v <= -3 ? 0.0 : v >= 3 ? 1.0 : v / 3.0 + 0.5) \
    X(leaky_relu, v > 0 ? v : p * v, v > 0 ? 1.0 : p) X(elu, v > 0 ? v : p * expm1(v), v > 0 ? 1.0 : p * exp(v)) \
    X(celu, v > 0 ? v : p * expm1(v / p), v > 0 ? 1.0 : exp(v / p)) \
    X(clamp, v < p ? p : v > q ? q : v, v >= p && v <= q) X(hardtanh, v < p ? p : v > q ? q : v, v > p && v < q) X(threshold, v <= p ? q : v, v > p) \
    X(softshrink, v > p ? v - p : v < -p ? v + p : v * 0.0, v > p || v < -p) X(hardshrink, v > p || v < -p || v != v ? v : 0.0, v > p || v < -p) \
    X(softsign, v / (1.0 + fabs(v)), 1.0 / ((1.0 + fabs(v)) * (1.0 + fabs(v)))) X(tanhshrink, v - tanh(v), tanh(v) * tanh(v)) \
    X(logsigmoid, -t_sp(-v), T_SIG(-v)) X(softplus, v * p > q ? v : t_sp(v * p) / p, v * p > q ? 1.0 : T_SIG(v * p)) \
    X(pow, pow(v, p), p == 0 ? 0.0 : p * pow(v, p - 1.0)) X(sigmoid_y, v * (1.0 - v), v * (1.0 - v)) X(tanh_y, 1.0 - v * v, 1.0 - v * v)
#define X(N, F, D) VTYU_##N,
enum { VTY_FUNCS(X) VTYU_COUNT };
#undef X
static const char *const vty_fname[] = {
#define X(N, F, D) #N,
    VTY_FUNCS(X)
#undef X
};
static void vty_fn_task(Py_ssize_t t) {
    Py_ssize_t i, s = t * 4096, e = s + 4096 < vtu.n ? s + 4096 : vtu.n; const double *x = (const double*)vtu.a, *g = (const double*)vtu.b; double *o = (double*)vtu.o; const double p = vtu.p, q = vtu.q; (void)q;
    if (!vtu.grad) switch (vtu.op) {
#define X(N, F, D) case VTYU_##N: for (i = s; i < e; i++) { const double v = x[i]; o[i] = (F); } break;
    VTY_FUNCS(X)
#undef X
    } else switch (vtu.op) {
#define X(N, F, D) case VTYU_##N: for (i = s; i < e; i++) { const double v = x[i]; o[i] = g[i] == 0 ? 0.0 : g[i] * (double)(D); } break;
    VTY_FUNCS(X)
#undef X
    }
}
/* functions that keep integers integer */
static void vty_int_task(Py_ssize_t t) {
    Py_ssize_t i, s = t * VTY_CHUNK, e = s + VTY_CHUNK < vtu.n ? s + VTY_CHUNK : vtu.n; const int64_t p = (int64_t)vtu.p, q = (int64_t)vtu.q;
#define L(E) for (i = s; i < e; i++) { const T v = x[i]; o[i] = (T)(E); } break;
#define X(K, TT, U) if (vtu.c == VTY_C(K)) { typedef TT T; const T *x = (const T*)vtu.a; T *o = (T*)vtu.o; switch (vtu.op) { \
        case VTYU_relu: L(v > 0 ? v : 0) case VTYU_abs: L(v < 0 ? (U)0 - (U)v : (U)v) case VTYU_neg: L((U)0 - (U)v) case VTYU_square: L((U)v * (U)v) \
        case VTYU_sign: L((v > 0) - (v < 0)) case VTYU_clamp: case VTYU_hardtanh: L((int64_t)v < p ? p : (int64_t)v > q ? q : (int64_t)v) \
        case VTYU_threshold: L((int64_t)v <= p ? q : (int64_t)v) default: L(v) } }
    VTY_INTS(X)
#undef X
#undef L
}
static PyObject* py_vty_func_id(PyObject *self, PyObject *arg) {
    int i; const char *s = PyUnicode_AsUTF8(arg); (void)self; if (!s) return NULL;
    for (i = 0; i < VTYU_COUNT; i++) if (!strcmp(s, vty_fname[i])) return PyLong_FromLong(i);
    return PyLong_FromLong(-1);
}
/* o = f(x), or g * f'(x), for a function of VTY_FUNCS in any type (gradients: floats) */
static int vty_fast[VTYU_COUNT];                                           /* its row in vpo_table + 1, for float */
static void vty_apply(int op, int c, const void *x, const void *g, void *o, Py_ssize_t n, double p, double q) {
    int i;
    if (c == 'f') {
        if (!vty_fast[op]) for (i = 0; i < VPO_NOPS; i++) if (!strcmp(vty_fname[op], vpo_table[i].name)) vty_fast[op] = i + 1;
        i = vty_fast[op] - 1; vpo_p0 = (float)p; vpo_p1 = (float)q; vpo_y = (const float*)g;
        vpo_par(g ? vpo_table[i].grad : vpo_table[i].fwd, (const float*)x, (float*)o, n, i < VPO_NLIGHT ? VPO_LIGHT : VPO_HEAVY); return;
    }
    vtu.n = n; vtu.a = (const char*)x; vtu.o = (char*)o; vtu.b = (const char*)g; vtu.c = c; vtu.op = op; vtu.p = p; vtu.q = q; vtu.grad = g != NULL;
    if (c == 'd') vpc_run(vty_fn_task, (n + 4095) / 4096, (double)n * 8);
    else vpc_run(vty_int_task, (n + VTY_CHUNK - 1) / VTY_CHUNK, 0.25 * (double)n);
}

/* ── masks ──────────────────────────────────────────────────────────────────────────────────────── */
static int vtw_sa, vtw_sb;                                                 /* 0: a (b) is one item for all */
static void vty_where_task(Py_ssize_t t) {
    Py_ssize_t i = t * VTY_CHUNK, e = i + VTY_CHUNK < vtu.n ? i + VTY_CHUNK : vtu.n; const uint8_t *m = vtu.m; const __m256i z = _mm256_setzero_si256();
#define L(T, W, SET, MASK) { const T *a = (const T*)vtu.a, *b = (const T*)vtu.b; T *o = (T*)vtu.o; const __m256i a1 = SET(*a), b1 = SET(*b); \
        for (; i + W <= e; i += W) { const __m256i x = vtw_sa ? _mm256_loadu_si256((const __m256i*)(a + i)) : a1, y = vtw_sb ? _mm256_loadu_si256((const __m256i*)(b + i)) : b1; \
            _mm256_storeu_si256((__m256i*)(o + i), _mm256_blendv_epi8(x, y, MASK)); } \
        for (; i < e; i++) o[i] = m[i] ? a[vtw_sa ? i : 0] : b[vtw_sb ? i : 0]; return; }
    if (vtu.sz == 4) L(int32_t, 8, _mm256_set1_epi32, _mm256_cmpeq_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(m + i))), z))
    if (vtu.sz == 8) L(int64_t, 4, _mm256_set1_epi64x, _mm256_cmpeq_epi64(_mm256_cvtepu8_epi64(_mm_cvtsi32_si128(*(const int32_t*)(m + i))), z))
    if (vtu.sz == 2) L(int16_t, 16, _mm256_set1_epi16, _mm256_cmpeq_epi16(_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(m + i))), z))
    L(int8_t, 32, _mm256_set1_epi8, _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i*)(m + i)), z))
#undef L
}
/* o = m ? a : b for n items of sz bytes; sa, sb: 0 when a (b) is one item for all */
static void vty_select(const uint8_t *m, const void *a, int sa, const void *b, int sb, void *o, Py_ssize_t n, int sz) {
    vtu.n = n; vtw_sa = sa; vtw_sb = sb; vtu.m = m; vtu.a = (const char*)a; vtu.b = (const char*)b; vtu.o = (char*)o; vtu.sz = sz;
    vpc_run(vty_where_task, (n + VTY_CHUNK - 1) / VTY_CHUNK, 0.25 * (double)n);
}
static uint32_t vty_bits(const uint8_t *m) { return ~(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i*)m), _mm256_setzero_si256())); }
#if defined(_MSC_VER)
#define VTY_POP(b) ((int)__popcnt(b))
static int vty_low(uint32_t b) { unsigned long k; _BitScanForward(&k, b); return (int)k; }
#else
#define VTY_POP(b) __builtin_popcount(b)
static int vty_low(uint32_t b) { return __builtin_ctz(b); }
#endif
static Py_ssize_t vty_count(const uint8_t *m, Py_ssize_t n) { Py_ssize_t i = 0, k = 0; for (; i + 32 <= n; i += 32) k += VTY_POP(vty_bits(m + i)); for (; i < n; i++) k += m[i] != 0; return k; }
/* DO(i) for every i with m[i] != 0, in order */
#define VTY_EACH(m, n, DO) { Py_ssize_t i_ = 0, i; for (; i_ + 32 <= (n); i_ += 32) { uint32_t b_ = vty_bits((m) + i_); if (b_ == 0xffffffffu) { for (i = i_; i < i_ + 32; i++) DO } \
    else while (b_) { i = i_ + vty_low(b_); b_ &= b_ - 1; DO } } for (i = i_; i < (n); i++) if ((m)[i]) DO }
/* nonzero(mask bytes, out int64 or None) -> count; writes the flat positions */
static PyObject* py_vty_nonzero(PyObject *self, PyObject *args) {
    PyObject *mo, *oo; Py_buffer m, o; Py_ssize_t k; (void)self;
    if (!PyArg_ParseTuple(args, "OO", &mo, &oo)) return NULL;
    if (PyObject_GetBuffer(mo, &m, PyBUF_SIMPLE) < 0) return NULL;
    k = vty_count((const uint8_t*)m.buf, m.len);
    if (oo != Py_None && k) {
        int64_t *d; const uint8_t *p = (const uint8_t*)m.buf; if (!vpr_get(oo, &o, 1, k * 8)) { PyBuffer_Release(&m); return NULL; }
        d = (int64_t*)o.buf; VTY_EACH(p, m.len, { *d++ = i; })
        PyBuffer_Release(&o);
    }
    PyBuffer_Release(&m); return PyLong_FromSsize_t(k);
}
/* compress(mask, x, y, item size, back): y = x[mask], or with back x[mask] = y; y holds as many items as mask has set */
static PyObject* py_vty_compress(PyObject *self, PyObject *args) {
    PyObject *q[3]; Py_buffer v[3]; int i, sz, back; const uint8_t *m; Py_ssize_t n; (void)self;
    if (!PyArg_ParseTuple(args, "OOOii", &q[0], &q[1], &q[2], &sz, &back)) return NULL;
    if (sz != 1 && sz != 2 && sz != 4 && sz != 8) { PyErr_SetString(PyExc_ValueError, "compress: item size"); return NULL; }
    if (PyObject_GetBuffer(q[0], &v[0], PyBUF_SIMPLE) < 0) return NULL;
    m = (const uint8_t*)v[0].buf; n = v[0].len;
    for (i = 1; i < 3; i++) if (!vpr_get(q[i], &v[i], (i == 2) != back, (i == 1 ? n : vty_count(m, n)) * sz)) { while (i--) PyBuffer_Release(&v[i]); return NULL; }
#define L(T) { T *x = (T*)v[1].buf, *y = (T*)v[2].buf; if (back) VTY_EACH(m, n, { x[i] = *y++; }) else VTY_EACH(m, n, { *y++ = x[i]; }) }
    if (sz == 4) L(uint32_t) else if (sz == 8) L(uint64_t) else if (sz == 2) L(uint16_t) else L(uint8_t)
#undef L
    for (i = 0; i < 3; i++) PyBuffer_Release(&v[i]);
    Py_RETURN_NONE;
}
/* ravel(out, sizes, (index, ...)): int64 indices into axes of the given sizes become positions in the flattened axes.
 * Negative indices count from the end; an index array has as many items as out, or one. */
static PyObject* py_vty_ravel(PyObject *self, PyObject *args) {
    PyObject *oo, *dims, *ix; Py_buffer o, b; Py_ssize_t n, k; int j; int64_t *d; (void)self;
    if (!PyArg_ParseTuple(args, "OO!O!", &oo, &PyTuple_Type, &dims, &PyTuple_Type, &ix)) return NULL;
    if (PyTuple_GET_SIZE(dims) != PyTuple_GET_SIZE(ix)) { PyErr_SetString(PyExc_ValueError, "ravel: one size per index"); return NULL; }
    if (PyObject_GetBuffer(oo, &o, PyBUF_WRITABLE) < 0) return NULL;
    n = o.len / 8; d = (int64_t*)o.buf; memset(d, 0, o.len);
    for (j = 0; j < PyTuple_GET_SIZE(ix); j++) {
        const int64_t s = PyLong_AsLongLong(PyTuple_GET_ITEM(dims, j)), *p; int64_t bad = 0; Py_ssize_t st;
        if ((s == -1 && PyErr_Occurred()) || !vpr_get(PyTuple_GET_ITEM(ix, j), &b, 0, n ? 8 : 0)) { PyBuffer_Release(&o); return NULL; }
        st = b.len >= n * 8; if (!st && b.len != 8) { PyBuffer_Release(&b); PyBuffer_Release(&o); PyErr_SetString(PyExc_ValueError, "ravel: sizes do not match"); return NULL; }
        p = (const int64_t*)b.buf;
        for (k = 0; k < n; k++) { int64_t v = p[k*st]; v += v < 0 ? s : 0; bad |= v | (s - 1 - v); d[k] = d[k] * s + v; }
        if (bad < 0) {
            for (k = 0; p[k*st] >= -s && p[k*st] < s; k++) ;
            PyErr_Format(PyExc_IndexError, "index %lld is out of bounds for an axis of size %lld", (long long)p[k*st], (long long)s);
            PyBuffer_Release(&b); PyBuffer_Release(&o); return NULL;
        }
        PyBuffer_Release(&b);
    }
    PyBuffer_Release(&o); Py_RETURN_NONE;
}

/* ── reductions of the middle axis of (pre, n, post). Sums: integers in int64, floats in double; NaN wins max and min ── */
enum { VR_SUM, VR_PROD, VR_MAX, VR_MIN, VR_ARGMAX, VR_ARGMIN, VR_ANY, VR_ALL, VR_SQDEV };
static double vty_psum_f(const float *x, Py_ssize_t n) {
    double s = 0, t[4]; Py_ssize_t i = 0; __m256d a = _mm256_setzero_pd(), b = a, c = a, d = a;
    for (; i + 16 <= n; i += 16) { a = _mm256_add_pd(a, _mm256_cvtps_pd(_mm_loadu_ps(x+i))); b = _mm256_add_pd(b, _mm256_cvtps_pd(_mm_loadu_ps(x+i+4)));
        c = _mm256_add_pd(c, _mm256_cvtps_pd(_mm_loadu_ps(x+i+8))); d = _mm256_add_pd(d, _mm256_cvtps_pd(_mm_loadu_ps(x+i+12))); }
    _mm256_storeu_pd(t, _mm256_add_pd(_mm256_add_pd(a, b), _mm256_add_pd(c, d))); s = t[0] + t[1] + t[2] + t[3];
    for (; i < n; i++) s += x[i];
    return s;
}
static double vty_psum_d(const double *x, Py_ssize_t n) {                  /* pairwise */
    Py_ssize_t i = 0; double s, t[4]; __m256d a = _mm256_setzero_pd(), b = a;
    if (n > 256) { Py_ssize_t h = (n / 2) & ~(Py_ssize_t)15; return vty_psum_d(x, h) + vty_psum_d(x + h, n - h); }
    for (; i + 8 <= n; i += 8) { a = _mm256_add_pd(a, _mm256_loadu_pd(x+i)); b = _mm256_add_pd(b, _mm256_loadu_pd(x+i+4)); }
    _mm256_storeu_pd(t, _mm256_add_pd(a, b)); s = t[0] + t[1] + t[2] + t[3];
    for (; i < n; i++) s += x[i];
    return s;
}
/* one float row: the largest (lo: smallest) value, its first position, and o = the larger of o and x */
#define VTY_FEXT(K, T, V, W, S) \
static T vty_ext_##K(const T *x, Py_ssize_t n, int lo) { \
    Py_ssize_t i = 0; int k; T v = x[0], t[W]; \
    if (n >= 2 * W) { V a = _mm256_loadu_##S(x), b = _mm256_loadu_##S(x + W), u = _mm256_cmp_##S(a, b, _CMP_UNORD_Q), p, q; \
        if (lo) for (i = 2*W; i + 2*W <= n; i += 2*W) { p = _mm256_loadu_##S(x+i); q = _mm256_loadu_##S(x+i+W); u = _mm256_or_##S(u, _mm256_cmp_##S(p, q, _CMP_UNORD_Q)); a = _mm256_min_##S(a, p); b = _mm256_min_##S(b, q); } \
        else for (i = 2*W; i + 2*W <= n; i += 2*W) { p = _mm256_loadu_##S(x+i); q = _mm256_loadu_##S(x+i+W); u = _mm256_or_##S(u, _mm256_cmp_##S(p, q, _CMP_UNORD_Q)); a = _mm256_max_##S(a, p); b = _mm256_max_##S(b, q); } \
        if (_mm256_movemask_##S(u)) return (T)NAN; \
        _mm256_storeu_##S(t, lo ? _mm256_min_##S(a, b) : _mm256_max_##S(a, b)); for (v = t[0], k = 1; k < W; k++) v = (lo ? t[k] < v : t[k] > v) ? t[k] : v; } \
    for (; i < n; i++) { if (x[i] != x[i]) return x[i]; v = (lo ? x[i] < v : x[i] > v) ? x[i] : v; } \
    return v; } \
static Py_ssize_t vty_arg_##K(const T *x, Py_ssize_t n, int lo) { \
    Py_ssize_t i = 0; const T v = vty_ext_##K(x, n, lo); const V w = _mm256_set1_##S(v); int m; \
    if (v != v) { while (x[i] == x[i]) i++; return i; } \
    for (; i + W <= n; i += W) if ((m = _mm256_movemask_##S(_mm256_cmp_##S(_mm256_loadu_##S(x+i), w, _CMP_EQ_OQ))) != 0) return i + vty_low((uint32_t)m); \
    while (x[i] != v) i++; \
    return i; } \
static void vty_fold_##K(T *o, const T *x, Py_ssize_t n, int lo) { \
    Py_ssize_t i = 0; \
    for (; i + W <= n; i += W) { const V a = _mm256_loadu_##S(o+i), b = _mm256_loadu_##S(x+i); \
        _mm256_storeu_##S(o+i, _mm256_blendv_##S(lo ? _mm256_min_##S(a, b) : _mm256_max_##S(a, b), a, _mm256_cmp_##S(a, a, _CMP_UNORD_Q))); } \
    for (; i < n; i++) if (o[i] == o[i] && ((lo ? x[i] < o[i] : x[i] > o[i]) || x[i] != x[i])) o[i] = x[i]; }
VTY_FEXT(f, float, __m256, 8, ps) VTY_FEXT(d, double, __m256d, 4, pd)
#define VTY_IEXT(K, T, U) \
static T vty_ext_##K(const T *x, Py_ssize_t n, int lo) { Py_ssize_t i; T v = x[0]; if (lo) for (i = 1; i < n; i++) v = x[i] < v ? x[i] : v; else for (i = 1; i < n; i++) v = x[i] > v ? x[i] : v; return v; } \
static Py_ssize_t vty_arg_##K(const T *x, Py_ssize_t n, int lo) { const T v = vty_ext_##K(x, n, lo); Py_ssize_t i = 0; while (x[i] != v) i++; return i; } \
static void vty_fold_##K(T *o, const T *x, Py_ssize_t n, int lo) { Py_ssize_t i; if (lo) for (i = 0; i < n; i++) o[i] = x[i] < o[i] ? x[i] : o[i]; else for (i = 0; i < n; i++) o[i] = x[i] > o[i] ? x[i] : o[i]; } \
static int64_t vty_psum_##K(const T *x, Py_ssize_t n) { int64_t s = 0; Py_ssize_t i; for (i = 0; i < n; i++) s += (int64_t)x[i]; return s; }
VTY_INTS(VTY_IEXT)
/* One block: n rows of m columns, rows ld apart, folded into one row. R is the type of sums and products. Reading by
 * rows keeps memory in order; the caller cuts wide blocks so that the result stays in the first cache. */
#define VTY_RED(K, T, R) \
static void vty_red_##K(int op, const char *xx, Py_ssize_t ld, char *oo, const double *mu, Py_ssize_t n, Py_ssize_t m) { \
    const T *x = (const T*)xx, *r; Py_ssize_t i, j; const int lo = op == VR_MIN || op == VR_ARGMIN; \
    switch (op) { \
    case VR_SUM: { R *o = (R*)oo; if (m == 1 && ld == 1) { *o = (R)vty_psum_##K(x, n); break; } \
        for (j = 0; j < m; j++) o[j] = 0; for (i = 0; i < n; i++) for (r = x + i*ld, j = 0; j < m; j++) o[j] += (R)r[j]; break; } \
    case VR_PROD: { R *o = (R*)oo; for (j = 0; j < m; j++) o[j] = 1; for (i = 0; i < n; i++) for (r = x + i*ld, j = 0; j < m; j++) o[j] *= (R)r[j]; break; } \
    case VR_SQDEV: { double *o = (double*)oo; for (j = 0; j < m; j++) o[j] = 0; \
        if (m == 1 && ld == 1) { double s[8] = {0}, t; const double u = *mu; for (i = 0; i + 8 <= n; i += 8) for (j = 0; j < 8; j++) { t = (double)x[i+j] - u; s[j] += t * t; } \
            for (; i < n; i++) { t = (double)x[i] - u; s[0] += t * t; } *o = ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7])); break; } \
        for (i = 0; i < n; i++) for (r = x + i*ld, j = 0; j < m; j++) { const double t = (double)r[j] - mu[j]; o[j] += t * t; } break; } \
    case VR_MAX: case VR_MIN: { T *o = (T*)oo; if (m == 1 && ld == 1) { *o = vty_ext_##K(x, n, lo); break; } \
        memcpy(o, x, m * sizeof(T)); for (i = 1; i < n; i++) vty_fold_##K(o, x + i*ld, m, lo); break; } \
    case VR_ARGMAX: case VR_ARGMIN: { int64_t *o = (int64_t*)oo; if (m == 1 && ld == 1) { *o = vty_arg_##K(x, n, lo); break; } \
        for (j = 0; j < m; j++) { T v = x[j]; int64_t k = 0; if (v == v) for (i = 1; i < n; i++) { const T w = x[i*ld+j]; if (w != w) { k = i; break; } if (lo ? w < v : w > v) { v = w; k = i; } } o[j] = k; } break; } \
    default: { uint8_t *o = (uint8_t*)oo; const int any = op == VR_ANY; \
        for (j = 0; j < m; j++) { uint8_t q = !any; for (i = 0; i < n; i++) if ((x[i*ld+j] != 0) == any) { q = (uint8_t)any; break; } o[j] = q; } } } }
VTY_RED(f, float, double) VTY_RED(d, double, double)
#define X(K, T, U) VTY_RED(K, T, int64_t)
VTY_INTS(X)
#undef X
typedef void (*vty_redfn)(int, const char*, Py_ssize_t, char*, const double*, Py_ssize_t, Py_ssize_t);
static vty_redfn vty_red(int c) {
#define X(K, T, U) if (c == VTY_C(K)) return vty_red_##K;
    VTY_ALL(X)
#undef X
    return vty_red_B;
}
static struct { vty_redfn f; const char *a; char *o; const double *mu; Py_ssize_t n, post, cols, parts, rows, total; int op, sz, so; } vtv;
static void vty_red_task(Py_ssize_t t) {                                   /* pieces: up to 1024 columns of one of the pre blocks */
    const Py_ssize_t e = (t + 1) * vtv.rows < vtv.total ? (t + 1) * vtv.rows : vtv.total;
    for (t *= vtv.rows; t < e; t++) {
        const Py_ssize_t p = t / vtv.parts, c = t % vtv.parts * vtv.cols, m = vtv.post - c < vtv.cols ? vtv.post - c : vtv.cols, k = p * vtv.post + c;
        vtv.f(vtv.op, vtv.a + (p * vtv.n * vtv.post + c) * vtv.sz, vtv.post, vtv.o + k * vtv.so, vtv.mu ? vtv.mu + k : NULL, vtv.n, m);
    }
}
static void vty_red_split(Py_ssize_t t) {                                  /* a range of rows of the only block, into row t of a temporary */
    const Py_ssize_t s = t * vtv.rows, n = vtv.n - s < vtv.rows ? vtv.n - s : vtv.rows;
    vtv.f(vtv.op, vtv.a + s * vtv.post * vtv.sz, vtv.post, vtv.o + t * vtv.post * vtv.so, vtv.mu, n, vtv.post);
}
/* o = x (pre, n, post) reduced over n: o is double (floats) or int64 for sums and products, the type itself for max and min, int64
 * positions for argmax and argmin, bytes for any and all; VR_SQDEV sums squared distances from the given means in double */
static void vty_reduce(int op, int c, const char *x, char *o, Py_ssize_t pre, Py_ssize_t n, Py_ssize_t post, const double *mu) {
    const int sz = vty_size(c), isf = c == 'f' || c == 'd'; Py_ssize_t k; double w = (double)pre * n * post * 0.25; char *tmp;
    if (pre * post == 0) return;
    vtv.so = op == VR_MAX || op == VR_MIN ? sz : op == VR_ANY || op == VR_ALL ? 1 : 8;
    vtv.f = vty_red(c); vtv.a = x; vtv.o = o; vtv.mu = mu; vtv.n = n; vtv.post = post; vtv.op = op; vtv.sz = sz;
    if (pre == 1 && post < 256 && n > 65536 && op != VR_ARGMAX && op != VR_ARGMIN && (k = (n * post + 65535) / 65536) > 1 && (tmp = (char*)malloc((k = k > 64 ? 64 : k) * post * vtv.so)) != NULL) {
        vtv.rows = n / k + 1; k = (n + vtv.rows - 1) / vtv.rows; vtv.o = tmp;
        vpc_run(vty_red_split, k, w);
        c = op == VR_MAX || op == VR_MIN ? c : op == VR_ANY || op == VR_ALL ? 'B' : isf || op == VR_SQDEV ? 'd' : 'q';
        vty_red(c)(op == VR_SQDEV ? VR_SUM : op, tmp, post, o, NULL, k, post); free(tmp);
    } else {
        vtv.cols = 1024; vtv.parts = (post + vtv.cols - 1) / vtv.cols; vtv.total = pre * vtv.parts; vtv.rows = 16384 / (n * (post < vtv.cols ? post : vtv.cols) + 1) + 1;
        vpc_run(vty_red_task, (vtv.total + vtv.rows - 1) / vtv.rows, w);
    }
}
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
/* where each value belongs in the sorted row with its number; NaN counts as larger than every number */
static struct { int c, right; const void *a, *v; int64_t *o; Py_ssize_t rows, n, m; } vty_se;
static void vty_search_task(Py_ssize_t t) {
    const Py_ssize_t s = t * 1024, e = s + 1024 < vty_se.rows * vty_se.m ? s + 1024 : vty_se.rows * vty_se.m; Py_ssize_t i;
#define X(K, T, U) if (vty_se.c == VTY_C(K)) { for (i = s; i < e; i++) { \
        const T *b = (const T*)vty_se.a + (vty_se.rows > 1 ? i / vty_se.m : 0) * vty_se.n, *b0 = b; const T v = ((const T*)vty_se.v)[i]; Py_ssize_t k = vty_se.n; \
        if (v != v) { while (k > 0) { const Py_ssize_t h = k / 2; if (vty_se.right || b[h] == b[h]) { b += h + 1; k -= h + 1; } else k = h; } } \
        else if (vty_se.right) while (k > 0) { const Py_ssize_t h = k / 2; if (b[h] <= v) { b += h + 1; k -= h + 1; } else k = h; } \
        else while (k > 0) { const Py_ssize_t h = k / 2; if (b[h] < v) { b += h + 1; k -= h + 1; } else k = h; } \
        vty_se.o[i] = (int64_t)(b - b0); } return; }
    VTY_ALL(X)
#undef X
}
static PyObject *py_vty_search(PyObject *self, PyObject *args) {
    int c, right; Py_ssize_t rows, n, m, sz; Py_buffer a, v, o; (void)self;
    if (!PyArg_ParseTuple(args, "Cy*y*w*nnnp", &c, &a, &v, &o, &rows, &n, &m, &right)) return NULL;
    sz = vty_size(c);
    if (rows < 0 || n < 0 || m < 0 || a.len < rows * n * sz || v.len < rows * m * sz || o.len < rows * m * 8) PyErr_SetString(PyExc_ValueError, "t_search: a buffer is too small");
    else {
        vty_se.c = c; vty_se.right = right; vty_se.a = a.buf; vty_se.v = v.buf; vty_se.o = (int64_t*)o.buf; vty_se.rows = rows; vty_se.n = n; vty_se.m = m;
        if (rows * m) vpc_run(vty_search_task, (rows * m + 1023) / 1024, 20.0 * (double)(rows * m));
    }
    PyBuffer_Release(&a); PyBuffer_Release(&v); PyBuffer_Release(&o);
    if (PyErr_Occurred()) return NULL;
    Py_RETURN_NONE;
}

#define VTY_METHODS \
    {"t_search", py_vty_search, METH_VARARGS, "t_search(type, sorted, values, out int64, rows, n, m, right)"}, \
    {"t_cast", py_vty_cast, METH_VARARGS, "t_cast(src, type, dst, type)"}, \
    {"t_func_id", py_vty_func_id, METH_O, "t_func_id(name) -> id for t_unary"}, \
    {"t_compress", py_vty_compress, METH_VARARGS, "t_compress(mask, x, out, itemsize, back): out = x[mask], or with back x[mask] = out"}, \
    {"t_ravel", py_vty_ravel, METH_VARARGS, "t_ravel(out, sizes, (index, ...)): positions of x[i, j, ...] in the flattened axes"}, \
    {"t_nonzero", py_vty_nonzero, METH_VARARGS, "t_nonzero(mask, out int64 | None) -> count"},
#endif
