/* 2-D convolution and pooling: forward, gradient of the input, gradient of the weight.
 *
 * X (N, C, H, W), W (Co, C/groups, kh, kw), Y (N, Co, Ho, Wo). Each output row is computed in panels of
 * NR pixels: the inputs those pixels need are packed straight from X (padding becomes zeros there) and a
 * 6 x NR FMA kernel multiplies them by the weights. Stride, dilation, groups and one-sided padding only
 * change what is packed. Threads take stk tasks from a counter, and no two tasks write the same memory.
 *
 * The part under VPC_T is a template, included once for float and once for double. */
#ifndef VPC_T
#ifndef VP_CONV_H
#define VP_CONV_H
#include <immintrin.h>

typedef struct { int N, C, H, W, Co, kh, kw, Ho, Wo, sh, sw, ph, pw, dh, dw, g; } vpc_dims;
static vpc_dims vpc; static int vpc_cg, vpc_cog, vpc_K, vpc_step;
static void *vpc_x, *vpc_w, *vpc_y, *vpc_pack; static volatile int vpc_nomem;

/* ── tasks (vp_pool.h) ─────────────────────────────────────────────────────────────────── */
typedef vp_task vpc_task;
static void vpc_run(vpc_task fn, Py_ssize_t n, double work) { vp_run_work(fn, n, work); }     /* work: multiply-adds, or elements */

#define VPC_KC 256
#define VPC_PARTS 16
#define VPC_CAT_(a, b) a##_##b
#define VPC_CAT(a, b) VPC_CAT_(a, b)
#define VPC_N(name) VPC_CAT(name, VPC_S)
#define VPC_R1(F) F(0)
#define VPC_R2(F) VPC_R1(F) F(1)
#define VPC_R3(F) VPC_R2(F) F(2)
#define VPC_R4(F) VPC_R3(F) F(3)
#define VPC_R5(F) VPC_R4(F) F(4)
#define VPC_R6(F) VPC_R5(F) F(5)

#define VPC_T float
#define VPC_S f
#define VPC_NR 16
#define VPC_V __m256
#define VPC_LOAD _mm256_loadu_ps
#define VPC_STORE _mm256_storeu_ps
#define VPC_ADD _mm256_add_ps
#define VPC_FMA _mm256_fmadd_ps
#define VPC_BC _mm256_broadcast_ss
#define VPC_ZERO _mm256_setzero_ps
#include "vp_conv.h"
#undef VPC_T
#undef VPC_S
#undef VPC_NR
#undef VPC_V
#undef VPC_LOAD
#undef VPC_STORE
#undef VPC_ADD
#undef VPC_FMA
#undef VPC_BC
#undef VPC_ZERO
#define VPC_T double
#define VPC_S d
#define VPC_NR 8
#define VPC_V __m256d
#define VPC_LOAD _mm256_loadu_pd
#define VPC_STORE _mm256_storeu_pd
#define VPC_ADD _mm256_add_pd
#define VPC_FMA _mm256_fmadd_pd
#define VPC_BC _mm256_broadcast_sd
#define VPC_ZERO _mm256_setzero_pd
#include "vp_conv.h"
#undef VPC_T

static int vpc_parse(PyObject *t, int *p, int n) {
    int i;
    if (!PyTuple_Check(t) || PyTuple_GET_SIZE(t) != n) { PyErr_SetString(PyExc_ValueError, "wrong number of dimensions"); return 0; }
    for (i = 0; i < n; i++) {
        long v = PyLong_AsLong(PyTuple_GET_ITEM(t, i)); if (v == -1 && PyErr_Occurred()) return 0;
        if (v < 0 || v > 0x7fffffffL) { PyErr_SetString(PyExc_ValueError, "dimension out of range"); return 0; }
        p[i] = (int)v;
    }
    return 1;
}
/* conv2d(mode, type, X, W, Y, (N, C, H, W, Co, kh, kw, Ho, Wo, sh, sw, ph, pw, dh, dw, groups))
 * mode 0 computes Y, 1 the gradient of X (also the transposed convolution), 2 the gradient of W. */
static PyObject* py_conv2d(PyObject *self, PyObject *args) {
    int mode, type, ok; PyObject *o[3], *t; Py_buffer v[3]; Py_ssize_t need[3], sz; int i; vpc_dims d; (void)self;
    if (!PyArg_ParseTuple(args, "iCOOOO", &mode, &type, &o[0], &o[1], &o[2], &t) || !vpc_parse(t, (int*)&d, 16)) return NULL;
    if (d.g < 1 || d.C % d.g || d.Co % d.g || d.sh < 1 || d.sw < 1 || d.dh < 1 || d.dw < 1 || d.kh < 1 || d.kw < 1 || mode < 0 || mode > 2 || (type != 'f' && type != 'd')) {
        PyErr_SetString(PyExc_ValueError, "conv2d: invalid arguments"); return NULL;
    }
    sz = type == 'f' ? 4 : 8;
    need[0] = (Py_ssize_t)d.N * d.C * d.H * d.W * sz; need[1] = (Py_ssize_t)d.Co * (d.C / d.g) * d.kh * d.kw * sz;
    need[2] = (Py_ssize_t)d.N * d.Co * d.Ho * d.Wo * sz;
    for (i = 0; i < 3; i++) if (!vpr_get(o[i], &v[i], i == (mode == 0 ? 2 : mode == 1 ? 0 : 1), need[i])) { while (i--) PyBuffer_Release(&v[i]); return NULL; }
    vpc = d; vpc_cg = d.C / d.g; vpc_cog = d.Co / d.g; vpc_K = vpc_cg * d.kh * d.kw; vpc_x = v[0].buf; vpc_w = v[1].buf; vpc_y = v[2].buf;
    if (!need[mode == 0 ? 2 : mode == 1 ? 0 : 1]) ok = 1;
    else if (!need[0] || !need[1] || !need[2]) { i = mode == 0 ? 2 : mode == 1 ? 0 : 1; memset(v[i].buf, 0, need[i]); ok = 1; }
    else ok = type == 'f' ? vpc_conv_f(mode) : vpc_conv_d(mode);
    for (i = 0; i < 3; i++) PyBuffer_Release(&v[i]);
    if (!ok) return PyErr_NoMemory();
    Py_RETURN_NONE;
}
/* pool2d(op, type, X, Y, idx or None, (rows, H, W, Ho, Wo, kh, kw, sh, sw, ph, pw, dh, dw))
 * op 0: Y = largest value of each window, idx (int64) = its position in the H x W plane; 1: Y = sum of each
 * window; 2: gradient of op 1 (reads Y, writes X). Positions outside the plane do not count. */
static PyObject* py_pool2d(PyObject *self, PyObject *args) {
    int op, type, p[13]; PyObject *xo, *yo, *io, *t; Py_buffer x, y, ix; Py_ssize_t sz, nx, ny; (void)self;
    if (!PyArg_ParseTuple(args, "iCOOOO", &op, &type, &xo, &yo, &io, &t) || !vpc_parse(t, p, 13)) return NULL;
    if (op < 0 || op > 2 || (type != 'f' && type != 'd') || p[5] < 1 || p[6] < 1 || p[7] < 1 || p[8] < 1 || p[11] < 1 || p[12] < 1 || (op == 0 && io == Py_None)) {
        PyErr_SetString(PyExc_ValueError, "pool2d: invalid arguments"); return NULL;
    }
    sz = type == 'f' ? 4 : 8; nx = (Py_ssize_t)p[0] * p[1] * p[2]; ny = (Py_ssize_t)p[0] * p[3] * p[4];
    if (!vpr_get(xo, &x, op == 2, nx * sz)) return NULL;
    if (!vpr_get(yo, &y, op != 2, ny * sz)) { PyBuffer_Release(&x); return NULL; }
    if (op == 0 && !vpr_get(io, &ix, 1, ny * 8)) { PyBuffer_Release(&x); PyBuffer_Release(&y); return NULL; }
    memset(&vpc, 0, sizeof vpc);
    vpc.N = p[0]; vpc.H = p[1]; vpc.W = p[2]; vpc.Ho = p[3]; vpc.Wo = p[4]; vpc.kh = p[5]; vpc.kw = p[6]; vpc.sh = p[7]; vpc.sw = p[8];
    vpc.ph = p[9]; vpc.pw = p[10]; vpc.dh = p[11]; vpc.dw = p[12]; vpc.g = op;
    vpc_x = x.buf; vpc_y = y.buf; vpc_pack = op == 0 ? ix.buf : NULL;
    vpc_run(type == 'f' ? vpc_pool_f : vpc_pool_d, p[0], (double)ny * p[5] * p[6]);
    PyBuffer_Release(&x); PyBuffer_Release(&y); if (op == 0) PyBuffer_Release(&ix);
    Py_RETURN_NONE;
}
/* axis_take(mode, type, X, idx, Y, pre, n, m, post): X is (pre, n, post), Y (pre, m, post).
 * mode 0: Y[:, i] = X[:, idx[i]]; 1: X[:, idx[i]] = Y[:, i], the last of equal indices wins; 2: X[:, idx[i]] += Y[:, i].
 * Negative indices count from the end. */
static const Py_ssize_t *vpc_idx; static Py_ssize_t vpc_n, vpc_m, vpc_post, vpc_part, vpc_pre; static int vpc_ty, vpc_isz;
static void vpc_take_task(Py_ssize_t t) {                    /* vpc_part rows of (pre, m) */
    Py_ssize_t i = t * vpc_part, e = i + vpc_part, p = i / vpc_m, k = i % vpc_m, l = vpc_post * vpc_isz;
    if (e > vpc_pre * vpc_m) e = vpc_pre * vpc_m;
#define L(T) { const T *x = (const T*)vpc_x + p * vpc_n; T *y = (T*)vpc_y; for (; i < e; i++) { y[i] = x[vpc_idx[k]]; if (++k == vpc_m) { k = 0; x += vpc_n; } } return; }
    if (l == 4) L(uint32_t) if (l == 8) L(uint64_t) if (l == 1) L(uint8_t) if (l == 2) L(uint16_t)
#undef L
    for (; i < e; i++) memcpy((char*)vpc_y + i * l, (const char*)vpc_x + (i / vpc_m * vpc_n + vpc_idx[i % vpc_m]) * l, l);
}
static void vpc_put_row(Py_ssize_t p, Py_ssize_t s, Py_ssize_t e) {      /* columns s to e of row p */
    Py_ssize_t i, k;
    if (vpc.g == 1) {
        for (i = 0; i < vpc_m; i++) { char *d = (char*)vpc_x + ((p * vpc_n + vpc_idx[i]) * vpc_post + s) * vpc_isz; const char *y = (const char*)vpc_y + ((p * vpc_m + i) * vpc_post + s) * vpc_isz;
            if (vpc_isz == 4 && e - s == 1) *(uint32_t*)d = *(const uint32_t*)y; else memcpy(d, y, (e - s) * vpc_isz); }
        return;
    }
#define X(K, T) if (vpc_ty == K) { for (i = 0; i < vpc_m; i++) { \
        T *d = (T*)vpc_x + (p * vpc_n + vpc_idx[i]) * vpc_post; const T *y = (const T*)vpc_y + (p * vpc_m + i) * vpc_post; for (k = s; k < e; k++) d[k] += y[k]; } return; }
    VPR_TYPES(X)
#undef X
}
static void vpc_put_task(Py_ssize_t t) {                     /* some of the pre rows, or for a single row a range of its columns */
    Py_ssize_t s = t * vpc_part, e = s + vpc_part;
    if (vpc_pre == 1) { vpc_put_row(0, s, e < vpc_post ? e : vpc_post); return; }
    for (; s < e && s < vpc_pre; s++) vpc_put_row(s, 0, vpc_post);
}
static PyObject* py_axis_take(PyObject *self, PyObject *args) {
    int mode, type, isz, sz; PyObject *xo, *io, *yo; Py_buffer x, ix, y; Py_ssize_t pre, n, m, post, i, *id; (void)self;
    if (!PyArg_ParseTuple(args, "iCOOOnnnn", &mode, &type, &xo, &io, &yo, &pre, &n, &m, &post)) return NULL;
    type = vpr_code(type); sz = vpr_size(type);
    if (!sz || pre < 0 || n < 0 || m < 0 || post < 0 || mode < 0 || mode > 2) { PyErr_SetString(PyExc_ValueError, "axis_take: invalid arguments"); return NULL; }
    if (!vpr_get(xo, &x, mode != 0, pre * n * post * sz)) return NULL;
    if (!vpr_get(yo, &y, mode == 0, pre * m * post * sz)) { PyBuffer_Release(&x); return NULL; }
    if (PyObject_GetBuffer(io, &ix, PyBUF_SIMPLE) < 0) { PyBuffer_Release(&x); PyBuffer_Release(&y); return NULL; }
    isz = m && ix.len == m * 4 ? 4 : 8; id = (Py_ssize_t*)malloc((m + 1) * sizeof *id);
    if (!id || ix.len != m * isz) {
        free(id); PyBuffer_Release(&x); PyBuffer_Release(&y); PyBuffer_Release(&ix); PyErr_SetString(PyExc_ValueError, "axis_take: index size mismatch"); return NULL;
    }
    for (i = 0; i < m; i++) {
        Py_ssize_t v = isz == 8 ? (Py_ssize_t)((const int64_t*)ix.buf)[i] : (Py_ssize_t)((const int32_t*)ix.buf)[i];
        if (v < 0) v += n;
        if (v < 0 || v >= n) { free(id); PyBuffer_Release(&x); PyBuffer_Release(&y); PyBuffer_Release(&ix); PyErr_Format(PyExc_IndexError, "index is out of range for an axis of length %zd", n); return NULL; }
        id[i] = v;
    }
    if (pre * m * post) {
        const double w = (double)pre * m * post;
        vpc_x = x.buf; vpc_y = y.buf; vpc_idx = id; vpc_pre = pre; vpc_n = n; vpc_m = m; vpc_post = post; vpc_isz = sz; vpc_ty = type; vpc.g = mode;
        if (mode == 0) { vpc_part = 32768 / (post * sz) + 1; vpc_run(vpc_take_task, (pre * m + vpc_part - 1) / vpc_part, w * (post * sz <= 8 ? 1 : 0.1 * sz)); }
        else { vpc_part = pre > 1 ? 16384 / (m * post) + 1 : post / (4 * vp_pool_size()) + 256; vpc_run(vpc_put_task, ((pre > 1 ? pre : post) + vpc_part - 1) / vpc_part, w * 0.5); }
    }
    free(id); PyBuffer_Release(&x); PyBuffer_Release(&y); PyBuffer_Release(&ix);
    Py_RETURN_NONE;
}
/* ctc(logp, grad or None, loss, targets, T, N, C, S, input_lengths, target_lengths, blank)
 * logp and grad are float (T, N, C), targets int64 (N, S), loss double (N): the negative log-likelihood, and
 * grad its gradient with respect to logp. Forward-backward in the log domain, in double precision. */
static double vpc_lse(double a, double b) { double m = a > b ? a : b, d = a > b ? b - a : a - b; return m == -INFINITY ? m : m + log1p(exp(d)); }
static PyObject* py_ctc(PyObject *self, PyObject *args) {
    PyObject *o[4], *il, *tl, *ret = NULL; Py_buffer v[4]; Py_ssize_t T, N, C, S, need[4], n, t, s; int blank, i, got = 0, wr[4] = {0, 1, 1, 0}; double *al = NULL, *be; (void)self;
    memset(v, 0, sizeof v);
    if (!PyArg_ParseTuple(args, "OOOOnnnnO!O!i", &o[0], &o[1], &o[2], &o[3], &T, &N, &C, &S, &PyList_Type, &il, &PyList_Type, &tl, &blank)) return NULL;
    if (T < 1 || N < 0 || C < 1 || S < 0 || blank < 0 || blank >= C || PyList_GET_SIZE(il) != N || PyList_GET_SIZE(tl) != N) { PyErr_SetString(PyExc_ValueError, "ctc: invalid arguments"); return NULL; }
    need[0] = need[1] = T * N * C * 4; need[2] = N * 8; need[3] = N * S * 8;
    for (i = 0; i < 4; i++) { if (o[i] == Py_None) continue; if (!vpr_get(o[i], &v[i], wr[i], need[i])) goto done; got |= 1 << i; }
    if (!(al = (double*)malloc((size_t)(2 * T * (2 * S + 1)) * sizeof *al))) { PyErr_NoMemory(); goto done; }
    be = al + T * (2 * S + 1); if (v[1].buf) memset(v[1].buf, 0, need[1]);
    for (n = 0; n < N; n++) {
        Py_ssize_t Tn = PyLong_AsSsize_t(PyList_GET_ITEM(il, n)), Ln = PyLong_AsSsize_t(PyList_GET_ITEM(tl, n)), E = 2 * Ln + 1; const int64_t *y = (const int64_t*)v[3].buf + n * S; double ll;
        const float *lp = (const float*)v[0].buf + n * C; float *gr = v[1].buf ? (float*)v[1].buf + n * C : NULL;
        if (Tn < 1 || Tn > T || Ln < 0 || Ln > S) { if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "ctc: a length is out of range"); goto done; }
        for (s = 0; s < Ln; s++) if (y[s] < 0 || y[s] >= C || y[s] == blank) { PyErr_SetString(PyExc_ValueError, "ctc: a target is out of range"); goto done; }
#define LAB(s) ((s) & 1 ? (Py_ssize_t)y[(s) / 2] : (Py_ssize_t)blank)
#define LP(t, s) ((double)lp[(t) * N * C + LAB(s)])
        for (t = 0; t < Tn; t++) for (s = 0; s < E; s++) {
            double a;
            if (!t) a = s < 2 ? 0.0 : -INFINITY;
            else { const double *q = al + (t-1)*E; a = q[s]; if (s > 0) a = vpc_lse(a, q[s-1]); if (s > 1 && (s & 1) && y[s/2] != y[s/2-1]) a = vpc_lse(a, q[s-2]); }
            al[t*E + s] = a + LP(t, s);
        }
        ll = al[(Tn-1)*E + E-1]; if (E > 1) ll = vpc_lse(ll, al[(Tn-1)*E + E-2]);
        ((double*)v[2].buf)[n] = -ll;
        if (!gr || ll == -INFINITY) continue;
        for (t = Tn - 1; t >= 0; t--) for (s = 0; s < E; s++) {        /* be: from t+1 on, without the emission at t */
            double b;
            if (t == Tn - 1) b = s >= E - 2 ? 0.0 : -INFINITY;
            else { const double *q = be + (t+1)*E; b = q[s] + LP(t+1, s); if (s + 1 < E) b = vpc_lse(b, q[s+1] + LP(t+1, s+1)); if (s + 2 < E && (s & 1) && y[s/2] != y[s/2+1]) b = vpc_lse(b, q[s+2] + LP(t+1, s+2)); }
            be[t*E + s] = b;
            gr[t * N * C + LAB(s)] -= (float)exp(al[t*E + s] + b - ll);
        }
#undef LAB
#undef LP
    }
    ret = Py_None; Py_INCREF(ret);
done:
    free(al); for (i = 0; i < 4; i++) if (got >> i & 1) PyBuffer_Release(&v[i]);
    return ret;
}
#define VPC_METHODS \
    {"axis_take", py_axis_take, METH_VARARGS, "axis_take(mode, type, X, idx, Y, pre, n, m, post): mode 0 take, 1 assign, 2 add"}, \
    {"ctc", py_ctc, METH_VARARGS, "ctc(logp, grad, loss, targets, T, N, C, S, input_lengths, target_lengths, blank)"}, \
    {"conv2d", py_conv2d, METH_VARARGS, "conv2d(mode, type, X, W, Y, dims): mode 0 forward, 1 gradient of X, 2 gradient of W"}, \
    {"pool2d", py_pool2d, METH_VARARGS, "pool2d(op, type, X, Y, idx, dims): op 0 max, 1 sum, 2 gradient of sum"},
#endif /* VP_CONV_H */

#else  /* ═════════════ template ═════════════ */

/* C (mr x NR) = [C +] A (mr x kc, rows lda apart) * B (kc x NR, packed) */
#define VPC_DECL(i) VPC_V a##i = VPC_ZERO(), b##i = VPC_ZERO();
#define VPC_MULADD(i) t = VPC_BC(A + (i)*lda + p); a##i = VPC_FMA(t, x, a##i); b##i = VPC_FMA(t, y, b##i);
#define VPC_SUM(i) a##i = VPC_ADD(a##i, VPC_LOAD(C + (i)*ldc)); b##i = VPC_ADD(b##i, VPC_LOAD(C + (i)*ldc + VPC_NR/2));
#define VPC_SAVE(i) VPC_STORE(C + (i)*ldc, a##i); VPC_STORE(C + (i)*ldc + VPC_NR/2, b##i);
#define VPC_KERN(n) static void VPC_CAT(VPC_N(vpc_k), n)(Py_ssize_t kc, const VPC_T *A, Py_ssize_t lda, const VPC_T *B, VPC_T *C, Py_ssize_t ldc, int add) { \
    Py_ssize_t p; VPC_R##n(VPC_DECL) \
    for (p = 0; p < kc; p++, B += VPC_NR) { VPC_V x = VPC_LOAD(B), y = VPC_LOAD(B + VPC_NR/2), t; VPC_R##n(VPC_MULADD) } \
    if (add) { VPC_R##n(VPC_SUM) } VPC_R##n(VPC_SAVE) }
VPC_KERN(1) VPC_KERN(2) VPC_KERN(3) VPC_KERN(4) VPC_KERN(5) VPC_KERN(6)
#undef VPC_DECL
#undef VPC_MULADD
#undef VPC_SUM
#undef VPC_SAVE
#undef VPC_KERN
static void VPC_N(vpc_kern)(int mr, Py_ssize_t kc, const VPC_T *A, Py_ssize_t lda, const VPC_T *B, VPC_T *C, Py_ssize_t ldc, int add) {
    switch (mr) {
    case 6: VPC_CAT(VPC_N(vpc_k), 6)(kc, A, lda, B, C, ldc, add); break;
    case 5: VPC_CAT(VPC_N(vpc_k), 5)(kc, A, lda, B, C, ldc, add); break;
    case 4: VPC_CAT(VPC_N(vpc_k), 4)(kc, A, lda, B, C, ldc, add); break;
    case 3: VPC_CAT(VPC_N(vpc_k), 3)(kc, A, lda, B, C, ldc, add); break;
    case 2: VPC_CAT(VPC_N(vpc_k), 2)(kc, A, lda, B, C, ldc, add); break;
    default: VPC_CAT(VPC_N(vpc_k), 1)(kc, A, lda, B, C, ldc, add);
    }
}

/* d[j] = row[ix + j*sw] for j < n, zero outside the row */
static void VPC_N(vpc_take)(const VPC_T *row, Py_ssize_t ix, VPC_T *d, Py_ssize_t n) {
    Py_ssize_t j, W = vpc.W, s = vpc.sw;
    if (s == 1 && ix >= 0 && ix + n <= W) {
        if (n == VPC_NR) { VPC_STORE(d, VPC_LOAD(row + ix)); VPC_STORE(d + VPC_NR/2, VPC_LOAD(row + ix + VPC_NR/2)); }
        else memcpy(d, row + ix, n * sizeof *d);
    } else if (ix >= 0 && ix + (n - 1) * s < W) for (j = 0; j < n; j++) d[j] = row[ix + j*s];
    else for (j = 0; j < n; j++, ix += s) d[j] = ix >= 0 && ix < W ? row[ix] : 0;
}

/* d[i] = input of output pixel l+i (counted over the Ho x Wo plane) for one kernel element, i < n */
static void VPC_N(vpc_run_of)(const VPC_T *Xc, Py_ssize_t dy, Py_ssize_t dx, Py_ssize_t l, Py_ssize_t n, VPC_T *d) {
    Py_ssize_t oh = l / vpc.Wo, ow = l % vpc.Wo, m;
    for (; n > 0; n -= m, d += m, oh++, ow = 0) {
        Py_ssize_t iy = oh * vpc.sh + dy; m = vpc.Wo - ow < n ? vpc.Wo - ow : n;
        if (iy < 0 || iy >= vpc.H) memset(d, 0, m * sizeof *d);
        else VPC_N(vpc_take)(Xc + iy * vpc.W, ow * vpc.sw + dx, d, m);
    }
}

static void VPC_N(vpc_fwd)(Py_ssize_t task) {               /* vpc_step panels of one group of one image */
    Py_ssize_t L = (Py_ssize_t)vpc.Ho * vpc.Wo, np = (L + VPC_NR - 1) / VPC_NR, per = (np + vpc_step - 1) / vpc_step, ng = task / per, l0 = (task % per) * vpc_step * VPC_NR;
    Py_ssize_t l1 = l0 + (Py_ssize_t)vpc_step * VPC_NR < L ? l0 + (Py_ssize_t)vpc_step * VPC_NR : L, n = ng / vpc.g, g = ng % vpc.g, HW = (Py_ssize_t)vpc.H * vpc.W, K = vpc_K, pc, l, k;
    const VPC_T *X = (const VPC_T*)vpc_x + (n * vpc.C + g * vpc_cg) * HW, *A = (const VPC_T*)vpc_w + g * vpc_cog * K;
    VPC_T *Y = (VPC_T*)vpc_y + (n * vpc.Co + g * vpc_cog) * L, B[VPC_KC * VPC_NR], tmp[6 * VPC_NR]; int i, j, r;
    for (pc = 0; pc < K; pc += VPC_KC) {
        Py_ssize_t kc = K - pc < VPC_KC ? K - pc : VPC_KC;
        for (l = l0; l < l1; l += VPC_NR) {
            int nr = l1 - l < VPC_NR ? (int)(l1 - l) : VPC_NR, one = l % vpc.Wo + nr <= vpc.Wo;
            int x = (int)(pc % vpc.kw), y = (int)(pc / vpc.kw % vpc.kh); Py_ssize_t c = pc / vpc.kw / vpc.kh, by = l / vpc.Wo * vpc.sh - vpc.ph, bx = l % vpc.Wo * vpc.sw - vpc.pw; VPC_T *b = B;
            if (one && vpc.sw == 1 && nr == VPC_NR && K <= 81 && vpc_cog < 6 && by >= 0 && by + (vpc.kh - 1) * vpc.dh < vpc.H && bx >= 0 && bx + (vpc.kw - 1) * vpc.dw + VPC_NR <= vpc.W) {
                for (i = 0; i < vpc_cog; i++) {             /* few outputs: read the inputs in place */
                    VPC_V s = VPC_ZERO(), t = VPC_ZERO(); const VPC_T *w = A + i * K, *Xc = X + by * vpc.W + bx;
                    for (c = 0; c < vpc_cg; c++, Xc += HW) for (y = 0; y < vpc.kh; y++) for (x = 0; x < vpc.kw; x++) {
                        const VPC_T *q = Xc + (Py_ssize_t)y * vpc.dh * vpc.W + (Py_ssize_t)x * vpc.dw; VPC_V v = VPC_BC(w++); s = VPC_FMA(v, VPC_LOAD(q), s); t = VPC_FMA(v, VPC_LOAD(q + VPC_NR/2), t);
                    }
                    VPC_STORE(Y + i * L + l, s); VPC_STORE(Y + i * L + l + VPC_NR/2, t);
                }
                continue;
            }
            for (k = 0; k < kc; k++, b += VPC_NR) {
                if (one) {
                    Py_ssize_t iy = by + (Py_ssize_t)y * vpc.dh;
                    if (iy < 0 || iy >= vpc.H) memset(b, 0, VPC_NR * sizeof *b); else VPC_N(vpc_take)(X + c * HW + iy * vpc.W, bx + (Py_ssize_t)x * vpc.dw, b, nr);
                } else VPC_N(vpc_run_of)(X + c * HW, (Py_ssize_t)y * vpc.dh - vpc.ph, (Py_ssize_t)x * vpc.dw - vpc.pw, l, nr, b);
                for (j = nr; j < VPC_NR; j++) b[j] = 0;
                if (++x == vpc.kw) { x = 0; if (++y == vpc.kh) { y = 0; c++; } }
            }
            for (i = 0; i < vpc_cog; i += 6) {
                int mr = vpc_cog - i < 6 ? vpc_cog - i : 6; VPC_T *C = Y + i * L + l;
                if (nr == VPC_NR) VPC_N(vpc_kern)(mr, kc, A + i * K + pc, K, B, C, L, pc > 0);
                else {
                    VPC_N(vpc_kern)(mr, kc, A + i * K + pc, K, B, tmp, VPC_NR, 0);
                    for (r = 0; r < mr; r++) for (j = 0; j < nr; j++) C[r*L + j] = pc ? C[r*L + j] + tmp[r*VPC_NR + j] : tmp[r*VPC_NR + j];
                }
            }
        }
    }
}

static void VPC_N(vpc_bwx)(Py_ssize_t task) {               /* vpc_pack: the weights, each group transposed to (K, Co/groups) */
    Py_ssize_t per = (vpc_cg + vpc_step - 1) / vpc_step, ng = task / per, c0 = (task % per) * vpc_step, c1 = c0 + vpc_step < vpc_cg ? c0 + vpc_step : vpc_cg;
    Py_ssize_t n = ng / vpc.g, g = ng % vpc.g, HW = (Py_ssize_t)vpc.H * vpc.W, L = (Py_ssize_t)vpc.Ho * vpc.Wo, kk = (Py_ssize_t)vpc.kh * vpc.kw, pc, oh, ow, k, p;
    VPC_T *X = (VPC_T*)vpc_x + (n * vpc.C + g * vpc_cg) * HW, B[VPC_KC * VPC_NR], tmp[6 * VPC_NR];
    const VPC_T *A = (const VPC_T*)vpc_pack + g * vpc_K * vpc_cog, *Y = (const VPC_T*)vpc_y + (n * vpc.Co + g * vpc_cog) * L; int j, r;
    memset(X + c0 * HW, 0, (c1 - c0) * HW * sizeof *X);
    for (pc = 0; pc < vpc_cog; pc += VPC_KC) {
        Py_ssize_t kc = vpc_cog - pc < VPC_KC ? vpc_cog - pc : VPC_KC;
        for (oh = 0; oh < vpc.Ho; oh++) for (ow = 0; ow < vpc.Wo; ow += VPC_NR) {
            int nr = vpc.Wo - ow < VPC_NR ? (int)(vpc.Wo - ow) : VPC_NR;
            for (p = 0; p < kc; p++) {
                const VPC_T *s = Y + (pc + p) * L + oh * vpc.Wo + ow; VPC_T *b = B + p * VPC_NR;
                if (nr == VPC_NR) { VPC_STORE(b, VPC_LOAD(s)); VPC_STORE(b + VPC_NR/2, VPC_LOAD(s + VPC_NR/2)); }
                else for (j = 0; j < VPC_NR; j++) b[j] = j < nr ? s[j] : 0;
            }
            for (k = c0 * kk; k < c1 * kk; k += 6) {
                int mr = c1 * kk - k < 6 ? (int)(c1 * kk - k) : 6;
                VPC_N(vpc_kern)(mr, kc, A + k * vpc_cog + pc, vpc_cog, B, tmp, VPC_NR, 0);
                for (r = 0; r < mr; r++) {
                    Py_ssize_t q = k + r, iy = oh * vpc.sh - vpc.ph + q / vpc.kw % vpc.kh * vpc.dh, ix = ow * vpc.sw - vpc.pw + q % vpc.kw * vpc.dw;
                    VPC_T *d; const VPC_T *t = tmp + r * VPC_NR;
                    if (iy < 0 || iy >= vpc.H) continue;
                    d = X + q / kk * HW + iy * vpc.W;
                    if (vpc.sw == 1 && nr == VPC_NR && ix >= 0 && ix + VPC_NR <= vpc.W) {
                        d += ix; VPC_STORE(d, VPC_ADD(VPC_LOAD(d), VPC_LOAD(t))); d += VPC_NR/2; VPC_STORE(d, VPC_ADD(VPC_LOAD(d), VPC_LOAD(t + VPC_NR/2)));
                    } else for (j = 0; j < nr; j++, ix += vpc.sw) if (ix >= 0 && ix < vpc.W) d[ix] += t[j];
                }
            }
        }
    }
}

static void VPC_N(vpc_bww_pack)(Py_ssize_t task) {          /* vpc_pack: Y by (n, group, panel of NR channels, pixel, channel) */
    Py_ssize_t per = (vpc_cog + VPC_NR - 1) / VPC_NR, ng = task / per, q = task % per, n = ng / vpc.g, g = ng % vpc.g, L = (Py_ssize_t)vpc.Ho * vpc.Wo, l; int j;
    const VPC_T *Y = (const VPC_T*)vpc_y + (n * vpc.Co + g * vpc_cog + q * VPC_NR) * L; VPC_T *d = (VPC_T*)vpc_pack + task * VPC_NR * L;
    int nr = vpc_cog - q * VPC_NR < VPC_NR ? (int)(vpc_cog - q * VPC_NR) : VPC_NR;
    for (j = 0; j < VPC_NR; j++) if (j < nr) for (l = 0; l < L; l++) d[l*VPC_NR + j] = Y[j*L + l]; else for (l = 0; l < L; l++) d[l*VPC_NR + j] = 0;
}
static void VPC_N(vpc_bww)(Py_ssize_t task) {
    Py_ssize_t per = (vpc_K + 5) / 6, g = task / per, k0 = (task % per) * 6, L = (Py_ssize_t)vpc.Ho * vpc.Wo, HW = (Py_ssize_t)vpc.H * vpc.W, np = (vpc_cog + VPC_NR - 1) / VPC_NR, n, l0, l, q;
    int mr = vpc_K - k0 < 6 ? (int)(vpc_K - k0) : 6, r, j, first = 1; VPC_T A[6 * VPC_KC], stk[6 * 64], *acc = stk; VPC_T *D = (VPC_T*)vpc_w + g * vpc_cog * vpc_K;
    if (np * VPC_NR > 64 && !(acc = (VPC_T*)malloc(6 * np * VPC_NR * sizeof *acc))) { vpc_nomem = 1; return; }
    for (n = 0; n < vpc.N; n++) for (l0 = 0; l0 < L; l0 += VPC_KC) {
        Py_ssize_t kc = L - l0 < VPC_KC ? L - l0 : VPC_KC;
        for (r = 0; r < mr; r++) {
            Py_ssize_t k = k0 + r, dy = k / vpc.kw % vpc.kh * vpc.dh - vpc.ph, dx = k % vpc.kw * vpc.dw - vpc.pw, m;
            const VPC_T *X = (const VPC_T*)vpc_x + (n * vpc.C + g * vpc_cg + k / vpc.kw / vpc.kh) * HW;
            for (l = 0; l < kc; l += m) {
                Py_ssize_t oh = (l0 + l) / vpc.Wo, ow = (l0 + l) % vpc.Wo, iy = oh * vpc.sh + dy; m = vpc.Wo - ow; if (m > kc - l) m = kc - l;
                if (iy < 0 || iy >= vpc.H) memset(A + r * VPC_KC + l, 0, m * sizeof *A);
                else VPC_N(vpc_take)(X + iy * vpc.W, ow * vpc.sw + dx, A + r * VPC_KC + l, m);
            }
        }
        for (q = 0; q < np; q++) VPC_N(vpc_kern)(mr, kc, A, VPC_KC, (VPC_T*)vpc_pack + (((n * vpc.g + g) * np + q) * L + l0) * VPC_NR, acc + q * VPC_NR, np * VPC_NR, !first);
        first = 0;
    }
    for (r = 0; r < mr; r++) for (j = 0; j < vpc_cog; j++) D[j * (Py_ssize_t)vpc_K + k0 + r] = acc[r * np * VPC_NR + j];
    if (acc != stk) free(acc);
}

/* The same by blocks of pixels: part t of VPC_PARTS sums its blocks into its own (K, Co) array, and the
 * parts are then added in order, so the result does not depend on which thread ran what. */
static void VPC_N(vpc_bwb)(Py_ssize_t t) {
    Py_ssize_t L = (Py_ssize_t)vpc.Ho * vpc.Wo, HW = (Py_ssize_t)vpc.H * vpc.W, nb = (L + VPC_KC - 1) / VPC_KC, all = nb * vpc.N, b0 = t * all / VPC_PARTS, b1 = (t + 1) * all / VPC_PARTS, b, g, q, l, k0;
    Py_ssize_t np = (vpc_cog + VPC_NR - 1) / VPC_NR, cw = np * VPC_NR; int r, j; VPC_T A[6 * VPC_KC], *acc = (VPC_T*)vpc_pack + t * vpc.g * vpc_K * cw, *B = (VPC_T*)malloc(VPC_KC * cw * sizeof *B);
    if (!B) { vpc_nomem = 1; return; }
    memset(acc, 0, vpc.g * vpc_K * cw * sizeof *acc);
    for (b = b0; b < b1; b++) for (g = 0; g < vpc.g; g++) {
        Py_ssize_t n = b / nb, l0 = b % nb * VPC_KC, kc = L - l0 < VPC_KC ? L - l0 : VPC_KC; const VPC_T *Y = (const VPC_T*)vpc_y + (n * vpc.Co + g * vpc_cog) * L + l0, *X = (const VPC_T*)vpc_x + (n * vpc.C + g * vpc_cg) * HW;
        for (q = 0; q < np; q++) {
            int nr = vpc_cog - q * VPC_NR < VPC_NR ? (int)(vpc_cog - q * VPC_NR) : VPC_NR; VPC_T *d = B + q * VPC_NR * kc;
            for (j = 0; j < VPC_NR; j++) { const VPC_T *s = Y + (q * VPC_NR + j) * L; if (j < nr) for (l = 0; l < kc; l++) d[l*VPC_NR + j] = s[l]; else for (l = 0; l < kc; l++) d[l*VPC_NR + j] = 0; }
        }
        for (k0 = 0; k0 < vpc_K; k0 += 6) {
            int mr = vpc_K - k0 < 6 ? (int)(vpc_K - k0) : 6;
            for (r = 0; r < mr; r++) { Py_ssize_t k = k0 + r; VPC_N(vpc_run_of)(X + k / vpc.kw / vpc.kh * HW, k / vpc.kw % vpc.kh * vpc.dh - vpc.ph, k % vpc.kw * vpc.dw - vpc.pw, l0, kc, A + r * VPC_KC); }
            for (q = 0; q < np; q++) VPC_N(vpc_kern)(mr, kc, A, VPC_KC, B + q * VPC_NR * kc, acc + (g * vpc_K + k0) * cw + q * VPC_NR, cw, 1);
        }
    }
    free(B);
}
static void VPC_N(vpc_bwb_sum)(Py_ssize_t i) {              /* output channel i */
    Py_ssize_t g = i / vpc_cog, j = i % vpc_cog, cw = (vpc_cog + VPC_NR - 1) / VPC_NR * VPC_NR, k, t; VPC_T *D = (VPC_T*)vpc_w + i * vpc_K;
    for (t = 0; t < VPC_PARTS; t++) {
        const VPC_T *a = (const VPC_T*)vpc_pack + (t * vpc.g + g) * vpc_K * cw + j;
        if (t) for (k = 0; k < vpc_K; k++) D[k] += a[k * cw]; else for (k = 0; k < vpc_K; k++) D[k] = a[k * cw];
    }
}
static void VPC_N(vpc_bwd1)(Py_ssize_t g) {                 /* one input and one output channel per group */
    Py_ssize_t L = (Py_ssize_t)vpc.Ho * vpc.Wo, HW = (Py_ssize_t)vpc.H * vpc.W, n, oh, j, k; VPC_T *D = (VPC_T*)vpc_w + g * vpc_K;
    for (k = 0; k < vpc_K; k++) {
        VPC_V a = VPC_ZERO(), b = VPC_ZERO(); VPC_T s = 0, t[VPC_NR/2];
        Py_ssize_t dx = k % vpc.kw * vpc.dw - vpc.pw, j0 = dx < 0 ? (-dx + vpc.sw - 1) / vpc.sw : 0, j1 = vpc.W - 1 - dx < 0 ? 0 : (vpc.W - 1 - dx) / vpc.sw + 1; if (j1 > vpc.Wo) j1 = vpc.Wo;
        for (n = 0; n < vpc.N; n++) for (oh = 0; oh < vpc.Ho; oh++) {
            Py_ssize_t iy = oh * vpc.sh + k / vpc.kw * vpc.dh - vpc.ph; const VPC_T *x, *y;
            if (iy < 0 || iy >= vpc.H) continue;
            x = (const VPC_T*)vpc_x + (n * vpc.C + g) * HW + iy * vpc.W; y = (const VPC_T*)vpc_y + (n * vpc.Co + g) * L + oh * vpc.Wo; j = j0;
            if (vpc.sw == 1) for (; j + VPC_NR <= j1; j += VPC_NR) { a = VPC_FMA(VPC_LOAD(x + dx + j), VPC_LOAD(y + j), a); b = VPC_FMA(VPC_LOAD(x + dx + j + VPC_NR/2), VPC_LOAD(y + j + VPC_NR/2), b); }
            for (; j < j1; j++) s += x[dx + j * vpc.sw] * y[j];
        }
        VPC_STORE(t, VPC_ADD(a, b)); for (j = 0; j < VPC_NR/2; j++) s += t[j];
        D[k] = s;
    }
}

static void VPC_N(vpc_forward)(double work) {
    Py_ssize_t np = ((Py_ssize_t)vpc.Ho * vpc.Wo + VPC_NR - 1) / VPC_NR, ng = (Py_ssize_t)vpc.N * vpc.g; double one = (double)VPC_NR * vpc_K * vpc_cog;
    vpc_step = one < 200000.0 ? (int)(200000.0 / one) + 1 : 1; if (vpc_step > np) vpc_step = (int)np;
    vpc_run(VPC_N(vpc_fwd), ng * ((np + vpc_step - 1) / vpc_step), work);
}

static int VPC_N(vpc_conv)(int mode) {
    Py_ssize_t L = (Py_ssize_t)vpc.Ho * vpc.Wo, ng = (Py_ssize_t)vpc.N * vpc.g; double work = (double)ng * L * vpc_K * vpc_cog;
    if (mode == 0) VPC_N(vpc_forward)(work);
    else if (mode == 1 && vpc.sh == 1 && vpc.sw == 1 && (vpc_cg >= 4 || vpc_cog == 1)) {     /* a convolution of Y with the weights turned by 180 degrees */
        Py_ssize_t g, i, c, k, kk = (Py_ssize_t)vpc.kh * vpc.kw, K = vpc_K, cg = vpc_cg, cog = vpc_cog; const VPC_T *w = (const VPC_T*)vpc_w; VPC_T *t = (VPC_T*)malloc((size_t)vpc.Co * K * sizeof *t); vpc_dims d = vpc; void *x = vpc_x;
        if (!t) return 0;
        for (g = 0; g < d.g; g++) for (i = 0; i < cog; i++) for (c = 0; c < cg; c++) for (k = 0; k < kk; k++) t[((g * cg + c) * cog + i) * kk + kk - 1 - k] = w[((g * cog + i) * cg + c) * kk + k];
        vpc.C = d.Co; vpc.Co = d.C; vpc.H = d.Ho; vpc.W = d.Wo; vpc.Ho = d.H; vpc.Wo = d.W; vpc.ph = d.dh * (d.kh - 1) - d.ph; vpc.pw = d.dw * (d.kw - 1) - d.pw;
        vpc_cg = (int)cog; vpc_cog = (int)cg; vpc_K = (int)(cog * kk); vpc_x = vpc_y; vpc_y = x; vpc_w = t;
        VPC_N(vpc_forward)((double)d.N * d.g * d.H * d.W * vpc_K * vpc_cog); free(t);
    } else if (mode == 1) {
        Py_ssize_t g, i, k; const VPC_T *w = (const VPC_T*)vpc_w; VPC_T *t = (VPC_T*)malloc((size_t)vpc.Co * vpc_K * sizeof *t);
        if (!t) return 0;
        for (g = 0; g < vpc.g; g++) for (i = 0; i < vpc_cog; i++) for (k = 0; k < vpc_K; k++) t[(g * vpc_K + k) * vpc_cog + i] = w[(g * vpc_cog + i) * vpc_K + k];
        vpc_pack = t; vpc_step = vpc_cg / (ng >= 16 ? 2 : (int)(32 / ng)); if (vpc_step < 1) vpc_step = 1;
        vpc_run(VPC_N(vpc_bwx), ng * ((vpc_cg + vpc_step - 1) / vpc_step), work); free(t);
    } else if (vpc_cg == 1 && vpc_cog == 1) vpc_run(VPC_N(vpc_bwd1), vpc.g, work);
    else if ((double)ng * L * vpc_cog * sizeof(VPC_T) > 1e6 && (double)VPC_PARTS * vpc_K * (vpc.Co + vpc.g * (double)VPC_NR) * sizeof(VPC_T) < 1.6e7) {
        if (!(vpc_pack = malloc((size_t)(VPC_PARTS * vpc.g * (Py_ssize_t)vpc_K * ((vpc_cog + VPC_NR - 1) / VPC_NR * VPC_NR)) * sizeof(VPC_T)))) return 0;
        vpc_run(VPC_N(vpc_bwb), VPC_PARTS, work); vpc_run(VPC_N(vpc_bwb_sum), vpc.Co, (double)VPC_PARTS * vpc.Co * vpc_K); free(vpc_pack);
        if (vpc_nomem) { vpc_nomem = 0; return 0; }
    } else {
        Py_ssize_t np = (vpc_cog + VPC_NR - 1) / VPC_NR; vpc_pack = malloc((size_t)(ng * np * VPC_NR * L) * sizeof(VPC_T));
        if (!vpc_pack) return 0;
        vpc_run(VPC_N(vpc_bww_pack), ng * np, (double)ng * np * VPC_NR * L);
        vpc_run(VPC_N(vpc_bww), (Py_ssize_t)vpc.g * ((vpc_K + 5) / 6), work); free(vpc_pack);
        if (vpc_nomem) { vpc_nomem = 0; return 0; }
    }
    return 1;
}

static void VPC_N(vpc_pool)(Py_ssize_t row) {
    Py_ssize_t H = vpc.H, W = vpc.W, i, j, y, x; int op = vpc.g;
    VPC_T *X = (VPC_T*)vpc_x + row * H * W, *Y = (VPC_T*)vpc_y + row * vpc.Ho * vpc.Wo; int64_t *I = op == 0 ? (int64_t*)vpc_pack + row * vpc.Ho * vpc.Wo : NULL;
    if (op == 2) memset(X, 0, H * W * sizeof *X);
    for (i = 0; i < vpc.Ho; i++) {
        Py_ssize_t y0 = i * vpc.sh - vpc.ph, y1 = y0 + (Py_ssize_t)(vpc.kh - 1) * vpc.dh; while (y0 < 0) y0 += vpc.dh; if (y1 >= H) y1 = H - 1;
        for (j = 0; j < vpc.Wo; j++) {
            Py_ssize_t x0 = j * vpc.sw - vpc.pw, x1 = x0 + (Py_ssize_t)(vpc.kw - 1) * vpc.dw; while (x0 < 0) x0 += vpc.dw; if (x1 >= W) x1 = W - 1;
            if (op == 0) {
                VPC_T b = 0; Py_ssize_t at = -1;
                for (y = y0; y <= y1; y += vpc.dh) for (x = x0; x <= x1; x += vpc.dw) { VPC_T v = X[y*W + x]; if (at < 0 || v > b || (v != v && b == b)) { b = v; at = y*W + x; } }
                *Y++ = b; *I++ = at < 0 ? 0 : at;
            } else if (op == 1) {
                VPC_T s = 0; for (y = y0; y <= y1; y += vpc.dh) for (x = x0; x <= x1; x += vpc.dw) s += X[y*W + x];
                *Y++ = s;
            } else {
                VPC_T g = *Y++; for (y = y0; y <= y1; y += vpc.dh) for (x = x0; x <= x1; x += vpc.dw) X[y*W + x] += g;
            }
        }
    }
}
#endif
