/* _vp_prep: preprocessing kernels on row-major float64 matrices (NaN is "missing" and is skipped by the statistics).
 *
 *   colstats(X, n, p)                      -> bytes 5 x p: count of non-NaN, mean, population variance, min, max
 *   quantiles(X, n, p, qs[, method])       -> bytes p x len(qs): per-column quantiles, NaN skipped; method 0 linear
 *                                             (numpy's default), 1 averaged_inverted_cdf
 *   affine(X, n, p, shift, scale, inv)     -> bytes n x p: (x - shift_j) / scale_j, or x * scale_j + shift_j when inv
 *   fillnan(X, n, p, vals)                 -> bytes n x p: NaN in column j replaced by vals_j
 *   csr_dense(data, indices, indptr, n, p) -> bytes n x p (int32 indices, int64 indptr; duplicates are summed)
 *   csr_normalize(data*, indptr, n, norm)  -> None: rows scaled in place to unit l2 (norm 2), l1 (1) or max (0) norm
 *   csr_matvec(data, indices, indptr, n, p, W, k) -> bytes n x k: sparse X (n x p) times dense W (p x k)
 *   csr_tmatvec(data, indices, indptr, n, p, R, k) -> bytes p x k: X^T R, R n x k
 */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef Py_ssize_t ix;

static int getbuf(PyObject *o, Py_buffer *b, ix bytes, const char *what, int writable) {
    if (PyObject_GetBuffer(o, b, writable ? (PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) : PyBUF_C_CONTIGUOUS) < 0) return -1;
    if (b->len < bytes) { PyErr_Format(PyExc_ValueError, "%s holds %zd bytes, %zd needed", what, b->len, bytes); PyBuffer_Release(b); return -1; }
    return 0;
}

static PyObject *py_colstats(PyObject *self, PyObject *args) {
    PyObject *xo; ix n, p;
    if (!PyArg_ParseTuple(args, "Onn", &xo, &n, &p)) return NULL;
    Py_buffer bx;
    if (getbuf(xo, &bx, n * p * 8, "X", 0) < 0) return NULL;
    PyObject *res = PyBytes_FromStringAndSize(NULL, 5 * p * 8);
    if (!res) { PyBuffer_Release(&bx); return NULL; }
    const double *X = bx.buf; double *o = (double *)PyBytes_AS_STRING(res);
    Py_BEGIN_ALLOW_THREADS
    double *cnt = o, *mu = o + p, *var = o + 2 * p, *mn = o + 3 * p, *mx = o + 4 * p;
    ix i, j;
    for (j = 0; j < p; j++) { cnt[j] = 0; mu[j] = 0; var[j] = 0; mn[j] = INFINITY; mx[j] = -INFINITY; }
    for (i = 0; i < n; i++) {
        const double *r = X + i * p;
        for (j = 0; j < p; j++) {
            double v = r[j];
            if (v != v) continue;
            cnt[j] += 1; mu[j] += v;
            if (v < mn[j]) mn[j] = v;
            if (v > mx[j]) mx[j] = v;
        }
    }
    for (j = 0; j < p; j++) mu[j] = cnt[j] > 0 ? mu[j] / cnt[j] : NAN;
    for (i = 0; i < n; i++) {               /* two-pass variance, as numpy computes it */
        const double *r = X + i * p;
        for (j = 0; j < p; j++) { double v = r[j]; if (v == v) { double d = v - mu[j]; var[j] += d * d; } }
    }
    for (j = 0; j < p; j++) {
        var[j] = cnt[j] > 0 ? var[j] / cnt[j] : NAN;
        if (cnt[j] == 0) { mn[j] = NAN; mx[j] = NAN; }
    }
    Py_END_ALLOW_THREADS
    PyBuffer_Release(&bx);
    return res;
}

static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }

static PyObject *py_quantiles(PyObject *self, PyObject *args) {
    PyObject *xo, *qo; ix n, p; int method = 0;
    if (!PyArg_ParseTuple(args, "OnnO|i", &xo, &n, &p, &qo, &method)) return NULL;
    Py_buffer bx, bq;
    if (getbuf(xo, &bx, n * p * 8, "X", 0) < 0) return NULL;
    if (getbuf(qo, &bq, 0, "qs", 0) < 0) { PyBuffer_Release(&bx); return NULL; }
    ix nq = bq.len / 8;
    PyObject *res = PyBytes_FromStringAndSize(NULL, p * nq * 8);
    double *col = res ? malloc((n ? n : 1) * p * sizeof(double)) : NULL;
    if (!res || !col) { Py_XDECREF(res); PyBuffer_Release(&bx); PyBuffer_Release(&bq); return res ? PyErr_NoMemory() : NULL; }
    const double *X = bx.buf, *q = bq.buf; double *o = (double *)PyBytes_AS_STRING(res);
    Py_BEGIN_ALLOW_THREADS
    ix j;
    #pragma omp parallel for schedule(dynamic) if (n * p > 200000)
    for (j = 0; j < p; j++) {
        double *c = col + j * n; ix m = 0, i, t;
        for (i = 0; i < n; i++) { double v = X[i * p + j]; if (v == v) c[m++] = v; }
        qsort(c, m, sizeof(double), cmpd);
        for (t = 0; t < nq; t++) {
            if (!m) { o[j * nq + t] = NAN; continue; }
            if (method == 1) {             /* averaged inverted cdf: x[ceil(g) - 1], averaged with the next one when g is whole */
                double g = q[t] * (double)m; double fl = floor(g); ix k = (ix)fl;
                if (g == fl) { ix a = k - 1 < 0 ? 0 : k - 1, b = k > m - 1 ? m - 1 : k; o[j * nq + t] = 0.5 * (c[a] + c[b]); }
                else o[j * nq + t] = c[k > m - 1 ? m - 1 : k];
                continue;
            }
            double pos = q[t] * (double)(m - 1); ix lo = (ix)floor(pos); ix hi = lo + 1 < m ? lo + 1 : lo;
            double f = pos - (double)lo;
            o[j * nq + t] = c[lo] + (c[hi] - c[lo]) * f;
        }
    }
    Py_END_ALLOW_THREADS
    free(col);
    PyBuffer_Release(&bx); PyBuffer_Release(&bq);
    return res;
}

static PyObject *py_affine(PyObject *self, PyObject *args) {
    PyObject *xo, *so, *co; ix n, p; int inv;
    if (!PyArg_ParseTuple(args, "OnnOOi", &xo, &n, &p, &so, &co, &inv)) return NULL;
    Py_buffer bx, bs, bc;
    if (getbuf(xo, &bx, n * p * 8, "X", 0) < 0) return NULL;
    if (getbuf(so, &bs, p * 8, "shift", 0) < 0) { PyBuffer_Release(&bx); return NULL; }
    if (getbuf(co, &bc, p * 8, "scale", 0) < 0) { PyBuffer_Release(&bx); PyBuffer_Release(&bs); return NULL; }
    PyObject *res = PyBytes_FromStringAndSize(NULL, n * p * 8);
    if (res) {
        const double *X = bx.buf, *s = bs.buf, *c = bc.buf; double *o = (double *)PyBytes_AS_STRING(res);
        Py_BEGIN_ALLOW_THREADS
        ix i, j;
        #pragma omp parallel for private(j) if (n * p > 200000)
        for (i = 0; i < n; i++) {
            const double *r = X + i * p; double *w = o + i * p;
            if (inv) for (j = 0; j < p; j++) w[j] = r[j] * c[j] + s[j];
            else for (j = 0; j < p; j++) w[j] = (r[j] - s[j]) / c[j];
        }
        Py_END_ALLOW_THREADS
    }
    PyBuffer_Release(&bx); PyBuffer_Release(&bs); PyBuffer_Release(&bc);
    return res;
}

static PyObject *py_fillnan(PyObject *self, PyObject *args) {
    PyObject *xo, *vo; ix n, p;
    if (!PyArg_ParseTuple(args, "OnnO", &xo, &n, &p, &vo)) return NULL;
    Py_buffer bx, bv;
    if (getbuf(xo, &bx, n * p * 8, "X", 0) < 0) return NULL;
    if (getbuf(vo, &bv, p * 8, "vals", 0) < 0) { PyBuffer_Release(&bx); return NULL; }
    PyObject *res = PyBytes_FromStringAndSize(NULL, n * p * 8);
    if (res) {
        const double *X = bx.buf, *v = bv.buf; double *o = (double *)PyBytes_AS_STRING(res);
        Py_BEGIN_ALLOW_THREADS
        ix i, j;
        for (i = 0; i < n * p; i += p)
            for (j = 0; j < p; j++) { double x = X[i + j]; o[i + j] = x == x ? x : v[j]; }
        Py_END_ALLOW_THREADS
    }
    PyBuffer_Release(&bx); PyBuffer_Release(&bv);
    return res;
}

typedef struct { Py_buffer d, c, r; } Csr;

static void csr_release(Csr *s) { PyBuffer_Release(&s->d); PyBuffer_Release(&s->c); PyBuffer_Release(&s->r); }

static int csr_get(PyObject *d, PyObject *c, PyObject *r, ix n, ix p, Csr *s, int wd) {
    if (getbuf(r, &s->r, (n + 1) * 8, "indptr", 0) < 0) return -1;
    const int64_t *rp = s->r.buf; ix nnz = (ix)rp[n];
    if (getbuf(d, &s->d, nnz * 8, "data", wd) < 0) { PyBuffer_Release(&s->r); return -1; }
    if (getbuf(c, &s->c, nnz * 4, "indices", 0) < 0) { PyBuffer_Release(&s->r); PyBuffer_Release(&s->d); return -1; }
    const int *ci = s->c.buf; ix t;
    for (t = 0; t < nnz; t++) if (ci[t] < 0 || ci[t] >= p) { csr_release(s); PyErr_SetString(PyExc_ValueError, "column index out of range"); return -1; }
    return 0;
}

static PyObject *py_csr_dense(PyObject *self, PyObject *args) {
    PyObject *d, *c, *r; ix n, p; Csr s;
    if (!PyArg_ParseTuple(args, "OOOnn", &d, &c, &r, &n, &p)) return NULL;
    if (csr_get(d, c, r, n, p, &s, 0) < 0) return NULL;
    PyObject *res = PyBytes_FromStringAndSize(NULL, n * p * 8);
    if (res) {
        double *o = (double *)PyBytes_AS_STRING(res); const double *v = s.d.buf; const int *ci = s.c.buf; const int64_t *rp = s.r.buf;
        Py_BEGIN_ALLOW_THREADS
        memset(o, 0, n * p * 8);
        ix i, t;
        for (i = 0; i < n; i++) for (t = rp[i]; t < rp[i + 1]; t++) o[i * p + ci[t]] += v[t];
        Py_END_ALLOW_THREADS
    }
    csr_release(&s);
    return res;
}

static PyObject *py_csr_normalize(PyObject *self, PyObject *args) {
    PyObject *d, *r; ix n; int norm;
    if (!PyArg_ParseTuple(args, "OOni", &d, &r, &n, &norm)) return NULL;
    Py_buffer bd, br;
    if (getbuf(r, &br, (n + 1) * 8, "indptr", 0) < 0) return NULL;
    const int64_t *rp = br.buf;
    if (getbuf(d, &bd, (ix)rp[n] * 8, "data", 1) < 0) { PyBuffer_Release(&br); return NULL; }
    double *v = bd.buf;
    Py_BEGIN_ALLOW_THREADS
    ix i, t;
    for (i = 0; i < n; i++) {
        double s = 0;
        for (t = rp[i]; t < rp[i + 1]; t++) {
            double a = fabs(v[t]);
            if (norm == 2) s += a * a; else if (norm == 1) s += a; else if (a > s) s = a;
        }
        if (norm == 2) s = sqrt(s);
        if (s > 0) for (t = rp[i]; t < rp[i + 1]; t++) v[t] /= s;
    }
    Py_END_ALLOW_THREADS
    PyBuffer_Release(&bd); PyBuffer_Release(&br);
    Py_RETURN_NONE;
}

static PyObject *py_csr_matvec(PyObject *self, PyObject *args) {
    PyObject *d, *c, *r, *wo; ix n, p, k; Csr s; Py_buffer bw;
    if (!PyArg_ParseTuple(args, "OOOnnOn", &d, &c, &r, &n, &p, &wo, &k)) return NULL;
    if (csr_get(d, c, r, n, p, &s, 0) < 0) return NULL;
    if (getbuf(wo, &bw, p * k * 8, "W", 0) < 0) { csr_release(&s); return NULL; }
    PyObject *res = PyBytes_FromStringAndSize(NULL, n * k * 8);
    if (res) {
        double *o = (double *)PyBytes_AS_STRING(res); const double *v = s.d.buf, *W = bw.buf; const int *ci = s.c.buf; const int64_t *rp = s.r.buf;
        Py_BEGIN_ALLOW_THREADS
        ix i;
        #pragma omp parallel for if (n * k > 100000)
        for (i = 0; i < n; i++) {
            double *w = o + i * k; ix t, j;
            for (j = 0; j < k; j++) w[j] = 0;
            for (t = rp[i]; t < rp[i + 1]; t++) { const double *row = W + (ix)ci[t] * k; double a = v[t]; for (j = 0; j < k; j++) w[j] += a * row[j]; }
        }
        Py_END_ALLOW_THREADS
    }
    csr_release(&s); PyBuffer_Release(&bw);
    return res;
}

static PyObject *py_csr_tmatvec(PyObject *self, PyObject *args) {
    PyObject *d, *c, *r, *ro; ix n, p, k; Csr s; Py_buffer bR;
    if (!PyArg_ParseTuple(args, "OOOnnOn", &d, &c, &r, &n, &p, &ro, &k)) return NULL;
    if (csr_get(d, c, r, n, p, &s, 0) < 0) return NULL;
    if (getbuf(ro, &bR, n * k * 8, "R", 0) < 0) { csr_release(&s); return NULL; }
    PyObject *res = PyBytes_FromStringAndSize(NULL, p * k * 8);
    if (res) {
        double *o = (double *)PyBytes_AS_STRING(res); const double *v = s.d.buf, *R = bR.buf; const int *ci = s.c.buf; const int64_t *rp = s.r.buf;
        Py_BEGIN_ALLOW_THREADS
        memset(o, 0, p * k * 8);
        ix i, t, j;
        for (i = 0; i < n; i++) {
            const double *ri = R + i * k;
            for (t = rp[i]; t < rp[i + 1]; t++) { double *w = o + (ix)ci[t] * k; double a = v[t]; for (j = 0; j < k; j++) w[j] += a * ri[j]; }
        }
        Py_END_ALLOW_THREADS
    }
    csr_release(&s); PyBuffer_Release(&bR);
    return res;
}

static PyMethodDef methods[] = {
    {"colstats", py_colstats, METH_VARARGS, "NaN-skipping column count, mean, variance, min, max."},
    {"quantiles", py_quantiles, METH_VARARGS, "NaN-skipping column quantiles."},
    {"affine", py_affine, METH_VARARGS, "Per-column (x - shift) / scale."},
    {"fillnan", py_fillnan, METH_VARARGS, "Replace NaN per column."},
    {"csr_dense", py_csr_dense, METH_VARARGS, "CSR to dense."},
    {"csr_normalize", py_csr_normalize, METH_VARARGS, "Row-normalize CSR data in place."},
    {"csr_matvec", py_csr_matvec, METH_VARARGS, "CSR times dense."},
    {"csr_tmatvec", py_csr_tmatvec, METH_VARARGS, "CSR transpose times dense."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_vp_prep", "vectorphile preprocessing kernels", -1, methods};

PyMODINIT_FUNC PyInit__vp_prep(void) { return PyModule_Create(&module); }
