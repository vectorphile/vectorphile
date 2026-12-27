/* _vp_spa: spatial algorithms for vectorphile.spatial.
 *   cdist / pdist    distance matrices for every scipy.spatial.distance metric, parallel over rows
 *   kd_build / kd_knn / kd_radius   k-d tree (sliding midpoint), parallel over queries
 *   delaunay2        2-D Delaunay triangulation: Bowyer-Watson with ghost triangles and exact predicates
 *   hull             quickhull in any dimension (simplicial facets) */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <float.h>
#include <stdlib.h>
#include <string.h>
typedef Py_ssize_t S;

static int getbuf(PyObject *o, Py_buffer *b, S need, const char *name) {
    if (PyObject_GetBuffer(o, b, PyBUF_C_CONTIGUOUS) < 0) return -1;
    if (b->len < need) { PyErr_Format(PyExc_ValueError, "%s: buffer has %zd bytes, %zd needed", name, b->len, need); PyBuffer_Release(b); return -1; }
    return 0;
}

/* ---------------------------------------------------------------- distances */
enum { SQEUCLID, CITYBLOCK, MINKOWSKI, CHEBYSHEV, COSINE, BRAYCURTIS, CANBERRA, HAMMING, JACCARD, MAHAL, JS,
       DICE, ROGERS, RUSSELL, SOKALSNEATH, YULE, EUCLID };

static double pairdist(const double *a, const double *b, S p, int m, double q, const double *w, double na, double nb) {
    double s = 0, t = 0; S i;
    switch (m) {
    case SQEUCLID: case EUCLID:
        if (w) for (i = 0; i < p; i++) { double d = a[i] - b[i]; s += w[i] * d * d; }
        else for (i = 0; i < p; i++) { double d = a[i] - b[i]; s += d * d; }
        return m == EUCLID ? sqrt(s) : s;
    case CITYBLOCK:
        if (w) for (i = 0; i < p; i++) s += w[i] * fabs(a[i] - b[i]);
        else for (i = 0; i < p; i++) s += fabs(a[i] - b[i]);
        return s;
    case MINKOWSKI:
        for (i = 0; i < p; i++) s += (w ? w[i] : 1.0) * pow(fabs(a[i] - b[i]), q);
        return pow(s, 1.0 / q);
    case CHEBYSHEV:
        for (i = 0; i < p; i++) { double d = fabs(a[i] - b[i]); if ((!w || w[i] > 0) && (d > s || d != d)) s = d; }
        return s;
    case COSINE:
        if (w) for (i = 0; i < p; i++) s += w[i] * a[i] * b[i];
        else for (i = 0; i < p; i++) s += a[i] * b[i];
        s /= na * nb;
        if (fabs(s) > 1) s = s > 0 ? 1 : -1;
        return 1 - s;
    case BRAYCURTIS:
        for (i = 0; i < p; i++) { double c = w ? w[i] : 1; s += c * fabs(a[i] - b[i]); t += c * fabs(a[i] + b[i]); }
        return s / t;
    case CANBERRA:
        for (i = 0; i < p; i++) { double d = fabs(a[i]) + fabs(b[i]); if (d > 0) s += (w ? w[i] : 1) * fabs(a[i] - b[i]) / d; else if (d != d) return d; }
        return s;
    case HAMMING:
        for (i = 0; i < p; i++) { double c = w ? w[i] : 1; s += c * (a[i] != b[i]); t += c; }
        return s / t;
    case JACCARD:
        for (i = 0; i < p; i++) { double c = w ? w[i] : 1; int nz = a[i] != 0 || b[i] != 0; s += c * ((a[i] != 0) != (b[i] != 0)); t += c * nz; }
        return t > 0 ? s / t : 0;
    case MAHAL:   /* w = VI, p x p */
        for (i = 0; i < p; i++) { const double *r = w + i * p; double u = 0; for (S j = 0; j < p; j++) u += r[j] * (a[j] - b[j]); s += u * (a[i] - b[i]); }
        return sqrt(s);
    case JS:      /* na, nb = row sums */
        for (i = 0; i < p; i++) { double x = a[i] / na, y = b[i] / nb, h = 0.5 * (x + y);
            if (x > 0) s += x * log(x / h); if (y > 0) s += y * log(y / h); }
        return sqrt((s > 0 ? s : 0) * 0.5);
    default: {
        double tt = 0, tf = 0, ft = 0, ff = 0;
        for (i = 0; i < p; i++) { double c = w ? w[i] : 1; int x = a[i] != 0, y = b[i] != 0;
            if (x && y) tt += c; else if (x) tf += c; else if (y) ft += c; else ff += c; }
        double df = tf + ft;
        if (m == DICE) return df / (2 * tt + df);
        if (m == ROGERS) return 2 * df / (tt + ff + 2 * df);
        if (m == RUSSELL) return (tt + ff + df - tt) / (tt + ff + df);
        if (m == SOKALSNEATH) return 2 * df / (tt + 2 * df);
        return tf * ft == 0 ? 0 : 2 * tf * ft / (tt * ff + tf * ft);   /* YULE */
    } }
}
static double *rownorms(const double *A, S n, S p, int m, const double *w) {
    double *r = malloc((n ? n : 1) * sizeof(double));
    if (!r) return NULL;
    for (S i = 0; i < n; i++) { double s = 0; const double *a = A + i * p;
        if (m == JS) { for (S j = 0; j < p; j++) s += a[j]; r[i] = s; }
        else { for (S j = 0; j < p; j++) s += (w ? w[j] : 1) * a[j] * a[j]; r[i] = sqrt(s); } }
    return r;
}
/* cdist(A, na, B|None, nb, p, metric, param, w|None) -> f64 bytes: na*nb, or the condensed form when B is None */
static PyObject *py_cdist(PyObject *self, PyObject *args) {
    PyObject *ao, *bo, *wo; S na, nb, p; int m; double q;
    if (!PyArg_ParseTuple(args, "OnOnnidO", &ao, &na, &bo, &nb, &p, &m, &q, &wo)) return NULL;
    Py_buffer ba, bb, bw; bb.obj = NULL; bw.obj = NULL; int self_ = bo == Py_None;
    if (getbuf(ao, &ba, na * p * 8, "XA") < 0) return NULL;
    if (!self_ && getbuf(bo, &bb, nb * p * 8, "XB") < 0) { PyBuffer_Release(&ba); return NULL; }
    if (wo != Py_None && getbuf(wo, &bw, (m == MAHAL ? p * p : p) * 8, "w") < 0) { PyBuffer_Release(&ba); if (bb.obj) PyBuffer_Release(&bb); return NULL; }
    PyObject *out = PyBytes_FromStringAndSize(NULL, (self_ ? na * (na - 1) / 2 : na * nb) * 8);
    double *nA = NULL, *nB = NULL;
    if (out) {
        const double *A = ba.buf, *B = self_ ? A : bb.buf, *W = bw.obj ? bw.buf : NULL; double *o = (double *)PyBytes_AS_STRING(out);
        int need = m == COSINE || m == JS;
        if (need) { nA = rownorms(A, na, p, m, W); nB = self_ ? nA : rownorms(B, nb, p, m, W); }
        if (need && (!nA || !nB)) { Py_CLEAR(out); PyErr_NoMemory(); }
        else {
            S i;
            Py_BEGIN_ALLOW_THREADS
            #pragma omp parallel for schedule(dynamic, 8) if ((double)na * (self_ ? na : nb) * p > 2e5)
            for (i = 0; i < na; i++) {
                S j0 = self_ ? i + 1 : 0, j1 = self_ ? na : nb;
                double *r = self_ ? o + (i * (2 * na - i - 1) / 2 - i - 1) : o + i * nb;
                for (S j = j0; j < j1; j++) r[j] = pairdist(A + i * p, B + j * p, p, m, q, W, need ? nA[i] : 0, need ? nB[j] : 0);
            }
            Py_END_ALLOW_THREADS
        }
    }
    if (nB != nA) free(nB);
    free(nA);
    PyBuffer_Release(&ba); if (bb.obj) PyBuffer_Release(&bb); if (bw.obj) PyBuffer_Release(&bw);
    return out;
}

/* ----------------------------------------------------------------- k-d tree */
typedef struct { S lo, hi, left, right; int dim; double split; } Node;
typedef struct { S n, p, nn, cap; double *X, *mn, *mx; S *id; Node *nd; } Tree;
static void tree_free(Tree *t) { if (t) { free(t->X); free(t->id); free(t->nd); free(t->mn); free(t->mx); free(t); } }
static void cap_free(PyObject *c) { tree_free(PyCapsule_GetPointer(c, "vp.kdtree")); }

static S tree_new(Tree *t, S lo, S hi) {
    if (t->nn == t->cap) { S c = t->cap * 2; Node *q = realloc(t->nd, c * sizeof(Node)); if (!q) return -1; t->nd = q; t->cap = c; }
    Node *d = &t->nd[t->nn]; d->lo = lo; d->hi = hi; d->left = d->right = -1; d->dim = 0; d->split = 0;
    return t->nn++;
}
static int tree_build(Tree *t, const double *X, S leaf) {
    S p = t->p, sp = 0, cap = 256; S *st = malloc(cap * sizeof(S));
    if (!st) return -1;
    if (tree_new(t, 0, t->n) < 0) { free(st); return -1; }
    st[sp++] = 0;
    while (sp) {
        S c = st[--sp], lo = t->nd[c].lo, hi = t->nd[c].hi;
        if (hi - lo <= leaf) continue;
        int bd = 0; double bw = -1, a = 0, b = 0;
        for (S j = 0; j < p; j++) { double mn = INFINITY, mx = -INFINITY;
            for (S i = lo; i < hi; i++) { double v = X[t->id[i] * p + j]; if (v < mn) mn = v; if (v > mx) mx = v; }
            if (mx - mn > bw) { bw = mx - mn; bd = (int)j; a = mn; b = mx; } }
        if (!(bw > 0)) continue;                         /* all duplicates */
        double s = a + (b - a) * 0.5; if (s >= b) s = a; /* left: <= s, right: > s, both non-empty */
        S i = lo, j = hi - 1;
        while (i <= j) { if (X[t->id[i] * p + bd] <= s) i++; else { S u = t->id[i]; t->id[i] = t->id[j]; t->id[j] = u; j--; } }
        S l = tree_new(t, lo, i), r = l < 0 ? -1 : tree_new(t, i, hi);
        if (r < 0) { free(st); return -1; }
        t->nd[c].left = l; t->nd[c].right = r; t->nd[c].dim = bd; t->nd[c].split = s;
        if (sp + 2 > cap) { S *q = realloc(st, (cap *= 2) * sizeof(S)); if (!q) { free(st); return -1; } st = q; }
        st[sp++] = l; st[sp++] = r;
    }
    free(st);
    return 0;
}
/* kd_build(X, n, p, leafsize) -> capsule */
static PyObject *py_kd_build(PyObject *self, PyObject *args) {
    PyObject *xo; S n, p, leaf;
    if (!PyArg_ParseTuple(args, "Onnn", &xo, &n, &p, &leaf)) return NULL;
    Py_buffer b; if (getbuf(xo, &b, n * p * 8, "data") < 0) return NULL;
    Tree *t = calloc(1, sizeof(Tree)); int bad = 1;
    if (t) {
        t->n = n; t->p = p; t->cap = 64;
        t->X = malloc((n * p + 1) * 8); t->id = malloc((n + 1) * sizeof(S)); t->nd = malloc(64 * sizeof(Node));
        t->mn = malloc((p + 1) * 8); t->mx = malloc((p + 1) * 8);
        if (t->X && t->id && t->nd && t->mn && t->mx) {
            const double *X = b.buf;
            Py_BEGIN_ALLOW_THREADS
            for (S i = 0; i < n; i++) t->id[i] = i;
            for (S j = 0; j < p; j++) { double a = INFINITY, c = -INFINITY; for (S i = 0; i < n; i++) { double v = X[i * p + j]; if (v < a) a = v; if (v > c) c = v; } t->mn[j] = a; t->mx[j] = c; }
            bad = tree_build(t, X, leaf < 1 ? 1 : leaf) < 0;
            if (!bad) for (S i = 0; i < n; i++) memcpy(t->X + i * p, X + t->id[i] * p, p * 8);
            Py_END_ALLOW_THREADS
        }
    }
    PyBuffer_Release(&b);
    if (bad) { tree_free(t); return PyErr_NoMemory(); }
    return PyCapsule_New(t, "vp.kdtree", cap_free);
}
/* norm kinds: 1, 2, 0 = infinity, 3 = general q. Distances inside the search are the q-th powers. */
typedef struct { const Tree *t; const double *x; int kind; double q; S k, m; double *d; S *ix; double bound; S *res; S nres, cres; int count_only, err; double *side; } Q;
static double term(const Q *c, double v) { v = fabs(v); return c->kind == 2 ? v * v : c->kind == 3 ? pow(v, c->q) : v; }
static double pdistq(const Q *c, const double *y) {
    const double *x = c->x; S p = c->t->p; double s = 0;
    if (c->kind == 2) { for (S j = 0; j < p; j++) { double v = x[j] - y[j]; s += v * v; } }
    else if (c->kind == 1) { for (S j = 0; j < p; j++) s += fabs(x[j] - y[j]); }
    else if (c->kind == 0) { for (S j = 0; j < p; j++) { double v = fabs(x[j] - y[j]); if (v > s) s = v; } }
    else for (S j = 0; j < p; j++) s += pow(fabs(x[j] - y[j]), c->q);
    return s;
}
#define WORSE(d1, i1, d2, i2) ((d1) > (d2) || ((d1) == (d2) && (i1) > (i2)))
static void sift(double *d, S *ix, S i, S n) {
    double v = d[i]; S w = ix[i];
    for (;;) { S c = 2 * i + 1; if (c >= n) break;
        if (c + 1 < n && WORSE(d[c + 1], ix[c + 1], d[c], ix[c])) c++;
        if (!WORSE(d[c], ix[c], v, w)) break;
        d[i] = d[c]; ix[i] = ix[c]; i = c; }
    d[i] = v; ix[i] = w;
}
static void heap_push(Q *c, double d, S id) {
    if (c->m < c->k) {
        S i = c->m++;
        while (i) { S u = (i - 1) / 2; if (!WORSE(d, id, c->d[u], c->ix[u])) break; c->d[i] = c->d[u]; c->ix[i] = c->ix[u]; i = u; }
        c->d[i] = d; c->ix[i] = id;
    } else if (WORSE(c->d[0], c->ix[0], d, id)) { c->d[0] = d; c->ix[0] = id; sift(c->d, c->ix, 0, c->k); }
}
static void res_add(Q *c, S id) {
    if (c->count_only) { c->nres++; return; }
    if (c->nres == c->cres) { S n = c->cres ? c->cres * 2 : 32; S *r = realloc(c->res, n * sizeof(S)); if (!r) { c->err = 1; return; } c->res = r; c->cres = n; }
    c->res[c->nres++] = id;
}
static void visit(Q *c, S node, double lb) {
    const Node *nd = &c->t->nd[node]; const Tree *t = c->t;
    if (nd->left < 0) {
        for (S i = nd->lo; i < nd->hi; i++) { double d = pdistq(c, t->X + i * t->p);
            if (c->k) { if (d < c->bound) heap_push(c, d, t->id[i]); }
            else if (d <= c->bound) res_add(c, t->id[i]); }
        return;
    }
    double diff = c->x[nd->dim] - nd->split; S near = diff <= 0 ? nd->left : nd->right, far = diff <= 0 ? nd->right : nd->left;
    visit(c, near, lb);
    double old = c->side[nd->dim], nw = term(c, diff), fl;
    if (nw < old) nw = old;
    if (c->kind == 0) fl = lb > nw ? lb : nw; else fl = lb - old + nw;
    double slack = fl * (1 - 1e-12);                    /* the running sum may round up */
    if (c->k ? (slack < c->bound && !(c->m == c->k && slack > c->d[0])) : slack <= c->bound) { c->side[nd->dim] = nw; visit(c, far, fl); c->side[nd->dim] = old; }
}
static void start(Q *c) {
    double lb = 0; const Tree *t = c->t;
    for (S j = 0; j < t->p; j++) { double v = c->x[j] < t->mn[j] ? t->mn[j] - c->x[j] : c->x[j] > t->mx[j] ? c->x[j] - t->mx[j] : 0;
        v = v > 0 ? term(c, v) : 0; c->side[j] = v; if (c->kind == 0) { if (v > lb) lb = v; } else lb += v; }
    if (t->n) visit(c, 0, lb);
}
static double root(const Q *c, double d) { return c->kind == 2 ? sqrt(d) : c->kind == 3 ? pow(d, 1 / c->q) : d; }
static int cmp_s(const void *a, const void *b) { S x = *(const S *)a, y = *(const S *)b; return (x > y) - (x < y); }

/* kd_knn(tree, Q, nq, k, kind, q, upper_bound) -> (dist f64[nq,k], idx i64[nq,k]); missing: inf, n */
static PyObject *py_kd_knn(PyObject *self, PyObject *args) {
    PyObject *co, *qo; S nq, k; int kind; double q, ub;
    if (!PyArg_ParseTuple(args, "OOnnidd", &co, &qo, &nq, &k, &kind, &q, &ub)) return NULL;
    Tree *t = PyCapsule_GetPointer(co, "vp.kdtree"); if (!t) return NULL;
    Py_buffer b; if (getbuf(qo, &b, nq * t->p * 8, "x") < 0) return NULL;
    PyObject *od = PyBytes_FromStringAndSize(NULL, nq * k * 8), *oi = PyBytes_FromStringAndSize(NULL, nq * k * 8); int err = 0;
    if (od && oi) {
        double *D = (double *)PyBytes_AS_STRING(od); S *I = (S *)PyBytes_AS_STRING(oi); const double *X = b.buf; S i;
        Py_BEGIN_ALLOW_THREADS
        #pragma omp parallel for schedule(dynamic, 64) if (nq > 200)
        for (i = 0; i < nq; i++) {
            Q c; memset(&c, 0, sizeof c); c.t = t; c.x = X + i * t->p; c.kind = kind; c.q = q; c.k = k; c.d = D + i * k; c.ix = I + i * k;
            c.bound = ub == INFINITY ? ub : term(&c, ub); c.side = malloc((t->p + 1) * 8);
            if (!c.side) { err = 1; continue; }
            start(&c); free(c.side);
            for (S n = c.m - 1; n > 0; n--) { double d = c.d[0]; S u = c.ix[0]; c.d[0] = c.d[n]; c.ix[0] = c.ix[n]; c.d[n] = d; c.ix[n] = u; sift(c.d, c.ix, 0, n); }
            for (S j = 0; j < c.m; j++) c.d[j] = root(&c, c.d[j]);
            for (S j = c.m; j < k; j++) { c.d[j] = INFINITY; c.ix[j] = t->n; }
        }
        Py_END_ALLOW_THREADS
    }
    PyBuffer_Release(&b);
    if (!od || !oi || err) { Py_XDECREF(od); Py_XDECREF(oi); return PyErr_Occurred() ? NULL : PyErr_NoMemory(); }
    return Py_BuildValue("(NN)", od, oi);
}
/* kd_radius(tree, Q, nq, r f64[nq], kind, q, count_only) -> (counts i64[nq], idx i64[total] sorted per query) */
static PyObject *py_kd_radius(PyObject *self, PyObject *args) {
    PyObject *co, *qo, *ro; S nq; int kind, cnt; double q;
    if (!PyArg_ParseTuple(args, "OOnOidi", &co, &qo, &nq, &ro, &kind, &q, &cnt)) return NULL;
    Tree *t = PyCapsule_GetPointer(co, "vp.kdtree"); if (!t) return NULL;
    Py_buffer b, br; if (getbuf(qo, &b, nq * t->p * 8, "x") < 0) return NULL;
    if (getbuf(ro, &br, nq * 8, "r") < 0) { PyBuffer_Release(&b); return NULL; }
    PyObject *oc = PyBytes_FromStringAndSize(NULL, nq * 8), *oi = NULL; S **rs = calloc(nq + 1, sizeof(S *)); int err = !rs; S tot = 0;
    if (oc && rs) {
        S *C = (S *)PyBytes_AS_STRING(oc); const double *X = b.buf, *R = br.buf; S i;
        Py_BEGIN_ALLOW_THREADS
        #pragma omp parallel for schedule(dynamic, 64) if (nq > 200)
        for (i = 0; i < nq; i++) {
            Q c; memset(&c, 0, sizeof c); c.t = t; c.x = X + i * t->p; c.kind = kind; c.q = q; c.count_only = cnt; c.side = malloc((t->p + 1) * 8);
            C[i] = 0; if (!c.side) { err = 1; continue; }
            c.bound = term(&c, R[i]); if (R[i] >= 0) start(&c);
            free(c.side); if (c.err) err = 1;
            if (c.nres && !cnt) qsort(c.res, c.nres, sizeof(S), cmp_s);
            C[i] = c.nres; rs[i] = c.res;
        }
        Py_END_ALLOW_THREADS
        if (!cnt) for (i = 0; i < nq; i++) tot += C[i];
        if (!err) oi = PyBytes_FromStringAndSize(NULL, tot * 8);
        if (oi && !cnt) { char *o = PyBytes_AS_STRING(oi); for (i = 0; i < nq; i++) { memcpy(o, rs[i], C[i] * 8); o += C[i] * 8; } }
    }
    if (rs) for (S i = 0; i < nq; i++) free(rs[i]);
    free(rs); PyBuffer_Release(&b); PyBuffer_Release(&br);
    if (!oi) { Py_XDECREF(oc); return PyErr_Occurred() ? NULL : PyErr_NoMemory(); }
    return Py_BuildValue("(NN)", oc, oi);
}

/* --------------------------------------- exact predicates (expansion arithmetic) */
static void two_sum(double a, double b, double *x, double *y) { volatile double s = a + b, bb = s - a, t = s - bb; double e = (a - t) + (b - bb); *x = s; *y = e; }
static int e_grow(int n, double *e, double b) {   /* e += b, zero-eliminating, in place */
    int m = 0; double q = b, h;
    for (int i = 0; i < n; i++) { two_sum(q, e[i], &q, &h); if (h != 0) e[m++] = h; }
    if (q != 0) e[m++] = q;
    return m;
}
static int e_mul(int n, const double *e, int m, const double *f, double sg, int k, double *o) {   /* o += sg*e*f */
    for (int i = 0; i < n; i++) for (int j = 0; j < m; j++) { double p = e[i] * f[j], r = fma(e[i], f[j], -p); k = e_grow(k, o, sg * r); k = e_grow(k, o, sg * p); }
    return k;
}
static int e_diff(double a, double b, double *o) { double x, y; two_sum(a, -b, &x, &y); int m = 0; if (y != 0) o[m++] = y; if (x != 0) o[m++] = x; return m; }
static int e_sign(int n, const double *e) { return n == 0 ? 0 : e[n - 1] > 0 ? 1 : -1; }

static int orient(const double *a, const double *b, const double *c) {
    double l = (a[0] - c[0]) * (b[1] - c[1]), r = (a[1] - c[1]) * (b[0] - c[0]), d = l - r, e = 3.4e-16 * (fabs(l) + fabs(r));
    if (d > e) return 1; if (-d > e) return -1;
    double ax[2], ay[2], bx[2], by[2], o[32];
    int nax = e_diff(a[0], c[0], ax), nay = e_diff(a[1], c[1], ay), nbx = e_diff(b[0], c[0], bx), nby = e_diff(b[1], c[1], by);
    int k = e_mul(nax, ax, nby, by, 1, 0, o); k = e_mul(nay, ay, nbx, bx, -1, k, o);
    return e_sign(k, o);
}
static int incircle(const double *a, const double *b, const double *c, const double *d) {   /* >0: d inside ccw abc */
    double adx = a[0] - d[0], ady = a[1] - d[1], bdx = b[0] - d[0], bdy = b[1] - d[1], cdx = c[0] - d[0], cdy = c[1] - d[1];
    double bc = bdx * cdy, cb = cdx * bdy, ca = cdx * ady, ac = adx * cdy, ab = adx * bdy, ba = bdx * ady;
    double al = adx * adx + ady * ady, bl = bdx * bdx + bdy * bdy, cl = cdx * cdx + cdy * cdy;
    double det = al * (bc - cb) + bl * (ca - ac) + cl * (ab - ba);
    double e = 1.2e-15 * ((fabs(bc) + fabs(cb)) * al + (fabs(ca) + fabs(ac)) * bl + (fabs(ab) + fabs(ba)) * cl);
    if (det > e) return 1; if (-det > e) return -1;
    const double *P[3] = {a, b, c}; double X[3][2], Y[3][2]; int nx[3], ny[3];
    for (int i = 0; i < 3; i++) { nx[i] = e_diff(P[i][0], d[0], X[i]); ny[i] = e_diff(P[i][1], d[1], Y[i]); }
    double o[2048]; int k = 0;
    for (int i = 0; i < 3; i++) { int j = (i + 1) % 3, l = (i + 2) % 3; double li[32], m[32];
        int nl = e_mul(nx[i], X[i], nx[i], X[i], 1, 0, li); nl = e_mul(ny[i], Y[i], ny[i], Y[i], 1, nl, li);
        int nm = e_mul(nx[j], X[j], ny[l], Y[l], 1, 0, m); nm = e_mul(nx[l], X[l], ny[j], Y[j], -1, nm, m);
        k = e_mul(nl, li, nm, m, 1, k, o); }
    return e_sign(k, o);
}

/* ------------------------------------------------------------- 2-D Delaunay */
typedef struct { S v[3], n[3]; S mark; } Tri;     /* ccw; n[i] is opposite v[i]; v == -1 is the point at infinity */
typedef struct { unsigned long long key; S id; } Key;
static int cmp_key(const void *a, const void *b) { const Key *x = a, *y = b; return x->key != y->key ? (x->key > y->key ? 1 : -1) : (x->id > y->id) - (x->id < y->id); }
static unsigned long long hilbert(unsigned x, unsigned y) {
    unsigned long long d = 0;
    for (unsigned s = 1u << 25; s; s >>= 1) { unsigned rx = (x & s) > 0, ry = (y & s) > 0; d += (unsigned long long)s * s * ((3 * rx) ^ ry);
        if (!ry) { if (rx) { x = (1u << 26) - 1 - x; y = (1u << 26) - 1 - y; } unsigned t = x; x = y; y = t; } }
    return d;
}
static int conflict(const Tri *t, const double *X, const double *p) {
    int g = t->v[0] < 0 ? 0 : t->v[1] < 0 ? 1 : t->v[2] < 0 ? 2 : -1;
    if (g < 0) return incircle(X + 2 * t->v[0], X + 2 * t->v[1], X + 2 * t->v[2], p) > 0;
    const double *a = X + 2 * t->v[(g + 1) % 3], *b = X + 2 * t->v[(g + 2) % 3]; int o = orient(a, b, p);
    if (o) return o > 0;                          /* the infinite side of edge a->b */
    return (p[0] - a[0]) * (p[0] - b[0]) <= 0 && (p[1] - a[1]) * (p[1] - b[1]) <= 0;   /* on the open hull edge */
}
/* delaunay2(X, n) -> (tri i64[m,3] ccw, nbr i64[m,3], dup i64[k,3] rows (point, simplex, nearest vertex)) or None if all points are collinear */
static PyObject *py_delaunay2(PyObject *self, PyObject *args) {
    PyObject *xo; S n; if (!PyArg_ParseTuple(args, "On", &xo, &n)) return NULL;
    Py_buffer bf; if (getbuf(xo, &bf, n * 16, "points") < 0) return NULL;
    const double *X = bf.buf; S cap = 2 * n + 16, nt = 0, nf = 0, nd = 0; int fail = 1, flat = 0;
    Key *K = malloc((n + 1) * sizeof(Key)); Tri *T = malloc(cap * sizeof(Tri)); S *freeL = malloc(cap * sizeof(S)), *st = malloc((cap * 3 + 8) * sizeof(S)), *cav = malloc(cap * sizeof(S));
    S *dup = malloc((2 * n + 2) * sizeof(S)), *byv = malloc((n + 2) * sizeof(S)), *bnd = malloc((cap + 8) * 3 * sizeof(S)), *vt = NULL;
    PyObject *ret = NULL;
    if (!K || !T || !freeL || !st || !cav || !dup || !byv || !bnd) goto done;
    Py_BEGIN_ALLOW_THREADS
    double x0 = INFINITY, x1 = -INFINITY, y0 = INFINITY, y1 = -INFINITY;
    for (S i = 0; i < n; i++) { double x = X[2 * i], y = X[2 * i + 1]; if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
    double sc = x1 - x0 > y1 - y0 ? x1 - x0 : y1 - y0; sc = sc > 0 ? 67108863.0 / sc : 0;
    for (S i = 0; i < n; i++) { K[i].id = i; K[i].key = hilbert((unsigned)((X[2 * i] - x0) * sc), (unsigned)((X[2 * i + 1] - y0) * sc)); }
    qsort(K, n, sizeof(Key), cmp_key);
    /* first triangle: K[0], first distinct point, first non-collinear point */
    S i1 = 1, i2;
    #define PT(i) (X + 2 * K[i].id)
    while (i1 < n && PT(i1)[0] == PT(0)[0] && PT(i1)[1] == PT(0)[1]) i1++;
    i2 = i1 + 1;
    while (i2 < n && orient(PT(0), PT(i1), PT(i2)) == 0) i2++;
    if (i2 >= n) { flat = 1; fail = 0; }
    else {
        S a = K[0].id, b = K[i1].id, c = K[i2].id;
        if (orient(X + 2 * a, X + 2 * b, X + 2 * c) < 0) { S u = b; b = c; c = u; }
        S v[3] = {a, b, c};
        T[0].v[0] = a; T[0].v[1] = b; T[0].v[2] = c; T[0].mark = -1;
        for (int i = 0; i < 3; i++) { Tri *g = &T[1 + i]; g->v[0] = -1; g->v[1] = v[(i + 2) % 3]; g->v[2] = v[(i + 1) % 3]; g->mark = -1;
            T[0].n[i] = 1 + i; g->n[0] = 0; g->n[1] = 1 + (i + 2) % 3; g->n[2] = 1 + (i + 1) % 3; }
        /* ghost i holds edge v[i+2] -> v[i+1]; across its vertex v[i+2] (slot 1) lies the ghost sharing v[i+1], i.e. ghost i+2 */
        nt = 4; fail = 0; S last = 0;
        for (S q = 1; q < n && !fail; q++) {
            if (q == i1 || q == i2) continue;
            S id = K[q].id; const double *p = X + 2 * id;
            S t = last, steps = 0; unsigned rnd = (unsigned)q;
            for (;;) {                                /* visibility walk */
                Tri *c_ = &T[t]; int g = c_->v[0] < 0 ? 0 : c_->v[1] < 0 ? 1 : c_->v[2] < 0 ? 2 : -1, moved = 0;
                if (g >= 0) { if (conflict(c_, X, p)) break; 
                    const double *ga = X + 2 * c_->v[(g + 1) % 3], *gb = X + 2 * c_->v[(g + 2) % 3];
                    if (orient(ga, gb, p) < 0) t = c_->n[g];
                    else { double da = (p[0] - ga[0]) * (gb[0] - ga[0]) + (p[1] - ga[1]) * (gb[1] - ga[1]); t = da < 0 ? c_->n[(g + 2) % 3] : c_->n[(g + 1) % 3]; }
                    if (++steps > nt + 1000) break; continue; }
                rnd = rnd * 1103515245u + 12345u; int s0 = (rnd >> 16) % 3;
                for (int k = 0; k < 3; k++) { int i = (s0 + k) % 3;
                    if (orient(X + 2 * c_->v[(i + 1) % 3], X + 2 * c_->v[(i + 2) % 3], p) < 0) { t = c_->n[i]; moved = 1; break; } }
                if (!moved || ++steps > nt + 1000) break;
            }
            int isdup = 0;
            for (int i = 0; i < 3; i++) if (T[t].v[i] >= 0 && X[2 * T[t].v[i]] == p[0] && X[2 * T[t].v[i] + 1] == p[1]) { dup[2 * nd] = id; dup[2 * nd + 1] = T[t].v[i]; nd++; isdup = 1; break; }
            if (isdup) continue;
            S nc = 0, sp = 0, nb = 0; st[sp++] = t; T[t].mark = q;
            while (sp) { S u = st[--sp]; cav[nc++] = u;
                for (int i = 0; i < 3; i++) { S w = T[u].n[i];
                    if (T[w].mark == q) continue;
                    if (conflict(&T[w], X, p)) { T[w].mark = q; st[sp++] = w; }
                    else { bnd[3 * nb] = T[u].v[(i + 1) % 3]; bnd[3 * nb + 1] = T[u].v[(i + 2) % 3]; bnd[3 * nb + 2] = w; nb++; } } }
            /* new fan: one triangle (id, a, b) per boundary edge */
            for (S i = 0; i < nc; i++) freeL[nf++] = cav[i];
            for (S i = 0; i < nb; i++) {
                S s = nf ? freeL[--nf] : nt++; if (s >= cap) { fail = 1; break; }
                S ea = bnd[3 * i], eb = bnd[3 * i + 1], w = bnd[3 * i + 2]; Tri *z = &T[s];
                z->v[0] = id; z->v[1] = ea; z->v[2] = eb; z->n[0] = w; z->mark = -1;
                for (int k = 0; k < 3; k++) if (T[w].v[(k + 1) % 3] == eb && T[w].v[(k + 2) % 3] == ea) { T[w].n[k] = s; break; }
                byv[ea + 1] = s;                      /* triangle whose edge starts at ea */
                cav[i] = s;
                if (ea >= 0 && eb >= 0) last = s;
            }
            if (fail) break;
            for (S i = 0; i < nb; i++) { S s = cav[i], r = byv[T[s].v[2] + 1]; T[s].n[1] = r; T[r].n[2] = s; }
        }
    }
    Py_END_ALLOW_THREADS
    if (fail) { PyErr_SetString(PyExc_RuntimeError, "Delaunay triangulation failed"); goto done; }
    if (flat) { ret = Py_None; Py_INCREF(ret); goto done; }
    for (S i = 0; i < nf; i++) T[freeL[i]].mark = -2;
    S m = 0; vt = malloc((n + 1) * sizeof(S)); if (!vt) goto done;
    for (S i = 0; i < nt; i++) { Tri *t = &T[i]; if (t->mark == -2 || t->v[0] < 0 || t->v[1] < 0 || t->v[2] < 0) st[i] = -1; else st[i] = m++; }
    PyObject *a = PyBytes_FromStringAndSize(NULL, m * 24), *b = PyBytes_FromStringAndSize(NULL, m * 24), *d = PyBytes_FromStringAndSize(NULL, nd * 24);
    if (a && b && d) { S *A = (S *)PyBytes_AS_STRING(a), *B = (S *)PyBytes_AS_STRING(b), *D = (S *)PyBytes_AS_STRING(d);
        for (S i = 0; i < nt; i++) if (st[i] >= 0) for (int k = 0; k < 3; k++) { A[3 * st[i] + k] = T[i].v[k]; B[3 * st[i] + k] = st[T[i].n[k]]; vt[T[i].v[k]] = st[i]; }
        for (S i = 0; i < nd; i++) { D[3 * i] = dup[2 * i]; D[3 * i + 1] = vt[dup[2 * i + 1]]; D[3 * i + 2] = dup[2 * i + 1]; }
        ret = Py_BuildValue("(NNN)", a, b, d); }
    else { Py_XDECREF(a); Py_XDECREF(b); Py_XDECREF(d); }
done:
    free(K); free(T); free(freeL); free(st); free(cav); free(dup); free(byv); free(bnd); free(vt); PyBuffer_Release(&bf);
    if (!ret && !PyErr_Occurred()) PyErr_NoMemory();
    return ret;
}

/* ---------------------------------------------------- quickhull, any dimension */
#define MAXD 12
typedef struct { S v[MAXD], n[MAXD]; double e[MAXD + 1], area, fd; S out, far, mark; int dead; } Facet;
/* unit normal of the hyperplane through d points, and the simplex's (d-1)-volume; returns 0 if degenerate */
static int plane(const double *X, int d, Facet *f, const double *inside) {
    if (d == 3) {
        const double *a = X + 3 * f->v[0], *b = X + 3 * f->v[1], *c = X + 3 * f->v[2];
        double u0 = b[0] - a[0], u1 = b[1] - a[1], u2 = b[2] - a[2], w0 = c[0] - a[0], w1 = c[1] - a[1], w2 = c[2] - a[2];
        double n0 = u1 * w2 - u2 * w1, n1 = u2 * w0 - u0 * w2, n2 = u0 * w1 - u1 * w0, l = sqrt(n0 * n0 + n1 * n1 + n2 * n2);
        if (l == 0) return 0;
        n0 /= l; n1 /= l; n2 /= l;
        double o = -(n0 * (a[0] + b[0] + c[0]) + n1 * (a[1] + b[1] + c[1]) + n2 * (a[2] + b[2] + c[2])) / 3;
        if (n0 * inside[0] + n1 * inside[1] + n2 * inside[2] + o > 0) { n0 = -n0; n1 = -n1; n2 = -n2; o = -o; }
        f->e[0] = n0; f->e[1] = n1; f->e[2] = n2; f->e[3] = o; f->area = l * 0.5; return 1;
    }
    double M[MAXD][MAXD]; int piv[MAXD], used[MAXD] = {0}; const double *o = X + f->v[0] * d; double fac = 1;
    for (int i = 1; i < d; i++) for (int j = 0; j < d; j++) M[i - 1][j] = X[f->v[i] * d + j] - o[j];
    for (int c = 0; c < d - 1; c++) { int r = -1, q = -1; double best = 0;
        for (int i = c; i < d - 1; i++) for (int j = 0; j < d; j++) if (!used[j] && fabs(M[i][j]) > best) { best = fabs(M[i][j]); r = i; q = j; }
        if (r < 0) return 0;
        if (r != c) for (int j = 0; j < d; j++) { double t = M[r][j]; M[r][j] = M[c][j]; M[c][j] = t; }
        used[q] = 1; piv[c] = q; fac *= fabs(M[c][q]);
        for (int i = 0; i < d - 1; i++) if (i != c) { double g = M[i][q] / M[c][q]; if (g != 0) for (int j = 0; j < d; j++) M[i][j] -= g * M[c][j]; } }
    int fr = 0; while (used[fr]) fr++;
    double nn = 1; f->e[fr] = 1;
    for (int c = 0; c < d - 1; c++) { double v = -M[c][fr] / M[c][piv[c]]; f->e[piv[c]] = v; nn += v * v; }
    nn = sqrt(nn); f->area = fac * nn; for (int i = 2; i < d; i++) f->area /= i;
    double off = 0, s = 0;
    for (int j = 0; j < d; j++) f->e[j] /= nn;
    for (int i = 0; i < d; i++) for (int j = 0; j < d; j++) off -= f->e[j] * X[f->v[i] * d + j];
    off /= d;
    for (int j = 0; j < d; j++) s += f->e[j] * inside[j];
    if (s + off > 0) { for (int j = 0; j < d; j++) f->e[j] = -f->e[j]; off = -off; }
    f->e[d] = off; return 1;
}
static double height(const Facet *f, const double *x, int d) {
    const double *e = f->e;
    if (d == 3) return e[0] * x[0] + e[1] * x[1] + e[2] * x[2] + e[3];
    if (d == 4) return e[0] * x[0] + e[1] * x[1] + e[2] * x[2] + e[3] * x[3] + e[4];
    double s = f->e[d]; for (int j = 0; j < d; j++) s += f->e[j] * x[j]; return s; }
static unsigned long long mix(unsigned long long x) { x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL; x ^= x >> 27; x *= 0x94d049bb133111ebULL; return x ^ (x >> 31); }

/* hull(X, n, d, eps) -> (verts i64[m,d], nbrs i64[m,d], eq f64[m,d+1], area f64[m], volume); None if flat */
static PyObject *py_hull(PyObject *self, PyObject *args) {
    PyObject *xo; S n; int d; double eps;
    if (!PyArg_ParseTuple(args, "Onid", &xo, &n, &d, &eps)) return NULL;
    if (d < 2 || d > MAXD) { PyErr_Format(PyExc_ValueError, "hull supports 2 to %d dimensions", MAXD); return NULL; }
    Py_buffer bf; if (getbuf(xo, &bf, n * d * 8, "points") < 0) return NULL;
    const double *X = bf.buf; S cf = 1024, nf = 0, cs = 1024, cw = 1024, ch = 0; int fail = 0, flat = 0; double in[MAXD] = {0}, vol = 0;
    Facet *F = malloc(cf * sizeof(Facet)); S *nx = malloc((n + 1) * sizeof(S)), *st = malloc(cs * sizeof(S)), *work = malloc(cw * sizeof(S)), *vis = malloc(cw * sizeof(S)), *hz = malloc(2 * cw * sizeof(S)), *H = NULL;
    S chz = cw, sv = 0, sp = 0; PyObject *ret = NULL;
    if (!F || !nx || !st || !work || !vis || !hz) { fail = 1; goto out; }
    Py_BEGIN_ALLOW_THREADS
    do {
        /* initial simplex: greedily the point furthest from the affine hull so far */
        S base[MAXD + 1]; double B[MAXD][MAXD]; S lo = 0;
        for (S i = 1; i < n; i++) if (X[i * d] < X[lo * d]) lo = i;
        base[0] = lo;
        for (int k = 0; k < d; k++) { double best = -1; S bi = -1;
            double r[MAXD];
            for (S i = 0; i < n; i++) { double s = 0;
                for (int j = 0; j < d; j++) r[j] = X[i * d + j] - X[lo * d + j];
                for (int b = 0; b < k; b++) { double t = 0; for (int j = 0; j < d; j++) t += r[j] * B[b][j]; for (int j = 0; j < d; j++) r[j] -= t * B[b][j]; }
                for (int j = 0; j < d; j++) s += r[j] * r[j];
                if (s > best) { best = s; bi = i; memcpy(B[k], r, d * 8); } }
            if (bi < 0 || sqrt(best) <= eps * 4) { flat = 1; break; }
            double s = sqrt(best); for (int j = 0; j < d; j++) B[k][j] /= s;
            base[k + 1] = bi; }
        if (flat) break;
        for (int i = 0; i <= d; i++) for (int j = 0; j < d; j++) in[j] += X[base[i] * d + j] / (d + 1);
        for (int i = 0; i <= d; i++) { Facet *f = &F[i]; int c = 0; for (int j = 0; j <= d; j++) if (j != i) { f->v[c] = base[j]; f->n[c] = j; c++; }
            f->out = -1; f->far = -1; f->fd = eps; f->mark = -1; f->dead = 0; if (!plane(X, d, f, in)) flat = 1; }
        if (flat) break;
        nf = d + 1;
        for (S i = 0; i < n; i++) { int isb = 0; for (int j = 0; j <= d; j++) isb |= base[j] == i; if (isb) continue;
            for (int k = 0; k <= d; k++) { double h = height(&F[k], X + i * d, d); if (h > eps) { nx[i] = F[k].out; F[k].out = i; if (h > F[k].fd) { F[k].fd = h; F[k].far = i; } break; } } }
        for (S i = 0; i < nf; i++) st[sp++] = i;
        S stamp = 0;
        while (sp && !fail) {
            S f0 = st[--sp]; if (F[f0].dead || F[f0].far < 0) continue;
            S p = F[f0].far; const double *x = X + p * d; stamp++;
            S nw = 0, nh = 0; sv = 0; work[nw++] = f0; F[f0].mark = stamp;
            while (nw) { S u = work[--nw];
                if (sv + 1 >= cw || nw + d + 1 >= cw) { cw *= 2; S *a = realloc(work, cw * sizeof(S)); if (a) work = a; S *b = realloc(vis, cw * sizeof(S)); if (b) vis = b; if (!a || !b) { fail = 1; break; } }
                vis[sv++] = u;
                for (int i = 0; i < d; i++) { S w = F[u].n[i]; if (F[w].mark == stamp) continue;
                    if (height(&F[w], x, d) > eps) { F[w].mark = stamp; work[nw++] = w; }
                    else { if (nh + 1 >= chz) { S *a = realloc(hz, 4 * chz * sizeof(S)); if (!a) { fail = 1; break; } hz = a; chz *= 2; } hz[2 * nh] = u; hz[2 * nh + 1] = i; nh++; } }
                if (fail) break; }
            if (fail) break;
            if (nf + nh > cf) { while (nf + nh > cf) cf *= 2; Facet *a = realloc(F, cf * sizeof(Facet)); if (!a) { fail = 1; break; } F = a; }
            S need = 16; while (need < 3 * nh * (d - 1)) need *= 2;
            if (need > ch) { free(H); H = malloc(2 * need * sizeof(S)); if (!H) { fail = 1; break; } ch = need; }
            for (S i = 0; i < need; i++) H[2 * i] = -1;
            S first = nf, open = 0;
            for (S i = 0; i < nh && !fail; i++) { S u = hz[2 * i]; int k = (int)hz[2 * i + 1]; S w = F[u].n[k], s = nf++; Facet *f = &F[s]; int c = 0;
                for (int j = 0; j < d; j++) if (j != k) f->v[c++] = F[u].v[j];
                f->v[d - 1] = p; f->n[d - 1] = w; f->out = f->far = -1; f->fd = eps; f->mark = -1; f->dead = 0;
                int hit = 0;
                for (int j = 0; j < d && !hit; j++) if (F[w].n[j] == u) { int ok = 1; for (int a = 0; a < d - 1 && ok; a++) { int q = 0; for (int b = 0; b < d; b++) q |= b != j && F[w].v[b] == f->v[a]; ok = q; } if (ok) { F[w].n[j] = s; hit = 1; } }
                if (!hit || !plane(X, d, f, in)) { fail = 2; break; }
                for (int j = 0; j < d - 1; j++) { unsigned long long h = 0; for (int a = 0; a < d - 1; a++) if (a != j) h += mix((unsigned long long)f->v[a] + 1);
                    S q = (S)(mix(h) & (unsigned long long)(need - 1));
                    for (;; q = (q + 1) & (need - 1)) { if (H[2 * q] == -1) { H[2 * q] = s; H[2 * q + 1] = j; open++; break; }
                        if (H[2 * q] == -2) continue;
                        Facet *g = &F[H[2 * q]]; int gj = (int)H[2 * q + 1], same = 1;
                        for (int a = 0; a < d - 1 && same; a++) if (a != j) { int z = 0; for (int b = 0; b < d - 1; b++) z |= b != gj && g->v[b] == f->v[a]; same = z; }
                        if (same) { g->n[gj] = s; f->n[j] = H[2 * q]; H[2 * q] = -2; open--; break; } } } }
            if (fail) break;
            if (open) { fail = 2; break; }
            for (S i = 0; i < sv; i++) { Facet *g = &F[vis[i]]; g->dead = 1; S o = g->out;
                while (o >= 0) { S nxt = nx[o];
                    if (o != p) for (S s = first; s < nf; s++) { double h = height(&F[s], X + o * d, d); if (h > eps) { nx[o] = F[s].out; F[s].out = o; if (h > F[s].fd) { F[s].fd = h; F[s].far = o; } break; } }
                    o = nxt; } }
            for (S s = first; s < nf; s++) if (F[s].far >= 0) { if (sp == cs) { S *a = realloc(st, (cs *= 2) * sizeof(S)); if (!a) { fail = 1; break; } st = a; } st[sp++] = s; }
        }
    } while (0);
    Py_END_ALLOW_THREADS
out:
    if (fail == 2) PyErr_SetString(PyExc_ArithmeticError, "hull: the points are too close to degenerate");
    else if (fail) PyErr_NoMemory();
    else if (flat) { ret = Py_None; Py_INCREF(ret); }
    else {
        S m = 0; for (S i = 0; i < nf; i++) if (!F[i].dead) F[i].mark = m++;
        PyObject *a = PyBytes_FromStringAndSize(NULL, m * d * 8), *b = PyBytes_FromStringAndSize(NULL, m * d * 8), *e = PyBytes_FromStringAndSize(NULL, m * (d + 1) * 8), *r = PyBytes_FromStringAndSize(NULL, m * 8);
        if (a && b && e && r) { S *A = (S *)PyBytes_AS_STRING(a), *N = (S *)PyBytes_AS_STRING(b); double *E = (double *)PyBytes_AS_STRING(e), *R = (double *)PyBytes_AS_STRING(r);
            for (S i = 0, k = 0; i < nf; i++) if (!F[i].dead) { Facet *f = &F[i];
                for (int j = 0; j < d; j++) { A[k * d + j] = f->v[j]; N[k * d + j] = F[f->n[j]].mark; }
                memcpy(E + k * (d + 1), f->e, (d + 1) * 8); R[k] = f->area; vol -= f->area * height(f, in, d) / d; k++; }
            ret = Py_BuildValue("(NNNNd)", a, b, e, r, vol); }
        else { Py_XDECREF(a); Py_XDECREF(b); Py_XDECREF(e); Py_XDECREF(r); }
    }
    free(F); free(nx); free(st); free(work); free(vis); free(hz); free(H); PyBuffer_Release(&bf);
    return ret;
}

static PyMethodDef methods[] = {
    {"cdist", py_cdist, METH_VARARGS, "Distance matrix, or condensed self-distances when B is None."},
    {"kd_build", py_kd_build, METH_VARARGS, "Build a k-d tree."},
    {"kd_knn", py_kd_knn, METH_VARARGS, "k nearest neighbours."},
    {"kd_radius", py_kd_radius, METH_VARARGS, "Neighbours within a radius."},
    {"delaunay2", py_delaunay2, METH_VARARGS, "2-D Delaunay triangulation."},
    {"hull", py_hull, METH_VARARGS, "Convex hull in any dimension."},
    {NULL, NULL, 0, NULL}
};
static struct PyModuleDef mod = {PyModuleDef_HEAD_INIT, "_vp_spa", "Spatial algorithms for vectorphile.", -1, methods};
PyMODINIT_FUNC PyInit__vp_spa(void) { return PyModule_Create(&mod); }
