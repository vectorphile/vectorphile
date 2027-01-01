/* _vp_spm: sparse matrices and graphs for vectorphile.sparse. Indices are int64, values float64 or complex128 (pairs of doubles).
 *   sortrows              numbers in rising order, row by row
 *   spread, reduceat      repeat by counts; add, multiply, maximum or minimum over runs
 *   compress, flip, state coordinates into compressed rows; rows into columns; is it sorted
 *   merge, pick, pickcols  element by element add, multiply, larger, smaller; rows and columns by number
 *   order                 counting sort of coordinates into compressed rows
 *   matvec, matmat        sparse times dense (parallel over rows), sparse times sparse
 *   mindeg                fill-reducing column order: minimum degree on a graph given as cliques (rows of A for A'A, edges for A'+A)
 *   colpost               a column order rearranged by its elimination tree
 *   lu, trsolve           LU with partial pivoting: in blocks for real numbers, column by column for complex or incomplete ones; triangular solves
 *   orth, orthz           a vector minus its parts along others
 *   reorder, trivec       a complex Schur form sorted by eigenvalue; eigenvectors of a triangle
 *   dijkstra, bellman, floyd, components, traverse, kruskal, maxflow, matching, assign, rcm   graphs in compressed rows */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <float.h>
#include <stdlib.h>
#include <stdarg.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif
typedef Py_ssize_t S;
typedef long long I;
#define MAXB 12
typedef struct { Py_buffer b[MAXB]; int n; } Bufs;
static int take(Bufs *B, int k, ...) {
    va_list v; B->n = 0; va_start(v, k);
    for (int i = 0; i < k; i++) { PyObject *o = va_arg(v, PyObject *);
        if (PyObject_GetBuffer(o, &B->b[i], PyBUF_C_CONTIGUOUS) < 0) { while (B->n) PyBuffer_Release(&B->b[--B->n]); va_end(v); return -1; }
        B->n++; }
    va_end(v); return 0;
}
static void drop(Bufs *B) { while (B->n) PyBuffer_Release(&B->b[--B->n]); }
#define PI(k) ((const I *)B.b[k].buf)
#define PD(k) ((const double *)B.b[k].buf)
#define LEN(k) (B.b[k].len / 8)
static PyObject *bytes(const void *p, S n) { return PyBytes_FromStringAndSize((const char *)p, n * 8); }
#define NEW(n) malloc((size_t)((n) > 0 ? (n) : 1) * 8)
static int threads(I work) {
#ifdef _OPENMP
    int t = omp_get_max_threads(); I k = work / 40000; if (k < 1) k = 1; return k < t ? (int)k : t;
#else
    return 1;
#endif
}

/* ---------------------------------------------------------------- building and multiplying */
static PyObject *py_order(PyObject *self, PyObject *a) {
    PyObject *i, *j; S m, n; Bufs B; if (!PyArg_ParseTuple(a, "OOnn", &i, &j, &m, &n) || take(&B, 2, i, j) < 0) return NULL;
    S z = LEN(0); const I *R = PI(0), *C = PI(1); PyObject *op = PyBytes_FromStringAndSize(NULL, (m + 1) * 8), *oq = PyBytes_FromStringAndSize(NULL, z * 8);
    I *c = calloc((size_t)n + 1, 8), *t = NEW(z), *w = NEW(m + 1); int bad = 0, dup = 0;
    if (!op || !oq || !c || !t || !w) { Py_XDECREF(op); Py_XDECREF(oq); free(c); free(t); free(w); drop(&B); return PyErr_NoMemory(); }
    I *p = (I *)PyBytes_AS_STRING(op), *q = (I *)PyBytes_AS_STRING(oq); memset(p, 0, (m + 1) * 8);
    Py_BEGIN_ALLOW_THREADS
    for (S k = 0; k < z; k++) { if (R[k] < 0 || R[k] >= m || C[k] < 0 || C[k] >= n) { bad = 1; break; } c[C[k] + 1]++; p[R[k] + 1]++; }
    if (!bad) {
        for (S k = 0; k < n; k++) c[k + 1] += c[k];
        for (S k = 0; k < m; k++) p[k + 1] += p[k];
        for (S k = 0; k < z; k++) t[c[C[k]]++] = k;
        memcpy(w, p, (m + 1) * 8);
        for (S k = 0; k < z; k++) { I e = t[k]; q[w[R[e]]++] = e; }
        for (S r = 0; r < m && !dup; r++) for (I k = p[r] + 1; k < p[r + 1]; k++) if (C[q[k]] == C[q[k - 1]]) { dup = 1; break; }
    }
    Py_END_ALLOW_THREADS
    free(c); free(t); free(w); drop(&B);
    if (bad) { Py_DECREF(op); Py_DECREF(oq); PyErr_SetString(PyExc_ValueError, "an index is outside the matrix"); return NULL; }
    return Py_BuildValue("(NNi)", op, oq, dup);
}

static PyObject *py_matvec(PyObject *self, PyObject *a) {     /* (p, j, x, X, m, k): X has k columns, row-major */
    PyObject *p, *j, *x, *y; S m, k; Bufs B; if (!PyArg_ParseTuple(a, "OOOOnn", &p, &j, &x, &y, &m, &k) || take(&B, 4, p, j, x, y) < 0) return NULL;
    PyObject *o = PyBytes_FromStringAndSize(NULL, m * k * 8); if (!o) { drop(&B); return NULL; }
    const I *P = PI(0), *J = PI(1); const double *V = PD(2), *X = PD(3); double *O = (double *)PyBytes_AS_STRING(o); int nt = threads(P[m] * k);
    Py_BEGIN_ALLOW_THREADS
    S r;
#pragma omp parallel for schedule(dynamic, 256) num_threads(nt) if (nt > 1)
    for (r = 0; r < m; r++) {
        if (k == 1) { double s = 0; for (I e = P[r]; e < P[r + 1]; e++) s += V[e] * X[J[e]]; O[r] = s; }
        else { double *d = O + r * k; memset(d, 0, k * 8); for (I e = P[r]; e < P[r + 1]; e++) { double v = V[e]; const double *s = X + J[e] * k; for (S c = 0; c < k; c++) d[c] += v * s[c]; } }
    }
    Py_END_ALLOW_THREADS
    drop(&B); return o;
}

static int cmpI(const void *a, const void *b) { I x = *(const I *)a, y = *(const I *)b; return (x > y) - (x < y); }
static PyObject *py_matmat(PyObject *self, PyObject *a) {     /* (Ap, Aj, Ax, Bp, Bj, Bx, m, n): sorted columns; sums that are zero stay */
    PyObject *o[6]; S m, n; Bufs B; if (!PyArg_ParseTuple(a, "OOOOOOnn", o, o + 1, o + 2, o + 3, o + 4, o + 5, &m, &n) || take(&B, 6, o[0], o[1], o[2], o[3], o[4], o[5]) < 0) return NULL;
    const I *Ap = PI(0), *Aj = PI(1), *Bp = PI(3), *Bj = PI(4); const double *Ax = PD(2), *Bx = PD(5); int fail = 0;
    PyObject *op = PyBytes_FromStringAndSize(NULL, (m + 1) * 8), *oj = NULL, *ox = NULL; if (!op) { drop(&B); return NULL; }
    I *P = (I *)PyBytes_AS_STRING(op); P[0] = 0; I work = 0; for (I e = 0; e < Ap[m]; e++) work += Bp[Aj[e] + 1] - Bp[Aj[e]]; int nt = threads(work);
    Py_BEGIN_ALLOW_THREADS
#pragma omp parallel num_threads(nt) if (nt > 1)
    {
        I *mark = NEW(n); S r; if (!mark) fail = 1; else for (S c = 0; c < n; c++) mark[c] = -1;
#pragma omp for schedule(dynamic, 128)
        for (r = 0; r < m; r++) { I c = 0; if (mark) for (I e = Ap[r]; e < Ap[r + 1]; e++) for (I f = Bp[Aj[e]]; f < Bp[Aj[e] + 1]; f++) if (mark[Bj[f]] != r) { mark[Bj[f]] = r; c++; } P[r + 1] = c; }
        free(mark);
    }
    for (S r = 0; r < m; r++) P[r + 1] += P[r];
    Py_END_ALLOW_THREADS
    if (!fail) { oj = PyBytes_FromStringAndSize(NULL, P[m] * 8); ox = PyBytes_FromStringAndSize(NULL, P[m] * 8); }
    if (!oj || !ox) { Py_DECREF(op); Py_XDECREF(oj); Py_XDECREF(ox); drop(&B); return PyErr_NoMemory(); }
    I *J = (I *)PyBytes_AS_STRING(oj); double *X = (double *)PyBytes_AS_STRING(ox);
    Py_BEGIN_ALLOW_THREADS
#pragma omp parallel num_threads(nt) if (nt > 1)
    {
        double *s = calloc((size_t)n + 1, 8); char *on = calloc((size_t)n + 1, 1); S r; if (!s || !on) fail = 1;
#pragma omp for schedule(dynamic, 128)
        for (r = 0; r < m; r++) { if (!s || !on) continue; I c = P[r];
            for (I e = Ap[r]; e < Ap[r + 1]; e++) { double v = Ax[e]; for (I f = Bp[Aj[e]]; f < Bp[Aj[e] + 1]; f++) { I j = Bj[f]; if (!on[j]) { on[j] = 1; J[c++] = j; } s[j] += v * Bx[f]; } }
            I w = c - P[r];
            if (w > 32 && w * 12 > n) { c = P[r]; for (S j = 0; j < n; j++) if (on[j]) J[c++] = j; }
            else if (w < 24) { for (I x = P[r] + 1; x < c; x++) { I t = J[x], y = x; while (y > P[r] && J[y - 1] > t) { J[y] = J[y - 1]; y--; } J[y] = t; } }
            else qsort(J + P[r], w, 8, cmpI);
            for (I e = P[r]; e < P[r + 1]; e++) { X[e] = s[J[e]]; s[J[e]] = 0; on[J[e]] = 0; } }
        free(s); free(on);
    }
    Py_END_ALLOW_THREADS
    drop(&B); if (fail) { Py_DECREF(op); Py_DECREF(oj); Py_DECREF(ox); return PyErr_NoMemory(); }
    return Py_BuildValue("(NNN)", op, oj, ox);
}

/* ---------------------------------------------------------------- minimum degree
 * The graph is a set of cliques ("elements"). Eliminating a vertex joins its elements into one. Degrees are the upper bounds of Amestoy,
 * Davis and Duff; elements inside another one are dropped, and vertices that only touch the newest element go together with its pivot. */
static PyObject *py_mindeg(PyObject *self, PyObject *a) {     /* (n, ep, ei, dense): elements larger than dense are ignored */
    S n; PyObject *p, *i; I dense; Bufs B; if (!PyArg_ParseTuple(a, "nOOL", &n, &p, &i, &dense) || take(&B, 2, p, i) < 0) return NULL;
    const I *Ep = PI(0), *Ei = PI(1); S m = LEN(0) - 1, N = m + n; int fail = 1;
    PyObject *o = PyBytes_FromStringAndSize(NULL, n * 8); if (!o) { drop(&B); return NULL; } I *ord = (I *)PyBytes_AS_STRING(o);
    I **el = calloc((size_t)N + 1, sizeof(I *)), *len = calloc((size_t)N + 1, 8), *live = calloc((size_t)N + 1, 8), *w = calloc((size_t)N + 1, 8), *st = calloc((size_t)N + 1, 8);
    I *vp = calloc((size_t)n + 2, 8), *vn = calloc((size_t)n + 1, 8), *deg = calloc((size_t)n + 1, 8), *head = NEW(n + 1), *nx = NEW(n + 1), *pv = NEW(n + 1), *mk = NEW(n + 1), *ve = NULL; char *done = calloc((size_t)n + 1, 1);
    if (!el || !len || !live || !w || !st || !vp || !vn || !deg || !head || !nx || !pv || !mk || !done) goto out;
    Py_BEGIN_ALLOW_THREADS
    for (S e = 0; e < m; e++) { I c = Ep[e + 1] - Ep[e]; if (c < 2 || c > dense) continue; el[e] = NEW(c); if (!el[e]) goto stop; memcpy(el[e], Ei + Ep[e], c * 8); len[e] = live[e] = c; for (I k = 0; k < c; k++) vp[el[e][k] + 1]++; }
    for (S v = 0; v < n; v++) vp[v + 1] += vp[v];
    ve = NEW(vp[n]); if (!ve) goto stop;
    for (S e = 0; e < m; e++) for (I k = 0; k < len[e]; k++) { I v = el[e][k]; ve[vp[v] + vn[v]++] = e; deg[v] += len[e] - 1; }
#define PUT(v) { I d_ = deg[v]; nx[v] = head[d_]; pv[v] = -1; if (head[d_] >= 0) pv[head[d_]] = v; head[d_] = v; if (d_ < lo) lo = d_; }
#define DEL(v) { if (nx[v] >= 0) pv[nx[v]] = pv[v]; if (pv[v] >= 0) nx[pv[v]] = nx[v]; else head[deg[v]] = nx[v]; }
    { I lo = 0; for (S v = 0; v <= n; v++) head[v] = -1;
    for (S v = 0; v < n; v++) mk[v] = -1;
    for (S v = n - 1; v >= 0; v--) { if (deg[v] > n - 1) deg[v] = n - 1; PUT(v) }
    lo = 0; I k = 0, tag = 0;
    while (k < n) {
        while (head[lo] < 0) lo++;
        I v = head[lo]; DEL(v) done[v] = 1; ord[k++] = v;
        I cap = 0; for (I q = vp[v]; q < vp[v] + vn[v]; q++) cap += live[ve[q]];
        if (!cap) continue;
        S ne = m + v; I *L = NEW(cap), c = 0; if (!L) goto stop; mk[v] = v;
        for (I q = vp[v]; q < vp[v] + vn[v]; q++) { I e = ve[q]; if (!el[e]) continue; for (I t = 0; t < len[e]; t++) { I u = el[e][t]; if (!done[u] && mk[u] != v) { mk[u] = v; L[c++] = u; } } free(el[e]); el[e] = NULL; live[e] = 0; }
        if (!c) { free(L); continue; }
        el[ne] = L; tag++;
        for (I t = 0; t < c; t++) { I u = L[t]; for (I q = vp[u]; q < vp[u] + vn[u]; q++) { I e = ve[q]; if (!el[e]) continue; if (st[e] != tag) { st[e] = tag; w[e] = live[e]; } w[e]--; } }
        I kept = 0;
        for (I t = 0; t < c; t++) { I u = L[t], g = 0, d = 0;
            for (I q = vp[u]; q < vp[u] + vn[u]; q++) { I e = ve[q]; if (!el[e]) continue; if (w[e] == 0) continue; d += w[e]; ve[vp[u] + g++] = e; }
            DEL(u)
            if (!g) { done[u] = 1; ord[k++] = u; vn[u] = 0; continue; }
            deg[u] = d; vn[u] = g; L[kept++] = u; }
        for (I t = 0; t < c; t++) ;
        for (I t = 0; t < kept; t++) { I u = L[t]; ve[vp[u] + vn[u]++] = ne; I d = deg[u] + kept - 1; if (d > n - k - 1) d = n - k - 1; if (d < 0) d = 0; deg[u] = d; PUT(u) }
        len[ne] = live[ne] = kept; if (!kept) { free(L); el[ne] = NULL; }
        /* the eliminated pivot and its companions leave the other elements */
        for (I t = 0; t < kept; t++) { I u = L[t]; for (I q = vp[u]; q < vp[u] + vn[u] - 1; q++) if (el[ve[q]] && w[ve[q]] == 0) { free(el[ve[q]]); el[ve[q]] = NULL; } }
    } }
    fail = 0;
stop:;
    Py_END_ALLOW_THREADS
out:
    if (el) for (S e = 0; e < N; e++) free(el[e]);
    free(el); free(len); free(live); free(w); free(st); free(vp); free(vn); free(deg); free(head); free(nx); free(pv); free(mk); free(ve); free(done); drop(&B);
    if (fail) { Py_DECREF(o); return PyErr_NoMemory(); }
    return o;
}

/* ---------------------------------------------------------------- compressed rows: building, turning, merging, picking */
#ifdef __AVX2__
#include <immintrin.h>
#endif
static void sortpair(I *j, double *v, S n, I *tj, double *tv) {   /* by index, stable; t* hold n */
    S i = 1; while (i < n && j[i - 1] <= j[i]) i++;
    if (i >= n) return;
    if (n <= 32) { for (; i < n; i++) { I a = j[i]; double x = v[i]; S k = i; while (k > 0 && j[k - 1] > a) { j[k] = j[k - 1]; v[k] = v[k - 1]; k--; } j[k] = a; v[k] = x; } return; }
    S h = n / 2; sortpair(j, v, h, tj, tv); sortpair(j + h, v + h, n - h, tj, tv); if (j[h - 1] <= j[h]) return;
    memcpy(tj, j, h * 8); memcpy(tv, v, h * 8); S a = 0, b = h, o = 0;
    while (a < h) if (b < n && j[b] < tj[a]) { j[o] = j[b]; v[o++] = v[b++]; } else { j[o] = tj[a]; v[o++] = tv[a++]; }
}
/* every row sorted; then equal neighbours are added (real or int64 values) and the rows moved together. Returns -1 without memory */
static int tidy(S m, I *P, I *J, double *V, int real, int sorted) {
    int bad = 0, dup = 0, nt = threads(P[m] * 4); S r;
#pragma omp parallel num_threads(nt) if (nt > 1) reduction(|:bad, dup)
    { I *tj = NULL; double *tv = NULL; S cap = 0;
#pragma omp for schedule(static)
      for (r = 0; r < m; r++) { S n = P[r + 1] - P[r]; if (n < 2 || bad) continue;
          if (!sorted) { if (n > 32 && n > cap) { free(tj); free(tv); cap = 2 * n; tj = NEW(cap); tv = NEW(cap); if (!tj || !tv) { bad = 1; cap = 0; continue; } } sortpair(J + P[r], V + P[r], n, tj, tv); }
          for (I e = P[r] + 1; e < P[r + 1]; e++) if (J[e] == J[e - 1]) { dup = 1; break; } }
      free(tj); free(tv); }
    if (bad) return -1;
    if (dup) { I o = 0, *W = (I *)V, lo = P[0]; for (r = 0; r < m; r++) { I hi = P[r + 1], e = lo; while (e < hi) { I c = J[e];
        if (real) { double s = V[e++]; while (e < hi && J[e] == c) s += V[e++]; J[o] = c; V[o++] = s; } else { unsigned long long s = (unsigned long long)W[e++]; while (e < hi && J[e] == c) s += (unsigned long long)W[e++]; J[o] = c; W[o++] = (I)s; } } lo = hi; P[r + 1] = o; } }
    return 0;
}
static PyObject *three(PyObject *p, PyObject *j, PyObject *v, I z) {   /* (p, j, v), the last two cut to z */
    if (PyBytes_GET_SIZE(j) != z * 8 && (_PyBytes_Resize(&j, z * 8) < 0 || _PyBytes_Resize(&v, z * 8) < 0)) { Py_XDECREF(p); Py_XDECREF(j); Py_XDECREF(v); return NULL; }
    return Py_BuildValue("(NNN)", p, j, v);
}
#define OUT3(m, z) PyObject *op = PyBytes_FromStringAndSize(NULL, ((m) + 1) * 8), *oj = PyBytes_FromStringAndSize(NULL, (z) * 8), *ov = PyBytes_FromStringAndSize(NULL, (z) * 8); \
    if (!op || !oj || !ov) { Py_XDECREF(op); Py_XDECREF(oj); Py_XDECREF(ov); drop(&B); return PyErr_NoMemory(); } I *p = (I *)PyBytes_AS_STRING(op), *q = (I *)PyBytes_AS_STRING(oj); double *w = (double *)PyBytes_AS_STRING(ov);
#define FAIL3(err) { Py_DECREF(op); Py_DECREF(oj); Py_DECREF(ov); err; return NULL; }
static PyObject *py_compress(PyObject *self, PyObject *a) {   /* (i, j, v, m, n, real) */
    PyObject *i, *j, *v; S m, n; int real; Bufs B; if (!PyArg_ParseTuple(a, "OOOnni", &i, &j, &v, &m, &n, &real) || take(&B, 3, i, j, v) < 0) return NULL;
    S z = LEN(0); const I *R = PI(0), *C = PI(1); const double *V = PD(2); int bad = 0; OUT3(m, z) I *at = NEW(m + 1); if (!at) { drop(&B); FAIL3(PyErr_NoMemory()) }
    Py_BEGIN_ALLOW_THREADS
    memset(p, 0, (m + 1) * 8); for (S k = 0; k < z; k++) { if (R[k] < 0 || R[k] >= m || C[k] < 0 || C[k] >= n) { bad = 1; break; } p[R[k] + 1]++; }
    if (!bad) { for (S r = 0; r < m; r++) p[r + 1] += p[r]; memcpy(at, p, m * 8); for (S k = 0; k < z; k++) { I e = at[R[k]]++; q[e] = C[k]; w[e] = V[k]; } if (tidy(m, p, q, w, real, 0)) bad = 2; }
    Py_END_ALLOW_THREADS
    free(at); drop(&B); if (bad == 1) FAIL3(PyErr_SetString(PyExc_ValueError, "an index is outside the matrix")) if (bad) FAIL3(PyErr_NoMemory())
    return three(op, oj, ov, p[m]);
}
static PyObject *py_flip(PyObject *self, PyObject *a) {       /* (p, j, v, n, real): compressed rows into compressed columns, or back */
    PyObject *i, *j, *v; S n; int real; Bufs B; if (!PyArg_ParseTuple(a, "OOOni", &i, &j, &v, &n, &real) || take(&B, 3, i, j, v) < 0) return NULL;
    S m = LEN(0) - 1; const I *P = PI(0), *C = PI(1); S z = P[m]; const double *V = PD(2); int bad = LEN(1) < z || LEN(2) < z; OUT3(n, z) I *at = NEW(n + 1); if (!at) { drop(&B); FAIL3(PyErr_NoMemory()) }
    Py_BEGIN_ALLOW_THREADS
    memset(p, 0, (n + 1) * 8); for (S k = 0; k < z && !bad; k++) { if (C[k] < 0 || C[k] >= n) bad = 1; else p[C[k] + 1]++; }
    if (!bad) { for (S r = 0; r < n; r++) p[r + 1] += p[r]; memcpy(at, p, n * 8); for (S r = 0; r < m; r++) for (I k = P[r]; k < P[r + 1]; k++) { I e = at[C[k]]++; q[e] = r; w[e] = V[k]; } tidy(n, p, q, w, real, 1); }
    Py_END_ALLOW_THREADS
    free(at); drop(&B); if (bad) FAIL3(PyErr_SetString(PyExc_ValueError, "an index is outside the matrix"))
    return three(op, oj, ov, p[n]);
}
static PyObject *py_state(PyObject *self, PyObject *a) {      /* (p, j): 0 unsorted, 1 sorted, 2 sorted without duplicates */
    PyObject *i, *j; Bufs B; if (!PyArg_ParseTuple(a, "OO", &i, &j) || take(&B, 2, i, j) < 0) return NULL;
    S m = LEN(0) - 1, z = LEN(1); const I *P = PI(0), *C = PI(1); int s = 2; for (S r = 0; r < m && s; r++) for (I k = P[r] + 1; k < P[r + 1] && k < z; k++) if (C[k] <= C[k - 1]) { if (C[k] < C[k - 1]) { s = 0; break; } s = 1; }
    drop(&B); return PyLong_FromLong(s);
}
#define MERGE(T, BOTH, LEFT, RIGHT) { const T *V = B.b[2].buf, *W = B.b[5].buf; T *O = (T *)w; for (S r = 0; r < m; r++) { I e = P[r], E = P[r + 1], f = Q[r], F = Q[r + 1]; \
    while (e < E || f < F) { I c; T s; if (f >= F || (e < E && J[e] < K[f])) { T x = V[e]; c = J[e++]; s = LEFT; } else if (e >= E || K[f] < J[e]) { T y = W[f]; c = K[f++]; s = RIGHT; } else { T x = V[e], y = W[f]; c = J[e++]; f++; s = BOTH; } q[o] = c; O[o] = s; o += s != 0; } p[r + 1] = o; } }
#define UL(x) ((unsigned long long)(x))
static PyObject *py_merge(PyObject *self, PyObject *a) {      /* (p, j, v, p, j, v, op, real): add, subtract, multiply, maximum, minimum of sorted rows without duplicates; zeros are left out */
    PyObject *i, *j, *v, *g, *h, *k; int f_, real; Bufs B; if (!PyArg_ParseTuple(a, "OOOOOOii", &i, &j, &v, &g, &h, &k, &f_, &real) || take(&B, 6, i, j, v, g, h, k) < 0) return NULL;
    S m = LEN(0) - 1; const I *P = PI(0), *J = PI(1), *Q = PI(3), *K = PI(4); I o = 0; if (LEN(3) != m + 1) { drop(&B); PyErr_SetString(PyExc_ValueError, "inconsistent shapes"); return NULL; }
    S z = P[m] + Q[m] + 1; OUT3(m, z) p[0] = 0;
    Py_BEGIN_ALLOW_THREADS
    if (real) switch (f_) { case 0: MERGE(double, x + y, x, y) break; case 1: MERGE(double, x - y, x, -y) break; case 2: MERGE(double, x * y, 0, 0) break; case 3: MERGE(double, (x >= y || x != x) ? x : y, (x >= 0 || x != x) ? x : 0, (y >= 0 || y != y) ? y : 0) break; default: MERGE(double, (x <= y || x != x) ? x : y, (x <= 0 || x != x) ? x : 0, (y <= 0 || y != y) ? y : 0) }
    else switch (f_) { case 0: MERGE(I, (I)(UL(x) + UL(y)), x, y) break; case 1: MERGE(I, (I)(UL(x) - UL(y)), x, (I)(0 - UL(y))) break; case 2: MERGE(I, (I)(UL(x) * UL(y)), 0, 0) break; case 3: MERGE(I, x >= y ? x : y, x >= 0 ? x : 0, y >= 0 ? y : 0) break; default: MERGE(I, x <= y ? x : y, x <= 0 ? x : 0, y <= 0 ? y : 0) }
    Py_END_ALLOW_THREADS
    drop(&B); return three(op, oj, ov, o);
}
static PyObject *py_pick(PyObject *self, PyObject *a) {       /* (p, j, v, rows, lo, hi): these rows, with the columns lo to hi - 1 only */
    PyObject *i, *j, *v, *r_; I lo, hi; Bufs B; if (!PyArg_ParseTuple(a, "OOOOLL", &i, &j, &v, &r_, &lo, &hi) || take(&B, 4, i, j, v, r_) < 0) return NULL;
    S n = LEN(3); const I *P = PI(0), *J = PI(1), *R = PI(3); const double *V = PD(2); I z = 0, o = 0; for (S r = 0; r < n; r++) z += P[R[r] + 1] - P[R[r]]; OUT3(n, z) p[0] = 0;
    Py_BEGIN_ALLOW_THREADS
    for (S r = 0; r < n; r++) { for (I e = P[R[r]]; e < P[R[r] + 1]; e++) { I c = J[e]; q[o] = c - lo; w[o] = V[e]; o += c >= lo && c < hi; if (o == z) break; } p[r + 1] = o; }
    Py_END_ALLOW_THREADS
    drop(&B); return three(op, oj, ov, o);
}
static PyObject *py_pickcols(PyObject *self, PyObject *a) {   /* (p, j, v, cols, n): these columns, in any order and more than once */
    PyObject *i, *j, *v, *c_; S n; Bufs B; if (!PyArg_ParseTuple(a, "OOOOn", &i, &j, &v, &c_, &n) || take(&B, 4, i, j, v, c_) < 0) return NULL;
    S m = LEN(0) - 1, k = LEN(3); const I *P = PI(0), *J = PI(1), *C = PI(3); const double *V = PD(2); I *at = calloc((size_t)n + 2, 8), *to = NEW(k), z = 0, o = 0; if (!at || !to) { free(at); free(to); drop(&B); return PyErr_NoMemory(); }
    for (S s = 0; s < k; s++) at[C[s] + 2]++; for (S s = 0; s < n; s++) at[s + 2] += at[s + 1]; for (S s = 0; s < k; s++) to[at[C[s] + 1]++] = s;
    for (I e = 0; e < P[m]; e++) z += at[J[e] + 1] - at[J[e]];
    int bad = 0; PyObject *op = PyBytes_FromStringAndSize(NULL, (m + 1) * 8), *oj = PyBytes_FromStringAndSize(NULL, z * 8), *ov = PyBytes_FromStringAndSize(NULL, z * 8);
    if (!op || !oj || !ov) bad = 1; else { I *p = (I *)PyBytes_AS_STRING(op), *q = (I *)PyBytes_AS_STRING(oj); double *w = (double *)PyBytes_AS_STRING(ov); p[0] = 0;
        Py_BEGIN_ALLOW_THREADS
        for (S r = 0; r < m; r++) { for (I e = P[r]; e < P[r + 1]; e++) for (I s = at[J[e]]; s < at[J[e] + 1]; s++) { q[o] = to[s]; w[o++] = V[e]; } p[r + 1] = o; }
        { S r; I *tj = NEW(k + 1); double *tv = NEW(k + 1); if (!tj || !tv) bad = 1; else for (r = 0; r < m; r++) if (p[r + 1] - p[r] <= k) sortpair(q + p[r], w + p[r], p[r + 1] - p[r], tj, tv); else { I *x = NEW(p[r + 1] - p[r]); double *y = NEW(p[r + 1] - p[r]); if (x && y) sortpair(q + p[r], w + p[r], p[r + 1] - p[r], x, y); else bad = 1; free(x); free(y); } free(tj); free(tv); }
        Py_END_ALLOW_THREADS }
    free(at); free(to); drop(&B); if (bad) { Py_XDECREF(op); Py_XDECREF(oj); Py_XDECREF(ov); return PyErr_NoMemory(); }
    return Py_BuildValue("(NNN)", op, oj, ov);
}
static PyObject *py_matvect(PyObject *self, PyObject *a) {    /* (p, i, x, X, m, k): compressed columns times X, m rows in the answer */
    PyObject *p, *j, *x, *y; S m, k; Bufs B; if (!PyArg_ParseTuple(a, "OOOOnn", &p, &j, &x, &y, &m, &k) || take(&B, 4, p, j, x, y) < 0) return NULL;
    PyObject *o = PyBytes_FromStringAndSize(NULL, m * k * 8); if (!o) { drop(&B); return NULL; } S n = LEN(0) - 1;
    const I *P = PI(0), *J = PI(1); const double *V = PD(2), *X = PD(3); double *O = (double *)PyBytes_AS_STRING(o); memset(O, 0, m * k * 8);
    Py_BEGIN_ALLOW_THREADS
    for (S c = 0; c < n; c++) if (k == 1) { double t = X[c]; for (I e = P[c]; e < P[c + 1]; e++) O[J[e]] += V[e] * t; } else { const double *s = X + c * k; for (I e = P[c]; e < P[c + 1]; e++) { double v = V[e], *d = O + J[e] * k; for (S r = 0; r < k; r++) d[r] += v * s[r]; } }
    Py_END_ALLOW_THREADS
    drop(&B); return o;
}
static double dotp(const double *a, const double *b, S n) {
    double s = 0; S i = 0;
#ifdef __AVX2__
    __m256d x = _mm256_setzero_pd(), y = x, z = x, t = x; for (; i + 16 <= n; i += 16) { x = _mm256_add_pd(x, _mm256_mul_pd(_mm256_loadu_pd(a + i), _mm256_loadu_pd(b + i))); y = _mm256_add_pd(y, _mm256_mul_pd(_mm256_loadu_pd(a + i + 4), _mm256_loadu_pd(b + i + 4)));
        z = _mm256_add_pd(z, _mm256_mul_pd(_mm256_loadu_pd(a + i + 8), _mm256_loadu_pd(b + i + 8))); t = _mm256_add_pd(t, _mm256_mul_pd(_mm256_loadu_pd(a + i + 12), _mm256_loadu_pd(b + i + 12))); }
    double h[4]; _mm256_storeu_pd(h, _mm256_add_pd(_mm256_add_pd(x, y), _mm256_add_pd(z, t))); s = h[0] + h[1] + h[2] + h[3];
#endif
    for (; i < n; i++) s += a[i] * b[i]; return s;
}
static PyObject *py_orth(PyObject *self, PyObject *a) {       /* (V, W, k, n, w): w minus its part along the first k rows of V, twice; W holds the rows the products are taken with. Returns (w, h, |w|) */
    PyObject *V_, *W_, *w_; S k, n; Bufs B; if (!PyArg_ParseTuple(a, "OOnnO", &V_, &W_, &k, &n, &w_) || take(&B, 3, V_, W_, w_) < 0) return NULL;
    if (LEN(0) < k * n || LEN(1) < k * n || LEN(2) != n) { drop(&B); PyErr_SetString(PyExc_ValueError, "sizes do not fit"); return NULL; }
    S nb = (n + 1023) / 1024; PyObject *o = PyBytes_FromStringAndSize((const char *)B.b[2].buf, n * 8), *h = PyBytes_FromStringAndSize(NULL, k * 8); double *c = calloc((size_t)k + 1, 8), *t = NEW(nb * (k + 1)); if (!o || !h || !c || !t) { Py_XDECREF(o); Py_XDECREF(h); free(c); free(t); drop(&B); return PyErr_NoMemory(); }
    const double *V = PD(0), *W = PD(1); double *w = (double *)PyBytes_AS_STRING(o), *H = (double *)PyBytes_AS_STRING(h), nrm = 0; memset(H, 0, k * 8); int nt = threads((I)k * n / 4); if (nt > 4) nt = 4;
    Py_BEGIN_ALLOW_THREADS
    for (int pass = 0; pass < 3; pass++) { S b;               /* in pieces that stay in the cache: take off the last coefficients, then find the next ones (at the end, the length) */
#pragma omp parallel for schedule(static) num_threads(nt) if (nt > 1)
        for (b = 0; b < nb; b++) { S lo = b * 1024, m = lo + 1024 < n ? 1024 : n - lo, r = 0; double *y = w + lo;
            if (pass) for (; r < k; r += 4) { S g = k - r < 4 ? k - r : 4; const double *v = V + r * n + lo; if (g < 4) { for (S q = 0; q < g; q++) { double z = c[r + q]; const double *x = v + q * n; for (S e = 0; e < m; e++) y[e] -= z * x[e]; } break; }
                const double *v1 = v + n, *v2 = v1 + n, *v3 = v2 + n; double z0 = c[r], z1 = c[r + 1], z2 = c[r + 2], z3 = c[r + 3]; for (S e = 0; e < m; e++) y[e] -= (z0 * v[e] + z1 * v1[e]) + (z2 * v2[e] + z3 * v3[e]); }
            if (pass < 2) for (r = 0; r < k; r++) t[b * k + r] = dotp(W + r * n + lo, y, m); else t[b] = dotp(y, y, m); }
        if (pass == 2) { for (b = 0; b < nb; b++) nrm += t[b]; break; }
        for (S r = 0; r < k; r++) { double z = 0; for (b = 0; b < nb; b++) z += t[b * k + r]; c[r] = z; H[r] += z; } }
    Py_END_ALLOW_THREADS
    free(c); free(t); drop(&B); return Py_BuildValue("(NNd)", o, h, sqrt(nrm));
}
static PyObject *py_orthz(PyObject *self, PyObject *a) {      /* the same for complex numbers, with real and imaginary parts apart: (Vr, Vi, Wr, Wi, k, n, wr, wi) gives (wr, wi, hr, hi, |w|) */
    PyObject *q[6]; S k, n; Bufs B; if (!PyArg_ParseTuple(a, "OOOOnnOO", q, q + 1, q + 2, q + 3, &k, &n, q + 4, q + 5) || take(&B, 6, q[0], q[1], q[2], q[3], q[4], q[5]) < 0) return NULL;
    for (int i = 0; i < 6; i++) if (LEN(i) < (i < 4 ? k * n : n)) { drop(&B); PyErr_SetString(PyExc_ValueError, "sizes do not fit"); return NULL; }
    S nb = (n + 1023) / 1024; PyObject *o[4]; double *p[4], *c = calloc((size_t)(2 * k + 2), 8), *t = NEW(nb * (2 * k + 2)), nrm = 0; int bad = !c || !t; for (int i = 0; i < 4; i++) { o[i] = PyBytes_FromStringAndSize(i < 2 ? (const char *)B.b[4 + i].buf : NULL, (i < 2 ? n : k) * 8); if (!o[i]) bad = 1; else p[i] = (double *)PyBytes_AS_STRING(o[i]); }
    if (bad) { for (int i = 0; i < 4; i++) Py_XDECREF(o[i]); free(c); free(t); drop(&B); return PyErr_NoMemory(); }
    const double *Vr = PD(0), *Vi = PD(1), *Wr = PD(2), *Wi = PD(3); memset(p[2], 0, k * 8); memset(p[3], 0, k * 8); int nt = threads((I)k * n); if (nt > 4) nt = 4;
    Py_BEGIN_ALLOW_THREADS
    for (int pass = 0; pass < 3; pass++) { S b;
#pragma omp parallel for schedule(static) num_threads(nt) if (nt > 1)
        for (b = 0; b < nb; b++) { S lo = b * 1024, m = lo + 1024 < n ? 1024 : n - lo; double *x = p[0] + lo, *y = p[1] + lo, *u = t + b * (2 * k + 2);
            if (pass) for (S r = 0; r < k; r++) { const double *v = Vr + r * n + lo, *w = Vi + r * n + lo; double f = c[2 * r], g = c[2 * r + 1]; for (S e = 0; e < m; e++) { x[e] -= f * v[e] - g * w[e]; y[e] -= f * w[e] + g * v[e]; } }
            if (pass < 2) for (S r = 0; r < k; r++) { const double *v = Wr + r * n + lo, *w = Wi + r * n + lo; u[2 * r] = dotp(v, x, m) + dotp(w, y, m); u[2 * r + 1] = dotp(v, y, m) - dotp(w, x, m); } else u[0] = dotp(x, x, m) + dotp(y, y, m); }
        if (pass == 2) { for (b = 0; b < nb; b++) nrm += t[b * (2 * k + 2)]; break; }
        for (S r = 0; r < 2 * k; r++) { double z = 0; for (b = 0; b < nb; b++) z += t[b * (2 * k + 2) + r]; c[r] = z; p[2 + (r & 1)][r / 2] += z; } }
    Py_END_ALLOW_THREADS
    free(c); free(t); drop(&B); return Py_BuildValue("(NNNNd)", o[0], o[1], o[2], o[3], sqrt(nrm));
}
static PyObject *py_colpost(PyObject *self, PyObject *a) {    /* (m, p, i, q): the column order q, rearranged so that every subtree of the elimination tree of A'A is contiguous. The fill stays the same */
    S m; PyObject *p, *i, *q_; Bufs B; if (!PyArg_ParseTuple(a, "nOOO", &m, &p, &i, &q_) || take(&B, 3, p, i, q_) < 0) return NULL;
    S n = LEN(2); const I *P = PI(0), *R = PI(1), *q = PI(2); I *par = NEW(n), *anc = NEW(n), *prev = NEW(m), *head = NEW(n), *next = NEW(n), *st = NEW(n); PyObject *o = PyBytes_FromStringAndSize(NULL, n * 8);
    if (o && par && anc && prev && head && next && st) { I *w = (I *)PyBytes_AS_STRING(o), c = 0; for (S r = 0; r < m; r++) prev[r] = -1;
        for (S k = 0; k < n; k++) { par[k] = anc[k] = -1; for (I e = P[q[k]]; e < P[q[k] + 1]; e++) { I x = prev[R[e]]; while (x != -1 && x < k) { I y = anc[x]; anc[x] = k; if (y == -1) par[x] = k; x = y; } prev[R[e]] = k; } head[k] = -1; }
        for (S k = n - 1; k >= 0; k--) if (par[k] != -1) { next[k] = head[par[k]]; head[par[k]] = k; }
        for (S k = 0; k < n; k++) if (par[k] == -1) { I t = 0; st[0] = k; while (t >= 0) { I x = st[t], y = head[x]; if (y == -1) { t--; w[c++] = q[x]; } else { head[x] = next[y]; st[++t] = y; } } } }
    else { Py_XDECREF(o); o = NULL; PyErr_NoMemory(); }
    free(par); free(anc); free(prev); free(head); free(next); free(st); drop(&B); return o;
}

/* ---------------------------------------------------------------- LU and triangular solves, for real and complex numbers */
typedef struct { double r, i; } Z;
static Z zmul(Z a, Z b) { Z c = {a.r * b.r - a.i * b.i, a.r * b.i + a.i * b.r}; return c; }
static Z zdiv(Z a, Z b) { Z c; if (fabs(b.r) >= fabs(b.i)) { double t = b.i / b.r, d = b.r + b.i * t; c.r = (a.r + a.i * t) / d; c.i = (a.i - a.r * t) / d; } else { double t = b.r / b.i, d = b.r * t + b.i; c.r = (a.r * t + a.i) / d; c.i = (a.i * t - a.r) / d; } return c; }
static Z zsub(Z a, Z b) { Z c = {a.r - b.r, a.i - b.i}; return c; }
static Z zconj(Z a) { a.i = -a.i; return a; }

#define LU_CODE(NAME, T, MUL, DIV, SUB, ABS, CONJ, UNIT, WIDE) \
static int grow_##NAME(I **i, T **x, I *cap, I need) { if (need <= *cap) return 0; I c = *cap * 2 > need ? *cap * 2 : need; I *a = realloc(*i, (size_t)c * 8); if (!a) return -1; *i = a; T *b = realloc(*x, (size_t)c * sizeof(T)); if (!b) return -1; *x = b; *cap = c; return 0; } \
/* returns 0, or -1 without memory, or k + 1 when column k has no pivot */ \
static I lu_##NAME(S n, const I *Ap, const I *Ai, const T *Ax, const I *q, double tol, double dropt, I *Lp, I **Li, T **Lx, I *Up, I **Ui, T **Ux, I *pinv) { \
    I cl = 4 * Ap[n] + n + 16, cu = cl, nl = 0, nu = 0, ret = -1; T *x = calloc((size_t)n + 1, sizeof(T)); I *top = NEW(n), *stk = NEW(n), *pos = NEW(n), *mark = NEW(n); T one = UNIT; \
    *Li = malloc((size_t)cl * 8); *Lx = malloc((size_t)cl * sizeof(T)); *Ui = malloc((size_t)cu * 8); *Ux = malloc((size_t)cu * sizeof(T)); \
    if (!x || !top || !stk || !pos || !mark || !*Li || !*Lx || !*Ui || !*Ux) goto done; \
    for (S i = 0; i < n; i++) pinv[i] = mark[i] = -1; \
    for (S k = 0; k < n; k++) { I col = q[k], t = n; double big = 0, norm = 0; Lp[k] = nl; Up[k] = nu; \
        if (grow_##NAME(Li, Lx, &cl, nl + n - k + 1) || grow_##NAME(Ui, Ux, &cu, nu + k + 2)) goto done; \
        for (I e = Ap[col]; e < Ap[col + 1]; e++) { I r = Ai[e]; if (mark[r] == k) continue; I h = 0; stk[0] = r; mark[r] = k; pos[0] = pinv[r] < 0 ? 0 : Lp[pinv[r]] + 1; \
            while (h >= 0) { I j = pinv[stk[h]], go = 0; if (j >= 0) { I end = Lp[j + 1]; const I *L_ = *Li; while (pos[h] < end) { I c = L_[pos[h]++]; if (mark[c] != k) { mark[c] = k; h++; stk[h] = c; pos[h] = pinv[c] < 0 ? 0 : Lp[pinv[c]] + 1; go = 1; break; } } } \
                if (!go) top[--t] = stk[h--]; } } \
        for (I e = Ap[col]; e < Ap[col + 1]; e++) { x[Ai[e]] = Ax[e]; double v = ABS(Ax[e]); if (v > norm) norm = v; } \
        for (I s = t; s < n; s++) { I r = top[s], j = pinv[r]; if (j < 0) { continue; } T v = x[r]; if (dropt > 0 && ABS(v) < dropt * norm) { T z = {0}; x[r] = z; continue; } if (ABS(v) == 0) continue; \
            const I *L_ = *Li; const T *X_ = *Lx; I end = Lp[j + 1]; for (I e = Lp[j] + 1; e < end; e++) x[L_[e]] = SUB(x[L_[e]], MUL(X_[e], v)); } \
        I piv = -1; for (I s = t; s < n; s++) { I r = top[s]; if (pinv[r] < 0) { double v = ABS(x[r]); if (v > big || v != v) { big = v; piv = r; } } } \
        if (piv < 0 || big == 0 || big != big) { if (dropt > 0) { if (piv < 0) for (I s = t; s < n; s++) if (pinv[top[s]] < 0) { piv = top[s]; break; } if (piv < 0) for (S r = 0; r < n; r++) if (pinv[r] < 0) { piv = r; break; } { T z = UNIT; x[piv] = z; } if (mark[piv] != k) { mark[piv] = k; top[--t] = piv; } } else { ret = k + 1; goto done; } } \
        else if (pinv[col] < 0 && mark[col] == k && ABS(x[col]) >= tol * big && ABS(x[col]) > 0) piv = col; \
        T pv = x[piv]; pinv[piv] = k; (*Li)[nl] = piv; (*Lx)[nl++] = one; \
        for (I s = t; s < n; s++) { I r = top[s]; T v = x[r], z = {0}; x[r] = z; if (r == piv) continue; if (pinv[r] >= 0) { if (dropt > 0 && ABS(v) == 0) continue; (*Ui)[nu] = pinv[r]; (*Ux)[nu++] = v; } \
            else { if (dropt > 0 && ABS(v) < dropt * ABS(pv)) continue; (*Li)[nl] = r; (*Lx)[nl++] = DIV(v, pv); } } \
        (*Ui)[nu] = k; (*Ux)[nu++] = pv; Lp[k + 1] = nl; } \
    Lp[n] = nl; Up[n] = nu; for (I e = 0; e < nl; e++) (*Li)[e] = pinv[(*Li)[e]]; ret = 0; \
done: free(x); free(top); free(stk); free(pos); free(mark); return ret; } \
/* T x = b in place for a triangle in compressed columns; the diagonal is the first (lower) or last (upper) entry of its column. trans: 0 as is, 1 transposed, 2 conjugate transposed */ \
static I tr_##NAME(S n, const I *P, const I *J, const T *X, T *b, S k, int upper, int trans, int unit) { \
    for (S s = 0; s < n; s++) { S c = (upper != 0) == (trans != 0) ? s : n - 1 - s; I lo = P[c], hi = P[c + 1]; T d = UNIT; \
        if (upper) { if (hi > lo && J[hi - 1] == c) d = X[--hi]; else if (!unit) return c + 1; } else { if (hi > lo && J[lo] == c) d = X[lo++]; else if (!unit) return c + 1; } \
        if (!unit && ABS(d) == 0) return c + 1; if (trans == 2) d = CONJ(d); T *y = b + c * k; \
        if (!trans) { for (S r = 0; r < k; r++) { if (!unit) y[r] = DIV(y[r], d); T v = y[r]; if (ABS(v) != 0) for (I e = lo; e < hi; e++) b[J[e] * k + r] = SUB(b[J[e] * k + r], MUL(X[e], v)); } } \
        else for (S r = 0; r < k; r++) { T v = y[r]; for (I e = lo; e < hi; e++) v = SUB(v, MUL(trans == 2 ? CONJ(X[e]) : X[e], b[J[e] * k + r])); y[r] = unit ? v : DIV(v, d); } } \
    return 0; }
#define RMUL(a, b) ((a) * (b))
#define RDIV(a, b) ((a) / (b))
#define RSUB(a, b) ((a) - (b))
#define RID(a) (a)
#define ZABS(a) hypot((a).r, (a).i)
LU_CODE(d, double, RMUL, RDIV, RSUB, fabs, RID, {1.0}, 1)
LU_CODE(z, Z, zmul, zdiv, zsub, ZABS, zconj, {1.0}, 2)

/* The same factorization for real numbers in blocks. Neighbouring columns of L with the same rows form a supernode: they are searched as one, and applied as a small dense triangle
   and a dense block. Only the last column of a supernode needs a row list for the search, and that list is cut at the first k with L(k, j) and U(j, k) both present */
#define SMAX 64
static void block(double *restrict y, const double *restrict X, const I *off, const double *u, S w, S nb) {   /* y = sum of u[c] * X[off[c] ...] */
    memset(y, 0, nb * 8); S c = 0;
    for (; c + 4 <= w; c += 4) { const double *a = X + off[c], *b = X + off[c + 1], *d = X + off[c + 2], *e = X + off[c + 3]; double p = u[c], q = u[c + 1], r = u[c + 2], s = u[c + 3]; S i = 0;
#ifdef __AVX2__
        __m256d P = _mm256_set1_pd(p), Q = _mm256_set1_pd(q), R = _mm256_set1_pd(r), T = _mm256_set1_pd(s);
        for (; i + 4 <= nb; i += 4) _mm256_storeu_pd(y + i, _mm256_add_pd(_mm256_loadu_pd(y + i), _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(P, _mm256_loadu_pd(a + i)), _mm256_mul_pd(Q, _mm256_loadu_pd(b + i))), _mm256_add_pd(_mm256_mul_pd(R, _mm256_loadu_pd(d + i)), _mm256_mul_pd(T, _mm256_loadu_pd(e + i))))));
#endif
        for (; i < nb; i++) y[i] += (p * a[i] + q * b[i]) + (r * d[i] + s * e[i]); }
    for (; c < w; c++) { const double *a = X + off[c]; double p = u[c]; for (S i = 0; i < nb; i++) y[i] += p * a[i]; }
}
static I slu(S n, const I *Ap, const I *Ai, const double *Ax, const I *q, double tol, I *Lp, I **Li, double **Lx, I *Up, I **Ui, double **Ux, I *pinv) {
    I cl = 4 * Ap[n] + n + 16, cu = cl, cd = cl, nl = 0, nu = 0, nd = 0, ret = -1, ns = 0; double *x = calloc((size_t)n + 1, 8), *y = NEW(n), u[SMAX]; I off[SMAX];
    I *top = NEW(n), *stk = NEW(n), *pos = NEW(n), *mark = NEW(n), *stamp = NEW(n), *low = NEW(n), *sup = NEW(n), *last = NEW(n), *first = NEW(n), *ds = NEW(n), *de = NEW(n), *N = NEW(n), *prow = NEW(n), *D = NEW(cd); char *cut = calloc((size_t)n + 1, 1);
    *Li = NEW(cl); *Lx = NEW(cl); *Ui = NEW(cu); *Ux = NEW(cu);
    if (!x || !y || !top || !stk || !pos || !mark || !stamp || !low || !sup || !last || !first || !ds || !de || !N || !prow || !D || !cut || !*Li || !*Lx || !*Ui || !*Ux) goto done;
    for (S i = 0; i < n; i++) pinv[i] = mark[i] = stamp[i] = -1;
    for (S k = 0; k < n; k++) { I col = q[k], t = n, c = 0, open = k ? sup[k - 1] : -1; Lp[k] = nl; Up[k] = nu;
        if (grow_d(Li, Lx, &cl, nl + n - k + 1) || grow_d(Ui, Ux, &cu, nu + k + 2)) goto done;
        const I *own = *Li;
#define VISIT(r) { I r_ = (r), j_ = pinv[r_]; if (j_ < 0) { if (mark[r_] != k) { mark[r_] = k; N[c++] = r_; } } else { I s_ = sup[j_]; if (stamp[s_] == k) { if (j_ < low[s_]) low[s_] = j_; } else { stamp[s_] = k; low[s_] = j_; h++; stk[h] = s_; pos[h] = s_ == open ? Lp[k - 1] + 1 : ds[s_]; } } }
        for (I e = Ap[col]; e < Ap[col + 1]; e++) { I h = -1; VISIT(Ai[e]) while (h >= 0) { I s = stk[h], h0 = h; const I *R = s == open ? own : D; I end = s == open ? nl : de[s]; while (pos[h0] < end && h == h0) { I r = R[pos[h0]++]; VISIT(r) } if (h == h0) { top[--t] = s; h--; } } x[Ai[e]] = Ax[e]; }
        for (I a = t; a < n; a++) { I s = top[a], f = low[s], l = last[s], w = l - f + 1, nb = Lp[l + 1] - Lp[l] - 1; const I *R = *Li + Lp[l] + 1; const double *X = *Lx; int any = 0;
            for (I i = 0; i < w; i++) { I r = prow[f + i]; u[i] = x[r]; x[r] = 0; }
            for (I i = 0; i < w; i++) { double v = u[i]; const double *z = X + Lp[f + i] + 1; off[i] = Lp[f + i] + w - i; if (v != 0) { any = 1; for (I g = i + 1; g < w; g++) u[g] -= v * z[g - i - 1]; } (*Ui)[nu] = f + i; (*Ux)[nu++] = v; }
            if (!any) continue;
            if (w == 1) { const double *z = X + off[0]; double v = u[0]; for (I i = 0; i < nb; i++) x[R[i]] -= z[i] * v; }
            else { block(y, X, off, u, w, nb); for (I i = 0; i < nb; i++) x[R[i]] -= y[i]; } }
        I piv = -1; double big = 0; for (I i = 0; i < c; i++) { double v = fabs(x[N[i]]); if (v > big || v != v) { big = v; piv = N[i]; } }
        if (piv < 0 || big == 0 || big != big) { ret = k + 1; goto done; }
        if (pinv[col] < 0 && mark[col] == k && fabs(x[col]) >= tol * big && x[col] != 0) piv = col;
        double pv = x[piv]; pinv[piv] = k; prow[k] = piv; (*Ui)[nu] = k; (*Ux)[nu++] = pv;
        I *J = *Li; double *X = *Lx; const I *R = N;
        if (open >= 0 && stamp[open] == k && c == Lp[k] - Lp[k - 1] - 1 && k - first[open] < SMAX) {   /* the rows of the column before, without its pivot */
            I g = Lp[k - 1] + 1; while (J[g] != piv) g++; g -= Lp[k - 1] + 1;
            if (g) for (I j = first[open]; j < k; j++) { I a = Lp[j] + k - j, b = a + g, i = J[a]; double v = X[a]; J[a] = J[b]; J[b] = i; X[a] = X[b]; X[b] = v; }
            R = J + Lp[k - 1] + 1; sup[k] = open; last[open] = k; }
        else { if (open >= 0) { I m = Lp[k] - Lp[k - 1] - 1; if (nd + m > cd) { cd = 2 * (nd + m); I *b = realloc(D, (size_t)cd * 8); if (!b) goto done; D = b; } memcpy(D + nd, J + Lp[k - 1] + 1, m * 8); ds[open] = nd; nd += m; de[open] = nd; }
            sup[k] = ns; first[ns] = last[ns] = k; ns++; }
        J[nl] = piv; X[nl++] = 1; for (I i = 0; i < c; i++) { I r = R[i]; if (r != piv) { J[nl] = r; X[nl++] = x[r] / pv; } } for (I i = 0; i < c; i++) x[N[i]] = 0;
        for (I a = t; a < n; a++) { I s = top[a]; if (cut[s] || s == sup[k]) continue; I g = ds[s], e = de[s]; while (g < e && D[g] != piv) g++; if (g == e) continue;
            I lo = ds[s], hi = e; while (lo < hi) { if (pinv[D[lo]] >= 0) lo++; else { I r = D[lo]; D[lo] = D[--hi]; D[hi] = r; } } de[s] = lo; cut[s] = 1; }
        Lp[k + 1] = nl; }
    Lp[n] = nl; Up[n] = nu; for (I e = 0; e < nl; e++) (*Li)[e] = pinv[(*Li)[e]]; ret = 0;
done: free(x); free(y); free(top); free(stk); free(pos); free(mark); free(stamp); free(low); free(sup); free(last); free(first); free(ds); free(de); free(N); free(prow); free(D); free(cut); return ret;
}

static PyObject *py_lu(PyObject *self, PyObject *a) {         /* (n, p, i, x, colorder, complex, pivot threshold, drop tolerance) */
    S n; PyObject *p, *i, *x, *q; int cx; double tol, dt; Bufs B; if (!PyArg_ParseTuple(a, "nOOOOidd", &n, &p, &i, &x, &q, &cx, &tol, &dt) || take(&B, 4, p, i, x, q) < 0) return NULL;
    I *Lp = NEW(n + 1), *Up = NEW(n + 1), *Li = NULL, *Ui = NULL, *pinv = NEW(n + 1), r = -1; void *Lx = NULL, *Ux = NULL; PyObject *o = NULL;
    if (Lp && Up && pinv) {
        Py_BEGIN_ALLOW_THREADS
        r = cx ? lu_z(n, PI(0), PI(1), (const Z *)PD(2), PI(3), tol, dt, Lp, &Li, (Z **)&Lx, Up, &Ui, (Z **)&Ux, pinv) : dt <= 0 ? slu(n, PI(0), PI(1), PD(2), PI(3), tol, Lp, &Li, (double **)&Lx, Up, &Ui, (double **)&Ux, pinv) : lu_d(n, PI(0), PI(1), PD(2), PI(3), tol, dt, Lp, &Li, (double **)&Lx, Up, &Ui, (double **)&Ux, pinv);
        if (r == 0 && !cx && (tidy(n, Lp, Li, Lx, 1, 0) || tidy(n, Up, Ui, Ux, 1, 0))) r = -1;
        Py_END_ALLOW_THREADS
    }
    if (r == 0) { S w = cx ? 2 : 1; o = Py_BuildValue("(NNNNNNN)", bytes(Lp, n + 1), bytes(Li, Lp[n]), bytes(Lx, Lp[n] * w), bytes(Up, n + 1), bytes(Ui, Up[n]), bytes(Ux, Up[n] * w), bytes(pinv, n)); }
    else if (r > 0) o = PyLong_FromLongLong(r); else PyErr_NoMemory();
    free(Lp); free(Up); free(Li); free(Ui); free(Lx); free(Ux); free(pinv); drop(&B); return o;
}
static PyObject *py_trsolve(PyObject *self, PyObject *a) {    /* (n, p, i, x, b, k, complex, upper, trans, unit) */
    S n, k; PyObject *p, *i, *x, *b; int cx, up, tr, un; Bufs B; if (!PyArg_ParseTuple(a, "nOOOOniiii", &n, &p, &i, &x, &b, &k, &cx, &up, &tr, &un) || take(&B, 4, p, i, x, b) < 0) return NULL;
    PyObject *o = PyBytes_FromStringAndSize((const char *)B.b[3].buf, n * k * (cx ? 16 : 8)); I r = 0; if (!o) { drop(&B); return NULL; }
    Py_BEGIN_ALLOW_THREADS
    r = cx ? tr_z(n, PI(0), PI(1), (const Z *)PD(2), (Z *)PyBytes_AS_STRING(o), k, up, tr, un) : tr_d(n, PI(0), PI(1), PD(2), (double *)PyBytes_AS_STRING(o), k, up, tr, un);
    Py_END_ALLOW_THREADS
    drop(&B); if (r) { Py_DECREF(o); return PyLong_FromLongLong(r - 1); } return o;
}

/* ---------------------------------------------------------------- small complex triangles (Schur forms) for the eigenvalue iterations */
static double rank_of(Z v, int by) { switch (by) { case 0: return -hypot(v.r, v.i); case 1: return hypot(v.r, v.i); case 2: return -v.r; case 3: return v.r; case 4: return -fabs(v.i); default: return fabs(v.i); } }
static PyObject *py_reorder(PyObject *self, PyObject *a) {    /* (m, R, Q, by): a Schur form with the wanted eigenvalues first (largest or smallest size, real or imaginary part), by swapping neighbours */
    S m; PyObject *r_, *q_; int by; Bufs B; if (!PyArg_ParseTuple(a, "nOOi", &m, &r_, &q_, &by) || take(&B, 2, r_, q_) < 0) return NULL;
    PyObject *o = PyBytes_FromStringAndSize((const char *)B.b[0].buf, m * m * 16), *w = PyBytes_FromStringAndSize((const char *)B.b[1].buf, m * m * 16); drop(&B); if (!o || !w) { Py_XDECREF(o); Py_XDECREF(w); return NULL; }
    Z *R = (Z *)PyBytes_AS_STRING(o), *Q = (Z *)PyBytes_AS_STRING(w); double *d = NEW(m); if (!d) { Py_DECREF(o); Py_DECREF(w); return PyErr_NoMemory(); }
    for (S i = 0; i < m; i++) d[i] = rank_of(R[i * m + i], by);
    for (S s = 0; s < m; s++) { S b = s; for (S i = s + 1; i < m; i++) if (d[i] < d[b]) b = i;
        for (S i = b - 1; i >= s; i--) { Z y = R[i * m + i], z = R[(i + 1) * m + i + 1], x = R[i * m + i + 1], q = zsub(z, y); double h = hypot(hypot(x.r, x.i), hypot(q.r, q.i));
            if (h > 0) { Z c = {x.r / h, x.i / h}, g = {q.r / h, q.i / h};                  /* columns times [[c, -conj g], [g, conj c]], rows times its conjugate transpose */
#define COLS(X, n) for (S e = 0; e < (n); e++) { Z f = X[e * m + i], k = X[e * m + i + 1], u = zmul(f, c), v = zmul(k, g), p = zmul(f, zconj(g)), t = zmul(k, zconj(c)); X[e * m + i].r = u.r + v.r; X[e * m + i].i = u.i + v.i; X[e * m + i + 1] = zsub(t, p); }
                COLS(R, i + 2) COLS(Q, m)
                for (S e = i; e < m; e++) { Z f = R[i * m + e], k = R[(i + 1) * m + e], u = zmul(zconj(c), f), v = zmul(zconj(g), k); R[i * m + e].r = u.r + v.r; R[i * m + e].i = u.i + v.i; R[(i + 1) * m + e] = zsub(zmul(c, k), zmul(g, f)); } }
            R[i * m + i] = z; R[(i + 1) * m + i + 1] = y; R[(i + 1) * m + i].r = R[(i + 1) * m + i].i = 0; double t = d[i]; d[i] = d[i + 1]; d[i + 1] = t; } }
    free(d); return Py_BuildValue("(NN)", o, w);
}
static PyObject *py_trivec(PyObject *self, PyObject *a) {     /* (m, R): eigenvectors of a complex upper triangle, as columns of length one */
    S m; PyObject *r_; Bufs B; if (!PyArg_ParseTuple(a, "nO", &m, &r_) || take(&B, 1, r_) < 0) return NULL;
    const Z *R = B.b[0].buf; PyObject *o = PyBytes_FromStringAndSize(NULL, m * m * 16); Z *x = malloc((size_t)(m + 1) * sizeof(Z)); if (!o || !x) { Py_XDECREF(o); free(x); drop(&B); return PyErr_NoMemory(); }
    Z *X = (Z *)PyBytes_AS_STRING(o); memset(X, 0, m * m * 16); double tiny = 1e-300; for (S e = 0; e < m * m; e++) { double v = hypot(R[e].r, R[e].i); if (v > tiny) tiny = v; } tiny *= DBL_EPSILON;
    for (S k = 0; k < m; k++) { double s = 0; for (S i = 0; i < k; i++) { x[i].r = -R[i * m + k].r; x[i].i = -R[i * m + k].i; } x[k].r = 1; x[k].i = 0;
        for (S i = k - 1; i >= 0; i--) { Z d = zsub(R[i * m + i], R[k * m + k]); if (!(hypot(d.r, d.i) > tiny)) { d.r = tiny; d.i = 0; } x[i] = zdiv(x[i], d); for (S e = 0; e < i; e++) x[e] = zsub(x[e], zmul(x[i], R[e * m + i])); }
        for (S i = 0; i <= k; i++) s = hypot(s, hypot(x[i].r, x[i].i)); for (S i = 0; i <= k; i++) { X[i * m + k].r = x[i].r / s; X[i * m + k].i = x[i].i / s; } }
    free(x); drop(&B); return o;
}

/* ---------------------------------------------------------------- shortest paths */
typedef struct { I *h, *at; double *d; I n; } Heap;
static void up(Heap *H, I c) { I v = H->h[c]; double d = H->d[v]; while (c) { I p = (c - 1) / 2; if (H->d[H->h[p]] <= d) break; H->h[c] = H->h[p]; H->at[H->h[c]] = c; c = p; } H->h[c] = v; H->at[v] = c; }
static I popmin(Heap *H) { I r = H->h[0], v = H->h[--H->n], c = 0; H->at[r] = -2; if (H->n) { double d = H->d[v]; for (;;) { I k = 2 * c + 1; if (k >= H->n) break; if (k + 1 < H->n && H->d[H->h[k + 1]] < H->d[H->h[k]]) k++; if (H->d[H->h[k]] >= d) break; H->h[c] = H->h[k]; H->at[H->h[c]] = c; c = k; } H->h[c] = v; H->at[v] = c; } return r; }
static void dijkstra(S n, const I *P, const I *J, const double *W, const I *src, S ns, double limit, double *d, I *pred, I *from, I *h, I *at) {
    Heap H = {h, at, d, 0}; for (S i = 0; i < n; i++) { d[i] = HUGE_VAL; at[i] = -1; pred[i] = -9999; if (from) from[i] = -9999; }
    for (S s = 0; s < ns; s++) if (at[src[s]] == -1) { I v = src[s]; d[v] = 0; if (from) from[v] = v; h[H.n] = v; at[v] = H.n; up(&H, H.n++); }
    while (H.n) { I v = popmin(&H); double dv = d[v];
        for (I e = P[v]; e < P[v + 1]; e++) { I u = J[e]; if (at[u] == -2) continue; double t = dv + W[e]; if (t > limit || !(t < d[u])) continue; d[u] = t; pred[u] = v; if (from) from[u] = from[v]; if (at[u] == -1) { h[H.n] = u; at[u] = H.n++; } up(&H, at[u]); } }
}
static PyObject *py_dijkstra(PyObject *self, PyObject *a) {   /* (n, p, j, w, sources, limit, nearest source only) */
    S n; PyObject *p, *j, *w, *s; double lim; int mo; Bufs B; if (!PyArg_ParseTuple(a, "nOOOOdi", &n, &p, &j, &w, &s, &lim, &mo) || take(&B, 4, p, j, w, s) < 0) return NULL;
    S ns = LEN(3), R = mo ? 1 : ns; int fail = 0; PyObject *od = PyBytes_FromStringAndSize(NULL, R * n * 8), *op = PyBytes_FromStringAndSize(NULL, R * n * 8), *of = PyBytes_FromStringAndSize(NULL, mo ? n * 8 : 0);
    if (!od || !op || !of) { Py_XDECREF(od); Py_XDECREF(op); Py_XDECREF(of); drop(&B); return NULL; }
    double *D = (double *)PyBytes_AS_STRING(od); I *Q = (I *)PyBytes_AS_STRING(op), *F = mo ? (I *)PyBytes_AS_STRING(of) : NULL; int nt = R > 1 ? threads(R * (PI(0)[n] + n)) : 1;
    Py_BEGIN_ALLOW_THREADS
#pragma omp parallel num_threads(nt) if (nt > 1)
    { I *h = NEW(n), *at = NEW(n); S r; if (!h || !at) fail = 1;
#pragma omp for schedule(dynamic, 1)
      for (r = 0; r < R; r++) if (h && at) dijkstra(n, PI(0), PI(1), PD(2), PI(3) + (mo ? 0 : r), mo ? ns : 1, lim, D + r * n, Q + r * n, F, h, at);
      free(h); free(at); }
    Py_END_ALLOW_THREADS
    drop(&B); if (fail) { Py_DECREF(od); Py_DECREF(op); Py_DECREF(of); return PyErr_NoMemory(); } return Py_BuildValue("(NNN)", od, op, of);
}
static PyObject *py_bellman(PyObject *self, PyObject *a) {    /* (n, p, j, w, sources): None for a negative cycle; a source of -1 stands for a vertex joined to all with weight 0 */
    S n; PyObject *p, *j, *w, *s; Bufs B; if (!PyArg_ParseTuple(a, "nOOOO", &n, &p, &j, &w, &s) || take(&B, 4, p, j, w, s) < 0) return NULL;
    S R = LEN(3); int neg = 0; const I *P = PI(0), *J = PI(1); const double *W = PD(2); PyObject *od = PyBytes_FromStringAndSize(NULL, R * n * 8), *op = PyBytes_FromStringAndSize(NULL, R * n * 8);
    if (!od || !op) { Py_XDECREF(od); Py_XDECREF(op); drop(&B); return NULL; } double *D = (double *)PyBytes_AS_STRING(od); I *Q = (I *)PyBytes_AS_STRING(op);
    Py_BEGIN_ALLOW_THREADS
    for (S r = 0; r < R && !neg; r++) { double *d = D + r * n; I *q = Q + r * n, src = PI(3)[r]; for (S i = 0; i < n; i++) { d[i] = src < 0 || i == src ? 0 : HUGE_VAL; q[i] = -9999; }
        for (S it = 0; it <= n; it++) { int ch = 0; for (S v = 0; v < n; v++) if (d[v] < HUGE_VAL) for (I e = P[v]; e < P[v + 1]; e++) { double t = d[v] + W[e]; if (t < d[J[e]] - (it == n ? 1e-12 * (1 + fabs(t)) : 0)) { d[J[e]] = t; q[J[e]] = v; ch = 1; } } if (!ch) break; if (it == n) neg = 1; } }
    Py_END_ALLOW_THREADS
    drop(&B); if (neg) { Py_DECREF(od); Py_DECREF(op); Py_RETURN_NONE; } return Py_BuildValue("(NN)", od, op);
}
static PyObject *py_floyd(PyObject *self, PyObject *a) {      /* (n, dense matrix with infinities): distances and predecessors, None for a negative cycle */
    S n; PyObject *x; Bufs B; if (!PyArg_ParseTuple(a, "nO", &n, &x) || take(&B, 1, x) < 0) return NULL;
    PyObject *od = bytes(B.b[0].buf, n * n), *op = PyBytes_FromStringAndSize(NULL, n * n * 8); drop(&B); if (!od || !op) { Py_XDECREF(od); Py_XDECREF(op); return NULL; }
    double *D = (double *)PyBytes_AS_STRING(od); I *Q = (I *)PyBytes_AS_STRING(op); int neg = 0;
    Py_BEGIN_ALLOW_THREADS
    for (S i = 0; i < n; i++) for (S j = 0; j < n; j++) { if (i == j && D[i * n + j] >= 0) D[i * n + j] = 0; Q[i * n + j] = i != j && D[i * n + j] < HUGE_VAL ? i : -9999; }
    for (S k = 0; k < n; k++) { const double *K = D + k * n; const I *M = Q + k * n; for (S i = 0; i < n; i++) { double v = D[i * n + k]; if (v == HUGE_VAL) continue; double *d = D + i * n; I *q = Q + i * n; for (S j = 0; j < n; j++) { double t = v + K[j]; if (t < d[j]) { d[j] = t; q[j] = M[j]; } } } }
    for (S i = 0; i < n; i++) if (D[i * n + i] < 0) neg = 1;
    Py_END_ALLOW_THREADS
    if (neg) { Py_DECREF(od); Py_DECREF(op); Py_RETURN_NONE; } return Py_BuildValue("(NN)", od, op);
}

/* ---------------------------------------------------------------- structure */
static I root(I *p, I v) { while (p[v] != v) { p[v] = p[p[v]]; v = p[v]; } return v; }
static PyObject *py_components(PyObject *self, PyObject *a) { /* (n, p, j, strong) */
    S n; PyObject *p, *j; int strong; Bufs B; if (!PyArg_ParseTuple(a, "nOOi", &n, &p, &j, &strong) || take(&B, 2, p, j) < 0) return NULL;
    const I *P = PI(0), *J = PI(1); PyObject *o = PyBytes_FromStringAndSize(NULL, n * 8); I *L = o ? (I *)PyBytes_AS_STRING(o) : NULL, *u = NEW(n), *low = NEW(n), *st = NEW(n), *cs = NEW(n), *at = NEW(n), nc = 0;
    if (!o || !u || !low || !st || !cs || !at) { Py_XDECREF(o); free(u); free(low); free(st); free(cs); free(at); drop(&B); return PyErr_NoMemory(); }
    Py_BEGIN_ALLOW_THREADS
    for (S i = 0; i < n; i++) { L[i] = -1; u[i] = strong ? -1 : i; }
    if (!strong) { for (S i = 0; i < n; i++) for (I e = P[i]; e < P[i + 1]; e++) { I x = root(u, i), y = root(u, J[e]); if (x < y) u[y] = x; else u[x] = y; } for (S i = 0; i < n; i++) { I r = root(u, i); if (L[r] < 0) L[r] = nc++; L[i] = L[r]; } }
    else { I t = 0, ns = 0; for (S s = 0; s < n; s++) if (u[s] < 0) { I h = 0; cs[0] = s; at[s] = P[s]; u[s] = low[s] = t++; st[ns++] = s;
        while (h >= 0) { I v = cs[h]; if (at[v] < P[v + 1]) { I w = J[at[v]++]; if (u[w] < 0) { u[w] = low[w] = t++; st[ns++] = w; at[w] = P[w]; cs[++h] = w; } else if (L[w] < 0 && u[w] < low[v]) low[v] = u[w]; }
            else { if (low[v] == u[v]) { I w; do { w = st[--ns]; L[w] = nc; } while (w != v); nc++; } h--; if (h >= 0 && low[v] < low[cs[h]]) low[cs[h]] = low[v]; } } } }
    Py_END_ALLOW_THREADS
    free(u); free(low); free(st); free(cs); free(at); drop(&B); return Py_BuildValue("(LN)", nc, o);
}
static PyObject *py_traverse(PyObject *self, PyObject *a) {   /* (n, p, j, start, depth first): order and predecessors */
    S n; PyObject *p, *j; I s; int dfs; Bufs B; if (!PyArg_ParseTuple(a, "nOOLi", &n, &p, &j, &s, &dfs) || take(&B, 2, p, j) < 0) return NULL;
    const I *P = PI(0), *J = PI(1); I *o = NEW(n), *q = NEW(n), *st = NEW(n), *at = NEW(n), k = 0; char *seen = calloc((size_t)n + 1, 1); PyObject *r = NULL;
    if (o && q && st && at && seen) {
        for (S i = 0; i < n; i++) q[i] = -9999; seen[s] = 1; o[k++] = s;
        if (dfs) { I h = 0; st[0] = s; at[s] = P[s]; while (h >= 0) { I v = st[h]; if (at[v] == P[v + 1]) { h--; continue; } I w = J[at[v]++]; if (!seen[w]) { seen[w] = 1; q[w] = v; o[k++] = w; at[w] = P[w]; st[++h] = w; } } }
        else for (I h = 0; h < k; h++) { I v = o[h]; for (I e = P[v]; e < P[v + 1]; e++) { I w = J[e]; if (!seen[w]) { seen[w] = 1; q[w] = v; o[k++] = w; } } }
        r = Py_BuildValue("(NN)", bytes(o, k), bytes(q, n)); }
    else PyErr_NoMemory();
    free(o); free(q); free(st); free(at); free(seen); drop(&B); return r;
}
static PyObject *py_kruskal(PyObject *self, PyObject *a) {    /* (n, i, j, order): the edges kept, one byte each */
    S n; PyObject *i, *j, *q; Bufs B; if (!PyArg_ParseTuple(a, "nOOO", &n, &i, &j, &q) || take(&B, 3, i, j, q) < 0) return NULL;
    S z = LEN(0); I *u = NEW(n); PyObject *o = PyBytes_FromStringAndSize(NULL, z); if (!o || !u) { Py_XDECREF(o); free(u); drop(&B); return PyErr_NoMemory(); }
    char *k = PyBytes_AS_STRING(o); for (S v = 0; v < n; v++) u[v] = v; memset(k, 0, z);
    for (S e = 0; e < z; e++) { I t = PI(2)[e], x = root(u, PI(0)[t]), y = root(u, PI(1)[t]); if (x != y) { u[x < y ? y : x] = x < y ? x : y; k[t] = 1; } }
    free(u); drop(&B); return o;
}
static PyObject *py_rcm(PyObject *self, PyObject *a) {        /* (n, p, j, degree, vertices by degree): the Cuthill-McKee order, not yet reversed */
    S n; PyObject *p, *j, *d, *s; Bufs B; if (!PyArg_ParseTuple(a, "nOOOO", &n, &p, &j, &d, &s) || take(&B, 4, p, j, d, s) < 0) return NULL;
    PyObject *r = PyBytes_FromStringAndSize(NULL, n * 8); char *seen = calloc((size_t)n + 1, 1); if (!r || !seen) { Py_XDECREF(r); free(seen); drop(&B); return PyErr_NoMemory(); }
    I *o = (I *)PyBytes_AS_STRING(r), N = 0; const I *P = PI(0), *J = PI(1), *D = PI(2);
    for (S z = 0; z < n; z++) { I v = PI(3)[z]; if (seen[v]) continue; I h = N; o[N++] = v; seen[v] = 1;
        for (; h < N; h++) { I b = N; v = o[h]; for (I e = P[v]; e < P[v + 1]; e++) if (!seen[J[e]]) { seen[J[e]] = 1; o[N++] = J[e]; } for (I x = b + 1; x < N; x++) { I t = o[x], y = x; while (y > b && D[o[y - 1]] > D[t]) { o[y] = o[y - 1]; y--; } o[y] = t; } } }
    free(seen); drop(&B); return r;
}

/* ---------------------------------------------------------------- flows and matchings */
static PyObject *py_maxflow(PyObject *self, PyObject *a) {    /* (n, p, j, capacity, position of the opposite edge, s, t): value and flow of every edge (Dinic) */
    S n; PyObject *p, *j, *c, *v; I s, t; Bufs B; if (!PyArg_ParseTuple(a, "nOOOOLL", &n, &p, &j, &c, &v, &s, &t) || take(&B, 4, p, j, c, v) < 0) return NULL;
    const I *P = PI(0), *J = PI(1), *C = PI(2), *V = PI(3); S z = LEN(1); I *f = calloc((size_t)z + 1, 8), *lv = NEW(n), *at = NEW(n), *q = NEW(n + 1), *path = NEW(n + 1), total = 0; PyObject *r = NULL;
    if (f && lv && at && q && path) {
        Py_BEGIN_ALLOW_THREADS
        for (;;) { for (S i = 0; i < n; i++) { lv[i] = -1; at[i] = P[i]; } I h = 0, k = 0; q[k++] = s; lv[s] = 0; while (h < k && lv[t] < 0) { I x = q[h++]; for (I e = P[x]; e < P[x + 1]; e++) if (lv[J[e]] < 0 && C[e] > f[e]) { lv[J[e]] = lv[x] + 1; q[k++] = J[e]; } }
            if (lv[t] < 0) break;
            I d = 0, x = s; for (;;) {
                if (x == t) { I m = C[path[0]] - f[path[0]]; for (I y = 1; y < d; y++) { I g = C[path[y]] - f[path[y]]; if (g < m) m = g; } I cut = d; for (I y = d - 1; y >= 0; y--) { f[path[y]] += m; f[V[path[y]]] -= m; if (f[path[y]] == C[path[y]]) cut = y; } total += m; d = cut; x = J[V[path[d]]]; continue; }
                I go = -1; for (; at[x] < P[x + 1]; at[x]++) { I e = at[x]; if (lv[J[e]] == lv[x] + 1 && C[e] > f[e]) { go = e; break; } }
                if (go >= 0) { path[d++] = go; x = J[go]; } else { if (!d) break; lv[x] = -1; d--; x = J[V[path[d]]]; at[x]++; } } }
        Py_END_ALLOW_THREADS
        r = Py_BuildValue("(LN)", total, bytes(f, z)); }
    else PyErr_NoMemory();
    free(f); free(lv); free(at); free(q); free(path); drop(&B); return r;
}
static PyObject *py_matching(PyObject *self, PyObject *a) {   /* (m, n, p, j): the column of every row or -1 (Hopcroft and Karp) */
    S m, n; PyObject *p, *j; Bufs B; if (!PyArg_ParseTuple(a, "nnOO", &m, &n, &p, &j) || take(&B, 2, p, j) < 0) return NULL;
    const I *P = PI(0), *J = PI(1); I *r = NEW(m), *c = NEW(n), *lv = NEW(m), *at = NEW(m), *q = NEW(m), *st = NEW(m + 1); PyObject *o = NULL;
    if (r && c && lv && at && q && st) {
        for (S i = 0; i < m; i++) r[i] = -1; for (S i = 0; i < n; i++) c[i] = -1;
        for (S i = 0; i < m; i++) for (I e = P[i]; e < P[i + 1]; e++) if (c[J[e]] < 0) { c[J[e]] = i; r[i] = J[e]; break; }
        for (;;) { I k = 0, found = 0; for (S i = 0; i < m; i++) { at[i] = P[i]; if (r[i] < 0) { lv[i] = 0; q[k++] = i; } else lv[i] = -1; }
            for (I h = 0; h < k; h++) { I x = q[h]; for (I e = P[x]; e < P[x + 1]; e++) { I y = c[J[e]]; if (y < 0) found = 1; else if (lv[y] < 0) { lv[y] = lv[x] + 1; q[k++] = y; } } }
            if (!found) break;
            for (S s = 0; s < m; s++) if (r[s] < 0) { I h = 0; st[0] = s; while (h >= 0) { I x = st[h]; if (at[x] == P[x + 1]) { lv[x] = -1; h--; continue; } I y = J[at[x]++], w = c[y];
                if (w < 0) { for (; h >= 0; h--) { x = st[h]; I old = r[x]; r[x] = y; c[y] = x; y = old; } break; } if (lv[w] == lv[x] + 1) st[++h] = w; } } }
        o = bytes(r, m); }
    else PyErr_NoMemory();
    free(r); free(c); free(lv); free(at); free(q); free(st); drop(&B); return o;
}
static PyObject *py_assign(PyObject *self, PyObject *a) {     /* (m <= n, p, j, cost): the cheapest full matching, None if there is none (shortest augmenting paths) */
    S m, n; PyObject *p, *j, *w; Bufs B; if (!PyArg_ParseTuple(a, "nnOOO", &m, &n, &p, &j, &w) || take(&B, 3, p, j, w) < 0) return NULL;
    const I *P = PI(0), *J = PI(1); const double *W = PD(2); I *r = NEW(m), *c = NEW(n), *h = NEW(n), *at = NEW(n), *from = NEW(n), *seen = NEW(n); double *u = NEW(m), *v = NEW(n), *d = NEW(n); PyObject *o = NULL; int ok = 1;
    if (r && c && h && at && from && seen && u && v && d) {
        Py_BEGIN_ALLOW_THREADS
        for (S i = 0; i < n; i++) { c[i] = -1; v[i] = 0; }
        for (S i = 0; i < m; i++) { r[i] = -1; double b = HUGE_VAL; for (I e = P[i]; e < P[i + 1]; e++) if (W[e] < b) b = W[e]; u[i] = b; }
        for (S s = 0; s < m && ok; s++) { Heap H = {h, at, d, 0}; for (S i = 0; i < n; i++) { d[i] = HUGE_VAL; at[i] = -1; } I x = s, end = -1, ns = 0; double dx = 0;
            for (;;) { for (I e = P[x]; e < P[x + 1]; e++) { I y = J[e]; if (at[y] == -2) continue; double t = dx + (W[e] - u[x] - v[y]); if (t < d[y]) { d[y] = t; from[y] = x; if (at[y] == -1) { h[H.n] = y; at[y] = H.n++; } up(&H, at[y]); } }
                if (!H.n) break; I y = popmin(&H); dx = d[y]; if (c[y] < 0) { end = y; break; } seen[ns++] = y; x = c[y]; }
            if (end < 0) { ok = 0; break; }
            u[s] += dx; for (I k = 0; k < ns; k++) { I y = seen[k]; double g = dx - d[y]; v[y] -= g; u[c[y]] += g; }
            for (I y = end;;) { I i = from[y], old = r[i]; c[y] = i; r[i] = y; if (i == s) break; y = old; } }
        Py_END_ALLOW_THREADS
        if (ok) o = bytes(r, m); else { o = Py_None; Py_INCREF(o); } }
    else PyErr_NoMemory();
    free(r); free(c); free(h); free(at); free(from); free(seen); free(u); free(v); free(d); drop(&B); return o;
}

/* ---------------------------------------------------------------- counts and runs (numpy.repeat, ufunc.reduceat) */
static PyObject *py_spread(PyObject *self, PyObject *a) {     /* (counts): 0 counts[0] times, 1 counts[1] times, ... */
    PyObject *c; Bufs B; if (!PyArg_ParseTuple(a, "O", &c) || take(&B, 1, c) < 0) return NULL;
    S n = LEN(0); const I *K = PI(0); I t = 0; for (S i = 0; i < n; i++) { if (K[i] < 0) { drop(&B); PyErr_SetString(PyExc_ValueError, "repeats may not contain negative values."); return NULL; } t += K[i]; }
    PyObject *o = PyBytes_FromStringAndSize(NULL, t * 8); if (!o) { drop(&B); return NULL; }
    I *q = (I *)PyBytes_AS_STRING(o); for (S i = 0; i < n; i++) for (I k = K[i]; k > 0; k--) *q++ = i;
    drop(&B); return o;
}
static double psum(const double *v, S n, S k) {               /* in halves, so that rounding does not grow with the length */
    if (n <= 128) { double s = 0; for (S i = 0; i < n; i++) s += v[i * k]; return s; }
    S h = n / 2; return psum(v, h, k) + psum(v + h * k, n - h, k);
}
#define RUN(T, EXPR) for (S c = 0; c < k; c++) { T s = v[l * k + c]; for (S i = l + 1; i < h; i++) { T x = v[i * k + c]; s = EXPR; } o[r * k + c] = s; }
static PyObject *py_reduceat(PyObject *self, PyObject *a) {   /* (values, first, k, op, real): rows of k values; op 0 add, 1 multiply, 2 maximum, 3 minimum */
    PyObject *x, *f; S k; int op, real; Bufs B; if (!PyArg_ParseTuple(a, "OOnii", &x, &f, &k, &op, &real) || take(&B, 2, x, f) < 0) return NULL;
    S n = k ? LEN(0) / k : 0, m = LEN(1); const I *F = PI(1);
    for (S r = 0; r < m; r++) if (F[r] < 0 || F[r] >= n) { PyErr_Format(PyExc_IndexError, "index %lld out-of-bounds in reduceat [0, %zd)", F[r], n); drop(&B); return NULL; }
    PyObject *O = PyBytes_FromStringAndSize(NULL, m * k * 8); if (!O) { drop(&B); return NULL; }
    Py_BEGIN_ALLOW_THREADS
    int nt = threads((I)n * k); S r;
#pragma omp parallel for schedule(static) num_threads(nt) if (nt > 1)
    for (r = 0; r < m; r++) {
        S l = F[r], h = r + 1 < m ? F[r + 1] : n; if (h <= l) h = l + 1;
        if (real) { const double *v = PD(0); double *o = (double *)PyBytes_AS_STRING(O);
            if (op == 0) for (S c = 0; c < k; c++) o[r * k + c] = psum(v + l * k + c, h - l, k);
            else if (op == 1) RUN(double, s * x) else if (op == 2) RUN(double, (s >= x || s != s) ? s : x) else RUN(double, (s <= x || s != s) ? s : x) }
        else { const I *v = PI(0); I *o = (I *)PyBytes_AS_STRING(O);
            if (op == 0) RUN(I, (I)((unsigned long long)s + (unsigned long long)x)) else if (op == 1) RUN(I, (I)((unsigned long long)s * (unsigned long long)x)) else if (op == 2) RUN(I, s >= x ? s : x) else RUN(I, s <= x ? s : x) }
    }
    Py_END_ALLOW_THREADS
    drop(&B); return O;
}

/* ---------------------------------------------------------------- sorting values (numpy.sort)
 * Every type becomes an unsigned key in the same order, NaN last. Short rows: insertion; others: an 11-bit radix sort that leaves out digits in which all
 * keys agree. A long row is first dealt into 256 ranges between sampled values, by several threads, and the ranges are sorted on their own. */
typedef unsigned long long K;
static void radix(K *k, K *t, S n) {                          /* sorts k, t is room for n more */
    if (n <= 48) { for (S i = 1; i < n; i++) { K v = k[i]; S j = i; while (j && k[j - 1] > v) { k[j] = k[j - 1]; j--; } k[j] = v; } return; }
    K all = k[0], any = k[0]; for (S i = 1; i < n; i++) { all &= k[i]; any |= k[i]; }
    K diff = all ^ any; if (!diff) return;
    int bits = n < 4096 ? 8 : 11, size = 1 << bits; K *a = k, *b = t; unsigned c[2048];
    for (int s = 0; s < 64; s += bits) {
        if (!((diff >> s) & (size - 1))) continue;
        memset(c, 0, size * sizeof *c); for (S i = 0; i < n; i++) c[(a[i] >> s) & (size - 1)]++;
        unsigned r = 0; for (int i = 0; i < size; i++) { unsigned x = c[i]; c[i] = r; r += x; }
        for (S i = 0; i < n; i++) b[c[(a[i] >> s) & (size - 1)]++] = a[i];
        K *x = a; a = b; b = x;
    }
    if (a != k) memcpy(k, a, n * sizeof *k);
}
static int up_k(const void *a, const void *b) { K x = *(const K *)a, y = *(const K *)b; return (x > y) - (x < y); }
#define WAYS 256
static int deal(K *k, K *t, S n, int nt) {                    /* one long row; 0 without memory */
    K pick[WAYS * 16], cut[WAYS]; S (*c)[WAYS] = calloc(nt, sizeof *c); unsigned char *w = malloc(n); if (!c || !w) { free(c); free(w); return 0; }
    K r = 88172645463325252ULL; for (int i = 0; i < WAYS * 16; i++) { r ^= r << 13; r ^= r >> 7; r ^= r << 17; pick[i] = k[r % (K)n]; }
    qsort(pick, WAYS * 16, sizeof *pick, up_k); cut[0] = 0; for (int i = 1; i < WAYS; i++) cut[i] = pick[i * 16];
    S at[WAYS + 1]; int q;
#pragma omp parallel for schedule(static, 1) num_threads(nt)
    for (q = 0; q < nt; q++) { S l = n * q / nt, h = n * (q + 1) / nt;
        for (S i = l; i < h; i++) { K v = k[i]; int p = 0; for (int s = WAYS / 2; s; s >>= 1) p += v >= cut[p + s] ? s : 0; w[i] = (unsigned char)p; c[q][p]++; } }
    S sum = 0; for (int p = 0; p < WAYS; p++) { at[p] = sum; for (q = 0; q < nt; q++) { S x = c[q][p]; c[q][p] = sum; sum += x; } } at[WAYS] = n;
#pragma omp parallel for schedule(static, 1) num_threads(nt)
    for (q = 0; q < nt; q++) { S l = n * q / nt, h = n * (q + 1) / nt; for (S i = l; i < h; i++) t[c[q][w[i]]++] = k[i]; }
#pragma omp parallel for schedule(dynamic, 1) num_threads(nt)
    for (q = 0; q < WAYS; q++) { S m = at[q + 1] - at[q]; radix(t + at[q], k + at[q], m); memcpy(k + at[q], t + at[q], m * sizeof *k); }
    free(c); free(w); return 1;
}
#define TOP 0x8000000000000000ULL
static K key_d(double x) { K u; if (x != x) return ~0ULL; memcpy(&u, &x, 8); return u & TOP ? ~u : u | TOP; }
static double val_d(K u) { double x; if (u == ~0ULL) return Py_NAN; u = u & TOP ? u & ~TOP : ~u; memcpy(&x, &u, 8); return x; }
static void sort_row(const void *src, void *dst, char type, S n, K *k, int nt) {
#define IN(T, E) { const T *v = src; for (S i = 0; i < n; i++) { T x = v[i]; k[i] = E; } }
#define OUT(T, E) { T *v = dst; for (S i = 0; i < n; i++) { K u = k[i]; v[i] = (T)(E); } }
    if (type == 'd') IN(double, key_d(x)) else if (type == 'f') IN(float, key_d(x)) else if (type == 'q') IN(I, (K)x ^ TOP) else if (type == 'i') IN(int, (K)(I)x ^ TOP) else IN(K, x)
    if (nt < 2 || !deal(k, k + n, n, nt)) radix(k, k + n, n);
    if (type == 'd') OUT(double, val_d(u)) else if (type == 'f') OUT(float, val_d(u)) else if (type == 'q') OUT(I, (I)(u ^ TOP)) else if (type == 'i') OUT(int, (I)(u ^ TOP)) else OUT(K, u)
}
static PyObject *py_sortrows(PyObject *self, PyObject *a) {   /* (type, values, out, n): every row of n values in rising order; type d f q i Q */
    PyObject *o; const char *type; S n; Py_buffer x, y; if (!PyArg_ParseTuple(a, "sOOn", &type, &x.obj, &o, &n)) return NULL;
    PyObject *src = x.obj; if (PyObject_GetBuffer(src, &x, PyBUF_C_CONTIGUOUS) < 0) return NULL;
    if (PyObject_GetBuffer(o, &y, PyBUF_C_CONTIGUOUS | PyBUF_WRITABLE) < 0) { PyBuffer_Release(&x); return NULL; }
    S size = *type == 'f' || *type == 'i' ? 4 : 8, rows = n > 0 ? x.len / size / n : 0; int bad = 0;
    if (!strchr("dfqiQ", *type) || x.len != y.len || n < 1 || x.len != rows * n * size) { PyBuffer_Release(&x); PyBuffer_Release(&y); PyErr_SetString(PyExc_ValueError, "sortrows: wrong type or size"); return NULL; }
    Py_BEGIN_ALLOW_THREADS
    int nt = rows * n < 20000 ? 1 : threads((I)rows * n * 16), most = rows > 1 ? nt : 1, one = n >= 100000 && rows < nt ? nt : 1; if (one > 1) most = 1; if (nt > 64) one = one > 64 ? 64 : one;
#pragma omp parallel num_threads(most) if (most > 1)
    { K *k = malloc((size_t)n * 2 * sizeof *k); S r;
#pragma omp for schedule(static)
      for (r = 0; r < rows; r++) if (k) sort_row((const char *)x.buf + r * n * size, (char *)y.buf + r * n * size, *type, n, k, one); else bad = 1;
      free(k); }
    Py_END_ALLOW_THREADS
    PyBuffer_Release(&x); PyBuffer_Release(&y); if (bad) return PyErr_NoMemory(); Py_RETURN_NONE;
}

#define M(n) {#n, py_##n, METH_VARARGS, NULL}
static PyMethodDef methods[] = {M(sortrows), M(spread), M(reduceat), M(order), M(compress), M(flip), M(state), M(merge), M(pick), M(pickcols), M(matvect), M(orth), M(orthz), M(reorder), M(trivec), M(colpost), M(matvec), M(matmat), M(mindeg), M(lu), M(trsolve), M(dijkstra), M(bellman), M(floyd), M(components), M(traverse), M(kruskal), M(rcm), M(maxflow), M(matching), M(assign), {NULL, NULL, 0, NULL}};
static struct PyModuleDef mod = {PyModuleDef_HEAD_INIT, "_vp_spm", "Sparse matrices and graphs for vectorphile.", -1, methods};
PyMODINIT_FUNC PyInit__vp_spm(void) { return PyModule_Create(&mod); }
