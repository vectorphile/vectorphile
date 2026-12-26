/* vp_clu: native clustering kernels for vectorphile.
 *
 * kmeanspp(X, n, p, k, w|None, seed, n_local_trials) -> centers f64[k*p]            greedy k-means++ (Arthur & Vassilvitskii)
 * lloyd(X, n, p, C0, k, w|None, max_iter, tol) -> (centers, labels i32, inertia, n_iter) scikit-learn's Lloyd loop: stops on
 *     unchanged labels or squared centre shift <= tol; empty clusters move to the points farthest from their centres.
 * minibatch(X, n, p, C0, k, w|None, batch, max_steps, seed, reassign_ratio, max_no_improvement, tol)
 *     -> (centers, n_steps)   Sculley's mini-batch k-means with scikit-learn's EWA-inertia early stopping and
 *     random reassignment of tiny centres.
 * mst(X, n, p, core|None, alpha) -> (a i32, b i32, w f64) n-1 edges of the minimum spanning tree under the mutual reachability
 *     distance max(core_a, core_b, |a-b| / alpha) (Prim, O(n^2) time, O(n) memory); core None gives single linkage.
 * ward(X, n, p) -> (a, b, h, size) n-1 merges in scipy linkage order (NN-chain on centroids, O(n) memory).
 * linkage(X, n, p, method 0 complete 1 average 2 single) -> (a, b, h, size)   NN-chain on a condensed distance matrix.
 * optics(X, n, p, core, max_eps) -> (ordering i32, reachability f64, predecessor i32)   scikit-learn's _compute_optics_graph.
 * affprop(S, n, damping, max_iter, convergence_iter) -> (labels i32 | None, centres i32, n_iter, converged)
 * meanshift(X, n, p, seeds, ns, bandwidth, max_iter) -> (means f64[ns*p], counts i32[ns], iters i32[ns])
 */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <float.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static int getbuf(PyObject *o, Py_buffer *b, Py_ssize_t need, const char *what) {
    if (PyObject_GetBuffer(o, b, PyBUF_C_CONTIGUOUS) < 0) return -1;
    if (b->len < need) { PyBuffer_Release(b); PyErr_Format(PyExc_ValueError, "%s buffer too small", what); return -1; }
    return 0;
}
static inline uint64_t rng_next(uint64_t *s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL; z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL; return z ^ (z >> 31);
}
static inline double rng_unif(uint64_t *s) { return (rng_next(s) >> 11) * (1.0 / 9007199254740992.0); }
static inline double sqd(const double *a, const double *b, Py_ssize_t p) { double s = 0; for (Py_ssize_t j = 0; j < p; j++) { double d = a[j] - b[j]; s += d * d; } return s; }

/* ------------------------------------------------------------------ k-means++ */
static PyObject *py_kmeanspp(PyObject *self, PyObject *args) {
    PyObject *xo, *wo; Py_ssize_t n, p, k; unsigned long long seed; int trials;
    if (!PyArg_ParseTuple(args, "OnnnOKi", &xo, &n, &p, &k, &wo, &seed, &trials)) return NULL;
    Py_buffer bx, bw; bw.obj = NULL;
    if (getbuf(xo, &bx, n * p * (Py_ssize_t)sizeof(double), "X") < 0) return NULL;
    if (wo != Py_None && getbuf(wo, &bw, n * (Py_ssize_t)sizeof(double), "w") < 0) { PyBuffer_Release(&bx); return NULL; }
    if (k < 1 || k > n) { PyBuffer_Release(&bx); if (bw.obj) PyBuffer_Release(&bw); PyErr_SetString(PyExc_ValueError, "n_clusters must be in [1, n_samples]"); return NULL; }
    PyObject *out = PyBytes_FromStringAndSize(NULL, k * p * (Py_ssize_t)sizeof(double));
    double *closest = malloc((size_t)n * sizeof(double)), *cand = malloc((size_t)n * trials * sizeof(double)), *cum = malloc((size_t)n * sizeof(double));
    Py_ssize_t *cid = malloc((size_t)trials * sizeof(Py_ssize_t));
    if (!out || !closest || !cand || !cum || !cid) { Py_XDECREF(out); free(closest); free(cand); free(cum); free(cid); PyBuffer_Release(&bx); if (bw.obj) PyBuffer_Release(&bw); return PyErr_NoMemory(); }
    double *C = (double *)PyBytes_AS_STRING(out); const double *X = bx.buf, *W = bw.obj ? bw.buf : NULL;
    Py_BEGIN_ALLOW_THREADS
    uint64_t rs = seed;
    double tw = 0; for (Py_ssize_t i = 0; i < n; i++) tw += W ? W[i] : 1.0;
    double r = rng_unif(&rs) * tw, acc = 0; Py_ssize_t first = n - 1;
    for (Py_ssize_t i = 0; i < n; i++) { acc += W ? W[i] : 1.0; if (acc > r) { first = i; break; } }
    memcpy(C, X + first * p, (size_t)p * sizeof(double));
    double pot = 0;
    Py_ssize_t i;
    #pragma omp parallel for reduction(+:pot) schedule(static) if (n * p > 100000)
    for (i = 0; i < n; i++) { closest[i] = sqd(X + i * p, C, p); pot += (W ? W[i] : 1.0) * closest[i]; }
    for (Py_ssize_t c = 1; c < k; c++) {
        double s = 0; for (Py_ssize_t t = 0; t < n; t++) { s += (W ? W[t] : 1.0) * closest[t]; cum[t] = s; }
        for (int t = 0; t < trials; t++) {
            double rv = rng_unif(&rs) * s; Py_ssize_t lo = 0, hi = n - 1;
            while (lo < hi) { Py_ssize_t mid = (lo + hi) / 2; if (cum[mid] < rv) lo = mid + 1; else hi = mid; }
            cid[t] = lo;
        }
        double best = INFINITY; int bt = 0;
        for (int t = 0; t < trials; t++) {
            const double *xc = X + cid[t] * p; double *dc = cand + (size_t)t * n; double pt = 0;
            #pragma omp parallel for reduction(+:pt) schedule(static) if (n * p > 100000)
            for (i = 0; i < n; i++) { double d = sqd(X + i * p, xc, p); if (d > closest[i]) d = closest[i]; dc[i] = d; pt += (W ? W[i] : 1.0) * d; }
            if (pt < best) { best = pt; bt = t; }
        }
        memcpy(closest, cand + (size_t)bt * n, (size_t)n * sizeof(double));
        memcpy(C + c * p, X + cid[bt] * p, (size_t)p * sizeof(double));
    }
    Py_END_ALLOW_THREADS
    free(closest); free(cand); free(cum); free(cid); PyBuffer_Release(&bx); if (bw.obj) PyBuffer_Release(&bw);
    return out;
}

/* ------------------------------------------------------------------ Lloyd */
/* assign every row to its nearest centre; d2 gets the squared distance */
static void assign_rows(const double *X, Py_ssize_t n, Py_ssize_t p, const double *C, Py_ssize_t k, int *L, double *d2) {
    Py_ssize_t i;
    #pragma omp parallel for schedule(static) if (n * k * p > 200000)
    for (i = 0; i < n; i++) { const double *x = X + i * p; double best = INFINITY; int bi = 0;
        for (Py_ssize_t c = 0; c < k; c++) { const double *cc = C + c * p; double s = 0;
            for (Py_ssize_t t = 0; t < p; t++) { double d = x[t] - cc[t]; s += d * d; }
            if (s < best) { best = s; bi = (int)c; } }
        L[i] = bi; d2[i] = best; }
}
/* new centres from labels (weighted means); empty clusters take the farthest points. Returns 0 on OOM. */
static int update_centers(const double *X, Py_ssize_t n, Py_ssize_t p, const double *W, const int *L, const double *d2,
                          Py_ssize_t k, double *Cn, double *wsum) {
    memset(Cn, 0, (size_t)(k * p) * sizeof(double)); memset(wsum, 0, (size_t)k * sizeof(double));
    for (Py_ssize_t i = 0; i < n; i++) { double w = W ? W[i] : 1.0; double *c = Cn + (Py_ssize_t)L[i] * p; const double *x = X + i * p;
        for (Py_ssize_t t = 0; t < p; t++) c[t] += w * x[t]; wsum[L[i]] += w; }
    Py_ssize_t nempty = 0; for (Py_ssize_t c = 0; c < k; c++) if (wsum[c] == 0) nempty++;
    if (nempty) {
        Py_ssize_t *far = malloc((size_t)nempty * sizeof(Py_ssize_t)); if (!far) return 0;
        /* the nempty points with the largest distance, largest first */
        for (Py_ssize_t e = 0; e < nempty; e++) far[e] = -1;
        for (Py_ssize_t i = 0; i < n; i++) {
            Py_ssize_t pos = nempty;
            while (pos > 0 && (far[pos - 1] < 0 || d2[i] > d2[far[pos - 1]])) pos--;
            if (pos < nempty) { memmove(far + pos + 1, far + pos, (size_t)(nempty - pos - 1) * sizeof(Py_ssize_t)); far[pos] = i; }
        }
        Py_ssize_t e = 0;
        for (Py_ssize_t c = 0; c < k && e < nempty; c++) if (wsum[c] == 0) {
            Py_ssize_t i = far[e++]; if (i < 0) break; double w = W ? W[i] : 1.0; int old = L[i]; const double *x = X + i * p;
            for (Py_ssize_t t = 0; t < p; t++) { Cn[old * p + t] -= w * x[t]; Cn[c * p + t] = w * x[t]; }
            wsum[old] -= w; wsum[c] = w;
        }
        free(far);
    }
    for (Py_ssize_t c = 0; c < k; c++) if (wsum[c] > 0) { double iv = 1.0 / wsum[c]; for (Py_ssize_t t = 0; t < p; t++) Cn[c * p + t] *= iv; }
    return 1;
}
static PyObject *py_lloyd(PyObject *self, PyObject *args) {
    PyObject *xo, *co, *wo; Py_ssize_t n, p, k; int max_iter; double tol;
    if (!PyArg_ParseTuple(args, "OnnOnOid", &xo, &n, &p, &co, &k, &wo, &max_iter, &tol)) return NULL;
    Py_buffer bx, bc, bw; bw.obj = NULL;
    if (getbuf(xo, &bx, n * p * (Py_ssize_t)sizeof(double), "X") < 0) return NULL;
    if (getbuf(co, &bc, k * p * (Py_ssize_t)sizeof(double), "C0") < 0) { PyBuffer_Release(&bx); return NULL; }
    if (wo != Py_None && getbuf(wo, &bw, n * (Py_ssize_t)sizeof(double), "w") < 0) { PyBuffer_Release(&bx); PyBuffer_Release(&bc); return NULL; }
    PyObject *co_out = PyBytes_FromStringAndSize(bc.buf, k * p * (Py_ssize_t)sizeof(double));
    PyObject *lo_out = PyBytes_FromStringAndSize(NULL, n * (Py_ssize_t)sizeof(int));
    double *Cn = malloc((size_t)(k * p + 1) * sizeof(double)), *ws = malloc((size_t)(k + 1) * sizeof(double)), *d2 = malloc((size_t)(n + 1) * sizeof(double));
    int *Lold = malloc((size_t)(n + 1) * sizeof(int)); int it = 0, oom = 0; double inertia = 0;
    if (!co_out || !lo_out || !Cn || !ws || !d2 || !Lold) { oom = 1; goto done; }
    {
    double *C = (double *)PyBytes_AS_STRING(co_out); int *L = (int *)PyBytes_AS_STRING(lo_out); const double *X = bx.buf, *W = bw.obj ? bw.buf : NULL;
    Py_BEGIN_ALLOW_THREADS
    int strict = 0;
    for (Py_ssize_t i = 0; i < n; i++) Lold[i] = -1;
    for (it = 0; it < max_iter; it++) {
        assign_rows(X, n, p, C, k, L, d2);
        if (!update_centers(X, n, p, W, L, d2, k, Cn, ws)) { oom = 1; break; }
        double shift = 0; for (Py_ssize_t t = 0; t < k * p; t++) { double d = Cn[t] - C[t]; shift += d * d; }
        memcpy(C, Cn, (size_t)(k * p) * sizeof(double));
        int same = 1; for (Py_ssize_t i = 0; i < n; i++) if (L[i] != Lold[i]) { same = 0; break; }
        if (same) { strict = 1; it++; break; }
        if (shift <= tol) { it++; break; }
        memcpy(Lold, L, (size_t)n * sizeof(int));
    }
    if (it > max_iter) it = max_iter;
    if (!oom && !strict) assign_rows(X, n, p, C, k, L, d2);
    for (Py_ssize_t i = 0; i < n; i++) inertia += (W ? W[i] : 1.0) * d2[i];
    Py_END_ALLOW_THREADS
    }
done:
    free(Cn); free(ws); free(d2); free(Lold);
    PyBuffer_Release(&bx); PyBuffer_Release(&bc); if (bw.obj) PyBuffer_Release(&bw);
    if (oom) { Py_XDECREF(co_out); Py_XDECREF(lo_out); return PyErr_NoMemory(); }
    return Py_BuildValue("(NNdi)", co_out, lo_out, inertia, it);
}

/* ------------------------------------------------------------------ mini-batch k-means */
static PyObject *py_minibatch(PyObject *self, PyObject *args) {
    PyObject *xo, *co, *wo; Py_ssize_t n, p, k, batch; long long max_steps; unsigned long long seed; double rr, tol; int mni;
    if (!PyArg_ParseTuple(args, "OnnOnOnLKdid", &xo, &n, &p, &co, &k, &wo, &batch, &max_steps, &seed, &rr, &mni, &tol)) return NULL;
    Py_buffer bx, bc, bw; bw.obj = NULL;
    if (getbuf(xo, &bx, n * p * (Py_ssize_t)sizeof(double), "X") < 0) return NULL;
    if (getbuf(co, &bc, k * p * (Py_ssize_t)sizeof(double), "C0") < 0) { PyBuffer_Release(&bx); return NULL; }
    if (wo != Py_None && getbuf(wo, &bw, n * (Py_ssize_t)sizeof(double), "w") < 0) { PyBuffer_Release(&bx); PyBuffer_Release(&bc); return NULL; }
    PyObject *out = PyBytes_FromStringAndSize(bc.buf, k * p * (Py_ssize_t)sizeof(double));
    Py_ssize_t *idx = malloc((size_t)batch * sizeof(Py_ssize_t)); int *L = malloc((size_t)batch * sizeof(int));
    double *d2 = malloc((size_t)batch * sizeof(double)), *wsum = calloc((size_t)k, sizeof(double)), *Cold = malloc((size_t)(k * p) * sizeof(double)),
           *bsum = malloc((size_t)(k * p) * sizeof(double)), *bw_ = malloc((size_t)k * sizeof(double)), *Xb = malloc((size_t)(batch * p) * sizeof(double));
    char *reas = malloc((size_t)k + 1);
    long long step = 0;
    if (!out || !idx || !L || !d2 || !wsum || !Cold || !bsum || !bw_ || !Xb || !reas) { Py_XDECREF(out); out = NULL; PyErr_NoMemory(); goto done; }
    {
    double *C = (double *)PyBytes_AS_STRING(out); const double *X = bx.buf, *W = bw.obj ? bw.buf : NULL;
    Py_BEGIN_ALLOW_THREADS
    uint64_t rs = seed; double ewa = -1, best = INFINITY; int noimp = 0; Py_ssize_t nsince = 0;
    double tw = 0; for (Py_ssize_t i = 0; i < n; i++) tw += W ? W[i] : 1.0;
    for (step = 0; step < max_steps; step++) {
        for (Py_ssize_t b = 0; b < batch; b++) { idx[b] = (Py_ssize_t)(rng_next(&rs) % (uint64_t)n); memcpy(Xb + b * p, X + idx[b] * p, (size_t)p * sizeof(double)); }
        assign_rows(Xb, batch, p, C, k, L, d2);
        double inert = 0, bwt = 0;
        memcpy(Cold, C, (size_t)(k * p) * sizeof(double));
        memset(bsum, 0, (size_t)(k * p) * sizeof(double)); memset(bw_, 0, (size_t)k * sizeof(double));
        for (Py_ssize_t b = 0; b < batch; b++) { double w = W ? W[idx[b]] : 1.0; inert += w * d2[b]; bwt += w;
            double *s = bsum + (Py_ssize_t)L[b] * p; const double *x = Xb + b * p; for (Py_ssize_t t = 0; t < p; t++) s[t] += w * x[t]; bw_[L[b]] += w; }
        for (Py_ssize_t c = 0; c < k; c++) if (bw_[c] > 0) {
            double *cc = C + c * p; double nw = wsum[c] + bw_[c];
            for (Py_ssize_t t = 0; t < p; t++) cc[t] = (cc[t] * wsum[c] + bsum[c * p + t]) / nw;
            wsum[c] = nw; }
        /* random reassignment of centres with little weight (scikit-learn: when a centre is empty or every 10 k samples) */
        nsince += batch;
        if (rr > 0) {
            int anyz = 0; for (Py_ssize_t c = 0; c < k; c++) if (wsum[c] == 0) anyz = 1;
            if (anyz || nsince >= 10 * k) {
                nsince = 0;
                double mx = 0; for (Py_ssize_t c = 0; c < k; c++) if (wsum[c] > mx) mx = wsum[c];
                Py_ssize_t nr = 0; for (Py_ssize_t c = 0; c < k; c++) { reas[c] = wsum[c] < rr * mx; nr += reas[c]; }
                if (nr > batch / 2) {   /* only the lightest half of the batch size */
                    for (Py_ssize_t c = 0; c < k; c++) reas[c] = 0; nr = 0;
                    for (Py_ssize_t q = 0; q < batch / 2; q++) { Py_ssize_t bi = -1; for (Py_ssize_t c = 0; c < k; c++) if (!reas[c] && (bi < 0 || wsum[c] < wsum[bi])) bi = c; if (bi < 0) break; reas[bi] = 1; nr++; }
                }
                if (nr) {
                    double mn = INFINITY; for (Py_ssize_t c = 0; c < k; c++) if (!reas[c] && wsum[c] < mn) mn = wsum[c];
                    if (mn == INFINITY) mn = 0;
                    for (Py_ssize_t c = 0; c < k; c++) if (reas[c]) { Py_ssize_t b = (Py_ssize_t)(rng_next(&rs) % (uint64_t)batch);
                        memcpy(C + c * p, Xb + b * p, (size_t)p * sizeof(double)); wsum[c] = mn; }
                }
            }
        }
        /* early stopping on the exponentially weighted average of the batch inertia */
        inert /= bwt > 0 ? bwt : 1;
        double alpha = 2.0 * (double)batch / ((double)n + 1); if (alpha > 1) alpha = 1;
        ewa = ewa < 0 ? inert : ewa * (1 - alpha) + inert * alpha;
        if (step == 0) continue;
        if (tol > 0) { double shift = 0; for (Py_ssize_t t = 0; t < k * p; t++) { double d = C[t] - Cold[t]; shift += d * d; } if (shift <= tol) { step++; break; } }
        if (ewa < best) { best = ewa; noimp = 0; } else noimp++;
        if (mni > 0 && noimp >= mni) { step++; break; }
    }
    Py_END_ALLOW_THREADS
    }
done:
    free(idx); free(L); free(d2); free(wsum); free(Cold); free(bsum); free(bw_); free(Xb); free(reas);
    PyBuffer_Release(&bx); PyBuffer_Release(&bc); if (bw.obj) PyBuffer_Release(&bw);
    if (!out) return NULL;
    return Py_BuildValue("(NL)", out, step);
}

/* ------------------------------------------------------------------ minimum spanning tree (Prim) */
static PyObject *py_mst(PyObject *self, PyObject *args) {
    PyObject *xo, *co; Py_ssize_t n, p; double alpha;
    if (!PyArg_ParseTuple(args, "OnnOd", &xo, &n, &p, &co, &alpha)) return NULL;
    Py_buffer bx, bc; bc.obj = NULL;
    if (getbuf(xo, &bx, n * p * (Py_ssize_t)sizeof(double), "X") < 0) return NULL;
    if (co != Py_None && getbuf(co, &bc, n * (Py_ssize_t)sizeof(double), "core") < 0) { PyBuffer_Release(&bx); return NULL; }
    Py_ssize_t m = n > 0 ? n - 1 : 0;
    PyObject *ao = PyBytes_FromStringAndSize(NULL, m * (Py_ssize_t)sizeof(int)), *bo = PyBytes_FromStringAndSize(NULL, m * (Py_ssize_t)sizeof(int)),
             *wo = PyBytes_FromStringAndSize(NULL, m * (Py_ssize_t)sizeof(double));
    double *dist = malloc((size_t)(n + 1) * sizeof(double)); int *src = malloc((size_t)(n + 1) * sizeof(int)); char *in = calloc((size_t)n + 1, 1);
    if (!ao || !bo || !wo || !dist || !src || !in) { Py_XDECREF(ao); Py_XDECREF(bo); Py_XDECREF(wo); free(dist); free(src); free(in); PyBuffer_Release(&bx); if (bc.obj) PyBuffer_Release(&bc); return PyErr_NoMemory(); }
    int *A = (int *)PyBytes_AS_STRING(ao), *B = (int *)PyBytes_AS_STRING(bo); double *Wt = (double *)PyBytes_AS_STRING(wo);
    const double *X = bx.buf, *core = bc.obj ? bc.buf : NULL;
    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t i = 0; i < n; i++) { dist[i] = INFINITY; src[i] = -1; }
    Py_ssize_t cur = 0; if (n) in[0] = 1;
    int nthr = 1;
#ifdef _OPENMP
    nthr = omp_get_max_threads(); if ((double)n * p < 2e5) nthr = 1;
#endif
    double gbest; Py_ssize_t gidx;
    #pragma omp parallel num_threads(nthr)
    {
        for (Py_ssize_t step = 0; step < m; step++) {
            const double *xc = X + cur * p; double cc = core ? core[cur] : 0; double lb = INFINITY; Py_ssize_t li = -1;
            Py_ssize_t j;
            #pragma omp for schedule(static) nowait
            for (j = 0; j < n; j++) {
                if (in[j]) continue;
                double d = sqrt(sqd(xc, X + j * p, p)) / alpha;
                if (core) { if (cc > d) d = cc; if (core[j] > d) d = core[j]; }
                if (d < dist[j]) { dist[j] = d; src[j] = (int)cur; }
                if (dist[j] < lb || (dist[j] == lb && j < li)) { lb = dist[j]; li = j; }
            }
            #pragma omp single
            { gbest = INFINITY; gidx = -1; }
            #pragma omp critical
            { if (li >= 0 && (lb < gbest || (lb == gbest && li < gidx))) { gbest = lb; gidx = li; } }
            #pragma omp barrier
            #pragma omp single
            { A[step] = src[gidx]; B[step] = (int)gidx; Wt[step] = gbest; in[gidx] = 1; cur = gidx; }
        }
    }
    Py_END_ALLOW_THREADS
    free(dist); free(src); free(in); PyBuffer_Release(&bx); if (bc.obj) PyBuffer_Release(&bc);
    return Py_BuildValue("(NNN)", ao, bo, wo);
}

/* ------------------------------------------------------------------ hierarchical clustering */
/* merges (a, b, h) between cluster representatives -> scipy linkage (children ids, n + i for merge i), sorted by height */
typedef struct { int a, b; double h; } Merge;
static int cmp_merge(const void *x, const void *y) { double a = ((const Merge *)x)->h, b = ((const Merge *)y)->h; return a < b ? -1 : a > b ? 1 : 0; }
static int uf_find(int *par, int x) { while (par[x] != x) { par[x] = par[par[x]]; x = par[x]; } return x; }
static PyObject *to_linkage(Merge *M, Py_ssize_t n) {
    Py_ssize_t m = n - 1;
    /* stable sort: merges equal in height keep their order */
    for (Py_ssize_t i = 1; i < m; i++) { Merge t = M[i]; Py_ssize_t j = i - 1; while (j >= 0 && M[j].h > t.h) { M[j + 1] = M[j]; j--; } M[j + 1] = t; }
    PyObject *ao = PyBytes_FromStringAndSize(NULL, m * (Py_ssize_t)sizeof(int)), *bo = PyBytes_FromStringAndSize(NULL, m * (Py_ssize_t)sizeof(int)),
             *ho = PyBytes_FromStringAndSize(NULL, m * (Py_ssize_t)sizeof(double)), *so = PyBytes_FromStringAndSize(NULL, m * (Py_ssize_t)sizeof(int));
    int *par = malloc((size_t)(2 * n) * sizeof(int)), *id = malloc((size_t)(2 * n) * sizeof(int)), *sz = malloc((size_t)(2 * n) * sizeof(int));
    if (!ao || !bo || !ho || !so || !par || !id || !sz) { Py_XDECREF(ao); Py_XDECREF(bo); Py_XDECREF(ho); Py_XDECREF(so); free(par); free(id); free(sz); return PyErr_NoMemory(); }
    int *A = (int *)PyBytes_AS_STRING(ao), *B = (int *)PyBytes_AS_STRING(bo), *S = (int *)PyBytes_AS_STRING(so); double *H = (double *)PyBytes_AS_STRING(ho);
    for (Py_ssize_t i = 0; i < 2 * n; i++) { par[i] = (int)i; id[i] = (int)i; sz[i] = 1; }
    for (Py_ssize_t i = 0; i < m; i++) {
        int ra = uf_find(par, M[i].a), rb = uf_find(par, M[i].b);
        int ia = id[ra], ib = id[rb]; if (ia > ib) { int t = ia; ia = ib; ib = t; }
        A[i] = ia; B[i] = ib; H[i] = M[i].h; int s = sz[ra] + sz[rb]; S[i] = s;
        par[rb] = ra; id[ra] = (int)(n + i); sz[ra] = s;
    }
    free(par); free(id); free(sz);
    return Py_BuildValue("(NNNN)", ao, bo, ho, so);
}

static PyObject *py_ward(PyObject *self, PyObject *args) {
    PyObject *xo; Py_ssize_t n, p;
    if (!PyArg_ParseTuple(args, "Onn", &xo, &n, &p)) return NULL;
    Py_buffer bx; if (getbuf(xo, &bx, n * p * (Py_ssize_t)sizeof(double), "X") < 0) return NULL;
    if (n < 2) { PyBuffer_Release(&bx); PyErr_SetString(PyExc_ValueError, "need at least 2 samples"); return NULL; }
    double *cen = malloc((size_t)(n * p) * sizeof(double)); double *size = malloc((size_t)n * sizeof(double));
    char *act = malloc((size_t)n); int *chain = malloc((size_t)n * sizeof(int)); Merge *M = malloc((size_t)n * sizeof(Merge));
    if (!cen || !size || !act || !chain || !M) { free(cen); free(size); free(act); free(chain); free(M); PyBuffer_Release(&bx); return PyErr_NoMemory(); }
    memcpy(cen, bx.buf, (size_t)(n * p) * sizeof(double));
    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t i = 0; i < n; i++) { size[i] = 1; act[i] = 1; }
    Py_ssize_t clen = 0, nm = 0, nact = n;
    int nthr = 1;
#ifdef _OPENMP
    nthr = omp_get_max_threads(); if ((double)n * p < 2e5) nthr = 1;
#endif
    while (nact > 1) {
        if (clen == 0) { for (Py_ssize_t i = 0; i < n; i++) if (act[i]) { chain[clen++] = (int)i; break; } }
        int a = chain[clen - 1], prev = clen >= 2 ? chain[clen - 2] : -1;
        const double *ca = cen + (Py_ssize_t)a * p; double sa = size[a];
        double best = INFINITY; int bi = -1;
        /* nearest active cluster under the Ward criterion; the previous chain element wins ties */
        #pragma omp parallel num_threads(nthr)
        {
            double lb = INFINITY; int li = -1; Py_ssize_t j;
            #pragma omp for schedule(static) nowait
            for (j = 0; j < n; j++) {
                if (!act[j] || j == a) continue;
                double d = 2.0 * sa * size[j] / (sa + size[j]) * sqd(ca, cen + j * p, p);
                if (d < lb || (d == lb && (int)j == prev)) { lb = d; li = (int)j; }
            }
            #pragma omp critical
            { if (li >= 0 && (lb < best || (lb == best && (li == prev || (bi != prev && li < bi))))) { best = lb; bi = li; } }
        }
        if (bi == prev) {
            clen -= 2;
            int lo = a < bi ? a : bi, hi = a < bi ? bi : a;
            M[nm].a = lo; M[nm].b = hi; M[nm].h = sqrt(best); nm++;
            double s = size[lo] + size[hi]; double *cl = cen + (Py_ssize_t)lo * p, *ch = cen + (Py_ssize_t)hi * p;
            for (Py_ssize_t t = 0; t < p; t++) cl[t] = (cl[t] * size[lo] + ch[t] * size[hi]) / s;
            size[lo] = s; act[hi] = 0; nact--;
        } else chain[clen++] = bi;
    }
    Py_END_ALLOW_THREADS
    PyObject *res = to_linkage(M, n);
    free(cen); free(size); free(act); free(chain); free(M); PyBuffer_Release(&bx);
    return res;
}

/* complete / average / single linkage by NN-chain on the condensed matrix with Lance-Williams updates */
#define CIDX(i, j) ((i) < (j) ? (size_t)(i) * (2 * (size_t)n - (i) - 1) / 2 + ((j) - (i) - 1) : (size_t)(j) * (2 * (size_t)n - (j) - 1) / 2 + ((i) - (j) - 1))
static PyObject *py_linkage(PyObject *self, PyObject *args) {
    PyObject *xo; Py_ssize_t n, p; int method;
    if (!PyArg_ParseTuple(args, "Onni", &xo, &n, &p, &method)) return NULL;
    Py_buffer bx; if (getbuf(xo, &bx, n * p * (Py_ssize_t)sizeof(double), "X") < 0) return NULL;
    if (n < 2) { PyBuffer_Release(&bx); PyErr_SetString(PyExc_ValueError, "need at least 2 samples"); return NULL; }
    size_t len = (size_t)n * (n - 1) / 2;
    double *D = malloc(len * sizeof(double)), *size = malloc((size_t)n * sizeof(double)); char *act = malloc((size_t)n);
    int *chain = malloc((size_t)n * sizeof(int)); Merge *M = malloc((size_t)n * sizeof(Merge));
    if (!D || !size || !act || !chain || !M) { free(D); free(size); free(act); free(chain); free(M); PyBuffer_Release(&bx);
        PyErr_SetString(PyExc_MemoryError, "not enough memory for the pairwise distance matrix (use linkage='ward' or 'single' for large data)"); return NULL; }
    const double *X = bx.buf;
    Py_BEGIN_ALLOW_THREADS
    Py_ssize_t i;
    #pragma omp parallel for schedule(dynamic, 16)
    for (i = 0; i < n; i++) for (Py_ssize_t j = i + 1; j < n; j++) D[CIDX(i, j)] = sqrt(sqd(X + i * p, X + j * p, p));
    for (i = 0; i < n; i++) { size[i] = 1; act[i] = 1; }
    Py_ssize_t clen = 0, nm = 0, nact = n;
    while (nact > 1) {
        if (clen == 0) { for (Py_ssize_t t = 0; t < n; t++) if (act[t]) { chain[clen++] = (int)t; break; } }
        int a = chain[clen - 1], prev = clen >= 2 ? chain[clen - 2] : -1;
        double best = INFINITY; int bi = -1;
        if (prev >= 0) { best = D[CIDX(a, prev)]; bi = prev; }
        for (Py_ssize_t j = 0; j < n; j++) { if (!act[j] || j == a) continue; double d = D[CIDX(a, j)]; if (d < best) { best = d; bi = (int)j; } }
        if (bi == prev) {
            clen -= 2;
            int lo = a < bi ? a : bi, hi = a < bi ? bi : a;
            M[nm].a = lo; M[nm].b = hi; M[nm].h = best; nm++;
            double sl = size[lo], sh = size[hi];
            for (Py_ssize_t j = 0; j < n; j++) {
                if (!act[j] || j == lo || j == hi) continue;
                double dl = D[CIDX(lo, j)], dh = D[CIDX(hi, j)], v;
                if (method == 0) v = dl > dh ? dl : dh; else if (method == 1) v = (sl * dl + sh * dh) / (sl + sh); else v = dl < dh ? dl : dh;
                D[CIDX(lo, j)] = v;
            }
            size[lo] = sl + sh; act[hi] = 0; nact--;
        } else chain[clen++] = bi;
    }
    Py_END_ALLOW_THREADS
    PyObject *res = to_linkage(M, n);
    free(D); free(size); free(act); free(chain); free(M); PyBuffer_Release(&bx);
    return res;
}

/* ------------------------------------------------------------------ OPTICS ordering */
static PyObject *py_optics(PyObject *self, PyObject *args) {
    PyObject *xo, *co; Py_ssize_t n, p; double max_eps;
    if (!PyArg_ParseTuple(args, "OnnOd", &xo, &n, &p, &co, &max_eps)) return NULL;
    Py_buffer bx, bc;
    if (getbuf(xo, &bx, n * p * (Py_ssize_t)sizeof(double), "X") < 0) return NULL;
    if (getbuf(co, &bc, n * (Py_ssize_t)sizeof(double), "core") < 0) { PyBuffer_Release(&bx); return NULL; }
    PyObject *oo = PyBytes_FromStringAndSize(NULL, n * (Py_ssize_t)sizeof(int)), *ro = PyBytes_FromStringAndSize(NULL, n * (Py_ssize_t)sizeof(double)),
             *po = PyBytes_FromStringAndSize(NULL, n * (Py_ssize_t)sizeof(int));
    char *done = calloc((size_t)n + 1, 1);
    if (!oo || !ro || !po || !done) { Py_XDECREF(oo); Py_XDECREF(ro); Py_XDECREF(po); free(done); PyBuffer_Release(&bx); PyBuffer_Release(&bc); return PyErr_NoMemory(); }
    int *O = (int *)PyBytes_AS_STRING(oo), *P = (int *)PyBytes_AS_STRING(po); double *R = (double *)PyBytes_AS_STRING(ro);
    const double *X = bx.buf, *core = bc.buf;
    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t i = 0; i < n; i++) { R[i] = INFINITY; P[i] = -1; }
    int nthr = 1;
#ifdef _OPENMP
    nthr = omp_get_max_threads(); if ((double)n * p < 2e5) nthr = 1;
#endif
    Py_ssize_t point = 0; double gbest; Py_ssize_t gidx;
    #pragma omp parallel num_threads(nthr)
    {
        for (Py_ssize_t step = 0; step < n; step++) {
            #pragma omp single
            {   /* the unprocessed point with the smallest reachability (lowest index on ties) is chosen below; the first is 0 */
                if (step == 0) point = 0;
                done[point] = 1; O[step] = (int)point; gbest = INFINITY; gidx = -1;
            }
            double cp = core[point]; const double *xp = X + point * p; double lb = INFINITY; Py_ssize_t li = -1;
            Py_ssize_t j;
            #pragma omp for schedule(static) nowait
            for (j = 0; j < n; j++) {
                if (done[j]) continue;
                if (cp != INFINITY) {
                    double d = sqrt(sqd(xp, X + j * p, p));
                    if (d <= max_eps) { double rd = d > cp ? d : cp; if (fabs(rd) < 1e290) rd = nearbyint(rd * 1e15) / 1e15; if (rd < R[j]) { R[j] = rd; P[j] = (int)point; } }
                }
                if (li < 0 || R[j] < lb) { lb = R[j]; li = j; }
            }
            #pragma omp critical
            { if (li >= 0 && (gidx < 0 || lb < gbest || (lb == gbest && li < gidx))) { gbest = lb; gidx = li; } }
            #pragma omp barrier
            #pragma omp single
            { if (gidx >= 0) point = gidx; }
        }
    }
    Py_END_ALLOW_THREADS
    free(done); PyBuffer_Release(&bx); PyBuffer_Release(&bc);
    return Py_BuildValue("(NNN)", oo, ro, po);
}

/* ------------------------------------------------------------------ affinity propagation */
static PyObject *py_affprop(PyObject *self, PyObject *args) {
    PyObject *so; Py_ssize_t n; double damping; int max_iter, conv;
    if (!PyArg_ParseTuple(args, "Ondii", &so, &n, &damping, &max_iter, &conv)) return NULL;
    Py_buffer bs; if (getbuf(so, &bs, n * n * (Py_ssize_t)sizeof(double), "S") < 0) return NULL;
    size_t nn = (size_t)n * n;
    double *A = calloc(nn, sizeof(double)), *R = calloc(nn, sizeof(double)), *T = malloc(nn * sizeof(double)), *col = malloc((size_t)n * sizeof(double));
    char *E = calloc((size_t)n, 1); char *hist = calloc((size_t)n * conv, 1); int it = 0, converged = 0;
    if (!A || !R || !T || !col || !E || !hist) { free(A); free(R); free(T); free(col); free(E); free(hist); PyBuffer_Release(&bs); return PyErr_NoMemory(); }
    const double *S = bs.buf;
    PyObject *labels = NULL, *centres = NULL;
    Py_BEGIN_ALLOW_THREADS
    for (it = 0; it < max_iter; it++) {
        Py_ssize_t i;
        /* responsibilities */
        #pragma omp parallel for schedule(static) if (n > 256)
        for (i = 0; i < n; i++) {
            const double *s = S + i * n; double *a = A + i * n, *r = R + i * n; double m1 = -INFINITY, m2 = -INFINITY; Py_ssize_t im = 0;
            for (Py_ssize_t k = 0; k < n; k++) { double v = a[k] + s[k]; if (v > m1) { m2 = m1; m1 = v; im = k; } else if (v > m2) m2 = v; }
            for (Py_ssize_t k = 0; k < n; k++) { double nv = s[k] - (k == im ? m2 : m1); r[k] = damping * r[k] + (1 - damping) * nv; }
        }
        /* availabilities: column sums of max(R, 0) with the diagonal kept */
        for (Py_ssize_t k = 0; k < n; k++) col[k] = 0;
        for (i = 0; i < n; i++) { const double *r = R + i * n; for (Py_ssize_t k = 0; k < n; k++) { double v = (i == k) ? r[k] : (r[k] > 0 ? r[k] : 0); col[k] += v; } }
        #pragma omp parallel for schedule(static) if (n > 256)
        for (i = 0; i < n; i++) {
            const double *r = R + i * n; double *a = A + i * n;
            for (Py_ssize_t k = 0; k < n; k++) {
                double v = (i == k) ? r[k] : (r[k] > 0 ? r[k] : 0);
                double t = col[k] - v;                      /* = -(tmp - colsum) */
                double na = (i == k) ? t : (t < 0 ? t : 0);
                a[k] = damping * a[k] + (1 - damping) * na;
            }
        }
        Py_ssize_t K = 0;
        for (i = 0; i < n; i++) { E[i] = (A[i * n + i] + R[i * n + i]) > 0; hist[i * conv + it % conv] = E[i]; K += E[i]; }
        if (it >= conv) {
            Py_ssize_t ok = 0;
            for (i = 0; i < n; i++) { int se = 0; for (int c = 0; c < conv; c++) se += hist[i * conv + c]; if (se == conv || se == 0) ok++; }
            if (ok == n && K > 0) { converged = 1; it++; break; }
        }
    }
    Py_END_ALLOW_THREADS
    /* exemplars and labels (scikit-learn's refinement) */
    Py_ssize_t K = 0; for (Py_ssize_t i = 0; i < n; i++) K += E[i];
    if (K > 0) {
        Py_ssize_t *I = malloc((size_t)K * sizeof(Py_ssize_t)); int *c = malloc((size_t)n * sizeof(int)); double *cs = malloc((size_t)n * sizeof(double));
        if (!I || !c || !cs) { free(I); free(c); free(cs); free(A); free(R); free(T); free(col); free(E); free(hist); PyBuffer_Release(&bs); return PyErr_NoMemory(); }
        Py_ssize_t t = 0; for (Py_ssize_t i = 0; i < n; i++) if (E[i]) I[t++] = i;
        for (int pass = 0; pass < 2; pass++) {
            for (Py_ssize_t i = 0; i < n; i++) { int b = 0; double bv = -INFINITY; for (Py_ssize_t k = 0; k < K; k++) { double v = S[i * n + I[k]]; if (v > bv) { bv = v; b = (int)k; } } c[i] = b; }
            for (Py_ssize_t k = 0; k < K; k++) c[I[k]] = (int)k;
            if (pass == 1) break;
            for (Py_ssize_t k = 0; k < K; k++) {
                Py_ssize_t bj = -1; double bv = -INFINITY;
                for (Py_ssize_t j = 0; j < n; j++) { if (c[j] != k) continue; double s = 0; for (Py_ssize_t i = 0; i < n; i++) if (c[i] == k) s += S[i * n + j]; if (s > bv) { bv = s; bj = j; } }
                if (bj >= 0) I[k] = bj;
            }
        }
        /* labels = index among the sorted unique exemplars */
        int *lab = malloc((size_t)n * sizeof(int)); Py_ssize_t *ex = malloc((size_t)n * sizeof(Py_ssize_t)); char *used = calloc((size_t)n, 1);
        if (lab && ex && used) {
            for (Py_ssize_t i = 0; i < n; i++) used[I[c[i]]] = 1;
            Py_ssize_t ne = 0; int *rank = (int *)cs; for (Py_ssize_t j = 0; j < n; j++) if (used[j]) { rank[j] = (int)ne; ex[ne++] = j; }
            for (Py_ssize_t i = 0; i < n; i++) lab[i] = rank[I[c[i]]];
            labels = PyBytes_FromStringAndSize((char *)lab, n * (Py_ssize_t)sizeof(int));
            int *e32 = malloc((size_t)(ne + 1) * sizeof(int)); if (e32) { for (Py_ssize_t q = 0; q < ne; q++) e32[q] = (int)ex[q]; centres = PyBytes_FromStringAndSize((char *)e32, ne * (Py_ssize_t)sizeof(int)); free(e32); }
        }
        free(lab); free(ex); free(used); free(I); free(c); free(cs);
    }
    free(A); free(R); free(T); free(col); free(E); free(hist); PyBuffer_Release(&bs);
    if (!labels) { labels = Py_None; Py_INCREF(Py_None); }
    if (!centres) centres = PyBytes_FromStringAndSize(NULL, 0);
    return Py_BuildValue("(NNii)", labels, centres, it, converged);
}

/* ------------------------------------------------------------------ mean shift */
static PyObject *py_meanshift(PyObject *self, PyObject *args) {
    PyObject *xo, *so; Py_ssize_t n, p, ns; double bw; int max_iter;
    if (!PyArg_ParseTuple(args, "OnnOndi", &xo, &n, &p, &so, &ns, &bw, &max_iter)) return NULL;
    Py_buffer bx, bs;
    if (getbuf(xo, &bx, n * p * (Py_ssize_t)sizeof(double), "X") < 0) return NULL;
    if (getbuf(so, &bs, ns * p * (Py_ssize_t)sizeof(double), "seeds") < 0) { PyBuffer_Release(&bx); return NULL; }
    PyObject *mo = PyBytes_FromStringAndSize(bs.buf, ns * p * (Py_ssize_t)sizeof(double)), *co = PyBytes_FromStringAndSize(NULL, ns * (Py_ssize_t)sizeof(int)),
             *io = PyBytes_FromStringAndSize(NULL, ns * (Py_ssize_t)sizeof(int));
    if (!mo || !co || !io) { Py_XDECREF(mo); Py_XDECREF(co); Py_XDECREF(io); PyBuffer_Release(&bx); PyBuffer_Release(&bs); return NULL; }
    double *Mn = (double *)PyBytes_AS_STRING(mo); int *Cn = (int *)PyBytes_AS_STRING(co), *It = (int *)PyBytes_AS_STRING(io); const double *X = bx.buf;
    Py_BEGIN_ALLOW_THREADS
    double b2 = bw * bw, stop = 1e-3 * bw;
    Py_ssize_t s;
    #pragma omp parallel for schedule(dynamic, 4)
    for (s = 0; s < ns; s++) {
        double *m = Mn + s * p; double *acc = malloc((size_t)p * sizeof(double)); int iters = 0, cnt = 0;
        if (!acc) { Cn[s] = 0; It[s] = 0; continue; }
        for (;;) {
            memset(acc, 0, (size_t)p * sizeof(double)); cnt = 0;
            for (Py_ssize_t i = 0; i < n; i++) { const double *x = X + i * p; if (sqd(x, m, p) <= b2) { cnt++; for (Py_ssize_t t = 0; t < p; t++) acc[t] += x[t]; } }
            if (cnt == 0) break;
            double sh = 0; for (Py_ssize_t t = 0; t < p; t++) { double v = acc[t] / cnt; double d = v - m[t]; sh += d * d; m[t] = v; }
            if (sqrt(sh) <= stop || iters == max_iter) break;
            iters++;
        }
        Cn[s] = cnt; It[s] = iters; free(acc);
    }
    Py_END_ALLOW_THREADS
    PyBuffer_Release(&bx); PyBuffer_Release(&bs);
    return Py_BuildValue("(NNN)", mo, co, io);
}

static PyMethodDef methods[] = {
    {"kmeanspp", py_kmeanspp, METH_VARARGS, "Greedy k-means++ seeding."},
    {"lloyd", py_lloyd, METH_VARARGS, "Lloyd's k-means iterations."},
    {"minibatch", py_minibatch, METH_VARARGS, "Mini-batch k-means."},
    {"mst", py_mst, METH_VARARGS, "Minimum spanning tree under the (mutual reachability) distance."},
    {"ward", py_ward, METH_VARARGS, "Ward linkage by NN-chain."},
    {"linkage", py_linkage, METH_VARARGS, "Complete / average / single linkage."},
    {"optics", py_optics, METH_VARARGS, "OPTICS ordering and reachability."},
    {"affprop", py_affprop, METH_VARARGS, "Affinity propagation."},
    {"meanshift", py_meanshift, METH_VARARGS, "Mean-shift iterations from seeds."},
    {NULL, NULL, 0, NULL}
};
static struct PyModuleDef mod = {PyModuleDef_HEAD_INIT, "_vp_clu", "Clustering kernels for vectorphile.", -1, methods};
PyMODINIT_FUNC PyInit__vp_clu(void) { return PyModule_Create(&mod); }
