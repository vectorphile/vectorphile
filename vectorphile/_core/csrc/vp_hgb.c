/* vp_hgb: native histogram gradient-boosting engine for vectorphile.
 *
 * One engine serves every boosted-tree estimator (XGB*, LGBM*, HistGradientBoosting*, GradientBoosting*): features are
 * quantised once into at most 255 bins (plus one bin for missing values), and each tree is grown best-first from
 * per-leaf gradient/hessian histograms with the subtraction trick (the larger child's histogram = parent - smaller child).
 *
 * bin(X, n, p, max_bin) -> (codes, edges, offsets)
 *   X n*p float64 row-major (NaN = missing). codes: p*n uint8 column-major; feature f has nb[f] = offsets[f+1]-offsets[f]
 *   real bins, missing values get code nb[f]. edges[offsets[f] + b] is the upper edge of bin b (x <= edge -> bin <= b).
 * apply_bins(X, n, p, edges, offsets) -> codes for new rows with the same edges.
 * fit(codes, n, p, edges, offsets, y, w, group, K, loss, base, rounds, lr, max_depth, num_leaves, min_child_weight,
 *     min_data, lambda, alpha, gamma, subsample, colsample, seed, vcodes, nv, vy, vw, patience, tol, max_delta)
 *   loss: 0 squared error, 1 binary log-loss, 2 softmax (K classes, K trees per round), 3 poisson, 4 lambdarank (NDCG),
 *         5 absolute error (median leaves), 6 pseudo-huber (delta = max_delta)
 *   -> (feat i32, thr f64, left i32, right i32, missleft u8, value f64, tree_start i32, gain_imp f64[p], split_cnt i32[p],
 *       train_loss f64[r], valid_loss f64[r], rounds_done, best_round)
 * predict(feat, thr, left, right, missleft, value, tree_start, n_trees, X, n, p, K) -> n*K float64 raw scores (no base).
 * leaves(... same ..., X, n, p) -> n*n_trees int32 leaf node index per tree.
 */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

typedef unsigned char u8;
#ifdef VP_PROF
#include <stdio.h>
static double prof_t[8]; static double prof_now(void) { return omp_get_wtime(); }
#define PROF_BEGIN double _pt0 = prof_now();
#define PROF_END(k) prof_t[k] += prof_now() - _pt0;
#else
#define PROF_BEGIN
#define PROF_END(k)
#endif
#if defined(_MSC_VER) || defined(__SSE__) || defined(__x86_64__)
#include <xmmintrin.h>
#define PREFETCH(a) _mm_prefetch((const char *)(a), _MM_HINT_T0)
#else
#define PREFETCH(a) __builtin_prefetch(a)
#endif
#define PREFETCH_AHEAD 16
#define PART_TEAM_MIN 16384   /* rows in a leaf above which the team partitions it */
#ifndef HIST_TEAM_MIN
#define HIST_TEAM_MIN 20000   /* (row, feature) cells below which one thread builds a histogram */
#endif
static unsigned long long rng_next(unsigned long long *s) { unsigned long long x = *s; x ^= x >> 12; x ^= x << 25; x ^= x >> 27; *s = x; return x * 2685821657736338717ULL; }
static double rng_unit(unsigned long long *s) { return (rng_next(s) >> 11) * (1.0 / 9007199254740992.0); }
static int cmp_d(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }

static int getbuf(PyObject *o, Py_buffer *b, Py_ssize_t need, const char *what) {
    if (PyObject_GetBuffer(o, b, PyBUF_C_CONTIGUOUS) < 0) return -1;
    if (b->len < need) { PyBuffer_Release(b); PyErr_Format(PyExc_ValueError, "%s buffer too small", what); return -1; }
    return 0;
}
static int optbuf(PyObject *o, Py_buffer *b, Py_ssize_t need, const char *what) {
    if (o == Py_None) { b->obj = NULL; b->buf = NULL; return 0; }
    return getbuf(o, b, need, what);
}
static void rel(Py_buffer *b) { if (b->obj) PyBuffer_Release(b); }

/* ------------------------------------------------------------------ binning */
/* Bin edges of one column: distinct values when there are few, otherwise quantiles of the distinct-value distribution. */
static int col_edges(const double *X, Py_ssize_t n, Py_ssize_t p, Py_ssize_t f, int max_bin, double *tmp, double *out) {
    Py_ssize_t m = 0;
    for (Py_ssize_t i = 0; i < n; i++) { double v = X[i * p + f]; if (!isnan(v)) tmp[m++] = v; }
    if (m == 0) { out[0] = INFINITY; return 1; }
    qsort(tmp, m, sizeof(double), cmp_d);
    double *srt = tmp + n;  /* caller provides 2n space: keep the sorted values for quantiles */
    Py_ssize_t u = 0;
    for (Py_ssize_t i = 0; i < m; i++) { srt[i] = tmp[i]; if (u == 0 || tmp[i] != tmp[u - 1]) tmp[u++] = tmp[i]; }
    int nb = 0;
    if (u <= max_bin) {
        for (Py_ssize_t i = 0; i + 1 < u; i++) out[nb++] = 0.5 * (tmp[i] + tmp[i + 1]);
    } else {
        /* quantiles over the sorted (non-unique) data, mapped onto midpoints between distinct values */
        double last = -INFINITY;
        for (int b = 1; b < max_bin; b++) {
            double q = srt[(Py_ssize_t)((double)b * (m - 1) / max_bin)];
            /* next distinct value above q */
            Py_ssize_t lo = 0, hi = u;
            while (lo < hi) { Py_ssize_t mid = (lo + hi) / 2; if (tmp[mid] <= q) lo = mid + 1; else hi = mid; }
            if (lo >= u) break;
            double e = 0.5 * (tmp[lo - 1 >= 0 ? lo - 1 : 0] + tmp[lo]);
            if (e > last) { out[nb++] = e; last = e; }
        }
    }
    out[nb++] = INFINITY;  /* last real bin is open-ended */
    return nb;
}
static inline u8 code_of(double v, const double *e, int nb) {
    if (isnan(v)) return (u8)nb;
    int lo = 0, hi = nb - 1;  /* first edge >= v */
    while (lo < hi) { int mid = (lo + hi) >> 1; if (e[mid] < v) lo = mid + 1; else hi = mid; }
    return (u8)lo;
}

static PyObject *py_bin(PyObject *self, PyObject *args) {
    PyObject *xo; Py_ssize_t n, p; int max_bin;
    if (!PyArg_ParseTuple(args, "Onni", &xo, &n, &p, &max_bin)) return NULL;
    if (max_bin < 2 || max_bin > 255) { PyErr_SetString(PyExc_ValueError, "max_bin must be in [2, 255]"); return NULL; }
    Py_buffer bx; if (getbuf(xo, &bx, n * p * (Py_ssize_t)sizeof(double), "X") < 0) return NULL;
    const double *X = bx.buf;
    double *edges = malloc((size_t)p * (max_bin + 1) * sizeof(double)); int *off = malloc((p + 1) * sizeof(int));
    PyObject *codes = PyBytes_FromStringAndSize(NULL, n * p);
    int err = !edges || !off || !codes;
    if (!err) {
        u8 *C = (u8 *)PyBytes_AS_STRING(codes); int *nbs = malloc(p * sizeof(int));
        if (!nbs) err = 1;
        else {
            Py_BEGIN_ALLOW_THREADS
            #pragma omp parallel
            {
                double *tmp = malloc(2 * (size_t)(n + 1) * sizeof(double));
                int f, pp = (int)p;
                #pragma omp for schedule(dynamic)
                for (f = 0; f < pp; f++) {
                    double *e = edges + (size_t)f * (max_bin + 1);
                    nbs[f] = tmp ? col_edges(X, n, p, f, max_bin, tmp, e) : 0;
                }
                free(tmp);
            }
            int f2, pp2 = (int)p;
            #pragma omp parallel for schedule(static) if (n * p > 200000)
            for (f2 = 0; f2 < pp2; f2++) {
                const double *e2 = edges + (size_t)f2 * (max_bin + 1); u8 *col = C + (size_t)f2 * n;
                for (Py_ssize_t i = 0; i < n; i++) col[i] = nbs[f2] > 0 ? code_of(X[i * p + f2], e2, nbs[f2]) : 0;
            }
            Py_END_ALLOW_THREADS
            off[0] = 0;
            for (Py_ssize_t f = 0; f < p; f++) { if (nbs[f] <= 0) err = 1; off[f + 1] = off[f] + nbs[f]; }
            /* compact edges */
            for (Py_ssize_t f = 0; f < p && !err; f++) memmove(edges + off[f], edges + (size_t)f * (max_bin + 1), nbs[f] * sizeof(double));
            free(nbs);
        }
    }
    PyObject *res = NULL;
    if (err) { if (!PyErr_Occurred()) PyErr_NoMemory(); Py_XDECREF(codes); }
    else res = Py_BuildValue("(Ny#y#)", codes, (char *)edges, (Py_ssize_t)off[p] * (Py_ssize_t)sizeof(double), (char *)off, (p + 1) * (Py_ssize_t)sizeof(int));
    free(edges); free(off); PyBuffer_Release(&bx);
    return res;
}

static PyObject *py_apply_bins(PyObject *self, PyObject *args) {
    PyObject *xo, *eo, *oo; Py_ssize_t n, p;
    if (!PyArg_ParseTuple(args, "OnnOO", &xo, &n, &p, &eo, &oo)) return NULL;
    Py_buffer bx, be, bo;
    if (getbuf(xo, &bx, n * p * (Py_ssize_t)sizeof(double), "X") < 0) return NULL;
    if (getbuf(oo, &bo, (p + 1) * (Py_ssize_t)sizeof(int), "offsets") < 0) { PyBuffer_Release(&bx); return NULL; }
    const int *off = bo.buf;
    if (getbuf(eo, &be, off[p] * (Py_ssize_t)sizeof(double), "edges") < 0) { PyBuffer_Release(&bx); PyBuffer_Release(&bo); return NULL; }
    PyObject *codes = PyBytes_FromStringAndSize(NULL, n * p);
    if (codes) {
        u8 *C = (u8 *)PyBytes_AS_STRING(codes); const double *X = bx.buf, *E = be.buf;
        Py_BEGIN_ALLOW_THREADS
        int f, pp = (int)p;
        #pragma omp parallel for schedule(static) if (n * p > 200000)
        for (f = 0; f < pp; f++) {
            u8 *col = C + (size_t)f * n; const double *ef = E + off[f]; int nb = off[f + 1] - off[f];
            for (Py_ssize_t i = 0; i < n; i++) col[i] = code_of(X[i * p + f], ef, nb);
        }
        Py_END_ALLOW_THREADS
    }
    PyBuffer_Release(&bx); PyBuffer_Release(&be); PyBuffer_Release(&bo);
    return codes;
}

/* ------------------------------------------------------------------ boosting */
typedef struct { double g, h; double c; } Bin;   /* c = row count (as double so the struct packs to 24 bytes) */

typedef struct {
    int feat, bin, missleft; double gain, GL, HL, CL;
} Split;

typedef struct {
    Py_ssize_t start, end; double G, H, C; int depth, node; Bin *hist; Split best;
} Leaf;

typedef struct {
    /* data */
    const u8 *codes; Py_ssize_t n, p; const int *off; const double *edges;
    /* params */
    double lam, alpha, gamma, mcw; int min_data, max_depth, num_leaves; int nbmax;
    /* scratch */
    Py_ssize_t *rows; double *g, *h, *og, *oh; u8 *fmask; Bin **all_hist, **free_hist; int n_free, n_all, cap_all; int hist_len;
    /* output arrays */
    int *feat, *left, *right; double *thr, *val; u8 *ml; Py_ssize_t cap, count;
    double *gain_imp; int *split_cnt; int *node_bin;
    int nthr;
    /* team-shared state while a tree grows */
    Py_ssize_t m, pst, pen, split_at; int pf, pbin, pml, pnb, pteam; u8 *flag; Py_ssize_t *trow, *cntL; double *tg, *th, *psum;
    int nl, cap_leaves, root, stop, bi, memerr, canS, canG, nres; Leaf Lc, Rc, *small, *large; Split *tbS, *tbG;
} Eng;

static int eng_grow(Eng *e) {
    if (e->count < e->cap) return 0;
    Py_ssize_t c = e->cap ? e->cap * 2 : 1024;
    void *t;
    if (!(t = realloc(e->feat, c * sizeof(int)))) return -1; e->feat = t;
    if (!(t = realloc(e->left, c * sizeof(int)))) return -1; e->left = t;
    if (!(t = realloc(e->right, c * sizeof(int)))) return -1; e->right = t;
    if (!(t = realloc(e->node_bin, c * sizeof(int)))) return -1; e->node_bin = t;
    if (!(t = realloc(e->thr, c * sizeof(double)))) return -1; e->thr = t;
    if (!(t = realloc(e->val, c * sizeof(double)))) return -1; e->val = t;
    if (!(t = realloc(e->ml, c))) return -1; e->ml = t;
    e->cap = c; return 0;
}
static int new_node(Eng *e) {
    if (eng_grow(e) < 0) return -1;
    Py_ssize_t k = e->count++;
    e->feat[k] = -1; e->left[k] = e->right[k] = -1; e->thr[k] = 0; e->val[k] = 0; e->ml[k] = 0; e->node_bin[k] = 0;
    return (int)k;
}
static inline double thresh_l1(double G, double a) { return G > a ? G - a : (G < -a ? G + a : 0.0); }
static inline double leaf_obj(const Eng *e, double G, double H) { double t = thresh_l1(G, e->alpha); return t * t / (H + e->lam); }
static inline double leaf_w(const Eng *e, double G, double H) { return H + e->lam > 0 ? -thresh_l1(G, e->alpha) / (H + e->lam) : 0.0; }

/* Histogram buffers come from a free list that grows on demand (a tree never holds more than its open leaves + 1). */
static Bin *hist_alloc(Eng *e) {
    if (e->n_free) return e->free_hist[--e->n_free];
    if (e->n_all == e->cap_all) {
        int c = e->cap_all ? 2 * e->cap_all : 64;
        Bin **a = realloc(e->all_hist, c * sizeof(Bin *)); if (!a) return NULL; e->all_hist = a;
        Bin **f = realloc(e->free_hist, c * sizeof(Bin *)); if (!f) return NULL; e->free_hist = f;
        e->cap_all = c;
    }
    Bin *b = malloc((size_t)e->hist_len * sizeof(Bin));
    if (b) e->all_hist[e->n_all++] = b;
    return b;
}
static void hist_free(Eng *e, Bin *h) { if (h) e->free_hist[e->n_free++] = h; }

/* ---- team-parallel tree growth
 * The whole boosting loop runs inside ONE OpenMP parallel region (see py_fit): every thread calls the functions below,
 * serial steps run in `omp single`, and histograms / split search are split across threads. Threads therefore stay
 * resident between nodes; re-forking a team per node costs about a Windows timer tick with MSVC's runtime. */
#ifdef _OPENMP
#define TID omp_get_thread_num()
#define NTH omp_get_num_threads()
#else
#define TID 0
#define NTH 1
#endif

/* Histogram of positions [start, start+m) into features [f0, f1) of H. Codes are column-major and partitions are stable,
 * so a leaf's rows stay ascending and each column is scanned monotonically. Gradients are in partition order. */
static void hist_rows(const Eng *e, Py_ssize_t start, Py_ssize_t m, Bin *H, Py_ssize_t f0, Py_ssize_t f1) {
    const Py_ssize_t n = e->n; const int nbmax = e->nbmax;
    const Py_ssize_t *rows = e->rows + start; const double *g = e->og + start, *h = e->oh + start;
    const int dense = m == n;  /* root over all rows: rows[i] == i */
    for (Py_ssize_t f = f0; f < f1; f++) {
        const u8 *col = e->codes + (size_t)f * n; Bin *hf = H + f * nbmax;
        if (dense) for (Py_ssize_t i = 0; i < m; i++) { Bin *x = hf + col[i]; x->g += g[i]; x->h += h[i]; x->c += 1.0; }
        else for (Py_ssize_t i = 0; i < m; i++) { Bin *x = hf + col[rows[i]]; x->g += g[i]; x->h += h[i]; x->c += 1.0; }
    }
}

/* best split of one feature's histogram, improving *loc */
static void scan_feature(const Eng *e, const Leaf *L, int f, double parent, Split *loc) {
    int nb = e->off[f + 1] - e->off[f];
    const Bin *hf = L->hist + (size_t)f * e->nbmax, *miss = hf + nb;
    const int hm = miss->c > 0, ndir = hm ? 2 : 1;
    const double lam = e->lam, mcw = e->mcw, md = e->min_data, G = L->G, Hh = L->H, C = L->C, gamma = e->gamma;
    const int l1 = e->alpha > 0;
    double gl = 0, hl = 0, cl = 0;
    for (int b = 0; b < nb - (hm ? 0 : 1); b++) {
        gl += hf[b].g; hl += hf[b].h; cl += hf[b].c;
        for (int dir = 0; dir < ndir; dir++) {
            double GL = gl, HL = hl, CL = cl;
            if (dir) { GL += miss->g; HL += miss->h; CL += miss->c; }
            double GR = G - GL, HR = Hh - HL, CR = C - CL;
            if (CL < md || CR < md || HL < mcw || HR < mcw || CL <= 0 || CR <= 0) continue;
            double gain = l1 ? 0.5 * (leaf_obj(e, GL, HL) + leaf_obj(e, GR, HR) - parent) - gamma
                             : 0.5 * (GL * GL / (HL + lam) + GR * GR / (HR + lam) - parent) - gamma;
            if (gain > loc->gain || (gain == loc->gain && loc->feat >= 0 && f < loc->feat)) {
                loc->feat = f; loc->bin = b; loc->gain = gain; loc->GL = GL; loc->HL = HL; loc->CL = CL;
                /* without missing values in training, unseen NaN follow the larger child */
                loc->missleft = hm ? dir : (CL >= CR);
            }
        }
    }
}

static int can_split(const Eng *e, const Leaf *L) {
    return !((e->max_depth >= 0 && L->depth >= e->max_depth) || L->C < 2.0 * e->min_data || L->H < 2.0 * e->mcw);
}
static const Split NO_SPLIT = {-1, 0, 0, 0.0, 0, 0, 0};

/* Features [f0, f1) of one step: histogram of S (the smaller child, or the root), subtract it from its sibling G (the
 * parent's buffer), and scan both for their best split. A thread only ever touches its own feature block, so the three
 * stages need no barrier between them. */
static void step_block(Eng *e, Leaf *S, Leaf *G, int canS, int canG, Py_ssize_t f0, Py_ssize_t f1, Split *bs, Split *bg) {
    const int nbmax = e->nbmax;
    memset(S->hist + f0 * nbmax, 0, (size_t)(f1 - f0) * nbmax * sizeof(Bin));
    hist_rows(e, S->start, S->end - S->start, S->hist, f0, f1);
    if (G) {
        Bin *Gh = G->hist + f0 * nbmax; const Bin *Sh = S->hist + f0 * nbmax; Py_ssize_t len = (f1 - f0) * nbmax;
        for (Py_ssize_t j = 0; j < len; j++) { Gh[j].g -= Sh[j].g; Gh[j].h -= Sh[j].h; Gh[j].c -= Sh[j].c; }
    }
    double ps = leaf_obj(e, S->G, S->H), pg = G ? leaf_obj(e, G->G, G->H) : 0;
    for (Py_ssize_t f = f0; f < f1; f++) {
        if (!e->fmask[f]) continue;
        if (canS) scan_feature(e, S, (int)f, ps, bs);
        if (G && canG) scan_feature(e, G, (int)f, pg, bg);
    }
}
static void step_team(Eng *e) {
    PROF_BEGIN
    Leaf *S = e->small, *G = e->large; int canS = e->canS, canG = e->canG;
    const Py_ssize_t p = e->p, m = S->end - S->start;
    if (NTH == 1 || m * p < HIST_TEAM_MIN) {
        #pragma omp single
        { Split a = NO_SPLIT, b = NO_SPLIT; step_block(e, S, G, canS, canG, 0, p, &a, &b); e->tbS[0] = a; e->tbG[0] = b; e->nres = 1; }
    } else {
        int nt = NTH, t = TID; Split a = NO_SPLIT, b = NO_SPLIT;
        Py_ssize_t f0 = p * t / nt, f1 = p * (t + 1) / nt;
        if (f0 < f1) step_block(e, S, G, canS, canG, f0, f1, &a, &b);
        e->tbS[t] = a; e->tbG[t] = b;
        if (t == 0) e->nres = nt;
        #pragma omp barrier
    }
    #pragma omp master
    { PROF_END(1) }
}
static Split best_of(const Split *r, int n) {
    Split best = NO_SPLIT;
    for (int u = 0; u < n; u++)
        if (r[u].feat >= 0 && (r[u].gain > best.gain || (r[u].gain == best.gain && best.feat >= 0 && r[u].feat < best.feat))) best = r[u];
    return best.feat >= 0 && best.gain > 1e-12 ? best : NO_SPLIT;
}

/* Partition rows[st:en) (with their ordered gradients) by the split stored in e->ps*: left rows first, order kept. */
static inline int goes_left(const Eng *e, u8 c) { return c == e->pnb ? e->pml : c <= e->pbin; }
static void partition_serial(Eng *e) {
    const Py_ssize_t st = e->pst, en = e->pen; const u8 *col = e->codes + (size_t)e->pf * e->n;
    Py_ssize_t *R = e->rows; double *G = e->og, *H = e->oh;
    Py_ssize_t l = st, r = 0;
    for (Py_ssize_t i = st; i < en; i++) {
        Py_ssize_t row = R[i];
        if (goes_left(e, col[row])) { R[l] = row; G[l] = G[i]; H[l] = H[i]; l++; }  /* l <= i: safe in place */
        else { e->trow[r] = row; e->tg[r] = G[i]; e->th[r] = H[i]; r++; }
    }
    memcpy(R + l, e->trow, r * sizeof(Py_ssize_t)); memcpy(G + l, e->tg, r * sizeof(double)); memcpy(H + l, e->th, r * sizeof(double));
    e->split_at = l;
}
static void partition_team(Eng *e) {
    const Py_ssize_t st = e->pst, m = e->pen - e->pst; const u8 *col = e->codes + (size_t)e->pf * e->n;
    int nt = NTH, t = TID;
    Py_ssize_t lo = st + m * t / nt, hi = st + m * (t + 1) / nt, c = 0;
    for (Py_ssize_t i = lo; i < hi; i++) {
        u8 gl = (u8)goes_left(e, col[e->rows[i]]); e->flag[i] = gl; c += gl;
    }
    e->cntL[t] = c;
    #pragma omp barrier
    Py_ssize_t totL = 0, offL = 0, offR = 0;
    for (int u = 0; u < nt; u++) {
        Py_ssize_t sz = (st + m * (u + 1) / nt) - (st + m * u / nt);
        if (u < t) { offL += e->cntL[u]; offR += sz - e->cntL[u]; }
        totL += e->cntL[u];
    }
    Py_ssize_t pl = offL, pr = totL + offR;  /* positions relative to st in the scratch arrays */
    for (Py_ssize_t i = lo; i < hi; i++) {
        Py_ssize_t q = e->flag[i] ? pl++ : pr++;
        e->trow[q] = e->rows[i]; e->tg[q] = e->og[i]; e->th[q] = e->oh[i];
    }
    #pragma omp barrier
    memcpy(e->rows + lo, e->trow + (lo - st), (hi - lo) * sizeof(Py_ssize_t));
    memcpy(e->og + lo, e->tg + (lo - st), (hi - lo) * sizeof(double));
    memcpy(e->oh + lo, e->th + (lo - st), (hi - lo) * sizeof(double));
    if (t == 0) e->split_at = st + totL;
    #pragma omp barrier
}
/* After partitioning: make the two children of leaves[e->bi]. Runs in a single. */
static void make_children(Eng *e, Leaf *leaves) {
    int bi = e->bi; Leaf *P = &leaves[bi]; Split s = P->best; Py_ssize_t a = e->split_at;
    int nd = P->node, ln = new_node(e), rn = new_node(e);
    if (ln < 0 || rn < 0) { e->memerr = e->stop = 1; return; }
    e->feat[nd] = s.feat; e->node_bin[nd] = s.bin; e->thr[nd] = e->edges[e->off[s.feat] + s.bin];
    e->ml[nd] = (u8)s.missleft; e->left[nd] = ln; e->right[nd] = rn;
    e->gain_imp[s.feat] += s.gain; e->split_cnt[s.feat]++;
    Leaf Lc = {P->start, a, s.GL, s.HL, s.CL, P->depth + 1, ln, NULL, {-1}};
    Leaf Rc = {a, P->end, P->G - s.GL, P->H - s.HL, P->C - s.CL, P->depth + 1, rn, NULL, {-1}};
    e->Lc = Lc; e->Rc = Rc;
    /* histogram of the smaller child; the larger one by subtraction, reusing the parent's buffer */
    e->small = e->Lc.C <= e->Rc.C ? &e->Lc : &e->Rc;
    e->large = e->small == &e->Lc ? &e->Rc : &e->Lc;
    e->large->hist = P->hist; P->hist = NULL;
    e->small->hist = hist_alloc(e);
    if (!e->small->hist) e->memerr = e->stop = 1;
    e->canS = can_split(e, e->small); e->canG = can_split(e, e->large);
}

/* Grows one tree on e->rows[0:e->m] (called by every thread of the team). Leaf values are scaled by lr.
 * Afterwards e->root / e->nl describe the tree, leaves[0:nl] hold each leaf's row range; e->memerr flags allocation failure. */
static void grow_team(Eng *e, double lr, Leaf *leaves) {
    #pragma omp single
    {
        int cap = e->num_leaves > 0 ? e->num_leaves : (e->max_depth >= 0 && e->max_depth < 20 ? (1 << e->max_depth) : 1 << 20);
        e->cap_leaves = cap < 1 ? 1 : cap;
        e->nl = 1; e->stop = 0; e->bi = -1;
        Leaf *root = &leaves[0];
        root->start = 0; root->end = e->m; root->depth = 0; root->C = (double)e->m;
    }
    {   /* gather ordered gradients, in parallel */
        int nt = NTH, t = TID; Py_ssize_t lo = e->m * t / nt, hi = e->m * (t + 1) / nt; double sg = 0, sh = 0;
        for (Py_ssize_t i = lo; i < hi; i++) { Py_ssize_t r = e->rows[i]; e->og[i] = e->g[r]; e->oh[i] = e->h[r]; sg += e->og[i]; sh += e->oh[i]; }
        e->psum[2 * t] = sg; e->psum[2 * t + 1] = sh;
        #pragma omp barrier
    }
    #pragma omp single
    {
        PROF_BEGIN
        Leaf *root = &leaves[0];
        root->G = root->H = 0;
        for (int u = 0; u < NTH; u++) { root->G += e->psum[2 * u]; root->H += e->psum[2 * u + 1]; }
        root->node = new_node(e); e->root = root->node;
        root->hist = hist_alloc(e);
        if (root->node < 0 || !root->hist) e->memerr = e->stop = 1;
        e->small = root; e->large = NULL; e->canS = can_split(e, root); e->canG = 0;
        PROF_END(6)
    }
    if (e->stop) return;
    step_team(e);
    for (;;) {
        #pragma omp single
        {
            PROF_BEGIN
            /* 1. collect the step's results */
            if (e->bi < 0) leaves[0].best = e->canS ? best_of(e->tbS, e->nres) : NO_SPLIT;
            else {
                int bi = e->bi;
                e->small->best = e->canS ? best_of(e->tbS, e->nres) : NO_SPLIT;
                e->large->best = e->canG ? best_of(e->tbG, e->nres) : NO_SPLIT;
                leaves[bi] = e->Lc; leaves[e->nl++] = e->Rc;
                int ks[2] = {bi, e->nl - 1};  /* release the histograms of children that cannot split */
                for (int q = 0; q < 2; q++) { Leaf *c = &leaves[ks[q]]; if (c->best.feat < 0 && c->hist) { hist_free(e, c->hist); c->hist = NULL; } }
            }
            /* 2. choose the next leaf to split, partition its rows */
            int bi = -1; double bg = 0;
            if (e->nl < e->cap_leaves)
                for (int k = 0; k < e->nl; k++) if (leaves[k].best.feat >= 0 && leaves[k].best.gain > bg) { bg = leaves[k].best.gain; bi = k; }
            if (bi < 0) e->stop = 1;
            else {
                Leaf *P = &leaves[bi]; Split s = P->best;
                e->bi = bi; e->pst = P->start; e->pen = P->end; e->pf = s.feat; e->pbin = s.bin; e->pml = s.missleft;
                e->pnb = e->off[s.feat + 1] - e->off[s.feat];
                e->pteam = NTH > 1 && P->end - P->start >= PART_TEAM_MIN;
                if (!e->pteam) { partition_serial(e); make_children(e, leaves); }
            }
            PROF_END(5)
        }
        if (e->stop) break;
        if (e->pteam) {
            partition_team(e);
            #pragma omp single
            make_children(e, leaves);
            if (e->stop) break;
        }
        step_team(e);
    }
    #pragma omp single
    {
        for (int k = 0; k < e->nl; k++) {
            if (!e->memerr) e->val[leaves[k].node] = lr * leaf_w(e, leaves[k].G, leaves[k].H);
            if (leaves[k].hist) { hist_free(e, leaves[k].hist); leaves[k].hist = NULL; }
        }
        if (e->memerr) {  /* hand back buffers held by a half-made split */
            if (e->bi >= 0 && e->small && e->small->hist) { hist_free(e, e->small->hist); e->small->hist = NULL; }
            if (e->bi >= 0 && e->large && e->large->hist) { hist_free(e, e->large->hist); e->large->hist = NULL; }
        }
    }
}

static inline int walk_bins(const Eng *e, int nd, const u8 *codes, Py_ssize_t n, Py_ssize_t r) {
    while (e->feat[nd] >= 0) {
        int f = e->feat[nd]; u8 c = codes[(size_t)f * n + r]; int nb = e->off[f + 1] - e->off[f];
        nd = (c == nb ? e->ml[nd] : c <= e->node_bin[nd]) ? e->left[nd] : e->right[nd];
    }
    return nd;
}

static double sigm(double z) { return z >= 0 ? 1.0 / (1.0 + exp(-z)) : exp(z) / (1.0 + exp(z)); }

/* gradients for one output k (softmax uses P, n*K probabilities) */
static void grads(int loss, int k, int K, Py_ssize_t n, const double *F, const double *y, const double *w, const double *P,
                  double delta, double *g, double *h) {
    for (Py_ssize_t i = 0; i < n; i++) {
        double gi, hi, f = F[i * K + k];
        switch (loss) {
        case 0: gi = f - y[i]; hi = 1.0; break;
        case 1: { double q = sigm(f); gi = q - y[i]; hi = q * (1 - q); if (hi < 1e-16) hi = 1e-16; } break;
        case 2: { double q = P[i * K + k]; gi = q - ((int)y[i] == k); hi = q * (1 - q); if (hi < 1e-16) hi = 1e-16; } break;
        case 3: { double mu = exp(f > 30 ? 30 : f); gi = mu - y[i]; hi = mu * exp(0.7); } break;  /* xgboost max_delta_step 0.7 */
        case 5: { double d = f - y[i]; gi = (d > 0) - (d < 0); hi = 1.0; } break;
        case 6: { double d = f - y[i], s = sqrt(1 + (d / delta) * (d / delta)); gi = d / s; hi = 1.0 / (s * s * s); } break;
        default: gi = 0; hi = 1; break;
        }
        double wi = w ? w[i] : 1.0; g[i] = gi * wi; h[i] = hi * wi;
    }
}

/* LambdaRank (NDCG) gradients, groups are consecutive rows of the given sizes. */
static void rank_grads(Py_ssize_t n, const double *F, const double *y, const int *grp, Py_ssize_t ng, double *g, double *h, Py_ssize_t *idx) {
    memset(g, 0, n * sizeof(double)); memset(h, 0, n * sizeof(double));
    Py_ssize_t s = 0;
    for (Py_ssize_t q = 0; q < ng; q++) {
        Py_ssize_t m = grp[q];
        if (s + m > n) m = n - s;
        /* rank by current score (insertion sort, groups are small) */
        for (Py_ssize_t i = 0; i < m; i++) idx[i] = s + i;
        for (Py_ssize_t i = 1; i < m; i++) { Py_ssize_t t = idx[i], j = i; while (j > 0 && F[idx[j - 1]] < F[t]) { idx[j] = idx[j - 1]; j--; } idx[j] = t; }
        /* ideal DCG */
        double idcg = 0; {
            double *lab = malloc(m * sizeof(double)); if (!lab) return;
            for (Py_ssize_t i = 0; i < m; i++) lab[i] = y[s + i];
            qsort(lab, m, sizeof(double), cmp_d);
            for (Py_ssize_t i = 0; i < m; i++) idcg += (pow(2.0, lab[m - 1 - i]) - 1) / log2(i + 2.0);
            free(lab);
        }
        if (idcg > 0) {
            for (Py_ssize_t a = 0; a < m; a++) for (Py_ssize_t b = 0; b < m; b++) {
                Py_ssize_t i = idx[a], j = idx[b];
                if (y[i] <= y[j]) continue;
                double dn = fabs((pow(2.0, y[i]) - pow(2.0, y[j])) * (1.0 / log2(a + 2.0) - 1.0 / log2(b + 2.0))) / idcg;
                double rho = sigm(-(F[i] - F[j]));
                g[i] -= rho * dn; g[j] += rho * dn;
                double hh = rho * (1 - rho) * dn; h[i] += hh; h[j] += hh;
            }
        }
        for (Py_ssize_t i = 0; i < m; i++) if (h[s + i] < 1e-16) h[s + i] = 1e-16;
        s += m;
    }
}

static double eval_sum(int loss, Py_ssize_t lo, Py_ssize_t hi, int K, const double *F, const double *y, const double *w, double delta, double *wsum) {
    double s = 0, ws = 0;
    for (Py_ssize_t i = lo; i < hi; i++) {
        double wi = w ? w[i] : 1.0, l = 0;
        switch (loss) {
        case 0: { double d = F[i] - y[i]; l = d * d; } break;
        case 1: { double f = F[i]; l = (f > 0 ? f + log1p(exp(-f)) : log1p(exp(f))) - y[i] * f; } break;
        case 2: { const double *r = F + i * K; double mx = r[0]; for (int k = 1; k < K; k++) if (r[k] > mx) mx = r[k];
                  double z = 0; for (int k = 0; k < K; k++) z += exp(r[k] - mx); l = log(z) + mx - r[(int)y[i]]; } break;
        case 3: { double f = F[i] > 30 ? 30 : F[i]; l = exp(f) - y[i] * f; } break;
        case 5: l = fabs(F[i] - y[i]); break;
        case 6: { double d = (F[i] - y[i]) / delta; l = delta * delta * (sqrt(1 + d * d) - 1); } break;
        default: l = 0;
        }
        s += wi * l; ws += wi;
    }
    *wsum = ws; return s;
}
static double eval_loss(int loss, Py_ssize_t n, int K, const double *F, const double *y, const double *w, double delta) {
    double ws, s = eval_sum(loss, 0, n, K, F, y, w, delta, &ws); return ws > 0 ? s / ws : 0;
}

/* Median of residuals (weighted) for absolute-error leaves. */
static double wmedian(double *v, double *wt, Py_ssize_t m) {
    if (m == 0) return 0;
    /* sort pairs by value: simple index sort */
    Py_ssize_t *ix = malloc(m * sizeof(Py_ssize_t)); if (!ix) return 0;
    for (Py_ssize_t i = 0; i < m; i++) ix[i] = i;
    /* shell sort on ix by v */
    for (Py_ssize_t gap = m / 2; gap > 0; gap /= 2) for (Py_ssize_t i = gap; i < m; i++) {
        Py_ssize_t t = ix[i], j = i; while (j >= gap && v[ix[j - gap]] > v[t]) { ix[j] = ix[j - gap]; j -= gap; } ix[j] = t; }
    double tot = 0; for (Py_ssize_t i = 0; i < m; i++) tot += wt[ix[i]];
    double acc = 0, r = v[ix[m - 1]];
    for (Py_ssize_t i = 0; i < m; i++) { acc += wt[ix[i]]; if (acc >= 0.5 * tot) { r = v[ix[i]]; break; } }
    free(ix); return r;
}

static PyObject *py_fit(PyObject *self, PyObject *args) {
    PyObject *co, *eo, *oo, *yo, *wo, *go, *bo, *vco, *vyo, *vwo;
    Py_ssize_t n, p, nv; int K, loss, rounds, max_depth, num_leaves, min_data, patience, track = 1; unsigned long long seed;
    double lr, mcw, lam, alpha, gamma, subsample, colsample, tol, delta;
    if (!PyArg_ParseTuple(args, "OnnOOOOOiiOidiididddddKOnOOiddi",
            &co, &n, &p, &eo, &oo, &yo, &wo, &go, &K, &loss, &bo, &rounds, &lr, &max_depth, &num_leaves, &mcw,
            &min_data, &lam, &alpha, &gamma, &subsample, &colsample, &seed, &vco, &nv, &vyo, &vwo, &patience, &tol, &delta, &track)) return NULL;
    if (K < 1 || (loss == 2 && K < 2)) { PyErr_SetString(PyExc_ValueError, "bad K"); return NULL; }
    int KT = loss == 2 ? K : 1;  /* trees per round */
    Py_buffer bc, be, bof, by, bw, bg, bb, bvc, bvy, bvw;
    bw.obj = bg.obj = bvc.obj = bvy.obj = bvw.obj = bb.obj = NULL;
    if (getbuf(co, &bc, n * p, "codes") < 0) return NULL;
    if (getbuf(oo, &bof, (p + 1) * (Py_ssize_t)sizeof(int), "offsets") < 0) { PyBuffer_Release(&bc); return NULL; }
    const int *off = bof.buf;
    int ok = getbuf(eo, &be, off[p] * (Py_ssize_t)sizeof(double), "edges") == 0;
    if (ok && getbuf(yo, &by, n * (Py_ssize_t)sizeof(double), "y") < 0) { ok = 0; PyBuffer_Release(&be); }
    if (!ok) { PyBuffer_Release(&bc); PyBuffer_Release(&bof); return NULL; }
    if (getbuf(bo, &bb, KT * (Py_ssize_t)sizeof(double), "base") < 0 || optbuf(wo, &bw, n * (Py_ssize_t)sizeof(double), "w") < 0 ||
        optbuf(go, &bg, 0, "group") < 0 || optbuf(vco, &bvc, nv * p, "vcodes") < 0 ||
        optbuf(vyo, &bvy, nv * (Py_ssize_t)sizeof(double), "vy") < 0 || optbuf(vwo, &bvw, nv * (Py_ssize_t)sizeof(double), "vw") < 0) {
        PyBuffer_Release(&bc); PyBuffer_Release(&bof); PyBuffer_Release(&be); PyBuffer_Release(&by);
        if (bb.obj) PyBuffer_Release(&bb); rel(&bw); rel(&bg); rel(&bvc); rel(&bvy); rel(&bvw); return NULL;
    }
    if (loss == 4 && !bg.obj) { PyErr_SetString(PyExc_ValueError, "lambdarank needs group sizes"); goto fail_early; }
    const double *y = by.buf, *w = bw.buf, *base = bb.buf, *vy = bvy.buf, *vw = bvw.buf; const int *grp = bg.buf;
    Py_ssize_t ng = bg.obj ? bg.len / (Py_ssize_t)sizeof(int) : 0;
    int has_val = bvc.obj != NULL && nv > 0;

    Eng e; memset(&e, 0, sizeof(e));
    e.codes = bc.buf; e.n = n; e.p = p; e.off = off; e.edges = be.buf;
    e.lam = lam; e.alpha = alpha; e.gamma = gamma; e.mcw = mcw; e.min_data = min_data < 1 ? 1 : min_data;
    e.max_depth = max_depth; e.num_leaves = num_leaves;
    int nbmax = 0; for (Py_ssize_t f = 0; f < p; f++) if (off[f + 1] - off[f] + 1 > nbmax) nbmax = off[f + 1] - off[f] + 1;
    e.nbmax = nbmax; e.hist_len = (int)(p * nbmax);
    int cap = num_leaves > 0 ? num_leaves : (max_depth >= 0 && max_depth < 20 ? (1 << max_depth) : (int)(n < (1 << 20) ? n : (1 << 20)));
    if (cap < 1) cap = 1;
    double *F = calloc((size_t)n * KT, sizeof(double)), *P = loss == 2 ? malloc((size_t)n * KT * sizeof(double)) : NULL;
    double *VF = has_val ? calloc((size_t)nv * KT, sizeof(double)) : NULL;
    double *tl = malloc((rounds + 1) * sizeof(double)), *vl = malloc((rounds + 1) * sizeof(double));
    int *tstart = malloc(((size_t)rounds * KT + 1) * sizeof(int));
    Leaf *leaves = malloc(cap * sizeof(Leaf));
    Py_ssize_t *idx = malloc(n * sizeof(Py_ssize_t)); double *tmpv = malloc(n * sizeof(double)), *tmpw = malloc(n * sizeof(double));
    e.rows = malloc(n * sizeof(Py_ssize_t)); e.g = malloc(n * sizeof(double)); e.h = malloc(n * sizeof(double));
    e.og = malloc(n * sizeof(double)); e.oh = malloc(n * sizeof(double));
    e.fmask = malloc(p); e.gain_imp = calloc(p, sizeof(double)); e.split_cnt = calloc(p, sizeof(int));
#ifdef _OPENMP
    e.nthr = omp_get_max_threads();
#else
    e.nthr = 1;
#endif
    if (n * p < 4 * HIST_TEAM_MIN) e.nthr = 1;  /* tiny data: threads cost more than they save */
    e.tbS = malloc(e.nthr * sizeof(Split)); e.tbG = malloc(e.nthr * sizeof(Split));
    e.flag = malloc(n); e.trow = malloc(n * sizeof(Py_ssize_t)); e.tg = malloc(n * sizeof(double)); e.th = malloc(n * sizeof(double));
    e.cntL = malloc(e.nthr * sizeof(Py_ssize_t)); e.psum = malloc(2 * e.nthr * sizeof(double));
    double *part = calloc(4 * 4 * e.nthr, sizeof(double));
    if (!F || (loss == 2 && !P) || (has_val && !VF) || !tl || !vl || !tstart || !leaves || !idx || !tmpv || !tmpw || !e.rows || !e.g || !e.h || !e.og || !e.oh ||
        !e.fmask || !e.gain_imp || !e.split_cnt || !e.tbS || !e.tbG || !e.flag || !e.trow || !e.tg || !e.th || !e.cntL || !e.psum || !part) { PyErr_NoMemory(); goto done; }
    for (Py_ssize_t i = 0; i < n; i++) for (int k = 0; k < KT; k++) F[i * KT + k] = base[k];
    if (has_val) for (Py_ssize_t i = 0; i < nv; i++) for (int k = 0; k < KT; k++) VF[i * KT + k] = base[k];

    unsigned long long rs = seed * 0x9E3779B97F4A7C15ULL + 0x632BE59BD9B4E019ULL; if (!rs) rs = 1;
    int done_rounds = 0, best_round = 0, nt = 0, memerr = 0, stop_all = 0; double best = INFINITY; int since = 0;
    Py_BEGIN_ALLOW_THREADS
    #pragma omp parallel num_threads(e.nthr)
    {
        const int nch = 4 * NTH;
        for (int it = 0; it < rounds; it++) {
            int c;
            if (loss == 2) {
                #pragma omp for schedule(static)
                for (c = 0; c < nch; c++) for (Py_ssize_t i = n * c / nch; i < n * (c + 1) / nch; i++) {
                    double *f = F + i * KT, *q = P + i * KT, mx = f[0], z = 0;
                    for (int k = 1; k < KT; k++) if (f[k] > mx) mx = f[k];
                    for (int k = 0; k < KT; k++) { q[k] = exp(f[k] - mx); z += q[k]; }
                    for (int k = 0; k < KT; k++) q[k] /= z;
                }
            }
            for (int k = 0; k < KT; k++) {
                if (loss == 4) {
                    #pragma omp single
                    rank_grads(n, F, y, grp, ng, e.g, e.h, idx);
                } else {
                    #pragma omp for schedule(static)
                    for (c = 0; c < nch; c++) {
                        Py_ssize_t lo = n * c / nch, hi = n * (c + 1) / nch;
                        grads(loss, k, KT, hi - lo, F + lo * KT, y + lo, w ? w + lo : NULL, P ? P + lo * KT : NULL, delta, e.g + lo, e.h + lo);
                    }
                }
                #pragma omp single
                {
                    /* row subsample (Bernoulli) and column subsample */
                    Py_ssize_t m = 0;
                    if (subsample < 1.0) { for (Py_ssize_t i = 0; i < n; i++) if (rng_unit(&rs) < subsample) e.rows[m++] = i; if (m == 0) e.rows[m++] = 0; }
                    else for (Py_ssize_t i = 0; i < n; i++) e.rows[m++] = i;
                    e.m = m;
                    if (colsample < 1.0) {
                        int want = (int)(colsample * p + 0.5); if (want < 1) want = 1;
                        memset(e.fmask, 0, p);
                        for (int cc = 0; cc < want; cc++) { int f; do f = (int)(rng_next(&rs) % (unsigned long long)p); while (e.fmask[f]); e.fmask[f] = 1; }
                    } else memset(e.fmask, 1, p);
                    tstart[nt] = (int)e.count;
                }
                grow_team(&e, lr, leaves);
                if (e.memerr) break;
                #pragma omp single
                {
                    if (loss == 5) {  /* absolute error: leaf value = median residual of its rows */
                        for (int L = 0; L < e.nl; L++) {
                            Py_ssize_t cnt = 0;
                            for (Py_ssize_t a = leaves[L].start; a < leaves[L].end; a++) { Py_ssize_t r = e.rows[a]; tmpv[cnt] = y[r] - F[r * KT + k]; tmpw[cnt] = w ? w[r] : 1.0; cnt++; }
                            e.val[leaves[L].node] = lr * wmedian(tmpv, tmpw, cnt);
                        }
                    }
                    nt++;
                }
                {   /* add the tree to the running predictions */
                    int L, nl = e.nl, root = e.root;
                    if (e.m == n) {
                        #pragma omp for schedule(dynamic)
                        for (L = 0; L < nl; L++) { double v = e.val[leaves[L].node]; for (Py_ssize_t a = leaves[L].start; a < leaves[L].end; a++) F[e.rows[a] * KT + k] += v; }
                    } else {
                        #pragma omp for schedule(static)
                        for (c = 0; c < nch; c++) for (Py_ssize_t i = n * c / nch; i < n * (c + 1) / nch; i++) F[i * KT + k] += e.val[walk_bins(&e, root, e.codes, n, i)];
                    }
                    if (has_val) {
                        #pragma omp for schedule(static)
                        for (c = 0; c < nch; c++) for (Py_ssize_t i = nv * c / nch; i < nv * (c + 1) / nch; i++) VF[i * KT + k] += e.val[walk_bins(&e, root, bvc.buf, nv, i)];
                    }
                }
            }
            if (e.memerr) break;
            if (track && loss != 4) {
                #pragma omp for schedule(static)
                for (c = 0; c < nch; c++) part[2 * c] = eval_sum(loss, n * c / nch, n * (c + 1) / nch, KT, F, y, w, delta, &part[2 * c + 1]);
            }
            if (has_val) {
                #pragma omp for schedule(static)
                for (c = 0; c < nch; c++) part[2 * nch + 2 * c] = eval_sum(loss == 4 ? 0 : loss, nv * c / nch, nv * (c + 1) / nch, KT, VF, vy, vw, delta, &part[2 * nch + 2 * c + 1]);
            }
            #pragma omp single
            {
                PROF_BEGIN
                done_rounds = it + 1;
                double s0 = 0, w0 = 0, s1 = 0, w1 = 0;
                for (int q = 0; q < nch; q++) { s0 += part[2 * q]; w0 += part[2 * q + 1]; s1 += part[2 * nch + 2 * q]; w1 += part[2 * nch + 2 * q + 1]; }
                tl[it] = track && loss != 4 && w0 > 0 ? s0 / w0 : 0.0;
                if (has_val) {
                    vl[it] = w1 > 0 ? s1 / w1 : 0.0;
                    if (vl[it] < best - tol) { best = vl[it]; best_round = it + 1; since = 0; }
                    else if (patience > 0 && ++since >= patience) stop_all = 1;
                } else { vl[it] = 0; best_round = it + 1; }
                PROF_END(4)
            }
            if (stop_all) break;
        }
    }
    memerr = e.memerr;
#ifdef VP_PROF
    fprintf(stderr, "grads %.3f hist+split %.3f update %.3f eval %.3f partition %.3f root %.3f s\n", prof_t[0], prof_t[1], prof_t[3], prof_t[4], prof_t[5], prof_t[6]);
    memset(prof_t, 0, sizeof prof_t);
#endif
    Py_END_ALLOW_THREADS
    PyObject *res = NULL;
    if (memerr) { PyErr_NoMemory(); goto done; }
    tstart[nt] = (int)e.count;
    {
        int keep = (has_val && patience > 0 ? best_round : done_rounds) * KT;
        if (keep > nt) keep = nt;
        Py_ssize_t nn = tstart[keep];
        res = Py_BuildValue("(y#y#y#y#y#y#y#y#y#y#y#ii)",
            (char *)e.feat, nn * (Py_ssize_t)sizeof(int), (char *)e.thr, nn * (Py_ssize_t)sizeof(double),
            (char *)e.left, nn * (Py_ssize_t)sizeof(int), (char *)e.right, nn * (Py_ssize_t)sizeof(int),
            (char *)e.ml, nn, (char *)e.val, nn * (Py_ssize_t)sizeof(double),
            (char *)tstart, (Py_ssize_t)(keep + 1) * (Py_ssize_t)sizeof(int),
            (char *)e.gain_imp, p * (Py_ssize_t)sizeof(double), (char *)e.split_cnt, p * (Py_ssize_t)sizeof(int),
            (char *)tl, (Py_ssize_t)done_rounds * (Py_ssize_t)sizeof(double), (char *)vl, (Py_ssize_t)done_rounds * (Py_ssize_t)sizeof(double),
            done_rounds, has_val && patience > 0 ? best_round : done_rounds);
    }
done:
    free(F); free(P); free(VF); free(tl); free(vl); free(tstart); free(leaves); free(idx); free(tmpv); free(tmpw);
    free(e.rows); free(e.g); free(e.h); free(e.og); free(e.oh); free(e.fmask); free(e.gain_imp); free(e.split_cnt); for (int i = 0; i < e.n_all; i++) free(e.all_hist[i]);
    free(e.all_hist); free(e.tbS); free(e.tbG); free(e.flag); free(e.trow); free(e.tg); free(e.th); free(e.cntL); free(e.psum); free(part); free(e.free_hist);
    free(e.feat); free(e.left); free(e.right); free(e.thr); free(e.val); free(e.ml); free(e.node_bin);
    PyBuffer_Release(&bc); PyBuffer_Release(&bof); PyBuffer_Release(&be); PyBuffer_Release(&by); PyBuffer_Release(&bb);
    rel(&bw); rel(&bg); rel(&bvc); rel(&bvy); rel(&bvw);
    return res;
fail_early:
    PyBuffer_Release(&bc); PyBuffer_Release(&bof); PyBuffer_Release(&be); PyBuffer_Release(&by); PyBuffer_Release(&bb);
    rel(&bw); rel(&bg); rel(&bvc); rel(&bvy); rel(&bvw);
    return NULL;
}

typedef struct { Py_buffer f, t, l, r, m, v, s; } TreeBufs;
static int tree_bufs(PyObject *const *o, TreeBufs *T, Py_ssize_t *nt) {
    Py_buffer *b[7] = {&T->f, &T->t, &T->l, &T->r, &T->m, &T->v, &T->s};
    for (int i = 0; i < 7; i++) if (PyObject_GetBuffer(o[i], b[i], PyBUF_C_CONTIGUOUS) < 0) { while (--i >= 0) PyBuffer_Release(b[i]); return -1; }
    *nt = T->s.len / (Py_ssize_t)sizeof(int) - 1;
    return 0;
}
static void tree_rel(TreeBufs *T) { Py_buffer *b[7] = {&T->f, &T->t, &T->l, &T->r, &T->m, &T->v, &T->s}; for (int i = 0; i < 7; i++) PyBuffer_Release(b[i]); }
static inline int walk_raw(const int *feat, const double *thr, const int *left, const int *right, const u8 *ml, int nd, const double *x) {
    while (feat[nd] >= 0) { double v = x[feat[nd]]; nd = (isnan(v) ? ml[nd] : v <= thr[nd]) ? left[nd] : right[nd]; }
    return nd;
}

static PyObject *py_predict(PyObject *self, PyObject *args) {
    PyObject *o[7], *xo; Py_ssize_t ntl, n, p; int K;
    if (!PyArg_ParseTuple(args, "OOOOOOOnOnni", &o[0], &o[1], &o[2], &o[3], &o[4], &o[5], &o[6], &ntl, &xo, &n, &p, &K)) return NULL;
    TreeBufs T; Py_ssize_t nt; if (tree_bufs(o, &T, &nt) < 0) return NULL;
    if (ntl >= 0 && ntl < nt) nt = ntl;
    Py_buffer bx; if (getbuf(xo, &bx, n * p * (Py_ssize_t)sizeof(double), "X") < 0) { tree_rel(&T); return NULL; }
    PyObject *out = PyBytes_FromStringAndSize(NULL, n * K * (Py_ssize_t)sizeof(double));
    if (out) {
        double *O = (double *)PyBytes_AS_STRING(out); const double *X = bx.buf;
        const int *feat = T.f.buf, *left = T.l.buf, *right = T.r.buf, *ts = T.s.buf; const double *thr = T.t.buf, *val = T.v.buf; const u8 *ml = T.m.buf;
        Py_BEGIN_ALLOW_THREADS
        Py_ssize_t i;
        #pragma omp parallel for if (n * nt > 20000)
        for (i = 0; i < n; i++) {
            double *oi = O + i * K; for (int k = 0; k < K; k++) oi[k] = 0;
            for (Py_ssize_t t = 0; t < nt; t++) oi[t % K] += val[walk_raw(feat, thr, left, right, ml, ts[t], X + i * p)];
        }
        Py_END_ALLOW_THREADS
    }
    PyBuffer_Release(&bx); tree_rel(&T);
    return out;
}

static PyObject *py_leaves(PyObject *self, PyObject *args) {
    PyObject *o[7], *xo; Py_ssize_t n, p;
    if (!PyArg_ParseTuple(args, "OOOOOOOOnn", &o[0], &o[1], &o[2], &o[3], &o[4], &o[5], &o[6], &xo, &n, &p)) return NULL;
    TreeBufs T; Py_ssize_t nt; if (tree_bufs(o, &T, &nt) < 0) return NULL;
    Py_buffer bx; if (getbuf(xo, &bx, n * p * (Py_ssize_t)sizeof(double), "X") < 0) { tree_rel(&T); return NULL; }
    PyObject *out = PyBytes_FromStringAndSize(NULL, n * nt * (Py_ssize_t)sizeof(int));
    if (out) {
        int *O = (int *)PyBytes_AS_STRING(out); const double *X = bx.buf;
        const int *feat = T.f.buf, *left = T.l.buf, *right = T.r.buf, *ts = T.s.buf; const double *thr = T.t.buf; const u8 *ml = T.m.buf;
        Py_BEGIN_ALLOW_THREADS
        for (Py_ssize_t i = 0; i < n; i++) for (Py_ssize_t t = 0; t < nt; t++)
            O[i * nt + t] = walk_raw(feat, thr, left, right, ml, ts[t], X + i * p) - ts[t];
        Py_END_ALLOW_THREADS
    }
    PyBuffer_Release(&bx); tree_rel(&T);
    return out;
}

static PyMethodDef methods[] = {
    {"bin", py_bin, METH_VARARGS, "Quantise features into histogram bins."},
    {"apply_bins", py_apply_bins, METH_VARARGS, "Bin new rows with existing edges."},
    {"fit", py_fit, METH_VARARGS, "Histogram gradient boosting."},
    {"predict", py_predict, METH_VARARGS, "Raw boosted scores."},
    {"leaves", py_leaves, METH_VARARGS, "Leaf index per tree."},
    {NULL, NULL, 0, NULL}
};
static struct PyModuleDef mod = {PyModuleDef_HEAD_INIT, "_vp_hgb", "Native histogram gradient boosting for vectorphile.", -1, methods};
PyMODINIT_FUNC PyInit__vp_hgb(void) { return PyModule_Create(&mod); }
