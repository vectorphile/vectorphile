/* vp_tree: native decision-tree engine for vectorphile (CART).
 *
 * build(X, y, w, n, p, n_out, task, criterion, max_depth, min_split, min_leaf, max_features, random_split, seed, min_impurity_decrease)
 *   X: n*p float64 row-major, y: n float64 (class index for classification), w: n float64 sample weights (or None)
 *   task 0 = classification (n_out = number of classes), 1 = regression (n_out = 1)
 *   criterion: 0 gini, 1 entropy (classification); 0 squared error, 2 Poisson half deviance, 3 absolute error (regression;
 *   friedman_mse picks the same splits as squared error). Absolute error leaves predict the weighted median.
 *   Rows with zero weight (not drawn by a bootstrap) are left out, as scikit-learn does.
 *   random_split: 0 best threshold (CART), 1 one random threshold per feature (Extra-Trees)
 * Returns (feature, threshold, left, right, value, impurity_gain, n_nodes) as bytes; value holds n_out float64 per node
 *   (class probabilities, or the mean). feature = -1 marks a leaf.
 * predict(tree_bytes..., X, n, p, n_out) -> bytes of n*n_out float64.
 * bootstrap(n, draws, seed[, base_w]) -> bytes of n float64: how often each row was drawn (times base_w).
 *
 * Every candidate feature is sorted once per node and swept left to right with running class weights (or sums), so a node
 * costs O(m log m * features) instead of the O(m^2 * features) of the pure-Python version.
 */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef struct { double v; Py_ssize_t i; } Pair;

/* Introsort on Pair.v with inlined comparisons: three-way partitioning (feature columns often hold many equal values),
 * insertion sort for short runs, heapsort if the recursion gets too deep. */
static void pair_insertion(Pair *a, Py_ssize_t n) {
    for (Py_ssize_t i = 1; i < n; i++) { Pair x = a[i]; Py_ssize_t j = i; while (j > 0 && a[j - 1].v > x.v) { a[j] = a[j - 1]; j--; } a[j] = x; }
}
static void pair_sift(Pair *a, Py_ssize_t root, Py_ssize_t n) {
    for (;;) {
        Py_ssize_t c = 2 * root + 1; if (c >= n) return;
        if (c + 1 < n && a[c + 1].v > a[c].v) c++;
        if (a[root].v >= a[c].v) return;
        Pair t = a[root]; a[root] = a[c]; a[c] = t; root = c;
    }
}
static void pair_heapsort(Pair *a, Py_ssize_t n) {
    for (Py_ssize_t i = n / 2 - 1; i >= 0; i--) pair_sift(a, i, n);
    for (Py_ssize_t e = n - 1; e > 0; e--) { Pair t = a[0]; a[0] = a[e]; a[e] = t; pair_sift(a, 0, e); }
}
static void pair_intro(Pair *a, Py_ssize_t n, int depth) {
    while (n > 16) {
        if (depth-- <= 0) { pair_heapsort(a, n); return; }
        Py_ssize_t mid = n / 2;
        double x = a[0].v, y = a[mid].v, z = a[n - 1].v;
        double pv = x < y ? (y < z ? y : (x < z ? z : x)) : (x < z ? x : (y < z ? z : y));
        Py_ssize_t lt = 0, i = 0, gt = n;
        while (i < gt) {
            double v = a[i].v;
            if (v < pv) { Pair t = a[lt]; a[lt] = a[i]; a[i] = t; lt++; i++; }
            else if (v > pv) { gt--; Pair t = a[gt]; a[gt] = a[i]; a[i] = t; }
            else i++;
        }
        if (lt < n - gt) { pair_intro(a, lt, depth); a += gt; n -= gt; }
        else { pair_intro(a + gt, n - gt, depth); n = lt; }
    }
    pair_insertion(a, n);
}
static void sort_pairs(Pair *a, Py_ssize_t n) {
    int d = 0; for (Py_ssize_t k = n; k > 1; k >>= 1) d++;
    pair_intro(a, n, 2 * d + 4);
}

/* xorshift64* random numbers, one stream per tree */
static unsigned long long rng_next(unsigned long long *s) { unsigned long long x = *s; x ^= x >> 12; x ^= x << 25; x ^= x >> 27; *s = x; return x * 2685821657736338717ULL; }
static double rng_unit(unsigned long long *s) { return (rng_next(s) >> 11) * (1.0 / 9007199254740992.0); }

typedef struct {
    const double *X, *y, *w; Py_ssize_t n, p; int n_out, task, crit, max_depth, min_split, random_split, max_feat;
    double min_leaf, min_gain; unsigned long long rng;
    /* growing output */
    int *feat; double *thr; int *left, *right; double *val, *gain; Py_ssize_t cap, count;
    Pair *pairs; int *feats; double *cl, *cr;
    /* absolute error: y ranks within the node, y and weights by rank, Fenwick trees, per-position deviations */
    Py_ssize_t *rank_of; double *ys, *wr, *bit_w, *bit_wy, *dev_l, *dev_r; Py_ssize_t bit_n;
} Tree;

static int grow(Tree *t) {
    if (t->count < t->cap) return 0;
    Py_ssize_t c = t->cap ? t->cap * 2 : 256;
    int *f = realloc(t->feat, c * sizeof(int)); if (!f) return -1; t->feat = f;
    double *th = realloc(t->thr, c * sizeof(double)); if (!th) return -1; t->thr = th;
    int *l = realloc(t->left, c * sizeof(int)); if (!l) return -1; t->left = l;
    int *r = realloc(t->right, c * sizeof(int)); if (!r) return -1; t->right = r;
    double *v = realloc(t->val, c * t->n_out * sizeof(double)); if (!v) return -1; t->val = v;
    double *g = realloc(t->gain, c * sizeof(double)); if (!g) return -1; t->gain = g;
    t->cap = c; return 0;
}

/* Impurity of a node from its class weights (classification) or weighted sums (regression: c[0]=sum w, c[1]=sum wy, c[2]=sum wy^2). */
static double impurity(const Tree *t, const double *c, double wsum) {
    if (wsum <= 0) return 0.0;
    if (t->task == 1 && t->crit == 2) {   /* Poisson half deviance; a side with zero mean is not a valid split */
        double m = c[1] / wsum;
        if (m <= 0) return 1e300;
        double v = (c[3] - c[1] * log(m)) / wsum; return v > 0 ? v : 0.0;
    }
    if (t->task == 1) { double m = c[1] / wsum; double v = c[2] / wsum - m * m; return v > 0 ? v : 0.0; }
    double s = 0.0;
    if (t->crit == 1) { for (int k = 0; k < t->n_out; k++) if (c[k] > 0) { double q = c[k] / wsum; s -= q * log(q); } return s; }
    for (int k = 0; k < t->n_out; k++) { double q = c[k] / wsum; s += q * q; }
    return 1.0 - s;
}
static int stat_len(const Tree *t) { return t->task == 1 ? 4 : t->n_out; }
static void add_stat(const Tree *t, double *c, Py_ssize_t i, double sign) {
    double w = t->w ? t->w[i] : 1.0, y = t->y[i];
    if (t->task == 1) { c[0] += sign * w; c[1] += sign * w * y; c[2] += sign * w * y * y; if (t->crit == 2 && y > 0) c[3] += sign * w * y * log(y); }
    else c[(int)y] += sign * w;
}

/* ---- absolute error: weighted sum of |y - median| from Fenwick trees indexed by the rank of y in the node */
static void bit_clear(Tree *t, Py_ssize_t m) { memset(t->bit_w, 0, (m + 1) * sizeof(double)); memset(t->bit_wy, 0, (m + 1) * sizeof(double)); t->bit_n = m; }
static void bit_add(Tree *t, Py_ssize_t r) {
    double w = t->wr[r], wy = w * t->ys[r];
    for (Py_ssize_t k = r + 1; k <= t->bit_n; k += k & -k) { t->bit_w[k] += w; t->bit_wy[k] += wy; }
}
/* deviation of the inserted rows, whose weights sum to W and weighted ys to S */
static double bit_dev(const Tree *t, double W, double S) {
    if (W <= 0) return 0.0;
    Py_ssize_t pos = 0, step = 1; double cw = 0, cwy = 0;
    while (step * 2 <= t->bit_n) step *= 2;
    for (; step; step >>= 1) {          /* largest prefix with weight < W/2 */
        Py_ssize_t nx = pos + step;
        if (nx <= t->bit_n && cw + t->bit_w[nx] < 0.5 * W) { pos = nx; cw += t->bit_w[nx]; cwy += t->bit_wy[nx]; }
    }
    /* rank `pos` (0-based) is the median: the first rank where the running weight reaches W/2 */
    double med = t->ys[pos < t->bit_n ? pos : t->bit_n - 1];
    double v = med * cw - cwy + (S - cwy) - med * (W - cw);
    return v > 0 ? v : 0.0;
}
static double weighted_median(const Tree *t, Py_ssize_t m, double W) {
    /* ys / wr are the node's y values sorted ascending with their weights (scikit-learn's WeightedMedianCalculator) */
    double c = 0;
    for (Py_ssize_t r = 0; r < m; r++) {
        c += t->wr[r];
        if (c >= 0.5 * W) {
            if (c == 0.5 * W && r + 1 < m) return 0.5 * (t->ys[r] + t->ys[r + 1]);
            return t->ys[r];
        }
    }
    return m ? t->ys[m - 1] : 0.0;
}

static Py_ssize_t build_node(Tree *t, Py_ssize_t *idx, Py_ssize_t m, int depth) {
    if (grow(t) < 0) return -1;
    Py_ssize_t me = t->count++;
    int L = stat_len(t);
    double *tot = calloc(L, sizeof(double)), wsum = 0.0;
    if (!tot) return -1;
    for (Py_ssize_t a = 0; a < m; a++) { add_stat(t, tot, idx[a], 1.0); wsum += t->w ? t->w[idx[a]] : 1.0; }
    /* leaf value */
    double *val = t->val + me * t->n_out;
    const int mae = t->task == 1 && t->crit == 3;
    double imp;
    if (mae) {   /* rank the node's rows by y once; every feature sweep reuses the ranks */
        Pair *pr = t->pairs;
        for (Py_ssize_t a = 0; a < m; a++) { pr[a].i = idx[a]; pr[a].v = t->y[idx[a]]; }
        sort_pairs(pr, m);
        for (Py_ssize_t r = 0; r < m; r++) { t->rank_of[pr[r].i] = r; t->ys[r] = pr[r].v; t->wr[r] = t->w ? t->w[pr[r].i] : 1.0; }
        val[0] = weighted_median(t, m, wsum);
        bit_clear(t, m);
        for (Py_ssize_t r = 0; r < m; r++) bit_add(t, r);
        imp = wsum > 0 ? bit_dev(t, wsum, tot[1]) / wsum : 0.0;
    } else {
        if (t->task == 1) val[0] = wsum > 0 ? tot[1] / wsum : 0.0;
        else for (int k = 0; k < t->n_out; k++) val[k] = wsum > 0 ? tot[k] / wsum : 0.0;
        imp = (t->task == 1 && t->crit == 2 && tot[1] <= 0) ? 0.0 : impurity(t, tot, wsum);   /* all-zero Poisson node is pure */
    }
    t->feat[me] = -1; t->thr[me] = 0; t->left[me] = t->right[me] = -1; t->gain[me] = 0;
    if (m < t->min_split || (t->max_depth >= 0 && depth >= t->max_depth) || imp <= 1e-12) { free(tot); return me; }

    /* pick candidate features (partial Fisher-Yates) */
    int nf = t->max_feat;
    for (int j = 0; j < t->p; j++) t->feats[j] = j;
    for (int j = 0; j < nf; j++) { int r = j + (int)(rng_next(&t->rng) % (unsigned long long)(t->p - j)); int tmp = t->feats[j]; t->feats[j] = t->feats[r]; t->feats[r] = tmp; }

    int best_f = -1; double best_thr = 0, best_score = imp * wsum, *cl = t->cl, *cr = t->cr;
    for (int jj = 0; jj < nf; jj++) {
        int f = t->feats[jj];
        Pair *pr = t->pairs;
        if (t->random_split && !mae) {   /* Extra-Trees: one uniform threshold between the min and max, no sort needed */
            const double *X = t->X; const Py_ssize_t P = t->p;
            double lo = X[idx[0] * P + f], hi = lo;
            for (Py_ssize_t a = 1; a < m; a++) { double v = X[idx[a] * P + f]; if (v < lo) lo = v; if (v > hi) hi = v; }
            if (lo == hi) continue;
            double th = lo + rng_unit(&t->rng) * (hi - lo);
            if (th >= hi) th = lo;   /* keep the right side non-empty */
            memset(cl, 0, L * sizeof(double)); double wl = 0; Py_ssize_t nl = 0;
            for (Py_ssize_t a = 0; a < m; a++) if (X[idx[a] * P + f] <= th) { add_stat(t, cl, idx[a], 1.0); wl += t->w ? t->w[idx[a]] : 1.0; nl++; }
            if (nl < t->min_leaf || m - nl < t->min_leaf) continue;
            for (int k = 0; k < L; k++) cr[k] = tot[k] - cl[k];
            double sc = wl * impurity(t, cl, wl) + (wsum - wl) * impurity(t, cr, wsum - wl);
            if (sc < best_score) { best_score = sc; best_f = f; best_thr = th; }
            continue;
        }
        for (Py_ssize_t a = 0; a < m; a++) { pr[a].i = idx[a]; pr[a].v = t->X[idx[a] * t->p + f]; }
        sort_pairs(pr, m);
        if (pr[0].v == pr[m - 1].v) continue;
        if (mae) {
            double th = 0; Py_ssize_t lim = m - 1;
            if (t->random_split) {
                th = pr[0].v + rng_unit(&t->rng) * (pr[m - 1].v - pr[0].v);
                Py_ssize_t nl = 0; while (nl < m && pr[nl].v <= th) nl++;
                if (nl < t->min_leaf || m - nl < t->min_leaf || nl == 0 || nl == m) continue;
            }
            /* forward sweep: deviation of the first a+1 rows; backward: of the rows after a */
            bit_clear(t, m); double W = 0, S = 0;
            for (Py_ssize_t a = 0; a < lim; a++) {
                Py_ssize_t r = t->rank_of[pr[a].i]; bit_add(t, r); W += t->wr[r]; S += t->wr[r] * t->ys[r];
                t->dev_l[a] = bit_dev(t, W, S);
            }
            bit_clear(t, m); W = 0; S = 0;
            for (Py_ssize_t a = m - 1; a >= 1; a--) {
                Py_ssize_t r = t->rank_of[pr[a].i]; bit_add(t, r); W += t->wr[r]; S += t->wr[r] * t->ys[r];
                t->dev_r[a - 1] = bit_dev(t, W, S);
            }
            for (Py_ssize_t a = 0; a < lim; a++) {
                if (pr[a].v == pr[a + 1].v) continue;
                Py_ssize_t nl = a + 1;
                if (t->random_split) { if (!(pr[a].v <= th && pr[a + 1].v > th)) continue; }
                else if (nl < t->min_leaf || m - nl < t->min_leaf) continue;
                double sc = t->dev_l[a] + t->dev_r[a];
                if (sc < best_score - 1e-12) { best_score = sc; best_f = f; best_thr = t->random_split ? th : 0.5 * (pr[a].v + pr[a + 1].v); }
            }
            continue;
        }
        memset(cl, 0, L * sizeof(double)); double wl = 0;
        for (Py_ssize_t a = 0; a < m - 1; a++) {
            add_stat(t, cl, pr[a].i, 1.0); wl += t->w ? t->w[pr[a].i] : 1.0;
            if (pr[a].v == pr[a + 1].v) continue;
            Py_ssize_t nl = a + 1;
            if (nl < t->min_leaf || m - nl < t->min_leaf) continue;
            for (int k = 0; k < L; k++) cr[k] = tot[k] - cl[k];
            double s = wl * impurity(t, cl, wl) + (wsum - wl) * impurity(t, cr, wsum - wl);
            if (s < best_score - 1e-12) { best_score = s; best_f = f; best_thr = 0.5 * (pr[a].v + pr[a + 1].v); }
        }
    }
    free(tot);
    double gain = imp * wsum - best_score;
    if (best_f < 0 || gain < t->min_gain * wsum) return me;
    /* partition idx in place */
    Py_ssize_t lo = 0, hi = m - 1;
    while (lo <= hi) { if (t->X[idx[lo] * t->p + best_f] <= best_thr) lo++; else { Py_ssize_t tmp = idx[lo]; idx[lo] = idx[hi]; idx[hi] = tmp; hi--; } }
    if (lo == 0 || lo == m) return me;
    t->feat[me] = best_f; t->thr[me] = best_thr; t->gain[me] = gain;
    Py_ssize_t l = build_node(t, idx, lo, depth + 1); if (l < 0) return -1;
    Py_ssize_t r = build_node(t, idx + lo, m - lo, depth + 1); if (r < 0) return -1;
    t->left[me] = (int)l; t->right[me] = (int)r;
    return me;
}

static int get_buf(PyObject *o, Py_buffer *b, Py_ssize_t need, const char *what) {
    if (PyObject_GetBuffer(o, b, PyBUF_C_CONTIGUOUS) < 0) return -1;
    if (b->len < need * (Py_ssize_t)sizeof(double)) { PyBuffer_Release(b); PyErr_Format(PyExc_ValueError, "%s buffer too small", what); return -1; }
    return 0;
}

static PyObject *py_build(PyObject *self, PyObject *args) {
    PyObject *xo, *yo, *wo; Py_ssize_t n, p; int n_out, task, crit, max_depth, min_split, max_feat, random_split; double min_leaf, min_gain; unsigned long long seed;
    if (!PyArg_ParseTuple(args, "OOOnniiiiidiiKd", &xo, &yo, &wo, &n, &p, &n_out, &task, &crit, &max_depth, &min_split, &min_leaf, &max_feat, &random_split, &seed, &min_gain)) return NULL;
    if (n <= 0 || p <= 0 || n_out <= 0) { PyErr_SetString(PyExc_ValueError, "empty data"); return NULL; }
    Py_buffer bx, by, bw; int has_w = wo != Py_None;
    if (get_buf(xo, &bx, n * p, "X") < 0) return NULL;
    if (get_buf(yo, &by, n, "y") < 0) { PyBuffer_Release(&bx); return NULL; }
    if (has_w && get_buf(wo, &bw, n, "w") < 0) { PyBuffer_Release(&bx); PyBuffer_Release(&by); return NULL; }
    Tree t; memset(&t, 0, sizeof t);
    t.X = bx.buf; t.y = by.buf; t.w = has_w ? bw.buf : NULL; t.n = n; t.p = p; t.n_out = n_out; t.task = task; t.crit = crit;
    t.max_depth = max_depth; t.min_split = min_split < 2 ? 2 : min_split; t.min_leaf = min_leaf < 1 ? 1 : min_leaf; t.min_gain = min_gain;
    t.max_feat = max_feat < 1 || max_feat > p ? (int)p : max_feat; t.random_split = random_split; t.rng = seed ? seed : 0x9E3779B97F4A7C15ULL;
    if (task == 0) for (Py_ssize_t i = 0; i < n; i++) { double c = t.y[i]; if (c < 0 || c >= n_out || c != floor(c)) { PyErr_SetString(PyExc_ValueError, "class labels must be 0..n_classes-1"); goto fail; } }
    if (task == 1 && crit == 2) for (Py_ssize_t i = 0; i < n; i++) if (t.y[i] < 0) { PyErr_SetString(PyExc_ValueError, "Some value(s) of y are negative which is not allowed for Poisson regression."); goto fail; }
    Py_ssize_t *idx = malloc(n * sizeof(Py_ssize_t)); t.pairs = malloc(n * sizeof(Pair)); t.feats = malloc(p * sizeof(int));
    int L = task == 1 ? 4 : n_out; t.cl = malloc(L * sizeof(double)); t.cr = malloc(L * sizeof(double));
    if (!idx || !t.pairs || !t.feats || !t.cl || !t.cr) { free(idx); PyErr_NoMemory(); goto fail; }
    if (task == 1 && crit == 3) {
        t.rank_of = malloc(n * sizeof(Py_ssize_t)); t.ys = malloc(n * sizeof(double)); t.wr = malloc(n * sizeof(double));
        t.bit_w = malloc((n + 1) * sizeof(double)); t.bit_wy = malloc((n + 1) * sizeof(double));
        t.dev_l = malloc(n * sizeof(double)); t.dev_r = malloc(n * sizeof(double));
        if (!t.rank_of || !t.ys || !t.wr || !t.bit_w || !t.bit_wy || !t.dev_l || !t.dev_r) { free(idx); PyErr_NoMemory(); goto fail; }
    }
    Py_ssize_t m0 = 0;
    for (Py_ssize_t i = 0; i < n; i++) if (!t.w || t.w[i] != 0.0) idx[m0++] = i;   /* zero-weight rows take no part */
    if (m0 == 0) { free(idx); PyErr_SetString(PyExc_ValueError, "every sample weight is zero"); goto fail; }
    Py_ssize_t ok;
    Py_BEGIN_ALLOW_THREADS
    ok = build_node(&t, idx, m0, 0);
    Py_END_ALLOW_THREADS
    free(idx);
    if (ok < 0) { PyErr_NoMemory(); goto fail; }
    PyObject *res = Py_BuildValue("(y#y#y#y#y#y#n)", (char *)t.feat, t.count * (Py_ssize_t)sizeof(int), (char *)t.thr, t.count * (Py_ssize_t)sizeof(double),
                                  (char *)t.left, t.count * (Py_ssize_t)sizeof(int), (char *)t.right, t.count * (Py_ssize_t)sizeof(int),
                                  (char *)t.val, t.count * n_out * (Py_ssize_t)sizeof(double), (char *)t.gain, t.count * (Py_ssize_t)sizeof(double), t.count);
    free(t.feat); free(t.thr); free(t.left); free(t.right); free(t.val); free(t.gain); free(t.pairs); free(t.feats); free(t.cl); free(t.cr); free(t.rank_of); free(t.ys); free(t.wr); free(t.bit_w); free(t.bit_wy); free(t.dev_l); free(t.dev_r);
    PyBuffer_Release(&bx); PyBuffer_Release(&by); if (has_w) PyBuffer_Release(&bw);
    return res;
fail:
    free(t.feat); free(t.thr); free(t.left); free(t.right); free(t.val); free(t.gain); free(t.pairs); free(t.feats); free(t.cl); free(t.cr); free(t.rank_of); free(t.ys); free(t.wr); free(t.bit_w); free(t.bit_wy); free(t.dev_l); free(t.dev_r);
    PyBuffer_Release(&bx); PyBuffer_Release(&by); if (has_w) PyBuffer_Release(&bw);
    return NULL;
}

/* predict(feat, thr, left, right, val, X, n, p, n_out) -> n*n_out float64 */
static PyObject *py_predict(PyObject *self, PyObject *args) {
    PyObject *fo, *to, *lo, *ro, *vo, *xo; Py_ssize_t n, p; int n_out;
    if (!PyArg_ParseTuple(args, "OOOOOOnni", &fo, &to, &lo, &ro, &vo, &xo, &n, &p, &n_out)) return NULL;
    Py_buffer bf, bt, bl, br, bv, bx;
    if (PyObject_GetBuffer(fo, &bf, PyBUF_SIMPLE) < 0) return NULL;
    if (PyObject_GetBuffer(to, &bt, PyBUF_SIMPLE) < 0) { PyBuffer_Release(&bf); return NULL; }
    if (PyObject_GetBuffer(lo, &bl, PyBUF_SIMPLE) < 0) { PyBuffer_Release(&bf); PyBuffer_Release(&bt); return NULL; }
    if (PyObject_GetBuffer(ro, &br, PyBUF_SIMPLE) < 0) { PyBuffer_Release(&bf); PyBuffer_Release(&bt); PyBuffer_Release(&bl); return NULL; }
    if (PyObject_GetBuffer(vo, &bv, PyBUF_SIMPLE) < 0) { PyBuffer_Release(&bf); PyBuffer_Release(&bt); PyBuffer_Release(&bl); PyBuffer_Release(&br); return NULL; }
    if (get_buf(xo, &bx, n * p, "X") < 0) { PyBuffer_Release(&bf); PyBuffer_Release(&bt); PyBuffer_Release(&bl); PyBuffer_Release(&br); PyBuffer_Release(&bv); return NULL; }
    PyObject *out = PyBytes_FromStringAndSize(NULL, n * n_out * (Py_ssize_t)sizeof(double));
    if (out) {
        const int *F = bf.buf, *Lc = bl.buf, *R = br.buf; const double *T = bt.buf, *V = bv.buf, *X = bx.buf; double *o = (double *)PyBytes_AS_STRING(out);
        Py_ssize_t nodes = bf.len / (Py_ssize_t)sizeof(int);
        Py_BEGIN_ALLOW_THREADS
        for (Py_ssize_t i = 0; i < n; i++) {
            Py_ssize_t k = 0;
            while (k >= 0 && k < nodes && F[k] >= 0) k = X[i * p + F[k]] <= T[k] ? Lc[k] : R[k];
            memcpy(o + i * n_out, V + k * n_out, n_out * sizeof(double));
        }
        Py_END_ALLOW_THREADS
    }
    PyBuffer_Release(&bf); PyBuffer_Release(&bt); PyBuffer_Release(&bl); PyBuffer_Release(&br); PyBuffer_Release(&bv); PyBuffer_Release(&bx);
    return out;
}

/* bootstrap(n, draws, seed[, base_w]) -> n float64 counts of how often each row was drawn with replacement (times base_w) */
static PyObject *py_bootstrap(PyObject *self, PyObject *args) {
    Py_ssize_t n, draws; unsigned long long seed; PyObject *wo = Py_None;
    if (!PyArg_ParseTuple(args, "nnK|O", &n, &draws, &seed, &wo)) return NULL;
    if (n <= 0) { PyErr_SetString(PyExc_ValueError, "n must be positive"); return NULL; }
    Py_buffer bw; int has_w = wo != Py_None;
    if (has_w && get_buf(wo, &bw, n, "base_w") < 0) return NULL;
    PyObject *out = PyBytes_FromStringAndSize(NULL, n * (Py_ssize_t)sizeof(double));
    if (out) {
        double *c = (double *)PyBytes_AS_STRING(out); const double *bwp = has_w ? bw.buf : NULL;
        unsigned long long s = seed ? seed : 0x9E3779B97F4A7C15ULL;
        Py_BEGIN_ALLOW_THREADS
        memset(c, 0, n * sizeof(double));
        for (Py_ssize_t k = 0; k < draws; k++) { Py_ssize_t i = (Py_ssize_t)(rng_unit(&s) * (double)n); if (i >= n) i = n - 1; c[i] += 1.0; }
        if (bwp) for (Py_ssize_t i = 0; i < n; i++) c[i] *= bwp[i];
        Py_END_ALLOW_THREADS
    }
    if (has_w) PyBuffer_Release(&bw);
    return out;
}

static PyMethodDef methods[] = {
    {"build", py_build, METH_VARARGS, "Grow a CART tree; returns flat node arrays as bytes."},
    {"bootstrap", py_bootstrap, METH_VARARGS, "Bootstrap draw counts per row."},
    {"predict", py_predict, METH_VARARGS, "Route rows through a grown tree."},
    {NULL, NULL, 0, NULL}
};
static struct PyModuleDef mod = {PyModuleDef_HEAD_INIT, "_vp_tree", "Native decision trees for vectorphile.", -1, methods};
PyMODINIT_FUNC PyInit__vp_tree(void) { return PyModule_Create(&mod); }
