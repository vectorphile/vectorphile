/* vp_kern: native neighbour search, kernel matrices and dense SPD linear algebra for vectorphile.
 *
 * knn(T, nt, Q, nq, p, k, metric, mink_p, self_skip) -> (dist f64[nq*k], idx i32[nq*k])
 *   Brute-force k nearest training rows for every query, nearest first; ties go to the lower training index (as a stable
 *   sort would). metric: 0 euclidean, 1 manhattan, 2 minkowski(mink_p), 3 chebyshev, 4 cosine distance.
 *   self_skip: queries are the training rows themselves and row i must not return itself.
 * radius(T, nt, Q, nq, p, r, metric, mink_p, self_skip) -> (count i32[nq], idx i32[sum], dist f64[sum]) sorted by distance.
 * kernel(A, na, B, nb, p, kind, a, b, c) -> f64[na*nb]
 *   kind 0 RBF exp(-d^2/2) on pre-scaled inputs; 1 Matern(nu = a in {0.5, 1.5, 2.5, inf}); 2 dot product + a^2;
 *   6 sigmoid tanh(a x.y + b); 7 laplacian exp(-a |x - y|_1); 8 cosine similarity;
 *   3 rational quadratic (1 + d^2 / (2 a))^-a; 4 exp-sine-squared exp(-2 sin^2(pi d / a) / b^2); 5 polynomial (a x.y + b)^c.
 * cholesky(A, n) -> L f64[n*n] (lower, row-major) or raises ValueError if A is not positive definite.
 * trsolve(L, n, B, m, trans) -> X f64[n*m]: solves L X = B (trans 0) or L^T X = B (trans 1).
 * laplace(K, y, n, max_iter, tol) -> (f, pi, sqrtW, L, log_marginal_likelihood, iterations)
 *   Mode of the Laplace approximation for binary GP classification with the logistic likelihood, y in {0, 1}
 *   (Rasmussen & Williams, Algorithm 3.1). L is the Cholesky factor of B = I + W^1/2 K W^1/2.
 */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__AVX2__)
#include <immintrin.h>
#if defined(__FMA__) || defined(_MSC_VER)
#define VP_MADD(a, b, c) _mm256_fmadd_pd(a, b, c)
#else
#define VP_MADD(a, b, c) _mm256_add_pd(_mm256_mul_pd(a, b), c)
#endif
static inline double hsum4(__m256d v) {
    __m128d l = _mm_add_pd(_mm256_castpd256_pd128(v), _mm256_extractf128_pd(v, 1));
    return _mm_cvtsd_f64(_mm_add_sd(l, _mm_unpackhi_pd(l, l)));
}
/* [sum(a), sum(b), sum(c), sum(d)] */
static inline __m256d hsum4x4(__m256d a, __m256d b, __m256d c, __m256d d) {
    const __m256d ab = _mm256_hadd_pd(a, b), cd = _mm256_hadd_pd(c, d);
    return _mm256_add_pd(_mm256_permute2f128_pd(ab, cd, 0x20), _mm256_permute2f128_pd(ab, cd, 0x31));
}
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static int getbuf(PyObject *o, Py_buffer *b, Py_ssize_t need, const char *what) {
    if (PyObject_GetBuffer(o, b, PyBUF_C_CONTIGUOUS) < 0) return -1;
    if (b->len < need) { PyBuffer_Release(b); PyErr_Format(PyExc_ValueError, "%s buffer too small", what); return -1; }
    return 0;
}

/* ------------------------------------------------------------------ distances */
static inline double dist(const double *a, const double *b, Py_ssize_t p, int metric, double mp, double na, double nb) {
    double s = 0;
    switch (metric) {
    case 0: for (Py_ssize_t j = 0; j < p; j++) { double d = a[j] - b[j]; s += d * d; } return s;   /* squared; sqrt later */
    case 1: for (Py_ssize_t j = 0; j < p; j++) s += fabs(a[j] - b[j]); return s;
    case 2: for (Py_ssize_t j = 0; j < p; j++) s += pow(fabs(a[j] - b[j]), mp); return s;           /* ^(1/p) later */
    case 3: for (Py_ssize_t j = 0; j < p; j++) { double d = fabs(a[j] - b[j]); if (d > s) s = d; } return s;
    case 4: { for (Py_ssize_t j = 0; j < p; j++) s += a[j] * b[j];
              double den = na * nb; return den > 0 ? 1.0 - s / den : 1.0; }
    }
    return 0;
}
static inline double finish(double d, int metric, double mp) {
    if (metric == 0) return sqrt(d > 0 ? d : 0);
    if (metric == 2) return pow(d, 1.0 / mp);
    return d;
}
static double *norms(const double *X, Py_ssize_t n, Py_ssize_t p) {
    double *o = malloc((n ? n : 1) * sizeof(double)); if (!o) return NULL;
    for (Py_ssize_t i = 0; i < n; i++) { double s = 0; for (Py_ssize_t j = 0; j < p; j++) s += X[i * p + j] * X[i * p + j]; o[i] = sqrt(s); }
    return o;
}

/* max-heap of (distance, index); "larger" = farther, or equally far with a larger index */
static inline int worse(double da, int ia, double db, int ib) { return da > db || (da == db && ia > ib); }
static void heap_push(double *hd, int *hi, int *sz, int k, double d, int i) {
    if (*sz < k) {
        int c = (*sz)++; hd[c] = d; hi[c] = i;
        while (c > 0) { int par = (c - 1) / 2; if (!worse(hd[c], hi[c], hd[par], hi[par])) break;
            double td = hd[c]; hd[c] = hd[par]; hd[par] = td; int ti = hi[c]; hi[c] = hi[par]; hi[par] = ti; c = par; }
    } else if (worse(hd[0], hi[0], d, i)) {
        hd[0] = d; hi[0] = i; int c = 0;
        for (;;) {
            int l = 2 * c + 1, r = l + 1, m = c;
            if (l < k && worse(hd[l], hi[l], hd[m], hi[m])) m = l;
            if (r < k && worse(hd[r], hi[r], hd[m], hi[m])) m = r;
            if (m == c) break;
            double td = hd[c]; hd[c] = hd[m]; hd[m] = td; int ti = hi[c]; hi[c] = hi[m]; hi[m] = ti; c = m;
        }
    }
}

/* Euclidean k-NN by blocked dot products: T is transposed once (p x nt) so the inner loop runs over contiguous training
 * rows and vectorises; each block of QB queries x CH training rows gets squared distances |q|^2 + |t|^2 - 2 q.t (the
 * float64 formulation scikit-learn's brute force uses). */
#define QB 4
#define CH 512
static void knn_euclid_blocked(const double *T, Py_ssize_t nt, const double *Q, Py_ssize_t nq, Py_ssize_t p, int k, int skip,
                               double *D, int *I, const double *Tt, const double *tn) {
    Py_ssize_t qb, nblk = (nq + QB - 1) / QB;
    #pragma omp parallel for schedule(dynamic, 4) if (nq * nt * p > 200000)
    for (qb = 0; qb < nblk; qb++) {
        double dots[QB][CH]; int sz[QB]; double qn[QB];
        Py_ssize_t q0 = qb * QB, qn_ = nq - q0 < QB ? nq - q0 : QB;
        for (int a = 0; a < qn_; a++) {
            const double *x = Q + (q0 + a) * p; double s = 0; for (Py_ssize_t j = 0; j < p; j++) s += x[j] * x[j];
            qn[a] = s; sz[a] = 0;
        }
        for (Py_ssize_t c0 = 0; c0 < nt; c0 += CH) {
            Py_ssize_t cn = nt - c0 < CH ? nt - c0 : CH;
            for (int a = 0; a < qn_; a++) memset(dots[a], 0, cn * sizeof(double));
            for (Py_ssize_t j = 0; j < p; j++) {
                const double *tr = Tt + j * nt + c0;
                for (int a = 0; a < qn_; a++) {
                    const double qv = Q[(q0 + a) * p + j]; double *da = dots[a];
                    for (Py_ssize_t c = 0; c < cn; c++) da[c] += qv * tr[c];
                }
            }
            for (int a = 0; a < qn_; a++) {
                double *hd = D + (q0 + a) * k; int *hi = I + (q0 + a) * k;
                for (Py_ssize_t c = 0; c < cn; c++) {
                    Py_ssize_t t = c0 + c;
                    if (skip && t == q0 + a) continue;
                    double d = qn[a] + tn[t] - 2.0 * dots[a][c];
                    if (d < 0) d = 0;
                    if (sz[a] < k || worse(hd[0], hi[0], d, (int)t)) heap_push(hd, hi, &sz[a], k, d, (int)t);
                }
            }
        }
    }
}
static void heap_sort_finish(double *hd, int *hi, int sz, int metric, double mp) {
    for (int end = sz - 1; end > 0; end--) {
        double td = hd[0]; hd[0] = hd[end]; hd[end] = td; int ti = hi[0]; hi[0] = hi[end]; hi[end] = ti;
        int c = 0;
        for (;;) {
            int l = 2 * c + 1, r = l + 1, m = c;
            if (l < end && worse(hd[l], hi[l], hd[m], hi[m])) m = l;
            if (r < end && worse(hd[r], hi[r], hd[m], hi[m])) m = r;
            if (m == c) break;
            double t2 = hd[c]; hd[c] = hd[m]; hd[m] = t2; int i2 = hi[c]; hi[c] = hi[m]; hi[m] = i2; c = m;
        }
    }
    for (int j = 0; j < sz; j++) hd[j] = finish(hd[j], metric, mp);
}

static PyObject *py_knn(PyObject *self, PyObject *args) {
    PyObject *to, *qo; Py_ssize_t nt, nq, p; int k, metric, skip; double mp;
    if (!PyArg_ParseTuple(args, "OnOnniidi", &to, &nt, &qo, &nq, &p, &k, &metric, &mp, &skip)) return NULL;
    if (k < 1 || k > nt - (skip ? 1 : 0)) { PyErr_Format(PyExc_ValueError, "n_neighbors=%d must be in [1, %zd]", k, nt - (skip ? 1 : 0)); return NULL; }
    Py_buffer bt, bq;
    if (getbuf(to, &bt, nt * p * (Py_ssize_t)sizeof(double), "train") < 0) return NULL;
    if (getbuf(qo, &bq, nq * p * (Py_ssize_t)sizeof(double), "query") < 0) { PyBuffer_Release(&bt); return NULL; }
    PyObject *od = PyBytes_FromStringAndSize(NULL, nq * k * (Py_ssize_t)sizeof(double));
    PyObject *oi = PyBytes_FromStringAndSize(NULL, nq * k * (Py_ssize_t)sizeof(int));
    double *nT = NULL, *nQ = NULL; int err = 0;
    if (od && oi) {
        const double *T = bt.buf, *Q = bq.buf; double *D = (double *)PyBytes_AS_STRING(od); int *I = (int *)PyBytes_AS_STRING(oi);
        Py_BEGIN_ALLOW_THREADS
        if (metric == 4) { nT = norms(T, nt, p); nQ = norms(Q, nq, p); if (!nT || !nQ) err = 1; }
        if (!err && metric == 0 && p >= 8) {   /* blocked path */
            double *Tt = malloc((size_t)nt * p * sizeof(double)), *tn = malloc(nt * sizeof(double));
            if (!Tt || !tn) err = 1;
            else {
                for (Py_ssize_t t = 0; t < nt; t++) { double s = 0; for (Py_ssize_t j = 0; j < p; j++) { double v = T[t * p + j]; Tt[j * nt + t] = v; s += v * v; } tn[t] = s; }
                knn_euclid_blocked(T, nt, Q, nq, p, k, skip, D, I, Tt, tn);
                Py_ssize_t q;
                #pragma omp parallel for schedule(static) if (nq > 2000)
                for (q = 0; q < nq; q++) heap_sort_finish(D + q * k, I + q * k, k, 0, 2.0);
            }
            free(Tt); free(tn);
        } else if (!err) {
            Py_ssize_t q;
            #pragma omp parallel for schedule(dynamic, 16) if (nq * nt * p > 200000)
            for (q = 0; q < nq; q++) {
                double *hd = D + q * k; int *hi = I + q * k, sz = 0;
                const double *x = Q + q * p;
                for (Py_ssize_t t = 0; t < nt; t++) {
                    if (skip && t == q) continue;
                    double d = dist(x, T + t * p, p, metric, mp, nQ ? nQ[q] : 0, nT ? nT[t] : 0);
                    if (sz < k || worse(hd[0], hi[0], d, (int)t)) heap_push(hd, hi, &sz, k, d, (int)t);
                }
                /* heap -> ascending order (heapsort) */
                for (int end = sz - 1; end > 0; end--) {
                    double td = hd[0]; hd[0] = hd[end]; hd[end] = td; int ti = hi[0]; hi[0] = hi[end]; hi[end] = ti;
                    int c = 0;
                    for (;;) {
                        int l = 2 * c + 1, r = l + 1, m = c;
                        if (l < end && worse(hd[l], hi[l], hd[m], hi[m])) m = l;
                        if (r < end && worse(hd[r], hi[r], hd[m], hi[m])) m = r;
                        if (m == c) break;
                        double t2 = hd[c]; hd[c] = hd[m]; hd[m] = t2; int i2 = hi[c]; hi[c] = hi[m]; hi[m] = i2; c = m;
                    }
                }
                for (int j = 0; j < k; j++) hd[j] = finish(hd[j], metric, mp);
            }
        }
        Py_END_ALLOW_THREADS
    }
    free(nT); free(nQ); PyBuffer_Release(&bt); PyBuffer_Release(&bq);
    if (!od || !oi || err) { Py_XDECREF(od); Py_XDECREF(oi); return err ? PyErr_NoMemory() : NULL; }
    return Py_BuildValue("(NN)", od, oi);
}

static int cmp_pair(const void *a, const void *b) {
    const double *x = a, *y = b;
    if (x[0] != y[0]) return x[0] < y[0] ? -1 : 1;
    return x[1] < y[1] ? -1 : (x[1] > y[1]);
}

static PyObject *py_radius(PyObject *self, PyObject *args) {
    PyObject *to, *qo; Py_ssize_t nt, nq, p; int metric, skip; double r, mp;
    if (!PyArg_ParseTuple(args, "OnOnndidi", &to, &nt, &qo, &nq, &p, &r, &metric, &mp, &skip)) return NULL;
    Py_buffer bt, bq;
    if (getbuf(to, &bt, nt * p * (Py_ssize_t)sizeof(double), "train") < 0) return NULL;
    if (getbuf(qo, &bq, nq * p * (Py_ssize_t)sizeof(double), "query") < 0) { PyBuffer_Release(&bt); return NULL; }
    /* compare in the metric's internal scale */
    double rr = metric == 0 ? r * r : (metric == 2 ? pow(r, mp) : r);
    const double *T = bt.buf, *Q = bq.buf;
    int *cnt = calloc(nq ? nq : 1, sizeof(int)); double **lists = calloc(nq ? nq : 1, sizeof(double *));
    double *nT = NULL, *nQ = NULL; int err = !cnt || !lists;
    Py_BEGIN_ALLOW_THREADS
    if (!err && metric == 4) { nT = norms(T, nt, p); nQ = norms(Q, nq, p); if (!nT || !nQ) err = 1; }
    if (!err) {
        Py_ssize_t q;
        #pragma omp parallel for schedule(dynamic, 16) if (nq * nt * p > 200000)
        for (q = 0; q < nq; q++) {
            int cap = 16, c = 0; double *L = malloc(cap * 2 * sizeof(double));
            const double *x = Q + q * p;
            for (Py_ssize_t t = 0; t < nt && L; t++) {
                if (skip && t == q) continue;
                double d = dist(x, T + t * p, p, metric, mp, nQ ? nQ[q] : 0, nT ? nT[t] : 0);
                if (d <= rr) {
                    if (c == cap) { double *N = realloc(L, cap * 4 * sizeof(double)); if (!N) { free(L); L = NULL; break; } L = N; cap *= 2; }
                    L[2 * c] = d; L[2 * c + 1] = (double)t; c++;
                }
            }
            if (L) qsort(L, c, 2 * sizeof(double), cmp_pair);
            lists[q] = L; cnt[q] = L ? c : -1;
        }
        for (Py_ssize_t q2 = 0; q2 < nq; q2++) if (cnt[q2] < 0) err = 1;
    }
    Py_END_ALLOW_THREADS
    PyObject *res = NULL;
    if (!err) {
        Py_ssize_t tot = 0; for (Py_ssize_t q = 0; q < nq; q++) tot += cnt[q];
        PyObject *oc = PyBytes_FromStringAndSize((char *)cnt, nq * (Py_ssize_t)sizeof(int));
        PyObject *oi = PyBytes_FromStringAndSize(NULL, tot * (Py_ssize_t)sizeof(int));
        PyObject *od = PyBytes_FromStringAndSize(NULL, tot * (Py_ssize_t)sizeof(double));
        if (oc && oi && od) {
            int *I = (int *)PyBytes_AS_STRING(oi); double *D = (double *)PyBytes_AS_STRING(od); Py_ssize_t o = 0;
            for (Py_ssize_t q = 0; q < nq; q++) for (int j = 0; j < cnt[q]; j++, o++) { D[o] = finish(lists[q][2 * j], metric, mp); I[o] = (int)lists[q][2 * j + 1]; }
            res = Py_BuildValue("(NNN)", oc, oi, od);
        } else { Py_XDECREF(oc); Py_XDECREF(oi); Py_XDECREF(od); }
    } else PyErr_NoMemory();
    if (lists) for (Py_ssize_t q = 0; q < nq; q++) free(lists[q]);
    free(lists); free(cnt); free(nT); free(nQ); PyBuffer_Release(&bt); PyBuffer_Release(&bq);
    return res;
}

/* ------------------------------------------------------------------ kernels */
static PyObject *py_kernel(PyObject *self, PyObject *args) {
    PyObject *ao, *bo; Py_ssize_t na, nb, p; int kind; double ka, kb, kc;
    if (!PyArg_ParseTuple(args, "OnOnnid" "dd", &ao, &na, &bo, &nb, &p, &kind, &ka, &kb, &kc)) return NULL;
    Py_buffer ba, bb;
    if (getbuf(ao, &ba, na * p * (Py_ssize_t)sizeof(double), "A") < 0) return NULL;
    if (getbuf(bo, &bb, nb * p * (Py_ssize_t)sizeof(double), "B") < 0) { PyBuffer_Release(&ba); return NULL; }
    PyObject *out = PyBytes_FromStringAndSize(NULL, na * nb * (Py_ssize_t)sizeof(double));
    if (out) {
        const double *A = ba.buf, *B = bb.buf; double *K = (double *)PyBytes_AS_STRING(out);
        Py_BEGIN_ALLOW_THREADS
        Py_ssize_t i;
        #pragma omp parallel for schedule(static) if (na * nb * p > 200000)
        for (i = 0; i < na; i++) {
            const double *x = A + i * p;
            for (Py_ssize_t j = 0; j < nb; j++) {
                const double *z = B + j * p; double v;
                if (kind == 2 || kind == 5 || kind == 6) {
                    double s = 0; for (Py_ssize_t t = 0; t < p; t++) s += x[t] * z[t];
                    v = kind == 2 ? s + ka * ka : kind == 5 ? pow(ka * s + kb, kc) : tanh(ka * s + kb);
                } else if (kind == 7) {
                    double s = 0; for (Py_ssize_t t = 0; t < p; t++) s += fabs(x[t] - z[t]);
                    v = exp(-ka * s);
                } else if (kind == 8) {
                    double s = 0, nx = 0, nz = 0; for (Py_ssize_t t = 0; t < p; t++) { s += x[t] * z[t]; nx += x[t] * x[t]; nz += z[t] * z[t]; }
                    v = (nx > 0 && nz > 0) ? s / (sqrt(nx) * sqrt(nz)) : 0;
                } else {
                    double d2 = 0; for (Py_ssize_t t = 0; t < p; t++) { double d = x[t] - z[t]; d2 += d * d; }
                    switch (kind) {
                    case 0: v = exp(-0.5 * d2); break;
                    case 1: { double d = sqrt(d2);
                        if (ka == 0.5) v = exp(-d);
                        else if (ka == 1.5) { double s3 = sqrt(3.0) * d; v = (1 + s3) * exp(-s3); }
                        else if (ka == 2.5) { double s5 = sqrt(5.0) * d; v = (1 + s5 + s5 * s5 / 3.0) * exp(-s5); }
                        else v = exp(-0.5 * d2); } break;
                    case 3: v = pow(1 + d2 / (2 * ka), -ka); break;
                    case 4: { double s = sin(M_PI * sqrt(d2) / ka); v = exp(-2 * s * s / (kb * kb)); } break;
                    default: v = 0;
                    }
                }
                K[i * nb + j] = v;
            }
        }
        Py_END_ALLOW_THREADS
    }
    PyBuffer_Release(&ba); PyBuffer_Release(&bb);
    return out;
}

/* ------------------------------------------------------------------ dense SPD linear algebra */
/* Dot product of two contiguous rows (explicit SIMD: /fp:precise forbids the compiler from vectorising a reduction). */
static inline double ddot(const double *a, const double *b, Py_ssize_t n) {
    Py_ssize_t t = 0; double s = 0;
#if defined(__AVX2__)
    __m256d s0 = _mm256_setzero_pd(), s1 = s0, s2 = s0, s3 = s0;
    for (; t + 16 <= n; t += 16) {
        s0 = VP_MADD(_mm256_loadu_pd(a + t), _mm256_loadu_pd(b + t), s0);
        s1 = VP_MADD(_mm256_loadu_pd(a + t + 4), _mm256_loadu_pd(b + t + 4), s1);
        s2 = VP_MADD(_mm256_loadu_pd(a + t + 8), _mm256_loadu_pd(b + t + 8), s2);
        s3 = VP_MADD(_mm256_loadu_pd(a + t + 12), _mm256_loadu_pd(b + t + 12), s3);
    }
    for (; t + 4 <= n; t += 4) s0 = VP_MADD(_mm256_loadu_pd(a + t), _mm256_loadu_pd(b + t), s0);
    s = hsum4(_mm256_add_pd(_mm256_add_pd(s0, s1), _mm256_add_pd(s2, s3)));
#endif
    for (; t < n; t++) s += a[t] * b[t];
    return s;
}

/* Cholesky block size: the width of the panels that are factored before the rest of the matrix is updated. */
#define VP_CHOL_NB 64
#define VP_CHOL_JB 48   /* rows of the panel kept in the L1 cache during the update */
#define VP_CHOL_IB 24   /* rows updated per task */

/* Rows [i0, i1) of the trailing matrix: C[i][j] -= P[i] . P[j] for ke <= j <= i, where P = L[:, k:ke]. Entries just above
 * the diagonal may be touched (own rows only); they are cleared at the end of the factorisation. */
static void chol_update_rows(double *L, Py_ssize_t n, Py_ssize_t k, Py_ssize_t ke, Py_ssize_t i0, Py_ssize_t i1) {
    const Py_ssize_t w = ke - k;
    for (Py_ssize_t jb = ke; jb < i1; jb += VP_CHOL_JB) {
        const Py_ssize_t jt = jb + VP_CHOL_JB < i1 ? jb + VP_CHOL_JB : i1;
        Py_ssize_t i = i0;
#if defined(__AVX2__)
        for (; i + 3 <= i1; i += 3) {
            const Py_ssize_t je = jt < i + 3 ? jt : i + 3;
            const double *a0 = L + i * n + k, *a1 = a0 + n, *a2 = a1 + n;
            double *c0 = L + i * n, *c1 = c0 + n, *c2 = c1 + n;
            Py_ssize_t j = jb;
            for (; j + 4 <= je; j += 4) {
                const double *b0 = L + j * n + k, *b1 = b0 + n, *b2 = b1 + n, *b3 = b2 + n;
                __m256d z = _mm256_setzero_pd();
                __m256d s00 = z, s01 = z, s02 = z, s03 = z, s10 = z, s11 = z, s12 = z, s13 = z, s20 = z, s21 = z, s22 = z, s23 = z;
                Py_ssize_t t = 0;
                for (; t + 4 <= w; t += 4) {
                    const __m256d x0 = _mm256_loadu_pd(a0 + t), x1 = _mm256_loadu_pd(a1 + t), x2 = _mm256_loadu_pd(a2 + t);
                    __m256d y = _mm256_loadu_pd(b0 + t);
                    s00 = VP_MADD(x0, y, s00); s10 = VP_MADD(x1, y, s10); s20 = VP_MADD(x2, y, s20);
                    y = _mm256_loadu_pd(b1 + t);
                    s01 = VP_MADD(x0, y, s01); s11 = VP_MADD(x1, y, s11); s21 = VP_MADD(x2, y, s21);
                    y = _mm256_loadu_pd(b2 + t);
                    s02 = VP_MADD(x0, y, s02); s12 = VP_MADD(x1, y, s12); s22 = VP_MADD(x2, y, s22);
                    y = _mm256_loadu_pd(b3 + t);
                    s03 = VP_MADD(x0, y, s03); s13 = VP_MADD(x1, y, s13); s23 = VP_MADD(x2, y, s23);
                }
                /* w is VP_CHOL_NB here (a multiple of 4): only the last panel is narrower, and nothing follows it */
                _mm256_storeu_pd(c0 + j, _mm256_sub_pd(_mm256_loadu_pd(c0 + j), hsum4x4(s00, s01, s02, s03)));
                _mm256_storeu_pd(c1 + j, _mm256_sub_pd(_mm256_loadu_pd(c1 + j), hsum4x4(s10, s11, s12, s13)));
                _mm256_storeu_pd(c2 + j, _mm256_sub_pd(_mm256_loadu_pd(c2 + j), hsum4x4(s20, s21, s22, s23)));
            }
            for (; j < je; j++) {
                const double *bj = L + j * n + k;
                c0[j] -= ddot(a0, bj, w); c1[j] -= ddot(a1, bj, w); c2[j] -= ddot(a2, bj, w);
            }
        }
#endif
        for (; i < i1; i++) {
            const Py_ssize_t je = jt < i + 1 ? jt : i + 1;
            for (Py_ssize_t j = jb; j < je; j++) L[i * n + j] -= ddot(L + i * n + k, L + j * n + k, w);
        }
    }
}

/* In-place lower Cholesky of the row-major n*n matrix L (upper triangle ignored). Returns 0, or the failing pivot + 1.
 * Blocked and right-looking. Threads meet twice per block of 64 columns, not twice per column: meeting at every column
 * made a 200 x 200 matrix take seconds whenever other programs were using the processor. */
static Py_ssize_t chol_inplace(double *L, Py_ssize_t n) {
    for (Py_ssize_t k = 0; k < n; k += VP_CHOL_NB) {
        const Py_ssize_t ke = k + VP_CHOL_NB < n ? k + VP_CHOL_NB : n, rest = n - ke;
        for (Py_ssize_t i = k; i < ke; i++) {
            double *li = L + i * n;
            for (Py_ssize_t j = k; j < i; j++) li[j] = (li[j] - ddot(li + k, L + j * n + k, j - k)) / L[j * n + j];
            const double s = li[i] - ddot(li + k, li + k, i - k);
            if (!(s > 0)) return i + 1;
            li[i] = sqrt(s);
        }
        if (!rest) break;
        const Py_ssize_t tasks = (rest + VP_CHOL_IB - 1) / VP_CHOL_IB;
        #pragma omp parallel if (rest >= 384)
        {
            Py_ssize_t b;
            #pragma omp for schedule(static)
            for (b = 0; b < tasks; b++) {
                const Py_ssize_t i0 = ke + b * VP_CHOL_IB, i1 = i0 + VP_CHOL_IB < n ? i0 + VP_CHOL_IB : n;
                for (Py_ssize_t i = i0; i < i1; i++) {
                    double *li = L + i * n;
                    for (Py_ssize_t j = k; j < ke; j++) li[j] = (li[j] - ddot(li + k, L + j * n + k, j - k)) / L[j * n + j];
                }
            }
            #pragma omp for schedule(dynamic, 1)
            for (b = 0; b < tasks; b++) {
                const Py_ssize_t i0 = ke + b * VP_CHOL_IB, i1 = i0 + VP_CHOL_IB < n ? i0 + VP_CHOL_IB : n;
                chol_update_rows(L, n, k, ke, i0, i1);
            }
        }
    }
    for (Py_ssize_t i = 0; i < n; i++) for (Py_ssize_t j = i + 1; j < n; j++) L[i * n + j] = 0.0;
    return 0;
}
/* Solve L X = B (trans 0) or L^T X = B (trans 1) in place in B (n*m row-major). Columns are independent, so B is cut
 * into blocks of up to 64 contiguous columns, one block per task: each step updates a short contiguous row segment
 * (vectorised, cache-resident) instead of striding down a column. */
#define VP_TRS_CW 64
static void trsolve_inplace(const double *L, Py_ssize_t n, double *B, Py_ssize_t m, int trans) {
    const Py_ssize_t nb = (m + VP_TRS_CW - 1) / VP_TRS_CW;
    Py_ssize_t blk;
    if (m == 1) {   /* one right-hand side: walk L along its rows in both directions */
        if (!trans) for (Py_ssize_t i = 0; i < n; i++) B[i] = (B[i] - ddot(L + i * n, B, i)) / L[i * n + i];
        else for (Py_ssize_t i = n - 1; i >= 0; i--) {
            const double *li = L + i * n, x = B[i] / li[i];
            B[i] = x;
            for (Py_ssize_t t = 0; t < i; t++) B[t] -= x * li[t];
        }
        return;
    }
    #pragma omp parallel for schedule(dynamic, 1) if (nb > 1 && n * n * m > 400000)
    for (blk = 0; blk < nb; blk++) {
        const Py_ssize_t c0 = blk * VP_TRS_CW, w = (c0 + VP_TRS_CW < m ? c0 + VP_TRS_CW : m) - c0;
        double acc[VP_TRS_CW];
        if (!trans) {
            for (Py_ssize_t i = 0; i < n; i++) {
                double *bi = B + i * m + c0; const double *li = L + i * n;
                for (Py_ssize_t c = 0; c < w; c++) acc[c] = bi[c];
                for (Py_ssize_t t = 0; t < i; t++) {
                    const double l = li[t];
                    if (l == 0.0) continue;
                    const double *bt = B + t * m + c0;
                    for (Py_ssize_t c = 0; c < w; c++) acc[c] -= l * bt[c];
                }
                const double d = li[i];
                for (Py_ssize_t c = 0; c < w; c++) bi[c] = acc[c] / d;
            }
        } else {
            for (Py_ssize_t i = n - 1; i >= 0; i--) {
                double *bi = B + i * m + c0;
                for (Py_ssize_t c = 0; c < w; c++) acc[c] = bi[c];
                for (Py_ssize_t t = i + 1; t < n; t++) {
                    const double l = L[t * n + i];
                    if (l == 0.0) continue;
                    const double *bt = B + t * m + c0;
                    for (Py_ssize_t c = 0; c < w; c++) acc[c] -= l * bt[c];
                }
                const double d = L[i * n + i];
                for (Py_ssize_t c = 0; c < w; c++) bi[c] = acc[c] / d;
            }
        }
    }
}

static PyObject *py_cholesky(PyObject *self, PyObject *args) {
    PyObject *ao; Py_ssize_t n;
    if (!PyArg_ParseTuple(args, "On", &ao, &n)) return NULL;
    Py_buffer ba; if (getbuf(ao, &ba, n * n * (Py_ssize_t)sizeof(double), "A") < 0) return NULL;
    PyObject *out = PyBytes_FromStringAndSize(ba.buf, n * n * (Py_ssize_t)sizeof(double));
    PyBuffer_Release(&ba);
    if (!out) return NULL;
    Py_ssize_t fail;
    double *L = (double *)PyBytes_AS_STRING(out);
    Py_BEGIN_ALLOW_THREADS
    fail = chol_inplace(L, n);
    Py_END_ALLOW_THREADS
    if (fail) { Py_DECREF(out); PyErr_Format(PyExc_ValueError, "matrix is not positive definite (pivot %zd); increase alpha / the noise level", fail); return NULL; }
    return out;
}

static PyObject *py_trsolve(PyObject *self, PyObject *args) {
    PyObject *lo, *bo; Py_ssize_t n, m; int trans;
    if (!PyArg_ParseTuple(args, "OnOni", &lo, &n, &bo, &m, &trans)) return NULL;
    Py_buffer bl, bb;
    if (getbuf(lo, &bl, n * n * (Py_ssize_t)sizeof(double), "L") < 0) return NULL;
    if (getbuf(bo, &bb, n * m * (Py_ssize_t)sizeof(double), "B") < 0) { PyBuffer_Release(&bl); return NULL; }
    PyObject *out = PyBytes_FromStringAndSize(bb.buf, n * m * (Py_ssize_t)sizeof(double));
    if (out) {
        double *X = (double *)PyBytes_AS_STRING(out); const double *L = bl.buf;
        Py_BEGIN_ALLOW_THREADS
        trsolve_inplace(L, n, X, m, trans);
        Py_END_ALLOW_THREADS
    }
    PyBuffer_Release(&bl); PyBuffer_Release(&bb);
    return out;
}

static double sigm(double z) { return z >= 0 ? 1.0 / (1.0 + exp(-z)) : exp(z) / (1.0 + exp(z)); }

static PyObject *py_laplace(PyObject *self, PyObject *args) {
    PyObject *ko, *yo; Py_ssize_t n; int max_iter; double tol;
    if (!PyArg_ParseTuple(args, "OOnid", &ko, &yo, &n, &max_iter, &tol)) return NULL;
    Py_buffer bk, by;
    if (getbuf(ko, &bk, n * n * (Py_ssize_t)sizeof(double), "K") < 0) return NULL;
    if (getbuf(yo, &by, n * (Py_ssize_t)sizeof(double), "y") < 0) { PyBuffer_Release(&bk); return NULL; }
    const double *K = bk.buf, *y = by.buf;
    double *f = calloc(n, sizeof(double)), *pi = malloc(n * sizeof(double)), *sw = malloc(n * sizeof(double));
    double *L = malloc((size_t)n * n * sizeof(double)), *b = malloc(n * sizeof(double)), *a = malloc(n * sizeof(double));
    double *v = malloc(n * sizeof(double));
    PyObject *res = NULL; int it = 0; double lml = -INFINITY; Py_ssize_t fail = 0;
    if (!f || !pi || !sw || !L || !b || !a || !v) { PyErr_NoMemory(); goto out; }
    Py_BEGIN_ALLOW_THREADS
    for (it = 0; it < max_iter; it++) {
        for (Py_ssize_t i = 0; i < n; i++) { pi[i] = sigm(f[i]); double w = pi[i] * (1 - pi[i]); sw[i] = sqrt(w); }
        /* B = I + W^1/2 K W^1/2 */
        for (Py_ssize_t i = 0; i < n; i++) for (Py_ssize_t j = 0; j < n; j++) L[i * n + j] = sw[i] * K[i * n + j] * sw[j] + (i == j);
        if ((fail = chol_inplace(L, n))) break;
        /* b = W f + (y - pi);  a = b - W^1/2 L^T \ (L \ (W^1/2 K b)) */
        for (Py_ssize_t i = 0; i < n; i++) b[i] = sw[i] * sw[i] * f[i] + (y[i] - pi[i]);
        for (Py_ssize_t i = 0; i < n; i++) { double s = 0; const double *ki = K + i * n; s = ddot(ki, b, n); v[i] = sw[i] * s; }
        trsolve_inplace(L, n, v, 1, 0); trsolve_inplace(L, n, v, 1, 1);
        for (Py_ssize_t i = 0; i < n; i++) a[i] = b[i] - sw[i] * v[i];
        /* f = K a; objective -0.5 a^T f + sum log p(y|f) */
        double obj = 0;
        for (Py_ssize_t i = 0; i < n; i++) { double s = 0; const double *ki = K + i * n; s = ddot(ki, a, n); f[i] = s; }
        for (Py_ssize_t i = 0; i < n; i++) {
            double z = (2 * y[i] - 1) * f[i];
            obj += -0.5 * a[i] * f[i] - (z > 0 ? log1p(exp(-z)) : -z + log1p(exp(z)));
        }
        double logdet = 0; for (Py_ssize_t i = 0; i < n; i++) logdet += log(L[i * n + i]);
        double new_lml = obj - logdet;
        if (new_lml - lml < tol) { lml = new_lml; it++; break; }
        lml = new_lml;
    }
    /* final W, B and its factor at the mode */
    if (!fail) {
        for (Py_ssize_t i = 0; i < n; i++) { pi[i] = sigm(f[i]); sw[i] = sqrt(pi[i] * (1 - pi[i])); }
        for (Py_ssize_t i = 0; i < n; i++) for (Py_ssize_t j = 0; j < n; j++) L[i * n + j] = sw[i] * K[i * n + j] * sw[j] + (i == j);
        fail = chol_inplace(L, n);
    }
    Py_END_ALLOW_THREADS
    if (fail) { PyErr_SetString(PyExc_ValueError, "Laplace approximation failed: kernel matrix is not positive semi-definite"); goto out; }
    res = Py_BuildValue("(y#y#y#y#di)", (char *)f, n * (Py_ssize_t)sizeof(double), (char *)pi, n * (Py_ssize_t)sizeof(double),
                        (char *)sw, n * (Py_ssize_t)sizeof(double), (char *)L, n * n * (Py_ssize_t)sizeof(double), lml, it);
out:
    free(f); free(pi); free(sw); free(L); free(b); free(a); free(v);
    PyBuffer_Release(&bk); PyBuffer_Release(&by);
    return res;
}

/* ------------------------------------------------------------------ small dense helpers (all return new bytes) */
/* ewise(A, B, len, op, s): op 0 A+B, 1 A*B, 2 A*s, 3 A + s*I (A is n*n, len = n), 4 A + diag(B) (len = n), 5 A + s,
 * 6 (A - B) * s */
static PyObject *py_ewise(PyObject *self, PyObject *args) {
    PyObject *ao, *bo; Py_ssize_t len; int op; double sc;
    if (!PyArg_ParseTuple(args, "OOnid", &ao, &bo, &len, &op, &sc)) return NULL;
    Py_ssize_t na = (op == 3 || op == 4) ? len * len : len;
    Py_buffer ba, bb; bb.obj = NULL;
    if (getbuf(ao, &ba, na * (Py_ssize_t)sizeof(double), "A") < 0) return NULL;
    if ((op == 0 || op == 1 || op == 4 || op == 6 || op == 7) && getbuf(bo, &bb, len * (Py_ssize_t)sizeof(double), "B") < 0) { PyBuffer_Release(&ba); return NULL; }
    PyObject *out = PyBytes_FromStringAndSize(ba.buf, na * (Py_ssize_t)sizeof(double));
    if (out) {
        double *o = (double *)PyBytes_AS_STRING(out); const double *b = bb.obj ? bb.buf : NULL;
        switch (op) {
        case 0: for (Py_ssize_t i = 0; i < len; i++) o[i] += b[i]; break;
        case 1: for (Py_ssize_t i = 0; i < len; i++) o[i] *= b[i]; break;
        case 2: for (Py_ssize_t i = 0; i < len; i++) o[i] *= sc; break;
        case 3: for (Py_ssize_t i = 0; i < len; i++) o[i * len + i] += sc; break;
        case 4: for (Py_ssize_t i = 0; i < len; i++) o[i * len + i] += b[i]; break;
        case 5: for (Py_ssize_t i = 0; i < len; i++) o[i] += sc; break;
        case 6: for (Py_ssize_t i = 0; i < len; i++) o[i] = (o[i] - b[i]) * sc; break;
        case 7: for (Py_ssize_t i = 0; i < len; i++) { double v = 1.0 - o[i] * b[i]; o[i] = v > 0 ? v : 0; } break;   /* hinge margin max(0, 1 - a b) */
        case 8: for (Py_ssize_t i = 0; i < len; i++) o[i] = o[i] > sc ? o[i] : sc; break;                          /* max(a, s) */
        }
    }
    PyBuffer_Release(&ba); if (bb.obj) PyBuffer_Release(&bb);
    return out;
}
/* matvec(A, m, n, x) -> A x  (A m*n row-major) */
static PyObject *py_matvec(PyObject *self, PyObject *args) {
    PyObject *ao, *xo; Py_ssize_t m, n;
    if (!PyArg_ParseTuple(args, "OnnO", &ao, &m, &n, &xo)) return NULL;
    Py_buffer ba, bx;
    if (getbuf(ao, &ba, m * n * (Py_ssize_t)sizeof(double), "A") < 0) return NULL;
    if (getbuf(xo, &bx, n * (Py_ssize_t)sizeof(double), "x") < 0) { PyBuffer_Release(&ba); return NULL; }
    PyObject *out = PyBytes_FromStringAndSize(NULL, m * (Py_ssize_t)sizeof(double));
    if (out) {
        const double *A = ba.buf, *x = bx.buf; double *o = (double *)PyBytes_AS_STRING(out);
        Py_BEGIN_ALLOW_THREADS
        Py_ssize_t i;
        #pragma omp parallel for schedule(static) if (m * n > 500000)
        for (i = 0; i < m; i++) { double s = 0; const double *ai = A + i * n; for (Py_ssize_t j = 0; j < n; j++) s += ai[j] * x[j]; o[i] = s; }
        Py_END_ALLOW_THREADS
    }
    PyBuffer_Release(&ba); PyBuffer_Release(&bx);
    return out;
}
/* transpose(A, m, n, rowscale or None) -> (A^T) n*m, each row i of the result multiplied by rowscale[i] */
static PyObject *py_transpose(PyObject *self, PyObject *args) {
    PyObject *ao, *so; Py_ssize_t m, n;
    if (!PyArg_ParseTuple(args, "OnnO", &ao, &m, &n, &so)) return NULL;
    Py_buffer ba, bs; bs.obj = NULL;
    if (getbuf(ao, &ba, m * n * (Py_ssize_t)sizeof(double), "A") < 0) return NULL;
    if (so != Py_None && getbuf(so, &bs, n * (Py_ssize_t)sizeof(double), "scale") < 0) { PyBuffer_Release(&ba); return NULL; }
    PyObject *out = PyBytes_FromStringAndSize(NULL, m * n * (Py_ssize_t)sizeof(double));
    if (out) {
        const double *A = ba.buf, *sc = bs.obj ? bs.buf : NULL; double *o = (double *)PyBytes_AS_STRING(out);
        for (Py_ssize_t i = 0; i < m; i++) for (Py_ssize_t j = 0; j < n; j++) o[j * m + i] = sc ? A[i * n + j] * sc[j] : A[i * n + j];
    }
    PyBuffer_Release(&ba); if (bs.obj) PyBuffer_Release(&bs);
    return out;
}
/* colsumsq(V, n, m) -> m sums of squares down each column of the n*m matrix */
static PyObject *py_colsumsq(PyObject *self, PyObject *args) {
    PyObject *vo; Py_ssize_t n, m;
    if (!PyArg_ParseTuple(args, "Onn", &vo, &n, &m)) return NULL;
    Py_buffer bv; if (getbuf(vo, &bv, n * m * (Py_ssize_t)sizeof(double), "V") < 0) return NULL;
    PyObject *out = PyBytes_FromStringAndSize(NULL, m * (Py_ssize_t)sizeof(double));
    if (out) {
        const double *V = bv.buf; double *o = (double *)PyBytes_AS_STRING(out);
        for (Py_ssize_t j = 0; j < m; j++) o[j] = 0;
        for (Py_ssize_t i = 0; i < n; i++) for (Py_ssize_t j = 0; j < m; j++) o[j] += V[i * m + j] * V[i * m + j];
    }
    PyBuffer_Release(&bv);
    return out;
}
/* gram(V, n, m) -> V^T V (m*m) */
static PyObject *py_gram(PyObject *self, PyObject *args) {
    PyObject *vo; Py_ssize_t n, m;
    if (!PyArg_ParseTuple(args, "Onn", &vo, &n, &m)) return NULL;
    Py_buffer bv; if (getbuf(vo, &bv, n * m * (Py_ssize_t)sizeof(double), "V") < 0) return NULL;
    PyObject *out = PyBytes_FromStringAndSize(NULL, m * m * (Py_ssize_t)sizeof(double));
    if (out) {
        const double *V = bv.buf; double *o = (double *)PyBytes_AS_STRING(out);
        Py_BEGIN_ALLOW_THREADS
        memset(o, 0, m * m * sizeof(double));
        /* upper triangle, rows split over threads with private accumulators, 4 rows at a time */
        #pragma omp parallel if ((double)n * m * m > 4e6)
        {
            double *acc = calloc((size_t)(m * m), sizeof(double));
            if (acc) {
                Py_ssize_t t;
                #pragma omp for schedule(static)
                for (t = 0; t < n; t += 4) {
                    Py_ssize_t te = t + 4 < n ? t + 4 : n;
                    if (te - t == 4) {
                        const double *v0 = V + t * m, *v1 = v0 + m, *v2 = v1 + m, *v3 = v2 + m;
                        for (Py_ssize_t a = 0; a < m; a++) { double a0 = v0[a], a1 = v1[a], a2 = v2[a], a3 = v3[a]; double *oa = acc + a * m;
                            for (Py_ssize_t b = a; b < m; b++) oa[b] += a0 * v0[b] + a1 * v1[b] + a2 * v2[b] + a3 * v3[b]; }
                    } else for (Py_ssize_t u = t; u < te; u++) { const double *v = V + u * m;
                        for (Py_ssize_t a = 0; a < m; a++) { double va = v[a]; double *oa = acc + a * m; for (Py_ssize_t b = a; b < m; b++) oa[b] += va * v[b]; } }
                }
                #pragma omp critical
                for (Py_ssize_t q = 0; q < m * m; q++) o[q] += acc[q];
                free(acc);
            }
        }
        for (Py_ssize_t a = 0; a < m; a++) for (Py_ssize_t b = 0; b < a; b++) o[a * m + b] = o[b * m + a];
        Py_END_ALLOW_THREADS
    }
    PyBuffer_Release(&bv);
    return out;
}

/* rowscale(A, n, m, s) -> diag(s) A for the n*m matrix A */
static PyObject *py_rowscale(PyObject *self, PyObject *args) {
    PyObject *ao, *so; Py_ssize_t n, m;
    if (!PyArg_ParseTuple(args, "OnnO", &ao, &n, &m, &so)) return NULL;
    Py_buffer ba, bs;
    if (getbuf(ao, &ba, n * m * (Py_ssize_t)sizeof(double), "A") < 0) return NULL;
    if (getbuf(so, &bs, n * (Py_ssize_t)sizeof(double), "s") < 0) { PyBuffer_Release(&ba); return NULL; }
    PyObject *out = PyBytes_FromStringAndSize(ba.buf, n * m * (Py_ssize_t)sizeof(double));
    if (out) { double *o = (double *)PyBytes_AS_STRING(out); const double *sc = bs.buf;
        for (Py_ssize_t i = 0; i < n; i++) for (Py_ssize_t j = 0; j < m; j++) o[i * m + j] *= sc[i]; }
    PyBuffer_Release(&ba); PyBuffer_Release(&bs);
    return out;
}
/* outer_sub(a, M, n) -> a a^T - M */
static PyObject *py_outer_sub(PyObject *self, PyObject *args) {
    PyObject *ao, *mo; Py_ssize_t n;
    if (!PyArg_ParseTuple(args, "OOn", &ao, &mo, &n)) return NULL;
    Py_buffer ba, bm;
    if (getbuf(ao, &ba, n * (Py_ssize_t)sizeof(double), "a") < 0) return NULL;
    if (getbuf(mo, &bm, n * n * (Py_ssize_t)sizeof(double), "M") < 0) { PyBuffer_Release(&ba); return NULL; }
    PyObject *out = PyBytes_FromStringAndSize(NULL, n * n * (Py_ssize_t)sizeof(double));
    if (out) { double *o = (double *)PyBytes_AS_STRING(out); const double *a = ba.buf, *M = bm.buf;
        for (Py_ssize_t i = 0; i < n; i++) for (Py_ssize_t j = 0; j < n; j++) o[i * n + j] = a[i] * a[j] - M[i * n + j]; }
    PyBuffer_Release(&ba); PyBuffer_Release(&bm);
    return out;
}
/* vdot(A, B, len) -> sum A_i B_i */
static PyObject *py_vdot(PyObject *self, PyObject *args) {
    PyObject *ao, *bo; Py_ssize_t len;
    if (!PyArg_ParseTuple(args, "OOn", &ao, &bo, &len)) return NULL;
    Py_buffer ba, bb;
    if (getbuf(ao, &ba, len * (Py_ssize_t)sizeof(double), "A") < 0) return NULL;
    if (getbuf(bo, &bb, len * (Py_ssize_t)sizeof(double), "B") < 0) { PyBuffer_Release(&ba); return NULL; }
    const double *a = ba.buf, *b = bb.buf; double s = 0;
    for (Py_ssize_t i = 0; i < len; i++) s += a[i] * b[i];
    PyBuffer_Release(&ba); PyBuffer_Release(&bb);
    return PyFloat_FromDouble(s);
}

/* gemm(A, m, k, B, n, ta, tb) -> op(A) op(B), m*n row-major; op(A) is m*k (A stored k*m when ta), op(B) is k*n
 * (B stored n*k when tb). Rows of the result in parallel, the inner dimension in cache blocks. */
static PyObject *py_gemm(PyObject *self, PyObject *args) {
    PyObject *ao, *bo; Py_ssize_t m, k, n; int ta, tb;
    if (!PyArg_ParseTuple(args, "OnnOnii", &ao, &m, &k, &bo, &n, &ta, &tb)) return NULL;
    Py_buffer ba, bb;
    if (getbuf(ao, &ba, m * k * (Py_ssize_t)sizeof(double), "A") < 0) return NULL;
    if (getbuf(bo, &bb, k * n * (Py_ssize_t)sizeof(double), "B") < 0) { PyBuffer_Release(&ba); return NULL; }
    PyObject *out = PyBytes_FromStringAndSize(NULL, m * n * (Py_ssize_t)sizeof(double));
    double *At = NULL, *Bt = NULL; int oom = 0;
    if (out) {
        const double *A = ba.buf, *B = bb.buf; double *o = (double *)PyBytes_AS_STRING(out);
        Py_BEGIN_ALLOW_THREADS
        if (ta) { At = malloc((size_t)(m * k + 1) * sizeof(double)); if (!At) oom = 1;
            else { for (Py_ssize_t r = 0; r < k; r++) for (Py_ssize_t c = 0; c < m; c++) At[c * k + r] = A[r * m + c]; A = At; } }
        if (!oom && tb) { Bt = malloc((size_t)(k * n + 1) * sizeof(double)); if (!Bt) oom = 1;
            else { for (Py_ssize_t r = 0; r < n; r++) for (Py_ssize_t c = 0; c < k; c++) Bt[c * n + r] = B[r * k + c]; B = Bt; } }
        if (!oom) {
            memset(o, 0, (size_t)(m * n) * sizeof(double));
            const Py_ssize_t KB = 256, NB = 1024;
            Py_ssize_t i;
            #pragma omp parallel for schedule(dynamic, 4) if ((double)m * k * n > 2e6)
            for (i = 0; i < m; i++) {
                const double *ai = A + i * k; double *oi = o + i * n;
                for (Py_ssize_t j0 = 0; j0 < n; j0 += NB) { Py_ssize_t j1 = j0 + NB < n ? j0 + NB : n;
                    for (Py_ssize_t t0 = 0; t0 < k; t0 += KB) { Py_ssize_t t1 = t0 + KB < k ? t0 + KB : k;
                        for (Py_ssize_t t = t0; t < t1; t++) { double a = ai[t]; if (a == 0) continue; const double *bt = B + t * n;
                            for (Py_ssize_t j = j0; j < j1; j++) oi[j] += a * bt[j]; } } }
            }
        }
        Py_END_ALLOW_THREADS
        free(At); free(Bt);
        if (oom) { Py_DECREF(out); out = PyErr_NoMemory(); }
    }
    PyBuffer_Release(&ba); PyBuffer_Release(&bb);
    return out;
}
/* sqdist(A, na, B, nb, p) -> squared euclidean distances na*nb (via norms and a product, clipped at 0) */
static PyObject *py_sqdist(PyObject *self, PyObject *args) {
    PyObject *ao, *bo; Py_ssize_t na, nb, p;
    if (!PyArg_ParseTuple(args, "OnOnn", &ao, &na, &bo, &nb, &p)) return NULL;
    Py_buffer ba, bb;
    if (getbuf(ao, &ba, na * p * (Py_ssize_t)sizeof(double), "A") < 0) return NULL;
    if (getbuf(bo, &bb, nb * p * (Py_ssize_t)sizeof(double), "B") < 0) { PyBuffer_Release(&ba); return NULL; }
    PyObject *out = PyBytes_FromStringAndSize(NULL, na * nb * (Py_ssize_t)sizeof(double));
    if (out) {
        const double *A = ba.buf, *B = bb.buf; double *o = (double *)PyBytes_AS_STRING(out);
        Py_BEGIN_ALLOW_THREADS
        Py_ssize_t i;
        #pragma omp parallel for schedule(static) if ((double)na * nb * p > 1e6)
        for (i = 0; i < na; i++) { const double *a = A + i * p; double *oi = o + i * nb;
            for (Py_ssize_t j = 0; j < nb; j++) { const double *b = B + j * p; double s = 0;
                for (Py_ssize_t t = 0; t < p; t++) { double d = a[t] - b[t]; s += d * d; } oi[j] = s; } }
        Py_END_ALLOW_THREADS
    }
    PyBuffer_Release(&ba); PyBuffer_Release(&bb);
    return out;
}
/* assign(X, n, p, C, k, w or None) -> (labels i32[n], d2 f64[n], inertia): nearest centre for each row (lower index on ties) */
static PyObject *py_assign(PyObject *self, PyObject *args) {
    PyObject *xo, *co, *wo; Py_ssize_t n, p, k;
    if (!PyArg_ParseTuple(args, "OnnOnO", &xo, &n, &p, &co, &k, &wo)) return NULL;
    Py_buffer bx, bc, bw; bw.obj = NULL;
    if (getbuf(xo, &bx, n * p * (Py_ssize_t)sizeof(double), "X") < 0) return NULL;
    if (getbuf(co, &bc, k * p * (Py_ssize_t)sizeof(double), "C") < 0) { PyBuffer_Release(&bx); return NULL; }
    if (wo != Py_None && getbuf(wo, &bw, n * (Py_ssize_t)sizeof(double), "w") < 0) { PyBuffer_Release(&bx); PyBuffer_Release(&bc); return NULL; }
    PyObject *lab = PyBytes_FromStringAndSize(NULL, n * (Py_ssize_t)sizeof(int));
    PyObject *dd = PyBytes_FromStringAndSize(NULL, n * (Py_ssize_t)sizeof(double));
    double inertia = 0;
    if (lab && dd) {
        const double *X = bx.buf, *C = bc.buf, *W = bw.obj ? bw.buf : NULL; int *L = (int *)PyBytes_AS_STRING(lab); double *D = (double *)PyBytes_AS_STRING(dd);
        Py_BEGIN_ALLOW_THREADS
        Py_ssize_t i;
        #pragma omp parallel for schedule(static) reduction(+:inertia) if ((double)n * k * p > 1e6)
        for (i = 0; i < n; i++) { const double *x = X + i * p; double best = INFINITY; int bi = 0;
            for (Py_ssize_t c = 0; c < k; c++) { const double *cc = C + c * p; double s = 0;
                for (Py_ssize_t t = 0; t < p; t++) { double d = x[t] - cc[t]; s += d * d; if (s >= best) break; }
                if (s < best) { best = s; bi = (int)c; } }
            L[i] = bi; D[i] = best; inertia += W ? W[i] * best : best; }
        Py_END_ALLOW_THREADS
    }
    PyBuffer_Release(&bx); PyBuffer_Release(&bc); if (bw.obj) PyBuffer_Release(&bw);
    if (!lab || !dd) { Py_XDECREF(lab); Py_XDECREF(dd); return NULL; }
    return Py_BuildValue("(NNd)", lab, dd, inertia);
}

/* take(X, n, p, idx i32[m]) -> rows idx of the n*p matrix, m*p */
static PyObject *py_take(PyObject *self, PyObject *args) {
    PyObject *xo, *io; Py_ssize_t n, p;
    if (!PyArg_ParseTuple(args, "OnnO", &xo, &n, &p, &io)) return NULL;
    Py_buffer bx, bi;
    if (getbuf(xo, &bx, n * p * (Py_ssize_t)sizeof(double), "X") < 0) return NULL;
    if (PyObject_GetBuffer(io, &bi, PyBUF_C_CONTIGUOUS) < 0) { PyBuffer_Release(&bx); return NULL; }
    Py_ssize_t m = bi.len / (Py_ssize_t)sizeof(int); const int *I = bi.buf;
    for (Py_ssize_t r = 0; r < m; r++) if (I[r] < 0 || I[r] >= n) { PyBuffer_Release(&bx); PyBuffer_Release(&bi); PyErr_SetString(PyExc_IndexError, "row index out of range"); return NULL; }
    PyObject *out = PyBytes_FromStringAndSize(NULL, m * p * (Py_ssize_t)sizeof(double));
    if (out) { const double *X = bx.buf; double *o = (double *)PyBytes_AS_STRING(out);
        for (Py_ssize_t r = 0; r < m; r++) memcpy(o + r * p, X + (Py_ssize_t)I[r] * p, (size_t)p * sizeof(double)); }
    PyBuffer_Release(&bx); PyBuffer_Release(&bi);
    return out;
}
/* softmax(Z, n, k, log) -> row-wise softmax (or log-softmax) of the n*k matrix */
static PyObject *py_softmax(PyObject *self, PyObject *args) {
    PyObject *zo; Py_ssize_t n, k; int lg;
    if (!PyArg_ParseTuple(args, "Onni", &zo, &n, &k, &lg)) return NULL;
    Py_buffer bz; if (getbuf(zo, &bz, n * k * (Py_ssize_t)sizeof(double), "Z") < 0) return NULL;
    PyObject *out = PyBytes_FromStringAndSize(bz.buf, n * k * (Py_ssize_t)sizeof(double));
    if (out) { double *o = (double *)PyBytes_AS_STRING(out);
        for (Py_ssize_t i = 0; i < n; i++) { double *r = o + i * k, mx = -INFINITY, s = 0;
            for (Py_ssize_t j = 0; j < k; j++) if (r[j] > mx) mx = r[j];
            if (mx == -INFINITY) { for (Py_ssize_t j = 0; j < k; j++) r[j] = lg ? -INFINITY : 1.0 / k; continue; }
            for (Py_ssize_t j = 0; j < k; j++) s += exp(r[j] - mx);
            double ls = log(s);
            for (Py_ssize_t j = 0; j < k; j++) r[j] = lg ? r[j] - mx - ls : exp(r[j] - mx - ls); } }
    PyBuffer_Release(&bz);
    return out;
}
/* argmax_rows(Z, n, k) -> i32[n] (first maximum) */
static PyObject *py_argmax_rows(PyObject *self, PyObject *args) {
    PyObject *zo; Py_ssize_t n, k;
    if (!PyArg_ParseTuple(args, "Onn", &zo, &n, &k)) return NULL;
    Py_buffer bz; if (getbuf(zo, &bz, n * k * (Py_ssize_t)sizeof(double), "Z") < 0) return NULL;
    PyObject *out = PyBytes_FromStringAndSize(NULL, n * (Py_ssize_t)sizeof(int));
    if (out) { const double *Z = bz.buf; int *o = (int *)PyBytes_AS_STRING(out);
        for (Py_ssize_t i = 0; i < n; i++) { const double *r = Z + i * k; int b = 0; for (Py_ssize_t j = 1; j < k; j++) if (r[j] > r[b]) b = (int)j; o[i] = b; } }
    PyBuffer_Release(&bz);
    return out;
}

/* tmatvec(A, m, n, x) -> A^T x (A m*n row-major, x of length m), rows in parallel blocks */
static PyObject *py_tmatvec(PyObject *self, PyObject *args) {
    PyObject *ao, *xo; Py_ssize_t m, n;
    if (!PyArg_ParseTuple(args, "OnnO", &ao, &m, &n, &xo)) return NULL;
    Py_buffer ba, bx;
    if (getbuf(ao, &ba, m * n * (Py_ssize_t)sizeof(double), "A") < 0) return NULL;
    if (getbuf(xo, &bx, m * (Py_ssize_t)sizeof(double), "x") < 0) { PyBuffer_Release(&ba); return NULL; }
    PyObject *out = PyBytes_FromStringAndSize(NULL, n * (Py_ssize_t)sizeof(double));
    if (out) {
        const double *A = ba.buf, *x = bx.buf; double *o = (double *)PyBytes_AS_STRING(out);
        Py_BEGIN_ALLOW_THREADS
        memset(o, 0, (size_t)n * sizeof(double));
        #pragma omp parallel if ((double)m * n > 400000)
        {
            double *acc = calloc((size_t)n + 1, sizeof(double));
            Py_ssize_t i;
            #pragma omp for schedule(static)
            for (i = 0; i < m; i++) { double xi = x[i]; if (xi == 0 || !acc) continue; const double *ai = A + i * n; for (Py_ssize_t j = 0; j < n; j++) acc[j] += xi * ai[j]; }
            #pragma omp critical
            { if (acc) for (Py_ssize_t j = 0; j < n; j++) o[j] += acc[j]; }
            free(acc);
        }
        Py_END_ALLOW_THREADS
    }
    PyBuffer_Release(&ba); PyBuffer_Release(&bx);
    return out;
}
/* augment(X, n, p, c) -> [X | c] n*(p+1) */
static PyObject *py_augment(PyObject *self, PyObject *args) {
    PyObject *xo; Py_ssize_t n, p; double c;
    if (!PyArg_ParseTuple(args, "Onnd", &xo, &n, &p, &c)) return NULL;
    Py_buffer bx; if (getbuf(xo, &bx, n * p * (Py_ssize_t)sizeof(double), "X") < 0) return NULL;
    PyObject *out = PyBytes_FromStringAndSize(NULL, n * (p + 1) * (Py_ssize_t)sizeof(double));
    if (out) { const double *X = bx.buf; double *o = (double *)PyBytes_AS_STRING(out);
        for (Py_ssize_t i = 0; i < n; i++) { memcpy(o + i * (p + 1), X + i * p, (size_t)p * sizeof(double)); o[i * (p + 1) + p] = c; } }
    PyBuffer_Release(&bx);
    return out;
}

static PyMethodDef methods[] = {
    {"tmatvec", py_tmatvec, METH_VARARGS, "Transposed matrix-vector product."},
    {"augment", py_augment, METH_VARARGS, "Append a constant column."},
    {"take", py_take, METH_VARARGS, "Gather rows."},
    {"softmax", py_softmax, METH_VARARGS, "Row-wise softmax / log-softmax."},
    {"argmax_rows", py_argmax_rows, METH_VARARGS, "Row-wise argmax."},
    {"gemm", py_gemm, METH_VARARGS, "General matrix product op(A) op(B)."},
    {"sqdist", py_sqdist, METH_VARARGS, "Squared euclidean distance matrix."},
    {"assign", py_assign, METH_VARARGS, "Nearest centre for each row."},
    {"knn", py_knn, METH_VARARGS, "k nearest neighbours (brute force)."},
    {"radius", py_radius, METH_VARARGS, "Neighbours within a radius."},
    {"kernel", py_kernel, METH_VARARGS, "Kernel matrix."},
    {"cholesky", py_cholesky, METH_VARARGS, "Lower Cholesky factor."},
    {"trsolve", py_trsolve, METH_VARARGS, "Triangular solve."},
    {"laplace", py_laplace, METH_VARARGS, "Laplace mode for binary GP classification."},
    {"ewise", py_ewise, METH_VARARGS, "Element-wise combination."},
    {"matvec", py_matvec, METH_VARARGS, "Matrix-vector product."},
    {"transpose", py_transpose, METH_VARARGS, "Transpose with optional row scaling."},
    {"colsumsq", py_colsumsq, METH_VARARGS, "Column sums of squares."},
    {"gram", py_gram, METH_VARARGS, "V^T V."},
    {"rowscale", py_rowscale, METH_VARARGS, "diag(s) A."},
    {"outer_sub", py_outer_sub, METH_VARARGS, "a a^T - M."},
    {"vdot", py_vdot, METH_VARARGS, "Dot product of two buffers."},
    {NULL, NULL, 0, NULL}
};
static struct PyModuleDef mod = {PyModuleDef_HEAD_INIT, "_vp_kern", "Neighbours, kernels and SPD linear algebra for vectorphile.", -1, methods};
PyMODINIT_FUNC PyInit__vp_kern(void) { return PyModule_Create(&mod); }
