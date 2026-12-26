/* _vp_nn: multi-layer perceptron training kernels (scikit-learn MLP semantics), double precision.
 *
 * Parameters are packed as scikit-learn's _pack does: every coefficient matrix (fan_in x fan_out, row-major), then every
 * intercept vector.  Hidden activations: 0 identity, 1 logistic, 2 tanh, 3 relu.  Output activations: 0 identity,
 * 1 logistic, 2 softmax, 3 exp.  Losses: 0 half squared error, 1 log loss (softmax), 2 binary log loss, 3 half poisson.
 *
 *   forward(X, n, p, units, P, act, out)                                 -> bytes n x K
 *   loss_grad(X, n, p, Y, K, sw|None, units, P, act, out, loss, alpha)   -> (loss, grad bytes)
 *   epoch(X, n, p, Y, K, sw|None, units, P*, act, out, loss, alpha, batch, shuffle, seed, solver, S1*, S2*,
 *         lr, momentum, nesterov, beta1, beta2, eps, t)                  -> (mean batch loss, t)
 *         solver 0 sgd (S1 velocities), 1 adam (S1, S2 moments); P, S1 and S2 are updated in place
 *   lbfgs(X, n, p, Y, K, sw|None, units, P*, act, out, loss, alpha, max_iter, max_fun, gtol)
 *                                                                        -> (loss, n_iter, n_fun, status)
 *         status 0 converged, 1 iteration / evaluation limit, 2 line search failed
 */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <float.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef Py_ssize_t ix;

typedef struct {
    int L;                 /* number of weight layers */
    const int *u;          /* L + 1 layer widths */
    ix woff[64], boff[64]; /* offsets of W_l and b_l in P */
    ix np;                 /* parameter count */
    int act, out, loss;
    double alpha;
    int umax;
} Net;

static int net_init(Net *N, const int *u, ix nu, int act, int out, int loss, double alpha) {
    if (nu < 2 || nu > 64) { PyErr_SetString(PyExc_ValueError, "units must hold 2..64 layer widths"); return -1; }
    N->L = (int)nu - 1; N->u = u; N->act = act; N->out = out; N->loss = loss; N->alpha = alpha;
    ix o = 0; int l; N->umax = 0;
    for (l = 0; l <= N->L; l++) { if (u[l] < 1) { PyErr_SetString(PyExc_ValueError, "layer widths must be positive"); return -1; } if (u[l] > N->umax) N->umax = u[l]; }
    for (l = 0; l < N->L; l++) { N->woff[l] = o; o += (ix)u[l] * u[l + 1]; }
    for (l = 0; l < N->L; l++) { N->boff[l] = o; o += u[l + 1]; }
    N->np = o;
    return 0;
}

/* C (m x n) = A (m x k) W (k x n) + b */
static void mm_nn_bias(const double *A, ix m, ix k, const double *W, ix n, const double *b, double *C) {
    ix i;
    #pragma omp parallel for schedule(static) if ((double)m * k * n > 2e5)
    for (i = 0; i < m; i++) {
        double *c = C + i * n; const double *a = A + i * k; ix j, t;
        for (j = 0; j < n; j++) c[j] = b[j];
        for (t = 0; t < k; t++) { double v = a[t]; if (v == 0.0) continue; const double *w = W + t * n; for (j = 0; j < n; j++) c[j] += v * w[j]; }
    }
}

/* O (m x k) = D (m x n) W^T, W k x n */
static void mm_nt(const double *Dl, ix m, ix n, const double *W, ix k, double *O) {
    ix i;
    #pragma omp parallel for schedule(static) if ((double)m * k * n > 2e5)
    for (i = 0; i < m; i++) {
        const double *d = Dl + i * n; double *o = O + i * k; ix r, j;
        for (r = 0; r < k; r++) { const double *w = W + r * n; double s = 0; for (j = 0; j < n; j++) s += d[j] * w[j]; o[r] = s; }
    }
}

/* G (k x n) = scale (A^T D + alpha W), A m x k, D m x n */
static void mm_tn_grad(const double *A, ix m, ix k, const double *Dl, ix n, const double *W, double alpha, double scale, double *G) {
    ix r;
    #pragma omp parallel for schedule(static) if ((double)m * k * n > 2e5)
    for (r = 0; r < k; r++) {
        double *g = G + r * n; ix i, j;
        for (j = 0; j < n; j++) g[j] = 0.0;
        for (i = 0; i < m; i++) { double a = A[i * k + r]; if (a == 0.0) continue; const double *d = Dl + i * n; for (j = 0; j < n; j++) g[j] += a * d[j]; }
        const double *w = W + r * n;
        for (j = 0; j < n; j++) g[j] = (g[j] + alpha * w[j]) * scale;
    }
}

static void activate(double *Z, ix m, ix n, int kind) {
    ix t, len = m * n;
    switch (kind) {
    case 1: for (t = 0; t < len; t++) { double z = Z[t]; Z[t] = z >= 0 ? 1.0 / (1.0 + exp(-z)) : exp(z) / (1.0 + exp(z)); } break;
    case 2: for (t = 0; t < len; t++) Z[t] = tanh(Z[t]); break;
    case 3: for (t = 0; t < len; t++) if (Z[t] < 0) Z[t] = 0.0; break;
    case 4: { ix i; for (i = 0; i < m; i++) { double *z = Z + i * n, mx = z[0], s = 0; ix j;          /* softmax */
                for (j = 1; j < n; j++) if (z[j] > mx) mx = z[j];
                for (j = 0; j < n; j++) { z[j] = exp(z[j] - mx); s += z[j]; }
                for (j = 0; j < n; j++) z[j] /= s; } } break;
    case 5: for (t = 0; t < len; t++) Z[t] = exp(Z[t]); break;
    default: break;
    }
}

static int out_kind(int out) { return out == 0 ? 0 : out == 1 ? 1 : out == 2 ? 4 : 5; }

static void deriv(const double *A, double *Dl, ix len, int kind) {
    ix t;
    switch (kind) {
    case 1: for (t = 0; t < len; t++) Dl[t] *= A[t] * (1.0 - A[t]); break;
    case 2: for (t = 0; t < len; t++) Dl[t] *= 1.0 - A[t] * A[t]; break;
    case 3: for (t = 0; t < len; t++) if (A[t] == 0.0) Dl[t] = 0.0; break;
    default: break;
    }
}

/* activations: Abuf[l] holds layer l (m x u[l]); Abuf[0] must already hold the inputs */
static void forward(const Net *N, const double *P, double **Abuf, ix m) {
    int l;
    for (l = 0; l < N->L; l++) {
        mm_nn_bias(Abuf[l], m, N->u[l], P + N->woff[l], N->u[l + 1], P + N->boff[l], Abuf[l + 1]);
        activate(Abuf[l + 1], m, N->u[l + 1], l == N->L - 1 ? out_kind(N->out) : N->act);
    }
}

static double xlogy(double x, double y) { return x == 0.0 ? 0.0 : x * log(y); }

/* loss and gradient of one batch; Y m x K, sw m or NULL; G receives the packed gradient */
static double backprop(const Net *N, const double *P, double **Abuf, double **Dbuf, ix m, const double *Y, const double *sw, double *G) {
    int L = N->L, K = N->u[L];
    forward(N, P, Abuf, m);
    const double *O = Abuf[L];
    double swsum = 0; ix i, j;
    if (sw) for (i = 0; i < m; i++) swsum += sw[i]; else swsum = (double)m;
    double loss = 0, eps = DBL_EPSILON;
    for (i = 0; i < m; i++) {
        double w = sw ? sw[i] : 1.0, s = 0;
        const double *o = O + i * K, *y = Y + i * K;
        switch (N->loss) {
        case 0: for (j = 0; j < K; j++) { double d = y[j] - o[j]; s += d * d; } s *= 0.5 / K; break;
        case 1: for (j = 0; j < K; j++) { double q = o[j] < eps ? eps : (o[j] > 1 - eps ? 1 - eps : o[j]); s -= xlogy(y[j], q); } break;
        case 2: for (j = 0; j < K; j++) { double q = o[j] < eps ? eps : (o[j] > 1 - eps ? 1 - eps : o[j]); s -= xlogy(y[j], q) + xlogy(1 - y[j], 1 - q); } break;
        default: for (j = 0; j < K; j++) s += xlogy(y[j], y[j] / o[j]) - y[j] + o[j]; break;
        }
        loss += w * s;
    }
    loss /= swsum;
    double reg = 0; int l;
    for (l = 0; l < L; l++) { const double *W = P + N->woff[l]; ix t, len = (ix)N->u[l] * N->u[l + 1]; for (t = 0; t < len; t++) reg += W[t] * W[t]; }
    loss += 0.5 * N->alpha * reg / swsum;
    double *Dl = Dbuf[L - 1];
    /* the squared loss averages over outputs, so its gradient does too (scikit-learn omits the 1/K, which leaves its
       multi-output gradient K times too large for its own loss) */
    double dscale = N->loss == 0 ? 1.0 / K : 1.0;
    for (i = 0; i < m; i++) { double w = (sw ? sw[i] : 1.0) * dscale; for (j = 0; j < K; j++) Dl[i * K + j] = (O[i * K + j] - Y[i * K + j]) * w; }
    for (l = L - 1; l >= 0; l--) {
        ix fi = N->u[l], fo = N->u[l + 1];
        mm_tn_grad(Abuf[l], m, fi, Dbuf[l], fo, P + N->woff[l], N->alpha, 1.0 / swsum, G + N->woff[l]);
        double *gb = G + N->boff[l]; const double *d = Dbuf[l];
        for (j = 0; j < fo; j++) gb[j] = 0.0;
        for (i = 0; i < m; i++) for (j = 0; j < fo; j++) gb[j] += d[i * fo + j];
        for (j = 0; j < fo; j++) gb[j] /= swsum;
        if (l > 0) {
            mm_nt(Dbuf[l], m, fo, P + N->woff[l], fi, Dbuf[l - 1]);
            deriv(Abuf[l], Dbuf[l - 1], m * fi, N->act);
        }
    }
    return loss;
}

/* ---------------------------------------------------------------- buffers */
typedef struct { double *A[65], *D[64]; void *mem; } Work;

static int work_alloc(Work *w, const Net *N, ix m) {
    ix tot = 0; int l;
    for (l = 0; l <= N->L; l++) tot += m * N->u[l];
    for (l = 0; l < N->L; l++) tot += m * N->u[l + 1];
    double *b = malloc((size_t)(tot + 1) * sizeof(double));
    if (!b) return -1;
    w->mem = b;
    for (l = 0; l <= N->L; l++) { w->A[l] = b; b += m * N->u[l]; }
    for (l = 0; l < N->L; l++) { w->D[l] = b; b += m * N->u[l + 1]; }
    return 0;
}

static int getbuf(PyObject *o, Py_buffer *b, ix bytes, const char *what, int writable) {
    if (PyObject_GetBuffer(o, b, writable ? (PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) : PyBUF_C_CONTIGUOUS) < 0) return -1;
    if (b->len < bytes) { PyErr_Format(PyExc_ValueError, "%s holds %zd bytes, %zd needed", what, b->len, bytes); PyBuffer_Release(b); return -1; }
    return 0;
}

static int get_units(PyObject *uo, Py_buffer *bu, ix *nu) {
    if (PyObject_GetBuffer(uo, bu, PyBUF_C_CONTIGUOUS) < 0) return -1;
    if (bu->len % sizeof(int)) { PyErr_SetString(PyExc_ValueError, "units must be an int32 buffer"); PyBuffer_Release(bu); return -1; }
    *nu = bu->len / (ix)sizeof(int);
    return 0;
}

/* ---------------------------------------------------------------- forward */
static PyObject *py_forward(PyObject *self, PyObject *args) {
    PyObject *xo, *uo, *po; ix n, p; int act, out;
    if (!PyArg_ParseTuple(args, "OnnOOii", &xo, &n, &p, &uo, &po, &act, &out)) return NULL;
    Py_buffer bu, bx, bp; ix nu; Net N;
    if (get_units(uo, &bu, &nu) < 0) return NULL;
    if (net_init(&N, bu.buf, nu, act, out, 0, 0.0) < 0) { PyBuffer_Release(&bu); return NULL; }
    if (N.u[0] != p) { PyBuffer_Release(&bu); PyErr_SetString(PyExc_ValueError, "units[0] must equal the number of features"); return NULL; }
    if (getbuf(xo, &bx, n * p * (ix)sizeof(double), "X", 0) < 0) { PyBuffer_Release(&bu); return NULL; }
    if (getbuf(po, &bp, N.np * (ix)sizeof(double), "params", 0) < 0) { PyBuffer_Release(&bu); PyBuffer_Release(&bx); return NULL; }
    int K = N.u[N.L];
    PyObject *res = PyBytes_FromStringAndSize(NULL, n * K * (ix)sizeof(double));
    if (res) {
        const ix CH = 4096; int oom = 0;
        Work w; ix m0 = n < CH ? n : CH;
        if (work_alloc(&w, &N, m0 > 0 ? m0 : 1) < 0) oom = 1;
        else {
            Py_BEGIN_ALLOW_THREADS
            ix s;
            for (s = 0; s < n; s += CH) {
                ix m = n - s < CH ? n - s : CH;
                memcpy(w.A[0], (const double *)bx.buf + s * p, (size_t)(m * p) * sizeof(double));
                forward(&N, bp.buf, w.A, m);
                memcpy((double *)PyBytes_AS_STRING(res) + s * K, w.A[N.L], (size_t)(m * K) * sizeof(double));
            }
            Py_END_ALLOW_THREADS
            free(w.mem);
        }
        if (oom) { Py_DECREF(res); res = PyErr_NoMemory(); }
    }
    PyBuffer_Release(&bu); PyBuffer_Release(&bx); PyBuffer_Release(&bp);
    return res;
}

/* ---------------------------------------------------------------- full-batch loss and gradient */
typedef struct {
    const Net *N; const double *X, *Y, *sw; ix n, p; Work w; int ready;
} Full;

static double full_lg(Full *F, const double *P, double *G) {
    if (!F->ready) { memcpy(F->w.A[0], F->X, (size_t)(F->n * F->p) * sizeof(double)); F->ready = 1; }
    return backprop(F->N, P, F->w.A, F->w.D, F->n, F->Y, F->sw, G);
}

static PyObject *py_loss_grad(PyObject *self, PyObject *args) {
    PyObject *xo, *yo, *wo, *uo, *po; ix n, p, K; int act, out, loss; double alpha;
    if (!PyArg_ParseTuple(args, "OnnOnOOOiiid", &xo, &n, &p, &yo, &K, &wo, &uo, &po, &act, &out, &loss, &alpha)) return NULL;
    Py_buffer bu, bx, by, bw, bp; ix nu; Net N; int hw = wo != Py_None;
    if (get_units(uo, &bu, &nu) < 0) return NULL;
    if (net_init(&N, bu.buf, nu, act, out, loss, alpha) < 0 || N.u[0] != p || N.u[N.L] != K) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "units do not match X / Y");
        PyBuffer_Release(&bu); return NULL; }
    if (getbuf(xo, &bx, n * p * (ix)sizeof(double), "X", 0) < 0) { PyBuffer_Release(&bu); return NULL; }
    if (getbuf(yo, &by, n * K * (ix)sizeof(double), "Y", 0) < 0) { PyBuffer_Release(&bu); PyBuffer_Release(&bx); return NULL; }
    if (hw && getbuf(wo, &bw, n * (ix)sizeof(double), "sample_weight", 0) < 0) { PyBuffer_Release(&bu); PyBuffer_Release(&bx); PyBuffer_Release(&by); return NULL; }
    if (getbuf(po, &bp, N.np * (ix)sizeof(double), "params", 0) < 0) { PyBuffer_Release(&bu); PyBuffer_Release(&bx); PyBuffer_Release(&by); if (hw) PyBuffer_Release(&bw); return NULL; }
    PyObject *g = PyBytes_FromStringAndSize(NULL, N.np * (ix)sizeof(double)), *res = NULL;
    if (g) {
        Full F; F.N = &N; F.X = bx.buf; F.Y = by.buf; F.sw = hw ? bw.buf : NULL; F.n = n; F.p = p; F.ready = 0;
        if (work_alloc(&F.w, &N, n > 0 ? n : 1) < 0) { Py_DECREF(g); res = PyErr_NoMemory(); }
        else {
            double f;
            Py_BEGIN_ALLOW_THREADS
            f = full_lg(&F, bp.buf, (double *)PyBytes_AS_STRING(g));
            Py_END_ALLOW_THREADS
            free(F.w.mem);
            res = Py_BuildValue("(dN)", f, g);
        }
    }
    PyBuffer_Release(&bu); PyBuffer_Release(&bx); PyBuffer_Release(&by); if (hw) PyBuffer_Release(&bw); PyBuffer_Release(&bp);
    return res;
}

/* ---------------------------------------------------------------- one epoch of mini-batch training */
static uint64_t rng_next(uint64_t *s) { uint64_t z = (*s += 0x9E3779B97F4A7C15ULL); z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL; z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL; return z ^ (z >> 31); }

static PyObject *py_epoch(PyObject *self, PyObject *args) {
    PyObject *xo, *yo, *wo, *uo, *po, *s1o, *s2o; ix n, p, K, batch; int act, out, loss, shuffle, solver, nesterov;
    unsigned long long seed; double alpha, lr, mom, b1, b2, eps; long long t;
    if (!PyArg_ParseTuple(args, "OnnOnOOOiiidniKiOOddidddL", &xo, &n, &p, &yo, &K, &wo, &uo, &po, &act, &out, &loss, &alpha,
                          &batch, &shuffle, &seed, &solver, &s1o, &s2o, &lr, &mom, &nesterov, &b1, &b2, &eps, &t)) return NULL;
    Py_buffer bu, bx, by, bw, bp, b1b, b2b; ix nu; Net N; int hw = wo != Py_None;
    if (get_units(uo, &bu, &nu) < 0) return NULL;
    if (net_init(&N, bu.buf, nu, act, out, loss, alpha) < 0 || N.u[0] != p || N.u[N.L] != K) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "units do not match X / Y");
        PyBuffer_Release(&bu); return NULL; }
    int got = 0;
    if (getbuf(xo, &bx, n * p * (ix)sizeof(double), "X", 0) < 0) goto fail; got = 1;
    if (getbuf(yo, &by, n * K * (ix)sizeof(double), "Y", 0) < 0) goto fail; got = 2;
    if (hw && getbuf(wo, &bw, n * (ix)sizeof(double), "sample_weight", 0) < 0) goto fail; got = 3;
    if (getbuf(po, &bp, N.np * (ix)sizeof(double), "params", 1) < 0) goto fail; got = 4;
    if (getbuf(s1o, &b1b, N.np * (ix)sizeof(double), "state1", 1) < 0) goto fail; got = 5;
    if (getbuf(s2o, &b2b, N.np * (ix)sizeof(double), "state2", 1) < 0) goto fail; got = 6;
    if (batch < 1) batch = 1;
    if (batch > n) batch = n;
    {
        Work w; int *perm = malloc((size_t)(n + 1) * sizeof(int));
        double *G = malloc((size_t)(N.np + 1) * sizeof(double)), *Yb = malloc((size_t)(batch * K + 1) * sizeof(double)),
               *Wb = malloc((size_t)(batch + 1) * sizeof(double));
        if (!perm || !G || !Yb || !Wb || work_alloc(&w, &N, batch) < 0) {
            free(perm); free(G); free(Yb); free(Wb); PyErr_NoMemory(); goto fail; }
        double acc = 0;
        double *P = bp.buf, *S1 = b1b.buf, *S2 = b2b.buf;
        const double *X = bx.buf, *Y = by.buf, *SW = hw ? bw.buf : NULL;
        Py_BEGIN_ALLOW_THREADS
        ix i, j;
        for (i = 0; i < n; i++) perm[i] = (int)i;
        if (shuffle) { uint64_t st = seed; for (i = n - 1; i > 0; i--) { ix r = (ix)(rng_next(&st) % (uint64_t)(i + 1)); int tmp = perm[i]; perm[i] = perm[r]; perm[r] = tmp; } }
        ix s;
        for (s = 0; s < n; s += batch) {
            ix m = n - s < batch ? n - s : batch;
            for (i = 0; i < m; i++) {
                ix r = perm[s + i];
                memcpy(w.A[0] + i * p, X + r * p, (size_t)p * sizeof(double));
                memcpy(Yb + i * K, Y + r * K, (size_t)K * sizeof(double));
                if (SW) Wb[i] = SW[r];
            }
            double bl = backprop(&N, P, w.A, w.D, m, Yb, SW ? Wb : NULL, G);
            acc += bl * (double)m;
            if (solver == 1) {
                t++;
                double lrt = lr * sqrt(1.0 - pow(b2, (double)t)) / (1.0 - pow(b1, (double)t));
                for (j = 0; j < N.np; j++) {
                    double g = G[j];
                    S1[j] = b1 * S1[j] + (1 - b1) * g;
                    S2[j] = b2 * S2[j] + (1 - b2) * g * g;
                    P[j] -= lrt * S1[j] / (sqrt(S2[j]) + eps);
                }
            } else {
                for (j = 0; j < N.np; j++) {
                    double v = mom * S1[j] - lr * G[j];
                    S1[j] = v;
                    P[j] += nesterov ? mom * v - lr * G[j] : v;
                }
            }
        }
        Py_END_ALLOW_THREADS
        free(perm); free(G); free(Yb); free(Wb); free(w.mem);
        PyBuffer_Release(&bu); PyBuffer_Release(&bx); PyBuffer_Release(&by); if (hw) PyBuffer_Release(&bw);
        PyBuffer_Release(&bp); PyBuffer_Release(&b1b); PyBuffer_Release(&b2b);
        return Py_BuildValue("(dL)", acc / (double)n, t);
    }
fail:
    PyBuffer_Release(&bu);
    if (got >= 1) PyBuffer_Release(&bx);
    if (got >= 2) PyBuffer_Release(&by);
    if (got >= 3 && hw) PyBuffer_Release(&bw);
    if (got >= 4) PyBuffer_Release(&bp);
    if (got >= 5) PyBuffer_Release(&b1b);
    if (got >= 6) PyBuffer_Release(&b2b);
    return NULL;
}

/* ---------------------------------------------------------------- L-BFGS with a strong Wolfe line search */
static double vdot(const double *a, const double *b, ix n) { double s = 0; ix i; for (i = 0; i < n; i++) s += a[i] * b[i]; return s; }

typedef struct { Full *F; ix d; const double *x; const double *dir; double *xt, *gt; int nfev; } LS;

static double ls_eval(LS *S, double a, double *dphi) {
    ix i;
    for (i = 0; i < S->d; i++) S->xt[i] = S->x[i] + a * S->dir[i];
    double f = full_lg(S->F, S->xt, S->gt);
    S->nfev++;
    *dphi = vdot(S->gt, S->dir, S->d);
    return f;
}

/* Nocedal & Wright algorithms 3.5 / 3.6; on success xt/gt hold the accepted point; returns the step or -1 */
static double wolfe(LS *S, double f0, double g0, double a1, double c1, double c2, int maxls, double *fa) {
    double a_prev = 0, f_prev = f0, d_prev = g0, a = a1, lo, hi, flo, fhi, dlo; int i;
    for (i = 0; i < maxls; i++) {
        double d, f = ls_eval(S, a, &d);
        if (!isfinite(f) || f > f0 + c1 * a * g0 || (i > 0 && f >= f_prev)) { lo = a_prev; hi = a; flo = f_prev; dlo = d_prev; fhi = isfinite(f) ? f : 1e300; goto zoom; }
        if (fabs(d) <= -c2 * g0) { *fa = f; return a; }
        if (d >= 0) { lo = a; hi = a_prev; flo = f; dlo = d; fhi = f_prev; goto zoom; }
        a_prev = a; f_prev = f; d_prev = d; a *= 2.5;
    }
    return -1;
zoom:
    for (i = 0; i < maxls + 10; i++) {
        double w = hi - lo, a2;
        double den = 2.0 * (fhi - flo - dlo * w);                        /* quadratic through flo, dlo, fhi */
        a2 = den > 0 ? lo - dlo * w * w / den : lo + 0.5 * w;
        double l1 = lo + 0.1 * w, h1 = hi - 0.1 * w;
        if (w > 0 ? (a2 < l1 || a2 > h1) : (a2 > l1 || a2 < h1)) a2 = lo + 0.5 * w;
        double d, f = ls_eval(S, a2, &d);
        if (!isfinite(f) || f > f0 + c1 * a2 * g0 || f >= flo) { hi = a2; fhi = isfinite(f) ? f : 1e300; }
        else {
            if (fabs(d) <= -c2 * g0) { *fa = f; return a2; }
            if (d * (hi - lo) >= 0) { hi = lo; fhi = flo; }
            lo = a2; flo = f; dlo = d;
        }
        if (fabs(hi - lo) < 1e-16 * (fabs(lo) + 1e-300)) break;
    }
    /* accept the best sufficient-decrease point found, as L-BFGS-B effectively does near convergence */
    if (lo > 0) { double d; *fa = ls_eval(S, lo, &d); if (*fa <= f0 + c1 * lo * g0) return lo; }
    return -1;
}

static PyObject *py_lbfgs(PyObject *self, PyObject *args) {
    PyObject *xo, *yo, *wo, *uo, *po; ix n, p, K; int act, out, loss, max_iter, max_fun; double alpha, gtol;
    if (!PyArg_ParseTuple(args, "OnnOnOOOiiidiid", &xo, &n, &p, &yo, &K, &wo, &uo, &po, &act, &out, &loss, &alpha, &max_iter, &max_fun, &gtol)) return NULL;
    Py_buffer bu, bx, by, bw, bp; ix nu; Net N; int hw = wo != Py_None;
    if (get_units(uo, &bu, &nu) < 0) return NULL;
    if (net_init(&N, bu.buf, nu, act, out, loss, alpha) < 0 || N.u[0] != p || N.u[N.L] != K) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "units do not match X / Y");
        PyBuffer_Release(&bu); return NULL; }
    if (getbuf(xo, &bx, n * p * (ix)sizeof(double), "X", 0) < 0) { PyBuffer_Release(&bu); return NULL; }
    if (getbuf(yo, &by, n * K * (ix)sizeof(double), "Y", 0) < 0) { PyBuffer_Release(&bu); PyBuffer_Release(&bx); return NULL; }
    if (hw && getbuf(wo, &bw, n * (ix)sizeof(double), "sample_weight", 0) < 0) { PyBuffer_Release(&bu); PyBuffer_Release(&bx); PyBuffer_Release(&by); return NULL; }
    if (getbuf(po, &bp, N.np * (ix)sizeof(double), "params", 1) < 0) { PyBuffer_Release(&bu); PyBuffer_Release(&bx); PyBuffer_Release(&by); if (hw) PyBuffer_Release(&bw); return NULL; }
    const int M = 10; ix d = N.np;
    double *mem = malloc((size_t)(d * (2 * M + 5) + M + 1) * sizeof(double));
    Full F; F.N = &N; F.X = bx.buf; F.Y = by.buf; F.sw = hw ? bw.buf : NULL; F.n = n; F.p = p; F.ready = 0;
    int ok = mem && work_alloc(&F.w, &N, n > 0 ? n : 1) == 0;
    if (!ok) { free(mem); PyBuffer_Release(&bu); PyBuffer_Release(&bx); PyBuffer_Release(&by); if (hw) PyBuffer_Release(&bw); PyBuffer_Release(&bp); return PyErr_NoMemory(); }
    double f = 0; int it = 0, status = 1, nfev = 0;
    Py_BEGIN_ALLOW_THREADS
    double *x = bp.buf, *Sm = mem, *Ym = Sm + d * M, *g = Ym + d * M, *dir = g + d, *xt = dir + d, *gt = xt + d, *q = gt + d, *rho = q + d;
    double alph[16];
    int hn = 0, head = 0; ix i;
    f = full_lg(&F, x, g); nfev = 1;
    double gmax = 0; for (i = 0; i < d; i++) if (fabs(g[i]) > gmax) gmax = fabs(g[i]);
    if (gmax <= gtol) status = 0;
    else for (it = 1; it <= max_iter; it++) {
        int k, idx;
        for (i = 0; i < d; i++) q[i] = -g[i];                           /* two-loop recursion on -g */
        for (k = 0; k < hn; k++) { idx = (head - 1 - k + M) % M; alph[k] = rho[idx] * vdot(Sm + idx * d, q, d); for (i = 0; i < d; i++) q[i] -= alph[k] * Ym[idx * d + i]; }
        if (hn) { idx = (head - 1 + M) % M; double gam = vdot(Sm + idx * d, Ym + idx * d, d) / vdot(Ym + idx * d, Ym + idx * d, d); for (i = 0; i < d; i++) q[i] *= gam; }
        for (k = hn - 1; k >= 0; k--) { idx = (head - 1 - k + M) % M; double b = rho[idx] * vdot(Ym + idx * d, q, d); for (i = 0; i < d; i++) q[i] += (alph[k] - b) * Sm[idx * d + i]; }
        memcpy(dir, q, (size_t)d * sizeof(double));
        double gd = vdot(g, dir, d);
        if (!(gd < 0)) { hn = 0; for (i = 0; i < d; i++) dir[i] = -g[i]; gd = -vdot(g, g, d); }
        double a0 = 1.0;
        if (!hn) { double dn = sqrt(vdot(dir, dir, d)); a0 = dn > 0 ? (1.0 / dn < 1.0 ? 1.0 / dn : 1.0) : 1.0; }
        LS S; S.F = &F; S.d = d; S.x = x; S.dir = dir; S.xt = xt; S.gt = gt; S.nfev = 0;
        double fn, a = wolfe(&S, f, gd, a0, 1e-3, 0.9, 20, &fn);
        nfev += S.nfev;
        if (a < 0) {
            if (hn) { hn = 0; it--; if (nfev >= max_fun) { status = 1; break; } continue; }
            status = 2; break;
        }
        idx = head;
        double sy = 0, yy = 0;
        for (i = 0; i < d; i++) { double si = xt[i] - x[i], yi = gt[i] - g[i]; Sm[idx * d + i] = si; Ym[idx * d + i] = yi; sy += si * yi; yy += yi * yi; }
        if (sy > DBL_EPSILON * yy) { rho[idx] = 1.0 / sy; head = (head + 1) % M; if (hn < M) hn++; }
        double fold = f;
        memcpy(x, xt, (size_t)d * sizeof(double)); memcpy(g, gt, (size_t)d * sizeof(double)); f = fn;
        gmax = 0; for (i = 0; i < d; i++) if (fabs(g[i]) > gmax) gmax = fabs(g[i]);
        double scale = fabs(fold) > fabs(f) ? fabs(fold) : fabs(f); if (scale < 1) scale = 1;
        if ((fold - f) / scale <= 1e7 * DBL_EPSILON || gmax <= gtol) { status = 0; break; }
        if (nfev >= max_fun) { status = 1; break; }
    }
    if (it > max_iter) it = max_iter;
    Py_END_ALLOW_THREADS
    free(mem); free(F.w.mem);
    PyBuffer_Release(&bu); PyBuffer_Release(&bx); PyBuffer_Release(&by); if (hw) PyBuffer_Release(&bw); PyBuffer_Release(&bp);
    return Py_BuildValue("(diii)", f, it, nfev, status);
}

static PyMethodDef methods[] = {
    {"forward", py_forward, METH_VARARGS, "MLP forward pass."},
    {"loss_grad", py_loss_grad, METH_VARARGS, "Full-batch loss and packed gradient."},
    {"epoch", py_epoch, METH_VARARGS, "One epoch of mini-batch SGD / Adam."},
    {"lbfgs", py_lbfgs, METH_VARARGS, "Full-batch L-BFGS training."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_vp_nn", "vectorphile MLP kernels", -1, methods};

PyMODINIT_FUNC PyInit__vp_nn(void) { return PyModule_Create(&module); }
