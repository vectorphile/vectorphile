/* vp_lin: native solvers for vectorphile's linear models.
 *
 * enet_cd(Xf, n, p, y, l1, l2, max_iter, tol, positive, random, seed, w0) -> (w f64[p], gap, tol_used, n_iter)
 *   Coordinate descent for 0.5 ||y - X w||^2 + l1 ||w||_1 + 0.5 l2 ||w||^2 with the duality-gap stopping rule of
 *   scikit-learn's enet_coordinate_descent. Xf is column-major (feature after feature), y and X already centred.
 *
 * sgd(X, n, p, y, sw, loss, penalty, alpha, l1_ratio, C, lr, eta0, power_t, epsilon, max_iter, tol, n_iter_no_change,
 *     shuffle, seed, fit_intercept, average, w0, b0, vmask, t0)
 *   -> (w f64[p], b, n_iter, t, avg_w f64[p], avg_b)
 *   Plain stochastic gradient descent as in scikit-learn's _plain_sgd for one binary / regression problem.
 *   loss: 0 hinge(threshold 1) 1 log_loss 2 modified_huber 3 squared_hinge 4 perceptron 5 squared_error 6 huber
 *         7 epsilon_insensitive 8 squared_epsilon_insensitive
 *   penalty: 0 none 1 l2 2 l1 3 elasticnet;  lr: 0 constant 1 optimal 2 invscaling 3 adaptive 4 pa1 5 pa2
 *   vmask (i8[n] or None): rows set to 1 form the validation set for early stopping (score = -loss).
 *
 * prox_logistic(X, n, p, Y, K, sw, l1, l2, fit_intercept, max_iter, tol, W0) -> (W f64[K*(p+1)], n_iter)
 *   Accelerated proximal gradient (FISTA with backtracking and restarts) for multinomial (K > 1 columns of Y one-hot)
 *   or binary (K == 1, Y in {0, 1}) logistic regression with an elastic-net penalty; the intercept is not penalised.
 *   Objective: sum_i sw_i loss_i + l1 ||W||_1 + 0.5 l2 ||W||^2.
 */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static int getbuf(PyObject *o, Py_buffer *b, Py_ssize_t need, const char *what) {
    if (PyObject_GetBuffer(o, b, PyBUF_C_CONTIGUOUS) < 0) return -1;
    if (b->len < need) { PyBuffer_Release(b); PyErr_Format(PyExc_ValueError, "%s buffer too small", what); return -1; }
    return 0;
}

static inline uint64_t rng_next(uint64_t *s) {            /* splitmix64 */
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL; z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL; return z ^ (z >> 31);
}

/* ------------------------------------------------------------------ elastic net coordinate descent */
static PyObject *py_enet_cd(PyObject *self, PyObject *args) {
    PyObject *xo, *yo, *wo; Py_ssize_t n, p; double l1, l2, tol; int max_iter, positive, rnd; unsigned long long seed;
    if (!PyArg_ParseTuple(args, "OnnOddidiiKO", &xo, &n, &p, &yo, &l1, &l2, &max_iter, &tol, &positive, &rnd, &seed, &wo)) return NULL;
    Py_buffer bx, by, bw; bw.obj = NULL;
    if (getbuf(xo, &bx, n * p * (Py_ssize_t)sizeof(double), "X") < 0) return NULL;
    if (getbuf(yo, &by, n * (Py_ssize_t)sizeof(double), "y") < 0) { PyBuffer_Release(&bx); return NULL; }
    if (wo != Py_None && getbuf(wo, &bw, p * (Py_ssize_t)sizeof(double), "w0") < 0) { PyBuffer_Release(&bx); PyBuffer_Release(&by); return NULL; }
    PyObject *out = PyBytes_FromStringAndSize(NULL, p * (Py_ssize_t)sizeof(double));
    double *R = malloc((size_t)(n + 1) * sizeof(double)), *nc = malloc((size_t)(p + 1) * sizeof(double)), *XtA = malloc((size_t)(p + 1) * sizeof(double));
    double gap = INFINITY, tol_used = tol; int it = 0;
    if (!out || !R || !nc || !XtA) { Py_XDECREF(out); free(R); free(nc); free(XtA); PyBuffer_Release(&bx); PyBuffer_Release(&by); if (bw.obj) PyBuffer_Release(&bw); return PyErr_NoMemory(); }
    double *w = (double *)PyBytes_AS_STRING(out); const double *X = bx.buf, *y = by.buf;
    if (bw.obj) memcpy(w, bw.buf, (size_t)p * sizeof(double)); else memset(w, 0, (size_t)p * sizeof(double));
    Py_BEGIN_ALLOW_THREADS
    uint64_t rs = seed;
    double yy = 0; for (Py_ssize_t i = 0; i < n; i++) { R[i] = y[i]; yy += y[i] * y[i]; }
    for (Py_ssize_t j = 0; j < p; j++) { const double *xj = X + j * n; double s = 0;
        for (Py_ssize_t i = 0; i < n; i++) s += xj[i] * xj[i]; nc[j] = s;
        if (w[j] != 0) for (Py_ssize_t i = 0; i < n; i++) R[i] -= w[j] * xj[i]; }
    tol_used = tol * yy;
    if (p == 0) { gap = 0; }
    for (it = 0; it < max_iter && p > 0; it++) {
        double wmax = 0, dmax = 0;
        for (Py_ssize_t jj = 0; jj < p; jj++) {
            Py_ssize_t j = rnd ? (Py_ssize_t)(rng_next(&rs) % (uint64_t)p) : jj;
            if (nc[j] == 0) continue;
            const double *xj = X + j * n; double wo_ = w[j];
            if (wo_ != 0) for (Py_ssize_t i = 0; i < n; i++) R[i] += wo_ * xj[i];
            double tmp = 0; for (Py_ssize_t i = 0; i < n; i++) tmp += xj[i] * R[i];
            double nw;
            if (positive && tmp < 0) nw = 0;
            else { double a = fabs(tmp) - l1; nw = a > 0 ? (tmp > 0 ? a : -a) / (nc[j] + l2) : 0; }
            w[j] = nw;
            if (nw != 0) for (Py_ssize_t i = 0; i < n; i++) R[i] -= nw * xj[i];
            double dw = fabs(nw - wo_); if (dw > dmax) dmax = dw;
            if (fabs(nw) > wmax) wmax = fabs(nw);
        }
        if (wmax == 0 || dmax / wmax < tol || it == max_iter - 1) {
            double dual = 0, rn2 = 0, wn2 = 0, l1n = 0, ry = 0;
            for (Py_ssize_t j = 0; j < p; j++) { const double *xj = X + j * n; double s = 0;
                for (Py_ssize_t i = 0; i < n; i++) s += xj[i] * R[i];
                XtA[j] = s - l2 * w[j];
                double v = positive ? XtA[j] : fabs(XtA[j]); if (v > dual) dual = v;
                wn2 += w[j] * w[j]; l1n += fabs(w[j]); }
            for (Py_ssize_t i = 0; i < n; i++) { rn2 += R[i] * R[i]; ry += R[i] * y[i]; }
            double cst;
            if (dual > l1) { cst = l1 / dual; gap = 0.5 * (rn2 + rn2 * cst * cst); }
            else { cst = 1.0; gap = rn2; }
            gap += l1 * l1n - cst * ry + 0.5 * l2 * (1 + cst * cst) * wn2;
            if (gap < tol_used) { it++; break; }
        }
    }
    Py_END_ALLOW_THREADS
    free(R); free(nc); free(XtA);
    PyBuffer_Release(&bx); PyBuffer_Release(&by); if (bw.obj) PyBuffer_Release(&bw);
    return Py_BuildValue("(Nddi)", out, gap, tol_used, it);
}

/* ------------------------------------------------------------------ SGD */
static double sgd_loss(int loss, double z, double y, double eps) {
    double r;
    switch (loss) {
    case 0: r = 1 - z * y; return r > 0 ? r : 0;
    case 1: r = z * y; return r > 18 ? exp(-r) : r < -18 ? -r : log1p(exp(-r));
    case 2: r = z * y; return r >= 1 ? 0 : r >= -1 ? (1 - r) * (1 - r) : -4 * r;
    case 3: r = 1 - z * y; return r > 0 ? r * r : 0;
    case 4: r = -z * y; return r > 0 ? r : 0;
    case 5: r = z - y; return 0.5 * r * r;
    case 6: r = fabs(y - z); return r <= eps ? 0.5 * r * r : eps * r - 0.5 * eps * eps;
    case 7: r = fabs(y - z) - eps; return r > 0 ? r : 0;
    case 8: r = fabs(y - z) - eps; return r > 0 ? r * r : 0;
    }
    return 0;
}
/* derivative of the loss with respect to z */
static double sgd_dloss(int loss, double z, double y, double eps) {
    double r;
    switch (loss) {
    case 0: return z * y <= 1 ? -y : 0;
    case 1: r = z * y; if (r > 18) return exp(-r) * -y; if (r < -18) return -y; return -y / (exp(r) + 1);
    case 2: r = z * y; return r >= 1 ? 0 : r >= -1 ? -2 * (1 - r) * y : -4 * y;
    case 3: r = 1 - z * y; return r > 0 ? -2 * r * y : 0;
    case 4: return z * y <= 0 ? -y : 0;
    case 5: return z - y;
    case 6: r = z - y; return fabs(r) <= eps ? r : r > 0 ? eps : -eps;
    case 7: return y - z > eps ? -1 : z - y > eps ? 1 : 0;
    case 8: r = y - z; return r > eps ? -2 * (r - eps) : r < -eps ? 2 * (-r - eps) : 0;
    }
    return 0;
}

static PyObject *py_sgd(PyObject *self, PyObject *args) {
    PyObject *xo, *yo, *swo, *w0o, *vmo; Py_ssize_t n, p;
    int loss, penalty, lr, max_iter, nnc, shuffle, fit_int, average; unsigned long long seed;
    double alpha, l1r, C, eta0, power_t, eps, tol, b0, t0;
    if (!PyArg_ParseTuple(args, "OnnOOiidddidddidiiKiiOdOd", &xo, &n, &p, &yo, &swo, &loss, &penalty, &alpha, &l1r, &C, &lr,
                          &eta0, &power_t, &eps, &max_iter, &tol, &nnc, &shuffle, &seed, &fit_int, &average, &w0o, &b0, &vmo, &t0)) return NULL;
    Py_buffer bx, by, bs, bw, bv; bs.obj = bw.obj = bv.obj = NULL;
    if (getbuf(xo, &bx, n * p * (Py_ssize_t)sizeof(double), "X") < 0) return NULL;
    if (getbuf(yo, &by, n * (Py_ssize_t)sizeof(double), "y") < 0) { PyBuffer_Release(&bx); return NULL; }
    if (swo != Py_None && getbuf(swo, &bs, n * (Py_ssize_t)sizeof(double), "sw") < 0) goto fail;
    if (w0o != Py_None && getbuf(w0o, &bw, p * (Py_ssize_t)sizeof(double), "w0") < 0) goto fail;
    if (vmo != Py_None && getbuf(vmo, &bv, n, "vmask") < 0) goto fail;
    {
    PyObject *wout = PyBytes_FromStringAndSize(NULL, p * (Py_ssize_t)sizeof(double));
    PyObject *aout = PyBytes_FromStringAndSize(NULL, p * (Py_ssize_t)sizeof(double));
    Py_ssize_t *order = malloc((size_t)(n + 1) * sizeof(Py_ssize_t));
    double *q = (penalty >= 2) ? calloc((size_t)(p + 1), sizeof(double)) : NULL;
    double *best_w = malloc((size_t)(p + 1) * sizeof(double));
    if (!wout || !aout || !order || (penalty >= 2 && !q) || !best_w) {
        Py_XDECREF(wout); Py_XDECREF(aout); free(order); free(q); free(best_w); PyErr_NoMemory(); goto fail; }
    double *w = (double *)PyBytes_AS_STRING(wout), *aw = (double *)PyBytes_AS_STRING(aout);
    const double *X = bx.buf, *Y = by.buf, *SW = bs.obj ? bs.buf : NULL; const char *VM = bv.obj ? bv.buf : NULL;
    if (bw.obj) memcpy(w, bw.buf, (size_t)p * sizeof(double)); else memset(w, 0, (size_t)p * sizeof(double));
    memset(aw, 0, (size_t)p * sizeof(double));
    double b = b0, ab = 0, t = t0 > 0 ? t0 : 1.0, u = 0, best_b = b, best_ab = 0;
    double best_loss = INFINITY, best_score = -INFINITY; int no_imp = 0, epoch = 0;
    double l1 = (penalty == 2) ? 1.0 : (penalty == 3) ? l1r : 0.0;
    double l2 = (penalty == 1) ? 1.0 : (penalty == 3) ? 1.0 - l1r : 0.0;
    double optimal_init = 0;
    double eta = eta0;
    Py_ssize_t nt = 0, nvalid = 0;
    for (Py_ssize_t i = 0; i < n; i++) { if (VM && VM[i]) nvalid++; else order[nt++] = i; }
    if (lr == 1) {                                            /* scikit-learn's heuristic for the optimal schedule */
        double typw = sqrt(1.0 / sqrt(alpha));
        double d = fabs(sgd_dloss(loss, -typw, 1.0, eps)); double ie = typw / (d > 1 ? d : 1);
        optimal_init = 1.0 / (ie * alpha);
    }
    uint64_t rs = seed;
    int avg_started = 0; double avg_count = 0;
    Py_BEGIN_ALLOW_THREADS
    for (epoch = 0; epoch < max_iter; epoch++) {
        if (shuffle) for (Py_ssize_t i = nt - 1; i > 0; i--) { Py_ssize_t j = (Py_ssize_t)(rng_next(&rs) % (uint64_t)(i + 1)); Py_ssize_t tmp = order[i]; order[i] = order[j]; order[j] = tmp; }
        double sumloss = 0;
        for (Py_ssize_t ii = 0; ii < nt; ii++) {
            Py_ssize_t i = order[ii]; const double *x = X + i * p; double yi = Y[i], swi = SW ? SW[i] : 1.0;
            double z = b; for (Py_ssize_t j = 0; j < p; j++) z += w[j] * x[j];
            if (lr == 1) eta = 1.0 / (alpha * (optimal_init + t - 1));
            else if (lr == 2) eta = eta0 / pow(t, power_t);
            sumloss += sgd_loss(loss, z, yi, eps);
            double upd;
            if (lr >= 4) {                                     /* passive-aggressive */
                double nx = 0; for (Py_ssize_t j = 0; j < p; j++) nx += x[j] * x[j];
                if (fit_int) nx += 1;
                double lv = (loss <= 4) ? (1 - z * yi > 0 ? 1 - z * yi : 0) : (fabs(yi - z) - eps > 0 ? fabs(yi - z) - eps : 0);
                if (lv == 0 || nx == 0) upd = 0;
                else {
                    double step = lr == 4 ? lv / nx : lv / (nx + 0.5 / C);
                    if (lr == 4 && step > C) step = C;
                    step *= swi;
                    double dir = (loss <= 4) ? yi : (yi - z > 0 ? 1 : -1);
                    upd = step * dir;
                }
            } else {
                double dl = sgd_dloss(loss, z, yi, eps);
                if (dl > 1e12) dl = 1e12; if (dl < -1e12) dl = -1e12;
                upd = -eta * dl * swi;
            }
            if (l2 > 0 && lr < 4) { double s = 1.0 - (1.0 - (penalty == 3 ? l1r : 0.0)) * eta * alpha;
                if (penalty == 1) s = 1.0 - eta * alpha;
                if (s < 1e-9) s = 1e-9;
                for (Py_ssize_t j = 0; j < p; j++) w[j] *= s; }
            if (upd != 0) { for (Py_ssize_t j = 0; j < p; j++) w[j] += upd * x[j]; if (fit_int) b += upd; }
            if (l1 > 0 && lr < 4) {                            /* cumulative L1 truncation (Tsuruoka et al.) */
                u += l1 * eta * alpha;
                for (Py_ssize_t j = 0; j < p; j++) { double z0 = w[j];
                    if (w[j] > 0) { double v = w[j] - (u + q[j]); w[j] = v > 0 ? v : 0; }
                    else if (w[j] < 0) { double v = w[j] + (u - q[j]); w[j] = v < 0 ? v : 0; }
                    q[j] += w[j] - z0; }
            }
            if (average > 0 && t >= average) {
                if (!avg_started) { avg_started = 1; avg_count = 0; }
                avg_count += 1; double mu = 1.0 / avg_count;
                for (Py_ssize_t j = 0; j < p; j++) aw[j] += (w[j] - aw[j]) * mu;
                ab += (b - ab) * mu;
            }
            t += 1;
        }
        /* stopping */
        if (tol > -INFINITY && !isnan(tol)) {
            if (VM && nvalid) {
                const double *uw = (average > 0 && avg_started) ? aw : w; double ub = (average > 0 && avg_started) ? ab : b;
                double sc = 0;
                for (Py_ssize_t i = 0; i < n; i++) if (VM[i]) { const double *x = X + i * p; double z = ub;
                    for (Py_ssize_t j = 0; j < p; j++) z += uw[j] * x[j];
                    sc += (loss <= 4) ? ((z > 0 ? 1.0 : -1.0) == Y[i] ? 1.0 : 0.0) : -(z - Y[i]) * (z - Y[i]); }
                sc /= (double)nvalid;
                if (sc > best_score + tol) no_imp = 0; else no_imp++;
                if (sc > best_score) { best_score = sc; memcpy(best_w, uw, (size_t)p * sizeof(double)); best_b = ub; best_ab = ab; }
            } else {
                if (sumloss > best_loss - tol * (double)nt) no_imp++; else no_imp = 0;
                if (sumloss < best_loss) best_loss = sumloss;
            }
            if (no_imp >= nnc) { epoch++; break; }
        }
        if (lr == 3 && no_imp >= nnc) { }
        if (lr == 3 && no_imp > 0 && eta > 1e-6) { eta /= 5; }
        if (!isfinite(b)) break;
    }
    Py_END_ALLOW_THREADS
    (void)best_ab;
    if (VM && nvalid && best_score > -INFINITY) {        /* restore the best validation model */
        if (average > 0 && avg_started) { memcpy(aw, best_w, (size_t)p * sizeof(double)); ab = best_b; }
        else { memcpy(w, best_w, (size_t)p * sizeof(double)); b = best_b; }
    }
    free(order); free(q); free(best_w);
    PyBuffer_Release(&bx); PyBuffer_Release(&by); if (bs.obj) PyBuffer_Release(&bs); if (bw.obj) PyBuffer_Release(&bw); if (bv.obj) PyBuffer_Release(&bv);
    if (!isfinite(b)) { Py_DECREF(wout); Py_DECREF(aout); PyErr_SetString(PyExc_ValueError, "SGD diverged (floating-point overflow); scale the inputs or lower eta0."); return NULL; }
    return Py_BuildValue("(NdidNd)", wout, b, epoch, t, aout, ab);
    }
fail:
    PyBuffer_Release(&bx); PyBuffer_Release(&by); if (bs.obj) PyBuffer_Release(&bs); if (bw.obj) PyBuffer_Release(&bw); if (bv.obj) PyBuffer_Release(&bv);
    return NULL;
}

/* ------------------------------------------------------------------ proximal logistic regression */
/* value and gradient of the smooth part (weighted logistic loss + 0.5 l2 ||W||^2); W is K x (p+1), last column intercept */
static double logit_fg(const double *X, Py_ssize_t n, Py_ssize_t p, const double *Y, int K, const double *SW, double l2,
                       const double *W, double *G, double *Z, int fit_int) {
    Py_ssize_t q = p + 1; int KK = K; double f = 0;
    memset(G, 0, (size_t)(KK * q) * sizeof(double));
    #pragma omp parallel if (n * p * K > 200000)
    {
        double *g = calloc((size_t)(KK * q), sizeof(double)); double fl = 0;
        Py_ssize_t i;
        #pragma omp for schedule(static)
        for (i = 0; i < n; i++) {
            const double *x = X + i * p; double *z = Z + i * (KK > 1 ? KK : 1); double sw = SW ? SW[i] : 1.0;
            for (int k = 0; k < KK; k++) { const double *wk = W + k * q; double s = fit_int ? wk[p] : 0; for (Py_ssize_t j = 0; j < p; j++) s += wk[j] * x[j]; z[k] = s; }
            if (KK == 1) {
                double y = Y[i], s = z[0];
                fl += sw * (s > 0 ? s - y * s + log1p(exp(-s)) : -y * s + log1p(exp(s)));
                double pr = s >= 0 ? 1.0 / (1.0 + exp(-s)) : exp(s) / (1.0 + exp(s));
                double r = sw * (pr - y);
                if (g) { for (Py_ssize_t j = 0; j < p; j++) g[j] += r * x[j]; g[p] += r; }
            } else {
                double mx = z[0]; for (int k = 1; k < KK; k++) if (z[k] > mx) mx = z[k];
                double se = 0; for (int k = 0; k < KK; k++) se += exp(z[k] - mx);
                double lse = mx + log(se);
                for (int k = 0; k < KK; k++) {
                    double y = Y[i * KK + k]; fl += sw * y * (lse - z[k]);
                    double r = sw * (exp(z[k] - lse) - y);
                    if (g) { double *gk = g + k * q; for (Py_ssize_t j = 0; j < p; j++) gk[j] += r * x[j]; gk[p] += r; }
                }
            }
        }
        #pragma omp critical
        { f += fl; if (g) for (Py_ssize_t t = 0; t < KK * q; t++) G[t] += g[t]; }
        free(g);
    }
    for (int k = 0; k < KK; k++) { const double *wk = W + k * q; double *gk = G + k * q;
        for (Py_ssize_t j = 0; j < p; j++) { f += 0.5 * l2 * wk[j] * wk[j]; gk[j] += l2 * wk[j]; }
        if (!fit_int) gk[p] = 0; }
    return f;
}

static PyObject *py_prox_logistic(PyObject *self, PyObject *args) {
    PyObject *xo, *yo, *swo, *wo; Py_ssize_t n, p; int K, fit_int, max_iter; double l1, l2, tol;
    if (!PyArg_ParseTuple(args, "OnnOiOddiidO", &xo, &n, &p, &yo, &K, &swo, &l1, &l2, &fit_int, &max_iter, &tol, &wo)) return NULL;
    Py_ssize_t q = p + 1, m = (Py_ssize_t)K * q;
    Py_buffer bx, by, bs, bw; bs.obj = bw.obj = NULL;
    if (getbuf(xo, &bx, n * p * (Py_ssize_t)sizeof(double), "X") < 0) return NULL;
    if (getbuf(yo, &by, n * (K > 1 ? K : 1) * (Py_ssize_t)sizeof(double), "Y") < 0) { PyBuffer_Release(&bx); return NULL; }
    if (swo != Py_None && getbuf(swo, &bs, n * (Py_ssize_t)sizeof(double), "sw") < 0) { PyBuffer_Release(&bx); PyBuffer_Release(&by); return NULL; }
    if (wo != Py_None && getbuf(wo, &bw, m * (Py_ssize_t)sizeof(double), "W0") < 0) { PyBuffer_Release(&bx); PyBuffer_Release(&by); if (bs.obj) PyBuffer_Release(&bs); return NULL; }
    PyObject *out = PyBytes_FromStringAndSize(NULL, m * (Py_ssize_t)sizeof(double));
    double *Yv = malloc((size_t)(m + 1) * sizeof(double)), *G = malloc((size_t)(m + 1) * sizeof(double)), *Wp = malloc((size_t)(m + 1) * sizeof(double)),
           *Gt = malloc((size_t)(m + 1) * sizeof(double)), *Wn = malloc((size_t)(m + 1) * sizeof(double)),
           *Z = malloc((size_t)(n * (K > 1 ? K : 1) + 1) * sizeof(double));
    int it = 0;
    if (!out || !Yv || !G || !Wp || !Gt || !Wn || !Z) { Py_XDECREF(out); out = NULL; PyErr_NoMemory(); goto done; }
    {
    double *W = (double *)PyBytes_AS_STRING(out);
    const double *X = bx.buf, *Y = by.buf, *SW = bs.obj ? bs.buf : NULL;
    if (bw.obj) memcpy(W, bw.buf, (size_t)m * sizeof(double)); else memset(W, 0, (size_t)m * sizeof(double));
    Py_BEGIN_ALLOW_THREADS
    /* step size from a bound on the Lipschitz constant, refined by backtracking */
    double sw_tot = 0, xmax = 0;
    for (Py_ssize_t i = 0; i < n; i++) { double s = 1; const double *x = X + i * p; for (Py_ssize_t j = 0; j < p; j++) s += x[j] * x[j]; double sw = SW ? SW[i] : 1; sw_tot += sw; if (s * sw > xmax) xmax = s * sw; }
    (void)xmax;
    double L = 1.0;
    memcpy(Yv, W, (size_t)m * sizeof(double)); memcpy(Wp, W, (size_t)m * sizeof(double));
    double tk = 1.0, fprev = INFINITY;
    for (it = 0; it < max_iter; it++) {
        double fy = logit_fg(X, n, p, Y, K, SW, l2, Yv, G, Z, fit_int);
        /* backtracking: find L with F(prox(y - g/L)) <= f(y) + <g, d> + L/2 |d|^2 */
        double fn;
        for (int bt = 0; bt < 60; bt++) {
            double thr = l1 / L;
            for (int k = 0; k < K; k++) for (Py_ssize_t j = 0; j < q; j++) { Py_ssize_t t = k * q + j; double v = Yv[t] - G[t] / L;
                if (j < p && thr > 0) v = v > thr ? v - thr : v < -thr ? v + thr : 0;
                if (j == p && !fit_int) v = 0;
                Wn[t] = v; }
            fn = logit_fg(X, n, p, Y, K, SW, l2, Wn, Gt, Z, fit_int);
            double lin = 0, sq = 0; for (Py_ssize_t t = 0; t < m; t++) { double dd = Wn[t] - Yv[t]; lin += G[t] * dd; sq += dd * dd; }
            if (fn <= fy + lin + 0.5 * L * sq + 1e-12 * fabs(fy)) break;
            L *= 2.0;
        }
        double pen = 0; for (int k = 0; k < K; k++) for (Py_ssize_t j = 0; j < p; j++) pen += fabs(Wn[k * q + j]);
        double Fn = fn + l1 * pen;
        /* restart momentum when the objective goes up */
        if (Fn > fprev) { tk = 1.0; memcpy(Yv, W, (size_t)m * sizeof(double)); fprev = INFINITY; continue; }
        double dmax = 0, wmax = 0;
        for (Py_ssize_t t = 0; t < m; t++) { double dd = fabs(Wn[t] - W[t]); if (dd > dmax) dmax = dd; if (fabs(Wn[t]) > wmax) wmax = fabs(Wn[t]); }
        double tn = 0.5 * (1 + sqrt(1 + 4 * tk * tk)), mom = (tk - 1) / tn;
        for (Py_ssize_t t = 0; t < m; t++) { Wp[t] = W[t]; W[t] = Wn[t]; Yv[t] = Wn[t] + mom * (Wn[t] - Wp[t]); }
        tk = tn;
        double rel = fprev < INFINITY ? (fprev - Fn) / (fabs(Fn) > 1 ? fabs(Fn) : 1) : INFINITY;
        fprev = Fn;
        if (dmax <= tol * (wmax > 1 ? wmax : 1) && rel < tol * 1e-2) { it++; break; }
        L *= 0.9;                                            /* let the step grow again */
        (void)sw_tot;
    }
    Py_END_ALLOW_THREADS
    }
done:
    free(Yv); free(G); free(Wp); free(Gt); free(Wn); free(Z);
    PyBuffer_Release(&bx); PyBuffer_Release(&by); if (bs.obj) PyBuffer_Release(&bs); if (bw.obj) PyBuffer_Release(&bw);
    if (!out) return NULL;
    return Py_BuildValue("(Ni)", out, it);
}

/* ------------------------------------------------------------------ LIBLINEAR dual coordinate descent */
/* linear_svc(X, n, p, y(+-1), Cp, Cn, loss(1 hinge, 2 squared hinge), bias, tol, max_iter, seed) -> (w f64[p+1], n_iter)
 * (Hsieh et al. 2008, liblinear solve_l2r_l1l2_svc with shrinking). bias > 0 appends a constant feature of that value. */
static PyObject *py_linear_svc(PyObject *self, PyObject *args) {
    PyObject *xo, *yo; Py_ssize_t n, p; double Cp, Cn, bias, eps; int loss, max_iter; unsigned long long seed;
    if (!PyArg_ParseTuple(args, "OnnOddiddiK", &xo, &n, &p, &yo, &Cp, &Cn, &loss, &bias, &eps, &max_iter, &seed)) return NULL;
    Py_buffer bx, by;
    if (getbuf(xo, &bx, n * p * (Py_ssize_t)sizeof(double), "X") < 0) return NULL;
    if (getbuf(yo, &by, n * (Py_ssize_t)sizeof(double), "y") < 0) { PyBuffer_Release(&bx); return NULL; }
    PyObject *out = PyBytes_FromStringAndSize(NULL, (p + 1) * (Py_ssize_t)sizeof(double));
    double *alpha = calloc((size_t)n + 1, sizeof(double)), *QD = malloc(((size_t)n + 1) * sizeof(double));
    Py_ssize_t *idx = malloc(((size_t)n + 1) * sizeof(Py_ssize_t)); int it = 0;
    if (!out || !alpha || !QD || !idx) { Py_XDECREF(out); free(alpha); free(QD); free(idx); PyBuffer_Release(&bx); PyBuffer_Release(&by); return PyErr_NoMemory(); }
    double *w = (double *)PyBytes_AS_STRING(out); const double *X = bx.buf, *Y = by.buf;
    Py_BEGIN_ALLOW_THREADS
    memset(w, 0, (size_t)(p + 1) * sizeof(double));
    uint64_t rs = seed;
    for (Py_ssize_t i = 0; i < n; i++) {
        double Ci = Y[i] > 0 ? Cp : Cn, Dii = loss == 2 ? 0.5 / Ci : 0.0;
        const double *x = X + i * p; double s = bias * bias; for (Py_ssize_t j = 0; j < p; j++) s += x[j] * x[j];
        QD[i] = s + Dii; idx[i] = i; }
    Py_ssize_t active = n; double PGmax_old = INFINITY, PGmin_old = -INFINITY;
    for (it = 0; it < max_iter; it++) {
        double PGmax = -INFINITY, PGmin = INFINITY;
        for (Py_ssize_t a = 0; a < active; a++) { Py_ssize_t b = a + (Py_ssize_t)(rng_next(&rs) % (uint64_t)(active - a)); Py_ssize_t t = idx[a]; idx[a] = idx[b]; idx[b] = t; }
        for (Py_ssize_t s = 0; s < active; s++) {
            Py_ssize_t i = idx[s]; const double *x = X + i * p; double yi = Y[i];
            double Ci = yi > 0 ? Cp : Cn, U = loss == 2 ? INFINITY : Ci, Dii = loss == 2 ? 0.5 / Ci : 0.0;
            double wx = w[p] * bias; for (Py_ssize_t j = 0; j < p; j++) wx += w[j] * x[j];
            double G = yi * wx - 1 + alpha[i] * Dii, PG = 0;
            if (alpha[i] == 0) { if (G > PGmax_old) { active--; idx[s] = idx[active]; idx[active] = i; s--; continue; } else if (G < 0) PG = G; }
            else if (alpha[i] == U) { if (G < PGmin_old) { active--; idx[s] = idx[active]; idx[active] = i; s--; continue; } else if (G > 0) PG = G; }
            else PG = G;
            if (PG > PGmax) PGmax = PG; if (PG < PGmin) PGmin = PG;
            if (fabs(PG) > 1e-12) {
                double ao = alpha[i]; double an = ao - G / QD[i]; an = an < 0 ? 0 : an > U ? U : an; alpha[i] = an;
                double d = (an - ao) * yi;
                if (d != 0) { for (Py_ssize_t j = 0; j < p; j++) w[j] += d * x[j]; w[p] += d * bias; }
            }
        }
        if (PGmax - PGmin <= eps) {
            if (active == n) { it++; break; }
            active = n; PGmax_old = INFINITY; PGmin_old = -INFINITY; continue;
        }
        PGmax_old = PGmax <= 0 ? INFINITY : PGmax; PGmin_old = PGmin >= 0 ? -INFINITY : PGmin;
    }
    Py_END_ALLOW_THREADS
    free(alpha); free(QD); free(idx); PyBuffer_Release(&bx); PyBuffer_Release(&by);
    return Py_BuildValue("(Ni)", out, it);
}

/* linear_svr(X, n, p, y, C, epsilon, loss(1 epsilon_insensitive, 2 squared), bias, tol, max_iter, seed) -> (w f64[p+1], n_iter)
 * (Ho & Lin 2012, liblinear solve_l2r_l1l2_svr). */
static PyObject *py_linear_svr(PyObject *self, PyObject *args) {
    PyObject *xo, *yo; Py_ssize_t n, p; double C, pe, bias, eps; int loss, max_iter; unsigned long long seed;
    if (!PyArg_ParseTuple(args, "OnnOddiddiK", &xo, &n, &p, &yo, &C, &pe, &loss, &bias, &eps, &max_iter, &seed)) return NULL;
    Py_buffer bx, by;
    if (getbuf(xo, &bx, n * p * (Py_ssize_t)sizeof(double), "X") < 0) return NULL;
    if (getbuf(yo, &by, n * (Py_ssize_t)sizeof(double), "y") < 0) { PyBuffer_Release(&bx); return NULL; }
    PyObject *out = PyBytes_FromStringAndSize(NULL, (p + 1) * (Py_ssize_t)sizeof(double));
    double *beta = calloc((size_t)n + 1, sizeof(double)), *QD = malloc(((size_t)n + 1) * sizeof(double));
    Py_ssize_t *idx = malloc(((size_t)n + 1) * sizeof(Py_ssize_t)); int it = 0;
    if (!out || !beta || !QD || !idx) { Py_XDECREF(out); free(beta); free(QD); free(idx); PyBuffer_Release(&bx); PyBuffer_Release(&by); return PyErr_NoMemory(); }
    double *w = (double *)PyBytes_AS_STRING(out); const double *X = bx.buf, *Y = by.buf;
    Py_BEGIN_ALLOW_THREADS
    memset(w, 0, (size_t)(p + 1) * sizeof(double));
    uint64_t rs = seed;
    double lam = loss == 2 ? 0.5 / C : 0.0, upper = loss == 2 ? INFINITY : C;
    for (Py_ssize_t i = 0; i < n; i++) { const double *x = X + i * p; double s = bias * bias; for (Py_ssize_t j = 0; j < p; j++) s += x[j] * x[j]; QD[i] = s; idx[i] = i; }
    Py_ssize_t active = n; double Gmax_old = INFINITY, Gnorm1_init = -1;
    for (it = 0; it < max_iter; it++) {
        double Gmax = 0, Gnorm1 = 0;
        for (Py_ssize_t a = 0; a < active; a++) { Py_ssize_t b = a + (Py_ssize_t)(rng_next(&rs) % (uint64_t)(active - a)); Py_ssize_t t = idx[a]; idx[a] = idx[b]; idx[b] = t; }
        for (Py_ssize_t s = 0; s < active; s++) {
            Py_ssize_t i = idx[s]; const double *x = X + i * p;
            double wx = w[p] * bias; for (Py_ssize_t j = 0; j < p; j++) wx += w[j] * x[j];
            double G = -Y[i] + lam * beta[i] + wx, H = QD[i] + lam, Gp = G + pe, Gn = G - pe, viol = 0, bi = beta[i];
            if (bi == 0) {
                if (Gp < 0) viol = -Gp; else if (Gn > 0) viol = Gn;
                else if (Gp > Gmax_old && Gn < -Gmax_old) { active--; idx[s] = idx[active]; idx[active] = i; s--; continue; }
            } else if (bi >= upper) {
                if (Gp > 0) viol = Gp; else if (Gp < -Gmax_old) { active--; idx[s] = idx[active]; idx[active] = i; s--; continue; }
            } else if (bi <= -upper) {
                if (Gn < 0) viol = -Gn; else if (Gn > Gmax_old) { active--; idx[s] = idx[active]; idx[active] = i; s--; continue; }
            } else if (bi > 0) viol = fabs(Gp); else viol = fabs(Gn);
            if (viol > Gmax) Gmax = viol; Gnorm1 += viol;
            double d;
            if (Gp < H * bi) d = -Gp / H; else if (Gn > H * bi) d = -Gn / H; else d = -bi;
            if (fabs(d) < 1e-12) continue;
            double nb = bi + d; nb = nb < -upper ? -upper : nb > upper ? upper : nb; d = nb - bi; beta[i] = nb;
            if (d != 0) { for (Py_ssize_t j = 0; j < p; j++) w[j] += d * x[j]; w[p] += d * bias; }
        }
        if (it == 0) Gnorm1_init = Gnorm1;
        if (Gnorm1 <= eps * Gnorm1_init) {
            if (active == n) { it++; break; }
            active = n; Gmax_old = INFINITY; continue;
        }
        Gmax_old = Gmax;
    }
    Py_END_ALLOW_THREADS
    free(beta); free(QD); free(idx); PyBuffer_Release(&bx); PyBuffer_Release(&by);
    return Py_BuildValue("(Ni)", out, it);
}

static PyMethodDef methods[] = {
    {"linear_svc", py_linear_svc, METH_VARARGS, "Linear SVC by dual coordinate descent."},
    {"linear_svr", py_linear_svr, METH_VARARGS, "Linear SVR by dual coordinate descent."},
    {"enet_cd", py_enet_cd, METH_VARARGS, "Elastic-net coordinate descent."},
    {"sgd", py_sgd, METH_VARARGS, "Plain SGD for linear models."},
    {"prox_logistic", py_prox_logistic, METH_VARARGS, "Elastic-net logistic regression by accelerated proximal gradient."},
    {NULL, NULL, 0, NULL}
};
static struct PyModuleDef mod = {PyModuleDef_HEAD_INIT, "_vp_lin", "Linear model solvers for vectorphile.", -1, methods};
PyMODINIT_FUNC PyInit__vp_lin(void) { return PyModule_Create(&mod); }
