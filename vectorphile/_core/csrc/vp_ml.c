/* vp_ml: native solvers for vectorphile's classical models.
 *
 * logreg(X, y, sw, n, p, K, C, fit_intercept, max_iter, tol) -> (coef bytes, iterations)
 *   L2-regularised logistic regression, the scikit-learn objective  C * sum_i sw_i * loss_i + 0.5 * ||W||^2  (intercept not
 *   penalised). K == 2 uses one logit (sigmoid); K > 2 the multinomial softmax. Minimised with L-BFGS (m = 10) and a
 *   backtracking Armijo line search. coef holds K' rows of p + 1 float64 (weights, then intercept), K' = 1 when K == 2.
 *
 * svm(X, y, n, p, task, kernel, gamma, coef0, degree, C, C_negative, epsilon, tol, max_iter, cache_mb) -> (coef bytes, b, iterations)
 *   SMO with second-order working-set selection (Fan, Chen & Lin 2005, the libsvm solver). task 0: C-SVC, y in {-1, +1};
 *   task 1: epsilon-SVR; task 2: nu-SVC (epsilon carries nu, bounds 1, coefficients rescaled by 1/r);
 *   task 3: nu-SVR (epsilon carries nu); task 4: one-class SVM (epsilon carries nu, C must be 1, decision = coef.K + b). Kernels 0 linear, 1 rbf, 2 poly, 3 sigmoid. Returns one coefficient per training row
 *   (alpha_i * y_i, or alpha_i - alpha_i* for SVR); rows with coefficient 0 are not support vectors.
 *
 * kernel_decision(SV, coef, n_sv, X, n, p, kernel, gamma, coef0, degree, b) -> n float64 decision values.
 */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <float.h>

static int buf_d(PyObject *o, Py_buffer *b, Py_ssize_t need, const char *what) {
    if (PyObject_GetBuffer(o, b, PyBUF_C_CONTIGUOUS) < 0) return -1;
    if (b->len < need * (Py_ssize_t)sizeof(double)) { PyBuffer_Release(b); PyErr_Format(PyExc_ValueError, "%s buffer too small", what); return -1; }
    return 0;
}

/* ------------------------------------------------------------------ logistic regression */
typedef struct { const double *X, *y, *sw; Py_ssize_t n, p; int K, KK, fi; double C; double *Z; } LR;

/* objective and gradient at w (KK rows of p+1) */
static double lr_fg(LR *L, const double *w, double *g) {
    Py_ssize_t n = L->n, p = L->p, q = p + 1; int KK = L->KK;
    double f = 0.0;
    memset(g, 0, KK * q * sizeof(double));
    for (Py_ssize_t i = 0; i < n; i++) {
        const double *x = L->X + i * p; double s = L->sw ? L->sw[i] : 1.0; double *z = L->Z;
        for (int k = 0; k < KK; k++) { const double *wk = w + k * q; double a = L->fi ? wk[p] : 0.0; for (Py_ssize_t j = 0; j < p; j++) a += wk[j] * x[j]; z[k] = a; }
        int yi = (int)L->y[i];
        if (KK == 1) {
            double t = yi == 1 ? 1.0 : -1.0, m = t * z[0];
            double loss = m > 0 ? log1p(exp(-m)) : -m + log1p(exp(m));
            f += L->C * s * loss;
            double d = L->C * s * (-t / (1.0 + exp(m)));
            for (Py_ssize_t j = 0; j < p; j++) g[j] += d * x[j];
            if (L->fi) g[p] += d;
        } else {
            double mx = z[0]; for (int k = 1; k < KK; k++) if (z[k] > mx) mx = z[k];
            double se = 0.0; for (int k = 0; k < KK; k++) { z[k] = exp(z[k] - mx); se += z[k]; }
            f += L->C * s * (log(se) + mx - (log(z[yi]) + mx));
            for (int k = 0; k < KK; k++) {
                double d = L->C * s * (z[k] / se - (k == yi ? 1.0 : 0.0)); double *gk = g + k * q;
                for (Py_ssize_t j = 0; j < p; j++) gk[j] += d * x[j];
                if (L->fi) gk[p] += d;
            }
        }
    }
    for (int k = 0; k < KK; k++) for (Py_ssize_t j = 0; j < p; j++) { double v = w[k * q + j]; f += 0.5 * v * v; g[k * q + j] += v; }
    return f;
}

static PyObject *py_logreg(PyObject *self, PyObject *args) {
    PyObject *xo, *yo, *so; Py_ssize_t n, p; int K, fi, max_iter; double C, tol;
    if (!PyArg_ParseTuple(args, "OOOnnidiid", &xo, &yo, &so, &n, &p, &K, &C, &fi, &max_iter, &tol)) return NULL;
    Py_buffer bx, by, bs; int has_s = so != Py_None;
    if (buf_d(xo, &bx, n * p, "X") < 0) return NULL;
    if (buf_d(yo, &by, n, "y") < 0) { PyBuffer_Release(&bx); return NULL; }
    if (has_s && buf_d(so, &bs, n, "sample_weight") < 0) { PyBuffer_Release(&bx); PyBuffer_Release(&by); return NULL; }
    LR L = { bx.buf, by.buf, has_s ? bs.buf : NULL, n, p, K, K == 2 ? 1 : K, fi, C, NULL };
    int KK = L.KK, M = 10; Py_ssize_t D = KK * (p + 1);
    double *w = calloc(D, sizeof(double)), *g = malloc(D * sizeof(double)), *wn = malloc(D * sizeof(double)), *gn = malloc(D * sizeof(double)),
           *d = malloc(D * sizeof(double)), *S = malloc(M * D * sizeof(double)), *Y = malloc(M * D * sizeof(double)), *rho = malloc(M * sizeof(double)),
           *al = malloc(M * sizeof(double));
    L.Z = malloc(KK * sizeof(double));
    int it = 0;
    if (!w || !g || !wn || !gn || !d || !S || !Y || !rho || !al || !L.Z) { PyErr_NoMemory(); goto done; }
    Py_BEGIN_ALLOW_THREADS
    double f = lr_fg(&L, w, g); int stored = 0, head = 0;
    double g0 = 0; for (Py_ssize_t j = 0; j < D; j++) g0 = fmax(g0, fabs(g[j]));
    for (it = 0; it < max_iter; it++) {
        double gmax = 0; for (Py_ssize_t j = 0; j < D; j++) gmax = fmax(gmax, fabs(g[j]));
        if (gmax <= tol * fmax(1.0, g0) || gmax < 1e-10) break;
        /* two-loop recursion: d = -H g */
        for (Py_ssize_t j = 0; j < D; j++) d[j] = -g[j];
        for (int c = 0; c < stored; c++) { int k = (head - 1 - c + M) % M; double a = 0; for (Py_ssize_t j = 0; j < D; j++) a += S[k * D + j] * d[j]; a *= rho[k]; al[k] = a; for (Py_ssize_t j = 0; j < D; j++) d[j] -= a * Y[k * D + j]; }
        if (stored) { int k = (head - 1 + M) % M; double sy = 0, yy = 0; for (Py_ssize_t j = 0; j < D; j++) { sy += S[k * D + j] * Y[k * D + j]; yy += Y[k * D + j] * Y[k * D + j]; } double gam = sy / yy; for (Py_ssize_t j = 0; j < D; j++) d[j] *= gam; }
        else { double nrm = 0; for (Py_ssize_t j = 0; j < D; j++) nrm += g[j] * g[j]; nrm = sqrt(nrm); if (nrm > 0) for (Py_ssize_t j = 0; j < D; j++) d[j] /= nrm; }
        for (int c = stored - 1; c >= 0; c--) { int k = (head - 1 - c + M) % M; double b = 0; for (Py_ssize_t j = 0; j < D; j++) b += Y[k * D + j] * d[j]; b *= rho[k]; for (Py_ssize_t j = 0; j < D; j++) d[j] += S[k * D + j] * (al[k] - b); }
        double gd = 0; for (Py_ssize_t j = 0; j < D; j++) gd += g[j] * d[j];
        if (gd >= 0) { for (Py_ssize_t j = 0; j < D; j++) d[j] = -g[j]; gd = 0; for (Py_ssize_t j = 0; j < D; j++) gd -= g[j] * g[j]; stored = 0; }
        double step = 1.0, fn = 0; int ok = 0;
        for (int ls = 0; ls < 40; ls++) {
            for (Py_ssize_t j = 0; j < D; j++) wn[j] = w[j] + step * d[j];
            fn = lr_fg(&L, wn, gn);
            if (fn <= f + 1e-4 * step * gd) { ok = 1; break; }
            step *= 0.5;
        }
        if (!ok) break;
        double sy = 0; int k = head;
        for (Py_ssize_t j = 0; j < D; j++) { S[k * D + j] = wn[j] - w[j]; Y[k * D + j] = gn[j] - g[j]; sy += S[k * D + j] * Y[k * D + j]; }
        if (sy > 1e-12) { rho[k] = 1.0 / sy; head = (head + 1) % M; if (stored < M) stored++; }
        double df = f - fn;
        memcpy(w, wn, D * sizeof(double)); memcpy(g, gn, D * sizeof(double)); f = fn;
        if (df < 1e-12 * fmax(1.0, fabs(f))) { it++; break; }
    }
    Py_END_ALLOW_THREADS
    PyObject *res;
done:
    res = PyErr_Occurred() ? NULL : Py_BuildValue("(y#i)", (char *)w, D * (Py_ssize_t)sizeof(double), it);
    free(w); free(g); free(wn); free(gn); free(d); free(S); free(Y); free(rho); free(al); free(L.Z);
    PyBuffer_Release(&bx); PyBuffer_Release(&by); if (has_s) PyBuffer_Release(&bs);
    return res;
}

/* ------------------------------------------------------------------ kernels */
typedef struct { int kind; double gamma, coef0; int degree; } Kern;
static double kdot(const double *a, const double *b, Py_ssize_t p) { double s = 0; for (Py_ssize_t j = 0; j < p; j++) s += a[j] * b[j]; return s; }
static double kval(const Kern *k, const double *a, const double *b, Py_ssize_t p, double na, double nb) {
    switch (k->kind) {
    case 1: { double d2 = na + nb - 2 * kdot(a, b, p); return exp(-k->gamma * (d2 > 0 ? d2 : 0)); }
    case 2: return pow(k->gamma * kdot(a, b, p) + k->coef0, k->degree);
    case 3: return tanh(k->gamma * kdot(a, b, p) + k->coef0);
    default: return kdot(a, b, p);
    }
}

/* Kernel rows with a least-recently-used cache. For SVR the problem has 2n variables over n points. */
typedef struct { const double *X; Py_ssize_t n, p; Kern k; double *nrm; float **row; Py_ssize_t *age, clock, cap, used; Py_ssize_t *who; Py_ssize_t *slot; } KCache;
static float *krow(KCache *c, Py_ssize_t i) {
    if (c->slot[i] >= 0) { c->age[c->slot[i]] = ++c->clock; return c->row[c->slot[i]]; }
    Py_ssize_t s;
    if (c->used < c->cap) s = c->used++;
    else { s = 0; for (Py_ssize_t t = 1; t < c->cap; t++) if (c->age[t] < c->age[s]) s = t; c->slot[c->who[s]] = -1; }
    float *r = c->row[s]; const double *xi = c->X + i * c->p;
    for (Py_ssize_t j = 0; j < c->n; j++) r[j] = (float)kval(&c->k, xi, c->X + j * c->p, c->p, c->nrm[i], c->nrm[j]);
    c->who[s] = i; c->slot[i] = s; c->age[s] = ++c->clock;
    return r;
}

static PyObject *py_svm(PyObject *self, PyObject *args) {
    PyObject *xo, *yo; Py_ssize_t n, p; int task, kind, degree, max_iter; double gamma, coef0, C, Cn, eps, tol, cache_mb;
    if (!PyArg_ParseTuple(args, "OOnniiddiddddid", &xo, &yo, &n, &p, &task, &kind, &gamma, &coef0, &degree, &C, &Cn, &eps, &tol, &max_iter, &cache_mb)) return NULL;
    Py_buffer bx, by;
    if (buf_d(xo, &bx, n * p, "X") < 0) return NULL;
    if (buf_d(yo, &by, n, "y") < 0) { PyBuffer_Release(&bx); return NULL; }
    const double *X = bx.buf, *yv = by.buf;
    Py_ssize_t l = (task == 1 || task == 3) ? 2 * n : n;   /* SVR: variables alpha (+1) and alpha* (-1) over the same points */
    KCache kc; memset(&kc, 0, sizeof kc); kc.X = X; kc.n = n; kc.p = p; kc.k.kind = kind; kc.k.gamma = gamma; kc.k.coef0 = coef0; kc.k.degree = degree;
    Py_ssize_t cap = (Py_ssize_t)(cache_mb * 1048576.0 / (n * sizeof(float))); if (cap < 2) cap = 2; if (cap > n) cap = n; kc.cap = cap;
    kc.nrm = malloc(n * sizeof(double)); kc.row = calloc(cap, sizeof(float *)); kc.age = calloc(cap, sizeof(Py_ssize_t)); kc.who = malloc(cap * sizeof(Py_ssize_t)); kc.slot = malloc(n * sizeof(Py_ssize_t));
    double *alpha = calloc(l, sizeof(double)), *G = malloc(l * sizeof(double)), *Q = malloc(l * sizeof(double)), *coef = NULL; signed char *Y = malloc(l);
    int it = 0; double b = 0, nu_r = 1.0; int fail = !kc.nrm || !kc.row || !kc.age || !kc.who || !kc.slot || !alpha || !G || !Q || !Y;
    for (Py_ssize_t t = 0; !fail && t < cap; t++) if (!(kc.row[t] = malloc(n * sizeof(float)))) fail = 1;
    if (fail) { PyErr_NoMemory(); goto out; }
    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t i = 0; i < n; i++) { kc.nrm[i] = kdot(X + i * p, X + i * p, p); kc.slot[i] = -1; }
    for (Py_ssize_t t = 0; t < l; t++) {
        Py_ssize_t i = t % n; Q[t] = kval(&kc.k, X + i * p, X + i * p, p, kc.nrm[i], kc.nrm[i]);
        if (task == 1) { Y[t] = t < n ? 1 : -1; G[t] = t < n ? eps - yv[i] : eps + yv[i]; }   /* p vector of the SVR dual */
        else if (task == 3) { Y[t] = t < n ? 1 : -1; G[t] = t < n ? -yv[i] : yv[i]; }          /* nu-SVR */
        else if (task == 2) { Y[t] = yv[i] > 0 ? 1 : -1; G[t] = 0.0; }                          /* nu-SVC */
        else if (task == 4) { Y[t] = 1; G[t] = 0.0; }                                            /* one-class */
        else { Y[t] = yv[i] > 0 ? 1 : -1; G[t] = -1.0; }
    }
    if (task >= 2) {   /* feasible start of the nu / one-class dual (libsvm), then G = p + Q alpha */
        if (task == 4) { double nl = eps * l; Py_ssize_t m = (Py_ssize_t)nl;
            for (Py_ssize_t t = 0; t < l; t++) alpha[t] = t < m ? 1.0 : 0.0;
            if (m < l) alpha[m] = nl - m; }
        else if (task == 2) { double sp = eps * l / 2, sn = eps * l / 2;
            for (Py_ssize_t t = 0; t < l; t++) { if (Y[t] > 0) { alpha[t] = fmin(1.0, sp); sp -= alpha[t]; } else { alpha[t] = fmin(1.0, sn); sn -= alpha[t]; } } }
        else { double sm = C * eps * n / 2;
            for (Py_ssize_t i = 0; i < n; i++) { alpha[i] = alpha[i + n] = fmin(sm, C); sm -= alpha[i]; } }
        for (Py_ssize_t t = 0; t < l; t++) if (alpha[t] != 0) {
            float *Qt = krow(&kc, t % n);
            for (Py_ssize_t u = 0; u < l; u++) G[u] += alpha[t] * Qt[u % n] * (double)(Y[u] * Y[t]); }
    }
    const double TAU = 1e-12;
#define CB(t) (Y[t] > 0 ? C : Cn)   /* upper bound of a variable: class weights give each class its own C */
    for (it = 0; it < max_iter; it++) {
        Py_ssize_t i = -1, j = -1; double gmax = -DBL_MAX, gmax2 = -DBL_MAX;
        if (task == 2 || task == 3) {   /* nu solver: the most violating pair within each label (libsvm Solver_NU) */
            double gp = -DBL_MAX, gp2 = -DBL_MAX, gn = -DBL_MAX, gn2 = -DBL_MAX, omin = DBL_MAX; Py_ssize_t ip = -1, in_ = -1;
            for (Py_ssize_t t = 0; t < l; t++) {
                if (Y[t] == 1) { if (alpha[t] < CB(t) && -G[t] >= gp) { gp = -G[t]; ip = t; } }
                else { if (alpha[t] > 0 && G[t] >= gn) { gn = G[t]; in_ = t; } }
            }
            float *Qp = ip >= 0 ? krow(&kc, ip % n) : NULL; float *Qn = in_ >= 0 ? krow(&kc, in_ % n) : NULL;
            if (Qp && in_ >= 0) Qp = krow(&kc, ip % n);
            for (Py_ssize_t t = 0; t < l; t++) {
                if (Y[t] == 1) {
                    if (alpha[t] > 0) { double gd = gp + G[t]; if (G[t] >= gp2) gp2 = G[t];
                        if (gd > 0 && Qp) { float *Qr = krow(&kc, ip % n); double a = Q[ip] + Q[t] - 2.0 * Qr[t % n]; if (a <= 0) a = TAU; double v = -(gd * gd) / a; if (v <= omin) { j = t; omin = v; } } }
                } else {
                    if (alpha[t] < CB(t)) { double gd = gn - G[t]; if (-G[t] >= gn2) gn2 = -G[t];
                        if (gd > 0 && Qn) { float *Qr = krow(&kc, in_ % n); double a = Q[in_] + Q[t] - 2.0 * Qr[t % n]; if (a <= 0) a = TAU; double v = -(gd * gd) / a; if (v <= omin) { j = t; omin = v; } } }
                }
            }
            if (fmax(gp + gp2, gn + gn2) < tol || j < 0) break;
            i = Y[j] == 1 ? ip : in_;
            goto update;
        }
        /* select i: maximal violating up-set index */
        for (Py_ssize_t t = 0; t < l; t++) {
            if (Y[t] == 1) { if (alpha[t] < CB(t) && -G[t] >= gmax) { gmax = -G[t]; i = t; } }
            else { if (alpha[t] > 0 && G[t] >= gmax) { gmax = G[t]; i = t; } }
        }
        if (i < 0) break;
        float *Qi = krow(&kc, i % n); double obj_min = DBL_MAX;
        for (Py_ssize_t t = 0; t < l; t++) {
            if (Y[t] == 1) {
                if (alpha[t] > 0) { double gd = gmax + G[t]; if (G[t] >= gmax2) gmax2 = G[t];
                    if (gd > 0) { double a = Q[i] + Q[t] - 2.0 * Qi[t % n]; if (a <= 0) a = TAU; double v = -(gd * gd) / a; if (v <= obj_min) { j = t; obj_min = v; } } }
            } else {
                if (alpha[t] < CB(t)) { double gd = gmax - G[t]; if (-G[t] >= gmax2) gmax2 = -G[t];
                    if (gd > 0) { double a = Q[i] + Q[t] - 2.0 * Qi[t % n]; if (a <= 0) a = TAU; double v = -(gd * gd) / a; if (v <= obj_min) { j = t; obj_min = v; } } }
            }
        }
        if (gmax + gmax2 < tol || j < 0) break;
        update:;
        float *Qj = krow(&kc, j % n); float *Qi2 = krow(&kc, i % n); Qj = krow(&kc, j % n); Qi2 = krow(&kc, i % n);
        { float *Qi = Qi2;
        double Kij = Qi[j % n], oi = alpha[i], oj = alpha[j];
        if (Y[i] != Y[j]) {
            double quad = Q[i] + Q[j] - 2 * Kij; if (quad <= 0) quad = TAU;   /* Kii + Kjj - 2Kij for either label pair */
            double delta = (-G[i] - G[j]) / quad, diff = alpha[i] - alpha[j];
            alpha[i] += delta; alpha[j] += delta;
            if (diff > 0) { if (alpha[j] < 0) { alpha[j] = 0; alpha[i] = diff; } } else { if (alpha[i] < 0) { alpha[i] = 0; alpha[j] = -diff; } }
            double Ci = CB(i), Cj = CB(j);
            if (diff > Ci - Cj) { if (alpha[i] > Ci) { alpha[i] = Ci; alpha[j] = Ci - diff; } } else { if (alpha[j] > Cj) { alpha[j] = Cj; alpha[i] = Cj + diff; } }
        } else {
            double quad = Q[i] + Q[j] - 2 * Kij; if (quad <= 0) quad = TAU;
            double delta = (G[i] - G[j]) / quad, sum = alpha[i] + alpha[j];
            alpha[i] -= delta; alpha[j] += delta;
            double Ci = CB(i), Cj = CB(j);
            if (sum > Ci) { if (alpha[i] > Ci) { alpha[i] = Ci; alpha[j] = sum - Ci; } } else { if (alpha[j] < 0) { alpha[j] = 0; alpha[i] = sum; } }
            if (sum > Cj) { if (alpha[j] > Cj) { alpha[j] = Cj; alpha[i] = sum - Cj; } } else { if (alpha[i] < 0) { alpha[i] = 0; alpha[j] = sum; } }
        }
        double di = alpha[i] - oi, dj = alpha[j] - oj;
        for (Py_ssize_t t = 0; t < l; t++) {
            double qti = Qi[t % n] * (double)(Y[t] * Y[i]), qtj = Qj[t % n] * (double)(Y[t] * Y[j]);
            G[t] += qti * di + qtj * dj;
        }
        }
    }
    if (task == 2 || task == 3) {   /* libsvm Solver_NU::calculate_rho */
        double ub1 = DBL_MAX, ub2 = DBL_MAX, lb1 = -DBL_MAX, lb2 = -DBL_MAX, s1 = 0, s2 = 0; Py_ssize_t f1 = 0, f2 = 0;
        for (Py_ssize_t t = 0; t < l; t++) {
            int up = alpha[t] >= CB(t), lo = alpha[t] <= 0;
            if (Y[t] == 1) { if (up) lb1 = fmax(lb1, G[t]); else if (lo) ub1 = fmin(ub1, G[t]); else { f1++; s1 += G[t]; } }
            else { if (up) lb2 = fmax(lb2, G[t]); else if (lo) ub2 = fmin(ub2, G[t]); else { f2++; s2 += G[t]; } }
        }
        double r1 = f1 > 0 ? s1 / f1 : (ub1 + lb1) / 2, r2 = f2 > 0 ? s2 / f2 : (ub2 + lb2) / 2;
        nu_r = (r1 + r2) / 2; b = -(r1 - r2) / 2;
        if (task == 2) { b /= nu_r; }
    } else
    /* bias: average over free variables, else midpoint of the bounds (libsvm) */
    { double ub = DBL_MAX, lb = -DBL_MAX, sum = 0; Py_ssize_t nf = 0;
      for (Py_ssize_t t = 0; t < l; t++) { double yg = Y[t] * G[t];
          if (alpha[t] >= CB(t)) { if (Y[t] == -1) ub = fmin(ub, yg); else lb = fmax(lb, yg); }
          else if (alpha[t] <= 0) { if (Y[t] == 1) ub = fmin(ub, yg); else lb = fmax(lb, yg); }
          else { nf++; sum += yg; } }
      double r = nf > 0 ? sum / nf : (ub + lb) / 2; b = -r; }
    Py_END_ALLOW_THREADS
    coef = malloc(n * sizeof(double));
    if (!coef) { PyErr_NoMemory(); goto out; }
    for (Py_ssize_t i = 0; i < n; i++) coef[i] = (task == 1 || task == 3) ? alpha[i] - alpha[i + n] : task == 2 ? alpha[i] * Y[i] / nu_r : alpha[i] * Y[i];
out:;
    PyObject *res = PyErr_Occurred() ? NULL : Py_BuildValue("(y#di)", (char *)coef, n * (Py_ssize_t)sizeof(double), b, it);
    if (kc.row) for (Py_ssize_t t = 0; t < cap; t++) free(kc.row[t]);
    free(kc.row); free(kc.nrm); free(kc.age); free(kc.who); free(kc.slot); free(alpha); free(G); free(Q); free(Y); free(coef);
    PyBuffer_Release(&bx); PyBuffer_Release(&by);
    return res;
}

static PyObject *py_kdecision(PyObject *self, PyObject *args) {
    PyObject *so, *co, *xo; Py_ssize_t nsv, n, p; int kind, degree; double gamma, coef0, b;
    if (!PyArg_ParseTuple(args, "OOnOnnidd" "id", &so, &co, &nsv, &xo, &n, &p, &kind, &gamma, &coef0, &degree, &b)) return NULL;
    Py_buffer bs, bc, bx;
    if (buf_d(so, &bs, nsv * p, "SV") < 0) return NULL;
    if (buf_d(co, &bc, nsv, "coef") < 0) { PyBuffer_Release(&bs); return NULL; }
    if (buf_d(xo, &bx, n * p, "X") < 0) { PyBuffer_Release(&bs); PyBuffer_Release(&bc); return NULL; }
    PyObject *out = PyBytes_FromStringAndSize(NULL, n * (Py_ssize_t)sizeof(double));
    if (out) {
        const double *S = bs.buf, *cf = bc.buf, *X = bx.buf; double *o = (double *)PyBytes_AS_STRING(out); Kern k = {kind, gamma, coef0, degree};
        Py_BEGIN_ALLOW_THREADS
        double *ns = malloc(nsv * sizeof(double));
        for (Py_ssize_t s = 0; s < nsv; s++) ns[s] = ns ? kdot(S + s * p, S + s * p, p) : 0;
        for (Py_ssize_t i = 0; i < n; i++) {
            const double *x = X + i * p; double nx = kdot(x, x, p), acc = b;
            for (Py_ssize_t s = 0; s < nsv; s++) acc += cf[s] * kval(&k, x, S + s * p, p, nx, ns ? ns[s] : kdot(S + s * p, S + s * p, p));
            o[i] = acc;
        }
        free(ns);
        Py_END_ALLOW_THREADS
    }
    PyBuffer_Release(&bs); PyBuffer_Release(&bc); PyBuffer_Release(&bx);
    return out;
}

static PyMethodDef methods[] = {
    {"logreg", py_logreg, METH_VARARGS, "L2 logistic regression by L-BFGS."},
    {"svm", py_svm, METH_VARARGS, "SMO solver for C-SVC and epsilon-SVR."},
    {"kernel_decision", py_kdecision, METH_VARARGS, "Kernel expansion decision values."},
    {NULL, NULL, 0, NULL}
};
static struct PyModuleDef mod = {PyModuleDef_HEAD_INIT, "_vp_ml", "Native solvers for vectorphile.ml.", -1, methods};
PyMODINIT_FUNC PyInit__vp_ml(void) { return PyModule_Create(&mod); }
