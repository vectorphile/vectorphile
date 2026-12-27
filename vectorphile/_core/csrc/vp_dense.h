/* Dense linear algebra in double precision (LU, Cholesky, QR, symmetric and general eigenvalues, SVD), and
 * four float kernels: broadcast arithmetic, batched products, layer normalisation, cross entropy.
 *
 * Matrices are row-major. Every linalg function takes a stack of matrices; stacks run in parallel, one large
 * matrix runs its block updates in parallel. Vectors that a method rotates or reflects are kept as rows. */
#ifndef VP_DENSE_H
#define VP_DENSE_H
#include <immintrin.h>
#include <float.h>
#include <math.h>
#include <string.h>
typedef Py_ssize_t vpd_i;
#define VPD_NB 32

/* ── vector pieces ─────────────────────────────────────────────────────────────────────── */
static double vpd_sum4(__m256d a) { __m128d x = _mm_add_pd(_mm256_castpd256_pd128(a), _mm256_extractf128_pd(a, 1)); return _mm_cvtsd_f64(_mm_add_sd(x, _mm_unpackhi_pd(x, x))); }
static double vpd_dot(const double *x, const double *y, vpd_i n) {
    __m256d a = _mm256_setzero_pd(), b = a, c = a, d = a; vpd_i i = 0; double s;
    for (; i + 16 <= n; i += 16) {
        a = _mm256_fmadd_pd(_mm256_loadu_pd(x+i), _mm256_loadu_pd(y+i), a);     b = _mm256_fmadd_pd(_mm256_loadu_pd(x+i+4), _mm256_loadu_pd(y+i+4), b);
        c = _mm256_fmadd_pd(_mm256_loadu_pd(x+i+8), _mm256_loadu_pd(y+i+8), c); d = _mm256_fmadd_pd(_mm256_loadu_pd(x+i+12), _mm256_loadu_pd(y+i+12), d);
    }
    for (; i + 4 <= n; i += 4) a = _mm256_fmadd_pd(_mm256_loadu_pd(x+i), _mm256_loadu_pd(y+i), a);
    s = vpd_sum4(_mm256_add_pd(_mm256_add_pd(a, b), _mm256_add_pd(c, d))); for (; i < n; i++) s += x[i] * y[i];
    return s;
}
static void vpd_axpy(double k, const double *x, double *y, vpd_i n) {           /* y += k x */
    const __m256d v = _mm256_set1_pd(k); vpd_i i = 0;
    for (; i + 4 <= n; i += 4) _mm256_storeu_pd(y+i, _mm256_fmadd_pd(v, _mm256_loadu_pd(x+i), _mm256_loadu_pd(y+i)));
    for (; i < n; i++) y[i] += k * x[i];
}
static void vpd_rot(double *x, double *y, double c, double s, vpd_i n) {         /* x, y = c x - s y, s x + c y */
    const __m256d vc = _mm256_set1_pd(c), vs = _mm256_set1_pd(s); vpd_i i = 0;
    for (; i + 4 <= n; i += 4) { __m256d a = _mm256_loadu_pd(x+i), b = _mm256_loadu_pd(y+i); _mm256_storeu_pd(x+i, _mm256_fmsub_pd(vc, a, _mm256_mul_pd(vs, b))); _mm256_storeu_pd(y+i, _mm256_fmadd_pd(vs, a, _mm256_mul_pd(vc, b))); }
    for (; i < n; i++) { double a = x[i], b = y[i]; x[i] = c*a - s*b; y[i] = s*a + c*b; }
}
static void vpd_swap(double *x, double *y, vpd_i n) { vpd_i i; for (i = 0; i < n; i++) { double t = x[i]; x[i] = y[i]; y[i] = t; } }
static double vpd_norm(const double *x, vpd_i n) {                               /* safe against overflow */
    double m = 0, s = 0; vpd_i i; for (i = 0; i < n; i++) { double a = fabs(x[i]); if (a > m || a != a) m = a; }
    if (m == 0 || m != m || m > DBL_MAX) return m;
    if (m > 1e-140 && m < 1e140) return sqrt(vpd_dot(x, x, n));
    for (i = 0; i < n; i++) { double a = x[i] / m; s += a * a; } return m * sqrt(s);
}

/* ── C (m x n) -= L (m x k) U (k x n): U is packed by columns of 8, blocks of 6 rows are the tasks ─── */
static struct { double *C; const double *L; double *P; vpd_i m, n, k, ldc, ldl, tri; } vpd_g;
static void vpd_gemm_task(vpd_i t) {
    vpd_i i0 = t * 48, i1 = i0 + 48 < vpd_g.m ? i0 + 48 : vpd_g.m, i, j, p, r, k = vpd_g.k, n = vpd_g.n, ldc = vpd_g.ldc, ldl = vpd_g.ldl;
    if (vpd_g.tri && i1 < n) n = i1;                                             /* only the lower triangle is wanted */
    for (j = 0; j < n; j += 8) {
        const double *u = vpd_g.P + j * k; vpd_i w = n - j < 8 ? n - j : 8;
        for (i = i0; i < i1; i += 6) {
            vpd_i h = i1 - i < 6 ? i1 - i : 6; double tmp[48], *c = vpd_g.C + i * ldc + j, *d = c; vpd_i ld = ldc; const double *l = vpd_g.L + i * ldl;
            if (w < 8) { for (r = 0; r < h; r++) for (p = 0; p < w; p++) tmp[r*8+p] = c[r*ldc+p]; for (r = 0; r < h; r++) for (; p < 8; p++) tmp[r*8+p] = 0; d = tmp; ld = 8; for (r = 0; r < h; r++) for (p = w; p < 8; p++) tmp[r*8+p] = 0; }
#define VPD_LD(r) __m256d a##r = _mm256_loadu_pd(d + r*ld), b##r = _mm256_loadu_pd(d + r*ld + 4);
#define VPD_ST(r) _mm256_storeu_pd(d + r*ld, a##r); _mm256_storeu_pd(d + r*ld + 4, b##r);
#define VPD_UP(r) v = _mm256_broadcast_sd(l + r*ldl + p); a##r = _mm256_fnmadd_pd(v, x, a##r); b##r = _mm256_fnmadd_pd(v, y, b##r);
            if (h == 6) {
                VPD_LD(0) VPD_LD(1) VPD_LD(2) VPD_LD(3) VPD_LD(4) VPD_LD(5)
                for (p = 0; p < k; p++) { __m256d x = _mm256_loadu_pd(u + p*8), y = _mm256_loadu_pd(u + p*8 + 4), v; VPD_UP(0) VPD_UP(1) VPD_UP(2) VPD_UP(3) VPD_UP(4) VPD_UP(5) }
                VPD_ST(0) VPD_ST(1) VPD_ST(2) VPD_ST(3) VPD_ST(4) VPD_ST(5)
            } else for (r = 0; r < h; r++) {
                const double *lr = l + r*ldl; double *dr = d + r*ld; __m256d a0 = _mm256_loadu_pd(dr), b0 = _mm256_loadu_pd(dr + 4);
                for (p = 0; p < k; p++) { __m256d v = _mm256_broadcast_sd(lr + p); a0 = _mm256_fnmadd_pd(v, _mm256_loadu_pd(u + p*8), a0); b0 = _mm256_fnmadd_pd(v, _mm256_loadu_pd(u + p*8 + 4), b0); }
                _mm256_storeu_pd(dr, a0); _mm256_storeu_pd(dr + 4, b0);
            }
            if (w < 8) for (r = 0; r < h; r++) for (p = 0; p < w; p++) c[r*ldc+p] = tmp[r*8+p];
        }
    }
}
/* U[p][j] is read at u[p*su + j*sj], so a transposed factor can be used. par: may use the thread pool. P: room for k*(n+8). */
static void vpd_gemm(double *C, vpd_i ldc, const double *L, vpd_i ldl, const double *u, vpd_i su, vpd_i sj, vpd_i m, vpd_i n, vpd_i k, double *P, int par, int tri) {
    vpd_i j, p, q; if (m <= 0 || n <= 0 || k <= 0) return;
    for (j = 0; j < n; j += 8) for (p = 0; p < k; p++) for (q = 0; q < 8; q++) P[j*k + p*8 + q] = j + q < n ? u[p*su + (j+q)*sj] : 0;
    if (par) {
        vpd_g.C = C; vpd_g.L = L; vpd_g.P = P; vpd_g.m = m; vpd_g.n = n; vpd_g.k = k; vpd_g.ldc = ldc; vpd_g.ldl = ldl; vpd_g.tri = tri;
        vpc_run(vpd_gemm_task, (m + 47) / 48, (double)m * n * k * (tri ? .5 : 1));
        return;
    }
    for (vpd_i i = 0; i < m; i++) { vpd_i w = tri && i + 1 < n ? i + 1 : n; double *c = C + i*ldc; const double *l = L + i*ldl;
        for (j = 0; j < w; j += 8) { double t[8]; vpd_i e = w - j < 8 ? w - j : 8; __m256d a, b; for (q = 0; q < e; q++) t[q] = c[j+q]; for (; q < 8; q++) t[q] = 0;
            a = _mm256_loadu_pd(t); b = _mm256_loadu_pd(t+4);
            for (p = 0; p < k; p++) { __m256d v = _mm256_broadcast_sd(l + p); a = _mm256_fnmadd_pd(v, _mm256_loadu_pd(P + j*k + p*8), a); b = _mm256_fnmadd_pd(v, _mm256_loadu_pd(P + j*k + p*8 + 4), b); }
            _mm256_storeu_pd(t, a); _mm256_storeu_pd(t+4, b); for (q = 0; q < e; q++) c[j+q] = t[q]; } }
}

/* ── LU with row exchanges ─────────────────────────────────────────────────────────────── */
static void vpd_axpy4(const double *l, const double *u, vpd_i n, double *y, vpd_i w) {      /* y -= l[0..3] times four rows of u */
    const __m256d a = _mm256_broadcast_sd(l), b = _mm256_broadcast_sd(l+1), c = _mm256_broadcast_sd(l+2), d = _mm256_broadcast_sd(l+3); vpd_i i = 0;
    for (; i + 4 <= w; i += 4) _mm256_storeu_pd(y+i, _mm256_fnmadd_pd(d, _mm256_loadu_pd(u+3*n+i), _mm256_fnmadd_pd(c, _mm256_loadu_pd(u+2*n+i), _mm256_fnmadd_pd(b, _mm256_loadu_pd(u+n+i), _mm256_fnmadd_pd(a, _mm256_loadu_pd(u+i), _mm256_loadu_pd(y+i))))));
    for (; i < w; i++) y[i] -= l[0]*u[i] + l[1]*u[n+i] + l[2]*u[2*n+i] + l[3]*u[3*n+i];
}
static int vpd_lu(double *A, vpd_i n, int64_t *piv, double *P, int par) {         /* returns the sign of the exchanges; singular columns are left */
    vpd_i k, i, j, e, f; int sign = 1;
    for (k = 0; k < n; k = e) {
        e = k + VPD_NB < n ? k + VPD_NB : n;
        for (f = k; f < e; f += 4) { vpd_i h = f + 4 < e ? f + 4 : e;               /* four columns at a time inside the block */
          for (j = f; j < h; j++) {
            vpd_i b = j; double m = fabs(A[j*n+j]), d;
            for (i = j + 1; i < n; i++) { double a = fabs(A[i*n+j]); if (a > m || (a != a && m == m)) { m = a; b = i; } }
            piv[j] = b; if (b != j) { vpd_swap(A + j*n, A + b*n, n); sign = -sign; }
            d = A[j*n+j]; if (d == 0) continue;
            for (i = j + 1; i < n; i++) { double l = A[i*n+j] / d; A[i*n+j] = l; for (vpd_i q = j + 1; q < h; q++) A[i*n+q] -= l * A[j*n+q]; }
          }
          if (h < e) { for (j = f; j < h; j++) for (i = j + 1; i < h; i++) vpd_axpy(-A[i*n+j], A + j*n + h, A + i*n + h, e - h);
                       for (i = h; i < n; i++) vpd_axpy4(A + i*n + f, A + f*n + h, n, A + i*n + h, e - h); }
        }
        if (e < n) {
            for (j = k; j < e; j++) for (i = j + 1; i < e; i++) vpd_axpy(-A[i*n+j], A + j*n + e, A + i*n + e, n - e);
            vpd_gemm(A + e*n + e, n, A + e*n + k, n, A + k*n + e, n, 1, n - e, n - e, e - k, P, par, 0);
        }
    }
    return sign;
}
static void vpd_lower(const double *L, vpd_i n, int unit, double *B, vpd_i m, double *P, int par) {       /* B = L^-1 B */
    vpd_i k, i, j, e, q;
    for (k = 0; k < n; k = e) {
        e = k + VPD_NB < n ? k + VPD_NB : n;
        for (i = k; i < e; i++) { for (j = k; j < i; j++) vpd_axpy(-L[i*n+j], B + j*m, B + i*m, m); if (!unit) { double d = 1 / L[i*n+i]; for (q = 0; q < m; q++) B[i*m+q] *= d; } }
        vpd_gemm(B + e*m, m, L + e*n + k, n, B + k*m, m, 1, n - e, m, e - k, P, par, 0);
    }
}
static void vpd_upper(const double *U, vpd_i n, double *B, vpd_i m, double *P, int par) {                 /* B = U^-1 B */
    vpd_i k, i, j, e, q;
    for (e = n; e > 0; e = k) {
        k = e > VPD_NB ? e - VPD_NB : 0;
        for (i = e - 1; i >= k; i--) { double d; for (j = i + 1; j < e; j++) vpd_axpy(-U[i*n+j], B + j*m, B + i*m, m); d = U[i*n+i]; for (q = 0; q < m; q++) B[i*m+q] /= d; }
        vpd_gemm(B, m, U + k, n, B + k*m, m, 1, k, m, e - k, P, par, 0);
    }
}
static vpd_i vpd_chol(double *A, vpd_i n, double *P, int par) {                   /* lower factor in place; 0, or the first bad column + 1 */
    vpd_i k, i, j, e;
    for (k = 0; k < n; k = e) {
        e = k + VPD_NB < n ? k + VPD_NB : n;
        for (j = k; j < e; j++) {
            double d = A[j*n+j] - vpd_dot(A + j*n + k, A + j*n + k, j - k); if (!(d > 0) || d > DBL_MAX) return j + 1;
            A[j*n+j] = d = sqrt(d); for (i = j + 1; i < n; i++) A[i*n+j] = (A[i*n+j] - vpd_dot(A + i*n + k, A + j*n + k, j - k)) / d;
        }
        vpd_gemm(A + e*n + e, n, A + e*n + k, n, A + e*n + k, 1, n, n - e, n - e, e - k, P, par, 1);
    }
    for (i = 0; i < n; i++) for (j = i + 1; j < n; j++) A[i*n+j] = 0;
    return 0;
}

/* ── QR: the columns of A are the rows of X (n x m); q rows of Q (each m long) are formed ──────────── */
static void vpd_qr(double *X, vpd_i m, vpd_i n, double *Q, vpd_i q, double *tau) {
    vpd_i k = m < n ? m : n, i, j;
    for (i = 0; i < k; i++) {
        double *v = X + i*m, a = v[i], s = vpd_norm(v + i + 1, m - i - 1), b, d;
        if (s == 0) { tau[i] = 0; continue; }
        b = -copysign(hypot(a, s), a); tau[i] = (b - a) / b; d = a - b; for (j = i + 1; j < m; j++) v[j] /= d;
        v[i] = 1; for (j = i + 1; j < n; j++) { double *w = X + j*m; vpd_axpy(-tau[i] * vpd_dot(v + i, w + i, m - i), v + i, w + i, m - i); }
        v[i] = b;
    }
    memset(Q, 0, (size_t)(q * m) * 8); for (i = 0; i < q; i++) Q[i*m+i] = 1;
    for (i = k - 1; i >= 0; i--) if (tau[i] != 0) { double *v = X + i*m, b = v[i]; v[i] = 1; for (j = i; j < q; j++) { double *w = Q + j*m; vpd_axpy(-tau[i] * vpd_dot(v + i, w + i, m - i), v + i, w + i, m - i); } v[i] = b; }
}

/* ── symmetric eigenproblem: Householder tridiagonalisation, then QL. Z holds the matrix, then the vectors as rows ── */
static int vpd_eigh(double *Z, double *d, double *e, vpd_i n) {
#define VPD_Z(k, j) Z[(j)*n + (k)]
    vpd_i i, j, k, l, m; double f = 0, tst = 0;
    for (j = 0; j < n; j++) d[j] = VPD_Z(n-1, j);
    for (i = n - 1; i > 0; i--) {
        double scale = 0, h = 0, g, hh; for (k = 0; k < i; k++) scale += fabs(d[k]);
        if (scale == 0) { e[i] = d[i-1]; for (j = 0; j < i; j++) { d[j] = VPD_Z(i-1, j); VPD_Z(i, j) = 0; VPD_Z(j, i) = 0; } }
        else {
            for (k = 0; k < i; k++) d[k] /= scale; h = vpd_dot(d, d, i);
            f = d[i-1]; g = f > 0 ? -sqrt(h) : sqrt(h); e[i] = scale * g; h -= f * g; d[i-1] = f - g; for (j = 0; j < i; j++) e[j] = 0;
            for (j = 0; j < i; j++) { double *c = &VPD_Z(0, j); f = d[j]; VPD_Z(j, i) = f; g = e[j] + c[j] * f + vpd_dot(c + j + 1, d + j + 1, i - j - 1); vpd_axpy(f, c + j + 1, e + j + 1, i - j - 1); e[j] = g; }
            for (j = 0; j < i; j++) e[j] /= h; f = vpd_dot(e, d, i); hh = f / (h + h); vpd_axpy(-hh, d, e, i);
            for (j = 0; j < i; j++) { double *c = &VPD_Z(0, j); f = d[j]; g = e[j]; vpd_axpy(-f, e + j, c + j, i - j); vpd_axpy(-g, d + j, c + j, i - j); d[j] = VPD_Z(i-1, j); VPD_Z(i, j) = 0; }
        }
        d[i] = h;
    }
    for (i = 0; i < n - 1; i++) {
        double h = d[i+1], *c = &VPD_Z(0, i+1); VPD_Z(n-1, i) = VPD_Z(i, i); VPD_Z(i, i) = 1;
        if (h != 0) { for (k = 0; k <= i; k++) d[k] = c[k] / h; for (j = 0; j <= i; j++) vpd_axpy(-vpd_dot(c, &VPD_Z(0, j), i + 1), d, &VPD_Z(0, j), i + 1); }
        for (k = 0; k <= i; k++) c[k] = 0;
    }
    for (j = 0; j < n; j++) { d[j] = VPD_Z(n-1, j); VPD_Z(n-1, j) = 0; } VPD_Z(n-1, n-1) = 1; e[0] = 0;
    for (i = 1; i < n; i++) e[i-1] = e[i]; e[n-1] = 0; f = 0;
    for (l = 0; l < n; l++) {
        int it = 0; double t = fabs(d[l]) + fabs(e[l]); if (t > tst || t != t) tst = t;
        for (m = l; m < n - 1 && fabs(e[m]) > DBL_EPSILON * tst; m++);
        if (m > l) do {
            double g = d[l], p = (d[l+1] - g) / (2 * e[l]), r = p < 0 ? -hypot(p, 1) : hypot(p, 1), dl1, h, c = 1, c2 = 1, c3 = 1, el1 = e[l+1], s = 0, s2 = 0;
            if (++it > 60) return 0;
            d[l] = e[l] / (p + r); d[l+1] = e[l] * (p + r); dl1 = d[l+1]; h = g - d[l]; for (i = l + 2; i < n; i++) d[i] -= h; f += h;
            p = d[m];
            for (i = m - 1; i >= l; i--) {
                c3 = c2; c2 = c; s2 = s; g = c * e[i]; h = c * p; r = hypot(p, e[i]); e[i+1] = s * r; s = e[i] / r; c = p / r; p = c * d[i] - s * g; d[i+1] = h + s * (c * g + s * d[i]);
                vpd_rot(&VPD_Z(0, i), &VPD_Z(0, i+1), c, s, n);
            }
            p = -s * s2 * c3 * el1 * e[l] / dl1; e[l] = s * p; d[l] = c * p;
        } while (fabs(e[l]) > DBL_EPSILON * tst);
        d[l] += f; e[l] = 0;
    }
    for (i = 0; i < n - 1; i++) { k = i; for (j = i + 1; j < n; j++) if (d[j] < d[k]) k = j; if (k != i) { double t = d[i]; d[i] = d[k]; d[k] = t; vpd_swap(Z + i*n, Z + k*n, n); } }
    return 1;
#undef VPD_Z
}

/* ── SVD by one-sided Jacobi: rows of W (n x m, n <= m) become orthogonal; V collects the rotations ───── */
static void vpd_presvd(double *W, vpd_i n, vpd_i m, double *V, double *s) {        /* rotate by the eigenvectors of W W^T: Jacobi then needs few sweeps and restores full accuracy */
    vpd_i i, j; double *G = (double*)malloc((size_t)(n*n + n*m + n + n*(m+16)) * 8), *X, *P;
    if (!G) return; X = G + n*n; P = X + n*m + n;
    for (i = 0; i < n; i++) for (j = 0; j <= i; j++) G[i*n+j] = G[j*n+i] = vpd_dot(W + i*m, W + j*m, m);
    if (vpd_eigh(G, s, X + n*m, n)) {
        for (i = 0; i < n / 2; i++) vpd_swap(G + i*n, G + (n-1-i)*n, n);
        memcpy(V, G, (size_t)(n*n) * 8); for (i = 0; i < n*n; i++) G[i] = -G[i]; memset(X, 0, (size_t)(n*m) * 8);
        vpd_gemm(X, m, G, n, W, m, 1, n, m, n, P, 0, 0); memcpy(W, X, (size_t)(n*m) * 8);
    }
    free(G);
}
static int vpd_svd(double *W, vpd_i n, vpd_i m, double *V, double *s) {
    vpd_i p, q, i, j; int sweep, moved = 1; double big = 0;
    memset(V, 0, (size_t)(n * n) * 8); for (i = 0; i < n; i++) V[i*n+i] = 1;
    for (i = 0; i < n * m; i++) { double a = fabs(W[i]); if (!(a <= DBL_MAX)) return 0; if (a > big) big = a; }
    if (big > 0) for (i = 0; i < n * m; i++) W[i] /= big;
    if (big > 0 && n > 8) vpd_presvd(W, n, m, V, s);
    for (sweep = 0; sweep < 60 && moved; sweep++) {
        moved = 0; for (i = 0; i < n; i++) s[i] = vpd_dot(W + i*m, W + i*m, m);
        for (p = 0; p < n - 1; p++) {
            j = p; for (q = p + 1; q < n; q++) if (s[q] > s[j]) j = q;            /* largest first: converges faster */
            if (j != p) { double t = s[p]; s[p] = s[j]; s[j] = t; vpd_swap(W + p*m, W + j*m, m); vpd_swap(V + p*n, V + j*n, n); }
            for (q = p + 1; q < n; q++) {
                double g = vpd_dot(W + p*m, W + q*m, m), z, t, c;
                if (g == 0 || fabs(g) <= 1e-15 * sqrt(s[p]) * sqrt(s[q]) || s[q] <= 1e-36 * s[p]) continue;
                moved = 1; z = (s[q] - s[p]) / (2 * g); t = (z >= 0 ? 1 : -1) / (fabs(z) + hypot(1, z)); c = 1 / hypot(1, t);
                vpd_rot(W + p*m, W + q*m, c, c * t, m); vpd_rot(V + p*n, V + q*n, c, c * t, n); s[p] -= t * g; s[q] += t * g; if (s[q] < 0) s[q] = 0; if (s[p] < 0) s[p] = 0;
            }
            s[p] = vpd_dot(W + p*m, W + p*m, m);
        }
    }
    for (i = 0; i < n; i++) s[i] = vpd_norm(W + i*m, m);
    for (i = 0; i < n - 1; i++) { j = i; for (q = i + 1; q < n; q++) if (s[q] > s[j]) j = q; if (j != i) { double t = s[i]; s[i] = s[j]; s[j] = t; vpd_swap(W + i*m, W + j*m, m); vpd_swap(V + i*n, V + j*n, n); } }
    for (i = 0; i < n; i++) { if (s[i] > 1e-17 * s[0] && s[i] > 0) for (j = 0; j < m; j++) W[i*m+j] /= s[i]; else { s[i] = 0; memset(W + i*m, 0, (size_t)m * 8); } s[i] *= big; }
    return !moved;
}
static void vpd_complete(double *W, vpd_i n, vpd_i m) {                            /* zero rows of W become unit vectors orthogonal to all the others */
    vpd_i i, j, k; for (i = 0; i < n; i++) {
        double *w = W + i*m, best = -1, r; vpd_i at = 0; int pass;
        for (j = 0; j < m && w[j] == 0; j++); if (j < m) continue;
        for (j = 0; j < m; j++) { r = 1; for (k = 0; k < n; k++) r -= W[k*m+j] * W[k*m+j]; if (r > best) { best = r; at = j; } }
        w[at] = 1; for (pass = 0; pass < 3; pass++) { for (k = 0; k < n; k++) if (k != i) vpd_axpy(-vpd_dot(w, W + k*m, m), W + k*m, w, m); r = vpd_norm(w, m); for (j = 0; j < m; j++) w[j] /= r; }
    }
}

/* ── general eigenproblem: complex Hessenberg form, then shifted QR to a triangle ───────────────────── */
typedef struct { double r, i; } vpd_c;
static vpd_c vpd_cx(double r, double i) { vpd_c z; z.r = r; z.i = i; return z; }
static vpd_c vpd_mul(vpd_c a, vpd_c b) { return vpd_cx(a.r*b.r - a.i*b.i, a.r*b.i + a.i*b.r); }
static vpd_c vpd_sub(vpd_c a, vpd_c b) { return vpd_cx(a.r - b.r, a.i - b.i); }
static double vpd_abs(vpd_c a) { return hypot(a.r, a.i); }
static vpd_c vpd_div(vpd_c a, vpd_c b) {
    double r, d; if (fabs(b.r) >= fabs(b.i)) { r = b.i / b.r; d = b.r + b.i*r; return vpd_cx((a.r + a.i*r) / d, (a.i - a.r*r) / d); }
    r = b.r / b.i; d = b.r*r + b.i; return vpd_cx((a.r*r + a.i) / d, (a.i*r - a.r) / d);
}
static vpd_c vpd_sqrt(vpd_c a) { double m = vpd_abs(a), r = sqrt((m + fabs(a.r)) / 2); if (r == 0) return vpd_cx(0, 0); return a.r >= 0 ? vpd_cx(r, a.i / (2*r)) : vpd_cx(fabs(a.i) / (2*r), a.i < 0 ? -r : r); }
static void vpd_crot(vpd_c *u, vpd_c *w, double c, double zr, double zi, vpd_i n) {   /* u, w = c u + conj(z) w, c w - z u */
    const __m256d vc = _mm256_set1_pd(c), r = _mm256_set1_pd(zr), p = _mm256_setr_pd(zi, -zi, zi, -zi); vpd_i j = 0;
    for (; j + 2 <= n; j += 2) {
        __m256d e = _mm256_loadu_pd(&u[j].r), f = _mm256_loadu_pd(&w[j].r), es = _mm256_permute_pd(e, 5), fs = _mm256_permute_pd(f, 5);
        _mm256_storeu_pd(&u[j].r, _mm256_fmadd_pd(vc, e, _mm256_fmadd_pd(r, f, _mm256_mul_pd(p, fs)))); _mm256_storeu_pd(&w[j].r, _mm256_fmsub_pd(vc, f, _mm256_fmsub_pd(r, e, _mm256_mul_pd(p, es))));
    }
    for (; j < n; j++) { vpd_c e = u[j], f = w[j]; u[j] = vpd_cx(c*e.r + zr*f.r + zi*f.i, c*e.i + zr*f.i - zi*f.r); w[j] = vpd_cx(c*f.r - zr*e.r + zi*e.i, c*f.i - zr*e.i - zi*e.r); }
}
static int vpd_eig(double *A, vpd_i n, vpd_c *H, vpd_c *Z, vpd_c *x) {             /* H: values on the diagonal; rows of Z: vectors */
    vpd_i i, j, k, l, hi = n - 1; int it = 0; double nrm = 0, *v = (double*)x, *Q = (double*)Z;
    memset(Q, 0, (size_t)(n * n) * 8); for (i = 0; i < n; i++) Q[i*n+i] = 1;       /* rows of Q are the columns of the basis */
    for (k = 0; k + 2 < n; k++) {
        double a = A[(k+1)*n+k], s, b, t; vpd_i w = n - k - 1; for (i = 0; i < w; i++) v[i] = A[(k+1+i)*n+k];
        s = vpd_norm(v + 1, w - 1); if (s == 0) continue;
        b = -copysign(hypot(a, s), a); t = (b - a) / b; for (i = 1; i < w; i++) v[i] /= a - b; v[0] = 1;
        for (j = 0; j < n; j++) v[w+j] = 0; for (i = 0; i < w; i++) vpd_axpy(v[i], A + (k+1+i)*n, v + w, n); for (i = 0; i < w; i++) vpd_axpy(-t * v[i], v + w, A + (k+1+i)*n, n);
        for (i = 0; i < n; i++) vpd_axpy(-t * vpd_dot(v, A + i*n + k + 1, w), v, A + i*n + k + 1, w);
        for (j = 0; j < n; j++) v[w+j] = 0; for (i = 0; i < w; i++) vpd_axpy(v[i], Q + (k+1+i)*n, v + w, n); for (i = 0; i < w; i++) vpd_axpy(-t * v[i], v + w, Q + (k+1+i)*n, n);
        A[(k+1)*n+k] = b; for (i = 1; i < w; i++) A[(k+1+i)*n+k] = 0;
    }
    for (i = n * n - 1; i >= 0; i--) { H[i] = vpd_cx(A[i], 0); Z[i] = vpd_cx(Q[i], 0); if (!(fabs(A[i]) <= DBL_MAX)) return 0; nrm += A[i] * A[i]; } nrm = sqrt(nrm);
    while (hi > 0) {
        vpd_c s, p, q, r;
        for (l = hi; l > 0; l--) { double g = vpd_abs(H[l*n+l]) + vpd_abs(H[(l-1)*n+l-1]); if (vpd_abs(H[l*n+l-1]) <= DBL_EPSILON * (g > 0 ? g : nrm)) { H[l*n+l-1] = vpd_cx(0, 0); break; } }
        if (l == hi) { hi--; it = 0; continue; }
        if (++it > 300) return 0;
        if (it % 10 == 0) { s = H[hi*n+hi]; s.r += .75 * vpd_abs(H[hi*n+hi-1]); s.i += .3 * vpd_abs(H[hi*n+hi-1]); }
        else {                                                                    /* the eigenvalue of the last 2 x 2 block nearest its corner */
            vpd_c a = H[(hi-1)*n+hi-1], d = H[hi*n+hi], bc = vpd_mul(H[(hi-1)*n+hi], H[hi*n+hi-1]); p = vpd_cx((a.r - d.r) / 2, (a.i - d.i) / 2); q = vpd_mul(p, p); q.r += bc.r; q.i += bc.i; q = vpd_sqrt(q);
            if (p.r*q.r + p.i*q.i < 0) { q.r = -q.r; q.i = -q.i; } r = vpd_cx(p.r + q.r, p.i + q.i); s = d; if (vpd_abs(r) > 0) s = vpd_sub(d, vpd_div(bc, r));
        }
        for (i = l; i <= hi; i++) H[i*n+i] = vpd_sub(H[i*n+i], s);
        for (k = l; k < hi; k++) {                                                /* rows: [c, conj(z); -z, c] */
            vpd_c a = H[k*n+k], b = H[(k+1)*n+k], z, *u = H + k*n, *w = H + (k+1)*n; double na = vpd_abs(a), nb = vpd_abs(b), h = hypot(na, nb), c;
            if (h == 0) { x[k] = vpd_cx(0, 0); v[2*n+k] = 1; continue; }
            c = na / h; z = na > 0 ? vpd_mul(b, vpd_cx(a.r / na, -a.i / na)) : b; z.r /= h; z.i /= h;
            vpd_crot(u + k, w + k, c, z.r, z.i, n - k);
            w[k] = vpd_cx(0, 0); x[k] = z; v[2*n+k] = c;
        }
        for (i = 0; i <= hi; i++) { vpd_c *h = H + i*n;                            /* the conjugate transpose from the right, one row at a time */
            for (k = i > l ? i - 1 : l; k < hi; k++) { vpd_c z = x[k], e = h[k], f = h[k+1]; double c = v[2*n+k]; h[k] = vpd_cx(c*e.r + z.r*f.r - z.i*f.i, c*e.i + z.r*f.i + z.i*f.r); h[k+1] = vpd_cx(c*f.r - z.r*e.r - z.i*e.i, c*f.i - z.r*e.i + z.i*e.r); } }
        for (k = l; k < hi; k++) vpd_crot(Z + k*n, Z + (k+1)*n, v[2*n+k], x[k].r, -x[k].i, n);
        for (i = l; i <= hi; i++) { H[i*n+i].r += s.r; H[i*n+i].i += s.i; }
    }
    for (k = n - 1; k >= 0; k--) {                                                /* vectors of the triangle, then of the matrix; row k of Z is free once done */
        double t = 0; vpd_c *out = Z + k*n; x[k] = vpd_cx(1, 0);
        for (i = k - 1; i >= 0; i--) {
            vpd_c y = vpd_cx(0, 0), d = vpd_sub(H[i*n+i], H[k*n+k]); double big; for (j = i + 1; j <= k; j++) { vpd_c m = vpd_mul(H[i*n+j], x[j]); y.r -= m.r; y.i -= m.i; }
            if (vpd_abs(d) < DBL_EPSILON * nrm) d = vpd_cx(DBL_EPSILON * nrm, 0); x[i] = vpd_div(y, d); big = vpd_abs(x[i]);
            if (big > 1e100) for (j = i; j <= k; j++) { x[j].r /= big; x[j].i /= big; }
        }
        for (i = 0; i < n; i++) { double re = 0, im = 0; for (j = 0; j <= k; j++) { vpd_c m = vpd_mul(Z[j*n+i], x[j]); re += m.r; im += m.i; } v[2*n+i] = re; v[3*n+i] = im; t += re*re + im*im; }
        t = sqrt(t); for (i = 0; i < n; i++) out[i] = vpd_cx(v[2*n+i] / t, v[3*n+i] / t);
    }
    return 1;
}

/* ── linalg(op, A, B, C, D, batch, m, n, k) -> list of one status per matrix; all buffers hold doubles ──────
 *  op 0 lu:    A (n,n) -> factors, B (n) int64 row exchanges, C (2) sign and log|det|
 *  op 1 solve: A factors, B exchanges, C (n,k) right sides -> solutions
 *  op 2 chol:  A (n,n) -> lower factor                    op 3 lower triangle solve: A (n,n), C (n,k)
 *  op 4 qr:    A (n,m) columns of the matrix as rows, reflected; B (k,m) columns of Q as rows
 *  op 5 eigh:  A (n,n) -> vectors as rows, B (n) values
 *  op 6 svd:   A (n,m), n <= m -> right vectors; B (n,n) left vectors; C (n) values; k = 1 completes zero rows
 *  op 7 eig:   A (n,n), B (n,2) values, C (n,n,2) vectors as rows, complex
 *  status: 1 fine; 0 no convergence; op 0: exchange sign, 0 when singular; op 2: 1, or -(column) */
static struct { int op; char *b[3]; vpd_i sz[3], m, n, k; vpd_i *st; int par; } vpd;
static volatile int vpd_nomem;
static void vpd_task(vpd_i t) {
    vpd_i n = vpd.n, m = vpd.m, k = vpd.k, i, big = n > k ? n : k, j; double *A = (double*)(vpd.b[0] + t*vpd.sz[0]), *B = (double*)(vpd.b[1] + t*vpd.sz[1]), *C = (double*)(vpd.b[2] + t*vpd.sz[2]), *P = NULL; vpd_i *st = vpd.st + t;
    size_t need = vpd.op <= 3 ? (size_t)VPD_NB * (big + 16) : vpd.op == 7 ? (size_t)n * (2*n + 8) + 8 : (size_t)n + 8;
    if (!(P = (double*)malloc(need * 8))) { vpd_nomem = 1; return; }
    *st = 1;
    switch (vpd.op) {
        case 0: { double ld = 0; int s = vpd_lu(A, n, (int64_t*)B, P, vpd.par); for (i = 0; i < n; i++) { double d = A[i*n+i]; if (d < 0) s = -s; if (d == 0) { s = 0; ld = -INFINITY; break; } ld += log(fabs(d)); } C[0] = s; C[1] = ld; *st = s; break; }
        case 1: { const int64_t *pv = (int64_t*)B; for (i = 0; i < n; i++) if (pv[i] != i) vpd_swap(C + i*k, C + pv[i]*k, k); vpd_lower(A, n, 1, C, k, P, vpd.par); vpd_upper(A, n, C, k, P, vpd.par); break; }
        case 2: i = vpd_chol(A, n, P, vpd.par); if (i) *st = -i; break;
        case 3: vpd_lower(A, n, 0, C, k, P, vpd.par); break;
        case 4: vpd_qr(A, m, n, B, k, P); break;
        case 5: *st = vpd_eigh(A, B, P, n); break;
        case 6: *st = vpd_svd(A, n, m, B, C); if (k) vpd_complete(A, n, m); break;
        case 7: *st = vpd_eig(A, n, (vpd_c*)P, (vpd_c*)C, (vpd_c*)(P + 2*n*n)); for (i = 0; i < n; i++) for (j = 0; j < 2; j++) B[2*i+j] = P[2*(i*n+i)+j]; break;
    }
    free(P);
}
static PyObject* py_linalg(PyObject *self, PyObject *args) {
    PyObject *o[3], *r = NULL; Py_buffer v[3]; vpd_i cnt, i, j, need[3]; int op, have[3]; (void)self;
    if (!PyArg_ParseTuple(args, "iOOOnnnn", &op, &o[0], &o[1], &o[2], &cnt, &vpd.m, &vpd.n, &vpd.k)) return NULL;
    { vpd_i n = vpd.n, m = vpd.m, k = vpd.k, t[8][3] = {{n*n, n, 2}, {n*n, n, n*k}, {n*n, 0, 0}, {n*n, 0, n*k}, {n*m, k*m, 0}, {n*n, n, 0}, {n*m, n*n, n}, {n*n, 2*n, 2*n*n}};
      if (op < 0 || op > 7 || cnt < 1 || n < 1 || k < 0 || m < 0 || (op == 4 && (m < 1 || k > m)) || (op == 6 && m < n)) { PyErr_SetString(PyExc_ValueError, "linalg: invalid shape"); return NULL; }
      for (i = 0; i < 3; i++) { need[i] = t[op][i] * 8; have[i] = need[i] > 0; } }
    for (i = 0; i < 3; i++) if (have[i] && !vpr_get(o[i], &v[i], 1, need[i] * cnt)) { while (i--) if (have[i]) PyBuffer_Release(&v[i]); return NULL; }
    vpd.op = op; for (i = 0; i < 3; i++) { vpd.b[i] = have[i] ? v[i].buf : NULL; vpd.sz[i] = need[i]; if (!have[i]) vpd.b[i] = v[0].buf; }
    if (op == 1) for (i = 0; i < cnt * vpd.n; i++) { int64_t p = ((int64_t*)v[1].buf)[i]; if (p < 0 || p >= vpd.n) { PyErr_SetString(PyExc_ValueError, "linalg: row exchange out of range"); goto done; } }
    vpd.st = (vpd_i*)calloc(cnt, sizeof(vpd_i)); if (!vpd.st) { PyErr_NoMemory(); goto done; }
    vpd_nomem = 0; vpd.par = cnt == 1; vpc_run(vpd_task, cnt, (double)cnt * vpd.n * vpd.n * (vpd.n + vpd.k + 100));
    if (vpd_nomem) PyErr_NoMemory(); else if ((r = PyList_New(cnt))) for (j = 0; j < cnt; j++) PyList_SET_ITEM(r, j, PyLong_FromSsize_t(vpd.st[j]));
    free(vpd.st);
done:
    for (i = 0; i < 3; i++) if (have[i]) PyBuffer_Release(&v[i]);
    return r;
}

/* ── broadcast arithmetic: out = a op b, float. Axes are merged first; tasks are pieces of the outer axes ─── */
static struct { const float *a, *b; float *o; vpd_i n[33], sa[33], sb[33], split, outer; int nd, op; } vpq;
#define VPQ_LOOP(V, S) { \
    if (sa == 1 && sb == 1) for (; i + 8 <= n; i += 8) _mm256_storeu_ps(o+i, V(_mm256_loadu_ps(a+i), _mm256_loadu_ps(b+i))); \
    else if (sa == 1 && sb == 0) { __m256 y = _mm256_set1_ps(*b); for (; i + 8 <= n; i += 8) _mm256_storeu_ps(o+i, V(_mm256_loadu_ps(a+i), y)); } \
    else if (sa == 0 && sb == 1) { __m256 x = _mm256_set1_ps(*a); for (; i + 8 <= n; i += 8) _mm256_storeu_ps(o+i, V(x, _mm256_loadu_ps(b+i))); } \
    for (; i < n; i++) o[i] = a[i*sa] S b[i*sb]; break; }
static void vpq_row(const float *a, vpd_i sa, const float *b, vpd_i sb, float *o, vpd_i n) {
    vpd_i i = 0;
    switch (vpq.op) { case 0: VPQ_LOOP(_mm256_add_ps, +) case 1: VPQ_LOOP(_mm256_sub_ps, -) case 2: VPQ_LOOP(_mm256_mul_ps, *) case 3: VPQ_LOOP(_mm256_div_ps, /) }
}
static void vpq_task(vpd_i t) {                                                    /* rows [s, e) of all axes but the last; or a piece of the only row */
    int d, nd = vpq.nd - 1; vpd_i n = vpq.n[nd], ix[33], s = t * vpq.split, e = s + vpq.split, r, x = 0, y = 0;
    if (!nd) { if (e > n) e = n; vpq_row(vpq.a + s*vpq.sa[0], vpq.sa[0], vpq.b + s*vpq.sb[0], vpq.sb[0], vpq.o + s, e - s); return; }
    if (e > vpq.outer) e = vpq.outer;
    for (r = s, d = nd - 1; d >= 0; d--) { ix[d] = r % vpq.n[d]; r /= vpq.n[d]; x += ix[d]*vpq.sa[d]; y += ix[d]*vpq.sb[d]; }
    for (r = s; r < e; r++) {
        vpq_row(vpq.a + x, vpq.sa[nd], vpq.b + y, vpq.sb[nd], vpq.o + r*n, n);
        for (d = nd - 1; d >= 0; d--) { x += vpq.sa[d]; y += vpq.sb[d]; if (++ix[d] < vpq.n[d]) break; x -= ix[d]*vpq.sa[d]; y -= ix[d]*vpq.sb[d]; ix[d] = 0; }
    }
}
static PyObject* py_broadcast_f32(PyObject *self, PyObject *args) {               /* (op, a, b, out, shape, strides a, strides b) */
    PyObject *o[3], *t[3]; Py_buffer v[3]; int i, j, nd, op; vpd_i total = 1, ea = 1, eb = 1, need[3]; (void)self;
    if (!PyArg_ParseTuple(args, "iOOOO!O!O!", &op, &o[0], &o[1], &o[2], &PyTuple_Type, &t[0], &PyTuple_Type, &t[1], &PyTuple_Type, &t[2])) return NULL;
    nd = (int)PyTuple_GET_SIZE(t[0]); if (op < 0 || op > 3 || nd > 32 || PyTuple_GET_SIZE(t[1]) != nd || PyTuple_GET_SIZE(t[2]) != nd) { PyErr_SetString(PyExc_ValueError, "broadcast_f32: invalid arguments"); return NULL; }
    for (i = j = 0; i < nd; i++) {
        vpd_i n = PyLong_AsSsize_t(PyTuple_GET_ITEM(t[0], i)), a = PyLong_AsSsize_t(PyTuple_GET_ITEM(t[1], i)), b = PyLong_AsSsize_t(PyTuple_GET_ITEM(t[2], i));
        if (PyErr_Occurred()) return NULL;
        if (n < 0 || a < 0 || b < 0) { PyErr_SetString(PyExc_ValueError, "broadcast_f32: negative size or stride"); return NULL; }
        total *= n; if (n) { ea += (n-1)*a; eb += (n-1)*b; } if (n == 1) continue;
        if (j && vpq.sa[j-1] == n*a && vpq.sb[j-1] == n*b) { vpq.n[j-1] *= n; vpq.sa[j-1] = a; vpq.sb[j-1] = b; } else { vpq.n[j] = n; vpq.sa[j] = a; vpq.sb[j] = b; j++; }
    }
    if (!total) Py_RETURN_NONE;
    if (!j) { vpq.n[0] = 1; vpq.sa[0] = vpq.sb[0] = 0; j = 1; }
    need[0] = ea*4; need[1] = eb*4; need[2] = total*4;
    for (i = 0; i < 3; i++) if (!vpr_get(o[i], &v[i], i == 2, need[i])) { while (i--) PyBuffer_Release(&v[i]); return NULL; }
    vpq.nd = j; vpq.op = op; vpq.a = v[0].buf; vpq.b = v[1].buf; vpq.o = v[2].buf; vpq.outer = total / vpq.n[j-1];
    if (j == 1) { vpq.split = 32768; vpc_run(vpq_task, (total + 32767) / 32768, (double)total); }
    else { vpq.split = 32768 / vpq.n[j-1] + 1; vpc_run(vpq_task, (vpq.outer + vpq.split - 1) / vpq.split, (double)total); }
    for (i = 0; i < 3; i++) PyBuffer_Release(&v[i]);
    Py_RETURN_NONE;
}

/* ── many small products C[b] = A[b] B[b], one task each; packing room is on the worker's heap ─────────── */
static const float *vpb_A, *vpb_B; static float *vpb_C; static vpd_i vpb_m, vpb_k, vpb_n, vpb_per, vpb_cnt; static volatile int vpb_nomem;
static void vpb_one(const float *A, const float *B, float *C, float *P) {
    vpd_i m = vpb_m, K = vpb_k, n = vpb_n, i, j, p, q, r, k0;
    for (k0 = 0; k0 < K; k0 += 256) {
        vpd_i k = K - k0 < 256 ? K - k0 : 256;
        for (j = 0; j < n; j += 16) { vpd_i w = n - j < 16 ? n - j : 16; float *d = P + j*k; if (w == 16) for (p = 0; p < k; p++) { _mm256_storeu_ps(d + p*16, _mm256_loadu_ps(B + (k0+p)*n + j)); _mm256_storeu_ps(d + p*16 + 8, _mm256_loadu_ps(B + (k0+p)*n + j + 8)); }
            else for (p = 0; p < k; p++) for (q = 0; q < 16; q++) d[p*16+q] = q < w ? B[(k0+p)*n + j + q] : 0; }
        for (j = 0; j < n; j += 16) for (i = 0; i < m; i += 6) {
            vpd_i h = m - i < 6 ? m - i : 6, w = n - j < 16 ? n - j : 16; const float *u = P + j*k, *a = A + i*K + k0; float *c = C + i*n + j, t[16];
#define VPB_Z(r) __m256 x##r = _mm256_setzero_ps(), y##r = _mm256_setzero_ps();
#define VPB_F(r) v = _mm256_broadcast_ss(a + r*K + p); x##r = _mm256_fmadd_ps(v, e, x##r); y##r = _mm256_fmadd_ps(v, f, y##r);
#define VPB_S(r) { float *z = c + r*n; if (w == 16) { if (k0) { x##r = _mm256_add_ps(x##r, _mm256_loadu_ps(z)); y##r = _mm256_add_ps(y##r, _mm256_loadu_ps(z+8)); } _mm256_storeu_ps(z, x##r); _mm256_storeu_ps(z+8, y##r); } \
                   else { _mm256_storeu_ps(t, x##r); _mm256_storeu_ps(t+8, y##r); for (q = 0; q < w; q++) z[q] = k0 ? z[q] + t[q] : t[q]; } }
            if (h == 6) { VPB_Z(0) VPB_Z(1) VPB_Z(2) VPB_Z(3) VPB_Z(4) VPB_Z(5)
                for (p = 0; p < k; p++) { __m256 e = _mm256_loadu_ps(u + p*16), f = _mm256_loadu_ps(u + p*16 + 8), v; VPB_F(0) VPB_F(1) VPB_F(2) VPB_F(3) VPB_F(4) VPB_F(5) }
                VPB_S(0) VPB_S(1) VPB_S(2) VPB_S(3) VPB_S(4) VPB_S(5)
            } else for (r = 0; r < h; r++, a += K, c += n) { VPB_Z(0) for (p = 0; p < k; p++) { __m256 e = _mm256_loadu_ps(u + p*16), f = _mm256_loadu_ps(u + p*16 + 8), v; VPB_F(0) } VPB_S(0) }
        }
    }
}
static void vpb_task(vpd_i t) {
    vpd_i b = t * vpb_per, e = b + vpb_per < vpb_cnt ? b + vpb_per : vpb_cnt; float *P = (float*)malloc((size_t)(vpb_k < 256 ? vpb_k : 256) * (vpb_n + 16) * 4);
    if (!P) { vpb_nomem = 1; return; }
    for (; b < e; b++) vpb_one(vpb_A + b*vpb_m*vpb_k, vpb_B + b*vpb_k*vpb_n, vpb_C + b*vpb_m*vpb_n, P);
    free(P);
}
static PyObject* py_bmm_par_f32(PyObject *self, PyObject *args) {                  /* (A, B, C, batch, M, K, N) */
    PyObject *o[3]; Py_buffer v[3]; int i; vpd_i need[3]; double w; (void)self;
    if (!PyArg_ParseTuple(args, "OOOnnnn", &o[0], &o[1], &o[2], &vpb_cnt, &vpb_m, &vpb_k, &vpb_n)) return NULL;
    if (vpb_cnt < 1 || vpb_m < 1 || vpb_k < 1 || vpb_n < 1) { PyErr_SetString(PyExc_ValueError, "bmm: empty shape"); return NULL; }
    need[0] = vpb_cnt*vpb_m*vpb_k*4; need[1] = vpb_cnt*vpb_k*vpb_n*4; need[2] = vpb_cnt*vpb_m*vpb_n*4;
    for (i = 0; i < 3; i++) if (!vpr_get(o[i], &v[i], i == 2, need[i])) { while (i--) PyBuffer_Release(&v[i]); return NULL; }
    vpb_A = v[0].buf; vpb_B = v[1].buf; vpb_C = v[2].buf; w = (double)vpb_m * vpb_k * vpb_n; vpb_per = w > 100000 ? 1 : (vpd_i)(100000 / w) + 1; vpb_nomem = 0;
    vpc_run(vpb_task, (vpb_cnt + vpb_per - 1) / vpb_per, w * vpb_cnt);
    for (i = 0; i < 3; i++) PyBuffer_Release(&v[i]);
    if (vpb_nomem) return PyErr_NoMemory();
    Py_RETURN_NONE;
}

/* ── layer normalisation over rows of D numbers: value, or gradients of x, weight and bias ─────────────── */
#define VPN_PARTS 16
static struct { const float *x, *w, *b, *g; float *o; double *dw, *db; vpd_i D, rows; double eps; } vpn;
static float vpn_sum(__m256 v) { __m128 x = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1)); x = _mm_add_ps(x, _mm_movehl_ps(x, x)); return _mm_cvtss_f32(_mm_add_ss(x, _mm_shuffle_ps(x, x, 1))); }
static void vpn_stats(const float *x, vpd_i D, double *mean, double *scale) {       /* sums per 1024 numbers, collected in double */
    double s = 0, q = 0; vpd_i i = 0, e; float m;
    while (i + 8 <= D) { __m256 a = _mm256_setzero_ps(), b = a; e = i + 1024 < D ? i + 1024 : D; for (; i + 16 <= e; i += 16) { a = _mm256_add_ps(a, _mm256_loadu_ps(x+i)); b = _mm256_add_ps(b, _mm256_loadu_ps(x+i+8)); } for (; i + 8 <= e; i += 8) a = _mm256_add_ps(a, _mm256_loadu_ps(x+i)); s += vpn_sum(_mm256_add_ps(a, b)); }
    for (; i < D; i++) s += x[i]; *mean = s / D; m = (float)*mean; i = 0; s = 0;
    { const __m256 vm = _mm256_set1_ps(m); while (i + 8 <= D) { __m256 a = _mm256_setzero_ps(), b = a; e = i + 1024 < D ? i + 1024 : D;
        for (; i + 16 <= e; i += 16) { __m256 c = _mm256_sub_ps(_mm256_loadu_ps(x+i), vm), d = _mm256_sub_ps(_mm256_loadu_ps(x+i+8), vm); a = _mm256_fmadd_ps(c, c, a); b = _mm256_fmadd_ps(d, d, b); }
        for (; i + 8 <= e; i += 8) { __m256 c = _mm256_sub_ps(_mm256_loadu_ps(x+i), vm); a = _mm256_fmadd_ps(c, c, a); } q += vpn_sum(_mm256_add_ps(a, b)); } }
    for (; i < D; i++) { double d = x[i] - m; q += d * d; }
    s = *mean - m; *scale = 1 / sqrt(q / D - s * s + vpn.eps);
}
static void vpn_task(vpd_i t) {
    vpd_i D = vpn.D, r = vpn.rows * t / VPN_PARTS, e = vpn.rows * (t+1) / VPN_PARTS, i; double mean, scale;
    for (; r < e; r++) {
        const float *x = vpn.x + r*D, *w = vpn.w, *b = vpn.b, *g; float *o = vpn.o + r*D, m, s; __m256 vm, vs; vpn_stats(x, D, &mean, &scale); m = (float)mean; s = (float)scale; vm = _mm256_set1_ps(m); vs = _mm256_set1_ps(s); i = 0;
        if (!vpn.g) {
            for (; i + 8 <= D; i += 8) { __m256 y = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(x+i), vm), vs); if (w) y = _mm256_mul_ps(y, _mm256_loadu_ps(w+i)); if (b) y = _mm256_add_ps(y, _mm256_loadu_ps(b+i)); _mm256_storeu_ps(o+i, y); }
            for (; i < D; i++) { float y = (x[i] - m) * s; if (w) y *= w[i]; if (b) y += b[i]; o[i] = y; }
            continue;
        }
        g = vpn.g + r*D; { double sg = 0, sy = 0; double *dw = vpn.dw + t*D, *db = vpn.db + t*D;    /* dx = s (h - mean h - y mean(h y)), h = g w */
            while (i + 8 <= D) { vpd_i q = i + 1024 < D ? i + 1024 : D; __m256 a = _mm256_setzero_ps(), c = a;
                for (; i + 8 <= q; i += 8) { __m256 y = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(x+i), vm), vs), h = _mm256_loadu_ps(g+i), gy = _mm256_mul_ps(h, y);
                    if (vpn.dw) { _mm256_storeu_pd(dw+i, _mm256_add_pd(_mm256_loadu_pd(dw+i), _mm256_cvtps_pd(_mm256_castps256_ps128(gy)))); _mm256_storeu_pd(dw+i+4, _mm256_add_pd(_mm256_loadu_pd(dw+i+4), _mm256_cvtps_pd(_mm256_extractf128_ps(gy, 1)))); }
                    if (vpn.db) { _mm256_storeu_pd(db+i, _mm256_add_pd(_mm256_loadu_pd(db+i), _mm256_cvtps_pd(_mm256_castps256_ps128(h)))); _mm256_storeu_pd(db+i+4, _mm256_add_pd(_mm256_loadu_pd(db+i+4), _mm256_cvtps_pd(_mm256_extractf128_ps(h, 1)))); }
                    if (w) h = _mm256_mul_ps(h, _mm256_loadu_ps(w+i)); _mm256_storeu_ps(o+i, h); a = _mm256_add_ps(a, h); c = _mm256_fmadd_ps(h, y, c); }
                sg += vpn_sum(a); sy += vpn_sum(c); }
            for (; i < D; i++) { float y = (x[i] - m) * s, h = g[i]; if (vpn.dw) dw[i] += (double)h * y; if (vpn.db) db[i] += h; if (w) h *= w[i]; o[i] = h; sg += h; sy += (double)h * y; }
            { float mg = (float)(sg / D), my = (float)(sy / D) * s; const __m256 a = _mm256_set1_ps(mg), c = _mm256_set1_ps(my); for (i = 0; i + 8 <= D; i += 8) _mm256_storeu_ps(o+i, _mm256_mul_ps(vs, _mm256_sub_ps(_mm256_sub_ps(_mm256_loadu_ps(o+i), a), _mm256_mul_ps(c, _mm256_sub_ps(_mm256_loadu_ps(x+i), vm)))));
              for (; i < D; i++) o[i] = s * (o[i] - mg - my * (x[i] - m)); } }
    }
}
static PyObject* py_vpn_layer_norm(PyObject *self, PyObject *args) {               /* (x, weight, bias, g, out, dweight, dbias, D, eps) */
    PyObject *o[7]; Py_buffer v[7]; int i, have[7], p, bwd; vpd_i D, j, n; double *acc = NULL; (void)self;
    if (!PyArg_ParseTuple(args, "OOOOOOOnd", &o[0], &o[1], &o[2], &o[3], &o[4], &o[5], &o[6], &D, &vpn.eps)) return NULL;
    if (D < 1 || o[0] == Py_None || o[4] == Py_None) { PyErr_SetString(PyExc_ValueError, "layer_norm: invalid arguments"); return NULL; }
    for (i = 0; i < 7; i++) have[i] = o[i] != Py_None;
    if (PyObject_GetBuffer(o[0], &v[0], PyBUF_SIMPLE) < 0) return NULL; n = v[0].len / 4;
    for (i = 1; i < 7; i++) if (have[i] && !vpr_get(o[i], &v[i], i > 3, (i == 3 || i == 4 ? n : D) * 4)) { while (i--) if (have[i]) PyBuffer_Release(&v[i]); return NULL; }
    bwd = have[3]; if (n % D) { PyErr_SetString(PyExc_ValueError, "layer_norm: the input does not divide into rows"); goto done; }
    if (bwd && (have[5] || have[6]) && !(acc = (double*)calloc((size_t)(2 * VPN_PARTS) * D, 8))) { PyErr_NoMemory(); goto done; }
    vpn.x = v[0].buf; vpn.w = have[1] ? v[1].buf : NULL; vpn.b = have[2] ? v[2].buf : NULL; vpn.g = bwd ? v[3].buf : NULL; vpn.o = v[4].buf; vpn.D = D; vpn.rows = n / D;
    vpn.dw = have[5] ? acc : NULL; vpn.db = have[6] ? acc + VPN_PARTS * D : NULL; vpc_run(vpn_task, VPN_PARTS, (double)n * 3);
    for (i = 5; i < 7; i++) if (bwd && have[i]) for (j = 0; j < D; j++) { double s = 0; for (p = 0; p < VPN_PARTS; p++) s += (i == 5 ? vpn.dw : vpn.db)[p*D + j]; ((float*)v[i].buf)[j] = (float)s; }
    free(acc);
done:
    for (i = 0; i < 7; i++) if (have[i]) PyBuffer_Release(&v[i]);
    if (PyErr_Occurred()) return NULL;
    Py_RETURN_NONE;
}

/* ── batch norm over (N, C, HW): per channel, two passes in double for the statistics ─────────────────────────────────── */
static const float *vbn_x, *vbn_w, *vbn_b, *vbn_g, *vbn_mean, *vbn_rstd; static float *vbn_o, *vbn_m, *vbn_v, *vbn_r, *vbn_dx, *vbn_dw, *vbn_db;
static vpd_i vbn_N, vbn_C, vbn_HW; static double vbn_eps;
static double vbn_sum(const float *p, vpd_i n) {
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(); vpd_i i = 0; double s;
    for (; i + 16 <= n; i += 16) { a0 = _mm256_add_ps(a0, _mm256_loadu_ps(p+i)); a1 = _mm256_add_ps(a1, _mm256_loadu_ps(p+i+8)); }
    a0 = _mm256_add_ps(a0, a1); { float t[8]; _mm256_storeu_ps(t, a0); s = (double)t[0]+t[1]+t[2]+t[3]+t[4]+t[5]+t[6]+t[7]; }
    for (; i < n; i++) s += p[i];
    return s;
}
static double vbn_ssd(const float *p, vpd_i n, float m) {           /* sum of squared deviations from m */
    const __m256 mm = _mm256_set1_ps(m); __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(); vpd_i i = 0; double s;
    for (; i + 16 <= n; i += 16) { __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(p+i), mm), d1 = _mm256_sub_ps(_mm256_loadu_ps(p+i+8), mm);
        a0 = _mm256_fmadd_ps(d0, d0, a0); a1 = _mm256_fmadd_ps(d1, d1, a1); }
    a0 = _mm256_add_ps(a0, a1); { float t[8]; _mm256_storeu_ps(t, a0); s = (double)t[0]+t[1]+t[2]+t[3]+t[4]+t[5]+t[6]+t[7]; }
    for (; i < n; i++) { double d = (double)p[i] - m; s += d * d; }
    return s;
}
static void vbn_fwd_task(vpd_i c) {
    vpd_i n, i, HW = vbn_HW, M = vbn_N * HW; double s = 0, q = 0; float mean, rstd, sc, sh;
    for (n = 0; n < vbn_N; n++) s += vbn_sum(vbn_x + (n * vbn_C + c) * HW, HW);
    mean = (float)(s / M);
    for (n = 0; n < vbn_N; n++) q += vbn_ssd(vbn_x + (n * vbn_C + c) * HW, HW, mean);
    rstd = (float)(1.0 / sqrt(q / M + vbn_eps));
    vbn_m[c] = mean; vbn_v[c] = (float)(q / M); vbn_r[c] = rstd;
    sc = rstd * (vbn_w ? vbn_w[c] : 1.0f); sh = (vbn_b ? vbn_b[c] : 0.0f) - mean * sc;
    { const __m256 S = _mm256_set1_ps(sc), H = _mm256_set1_ps(sh);
      for (n = 0; n < vbn_N; n++) { const float *x = vbn_x + (n * vbn_C + c) * HW; float *o = vbn_o + (n * vbn_C + c) * HW;
          for (i = 0; i + 8 <= HW; i += 8) _mm256_storeu_ps(o+i, _mm256_fmadd_ps(_mm256_loadu_ps(x+i), S, H));
          for (; i < HW; i++) o[i] = x[i] * sc + sh; } }
}
static void vbn_bwd_task(vpd_i c) {
    vpd_i n, i, HW = vbn_HW, M = vbn_N * HW; const float mean = vbn_mean[c], rstd = vbn_rstd[c], w = vbn_w ? vbn_w[c] : 1.0f;
    double sg = 0, sgx = 0;
    for (n = 0; n < vbn_N; n++) {
        const float *g = vbn_g + (n * vbn_C + c) * HW, *x = vbn_x + (n * vbn_C + c) * HW;
        __m256 a = _mm256_setzero_ps(), b = _mm256_setzero_ps(); const __m256 mm = _mm256_set1_ps(mean); float t[8]; double pa, pb;
        for (i = 0; i + 8 <= HW; i += 8) { __m256 gv = _mm256_loadu_ps(g+i); a = _mm256_add_ps(a, gv); b = _mm256_fmadd_ps(gv, _mm256_sub_ps(_mm256_loadu_ps(x+i), mm), b); }
        _mm256_storeu_ps(t, a); pa = (double)t[0]+t[1]+t[2]+t[3]+t[4]+t[5]+t[6]+t[7];
        _mm256_storeu_ps(t, b); pb = (double)t[0]+t[1]+t[2]+t[3]+t[4]+t[5]+t[6]+t[7];
        for (; i < HW; i++) { pa += g[i]; pb += (double)g[i] * (x[i] - mean); }
        sg += pa; sgx += pb;
    }
    sgx *= rstd;                                                     /* sum of g * xhat */
    if (vbn_db) vbn_db[c] = (float)sg;
    if (vbn_dw) vbn_dw[c] = (float)sgx;
    if (vbn_dx) {
        const float k = (float)(w * rstd), mg = (float)(sg / M), mx = (float)(sgx / M);
        const __m256 K = _mm256_set1_ps(k), MG = _mm256_set1_ps(mg), MXR = _mm256_set1_ps(mx * rstd), MM = _mm256_set1_ps(mean);
        for (n = 0; n < vbn_N; n++) {
            const float *g = vbn_g + (n * vbn_C + c) * HW, *x = vbn_x + (n * vbn_C + c) * HW; float *d = vbn_dx + (n * vbn_C + c) * HW;
            for (i = 0; i + 8 <= HW; i += 8) {                       /* dx = w rstd (g - mean(g) - xhat mean(g xhat)) */
                __m256 xh = _mm256_sub_ps(_mm256_loadu_ps(x+i), MM);
                _mm256_storeu_ps(d+i, _mm256_mul_ps(K, _mm256_sub_ps(_mm256_sub_ps(_mm256_loadu_ps(g+i), MG), _mm256_mul_ps(xh, MXR))));
            }
            for (; i < HW; i++) d[i] = k * (g[i] - mg - (x[i] - mean) * rstd * mx);
        }
    }
}
/* bn_train_nchw(x, weight|None, bias|None, out, mean, var, rstd, N, C, HW, eps): normalise with the batch statistics; var is biased */
static PyObject* py_bn_train_nchw(PyObject *self, PyObject *args) {
    PyObject *o[7]; Py_buffer v[7]; int i, have[7]; vpd_i N, C, HW; double eps; (void)self;
    if (!PyArg_ParseTuple(args, "OOOOOOOnnnd", &o[0], &o[1], &o[2], &o[3], &o[4], &o[5], &o[6], &N, &C, &HW, &eps)) return NULL;
    for (i = 0; i < 7; i++) {
        have[i] = o[i] != Py_None;
        if (have[i] && !vpr_get(o[i], &v[i], i >= 3, (i == 0 || i == 3 ? N * C * HW : C) * 4)) { while (i--) if (have[i]) PyBuffer_Release(&v[i]); return NULL; }
    }
    vbn_x = v[0].buf; vbn_w = have[1] ? v[1].buf : NULL; vbn_b = have[2] ? v[2].buf : NULL; vbn_o = v[3].buf; vbn_m = v[4].buf; vbn_v = v[5].buf; vbn_r = v[6].buf;
    vbn_N = N; vbn_C = C; vbn_HW = HW; vbn_eps = eps;
    vpc_run(vbn_fwd_task, C, (double)N * C * HW * 4);
    for (i = 0; i < 7; i++) if (have[i]) PyBuffer_Release(&v[i]);
    Py_RETURN_NONE;
}
/* bn_back_nchw(g, x, mean, rstd, weight|None, dx|None, dweight|None, dbias|None, N, C, HW) */
static PyObject* py_bn_back_nchw(PyObject *self, PyObject *args) {
    PyObject *o[8]; Py_buffer v[8]; int i, have[8]; vpd_i N, C, HW; (void)self;
    if (!PyArg_ParseTuple(args, "OOOOOOOOnnn", &o[0], &o[1], &o[2], &o[3], &o[4], &o[5], &o[6], &o[7], &N, &C, &HW)) return NULL;
    for (i = 0; i < 8; i++) {
        have[i] = o[i] != Py_None;
        if (have[i] && !vpr_get(o[i], &v[i], i >= 5, (i <= 1 || i == 5 ? N * C * HW : C) * 4)) { while (i--) if (have[i]) PyBuffer_Release(&v[i]); return NULL; }
    }
    vbn_g = v[0].buf; vbn_x = v[1].buf; vbn_mean = v[2].buf; vbn_rstd = v[3].buf; vbn_w = have[4] ? v[4].buf : NULL;
    vbn_dx = have[5] ? v[5].buf : NULL; vbn_dw = have[6] ? v[6].buf : NULL; vbn_db = have[7] ? v[7].buf : NULL;
    vbn_N = N; vbn_C = C; vbn_HW = HW;
    vpc_run(vbn_bwd_task, C, (double)N * C * HW * 5);
    for (i = 0; i < 8; i++) if (have[i]) PyBuffer_Release(&v[i]);
    Py_RETURN_NONE;
}

/* ── cross entropy: loss[r] = log(sum e^x[r]) - x[r][t]; grad (optional) = softmax(x) - onehot. A negative t skips the row ─── */
static const float *vpx_x; static float *vpx_l, *vpx_g; static const int64_t *vpx_t; static vpd_i vpx_c, vpx_n, vpx_per;
static void vpx_task(vpd_i k) {
    vpd_i r = k * vpx_per, e = r + vpx_per < vpx_n ? r + vpx_per : vpx_n, c = vpx_c, i;
    for (; r < e; r++) {
        const float *x = vpx_x + r*c; float *g = vpx_g ? vpx_g + r*c : NULL, m; double s; int64_t t = vpx_t[r];
        if (t < 0) { vpx_l[r] = 0; if (g) memset(g, 0, (size_t)c * 4); continue; }
        m = vpo_max1(x, c); s = vpo_exp_row(x, g, c, m); vpx_l[r] = (float)(log(s) + ((double)m - x[t]));
        if (g) { const __m256 q = _mm256_set1_ps((float)(1 / s)); for (i = 0; i + 8 <= c; i += 8) _mm256_storeu_ps(g+i, _mm256_mul_ps(q, _mm256_loadu_ps(g+i))); for (; i < c; i++) g[i] *= (float)(1 / s); g[t] -= 1; }
    }
}
static PyObject* py_vpx_cross_entropy(PyObject *self, PyObject *args) {            /* (x, targets int64, loss, grad or None, C) */
    PyObject *o[4]; Py_buffer v[4]; int i, nv; vpd_i need[4], C, r; (void)self;
    if (!PyArg_ParseTuple(args, "OOOOn", &o[0], &o[1], &o[2], &o[3], &C)) return NULL;
    if (PyObject_GetBuffer(o[1], &v[1], PyBUF_SIMPLE) < 0) return NULL; vpx_n = v[1].len / 8; PyBuffer_Release(&v[1]);
    if (C < 1) { PyErr_SetString(PyExc_ValueError, "cross_entropy: no classes"); return NULL; }
    need[0] = need[3] = vpx_n * C * 4; need[1] = vpx_n * 8; need[2] = vpx_n * 4; nv = o[3] == Py_None ? 3 : 4;
    for (i = 0; i < nv; i++) if (!vpr_get(o[i], &v[i], i > 1, need[i])) { while (i--) PyBuffer_Release(&v[i]); return NULL; }
    vpx_x = v[0].buf; vpx_t = v[1].buf; vpx_l = v[2].buf; vpx_g = nv == 4 ? v[3].buf : NULL; vpx_c = C; vpx_per = 8192 / C + 1;
    for (r = 0; r < vpx_n && vpx_t[r] < C; r++);
    if (r < vpx_n) PyErr_SetString(PyExc_IndexError, "cross_entropy: a target is not a class"); else vpc_run(vpx_task, (vpx_n + vpx_per - 1) / vpx_per, (double)vpx_n * C * 4);
    for (i = 0; i < nv; i++) PyBuffer_Release(&v[i]);
    if (r < vpx_n) return NULL;
    Py_RETURN_NONE;
}
/* cast_f(src, dst): float -> double or double -> float, chosen by the buffer sizes */
static const void *vpt_s; static void *vpt_d; static vpd_i vpt_n; static int vpt_up;
static void vpt_task(vpd_i t) {
    vpd_i i = t * 65536, e = i + 65536 < vpt_n ? i + 65536 : vpt_n;
    if (vpt_up) { const float *s = vpt_s; double *d = vpt_d; for (; i + 4 <= e; i += 4) _mm256_storeu_pd(d+i, _mm256_cvtps_pd(_mm_loadu_ps(s+i))); for (; i < e; i++) d[i] = s[i]; }
    else { const double *s = vpt_s; float *d = vpt_d; for (; i + 4 <= e; i += 4) _mm_storeu_ps(d+i, _mm256_cvtpd_ps(_mm256_loadu_pd(s+i))); for (; i < e; i++) d[i] = (float)s[i]; }
}
static PyObject* py_cast_f(PyObject *self, PyObject *args) {
    PyObject *o[2]; Py_buffer a, b; (void)self; if (!PyArg_ParseTuple(args, "OO", &o[0], &o[1]) || !vpr_get(o[0], &a, 0, 0)) return NULL;
    if (!vpr_get(o[1], &b, 1, 0)) { PyBuffer_Release(&a); return NULL; }
    if (b.len == 2 * a.len || a.len == 2 * b.len) { vpt_up = b.len > a.len; vpt_n = (vpt_up ? a.len : b.len) / 4; vpt_s = a.buf; vpt_d = b.buf; vpc_run(vpt_task, (vpt_n + 65535) / 65536, (double)vpt_n); }
    else PyErr_SetString(PyExc_ValueError, "cast_f: buffer sizes do not fit float and double");
    PyBuffer_Release(&a); PyBuffer_Release(&b); if (PyErr_Occurred()) return NULL; Py_RETURN_NONE;
}
/* half_codes(src, dst, kind): float -> 16-bit codes or back, chosen by the buffer sizes. kind 0 IEEE half, 1 bfloat16.
 * Rounds to nearest even; every nan becomes the quiet nan. */
static int vph_kind;
static void vph_task(vpd_i t) {
    vpd_i i = t * 65536, e = i + 65536 < vpt_n ? i + 65536 : vpt_n; __m256i one = _mm256_set1_epi32(1);
    if (vpt_up) {
        const uint16_t *s = vpt_s; float *d = vpt_d;
        if (vph_kind) { for (; i + 8 <= e; i += 8) _mm256_storeu_ps(d+i, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(s+i))), 16))); for (; i < e; i++) { uint32_t v = (uint32_t)s[i] << 16; memcpy(d+i, &v, 4); } }
        else { for (; i + 8 <= e; i += 8) _mm256_storeu_ps(d+i, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(s+i)))); for (; i < e; i++) d[i] = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(s[i]))); }
    } else {
        const float *s = vpt_s; uint16_t *d = vpt_d;
        for (; i < e; i += 8) {
            float in[8] = {0}; uint16_t out[8]; vpd_i w = e - i < 8 ? e - i : 8, j; __m256 x; __m128i r;
            if (w == 8) x = _mm256_loadu_ps(s+i); else { memcpy(in, s+i, (size_t)w * 4); x = _mm256_loadu_ps(in); }
            if (vph_kind) {
                __m256i b = _mm256_castps_si256(x), q = _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(b, _mm256_set1_epi32(0x7fff)), _mm256_and_si256(_mm256_srli_epi32(b, 16), one)), 16);
                q = _mm256_blendv_epi8(q, _mm256_set1_epi32(0x7fc0), _mm256_castps_si256(_mm256_cmp_ps(x, x, _CMP_UNORD_Q))); q = _mm256_and_si256(q, _mm256_set1_epi32(0xffff));
                r = _mm_packus_epi32(_mm256_castsi256_si128(q), _mm256_extracti128_si256(q, 1));
            } else r = _mm256_cvtps_ph(x, _MM_FROUND_TO_NEAREST_INT);
            if (w == 8) _mm_storeu_si128((__m128i*)(d+i), r); else { _mm_storeu_si128((__m128i*)out, r); for (j = 0; j < w; j++) d[i+j] = out[j]; }
        }
    }
}
static void vph_run(const void *s, void *d, vpd_i n, int kind, int up) {       /* up: n codes to float; else n floats to codes */
    vph_kind = kind; vpt_up = up; vpt_n = n; vpt_s = s; vpt_d = d; vpc_run(vph_task, (n + 65535) / 65536, (double)n);
}
static PyObject* py_half_codes(PyObject *self, PyObject *args) {
    PyObject *o[2]; Py_buffer a, b; int kind; (void)self; if (!PyArg_ParseTuple(args, "OOi", &o[0], &o[1], &kind) || !vpr_get(o[0], &a, 0, 0)) return NULL;
    if (!vpr_get(o[1], &b, 1, 0)) { PyBuffer_Release(&a); return NULL; }
    if (b.len == 2 * a.len || a.len == 2 * b.len) vph_run(a.buf, b.buf, (b.len > a.len ? a.len : b.len) / 2, kind, b.len > a.len);
    else PyErr_SetString(PyExc_ValueError, "half_codes: buffer sizes do not fit float and 16-bit codes");
    PyBuffer_Release(&a); PyBuffer_Release(&b); if (PyErr_Occurred()) return NULL; Py_RETURN_NONE;
}
#define VPD_METHODS {"half_codes", py_half_codes, METH_VARARGS, "half_codes(src, dst, kind): float to float16 (0) or bfloat16 (1) codes, or back"}, \
    {"cast_f", py_cast_f, METH_VARARGS, "cast_f(src, dst): float to double or back"}, \
    {"linalg", py_linalg, METH_VARARGS, "linalg(op, A, B, C, batch, m, n, k) -> status per matrix"}, \
    {"broadcast_f32", py_broadcast_f32, METH_VARARGS, "broadcast_f32(op, a, b, out, shape, strides a, strides b); op: + - * /"}, \
    {"bmm_par_f32", py_bmm_par_f32, METH_VARARGS, "bmm_par_f32(A, B, C, batch, M, K, N)"}, \
    {"layer_norm_rows", py_vpn_layer_norm, METH_VARARGS, "layer_norm_f32(x, weight, bias, g, out, dweight, dbias, D, eps)"}, \
    {"cross_entropy_rows", py_vpx_cross_entropy, METH_VARARGS, "cross_entropy_f32(x, targets, loss, grad, C)"}, \
    {"bn_train_nchw", py_bn_train_nchw, METH_VARARGS, "bn_train_nchw(x, weight, bias, out, mean, var, rstd, N, C, HW, eps)"}, \
    {"bn_back_nchw", py_bn_back_nchw, METH_VARARGS, "bn_back_nchw(g, x, mean, rstd, weight, dx, dweight, dbias, N, C, HW)"},
#endif
