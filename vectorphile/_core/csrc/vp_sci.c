/* _vp_sci: the numerical core of vectorphile.scipy.
 *   smap          special functions, element by element (all of double precision)
 *   schur, zschur Schur forms; zlu for complex determinants and solves
 *   lfilter, sosfilt, corr1d, corrnd, ranknd   filters
 *   label, edt, spline_filter, spline_eval      images of any dimension */
#define PY_SSIZE_T_CLEAN
#define _USE_MATH_DEFINES
#include <Python.h>
#include <math.h>
#include <float.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
typedef Py_ssize_t S;
#ifdef _OPENMP
#include <omp.h>
#endif
#define EPS DBL_EPSILON
#define TINY 1e-300

static int getbuf(PyObject *o, Py_buffer *b, S need, int write, const char *name) {
    if (PyObject_GetBuffer(o, b, PyBUF_C_CONTIGUOUS | (write ? PyBUF_WRITABLE : 0)) < 0) return -1;
    if (b->len < need) { PyErr_Format(PyExc_ValueError, "%s: buffer has %zd bytes, %zd needed", name, b->len, need); PyBuffer_Release(b); return -1; }
    return 0;
}

/* ================================================================ special functions */
static double lgam(double x) { return lgamma(x); }
static int nonpos_int(double x) { return x <= 0 && x == floor(x); }
static double sinpi_(double x) { double r = fmod(x, 2.0); return r == 0 || fabs(r) == 1 ? 0.0 : sin(M_PI * r); }
static double cospi_(double x) { double r = fabs(fmod(x, 2.0)); return r == 0.5 || r == 1.5 ? 0.0 : cos(M_PI * r); }
static double rgamma(double x) { return nonpos_int(x) ? 0.0 : fabs(x) < 170 ? 1.0 / tgamma(x) : (x > 0 ? 1.0 : ((long long)floor(-x) % 2 ? 1.0 : -1.0)) * exp(-lgam(x)); }
static double gammasgn(double x) { return x == 0 ? copysign(1.0, x) : x > 0 ? 1.0 : x == floor(x) ? NAN : ((long long)floor(x) % 2 ? -1.0 : 1.0); }
static double gammaf(double x) { return x == 0 ? copysign(INFINITY, x) : nonpos_int(x) ? NAN : tgamma(x); }
static double gammaln(double x) { return nonpos_int(x) ? INFINITY : lgam(x); }

static double digamma(double x) {
    double r = 0;
    if (x != x || x == INFINITY) return x;
    if (nonpos_int(x)) return x == 0 ? copysign(INFINITY, -x) : NAN;
    if (x < 0) return digamma(1 - x) - M_PI * cospi_(x) / sinpi_(x);
    while (x < 10) { r -= 1 / x; x += 1; }
    double f = 1 / (x * x);
    return r + log(x) - 0.5 / x - f * (1.0/12 - f * (1.0/120 - f * (1.0/252 - f * (1.0/240 - f * (1.0/132 - f * (691.0/32760 - f / 12))))));
}
/* Hurwitz zeta, Euler-Maclaurin */
static double zeta(double s, double q) {
    static const double A[] = {12.0, -720.0, 30240.0, -1209600.0, 47900160.0, -1.8924375803183791606e9, 7.47242496e10, -2.950130727918164224e12, 1.1646782814350067249e14, -4.5979787224074726105e15, 1.8152105401943546773e17, -7.1661652561756670113e18};
    if (s != s || q != q) return NAN;
    if (s == 1) return INFINITY;
    if (s < 1) return NAN;
    if (q <= 0) { if (q == floor(q)) return INFINITY; if (s != floor(s)) return NAN; }
    if (q > 1e8) return (1 / (s - 1) + 1 / (2 * q)) * pow(q, 1 - s);
    double sum = pow(q, -s), a = q, b = 0; int i = 0;
    while (i < 9 || a <= 9) { i++; a += 1; b = pow(a, -s); sum += b; if (fabs(b / sum) < EPS / 2) return sum; }
    double w = a, fac = 1, k = 0; sum += b * w / (s - 1); sum -= 0.5 * b;
    for (i = 0; i < 12; i++) { fac *= s + k; b /= w; double t = fac * b / A[i]; sum += t; if (fabs(t / sum) < EPS / 2) return sum; k += 1; fac *= s + k; b /= w; k += 1; }
    return sum;
}
static double zeta1(double s) {   /* Riemann, all real s */
    if (s >= 1 || s != s) return zeta(s, 1);
    if (s == 0) return -0.5;
    if (s < 0) { if (fmod(s, 2) == 0) return 0; return 2 * pow(2 * M_PI, s - 1) * sin(M_PI * fmod(s, 4) / 2) * tgamma(1 - s) * zeta(1 - s, 1); }
    double e = 0, c, t; int n = 40;                  /* Borwein's alternating sum for 0 < s < 1 */
    double w[41]; w[0] = c = 1; t = 1; for (int i = 1; i <= n; i++) { t *= 4.0 * (n + i - 1) * (n - i + 1) / ((2.0 * i) * (2.0 * i - 1)); c += t; w[i] = c; }
    for (int i = 0; i < n; i++) e += (i % 2 ? -1 : 1) * (w[i] - w[n]) * pow(i + 1, -s);
    return -e / (w[n] * (1 - pow(2, 1 - s)));
}
static double polygamma(double n, double x) {
    if (n == 0) return digamma(x);
    if (n < 0 || n != floor(n)) return NAN;
    if (x <= 0 && x == floor(x)) return INFINITY;
    return (fmod(n, 2) ? 1 : -1) * tgamma(n + 1) * zeta(n + 1, x);
}

/* Loader's saddle-point forms: accurate prefactors for large arguments */
static double stirlerr(double n) {
    if (n < 16) return lgam(n + 1) - (n + 0.5) * log(n) + n - 0.918938533204672741780329736406;
    double m = 1 / (n * n); return (1.0/12 - (1.0/360 - (1.0/1260 - (1.0/1680 - 1.0/1188 * m) * m) * m) * m) / n;
}
static double bd0(double x, double np) {   /* x log(x/np) + np - x */
    if (fabs(x - np) < 0.1 * (x + np)) {
        double v = (x - np) / (x + np), s = (x - np) * v, ej = 2 * x * v; v *= v;
        for (int j = 1; j < 1000; j++) { ej *= v; double s1 = s + ej / (2 * j + 1); if (s1 == s) return s1; s = s1; }
    }
    return x * log(x / np) + np - x;
}
static double pois(double x, double l) {   /* l^x e^-l / gamma(x+1) */
    if (l == 0) return x == 0; if (x == 0) return exp(-l); if (x < 1e-8 || l < 1e-300) return exp(x * log(l) - l - lgam(x + 1));
    return exp(-stirlerr(x) - bd0(x, l)) / sqrt(2 * M_PI * x);
}
static double gser(double a, double x) { double t = 1, s = 1; for (int i = 1; i < 1000000; i++) { t *= x / (a + i); s += t; if (t < s * EPS / 4) break; } return s * pois(a, x); }
static double gcf(double a, double x) {   /* upper, by a continued fraction */
    double b = x + 1 - a, c = 1 / TINY, d = 1 / b, h = d;
    for (int i = 1; i < 1000000; i++) { double an = -i * (i - a); b += 2; d = an * d + b; if (fabs(d) < TINY) d = TINY; c = b + an / c; if (fabs(c) < TINY) c = TINY; d = 1 / d; double e = d * c; h *= e; if (fabs(e - 1) < EPS) break; }
    return h * a * pois(a, x);
}
static double gammainc(double a, double x) { if (a != a || x != x || a < 0 || x < 0) return NAN; if (a == 0) return x > 0 ? 1 : NAN; if (x == 0) return 0; if (x == INFINITY) return a == INFINITY ? NAN : 1; if (a == INFINITY) return 0; return x < a + 1 ? gser(a, x) : 1 - gcf(a, x); }
static double gammaincc(double a, double x) {
    if (a != a || x != x || a < 0 || x < 0) return NAN; if (a == 0) return x > 0 ? 0 : NAN; if (x == 0) return 1; if (x == INFINITY) return a == INFINITY ? NAN : 0; if (a == INFINITY) return 1;
    return x < a + 1 ? 1 - gser(a, x) : gcf(a, x);
}

static double ndtri(double p);
static double gaminv(double a, double p, double q) {   /* x with P(a, x) = p, Q(a, x) = q; the smaller of the two is matched */
    if (!(a > 0) || !(p >= 0) || !(q >= 0) || p > 1 || q > 1) return NAN; if (p == 0) return 0; if (q == 0) return INFINITY;
    int up = q < p; double t = up ? q : p, x, lo = 0, hi = INFINITY;
    double z = up ? -ndtri(q) : ndtri(p), g = 1 - 1 / (9 * a) + z / (3 * sqrt(a)); x = a * g * g * g;
    if (a < 1 || !(g > 0.05)) { double u = (log(p) + lgam(a + 1)) / a; double s = exp(u); if (s < 0.2 * (a + 1) || !(x > 0)) x = s; else if (a < 1 && up) x = -log(q) - lgam(a) > 1 ? -log(q) - lgam(a) + (a - 1) * log(-log(q) - lgam(a)) : 1; }
    if (!(x > 0)) x = 1e-300;
    for (int i = 0; i < 200; i++) {
        double f = up ? t - gammaincc(a, x) : gammainc(a, x) - t;
        if (f == 0) break; if (f > 0) hi = x; else lo = x;
        double d = pois(a, x) * a / x, s = f / d, h = 1 - 0.5 * s * ((a - 1) / x - 1), y = x - (h > 0.5 && h < 2 ? s / h : s);
        if (!(y > lo && y < hi)) y = hi == INFINITY ? 2 * x + 1 : lo == 0 ? x / 16 : 0.5 * (lo + hi);
        if (fabs(y - x) <= 2 * EPS * fabs(x)) { x = y; break; } x = y;
    }
    return x;
}
static double gammaincinv(double a, double p) { return gaminv(a, p, 1 - p); }
static double gammainccinv(double a, double q) { return gaminv(a, 1 - q, q); }

/* x^a y^b / B(a, b), y = 1 - x */
static double betafac(double a, double b, double x, double y) {
    if (a < 1e-3 || b < 1e-3) return exp(a * log(x) + b * log(y) - lgam(a) - lgam(b) + lgam(a + b));
    double n = a + b; return exp(stirlerr(n) - stirlerr(a) - stirlerr(b) - bd0(a, n * x) - bd0(b, n * y)) * sqrt(a * b / (2 * M_PI * n));
}
static double betacf(double a, double b, double x) {
    double qab = a + b, qap = a + 1, qam = a - 1, c = 1, d = 1 - qab * x / qap; if (fabs(d) < TINY) d = TINY; d = 1 / d; double h = d;
    for (int m = 1; m < 100000; m++) {
        double m2 = 2.0 * m, aa = m * (b - m) * x / ((qam + m2) * (a + m2));
        d = 1 + aa * d; if (fabs(d) < TINY) d = TINY; c = 1 + aa / c; if (fabs(c) < TINY) c = TINY; d = 1 / d; h *= d * c;
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
        d = 1 + aa * d; if (fabs(d) < TINY) d = TINY; c = 1 + aa / c; if (fabs(c) < TINY) c = TINY; d = 1 / d; double e = d * c; h *= e;
        if (fabs(e - 1) < EPS) break;
    }
    return h;
}
static double ibeta(double a, double b, double x, double y, int upper) {
    if (a != a || b != b || x != x || a < 0 || b < 0 || x < 0 || x > 1) return NAN;
    if (a == 0) return b == 0 ? NAN : upper ? 0 : 1; if (b == 0) return upper ? 1 : 0;
    if (x == 0) return upper; if (y == 0) return !upper;
    if (x < (a + 1) / (a + b + 2)) { double r = betafac(a, b, x, y) * betacf(a, b, x) / a; return upper ? 1 - r : r; }
    double r = betafac(a, b, x, y) * betacf(b, a, y) / b; return upper ? r : 1 - r;
}
static double betainc(double a, double b, double x) { return ibeta(a, b, x, 1 - x, 0); }
static double betaincc(double a, double b, double x) { return ibeta(a, b, x, 1 - x, 1); }
static double betainv(double a, double b, double p, double q, double *yy) {   /* *yy = 1 - x, kept accurate */
    if (!(a > 0) || !(b > 0) || !(p >= 0) || !(q >= 0) || p > 1) return *yy = NAN; if (p == 0) { *yy = 1; return 0; } if (q == 0) { *yy = 0; return 1; }
    /* work on the side where the answer is below its mean, so that small x keeps its digits */
    double mean = a / (a + b);
    if (ibeta(a, b, mean, b / (a + b), 0) < p) { double x1, r = betainv(b, a, q, p, &x1); *yy = r; return x1; }
    double lo = 0, hi = mean, x = exp((log(p) + log(a) + lgam(a) + lgam(b) - lgam(a + b)) / a); int up = q < p; double t = up ? q : p;
    if (!(x < hi)) x = 0.5 * hi; if (x < 1e-300) { *yy = 1; return x; }
    for (int i = 0; i < 300; i++) {
        double y = 1 - x, f = up ? t - ibeta(a, b, x, y, 1) : ibeta(a, b, x, y, 0) - t;
        if (f == 0) break; if (f > 0) hi = x; else lo = x;
        double s = f / (betafac(a, b, x, y) / (x * y)), h = 1 - 0.5 * s * ((a - 1) / x - (b - 1) / y), z = x - (h > 0.5 && h < 2 ? s / h : s);
        if (!(z > lo && z < hi)) z = lo == 0 ? hi / 8 : 0.5 * (lo + hi);
        if (fabs(z - x) <= EPS * x) { x = z; break; } x = z;
    }
    *yy = 1 - x; return x;
}
static double betaincinv(double a, double b, double p) { double y; return betainv(a, b, p, 1 - p, &y); }
static double betainccinv(double a, double b, double q) { double y; return betainv(a, b, 1 - q, q, &y); }

static double ndtr(double x) { return 0.5 * erfc(-x * M_SQRT1_2); }
static double log_ndtr(double x) {
    if (x > -20) return x > 0 ? log1p(-0.5 * erfc(x * M_SQRT1_2)) : log(ndtr(x));
    double s = 1, t = 1, z = 1 / (x * x); for (int i = 1; i < 30; i++) { double u = t * -(2 * i - 1) * z; if (fabs(u) >= fabs(t) || fabs(u) < EPS) break; t = u; s += t; }
    return -0.5 * x * x - log(-x) - 0.918938533204672741780329736406 + log(s);
}
static double ndtri(double p) {   /* Wichura's AS 241, then one step of Halley */
    if (!(p >= 0 && p <= 1)) return NAN; if (p == 0) return -INFINITY; if (p == 1) return INFINITY;
    double q = p - 0.5, r, x;
    if (fabs(q) <= 0.425) { r = 0.180625 - q * q;
        x = q * (((((((2509.0809287301226727 * r + 33430.575583588128105) * r + 67265.770927008700853) * r + 45921.953931549871457) * r + 13731.693765509461125) * r + 1971.5909503065514427) * r + 133.14166789178437745) * r + 3.387132872796366608)
          / (((((((5226.495278852854561 * r + 28729.085735721942674) * r + 39307.89580009271061) * r + 21213.794301586595867) * r + 5394.1960214247511077) * r + 687.1870074920579083) * r + 42.313330701600911252) * r + 1); }
    else { r = sqrt(-log(q < 0 ? p : 1 - p));
        if (r <= 5) { r -= 1.6; x = (((((((7.7454501427834140764e-4 * r + .0227238449892691845833) * r + .24178072517745061177) * r + 1.27045825245236838258) * r + 3.64784832476320460504) * r + 5.7694972214606914055) * r + 4.6303378461565452959) * r + 1.42343711074968357734)
              / (((((((1.05075007164441684324e-9 * r + 5.475938084995344946e-4) * r + .0151986665636164571966) * r + .14810397642748007459) * r + .68976733498510000455) * r + 1.6763848301838038494) * r + 2.05319162663775882187) * r + 1); }
        else { r -= 5; x = (((((((2.01033439929228813265e-7 * r + 2.71155556874348757815e-5) * r + .0012426609473880784386) * r + .026532189526576123093) * r + .29656057182850489123) * r + 1.7848265399172913358) * r + 5.4637849111641143699) * r + 6.6579046435011037772)
              / (((((((2.04426310338993978564e-15 * r + 1.4215117583164458887e-7) * r + 1.8463183175100546818e-5) * r + 7.868691311456132591e-4) * r + .0148753612908506148525) * r + .13692988092273580531) * r + .59983220655588793769) * r + 1); }
        if (q < 0) x = -x; }
    double e = q > 0.4 ? ((1 - p) - 0.5 * erfc(x * M_SQRT1_2)) : ndtr(x) - p, u = e * sqrt(2 * M_PI) * exp(0.5 * x * x); if (fabs(x) < 37) x -= u / (1 + 0.5 * x * u);
    return x;
}
static double erfcinv(double p) { return p == 1 ? 0 : p > 1 ? -erfcinv(2 - p) : -ndtri(0.5 * p) * M_SQRT1_2; }
static double erfinv(double y) {
    if (!(fabs(y) <= 1)) return NAN; if (fabs(y) == 1) return copysign(INFINITY, y); if (fabs(y) < 1e-8) return y * 0.886226925452758013649;
    double x = fabs(y) < 0.7 ? copysign(-ndtri(0.5 * (1 - fabs(y))) * M_SQRT1_2, y) : y > 0 ? erfcinv(1 - y) : -erfcinv(1 + y);
    if (fabs(y) < 0.7) for (int i = 0; i < 2; i++) x -= (erf(x) - y) * 0.886226925452758013649 * exp(x * x); return x;
}
static double stdtr(double v, double t) { if (t == 0) return 0.5; if (t != t || !(v > 0)) return NAN; if (v == INFINITY) return ndtr(t); double d = v + t * t, p = 0.5 * (t * t < v ? ibeta(0.5, 0.5 * v, t * t / d, v / d, 1) : ibeta(0.5 * v, 0.5, v / d, t * t / d, 0)); return t > 0 ? 1 - p : p; }
static double stdtrit(double v, double p) {
    if (!(p >= 0 && p <= 1) || !(v > 0)) return NAN; if (v == INFINITY) return ndtri(p); if (p == 0.5) return 0; if (p == 0 || p == 1) return p ? INFINITY : -INFINITY;
    double q = p < 0.5 ? p : 1 - p, y, x = betainv(0.5 * v, 0.5, 2 * q, 1 - 2 * q, &y), t = sqrt(v * y / x); return p < 0.5 ? -t : t;
}

/* Bessel functions of real order: Temme's series and Steed's continued fractions */
static void temme_gam(double mu, double *g1, double *g2, double *gp, double *gm) {
    static const double c[] = {1.0, 0.5772156649015328606, -0.6558780715202538811, -0.0420026350340952355, 0.1665386113822914895, -0.0421977345555443367, -0.0096219715278769736, 0.0072189432466630995, -0.0011651675918590651, -0.0002152416741149510, 0.0001280502823881162,
        -0.0000201348547807882, -0.0000012504934821427, 0.0000011330272319817, -0.0000002056338416978, 0.0000000061160951045, 0.0000000050020076445, -0.0000000011812745705, 0.0000000001043426711, 0.0000000000077822634, -0.0000000000036968056, 0.0000000000005100370, -0.0000000000000205833, -0.0000000000000053481};
    double m2 = mu * mu, e = 0, o = 0; for (int k = 22; k >= 0; k -= 2) { e = e * m2 + c[k]; o = o * m2 + c[k + 1]; }
    *g1 = -o; *g2 = e; *gp = e + mu * o; *gm = e - mu * o;
}
static int far(double nu, double x); static void hankel(double nu, double x, double *P, double *Q);
static void bessjy(double nu, double x, double *J, double *Y) {
    if (far(nu, x)) {   /* J + iY = sqrt(2 / pi x) e^(i (x - nu pi/2 - pi/4)) (P + iQ) */
        double P, Q, r = sqrt(2 / (M_PI * x)), a = fmod(nu, 4) / 2 + 0.25, ca = cospi_(a), sa = sinpi_(a), cx = cos(x), sx = sin(x), c = cx * ca + sx * sa, z = sx * ca - cx * sa; hankel(nu, x, &P, &Q); *J = r * (P * c - Q * z); *Y = r * (P * z + Q * c); return;
    }   /* x > 0, nu >= 0 */
    if (x > 25 && x > nu * nu / 2) {   /* Hankel's expansion */
        double m = 4 * nu * nu, P = 1, Q = 0, t = 1, z = 8 * x, last = 1; int k;
        for (k = 1; k < 200; k++) { double f = 2.0 * k - 1; t *= (m - f * f) / (k * z); if (fabs(t) > last && k > nu) break; last = fabs(t); switch (k % 4) { case 1: Q += t; break; case 2: P -= t; break; case 3: Q -= t; break; default: P += t; } if (last < EPS / 4) break; }
        double a = fmod(0.5 * nu + 0.25, 2) * M_PI, s = sqrt(2 / (M_PI * x)), cx = cos(x), sx = sin(x), ca = cos(a), sa = sin(a), C = cx * ca + sx * sa, D = sx * ca - cx * sa;
        *J = s * (P * C - Q * D); *Y = s * (P * D + Q * C); return;
    }
    int nl = x < 2 ? (int)(nu + 0.5) : (int)(nu - x + 1.5); if (nl < 0) nl = 0;
    double mu = nu - nl, mu2 = mu * mu, xi = 1 / x, xi2 = 2 * xi, w = xi2 / M_PI, h = nu * xi, b = xi2 * nu, c, d = 0; int sg = 1; if (h < TINY) h = TINY; c = h;
    for (int i = 0; i < 1000000; i++) { b += xi2; d = b - d; if (fabs(d) < TINY) d = TINY; c = b - 1 / c; if (fabs(c) < TINY) c = TINY; d = 1 / d; double e = c * d; h *= e; if (d < 0) sg = -sg; if (fabs(e - 1) <= EPS) break; }
    double rl = sg * 1e-200, rp = h * rl, rl1 = rl, f = nu * xi;
    for (int l = nl; l >= 1; l--) { double t = f * rl + rp; f -= xi; rp = f * t - rl; rl = t; if (fabs(rl) > 1e200) { rl *= 1e-200; rp *= 1e-200; rl1 *= 1e-200; } }
    if (rl == 0) rl = 1e-216; f = rp / rl;
    double jm, ym, y1;
    if (x < 2) {
        double x2 = 0.5 * x, pm = M_PI * mu, fa = fabs(pm) < EPS ? 1 : pm / sin(pm), L = -log(x2), e = mu * L, f2 = fabs(e) < EPS ? 1 : sinh(e) / e, g1, g2, gp, gm; temme_gam(mu, &g1, &g2, &gp, &gm);
        double ff = 2 / M_PI * fa * (g1 * cosh(e) + g2 * f2 * L); e = exp(e); double p = e / (gp * M_PI), q = 1 / (e * M_PI * gm), ph = 0.5 * pm, f3 = fabs(ph) < EPS ? 1 : sin(ph) / ph, r = M_PI * ph * f3 * f3, cc = 1, dd = -x2 * x2, s = ff + r * q, s1 = p;
        for (int i = 1; i < 10000; i++) { ff = (i * ff + p + q) / ((double)i * i - mu2); cc *= dd / i; p /= i - mu; q /= i + mu; double t = cc * (ff + r * q); s += t; s1 += cc * p - i * t; if (fabs(t) < (1 + fabs(s)) * EPS / 4) break; }
        ym = -s; y1 = -s1 * xi2; jm = w / (mu * xi * ym - y1 - f * ym);
    } else {
        double a = 0.25 - mu2, p = -0.5 * xi, q = 1, br = 2 * x, bi = 2, fa = a * xi / (p * p + q * q), cr = br + q * fa, ci = bi + p * fa, den = br * br + bi * bi, dr = br / den, di = -bi / den, lr = cr * dr - ci * di, li = cr * di + ci * dr, t = p * lr - q * li; q = p * li + q * lr; p = t;
        for (int i = 2; i < 100000; i++) { a += 2 * (i - 1); bi += 2; dr = a * dr + br; di = a * di + bi; if (fabs(dr) + fabs(di) < TINY) dr = TINY; fa = a / (cr * cr + ci * ci); cr = br + cr * fa; ci = bi - ci * fa; if (fabs(cr) + fabs(ci) < TINY) cr = TINY;
            den = dr * dr + di * di; dr /= den; di /= -den; lr = cr * dr - ci * di; li = cr * di + ci * dr; t = p * lr - q * li; q = p * li + q * lr; p = t; if (fabs(lr - 1) + fabs(li) < EPS) break; }
        double g = (p - f) / q; jm = copysign(sqrt(w / ((p - f) * g + q)), rl); ym = jm * g; y1 = mu * xi * ym - (g == 0 ? jm * q : ym * (p + q / g));
    }
    *J = rl1 * (jm / rl); for (int i = 1; i <= nl; i++) { double t = (mu + i) * xi2 * y1 - ym; ym = y1; y1 = t; } *Y = ym;
}
static void bessk(double mu, double x, double *k, double *kn) {   /* e^x K_mu and e^x K_mu+1, |mu| <= 1/2 */
    double mu2 = mu * mu, xi = 1 / x, xi2 = 2 * xi, km, k1;
    if (x < 2) {
        double x2 = 0.5 * x, pm = M_PI * mu, fa = fabs(pm) < EPS ? 1 : pm / sin(pm), L = -log(x2), e = mu * L, f2 = fabs(e) < EPS ? 1 : sinh(e) / e, g1, g2, gp, gm; temme_gam(mu, &g1, &g2, &gp, &gm);
        double ff = fa * (g1 * cosh(e) + g2 * f2 * L), s = ff; e = exp(e); double p = 0.5 * e / gp, q = 0.5 / (e * gm), cc = 1, dd = x2 * x2, s1 = p;
        for (int i = 1; i < 10000; i++) { ff = (i * ff + p + q) / ((double)i * i - mu2); cc *= dd / i; p /= i - mu; q /= i + mu; double t = cc * ff; s += t; s1 += cc * (p - i * ff); if (fabs(t) < fabs(s) * EPS / 4) break; }
        km = s * exp(x); k1 = s1 * xi2 * exp(x);
    } else {
        double B = 2 * (1 + x), D = 1 / B, H = D, dh = D, q1 = 0, q2 = 1, a1 = 0.25 - mu2, q = a1, C = a1, a = -a1, s = 1 + q * dh;
        for (int i = 2; i < 100000; i++) { a -= 2 * (i - 1); C = -a * C / i; double qn = (q1 - B * q2) / a; q1 = q2; q2 = qn; q += C * qn; B += 2; D = 1 / (B + a * D); dh = (B * D - 1) * dh; H += dh; double t = q * dh; s += t; if (fabs(t / s) <= EPS / 2) break; }
        km = sqrt(M_PI / (2 * x)) / s; k1 = km * (mu + x + 0.5 - a1 * H) * xi;
    }
    *k = km; *kn = k1;
}
/* For arguments far beyond the order: Hankel's series, sum of (+-) prod (4 nu^2 - (2k-1)^2) / (k 8x) */
static int far(double nu, double x) { return x > 1000 && x > 4 * nu * nu; }
static void hankel(double nu, double x, double *P, double *Q) { double t = 1, p = 1, q = 0, m = 4 * nu * nu; for (int k = 1; k < 60; k++) { t *= (m - (2.0 * k - 1) * (2.0 * k - 1)) / (k * 8 * x); if (k & 1) q += (k & 2) ? -t : t; else p += (k & 2) ? -t : t; if (fabs(t) < EPS / 8) break; } *P = p; *Q = q; }
static double bessk_e(double nu, double x) {
    int nl = (int)(nu + 0.5); double mu = nu - nl, k, k1; bessk(mu, x, &k, &k1);
    for (int i = 1; i <= nl; i++) { double t = (mu + i) * (2 / x) * k1 + k; k = k1; k1 = t; }
    return k;
}
static void bessik(double nu, double x, double *I, double *K) {   /* e^-x I and e^x K, x > 0, nu >= 0 */
    if (far(nu, x)) { double t = 1, r = 1, m = 4 * nu * nu; for (int k = 1; k < 60; k++) { t *= -(m - (2.0 * k - 1) * (2.0 * k - 1)) / (k * 8 * x); r += t; if (fabs(t) < EPS / 8) break; } *I = r / sqrt(2 * M_PI * x); *K = bessk_e(nu, x); return; }
    int nl = (int)(nu + 0.5); double mu = nu - nl, xi = 1 / x, xi2 = 2 * xi, h = nu * xi, b = xi2 * nu, c, d = 0; if (h < TINY) h = TINY; c = h;
    for (int i = 0; i < 1000000; i++) { b += xi2; d = 1 / (b + d); c = b + 1 / c; double e = c * d; h *= e; if (fabs(e - 1) <= EPS) break; }
    double rl = 1e-200, rp = h * rl, rl1 = rl, f = nu * xi;
    for (int l = nl; l >= 1; l--) { double t = f * rl + rp; f -= xi; rp = f * t + rl; rl = t; if (rl > 1e200) { rl *= 1e-200; rp *= 1e-200; rl1 *= 1e-200; } }
    f = rp / rl; double km, k1; bessk(mu, x, &km, &k1);
    double im = xi / (f * km - (mu * xi * km - k1)); *I = im * rl1 / rl;
    for (int i = 1; i <= nl; i++) { double t = (mu + i) * xi2 * k1 + km; km = k1; k1 = t; } *K = km;
}
static double jv(double v, double x) {
    if (v != v || x != x) return NAN;
    if (x < 0) { if (v != floor(v)) return NAN; return (fmod(fabs(v), 2) ? -1 : 1) * jv(v, -x); }
    if (x == 0) return v == 0 ? 1 : v > 0 || v == floor(v) ? 0 : gammasgn(v + 1) * INFINITY;
    if (x == INFINITY) return 0;
    double J, Y; bessjy(fabs(v), x, &J, &Y); return v >= 0 ? J : cospi_(v) * J + sinpi_(v) * Y;   /* v < 0: J_-n = cos(n pi) J_n - sin(n pi) Y_n */
}
static double yv(double v, double x) {
    if (v != v || x != x || x < 0) return NAN; if (x == 0) return -INFINITY; if (x == INFINITY) return 0;
    double J, Y; bessjy(fabs(v), x, &J, &Y); return v >= 0 ? Y : -sinpi_(v) * J + cospi_(v) * Y;
}
static double ive(double v, double x) {
    if (v != v || x != x) return NAN;
    if (x < 0) { if (v != floor(v)) return NAN; return (fmod(fabs(v), 2) ? -1 : 1) * ive(v, -x); }
    if (x == 0) return v == 0 ? 1 : v > 0 || v == floor(v) ? 0 : INFINITY; if (x == INFINITY) return 0;
    double I, K; bessik(fabs(v), x, &I, &K); return v >= 0 ? I : I - 2 / M_PI * sinpi_(v) * K * exp(-2 * x);
}
static double iv(double v, double x) { double r = ive(v, x); return r == 0 ? 0 : fabs(x) > 700 ? copysign(exp(fabs(x) + log(fabs(r))), r) : r * exp(fabs(x)); }
static double kve(double v, double x) { if (v != v || x != x || x < 0) return NAN; if (x == 0) return INFINITY; if (x == INFINITY) return 0; return bessk_e(fabs(v), x); }
static double kv(double v, double x) { return x == INFINITY ? 0 : kve(v, x) * exp(-x); }
static double airyf(double x, int k) {   /* Ai, Ai', Bi, Bi' */
    double z = 2 * pow(fabs(x), 1.5) / 3, J, Y, a = sqrt(fabs(x)), i3 = 1 / sqrt(3.0);
    if (x == 0) return k == 0 ? 0.355028053887817239260 : k == 1 ? -0.258819403792806798405 : k == 2 ? 0.614926627446000735151 : 0.448288357353826357915;
    if (x > 0) { double e = exp(-z); bessik(k % 2 ? 2.0/3 : 1.0/3, z, &J, &Y); if (k == 0) return a * i3 * Y / M_PI * e; if (k == 1) return -x * i3 * Y / M_PI * e; return (k == 2 ? a : x) * (Y / M_PI * e + 2 * i3 * J / e); }
    bessjy(k % 2 ? 2.0/3 : 1.0/3, z, &J, &Y);
    return k == 0 ? 0.5 * a * (J - i3 * Y) : k == 1 ? -0.5 * x * (i3 * Y + J) : k == 2 ? -0.5 * a * (Y + i3 * J) : -0.5 * x * (i3 * J - Y);
}

static double ellipk(double m) { if (m > 1) return NAN; if (m == 1) return INFINITY; if (m == -INFINITY) return 0; double a = 1, b = sqrt(1 - m); for (int i = 0; i < 60 && fabs(a - b) > EPS * a; i++) { double t = 0.5 * (a + b); b = sqrt(a * b); a = t; } return M_PI_2 / a; }
static double ellipe(double m) {
    if (m > 1) return NAN; if (m == 1) return 1; if (m < 0) return sqrt(1 - m) * ellipe(m / (m - 1));
    double a = 1, b = sqrt(1 - m), s = m, p = 1; for (int i = 0; i < 60; i++) { double c = 0.5 * (a - b), t = 0.5 * (a + b); b = sqrt(a * b); a = t; p *= 2; s += p * c * c; if (fabs(c) < EPS * a) break; } return M_PI_2 / a * (1 - 0.5 * s);
}
static double expn(double n, double x) {
    if (n != floor(n) || n < 0 || x < 0 || x != x) return NAN; if (x == 0) return n > 1 ? 1 / (n - 1) : INFINITY; if (n == 0) return exp(-x) / x;
    if (x > 1) { double b = x + n, c = 1 / TINY, d = 1 / b, h = d; for (int i = 1; i < 100000; i++) { double a = -i * (n - 1 + i); b += 2; d = 1 / (a * d + b); c = b + a / c; double e = c * d; h *= e; if (fabs(e - 1) < EPS) break; } return h * exp(-x); }
    double r = n > 1 ? 1 / (n - 1) : -log(x) - 0.577215664901532860607, f = 1; for (int i = 1; i < 10000; i++) { f *= -x / i; double t = i != (int)n - 1 ? -f / (i - (n - 1)) : f * (-log(x) + digamma(n)); r += t; if (fabs(t) < fabs(r) * EPS / 4) break; } return r;
}
static double exp1(double x) { return expn(1, x); }
static double expi(double x) {
    if (x < 0) return -exp1(-x); if (x == 0) return -INFINITY;
    if (x < 40) { double s = 0, t = 1; for (int k = 1; k < 1000; k++) { t *= x / k; s += t / k; if (t / k < EPS / 4 * s) break; } return s + log(x) + 0.577215664901532860607; }
    double s = 1, t = 1; for (int k = 1; k < 200; k++) { double p = t; t *= k / x; if (t < EPS / 4 || t > p) break; s += t; } return exp(x) / x * s;
}
static double gauss(double a, double b, double c, double z) { double t = 1, s = 1; for (int k = 0; k < 10000000; k++) { t *= (a + k) * (b + k) / ((c + k) * (k + 1.0)) * z; s += t; if (fabs(t) < EPS / 4 * fabs(s) || t == 0) break; } return s; }
static double hyp2f1(double a, double b, double c, double z) {
    if (a != a || b != b || c != c || z != z) return NAN; if (z == 0 || a == 0 || b == 0) return 1;
    int pa = nonpos_int(a), pb = nonpos_int(b); if (nonpos_int(c) && !((pa && a > c) || (pb && b > c))) return INFINITY;
    if (pa || pb) return gauss(a, b, c, z); if (z > 1) return NAN;
    double s = c - a - b; if (z == 1) return s > 0 ? tgamma(c) * tgamma(s) * rgamma(c - a) * rgamma(c - b) : INFINITY;
    if (z < 0) return pow(1 - z, -a) * hyp2f1(a, c - b, c, z / (z - 1));
    if (nonpos_int(c - a) || nonpos_int(c - b)) return pow(1 - z, s) * gauss(c - a, c - b, c, z);
    if (z > 0.75 && fabs(s - floor(s + 0.5)) > 1e-3) return tgamma(c) * (tgamma(s) * rgamma(c - a) * rgamma(c - b) * gauss(a, b, 1 - s, 1 - z) + pow(1 - z, s) * tgamma(-s) * rgamma(a) * rgamma(b) * gauss(c - a, c - b, 1 + s, 1 - z));
    return gauss(a, b, c, z);
}
static double hyp1f1(double a, double b, double x) {
    if (nonpos_int(b) && !(nonpos_int(a) && a >= b)) return INFINITY; if (x < 0 && !nonpos_int(a)) return exp(x) * hyp1f1(b - a, b, -x);
    double t = 1, s = 1; for (int k = 0; k < 1000000; k++) { t *= (a + k) / ((b + k) * (k + 1.0)) * x; s += t; if (t == 0 || (k > x - b && fabs(t) < EPS / 4 * fabs(s))) break; } return s;
}
static double entr(double x) { return x > 0 ? -x * log(x) : x == 0 ? 0 : x != x ? x : -INFINITY; }
static double xlogy(double x, double y) { return x == 0 && y == y ? 0 : x * log(y); }
static double xlog1py(double x, double y) { return x == 0 && y == y ? 0 : x * log1p(y); }
static double rel_entr(double x, double y) { return x > 0 && y > 0 ? x * log(x / y) : x == 0 && y >= 0 ? 0 : x != x || y != y ? NAN : INFINITY; }
static double kl_div(double x, double y) { return x > 0 && y > 0 ? x * log(x / y) - x + y : x == 0 && y >= 0 ? y : x != x || y != y ? NAN : INFINITY; }
static double huber(double d, double r) { return d < 0 ? INFINITY : fabs(r) <= d ? 0.5 * r * r : d * (fabs(r) - 0.5 * d); }
static double expit(double x) { return x < 0 ? exp(x) / (1 + exp(x)) : 1 / (1 + exp(-x)); }
static double logit(double p) { return p < 0.3 || p > 0.65 ? log(p / (1 - p)) : (p -= 0.5, log1p(2 * p) - log1p(-2 * p)); }
static double betaln(double a, double b);
static double betaf(double a, double b) { return a + b < 170 && a > 0 && b > 0 ? (a > 1 && b > 1 && a + b > 20 ? exp(betaln(a, b)) : tgamma(a) / tgamma(a + b) * tgamma(b)) : gammasgn(a) * gammasgn(b) * gammasgn(a + b) * exp(betaln(a, b)); }
static double betaln(double a, double b) {
    if (a < b) { double t = a; a = b; b = t; } if (a > 15 && b > 0) { double r = lgam(b), n = a + b; if (b > 15) return 0.918938533204672741780329736406 - 0.5 * log(b) + (a - 0.5) * log(a / n) - b * log1p(a / b) + stirlerr(a) + stirlerr(b) - stirlerr(n); return r - b * log(a) + (0.5 - n) * log1p(b / a) + b + stirlerr(a) - stirlerr(n); } return lgam(a) + lgam(b) - lgam(a + b);
}
static double binom(double n, double k) {
    if (n != n || k != k) return NAN; if (k == floor(k) && (fabs(n) > 1e-8 || n == 0)) { if (n == floor(n) && n > 0 && k > n / 2) k = n - k; if (k < 0) return 0; if (k < 20 + (n == floor(n) ? 10 : 0)) { double r = 1; for (int i = 1; i <= (int)k; i++) { r *= (n + i - k) / i; } return n == floor(n) && r < 9e15 ? floor(r + 0.5) : r; } }
    return n > 0 && k > 0 && n - k > 0 ? 1 / ((n + 1) * exp(betaln(1 + n - k, 1 + k))) : tgamma(n + 1) * rgamma(k + 1) * rgamma(n - k + 1);
}
static double dawsn(double x) {   /* Rybicki's sampling */
    double y = fabs(x); if (y < 0.2) { double z = x * x; return x * (1 - 2.0/3 * z * (1 - 0.4 * z * (1 - 2.0/7 * z * (1 - 2.0/9 * z * (1 - 2.0/11 * z * (1 - 2.0/13 * z)))))); }
    if (y > 50) { double z = 1 / (x * x); return 0.5 / x * (1 + 0.5 * z * (1 + 1.5 * z * (1 + 2.5 * z))); }
    const double h = 0.2; int n0 = 2 * (int)(0.5 * y / h + 0.5); double xp = y - n0 * h, s = 0; for (int i = 1; i < 41; i += 2) { double p = xp - i * h, m = xp + i * h; s += exp(-p * p) / (n0 + i) + exp(-m * m) / (n0 - i); } return copysign(s / sqrt(M_PI), x);
}
static double ndtri_exp(double y) { return y > -1e-300 ? INFINITY : y > -700 ? (y > -1e-5 ? -ndtri(-expm1(y)) : ndtri(exp(y))) : NAN; }
static double exprel(double x) { return fabs(x) < 1e-16 ? 1 : expm1(x) / x; }
static double legendre(double n, double x) { if (n < 0) n = -n - 1; double a = 1, b = x; if (n == 0) return 1; for (int k = 2; k <= (int)n; k++) { double t = ((2 * k - 1) * x * b - (k - 1) * a) / k; a = b; b = t; } return b; }
static double chebyt(double n, double x) { double a = 1, b = x; if (n == 0) return 1; for (int k = 2; k <= (int)n; k++) { double t = 2 * x * b - a; a = b; b = t; } return b; }
static double chebyu(double n, double x) { double a = 1, b = 2 * x; if (n == 0) return 1; for (int k = 2; k <= (int)n; k++) { double t = 2 * x * b - a; a = b; b = t; } return b; }
static double hermite(double n, double x) { double a = 1, b = 2 * x; if (n == 0) return 1; for (int k = 2; k <= (int)n; k++) { double t = 2 * x * b - 2 * (k - 1) * a; a = b; b = t; } return b; }
static double genlaguerre(double n, double al, double x) { double a = 1, b = 1 + al - x; if (n == 0) return 1; for (int k = 2; k <= (int)n; k++) { double t = ((2 * k - 1 + al - x) * b - (k - 1 + al) * a) / k; a = b; b = t; } return b; }
static double gegenbauer(double n, double al, double x) { double a = 1, b = 2 * al * x; if (n == 0) return 1; for (int k = 2; k <= (int)n; k++) { double t = (2 * x * (k + al - 1) * b - (k + 2 * al - 2) * a) / k; a = b; b = t; } return b; }
static double lpmv(double m, double v, double x) {   /* associated Legendre, whole m and v, Condon-Shortley phase */
    int M = (int)fabs(m), L = (int)v; if (m != floor(m) || v != floor(v) || v < 0 || fabs(x) > 1) return NAN; if (M > L) return 0;
    double p = 1, s = sqrt((1 - x) * (1 + x)); for (int i = 1; i <= M; i++) p *= -(2 * i - 1) * s; double q = x * (2 * M + 1) * p; if (L > M) { for (int l = M + 2; l <= L; l++) { double t = (x * (2 * l - 1) * q - (l + M - 1) * p) / (l - M); p = q; q = t; } p = q; }
    if (m < 0) p *= (M % 2 ? -1 : 1) * exp(lgam(L - M + 1) - lgam(L + M + 1)); return p;
}
static double kolmogorov(double x) {
    if (x <= 0) return 1; if (x < 1.18) { double t = exp(-M_PI * M_PI / (8 * x * x)); return 1 - sqrt(2 * M_PI) / x * (t + pow(t, 9) + pow(t, 25) + pow(t, 49)); }
    double t = exp(-2 * x * x); return 2 * (t - pow(t, 4) + pow(t, 9));
}
static double owens_t(double h, double a) {   /* Gauss-Legendre on the defining integral, with the reflections that keep |a| <= 1 */
    if (h != h || a != a) return NAN; double sg = a < 0 ? -1 : 1; a = fabs(a); h = fabs(h); if (a == 0) return 0; if (a == INFINITY) return sg * 0.25 * erfc(h * M_SQRT1_2);
    if (a > 1) { double q = 0.5 * erfc(h * M_SQRT1_2), r = 0.5 * erfc(a * h * M_SQRT1_2); return sg * (0.5 * (q + r) - q * r - owens_t(a * h, 1 / a)); }
    static const double X[] = {0.0765265211334973, 0.2277858511416451, 0.3737060887154195, 0.5108670019508271, 0.6360536807265150, 0.7463319064601508, 0.8391169718222188, 0.9122344282513259, 0.9639719272779138, 0.9931285991850949}, W[] = {0.1527533871307258, 0.1491729864726037, 0.1420961093183820, 0.1316886384491766, 0.1181945319615184, 0.1019301198172404, 0.0832767415767048, 0.0626720483341091, 0.0406014298003869, 0.0176140071391521};
    double s = 0; for (int p = 0; p < 4; p++) for (int i = 0; i < 10; i++) for (int k = -1; k < 2; k += 2) { double t = a / 4 * (p + 0.5 + 0.5 * k * X[i]); s += W[i] * exp(-0.5 * h * h * (1 + t * t)) / (1 + t * t); } return sg * s * a / 8 / (2 * M_PI);
}

typedef double (*F1)(double); typedef double (*F2)(double, double); typedef double (*F3)(double, double, double); typedef double (*F4)(double, double, double, double);
static double j0f(double x) { return jv(0, x); } static double j1f(double x) { return jv(1, x); } static double y0f(double x) { return yv(0, x); } static double y1f(double x) { return yv(1, x); }
static double i0f(double x) { return iv(0, x); } static double i1f(double x) { return iv(1, x); } static double i0e(double x) { return ive(0, x); } static double i1e(double x) { return ive(1, x); }
static double k0f(double x) { return kv(0, x); } static double k1f(double x) { return kv(1, x); }
static double ai(double x) { return airyf(x, 0); } static double aip(double x) { return airyf(x, 1); } static double bi(double x) { return airyf(x, 2); } static double bip(double x) { return airyf(x, 3); }
static double erf_d(double x) { return erf(x); } static double erfc_d(double x) { return erfc(x); } static double erfcxf(double x) { if (x < 25) return x < -26 ? INFINITY : exp(x * x) * erfc(x); double z = 1 / (2 * x * x); return (1 - z * (1 - 3 * z * (1 - 5 * z * (1 - 7 * z * (1 - 9 * z))))) / (x * sqrt(M_PI)); }
static double log1p_d(double x) { return log1p(x); } static double expm1_d(double x) { return expm1(x); } static double cbrt_d(double x) { return cbrt(x); }
static double poispmf(double k, double l) { return k < 0 || k != floor(k) ? 0 : pois(k, l); }
static double binompmf(double k, double n, double p) { if (k < 0 || k > n || k != floor(k)) return 0; if (p == 0) return k == 0; if (p == 1) return k == n; if (k == 0) return exp(n * log1p(-p)); if (k == n) return exp(n * log(p)); return exp(stirlerr(n) - stirlerr(k) - stirlerr(n - k) - bd0(k, n * p) - bd0(n - k, n * (1 - p))) * sqrt(n / (2 * M_PI * k * (n - k))); }
static double gampdf(double x, double a) { return x < 0 ? 0 : x == 0 ? (a < 1 ? INFINITY : a == 1) : pois(a, x) * a / x; }
static double betapdf(double x, double a, double b) { return x < 0 || x > 1 ? 0 : x == 0 ? (a < 1 ? INFINITY : a == 1 ? b : 0) : x == 1 ? (b < 1 ? INFINITY : b == 1 ? a : 0) : betafac(a, b, x, 1 - x) / (x * (1 - x)); }
#include "vp_special.h"
static const struct { const char *name; int n; void *f; } FN[] = {
    MORE_FN
    {"gamma", 1, gammaf}, {"gammaln", 1, gammaln}, {"gammasgn", 1, gammasgn}, {"rgamma", 1, rgamma}, {"digamma", 1, digamma}, {"zeta1", 1, zeta1}, {"erf", 1, erf_d}, {"erfc", 1, erfc_d}, {"erfcx", 1, erfcxf}, {"erfinv", 1, erfinv}, {"erfcinv", 1, erfcinv}, {"ndtr", 1, ndtr}, {"log_ndtr", 1, log_ndtr},
    {"ndtri", 1, ndtri}, {"ndtri_exp", 1, ndtri_exp}, {"j0", 1, j0f}, {"j1", 1, j1f}, {"y0", 1, y0f}, {"y1", 1, y1f}, {"i0", 1, i0f}, {"i1", 1, i1f}, {"i0e", 1, i0e}, {"i1e", 1, i1e}, {"k0", 1, k0f}, {"k1", 1, k1f}, {"airy0", 1, ai}, {"airy1", 1, aip}, {"airy2", 1, bi}, {"airy3", 1, bip},
    {"ellipk", 1, ellipk}, {"ellipe", 1, ellipe}, {"exp1", 1, exp1}, {"expi", 1, expi}, {"entr", 1, entr}, {"expit", 1, expit}, {"logit", 1, logit}, {"dawsn", 1, dawsn}, {"exprel", 1, exprel}, {"log1p", 1, log1p_d}, {"expm1", 1, expm1_d}, {"cbrt", 1, cbrt_d}, {"kolmogorov", 1, kolmogorov},
    {"zeta", 2, zeta}, {"polygamma", 2, polygamma}, {"gammainc", 2, gammainc}, {"gammaincc", 2, gammaincc}, {"gammaincinv", 2, gammaincinv}, {"gammainccinv", 2, gammainccinv}, {"beta", 2, betaf}, {"betaln", 2, betaln}, {"binom", 2, binom}, {"jv", 2, jv}, {"yv", 2, yv}, {"iv", 2, iv}, {"ive", 2, ive}, {"kv", 2, kv}, {"kve", 2, kve},
    {"expn", 2, expn}, {"xlogy", 2, xlogy}, {"xlog1py", 2, xlog1py}, {"rel_entr", 2, rel_entr}, {"kl_div", 2, kl_div}, {"huber", 2, huber}, {"stdtr", 2, stdtr}, {"stdtrit", 2, stdtrit}, {"eval_legendre", 2, legendre}, {"eval_chebyt", 2, chebyt}, {"eval_chebyu", 2, chebyu}, {"eval_hermite", 2, hermite}, {"owens_t", 2, owens_t},
    {"poispmf", 2, poispmf}, {"gampdf", 2, gampdf},
    {"betainc", 3, betainc}, {"betaincc", 3, betaincc}, {"betaincinv", 3, betaincinv}, {"betainccinv", 3, betainccinv}, {"hyp1f1", 3, hyp1f1}, {"eval_genlaguerre", 3, genlaguerre}, {"eval_gegenbauer", 3, gegenbauer}, {"lpmv", 3, lpmv}, {"binompmf", 3, binompmf}, {"betapdf", 3, betapdf}, {"hyp2f1", 4, hyp2f1}};

static PyObject *py_smap(PyObject *self, PyObject *args) {   /* smap(name, n, out, *inputs): each input has n doubles or one */
    S na = PyTuple_GET_SIZE(args) - 3; if (na < 1 || na > 4) { PyErr_SetString(PyExc_TypeError, "smap(name, n, out, inputs...)"); return NULL; }
    const char *nm = PyUnicode_AsUTF8(PyTuple_GET_ITEM(args, 0)); S n = PyLong_AsSsize_t(PyTuple_GET_ITEM(args, 1)); if (!nm || PyErr_Occurred()) return NULL;
    int id = -1; for (int i = 0; i < (int)(sizeof(FN) / sizeof(FN[0])); i++) if (!strcmp(FN[i].name, nm)) { id = i; break; }
    if (id < 0 || FN[id].n != na) { PyErr_Format(PyExc_ValueError, "no special function %s of %zd arguments", nm, na); return NULL; }
    Py_buffer o, b[4]; S st[4]; int k = 0; if (getbuf(PyTuple_GET_ITEM(args, 2), &o, n * 8, 1, "out") < 0) return NULL;
    for (; k < na; k++) { if (getbuf(PyTuple_GET_ITEM(args, 3 + k), &b[k], n ? 8 : 0, 0, "input") < 0) goto end; st[k] = b[k].len >= n * 8 ? 1 : 0; }
    double *y = o.buf; const double *p[4]; for (int i = 0; i < na; i++) p[i] = b[i].buf; void *f = FN[id].f;
    Py_BEGIN_ALLOW_THREADS
    S i;
#pragma omp parallel for schedule(static, 256) if (n > 2000)
    for (i = 0; i < n; i++) y[i] = na == 1 ? ((F1)f)(p[0][i]) : na == 2 ? ((F2)f)(p[0][i * st[0]], p[1][i * st[1]]) : na == 3 ? ((F3)f)(p[0][i * st[0]], p[1][i * st[1]], p[2][i * st[2]]) : ((F4)f)(p[0][i * st[0]], p[1][i * st[1]], p[2][i * st[2]], p[3][i * st[3]]);
    Py_END_ALLOW_THREADS
end:
    PyBuffer_Release(&o); for (int i = 0; i < k; i++) PyBuffer_Release(&b[i]);
    if (k < na) return NULL; Py_RETURN_NONE;
}

/* ================================================================ Schur forms */
static int dschur(int n, double *H, double *V) {   /* H = V T V', T upper with 2x2 blocks for complex pairs; H is replaced by T */
#define A(i, j) H[(S)(i) * n + (j)]
#define Q(i, j) V[(S)(i) * n + (j)]
    double *u = malloc((n + 1) * sizeof(double)); if (!u) return -1;
    for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) Q(i, j) = i == j;
    for (int m = 1; m < n - 1; m++) {   /* Householder reduction to Hessenberg form */
        double s = 0; for (int i = m; i < n; i++) s = hypot(s, A(i, m - 1)); if (s == 0) continue; if (A(m, m - 1) > 0) s = -s;
        double h = 0; for (int i = m; i < n; i++) u[i] = A(i, m - 1); u[m] -= s; for (int i = m; i < n; i++) h += u[i] * u[i]; if (h == 0) continue;
        for (int j = m - 1; j < n; j++) { double f = 0; for (int i = m; i < n; i++) f += u[i] * A(i, j); f *= 2 / h; for (int i = m; i < n; i++) A(i, j) -= f * u[i]; }
        for (int i = 0; i < n; i++) { double f = 0; for (int j = m; j < n; j++) f += u[j] * A(i, j); f *= 2 / h; for (int j = m; j < n; j++) A(i, j) -= f * u[j]; f = 0; for (int j = m; j < n; j++) f += u[j] * Q(i, j); f *= 2 / h; for (int j = m; j < n; j++) Q(i, j) -= f * u[j]; }
        for (int i = m + 1; i < n; i++) A(i, m - 1) = 0;
    }
    double nrm = 0; for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) nrm += fabs(A(i, j));
    int hi = n - 1, it = 0;
    while (hi > 0) {   /* Francis' double shift */
        int l = hi; for (; l > 0; l--) { double s = fabs(A(l - 1, l - 1)) + fabs(A(l, l)); if (s == 0) s = nrm; if (fabs(A(l, l - 1)) < EPS * s) { A(l, l - 1) = 0; break; } }
        if (l == hi) { hi--; it = 0; continue; }
        if (l == hi - 1) {   /* a 2x2 block: split it when its eigenvalues are real, else give it equal diagonal elements as LAPACK does */
            double a = A(l, l), b = A(l, hi), c = A(hi, l), d = A(hi, hi), p = 0.5 * (a - d), bc = b * c, cs = 1, sn = 0, disc = p * p + bc;
            if (disc >= 0) { double z = p + copysign(sqrt(disc), p), t = hypot(c, z); if (t > 0) { cs = z / t; sn = c / t; } }
            else { double sg = b + c, t = hypot(sg, a - d); if (a != d) { cs = sqrt(0.5 * (1 + fabs(sg) / t)); sn = -(p / (t * cs)) * (sg < 0 ? -1 : 1); } }
            for (int j = 0; j < n; j++) { double x = A(l, j), y = A(hi, j); A(l, j) = cs * x + sn * y; A(hi, j) = cs * y - sn * x; }
            for (int i = 0; i < n; i++) { double x = A(i, l), y = A(i, hi); A(i, l) = cs * x + sn * y; A(i, hi) = cs * y - sn * x; x = Q(i, l); y = Q(i, hi); Q(i, l) = cs * x + sn * y; Q(i, hi) = cs * y - sn * x; }
            if (disc >= 0) A(hi, l) = 0; else { double m = 0.5 * (A(l, l) + A(hi, hi)); A(l, l) = A(hi, hi) = m; }
            hi -= 2; it = 0; continue;
        }
        if (it++ > 300) { free(u); return 1; }
        double x = A(hi, hi), y = A(hi - 1, hi - 1), w = A(hi, hi - 1) * A(hi - 1, hi); if (it % 10 == 0) { double s = fabs(A(hi, hi - 1)) + fabs(A(hi - 1, hi - 2)); x = y = 0.75 * s + A(hi, hi); w = -0.4375 * s * s; }
        double tr = x + y, dt = x * y - w, p = 0, q = 0, r = 0; int m = hi - 2;
        for (; m >= l; m--) { double z = A(m, m); p = z * z - tr * z + dt + A(m, m + 1) * A(m + 1, m); q = A(m + 1, m) * (z + A(m + 1, m + 1) - tr); r = A(m + 1, m) * A(m + 2, m + 1); double s = fabs(p) + fabs(q) + fabs(r); if (s > 0) { p /= s; q /= s; r /= s; }
            if (m == l || fabs(A(m, m - 1)) * (fabs(q) + fabs(r)) < EPS * fabs(p) * (fabs(A(m - 1, m - 1)) + fabs(z) + fabs(A(m + 1, m + 1)))) break; }
        for (int k = m; k < hi; k++) {
            int three = k < hi - 1; if (k > m) { p = A(k, k - 1); q = A(k + 1, k - 1); r = three ? A(k + 2, k - 1) : 0; }
            double s = sqrt(p * p + q * q + r * r); if (s == 0) continue; if (p < 0) s = -s; double v0 = p + s, v1 = q, v2 = r, g = 2 / (v0 * v0 + v1 * v1 + v2 * v2); if (!three) v2 = 0;
            for (int j = k > m ? k - 1 : k; j < n; j++) { double f = g * (v0 * A(k, j) + v1 * A(k + 1, j) + (three ? v2 * A(k + 2, j) : 0)); A(k, j) -= f * v0; A(k + 1, j) -= f * v1; if (three) A(k + 2, j) -= f * v2; }
            if (k == m && m > l) { double f = g * v0 * A(k, k - 1); A(k, k - 1) -= f * v0; }
            int top = k + 3 < hi ? k + 3 : hi;
            for (int i = 0; i <= top; i++) { double f = g * (v0 * A(i, k) + v1 * A(i, k + 1) + (three ? v2 * A(i, k + 2) : 0)); A(i, k) -= f * v0; A(i, k + 1) -= f * v1; if (three) A(i, k + 2) -= f * v2; }
            for (int i = 0; i < n; i++) { double f = g * (v0 * Q(i, k) + v1 * Q(i, k + 1) + (three ? v2 * Q(i, k + 2) : 0)); Q(i, k) -= f * v0; Q(i, k + 1) -= f * v1; if (three) Q(i, k + 2) -= f * v2; }
            if (k > m) { A(k + 1, k - 1) = 0; if (three) A(k + 2, k - 1) = 0; }
        }
    }
    for (int i = 2; i < n; i++) for (int j = 0; j < i - 1; j++) A(i, j) = 0;
    free(u); return 0;
#undef A
#undef Q
}

typedef struct { double r, i; } Z;
static Z zmul(Z a, Z b) { Z c = {a.r * b.r - a.i * b.i, a.r * b.i + a.i * b.r}; return c; }
static Z zcmul(Z a, Z b) { Z c = {a.r * b.r + a.i * b.i, a.r * b.i - a.i * b.r}; return c; }   /* conj(a) b */
static Z zsub(Z a, Z b) { Z c = {a.r - b.r, a.i - b.i}; return c; }
static Z zadd(Z a, Z b) { Z c = {a.r + b.r, a.i + b.i}; return c; }
static double zabs(Z a) { return hypot(a.r, a.i); }
static Z zdiv(Z a, Z b) { double d = hypot(b.r, b.i); Z u = {b.r / d, b.i / d}, c = zcmul(u, a); c.r /= d; c.i /= d; return c; }
static Z zsqrt(Z a) { double m = zabs(a), r = sqrt(0.5 * (m + fabs(a.r))); Z c; if (m == 0) { c.r = c.i = 0; } else if (a.r >= 0) { c.r = r; c.i = a.i / (2 * r); } else { c.i = copysign(r, a.i); c.r = fabs(a.i) / (2 * r); } return c; }

static int zschur(int n, Z *H, Z *V) {
#define A(i, j) H[(S)(i) * n + (j)]
#define Q(i, j) V[(S)(i) * n + (j)]
    Z *u = malloc((n + 1) * sizeof(Z)), zero = {0, 0}; if (!u) return -1;
    for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) { Q(i, j).r = i == j; Q(i, j).i = 0; }
    for (int m = 1; m < n - 1; m++) {
        double s = 0, h = 0; for (int i = m; i < n; i++) s = hypot(s, zabs(A(i, m - 1))); if (s == 0) continue;
        for (int i = m; i < n; i++) u[i] = A(i, m - 1); double a = zabs(u[m]); if (a == 0) u[m].r += s; else { u[m].r += s * u[m].r / a; u[m].i += s * u[m].i / a; } for (int i = m; i < n; i++) h += u[i].r * u[i].r + u[i].i * u[i].i;
        for (int j = m - 1; j < n; j++) { Z f = zero; for (int i = m; i < n; i++) f = zadd(f, zcmul(u[i], A(i, j))); f.r *= 2 / h; f.i *= 2 / h; for (int i = m; i < n; i++) A(i, j) = zsub(A(i, j), zmul(f, u[i])); }
        for (int i = 0; i < n; i++) for (int k = 0; k < 2; k++) { Z *R = k ? &Q(i, 0) : &A(i, 0), f = zero; for (int j = m; j < n; j++) f = zadd(f, zmul(R[j], u[j])); f.r *= 2 / h; f.i *= 2 / h; for (int j = m; j < n; j++) R[j] = zsub(R[j], zcmul(u[j], f)); }
        for (int i = m + 1; i < n; i++) A(i, m - 1) = zero;
    }
    double nrm = 0; for (S i = 0; i < (S)n * n; i++) nrm += zabs(H[i]);
    int hi = n - 1, it = 0;
    while (hi > 0) {
        int l = hi; for (; l > 0; l--) { double s = zabs(A(l - 1, l - 1)) + zabs(A(l, l)); if (s == 0) s = nrm; if (zabs(A(l, l - 1)) < EPS * s) { A(l, l - 1) = zero; break; } }
        if (l == hi) { hi--; it = 0; continue; }
        if (it++ > 300) { free(u); return 1; }
        Z a = A(hi - 1, hi - 1), b = A(hi - 1, hi), c = A(hi, hi - 1), d = A(hi, hi), p = {0.5 * (a.r - d.r), 0.5 * (a.i - d.i)}, w = zsqrt(zadd(zmul(p, p), zmul(b, c))); if (p.r * w.r + p.i * w.i < 0) { w.r = -w.r; w.i = -w.i; }
        Z e = zadd(p, w), s = zabs(e) > 0 ? zsub(d, zdiv(zmul(b, c), e)) : d; if (it % 10 == 0) { s.r = d.r + zabs(c); s.i = d.i; }
        for (int i = l; i <= hi; i++) A(i, i) = zsub(A(i, i), s);
        for (int k = l; k < hi; k++) {   /* QR by rotations; u keeps them: u[k] = s, cosine in the unused entry of the column */
            Z x = A(k, k), y = A(k + 1, k); double t = hypot(zabs(x), zabs(y)); Z cs, sn; if (t == 0) { cs.r = 1; cs.i = 0; sn = zero; } else { cs.r = x.r / t; cs.i = x.i / t; sn.r = y.r / t; sn.i = y.i / t; }
            for (int j = k; j < n; j++) { Z f = A(k, j), g = A(k + 1, j); A(k, j) = zadd(zcmul(cs, f), zcmul(sn, g)); A(k + 1, j) = zsub(zmul(cs, g), zmul(sn, f)); }

            H[(S)n * n + 2 * k] = cs; H[(S)n * n + 2 * k + 1] = sn;
        }
        for (int k = l; k < hi; k++) { Z cs = H[(S)n * n + 2 * k], sn = H[(S)n * n + 2 * k + 1]; int top = k + 1;
            for (int i = 0; i <= top; i++) { Z f = A(i, k), g = A(i, k + 1); A(i, k) = zadd(zmul(f, cs), zmul(g, sn)); A(i, k + 1) = zsub(zcmul(cs, g), zcmul(sn, f)); }
            for (int i = 0; i < n; i++) { Z f = Q(i, k), g = Q(i, k + 1); Q(i, k) = zadd(zmul(f, cs), zmul(g, sn)); Q(i, k + 1) = zsub(zcmul(cs, g), zcmul(sn, f)); } }
        for (int i = l; i <= hi; i++) A(i, i) = zadd(A(i, i), s);
    }
    for (int i = 1; i < n; i++) for (int j = 0; j < i; j++) A(i, j) = zero;
    free(u); return 0;
#undef A
#undef Q
}
static PyObject *py_schur(PyObject *self, PyObject *args) {   /* schur(n, H, V, complex): in place; a complex H has 2n spare elements */
    int n, cx; PyObject *oh, *ov; Py_buffer h, v; if (!PyArg_ParseTuple(args, "iOOi", &n, &oh, &ov, &cx)) return NULL;
    S need = (S)n * n * (cx ? 16 : 8); if (getbuf(oh, &h, need + (cx ? 32 * (S)n : 0), 1, "H") < 0) return NULL; if (getbuf(ov, &v, need, 1, "V") < 0) { PyBuffer_Release(&h); return NULL; }
    int r; Py_BEGIN_ALLOW_THREADS r = cx ? zschur(n, h.buf, v.buf) : dschur(n, h.buf, v.buf); Py_END_ALLOW_THREADS
    PyBuffer_Release(&h); PyBuffer_Release(&v); if (r < 0) return PyErr_NoMemory(); if (r) { PyErr_SetString(PyExc_ArithmeticError, "the eigenvalues did not converge"); return NULL; } Py_RETURN_NONE;
}
static PyObject *py_zlu(PyObject *self, PyObject *args) {   /* zlu(n, A, k, B): LU with row exchanges, B (n x k) becomes A^-1 B; returns the determinant */
    int n, k; PyObject *oa, *ob; Py_buffer a, b; if (!PyArg_ParseTuple(args, "iOiO", &n, &oa, &k, &ob)) return NULL;
    if (getbuf(oa, &a, (S)n * n * 16, 1, "A") < 0) return NULL; if (getbuf(ob, &b, (S)n * k * 16, 1, "B") < 0) { PyBuffer_Release(&a); return NULL; }
    Z *A = a.buf, *B = b.buf, det = {1, 0};
    Py_BEGIN_ALLOW_THREADS
    for (int c = 0; c < n; c++) {
        int p = c; double m = -1; for (int i = c; i < n; i++) { double t = zabs(A[(S)i * n + c]); if (t > m) { m = t; p = i; } }
        if (m == 0) { det.r = det.i = 0; break; }
        if (p != c) { det.r = -det.r; det.i = -det.i; for (int j = 0; j < n; j++) { Z t = A[(S)p * n + j]; A[(S)p * n + j] = A[(S)c * n + j]; A[(S)c * n + j] = t; } for (int j = 0; j < k; j++) { Z t = B[(S)p * k + j]; B[(S)p * k + j] = B[(S)c * k + j]; B[(S)c * k + j] = t; } }
        Z d = A[(S)c * n + c]; det = zmul(det, d);
        for (int i = c + 1; i < n; i++) { Z f = zdiv(A[(S)i * n + c], d); if (f.r == 0 && f.i == 0) continue; for (int j = c + 1; j < n; j++) A[(S)i * n + j] = zsub(A[(S)i * n + j], zmul(f, A[(S)c * n + j])); for (int j = 0; j < k; j++) B[(S)i * k + j] = zsub(B[(S)i * k + j], zmul(f, B[(S)c * k + j])); }
    }
    if (det.r != 0 || det.i != 0) for (int i = n - 1; i >= 0; i--) for (int j = 0; j < k; j++) { Z t = B[(S)i * k + j]; for (int c = i + 1; c < n; c++) t = zsub(t, zmul(A[(S)i * n + c], B[(S)c * k + j])); B[(S)i * k + j] = zdiv(t, A[(S)i * n + i]); }
    Py_END_ALLOW_THREADS
    PyBuffer_Release(&a); PyBuffer_Release(&b); return PyComplex_FromDoubles(det.r, det.i);
}

/* A X + X B = C for upper triangular A (m x m) and B (n x n); C becomes X. Returns 1 when A and -B share an eigenvalue. */
static int ztrsyl(int m, int n, const Z *A, const Z *B, Z *C) {
    double big = 0; int bad = 0; for (S i = 0; i < (S)m * m; i++) big = fmax(big, zabs(A[i])); for (S i = 0; i < (S)n * n; i++) big = fmax(big, zabs(B[i]));
    for (int i = m - 1; i >= 0; i--) {
        Z *x = C + (S)i * n;
        for (int k = i + 1; k < m; k++) { const Z f = A[(S)i * m + k], *y = C + (S)k * n; if (f.r != 0 || f.i != 0) for (int j = 0; j < n; j++) x[j] = zsub(x[j], zmul(f, y[j])); }
        for (int j = 0; j < n; j++) {
            Z d = zadd(A[(S)i * m + i], B[(S)j * n + j]); if (zabs(d) <= EPS * big) { d.r = big > 0 ? EPS * big : EPS; d.i = 0; bad = 1; }
            x[j] = zdiv(x[j], d); for (int k = j + 1; k < n; k++) x[k] = zsub(x[k], zmul(x[j], B[(S)j * n + k]));
        }
    }
    return bad;
}
/* the square root of an upper triangular matrix, in place; 1 when it does not exist */
static int zsqrtt(int n, Z *T) {
    int bad = 0;
    for (int j = 0; j < n; j++) { Z *d = &T[(S)j * n + j]; *d = zsqrt(*d);
        for (int i = j - 1; i >= 0; i--) {
            Z s = T[(S)i * n + j], q; for (int k = i + 1; k < j; k++) s = zsub(s, zmul(T[(S)i * n + k], T[(S)k * n + j]));
            q = zadd(T[(S)i * n + i], *d); if (q.r == 0 && q.i == 0) { if (s.r != 0 || s.i != 0) bad = 1; else T[(S)i * n + j] = s; } else T[(S)i * n + j] = zdiv(s, q);
        } }
    return bad;
}
/* rows k, k+1 of M turned so that (x, y) becomes (t, 0), from column c on; and the columns of Q that undo it */
static void zrot(Z x, Z y, Z *c, Z *s) { double t = hypot(zabs(x), zabs(y)); if (t == 0) { c->r = 1; c->i = s->r = s->i = 0; } else { c->r = x.r / t; c->i = x.i / t; s->r = y.r / t; s->i = y.i / t; } }
static void zrows(int n, Z *M, int k, int from, Z c, Z s) { Z *f = M + (S)k * n, *g = f + n; for (int j = from; j < n; j++) { const Z a = f[j], b = g[j]; f[j] = zadd(zcmul(c, a), zcmul(s, b)); g[j] = zsub(zmul(c, b), zmul(s, a)); } }
static void zundo(int n, Z *Q, int k, Z c, Z s) { for (int i = 0; i < n; i++) { Z *q = Q + (S)i * n + k; const Z a = q[0], b = q[1]; q[0] = zadd(zmul(a, c), zmul(b, s)); q[1] = zsub(zcmul(c, b), zcmul(s, a)); } }
/* columns k, k+1 turned so that (y, x) in them becomes (0, t), for the first `rows` rows */
static void zcols(int n, Z *M, int k, int rows, Z c, Z s) { for (int i = 0; i < rows; i++) { Z *q = M + (S)i * n + k; const Z a = q[0], b = q[1]; q[0] = zsub(zmul(a, c), zmul(b, s)); q[1] = zadd(zcmul(s, a), zcmul(c, b)); } }
/* A = Q S V^H, B = Q T V^H with S and T upper triangular (single-shift QZ) */
static int zqz(int n, Z *A_, Z *B_, Z *Q_, Z *V_) {
#define A(i, j) A_[(S)(i) * n + (j)]
#define B(i, j) B_[(S)(i) * n + (j)]
#define LEFT(k, x, y, fa, fb) { zrot(x, y, &c, &s); zrows(n, A_, k, fa, c, s); zrows(n, B_, k, fb, c, s); zundo(n, Q_, k, c, s); }
#define RIGHT(k, x, y, ra, rb) { zrot(x, y, &c, &s); zcols(n, A_, k, ra, c, s); zcols(n, B_, k, rb, c, s); zcols(n, V_, k, n, c, s); }
    const Z zero = {0, 0}; Z c, s; double na = 0, nb = 0; int hi = n - 1, it = 0;
    for (S i = 0; i < (S)n * n; i++) { Q_[i] = V_[i] = zero; na = hypot(na, zabs(A_[i])); nb = hypot(nb, zabs(B_[i])); }
    for (int i = 0; i < n; i++) Q_[(S)i * n + i].r = V_[(S)i * n + i].r = 1;
    for (int j = 0; j < n - 1; j++) for (int i = n - 1; i > j; i--) if (zabs(B(i, j)) > 0) { LEFT(i - 1, B(i - 1, j), B(i, j), 0, 0) B(i, j) = zero; }
    for (int j = 0; j < n - 2; j++) for (int i = n - 1; i > j + 1; i--) if (zabs(A(i, j)) > 0) {
        LEFT(i - 1, A(i - 1, j), A(i, j), 0, 0) A(i, j) = zero;
        RIGHT(i - 1, B(i, i), B(i, i - 1), n, n) B(i, i - 1) = zero; }
    while (hi > 0) {
        int l = hi, z = -1; for (; l > 0; l--) if (zabs(A(l, l - 1)) <= EPS * na) { A(l, l - 1) = zero; break; }
        if (l == hi) { hi--; it = 0; continue; }
        if (it++ > 300) return 1;
        for (int j = l; j <= hi; j++) if (zabs(B(j, j)) <= EPS * nb) { B(j, j) = zero; z = j; break; }
        if (z >= 0) {                                          /* an infinite eigenvalue: move it to the end and split it off */
            for (int k = z; k < hi; k++) {
                LEFT(k, B(k, k + 1), B(k + 1, k + 1), k > l ? k - 1 : k, k + 1) B(k + 1, k + 1) = zero;
                if (k > l) { RIGHT(k - 1, A(k + 1, k), A(k + 1, k - 1), n, n) A(k + 1, k - 1) = zero; }
            }
            RIGHT(hi - 1, A(hi, hi), A(hi, hi - 1), n, n) A(hi, hi - 1) = zero; B(hi, hi - 1) = zero; continue;
        }
        Z m11 = zdiv(A(hi - 1, hi - 1), B(hi - 1, hi - 1)), m21 = zdiv(A(hi, hi - 1), B(hi - 1, hi - 1)), m12 = zdiv(zsub(A(hi - 1, hi), zmul(m11, B(hi - 1, hi))), B(hi, hi)), m22 = zdiv(zsub(A(hi, hi), zmul(m21, B(hi - 1, hi))), B(hi, hi));
        Z p = {0.5 * (m11.r - m22.r), 0.5 * (m11.i - m22.i)}, w = zsqrt(zadd(zmul(p, p), zmul(m12, m21))); if (p.r * w.r + p.i * w.i < 0) { w.r = -w.r; w.i = -w.i; }
        Z e = zadd(p, w), sh = zabs(e) > 0 ? zsub(m22, zdiv(zmul(m12, m21), e)) : m22; if (it % 10 == 0) sh.r += zabs(m21);
        for (int k = l; k < hi; k++) {
            Z x = k > l ? A(k, k - 1) : zsub(A(l, l), zmul(sh, B(l, l))), y = k > l ? A(k + 1, k - 1) : A(l + 1, l);
            LEFT(k, x, y, k > l ? k - 1 : k, k) if (k > l) A(k + 1, k - 1) = zero;
            RIGHT(k, B(k + 1, k + 1), B(k + 1, k), (k + 3 <= hi + 1 ? k + 3 : hi + 1), k + 2) B(k + 1, k) = zero;
        }
    }
    for (int i = 1; i < n; i++) for (int j = 0; j < i; j++) A(i, j) = B(i, j) = zero;
    return 0;
}
/* exchanges the eigenvalues k and k + 1 of a triangular pair */
static void zqzswap(int n, Z *A_, Z *B_, Z *Q_, Z *V_, int k) {
    const Z zero = {0, 0}; Z c, s, f = zsub(zmul(A(k + 1, k + 1), B(k, k)), zmul(B(k + 1, k + 1), A(k, k))), g = zsub(zmul(A(k + 1, k + 1), B(k, k + 1)), zmul(B(k + 1, k + 1), A(k, k + 1)));
    const int useb = zabs(B(k + 1, k + 1)) * zabs(A(k, k)) >= zabs(A(k + 1, k + 1)) * zabs(B(k, k));
    RIGHT(k, g, f, k + 2, k + 2)
    if (useb) LEFT(k, B(k, k), B(k + 1, k), k, k) else LEFT(k, A(k, k), A(k + 1, k), k, k)
    A(k + 1, k) = B(k + 1, k) = zero;
#undef A
#undef B
#undef LEFT
#undef RIGHT
}
static PyObject *py_ztri(PyObject *self, PyObject *args) {   /* ztri(op, m, n, A, B, C[, Q, k]): op 0 A X + X B = C; 1 sqrt of A; 2 QZ of A, B with C = Q, Q = V; 3 exchange k, k + 1 */
    int op, m, n, k = 0, r = 0, i, got; PyObject *o[4] = {0}; Py_buffer v[4]; if (!PyArg_ParseTuple(args, "iiiO|OOOi", &op, &m, &n, &o[0], &o[1], &o[2], &o[3], &k)) return NULL;
    const S need[4] = {(S)m * m * 16, (S)n * n * 16, (S)m * n * 16, (S)n * n * 16}; const int cnt = op == 0 ? 3 : op == 1 ? 1 : 4;
    if (m < 0 || n < 0 || (op >= 2 && m != n) || (op == 3 && (k < 0 || k + 1 >= n))) { PyErr_SetString(PyExc_ValueError, "ztri: wrong sizes"); return NULL; }
    for (got = 0; got < cnt; got++) { if (!o[got]) { PyErr_SetString(PyExc_TypeError, "ztri: a matrix is missing"); break; } if (getbuf(o[got], &v[got], need[got], 1, "matrix") < 0) break; }
    if (got == cnt) { Py_BEGIN_ALLOW_THREADS
        if (op == 0) r = ztrsyl(m, n, v[0].buf, v[1].buf, v[2].buf); else if (op == 1) r = zsqrtt(m, v[0].buf); else if (op == 2) r = zqz(n, v[0].buf, v[1].buf, v[2].buf, v[3].buf); else zqzswap(n, v[0].buf, v[1].buf, v[2].buf, v[3].buf, k);
        Py_END_ALLOW_THREADS }
    for (i = 0; i < got; i++) PyBuffer_Release(&v[i]);
    return got == cnt ? PyLong_FromLong(r) : NULL;
}

/* ================================================================ filters */
static PyObject *py_lfilter(PyObject *self, PyObject *args) {   /* lfilter(nb, b, a, rows, n, x, y, z): direct form II transposed, a[0] = 1, z holds rows x (nb-1) */
    int nb; S rows, n; PyObject *o[5]; Py_buffer v[5]; if (!PyArg_ParseTuple(args, "iOOnnOOO", &nb, &o[0], &o[1], &rows, &n, &o[2], &o[3], &o[4])) return NULL;
    S need[5] = {nb * 8, nb * 8, rows * n * 8, rows * n * 8, rows * (nb - 1) * 8}; for (int i = 0; i < 5; i++) if (getbuf(o[i], &v[i], need[i], i > 2, "lfilter") < 0) { while (i--) PyBuffer_Release(&v[i]); return NULL; }
    const double *b = v[0].buf, *a = v[1].buf; int m = nb - 1;
    Py_BEGIN_ALLOW_THREADS
    S r;
#pragma omp parallel for if (rows > 1 && rows * n > 20000)
    for (r = 0; r < rows; r++) { const double *x = (double *)v[2].buf + r * n; double *y = (double *)v[3].buf + r * n, *z = (double *)v[4].buf + r * m;
        for (S i = 0; i < n; i++) { double q = x[i], w = b[0] * q + (m ? z[0] : 0); for (int k = 0; k + 1 < m; k++) z[k] = z[k + 1] + b[k + 1] * q - a[k + 1] * w; if (m) z[m - 1] = b[m] * q - a[m] * w; y[i] = w; } }
    Py_END_ALLOW_THREADS
    for (int i = 0; i < 5; i++) PyBuffer_Release(&v[i]); Py_RETURN_NONE;
}
#if defined(__AVX2__)
#include <immintrin.h>
#endif
/* q[i] += sum of c[k] v[k][i], four rows at a time */
static void addrows(double *q, const double *const *v, const double *c, int k, S n) {
    S i = 0;
#if defined(__AVX2__)
    if (k == 4) { const __m256d a = _mm256_set1_pd(c[0]), b = _mm256_set1_pd(c[1]), d = _mm256_set1_pd(c[2]), e = _mm256_set1_pd(c[3]);
        for (; i + 4 <= n; i += 4) { __m256d y = _mm256_loadu_pd(q + i); y = _mm256_fmadd_pd(a, _mm256_loadu_pd(v[0] + i), y); y = _mm256_fmadd_pd(b, _mm256_loadu_pd(v[1] + i), y); y = _mm256_fmadd_pd(d, _mm256_loadu_pd(v[2] + i), y); y = _mm256_fmadd_pd(e, _mm256_loadu_pd(v[3] + i), y); _mm256_storeu_pd(q + i, y); } }
    else if (k == 3) { const __m256d a = _mm256_set1_pd(c[0]), b = _mm256_set1_pd(c[1]), d = _mm256_set1_pd(c[2]);
        for (; i + 4 <= n; i += 4) { __m256d y = _mm256_loadu_pd(q + i); y = _mm256_fmadd_pd(a, _mm256_loadu_pd(v[0] + i), y); y = _mm256_fmadd_pd(b, _mm256_loadu_pd(v[1] + i), y); y = _mm256_fmadd_pd(d, _mm256_loadu_pd(v[2] + i), y); _mm256_storeu_pd(q + i, y); } }
    else if (k == 2) { const __m256d a = _mm256_set1_pd(c[0]), b = _mm256_set1_pd(c[1]);
        for (; i + 4 <= n; i += 4) { __m256d y = _mm256_loadu_pd(q + i); y = _mm256_fmadd_pd(a, _mm256_loadu_pd(v[0] + i), y); y = _mm256_fmadd_pd(b, _mm256_loadu_pd(v[1] + i), y); _mm256_storeu_pd(q + i, y); } }
    else if (k == 1) { const __m256d a = _mm256_set1_pd(c[0]); for (; i + 4 <= n; i += 4) _mm256_storeu_pd(q + i, _mm256_fmadd_pd(a, _mm256_loadu_pd(v[0] + i), _mm256_loadu_pd(q + i))); }
#endif
    for (; i < n; i++) { double y = q[i]; for (int j = 0; j < k; j++) y += c[j] * v[j][i]; q[i] = y; }
}
/* the larger (top) or smaller of out and v + c */
static void extreme(double *out, const double *v, double c, S n, int top) {
    S j = 0;
#if defined(__AVX2__)
    const __m256d a = _mm256_set1_pd(c);
    if (top) for (; j + 4 <= n; j += 4) _mm256_storeu_pd(out + j, _mm256_max_pd(_mm256_add_pd(_mm256_loadu_pd(v + j), a), _mm256_loadu_pd(out + j)));
    else for (; j + 4 <= n; j += 4) _mm256_storeu_pd(out + j, _mm256_min_pd(_mm256_add_pd(_mm256_loadu_pd(v + j), a), _mm256_loadu_pd(out + j)));
#endif
    for (; j < n; j++) { double e = v[j] + c; if (top ? e > out[j] : e < out[j]) out[j] = e; }
}
/* Threads for this much work. Few for little work, and rows are handed out in small pieces: on a busy computer a fixed share waits for its slowest thread. */
static int team(double work) {
#ifdef _OPENMP
    int t = omp_get_max_threads(), w = (int)(work / 200000) + 1; return w < t ? w : t;
#else
    return 1;
#endif
}
static PyObject *py_corr1d(PyObject *self, PyObject *args) {   /* corr1d(rows, n, m, x, w, y): y[r, i] = sum_k w[k] x[r, i + k], x has n + m - 1 columns */
    S rows, n, m; PyObject *ox, *ow, *oy; Py_buffer x, w, y; if (!PyArg_ParseTuple(args, "nnnOOO", &rows, &n, &m, &ox, &ow, &oy)) return NULL;
    if (getbuf(ox, &x, rows * (n + m - 1) * 8, 0, "x") < 0) return NULL; if (getbuf(ow, &w, m * 8, 0, "w") < 0) { PyBuffer_Release(&x); return NULL; } if (getbuf(oy, &y, rows * n * 8, 1, "y") < 0) { PyBuffer_Release(&x); PyBuffer_Release(&w); return NULL; }
    const double *X = x.buf, *W = w.buf; double *Y = y.buf;
    Py_BEGIN_ALLOW_THREADS
    S r; const int T = team((double)rows * n * m); const S bit = rows / (8 * T) + 1;
#pragma omp parallel for schedule(dynamic, bit) num_threads(T) if (T > 1)
    for (r = 0; r < rows; r++) { const double *p = X + r * (n + m - 1), *v[4]; double *q = Y + r * n, c[4]; memset(q, 0, n * 8);
        for (S b = 0; b < n; b += 1024) { S len = n - b < 1024 ? n - b : 1024; int u = 0; for (S k = 0; k < m; k++) { if (W[k] != 0) { c[u] = W[k]; v[u++] = p + b + k; } if (u == 4 || (u && k == m - 1)) { addrows(q + b, v, c, u, len); u = 0; } } } }
    Py_END_ALLOW_THREADS
    PyBuffer_Release(&x); PyBuffer_Release(&w); PyBuffer_Release(&y); Py_RETURN_NONE;
}
static double kth(double *a, S n, S k) {
    S l = 0, r = n - 1; while (l < r) { double p = a[(l + r) / 2]; S i = l, j = r; while (i <= j) { while (a[i] < p) i++; while (a[j] > p) j--; if (i <= j) { double t = a[i]; a[i] = a[j]; a[j] = t; i++; j--; } } if (k <= j) r = j; else if (k >= i) l = i; else break; } return a[k];
}
/* neighbours(nd, shape, pshape, start, m, offsets, weights or None, rank, x, y): over the elements of an array inside its padded copy x, the weighted
 * sum of the neighbours at the given distances in x, or their rank-th smallest (weights are then added first when given: grey morphology) */
static PyObject *py_neighbours(PyObject *self, PyObject *args) {
    int nd; S start, m, rank; PyObject *os, *op, *oo, *ow, *ox, *oy; Py_buffer s, p, o, w = {0}, x, y; if (!PyArg_ParseTuple(args, "iOOnnOOnOO", &nd, &os, &op, &start, &m, &oo, &ow, &rank, &ox, &oy)) return NULL;
    if (getbuf(os, &s, nd * 8, 0, "shape") < 0) return NULL; if (getbuf(op, &p, nd * 8, 0, "pshape") < 0) goto a; if (getbuf(oo, &o, m * 8, 0, "offsets") < 0) goto b; if (ow != Py_None && getbuf(ow, &w, m * 8, 0, "weights") < 0) goto c;
    const int64_t *sh = s.buf, *ps = p.buf, *of = o.buf; S n = 1, pn = 1; for (int i = 0; i < nd; i++) { n *= (S)sh[i]; pn *= (S)ps[i]; }
    if (getbuf(ox, &x, pn * 8, 0, "x") < 0) goto d; if (getbuf(oy, &y, n * 8, 1, "y") < 0) { PyBuffer_Release(&x); goto d; }
    S last = nd ? (S)sh[nd - 1] : 1, lines = last ? n / last : 0; const double *X = x.buf, *W = ow == Py_None ? NULL : w.buf; double *Y = y.buf; int bad = 0;
    Py_BEGIN_ALLOW_THREADS
    const int T = team((double)n * m * (rank < 0 || rank == 0 || rank == m - 1 ? 1 : 20)); const S bit = lines / (8 * T) + 1;
#pragma omp parallel num_threads(T) if (T > 1)
    { double *t = rank >= 0 ? malloc(m * 8) : NULL; if (rank >= 0 && !t) bad = 1; else {
        S l;
#pragma omp for schedule(dynamic, bit)
        for (l = 0; l < lines; l++) { S at = start, q = l, st = nd ? (S)ps[nd - 1] : 1; for (int i = nd - 2; i >= 0; i--) { at += (q % (S)sh[i]) * st; q /= (S)sh[i]; st *= (S)ps[i]; }
            double *out = Y + l * last; const double *in = X + at;
            if (rank < 0) { memset(out, 0, last * 8); const double *v[4]; double c[4]; int u = 0; for (S k = 0; k < m; k++) { if (!W || W[k] != 0) { c[u] = W ? W[k] : 1; v[u++] = in + of[k]; } if (u == 4 || (u && k == m - 1)) { addrows(out, v, c, u, last); u = 0; } } }
            else if (rank == 0 || rank == m - 1) { for (S j = 0; j < last; j++) out[j] = rank && m > 1 ? -INFINITY : INFINITY; for (S k = 0; k < m; k++) extreme(out, in + of[k], W ? W[k] : 0, last, rank && m > 1); }
            else for (S j = 0; j < last; j++) { for (S k = 0; k < m; k++) t[k] = in[j + of[k]] + (W ? W[k] : 0); out[j] = kth(t, m, rank); } } }
        free(t); }
    Py_END_ALLOW_THREADS
    PyBuffer_Release(&x); PyBuffer_Release(&y); PyBuffer_Release(&s); PyBuffer_Release(&p); PyBuffer_Release(&o); if (ow != Py_None) PyBuffer_Release(&w); if (bad) return PyErr_NoMemory(); Py_RETURN_NONE;
d:  if (ow != Py_None) PyBuffer_Release(&w);
c:  PyBuffer_Release(&o);
b:  PyBuffer_Release(&p);
a:  PyBuffer_Release(&s); return NULL;
}

/* ================================================================ labels and distances */
static int64_t root(int64_t *p, int64_t i) { while (p[i] != i) i = p[i] = p[p[i]]; return i; }
static PyObject *py_label(PyObject *self, PyObject *args) {   /* label(nd, shape, x, m, deltas, y): connected elements != 0 (of equal value when same is set); deltas: m x nd */
    int nd, same = 0; S m; PyObject *os, *ox, *od, *oy; Py_buffer s, x, d, y; if (!PyArg_ParseTuple(args, "iOOnOO|i", &nd, &os, &ox, &m, &od, &oy, &same)) return NULL;
    if (getbuf(os, &s, nd * 8, 0, "shape") < 0) return NULL; const int64_t *sh = s.buf; S n = 1; for (int i = 0; i < nd; i++) n *= (S)sh[i];
    if (getbuf(ox, &x, n * 8, 0, "x") < 0) { PyBuffer_Release(&s); return NULL; } if (getbuf(od, &d, m * nd * 8, 0, "deltas") < 0) { PyBuffer_Release(&s); PyBuffer_Release(&x); return NULL; } if (getbuf(oy, &y, n * 8, 1, "y") < 0) { PyBuffer_Release(&s); PyBuffer_Release(&x); PyBuffer_Release(&d); return NULL; }
    const double *X = x.buf; const int64_t *D = d.buf; int64_t *Y = y.buf, *par = malloc((n + 1) * 8), k = 0, at[32] = {0}; if (!par || nd > 32) { free(par); PyErr_NoMemory(); goto end; }
    Py_BEGIN_ALLOW_THREADS
    for (S i = 0; i < n; i++) { par[i] = i;
        if (X[i] != 0) for (S q = 0; q < m; q++) { S j = 0; int ok = 1; for (int a = 0; a < nd; a++) { int64_t c = at[a] + D[q * nd + a]; if (c < 0 || c >= sh[a]) { ok = 0; break; } j = j * (S)sh[a] + (S)c; }
            if (ok && j < i && X[j] != 0 && (!same || X[j] == X[i])) { int64_t a = root(par, i), b = root(par, j); if (a < b) par[b] = a; else par[a] = b; } }
        for (int a = nd - 1; a >= 0; a--) { if (++at[a] < sh[a]) break; at[a] = 0; } }
    for (S i = 0; i < n; i++) if (X[i] == 0) Y[i] = 0; else { int64_t r = root(par, i); Y[i] = r == i ? ++k : Y[r]; }
    Py_END_ALLOW_THREADS
end:
    free(par); PyBuffer_Release(&s); PyBuffer_Release(&x); PyBuffer_Release(&d); PyBuffer_Release(&y); if (PyErr_Occurred()) return NULL; return PyLong_FromLongLong(k);
}
static PyObject *py_edt(PyObject *self, PyObject *args) {   /* edt(nd, shape, sampling, f, idx): f is 0 at the features and inf elsewhere and becomes the squared distance; idx the nearest feature */
    int nd; PyObject *os, *oh, *of, *oi; Py_buffer s, h, f, x; if (!PyArg_ParseTuple(args, "iOOOO", &nd, &os, &oh, &of, &oi)) return NULL;
    if (getbuf(os, &s, nd * 8, 0, "shape") < 0) return NULL; if (getbuf(oh, &h, nd * 8, 0, "sampling") < 0) { PyBuffer_Release(&s); return NULL; } const int64_t *sh = s.buf; S n = 1, big = 1; for (int i = 0; i < nd; i++) { n *= (S)sh[i]; if (sh[i] > big) big = (S)sh[i]; }
    if (getbuf(of, &f, n * 8, 1, "f") < 0) { PyBuffer_Release(&s); PyBuffer_Release(&h); return NULL; } if (getbuf(oi, &x, n * 8, 1, "idx") < 0) { PyBuffer_Release(&s); PyBuffer_Release(&h); PyBuffer_Release(&f); return NULL; }
    double *F = f.buf; int64_t *I = x.buf; int bad = 0;
    Py_BEGIN_ALLOW_THREADS
    S st = 1; for (int a = nd - 1; a >= 0; a--) { S len = (S)sh[a], lines = n / (len ? len : 1); double w = ((double *)h.buf)[a]; w *= w;
#pragma omp parallel if (n > 20000)
        { double *g = malloc(big * 8), *z = malloc((big + 1) * 8); int64_t *v = malloc(big * 8), *id = malloc(big * 8); if (!g || !z || !v || !id) bad = 1; else {
            S l;
#pragma omp for
            for (l = 0; l < lines; l++) { S b = l / st * st * len + l % st; int k = -1; for (S i = 0; i < len; i++) { g[i] = F[b + i * st]; id[i] = I[b + i * st]; }
                for (S i = 0; i < len; i++) { if (g[i] == INFINITY) continue; double t = -INFINITY; while (k >= 0) { S j = (S)v[k]; t = ((g[i] + w * i * i) - (g[j] + w * j * j)) / (2 * w * (i - j)); if (t > z[k]) break; k--; t = -INFINITY; } v[++k] = i; z[k] = t; }
                if (k < 0) continue; int c = 0; for (S i = 0; i < len; i++) { while (c < k && z[c + 1] < i) c++; S j = (S)v[c]; F[b + i * st] = w * (i - j) * (i - j) + g[j]; I[b + i * st] = id[j]; } } }
          free(g); free(z); free(v); free(id); }
        st *= len; }
    Py_END_ALLOW_THREADS
    PyBuffer_Release(&s); PyBuffer_Release(&h); PyBuffer_Release(&f); PyBuffer_Release(&x); if (bad) return PyErr_NoMemory(); Py_RETURN_NONE;
}

/* ================================================================ splines on grids */
enum { M_CONST, M_NEAREST, M_MIRROR, M_REFLECT, M_WRAP, M_GRIDCONST, M_GRIDWRAP };
static PyObject *py_spline_filter(PyObject *self, PyObject *args) {   /* spline_filter(rows, n, order, mode, x): in place, along the rows */
    S rows, n; int order, mode; PyObject *ox; Py_buffer x; if (!PyArg_ParseTuple(args, "nniiO", &rows, &n, &order, &mode, &ox)) return NULL; if (getbuf(ox, &x, rows * n * 8, 1, "x") < 0) return NULL;
    double P[2]; int np = 1; switch (order) { case 2: P[0] = sqrt(8.0) - 3; break; case 3: P[0] = sqrt(3.0) - 2; break; case 4: np = 2; P[0] = sqrt(664 - sqrt(438976.0)) + sqrt(304.0) - 19; P[1] = sqrt(664 + sqrt(438976.0)) - sqrt(304.0) - 19; break;
        case 5: np = 2; P[0] = sqrt(67.5 - sqrt(4436.25)) + sqrt(26.25) - 6.5; P[1] = sqrt(67.5 + sqrt(4436.25)) - sqrt(26.25) - 6.5; break; default: np = 0; }
    Py_BEGIN_ALLOW_THREADS
    if (n <= 1) rows = 0;
    S r;
#pragma omp parallel for if (rows * n > 20000)
    for (r = 0; r < rows; r++) { double *c = (double *)x.buf + r * n, g = 1; for (int p = 0; p < np; p++) g *= (1 - P[p]) * (1 - 1 / P[p]); for (S i = 0; i < n; i++) c[i] *= g;
        for (int p = 0; p < np; p++) { double z = P[p], zi = z, s;
            if (mode == M_GRIDWRAP) { s = c[0]; for (S i = 1; i < n; i++) { s += zi * c[n - i]; zi *= z; } c[0] = s / (1 - zi); for (S i = 1; i < n; i++) c[i] += z * c[i - 1]; zi = z; s = c[n - 1]; for (S i = 0; i < n - 1; i++) { s += zi * c[i]; zi *= z; } c[n - 1] = s * z / (zi - 1); }
            else if (mode == M_REFLECT || mode == M_NEAREST) { double zn = pow(z, (double)n), c0 = c[0]; s = c[0] + zn * c[n - 1]; for (S i = 1; i < n; i++) { s += zi * (c[i] + zn * c[n - 1 - i]); zi *= z; } c[0] = s * z / (1 - zn * zn) + c0; for (S i = 1; i < n; i++) c[i] += z * c[i - 1]; c[n - 1] *= z / (z - 1); }
            else { double zn = pow(z, (double)(n - 1)); s = c[0] + zn * c[n - 1]; for (S i = 1; i < n - 1; i++) { s += zi * (c[i] + zn * c[n - 1 - i]); zi *= z; } c[0] = s / (1 - zn * zn); for (S i = 1; i < n; i++) c[i] += z * c[i - 1]; c[n - 1] = (z * c[n - 2] + c[n - 1]) * z / (z * z - 1); }
            for (S i = n - 2; i >= 0; i--) c[i] = z * (c[i + 1] - c[i]); } }
    Py_END_ALLOW_THREADS
    PyBuffer_Release(&x); Py_RETURN_NONE;
}
static double bspl(int k, double u) { double b[7]; if (u < 0 || u >= k + 1) return 0; for (int i = 0; i <= k; i++) b[i] = u - i >= 0 && u - i < 1; for (int d = 1; d <= k; d++) for (int i = 0; i <= k - d; i++) { double t = u - i; b[i] = (t * b[i] + (d + 1 - t) * b[i + 1]) / d; } return b[0]; }
static double wrapc(double x, double n, int mode) {
    if (x >= 0 && x <= n - 1) return x; double p;
    switch (mode) { case M_NEAREST: return x < 0 ? 0 : n - 1; case M_MIRROR: if (n <= 1) return 0; p = 2 * n - 2; x = fmod(fabs(x), p); return x > n - 1 ? p - x : x;
        case M_REFLECT: p = 2 * n; if (x < 0) { x = fmod(-x - 1, p); if (x < 0) x += p; } else x = fmod(x, p); if (x <= n - 1) return x; x = p - 1 - x; return x < -0.5 ? x + p : x;
        case M_WRAP: if (n <= 1) return 0; p = n - 1; if (x < 0) return x + p * ((S)(-x / p) + 1); return x - p * (S)(x / p); case M_GRIDWRAP: x = fmod(x, n); return x < 0 ? x + n : x; case M_GRIDCONST: return x; } return -1;
}
static PyObject *py_spline_eval(PyObject *self, PyObject *args) {   /* spline_eval(nd, shape, coef, npts, coords (nd x npts), order, mode, cval, out) */
    int nd, order, mode; S np; double cval; PyObject *os, *oc, *ox, *oy; Py_buffer s, c, x, y; if (!PyArg_ParseTuple(args, "iOOnOiidO", &nd, &os, &oc, &np, &ox, &order, &mode, &cval, &oy)) return NULL;
    if (getbuf(os, &s, nd * 8, 0, "shape") < 0) return NULL; const int64_t *sh = s.buf; S n = 1; for (int i = 0; i < nd; i++) n *= (S)sh[i];
    if (nd > 8 || order > 5) { PyBuffer_Release(&s); PyErr_SetString(PyExc_ValueError, "at most 8 dimensions and order 5"); return NULL; }
    if (getbuf(oc, &c, n * 8, 0, "coef") < 0) { PyBuffer_Release(&s); return NULL; } if (getbuf(ox, &x, np * nd * 8, 0, "coords") < 0) { PyBuffer_Release(&s); PyBuffer_Release(&c); return NULL; } if (getbuf(oy, &y, np * 8, 1, "out") < 0) { PyBuffer_Release(&s); PyBuffer_Release(&c); PyBuffer_Release(&x); return NULL; }
    const double *C = c.buf, *X = x.buf; double *Y = y.buf; int sm = mode == M_CONST || mode == M_WRAP ? M_MIRROR : mode; S st[8], w = 1; for (int i = nd - 1; i >= 0; i--) { st[i] = w; w *= (S)sh[i]; } S tot = 1; for (int i = 0; i < nd; i++) tot *= order + 1;
    Py_BEGIN_ALLOW_THREADS
    S q;
#pragma omp parallel for schedule(static) if (np * tot > 10000)
    for (q = 0; q < np; q++) { double wt[8][6], v = 0; S ix[8][6]; int out = 0;
        for (int a = 0; a < nd && !out; a++) { double t = X[a * np + q], len = (double)sh[a]; if (t != t || (mode == M_CONST && (t < 0 || t > len - 1))) { out = 1; break; } if (mode == M_GRIDCONST) { if (t < -order || t > len + order) { out = 1; break; } } else t = wrapc(t, len, mode);
            S b = order & 1 ? (S)floor(t) - order / 2 : (S)floor(t + 0.5) - order / 2; for (int k = 0; k <= order; k++) { double u = t - (double)(b + k); S j = b + k;
                if (order == 3) { double e = fabs(u); wt[a][k] = e < 1 ? (e * e * (e - 2) * 3 + 4) / 6 : e < 2 ? (2 - e) * (2 - e) * (2 - e) / 6 : 0; } else if (order == 1) wt[a][k] = 1 - fabs(u); else wt[a][k] = order ? bspl(order, u + 0.5 * (order + 1)) : 1;
                if (j < 0 || j >= sh[a]) j = mode == M_GRIDCONST ? -1 : (S)wrapc((double)j, len, sm); ix[a][k] = j; } }
        if (out) { Y[q] = cval; continue; }
        for (S g = 0; g < tot; g++) { S r = g, at = 0; double m = 1; int o = 0; for (int a = nd - 1; a >= 0; a--) { int k = (int)(r % (order + 1)); r /= order + 1; m *= wt[a][k]; if (ix[a][k] < 0) o = 1; else at += ix[a][k] * st[a]; } v += m * (o ? cval : C[at]); }
        Y[q] = v; }
    Py_END_ALLOW_THREADS
    PyBuffer_Release(&s); PyBuffer_Release(&c); PyBuffer_Release(&x); PyBuffer_Release(&y); Py_RETURN_NONE;
}

/* ================================================================ signals */
static PyObject *py_firdn(PyObject *self, PyObject *args) {   /* firdn(rows, n, x, m, w, count, y, start, step): y[r][k] = w . x[r][start[k % up] + (k / up) step ...]; w holds up filters of m, start up offsets */
    S rows, n, m, count, step; int up; PyObject *o[4]; Py_buffer v[4]; if (!PyArg_ParseTuple(args, "nnOnOnOOni", &rows, &n, &o[0], &m, &o[1], &count, &o[2], &o[3], &step, &up)) return NULL;
    if (rows < 0 || n < 0 || m < 1 || count < 0 || up < 1 || step < 0) { PyErr_SetString(PyExc_ValueError, "firdn: wrong sizes"); return NULL; }
    S need[4] = {rows * n * 8, up * m * 8, rows * count * 8, (S)up * 8}; for (int i = 0; i < 4; i++) if (getbuf(o[i], &v[i], need[i], i == 2, "firdn") < 0) { while (i--) PyBuffer_Release(&v[i]); return NULL; }
    const long long *st = v[3].buf; int bad = 0;
    for (int p = 0; p < up && p < count; p++) { S last = (count - 1 - p) / up; if (st[p] < 0 || st[p] + last * step + m > n) bad = 1; }
    if (!bad) { Py_BEGIN_ALLOW_THREADS
        S r;
#pragma omp parallel for if (rows > 1 && rows * count * m > 200000)
        for (r = 0; r < rows; r++) { const double *x = (double *)v[0].buf + r * n; double *y = (double *)v[2].buf + r * count;
            for (S k = 0; k < count; k++) { const S p = k % up; const double *w = (double *)v[1].buf + p * m, *q = x + st[p] + (k / up) * step; double t = 0; S j = 0;
#if defined(__AVX2__)
                __m256d a = _mm256_setzero_pd(), b = a; for (; j + 8 <= m; j += 8) { a = _mm256_fmadd_pd(_mm256_loadu_pd(w + j), _mm256_loadu_pd(q + j), a); b = _mm256_fmadd_pd(_mm256_loadu_pd(w + j + 4), _mm256_loadu_pd(q + j + 4), b); }
                double u[4]; _mm256_storeu_pd(u, _mm256_add_pd(a, b)); t = u[0] + u[1] + u[2] + u[3];
#endif
                for (; j < m; j++) t += w[j] * q[j];
                y[k] = t; } }
        Py_END_ALLOW_THREADS }
    for (int i = 0; i < 4; i++) PyBuffer_Release(&v[i]);
    if (bad) { PyErr_SetString(PyExc_ValueError, "firdn: reads outside the signal"); return NULL; } Py_RETURN_NONE;
}
static PyObject *py_prominence(PyObject *self, PyObject *args) {   /* prominence(n, x, k, peaks, wlen, prom, left, right) */
    S n, k, wlen; PyObject *o[5]; Py_buffer v[5]; if (!PyArg_ParseTuple(args, "nOnOnOOO", &n, &o[0], &k, &o[1], &wlen, &o[2], &o[3], &o[4])) return NULL;
    S need[5] = {n * 8, k * 8, k * 8, k * 8, k * 8}; for (int i = 0; i < 5; i++) if (getbuf(o[i], &v[i], need[i], i > 1, "prominence") < 0) { while (i--) PyBuffer_Release(&v[i]); return NULL; }
    const double *x = v[0].buf; const long long *p = v[1].buf; double *pr = v[2].buf; long long *l = v[3].buf, *r = v[4].buf; S bad = -1;
    for (S i = 0; i < k; i++) if (p[i] < 0 || p[i] >= n) bad = i;
    if (bad < 0) { Py_BEGIN_ALLOW_THREADS
        for (S q = 0; q < k; q++) { const S c = (S)p[q]; S lo = 0, hi = n - 1, i; if (wlen >= 2) { lo = c - wlen / 2 > 0 ? c - wlen / 2 : 0; hi = c + wlen / 2 < n - 1 ? c + wlen / 2 : n - 1; }
            double a = x[c], b = a; l[q] = r[q] = c; for (i = c; i >= lo && x[i] <= x[c]; i--) if (x[i] < a) { a = x[i]; l[q] = i; } for (i = c; i <= hi && x[i] <= x[c]; i++) if (x[i] < b) { b = x[i]; r[q] = i; }
            pr[q] = x[c] - (a > b ? a : b); }
        Py_END_ALLOW_THREADS }
    for (int i = 0; i < 5; i++) PyBuffer_Release(&v[i]);
    if (bad >= 0) { PyErr_SetString(PyExc_ValueError, "peaks are not valid indices of x"); return NULL; } Py_RETURN_NONE;
}
static PyObject *py_peakwidth(PyObject *self, PyObject *args) {   /* peakwidth(n, x, k, peaks, height, left, right): left and right come in as bases (doubles) and leave as crossings */
    S n, k; PyObject *o[5]; Py_buffer v[5]; if (!PyArg_ParseTuple(args, "nOnOOOO", &n, &o[0], &k, &o[1], &o[2], &o[3], &o[4])) return NULL;
    S need[5] = {n * 8, k * 8, k * 8, k * 8, k * 8}; for (int i = 0; i < 5; i++) if (getbuf(o[i], &v[i], need[i], i > 2, "peakwidth") < 0) { while (i--) PyBuffer_Release(&v[i]); return NULL; }
    const double *x = v[0].buf, *h = v[2].buf; const long long *p = v[1].buf; double *l = v[3].buf, *r = v[4].buf; int bad = 0;
    for (S q = 0; q < k && !bad; q++) { if (!(l[q] >= 0 && l[q] <= p[q] && p[q] <= r[q] && r[q] < n)) { bad = 1; break; }
        S i = (S)p[q], a = (S)l[q], b = (S)r[q]; while (a < i && h[q] < x[i]) i--; l[q] = (double)i; if (x[i] < h[q]) l[q] += (h[q] - x[i]) / (x[i + 1] - x[i]);
        i = (S)p[q]; while (i < b && h[q] < x[i]) i++; r[q] = (double)i; if (x[i] < h[q]) r[q] -= (h[q] - x[i]) / (x[i - 1] - x[i]); }
    for (int i = 0; i < 5; i++) PyBuffer_Release(&v[i]);
    if (bad) { PyErr_SetString(PyExc_ValueError, "prominence data is invalid for a peak"); return NULL; } Py_RETURN_NONE;
}

static PyObject *py_sosfilt(PyObject *self, PyObject *args) {   /* sosfilt(sections, sos, rows, n, x, y, z): z holds rows x sections x 2 */
    int m; S rows, n; PyObject *o[4]; Py_buffer v[4]; if (!PyArg_ParseTuple(args, "iOnnOOO", &m, &o[0], &rows, &n, &o[1], &o[2], &o[3])) return NULL;
    S need[4] = {(S)m * 48, rows * n * 8, rows * n * 8, rows * m * 16}; for (int i = 0; i < 4; i++) if (getbuf(o[i], &v[i], need[i], i > 1, "sosfilt") < 0) { while (i--) PyBuffer_Release(&v[i]); return NULL; }
    const double *c = v[0].buf; Py_BEGIN_ALLOW_THREADS
    S r;
#pragma omp parallel for if (rows > 1 && rows * n * m > 20000)
    for (r = 0; r < rows; r++) { const double *x = (double *)v[1].buf + r * n; double *y = (double *)v[2].buf + r * n, *z = (double *)v[3].buf + r * m * 2;
        for (S i = 0; i < n; i++) { double q = x[i]; for (int s = 0; s < m; s++) { const double *h = c + s * 6; double *u = z + s * 2, w = h[0] * q + u[0]; u[0] = h[1] * q - h[4] * w + u[1]; u[1] = h[2] * q - h[5] * w; q = w; } y[i] = q; } }
    Py_END_ALLOW_THREADS
    for (int i = 0; i < 4; i++) PyBuffer_Release(&v[i]); Py_RETURN_NONE;
}
static PyObject *py_maxima(PyObject *self, PyObject *args) {   /* maxima(n, x, left, right): the flat tops higher than both sides; left and right hold n / 2 + 1 places */
    S n, k = 0; PyObject *o[3]; Py_buffer v[3]; if (!PyArg_ParseTuple(args, "nOOO", &n, &o[0], &o[1], &o[2])) return NULL;
    S need[3] = {n * 8, (n / 2 + 1) * 8, (n / 2 + 1) * 8}; for (int i = 0; i < 3; i++) if (getbuf(o[i], &v[i], need[i], i > 0, "maxima") < 0) { while (i--) PyBuffer_Release(&v[i]); return NULL; }
    const double *x = v[0].buf; long long *l = v[1].buf, *r = v[2].buf; Py_BEGIN_ALLOW_THREADS
    for (S i = 1; i < n - 1; i++) if (x[i - 1] < x[i]) { S j = i + 1; while (j < n - 1 && x[j] == x[i]) j++; if (x[j] < x[i]) { l[k] = i; r[k++] = j - 1; i = j; } }
    Py_END_ALLOW_THREADS
    for (int i = 0; i < 3; i++) PyBuffer_Release(&v[i]); return PyLong_FromSsize_t(k);
}

/* ── hierarchical clustering ────────────────────────────────────────────────
 * linkage(n, d, method, Z): d is the condensed distance matrix (overwritten); Z gets n - 1 rows (a, b, height, size).
 * Single linkage by a spanning tree, complete/average/weighted/ward by nearest-neighbour chains, centroid/median by nearest-neighbour lists. */
static inline S cond(S n, S i, S j) { if (i > j) { S t = i; i = j; j = t; } return n * i - i * (i + 1) / 2 + (j - i - 1); }
static inline double merged(int m, double a, double b, double c, double nx, double ny, double ni) {   /* distance of cluster i to x + y, from d(i, x), d(i, y), d(x, y) */
    switch (m) { case 0: return a < b ? a : b; case 1: return a > b ? a : b; case 2: return (nx * a + ny * b) / (nx + ny); case 6: return 0.5 * (a + b);
        case 3: { double q = (nx * a * a + ny * b * b - nx * ny * c * c / (nx + ny)) / (nx + ny); return q > 0 ? sqrt(q) : 0; } case 4: { double q = 0.5 * (a * a + b * b) - 0.25 * c * c; return q > 0 ? sqrt(q) : 0; }
        default: { double t = 1 / (nx + ny + ni); double q = (ni + nx) * t * a * a + (ni + ny) * t * b * b - ni * t * c * c; return q > 0 ? sqrt(q) : 0; } }
}
static void linkmerge(double *d, S n, int m, S x, S y, double c, const double *size, double nx, double ny) {   /* row y takes over what was x and y */
    for (S i = 0; i < n; i++) { if (size[i] == 0 || i == y) continue; double *q = d + cond(n, i, y); *q = merged(m, d[cond(n, i, x)], *q, c, nx, ny, size[i]); }
}
static S nearest(const double *d, S n, const double *size, S x, double *best, S y) {   /* the closest live cluster nearer than *best, first one wins */
    double b = *best; S q = x - 1; const S up = x;
    for (S i = 0; i < up; i++) { if (size[i] != 0 && d[q] < b) { b = d[q]; y = i; } q += n - i - 2; }
    const double *r = d + cond(n, x, x + 1); for (S i = x + 1; i < n; i++, r++) if (*r < b && size[i] != 0) { b = *r; y = i; }
    *best = b; return y;
}
typedef struct { double h; S k; } HK;
static int hkcmp(const void *a, const void *b) { const HK *p = a, *q = b; return p->h < q->h ? -1 : p->h > q->h ? 1 : p->k < q->k ? -1 : p->k > q->k; }
static int linklabel(double *Z, S n) {   /* sorts the merges by height and names the clusters n, n + 1, ... */
    HK *o = malloc((size_t)n * sizeof(HK)); double *c = malloc((size_t)n * 4 * sizeof(double)); S *up = malloc((size_t)(2 * n) * sizeof(S)); double *sz = malloc((size_t)(2 * n) * sizeof(double));
    if (!o || !c || !up || !sz) { free(o); free(c); free(up); free(sz); return -1; }
    for (S i = 0; i < n - 1; i++) { o[i].h = Z[i * 4 + 2]; o[i].k = i; } qsort(o, (size_t)(n - 1), sizeof(HK), hkcmp); memcpy(c, Z, (size_t)(n - 1) * 32);
    for (S i = 0; i < 2 * n; i++) { up[i] = i; sz[i] = 1; }
    for (S i = 0; i < n - 1; i++) { S p[2]; for (int s = 0; s < 2; s++) { S a = (S)c[o[i].k * 4 + s], r = a; while (up[r] != r) r = up[r]; while (up[a] != r) { S t = up[a]; up[a] = r; a = t; } p[s] = r; }
        if (p[0] > p[1]) { S t = p[0]; p[0] = p[1]; p[1] = t; } double *z = Z + i * 4; z[0] = (double)p[0]; z[1] = (double)p[1]; z[2] = o[i].h; z[3] = sz[n + i] = sz[p[0]] + sz[p[1]]; up[p[0]] = up[p[1]] = n + i; }
    free(o); free(c); free(up); free(sz); return 0;
}
static int linkage_run(double *d, S n, int m, double *Z) {
    double *size = malloc((size_t)n * sizeof(double)), *best = malloc((size_t)n * sizeof(double)); S *w = malloc((size_t)(2 * n) * sizeof(S)); int bad = 0;
    if (!size || !best || !w) { free(size); free(best); free(w); return -1; }
    for (S i = 0; i < n; i++) size[i] = 1;
    if (m == 0) { S x = 0; for (S i = 0; i < n; i++) best[i] = INFINITY;
        for (S k = 0; k < n - 1; k++) { double b = INFINITY; S y = 0; size[x] = 0; S q = x - 1;
            for (S i = 0; i < x; i++) { if (size[i] != 0) { if (d[q] < best[i]) best[i] = d[q]; if (best[i] < b) { b = best[i]; y = i; } } q += n - i - 2; }
            const double *r = d + cond(n, x, x + 1); for (S i = x + 1; i < n; i++, r++) if (size[i] != 0) { if (*r < best[i]) best[i] = *r; if (best[i] < b) { b = best[i]; y = i; } }
            Z[k * 4] = (double)x; Z[k * 4 + 1] = (double)y; Z[k * 4 + 2] = b; x = y; }
        bad = linklabel(Z, n);
    } else if (m != 3 && m != 4) { S len = 0;
        for (S k = 0; k < n - 1; k++) { if (len == 0) { S i = 0; while (size[i] == 0) i++; w[0] = i; len = 1; }
            S x, y; double c; for (;;) { x = w[len - 1]; y = -1; c = INFINITY; if (len > 1) { y = w[len - 2]; c = d[cond(n, x, y)]; }
                y = nearest(d, n, size, x, &c, y); if (len > 1 && y == w[len - 2]) break; w[len++] = y; }
            len -= 2; if (x > y) { S t = x; x = y; y = t; } double nx = size[x], ny = size[y]; double *z = Z + k * 4; z[0] = (double)x; z[1] = (double)y; z[2] = c; z[3] = nx + ny;
            size[x] = 0; size[y] = nx + ny; linkmerge(d, n, m, x, y, c, size, nx, ny); }
        bad = linklabel(Z, n);
    } else { S *id = w, *nb = w + n;
        for (S i = 0; i < n; i++) id[i] = i;
#define FAR_MIN(X) { double b_ = INFINITY; S y_ = -1; if (X < n - 1) { const double *r_ = d + cond(n, X, X + 1); for (S i_ = X + 1; i_ < n; i_++, r_++) if (*r_ < b_ && size[i_] != 0) { b_ = *r_; y_ = i_; } } nb[X] = y_; best[X] = b_; }
        for (S x = 0; x < n; x++) FAR_MIN(x)
        for (S k = 0; k < n - 1; k++) { S x, y; double c;
            for (;;) { x = 0; c = INFINITY; for (S i = 0; i < n; i++) if (best[i] < c) { c = best[i]; x = i; } y = nb[x]; if (y < 0 || c == d[cond(n, x, y)]) break; FAR_MIN(x) }
            if (y < 0) { bad = -2; break; }   /* only when a distance is not a number */
            double nx = size[x], ny = size[y], *z = Z + k * 4; S a = id[x], b = id[y]; z[0] = (double)(a < b ? a : b); z[1] = (double)(a < b ? b : a); z[2] = c; z[3] = nx + ny;
            size[x] = 0; best[x] = INFINITY; size[y] = nx + ny; id[y] = n + k; linkmerge(d, n, m, x, y, c, size, nx, ny);
            for (S i = 0; i < x; i++) if (size[i] != 0 && nb[i] == x) nb[i] = y;
            for (S i = 0; i < y; i++) if (size[i] != 0) { double e = d[cond(n, i, y)]; if (e < best[i]) { best[i] = e; nb[i] = y; } }
            FAR_MIN(y) }
#undef FAR_MIN
    }
    free(size); free(best); free(w); return bad;
}
static PyObject *py_linkage(PyObject *self, PyObject *args) {
    S n; int m, bad; PyObject *o[2]; Py_buffer v[2]; if (!PyArg_ParseTuple(args, "nOiO", &n, &o[0], &m, &o[1])) return NULL;
    if (n < 2) { PyErr_SetString(PyExc_ValueError, "linkage: at least two points are needed"); return NULL; }
    if (getbuf(o[0], &v[0], n * (n - 1) / 2 * 8, 1, "linkage") < 0) return NULL; if (getbuf(o[1], &v[1], (n - 1) * 32, 1, "linkage") < 0) { PyBuffer_Release(&v[0]); return NULL; }
    Py_BEGIN_ALLOW_THREADS bad = linkage_run(v[0].buf, n, m, v[1].buf); Py_END_ALLOW_THREADS
    PyBuffer_Release(&v[0]); PyBuffer_Release(&v[1]); if (bad == -2) { PyErr_SetString(PyExc_ValueError, "linkage: a distance is not a number"); return NULL; } if (bad) return PyErr_NoMemory(); Py_RETURN_NONE;
}
/* hier(op, n, Z, in, out, t): what follows from a tree. Children come before their parents, so one pass down the rows places every cluster on a
 * contiguous stretch of the leaves. op 0 leaves in order, 1 cophenetic distances, 2 inconsistency (t = depth), 3 largest in[] of each subtree,
 * 4 flat clusters where in[] <= t, 5 leaders of the flat clusters in[] (out: n pairs; returns their number, or -1 - node), 6 best order of the
 * leaves for the condensed distances in[] (swaps the children in Z) */
static S hier_run(int op, S n, double *Z, const double *in, double *out, double t) {
    S ret = 0, *st = malloc((size_t)(2 * n) * sizeof(S)), *ct = malloc((size_t)(2 * n) * sizeof(S)), *w = malloc((size_t)(2 * n) * sizeof(S)); if (!st || !ct || !w) { ret = PY_SSIZE_T_MIN; goto end; }
#define A(i) ((S)Z[(i) * 4])
#define B(i) ((S)Z[(i) * 4 + 1])
    for (S i = 0; i < n; i++) ct[i] = 1; for (S i = 0; i < n - 1; i++) { if (A(i) < 0 || B(i) < 0 || A(i) >= n + i || B(i) >= n + i) { ret = PY_SSIZE_T_MIN + 1; goto end; } ct[n + i] = ct[A(i)] + ct[B(i)]; }
    if (ct[2 * n - 2] != n) { ret = PY_SSIZE_T_MIN + 1; goto end; }
    for (S i = 0; i < 2 * n; i++) st[i] = -1; st[2 * n - 2] = 0; for (S i = n - 2; i >= 0; i--) { if (st[n + i] < 0) { ret = PY_SSIZE_T_MIN + 1; goto end; } st[A(i)] = st[n + i]; st[B(i)] = st[n + i] + ct[A(i)]; }
    for (S i = 0; i < n; i++) if (st[i] < 0 || st[i] >= n) { ret = PY_SSIZE_T_MIN + 1; goto end; }
    if (op == 0) for (S i = 0; i < n; i++) out[st[i]] = (double)i;
    else if (op == 1) { for (S i = 0; i < n; i++) w[st[i]] = i;
        for (S i = 0; i < n - 1; i++) { S a = A(i), b = B(i); for (S p = st[a]; p < st[a] + ct[a]; p++) for (S q = st[b]; q < st[b] + ct[b]; q++) out[cond(n, w[p], w[q])] = Z[i * 4 + 2]; } }
    else if (op == 2) { S depth = (S)t; S *lv = ct;
        for (S i = 0; i < n - 1; i++) { S k = 1; double c = 0, s = 0, q = 0; w[0] = i; lv[0] = 1;
            while (k) { k--; S r = w[k], l = lv[k]; double h = Z[r * 4 + 2]; c++; s += h; q += h * h; if (l < depth) { if (B(r) >= n) { w[k] = B(r) - n; lv[k++] = l + 1; } if (A(r) >= n) { w[k] = A(r) - n; lv[k++] = l + 1; } } }
            double *o = out + i * 4, u = c < 2 ? (q - s * s) / c : (q - s * s / c) / (c - 1); o[0] = s / c; o[2] = c; o[1] = o[3] = 0; if (u > 0) { o[1] = sqrt(u); o[3] = (Z[i * 4 + 2] - o[0]) / o[1]; } } }
    else if (op == 3) for (S i = 0; i < n - 1; i++) { double m = in[i]; if (A(i) >= n && out[A(i) - n] > m) m = out[A(i) - n]; if (B(i) >= n && out[B(i) - n] > m) m = out[B(i) - n]; out[i] = m; }
    else if (op == 4) { S k = 0, lead = -1, c = 0; char *seen = calloc((size_t)n, 1); if (!seen) { ret = PY_SSIZE_T_MIN; goto end; } w[0] = n - 2;
        while (k >= 0) { S r = w[k]; if (lead < 0 && in[r] <= t) { lead = r; c++; }
            if (seen[r] == 0) { seen[r] = 1; if (A(r) >= n) { w[++k] = A(r) - n; continue; } } if (seen[r] == 1) { seen[r] = 2; if (B(r) >= n) { w[++k] = B(r) - n; continue; } }
            if (A(r) < n) { if (lead < 0) c++; out[A(r)] = (double)c; } if (B(r) < n) { if (lead < 0) c++; out[B(r)] = (double)c; } if (lead == r) lead = -1; k--; }
        free(seen); ret = c; }
    else if (op == 5) { S k = 0, c = 0, most = (S)t; char *seen = calloc((size_t)n, 1); if (!seen) { ret = PY_SSIZE_T_MIN; goto end; } S *id = ct; for (S i = 0; i < n; i++) id[i] = (S)in[i]; w[0] = n - 2;
        while (k >= 0) { S r = w[k]; if (seen[r] == 0) { seen[r] = 1; if (A(r) >= n) { w[++k] = A(r) - n; continue; } } if (seen[r] == 1) { seen[r] = 2; if (B(r) >= n) { w[++k] = B(r) - n; continue; } }
            S a = id[A(r)], b = id[B(r)]; id[n + r] = a == b ? a : -1; if (a != b) for (int s = 0; s < 2; s++) { S e = s ? b : a; if (e != -1) { if (c >= most) { free(seen); ret = -1 - (n + r); goto end; } out[c * 2] = Z[r * 4 + s]; out[c * 2 + 1] = (double)e; c++; } } k--; }
        if (id[2 * n - 2] != -1) { if (c >= most) { free(seen); ret = -1 - (2 * n - 2); goto end; } out[c * 2] = (double)(2 * n - 2); out[c * 2 + 1] = (double)id[2 * n - 2]; c++; } free(seen); ret = c; }
    else { double *D = malloc((size_t)(n * n) * 8), *C = calloc((size_t)(n * n), 8); if (!D || !C) { free(D); free(C); ret = PY_SSIZE_T_MIN; goto end; }   /* C[u][w]: cheapest order of the smallest cluster with u and w that starts at u and ends at w */
        for (S i = 0; i < n; i++) w[st[i]] = i; for (S i = 0; i < n; i++) for (S j = 0; j < n; j++) D[i * n + j] = i == j ? 0 : in[cond(n, w[i], w[j])];
#define ENDS(c, u, lo, hi) { if ((c) < n) { lo = st[c]; hi = lo + 1; } else { S a_ = A((c) - n), b_ = B((c) - n); if ((u) < st[b_]) a_ = b_; lo = st[a_]; hi = lo + ct[a_]; } }   /* where a cluster that starts at u can end */
        for (S i = 0; i < n - 1; i++) { S a = A(i), b = B(i), b0 = st[b], b1 = b0 + ct[b], u; int fail = 0;
#pragma omp parallel if (ct[a] * ct[b] * (ct[a] + ct[b]) > 100000 && ct[a] > 1)
            { double *T = malloc((size_t)ct[b] * 8); if (!T) fail = 1;
#pragma omp for schedule(dynamic, 4)
            for (u = st[a]; u < st[a] + ct[a]; u++) { if (!T) continue; S lo, hi; ENDS(a, u, lo, hi) S nb = ct[b]; for (S k = 0; k < nb; k++) T[k] = INFINITY;
                for (S m = lo; m < hi; m++) { const double s = C[u * n + m], *e = D + m * n + b0; S k = 0;
#if defined(__AVX2__)
                    __m256d sv = _mm256_set1_pd(s); for (; k + 4 <= nb; k += 4) _mm256_storeu_pd(T + k, _mm256_min_pd(_mm256_loadu_pd(T + k), _mm256_add_pd(sv, _mm256_loadu_pd(e + k))));
#endif
                    for (; k < nb; k++) if (s + e[k] < T[k]) T[k] = s + e[k]; }
                double *o = C + u * n + b0; for (S k = 0; k < nb; k++) o[k] = INFINITY;
                if (b < n) o[0] = T[0]; else for (S k = 0; k < nb; k++) { S p, q; ENDS(b, b0 + k, p, q) const double s = T[k], *e = C + (b0 + k) * n; S j = p;   /* C is symmetric within b */
#if defined(__AVX2__)
                    __m256d sv = _mm256_set1_pd(s); for (; j + 4 <= q; j += 4) _mm256_storeu_pd(o + j - b0, _mm256_min_pd(_mm256_loadu_pd(o + j - b0), _mm256_add_pd(sv, _mm256_loadu_pd(e + j))));
#endif
                    for (; j < q; j++) if (s + e[j] < o[j - b0]) o[j - b0] = s + e[j]; } }
            free(T); }
            if (fail) { ret = PY_SSIZE_T_MIN; break; }
            for (u = st[a]; u < st[a] + ct[a]; u++) for (S k = b0; k < b1; k++) C[k * n + u] = C[u * n + k]; }
        if (ret == 0) { S r = n - 2, a = A(r), b = B(r), *E = malloc((size_t)(4 * n) * sizeof(S)); double z = INFINITY; if (!E) ret = PY_SSIZE_T_MIN; else { S *F = E + 2 * n; E[n + r] = st[a]; F[n + r] = st[b];
            for (S u = st[a]; u < st[a] + ct[a]; u++) for (S k = st[b]; k < st[b] + ct[b]; k++) if (C[u * n + k] < z) { z = C[u * n + k]; E[n + r] = u; F[n + r] = k; }
            for (S i = n - 2; i >= 0; i--) { S u = E[n + i], v = F[n + i], l = A(i), g = B(i); int flip = u >= st[g] && u < st[g] + ct[g]; if (flip) { S h = l; l = g; g = h; }   /* this cluster runs from u to v: where do the two parts meet? */
                S p, q, x, y, bm, bk; double c = INFINITY; ENDS(l, u, p, q) ENDS(g, v, x, y) bm = p; bk = x;
                for (S m = p; m < q; m++) for (S k = x; k < y; k++) { double e = C[u * n + m] + D[m * n + k] + C[k * n + v]; if (e < c) { c = e; bm = m; bk = k; } }
                E[l] = u; F[l] = bm; E[g] = bk; F[g] = v; w[i] = flip; }
            for (S i = 0; i < n - 1; i++) if (w[i]) { double h = Z[i * 4]; Z[i * 4] = Z[i * 4 + 1]; Z[i * 4 + 1] = h; } free(E); } }
        free(D); free(C); }
end: free(st); free(ct); free(w); return ret;
#undef A
#undef B
#undef ENDS
}
static PyObject *py_hier(PyObject *self, PyObject *args) {
    int op; S n; double t; PyObject *o[3]; Py_buffer v[3]; if (!PyArg_ParseTuple(args, "inOOOd", &op, &n, &o[0], &o[1], &o[2], &t)) return NULL;
    if (n < 2 || op < 0 || op > 6) { PyErr_SetString(PyExc_ValueError, "hier: wrong arguments"); return NULL; }
    const S pairs = n * (n - 1) / 2, in[7] = {0, 0, 0, n - 1, n - 1, n, pairs}, out[7] = {n, pairs, (n - 1) * 4, n - 1, n, 2 * n, 0}; S r;
    if (getbuf(o[0], &v[0], (n - 1) * 32, op == 6, "hier") < 0) return NULL; if (getbuf(o[1], &v[1], in[op] * 8, 0, "hier") < 0) { PyBuffer_Release(&v[0]); return NULL; }
    if (getbuf(o[2], &v[2], out[op] * 8, 1, "hier") < 0) { PyBuffer_Release(&v[0]); PyBuffer_Release(&v[1]); return NULL; }
    Py_BEGIN_ALLOW_THREADS r = hier_run(op, n, v[0].buf, v[1].buf, v[2].buf, t); Py_END_ALLOW_THREADS
    for (int i = 0; i < 3; i++) PyBuffer_Release(&v[i]); if (r == PY_SSIZE_T_MIN) return PyErr_NoMemory(); if (r == PY_SSIZE_T_MIN + 1) { PyErr_SetString(PyExc_ValueError, "the linkage matrix is not a tree"); return NULL; }
    return PyLong_FromSsize_t(r);
}

/* ── what cosine and sine transforms do around the Fourier transform ───────
 * dct(step, single, sine, rows, n, x, y, re, im). Type 2: step 0 x -> y (even places forwards, odd ones backwards), 1 spectrum -> y. Type 3: 2 x -> spectrum,
 * 3 x -> y (undoes 0, times n). Type 4 of even n: 4 x -> n / 2 complex numbers, 5 those -> y. sine: signs and order of the sine transforms.
 * On one thread: it takes turns with the transform, whose own threads would compete with OpenMP's. */
#define DCT(NAME, T) static void NAME(int step, int sine, S rows, S n, const T *X, T *Y, T *RE, T *IM, const T *c, const T *s) { \
    const S m = step >= 4 ? n / 2 : n / 2 + 1, h = (n + 1) / 2; S r; const T sg = sine ? (T)-1 : (T)1; \
    for (r = 0; r < rows; r++) { const T *x = X + (X ? r * n : 0); T *y = Y + (Y ? r * n : 0), *re = RE + (RE ? r * m : 0), *im = IM + (IM ? r * m : 0); S k; \
        if (step == 0) { for (k = 0; k < h; k++) y[k] = x[2 * k]; for (k = 0; k < n / 2; k++) y[n - 1 - k] = sg * x[2 * k + 1]; } \
        else if (step == 1) { if (!sine) { for (k = 0; k < m; k++) y[k] = 2 * (re[k] * c[k] + im[k] * s[k]); for (k = 1; k < h; k++) y[n - k] = 2 * (re[k] * s[k] - im[k] * c[k]); } \
            else { for (k = 0; k < m; k++) y[n - 1 - k] = 2 * (re[k] * c[k] + im[k] * s[k]); for (k = 1; k < h; k++) y[k - 1] = 2 * (re[k] * s[k] - im[k] * c[k]); } } \
        else if (step == 2) { if (!sine) { re[0] = x[0]; im[0] = 0; for (k = 1; k < m; k++) { const T a = x[k], b = x[n - k]; re[k] = a * c[k] + b * s[k]; im[k] = a * s[k] - b * c[k]; } } \
            else { re[0] = x[n - 1]; im[0] = 0; for (k = 1; k < m; k++) { const T a = x[n - 1 - k], b = x[k - 1]; re[k] = a * c[k] + b * s[k]; im[k] = a * s[k] - b * c[k]; } } } \
        else if (step == 3) { const T q = (T)n; for (k = 0; k < h; k++) y[2 * k] = q * x[k]; for (k = 0; k < n / 2; k++) y[2 * k + 1] = sg * q * x[n - 1 - k]; } \
        else if (step == 4) { for (k = 0; k < m; k++) { const T a = x[sine ? n - 1 - 2 * k : 2 * k], b = x[sine ? 2 * k : n - 1 - 2 * k]; re[k] = a * c[k] + b * s[k]; im[k] = b * c[k] - a * s[k]; } } \
        else for (k = 0; k < m; k++) { const T a = re[k] * c[k] + im[k] * s[k], b = im[k] * c[k] - re[k] * s[k]; y[2 * k] = 2 * a; y[n - 1 - 2 * k] = -2 * b * sg; } } }
DCT(dct_f64, double)
DCT(dct_f32, float)
static PyObject *py_dct(PyObject *self, PyObject *args) {
    int step, single, sine; S rows, n; PyObject *o[4]; Py_buffer v[4]; if (!PyArg_ParseTuple(args, "iiinnOOOO", &step, &single, &sine, &rows, &n, &o[0], &o[1], &o[2], &o[3])) return NULL;
    if (step < 0 || step > 5 || rows < 0 || n < 2 || (step >= 4 && n % 2)) { PyErr_SetString(PyExc_ValueError, "dct: wrong arguments"); return NULL; }
    static const char use[6] = {3, 14, 13, 3, 13, 14}, put[6] = {2, 2, 12, 2, 12, 2}; const S e = single ? 4 : 8, m = step >= 4 ? n / 2 : n / 2 + 1; int have = 0; void *p[4] = {0};
    for (int i = 0; i < 4; i++) if (use[step] >> i & 1) { if (getbuf(o[i], &v[i], rows * (i < 2 ? n : m) * e, put[step] >> i & 1, "dct") < 0) { for (int j = 0; j < i; j++) if (have >> j & 1) PyBuffer_Release(&v[j]); return NULL; } have |= 1 << i; p[i] = v[i].buf; }
    void *w = malloc((size_t)(2 * m * e)); if (w) { Py_BEGIN_ALLOW_THREADS
        const double pi = 3.14159265358979323846, a = step == 4 ? pi / (4.0 * n) : 0, b = step >= 4 ? pi / n : pi / (2.0 * n);
        if (step != 0 && step != 3) for (S k = 0; k < m; k++) { const double t = a + b * k; if (single) { ((float *)w)[k] = (float)cos(t); ((float *)w)[m + k] = (float)sin(t); } else { ((double *)w)[k] = cos(t); ((double *)w)[m + k] = sin(t); } }
        if (single) dct_f32(step, sine, rows, n, p[0], p[1], p[2], p[3], w, (float *)w + m); else dct_f64(step, sine, rows, n, p[0], p[1], p[2], p[3], w, (double *)w + m);
        Py_END_ALLOW_THREADS }
    for (int i = 0; i < 4; i++) if (have >> i & 1) PyBuffer_Release(&v[i]);
    if (!w) return PyErr_NoMemory(); free(w); Py_RETURN_NONE;
}

/* ── moving windows ────────────────────────────────────────────────────────
 * windows(op, n, lo, hi, x, y, out, need, arg, kind): a statistic of x[lo[i]:hi[i]] for every i; NaN counts as missing. op 0 count, 1 sum, 2 mean, 3 variance (arg = ddof),
 * 4 skew, 5 kurtosis, 6 min, 7 max, 8 covariance with y (ddof), 9 correlation with y, 10 quantile arg (kind: linear, lower, higher, midpoint, nearest), 11 rank of the last
 * number (kind: average, min, max; arg 1 for fractions), 12 different numbers.
 * Nothing is ever taken out of a window again: every window is the end of one stretch joined to the start of the next, and both are only added to. So nothing cancels. */
typedef struct { double n, a, b, c, d, e; } Win;       /* sum, rest | mean, M2, M3, M4 | mean x, mean y, Sxx, Syy, Sxy | extreme */
static __forceinline void two_sum(double *s, double *r, double v) { const double t = *s + v, z = t - *s; *r += (*s - (t - z)) + (v - z); *s = t; }
static __forceinline void win_add(int k, Win *w, double x, double y) {
    if (x != x || (k == 4 && y != y)) return; const double m = w->n, n = m + 1; w->n = n;
    if (k == 0) return; if (k == 1) { two_sum(&w->a, &w->b, x); return; }
    if (k == 5) { if (m == 0 || x > w->a) w->a = x; return; }
    const double g = x - w->a, h = g / n; w->a += h;
    if (k == 4) { const double p = y - w->b, q = p / n; w->b += q; w->c += g * h * m; w->d += p * q * m; w->e += g * q * m; return; }
    const double t = g * h * m; if (k == 3) { const double h2 = h * h; w->d += t * h2 * (n * n - 3 * n + 3) + 6 * h2 * w->b - 4 * h * w->c; w->c += t * h * (n - 2) - 3 * h * w->b; } w->b += t;
}
static __forceinline Win win_join(int k, const Win *u, const Win *v) {
    if (u->n == 0) return *v; if (v->n == 0) return *u; Win w = *u; const double p = u->n, q = v->n, n = p + q; w.n = n;
    if (k == 0) return w; if (k == 1) { two_sum(&w.a, &w.b, v->a); w.b += v->b; return w; }
    if (k == 5) { if (v->a > w.a) w.a = v->a; return w; }
    const double g = v->a - u->a, h = g / n; w.a = u->a + h * q;
    if (k == 4) { const double r = v->b - u->b, s = r / n; w.b = u->b + s * q; w.c = u->c + v->c + g * h * p * q; w.d = u->d + v->d + r * s * p * q; w.e = u->e + v->e + g * s * p * q; return w; }
    const double t = g * h * p * q; w.b = u->b + v->b + t;
    if (k == 3) { const double h2 = h * h; w.c = u->c + v->c + t * h * (p - q) + 3 * h * (p * v->b - q * u->b);
        w.d = u->d + v->d + t * h2 * (p * p - p * q + q * q) + 6 * h2 * (p * p * v->b + q * q * u->b) + 4 * h * (p * v->c - q * u->c); }
    return w;
}
static __forceinline double win_value(int op, const Win *w, double need, double arg) {
    const double n = w->n; if (op == 0) return n; if (n < need) return NAN;
    switch (op) {
    case 1: return w->a + w->b;
    case 2: if (n == 0) return NAN; { const double m = w->a / n; return m + (fma(-m, n, w->a) + w->b) / n; }
    case 3: return n > arg ? w->b / (n - arg) : NAN;
    case 4: { if (n < 3 || w->b <= n * w->a * w->a * 1e-30) return NAN; const double v = w->b / n; return sqrt(n * (n - 1)) / (n - 2) * (w->c / n) / (v * sqrt(v)); }
    case 5: { if (n < 4 || w->b <= n * w->a * w->a * 1e-30) return NAN; const double v = w->b / n; return (n - 1) / ((n - 2) * (n - 3)) * ((n + 1) * (w->d / n) / (v * v) - 3 * (n - 1)); }
    case 6: return n ? -w->a : NAN;
    case 7: return n ? w->a : NAN;
    case 8: return n > arg ? w->e / (n - arg) : NAN;
    default: { if (n < 1 || w->c <= n * w->a * w->a * 1e-30 || w->d <= n * w->b * w->b * 1e-30) return NAN; const double r = w->e / sqrt(w->c * w->d); return r > 1 ? 1 : r < -1 ? -1 : r; } }
}
static __forceinline void win_run(int k, int op, S n, const int64_t *lo, const int64_t *hi, const double *x, const double *y, double *out, double need, double arg, Win *suf) {
    S mid = 0, at = 0, base = 0, last = 0; Win acc = {0}; const Win none = {0};
    for (S i = 0; i < n; i++) { const S a = lo[i], b = hi[i] < a ? a : hi[i];
        if (a >= mid || b < at || a < last) { acc = none; suf[b - a] = none; for (S j = b - 1; j >= a; j--) { suf[j - a] = suf[j - a + 1]; win_add(k, &suf[j - a], op == 6 ? -x[j] : x[j], y[j]); } base = a; mid = at = b; }
        for (; at < b; at++) win_add(k, &acc, op == 6 ? -x[at] : x[at], y[at]);
        last = a; const Win w = a < mid ? win_join(k, &suf[a - base], &acc) : acc; out[i] = win_value(op, &w, need, arg); }
}
/* order statistics: the window sorted, or for wide windows counts over the ranks of all numbers in a Fenwick tree */
typedef struct { double v; S i; } WinKey;
static int win_cmp(const void *p, const void *q) { const WinKey *a = p, *b = q; return a->v < b->v ? -1 : a->v > b->v ? 1 : a->i < b->i ? -1 : a->i > b->i; }
static S win_find(const double *s, S m, double v, int after) { S a = 0, b = m; while (a < b) { const S c = (a + b) / 2; if (s[c] < v || (after && s[c] == v)) a = c + 1; else b = c; } return a; }
static double win_mix(double p, double u, double v, double g, int kind) { return kind == 0 ? (u == v ? u : u + (v - u) * g) : kind == 1 ? u : kind == 2 ? v : kind == 3 ? (u + v) / 2 : g < 0.5 || (g == 0.5 && fmod(floor(p), 2) == 0) ? u : v; }
static double win_rank(double less, double upto, double m, double arg, int kind) { const double r = kind == 0 ? (less + 1 + upto) / 2 : kind == 1 ? less + 1 : upto; return arg ? r / m : r; }
static int win_order(int op, S n, S width, const int64_t *lo, const int64_t *hi, const double *x, double *out, double need, double arg, int kind) {
    S a = 0, b = 0, m = 0; if (need < 1) need = 1;
    if (op != 12 && width <= 1500) { double *s = malloc((size_t)(width + 2) * 8); if (!s) return -1;
        for (S i = 0; i < n; i++) { const S l = lo[i], h = hi[i] < l ? l : hi[i]; if (l < a || h < b || l >= b) { a = b = l; m = 0; }
            for (; a < l; a++) if (x[a] == x[a]) { const S p = win_find(s, m, x[a], 0); m--; memmove(s + p, s + p + 1, (size_t)(m - p) * 8); }
            for (; b < h; b++) if (x[b] == x[b]) { const S p = win_find(s, m, x[b], 1); memmove(s + p + 1, s + p, (size_t)(m - p) * 8); s[p] = x[b]; m++; }
            if (m < need) { out[i] = NAN; continue; }
            if (op == 10) { const double p = (m - 1) * arg, f = floor(p); out[i] = win_mix(p, s[(S)f], s[(S)ceil(p)], p - f, kind); }
            else { const double v = h > l ? x[h - 1] : NAN; out[i] = v != v ? NAN : win_rank((double)win_find(s, m, v, 0), (double)win_find(s, m, v, 1), (double)m, arg, kind); } }
        free(s); return 0; }
    WinKey *k = malloc((size_t)(n + 1) * sizeof(WinKey)); S *id = malloc((size_t)(n + 1) * sizeof(S)), *cnt = calloc((size_t)n + 2, sizeof(S)), u = 0, top = 1; if (!k || !id || !cnt) { free(k); free(id); free(cnt); return -1; }
    S c = 0; for (S i = 0; i < n; i++) if (x[i] == x[i]) { k[c].v = x[i]; k[c++].i = i; } qsort(k, (size_t)c, sizeof(WinKey), win_cmp);
    for (S i = 0; i < c; i++) { if (i == 0 || k[i].v != k[u - 1].v) k[u++].v = k[i].v; id[k[i].i] = u; } while (top * 2 <= u) top *= 2; S distinct = 0;   /* k[id - 1].v is the number */
#define PUT(j, d) { if (op == 12) { const S o = cnt[id[j]]; cnt[id[j]] = o + (d); distinct += (o + (d) > 0) - (o > 0); } else for (S q = id[j]; q <= u; q += q & -q) cnt[q] += (d); m += (d); }
#define KTH(r, z) { S t = (r), q = 0; for (S g = top; g; g >>= 1) if (q + g <= u && cnt[q + g] <= t) { q += g; t -= cnt[q]; } z = k[q].v; }
#define UPTO(j, z) { S t = 0; for (S q = (j); q > 0; q -= q & -q) t += cnt[q]; z = (double)t; }
    for (S i = 0; i < n; i++) { const S l = lo[i], h = hi[i] < l ? l : hi[i]; if (l < a || h < b || l >= b) { for (; a < b; a++) if (x[a] == x[a]) PUT(a, -1) a = b = l; }
        for (; b < h; b++) if (x[b] == x[b]) PUT(b, 1) for (; a < l; a++) if (x[a] == x[a]) PUT(a, -1)
        if (m < need) { out[i] = NAN; continue; }
        if (op == 12) out[i] = (double)distinct;
        else if (op == 10) { const double p = (m - 1) * arg, f = floor(p); double v, w; KTH((S)f, v) if (ceil(p) != f) KTH((S)f + 1, w) else w = v; out[i] = win_mix(p, v, w, p - f, kind); }
        else if (h <= l || x[h - 1] != x[h - 1]) out[i] = NAN; else { double v, w; UPTO(id[h - 1] - 1, v) UPTO(id[h - 1], w) out[i] = win_rank(v, w, (double)m, arg, kind); } }
#undef PUT
#undef KTH
#undef UPTO
    free(k); free(id); free(cnt); return 0;
}
static PyObject *py_windows(PyObject *self, PyObject *args) {
    int op, kind, r = 0; S n; double need, arg; PyObject *o[5]; Py_buffer v[5]; if (!PyArg_ParseTuple(args, "inOOOOOddi", &op, &n, &o[0], &o[1], &o[2], &o[3], &o[4], &need, &arg, &kind)) return NULL;
    if (op < 0 || op > 12 || n < 0 || (op == 10 && !(arg >= 0 && arg <= 1))) { PyErr_SetString(PyExc_ValueError, "windows: wrong arguments"); return NULL; }
    for (int i = 0; i < 5; i++) if (getbuf(o[i], &v[i], n * 8, i == 4, "windows") < 0) { while (i--) PyBuffer_Release(&v[i]); return NULL; }
    const int64_t *lo = v[0].buf, *hi = v[1].buf; const double *x = v[2].buf, *y = v[3].buf; double *out = v[4].buf; S w = 0; int ok = 1;
    for (S i = 0; i < n; i++) { if (lo[i] < 0 || hi[i] > n || lo[i] > n) ok = 0; if (hi[i] - lo[i] > w) w = hi[i] - lo[i]; }
    if (ok) { Py_BEGIN_ALLOW_THREADS
        if (op >= 10) r = win_order(op, n, w, lo, hi, x, out, need, arg, kind);
        else { Win *suf = malloc((size_t)(w + 2) * sizeof(Win)); if (!suf) r = -1; else {
            switch (op) {
            case 0: win_run(0, 0, n, lo, hi, x, y, out, need, arg, suf); break; case 1: win_run(1, 1, n, lo, hi, x, y, out, need, arg, suf); break;
            case 2: win_run(1, 2, n, lo, hi, x, y, out, need, arg, suf); break; case 3: win_run(2, 3, n, lo, hi, x, y, out, need, arg, suf); break;
            case 4: win_run(3, 4, n, lo, hi, x, y, out, need, arg, suf); break; case 5: win_run(3, 5, n, lo, hi, x, y, out, need, arg, suf); break;
            case 6: win_run(5, 6, n, lo, hi, x, y, out, need, arg, suf); break; case 7: win_run(5, 7, n, lo, hi, x, y, out, need, arg, suf); break;
            case 8: win_run(4, 8, n, lo, hi, x, y, out, need, arg, suf); break; default: win_run(4, 9, n, lo, hi, x, y, out, need, arg, suf); }
            free(suf); } }
        Py_END_ALLOW_THREADS }
    for (int i = 0; i < 5; i++) PyBuffer_Release(&v[i]);
    if (!ok) { PyErr_SetString(PyExc_IndexError, "windows: a window lies outside the data"); return NULL; } if (r) return PyErr_NoMemory(); Py_RETURN_NONE;
}
/* fading(op, n, x, y, out, alpha, adjust, skip, need, bias): weights that shrink by 1 - alpha. op 0 mean, 1 sum, 2 covariance of x and y. skip: rows without a number do not count */
static PyObject *py_fading(PyObject *self, PyObject *args) {
    int op, adjust, skip, bias; S n; double alpha, need; PyObject *o[3]; Py_buffer v[3]; if (!PyArg_ParseTuple(args, "inOOOdiidi", &op, &n, &o[0], &o[1], &o[2], &alpha, &adjust, &skip, &need, &bias)) return NULL;
    for (int i = 0; i < 3; i++) if (getbuf(o[i], &v[i], n * 8, i == 2, "fading") < 0) { while (i--) PyBuffer_Release(&v[i]); return NULL; }
    const double *x = v[0].buf, *y = v[1].buf, f = 1 - alpha, add = adjust ? 1 : alpha; double *out = v[2].buf;
    Py_BEGIN_ALLOW_THREADS
    double old = 1, mx = 0, my = 0, c = 0, w = 1, w2 = 1, m = 0;
    for (S i = 0; i < n; i++) { const double a = x[i], b = y[i]; const int is = a == a && b == b;
        if (m > 0) { if (is || !skip) { old *= f; w *= f; w2 *= f * f; if (op == 1) mx *= f; }
            if (is) { if (op == 1) mx += a; else { const double t = old + add, g = add / t, dx = a - mx, dy = b - my;
                mx += dx * g; my += dy * g; if (op == 2) c = (1 - g) * (c + g * dx * dy); old = t; w += add; w2 += add * add; if (!adjust) { w /= old; w2 /= old * old; old = 1; } } } }
        else if (is) { mx = a; my = b; }
        m += is; if (m < need || m == 0) out[i] = NAN; else if (op < 2) out[i] = mx; else if (bias) out[i] = c; else { const double d = w * w - w2; out[i] = d > 0 ? w * w / d * c : NAN; } }
    Py_END_ALLOW_THREADS
    for (int i = 0; i < 3; i++) PyBuffer_Release(&v[i]); Py_RETURN_NONE;
}

/* ── interpolation ─────────────────────────────────────────────────────────
 * bsp(op, nt, k, nu, extra, t, nx, x, m, c, out): splines on the knots t of degree k, their nu-th derivative. op 0: values with coefficients c (n x m); op 1: the k + 1 basis
 * functions that are not 0 at every x, with the number of the first one in c (int64). extra 0: NaN outside. */
static S knot_at(const double *t, S lo, S hi, double x, S g) {   /* lo <= g < hi, the last g with t[g] <= x, inside the range */
    if (g < lo || g >= hi) g = lo; if (t[g] <= x && (x < t[g + 1] || g == hi - 1)) return g; if (g + 1 < hi && t[g + 1] <= x && (x < t[g + 2] || g + 2 == hi)) return g + 1;
    S a = lo, b = hi; while (b - a > 1) { const S c = (a + b) / 2; if (t[c] <= x) a = c; else b = c; } return a;
}
static void bsp_basis(const double *t, S l, int k, int nu, double x, double *h) {
    double g[32]; h[0] = 1; for (int j = 1; j <= k; j++) { memcpy(g, h, (size_t)j * 8); h[0] = 0;
        for (int n = 1; n <= j; n++) { const double b = t[l + n], a = t[l + n - j]; if (a == b) { h[n] = 0; continue; }
            if (j <= k - nu) { const double w = g[n - 1] / (b - a); h[n - 1] += w * (b - x); h[n] = w * (x - a); } else { const double w = j * g[n - 1] / (b - a); h[n - 1] -= w; h[n] = w; } } }
}
static PyObject *py_bsp(PyObject *self, PyObject *args) {
    int op, k, nu, extra; S nt, nx, m; PyObject *o[4]; Py_buffer v[4]; if (!PyArg_ParseTuple(args, "iniiiOnOnOO", &op, &nt, &k, &nu, &extra, &o[0], &nx, &o[1], &m, &o[2], &o[3])) return NULL;
    const S n = nt - k - 1; if (k < 0 || k > 30 || nu < 0 || n < k + 1) { PyErr_SetString(PyExc_ValueError, "bsp: wrong arguments"); return NULL; }
    const S need[4] = {nt * 8, nx * 8, (op ? nx : n * m) * 8, (op ? nx * (k + 1) : nx * m) * 8}; for (int i = 0; i < 4; i++) if (getbuf(o[i], &v[i], need[i], i == 3 || (i == 2 && op), "bsp") < 0) { while (i--) PyBuffer_Release(&v[i]); return NULL; }
    const double *t = v[0].buf, *x = v[1].buf, *c = v[2].buf; double *out = v[3].buf; int64_t *at = v[2].buf;
    Py_BEGIN_ALLOW_THREADS S l = k; double h[32];
    for (S i = 0; i < nx; i++) { const double z = x[i]; double *r = out + i * (op ? k + 1 : m); const S w = op ? k + 1 : m;
        if (z != z || (!extra && (z < t[k] || z > t[n]))) { for (S j = 0; j < w; j++) r[j] = NAN; if (op) at[i] = 0; continue; }
        l = knot_at(t, k, n, z, l); if (nu > k) { for (S j = 0; j < w; j++) r[j] = 0; if (op) at[i] = l - k; continue; }
        bsp_basis(t, l, k, nu, z, h); if (op) { at[i] = l - k; memcpy(r, h, (size_t)(k + 1) * 8); continue; }
        const double *q = c + (l - k) * m; if (m == 1) { double s = 0; for (int j = 0; j <= k; j++) s += h[j] * q[j]; *r = s; continue; }
        for (S j = 0; j < m; j++) r[j] = h[0] * q[j]; for (int p = 1; p <= k; p++) { const double *u = q + p * m, f = h[p]; for (S j = 0; j < m; j++) r[j] += f * u[j]; } }
    Py_END_ALLOW_THREADS for (int i = 0; i < 4; i++) PyBuffer_Release(&v[i]); Py_RETURN_NONE;
}
/* ppval(k, n, m, c (k x n x m, highest power first), b (n + 1 edges, rising or falling), nx, x, nu, extra, out) */
static PyObject *py_ppval(PyObject *self, PyObject *args) {
    int nu, extra; S k, n, m, nx; PyObject *o[4]; Py_buffer v[4]; if (!PyArg_ParseTuple(args, "nnnOOnOiiO", &k, &n, &m, &o[0], &o[1], &nx, &o[2], &nu, &extra, &o[3])) return NULL;
    const S need[4] = {k * n * m * 8, (n + 1) * 8, nx * 8, nx * m * 8}; if (k < 1 || n < 1 || nu < 0) { PyErr_SetString(PyExc_ValueError, "ppval: wrong arguments"); return NULL; }
    for (int i = 0; i < 4; i++) if (getbuf(o[i], &v[i], need[i], i == 3, "ppval") < 0) { while (i--) PyBuffer_Release(&v[i]); return NULL; }
    double *f = malloc((size_t)k * 8); const double *c = v[0].buf, *b = v[1].buf, *x = v[2].buf; double *out = v[3].buf; if (f) { Py_BEGIN_ALLOW_THREADS
        for (S p = 0; p < k; p++) { double w = 1; for (int j = 0; j < nu; j++) w *= (double)(p - j); f[k - 1 - p] = p < nu ? 0 : w; }     /* what the derivative makes of each power */
        const int up = b[n] >= b[0]; S g = 0; const S top = k - nu;
        for (S i = 0; i < nx; i++) { const double z = x[i]; double *r = out + i * m; if (z != z || (!extra && (up ? z < b[0] || z > b[n] : z > b[0] || z < b[n]))) { for (S j = 0; j < m; j++) r[j] = NAN; continue; }
            if (up) { if (!(b[g] <= z && (z < b[g + 1] || g == n - 1))) { S p = 0, q = n; while (q - p > 1) { const S e = (p + q) / 2; if (b[e] <= z) p = e; else q = e; } g = p; } }
            else if (!(b[g] >= z && (z > b[g + 1] || g == n - 1))) { S p = 0, q = n; while (q - p > 1) { const S e = (p + q) / 2; if (b[e] >= z) p = e; else q = e; } g = p; }
            const double s = z - b[g]; if (m == 1) { double y = 0; for (S p = 0; p < top; p++) y = y * s + c[p * n + g] * f[p]; *r = y; continue; }
            for (S j = 0; j < m; j++) r[j] = 0; for (S p = 0; p < top; p++) { const double *q = c + (p * n + g) * m, w = f[p]; for (S j = 0; j < m; j++) r[j] = r[j] * s + q[j] * w; } }
        Py_END_ALLOW_THREADS free(f); }
    for (int i = 0; i < 4; i++) PyBuffer_Release(&v[i]); if (!f) return PyErr_NoMemory(); Py_RETURN_NONE;
}
/* bandls(rows, n, w, m, at, A (rows x w), y (rows x m), R (n x w), z (n x m)): least squares with rows of w neighbouring numbers starting at column at[i], at not falling, by
 * rotations. R holds the triangle, z the solution; returns the sum of squares that is left, or -1 - j when column j has no pivot. A and y are used up. */
static PyObject *py_bandls(PyObject *self, PyObject *args) {
    S rows, n, w, m, bad = -1; double rest = 0; PyObject *o[5]; Py_buffer v[5]; if (!PyArg_ParseTuple(args, "nnnnOOOOO", &rows, &n, &w, &m, &o[0], &o[1], &o[2], &o[3], &o[4])) return NULL;
    const S need[5] = {rows * 8, rows * w * 8, rows * m * 8, n * w * 8, n * m * 8}; for (int i = 0; i < 5; i++) if (getbuf(o[i], &v[i], need[i], i > 0, "bandls") < 0) { while (i--) PyBuffer_Release(&v[i]); return NULL; }
    const int64_t *at = v[0].buf; double *A = v[1].buf, *y = v[2].buf, *R = v[3].buf, *z = v[4].buf; int ok = 1; for (S i = 0; i < rows; i++) if (at[i] < 0 || at[i] >= n || (i && at[i] < at[i - 1])) ok = 0;
    if (ok) { Py_BEGIN_ALLOW_THREADS memset(R, 0, (size_t)(n * w) * 8); memset(z, 0, (size_t)(n * m) * 8);
        for (S i = 0; i < rows; i++) { double *h = A + i * w, *u = y + i * m; for (S p = 0; p < w && at[i] + p < n; p++) { const S j = at[i] + p; const double a = h[p]; if (a == 0) continue;
                double *r = R + j * w, *q = z + j * m; const double d = hypot(a, r[0]), c = r[0] / d, s = a / d; r[0] = d;
                for (S e = 1; e < w - p; e++) { const double f = r[e], g = h[p + e]; r[e] = c * f + s * g; h[p + e] = c * g - s * f; } for (S e = 0; e < m; e++) { const double f = q[e], g = u[e]; q[e] = c * f + s * g; u[e] = c * g - s * f; } }
            for (S e = 0; e < m; e++) rest += u[e] * u[e]; }
        for (S j = n - 1; j >= 0; j--) { const double *r = R + j * w; double *q = z + j * m; if (!(fabs(r[0]) > 1e-300)) { bad = j; break; } for (S e = 1; e < w && j + e < n; e++) for (S g = 0; g < m; g++) q[g] -= r[e] * z[(j + e) * m + g]; for (S g = 0; g < m; g++) q[g] /= r[0]; }
        Py_END_ALLOW_THREADS }
    for (int i = 0; i < 5; i++) PyBuffer_Release(&v[i]); if (!ok) { PyErr_SetString(PyExc_ValueError, "bandls: the rows are not in order"); return NULL; } return PyFloat_FromDouble(bad >= 0 ? -1.0 - (double)bad : rest);
}
/* ctgrad(np, m, xy, ptr, nbr, f (np x m), tol, maxit, g (np x m x 2)): slopes at the corners of a triangulation that make the cubic edges bend least; returns the rounds, 0 without success.
 * cteval(m, nx, tri (nx x 3), nb (nx x 3 corners x 2 : the far corner of each neighbour, NaN where there is none), P (nx x 3 x 2), b (nx x 3), f, g, out) */
static PyObject *py_ctgrad(PyObject *self, PyObject *args) {
    S np, m; double tol; int maxit; PyObject *o[5]; Py_buffer v[5]; if (!PyArg_ParseTuple(args, "nnOOOOdiO", &np, &m, &o[0], &o[1], &o[2], &o[3], &tol, &maxit, &o[4])) return NULL;
    const S need[5] = {np * 16, (np + 1) * 8, 0, np * m * 8, np * m * 16}; for (int i = 0; i < 5; i++) if (getbuf(o[i], &v[i], need[i], i == 4, "ctgrad") < 0) { while (i--) PyBuffer_Release(&v[i]); return NULL; }
    const double *P = v[0].buf, *f = v[3].buf; double *g = v[4].buf; const int64_t *ptr = v[1].buf, *nbr = v[2].buf; int done = 0, most = 1;
    if (ptr[np] * 8 > v[2].len) most = 0; else { Py_BEGIN_ALLOW_THREADS memset(g, 0, (size_t)(np * m) * 16);
        for (S q = 0; q < m; q++) { int it; for (it = 1; it <= maxit; it++) { double err = 0; for (S i = 0; i < np; i++) { double a = 0, b = 0, d = 0, s0 = 0, s1 = 0;
                    for (int64_t e = ptr[i]; e < ptr[i + 1]; e++) { const S j = (S)nbr[e]; const double x = P[2 * j] - P[2 * i], y = P[2 * j + 1] - P[2 * i + 1], L = sqrt(x * x + y * y), L3 = L * L * L, w = 6 * (f[i * m + q] - f[j * m + q]) + 2 * (g[(j * m + q) * 2] * x + g[(j * m + q) * 2 + 1] * y);
                        a += 4 * x * x / L3; b += 4 * x * y / L3; d += 4 * y * y / L3; s0 += (w * x) / L3; s1 += (w * y) / L3; }
                    const double det = a * d - b * b, r0 = (d * s0 - b * s1) / det, r1 = (-b * s0 + a * s1) / det, h0 = g[(i * m + q) * 2] + r0, h1 = g[(i * m + q) * 2 + 1] + r1; g[(i * m + q) * 2] = -r0; g[(i * m + q) * 2 + 1] = -r1;
                    double c = fmax(fabs(h0), fabs(h1)); c /= fmax(1.0, fmax(fabs(r0), fabs(r1))); if (c > err) err = c; }
                if (err < tol) break; } if (it > maxit) done++; else if (it > most) most = it; }
        Py_END_ALLOW_THREADS }
    for (int i = 0; i < 5; i++) PyBuffer_Release(&v[i]); return PyLong_FromLong(done ? 0 : most);
}
static PyObject *py_cteval(PyObject *self, PyObject *args) {
    S m, nx; PyObject *o[7]; Py_buffer v[7]; if (!PyArg_ParseTuple(args, "nnOOOOOOO", &m, &nx, &o[0], &o[1], &o[2], &o[3], &o[4], &o[5], &o[6])) return NULL;
    const S need[7] = {nx * 24, nx * 48, nx * 48, nx * 24, 0, 0, nx * m * 8}; for (int i = 0; i < 7; i++) if (getbuf(o[i], &v[i], need[i], i == 6, "cteval") < 0) { while (i--) PyBuffer_Release(&v[i]); return NULL; }
    const int64_t *tri = v[0].buf; const double *N = v[1].buf, *Q = v[2].buf, *B = v[3].buf, *F = v[4].buf, *G = v[5].buf; double *out = v[6].buf; const S top = v[4].len / 8 / (m ? m : 1); int ok = v[5].len >= v[4].len * 2; for (S i = 0; i < 3 * nx; i++) if (tri[i] < 0 || tri[i] >= top) ok = 0;
    if (ok) { Py_BEGIN_ALLOW_THREADS
        for (S i = 0; i < nx; i++) { const double *p = Q + i * 6, *b = B + i * 3, e12x = p[2] - p[0], e12y = p[3] - p[1], e23x = p[4] - p[2], e23y = p[5] - p[3], e31x = p[0] - p[4], e31y = p[1] - p[5]; double g[3];
            for (int k = 0; k < 3; k++) { const double *z = N + i * 6 + 2 * k; if (z[0] != z[0]) { g[k] = -0.5; continue; }      /* towards the centre of the neighbouring triangle, in the coordinates of this one */
                const int a = (k + 1) % 3, c = (k + 2) % 3; const double cx = (p[2 * a] + p[2 * c] + z[0]) / 3, cy = (p[2 * a + 1] + p[2 * c + 1] + z[1]) / 3, det = (p[0] - p[4]) * (p[3] - p[5]) - (p[2] - p[4]) * (p[1] - p[5]); double q[3];
                q[0] = ((p[3] - p[5]) * (cx - p[4]) - (p[2] - p[4]) * (cy - p[5])) / det; q[1] = (-(p[1] - p[5]) * (cx - p[4]) + (p[0] - p[4]) * (cy - p[5])) / det; q[2] = 1 - q[0] - q[1];
                g[k] = (2 * q[c] + q[a] - 1) / (2 - 3 * q[c] - 3 * q[a]); }
            double lo = b[0] < b[1] ? b[0] : b[1]; if (b[2] < lo) lo = b[2]; const double b1 = b[0] - lo, b2 = b[1] - lo, b3 = b[2] - lo, b4 = 3 * lo;
            for (S j = 0; j < m; j++) { const S A = tri[3 * i] * m + j, Bb = tri[3 * i + 1] * m + j, C = tri[3 * i + 2] * m + j; const double f1 = F[A], f2 = F[Bb], f3 = F[C], *g1 = G + 2 * A, *g2 = G + 2 * Bb, *g3 = G + 2 * C;
                const double d12 = g1[0] * e12x + g1[1] * e12y, d21 = -(g2[0] * e12x + g2[1] * e12y), d23 = g2[0] * e23x + g2[1] * e23y, d32 = -(g3[0] * e23x + g3[1] * e23y), d31 = g3[0] * e31x + g3[1] * e31y, d13 = -(g1[0] * e31x + g1[1] * e31y);
                const double c3000 = f1, c2100 = (d12 + 3 * c3000) / 3, c2010 = (d13 + 3 * c3000) / 3, c0300 = f2, c1200 = (d21 + 3 * c0300) / 3, c0210 = (d23 + 3 * c0300) / 3, c0030 = f3, c1020 = (d31 + 3 * c0030) / 3, c0120 = (d32 + 3 * c0030) / 3,
                    c2001 = (c2100 + c2010 + c3000) / 3, c0201 = (c1200 + c0300 + c0210) / 3, c0021 = (c1020 + c0120 + c0030) / 3;
                const double c0111 = (g[0] * (-c0300 + 3 * c0210 - 3 * c0120 + c0030) + (-c0300 + 2 * c0210 - c0120 + c0021 + c0201)) / 2, c1011 = (g[1] * (-c0030 + 3 * c1020 - 3 * c2010 + c3000) + (-c0030 + 2 * c1020 - c2010 + c2001 + c0021)) / 2,
                    c1101 = (g[2] * (-c3000 + 3 * c2100 - 3 * c1200 + c0300) + (-c3000 + 2 * c2100 - c1200 + c2001 + c0201)) / 2, c1002 = (c1101 + c1011 + c2001) / 3, c0102 = (c1101 + c0111 + c0201) / 3, c0012 = (c1011 + c0111 + c0021) / 3, c0003 = (c1002 + c0102 + c0012) / 3;
                out[i * m + j] = b1 * b1 * b1 * c3000 + 3 * b1 * b1 * b2 * c2100 + 3 * b1 * b1 * b3 * c2010 + 3 * b1 * b1 * b4 * c2001 + 3 * b1 * b2 * b2 * c1200 + 6 * b1 * b2 * b4 * c1101 + 3 * b1 * b3 * b3 * c1020 + 6 * b1 * b3 * b4 * c1011 + 3 * b1 * b4 * b4 * c1002
                    + b2 * b2 * b2 * c0300 + 3 * b2 * b2 * b3 * c0210 + 3 * b2 * b2 * b4 * c0201 + 3 * b2 * b3 * b3 * c0120 + 6 * b2 * b3 * b4 * c0111 + 3 * b2 * b4 * b4 * c0102 + b3 * b3 * b3 * c0030 + 3 * b3 * b3 * b4 * c0021 + 3 * b3 * b4 * b4 * c0012 + b4 * b4 * b4 * c0003; } }
        Py_END_ALLOW_THREADS }
    for (int i = 0; i < 7; i++) PyBuffer_Release(&v[i]); if (!ok) { PyErr_SetString(PyExc_IndexError, "cteval: a corner that does not exist"); return NULL; } Py_RETURN_NONE;
}

static PyMethodDef methods[] = {{"bsp", py_bsp, METH_VARARGS, "Splines on knots."}, {"ppval", py_ppval, METH_VARARGS, "Piecewise polynomials."}, {"bandls", py_bandls, METH_VARARGS, "Least squares with banded rows."}, {"ctgrad", py_ctgrad, METH_VARARGS, "Slopes for smooth surfaces over triangles."}, {"cteval", py_cteval, METH_VARARGS, "Smooth surfaces over triangles."}, {"windows", py_windows, METH_VARARGS, "Statistics of moving windows."}, {"fading", py_fading, METH_VARARGS, "Statistics whose weights fade."}, {"dct", py_dct, METH_VARARGS, "The parts of cosine and sine transforms around the Fourier transform."}, {"linkage", py_linkage, METH_VARARGS, "Hierarchical clustering."}, {"hier", py_hier, METH_VARARGS, "What follows from a tree of clusters."}, {"sosfilt", py_sosfilt, METH_VARARGS, "Second-order sections."}, {"maxima", py_maxima, METH_VARARGS, "Local maxima."}, {"firdn", py_firdn, METH_VARARGS, "Filters by several phases, keeping some of the outputs."}, {"prominence", py_prominence, METH_VARARGS, "Prominences of peaks."}, {"peakwidth", py_peakwidth, METH_VARARGS, "Widths of peaks."}, {"smap", py_smap, METH_VARARGS, "A special function, element by element."}, {"schur", py_schur, METH_VARARGS, "Schur form."}, {"ztri", py_ztri, METH_VARARGS, "Triangular complex matrices: Sylvester equations, square roots, QZ."}, {"zlu", py_zlu, METH_VARARGS, "Complex LU: solves and returns the determinant."},
    {"lfilter", py_lfilter, METH_VARARGS, "Recursive filter."}, {"corr1d", py_corr1d, METH_VARARGS, "Correlation along rows."}, {"neighbours", py_neighbours, METH_VARARGS, "Weighted sums or ranks of neighbours."}, {"label", py_label, METH_VARARGS, "Connected components."},
    {"edt", py_edt, METH_VARARGS, "Exact squared Euclidean distances."}, {"spline_filter", py_spline_filter, METH_VARARGS, "Spline coefficients."}, {"spline_eval", py_spline_eval, METH_VARARGS, "Splines at any points."}, {NULL, NULL, 0, NULL}};
static struct PyModuleDef mod = {PyModuleDef_HEAD_INIT, "_vp_sci", "Numerical core of vectorphile.scipy.", -1, methods};
PyMODINIT_FUNC PyInit__vp_sci(void) { return PyModule_Create(&mod); }
