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
static const struct { const char *name; int n; void *f; } FN[] = {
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
static PyObject *py_corr1d(PyObject *self, PyObject *args) {   /* corr1d(rows, n, m, x, w, y): y[r, i] = sum_k w[k] x[r, i + k], x has n + m - 1 columns */
    S rows, n, m; PyObject *ox, *ow, *oy; Py_buffer x, w, y; if (!PyArg_ParseTuple(args, "nnnOOO", &rows, &n, &m, &ox, &ow, &oy)) return NULL;
    if (getbuf(ox, &x, rows * (n + m - 1) * 8, 0, "x") < 0) return NULL; if (getbuf(ow, &w, m * 8, 0, "w") < 0) { PyBuffer_Release(&x); return NULL; } if (getbuf(oy, &y, rows * n * 8, 1, "y") < 0) { PyBuffer_Release(&x); PyBuffer_Release(&w); return NULL; }
    const double *X = x.buf, *W = w.buf; double *Y = y.buf;
    Py_BEGIN_ALLOW_THREADS
    S r;
#pragma omp parallel for if (rows * n * m > 100000)
    for (r = 0; r < rows; r++) { const double *p = X + r * (n + m - 1); double *q = Y + r * n; memset(q, 0, n * 8); for (S k = 0; k < m; k++) { double c = W[k]; if (c != 0) for (S i = 0; i < n; i++) q[i] += c * p[i + k]; } }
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
#pragma omp parallel if (n * m > 50000)
    { double *t = rank >= 0 ? malloc(m * 8) : NULL; if (rank >= 0 && !t) bad = 1; else {
        S l;
#pragma omp for schedule(static)
        for (l = 0; l < lines; l++) { S at = start, q = l, st = nd ? (S)ps[nd - 1] : 1; for (int i = nd - 2; i >= 0; i--) { at += (q % (S)sh[i]) * st; q /= (S)sh[i]; st *= (S)ps[i]; }
            double *out = Y + l * last; const double *in = X + at;
            if (rank < 0) { memset(out, 0, last * 8); for (S k = 0; k < m; k++) { double c = W ? W[k] : 1; const double *v = in + of[k]; if (c != 0) for (S j = 0; j < last; j++) out[j] += c * v[j]; } }
            else if (rank == 0 || rank == m - 1) { for (S j = 0; j < last; j++) out[j] = rank && m > 1 ? -INFINITY : INFINITY; for (S k = 0; k < m; k++) { double c = W ? W[k] : 0; const double *v = in + of[k]; if (rank && m > 1) for (S j = 0; j < last; j++) { double e = v[j] + c; if (e > out[j]) out[j] = e; } else for (S j = 0; j < last; j++) { double e = v[j] + c; if (e < out[j]) out[j] = e; } } }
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

static PyMethodDef methods[] = {{"smap", py_smap, METH_VARARGS, "A special function, element by element."}, {"schur", py_schur, METH_VARARGS, "Schur form."}, {"ztri", py_ztri, METH_VARARGS, "Triangular complex matrices: Sylvester equations, square roots, QZ."}, {"zlu", py_zlu, METH_VARARGS, "Complex LU: solves and returns the determinant."},
    {"lfilter", py_lfilter, METH_VARARGS, "Recursive filter."}, {"corr1d", py_corr1d, METH_VARARGS, "Correlation along rows."}, {"neighbours", py_neighbours, METH_VARARGS, "Weighted sums or ranks of neighbours."}, {"label", py_label, METH_VARARGS, "Connected components."},
    {"edt", py_edt, METH_VARARGS, "Exact squared Euclidean distances."}, {"spline_filter", py_spline_filter, METH_VARARGS, "Spline coefficients."}, {"spline_eval", py_spline_eval, METH_VARARGS, "Splines at any points."}, {NULL, NULL, 0, NULL}};
static struct PyModuleDef mod = {PyModuleDef_HEAD_INIT, "_vp_sci", "Numerical core of vectorphile.scipy.", -1, methods};
PyMODINIT_FUNC PyInit__vp_sci(void) { return PyModule_Create(&mod); }
