/* More of scipy.special, included by vp_sci.c: elliptic integrals in Carlson's form, integrals of sines and exponentials, Struve and Kelvin functions,
 * the Faddeeva function, noncentral distributions and the inverses of distribution functions in their parameters. */
static double max3(double a, double b, double c) { a = a > b ? a : b; return a > c ? a : c; }

/* ---------------------------------------------------------------- Carlson's integrals, by duplication */
static double elliprc(double x, double y) {
    if (x != x || y != y || x < 0 || y == 0) return x != x || y != y || x < 0 ? NAN : INFINITY; if (y < 0) return sqrt(x / (x - y)) * elliprc(x - y, -y); if (x == INFINITY || y == INFINITY) return 0;
    double a0 = (x + 2 * y) / 3, a = a0, q = fabs(a0 - x) * 500, f = 1, d = y - a0;
    for (int i = 0; i < 200 && q * f >= fabs(a); i++) { double l = 2 * sqrt(x) * sqrt(y) + y; a = (a + l) / 4; x = (x + l) / 4; y = (y + l) / 4; f /= 4; }
    double s = d * f / a; return (1 + s * s * (0.3 + s * (1.0 / 7 + s * (0.375 + s * (9.0 / 22 + s * (159.0 / 208 + s * 1.125)))))) / sqrt(a);
}
static double elliprf(double x, double y, double z) {
    if (x != x || y != y || z != z || x < 0 || y < 0 || z < 0) return NAN; if ((x == 0) + (y == 0) + (z == 0) > 1) return INFINITY; if (x == INFINITY || y == INFINITY || z == INFINITY) return 0;
    double a0 = (x + y + z) / 3, a = a0, q = max3(fabs(a0 - x), fabs(a0 - y), fabs(a0 - z)) * 400, f = 1, dx = a0 - x, dy = a0 - y;
    for (int i = 0; i < 600 && q * f >= a; i++) { double u = sqrt(x), v = sqrt(y), w = sqrt(z), l = u * v + u * w + v * w; a = (a + l) / 4; x = (x + l) / 4; y = (y + l) / 4; z = (z + l) / 4; f /= 4; }
    double X = dx * f / a, Y = dy * f / a, Z = -X - Y, e = X * Y - Z * Z, g = X * Y * Z;
    return (1 - e / 10 + g / 14 + e * e / 24 - 3 * e * g / 44 - 5 * e * e * e / 208 + 3 * g * g / 104 + e * e * g / 16) / sqrt(a);
}
static double e5(double a, double f, double E2, double E3, double E4, double E5) {
    return f / (a * sqrt(a)) * (1 - 3 * E2 / 14 + E3 / 6 + 9 * E2 * E2 / 88 - 3 * E4 / 22 - 9 * E2 * E3 / 52 + 3 * E5 / 26 - E2 * E2 * E2 / 16 + 3 * E3 * E3 / 40 + 3 * E2 * E4 / 20 + 45 * E2 * E2 * E3 / 272 - 9 * (E3 * E4 + E2 * E5) / 68);
}
static double elliprd(double x, double y, double z) {
    if (x != x || y != y || z != z || x < 0 || y < 0 || z < 0) return NAN; if (z == 0 || (x == 0 && y == 0)) return INFINITY; if (x == INFINITY || y == INFINITY || z == INFINITY) return 0;
    double a0 = (x + y + 3 * z) / 5, a = a0, q = max3(fabs(a0 - x), fabs(a0 - y), fabs(a0 - z)) * 500, f = 1, s = 0, dx = a0 - x, dy = a0 - y;
    for (int i = 0; i < 600 && q * f >= a; i++) { double u = sqrt(x), v = sqrt(y), w = sqrt(z), l = u * v + u * w + v * w; s += f / (w * (z + l)); a = (a + l) / 4; x = (x + l) / 4; y = (y + l) / 4; z = (z + l) / 4; f /= 4; }
    double X = dx * f / a, Y = dy * f / a, Z = -(X + Y) / 3, p = X * Y, z2 = Z * Z; return e5(a, f, p - 6 * z2, (3 * p - 8 * z2) * Z, 3 * (p - z2) * z2, p * z2 * Z) + 3 * s;
}
static double elliprj(double x, double y, double z, double p) {
    if (x != x || y != y || z != z || p != p || x < 0 || y < 0 || z < 0) return NAN; if (p == 0 || (x == 0) + (y == 0) + (z == 0) > 1) return p == 0 ? INFINITY : INFINITY;
    if (x == INFINITY || y == INFINITY || z == INFINITY || fabs(p) == INFINITY) return 0;
    if (p < 0) { double t; if (x > y) { t = x; x = y; y = t; } if (y > z) { t = y; y = z; z = t; } if (x > y) { t = x; x = y; y = t; }
        double q = -p, r = (z * (x + y + q) - x * y) / (z + q); return ((r - z) * elliprj(x, y, z, r) - 3 * elliprf(x, y, z) + 3 * sqrt(x * y * z / (x * y + r * q)) * elliprc(x * y + r * q, r * q)) / (z + q); }
    double a0 = (x + y + z + 2 * p) / 5, a = a0, dl = (p - x) * (p - y) * (p - z), q = max3(max3(fabs(a0 - x), fabs(a0 - y), fabs(a0 - z)), fabs(a0 - p), 0) * 500, f = 1, s = 0, dx = a0 - x, dy = a0 - y, dz = a0 - z;
    for (int i = 0; i < 600 && q * f >= a; i++) { double u = sqrt(x), v = sqrt(y), w = sqrt(z), r = sqrt(p), l = u * v + u * w + v * w, d = (r + u) * (r + v) * (r + w); s += f / d * elliprc(1, 1 + f * f * f * dl / (d * d));
        a = (a + l) / 4; x = (x + l) / 4; y = (y + l) / 4; z = (z + l) / 4; p = (p + l) / 4; f /= 4; }
    double X = dx * f / a, Y = dy * f / a, Z = dz * f / a, P = -(X + Y + Z) / 2, m = X * Y * Z, E2 = X * Y + X * Z + Y * Z - 3 * P * P;
    return e5(a, f, E2, m + 2 * E2 * P + 4 * P * P * P, (2 * m + E2 * P + 3 * P * P * P) * P, m * P * P) + 6 * s;
}
static double elliprg(double x, double y, double z) {
    double t; if (x != x || y != y || z != z || x < 0 || y < 0 || z < 0) return NAN; if (x > y) { t = x; x = y; y = t; } if (y > z) { t = y; y = z; z = t; } if (x > y) { t = x; x = y; y = t; }
    if (z == INFINITY) return INFINITY; if (y == 0) return sqrt(z) / 2;
    return 0.5 * (y * elliprf(x, y, z) - (x - y) * (z - y) * elliprd(x, z, y) / 3 + sqrt(x * z / y));
}
static double ellipkinc(double f, double m) {
    if (f != f || m != m || m > 1) return NAN; if (fabs(f) == INFINITY) return f; double n = floor(f / M_PI + 0.5), r = f - n * M_PI, s = sin(r), c = cos(r); if (m == 1 && n != 0) return copysign(INFINITY, f);
    double v = s * elliprf(c * c, 1 - m * s * s, 1); return n == 0 ? v : v + 2 * n * ellipk(m);
}
static double ellipeinc(double f, double m) {
    if (f != f || m != m || m > 1) return NAN; if (fabs(f) == INFINITY) return f; double n = floor(f / M_PI + 0.5), r = f - n * M_PI, s = sin(r), c = cos(r), y = 1 - m * s * s;
    double v = m == 1 ? s : s * elliprf(c * c, y, 1) - m * s * s * s / 3 * elliprd(c * c, y, 1); return n == 0 ? v : v + 2 * n * ellipe(m);
}
static double agm(double a, double b) {
    if (a != a || b != b) return NAN; if ((a < 0) != (b < 0) && a != 0 && b != 0) return NAN; if (a == 0 || b == 0) return fabs(a) == INFINITY || fabs(b) == INFINITY ? NAN : 0; if (a == b) return a;
    double s = a < 0 ? -1 : 1; a = fabs(a); b = fabs(b); for (int i = 0; i < 60 && fabs(a - b) > 1e-16 * a; i++) { double t = 0.5 * (a + b); b = sqrt(a) * sqrt(b); a = t; } return s * a;
}

/* ---------------------------------------------------------------- integrals of sin, cos, exp and log */
static void lentz(double br, double bi, double (*num)(int), double step, double *hr, double *hi) {   /* 1/(b + a1/(b+step + a2/(...))) */
    double n = br * br + bi * bi, dr = br / n, di = -bi / n, cr = 1e300, ci = 0; *hr = dr; *hi = di;
    for (int i = 1; i < 100000; i++) { double a = num(i); br += step; double tr = a * dr + br, ti = a * di + bi; n = tr * tr + ti * ti; dr = tr / n; di = -ti / n; n = cr * cr + ci * ci; tr = br + a * cr / n; ti = bi - a * ci / n; cr = tr; ci = ti;
        double pr = cr * dr - ci * di, pi = cr * di + ci * dr; tr = *hr * pr - *hi * pi; *hi = *hr * pi + *hi * pr; *hr = tr; if (fabs(pr - 1) + fabs(pi) < 1e-16) break; }
}
static double num_e1(int i) { return -(double)i * i; }
static double num_fr(int i) { return -(2.0 * i - 1) * (2 * i); }
#define EULER 0.577215664901532860606512090082402431
static void sincosint(double x, double *si, double *ci) {
    double t = fabs(x); if (x != x) { *si = *ci = NAN; return; } if (t == INFINITY) { *si = copysign(M_PI / 2, x); *ci = x > 0 ? 0 : NAN; return; }
    if (t > 2) { double r, i, c = cos(t), s = sin(t); if (t > 1e8) { *si = copysign(M_PI / 2 - c / t, x); *ci = s / t; } else { lentz(1, t, num_e1, 2, &r, &i); *ci = -(c * r + s * i); *si = copysign(M_PI / 2 + (c * i - s * r), x); } }
    else { double a = t, s = t, b = 1, c = 0; for (int k = 1; k < 40; k++) { b *= -t * t / ((2 * k - 1) * (2.0 * k)); c += b / (2 * k); a *= -t * t / ((2.0 * k) * (2 * k + 1)); s += a / (2 * k + 1); } *si = copysign(s, x); *ci = t == 0 ? -INFINITY : EULER + log(t) + c; }
    if (x < 0) *ci = NAN;
}
static double sici_s(double x) { double s, c; sincosint(x, &s, &c); return s; }
static double sici_c(double x) { double s, c; sincosint(x, &s, &c); return c; }
static double shi(double x) { double t = fabs(x); if (t > 20) return copysign(0.5 * (expi(t) + exp1(t)), x); double a = x, s = x; for (int k = 1; k < 60; k++) { a *= x * x / ((2.0 * k) * (2 * k + 1)); s += a / (2 * k + 1); } return s; }
static double chi(double x) { double t = fabs(x); if (t == 0) return -INFINITY; if (t > 20) return 0.5 * (expi(t) - exp1(t)); double b = 1, c = 0; for (int k = 1; k < 60; k++) { b *= x * x / ((2 * k - 1) * (2.0 * k)); c += b / (2 * k); } return EULER + log(t) + c; }
static double li2(double w) { double s = 0, p = 1; for (int k = 1; k < 70; k++) { p *= w; s += p / ((double)k * k); } return s; }
static double spence(double x) {
    if (x != x || x < 0) return NAN; if (x == 1) return 0; if (x == 0) return M_PI * M_PI / 6; if (x == INFINITY) return -INFINITY; double l = log(x); if (x > 2) return -0.5 * l * l - spence(1 / x);
    if (x > 1.5) return -0.5 * l * l - li2(1 - 1 / x); if (x < 0.5) return M_PI * M_PI / 6 - l * log1p(-x) - li2(x); return li2(1 - x);
}
static void fresnel_(double x, double *S_, double *C_) {
    double t = fabs(x), q = M_PI / 2 * t * t; if (x != x) { *S_ = *C_ = NAN; return; }
    if (t < 1.5) { double a = t, s = 0, c = t; for (int k = 1; k < 60; k++) { a *= q / k; double u = a / (2 * k + 1); if (k & 1) s += (k >> 1) & 1 ? -u : u; else c += (k >> 1) & 1 ? -u : u; if (u < 1e-18 * t) break; } *S_ = copysign(s, x); *C_ = copysign(c, x); return; }
    if (t > 1e7) { *S_ = copysign(0.5, x); *C_ = copysign(0.5, x); return; }
    double p = M_PI * t * t, r, i, m = fmod(t, 4.0), co = cos(M_PI / 2 * m * m), si = sin(M_PI / 2 * m * m); { double tt = t * t; if (tt < 9e15) { double e = fma(t, t, -tt), w = fmod(tt, 4.0) + e; co = cos(M_PI / 2 * w); si = sin(M_PI / 2 * w); } }
    lentz(1, -p, num_fr, 4, &r, &i);                                                     /* erfc's continued fraction on the diagonal */
    double hr = t * (r + i), hi = t * (i - r), cr = 0.5 * (1 - (co * hr - si * hi)), ci = -0.5 * (co * hi + si * hr); *C_ = copysign(cr - ci, x); *S_ = copysign(cr + ci, x);
}
static double fresnel_s(double x) { double s, c; fresnel_(x, &s, &c); return s; }
static double fresnel_c(double x) { double s, c; fresnel_(x, &s, &c); return c; }

/* ---------------------------------------------------------------- the Faddeeva function w(z) = exp(-z^2) erfc(-iz): the trapezoidal rule with its poles taken out (Al Azah & Chandler-Wilde) */
static void cexp_(double r, double i, double *a, double *b) { double e = exp(r); *a = i == 0 ? e : e * cos(i); *b = i == 0 ? 0 : e * sin(i); }
static void faddeeva(double x, double y, double *a, double *b) {
    if (x != x || y != y) { *a = *b = NAN; return; }
    if (y < 0) { double r, i; faddeeva(-x, -y, &r, &i); double p, q; cexp_((y - x) * (y + x), -2 * x * y, &p, &q); *a = 2 * p - r; *b = 2 * q - i; return; }
    if (x < 0) { faddeeva(-x, y, a, b); *b = -*b; return; }
    if (x > 1e7 || y > 1e7) { double n = hypot(x, y), k = 0.564189583547756286948079451560772586 / n; *a = k * (y / n); *b = k * (x / n); return; }
    const double h = 0.511663353973243870; const int N = 11; double f = x / h - floor(x / h), zr = (x - y) * (x + y), zi = 2 * x * y, sr = 0, si = 0; int mid = y >= (x > M_PI / h ? x : M_PI / h) || !(y < x && f >= 0.25 && f <= 0.75);
    for (int k = mid ? 0 : 1; k <= N; k++) { double t = mid ? (k + 0.5) * h : k * h, e = exp(-t * t), r = zr - t * t, n = r * r + zi * zi; sr += e * r / n; si -= e * zi / n; }
    double c = 2 * h / M_PI; *a = -c * (x * si + y * sr); *b = c * (x * sr - y * si);          /* times 2 i h z / pi */
    if (!mid) { double n = x * x + y * y; *a += h / M_PI * y / n; *b += h / M_PI * x / n; }
    if (y >= (x > M_PI / h ? x : M_PI / h)) return;
    double pr, pi, er, ei; cexp_(-zr, -zi, &pr, &pi); cexp_(2 * M_PI * y / h, -2 * M_PI * x / h, &er, &ei); if (mid) { er = 1 + er; } else { er = 1 - er; ei = -ei; }
    double n = er * er + ei * ei; *a += 2 * (pr * er + pi * ei) / n; *b += 2 * (pi * er - pr * ei) / n;
}
static double wofz_r(double x, double y) { double a, b; faddeeva(x, y, &a, &b); return a; }
static double wofz_i(double x, double y) { double a, b; faddeeva(x, y, &a, &b); return b; }
static double erfi_(double x) { return fabs(x) < 27 ? M_2_SQRTPI * exp(x * x) * dawsn(x) : x != x ? x : copysign(INFINITY, x); }
static double voigt(double x, double s, double g) {
    if (s == 0) return g == 0 ? (x == 0 ? INFINITY : 0) : g / (M_PI * (x * x + g * g)); if (g == 0) return 0.398942280401432677939946059934381868 / s * exp(-x * x / (2 * s * s)); return wofz_r(x / s * M_SQRT1_2, g / s * M_SQRT1_2) / (s * 2.50662827463100050241576528481104525);
}

/* ---------------------------------------------------------------- Struve functions: the power series, the series in Bessel functions or the expansion for large x, whichever loses least */
static double struve_any(double v, double x, int mod) {
    if (v != v || x != x) return NAN; double sg = 1; if (x < 0) { if (v != floor(v)) return NAN; sg = fmod(fabs(v), 2) == 1 ? 1 : -1; x = -x; }
    if (x == 0) return v > -1 ? 0 : v == -1 ? M_2_PI : rgamma(v + 1.5) * INFINITY; if (v == -0.5 || (v < 0 && v + 0.5 == floor(v + 0.5))) { double n = -v - 0.5; double r = mod ? iv(n + 0.5, x) : (fmod(n, 2) ? -1 : 1) * jv(n + 0.5, x); return sg * r; }
    double z = x / 2, t = pow(z, v + 1) * M_2_SQRTPI * rgamma(v + 1.5), s = 0, big = 0, best, err;
    if (x > 600 && mod) t = 0;
    for (int m = 0; m < 5000; m++) { s += t; if (fabs(t) > big) big = fabs(t); if (fabs(t) < 1e-17 * fabs(s) && m > z) break; t *= (mod ? z * z : -z * z) / ((m + 1.5) * (m + v + 1.5)); } best = s; err = big * 1e-16 / fabs(s);
    if (!mod && err > 1e-15) {
        double q = sqrt(x / (2 * M_PI)), a = 0, b = 0, p = 1; for (int k = 0; k < 200; k++) { double u = p * jv(k + v + 0.5, x) / (k + 0.5); a += u; if (fabs(u) > b) b = fabs(u); if (k > x / 2 && fabs(u) < 1e-17 * fabs(a)) break; p *= z / (k + 1); } a *= q; b *= q; if (b * 1e-16 / fabs(a) < err) { best = a; err = b * 1e-16 / fabs(a); }
    }
    if (err > 1e-15 || (mod && x > 600)) {
        double u = pow(z, v - 1) * rgamma(v + 0.5) / 1.77245385090551602729816748334114518, a = 0, last = INFINITY; for (int k = 0; k < 200; k++) { if (fabs(u) > last) break; a += u; last = fabs(u); if (last < 1e-17 * fabs(a) || u == 0) break; u *= (mod ? -1 : 1) * (k + 0.5) * (v - k - 0.5) / (z * z); }
        double r = mod ? iv(-v, x) - a : yv(v, x) + a; if (last * 1 / fabs(r) < err || (mod && x > 600)) best = r;
    }
    return sg * best;
}
static double struve(double v, double x) { return struve_any(v, x, 0); }
static double modstruve(double v, double x) { return struve_any(v, x, 1); }

/* ---------------------------------------------------------------- Kelvin functions: I and K of order 0 and 1 on the diagonal z = x e^{i pi/4}; what = 0..7: ber bei ker kei ber' bei' ker' kei' */
static double kelvin(double what, double x) {
    int w = (int)what, one = w > 3, i = w & 1; double re = 0, im = 0, t = fabs(x), c = t * M_SQRT1_2; if (x != x) return NAN;
    if (!(w & 2)) {
        if (t < 25) { double r = one ? c / 2 : 1, m = one ? c / 2 : 0, q = t * t / 4; for (int k = 1; k < 200; k++) { re += r; im += m; double d = q / ((double)k * (k + one)), u = -m * d; m = r * d; r = u; if (fabs(r) + fabs(m) < 1e-18 * (fabs(re) + fabs(im))) break; } }
        else { double r = 1, m = 0; for (int k = 1; k < 60; k++) { re += r; im += m; double d = -(4.0 * one - (2.0 * k - 1) * (2 * k - 1)) / (k * 8.0 * t) * M_SQRT1_2, u = (r + m) * d; m = (m - r) * d; r = u; if (fabs(r) + fabs(m) < 1e-17) break; }
            double e = exp(c) / sqrt(2 * M_PI * t), a = c - M_PI / 8, p = e * cos(a), q = e * sin(a), u = p * re - q * im; im = p * im + q * re; re = u; }
        if (one) { double u = (re - im) * M_SQRT1_2; im = (re + im) * M_SQRT1_2; re = u; if (x < 0) { re = -re; im = -im; } } return i ? im : re;
    }
    if (x < 0) return NAN; if (x == 0) return w == 2 ? INFINITY : w == 3 ? -M_PI / 4 : w == 6 ? -INFINITY : 0;
    double h = 1.0 / 32; if (t < 2) {                                                    /* K from I and logarithms */
        double q = t * t / 4, l = log(t / 2), r = 1, m = 0, H = 0, a = 0, b = 0, A = 0, B = 0; if (!one) { for (int k = 0; k < 40; k++) { a += r; b += m; A += r * H; B += m * H; double d = q / ((k + 1.0) * (k + 1)), u = -m * d; m = r * d; r = u; H += 1.0 / (k + 1); }
            double L = -(l + EULER), P = -M_PI / 4; re = L * a - P * b + A; im = L * b + P * a + B; return i ? im : re; }
        r = M_SQRT1_2 * t / 2; m = r; double p = -EULER, n = 1 - EULER; for (int k = 0; k < 40; k++) { a += r; b += m; A += r * (p + n); B += m * (p + n); double d = q / ((k + 1.0) * (k + 2)), u = -m * d; m = r * d; r = u; p += 1.0 / (k + 1); n += 1.0 / (k + 2); }
        double P = M_PI / 4, zr = M_SQRT1_2 / t, zi = -zr; re = zr + l * a - P * b - 0.5 * A; im = zi + l * b + P * a - 0.5 * B; }
    else for (int k = 0; k < 2000; k++) { double u = k * h, ch = cosh(u), g = c * ch, e = exp(-g) * (k ? 1 : 0.5) * (one ? ch : 1) * h; re += e * cos(g); im -= e * sin(g); if (g > c + 45) break; }
    if (one) { double u = -(re - im) * M_SQRT1_2; im = -(re + im) * M_SQRT1_2; re = u; } return i ? im : re;
}

/* ---------------------------------------------------------------- confluent functions */
static double hyp0f1(double v, double z) {
    if (v != v || z != z || nonpos_int(v)) return NAN; if (z == 0) return 1; if (fabs(z) < 1 + fabs(v) || (z > 0 && z < 100)) { double t = 1, s = 1; for (int k = 0; k < 1000; k++) { t *= z / ((v + k) * (k + 1)); s += t; if (fabs(t) < 1e-17 * fabs(s)) break; } return s; }
    double q = sqrt(fabs(z)), a = (1 - v) * log(q) + lgam(v), sg = gammasgn(v); if (z > 0) return sg * exp(a + 2 * q) * ive(v - 1, 2 * q); return sg * exp(a) * jv(v - 1, 2 * q);
}
static double hyperu(double a, double b, double x) {
    if (a != a || b != b || x != x || x < 0) return NAN; if (a == 0) return 1; if (x == 0) return b >= 1 ? INFINITY : tgamma(1 - b) * rgamma(a - b + 1);
    if (a < 0 && a == floor(a)) { int n = (int)-a; double p = 1, q = x - b; if (n > 0) for (int k = 1; k < n; k++) { double t = (x - b - 2 * k) * q - k * (b + k - 1) * p; p = q; q = t; } return q; }
    if (a < 0 && a - b + 1 > 0) return pow(x, 1 - b) * hyperu(a - b + 1, 2 - b, x); if (a < 0 && a - b + 1 == floor(a - b + 1)) return pow(x, 1 - b) * hyperu(a - b + 1, 2 - b, x);
    if (a < 0) { double c = a - floor(a), hi = hyperu(c + 1, b, x), u = hyperu(c, b, x); for (; c > a + 0.5; c -= 1) { double t = -(b - 2 * c - x) * u - c * (c - b + 1) * hi; hi = u; u = t; } return u; }
    double s = 0, h = 1.0 / 32, sc = x > 1 ? 1 / x : 1, top = -INFINITY; for (int k = -260; k <= 260; k++) { double e = k * h, l = M_PI / 2 * sinh(e) , t = sc * exp(l); double g = a * (l + log(sc)) - x * t + (b - a - 1) * log1p(t); if (g > top) top = g; }
    for (int k = -260; k <= 260; k++) { double e = k * h, l = M_PI / 2 * sinh(e), t = sc * exp(l), g = a * (l + log(sc)) - x * t + (b - a - 1) * log1p(t) - top; if (g > -745) s += exp(g) * cosh(e); } return s * h * M_PI / 2 * exp(top - lgam(a));
}

/* ---------------------------------------------------------------- noncentral distributions: Poisson mixtures summed from the largest term outwards */
static double mixture(double l, double (*f)(double, const double *), const double *c) {
    if (l == 0) return f(0, c); double m = floor(l), s = 0; for (double j = m; j < m + 100000; j++) { double w = pois(j, l), t = w * f(j, c); s += t; if (w < 1e-18 || (t < 1e-17 * s && j > m + 5)) break; }
    for (double j = m - 1; j >= 0; j--) { double w = pois(j, l); s += w * f(j, c); if (w < 1e-18) break; } return s > 1 ? 1 : s;
}
static double m_chi(double j, const double *c) { return gammainc(c[0] + j, c[1]); }
static double m_f(double j, const double *c) { return ibeta(c[0] + j, c[1], c[2], c[3], 0); }
static double chndtr(double x, double df, double nc) { if (x != x || df != df || nc != nc || x < 0 || nc < 0 || df <= 0) return x < 0 && df > 0 && nc >= 0 ? 0 : NAN; double c[2] = {df / 2, x / 2}; return x == INFINITY ? 1 : mixture(nc / 2, m_chi, c); }
static double ncfdtr(double n, double d, double nc, double f) { if (!(n > 0 && d > 0 && nc >= 0) || f != f) return NAN; if (f <= 0) return 0; if (f == INFINITY) return 1; double t = n * f + d, c[4] = {n / 2, d / 2, n * f / t, d / t}; return mixture(nc / 2, m_f, c); }
static double nctdtr(double v, double d, double t) {
    if (!(v > 0) || d != d || t != t) return NAN; if (t < 0) return 1 - nctdtr(v, -d, -t); if (t == INFINITY) return 1; double q = 0.5 * erfc(d * M_SQRT1_2); if (t == 0) return q; if (v > 1e10) return ndtr(t - d); if (d == 0) return stdtr(v, t);
    double n = v + t * t, x = t * t / n, y = v / n, l = d * d / 2, s = 0, m = floor(l);
    for (int up = 1; up >= 0; up--) for (double j = up ? m : m - 1; up ? j < m + 100000 : j >= 0; j += up ? 1 : -1) { double p = pois(j, l), r = copysign(exp(-l + (j + 0.5) * log(l) - lgam(j + 1.5)), d); s += p * ibeta(j + 0.5, v / 2, x, y, 0) + r * ibeta(j + 1, v / 2, x, y, 0); if (p + fabs(r) < 1e-18) break; }
    q += 0.5 * s; return q > 1 ? 1 : q < 0 ? 0 : q;
}

/* ---------------------------------------------------------------- inverses in a parameter: a sign change is looked for by doubling, then closed in on (Brent) */
typedef double (*G)(double, const double *);
static double solve(G f, const double *c, double want, double lo, double hi, double x) {   /* f(x) = want with lo < x < hi, from a first guess x; a limit when there is none */
    if (want != want || c[0] != c[0] || c[1] != c[1] || c[2] != c[2]) return NAN;
    double a = x, b = x, fa = f(x, c) - want, fb = fa; if (fa == 0) return x; if (fa != fa) return NAN;
    for (int i = 0; i < 1100; i++) { double s = i < 8 ? 0.5 : 0.1, p = lo == -INFINITY ? (a > 0 ? a - 1 - fabs(a) : a * 2 - 1) : lo + (a - lo) * s, q = hi == INFINITY ? (b < 0 ? b + 1 + fabs(b) : b * 2 + 1) : hi - (hi - b) * s, fp = f(p, c) - want, fq = f(q, c) - want;
        if (fp == 0) return p; if (fq == 0) return q; if (fp == fp && (fp > 0) != (fa > 0)) { b = a; fb = fa; a = p; fa = fp; break; } if (fq == fq && (fq > 0) != (fb > 0)) { a = b; fa = fb; b = q; fb = fq; break; }
        if ((p < 1e-300 + lo && lo > -INFINITY && (hi == INFINITY ? q > 1e100 : hi - q < 1e-300)) || q > 1e300 || i > 1000) return fabs(fp) < fabs(fq) ? lo : hi; if (p > lo) { a = p; fa = fp; } if (q < 1e100 && q < hi) { b = q; fb = fq; } }
    if ((fa > 0) == (fb > 0)) return NAN; double d = b - a, e = d, m = a, fm = fa;
    for (int i = 0; i < 300; i++) {
        if (fabs(fm) < fabs(fb)) { a = b; b = m; m = a; fa = fb; fb = fm; fm = fa; } double tol = 2e-16 * fabs(b) + 1e-305, h = 0.5 * (m - b); if (fabs(h) <= tol || fb == 0) return b;
        if (fabs(e) < tol || fabs(fa) <= fabs(fb)) d = e = h; else { double s = fb / fa, p, q, r; if (a == m) { p = 2 * h * s; q = 1 - s; } else { q = fa / fm; r = fb / fm; p = s * (2 * h * q * (q - r) - (b - a) * (r - 1)); q = (q - 1) * (r - 1) * (s - 1); } if (p > 0) q = -q; else p = -p; s = e; e = d; if (2 * p < 3 * h * q - fabs(tol * q) && p < fabs(0.5 * s * q)) d = p / q; else d = e = h; }
        a = b; fa = fb; b += fabs(d) > tol ? d : (h > 0 ? tol : -tol); fb = f(b, c) - want; if ((fb > 0) == (fm > 0)) { m = a; fm = fa; d = e = b - a; }
    } return b;
}
#define INV3(NAME, A, B, C, EXPR, C0, C1, WANT, LO, HI, START) static double g_##NAME(double u, const double *c) { return EXPR; } static double NAME(double A, double B, double C) { double c[3] = {C0, C1, 0}; return WANT < 0 || WANT > 1 ? NAN : solve(g_##NAME, c, WANT, LO, HI, START); }
#define INV4(NAME, A, B, C, D, EXPR, C0, C1, C2, WANT, LO, HI, START) static double g_##NAME(double u, const double *c) { return EXPR; } static double NAME(double A, double B, double C, double D) { double c[3] = {C0, C1, C2}; return WANT < 0 || WANT > 1 ? NAN : solve(g_##NAME, c, WANT, LO, HI, START); }
static double g_chdtriv(double u, const double *c) { return gammainc(u / 2, c[0] / 2); } static double chdtriv(double p, double x) { double c[3] = {x, 0, 0}; return p < 0 || p > 1 ? NAN : solve(g_chdtriv, c, p, 0, INFINITY, x + 1); }
static double g_stdtridf(double u, const double *c) { return stdtr(u, c[0]); } static double stdtridf(double p, double t) { double c[3] = {t, 0, 0}; return p < 0 || p > 1 ? NAN : solve(g_stdtridf, c, p, 0, INFINITY, 1); }
static double g_pdtrik(double u, const double *c) { return gammaincc(u + 1, c[0]); } static double pdtrik(double p, double m) { double c[3] = {m, 0, 0}; return p < 0 || p > 1 ? NAN : gammaincc(1, m) >= p ? 0 : solve(g_pdtrik, c, p, 0, INFINITY, m + 1); }
INV3(gdtrib, a, p, x, gammainc(u, c[0]), a * x, 0, p, 0, INFINITY, 1)
INV3(btdtria, p, b, x, betainc(u, c[0], c[1]), b, x, p, 0, INFINITY, 1)
INV3(btdtrib, a, p, x, betainc(c[0], u, c[1]), a, x, p, 0, INFINITY, 1)
INV3(fdtridfd, a, p, x, ibeta(c[0] / 2, u / 2, c[0] * c[1] / (u + c[0] * c[1]), u / (u + c[0] * c[1]), 0), a, x, p, 0, INFINITY, 5)
INV3(bdtrik_, y, n, p, betainc(c[0] - u, u + 1, 1 - c[1]), n, p, y, 0, n, n / 2)
static double bdtrik(double y, double n, double p) { return betainc(n, 1, 1 - p) >= y ? 0 : bdtrik_(y, n, p); }
INV3(bdtrin, k, y, p, betainc(u - c[0], c[0] + 1, 1 - c[1]), k, p, y, k, INFINITY, k + 1)
INV3(nbdtrik_, y, n, p, betainc(c[0], u + 1, c[1]), n, p, y, 0, INFINITY, 1)
static double nbdtrik(double y, double n, double p) { return betainc(n, 1, p) >= y ? 0 : nbdtrik_(y, n, p); }
INV3(nbdtrin, k, y, p, betainc(u, c[0] + 1, c[1]), k, p, y, 0, INFINITY, 1)
INV3(chndtrix, p, df, nc, chndtr(u, c[0], c[1]), df, nc, p, 0, INFINITY, df + nc)
INV3(chndtridf, x, p, nc, chndtr(c[0], u, c[1]), x, nc, p, 0, INFINITY, x + 1)
INV3(chndtrinc, x, df, p, chndtr(c[0], c[1], u), x, df, p, 0, 1e9, x + 1)
INV3(nctdtridf, p, nc, t, nctdtr(u, c[0], c[1]), nc, t, p, 0, 1e10, 5)
INV3(nctdtrinc, df, p, t, nctdtr(c[0], u, c[1]), df, t, p, -1e4, 1e4, t)
INV3(nctdtrit, df, nc, p, nctdtr(c[0], c[1], u), df, nc, p, -INFINITY, INFINITY, nc)
INV4(ncfdtri, n, d, nc, p, ncfdtr(c[0], c[1], c[2], u), n, d, nc, p, 0, INFINITY, 1)
INV4(ncfdtridfd, n, p, nc, f, ncfdtr(c[0], u, c[1], c[2]), n, nc, f, p, 0, INFINITY, 5)
INV4(ncfdtridfn, p, d, nc, f, ncfdtr(u, c[0], c[1], c[2]), d, nc, f, p, 0, INFINITY, 5)
INV4(ncfdtrinc, n, d, p, f, ncfdtr(c[0], c[1], u, c[2]), n, d, f, p, 0, 1e4, 1)

/* ---------------------------------------------------------------- Kolmogorov-Smirnov, one-sided, and other small ones */
static double smirnov(double n, double d) {
    if (n != n || d != d || n < 1 || d < 0 || d > 1) return NAN; n = floor(n); if (d == 0) return 1; if (d == 1) return 0; double s = 0, l = lgam(n + 1); int k = (int)floor(n * (1 - d));
    for (int j = 0; j <= k; j++) { double a = d + j / n, b = 1 - a; if (b <= 0) { if (n - j == 0) s += exp((j - 1) * log(a)); continue; } s += exp(l - lgam(j + 1.0) - lgam(n - j + 1) + (j - 1) * log(a) + (n - j) * log(b)); } s *= d; return s > 1 ? 1 : s;
}
static double g_smirnovi(double u, const double *c) { return smirnov(c[0], u); }
static double smirnovi(double n, double p) { double c[3] = {n, 0, 0}; if (p != p || p < 0 || p > 1 || n < 1) return NAN; return p == 0 ? 1 : p == 1 ? 0 : solve(g_smirnovi, c, p, 0, 1, 0.5); }
static double g_kolmogi(double u, const double *c) { return kolmogorov(u); }
static double g_kolmogu(double u, const double *c) { double t = exp(-M_PI * M_PI / (8 * u * u)); return sqrt(2 * M_PI) / u * (t + pow(t, 9) + pow(t, 25) + pow(t, 49)); }
static double kolmogi(double p) { double c[3] = {0, 0, 0}; if (p != p || p < 0 || p > 1) return NAN; return p == 0 ? INFINITY : p == 1 ? 0 : p > 0.5 ? solve(g_kolmogu, c, 1 - p, 0, 2, 0.6) : solve(g_kolmogi, c, p, 0, INFINITY, 1); }
static double powm1(double x, double y) { if (x > 0) { double l = y * log(x); return fabs(l) < 0.5 ? expm1(l) : pow(x, y) - 1; } return pow(x, y) - 1; }
static double tk_q(double p, double l) { return l == 0 ? log(p / (1 - p)) : (pow(p, l) - pow(1 - p, l)) / l; }
static double tklmbda(double x, double l) {
    if (x != x || l != l) return NAN; if (l > 0) { if (x <= -1 / l) return 0; if (x >= 1 / l) return 1; } if (l == 0) return 1 / (1 + exp(-x)); if (x > 0) return 1 - tklmbda(-x, l);
    double a = 0, b = 0.5; for (int i = 0; i < 1100 && b - a > 1e-17 * b; i++) { double m = a > 0 ? 0.5 * (a + b) : b * 0.01; if (m == 0 || m == a || m == b) break; if (tk_q(m, l) < x) a = m; else b = m; } return 0.5 * (a + b);
}
static double wrightomega(double x) {
    if (x != x) return x; if (x == INFINITY) return x; if (x < -50) return exp(x); if (x > 1e20) return x; double w = x < -1 ? exp(x) : x < 1 ? 0.567143290409783873 + 0.36 * x : x - log(x);
    for (int i = 0; i < 40; i++) { double r = x - w - log(w), p = 1 + w, d = w * r / p; w += d; if (w <= 0) w = 1e-300; if (fabs(d) < 1e-16 * w) break; } return w;
}
static double jacobi(double n, double a, double b, double x) {
    if (n != floor(n) || n < 0) return binom(n + a, n) * hyp2f1(-n, n + a + b + 1, a + 1, (1 - x) / 2); if (n == 0) return 1; double p = 1, q = (a + 1) + (a + b + 2) * (x - 1) / 2;
    for (int k = 2; k <= (int)n; k++) { double s = 2 * k + a + b, t = ((s - 1) * (s * (s - 2) * x + a * a - b * b) * q - 2 * (k + a - 1) * (k + b - 1) * s * p) / (2 * k * (k + a + b) * (s - 2)); p = q; q = t; } return q;
}
static double besselpoly(double a, double l, double nu) {   /* the integral of x^l J_nu(2 a x) over [0, 1] */
    int odd = 0; if (a == 0) return nu == 0 ? 1 / (l + 1) : 0; if (nu < 0 && nu == floor(nu)) { nu = -nu; odd = (int)fmod(nu, 2); } double s = exp(nu * log(fabs(a)) - lgam(nu + 1)) / (l + nu + 1), t = 0; if (a < 0 && fmod(nu, 2) == 1) s = -s;
    for (int m = 0; m < 1000; m++) { t += s; double r = (l + nu + 1 + 2 * m); s *= -a * a * r / ((nu + m + 1) * (m + 1) * (r + 2)); if (fabs(s) < 1e-17 * fabs(t)) break; } return odd ? -t : t;
}
#define MORE_FN {"agm", 2, agm}, {"elliprc", 2, elliprc}, {"elliprd", 3, elliprd}, {"elliprf", 3, elliprf}, {"elliprg", 3, elliprg}, {"elliprj", 4, elliprj}, {"ellipkinc", 2, ellipkinc}, {"ellipeinc", 2, ellipeinc}, \
    {"sici0", 1, sici_s}, {"sici1", 1, sici_c}, {"shichi0", 1, shi}, {"shichi1", 1, chi}, {"spence", 1, spence}, {"fresnel0", 1, fresnel_s}, {"fresnel1", 1, fresnel_c}, {"wofz0", 2, wofz_r}, {"wofz1", 2, wofz_i}, {"erfi", 1, erfi_}, {"voigt_profile", 3, voigt}, \
    {"struve", 2, struve}, {"modstruve", 2, modstruve}, {"kelvin", 2, kelvin}, {"hyp0f1", 2, hyp0f1}, {"hyperu", 3, hyperu}, {"chndtr", 3, chndtr}, {"ncfdtr", 4, ncfdtr}, {"nctdtr", 3, nctdtr}, {"chdtriv", 2, chdtriv}, {"stdtridf", 2, stdtridf}, {"pdtrik", 2, pdtrik}, \
    {"gdtrib", 3, gdtrib}, {"btdtria", 3, btdtria}, {"btdtrib", 3, btdtrib}, {"fdtridfd", 3, fdtridfd}, {"bdtrik", 3, bdtrik}, {"bdtrin", 3, bdtrin}, {"nbdtrik", 3, nbdtrik}, {"nbdtrin", 3, nbdtrin}, {"chndtrix", 3, chndtrix}, {"chndtridf", 3, chndtridf}, {"chndtrinc", 3, chndtrinc}, \
    {"nctdtridf", 3, nctdtridf}, {"nctdtrinc", 3, nctdtrinc}, {"nctdtrit", 3, nctdtrit}, {"ncfdtri", 4, ncfdtri}, {"ncfdtridfd", 4, ncfdtridfd}, {"ncfdtridfn", 4, ncfdtridfn}, {"ncfdtrinc", 4, ncfdtrinc}, {"smirnov", 2, smirnov}, {"smirnovi", 2, smirnovi}, {"kolmogi", 1, kolmogi}, \
    {"powm1", 2, powm1}, {"tklmbda", 2, tklmbda}, {"wrightomega", 1, wrightomega}, {"eval_jacobi", 4, jacobi}, {"besselpoly", 3, besselpoly},
