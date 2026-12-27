"""The continuous families, each by its formulas for location 0 and scale 1.
lp log-density, F cdf, S survival, Q quantile, I inverse survival, M(k, ...) raw moments, V (mean, variance, skewness, excess kurtosis)."""
from __future__ import annotations
import math

import vectorphile.numpy as np
from vectorphile.scipy import special as sp
from vectorphile.scipy.stats._dist import arr, inf, integrate, nan, rv_continuous

pi, exp, log, sqrt, where, log1p, expm1, cos, sin, tanh = math.pi, np.exp, np.log, np.sqrt, np.where, np.log1p, np.expm1, np.cos, np.sin, np.tanh
_euler, _z3, _c = 0.5772156649015329, 1.2020569031595942, 0.5 * math.log(2 * math.pi)
def _a(f): return lambda *x: np.asarray(f(*x))
gln, ndtr, ndtri, lndtr = _a(sp.gammaln), _a(sp.ndtr), _a(sp.ndtri), _a(sp.log_ndtr)
P, Pc, Pi, Pci, B, Bc, Bi, Bci, bln = map(_a, (sp.gammainc, sp.gammaincc, sp.gammaincinv, sp.gammainccinv, sp.betainc, sp.betaincc, sp.betaincinv, sp.betainccinv, sp.betaln))
xlogy, xlog1py, zeta, psi, G = _a(sp.xlogy), _a(sp.xlog1py), _a(sp.zeta), _a(sp.digamma), _a(sp.gamma)
def _g(*up): return lambda *down: exp(sum(gln(u) for u in up) - sum(gln(d) for d in down))                     # a ratio of gamma functions
def _phi(x): return exp(-0.5 * x * x - _c)
def _if(ok, f, other=inf): return where(ok, f, other)
def _need(c, k, f):
    """The k-th moment, finite only for c > k"""
    ok = c > k; return where(ok, f(where(ok, c, k + 1.0)), inf)
_KEYS = dict(lp='logpdf', d='pdf', F='cdf', S='sf', Q='ppf', I='isf', M='mom', V='stat', H='entropy', R='rvs', LF='logcdf', LS='logsf', fit='fit', cuts='cuts')
ALL = {}


def make(name, shapes='', sup=None, ok=None, mid=None, **f):
    k = {_KEYS[n]: v for n, v in f.items()}
    if sup is not None: k['sup'] = sup if callable(sup) else (lambda *s: sup)
    if ok is not None: k['ok'] = ok
    if mid is not None: k['mid'] = mid
    ALL[name] = globals()[name] = rv_continuous(name=name, shapes=shapes, **k); return ALL[name]


POS, UNIT = (0.0, inf), (0.0, 1.0)
_flat = lambda m, v, s, k: (lambda *a: tuple(map(np.asarray, (m, v, s, k))))
_any = lambda *s: np.asarray(True)


# ── around the normal distribution ─────────────────────────────────
def _fit_norm(x, fixed): m = fixed.get(0, float(x.mean())); return m, fixed.get(1, math.sqrt(float(((x - m) ** 2).mean())))
norm = make('norm', lp=lambda x: -0.5 * x * x - _c, F=lambda x: ndtr(x), S=lambda x: ndtr(-x), Q=lambda q: ndtri(q), I=lambda q: -ndtri(q), V=_flat(0.0, 1.0, 0.0, 0.0), M=lambda k: np.asarray(0.0 if k % 2 else float(math.prod(range(1, int(k), 2)))),
            H=lambda: np.asarray(_c + 0.5), LF=lambda x: lndtr(x), LS=lambda x: lndtr(-x), R=lambda g, n: g.standard_normal(n), fit=_fit_norm)
halfnorm = make('halfnorm', sup=POS, lp=lambda x: math.log(2) - 0.5 * x * x - _c, F=lambda x: np.asarray(sp.erf(x / math.sqrt(2))), S=lambda x: 2 * ndtr(-x), Q=lambda q: math.sqrt(2) * np.asarray(sp.erfinv(q)), I=lambda q: -ndtri(q / 2), V=_flat(math.sqrt(2 / pi), 1 - 2 / pi, math.sqrt(2) * (4 - pi) / (pi - 2) ** 1.5, 8 * (pi - 3) / (pi - 2) ** 2), R=lambda g, n: np.abs(g.standard_normal(n)))
foldnorm = make('foldnorm', 'c', POS, ok=lambda c: c >= 0, d=lambda x, c: _phi(x + c) + _phi(x - c), F=lambda x, c: where(x < 1e-4, 2 * x * _phi(c) * (1 + x * x * (c * c - 1) / 6), ndtr(x - c) - ndtr(-x - c)), S=lambda x, c: ndtr(c - x) + ndtr(-x - c), V=lambda c: _fold(c))
def _fold(c): e = exp(-0.5 * c * c) / math.sqrt(2 * pi); m = 2 * e + c * np.asarray(sp.erf(c / math.sqrt(2))); m2 = c * c + 1; v = m2 - m * m; g = 2 * (m ** 3 - c * c * m - e) / v ** 1.5; h = (c ** 4 + 6 * c * c + 3 + 6 * m * m * m2 - 3 * m ** 4 - 4 * m * (e * (2 * c * c + 4) + c * (c * c + 3) * np.asarray(sp.erf(c / math.sqrt(2))))) / v ** 2 - 3; return m, v, g, h
lognorm = make('lognorm', 's', POS, lp=lambda x, s: where(x > 0, -0.5 * (log(where(x > 0, x, 1.0)) / s) ** 2 - log(s * where(x > 0, x, 1.0)) - _c, -inf), F=lambda x, s: ndtr(log(x) / s), S=lambda x, s: ndtr(-log(x) / s), Q=lambda q, s: exp(s * ndtri(q)), I=lambda q, s: exp(-s * ndtri(q)),
               V=lambda s: (exp(s * s / 2), exp(s * s) * expm1(s * s), sqrt(expm1(s * s)) * (2 + exp(s * s)), exp(4 * s * s) + 2 * exp(3 * s * s) + 3 * exp(2 * s * s) - 6), M=lambda k, s: exp(k * k * s * s / 2), H=lambda s: 0.5 + _c + log(s), R=lambda g, n, s: exp(s * np.asarray(g.standard_normal(n))))
gibrat = make('gibrat', sup=POS, lp=lambda x: lognorm._logpdf(x, np.asarray(1.0)), F=lambda x: ndtr(log(x)), S=lambda x: ndtr(-log(x)), Q=lambda q: exp(ndtri(q)), I=lambda q: exp(-ndtri(q)), V=lambda: lognorm._stat(np.asarray(1.0)))
powernorm = make('powernorm', 'c', LS=lambda x, c: c * lndtr(-x), lp=lambda x, c: log(c) - 0.5 * x * x - _c + (c - 1) * lndtr(-x), S=lambda x, c: exp(c * lndtr(-x)), F=lambda x, c: -expm1(c * lndtr(-x)), Q=lambda q, c: -ndtri((1 - q) ** (1 / c)), I=lambda q, c: -ndtri(q ** (1 / c)))
powerlognorm = make('powerlognorm', 'c s', POS, lp=lambda x, c, s: log(c / (x * s)) - 0.5 * (log(x) / s) ** 2 - _c + (c - 1) * lndtr(-log(x) / s), S=lambda x, c, s: exp(c * lndtr(-log(x) / s)), F=lambda x, c, s: -expm1(c * lndtr(-log(x) / s)), Q=lambda q, c, s: exp(-s * ndtri((1 - q) ** (1 / c))), I=lambda q, c, s: exp(-s * ndtri(q ** (1 / c))))
skewnorm = make('skewnorm', 'a', ok=_any, lp=lambda x, a: math.log(2) - 0.5 * x * x - _c + lndtr(a * x), F=lambda x, a: ndtr(x) - 2 * np.asarray(sp.owens_t(x, a)), S=lambda x, a: ndtr(-x) + 2 * np.asarray(sp.owens_t(x, a)), V=lambda a: _skewn(a))
def _skewn(a): d = a / sqrt(1 + a * a); m = d * math.sqrt(2 / pi); v = 1 - m * m; return m, v, (4 - pi) / 2 * (m / sqrt(v)) ** 3, 2 * (pi - 3) * (m * m / v) ** 2
exponnorm = make('exponnorm', 'K', lp=lambda x, K: 1 / (2 * K * K) - x / K + lndtr(x - 1 / K) - log(K), F=lambda x, K: ndtr(x) - exp(1 / (2 * K * K) - x / K + lndtr(x - 1 / K)), S=lambda x, K: ndtr(-x) + exp(1 / (2 * K * K) - x / K + lndtr(x - 1 / K)), V=lambda K: (K, 1 + K * K, 2 * K ** 3 / (1 + K * K) ** 1.5, 6 * K ** 4 / (1 + K * K) ** 2))
def _tn(a, b):
    """log of the normal probability between a and b, without cancellation"""
    flip = a > 0; lo, hi = where(flip, -b, a), where(flip, -a, b); l, h = lndtr(lo), lndtr(hi); d = ndtr(b) - ndtr(a); return where((lo <= 0) & (hi >= 0) & (d > 0.1), log(where(d > 0, d, 1.0)), h + log1p(-exp(np.minimum(l - h, -1e-300))))
def _tnv(a, b):
    z = _tn(a, b); fa, fb = where(np.isfinite(a), a, 0.0), where(np.isfinite(b), b, 0.0); pa, pb = where(np.isfinite(a), exp(-0.5 * fa * fa - _c - z), 0.0), where(np.isfinite(b), exp(-0.5 * fb * fb - _c - z), 0.0); m = [1.0, pa - pb]
    for k in range(2, 5): m.append((k - 1) * m[k - 2] + fa ** (k - 1) * pa - fb ** (k - 1) * pb)
    v = 1 + fa * pa - fb * pb - m[1] ** 2; return m[1], v, (m[3] - 3 * m[1] * m[2] + 2 * m[1] ** 3) / v ** 1.5, (m[4] - 4 * m[1] * m[3] + 6 * m[1] ** 2 * m[2] - 3 * m[1] ** 4) / v ** 2 - 3
truncnorm = make('truncnorm', 'a b', lambda a, b: (a, b), ok=lambda a, b: a < b, lp=lambda x, a, b: -0.5 * x * x - _c - _tn(a, b), F=lambda x, a, b: exp(_tn(a, x) - _tn(a, b)), S=lambda x, a, b: exp(_tn(x, b) - _tn(a, b)), V=_tnv,
                 Q=lambda q, a, b: where(a < 0, ndtri(ndtr(a) + q * (ndtr(b) - ndtr(a))), -ndtri(ndtr(-a) - q * (ndtr(-a) - ndtr(-b)))), I=lambda q, a, b: where(b > 0, -ndtri(ndtr(-b) + q * (ndtr(-a) - ndtr(-b))), ndtri(ndtr(b) - q * (ndtr(b) - ndtr(a)))))
moyal = make('moyal', lp=lambda x: -0.5 * (x + exp(-x)) - _c, F=lambda x: np.asarray(sp.erfc(exp(-x / 2) / math.sqrt(2))), S=lambda x: np.asarray(sp.erf(exp(-x / 2) / math.sqrt(2))), Q=lambda q: -2 * log(math.sqrt(2) * np.asarray(sp.erfcinv(q))), V=_flat(math.log(2) + _euler, pi ** 2 / 2, 28 * math.sqrt(2) * _z3 / pi ** 3, 4.0))
johnsonsu = make('johnsonsu', 'a b', ok=lambda a, b: b > 0, lp=lambda x, a, b: log(b) - 0.5 * log1p(x * x) - 0.5 * (a + b * np.arcsinh(x)) ** 2 - _c, F=lambda x, a, b: ndtr(a + b * np.arcsinh(x)), S=lambda x, a, b: ndtr(-a - b * np.arcsinh(x)), Q=lambda q, a, b: np.sinh((ndtri(q) - a) / b), I=lambda q, a, b: np.sinh((-ndtri(q) - a) / b),
                 M=lambda k, a, b: sum(math.comb(int(k), j) * (-1) ** j * exp((k - 2 * j) * (-a / b) + ((k - 2 * j) / b) ** 2 / 2) for j in range(int(k) + 1)) / 2 ** k)
johnsonsb = make('johnsonsb', 'a b', UNIT, ok=lambda a, b: b > 0, lp=lambda x, a, b: log(b / (x * (1 - x))) - 0.5 * (a + b * log(x / (1 - x))) ** 2 - _c, F=lambda x, a, b: ndtr(a + b * log(x / (1 - x))), S=lambda x, a, b: ndtr(-a - b * log(x / (1 - x))), Q=lambda q, a, b: np.asarray(sp.expit((ndtri(q) - a) / b)), I=lambda q, a, b: np.asarray(sp.expit((-ndtri(q) - a) / b)),
                 M=lambda k, a, b: integrate(lambda z: np.asarray(sp.expit((z - a.reshape((*a.shape, 1))) / b.reshape((*b.shape, 1)))) ** k * _phi(z), np.full(a.shape, -inf), np.full(a.shape, inf)))
fatiguelife = make('fatiguelife', 'c', POS, lp=lambda x, c: log(x + 1) - log(2 * c) - 0.5 * math.log(2 * pi) - 1.5 * log(x) - (x - 1) ** 2 / (2 * x * c * c), F=lambda x, c: ndtr((sqrt(x) - 1 / sqrt(x)) / c), S=lambda x, c: ndtr(-(sqrt(x) - 1 / sqrt(x)) / c), Q=lambda q, c: (lambda t: 0.25 * (t + sqrt(t * t + 4)) ** 2)(c * ndtri(q)), I=lambda q, c: (lambda t: 0.25 * (t + sqrt(t * t + 4)) ** 2)(-c * ndtri(q)),
                   V=lambda c: (c * c / 2 + 1, c * c * (5 * c * c + 4) / 4, 4 * c * (11 * c * c + 6) / (5 * c * c + 4) ** 1.5, 6 * c * c * (93 * c * c + 40) / (5 * c * c + 4) ** 2))
def _igF(x, m): r = sqrt(1 / x); return exp(lndtr(r * (x / m - 1))) + exp(2 / m + lndtr(-r * (x / m + 1)))
def _igLF(x, m): r = sqrt(1 / x); return np.logaddexp(lndtr(r * (x / m - 1)), 2 / m + lndtr(-r * (x / m + 1)))
def _igLS(x, m): r = sqrt(1 / x); a, b = lndtr(-r * (x / m - 1)), 2 / m + lndtr(-r * (x / m + 1)); return a + log(-expm1(np.minimum(b - a, -1e-300)))
def _igS(x, m): r = sqrt(1 / x); a, b = lndtr(-r * (x / m - 1)), 2 / m + lndtr(-r * (x / m + 1)); return exp(a) - exp(b)
invgauss = make('invgauss', 'mu', POS, LF=lambda x, m: _igLF(x, m), LS=lambda x, m: _igLS(x, m), lp=lambda x, mu: -_c - 1.5 * log(x) - ((x - mu) / mu) ** 2 / (2 * x), F=_igF, S=_igS, mid=lambda mu: mu, V=lambda m: (m, m ** 3, 3 * sqrt(m), 15 * m), R=lambda g, n, mu: g.wald(mu, 1.0, n))
wald = make('wald', sup=POS, LF=lambda x: _igLF(x, 1.0), LS=lambda x: _igLS(x, 1.0), lp=lambda x: invgauss._logpdf(x, np.asarray(1.0)), F=lambda x: _igF(x, 1.0), S=lambda x: _igS(x, 1.0), mid=lambda: 1.0, V=_flat(1.0, 1.0, 3.0, 15.0))
recipinvgauss = make('recipinvgauss', 'mu', POS, lp=lambda x, mu: -_c - 0.5 * log(x) - (1 - mu * x) ** 2 / (2 * x * mu * mu), F=lambda x, mu: _igS(1 / x, mu), S=lambda x, mu: _igF(1 / x, mu), mid=lambda mu: 1 / mu + 1, V=lambda mu: (1 / mu + 1, 1 / mu + 2, (3 / mu + 8) / (1 / mu + 2) ** 1.5, (15 / mu + 48) / (1 / mu + 2) ** 2))
dpareto_lognorm = make('dpareto_lognorm', 'u s a b', POS, ok=lambda u, s, a, b: (s > 0) & (a > 0) & (b > 0), lp=lambda x, u, s, a, b: _dpl(x, u, s, a, b), mid=lambda u, s, a, b: exp(u), M=lambda k, u, s, a, b: _need(a, k, lambda a: a * b / ((a - k) * (b + k)) * exp(k * u + k * k * s * s / 2)))
def _dpl(x, u, s, a, b): z = (log(x) - u) / s; r1, r2 = a * s - z, b * s + z; m = lambda t: lndtr(-t) + 0.5 * t * t + _c; return log(a * b / (a + b)) - log(x) - 0.5 * z * z - _c + np.logaddexp(m(r1), m(r2))


# ── gamma and its relatives ────────────────────────────────────────
def _fit_expon(x, fixed): l = fixed.get(0, float(x.min())); return l, fixed.get(1, float(x.mean()) - l)
expon = make('expon', sup=POS, lp=lambda x: -x, F=lambda x: -expm1(-x), S=lambda x: exp(-x), Q=lambda q: -log1p(-q), I=lambda q: -log(q), V=_flat(1.0, 1.0, 2.0, 6.0), M=lambda k: np.asarray(math.gamma(k + 1)), H=lambda: np.asarray(1.0), LS=lambda x: -x, R=lambda g, n: g.standard_exponential(n), fit=_fit_expon)
gamma = make('gamma', 'a', POS, lp=lambda x, a: xlogy(a - 1, x) - x - gln(a), F=lambda x, a: P(a, x), S=lambda x, a: Pc(a, x), Q=lambda q, a: Pi(a, q), I=lambda q, a: Pci(a, q), V=lambda a: (a, a, 2 / sqrt(a), 6 / a), M=lambda k, a: _g(a + k)(a), H=lambda a: a + gln(a) + (1 - a) * psi(a), R=lambda g, n, a: g.standard_gamma(a, n))
erlang = make('erlang', 'a', POS, **{k: getattr(gamma, '_' + v) for k, v in dict(lp='logpdf', F='cdf', S='sf', Q='ppf', I='isf', V='stat', M='mom', H='entropy', R='rvs').items()})
chi2 = make('chi2', 'df', POS, lp=lambda x, df: xlogy(df / 2 - 1, x) - x / 2 - gln(df / 2) - df * math.log(2) / 2, F=lambda x, df: P(df / 2, x / 2), S=lambda x, df: Pc(df / 2, x / 2), Q=lambda q, df: 2 * Pi(df / 2, q), I=lambda q, df: 2 * Pci(df / 2, q), V=lambda d: (d, 2 * d, 2 * sqrt(2 / d), 12 / d), M=lambda k, d: 2.0 ** k * _g(d / 2 + k)(d / 2), H=lambda d: d / 2 + math.log(2) + gln(d / 2) + (1 - d / 2) * psi(d / 2), R=lambda g, n, df: g.chisquare(df, n))
chi = make('chi', 'df', POS, lp=lambda x, df: math.log(2) - df * math.log(2) / 2 - gln(df / 2) + xlogy(df - 1, x) - x * x / 2, F=lambda x, df: P(df / 2, x * x / 2), S=lambda x, df: Pc(df / 2, x * x / 2), Q=lambda q, df: sqrt(2 * Pi(df / 2, q)), I=lambda q, df: sqrt(2 * Pci(df / 2, q)), M=lambda k, d: 2.0 ** (k / 2) * _g((d + k) / 2)(d / 2), H=lambda d: gln(d / 2) + 0.5 * (d - math.log(2) - (d - 1) * psi(d / 2)))
rayleigh = make('rayleigh', sup=POS, LS=lambda x: -x * x / 2, lp=lambda x: log(x) - x * x / 2, F=lambda x: -expm1(-x * x / 2), S=lambda x: exp(-x * x / 2), Q=lambda q: sqrt(-2 * log1p(-q)), I=lambda q: sqrt(-2 * log(q)), V=_flat(math.sqrt(pi / 2), 2 - pi / 2, 2 * (pi - 3) * math.sqrt(pi) / (4 - pi) ** 1.5, 6 * pi / (4 - pi) - 16 / (pi - 4) ** 2), R=lambda g, n: g.rayleigh(1.0, n))
maxwell = make('maxwell', sup=POS, lp=lambda x: 0.5 * math.log(2 / pi) + 2 * log(x) - x * x / 2, F=lambda x: P(1.5, x * x / 2), S=lambda x: Pc(1.5, x * x / 2), Q=lambda q: sqrt(2 * Pi(1.5, q)), I=lambda q: sqrt(2 * Pci(1.5, q)), V=_flat(2 * math.sqrt(2 / pi), 3 - 8 / pi, math.sqrt(2) * (32 - 10 * pi) / (3 * pi - 8) ** 1.5, (-12 * pi ** 2 + 160 * pi - 384) / (3 * pi - 8) ** 2))
nakagami = make('nakagami', 'nu', POS, lp=lambda x, n: math.log(2) + xlogy(n, n) - gln(n) + xlogy(2 * n - 1, x) - n * x * x, F=lambda x, n: P(n, n * x * x), S=lambda x, n: Pc(n, n * x * x), Q=lambda q, n: sqrt(Pi(n, q) / n), I=lambda q, n: sqrt(Pci(n, q) / n), M=lambda k, n: _g(n + k / 2)(n) * n ** (-k / 2))
gengamma = make('gengamma', 'a c', POS, ok=lambda a, c: (a > 0) & (c != 0), lp=lambda x, a, c: log(np.abs(c)) + xlogy(c * a - 1, x) - x ** c - gln(a), F=lambda x, a, c: where(c > 0, P(a, x ** c), Pc(a, x ** c)), S=lambda x, a, c: where(c > 0, Pc(a, x ** c), P(a, x ** c)), Q=lambda q, a, c: where(c > 0, Pi(a, q), Pci(a, q)) ** (1 / c), I=lambda q, a, c: where(c > 0, Pci(a, q), Pi(a, q)) ** (1 / c), M=lambda k, a, c: where(a + k / c > 0, _g(where(a + k / c > 0, a + k / c, 1.0))(a), inf))
invgamma = make('invgamma', 'a', POS, lp=lambda x, a: -(a + 1) * log(x) - gln(a) - 1 / x, F=lambda x, a: Pc(a, 1 / x), S=lambda x, a: P(a, 1 / x), Q=lambda q, a: 1 / Pci(a, q), I=lambda q, a: 1 / Pi(a, q), M=lambda k, a: _need(a, k, lambda a: _g(a - k)(a)), H=lambda a: a - (a + 1) * psi(a) + gln(a))
dgamma = make('dgamma', 'a', lp=lambda x, a: xlogy(a - 1, np.abs(x)) - np.abs(x) - math.log(2) - gln(a), F=lambda x, a: where(x > 0, 0.5 + 0.5 * P(a, np.abs(x)), 0.5 * Pc(a, np.abs(x))), S=lambda x, a: where(x > 0, 0.5 * Pc(a, np.abs(x)), 0.5 + 0.5 * P(a, np.abs(x))), Q=lambda q, a: where(q > 0.5, Pi(a, np.maximum(2 * q - 1, 0.0)), -Pci(a, np.minimum(2 * q, 1.0))), V=lambda a: (0 * a, a * (a + 1), 0 * a, (a + 2) * (a + 3) / (a * (a + 1)) - 3))
loggamma = make('loggamma', 'c', lp=lambda x, c: c * x - exp(x) - gln(c), F=lambda x, c: P(c, exp(x)), S=lambda x, c: Pc(c, exp(x)), Q=lambda q, c: where(Pi(c, q) > 1e-290, log(np.maximum(Pi(c, q), 1e-300)), (log(q) + gln(c + 1)) / c), I=lambda q, c: log(Pci(c, q)), V=lambda c: (psi(c), _pg(1, c), _pg(2, c) / _pg(1, c) ** 1.5, _pg(3, c) / _pg(1, c) ** 2))
def _pg(n, x): return np.asarray(sp.polygamma(n, x))
weibull_min = make('weibull_min', 'c', POS, LS=lambda x, c: -x ** c, lp=lambda x, c: log(c) + xlogy(c - 1, x) - x ** c, F=lambda x, c: -expm1(-x ** c), S=lambda x, c: exp(-x ** c), Q=lambda q, c: (-log1p(-q)) ** (1 / c), I=lambda q, c: (-log(q)) ** (1 / c), M=lambda k, c: G(1 + k / c), H=lambda c: -_euler / c - log(c) + _euler + 1, R=lambda g, n, c: g.weibull(c, n))
weibull_max = make('weibull_max', 'c', (-inf, 0.0), LF=lambda x, c: -(-x) ** c, lp=lambda x, c: log(c) + xlogy(c - 1, -x) - (-x) ** c, F=lambda x, c: exp(-(-x) ** c), S=lambda x, c: -expm1(-(-x) ** c), Q=lambda q, c: -(-log(q)) ** (1 / c), I=lambda q, c: -(-log1p(-q)) ** (1 / c), M=lambda k, c: (-1.0) ** k * G(1 + k / c), H=lambda c: -_euler / c - log(c) + _euler + 1)
dweibull = make('dweibull', 'c', lp=lambda x, c: log(c / 2) + xlogy(c - 1, np.abs(x)) - np.abs(x) ** c, F=lambda x, c: where(x > 0, 1 - 0.5 * exp(-np.abs(x) ** c), 0.5 * exp(-np.abs(x) ** c)), S=lambda x, c: where(x < 0, 1 - 0.5 * exp(-np.abs(x) ** c), 0.5 * exp(-np.abs(x) ** c)), Q=lambda q, c: where(q > 0.5, 1.0, -1.0) * (-log(2 * np.minimum(q, 1 - q))) ** (1 / c), V=lambda c: (0 * c, G(1 + 2 / c), 0 * c, G(1 + 4 / c) / G(1 + 2 / c) ** 2 - 3))
exponweib = make('exponweib', 'a c', POS, lp=lambda x, a, c: log(a) + log(c) + xlogy(a - 1, -expm1(-x ** c)) - x ** c + xlogy(c - 1, x), F=lambda x, a, c: (-expm1(-x ** c)) ** a, S=lambda x, a, c: -expm1(a * log1p(-exp(-x ** c))), Q=lambda q, a, c: (-log1p(-q ** (1 / a))) ** (1 / c), I=lambda q, a, c: (-log(-expm1(log1p(-q) / a))) ** (1 / c))
truncweibull_min = make('truncweibull_min', 'c a b', lambda c, a, b: (a, b), ok=lambda c, a, b: (a >= 0) & (b > a) & (c > 0), lp=lambda x, c, a, b: log(c) + xlogy(c - 1, x) - x ** c + a ** c - log(-expm1(a ** c - b ** c)), F=lambda x, c, a, b: expm1(a ** c - x ** c) / expm1(a ** c - b ** c), S=lambda x, c, a, b: (exp(a ** c - x ** c) - exp(a ** c - b ** c)) / -expm1(a ** c - b ** c), Q=lambda q, c, a, b: (a ** c - log1p(q * expm1(a ** c - b ** c))) ** (1 / c))
exponpow = make('exponpow', 'b', POS, lp=lambda x, b: 1 + log(b) + xlogy(b - 1, x) + x ** b - exp(x ** b), F=lambda x, b: -expm1(-expm1(x ** b)), S=lambda x, b: exp(-expm1(x ** b)), Q=lambda q, b: log1p(-log1p(-q)) ** (1 / b), I=lambda q, b: log1p(-log(q)) ** (1 / b))
gennorm = make('gennorm', 'beta', lp=lambda x, b: log(b / 2) - gln(1 / b) - np.abs(x) ** b, F=lambda x, b: where(x > 0, 1 - 0.5 * Pc(1 / b, np.abs(x) ** b), 0.5 * Pc(1 / b, np.abs(x) ** b)), S=lambda x, b: where(x < 0, 1 - 0.5 * Pc(1 / b, np.abs(x) ** b), 0.5 * Pc(1 / b, np.abs(x) ** b)), Q=lambda q, b: where(q > 0.5, 1.0, -1.0) * Pci(1 / b, 2 * np.minimum(q, 1 - q)) ** (1 / b), V=lambda b: (0 * b, _g(3 / b)(1 / b), 0 * b, _g(5 / b, 1 / b)(3 / b, 3 / b) - 3), H=lambda b: 1 / b - log(b / 2) + gln(1 / b))
halfgennorm = make('halfgennorm', 'beta', POS, lp=lambda x, b: log(b) - gln(1 / b) - x ** b, F=lambda x, b: P(1 / b, x ** b), S=lambda x, b: Pc(1 / b, x ** b), Q=lambda q, b: Pi(1 / b, q) ** (1 / b), I=lambda q, b: Pci(1 / b, q) ** (1 / b), M=lambda k, b: _g((k + 1) / b)(1 / b), H=lambda b: 1 / b - log(b) + gln(1 / b))
def _p3(g): a = 4 / where(g == 0, 1.0, g) ** 2; b = 2 / where(g == 0, 1.0, g); return a, b
def _p3F(x, g, up): a, b = _p3(g); y = np.maximum(b * (x + b), 0.0); r = where((g > 0) != up, P(a, y), Pc(a, y)); return where(np.abs(g) < 1.6e-5, ndtr(-x if up else x), r)
pearson3 = make('pearson3', 'skew', lambda g: (where(g > 0, -2 / where(g == 0, 1.0, g), -inf), where(g < 0, -2 / where(g == 0, 1.0, g), inf)), ok=_any, lp=lambda x, g: where(np.abs(g) < 1.6e-5, -0.5 * x * x - _c, (lambda a, b: log(np.abs(b)) + xlogy(a - 1, np.maximum(b * (x + b), 0.0)) - b * (x + b) - gln(a))(*_p3(g))), F=lambda x, g: _p3F(x, g, False), S=lambda x, g: _p3F(x, g, True),
                Q=lambda q, g: where(np.abs(g) < 1.6e-5, ndtri(q), (lambda a, b: where(g > 0, Pi(a, q), Pci(a, q)) / b - b)(*_p3(g))), I=lambda q, g: where(np.abs(g) < 1.6e-5, -ndtri(q), (lambda a, b: where(g > 0, Pci(a, q), Pi(a, q)) / b - b)(*_p3(g))), V=lambda g: (0 * g, 0 * g + 1, g, 1.5 * g * g))
def _psi_argus(c): return P(1.5, c * c / 2) / 2
argus = make('argus', 'chi', UNIT, lp=lambda x, c: 3 * log(c) - _c - log(_psi_argus(c)) + log(x) + 0.5 * log1p(-x * x) - c * c * (1 - x * x) / 2, S=lambda x, c: P(1.5, c * c * (1 - x * x) / 2) / P(1.5, c * c / 2), F=lambda x, c: 1 - P(1.5, c * c * (1 - x * x) / 2) / P(1.5, c * c / 2), Q=lambda q, c: sqrt(1 - 2 * Pi(1.5, (1 - q) * P(1.5, c * c / 2)) / (c * c)), I=lambda q, c: sqrt(1 - 2 * Pi(1.5, q * P(1.5, c * c / 2)) / (c * c)))


# ── beta, F, t ─────────────────────────────────────────────────────
beta = make('beta', 'a b', UNIT, lp=lambda x, a, b: xlogy(a - 1, x) + xlog1py(b - 1, -x) - bln(a, b), F=lambda x, a, b: B(a, b, x), S=lambda x, a, b: Bc(a, b, x), Q=lambda q, a, b: Bi(a, b, q), I=lambda q, a, b: Bci(a, b, q), R=lambda g, n, a, b: g.beta(a, b, n),
            V=lambda a, b: (a / (a + b), a * b / ((a + b) ** 2 * (a + b + 1)), 2 * (b - a) * sqrt(a + b + 1) / ((a + b + 2) * sqrt(a * b)), 6 * ((a - b) ** 2 * (a + b + 1) - a * b * (a + b + 2)) / (a * b * (a + b + 2) * (a + b + 3))), M=lambda k, a, b: _g(a + k, a + b)(a, a + b + k), H=lambda a, b: bln(a, b) - (a - 1) * psi(a) - (b - 1) * psi(b) + (a + b - 2) * psi(a + b))
betaprime = make('betaprime', 'a b', POS, lp=lambda x, a, b: xlogy(a - 1, x) - (a + b) * log1p(x) - bln(a, b), F=lambda x, a, b: B(a, b, x / (1 + x)), S=lambda x, a, b: B(b, a, 1 / (1 + x)), Q=lambda q, a, b: (lambda r, t: r / t)(Bi(a, b, q), Bci(b, a, q)), I=lambda q, a, b: Bci(a, b, q) / Bi(b, a, q), M=lambda k, a, b: _need(b, k, lambda b: _g(a + k, b - k)(a, b)))
def _fv(n, d):
    s = lambda k: where(d > k, d - k, 1.0); return where(d > 2, d / s(2), inf), where(d > 4, 2 * d * d * (n + d - 2) / (n * s(2) ** 2 * s(4)), inf), where(d > 6, (2 * n + d - 2) * sqrt(8 * s(4)) / (s(6) * sqrt(n * (n + d - 2))), nan), where(d > 8, 12 * (n * (5 * d - 22) * (n + d - 2) + (d - 4) * (d - 2) ** 2) / (n * s(6) * s(8) * (n + d - 2)), nan)
f = make('f', 'dfn dfd', POS, lp=lambda x, n, d: d / 2 * log(d) + n / 2 * log(n) + xlogy(n / 2 - 1, x) - (n + d) / 2 * log(d + n * x) - bln(n / 2, d / 2), F=lambda x, n, d: B(n / 2, d / 2, n * x / (d + n * x)), S=lambda x, n, d: B(d / 2, n / 2, d / (d + n * x)), Q=lambda q, n, d: Bi(n / 2, d / 2, q) / Bci(d / 2, n / 2, q) * d / n, I=lambda q, n, d: Bci(n / 2, d / 2, q) / Bi(d / 2, n / 2, q) * d / n, V=_fv, M=lambda k, n, d: _need(d / 2, k, lambda h: _g(n / 2 + k, h - k)(n / 2, h)) * (d / n) ** k, R=lambda g, n, a, b: g.f(a, b, n))
def _tS(x, d): h = where(np.isfinite(d), 0.5 * B(where(np.isfinite(d), d, 1.0) / 2, 0.5, d / (d + x * x)), ndtr(-np.abs(x))); r = np.asarray(sp.stdtr(where(np.isfinite(d), d, 1.0), -np.abs(x))); h = where(np.isfinite(d), r, h); return where(x > 0, h, 1 - h)
def _tQ(q, d): e = where(np.isfinite(d), d, 1.0); return where(np.isfinite(d), np.asarray(sp.stdtrit(e, q)), ndtri(q))
t = make('t', 'df', lp=lambda x, d: where(np.isfinite(d), (lambda e: gln((e + 1) / 2) - gln(e / 2) - 0.5 * log(e * pi) - (e + 1) / 2 * log1p(x * x / e))(where(np.isfinite(d), d, 1.0)), -0.5 * x * x - _c), F=lambda x, d: _tS(-x, d), S=_tS, Q=_tQ, I=lambda q, d: -_tQ(q, d), R=lambda g, n, df: g.standard_t(df, n),
         V=lambda d: (where(d > 1, 0.0, inf), where(d > 2, where(np.isfinite(d), d / where(d > 2, d - 2, 1.0), 1.0), where(d > 1, inf, nan)), where(d > 3, 0.0, nan), where(d > 4, 6 / where(d > 4, d - 4, 1.0), where(d > 2, inf, nan))), M=lambda k, d: np.full(d.shape, 0.0) if k % 2 else _need(d / 2, k / 2, lambda h: (2 * h) ** (k / 2) * _g(0.5 * (k + 1), h - k / 2)(0.5 + 0 * h, h)), H=lambda d: (d + 1) / 2 * (psi((d + 1) / 2) - psi(d / 2)) + log(sqrt(d)) + bln(d / 2, 0.5))
jf_skew_t = make('jf_skew_t', 'a b', lp=lambda x, a, b: (a + 0.5) * log1p(x / sqrt(a + b + x * x)) + (b + 0.5) * log1p(-x / sqrt(a + b + x * x)) - (a + b - 1) * math.log(2) - bln(a, b) - 0.5 * log(a + b), F=lambda x, a, b: B(a, b, (1 + x / sqrt(a + b + x * x)) / 2), S=lambda x, a, b: B(b, a, (1 - x / sqrt(a + b + x * x)) / 2), Q=lambda q, a, b: (lambda y: (2 * y - 1) * sqrt(a + b) / (2 * sqrt(y * (1 - y))))(Bi(a, b, q)),
                 M=lambda k, a, b: where(np.minimum(a, b) > k / 2, (a + b) ** (k / 2) / 2.0 ** k * sum(math.comb(int(k), i) * (-1) ** i * exp(gln(np.maximum(a + k / 2 - i, 1e-9)) + gln(np.maximum(b - k / 2 + i, 1e-9)) - gln(a) - gln(b)) for i in range(int(k) + 1)), inf))
rdist = make('rdist', 'c', (-1.0, 1.0), lp=lambda x, c: xlogy(c / 2 - 1, (1 - x) * (1 + x)) - bln(0.5, c / 2), F=lambda x, c: B(c / 2, c / 2, (x + 1) / 2), S=lambda x, c: Bc(c / 2, c / 2, (x + 1) / 2), Q=lambda q, c: 2 * Bi(c / 2, c / 2, q) - 1, V=lambda c: (0 * c, 1 / (c + 1), 0 * c, 3 * (c + 1) / (c + 3) - 3))
semicircular = make('semicircular', sup=(-1.0, 1.0), lp=lambda x: math.log(2 / pi) + 0.5 * log1p(-x * x), F=lambda x: 0.5 + (x * sqrt(1 - x * x) + np.arcsin(x)) / pi, S=lambda x: 0.5 - (x * sqrt(1 - x * x) + np.arcsin(x)) / pi, Q=lambda q: rdist._ppf(q, np.asarray(3.0)), V=_flat(0.0, 0.25, 0.0, -1.0))
arcsine = make('arcsine', sup=UNIT, lp=lambda x: -math.log(pi) - 0.5 * log(x * (1 - x)), F=lambda x: 2 / pi * np.arcsin(sqrt(x)), S=lambda x: 2 / pi * np.arcsin(sqrt(1 - x)), Q=lambda q: sin(pi / 2 * q) ** 2, V=_flat(0.5, 0.125, 0.0, -1.5), H=lambda: np.asarray(math.log(pi / 4)))
powerlaw = make('powerlaw', 'a', UNIT, lp=lambda x, a: log(a) + xlogy(a - 1, x), F=lambda x, a: x ** a, S=lambda x, a: -expm1(a * log(x)), Q=lambda q, a: q ** (1 / a), I=lambda q, a: exp(log1p(-q) / a), V=lambda a: (a / (a + 1), a / (a + 2) / (a + 1) ** 2, -2 * (a - 1) / (a + 3) * sqrt((a + 2) / a), 6 * (a ** 3 - a * a - 6 * a + 2) / (a * (a + 3) * (a + 4))), M=lambda k, a: a / (a + k), H=lambda a: 1 - 1 / a - log(a))
gausshyper = make('gausshyper', 'a b c z', UNIT, ok=lambda a, b, c, z: (a > 0) & (b > 0) & (z > -1), lp=lambda x, a, b, c, z: -bln(a, b) - log(np.asarray(sp.hyp2f1(c, a, a + b, -z))) + xlogy(a - 1, x) + xlog1py(b - 1, -x) - c * log1p(z * x), mid=lambda a, b, c, z: 0.5, M=lambda k, a, b, c, z: _g(a + k, a + b)(a, a + b + k) * np.asarray(sp.hyp2f1(c, a + k, a + b + k, -z)) / np.asarray(sp.hyp2f1(c, a, a + b, -z)))


def _mix(x, lam, term, k0=0):
    """The sum over j of Poisson(j; lam) term(j): the way noncentral distributions are built"""
    top = float(lam.max()) if lam.size else 0.0; j = np.arange(int(max(0, top - 12 * math.sqrt(top) - 40)), int(top + 12 * math.sqrt(top) + 60)).astype('float64'); e = [v.reshape((*v.shape, 1)) for v in np.broadcast_arrays(lam, x)]; return (exp(xlogy(j, e[0]) - e[0] - gln(j + 1)) * term(j, e[1])).sum(axis=-1)
def _x1(v): return v.reshape((*v.shape, 1))
def _ncx2l(x, d, n):
    """By the Bessel function; by the sum of central densities where that one is too small for a number"""
    b = np.asarray(sp.ive(d / 2 - 1, sqrt(n * x))); ok = (b > 0) & (n > 0) & np.isfinite(x); m = where(n > 0, n, 1.0)
    r = log(where(ok, b, 1.0)) - math.log(2) - 0.5 * (sqrt(x) - sqrt(n)) ** 2 + (d / 4 - 0.5) * log(x / m)
    return r if bool(ok.all()) else where(ok, r, log(_mix(x, n / 2, lambda j, y: chi2._pdf(y, _x1(np.broadcast_to(d, np.broadcast_shapes(x.shape, d.shape))) + 2 * j))))
ncx2 = make('ncx2', 'df nc', POS, ok=lambda d, n: (d > 0) & (n >= 0), lp=_ncx2l, F=lambda x, d, n: _mix(x, n / 2, lambda j, y: P(_x1(d) / 2 + j, y / 2)), S=lambda x, d, n: _mix(x, n / 2, lambda j, y: Pc(_x1(d) / 2 + j, y / 2)), mid=lambda d, n: d + n, V=lambda d, n: (d + n, 2 * (d + 2 * n), 2 * math.sqrt(2) * (d + 3 * n) / (d + 2 * n) ** 1.5, 12 * (d + 4 * n) / (d + 2 * n) ** 2), R=lambda g, n, df, nc: g.noncentral_chisquare(df, nc, n))
def _ncfp(x, n, d, c): a, b = _x1(n) / 2, _x1(d) / 2; r = _x1(n / d); return _mix(x, c / 2, lambda j, y: exp(log(r) + xlogy(a + j - 1, r * y) - (a + b + j) * log1p(r * y) - bln(a + j, b)))
def _ncfM(k, n, d, c):
    kk = int(k); e = 0.0; h = c / 2
    for i in range(kk + 1): e = e + math.comb(kk, i) * h ** i * _g(n / 2 + kk)(n / 2 + i)                      # E of (chi-square / 2)^k
    return _need(d / 2, k, lambda q: e * _g(q - k)(q)) * (d / n) ** k
ncf = make('ncf', 'dfn dfd nc', POS, ok=lambda n, d, c: (n > 0) & (d > 0) & (c >= 0), d=_ncfp, F=lambda x, n, d, c: _mix(x, c / 2, lambda j, y: B(_x1(n) / 2 + j, _x1(d) / 2, _x1(n) * y / (_x1(d) + _x1(n) * y))), S=lambda x, n, d, c: _mix(x, c / 2, lambda j, y: B(_x1(d) / 2, _x1(n) / 2 + j, _x1(d) / (_x1(d) + _x1(n) * y))), mid=lambda n, d, c: 1 + c / n, M=_ncfM)
def _nctF(x, d, c):
    """For x > 0; the other side by symmetry"""
    y = x * x / (x * x + d); a = c * c / 2; top = float(a.max()) if a.size else 0.0; j = np.arange(int(top + 14 * math.sqrt(top) + 60)).astype('float64'); aa, cc, yy, h = _x1(a), _x1(c), _x1(y), _x1(d) / 2; p = exp(xlogy(j, aa) - aa - gln(j + 1)); q = cc / math.sqrt(2) * exp(xlogy(j, aa) - aa - gln(j + 1.5)); return ndtr(-c) + 0.5 * (p * B(j + 0.5, h, yy) + q * B(j + 1, h, yy)).sum(axis=-1)
def _nct(x, d, c): neg = x < 0; r = _nctF(np.abs(x), d, where(neg, -c, c)); return where(neg, 1 - r, r)
def _ncttail(x, d, c):
    """log P(T > x): where 1 - cdf has no digits left, the density integrated from x on"""
    p = np.maximum(_nct(-x, d, -c), 0.0); far = (p < 1e-9) & (x > 0) & np.isfinite(x); r = log(p)
    if not bool(far.any()): return r
    z, w = _nodes_gl(96); y = where(far, x, 1.0); u = _x1(y) / z; return where(far, log((np.maximum(_nctd(u, _x1(d), _x1(c)), 0.0) / z ** 2 * w).sum(axis=-1)) + log(y), r)
def _nctd(x, d, c):
    s = 1 / sqrt(d + x * x); j = np.arange(int(12 + 60 + float((np.abs(c) * 8).max()) + float((c * c).max()))).astype('float64'); z = c * x * s * math.sqrt(2); l = _x1(xlogy(1.0, np.abs(z))) * j; sg = where((_x1(z) < 0) & (j % 2 == 1), -1.0, 1.0); l = where(_x1(z) == 0, where(j == 0, 0.0, -inf), l)
    return (sg * exp(_x1(d / 2 * log(d) - c * c / 2 - gln(d / 2) - 0.5 * math.log(pi) - (d + 1) / 2 * log(d + x * x)) + l + gln((_x1(d) + 1 + j) / 2) - gln(j + 1))).sum(axis=-1)
def _nctV(d, c):
    m = lambda k: _need(d, k, lambda d: (d / 2) ** (k / 2) * _g((d - k) / 2)(d / 2)); return m(1) * c, m(2) * (1 + c * c), m(3) * (3 * c + c ** 3), m(4) * (3 + 6 * c * c + c ** 4)
nct = make('nct', 'df nc', ok=lambda d, c: d > 0, d=lambda x, d, c: np.maximum(_nctd(x, d, c), 0.0), F=_nct, S=lambda x, d, c: _nct(-x, d, -c), LF=lambda x, d, c: _ncttail(-x, d, -c), LS=lambda x, d, c: _ncttail(x, d, c), mid=lambda d, c: c, M=lambda k, d, c: _nctV(d, c)[int(k) - 1] if 1 <= k <= 4 else rv_continuous._mom(nct, k, d, c))


# ── extreme values, powers, logistic ───────────────────────────────
gumbel_r = make('gumbel_r', lp=lambda x: -x - exp(-x), F=lambda x: exp(-exp(-x)), S=lambda x: -expm1(-exp(-x)), Q=lambda q: -log(-log(q)), I=lambda q: -log(-log1p(-q)), LF=lambda x: -exp(-x), V=_flat(_euler, pi ** 2 / 6, 12 * math.sqrt(6) / pi ** 3 * _z3, 2.4), H=lambda: np.asarray(_euler + 1), R=lambda g, n: g.gumbel(0.0, 1.0, n))
gumbel_l = make('gumbel_l', lp=lambda x: x - exp(x), F=lambda x: -expm1(-exp(x)), S=lambda x: exp(-exp(x)), Q=lambda q: log(-log1p(-q)), I=lambda q: log(-log(q)), LS=lambda x: -exp(x), V=_flat(-_euler, pi ** 2 / 6, -12 * math.sqrt(6) / pi ** 3 * _z3, 2.4), H=lambda: np.asarray(_euler + 1))
def _gev(x, c): z = np.abs(c) < 1e-12; s = where(z, 1.0, c); return where(z, -x, log1p(np.maximum(-s * x, -1.0)) / s)      # log of -log cdf
def _gevq(l, c): z = np.abs(c) < 1e-12; s = where(z, 1.0, c); return where(z, -log(l), -expm1(s * log(l)) / s)
def _gevV(c):
    z = np.abs(c) < 1e-5; s = where(z, 1.0, c); g = [where(s > -1 / k, G(np.maximum(1 + k * s, 1e-9)), inf) for k in range(1, 5)]; fin = lambda k: s > -1 / k; f = [where(fin(k + 1), g[k], 1.0) for k in range(4)]; v = f[1] - f[0] ** 2; v = where(v > 0, v, 1.0)
    return (where(z, _euler, where(fin(1), (1 - f[0]) / s, inf)), where(z, pi ** 2 / 6, where(fin(2), v / s ** 2, inf)), where(z, 12 * math.sqrt(6) / pi ** 3 * _z3, where(fin(3), np.sign(s) * (-f[2] + 3 * f[1] * f[0] - 2 * f[0] ** 3) / v ** 1.5, nan)), where(z, 2.4, where(fin(4), (f[3] - 4 * f[2] * f[0] + 6 * f[1] * f[0] ** 2 - 3 * f[0] ** 4) / v ** 2 - 3, nan)))
genextreme = make('genextreme', 'c', lambda c: (where(c < 0, 1 / where(c == 0, 1.0, c), -inf), where(c > 0, 1 / where(c == 0, 1.0, c), inf)), ok=_any, lp=lambda x, c: (lambda l: l - exp(l) - where(np.abs(c) < 1e-12, 0.0, log1p(np.maximum(-c * x, -1 + 1e-300))))(_gev(x, c)), F=lambda x, c: exp(-exp(_gev(x, c))), S=lambda x, c: -expm1(-exp(_gev(x, c))), Q=lambda q, c: _gevq(-log(q), c), I=lambda q, c: _gevq(-log1p(-q), c), V=_gevV)
def _gpS(x, c): z = np.abs(c) < 1e-12; s = where(z, 1.0, c); return where(z, -x, -log1p(np.maximum(s * x, -1.0)) / s)
def _gpq(l, c): z = np.abs(c) < 1e-12; s = where(z, 1.0, c); return where(z, -l, expm1(-s * l) / s)
def _gpV(c): n = lambda k: where(c < 1 / k, 1 - k * c, 1.0); return where(c < 1, 1 / n(1), inf), where(c < 0.5, 1 / (n(1) ** 2 * n(2)), inf), where(c < 1 / 3, 2 * (1 + c) * sqrt(n(2)) / n(3), nan), where(c < 0.25, 3 * n(2) * (2 * c * c + c + 3) / (n(3) * n(4)) - 3, nan)
genpareto = make('genpareto', 'c', lambda c: (0.0, where(c < 0, -1 / where(c == 0, 1.0, c), inf)), ok=_any, lp=lambda x, c: _gpS(x, c) * (1 + c), F=lambda x, c: -expm1(_gpS(x, c)), S=lambda x, c: exp(_gpS(x, c)), Q=lambda q, c: _gpq(log1p(-q), c), I=lambda q, c: _gpq(log(q), c), V=_gpV, H=lambda c: 1 + c)
def _fit_pareto(x, fixed):
    if 1 not in fixed or fixed[1] != 0: return None
    s = fixed.get(2, float(x.min())); return fixed.get(0, 1 / float(log(x / s).mean())), 0.0, s
pareto = make('pareto', 'b', (1.0, inf), lp=lambda x, b: log(b) - (b + 1) * log(x), F=lambda x, b: -expm1(-b * log(x)), S=lambda x, b: x ** -b, Q=lambda q, b: exp(-log1p(-q) / b), I=lambda q, b: q ** (-1 / b), M=lambda k, b: _need(b, k, lambda b: b / (b - k)), H=lambda b: 1 + 1 / b - log(b), fit=_fit_pareto)
lomax = make('lomax', 'c', POS, lp=lambda x, c: log(c) - (c + 1) * log1p(x), F=lambda x, c: -expm1(-c * log1p(x)), S=lambda x, c: exp(-c * log1p(x)), Q=lambda q, c: expm1(-log1p(-q) / c), I=lambda q, c: expm1(-log(q) / c), M=lambda k, c: _need(c, k, lambda c: _g(c - k)(c) * math.gamma(k + 1)), H=lambda c: 1 + 1 / c - log(c))
truncpareto = make('truncpareto', 'b c', lambda b, c: (1.0, c), ok=lambda b, c: (b != 0) & (c > 1), lp=lambda x, b, c: log(b / -expm1(-b * log(c))) - (b + 1) * log(x), F=lambda x, b, c: expm1(-b * log(x)) / expm1(-b * log(c)), S=lambda x, b, c: (x ** -b - c ** -b) / -expm1(-b * log(c)), Q=lambda q, b, c: exp(-log1p(q * expm1(-b * log(c))) / b), M=lambda k, b, c: where(b == k, b * log(c), b * (c ** b - c ** k) / where(b == k, 1.0, b - k)) / (c ** b - 1) * where(b == k, c ** b, 1.0))
invweibull = make('invweibull', 'c', POS, lp=lambda x, c: log(c) - (c + 1) * log(x) - x ** -c, F=lambda x, c: exp(-x ** -c), S=lambda x, c: -expm1(-x ** -c), Q=lambda q, c: (-log(q)) ** (-1 / c), I=lambda q, c: (-log1p(-q)) ** (-1 / c), M=lambda k, c: _need(c, k, lambda c: G(1 - k / c)), H=lambda c: 1 + _euler + _euler / c - log(c))
burr = make('burr', 'c d', POS, LF=lambda x, c, d: -d * np.logaddexp(0.0, -c * log(x)), lp=lambda x, c, d: log(c * d) + xlogy(c * d - 1, x) - (d + 1) * log1p(x ** c), F=lambda x, c, d: exp(-d * log1p(x ** -c)), S=lambda x, c, d: -expm1(-d * log1p(x ** -c)), Q=lambda q, c, d: expm1(-log(q) / d) ** (-1 / c), I=lambda q, c, d: expm1(-log1p(-q) / d) ** (-1 / c), M=lambda k, c, d: _need(c, k, lambda c: d * _g(d + k / c, 1 - k / c)(d + 1)))
fisk = make('fisk', 'c', POS, LF=lambda x, c: -np.logaddexp(0.0, -c * log(x)), LS=lambda x, c: -np.logaddexp(0.0, c * log(x)), lp=lambda x, c: log(c) + xlogy(c - 1, x) - 2 * log1p(x ** c), F=lambda x, c: 1 / (1 + x ** -c), S=lambda x, c: 1 / (1 + x ** c), Q=lambda q, c: (q / (1 - q)) ** (1 / c), I=lambda q, c: ((1 - q) / q) ** (1 / c), M=lambda k, c: _need(c, k, lambda c: _g(1 + k / c, 1 - k / c)(2.0 + 0 * c)), H=lambda c: 2 - log(c))
burr12 = make('burr12', 'c d', POS, LS=lambda x, c, d: -d * np.logaddexp(0.0, c * log(x)), lp=lambda x, c, d: log(c * d) + xlogy(c - 1, x) - (d + 1) * log1p(x ** c), F=lambda x, c, d: -expm1(-d * log1p(x ** c)), S=lambda x, c, d: exp(-d * log1p(x ** c)), Q=lambda q, c, d: expm1(-log1p(-q) / d) ** (1 / c), I=lambda q, c, d: expm1(-log(q) / d) ** (1 / c), M=lambda k, c, d: where(c * d > k, _g(1 + k / c, np.maximum(d - k / c, 1e-9))(d), inf))
mielke = make('mielke', 'k s', POS, LF=lambda x, k, s: -k / s * np.logaddexp(0.0, -s * log(x)), lp=lambda x, k, s: log(k) + xlogy(k - 1, x) - (1 + k / s) * log1p(x ** s), F=lambda x, k, s: exp(-k / s * log1p(x ** -s)), S=lambda x, k, s: -expm1(-k / s * log1p(x ** -s)), Q=lambda q, k, s: expm1(-s / k * log(q)) ** (-1 / s), M=lambda n, k, s: _need(s, n, lambda s: _g((k + n) / s, 1 - n / s)(k / s)))
kappa3 = make('kappa3', 'a', POS, lp=lambda x, a: log(a) - (1 + 1 / a) * log(a + x ** a), F=lambda x, a: x * (a + x ** a) ** (-1 / a), S=lambda x, a: -expm1(-log1p(a * x ** -a) / a), Q=lambda q, a: (a / expm1(-a * log(q))) ** (1 / a), V=lambda a: _k3(a))
def _k3(a): r = [where(a > k, rv_continuous._mom(kappa3, k, where(a > k, a, k + 1.0)), nan if k > 1 else inf) for k in (1, 2)]; m, v = r[0], where(a > 2, r[1] - r[0] ** 2, inf); return where(a > 1, m, inf), v, nan * a, nan * a
def _k4(h, k):
    zero = lambda v: v == 0; H, K = where(zero(h), 1.0, h), where(zero(k), 1.0, k); lo = where(h > 0, where(zero(k), log(np.maximum(H, 1e-300)), (1 - np.maximum(H, 1e-300) ** -K) / K), where(k < 0, 1 / K, -inf)); return lo, where(k > 0, 1 / K, inf)
def _k4l(x, k): z = k == 0; K = where(z, 1.0, k); return where(z, -x, log1p(np.maximum(-K * x, -1.0)) / K)
def _k4F(x, h, k): y = exp(_k4l(x, k)); z = h == 0; H = where(z, 1.0, h); return where(z, -y, log1p(np.maximum(-H * y, -1.0)) / H)
kappa4 = make('kappa4', 'h k', _k4, LF=lambda x, h, k: _k4F(x, h, k), ok=_any, lp=lambda x, h, k: _k4l(x, k) * (1 - k) + (1 - h) * _k4F(x, h, k), F=lambda x, h, k: exp(_k4F(x, h, k)), S=lambda x, h, k: -expm1(_k4F(x, h, k)), Q=lambda q, h, k: (lambda y: where(k == 0, -log(y), -expm1(where(k == 0, 1.0, k) * log(y)) / where(k == 0, 1.0, k)))(where(h == 0, -log(q), -expm1(where(h == 0, 1.0, h) * log(q)) / where(h == 0, 1.0, h))))
gompertz = make('gompertz', 'c', POS, LS=lambda x, c: -c * expm1(x), lp=lambda x, c: log(c) + x - c * expm1(x), F=lambda x, c: -expm1(-c * expm1(x)), S=lambda x, c: exp(-c * expm1(x)), Q=lambda q, c: log1p(-log1p(-q) / c), I=lambda q, c: log1p(-log(q) / c))
genexpon = make('genexpon', 'a b c', POS, lp=lambda x, a, b, c: log(a - b * expm1(-c * x)) - a * x - b * x - b * expm1(-c * x) / c, F=lambda x, a, b, c: -expm1(-(a + b) * x - b * expm1(-c * x) / c), S=lambda x, a, b, c: exp(-(a + b) * x - b * expm1(-c * x) / c))
logistic = make('logistic', LF=lambda x: -np.logaddexp(0.0, -x), LS=lambda x: -np.logaddexp(0.0, x), lp=lambda x: -np.abs(x) - 2 * log1p(exp(-np.abs(x))), F=lambda x: np.asarray(sp.expit(x)), S=lambda x: np.asarray(sp.expit(-x)), Q=lambda q: np.asarray(sp.logit(q)), I=lambda q: -np.asarray(sp.logit(q)), V=_flat(0.0, pi ** 2 / 3, 0.0, 1.2), H=lambda: np.asarray(2.0), R=lambda g, n: g.logistic(0.0, 1.0, n))
halflogistic = make('halflogistic', sup=POS, lp=lambda x: math.log(2) - x - 2 * log1p(exp(-x)), F=lambda x: tanh(x / 2), S=lambda x: 2 * np.asarray(sp.expit(-x)), Q=lambda q: 2 * np.arctanh(q), I=lambda q: -np.asarray(sp.logit(q / 2)), M=lambda k: np.asarray({1: 2 * math.log(2), 2: pi ** 2 / 3, 3: 9 * _z3, 4: 7 * pi ** 4 / 15}[int(k)]), H=lambda: np.asarray(2 - math.log(2)))
genhalflogistic = make('genhalflogistic', 'c', lambda c: (0.0, 1 / c), lp=lambda x, c: math.log(2) + (1 / c - 1) * log1p(-c * x) - 2 * log1p((1 - c * x) ** (1 / c)), F=lambda x, c: (lambda t: (1 - t) / (1 + t))((1 - c * x) ** (1 / c)), S=lambda x, c: (lambda t: 2 * t / (1 + t))((1 - c * x) ** (1 / c)), Q=lambda q, c: (1 - ((1 - q) / (1 + q)) ** c) / c, H=lambda c: 2 - (2 * c + 1) * math.log(2))
genlogistic = make('genlogistic', 'c', lp=lambda x, c: log(c) - x - (c + 1) * np.logaddexp(0.0, -x), F=lambda x, c: exp(-c * np.logaddexp(0.0, -x)), S=lambda x, c: -expm1(-c * np.logaddexp(0.0, -x)), Q=lambda q, c: -log(expm1(-log(q) / c)), I=lambda q, c: -log(expm1(-log1p(-q) / c)), V=lambda c: (lambda v: (_euler + psi(c), v, (-2 * zeta(3.0, c) + 2 * _z3) / v ** 1.5, (pi ** 4 / 15 + 6 * zeta(4.0, c)) / v ** 2))(pi ** 2 / 6 + zeta(2.0, c)))
hypsecant = make('hypsecant', lp=lambda x: -math.log(pi) - np.abs(x) - log1p(exp(-2 * np.abs(x))) + math.log(2), F=lambda x: 2 / pi * np.arctan(exp(x)), S=lambda x: 2 / pi * np.arctan(exp(-x)), Q=lambda q: log(np.tan(pi * q / 2)), V=_flat(0.0, pi ** 2 / 4, 0.0, 2.0), H=lambda: np.asarray(math.log(2 * pi)))
laplace = make('laplace', lp=lambda x: -np.abs(x) - math.log(2), F=lambda x: where(x > 0, 1 - 0.5 * exp(-np.abs(x)), 0.5 * exp(-np.abs(x))), S=lambda x: where(x < 0, 1 - 0.5 * exp(-np.abs(x)), 0.5 * exp(-np.abs(x))), Q=lambda q: where(q > 0.5, -log(2 * (1 - q)), log(2 * q)), I=lambda q: where(q > 0.5, log(2 * (1 - q)), -log(2 * q)), V=_flat(0.0, 2.0, 0.0, 3.0), H=lambda: np.asarray(math.log(2) + 1), R=lambda g, n: g.laplace(0.0, 1.0, n))
laplace_asymmetric = make('laplace_asymmetric', 'kappa', lp=lambda x, k: where(x >= 0, -k * x, x / k) - log(k + 1 / k), F=lambda x, k: where(x >= 0, 1 - exp(-np.abs(x) * k) / (k * (k + 1 / k)), exp(-np.abs(x) / k) * k / (k + 1 / k)), S=lambda x, k: where(x >= 0, exp(-np.abs(x) * k) / (k * (k + 1 / k)), 1 - exp(-np.abs(x) / k) * k / (k + 1 / k)), Q=lambda q, k: where(q >= k / (k + 1 / k), -log((1 - q) * (k + 1 / k) * k) / k, log(q * (k + 1 / k) / k) * k),
                          V=lambda k: (1 / k - k, 1 / k ** 2 + k * k, 2 * (1 - k ** 6) / (1 + k ** 4) ** 1.5, 6 * (1 + k ** 8) / (1 + k ** 4) ** 2), H=lambda k: 1 + log(k + 1 / k))
loglaplace = make('loglaplace', 'c', POS, lp=lambda x, c: log(c / 2) + where(x < 1, c - 1, -c - 1) * log(x), F=lambda x, c: where(x < 1, 0.5 * x ** c, 1 - 0.5 * x ** -c), S=lambda x, c: where(x < 1, 1 - 0.5 * x ** c, 0.5 * x ** -c), Q=lambda q, c: where(q < 0.5, (2 * q) ** (1 / c), (2 * (1 - q)) ** (-1 / c)), I=lambda q, c: where(q > 0.5, (2 * (1 - q)) ** (1 / c), (2 * q) ** (-1 / c)), M=lambda k, c: _need(c, k, lambda c: c * c / (c * c - k * k)), H=lambda c: log(2 / c) + 1)
_no = _flat(nan, nan, nan, nan); _in4 = _flat(inf, inf, nan, nan)
cauchy = make('cauchy', lp=lambda x: -math.log(pi) - log1p(x * x), F=lambda x: np.arctan2(1.0, -x) / pi, S=lambda x: np.arctan2(1.0, x) / pi, Q=lambda q: np.tan(pi * q - pi / 2), I=lambda q: 1 / np.tan(pi * q), V=_no, H=lambda: np.asarray(math.log(4 * pi)), R=lambda g, n: g.standard_cauchy(n))
halfcauchy = make('halfcauchy', sup=POS, lp=lambda x: math.log(2 / pi) - log1p(x * x), F=lambda x: 2 / pi * np.arctan(x), S=lambda x: 2 / pi * np.arctan2(1.0, x), Q=lambda q: np.tan(pi / 2 * q), I=lambda q: 1 / np.tan(pi / 2 * q), V=_in4, H=lambda: np.asarray(math.log(2 * pi)))
foldcauchy = make('foldcauchy', 'c', POS, ok=lambda c: c >= 0, lp=lambda x, c: log((1 / (1 + (x - c) ** 2) + 1 / (1 + (x + c) ** 2)) / pi), F=lambda x, c: (np.arctan(x - c) + np.arctan(x + c)) / pi, S=lambda x, c: (np.arctan2(1.0, x - c) + np.arctan2(1.0, x + c)) / pi, mid=lambda c: c + 1, V=lambda c: (inf + 0 * c, inf + 0 * c, nan * c, nan * c))
skewcauchy = make('skewcauchy', 'a', ok=lambda a: np.abs(a) < 1, lp=lambda x, a: -math.log(pi) - log1p((x / (a * np.sign(x) + 1)) ** 2), F=lambda x, a: where(x <= 0, (1 - a) / 2 + (1 - a) / pi * np.arctan(x / (1 - a)), (1 - a) / 2 + (1 + a) / pi * np.arctan(x / (1 + a))), Q=lambda q, a: where(q < (1 - a) / 2, np.tan(pi / (1 - a) * (q - (1 - a) / 2)) * (1 - a), np.tan(pi / (1 + a) * (q - (1 - a) / 2)) * (1 + a)), V=lambda a: (nan * a,) * 4)
levy = make('levy', sup=POS, lp=lambda x: -0.5 * math.log(2 * pi) - 1.5 * log(x) - 1 / (2 * x), F=lambda x: np.asarray(sp.erfc(sqrt(0.5 / x))), S=lambda x: np.asarray(sp.erf(sqrt(0.5 / x))), Q=lambda q: 1 / ndtri(q / 2) ** 2, I=lambda q: 0.5 / np.asarray(sp.erfinv(q)) ** 2, V=_in4)
levy_l = make('levy_l', sup=(-inf, 0.0), lp=lambda x: levy._logpdf(np.abs(x)), F=lambda x: levy._sf(-x), S=lambda x: levy._cdf(-x), Q=lambda q: -levy._isf(q), I=lambda q: -levy._ppf(q), V=_in4)
def _landau(x, what):
    """scipy's landau: characteristic function exp(-|t| (1 + 2i/pi sign(t) log|t|)); by Zolotarev's integral"""
    m = lambda th: (pi / 2 + th) * np.tan(th); e = _x1(x); f = lambda th: -pi / 2 * e + log(2 / pi * (pi / 2 + th) / cos(th)) + m(th); lo, hi = np.full(x.shape, -pi / 2), np.full(x.shape, pi / 2); a, b = lo + 1e-15, hi - 1e-15
    for _ in range(60): c = (a + b) / 2; g = -pi / 2 * x + log(2 / pi * (pi / 2 + c) / cos(c)) + m(c); a, b = where(g < 0, c, a), where(g < 0, b, c)
    c = (a + b) / 2; h = (lambda th: exp(f(th) - exp(np.minimum(f(th), 700.0)))) if what == 'pdf' else (lambda th: exp(-exp(np.minimum(f(th), 700.0)))) if what == 'cdf' else (lambda th: -expm1(-exp(np.minimum(f(th), 700.0)))); s = integrate(h, lo, c, 401) + integrate(h, c, hi, 401); return s / 2 if what == 'pdf' else s / pi
landau = make('landau', d=lambda x: _landau(x, 'pdf'), F=lambda x: _landau(x, 'cdf'), S=lambda x: _landau(x, 'sf'), V=_no)
def _fit_uniform(x, fixed): l = fixed.get(0, float(x.min())); return l, fixed.get(1, float(x.max()) - l)
uniform = make('uniform', sup=UNIT, lp=lambda x: 0 * x, F=lambda x: x, S=lambda x: 1 - x, Q=lambda q: q, I=lambda q: 1 - q, V=_flat(0.5, 1 / 12, 0.0, -1.2), H=lambda: np.asarray(0.0), R=lambda g, n: g.uniform(0.0, 1.0, n), fit=_fit_uniform)
loguniform = make('loguniform', 'a b', lambda a, b: (a, b), ok=lambda a, b: (a > 0) & (b > a), lp=lambda x, a, b: -log(x) - log(log(b / a)), F=lambda x, a, b: log(x / a) / log(b / a), S=lambda x, a, b: log(b / x) / log(b / a), Q=lambda q, a, b: exp(log(a) + q * log(b / a)), I=lambda q, a, b: exp(log(b) - q * log(b / a)), M=lambda k, a, b: (b ** k - a ** k) / (k * log(b / a)), H=lambda a, b: 0.5 * log(a * b) + log(log(b / a)))
reciprocal = loguniform; ALL['reciprocal'] = loguniform
bradford = make('bradford', 'c', UNIT, lp=lambda x, c: log(c) - log1p(c * x) - log(log1p(c)), F=lambda x, c: log1p(c * x) / log1p(c), S=lambda x, c: log((1 + c) / (1 + c * x)) / log1p(c), Q=lambda q, c: expm1(q * log1p(c)) / c, H=lambda c: log1p(c) / 2 - log(c / log1p(c)))
truncexpon = make('truncexpon', 'b', lambda b: (0.0, b), lp=lambda x, b: -x - log(-expm1(-b)), F=lambda x, b: expm1(-x) / expm1(-b), S=lambda x, b: (exp(-b) - exp(-x)) / expm1(-b), Q=lambda q, b: -log1p(q * expm1(-b)), I=lambda q, b: -log(exp(-b) - q * expm1(-b)))
def _tri(x, c): return where(x < c, 2 * x / where(c > 0, c, 1.0), where(c < 1, 2 * (1 - x) / where(c < 1, 1 - c, 1.0), 2 * x))
triang = make('triang', 'c', UNIT, ok=lambda c: (c >= 0) & (c <= 1), d=_tri, F=lambda x, c: where(x < c, x * x / where(c > 0, c, 1.0), 1 - (1 - x) ** 2 / where(c < 1, 1 - c, 1.0)), S=lambda x, c: where(x < c, 1 - x * x / where(c > 0, c, 1.0), (1 - x) ** 2 / where(c < 1, 1 - c, 1.0)), Q=lambda q, c: where(q < c, sqrt(c * q), 1 - sqrt((1 - c) * (1 - q))), V=lambda c: ((c + 1) / 3, (1 - c + c * c) / 18, math.sqrt(2) * (2 * c - 1) * (c + 1) * (c - 2) / (5 * (1 - c + c * c) ** 1.5), -0.6 + 0 * c), H=lambda c: 0.5 - math.log(2) + 0 * c)
def _trF(x, c, d): u = 2 / (d - c + 1); return where(x < c, u * x * x / where(c > 0, 2 * c, 1.0), where(x <= d, u * (x - c / 2), 1 - u * (1 - x) ** 2 / where(d < 1, 2 * (1 - d), 1.0)))
trapezoid = make('trapezoid', 'c d', UNIT, cuts=lambda c, d: (c, d), ok=lambda c, d: (c >= 0) & (c <= 1) & (d >= c) & (d <= 1), d=lambda x, c, d: 2 / (d - c + 1) * where(x < c, x / where(c > 0, c, 1.0), where(x <= d, 1.0, (1 - x) / where(d < 1, 1 - d, 1.0))), F=_trF, Q=lambda q, c, d: (lambda u: where(q < u * c / 2, sqrt(2 * c * q / u), where(q <= u * (d - c / 2), q / u + c / 2, 1 - sqrt(2 * (1 - q) * (1 - d) / u))))(2 / (d - c + 1)),
                 M=lambda k, c, d: (where(d < 1, (1 - d ** (k + 2)) / where(d < 1, 1 - d, 1.0), k + 2.0) - where(c > 0, c ** (k + 1), 0.0)) * 2 / (1 + d - c) / ((k + 1) * (k + 2)))
trapz = trapezoid
anglit = make('anglit', sup=(-pi / 4, pi / 4), lp=lambda x: log(cos(2 * x)), F=lambda x: sin(x + pi / 4) ** 2, S=lambda x: cos(x + pi / 4) ** 2, Q=lambda q: np.arcsin(sqrt(q)) - pi / 4, V=_flat(0.0, pi ** 2 / 16 - 0.5, 0.0, -2 * (pi ** 4 - 96) / (pi ** 2 - 8) ** 2), H=lambda: np.asarray(1 - math.log(2)))
cosine = make('cosine', sup=(-pi, pi), lp=lambda x: log1p(cos(x)) - math.log(2 * pi), F=lambda x: (pi + x + sin(x)) / (2 * pi), S=lambda x: (pi - x - sin(x)) / (2 * pi), V=_flat(0.0, pi ** 2 / 3 - 2, 0.0, -6 * (pi ** 4 - 90) / (5 * (pi ** 2 - 6) ** 2)), H=lambda: np.asarray(math.log(4 * pi) - 1))
def _cbN(b, m): return 1 / (m / b / (m - 1) * exp(-b * b / 2) + math.sqrt(2 * pi) * ndtr(b))
def _cbt(x, b, m): return m * log(m / b) - b * b / 2 - m * log(np.maximum(m / b - b - x, 1e-300))
crystalball = make('crystalball', 'beta m', cuts=lambda b, m: (-b,), ok=lambda b, m: (b > 0) & (m > 1), lp=lambda x, b, m: log(_cbN(b, m)) + where(x > -b, -x * x / 2, _cbt(x, b, m)), F=lambda x, b, m: _cbN(b, m) * where(x > -b, m / b * exp(-b * b / 2) / (m - 1) + math.sqrt(2 * pi) * (ndtr(x) - ndtr(-b)), exp(_cbt(x, b, m)) * (m / b - b - x) / (m - 1)), M=lambda k, b, m: where(k + 1 < m, rv_continuous._mom(crystalball, k, b, m), inf))
def _tkq(q, l): z = l == 0; L = where(z, 1.0, l); return where(z, np.asarray(sp.logit(q)), (q ** L - (1 - q) ** L) / L)
def _tkF(x, l): e = 60; a, b = 0 * x, 0 * x + 1.0; f = [a, b]; return _bis(lambda q: _tkq(q, l) - x, a, b)
def _bis(f, a, b):
    for _ in range(70): c = (a + b) / 2; g = f(c) < 0; a, b = where(g, c, a), where(g, b, c)
    return (a + b) / 2
tukeylambda = make('tukeylambda', 'lam', lambda l: (where(l > 0, -1 / where(l > 0, l, 1.0), -inf), where(l > 0, 1 / where(l > 0, l, 1.0), inf)), ok=_any, d=lambda x, l: (lambda q: 1 / (q ** (l - 1) + (1 - q) ** (l - 1)))(_tkF(x, l)), F=_tkF, S=lambda x, l: _tkF(-x, l), Q=_tkq, I=lambda q, l: -_tkq(q, l), V=lambda l: _tkV(l), H=lambda l: integrate(lambda p: log(p ** (_x1(l) - 1) + (1 - p) ** (_x1(l) - 1)), 0 * l, 0 * l + 1))
def _tkV(l):
    z = np.abs(l) < 0.03; L = where(z, 1.0, l); v = where(l > -0.5, 2 / L ** 2 * (1 / (1 + 2 * L) - _g(np.maximum(L + 1, 1e-9), np.maximum(L + 1, 1e-9))(np.maximum(2 * L + 2, 1e-9))), inf); near = integrate(lambda q: _tkq(q, _x1(l)) ** 2, 0 * l, 0 * l + 1); v = where(z, near, v); m4 = integrate(lambda q: _tkq(q, _x1(l)) ** 4, 0 * l, 0 * l + 1); return 0 * l, v, where(l > -1 / 3, 0.0, nan), where(l > -0.25, m4 / where(np.isfinite(v), v, 1.0) ** 2 - 3, where(l == -0.25, inf, nan))
def _irw(x, n, what):
    N = int(float(n.max())); k = np.arange(N + 1).astype('float64'); nn = _x1(n); e = _x1(where(x > n / 2, n - x, x)); p = nn - 1 if what == 'pdf' else nn; r = (where((k <= e) & (k <= nn), 1.0, 0.0) * where(k % 2 == 1, -1.0, 1.0) * exp(gln(nn + 1) - gln(k + 1) - gln(np.maximum(nn - k, 0.0) + 1)) * np.maximum(e - k, 0.0) ** p).sum(axis=-1) / G(p.reshape(n.shape) + 1); return r if what == 'pdf' else where(x > n / 2, 1 - r, r)
irwinhall = make('irwinhall', 'n', lambda n: (0.0, n), ok=lambda n: (n > 0) & (n == np.floor(n)), d=lambda x, n: _irw(x, n, 'pdf'), F=lambda x, n: _irw(x, n, 'cdf'), S=lambda x, n: _irw(n - x, n, 'cdf'), V=lambda n: (n / 2, n / 12, 0 * n, -6 / (5 * n)))


# ── on the circle, Bessel functions ────────────────────────────────
def _i0(k): return np.asarray(sp.i0e(k))
def _vmF(x, k, up=False):
    """The cdf on the whole line: whole turns count 1 each"""
    x0 = x; x = where(np.isinf(x), 0.0, x); turn = np.round(x / (2 * pi)); y = x - turn * 2 * pi; n = 60 + int(4 * math.sqrt(float(k.max()) + 1) * 3); j = np.arange(1, n).astype('float64'); e = _x1(k); s = (np.asarray(sp.ive(j, e)) / np.asarray(sp.ive(0.0, e)) * sin(j * _x1(y)) / j).sum(axis=-1) / pi; r = 0.5 + y / (2 * pi) + s
    end = np.isinf(x0); return where(end, where((x0 > 0) != up, 1.0, 0.0), where(up, 1 - r - turn, r + turn))
def _vmR(g, n, k): return g.vonmises(0.0, k, n)
_vm = dict(lp=lambda x, k: k * (cos(x) - 1) - math.log(2 * pi) - log(_i0(k)), H=lambda k: -k * np.asarray(sp.i1e(k)) / _i0(k) + math.log(2 * pi) + log(_i0(k)) + k)
vonmises = make('vonmises', 'kappa', ok=lambda k: k >= 0, F=lambda x, k: _vmF(x, k), S=lambda x, k: _vmF(x, k, True), V=lambda k: vonmises_line._stat(k), R=_vmR, **_vm)
vonmises._cdf_all = lambda x, s: _vmF(x, *s); vonmises._sf_all = lambda x, s: 1 - _vmF(x, *s); vonmises._ppf_all = lambda q, s: vonmises_line._ppf_all(q, s); vonmises._isf_all = lambda q, s: vonmises_line._isf_all(q, s)
vonmises_line = make('vonmises_line', 'kappa', (-pi, pi), F=lambda x, k: _vmF(x, k), S=lambda x, k: _vmF(-x, k), mid=lambda k: 0 * k, **_vm)
def _wcF(x, c): r = (1 + c) / (1 - c); return where(x < pi, np.arctan(r * np.tan(x / 2)) / pi, 1 - np.arctan(r * np.tan((2 * pi - x) / 2)) / pi)
wrapcauchy = make('wrapcauchy', 'c', (0.0, 2 * pi), ok=lambda c: (c > 0) & (c < 1), lp=lambda x, c: log((1 - c * c) / (2 * pi * (1 + c * c - 2 * c * cos(x)))), F=_wcF, Q=lambda q, c: where(q < 0.5, 2 * np.arctan((1 - c) / (1 + c) * np.tan(pi * q)), 2 * pi - 2 * np.arctan((1 - c) / (1 + c) * np.tan(pi * (1 - q)))), H=lambda c: math.log(2 * pi) + log1p(-c * c))
rice = make('rice', 'b', POS, ok=lambda b: b >= 0, lp=lambda x, b: log(x) - (x - b) ** 2 / 2 + log(_i0(x * b)), F=lambda x, b: ncx2._cdf(x * x, 0 * b + 2, b * b), S=lambda x, b: ncx2._sf(x * x, 0 * b + 2, b * b), mid=lambda b: b + 1, M=lambda k, b: 2.0 ** (k / 2) * math.gamma(1 + k / 2) * np.asarray(sp.hyp1f1(-k / 2, 1.0, -b * b / 2)))
def _lk(p, z): return log(np.asarray(sp.kve(p, z))) - z
norminvgauss = make('norminvgauss', 'a b', ok=lambda a, b: (a > 0) & (np.abs(b) < a), lp=lambda x, a, b: (lambda s: log(a / pi) + sqrt(a * a - b * b) + b * x + _lk(1.0, a * s) - log(s))(sqrt(1 + x * x)), mid=lambda a, b: b / sqrt(a * a - b * b), V=lambda a, b: (lambda g: (b / g, a * a / g ** 3, 3 * b / (a * sqrt(g)), 3 * (1 + 4 * b * b / (a * a)) / g))(sqrt(a * a - b * b)))
geninvgauss = make('geninvgauss', 'p b', POS, ok=lambda p, b: b > 0, lp=lambda x, p, b: (p - 1) * log(x) - b * (x + 1 / x) / 2 - math.log(2) - _lk(p, b), mid=lambda p, b: ((p - 1) + sqrt((p - 1) ** 2 + b * b)) / b, M=lambda k, p, b: exp(_lk(p + k, b) - _lk(p, b)))
def _ghlp(x, p, a, b): s2 = a * a - b * b; s = sqrt(1 + x * x); return p / 2 * log(s2) - _c - (p - 0.5) * log(a) - _lk(p, sqrt(s2)) + b * x + (p - 0.5) * log(s) + _lk(p - 0.5, a * s)
def _ghV(p, a, b): z = sqrt(a * a - b * b); r = [exp(_lk(p + k, z) - _lk(p, z)) / z ** k for k in range(5)]; m = b * r[1]; m2 = r[1] + b * b * r[2]; m3 = 3 * b * r[2] + b ** 3 * r[3]; m4 = 3 * r[2] + 6 * b * b * r[3] + b ** 4 * r[4]; v = m2 - m * m; return m, v, (m3 - 3 * m * m2 + 2 * m ** 3) / v ** 1.5, (m4 - 4 * m * m3 + 6 * m * m * m2 - 3 * m ** 4) / v ** 2 - 3
genhyperbolic = make('genhyperbolic', 'p a b', ok=lambda p, a, b: (a > 0) & (np.abs(b) < a), lp=_ghlp, mid=lambda p, a, b: b / sqrt(a * a - b * b), V=_ghV)
def _bwC(r): u = 1 + 1 / (r * r); return 2 / pi * sqrt(2 * u / (1 + sqrt(u)))
def _bwV(r): f = lambda k: (lambda x: x ** k * exp(rel_breitwigner._logpdf(x, _x1(r)))); m, m2 = (integrate(f(k), 0 * r, r) + integrate(f(k), r, 0 * r + inf) for k in (1, 2)); return m, m2 - m * m, nan * r, nan * r
rel_breitwigner = make('rel_breitwigner', 'rho', POS, lp=lambda x, r: log(_bwC(r)) - log1p(((x - r) * (x + r) / r) ** 2), mid=lambda r: r, V=_bwV)
alpha = make('alpha', 'a', POS, lp=lambda x, a: -2 * log(x) - _c - lndtr(a) - 0.5 * (a - 1 / x) ** 2, F=lambda x, a: ndtr(a - 1 / x) / ndtr(a), S=lambda x, a: (ndtr(1 / x - a) - ndtr(-a)) / ndtr(a), Q=lambda q, a: 1 / (a - ndtri(q * ndtr(a))), I=lambda q, a: 1 / (a + ndtri(ndtr(-a) + q * ndtr(a))), V=lambda a: (inf + 0 * a, inf + 0 * a, nan * a, nan * a))


# ── stable distributions, by Nolan's integrals ─────────────────────
def _stable(x, al, be, cdf):
    """Density or distribution function in Zolotarev's M-free form (S1), for arrays of one shape"""
    one = al == 1; flip = where(one & (be != 0), be < 0, x < 0); b = where(flip, -be, be); y = where(flip, -x, x); hp = pi / 2
    A = where(one, 1.5, al); zt = -b * np.tan(hp * A); xi = where(one, hp, np.arctan(-zt) / A); near = ~one & (y < 1e-12); yy = where(near | (y <= 0), 1.0, y); B = where(one & (b == 0), 1.0, b)
    lx = where(one, -hp * x * where(flip, -1.0, 1.0) / B, A / (A - 1) * log(yy)); up = where(one, True, A < 1)   # log of the factor before V; whether V rises with theta
    def lV(t, e=False):   # t: distance from the lower end of the interval, log V there
        w = (lambda v: _x1(v)) if e else (lambda v: v); a, x0, o, bb = w(A), w(xi), w(one), w(B); th = t - x0; c = np.maximum(where(t < (x0 + hp) / 2, cos(th), np.sin(hp - th)), 1e-300)
        r = log(np.maximum(cos(a * x0), 1e-300)) / (a - 1) + a / (a - 1) * (log(c) - log(np.maximum(np.sin(a * t), 1e-300))) + log(np.maximum(cos(a * x0 + (a - 1) * th), 1e-300)) - log(c)
        q = np.maximum(hp + bb * th, 1e-300); return where(o, math.log(2 / pi) + log(q) - log(c) + q * np.tan(np.clip(th, -hp + 1e-16, hp - 1e-16)) / bb, r)
    top = xi + hp; lo, hi = 0 * x, top
    for _ in range(60): m = (lo + hi) / 2; g = (lV(m) + lx > 0) == up; lo, hi = where(g, lo, m), where(g, m, hi)
    pk = (lo + hi) / 2
    def f(t): g = lV(t, True) + _x1(lx); e = exp(np.clip(g, -745.0, 709.0)); return exp(-e) if cdf else exp(np.clip(g, -745.0, 709.0) - e)
    s = integrate(f, 0 * x, pk) + integrate(f, pk, top); ca = al == 1
    if cdf:
        r = where(one, s / pi, where(A < 1, (hp - xi) / pi + s / pi, 1 - s / pi)); r = where(near, (hp - xi) / pi, r); r = where(flip, 1 - r, r); return where(ca & (be == 0), np.arctan(x) / pi + 0.5, r)
    r = where(one, s / (2 * np.abs(B)), A * s / (pi * np.abs(A - 1) * yy)); r = where(near, exp(gln(1 + 1 / A)) * cos(xi) / (pi * (1 + zt * zt) ** (1 / (2 * A))), r); return where(ca & (be == 0), 1 / (pi * (1 + x * x)), r)
def _stR(g, n, al, be):
    u = (np.asarray(g.uniform(size=n)).astype('float64') - 0.5) * pi; w = -log(1 - np.asarray(g.uniform(size=n)).astype('float64')); one = al == 1; a = where(one, 1.5, al); z = be * np.tan(pi * a / 2); x0 = np.arctan(z) / a
    r = (1 + z * z) ** (1 / (2 * a)) * np.sin(a * (u + x0)) / cos(u) ** (1 / a) * (cos(u - a * (u + x0)) / w) ** ((1 - a) / a); h = pi / 2 + be * u; return where(one, 2 / pi * (h * np.tan(u) - be * log(pi / 2 * w * cos(u) / h)), r)
class _Stable(rv_continuous):
    """For alpha = 1 a change of scale also moves the distribution"""
    def _call(self, core, a, k): return rv_continuous._call(self, lambda x, s, l, c: core(x, s, l + where(s[0] == 1, 2 / pi * s[1] * c * log(c), 0.0), c), a, k)
    def rvs(self, *a, size=None, random_state=None, **k):
        _, s, loc, scale = self._parse(a, k); d = where(s[0] == 1, 2 / pi * s[1] * scale * log(scale), 0.0); return rv_continuous.rvs(self, *s, loc + d, scale, size=size, random_state=random_state)
levy_stable = ALL['levy_stable'] = _Stable(name='levy_stable', shapes='alpha beta', ok=lambda a, b: (a > 0) & (a <= 2) & (np.abs(b) <= 1), sup=lambda a, b: (where((a < 1) & (b == 1), 0.0, -inf), where((a < 1) & (b == -1), 0.0, inf)), pdf=lambda x, a, b: _stable(x, a, b, False), cdf=lambda x, a, b: _stable(x, a, b, True), rvs=_stR, mid=lambda a, b: 0 * a,
                                          stat=lambda a, b: (where(a > 1, 0.0, nan), where(a == 2, 2.0, inf), where(a == 2, 0.0, nan), where(a == 2, 0.0, nan)))


# ── of test statistics ─────────────────────────────────────────────
kstwobign = make('kstwobign', sup=POS, S=lambda x: np.asarray(sp.kolmogorov(x)), F=lambda x: 1 - np.asarray(sp.kolmogorov(x)), d=lambda x: _ksp(x), mid=lambda: 0.9)
def _ksp(x):
    j = np.arange(1, 40).astype('float64'); e = _x1(x); hi = 8 * e.reshape(x.shape) * (where(j % 2 == 1, 1.0, -1.0) * j * j * exp(-2 * j * j * e * e)).sum(axis=-1); q = (2 * j - 1) ** 2 * pi * pi / 8; z = np.maximum(e, 0.02); lo = (math.sqrt(2 * pi) * exp(-q / (z * z)) * (2 * q / z ** 4 - 1 / z ** 2)).sum(axis=-1); return where(x > 0.8, hi, np.maximum(lo, 0.0))
def _smirnov(x, n):
    """P(D+ >= x) of n points (Birnbaum and Tingey)"""
    N = int(float(n.max())); j = np.arange(N + 1).astype('float64'); e, m = _x1(x), _x1(n); on = j <= m * (1 - e); a, b = 1 - e - j / m, e + j / m; l = gln(m + 1) - gln(j + 1) - gln(np.maximum(m - j, 0.0) + 1) + where(on & (a > 0), xlogy(m - j, np.maximum(a, 1e-300)), where(m == j, 0.0, -inf)) + (j - 1) * log(np.maximum(b, 1e-300)); return np.clip(x * where(on, exp(l), 0.0).sum(axis=-1), 0.0, 1.0)
def _smirnovd(x, n):
    """The density: that sum differentiated term by term"""
    N = int(float(n.max())); j = np.arange(N + 1).astype('float64'); y = np.maximum(x, 1e-300); e, m = _x1(y), _x1(n); a, b = np.maximum(1 - e - j / m, 0.0), e + j / m; on = (j <= m) & (a > 0); A = np.maximum(a, 1e-300)
    l = gln(m + 1) - gln(j + 1) - gln(np.maximum(m - j, 0.0) + 1) + (m - j) * log(A) + (j - 1) * log(b); r = where(on, exp(where(on, l, 0.0)) * (e * (m - j) / A - j * (1 / m + e) / b), 0.0).sum(axis=-1)
    return np.maximum(where(x * n <= 1, (1 + x) ** (n - 2) * (1 + n * x), where(n == 1, 1.0, r)), 0.0)
def _ksint(f, n, lo):
    """The integral of f(x, n) from lo to 1 for each n: these functions are smooth between multiples of 1 / 2n"""
    out = []; z, w = _nodes_gl(12)
    for m, a in zip(n.reshape(-1).tolist(), np.broadcast_to(lo, n.shape).reshape(-1).tolist()):
        # the kinks get weaker from one multiple to the next: past the first ones an even grid is enough; the logarithm of a density going to 0 needs short pieces at 1
        top = min(1.0, math.sqrt(20 / m)); k = min(int(2 * m), 40); c = k / (2 * m); e = {a, *(i / (2 * m) for i in range(k + 1)), *(c + (top - c) * i / 60 for i in range(61) if top > c)}
        if top == 1.0: e |= {1 - 0.5 ** i / (2 * m) for i in range(1, 25)}
        e = sorted(v for v in e if v == a or v > a + 1e-12); e = np.array(e); x = (e[:-1].reshape((-1, 1)) + (e[1:] - e[:-1]).reshape((-1, 1)) * z).reshape(-1); d = ((e[1:] - e[:-1]).reshape((-1, 1)) * w).reshape(-1)
        out.append(float((f(x, np.full(x.shape, m)) * d).sum()))
    return np.array(out, dtype='float64').reshape(n.shape)
def _ksh(D, n, lo): return _ksint(lambda x, m: (lambda p: -where(p > 0, p * log(where(p > 0, p, 1.0)), 0.0))(D._pdf_all(x, (m,))), n, lo)
ksone = make('ksone', 'n', UNIT, M=lambda k, n: _ksint(lambda x, n: k * x ** (k - 1) * _smirnov(x, n), n, 0 * n), H=lambda n: _ksh(ksone, n, 0 * n), ok=lambda n: (n >= 1) & (n == np.floor(n)), d=_smirnovd, S=_smirnov, F=lambda x, n: where(x * n <= 1, x * (1 + x) ** (n - 1), 1 - _smirnov(x, n)), mid=lambda n: 0.5 / sqrt(n))
def _kstwo1(x, n):
    """P(D_n < x): Marsaglia, Tsang and Wang's matrix, or Pelz and Good's expansion for many points"""
    n = int(n); s = n * x * x
    if x <= 0.5 / n: return 0.0
    if x >= 1: return 1.0
    if x >= 0.5 or s > 4: return 1 - 2 * float(_smirnov(np.asarray(x), np.asarray(float(n))))
    if n > 2000:
        z = math.sqrt(n) * x; q = pi * pi; k = [i + 0.5 for i in range(-20, 20)]; w = [i for i in range(-20, 21)]; z2 = z * z; g = [math.exp(-q * i * i / (2 * z2)) for i in k]; h = [math.exp(-q * i * i / (2 * z2)) for i in w]; r = math.sqrt(2 * pi)
        k0 = r / z * sum(g) / 2
        a1 = r / (12 * z ** 4) * sum((q * i * i - z2) * gi for i, gi in zip(k, g))
        a2 = r / (144 * z ** 7) / 2 * sum((6 * z ** 6 + 2 * z ** 4 + q * (2 * z ** 4 - 5 * z2) * i * i + q * q * (1 - 2 * z2) * i ** 4) * gi for i, gi in zip(k, g)) - r / (36 * z ** 3) / 2 * sum(q * i * i * hi for i, hi in zip(w, h))
        return min(1.0, max(0.0, k0 + a1 / math.sqrt(n) + a2 / n))
    k = int(n * x) + 1; h = k - n * x; m = 2 * k - 1; H = [[1.0 if i - j + 1 >= 0 else 0.0 for j in range(m)] for i in range(m)]
    for i in range(m): H[i][0] -= h ** (i + 1); H[m - 1][i] -= h ** (m - i)
    H[m - 1][0] += (2 * h - 1) ** m if 2 * h - 1 > 0 else 0.0; f = [math.lgamma(i + 1) for i in range(m + 2)]; H = [[H[i][j] / math.exp(f[i - j + 1]) if i - j + 1 > 0 else H[i][j] for j in range(m)] for i in range(m)]
    A, e, p, Q, eq = np.array(H, dtype='float64'), 0, n, np.eye(m), 0
    while p:
        if p & 1: Q = Q @ A; eq += e; t = float(np.abs(Q).max()); u = math.frexp(t)[1]; Q = Q * 2.0 ** -u; eq += u
        A = A @ A; e *= 2; u = math.frexp(float(np.abs(A).max()))[1]; A = A * 2.0 ** -u; e += u; p >>= 1
    return min(1.0, max(0.0, float(Q[k - 1, k - 1]) * math.exp(math.lgamma(n + 1) - n * math.log(n) + eq * math.log(2))))
def _each(g): return lambda x, n: np.array([g(a, b) for a, b in zip(x.reshape(-1).tolist(), np.broadcast_to(n, x.shape).reshape(-1).tolist())], dtype='float64').reshape(x.shape)
def _kstwoS(x, n): return 0.0 if x >= 1 else 2 * float(_smirnov(np.asarray(x), np.asarray(float(n)))) if x >= 0.5 or n * x * x > 4 else 1 - _kstwo1(x, n)
kstwo = make('kstwo', 'n', lambda n: (0.5 / n, 1.0), M=lambda k, n: (0.5 / n) ** k + _ksint(lambda x, n: k * x ** (k - 1) * _each(_kstwoS)(x, n), n, 0.5 / n), H=lambda n: _ksh(kstwo, n, 0.5 / n), ok=lambda n: (n >= 1) & (n == np.floor(n)), F=_each(_kstwo1), S=_each(_kstwoS), mid=lambda n: 0.85 / sqrt(n))
def _range(q, k):
    """P(range of k normal values < q)"""
    z, w = _nodes_gl(); e = _x1(_x1(q)); a = z * 17.0 - 8.5; d = ndtr(a + _x1(q)) - ndtr(a); return np.clip(k * (_phi(a) * d ** (_x1(k) - 1) * w).sum(axis=-1) * 17.0, 0.0, 1.0)
def _nodes_gl(m=96, _c={}):
    if m not in _c: x, w = sp.roots_legendre(m); _c[m] = ((x + 1) / 2, w / 2)
    return _c[m]
def _srF(q, k, df):
    q, k, df = np.broadcast_arrays(q, k, df); big = ~(df < 1e5); d = where(big, 100.0, df); z, w = _nodes_gl(96); c = sqrt(1.0 + 0 * d); sd = 1 / sqrt(2 * d); lo, hi = np.maximum(c - 9 * sd - 0.0, 1e-8), c + 9 * sd + 2 / d
    s = _x1(lo) + _x1(hi - lo) * z; e = _x1(d); g = exp(math.log(2) + e / 2 * log(e / 2) - gln(e / 2) + (e - 1) * log(s) - e * s * s / 2) * w * _x1(hi - lo); return where(big, _range(q, k), np.clip((g * _range(_x1(q) * s, np.broadcast_to(_x1(k), s.shape))).sum(axis=-1), 0.0, 1.0))
studentized_range = make('studentized_range', 'k df', POS, ok=lambda k, d: (k > 1) & (d > 0), F=_srF, mid=lambda k, d: 0 * k + 3.0)
