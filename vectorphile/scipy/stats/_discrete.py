"""The discrete families, each by its formulas for location 0."""
from __future__ import annotations
import math

import vectorphile.numpy as np
from vectorphile.scipy import special as sp
from vectorphile.scipy.stats._continuous import B, Bc, P, Pc, _x1, bln, exp, expm1, gln, inf, log, log1p, nan, ncx2, pi, sqrt, where, xlog1py, xlogy, zeta
from vectorphile.scipy.stats._dist import arr, rv_discrete

ALL = {}
_KEYS = dict(lp='logpmf', d='pmf', F='cdf', S='sf', M='mom', V='stat', H='entropy', R='rvs', LF='logcdf', LS='logsf')


def make(name, shapes, sup, ok=None, **f):
    k = {_KEYS[n]: v for n, v in f.items()}; k['sup'] = sup
    if ok is not None: k['ok'] = ok
    ALL[name] = globals()[name] = rv_discrete(name=name, shapes=shapes, **k); return ALL[name]


def _whole(v): return v == np.floor(v)
def _p01(p): return (p >= 0) & (p <= 1)
def _binom(n, k): return gln(n + 1) - gln(k + 1) - gln(n - k + 1)
def _div(a, b): return a / where(b == 0, nan, b)
binom = make('binom', 'n p', lambda n, p: (0.0, n), ok=lambda n, p: (n >= 0) & _whole(n) & _p01(p), lp=lambda k, n, p: _binom(n, k) + xlogy(k, p) + xlog1py(n - k, -p), F=lambda k, n, p: Bc(k + 1, np.maximum(n - k, 1e-300), p), S=lambda k, n, p: B(k + 1, np.maximum(n - k, 1e-300), p),
             V=lambda n, p: (n * p, n * p * (1 - p), _div(1 - 2 * p, sqrt(n * p * (1 - p))), _div(1 - 6 * p * (1 - p), n * p * (1 - p))), R=lambda g, s, n, p: g.binomial(n.astype('int64'), p, s))
bernoulli = make('bernoulli', 'p', lambda p: (0.0, 1.0), ok=_p01, d=lambda k, p: where(k == 1, p, 1 - p), F=lambda k, p: 1 - p, S=lambda k, p: p, V=lambda p: (p, p * (1 - p), _div(1 - 2 * p, sqrt(p * (1 - p))), _div(1 - 6 * p * (1 - p), p * (1 - p))), H=lambda p: -xlogy(p, p) - xlogy(1 - p, 1 - p), R=lambda g, s, p: g.binomial(1, p, s))
poisson = make('poisson', 'mu', lambda m: (0.0, inf), ok=lambda m: m >= 0, lp=lambda k, m: xlogy(k, m) - m - gln(k + 1), F=lambda k, m: Pc(k + 1, m), S=lambda k, m: P(k + 1, m), V=lambda m: (m, m, _div(1.0, sqrt(m)), _div(1.0, m)), R=lambda g, s, m: g.poisson(m, s))
geom = make('geom', 'p', lambda p: (1.0, inf), LS=lambda k, p: xlog1py(k, -p), ok=lambda p: (p > 0) & (p <= 1), lp=lambda k, p: xlog1py(k - 1, -p) + log(p), F=lambda k, p: where(p == 1, 1.0, -expm1(k * log1p(-where(p == 1, 0.5, p)))), S=lambda k, p: where(p == 1, 0.0, exp(k * log1p(-where(p == 1, 0.5, p)))), V=lambda p: (1 / p, (1 - p) / p ** 2, _div(2 - p, sqrt(1 - p)), _div(p * p - 6 * p + 6, 1 - p)), H=lambda p: -log(p) - log1p(-p) * (1 - p) / p, R=lambda g, s, p: g.geometric(p, s))
nbinom = make('nbinom', 'n p', lambda n, p: (0.0, inf), ok=lambda n, p: (n > 0) & (p > 0) & (p <= 1), lp=lambda k, n, p: gln(n + k) - gln(k + 1) - gln(n) + n * log(p) + xlog1py(k, -p), F=lambda k, n, p: B(n, k + 1, p), S=lambda k, n, p: Bc(n, k + 1, p), V=lambda n, p: (n * (1 - p) / p, n * (1 - p) / p ** 2, _div(2 - p, sqrt(n * (1 - p))), 6 / n + _div(p * p, n * (1 - p))), R=lambda g, s, n, p: g.negative_binomial(n, p, s))
def _hgV(M, n, N):
    m, v = n * N / M, N * n * (M - n) * (M - N) / (M * M * np.maximum(M - 1, 1e-300)); g = _div((M - 2 * n) * sqrt(np.maximum(M - 1, 0.0)) * (M - 2 * N), sqrt(n * N * (M - n) * (M - N)) * (M - 2)); h = M * (M + 1) - 6 * N * (M - N) - 6 * n * (M - n); h = h * (M - 1) * M * M + 6 * n * N * (M - n) * (M - N) * (5 * M - 6); return m, v, g, _div(h, n * N * (M - n) * (M - N) * (M - 2) * (M - 3))
hypergeom = make('hypergeom', 'M n N', lambda M, n, N: (np.maximum(N - (M - n), 0.0), np.minimum(n, N)), ok=lambda M, n, N: (M > 0) & (n >= 0) & (N >= 0) & (n <= M) & (N <= M) & _whole(M) & _whole(n) & _whole(N), lp=lambda k, M, n, N: _binom(n, k) + _binom(M - n, N - k) - _binom(M, N), V=_hgV, R=lambda g, s, M, n, N: g.hypergeometric(n.astype('int64'), (M - n).astype('int64'), N.astype('int64'), s))
nhypergeom = make('nhypergeom', 'M n r', lambda M, n, r: (0.0, n), ok=lambda M, n, r: (n >= 0) & (n <= M) & (r >= 0) & (r <= M - n) & _whole(M) & _whole(n) & _whole(r), lp=lambda k, M, n, r: where((r == 0) & (k == 0), 0.0, _binom(k + np.maximum(r, 1.0) - 1, k) + _binom(np.maximum(M - r - k, 0.0), np.minimum(n - k, np.maximum(M - r - k, 0.0))) - _binom(M, n)), V=lambda M, n, r: (r * n / (M - n + 1), r * (M + 1) * n / ((M - n + 1) * (M - n + 2)) * (1 - r / (M - n + 1)), *rv_discrete._stat(nhypergeom, M, n, r)[2:]))
randint = make('randint', 'low high', lambda a, b: (a, b - 1), ok=lambda a, b: (b > a) & _whole(a) & _whole(b), d=lambda k, a, b: 1 / (b - a), F=lambda k, a, b: (k - a + 1) / (b - a), S=lambda k, a, b: (b - k - 1) / (b - a), V=lambda a, b: ((a + b - 1) / 2, ((b - a) ** 2 - 1) / 12, 0 * a, -1.2 * ((b - a) ** 2 + 1) / ((b - a) ** 2 - 1)), H=lambda a, b: log(b - a), R=lambda g, s, a, b: np.floor(a + np.asarray(g.uniform(size=s)) * (b - a)))
logser = make('logser', 'p', lambda p: (1.0, inf), ok=lambda p: (p > 0) & (p < 1), lp=lambda k, p: k * log(p) - log(k) - log(-log1p(-p)), R=lambda g, s, p: g.logseries(p, s))
def _zM(k, a): ok = a > k + 1; return where(ok, zeta(where(ok, a - k, 2.0), 1.0) / zeta(a, 1.0), inf)
def _raw4(m1, m2, m3, m4): v = m2 - m1 * m1; return v, (m3 - 3 * m1 * m2 + 2 * m1 ** 3) / v ** 1.5, (m4 - 4 * m1 * m3 + 6 * m1 * m1 * m2 - 3 * m1 ** 4) / v ** 2 - 3
def _zV(a): m = [_zM(k, a) for k in range(1, 5)]; f = [where(np.isfinite(x), x, 1.0) for x in m]; v, g, h = _raw4(*f); return m[0], where(np.isfinite(m[1]), v, inf), where(np.isfinite(m[2]), g, inf), where(np.isfinite(m[3]), h, inf)
zipf = make('zipf', 'a', lambda a: (1.0, inf), ok=lambda a: a > 1, lp=lambda k, a: -a * log(k) - log(zeta(a, 1.0)), S=lambda k, a: zeta(a, k + 1) / zeta(a, 1.0), M=_zM, V=_zV, R=lambda g, s, a: g.zipf(a, s))
def _hn(n, a): N = int(float(np.asarray(n).max())); j = np.arange(1, N + 1).astype('float64'); return where(j <= _x1(n), j ** -_x1(a), 0.0).sum(axis=-1)
zipfian = make('zipfian', 'a n', lambda a, n: (1.0, n), ok=lambda a, n: (a >= 0) & (n > 0) & _whole(n), lp=lambda k, a, n: -a * log(k) - log(_hn(n, a)), M=lambda k, a, n: _hn(n, a - k) / _hn(n, a))
planck = make('planck', 'lambda_', lambda l: (0.0, inf), LS=lambda k, l: -l * (k + 1), lp=lambda k, l: -l * k + log(-expm1(-l)), F=lambda k, l: -expm1(-l * (k + 1)), S=lambda k, l: exp(-l * (k + 1)), V=lambda l: (1 / expm1(l), exp(-l) / expm1(-l) ** 2, 2 * np.cosh(l / 2), 4 + 2 * np.cosh(l)), H=lambda l: l * exp(-l) / -expm1(-l) - log(-expm1(-l)))
boltzmann = make('boltzmann', 'lambda_ N', lambda l, N: (0.0, N - 1), lp=lambda k, l, N: -l * k + log(expm1(-l) / expm1(-l * N)), F=lambda k, l, N: expm1(-l * (k + 1)) / expm1(-l * N))
dlaplace = make('dlaplace', 'a', lambda a: (-inf, inf), lp=lambda k, a: log(np.tanh(a / 2)) - a * np.abs(k), F=lambda k, a: where(k >= 0, 1 - exp(-a * k) / (exp(a) + 1), exp(a * (k + 1)) / (exp(a) + 1)), V=lambda a: (0 * a, 2 * exp(a) / expm1(a) ** 2, 0 * a, (2 * exp(a) * (exp(2 * a) + 10 * exp(a) + 1) / expm1(a) ** 4) / (2 * exp(a) / expm1(a) ** 2) ** 2 - 3), H=lambda a: a / np.sinh(a) - log(np.tanh(a / 2)))
def _skF(x, a, b): lo = x < 0; return where(lo, ncx2._cdf_all(2 * b, (np.maximum(-2 * x, 1e-9), 2 * a)), ncx2._sf_all(2 * a, (2 * (np.maximum(x, 0.0) + 1), 2 * b)))
skellam = make('skellam', 'mu1 mu2', lambda a, b: (-inf, inf), lp=lambda k, a, b: -(sqrt(a) - sqrt(b)) ** 2 + k / 2 * log(a / b) + log(np.asarray(sp.ive(np.abs(k), 2 * sqrt(a * b)))), F=lambda x, a, b: _skF(np.floor(x), a, b), V=lambda a, b: (a - b, a + b, (a - b) / (a + b) ** 1.5, 1 / (a + b)))
betabinom = make('betabinom', 'n a b', lambda n, a, b: (0.0, n), ok=lambda n, a, b: (n >= 0) & _whole(n) & (a > 0) & (b > 0), lp=lambda k, n, a, b: _binom(n, k) + bln(k + a, n - k + b) - bln(a, b))
def _bnbV(n, a, b): f = lambda k: where(a > k, a - k, 1.0); m1 = where(a > 1, n * b / f(1), inf); v = where(a > 2, n * b * (n + a - 1) * (a + b - 1) / (f(2) * f(1) ** 2), inf); g = where(a > 3, (2 * n + a - 1) * (2 * b + a - 1) / f(3) / sqrt(n * b * (n + a - 1) * (b + a - 1) / f(2)), inf); u = a - 2; h = u * (f(1) ** 2 * (a * a + a * (6 * b - 1) + 6 * (b - 1) * b) + 3 * n * n * ((a + 5) * b * b + (a + 5) * (a - 1) * b + 2 * (a - 1) ** 2) + 3 * (a - 1) * n * ((a + 5) * b * b + (a + 5) * (a - 1) * b + 2 * (a - 1) ** 2)); d = f(4) * f(3) * b * n * (a + b - 1) * (a + n - 1); return m1, v, g, where(a > 4, h / d - 3, inf)
betanbinom = make('betanbinom', 'n a b', lambda n, a, b: (0.0, inf), ok=lambda n, a, b: (n >= 0) & _whole(n) & (a > 0) & (b > 0), lp=lambda k, n, a, b: gln(n + k) - gln(k + 1) - gln(n) + bln(a + n, b + k) - bln(a, b), V=_bnbV)
def _ysV(a): f = lambda k: where(a > k, a - k, 1.0); return where(a > 1, a / f(1), inf), where(a > 2, a * a / (f(1) ** 2 * f(2)), inf), where(a > 3, sqrt(f(2)) * (a + 1) ** 2 / (a * f(3)), inf), where(a > 4, a + 3 + (11 * a ** 3 - 49 * a - 22) / (a * f(4) * f(3)), inf)
yulesimon = make('yulesimon', 'alpha', lambda a: (1.0, inf), lp=lambda k, a: where(np.isinf(k), -inf, log(a) + bln(where(np.isinf(k), 1.0, k), a + 1)), F=lambda k, a: 1 - k * exp(bln(k, a + 1)), S=lambda k, a: k * exp(bln(k, a + 1)), V=_ysV)
def _ncS(M, n, N, w): return np.maximum(0.0, N - (M - n)), np.minimum(N, n)
_ncO = lambda M, n, N, w: (M >= 0) & (n >= 0) & (N >= 0) & (w > 0) & (n <= M) & (N <= M) & _whole(M) & _whole(n) & _whole(N)
def _fsh(k, M, n, N, w):
    hi = int(float(N.max())); j = np.arange(hi + 1).astype('float64'); m, e, q = _x1(M), _x1(n), _x1(N); on = (j <= e) & (j <= q) & (q - j <= m - e); jj = where(on, j, np.maximum(0.0, q - (m - e))); l = where(on, _binom(e, jj) + _binom(m - e, q - jj) + jj * log(_x1(w)), -inf); top = l.max(axis=-1); return _binom(n, k) + _binom(M - n, N - k) + k * log(w) - top - log(exp(l - _x1(top)).sum(axis=-1))
nchypergeom_fisher = make('nchypergeom_fisher', 'M n N odds', _ncS, ok=_ncO, lp=_fsh)
def _wal(k, M, n, N, w):
    from vectorphile.scipy.stats._dist import integrate
    d = w * (n - k) + (M - n - (N - k)); full = d <= 0; dd = where(full, 1.0, d); a, b, c = _x1(k), _x1(N - k), _x1(dd); e = _x1(w); g = lambda y: c * exp(-c * y + xlogy(a, -expm1(-e * y)) + xlogy(b, -expm1(-y))); s = np.maximum(log((N + 2.0)) / np.minimum(w, 1.0), 1e-3) / 1.0; r = integrate(g, 0 * s, s, 401) + integrate(g, s, 0 * s + inf, 401); return where(full, 1.0, exp(_binom(n, k) + _binom(M - n, N - k)) * r)
nchypergeom_wallenius = make('nchypergeom_wallenius', 'M n N odds', _ncS, ok=_ncO, d=_wal)


class _PoissonBinom:
    """The number of successes of trials with different probabilities"""
    name = 'poisson_binom'
    def _p(self, p):
        q = np.array([1.0])
        for v in arr(p).reshape(-1).tolist(): z = np.zeros((1,)); q = np.concatenate([q * (1 - v), z]) + np.concatenate([z, q * v])
        return q
    def __call__(self, p, loc=0): q = self._p(p); return rv_discrete(values=(np.arange(q.shape[0]) + loc, q))
    def __getattr__(self, name):
        if name[0] == '_': raise AttributeError(name)
        if name in ('mean', 'var', 'std', 'median', 'stats', 'entropy', 'support', 'rvs'): return lambda p, loc=0, **k: getattr(self(p, loc), name)(**k)
        return lambda x, p, loc=0: getattr(self(p, loc), name)(x)
poisson_binom = ALL['poisson_binom'] = _PoissonBinom()
