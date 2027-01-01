"""Distributions of vectors, and the Anderson-Darling test"""
from __future__ import annotations
import math

import vectorphile.numpy as np
from vectorphile.scipy import special as sp
from vectorphile.scipy.stats._dist import arr, inf, rng_of

__all__ = ['multivariate_normal', 'multivariate_t', 'multinomial', 'dirichlet', 'anderson']


def _shape(size): return () if size is None else (size,) if isinstance(size, int) else tuple(size)
def _out(v): return float(v) if np.ndim(v) == 0 else v


class _Spread:
    """A covariance matrix: what the densities need of it"""
    def __init__(self, c, singular):
        w, V = np.linalg.eigh(c); top = float(np.abs(w).max()) if w.size else 0.0; e = 1e6 * 2.220446049250313e-16 * top
        if float(w.min()) < -e: raise ValueError('The input matrix must be symmetric positive semidefinite.')
        k = w > e; self.rank = int(k.sum())
        if self.rank < w.size and not singular: raise np.linalg.LinAlgError('When `allow_singular is False`, the input matrix must be symmetric positive definite.')
        self.U = V[:, k] / np.sqrt(w[k]); self.logdet = float(np.log(w[k]).sum()); self.half = V * np.sqrt(np.maximum(w, 0.0)); self.null = V[:, ~k] if self.rank < w.size else None; self.eps = e
    def maha(self, d):
        m = ((d @ self.U) ** 2).sum(axis=-1)
        if self.null is not None: m = np.where(np.sqrt(((d @ self.null) ** 2).sum(axis=-1)) > 1e3 * math.sqrt(self.eps) * 1e-3, inf, m)
        return m


def _center(mean, cov):
    c = 1.0 if cov is None else cov; m = None if mean is None else arr(mean).reshape(-1); c = arr(c); n = m.size if m is not None else c.shape[0] if c.ndim else 1
    if c.ndim == 0: c = np.eye(n) * float(c)
    elif c.ndim == 1: c = np.diag(c)
    if c.shape != (n, n): raise ValueError(f'Array `cov` must be square and match the {n} components of `mean`, not {tuple(c.shape)}.')
    return np.zeros(n) if m is None else m, c


def _points(x, n):
    x = arr(x)
    if x.ndim == 0: return x.reshape(1)
    return x.reshape(-1, 1) if x.ndim == 1 and n == 1 else x


class _Frozen:
    def __init__(self, dist, args, **k): self._d, self._a, self._k = dist, args, k
    def __getattr__(self, name):
        f = getattr(self.__dict__['_d'], name); a, k = self._a, self._k
        if name in ('pdf', 'logpdf', 'pmf', 'logpmf'): return lambda x: f(x, *a, **k)
        if name == 'rvs': return lambda size=1, random_state=None: f(*a, size=size, random_state=random_state)
        return lambda: f(*a)


class _Vector:
    singular = False
    def __call__(self, *a, seed=None, allow_singular=False, **k): return _Frozen(self, self._args(*a, **k), **({'allow_singular': allow_singular} if self.singular else {}))
    def _args(self, *a, **k):
        import inspect
        b = inspect.signature(self._names).bind(*a, **k); b.apply_defaults(); return tuple(b.arguments.values())
    def pdf(self, x, *a, **k): return _out(np.exp(self.logpdf(x, *a, **k)))


class _Normal(_Vector):
    singular = True
    def _names(mean=None, cov=1): ...
    _names = staticmethod(_names)
    def logpdf(self, x, mean=None, cov=1, allow_singular=False): m, c = _center(mean, cov); s = _Spread(c, allow_singular); return _out(-0.5 * (s.rank * math.log(2 * math.pi) + s.logdet + s.maha(_points(x, m.size) - m)))
    def rvs(self, mean=None, cov=1, size=1, random_state=None):
        m, c = _center(mean, cov); s = _Spread(c, True); n = _shape(size); r = (rng_of(random_state).standard_normal((*n, m.size)) @ s.half.T) + m; r = r[0] if n == (1,) else r; return _out(r[..., 0]) if m.size == 1 else r
    def entropy(self, mean=None, cov=1): m, c = _center(mean, cov); s = _Spread(c, True); return 0.5 * (s.rank * (math.log(2 * math.pi) + 1) + s.logdet)
    def fit(self, x, fix_mean=None, fix_cov=None): x = arr(x); m = x.mean(axis=0) if fix_mean is None else arr(fix_mean); d = x - m; return m, (d.T @ d) / x.shape[0] if fix_cov is None else arr(fix_cov)
    def mean(self, mean=None, cov=1): return _center(mean, cov)[0]
    def cov(self, mean=None, cov=1): return _center(mean, cov)[1]


class _T(_Vector):
    singular = True
    def _names(loc=None, shape=1, df=1): ...
    _names = staticmethod(_names)
    def logpdf(self, x, loc=None, shape=1, df=1, allow_singular=False):
        if df == inf: return multivariate_normal.logpdf(x, loc, shape, allow_singular)
        m, c = _center(loc, shape); s = _Spread(c, allow_singular); p = m.size; return _out(math.lgamma((df + p) / 2) - math.lgamma(df / 2) - 0.5 * (p * math.log(df * math.pi) + s.logdet) - (df + p) / 2 * np.log1p(s.maha(_points(x, p) - m) / df))
    def rvs(self, loc=None, shape=1, df=1, size=1, random_state=None):
        m, c = _center(loc, shape); g = rng_of(random_state); n = _shape(size); z = g.standard_normal((*n, m.size)) @ _Spread(c, True).half.T
        if df != inf: z = z / np.sqrt(np.asarray(g.chisquare(df, n)) / df).reshape(*n, 1)
        r = z + m; r = r[0] if n == (1,) else r; return _out(r[..., 0]) if m.size == 1 else r


class _Multinomial(_Vector):
    def _names(n, p): ...
    _names = staticmethod(_names)
    def _p(self, p): p = arr(p).copy(); p[..., -1] = 1 - p[..., :-1].sum(axis=-1); return p
    def logpmf(self, x, n, p): x, p = arr(x), self._p(p); ok = (x >= 0).all(axis=-1) & (x == np.floor(x)).all(axis=-1) & (x.sum(axis=-1) == n); y = np.maximum(x, 0.0); return _out(np.where(ok, math.lgamma(n + 1) + (sp.xlogy(y, p) - sp.gammaln(y + 1)).sum(axis=-1), -inf))
    def pmf(self, x, n, p): return _out(np.exp(self.logpmf(x, n, p)))
    def mean(self, n, p): return n * self._p(p)
    def cov(self, n, p): p = self._p(p); return n * (np.diag(p) - np.outer(p, p))
    def rvs(self, n, p, size=None, random_state=None): return rng_of(random_state).multinomial(n, self._p(p), size)


class _Dirichlet(_Vector):
    def _names(alpha): ...
    _names = staticmethod(_names)
    def logpdf(self, x, alpha):
        a, x = arr(alpha), arr(x)
        if bool((a <= 0).any()): raise ValueError('All parameters must be greater than 0')
        if x.shape[0] == a.size - 1: x = np.concatenate([x, (1 - x.sum(axis=0)).reshape(1, *x.shape[1:])])
        if float(np.abs(x.sum(axis=0) - 1).max()) > 1e-9: raise ValueError('The input vector `x` must lie within the normal simplex.')
        return _out(math.lgamma(float(a.sum())) - float(sp.gammaln(a).sum()) + sp.xlogy((a - 1).reshape(-1, *[1] * (x.ndim - 1)), x).sum(axis=0))
    def mean(self, alpha): a = arr(alpha); return a / a.sum()
    def var(self, alpha): a = arr(alpha); s = float(a.sum()); return a * (s - a) / (s * s * (s + 1))
    def cov(self, alpha): a = arr(alpha); s = float(a.sum()); m = a / s; return (np.diag(m) - np.outer(m, m)) / (s + 1)
    def entropy(self, alpha): a = arr(alpha); s = float(a.sum()); return float(sp.gammaln(a).sum()) - math.lgamma(s) + (s - a.size) * float(sp.digamma(arr([s]))[0]) - float(((a - 1) * sp.digamma(a)).sum())
    def rvs(self, alpha, size=1, random_state=None): return rng_of(random_state).dirichlet(arr(alpha), size)


multivariate_normal, multivariate_t, multinomial, dirichlet = _Normal(), _T(), _Multinomial(), _Dirichlet()


def anderson(x, dist='norm'):
    """Does x come from this family? The statistic with its critical values: norm, expon, logistic, gumbel (gumbel_l), gumbel_r"""
    from vectorphile.scipy import stats
    from vectorphile.optimize import OptimizeResult
    if dist not in ('norm', 'expon', 'logistic', 'gumbel', 'gumbel_l', 'gumbel_r', 'extreme1'): raise ValueError(f"Invalid distribution '{dist}'")
    y = np.sort(arr(x).reshape(-1)); n = y.size; m = float(y.mean()); d = {'extreme1': 'gumbel_l', 'gumbel': 'gumbel_l'}.get(dist, dist); lv = [15, 10, 5, 2.5, 1]
    if d == 'norm': a, b = m, float(y.std(ddof=1)); c, k = (0.561, 0.631, 0.752, 0.873, 1.035), 1 + 0.75 / n + 2.25 / n / n
    elif d == 'expon': a, b = 0.0, m; c, k = (0.916, 1.062, 1.321, 1.591, 1.959), 1 + 0.6 / n
    else:
        a, b = map(float, getattr(stats, d).fit(y)); c, k = ((0.426, 0.563, 0.660, 0.769, 0.906, 1.010), 1 + 0.25 / n) if d == 'logistic' else ((0.474, 0.637, 0.757, 0.877, 1.038), 1 + 0.2 / math.sqrt(n)); lv = [25, 10, 5, 2.5, 1, 0.5] if d == 'logistic' else [25, 10, 5, 2.5, 1]
    z = (y - a) / b; D = getattr(stats, d); i = np.arange(1, n + 1).astype('float64'); A = -n - float(((2 * i - 1) / n * (arr(D.logcdf(z)) + arr(D.logsf(z))[::-1])).sum())
    return OptimizeResult(statistic=A, critical_values=np.asarray([round(v / k, 3) for v in c]), significance_level=np.asarray(lv, dtype='float64'), fit_result=OptimizeResult(params=(a, b), success=True))
