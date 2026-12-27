"""Samples against distributions, transformations to normality, resampling, and statistics of bins."""
from __future__ import annotations
import functools
import itertools
import math

import vectorphile.numpy as np
from vectorphile.scipy import special as sp
from vectorphile.scipy._base import Result, public, real, scalar
from vectorphile.scipy.stats import _describe as D
from vectorphile.scipy.stats._describe import _center, _ranks, sample
from vectorphile.scipy.stats._dist import rng_of
from vectorphile.scipy.stats._tests import _A, _c2, _join, _n, _p, _rowwise, _side, _stat

inf, nan = math.inf, math.nan


def _dist(name):
    import vectorphile.scipy.stats as st
    return getattr(st, name)


def _cdf_of(cdf, args): f = _dist(cdf).cdf if isinstance(cdf, str) else getattr(cdf, 'cdf', cdf); return lambda x: _A(f(x, *args))


# ── Kolmogorov and Smirnov ─────────────────────────────────────────

def ks_1samp(x, cdf, args=(), alternative='two-sided', method='auto', *, axis=0, nan_policy='propagate', keepdims=False):
    """Does a sample come from this distribution? By the largest distance of the distribution functions"""
    _side(alternative); F = _cdf_of(cdf, args)
    def f(x):
        n = x.size; s = np.sort(x); c = F(s); i = np.arange(n).astype('float64'); up, dn = (i + 1) / n - c, c - i / n; a, b = int(np.argmax(up)), int(np.argmax(dn)); plus, minus = float(up[a]), float(dn[b])
        d, at, sign = (plus, a, 1) if alternative == 'greater' or alternative == 'two-sided' and plus > minus else (minus, b, -1)
        if alternative != 'two-sided': p = float(_dist('ksone').sf(d, n))
        elif method in ('auto', 'exact'): p = float(_dist('kstwo').sf(d, n))
        elif method == 'approx': p = 2 * float(_dist('ksone').sf(d, n))
        else: p = float(_dist('kstwobign').sf(d * math.sqrt(n)))
        return Result([('statistic', d), ('pvalue', min(max(p, 0.0), 1.0))], {'statistic_location': float(s[at]), 'statistic_sign': sign})
    return _rowwise(f, (x,), axis, nan_policy, keepdims)


def _outside(m, n, d, one):
    """P(a random path from (0, 0) to (m, n) comes as far as d = |i n - j m| from the diagonal)"""
    if d <= 0: return 1.0
    i = np.arange(m + 1); w = i.astype('float64'); p = np.zeros(m + 1)
    for s in range(1, m + n + 1):
        lo, hi = max(0, s - n), min(m, s); k = i[lo:hi + 1]; a, b = p[lo:hi + 1], np.concatenate([np.zeros(1), p[lo:hi]]) if lo == 0 else p[lo - 1:hi]; q = (w[lo:hi + 1] * b + (s - w[lo:hi + 1]) * a) / s
        g = k * n - (s - k) * m; p[lo:hi + 1] = np.where((g if one else np.abs(g)) >= d, 1.0, q)
    return float(p[m])


def ks_2samp(data1, data2, alternative='two-sided', method='auto', *, axis=0, nan_policy='propagate', keepdims=False):
    """Do two samples come from the same distribution?"""
    _side(alternative)
    if method not in ('auto', 'exact', 'asymp'): raise ValueError(f"Invalid value for method: {method!r}")
    def f(x, y):
        m, n = x.size, y.size
        if min(m, n) == 0: return _stat(nan, nan)
        z = np.concatenate([x, y]); a, b = np.sort(x), np.sort(y); g = _A(np.searchsorted(a, z, side='right')) * n - _A(np.searchsorted(b, z, side='right')) * m; i, j = int(np.argmax(-g)), int(np.argmax(g)); lo, hi = max(0, -int(g[i])), int(g[j])
        whole, at, sign = (lo, i, -1) if alternative == 'less' or alternative == 'two-sided' and lo > hi else (hi, j, 1); d = whole / (m * n); one = alternative != 'two-sided'
        if method == 'exact' or method == 'auto' and max(m, n) <= 10000: p = _outside(m, n, whole, one)
        elif one: h = m * n / (m + n); u, v = max(m, n), min(m, n); q = math.sqrt(h) * d; p = math.exp(-2 * q * q - 2 * q * (u + 2 * v) / math.sqrt(u * v * (u + v)) / 3)
        else: p = float(_dist('kstwo').sf(d, round(m * n / (m + n))))
        return Result([('statistic', d), ('pvalue', min(max(p, 0.0), 1.0))], {'statistic_location': float(z[at]), 'statistic_sign': sign})
    return _rowwise(f, (data1, data2), axis, nan_policy, keepdims, False)


def kstest(rvs, cdf, args=(), N=20, alternative='two-sided', method='auto', *, axis=0, nan_policy='propagate', keepdims=False):
    if isinstance(rvs, str) or callable(rvs): rvs = (_dist(rvs).rvs if isinstance(rvs, str) else rvs)(*args, size=N)
    k = dict(alternative=alternative, axis=axis, nan_policy=nan_policy, keepdims=keepdims)
    if isinstance(cdf, str) or callable(cdf) or hasattr(cdf, 'cdf'): return ks_1samp(rvs, cdf, args, method=method, **k)
    return ks_2samp(rvs, cdf, method=method, **k)


# ── Cramér and von Mises ───────────────────────────────────────────

def _cvm_inf(x):
    """The limit of the distribution of the statistic (Csörgő and Faraway 1996, 1.2)"""
    t = 0.0
    for k in range(60):
        y = 4 * k + 1.0; q = y * y / (16 * x); d = math.exp(math.lgamma(k + 0.5) - math.lgamma(k + 1.0) - 2 * q) * math.sqrt(y) * float(sp.kve(0.25, q)) / (math.pi ** 1.5 * math.sqrt(x)) if q < 350 else 0.0; t += d
        if d < 1e-17 * t or q >= 350: break
    return t


def _cvm_first(x):
    """The first term of the correction for small samples (1.8 there)"""
    K = lambda v, z: float(sp.kve(v, z)) * math.exp(-z) if z < 700 else 0.0; rp = math.sqrt(math.pi); r = 2 * math.sqrt(x); t = 0.0
    def e2(y): z = y * y / 4; return math.exp(-z) * (y / 2) ** 1.5 * (K(0.25, z) + K(0.75, z)) / rp
    def e3(y): z = y * y / 4; return math.exp(-z) * (y / 2) ** 2.5 * (2 * K(0.25, z) + 3 * K(0.75, z) - K(1.25, z)) / rp
    for k in range(60):
        m = 2 * k + 1; G = math.gamma(k + 0.5); a, b = x ** 0.75, x ** 1.25
        d = (m * G * e2((4 * k + 3) / r) / (9 * a) + G * e3((4 * k + 1) / r) / (72 * b) + 2 * (m + 2) * math.gamma(k + 1.5) * e3((4 * k + 5) / r) / (12 * b) + 7 * m * G * e2((4 * k + 1) / r) / (144 * a) + 7 * m * G * e2((4 * k + 5) / r) / (144 * a)) / (math.pi * math.gamma(k + 1)); t -= d
        if abs(d) < 1e-17 * abs(t) or d == 0 and k > 3: break
    return t


def cramervonmises(rvs, cdf, args=(), *, axis=0, nan_policy='propagate', keepdims=False):
    """Does a sample come from this distribution? By the mean squared distance"""
    F = _cdf_of(cdf, args)
    def f(x):
        n = x.size
        if n <= 1: raise D.TooFew('The sample must contain at least two observations.')
        c = F(np.sort(x)); w = 1 / (12 * n) + float((((2 * np.arange(1, n + 1) - 1) / (2 * n) - c) ** 2).sum()); p = 1.0 if w <= 1 / (12 * n) else 0.0 if w >= n / 3 else 1 - (_cvm_inf(w) * (1 + 1 / (12 * n)) + _cvm_first(w) / n); return _stat(w, min(max(p, 0.0), 1.0))
    return _rowwise(f, (rvs,), axis, nan_policy, keepdims)


@functools.lru_cache(maxsize=32)
def _cvmcount(m, n):
    """The chances of the values of sum (i n - j m)^2 along a random path, in units of the square of the common divisor"""
    g = math.gcd(m, n); M, N = m // g, n // g; rows = {0: (np.zeros(1, dtype='int64'), np.ones(1))}
    for s in range(1, m + n + 1):
        new = {}
        for i in range(max(0, s - n), min(m, s) + 1):
            v, w = [], []
            if i - 1 in rows: v.append(rows[i - 1][0]); w.append(rows[i - 1][1] * (i / s))
            if i in rows and s - i > 0: v.append(rows[i][0]); w.append(rows[i][1] * ((s - i) / s))
            v = np.concatenate(v) + (i * N - (s - i) * M) ** 2; w = np.concatenate(w); u, k = np.unique(v, return_inverse=True); new[i] = (u, np.bincount(k.reshape(-1), weights=w))
        rows = new
    return (*rows[m], g)


def cramervonmises_2samp(x, y, method='auto', *, axis=0, nan_policy='propagate', keepdims=False):
    """Do two samples come from the same distribution?"""
    if method not in ('auto', 'exact', 'asymptotic'): raise ValueError('method must be either auto, exact or asymptotic.')
    def f(x, y):
        m, n = x.size, y.size
        if m <= 1 or n <= 1: raise D.TooFew('x and y must contain at least two observations.')
        k, N = m * n, m + n; r = _ranks(np.concatenate([np.sort(x), np.sort(y)]))[0]; U = m * float(((r[:m] - np.arange(1, m + 1)) ** 2).sum()) + n * float(((r[m:] - np.arange(1, n + 1)) ** 2).sum()); T = U / (k * N) - (4 * k - 1) / (6 * N)
        if method == 'exact' or method == 'auto' and max(m, n) <= 20: v, w, g = _cvmcount(m, n); p = float(w[v * float(g * g) >= T * N * N * k * (1 - 1e-12) - 1e-9].sum())
        else: e = (1 + 1 / N) / 6; V = (N + 1) * (4 * k * N - 3 * (m * m + n * n) - 2 * k) / (45 * N * N * 4 * k); t = 1 / 6 + (T - e) / math.sqrt(45 * V); p = 1.0 if t < 0.003 else max(0.0, 1 - _cvm_inf(t))
        return _stat(T, min(p, 1.0))
    return _rowwise(f, (x, y), axis, nan_policy, keepdims, False)


def epps_singleton_2samp(x, y, t=(0.4, 0.8), *, axis=0, nan_policy='propagate', keepdims=False):
    """Do two samples come from the same distribution? By their characteristic functions"""
    t = real(t).reshape(-1)
    if bool((t <= 0).any()): raise ValueError('t must contain positive elements only.')
    def f(x, y):
        m, n = x.size, y.size; N = m + n
        if min(m, n) < 5: raise D.TooFew('x and y should have at least 5 elements')
        s = float(D.iqr(np.concatenate([x, y]))) / 2; u = t.reshape((-1, 1)) / s; g = lambda v: np.concatenate([np.cos(u * v), np.sin(u * v)], axis=0); a, b = g(x), g(y); cov = lambda v: _center(v) @ _center(v).T / v.shape[1]; C = N / m * cov(a) + N / n * cov(b); r = int(np.linalg.matrix_rank(np.linalg.pinv(C))); d = a.mean(axis=1) - b.mean(axis=1); w = N * float(d @ np.linalg.pinv(C) @ d)
        if max(m, n) < 25: w /= 1 + N ** -0.45 + 10.1 * (m ** -1.7 + n ** -1.7)
        return _stat(w, float(_c2(_A(w), float(r))))
    return _rowwise(f, (x, y), axis, nan_policy, keepdims, False)


def chatterjeexi(x, y, *, axis=0, y_continuous=False, method='asymptotic', nan_policy='propagate', keepdims=False):
    """Is y a function of x?"""
    if method != 'asymptotic': raise NotImplementedError('chatterjeexi(method=...): use permutation_test')
    def f(x, y):
        n = x.shape[-1]; y = np.take_along_axis(y, np.argsort(x, axis=-1, kind='stable'), axis=-1); r = _ranks(y, 'max')[0]; q = np.abs(np.diff(r, axis=-1)).sum(axis=-1)
        if y_continuous: s = 1 - 3 * q / (n * n - 1); sd = math.sqrt(0.4)
        else:
            l = _ranks(-y, 'max')[0]; s = 1 - n * q / (2 * ((n - l) * l).sum(axis=-1)); u = np.sort(r, axis=-1); v = np.cumsum(u, axis=-1); i = np.arange(1, n + 1); w = 2 * n - 2 * i + 1; A = (w * u * u).sum(axis=-1) / n ** 4; B = ((v + (n - i) * u) ** 2).sum(axis=-1) / n ** 5; C = (w * u).sum(axis=-1) / n ** 3; E = (l * (n - l)).sum(axis=-1) / n ** 3; sd = np.sqrt((A - 2 * B + C * C) / (E * E))
        return _stat(s, _n(-(math.sqrt(n) * s) / sd))
    return sample(2)(f)(x, y, axis=axis, nan_policy=nan_policy, keepdims=keepdims)


# ── transformations ────────────────────────────────────────────────

def _lowest(f, a=-2.0, b=2.0, tol=1e-11):
    """The place of the minimum of f, found from the two points a and b on (bracket, then golden section and parabolas)"""
    G = 1.618034; fa, fb = f(a), f(b)
    if fb > fa: a, b, fa, fb = b, a, fb, fa
    c = b + G * (b - a); fc = f(c)
    for _ in range(100):
        if not fc < fb: break
        a, b, c, fa, fb = b, c, c + G * (c - b), fb, fc; fc = f(c)
    lo, hi = min(a, c), max(a, c); x = w = v = b; fx = fw = fv = fb; d = e = 0.0
    for _ in range(200):
        m = (lo + hi) / 2; t = tol * abs(x) + 1e-12
        if abs(x - m) <= 2 * t - (hi - lo) / 2: break
        gold = True
        if abs(e) > t:
            r = (x - w) * (fx - fv); q = (x - v) * (fx - fw); p = (x - v) * q - (x - w) * r; q = 2 * (q - r); p = -p if q > 0 else p; q = abs(q); old, e = e, d
            if abs(p) < abs(q * old / 2) and q * (lo - x) < p < q * (hi - x): d = p / q; gold = False
        if gold: e = lo - x if x >= m else hi - x; d = 0.381966 * e
        u = x + (d if abs(d) >= t else math.copysign(t, d)); fu = f(u)
        if fu <= fx: lo, hi = (x, hi) if u >= x else (lo, x); v, w, x, fv, fw, fx = w, x, u, fw, fx, fu
        else:
            lo, hi = (u, hi) if u < x else (lo, u)
            if fu <= fw or w == x: v, w, fv, fw = w, u, fw, fu
            elif fu <= fv or v == x or v == w: v, fv = u, fu
    return x


def _logvar(l): m = l.max(axis=-1, keepdims=True); y = np.exp(l - m); c = y - y.mean(axis=-1, keepdims=True); return np.log((c * c).mean(axis=-1)) + 2 * m[..., 0]


def boxcox_llf(lmb, data, *, axis=0, keepdims=False, nan_policy='propagate'):
    """The log-likelihood of the parameter"""
    def f(x): l = np.log(x); n = x.shape[-1]; s = l.sum(axis=-1); return (lmb - 1) * s - n / 2 * (np.log((_center(l) ** 2).mean(axis=-1)) if lmb == 0 else _logvar(lmb * l) - 2 * math.log(abs(lmb)))
    return sample()(f)(data, axis=axis, nan_policy=nan_policy, keepdims=keepdims)


def _normal_middles(n): v = 0.5 ** (1 / n); u = (np.arange(1, n + 1) - 0.3175) / (n + 0.365); u[0], u[-1] = 1 - v, v; return _A(sp.ndtri(u))


def boxcox_normmax(x, brack=None, method='pearsonr', optimizer=None, *, ymax=None, nan_policy='propagate'):
    """The parameter that makes the data most normal"""
    x = real(x).reshape(-1)
    if not bool((x > 0).all()): raise ValueError('The data must be greater than zero')
    if method not in ('pearsonr', 'mle', 'all'): raise ValueError(f'Method {method} not recognized.')
    find = lambda f: float(optimizer(f)) if optimizer else _lowest(f, *(brack or (-2.0, 2.0))[:2]); q = _normal_middles(x.size); l = np.log(np.sort(x))
    def r(k): y = l if k == 0 else np.expm1(k * l) / k; a, b = q - q.mean(), y - y.mean(); return 1 - float((a * b).sum()) / math.sqrt(float((a * a).sum()) * float((b * b).sum()))
    a = {'pearsonr': lambda: find(r), 'mle': lambda: find(lambda k: -float(boxcox_llf(k, x)))}; return np.asarray([a['pearsonr'](), a['mle']()]) if method == 'all' else a[method]()


def _interval(f, best, alpha):
    """Where f has fallen by half a chi-square quantile on either side of its maximum"""
    goal = f(best) - 0.5 * float(sp.chdtri(1, alpha)); out = []
    for step in (-0.1, 0.1):
        b = best + step
        for _ in range(500):
            if f(b) < goal: break
            b += step
        lo, hi = best, b
        for _ in range(100): m = (lo + hi) / 2; lo, hi = (m, hi) if f(m) > goal else (lo, m)
        out.append((lo + hi) / 2)
    return tuple(out)


def boxcox(x, lmbda=None, alpha=None, optimizer=None, *, nan_policy='propagate'):
    """(x^l - 1) / l, by default with the l that makes the data most normal"""
    a = real(x)
    if lmbda is not None: return _A(sp.boxcox(a, lmbda))
    if a.ndim != 1: raise ValueError('Data must be 1-dimensional.')
    if not a.size: return a
    if bool((a == a[0]).all()): raise ValueError('Data must not be constant.')
    if bool((a <= 0).any()): raise ValueError('Data must be positive.')
    k = boxcox_normmax(a, method='mle', optimizer=optimizer); y = _A(sp.boxcox(a, k)); return (y, k) if alpha is None else (y, k, _interval(lambda v: float(boxcox_llf(v, a)), k, alpha))


def _yj(x, k): up = x >= 0; l = np.log1p(np.abs(x)); return np.where(up, l if k == 0 else np.expm1(k * l) / k, -l if k == 2 else -np.expm1((2 - k) * l) / (2 - k))


def yeojohnson_llf(lmb, data, *, axis=0, nan_policy='propagate', keepdims=False):
    def f(x): n = x.shape[-1]; return -n / 2 * np.log((_center(_yj(x, lmb)) ** 2).mean(axis=-1)) + (lmb - 1) * (np.sign(x) * np.log1p(np.abs(x))).sum(axis=-1)
    return sample()(f)(data, axis=axis, nan_policy=nan_policy, keepdims=keepdims)


def yeojohnson_normmax(x, brack=None, *, nan_policy='propagate'): a = real(x).reshape(-1); return 1.0 if not bool((a != 0).any()) else _lowest(lambda k: -float(yeojohnson_llf(k, a)), *(brack or (-2.0, 2.0))[:2])


def yeojohnson(x, lmbda=None, *, nan_policy='propagate'):
    """Box and Cox's transformation for numbers of either sign"""
    a = real(x)
    if lmbda is not None: return _yj(a, float(lmbda))
    k = yeojohnson_normmax(a); return _yj(a, k), k


# ── resampling ─────────────────────────────────────────────────────

def _vector(statistic, vectorized):
    """statistic with an axis argument; one that works on single samples is called for each row"""
    import inspect
    if vectorized is None:
        try: vectorized = 'axis' in inspect.signature(statistic).parameters
        except (TypeError, ValueError): vectorized = False
    if vectorized: return lambda *xs: _A(statistic(*xs, axis=-1)).astype('float64')
    def g(*xs):
        lead = np.broadcast_shapes(*(x.shape[:-1] for x in xs)); m = math.prod(lead); fl = [np.broadcast_to(x, (*lead, x.shape[-1])).reshape((m, x.shape[-1])) for x in xs]; return np.asarray([float(statistic(*(x[i] for x in fl))) for i in range(m)]).reshape(lead)
    return g


def _uniform(rng, shape): return _A((rng.random if hasattr(rng, 'random') and rng is not np.random else np.random.random)(shape))
def _last(xs, axis): return [np.moveaxis(real(x), axis, -1) if np.ndim(x) > 1 else real(x).reshape(-1) for x in xs]


def _extreme_p(null, obs, alternative, exact, n):
    """The share of the null distribution at least as extreme, with some room for rounding"""
    gap = np.maximum(1e-14, np.abs(1e-14 * obs)); extra = 0 if exact else 1; lo, hi = (_A((null <= obs + gap).sum(axis=0)) + extra) / (n + extra), (_A((null >= obs - gap).sum(axis=0)) + extra) / (n + extra); return _p(lo, hi, _side(alternative))


def permutation_test(data, statistic, *, permutation_type='independent', vectorized=None, n_resamples=9999, batch=None, alternative='two-sided', axis=0, rng=None, random_state=None):
    """The statistic of the data among those of the data shuffled; of all orders, when there are few enough"""
    xs = _last(data, axis); f = _vector(statistic, vectorized); g = rng_of(rng if rng is not None else random_state); obs = f(*xs); ns = [x.shape[-1] for x in xs]; N = sum(ns); k = len(xs)
    def run(rows): return np.concatenate([_A(rows(slice_)).reshape((-1, *obs.shape)) for slice_ in cuts], axis=0)
    put = lambda x, i: np.moveaxis(x[..., i], -2, 0)              # rows of indexes -> a new first axis
    if permutation_type == 'independent':
        total = math.factorial(N)
        for n in ns: total //= math.factorial(n)
        exact = total <= n_resamples; z = _join(xs); ends = [0, *itertools.accumulate(ns)]
        if exact:
            def rec(rest, sizes):
                if len(sizes) == 1: yield rest; return
                for c in itertools.combinations(rest, sizes[0]):
                    s = set(c)
                    for t in rec(tuple(v for v in rest if v not in s), sizes[1:]): yield c + t
            idx = np.asarray(list(rec(tuple(range(N)), ns)))
        else: total = int(n_resamples); idx = np.argsort(_uniform(g, (total, N)), axis=-1)
        rows = lambda c: f(*(put(z, idx[c][:, a:b]) for a, b in zip(ends, ends[1:])))
    elif permutation_type == 'pairings':
        n = ns[0]; total = math.factorial(n) ** k; exact = total <= n_resamples
        if exact: P = list(itertools.permutations(range(n))); q = np.asarray(P); w = np.asarray(list(itertools.product(range(len(P)), repeat=k))); idx = [q[w[:, i]] for i in range(k)]
        else: total = int(n_resamples); idx = [np.argsort(_uniform(g, (total, n)), axis=-1) for _ in range(k)]
        rows = lambda c: f(*(put(x, i[c]) for x, i in zip(xs, idx)))
    elif permutation_type == 'samples':
        n = ns[0]; one = k == 1; ys = xs if not one else [xs[0], -xs[0]]; m = len(ys); each = math.factorial(m); total = each ** n; exact = total <= n_resamples; P = np.asarray(list(itertools.permutations(range(m))))
        if exact: w = np.asarray(list(itertools.product(range(each), repeat=n)))
        else: total = int(n_resamples); w = np.minimum((_uniform(g, (total, n)) * each).astype('int64'), each - 1)
        Z = np.stack(np.broadcast_arrays(*ys))
        def rows(c):
            who = P[w[c]]; j = np.arange(n); new = [sum(np.where((who[..., i] == a).reshape((-1, *(1,) * (Z.ndim - 2), n)), Z[a], 0.0) for a in range(m)) for i in range(m)]; return f(*(new[:1] if one else new))
    else: raise ValueError("`permutation_type` must be in {'samples', 'pairings', 'independent'}.")
    step = int(batch or max(1, min(total, 4_000_000 // max(N, 1)))); cuts = [slice(i, min(i + step, total)) for i in range(0, total, step)]; null = run(rows); return Result([], {'statistic': scalar(obs), 'pvalue': scalar(_extreme_p(null, obs, alternative, exact, total)), 'null_distribution': null})


def monte_carlo_test(data, rvs, statistic, *, vectorized=None, n_resamples=9999, batch=None, alternative='two-sided', axis=0):
    """The statistic of the data among those of samples made by rvs"""
    many = isinstance(data, (list, tuple)) and len(data) and np.ndim(data[0]) > 0; xs = _last(data if many else (data,), axis); fs = tuple(rvs) if isinstance(rvs, (list, tuple)) else (rvs,)
    if len(fs) != len(xs): raise ValueError('If `rvs` is a sequence, `len(rvs)` must equal `len(data)`.')
    f = _vector(statistic, vectorized); obs = f(*xs); n = int(n_resamples); step = int(batch or n); null = np.concatenate([f(*(_A(r(size=(min(step, n - i), x.shape[-1]))) for r, x in zip(fs, xs))).reshape(-1) for i in range(0, n, step)]); null = null.reshape((n, *(1,) * obs.ndim)); return Result([], {'statistic': scalar(obs), 'pvalue': scalar(_extreme_p(null, obs, alternative, False, n)), 'null_distribution': null})


def bootstrap(data, statistic, *, n_resamples=9999, batch=None, vectorized=None, paired=False, axis=0, confidence_level=0.95, alternative='two-sided', method='BCa', bootstrap_result=None, rng=None, random_state=None):
    """A confidence interval for a statistic from samples drawn from the sample"""
    if method.lower() not in ('percentile', 'basic', 'bca'): raise ValueError("`method` must be in {'percentile', 'basic', 'bca'}")
    xs = _last(data, axis); f = _vector(statistic, vectorized); g = rng_of(rng if rng is not None else random_state); obs = f(*xs); n = int(n_resamples); how = method.lower(); N = sum(x.shape[-1] for x in xs); step = int(batch or max(1, min(n or 1, 4_000_000 // max(N, 1)))); parts = []
    for i in range(0, n, step):
        c = min(step, n - i); draw = lambda m: np.minimum((_uniform(g, (c, m)) * m).astype('int64'), m - 1)
        if paired: j = draw(xs[0].shape[-1]); take = [j] * len(xs)
        else: take = [draw(x.shape[-1]) for x in xs]
        parts.append(np.moveaxis(f(*(x[..., j] for x, j in zip(xs, take))).reshape((*obs.shape, c)), -1, 0))
    if bootstrap_result is not None: parts.append(np.moveaxis(_A(bootstrap_result.bootstrap_distribution), -1, 0))
    B = np.concatenate(parts, axis=0); a = (1 - confidence_level) / (2 if _side(alternative) == 'two-sided' else 1); qs = [np.full(obs.shape, a), np.full(obs.shape, 1 - a)]
    if how == 'bca':
        z0 = _A(sp.ndtri((_A((B < obs).sum(axis=0)) + _A((B <= obs).sum(axis=0))) / (2 * B.shape[0]))); num = den = 0.0
        def jack(x, h): m = x.shape[-1]; i = np.arange(m - 1); j = i + (i >= np.arange(m)[:, None]).astype('int64'); t = h(x[..., j]); u = (t.mean(axis=-1, keepdims=True) - t) * (m - 1); return (u ** 3).sum(axis=-1) / m ** 3, (u ** 2).sum(axis=-1) / m ** 2
        if paired: m = xs[0].shape[-1]; i = np.arange(m - 1); j = i + (i >= np.arange(m)[:, None]).astype('int64'); t = f(*(x[..., j] for x in xs)); u = (t.mean(axis=-1, keepdims=True) - t) * (m - 1); num, den = (u ** 3).sum(axis=-1) / m ** 3, (u ** 2).sum(axis=-1) / m ** 2
        else:
            for k, x in enumerate(xs): p, q = jack(x, lambda v, k=k: f(*(v if i == k else np.expand_dims(w, -2) for i, w in enumerate(xs)))); num, den = num + p, den + q
        acc = num / (6 * den ** 1.5); shift = lambda z: _n(z0 + (z0 + z) / (1 - acc * (z0 + z))); qs = [shift(_A(sp.ndtri(q))) for q in qs]
    S = np.sort(B, axis=0); m = S.shape[0]
    def at(q): v = np.clip(np.where(np.isnan(q), 0.0, q), 0.0, 1.0) * (m - 1); i = np.floor(v).astype('int64'); lo, hi = (np.take_along_axis(S, np.expand_dims(np.minimum(w, m - 1), 0), axis=0)[0] for w in (i, i + 1)); return np.where(np.isnan(q), nan, lo + (hi - lo) * (v - i))
    lo, hi = at(qs[0]), at(qs[1])
    if how == 'basic': lo, hi = 2 * obs - hi, 2 * obs - lo
    if alternative == 'less': lo = np.full(obs.shape, -inf)
    if alternative == 'greater': hi = np.full(obs.shape, inf)
    return Result([], {'confidence_interval': Result([('low', scalar(lo)), ('high', scalar(hi))]), 'bootstrap_distribution': np.moveaxis(B, 0, -1), 'standard_error': scalar(np.std(B, axis=0, ddof=1))})


# ── statistics of bins ─────────────────────────────────────────────

def binned_statistic_dd(sample, values, statistic='mean', bins=10, range=None, expand_binnumbers=False, binned_statistic_result=None):
    """A statistic of the values in each cell of a grid"""
    X = [real(v).reshape(-1) for v in sample] if isinstance(sample, (list, tuple)) else (lambda s: [s[:, i] for i in builtins_range(s.shape[1])] if s.ndim > 1 else [s])(real(sample)); d, n = len(X), X[0].size; V = real(values); rows = V.reshape((-1, n))
    bins = [bins] * d if isinstance(bins, int) else list(bins); edges, where = [], []
    if len(bins) != d: raise ValueError('The dimension of bins must be equal to the dimension of the sample x.')
    for i, (x, b) in enumerate(zip(X, bins)):
        if np.ndim(b) == 0:
            lo, hi = (float(x.min()), float(x.max())) if range is None or range[i] is None else map(float, range[i])
            if lo == hi: lo, hi = lo - 0.5, hi + 0.5
            e = np.linspace(lo, hi, int(b) + 1)
        else: e = real(b)
        k = _A(np.searchsorted(e, x, side='right')); g = np.diff(e); dec = int(-math.log10(float(g.min()))) + 6; k = np.where((x >= e[-1]) & (np.round(x, dec) == np.round(e[-1], dec)), k - 1, k); edges.append(e); where.append(k)
    shape = [e.size + 1 for e in edges]; flat = functools.reduce(lambda a, b: a * b[1] + b[0], zip(where[1:], shape[1:]), where[0]); size = math.prod(shape); cnt = np.bincount(flat, minlength=size).astype('float64'); some = np.maximum(cnt, 1); out = []
    order = np.argsort(flat, kind='stable'); start = np.concatenate([np.zeros(1, dtype='int64'), np.cumsum(cnt).astype('int64')]).tolist()
    for v in rows:
        s = lambda w: np.bincount(flat, weights=w, minlength=size)
        if statistic == 'count': r = cnt
        elif statistic == 'sum': r = s(v)
        elif statistic == 'mean': r = np.where(cnt > 0, s(v) / some, nan)
        elif statistic == 'std': m = s(v) / some; r = np.where(cnt > 0, np.sqrt(s((v - m[flat]) ** 2) / some), nan)
        elif statistic in ('min', 'max'): r = np.full(size, inf if statistic == 'min' else -inf); getattr(np, statistic + 'imum').at(r, flat, v); r = np.where(cnt > 0, r, nan)
        elif statistic == 'median' or callable(statistic):
            h = (lambda q: float(np.median(q))) if statistic == 'median' else (lambda q: float(statistic(q)))
            try: none = h(v[:0])
            except Exception: none = nan
            w = v[order]; r = np.asarray([h(w[a:b]) if b > a else none for a, b in zip(start, start[1:])])
        else: raise ValueError(f'invalid statistic {statistic!r}')
        out.append(r.reshape(tuple(shape))[tuple(slice(1, -1) for _ in shape)])
    r = np.stack(out).reshape((*V.shape[:-1], *(k - 2 for k in shape))); num = (np.stack(where) if d > 1 else where[0]) if expand_binnumbers else flat; return Result([('statistic', r), ('bin_edges', edges), ('binnumber', num)])


builtins_range = range


def binned_statistic(x, values, statistic='mean', bins=10, range=None):
    b = [bins] if np.ndim(bins) == 0 else [bins]; r = binned_statistic_dd([x], values, statistic, b, None if range is None else [range] if np.ndim(range) == 1 else range); return Result([('statistic', r[0]), ('bin_edges', r[1][0]), ('binnumber', r[2])])


def binned_statistic_2d(x, y, values, statistic='mean', bins=10, range=None, expand_binnumbers=False):
    b = [bins, bins] if np.ndim(bins) == 0 or np.ndim(bins) == 1 and len(bins) not in (1, 2) else list(bins) * (2 if len(bins) == 1 else 1); r = binned_statistic_dd([x, y], values, statistic, b, range, expand_binnumbers); return Result([('statistic', r[0]), ('x_edge', r[1][0]), ('y_edge', r[1][1]), ('binnumber', r[2])])


__all__ = public(globals(), 'sample', 'rng_of')
