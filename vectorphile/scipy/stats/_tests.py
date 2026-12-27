"""Hypothesis tests and correlations. All of them work on rows of samples at once; exact distributions are counted, not simulated."""
from __future__ import annotations
import functools
import math

import vectorphile.numpy as np
from vectorphile.scipy import special as sp
from vectorphile.scipy._base import Result, public, real, scalar
from vectorphile.scipy.stats import _describe as D
from vectorphile.scipy.stats._describe import _center, _order, _ranks, _ties, sample

inf, nan = math.inf, math.nan
_A = lambda v: np.asarray(v)
_n = lambda z: _A(sp.ndtr(z))
_t = lambda t, df: _A(sp.stdtr(df, t))
_c2 = lambda x, df: _A(sp.chdtrc(df, x))
_f = lambda x, a, b: _A(sp.fdtrc(a, b, x))
_stat = lambda s, p, **k: Result([('statistic', s), ('pvalue', p)], k)


def _side(alternative):
    if alternative not in ('two-sided', 'less', 'greater'): raise ValueError("`alternative` must be one of 'two-sided', 'less', or 'greater'.")
    return alternative


def _p(lower, upper, alternative):
    """The p-value from the two one-sided ones"""
    return {'less': lambda: lower, 'greater': lambda: upper, 'two-sided': lambda: np.minimum(2 * np.minimum(lower, upper), 1.0)}[_side(alternative)]()


def _pn(z, alternative): return _p(_n(z), _n(-z), alternative)
def _pt(t, df, alternative): return _p(_t(t, df), _t(-t, df), alternative)
def _var(x): n = x.shape[-1]; return (_center(x) ** 2).sum(axis=-1) / (n - 1) if n > 1 else np.full(x.shape[:-1], nan)
def _join(xs): lead = np.broadcast_shapes(*(x.shape[:-1] for x in xs)); return np.concatenate([np.broadcast_to(x, (*lead, x.shape[-1])) for x in xs], axis=-1)
def _parts(x, ns): i = 0; out = []; [out.append(x[..., i:(i := i + n)]) for n in ns]; return out


def _groups(f, samples, axis, nan_policy, keepdims, **k):
    if len(samples) < 2: raise TypeError(f'at least two samples are required; got {len(samples)}.')
    return sample(len(samples), False)(lambda *x: f(x, **k))(*samples, axis=axis, nan_policy=nan_policy, keepdims=keepdims)


def _ratio(a, b): return np.where(b == 0, np.where(a == 0, nan, np.sign(a) * inf), a / np.where(b == 0, 1.0, b))


# ── means ──────────────────────────────────────────────────────────

class TtestResult(Result):
    """statistic, pvalue; also df and confidence_interval()"""
    def confidence_interval(self, confidence_level=0.95):
        if not 0 <= confidence_level <= 1: raise ValueError('`confidence_level` must be a number between 0 and 1.')
        q = (1 + confidence_level) / 2 if self._alternative == 'two-sided' else confidence_level; w = _A(sp.stdtrit(self.df, q)) * self._error; lo, hi = self._estimate - w, self._estimate + w
        if self._alternative == 'less': lo = _A(lo) * 0 - inf
        if self._alternative == 'greater': hi = _A(hi) * 0 + inf
        return Result([('low', scalar(lo)), ('high', scalar(hi))])


def _tresult(d, se, df, alternative, at=0.0): t = _ratio(_A(d), _A(se)); return TtestResult([('statistic', t), ('pvalue', _pt(t, df, alternative))], {'df': df + 0 * t, '_estimate': d + at, '_error': se, '_alternative': alternative})


def ttest_1samp(a, popmean, axis=0, nan_policy='propagate', alternative='two-sided', *, keepdims=False):
    """Is the mean popmean?"""
    m = real(popmean); m = np.moveaxis(m, axis, -1)[..., 0] if m.ndim and axis is not None and m.ndim == np.ndim(a) else m
    return sample()(lambda x: _tresult(x.mean(axis=-1) - m, np.sqrt(_A(_var(x)) / max(x.shape[-1], 1)), x.shape[-1] - 1.0, alternative, m))(a, axis=axis, nan_policy=nan_policy, keepdims=keepdims)


def ttest_rel(a, b, axis=0, nan_policy='propagate', alternative='two-sided', *, keepdims=False):
    """Do pairs of values have the same mean?"""
    if axis is not None and np.shape(a)[axis] != np.shape(b)[axis]: raise ValueError('unequal length arrays')
    return sample(2)(lambda x, y: _tresult((x - y).mean(axis=-1), np.sqrt(_A(_var(x - y)) / max(x.shape[-1], 1)), x.shape[-1] - 1.0, alternative))(a, b, axis=axis, nan_policy=nan_policy, keepdims=keepdims)


def _two(m1, v1, n1, m2, v2, n2, equal_var, alternative):
    if equal_var: df = n1 + n2 - 2.0; se = np.sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / df * (1 / n1 + 1 / n2))
    else: a, b = v1 / n1, v2 / n2; s = a + b; w = a * a / (n1 - 1) + b * b / (n2 - 1); df = np.where(w == 0, 1.0, s * s / np.where(w == 0, 1.0, w)); se = np.sqrt(s)
    return _tresult(m1 - m2, se, df, alternative)


def ttest_ind(a, b, *, axis=0, equal_var=True, nan_policy='propagate', alternative='two-sided', trim=0, method=None, keepdims=False):
    """Do two independent samples have the same mean? equal_var=False: Welch's test; trim: Yuen's"""
    if not 0 <= trim < 0.5: raise ValueError('Trimming percentage should be 0 <= `trim` < .5.')
    if method is not None: raise NotImplementedError('ttest_ind(method=...): use permutation_test')
    def cut(x):
        n = x.shape[-1]; k = int(trim * n)
        if not k: return x.mean(axis=-1), _var(x), float(n)
        s = np.sort(x, axis=-1); w = np.concatenate([np.repeat(s[..., k:k + 1], k, axis=-1), s[..., k:n - k], np.repeat(s[..., n - k - 1:n - k], k, axis=-1)], axis=-1); h = n - 2 * k; return s[..., k:n - k].mean(axis=-1), (_center(w) ** 2).sum(axis=-1) / (h - 1), float(h)
    return sample(2, False)(lambda x, y: _two(*cut(x), *cut(y), equal_var, alternative))(a, b, axis=axis, nan_policy=nan_policy, keepdims=keepdims)


def ttest_ind_from_stats(mean1, std1, nobs1, mean2, std2, nobs2, equal_var=True, alternative='two-sided'):
    r = _two(real(mean1), real(std1) ** 2, real(nobs1), real(mean2), real(std2) ** 2, real(nobs2), equal_var, alternative); return Result([('statistic', scalar(r[0])), ('pvalue', scalar(r[1]))])


def f_oneway(*samples, axis=0, equal_var=True, nan_policy='propagate', keepdims=False):
    """Do all samples have the same mean? equal_var=False: Welch's test"""
    def f(xs):
        k, ns = len(xs), [float(x.shape[-1]) for x in xs]; N = sum(ns); ms = [_A(x.mean(axis=-1)) for x in xs]
        if equal_var:
            m = _A(_join(xs).mean(axis=-1)); within = sum((_center(x) ** 2).sum(axis=-1) for x in xs); between = sum(n * (a - m) ** 2 for n, a in zip(ns, ms)); F = _ratio(_A(between / (k - 1)), _A(within / (N - k))); return _stat(F, _f(F, k - 1.0, N - k))
        w = [_A(n / _var(x)) for n, x in zip(ns, xs)]; W = sum(w); m = sum(a * b for a, b in zip(w, ms)) / W; h = sum((1 - a / W) ** 2 / (n - 1) for a, n in zip(w, ns)); F = sum(a * (b - m) ** 2 for a, b in zip(w, ms)) / (k - 1) / (1 + 2 * (k - 2) / (k * k - 1) * h); return _stat(F, _f(F, k - 1.0, (k * k - 1) / (3 * h)))
    return _groups(f, samples, axis, nan_policy, keepdims)


def alexandergovern(*samples, nan_policy='propagate', axis=0, keepdims=False):
    """Do all samples have the same mean, whatever their variances?"""
    def f(xs):
        ns = [x.shape[-1] for x in xs]; ms = [_A(x.mean(axis=-1)) for x in xs]; s2 = [_A(_var(x)) / n for x, n in zip(xs, ns)]; W = sum(1 / s for s in s2); m = sum(a / s for a, s in zip(ms, s2)) / W; A = 0.0
        for a, s, n in zip(ms, s2, ns):
            v = n - 1; q = v - 0.5; b = 48 * q * q; t2 = (a - m) ** 2 / s; c = np.sqrt(q * np.log1p(t2 / v)); A = A + (c + (c ** 3 + 3 * c) / b - (4 * c ** 7 + 33 * c ** 5 + 240 * c ** 3 + 855 * c) / (10 * b * b + 8 * b * c ** 4 + 1000 * b)) ** 2
        return _stat(A, _c2(A, len(xs) - 1.0))
    return _groups(f, samples, axis, nan_policy, keepdims)


class TukeyHSDResult(Result):
    def confidence_interval(self, confidence_level=0.95):
        from vectorphile.scipy.stats import studentized_range
        w = _A(studentized_range.ppf(confidence_level, self._k, self._df)) * self._se; return Result([('low', self.statistic - w), ('high', self.statistic + w)])


def tukey_hsd(*samples, equal_var=True):
    """Every pair of means compared, with one error rate for all of them; equal_var=False: Games and Howell"""
    from vectorphile.scipy.stats import studentized_range
    xs = [real(x).reshape(-1) for x in samples]; k = len(xs); n = np.asarray([float(x.size) for x in xs]); m = np.asarray([float(x.mean()) for x in xs]); v = np.asarray([float(_var(x)) for x in xs]); d = m[:, None] - m[None, :]
    if equal_var: df = float(n.sum()) - k; se = np.sqrt(float((v * (n - 1)).sum()) / df * (1 / n[:, None] + 1 / n[None, :]) / 2); dfs = np.full((k, k), df)
    else: q = v / n; s = q[:, None] + q[None, :]; dfs = s * s / (q[:, None] ** 2 / (n[:, None] - 1) + q[None, :] ** 2 / (n[None, :] - 1)); se = np.sqrt(s / 2)
    return TukeyHSDResult([], {'statistic': d, 'pvalue': _A(studentized_range.sf(np.abs(d) / se, float(k), dfs)), '_se': se, '_df': dfs, '_k': float(k)})


# ── correlations and lines ─────────────────────────────────────────

class PearsonRResult(Result):
    @property
    def correlation(self): return self.statistic
    def confidence_interval(self, confidence_level=0.95, method=None):
        r, n = _A(self.statistic), self._n; a = self._alternative
        if n <= 3: lo, hi = r * 0 - 1, r * 0 + 1
        else: w = float(sp.ndtri((1 + confidence_level) / 2 if a == 'two-sided' else confidence_level)) / math.sqrt(n - 3); z = np.arctanh(r); lo, hi = np.tanh(z - w), np.tanh(z + w)
        return Result([('low', scalar(r * 0 - 1 if a == 'less' else lo)), ('high', scalar(r * 0 + 1 if a == 'greater' else hi))])


def _corr(x, y):
    a, b = _center(x), _center(y); sa, sb = np.sqrt(_A((a * a).sum(axis=-1, keepdims=True))), np.sqrt(_A((b * b).sum(axis=-1, keepdims=True))); flat = (np.minimum(_A(x == x[..., :1]).all(axis=-1), 1) > 0) | (np.minimum(_A(y == y[..., :1]).all(axis=-1), 1) > 0)
    return np.where(flat, nan, np.clip((a / np.where(sa == 0, 1.0, sa) * (b / np.where(sb == 0, 1.0, sb))).sum(axis=-1), -1.0, 1.0))


def _rp(r, n, alternative):
    """The p-value of a correlation of n pairs"""
    h = n / 2 - 1; lo, hi = _A(sp.betainc(h, h, (1 + r) / 2)), _A(sp.betainc(h, h, (1 - r) / 2)); return _p(lo, hi, alternative)


def _pearson(x, y, alternative):
    if x.shape[-1] != y.shape[-1]: raise ValueError('`x` and `y` must have the same length along `axis`.')
    n = x.shape[-1]
    if n < 2: raise ValueError('`x` and `y` must have length at least 2.')
    r = _corr(x, y); return PearsonRResult([('statistic', r), ('pvalue', _rp(r, n, alternative) if n > 2 else np.where(np.isnan(r), nan, 1.0))], {'_n': _Fixed(n), '_alternative': alternative})


class _Fixed(float):
    """A number that is not one of the results"""


def pearsonr(x, y, *, alternative='two-sided', method=None, axis=0):
    """The correlation of two variables, and whether it could be 0"""
    if method is not None: raise NotImplementedError('pearsonr(method=...): use permutation_test')
    return sample(2)(lambda a, b: _pearson(a, b, _side(alternative)))(x, y, axis=axis)


def pointbiserialr(x, y, *, axis=0, nan_policy='propagate', keepdims=False): return sample(2)(lambda a, b: SignificanceResult(list(zip(('statistic', 'pvalue'), _pearson(a, b, 'two-sided')))))(x, y, axis=axis, nan_policy=nan_policy, keepdims=keepdims)


class SignificanceResult(Result):
    @property
    def correlation(self): return self.statistic


def spearmanr(a, b=None, axis=0, nan_policy='propagate', alternative='two-sided'):
    """The correlation of the ranks; for a table, of every pair of its columns"""
    x = real(a); _side(alternative)
    if axis is None: x, b, axis = x.reshape(-1), None if b is None else real(b).reshape(-1), 0
    x = np.moveaxis(x, axis, -1) if x.ndim > 1 else x.reshape((1, -1))
    if b is not None: y = real(b); x = np.concatenate([x, np.moveaxis(y, axis, -1) if y.ndim > 1 else y.reshape((1, -1))], axis=0)
    k, n = x.shape; bad = np.isnan(x)
    if k < 2: raise ValueError('`spearmanr` needs at least 2 variables to compare')
    if bool(bad.any()):
        if nan_policy == 'raise': raise ValueError('The input contains nan values')
        if nan_policy == 'omit':
            R, P = np.ones((k, k)), np.zeros((k, k))
            for i in range(k):
                for j in range(i): ok = ~(bad[i] | bad[j]); r = spearmanr(x[i][ok], x[j][ok], alternative=alternative); R[i, j] = R[j, i] = r[0]; P[i, j] = P[j, i] = r[1]
            return SignificanceResult([('statistic', R if k > 2 else float(R[0, 1])), ('pvalue', P if k > 2 else float(P[0, 1]))])
    q = _ranks(np.where(bad, 0.0, x))[0]; c = _center(q); s = np.sqrt((c * c).sum(axis=-1, keepdims=True)); flat = (s == 0) | bad.any(axis=-1, keepdims=True); c = c / np.where(s == 0, 1.0, s); R = np.clip(c @ c.T, -1.0, 1.0); R = np.where(flat | flat.T, nan, np.where(np.eye(k) > 0, 1.0, R))
    df = n - 2.0; T = R * np.sqrt(np.maximum(df / np.where(np.abs(R) == 1, 1.0, (R + 1) * (1 - R)), 0.0)); T = np.where(np.abs(R) == 1, np.sign(R) * inf, T); P = _pt(T, df, alternative)
    return SignificanceResult([('statistic', R if k > 2 else float(R[0, 1])), ('pvalue', P if k > 2 else float(P[0, 1]))])


def _swaps(r):
    """How many pairs of whole numbers stand in the wrong order, in n log n steps"""
    n = r.size; total = 0; top = int(r.max()).bit_length() if n else 0; j = np.arange(n)
    for b in range(top - 1, -1, -1):                              # pairs that agree in all higher bits and differ in this one
        o = np.argsort(r >> (b + 1), kind='stable'); v = r[o]; one = (v >> b) & 1; g = v >> (b + 1); c = np.cumsum(one); new = np.concatenate([np.asarray([True]), g[1:] != g[:-1]]); before = np.maximum.accumulate(np.where(new, c - one, 0)); total += int(((c - before) * (1 - one)).sum())
    return total


@functools.lru_cache(maxsize=64)
def _inversions(n):
    """P(a random order of n things has k inversions), k = 0 ... n(n-1)/2"""
    p = np.ones(1)
    for m in range(2, n + 1): c = np.concatenate([np.zeros(1), np.cumsum(np.concatenate([p, np.zeros(m - 1)]))]); k = np.arange(1, c.size); p = (c[k] - c[np.maximum(k - m, 0)]) / m
    return p


def _tail2(p, k):
    """P(X <= k) and P(X >= k)"""
    k = int(k); return float(p[:max(k + 1, 0)].sum()), float(p[max(k, 0):].sum())


def _kendall(x, y, method, variant, alternative):
    n = x.size
    if not n: return _stat(nan, nan)
    rx, ry = (_ranks(v, 'dense')[0].astype('int64') - 1 for v in (x, y)); o = np.argsort(rx * (int(ry.max()) + 1) + ry, kind='stable'); X, Y = rx[o], ry[o]; dis = _swaps(Y)
    def ties(r): c = np.bincount(r).astype('float64'); c = c[c > 1]; return float((c * (c - 1) / 2).sum()), float((c * (c - 1) * (c - 2)).sum()), float((c * (c - 1) * (2 * c + 5)).sum())
    both = ties(_ranks((X * (int(Y.max()) + 1) + Y).astype('float64'), 'dense')[0].astype('int64') - 1)[0]; (xt, x0, x1), (yt, y0, y1) = ties(X), ties(Y); tot = n * (n - 1) // 2
    if xt == tot or yt == tot: return _stat(nan, nan)
    d = tot - xt - yt + both - 2 * dis
    if variant == 'b': tau = d / math.sqrt(tot - xt) / math.sqrt(tot - yt)
    elif variant == 'c': m = min(int(X.max()), int(Y.max())) + 1; tau = 2 * d / (n * n * (m - 1) / m)
    else: raise ValueError(f'Unknown variant of the statistic {variant!r}; variant must be `b` or `c`.')
    tau = max(-1.0, min(1.0, tau)); free = xt == 0 and yt == 0
    if method == 'exact' and not free: raise ValueError('Ties found, exact method cannot be used.')
    if method == 'exact' or method == 'auto' and free and (n <= 33 or min(dis, tot - dis) <= 1):
        if n < 2: return _stat(tau, 1.0)
        lo, hi = _tail2(_inversions(n), tot - dis) if n <= 171 or method == 'exact' else (nan, nan); return _stat(tau, float(_p(lo, hi, alternative)))
    m = n * (n - 1.0); v = (m * (2 * n + 5) - x1 - y1) / 18 + 2 * xt * yt / m + (x0 * y0 / (9 * m * (n - 2)) if n > 2 else 0); return _stat(tau, float(_pn(_A(d / math.sqrt(v)), alternative)))


def _looped(f, n):
    """For a test that works on one row at a time"""
    def g(*xs):
        lead = np.broadcast_shapes(*(x.shape[:-1] for x in xs)); m = math.prod(lead); fl = [np.broadcast_to(x, (*lead, x.shape[-1])).reshape((m, x.shape[-1])) for x in xs]; out = [f(*(x[i] for x in fl)) for i in range(m)]
        if not lead: return out[0]
        return D._again(out[0], {q: np.asarray([float(o.__dict__[q]) for o in out]).reshape(lead) if D._numeric(v) else v for q, v in out[0].__dict__.items()})
    return g


def _guard(f):
    """nan in a row gives nan for it, without calling f"""
    def g(*xs):
        if any(bool(np.isnan(x).any()) for x in xs): return f(*(np.where(np.isnan(x), np.arange(x.size) * 1.0, x) for x in xs))
        return f(*xs)
    return g


def _rowwise(f, args, axis, nan_policy, keepdims, paired=True): return sample(len(args), paired)(_looped(_guard(f), len(args)))(*args, axis=axis, nan_policy=nan_policy, keepdims=keepdims)


def kendalltau(x, y, *, nan_policy='propagate', method='auto', variant='b', alternative='two-sided', axis=None, keepdims=False):
    """Pairs in the same order against pairs in the opposite order"""
    if np.size(x) != np.size(y): raise ValueError(f'Array shapes are incompatible for broadcasting.')
    _side(alternative); return _rowwise(lambda a, b: _kendall(a, b, method, variant, alternative), (x, y), axis, nan_policy, keepdims)


class LinregressResult(Result): pass


def linregress(x, y, alternative='two-sided', *, axis=0, nan_policy='propagate', keepdims=False):
    """The line with the least squares"""
    def f(x, y):
        n = x.shape[-1]
        if n < 2: raise ValueError('`x` and `y` must have length at least 2')
        a, b = _center(x), _center(y); xx, yy, xy = ((u * v).mean(axis=-1) for u, v in ((a, a), (b, b), (a, b))); r = np.where((xx == 0) | (yy == 0), nan, np.clip(xy / np.sqrt(np.where(xx * yy == 0, 1.0, xx * yy)), -1.0, 1.0)); r = np.where((yy == 0) & (xx > 0), 0.0, r); k = xy / xx; mx, my = x.mean(axis=-1), y.mean(axis=-1); df = n - 2
        if n == 2: p, se, ie = np.where(y[..., 0] == y[..., 1], 1.0, 0.0), 0 * k, 0 * k
        else: t = r * np.sqrt(df / ((1 - r + 1e-20) * (1 + r + 1e-20))); p = _pt(t, float(df), alternative); se = np.sqrt((1 - r * r) * yy / xx / df); ie = se * np.sqrt(xx + mx * mx)
        return LinregressResult([('slope', k), ('intercept', my - k * mx), ('rvalue', r), ('pvalue', p), ('stderr', se)], {'intercept_stderr': ie})
    if bool((lambda v: v.size > 0 and (v == v.reshape(-1)[0]).all())(real(x))): raise ValueError('Cannot calculate a linear regression if all x values are identical')
    return sample(2)(f)(x, y, axis=axis, nan_policy=nan_policy, keepdims=keepdims)


def theilslopes(y, x=None, alpha=0.95, method='separate', *, axis=None, nan_policy='propagate', keepdims=False):
    """The median of the slopes between all pairs of points"""
    if method not in ('joint', 'separate'): raise ValueError("method must be either 'joint' or 'separate'.")
    def f(y, x):
        n = y.size; i, j = np.triu_indices(n, 1); dx, dy = x[j] - x[i], y[j] - y[i]; ok = dx != 0; s = np.sort(dy[ok] / dx[ok]); m = float(np.median(s)); b = float(np.median(y - m * x)) if method == 'joint' else float(np.median(y)) - m * float(np.median(x))
        a = 1 - alpha if alpha > 0.5 else alpha; z = float(sp.ndtri(a / 2)); T = lambda v: float(_ranks(v)[1]) * 1.0; t5 = lambda v: float((lambda c: (c * (c - 1) * (2 * c + 5)).sum())(np.unique(v, return_counts=True)[1].astype('float64'))); sg = (n * (n - 1) * (2 * n + 5) - t5(x) - t5(y)) / 18
        if sg < 0: return Result([('slope', m), ('intercept', b), ('low_slope', nan), ('high_slope', nan)])
        sg = math.sqrt(sg); nt = s.size; u, l = min(int(np.round((nt - z * sg) / 2.0)), nt - 1), max(int(np.round((nt + z * sg) / 2.0)) - 1, 0); return Result([('slope', m), ('intercept', b), ('low_slope', float(s[l])), ('high_slope', float(s[u]))])
    return _rowwise(f, (y, np.arange(np.size(y) if axis is None else np.shape(y)[axis]) * 1.0 if x is None else x), axis, nan_policy, keepdims)


def siegelslopes(y, x=None, method='hierarchical', *, axis=None, nan_policy='propagate', keepdims=False):
    """The median over the points of the median slope to the other points"""
    if method not in ('hierarchical', 'separate'): raise ValueError("method can only be 'hierarchical' or 'separate'")
    def f(y, x):
        dx, dy = x - x[:, None], y - y[:, None]; s = np.where(dx != 0, dy / np.where(dx == 0, 1.0, dx), nan); m = float(np.median(np.nanmedian(s, axis=1))); X = x
        if method == 'separate': z = y[:, None] * x - y * x[:, None]; b = float(np.median(np.nanmedian(np.where(dx != 0, z / np.where(dx == 0, 1.0, dx), nan), axis=1)))
        else: b = float(np.median(y - m * X))
        return Result([('slope', m), ('intercept', b)])
    return _rowwise(f, (y, np.arange(np.size(y) if axis is None else np.shape(y)[axis]) * 1.0 if x is None else x), axis, nan_policy, keepdims)


# ── ranks ──────────────────────────────────────────────────────────

@functools.lru_cache(maxsize=256)
def _ucount(m, n):
    """P(U = k) for samples of m and n values, k = 0 ... mn"""
    p = np.ones(1)
    for i in range(1, min(m, n) + 1):                              # times (1 - q^(big + i)) / (1 - q^i)
        a = max(m, n) + i; q = np.zeros(p.size + a); q[:p.size] = p; q[a:] = q[a:] - p; k = -(-q.size // i) * i; r = np.concatenate([q, np.zeros(k - q.size)]).reshape((-1, i)); p = np.cumsum(r, axis=0).reshape(-1)[:q.size - i] * (i / a)
    return p


def mannwhitneyu(x, y, use_continuity=True, alternative='two-sided', axis=0, method='auto', *, nan_policy='propagate', keepdims=False):
    """Does one of two samples have larger values?"""
    _side(alternative)
    if method not in ('auto', 'exact', 'asymptotic'): raise ValueError("`method` must be one of {'asymptotic', 'exact', 'auto'}.")
    def f(x, y):
        m, n = x.shape[-1], y.shape[-1]; N = m + n; r, t = _ranks(_join((x, y))); U = r[..., :m].sum(axis=-1) - m * (m + 1) / 2; V = m * n - U; big, two = {'two-sided': (np.maximum(U, V), 2), 'greater': (U, 1), 'less': (V, 1)}[alternative]
        if method == 'exact' or method == 'auto' and min(m, n) <= 8 and not bool(_A(t > 0).any()): c = _ucount(m, n); s = np.flip(np.cumsum(np.flip(c))); p = two * s[np.clip(np.ceil(_A(big)).astype('int64'), 0, s.size - 1)]
        else: sd = np.sqrt(np.maximum(m * n / 12 * ((N + 1) - t / (N * (N - 1))), 0.0)); p = two * _n(-_ratio(_A(big - m * n / 2 - (0.5 if use_continuity else 0.0)), _A(sd)))
        return _stat(U, np.clip(p, 0.0, 1.0))
    return sample(2, False)(f)(x, y, axis=axis, nan_policy=nan_policy, keepdims=keepdims)


def _signsum(r):
    """P(the sum of the ranks with a + sign is k) when every sign is as likely as the other; ranks are whole numbers"""
    p = np.ones(1)
    for v in r: q = np.zeros(p.size + v); q[:p.size] = p; q[v:] = q[v:] + p; p = q / 2
    return p


def wilcoxon(x, y=None, zero_method='wilcox', correction=False, alternative='two-sided', method='auto', *, axis=0, nan_policy='propagate', keepdims=False):
    """Are differences spread evenly around 0?"""
    if zero_method not in ('wilcox', 'pratt', 'zsplit'): raise ValueError("`zero_method` must be one of ('wilcox', 'pratt', 'zsplit').")
    _side(alternative); method = {'approx': 'asymptotic'}.get(method, method)
    def f(d):
        N = d.size; z = int((d == 0).sum()); d = d[d != 0] if zero_method == 'wilcox' else d; n = d.size
        if not n: return _stat(nan if N == 0 else 0.0, nan if N == 0 else 1.0)
        a = np.abs(d); r, ties = _ranks(a); ties = float(ties); plus, minus = float(r[d > 0].sum()), float(r[d < 0].sum())
        if zero_method == 'zsplit': h = float(r[d == 0].sum()) / 2; plus += h; minus += h
        st = min(plus, minus) if alternative == 'two-sided' else plus; plain = z == 0 and ties == 0
        if method == 'exact' or method == 'auto' and (N <= 50 and plain or N <= 13):
            if plain or method == 'exact': k = _signsum(list(range(1, n + 1))); lo, hi = _tail2(k, math.floor(plus))[0], _tail2(k, math.ceil(plus))[1]
            else: k = _signsum([int(v) for v in np.round(2 * r[d != 0]).tolist()]); lo, hi = _tail2(k, round(2 * (plus - (float(r[d == 0].sum()) / 2 if zero_method == 'zsplit' else 0))))
            return _stat(st, float(_p(lo, hi, alternative)))
        mn, se = n * (n + 1) / 4, n * (n + 1) * (2 * n + 1.0)
        if zero_method == 'pratt': mn -= z * (z + 1) / 4; se -= z * (z + 1) * (2 * z + 1.0); ties -= z ** 3 - z
        se = math.sqrt((se - ties / 2) / 24); c = 0.0 if not correction else {'two-sided': 0.5 * math.copysign(1, plus - mn) if plus != mn else 0, 'greater': 0.5, 'less': -0.5}[alternative]; q = (plus - mn - c) / se; return Result([('statistic', st), ('pvalue', float(_pn(_A(q), alternative)))], {'zstatistic': q} if method == 'asymptotic' else {})
    if y is not None: return _rowwise(lambda a, b: f(a - b), (x, y), axis, nan_policy, keepdims)
    return _rowwise(f, (x,), axis, nan_policy, keepdims)


def ranksums(x, y, alternative='two-sided', *, axis=0, nan_policy='propagate', keepdims=False):
    def f(x, y): m, n = x.shape[-1], y.shape[-1]; r = _ranks(_join((x, y)))[0]; z = (r[..., :m].sum(axis=-1) - m * (m + n + 1) / 2) / math.sqrt(m * n * (m + n + 1) / 12); return _stat(z, _pn(z, alternative))
    return sample(2, False)(f)(x, y, axis=axis, nan_policy=nan_policy, keepdims=keepdims)


def brunnermunzel(x, y, alternative='two-sided', distribution='t', nan_policy='propagate', *, axis=0, keepdims=False):
    """Is a value of one sample as likely to be above a value of the other as below?"""
    if distribution not in ('t', 'normal'): raise ValueError("distribution should be 't' or 'normal'")
    def f(x, y):
        m, n = x.shape[-1], y.shape[-1]; a, b = _parts(_ranks(_join((x, y)))[0], (m, n)); s = lambda r, v: ((_center(r) - _center(_ranks(v)[0])) ** 2).sum(axis=-1) / (v.shape[-1] - 1); u, v = m * s(a, x), n * s(b, y); w = _ratio(_A(m * n * (b.mean(axis=-1) - a.mean(axis=-1))), _A((m + n) * np.sqrt(u + v)))
        df = _ratio((u + v) ** 2, _A(u * u / (m - 1) + v * v / (n - 1))); return _stat(w, _pt(-w, df, alternative) if distribution == 't' else _pn(-w, alternative))
    return sample(2, False)(f)(x, y, axis=axis, nan_policy=nan_policy, keepdims=keepdims)


def kruskal(*samples, nan_policy='propagate', axis=0, keepdims=False):
    """Do all samples have the same median, by ranks?"""
    def f(xs): ns = [x.shape[-1] for x in xs]; N = sum(ns); r, t = _ranks(_join(xs)); H = 12 / (N * (N + 1)) * sum(p.sum(axis=-1) ** 2 / n for p, n in zip(_parts(r, ns), ns)) - 3 * (N + 1); H = _ratio(_A(H), _A(1 - t / (N ** 3 - N))); H = np.where(t == N ** 3 - N, nan, H); return _stat(H, _c2(H, len(xs) - 1.0))
    return _groups(f, samples, axis, nan_policy, keepdims)


def friedmanchisquare(*samples, axis=0, nan_policy='propagate', keepdims=False):
    """Do several measurements of the same things differ?"""
    if len(samples) < 3: raise ValueError('At least 3 samples must be given for Friedman chi-square test, got {}.'.format(len(samples)))
    def f(*xs): k, n = len(xs), xs[0].shape[-1]; r, t = _ranks(np.stack(xs, axis=-1)); c = 1 - t.sum(axis=-1) / (k * (k * k - 1) * n); q = (12 / (k * n * (k + 1)) * (r.sum(axis=-2) ** 2).sum(axis=-1) - 3 * n * (k + 1)) / c; return _stat(q, _c2(q, k - 1.0))
    return sample(len(samples))(f)(*samples, axis=axis, nan_policy=nan_policy, keepdims=keepdims)


def median_test(*samples, ties='below', correction=True, lambda_=1, nan_policy='propagate'):
    """Do all samples have the same median, by the numbers of values above it?"""
    xs = [real(x).reshape(-1) for x in samples]
    if len(xs) < 2: raise ValueError('median_test requires two or more samples.')
    if any(bool(np.isnan(x).any()) for x in xs):
        if nan_policy == 'raise': raise ValueError('The input contains nan values')
        if nan_policy == 'propagate': return Result([('statistic', nan), ('pvalue', nan), ('median', nan), ('table', None)])
        xs = [x[~np.isnan(x)] for x in xs]
    m = float(np.median(np.concatenate(xs))); up = [int((x > m).sum()) for x in xs]; dn = [int((x < m).sum()) for x in xs]; eq = [x.size - a - b for x, a, b in zip(xs, up, dn)]
    if ties == 'below': dn = [a + b for a, b in zip(dn, eq)]
    elif ties == 'above': up = [a + b for a, b in zip(up, eq)]
    t = np.asarray([up, dn]); r = chi2_contingency(t, lambda_=lambda_, correction=correction); return Result([('statistic', r[0]), ('pvalue', r[1]), ('median', m), ('table', t)])


# ── spread ─────────────────────────────────────────────────────────

def _spread(xs, center, cut):
    if center not in ('mean', 'median', 'trimmed'): raise ValueError("center must be 'mean', 'median' or 'trimmed'.")
    mid = {'median': lambda x: np.median(x, axis=-1, keepdims=True), 'mean': lambda x: x.mean(axis=-1, keepdims=True), 'trimmed': lambda x: np.expand_dims(_A(D.trim_mean(x, cut, axis=-1)), -1)}[center]; return [np.abs(x - mid(x)) for x in xs]


def levene(*samples, center='median', proportiontocut=0.05, axis=0, nan_policy='propagate', keepdims=False):
    """Do all samples have the same variance?"""
    def f(xs): z = _spread(xs, center, proportiontocut); return f_oneway(*z, axis=-1)
    return _groups(f, samples, axis, nan_policy, keepdims)


def fligner(*samples, center='median', proportiontocut=0.05, axis=0, nan_policy='propagate', keepdims=False):
    def f(xs): z = _spread(xs, center, proportiontocut); ns = [v.shape[-1] for v in z]; N = sum(ns); a = _A(sp.ndtri(_ranks(_join(z))[0] / (2 * (N + 1)) + 0.5)); m = a.mean(axis=-1); q = sum(n * (p.mean(axis=-1) - m) ** 2 for p, n in zip(_parts(a, ns), ns)) / _var(a); return _stat(q, _c2(q, len(xs) - 1.0))
    return _groups(f, samples, axis, nan_policy, keepdims)


def bartlett(*samples, axis=0, nan_policy='propagate', keepdims=False):
    def f(xs): k = len(xs); ns = [x.shape[-1] for x in xs]; N = sum(ns); v = [_A(_var(x)) for x in xs]; sp2 = sum((n - 1) * s for n, s in zip(ns, v)) / (N - k); q = ((N - k) * np.log(sp2) - sum((n - 1) * np.log(s) for n, s in zip(ns, v))) / (1 + (sum(1 / (n - 1) for n in ns) - 1 / (N - k)) / (3 * (k - 1))); return _stat(q, _c2(q, k - 1.0))
    return _groups(f, samples, axis, nan_policy, keepdims)


@functools.lru_cache(maxsize=64)
def _abcount(m, n):
    """P(AB = k) for the Ansari-Bradley statistic of m values among m + n"""
    N = m + n; s = sorted(min(i, N + 1 - i) for i in range(1, N + 1)); top = sum(s[-m:]) + 1; c = np.zeros((m + 1, top)); c[0, 0] = 1.0
    for i, v in enumerate(s): h = min(i + 1, m); c[1:h + 1, v:] = c[1:h + 1, v:] + c[0:h, :top - v]
    return c[m] / c[m].sum()


def ansari(x, y, alternative='two-sided', *, axis=0, method='auto', nan_policy='propagate', keepdims=False):
    """Is one of two samples more spread out, by ranks from the ends?"""
    _side(alternative)
    def f(x, y):
        m, n = x.size, y.size; N = m + n; r, t = _ranks(np.concatenate([x, y])); s = np.minimum(r, N - r + 1); AB = float(s[:m].sum()); free = float(t) == 0
        if method == 'exact' or method == 'auto' and free and m < 55 and n < 55: lo, hi = _tail2(_abcount(m, n), AB); return _stat(AB, float(_p(hi, lo, alternative)))
        odd = N % 2; mean = m * (N + 1.0) ** 2 / (4 * N) if odd else m * (N + 2.0) / 4; q = float((s * s).sum())
        v = (m * n * (N + 1.0) * (3 + N ** 2) / (48.0 * N ** 2) if odd else m * n * (N + 2) * (N - 2.0) / (48 * (N - 1.0))) if free else (m * n * (16 * N * q - (N + 1) ** 4) / (16.0 * N ** 2 * (N - 1)) if odd else m * n * (16 * q - N * (N + 2) ** 2) / (16.0 * N * (N - 1)))
        return _stat(AB, float(_pn(_A((mean - AB) / math.sqrt(v)), alternative)))
    return _rowwise(f, (x, y), axis, nan_policy, keepdims, False)


def mood(x, y, axis=0, alternative='two-sided', *, nan_policy='propagate', keepdims=False):
    """Do two samples have the same spread, by squared ranks?"""
    def f(x, y):
        m, n = x.shape[-1], y.shape[-1]; N = m + n
        if N < 3: raise ValueError('Not enough observations.')
        z = _join((x, y)); o = np.argsort(z, axis=-1, kind='stable'); lo, hi = _ties(np.take_along_axis(z, o, axis=-1)); t = (hi - lo + 1).astype('float64'); c = np.concatenate([np.zeros(1), np.cumsum((np.arange(1, N + 1) - (N + 1) / 2) ** 2)]); s = (c[hi + 1] - c[lo]) / t; first = o < m; M = np.where(first, s, 0.0).sum(axis=-1)
        S = (N - (lo + hi + 1.0)); fix = ((t * t - 1) * (t * t - 4 + 15 * S * S)).sum(axis=-1); v = m * n * (N + 1.0) * (N * N - 4) / 180 - m * n / (180.0 * N * (N - 1)) * fix; q = (M - m * (N * N - 1.0) / 12) / np.sqrt(v); return _stat(q, _pn(q, alternative))
    return sample(2, False)(f)(x, y, axis=axis, nan_policy=nan_policy, keepdims=keepdims)


# ── normality ──────────────────────────────────────────────────────

def _skewz(x):
    n = x.shape[-1]
    if n < 8: return np.full(x.shape[:-1], nan)                    # too few to say
    y = _A(D.skew(x, axis=-1)) * math.sqrt((n + 1) * (n + 3) / (6.0 * (n - 2))); b = 3.0 * (n * n + 27 * n - 70) * (n + 1) * (n + 3) / ((n - 2.0) * (n + 5) * (n + 7) * (n + 9)); w = -1 + math.sqrt(2 * (b - 1)); d = 1 / math.sqrt(0.5 * math.log(w)); a = math.sqrt(2.0 / (w - 1)); return d * np.arcsinh(np.where(y == 0, 1.0, y) / a)


def _kurtz(x):
    n = x.shape[-1]
    if n < 5: return np.full(x.shape[:-1], nan)
    b = _A(D.kurtosis(x, axis=-1, fisher=False)); q = (b - 3.0 * (n - 1) / (n + 1)) / math.sqrt(24.0 * n * (n - 2) * (n - 3) / ((n + 1) * (n + 1.0) * (n + 3) * (n + 5))); s = 6.0 * (n * n - 5 * n + 2) / ((n + 7) * (n + 9)) * math.sqrt(6.0 * (n + 3) * (n + 5) / (n * (n - 2) * (n - 3))); A = 6 + 8 / s * (2 / s + math.sqrt(1 + 4 / (s * s)))
    d = 1 + q * math.sqrt(2 / (A - 4)); return (1 - 2 / (9 * A) - np.sign(d) * np.where(d == 0, nan, np.cbrt((1 - 2 / A) / np.abs(np.where(d == 0, 1.0, d))))) / math.sqrt(2 / (9 * A))


def skewtest(a, axis=0, nan_policy='propagate', alternative='two-sided', *, keepdims=False): return sample()(lambda x: (lambda z: _stat(z, _pn(z, alternative)))(_skewz(x)))(a, axis=axis, nan_policy=nan_policy, keepdims=keepdims)
def kurtosistest(a, axis=0, nan_policy='propagate', alternative='two-sided', *, keepdims=False): return sample()(lambda x: (lambda z: _stat(z, _pn(z, alternative)))(_kurtz(x)))(a, axis=axis, nan_policy=nan_policy, keepdims=keepdims)
def normaltest(a, axis=0, nan_policy='propagate', *, keepdims=False): return sample()(lambda x: (lambda k: _stat(k, _c2(k, 2.0)))(_skewz(x) ** 2 + _kurtz(x) ** 2))(a, axis=axis, nan_policy=nan_policy, keepdims=keepdims)
def jarque_bera(x, *, axis=None, nan_policy='propagate', keepdims=False): return sample()(lambda x: (lambda k: _stat(k, _c2(k, 2.0)))(x.shape[-1] / 6 * (_A(D.skew(x, axis=-1)) ** 2 + _A(D.kurtosis(x, axis=-1)) ** 2 / 4)))(x, axis=axis, nan_policy=nan_policy, keepdims=keepdims)


def shapiro(x, *, axis=None, nan_policy='propagate', keepdims=False):
    """Shapiro and Wilk's test, by Royston's algorithm R94"""
    P = lambda c, v: functools.reduce(lambda r, k: r * v + k, reversed(c), 0.0)
    def f(x):
        n = x.shape[-1]
        if n < 3: raise D.TooFew('Data must be at least length 3.')
        h = n // 2; s = np.sort(x, axis=-1); s = s - np.median(s, axis=-1, keepdims=True)
        if n == 3: a = np.asarray([math.sqrt(0.5)])
        else:
            m = _A(sp.ndtri((np.arange(1, h + 1) - 0.375) / (n + 0.25))); q = 2 * float((m * m).sum()); r = 1 / math.sqrt(n); a1 = P((0, .221157, -.147981, -2.07119, 4.434685, -2.706056), r) - float(m[0]) / math.sqrt(q)
            if n > 5: a2 = P((0, .042981, -.293762, -1.752461, 5.682633, -3.582633), r) - float(m[1]) / math.sqrt(q); a = -m / math.sqrt((q - 2 * float(m[0]) ** 2 - 2 * float(m[1]) ** 2) / (1 - 2 * a1 * a1 - 2 * a2 * a2)); a[1] = a2
            else: a = -m / math.sqrt((q - 2 * float(m[0]) ** 2) / (1 - 2 * a1 * a1))
            a[0] = a1
        d = np.flip(s[..., n - h:], axis=-1) - s[..., :h]; ss = (_center(s) ** 2).sum(axis=-1); flat = ss == 0; full = np.concatenate([-a, np.zeros(n % 2), np.flip(a)]); full = full - full.mean(); sa = float((full * full).sum()); c = _center(s); root = np.sqrt(sa * np.where(flat, 1.0, ss)); sax = (full * c).sum(axis=-1); w1 = (root - sax) * (root + sax) / (sa * np.where(flat, 1.0, ss)); w = 1 - w1
        if n == 3: w = np.maximum(w, 0.75); p = np.maximum(1.90985931710274 * (np.arcsin(np.sqrt(w)) - 1.04719755119660), 0.0)
        else:
            y = np.log(w1); l = math.log(n)
            if n <= 11: g = P((-2.273, .459), n); low = y >= g; y = -np.log(np.where(low, 1.0, g - y)); mu, sd = P((.544, -.39978, .025054, -6.714e-4), n), math.exp(P((1.3822, -.77857, .062767, -.0020322), n))
            else: low = y != y; mu, sd = P((-1.5861, -.31082, -.083751, .0038915), l), math.exp(P((-.4803, -.082676, .0030302), l))
            p = np.where(low, 1e-99, _n(-(y - mu) / sd))
        return _stat(np.where(flat, 1.0, w), np.where(flat, 1.0, p))
    return sample()(f)(x, axis=axis, nan_policy=nan_policy, keepdims=keepdims)


# ── counts ─────────────────────────────────────────────────────────

_LAMBDA = {'pearson': 1.0, 'log-likelihood': 0.0, 'freeman-tukey': -0.5, 'mod-log-likelihood': -1.0, 'neyman': -2.0, 'cressie-read': 2 / 3}


def power_divergence(f_obs, f_exp=None, ddof=0, axis=0, lambda_=None, *, nan_policy='propagate', keepdims=False, _check=True):
    """Do frequencies fit what is expected?"""
    if isinstance(lambda_, str) and lambda_ not in _LAMBDA: raise ValueError(f'invalid string for lambda_: {lambda_!r}. Valid strings are {", ".join(map(repr, _LAMBDA))}')
    l = 1.0 if lambda_ is None else _LAMBDA.get(lambda_, lambda_) if isinstance(lambda_, str) else float(lambda_)
    def f(o, e=None):
        if e is None: e = o.mean(axis=-1, keepdims=True) * np.ones(o.shape)
        elif _check:
            a, b = o.sum(axis=-1), e.sum(axis=-1)
            if bool((np.abs(a - b) / np.minimum(np.abs(a), np.abs(b)) > 1.4901161193847656e-08).any()): raise ValueError(f'For each axis slice, the sum of the observed frequencies must agree with the sum of the expected frequencies to a relative tolerance of 1.4901161193847656e-08')
        t = (o - e) ** 2 / e if l == 1 else 2 * _A(sp.xlogy(o, o / e)) if l == 0 else 2 * _A(sp.xlogy(e, e / o)) if l == -1 else o * ((o / e) ** l - 1) * 2 / (l * (l + 1)); s = t.sum(axis=-1); return _stat(s, _c2(s, o.shape[-1] - 1.0 - ddof))
    return sample(1 if f_exp is None else 2)(f)(*((f_obs,) if f_exp is None else (f_obs, f_exp)), axis=axis, nan_policy=nan_policy, keepdims=keepdims)


def chisquare(f_obs, f_exp=None, ddof=0, axis=0, *, sum_check=True, nan_policy='propagate', keepdims=False): return power_divergence(f_obs, f_exp, ddof, axis, 'pearson', nan_policy=nan_policy, keepdims=keepdims, _check=sum_check)


def margins(a): a = _A(a); return [a.sum(axis=tuple(j for j in range(a.ndim) if j != k), keepdims=True) for k in range(a.ndim)]
def expected_freq(observed): o = real(observed); return functools.reduce(lambda x, y: x * y, margins(o)) / float(o.sum()) ** (o.ndim - 1)


def chi2_contingency(observed, correction=True, lambda_=None, *, method=None):
    """Are the variables of a table of counts independent?"""
    if method is not None: raise NotImplementedError('chi2_contingency(method=...)')
    o = real(observed)
    if bool((o < 0).any()): raise ValueError('All values in `observed` must be nonnegative.')
    if not o.size: raise ValueError('No data; `observed` has size 0.')
    e = expected_freq(o)
    if bool((e == 0).any()): raise ValueError('The internally computed table of expected frequencies has a zero element.')
    df = o.size - sum(o.shape) + o.ndim - 1
    if df == 0: r = (0.0, 1.0)
    else:
        if df == 1 and correction: d = e - o; o = o + np.sign(d) * np.minimum(0.5, np.abs(d))
        r = power_divergence(o, e, ddof=o.size - 1 - df, axis=None, lambda_=lambda_, _check=False)
    return Result([('statistic', r[0]), ('pvalue', r[1]), ('dof', df), ('expected_freq', e)])


def fisher_exact(table, alternative=None, *, method=None):
    """Are the two variables of a 2 x 2 table independent? The exact answer"""
    t = _A(table)
    if tuple(t.shape) != (2, 2): raise NotImplementedError('fisher_exact for tables larger than 2 x 2')
    alternative = _side(alternative or 'two-sided'); (a, b), (c, d) = [[int(v) for v in r] for r in t.tolist()]
    if min(a, b, c, d) < 0: raise ValueError('All values in `table` must be nonnegative.')
    if 0 in (a + b, c + d, a + c, b + d): return _stat(nan, 1.0)
    from vectorphile.scipy.stats import hypergeom
    N, n1, k = a + b + c + d, a + b, a + c; ks = np.arange(max(0, k - (c + d)), min(k, n1) + 1); p = _A(hypergeom.pmf(ks.astype('float64'), N, n1, k)); i = a - int(ks[0]); odds = a * d / (b * c) if b and c else inf
    r = float(p[:i + 1].sum()) if alternative == 'less' else float(p[i:].sum()) if alternative == 'greater' else float(p[p <= p[i] * (1 + 1e-14)].sum()); return _stat(odds, min(r, 1.0))


class BinomTestResult(Result):
    def proportion_ci(self, confidence_level=0.95, method='exact'):
        k, n, a = self.k, self.n, self.alternative; q = (1 - confidence_level) / (2 if a == 'two-sided' else 1); lo, hi = 0.0, 1.0
        if method == 'exact':
            if a != 'less' and k: lo = float(sp.betaincinv(k, n - k + 1, q))
            if a != 'greater' and k < n: hi = float(sp.betaincinv(k + 1, n - k, 1 - q))
        elif method in ('wilson', 'wilsoncc'):
            p = k / n; z = -float(sp.ndtri(q)); den = 2 * (n + z * z); m = (2 * n * p + z * z) / den
            if method == 'wilson': w = z / den * math.sqrt(4 * n * p * (1 - p) + z * z); l, h = m - w, m + w
            else: g = lambda s: z * math.sqrt(max(z * z - s * 2 - 1 / n + 4 * p * (n * (1 - p) + s), 0)); l, h = m - (1 + g(1)) / den, m + (1 + g(-1)) / den
            if a != 'less' and not (k == 0): lo = l
            if a != 'greater' and not (k == n): hi = h
        else: raise ValueError(f"method must be one of ('exact', 'wilson', 'wilsoncc'), got {method!r}")
        return Result([('low', max(lo, 0.0)), ('high', min(hi, 1.0))])


def binomtest(k, n, p=0.5, alternative='two-sided'):
    """Is the chance of success p, after k successes in n tries?"""
    from vectorphile.scipy.stats import binom
    k, n = int(k), int(n); _side(alternative)
    if not 0 <= k <= n: raise ValueError(f'k ({k}) must not be greater than n ({n}).' if k > n else f'k must be nonnegative, but got {k}')
    if not 0 <= p <= 1: raise ValueError(f'p ({p}) must be in range [0,1]')
    if alternative == 'less': v = float(binom.cdf(k, n, p))
    elif alternative == 'greater': v = float(binom.sf(k - 1, n, p))
    elif k == p * n: v = 1.0
    else:
        d = float(binom.pmf(k, n, p)) * (1 + 1e-7); up = k < p * n; j = np.arange(math.ceil(p * n), n + 1) if up else np.arange(0, math.floor(p * n) + 1); m = int((_A(binom.pmf(j.astype('float64'), n, p)) <= d).sum()); v = float(binom.cdf(k, n, p)) + float(binom.sf(n - m, n, p)) if up else float(binom.cdf(m - 1, n, p)) + float(binom.sf(k - 1, n, p))
    return BinomTestResult([], {'k': k, 'n': n, 'alternative': alternative, 'statistic': k / n if n else nan, 'pvalue': min(1.0, v)})


def poisson_means_test(k1, n1, k2, n2, *, diff=0, alternative='two-sided'):
    """Do two Poisson processes have rates that differ by diff?"""
    from vectorphile.scipy.stats import poisson
    if diff < 0: raise ValueError('diff must be greater than or equal to 0')
    l2 = (k1 + k2) / (n1 + n2) - diff * n1 / (n1 + n2)
    if l2 <= 0: return _stat(0, 1)
    var = k1 / n1 ** 2 + k2 / n2 ** 2; t = (k1 / n1 - k2 / n2 - diff) / math.sqrt(var); m1, m2 = n1 * (l2 + diff), n2 * l2; r = lambda m: (int(poisson.ppf(1e-10, m)), int(poisson.ppf(1 - 1e-16, m))); a, b = (np.arange(u, v + 1).astype('float64') for u, v in (r(m1), r(m2)))
    A, B = a[:, None], b[None, :]; v = A / n1 ** 2 + B / n2 ** 2; T = np.where(v > 0, (A / n1 - B / n2 - diff) / np.sqrt(np.where(v > 0, v, 1.0)), 0.0); on = {'two-sided': np.abs(T) >= abs(t), 'less': T <= t, 'greater': T >= t}[_side(alternative)]
    return _stat(t, float((_A(poisson.pmf(a, m1))[:, None] * _A(poisson.pmf(b, m2))[None, :] * on).sum()))


# ── several p-values ───────────────────────────────────────────────

def combine_pvalues(pvalues, method='fisher', weights=None, *, axis=0, nan_policy='propagate', keepdims=False):
    """One p-value from several"""
    w = None if weights is None else real(weights)
    def f(p, w=None):
        n = p.shape[-1]
        if method == 'fisher': s = -2 * np.log(p).sum(axis=-1); return _stat(s, _c2(s, 2.0 * n))
        if method == 'pearson': s = 2 * np.log1p(-p).sum(axis=-1); return _stat(s, _A(sp.chdtr(2.0 * n, -s)))
        if method == 'mudholkar_george': k = math.sqrt(3 / n) / math.pi; s = -np.log(p).sum(axis=-1) + np.log1p(-p).sum(axis=-1); d = 5.0 * n + 4; k = math.sqrt(3 / n) / math.pi; return _stat(s, _t(-s * k * math.sqrt(d / (d - 2)), d))
        if method == 'tippett': s = p.min(axis=-1); return _stat(s, -np.expm1(n * np.log1p(-s)))
        if method == 'stouffer': w_ = np.ones(n) if w is None else w; s = (w_ * _A(sp.ndtri(1 - p) if False else -_A(sp.ndtri(p)))).sum(axis=-1) / np.sqrt((w_ * w_).sum(axis=-1)); return _stat(s, _n(-s))
        raise ValueError(f"Invalid method {method!r}. Valid methods are 'fisher', 'pearson', 'mudholkar_george', 'tippett', and 'stouffer'")
    return sample(1 if w is None else 2)(f)(*((pvalues,) if w is None else (pvalues, w)), axis=axis, nan_policy=nan_policy, keepdims=keepdims)


def false_discovery_control(ps, *, axis=0, method='bh'):
    """p-values adjusted so that the share of false discoveries stays below the level"""
    p = real(ps)
    if bool(((p < 0) | (p > 1)).any()): raise ValueError('`ps` must include only numbers between 0 and 1.')
    if method not in ('bh', 'by'): raise ValueError(f"Unrecognized `method` '{method}'.Method must be one of {{'bh', 'by'}}.")
    if axis is None: p, axis = p.reshape(-1), 0
    if p.ndim == 0 or p.shape[axis] <= 1: return scalar(p)
    x = np.moveaxis(p, axis, -1); n = x.shape[-1]; o = np.argsort(x, axis=-1); i = np.arange(1, n + 1); s = np.take_along_axis(x, o, axis=-1) * (n / i) * (float((1 / i).sum()) if method == 'by' else 1); s = np.flip(np.minimum.accumulate(np.flip(s, axis=-1), axis=-1), axis=-1); r = np.zeros(x.shape); np.put_along_axis(r, o, s, -1); return np.moveaxis(np.clip(r, 0.0, 1.0), -1, axis)


__all__ = public(globals(), 'sample', 'margins', 'expected_freq')
