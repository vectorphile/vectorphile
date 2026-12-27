"""Descriptions of samples: means, moments, ranks, scores, trimmed statistics, entropy and distances."""
from __future__ import annotations
import builtins as _b
import functools
import math

import vectorphile.numpy as np
from vectorphile.scipy import special as sp
from vectorphile.scipy._base import Result, public, real, scalar

inf, nan = math.inf, math.nan


def _rows(*samples, axis):
    """The samples with their axis last (axis=None: flat), as doubles; the shape of the rest; where the axis was"""
    xs = [real(x) for x in samples]
    if axis is None: return [x.reshape(-1) for x in xs], None
    return [np.moveaxis(x, axis, -1) if x.ndim > 1 else x.reshape(-1) for x in xs], axis


class TooFew(ValueError):
    """Not enough values: nan for a row of which nan were left out"""


def _numeric(v): return isinstance(v, (int, float, np.ndarray)) and not isinstance(v, bool)
def _again(r, d): items = list(d.items()); return type(r)(items[:len(r)], dict(items[len(r):]))
def _each(r, f): return _again(r, {q: f(v) if _numeric(v) else v for q, v in r.__dict__.items()})


def sample(n=1, paired=True, own=False):
    """For a function f(x, ..., **options) of n samples along the last axis: adds axis, nan_policy and keepdims (own: f itself knows what nan gives)"""
    def wrap(f):
        import inspect
        names = list(inspect.signature(f).parameters)

        @functools.wraps(f)
        def g(*args, axis=0, nan_policy='propagate', keepdims=False, **k):
            if len(args) > n and 'axis' not in k:                # the options that come after the samples by position
                rest = args[n:]; order = getattr(g, 'order', None) or ['axis', *names[n:], 'nan_policy']; args = args[:n]
                for name, v in zip(order, rest):
                    if name == 'axis': axis = v
                    elif name == 'nan_policy': nan_policy = v
                    else: k[name] = v
            if nan_policy not in ('propagate', 'omit', 'raise'): raise ValueError("nan_policy must be one of {'propagate', 'raise', 'omit'}")
            for m in names[len(args):n]: args = (*args, k.pop(m))
            nd = _b.max(np.ndim(a) for a in args); xs, ax = _rows(*args, axis=axis); lead = np.broadcast_shapes(*(x.shape[:-1] for x in xs)); bad = [np.isnan(x) for x in xs]; holes = _b.any(bool(v.any()) for v in bad)
            if holes and nan_policy == 'raise': raise ValueError('The input contains nan values')
            if holes and nan_policy == 'omit':
                m = math.prod(lead); flat = [np.broadcast_to(x, (*lead, x.shape[-1])).reshape((m, x.shape[-1])) for x in xs]; out = []
                for i in range(m):
                    r = [x[i] for x in flat]
                    if paired and len(r) > 1: ok = ~functools.reduce(lambda a, b: a | b, (np.isnan(v) for v in r)); r = [v[ok] for v in r]
                    else: r = [v[~np.isnan(v)] for v in r]
                    try: out.append(f(*r, **k))
                    except TooFew: out.append(nan)
                t = out[0] if out else None
                if isinstance(t, tuple): c = [np.asarray([float(np.asarray(o[j])) for o in out]).reshape(lead) for j in range(len(t))]; r = _again(t, {q: np.asarray([float(np.asarray(o.__dict__[q] if isinstance(o, Result) else nan)) for o in out]).reshape(lead) if _numeric(v) else v for q, v in t.__dict__.items()}) if isinstance(t, Result) else tuple(c)
                else: r = np.asarray([float(np.asarray(o)) for o in out]).reshape(lead)
            else: r = f(*xs, **k)
            if holes and nan_policy == 'propagate' and not own:
                gone = functools.reduce(lambda a, b: a | b, (np.asarray(v.any(axis=-1)) for v in bad)); fix = lambda v: np.where(gone, nan, np.asarray(v))
                r = _each(r, fix) if isinstance(r, Result) else tuple(map(fix, r)) if isinstance(r, tuple) else fix(r)
            def shape(v):
                v = np.asarray(v)
                if keepdims: v = v.reshape((1,) * nd) if ax is None else np.expand_dims(v, ax)
                return scalar(v)
            return _each(r, shape) if isinstance(r, Result) else tuple(map(shape, r)) if isinstance(r, tuple) else shape(r)
        return g
    return wrap


def _order(*names):
    def set_(f): f.order = list(names); return f
    return set_


# ── means, moments, shape ──────────────────────────────────────────

def _wmean(x, w): return x.mean(axis=-1) if w is None else (x * w).sum(axis=-1) / (w * np.ones(x.shape)).sum(axis=-1)
def _weights(w, x, axis): return None if w is None else (np.moveaxis(real(w), axis, -1) if np.ndim(w) > 1 else real(w))


def pmean(a, p, *, axis=0, dtype=None, weights=None, nan_policy='propagate', keepdims=False):
    """The power mean"""
    if p == 0: return gmean(a, axis=axis, weights=weights, nan_policy=nan_policy, keepdims=keepdims)
    w = _weights(weights, a, axis or 0); return sample()(lambda x: np.where((x < 0).any(axis=-1), nan, _wmean(x ** float(p), w) ** (1 / p)))(a, axis=axis, nan_policy=nan_policy, keepdims=keepdims)


def gmean(a, axis=0, dtype=None, weights=None, *, nan_policy='propagate', keepdims=False):
    """The geometric mean"""
    w = _weights(weights, a, axis or 0); return sample()(lambda x: np.exp(_wmean(np.log(x), w)))(a, axis=axis, nan_policy=nan_policy, keepdims=keepdims)


def hmean(a, axis=0, dtype=None, *, weights=None, nan_policy='propagate', keepdims=False):
    """The harmonic mean"""
    w = _weights(weights, a, axis or 0); return sample()(lambda x: np.where((x < 0).any(axis=-1), nan, 1 / _wmean(1 / x, w)))(a, axis=axis, nan_policy=nan_policy, keepdims=keepdims)


def _center(x, c=None): return x - (x.mean(axis=-1, keepdims=True) if c is None else c)
def _mom(d, k): return (d * d if k == 2 else d ** k).mean(axis=-1)
def _flatness(x, m2): return m2 <= (2.220446049250313e-16 * x.mean(axis=-1)) ** 2          # no spread beyond rounding


@_order('order', 'axis', 'nan_policy')
@sample()
def moment(a, order=1, center=None):
    """The mean of (a - center)^order"""
    if np.ndim(order): return np.stack([np.asarray(moment.__wrapped__(a, k, center)) for k in np.asarray(order).tolist()])
    return _mom(_center(a, center), order) if order != 1 or center is not None else 0.0 * a.mean(axis=-1)


@_order('axis', 'bias', 'nan_policy')
@sample()
def skew(a, bias=True):
    """The skewness"""
    n = a.shape[-1]
    if not n: return np.full(a.shape[:-1], nan)
    d = _center(a); m2, m3 = _mom(d, 2), _mom(d, 3); flat = np.asarray(_flatness(a, m2)); g = np.where(flat, nan, m3 / np.where(flat, 1.0, m2) ** 1.5); return g if bias or n < 3 else g * math.sqrt(n * (n - 1)) / (n - 2)


@_order('axis', 'fisher', 'bias', 'nan_policy')
@sample()
def kurtosis(a, fisher=True, bias=True):
    """The kurtosis; 0 for the normal distribution with fisher=True"""
    n = a.shape[-1]
    if not n: return np.full(a.shape[:-1], nan)
    d = _center(a); m2, m4 = _mom(d, 2), _mom(d, 4); flat = np.asarray(_flatness(a, m2)); g = np.where(flat, nan, m4 / np.where(flat, 1.0, m2) ** 2)
    if not bias and n > 3: g = ((n * n - 1) * g - 3 * (n - 1) ** 2) / ((n - 2) * (n - 3)) + 3
    return g - 3 if fisher else g


def describe(a, axis=0, ddof=1, bias=True, nan_policy='propagate'):
    """Number of values, extremes, mean, variance, skewness and kurtosis"""
    x = real(a)
    if not x.size: raise ValueError('The input must not be empty.')
    if axis is None: x, axis = x.reshape(-1), 0
    if nan_policy == 'raise' and bool(np.isnan(x).any()): raise ValueError('The input contains nan values')
    skip = nan_policy == 'omit' and bool(np.isnan(x).any()); lo, hi, m, v = (getattr(np, ('nan' if skip else '') + n) for n in ('min', 'max', 'mean', 'var')); n = scalar((~np.isnan(x)).sum(axis=axis)) if skip else x.shape[axis]
    return Result([('nobs', n), ('minmax', (scalar(lo(x, axis=axis)), scalar(hi(x, axis=axis)))), ('mean', scalar(m(x, axis=axis))), ('variance', scalar(v(x, axis=axis, ddof=ddof))),
                   ('skewness', skew(x, axis=axis, bias=bias, nan_policy=nan_policy)), ('kurtosis', kurtosis(x, axis=axis, bias=bias, nan_policy=nan_policy))])


def _sd(x, ddof): n = x.shape[-1]; return np.sqrt(np.asarray((_center(x) ** 2).sum(axis=-1)) / (n - ddof)) if n > ddof else np.full(x.shape[:-1], nan)


@_order('axis', 'nan_policy', 'ddof')
@sample()
def variation(a, ddof=0): return _sd(a, ddof) / a.mean(axis=-1)
@_order('axis', 'ddof', 'nan_policy')
@sample()
def sem(a, ddof=1): return _sd(a, ddof) / math.sqrt(a.shape[-1])
@_order('axis', 'ddof')
@sample()
def gstd(a, ddof=1): return np.where((a <= 0).any(axis=-1), nan, np.exp(_sd(np.log(np.where(a > 0, a, 1.0)), ddof)))


@sample(own=True)
def mode(a):
    """The value that comes most often (the smallest of them) and how often"""
    n = a.shape[-1]
    if not n: return Result([('mode', np.full(a.shape[:-1], nan)), ('count', np.zeros(a.shape[:-1]))])
    s = np.sort(a, axis=-1); lo, hi = _ties(s); bad = np.isnan(s); c = np.where(bad, bad.sum(axis=-1, keepdims=True), hi - lo + 1); i = np.expand_dims(np.asarray(np.argmax(c, axis=-1)), -1); return Result([('mode', np.take_along_axis(s, i, axis=-1)[..., 0]), ('count', np.take_along_axis(c, i, axis=-1)[..., 0])])


def iqr(x, axis=None, rng=(25, 75), scale=1.0, nan_policy='propagate', interpolation='linear', keepdims=False):
    """The distance between two percentiles"""
    if scale == 'normal': scale = 1.3489795003921634
    if nan_policy == 'raise' and bool(np.isnan(real(x)).any()): raise ValueError('The input contains nan values')
    a, b = sorted(rng); f = np.nanpercentile if nan_policy == 'omit' else np.percentile; q = [np.asarray(f(real(x), v, axis=axis, method=interpolation, keepdims=keepdims)) for v in (a, b)]; return scalar((q[1] - q[0]) / scale)


def median_abs_deviation(x, axis=0, center=None, scale=1.0, nan_policy='propagate'):
    """The median distance from the median"""
    if scale == 'normal': scale = 0.6744897501960817
    return sample()(lambda v: np.asarray(np.median(np.abs(v - (np.median(v, axis=-1, keepdims=True) if center is None else np.expand_dims(np.asarray(center(v, axis=-1)), -1))), axis=-1)) / scale)(x, axis=axis, nan_policy=nan_policy)


# ── ranks ──────────────────────────────────────────────────────────

def _ties(s):
    """For sorted rows: the first and the last place of the group of equal values each value is in"""
    n = s.shape[-1]; j = np.arange(n); one = np.ones((*s.shape[:-1], 1), dtype='bool'); new = np.concatenate([one, s[..., 1:] != s[..., :-1]], axis=-1); end = np.concatenate([new[..., 1:], one], axis=-1)
    return np.maximum.accumulate(np.where(new, j, 0), axis=-1), np.flip(np.minimum.accumulate(np.flip(np.where(end, j, n - 1), axis=-1), axis=-1), axis=-1)


def _ranks(x, method='average'):
    """The ranks of rows of numbers, and for each row the sum of t^3 - t over its groups of t equal values"""
    n = x.shape[-1]
    if not n: return x, np.zeros(x.shape[:-1])
    o = np.argsort(x, axis=-1, kind='stable'); s = np.take_along_axis(x, o, axis=-1); lo, hi = _ties(s); t = (hi - lo + 1).astype('float64')
    r = {'average': lambda: (lo + hi) / 2 + 1, 'min': lambda: lo + 1.0, 'max': lambda: hi + 1.0, 'ordinal': lambda: np.broadcast_to(np.arange(n) + 1.0, s.shape), 'dense': lambda: np.cumsum((lo == np.arange(n)).astype('float64'), axis=-1)}[method]()
    out = np.zeros(x.shape); np.put_along_axis(out, o, r, -1); return out, (t * t - 1).sum(axis=-1)


def rankdata(a, method='average', *, axis=None, nan_policy='propagate'):
    """1 for the smallest value, 2 for the next; equal values share"""
    if method not in ('average', 'min', 'max', 'dense', 'ordinal'): raise ValueError(f'unknown method "{method}"')
    x = real(a); x, ax = (x.reshape(-1), 0) if axis is None else (x, axis); bad = np.isnan(x); holes = bool(bad.any())
    if holes and nan_policy == 'raise': raise ValueError('The input contains nan values')
    r = np.moveaxis(_ranks(np.moveaxis(x, ax, -1), method)[0], -1, ax) if x.size else x
    if holes: r = np.where(bad | (bad.any(axis=ax, keepdims=True) if nan_policy == 'propagate' else False), nan, r)
    return r if method == 'average' or holes else r.astype('int64')


def tiecorrect(rankvals):
    r = np.sort(real(rankvals).reshape(-1)); n = r.size
    if n < 2: return 1.0
    lo, hi = _ties(r); t = (hi - lo + 1).astype('float64'); return 1.0 - float((t * t - 1).sum()) / (n ** 3 - n)


# ── scores and trimmed statistics ──────────────────────────────────

def zmap(scores, compare, axis=0, ddof=0, nan_policy='propagate'):
    """How many standard deviations of compare the scores are from its mean"""
    c = real(compare)
    if not c.size: return np.empty(np.shape(scores))
    if nan_policy == 'raise' and bool(np.isnan(c).any()): raise ValueError('The input contains nan values')
    m, s = (np.nanmean, np.nanstd) if nan_policy == 'omit' else (np.mean, np.std); mean, sd = np.asarray(m(c, axis=axis, keepdims=True)), np.asarray(s(c, axis=axis, ddof=ddof, keepdims=True)); flat = sd <= 2.220446049250313e-16 * np.abs(mean); return (real(scores) - mean) / np.where(flat, nan, sd)


def zscore(a, axis=0, ddof=0, nan_policy='propagate'): return zmap(a, a, axis=axis, ddof=ddof, nan_policy=nan_policy)
def gzscore(a, *, axis=0, ddof=0, nan_policy='propagate'): return zscore(np.log(real(a)), axis=axis, ddof=ddof, nan_policy=nan_policy)


def _inside(x, limits, inclusive):
    lo, hi = limits if limits is not None else (None, None); ok = ~np.isnan(x)
    if lo is not None: ok = ok & (x >= lo if inclusive[0] else x > lo)
    if hi is not None: ok = ok & (x <= hi if inclusive[1] else x < hi)
    return ok


def _tvar(x, limits, inclusive, ddof): ok = _inside(x, limits, inclusive); n = ok.sum(axis=-1); m = np.where(ok, x, 0.0).sum(axis=-1, keepdims=True) / np.maximum(np.expand_dims(np.asarray(n), -1), 1); s = (np.where(ok, x - m, 0.0) ** 2).sum(axis=-1); return np.where(n - ddof > 0, s / np.maximum(n - ddof, 1), nan), n


@_order('limits', 'inclusive', 'axis')
@sample()
def _tmean(a, limits=None, inclusive=(True, True)): ok = _inside(a, limits, inclusive); n = ok.sum(axis=-1); return np.where(n > 0, np.where(ok, a, 0.0).sum(axis=-1) / np.maximum(n, 1), nan)
def tmean(a, limits=None, inclusive=(True, True), axis=None, *, nan_policy='propagate', keepdims=False): return _tmean(a, limits=limits, inclusive=inclusive, axis=axis, nan_policy=nan_policy, keepdims=keepdims)
def tvar(a, limits=None, inclusive=(True, True), axis=0, ddof=1, *, nan_policy='propagate', keepdims=False): return sample()(lambda x: _tvar(x, limits, inclusive, ddof)[0])(a, axis=axis, nan_policy=nan_policy, keepdims=keepdims)
def tstd(a, limits=None, inclusive=(True, True), axis=0, ddof=1, *, nan_policy='propagate', keepdims=False): return sample()(lambda x: np.sqrt(_tvar(x, limits, inclusive, ddof)[0]))(a, axis=axis, nan_policy=nan_policy, keepdims=keepdims)


def tsem(a, limits=None, inclusive=(True, True), axis=0, ddof=1, *, nan_policy='propagate', keepdims=False):
    def f(x): v, n = _tvar(x, limits, inclusive, ddof); return np.sqrt(v / np.maximum(n, 1))
    return sample()(f)(a, axis=axis, nan_policy=nan_policy, keepdims=keepdims)


def _tend(up):
    def f(a, limit=None, axis=0, inclusive=True, nan_policy='propagate', *, keepdims=False):
        def g(x): ok = _inside(x, (None, limit) if up else (limit, None), (inclusive, inclusive)); r = np.where(ok, x, -inf if up else inf); return np.where(ok.any(axis=-1), r.max(axis=-1) if up else r.min(axis=-1), nan)
        return sample()(g)(a, axis=axis, nan_policy=nan_policy, keepdims=keepdims)
    f.__name__ = f.__qualname__ = 'tmax' if up else 'tmin'; f.__module__ = __name__; return f


tmin, tmax = _tend(False), _tend(True)


@_order('proportiontocut', 'axis')
@sample()
def trim_mean(a, proportiontocut):
    """The mean without the given share of the values at each end"""
    n = a.shape[-1]; k = int(proportiontocut * n)
    if not n: return np.full(a.shape[:-1], nan)
    if 2 * k >= n: raise ValueError('Proportion too big.')
    return np.sort(a, axis=-1)[..., k:n - k].mean(axis=-1)


def trimboth(a, proportiontocut, axis=0):
    x = np.asarray(a); x, axis = (x.reshape(-1), 0) if axis is None else (x, axis); n = x.shape[axis]; k = int(proportiontocut * n)
    if 2 * k >= n: raise ValueError('Proportion too big.')
    return np.moveaxis(np.moveaxis(np.sort(x, axis=axis), axis, 0)[k:n - k], 0, axis)


def trim1(a, proportiontocut, tail='right', axis=0):
    x = np.asarray(a); x, axis = (x.reshape(-1), 0) if axis is None else (x, axis); n = x.shape[axis]; k = int(proportiontocut * n)
    if proportiontocut >= 1: return np.asarray([])
    return np.moveaxis(np.moveaxis(np.sort(x, axis=axis), axis, 0)[slice(0, n - k) if tail == 'right' else slice(k, n)], 0, axis)


def sigmaclip(a, low=4.0, high=4.0, *, nan_policy='propagate'):
    """Without the values far from the mean, again and again until none is left out"""
    c = real(a).reshape(-1); lo, hi = nan, nan
    if bool(np.isnan(c).any()):
        if nan_policy == 'raise': raise ValueError('The input contains nan values')
        if nan_policy == 'omit': c = c[~np.isnan(c)]
        else: return Result([('clipped', c[:0]), ('lower', nan), ('upper', nan)])
    while c.size:
        m, s = float(c.mean()), float(np.std(c)); lo, hi = m - low * s, m + high * s; d = c[(c >= lo) & (c <= hi)]; done = d.size == c.size; c = d
        if done: break
    return Result([('clipped', c), ('lower', lo), ('upper', hi)])


def scoreatpercentile(a, per, limit=(), interpolation_method='fraction', axis=None):
    x = real(a)
    if len(limit): x = x[(x >= limit[0]) & (x <= limit[1])]
    return scalar(np.percentile(x, per, axis=axis, method={'fraction': 'linear'}.get(interpolation_method, interpolation_method)))


def percentileofscore(a, score, kind='rank', nan_policy='propagate'):
    """The percentage of the values below the score"""
    x, s = real(a).reshape(-1), real(score); bad = bool(np.isnan(x).any())
    if bad and nan_policy == 'raise': raise ValueError('The input contains nan values')
    if bad and nan_policy == 'propagate': return scalar(np.full(s.shape, nan))
    x = np.sort(x[~np.isnan(x)]); n = x.size
    if not n: return scalar(np.full(s.shape, nan))
    f = s.reshape(-1); lo, hi = (np.asarray(np.searchsorted(x, f, side=d)).astype('float64') for d in ('left', 'right'))
    if kind not in ('rank', 'strict', 'weak', 'mean'): raise ValueError("kind can only be 'rank', 'strict', 'weak' or 'mean'")
    r = {'rank': (hi + lo + (hi > lo)) * (50 / n), 'strict': lo * (100 / n), 'weak': hi * (100 / n), 'mean': (hi + lo) * (50 / n)}[kind]; return scalar(np.where(np.isnan(f), nan, r).reshape(s.shape))


def _histo(a, numbins, limits, weights):
    x = real(a).reshape(-1)
    if limits is None:
        limits = (0.0, 1.0)
        if x.size: lo, hi = float(x.min()), float(x.max()); s = (hi - lo) / (2 * (numbins - 1.0)); limits = (lo - s, hi + s)
    h, e = np.histogram(x, bins=numbins, range=limits, weights=weights); w = float(e[1] - e[0]); return h.astype('float64'), float(limits[0]), w, x.size - int(((x >= limits[0]) & (x <= limits[1])).sum())


def cumfreq(a, numbins=10, defaultreallimits=None, weights=None): h, lo, w, x = _histo(a, numbins, defaultreallimits, weights); return Result([('cumcount', np.cumsum(h)), ('lowerlimit', lo), ('binsize', w), ('extrapoints', x)])
def relfreq(a, numbins=10, defaultreallimits=None, weights=None): h, lo, w, x = _histo(a, numbins, defaultreallimits, weights); return Result([('frequency', h / np.size(a)), ('lowerlimit', lo), ('binsize', w), ('extrapoints', x)])


def obrientransform(*samples):
    """The samples changed so that their means are their variances"""
    out = []
    for s in samples: a = real(s); n = a.size; d = (a - a.mean()) ** 2; t = d.sum(); out.append(((n - 1.5) * n * d - 0.5 * t) / ((n - 1) * (n - 2)))
    return np.stack(out) if len({o.shape for o in out}) == 1 else out


# ── entropy, distances, L-moments, k-statistics, circles ───────────

def entropy(pk, qk=None, base=None, axis=0, *, nan_policy='propagate', keepdims=False):
    """The entropy of a distribution given by its frequencies, or its divergence from another one"""
    if base is not None and base <= 0: raise ValueError('`base` must be a positive number or `None`.')
    def f(p, q=None): p = p / p.sum(axis=-1, keepdims=True); r = (np.asarray(sp.entr(p)) if q is None else np.asarray(sp.rel_entr(p, q / q.sum(axis=-1, keepdims=True)))).sum(axis=-1); return r if base is None else r / math.log(base)
    return sample(1 if qk is None else 2)(f)(*((pk,) if qk is None else (pk, qk)), axis=axis, nan_policy=nan_policy, keepdims=keepdims)


def differential_entropy(values, *, window_length=None, base=None, axis=0, method='auto', nan_policy='propagate', keepdims=False):
    """An estimate of the entropy of the distribution a sample comes from"""
    def f(x):
        n = x.shape[-1]; m = math.floor(math.sqrt(n) + 0.5) if window_length is None else window_length
        if not 2 <= 2 * m < n: raise TooFew(f'Window length ({m}) must be positive and less than half the sample size ({n}).')
        s = np.sort(x, axis=-1); how = method if method != 'auto' else 'van es' if n <= 10 else 'ebrahimi' if n <= 1000 else 'vasicek'
        if how == 'van es': i = np.arange(1, n - m + 1); r = np.log((n + 1) / m * (s[..., m:] - s[..., :-m])).sum(axis=-1) / (n - m) + (1 / np.arange(m, n + 1)).sum() + math.log(m) - math.log(n + 1); return r if base is None else r / math.log(base)
        y = np.concatenate([np.repeat(s[..., :1], m, axis=-1), s, np.repeat(s[..., -1:], m, axis=-1)], axis=-1)
        if how == 'vasicek': r = np.log(n / (2 * m) * (y[..., 2 * m:] - y[..., :-2 * m])).mean(axis=-1)
        elif how == 'ebrahimi': i = np.arange(1, n + 1).astype('float64'); c = np.where(i <= m, 1 + (i - 1) / m, np.where(i >= n - m + 1, 1 + (n - i) / m, 2.0)); r = np.log(n / (c * m) * (y[..., 2 * m:] - y[..., :-2 * m])).mean(axis=-1)
        elif how == 'correa':
            w = np.stack([y[..., j:n + j] for j in range(2 * m + 1)]); d = w - w.mean(axis=0, keepdims=True); j = np.arange(-m, m + 1).astype('float64').reshape((2 * m + 1, *(1,) * x.ndim)); r = -np.log((d * j).sum(axis=0) / (n * (d * d).sum(axis=0))).mean(axis=-1)
        else: raise ValueError(f'unknown method {method!r}')
        return r if base is None else r / math.log(base)
    return sample()(f)(values, axis=axis, nan_policy=nan_policy, keepdims=keepdims)


def _cdf_gap(u, v, uw, vw):
    u, v = real(u).reshape(-1), real(v).reshape(-1); z = np.sort(np.concatenate([u, v])); d = np.diff(z)
    def cdf(x, w):
        o = np.argsort(x); i = np.searchsorted(x[o], z[:-1], side='right')
        if w is None: return i / x.size
        c = np.concatenate([np.zeros(1), np.cumsum(real(w).reshape(-1)[o])]); return c[i] / c[-1]
    return cdf(u, uw) - cdf(v, vw), d


def wasserstein_distance(u_values, v_values, u_weights=None, v_weights=None): g, d = _cdf_gap(u_values, v_values, u_weights, v_weights); return float((np.abs(g) * d).sum())
def energy_distance(u_values, v_values, u_weights=None, v_weights=None): g, d = _cdf_gap(u_values, v_values, u_weights, v_weights); return math.sqrt(2 * float((g * g * d).sum()))


def kstat(data, n=2, *, axis=None, nan_policy='propagate', keepdims=False):
    """The unbiased estimate of the n-th cumulant"""
    if n not in (1, 2, 3, 4): raise ValueError('k-statistics only supported for 1<=n<=4')
    def f(x):
        N = x.shape[-1]; m = x.mean(axis=-1)
        if n == 1: return m
        d = _center(x); s2 = (d * d).sum(axis=-1)
        if n == 2: return s2 / (N - 1)
        if n == 3: return N * (d ** 3).sum(axis=-1) / ((N - 1) * (N - 2))
        return (N * (N + 1) * (d ** 4).sum(axis=-1) - 3 * (N - 1) * s2 ** 2) / ((N - 1) * (N - 2) * (N - 3))
    return sample()(f)(data, axis=axis, nan_policy=nan_policy, keepdims=keepdims)


def kstatvar(data, n=2, *, axis=None, nan_policy='propagate', keepdims=False):
    if n not in (1, 2): raise ValueError('Only n=1 or n=2 supported.')
    f, g = kstat.__wrapped__ if hasattr(kstat, '__wrapped__') else kstat, None
    def h(x): N = x.shape[-1]; k2 = np.asarray(f(x, 2, axis=-1)); return k2 / N if n == 1 else (2 * N * k2 * k2 + (N - 1) * np.asarray(f(x, 4, axis=-1))) / (N * (N + 1))
    return sample()(h)(data, axis=axis, nan_policy=nan_policy, keepdims=keepdims)


def lmoment(sample_, order=None, *, axis=0, sorted=False, standardize=True, nan_policy='propagate', keepdims=False):
    """L-moments: linear combinations of the ordered values"""
    ks = [1, 2, 3, 4] if order is None else [int(v) for v in np.atleast_1d(order).tolist()]
    if _b.any(k <= 0 for k in ks): raise ValueError('`order` must be a scalar or a non-empty array of positive integers.')
    def f(x):
        n = x.shape[-1]; s = x if sorted else np.sort(x, axis=-1); top = _b.max(*ks, 2); i = np.arange(n).astype('float64'); b, w = [], np.ones(n)
        for r in range(top): b.append((s * w).sum(axis=-1) / n); w = w * (i - r) / _b.max(n - 1 - r, 1)
        lam = [functools.reduce(lambda a, c: a + c, ((-1) ** (r - k) * math.comb(r, k) * math.comb(r + k, k) * b[k] for k in range(r + 1))) if r < n else 0 * b[0] + nan for r in range(top)]
        return np.stack([np.asarray(lam[k - 1] / lam[1] if standardize and k > 2 else lam[k - 1]) for k in ks])
    many = order is None or np.ndim(order); r = sample()(lambda x: f(x) if many else f(x)[0])(sample_, axis=axis, nan_policy='propagate' if nan_policy != 'raise' else 'raise', keepdims=False) if nan_policy != 'omit' else np.stack([np.asarray(sample()(lambda x, k=k: f(x)[k])(sample_, axis=axis, nan_policy='omit')) for k in range(len(ks))])
    r = r if many or nan_policy != 'omit' else r[0]
    if keepdims and axis is None: r = np.asarray(r); return r.reshape((*r.shape, *(1,) * np.ndim(sample_)))
    return r if not keepdims else np.expand_dims(np.asarray(r), (axis if axis >= 0 else axis + np.ndim(sample_)) + (1 if many else 0))


def _circle(f):
    @functools.wraps(f)
    def g(samples, high=2 * math.pi, low=0, axis=None, nan_policy='propagate', *, keepdims=False, **k):
        def h(x):
            if not x.shape[-1]: return np.full(x.shape[:-1], nan)
            a = (x - low) * 2 * math.pi / (high - low); c, s = np.cos(a).mean(axis=-1), np.sin(a).mean(axis=-1); return f(c, s, high, low, **k)
        return sample()(h)(samples, axis=axis, nan_policy=nan_policy, keepdims=keepdims)
    return g


@_circle
def circmean(c, s, high, low): r = np.arctan2(s, c); r = np.asarray(np.mod(r, 2 * math.pi)); return r * (high - low) / (2 * math.pi) + low
@_circle
def circvar(c, s, high, low): return 1 - np.minimum(np.hypot(s, c), 1.0)
@_circle
def circstd(c, s, high, low, normalize=False): r = np.sqrt(-2 * np.log(np.minimum(np.hypot(s, c), 1.0))) + 0.0; return r if normalize else r * (high - low) / (2 * math.pi)


def directional_stats(samples, *, axis=0, normalize=True):
    """The mean direction and the length of the mean of unit vectors"""
    x = np.moveaxis(real(samples), axis, 0)
    if x.ndim < 2: raise ValueError(f'samples must at least be two-dimensional. Instead samples has shape: {tuple(x.shape)}')
    if normalize: x = x / np.sqrt((x * x).sum(axis=-1, keepdims=True))
    m = x.mean(axis=0); r = np.sqrt((m * m).sum(axis=-1, keepdims=True)); return Result([], {'mean_direction': m / r, 'mean_resultant_length': scalar(r[..., 0])})


def expectile(a, alpha=0.5, *, weights=None):
    """The value whose distances above and below balance at alpha : 1 - alpha"""
    if not 0 <= alpha <= 1: raise ValueError('The expectile level alpha must be in the range [0, 1].')
    x = real(a).reshape(-1); w = np.ones(x.size) if weights is None else np.broadcast_to(real(weights), x.shape)
    if alpha in (0, 1): return float(x.min() if alpha == 0 else x.max())
    o = np.argsort(x); x, w = x[o], w[o]; cw, cx = np.cumsum(w), np.cumsum(w * x); W, T = float(cw[-1]), float(cx[-1])
    e = (alpha * (T - cx) + (1 - alpha) * cx) / (alpha * (W - cw) + (1 - alpha) * cw); nxt = np.concatenate([x[1:], np.asarray([inf])]); i = int(np.argmax((e >= x) & (e <= nxt))); return float(e[i])        # between two values the balance is linear


__all__ = public(globals(), 'sample', 'TooFew', 'real', 'scalar', 'public')
