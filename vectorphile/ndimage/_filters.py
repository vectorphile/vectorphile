"""Filters over neighbourhoods. The loops are native (_core/csrc/vp_sci.c)."""
from __future__ import annotations
import builtins as _b
import math

import vectorphile.numpy as np
from vectorphile._core import _vp_sci as _S

_MODES = {'reflect': 'reflect', 'grid-mirror': 'reflect', 'mirror': 'mirror', 'nearest': 'nearest', 'wrap': 'wrap', 'grid-wrap': 'wrap', 'constant': 'constant', 'grid-constant': 'constant'}


def _mode(m):
    if m not in _MODES: raise RuntimeError(f'boundary mode not supported: {m}')
    return _MODES[m]
def _axis(a, nd):
    if not -nd <= a < nd: raise np.exceptions.AxisError(a, nd) if hasattr(np, 'exceptions') and hasattr(np.exceptions, 'AxisError') else ValueError(f'axis {a} is out of bounds for array of dimension {nd}')
    return a % nd
def _axes(axes, nd):
    if axes is None: return tuple(range(nd))
    t = tuple(_axis(a, nd) for a in ((axes,) if isinstance(axes, int) else axes))
    if len(set(t)) != len(t): raise ValueError('axes must be unique')
    return t
def _seq(v, n, name='sequence argument'):
    if isinstance(v, str) or np.ndim(v) == 0: return [v] * n
    v = list(v.tolist() if hasattr(v, 'tolist') else v)
    if len(v) != n: raise RuntimeError(f'{name} must have length equal to input rank')
    return v
def _f(a): return np.ascontiguousarray(np.asarray(a).astype('float64'))
def _i(v): return np.asarray(list(v) or [0], dtype='int64')
def _type(output, a):
    if output is None: return a.dtype, None
    if hasattr(output, 'shape') and hasattr(output, '__setitem__'): return output.dtype, output
    return np.dtype(output), None
def _give(r, output, a, round_=False):
    """the result in the type asked for, written to `output` when that is an array"""
    t, o = _type(output, a); kind = np.dtype(t).kind
    if kind == 'b': r = r != 0
    elif kind in 'iu':
        if round_: r = np.where(r > 0, np.floor(r + 0.5), np.ceil(r - 0.5) if kind == 'i' else 0.0)
        r = np.trunc(r)
        if kind == 'u': r = r.astype('int64')
    r = r.astype(t)
    if o is not None: o[...] = r; return o
    return r
def _complex(f, a, *rest, **k):
    """a linear filter of complex numbers, part by part"""
    cv = complex(k.pop('cval', 0.0)); k.pop('output', None); return f(a.real, *rest, cval=cv.real, **k) + 1j * f(a.imag, *rest, cval=cv.imag, **k)


def _index(n, lo, hi, mode):
    if mode == 'nearest': return [min(max(i, 0), n - 1) for i in range(-lo, n + hi)]
    if mode == 'wrap': return [i % n for i in range(-lo, n + hi)]
    if mode == 'mirror' and n == 1: return [0] * (n + lo + hi)
    p = 2 * n if mode == 'reflect' else 2 * n - 2; return [(lambda q: q if q < n else p - q - (mode == 'reflect'))(i % p) for i in range(-lo, n + hi)]


def _pad(x, pads, modes, cval):
    for ax, ((lo, hi), m) in enumerate(zip(pads, modes)):
        if not lo and not hi or not x.shape[ax]: continue
        if m == 'constant':
            sh = list(x.shape); sh[ax] += lo + hi; y = np.full(tuple(sh), float(cval)); y[(slice(None),) * ax + (slice(lo, lo + x.shape[ax]),)] = x; x = y
        else: x = np.take(x, np.asarray(_index(x.shape[ax], lo, hi, m), dtype='int64'), axis=ax)
    return np.ascontiguousarray(x)


def _corr1d(x, w, axis, mode, cval, origin):
    """correlation of a float64 array with the list w along one axis"""
    m = len(w); lo = m // 2 + origin; hi = m - 1 - lo
    if lo < 0 or hi < 0: raise ValueError('Invalid origin; origin must satisfy -(len(weights) // 2) <= origin <= (len(weights)-1) // 2')
    if not x.size: return x.copy()
    if axis < x.ndim - 1:                                                 # whole rows at a time, without turning the array round
        sh = _spread([m], [axis], x.ndim, 1); return _near(x, np.ones(tuple(sh), dtype=bool), _spread([origin], [axis], x.ndim), [mode] * x.ndim, cval, -1, np.asarray(w, dtype='float64').reshape(tuple(sh)))
    y = x; n = y.shape[-1]
    p = _pad(y, [(0, 0)] * (y.ndim - 1) + [(lo, hi)], ['constant'] * (y.ndim - 1) + [mode], cval); out = np.zeros(y.shape); _S.corr1d(y.size // n, n, m, p, np.asarray(w, dtype='float64'), out); return out


def correlate1d(input, weights, axis=-1, output=None, mode='reflect', cval=0.0, origin=0):
    a = np.asarray(input); w = np.asarray(weights)
    if a.dtype.kind == 'c': return _complex(correlate1d, a, weights, axis=axis, mode=mode, cval=cval, origin=origin)
    if w.ndim != 1 or not w.size: raise RuntimeError('no filter weights given')
    return _give(_corr1d(_f(a), w.astype('float64').tolist(), _axis(axis, a.ndim), _mode(mode), cval, origin), output, a)
def convolve1d(input, weights, axis=-1, output=None, mode='reflect', cval=0.0, origin=0):
    w = np.asarray(weights); return correlate1d(input, w[::-1].copy(), axis, output, mode, cval, -origin - (w.size % 2 == 0))


def _near(x, foot, origins, modes, cval, rank=-1, weights=None):
    """weighted sums (rank < 0) or ranks over the true elements of foot"""
    if any(s == 0 for s in x.shape): return x.copy()
    pads = []
    for m, o in zip(foot.shape, origins):
        lo = m // 2 + o
        if lo < 0 or lo > m - 1: raise ValueError('invalid origin')
        pads.append((lo, m - 1 - lo))
    p = _pad(x, pads, modes, cval); st = [1] * x.ndim
    for i in range(x.ndim - 2, -1, -1): st[i] = st[i + 1] * p.shape[i + 1]
    at = np.nonzero(foot); off = _b.sum(((q.astype('int64') - lo) * s for q, (lo, _), s in zip(at, pads, st)), np.zeros(at[0].size, dtype='int64')); out = np.zeros(x.shape)
    _S.neighbours(x.ndim, _i(x.shape), _i(p.shape), _b.sum(lo * s for (lo, _), s in zip(pads, st)), off.size, np.ascontiguousarray(off), None if weights is None else np.ascontiguousarray(weights[at].astype('float64')), rank, p, out); return out


def _full(foot, axes, nd, vals=None):
    """a footprint for some axes, as one for all of them"""
    o = sorted(range(len(axes)), key=axes.__getitem__); sh = [1] * nd
    for i in o: sh[axes[i]] = foot.shape[i]
    return np.transpose(foot, o).reshape(tuple(sh))
def _spread(v, axes, nd, fill=0): r = [fill] * nd; [r.__setitem__(a, q) for a, q in zip(axes, v)]; return r


def correlate(input, weights, output=None, mode='reflect', cval=0.0, origin=0, *, axes=None):
    a, w = np.asarray(input), np.asarray(weights)
    if a.dtype.kind == 'c': return _complex(correlate, a, weights, mode=mode, cval=cval, origin=origin, axes=axes)
    if w.dtype.kind == 'c': return correlate(a, w.real, None, mode, cval, origin, axes=axes) - 1j * correlate(a, w.imag, None, mode, cval, origin, axes=axes)
    ax = _axes(axes, a.ndim)
    if w.ndim != len(ax): raise RuntimeError(f'weights.ndim ({w.ndim}) must match len(axes) ({len(ax)})')
    o = _spread(_seq(origin, len(ax)), ax, a.ndim); m = _spread([_mode(q) for q in _seq(mode, len(ax))], ax, a.ndim, 'reflect'); w = _full(w.astype('float64'), ax, a.ndim); return _give(_near(_f(a), np.ones(w.shape, dtype=bool), o, m, cval, -1, w), output, a)
def convolve(input, weights, output=None, mode='reflect', cval=0.0, origin=0, *, axes=None):
    w = np.asarray(weights); o = [-q - (s % 2 == 0) for q, s in zip(_seq(origin, w.ndim), w.shape)]; w = w[(slice(None, None, -1),) * w.ndim].copy(); return correlate(input, w.conj() if w.dtype.kind == 'c' else w, output, mode, cval, o, axes=axes)


def _gauss(sigma, order, r):
    if order < 0: raise ValueError('order must be non-negative')
    e = [math.exp(-0.5 * x * x / (sigma * sigma)) for x in range(-r, r + 1)]; s = math.fsum(e); q = [1.0]                                         # e times the polynomial q is the derivative
    for _ in range(order):
        d = [i * c for i, c in enumerate(q)][1:] + [0.0, 0.0]; u = [0.0] + [-c / (sigma * sigma) for c in q]; q = [a + b for a, b in zip(d + [0.0] * len(u), u)]
    return [v / s * _b.sum(c * x ** i for i, c in enumerate(q)) for v, x in zip(e, range(-r, r + 1))]
def _radius(sigma, truncate, radius):
    if radius is None: return int(truncate * float(sigma) + 0.5)
    if radius < 0 or radius != int(radius): raise ValueError('Radius must be a nonnegative integer.')
    return int(radius)


def gaussian_filter1d(input, sigma, axis=-1, order=0, output=None, mode='reflect', cval=0.0, truncate=4.0, *, radius=None): return correlate1d(input, _gauss(float(sigma), order, _radius(sigma, truncate, radius))[::-1], axis, output, mode, cval)
def gaussian_filter(input, sigma, order=0, output=None, mode='reflect', cval=0.0, truncate=4.0, *, radius=None, axes=None):
    a = np.asarray(input)
    if a.dtype.kind == 'c': return _complex(gaussian_filter, a, sigma, order=order, mode=mode, cval=cval, truncate=truncate, radius=radius, axes=axes)
    ax = _axes(axes, a.ndim); n = len(ax); x = _f(a); whole = np.dtype(_type(output, a)[0]).kind in 'iub'
    for d, s, o, m, r in zip(ax, _seq(sigma, n), _seq(order, n), _seq(mode, n), _seq(radius, n)):
        if s > 1e-15:
            x = _corr1d(x, _gauss(float(s), o, _radius(s, truncate, r))[::-1], d, _mode(m), cval, 0)
            if whole: x = _f(_give(x, output if isinstance(output, (str, type)) else None, a))                                                          # stages are stored in the output type
    return _give(x, output, a)


def _derive(input, axis, output, mode, cval, side):
    a = np.asarray(input); axis = _axis(axis, a.ndim)
    if a.dtype.kind == 'c': return _complex(lambda x, **k: _derive(x, axis, None, mode, k['cval'], side), a, cval=cval)
    m = _seq(mode, a.ndim); x = _corr1d(_f(a), [-1.0, 0.0, 1.0], axis, _mode(m[axis]), cval, 0)
    for d in range(a.ndim):
        if d != axis: x = _corr1d(x, side, d, _mode(m[d]), cval, 0)
    return _give(x, output, a)
def prewitt(input, axis=-1, output=None, mode='reflect', cval=0.0): return _derive(input, axis, output, mode, cval, [1.0, 1.0, 1.0])
def sobel(input, axis=-1, output=None, mode='reflect', cval=0.0): return _derive(input, axis, output, mode, cval, [1.0, 2.0, 1.0])


def generic_laplace(input, derivative2, output=None, mode='reflect', cval=0.0, extra_arguments=(), extra_keywords=None, *, axes=None):
    a = np.asarray(input); ax = _axes(axes, a.ndim); r = None
    for d, m in zip(ax, _seq(mode, len(ax))): v = np.asarray(derivative2(a, d, _type(output, a)[0], m, cval, *extra_arguments, **(extra_keywords or {}))); r = v if r is None else r + v
    return _give(a if r is None else r, output, a) if a.dtype.kind != 'c' else r
def laplace(input, output=None, mode='reflect', cval=0.0, *, axes=None): return generic_laplace(input, lambda x, d, o, m, c: correlate1d(x, [1, -2, 1], d, o, m, c), output, mode, cval, axes=axes)
def gaussian_laplace(input, sigma, output=None, mode='reflect', cval=0.0, *, axes=None, **k):
    nd = np.ndim(input); ax = _axes(axes, nd); s = _seq(sigma, len(ax)); return generic_laplace(input, lambda x, d, o, m, c: gaussian_filter(x, s, [2 if q == d else 0 for q in ax], o, m, c, axes=ax, **k), output, mode, cval, axes=ax)
def generic_gradient_magnitude(input, derivative, output=None, mode='reflect', cval=0.0, extra_arguments=(), extra_keywords=None, *, axes=None):
    a = np.asarray(input); ax = _axes(axes, a.ndim); r = np.zeros(a.shape)
    for d, m in zip(ax, _seq(mode, len(ax))): v = _f(derivative(a, d, _type(output, a)[0], m, cval, *extra_arguments, **(extra_keywords or {}))); r = r + v * v
    return _give(np.sqrt(r) if ax else a, output, a)
def gaussian_gradient_magnitude(input, sigma, output=None, mode='reflect', cval=0.0, *, axes=None, **k):
    nd = np.ndim(input); ax = _axes(axes, nd); s = _seq(sigma, len(ax)); return generic_gradient_magnitude(input, lambda x, d, o, m, c: gaussian_filter(x, s, [1 if q == d else 0 for q in ax], o, m, c, axes=ax, **k), output, mode, cval, axes=ax)


def uniform_filter1d(input, size, axis=-1, output=None, mode='reflect', cval=0.0, origin=0):
    if size < 1: raise RuntimeError('incorrect filter size')
    a = np.asarray(input)
    if a.dtype.kind == 'c': return _complex(uniform_filter1d, a, size, axis=axis, mode=mode, cval=cval, origin=origin)
    return _give(_corr1d(_f(a), [1.0] * size, _axis(axis, a.ndim), _mode(mode), cval, origin) / size, output, a)
def uniform_filter(input, size=3, output=None, mode='reflect', cval=0.0, origin=0, *, axes=None):
    a = np.asarray(input); ax = _axes(axes, a.ndim); n = len(ax); x = a
    for d, s, o, m in zip(ax, _seq(size, n), _seq(origin, n), _seq(mode, n)):
        if s > 1: x = uniform_filter1d(x, int(s), d, _type(output, a)[0] if a.dtype.kind != 'c' else None, m, cval, o)
    return _give(x, output, a) if a.dtype.kind != 'c' else x


def _extreme1d(x, size, axis, mode, cval, origin, top):
    sh = [1] * x.ndim; sh[axis] = size; return _near(x, np.ones(tuple(sh), dtype=bool), _spread([origin], [axis], x.ndim), [mode] * x.ndim, cval, size - 1 if top else 0)
def _line(top):
    def f(input, size, axis=-1, output=None, mode='reflect', cval=0.0, origin=0):
        a = np.asarray(input)
        if a.dtype.kind == 'c': raise TypeError('Complex type not supported')
        if size < 1: raise RuntimeError('incorrect filter size')
        return _give(_extreme1d(_f(a), int(size), _axis(axis, a.ndim), _mode(mode), cval, origin, top), output, a)
    return f
minimum_filter1d, maximum_filter1d = _line(False), _line(True)


def _extreme(input, size, foot, struct, output, mode, cval, origin, top, axes):
    a = np.asarray(input)
    if a.dtype.kind == 'c': raise TypeError('Complex type not supported')
    ax = _axes(axes, a.ndim); n = len(ax); o, m = _seq(origin, n), [_mode(q) for q in _seq(mode, n)]; x = _f(a)
    if struct is None:
        if foot is None:
            if size is None: raise RuntimeError('no footprint provided')
            box = [int(s) for s in _seq(size, n)]
        else:
            foot = np.asarray(foot).astype(bool)
            if not bool(foot.any()): raise ValueError('All-zero footprint is not supported.')
            box = list(foot.shape) if foot.ndim == n and bool(foot.all()) else None
        if box:
            for d, s, q, w in zip(ax, box, o, m):
                if s > 1: x = _extreme1d(x, s, d, w, cval, q, top)
            return _give(x, output, a)
    else: struct = np.asarray(struct).astype('float64'); foot = np.ones(struct.shape, dtype=bool) if foot is None else np.asarray(foot).astype(bool)
    if foot.ndim != n: raise RuntimeError(f'footprint.ndim ({foot.ndim}) must match len(axes) ({n})')
    k = int(foot.sum()); w = None if struct is None else _full(struct if top else -struct, ax, a.ndim); return _give(_near(x, _full(foot, ax, a.ndim), _spread(o, ax, a.ndim), _spread(m, ax, a.ndim, 'reflect'), cval, k - 1 if top else 0, w), output, a)
def minimum_filter(input, size=None, footprint=None, output=None, mode='reflect', cval=0.0, origin=0, *, axes=None): return _extreme(input, size, footprint, None, output, mode, cval, origin, False, axes)
def maximum_filter(input, size=None, footprint=None, output=None, mode='reflect', cval=0.0, origin=0, *, axes=None): return _extreme(input, size, footprint, None, output, mode, cval, origin, True, axes)


def _ranked(input, pick, size, foot, output, mode, cval, origin, axes):
    a = np.asarray(input)
    if a.dtype.kind == 'c': raise TypeError('Complex type not supported')
    ax = _axes(axes, a.ndim); n = len(ax)
    if foot is None:
        if size is None: raise RuntimeError('no footprint or filter size provided')
        foot = np.ones(tuple(int(s) for s in _seq(size, n)), dtype=bool)
    foot = np.asarray(foot).astype(bool); k = int(foot.sum())
    if foot.ndim != n: raise RuntimeError(f'footprint.ndim ({foot.ndim}) must match len(axes) ({n})')
    r = pick(k)
    if not 0 <= r < k: raise RuntimeError('rank not within filter footprint size')
    return _give(_near(_f(a), _full(foot, ax, a.ndim), _spread(_seq(origin, n), ax, a.ndim), _spread([_mode(q) for q in _seq(mode, n)], ax, a.ndim, 'reflect'), cval, r), output, a)
def rank_filter(input, rank, size=None, footprint=None, output=None, mode='reflect', cval=0.0, origin=0, *, axes=None): return _ranked(input, lambda k: int(rank) + (k if rank < 0 else 0), size, footprint, output, mode, cval, origin, axes)
def median_filter(input, size=None, footprint=None, output=None, mode='reflect', cval=0.0, origin=0, *, axes=None): return _ranked(input, lambda k: k // 2, size, footprint, output, mode, cval, origin, axes)
def percentile_filter(input, percentile, size=None, footprint=None, output=None, mode='reflect', cval=0.0, origin=0, *, axes=None):
    p = percentile + 100 if percentile < 0 else percentile
    if not 0 <= p <= 100: raise RuntimeError('invalid percentile')
    return _ranked(input, lambda k: k - 1 if p == 100 else int(k * p / 100), size, footprint, output, mode, cval, origin, axes)


def _windows(input, foot, mode, cval, origin):
    """the padded array, and for every element the positions of its neighbours"""
    x = _f(input); pads = [(m // 2 + o, m - 1 - m // 2 - o) for m, o in zip(foot.shape, origin)]; p = _pad(x, pads, mode, cval); st = [1] * x.ndim
    for i in range(x.ndim - 2, -1, -1): st[i] = st[i + 1] * p.shape[i + 1]
    off = _b.sum((q.astype('int64') * s for q, s in zip(np.nonzero(foot), st)), np.zeros(int(foot.sum()), dtype='int64')); at = np.zeros(1, dtype='int64')
    for n, s in zip(x.shape, st): at = (at.reshape(-1, 1) + np.arange(n) * s).reshape(-1)
    return p.reshape(-1), at.reshape(-1, 1) + off
def generic_filter(input, function, size=None, footprint=None, output=None, mode='reflect', cval=0.0, origin=0, extra_arguments=(), extra_keywords=None, *, axes=None):
    a = np.asarray(input); ax = _axes(axes, a.ndim); n = len(ax); foot = np.ones(tuple(int(s) for s in _seq(size, n)), dtype=bool) if footprint is None else np.asarray(footprint).astype(bool); p, at = _windows(a, _full(foot, ax, a.ndim), _spread([_mode(q) for q in _seq(mode, n)], ax, a.ndim, 'reflect'), cval, _spread(_seq(origin, n), ax, a.ndim)); k = extra_keywords or {}
    W = p[at]; return _give(np.asarray([float(function(W[i], *extra_arguments, **k)) for i in range(W.shape[0])], dtype='float64').reshape(a.shape), output, a)
def generic_filter1d(input, function, filter_size, axis=-1, output=None, mode='reflect', cval=0.0, origin=0, extra_arguments=(), extra_keywords=None):
    a = np.asarray(input); axis = _axis(axis, a.ndim); y = np.moveaxis(_f(a), axis, -1); lo = filter_size // 2 + origin; n = y.shape[-1]; p = _pad(y, [(0, 0)] * (a.ndim - 1) + [(lo, filter_size - 1 - lo)], ['reflect'] * (a.ndim - 1) + [_mode(mode)], cval).reshape(-1, n + filter_size - 1); out = np.zeros((p.shape[0], n))
    for i in range(p.shape[0]): o = np.zeros(n); function(p[i].copy(), o, *extra_arguments, **(extra_keywords or {})); out[i] = o
    return _give(np.moveaxis(out.reshape(y.shape), -1, axis), output, a)
def vectorized_filter(input, function, *, size=None, footprint=None, output=None, mode='reflect', cval=None, origin=None, axes=None, batch_memory=2 ** 30):
    """function(windows, axis=-1) sees many windows at once"""
    a = np.asarray(input); ax = _axes(axes, a.ndim); n = len(ax); box = footprint is None; foot = np.ones(tuple(int(s) for s in _seq(size, n)), dtype=bool) if box else np.asarray(footprint).astype(bool); valid = mode == 'valid'; org = _seq(origin or 0, n)
    p, at = _windows(a, _full(foot, ax, a.ndim), _spread(['constant' if valid else _mode(mode)] * n, ax, a.ndim, 'reflect'), 0.0 if cval is None else cval, _spread(org, ax, a.ndim)); W = p[at]
    r = np.asarray(function(W.reshape(-1, *foot.shape), axis=tuple(range(-n, 0))) if box else function(W, axis=-1)).reshape(a.shape)
    if valid: r = r[tuple(slice(foot.shape[ax.index(d)] // 2, r.shape[d] - (foot.shape[ax.index(d)] - 1 - foot.shape[ax.index(d)] // 2)) if d in ax else slice(None) for d in range(a.ndim))]
    return r if output is None else _give(r, output, a)
