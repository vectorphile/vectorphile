"""Statistics that skip nan, quantiles, index builders, access along an axis, and np.testing."""
from __future__ import annotations

import builtins as _b
import math as _math
import warnings as _warnings

import vectorphile.numpy as _np
from vectorphile._core.ndarray import NDArray as _ND

nan, inf = float('nan'), float('inf')
euler_gamma = 0.5772156649015329
little_endian = True


def _axes(axis, nd):
    out = tuple(range(nd)) if axis is None else tuple(v + nd if v < 0 else v for v in (axis if isinstance(axis, (tuple, list)) else (int(axis),)))
    if _b.any(not 0 <= v < nd for v in out): raise exceptions.AxisError(axis, nd)
    if len(set(out)) < len(out): raise ValueError('duplicate value in \'axis\'')
    return out


def _lined(a, axis):
    """a with the given axes made into one last axis, and the shape its reduction has with keepdims"""
    ax = _axes(axis, a.ndim); rest = [i for i in range(a.ndim) if i not in ax]; lead = tuple(a.shape[i] for i in rest)
    x = a.reshape(-1) if a.ndim < 2 or axis is None else a.transpose((*rest, *ax)).reshape((*lead, _math.prod(a.shape[i] for i in ax)))
    return x, tuple(1 if i in ax else n for i, n in enumerate(a.shape))


def _done(r, out=None):
    if out is not None: out[...] = r; return out
    return r.item() if isinstance(r, _ND) and r.ndim == 0 else r


def _real(a):
    a = _np.asarray(a); return a if a.dtype.kind in 'fc' else a.astype('float64')


# ── quantiles ──────────────────────────────────────────────────────

_AB = {'linear': (1.0, 1.0), 'interpolated_inverted_cdf': (0.0, 1.0), 'hazen': (0.5, 0.5), 'weibull': (0.0, 0.0), 'median_unbiased': (1 / 3, 1 / 3), 'normal_unbiased': (3 / 8, 3 / 8)}
METHODS = (*_AB, 'inverted_cdf', 'averaged_inverted_cdf', 'closest_observation', 'lower', 'higher', 'midpoint', 'nearest')


def _where_at(n, q, method):
    """The places of the two order statistics around quantile q of n values, and the weight of the upper one"""
    if method in _AB:
        a, b = _AB[method]; v = (n - 1) * q if method == 'linear' else n * q + (a + q * (1 - a - b)) - 1; lo = _np.floor(v); g = v - lo
    elif method == 'inverted_cdf': v = n * q - 1; lo = _np.floor(v); g = _np.where(v > lo, 1.0, 0.0)
    elif method == 'averaged_inverted_cdf': v = n * q - 1; lo = _np.floor(v); g = _np.where(v > lo, 1.0, 0.5)
    elif method == 'closest_observation': v = n * q - 1.5; lo = _np.floor(v); g = _np.where((v == lo) & (lo % 2 == 1), 0.0, 1.0)
    else:
        v = (n - 1) * q; lo = _np.floor(v); g = {'lower': lambda: 0.0 * v, 'higher': lambda: _np.where(v > lo, 1.0, 0.0), 'midpoint': lambda: _np.where(v > lo, 0.5, 0.0), 'nearest': lambda: _np.rint(v) - lo}[method]()
    top = _np.maximum(n - 1.0, 0.0); return _np.clip(lo, 0.0, top), _np.clip(lo + 1, 0.0, top), _np.where(v < 0, 0.0, _np.where(v > top, 1.0, g))


def _quantiles(a, q, axis, method, keepdims, skip, weights=None, out=None):
    if method not in METHODS: raise ValueError(f'{method!r} is not a valid method. Use one of: {sorted(METHODS)}')
    a, wide = _np.asarray(a), not isinstance(q, (int, float)); q = _np.asarray(q); q = q.astype('float64')
    if wide and a.dtype.kind == 'f' and (method in _AB or method in ('midpoint', 'averaged_inverted_cdf')): a = a.astype('float64')      # many quantiles are an array of doubles, which decides the type
    if q.size and not bool(((q >= 0) & (q <= 1)).all()): raise ValueError('Quantiles must be in the range [0, 1]')
    keep = a.dtype if method in ('lower', 'higher', 'nearest', 'inverted_cdf', 'closest_observation') or a.dtype.kind == 'f' else None
    x, kept = _lined(a, axis); lead = tuple(x.shape[:-1]); w = None
    if weights is not None:
        if method != 'inverted_cdf': raise ValueError(f"Only method 'inverted_cdf' supports weights. Got: {method}.")
        w = _np.asarray(weights).astype('float64')
        if tuple(w.shape) != tuple(a.shape): i, = _axes(axis, a.ndim); w = _np.broadcast_to(w.reshape(tuple(-1 if j == i else 1 for j in range(a.ndim))), a.shape)
        w = _lined(w, axis)[0]
        if bool((w < 0).any()): raise ValueError('Weights must be non-negative.')
    bad = _np.isnan(x) if x.dtype.kind == 'f' else None; holes = bad is not None and bool(bad.any())
    if not x.shape[-1]:
        if not skip: raise IndexError('cannot take a quantile of no values')
        r = _np.full((*q.shape, *lead), nan)
    else:
        if w is not None: o = _np.argsort(x, axis=-1, kind='stable'); s = _np.take_along_axis(x, o, axis=-1); w = _np.take_along_axis(w if not (holes and skip) else _np.where(bad, 0.0, w), o, axis=-1)
        else: s = _np.sort(x, axis=-1)
        n = (_np.full(lead, float(x.shape[-1])) if not (holes and skip) else (~bad).sum(axis=-1).astype('float64')); n = _np.asarray(n)
        Q = q.reshape(-1); N = n.reshape((*lead, 1))
        if w is not None:                                       # the first value where the weight so far reaches q; weights of 0 do not count
            c = _np.cumsum(w, axis=-1); goal = _np.expand_dims(Q * c[..., -1:], -1); some = _np.expand_dims(c, -2); at = ((some < goal) | (some <= 0)).sum(axis=-1); r = _np.take_along_axis(s, _np.minimum(at, s.shape[-1] - 1), axis=-1)
        else:
            lo, hi, g = _where_at(N, Q, method); u, v = _np.take_along_axis(s, lo.astype('int64'), axis=-1), _np.take_along_axis(s, hi.astype('int64'), axis=-1)
            r = _np.where(g == 0, u, _np.where(g == 1, v, _np.where(u == v, u, _np.where(g < 0.5, u + (v - u) * g, v - (v - u) * (1 - g))))) if method not in ('lower', 'inverted_cdf', 'higher', 'nearest', 'closest_observation') else _np.where(g > 0, v, u)
        if holes: r = _np.where((N == 0) if skip else bad.any(axis=-1).reshape((*lead, 1)), nan, r)
        r = _np.moveaxis(r, -1, 0) if lead else r
        r = r.reshape((*q.shape, *lead))
    if keep is not None and r.dtype != keep: r = r.astype(keep)
    if keepdims: r = r.reshape((*q.shape, *kept))
    return _done(r, out)


def _hundredth(q): return _np.asarray(q).astype('float64') / 100


def install_quantiles(ns):
    fast = ns['quantile']                                       # one selection in C, for all the values together

    def quantile(a, q, axis=None, out=None, overwrite_input=False, method='linear', keepdims=False, *, weights=None, interpolation=None):
        """The q-th quantile, by any of NumPy's thirteen methods"""
        m = interpolation or method
        if axis is None and m in ('linear', 'lower', 'higher', 'nearest', 'midpoint') and out is None and weights is None and not keepdims and isinstance(q, (int, float, list, tuple)) and not (isinstance(q, (list, tuple)) and _np.ndim(q) != 1) and getattr(a, 'size', 0) >= 64 and m == 'linear': return fast(a, q, method=m)
        return _quantiles(a, q, axis, m, keepdims, False, weights, out)

    def percentile(a, q, axis=None, out=None, overwrite_input=False, method='linear', keepdims=False, *, weights=None, interpolation=None):
        """The q-th percentile"""
        p = q / 100 if isinstance(q, (int, float)) else [v / 100 for v in q] if isinstance(q, (list, tuple)) and _b.all(isinstance(v, (int, float)) for v in q) else _hundredth(q)
        return quantile(a, p, axis, out, overwrite_input, method, keepdims, weights=weights, interpolation=interpolation)

    def median(a, axis=None, out=None, overwrite_input=False, keepdims=False): return quantile(a, 0.5, axis, out, overwrite_input, 'linear', keepdims)
    for f in (quantile, percentile, median): f.__module__ = 'vectorphile.numpy'; ns[f.__name__] = f


def nanquantile(a, q, axis=None, out=None, overwrite_input=False, method='linear', keepdims=False, *, weights=None, interpolation=None): return _quantiles(a, q, axis, interpolation or method, keepdims, True, weights, out)
def nanpercentile(a, q, axis=None, out=None, overwrite_input=False, method='linear', keepdims=False, *, weights=None, interpolation=None): return nanquantile(a, _hundredth(q), axis, out, False, method, keepdims, weights=weights, interpolation=interpolation)
def nanmedian(a, axis=None, out=None, overwrite_input=False, keepdims=False): return nanquantile(a, 0.5, axis, out, False, 'linear', keepdims)


# ── sums, means and extremes that skip nan ─────────────────────────

def _masked(a, where, dtype=None):
    a = _np.asarray(a); a = a if dtype is None else a.astype(dtype); ok = ~_np.isnan(a) if a.dtype.kind in 'fc' else _np.ones(a.shape, dtype='bool'); return a, ok if where is True else ok & _np.asarray(where)


def _extreme(a, axis, out, keepdims, initial, where, up):
    a, ok = _masked(a, where); f = _np.max if up else _np.min; ax = _axes(axis, a.ndim)
    if a.dtype.kind != 'f' and where is True: r = f(a, axis=axis, keepdims=keepdims); return _done(r if initial is None else (_np.maximum if up else _np.minimum)(r, initial), out)
    if not a.size and initial is None: raise ValueError(f'zero-size array to reduction operation fm{"ax" if up else "in"} which has no identity')
    r = _np.asarray(f(_np.where(ok, a, -inf if up else inf), axis=ax, keepdims=keepdims)); none = ~_np.asarray(ok.any(axis=ax, keepdims=keepdims))
    if initial is not None: r = (_np.maximum if up else _np.minimum)(r, initial)
    elif bool(none.any()): _warnings.warn('All-NaN slice encountered', RuntimeWarning, stacklevel=3); r = _np.where(none, nan, r)
    return _done(r.astype(a.dtype), out)


def nanmax(a, axis=None, out=None, keepdims=False, initial=None, where=True): return _extreme(a, axis, out, keepdims, initial, where, True)
def nanmin(a, axis=None, out=None, keepdims=False, initial=None, where=True): return _extreme(a, axis, out, keepdims, initial, where, False)


def nansum(a, axis=None, dtype=None, out=None, keepdims=False, initial=None, where=True):
    a, ok = _masked(a, where, dtype); r = _np.where(ok, a, _np.zeros((), dtype=a.dtype)).sum(axis=axis, keepdims=keepdims); return _done(r if initial is None else r + initial, out)


def nanprod(a, axis=None, dtype=None, out=None, keepdims=False, initial=None, where=True):
    a, ok = _masked(a, where, dtype); r = _np.prod(_np.where(ok, a, _np.ones((), dtype=a.dtype)), axis=axis, keepdims=keepdims); return _done(r if initial is None else r * initial, out)


def nanmean(a, axis=None, dtype=None, out=None, keepdims=False, *, where=True):
    a, ok = _masked(_real(a), where, dtype); n = _np.asarray(ok.sum(axis=axis, keepdims=keepdims)); s = _np.asarray(_np.where(ok, a, 0.0).astype(a.dtype).sum(axis=axis, keepdims=keepdims))
    if not bool(n.all()): _warnings.warn('Mean of empty slice', RuntimeWarning, stacklevel=2)
    return _done(_np.where(n > 0, s / _np.where(n > 0, n, 1), nan).astype(a.dtype), out)


def nanvar(a, axis=None, dtype=None, out=None, ddof=0, keepdims=False, *, where=True, mean=None, correction=None):
    ddof = ddof if correction is None else correction; a, ok = _masked(_real(a), where, dtype); ax = _axes(axis, a.ndim); n = _np.asarray(ok.sum(axis=ax, keepdims=True)); m = _np.where(ok, a, 0.0).sum(axis=ax, keepdims=True) / _np.where(n > 0, n, 1) if mean is None else _np.asarray(mean)
    d = _np.where(ok, _np.abs(a - m), 0.0); s = (d * d).sum(axis=ax, keepdims=True); free = n - ddof
    if bool((free <= 0).any()): _warnings.warn('Degrees of freedom <= 0 for slice.', RuntimeWarning, stacklevel=3)
    r = _np.where(free > 0, s / _np.where(free > 0, free, 1), nan).astype({'complex64': 'float32', 'complex128': 'float64'}.get(str(a.dtype), str(a.dtype))); return _done(r if keepdims else _np.asarray(r).reshape(tuple(v for i, v in enumerate(a.shape) if i not in ax)), out)


def nanstd(a, axis=None, dtype=None, out=None, ddof=0, keepdims=False, *, where=True, mean=None, correction=None): return _done(_np.sqrt(_np.asarray(nanvar(a, axis, dtype, None, ddof, keepdims, where=where, mean=mean, correction=correction))), out)


# ── along an axis ──────────────────────────────────────────────────

def _grid(i, axis):
    """The indexes that, with i on the given axis, name the elements i means"""
    return tuple(i if j == axis else _np.arange(n).reshape(tuple(n if k == j else 1 for k in range(i.ndim))) for j, n in enumerate(i.shape))


def take_along_axis(arr, indices, axis=-1):
    a, i = _np.asarray(arr), _np.asarray(indices)
    if axis is None: a, axis = a.reshape(-1), 0
    if a.ndim != i.ndim: raise ValueError('`indices` and `arr` must have the same number of dimensions')
    axis, = _axes(axis, a.ndim)
    if i.dtype.kind not in 'iu': raise IndexError('`indices` must be an integer array')
    n = a.shape[axis]; i = i.astype('int64')
    if i.size and not bool(((i >= -n) & (i < n)).all()): raise IndexError(f'index out of bounds for axis {axis} with size {n}')
    b = _np.broadcast_shapes(tuple(1 if k == axis else v for k, v in enumerate(a.shape)), tuple(1 if k == axis else v for k, v in enumerate(i.shape))); full = tuple(i.shape[k] if k == axis else v for k, v in enumerate(b))
    a = _np.broadcast_to(a, tuple(n if k == axis else v for k, v in enumerate(b))); i = _np.moveaxis(_np.broadcast_to(i, full), axis, -1); a = _np.moveaxis(a, axis, -1)
    if not i.size: return _np.zeros(full, dtype=a.dtype)
    i = _np.where(i < 0, i + n, i); m = _math.prod(i.shape[:-1]); r = a.reshape(-1)[(i.reshape((m, -1)) + _np.arange(m).reshape((m, 1)) * n).reshape(-1)].reshape(i.shape); return _np.moveaxis(r, -1, axis)


def put_along_axis(arr, indices, values, axis):
    i = _np.asarray(indices).astype('int64')
    if axis is None: x = arr.reshape(-1); x[i.reshape(-1)] = values; arr[...] = x.reshape(arr.shape); return
    if arr.ndim != i.ndim: raise ValueError('`indices` and `arr` must have the same number of dimensions')
    axis, = _axes(axis, arr.ndim); full = tuple(i.shape[k] if k == axis else v for k, v in enumerate(arr.shape)); i = _np.broadcast_to(i, full); arr[_grid(i, axis)] = _np.broadcast_to(_np.asarray(values), full).astype(arr.dtype)


# ── index builders ─────────────────────────────────────────────────

class _Grid:
    def __init__(self, sparse): self.sparse = sparse
    def __getitem__(self, key):
        one = not isinstance(key, tuple); lines = []
        for s in ((key,) if one else key):
            a, b, c = s.start or 0, s.stop, 1 if s.step is None else s.step
            lines.append(_np.linspace(a, b, int(abs(c))) if isinstance(c, complex) else _np.arange(a, b, c))
        if one: return lines[0]
        t = _np.result_type(*(v.dtype for v in lines)); g = _np.meshgrid(*(v.astype(t) for v in lines), indexing='ij', sparse=self.sparse); return tuple(g) if self.sparse else _np.stack(g)


mgrid, ogrid = _Grid(False), _Grid(True)


class _Index:
    def __init__(self, always): self.always = always
    def __getitem__(self, key): return (key,) if self.always and not isinstance(key, tuple) else key


s_, index_exp = _Index(False), _Index(True)


class broadcast:
    """The shape that arrays have together, and an iterator over the values that meet"""
    def __init__(self, *a): self._a = [_np.asarray(v) for v in a]; self.shape = _np.broadcast_shapes(*(v.shape for v in self._a)); self.nd = self.ndim = len(self.shape); self.size, self.numiter = _math.prod(self.shape), len(a); self.reset()
    def reset(self): self._i = zip(*(_np.broadcast_to(v, self.shape).reshape(-1).tolist() for v in self._a)); self.index = 0
    def __iter__(self): return self
    def __next__(self): v = next(self._i); self.index += 1; return v


# ── errors, and checks for tests ───────────────────────────────────

class exceptions:
    class AxisError(ValueError, IndexError):
        def __init__(self, axis, ndim=None, msg_prefix=None): super().__init__(axis if ndim is None else f'{msg_prefix + ": " if msg_prefix else ""}axis {axis} is out of bounds for array of dimension {ndim}'); self.axis, self.ndim = axis, ndim
    class ComplexWarning(RuntimeWarning): pass
    class VisibleDeprecationWarning(UserWarning): pass
    class RankWarning(RuntimeWarning): pass
    class DTypePromotionError(TypeError): pass
    class TooHardError(RuntimeError): pass


class _Strides:
    """np.lib.stride_tricks"""
    @staticmethod
    def sliding_window_view(x, window_shape, axis=None, *, subok=False, writeable=False):
        x = _np.asarray(x); w = tuple(window_shape) if isinstance(window_shape, (tuple, list)) else (int(window_shape),)
        if axis is None:
            axis = tuple(range(x.ndim))
            if len(w) != x.ndim: raise ValueError(f'Since axis is None, must provide window_shape for all dimensions of `x`; got {len(w)} window_shape elements and `x.ndim` is {x.ndim}.')
        else: axis = tuple(v + x.ndim if v < 0 else v for v in (axis if isinstance(axis, (tuple, list)) else (axis,)))
        for n, a in zip(w, axis):                               # the windows of one axis after the other, each as a new last axis
            m = x.shape[a] - n + 1
            if n < 0: raise ValueError('`window_shape` cannot contain negative values')
            if m < 1: raise ValueError('window shape cannot be larger than input array shape')
            y = _np.moveaxis(x, a, -1); y = y[..., _np.arange(m).reshape((m, 1)) + _np.arange(n)]; x = _np.moveaxis(y, -2, a)
        return x
    @staticmethod
    def broadcast_to(a, shape, subok=False): return _np.broadcast_to(a, shape)
    @staticmethod
    def broadcast_arrays(*a, subok=False): return _np.broadcast_arrays(*a)


class lib:
    stride_tricks = _Strides


def _list(x): return x.tolist() if hasattr(x, 'tolist') else x
def _close(a, b, rtol, atol, same_nan=True):
    a, b = _np.asarray(a), _np.asarray(b); ok = _np.isclose(a.astype('float64') if a.dtype.kind in 'biu' else a, b.astype('float64') if b.dtype.kind in 'biu' else b, rtol=rtol, atol=atol, equal_nan=same_nan); return bool(_np.asarray(ok).all())


def install_testing(T):
    """More of np.testing"""
    import contextlib
    import re

    def assert_(val, msg=''):
        if not val: raise AssertionError(msg() if callable(msg) else msg)
    def _shapes(x, y, msg):
        x, y = _np.asarray(x), _np.asarray(y)
        if x.shape != y.shape and x.ndim and y.ndim: raise AssertionError(f'{msg}\n(shapes {x.shape}, {y.shape} mismatch)')
        return x, y
    def assert_array_almost_equal(actual, desired, decimal=6, err_msg='', verbose=True):
        x, y = _shapes(actual, desired, err_msg)
        if not _close(x, y, 0.0, 1.5 * 10.0 ** -decimal): raise AssertionError(f'Arrays are not almost equal to {decimal} decimals {err_msg}\n ACTUAL: {actual!r}\n DESIRED: {desired!r}')
    def assert_almost_equal(actual, desired, decimal=7, err_msg='', verbose=True): assert_array_almost_equal(actual, desired, decimal, err_msg)
    def assert_approx_equal(actual, desired, significant=7, err_msg='', verbose=True):
        m = _b.max(abs(float(actual)), abs(float(desired)))
        if actual != desired and m and not abs(float(actual) - float(desired)) / 10 ** _math.floor(_math.log10(m)) < 10.0 ** -(significant - 1): raise AssertionError(f'Items are not equal to {significant} significant digits {err_msg}: {actual!r} {desired!r}')
    def assert_array_less(x, y, err_msg='', verbose=True, *, strict=False):
        if not bool(_np.asarray(_np.asarray(x) < _np.asarray(y)).all()): raise AssertionError(f'Arrays are not strictly ordered `x < y` {err_msg}\n x: {x!r}\n y: {y!r}')
    def _spacings(x, y): x, y = _real(x), _real(y); return _np.abs(x - y) / _np.maximum(_np.spacing(_np.abs(x)), _np.spacing(_np.abs(y)))
    def assert_array_max_ulp(a, b, maxulp=1, dtype=None):
        r = _spacings(a, b)
        if not bool(_np.asarray(r <= maxulp).all()): raise AssertionError(f'Arrays are not almost equal up to {maxulp} ULP')
        return r
    def assert_array_almost_equal_nulp(x, y, nulp=1):
        if not bool(_np.asarray(_spacings(x, y) <= nulp).all()): raise AssertionError(f'Arrays are not equal to {nulp} ULP')
    def assert_raises(exception_class, *a, **k): return assert_raises_regex(exception_class, None, *a, **k)
    def assert_raises_regex(exception_class, expected_regexp, *a, **k):
        @contextlib.contextmanager
        def ctx():
            try: yield
            except exception_class as e:
                if expected_regexp is not None and not re.search(expected_regexp, str(e)): raise AssertionError(f'{expected_regexp!r} does not match {str(e)!r}') from e
            else: raise AssertionError(f'{getattr(exception_class, "__name__", exception_class)} not raised')
        if not a: return ctx()
        with ctx(): a[0](*a[1:], **k)
    def assert_warns(warning_class, *a, **k):
        @contextlib.contextmanager
        def ctx():
            with _warnings.catch_warnings(record=True) as w: _warnings.simplefilter('always'); yield
            if not _b.any(issubclass(v.category, warning_class) for v in w): raise AssertionError(f'{warning_class.__name__} not raised')
        if not a: return ctx()
        with ctx(): return a[0](*a[1:], **k)
    def assert_no_warnings(*a, **k):
        with _warnings.catch_warnings(): _warnings.simplefilter('error'); return a[0](*a[1:], **k)
    def assert_string_equal(actual, desired):
        if actual != desired: raise AssertionError(f'Differences in strings:\n{actual!r}\n{desired!r}')
    for n, f in list(locals().items()):
        if n.startswith('assert_') and not hasattr(T, n): setattr(T, n, staticmethod(f))


def install_methods():
    """The array methods that the core does not have"""
    class flatiter:
        def __init__(self, a): self.base, self._i = a, 0
        def __len__(self): return self.base.size
        def __iter__(self): return iter(self.base.reshape(-1).tolist())
        def __next__(self):
            if self._i >= self.base.size: raise StopIteration
            self._i += 1; return self[self._i - 1]
        def __getitem__(self, i): return _done(self.base.reshape(-1)[i])
        def __setitem__(self, i, v): x = self.base.reshape(-1).copy(); x[i] = v; self.base[...] = x.reshape(self.base.shape)
        def copy(self): return self.base.reshape(-1).copy()
        def __array__(self, *a, **k): return self.copy().__array__(*a, **k)
    def fset(a, v): a[...] = _np.resize(_np.asarray(v), a.shape)

    def partition(self, kth, axis=-1, kind='introselect', order=None): self[...] = _np.partition(self, kth, axis=axis)
    def compress(self, condition, axis=None, out=None): return _done(_np.compress(condition, self, axis=axis), out)
    def put(self, indices, values, mode='raise'): _np.put(self, indices, values)
    def tofile(self, fid, sep='', format='%s'):
        data = sep.join(str(v) for v in self.reshape(-1).tolist()) if sep else self.tobytes()
        if hasattr(fid, 'write'): fid.write(data)
        else:
            with open(fid, 'w' if sep else 'wb') as f: f.write(data)
    new = {'flat': property(flatiter, fset), 'partition': partition, 'argpartition': lambda self, kth, axis=-1, **k: _np.argpartition(self, kth, axis=axis), 'compress': compress, 'put': put, 'tofile': tofile,
           'choose': lambda self, choices, out=None, mode='raise': _done(_np.choose(self, choices), out), 'searchsorted': lambda self, v, side='left', sorter=None: _np.searchsorted(self if sorter is None else self[_np.asarray(sorter)], v, side=side),
           'mT': property(lambda self: _np.matrix_transpose(self)), 'device': property(lambda self: 'cpu')}
    for n, f in new.items():
        if not hasattr(_ND, n): setattr(_ND, n, f)
    return flatiter
