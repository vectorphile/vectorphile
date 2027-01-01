"""The rest of NumPy's public functions on vectorphile arrays: element-wise ufuncs (trigonometric,
hyperbolic, comparison, bitwise), index and shape helpers, polynomials, window functions, set
operations, numerical helpers (interp, gradient, trapezoid, convolve), np.fft and more random
distributions. Imported into vectorphile.numpy; built on the functions defined there.
"""
from __future__ import annotations

import builtins as _b
import math as _math
import itertools as _it

import vectorphile.numpy as _np
from vectorphile._core.ndarray import NDArray as _ND
from vectorphile._core import arith as _ar

_a = _np.asarray


def _f(x):
    """As a float array (float64 unless already floating or complex)."""
    a = _a(x)
    k = getattr(a.dtype, 'kind', None)
    return a if k in ('f', 'c') or str(a.dtype).startswith(('float', 'complex')) else a.astype('float64')


def _map(fn, x, dtype='float64'):
    """Apply a scalar Python function element-wise (for functions without a vector form)."""
    a = _a(x)
    if a.ndim == 0:
        return fn(a.item())
    out = [fn(v) for v in a.reshape(-1).tolist()]
    return _np.array(out, dtype=dtype).reshape(a.shape)


def _map2(fn, x, y, dtype='float64'):
    a, b = _np.broadcast_arrays(_a(x), _a(y))
    if a.ndim == 0:
        return fn(a.item(), b.item())
    out = [fn(u, v) for u, v in zip(a.reshape(-1).tolist(), b.reshape(-1).tolist())]
    return _np.array(out, dtype=dtype).reshape(a.shape)


# ── aliases (NumPy 2 array-API names) ───────────────────────────────────────

def acos(x): return _np.arccos(x)
def asin(x): return _np.arcsin(x)
def atan(x): return _np.arctan(x)
def fabs(x): return _np.abs(_f(x))
def pow(x, y): return _np.power(x, y)
def concat(arrays, axis=0): return _np.concatenate(arrays, axis=axis)
def permute_dims(a, axes=None): return _np.transpose(a, axes)
def positive(x): return _a(x).copy()
def astype(x, dtype, copy=True): return _a(x).astype(dtype)
def matrix_transpose(x): return _np.swapaxes(_a(x), -1, -2)
def conjugate(x): return _a(x).conj()
conj = conjugate


# ── element-wise math ────────────────────────────────────────────────────────

def _float2(op, x, y):
    """A native two-argument function on floating point numbers: two plain numbers give a plain number"""
    plain = isinstance(x, (int, float)) and isinstance(y, (int, float))
    if not plain:                                   # a plain number takes the type of the array beside it
        if isinstance(x, (int, float)): y = _f(y); x = _np.asarray(float(x), dtype=y.dtype)
        elif isinstance(y, (int, float)): x = _f(x); y = _np.asarray(float(y), dtype=x.dtype)
    r = _ar.binary(op, _f(x), _f(y)); return float(r.item()) if plain else r


def arctan2(y, x): return _float2(_ar.ATAN2, y, x)
atan2 = arctan2
def hypot(x, y): return _float2(_ar.HYPOT, x, y)
def sinh(x): return _np._unary(x, 'sinh', _math.sinh)
def cosh(x): return _np._unary(x, 'cosh', _math.cosh)
def arcsinh(x): return _np._unary(x, 'asinh', _math.asinh)
def arccosh(x): return _np._unary(x, 'acosh', _math.acosh)
def arctanh(x): return _np._unary(x, 'atanh', _math.atanh)
asinh, acosh, atanh = arcsinh, arccosh, arctanh
def cbrt(x): return _np._unary(x, 'cbrt', _math.cbrt if hasattr(_math, 'cbrt') else lambda v: _math.copysign(_np._unary(_np.array([float(v)]), 'cbrt', None).tolist()[0], v))
def exp2(x): return _np._unary(x, 'exp2', lambda v: _math.pow(2.0, v))
def reciprocal(x):
    if isinstance(x, float) and x: return 1.0 / x
    a = _a(x)
    if a.dtype.kind in 'iub' : r = _np.where(a == 0, 0, _np.where(_np.abs(a) == 1, a, 0)).astype('int8' if a.dtype.kind == 'b' else a.dtype); return r.item() if isinstance(x, int) else r      # whole numbers stay whole
    return 1.0 / _f(x)
def deg2rad(x): return _f(x) * (_math.pi / 180.0)
def rad2deg(x): return _f(x) * (180.0 / _math.pi)
radians, degrees = deg2rad, rad2deg
def _bits(x):
    """The bits of floating point numbers, as signed integers of the same size"""
    return _np.frombuffer(x.tobytes(), dtype={2: 'int16', 4: 'int32', 8: 'int64'}[x.dtype.itemsize]).reshape(x.shape)


def _unbits(i, dtype): return _np.frombuffer(i.tobytes(), dtype=str(dtype)).reshape(i.shape)


def _pair_f(x, y):
    """Two arrays of the floating type they have together (a plain number takes the other's); and whether both are plain"""
    n = isinstance(x, (int, float)), isinstance(y, (int, float))
    if n[0] and not n[1]: y = _f(y); x = _np.asarray(float(x), dtype=y.dtype)
    elif n[1] and not n[0]: x = _f(x); y = _np.asarray(float(y), dtype=x.dtype)
    else: x, y = _f(x), _f(y); t = _np.result_type(x.dtype, y.dtype); x, y = x.astype(t), y.astype(t)
    return (*_np.broadcast_arrays(x, y), n[0] and n[1])


def _plain(r, one): return r.item() if one else r


def copysign(x, y): x, y, one = _pair_f(x, y); return _plain(_np.where(signbit(x) != signbit(y), -x, x), one)
def signbit(x): one = isinstance(x, (int, float)); return _plain(_bits(_f(x)) < 0, one)
def heaviside(x, h0): x, h, one = _pair_f(x, h0); return _plain(_np.where(x != x, x, _np.where(x == 0, h, (x > 0).astype(x.dtype))), one)
def logaddexp(x, y):
    """log(e^x + e^y) without overflow"""
    plain = isinstance(x, (int, float)) and isinstance(y, (int, float)); x, y = _f(x), _f(y); m = _np.maximum(x, y); same = x == y
    r = _np.where(same, m + _math.log(2), m + _np.log1p(_np.exp(-_np.abs(_np.where(same, 0.0 * _np.where(_np.isfinite(x), x, 0.0), x - y))))); return float(r.item()) if plain else r
def logaddexp2(x, y):
    """log2(2^x + 2^y) without overflow"""
    plain = isinstance(x, (int, float)) and isinstance(y, (int, float)); x, y = _f(x), _f(y); m = _np.maximum(x, y); same = x == y
    r = _np.where(same, m + 1.0, m + _np.log1p(_np.exp2(-_np.abs(_np.where(same, 0.0 * _np.where(_np.isfinite(x), x, 0.0), x - y)))) / _math.log(2)); return float(r.item()) if plain else r
def float_power(x, y): return _np.power(_f(x).astype('float64') if _f(x).dtype.kind == 'f' else _f(x), _f(y).astype('float64') if _f(y).dtype.kind == 'f' else _f(y))
def fmod(x, y):
    a, b = _a(x), _a(y); one = isinstance(x, (int, float)) and isinstance(y, (int, float))
    if a.dtype.kind in 'iub' and b.dtype.kind in 'iub':         # whole numbers: the sign of the first one, and 0 for a division by 0
        t = _np.result_type(a.dtype, b.dtype); t = 'int64' if t == 'bool' else t; a, b = a.astype(t), b.astype(t); z = b == 0; r = _np.abs(a) % _np.where(z, 1, _np.abs(b)); return _plain(_np.where(z, 0, _np.where(a < 0, -r, r)).astype(t), one)
    a, b, one = _pair_f(x, y); z = (b == 0) | _np.isinf(a) | (a != a) | (b != b); r = _ar.binary(_ar.FMOD, _np.where(z, 1.0, a).astype(a.dtype), _np.where(z, 1.0, b).astype(a.dtype)); return _plain(_np.where(z, float('nan'), r).astype(a.dtype), one)
def divmod(x, y): return _np.floor_divide(x, y), _np.mod(x, y)
def modf(x):
    x = _f(x); i = _np.trunc(x)
    return x - i, i
def frexp(x):
    """The numbers as m * 2^e with 0.5 <= |m| < 1"""
    one = isinstance(x, (int, float)); a = _f(x); y = a.astype('float64'); low = _np.abs(y) < 2.0 ** -1000; b = _bits(_np.where(low, y * 2.0 ** 54, y)); odd = (y == 0) | ~_np.isfinite(y)
    m = _np.where(odd, y, _unbits((b & 0x800fffffffffffff - 2 ** 64) | (1022 << 52), 'float64')).astype(a.dtype); e = _np.where(odd, 0, ((b >> 52) & 0x7ff) - 1022 - _np.where(low, 54, 0)).astype('int32'); return _plain(m, one), _plain(e, one)
def ldexp(x, i):
    """x * 2^i, in two steps so that neither power overflows"""
    one = isinstance(x, (int, float)) and isinstance(i, int); a = _f(x); n = _np.clip(_a(i).astype('int64'), -2200, 2200); h = n // 2; q = h // 2; y = a.astype('float64')
    for k in (q, h - q, (n - h) // 2, n - h - (n - h) // 2): y = y * _np.power(2.0, k.astype('float64'))
    return _plain(y.astype(a.dtype), one)
def isposinf(x): x = _f(x); return _np.isinf(x) & (x > 0)
def isneginf(x): x = _f(x); return _np.isinf(x) & (x < 0)
def sinc(x):
    x = _f(x); px = x * _math.pi
    return _np.where(x == 0, 1.0, _np.sin(px) / _np.where(x == 0, 1.0, px))
def fix(x): return _np.trunc(_f(x))
def nextafter(x, y):
    """The next number after x on the way to y"""
    x, y, one = _pair_f(x, y); i = _bits(x); r = _unbits((i + _np.where((y > x) == (x > 0), 1, -1)).astype(i.dtype), x.dtype); tiny = _unbits(_np.ones((), dtype=i.dtype), x.dtype)
    r = _np.where((x != x) | (y != y), float('nan'), _np.where(x == y, y, _np.where(x == 0, _np.where(y > 0, tiny, -tiny), r))).astype(x.dtype); return _plain(r, one)
def spacing(x):
    """The distance to the next number away from 0"""
    one = isinstance(x, (int, float)); a = _f(x); y = nextafter(a, copysign(_np.full(a.shape, float('inf'), dtype=a.dtype), a)); return _plain(_np.where(a == 0, _np.abs(y), _np.where(_np.isfinite(a), y - a, float('nan'))).astype(a.dtype), one)


def i0(x):
    """Modified Bessel function of the first kind, order 0 (power series)."""
    def one(v):
        s, t, k, q = 1.0, 1.0, 1, (v / 2.0) ** 2
        while True:
            t *= q / (k * k)
            s += t
            if t < 1e-17 * s:
                return s
            k += 1
    return _map(one, _f(x))


def _whole2(x, y):
    a, b = _a(x), _a(y); one = isinstance(x, int) and isinstance(y, int)
    if a.dtype.kind not in 'iub' or b.dtype.kind not in 'iub': raise TypeError('this function takes integers')
    if isinstance(y, int) and a.dtype.kind in 'iu': b = b.astype(a.dtype)
    elif isinstance(x, int) and b.dtype.kind in 'iu': a = a.astype(b.dtype)
    t = _np.result_type(a.dtype, b.dtype); t = 'int64' if t == 'bool' else t; return (*_np.broadcast_arrays(a.astype(t), b.astype(t)), one)
def gcd(x, y):
    a, b, one = _whole2(x, y); a, b = _np.abs(a), _np.abs(b)
    while bool((b != 0).any()): z = b == 0; a, b = _np.where(z, a, b), _np.where(z, 0, a % _np.where(z, 1, b))
    return _plain(a.astype(b.dtype), one)
def lcm(x, y): a, b, one = _whole2(x, y); g = _a(gcd(a, b)); return _plain(_np.abs(a // _np.where(g == 0, 1, g) * b), one)


# complex helpers
def real(x):
    a = _a(x)
    return _map(lambda v: v.real, a) if 'complex' in str(a.dtype) else a
def imag(x):
    a = _a(x)
    return _map(lambda v: v.imag, a) if 'complex' in str(a.dtype) else _np.zeros_like(_f(a))
def angle(z, deg=False):
    r = _map(lambda v: _math.atan2(complex(v).imag, complex(v).real), _a(z))
    return rad2deg(r) if deg else r
def iscomplex(x):
    a = _a(x)
    return _map(lambda v: complex(v).imag != 0, a, 'bool') if 'complex' in str(a.dtype) else _np.zeros(a.shape, 'bool')
def isreal(x): return ~iscomplex(x)
def isrealobj(x): return not _np.iscomplexobj(x)
def real_if_close(a, tol=100):
    a = _a(a)
    if 'complex' not in str(a.dtype):
        return a
    eps = 2.220446049250313e-16 * tol
    return real(a) if _b.all(abs(complex(v).imag) < eps for v in a.reshape(-1).tolist()) else a


# ── comparisons and bitwise ufuncs ───────────────────────────────────────────

def equal(x, y): return _a(x) == _a(y)
def not_equal(x, y): return _a(x) != _a(y)
def greater(x, y): return _a(x) > _a(y)
def greater_equal(x, y): return _a(x) >= _a(y)
def less(x, y): return _a(x) < _a(y)
def less_equal(x, y): return _a(x) <= _a(y)


def _int_dtype(*xs):
    return 'bool' if _b.all(str(_a(x).dtype) == 'bool' for x in xs) else 'int64'


def _bitop(op, x, y):
    a, b = _a(x), _a(y); one = isinstance(x, int) and isinstance(y, int)
    if a.dtype.kind not in 'iub' or b.dtype.kind not in 'iub': raise TypeError('bitwise functions take integers or booleans')
    if op in (_ar.SHL, _ar.SHR) and a.dtype.kind == b.dtype.kind == 'b': a = a.astype('int8'); b = b.astype('int8')
    r = _ar.binary(op, a if not isinstance(x, int) or one else x, b if not isinstance(y, int) or one else y); return _plain(r, one)
def bitwise_and(x, y): return _bitop(_ar.AND, x, y)
def bitwise_or(x, y): return _bitop(_ar.OR, x, y)
def bitwise_xor(x, y): return _bitop(_ar.XOR, x, y)
def invert(x):
    a = _a(x)
    return _np.logical_not(a) if str(a.dtype) == 'bool' else _ar.binary(_ar.XOR, a, _np.asarray(-1 if a.dtype.kind == 'i' else 2 ** (8 * a.dtype.itemsize) - 1, dtype=a.dtype))
bitwise_not = bitwise_invert = invert
def left_shift(x, y): return _bitop(_ar.SHL, x, y)
def right_shift(x, y): return _bitop(_ar.SHR, x, y)
bitwise_left_shift, bitwise_right_shift = left_shift, right_shift
def bitwise_count(x):
    """How many bits of |x| are 1"""
    a = _a(x); a = _np.abs(a) if a.dtype.kind == 'i' else a; b = _np.frombuffer(a.astype('uint8' if a.dtype.kind == 'b' else a.dtype).tobytes(), dtype='uint8').astype('int64'); b = b - ((b >> 1) & 0x55); b = (b & 0x33) + ((b >> 2) & 0x33); b = (b + (b >> 4)) & 0x0f
    r = b.reshape((*a.shape, -1)).sum(axis=-1); return int(r) if isinstance(x, int) else _a(r).astype('uint8')


# ── shape, joining and indexing ──────────────────────────────────────────────

def broadcast_arrays(*args):
    shp = _np.broadcast_shapes(*[_a(x).shape for x in args])
    return [_np.broadcast_to(_a(x), shp) for x in args]


def atleast_3d(*arys):
    out = []
    for x in arys:
        a = _a(x)
        a = a.reshape((1, 1, 1)) if a.ndim == 0 else a.reshape((1, a.shape[0], 1)) if a.ndim == 1 else \
            a.reshape(a.shape + (1,)) if a.ndim == 2 else a
        out.append(a)
    return out[0] if len(out) == 1 else out


def append(arr, values, axis=None):
    if axis is None:
        return _np.concatenate([_a(arr).reshape(-1), _a(values).reshape(-1)])
    return _np.concatenate([_a(arr), _a(values)], axis=axis)


def _norm_axis(axis, nd):
    return axis + nd if axis < 0 else axis


def delete(arr, obj, axis=None):
    a = _a(arr)
    if axis is None:
        a, axis = a.reshape(-1), 0
    axis = _norm_axis(axis, a.ndim)
    n = a.shape[axis]
    if isinstance(obj, slice):
        drop = set(range(n)[obj])
    else:
        drop = {int(i) % n for i in _a(obj).reshape(-1).tolist()}
    keep = [i for i in range(n) if i not in drop]
    return _np.take(a, _np.array(keep, dtype='int64'), axis=axis)


def insert(arr, obj, values, axis=None):
    a = _a(arr)
    if axis is None:
        a, axis = a.reshape(-1), 0
    axis = _norm_axis(axis, a.ndim)
    n = a.shape[axis]
    scalar_idx = isinstance(obj, (int, _np.integer)) or (_a(obj).ndim == 0)
    idx = [int(obj)] if scalar_idx else [int(i) for i in (range(n)[obj] if isinstance(obj, slice) else _a(obj).reshape(-1).tolist())]
    idx = [i + n if i < 0 else i for i in idx]
    v = _a(values)
    if v.dtype != a.dtype:
        v = v.astype(a.dtype)
    other = list(a.shape)
    if scalar_idx:
        other[axis] = v.shape[axis] if v.ndim == a.ndim else 1
        if v.ndim == a.ndim - 1 or v.ndim < a.ndim:
            v = _np.expand_dims(v, axis) if v.ndim == a.ndim - 1 else v
        v = _np.broadcast_to(v, tuple(other))
        vals = [_np.take(v, _np.array([j]), axis=axis) for j in range(v.shape[axis])]
        positions = [idx[0]] * len(vals)
    else:
        other[axis] = len(idx)
        v = _np.broadcast_to(v, tuple(other)) if v.ndim and v.shape[axis if v.ndim == a.ndim else 0] == len(idx) or v.ndim == 0 else v
        if v.ndim != a.ndim:
            v = _np.broadcast_to(v, tuple(other))
        vals = [_np.take(v, _np.array([j]), axis=axis) for j in range(len(idx))]
        positions = idx
    order = sorted(range(len(positions)), key=lambda j: (positions[j], j))
    parts, start = [], 0
    for j in order:
        p = positions[j]
        if p > start:
            parts.append(_np.take(a, _np.arange(start, p), axis=axis))
            start = p
        parts.append(vals[j])
    if start < n:
        parts.append(_np.take(a, _np.arange(start, n), axis=axis))
    return _np.concatenate(parts, axis=axis)


def block(arrays):
    def depth(x):
        return 1 + depth(x[0]) if isinstance(x, list) else 0
    def rec(x, d, D):
        if not isinstance(x, list):
            a = _a(x)
            return a.reshape((1,) * (D - a.ndim) + a.shape) if a.ndim < D else a
        parts = [rec(y, d + 1, D) for y in x]
        return _np.concatenate(parts, axis=-(D - d))
    D = depth(arrays)
    nd = _b.max([_a(y).ndim for y in _flatten(arrays)] + [D])
    return rec(arrays, 0, nd) if D else _a(arrays)


def _flatten(x):
    if isinstance(x, list):
        for y in x:
            yield from _flatten(y)
    else:
        yield x


def fliplr(m): return _np.flip(_a(m), axis=1)
def flipud(m): return _np.flip(_a(m), axis=0)


def rot90(m, k=1, axes=(0, 1)):
    a = _a(m)
    k %= 4
    ax0, ax1 = axes
    if k == 0:
        return a.copy()
    if k == 2:
        return _np.flip(_np.flip(a, ax0), ax1)
    perm = list(range(a.ndim))
    perm[ax0], perm[ax1] = perm[ax1], perm[ax0]
    return _np.transpose(_np.flip(a, ax1), perm) if k == 1 else _np.flip(_np.transpose(a, perm), ax1)


def hsplit(a, ind): a = _a(a); return _np.split(a, ind, axis=1 if a.ndim > 1 else 0)
def vsplit(a, ind): return _np.split(_a(a), ind, axis=0)
def dsplit(a, ind): return _np.split(_a(a), ind, axis=2)


def resize(a, new_shape):
    a = _a(a).reshape(-1)
    shp = (new_shape,) if isinstance(new_shape, int) else tuple(new_shape)
    n = _math.prod(shp)
    if a.size == 0 or n == 0:
        return _np.zeros(shp, dtype=a.dtype)
    reps = -(-n // a.size)
    return _np.tile(a, reps)[:n].reshape(shp)


def rollaxis(a, axis, start=0):
    a = _a(a); nd = a.ndim
    axis = _norm_axis(axis, nd); start = _norm_axis(start, nd + 1) if start < 0 else start
    if axis < start:
        start -= 1
    return _np.moveaxis(a, axis, start)


def unstack(x, axis=0):
    a = _a(x)
    return tuple(_np.take(a, i, axis=axis) for i in range(a.shape[axis]))


def diagonal(a, offset=0, axis1=0, axis2=1): return _a(a).diagonal(offset, axis1, axis2)


def diagflat(v, k=0):
    return _np.diag(_a(v).reshape(-1), k)


def diag_indices(n, ndim=2):
    i = _np.arange(n)
    return tuple(i for _ in range(ndim))


def diag_indices_from(arr): return diag_indices(_a(arr).shape[0], _a(arr).ndim)


def fill_diagonal(a, val, wrap=False):
    n = _b.min(a.shape)
    vals = _a(val).reshape(-1).tolist() if _a(val).ndim else [_a(val).item()]
    rows = a.shape[0] if wrap and a.ndim == 2 else n
    step = a.shape[1] + 1 if a.ndim == 2 else None
    if a.ndim == 2:
        flat_n = a.shape[0] * a.shape[1]
        limit = flat_n if wrap else a.shape[1] * a.shape[1] if a.shape[0] > a.shape[1] else flat_n
        f = a.reshape(-1)
        for j, p in enumerate(range(0, limit, step)):
            f[p] = vals[j % len(vals)]
        a[...] = f.reshape(a.shape)
    else:
        for j in range(n):
            a[(j,) * a.ndim] = vals[j % len(vals)]


def tri(N, M=None, k=0, dtype='float64'):
    M = N if M is None else M
    return (_np.arange(M)[None, :] <= _np.arange(N)[:, None] + k).astype(dtype)


def tril_indices(n, k=0, m=None):
    m = n if m is None else m
    r = [(i, j) for i in range(n) for j in range(m) if j <= i + k]
    return _np.array([p[0] for p in r], dtype='int64'), _np.array([p[1] for p in r], dtype='int64')


def triu_indices(n, k=0, m=None):
    m = n if m is None else m
    r = [(i, j) for i in range(n) for j in range(m) if j >= i + k]
    return _np.array([p[0] for p in r], dtype='int64'), _np.array([p[1] for p in r], dtype='int64')


def tril_indices_from(arr, k=0): a = _a(arr); return tril_indices(a.shape[-2], k, a.shape[-1])
def triu_indices_from(arr, k=0): a = _a(arr); return triu_indices(a.shape[-2], k, a.shape[-1])


def mask_indices(n, mask_func, k=0):
    m = mask_func(_np.ones((n, n), dtype='int64'), k)
    return _np.nonzero(m != 0)


def indices(dimensions, dtype='int64', sparse=False):
    dims = tuple(dimensions)
    if sparse:
        return tuple(_np.arange(d, dtype=dtype).reshape(tuple(d if i == j else 1 for j in range(len(dims))))
                     for i, d in enumerate(dims))
    grids = _np.meshgrid(*[_np.arange(d, dtype=dtype) for d in dims], indexing='ij')
    return _np.stack(grids) if dims else _np.zeros((0,), dtype=dtype)


def ix_(*args):
    out = []
    n = len(args)
    for i, x in enumerate(args):
        a = _a(x)
        if str(a.dtype) == 'bool':
            a = _np.nonzero(a)[0]
        out.append(a.reshape(tuple(-1 if j == i else 1 for j in range(n))))
    return tuple(out)


def unravel_index(indices, shape, order='C'):
    idx = _a(indices)
    flat = idx.reshape(-1).tolist() if idx.ndim else [idx.item()]
    shape = (shape,) if isinstance(shape, int) else tuple(shape)
    dims = shape if order == 'C' else shape[::-1]
    res = [[] for _ in dims]
    for v in flat:
        v = int(v)
        if v < 0 or v >= _math.prod(shape):
            raise ValueError(f'index {v} is out of bounds for array with size {_math.prod(shape)}')
        for j in range(len(dims) - 1, -1, -1):
            res[j].append(v % dims[j]); v //= dims[j]
    if order != 'C':
        res = res[::-1]
    return tuple(_np.array(r, dtype='int64').reshape(idx.shape) if idx.ndim else int(r[0]) for r in res)


def ravel_multi_index(multi_index, dims, mode='raise', order='C'):
    arrs = [_a(x) for x in multi_index]
    shp = arrs[0].shape
    lists = [a.reshape(-1).tolist() if a.ndim else [a.item()] for a in arrs]
    d = list(dims) if order == 'C' else list(dims)[::-1]
    out = []
    for coords in zip(*lists):
        c = list(coords) if order == 'C' else list(coords)[::-1]
        v = 0
        for ci, di in zip(c, d):
            ci = int(ci)
            if mode == 'wrap':
                ci %= di
            elif mode == 'clip':
                ci = _b.min(_b.max(ci, 0), di - 1)
            elif not 0 <= ci < di:
                raise ValueError('invalid entry in coordinates array')
            v = v * di + ci
        out.append(v)
    return _np.array(out, dtype='int64').reshape(shp) if arrs[0].ndim else out[0]


def choose(a, choices, mode='raise'):
    idx = _a(a)
    cs = [_a(c) for c in choices]
    shp = _np.broadcast_shapes(idx.shape, *[c.shape for c in cs])
    idx = _np.broadcast_to(idx, shp)
    cs = [_np.broadcast_to(c, shp) for c in cs]
    out = _np.zeros(shp, dtype=_np.result_type(*cs)) if cs else _np.zeros(shp)
    for j, c in enumerate(cs):
        k = idx == j if mode == 'raise' else (idx % len(cs) == j if mode == 'wrap' else _np.clip(idx, 0, len(cs) - 1) == j)
        out = _np.where(k, c, out)
    return out


def compress(condition, a, axis=None):
    a = _a(a)
    cond = _a(condition).astype('bool').reshape(-1)
    if axis is None:
        a, axis = a.reshape(-1), 0
    keep = [i for i, c in enumerate(cond.tolist()) if c and i < a.shape[axis]]
    return _np.take(a, _np.array(keep, dtype='int64'), axis=axis)


def extract(condition, arr):
    return _a(arr).reshape(-1)[_np.nonzero(_a(condition).reshape(-1))[0]]


def place(arr, mask, vals):
    flat = arr.reshape(-1)
    v = _a(vals).reshape(-1).tolist()
    m = _a(mask).reshape(-1).tolist()
    j = 0
    for i, c in enumerate(m):
        if c:
            flat[i] = v[j % len(v)]; j += 1
    arr[...] = flat.reshape(arr.shape)


def put(a, ind, v, mode='raise'):
    flat = a.reshape(-1)
    n = flat.shape[0]
    ii = _a(ind).reshape(-1).tolist()
    vv = _a(v).reshape(-1).tolist()
    for j, i in enumerate(ii):
        i = int(i)
        i = i % n if mode == 'wrap' else (_b.min(_b.max(i, 0), n - 1) if mode == 'clip' else i)
        flat[i] = vv[j % len(vv)]
    a[...] = flat.reshape(a.shape)


def putmask(a, mask, values):
    flat = a.reshape(-1)
    v = _a(values).reshape(-1).tolist()
    for i, c in enumerate(_np.broadcast_to(_a(mask), a.shape).reshape(-1).tolist()):
        if c:
            flat[i] = v[i % len(v)]
    a[...] = flat.reshape(a.shape)


def copyto(dst, src, casting='same_kind', where=True):
    s = _np.broadcast_to(_a(src), dst.shape).astype(dst.dtype)
    dst[...] = s if where is True else _np.where(_a(where), s, dst)


def select(condlist, choicelist, default=0):
    out = None
    for c, v in zip(reversed(list(condlist)), reversed(list(choicelist))):
        base = _np.broadcast_to(_a(default), _a(c).shape) if out is None else out
        out = _np.where(_a(c), v, base)
    return out if out is not None else _a(default)


def piecewise(x, condlist, funclist, *args, **kw):
    x = _a(x)
    condlist = [_a(c) for c in (condlist if isinstance(condlist, (list, tuple)) else [condlist])]
    if len(funclist) == len(condlist) + 1:
        rest = ~_np.any(_np.stack(condlist), axis=0) if condlist else _np.ones(x.shape, 'bool')
        condlist = condlist + [rest]
    out = _np.zeros(x.shape, dtype=x.dtype if x.dtype.kind == 'f' else 'float64')
    for c, f in zip(condlist, funclist):
        if callable(f):
            vals = _np.zeros(x.shape) if not c.any() else f(x, *args, **kw)
            out = _np.where(c, vals, out)
        else:
            out = _np.where(c, f, out)
    return out


def trim_zeros(filt, trim='fb'):
    a = _a(filt)
    vals = a.tolist()
    lo, hi = 0, len(vals)
    if 'f' in trim.lower():
        while lo < hi and vals[lo] == 0:
            lo += 1
    if 'b' in trim.lower():
        while hi > lo and vals[hi - 1] == 0:
            hi -= 1
    return a[lo:hi]


def ediff1d(ary, to_end=None, to_begin=None):
    a = _a(ary).reshape(-1)
    d = a[1:] - a[:-1]
    parts = ([_a(to_begin).reshape(-1)] if to_begin is not None else []) + [d] + \
            ([_a(to_end).reshape(-1)] if to_end is not None else [])
    return _np.concatenate(parts) if len(parts) > 1 else d


def kron(a, b):
    a, b = _a(a), _a(b)
    nd = _b.max(a.ndim, b.ndim)
    a = a.reshape((1,) * (nd - a.ndim) + a.shape); b = b.reshape((1,) * (nd - b.ndim) + b.shape)
    out = a.reshape(tuple(x for s in a.shape for x in (s, 1))) * b.reshape(tuple(x for s in b.shape for x in (1, s)))
    return out.reshape(tuple(s * t for s, t in zip(a.shape, b.shape)))


def tensordot(a, b, axes=2):
    a, b = _a(a), _a(b)
    if isinstance(axes, int):
        ax_a, ax_b = list(range(a.ndim - axes, a.ndim)), list(range(axes))
    else:
        ax_a, ax_b = axes
        ax_a = [ax_a] if isinstance(ax_a, int) else list(ax_a)
        ax_b = [ax_b] if isinstance(ax_b, int) else list(ax_b)
    ax_a = [_norm_axis(x, a.ndim) for x in ax_a]; ax_b = [_norm_axis(x, b.ndim) for x in ax_b]
    free_a = [i for i in range(a.ndim) if i not in ax_a]; free_b = [i for i in range(b.ndim) if i not in ax_b]
    k = _math.prod(a.shape[i] for i in ax_a)
    A = _np.transpose(a, free_a + ax_a).reshape((-1, k))
    B = _np.transpose(b, ax_b + free_b).reshape((k, -1))
    return (A @ B).reshape(tuple(a.shape[i] for i in free_a) + tuple(b.shape[i] for i in free_b))


def inner(a, b):
    a, b = _a(a), _a(b)
    if a.ndim == 0 or b.ndim == 0:
        return a * b
    return tensordot(a, b, axes=([-1], [-1]))


def vdot(a, b):
    a, b = _a(a).reshape(-1), _a(b).reshape(-1)
    if 'complex' in str(a.dtype):
        a = a.conj()
    r = (a * b).sum()
    return r.item() if hasattr(r, 'item') else r


def cross(a, b, axisa=-1, axisb=-1, axisc=-1, axis=None):
    if axis is not None:
        axisa = axisb = axisc = axis
    a = _np.moveaxis(_f(a), axisa, -1); b = _np.moveaxis(_f(b), axisb, -1)
    if a.shape[-1] == 2:
        a = _np.concatenate([a, _np.zeros(a.shape[:-1] + (1,))], axis=-1)
        if b.shape[-1] == 2:
            b = _np.concatenate([b, _np.zeros(b.shape[:-1] + (1,))], axis=-1)
            return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
    if b.shape[-1] == 2:
        b = _np.concatenate([b, _np.zeros(b.shape[:-1] + (1,))], axis=-1)
    a0, a1, a2 = a[..., 0], a[..., 1], a[..., 2]
    b0, b1, b2 = b[..., 0], b[..., 1], b[..., 2]
    c = _np.stack([a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0], axis=-1)
    return _np.moveaxis(c, -1, axisc)


def vecdot(x1, x2, axis=-1):
    x1 = _a(x1)
    if 'complex' in str(x1.dtype):
        x1 = x1.conj()
    return (x1 * _a(x2)).sum(axis=axis)


def matvec(x1, x2): return (_a(x1) @ _a(x2)[..., None])[..., 0]
def vecmat(x1, x2): return (_a(x1)[..., None, :] @ _a(x2))[..., 0, :]


def require(a, dtype=None, requirements=None):
    a = _a(a)
    return a.astype(dtype) if dtype is not None else a


def asfortranarray(a, dtype=None): return _a(a).astype(dtype) if dtype else _a(a).copy()
def asarray_chkfinite(a, dtype=None):
    a = _a(a) if dtype is None else _a(a).astype(dtype)
    if not _np.isfinite(a).all():
        raise ValueError('array must not contain infs or NaNs')
    return a


def array_equiv(a1, a2):
    try:
        x, y = broadcast_arrays(a1, a2)
    except Exception:
        return False
    return bool((x == y).all())


def ptp(a, axis=None, keepdims=False):
    a = _a(a)
    if axis is None:
        return a.max() - a.min()
    return _np.max(a, axis=axis, keepdims=keepdims) - _np.min(a, axis=axis, keepdims=keepdims)


# ── nan-aware reductions ─────────────────────────────────────────────────────

def _nan_fill(a, v):
    a = _f(a)
    return _np.where(_np.isnan(a), v, a)


def nanargmax(a, axis=None):
    a = _f(a)
    if _np.isnan(a).all(axis=axis).any() if axis is not None else _np.isnan(a).all():
        raise ValueError('All-NaN slice encountered')
    return _np.argmax(_nan_fill(a, -_np.inf), axis=axis)


def nanargmin(a, axis=None):
    a = _f(a)
    if _np.isnan(a).all(axis=axis).any() if axis is not None else _np.isnan(a).all():
        raise ValueError('All-NaN slice encountered')
    return _np.argmin(_nan_fill(a, _np.inf), axis=axis)


def nancumsum(a, axis=None): return _np.cumsum(_nan_fill(a, 0.0), axis=axis)
def nancumprod(a, axis=None): return _np.cumprod(_nan_fill(a, 1.0), axis=axis)
def cumulative_sum(x, axis=None, dtype=None, include_initial=False):
    a = _a(x)
    if axis is None:
        a, axis = a.reshape(-1), 0
    c = _np.cumsum(a, axis=axis)
    if include_initial:
        z = _np.zeros_like(_np.take(c, _np.array([0]), axis=axis))
        c = _np.concatenate([z, c], axis=axis)
    return c.astype(dtype) if dtype else c


def cumulative_prod(x, axis=None, dtype=None, include_initial=False):
    a = _a(x)
    if axis is None:
        a, axis = a.reshape(-1), 0
    c = _np.cumprod(a, axis=axis)
    if include_initial:
        o = _np.ones_like(_np.take(c, _np.array([0]), axis=axis))
        c = _np.concatenate([o, c], axis=axis)
    return c.astype(dtype) if dtype else c


# ── numerical helpers ────────────────────────────────────────────────────────

def interp(x, xp, fp, left=None, right=None, period=None):
    xq = _f(x); xp = _f(xp).reshape(-1); fp = _a(fp).reshape(-1)
    if period is not None:
        period = abs(period)
        xq = _np.mod(xq, period); xp = _np.mod(xp, period)
        o = _np.argsort(xp); xp = xp[o]; fp = fp[o]
        xp = _np.concatenate([xp[-1:] - period, xp, xp[:1] + period])
        fp = _np.concatenate([fp[-1:], fp, fp[:1]])
    scalar = xq.ndim == 0
    xs = [xq.item()] if scalar else xq.reshape(-1).tolist()
    X, Y = xp.tolist(), fp.tolist()
    lo_v = Y[0] if left is None else left
    hi_v = Y[-1] if right is None else right
    import bisect
    out = []
    for v in xs:
        if v != v:
            out.append(float('nan'))
        elif v < X[0]:
            out.append(lo_v)
        elif v > X[-1]:
            out.append(hi_v)
        else:
            j = bisect.bisect_right(X, v) - 1
            if j >= len(X) - 1:
                out.append(Y[-1])
            else:
                x0, x1 = X[j], X[j + 1]
                t = (v - x0) / (x1 - x0) if x1 != x0 else 0.0
                out.append(Y[j] + t * (Y[j + 1] - Y[j]))
    dt = 'complex128' if 'complex' in str(fp.dtype) else 'float64'
    return out[0] if scalar else _np.array(out, dtype=dt).reshape(xq.shape)


def gradient(f, *varargs, axis=None, edge_order=1):
    f = _f(f)
    axes = list(range(f.ndim)) if axis is None else ([axis] if isinstance(axis, int) else list(axis))
    if not varargs:
        spacings = [1.0] * len(axes)
    elif len(varargs) == 1 and len(axes) > 1:
        spacings = list(varargs) * len(axes)
    else:
        spacings = list(varargs)
    outs = []
    for ax, h in zip(axes, spacings):
        ax = _norm_axis(ax, f.ndim)
        n = f.shape[ax]
        if n < edge_order + 1:
            raise ValueError('Shape of array too small to calculate a numerical gradient')
        g = _np.moveaxis(f, ax, 0)
        if _np.isscalar(h) or _a(h).ndim == 0:
            h = float(h)
            mid = (g[2:] - g[:-2]) / (2 * h)
            if edge_order == 1:
                first = (g[1:2] - g[0:1]) / h; last = (g[-1:] - g[-2:-1]) / h
            else:
                first = (-3 * g[0:1] + 4 * g[1:2] - g[2:3]) / (2 * h)
                last = (3 * g[-1:] - 4 * g[-2:-1] + g[-3:-2]) / (2 * h)
        else:
            xs = _f(h).reshape(-1)
            dx = xs[1:] - xs[:-1]
            shp = (-1,) + (1,) * (g.ndim - 1)
            d1, d2 = dx[:-1].reshape(shp), dx[1:].reshape(shp)
            mid = (-(d2 / (d1 * (d1 + d2))) * g[:-2] + ((d2 - d1) / (d1 * d2)) * g[1:-1] + (d1 / (d2 * (d1 + d2))) * g[2:])
            first = (g[1:2] - g[0:1]) / float(dx[0]); last = (g[-1:] - g[-2:-1]) / float(dx[-1])
        out = _np.concatenate([first, mid, last], axis=0) if n > 2 else _np.concatenate([first, last], axis=0)
        outs.append(_np.moveaxis(out, 0, ax))
    return outs[0] if len(outs) == 1 else outs


def trapezoid(y, x=None, dx=1.0, axis=-1):
    y = _f(y)
    y = _np.moveaxis(y, axis, -1)
    if x is None:
        s = (y[..., 1:] + y[..., :-1]).sum(axis=-1) * (dx / 2.0)
    else:
        x = _f(x)
        d = x[..., 1:] - x[..., :-1] if x.ndim > 1 else (x[1:] - x[:-1])
        s = ((y[..., 1:] + y[..., :-1]) * d).sum(axis=-1) / 2.0
    return s.item() if getattr(s, 'ndim', 0) == 0 else s


def convolve(a, v, mode='full'):
    a, v = _a(a).reshape(-1), _a(v).reshape(-1)
    if a.shape[0] < v.shape[0]:
        a, v = v, a
    n, m = a.shape[0], v.shape[0]
    full = _np.zeros(n + m - 1, dtype=_np.result_type(a, v) if True else 'float64')
    A, V = a.tolist(), v.tolist()
    out = [0] * (n + m - 1)
    for j, vv in enumerate(V):
        if vv:
            for i, aa in enumerate(A):
                out[i + j] += aa * vv
    full = _np.array(out, dtype=str(full.dtype))
    if mode == 'full':
        return full
    if mode == 'same':
        s = (m - 1) // 2
        return full[s:s + n]
    if mode == 'valid':
        return full[m - 1:n]
    raise ValueError(f"mode must be 'full', 'same' or 'valid', not {mode!r}")


def correlate(a, v, mode='valid'):
    v = _a(v).reshape(-1)
    if 'complex' in str(v.dtype):
        v = v.conj()
    a = _a(a).reshape(-1)
    if a.shape[0] < v.shape[0]:
        return _np.flip(correlate(v, a, mode), 0).conj() if 'complex' in str(a.dtype) else _np.flip(correlate(v, a, mode), 0)
    return convolve(a, _np.flip(v, 0), mode)


def histogram_bin_edges(a, bins=10, range=None, weights=None):
    a = _f(a).reshape(-1)
    if not isinstance(bins, int):
        return _f(bins)
    lo, hi = (float(a.min()), float(a.max())) if range is None else range
    if lo == hi:
        lo, hi = lo - 0.5, hi + 0.5
    return _np.linspace(lo, hi, bins + 1)


def histogramdd(sample, bins=10, range=None, density=False, weights=None):
    s = _f(sample)
    if s.ndim == 1:
        s = s.reshape((-1, 1))
    N, D = s.shape
    bins_l = bins if isinstance(bins, (list, tuple)) else [bins] * D
    ranges = range if range is not None else [None] * D
    edges = [histogram_bin_edges(s[:, d], bins_l[d], ranges[d]) for d in _b.range(D)]
    E = [e.tolist() for e in edges]
    shape = tuple(len(e) - 1 for e in E)
    H = [0.0] * _math.prod(shape)
    w = _a(weights).reshape(-1).tolist() if weights is not None else None
    import bisect
    rows = s.tolist()
    for r, row in enumerate(rows):
        idx = 0
        ok = True
        for d, v in enumerate(row):
            e = E[d]
            if v < e[0] or v > e[-1] or v != v:
                ok = False; break
            j = _b.min(bisect.bisect_right(e, v) - 1, len(e) - 2)
            idx = idx * shape[d] + j
        if ok:
            H[idx] += w[r] if w else 1.0
    H = _np.array(H).reshape(shape)
    if density:
        vol = _np.ones(shape)
        for d in _b.range(D):
            wd = (edges[d][1:] - edges[d][:-1]).reshape(tuple(-1 if i == d else 1 for i in _b.range(D)))
            vol = vol * wd
        H = H / H.sum() / vol
    return H, edges


def histogram2d(x, y, bins=10, range=None, density=False, weights=None):
    if isinstance(bins, int) or (not isinstance(bins, (list, tuple))):
        bins = [bins, bins]
    H, (ex, ey) = histogramdd(_np.stack([_f(x).reshape(-1), _f(y).reshape(-1)], axis=1), bins, range, density, weights)
    return H, ex, ey


def logspace(start, stop, num=50, endpoint=True, base=10.0, dtype=None, axis=0):
    b = _f(base); a, c = _np.broadcast_arrays(_f(start), _f(stop)); a, c = _np.broadcast_arrays(a, _np.broadcast_to(c, _np.broadcast_shapes(c.shape, b.shape))); y = _np.linspace(a, c, num, endpoint=endpoint) if a.ndim else _np.linspace(float(a), float(c), num, endpoint=endpoint)
    r = _np.power(b if b.ndim else float(b), y); r = r if axis == 0 else _np.moveaxis(r, 0, axis); return r if dtype is None else r.astype(dtype)


def geomspace(start, stop, num=50, endpoint=True, dtype=None, axis=0):
    """Numbers with the same ratio from one to the next; the two ends are exact"""
    a, c = _np.broadcast_arrays(_f(start), _f(stop))
    if bool(((a == 0) | (c == 0)).any()): raise ValueError('Geometric sequence cannot include zero')
    if bool((_np.sign(a) != _np.sign(c)).any()): raise ValueError('Geometric sequence between numbers of different sign needs complex numbers')
    n = _math.prod((num,)); k = _np.arange(n).astype('float64').reshape((n,) + (1,) * a.ndim) / _b.max(n - 1 if endpoint else n, 1); r = _np.sign(a) * _np.exp(_np.log(_np.abs(a)) * (1 - k) + _np.log(_np.abs(c)) * k)
    if n: r[0] = a
    if n > 1 and endpoint: r[-1] = c
    r = r if axis == 0 else _np.moveaxis(r, 0, axis); return r if dtype is None else r.astype(dtype)


def fromfunction(function, shape, dtype='float64', **kw):
    idx = indices(shape, dtype=dtype)
    return function(*[idx[i] for i in _b.range(len(shape))], **kw)


def fromiter(iterable, dtype='float64', count=-1):
    vals = list(_it.islice(iterable, count)) if count >= 0 else list(iterable)
    return _np.array(vals, dtype=dtype)


def fromstring(string, dtype='float64', count=-1, sep=' '):
    if not sep:
        return _np.frombuffer(string.encode() if isinstance(string, str) else string, dtype=dtype, count=count)
    parts = [p for p in string.replace('\n', sep).split(sep) if p.strip()]
    if count >= 0:
        parts = parts[:count]
    return _np.array([float(p) for p in parts], dtype=dtype)


# ── set routines ─────────────────────────────────────────────────────────────

def unique_values(x): return _np.unique(x)


def unique_counts(x):
    v, c = _np.unique(x, return_counts=True)
    return _UniqueCounts(v, c)


def unique_inverse(x):
    v, inv = _np.unique(x, return_inverse=True)
    return _UniqueInverse(v, inv.reshape(_a(x).shape))


def unique_all(x):
    v, i, inv, c = _np.unique(x, return_index=True, return_inverse=True, return_counts=True)
    return _UniqueAll(v, i, inv.reshape(_a(x).shape), c)


from collections import namedtuple as _nt
_UniqueCounts = _nt('UniqueCountsResult', 'values counts')
_UniqueInverse = _nt('UniqueInverseResult', 'values inverse_indices')
_UniqueAll = _nt('UniqueAllResult', 'values indices inverse_indices counts')


def setxor1d(ar1, ar2, assume_unique=False):
    a, b = _np.unique(ar1), _np.unique(ar2)
    return _np.setdiff1d(_np.union1d(a, b), _np.intersect1d(a, b))


def sort_complex(a):
    vals = sorted((complex(v) for v in _a(a).reshape(-1).tolist()), key=lambda z: (z.real, z.imag))
    return _np.array(vals, dtype='complex128')


def packbits(a, axis=None, bitorder='big'):
    a = _a(a)
    if axis is None:
        a, axis = a.reshape(-1), 0
    a = _np.moveaxis(a, axis, -1)
    n = a.shape[-1]
    rows = a.reshape((-1, n)).tolist()
    out = []
    for r in rows:
        bits = [1 if v else 0 for v in r] + [0] * (-n % 8)
        packed = []
        for i in _b.range(0, len(bits), 8):
            chunk = bits[i:i + 8]
            if bitorder == 'little':
                chunk = chunk[::-1]
            v = 0
            for bt in chunk:
                v = (v << 1) | bt
            packed.append(v)
        out.append(packed)
    res = _np.array(out, dtype='uint8').reshape(a.shape[:-1] + (len(out[0]) if out else 0,))
    return _np.moveaxis(res, -1, axis)


def unpackbits(a, axis=None, count=None, bitorder='big'):
    a = _a(a)
    if axis is None:
        a, axis = a.reshape(-1), 0
    a = _np.moveaxis(a, axis, -1)
    rows = a.reshape((-1, a.shape[-1])).tolist()
    out = []
    for r in rows:
        bits = []
        for v in r:
            b = [(int(v) >> (7 - i)) & 1 for i in _b.range(8)]
            bits.extend(b[::-1] if bitorder == 'little' else b)
        if count is not None:
            bits = bits[:count] if count >= 0 else bits[:count]
        out.append(bits)
    res = _np.array(out, dtype='uint8').reshape(a.shape[:-1] + (len(out[0]) if out else 0,))
    return _np.moveaxis(res, -1, axis)


def unwrap(p, discont=None, axis=-1, period=2 * _math.pi):
    p = _f(p)
    p = _np.moveaxis(p, axis, -1)
    d = p[..., 1:] - p[..., :-1]
    half = period / 2
    discont = half if discont is None else _b.max(discont, half)
    dd = _np.mod(d + half, period) - half
    dd = _np.where((dd == -half) & (d > 0), half, dd)
    corr = _np.where(_np.abs(d) < discont, 0.0, dd - d)
    out = _np.concatenate([p[..., :1], p[..., 1:] + _np.cumsum(corr, axis=-1)], axis=-1)
    return _np.moveaxis(out, -1, axis)


# ── polynomials ──────────────────────────────────────────────────────────────

def vander(x, N=None, increasing=False):
    x = _a(x).reshape(-1)
    N = x.shape[0] if N is None else N
    pw = _np.arange(N) if increasing else _np.arange(N - 1, -1, -1)
    if x.dtype.kind in 'iub': return _np.power(x.astype('int64')[:, None], pw[None, :])
    return _np.power(_f(x)[:, None], pw[None, :].astype('float64'))


def polyval(p, x):
    c = [complex(v) if 'complex' in str(_a(p).dtype) else float(v) for v in _a(p).reshape(-1).tolist()]
    x = _a(x)
    y = _np.zeros_like(_f(x)) if x.ndim else 0.0
    for v in c:
        y = y * x + v
    return y


def polyadd(a1, a2):
    a, b = _a(a1).reshape(-1), _a(a2).reshape(-1)
    n = _b.max(a.shape[0], b.shape[0])
    a = _np.concatenate([_np.zeros(n - a.shape[0]), _f(a)]); b = _np.concatenate([_np.zeros(n - b.shape[0]), _f(b)])
    return a + b


def polysub(a1, a2): return polyadd(a1, -_f(a2))


def polymul(a1, a2): return convolve(_f(a1), _f(a2))


def polyder(p, m=1):
    c = _f(p).reshape(-1)
    for _ in _b.range(m):
        n = c.shape[0] - 1
        if n <= 0:
            return _np.array([0.0])
        c = c[:-1] * _np.arange(n, 0, -1).astype('float64')
    return c


def polyint(p, m=1, k=None):
    c = _f(p).reshape(-1)
    ks = [0.0] * m if k is None else (list(k) if isinstance(k, (list, tuple)) else [k] * m)
    for i in _b.range(m):
        n = c.shape[0]
        c = _np.concatenate([c / _np.arange(n, 0, -1).astype('float64'), _np.array([float(ks[i])])])
    return c


def polydiv(u, v):
    u = _f(u).reshape(-1).tolist(); v = _f(v).reshape(-1).tolist()
    while v and v[0] == 0:
        v = v[1:]
    if not v:
        raise ZeroDivisionError('polynomial division by zero')
    q = [0.0] * _b.max(len(u) - len(v) + 1, 1)
    r = list(u)
    for i in _b.range(len(u) - len(v) + 1):
        c = r[i] / v[0]
        q[i] = c
        for j, vv in enumerate(v):
            r[i + j] -= c * vv
    rem = r[len(u) - len(v) + 1:] if len(u) >= len(v) else r
    while len(rem) > 1 and abs(rem[0]) < 1e-14:
        rem = rem[1:]
    return _np.array(q), _np.array(rem if rem else [0.0])


def polyfit(x, y, deg, rcond=None, full=False, w=None, cov=False):
    x = _f(x).reshape(-1); y = _f(y)
    A = vander(x, deg + 1)
    if w is not None:
        ww = _f(w).reshape(-1)
        A = A * ww[:, None]
        y = y * (ww if y.ndim == 1 else ww[:, None])
    size = _np.sqrt((A * A).sum(axis=0)); size = _np.where(size == 0, 1.0, size); rcond = len(x) * 2.220446049250313e-16 if rcond is None else rcond         # columns of equal length: far more digits for high degrees
    coef, res, rank, sv = _np.linalg.lstsq(A / size, y, rcond=rcond); coef = coef / (size if coef.ndim == 1 else size[:, None])
    if full: return coef, res, rank, sv, rcond
    if cov:
        V = _np.linalg.inv((A / size).T @ (A / size)) / (size[:, None] * size[None, :]); f = 1.0
        if cov != 'unscaled':
            if len(x) <= deg + 1: raise ValueError('the number of data points must exceed order to scale the covariance matrix')
            f = res / (len(x) - deg - 1)
        return coef, V * f if y.ndim == 1 or cov == 'unscaled' else V[:, :, None] * f
    return coef


def roots(p):
    c = [float(v) for v in _f(p).reshape(-1).tolist()]
    while c and c[0] == 0:
        c = c[1:]
    nz = 0
    while c and c[-1] == 0:
        c = c[:-1]; nz += 1
    n = len(c) - 1
    if n < 1:
        return _np.array([0.0] * nz) if nz else _np.array([])
    # eigenvalues of the companion matrix, with x scaled so that the coefficients are of like size
    t = abs(c[-1] / c[0]) ** (1.0 / n)
    t = 2.0 ** round(_math.log2(t)) if 0 < t < float('inf') else 1.0
    a = [v / c[0] / t ** k for k, v in enumerate(c)]
    m = _np.eye(n, k=-1)
    m[0] = _np.array([-v for v in a[1:]])
    rts = [complex(v) * t for v in _np.linalg.eigvals(m).tolist()] + [0j] * nz
    if _b.all(r.imag == 0 for r in rts):
        return _np.array(sorted((r.real for r in rts), reverse=True))
    return _np.array(sorted(rts, key=lambda z: (-z.real, -z.imag)), dtype='complex128')


def poly(seq_of_zeros):
    z = _a(seq_of_zeros)
    if z.ndim == 2 and z.shape[0] == z.shape[1] and z.shape[0] > 0:
        z = _np.linalg.eigvals(z)
    c = _np.array([1.0], dtype='complex128' if 'complex' in str(z.dtype) else 'float64')
    for r in z.reshape(-1).tolist():
        c = convolve(c, _np.array([1.0, -r], dtype=str(c.dtype)))
    return real_if_close(c)


class poly1d:
    """A one-dimensional polynomial: p(x), arithmetic, roots, derivatives and integrals."""

    def __init__(self, c_or_r, r=False, variable=None):
        if isinstance(c_or_r, poly1d):
            c = c_or_r.coeffs
        else:
            c = poly(c_or_r) if r else _f(c_or_r).reshape(-1)
        vals = c.tolist()
        while len(vals) > 1 and vals[0] == 0:
            vals = vals[1:]
        self.coeffs = _np.array(vals if vals else [0.0])
        self.variable = variable or 'x'

    c = coef = coefficients = property(lambda self: self.coeffs)
    order = property(lambda self: self.coeffs.shape[0] - 1)
    roots = r = property(lambda self: roots(self.coeffs))

    def __call__(self, x): return polyval(self.coeffs, x)
    def __add__(self, o): return poly1d(polyadd(self.coeffs, poly1d(o).coeffs if not _np.isscalar(o) else [o]))
    __radd__ = __add__
    def __sub__(self, o): return poly1d(polysub(self.coeffs, poly1d(o).coeffs if not _np.isscalar(o) else [o]))
    def __mul__(self, o): return poly1d(self.coeffs * o) if _np.isscalar(o) else poly1d(polymul(self.coeffs, poly1d(o).coeffs))
    __rmul__ = __mul__
    def __neg__(self): return poly1d(-self.coeffs)
    def __pow__(self, n):
        out = poly1d([1.0])
        for _ in _b.range(int(n)):
            out = out * self
        return out
    def __truediv__(self, o):
        if _np.isscalar(o):
            return poly1d(self.coeffs / o)
        return tuple(poly1d(c) for c in polydiv(self.coeffs, poly1d(o).coeffs))
    def __eq__(self, o): return isinstance(o, poly1d) and self.coeffs.tolist() == o.coeffs.tolist()
    def __len__(self): return self.order
    def __getitem__(self, k): return self.coeffs.tolist()[::-1][k] if k <= self.order else 0
    def deriv(self, m=1): return poly1d(polyder(self.coeffs, m))
    def integ(self, m=1, k=0): return poly1d(polyint(self.coeffs, m, k))
    def __repr__(self): return f'poly1d({self.coeffs.tolist()})'


# ── window functions ─────────────────────────────────────────────────────────

def _win(M, fn):
    if M < 1:
        return _np.array([])
    if M == 1:
        return _np.ones(1)
    return _np.array([fn(n, M) for n in _b.range(M)])


def bartlett(M): return _win(M, lambda n, M: 1 - abs(2 * n / (M - 1) - 1))
def blackman(M): return _win(M, lambda n, M: 0.42 - 0.5 * _math.cos(2 * _math.pi * n / (M - 1)) + 0.08 * _math.cos(4 * _math.pi * n / (M - 1)))
def hamming(M): return _win(M, lambda n, M: 0.54 - 0.46 * _math.cos(2 * _math.pi * n / (M - 1)))
def hanning(M): return _win(M, lambda n, M: 0.5 - 0.5 * _math.cos(2 * _math.pi * n / (M - 1)))


def kaiser(M, beta):
    if M == 1:
        return _np.ones(1)
    n = _np.arange(M).astype('float64')
    alpha = (M - 1) / 2.0
    return i0(beta * _np.sqrt(1 - ((n - alpha) / alpha) ** 2)) / float(i0(_np.array([float(beta)]))[0])


# ── misc ─────────────────────────────────────────────────────────────────────

def iterable(y):
    try:
        iter(y)
    except TypeError:
        return False
    return True


class ndindex:
    """Iterate over every index of an array of the given shape (C order)."""
    def __init__(self, *shape):
        self.shape = tuple(shape[0]) if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else tuple(shape)

    def __iter__(self):
        return iter(_it.product(*[_b.range(s) for s in self.shape]))


def apply_over_axes(func, a, axes):
    val = _a(a)
    for ax in ([axes] if isinstance(axes, int) else axes):
        res = func(val, ax)
        val = res if _a(res).ndim == val.ndim else _np.expand_dims(res, ax)
    return val


def frompyfunc(func, nin, nout):
    def f(*args):
        arrs = broadcast_arrays(*[_a(x) for x in args])
        shp = arrs[0].shape
        cols = [x.reshape(-1).tolist() for x in arrs] if shp else [[x.item()] for x in arrs]
        res = [func(*vals) for vals in zip(*cols)]
        if nout == 1:
            return _np.array(res, dtype='object').reshape(shp) if shp else res[0]
        return tuple(_np.array([r[i] for r in res], dtype='object').reshape(shp) for i in _b.range(nout))
    return f


def promote_types(t1, t2): return _np.result_type(_np.dtype(t1), _np.dtype(t2))
def common_type(*arrays):
    return _np.float64 if not _b.any('complex' in str(_a(x).dtype) for x in arrays) else _np.complex128
def min_scalar_type(a):
    v = _a(a).item() if _a(a).ndim == 0 else None
    if isinstance(v, bool):
        return _np.dtype('bool')
    if isinstance(v, int):
        for t, lo, hi in (('uint8', 0, 255), ('int8', -128, 127), ('uint16', 0, 65535), ('int16', -32768, 32767),
                          ('uint32', 0, 2 ** 32 - 1), ('int32', -2 ** 31, 2 ** 31 - 1)):
            if lo <= v <= hi:
                return _np.dtype(t)
        return _np.dtype('int64' if v < 0 else 'uint64')
    return _np.dtype('float16') if isinstance(v, float) else _a(a).dtype


def isdtype(dtype, kind):
    name = str(_np.dtype(dtype))
    kinds = kind if isinstance(kind, tuple) else (kind,)
    for k in kinds:
        if isinstance(k, str):
            if k == 'bool' and name == 'bool': return True
            if k == 'signed integer' and name.startswith('int'): return True
            if k == 'unsigned integer' and name.startswith('uint'): return True
            if k == 'integral' and ('int' in name): return True
            if k == 'real floating' and name.startswith('float'): return True
            if k == 'complex floating' and name.startswith('complex'): return True
            if k == 'numeric' and name != 'bool': return True
        elif str(_np.dtype(k)) == name:
            return True
    return False


def typename(char):
    return {'b': 'signed char', 'B': 'unsigned char', 'h': 'short', 'H': 'unsigned short', 'i': 'integer', 'I': 'unsigned integer',
            'l': 'long integer', 'L': 'unsigned long integer', 'q': 'long long integer', 'Q': 'unsigned long long integer',
            'f': 'single precision', 'd': 'double precision', 'g': 'long precision', 'F': 'complex single precision',
            'D': 'complex double precision', '?': 'bool', 'O': 'object'}.get(char, char)


def may_share_memory(a, b, max_work=None): return a is b
def shares_memory(a, b, max_work=None): return a is b


def base_repr(number, base=2, padding=0):
    digits = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'
    n = abs(int(number)); s = ''
    while n:
        s = digits[n % base] + s; n //= base
    s = '0' * padding + (s or '0' if not padding else s)
    return ('-' if number < 0 else '') + (s if s else '0')


def binary_repr(num, width=None):
    num = int(num)
    if num >= 0:
        s = bin(num)[2:]
        return s.zfill(width) if width else s
    if width is None:
        return '-' + bin(-num)[2:]
    return bin((1 << width) + num)[2:].zfill(width)


_PRINT = {'precision': 8, 'threshold': 1000, 'edgeitems': 3, 'linewidth': 75, 'suppress': False, 'nanstr': 'nan',
          'infstr': 'inf', 'sign': '-', 'floatmode': 'maxprec', 'legacy': False}


def get_printoptions(): return dict(_PRINT)


def set_printoptions(**kw):
    for k, v in kw.items():
        if v is not None:
            _PRINT[k] = v


class printoptions:
    def __init__(self, **kw): self.kw = kw
    def __enter__(self): self.old = get_printoptions(); set_printoptions(**self.kw); return get_printoptions()
    def __exit__(self, *a): _PRINT.clear(); _PRINT.update(self.old)


def array2string(a, max_line_width=None, precision=None, suppress_small=None, separator=' ', prefix='', *, formatter=None, threshold=None, edgeitems=None, sign=None, floatmode=None, suffix='', legacy=None):
    from vectorphile.numpy import _print
    own = {'linewidth': max_line_width, 'precision': precision, 'suppress': suppress_small, 'formatter': formatter, 'threshold': threshold, 'edgeitems': edgeitems, 'sign': sign, 'floatmode': floatmode}
    return _print.text(_a(a), separator, prefix, suffix, **{**_PRINT, **{k: v for k, v in own.items() if v is not None}})


def array_str(a, max_line_width=None, precision=None, suppress_small=None): return array2string(a, max_line_width, precision, suppress_small)


def array_repr(arr, max_line_width=None, precision=None, suppress_small=None):
    arr = _a(arr); s = array2string(arr, max_line_width, precision, suppress_small, ', ', 'array(', suffix=')'); s += f', shape={tuple(arr.shape)}' if not arr.size and tuple(arr.shape) != (0,) or arr.size > _PRINT['threshold'] else ''
    if arr.size and str(arr.dtype) in ('int64', 'float64', 'bool', 'complex128') or arr.dtype.kind in 'UO': return f'array({s})'
    d = f'dtype={arr.dtype})'; room = max_line_width or _PRINT['linewidth']; return f'array({s},' + ('\n      ' if len('array(' + s) - ('array(' + s).rfind('\n') + len(d) + 1 > room else ' ') + d


# ── np.fft ───────────────────────────────────────────────────────────────────

class _FFT:
    """np.fft on vectorphile.fft (axis= for dim=, NDArrays in and out)."""

    @staticmethod
    def _call(name, a, n=None, axis=-1, norm=None, s=None, axes=None):
        import vectorphile as vp
        import vectorphile.fft as F
        x = _a(a)
        if 'complex' not in str(x.dtype) and x.dtype.kind != 'f':
            x = x.astype('float64')
        t = vp.tensor(x)
        fn = getattr(F, name)
        if s is not None or axes is not None or name.endswith(('n', '2')):
            out = fn(t, s=s, dim=axes if axes is not None else ((-2, -1) if name.endswith('2') else None), norm=norm)
        else:
            out = fn(t, n=n, dim=axis, norm=norm)
        return out._data if hasattr(out, '_data') else _a(out)

    def fft(self, a, n=None, axis=-1, norm=None): return self._call('fft', a, n, axis, norm)
    def ifft(self, a, n=None, axis=-1, norm=None): return self._call('ifft', a, n, axis, norm)
    def rfft(self, a, n=None, axis=-1, norm=None): return self._call('rfft', a, n, axis, norm)
    def irfft(self, a, n=None, axis=-1, norm=None): return self._call('irfft', a, n, axis, norm)
    def hfft(self, a, n=None, axis=-1, norm=None): return self._call('hfft', a, n, axis, norm)
    def ihfft(self, a, n=None, axis=-1, norm=None): return self._call('ihfft', a, n, axis, norm)
    def fft2(self, a, s=None, axes=(-2, -1), norm=None): return self._call('fft2', a, s=s, axes=axes, norm=norm)
    def ifft2(self, a, s=None, axes=(-2, -1), norm=None): return self._call('ifft2', a, s=s, axes=axes, norm=norm)
    def rfft2(self, a, s=None, axes=(-2, -1), norm=None): return self._call('rfft2', a, s=s, axes=axes, norm=norm)
    def irfft2(self, a, s=None, axes=(-2, -1), norm=None): return self._call('irfft2', a, s=s, axes=axes, norm=norm)
    def fftn(self, a, s=None, axes=None, norm=None): return self._call('fftn', a, s=s, axes=axes, norm=norm)
    def ifftn(self, a, s=None, axes=None, norm=None): return self._call('ifftn', a, s=s, axes=axes, norm=norm)
    def rfftn(self, a, s=None, axes=None, norm=None): return self._call('rfftn', a, s=s, axes=axes, norm=norm)
    def irfftn(self, a, s=None, axes=None, norm=None): return self._call('irfftn', a, s=s, axes=axes, norm=norm)

    @staticmethod
    def fftfreq(n, d=1.0, device=None):
        k = list(_b.range(0, (n - 1) // 2 + 1)) + list(_b.range(-(n // 2), 0))
        return _np.array(k, dtype='float64') / (n * d)

    @staticmethod
    def rfftfreq(n, d=1.0, device=None):
        return _np.arange(0, n // 2 + 1).astype('float64') / (n * d)

    @staticmethod
    def fftshift(x, axes=None):
        x = _a(x)
        axes = list(_b.range(x.ndim)) if axes is None else ([axes] if isinstance(axes, int) else list(axes))
        return _np.roll(x, [x.shape[ax] // 2 for ax in axes], axis=axes)

    @staticmethod
    def ifftshift(x, axes=None):
        x = _a(x)
        axes = list(_b.range(x.ndim)) if axes is None else ([axes] if isinstance(axes, int) else list(axes))
        return _np.roll(x, [-(x.shape[ax] // 2) for ax in axes], axis=axes)


fft = _FFT()


# ── more random distributions (added to Generator / RandomState) ─────────────

def _install_random():
    G = _np.Generator

    def _draw(self, one, size, dtype='float64'):
        if size is None:
            return one()
        shp = (size,) if isinstance(size, int) else tuple(size)
        n = _math.prod(shp)
        return _np.array([one() for _ in _b.range(n)], dtype=dtype).reshape(shp)

    r = lambda self: self._r
    def standard_exponential(self, size=None): return _draw(self, lambda: self._r.expovariate(1.0), size)
    def standard_gamma(self, shape, size=None): return _draw(self, lambda: self._r.gammavariate(shape, 1.0), size)
    def standard_cauchy(self, size=None): return _draw(self, lambda: _math.tan(_math.pi * (self._r.random() - 0.5)), size)
    def standard_t(self, df, size=None):
        return _draw(self, lambda: self._r.gauss(0, 1) / _math.sqrt(self._r.gammavariate(df / 2, 2) / df), size)
    def chisquare(self, df, size=None): return _draw(self, lambda: self._r.gammavariate(df / 2.0, 2.0), size)
    def f(self, dfnum, dfden, size=None):
        return _draw(self, lambda: (self._r.gammavariate(dfnum / 2, 2) / dfnum) / (self._r.gammavariate(dfden / 2, 2) / dfden), size)
    def geometric(self, p, size=None):
        return _draw(self, lambda: 1 if p >= 1 else int(_math.ceil(_math.log(1.0 - self._r.random()) / _math.log(1.0 - p))), size, 'int64')
    def gumbel(self, loc=0.0, scale=1.0, size=None):
        return _draw(self, lambda: loc - scale * _math.log(-_math.log(1.0 - self._r.random())), size)
    def laplace(self, loc=0.0, scale=1.0, size=None):
        def one():
            u = self._r.random() - 0.5
            return loc - scale * _math.copysign(1.0, u) * _math.log(1 - 2 * abs(u))
        return _draw(self, one, size)
    def logistic(self, loc=0.0, scale=1.0, size=None):
        def one():
            u = self._r.random()
            while u == 0.0:
                u = self._r.random()
            return loc + scale * _math.log(u / (1 - u))
        return _draw(self, one, size)
    def lognormal(self, mean=0.0, sigma=1.0, size=None): return _draw(self, lambda: self._r.lognormvariate(mean, sigma), size)
    def logseries(self, p, size=None):
        def one():
            k, prob, u = 1, -p / _math.log(1 - p), self._r.random()
            s = prob
            while u > s:
                k += 1; prob *= p * (k - 1) / k; s += prob
            return k
        return _draw(self, one, size, 'int64')
    def negative_binomial(self, n, p, size=None):
        return _draw(self, lambda: self.poisson(self._r.gammavariate(n, (1 - p) / p)) if p < 1 else 0, size, 'int64')
    def pareto(self, a, size=None): return _draw(self, lambda: self._r.paretovariate(a) - 1.0, size)
    def power(self, a, size=None): return _draw(self, lambda: self._r.random() ** (1.0 / a), size)
    def rayleigh(self, scale=1.0, size=None): return _draw(self, lambda: scale * _math.sqrt(-2.0 * _math.log(1.0 - self._r.random())), size)
    def triangular(self, left, mode, right, size=None): return _draw(self, lambda: self._r.triangular(left, right, mode), size)
    def vonmises(self, mu, kappa, size=None): return _draw(self, lambda: self._r.vonmisesvariate(mu, kappa) - (2 * _math.pi if self._r.vonmisesvariate(mu, kappa) > _math.pi else 0), size)
    def wald(self, mean, scale, size=None):
        def one():
            y = self._r.gauss(0, 1) ** 2
            x = mean + mean * mean * y / (2 * scale) - mean / (2 * scale) * _math.sqrt(4 * mean * scale * y + mean * mean * y * y)
            return x if self._r.random() <= mean / (mean + x) else mean * mean / x
        return _draw(self, one, size)
    def weibull(self, a, size=None): return _draw(self, lambda: self._r.weibullvariate(1.0, a) if a > 0 else 0.0, size)
    def zipf(self, a, size=None):
        def one():
            am1, b = a - 1.0, 2.0 ** (a - 1.0)
            while True:
                u, v = 1.0 - self._r.random(), self._r.random()
                x = _math.floor(u ** (-1.0 / am1))
                if x < 1 or x > 9.2e18:
                    continue
                t = (1.0 + 1.0 / x) ** am1
                if v * x * (t - 1.0) / (b - 1.0) <= t / b:
                    return int(x)
        return _draw(self, one, size, 'int64')
    def hypergeometric(self, ngood, nbad, nsample, size=None):
        def one():
            g, b_, k = ngood, nbad, 0
            for _ in _b.range(nsample):
                if self._r.random() < g / (g + b_):
                    k += 1; g -= 1
                else:
                    b_ -= 1
            return k
        return _draw(self, one, size, 'int64')
    def noncentral_chisquare(self, df, nonc, size=None):
        def one():
            i = self.poisson(nonc / 2.0)
            return self._r.gammavariate((df + 2 * i) / 2.0, 2.0) if df + 2 * i > 0 else 0.0
        return _draw(self, one, size)
    def noncentral_f(self, dfnum, dfden, nonc, size=None):
        return _draw(self, lambda: (noncentral_chisquare(self, dfnum, nonc) / dfnum) / (self._r.gammavariate(dfden / 2, 2) / dfden), size)
    def multinomial(self, n, pvals, size=None):
        pv = list(_a(pvals).reshape(-1).tolist()) if not isinstance(pvals, list) else list(pvals)
        def one():
            out, left, rem = [], int(n), 1.0
            for p in pv[:-1]:
                k = self.binomial(left, _b.min(_b.max(p / rem, 0.0), 1.0)) if rem > 0 and left else 0
                out.append(k); left -= k; rem -= p
            out.append(left)
            return out
        if size is None:
            return _np.array(one(), dtype='int64')
        shp = (size,) if isinstance(size, int) else tuple(size)
        return _np.array([one() for _ in _b.range(_math.prod(shp))], dtype='int64').reshape(shp + (len(pv),))
    def multivariate_normal(self, mean, cov, size=None, check_valid='warn', tol=1e-8, method='cholesky'):
        m = _f(mean).reshape(-1); C = _f(cov)
        d = m.shape[0]
        try:
            L = _np.linalg.cholesky(C)
        except Exception:
            w, V = _np.linalg.eigh(C)
            L = V * _np.sqrt(_np.clip(w, 0, None))[None, :]
        shp = () if size is None else ((size,) if isinstance(size, int) else tuple(size))
        n = _math.prod(shp) if shp else 1
        z = self.normal(0.0, 1.0, (n, d))
        out = z @ L.T + m[None, :]
        return out.reshape(shp + (d,)) if shp else out.reshape((d,))
    def bytes_(self, length): return bytes(self._r.getrandbits(8) for _ in _b.range(length))
    def random_integers(self, low, high=None, size=None):
        if high is None:
            low, high = 1, low
        return self.integers(low, high, size, endpoint=True)
    def get_state(self, legacy=True): return ('MT19937', self._r.getstate())
    def set_state(self, state): self._r.setstate(state[1] if isinstance(state, tuple) and len(state) == 2 else state)

    for name, fn in dict(standard_exponential=standard_exponential, standard_gamma=standard_gamma,
                         standard_cauchy=standard_cauchy, standard_t=standard_t, chisquare=chisquare, f=f,
                         geometric=geometric, gumbel=gumbel, laplace=laplace, logistic=logistic, lognormal=lognormal,
                         logseries=logseries, negative_binomial=negative_binomial, pareto=pareto, power=power,
                         rayleigh=rayleigh, triangular=triangular, vonmises=vonmises, wald=wald, weibull=weibull, zipf=zipf,
                         hypergeometric=hypergeometric, noncentral_chisquare=noncentral_chisquare, noncentral_f=noncentral_f,
                         multinomial=multinomial, multivariate_normal=multivariate_normal, bytes=bytes_,
                         get_state=get_state, set_state=set_state).items():
        if not hasattr(G, name):
            setattr(G, name, fn)
    R = _np.RandomState
    R.random_integers = random_integers
    R.ranf = R.sample = lambda self, size=None: self.random(size)


_install_random()


__all__ = [n for n in list(globals()) if not n.startswith('_') and n not in ('annotations',)]
