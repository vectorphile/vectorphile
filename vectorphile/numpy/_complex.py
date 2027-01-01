"""Complex numbers for the functions of vectorphile.numpy.

A complex array is a pair of real arrays, so most functions follow from their real versions: moving elements around works on both parts,
products of two arrays expand into real products, and the elementary functions have formulas in the real and imaginary part. install()
puts these in front of the real versions; calls without complex numbers go straight on to those."""
from __future__ import annotations
import builtins as _b
import functools
import math

from vectorphile._core.complex import ComplexNDArray as Z
from vectorphile._core.ndarray import NDArray

_PLAIN = (NDArray, float, int, bool, str, type(None))


def is_complex(x):
    t = type(x)
    if t is Z or t is complex: return True
    if t in _PLAIN: return False
    if t in (list, tuple): return _b.any(is_complex(v) for v in x[:4096]) if t is tuple or len(x) < 4096 else is_complex(x[0]) or _b.any(isinstance(v, complex) for v in x)
    d = getattr(x, 'dtype', None)
    return d is not None and ('complex' in str(d))


def _np():
    import vectorphile.numpy as np
    return np


def _z(x):
    """As a complex array"""
    if type(x) is Z: return x
    a = _np().array(x, copy=False)
    return a if type(a) is Z else Z.from_real(a, 'complex64' if a.dtype == 'float32' else 'complex128')


def _of(x): return x if type(x) in (complex, float, int) else _z(x) if is_complex(x) else _np().asarray(x)
def _out(r): return r.item() if type(r) is Z and r.ndim == 0 else r
def _new(r, i): return Z(r, i) if isinstance(r, NDArray) else complex(r, i)


def _elementwise(f):
    @functools.wraps(f)
    def g(x, out=None, **k): return _out(f(_z(x), **k))
    return g


@_elementwise
def exp(z): return z.exp()
@_elementwise
def log(z): return z.log()
@_elementwise
def log2(z): return z.log() / math.log(2)
@_elementwise
def log10(z): return z.log() / math.log(10)
@_elementwise
def log1p(z): return (z + 1.0).log()
@_elementwise
def exp2(z): return exp(z * 0.6931471805599453)
@_elementwise
def expm1(z):
    np = _np(); s = np.sin(z.imag * 0.5); return Z(np.expm1(z.real) * np.cos(z.imag) - 2 * s * s, np.exp(z.real) * np.sin(z.imag), z.dtype)
@_elementwise
def sqrt(z):
    np = _np(); a = np.sqrt((np.abs(z.real) + z.abs()) * 0.5); b = np.where(a > 0, np.abs(z.imag) / np.where(a > 0, 2 * a, 1.0), 0.0); s = np.where(np.signbit(z.imag), -1.0, 1.0); pos = z.real >= 0
    return Z(np.where(pos, a, b), np.where(pos, b, a) * s, z.dtype)
@_elementwise
def sin(z): np = _np(); return Z(np.sin(z.real) * np.cosh(z.imag), np.cos(z.real) * np.sinh(z.imag), z.dtype)
@_elementwise
def cos(z): np = _np(); return Z(np.cos(z.real) * np.cosh(z.imag), -(np.sin(z.real) * np.sinh(z.imag)), z.dtype)
@_elementwise
def sinh(z): np = _np(); return Z(np.sinh(z.real) * np.cos(z.imag), np.cosh(z.real) * np.sin(z.imag), z.dtype)
@_elementwise
def cosh(z): np = _np(); return Z(np.cosh(z.real) * np.cos(z.imag), np.sinh(z.real) * np.sin(z.imag), z.dtype)
@_elementwise
def tanh(z):
    np = _np(); x = np.clip(z.real, -20.0, 20.0); c, s = np.cos(z.imag), np.sin(z.imag); h = np.sinh(x); d = h * h + c * c
    return Z(np.where(np.abs(z.real) > 20, np.sign(z.real), h * np.cosh(x) / d), s * c / d, z.dtype)
@_elementwise
def tan(z): return tanh(z * 1j) * -1j
@_elementwise
def arcsin(z): return _asin(z)
def _asin(z):                                           # Kahan's formulas: right on both sides of the cuts, and nothing cancels
    np = _np(); p, q = _halves(z); return Z(np.arctan2(z.real, p.real * q.real - p.imag * q.imag), np.arcsinh(p.real * q.imag - p.imag * q.real), z.dtype)
def _halves(z): return _z(sqrt(Z(1 - z.real, -z.imag, z.dtype))), _z(sqrt(Z(1 + z.real, z.imag, z.dtype)))
@_elementwise
def arccos(z): np = _np(); p, q = _halves(z); return Z(2 * np.arctan2(p.real, q.real), np.arcsinh(q.real * p.imag - q.imag * p.real), z.dtype)
@_elementwise
def arctan(z): w = _z(arctanh(Z(-z.imag, z.real, z.dtype))); return Z(w.imag, -w.real, z.dtype)
@_elementwise
def arcsinh(z): w = _asin(Z(-z.imag, z.real, z.dtype)); return Z(w.imag, -w.real, z.dtype)
@_elementwise
def arccosh(z): return log(z + sqrt(z + 1) * sqrt(z - 1))
@_elementwise
def arctanh(z): return (log(1 + z) - log(1 - z)) * 0.5
@_elementwise
def square(z): return z * z
@_elementwise
def reciprocal(z): return 1.0 / z
@_elementwise
def sign(z): np = _np(); m = z.abs(); return z / np.where(m == 0, 1.0, m)
@_elementwise
def negative(z): return -z
@_elementwise
def conj(z): return z.conj()


def _size(z): return z.item() if z.ndim == 0 else z
def abs(x, out=None): return _size(_z(x).abs())
def angle(z, deg=False): a = _z(z).angle(); return _size(a * (180 / math.pi) if deg else a)
def real(z): return _size(_z(z).real)
def imag(z): return _size(_z(z).imag)
def isnan(x): np = _np(); z = _z(x); return _size(np.isnan(z.real) | np.isnan(z.imag))
def isinf(x): np = _np(); z = _z(x); return _size(np.isinf(z.real) | np.isinf(z.imag))
def isfinite(x): np = _np(); z = _z(x); return _size(np.isfinite(z.real) & np.isfinite(z.imag))
def iscomplex(x): return _size(_z(x).imag != 0)
def isreal(x): return _size(_z(x).imag == 0)
def isrealobj(x): return False
def real_if_close(a, tol=100): z = _z(a); return z.real if bool((_np().abs(z.imag) < tol * 2.220446049250313e-16).all()) else z


# arithmetic
def add(a, b, out=None): return _out(_of(a) + _of(b))
def subtract(a, b, out=None): return _out(_of(a) - _of(b))
def multiply(a, b, out=None): return _out(_of(a) * _of(b))
def divide(a, b, out=None): return _out(_of(a) / _of(b))
def power(a, b, out=None): a = _of(a); return _out((_z(a) if type(a) in (complex, float, int) or type(a) is NDArray else a) ** _of(b))
def equal(a, b): return _z(a) == _of(b)
def not_equal(a, b): return _z(a) != _of(b)


# moving elements: both parts alike
def _parts(real_f):
    @functools.wraps(real_f)
    def g(a, *k, **kw):
        z = _z(a); r, i = real_f(z.real, *k, **kw), real_f(z.imag, *k, **kw)
        return type(r)(_new(x, y) for x, y in zip(r, i)) if isinstance(r, (list, tuple)) else _new(r, i)
    return g


def _joined(real_f):
    @functools.wraps(real_f)
    def g(arrays, *k, **kw): zs = [_z(a) for a in arrays]; return Z(real_f([z.real for z in zs], *k, **kw), real_f([z.imag for z in zs], *k, **kw))
    return g


def _products(real_f, first=0, conj=()):
    """A function that is linear in every argument from first on: expanded into real and imaginary parts"""
    @functools.wraps(real_f)
    def g(*args, **kw):
        head, ops = args[:first], []
        for j, a in enumerate(args[first:]):
            if is_complex(a): z = _z(a); ops.append((z.real, -z.imag if j in conj else z.imag))
            elif j < 2 or first: ops.append((_np().asarray(a), None))
            else: ops.append(a)
        res = {0: None, 1: None}
        def walk(j, picked, ims):
            if j == len(ops):
                v = real_f(*head, *picked, **kw); v = -v if ims % 4 in (2, 3) else v; k = ims % 2; res[k] = v if res[k] is None else res[k] + v; return
            if not isinstance(ops[j], tuple): return walk(j + 1, picked + [ops[j]], ims)
            walk(j + 1, picked + [ops[j][0]], ims)
            if ops[j][1] is not None: walk(j + 1, picked + [ops[j][1]], ims + 1)
        walk(0, [], 0); return _new(res[0], res[1])
    return g


# reductions
def prod(a, axis=None, dtype=None, keepdims=False):
    z = _z(a); shape = z.shape; z, ax = (z.reshape(-1), 0) if axis is None else (z, axis % z.ndim); np = _np()
    if not z.shape[ax]: return _out(np.ones(shape[:ax] + shape[ax + 1:]) + 0j)
    at = lambda s: (slice(None),) * ax + (s,)
    while z.shape[ax] > 1:
        n = z.shape[ax]; m = n // 2; p = z[at(slice(0, m))] * z[at(slice(m, 2 * m))]; z = p if n % 2 == 0 else np.concatenate([p, z[at(slice(2 * m, n))]], ax)
    r = z[at(0)]; r = r if type(r) is Z else complex(r)
    if keepdims: return _z(r).reshape(tuple(1 if axis is None or i == ax else n for i, n in enumerate(shape)))
    return _out(r)


def compress(condition, a, axis=None): z = _z(a); return Z(*(_np().compress(condition, p, axis) for p in (z.real, z.imag)), z.dtype)
def clip(a, a_min=None, a_max=None, out=None, *, min=None, max=None):
    np = _np(); lo, hi = a_min if min is None else min, a_max if max is None else max; a = a if lo is None else np.maximum(_z(a), lo); a = a if hi is None else np.minimum(_z(a), hi)
    if out is None: return a
    out[...] = a; return out
def cumprod(a, axis=None, dtype=None):
    z = _z(a); z, ax = (z.reshape(-1), 0) if axis is None else (z, axis % z.ndim); out = z.copy(); at = lambda i: (slice(None),) * ax + (i,)
    for i in range(1, z.shape[ax]): out[at(i)] = out[at(i - 1)] * z[at(i)]
    return out


def average(a, axis=None, weights=None):
    np = _np()
    if weights is None: return np.mean(a, axis)
    a, w = _of(a), _of(weights); return _out((a * w).sum(axis=axis) / w.sum(axis=axis))


def var(a, axis=None, dtype=None, ddof=0, keepdims=False):
    z = _z(a); m = z.mean(axis=axis, keepdims=True); d = z - m; n = z.size if axis is None else math.prod(z.shape[k] for k in (axis if isinstance(axis, tuple) else (axis,)))
    return _size((d.real * d.real + d.imag * d.imag).sum(axis=axis, keepdims=keepdims) / (n - ddof))
def std(a, axis=None, dtype=None, ddof=0, keepdims=False): return _np().sqrt(var(a, axis, dtype, ddof, keepdims))
def any(a, axis=None, keepdims=False): return _np().any(_z(a) != 0, axis, keepdims)
def all(a, axis=None, keepdims=False): return _np().all(_z(a) != 0, axis, keepdims)
def count_nonzero(a, axis=None): return _np().sum(_z(a) != 0, axis=axis)
def nansum(a, axis=None): z = _z(a); np = _np(); ok = ~isnan(z); return np.sum(Z(np.where(ok, z.real, 0.0), np.where(ok, z.imag, 0.0)), axis)


# order: by the real part, then by the imaginary part
def argsort(a, axis=-1, kind=None, order=None):
    np = _np(); z = _z(a); r = np.moveaxis(z.real, axis, -1); i = np.moveaxis(z.imag, axis, -1); p = np.argsort(i, -1, 'stable'); q = np.argsort(np.take_along_axis(r, p, -1), -1, 'stable')
    return np.moveaxis(np.take_along_axis(p, q, -1), -1, axis)


def sort(a, axis=-1, kind=None, order=None):
    z = _z(a); z, axis = (z.reshape(-1), 0) if axis is None else (z, axis); p = argsort(z, axis); np = _np(); return Z(np.take_along_axis(z.real, p, axis), np.take_along_axis(z.imag, p, axis))


def _end(k):
    def f(a, axis=None, keepdims=False):
        z = _z(a); s = sort(z, axis); ax = 0 if axis is None else axis % z.ndim; at = (slice(None),) * ax
        r = s[at + ((k if k else 0),)]; return _z(r).reshape(tuple(1 if axis is None or j == ax else n for j, n in enumerate(z.shape))) if keepdims else r
    return f


def argmax(a, axis=None): return argmin(-_z(a), axis)
def argmin(a, axis=None): z = _z(a); return int(argsort(z.reshape(-1))[0]) if axis is None else _np().take(argsort(z, axis), 0, axis)


def unique(ar, return_index=False, return_inverse=False, return_counts=False, axis=None, **k):
    if axis is not None: raise NotImplementedError('unique along an axis of complex numbers')
    np = _np(); z = _z(ar).reshape(-1); p = argsort(z); s = z[p]; n = z.size; new = np.concatenate([np.ones(_b.min(n, 1), dtype=bool), s[1:] != s[:-1]]) if n else np.zeros(0, dtype=bool); at = np.flatnonzero(new); out = [s[at]]
    if return_index: out.append(p[at])
    if return_inverse: inv = np.zeros(n, dtype='int64'); inv[p] = np.cumsum(new.astype('int64')) - 1; out.append(inv)
    if return_counts: out.append(np.diff(np.concatenate([at, np.array([n])])))
    return out[0] if len(out) == 1 else tuple(out)


# the rest
def where(c, x=None, y=None):
    np = _np()
    if x is None: return np.nonzero(_z(c) != 0)
    p = lambda v: (v.real, v.imag) if isinstance(v, (complex, Z)) else (v, 0.0) if isinstance(v, (int, float)) else (lambda w: (w.real, w.imag))(_z(v)); (a, b), (c1, d) = p(x), p(y); r, i = np.where(c, a, c1), np.where(c, b, d)
    r, i = np.asarray(r, 'float64') if not isinstance(r, NDArray) or r.dtype.kind != 'f' else r, np.asarray(i, 'float64') if not isinstance(i, NDArray) or i.dtype.kind != 'f' else i; return Z(r, i)


def _truth(name):
    def f(*a, **k): return getattr(_np(), name)(*(_z(x) != 0 if is_complex(x) else x for x in a), **k)
    return f
def _order(name):
    def f(a, b): np = _np(); a, b = _z(a), _z(b); return where((a >= b if name[1] == 'a' else a <= b) | (isnan(a) if name[1] in 'ai' else False), a, b)
    return f
def _compare(name): return lambda a, b: getattr(_z(a), name)(_z(b))
def _none(name):
    def f(*a, **k): raise TypeError(f"ufunc '{name}' not supported for complex numbers")
    return f


def nonzero(a): return _np().nonzero(_z(a) != 0)
def isclose(a, b, rtol=1e-05, atol=1e-08, equal_nan=False):
    np = _np(); a, b = _z(a), _z(b); r = (a - b).abs() <= atol + rtol * b.abs(); return r | (a == b) | (isnan(a) & isnan(b)) if equal_nan else r | (a == b)
def allclose(a, b, rtol=1e-05, atol=1e-08, equal_nan=False): return bool(isclose(a, b, rtol, atol, equal_nan).all())
def array_equal(a, b, equal_nan=False): a, b = _z(a), _z(b); return a.shape == b.shape and bool((a == b).all())
def polyval(p, x):
    np = _np(); x = _of(x); r = x * 0
    for c in _z(p).reshape(-1).tolist(): r = r * x + c
    return _out(r)
def polyfit(x, y, deg, **k):
    np = _np(); x = np.asarray(x)
    if type(x) is Z: v = np.stack([x ** (deg - i) for i in range(deg + 1)], 1); return linalg('lstsq', v, _z(y))[0]
    z = _z(y); return Z(np.polyfit(x, z.real, deg, **k), np.polyfit(x, z.imag, deg, **k))
def roots(p): np = _np(); return _roots(_z(p))
def _roots(c):
    np = _np(); nz = np.flatnonzero(c != 0)
    if not nz.size: return np.zeros(0)
    tail = c.size - 1 - int(nz[-1]); c = c[int(nz[0]):int(nz[-1]) + 1]; n = c.size - 1; w = _z(np.zeros(0))
    if n: m = _z(np.eye(n, k=-1)); m[0] = -c[1:] / c[0]; w = linalg('eigvals', m)
    return np.concatenate([w, np.zeros(tail) + 0j]) if tail else w


_masked = ((), None)                                   # vectorphile.ma puts its types and itself here


def masked_call(name, a, k):
    """The function for masked arrays, or what NumPy does for one without: the numbers alone"""
    kinds, ma = _masked; f = getattr(ma, name, None)
    if f is None or not callable(f): return getattr(_np(), name)(*(x._data if type(x) in kinds else x for x in a), **k)
    return f(*a, **k)


def install(ns):
    """Puts the functions here in front of those in the namespace, for complex arguments"""
    real_ones, table = dict(ns), {}
    for n in ('exp exp2 log log2 log10 log1p expm1 sqrt sin cos tan sinh cosh tanh arcsin arccos arctan arcsinh arccosh arctanh square reciprocal sign negative conj abs angle real imag isnan isinf isfinite iscomplex isreal isrealobj real_if_close add subtract '
              'multiply divide power equal not_equal prod cumprod average var std any all count_nonzero nansum argsort sort argmax argmin unique where nonzero isclose allclose array_equal polyval polyfit roots').split(): table[n] = globals()[n]
    table |= {'absolute': abs, 'conjugate': conj, 'true_divide': divide, 'max': _end(-1), 'amax': _end(-1), 'min': _end(0), 'amin': _end(0)}
    for n in ('reshape ravel transpose squeeze expand_dims swapaxes moveaxis rollaxis atleast_1d atleast_2d atleast_3d split array_split hsplit vsplit dsplit tile repeat flip fliplr flipud rot90 roll pad take take_along_axis diff ediff1d tril triu diag diagflat diagonal trace broadcast_to '
              'copy delete compress resize sum mean cumsum nan_to_num round around round_ rint ascontiguousarray trim_zeros').split(): table[n] = _parts(real_ones[n]) if n in real_ones else None
    for n in 'concatenate stack vstack hstack column_stack dstack block'.split(): table[n] = _joined(real_ones[n]) if n in real_ones else None
    for n, first, cj in (('dot', 0, ()), ('matmul', 0, ()), ('inner', 0, ()), ('outer', 0, ()), ('kron', 0, ()), ('cross', 0, ()), ('convolve', 0, ()), ('tensordot', 0, ()), ('vdot', 0, (0,)), ('correlate', 0, (1,)), ('einsum', 1, ())):
        table[n] = _products(real_ones[n], first, cj) if n in real_ones else None
    table['compress'], table['clip'] = compress, clip
    for n in ('logical_and', 'logical_or', 'logical_xor', 'logical_not'): table[n] = _truth(n)
    for n in ('floor', 'ceil', 'trunc', 'fabs', 'floor_divide', 'remainder', 'mod', 'fmod', 'arctan2', 'hypot'): table[n] = _none(n)
    for n, m in (('less', '__lt__'), ('less_equal', '__le__'), ('greater', '__gt__'), ('greater_equal', '__ge__')): table[n] = _compare(m)
    table |= {'maximum': _order('maximum'), 'minimum': _order('minimum')}
    lists = {'concatenate', 'stack', 'vstack', 'hstack', 'column_stack', 'dstack', 'block'}

    def front(real_f, cf, name):
        @functools.wraps(real_f)
        def f(*a, **k):
            for x in a:
                if type(x) not in _PLAIN:
                    if type(x) in _masked[0]: return masked_call(name, a, k)
                    if is_complex(x): return cf(*a, **k)
            return real_f(*a, **k)
        return f
    for n, cf in table.items():
        if cf is not None: ns[n] = front(real_ones[n], cf, n) if n in real_ones else cf

    def filled(real_f, v):
        @functools.wraps(real_f)
        def f(shape, *a, **k):
            d = k.get('dtype', a[-1] if a else None)
            if d is not None and (d is complex or 'complex' in str(d)): k.pop('dtype', None); return Z.from_real(real_f(shape, *(a[:v]), **k), 'complex64' if '64' in str(d) else 'complex128')
            return real_f(shape, *a, **k)
        return f
    for n, v in (('zeros', 0), ('ones', 0), ('empty', 0), ('eye', 2), ('identity', 0)):
        if n in real_ones: ns[n] = filled(real_ones[n], v)
    full = ns['full']
    ns['full'] = lambda shape, v, dtype=None: Z.from_real(ns['ones'](shape)) * complex(v) if is_complex(v) or dtype is not None and 'complex' in str(dtype) else full(shape, v, dtype)
    for n in ('zeros', 'ones', 'empty'): ns[n + '_like'] = lambda a, dtype=None, shape=None, _n=n: ns[_n](ns['asarray'](a).shape if shape is None else shape, dtype or ns['asarray'](a).dtype)
    ns['full_like'] = lambda a, v, dtype=None: ns['full'](ns['asarray'](a).shape, v, dtype or ns['asarray'](a).dtype)


# ── linear algebra ─────────────────────────────────────────────────
# The Schur form gives eigenvalues, and for a Hermitian matrix (where it is diagonal) also orthonormal eigenvectors.

def _pack(z, spare=0):
    np = _np(); return bytearray(np.stack([z.real.astype('float64'), z.imag.astype('float64')], -1).tobytes()) + bytearray(spare)
def _unpack(b, shape): np = _np(); a = np.frombuffer(memoryview(b)[:math.prod(shape) * 16], dtype='float64').reshape((*shape, 2)); return Z(a[..., 0].copy(), a[..., 1].copy())


def schur(a):
    """(T, V): a = V T V^H with T upper triangular"""
    from vectorphile._core import _vp_sci as S
    n = a.shape[-1]; h, v = _pack(a, 32 * n), bytearray(16 * n * n)
    if n: S.schur(n, h, v, 1)
    return _unpack(h, (n, n)), _unpack(v, (n, n))


def _solve(a, b):
    from vectorphile._core import _vp_sci as S
    n = a.shape[0]; vec = b.ndim == 1; b = b.reshape(n, 1) if vec else b; A, B = _pack(a), _pack(b); det = S.zlu(n, A, b.shape[1], B)
    if det == 0 and n: raise _error('the matrix is singular')
    x = _unpack(B, b.shape); return x[:, 0] if vec else x


def _error(m):
    from vectorphile.linalg import LinAlgError
    return LinAlgError(m)


def _eigvals(a): t = schur(a)[0]; np = _np(); return Z(np.diag(t.real), np.diag(t.imag))


def _eig(a): t, v = schur(a); np = _np(); return Z(np.diag(t.real), np.diag(t.imag)), _tri_vectors(t, v)
def _tri_vectors(t, v):
    np = _np(); n = t.shape[0]; w = Z(np.diag(t.real), np.diag(t.imag)); x = np.eye(n, dtype=complex); small = 2.2e-16 * _b.max(float(t.abs().max()) if n else 0.0, 1e-300)
    for i in range(n - 2, -1, -1):                             # back substitution for all eigenvectors at once
        r = t[i, i + 1:].reshape(1, -1) @ x[i + 1:]; r = r.reshape(-1); d = w - complex(w[i]); m = d.abs() < small; d = Z(np.where(m, small, d.real), np.where(m, 0.0, d.imag)); k = np.arange(n) > i; e = r / d; x[i] = Z(np.where(k, e.real, x.real[i]), np.where(k, e.imag, x.imag[i]))
    x = v @ x; return x / np.sqrt((x.real ** 2 + x.imag ** 2).sum(axis=0))


def real_eig(a, vectors):
    """Eigenvalues (and vectors) of real matrices: real where all of them are real, otherwise in exact conjugate pairs"""
    from vectorphile._core import _vp_sci as S
    np = _np(); single = a.dtype == 'float32'; a = a.astype('float64'); n = a.shape[-1]
    if a.ndim < 2 or a.shape[-2] != n: raise _error('Last 2 dimensions of the array must be square')
    if not bool(np.isfinite(a).all()): raise _error('Array must not contain infs or NaNs')
    ws, vs, cplx = [], [], False
    for m in a.reshape(-1, n, n) if n else ():
        d = [1.0] * n; M = m.tolist(); done = n < 2 or n > 256       # balance: scale rows and columns by powers of two to like size
        while not done:
            done = True
            for i in range(n):
                c = sum(_b.abs(M[j][i]) for j in range(n) if j != i); r = sum(_b.abs(v) for j, v in enumerate(M[i]) if j != i)
                if not c or not r: continue
                f = 2.0 ** round(math.log2(r / c) / 2)
                if c * f + r / f < 0.95 * (c + r):
                    done = False; d[i] *= f; M[i] = [v / f if j != i else v for j, v in enumerate(M[i])]
                    for j in range(n):
                        if j != i: M[j][i] *= f
        h, v = bytearray(np.asarray(M, dtype='float64').tobytes()), bytearray(8 * n * n); S.schur(n, h, v, 0); T = np.frombuffer(h, dtype='float64').reshape(n, n); sub = np.diag(T, -1).tolist() + [0.0]; dg, up = np.diag(T).tolist(), np.diag(T, 1).tolist(); w = []; i = 0
        while i < n:
            if sub[i] == 0: w.append(dg[i]); i += 1; continue
            p = (dg[i] - dg[i + 1]) / 2; q = p * p + sub[i] * up[i]; z = math.sqrt(_b.abs(q)); m0 = (dg[i] + dg[i + 1]) / 2; w += [complex(m0, z), complex(m0, -z)] if q < 0 else [m0 + z, m0 - z]; i += 2
        real = not _b.any(type(x) is complex for x in w); cplx |= not real; ws.append(w)
        if not vectors: continue
        if real and not _b.any(sub):
            V = np.frombuffer(v, dtype='float64').reshape(n, n); W = np.diag(T); x = np.eye(n); small = 2.2e-16 * _b.max(float(np.abs(T).max()), 1e-300)
            for i in range(n - 2, -1, -1): r = (T[i:i + 1, i + 1:] @ x[i + 1:]).reshape(-1); e = W - dg[i]; e = np.where(np.abs(e) < small, small, e); x[i] = np.where(np.arange(n) > i, r / e, x[i])
            x = V @ x
        else:
            t, V = schur(_z(np.asarray(M, dtype='float64'))); x = _tri_vectors(t, V); near = np.diag(t.real).tolist(), np.diag(t.imag).tolist(); left = list(range(n)); order = []
            for y in w: k = _b.min(left, key=lambda k: _b.abs(complex(near[0][k], near[1][k]) - y)); left.remove(k); order.append(k)
            x = x[:, order]; p = x[np.argmax(x.abs(), axis=0), np.arange(n)]; x = x * (p.conj() / p.abs())
            for i, y in enumerate(w):
                if type(y) is not complex: x[:, i] = Z(x.real[:, i].copy(), np.zeros(n))
                elif y.imag < 0: x[:, i] = x[:, i - 1].conj()
        x = x * np.asarray(d).reshape(-1, 1); vs.append(x / np.sqrt((np.abs(x) ** 2).sum(axis=0)))
    t = ('complex64' if single else 'complex128') if cplx else 'float32' if single else 'float64'
    w = np.asarray([[complex(y) if cplx else y for y in w] for w in ws], dtype='complex128' if cplx else 'float64').reshape(a.shape[:-1]).astype(t) if n and ws else np.zeros(a.shape[:-1])
    if not vectors: return w
    return w, (np.stack([_z(x) if cplx else x for x in vs]).reshape(a.shape).astype(t) if n and vs else np.zeros(a.shape))


def _eigh(a, UPLO='L'):
    np = _np(); lo = np.tril(a, -1) if UPLO == 'L' else np.triu(a, 1).H; h = lo + lo.H + _z(np.diag(np.diag(a.real))); t, v = schur(h); w = np.diag(t.real); p = np.argsort(w); return w[p], v[:, p]


def _qr(a, mode='reduced'):
    np = _np(); m, n = a.shape; k = _b.min(m, n); r = a.copy(); vs = []
    for j in range(_b.min(m - 1, n)):
        x = r[j:, j]; s = float(np.sqrt((x.real ** 2 + x.imag ** 2).sum()))
        if s == 0: vs.append(None); continue
        x0 = complex(x[0]); u = x.copy(); u[0] = x0 + s * (x0 / _b.abs(x0) if x0 else 1.0); h = float((u.real ** 2 + u.imag ** 2).sum()); w = (u.conj().reshape(1, -1) @ r[j:]) * (2 / h); r[j:] = r[j:] - u.reshape(-1, 1) @ w; vs.append((u, h))
    if mode == 'r': return np.triu(r[:k])
    c = m if mode == 'complete' else k; q = np.eye(m, c, dtype=complex)
    for j in range(len(vs) - 1, -1, -1):
        if vs[j]: u, h = vs[j]; q[j:] = q[j:] - u.reshape(-1, 1) @ ((u.conj().reshape(1, -1) @ q[j:]) * (2 / h))
    return q, np.triu(r[:c])


def _svd(a, full_matrices=True, compute_uv=True):
    np = _np(); m, n = a.shape
    if m < n:
        r = _svd(a.H, full_matrices, compute_uv); return r if not compute_uv else (r[2].H, r[1], r[0].H)
    big = np.concatenate([np.concatenate([a.real, -a.imag], 1), np.concatenate([a.imag, a.real], 1)], 0); _, s2, vt = np.linalg.svd(big, full_matrices=False); s = s2[::2]      # each singular value twice
    if not compute_uv: return s
    c = Z(vt[:, :n].T.copy(), vt[:, n:].T.copy()); v = c[:, ::2]                          # columns of V, up to pairs that belong together
    if float((v.H @ v - np.eye(n)).abs().max()) > 1e-10:       # equal singular values: choose independent columns, always the one with most left
        keep = []; left = c.copy(); used = np.zeros(2 * n)
        for j in range(n):
            size = (left.real ** 2 + left.imag ** 2).sum(axis=0); near = np.abs(s2 - float(s[j])) <= 1e-9 * _b.max(float(s[0]), 1e-300); i = int(np.argmax(np.where(near, size, -1.0))); q = left[:, i]
            for k in keep: q = q - k * complex((k.conj().reshape(1, -1) @ q.reshape(-1, 1))[0, 0])
            q = q / float(np.sqrt((q.real ** 2 + q.imag ** 2).sum())); keep.append(q); left = left - q.reshape(-1, 1) @ (q.conj().reshape(1, -1) @ left)
        v = np.stack(keep, 1)
    u = a @ v; r = int((s > 1e-13 * _b.max(float(s[0]) if n else 0.0, 1e-300)).sum()) if n else 0; u[:, :r] = u[:, :r] / s[:r]
    if r < n or full_matrices and m > n: q, t = _qr(np.concatenate([u[:, :r], np.eye(m) + 0j], 1), 'reduced'); q[:, :r] = u[:, :r]; u = q[:, :m if full_matrices else n]
    return u, s, v.H


def _cholesky(a, **k):
    np = _np(); n = a.shape[0]; L = np.zeros((n, n), dtype=complex)
    for j in range(n):
        c = a[j:, j] - (L[j:, :j] @ L[j, :j].conj().reshape(-1, 1)).reshape(-1) if j else a[j:, j].copy(); d = complex(c[0]).real
        if not d > 0: raise _error('the matrix is not positive definite')
        L[j:, j] = c / math.sqrt(d)
    return L


def _det(a):
    from vectorphile._core import _vp_sci as S
    return S.zlu(a.shape[0], _pack(a), 0, bytearray(0))


def _pinv(a, rcond=None): u, s, vh = _svd(a, False); np = _np(); ok = s > (rcond or _b.max(a.shape) * 2.2e-16) * float(s[0]); return (vh.H * np.where(ok, 1 / np.where(ok, s, 1.0), 0.0)) @ u.H
def _slogdet(a):
    t, v = schur(a); w = _eigvals(a); np = _np(); m = w.abs()
    if bool((m == 0).any()): return 0j, -math.inf
    return prod(w / m), float(np.log(m).sum())
def _norm(a, ord=None, axis=None, keepdims=False):
    np = _np(); m = a.abs()
    if a.ndim == 2 and axis is None and ord in (2, -2, 'nuc'): s = _svd(a, compute_uv=False); return float(s.sum()) if ord == 'nuc' else float(s[0] if ord == 2 else s[-1])
    return np.linalg.norm(m, ord, axis, keepdims) if ord is not None or axis is not None or keepdims else float(np.sqrt((m * m).sum()))
def _cond(a, p=None): return (lambda s: float(s[0] / s[-1]))(_svd(a, compute_uv=False)) if p in (None, 2) else _norm(a, p) * _norm(_solve(a, _np().eye(a.shape[0], dtype=complex)), p)
def _lstsq(a, b, rcond=None): s = _svd(a, compute_uv=False); x = _pinv(a, rcond) @ b; rank = int((s > (rcond or _b.max(a.shape) * 2.2e-16) * float(s[0])).sum()); d = a @ x - b; r = (d.real ** 2 + d.imag ** 2).sum(axis=0); return x, r, rank, s
def _power(a, n):
    np = _np(); r = np.eye(a.shape[0], dtype=complex); q = _solve(a, r) if n < 0 else a; n = _b.abs(n)
    while n: r = r @ q if n & 1 else r; q = q @ q; n >>= 1
    return r


_LINALG = {'solve': _solve, 'inv': lambda a: _solve(a, _np().eye(a.shape[0], dtype=complex)), 'det': _det, 'slogdet': _slogdet, 'eig': _eig, 'eigvals': _eigvals, 'eigh': _eigh, 'eigvalsh': lambda a, UPLO='L': _eigh(a, UPLO)[0], 'qr': _qr, 'svd': _svd,
           'svdvals': lambda a: _svd(a, compute_uv=False), 'cholesky': _cholesky, 'pinv': _pinv, 'norm': _norm, 'cond': _cond, 'lstsq': _lstsq, 'matrix_power': _power, 'matrix_rank': lambda a, tol=None: (lambda s: int((s > (tol if tol is not None else float(s[0]) * _b.max(a.shape) * 2.2e-16)).sum()))(_svd(a, compute_uv=False))}


def linalg(name, *args, **kw):
    """numpy.linalg's functions for complex matrices; a stack of matrices is done one by one"""
    f = _LINALG.get(name)
    if f is None: raise NotImplementedError(f'linalg.{name} of complex numbers')
    np = _np(); args = [_z(a) if hasattr(a, 'shape') or isinstance(a, (list, tuple)) else a for a in args]; a = args[0]
    if a.ndim <= 2 or name == 'norm': return f(*args, **kw)
    lead = a.shape[:-2]; flat = [x.reshape((-1, *x.shape[len(lead):])) if type(x) is Z else x for x in args]; rs = [f(*(x[i] if type(x) is Z else x for x in flat), **kw) for i in range(flat[0].shape[0])]
    back = lambda vs: np.stack([np.asarray(v) for v in vs]).reshape((*lead, *np.asarray(vs[0]).shape))
    return tuple(back(v) for v in zip(*rs)) if isinstance(rs[0], tuple) else back(rs)
