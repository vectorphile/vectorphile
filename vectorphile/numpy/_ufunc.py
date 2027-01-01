"""Element-wise functions as objects, like NumPy's: every one of them takes out=, where= and dtype=, and has
reduce, accumulate, reduceat, outer and at. The computation itself stays in the plain functions they wrap."""
from __future__ import annotations

import builtins as _b
import functools as _ft

import vectorphile.numpy as _np

_ONE = ('abs absolute acos acosh arccos arccosh arcsin arcsinh arctan arctanh asin asinh atan atanh bitwise_count bitwise_invert bitwise_not cbrt ceil conj conjugate cos cosh deg2rad degrees exp exp2 '
        'expm1 fabs floor frexp invert isfinite isinf isnan log log10 log1p log2 logical_not modf negative positive rad2deg radians reciprocal rint sign signbit sin sinh spacing sqrt square tan tanh trunc').split()
_TWO = ('add arctan2 atan2 bitwise_and bitwise_left_shift bitwise_or bitwise_right_shift bitwise_xor copysign divide divmod equal float_power floor_divide fmax fmin fmod gcd greater greater_equal heaviside '
        'hypot lcm ldexp left_shift less less_equal logaddexp logaddexp2 logical_and logical_or logical_xor maximum minimum mod multiply nextafter not_equal pow power remainder right_shift subtract true_divide').split()
_PAIRS = ('frexp', 'modf', 'divmod')
_IDENTITY = {'add': 0, 'multiply': 1, 'logical_and': True, 'logical_or': False, 'logical_xor': False, 'bitwise_and': -1, 'bitwise_or': 0, 'bitwise_xor': 0, 'hypot': 0, 'gcd': 0,
             'logaddexp': -float('inf'), 'logaddexp2': -float('inf')}
_CHAIN = {'add', 'multiply', 'maximum', 'minimum', 'fmax', 'fmin', 'logical_and', 'logical_or', 'logical_xor', 'bitwise_and', 'bitwise_or', 'bitwise_xor', 'gcd', 'lcm', 'hypot', 'logaddexp', 'logaddexp2'}   # (a.b).c = a.(b.c)
_RUNS = {'add': 0, 'multiply': 1, 'maximum': 2, 'minimum': 3}
_ORDER = ('equal', 'not_equal', 'less', 'less_equal', 'greater', 'greater_equal')
_BOOL = ('logical_and', 'logical_or', 'logical_xor')


def _store(out, r, where):
    """r into out, where asked; out itself is the answer"""
    r = _np.asarray(r)
    if _np.broadcast_shapes(r.shape, out.shape) != tuple(out.shape): raise ValueError(f'non-broadcastable output operand with shape {tuple(out.shape)} doesn\'t match the broadcast shape {_np.broadcast_shapes(r.shape, out.shape)}')
    if r.dtype != out.dtype and not _np.can_cast(r.dtype, out.dtype, 'same_kind'): raise TypeError(f'Cannot cast output from dtype {str(r.dtype)!r} to dtype {str(out.dtype)!r} with casting rule \'same_kind\'')
    _np.copyto(out, r, where=where); return out


_PLAIN = frozenset((_np._NDArray, float, int, bool))      # argument types no special array kind hides behind


class ufunc:
    """An element-wise function with NumPy's options"""

    def __init__(self, f, name, nin):
        self._f, self.__name__, self.nin, self.nout, self.identity = f, name, nin, 2 if name in _PAIRS else 1, _IDENTITY.get(name)
        self.nargs, self.__doc__, self.__qualname__, self.__module__, self.__wrapped__ = nin + self.nout, f.__doc__, name, 'vectorphile.numpy', f

    def __call__(self, *a, out=None, where=True, dtype=None, casting=None, order=None, subok=None, **k):
        if len(a) > self.nin:                                   # np.add(a, b, out)
            if out is not None or len(a) > self.nargs: raise TypeError(f'{self.__name__}() takes from {self.nin} to {self.nargs} positional arguments but {len(a)} were given')
            a, out = a[:self.nin], a[self.nin:]
        if a[0].__class__ not in _PLAIN or (len(a) > 1 and a[1].__class__ not in _PLAIN):     # not just native arrays and numbers
            if _b.any(type(v) in _np._xt.UFUNC_TYPES for v in a):                            # dates, records, matrices
                r = _np._xt.ufunc_call(self.__name__, a)
                if out is None: return r
                out[...] = r; return out
            if _b.any(type(v) in _np._complex._masked[0] for v in a):
                r = _np._complex.masked_call(self.__name__, a, k)
                if out is None and where is True and dtype is None: return r
                raise NotImplementedError(f'{self.__name__} of masked arrays takes no out, where or dtype')
        if dtype is not None: a = tuple(_np.asarray(v).astype(dtype) for v in a)
        r = self._f(*a, **k)
        if out is None and where is True: return r
        if self.nout == 1:
            if type(out) is tuple: out, = out
            if out is None: s = _np.asarray(r); out = _np.zeros(_np.broadcast_shapes(s.shape, _np.shape(where)), dtype=s.dtype)
            return _store(out, r, where)
        return tuple(p if o is None else _store(o, p, where) for p, o in zip(r, out if out is not None else (None,) * self.nout))

    def __repr__(self): return f"<ufunc '{self.__name__}'>"
    def __reduce__(self): return _named, (self.__name__,)

    def _two(self, what):
        if self.nin != 2 or self.nout != 1: raise ValueError(f'{what} only supported for binary functions returning a single value')

    def _values(self, a, dtype):
        a = _np.asarray(a)
        if dtype is not None: return a.astype(dtype)
        if self.__name__ in ('add', 'multiply') and (a.dtype.kind == 'b' or a.dtype.kind in 'iu' and a.dtype.itemsize < 8): return a.astype('uint64' if a.dtype.kind == 'u' else 'int64')
        return a.astype('bool') if self.__name__ in _BOOL else a

    def reduce(self, array, axis=0, dtype=None, out=None, keepdims=False, initial=None, where=True):
        self._two('reduce'); a = self._values(array, dtype); axes = tuple(range(a.ndim)) if axis is None else tuple(v + a.ndim if v < 0 else v for v in (axis if isinstance(axis, tuple) else (axis,)))
        if a.ndim and _b.any(not 0 <= v < a.ndim for v in axes): raise _np.exceptions.AxisError(axis, a.ndim)
        if len(axes) > 1 and (self.__name__ not in _CHAIN or self.__name__ == 'lcm'): raise ValueError(f"reduction operation '{self.__name__}' is not reorderable, so at most one axis may be specified")
        if self.__name__ in _ORDER and a.dtype.kind != 'b': raise TypeError(f'No loop matching the specified signature and casting was found for ufunc {self.__name__}')
        start = initial if initial is not None else self.identity
        if where is not True:
            if start is None: raise ValueError(f"reduction operation '{self.__name__}' does not have an identity, so to use a where mask one has to specify 'initial'")
            a = _np.where(_np.asarray(where), a, _np.asarray(start).astype(a.dtype))
        r = self._reduce(a, axes, start) if a.ndim else a
        if initial is not None: r = self._f(r, _np.asarray(initial).astype(a.dtype))
        if keepdims and a.ndim: r = _np.asarray(r).reshape(tuple(1 if i in axes else n for i, n in enumerate(a.shape)))
        if out is not None: return _store(out[0] if type(out) is tuple else out, r, True)
        return r.item() if hasattr(r, 'item') and getattr(r, 'ndim', 1) == 0 else r

    def _reduce(self, a, axes, start):
        n, fast = self.__name__, {'add': _np.sum, 'multiply': _np.prod, 'maximum': _np.max, 'minimum': _np.min, 'logical_and': _np.all, 'logical_or': _np.any}
        if not axes: return a
        if n in fast and 0 not in a.shape: r = fast[n](a, axis=axes[0] if len(axes) == 1 else axes); return r if hasattr(r, 'dtype') else _np.asarray(r, dtype='bool' if n in _BOOL else a.dtype)
        rest = [i for i in range(a.ndim) if i not in axes]; x = a.transpose((*axes, *rest)).reshape((-1, *(a.shape[i] for i in rest)) if a.size else (_np.prod([a.shape[i] for i in axes], dtype='int64').item(), *(a.shape[i] for i in rest)))
        if not x.shape[0]:
            if start is None: raise ValueError(f'zero-size array to reduction operation {n} which has no identity')
            return _np.full(x.shape[1:], start, dtype=x.dtype)
        if n not in _CHAIN:
            r = x[0]
            for i in range(1, x.shape[0]): r = self._f(r, x[i])
            return r
        while x.shape[0] > 1:                                   # in pairs: as many calls as the number of times the length can be halved
            m = x.shape[0] // 2; y = _np.asarray(self._f(x[:m], x[m:2 * m])); x = y if x.shape[0] == 2 * m else _np.concatenate([y, x[2 * m:].astype(y.dtype)], axis=0)
        r = x[0]; return r if hasattr(r, 'dtype') else _np.asarray(r, dtype=x.dtype)

    def accumulate(self, array, axis=0, dtype=None, out=None):
        self._two('accumulate'); a = self._values(array, dtype)
        if not a.ndim: raise TypeError('cannot accumulate on a scalar')
        n = self.__name__
        if n == 'add': r = _np.cumsum(a, axis=axis)
        elif n == 'multiply': r = _np.cumprod(a, axis=axis)
        else:
            x = _np.moveaxis(a, axis, 0); step = 1
            if n in _CHAIN:                                     # after each round every value covers twice as many before it
                while step < x.shape[0]: y = _np.asarray(self._f(x[:-step], x[step:])); x = _np.concatenate([x[:step].astype(y.dtype), y], axis=0); step *= 2
            elif x.shape[0]:
                rows = [x[0]]
                for i in range(1, x.shape[0]): rows.append(_np.asarray(self._f(rows[-1], x[i])))
                x = _np.stack([v.astype(rows[-1].dtype) for v in rows], axis=0)
            r = _np.moveaxis(x, 0, axis)
        return r if out is None else _store(out[0] if type(out) is tuple else out, r, True)

    def reduceat(self, array, indices, axis=0, dtype=None, out=None):
        self._two('reduceat'); a = self._values(array, dtype); x = _np.moveaxis(a, axis, 0); op = _RUNS.get(self.__name__)
        if op is not None and x.size and x.dtype.kind in 'fiub' and (x.dtype != 'uint64' or op < 2) and isinstance(x, _np._NDArray):
            real = x.dtype.kind == 'f'; b = _np._S.reduceat(x.astype('float64' if real else 'int64').contiguous()._get_buf(), _np.asarray(indices).reshape(-1).astype('int64').contiguous()._get_buf(), x.size // x.shape[0], op, real)
            r = _np.moveaxis(_np.frombuffer(b, dtype='float64' if real else 'int64').reshape((-1, *x.shape[1:])).astype(x.dtype), 0, axis); return r if out is None else _store(out[0] if type(out) is tuple else out, r, True)
        ix = [int(v) for v in _np.asarray(indices).tolist()]; n = x.shape[0]
        if not ix: r = _np.moveaxis(x[:0], 0, axis); return r if out is None else _store(out[0] if type(out) is tuple else out, r, True)
        for i in ix:
            if not 0 <= i < n: raise IndexError(f'index {i} out-of-bounds in {self.__name__}.reduceat [0, {n})')
        r = _np.stack([_np.asarray(self._reduce(x[i:j], (0,), None)) if j > i else x[i] for i, j in zip(ix, [*ix[1:], n])], axis=0); r = _np.moveaxis(r if self.__name__ in _BOOL else r.astype(x.dtype), 0, axis)
        return r if out is None else _store(out[0] if type(out) is tuple else out, r, True)

    def outer(self, A, B, **k):
        self._two('outer'); a, b = _np.asarray(A), _np.asarray(B); return self(a.reshape(a.shape + (1,) * b.ndim), b, **k)

    def at(self, a, indices, b=None):
        """a[indices] = f(a[indices], b), with an index that comes twice counted twice"""
        if self.nout != 1: raise ValueError('at only supported for functions returning a single value')
        flat = _np.asarray(_np.arange(a.size).reshape(a.shape)[indices]); shape = flat.shape; flat = flat.reshape(-1); v = None if self.nin == 1 else _np.broadcast_to(_np.asarray(b), shape).reshape(-1)
        if not flat.size: return
        x = a.reshape(-1); order = _np.argsort(flat, kind='stable'); s = flat[order]; first = _np.concatenate([_np.array([True]), s[1:] != s[:-1]])
        if bool(first.all()): r = x[flat]; x[flat] = _np.asarray(self._f(r) if v is None else self._f(r, v)).astype(a.dtype)
        elif self.__name__ in ('add', 'subtract') and a.dtype.kind in 'fiu' and v.dtype.kind in 'fiub' and (a.dtype.kind == 'f' or v.dtype.kind != 'f'):
            c = _np.concatenate([_np.zeros(1, dtype='float64' if a.dtype.kind == 'f' else 'int64'), _np.cumsum(v[order].astype('float64' if a.dtype.kind == 'f' else 'int64'))]) if a.dtype.kind != 'f' else None
            start = _np.flatnonzero(first); u = s[start]
            total = c[_np.concatenate([start[1:], _np.array([s.size])])] - c[start] if c is not None else _np.bincount(_np.cumsum(first.astype('int64')) - 1, weights=v[order].astype('float64'))
            x[u] = (x[u] + total if self.__name__ == 'add' else x[u] - total).astype(a.dtype)
        else:                                                   # one round for each repetition
            place = _np.arange(s.size); nth = place - _np.maximum.accumulate(_np.where(first, place, 0))
            by = _np.argsort(nth, kind='stable'); ends = _np.cumsum(_np.bincount(nth)).tolist()
            for i, j in zip([0, *ends[:-1]], ends): k = by[i:j]; u = s[k]; x[u] = _np.asarray(self._f(x[u]) if v is None else self._f(x[u], v[order[k]])).astype(a.dtype)
        a[...] = x.reshape(a.shape)


def _named(name): return getattr(_np, name)


def install(ns):
    made = {}
    for names, nin in ((_ONE, 1), (_TWO, 2)):
        for n in names:
            f = ns.get(n)
            if f is None or isinstance(f, ufunc): continue
            u = made.get(id(f))                                 # absolute is abs
            if u is None: u = made[id(f)] = ufunc(f, {'absolute': 'absolute', 'abs': 'absolute'}.get(n, n), nin)
            ns[n] = u
    ns['ufunc'] = ufunc
