"""NDArray: the n-dimensional array everything else is built on.

Storage, views, arithmetic with PyTorch's type rules, reductions, matrix products and basic subscripts are the C base type
`_vp_core.ArrayBase` (csrc/vp_array.h). This module adds the methods that are easier to say in Python and the functions
that make arrays. NumPy is not needed; its arrays are understood when the program uses it.
"""
from __future__ import annotations
import array as _array
import builtins as _b
import itertools
import math
import operator
import sys
from itertools import chain

from vectorphile._core._load import C as _C
from vectorphile._core.dtypes import _DType, _HALF, _KERNEL_CODES, _SIZES, _TYPECODES, _resolve_dtype
from vectorphile._core import arith as _A
from vectorphile._core.arith import fn as _fn, reduce as _reduce, unary as _unary
from vectorphile._core.indexing import broadcast_shapes as _broadcast_shapes, getitem as _getitem, nonzero as _nonzero, setitem as _setitem

_F32, _F64, _I64, _BOOL = _DType('float32'), _DType('float64'), _DType('int64'), _DType('bool')
_CODES = {name: code for code, name in _KERNEL_CODES.items()}


class Flags:
    """How an array lies in memory, asked as in NumPy: a.flags.c_contiguous or a.flags['C_CONTIGUOUS']."""
    __slots__ = ('c_contiguous', 'f_contiguous', 'owndata', 'writeable', 'aligned', 'writebackifcopy')
    _SHORT = {'C': 'c_contiguous', 'F': 'f_contiguous', 'O': 'owndata', 'W': 'writeable', 'A': 'aligned', 'X': 'writebackifcopy',
              'CONTIGUOUS': 'c_contiguous', 'FORTRAN': 'f_contiguous'}

    def __init__(self, shape, strides, own=True):
        def packed(axes):
            step = 1
            for i in axes:
                if shape[i] != 1 and strides[i] != step:
                    return False
                step *= shape[i]
            return True
        empty, n = 0 in shape, len(shape)
        self.c_contiguous = empty or packed(range(n - 1, -1, -1))
        self.f_contiguous = empty or packed(range(n))
        self.owndata, self.writeable, self.aligned, self.writebackifcopy = own, True, True, False

    @property
    def contiguous(self): return self.c_contiguous
    @property
    def forc(self): return self.c_contiguous or self.f_contiguous
    @property
    def fnc(self): return self.f_contiguous and not self.c_contiguous

    def __getitem__(self, key):
        name = self._SHORT.get(key, str(key).lower())
        if name not in self.__slots__ and name not in ('fnc', 'forc'):
            raise KeyError('Unknown flag')
        return getattr(self, name)

    def __repr__(self):
        return '\n'.join(f'  {k.upper()} : {getattr(self, k)}' for k in self.__slots__)


class NDArray(_C.ArrayBase):
    """An n-dimensional array. NDArray(buffer, shape, strides=None, dtype='float32', offset=0) wraps an array.array."""
    __slots__ = ()
    __array_priority__ = 1000                                  # NumPy leaves operators with an NDArray to the NDArray
    __hash__ = None

    @staticmethod
    def itemsize_of(dtype) -> int:
        return _resolve_dtype(dtype).itemsize

    @property
    def flags(self): return Flags(self.shape, self.strides)

    # ── as a complex number ──
    def __complex__(self): return complex(self.item())
    @property
    def real(self): return self
    @real.setter
    def real(self, v): self[...] = v
    @property
    def imag(self): return zeros(self.shape, self.dtype)
    def conj(self): return self
    conjugate = conj

    # ── contents ──
    def to_flat_list(self) -> list:
        return self._get_buf().tolist()

    def _to_list(self):
        return self.to_flat_list()

    def _iter_indices(self):
        return itertools.product(*map(range, self.shape))

    def _flat_idx(self, idx) -> int:
        """Position of an element in _get_buf()."""
        return sum(i * s for i, s in zip(idx, _c_strides(self.shape)))

    def numpy(self):
        """A NumPy array on the same memory (a copy for bfloat16, which NumPy lacks)."""
        import numpy as np
        return np.asarray(self.astype('float32') if self.dtype == 'bfloat16' else self)

    def __array__(self, dtype=None, copy=None):
        import numpy as np
        a = np.frombuffer(self._get_buf(), dtype='bool' if self.dtype == 'bool' else self._get_buf().typecode, count=self.size).reshape(self.shape)
        return a.astype(dtype) if dtype is not None and a.dtype != dtype else a.copy() if copy else a

    def tobytes(self):
        """The elements' bytes, in row order."""
        m = memoryview(self._codes() if self.dtype in _HALF else self._get_buf())
        return m[:self.size].tobytes()

    @classmethod
    def _from_numpy(cls, a):
        return from_numpy(a)

    def __reduce__(self):
        return _rebuild, (self._codes(), self.shape, str(self.dtype))

    def __copy__(self): return self.copy()
    def __deepcopy__(self, memo): return self.copy()

    def __repr__(self):
        return f"NDArray({_text(self)}, shape={self.shape}, dtype={self.dtype})"

    def __format__(self, spec):
        return format(self.item(), spec) if self.size == 1 and spec else format(repr(self), spec)

    def __index__(self):
        if self.dtype.kind not in 'iu': raise TypeError("only integer arrays with one element can be used as an index")
        return int(self)

    def __contains__(self, value):
        return _b.bool((self == value).any())

    def __divmod__(self, other): return self // other, self % other
    def __round__(self, digits=None): return self.round(digits or 0)

    # ── shape ──
    def flatten(self): return self.copy().reshape(-1)
    def ravel(self): return self.reshape(-1)

    def squeeze(self, axis=None):
        shape = self.shape
        if axis is None: return self.reshape(tuple(s for s in shape if s != 1))
        drop = {_axis(a, len(shape)) for a in (axis if isinstance(axis, (tuple, list)) else (axis,))}
        return self.reshape(tuple(s for i, s in enumerate(shape) if i not in drop or s != 1))

    def unsqueeze(self, axis):
        shape = list(self.shape)
        for a in sorted(_axis(a, len(shape) + (len(axis) if isinstance(axis, (tuple, list)) else 1)) for a in (axis if isinstance(axis, (tuple, list)) else (axis,))):
            shape.insert(a, 1)
        return self.reshape(tuple(shape))

    expand_dims = unsqueeze

    def swapaxes(self, a, b):
        order = list(range(self.ndim))
        a, b = _axis(a, self.ndim), _axis(b, self.ndim)
        order[a], order[b] = order[b], order[a]
        return self.transpose(order)

    def broadcast_to(self, shape):
        return _C.expand(self, shape)

    def astype(self, dtype, copy=True):
        if dtype is self.dtype and not copy: return self
        try: dtype = _resolve_dtype(dtype)
        except TypeError:                                      # text or objects (astype(str)): vectorphile.numpy's ObjectArray
            from vectorphile import numpy as _vnp
            if _vnp._ext_dtype(dtype) is not None: return _vnp._xt.astype(self, dtype)
            try: kind = _vnp._dtype_name(dtype)
            except TypeError: kind = None
            if kind in ('str', 'object'): return _vnp.array(self, kind)
            raise
        if dtype.is_complex: return ComplexNDArray.from_real(self, dtype)
        return self if dtype is self.dtype and not copy else _C.cast(self, dtype)

    # ── reductions ──
    def sum(self, axis=None, keepdims=False, **kw): return _reduce(_A.SUM, self, axis, keepdims)
    def prod(self, axis=None, keepdims=False, **kw): return _reduce(_A.PROD, self, axis, keepdims)
    def mean(self, axis=None, keepdims=False, **kw): return _reduce(_A.MEAN, self, axis, keepdims)
    def all(self, axis=None, keepdims=False, **kw): return _reduce(_A.ALL, self, axis, keepdims)
    def any(self, axis=None, keepdims=False, **kw): return _reduce(_A.ANY, self, axis, keepdims)

    def _scalar(self, op, axis, keepdims, ddof=0):
        r = _reduce(op, self, axis, keepdims, ddof)
        return r.item() if axis is None and not keepdims else r

    def max(self, axis=None, keepdims=False, **kw): return self._scalar(_A.AMAX, axis, keepdims)
    def min(self, axis=None, keepdims=False, **kw): return self._scalar(_A.AMIN, axis, keepdims)
    def argmax(self, axis=None, keepdims=False): return self._scalar(_A.ARGMAX, axis, keepdims)
    def argmin(self, axis=None, keepdims=False): return self._scalar(_A.ARGMIN, axis, keepdims)
    def var(self, axis=None, keepdims=False, ddof=0): return self._scalar(_A.VAR, axis, keepdims, ddof)
    def std(self, axis=None, keepdims=False, ddof=0): return self._scalar(_A.STD, axis, keepdims, ddof)

    def cumsum(self, axis=None): return _cumulative(self, axis, 0)
    def cumprod(self, axis=None): return _cumulative(self, axis, 1)
    def nonzero(self): return _nonzero(self)

    def argsort(self, axis=-1, descending=False):
        x, back = _last(self, axis)
        n = x.shape[-1] if x.ndim else 1
        out = _C.buf('q', x.size)
        if x.size: _C.argsort_rows(x._get_buf(), out, _stored(x), x.size // n, n, _b.int(descending))
        return back(NDArray(out, x.shape, None, _I64))

    def sort(self, axis=-1, descending=False):
        """A sorted copy."""
        if self.ndim == 0: return self.copy()
        x, back = _last(self, axis)
        n, code = x.shape[-1], _CODES[x.dtype]
        idx, out = x.argsort(-1, descending)._buf, _C.buf(code, x.size)
        if x.size: _C.index_rows(x._codes(), idx, out, _STORED[code], x.size // n, n, n, 0)
        return back(NDArray(out, x.shape, None, x.dtype))

    def take(self, indices, axis=None):
        x = self.reshape(-1) if axis is None else self
        i = _A.operand(getattr(indices, '_data', indices)) if not isinstance(indices, int) else indices
        return x[(slice(None),) * _axis(axis or 0, x.ndim) + (i,)]

    def repeat(self, repeats, axis=None):
        x = self.reshape(-1) if axis is None else self
        ax = _axis(axis or 0, x.ndim); n = x.shape[ax]
        if isinstance(repeats, int): return x.take(arange(n).reshape(n, 1).broadcast_to((n, repeats)).reshape(-1), ax)
        r = [int(v) for v in getattr(repeats, 'tolist', lambda: repeats)()]
        if len(r) == 1: r *= n
        if len(r) != n: raise ValueError(f"{len(r)} repeats for an axis of length {n}")
        return x.take(from_nested(list(chain.from_iterable([i] * k for i, k in enumerate(r)))).astype(_I64), ax)

    # ── elements ──
    def clip(self, a_min=None, a_max=None):
        if isinstance(a_min, (int, float)) and isinstance(a_max, (int, float)) and self.dtype.is_floating_point: return _fn('clamp', self, a_min, a_max)
        x = self
        if a_min is not None: x = _A.binary(_A.MAX, x, a_min)
        if a_max is not None: x = _A.binary(_A.MIN, x, a_max)
        return x.copy() if x is self else x

    def round(self, decimals=0):
        if not self.dtype.is_floating_point: return self.copy()
        if not decimals: return _fn('round', self)
        scale = 10.0 ** _b.abs(decimals)
        return _fn('round', self * scale) / scale if decimals > 0 else _fn('round', self / scale) * scale

    def erf(self): return _fn('erf', self)
    def abs(self): return _fn('abs', self)
    def sqrt(self): return _fn('sqrt', self)
    def exp(self): return _fn('exp', self)
    def log(self): return _fn('log', self)
    def conj(self): return self
    def dot(self, other): return _C.matmul(self, other)

    def diagonal(self, offset=0, axis1=0, axis2=1):
        """A view of the elements [i, i + offset] of two axes, which become the last axis."""
        nd = self.ndim
        a, b = _axis(axis1, nd), _axis(axis2, nd)
        rest = [i for i in range(nd) if i != a and i != b]
        x = self.transpose(rest + [a, b])
        m, n = x.shape[-2:]
        k = _b.max(0, _b.min(m, n - offset) if offset >= 0 else _b.min(m + offset, n))
        buf, st, off = x._geom()
        if k: off += offset * st[-1] if offset >= 0 else -offset * st[-2]
        return NDArray(buf, (*x.shape[:-2], k), (*st[:-2], st[-2] + st[-1]), self.dtype, off if k else 0)

    def trace(self, offset=0): return _b.float(self.diagonal(offset).sum())


def _axis(a, nd):
    a = operator.index(a)
    if not -nd <= a < _b.max(nd, 1): raise IndexError(f"axis {a} is out of range for {nd} axes")
    return a + nd if a < 0 else a


def _stored(x):
    return _STORED[_CODES[x.dtype]] if x.dtype not in _HALF else 'f'


_STORED = {c: {'e': 'H', 'E': 'H', '?': 'B'}.get(c, c) for c in _KERNEL_CODES}


def _last(x, axis):
    """x with the axis at the end, and the function that puts it back."""
    if x.ndim == 0: return x.reshape(1), lambda y: y.reshape(())
    a = _axis(axis, x.ndim)
    if a == x.ndim - 1: return x, lambda y: y
    return x.swapaxes(a, -1), lambda y: y.swapaxes(a, -1).copy()


def _cumulative(x, axis, op):
    """op: 0 sum, 1 product, 2 maximum, 3 minimum. Without an axis over all elements in order, in the shape of x."""
    shape = x.shape
    if x.dtype == 'bool' or x.dtype.kind in 'iu' and op < 2: x = x.astype(_I64)
    if axis is None: x = x.reshape(-1); axis = 0
    y, back = _last(x, axis)
    if y.dtype in _HALF: return _cumulative(x.astype(_F32), axis, op).astype(x.dtype).reshape(shape)
    code = _CODES[y.dtype]; n = y.shape[-1]
    out = _C.buf(code, y.size)
    if y.size: _C.cum_rows(y._get_buf(), out, code, y.size // n, n, op)
    return back(NDArray(out, y.shape, None, y.dtype)).reshape(shape)


def _text(a, edge=3, limit=1000):
    if a.dtype.is_floating_point:
        form = lambda v: '%.4f' % v if v == v and (v == 0 or 1e-4 <= _b.abs(v) < 1e7) else '%.4e' % v if math.isfinite(v) else str(v)
    else: form = str
    full = a.size <= limit
    def show(x, pad):
        if not isinstance(x, NDArray): return form(x)
        if x.ndim == 0: return form(x.item())
        n = x.shape[0]
        parts = [show(x[i], pad + 1) for i in range(n)] if full or n <= 2 * edge else [show(x[i], pad + 1) for i in range(edge)] + ['...'] + [show(x[i], pad + 1) for i in range(n - edge, n)]
        return '[' + (', ' if x.ndim == 1 else ',\n' + ' ' * pad).join(parts) + ']'
    return show(a, 9) if a._cuda_buf is None else '<device memory>'


def _rebuild(buf, shape, dtype):
    return NDArray(buf, shape, None, dtype)


# ── making arrays ──────────────────────────────────────────────────────────────────────────────────

def array(data, dtype=None, copy=True) -> NDArray:
    """An array from an array, a number or nested lists. Python numbers become float32 unless a dtype is given; arrays of any
    library keep their type."""
    data = getattr(data, '_data', data) if not isinstance(data, NDArray) else data                     # Tensor
    if isinstance(data, ComplexNDArray): return data if dtype is None or _resolve_dtype(dtype).is_complex else data.real.astype(dtype)
    if isinstance(data, NDArray):
        if dtype is None or _resolve_dtype(dtype) is data.dtype: return data.copy() if copy else data
        return data.astype(dtype)
    if isinstance(data, (int, float)):
        return full((), data, dtype or _F32)
    np = sys.modules.get('numpy')
    if np is not None and isinstance(data, (np.ndarray, np.generic)):
        data = np.asarray(data)
        if data.dtype.kind in 'c': return ComplexNDArray(from_numpy(data.real), from_numpy(data.imag), 'complex128' if data.dtype.itemsize == 16 else 'complex64')
        a = from_numpy(data)
        return a if dtype is None else a.astype(dtype, copy=False)
    if type(data).__module__.partition('.')[0] == 'torch': return array(data.detach().cpu().numpy(), dtype)
    if isinstance(data, (_array.array, bytes, bytearray, memoryview)):
        data = data if isinstance(data, _array.array) else memoryview(data)
        code = data.typecode if isinstance(data, _array.array) else data.format
        code = {'l': 'q' if _array.array('l').itemsize == 8 else 'i', 'L': 'Q' if _array.array('L').itemsize == 8 else 'I'}.get(code, code)
        shape = (len(data),) if isinstance(data, _array.array) else data.shape
        a = NDArray(bytes(data), shape, None, _KERNEL_CODES[code])
        return a if dtype is None else a.astype(dtype, copy=False)
    if hasattr(data, 'to_flat_list'): return _from_flat(data.to_flat_list(), tuple(data.shape), _resolve_dtype(dtype or str(data.dtype)))
    if not isinstance(data, (list, tuple, range)):
        if hasattr(data, '__array__'): return array(data.__array__(), dtype)
        if hasattr(data, '__float__'): return full((), float(data), dtype or _F32)
        data = list(data)
    try: return from_nested(data, _resolve_dtype(dtype))
    except TypeError:
        if dtype is None: return from_nested(data, _DType('complex64'))      # complex numbers
        raise


def from_nested(data, dtype=None) -> NDArray:
    """Nested lists as an array. Without a dtype: int64 for integers, bool for booleans, else float32."""
    if type(data) is range: a = NDArray(_array.array('q', data), (len(data),), None, _I64); return a if dtype is None else a.astype(dtype, copy=False)
    shape, flat = [len(data)], data
    while flat:
        first = flat[0]
        if not isinstance(first, (list, tuple, range)):
            if isinstance(first, (int, float)) or not (hasattr(first, 'shape') or hasattr(first, '_data')): break
            parts = [array(v, dtype) if dtype is not None else _natural(v) for v in flat]                       # rows that are arrays themselves
            if any(p.shape != parts[0].shape for p in parts): raise ValueError("cannot make an array from parts of different shapes")
            kind = parts[0].dtype if all(p.dtype is parts[0].dtype for p in parts) else _F32
            return _join(parts, kind).reshape((*shape, *parts[0].shape))
        n = len(first)
        for row in flat:
            if not isinstance(row, (list, tuple, range)) or len(row) != n: raise ValueError(f"rows of different lengths: an array needs {n} elements in each")
        shape.append(n); flat = list(chain.from_iterable(flat))
    if dtype is None:
        kinds = set(map(type, flat))
        if flat and kinds == {_b.bool}: dtype = _BOOL
        else: dtype = _I64 if flat and kinds <= {_b.bool, int} else _F32
    return _from_flat(flat, tuple(shape), dtype)


def _natural(v):
    v = getattr(v, '_data', v)
    return v if isinstance(v, NDArray) else _A.operand(v)


def _from_flat(flat, shape, dtype) -> NDArray:
    if dtype.is_complex:
        part = _F64 if dtype == 'complex128' else _F32
        flat = [_b.complex(v) for v in flat]
        return ComplexNDArray(_from_flat([v.real for v in flat], shape, part), _from_flat([v.imag for v in flat], shape, part), dtype)
    if dtype in _HALF: return _from_flat(flat, shape, _F32).astype(dtype)
    if dtype is _BOOL: flat = [1 if v else 0 for v in flat]
    try: buf = _array.array(_TYPECODES[dtype], flat)
    except TypeError: buf = _array.array(_TYPECODES[dtype], [_b.int(v) if dtype.kind in 'iu' else _b.float(v) for v in flat])
    return NDArray(buf, shape, None, dtype)


def _join(parts, dtype) -> NDArray:
    """The elements of several arrays one after the other."""
    parts = [p.astype(dtype, copy=False)._codes() for p in parts]
    out = _array.array(parts[0].typecode)
    for p in parts: out.extend(p) if p.typecode == out.typecode else out.frombytes(p.tobytes())
    return NDArray(out, (len(out),), None, dtype)


def from_numpy(a) -> NDArray:
    """A copy of a NumPy array."""
    import numpy as np
    a = np.asarray(a)
    name = a.dtype.name
    if name not in _TYPECODES:
        if a.dtype.kind == 'c': return array(a)
        if a.dtype.kind in 'f': a = a.astype('float64')                                                          # longdouble
        elif a.dtype.kind == 'O': return from_nested(a.reshape(-1).tolist()).reshape(a.shape)
        else: raise TypeError(f"arrays of type {a.dtype} are not supported")
        name = a.dtype.name
    if not a.dtype.isnative: a = a.astype(a.dtype.newbyteorder('='))
    shape = a.shape
    return NDArray(memoryview(np.ascontiguousarray(a)).cast('B') if a.size else b'', shape, None, name)


def full(shape, fill_value, dtype=None) -> NDArray:
    if dtype is None: dtype = _BOOL if isinstance(fill_value, _b.bool) else _I64 if isinstance(fill_value, int) else _F32
    dtype = _resolve_dtype(dtype)
    if dtype.kind in 'iu' and isinstance(fill_value, float): fill_value = _b.int(fill_value)
    if not isinstance(fill_value, (int, float)): fill_value = fill_value.item()
    return _C.full(shape, fill_value, dtype)


def zeros(shape, dtype=_F32) -> NDArray: return _C.full(shape, 0, _resolve_dtype(dtype))
def ones(shape, dtype=_F32) -> NDArray: return _C.full(shape, 1, _resolve_dtype(dtype))


def empty(shape, dtype=_F32) -> NDArray:
    """An array with undefined contents."""
    return _C.full(shape, None, _resolve_dtype(dtype))


def eye(n, m=None, k=0, dtype=_F32) -> NDArray:
    a = zeros((n, n if m is None else m), dtype)
    d = a.diagonal(k)
    if d.size: d.fill(1)
    return a


def arange(start, stop=None, step=1, dtype=None) -> NDArray:
    if stop is None: start, stop = 0, start
    start, stop, step = (v.item() if hasattr(v, 'item') else v for v in (start, stop, step))
    ints = isinstance(start, int) and isinstance(step, int)
    dtype = _resolve_dtype(dtype or (_I64 if ints and isinstance(stop, int) else _F32))
    if step == 0: raise ValueError("arange: the step cannot be zero")
    n = _b.max(0, -((start - stop) // step)) if ints and isinstance(stop, int) else _b.max(0, math.ceil((stop - start) / step))
    return _C.arange(n, start, step, dtype)


def linspace(start, stop, num=50, endpoint=True, dtype=_F32) -> NDArray:
    start, stop, num = _b.float(start), _b.float(stop), _b.int(num)
    div = num - 1 if endpoint else num
    a = _C.arange(num, start, (stop - start) / div if div > 0 else 0.0, _F64)
    if endpoint and num > 1: a[num - 1] = stop
    return a.astype(dtype, copy=False)


def uniform(low, high, shape, dtype=_F32) -> NDArray:
    from vectorphile._core import rng
    return rng.uniform(low, high, shape, dtype)


def randn_nd(*shape, dtype=_F32) -> NDArray:
    from vectorphile._core import rng
    return rng.normal(0.0, 1.0, tuple(shape[0]) if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape, dtype)


# ── functions of arrays ────────────────────────────────────────────────────────────────────────────

def _of(name):
    def f(a): return _fn(name, a)
    f.__name__ = f.__qualname__ = name
    f.__doc__ = f"{name} of every element"
    return f


exp, log, sqrt, relu, sigmoid, silu, log1p, expm1, erf = map(_of, 'exp log sqrt relu sigmoid silu log1p expm1 erf'.split())
tanh_arr, abs_arr, sin_arr, cos_arr = map(_of, 'tanh abs sin cos'.split())
gelu = _of('gelu_tanh')


def matmul(a, b) -> NDArray: return _C.matmul(_A.operand(a), _A.operand(b))
def dot(a, b) -> float: return _b.float(_C.matmul(a.reshape(-1), b.reshape(-1)))
def norm_l2(a) -> float: return math.sqrt(dot(a, a)) if a.dtype == 'float64' else math.sqrt(dot(a.astype(_F64), a.astype(_F64)))


def zscore(a, eps=1e-8) -> NDArray:
    """(a - mean) / (std + eps)"""
    return (a - a.mean()) / (a.std() + eps)


def softmax(a, axis=-1, log=False) -> NDArray:
    """softmax along an axis, or its logarithm"""
    if a.dtype in _HALF: return softmax(a.astype(_F32), axis, log).astype(a.dtype)
    if a.dtype.kind != 'f': a = a.astype(_F32)
    x, back = _last(a, axis)
    if x.dtype is _F32:
        out = _C.buf('f', x.size); n = x.shape[-1]
        if x.size: (_C.log_softmax_rows_f32 if log else _C.softmax_rows_f32)(x._get_buf(), out, x.size // n, n)
        return back(NDArray(out, x.shape))
    x = x - _reduce(_A.AMAX, x, -1, True)
    e = _fn('exp', x); s = e.sum(-1, True)
    return back(x - _fn('log', s) if log else e / s)


def _np_softmax(a, axis): return softmax(a, axis)
def _np_log_softmax(a, axis): return softmax(a, axis, True)


def layer_norm(x, normalized_shape, weight=None, bias=None, eps=1e-5) -> NDArray:
    n = normalized_shape if isinstance(normalized_shape, int) else math.prod(normalized_shape)
    y = x.reshape(-1, n).astype(_F32, copy=False)
    out = _C.buf('f', y.size)
    _C.layer_norm_f32(y._get_buf(), out, None if weight is None else weight.astype(_F32, copy=False)._get_buf(), None if bias is None else bias.astype(_F32, copy=False)._get_buf(), y.shape[0], n, eps)
    return NDArray(out, x.shape).astype(x.dtype if x.dtype.is_floating_point else _F32, copy=False)


def rms_norm(x, weight=None, eps=1e-6) -> NDArray:
    n = x.shape[-1]
    y = x.astype(_F32, copy=False)
    out = _C.buf('f', y.size)
    _C.rms_norm_f32(y._get_buf(), out, None if weight is None else weight.astype(_F32, copy=False)._get_buf(), y.size // n, n, eps)
    return NDArray(out, x.shape).astype(x.dtype if x.dtype.is_floating_point else _F32, copy=False)


def _elementwise_unary(a, f, out_dtype=None):
    """f of every element: a kernel for the functions of the math module, else a loop."""
    name = _A.UNARY.get(f)
    if name is not None: r = _fn(name, a)
    else: r = _from_flat([f(v) for v in a.to_flat_list()], a.shape, _resolve_dtype(out_dtype or a.dtype))
    return r if out_dtype is None else r.astype(out_dtype, copy=False)


def _elementwise_binary(a, b, f, out_dtype=None):
    op = _A.BINARY.get(f)
    if op is not None: r = _A.binary(op, a, b)
    else:
        a, b = (x if isinstance(x, NDArray) else full((), x) if isinstance(x, (int, float)) else _A.operand(x) for x in (a, b))
        shape = _broadcast_shapes(a.shape, b.shape)
        r = _from_flat([f(x, y) for x, y in zip(_C.expand(a, shape).to_flat_list(), _C.expand(b, shape).to_flat_list())], shape, _resolve_dtype(out_dtype or a.dtype))
    return r if out_dtype is None else r.astype(out_dtype, copy=False)


_binary_op = _elementwise_binary


def _sign_scalar(x): return (x > 0) - (x < 0)
def _erf_scalar(x): return math.erf(x)
def _log_eps_scalar(x): return math.log(x + 1e-300)


_A.UNARY.update({_sign_scalar: 'sign', _erf_scalar: 'erf'})


# ── small helpers other modules use ────────────────────────────────────────────────────────────────

def _prod(shape): return math.prod(shape)


def _c_strides(shape):
    """Strides, in elements, of an array stored row by row."""
    out, n = [1] * len(shape), 1
    for i in range(len(shape) - 1, -1, -1): out[i] = n; n *= shape[i]
    return tuple(out)


def _broadcast_idx(idx, shape):
    return tuple(0 if s == 1 else i for i, s in zip(idx[len(idx) - len(shape):], shape))


def _broadcast_scalar(v, shape, dtype=_F32): return full(shape, v, dtype)
def _contiguous_buf(a): return a._get_buf()
def _is_basic_index(key):
    return all(k is None or k is Ellipsis or type(k) in (int, slice) for k in (key if type(key) is tuple else (key,)))


def _half_result(a, b):
    """The result type of an operation with a half precision operand, or None without one."""
    halves = [d for d in (a, b) if d in _HALF]
    if not halves: return None
    others = [d for d in (a, b) if d is not None and d not in _HALF and d.is_floating_point]
    return others[0] if others else halves[0] if len(set(halves)) == 1 else _F32


def _np_view(a): return a.numpy()


def _nd_from_numpy(a, dtype=None):
    r = from_numpy(a)
    return r if dtype is None else r.astype(dtype, copy=False)


_np_wrap = _nd_from_numpy


def _contig(r, dtype=None):
    import numpy as np
    r = np.asarray(r, dtype=dtype)
    return r if r.ndim == 0 else np.ascontiguousarray(r)


def where_c(cond, a, b): return _C.where(cond, a, b)


_C.setup(NDArray, {code: _DType(name) for code, name in _KERNEL_CODES.items()}, _A.operand, _resolve_dtype, _getitem, _setitem)

from vectorphile._core.complex import ComplexNDArray           # noqa: E402  (needs NDArray)


def __getattr__(name):
    if name in ('fft', 'ifft', 'fft2'):
        from vectorphile._core import fft as _fft
        return getattr(_fft, name)
    if name == '_npx':                                         # NumPy, for the modules that still ask for it here
        try: import numpy
        except ImportError: numpy = None
        return numpy
    if name == '_nd_einsum':
        from vectorphile.core.tensor import _nd_einsum
        return _nd_einsum
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
