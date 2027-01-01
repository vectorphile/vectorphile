"""vectorphile.numpy: NumPy's interface on vectorphile arrays, for code written against NumPy.

    import vectorphile.numpy as np

Numeric arrays are vectorphile NDArrays; text and mixed data are ObjectArrays (lists with an array's interface). The rules
follow NumPy where code tends to depend on them: Python ints become int64 and floats float64, full reductions return Python
numbers, np.unique/np.sort/np.argsort/np.where/np.percentile give what NumPy gives, .npy/.npz files are NumPy's format (files
written by either library load in the other). Arithmetic between arrays keeps vectorphile's (PyTorch's) promotion rules, so an
integer array divided by an integer is float32 here where NumPy gives float64: cast first where the precision matters.
"""
from __future__ import annotations

import builtins as _b
import io as _io
import math as _math
import struct as _struct
import zipfile as _zipfile
from array import array as _pyarray

from vectorphile._core import ndarray as _N
from vectorphile._core import ops as _O
from vectorphile._core import _vp_spm as _S

try:
    from vectorphile._core import _vp_core as _C
except ImportError:
    _C = None
from vectorphile._core.ndarray import NDArray as _NDArray
from vectorphile._core.dtypes import _DType
from vectorphile._core.complex import ComplexNDArray as _CArray


def _fromlist(vals, name):
    return _N.from_nested(vals, _DType(str(name)))

pi, e, inf, nan, newaxis = _math.pi, _math.e, float('inf'), float('nan'), None
NaN = NAN = nan
Inf = PINF = inf


# ===================================================================== types

class _ScalarMeta(type):
    """np.float64 & co: callable converters to Python numbers, dtype arguments, and isinstance checks on Python numbers."""
    def __instancecheck__(cls, obj):
        return cls._check(obj)

    def __call__(cls, v=0):
        return cls._conv(v)

    def __repr__(cls):
        return f"<class 'numpy.{cls.__name__}'>"


def _is_int(v): return isinstance(v, int) and not isinstance(v, bool) or isinstance(v, _NDArray) and v.ndim == 0 and v.dtype.kind in 'iu'
def _is_float(v): return isinstance(v, float) or isinstance(v, _NDArray) and v.ndim == 0 and v.dtype.kind == 'f'


def _scalar_type(name, conv, check, kind, abstract=False):
    return _ScalarMeta(name, (), {'_conv': staticmethod(conv), '_check': staticmethod(check), 'kind': kind, 'abstract': abstract,
                                  'name': name, '_dtname': None if abstract else name.rstrip('_')})


generic = _scalar_type('generic', lambda v: v, lambda v: isinstance(v, (int, float, bool, str)), 'O', True)
number = _scalar_type('number', lambda v: v, lambda v: _is_int(v) or _is_float(v), 'n', True)
integer = signedinteger = _scalar_type('integer', int, _is_int, 'i', True)
unsignedinteger = _scalar_type('unsignedinteger', int, lambda v: False, 'u', True)
floating = inexact = _scalar_type('floating', float, _is_float, 'f', True)
complexfloating = _scalar_type('complexfloating', complex, lambda v: isinstance(v, complex), 'c', True)
bool_ = _scalar_type('bool_', bool, lambda v: isinstance(v, bool), 'b')
str_ = unicode_ = _scalar_type('str_', str, lambda v: isinstance(v, str), 'U')
bytes_ = _scalar_type('bytes_', bytes, lambda v: isinstance(v, bytes), 'S')
object_ = _scalar_type('object_', lambda v: v, lambda v: True, 'O')
float64 = double = float_ = _scalar_type('float64', float, _is_float, 'f')
float32 = single = _scalar_type('float32', float, _is_float, 'f')
float16 = half = _scalar_type('float16', float, _is_float, 'f')
int64 = int_ = intp = _scalar_type('int64', int, _is_int, 'i')
int32 = intc = _scalar_type('int32', int, _is_int, 'i')
int16 = _scalar_type('int16', int, _is_int, 'i')
int8 = _scalar_type('int8', int, _is_int, 'i')
uint8 = ubyte = _scalar_type('uint8', int, _is_int, 'u')
uint16 = _scalar_type('uint16', int, _is_int, 'u')
uint32 = _scalar_type('uint32', int, _is_int, 'u')
uint64 = _scalar_type('uint64', int, _is_int, 'u')
complex64 = _scalar_type('complex64', complex, lambda v: isinstance(v, complex), 'c')
complex128 = cdouble = _scalar_type('complex128', complex, lambda v: isinstance(v, complex), 'c')
_NUMERIC = {'float64', 'float32', 'float16', 'bfloat16', 'int64', 'int32', 'int16', 'int8', 'uint8', 'uint16', 'uint32', 'uint64',
            'bool', 'complex64', 'complex128'}
_KIND = {'bool': 'b', 'str': 'U', 'object': 'O'}


class dtype:
    """A NumPy-style dtype: .kind ('f', 'i', 'u', 'b', 'U', 'O', 'c'), .name, .itemsize, .type; equal to its name and type."""
    __slots__ = ('name',)

    def __new__(cls, spec=None, *args, **kw):
        if cls is dtype and spec.__class__ is not type:
            alt = _ext_dtype(spec)
            if alt is not None:
                return object.__new__(alt)
        elif cls is dtype and _xt is not None and (spec is _xt.DT.datetime64 or spec is _xt.DT.timedelta64):
            return object.__new__(_xt.DT.TimeDtype)
        return object.__new__(cls)

    def __init__(self, spec, align=False, copy=False):
        self.name = _dtype_name(spec)

    @property
    def kind(self):
        n = self.name
        return _KIND.get(n) or ('f' if n.startswith(('float', 'bfloat')) else 'u' if n.startswith('uint') else 'i' if n.startswith('int')
                                else 'c' if n.startswith('complex') else 'O')

    @property
    def itemsize(self):
        n = self.name
        return 1 if n in ('bool', 'int8', 'uint8') else 2 if n in ('int16', 'uint16', 'float16', 'bfloat16') else \
            4 if n in ('int32', 'uint32', 'float32') else 16 if n == 'complex128' else 8

    @property
    def type(self):
        return globals().get({'bool': 'bool_', 'str': 'str_', 'object': 'object_'}.get(self.name, self.name), object_)

    char = property(lambda self: {'float64': 'd', 'float32': 'f', 'int64': 'q', 'int32': 'i', 'bool': '?', 'uint8': 'B', 'int8': 'b',
                                  'str': 'U', 'object': 'O'}.get(self.name, '?'))
    str = property(lambda self: _NPY_DESCR.get(self.name, '|O'))
    names = None

    def __eq__(self, other):
        try:
            return self.name == _dtype_name(other)
        except (TypeError, ValueError):
            return False

    def __hash__(self): return hash(self.name)
    def __str__(self): return self.name
    def __repr__(self): return f"dtype('{self.name}')"


_xt = None                       # the extension arrays (dates, structured arrays, np.matrix): set once _xt.py is loaded


def _ext_dtype(spec):
    return _xt.ext_dtype(spec) if _xt is not None else None


def _ext_array(obj, dtype, copy):
    return _xt.array(obj, dtype, copy) if _xt is not None else None


def _dtype_name(spec):
    if spec is None:
        return 'float64'
    if isinstance(spec, dtype):
        return spec.name
    if isinstance(spec, _ScalarMeta):
        if spec.abstract:
            raise TypeError(f'{spec.__name__} is an abstract type, not a dtype')
        return 'bool' if spec is bool_ else 'str' if spec in (str_, bytes_) else 'object' if spec is object_ else spec._dtname
    if spec is float: return 'float64'
    if spec is int: return 'int64'
    if spec is bool: return 'bool'
    if spec is str or spec is bytes: return 'str'
    if spec is object: return 'object'
    if spec is complex: return 'complex128'
    s = str(getattr(spec, 'name', spec))
    if s.startswith(('<U', '>U', '|U', 'U', '<S', '|S', 'S')) or s in ('str', 'unicode', 'str_', 'string'):
        return 'str'
    if s in ('O', '|O', 'object', 'object_'):
        return 'object'
    aliases = {'f8': 'float64', '<f8': 'float64', 'd': 'float64', 'float': 'float64', 'double': 'float64', 'f4': 'float32', '<f4': 'float32',
               'f': 'float32', 'i8': 'int64', '<i8': 'int64', 'int': 'int64', 'long': 'int64', 'i4': 'int32', '<i4': 'int32', 'i': 'int32',
               'u1': 'uint8', '|u1': 'uint8', 'B': 'uint8', 'i1': 'int8', '|i1': 'int8', 'b': 'int8', '?': 'bool', '|b1': 'bool',
               'b1': 'bool', 'bool_': 'bool', 'f2': 'float16', '<f2': 'float16', 'i2': 'int16', '<i2': 'int16', 'u2': 'uint16',
               'u4': 'uint32', 'u8': 'uint64', 'c8': 'complex64', 'c16': 'complex128', 'complex': 'complex128'}
    s = aliases.get(s, s)
    if s not in _NUMERIC:
        raise TypeError(f'data type {spec!r} not understood')
    return s


def issubdtype(arg, kind):
    k = dtype(arg).kind if not isinstance(arg, _ScalarMeta) or not arg.abstract else arg.kind
    want = kind.kind if isinstance(kind, _ScalarMeta) else dtype(kind).kind
    if kind is number:
        return k in 'iufc'
    if kind is integer:
        return k in 'iu'
    if kind is signedinteger:
        return k == 'i'
    if kind is floating or kind is inexact:
        return k == 'f' if kind is floating else k in 'fc'
    if kind is generic:
        return True
    if isinstance(kind, _ScalarMeta) and not kind.abstract:
        return dtype(arg) == kind
    return k == want


class _NDArrayMeta(type):
    def __instancecheck__(cls, obj):
        return isinstance(obj, (_NDArray, ObjectArray)) or (_xt is not None and isinstance(obj, _xt.ARRAYS))


class ndarray(metaclass=_NDArrayMeta):
    """isinstance(x, np.ndarray) holds for NDArrays and ObjectArrays; np.ndarray(shape) makes an uninitialized float64 array."""
    def __new__(cls, shape, dtype=float):
        return empty(shape, dtype)


# ===================================================================== text and mixed data

def _shape_of(nested):
    shape, x = [], nested
    while isinstance(x, (list, tuple)):
        shape.append(len(x))
        if not x:
            break
        x = x[0]
    return tuple(shape)


def _flat(nested, depth):
    if depth == 0:
        return [nested]
    out = []
    for v in nested:
        out.extend(_flat(v, depth - 1) if depth > 1 else [v])
    return out


class ObjectArray:
    """An array of Python objects (text labels, mixed values): NumPy's '<U' and object arrays, for the operations data code uses."""
    __array_priority__ = 1001

    def __init__(self, values, shape=None, kind='O'):
        self._v = list(values)
        self.shape = tuple(shape) if shape is not None else (len(self._v),)
        self._kind = kind

    # -- description
    @property
    def dtype(self): return dtype('str' if self._kind == 'U' else 'object')
    @property
    def ndim(self): return len(self.shape)
    @property
    def size(self): return len(self._v)
    @property
    def T(self): return self.transpose()
    def __len__(self): return self.shape[0] if self.shape else 0

    def __repr__(self):
        return f'array({self.tolist()!r}, dtype={self.dtype.name})'

    def _like(self, values, shape):
        return ObjectArray(values, shape, self._kind)

    # -- conversion
    def tolist(self):
        if self.ndim == 0:
            return self._v[0]
        if self.ndim == 1:
            return list(self._v)
        step = self.size // self.shape[0] if self.shape[0] else 0
        return [self._like(self._v[i * step:(i + 1) * step], self.shape[1:]).tolist() for i in range(self.shape[0])]

    def item(self, *i):
        return self._v[0] if not i else self[i[0] if len(i) == 1 else i]

    def astype(self, spec, copy=True):
        if _ext_dtype(spec) is not None:
            return _xt.astype(self, spec)
        name = _dtype_name(spec)
        if name == 'str':
            return ObjectArray([_text(v) for v in self._v], self.shape, 'U')
        if name == 'object':
            return ObjectArray(self._v, self.shape, 'O')
        conv = bool if name == 'bool' else float if name.startswith(('float', 'bfloat')) else int if name[0] in 'iu' else complex
        vals = [conv(_num(v)) if conv is not bool else bool(v) for v in self._v]
        return _fromlist(vals, name).reshape(self.shape) if vals else _N.zeros(self.shape, name)

    def copy(self): return self._like(self._v, self.shape)
    def ravel(self): return self._like(self._v, (self.size,))
    flatten = ravel

    def reshape(self, *shape):
        shape = shape[0] if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape
        shape = list(shape)
        if -1 in shape:
            known = _math.prod(s for s in shape if s != -1)
            shape[shape.index(-1)] = self.size // known if known else 0
        if _math.prod(shape) != self.size:
            raise ValueError(f'cannot reshape array of size {self.size} into shape {tuple(shape)}')
        return self._like(self._v, shape)

    def transpose(self, *axes):
        if self.ndim < 2:
            return self.copy()
        r, c = self.shape
        return self._like([self._v[i * c + j] for j in range(c) for i in range(r)], (c, r))

    # -- elements
    def __iter__(self):
        if self.ndim <= 1:
            return iter(self._v)
        return (self[i] for i in range(self.shape[0]))

    def _rows(self, key):
        """Positions along axis 0 for a key: int, slice, bool mask, int list/array."""
        n = self.shape[0]
        if isinstance(key, slice):
            return list(range(n))[key], False
        if isinstance(key, (int,)) and not isinstance(key, bool):
            k = key + n if key < 0 else key
            if not 0 <= k < n:
                raise IndexError(f'index {key} is out of bounds for axis 0 with size {n}')
            return [k], True
        if isinstance(key, _NDArray) and key.ndim == 0:
            return self._rows(int(key))
        keys = key.tolist() if hasattr(key, 'tolist') else list(key)
        if keys and isinstance(keys[0], bool) or (isinstance(key, _NDArray) and key.dtype == 'bool'):
            if len(keys) != n:
                raise IndexError(f'boolean index did not match indexed array along dimension 0; dimension is {n} but the index is {len(keys)}')
            return [i for i, k in enumerate(keys) if k], False
        return [int(k) + n if int(k) < 0 else int(k) for k in keys], False

    def __getitem__(self, key):
        if isinstance(key, tuple) and len(key) == 1:
            key = key[0]
        if self.ndim == 1 or not isinstance(key, tuple):
            rows, single = self._rows(key)
            if self.ndim == 1:
                return self._v[rows[0]] if single else self._like([self._v[i] for i in rows], (len(rows),))
            c = self.size // self.shape[0]
            vals = [v for i in rows for v in self._v[i * c:(i + 1) * c]]
            return self._like(vals, self.shape[1:] if single else (len(rows),) + self.shape[1:])
        if self.ndim == 2 and len(key) == 2:
            rows, rs = self._rows(key[0])
            cols, cs = self.T._rows(key[1])
            c = self.shape[1]
            vals = [self._v[i * c + j] for i in rows for j in cols]
            if rs and cs:
                return vals[0]
            return self._like(vals, (len(cols),) if rs else (len(rows),) if cs else (len(rows), len(cols)))
        raise IndexError(f'ObjectArray supports up to 2 dimensions in an index, got {key!r}')

    def __setitem__(self, key, value):
        if self.ndim != 1:
            raise IndexError('ObjectArray assignment supports 1-D arrays')
        rows, single = self._rows(key)
        if single:
            self._v[rows[0]] = value
            return
        vals = list(value) if isinstance(value, (list, tuple, ObjectArray, _NDArray)) else [value] * len(rows)
        for i, v in zip(rows, vals):
            self._v[i] = v

    # -- comparisons and arithmetic, element by element
    def _other(self, other):
        if isinstance(other, (ObjectArray, _NDArray)):
            ov = other._v if isinstance(other, ObjectArray) else other.reshape(-1).tolist()
            if len(ov) == 1 and self.size != 1:
                ov = ov * self.size
            if len(ov) != self.size:
                raise ValueError(f'operands could not be broadcast together with shapes {self.shape} {tuple(other.shape)}')
            return ov
        if isinstance(other, (list, tuple)):
            return list(other)
        return [other] * self.size

    def _cmp(self, other, op):
        vals = [op(a, b) for a, b in zip(self._v, self._other(other))]
        return _fromlist(vals, 'bool').reshape(self.shape) if vals else _N.zeros(self.shape, 'bool')

    def __eq__(self, o): return self._cmp(o, lambda a, b: a == b)
    def __ne__(self, o): return self._cmp(o, lambda a, b: a != b)
    def __lt__(self, o): return self._cmp(o, lambda a, b: a < b)
    def __le__(self, o): return self._cmp(o, lambda a, b: a <= b)
    def __gt__(self, o): return self._cmp(o, lambda a, b: a > b)
    def __ge__(self, o): return self._cmp(o, lambda a, b: a >= b)
    __hash__ = None

    def __add__(self, o): return self._like([a + b for a, b in zip(self._v, self._other(o))], self.shape)
    def __radd__(self, o): return self._like([b + a for a, b in zip(self._v, self._other(o))], self.shape)

    # -- reductions and searches used on labels
    def argsort(self, axis=-1, kind=None):
        return _fromlist(sorted(range(self.size), key=lambda i: _sort_key(self._v[i])), 'int64') if self.size else _N.zeros((0,), 'int64')

    def sort(self, axis=-1, kind=None):
        self._v.sort(key=_sort_key)

    def any(self): return _b.any(self._v)
    def all(self): return _b.all(self._v)
    def max(self, axis=None): return _b.max(self._v)
    def min(self, axis=None): return _b.min(self._v)

    def __array__(self, dtype=None, copy=None):
        import numpy
        return numpy.array(self.tolist(), dtype=dtype if dtype is not None else (str if self._kind == 'U' else object))


def _text(v):
    if isinstance(v, float) and v.is_integer() and False:
        return str(v)
    return v if isinstance(v, str) else str(v)


def _num(v):
    if isinstance(v, str):
        v = v.strip()
        try:
            return int(v)
        except ValueError:
            return float(v)
    return v


def _sort_key(v):
    # NumPy sorts NaN last; mixed types sort by text, as object arrays of strings do
    if isinstance(v, float) and v != v:
        return (2, 0)
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return (0, v)
    if isinstance(v, complex):
        return (2, 0) if v != v else (0, v.real, v.imag)
    return (1, str(v))


# ===================================================================== making arrays

def _infer(flat):
    """dtype name for a flat list of Python values, NumPy's way."""
    if not flat:
        return 'float64'
    kinds = set()
    for v in flat:
        if isinstance(v, bool):
            kinds.add('b')
        elif isinstance(v, int):
            kinds.add('i')
        elif isinstance(v, float):
            kinds.add('f')
        elif isinstance(v, complex):
            kinds.add('c')
        elif isinstance(v, str):
            kinds.add('U')
        elif isinstance(v, _NDArray) and v.ndim == 0:
            kinds.add('i' if v.dtype.kind == 'u' else v.dtype.kind)
        else:
            kinds.add('O')
    if kinds <= {'b'}:
        return 'bool'
    if 'O' in kinds or ('U' in kinds and len(kinds) > 1):
        return 'object'
    if kinds == {'U'}:
        return 'str'
    if 'c' in kinds:
        return 'complex128'
    if 'f' in kinds:
        return 'float64'
    return 'int64'


_BUFFER = {'b': 'int8', 'B': 'uint8', 'h': 'int16', 'H': 'uint16', 'i': 'int32', 'I': 'uint32', 'l': 'int32', 'L': 'uint32', 'q': 'int64', 'Q': 'uint64', 'f': 'float32', 'd': 'float64', '?': 'bool', 'n': 'int64', 'N': 'uint64'}


def _from_buffer(obj):
    """An array of a Python array, bytearray or memoryview: one copy of its memory, in its own type. None when it has another layout."""
    m = memoryview(obj); f = m.format.lstrip('@=<'); name = _BUFFER.get(f)
    if name is None or not m.c_contiguous or not m.nbytes: return None
    if f in 'lL' and m.itemsize == 8: name = 'int64' if f == 'l' else 'uint64'
    return frombuffer(m, name).reshape(m.shape)


def array(obj, dtype=None, copy=True, ndmin=0, order=None):
    r = _ext_array(obj, dtype, copy)
    if r is not None:
        if r.__class__ is not tuple:
            return r
        obj = r[0]
    if isinstance(obj, (_pyarray, memoryview, bytearray)):
        got = _from_buffer(obj); obj = obj if got is None else got
    name = _dtype_name(dtype) if dtype is not None else None
    if isinstance(obj, _CArray):
        if name and not name.startswith('complex'):
            if name in ('str', 'object'): return ObjectArray(obj.reshape(-1).tolist(), obj.shape, 'O')
            import warnings
            warnings.warn('Casting complex values to real discards the imaginary part', RuntimeWarning, stacklevel=2)
        out = obj.astype(name) if name and name != obj.dtype else obj.copy() if copy else obj
    elif name in ('complex64', 'complex128') and not isinstance(obj, (list, tuple, complex)) and not type(obj).__module__.startswith('numpy'):
        v = array(obj, None, copy); out = v.astype(name) if isinstance(v, _CArray) else _CArray.from_real(v, name) if isinstance(v, _NDArray) else array(v.tolist(), name)
    elif isinstance(obj, ObjectArray):
        out = obj.astype(name) if name else obj.copy() if copy else obj
    elif isinstance(obj, _NDArray):
        out = obj.astype(name) if name and name not in ('str', 'object') and obj.dtype != name else \
            ObjectArray([_text(v) if name == 'str' else v for v in obj.reshape(-1).tolist()], obj.shape, 'U' if name == 'str' else 'O') \
            if name in ('str', 'object') else (obj.copy() if copy else obj)
    elif hasattr(obj, '_data') and isinstance(getattr(obj, '_data'), (_NDArray, _CArray)):   # a Tensor
        out = array(obj._data, dtype, copy)
    elif hasattr(obj, 'to_numpy') and not isinstance(obj, (list, tuple)):          # Series / DataFrame
        out = array(obj.to_numpy(), dtype, copy)
    elif hasattr(obj, '_ndarray'):                                                   # a vectorphile.PIL image
        out = array(obj._ndarray(), dtype, False)
    elif type(obj).__module__ == 'numpy' or hasattr(obj, '__array_interface__'):
        import numpy
        a = numpy.asarray(obj)
        if a.dtype.kind in 'USO':
            out = ObjectArray(a.ravel().tolist(), a.shape, 'U' if a.dtype.kind in 'US' else 'O')
            out = out.astype(name) if name else out
        else:
            out = _N.array(a, name)
    else:
        if isinstance(obj, (set, frozenset, dict)):
            raise TypeError('array() needs a sequence, not a set or dict')
        if not isinstance(obj, (list, tuple, range, int, float, bool, complex, str)) and hasattr(obj, '__iter__'):
            obj = list(obj)
        if isinstance(obj, range):
            out = _N.arange(obj.start, obj.stop, obj.step, name or 'int64')
        elif isinstance(obj, (list, tuple)) and obj and _b.any(isinstance(v, (_NDArray, ObjectArray, _CArray)) for v in obj):
            out = stack([array(v) for v in obj]) if _b.all(hasattr(v, 'shape') and v.shape for v in obj) else array([v.tolist() if hasattr(v, 'tolist') else v for v in obj], dtype)
            out = out.astype(name) if name and out.dtype != name else out
        else:
            shape = _shape_of(obj) if isinstance(obj, (list, tuple)) else ()
            flat = _flat(obj, len(shape)) if shape else ([obj] if not isinstance(obj, (list, tuple)) else [])
            kind = name or _infer(flat)
            if kind in ('str', 'object'):
                out = ObjectArray([_text(v) if kind == 'str' else v for v in flat], shape, 'U' if kind == 'str' else 'O')
            elif not flat:
                out = zeros(shape, kind)
            else:
                if kind == 'bool':
                    vals = [bool(v) for v in flat]
                elif kind[0] in 'iu':
                    vals = [int(_num(v)) if not isinstance(v, float) else int(v) for v in flat]
                elif kind.startswith(('float', 'bfloat')):
                    vals = [float(_num(v)) if v is not None else nan for v in flat]
                else:
                    vals = flat
                out = _fromlist(vals, kind).reshape(shape)
    while ndmin and out.ndim < ndmin:
        out = out.reshape((1,) + tuple(out.shape))
    return out


def asarray(a, dtype=None, order=None):
    if dtype is None and isinstance(a, (_NDArray, ObjectArray, _CArray)):
        return a
    if dtype is not None and isinstance(a, _NDArray) and a.dtype == _dtype_name(dtype):
        return a
    return array(a, dtype, copy=False)


asanyarray = asarray


def frombuffer(buffer, dtype='float64', count=-1, offset=0):
    """A new array holding a copy of the buffer's bytes (numpy's shares them, read-only when the buffer is)."""
    import array as _a
    swap = isinstance(dtype, str) and dtype[:1] == '>'
    name = dtype.lstrip('<>=|') if isinstance(dtype, str) else _dtype_name(dtype)
    if len(name) == 2:
        name = {'u': 'uint', 'i': 'int', 'f': 'float', 'b': 'bool'}.get(name[0], '?') + ('' if name[0] == 'b' else str(8 * int(name[1])))
    code = {'uint8': 'B', 'bool': 'B', 'int8': 'b', 'uint16': 'H', 'int16': 'h', 'uint32': 'I', 'int32': 'i', 'uint64': 'Q', 'int64': 'q', 'float32': 'f', 'float64': 'd',
            'float16': 'H', 'bfloat16': 'H'}.get(name)
    if code is None:
        raise TypeError(f'frombuffer does not support dtype {dtype!r}')
    buf = _a.array(code)
    raw = memoryview(buffer).cast('B')[offset:]
    if count >= 0:
        if len(raw) < count * buf.itemsize:
            raise ValueError('buffer is smaller than requested size')
        raw = raw[:count * buf.itemsize]
    elif len(raw) % buf.itemsize:
        raise ValueError('buffer size must be a multiple of element size')
    buf.frombytes(raw)
    if swap:
        buf.byteswap()
    out = _NDArray(buf, (len(buf),), None, 'uint8' if name == 'bool' else name)
    return out != 0 if name == 'bool' else out


def ascontiguousarray(a, dtype=None):
    a = asarray(a, dtype)
    return a.contiguous() if isinstance(a, _NDArray) else a


def _shape(shape):
    return (int(shape),) if isinstance(shape, int) or (isinstance(shape, _NDArray) and shape.ndim == 0) else tuple(int(s) for s in shape)


def zeros(shape, dtype=float):
    if dtype is not float and _ext_dtype(dtype) is not None: return _xt.filled(shape, dtype)
    return _N.zeros(_shape(shape), _dtype_name(dtype))


def ones(shape, dtype=float):
    if dtype is not float and _ext_dtype(dtype) is not None: return _xt.filled(shape, dtype, ones=True)
    return _N.ones(_shape(shape), _dtype_name(dtype))


def empty(shape, dtype=float):
    if dtype is not float and _ext_dtype(dtype) is not None: return _xt.filled(shape, dtype)
    return _N.zeros(_shape(shape), _dtype_name(dtype))


def full(shape, fill_value, dtype=None):
    if dtype is not None and _ext_dtype(dtype) is not None: return _xt.filled(shape, dtype, fill_value)
    if _xt is not None and fill_value.__class__ in _xt._TIME_SCALARS: return _xt.filled(shape, fill_value.dtype, fill_value)
    if isinstance(fill_value, str) or (dtype is not None and _dtype_name(dtype) in ('str', 'object')):
        n = _math.prod(_shape(shape))
        return ObjectArray([fill_value] * n, _shape(shape), 'U' if isinstance(fill_value, str) else 'O')
    name = _dtype_name(dtype) if dtype is not None else _infer([fill_value])
    return _N.full(_shape(shape), fill_value, name)


def zeros_like(a, dtype=None): a = asarray(a); return zeros(a.shape, dtype or a.dtype)
def ones_like(a, dtype=None): a = asarray(a); return ones(a.shape, dtype or a.dtype)
def empty_like(a, dtype=None): return zeros_like(a, dtype)
def full_like(a, fill_value, dtype=None): a = asarray(a); return full(a.shape, fill_value, dtype or a.dtype)


def arange(start, stop=None, step=1, dtype=None):
    if _xt is not None and ((dtype is not None and _ext_dtype(dtype) is not None) or start.__class__ in _xt._TIME_SCALARS or start.__class__ is str):
        return _xt.DT.arange(start, stop, None if (step.__class__ is int and step == 1) else step, dtype)
    if stop is None:
        start, stop = 0, start
    name = _dtype_name(dtype) if dtype is not None else ('float64' if _b.any(isinstance(v, float) for v in (start, stop, step)) else 'int64')
    if name.startswith('float'):
        n = _b.max(0, int(_math.ceil((stop - start) / step)))
        return _fromlist([start + i * step for i in range(n)], name) if n else _N.zeros((0,), name)
    return _N.arange(int(start), int(stop), int(step), name)


def _line(start, stop, num=50, endpoint=True, retstep=False, dtype=None):
    num = int(num)
    div = (num - 1) if endpoint else num
    step = (stop - start) / div if div > 0 else nan
    vals = [start + i * step for i in range(num)] if div > 0 else [start] * num
    if endpoint and num > 1:
        vals[-1] = float(stop)
    out = _fromlist([float(v) for v in vals], 'float64') if vals else _N.zeros((0,), 'float64')
    out = out.astype(_dtype_name(dtype)) if dtype is not None else out
    return (out, step) if retstep else out


def linspace(start, stop, num=50, endpoint=True, retstep=False, dtype=None, axis=0):
    """num numbers at equal distances; the ends may be arrays"""
    if num < 0: raise ValueError(f'Number of samples, {num}, must be non-negative.')
    if not hasattr(start, '__len__') and not hasattr(stop, '__len__') and not isinstance(start, complex) and not isinstance(stop, complex):
        r = _line(float(start), float(stop), num, endpoint=endpoint); step = (float(stop) - float(start)) / _b.max(num - 1 if endpoint else num, 1) if num > (1 if endpoint else 0) else nan
    else:
        a, c = broadcast_arrays(asarray(start) * 1.0, asarray(stop) * 1.0); m = num - 1 if endpoint else num; step = (c - a) / m if m > 0 else a * nan
        r = a + (c - a) * (arange(num).astype('float64').reshape((num,) + (1,) * a.ndim) / _b.max(m, 1))
        if endpoint and num > 1: r[-1] = c
        if axis not in (0, -r.ndim): r = moveaxis(r, 0, axis)
    if dtype is not None: r = (floor(r) if _dtype_name(dtype).lstrip('u').startswith('int') else r).astype(_dtype_name(dtype))
    return (r, step) if retstep else r


def eye(N, M=None, k=0, dtype=float):
    M = N if M is None else M
    out = zeros((N, M), dtype)
    for i in range(N):
        if 0 <= i + k < M:
            out[i, i + k] = 1
    return out


identity = eye


# ===================================================================== reductions and maths

def _a(x):
    return x if isinstance(x, (_NDArray, ObjectArray, _CArray)) else array(x)


def _num_a(x):
    a = _a(x)
    if isinstance(a, ObjectArray):
        a = a.astype('float64')
    return a


def _py(r):
    """A full reduction as a Python number, as NumPy's scalars behave."""
    if isinstance(r, _NDArray) and r.ndim == 0:
        return r.item()
    return r


def _float_for_mean(a):
    return a if a.dtype.kind in 'fc' else a.astype('float64')


def sum(a, axis=None, dtype=None, out=None, keepdims=False):
    a = _num_a(a) if dtype is None else _num_a(a).astype(_dtype_name(dtype))
    if out is not None: out[...] = sum(a, axis, None, None, keepdims); return out
    if a.dtype == 'bool':
        a = a.astype('int64')
    r = a.sum(axis=axis, keepdims=keepdims) if a.size else _N.zeros((), a.dtype if a.dtype.kind != 'f' else 'float64')
    r = r.astype(_dtype_name(dtype)) if dtype is not None else r
    return _py(r) if axis is None and not keepdims else r


def mean(a, axis=None, dtype=None, out=None, keepdims=False):
    a = _float_for_mean(_num_a(a) if dtype is None else _num_a(a).astype(_dtype_name(dtype)))
    if out is not None: out[...] = mean(a, axis, None, None, keepdims); return out
    if not a.size:
        return nan
    r = a.mean(axis=axis, keepdims=keepdims)
    return _py(r) if axis is None and not keepdims else r


def average(a, axis=None, weights=None, returned=False, *, keepdims=False):
    a = _num_a(a); ax = axis if axis is None or isinstance(axis, int) else tuple(axis)
    if weights is None:
        m = mean(a, ax, keepdims=keepdims); n = a.size / (m.size if hasattr(m, 'size') else 1)
        return (m, full(m.shape, n) if hasattr(m, 'shape') and m.shape else float(n)) if returned else m
    a, w = _float_for_mean(a), _float_for_mean(_num_a(weights))
    if w.shape != a.shape:                                    # one weight per row (or column) along the averaged axes
        if ax is None: raise TypeError('Axis must be specified when shapes of a and weights differ.')
        over = [i % a.ndim for i in (ax if isinstance(ax, tuple) else (ax,))]
        if tuple(w.shape) != tuple(a.shape[i] for i in over): raise ValueError('Shape of weights must be consistent with shape of a along specified axis.')
        w = w.transpose(*sorted(range(len(over)), key=over.__getitem__)) if len(over) > 1 else w
        w = broadcast_to(w.reshape(*[a.shape[i] if i in over else 1 for i in range(a.ndim)]), a.shape)
    t = w.sum(axis=ax, keepdims=keepdims)
    if bool(any(asarray(t) == 0)): raise ZeroDivisionError("Weights sum to zero, can't be normalized")
    m = _py((a * w).sum(axis=ax, keepdims=keepdims) / t)
    return (m, _py(t)) if returned else m


def _ddof_reduce(a, axis, ddof, keepdims, sq, dtype=None, out=None):
    a = _float_for_mean(_num_a(a) if dtype is None else _num_a(a).astype(_dtype_name(dtype)))
    ax = axis if axis is None or isinstance(axis, int) else tuple(axis)
    m = a.mean(axis=ax, keepdims=True)
    n = a.size if ax is None else _math.prod(a.shape[i] for i in (ax if isinstance(ax, tuple) else (ax,)))
    v = ((a - m) ** 2).sum(axis=ax, keepdims=keepdims)
    v = v / (n - ddof) if n - ddof > 0 else v * nan
    v = v ** 0.5 if sq else v
    if out is not None: out[...] = v; return out
    return _py(v) if ax is None and not keepdims else v


def var(a, axis=None, dtype=None, out=None, ddof=0, keepdims=False, *, correction=None): return _ddof_reduce(a, axis, ddof if correction is None else correction, keepdims, False, dtype, out)
def std(a, axis=None, dtype=None, out=None, ddof=0, keepdims=False, *, correction=None): return _ddof_reduce(a, axis, ddof if correction is None else correction, keepdims, True, dtype, out)


def _ext(name):
    def f(a, axis=None, keepdims=False, **kw):
        a = _a(a)
        if isinstance(a, ObjectArray):
            return getattr(a, name)()
        if not a.size:
            raise ValueError(f'zero-size array to reduction operation {name}imum which has no identity')
        r = getattr(a, name)(axis=axis, keepdims=keepdims) if axis is not None or keepdims else getattr(a, name)()
        return _py(r) if axis is None and not keepdims else r
    f.__name__ = name
    return f


max = amax = _ext('max')
min = amin = _ext('min')


def prod(a, axis=None, dtype=None, out=None, keepdims=False):
    a = _num_a(a) if dtype is None else _num_a(a).astype(_dtype_name(dtype))
    if out is not None: out[...] = prod(a, axis, None, None, keepdims); return out
    r = a.prod(axis=axis, keepdims=keepdims) if axis is not None else a.prod()
    if axis is None and keepdims: return asarray(r).astype(asarray(r).dtype if a.dtype.kind != 'f' else a.dtype).reshape((1,) * a.ndim)
    return _py(r) if axis is None else r


def argmax(a, axis=None):
    a = _num_a(a)
    return _py(a.reshape(-1).argmax()) if axis is None else a.argmax(axis=axis)


def argmin(a, axis=None):
    a = _num_a(a)
    return _py(a.reshape(-1).argmin()) if axis is None else a.argmin(axis=axis)


def cumsum(a, axis=None, dtype=None, out=None):
    a = _num_a(a) if dtype is None else _num_a(a).astype(_dtype_name(dtype))
    if out is not None: out[...] = cumsum(a, axis); return out
    if a.dtype == 'bool':
        a = a.astype('int64')
    if dtype is None and a.dtype.kind in 'iu' and a.dtype.itemsize < 8: a = a.astype('uint64' if a.dtype.kind == 'u' else 'int64')
    return a.reshape(-1).cumsum(0) if axis is None else a.cumsum(axis)


def cumprod(a, axis=None, dtype=None, out=None):
    a = _num_a(a) if dtype is None else _num_a(a).astype(_dtype_name(dtype))
    if a.dtype == 'bool': a = a.astype('int64')
    if dtype is None and a.dtype.kind in 'iu' and a.dtype.itemsize < 8: a = a.astype('uint64' if a.dtype.kind == 'u' else 'int64')
    if out is not None: out[...] = cumprod(a, axis); return out
    return a.reshape(-1).cumprod(0) if axis is None else a.cumprod(axis)


def all(a, axis=None, keepdims=False):
    a = _a(a)
    if isinstance(a, ObjectArray):
        return a.all()
    r = a.all(axis=axis, keepdims=keepdims) if axis is not None else a.all()
    return (full((1,) * a.ndim, bool_(_py(r)), dtype='bool') if keepdims else bool(_py(r))) if axis is None else r


def any(a, axis=None, keepdims=False):
    a = _a(a)
    if isinstance(a, ObjectArray):
        return a.any()
    r = a.any(axis=axis, keepdims=keepdims) if axis is not None else a.any()
    return (full((1,) * a.ndim, bool_(_py(r)), dtype='bool') if keepdims else bool(_py(r))) if axis is None else r


def count_nonzero(a, axis=None):
    return sum(asarray(a) != 0, axis=axis)


def _nanless(a):
    a = _float_for_mean(_num_a(a)).reshape(-1)
    return a[a == a]


def nanmean(a, axis=None):
    if axis is not None:
        a = _float_for_mean(_num_a(a))
        ok = a == a
        return where(ok, a, 0.0).sum(axis=axis) / ok.astype('float64').sum(axis=axis)
    v = _nanless(a)
    return _py(v.mean()) if v.size else nan


def nansum(a, axis=None):
    a = _float_for_mean(_num_a(a))
    r = where(a == a, a, 0.0)
    return sum(r, axis=axis)




def percentile(a, q, axis=None, method='linear', interpolation=None, keepdims=False):
    return quantile(a, _scale_q(q, 0.01), axis=axis, method=interpolation or method, keepdims=keepdims)


def _scale_q(q, f):
    if isinstance(q, (list, tuple, _NDArray)):
        return [float(v) * f for v in (q.tolist() if hasattr(q, 'tolist') else q)]
    return float(q) * f


def quantile(a, q, axis=None, method='linear', interpolation=None, keepdims=False):
    """NumPy's default (linear) quantiles; also 'lower', 'higher', 'nearest', 'midpoint'."""
    method = interpolation or method
    a = _float_for_mean(_num_a(a))
    many = isinstance(q, (list, tuple, _NDArray))
    qs = [float(v) for v in (q.tolist() if hasattr(q, 'tolist') else q)] if many else [float(q)]
    if _b.any(not 0.0 <= v <= 1.0 for v in qs):
        raise ValueError('Quantiles must be in the range [0, 1]')
    if axis is None:
        s = _ranked(a.reshape(-1), qs, method)
        out = [_q1(s, v, method) for v in qs]
        return array(out) if many else out[0]
    ax = axis + a.ndim if axis < 0 else axis
    moved = _O.moveaxis(a, ax, -1)
    rows = moved.sort(-1).reshape(-1, moved.shape[-1]).tolist()
    res = [[_q1(r, v, method) for r in rows] for v in qs]
    lead = tuple(moved.shape[:-1])
    outs = [array(r).reshape(lead) for r in res]
    if keepdims:
        outs = [o.reshape(lead[:ax] + (1,) + lead[ax:]) for o in outs]
    return stack(outs) if many else outs[0]


class _Ranks:
    """The few order statistics a quantile needs, found by selection in C, looked up by rank like a sorted list."""
    def __init__(self, n, vals): self.n, self.vals = n, vals
    def __len__(self): return self.n
    def __getitem__(self, i): return self.vals[i] if i >= 0 else 0.0       # s[-1] is only read to look for NaN: none here


def _ranked(flat, qs, method):
    """A sorted view of flat, or a _Ranks with only the order statistics the quantiles qs read (C selection, O(n))."""
    n = flat.size
    kth = getattr(_C, 'kth_f64', None)
    if kth is None or n < 64:
        return flat.sort().tolist()                                 # C sort; NaN goes last, as _q1 expects
    f = flat.astype('float64') if flat.dtype != 'float64' else flat
    if bool((f != f).any()):
        return [nan]                                                # a NaN makes every quantile NaN
    ks = set()
    for q in qs:
        pos = q * (n - 1)
        ks.update((int(_math.floor(pos)), int(_math.ceil(pos)), int(round(pos))))
    ks = sorted(k for k in ks if 0 <= k < n)
    return _Ranks(n, dict(zip(ks, kth(f._get_buf(), n, tuple(ks)))))


def _q1(s, q, method):
    n = len(s)
    if not n:
        return nan
    if s[-1] != s[-1]:
        return nan
    pos = q * (n - 1)
    lo, hi = int(_math.floor(pos)), int(_math.ceil(pos))
    if method == 'lower':
        return s[lo]
    if method == 'higher':
        return s[hi]
    if method == 'nearest':
        return s[int(round(pos))]
    if method == 'midpoint':
        return (s[lo] + s[hi]) / 2
    frac = pos - lo
    return s[lo] + (s[hi] - s[lo]) * frac if hi != lo else s[lo]


def median(a, axis=None, keepdims=False):
    return quantile(a, 0.5, axis=axis, keepdims=keepdims)




def exp(x, out=None): return _unary(x, 'exp', _math.exp)
def log(x, out=None): return _unary(x, 'log', _math.log)
def sqrt(x, out=None): return _unary(x, 'sqrt', _math.sqrt)
def log2(x, out=None): return _unary(x, 'log2', _math.log2)
def log10(x, out=None): return _unary(x, 'log10', _math.log10)
def log1p(x, out=None): return _unary(x, 'log1p', _math.log1p)
def expm1(x, out=None): return _unary(x, 'expm1', _math.expm1)
def square(x, out=None): a = _num_a(x) if not isinstance(x, (int, float)) else x; return a * a
def sin(x, out=None): return _unary(x, 'sin', _math.sin)
def cos(x, out=None): return _unary(x, 'cos', _math.cos)
def tan(x, out=None): return _unary(x, 'tan', _math.tan)
def tanh(x, out=None): return _unary(x, 'tanh', _math.tanh)
def arctan(x, out=None): return _unary(x, 'atan', _math.atan)
def arcsin(x, out=None): return _unary(x, 'asin', _math.asin)
def arccos(x, out=None): return _unary(x, 'acos', _math.acos)
def floor(x, out=None): return _unary(x, 'floor', _math.floor, keep_int=True)
def ceil(x, out=None): return _unary(x, 'ceil', _math.ceil, keep_int=True)
def trunc(x, out=None): return _unary(x, 'trunc', _math.trunc, keep_int=True)


def _unary(x, name, scalar, keep_int=False):
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        try:
            return float(scalar(x))
        except (ValueError, OverflowError):   # NumPy gives nan/inf where math raises
            return _py(_unary(array([float(x)]), name, scalar, keep_int)[0]) if True else nan
    a = _num_a(x)
    if a.dtype.kind != 'f':
        if keep_int and a.dtype.kind in 'iub':
            return a.copy()
        t = _float_of(a.dtype)
        if t == 'float64': a = a.astype('float64')
        else:
            from vectorphile._core import arith as _A
            return _A.fn(name, a.astype('float32')).astype(t)      # computed in 32 bits, stored as NumPy stores it
    from vectorphile._core import arith as _A
    return _A.fn(name, a)


def abs(x, out=None):
    if isinstance(x, (int, float)):
        return _b.abs(x)
    return _num_a(x).abs()


absolute = abs


def negative(x): return -_num_a(x)
def sign(x): a = _num_a(x); return (a > 0).astype(a.dtype) - (a < 0).astype(a.dtype)


def round(a, decimals=0, out=None):
    if out is not None: out[...] = round(a, decimals); return out
    if isinstance(a, (int, float)):
        return _b.round(a, decimals) if decimals else float(_b.round(a))
    a = _num_a(a)
    if a.dtype.kind in 'iu':
        if decimals >= 0: return a.copy()
        f = 10 ** -decimals; return ((a / f).round() * f).astype(a.dtype)
    if not decimals:
        return a.round()
    f = 10.0 ** decimals
    return (a * f).round() / f


around = round_ = round


def rint(x): return round(x if isinstance(x, (int, float)) or _num_a(x).dtype.kind not in 'iub' else _num_a(x).astype(_float_of(_num_a(x).dtype)))


def clip(a, a_min=None, a_max=None, out=None, *, min=None, max=None):
    a_min, a_max = a_min if min is None else min, a_max if max is None else max
    if out is not None: out[...] = clip(a, a_min, a_max); return out
    x = _num_a(a)
    if isinstance(x, _NDArray) and x.dtype.kind in 'iub':
        bounds = [v for v in (a_min, a_max) if v is not None and not isinstance(v, complex)]
        t = str(result_type(x, *bounds)) if _b.all(isinstance(v, (int, float, _NDArray)) for v in bounds) else str(x.dtype)
        if t != str(x.dtype): x = x.astype(t)
    return _O.clip(x, a_min, a_max)


def maximum(x1, x2, out=None):
    if isinstance(x1, (int, float)) and isinstance(x2, (int, float)):
        return _b.max(x1, x2)
    a, b = _pair(x1, x2)
    return where(_nan_or(a, b, a >= b), a, b)


def minimum(x1, x2, out=None):
    if isinstance(x1, (int, float)) and isinstance(x2, (int, float)):
        return _b.min(x1, x2)
    a, b = _pair(x1, x2)
    return where(_nan_or(a, b, a <= b), a, b)


def _nan_or(a, b, cond):
    # NumPy's maximum/minimum propagate NaN from either side
    if isinstance(a, _NDArray) and a.dtype.kind == 'f':
        cond = cond | (a != a)
    return cond


def fmax(x1, x2): a, b = _pair(x1, x2); return where((a >= b) | (b != b), a, b)
def fmin(x1, x2): a, b = _pair(x1, x2); return where((a <= b) | (b != b), a, b)


def _pair(x1, x2):
    s1, s2 = isinstance(x1, (int, float)), isinstance(x2, (int, float))
    if s1 and s2: return _num_a(x1), _num_a(x2)
    a = x1 if s1 else _num_a(x1)
    b = x2 if s2 else _num_a(x2)
    if not _b.all(isinstance(v, (int, float, _NDArray)) for v in (a, b)): return _a(a), _a(b)
    t = str(result_type(a, b))                      # a plain number does not widen the array beside it
    a = full(b.shape, a, t) if s1 else a.astype(t) if str(a.dtype) != t else a
    b = full(a.shape, b, t) if s2 else b.astype(t) if str(b.dtype) != t else b
    return a, b


_PYNUM = (int, float, complex)


def _ops(a, b):
    """Both sides ready for an operator: a plain number stays plain next to an array, so that it does not widen the result"""
    sa, sb = isinstance(a, _PYNUM), isinstance(b, _PYNUM)
    if sa and sb: return _num_a(a), b
    return (a if sa else _num_a(a)), (b if sb else _num_a(b))


def power(a, b):
    a, b = _ops(a, b)
    if (isinstance(a, int) or getattr(getattr(a, 'dtype', None), 'kind', 'f') in 'iub') and not isinstance(b, (float, complex)):
        e = b if isinstance(b, int) else _num_a(b)
        if (e < 0 if isinstance(e, int) else e.dtype.kind == 'i' and e.size and e.min() < 0): raise ValueError('Integers to negative integer powers are not allowed.')
    return a ** b
def divide(a, b): a, b = _ops(a, b); return a / b
true_divide = divide
def multiply(a, b): a, b = _ops(a, b); return a * b
def add(a, b): a, b = _ops(a, b); return a + b
def subtract(a, b): a, b = _ops(a, b); return a - b
def _whole_div(a, b, div):
    """a // b or a % b; whole numbers divided by 0 give 0, as in NumPy"""
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and b: return a // b if div else a % b
    if isinstance(a, (int, float)) and not isinstance(a, bool) and not isinstance(b, (int, float)):
        y0 = _num_a(b)
        if isinstance(y0, _NDArray) and (y0.dtype.kind != 'b' or isinstance(a, float)): a = array(a, dtype=str(result_type(a, y0)))      # a plain number first takes the array's type
    x, y = _num_a(a), b if isinstance(b, (int, float)) and not isinstance(b, bool) and b else _num_a(b)
    if x.dtype.kind == 'b' and isinstance(y, float): x = x.astype('float64')
    elif x.dtype.kind == 'b' and isinstance(y, int): x = x.astype('int64')
    elif x.dtype.kind == 'b' and getattr(y, 'dtype', x.dtype).kind in 'iub': x = x.astype(str(y.dtype) if y.dtype.kind != 'b' else 'int8')
    if isinstance(y, _NDArray) and y.dtype.kind == 'b': y = y.astype(str(x.dtype) if x.dtype.kind in 'iu' else 'int8')
    z = y == 0 if isinstance(y, _NDArray) and y.dtype.kind in 'iu' and x.dtype.kind in 'iu' else None
    if z is None or not bool(z.any()): return x // y if div else x % y
    y = where(z, 1, y).astype(y.dtype); r = x // y if div else x % y; return where(z, 0, r).astype(r.dtype)


def floor_divide(a, b): return _whole_div(a, b, True)
def mod(a, b): return _whole_div(a, b, False)
remainder = mod


def isnan(x):
    if isinstance(x, (int, float)):
        return x != x
    a = _a(x)
    if isinstance(a, ObjectArray):
        return _fromlist([isinstance(v, float) and v != v for v in a._v], 'bool').reshape(a.shape)
    return a != a if a.dtype.kind == 'f' else _N.zeros(a.shape, 'bool')


def isinf(x):
    if isinstance(x, (int, float)):
        return x in (inf, -inf)
    a = _num_a(x)
    return (a == inf) | (a == -inf) if a.dtype.kind == 'f' else _N.zeros(a.shape, 'bool')


def isfinite(x):
    if isinstance(x, (int, float)):
        return _math.isfinite(x)
    a = _num_a(x)
    return (a == a) & (a != inf) & (a != -inf) if a.dtype.kind == 'f' else _N.ones(a.shape, 'bool')


def isclose(a, b, rtol=1e-05, atol=1e-08, equal_nan=False):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)): return a == b or abs(a - b) <= atol + rtol * abs(b) if a == a and b == b and abs(b) != inf else a == b or equal_nan and a != a and b != b
    a, b = _pair(a, b)
    a, b = a.astype('float64'), b.astype('float64')
    r = abs(a - b) <= atol + rtol * abs(b)
    return r | ((a != a) & (b != b)) if equal_nan else r


def allclose(a, b, rtol=1e-05, atol=1e-08, equal_nan=False):
    return bool(all(isclose(a, b, rtol, atol, equal_nan)))


def array_equal(a, b):
    a, b = _a(a), _a(b)
    return tuple(a.shape) == tuple(b.shape) and a.tolist() == b.tolist()


def nan_to_num(x, copy=True, nan=0.0, posinf=None, neginf=None):
    a = _num_a(x)
    if a.dtype.kind in 'iub': return a.copy()
    kept = str(a.dtype)
    if kept in ('float16', 'float32'):
        big = 65504.0 if kept == 'float16' else 3.4028234663852886e+38
        r = where(a != a, nan, a); r = where(a == inf, big if posinf is None else posinf, r)
        return where(a == -inf, -big if neginf is None else neginf, r).astype(kept)
    a = a.astype('float64')
    big = 1.7976931348623157e308
    a = where(a != a, nan, a)
    a = where(a == inf, big if posinf is None else posinf, a)
    return where(a == -inf, -big if neginf is None else neginf, a)


def logical_and(a, b): return _num_a(a).astype('bool') & _num_a(b).astype('bool')
def logical_or(a, b): return _num_a(a).astype('bool') | _num_a(b).astype('bool')
def logical_not(a): return ~_num_a(a).astype('bool')
def logical_xor(a, b): return _num_a(a).astype('bool') ^ _num_a(b).astype('bool')


def dot(a, b): return _py(_O.dot(_num_a(a), _num_a(b)))
def matmul(a, b): return _py(_num_a(a) @ _num_a(b))
def outer(a, b): return _O.outer(_num_a(a).reshape(-1), _num_a(b).reshape(-1))
def einsum(subscripts, *ops): return _O.einsum(subscripts, *[_num_a(o) for o in ops])


# ===================================================================== shape and joins

def reshape(a, shape): return _a(a).reshape(shape)
def ravel(a): return _a(a).reshape(-1)
def transpose(a, axes=None): a = _a(a); return a.transpose(*axes) if axes else a.T
def squeeze(a, axis=None): a = _num_a(a); return a.squeeze(axis) if axis is not None else a.squeeze()
def expand_dims(a, axis): a = _a(a); return a.reshape(tuple(a.shape[:axis if axis >= 0 else a.ndim + 1 + axis]) + (1,) + tuple(a.shape[axis if axis >= 0 else a.ndim + 1 + axis:]))
def swapaxes(a, a1, a2): return _num_a(a).swapaxes(a1, a2)
def moveaxis(a, src, dst): return _O.moveaxis(_num_a(a), src, dst)
def shape(a): return tuple(_a(a).shape)
def size(a): return _a(a).size
def ndim(a): return _a(a).ndim
def atleast_1d(a): a = _a(a); return a.reshape(1) if a.ndim == 0 else a
def atleast_2d(a): a = atleast_1d(a); return a.reshape(1, -1) if a.ndim == 1 else a


def _join_obj(arrays, axis):
    arrays = [_a(x) for x in arrays]; nd = arrays[0].ndim; axis = axis + nd if axis < 0 else axis
    if not 0 <= axis < nd: raise ValueError(f'axis {axis} is out of bounds for array of dimension {nd}')
    rest = [tuple(x.shape[:axis]) + tuple(x.shape[axis + 1:]) for x in arrays]
    if _b.any(r != rest[0] for r in rest): raise ValueError('all the input array dimensions except for the concatenation axis must match exactly')
    kinds = {x._kind if isinstance(x, ObjectArray) else 'N' for x in arrays}
    flat = [x._v if isinstance(x, ObjectArray) else x.reshape(-1).tolist() for x in arrays]
    steps = [_math.prod(x.shape[axis:]) for x in arrays]; vals = []
    for k in range(_math.prod(arrays[0].shape[:axis])):              # block by block of the axes in front
        for v, n in zip(flat, steps): vals.extend(v[k * n:(k + 1) * n])
    shape = list(arrays[0].shape); shape[axis] = _b.sum(x.shape[axis] for x in arrays)
    return ObjectArray(vals, shape, 'U' if kinds == {'U'} else 'O')


def concatenate(arrays, axis=0, dtype=None):
    arrays = [_a(x) for x in arrays]
    if axis is None:
        arrays, axis = [x.reshape(-1) for x in arrays], 0
    if _b.any(isinstance(x, ObjectArray) for x in arrays):
        return _join_obj(arrays, axis)
    arrays = _common(arrays)
    out = _O.concatenate(arrays, axis)
    return out.astype(_dtype_name(dtype)) if dtype is not None else out


def _common(arrays):
    """The arrays cast to NumPy's result type for a join"""
    names = {str(x.dtype) for x in arrays}
    if len(names) <= 1 or not _b.all(isinstance(x, (_NDArray, _CArray)) for x in arrays):
        return arrays
    target = str(result_type(*(dtype(n) for n in names)))
    return [x.astype(target) if str(x.dtype) != target else x for x in arrays]


def _float_of(d):
    """The floating type NumPy computes a function such as sqrt in, for numbers of type d"""
    n = str(d)
    return n if n.startswith(('float', 'complex')) else 'float16' if n in ('bool', 'int8', 'uint8') else 'float32' if n in ('int16', 'uint16') else 'float64'


def stack(arrays, axis=0):
    arrays = [_a(x) for x in arrays]
    if not arrays:
        raise ValueError('need at least one array to stack')
    if _b.any(isinstance(x, ObjectArray) for x in arrays):
        nd = arrays[0].ndim + 1; axis = axis + nd if axis < 0 else axis
        return _join_obj([x.reshape(tuple(x.shape[:axis]) + (1,) + tuple(x.shape[axis:])) for x in arrays], axis)
    return _O.stack(_common(arrays), axis)


def vstack(tup):
    return concatenate([atleast_2d(x) for x in tup], 0)


row_stack = vstack


def hstack(tup):
    arrs = [atleast_1d(x) for x in tup]
    return concatenate(arrs, 0 if arrs[0].ndim == 1 else 1)


def column_stack(tup):
    return concatenate([(_a(x).reshape(-1, 1) if _a(x).ndim == 1 else _a(x)) for x in tup], 1)


def dstack(tup):
    return stack([_a(x) for x in tup], -1)


class _CClass:
    """np.c_[a, b, ...]: join along the last axis, 1-D inputs as columns."""
    def __getitem__(self, key):
        key = key if isinstance(key, tuple) else (key,)
        return column_stack([array(k) if not isinstance(k, slice) else arange(k.start or 0, k.stop, k.step or 1) for k in key])


class _RClass:
    """np.r_[a, b, ...]: join along the first axis; slices become ranges."""
    def __getitem__(self, key):
        key = key if isinstance(key, tuple) else (key,)
        parts = [arange(k.start or 0, k.stop, k.step or 1) if isinstance(k, slice) else atleast_1d(array(k)) for k in key]
        return concatenate(parts, 0)


c_, r_ = _CClass(), _RClass()


def split(a, indices_or_sections, axis=0):
    a = _a(a)
    n = a.shape[axis]
    if isinstance(indices_or_sections, int):
        if n % indices_or_sections:
            raise ValueError('array split does not result in an equal division')
        step = n // indices_or_sections
        cuts = [i * step for i in range(1, indices_or_sections)]
    else:
        cuts = list(indices_or_sections)
    return _cut(a, cuts, axis)


def array_split(a, sections, axis=0):
    a = _a(a)
    n = a.shape[axis]
    base, extra = _b.divmod(n, sections)
    cuts, at = [], 0
    for i in range(sections - 1):
        at += base + (1 if i < extra else 0)
        cuts.append(at)
    return _cut(a, cuts, axis)


def _cut(a, cuts, axis):
    edges = [0] + list(cuts) + [a.shape[axis]]
    lead = (slice(None),) * (axis if axis >= 0 else a.ndim + axis)
    return [a[lead + (slice(s, e),)] for s, e in zip(edges[:-1], edges[1:])]


def tile(a, reps): return _O.tile(_num_a(a), reps)


def repeat(a, repeats, axis=None):
    a = _a(a)
    if isinstance(a, ObjectArray):
        if not isinstance(repeats, int):
            v = [x for x, k in zip(a._v, asarray(repeats).reshape(-1).tolist(), strict=True) for _ in _b.range(k)]
            return ObjectArray(v, (len(v),), a._kind)
        return ObjectArray([v for v in a._v for _ in range(repeats)], (a.size * repeats,), a._kind)
    if axis is None:
        a = a.reshape(-1)
        axis = 0
    if isinstance(repeats, int):
        return a.repeat(repeats, axis) if hasattr(a, 'repeat') else _O.concatenate([a] * repeats, axis)
    k, n = _num_a(repeats).reshape(-1), a.shape[axis]
    if k.size and k.dtype.kind not in 'iub':
        raise TypeError(f"Cannot cast array data from {k.dtype!r} to dtype('int64') according to the rule 'safe'")
    if k.size == 1:
        return repeat(a, int(k[0]), axis)
    if k.size != n:
        raise ValueError(f'operands could not be broadcast together with shape ({n},) ({k.size},)')
    return take(a, frombuffer(_S.spread(k.astype('int64').contiguous()._get_buf()), dtype='int64'), axis)


def flip(a, axis=None):
    a = _num_a(a)
    return _O.flip(a, axis if axis is not None else tuple(range(a.ndim)))


def roll(a, shift, axis=None):
    a = _num_a(a)
    if axis is None:
        return _O.roll(a.reshape(-1), shift, 0).reshape(a.shape)
    return _O.roll(a, shift, axis)


def pad(array, pad_width, mode='constant', **kw):
    """Puts values around an array, in any of NumPy's ways"""
    a = _num_a(array); nd = a.ndim; kinds = {'constant': 'constant_values', 'linear_ramp': 'end_values', 'maximum': 'stat_length', 'minimum': 'stat_length', 'mean': 'stat_length', 'median': 'stat_length', 'reflect': 'reflect_type', 'symmetric': 'reflect_type', 'edge': 0, 'wrap': 0, 'empty': 0}

    def pairs(v):
        if isinstance(v, dict): return [pairs(v[d])[0] if d in v else [0, 0] for d in range(nd)]
        v = v.tolist() if hasattr(v, 'tolist') else v
        if not isinstance(v, (list, tuple)): return [[v, v]] * _b.max(nd, 1)
        v = [list(q) if isinstance(q, (list, tuple)) else q for q in v]
        if not isinstance(v[0], list): v = [v]
        v = [q * 2 if len(q) == 1 else q for q in v]
        if len(v) not in (1, nd) or _b.any(len(q) != 2 for q in v): raise ValueError(f'operands could not be broadcast together with remapped shapes for an array of {nd} dimensions')
        return v * nd if len(v) == 1 else v
    w = [[int(q) for q in p] for p in pairs(pad_width)]
    if _b.any(q < 0 for p in w for q in p): raise ValueError("index can't contain negative values")
    if not callable(mode):
        if mode not in kinds: raise ValueError(f"mode '{mode}' is not supported")
        for k in kw:
            if k != kinds[mode]: raise ValueError(f"unsupported keyword arguments for mode '{mode}': {{'{k}'}}")
    if mode == 'constant' and not kw: return _O.pad(a, [tuple(p) for p in w], mode='constant', constant_values=0) if nd else a.copy()
    opt = pairs(kw.get(kinds.get(mode) or '', None)) if not callable(mode) and mode not in ('reflect', 'symmetric') else None
    if callable(mode):
        a = pad(a, w)
        for d, p in enumerate(w): a = apply_along_axis(lambda v, p=tuple(p), d=d: (lambda r: v if r is None else r)(mode(v, p, d, kw)), d, a)
        return a
    whole = a.dtype.kind in 'iu'
    for d, (l, r) in enumerate(w):
        n = a.shape[d]; at = lambda s, d=d: (slice(None),) * d + (s,)
        if not l and not r: continue
        if n == 0 and mode not in ('constant', 'empty', 'linear_ramp'): raise ValueError(f"can't extend empty axis {d} using modes other than 'constant' or 'empty'")
        if mode in ('edge', 'wrap', 'reflect', 'symmetric'):
            i = arange(-l, n + r); odd = kw.get('reflect_type', 'even') == 'odd'
            if mode == 'edge': a = take(a, clip(i, 0, n - 1), axis=d); continue
            if mode == 'wrap': a = take(a, mod(i, n), axis=d); continue
            per = 2 * n if mode == 'symmetric' else _b.max(2 * n - 2, 1); m = mod(i, per); back = m >= n; j = where(back, per - m - (1 if mode == 'symmetric' else 0), m); y = take(a, j, axis=d)
            if odd:                                                       # turned about the end values instead of mirrored
                sh = [1] * nd; sh[d] = i.size; first, last = a[at(slice(0, 1))], a[at(slice(n - 1, n))]; k = floor_divide(i, per).reshape(sh); b = back.reshape(sh); y = where(b, 2 * last - y, y) + 2 * k * (last - first)
            a = y; continue
        size = lambda q, d=d: tuple(q if e == d else v for e, v in enumerate(a.shape)); L = R = None
        if mode in ('constant', 'empty'): L, R = (full(size(q), v if mode == 'constant' and v is not None else 0, dtype=a.dtype) for q, v in zip((l, r), opt[d]))
        elif mode == 'linear_ramp':
            sh = [1] * nd; sh[d] = -1; e0, e1 = (0 if v is None else v for v in opt[d]); f, g = a[at(slice(0, 1))], a[at(slice(n - 1, n))]; L = e0 + (f - e0) * (arange(l) / _b.max(l, 1)).reshape(sh); R = e1 + (g - e1) * (arange(r)[::-1] / _b.max(r, 1)).reshape(sh)
            if whole: L, R = floor(L), floor(R)
        else:
            f = {'maximum': max, 'minimum': min, 'mean': mean, 'median': median}[mode]; s0, s1 = (n if v is None else _b.min(int(v), n) for v in opt[d])
            if _b.min(s0, s1) < 1: raise ValueError('stat_length must be positive')
            L, R = f(a[at(slice(0, s0))], axis=d, keepdims=True), f(a[at(slice(n - s1, n))], axis=d, keepdims=True); L, R = (round(v) if whole and mode in ('mean', 'median') else v for v in (L, R)); L, R = broadcast_to(L, size(l)), broadcast_to(R, size(r))
        a = concatenate([asarray(L).astype(a.dtype), a, asarray(R).astype(a.dtype)], axis=d)
    return a


def take(a, indices, axis=None):
    a = _a(a)
    if axis is None:
        a = a.reshape(-1)
        axis = 0
    idx = _num_a(indices).astype('int64')
    lead = (slice(None),) * (axis if axis >= 0 else a.ndim + axis)
    return a[lead + (idx,)] if lead else a[idx]


def _along(arr, indices, axis):
    """where the elements lie in the flattened array"""
    n = arr.shape[axis]; ix = indices.astype('int64')
    if ix.size and (int(ix.min()) < -n or int(ix.max()) >= n): raise IndexError(f'index out of bounds for axis {axis} with size {n}')
    ix = where(ix < 0, ix + n, ix); sh = tuple(ix.shape[d] if d == axis else _b.max(arr.shape[d], ix.shape[d]) for d in range(arr.ndim)); flat = 0; step = 1
    for d in range(arr.ndim - 1, -1, -1):
        r = [1] * arr.ndim; r[d] = -1; flat = flat + (ix if d == axis else arange(arr.shape[d]).reshape(r)) * step; step *= arr.shape[d]
    return broadcast_to(flat, sh)


def _axis1(arr, indices, axis):
    a, ix = _num_a(arr), _num_a(indices)
    if axis is None: a, axis = a.reshape(-1), 0
    if a.ndim != ix.ndim: raise ValueError('`indices` and `arr` must have the same number of dimensions')
    if ix.dtype.kind not in 'iu': raise IndexError('`indices` must be an integer array')
    return a, ix, axis % a.ndim


def put_along_axis(arr, indices, values, axis):
    a, ix, ax = _axis1(arr, indices, axis); f = _along(a, ix, ax); b = a.reshape(-1).copy(); b[f.reshape(-1)] = broadcast_to(_num_a(values), f.shape).reshape(-1).astype(a.dtype); arr[...] = b.reshape(arr.shape)


def take_along_axis(arr, indices, axis=-1):
    a, ix, ax = _axis1(arr, indices, axis); f = _along(a, ix, ax); return a.reshape(-1)[f.reshape(-1)].reshape(f.shape)


def diff(a, n=1, axis=-1): return _O.diff(_num_a(a), n, axis)
def tril(m, k=0): return _O.tril(_num_a(m), k)
def triu(m, k=0): return _O.triu(_num_a(m), k)
def diag(v, k=0): return _O.diag(_num_a(v), k)
def trace(a): return _py(_num_a(a).trace())


def meshgrid(*xi, copy=True, sparse=False, indexing='xy'):
    if sparse:
        n = len(xi); at = [1, 0, *range(2, n)] if indexing == 'xy' and n > 1 else list(range(n))
        return tuple(_num_a(x).reshape(tuple(-1 if j == at[i] else 1 for j in range(n))) for i, x in enumerate(xi))
    return tuple(_O.meshgrid(*[_num_a(x) for x in xi], indexing=indexing))


# ===================================================================== sorting, searching, sets

def sort(a, axis=-1, kind=None, order=None):
    a = _a(a)
    if isinstance(a, ObjectArray):
        out = a.copy() if axis is not None else a.ravel()
        out.sort()
        return out
    if axis is None:
        a = a.reshape(-1)
        axis = -1
    code = {'float64': 'd', 'float32': 'f', 'int64': 'q', 'int32': 'i', 'uint64': 'Q'}.get(str(a.dtype)); nd = a.ndim
    if code is None or not a.size or not -nd <= axis < nd: return _O.sort(a, axis)
    last = axis % nd == nd - 1; w = (a if last else moveaxis(a, axis, -1)).contiguous(); out = empty(w.shape, dtype=a.dtype)
    _S.sortrows(code, w._get_buf(), out._get_buf(), w.shape[-1])
    return out if last else moveaxis(out, -1, axis)


def argsort(a, axis=-1, kind=None, order=None):
    a = _a(a)
    if isinstance(a, ObjectArray):
        return a.argsort()
    if axis is None:
        a, axis = a.reshape(-1), -1
    return _stable_argsort(a, axis)


def _stable_argsort(a, axis):
    # the native sort is stable and puts NaN last, as NumPy does; complex values have no native order
    if a.dtype.kind == 'c':
        vals = a.tolist()
        return _int_arr(sorted(range(len(vals)), key=lambda i: (vals[i].real, vals[i].imag)))
    return a.argsort(axis)


def lexsort(keys, axis=-1):
    keys = [_a(k) for k in keys]
    if _b.any(isinstance(k, ObjectArray) or k.dtype.kind == 'c' or k.ndim != 1 for k in keys):
        keys = [k.tolist() for k in keys]
        return _int_arr(sorted(range(len(keys[0])), key=lambda i: tuple(_sort_key(k[i]) for k in reversed(keys))))
    if axis not in (-1, 0): raise ValueError(f'axis {axis} is out of bounds for array of dimension 1')
    order = keys[0].argsort()
    for k in keys[1:]:
        order = order[k[order].argsort()]
    return order


def argpartition(a, kth, axis=-1): return argsort(a, axis)
def partition(a, kth, axis=-1): return sort(a, axis)


def unique(ar, return_index=False, return_inverse=False, return_counts=False, axis=None):
    a = _a(ar)
    if axis is not None:
        if axis != 0 or a.ndim != 2:
            raise NotImplementedError('unique with axis supports rows of a 2-D array')
        rows = [tuple(r) for r in a.tolist()]
        vals = sorted(set(rows))
        out = array([list(r) for r in vals])
        pos = {r: i for i, r in enumerate(vals)}
        extra = []
        if return_index:
            first = {}
            for i, r in enumerate(rows):
                first.setdefault(r, i)
            extra.append(array([first[r] for r in vals]))
        if return_inverse:
            extra.append(array([pos[r] for r in rows]))
        if return_counts:
            cnt = {}
            for r in rows:
                cnt[r] = cnt.get(r, 0) + 1
            extra.append(array([cnt[r] for r in vals]))
        return (out, *extra) if extra else out
    if not isinstance(a, ObjectArray) and a.dtype.kind != 'c' and a.size:
        return _unique_native(a.reshape(-1), return_index, return_inverse, return_counts)
    flat = a._v if isinstance(a, ObjectArray) else a.reshape(-1).tolist()
    n = len(flat)
    order = sorted(range(n), key=lambda i: _sort_key(flat[i]))
    uniq, first_idx, counts, inverse = [], [], [], [0] * n
    prev = object()
    for i in order:
        v = flat[i]
        same = uniq and (v == prev or (isinstance(v, float) and v != v and isinstance(prev, float) and prev != prev))
        if not same:
            uniq.append(v)
            first_idx.append(i)
            counts.append(0)
            prev = v
        counts[-1] += 1
        inverse[i] = len(uniq) - 1
    if isinstance(a, ObjectArray):
        u = ObjectArray(uniq, (len(uniq),), a._kind)
    else:
        u = _fromlist(uniq, a.dtype) if uniq else _N.zeros((0,), a.dtype)
    extra = []
    if return_index:
        extra.append(_int_arr(first_idx))
    if return_inverse:
        extra.append(_int_arr(inverse))
    if return_counts:
        extra.append(_int_arr(counts))
    return (u, *extra) if extra else u


def _unique_native(a, return_index, return_inverse, return_counts):
    n = a.size
    if return_index or return_inverse: order = a.argsort(); v = a[order]
    else: v = sort(a)
    new = _N.zeros((n,), 'bool')
    new[0] = True
    if n > 1:
        step = v[1:] != v[:-1]
        if a.dtype.kind == 'f':                            # all NaNs count as one value
            step = step & (v[:-1] == v[:-1])
        new[1:] = step
    start = nonzero(new)[0]
    out = [v[start]]
    if return_index:
        out.append(order[start])
    if return_inverse:
        inv = _N.zeros((n,), 'int64')
        inv[order] = cumsum(new.astype('int64')) - 1
        out.append(inv)
    if return_counts:
        end = _N.zeros((start.size,), 'int64')
        end[-1] = n
        if start.size > 1:
            end[:-1] = start[1:]
        out.append(end - start)
    return tuple(out) if len(out) > 1 else out[0]


def _int_arr(vals):
    return _fromlist(vals, 'int64') if vals else _N.zeros((0,), 'int64')


def where(condition, x=None, y=None):
    c = _num_a(condition)
    if c.dtype != 'bool':
        c = c != 0
    if x is None and y is None:
        return tuple(_O.where(c)) if c.ndim else (_N.zeros((0,), 'int64'),)
    if isinstance(x, ObjectArray) or isinstance(y, ObjectArray) or isinstance(x, str) or isinstance(y, str):
        cv = c.reshape(-1).tolist()
        xv = x._v if isinstance(x, ObjectArray) else _a(x).reshape(-1).tolist() if hasattr(x, 'shape') else [x] * len(cv)
        yv = y._v if isinstance(y, ObjectArray) else _a(y).reshape(-1).tolist() if hasattr(y, 'shape') else [y] * len(cv)
        vals = [a if k else b for k, a, b in zip(cv, xv, yv)]
        return ObjectArray(vals, c.shape, 'U' if _b.all(isinstance(v, str) for v in vals) else 'O')
    xa = x if not isinstance(x, (int, float)) else x
    ya = y if not isinstance(y, (int, float)) else y
    if isinstance(xa, (int, float)) and isinstance(ya, (int, float)):
        kind = 'float64' if isinstance(xa, float) or isinstance(ya, float) else 'int64'
        return _N.where_c(c, full(c.shape, xa, kind), full(c.shape, ya, kind))
    xa = _num_a(xa) if not isinstance(xa, (int, float)) else xa
    ya = _num_a(ya) if not isinstance(ya, (int, float)) else ya
    if isinstance(xa, _NDArray) and isinstance(ya, _NDArray):
        xa, ya = _common([xa, ya])
    elif isinstance(xa, _NDArray) and isinstance(ya, float) and xa.dtype.kind != 'f':
        xa = xa.astype('float64')
    elif isinstance(ya, _NDArray) and isinstance(xa, float) and ya.dtype.kind != 'f':
        ya = ya.astype('float64')
    return _O.where(c, xa, ya)


def nonzero(a):
    a = _num_a(a)
    return tuple(_O.where(a != 0)) if a.ndim else (_N.zeros((0,), 'int64'),)


def flatnonzero(a): return nonzero(ravel(a))[0]
def argwhere(a): return stack(nonzero(a), 1) if _num_a(a).size else _N.zeros((0, _num_a(a).ndim), 'int64')


def searchsorted(a, v, side='left', sorter=None):
    a = _num_a(a)
    if sorter is not None:
        a = a[_num_a(sorter).astype('int64')]
    scalar = isinstance(v, (int, float))
    vv = array([v]) if scalar else _num_a(v)
    a2, v2 = _common([a, vv]) if a.dtype != vv.dtype else (a, vv)
    r = _O.searchsorted(a2, v2, side)
    return int(r[0]) if scalar else r


def isin(element, test_elements, invert=False):
    a = _a(element)
    tv = _a(test_elements)
    s = set(tv._v if isinstance(tv, ObjectArray) else tv.reshape(-1).tolist())
    flat = a._v if isinstance(a, ObjectArray) else a.reshape(-1).tolist()
    r = _fromlist([(v in s) != invert for v in flat], 'bool') if flat else _N.zeros((0,), 'bool')
    return r.reshape(a.shape)


in1d = isin


def intersect1d(a, b): a, b = _a(a), _a(b); r = unique(array(sorted(set(a.tolist()) & set(b.tolist()), key=_sort_key))); return r.astype(str(result_type(a, b))) if isinstance(a, _NDArray) and isinstance(b, _NDArray) else r
def union1d(a, b): return unique(concatenate([ravel(a), ravel(b)]))
def setdiff1d(a, b): a = _a(a).reshape(-1); sb = set(_a(b).reshape(-1).tolist()); r = unique(array([v for v in a.tolist() if v not in sb]) if a.size else a); return r.astype(str(a.dtype)) if isinstance(a, _NDArray) else r


def bincount(x, weights=None, minlength=0):
    x = _num_a(x)
    if x.size and x.dtype.kind == 'f':
        raise TypeError("Cannot cast array data from dtype('float64') to dtype('int64') according to the rule 'safe'")
    w = None if weights is None else _num_a(weights).astype('float64')
    return _O.bincount(x.astype('int64'), w, minlength)


def histogram(a, bins=10, range=None, density=False, weights=None):
    a = _num_a(a).astype('float64').reshape(-1)
    if range is not None:
        lo, hi = float(range[0]), float(range[1])
        keep = (a >= lo) & (a <= hi)
        a = a[keep]
        if weights is not None:
            weights = _num_a(weights).reshape(-1)[keep]
    counts, edges = _O.histogram(a, bins if not isinstance(bins, (list, tuple)) else array(bins, 'float64'), range, weights)
    edges = edges.astype('float64')
    if not isinstance(bins, int):
        edges = _num_a(bins).astype('float64')
    if density:
        widths = edges[1:] - edges[:-1]
        counts = counts.astype('float64') / (counts.sum() * widths)
    return counts, edges


def digitize(x, bins, right=False):
    if 'complex' in str(_num_a(bins).dtype) or 'complex' in str(_num_a(x).dtype): raise TypeError('x may not be complex')
    b = _num_a(bins).astype('float64')
    return searchsorted(b, _num_a(x).astype('float64'), 'left' if right else 'right')


def corrcoef(x, y=None):
    x = _num_a(x).astype('float64')
    if y is not None:
        x = stack([x.reshape(-1), _num_a(y).astype('float64').reshape(-1)])
    c = cov(x)
    d = sqrt(diag(c))
    return c / outer(d, d)


def cov(m, y=None, rowvar=True, bias=False, ddof=None, fweights=None, aweights=None, *, dtype=None):
    """The covariance matrix of the rows of m (and y), or of the columns with rowvar=False"""
    if ddof is not None and int(ddof) != ddof: raise ValueError('ddof must be integer')
    m = _num_a(m)
    if m.ndim > 2: raise ValueError('m has more than 2 dimensions')
    x = atleast_2d(m.astype('float64'))
    if not rowvar and m.ndim != 1: x = x.T
    if x.shape[0] == 0: return zeros((0, 0))
    if y is not None:
        y = _num_a(y)
        if y.ndim > 2: raise ValueError('y has more than 2 dimensions')
        z = atleast_2d(y.astype('float64')); x = concatenate([x, z.T if not rowvar and z.shape[0] != 1 else z], 0)
    ddof = (0 if bias else 1) if ddof is None else ddof; n = x.shape[1]; w = None
    for v, name in ((fweights, 'fweights'), (aweights, 'aweights')):
        if v is None: continue
        v = asarray(v)
        if name == 'fweights' and v.dtype.kind not in 'iu' and not bool((v == around(v)).all()): raise TypeError('fweights must be integer')
        if v.ndim > 1: raise RuntimeError(f'cannot handle multidimensional {name}')
        if v.shape[0] != n: raise RuntimeError(f'incompatible numbers of samples and {name}')
        if bool((v < 0).any()): raise ValueError(f'{name} cannot be negative')
        v = v.astype('float64'); w = v if w is None else w * v
    if w is None: total, mean_, fact = n, x.mean(axis=1, keepdims=True), n - ddof
    else:
        total = float(w.sum()); mean_ = (x * w).sum(axis=1, keepdims=True) / total
        fact = total - ddof if aweights is None or ddof == 0 else total - ddof * float((w * asarray(aweights).astype('float64')).sum()) / total
    if fact <= 0:
        import warnings
        warnings.warn('Degrees of freedom <= 0 for slice', RuntimeWarning, stacklevel=2); fact = 0.0
    x = x - mean_; c = (x if w is None else x * w) @ x.T; c = c / fact if fact else c * nan
    c = c.astype(dtype) if dtype is not None else c
    return c.reshape(()) if c.size == 1 else c


# ===================================================================== random

from . import random  # noqa: E402  (NumPy's own streams, see random.py)
Generator, RandomState, default_rng = random.Generator, random.RandomState, random.default_rng


# ===================================================================== files: NumPy's .npy / .npz format

_NPY_DESCR = {'float64': '<f8', 'float32': '<f4', 'float16': '<f2', 'int64': '<i8', 'int32': '<i4', 'int16': '<i2', 'int8': '|i1',
              'uint8': '|u1', 'uint16': '<u2', 'uint32': '<u4', 'uint64': '<u8', 'bool': '|b1'}
_NPY_FROM = {v: k for k, v in _NPY_DESCR.items()}


def _npy_bytes(arr):
    a = asarray(arr)
    if isinstance(a, ObjectArray):
        if a._kind != 'U':
            raise ValueError('object arrays cannot be saved without pickling; convert to text or numbers first')
        width = _b.max((len(v) for v in a._v), default=1) or 1
        descr = f'<U{width}'
        raw = b''.join(v.ljust(width, '\0').encode('utf-32-le') for v in a._v)
    else:
        name = str(a.dtype)
        if name == 'bfloat16':
            a, name = a.astype('float32'), 'float32'
        descr = _NPY_DESCR[name]
        raw = bytes(a.contiguous()._get_buf()) if name != 'bool' else bytes(int(v) for v in a.reshape(-1).tolist())
    shape = tuple(a.shape)
    header = "{'descr': '%s', 'fortran_order': False, 'shape': %s, }" % (descr, repr(shape) if len(shape) != 1 else f'({shape[0]},)')
    pad = 64 - (10 + len(header) + 1) % 64
    header = header + ' ' * pad + '\n'
    return b'\x93NUMPY\x01\x00' + _struct.pack('<H', len(header)) + header.encode('latin1') + raw


def _npy_load(data):
    if data[:6] != b'\x93NUMPY':
        raise ValueError('not a .npy file')
    major = data[6]
    if major == 1:
        hl, start = _struct.unpack('<H', data[8:10])[0], 10
    else:
        hl, start = _struct.unpack('<I', data[8:12])[0], 12
    import ast
    h = ast.literal_eval(data[start:start + hl].decode('latin1'))
    raw = data[start + hl:]
    descr, shape, fortran = h['descr'], tuple(h['shape']), h['fortran_order']
    if descr.startswith(('<U', '>U', '|U')):
        w = int(descr[2:])
        n = _math.prod(shape)
        vals = [raw[i * 4 * w:(i + 1) * 4 * w].decode('utf-32-le' if descr[0] != '>' else 'utf-32-be').rstrip('\0') for i in range(n)]
        out = ObjectArray(vals, shape, 'U')
        return out.reshape(tuple(reversed(shape))).transpose() if fortran and len(shape) == 2 else out
    if descr in ('|O', 'O'):
        raise ValueError('this .npy file holds Python objects (pickled); vectorphile does not unpickle data files')
    if descr[0] == '>':
        raise ValueError('big-endian .npy files are not supported')
    name = _NPY_FROM.get(descr) or _NPY_FROM.get('<' + descr[1:]) or _NPY_FROM.get('|' + descr[1:])
    if name is None:
        raise ValueError(f'unsupported .npy dtype {descr}')
    n = _math.prod(shape)
    size = dtype(name).itemsize
    raw = bytes(raw[:n * size])
    if name == 'bool':
        a = _fromlist([b != 0 for b in raw], 'bool') if n else _N.zeros((0,), 'bool')
    else:
        import array as _arr
        tc = {'float64': 'd', 'float32': 'f', 'int64': 'q', 'int32': 'i', 'int16': 'h', 'int8': 'b', 'uint8': 'B', 'uint16': 'H',
              'uint32': 'I', 'uint64': 'Q'}.get(name)
        if tc is None:   # float16
            vals = [_struct.unpack('<e', raw[i * 2:i * 2 + 2])[0] for i in range(n)]
            a = _fromlist(vals, 'float32').astype('float16') if n else _N.zeros((0,), 'float16')
        else:
            buf = _arr.array(tc)
            buf.frombytes(raw)
            a = _N.array(buf, name)
    if fortran and len(shape) > 1:
        return a.reshape(tuple(reversed(shape))).transpose(*reversed(range(len(shape)))).contiguous()
    return a.reshape(shape)


def save(file, arr, allow_pickle=False):
    data = _npy_bytes(arr)
    if hasattr(file, 'write'):
        file.write(data)
        return
    file = str(file)
    if not file.endswith('.npy'):
        file += '.npy'
    with open(file, 'wb') as f:
        f.write(data)


def _savez(file, compress, args, kwds):
    items = {f'arr_{i}': a for i, a in enumerate(args)}
    items.update(kwds)
    if not hasattr(file, 'write'):
        file = str(file)
        if not file.endswith('.npz'):
            file += '.npz'
    with _zipfile.ZipFile(file, 'w', _zipfile.ZIP_DEFLATED if compress else _zipfile.ZIP_STORED) as z:
        for k, a in items.items():
            z.writestr(k + '.npy', _npy_bytes(a))


def savez(file, *args, **kwds): _savez(file, False, args, kwds)
def savez_compressed(file, *args, **kwds): _savez(file, True, args, kwds)


class NpzFile:
    """What np.load returns for .npz: a lazy mapping from names to arrays."""
    def __init__(self, src):
        self._z = _zipfile.ZipFile(src)
        self.files = [n[:-4] if n.endswith('.npy') else n for n in self._z.namelist()]

    def __getitem__(self, key):
        name = key + '.npy' if key + '.npy' in self._z.namelist() else key
        if name not in self._z.namelist():
            raise KeyError(f'{key} is not a file in the archive')
        return _npy_load(self._z.read(name))

    def __contains__(self, key): return key in self.files
    def __iter__(self): return iter(self.files)
    def keys(self): return list(self.files)
    def items(self): return [(k, self[k]) for k in self.files]
    def get(self, key, default=None): return self[key] if key in self.files else default
    def close(self): self._z.close()
    def __enter__(self): return self
    def __exit__(self, *a): self.close()


def load(file, mmap_mode=None, allow_pickle=False, fix_imports=True, encoding='ASCII'):
    if hasattr(file, 'read'):
        data = file.read()
    else:
        with open(str(file), 'rb') as f:
            data = f.read()
    if data[:2] == b'PK':
        return NpzFile(_io.BytesIO(data))
    return _npy_load(data)


def loadtxt(fname, delimiter=None, dtype=float, skiprows=0, usecols=None):
    rows = []
    with open(str(fname), encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i < skiprows or not line.strip() or line.lstrip().startswith('#'):
                continue
            parts = line.strip().split(delimiter)
            if usecols is not None:
                parts = [parts[c] for c in (usecols if isinstance(usecols, (list, tuple)) else [usecols])]
            rows.append([float(p) for p in parts])
    out = array(rows, dtype)
    return out.reshape(-1) if out.ndim == 2 and out.shape[1] == 1 else out


def savetxt(fname, X, fmt='%.18e', delimiter=' ', header='', comments='# '):
    a = atleast_2d(asarray(X))
    with open(str(fname), 'w', encoding='utf-8') as f:
        if header:
            f.write(comments + header + '\n')
        for row in a.tolist():
            f.write(delimiter.join(fmt % v for v in row) + '\n')


# ===================================================================== odds and ends

def errstate(**kw):
    import contextlib
    return contextlib.nullcontext()


def seterr(**kw): return {}


def iinfo(t):
    name = _dtype_name(t)
    bits = dtype(name).itemsize * 8
    signed = not name.startswith('uint')

    class _I:
        min = -(1 << (bits - 1)) if signed else 0
        max = (1 << (bits - 1)) - 1 if signed else (1 << bits) - 1
    _I.bits, _I.dtype = bits, dtype(name)
    return _I


def finfo(t):
    name = _dtype_name(t)

    class _F:
        pass
    if name == 'float32':
        _F.eps, _F.max, _F.min, _F.tiny, _F.bits = 1.1920929e-07, 3.4028235e38, -3.4028235e38, 1.1754944e-38, 32
    elif name == 'float16':
        _F.eps, _F.max, _F.min, _F.tiny, _F.bits = 0.000977, 65504.0, -65504.0, 6.104e-05, 16
    else:
        _F.eps, _F.max, _F.min, _F.tiny, _F.bits = 2.220446049250313e-16, 1.7976931348623157e308, -1.7976931348623157e308, 2.2250738585072014e-308, 64
    _F.resolution, _F.dtype = _F.eps, dtype(name)
    return _F


def result_type(*arrays_and_dtypes):
    """The type that holds the values of all the arrays and types; Python's own numbers only decide the kind"""
    if not arrays_and_dtypes: raise ValueError('at least one array or dtype is required')
    names, weak = [], []
    for x in arrays_and_dtypes:
        if type(x) in (int, float, complex): weak.append({int: 'i', float: 'f', complex: 'c'}[type(x)])
        else: names.append(str(x.dtype) if hasattr(x, 'dtype') else 'bool' if type(x) is bool else _infer([x]) if type(x) is str and x not in _KNOWN else _dtype_name(x))
    if 'object' in names or 'str' in names: return dtype('object')
    top = _b.max(weak, key='ifc'.index) if weak else None
    if not names: return dtype({'i': 'int64', 'f': 'float64', 'c': 'complex128'}[top])
    cx = [n for n in names if n.startswith('complex')]; real_ = [n for n in names if not n.startswith('complex')] + ['float32' if n == 'complex64' else 'float64' for n in cx]
    bits = _b.max([int(n.lstrip('uint')) for n in real_ if 'int' in n], default=0); real_ += ['float64' if bits > 16 else 'float32' if bits > 8 else 'float16'] if bits and _b.any(n.startswith('float') for n in real_) else []
    real_ = [n for n in real_ if n.startswith('float')] or real_
    r = str(_O.result_type(*(dtype(n) for n in real_))); kind = 'bool'.__eq__(r) and 'b' or ('f' if r.startswith('float') else 'i')
    if top == 'i' and kind == 'b': r = 'int64'
    elif top in ('f', 'c') and kind != 'f': r = 'float64'
    return dtype(('complex128' if r == 'float64' else 'complex64') if cx or top == 'c' else r)


_KNOWN = frozenset('bool int8 int16 int32 int64 uint8 uint16 uint32 uint64 float16 float32 float64 complex64 complex128 int float complex f2 f4 f8 i1 i2 i4 i8 u1 u2 u4 u8 c8 c16 b1 ? b h i l q B H I L Q e f d F D O object'.split())


def can_cast(from_, to, casting='safe'):
    """Whether numbers of one type may become another under a casting rule"""
    a, b = dtype(getattr(from_, 'dtype', from_)), dtype(getattr(to, 'dtype', to))
    if casting not in ('no', 'equiv', 'safe', 'same_kind', 'unsafe', 'same_value'): raise ValueError(f'casting must be one of \'no\', \'equiv\', \'safe\', \'same_kind\', \'unsafe\', or \'same_value\' (got {casting!r})')
    if casting == 'unsafe' or str(a) == str(b): return True
    if casting in ('no', 'equiv'): return False
    if str(result_type(a, b)) == str(b): return True
    return casting == 'same_kind' and 'buifc'.index(a.kind) <= 'buifc'.index(b.kind)


def broadcast_to(a, shape): return _num_a(a).broadcast_to(tuple(shape))
def broadcast_shapes(*shapes):
    from vectorphile._core.indexing import broadcast_shapes as _bs
    return tuple(_bs(*[tuple(s) for s in shapes]))


def copy(a): return _a(a).copy()
def iscomplexobj(x): return isinstance(x, complex) or getattr(getattr(x, 'dtype', None), 'kind', '') == 'c' or 'complex' in str(getattr(x, 'dtype', ''))
def isscalar(x): return isinstance(x, (int, float, complex, bool, str, bytes))
def ndenumerate(a):
    a = _a(a)
    import itertools as _it
    for idx in _it.product(*[range(s) for s in a.shape]):
        yield idx, a[idx] if a.ndim > 1 else a[idx[0]]


def vectorize(f, otypes=None):
    def g(*args):
        arrs = [_a(x) for x in args]
        vals = [f(*vs) for vs in zip(*[x.reshape(-1).tolist() if isinstance(x, _NDArray) else x._v for x in arrs])]
        return array(vals).reshape(arrs[0].shape)
    return g


def apply_along_axis(func1d, axis, arr, *args, **kw):
    a = _num_a(arr)
    moved = _O.moveaxis(a, axis, -1)
    rows = moved.reshape(-1, moved.shape[-1])
    out = [func1d(rows[i], *args, **kw) for i in range(rows.shape[0])]
    res = array([o.tolist() if hasattr(o, 'tolist') else o for o in out])
    return res.reshape(tuple(moved.shape[:-1]) + tuple(res.shape[1:]))


class _Testing:
    @staticmethod
    def assert_allclose(actual, desired, rtol=1e-07, atol=0, err_msg=''):
        if not allclose(actual, desired, rtol, atol):
            raise AssertionError(f'Not equal to tolerance rtol={rtol}, atol={atol} {err_msg}')

    @staticmethod
    def assert_array_equal(x, y, err_msg=''):
        if not array_equal(x, y):
            raise AssertionError(f'Arrays are not equal {err_msg}')

    assert_equal = assert_array_equal


testing = _Testing()


class _Linalg:
    @staticmethod
    def norm(x, ord=None, axis=None, keepdims=False):
        if _complex.is_complex(x): return _complex.linalg('norm', x, ord, axis, keepdims)
        a = _float_for_mean(_num_a(x)); nd = a.ndim
        if axis is None and (ord is None or nd == 0):
            r = _math.sqrt(_py((a * a).sum())); return full((1,) * nd, r, a.dtype) if keepdims else r
        ax = tuple(_b.range(nd)) if axis is None else axis if isinstance(axis, (tuple, list)) else (axis,)
        ax = tuple(int(k) % nd for k in ax)
        if len(ax) == 1:
            m, k = abs(a), ax[0]
            if ord is None or ord == 2: r = sqrt((a * a).sum(axis=k, keepdims=keepdims))
            elif ord == inf: r = m.max(axis=k, keepdims=keepdims)
            elif ord == -inf: r = m.min(axis=k, keepdims=keepdims)
            elif ord == 0: r = (m != 0).astype(a.dtype).sum(axis=k, keepdims=keepdims)
            elif ord == 1: r = m.sum(axis=k, keepdims=keepdims)
            elif isinstance(ord, str): raise ValueError(f'{ord!r} is a norm of matrices, not of vectors')
            else: r = (m ** ord).sum(axis=k, keepdims=keepdims) ** (1.0 / ord)
        elif len(ax) == 2:
            p, q = ax
            if p == q: raise ValueError('the two axes of a matrix norm must differ')
            if ord in (None, 'fro', 'f'): r = sqrt((a * a).sum(axis=ax, keepdims=True))
            elif ord in (1, -1, inf, -inf):
                r = abs(a).sum(axis=p if _b.abs(ord) == 1 else q, keepdims=True); k = q if _b.abs(ord) == 1 else p; r = r.max(axis=k, keepdims=True) if ord > 0 else r.min(axis=k, keepdims=True)
            elif ord in (2, -2, 'nuc'):
                s = linalg.svdvals(moveaxis(a, (p, q), (-2, -1))); s = asarray(s); r = s.sum(axis=-1) if ord == 'nuc' else s.max(axis=-1) if ord == 2 else s.min(axis=-1)
                r = asarray(r).reshape(tuple(1 if k in ax else n for k, n in enumerate(a.shape)))
            else: raise ValueError(f'there is no matrix norm of order {ord!r}')
            r = r if keepdims else r.reshape(tuple(n for k, n in enumerate(a.shape) if k not in ax))
        else: raise ValueError('a norm is taken over one axis (vectors) or two (matrices)')
        return _py(r) if isinstance(r, _NDArray) and r.ndim == 0 else r

    @staticmethod
    def lstsq(a, b, rcond=None):
        """(x, residuals, rank, singular values) as NumPy gives them (via the SVD)."""
        if _complex.is_complex(a) or _complex.is_complex(b): return _complex.linalg('lstsq', a, b, rcond)
        A, B = _num_a(a).astype('float64'), _num_a(b).astype('float64')
        m, n = A.shape
        u, sv, vt = linalg.svd(A, full_matrices=False)
        cut = (rcond if rcond is not None else _b.max(m, n) * 2.220446049250313e-16) * (sv.max() if sv.size else 0.0)
        keep = sv > cut
        inv = where(keep, 1.0 / where(keep, sv, 1.0), 0.0)
        ub = u.T @ (B if B.ndim > 1 else B.reshape((-1, 1)))
        x = vt.T @ (ub * inv.reshape((-1, 1)))
        rank = int(keep.sum())
        if B.ndim == 1:
            x = x.reshape(-1)
        if rank == n and m > n:
            r = B - A @ x
            res = (r * r).sum(axis=0)
            res = res.reshape((1,)) if B.ndim == 1 else res
        else:
            res = zeros((0,))
        return x, res, rank, sv

    def __getattr__(self, name):
        import vectorphile.linalg as _la
        fn = getattr(_la, name)
        from vectorphile.numpy import _complex as _Z
        if not callable(fn):
            return fn
        from vectorphile.core.tensor import Tensor as _T

        def back(r):
            if isinstance(r, _T):
                d = r.detach()._data
                return d.item() if d.ndim == 0 else d
            if isinstance(r, tuple):
                vals = [back(x) for x in r]
                return type(r)(*vals) if hasattr(r, '_fields') else tuple(vals)
            return r

        def call(*args, **kw):
            import vectorphile as _vp
            if _b.any(_Z.is_complex(x) for x in args): return _Z.linalg(name, *args, **kw)
            if name == 'svd':
                uv, h = kw.pop('compute_uv', args[2] if len(args) > 2 else True), kw.pop('hermitian', args[3] if len(args) > 3 else False); args = args[:2]
                if h and not uv: return sort(absolute(linalg.eigvalsh(args[0])))[..., ::-1]
                if not uv: return linalg.svdvals(args[0])
            if name == 'pinv':                               # a symmetric matrix has the same answer by the general way
                kw.pop('hermitian', None); rtol = kw.pop('rtol', None); args = args[:2]
                if rtol is not None: kw['rcond'] = rtol
            if name in ('eig', 'eigvals'): return _Z.real_eig(asarray(args[0]), name == 'eig')
            conv = [_vp.tensor(x) if isinstance(x, (_NDArray, list)) and not isinstance(x, _T) else x for x in args]
            return back(fn(*conv, **kw))
        call.__name__ = name
        return call


linalg = _Linalg()

from vectorphile.numpy._extra import *          # noqa: E402,F401,F403  (the rest of NumPy's functions)
from vectorphile.numpy._extra import fft        # noqa: E402,F401


def _linalg_extra():
    def matmul(a, b): return asarray(a) @ asarray(b)
    def matrix_transpose(x): return swapaxes(asarray(x), -1, -2)
    def vecdot(a, b, axis=-1): return (asarray(a) * asarray(b)).sum(axis=axis)
    def tensorsolve(a, b, axes=None):
        a, b = asarray(a), asarray(b)
        if axes is not None: a = a.transpose((*(i for i in range(a.ndim) if i not in axes), *axes))
        nb = b.ndim
        out_shape = a.shape[nb:]
        n = _math.prod(out_shape)
        return linalg.solve(a.reshape((-1, n)), b.reshape(-1)).reshape(out_shape)
    def tensorinv(a, ind=2):
        a = asarray(a)
        out_shape = a.shape[ind:] + a.shape[:ind]
        n = _math.prod(a.shape[:ind])
        return linalg.inv(a.reshape((n, -1))).reshape(out_shape)
    for f in (matmul, matrix_transpose, vecdot, tensorsolve, tensorinv):
        setattr(_Linalg, f.__name__, staticmethod(f))


_linalg_extra()

# the C-name aliases of the scalar types
byte, short, intc_, long, longlong = int8, int16, int32, int64, int64
ushort, uintc, uint, uintp, ulong, ulonglong = uint16, uint32, uint64, uint64, uint64, uint64
longdouble, csingle, clongdouble = float64, complex64, complex128


def geterr():
    return {'divide': 'warn', 'over': 'warn', 'under': 'ignore', 'invalid': 'warn'}


def isfortran(a): return False


def mintypecode(typechars, typeset='GDFgdf', default='d'):
    order = 'GgDdFf'
    cs = [c for c in typechars if c in typeset]
    return _b.min(cs, key=order.index) if cs else default


from ._format import format_float_positional, format_float_scientific  # noqa: E402


def fromfile(file, dtype='float64', count=-1, sep='', offset=0):
    if sep:
        with open(file, encoding='utf-8') as f:
            return fromstring(f.read(), dtype=dtype, count=count, sep=sep)
    with open(file, 'rb') as f:
        f.seek(offset)
        return frombuffer(f.read(), dtype=dtype, count=count)


def genfromtxt(fname, dtype='float64', delimiter=None, skip_header=0, filling_values=None, usecols=None, names=None, **kw):
    """loadtxt that tolerates missing values (they become nan, or filling_values)."""
    import io as _io2
    text = fname.read() if hasattr(fname, 'read') else open(fname, encoding='utf-8').read()
    if isinstance(text, bytes):
        text = text.decode()
    rows = []
    for ln in text.splitlines()[skip_header:]:
        ln = ln.split('#', 1)[0].strip()
        if not ln:
            continue
        parts = ln.split(delimiter) if delimiter else ln.split()
        if usecols is not None:
            parts = [parts[i] for i in usecols]
        vals = []
        for p in parts:
            p = p.strip()
            try:
                vals.append(float(p))
            except ValueError:
                vals.append(float('nan') if filling_values is None else float(filling_values))
        rows.append(vals)
    out = array(rows, dtype=dtype)
    return out.reshape(-1) if out.ndim == 2 and 1 in out.shape and len(rows) == 1 else out


def __getattr__(name):
    if name == 'ma':
        import vectorphile.ma as ma
        return ma
    if name in ('polynomial', 'char', 'strings'):
        import importlib
        return importlib.import_module(f'{__name__}.{name}')
    if name == 'bool':                 # np.bool (kept out of the module globals so the builtin bool stays intact here)
        return bool_
    raise AttributeError(f"vectorphile.numpy has no attribute {name!r} yet (it covers the NumPy interface vectorphile's users need; "
                         'report what is missing)')


__version__ = '2.0.0'   # the NumPy interface level this module follows


from vectorphile.numpy import _more, _ufunc     # noqa: E402
from vectorphile.numpy._more import (broadcast, euler_gamma, exceptions, index_exp, lib, little_endian, mgrid, nanmax, nanmean, nanmedian, nanmin, nanpercentile, nanprod, nanquantile, nanstd, nansum, nanvar,  # noqa: E402,F401
                                     ogrid, put_along_axis, s_, take_along_axis)
_more.install_quantiles(globals()); _more.install_testing(type(testing)); flatiter = _more.install_methods()

from vectorphile.numpy import _complex          # noqa: E402  (complex numbers in all of the above)
_complex.install(globals())
_ufunc.install(globals())

import importlib as _importlib                   # noqa: E402
_xt = _importlib.import_module(__name__ + '._xt')   # dates, structured arrays and np.matrix
_xt.install(globals())

import sys as _sys                               # noqa: E402
for _n in ('linalg', 'fft', 'testing', 'lib', 'exceptions'): _sys.modules[f'{__name__}.{_n}'] = globals()[_n]     # `import vectorphile.numpy.linalg as la`
del _n
