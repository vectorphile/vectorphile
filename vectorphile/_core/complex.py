"""Complex arrays: two real arrays of one shape."""
from __future__ import annotations
import math

from vectorphile._core import arith as _A
from vectorphile._core._load import C as _C
from vectorphile._core.dtypes import _DType, _resolve_dtype
from vectorphile._core.ndarray import NDArray, zeros

_C64, _C128, _F32, _F64 = _DType('complex64'), _DType('complex128'), _DType('float32'), _DType('float64')


class ComplexNDArray:
    """A complex64 (float32 parts) or complex128 (float64 parts) array."""
    __slots__ = ('real', 'imag', '_dtype')
    __array_priority__ = 1000
    __hash__ = None

    def __init__(self, real: NDArray, imag: NDArray, dtype=None):
        if real.shape != imag.shape: raise ValueError(f"real and imaginary parts have different shapes: {real.shape} and {imag.shape}")
        dtype = _resolve_dtype(dtype) if dtype is not None else _C128 if real.dtype is _F64 or imag.dtype is _F64 else _C64
        if not dtype.is_complex: dtype = _C128 if dtype is _F64 else _C64
        part = _F64 if dtype is _C128 else _F32
        self.real, self.imag, self._dtype = real.astype(part, copy=False), imag.astype(part, copy=False), dtype

    @classmethod
    def from_real(cls, real, dtype=None):
        dtype = _resolve_dtype(dtype) if dtype is not None else _C128 if real.dtype is _F64 else _C64
        part = _F64 if dtype is _C128 else _F32
        return cls(real.astype(part), zeros(real.shape, part), dtype)

    @classmethod
    def from_scalars(cls, data, dtype='complex64'):
        """From complex numbers or (real, imaginary) pairs."""
        from vectorphile._core.ndarray import array
        part = 'float64' if dtype == 'complex128' else 'float32'
        data = [v if isinstance(v, complex) else complex(*v) if isinstance(v, (tuple, list)) else complex(v) for v in data]
        return cls(array([v.real for v in data], part), array([v.imag for v in data], part), dtype)

    @classmethod
    def zeros(cls, shape, dtype='complex64'):
        part = 'float64' if dtype == 'complex128' else 'float32'
        return cls(zeros(shape, part), zeros(shape, part), dtype)

    shape = property(lambda self: self.real.shape)
    ndim = property(lambda self: self.real.ndim)
    size = property(lambda self: self.real.size)
    dtype = property(lambda self: self._dtype)
    itemsize = property(lambda self: 2 * self.real.itemsize)
    nbytes = property(lambda self: 2 * self.real.nbytes)
    T = property(lambda self: self.transpose())

    def _parts(self, f): return ComplexNDArray(f(self.real), f(self.imag), self._dtype)
    def __getitem__(self, key):
        r, i = self.real[key], self.imag[key]
        return ComplexNDArray(r, i, self._dtype) if isinstance(r, NDArray) else complex(r, i)

    def __setitem__(self, key, v):
        v = _complex(v)
        self.real[key], self.imag[key] = (v.real, v.imag)

    def __len__(self): return len(self.real)
    def __iter__(self): return (self[i] for i in range(len(self)))
    def reshape(self, *shape): return self._parts(lambda a: a.reshape(*shape))
    def transpose(self, *axes): return self._parts(lambda a: a.transpose(*axes))
    def swapaxes(self, a, b): return self._parts(lambda x: x.swapaxes(a, b))
    def flatten(self): return self._parts(NDArray.flatten)
    def ravel(self): return self._parts(NDArray.ravel)
    def squeeze(self, axis=None): return self._parts(lambda a: a.squeeze(axis))
    def unsqueeze(self, axis): return self._parts(lambda a: a.unsqueeze(axis))
    def copy(self): return self._parts(NDArray.copy)
    def contiguous(self): return self._parts(NDArray.contiguous)

    def astype(self, dtype, copy=True):
        dtype = _resolve_dtype(dtype)
        return ComplexNDArray(self.real, self.imag, dtype) if dtype.is_complex else self.real.astype(dtype)

    def tolist(self):
        def join(r, i): return [join(x, y) for x, y in zip(r, i)] if isinstance(r, list) else complex(r, i)
        return join(self.real.tolist(), self.imag.tolist())

    def item(self): return complex(self.real.item(), self.imag.item())
    __complex__ = item

    def to_flat_list(self):
        """real, imaginary, real, imaginary, ..."""
        return [v for pair in zip(self.real.to_flat_list(), self.imag.to_flat_list()) for v in pair]

    def numpy(self):
        import numpy as np
        out = np.empty(self.shape, str(self._dtype))
        out.real, out.imag = self.real.numpy(), self.imag.numpy()
        return out

    def __array__(self, dtype=None, copy=None):
        a = self.numpy()
        return a if dtype is None else a.astype(dtype)

    def conj(self): return ComplexNDArray(self.real, -self.imag, self._dtype)
    def abs(self): return _A.binary(_A.HYPOT, self.real, self.imag)
    __abs__ = abs
    def angle(self): return _A.binary(_A.ATAN2, self.imag, self.real)
    def exp(self):
        r = _A.fn('exp', self.real)
        return ComplexNDArray(r * _A.fn('cos', self.imag), r * _A.fn('sin', self.imag), self._dtype)

    def sum(self, axis=None, keepdims=False): return self._parts(lambda a: a.sum(axis, keepdims))
    def mean(self, axis=None, keepdims=False): return self._parts(lambda a: a.mean(axis, keepdims))

    def __neg__(self): return ComplexNDArray(-self.real, -self.imag, self._dtype)

    def __add__(self, o):
        o = _complex(o)
        return NotImplemented if o is None else ComplexNDArray(self.real + o.real, _sum(self.imag, o.imag, self.real, o.real))

    def __sub__(self, o):
        o = _complex(o)
        return NotImplemented if o is None else self + -o

    def __rsub__(self, o):
        o = _complex(o)
        return NotImplemented if o is None else -self + o

    def __mul__(self, o):
        if isinstance(o, (int, float, NDArray)): return ComplexNDArray(self.real * o, self.imag * o)
        o = _complex(o)
        return NotImplemented if o is None else ComplexNDArray(self.real * o.real - self.imag * o.imag, self.real * o.imag + self.imag * o.real)

    def __truediv__(self, o):
        if isinstance(o, (int, float, NDArray)): return ComplexNDArray(self.real / o, self.imag / o)
        o = _complex(o)
        if o is None: return NotImplemented
        return self * o.conjugate() / (o.real * o.real + o.imag * o.imag) if isinstance(o, complex) else self * o.conj() / (o.real * o.real + o.imag * o.imag)

    def __rtruediv__(self, o):
        o = _complex(o)
        return NotImplemented if o is None else self.conj() * o / (self.real * self.real + self.imag * self.imag)

    __radd__, __rmul__ = __add__, __mul__

    def matmul(self, o):
        o = o if isinstance(o, ComplexNDArray) else ComplexNDArray.from_real(o, self._dtype)
        return ComplexNDArray(_C.matmul(self.real, o.real) - _C.matmul(self.imag, o.imag), _C.matmul(self.real, o.imag) + _C.matmul(self.imag, o.real))

    __matmul__ = matmul

    def __eq__(self, o):
        o = _complex(o)
        return NotImplemented if o is None else (self.real == o.real) & (self.imag == o.imag)

    def __ne__(self, o):
        o = _complex(o)
        return NotImplemented if o is None else (self.real != o.real) | (self.imag != o.imag)

    def __reduce__(self): return ComplexNDArray, (self.real, self.imag, str(self._dtype))

    def __repr__(self):
        v = self.reshape(-1)[:6].tolist()
        return f"ComplexNDArray([{', '.join(f'{z:.4f}' for z in v)}{', ...' if self.size > 6 else ''}], shape={self.shape}, dtype={self._dtype})"


def _sum(a, b, like_a, like_b):
    """a + b where b may be the number 0.0 of a real operand: broadcast like the real parts."""
    if isinstance(b, NDArray): return a + b
    shape = like_a.shape if not isinstance(like_b, NDArray) else (like_a + like_b).shape
    r = a + b if b else a
    return r if r.shape == shape else _C.expand(r, shape)


class _Real:
    """A real operand: its imaginary part is the number 0."""
    __slots__ = ('real', 'imag')
    def __init__(self, a): self.real, self.imag = a, 0.0
    def __neg__(self): return _Real(-self.real)
    def conj(self): return self


def _complex(v):
    if isinstance(v, ComplexNDArray): return v
    if isinstance(v, (int, float, complex)): return complex(v)
    a = _A.operand(getattr(v, '_data', v))
    return a if isinstance(a, ComplexNDArray) or a is None else _Real(a)
