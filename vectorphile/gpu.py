"""Arrays in the memory of a GPU.

GArray has the operations of an NDArray. Addition, scaling, matrix products, relu and softmax run on the GPU through the optional extension
_vp_cuda (scripts/build_vp_cuda_win.bat); everything else is computed on the CPU and copied back when it is needed there. Without the
extension AVAILABLE is False and tensors stay on the CPU."""
from __future__ import annotations
import math

from vectorphile._core.ndarray import NDArray, array as _array, full as _full, ones as _ones, zeros as _zeros

try:
    from vectorphile._core import _vp_cuda as _C
    _CUDA_OK = _C.device_count() > 0
except ImportError: _C, _CUDA_OK = None, False

CUDA_AVAILABLE = AVAILABLE = _CUDA_OK
MPS_AVAILABLE = False                                          # see vectorphile.metal
_DEFAULT_DEVICE = 'cuda' if _CUDA_OK else 'cpu'


def _host(x): return x._ensure_cpu() if isinstance(x, GArray) else x


class GArray:
    """An array on a device. The values are in a buffer there (float32 only), in an NDArray, or in both."""
    __array_priority__ = 1001
    __hash__ = None
    __slots__ = ('_nd', '_mem', 'shape', 'dtype', 'device')

    def __init__(self, data, shape=None, device: str = 'cuda'):
        """data: an NDArray or anything that becomes one, or a buffer of the extension with float32 values of the given shape"""
        self.device = device if _CUDA_OK else 'cpu'
        if _CUDA_OK and hasattr(data, 'nbytes') and not isinstance(data, NDArray): self._mem, self._nd, self.shape, self.dtype = data, None, tuple(shape), _F32; return
        a = data if isinstance(data, NDArray) else _array(data); a = a if shape is None else a.reshape(tuple(shape)); self._mem, self._nd, self.shape, self.dtype = None, a, a.shape, a.dtype

    @staticmethod
    def from_nd(nd: NDArray, device: str = 'cuda') -> 'GArray': g = GArray(nd.copy(), None, device); g._cuda_buf(); return g

    @staticmethod
    def from_list(data: list, shape: tuple, device: str = 'cuda') -> 'GArray': return GArray.from_nd(_array(data, 'float32').reshape(shape), device)

    def _ensure_cpu(self) -> NDArray:
        if self._nd is None: a = _zeros((self.size,)); _C.d2h(self._mem, a._buf); _C.synchronize(); self._nd = a.reshape(self.shape)
        return self._nd

    get = _ensure_cpu

    def _cuda_buf(self):
        """The buffer on the GPU, filled if needed; None for other types than float32 and without the extension"""
        if self._mem is None and _CUDA_OK and self.dtype == 'float32': b = self._nd.contiguous()._get_buf(); self._mem = _C.alloc(4 * self.size); _C.h2d(b, self._mem)
        return self._mem

    size = property(lambda self: math.prod(self.shape))
    ndim = property(lambda self: len(self.shape))
    nbytes = property(lambda self: self.size * self.dtype.itemsize if hasattr(self.dtype, 'itemsize') else 4 * self.size)
    T = property(lambda self: self.transpose())

    def _new(self, r): return GArray(r, None, self.device) if isinstance(r, NDArray) else tuple(map(self._new, r)) if isinstance(r, tuple) else r
    def _kernel(self, name, shape, *args): r = getattr(_C, name)(*args); _C.synchronize(); return GArray(r, shape, self.device)

    def __getattr__(self, name):
        """Methods of NDArray, computed on the CPU"""
        if name.startswith('__') or not callable(getattr(NDArray, name, None)): raise AttributeError(f"'GArray' object has no attribute {name!r}")
        return lambda *args, **kw: self._new(getattr(self._ensure_cpu(), name)(*map(_host, args), **{k: _host(v) for k, v in kw.items()}))

    def reshape(self, *shape) -> 'GArray':
        shape = tuple(shape[0]) if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape
        if -1 in shape: shape = tuple(self.size // -math.prod(shape) if n == -1 else n for n in shape)
        if self._mem is None: return self._new(self._nd.reshape(shape))
        if math.prod(shape) != self.size: raise ValueError(f"cannot reshape {self.shape} to {shape}")
        g = GArray(self._mem, shape, self.device); g._nd = None if self._nd is None else self._nd.reshape(shape); return g

    def __add__(self, o):
        if _CUDA_OK and isinstance(o, GArray) and o.shape == self.shape and self.dtype == o.dtype == 'float32': return self._kernel('add_f32', self.shape, self._cuda_buf(), o._cuda_buf(), self.size)
        return self._new(self._ensure_cpu() + _host(o))

    def __mul__(self, o):
        if _CUDA_OK and isinstance(o, (int, float)) and self.dtype == 'float32': return self._kernel('scale_f32', self.shape, self._cuda_buf(), float(o), self.size)
        return self._new(self._ensure_cpu() * _host(o))

    def __matmul__(self, o):
        if _CUDA_OK and isinstance(o, GArray) and self.ndim == o.ndim == 2 and self.dtype == o.dtype == 'float32' and self.shape[1] == o.shape[0]:
            return self._kernel('gemm_f32', (self.shape[0], o.shape[1]), self._cuda_buf(), o._cuda_buf(), *self.shape, o.shape[1])
        return self._new(self._ensure_cpu() @ _host(o))

    def relu(self): return self._kernel('relu_f32', self.shape, self._cuda_buf(), self.size) if self._cuda_buf() is not None else self._new(self._ensure_cpu() * (self._ensure_cpu() > 0))

    def softmax(self, axis: int = -1):
        from vectorphile._core.ndarray import softmax
        if self._cuda_buf() is not None and self.ndim == 2 and axis in (-1, 1): return self._kernel('softmax_f32', self.shape, self._cuda_buf(), *self.shape)
        return self._new(softmax(self._ensure_cpu(), axis))

    def sigmoid(self): from vectorphile._core.arith import fn; return self._new(fn('sigmoid', self._ensure_cpu()))
    def __getitem__(self, key): return self._new(self._ensure_cpu()[tuple(map(_host, key)) if isinstance(key, tuple) else _host(key)])
    def __setitem__(self, key, value): self._ensure_cpu()[tuple(map(_host, key)) if isinstance(key, tuple) else _host(key)] = _host(value); self._mem = None
    def __iter__(self): return map(self._new, self._ensure_cpu())
    def __len__(self): return len(self._ensure_cpu())
    def __bool__(self): return bool(self._ensure_cpu())
    def __float__(self): return float(self._ensure_cpu())
    def __int__(self): return int(self._ensure_cpu())
    def __array__(self, dtype=None, copy=None): return self._ensure_cpu().__array__(dtype, copy)
    def __repr__(self): return f'GArray({self._ensure_cpu()!r}, device={self.device})'
    def __reduce__(self): return GArray, (self._ensure_cpu(), None, self.device)


_F32 = _zeros((1,)).dtype


def _operators():
    def forward(name): return lambda self, *o: self._new(getattr(self._ensure_cpu(), name)(*map(_host, o)))

    def changing(name):
        def f(self, o): r = getattr(self, name)(o); self._nd, self._mem = r._nd, r._mem; return self
        return f
    for n in 'sub truediv floordiv mod pow and or xor lshift rshift'.split(): setattr(GArray, f'__{n}__', forward(f'__{n}__')); setattr(GArray, f'__r{n}__', forward(f'__r{n}__')); setattr(GArray, f'__i{n}__', changing(f'__{n}__'))
    for n in 'eq ne lt le gt ge neg pos abs invert'.split(): setattr(GArray, f'__{n}__', forward(f'__{n}__'))
    GArray.__radd__, GArray.__rmul__, GArray.__iadd__, GArray.__imul__, GArray.__rmatmul__ = GArray.__add__, GArray.__mul__, changing('__add__'), changing('__mul__'), lambda self, o: self._new(_host(o) @ self._ensure_cpu())
    GArray.__hash__ = None


_operators()


def zeros(shape: tuple, device: str = 'cuda') -> GArray: return GArray.from_nd(_zeros(shape), device)
def ones(shape: tuple, device: str = 'cuda') -> GArray: return GArray.from_nd(_ones(shape), device)
def full(shape: tuple, fill_value: float, device: str = 'cuda') -> GArray: return GArray.from_nd(_full(shape, fill_value, 'float32'), device)
def to_gpu(a, device: str = 'cuda') -> GArray: return a if isinstance(a, GArray) else GArray.from_nd(a if isinstance(a, NDArray) else _array(a), device)
def to_cpu(a) -> NDArray: return a._ensure_cpu() if isinstance(a, GArray) else a


def install(vp_module=None):
    """Nothing to do: tensors and modules move between devices with .to(), .cuda() and .cpu() as they are."""
