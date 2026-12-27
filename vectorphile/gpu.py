"""Arrays in the memory of a GPU.

GArray has the operations of an NDArray. Arithmetic, matrix products, the usual functions, sums, extremes and softmax of float32 values run on
the GPU (_vp_gpu, scripts/build_vp_gpu_win.bat); everything else is computed on the CPU and copied back when it is needed there. Most
operations on tensors still take that second way, which is slower than staying on the CPU, so tensors only move to the GPU when the
environment variable VECTORPHILE_GPU is 1. Otherwise AVAILABLE is False and they stay on the CPU."""
from __future__ import annotations
import math
import os

from vectorphile._core.indexing import broadcast_shapes
from vectorphile._core.ndarray import NDArray, _axis, array as _array, full as _full, ones as _ones, zeros as _zeros

try: from vectorphile._core import _vp_gpu as _C
except ImportError: _C = None


def device():
    """The compiled GPU layer with its kernels loaded, or None when there is no NVIDIA GPU"""
    global _ready
    if _ready is None:
        _ready = False
        if _C is not None and _C.device_count():
            from vectorphile import _core
            try:
                with open(os.path.join(os.path.dirname(_core.__file__), 'vp_gpu.ptx'), 'rb') as f: _C.init(f.read())
                _ready = True
            except (OSError, RuntimeError) as e:
                import warnings
                warnings.warn(f'The GPU is not used: {e}')
    return _C if _ready else None


_ready = None
_CUDA_OK = os.environ.get('VECTORPHILE_GPU') == '1' and device() is not None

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
        if self._nd is None: a = _zeros((self.size,)); _C.d2h(self._mem, a._get_buf()); self._nd = a.reshape(self.shape)
        return self._nd

    get = _ensure_cpu

    def _cuda_buf(self):
        """The buffer on the GPU, filled if needed; None for other types than float32 and without the extension"""
        if self._mem is None and _CUDA_OK and self.dtype == 'float32': self._mem = _C.h2d(self._nd.contiguous()._get_buf())
        return self._mem

    size = property(lambda self: math.prod(self.shape))
    ndim = property(lambda self: len(self.shape))
    nbytes = property(lambda self: self.size * self.dtype.itemsize if hasattr(self.dtype, 'itemsize') else 4 * self.size)
    T = property(lambda self: self.transpose())

    def _new(self, r): return GArray(r, None, self.device) if isinstance(r, NDArray) else tuple(map(self._new, r)) if isinstance(r, tuple) else r
    def _on(self): return _CUDA_OK and self.dtype == 'float32'

    def _binary(self, name, o, swap=False):
        """The kernel `name` for self and o, broadcast against each other; None when it has to be computed on the CPU"""
        if not self._on(): return None
        if isinstance(o, GArray):
            if not o._on(): return None
            shape = self.shape if o.shape == self.shape else broadcast_shapes(self.shape, o.shape)
            b = o._cuda_buf(), 0, _strides(o.shape, shape)
        elif type(o) in (int, float): shape, b = self.shape, o
        else: return None
        a = self._cuda_buf(), 0, _strides(self.shape, shape)
        return GArray(_C.binary(name, shape, b, a) if swap else _C.binary(name, shape, a, b), shape, self.device)

    def _unary(self, name, *args): return GArray(_C.unary(name, self.shape, (self._cuda_buf(), 0, _strides(self.shape, self.shape)), *args), self.shape, self.device)

    def _reduce(self, name, axis, keepdims):
        """A reduction over an axis, a tuple of axes or everything; None when it has to be computed on the CPU"""
        nd = self.ndim
        if not self._on() or name in ('max', 'min') and not self.size: return None
        gone = set(range(nd)) if axis is None else {_axis(a, nd) for a in (axis if isinstance(axis, (tuple, list)) else (axis,))}
        order, st = [i for i in range(nd) if i not in gone] + sorted(gone), _strides(self.shape, self.shape)
        r = _C.reduce(name, tuple(self.shape[i] for i in order), (self._cuda_buf(), 0, tuple(st[i] for i in order)), nd - len(gone))
        return GArray(r, tuple(1 if i in gone else n for i, n in enumerate(self.shape) if keepdims or i not in gone), self.device)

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

    def transpose(self, *axes) -> 'GArray':
        axes = tuple(axes[0]) if len(axes) == 1 and isinstance(axes[0], (tuple, list)) else axes if axes and axes[0] is not None else tuple(range(self.ndim))[::-1]
        if not self._on(): return self._new(self._ensure_cpu().transpose(axes))
        axes = tuple(_axis(a, self.ndim) for a in axes)
        if sorted(axes) != list(range(self.ndim)): raise ValueError(f'{axes} is not an order of {self.ndim} axes')
        st, shape = _strides(self.shape, self.shape), tuple(self.shape[a] for a in axes)
        return GArray(_C.unary('copy', shape, (self._cuda_buf(), 0, tuple(st[a] for a in axes))), shape, self.device)

    def sum(self, axis=None, keepdims=False, **kw): r = None if kw else self._reduce('sum', axis, keepdims); return self._new(self._ensure_cpu().sum(axis, keepdims=keepdims, **kw)) if r is None else r
    def max(self, axis=None, keepdims=False): r = self._reduce('max', axis, keepdims); return self._new(self._ensure_cpu().max(axis, keepdims=keepdims)) if r is None else r
    def min(self, axis=None, keepdims=False): r = self._reduce('min', axis, keepdims); return self._new(self._ensure_cpu().min(axis, keepdims=keepdims)) if r is None else r

    def __matmul__(self, o):
        if isinstance(o, GArray) and self._on() and o._on() and self.ndim > 1 and o.ndim > 1 and self.shape[-1] == o.shape[-2]:
            (*sa, m, k), (*sb, _, n) = self.shape, o.shape
            batch = tuple(sa) if sa == sb else broadcast_shapes(tuple(sa), tuple(sb))
            count, a, b = math.prod(batch), math.prod(sa), math.prod(sb)
            if a in (1, count) and b in (1, count) and count < 65536:          # every matrix is used once, or one matrix for all
                r = _C.gemm(count, m, k, n, (self._cuda_buf(), 0, (0 if a == 1 else m * k, k, 1)), (o._cuda_buf(), 0, (0 if b == 1 else k * n, n, 1)))
                return GArray(r, (*batch, m, n), self.device)
        return self._new(self._ensure_cpu() @ _host(o))

    def relu(self): return self._unary('relu') if self._on() else self._new(self._ensure_cpu() * (self._ensure_cpu() > 0))

    def softmax(self, axis: int = -1):
        from vectorphile._core.ndarray import softmax
        if self._on() and self.ndim and self.size and _axis(axis, self.ndim) == self.ndim - 1:
            return GArray(_C.softmax(self._cuda_buf(), 0, self.size // self.shape[-1], self.shape[-1], False), self.shape, self.device)
        return self._new(softmax(self._ensure_cpu(), axis))

    def sigmoid(self):
        if self._on(): return self._unary('sigmoid')
        from vectorphile._core.arith import fn; return self._new(fn('sigmoid', self._ensure_cpu()))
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


def _strides(shape, to):
    """Steps in elements through a contiguous array of `shape`, broadcast to the shape `to`"""
    out, step = [0] * len(to), 1
    for i in range(1, len(shape) + 1):
        if shape[-i] != 1: out[-i] = step
        step *= shape[-i]
    return tuple(out)


def _operators():
    def forward(name): return lambda self, *o: self._new(getattr(self._ensure_cpu(), name)(*map(_host, o)))

    def fast(name, kernel, swap):
        def f(self, o): r = self._binary(kernel, o, swap); return self._new(getattr(self._ensure_cpu(), name)(_host(o))) if r is None else r
        return f

    def fast_unary(name, kernel): return lambda self: self._unary(kernel) if self._on() else self._new(getattr(self._ensure_cpu(), name)())

    def changing(name):
        def f(self, o): r = getattr(self, name)(o); self._nd, self._mem = r._nd, r._mem; return self
        return f
    for n in 'sub truediv floordiv mod pow and or xor lshift rshift'.split(): setattr(GArray, f'__{n}__', forward(f'__{n}__')); setattr(GArray, f'__r{n}__', forward(f'__r{n}__')); setattr(GArray, f'__i{n}__', changing(f'__{n}__'))
    for n in 'eq ne lt le gt ge neg pos abs invert'.split(): setattr(GArray, f'__{n}__', forward(f'__{n}__'))
    for n, k in dict(add='add', sub='sub', mul='mul', truediv='div', mod='mod', pow='pow').items():
        setattr(GArray, f'__{n}__', fast(f'__{n}__', k, False)); setattr(GArray, f'__r{n}__', fast(f'__r{n}__', k, True)); setattr(GArray, f'__i{n}__', changing(f'__{n}__'))
    for n in ('neg', 'abs'): setattr(GArray, f'__{n}__', fast_unary(f'__{n}__', n))
    GArray.__rmatmul__ = lambda self, o: self._new(_host(o) @ self._ensure_cpu())
    GArray.__hash__ = None


_operators()


def zeros(shape: tuple, device: str = 'cuda') -> GArray: return GArray.from_nd(_zeros(shape), device)
def ones(shape: tuple, device: str = 'cuda') -> GArray: return GArray.from_nd(_ones(shape), device)
def full(shape: tuple, fill_value: float, device: str = 'cuda') -> GArray: return GArray.from_nd(_full(shape, fill_value, 'float32'), device)
def to_gpu(a, device: str = 'cuda') -> GArray: return a if isinstance(a, GArray) else GArray.from_nd(a if isinstance(a, NDArray) else _array(a), device)
def to_cpu(a) -> NDArray: return a._ensure_cpu() if isinstance(a, GArray) else a


def install(vp_module=None):
    """Nothing to do: tensors and modules move between devices with .to(), .cuda() and .cpu() as they are."""
