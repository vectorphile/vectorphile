"""Tensor: an array with a place in the gradient graph, and the functions that make tensors.

Names, arguments and conventions follow PyTorch. The operations are in vectorphile.core.ops, automatic differentiation is in
vectorphile.core.engine, and operators run in the C core (csrc/vp_tensor.h).
"""
from __future__ import annotations
import builtins as _b
import math
import weakref

from vectorphile._core import ops as _O, rng as _rng
from vectorphile._core._load import C as _C
from vectorphile._core.complex import ComplexNDArray
from vectorphile._core.dtypes import _DType, _KNOWN, _foreign, _resolve_dtype
from vectorphile._core.ndarray import NDArray, _prod, array as _array, from_nested as _from_nested
from vectorphile.core import engine as _E
from vectorphile.core.engine import grad_mode as _grad_enabled, wrap as _wrap

_F32, _I64, _BOOL = _DType('float32'), _DType('int64'), _DType('bool')
_DTYPE_MAP = {n: n for n in _KNOWN}


class Tensor(_C.TensorBase):
    """A multi-dimensional array whose operations can be differentiated.

        x = vp.tensor([1.0, 2.0, 3.0], requires_grad=True)
        (x ** 2).sum().backward()
        x.grad                                                  # tensor([2., 4., 6.])

    Tensor(data) shares the memory of an array or tensor and turns numbers and lists into float32; vp.tensor(data) copies and
    keeps the type."""
    __array_priority__ = 1000                                  # NumPy leaves operators with a Tensor to the Tensor

    def __init__(self, data, dtype=None, device='cpu', requires_grad=False):
        self._data = _data_of(data, dtype)
        if requires_grad: self.requires_grad = True
        if device is not None and device != 'cpu': _move(self, device)

    # ── what it is ──
    def dim(self): return self._data.ndim
    def numel(self): return self._data.size
    nelement = numel
    def element_size(self): return self._data.itemsize
    itemsize = property(element_size)
    nbytes = property(lambda self: self._data.itemsize * self._data.size)
    def size(self, dim=None): return self._data.shape if dim is None else self._data.shape[dim]
    def is_floating_point(self): return self._data.dtype.is_floating_point
    is_cuda = property(lambda self: str(self.device).startswith('cuda'))
    is_sparse = is_quantized = is_meta = False
    layout = 'strided'
    itemsize_of = staticmethod(NDArray.itemsize_of)

    def __repr__(self): return _text(self)
    __str__ = __repr__
    def __format__(self, spec): return format(self.item(), spec) if spec and self._data.size == 1 else format(repr(self), spec)
    def __contains__(self, value): return _b.bool((self == value)._data.any())
    def __complex__(self): return _b.complex(self.item())
    def __dir__(self): return _b.sorted(set(dir(type(self))) | set(self.__dict__))

    # ── its memory ──
    @property
    def data(self):
        """The same memory without the history: changes to it are not recorded."""
        return self.detach()

    @data.setter
    def data(self, value):
        d = getattr(value, '_data', value)
        self._data = d if isinstance(d, (NDArray, ComplexNDArray)) or hasattr(d, '_ensure_cpu') else _array(d)
        if hasattr(value, 'device'): self.device = value.device

    def storage(self): return self._cpu_data()._get_buf()
    untyped_storage = storage
    def storage_offset(self): return self._data._geom()[2]
    def data_ptr(self): buf, _, off = self._cpu_data()._geom(); return buf.buffer_info()[0] + off * self._data.itemsize if hasattr(buf, 'buffer_info') else id(buf)
    def stride(self, dim=None): st = self._data._geom()[1]; return st if dim is None else st[dim]
    def is_contiguous(self, memory_format=None):
        d = self._data
        return type(d) is not NDArray or _dense(d)

    def _cpu_data(self): d = self._data; return d._ensure_cpu() if hasattr(d, '_ensure_cpu') else d

    def numpy(self, *, force=False):
        """A NumPy array on the same memory (a copy for a tensor on a device)."""
        if self.requires_grad and not force: raise RuntimeError("numpy() of a tensor that requires a gradient: use detach().numpy()")
        return self._cpu_data().numpy()

    def __array__(self, dtype=None, copy=None):
        a = self._cpu_data().__array__()
        return a.astype(dtype) if dtype is not None and a.dtype != dtype else a.copy() if copy else a

    def item(self): return self._cpu_data().item()
    def tolist(self): return self._cpu_data().tolist()

    # ── gradients ──
    def backward(self, gradient=None, retain_graph=None, create_graph=False, inputs=None):
        """Computes the gradients of the leaves this tensor was made from and adds them to their .grad."""
        _E.backward(self, gradient, retain_graph, create_graph, inputs)

    def detach(self):
        """A tensor with the same memory and no history."""
        d = self._data
        return _wrap(_C.region(d, Ellipsis) if type(d) is NDArray else d, self.device)

    def detach_(self):
        self._node = None; self._base = None; self.requires_grad = False
        return self

    def requires_grad_(self, requires_grad=True):
        if requires_grad and not (self.dtype.is_floating_point or self.dtype.is_complex): raise RuntimeError("only tensors of floating point numbers can require gradients")
        if not requires_grad and not self.is_leaf: raise RuntimeError("only a leaf can stop requiring a gradient; use detach()")
        self.requires_grad = requires_grad
        return self

    def retain_grad(self):
        """Keep the gradient in .grad, which only leaves do otherwise."""
        node = self._node
        if node is not None: self._retain_grad = True; node.owner = weakref.ref(self)

    retains_grad = property(lambda self: self._retain_grad)

    def register_hook(self, hook):
        """Calls hook(gradient) when the gradient of this tensor is known; what it returns, if anything, replaces it."""
        node = self._node
        if node is None:
            if not self.requires_grad: raise RuntimeError("register_hook: the tensor does not require a gradient")
            hooks = self.__dict__.get('_backward_hooks')
            if hooks is None: hooks = self.__dict__['_backward_hooks'] = _E.Hooks()
        else:
            hooks = node.hooks
            if hooks is None: hooks = node.hooks = _E.Hooks()
        return hooks.add(hook)

    def zero_grad(self, set_to_none=True): self.grad = None

    # ── type and place ──
    def to(self, *args, device=None, dtype=None, copy=False, non_blocking=False, memory_format=None):
        """x.to(device), x.to(dtype), x.to(device, dtype) or x.to(other). x itself when nothing changes, unless copy is set."""
        for a in args:
            if isinstance(a, Tensor): device, dtype = a.device, a.dtype
            elif a is None or isinstance(a, _b.bool): continue                                                 # non_blocking by position
            elif _is_dtype(a): dtype = a
            else: device = a
        r = self if dtype is None else _ops.cast(self, dtype)
        if device is not None and str(device) != str(self.device): r = _moved(r, str(device))
        return r.clone() if copy and r is self else r

    def cpu(self): return self if self.device == 'cpu' else _moved(self, 'cpu')
    def cuda(self, device=None, non_blocking=False): return self.to('cuda' if device is None or isinstance(device, _b.int) else device)
    def type(self, dtype=None): return self.dtype if dtype is None else _ops.cast(self, dtype)
    def type_as(self, other): return _ops.cast(self, other.dtype)
    def float(self): return _ops.cast(self, 'float32')
    def double(self): return _ops.cast(self, 'float64')
    def half(self): return _ops.cast(self, 'float16')
    def bfloat16(self): return _ops.cast(self, 'bfloat16')
    def int(self): return _ops.cast(self, 'int32')
    def long(self): return _ops.cast(self, 'int64')
    def short(self): return _ops.cast(self, 'int16')
    def char(self): return _ops.cast(self, 'int8')
    def byte(self): return _ops.cast(self, 'uint8')
    def bool(self): return _ops.cast(self, 'bool')
    def cfloat(self): return _ops.cast(self, 'complex64')
    def cdouble(self): return _ops.cast(self, 'complex128')
    def is_complex(self): return self._data.dtype.is_complex
    def is_signed(self): return self._data.dtype.is_signed
    def pin_memory(self): return self
    def is_pinned(self): return False
    def share_memory_(self): return self
    def is_shared(self): return False

    # ── shapes and new tensors ──
    def view(self, *shape):
        if len(shape) == 1 and _is_dtype(shape[0]): return _reinterpret(self, _resolve_dtype(shape[0]))
        return _ops.reshape(self, *shape)

    def view_as(self, other): return _ops.reshape(self, other.shape)
    reshape_as = view_as

    def new_tensor(self, data, dtype=None, device=None, requires_grad=False): return tensor(data, dtype or self.dtype, device or self.device, requires_grad)
    def new_zeros(self, *size, dtype=None, device=None, requires_grad=False): return zeros(*size, dtype=dtype or self.dtype, device=device or self.device, requires_grad=requires_grad)
    def new_ones(self, *size, dtype=None, device=None, requires_grad=False): return ones(*size, dtype=dtype or self.dtype, device=device or self.device, requires_grad=requires_grad)
    def new_empty(self, *size, dtype=None, device=None, requires_grad=False): return empty(*size, dtype=dtype or self.dtype, device=device or self.device, requires_grad=requires_grad)
    def new_full(self, size, fill_value, dtype=None, device=None, requires_grad=False): return full(size, fill_value, dtype=dtype or self.dtype, device=device or self.device, requires_grad=requires_grad)

    def set_(self, source): self.data = source; return self
    def apply_(self, f): return self.copy_(_wrap(_array(list(map(f, self._cpu_data().to_flat_list())), self.dtype).reshape(self.shape)))
    def to_sparse(self): return SparseTensor.of(self)
    def to_dense(self): return self
    def _sum_all(self): return _ops.sum(self)
    def _mean_all(self): return _ops.mean(self)

    # ── copying ──
    def __copy__(self):
        t = _wrap(self._data, self.device)
        return _with_state(t, self)

    def __deepcopy__(self, memo):
        t = memo[id(self)] = _wrap(self._data.copy(), self.device)
        import copy
        _with_state(t, self)
        if self.grad is not None: t.grad = copy.deepcopy(self.grad, memo)
        for k, v in self.__dict__.items():
            if k != '_backward_hooks': t.__dict__[k] = copy.deepcopy(v, memo)
        return t

    def __reduce_ex__(self, protocol):
        return _rebuild, (type(self), self._cpu_data(), self.requires_grad, self.device, {k: v for k, v in self.__dict__.items() if k != '_backward_hooks'})


def _with_state(t, like):
    if like.requires_grad: t.requires_grad = True
    if type(like) is not Tensor: t.__class__ = type(like)
    return t


def _rebuild(cls, data, requires_grad, device='cpu', state=None):
    t = cls.__new__(cls)
    t._data = data
    if requires_grad: t.requires_grad = True
    if state: t.__dict__.update(state)
    if device != 'cpu': _move(t, device)
    return t


def _is_dtype(a):
    if isinstance(a, str): return a.rpartition('.')[2] in _KNOWN or a in ('float', 'double', 'half', 'int', 'long', 'short', 'char', 'byte')
    return isinstance(a, type) and _foreign(a) is not None or _foreign(a) is not None


def _dense(d):
    n = 1
    for size, step in zip(reversed(d.shape), reversed(d._geom()[1])):
        if size != 1 and step != n: return False
        n *= size
    return True


def _reinterpret(x, dtype):
    """The same bytes as another type of the same size."""
    d = x._data
    if d.dtype.itemsize != dtype.itemsize: raise ValueError(f"view: {d.dtype} and {dtype} differ in size")
    return _wrap(NDArray(d.contiguous()._codes().tobytes(), d.shape, None, dtype), x.device)


def _data_of(data, dtype=None):
    """The array for Tensor(data)."""
    if isinstance(data, _C.TensorBase): data = data._data
    if type(data) is NDArray: return data if dtype is None else data.astype(dtype, copy=False)
    if isinstance(data, ComplexNDArray) or hasattr(data, '_ensure_cpu'): return data if dtype is None else data.astype(dtype)
    if dtype is None and isinstance(data, (list, tuple, range)):
        a = _nested(data, None)
        return a.astype(_F32) if a.dtype is _I64 else a
    if isinstance(data, _b.complex): return ComplexNDArray.from_scalars([data]).reshape(())
    if isinstance(data, _b.bool) and dtype is None: dtype = _BOOL
    return _array(data, dtype, copy=False)


def _nested(data, dtype):
    try: return _from_nested(data, None if dtype is None else _resolve_dtype(dtype))
    except TypeError:
        if dtype is None: return _from_nested(data, _DType('complex64'))
        raise


def _moved(x, device):
    """x in the memory of another device; the gradient goes back to where x is."""
    from vectorphile import gpu
    if device == 'auto': device = gpu._DEFAULT_DEVICE
    d = x._data
    if device == 'cpu':
        if not hasattr(d, '_ensure_cpu'): return x
        t = _E.record(d._ensure_cpu(), (x,), lambda g, where=x.device: gpu.to_gpu(g, where), (), None)
    else:
        if device.startswith('cuda') and not gpu.AVAILABLE or hasattr(d, '_ensure_cpu'): return x                    # without a GPU everything stays on the CPU
        t = _E.record(gpu.to_gpu(d, device), (x,), lambda g: g._ensure_cpu(), (), None)
    t.device = device
    return t


def _move(x, device):
    """x itself put into the memory of another device."""
    t = _moved(x.detach(), str(device))
    x._data = t._data
    x.device = t.device
    if x.grad is not None: x.grad = _moved(x.grad.detach(), str(device))
    return x


# ── making tensors ─────────────────────────────────────────────────────────────────────────────────

def _shape(shape):
    if len(shape) == 1 and isinstance(shape[0], (tuple, list)): shape = shape[0]
    return shape if type(shape) is tuple else tuple(shape)


def _made(d, device, requires_grad):
    t = _wrap(d)
    if requires_grad: t.requires_grad = True
    return t if device == 'cpu' or device is None else _move(t, device)


def tensor(data, dtype=None, device='cpu', requires_grad=False, pin_memory=False) -> Tensor:
    """A new tensor with a copy of data: numbers, nested lists, arrays or tensors. Integers become int64, floating point
    numbers float32, arrays keep their type."""
    d = data._data if isinstance(data, _C.TensorBase) else data
    if isinstance(d, (_b.int, _b.float)) and dtype is None: d = _O.full((), d)
    elif isinstance(d, _b.complex): d = ComplexNDArray.from_scalars([d]).reshape(())
    elif hasattr(d, '_ensure_cpu'): d = d.copy()
    elif isinstance(d, (list, tuple, range)): d = _nested(d, dtype)
    else: d = _array(d, dtype)
    if requires_grad and dtype is None and d.dtype is _I64: d = d.astype(_F32)                                  # integers have no gradient
    return _made(d, device, requires_grad)


def as_tensor(data, dtype=None, device=None) -> Tensor:
    """data as a tensor, without a copy where possible"""
    if isinstance(data, Tensor): return data.to(device, dtype=dtype)
    return _made(data if type(data) is NDArray and dtype is None else _nested(data, dtype) if isinstance(data, (list, tuple, range)) else _array(data, dtype, copy=False), device, False)


asarray = as_tensor
def zeros(*shape, dtype=_F32, device='cpu', requires_grad=False) -> Tensor: return _made(_C.full(_shape(shape), 0, _resolve_dtype(dtype)), device, requires_grad)
def ones(*shape, dtype=_F32, device='cpu', requires_grad=False) -> Tensor: return _made(_C.full(_shape(shape), 1, _resolve_dtype(dtype)), device, requires_grad)


def empty(*shape, dtype=_F32, device='cpu', requires_grad=False) -> Tensor:
    """A tensor with undefined contents."""
    return _made(_C.full(_shape(shape), None, _resolve_dtype(dtype)), device, requires_grad)


def full(size, fill_value, dtype=None, device='cpu', requires_grad=False) -> Tensor:
    """A tensor filled with one number; its type follows from the number unless given."""
    return _made(_O.full((size,) if isinstance(size, _b.int) else tuple(size), fill_value.item() if isinstance(fill_value, Tensor) else fill_value, dtype), device, requires_grad)


def eye(n, m=None, dtype=_F32, device='cpu', requires_grad=False) -> Tensor:
    from vectorphile._core.ndarray import eye as f
    return _made(f(n, m, 0, dtype), device, requires_grad)


def arange(start, stop=None, step=1, dtype=None, device='cpu', requires_grad=False) -> Tensor:
    """The numbers from start up to, but not including, stop."""
    return _made(_O.arange(start, stop, step, dtype), device, requires_grad)


def linspace(start, stop, num=None, dtype=_F32, device='cpu', requires_grad=False, *, steps=None) -> Tensor:
    from vectorphile._core.ndarray import linspace as f
    n = num if num is not None else 100 if steps is None else steps
    return _made(f(start, stop, n, True, dtype), device, requires_grad)


def logspace(start, stop, num=100, base=10.0, dtype=_F32, device='cpu', requires_grad=False) -> Tensor:
    from vectorphile._core.ndarray import linspace as f
    return _made(_O.exp(f(start, stop, num, True, 'float64') * math.log(base)).astype(dtype), device, requires_grad)


def _drawn(draw):
    def f(*shape, dtype=_F32, device='cpu', requires_grad=False, generator=None): return _made(draw(_shape(shape), dtype), device, requires_grad)
    return f


rand, randn = _drawn(lambda shape, dtype: _rng.uniform(0.0, 1.0, shape, dtype)), _drawn(lambda shape, dtype: _rng.normal(0.0, 1.0, shape, dtype))
rand.__name__ = 'rand'; rand.__doc__ = "Random numbers, uniform in [0, 1)."
randn.__name__ = 'randn'; randn.__doc__ = "Random numbers from the standard normal distribution."


def randint(low, high=None, shape=None, dtype=_I64, device='cpu', requires_grad=False, *, size=None, generator=None) -> Tensor:
    """Random integers from [low, high). randint(high, shape) starts at 0."""
    if isinstance(high, (tuple, list)): low, high, shape = 0, low, high
    if high is None: low, high = 0, low
    return _made(_rng.integers(low, high, shape if size is None else size, dtype), device, requires_grad)


def randperm(n, dtype=_I64, device='cpu', generator=None) -> Tensor:
    """The integers 0 to n - 1 in random order."""
    return _made(_rng.permutation(n).astype(dtype, copy=False), device, False)


def from_numpy(a) -> Tensor:
    """A tensor with a copy of a NumPy array, in its type."""
    from vectorphile._core.ndarray import from_numpy as f
    d = f(a)
    return _wrap(d)


def _like(make):
    def f(input, *args, dtype=None, device=None, requires_grad=False):
        return make(tuple(input.shape), *args, dtype=dtype or input.dtype, device=device or input.device, requires_grad=requires_grad)
    return f


zeros_like, ones_like, empty_like, full_like, rand_like, randn_like = map(_like, (zeros, ones, empty, full, rand, randn))
def randint_like(input, low, high=None, dtype=None): return randint(low, high, tuple(input.shape), dtype or input.dtype) if high is not None else randint(0, low, tuple(input.shape), dtype or input.dtype)


for _name in 'zeros ones empty full eye arange linspace rand randn randint from_numpy'.split(): setattr(Tensor, _name, staticmethod(globals()[_name]))


def vmap(fn, in_dims=0, out_dims=0, randomness='error'):
    """A function that applies fn to every slice of its arguments along in_dims and stacks the results along out_dims. in_dims
    may be a tuple with one entry per argument, None for arguments that are passed as they are."""
    def mapped(*args, **kw):
        dims = in_dims if isinstance(in_dims, (tuple, list)) else [in_dims if isinstance(a, Tensor) else None for a in args]
        if len(dims) != len(args): raise ValueError(f"vmap: {len(dims)} entries of in_dims for {len(args)} arguments")
        rows = [None if d is None else _ops.unbind(a, d) for a, d in zip(args, dims)]
        n = {len(r) for r in rows if r is not None}
        if len(n) != 1: raise ValueError("vmap: the mapped dimensions must have one length" if n else "vmap: no argument is mapped")
        out = [fn(*(a if r is None else r[i] for a, r in zip(args, rows)), **kw) for i in range(n.pop())]
        def join(parts, dim):
            if isinstance(parts[0], (tuple, list)): return type(parts[0])(join(p, dim[i] if isinstance(dim, (tuple, list)) else dim) for i, p in enumerate(zip(*parts)))
            return _ops.stack(parts, dim)
        return join(out, out_dims)
    return mapped


# ── text ───────────────────────────────────────────────────────────────────────────────────────────

def _numbers(d, edge):
    """How to write the numbers of an array: a function to text."""
    if d.dtype.kind != 'f': return lambda v: str(v)
    v = [_b.abs(x) for x in (d if d.size <= 1000 else _edges(d, edge)).to_flat_list() if x and math.isfinite(x)]
    if not v: return lambda x: f'{x:.0f}.' if math.isfinite(x) else str(x)
    lo, hi = _b.min(v), _b.max(v)
    whole = _b.all(x == int(x) for x in v if x < 1e15)
    if hi > 1e8 or hi / lo > 1000.0 or not whole and lo < 1e-4: form = lambda x: f'{x:.4e}'
    else: form = (lambda x: f'{x:.0f}.') if whole else (lambda x: f'{x:.4f}')
    return lambda x: form(x) if math.isfinite(x) else str(x)


def _edges(d, edge):
    for a in range(d.ndim):
        if d.shape[a] > 2 * edge: d = _O.concatenate([d[(slice(None),) * a + (slice(0, edge),)], d[(slice(None),) * a + (slice(-edge, None),)]], a)
    return d


def _text(t, edge=3, width=80):
    d = t._data
    if d is None: return 'tensor(<no data>)'
    if hasattr(d, '_ensure_cpu'): d = d._ensure_cpu()
    if isinstance(d, ComplexNDArray): return _finish_text(repr(d.tolist()) if d.size <= 1000 else repr(d), t)
    write, short = _numbers(d, edge), d.size > 1000
    shown = _edges(d, edge) if short else d
    pad = _b.max((len(write(v)) for v in shown.to_flat_list()), default=0) if d.ndim else 0

    def show(x, indent):
        if not isinstance(x, NDArray): return write(x).rjust(pad)
        if x.ndim == 0: return write(x.item())
        n = x.shape[0]
        rows = range(n) if not short or n <= 2 * edge else [*range(edge), None, *range(n - edge, n)]
        parts = ['...' if i is None else show(x[i], indent + 1) for i in rows]
        if x.ndim > 1: return '[' + (',' + '\n' * (x.ndim - 1) + ' ' * (indent + 1)).join(parts) + ']'
        per = _b.max(1, (width - indent) // (pad + 2))
        return '[' + (',\n' + ' ' * (indent + 1)).join(', '.join(parts[i:i + per]) for i in range(0, len(parts), per)) + ']'
    return _finish_text(show(d, 7) if d.size or d.ndim == 0 else '[]', t)


def _finish_text(body, t):
    extra = []
    if not t._data.size: extra.append(f'size={tuple(t.shape)}')
    if t.dtype not in ('float32', 'int64', 'bool', 'complex64'): extra.append(f'dtype=vp.{t.dtype}')
    if t.device != 'cpu': extra.append(f"device='{t.device}'")
    if t._node is not None: extra.append(f'grad_fn=<{_node_name(t._node)}>')
    elif t.requires_grad: extra.append('requires_grad=True')
    return f"tensor({', '.join([body, *extra])})"


def _node_name(node):
    fn = node.vjp
    return getattr(fn, '__name__', type(fn).__name__).lstrip('_').removeprefix('v_') or 'Function'


# ── sparse tensors ─────────────────────────────────────────────────────────────────────────────────

class SparseTensor:
    """The elements of a tensor that are not zero: indices of shape (ndim, nnz), values of shape (nnz,) and the size."""

    def __init__(self, indices, values, size):
        self.indices, self.values, self.size = indices, values, tuple(size)
        self._grad = None

    @classmethod
    def of(cls, x):
        at = _ops.nonzero(x, True)
        return cls(_ops.stack(at), x[at], x.shape)

    shape = property(lambda self: self.size)
    ndim = property(lambda self: len(self.size))
    dtype = property(lambda self: self.values.dtype)
    nnz = property(lambda self: self.__dict__.get('_nnz_actual', self.values.shape[0]))
    requires_grad = property(lambda self: self.values.requires_grad)

    def to_dense(self):
        """The whole tensor. Values at the same place are added up."""
        n = self.nnz
        at = tuple(_ops.cast(i, _I64)[:n] for i in self.indices)
        return _ops.index_put(zeros(self.size, dtype=self.values.dtype), at, self.values[:n], accumulate=True)

    def __repr__(self): return f'SparseTensor(size={self.size}, nnz={self.nnz})'


def _sparse_embedding_lookup(weight, indices_list, embedding_dim=None):
    """The rows of weight with the given numbers."""
    return _ops.index_select(weight, 0, list(indices_list))


# ── names other modules use ────────────────────────────────────────────────────────────────────────

_tensor_from_nd_f32 = _wrap
_nd_concatenate, _nd_stack, _nd_split, _nd_pad, _nd_tile, _nd_roll, _nd_swapaxes, _nd_moveaxis, _nd_diag, _nd_tril, _nd_triu, _nd_atleast_nd, _nd_meshgrid, _nd_argsort, _nd_sort, _nd_diff, \
    _nd_bincount, _nd_histogram, _nd_broadcast_to, _nd_where, _nd_einsum, _nd_gradient, _nd_linalg_norm = (
        _O.concatenate, _O.stack, _O.split, _O.pad, _O.tile, _O.roll, _O.swapaxes, _O.moveaxis, _O.diag, _O.tril, _O.triu, _O.atleast_nd, _O.meshgrid, _O.argsort, _O.sort, _O.diff,
        _O.bincount, _O.histogram, _O.broadcast_to, _O.where, _O.einsum, _O.gradient, _O.norm)
def _nd_flip(a, axis=None, dims=None): return _O.flip(a, dims if axis is None else axis)
def _nd_cumsum(a, axis=0): return _O.cumsum(a, axis)
def _nd_unique(a): return _O.unique(a)[0]
def _nd_to_np(a, dtype=None): a = _O.as_array(a).numpy(); return a if dtype is None else a.astype(dtype)
def _np_to_nd(a, shape=None): a = _array(a); return a if shape is None else a.reshape(shape)


from vectorphile.core import ops as _ops  # noqa: E402  (needs Tensor)

_E.Tensor = Tensor
_ops.install(Tensor, globals())
_C.setup_tensor(Tensor, _ops.arith, _ops.into, _ops._unary_code, _ops.getitem, _ops.setitem, _ops.matmul, _E.fit, _E._legacy, _E._run_hooks, _ops.refresh, _E._place)
