"""vectorphile.onnx: export a vectorphile model to ONNX, as torch.onnx.export does, without the onnx package.

    import vectorphile.onnx
    vectorphile.onnx.export(model, (x,), 'model.onnx', input_names=['image'], output_names=['logits'],
                            dynamic_axes={'image': {0: 'batch'}}, opset_version=17)

The model runs once on the example inputs while every operation on values that come from the inputs is recorded (a trace,
like torch.onnx with dynamo=False): parameters and buffers become initializers, Python control flow is fixed by the example,
and sizes read from inputs (x.shape) stay symbolic, so the axes named in dynamic_axes can change at run time. An operation
with no ONNX mapping raises NotImplementedError naming it, rather than producing a wrong graph.

InferenceSession('model.onnx').run(None, {'image': x}) runs a model, as onnxruntime does (see runtime.py)."""
import math
import threading

from vectorphile.onnx import _proto as P

__all__ = ['export', 'is_in_onnx_export', 'OnnxExporterError', 'scan', 'InferenceSession']

_TL = threading.local()
_INT64_MAX, _INT64_MIN = (1 << 63) - 1, -(1 << 63)


class OnnxExporterError(RuntimeError):
    pass


def is_in_onnx_export():
    return getattr(_TL, 'g', None) is not None


def _graph():
    return getattr(_TL, 'g', None)


# ===================================================================== symbolic sizes

class SymInt(int):
    """A size read from a traced tensor: an int for Python, and an expression the graph can compute at run time."""
    def __new__(cls, value, expr):
        o = int.__new__(cls, int(value))
        o.expr = expr
        return o

    def _bin(self, other, op, rev=False):
        if isinstance(other, bool) or not isinstance(other, int):
            v = getattr(int(self), ('__r%s__' if rev else '__%s__') % op)(other)
            return v
        a, b = (other, self) if rev else (self, other)
        v = getattr(int, '__%s__' % op)(int(a), int(b))
        if not isinstance(v, int):
            return v
        return SymInt(v, (op, a, b))

    def __add__(self, o): return self._bin(o, 'add')
    def __radd__(self, o): return self._bin(o, 'add', True)
    def __sub__(self, o): return self._bin(o, 'sub')
    def __rsub__(self, o): return self._bin(o, 'sub', True)
    def __mul__(self, o): return self._bin(o, 'mul')
    def __rmul__(self, o): return self._bin(o, 'mul', True)
    def __floordiv__(self, o): return self._bin(o, 'floordiv')
    def __rfloordiv__(self, o): return self._bin(o, 'floordiv', True)
    def __mod__(self, o): return self._bin(o, 'mod')
    def __neg__(self): return SymInt(-int(self), ('sub', 0, self))
    def __index__(self): return int(self)


def _has_sym(x):
    if isinstance(x, SymInt):
        return True
    if isinstance(x, (list, tuple)):
        return any(_has_sym(v) for v in x)
    if isinstance(x, slice):
        return _has_sym(x.start) or _has_sym(x.stop) or _has_sym(x.step)
    return False


# ===================================================================== the graph being built

class _Graph:
    def __init__(self, opset):
        self.opset = opset
        self.nodes, self.inits = [], []
        self.names = {}        # id(tensor) -> value name
        self.keep = []         # tensors named, kept alive so ids stay unique
        self.consts = {}       # id(constant tensor) -> initializer name
        self.small = {}        # (dtype, dims, bytes) -> initializer name
        self.shapes = {}       # value name -> Shape output name
        self.sym_cache = {}
        self.n = 0
        self.depth = 0
        self.packed, self.packed_out = {}, {}
        self.dyn_sizes, self.owned, self.frozen = set(), set(), []

    def fresh(self, hint='v'):
        self.n += 1
        return f'{hint}_{self.n}'

    def node(self, op, inputs, n_out=1, **attrs):
        outs = [self.fresh(op) for _ in range(n_out)]
        self.nodes.append(P.node(op, list(inputs), outs, name=f'{op}_{len(self.nodes)}', **attrs))
        return outs[0] if n_out == 1 else outs

    # -- values
    def traced(self, t):
        return id(t) in self.names

    def name(self, t, name):
        self.names[id(t)] = name
        self.keep.append(t)

    def constant(self, value, dtype=None):
        """Name of an initializer holding value (a tensor, NDArray, number or list)."""
        from vectorphile.core.tensor import Tensor
        if isinstance(value, Tensor):
            if id(value) in self.consts:
                return self.consts[id(value)]
            if self.dyn_sizes and id(value) not in self.owned and value.ndim and any(int(d) in self.dyn_sizes for d in value.shape):
                self.frozen.append(tuple(int(d) for d in value.shape))   # computed outside the trace: its size will not follow the input
            nm = self._init(value._data if dtype is None else value._data.astype(dtype))
            self.consts[id(value)] = nm
            self.keep.append(value)
            return nm
        from vectorphile._core.ndarray import NDArray, array
        if not isinstance(value, NDArray):
            if dtype is None:
                flat = value if isinstance(value, (list, tuple)) else [value]
                dtype = 'float32' if any(isinstance(v, float) for v in _flatten(flat)) else 'int64'
            value = array(value, dtype=dtype)
        elif dtype is not None and str(value.dtype) != dtype:
            value = value.astype(dtype)
        return self._init(value)

    def _init(self, a):
        dt = str(a.dtype)
        if dt in ('bfloat16', 'float16'):
            a, dt = a.astype('float32'), 'float32'
        raw = _raw(a)
        dims = tuple(int(d) for d in a.shape)
        key = (dt, dims, raw) if len(raw) <= 256 else None
        if key is not None and key in self.small:
            return self.small[key]
        nm = self.fresh('const')
        self.inits.append(P.tensor(nm, dims, dt, raw))
        if key is not None:
            self.small[key] = nm
        return nm

    def value(self, x, like=None):
        """Name for an operand: a traced tensor, a constant tensor or a Python number (in the dtype of like)."""
        from vectorphile.core.tensor import Tensor
        if isinstance(x, Tensor):
            return self.names[id(x)] if id(x) in self.names else self.constant(x)
        if isinstance(x, SymInt):
            return self.node('Squeeze', [self.sym(x), self.constant([0])])
        dt = _dt(like) if like is not None else ('float32' if isinstance(x, float) else 'int64')
        if isinstance(x, bool):
            dt = 'bool' if like is None else dt
        return self.constant(x, dt)

    # -- symbolic sizes as 1-D int64 tensors of length 1
    def shape_of(self, name):
        if name not in self.shapes:
            self.shapes[name] = self.node('Shape', [name])
        return self.shapes[name]

    def sym(self, s):
        if not isinstance(s, SymInt):
            return self.constant([int(s)])
        key = id(s)
        if key in self.sym_cache:
            return self.sym_cache[key][1]
        e = s.expr
        if e[0] == 'dim':
            out = self.node('Gather', [self.shape_of(e[1]), self.constant([e[2]])], axis=0)
        else:
            op = {'add': 'Add', 'sub': 'Sub', 'mul': 'Mul', 'floordiv': 'Div', 'mod': 'Mod'}[e[0]]
            out = self.node(op, [self.sym(e[1]), self.sym(e[2])])
        self.sym_cache[key] = (s, out)
        return out

    def shape_vec(self, dims):
        """A 1-D int64 tensor from a list of ints and SymInts."""
        if not _has_sym(list(dims)):
            return self.constant([int(d) for d in dims])
        return self.node('Concat', [self.sym(d) for d in dims], axis=0)


def _flatten(x):
    for v in x:
        if isinstance(v, (list, tuple)):
            yield from _flatten(v)
        else:
            yield v


def _raw(a):
    """Little-endian bytes of an NDArray, in C order."""
    import sys
    buf = a.copy()._get_buf()
    n = 1
    for d in a.shape:
        n *= int(d)
    if sys.byteorder != 'little':
        buf = type(buf)(buf.typecode, buf)
        buf.byteswap()
    return buf.tobytes()[:n * buf.itemsize]


def _dt(t):
    """The type a value has in the file. Half precision becomes float32 throughout: few ONNX operators have it on processors."""
    d = str(t._data.dtype) if hasattr(t, '_data') else 'float32' if isinstance(t, float) else 'int64'
    return 'float32' if d in ('float16', 'bfloat16') else d


# ===================================================================== interception

def _involves(g, args, kwargs):
    """2 when a traced tensor is among the arguments, 1 when only symbolic sizes are, 0 otherwise."""
    from vectorphile.core.tensor import Tensor

    def walk(x):
        if isinstance(x, Tensor):
            return 2 if g.traced(x) else 0
        if isinstance(x, SymInt):
            return 1
        if isinstance(x, (list, tuple)):
            return max((walk(v) for v in x), default=0)
        if isinstance(x, dict):
            return max((walk(v) for v in x.values()), default=0)
        if isinstance(x, slice):
            return max(walk(x.start), walk(x.stop), walk(x.step))
        return 0
    return max([walk(a) for a in args] + [walk(v) for v in kwargs.values()] + [0])


def _outputs_traced(g, out):
    from vectorphile.core.tensor import Tensor
    if isinstance(out, Tensor):
        return g.traced(out)
    if isinstance(out, (list, tuple)):
        return all(_outputs_traced(g, o) for o in out if isinstance(o, Tensor))
    return True


def _wrap(name, orig, sym):
    """orig, recorded as an ONNX operation by sym(g, out, *args, **kwargs) when traced values flow in. Without sym the call
    runs as it is (its inner operations are recorded); if it then returns an unrecorded tensor, the operation has no mapping."""
    def f(*args, **kwargs):
        g = getattr(_TL, 'g', None)
        level = 0 if g is None or g.depth else _involves(g, args, kwargs)
        if not level:
            return orig(*args, **kwargs)
        if sym is None:
            out = orig(*args, **kwargs)
            if level == 2 and not _outputs_traced(g, out):   # with sizes alone the result is a constant of the example
                raise NotImplementedError(f'ONNX export: {name} has no ONNX mapping yet')
            return out
        g.depth += 1
        try:
            out = orig(*args, **kwargs)
        finally:
            g.depth -= 1
        r = sym(g, out, *args, **kwargs)
        if r is not None:
            _bind(g, out, r)
        return out
    f.__wrapped__ = orig
    f.__name__ = getattr(orig, '__name__', name)
    return f


def _bind(g, out, names):
    from vectorphile.core.tensor import Tensor
    if isinstance(out, Tensor):
        g.name(out, names if isinstance(names, str) else names[0])
    elif isinstance(out, (list, tuple)):
        for o, n in zip(out, names):
            if isinstance(o, Tensor) and n is not None:
                g.name(o, n)


# ===================================================================== operation mappings

def _cast(g, name, src, dst):
    return name if src == dst else g.node('Cast', [name], to=P.DTYPES[dst])


def _elementwise(op):
    def sym(g, out, a, b=None, *rest, **kw):
        if 'alpha' in kw and kw['alpha'] not in (None, 1):
            b = b * kw['alpha'] if not hasattr(b, '_data') else b
        dt = _dt(out)
        x = _cast(g, g.value(a, like=out), _dt(a) if hasattr(a, '_data') else dt, dt)
        y = _cast(g, g.value(b, like=out), _dt(b) if hasattr(b, '_data') else dt, dt)
        return g.node(op, [x, y])
    return sym


def _relem(op):
    e = _elementwise(op)
    return lambda g, out, a, b, *r, **k: e(g, out, b, a)


def _compare(op, negate=False):
    def sym(g, out, a, b):
        ref = a if hasattr(a, '_data') else b
        dt = _dt(ref)
        x = _cast(g, g.value(a, like=ref), _dt(a) if hasattr(a, '_data') else dt, dt)
        y = _cast(g, g.value(b, like=ref), _dt(b) if hasattr(b, '_data') else dt, dt)
        r = g.node(op, [x, y])
        return g.node('Not', [r]) if negate else r
    return sym


def _unary(op, **attrs):
    def sym(g, out, x, *a, **k):
        v = _cast(g, g.value(x), _dt(x), _dt(out))
        return g.node(op, [v], **attrs)
    return sym


def _sym_logsigmoid(g, out, x, *a, **k):
    return g.node('Neg', [g.node('Softplus', [g.node('Neg', [g.value(x)])])])


def _sym_softsign(g, out, x, *a, **k):
    return g.node('Softsign', [g.value(x)])


def _sym_prelu(g, out, x, weight):
    w = g.value(weight)
    if len(x.shape) > 2 and int(math.prod(weight.shape)) > 1:
        w = g.node('Reshape', [w, g.constant([-1] + [1] * (len(x.shape) - 2))])
    return g.node('PRelu', [g.value(x), w])


def _sym_tanhshrink(g, out, x, *a, **k):
    v = g.value(x)
    return g.node('Sub', [v, g.node('Tanh', [v])])


def _sym_rsqrt(g, out, x):
    return g.node('Reciprocal', [g.node('Sqrt', [g.value(x)])])


def _sym_pow(g, out, a, b):
    if not hasattr(b, '_data') and b == 2:
        x = g.value(a)
        return g.node('Mul', [x, x])
    if not hasattr(b, '_data') and b == 0.5:
        return g.node('Sqrt', [g.value(a)])
    return _elementwise('Pow')(g, out, a, b)


def _sym_rpow(g, out, a, b):
    return _elementwise('Pow')(g, out, b, a)


def _sym_square(g, out, x):
    v = g.value(x)
    return g.node('Mul', [v, v])


def _gelu_tanh(g, x):
    c = g.constant(math.sqrt(2 / math.pi), 'float32')
    x3 = g.node('Mul', [g.node('Mul', [x, x]), x])
    inner = g.node('Mul', [c, g.node('Add', [x, g.node('Mul', [g.constant(0.044715, 'float32'), x3])])])
    return g.node('Mul', [g.node('Mul', [g.constant(0.5, 'float32'), x]), g.node('Add', [g.constant(1.0, 'float32'), g.node('Tanh', [inner])])])


def _sym_gelu(g, out, x, approximate='none', **kw):
    v = g.value(x)
    if approximate == 'tanh':
        return _gelu_tanh(g, v)
    erf = g.node('Erf', [g.node('Div', [v, g.constant(math.sqrt(2.0), 'float32')])])
    return g.node('Mul', [g.node('Mul', [v, g.constant(0.5, 'float32')]), g.node('Add', [erf, g.constant(1.0, 'float32')])])


def _sym_silu(g, out, x, *a, **k):
    v = g.value(x)
    return g.node('Mul', [v, g.node('Sigmoid', [v])])


def _sym_mish(g, out, x, *a, **k):
    v = g.value(x)
    return g.node('Mul', [v, g.node('Tanh', [g.node('Softplus', [v])])])


def _sym_hardswish(g, out, x, *a, **k):
    v = g.value(x)
    return g.node('Mul', [v, g.node('HardSigmoid', [v], alpha=1 / 6, beta=0.5)])


def _sym_hardsigmoid(g, out, x, *a, **k):
    return g.node('HardSigmoid', [g.value(x)], alpha=1 / 6, beta=0.5)


def _sym_leaky(g, out, x, negative_slope=0.01, *a, **k):
    return g.node('LeakyRelu', [g.value(x)], alpha=float(negative_slope))


def _sym_elu(g, out, x, alpha=1.0, *a, **k):
    return g.node('Elu', [g.value(x)], alpha=float(alpha))


def _sym_clamp(g, out, x, min=None, max=None, **k):
    dt = _dt(x)
    lo = '' if min is None else g.value(min, like=x)
    hi = '' if max is None else g.value(max, like=x)
    return g.node('Clip', [g.value(x), lo, hi] if hi else [g.value(x), lo] if lo else [g.value(x)])


def _sym_relu6(g, out, x, *a, **k):
    return g.node('Clip', [g.value(x), g.constant(0.0, 'float32'), g.constant(6.0, 'float32')])


def _sym_hardtanh(g, out, x, min_val=-1.0, max_val=1.0, *a, **k):
    return g.node('Clip', [g.value(x), g.constant(float(min_val), 'float32'), g.constant(float(max_val), 'float32')])


def _sym_softplus(g, out, x, beta=1, threshold=20, **k):
    v = g.value(x)
    if beta == 1:
        return g.node('Softplus', [v])
    b = g.constant(float(beta), 'float32')
    return g.node('Div', [g.node('Softplus', [g.node('Mul', [v, b])]), b])


def _axis(d, n):
    return d + n if d < 0 else d


def _sym_softmax(op):
    def sym(g, out, x, dim=None, *a, **k):
        if isinstance(dim, (str,)) or dim is None:
            dim = k.get('dim', -1) if dim is None else dim
        v = g.value(x)
        if k.get('dtype') is not None or _dt(x) != _dt(out):
            v = _cast(g, v, _dt(x), _dt(out))
        return g.node(op, [v], axis=int(dim))
    return sym


def _reduce(op):
    def sym(g, out, x, dim=None, keepdim=False, *a, **k):
        dim = k.get('axis', dim)
        keep = int(bool(k.get('keepdims', keepdim)))
        v = g.value(x)
        if _dt(x) != _dt(out):
            v = _cast(g, v, _dt(x), _dt(out))
        if dim is None:
            r = g.node(op, [v], keepdims=0) if op != 'ReduceSum' else g.node(op, [v], keepdims=0)
            return r
        dims = [int(d) for d in (dim if isinstance(dim, (list, tuple)) else [dim])]
        if op == 'ReduceSum' or g.opset >= 18:
            return g.node(op, [v, g.constant(dims)], keepdims=keep)
        return g.node(op, [v], axes=dims, keepdims=keep)
    return sym


def _sym_minmax(op, arg):
    red = _reduce(op)

    def sym(g, out, x, dim=None, keepdim=False, *a, **k):
        from vectorphile.core.tensor import Tensor
        if isinstance(dim, Tensor) or (dim is not None and not isinstance(dim, int)):   # max(a, b): elementwise
            return _elementwise('Max' if op == 'ReduceMax' else 'Min')(g, out, x, dim)
        if dim is None:
            return red(g, out, x)
        v = red(g, None if not hasattr(out, '__len__') else out[0], x, dim, keepdim) if False else None
        vals = g.node(op, [g.value(x)], axes=[int(dim)], keepdims=int(keepdim)) if g.opset < 18 else \
            g.node(op, [g.value(x), g.constant([int(dim)])], keepdims=int(keepdim))
        idx = g.node(arg, [g.value(x)], axis=int(dim), keepdims=int(keepdim))
        return [vals, idx]
    return sym


def _sym_argmax(op):
    def sym(g, out, x, dim=None, keepdim=False, **k):
        v = g.value(x)
        if dim is None:
            v = g.node('Reshape', [v, g.constant([-1])])
            dim = 0
        return g.node(op, [v], axis=int(dim), keepdims=int(keepdim))
    return sym


def _sym_var(g, out, x, dim=None, unbiased=None, keepdim=False, correction=None, **k):
    v = g.value(x)
    n = len(x.shape)
    dims = list(range(n)) if dim is None else [int(d) for d in (dim if isinstance(dim, (list, tuple)) else [dim])]
    corr = (1 if (unbiased is None or unbiased) else 0) if correction is None else correction
    mean = _reduce('ReduceMean')(g, None, x, dims, True)
    d = g.node('Sub', [v, mean])
    ss = g.node('ReduceSum', [g.node('Mul', [d, d]), g.constant(dims)], keepdims=int(keepdim))
    cnt = 1
    for i in dims:
        cnt *= int(x.shape[i])
    return g.node('Div', [ss, g.constant(float(max(cnt - corr, 1)), 'float32')])


def _sym_std(g, out, *a, **k):
    return g.node('Sqrt', [_sym_var(g, out, *a, **k)])


def _sym_identity(g, out, x, *a, **k):
    return g.value(x)


def _sym_to(g, out, x, *a, **k):
    if _dt(x) == _dt(out):
        return g.value(x)
    return g.node('Cast', [g.value(x)], to=P.DTYPES[_dt(out)])


def _sizes(args):
    if len(args) == 1 and isinstance(args[0], (list, tuple)):
        return list(args[0])
    return list(args)


def _sym_reshape(g, out, x, *shape, **k):
    shape = _sizes(shape) if shape else list(k.get('shape') or k.get('size'))
    return g.node('Reshape', [g.value(x), g.shape_vec(shape)])


def _sym_flatten(g, out, x, start_dim=0, end_dim=-1, **k):
    n = len(x.shape)
    s, e = _axis(start_dim, n), _axis(end_dim, n)
    if e == n - 1:
        if s == 0:
            return g.node('Reshape', [g.value(x), g.constant([-1])])
        dims = list(x.shape[:s]) + [-1]
        return g.node('Reshape', [g.value(x), g.shape_vec(dims)])
    dims = list(x.shape[:s]) + [-1] + list(x.shape[e + 1:])
    return g.node('Reshape', [g.value(x), g.shape_vec(dims)])


def _sym_permute(g, out, x, *dims, **k):
    dims = _sizes(dims) if dims else list(k.get('dims'))
    n = len(x.shape)
    return g.node('Transpose', [g.value(x)], perm=[_axis(int(d), n) for d in dims])


def _sym_transpose(g, out, x, d0=None, d1=None, **k):
    n = len(x.shape)
    if d0 is None:
        perm = list(range(n))[::-1]
    else:
        perm = list(range(n))
        a, b = _axis(int(d0), n), _axis(int(d1), n)
        perm[a], perm[b] = perm[b], perm[a]
    return g.node('Transpose', [g.value(x)], perm=perm)


def _sym_t(g, out, x):
    return g.node('Transpose', [g.value(x)], perm=list(range(len(x.shape)))[::-1]) if len(x.shape) > 1 else g.value(x)


def _sym_unsqueeze(g, out, x, dim):
    return g.node('Unsqueeze', [g.value(x), g.constant([_axis(int(dim), len(x.shape) + 1)])])


def _sym_squeeze(g, out, x, dim=None, **k):
    if dim is None:
        dims = [i for i, s in enumerate(x.shape) if int(s) == 1]
    else:
        dims = [_axis(int(d), len(x.shape)) for d in (dim if isinstance(dim, (list, tuple)) else [dim]) if int(x.shape[_axis(int(d), len(x.shape))]) == 1]
    if not dims:
        return g.value(x)
    return g.node('Squeeze', [g.value(x), g.constant(dims)])


def _sym_expand(g, out, x, *sizes, **k):
    sizes = _sizes(sizes)
    full = [x.shape[i - (len(sizes) - len(x.shape))] if (int(s) == -1) else s for i, s in enumerate(sizes)]
    return g.node('Expand', [g.value(x), g.shape_vec(full)])


def _sym_expand_as(g, out, x, other):
    return g.node('Expand', [g.value(x), g.shape_vec(list(other.shape))])


def _sym_repeat(g, out, x, *reps):
    reps = _sizes(reps)
    v = g.value(x)
    if len(reps) > len(x.shape):
        v = g.node('Reshape', [v, g.shape_vec([1] * (len(reps) - len(x.shape)) + list(x.shape))])
    return g.node('Tile', [v, g.shape_vec(reps)])


def _sym_cat(g, out, tensors, dim=0, **k):
    dim = k.get('axis', dim)
    dt = _dt(out)
    vals = [_cast(g, g.value(t), _dt(t), dt) for t in tensors if int(math.prod(t.shape)) or len(tensors) == 1]
    return g.node('Concat', vals, axis=int(dim)) if len(vals) > 1 else g.node('Identity', vals)


def _sym_stack(g, out, tensors, dim=0, **k):
    d = _axis(int(dim), len(tensors[0].shape) + 1)
    vals = [g.node('Unsqueeze', [g.value(t), g.constant([d])]) for t in tensors]
    return g.node('Concat', vals, axis=d) if len(vals) > 1 else vals[0]


def _sym_split(g, out, x, split_size_or_sections, dim=0, **k):
    d = _axis(int(dim), len(x.shape))
    sizes = [int(o.shape[d]) for o in out]
    outs = g.node('Split', [g.value(x), g.constant(sizes)], n_out=len(sizes), axis=d)
    return outs if isinstance(outs, list) else [outs]


def _sym_chunk(g, out, x, chunks, dim=0):
    return _sym_split(g, out, x, None, dim)


def _sym_unbind(g, out, x, dim=0):
    d = _axis(int(dim), len(x.shape))
    parts = _sym_split(g, out, x, None, d)
    return [g.node('Squeeze', [p, g.constant([d])]) for p in parts]


def _sym_matmul(g, out, a, b):
    dt = _dt(out)
    return g.node('MatMul', [_cast(g, g.value(a), _dt(a), dt), _cast(g, g.value(b), _dt(b), dt)])


def _sym_linear(g, out, x, weight, bias=None):
    from vectorphile.core.tensor import Tensor
    if g.traced(weight):
        wt = g.node('Transpose', [g.value(weight)], perm=[1, 0])
    else:
        key = ('T', id(weight))
        wt = g.consts.get(key)
        if wt is None:
            tw = Tensor(weight._data.T.copy())
            if id(weight) in g.owned:
                g.owned.add(id(tw))
            wt = g.constant(tw)
            g.consts[key] = wt
            g.keep.append(weight)
    y = g.node('MatMul', [g.value(x), wt])
    return g.node('Add', [y, g.value(bias)]) if bias is not None else y


def _sym_bmm(g, out, a, b):
    return g.node('MatMul', [g.value(a), g.value(b)])


def _sym_einsum(g, out, eq, *ops):
    ops = ops[0] if len(ops) == 1 and isinstance(ops[0], (list, tuple)) else ops
    return g.node('Einsum', [g.value(o) for o in ops], equation=eq.replace(' ', ''))


def _sym_where(g, out, cond, x=None, y=None):
    if x is None:
        raise NotImplementedError('ONNX export: where(cond) with one argument')
    ref = out
    return g.node('Where', [_cast(g, g.value(cond), _dt(cond), 'bool') if hasattr(cond, '_data') else g.value(cond),
                            _cast(g, g.value(x, like=ref), _dt(x) if hasattr(x, '_data') else _dt(ref), _dt(ref)),
                            _cast(g, g.value(y, like=ref), _dt(y) if hasattr(y, '_data') else _dt(ref), _dt(ref))])


def _sym_masked_fill(g, out, x, mask, value):
    m = _cast(g, g.value(mask), _dt(mask), 'bool')
    return g.node('Where', [m, g.value(value, like=x), g.value(x)])


def _sym_arange(g, out, *args, **k):
    vals = list(args) if args else []
    if 'end' in k:
        vals = [k.get('start', 0), k['end']] + ([k['step']] if 'step' in k else [])
    if len(vals) == 1:
        vals = [0, vals[0], 1]
    elif len(vals) == 2:
        vals = vals + [1]
    dt = _dt(out)

    def scalar(v):
        if isinstance(v, SymInt):
            return _cast(g, g.node('Squeeze', [g.sym(v), g.constant([0])]), 'int64', dt)
        return g.constant(v, dt)
    return g.node('Range', [scalar(v) for v in vals])


def _factory(fill):
    def sym(g, out, *size, **k):
        sizes = _sizes(size) if size else list(k.get('size'))
        if isinstance(fill, str):
            value = sizes.pop()
        else:
            value = fill
        dt = _dt(out)
        from vectorphile._core.ndarray import full
        return g.node('ConstantOfShape', [g.shape_vec(sizes)], value=P.Tensor_(P.tensor('', (1,), dt, _raw(full((1,), value, dt)))))
    return sym


def _like(fill):
    def sym(g, out, x, *a, **k):
        value = a[0] if fill == 'full' else fill
        dt = _dt(out)
        from vectorphile._core.ndarray import full
        return g.node('ConstantOfShape', [g.shape_of(g.value(x))], value=P.Tensor_(P.tensor('', (1,), dt, _raw(full((1,), value, dt)))))
    return sym


def _new_factory(fill):
    def sym(g, out, x, *size, **k):
        sizes = _sizes(size) if size else list(k.get('size'))
        value = sizes.pop() if fill == 'full' else fill
        dt = _dt(out)
        from vectorphile._core.ndarray import full
        return g.node('ConstantOfShape', [g.shape_vec(sizes)], value=P.Tensor_(P.tensor('', (1,), dt, _raw(full((1,), value, dt)))))
    return sym


def _sym_trilu(upper):
    def sym(g, out, x, diagonal=0, **k):
        return g.node('Trilu', [g.value(x), g.constant(int(k.get('k', diagonal)))], upper=int(upper))
    return sym


def _sym_cumsum(g, out, x, dim, **k):
    return g.node('CumSum', [g.value(x), g.constant(int(dim))])


def _sym_gather(g, out, x, dim, index, **k):
    return g.node('GatherElements', [g.value(x), g.value(index)], axis=int(dim))


def _sym_index_select(g, out, x, dim, index):
    return g.node('Gather', [g.value(x), g.value(index)], axis=int(dim))


def _sym_narrow(g, out, x, dim, start, length):
    d = _axis(int(dim), len(x.shape))
    return g.node('Slice', [g.value(x), g.shape_vec([start]), g.shape_vec([start + length]), g.constant([d])])


def _sym_flip(g, out, x, dims):
    dims = [dims] if isinstance(dims, int) else list(dims)
    v = g.value(x)
    for d in dims:
        d = _axis(int(d), len(x.shape))
        v = g.node('Slice', [v, g.constant([-1]), g.constant([_INT64_MIN]), g.constant([d]), g.constant([-1])])
    return v


def _sym_roll(g, out, x, shifts, dims=None):
    if dims is None:
        raise NotImplementedError('ONNX export: roll without dims')
    shifts = [shifts] if isinstance(shifts, int) else list(shifts)
    dims = [dims] if isinstance(dims, int) else list(dims)
    v = g.value(x)
    for s, d in zip(shifts, dims):
        d = _axis(int(d), len(x.shape))
        n = int(x.shape[d])
        s = int(s) % n
        if not s:
            continue
        a = g.node('Slice', [v, g.constant([n - s]), g.constant([n]), g.constant([d])])
        b = g.node('Slice', [v, g.constant([0]), g.constant([n - s]), g.constant([d])])
        v = g.node('Concat', [a, b], axis=d)
    return v


def _sym_getitem(g, out, x, idx):
    from vectorphile.core.tensor import Tensor
    items = list(idx) if isinstance(idx, tuple) else [idx]
    n = len(x.shape)
    used = sum(1 for it in items if it is not None and it is not Ellipsis and not (isinstance(it, Tensor) and _dt(it) == 'bool'))
    used += sum(len(it.shape) - 1 for it in items if isinstance(it, Tensor) and _dt(it) == 'bool')
    v = g.value(x)
    axis = 0
    cur_shape = list(x.shape)
    for it in items:
        if it is None:
            v = g.node('Unsqueeze', [v, g.constant([axis])])
            cur_shape.insert(axis, 1)
            axis += 1
        elif it is Ellipsis:
            axis += n - used
        elif isinstance(it, slice):
            if it.start is None and it.stop is None and it.step is None:
                axis += 1
                continue
            step = 1 if it.step is None else it.step
            start = (0 if step > 0 else -1) if it.start is None else it.start
            stop = (_INT64_MAX if step > 0 else _INT64_MIN) if it.stop is None else it.stop
            v = g.node('Slice', [v, g.shape_vec([start]), g.shape_vec([stop]), g.constant([axis]), g.constant([int(step)])])
            axis += 1
        elif isinstance(it, Tensor):
            if _dt(it) == 'bool':   # x[mask]: the selected rows, a data-dependent count (NonZero + GatherND)
                if axis != 0 or len(items) != 1:
                    raise NotImplementedError('ONNX export: a boolean mask must be the only index')
                nz = g.node('Transpose', [g.node('NonZero', [g.value(it)])], perm=[1, 0])
                v = g.node('GatherND', [v, nz])
                axis += 1
                continue
            ind = g.value(it)
            v = g.node('Gather', [v, ind], axis=axis)
            axis += len(it.shape)
        elif isinstance(it, int):
            ind = g.node('Squeeze', [g.sym(it), g.constant([0])]) if isinstance(it, SymInt) else g.constant(int(it))
            v = g.node('Gather', [v, ind], axis=axis)
        else:
            raise NotImplementedError(f'ONNX export: indexing with {type(it).__name__}')
    return v


def _sym_setitem(g, out, x, idx, value):
    raise NotImplementedError('ONNX export: assignment into a traced tensor (x[...] = v)')


def _inplace(op_sym):
    """x += y and friends: the result is a new graph value that the same tensor now stands for."""
    def sym(g, out, x, *a, **k):
        r = op_sym(g, out, x, *a, **k)
        return r
    return sym


# ---------------------------------------------------------------- nn.functional

def _pads(padding, n):
    p = [padding] * n if isinstance(padding, int) else list(padding)
    return p + p


def _sym_conv(nd):
    def sym(g, out, x, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
        k = list(int(s) for s in weight.shape[2:])
        st = [stride] * nd if isinstance(stride, int) else list(stride)
        dl = [dilation] * nd if isinstance(dilation, int) else list(dilation)
        if isinstance(padding, str):
            if padding == 'valid':
                pads = [0] * (2 * nd)
            else:   # same
                tot = [d * (kk - 1) for d, kk in zip(dl, k)]
                pads = [t // 2 for t in tot] + [t - t // 2 for t in tot]
        else:
            pads = _pads(padding, nd)
        ins = [g.value(x), g.value(weight)] + ([g.value(bias)] if bias is not None else [])
        return g.node('Conv', ins, kernel_shape=k, strides=st, pads=pads, dilations=dl, group=int(groups))
    return sym


def _sym_conv_t(nd):
    def sym(g, out, x, weight, bias=None, stride=1, padding=0, output_padding=0, groups=1, dilation=1):
        k = list(int(s) for s in weight.shape[2:])
        st = [stride] * nd if isinstance(stride, int) else list(stride)
        dl = [dilation] * nd if isinstance(dilation, int) else list(dilation)
        op = [output_padding] * nd if isinstance(output_padding, int) else list(output_padding)
        ins = [g.value(x), g.value(weight)] + ([g.value(bias)] if bias is not None else [])
        return g.node('ConvTranspose', ins, kernel_shape=k, strides=st, pads=_pads(padding, nd), dilations=dl, group=int(groups),
                      output_padding=op)
    return sym


def _pool(op, nd):
    def sym(g, out, x, kernel_size, stride=None, padding=0, *a, **k):
        ks = [kernel_size] * nd if isinstance(kernel_size, int) else list(kernel_size)
        st = ks if stride in (None, []) else ([stride] * nd if isinstance(stride, int) else list(stride))
        ceil = int(bool(k.get('ceil_mode', a[1] if op == 'MaxPool' and len(a) > 1 else a[0] if op == 'AveragePool' and a else False)))
        attrs = dict(kernel_shape=ks, strides=st, pads=_pads(padding, nd), ceil_mode=ceil)
        if op == 'MaxPool':
            dil = k.get('dilation', a[0] if a else 1)
            attrs['dilations'] = [dil] * nd if isinstance(dil, int) else list(dil)
        else:
            cip = k.get('count_include_pad', a[1] if len(a) > 1 else True)
            attrs['count_include_pad'] = int(bool(cip))
        r = g.node(op, [g.value(x)], **attrs)
        return [r, None] if isinstance(out, (tuple, list)) else r
    return sym


def _adaptive(op, nd):
    glob = {'AveragePool': 'GlobalAveragePool', 'MaxPool': 'GlobalMaxPool'}[op]

    def sym(g, out, x, output_size, *a, **k):
        osz = [output_size] * nd if isinstance(output_size, int) else list(output_size)
        isz = [int(s) for s in x.shape[-nd:]]
        osz = [i if o is None else int(o) for o, i in zip(osz, isz)]
        if all(o == 1 for o in osz):
            r = g.node(glob, [g.value(x)])
        elif osz == isz:
            r = g.value(x)
        elif all(i % o == 0 for i, o in zip(isz, osz)):
            ks = [i // o for i, o in zip(isz, osz)]
            r = g.node(op, [g.value(x)], kernel_shape=ks, strides=ks)
        else:   # general: each output cell pools [floor(i*I/O), ceil((i+1)*I/O)) along each axis; mean and max separate per axis
            red = 'ReduceMean' if op == 'AveragePool' else 'ReduceMax'
            r = g.value(x)
            n = len(x.shape)
            for j, (I, O) in enumerate(zip(isz, osz)):
                if I == O:
                    continue
                ax = n - nd + j
                cells = []
                for i in range(O):
                    s0, e0 = (i * I) // O, -((-(i + 1) * I) // O)
                    sl = g.node('Slice', [r, g.constant([s0]), g.constant([e0]), g.constant([ax])])
                    cells.append(g.node(red, [sl], axes=[ax], keepdims=1) if g.opset < 18
                                 else g.node(red, [sl, g.constant([ax])], keepdims=1))
                r = cells[0] if O == 1 else g.node('Concat', cells, axis=ax)
        return [r, None] if isinstance(out, (tuple, list)) else r
    return sym


def _sym_batch_norm(g, out, x, running_mean, running_var, weight=None, bias=None, training=False, momentum=0.1, eps=1e-5):
    C = int(x.shape[1])
    from vectorphile._core.ndarray import full
    sc = g.value(weight) if weight is not None else g.constant(full((C,), 1.0, 'float32'))
    b = g.value(bias) if bias is not None else g.constant(full((C,), 0.0, 'float32'))
    return g.node('BatchNormalization', [g.value(x), sc, b, g.value(running_mean), g.value(running_var)], epsilon=float(eps))


def _sym_layer_norm(g, out, x, normalized_shape, weight=None, bias=None, eps=1e-5):
    ns = [normalized_shape] if isinstance(normalized_shape, int) else list(normalized_shape)
    from vectorphile._core.ndarray import full
    sc = g.value(weight) if weight is not None else g.constant(full(tuple(ns), 1.0, 'float32'))
    ins = [g.value(x), sc] + ([g.value(bias)] if bias is not None else [])
    return g.node('LayerNormalization', ins, axis=-len(ns), epsilon=float(eps))


def _sym_rms_norm(g, out, x, normalized_shape, weight=None, eps=None):
    ns = [normalized_shape] if isinstance(normalized_shape, int) else list(normalized_shape)
    axes = list(range(-len(ns), 0))
    v = g.value(x)
    ms = _reduce('ReduceMean')(g, None, _Fake(x), axes, True) if False else (
        g.node('ReduceMean', [g.node('Mul', [v, v])], axes=axes, keepdims=1) if g.opset < 18 else
        g.node('ReduceMean', [g.node('Mul', [v, v]), g.constant(axes)], keepdims=1))
    e = 1.1920928955078125e-07 if eps is None else float(eps)
    y = g.node('Mul', [v, g.node('Reciprocal', [g.node('Sqrt', [g.node('Add', [ms, g.constant(e, 'float32')])])])])
    return g.node('Mul', [y, g.value(weight)]) if weight is not None else y


class _Fake:
    pass


def _sym_group_norm(g, out, x, num_groups, weight=None, bias=None, eps=1e-5):
    N, C = x.shape[0], int(x.shape[1])
    v = g.value(x)
    r = g.node('Reshape', [v, g.shape_vec([N, int(num_groups), -1])])
    ax = [2]
    mean = g.node('ReduceMean', [r], axes=ax, keepdims=1) if g.opset < 18 else g.node('ReduceMean', [r, g.constant(ax)], keepdims=1)
    d = g.node('Sub', [r, mean])
    var = g.node('ReduceMean', [g.node('Mul', [d, d])], axes=ax, keepdims=1) if g.opset < 18 else \
        g.node('ReduceMean', [g.node('Mul', [d, d]), g.constant(ax)], keepdims=1)
    nrm = g.node('Div', [d, g.node('Sqrt', [g.node('Add', [var, g.constant(float(eps), 'float32')])])])
    y = g.node('Reshape', [nrm, g.shape_of(v)])
    shape = [C] + [1] * (len(x.shape) - 2)
    if weight is not None:
        y = g.node('Mul', [y, g.node('Reshape', [g.value(weight), g.constant(shape)])])
    if bias is not None:
        y = g.node('Add', [y, g.node('Reshape', [g.value(bias), g.constant(shape)])])
    return y


def _sym_embedding(g, out, input, weight, *a, **k):
    return g.node('Gather', [g.value(weight), g.value(input)], axis=0)


def _sym_dropout(g, out, x, *a, **k):
    return g.value(x)


def _sym_pad(g, out, x, pad, mode='constant', value=None):
    n = len(x.shape)
    pad = list(pad)
    begins, ends = [0] * n, [0] * n
    for i in range(len(pad) // 2):
        d = n - 1 - i
        begins[d], ends[d] = pad[2 * i], pad[2 * i + 1]
    ins = [g.value(x), g.shape_vec(begins + ends)]
    if mode == 'constant':
        ins.append(g.value(0.0 if value is None else value, like=x))
    return g.node('Pad', ins, mode={'replicate': 'edge', 'circular': 'wrap'}.get(mode, mode))


def _sym_interpolate(g, out, x, size=None, scale_factor=None, mode='nearest', align_corners=None, *a, **k):
    nd = len(x.shape) - 2
    osz = [int(s) for s in out.shape[2:]]
    sizes = g.shape_vec([x.shape[0], x.shape[1]] + osz)
    if mode in ('nearest', 'nearest-exact'):
        return g.node('Resize', [g.value(x), '', '', sizes], mode='nearest',
                      coordinate_transformation_mode='asymmetric' if mode == 'nearest' else 'half_pixel',
                      nearest_mode='floor' if mode == 'nearest' else 'round_prefer_ceil')
    lin = {'linear': 'linear', 'bilinear': 'linear', 'trilinear': 'linear', 'bicubic': 'cubic'}[mode]
    ctm = 'align_corners' if align_corners else 'pytorch_half_pixel'
    attrs = dict(mode=lin, coordinate_transformation_mode=ctm)
    if lin == 'cubic':
        attrs['cubic_coeff_a'] = -0.75
    return g.node('Resize', [g.value(x), '', '', sizes], **attrs)


def _sym_normalize(g, out, x, p=2.0, dim=1, eps=1e-12, **k):
    v = g.value(x)
    if p != 2:
        raise NotImplementedError('ONNX export: normalize with p != 2')
    nrm = g.node('ReduceL2', [v], axes=[int(dim)], keepdims=1) if g.opset < 18 else g.node('ReduceL2', [v, g.constant([int(dim)])], keepdims=1)
    return g.node('Div', [v, g.node('Max', [nrm, g.constant(float(eps), 'float32')])])


def _attention(g, q, k, v, causal=False, mask=None, scale=None, offset=0, window=None, slopes=None):
    """softmax(q k^T * scale + mask) v on (..., T, d) values given by name; q, k, v are the original tensors."""
    qn, kn, vn = g.value(q), g.value(k), g.value(v)
    d = int(q.shape[-1])
    H, G = (int(q.shape[1]), int(k.shape[1])) if len(q.shape) == 4 else (1, 1)
    if H != G:   # grouped-query attention: each key/value head serves H / G query heads
        rep = H // G
        B, S = k.shape[0], k.shape[2]

        def widen(name):
            u = g.node('Unsqueeze', [name, g.constant([2])])
            e = g.node('Expand', [u, g.shape_vec([B, G, rep, S, d])])
            return g.node('Reshape', [e, g.shape_vec([B, H, S, d])])
        kn, vn = widen(kn), widen(vn)
    s = 1.0 / math.sqrt(d) if scale is None else float(scale)
    kt = g.node('Transpose', [kn], perm=list(range(len(k.shape) - 2)) + [len(k.shape) - 1, len(k.shape) - 2])
    sc = g.node('Mul', [g.node('MatMul', [qn, kt]), g.constant(s, 'float32')])
    T, S = q.shape[-2], k.shape[-2]
    if causal or window is not None or slopes is not None:
        i = g.node('Unsqueeze', [g.node('Add', [g.node('Range', [g.constant(0), g.value(T), g.constant(1)]), g.value(offset)]), g.constant([1])])
        j = g.node('Unsqueeze', [g.node('Range', [g.constant(0), g.value(S), g.constant(1)]), g.constant([0])])
        dist = g.node('Sub', [i, j])   # (T, S): query position minus key position
        if slopes is not None:
            sl = g.constant([float(x) for x in slopes], 'float32')
            sl = g.node('Reshape', [sl, g.constant([-1, 1, 1])])
            sc = g.node('Sub', [sc, g.node('Mul', [sl, g.node('Cast', [g.node('Abs', [dist])], to=P.FLOAT)])])
        allowed = None
        if causal:
            allowed = g.node('GreaterOrEqual', [dist, g.constant(0)])
        if window is not None:
            w = g.node('LessOrEqual', [dist, g.constant(int(window))])
            allowed = w if allowed is None else g.node('And', [allowed, w])
        if allowed is not None:
            sc = g.node('Where', [allowed, sc, g.constant(-float('inf'), 'float32')])
    if mask is not None:
        if _dt(mask) == 'bool':
            sc = g.node('Where', [g.value(mask), sc, g.constant(-float('inf'), 'float32')])
        else:
            sc = g.node('Add', [sc, g.value(mask)])
    p = g.node('Softmax', [sc], axis=-1)
    return g.node('MatMul', [p, vn])


def _sym_sdpa(g, out, query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **k):
    return _attention(g, query, key, value, bool(is_causal), attn_mask, scale)


def _sym_flash(g, out, query, key, value, causal=False, offset=0, window=None, slopes=None, attn_mask=None, scale=None, dropout_p=0.0):
    return _attention(g, query, key, value, bool(causal), attn_mask, scale, offset, window, slopes)


def _sym_one_hot(g, out, x, num_classes=-1):
    n = int(out.shape[-1])
    oh = g.node('OneHot', [g.value(x), g.constant(n), g.constant([0, 1])], axis=-1)
    return oh


def _sym_logsumexp(g, out, x, dim, keepdim=False):
    v = g.value(x)
    dims = [int(dim)] if isinstance(dim, int) else list(dim)
    return g.node('ReduceLogSumExp', [v], axes=dims, keepdims=int(keepdim)) if g.opset < 18 else \
        g.node('ReduceLogSumExp', [v, g.constant(dims)], keepdims=int(keepdim))


def _sym_type_as(g, out, x, other):
    return _cast(g, g.value(x), _dt(x), _dt(out))


def _sym_movedim(g, out, x, source, destination):
    n = len(x.shape)
    src = [source] if isinstance(source, int) else list(source)
    dst = [destination] if isinstance(destination, int) else list(destination)
    src, dst = [_axis(int(a), n) for a in src], [_axis(int(a), n) for a in dst]
    rest = [i for i in range(n) if i not in src]
    perm = [None] * n
    for s_, d_ in zip(src, dst):
        perm[d_] = s_
    it = iter(rest)
    perm = [p if p is not None else next(it) for p in perm]
    return g.node('Transpose', [g.value(x)], perm=perm)


def _sym_repeat_interleave(g, out, x, repeats, dim=None, **k):
    if hasattr(repeats, '_data'):
        raise NotImplementedError('ONNX export: repeat_interleave with a tensor of repeats')
    v = g.value(x)
    if dim is None:
        v = g.node('Reshape', [v, g.constant([-1])])
        dim = 0
        shape = [int(math.prod(x.shape))]
    else:
        shape = list(x.shape)
    d = _axis(int(dim), len(shape))
    u = g.node('Unsqueeze', [v, g.constant([d + 1])])
    e = g.node('Expand', [u, g.shape_vec(shape[:d + 1] + [repeats] + shape[d + 1:])])
    return g.node('Reshape', [e, g.shape_vec(shape[:d] + [shape[d] * repeats] + shape[d + 1:])])


def _sym_topk(g, out, x, k, dim=-1, largest=True, sorted=True, **kw):
    vals, idx = g.node('TopK', [g.value(x), g.shape_vec([k])], n_out=2, axis=int(dim), largest=int(bool(largest)), sorted=int(bool(sorted)))
    return [vals, idx]


def _sym_anyall(op):
    def sym(g, out, x, dim=None, keepdim=False, **k):
        v = g.node('Cast', [g.value(x)], to=P.INT32)
        if dim is None:
            r = g.node(op, [v], keepdims=0)
        else:
            dims = [int(dim)] if isinstance(dim, int) else list(dim)
            r = g.node(op, [v], axes=dims, keepdims=int(keepdim)) if g.opset < 18 else g.node(op, [v, g.constant(dims)], keepdims=int(keepdim))
        return g.node('Cast', [r], to=P.BOOL)
    return sym


def _sym_nonzero(g, out, x, as_tuple=False):
    nz = g.node('NonZero', [g.value(x)])   # (ndim, count)
    if not as_tuple:
        return g.node('Transpose', [nz], perm=[1, 0])
    n = len(x.shape)
    parts = g.node('Split', [nz, g.constant([1] * n)], n_out=n, axis=0) if n > 1 else [nz]
    parts = parts if isinstance(parts, list) else [parts]
    return [g.node('Squeeze', [p_, g.constant([0])]) for p_ in parts]


# ---------------------------------------------------------------- packed sequences (ONNX RNNs take the lengths directly)

def _sym_pack(g, out, input, lengths, batch_first=False, enforce_sorted=True):
    from vectorphile.core.tensor import Tensor
    ln = g.value(lengths) if isinstance(lengths, Tensor) else g.constant([int(v) for v in lengths])
    g.packed[id(out)] = {'x': g.value(input), 'lengths': g.node('Cast', [ln], to=P.INT32), 'lengths64': g.node('Cast', [ln], to=P.INT64),
                         'batch_first': bool(batch_first)}
    g.keep.append(out)
    return None


def _sym_pad_packed(g, out, sequence, batch_first=False, padding_value=0.0, total_length=None):
    info = g.packed_out.get(id(sequence))
    if info is None:
        raise NotImplementedError('ONNX export: pad_packed_sequence of a sequence that did not come out of an RNN')
    y = info['y']   # (T, B, F), zero after each length
    if total_length is None:
        mx = g.node('ReduceMax', [info['lengths64']], keepdims=1)
        y = g.node('Slice', [y, g.constant([0]), mx, g.constant([0])])
    if padding_value:
        raise NotImplementedError('ONNX export: pad_packed_sequence with a padding value other than 0')
    if batch_first:
        y = g.node('Transpose', [y], perm=[1, 0, 2])
    return [y, info['lengths64']]


# ---------------------------------------------------------------- recurrent layers (one ONNX LSTM / GRU / RNN per layer)

def _rnn_forward(orig):
    def forward(self, x, hx=None):
        g = getattr(_TL, 'g', None)
        if g is None or g.depth or not (g.traced(x) or id(x) in g.packed):
            return orig(self, x, hx)
        g.depth += 1
        try:
            out = orig(self, x, hx)
        finally:
            g.depth -= 1
        _emit_rnn(g, self, x, hx, out)
        return out
    return forward


def _emit_rnn(g, mod, x, hx, out):
    from vectorphile.core.tensor import Tensor
    from vectorphile._core.ops import concatenate
    kind = type(mod).__name__
    base = 'LSTM' if 'LSTM' in kind else 'GRU' if 'GRU' in kind else 'RNN'
    if getattr(mod, 'proj_size', 0):
        raise NotImplementedError('ONNX export: LSTM with proj_size')
    H, L = mod.hidden_size, mod.num_layers
    dirs = 2 if mod.bidirectional else 1
    gates = {'LSTM': 4, 'GRU': 3, 'RNN': 1}[base]
    pk = g.packed.get(id(x))
    if pk is not None:
        v, batched = pk['x'], True
        if pk['batch_first']:
            v = g.node('Transpose', [v], perm=[1, 0, 2])
    else:
        v = g.value(x)
        batched = len(x.shape) == 3
        if not batched:
            v = g.node('Unsqueeze', [v, g.constant([1])])
        elif mod.batch_first:
            v = g.node('Transpose', [v], perm=[1, 0, 2])   # ONNX wants (seq, batch, feature)
    if hx is not None:
        h0s = hx if isinstance(hx, tuple) else (hx,)
        if not batched:
            h0s = tuple(None if h is None else h.unsqueeze(1) for h in h0s)
    else:
        h0s = None

    def reorder(w):
        """torch gate order -> ONNX gate order on the leading axis of a weight or bias (NDArray)."""
        if base == 'LSTM':   # i f g o -> i o f c
            parts = [w[i * H:(i + 1) * H] for i in range(4)]
            return concatenate([parts[0], parts[3], parts[1], parts[2]], 0)
        if base == 'GRU':    # r z n -> z r h
            parts = [w[i * H:(i + 1) * H] for i in range(3)]
            return concatenate([parts[1], parts[0], parts[2]], 0)
        return w
    h_last, c_last = [], []
    for layer in range(L):
        Ws, Rs, Bs = [], [], []
        for d in range(dirs):
            sfx = f'_l{layer}' + ('_reverse' if d else '')
            wih, whh = getattr(mod, 'weight_ih' + sfx)._data, getattr(mod, 'weight_hh' + sfx)._data
            bih = getattr(mod, 'bias_ih' + sfx, None)
            bhh = getattr(mod, 'bias_hh' + sfx, None)
            from vectorphile._core.ndarray import zeros
            bih = zeros((gates * H,), 'float32') if bih is None else bih._data
            bhh = zeros((gates * H,), 'float32') if bhh is None else bhh._data
            Ws.append(reorder(wih).reshape((1, gates * H, -1)))
            Rs.append(reorder(whh).reshape((1, gates * H, H)))
            Bs.append(concatenate([reorder(bih), reorder(bhh)], 0).reshape((1, 2 * gates * H)))
        W = g.constant(concatenate(Ws, 0) if dirs > 1 else Ws[0])
        R = g.constant(concatenate(Rs, 0) if dirs > 1 else Rs[0])
        Bn = g.constant(concatenate(Bs, 0) if dirs > 1 else Bs[0])
        ins = [v, W, R, Bn, pk['lengths'] if pk is not None else '']
        if h0s is not None:
            h0 = g.value(h0s[0])
            ins.append(g.node('Slice', [h0, g.constant([layer * dirs]), g.constant([(layer + 1) * dirs]), g.constant([0])]))
            if base == 'LSTM':
                c0 = g.value(h0s[1])
                ins.append(g.node('Slice', [c0, g.constant([layer * dirs]), g.constant([(layer + 1) * dirs]), g.constant([0])]))
        attrs = dict(hidden_size=H, direction='bidirectional' if dirs > 1 else 'forward')
        if base == 'GRU':
            attrs['linear_before_reset'] = 1
        if base == 'RNN':
            attrs['activations'] = ['Tanh' if getattr(mod, 'nonlinearity', 'tanh') == 'tanh' else 'Relu'] * dirs
        n_out = 3 if base == 'LSTM' else 2
        res = g.node(base, ins, n_out=n_out, **attrs)
        Y, Yh = res[0], res[1]
        h_last.append(Yh)
        if base == 'LSTM':
            c_last.append(res[2])
        # (seq, dirs, batch, H) -> (seq, batch, dirs * H)
        Y = g.node('Transpose', [Y], perm=[0, 2, 1, 3])
        v = g.node('Reshape', [Y, g.constant([0, 0, -1])])
    y = v
    if pk is not None:
        g.packed_out[id(out[0])] = {'y': y, 'lengths64': pk['lengths64']}
        g.keep.append(out[0])
    elif not batched:
        y = g.node('Squeeze', [y, g.constant([1])])
    elif mod.batch_first:
        y = g.node('Transpose', [y], perm=[1, 0, 2])
    hn = g.node('Concat', h_last, axis=0) if len(h_last) > 1 else h_last[0]
    if not batched:
        hn = g.node('Squeeze', [hn, g.constant([1])])
    o, state = out
    if pk is None:
        g.name(o, y)
    if base == 'LSTM':
        cn = g.node('Concat', c_last, axis=0) if len(c_last) > 1 else c_last[0]
        if not batched:
            cn = g.node('Squeeze', [cn, g.constant([1])])
        g.name(state[0], hn)
        g.name(state[1], cn)
    else:
        g.name(state, hn)


def _bn_forward(orig):
    def forward(self, x):
        g = getattr(_TL, 'g', None)
        if g is None or g.depth or not g.traced(x) or self.training or self.running_mean is None:
            return orig(self, x)
        g.depth += 1
        try:
            out = orig(self, x)
        finally:
            g.depth -= 1
        g.name(out, _sym_batch_norm(g, out, x, self.running_mean, self.running_var, self.weight, self.bias, False, 0.1, self.eps))
        return out
    return forward


# ===================================================================== loops

def scan(fn, init, xs, dim=1):
    """A recurrence: states = init; for each step t: states, y_t = fn(states, [x.select(dim, t) for x in xs]).
    Returns (final states, [y stacked along dim]). Eagerly it is a Python loop; in an ONNX export it becomes one Scan
    operation whose body is fn traced once, so the number of steps follows the input at run time."""
    import vectorphile as vp
    init, xs = list(init), list(xs)
    g = _graph()
    traced = g is not None and not g.depth and _involves(g, (init, xs), {}) == 2

    def run():
        states, ys = list(init), []
        for t in range(int(xs[0].shape[dim])):
            states, y = fn(states, [x.select(dim, t) for x in xs])
            states = list(states)
            ys.append(list(y) if isinstance(y, (list, tuple)) else [y])
        return states, [vp.stack([step[i] for step in ys], dim) for i in range(len(ys[0]))] if ys else []
    if not traced:
        return run()
    from vectorphile.core.tensor import Tensor
    # the body: fn traced once on step-shaped example values, in a node list of its own
    outer_nodes, outer_shapes, outer_sym = g.nodes, g.shapes, g.sym_cache
    g.nodes, g.shapes, g.sym_cache = [], {}, {}
    body_in, ex_states, ex_slices = [], [], []
    try:
        for t in init:
            e = t.detach().clone()
            nm = g.fresh('state_in')
            g.name(e, nm)
            body_in.append(P.value_info(nm, _dt(e), [None] * len(e.shape)))
            ex_states.append(e)
        for x in xs:
            with vp.no_grad():
                g.depth += 1
                try:
                    e = x.select(dim, 0).detach().clone()
                finally:
                    g.depth -= 1
            nm = g.fresh('slice_in')
            g.name(e, nm)
            body_in.append(P.value_info(nm, _dt(e), [None] * len(e.shape)))
            ex_slices.append(e)
        new_states, y = fn(ex_states, ex_slices)
        ys = list(y) if isinstance(y, (list, tuple)) else [y]
        body_out = []
        for kind, vals in (('state_out', list(new_states)), ('y_out', ys)):
            for v in vals:
                nm = g.fresh(kind)
                src = g.names.get(id(v)) or g.constant(v)
                g.nodes.append(P.node('Identity', [src], [nm], name=f'{nm}_id'))
                body_out.append(P.value_info(nm, _dt(v), [None] * len(v.shape)))
        body = P.graph(g.fresh('scan_body'), g.nodes, body_in, body_out, [])
    finally:
        g.nodes, g.shapes, g.sym_cache = outer_nodes, outer_shapes, outer_sym
    ns = len(init)
    outs = g.node('Scan', [g.value(t) for t in init] + [g.value(x) for x in xs], n_out=ns + len(ys), body=P.Graph_(body),
                  num_scan_inputs=len(xs), scan_input_axes=[_axis(dim, len(x.shape)) for x in xs],
                  scan_output_axes=[_axis(dim, len(v.shape) + 1) for v in ys])
    outs = outs if isinstance(outs, list) else [outs]
    g.depth += 1
    try:
        states, stacked = run()
    finally:
        g.depth -= 1
    for t, nm in zip(states + stacked, outs):
        g.name(t, nm)
    return states, stacked


# ===================================================================== the table

def _table():
    E = _elementwise
    T = {
        # arithmetic
        '__add__': E('Add'), '__radd__': _relem('Add'), '__sub__': E('Sub'), '__rsub__': _relem('Sub'), '__mul__': E('Mul'),
        '__rmul__': _relem('Mul'), '__truediv__': E('Div'), '__rtruediv__': _relem('Div'), '__pow__': _sym_pow, '__rpow__': _sym_rpow,
        '__iadd__': E('Add'), '__isub__': E('Sub'), '__imul__': E('Mul'), '__itruediv__': E('Div'),
        '__floordiv__': E('Div'), '__mod__': E('Mod'),
        '__neg__': _unary('Neg'), '__abs__': _unary('Abs'), '__matmul__': _sym_matmul, '__rmatmul__': lambda g, o, a, b: _sym_matmul(g, o, b, a),
        '__eq__': _compare('Equal'), '__ne__': _compare('Equal', True), '__lt__': _compare('Less'), '__le__': _compare('LessOrEqual'),
        '__gt__': _compare('Greater'), '__ge__': _compare('GreaterOrEqual'),
        '__and__': E('And'), '__or__': E('Or'), '__invert__': _unary('Not'), '__xor__': E('Xor'),
        '__getitem__': _sym_getitem, '__setitem__': _sym_setitem,
        'add': E('Add'), 'sub': E('Sub'), 'subtract': E('Sub'), 'mul': E('Mul'), 'multiply': E('Mul'), 'div': E('Div'), 'divide': E('Div'),
        'true_divide': E('Div'), 'pow': _sym_pow, 'maximum': E('Max'), 'minimum': E('Min'), 'fmod': E('Mod'),
        'eq': _compare('Equal'), 'ne': _compare('Equal', True), 'lt': _compare('Less'), 'le': _compare('LessOrEqual'),
        'gt': _compare('Greater'), 'ge': _compare('GreaterOrEqual'), 'logical_and': E('And'), 'logical_or': E('Or'),
        'logical_not': _unary('Not'),
        'add_': E('Add'), 'sub_': E('Sub'), 'mul_': E('Mul'), 'div_': E('Div'),
        # unary
        'neg': _unary('Neg'), 'abs': _unary('Abs'), 'exp': _unary('Exp'), 'log': _unary('Log'), 'sqrt': _unary('Sqrt'),
        'rsqrt': _sym_rsqrt, 'sin': _unary('Sin'), 'cos': _unary('Cos'), 'tanh': _unary('Tanh'), 'sigmoid': _unary('Sigmoid'),
        'relu': _unary('Relu'), 'relu_': _unary('Relu'), 'erf': _unary('Erf'), 'reciprocal': _unary('Reciprocal'), 'floor': _unary('Floor'),
        'ceil': _unary('Ceil'), 'round': _unary('Round'), 'sign': _unary('Sign'), 'square': _sym_square,
        'selu': _unary('Selu', alpha=1.6732632423543772, gamma=1.0507009873554805), 'celu': lambda g, o, x, alpha=1.0, *a, **k: g.node('Celu', [g.value(x)], alpha=float(alpha)),
        'logsigmoid': _sym_logsigmoid, 'softsign': _sym_softsign, 'prelu': _sym_prelu, 'tanhshrink': _sym_tanhshrink,
        'absolute': _unary('Abs'), 'negative': _unary('Neg'), 'greater': _compare('Greater'), 'less': _compare('Less'),
        'greater_equal': _compare('GreaterOrEqual'), 'less_equal': _compare('LessOrEqual'), 'not_equal': _compare('Equal', True),
        'clamp_max': lambda g, o, x, m: _sym_clamp(g, o, x, None, m), 'tan': _unary('Tan'), 'asin': _unary('Asin'), 'acos': _unary('Acos'),
        'atan': _unary('Atan'), 'sinh': _unary('Sinh'), 'cosh': _unary('Cosh'), 'arcsin': _unary('Asin'), 'arccos': _unary('Acos'),
        'arctan': _unary('Atan'), 'sigmoid_': _unary('Sigmoid'), 'tanh_': _unary('Tanh'), 'exp_': _unary('Exp'), 'neg_': _unary('Neg'),
        'log2': lambda g, o, x: g.node('Div', [g.node('Log', [g.value(x)]), g.constant(math.log(2.0), 'float32')]),
        'log10': lambda g, o, x: g.node('Div', [g.node('Log', [g.value(x)]), g.constant(math.log(10.0), 'float32')]),
        'expm1': lambda g, o, x: g.node('Sub', [g.node('Exp', [g.value(x)]), g.constant(1.0, 'float32')]),
        'log1p': lambda g, o, x: g.node('Log', [g.node('Add', [g.value(x), g.constant(1.0, 'float32')])]),
        'gelu': _sym_gelu, 'silu': _sym_silu, 'mish': _sym_mish, 'hardswish': _sym_hardswish, 'hardsigmoid': _sym_hardsigmoid,
        'leaky_relu': _sym_leaky, 'elu': _sym_elu, 'softplus': _sym_softplus, 'relu6': _sym_relu6, 'hardtanh': _sym_hardtanh,
        'clamp': _sym_clamp, 'clip': _sym_clamp, 'clamp_min': lambda g, o, x, m: _sym_clamp(g, o, x, m, None),
        'softmax': _sym_softmax('Softmax'), 'log_softmax': _sym_softmax('LogSoftmax'),
        # reductions
        'sum': _reduce('ReduceSum'), 'mean': _reduce('ReduceMean'), 'amax': _reduce('ReduceMax'), 'amin': _reduce('ReduceMin'),
        'prod': _reduce('ReduceProd'), 'max': _sym_minmax('ReduceMax', 'ArgMax'), 'min': _sym_minmax('ReduceMin', 'ArgMin'),
        'argmax': _sym_argmax('ArgMax'), 'argmin': _sym_argmax('ArgMin'), 'var': _sym_var, 'std': _sym_std, 'logsumexp': _sym_logsumexp,
        # shapes
        'reshape': _sym_reshape, 'view': _sym_reshape, 'flatten': _sym_flatten, 'permute': _sym_permute, 'transpose': _sym_transpose,
        'swapaxes': _sym_transpose, 't': _sym_t, 'unsqueeze': _sym_unsqueeze, 'squeeze': _sym_squeeze, 'contiguous': _sym_identity,
        'clone': _sym_identity, 'detach': _sym_identity, 'expand': _sym_expand, 'expand_as': _sym_expand_as, 'repeat': _sym_repeat,
        'view_as': lambda g, o, x, other: _sym_reshape(g, o, x, list(other.shape)), 'reshape_as': lambda g, o, x, other: _sym_reshape(g, o, x, list(other.shape)),
        'cat': _sym_cat, 'concat': _sym_cat, 'concatenate': _sym_cat, 'stack': _sym_stack, 'split': _sym_split, 'chunk': _sym_chunk,
        'unbind': _sym_unbind, 'narrow': _sym_narrow, 'flip': _sym_flip, 'roll': _sym_roll,
        'float': _sym_to, 'to': _sym_to, 'type': _sym_to, 'long': _sym_to, 'int': _sym_to, 'bool': _sym_to, 'half': _sym_to, 'double': _sym_to,
        'type_as': _sym_type_as, 'swapdims': _sym_transpose, 'movedim': _sym_movedim, 'moveaxis': _sym_movedim,
        'repeat_interleave': _sym_repeat_interleave, 'topk': _sym_topk, 'any': _sym_anyall('ReduceMax'), 'all': _sym_anyall('ReduceMin'),
        'nonzero': _sym_nonzero, 'cpu': _sym_identity, 'cuda': _sym_identity,
        'pack_padded_sequence': _sym_pack, 'pad_packed_sequence': _sym_pad_packed,
        # linear algebra
        'matmul': _sym_matmul, 'mm': _sym_matmul, 'bmm': _sym_bmm, 'einsum': _sym_einsum, 'linear': _sym_linear,
        # selection
        'where': _sym_where, 'masked_fill': _sym_masked_fill, 'gather': _sym_gather, 'index_select': _sym_index_select,
        'triu': _sym_trilu(True), 'tril': _sym_trilu(False), 'cumsum': _sym_cumsum,
        # creation (traced only when a size comes from an input)
        'arange': _sym_arange, 'zeros': _factory(0), 'ones': _factory(1), 'full': _factory('full'),
        'zeros_like': _like(0), 'ones_like': _like(1), 'full_like': _like('full'),
        'new_zeros': _new_factory(0), 'new_ones': _new_factory(1), 'new_full': _new_factory('full'),
        # nn.functional
        'conv1d': _sym_conv(1), 'conv2d': _sym_conv(2), 'conv3d': _sym_conv(3), 'conv_transpose1d': _sym_conv_t(1),
        'conv_transpose2d': _sym_conv_t(2), 'conv_transpose3d': _sym_conv_t(3),
        'max_pool1d': _pool('MaxPool', 1), 'max_pool2d': _pool('MaxPool', 2), 'max_pool3d': _pool('MaxPool', 3),
        'avg_pool1d': _pool('AveragePool', 1), 'avg_pool2d': _pool('AveragePool', 2), 'avg_pool3d': _pool('AveragePool', 3),
        'adaptive_avg_pool1d': _adaptive('AveragePool', 1), 'adaptive_avg_pool2d': _adaptive('AveragePool', 2),
        'adaptive_avg_pool3d': _adaptive('AveragePool', 3), 'adaptive_max_pool1d': _adaptive('MaxPool', 1),
        'adaptive_max_pool2d': _adaptive('MaxPool', 2),
        'batch_norm': _sym_batch_norm, 'layer_norm': _sym_layer_norm, 'rms_norm': _sym_rms_norm, 'group_norm': _sym_group_norm,
        'embedding': _sym_embedding, 'dropout': _sym_dropout, 'dropout1d': _sym_dropout, 'dropout2d': _sym_dropout,
        'dropout3d': _sym_dropout, 'alpha_dropout': _sym_dropout, 'feature_alpha_dropout': _sym_dropout,
        'pad': _sym_pad, 'interpolate': _sym_interpolate, 'upsample': _sym_interpolate, 'normalize': _sym_normalize,
        'scaled_dot_product_attention': _sym_sdpa, 'flash_attention': _sym_flash, 'one_hot': _sym_one_hot,
    }
    return T


_NO_WRAP = {'__init__', '__new__', '__repr__', '__str__', '__len__', '__iter__', '__bool__', '__float__', '__int__', '__index__',
            '__hash__', '__getattribute__', '__getattr__', '__setattr__', '__delattr__', '__dir__', '__reduce__', '__reduce_ex__',
            '__getstate__', '__setstate__', '__deepcopy__', '__copy__', '__format__', '__sizeof__', '__class__', '__subclasshook__',
            '__init_subclass__', '__class_getitem__', '__array__', '__array_wrap__', '__array_priority__', '__contains__', '__dlpack__', '__dlpack_device__', '__torch_function__',
            'item', 'tolist', 'numpy', 'size', 'dim', 'numel', 'nelement', 'element_size', 'is_contiguous', 'data_ptr', 'stride',
            'backward', 'register_hook', 'requires_grad_', 'retain_grad', 'storage_offset', 'is_floating_point', 'is_complex',
            'get_device', 'untyped_storage', 'storage', 'nbytes', 'itemsize', 'shape', 'ndim', 'dtype', 'device',
            'data', 'grad', 'requires_grad', 'is_leaf', 'grad_fn', 'T', 'mT', 'H', 'mH', 'real', 'imag', 'layout', 'names',
            'equal', 'allclose', 'isclose', 'copy_', 'fill_', 'zero_', 'normal_', 'uniform_', 'random_', 'bernoulli_',
            'apply_', 'share_memory_', 'pin_memory', 'is_shared', 'is_pinned', 'new_tensor', 'new_empty', 'tensor', 'as_tensor',
            'from_numpy', 'manual_seed', 'is_tensor', 'is_grad_enabled', 'no_grad', 'enable_grad', 'set_grad_enabled', 'inference_mode',
            'randn', 'rand', 'randint', 'randperm', 'empty', 'eye', 'linspace', 'logspace', 'save', 'load', 'device', 'Tensor', 'Generator'}


class _Patcher:
    def __init__(self):
        self.saved = []

    def set(self, obj, name, value):
        self.saved.append((obj, name, vars(obj).get(name, _MISSING)))
        setattr(obj, name, value)

    def restore(self):
        for obj, name, old in reversed(self.saved):
            if old is _MISSING:
                try:
                    delattr(obj, name)
                except AttributeError:
                    pass
            else:
                setattr(obj, name, old)
        self.saved = []


_MISSING = object()
_LOCK = threading.Lock()


def _install(p):
    import vectorphile as vp
    import vectorphile.nn.functional as F
    from vectorphile.core import ops
    from vectorphile.core.tensor import Tensor
    from vectorphile.nn import recurrent, layers
    table = _table()
    wrapped = {}

    def wrap(name, orig):
        k = id(orig)
        if k not in wrapped:
            wrapped[k] = _wrap(name, orig, table.get(name))
        return wrapped[k]

    # Tensor methods and operators
    import inspect
    for name in set(dir(Tensor)):
        if name in _NO_WRAP or (name.startswith('_') and not (name.startswith('__') and name.endswith('__'))):
            continue
        try:
            raw = inspect.getattr_static(Tensor, name)
            orig = getattr(Tensor, name)
        except AttributeError:
            continue
        if isinstance(raw, (staticmethod, classmethod, property)) or not callable(orig) or isinstance(orig, type):
            continue
        p.set(Tensor, name, wrap(name, orig))
    # shape, size(): symbolic for traced tensors
    shape_desc = getattr(Tensor, 'shape')
    base_get = next(c.__dict__['shape'] for c in Tensor.__mro__ if 'shape' in c.__dict__)

    def shape(self):
        s = base_get.__get__(self, Tensor)
        g = getattr(_TL, 'g', None)
        if g is None or g.depth or id(self) not in g.names:
            return s
        nm = g.names[id(self)]
        return type(s)(SymInt(v, ('dim', nm, i)) for i, v in enumerate(s)) if not isinstance(s, tuple) else \
            tuple(SymInt(v, ('dim', nm, i)) for i, v in enumerate(s))
    p.set(Tensor, 'shape', property(shape))
    orig_size = Tensor.size

    def size(self, dim=None):
        s = self.shape
        return s if dim is None else s[dim]
    p.set(Tensor, 'size', size)
    # functions in vectorphile, vectorphile.core.ops and vectorphile.nn.functional
    import vectorphile.nn.utils as nnutils
    spaces = [vp, ops, F, recurrent, nnutils] + ([nnutils.rnn] if hasattr(nnutils, 'rnn') else [])
    for mod in spaces:
        for name, orig in list(vars(mod).items()):
            if name.startswith('_') or name in _NO_WRAP or isinstance(orig, type) or not callable(orig):
                continue
            if getattr(orig, '__module__', '') and not str(getattr(orig, '__module__', '')).startswith('vectorphile'):
                continue
            p.set(mod, name, wrap(name, orig))
    # layers that keep a function as a class attribute (AdaptiveAvgPool2d._f = staticmethod(F.adaptive_avg_pool2d))
    import vectorphile.nn as vnn
    from vectorphile.nn.module import Module
    seen = set()
    for obj in list(vars(vnn).values()) + list(vars(layers).values()):
        if not (isinstance(obj, type) and issubclass(obj, Module)) or obj in seen:
            continue
        seen.add(obj)
        for k, raw in list(vars(obj).items()):
            if isinstance(raw, staticmethod) and id(raw.__func__) in wrapped:
                p.set(obj, k, staticmethod(wrapped[id(raw.__func__)]))
    # layers whose forward is one native kernel: recorded whole
    for cls in (recurrent.RNNBase,):
        p.set(cls, 'forward', _rnn_forward(cls.forward))
    for cls in (layers._BatchNorm,):
        p.set(cls, 'forward', _bn_forward(cls.forward))


def _as_tuple(args):
    if isinstance(args, tuple):
        return args
    if isinstance(args, list):
        return tuple(args)
    return (args,)


_EXTERNAL_LIMIT = 2_000_000_000


def export(model, args, f, export_params=True, verbose=False, training=None, input_names=None, output_names=None,
           operator_export_type=None, opset_version=17, do_constant_folding=True, dynamic_axes=None, keep_initializers_as_inputs=None,
           custom_opsets=None, export_modules_as_functions=False, dynamo=False, external_data=True, **kwargs):
    """Traces model(*args) and writes the ONNX model to f (a path or a binary file). Returns None, as torch.onnx.export."""
    from vectorphile.core.tensor import Tensor
    import vectorphile as vp
    args = _as_tuple(args)
    kw_inputs = {}
    if args and isinstance(args[-1], dict):
        kw_inputs, args = args[-1], args[:-1]
    flat_in = [a for a in args if isinstance(a, Tensor)] + [v for v in kw_inputs.values() if isinstance(v, Tensor)]
    input_names = list(input_names or [f'input_{i}' for i in range(len(flat_in))])
    dynamic_axes = dynamic_axes or {}
    if opset_version < 13:
        raise ValueError('vectorphile.onnx writes opset 13 or newer')
    g = _Graph(opset_version)
    p = _Patcher()
    was_training = getattr(model, 'training', False)
    if hasattr(model, 'eval'):
        model.eval()
    # each input is a fresh tensor (an input may also be used as a constant elsewhere)
    fresh = {}
    for i, t in enumerate(flat_in):
        nm = input_names[i] if i < len(input_names) else f'input_{i}'
        g.name(t, nm)
        fresh[nm] = t
        g.dyn_sizes |= {int(t.shape[a]) for a in (dynamic_axes.get(nm) or {}) if int(t.shape[a]) > 1}
    for attr in ('parameters', 'buffers'):
        if hasattr(model, attr):
            g.owned |= {id(q) for q in getattr(model, attr)()}
    with _LOCK:
        _install(p)
        _TL.g = g
        try:
            with vp.no_grad():
                out = model(*args, **kw_inputs)
        finally:
            _TL.g = None
            p.restore()
    if was_training and hasattr(model, 'train'):
        model.train()
    outs = _flatten_outputs(out)
    output_names = list(output_names or [f'output_{i}' for i in range(len(outs))])
    nodes = g.nodes
    graph_outputs = []
    for i, o in enumerate(outs):
        nm = output_names[i] if i < len(output_names) else f'output_{i}'
        src = g.names.get(id(o))
        if src is None:
            src = g.constant(o)
        g.nodes.append(P.node('Identity', [src], [nm], name=f'out_{i}'))
        dims = _dims(o, dynamic_axes.get(nm)) if (nm in dynamic_axes or not dynamic_axes) else [None] * len(o.shape)   # sizes follow the inputs
        graph_outputs.append(P.value_info(nm, _dt(o), dims))
    graph_inputs = [P.value_info(nm, _dt(t), _dims(t, dynamic_axes.get(nm))) for nm, t in fresh.items()]
    if g.frozen:
        import warnings
        warnings.warn(f'ONNX export: {len(g.frozen)} value(s) with a dynamic size were computed outside the trace and stored as constants '
                      f'(shapes {sorted(set(g.frozen))[:4]}); the graph may only work at the example size. A function called through a '
                      'reference saved before export (not looked up at call time) is the usual cause.', stacklevel=2)
    import vectorphile
    inits = g.inits
    # protobuf caps a message at 2 GiB: past that the weights go to a side file <f>.data (external_data=False forbids it)
    if sum(len(t) for t in inits) > _EXTERNAL_LIMIT:
        if external_data is False:
            raise ValueError('ONNX export: this model is over 2 GiB, which needs external_data (a side file for the weights)')
        if hasattr(f, 'write'):
            raise ValueError('ONNX export: this model is over 2 GiB, so its weights need a side file: pass a path, not a file object')
        import os
        loc = os.path.basename(str(f)) + '.data'
        inits, off = [], 0
        with open(os.path.join(os.path.dirname(os.path.abspath(str(f))), loc), 'wb') as dh:
            for t in g.inits:
                name, dims, dt, raw = t.parts
                if len(raw) < 1024:
                    inits.append(t)
                    continue
                pad = (-off) % 4096   # page-aligned, so runtimes can map the file
                dh.write(b'\0' * pad)
                off += pad
                dh.write(raw)
                inits.append(P.external_tensor(name, dims, dt, loc, off, len(raw)))
                off += len(raw)
    gb = P.graph('main_graph', nodes, graph_inputs, graph_outputs, inits)
    mb = P.model(gb, opset=opset_version, producer_version=getattr(vectorphile, '__version__', ''))
    if hasattr(f, 'write'):
        f.write(mb)
    else:
        with open(str(f), 'wb') as fh:
            fh.write(mb)


def _dims(t, dyn):
    shape = [int(s) for s in t.shape]
    if dyn is None:
        return shape
    if isinstance(dyn, (list, tuple)):
        dyn = {int(a): f'dim_{a}' for a in dyn}
    return [str(dyn[i]) if i in dyn else s for i, s in enumerate(shape)]


def _flatten_outputs(out):
    from vectorphile.core.tensor import Tensor
    if isinstance(out, Tensor):
        return [out]
    if hasattr(out, 'logits') and isinstance(getattr(out, 'logits'), Tensor):
        return [out.logits]
    if isinstance(out, dict):
        return [v for v in out.values() if isinstance(v, Tensor)]
    if isinstance(out, (list, tuple)):
        res = []
        for o in out:
            res.extend(_flatten_outputs(o))
        return res
    return []


def __getattr__(name):   # read when first used: exporting does not need it
    if name == 'InferenceSession':
        from vectorphile.onnx.runtime import InferenceSession
        return InferenceSession
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
