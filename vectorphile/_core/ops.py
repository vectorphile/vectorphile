"""Functions of arrays without gradients: NumPy's names on NDArray. Numbers, lists, tensors and NumPy arrays are accepted too."""
from __future__ import annotations
import builtins as _b
import functools
import math

from vectorphile._core import arith as _A, rng as _rng
from vectorphile._core._load import C as _C
from vectorphile._core.arith import binary as _binary, fn as _fn, reduce as _reduce
from vectorphile._core.dtypes import _DType, _HALF, _KERNEL_CODES, _resolve_dtype
from vectorphile._core.indexing import broadcast_shapes, nonzero
from vectorphile._core.ndarray import NDArray, _axis, _cumulative, arange, array, empty, from_nested, full, gelu, ones, softmax, zeros

_F32, _F64, _I64, _BOOL = _DType('float32'), _DType('float64'), _DType('int64'), _DType('bool')
_CODES = {name: code for code, name in _KERNEL_CODES.items()}
_ALL = slice(None)


def as_array(x) -> NDArray:
    """x as an array: a tensor's data, a number as a 0-d array, lists and other libraries' arrays converted."""
    if isinstance(x, NDArray): return x
    x = getattr(x, '_data', x)
    if hasattr(x, '_ensure_cpu'): x = x._ensure_cpu()           # device memory
    if isinstance(x, NDArray): return x
    if isinstance(x, (_b.bool, int, float)): return full((), x)
    a = _A.operand(x)
    return array(x) if a is None else a


def _arg(x):
    return x if isinstance(x, (NDArray, int, float)) else as_array(x)


def _float(x):
    x = as_array(x)
    return x if x.dtype.is_floating_point else x.astype(_F32)


@functools.lru_cache(None)
def _result_type(a, b): return _binary(_A.ADD, empty((1,), a), empty((1,), b)).dtype


def result_type(*items):
    """The type that holds the values of all given arrays or types."""
    kinds = [_resolve_dtype(getattr(x, 'dtype', x)) for x in items]
    if any(k.is_complex for k in kinds): return _DType('complex128' if 'complex128' in kinds or 'float64' in kinds else 'complex64')
    return functools.reduce(_result_type, kinds)


# ── element by element ─────────────────────────────────────────────────────────────────────────────

def _two(op, name):
    def f(a, b) -> NDArray:
        a = _arg(a)
        return _binary(op, a if isinstance(a, NDArray) or isinstance(b, NDArray) else as_array(a), _arg(b))
    f.__name__ = f.__qualname__ = name
    f.__doc__ = f"{name} of two arrays, element by element, broadcast to one shape"
    return f


add, subtract, multiply, divide, power = (_two(getattr(_A, o), n) for o, n in (('ADD', 'add'), ('SUB', 'subtract'), ('MUL', 'multiply'), ('DIV', 'divide'), ('POW', 'power')))
maximum, minimum, arctan2, hypot, fmod, remainder, floor_divide = (_two(getattr(_A, o), n) for o, n in (
    ('MAX', 'maximum'), ('MIN', 'minimum'), ('ATAN2', 'arctan2'), ('HYPOT', 'hypot'), ('FMOD', 'fmod'), ('MOD', 'remainder'), ('FDIV', 'floor_divide')))


def _one(kernel, name):
    def f(a) -> NDArray: return _fn(kernel, as_array(a))
    f.__name__ = f.__qualname__ = name
    f.__doc__ = f"{name} of every element"
    return f


for _name, _kernel in dict(abs='abs', fabs='abs', sqrt='sqrt', exp='exp', log='log', log2='log2', log10='log10', log1p='log1p', expm1='expm1', sin='sin', cos='cos', tan='tan', sinh='sinh',
                           cosh='cosh', tanh='tanh', arcsin='asin', arccos='acos', arctan='atan', arcsinh='asinh', arccosh='acosh', arctanh='atanh', cbrt='cbrt', square='square',
                           reciprocal='recip', sign='sign', floor='floor', ceil='ceil', trunc='trunc', rint='round', fix='trunc', negative='neg', relu='relu', sigmoid='sigmoid', silu='silu',
                           erf='erf', erfc='erfc').items():
    globals()[_name] = _one(_kernel, _name)


def isnan(a) -> NDArray: a = as_array(a); return a != a
def isinf(a) -> NDArray: a = as_array(a); return _fn('abs', a) == math.inf if a.dtype.is_floating_point else zeros(a.shape, _BOOL)
def isfinite(a) -> NDArray: a = as_array(a); return _fn('abs', a) < math.inf if a.dtype.is_floating_point else ones(a.shape, _BOOL)


def fmax(a, b) -> NDArray:
    """The larger element; the other one where one is NaN."""
    a, b = as_array(a), as_array(b)
    return _C.where(isnan(a), b, _C.where(isnan(b), a, maximum(a, b)))


def fmin(a, b) -> NDArray:
    a, b = as_array(a), as_array(b)
    return _C.where(isnan(a), b, _C.where(isnan(b), a, minimum(a, b)))


def where(cond, x=None, y=None):
    """x where cond holds, else y. With cond alone: the positions where it holds."""
    cond = as_array(cond)
    if x is None and y is None: return nonzero(cond)
    if cond.dtype is not _BOOL: cond = cond != 0
    return _C.where(cond, _arg(x), _arg(y))


def degrees(a) -> NDArray: return _float(a) * (180.0 / math.pi)
def radians(a) -> NDArray: return _float(a) * (math.pi / 180.0)


def heaviside(a, h0=0.5) -> NDArray:
    a = _float(a)
    return _C.where(a > 0, 1.0, _C.where(a == 0, _arg(h0), a * 0.0)).astype(a.dtype, copy=False)


def sinc(a) -> NDArray:
    """sin(pi x) / (pi x), 1 at 0"""
    x = _float(a) * math.pi
    return _C.where(x == 0, 1.0, _fn('sin', x) / x)


def clip(a, a_min=None, a_max=None) -> NDArray:
    return as_array(a).clip(None if a_min is None else _arg(a_min), None if a_max is None else _arg(a_max))


def nan_to_num(a, nan=0.0, posinf=None, neginf=None) -> NDArray:
    a = as_array(a)
    if not a.dtype.is_floating_point: return a.copy()
    big = {'float16': 65504.0, 'float64': 1.7976931348623157e308}.get(a.dtype, 3.3895313892515355e38 if a.dtype == 'bfloat16' else 3.4028234663852886e38)
    r = _C.where(a != a, float(nan), a)
    r = _C.where(r == math.inf, big if posinf is None else float(posinf), r)
    return _C.where(r == -math.inf, -big if neginf is None else float(neginf), r)


def gcd(a: int, b: int) -> int: return math.gcd(int(a), int(b))
def lcm(a: int, b: int) -> int: return math.lcm(int(a), int(b))


# ── reductions ─────────────────────────────────────────────────────────────────────────────────────

def sum(a, axis=None, keepdims=False) -> NDArray: return _reduce(_A.SUM, as_array(a), axis, keepdims)
def mean(a, axis=None, keepdims=False) -> NDArray: return _reduce(_A.MEAN, as_array(a), axis, keepdims)
def prod(a, axis=None, keepdims=False) -> NDArray: return _reduce(_A.PROD, as_array(a), axis, keepdims)
def max(a, axis=None, keepdims=False) -> NDArray: return _reduce(_A.AMAX, as_array(a), axis, keepdims)
def min(a, axis=None, keepdims=False) -> NDArray: return _reduce(_A.AMIN, as_array(a), axis, keepdims)
def std(a, axis=None, keepdims=False, ddof=0) -> NDArray: return _reduce(_A.STD, as_array(a), axis, keepdims, ddof)
def var(a, axis=None, keepdims=False, ddof=0) -> NDArray: return _reduce(_A.VAR, as_array(a), axis, keepdims, ddof)


def _norm_vector(a, p, axis, keepdims):
    if p == 2: return _fn('sqrt', _reduce(_A.SUM, _fn('square', a), axis, keepdims))
    if p == 0: return _reduce(_A.SUM, a != 0, axis, keepdims).astype(a.dtype)
    m = _fn('abs', a)
    if p == 1: return _reduce(_A.SUM, m, axis, keepdims)
    if p in (math.inf, -math.inf): return _reduce(_A.AMAX if p > 0 else _A.AMIN, m, axis, keepdims)
    return _reduce(_A.SUM, m ** float(p), axis, keepdims) ** (1.0 / p)


def norm(a, ord=None, axis=None, keepdims=False) -> NDArray:
    """NumPy's linalg.norm: of all elements, of vectors along one axis, or of matrices in two axes."""
    a = _float(a)
    if axis is None:
        if ord is None: return _norm_vector(a, 2, None, keepdims)
        axis = tuple(range(a.ndim))
        if len(axis) > 2: raise ValueError("norm: name one or two axes")
    axis = (axis,) if isinstance(axis, int) else tuple(axis)
    axis = tuple(_axis(i, a.ndim) for i in axis)
    if len(axis) == 1: return _norm_vector(a, 2 if ord is None else ord, axis, keepdims)
    if len(axis) != 2: raise ValueError("norm: name one or two axes")
    if ord in (None, 'fro'): return _norm_vector(a, 2, axis, keepdims)
    if ord in (1, -1, math.inf, -math.inf):
        rows, cols = axis
        total = _norm_vector(a, 1, (rows,) if ord in (1, -1) else (cols,), True)
        r = _reduce(_A.AMAX if ord > 0 else _A.AMIN, total, axis, True)
    elif ord in (2, -2, 'nuc'):
        from vectorphile.linalg import _singular_values
        rest = [i for i in range(a.ndim) if i not in axis]
        s = _singular_values(a.transpose(rest + list(axis)))
        r = s.sum(-1) if ord == 'nuc' else _reduce(_A.AMAX if ord == 2 else _A.AMIN, s, -1)
        r = r.reshape(tuple(1 if i in axis else n for i, n in enumerate(a.shape)))
    else: raise ValueError(f"norm: no matrix norm of order {ord!r}")
    return r if keepdims else r.reshape(tuple(n for i, n in enumerate(a.shape) if i not in axis))


def cumsum(a, axis=None) -> NDArray: return as_array(a).cumsum(axis)
def cumprod(a, axis=None) -> NDArray: return as_array(a).cumprod(axis)
def cummax(a, axis=-1) -> NDArray: return _cumulative(as_array(a), axis, 2)
def cummin(a, axis=-1) -> NDArray: return _cumulative(as_array(a), axis, 3)


# ── products ───────────────────────────────────────────────────────────────────────────────────────

def matmul(a, b) -> NDArray: return _C.matmul(as_array(a), as_array(b))


def dot(a, b) -> NDArray:
    """NumPy's dot: the product of numbers, vectors or matrices; for more axes the last of a with the second last of b."""
    a, b = as_array(a), as_array(b)
    if a.ndim == 0 or b.ndim == 0: return a * b
    if b.ndim <= 2: return _C.matmul(a, b)
    rest = [i for i in range(b.ndim) if i != b.ndim - 2]
    r = _C.matmul(a.reshape(-1, a.shape[-1]), b.transpose([b.ndim - 2] + rest).reshape(b.shape[-2], -1))
    return r.reshape((*a.shape[:-1], *(b.shape[i] for i in rest)))


def outer(a, b) -> NDArray: return as_array(a).reshape(-1, 1) * as_array(b).reshape(1, -1)


def einsum(eq, *xs):
    """Sums of products named by letters. Written with the methods arrays and tensors share, so tensors get their gradients."""
    eq = eq.replace(' ', '')
    left, arrow, out = eq.partition('->')
    terms = left.split(',')
    if len(terms) != len(xs): raise ValueError(f"einsum: {len(terms)} terms for {len(xs)} arrays")
    dots = _b.max((x.ndim - len(t.replace('...', '')) for t, x in zip(terms, xs) if '...' in t), default=0)
    names = [chr(0x3B1 + i) for i in range(dots)]              # letters for the axes under an ellipsis
    ops = []
    for t, x in zip(terms, xs):
        if '...' in t: t = t.replace('...', ''.join(names[dots - (x.ndim - len(t) + 3):]))
        if len(t) != x.ndim: raise ValueError(f"einsum: '{t}' names {len(t)} axes of an array with {x.ndim}")
        ops.append((t, x))
    if arrow: out = out.replace('...', ''.join(names))
    else:
        joined = ''.join(t for t, _ in ops)
        out = ''.join(names) + ''.join(sorted(c for c in set(joined) if joined.count(c) == 1 and c not in names))
    size = {}
    for t, x in ops:
        for c, n in zip(t, x.shape):
            if size.setdefault(c, n) == 1: size[c] = n
            elif n not in (1, size[c]): raise ValueError(f"einsum: axis '{c}' has sizes {size[c]} and {n}")
    if len(set(out)) != len(out) or not set(out) <= set(size): raise ValueError(f"einsum: '{out}' is no possible result")
    ops = [_einsum_one(t, x, set(out).union(*(u for j, (u, _) in enumerate(ops) if j != i))) for i, (t, x) in enumerate(ops)]
    while len(ops) > 1:
        i, j = (0, 1) if len(ops) == 2 else _b.min(((i, j) for i in range(len(ops)) for j in range(i + 1, len(ops))), key=lambda p: _einsum_cost(ops, p, out, size))
        (a, x), (b, y) = ops[i], ops[j]
        rest = [o for k, o in enumerate(ops) if k not in (i, j)]
        ops = rest + [_einsum_two(a, x, b, y, set(out).union(*(u for u, _ in rest)))]
    t, x = ops[0]
    t, x = _einsum_one(t, x, set(out))
    if t != out: x = x.transpose([t.index(c) for c in out])
    return x


def _einsum_cost(ops, pair, out, size):
    (a, _), (b, _) = (ops[k] for k in pair)
    keep = set(out).union(*(u for k, (u, _) in enumerate(ops) if k not in pair))
    n = lambda s: math.prod(size[c] for c in s)
    return n((set(a) | set(b)) & keep) - n(a) - n(b), n(set(a) | set(b))


def _einsum_one(t, x, keep):
    """Takes diagonals of repeated letters and sums over letters nobody else needs."""
    while len(set(t)) < len(t):
        c = next(c for c in t if t.count(c) > 1)
        i = t.index(c); j = t.index(c, i + 1)
        x = x.diagonal(0, i, j)
        t = t[:i] + t[i + 1:j] + t[j + 1:] + c
    gone = [i for i, c in enumerate(t) if c not in keep]
    if gone: x = x.sum(tuple(gone)); t = ''.join(c for c in t if c in keep)
    return t, x


def _einsum_two(a, x, b, y, keep):
    shared = [c for c in a if c in b]
    done = [c for c in shared if c not in keep and x.shape[a.index(c)] == y.shape[b.index(c)]]
    if not done:                                               # nothing to sum over: a product with broadcasting
        order = a + ''.join(c for c in b if c not in a)
        x = x.reshape((*x.shape, *(1,) * (len(order) - len(a))))
        perm = [b.index(c) for c in order if c in b]
        y = y if perm == list(range(len(b))) else y.transpose(perm)
        k = iter(y.shape)
        r = x * y.reshape(tuple(next(k) if c in b else 1 for c in order))
        return _einsum_one(order, r, keep)
    batch = [c for c in shared if c not in done]
    fa, fb = [c for c in a if c not in shared], [c for c in b if c not in shared]
    pa, pb = [a.index(c) for c in batch + fa + done], [b.index(c) for c in batch + done + fb]
    if pa != list(range(len(a))): x = x.transpose(pa)
    if pb != list(range(len(b))): y = y.transpose(pb)
    nb, k = len(batch), math.prod(x.shape[len(batch) + len(fa):])
    sa, sb = x.shape[nb:nb + len(fa)], y.shape[nb + len(done):]
    if len(fa) != 1 or len(done) != 1: x = x.reshape((*x.shape[:nb], math.prod(sa), k))
    if len(fb) != 1 or len(done) != 1: y = y.reshape((*y.shape[:nb], k, math.prod(sb)))
    r = x @ y
    if len(fa) != 1 or len(fb) != 1: r = r.reshape((*r.shape[:nb], *sa, *sb))
    return ''.join(batch + fa + fb), r


# ── shapes ─────────────────────────────────────────────────────────────────────────────────────────

def reshape(a, *shape) -> NDArray: return as_array(a).reshape(*shape)
def transpose(a, axes=None) -> NDArray: return as_array(a).transpose() if axes is None else as_array(a).transpose(axes)
def swapaxes(a, axis1, axis2) -> NDArray: return as_array(a).swapaxes(axis1, axis2)
def broadcast_to(a, shape) -> NDArray: return _C.expand(as_array(a), shape)


def moved(nd, source, destination):
    """The order of the axes after some of them have moved."""
    source = [_axis(s, nd) for s in ((source,) if isinstance(source, int) else source)]
    destination = [_axis(d, nd) for d in ((destination,) if isinstance(destination, int) else destination)]
    if len(source) != len(destination) or len(set(source)) != len(source) or len(set(destination)) != len(destination): raise ValueError("moveaxis: one new place for each axis is needed")
    order = [i for i in range(nd) if i not in source]
    for d, s in sorted(zip(destination, source)): order.insert(d, s)
    return order


def moveaxis(a, source, destination) -> NDArray:
    a = as_array(a)
    return a.transpose(moved(a.ndim, source, destination))


def atleast_nd(a, ndim) -> NDArray:
    a = as_array(a)
    return a if a.ndim >= ndim else a.reshape((1,) * (ndim - a.ndim) + a.shape)


def concatenate(arrays, axis=0) -> NDArray:
    xs = [as_array(x) for x in arrays]
    if not xs: raise ValueError("nothing to concatenate")
    if len(xs) > 1 and any(x.shape == (0,) for x in xs): xs = [x for x in xs if x.shape != (0,)] or xs[:1]                       # PyTorch skips empty lists
    if axis is None: xs = [x.reshape(-1) for x in xs]; axis = 0
    first = xs[0]
    axis = _axis(axis, first.ndim)
    if first.ndim == 0: raise ValueError("numbers cannot be concatenated; use stack")
    lead, tail, total = first.shape[:axis], first.shape[axis + 1:], 0
    for x in xs:
        if x.ndim != first.ndim or x.shape[:axis] != lead or x.shape[axis + 1:] != tail:
            raise ValueError(f"concatenate: shapes {first.shape} and {x.shape} differ outside axis {axis}")
        total += x.shape[axis]
    dtype = first.dtype if all(x.dtype is first.dtype for x in xs) else result_type(*xs)
    if dtype.is_complex: return _complex_parts(lambda part: concatenate([part(x) for x in arrays], axis), dtype)
    out, at, before = _C.full((*lead, total, *tail), None, dtype), 0, (_ALL,) * axis
    for x in xs:
        end = at + x.shape[axis]
        if end > at: out[before + (slice(at, end),)] = x
        at = end
    return out


def _complex_parts(f, dtype):
    from vectorphile._core.complex import ComplexNDArray
    def part(name):
        def take(x):
            x = getattr(x, '_data', x)
            return getattr(x, name) if isinstance(x, ComplexNDArray) else x if name == 'real' else zeros(x.shape, x.dtype)
        return take
    return ComplexNDArray(f(part('real')), f(part('imag')), dtype)


def stack(arrays, axis=0) -> NDArray:
    xs = [as_array(x) for x in arrays]
    if not xs: raise ValueError("nothing to stack")
    shape = xs[0].shape
    if any(x.shape != shape for x in xs): raise ValueError(f"stack: all arrays need the shape {shape}")
    axis = _axis(axis, len(shape) + 1)
    return concatenate([x.reshape((*shape[:axis], 1, *shape[axis:])) for x in xs], axis)


def split(a, indices_or_sections, axis=0) -> list:
    """Views of a, cut into equal sections (the last one takes the rest) or at the given positions."""
    a = as_array(a)
    axis = _axis(axis, a.ndim); n = a.shape[axis]
    if isinstance(indices_or_sections, int):
        size = n // indices_or_sections
        cuts = [size * i for i in range(indices_or_sections)] + [n]
    else: cuts = [0, *(int(i) for i in indices_or_sections), n]
    lead = (_ALL,) * axis
    return [a[lead + (slice(lo, hi),)] for lo, hi in zip(cuts, cuts[1:])]


def flip(a, axis=None) -> NDArray:
    a = as_array(a)
    axes = range(a.ndim) if axis is None else [_axis(i, a.ndim) for i in ((axis,) if isinstance(axis, int) else axis)]
    return a[tuple(slice(None, None, -1) if i in axes else _ALL for i in range(a.ndim))].copy() if a.ndim else a.copy()


def roll(a, shift, axis=None) -> NDArray:
    from vectorphile._core.fft import roll as one
    a = as_array(a)
    if axis is None: return one(a.reshape(-1), int(shift), 0).reshape(a.shape)
    if isinstance(axis, int): axis, shift = (axis,), (shift,) if isinstance(shift, int) else shift
    for i, s in zip(axis, (shift,) * len(axis) if isinstance(shift, int) else shift): a = one(a, int(s), i)
    return a


def tile(a, reps) -> NDArray:
    a = as_array(a)
    reps = (reps,) if isinstance(reps, int) else tuple(int(r) for r in reps)
    nd = _b.max(a.ndim, len(reps))
    reps, shape = (1,) * (nd - len(reps)) + reps, (1,) * (nd - a.ndim) + a.shape
    x = _C.expand(a.reshape([v for s in shape for v in (1, s)]), [v for r, s in zip(reps, shape) for v in (r, s)])
    return x.copy().reshape([r * s for r, s in zip(reps, shape)])


def pad_index(n, before, after, mode):
    """Which of n elements to take so that the axis grows by before and after; None for mode 'constant'."""
    if mode == 'constant': return None
    if n == 0: raise ValueError("cannot extend an empty axis")
    if mode in ('edge', 'replicate'): return [_b.min(_b.max(i, 0), n - 1) for i in range(-before, n + after)]
    if mode in ('wrap', 'circular'): return [i % n for i in range(-before, n + after)]
    if mode == 'reflect':
        if n == 1: return [0] * (before + 1 + after)
        period = 2 * (n - 1)
        return [_b.min(i % period, period - i % period) for i in range(-before, n + after)]
    if mode == 'symmetric': return [_b.min(i % (2 * n), 2 * n - 1 - i % (2 * n)) for i in range(-before, n + after)]
    raise ValueError(f"unknown way to pad: {mode!r}")


def pad(a, pad_width, mode='constant', constant_values=0) -> NDArray:
    """a with (before, after) more elements along each axis. A negative width cuts elements off."""
    a = as_array(a)
    width = [(pad_width, pad_width)] * a.ndim if isinstance(pad_width, int) else [tuple(pad_width)] * a.ndim if isinstance(pad_width[0], int) else [tuple(p) for p in pad_width]
    if len(width) != a.ndim: raise ValueError(f"pad: {len(width)} widths for {a.ndim} axes")
    if any(v < 0 for p in width for v in p):
        a = a[tuple(slice(_b.max(0, -lo), n - _b.max(0, -hi)) for (lo, hi), n in zip(width, a.shape))]
        width = [(_b.max(lo, 0), _b.max(hi, 0)) for lo, hi in width]
    if mode != 'constant':
        for i, (lo, hi) in enumerate(width):
            if lo or hi: a = a[(_ALL,) * i + (from_nested(pad_index(a.shape[i], lo, hi, mode)).astype(_I64),)]
        return a
    out = full(tuple(n + lo + hi for n, (lo, hi) in zip(a.shape, width)), constant_values, a.dtype)
    out[tuple(slice(lo, lo + n) for n, (lo, _) in zip(a.shape, width))] = a
    return out


def diag(a, k=0) -> NDArray:
    """A square matrix with a on its k-th diagonal, or that diagonal of a matrix."""
    a = as_array(a)
    if a.ndim == 2: return a.diagonal(k).copy()
    if a.ndim != 1: raise ValueError("diag: a vector or matrix is needed")
    n = a.shape[0] + _b.abs(k)
    out = zeros((n, n), a.dtype)
    out.diagonal(k)[...] = a
    return out


@functools.lru_cache(16)
def triangle(n, m, k=0) -> NDArray:
    """True on and below the k-th diagonal."""
    return arange(n).reshape(n, 1) + k >= arange(m)


def tril(a, k=0) -> NDArray:
    a = as_array(a)
    return _C.where(triangle(*a.shape[-2:], k), a, 0)


def triu(a, k=0) -> NDArray:
    a = as_array(a)
    return _C.where(triangle(*a.shape[-2:], k - 1), 0, a)


def meshgrid(*arrays, indexing='xy') -> list:
    xs = [as_array(a).reshape(-1) for a in arrays]
    if indexing not in ('xy', 'ij'): raise ValueError("indexing must be 'xy' or 'ij'")
    order = list(range(len(xs)))
    if indexing == 'xy' and len(xs) > 1: order[:2] = [1, 0]
    shape = tuple(xs[i].shape[0] for i in order)
    return [_C.expand(x.reshape([-1 if o == i else 1 for o in order]), shape).copy() for i, x in enumerate(xs)]


# ── order, counting ────────────────────────────────────────────────────────────────────────────────

def argsort(a, axis=-1, descending=False) -> NDArray: return as_array(a).argsort(axis, descending)
def sort(a, axis=-1, descending=False) -> NDArray: return as_array(a).sort(axis, descending)


def unique(a):
    """(the different values in order, the position of every element in them, how often each occurs)"""
    a = as_array(a).reshape(-1)
    if not a.size: return a.copy(), zeros((0,), _I64), zeros((0,), _I64)
    order = a.argsort()
    s = a[order]
    new = ones((a.size,), _BOOL)
    new[1:] = s[1:] != s[:-1]
    first, = nonzero(new)
    inverse = empty((a.size,), _I64)
    inverse[order] = new.astype(_I64).cumsum() - 1
    return s[first], inverse, concatenate([first[1:], full((1,), a.size, _I64)]) - first


def searchsorted(a, values, side='left') -> NDArray:
    """Where each value belongs in the sorted vector a, or for more axes in the row of a with the same number."""
    a, v = as_array(a), as_array(values)
    if side not in ('left', 'right'): raise ValueError("side must be 'left' or 'right'")
    kind = result_type(a, v) if a.dtype is not v.dtype else a.dtype
    if kind in _HALF or kind is _BOOL: kind = _F32
    shape, n = v.shape, a.shape[-1]
    rows = a.size // n if n else 1
    if a.ndim > 1 and a.shape[:-1] != shape[:-1]: raise ValueError(f"searchsorted: rows of {a.shape} and {shape} do not match")
    out = _C.buf('q', v.size)
    if v.size: _C.t_search(_CODES[kind], a.astype(kind, copy=False)._get_buf(), v.astype(kind, copy=False)._get_buf(), out, rows, n, v.size // rows, side == 'right')
    return NDArray(out, shape, None, _I64)


def bincount(a, weights=None, minlength=0) -> NDArray:
    a = as_array(a).reshape(-1)
    if a.dtype.kind == 'f': a = a.astype(_I64)
    if a.dtype is not _I64: a = a.astype(_I64)
    if a.size and a.min() < 0: raise ValueError("bincount: negative numbers")
    n = _b.max(a.max() + 1 if a.size else 0, minlength)
    w = ones((a.size,), _I64) if weights is None else as_array(weights).reshape(-1)
    if w.dtype not in (_I64, _F64): w = w.astype(_F32)
    if w.size != a.size: raise ValueError("bincount: one weight per number is needed")
    out = zeros((n,), w.dtype)
    if a.size: _C.axis_take(2, _CODES[w.dtype], out._buf, a._get_buf(), w._get_buf(), 1, n, a.size, 1)
    return out


def histogram(a, bins=10, range=None, weights=None):
    """(how many elements fall into each bin, the edges of the bins). The last bin includes its right edge."""
    a = _float(a).reshape(-1)
    if isinstance(bins, int):
        lo, hi = (float(a.min()), float(a.max())) if range is None and a.size else (0.0, 1.0) if range is None else (float(range[0]), float(range[1]))
        if lo == hi: lo, hi = lo - 0.5, hi + 0.5
        edges = arange(bins + 1).astype(_F64) * ((hi - lo) / bins) + lo
        edges[bins] = hi
    else: edges = as_array(bins).astype(_F64)
    n = edges.size - 1
    x = a.astype(_F64)
    at = searchsorted(edges, x, 'right') - 1
    at = _C.where(x == edges[n], n - 1, at)
    ok = (at >= 0) & (at < n)
    if weights is not None: weights = as_array(weights).reshape(-1)[ok]
    return bincount(at[ok], weights, n), edges.astype(a.dtype if a.dtype is _F64 else _F32)


def diff(a, n=1, axis=-1) -> NDArray:
    a = as_array(a)
    lead = (_ALL,) * _axis(axis, a.ndim)
    for _ in range(n): a = a[lead + (slice(1, None),)] - a[lead + (slice(None, -1),)] if a.dtype is not _BOOL else a[lead + (slice(1, None),)] ^ a[lead + (slice(None, -1),)]
    return a


def gradient(a, *spacing, axis=None, edge_order=1):
    """Differences between neighbours: central ones inside, one-sided ones at the ends. An array for one axis, else a list."""
    a = _float(a)
    axes = list(range(a.ndim)) if axis is None else [axis] if isinstance(axis, int) else list(axis)
    if spacing and len(spacing) not in (1, len(axes)): raise ValueError("gradient: one spacing, or one per axis")
    out = []
    for k, ax in enumerate(axes):
        x = a.swapaxes(ax, -1); n = x.shape[-1]
        if n < edge_order + 1: raise ValueError("gradient: the axis is too short")
        h = spacing[k if len(spacing) > 1 else 0] if spacing else 1.0
        if not isinstance(h, (int, float)): h = as_array(h)
        r = empty(x.shape, a.dtype)
        if isinstance(h, NDArray) and h.ndim == 1:             # coordinates instead of a step
            d = h[1:] - h[:-1]
            p, q = d[:-1], d[1:]
            if n > 2: r[..., 1:-1] = -q / (p * (p + q)) * x[..., :-2] + (q - p) / (p * q) * x[..., 1:-1] + p / (q * (p + q)) * x[..., 2:]
            first, last = d[0], d[-1]
            p1, q1, p2, q2 = (d[0], d[1], d[-2], d[-1]) if n > 2 else (first, first, last, last)
        else:
            if n > 2: r[..., 1:-1] = (x[..., 2:] - x[..., :-2]) / (2.0 * h)
            first = last = p1 = q1 = p2 = q2 = h
        if edge_order == 1:
            r[..., 0] = (x[..., 1] - x[..., 0]) / first
            r[..., -1] = (x[..., -1] - x[..., -2]) / last
        else:
            r[..., 0] = -(2.0 * p1 + q1) / (p1 * (p1 + q1)) * x[..., 0] + (p1 + q1) / (p1 * q1) * x[..., 1] - p1 / (q1 * (p1 + q1)) * x[..., 2]
            r[..., -1] = q2 / (p2 * (p2 + q2)) * x[..., -3] - (p2 + q2) / (p2 * q2) * x[..., -2] + (2.0 * q2 + p2) / (q2 * (p2 + q2)) * x[..., -1]
        out.append(r.swapaxes(ax, -1).contiguous())
    return out[0] if len(out) == 1 else out


# ── random numbers ─────────────────────────────────────────────────────────────────────────────────

def _size(shape): return tuple(shape[0]) if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape
def rand(*shape, dtype='float32') -> NDArray: return _rng.uniform(0.0, 1.0, _size(shape), dtype)
def randn(*shape, dtype='float32') -> NDArray: return _rng.normal(0.0, 1.0, _size(shape), dtype)
def randint(low, high=None, size=None, dtype='int64') -> NDArray: return _rng.integers(low, high, size, dtype)
def bernoulli(shape, p=0.5) -> NDArray: return _rng.bernoulli(p, shape)
def normal(mean=0.0, std=1.0, size=None) -> NDArray: return _rng.normal(mean, std, size)
