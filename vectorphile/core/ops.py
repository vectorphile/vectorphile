"""Operations on tensors, with gradients.

Names, arguments and results follow PyTorch. The methods of Tensor and the functions of the `vectorphile` namespace are both
installed from here (see `install`), so the two always agree.

The functions called _v_... pass a gradient back: they get the gradient of the result and the values saved for them, and return
one gradient per input. These are arrays, or tensors when second derivatives are wanted, so they are written with what arrays
and tensors have in common: operators, .shape, .reshape(shape), .transpose(axes), .sum(axes, keep) and the helpers below.
"""
from __future__ import annotations
import builtins as _b
import functools
import itertools
import math
import operator
from collections import namedtuple

from vectorphile._core import arith as _A, ops as _O, rng as _rng
from vectorphile._core._load import C as _C
from vectorphile._core.arith import binary as _bin, reduce as _red
from vectorphile._core.complex import ComplexNDArray
from vectorphile._core.dtypes import _DType, _HALF, _KERNEL_CODES, _resolve_dtype
from vectorphile._core.indexing import Plan, Region, Strided, broadcast_shapes
from vectorphile._core.ndarray import NDArray, _axis, _cumulative, _last
from vectorphile._core import flops as _flops
from vectorphile.core import unary as _u
from vectorphile.core.engine import enable_grad, grad_mode, record, record_many, wrap

_F32, _F64, _I64, _BOOL = _DType('float32'), _DType('float64'), _DType('int64'), _DType('bool')
_RANK = {'b': 0, 'i': 1, 'u': 1, 'f': 2, 'c': 3}                # which kind of number can hold which
_CODES = {name: code for code, name in _KERNEL_CODES.items()}
_STORED = {c: {'e': 'H', 'E': 'H', '?': 'B'}.get(c, c) for c in _KERNEL_CODES}
_ALL = slice(None)
MaxResult = namedtuple('MaxResult', 'values indices')
SortResult = namedtuple('SortResult', 'values indices')


# ── helpers for arrays and tensors alike ───────────────────────────────────────────────────────────

def _nd(x) -> NDArray:
    """The data of a tensor as an array on the CPU. Lists and numbers are converted."""
    d = getattr(x, '_data', x)
    return d if type(d) is NDArray else _O.as_array(d)


def _t(x):
    """x as a tensor"""
    return x if isinstance(x, Tensor) else wrap(_O.as_array(x))


def _expand(g, shape):
    if type(g) is NDArray: return _C.expand(g, shape)
    return expand(g, shape) if isinstance(g, Tensor) else g._parts(lambda a: _C.expand(a, shape))


def _choose(c, a, b): return _C.where(c, a, b) if type(c) is NDArray else where(c, a, b)
def _f(name, x, p=0.0, q=0.0): return _C.unary(_u._FN[name], x, p, q) if type(x) is NDArray else _u.apply(x, name, p, q)
def _join(parts, ax): return _O.concatenate(parts, ax) if type(parts[-1]) is NDArray else cat(parts, ax)
def _conj(x): return x.conj() if x.dtype.is_complex else x


def _dim(dim, axis=None):
    """The dimensions of a reduction: None for all, a number or a tuple."""
    if dim is None: dim = axis
    return (tuple(dim) or None) if isinstance(dim, (tuple, list)) else dim


def _kept(shape, dim):
    """The shape after a reduction that keeps the reduced dimensions with length 1."""
    nd = len(shape)
    if dim is None: return (1,) * nd
    gone = {_axis(a, nd) for a in (dim if isinstance(dim, tuple) else (dim,))}
    return tuple(1 if i in gone else n for i, n in enumerate(shape))


def _over(g, shape, dim):
    """The gradient of a reduction, spread over the elements it was computed from."""
    return _expand(g if dim is None else g.reshape(_kept(shape, dim)), shape)


def _v_same(g, *_): return g
def _v_twice(g): return g, g
def _v_shape(g, shape): return g.reshape(shape)


def _pick(x, plan):
    """x[plan], for a plan of vectorphile._core.indexing"""
    return plan.take(x) if type(x) is NDArray else record(plan.take(_nd(x)), (x,), _spread, (plan,))


def _spread(g, plan):
    """Zeros with g added where the plan picks: the gradient of _pick, as _pick is of this."""
    if type(g) is not NDArray:
        if isinstance(g, ComplexNDArray): return g._parts(lambda a: _spread(a, plan))
        return record(_spread(_nd(g), plan), (g,), _pick, (plan,))
    z = _O.zeros(plan.source, g.dtype)
    plan.add(z, g)
    return z


def _erase(g, plan):
    """g with zeros where the plan picks"""
    if type(g) is not NDArray: return record(_erase(_nd(g), plan), (g,), _erase, (plan,))
    z = g.copy()
    plan.put(z, 0)
    return z


def _take_along(x, ax, i):
    """x[..., i, ...] along axis ax, with a row of positions for every row of x."""
    i = _along(x, ax, i)
    if any_(n != m for k, (n, m) in enumerate(zip(i.shape, x.shape)) if k != ax): x = x[tuple(_ALL if k == ax else slice(0, n) for k, n in enumerate(i.shape))]
    (a, back), (j, _), code = _last(x, ax), _last(i, ax), _CODES[x.dtype]
    m = j.shape[-1]
    out = _C.buf(code, j.size)
    if j.size: _C.index_rows(a._codes(), j._get_buf(), out, _STORED[code], j.size // m, a.shape[-1], m, 0)
    return back(NDArray(out, j.shape, None, x.dtype))


def _put_along(z, ax, i, y, mode):
    """Writes y (mode 1) or adds it (2) to z[..., i, ...] along axis ax, in place."""
    if mode == 2 and z.dtype in _HALF:
        w = z.astype(_F32); _put_along(w, ax, i, y.astype(_F32), 2); z[...] = w
        return
    i = _along(z, ax, i)
    if not i.size: return
    y = _C.cast(y[tuple(slice(0, n) for n in i.shape)] if y.shape != i.shape else y, z.dtype)
    if any_(n != m for k, (n, m) in enumerate(zip(i.shape, z.shape)) if k != ax): z = z[tuple(_ALL if k == ax else slice(0, n) for k, n in enumerate(i.shape))]
    a, j, v = (_last(t, ax)[0] for t in (z, i, y))
    m, code = j.shape[-1], _STORED[_CODES[z.dtype]]
    Plan._into(a, lambda buf: _C.index_rows(buf, j._get_buf(), v._codes(), code, j.size // m, a.shape[-1], m, mode))


def _along(x, ax, i):
    if i.ndim != x.ndim: raise ValueError(f"the index has {i.ndim} dimensions, the tensor {x.ndim}")
    if i.dtype.kind not in 'iu': raise TypeError("an index must hold integers")
    if any_(n > m for k, (n, m) in enumerate(zip(i.shape, x.shape)) if k != ax): raise ValueError(f"an index of shape {i.shape} does not fit a tensor of shape {x.shape} along dimension {ax}")
    return i.astype(_I64, copy=False)


def _gather(x, shape, ax, i):
    return _take_along(x, ax, _nd(i)) if type(x) is NDArray else record(_take_along(_nd(x), ax, _nd(i)), (x,), _ungather, (shape, ax, i))


def _ungather(g, shape, ax, i):
    """Zeros with g added at the positions _gather takes: its gradient, as _gather is of this."""
    if type(g) is not NDArray: return record(_ungather(_nd(g), shape, ax, i), (g,), _gather, (shape, ax, i))
    z = _O.zeros(shape, g.dtype)
    _put_along(z, ax, _nd(i), g, 2)
    return z


any_, all_ = _b.any, _b.all


# ── arithmetic ─────────────────────────────────────────────────────────────────────────────────────

def _r_add(r, x, y, a, b, gx, gy): return record(r, (x, y), _v_twice) if gx and gy else record(r, (x if gx else y,), _v_same)
def _r_sub(r, x, y, a, b, gx, gy): return record(r, (x, y), _v_sub) if gx and gy else record(r, (x,), _v_same) if gx else record(r, (y,), _u._v_neg)
def _v_sub(g): return g, -g


def _r_mul(r, x, y, a, b, gx, gy):
    return record(r, (x, y), _v_mul, (a, b)) if gx and gy else record(r, (x,), _v_times, (b,)) if gx else record(r, (y,), _v_times, (a,))


def _v_mul(g, a, b): return g * b, g * a
def _v_times(g, b): return g * b


def _r_div(r, x, y, a, b, gx, gy):
    return record(r, (x, y), _v_div, (b, r)) if gx and gy else record(r, (x,), _v_over, (b,)) if gx else record(r, (y,), _v_under, (b, r))


def _v_div(g, b, o):
    q = g / b
    return q, -(q * o)


def _v_over(g, b): return g / b
def _v_under(g, b, o): return -(g / b * o)


def _r_pow(r, x, y, a, b, gx, gy):
    if gx and not gy: return record(r, (x,), _u._v_unary, (a, 'pow', float(b), 0.0)) if isinstance(b, (int, float)) else record(r, (x,), _v_base, (a, b))
    return record(r, (x, y), _v_pow, (a, b, r)) if gx else record(r, (y,), _v_exponent, (a, b, r))


def _v_base(g, a, b): return _choose(b == 0, 0.0, g * b * a ** (b - 1))


def _v_exponent(g, a, b, o):
    if not isinstance(a, (int, float)): return _choose((a == 0) & (b >= 0), 0.0, g * o * _f('log', a))
    d = g * o * (math.log(a) if a > 0 else -math.inf if a == 0 else math.nan)
    return d if a else _choose(b >= 0, 0.0, d)


def _v_pow(g, a, b, o): return _v_base(g, a, b), _v_exponent(g, a, b, o)


def _both(vjp):
    """The rule of an operation whose gradient needs both operands."""
    def one(g, a, b, o, k): return vjp(g, a, b, o)[k]
    def rule(r, x, y, a, b, gx, gy):
        return record(r, (x, y), vjp, (a, b, r)) if gx and gy else record(r, (x if gx else y,), one, (a, b, r, 0 if gx else 1))
    return rule


def _v_mod(g, a, b, o): return g, -(g * _f('floor', a / b))
def _v_fmod(g, a, b, o): return g, -(g * _f('trunc', a / b))


def _v_max(g, a, b, o):
    h = _choose(a == b, g * 0.5, g)                            # equal elements share the gradient
    return _choose(a < b, 0.0, h), _choose(b < a, 0.0, h)


def _v_min(g, a, b, o):
    h = _choose(a == b, g * 0.5, g)
    return _choose(a > b, 0.0, h), _choose(b > a, 0.0, h)


def _v_atan2(g, a, b, o):
    s = g / (a * a + b * b)
    return s * b, -(s * a)


def _v_hypot(g, a, b, o):
    q = g / o
    return q * a, q * b


_RULES = {_A.ADD: _r_add, _A.SUB: _r_sub, _A.MUL: _r_mul, _A.DIV: _r_div, _A.POW: _r_pow, _A.MOD: _both(_v_mod), _A.FMOD: _both(_v_fmod), _A.MAX: _both(_v_max),
          _A.MIN: _both(_v_min), _A.ATAN2: _both(_v_atan2), _A.HYPOT: _both(_v_hypot)}


def _operand(v):
    """The array or number of an operand; None for what is neither."""
    if isinstance(v, Tensor): return v._data
    return v if isinstance(v, (NDArray, int, float, ComplexNDArray, complex)) or hasattr(v, '_ensure_cpu') else _A.operand(v)


def arith(op, x, y):
    """x op y with a tensor among the operands; op is a code of vectorphile._core.arith. The C core comes here when a gradient is
    needed or an operand is not a plain array."""
    a, b = _operand(x), _operand(y)
    if a is None or b is None: return NotImplemented
    gx, gy = isinstance(x, Tensor) and x.requires_grad, isinstance(y, Tensor) and y.requires_grad
    if not (isinstance(a, (NDArray, int, float)) and isinstance(b, (NDArray, int, float))): return _arith_elsewhere(op, x, y, a, b, gx, gy)
    r = _bin(op, a, b)
    if (gx or gy) and r is not NotImplemented and grad_mode():
        rule = _RULES.get(op)
        if rule is not None: return rule(r, x, y, a, b, gx, gy)
    return r if r is NotImplemented else wrap(r, (x if isinstance(x, Tensor) else y).device)


_PYTHON = {_A.ADD: operator.add, _A.SUB: operator.sub, _A.MUL: operator.mul, _A.DIV: operator.truediv, _A.EQ: operator.eq, _A.NE: operator.ne}


def _arith_elsewhere(op, x, y, a, b, gx, gy):
    """Arithmetic with complex numbers, or with arrays in the memory of a device."""
    f, rule = _PYTHON.get(op), _RULES.get(op)
    if isinstance(a, (ComplexNDArray, complex)) or isinstance(b, (ComplexNDArray, complex)):
        a, b = (v._ensure_cpu() if hasattr(v, '_ensure_cpu') else v for v in (a, b))
        if op == _A.POW: return _complex_pow(x, y)
        if f is None: raise TypeError("this operation is not defined for complex numbers")
        if isinstance(a, NDArray) and isinstance(b, complex) or isinstance(a, complex) and isinstance(b, NDArray):
            a, b = (ComplexNDArray.from_real(v) if isinstance(v, NDArray) else v for v in (a, b))
        r = f(a, b)
        if op in (_A.MUL, _A.DIV) and (gx or gy): rule = _rc_mul if op == _A.MUL else _rc_div
    elif f is not None and op < _A.EQ and all_(hasattr(v, '_ensure_cpu') or isinstance(v, (int, float)) for v in (a, b)): r = f(a, b)
    else:
        a, b = (v._ensure_cpu() if hasattr(v, '_ensure_cpu') else v for v in (a, b))
        r = _bin(op, a, b)
        if not (gx or gy) or rule is None: return record(r, tuple(t for t in (x, y) if isinstance(t, Tensor)), None)
    if r is NotImplemented: return r
    return rule(r, x, y, a, b, gx, gy) if (gx or gy) and rule is not None and grad_mode() else wrap(r, (x if isinstance(x, Tensor) else y).device)


def _cc(v): return v.conjugate() if isinstance(v, complex) else v if isinstance(v, (int, float)) else _conj(v)
def _rc_mul(r, x, y, a, b, gx, gy): return record(r, (x, y), _vc_mul, (a, b)) if gx and gy else record(r, (x if gx else y,), _vc_times, (b if gx else a,))
def _vc_mul(g, a, b): return g * _cc(b), g * _cc(a)
def _vc_times(g, b): return g * _cc(b)
def _rc_div(r, x, y, a, b, gx, gy): return record(r, (x,), _vc_over, (b,)) if not gy else record(r, (x, y), _vc_div, (b, r)) if gx else record(r, (y,), _vc_under, (b, r))
def _vc_over(g, b): return g / _cc(b)
def _vc_div(g, b, o): q = g / _cc(b); return q, -(q * _cc(o))
def _vc_under(g, b, o): return _vc_div(g, b, o)[1]


def _complex_pow(x, y):
    if isinstance(y, int) and 0 <= y <= 64:
        r = None
        while True:
            if y & 1: r = x if r is None else r * x
            y >>= 1
            if not y: return r if r is not None else x * 0.0 + 1.0
            x = x * x
    return exp(_t(x).log() * y if isinstance(x, Tensor) else y * _complex_log(x))


def _complex_log(z): return complex(math.log(_b.abs(z)), math.atan2(z.imag, z.real))


def _two(op, name, doc):
    def f(input, other):
        if not isinstance(input, Tensor) and not isinstance(other, Tensor): input = _t(input)
        r = arith(op, input, other)
        if r is NotImplemented: raise TypeError(f"{name}: tensors or numbers are needed")
        return r
    f.__name__ = f.__qualname__ = name; f.__doc__ = doc
    return f


maximum = _two(_A.MAX, 'maximum', "The larger of two elements; NaN if one of them is.")
minimum = _two(_A.MIN, 'minimum', "The smaller of two elements; NaN if one of them is.")
fmod = _two(_A.FMOD, 'fmod', "The remainder of a division, with the sign of the first operand.")
remainder = _two(_A.MOD, 'remainder', "The remainder of a division, with the sign of the second operand (Python's %).")
atan2 = _two(_A.ATAN2, 'atan2', "The angle of the point (other, input).")
hypot = _two(_A.HYPOT, 'hypot', "sqrt(input ** 2 + other ** 2)")
eq, ne, lt, le, gt, ge = (_two(getattr(_A, n.upper()), n, f"input {o} other, element by element") for n, o in zip('eq ne lt le gt ge'.split(), '== != < <= > >='.split()))
floor_divide = _two(_A.FDIV, 'floor_divide', "The quotient rounded down.")
bitwise_and, bitwise_or, bitwise_xor = _two(_A.AND, 'bitwise_and', "input & other"), _two(_A.OR, 'bitwise_or', "input | other"), _two(_A.XOR, 'bitwise_xor', "input ^ other")


def _truth(x): d = _nd(x); return d if d.dtype is _BOOL else d != 0
def logical_and(input, other): return wrap(_truth(input) & _truth(other))
def logical_or(input, other): return wrap(_truth(input) | _truth(other))
def logical_xor(input, other): return wrap(_truth(input) ^ _truth(other))
def logical_not(input): return wrap(~_truth(input))


def add(input, other, alpha=1): return _t(input) + (other if alpha == 1 else other * alpha)
def sub(input, other, alpha=1): return _t(input) - (other if alpha == 1 else other * alpha)
def mul(input, other): return _t(input) * other


def div(input, other, rounding_mode=None):
    if rounding_mode is None: return _t(input) / other
    if rounding_mode not in ('floor', 'trunc'): raise ValueError("rounding_mode must be None, 'floor' or 'trunc'")
    return _t(input) // other if rounding_mode == 'floor' else trunc(_t(input) / other)


def fmax(input, other): return where(isnan(input), other, where(isnan(other), input, maximum(input, other)))
def fmin(input, other): return where(isnan(input), other, where(isnan(other), input, minimum(input, other)))


def pow(input, exponent):
    if not isinstance(input, Tensor) and not isinstance(exponent, Tensor): input = _t(input)
    return input ** exponent


def lerp(input, end, weight):
    """input + weight * (end - input), exact at both ends"""
    if isinstance(weight, (int, float)): return input + (end - input) * weight if _b.abs(weight) < 0.5 else end - (end - input) * (1.0 - weight)
    return where(weight.abs() < 0.5, input + (end - input) * weight, end - (end - input) * (1.0 - weight))


def addcmul(input, tensor1, tensor2, value=1): return input + (tensor1 * tensor2 if value == 1 else tensor1 * tensor2 * value)
def addcdiv(input, tensor1, tensor2, value=1): return input + (tensor1 / tensor2 if value == 1 else tensor1 / tensor2 * value)
def frac(input): return input - trunc(input)


def round(input, decimals=0):
    if not decimals: return _u.apply(input, 'round')
    s = 10.0 ** _b.abs(decimals)
    return _u.apply(input * s, 'round') / s if decimals > 0 else _u.apply(input / s, 'round') * s


def clamp(input, min=None, max=None):
    """Elements below min become min, those above max become max."""
    if min is None and max is None: raise ValueError("clamp: min or max is needed")
    d = input._data
    if (min is None or isinstance(min, (int, float))) and (max is None or isinstance(max, (int, float))):
        if d.dtype.is_floating_point: return _u.apply(input, 'clamp', -math.inf if min is None else float(min), math.inf if max is None else float(max))
        return record(_nd(input).clip(min, max), (input,), None)
    if min is not None: input = where(input < min, min, input)
    return input if max is None else where(input > max, max, input)


def nan_to_num(input, nan=0.0, posinf=None, neginf=None):
    d = _nd(input)
    return record(_O.nan_to_num(d, nan, posinf, neginf), (input,), _v_finite, (d,))


def _v_finite(g, d): return _choose(_f('abs', d) < math.inf, g, 0.0)


def logaddexp(input, other):
    """log(exp(input) + exp(other))"""
    a, b = _nd(input), _nd(other)
    r = _C.where(a == b, a + math.log(2.0), _bin(_A.MAX, a, b) + _O.log1p(_O.exp(-_O.abs(a - b))))
    return record(r, (_t(input), _t(other)), _v_logaddexp, (a, b, r))


def _v_logaddexp(g, a, b, o): return g * _f('exp', a - o), g * _f('exp', b - o)
def logaddexp2(input, other): return logaddexp(input * math.log(2.0), other * math.log(2.0)) / math.log(2.0)


# ── functions of one variable ──────────────────────────────────────────────────────────────────────

def _unary_code(code, x):
    """The operators - and abs(), which the C core names by function id."""
    return abs(x) if code == _u._FN['abs'] else neg(x)


def _one(kernel, name):
    def f(input): return _u.apply(input, kernel)
    f.__name__ = f.__qualname__ = name; f.__doc__ = f"{name} of every element"
    return f


UNARY = dict(exp='exp', exp2='exp2', expm1='expm1', log='log', log2='log2', log10='log10', log1p='log1p', sqrt='sqrt', rsqrt='rsqrt', cbrt='cbrt', square='square', reciprocal='recip', sin='sin',
             cos='cos', tan='tan', asin='asin', acos='acos', atan='atan', arcsin='asin', arccos='acos', arctan='atan', sinh='sinh', cosh='cosh', tanh='tanh', asinh='asinh', acosh='acosh',
             atanh='atanh', arcsinh='asinh', arccosh='acosh', arctanh='atanh', erf='erf', erfc='erfc', sign='sign', floor='floor', ceil='ceil', trunc='trunc', fix='trunc', abs='abs', absolute='abs',
             neg='neg', negative='neg', relu='relu', sigmoid='sigmoid', silu='silu', swish='silu', mish='mish', selu='selu', hardswish='hardswish', hardsigmoid='hardsigmoid', softsign='softsign',
             logsigmoid='logsigmoid')
for _name, _kernel in UNARY.items(): globals()[_name] = _one(_kernel, _name)


def _complex_or(real, name, of_complex):
    """A function of real numbers from the core, of complex ones from Python."""
    def f(input): return of_complex(input) if isinstance(getattr(input, '_data', None), ComplexNDArray) else real(input)
    f.__name__ = f.__qualname__ = name; f.__doc__ = real.__doc__
    return f


def _exp_complex(x): r = x._data.exp(); return record(r, (x,), _vc_times, (r,))
def _abs_complex(x): d = x._data; r = d.abs(); return record(r, (x,), _v_abs_complex, (d, r))
def _v_abs_complex(g, z, r): return z * _choose(r == 0, 0.0, g / r)
def _neg_complex(x): return record(-x._data, (x,), _u._v_neg)
exp, abs, neg = _complex_or(exp, 'exp', _exp_complex), _complex_or(abs, 'abs', _abs_complex), _complex_or(neg, 'neg', _neg_complex)
absolute, negative = abs, neg
log = _complex_or(log, 'log', lambda x: complex_(log(abs(x)), angle(x)))
sqrt = _complex_or(sqrt, 'sqrt', lambda x: polar(sqrt(abs(x)), angle(x) * 0.5))


def gelu(input, approximate='none'):
    if approximate not in ('none', 'tanh'): raise ValueError("approximate must be 'none' or 'tanh'")
    return _u.apply(input, 'gelu_tanh' if approximate == 'tanh' else 'gelu')


def softmax(input, dim=-1, dtype=None): return _u.softmax(input if dtype is None else cast(input, dtype), dim)
def log_softmax(input, dim=-1, dtype=None): return _u.softmax(input if dtype is None else cast(input, dtype), dim, True)
def deg2rad(input): return input * (math.pi / 180.0)
def rad2deg(input): return input * (180.0 / math.pi)
def logit(input, eps=None): x = input if eps is None else clamp(input, eps, 1.0 - eps); return log(x / (1.0 - x))


def sinc(input):
    """sin(pi x) / (pi x), 1 at 0"""
    x = input * math.pi
    zero = x == 0
    return where(zero, 1.0, sin(x) / where(zero, 1.0, x))


def _test(f, name):
    def g(input): return wrap(f(_nd(input)), input.device if isinstance(input, Tensor) else 'cpu')
    g.__name__ = g.__qualname__ = name; g.__doc__ = f"Where elements are {name[2:]}"
    return g


isnan, isinf, isfinite = _test(_O.isnan, 'isnan'), _test(_O.isinf, 'isinf'), _test(_O.isfinite, 'isfinite')
isposinf, isneginf = _test(lambda d: d == math.inf, 'isposinf'), _test(lambda d: d == -math.inf, 'isneginf')
signbit = _test(lambda d: (d < 0) | ((d == 0) & (_O.reciprocal(d) < 0)) if d.dtype.is_floating_point else d < 0, 'signbit')
def isreal(input): return wrap(input._data.imag == 0 if isinstance(input._data, ComplexNDArray) else _O.ones(input.shape, _BOOL))
def isclose(input, other, rtol=1e-5, atol=1e-8, equal_nan=False):
    a, b = _nd(input), _nd(other)
    r = (a == b) | ((_O.abs(a - b) <= atol + rtol * _O.abs(b)) & _O.isfinite(b))
    return wrap(r | (_O.isnan(a) & _O.isnan(b)) if equal_nan else r)
def allclose(input, other, rtol=1e-5, atol=1e-8, equal_nan=False): return _b.bool(isclose(input, other, rtol, atol, equal_nan)._data.all())
def equal(input, other): return input.shape == other.shape and _b.bool((_nd(input) == _nd(other)).all())


# ── complex numbers ────────────────────────────────────────────────────────────────────────────────

def _c(re, im):
    """A complex array or tensor from its parts; None stands for zeros."""
    if isinstance(re, Tensor) or isinstance(im, Tensor):
        like = re if re is not None else im
        z = wrap(_O.zeros(like.shape, like.dtype))
        return complex_(z if re is None else re, z if im is None else im)
    return ComplexNDArray(re if re is not None else _O.zeros(im.shape, im.dtype), im if im is not None else _O.zeros(re.shape, re.dtype))


def _v_real(g): return _c(g, None)
def _v_imag(g): return _c(None, g)
def _v_complex(g): return g.real, g.imag
def real(input): return record(input._data.real, (input,), _v_real) if isinstance(input._data, ComplexNDArray) else input
def imag(input): return record(input._data.imag, (input,), _v_imag) if isinstance(input._data, ComplexNDArray) else wrap(_O.zeros(input.shape, input.dtype))
def complex_(real, imag): return record(ComplexNDArray(_nd(real), _nd(imag)), (real, imag), _v_complex)
def _v_conj(g): return _conj(g)
def conj(input): return record(input._data.conj(), (input,), _v_conj) if isinstance(input._data, ComplexNDArray) else input


def angle(input):
    d = input._data
    if isinstance(d, ComplexNDArray): return record(d.angle(), (input,), _v_angle, (d,))
    return where(isnan(input), input, where(input < 0, math.pi, 0.0))


def _v_angle(g, z):
    r = z.real * z.real + z.imag * z.imag
    q = _choose(r == 0, 0.0, g / r)
    return _c(-(q * z.imag), q * z.real)


def polar(abs, angle): return complex_(abs * cos(angle), abs * sin(angle))
def view_as_real(input): return stack([real(input), imag(input)], -1)
def view_as_complex(input): return complex_(select(input, -1, 0), select(input, -1, 1))
def is_complex(input): return input.dtype.is_complex


# ── reductions ─────────────────────────────────────────────────────────────────────────────────────

def sum(input, dim=None, keepdim=False, *, axis=None, dtype=None):
    if dtype is not None: input = cast(input, dtype)
    d, dim = input._data, _dim(dim, axis)
    if type(d) is not NDArray:
        if isinstance(d, ComplexNDArray): return record(d.sum(dim, keepdim), (input,), _over, (d.shape, dim))
        d = _nd(input)
    return record(_red(_A.SUM, d, dim, keepdim), (input,), _over, (d.shape, dim))


def mean(input, dim=None, keepdim=False, *, axis=None, dtype=None):
    if dtype is not None: input = cast(input, dtype)
    d, dim = input._data, _dim(dim, axis)
    if isinstance(d, ComplexNDArray): return sum(input, dim, keepdim) / (math.prod(d.shape) / math.prod(_kept(d.shape, dim)))
    if type(d) is not NDArray: d = _nd(input)
    r = _red(_A.MEAN, d, dim, keepdim)
    return record(r, (input,), _v_mean, (d.shape, dim, d.size / (r.size or 1)))


def _v_mean(g, shape, dim, n): return _over(g * (1.0 / n) if n else g, shape, dim)


def nansum(input, dim=None, keepdim=False): return sum(where(isnan(input), 0, input), dim, keepdim)
def nanmean(input, dim=None, keepdim=False): return nansum(input, dim, keepdim) / sum(~isnan(input), dim, keepdim)


def _extreme(op, name):
    def f(input, dim=None, keepdim=False, *, axis=None):
        d, dim = _nd(input), _dim(dim, axis)
        r = _red(op, d, dim, keepdim)
        return record(r, (input,), _v_extreme, (d, r, dim))
    f.__name__ = f.__qualname__ = name; f.__doc__ = "The largest elements" if op == _A.AMAX else "The smallest elements"
    return f


def _v_extreme(g, d, r, dim):
    k = _kept(d.shape, dim)
    hit = d == r.reshape(k)                                    # equal elements share the gradient
    return _choose(hit, g.reshape(k) / hit.sum(dim, True), 0.0)


amax, amin = _extreme(_A.AMAX, 'amax'), _extreme(_A.AMIN, 'amin')
def aminmax(input, dim=None, keepdim=False): return amin(input, dim, keepdim), amax(input, dim, keepdim)


def _extreme_at(whole, op, arg, pair, name):
    def f(input, dim=None, keepdim=False, *, axis=None):
        if dim is None: dim = axis
        if dim is None: return whole(input)
        if isinstance(dim, Tensor): return pair(input, dim)
        d = _nd(input)
        ax = _axis(dim, d.ndim)
        if d.ndim == 0: return MaxResult(clone(input), wrap(_O.zeros((), _I64)))
        i, v = _red(arg, d, ax, True), _red(op, d, ax, keepdim)
        return MaxResult(record(v, (input,), _v_at, (d.shape, ax, i)), wrap(i if keepdim else i.reshape(v.shape), input.device))
    f.__name__ = f.__qualname__ = name
    f.__doc__ = f"The {'larg' if op == _A.AMAX else 'small'}est element; with dim (values, indices) along it; with a second tensor the {'larg' if op == _A.AMAX else 'small'}er of two elements."
    return f


def _v_at(g, shape, ax, i): return _ungather(g.reshape(i.shape), shape, ax, i)


max, min = _extreme_at(amax, _A.AMAX, _A.ARGMAX, maximum, 'max'), _extreme_at(amin, _A.AMIN, _A.ARGMIN, minimum, 'min')


def _no_gradient(op, name, doc):
    def f(input, dim=None, keepdim=False, *, axis=None): return wrap(_red(op, _nd(input), _dim(dim, axis), keepdim), input.device)
    f.__name__ = f.__qualname__ = name; f.__doc__ = doc
    return f


argmax, argmin = _no_gradient(_A.ARGMAX, 'argmax', "The position of the largest element."), _no_gradient(_A.ARGMIN, 'argmin', "The position of the smallest element.")
all, any = _no_gradient(_A.ALL, 'all', "Whether all elements are true (not zero)."), _no_gradient(_A.ANY, 'any', "Whether an element is true (not zero).")
def count_nonzero(input, dim=None): return wrap(_red(_A.SUM, _truth(input), _dim(dim), False), input.device)


def prod(input, dim=None, keepdim=False, *, axis=None, dtype=None):
    if dtype is not None: input = cast(input, dtype)
    d, dim = _nd(input), _dim(dim, axis)
    if isinstance(dim, tuple):
        for a in _b.sorted((_axis(a, d.ndim) for a in dim), reverse=True): input = prod(input, a, keepdim)
        return input
    return record(_red(_A.PROD, d, dim, keepdim), (input,), _v_prod, (d, dim))


def _v_prod(g, d, dim):
    if dim is None: return (_others(d.reshape((-1,)), 0) * g).reshape(d.shape)
    return _others(d, _axis(dim, d.ndim)) * g.reshape(_kept(d.shape, dim))


def _others(d, ax):
    """The product of all other elements along an axis: of those before times those after, so zeros do no harm."""
    if 0 in d.shape or not d.shape: return d * 0.0 + 1.0
    lead, one = (_ALL,) * ax, _O.ones(_kept(d.shape, ax), d.dtype)
    before, after = _cumprod(d, ax, False)[lead + (slice(None, -1),)], _cumprod(d, ax, True)[lead + (slice(1, None),)]
    if type(d) is not NDArray: one = wrap(one)
    return _O.concatenate([one, before], ax) * _O.concatenate([after, one], ax) if type(d) is NDArray else cat([one, before], ax) * cat([after, one], ax)


def var(input, dim=None, keepdim=False, unbiased=True, *, axis=None, correction=None):
    d, dim, c = _nd(input), _dim(dim, axis), int(unbiased) if correction is None else correction
    return record(_red(_A.VAR, d, dim, keepdim, c), (input,), _v_var, (d, dim, c))


def _v_var(g, d, dim, c):
    k = _kept(d.shape, dim)
    n = math.prod(d.shape) / (math.prod(k) or 1) - c
    return (d - d.mean(dim, True)) * (g.reshape(k) * (2.0 / n if n else math.nan))


def std(input, dim=None, keepdim=False, unbiased=True, *, axis=None, correction=None):
    d, dim, c = _nd(input), _dim(dim, axis), int(unbiased) if correction is None else correction
    r = _red(_A.STD, d, dim, keepdim, c)
    return record(r, (input,), _v_std, (d, r, dim, c))


def _v_std(g, d, r, dim, c): return _v_var(_choose(r == 0, 0.0, g / (r * 2.0)), d, dim, c)
def var_mean(input, dim=None, unbiased=True, keepdim=False): return var(input, dim, keepdim, unbiased), mean(input, dim, keepdim)
def std_mean(input, dim=None, unbiased=True, keepdim=False): return std(input, dim, keepdim, unbiased), mean(input, dim, keepdim)


def norm(input, p=2, dim=None, keepdim=False, *, axis=None, dtype=None):
    """The p-norm of all elements or of the vectors along dimensions: 2 (or 'fro'), 1, inf, -inf, 0 (count) or any number."""
    dim = _dim(dim, axis)
    if dtype is not None: input = cast(input, dtype)
    if p == 'nuc':
        from vectorphile import linalg
        return linalg.matrix_norm(input, 'nuc', (-2, -1) if dim is None else dim, keepdim)
    p = 2.0 if p is None or p == 'fro' else float(p)
    if isinstance(input._data, ComplexNDArray): input = abs(input)
    if p in (math.inf, -math.inf): return (amax if p > 0 else amin)(abs(input), dim, keepdim)
    d = _nd(input)
    if not d.dtype.is_floating_point: d = d.astype(_F32)
    r = _O._norm_vector(d, p, dim, keepdim)
    return record(r, (input,), _v_norm, (d, r, p, dim))


def _v_norm(g, d, r, p, dim):
    k = _kept(d.shape, dim)
    g, r = g.reshape(k), r.reshape(k)
    if p == 2.0: return d * _choose(r == 0, 0.0, g / r)
    if p == 1.0: return _f('sign', d) * g
    if p == 0.0: return d * 0.0
    t = _f('sign', d) * _f('abs', d) ** (p - 1.0)
    return (_choose(d == 0, 0.0, t) if p < 1.0 else t) * _choose(r == 0, 0.0, g / r ** (p - 1.0))


def logsumexp(input, dim=None, keepdim=False, *, axis=None):
    """log(sum(exp(input))), safe for large numbers"""
    d, dim = _nd(input), _dim(dim, axis)
    if not d.dtype.is_floating_point: d = d.astype(_F32)
    m = _red(_A.AMAX, d, dim, True)
    m = _C.where(_O.isfinite(m), m, 0.0)
    r = _O.log(_red(_A.SUM, _O.exp(d - m), dim, True)) + m
    if not keepdim: r = r.reshape(_dropped(d.shape, dim))
    return record(r, (input,), _v_logsumexp, (d, r, dim))


def _v_logsumexp(g, d, r, dim):
    k = _kept(d.shape, dim)
    return _f('exp', d - r.reshape(k)) * g.reshape(k)


def _dropped(shape, dim):
    if dim is None: return ()
    gone = {_axis(a, len(shape)) for a in (dim if isinstance(dim, tuple) else (dim,))}
    return tuple(n for i, n in enumerate(shape) if i not in gone)


def _at(input, d, ax, i, keepdim):
    """(values, indices) at one position i (with length 1 along the axis) of every row"""
    v = _take_along(d, ax, i)
    out = v if keepdim else v.reshape(_dropped(d.shape, ax))
    return MaxResult(record(out, (input,), _v_at, (d.shape, ax, i)), wrap(i if keepdim else i.reshape(out.shape), input.device))


def _ranked(input, dim, keepdim, rank):
    """The element with a rank in the order of its row; rank(sorted row, its length) gives a number or an array."""
    d = _nd(input)
    if d.ndim == 0: return MaxResult(clone(input), wrap(_O.zeros((), _I64)))
    ax = _axis(dim, d.ndim)
    order = d.argsort(ax)
    k = rank(d, order, ax)
    k = _O.full(_kept(d.shape, ax), k, _I64) if isinstance(k, int) else k
    return _at(input, d, ax, _take_along(order, ax, k), keepdim)


def _middle(d, order, ax):
    n = d.shape[ax]
    if not d.dtype.is_floating_point: return (n - 1) // 2
    last = _take_along(d, ax, order[(_ALL,) * ax + (slice(n - 1, n),)])
    return _C.where(last != last, n - 1, (n - 1) // 2).astype(_I64)                                            # NaN is sorted to the end


def _nan_middle(d, order, ax): return _bin(_A.MAX, _red(_A.SUM, d == d, ax, True) - 1, 0) // 2


def median(input, dim=None, keepdim=False, *, axis=None):
    """The middle element, the lower one of an even number. With dim: (values, indices)."""
    if dim is None: dim = axis
    if dim is not None: return _ranked(input, dim, keepdim, _middle)
    r = _ranked(wrap(_nd(input).reshape(-1)), 0, False, _middle).values._data
    return record(r, (input,), _v_extreme, (_nd(input), r, None))


def nanmedian(input, dim=None, keepdim=False):
    if dim is not None: return _ranked(input, dim, keepdim, _nan_middle)
    r = _ranked(wrap(_nd(input).reshape(-1)), 0, False, _nan_middle).values._data
    return record(r, (input,), _v_extreme, (_nd(input), r, None))


def kthvalue(input, k, dim=-1, keepdim=False):
    """The k-th smallest element of every row, counted from 1: (values, indices)."""
    n = input.shape[dim] if input.ndim else 1
    if not 1 <= k <= n: raise ValueError(f"kthvalue: k={k} is out of range for {n} elements")
    return _ranked(input, dim, keepdim, lambda *_: k - 1)


def mode(input, dim=-1, keepdim=False):
    """The most frequent element of every row, the smallest of several: (values, indices)."""
    d = _nd(input)
    if d.ndim == 0: return MaxResult(clone(input), wrap(_O.zeros((), _I64)))
    ax = _axis(dim, d.ndim); n = d.shape[ax]
    order, _ = _last(d.argsort(ax), ax)
    s = _take_along(_last(d, ax)[0], d.ndim - 1, order)
    new = _O.ones(s.shape, _BOOL)
    new[..., 1:] = s[..., 1:] != s[..., :-1]
    at = _O.arange(n)
    run = at - _O.cummax(_C.where(new, at, 0), -1)             # how many equal elements came before
    i = _take_along(order, d.ndim - 1, _red(_A.ARGMAX, run, -1, True))
    return _at(input, d, ax, i.swapaxes(ax, -1).contiguous(), keepdim)


def quantile(input, q, dim=None, keepdim=False, *, interpolation='linear'):
    """The value below which the share q of the elements lies; for several q they form the first dimension."""
    x = input.reshape((-1,)) if dim is None else input
    ax = 0 if dim is None else _axis(dim, x.ndim)
    n, qs = x.shape[ax], _nd(q).astype(_F64) if isinstance(q, Tensor) else _O.array(q, _F64)
    if not n: raise ValueError("quantile of an empty tensor")
    if qs.size and (qs.min() < 0 or qs.max() > 1): raise ValueError("quantile: q must lie between 0 and 1")
    s = movedim(sort(x, ax).values, ax, 0)
    at = qs.reshape(-1) * (n - 1)
    at = {'lower': _O.floor, 'higher': _O.ceil, 'nearest': _O.rint}.get(interpolation, lambda a: a)(at)
    lo = _O.floor(at); hi = _O.ceil(at)
    w = _C.full(at.shape, 0.5, _F64) * (lo != hi) if interpolation == 'midpoint' else at - lo
    w = wrap(w.astype(x.dtype).reshape((-1,) + (1,) * (s.ndim - 1)))
    r = lerp(s[wrap(lo.astype(_I64))], s[wrap(hi.astype(_I64))], w)
    if x.dtype.is_floating_point: r = where(wrap(_red(_A.ANY, _O.isnan(_nd(x)), ax, False)), math.nan, r)
    if keepdim: r = r.reshape((r.shape[0],) + (_kept(input.shape, dim)))
    return r[0] if qs.ndim == 0 else r


def nanquantile(input, q, dim=None, keepdim=False): 
    if dim is not None: return stack([nanquantile(row, q) for row in movedim(input, dim, -1).reshape((-1, input.shape[dim]))], -1).reshape(tuple(_nd(q).shape) + (_kept(input.shape, dim) if keepdim else _dropped(input.shape, dim)))
    x = input.reshape((-1,))
    return quantile(x[~isnan(x)], q)


# ── running sums ───────────────────────────────────────────────────────────────────────────────────

def _cumsum(x, ax, back):
    """The sum of all elements up to each one, or from each one on; the two are the gradients of each other."""
    return _cumulative(x, ax, 4 if back else 0) if type(x) is NDArray else record(_cumulative(_nd(x), ax, 4 if back else 0), (x,), _cumsum, (ax, not back))


def cumsum(input, dim=0, *, axis=None, dtype=None):
    if dtype is not None: input = cast(input, dtype)
    return _cumsum(input, _axis(dim if axis is None else axis, input.ndim), False) if input.ndim else clone(input)


def _cumprod(x, ax, back):
    if type(x) is NDArray: return _cumulative(x, ax, 5 if back else 1)
    return flip(cumprod(flip(x, ax), ax), ax) if back else cumprod(x, ax)


def cumprod(input, dim=0, *, axis=None, dtype=None):
    if dtype is not None: input = cast(input, dtype)
    if not input.ndim: return clone(input)
    d, ax = _nd(input), _axis(dim if axis is None else axis, input.ndim)
    r = _cumulative(d, ax, 1)
    return record(r, (input,), _v_cumprod, (d, r, ax))


def _v_cumprod(g, x, y, ax):
    zero = x == 0
    if not _b.bool(zero.any()): return _cumsum(g * y, ax, True) / x
    first = zero & (zero.cumsum(ax) == 1)                      # at the first zero of a row: the sum over the products without it
    q = _cumsum(g * y, ax, True) / _choose(zero, 1.0, x)
    return _choose(first, _cumsum(g * _cumprod(_choose(first, 1.0, x), ax, False), ax, True), _choose(zero, 0.0, q))


def _running(op, name):
    def f(input, dim=-1):
        if not input.ndim: return MaxResult(clone(input), wrap(_O.zeros((), _I64)))
        d, ax = _nd(input), _axis(dim, input.ndim)
        v = _cumulative(d, ax, op)
        at = _O.arange(d.shape[ax]).reshape((-1,) + (1,) * (d.ndim - 1 - ax))
        i = _cumulative(_C.where((d == v) | (d != d), at, 0), ax, 2)                                              # the last place where it was reached
        return MaxResult(record(v, (input,), _ungather, (d.shape, ax, i)), wrap(i, input.device))
    f.__name__ = f.__qualname__ = name; f.__doc__ = "(values, indices) of the extreme element so far"
    return f


cummax, cummin = _running(2, 'cummax'), _running(3, 'cummin')


def logcumsumexp(input, dim):
    d, ax = _nd(input), _axis(dim, input.ndim)
    m = _cumulative(d, ax, 2)
    top = _red(_A.AMAX, d, ax, True)
    r = _O.log(_cumulative(_O.exp((d - top).astype(_F64)), ax, 0)) + top
    r = _C.where(_O.isfinite(r), r, m).astype(d.dtype)
    return record(r, (input,), _v_logcumsumexp, (d, r, ax))


def _v_logcumsumexp(g, d, r, ax): return _cumsum(g * _f('exp', -r), ax, True) * _f('exp', d)


def diff(input, n=1, dim=-1, prepend=None, append=None):
    """Differences between neighbours."""
    ax = _axis(dim, input.ndim)
    if prepend is not None or append is not None: input = cat([t for t in (prepend, input, append) if t is not None], ax)
    lead = (_ALL,) * ax
    for _ in range(n):
        a, b = input[lead + (slice(1, None),)], input[lead + (slice(None, -1),)]
        input = a ^ b if input.dtype is _BOOL else a - b
    return input


def gradient(input, spacing=1.0, dim=None, edge_order=1):
    """The derivative along dimensions from differences of neighbours: one tensor, or a list of them for several dimensions.
    spacing is the distance between points, or their coordinates (one per dimension in a list)."""
    dims = list(range(input.ndim)) if dim is None else [dim] if isinstance(dim, int) else list(dim)
    if not input.dtype.is_floating_point: input = cast(input, _F32)
    out = []
    for k, ax in enumerate(dims):
        h = spacing[k] if isinstance(spacing, (list, tuple)) else spacing
        x = movedim(input, ax, -1); n = x.shape[-1]
        if n < edge_order + 1: raise ValueError(f"gradient: dimension {ax} needs at least {edge_order + 1} elements")
        if isinstance(h, (int, float)): p = q = first = last = p1 = q1 = p2 = q2 = float(h)
        else:
            d = _nd(h).astype(x.dtype); d = wrap(d[1:] - d[:-1])
            p, q, first, last = d[:-1], d[1:], d[0], d[-1]
            p1, q1, p2, q2 = (d[0], d[1], d[-2], d[-1]) if n > 2 else (first, first, last, last)
        a, b, c = x[..., :-2], x[..., 1:-1], x[..., 2:]
        mid = (c - a) / (2.0 * p) if isinstance(p, float) else a * (-q / (p * (p + q))) + b * ((q - p) / (p * q)) + c * (p / (q * (p + q)))
        if edge_order == 1: lo, hi = (x[..., 1:2] - x[..., 0:1]) / first, (x[..., -1:] - x[..., -2:-1]) / last
        else:
            lo = x[..., 0:1] * (-(2.0 * p1 + q1) / (p1 * (p1 + q1))) + x[..., 1:2] * ((p1 + q1) / (p1 * q1)) - x[..., 2:3] * (p1 / (q1 * (p1 + q1)))
            hi = x[..., -3:-2] * (q2 / (p2 * (p2 + q2))) - x[..., -2:-1] * ((p2 + q2) / (p2 * q2)) + x[..., -1:] * ((2.0 * q2 + p2) / (q2 * (p2 + q2)))
        out.append(movedim(cat([lo, mid, hi] if n > 2 else [lo, hi], -1), -1, ax))
    return out[0] if len(out) == 1 else out


def trapezoid(y, x=None, dx=1.0, dim=-1):
    ax = _axis(dim, y.ndim); lead = (_ALL,) * ax
    both = y[lead + (slice(1, None),)] + y[lead + (slice(None, -1),)]
    if x is None: return sum(both, ax) * (0.5 * dx)
    h = diff(x, 1, -1 if x.ndim == 1 else ax)
    return sum(both * (h.reshape((-1,) + (1,) * (y.ndim - 1 - ax)) if x.ndim == 1 else h), ax) * 0.5


trapz = trapezoid


# ── sorting and searching ──────────────────────────────────────────────────────────────────────────

def argsort(input, dim=-1, descending=False, stable=False): return wrap(_nd(input).argsort(dim, descending), input.device)


def sort(input, dim=-1, descending=False, stable=False):
    d = _nd(input)
    if d.ndim == 0: return SortResult(clone(input), wrap(_O.zeros((), _I64)))
    ax = _axis(dim, d.ndim)
    i = d.argsort(ax, descending)
    return SortResult(record(_take_along(d, ax, i), (input,), _ungather, (d.shape, ax, i)), wrap(i, input.device))


def topk(input, k, dim=-1, largest=True, sorted=True):
    d = _nd(input)
    if d.ndim == 0: return SortResult(clone(input), wrap(_O.zeros((), _I64)))
    ax = _axis(dim, d.ndim)
    if not 0 <= k <= d.shape[ax]: raise ValueError(f"topk: k={k} is out of range for a dimension of length {d.shape[ax]}")
    i = d.argsort(ax, largest)[(_ALL,) * ax + (slice(0, k),)].copy()
    return SortResult(record(_take_along(d, ax, i), (input,), _ungather, (d.shape, ax, i)), wrap(i, input.device))


def searchsorted(sorted_sequence, input, right=False, side=None, out_int32=False):
    """Where each value belongs in a sorted sequence (or in the row of several with the same number)."""
    if isinstance(right, str): right, side = False, right
    r = _O.searchsorted(_nd(sorted_sequence), _nd(input), 'right' if right or side == 'right' else 'left')
    return wrap(r.astype('int32') if out_int32 else r)


def bucketize(input, boundaries, out_int32=False, right=False): return searchsorted(boundaries, input, right, None, out_int32)


def unique(input, sorted=True, return_inverse=False, return_counts=False, dim=None):
    """The different elements in order; with dim the different slices along it."""
    d = _nd(input)
    if dim is None:
        v, inverse, counts = _O.unique(d)
        inverse = inverse.reshape(d.shape)
    else:
        ax = _axis(dim, d.ndim); n = d.shape[ax]
        rows = d.swapaxes(0, ax).reshape(n, -1) if ax else d.reshape(n, -1)
        order = _O.arange(n)
        for c in range(rows.shape[1] - 1, -1, -1): order = order[rows[order, c].argsort()]                      # stable: the last key first
        s = rows[order]
        new = _O.ones((n,), _BOOL)
        if n > 1: new[1:] = (s[1:] != s[:-1]).any(1)
        first, = _O.nonzero(new)
        inverse = _O.empty((n,), _I64); inverse[order] = new.astype(_I64).cumsum() - 1
        counts = _O.concatenate([first[1:], _O.full((1,), n, _I64)]) - first
        v = _O.moveaxis(_O.moveaxis(d, ax, 0)[order[first]], 0, ax).contiguous()
    out = [wrap(v)] + ([wrap(inverse)] if return_inverse else []) + ([wrap(counts)] if return_counts else [])
    return out[0] if len(out) == 1 else tuple(out)


def unique_consecutive(input, return_inverse=False, return_counts=False, dim=None):
    """Runs of equal elements replaced by one."""
    d = _nd(input)
    x = d.reshape(-1) if dim is None else _O.moveaxis(d, dim, 0)
    n = x.shape[0]
    new = _O.ones((n,), _BOOL)
    if n > 1: new[1:] = x[1:] != x[:-1] if x.ndim == 1 else (x[1:] != x[:-1]).reshape(n - 1, -1).any(1)
    first, = _O.nonzero(new)
    v = x[first] if dim is None else _O.moveaxis(x[first], 0, dim).contiguous()
    out = [wrap(v)]
    if return_inverse: out.append(wrap((new.astype(_I64).cumsum() - 1).reshape(d.shape if dim is None else (n,))))
    if return_counts: out.append(wrap(_O.concatenate([first[1:], _O.full((1,), n, _I64)]) - first))
    return out[0] if len(out) == 1 else tuple(out)


def bincount(input, weights=None, minlength=0): return wrap(_O.bincount(_nd(input), None if weights is None else _nd(weights), minlength))


def histc(input, bins=100, min=0, max=0):
    """How many elements fall into each of `bins` equal parts of [min, max] (of the range of the data when both are 0)."""
    d = _nd(input)
    lo, hi = (float(d.min()), float(d.max())) if min == max and d.size else (float(min), float(max))
    if lo == hi: lo, hi = lo - 1.0, hi + 1.0
    return wrap(_O.histogram(d, bins, (lo, hi))[0].astype(d.dtype if d.dtype.is_floating_point else _F32))


def histogram(input, bins, range=None, weight=None, density=False):
    """(counts, edges of the bins)"""
    count, edges = _O.histogram(_nd(input), bins if isinstance(bins, int) else _nd(bins), range, None if weight is None else _nd(weight))
    count = count.astype(edges.dtype)
    return wrap(count / (count.sum() * (edges[1:] - edges[:-1])) if density else count), wrap(edges)


def nonzero(input, as_tuple=False):
    """The positions of the elements that are not zero: one row for each, or one tensor per dimension."""
    d = _nd(input)
    at = _O.nonzero(d)
    if as_tuple: return tuple(wrap(a) for a in at)
    return wrap(_O.stack(at, 1) if d.ndim else _O.empty((at[0].size, 0), _I64))


def argwhere(input): return nonzero(input)
def isin(elements, test_elements, invert=False):
    a, b = _nd(elements), _O.unique(_nd(test_elements))[0]
    if not b.size: r = _O.zeros(a.shape, _BOOL)
    else:
        i = _O.searchsorted(b, a)
        r = (b[_bin(_A.MIN, i, b.size - 1)] == a) & (i < b.size)
    return wrap(~r if invert else r)


# ── indexing ───────────────────────────────────────────────────────────────────────────────────────

def getitem(input, key):
    d = input._data
    if type(d) is not NDArray:
        if isinstance(d, ComplexNDArray):
            r = _C.region(d.real, key)
            plan = Plan(d.shape, key) if r is None else Region(d.shape, r.shape, key)
            return record(d._parts(lambda a: plan.take(a)), (input,), _spread, (plan,))
        d = _nd(input)
    r = _C.region(d, key)
    if r is not None: return record(r, (input,), _spread, (Region(d.shape, r.shape, key),), True)
    plan = Plan(d.shape, key)
    return record(plan.take(d), (input,), _spread, (plan,))


def _plan(d, key):
    r = _C.region(d, key)
    return Plan(d.shape, key) if r is None else Region(d.shape, r.shape, key)


def _v_put(g, plan): return _erase(g, plan), _pick(g, plan)
def _v_put_value(g, plan): return None, _pick(g, plan)
def _v_put_add(g, plan): return g, _pick(g, plan)


def _put(input, plan, value, add=False):
    """A copy of input with the value written (or added) where the plan picks."""
    d, v = _nd(input), value if isinstance(value, (bool, int, float)) else _nd(value)
    r = d.copy()
    if add: plan.add(r, _C.expand(v.astype(d.dtype, copy=False) if isinstance(v, NDArray) else _O.full((), v, d.dtype), plan.shape))
    else: plan.put(r, v)
    return record(r, (input, value), _v_put_add if add else _v_put, (plan,))


def gather(input, dim, index, *, sparse_grad=False):
    """input[..., index, ...] along dim, with positions for every row."""
    d, i = _nd(input), _nd(index)
    if d.ndim == 0: return gather(input.reshape((1,)), 0, index.reshape((-1,))).reshape(i.shape)
    ax = _axis(dim, d.ndim)
    return record(_take_along(d, ax, i), (input,), _ungather, (d.shape, ax, i))


def take_along_dim(input, indices, dim=None):
    if dim is None: return gather(input.reshape((-1,)), 0, indices.reshape((-1,)))
    ax = _axis(dim, input.ndim)
    shape = broadcast_shapes(input.shape[:ax] + (1,) + input.shape[ax + 1:], indices.shape[:ax] + (1,) + indices.shape[ax + 1:])
    fit = lambda t: expand(t, shape[:ax] + (t.shape[ax],) + shape[ax + 1:])
    return gather(fit(input), ax, fit(indices))


def scatter(input, dim, index, src=None, *, value=None, reduce=None):
    """input with src (a tensor or number) written at index along dim, or combined with it: reduce='add' or 'multiply'."""
    if src is None: src = value
    if reduce == 'add': return scatter_add(input, dim, index, src if isinstance(src, Tensor) else wrap(_O.full(index.shape, src, input.dtype)))
    if reduce == 'multiply': return scatter_reduce(input, dim, index, src if isinstance(src, Tensor) else wrap(_O.full(index.shape, src, input.dtype)), 'prod')
    return _scatter(input, dim, index, src, 1)


def scatter_add(input, dim, index, src): return _scatter(input, dim, index, src, 2)


def _scatter(input, dim, index, src, mode):
    d, i = _nd(input), _nd(index)
    ax = _axis(dim, d.ndim)
    y = _nd(src) if isinstance(src, Tensor) else _C.expand(_O.full((), src, d.dtype), i.shape)
    if any_(n > m for n, m in zip(i.shape, y.shape)): raise ValueError(f"scatter: an index of shape {i.shape} needs a source at least as large, not {y.shape}")
    r = d.copy()
    if d.ndim == 0: _put_along(r.reshape(1), 0, i.reshape(1), y.reshape(1), mode)
    else: _put_along(r, ax, i, y, mode)
    return record(r, (input, src), _v_scatter, (i, y.shape, ax, mode))


def _v_scatter(g, i, shape, ax, mode):
    if not g.shape: return (g, g) if mode == 2 else (g * 0.0, g)
    gy = _gather(g, g.shape, ax, i)
    if tuple(gy.shape) != shape: gy = _spread(gy, Region(shape, gy.shape, tuple(slice(0, n) for n in gy.shape)))
    return g if mode == 2 else _erase_along(g, ax, i), gy


def _erase_along(g, ax, i):
    if type(g) is not NDArray: return record(_erase_along(_nd(g), ax, i), (g,), _erase_along, (ax, i))
    i = _nd(i)
    z = g.copy()
    _put_along(z, ax, i, _O.zeros(i.shape, g.dtype), 1)
    return z


def scatter_reduce(input, dim, index, src, reduce, *, include_self=True):
    """Combines the elements of src that index sends to one place, and the one that is there: 'sum', 'prod', 'mean', 'amax' or 'amin'."""
    ax = _axis(dim, input.ndim)
    if reduce not in ('sum', 'prod', 'mean', 'amax', 'amin'): raise ValueError(f"scatter_reduce: unknown reduction {reduce!r}")
    count = _nd(scatter_add(wrap(_O.zeros(input.shape, _I64)), ax, index, wrap(_O.ones(index.shape, _I64))))
    if reduce in ('sum', 'mean'):
        base = input if include_self else where(wrap(count > 0), 0.0, input)
        r = scatter_add(base, ax, index, src)
        if reduce == 'sum': return r
        n = wrap(_bin(_A.MAX, count + int(include_self), 1))
        return div(r, n) if input.dtype.is_floating_point else div(r, n, 'floor')
    d, i, y = _nd(input), _nd(index), _nd(src)                 # one round per element that goes to the same place
    y = y[tuple(slice(0, n) for n in i.shape)]
    rank = _seen(i, ax)
    f = {'prod': mul, 'amax': maximum, 'amin': minimum}[reduce]
    r, fresh = input, count == 0 if not include_self else None
    for k in range(int(rank.max()) + 1 if rank.size else 0):
        now = rank == k
        spot = _O.zeros((*d.shape[:ax], d.shape[ax] + 1, *d.shape[ax + 1:]), _BOOL)
        spare = _C.where(now, i, d.shape[ax])                  # the others go to an extra row that is cut off
        _put_along(spot, ax, spare, _O.ones(i.shape, _BOOL), 1)
        spot = wrap(spot[(_ALL,) * ax + (slice(0, d.shape[ax]),)].copy())
        pad = cat([r, wrap(_O.zeros(_kept(d.shape, ax), d.dtype))], ax)
        part = scatter(pad, ax, wrap(spare), wrap(y) if src._data is y else src[tuple(slice(0, n) for n in i.shape)])[(_ALL,) * ax + (slice(0, d.shape[ax]),)]
        r = where(spot, part if k == 0 and not include_self else f(r, part), r)
    return r


def _seen(i, ax):
    """How often the same position came up earlier in the row."""
    j, back = _last(i, ax)
    order = j.argsort(-1)
    s = _take_along(j, j.ndim - 1, order)
    new = _O.ones(s.shape, _BOOL); new[..., 1:] = s[..., 1:] != s[..., :-1]
    at = _O.arange(s.shape[-1])
    r = _O.empty(s.shape, _I64)
    _put_along(r, j.ndim - 1, order, (at - _O.cummax(_C.where(new, at, 0), -1)), 1)
    return back(r)


def _slices(input, dim, index):
    """The plan of input[..., index, ...] for a list of positions."""
    i = _nd(index) if isinstance(index, (Tensor, NDArray)) else _O.as_array(list(index)).astype(_I64)
    if i.ndim > 1: raise ValueError("the index must be a vector")
    return Plan(input.shape or (1,), (_ALL,) * _axis(dim, input.ndim) + (i.reshape(-1),))


def index_select(input, dim, index):
    d, plan = _nd(input), _slices(input, dim, index)
    return record(plan.take(d if d.ndim else d.reshape(1)), (input,), _spread, (plan,))


def index_add(input, dim, index, source, alpha=1): return _put(input, _slices(input, dim, index), source if alpha == 1 else source * alpha, True)
def index_copy(input, dim, index, source): return _put(input, _slices(input, dim, index), source)
def index_fill(input, dim, index, value): return _put(input, _slices(input, dim, index), value)


def index_put(input, indices, values, accumulate=False):
    return _put(input, _plan(_nd(input), tuple(indices) if isinstance(indices, (list, tuple)) else indices), values, accumulate)


def take(input, index):
    """Elements of the flattened input, in the shape of index."""
    d, i = _nd(input), _nd(index)
    plan = Plan((d.size,), i)
    return record(plan.take(d.reshape(-1)), (input,), _v_take, (plan, d.shape))


def _v_take(g, plan, shape): return _spread(g, plan).reshape(shape)


def masked_select(input, mask):
    shape = broadcast_shapes(input.shape, mask.shape)
    return getitem(expand(input, shape), expand(mask, shape).contiguous())


def masked_fill(input, mask, value):
    d, m = _nd(input), _truth(mask)
    r = _C.where(m, _nd(value) if isinstance(value, (Tensor, NDArray)) else value, d)
    if r.dtype is not d.dtype: r = r.astype(d.dtype)
    if isinstance(value, Tensor): return record(r, (input, value), _v_choose, (~m,))
    return record(r, (input,), _v_unmasked, (m,))


def _v_unmasked(g, m): return _choose(m, 0.0, g)
def _v_choose(g, c): return _choose(c, g, 0.0), _choose(c, 0.0, g)


def masked_scatter(input, mask, source):
    """The places where the mask holds filled with the elements of source in their order."""
    m = _C.expand(_truth(mask), input.shape).contiguous()
    n = int(m.sum())
    return _put(input, Plan(input.shape, m), source.reshape((-1,))[:n])


def where(condition, input=None, other=None):
    """input where the condition holds, else other. With the condition alone: the positions where it holds."""
    if input is None and other is None: return nonzero(condition, True)
    c = _truth(condition)
    a, b = (v if isinstance(v, (int, float)) else _nd(v) for v in (input, other))
    if isinstance(a, ComplexNDArray) or isinstance(b, ComplexNDArray):
        a, b = _t(input), _t(other)
        return complex_(where(condition, real(a), real(b)), where(condition, imag(a), imag(b)))
    r = _C.where(c, a, b)
    gx, gy = isinstance(input, Tensor), isinstance(other, Tensor)
    if gx and gy: return record(r, (input, other), _v_choose, (c,))
    if gx: return record(r, (input,), _v_masked, (c,))
    return record(r, (other,), _v_unmasked, (c,)) if gy else wrap(r)


def _v_masked(g, c): return _choose(c, g, 0.0)


# ── shapes ─────────────────────────────────────────────────────────────────────────────────────────

def _view(input, f, vjp, *saved):
    d = input._data
    if type(d) is not NDArray and not isinstance(d, ComplexNDArray): d = _nd(input)
    return record(f(d), (input,), vjp, saved, True)


def reshape(input, *shape):
    d = input._data
    if type(d) is not NDArray and not isinstance(d, ComplexNDArray): d = _nd(input)
    return record(d.reshape(*shape), (input,), _v_shape, (d.shape,), True)


def permute(input, *dims):
    if len(dims) == 1 and isinstance(dims[0], (tuple, list)): dims = dims[0]
    nd = input.ndim
    order = [_axis(d, nd) for d in dims]
    if len(order) != nd or len(set(order)) != nd: raise ValueError(f"permute: {tuple(dims)} is no order of {nd} dimensions")
    back = [0] * nd
    for i, a in enumerate(order): back[a] = i
    return _view(input, lambda d: d.transpose(order), _v_permute, back)


def _v_permute(g, back): return g.transpose(back)


def transpose(input, dim0=None, dim1=None):
    """Two dimensions swapped; without them the order of all reversed; a list of dimensions gives a new order."""
    nd = input.ndim
    if dim1 is None: return permute(input, tuple(reversed(range(nd))) if dim0 is None else dim0)
    a, b = _axis(dim0, nd), _axis(dim1, nd)
    if nd == 0: return input
    order = list(range(nd)); order[a], order[b] = order[b], order[a]
    return _view(input, lambda d: d.transpose(order), _v_permute, order)


swapaxes = swapdims = transpose


def t(input):
    if input.ndim > 2: raise ValueError("t() is for tensors with at most 2 dimensions")
    return transpose(input) if input.ndim == 2 else input


def adjoint(input): return conj(transpose(input, -2, -1))
def movedim(input, source, destination): return permute(input, _O.moved(input.ndim, source, destination))
moveaxis = movedim


def squeeze(input, dim=None):
    shape = input.shape
    if dim is None: return reshape(input, tuple(n for n in shape if n != 1))
    gone = {_axis(a, len(shape)) for a in (dim if isinstance(dim, (tuple, list)) else (dim,))}
    return reshape(input, tuple(n for i, n in enumerate(shape) if i not in gone or n != 1))


def unsqueeze(input, dim):
    shape = list(input.shape)
    shape.insert(_axis(dim, len(shape) + 1), 1)
    return reshape(input, tuple(shape))


def flatten(input, start_dim=0, end_dim=-1):
    nd = input.ndim
    if nd == 0: return reshape(input, (1,))
    a, b = _axis(start_dim, nd), _axis(end_dim, nd)
    if a > b: raise ValueError("flatten: start_dim comes after end_dim")
    return input if a == b else reshape(input, (*input.shape[:a], math.prod(input.shape[a:b + 1]), *input.shape[b + 1:]))


def unflatten(input, dim, sizes):
    ax = _axis(dim, input.ndim); sizes = tuple(sizes); n = input.shape[ax]
    if -1 in sizes: sizes = tuple(n // -math.prod(sizes) if s == -1 else s for s in sizes)
    if math.prod(sizes) != n: raise ValueError(f"unflatten: {sizes} does not make up {n} elements")
    return reshape(input, (*input.shape[:ax], *sizes, *input.shape[ax + 1:]))


def ravel(input): return reshape(input, (-1,))


def expand(input, *shape):
    """A view in which dimensions of length 1 are repeated; -1 keeps a size."""
    if len(shape) == 1 and isinstance(shape[0], (tuple, list)): shape = shape[0]
    old = input.shape
    if -1 in shape: shape = tuple(old[i - len(shape) + len(old)] if n == -1 and i >= len(shape) - len(old) else n for i, n in enumerate(shape))
    return _view(input, lambda d: _expand(d, tuple(shape)), _v_same)


def broadcast_to(input, shape): return expand(input, tuple(shape))
def expand_as(input, other): return expand(input, tuple(other.shape))
def broadcast_tensors(*tensors):
    if len(tensors) == 1 and isinstance(tensors[0], (tuple, list)): tensors = tensors[0]
    shape = broadcast_shapes(*(x.shape for x in tensors)) if tensors else ()
    return tuple(expand(x, shape) for x in tensors)


def clone(input): return record(input._data.copy(), (input,), _v_same)
def contiguous(input, memory_format=None): return input if input.is_contiguous() else record(_nd(input).contiguous(), (input,), _v_same)


def cat(tensors, dim=0, *, axis=None):
    xs = [_t(x) for x in tensors]
    if not xs: raise ValueError("cat: at least one tensor is needed")
    ds = [x._data if isinstance(x._data, (NDArray, ComplexNDArray)) else _nd(x) for x in xs]
    r = _O.concatenate(ds, dim if axis is None else axis)
    ax = _axis(dim if axis is None else axis, r.ndim)
    skip = len(ds) > 1 and r.shape != (0,)                     # empty lists in between are allowed
    return record(r, tuple(xs), _v_cat, ([None if skip and d.shape == (0,) else d.shape[ax] for d in ds], ax))


def _v_cat(g, sizes, ax):
    out, at, lead = [], 0, (_ALL,) * ax
    for n in sizes:
        out.append(None if n is None else g[lead + (slice(at, at + n),)])
        at += n or 0
    return tuple(out)


concat = concatenate = cat


def stack(tensors, dim=0, *, axis=None):
    xs = [_t(x) for x in tensors]
    if not xs: raise ValueError("stack: at least one tensor is needed")
    ax = _axis(dim if axis is None else axis, xs[0].ndim + 1)
    if isinstance(xs[0]._data, ComplexNDArray): return cat([unsqueeze(x, ax) for x in xs], ax)
    return record(_O.stack([_nd(x) for x in xs], ax), tuple(xs), _v_stack, (len(xs), ax))


def _v_stack(g, n, ax):
    lead = (_ALL,) * ax
    return tuple(_C.region(g, lead + (i,)) if type(g) is NDArray else g[lead + (i,)] for i in range(n))


def _parts(input, keys):
    """Several views of one tensor, recorded as one operation."""
    d = _nd(input)
    plans = [Region(d.shape, None, k) for k in keys]
    outs = [p.take(d) for p in plans]
    if type(input._data) is not NDArray: return [getitem(input, k) for k in keys]
    return list(record_many(outs, (input,), _v_parts, (plans,), input))


def _v_parts(gs, plans):
    if any_(isinstance(g, Tensor) for g in gs): return functools.reduce(operator.add, (_spread(g, p) for g, p in zip(gs, plans) if g is not None))
    z = _O.zeros(plans[0].source, next(g for g in gs if g is not None).dtype)
    for g, p in zip(gs, plans):
        if g is not None: p.put(z, g)
    return z


def split(input, split_size, dim=0):
    """Views of input cut along dim into pieces of one size (the last may be smaller) or of the given sizes."""
    ax = _axis(dim, input.ndim); n = input.shape[ax]
    if isinstance(split_size, int):
        if split_size <= 0: raise ValueError("split: the size must be positive")
        sizes = [_b.min(split_size, n - i) for i in range(0, n, split_size)] or [0]
    else: sizes = [int(s) for s in split_size]
    if _b.sum(sizes) != n: raise ValueError(f"split: sizes {sizes} do not add up to {n}")
    ends = list(itertools.accumulate(sizes))
    return _parts(input, [(_ALL,) * ax + (slice(e - s, e),) for s, e in zip(sizes, ends)])


def chunk(input, chunks, dim=0): n = input.shape[dim]; return split(input, _b.max(1, -(-n // chunks)), dim)


def tensor_split(input, indices_or_sections, dim=0):
    ax = _axis(dim, input.ndim); n = input.shape[ax]
    if isinstance(indices_or_sections, int):
        q, r = divmod(n, indices_or_sections)
        cuts = list(itertools.accumulate([q + (i < r) for i in range(indices_or_sections)], initial=0))
    else: cuts = [0, *(int(i) for i in indices_or_sections), n]
    return tuple(_parts(input, [(_ALL,) * ax + (slice(a, b),) for a, b in zip(cuts, cuts[1:])]))


def unbind(input, dim=0): ax = _axis(dim, input.ndim); return tuple(_parts(input, [(_ALL,) * ax + (i,) for i in range(input.shape[ax])])) if input.shape[ax] else ()
def select(input, dim, index): return getitem(input, (_ALL,) * _axis(dim, input.ndim) + (int(index),))


def narrow(input, dim, start, length):
    ax = _axis(dim, input.ndim); n = input.shape[ax]; start = int(start)
    if start < 0: start += n
    if not 0 <= start <= start + length <= n: raise IndexError(f"narrow: {start} to {start + length} exceeds a dimension of length {n}")
    return getitem(input, (_ALL,) * ax + (slice(start, start + length),))


def flip(input, *dims):
    if len(dims) == 1: dims = dims[0]
    if isinstance(dims, list): dims = tuple(dims)
    return record(_O.flip(_nd(input), dims), (input,), _v_flip, (dims,))


def _v_flip(g, dims): return _O.flip(g, dims) if type(g) is NDArray else flip(g, dims)
def fliplr(input): return flip(input, (1,))
def flipud(input): return flip(input, (0,))


def roll(input, shifts, dims=None):
    s, a = (tuple(v) if isinstance(v, (tuple, list)) else v for v in (shifts, dims))
    return record(_O.roll(_nd(input), s, a), (input,), _v_roll, (tuple(-i for i in s) if isinstance(s, tuple) else -s, a))


def _v_roll(g, s, a): return _O.roll(g, s, a) if type(g) is NDArray else roll(g, s, a)


def rot90(input, k=1, dims=(0, 1)):
    a, b = (_axis(d, input.ndim) for d in dims); k %= 4
    return input if k == 0 else flip(flip(input, a), b) if k == 2 else transpose(flip(input, b) if k == 1 else flip(input, a), a, b)


def tile(input, *dims):
    if len(dims) == 1 and isinstance(dims[0], (tuple, list)): dims = dims[0]
    nd = _b.max(len(dims), input.ndim)
    reps, shape = (1,) * (nd - len(dims)) + tuple(dims), (1,) * (nd - input.ndim) + tuple(input.shape)
    if all_(r == 1 for r in reps): return clone(reshape(input, shape))
    x = expand(reshape(input, tuple(v for n in shape for v in (1, n))), tuple(v for r, n in zip(reps, shape) for v in (r, n)))
    return contiguous(reshape(x, tuple(r * n for r, n in zip(reps, shape))))     # a copy, as torch's repeat and tile give


def repeat(input, *repeats):
    """input repeated along its dimensions, like tile."""
    if len(repeats) == 1 and isinstance(repeats[0], (tuple, list)): repeats = tuple(repeats[0])
    if len(repeats) < input.ndim: raise ValueError("repeat: one number per dimension is needed")
    return tile(input, *repeats)


def repeat_interleave(input, repeats, dim=None):
    """Every element (or slice along dim) repeated."""
    if dim is None: input = reshape(input, (-1,)); dim = 0
    n = input.shape[dim]
    return index_select(input, dim, _O.arange(n).repeat(repeats if isinstance(repeats, int) else _nd(repeats).reshape(-1)))


def _tri(upper):
    def f(input, diagonal=0): return record(half(_nd(input), diagonal), (input,), _v_tri, (diagonal,))
    def _v_tri(g, k): return half(g, k) if type(g) is NDArray else f(g, k)
    half = _O.triu if upper else _O.tril
    f.__name__ = f.__qualname__ = 'triu' if upper else 'tril'
    f.__doc__ = f"The part {'above' if upper else 'below'} a diagonal (and on it), zeros elsewhere"
    return f


tril, triu = _tri(False), _tri(True)
def tril_indices(row, col, offset=0): return stack(nonzero(wrap(_O.triangle(row, col, offset)), True))
def triu_indices(row, col, offset=0): return stack(nonzero(wrap(~_O.triangle(row, col, offset - 1)), True))


def diagonal(input, offset=0, dim1=0, dim2=1):
    """The elements [i, i + offset] of two dimensions, as the last dimension."""
    shape = tuple(input.shape)
    return _view(input, lambda d: d.diagonal(offset, dim1, dim2), _undiagonal, shape, offset, dim1, dim2)


def _undiagonal(g, shape, offset, a, b):
    """Zeros with g on the diagonal: the gradient of diagonal."""
    if type(g) is not NDArray: return record(_undiagonal(_nd(g), shape, offset, a, b), (g,), _v_undiagonal, (offset, a, b))
    z = _O.zeros(shape, g.dtype)
    z.diagonal(offset, a, b)[...] = g
    return z


def _v_undiagonal(g, offset, a, b): return g.diagonal(offset, a, b)


def diag_embed(input, offset=0, dim1=-2, dim2=-1):
    """Matrices with the last dimension of input on a diagonal."""
    nd, n = input.ndim + 1, input.shape[-1] + _b.abs(offset)
    a, b = _axis(dim1, nd), _axis(dim2, nd)
    shape = list(input.shape[:-1])
    for i in _b.sorted((a, b)): shape.insert(i, n)
    return record(_undiagonal(_nd(input), tuple(shape), offset, a, b), (input,), _v_undiagonal, (offset, a, b))


def diag(input, diagonal=0):
    """The diagonal of a matrix, or a matrix with a vector on its diagonal."""
    if input.ndim not in (1, 2): raise ValueError("diag: a vector or a matrix is needed")
    return clone(globals()['diagonal'](input, diagonal)) if input.ndim == 2 else diag_embed(input, diagonal)


def diagflat(input, offset=0): return diag_embed(reshape(input, (-1,)), offset)
def trace(input): return sum(diagonal(input))


def as_strided(input, size, stride, storage_offset=0):
    """The elements of the memory of input at the given steps."""
    d = _nd(input).contiguous()
    plan = Strided(d.shape, tuple(size), tuple(stride), storage_offset)
    return record(plan.take(d), (input,), _spread, (plan,), True)


def unfold(input, dimension, size, step):
    """All slices of `size` elements along a dimension, `step` apart, as a new last dimension."""
    d = _nd(input).contiguous()
    ax = _axis(dimension, d.ndim)
    if not 0 < size <= d.shape[ax] or step <= 0: raise ValueError(f"unfold: windows of {size} elements do not fit a dimension of length {d.shape[ax]}")
    steps = [1] * d.ndim
    for i in range(d.ndim - 2, -1, -1): steps[i] = steps[i + 1] * d.shape[i + 1]
    shape = (*d.shape[:ax], (d.shape[ax] - size) // step + 1, *d.shape[ax + 1:], size)
    plan = Strided(d.shape, shape, (*steps[:ax], steps[ax] * step, *steps[ax + 1:], steps[ax]), 0)
    return record(plan.take(d), (input,), _spread, (plan,), True)


def _lift(f):
    def g(*tensors):
        if len(tensors) == 1 and isinstance(tensors[0], (tuple, list)): return tuple(f(_t(x)) for x in tensors[0])
        out = tuple(f(_t(x)) for x in tensors)
        return out[0] if len(out) == 1 else out
    return g


atleast_1d = _lift(lambda x: x if x.ndim else reshape(x, (1,)))
atleast_2d = _lift(lambda x: x if x.ndim > 1 else reshape(x, (1, -1)))
atleast_3d = _lift(lambda x: x if x.ndim > 2 else reshape(x, (*x.shape, 1)) if x.ndim == 2 else reshape(x, (1, -1, 1)))
def _all_lifted(f, xs): return [f(x) for x in xs]
def vstack(tensors): return cat(_all_lifted(atleast_2d, tensors), 0)
def hstack(tensors): xs = _all_lifted(atleast_1d, tensors); return cat(xs, 0 if xs[0].ndim == 1 else 1)
def dstack(tensors): return cat(_all_lifted(atleast_3d, tensors), 2)
def column_stack(tensors): return cat([reshape(x, (-1, 1)) if x.ndim < 2 else x for x in map(_t, tensors)], 1)
row_stack = vstack


def meshgrid(*tensors, indexing='ij'):
    """The coordinates of all points of a grid: one tensor per axis."""
    if len(tensors) == 1 and isinstance(tensors[0], (tuple, list)): tensors = tensors[0]
    if indexing not in ('ij', 'xy'): raise ValueError("indexing must be 'ij' or 'xy'")
    xs = [reshape(_t(x), (-1,)) for x in tensors]
    order = list(range(len(xs)))
    if indexing == 'xy' and len(xs) > 1: order[:2] = [1, 0]
    shape = tuple(xs[i].shape[0] for i in order)
    return tuple(expand(reshape(x, tuple(-1 if o == i else 1 for o in order)), shape) for i, x in enumerate(xs))


def cartesian_prod(*tensors): return tensors[0] if len(tensors) == 1 else stack([reshape(g, (-1,)) for g in meshgrid(*tensors)], 1)


def combinations(input, r=2, with_replacement=False):
    n = input.shape[0]
    rows = list((itertools.combinations_with_replacement if with_replacement else itertools.combinations)(range(n), r))
    return input[wrap(_O.as_array(rows))] if rows else wrap(_O.empty((0, r), input.dtype))


def block_diag(*tensors):
    """A matrix with the given ones along its diagonal."""
    xs = [atleast_2d(x) for x in tensors]
    width, out, at = _b.sum(x.shape[1] for x in xs), [], 0
    dtype = _O.result_type(*(x._data for x in xs))
    for x in xs:
        h, w = x.shape
        out.append(cat([wrap(_O.zeros((h, at), dtype)), x, wrap(_O.zeros((h, width - at - w), dtype))], 1))
        at += w
    return cat(out, 0)


def cast(input, dtype):
    """input in another type"""
    d, dtype = input._data, _resolve_dtype(dtype)
    return input if d.dtype == dtype else record((d if isinstance(d, (NDArray, ComplexNDArray)) else _nd(input)).astype(dtype), (input,), _v_same)


# ── products ───────────────────────────────────────────────────────────────────────────────────────

def _mt(x):
    """The matrices of x transposed."""
    n = x.ndim
    return x.transpose([*range(n - 2), n - 1, n - 2])


def matmul(input, other):
    """The matrix product; vectors and batches of matrices as in NumPy and PyTorch."""
    a, b = _operand(input), _operand(other)
    if a is None or b is None or isinstance(a, (int, float)) or isinstance(b, (int, float)): return NotImplemented
    away = [hasattr(v, '_ensure_cpu') for v in (a, b)]
    if isinstance(a, ComplexNDArray) or isinstance(b, ComplexNDArray):
        r = a @ b if isinstance(a, ComplexNDArray) else ComplexNDArray.from_real(a) @ b
    elif all_(away) and a.ndim == 2 == b.ndim: r = a @ b
    else:
        if any_(away): a, b = _O.as_array(a), _O.as_array(b)
        r = _C.matmul(a, b)
    if _flops.active[0]: _flops.add_matmul(2 * math.prod(r.shape) * (a.shape[-1] if a.ndim else 1))
    gx, gy = isinstance(input, Tensor) and input.requires_grad, isinstance(other, Tensor) and other.requires_grad
    if gx and gy: return record(r, (input, other), _v_matmul, (a, b))
    if gx: return record(r, (input,), _v_matmul_left, (b, a.ndim))
    return record(r, (other,), _v_matmul_right, (a, b.ndim)) if gy else record(r, tuple(x for x in (input, other) if isinstance(x, Tensor)), None)


def _v_matmul_left(g, b, na):
    b = _conj(b)
    if b.ndim == 1: return g * b if na == 1 else g.reshape((*g.shape, 1)) * b
    if na == 1: return (b @ g.reshape((*g.shape, 1))).reshape(tuple(b.shape[:-1]))
    return g @ _mt(b)


def _v_matmul_right(g, a, nb):
    a = _conj(a)
    if a.ndim == 1: return g * a if nb == 1 else a.reshape((-1, 1)) * g.reshape((*g.shape[:-1], 1, g.shape[-1]))
    if nb == 1: return (_mt(a) @ g.reshape((*g.shape, 1))).reshape((*a.shape[:-2], a.shape[-1]))
    if nb == 2 and a.ndim > 2: a, g = a.reshape((-1, a.shape[-1])), g.reshape((-1, g.shape[-1]))                  # one large product instead of many
    return _mt(a) @ g


def _v_matmul(g, a, b): return _v_matmul_left(g, b, a.ndim), _v_matmul_right(g, a, b.ndim)


def mm(input, mat2):
    if input.ndim != 2 or mat2.ndim != 2: raise ValueError("mm: two matrices are needed")
    return input @ mat2


def bmm(input, mat2):
    if input.ndim != 3 or mat2.ndim != 3 or input.shape[0] != mat2.shape[0]: raise ValueError("bmm: two batches of matrices of the same length are needed")
    return input @ mat2


def mv(input, vec):
    if input.ndim != 2 or vec.ndim != 1: raise ValueError("mv: a matrix and a vector are needed")
    return input @ vec


def dot(input, other):
    if input.ndim != 1 or other.ndim != 1 or input.shape != other.shape: raise ValueError("dot: two vectors of the same length are needed")
    return input @ other


def vdot(input, other): return conj(input) @ other
def inner(input, other): return input * other if input.ndim == 0 or other.ndim == 0 else input @ other if other.ndim == 1 else tensordot(input, other, ([-1], [-1]))
def outer(input, vec2): return reshape(input, (-1, 1)) * reshape(vec2, (1, -1))
ger = outer
def _sum_of(input, product, beta, alpha):
    if alpha != 1: product = product * alpha
    return product if beta == 0 else (input if beta == 1 else input * beta) + product
def addmm(input, mat1, mat2, *, beta=1, alpha=1): return _sum_of(input, mm(mat1, mat2), beta, alpha)
def addmv(input, mat, vec, *, beta=1, alpha=1): return _sum_of(input, mv(mat, vec), beta, alpha)
def addr(input, vec1, vec2, beta=1, alpha=1): return _sum_of(input, outer(vec1, vec2), beta, alpha)
def baddbmm(input, batch1, batch2, *, beta=1, alpha=1): return _sum_of(input, bmm(batch1, batch2), beta, alpha)
def addbmm(input, batch1, batch2, *, beta=1, alpha=1): return _sum_of(input, sum(bmm(batch1, batch2), 0), beta, alpha)


def cross(input, other, dim=-1):
    ax = _axis(dim, _b.max(input.ndim, other.ndim))
    a, b = broadcast_tensors(input, other)
    if a.shape[ax] != 3: raise ValueError("cross: the dimension must have length 3")
    return roll(a, -1, ax) * roll(b, -2, ax) - roll(a, -2, ax) * roll(b, -1, ax)


def kron(input, other):
    n = _b.max(input.ndim, other.ndim)
    a, b = (1,) * (n - input.ndim) + tuple(input.shape), (1,) * (n - other.ndim) + tuple(other.shape)
    r = reshape(input, tuple(v for s in a for v in (s, 1))) * reshape(other, tuple(v for s in b for v in (1, s)))
    return reshape(r, tuple(p * q for p, q in zip(a, b)))


def tensordot(a, b, dims=2):
    """The product summed over pairs of dimensions: the last of a with the first of b, or two lists."""
    if isinstance(dims, int): da, db = list(range(a.ndim - dims, a.ndim)), list(range(dims))
    else: da, db = ([_axis(i, x.ndim) for i in ([d] if isinstance(d, int) else d)] for d, x in zip(dims, (a, b)))
    fa, fb = [i for i in range(a.ndim) if i not in da], [i for i in range(b.ndim) if i not in db]
    k = math.prod(a.shape[i] for i in da)
    if [a.shape[i] for i in da] != [b.shape[i] for i in db]: raise ValueError(f"tensordot: dimensions {da} of {tuple(a.shape)} and {db} of {tuple(b.shape)} differ")
    out = tuple(a.shape[i] for i in fa) + tuple(b.shape[i] for i in fb)
    rows, cols = math.prod(a.shape[i] for i in fa), math.prod(b.shape[i] for i in fb)
    return reshape(reshape(permute(a, fa + da), (rows, k)) @ reshape(permute(b, db + fb), (k, cols)), out)


def einsum(equation, *operands):
    """Sums of products named by letters: einsum('ij,jk->ik', a, b) is a @ b."""
    if len(operands) == 1 and isinstance(operands[0], (tuple, list)): operands = operands[0]
    xs = [_t(x) for x in operands]
    if all_(type(x._data) is NDArray for x in xs) and not (grad_mode() and any_(x.requires_grad for x in xs)):
        return wrap(_O.einsum(equation, *(x._data for x in xs)), xs[0].device)
    return _O.einsum(equation, *xs)


# ── distances ──────────────────────────────────────────────────────────────────────────────────────

def cdist(x1, x2, p=2.0, compute_mode=None):
    """The distance between every row of x1 and every row of x2."""
    a, b, p = _nd(x1), _nd(x2), float(p)
    if p != 2.0: return norm(unsqueeze(x1, -2) - unsqueeze(x2, -3), p, -1)
    dtype = _O.result_type(a, b)
    if a.shape[-2] * b.shape[-2] * a.shape[-1] <= 1 << 16: r = _O._norm_vector(a.unsqueeze(-2) - b.unsqueeze(-3), 2, -1, False)
    else:                                                      # |a - b|^2 = |a|^2 + |b|^2 - 2ab, in double precision because of the cancellation
        a2, b2 = a.astype(_F64), b.astype(_F64)
        c = a2.mean(-2, True).mean(tuple(range(a.ndim - 1)), True)
        a2, b2 = a2 - c, b2 - c
        s = (a2 * a2).sum(-1).unsqueeze(-1) + (b2 * b2).sum(-1).unsqueeze(-2) - _C.matmul(a2, _mt(b2)) * 2.0
        r = _O.sqrt(_bin(_A.MAX, s, 0.0)).astype(dtype)
    return record(r, (_t(x1), _t(x2)), _v_cdist, (a, b, r))


def _v_cdist(g, a, b, r):
    w = _choose(r == 0, 0.0, g / r)
    return a * w.sum(-1, True) - w @ b, b * _mt(w).sum(-1, True) - _mt(w) @ a


def cosine_similarity(x1, x2, dim=1, eps=1e-8):
    if _b.max(x1.ndim, x2.ndim) == 1: dim = 0
    n = clamp(norm(x1, 2, dim, True), eps), clamp(norm(x2, 2, dim, True), eps)
    return sum((x1 / n[0]) * (x2 / n[1]), dim)


def pairwise_distance(x1, x2, p=2.0, eps=1e-6, keepdim=False): return norm(x1 - x2 + eps, p, -1, keepdim)


def cov(input, correction=1, fweights=None, aweights=None):
    """The covariance matrix of variables in rows and observations in columns."""
    x = atleast_2d(input)
    if fweights is None and aweights is None:
        c = x - mean(x, 1, True)
        r = c @ transpose(c, 0, 1) / float(x.shape[1] - correction) if x.shape[1] != correction else c @ transpose(c, 0, 1) * math.nan
    else:
        w = _t(1.0 if fweights is None else fweights) * (1.0 if aweights is None else aweights)
        v = sum(w)
        c = x - sum(x * w, 1, True) / v
        f = v - correction if aweights is None else v - correction * sum(w * aweights) / v
        r = (c * w) @ transpose(c, 0, 1) / f
    return squeeze(r) if input.ndim < 2 else r


def corrcoef(input):
    c = cov(input)
    if c.ndim == 0: return c / c
    s = sqrt(diagonal(c))
    return clamp(c / outer(s, s), -1.0, 1.0)


# ── random numbers ─────────────────────────────────────────────────────────────────────────────────

def bernoulli(input, p=None, generator=None):
    """1 with the probability given by each element of input, or by p, else 0."""
    d = _nd(input); dtype = d.dtype if d.dtype.is_floating_point else _F32
    if p is not None and not isinstance(p, Tensor): return wrap(_rng.bernoulli(p, d.shape, dtype), input.device)
    d = d if p is None else _C.expand(_nd(p), d.shape)
    return wrap((_rng.uniform(0.0, 1.0, d.shape, _F64 if d.dtype is _F64 else _F32) < d).astype(dtype), input.device)


def multinomial(input, num_samples, replacement=False, generator=None):
    """Positions drawn with probabilities proportional to the elements of input (of each row)."""
    d = _nd(input)
    if d.ndim not in (1, 2): raise ValueError("multinomial: a vector or matrix of weights is needed")
    w = d.reshape(-1, d.shape[-1]).astype(_F64); rows, n = w.shape
    if w.size and not (w.min() >= 0 and w.max() < math.inf): raise ValueError("multinomial: weights must be finite and not negative")
    if not (w.sum(-1) > 0).all(): raise ValueError("multinomial: a row of weights adds up to 0")
    if replacement:
        c = w.cumsum(-1)
        r = _O.searchsorted(c, _rng.uniform(0.0, 1.0, (rows, num_samples), _F64) * c[:, -1:], 'right')
        r = _bin(_A.MIN, r, n - 1 - _O.flip(w, 1).__gt__(0).argmax(-1, True))                                    # never beyond the last weight above 0
    else:
        if num_samples > (w > 0).sum(-1).min(): raise ValueError(f"multinomial: cannot draw {num_samples} different elements, too few weights are above 0")
        key = _O.log(1.0 - _rng.uniform(0.0, 1.0, w.shape, _F64)) / w                                            # the largest of log(u) / w win
        r = _C.where(w > 0, key, -math.inf).argsort(-1, True)[:, :num_samples].copy()
    return wrap(r if d.ndim == 2 else r.reshape(-1), input.device)


def normal(mean=0.0, std=1.0, size=None, generator=None):
    """Normally distributed numbers; mean and std may be tensors."""
    if size is None: size = broadcast_shapes(*(v.shape for v in (mean, std) if isinstance(v, Tensor)))
    if not isinstance(mean, Tensor) and not isinstance(std, Tensor): return wrap(_rng.normal(mean, std, size))
    return wrap(_rng.normal(0.0, 1.0, size)) * std + mean


# ── changes in place ───────────────────────────────────────────────────────────────────────────────

def _writable(x):
    if type(x._data) is NDArray and _C.folded(x._data): raise RuntimeError("several elements of the tensor written to are one place in memory (it was expanded); clone() it first")
    if grad_mode() and x.requires_grad:
        if x.is_leaf: raise RuntimeError("a leaf tensor that requires a gradient cannot be changed in place; use no_grad() or detach()")
        b = x._base
        if b is not None and b.requires_grad and b.is_leaf: raise RuntimeError("a view of a leaf tensor that requires a gradient cannot be changed in place")


def assign(x, r):
    """Gives x the values of the new tensor r and its place in the graph: how operations in place work."""
    _writable(x)
    a, b = x._data, r._data
    if type(a) is NDArray and type(b) is NDArray:
        if a.shape != b.shape: raise RuntimeError(f"an operation in place cannot change the shape {a.shape} to {b.shape}")
        if b.dtype is not a.dtype:
            if _RANK[b.dtype.kind] > _RANK[a.dtype.kind]: raise RuntimeError(f"a result of type {b.dtype} cannot be stored in a tensor of type {a.dtype}")
            b = b.astype(a.dtype)
        if _C.sole(a) and _C.sole(b): x._data = b              # nobody else sees this memory: no need to copy
        else: a[...] = b
    else: x._data = b if hasattr(a, '_ensure_cpu') or not hasattr(b, '_ensure_cpu') else b._ensure_cpu()
    return _rebind(x, r)


def _rebind(x, r):
    """x holds the values of r now and gets its history too. The base of a view gets a node in which this part has that history."""
    if not grad_mode(): return x
    base = x._base
    if base is None or type(base._data) is not NDArray:
        if r._node is not None: x._node = r._node
        elif x._node is not None: x._node = None; x.requires_grad = False
        return x
    if r.requires_grad or base.requires_grad:
        plan = Strided.of(base._data, x._data)
        base._node = record(base._data, (base, r), _v_put, (plan,))._node
        refresh(x)
    return x


def refresh(x):
    """Gives a view a new node that takes it from its base as the base is now."""
    before = grad_mode(True)
    try:
        base = x._base
        node = record(x._data, (base,), _spread, (Strided.of(base._data, x._data),), base)._node
        x._node = node
        if node is None: x.requires_grad = False
    finally: grad_mode(before)


def _before(x):
    """x with memory of its own if others share it: gradients may need its values after they are overwritten."""
    return clone(x) if grad_mode() and type(x._data) is NDArray and not _C.sole(x._data) else x


def into(op, x, y):
    """x op= y when a gradient is needed or an operand is not a plain array."""
    _writable(x)
    r = arith(op, _before(x), y)
    return r if r is NotImplemented else assign(x, r)


def setitem(x, key, value):
    _writable(x)
    if value is not None and not isinstance(value, (Tensor, int, float, NDArray, ComplexNDArray, complex)) and not hasattr(value, '_ensure_cpu'): value = _O.as_array(value)
    d = x._data
    if type(d) is not NDArray:
        v = _nd(value) if isinstance(value, Tensor) else value
        if isinstance(d, ComplexNDArray):
            if x.requires_grad or isinstance(value, Tensor) and value.requires_grad: raise NotImplementedError("writing to a part of a complex tensor has no gradient")
            d[key] = v; return
        assign(x, _put(x, _plan(_nd(x), key), value))
        return
    plan = _plan(d, key)
    v = value if isinstance(value, (int, float)) else _nd(value)
    if not (grad_mode() and (x.requires_grad or isinstance(value, Tensor) and value.requires_grad)): plan.put(d, v); return
    _C.own(x)
    r = record(x._data, (x, value), _v_put if x.requires_grad else _v_put_value, (plan,), None)
    plan.put(x._data, v)
    _rebind(x, r)


def _in_place(f, name):
    def g(self, *args, **kw):
        _writable(self)
        return assign(self, f(_before(self), *args, **kw))
    g.__name__ = g.__qualname__ = name; g.__doc__ = f"{f.__name__} in place"
    return g


def _fill(self, value):
    """Every element set to a number."""
    _writable(self)
    d = self._data
    if isinstance(value, Tensor): return assign(self, expand(cast(value, self.dtype), self.shape))
    if type(d) is NDArray and not (grad_mode() and self.requires_grad): d[...] = value; return self
    return assign(self, wrap(_O.full(self.shape, value, self.dtype), self.device))


def _copy(self, src, non_blocking=False):
    """The values of src, broadcast and converted."""
    _writable(self)
    src = _t(src)
    if type(self._data) is NDArray and not (grad_mode() and (self.requires_grad or src.requires_grad)): self._data[...] = _nd(src); return self
    return assign(self, expand(cast(src, self.dtype), self.shape))


def _random(draw):
    def f(self, *args, **kw):
        _writable(self)
        dtype = self.dtype if self.dtype.is_floating_point else _F32
        r = draw(tuple(self.shape), dtype, *args, **kw)
        return assign(self, wrap(r if r.dtype is self.dtype else r.astype(self.dtype), self.device))
    return f


def _fill_diagonal(self, fill_value, wrap=False):
    _writable(self)
    d = self._data
    if d.ndim != 2: self[(_O.arange(self.shape[0]),) * d.ndim] = fill_value; return self
    n, m = d.shape
    i = _O.arange(0, _b.min(n * m, n * m if wrap else m * m), m + 1)
    self[(i // m, i % m)] = fill_value
    return self


# ── installation ───────────────────────────────────────────────────────────────────────────────────

METHODS = ('add sub mul div neg maximum minimum fmax fmin fmod remainder atan2 hypot logaddexp logaddexp2 frac round lerp addcmul addcdiv addmm addmv addr baddbmm addbmm nan_to_num clamp eq ne lt le gt ge '
           'floor_divide bitwise_and bitwise_or bitwise_xor logical_and logical_or logical_xor logical_not isnan isinf isfinite isposinf isneginf isreal isclose allclose equal signbit '
           'sum mean nansum nanmean amax amin aminmax max min argmax argmin all any count_nonzero prod var std norm logsumexp median nanmedian quantile nanquantile kthvalue mode cumsum cumprod cummax cummin '
           'logcumsumexp diff gather take_along_dim scatter scatter_add scatter_reduce index_select index_add index_copy index_fill index_put take masked_select masked_fill masked_scatter nonzero argwhere '
           'argsort sort topk unique unique_consecutive bincount histc reshape permute transpose swapaxes swapdims t adjoint movedim moveaxis squeeze unsqueeze flatten unflatten ravel expand expand_as '
           'broadcast_to clone contiguous split chunk tensor_split unbind select narrow flip fliplr flipud roll rot90 tile repeat repeat_interleave tril triu diagonal diag_embed diag diagflat trace unfold '
           'as_strided matmul mm bmm mv dot vdot inner outer ger cross kron tensordot pow gelu softmax log_softmax sinc logit deg2rad rad2deg conj angle cov corrcoef multinomial bernoulli').split()
FUNCTIONS = METHODS + ('where einsum cat concat concatenate stack vstack hstack dstack column_stack row_stack atleast_1d atleast_2d atleast_3d broadcast_tensors meshgrid cartesian_prod combinations block_diag cdist '
                       'cosine_similarity pairwise_distance searchsorted bucketize histogram isin gradient trapezoid trapz tril_indices triu_indices var_mean std_mean real imag polar view_as_real '
                       'view_as_complex is_complex normal').split()
FUNCTIONS = [n for n in FUNCTIONS if n not in ('t', 'contiguous', 'expand', 'expand_as', 'cast')]
_CHANGING = ('add sub mul div neg fmod remainder lerp addcmul addcdiv addmm addmv addr baddbmm addbmm nan_to_num clamp eq ne lt le gt ge floor_divide pow round cumsum cumprod scatter scatter_add scatter_reduce '
             'index_add index_copy index_fill index_put masked_fill masked_scatter tril triu atan2 hypot frac logit bitwise_and bitwise_or bitwise_xor logical_and logical_or logical_not').split()


def _shape(s): return tuple(s[0]) if len(s) == 1 and isinstance(s[0], (tuple, list)) else s


def install(cls, namespace):
    """Puts the operations into the Tensor class and into a namespace for functions."""
    g = globals()
    for n in METHODS: setattr(cls, n, g[n])
    for n in UNARY: setattr(cls, n, g[n]); setattr(cls, n + '_', _in_place(g[n], n + '_'))
    for n in _CHANGING: setattr(cls, n + '_', _in_place(g[n], n + '_'))
    for n in FUNCTIONS: namespace[n] = g[n]
    for n in UNARY: namespace[n] = g[n]
    namespace['sort'] = sort                                   # torch.sort: (values, indices)
    namespace['complex'] = complex_
    cls.clip, cls.clip_ = clamp, cls.clamp_
    cls.where = lambda self, condition, other: where(condition, self, other)
    cls.searchsorted = lambda self, values, right=False, side=None: searchsorted(self, values, right, side)
    cls.bucketize = bucketize
    cls.t_ = lambda self: _become(self, t(self))
    for n in ('squeeze', 'unsqueeze', 'transpose', 'swapaxes', 'swapdims'): setattr(cls, n + '_', _reshaping(g[n]))
    cls.fill_, cls.copy_, cls.fill_diagonal_ = _fill, _copy, _fill_diagonal
    cls.zero_ = lambda self: _fill(self, 0)
    cls.uniform_ = _random(lambda shape, dtype, from_=0.0, to=1.0, **kw: _rng.uniform(kw.get('a', from_), kw.get('b', to), shape, dtype))
    cls.normal_ = _random(lambda shape, dtype, mean=0.0, std=1.0, **kw: _rng.normal(mean, std, shape, dtype))
    cls.bernoulli_ = _random(lambda shape, dtype, p=0.5, **kw: _rng.bernoulli(p, shape, dtype))
    cls.exponential_ = _random(lambda shape, dtype, lambd=1.0, **kw: _O.log(1.0 - _rng.uniform(0.0, 1.0, shape, dtype)) * (-1.0 / lambd))
    cls.random_ = _random(lambda shape, dtype, from_=0, to=None, **kw: _rng.integers(*((0, from_) if to is None and from_ else (from_, to if to is not None else 1 << 24)), shape))
    cls.T = property(lambda self: transpose(self))
    cls.mT = property(lambda self: transpose(self, -2, -1))
    cls.H = cls.mH = property(adjoint)
    cls.real, cls.imag = property(real), property(imag)


def _become(x, r):
    """x turned into the view r of itself."""
    if x._base is None and r._base is x: r._base = None
    node, x._data = r._node, r._data
    if node is not None: x._node = node
    return x


def _reshaping(f): return lambda self, *args: _become(self, f(self, *args))
def _sorted_values(input, dim=-1, descending=False, stable=False): return sort(input, dim, descending).values


from vectorphile.core.tensor import Tensor  # noqa: E402
