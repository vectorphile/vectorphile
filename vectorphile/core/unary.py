"""Elementwise functions of one variable, softmax and prelu, with gradients.

The functions and their derivatives are kernels of the C core, known by name (vectorphile._core.arith.FN). Tensor methods,
vectorphile.nn.functional and the activation layers all call `apply`.
"""
from __future__ import annotations
import math

from vectorphile._core import arith as _A, ops as _O
from vectorphile._core._load import C as _C
from vectorphile._core.dtypes import _DType
from vectorphile._core.ndarray import NDArray, softmax as _softmax
from vectorphile.core.engine import record, wrap

_F32 = _DType('float32')
_FN = _A.FN
_unary, _unary_grad = _C.unary, _C.unary_grad


def forward(x, name, p0=0.0, p1=0.0) -> NDArray:
    """The function `name` of an array."""
    return _unary(_FN[name], x, p0, p1)


def gradient(x, g, name, p0=0.0, p1=0.0) -> NDArray:
    """g times the derivative of the function at x"""
    return _unary_grad(_FN[name], x, g, p0, p1)


def _host(d):
    """The array on the CPU, and the function that puts a result back where it came from (None for the CPU)."""
    if type(d) is NDArray:
        if d._cuda_buf is not None: raise TypeError("move the tensor to the CPU first: this function has no kernel for raw device buffers")
        return d, None
    if hasattr(d, '_ensure_cpu'):
        cls, dev = type(d), d.device
        return d._ensure_cpu(), lambda a: cls.from_nd(a, dev)
    return _O.as_array(d), None


# Derivatives in terms of tensors, for second derivatives. x: the input
_K, _RPI = math.sqrt(2.0 / math.pi), math.sqrt(math.pi)
def _f(name, x, p=0.0, q=0.0): return apply(x, name, p, q)
def _is(c, x): return c.to(x.dtype)
def _dgt(x):
    u = (x + x * x * x * 0.044715) * _K
    t = _f('tanh', u)
    return (t + 1.0) * 0.5 + x * (1.0 - t * t) * (x * x * 0.134145 + 1.0) * (0.5 * _K)
def _dmish(x):
    s = _f('softplus', x, 1.0, 1e9); t = _f('tanh', s)
    return t + x * (1.0 - t * t) * _f('sigmoid', x)


_DERIVATIVE = {
    'relu': lambda x, p, q: _is(x > 0, x), 'abs': lambda x, p, q: _f('sign', x), 'square': lambda x, p, q: x * 2.0, 'recip': lambda x, p, q: -_f('square', _f('recip', x)),
    'sqrt': lambda x, p, q: _f('rsqrt', x) * 0.5, 'rsqrt': lambda x, p, q: _f('pow', x, -1.5) * -0.5, 'cbrt': lambda x, p, q: _f('square', _f('recip', _f('cbrt', x))) / 3.0,
    'exp': lambda x, p, q: _f('exp', x), 'exp2': lambda x, p, q: _f('exp2', x) * math.log(2.0), 'expm1': lambda x, p, q: _f('exp', x), 'log': lambda x, p, q: _f('recip', x),
    'log2': lambda x, p, q: _f('recip', x) / math.log(2.0), 'log10': lambda x, p, q: _f('recip', x) / math.log(10.0), 'log1p': lambda x, p, q: _f('recip', x + 1.0),
    'sin': lambda x, p, q: _f('cos', x), 'cos': lambda x, p, q: -_f('sin', x), 'tan': lambda x, p, q: _f('square', _f('tan', x)) + 1.0,
    'asin': lambda x, p, q: _f('rsqrt', 1.0 - x * x), 'acos': lambda x, p, q: -_f('rsqrt', 1.0 - x * x), 'atan': lambda x, p, q: _f('recip', x * x + 1.0),
    'sinh': lambda x, p, q: _f('cosh', x), 'cosh': lambda x, p, q: _f('sinh', x), 'tanh': lambda x, p, q: 1.0 - _f('square', _f('tanh', x)),
    'asinh': lambda x, p, q: _f('rsqrt', x * x + 1.0), 'acosh': lambda x, p, q: _f('rsqrt', x * x - 1.0), 'atanh': lambda x, p, q: _f('recip', 1.0 - x * x),
    'erf': lambda x, p, q: _f('exp', -x * x) * (2.0 / _RPI), 'erfc': lambda x, p, q: _f('exp', -x * x) * (-2.0 / _RPI),
    'sigmoid': lambda x, p, q: _f('sigmoid', x) * _f('sigmoid', -x), 'sigmoid_y': lambda y, p, q: 1.0 - y * 2.0, 'tanh_y': lambda y, p, q: y * -2.0,
    'silu': lambda x, p, q: _f('sigmoid', x) * (x * _f('sigmoid', -x) + 1.0), 'gelu_tanh': lambda x, p, q: _dgt(x), 'mish': lambda x, p, q: _dmish(x),
    'gelu': lambda x, p, q: _f('erfc', x * -math.sqrt(0.5)) * 0.5 + x * _f('exp', x * x * -0.5) / math.sqrt(2.0 * math.pi),
    'selu': lambda x, p, q: _O_where(x > 0, 1.0507009873554805, _f('exp', x) * 1.7580993408473766), 'elu': lambda x, p, q: _O_where(x > 0, 1.0, _f('exp', x) * p),
    'celu': lambda x, p, q: _O_where(x > 0, 1.0, _f('exp', x / p)), 'hardsigmoid': lambda x, p, q: _is((x > -3) & (x < 3), x) / 6.0,
    'hardswish': lambda x, p, q: _O_where(x <= -3, 0.0, _O_where(x >= 3, 1.0, x / 3.0 + 0.5)), 'leaky_relu': lambda x, p, q: _O_where(x > 0, 1.0, x * 0.0 + p),
    'clamp': lambda x, p, q: _is((x >= p) & (x <= q), x), 'hardtanh': lambda x, p, q: _is((x > p) & (x < q), x), 'threshold': lambda x, p, q: _is(x > p, x),
    'softshrink': lambda x, p, q: _is((x > p) | (x < -p), x), 'hardshrink': lambda x, p, q: _is((x > p) | (x < -p), x),
    'softsign': lambda x, p, q: _f('square', _f('recip', _f('abs', x) + 1.0)), 'tanhshrink': lambda x, p, q: _f('square', _f('tanh', x)), 'logsigmoid': lambda x, p, q: _f('sigmoid', -x),
    'softplus': lambda x, p, q: _O_where(x * p > q, 1.0, _f('sigmoid', x * p)), 'pow': lambda x, p, q: _f('pow', x, p - 1.0) * p if p else x * 0.0,
}


def _O_where(c, a, b):
    from vectorphile.core.ops import where
    return where(c, a, b)


def _v_unary(g, x, name, p, q):
    if type(g) is NDArray: return _unary_grad(_FN[name], x, g, p, q)
    d = _DERIVATIVE.get(name)
    return g * d(x, p, q) if d is not None else g * 0.0        # the others are constant between their jumps


# Functions whose derivative follows from the result y: that is cheaper, and x need not be kept
def _v_exp(g, y): return g * y
def _v_expm1(g, y): return g * y + g
def _v_sqrt(g, y): return g / (y * 2.0)
def _v_recip(g, y): return -(g * y * y)
def _v_rsqrt(g, y): return g * y * y * y * -0.5
def _v_neg(g): return -g
def _v_sigmoid(g, y): return _v_unary(g, y, 'sigmoid_y', 0.0, 0.0) if type(g) is NDArray else g * y * (1.0 - y)
def _v_tanh(g, y): return _v_unary(g, y, 'tanh_y', 0.0, 0.0) if type(g) is NDArray else g * (1.0 - y * y)
def _v_relu(g, y): return _unary_grad(_FN['relu'], y, g) if type(g) is NDArray else g * _is(y > 0, g)


_BY_RESULT = {'exp': _v_exp, 'expm1': _v_expm1, 'sqrt': _v_sqrt, 'recip': _v_recip, 'rsqrt': _v_rsqrt, 'sigmoid': _v_sigmoid, 'tanh': _v_tanh, 'relu': _v_relu}


def apply(x, name: str, p0=0.0, p1=0.0):
    """The function `name` of every element of a tensor."""
    try: d = x._data
    except AttributeError: x = wrap(_O.as_array(x)); d = x._data
    if type(d) is not NDArray: d = _host(d)[0]
    y = _unary(_FN[name], d, p0, p1)
    f = _BY_RESULT.get(name)
    if f is not None: return record(y, (x,), f, (y,))
    if name == 'neg': return record(y, (x,), _v_neg)
    return record(y, (x,), _v_unary, (d, name, p0, p1))


def _v_softmax(g, y, dim):
    gy = g * y
    return gy - y * gy.sum(dim, True)


def _v_log_softmax(g, y, dim):
    return g - (_unary(_FN['exp'], y) if type(y) is NDArray else y.exp()) * g.sum(dim, True)


def softmax(x, dim=-1, log=False):
    d = x._data
    if type(d) is not NDArray: d = _host(d)[0]
    nd = d.ndim
    if not -max(nd, 1) <= dim < max(nd, 1): raise IndexError(f"dimension {dim} is out of range for a tensor with {nd} dimensions")
    y = _softmax(d, dim, log)
    return record(y, (x,), _v_log_softmax if log else _v_softmax, (y, dim))


def prelu(x, weight):
    """x where x > 0, weight * x elsewhere; a weight with several entries applies per channel (axis 1)."""
    n = weight.numel()
    if n > 1:
        if x.ndim < 2 and x.shape[0] != n or x.ndim >= 2 and x.shape[1] != n:
            raise ValueError(f"prelu: {n} weights do not match input of shape {tuple(x.shape)}")
        w = weight.reshape((1, n) + (1,) * (x.ndim - 2)) if x.ndim >= 2 else weight
    else: w = weight.reshape((1,) * max(x.ndim, 1))
    return _O_where(x > 0, x, w * x)
