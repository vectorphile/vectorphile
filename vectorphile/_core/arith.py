"""What Python names the operations of the C core: operation codes, function ids, and arrays from foreign operands."""
import builtins as _b
import math
import operator as _op
import sys

from vectorphile._core._load import C as _C

ADD, SUB, MUL, DIV, FDIV, MOD, FMOD, POW, MAX, MIN, AND, OR, XOR, SHL, SHR, ATAN2, HYPOT = range(17)
EQ, NE, LT, LE, GT, GE = range(20, 26)
SUM, PROD, AMAX, AMIN, ARGMAX, ARGMIN, ANY, ALL = range(8)
MEAN, VAR, STD = 16, 17, 18

FN = {n: _C.t_func_id(n) for n in (
    'relu abs neg square recip sqrt rsqrt cbrt sign floor ceil round trunc exp exp2 expm1 log log2 log10 log1p sin cos tan asin acos atan sinh cosh '
    'tanh asinh acosh atanh erf erfc sigmoid silu gelu gelu_tanh mish selu hardsigmoid hardswish leaky_relu elu celu clamp hardtanh threshold '
    'softshrink hardshrink softsign tanhshrink logsigmoid softplus pow sigmoid_y tanh_y').split()}

binary, unary, unary_grad, reduce = _C.binary, _C.unary, _C.unary_grad, _C.reduce


def fn(name, x, p=0.0, q=0.0):
    """The function called `name`, applied to an array."""
    return unary(FN[name], x, p, q)


# Python's own functions that the core has as kernels
UNARY = {math.exp: 'exp', math.expm1: 'expm1', math.log: 'log', math.log2: 'log2', math.log10: 'log10', math.log1p: 'log1p', math.sqrt: 'sqrt', math.sin: 'sin',
         math.cos: 'cos', math.tan: 'tan', math.asin: 'asin', math.acos: 'acos', math.atan: 'atan', math.sinh: 'sinh', math.cosh: 'cosh', math.tanh: 'tanh',
         math.asinh: 'asinh', math.acosh: 'acosh', math.atanh: 'atanh', math.erf: 'erf', math.erfc: 'erfc', math.floor: 'floor', math.ceil: 'ceil',
         math.trunc: 'trunc', math.fabs: 'abs', _b.abs: 'abs', _b.round: 'round', _op.neg: 'neg', _op.abs: 'abs'}
BINARY = {_op.add: ADD, _op.sub: SUB, _op.mul: MUL, _op.truediv: DIV, _op.floordiv: FDIV, _op.mod: MOD, _op.pow: POW, _b.pow: POW, math.pow: POW, math.fmod: FMOD,
          math.atan2: ATAN2, math.hypot: HYPOT, _b.max: MAX, _b.min: MIN, _op.and_: AND, _op.or_: OR, _op.xor: XOR, _op.lshift: SHL, _op.rshift: SHR,
          _op.eq: EQ, _op.ne: NE, _op.lt: LT, _op.le: LE, _op.gt: GT, _op.ge: GE}


def operand(v):
    """v as an array for an operation with one, or None when v belongs to a class that handles the operation itself."""
    from vectorphile._core.ndarray import NDArray, from_nested, from_numpy
    if isinstance(v, NDArray): return v
    if isinstance(v, (list, tuple, range)): return from_nested(v)
    np = sys.modules.get('numpy')
    if np is not None and isinstance(v, (np.ndarray, np.generic)): return from_numpy(np.asarray(v))
    return None
