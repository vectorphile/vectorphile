"""Fused operations that PyTorch and NumPy have no single function for. All of them pass gradients, except scan_max and scaled_add."""
from vectorphile.core import ops as _o
from vectorphile.core.engine import wrap
from vectorphile.core.tensor import Tensor


def _t(x): return x if isinstance(x, Tensor) else Tensor(x)


def fmadd(a, b, c) -> Tensor:
    """a * b + c"""
    return _t(a) * b + c


def fmasub(a, b, c) -> Tensor:
    """a * b - c"""
    return _t(a) * b - c


def scaled_add(dst: Tensor, src: Tensor, alpha: float) -> Tensor:
    """dst += alpha * src, in place"""
    dst._data += _o._nd(src) * alpha
    return dst


def scan_max(x) -> float:
    """The largest element, as a Python number"""
    return _o._nd(_t(x)).max()


def normalize_l2(x, eps: float = 1e-12) -> Tensor:
    """x with every row (last axis) divided by its Euclidean norm, or by eps if that is larger"""
    x = _t(x); return x / x.square().sum(-1, True).sqrt().clamp(min=eps)


def l2_distance(a, b) -> Tensor:
    """The Euclidean distance of a and b along the last axis"""
    return (_t(a) - b).square().sum(-1).sqrt()


def embedding_lookup(weight, indices) -> Tensor:
    """The rows of weight with the given numbers"""
    from vectorphile.nn.functional import embedding
    return embedding(indices, weight)


def layer_norm_fast(x, weight=None, bias=None, eps: float = 1e-5) -> Tensor:
    """Layer normalisation over the last axis"""
    from vectorphile.nn.functional import layer_norm
    x = _t(x); return layer_norm(x, x.shape[-1:], weight, bias, eps)


def rms_norm_fast(x, weight=None, eps: float = 1e-6) -> Tensor:
    """x divided by the root mean square of its last axis, times weight"""
    from vectorphile.nn.functional import rms_norm
    x = _t(x); return rms_norm(x, x.shape[-1:], weight, eps)


def rope_apply(x, cos, sin) -> Tensor:
    """Rotary position embedding of x (..., T, H, D): the pair (x[i], x[i + D/2]) is turned by the angle whose cosine and sine are in the
    tables of shape (T, D/2)"""
    x = _t(x); h = x.shape[-1] // 2; a, b = x[..., :h], x[..., h:]; c, s = _t(cos).unsqueeze(-2), _t(sin).unsqueeze(-2)
    return _o.cat([a * c - b * s, a * s + b * c], -1)


def softmax_temp(x, temperature: float = 1.0) -> Tensor:
    """softmax(x / temperature) over the last axis"""
    return _o.softmax(_t(x) / temperature, -1)


def clamp_fast(x, lo, hi) -> Tensor: return _o.clamp(_t(x), lo, hi)


def swish_fast(x) -> Tensor:
    """x * sigmoid(x)"""
    from vectorphile.nn.functional import silu
    return silu(_t(x))


def hardswish_fast(x) -> Tensor:
    from vectorphile.nn.functional import hardswish
    return hardswish(_t(x))


def hardsigmoid_fast(x) -> Tensor:
    from vectorphile.nn.functional import hardsigmoid
    return hardsigmoid(_t(x))


def elu_fast(x, alpha: float = 1.0) -> Tensor:
    from vectorphile.nn.functional import elu
    return elu(_t(x), alpha)
