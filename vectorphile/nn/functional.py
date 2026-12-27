"""Functional API — stateless operations on Tensors (vp.nn.functional / vp.F).

Everything here is built from the operations of `vectorphile.core.ops` and the kernels of `_vp_core`, so every
function has a gradient. Names, arguments and results follow torch.nn.functional.
"""
from __future__ import annotations
import math

from vectorphile._core import rng as _rng
from vectorphile._core._load import C as _C
from vectorphile._core.dtypes import _HALF
from vectorphile._core.indexing import Plan, Region
from vectorphile._core.ndarray import NDArray, _prod, array, empty, full, zeros
from vectorphile._core import flops as _flops
from vectorphile.core import ops as _o, unary as _u
from vectorphile.core.engine import enable_grad, grad as _grad, grad_mode, record, wrap
from vectorphile.core.ops import _CODES, _F32, _F64, _I64, _nd, cat as _cat, where as _where
from vectorphile.core.tensor import Tensor


# ── helpers ──────────────────────────────────────────────────────────────────
# Functions with a kernel of their own record a function _v_... that turns the gradient of the result into those of the inputs.
# It gets tensors instead of arrays when second derivatives are wanted; then _again uses the plain formula of the operation.

def _calc(x):
    """The elements of x as float32 or float64, and the type that results are given in."""
    d = _nd(x)
    if d.dtype is _F32 or d.dtype is _F64: return d, d.dtype
    return d.astype(_F32), d.dtype if d.dtype in _HALF else _F32


def _like(d, ref): return d if d.dtype is ref.dtype else d.astype(ref.dtype)
def _as(d, dtype): return d if d.dtype is dtype else d.astype(dtype)
def _f32(d): return None if d is None else _as(d, _F32)._get_buf()
def _needs(t): return isinstance(t, Tensor) and t.requires_grad


def _again(f, inputs, g):
    """The gradients of f(*inputs), with a history of their own: f is made of operations that have second derivatives."""
    with enable_grad(): got = iter(_grad(f(*inputs), [t for t in inputs if _needs(t)], g, create_graph=True, allow_unused=True))
    return tuple(next(got) if _needs(t) else None for t in inputs)


# ── Activations ──────────────────────────────────────────────────────────────

def relu(x: Tensor, inplace=False) -> Tensor:
    return x.relu()

def relu6(x: Tensor, inplace=False) -> Tensor:
    return _u.apply(x, 'hardtanh', 0.0, 6.0)

def leaky_relu(x: Tensor, negative_slope=0.01, inplace=False) -> Tensor:
    return _u.apply(x, 'leaky_relu', negative_slope)

def elu(x: Tensor, alpha=1.0, inplace=False) -> Tensor:
    return _u.apply(x, 'elu', alpha)

def selu(x: Tensor, inplace=False) -> Tensor:
    return _u.apply(x, 'selu')

def celu(x: Tensor, alpha: float = 1.0, inplace: bool = False) -> Tensor:
    """max(0, x) + min(0, alpha * (exp(x / alpha) - 1))"""
    return _u.apply(x, 'celu', alpha)

def gelu(x: Tensor, approximate='none') -> Tensor:
    """x * Phi(x), or its tanh approximation when approximate='tanh'."""
    return x.gelu(approximate)

def silu(x: Tensor, inplace=False) -> Tensor:
    return _u.apply(x, 'silu')

def mish(x: Tensor, inplace=False) -> Tensor:
    return _u.apply(x, 'mish')

def hardswish(x: Tensor, inplace=False) -> Tensor:
    return _u.apply(x, 'hardswish')

def hardsigmoid(x: Tensor, inplace=False) -> Tensor:
    return _u.apply(x, 'hardsigmoid')

def sigmoid(x: Tensor) -> Tensor:
    return x.sigmoid()

def tanh(x: Tensor) -> Tensor:
    return x.tanh()

def softmax(x: Tensor, dim=-1, temperature: float = 1.0) -> Tensor:
    return _u.softmax(x if temperature == 1.0 else x * (1.0 / temperature), dim)

def log_softmax(x: Tensor, dim=-1) -> Tensor:
    return _u.softmax(x, dim, log=True)

def softmin(x: Tensor, dim=-1) -> Tensor:
    """Softmax of negated input."""
    return _u.softmax(-x, dim)

def softmax2d(x: Tensor) -> Tensor:
    """Softmax over the channel axis of (N, C, H, W) or (C, H, W) input."""
    return _u.softmax(x, -3)

def softplus(x: Tensor, beta=1.0, threshold=20.0) -> Tensor:
    return _u.apply(x, 'softplus', beta, threshold)

def softsign(x: Tensor) -> Tensor:
    return _u.apply(x, 'softsign')

def prelu(x: Tensor, weight: Tensor) -> Tensor:
    return _u.prelu(x, weight)

def threshold(x: Tensor, threshold_val: float, value: float, inplace=False) -> Tensor:
    return _u.apply(x, 'threshold', threshold_val, value)

def hardtanh(x: Tensor, min_val: float = -1.0, max_val: float = 1.0, inplace: bool = False) -> Tensor:
    return _u.apply(x, 'hardtanh', min_val, max_val)

def logsigmoid(x: Tensor) -> Tensor:
    return _u.apply(x, 'logsigmoid')

def tanhshrink(x: Tensor) -> Tensor:
    return _u.apply(x, 'tanhshrink')

def softshrink(x: Tensor, lambd: float = 0.5) -> Tensor:
    return _u.apply(x, 'softshrink', lambd)

def hardshrink(x: Tensor, lambd: float = 0.5) -> Tensor:
    return _u.apply(x, 'hardshrink', lambd)

def glu(x: Tensor, dim: int = -1) -> Tensor:
    """Split x in half along dim and return first_half * sigmoid(second_half)."""
    dim = dim % x.ndim; n = x.shape[dim]
    if n % 2: raise ValueError(f"glu: axis {dim} has odd length {n}")
    lead = (slice(None),) * dim
    return x[lead + (slice(0, n // 2),)] * x[lead + (slice(n // 2, n),)].sigmoid()


# ── Linear ───────────────────────────────────────────────────────────────────

def linear(x: Tensor, weight: Tensor, bias: Tensor = None) -> Tensor:
    """x @ weight^T + bias"""
    a, w = _nd(x), _nd(weight)
    if w.ndim != 2 or not a.ndim or a.dtype is not w.dtype or (bias is not None and _nd(bias).dtype is not a.dtype):
        out = x @ (weight.transpose(0, 1) if weight.ndim == 2 else weight); return out if bias is None else out + bias
    r = _C.matmul(a, w.T)
    if _flops.active[0]: _flops.add(2 * _prod(r.shape) * w.shape[1])
    if bias is not None: r += _nd(bias)
    return record(r, (x, weight, bias), _v_linear, (a, w, _needs(x), _needs(weight)))


def bilinear(x1: Tensor, x2: Tensor, weight: Tensor, bias: Tensor = None) -> Tensor:
    """out[..., o] = x1[..., i] weight[o, i, j] x2[..., j]"""
    o, i, j = weight.shape; lead = tuple(x1.shape[:-1])
    a, b = x1.reshape((-1, i)), x2.reshape((-1, j))
    left = (a @ weight.permute(1, 0, 2).reshape((i, o * j))).reshape((-1, o, j))
    out = (left * b.unsqueeze(1)).sum(dim=-1).reshape(lead + (o,))
    return out if bias is None else out + bias


# ── Convolution ──────────────────────────────────────────────────────────────

def _tup(v, n): return tuple(int(i) for i in v) if isinstance(v, (tuple, list)) else (int(v),) * n


def _pads(padding, k, d, s, n):
    """Padding before and after each axis."""
    if padding == 'valid': padding = 0
    if padding == 'same':
        if any(i != 1 for i in s): raise ValueError("padding='same' needs stride 1")
        t = [d[i] * (k[i] - 1) for i in range(n)]
        return [(v // 2, v - v // 2) for v in t]
    return [(v, v) for v in _tup(padding, n)]


def _conv_out(n, p, k, d, s): return (n + p[0] + p[1] - d * (k - 1) - 1) // s + 1


def _v_linear(g, x, w, gx, gw):
    return (g @ w if gx else None,
            None if not gw else _o._mt(g.reshape((-1, g.shape[-1]))) @ x.reshape((-1, x.shape[-1])), g)


def _conv(out, x, w, y, dims):
    """The gradient of sum(y * convolve(x, w)) for the one of x, w, y that is given as a shape: out 2 computes y, the convolution itself,
    out 0 computes x, the transposed convolution, and out 1 the gradient of the weight."""
    parts = [x, w, y]; ins = parts[:out] + parts[out + 1:]; calc = [_calc(t) for t in ins]
    if _flops.active[0] and out != 1: _flops.add(2 * dims[0] * dims[4] * dims[7] * dims[8] * _prod(tuple(w.shape)[1:]))   # outputs (or inputs, transposed) x weights each
    dt = _F64 if any(d.dtype is _F64 for d, _ in calc) else _F32; r = empty(parts[out], dt); bufs = [_as(d, dt)._get_buf() for d, _ in calc]
    bufs.insert(out, r._get_buf()); _C.conv2d((1, 2, 0)[out], _CODES[dt], *bufs, dims); r = _as(r, calc[0][1] if calc[0][1] in _HALF else dt)
    if not any(isinstance(t, Tensor) for t in ins): return r
    return record(r, tuple(ins), _v_conv, (_nd(ins[0]), _nd(ins[1]), out, tuple(parts[out]), dims, *map(_needs, ins)))


def _v_conv(g, a, b, out, shape, dims, ga, gb):
    def part(k, other):                                 # the gradient of part k, with g in the place of the result
        p = [None] * 3; p[out] = g; p[k] = tuple((a, b)[k > 3 - k - out].shape); p[3 - k - out] = other; return _conv(k, *p, dims)
    i, j = [k for k in range(3) if k != out]
    return part(i, b) if ga else None, part(j, a) if gb else None


def _conv2d(x, w, s, pads, d, g):
    N, C, H, W = x.shape; Co, cg, kh, kw = w.shape
    if C != cg * g or Co % g: raise ValueError(f"convolution: input {tuple(x.shape)} and weight {tuple(w.shape)} do not fit with groups={g}")
    Ho, Wo = _conv_out(H, pads[0], kh, d[0], s[0]), _conv_out(W, pads[1], kw, d[1], s[1])
    if Ho < 1 or Wo < 1: raise ValueError(f"convolution: the kernel {(kh, kw)} is larger than the padded input {(H, W)}")
    return _conv(2, x, w, (N, Co, Ho, Wo), (N, C, H, W, Co, kh, kw, Ho, Wo, s[0], s[1], pads[0][0], pads[1][0], d[0], d[1], g))


def _add_bias(y, bias):
    return y if bias is None else y + bias.reshape((1, -1) + (1,) * (y.ndim - 2))


def _batched(f, x, nd):
    """f on x with a batch axis, which is added and removed again when x has none."""
    return f(x.unsqueeze(0)).squeeze(0) if x.ndim == nd else f(x)


def conv1d(x: Tensor, weight: Tensor, bias=None, stride=1, padding=0, dilation=1, groups=1) -> Tensor:
    if x.ndim == 2: return _batched(lambda t: conv1d(t, weight, bias, stride, padding, dilation, groups), x, 2)
    (s,), (d,) = _tup(stride, 1), _tup(dilation, 1); p = _pads(padding, weight.shape[2:], (d,), (s,), 1)[0]
    y = _conv2d(x.unsqueeze(2), weight.unsqueeze(2), (1, s), ((0, 0), p), (1, d), groups).squeeze(2)
    return _add_bias(y, bias)


def conv2d(x: Tensor, weight: Tensor, bias=None, stride=1, padding=0, dilation=1, groups=1) -> Tensor:
    if x.ndim == 3: return _batched(lambda t: conv2d(t, weight, bias, stride, padding, dilation, groups), x, 3)
    s, d = _tup(stride, 2), _tup(dilation, 2)
    return _add_bias(_conv2d(x, weight, s, _pads(padding, weight.shape[2:], d, s, 2), d, groups), bias)


def conv3d(x: Tensor, weight: Tensor, bias=None, stride=1, padding=0, dilation=1, groups=1) -> Tensor:
    """3-D convolution: each output slice is a 2-D convolution of the input slices it covers, taken as channels."""
    if x.ndim == 4: return _batched(lambda t: conv3d(t, weight, bias, stride, padding, dilation, groups), x, 4)
    s, d = _tup(stride, 3), _tup(dilation, 3); Co, cg, kd, kh, kw = weight.shape; p = _pads(padding, (kd, kh, kw), d, s, 3)
    if p[0] != (0, 0): x = pad(x, (0, 0, 0, 0) + p[0])
    N, C, D, H, W = x.shape; Do = _conv_out(D, (0, 0), kd, d[0], s[0])
    if Do < 1: raise ValueError("conv3d: the kernel is larger than the padded input")
    z = x.permute(0, 2, 1, 3, 4)
    if (kd, s[0]) != (1, 1): z = z.index_select(1, [o * s[0] + k * d[0] for o in range(Do) for k in range(kd)])
    z = z.reshape((N, Do, kd, C, H, W)).permute(0, 1, 3, 2, 4, 5).reshape((N * Do, C * kd, H, W))
    y = _conv2d(z, weight.reshape((Co, cg * kd, kh, kw)), s[1:], p[1:], d[1:], groups)
    return _add_bias(y.reshape((N, Do, Co) + tuple(y.shape[2:])).permute(0, 2, 1, 3, 4), bias)


def _conv_transpose2d(x, w, s, p, op, d, g):
    N, Ci, H, W = x.shape; Cw, cg, kh, kw = w.shape
    if Ci != Cw or Ci % g: raise ValueError(f"transposed convolution: input {tuple(x.shape)} and weight {tuple(w.shape)} do not fit with groups={g}")
    Ho = (H - 1) * s[0] - 2 * p[0] + d[0] * (kh - 1) + op[0] + 1; Wo = (W - 1) * s[1] - 2 * p[1] + d[1] * (kw - 1) + op[1] + 1
    if Ho < 1 or Wo < 1: raise ValueError("transposed convolution: the output would be empty")
    return _conv(0, (N, cg * g, Ho, Wo), w, x, (N, cg * g, Ho, Wo, Ci, kh, kw, H, W, s[0], s[1], p[0], p[1], d[0], d[1], g))


def conv_transpose1d(x: Tensor, weight: Tensor, bias=None, stride=1, padding=0, output_padding=0, groups=1, dilation=1) -> Tensor:
    """1-D transposed convolution; weight is (C_in, C_out / groups, K)."""
    if x.ndim == 2: return _batched(lambda t: conv_transpose1d(t, weight, bias, stride, padding, output_padding, groups, dilation), x, 2)
    y = _conv_transpose2d(x.unsqueeze(2), weight.unsqueeze(2), (1,) + _tup(stride, 1), (0,) + _tup(padding, 1),
                          (0,) + _tup(output_padding, 1), (1,) + _tup(dilation, 1), groups)
    return _add_bias(y.squeeze(2), bias)


def conv_transpose2d(x: Tensor, weight: Tensor, bias=None, stride=1, padding=0, output_padding=0, groups=1, dilation=1) -> Tensor:
    """2-D transposed convolution; weight is (C_in, C_out / groups, kH, kW)."""
    if x.ndim == 3: return _batched(lambda t: conv_transpose2d(t, weight, bias, stride, padding, output_padding, groups, dilation), x, 3)
    return _add_bias(_conv_transpose2d(x, weight, _tup(stride, 2), _tup(padding, 2), _tup(output_padding, 2), _tup(dilation, 2), groups), bias)


def conv_transpose3d(x: Tensor, weight: Tensor, bias=None, stride=1, padding=0, output_padding=0, groups=1, dilation=1) -> Tensor:
    """3-D transposed convolution; weight is (C_in, C_out / groups, kD, kH, kW)."""
    if x.ndim == 4: return _batched(lambda t: conv_transpose3d(t, weight, bias, stride, padding, output_padding, groups, dilation), x, 4)
    s, p, op, d = (_tup(v, 3) for v in (stride, padding, output_padding, dilation)); Ci, cg, kd, kh, kw = weight.shape; N, C, D, H, W = x.shape
    z = x.permute(0, 2, 1, 3, 4).reshape((N * D, C, H, W))
    y = _conv_transpose2d(z, weight.reshape((Ci, cg * kd, kh, kw)), s[1:], p[1:], op[1:], d[1:], groups); Ho, Wo = y.shape[2:]
    y = y.reshape((N, D, cg * groups, kd, Ho, Wo)).permute(0, 1, 3, 2, 4, 5).reshape((N, D * kd, cg * groups, Ho, Wo))
    full = (D - 1) * s[0] + d[0] * (kd - 1) + 1
    y = _index_add(y, 1, [i * s[0] + k * d[0] for i in range(D) for k in range(kd)], full + op[0])
    return _add_bias(y.narrow(1, p[0], full + op[0] - 2 * p[0]).permute(0, 2, 1, 3, 4), bias)


def _index_add(x, dim, index, size):
    """Zeros with x added at index along dim: the transpose of index_select."""
    sh = tuple(x.shape); return wrap(zeros(sh[:dim] + (size,) + sh[dim + 1:], x.dtype)).index_add(dim, array(index, _I64), x)


def deform_conv2d(x: Tensor, offset: Tensor, weight: Tensor, bias=None, stride=(1, 1), padding=(0, 0), dilation=(1, 1), mask=None) -> Tensor:
    """Deformable convolution v2: each kernel element samples x at its position plus an offset.

    offset is (N, 2 * offset_groups * kH * kW, Ho, Wo) with (dy, dx) pairs; mask, if given, (N, offset_groups * kH * kW, Ho, Wo).
    """
    s, p, d = _tup(stride, 2), _tup(padding, 2), _tup(dilation, 2); N, C, H, W = x.shape; Co, cg, kh, kw = weight.shape; kk = kh * kw
    go = offset.shape[1] // (2 * kk); Ho, Wo = offset.shape[2:]; dt = offset.dtype
    off = offset.reshape((N * go, kk, 2, Ho, Wo))
    by = wrap(array([[float(i * s[0] - p[0] + a * d[0]) for i in range(Ho)] for a in range(kh) for b in range(kw)], dt).reshape((1, kk, Ho, 1)))
    bx = wrap(array([[float(j * s[1] - p[1] + b * d[1]) for j in range(Wo)] for a in range(kh) for b in range(kw)], dt).reshape((1, kk, 1, Wo)))
    v = _bilinear_at(x.reshape((N * go, C // go, H, W)), (off[:, :, 1] + bx).reshape((N * go, kk * Ho, Wo)), (off[:, :, 0] + by).reshape((N * go, kk * Ho, Wo)))
    v = v.reshape((N * go, C // go, kk, Ho, Wo))
    if mask is not None: v = v * mask.reshape((N * go, 1, kk, Ho, Wo))
    return conv2d(v.reshape((N, C * kk, Ho, Wo)), weight.reshape((Co, cg * kk, 1, 1)), bias, groups=C // cg)


# ── Normalization ─────────────────────────────────────────────────────────────

def _put(t, new):
    """Store new in a running statistic, which may be a tensor or an array."""
    d = t._data if isinstance(t, Tensor) else t
    if type(d) is NDArray: d[...] = new.reshape(d.shape)
    else: t._data = type(d).from_nd(new.reshape(tuple(d.shape)), d.device)


def _stat(t): return _nd(t)


def _bn_composite(x, weight, bias, eps):
    C = x.shape[1]; sh = (1, C) + (1,) * (x.ndim - 2); ax = tuple(i for i in range(x.ndim) if i != 1)
    mu = x.mean(dim=ax, keepdim=True); xc = x - mu; out = xc * ((xc * xc).mean(dim=ax, keepdim=True) + eps).rsqrt()
    if weight is not None: out = out * weight.reshape(sh)
    return out if bias is None else out + bias.reshape(sh)


def _v_bn(g, d, w, mean, rstd, N, C, HW, xt, wt, bt, eps):
    if isinstance(g, Tensor): return _again(lambda x, w, b: _bn_composite(x, w, b, eps), (xt, wt, bt), g)
    dx = empty(d.shape) if _needs(xt) else None
    dw = empty((C,)) if _needs(wt) else None; db = empty((C,)) if _needs(bt) else None
    _C.bn_back_nchw(_f32(g), _f32(d), _f32(mean), _f32(rstd), _f32(w), _f32(dx), _f32(dw), _f32(db), N, C, HW)
    return dx, (None if dw is None else dw.reshape(tuple(wt.shape))), (None if db is None else db.reshape(tuple(bt.shape)))


def _bn_native(x, weight, bias, eps):
    """(output, batch mean, biased batch variance) from the fused kernel, or None when it does not apply."""
    d = getattr(x, '_data', None)
    if type(d) is not NDArray or d.dtype is not _F32 or x.ndim < 2 or not d.size: return None
    w, b = (None if t is None else _nd(t) for t in (weight, bias))
    if any(t is not None and (type(t) is not NDArray or t.dtype is not _F32) for t in (w, b)): return None
    N, C = x.shape[:2]; HW = _prod(x.shape[2:])
    out = empty(tuple(d.shape)); mean, var, rstd = empty((C,)), empty((C,)), empty((C,))
    _C.bn_train_nchw(_f32(d), _f32(w), _f32(b), _f32(out), _f32(mean), _f32(var), _f32(rstd), N, C, HW, float(eps))
    need = _needs(x) or _needs(weight) or _needs(bias)
    res = record(out, (x, weight, bias), _v_bn, (d, w, mean, rstd, N, C, HW, x, weight, bias, eps)) if need and grad_mode() else wrap(out)
    return res, mean, var


def batch_norm(x: Tensor, running_mean=None, running_var=None, weight=None, bias=None, training=False, momentum=0.1, eps=1e-5) -> Tensor:
    """Normalize every channel (axis 1) over all the other axes; the running statistics are updated when training."""
    C = x.shape[1]; sh = (1, C) + (1,) * (x.ndim - 2); ax = tuple(i for i in range(x.ndim) if i != 1)
    if training or running_mean is None:
        n = x.numel() // C if C else 0
        if training and n <= 1: raise ValueError("batch_norm needs more than one value per channel when training")
        fast = _bn_native(x, weight, bias, eps)
        if fast is not None:
            out, mu, var = fast
            if running_mean is not None and training:
                m = momentum if momentum is not None else 0.1
                _put(running_mean, _stat(running_mean).reshape(C) * (1 - m) + mu * m)
                _put(running_var, _stat(running_var).reshape(C) * (1 - m) + var * (m * n / (n - 1)))
            return out
        n = x.numel() // C if C else 0
        if training and n <= 1: raise ValueError("batch_norm needs more than one value per channel when training")
        mu = x.mean(dim=ax, keepdim=True); xc = x - mu; var = (xc * xc).mean(dim=ax, keepdim=True)
        if running_mean is not None and training:
            m = momentum if momentum is not None else 0.1; a, b = _nd(mu).reshape(C), _nd(var).reshape(C)
            _put(running_mean, _stat(running_mean).reshape(C) * (1 - m) + a * m)
            _put(running_var, _stat(running_var).reshape(C) * (1 - m) + b * (m * n / (n - 1)))
        out = xc * (var + eps).rsqrt()
    else:
        d = _nd(x); mu, var = (_like(_stat(t), d if d.dtype in ('float32', 'float64') else _stat(t)).reshape(sh) for t in (running_mean, running_var))
        out = (x - wrap(mu)) * wrap(var + eps).rsqrt()
    if weight is not None: out = out * weight.reshape(sh)
    if bias is not None: out = out + bias.reshape(sh)
    return out


def _layer_norm(x, n, weight, bias, eps):
    ax = tuple(range(-n, 0)); xc = x - x.mean(dim=ax, keepdim=True)
    out = xc * ((xc * xc).mean(dim=ax, keepdim=True) + eps).rsqrt()
    if weight is not None: out = out * weight
    return out if bias is None else out + bias


def _v_layer_norm(g, x, w, b, n, eps):
    if isinstance(g, Tensor): return _again(lambda x, w, b: _layer_norm(x, n, w, b, eps), (x, w, b), g)
    dx = empty(x.shape); dw, db = (None if t is None else empty(t.shape) for t in (w, b))
    _C.layer_norm_rows(_f32(x), _f32(w), _f32(b), _f32(g), _f32(dx), _f32(dw), _f32(db), _prod(x.shape[-n:]), eps)
    return dx, dw, db


def layer_norm(x: Tensor, normalized_shape, weight=None, bias=None, eps=1e-5) -> Tensor:
    ns = (normalized_shape,) if isinstance(normalized_shape, int) else tuple(normalized_shape); d, dt = _calc(x); n = len(ns)
    if tuple(d.shape[-n:]) != ns: raise ValueError(f"layer_norm: normalized_shape {ns} does not match the input {d.shape}")
    w, b = (None if t is None else _nd(t) for t in (weight, bias))
    if d.dtype is not _F32 or not d.size or any(t is not None and t.dtype is _F64 for t in (w, b)): return _layer_norm(x, n, weight, bias, eps)
    r = empty(d.shape); _C.layer_norm_rows(_f32(d), _f32(w), _f32(b), None, _f32(r), None, None, _prod(ns), eps)
    return record(_as(r, dt), (x, weight, bias), _v_layer_norm, (_nd(x), w, b, n, eps))


def group_norm(x: Tensor, num_groups: int, weight=None, bias=None, eps=1e-5) -> Tensor:
    sh = tuple(x.shape); N, C = sh[:2]
    if C % num_groups: raise ValueError(f"group_norm: {C} channels do not divide into {num_groups} groups")
    flat = x.reshape((N * num_groups, -1)); out = layer_norm(flat, flat.shape[1], eps=eps).reshape(sh); one = (1, C) + (1,) * (len(sh) - 2)
    if weight is not None: out = out * weight.reshape(one)
    return out if bias is None else out + bias.reshape(one)


def instance_norm(x: Tensor, running_mean=None, running_var=None, weight=None, bias=None, use_input_stats=True, momentum=0.1, eps=1e-5) -> Tensor:
    N, C = x.shape[:2]
    if not use_input_stats: return batch_norm(x, running_mean, running_var, weight, bias, False, momentum, eps)
    if running_mean is not None:
        d = _nd(x).reshape((N, C, -1))
        _put(running_mean, _stat(running_mean).reshape(C) * (1 - momentum) + d.mean(axis=2).mean(axis=0) * momentum)
        _put(running_var, _stat(running_var).reshape(C) * (1 - momentum) + d.var(axis=2, ddof=1).mean(axis=0) * momentum)
    return group_norm(x, C, weight, bias, eps)


def rms_norm(x: Tensor, normalized_shape, weight=None, eps: float = 1e-6) -> Tensor:
    """Root-mean-square layer normalisation (LLaMA-style, no mean subtraction)."""
    k = 1 if isinstance(normalized_shape, int) else len(normalized_shape)
    out = x * ((x * x).mean(dim=tuple(range(-k, 0)), keepdim=True) + (1e-6 if eps is None else eps)).rsqrt()
    return out if weight is None else out * weight


def local_response_norm(x: Tensor, size: int, alpha: float = 1e-4, beta: float = 0.75, k: float = 1.0) -> Tensor:
    """x / (k + alpha * mean of x^2 over `size` neighbouring channels) ** beta"""
    sh = tuple(x.shape); sq = (x * x).reshape((sh[0], 1, sh[1], -1)); lo = size // 2
    s = _pool2d(pad(sq, (0, 0, lo, size - 1 - lo)), (size, 1), (1, 1), (0, 0), (1, 1), False, 'sum').reshape(sh)
    return x / (s * (alpha / size) + k) ** beta


# ── Dropout ───────────────────────────────────────────────────────────────────

def _keep_mask(shape, p, value, x):
    """value with probability 1 - p, else 0, from vectorphile's own generator (see manual_seed)."""
    return wrap(_as(_rng._f32(tuple(shape), _rng.BERNOULLI, 1.0 - p, value), _calc(x)[1]))


def _check_p(p):
    if not 0.0 <= p <= 1.0: raise ValueError(f"the dropout probability has to be between 0 and 1, got {p}")


def dropout(x: Tensor, p=0.5, training=True, inplace=False) -> Tensor:
    _check_p(p)
    if not training or p == 0: return x
    return x * 0.0 if p == 1 else x * _keep_mask(x.shape, p, 1.0 / (1.0 - p), x)


def dropout2d(x: Tensor, p=0.5, training=True, inplace=False) -> Tensor:
    """Drop whole channels: axes (N, C) are drawn, the others follow."""
    _check_p(p)
    if not training or p == 0: return x
    return x * 0.0 if p == 1 else x * _keep_mask(tuple(x.shape[:2]) + (1,) * (x.ndim - 2), p, 1.0 / (1.0 - p), x)


dropout1d = dropout3d = dropout2d


def alpha_dropout(x: Tensor, p=0.5, training=True, inplace=False) -> Tensor:
    """Dropout for SELU networks: keeps the mean and the variance."""
    _check_p(p)
    if not training or p == 0: return x
    if p == 1: return x * 0.0
    a = -1.7580993408473766; m = _keep_mask(x.shape, p, 1.0, x); s = ((1 - p) * (1 + p * a * a)) ** -0.5
    return (x * m + (1.0 - m) * a) * s - s * p * a


# ── Pooling ───────────────────────────────────────────────────────────────────

def _pool_out(n, k, s, p, d, ceil):
    if 2 * p > k: raise ValueError("pooling: the padding may be at most half the kernel size")
    r = n + 2 * p - d * (k - 1) - 1
    if r < 0: raise ValueError(f"pooling: the kernel ({k}) is larger than the padded input ({n} + 2*{p})")
    o = (-(-r // s) if ceil else r // s) + 1
    return o - 1 if ceil and (o - 1) * s >= n + p else o


def _window_sums(x, shape, dims):
    """The sums of the windows, in the given shape; _window_spread is the transpose."""
    a, dt = _calc(x); y = empty(shape, a.dtype); _C.pool2d(1, _CODES[a.dtype], a._get_buf(), y._get_buf(), None, dims)
    return record(_as(y, dt), (x,), _window_spread, (tuple(a.shape), dims)) if isinstance(x, Tensor) else _as(y, dt)


def _window_spread(g, shape, dims):
    a, dt = _calc(g); x = empty(shape, a.dtype); _C.pool2d(2, _CODES[a.dtype], x._get_buf(), a._get_buf(), None, dims)
    return record(_as(x, dt), (g,), _window_sums, (tuple(a.shape), dims)) if isinstance(g, Tensor) else _as(x, dt)


def _v_largest(g, at, shape):
    lead = tuple(shape[:-2]); return _o._ungather(g.reshape(lead + (-1,)), lead + (shape[-2] * shape[-1],), len(lead), at.reshape(lead + (-1,))).reshape(shape)


def _pool2d(x, k, s, p, d, ceil, op):
    """op 'max' gives (values, indices), 'sum' the window sums; x is (..., H, W)."""
    sh = tuple(x.shape); H, W = sh[-2:]
    Ho, Wo = _pool_out(H, k[0], s[0], p[0], d[0], ceil), _pool_out(W, k[1], s[1], p[1], d[1], ceil); out = sh[:-2] + (Ho, Wo)
    dims = (_prod(sh[:-2]), H, W, Ho, Wo) + tuple(k) + tuple(s) + tuple(p) + tuple(d)
    if op == 'sum': return _window_sums(x, out, dims)
    a, dt = _calc(x); y, at = empty(out, a.dtype), empty(out, _I64); _C.pool2d(0, _CODES[a.dtype], a._get_buf(), y._get_buf(), at._get_buf(), dims)
    return record(_as(y, dt), (x,), _v_largest, (at, sh)), wrap(at)


def _pool_args(k, s, p, d, n):
    k = _tup(k, n); return k, k if s is None or s == () else _tup(s, n), _tup(p, n), _tup(d, n)


def max_pool1d(x: Tensor, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False, return_indices=False):
    (k,), (s,), (p,), (d,) = _pool_args(kernel_size, stride, padding, dilation, 1)
    v, i = _pool2d(x.unsqueeze(-2), (1, k), (1, s), (0, p), (1, d), ceil_mode, 'max')
    return (v.squeeze(-2), i.squeeze(-2)) if return_indices else v.squeeze(-2)


def max_pool2d(x: Tensor, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False, return_indices=False):
    v, i = _pool2d(x, *_pool_args(kernel_size, stride, padding, dilation, 2), ceil_mode, 'max')
    return (v, i) if return_indices else v


def _pool3(x, k, s, p, d, ceil, op):
    """Pool the last two axes, then the one before them."""
    y = _pool2d(x, k[1:], s[1:], p[1:], d[1:], ceil, op); y = y if op == 'sum' else y[0]; sh = tuple(y.shape)
    y = _pool2d(y.reshape(sh[:-2] + (sh[-2] * sh[-1],)), (k[0], 1), (s[0], 1), (p[0], 0), (d[0], 1), ceil, op); y = y if op == 'sum' else y[0]
    return y.reshape(sh[:-3] + (y.shape[-2],) + sh[-2:])


def max_pool3d(x: Tensor, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False) -> Tensor:
    return _pool3(x, *_pool_args(kernel_size, stride, padding, dilation, 3), ceil_mode, 'max')


def _window_sizes(n, k, s, p, ceil, include_pad):
    out = []
    for i in range(_pool_out(n, k, s, p, 1, ceil)):
        a = i * s - p; b = min(a + k, n + p); out.append(b - a if include_pad else min(b, n) - max(a, 0))
    return out


def _average(y, sizes, divisor):
    """y divided by the number of elements of each window: the product of its sizes along the axes."""
    if divisor: return y / float(divisor)
    if all(len(set(v)) == 1 for v in sizes): return y / float(_prod(v[0] for v in sizes))
    n = len(sizes)
    for i, v in enumerate(sizes): y = y * wrap(array([1.0 / c for c in v], y.dtype).reshape((len(v),) + (1,) * (n - 1 - i)))
    return y


def avg_pool1d(x: Tensor, kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True) -> Tensor:
    (k,), (s,), (p,), _ = _pool_args(kernel_size, stride, padding, 1, 1)
    y = _pool2d(x.unsqueeze(-2), (1, k), (1, s), (0, p), (1, 1), ceil_mode, 'sum').squeeze(-2)
    return _average(y, [_window_sizes(x.shape[-1], k, s, p, ceil_mode, count_include_pad)], None)


def avg_pool2d(x: Tensor, kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True, divisor_override=None) -> Tensor:
    k, s, p, d = _pool_args(kernel_size, stride, padding, 1, 2)
    return _average(_pool2d(x, k, s, p, d, ceil_mode, 'sum'),
                    [_window_sizes(x.shape[i - 2], k[i], s[i], p[i], ceil_mode, count_include_pad) for i in range(2)], divisor_override)


def avg_pool3d(x: Tensor, kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True, divisor_override=None) -> Tensor:
    k, s, p, d = _pool_args(kernel_size, stride, padding, 1, 3)
    return _average(_pool3(x, k, s, p, d, ceil_mode, 'sum'),
                    [_window_sizes(x.shape[i - 3], k[i], s[i], p[i], ceil_mode, count_include_pad) for i in range(3)], divisor_override)


def _adaptive(x, output_size, n, op):
    """Pool each of the last n axes to its output size; the windows are products, so one axis at a time will do."""
    out = output_size if isinstance(output_size, (tuple, list)) else (output_size,) * n
    for i, o in enumerate(out):
        ax = x.ndim - n + i; L = x.shape[ax]
        if o is None or o == L: continue
        if L % o == 0:
            y = x.reshape(tuple(x.shape[:ax]) + (o, L // o, -1) if ax < x.ndim - 1 else tuple(x.shape[:ax]) + (o, L // o)); sh = tuple(x.shape[:ax]) + (o,) + tuple(x.shape[ax + 1:])
            x = (y.mean(dim=ax + 1) if op == 'avg' else y.max(dim=ax + 1)[0]).reshape(sh); continue
        w = [(j * L // o, -(-(j + 1) * L // o)) for j in range(o)]
        parts = [x.narrow(ax, a, b - a) for a, b in w]
        x = _cat([t.mean(dim=ax, keepdim=True) if op == 'avg' else t.max(dim=ax, keepdim=True)[0] for t in parts], ax)
    return x


def adaptive_avg_pool1d(x: Tensor, output_size) -> Tensor: return _adaptive(x, output_size, 1, 'avg')
def adaptive_avg_pool2d(x: Tensor, output_size) -> Tensor: return _adaptive(x, output_size, 2, 'avg')
def adaptive_avg_pool3d(x: Tensor, output_size) -> Tensor: return _adaptive(x, output_size, 3, 'avg')
def adaptive_max_pool1d(x: Tensor, output_size) -> Tensor: return _adaptive(x, output_size, 1, 'max')
def adaptive_max_pool2d(x: Tensor, output_size) -> Tensor: return _adaptive(x, output_size, 2, 'max')
def adaptive_max_pool3d(x: Tensor, output_size) -> Tensor: return _adaptive(x, output_size, 3, 'max')


def lp_pool1d(x: Tensor, norm_type: float, kernel_size: int, stride=None, ceil_mode: bool = False) -> Tensor:
    (k,), (s,), _, _ = _pool_args(kernel_size, stride, 0, 1, 1)
    return _pool2d((x ** float(norm_type)).unsqueeze(-2), (1, k), (1, s), (0, 0), (1, 1), ceil_mode, 'sum').squeeze(-2) ** (1.0 / norm_type)


def lp_pool2d(x: Tensor, norm_type: float, kernel_size, stride=None, ceil_mode: bool = False) -> Tensor:
    return _pool2d(x ** float(norm_type), *_pool_args(kernel_size, stride, 0, 1, 2), ceil_mode, 'sum') ** (1.0 / norm_type)


# ── Embedding ─────────────────────────────────────────────────────────────────

def _indices(t):
    """The integers of an index tensor, array or list."""
    d = _nd(t); return d if d.dtype is _I64 else d.astype(_I64)


def embedding(x: Tensor, weight: Tensor, padding_idx=None, max_norm=None, norm_type=2.0, scale_grad_by_freq=False, sparse=False) -> Tensor:
    i, w = _indices(x), _nd(weight)
    if max_norm is not None and i.size:                 # the rows in use are rescaled in place, as in PyTorch
        rows = _nd(wrap(i).unique()); used = w[rows]; k = _nd(wrap(used).norm(float(norm_type), -1, True))
        w[rows] = used * _C.where(k > max_norm, max_norm / (k + 1e-7), 1.0)
    plan = Plan(w.shape, i); skip = None if padding_idx is None else Region(w.shape, (w.shape[1],), int(padding_idx))
    freq = _like(_nd(wrap(i).reshape(-1).bincount(minlength=w.shape[0])).clip(1), w).reshape((-1, 1)) if scale_grad_by_freq else None
    return record(plan.take(w), (weight,), _v_embedding, (plan, skip, freq))


def embedding_bag(x: Tensor, weight: Tensor, mode='mean', per_sample_weights=None, padding_idx=None) -> Tensor:
    """Sum, mean or maximum of the embeddings of each row of x."""
    e = embedding(x, weight, padding_idx)
    if per_sample_weights is not None: e = e * per_sample_weights.unsqueeze(-1)
    return e.sum(dim=1) if mode == 'sum' else e.mean(dim=1) if mode == 'mean' else e.max(dim=1)[0]


def _v_embedding(g, plan, skip, freq):
    r = _o._spread(g, plan)
    if skip is not None: r = _o._erase(r, skip)
    return r if freq is None else r / freq


def one_hot(x: Tensor, num_classes: int = -1) -> Tensor:
    i = _indices(x); k = num_classes if num_classes > 0 else int(i.max()) + 1 if i.size else 0
    if i.size and (i.min() < 0 or i.max() >= k): raise ValueError(f"one_hot: a class is outside [0, {k})")
    return wrap((i.reshape(i.shape + (1,)) == _C.arange(k, 0, 1, _I64)).astype(_I64))


# ── Losses ────────────────────────────────────────────────────────────────────

def _reduced(r, reduction):
    if reduction == 'mean': return r.mean()
    if reduction == 'sum': return r.sum()
    if reduction == 'batchmean': return r.sum() / float(r.shape[0])
    if reduction in ('none', None): return r
    raise ValueError(f"unknown reduction {reduction!r}")


def mse_loss(x: Tensor, target: Tensor, reduction='mean') -> Tensor:
    d = x - target
    return _reduced(d * d, reduction)


def l1_loss(x: Tensor, target: Tensor, reduction='mean') -> Tensor: return _reduced((x - target).abs(), reduction)


def huber_loss(x: Tensor, target: Tensor, reduction: str = 'mean', delta: float = 1.0) -> Tensor:
    d = x - target; a = d.abs()
    return _reduced(_where(_nd(a) < delta, d * d * 0.5, a * delta - 0.5 * delta * delta), reduction)


def smooth_l1_loss(x: Tensor, target: Tensor, reduction='mean', beta=1.0) -> Tensor:
    return l1_loss(x, target, reduction) if beta == 0 else huber_loss(x, target, reduction, beta) / beta


def soft_margin_loss(x: Tensor, target: Tensor, reduction='mean') -> Tensor: return _reduced(softplus(-(target * x)), reduction)


def _class_last(x, target):
    """(rows of class scores, classes of the rows, shape of the targets)

    Classes are axis 1, as in PyTorch. The (batch, time, classes) scores of a language model with (batch, time)
    targets are recognised by their shape and may be passed as they are.
    """
    sh, ts = tuple(x.shape), tuple(target.shape)
    if len(sh) == 1: return x.reshape((1, -1)), target.reshape((1,)), ()
    if len(sh) == 2: return x, target.reshape((-1,)), ts
    if ts == sh[:-1] and (len(sh) == 3 or ts != sh[:1] + sh[2:]): return x.reshape((-1, sh[-1])), target.reshape((-1,)), ts
    if ts != sh[:1] + sh[2:]: raise ValueError(f"scores {sh} and targets {ts} do not fit")
    return x.movedim(1, -1).reshape((-1, sh[1])), target.reshape((-1,)), ts


def _classes(t, C, ignore):
    """Class numbers as an int64 vector with -1 in place of the ignored ones, and the number of these."""
    t = _indices(t).reshape(-1); skip = t == ignore; k = int(skip.sum()); u = _C.where(skip, 0, t) if k else t
    if u.size and (u.min() < 0 or u.max() >= C): raise IndexError(f"a target is outside [0, {C})")
    return (_C.where(skip, -1, t) if k else t), k


def _nll(lp, target, weight, ignore_index, reduction, smooth):
    lp, t, ts = _class_last(lp, target); n, C = lp.shape; d = _nd(lp); t, skip = _classes(t, C, ignore_index)
    if t.size != n: raise ValueError(f"{n} rows of scores but {t.size} targets")
    keep = t >= 0; safe = _C.where(keep, t, 0) if skip else t; loss = -lp.gather(1, wrap(safe.reshape((n, 1)))).reshape((n,))
    w = None if weight is None else wrap(_like(_nd(weight), d)[safe])
    if skip: k = wrap(_like(keep, d)); w = k if w is None else w * k
    if w is not None: loss = loss * w
    total = float(n) if w is None else w.sum()
    if smooth:
        every = -(lp if weight is None else lp * wrap(_like(_nd(weight), d).reshape((1, C)))).sum(dim=1)
        if skip: every = every * k
        loss = loss * (1.0 - smooth) + every * (smooth / C)
    if reduction == 'mean': return loss.sum() / total
    return loss.sum() if reduction == 'sum' else loss.reshape(ts)


def nll_loss(x: Tensor, target: Tensor, weight=None, ignore_index=-100, reduction='mean') -> Tensor:
    return _nll(x, target, weight, ignore_index, reduction, 0.0)


def _xent(x, target, ignore, reduction):
    """Cross entropy of rows of scores in one pass; the backward pass only scales softmax(x) - onehot."""
    d = _nd(x); n, C = d.shape; t, skip = _classes(target, C, ignore)
    if t.size != n: raise ValueError(f"{n} rows of scores but {t.size} targets")
    l = empty((n,)); G = empty((n, C)) if x.requires_grad and grad_mode() else None
    if n: _C.cross_entropy_rows(d._get_buf(), t._get_buf(), l._get_buf(), None if G is None else G._get_buf(), C)
    if reduction in ('none', None): return record(l, (x,), _v_xent, (d, G, t, ignore, 'none', 1.0))
    k = 1.0 if reduction == 'sum' else 1.0 / (n - skip) if n > skip else math.nan
    if reduction not in ('mean', 'sum'): raise ValueError(f"unknown reduction {reduction!r}")
    return record(l.sum() * k, (x,), _v_xent, (d, G, t, ignore, reduction, k))


def _v_xent(g, x, G, t, ignore, reduction, k):
    if isinstance(g, Tensor): return _again(lambda x: _nll(log_softmax(x, dim=1), t, None, -1, reduction, 0.0), (x,), g)
    return G * g.reshape((-1, 1)) if reduction == 'none' else G * (g * k)


def cross_entropy(x: Tensor, target: Tensor, weight=None, ignore_index=-100, reduction='mean', label_smoothing=0.0) -> Tensor:
    """Cross entropy of raw scores with class numbers, or with class probabilities (floating targets shaped like x)."""
    if tuple(target.shape) == tuple(x.shape) and target.dtype.is_floating_point:
        dim = 0 if x.ndim == 1 else 1; C = x.shape[dim]; p = target * (1.0 - label_smoothing) + label_smoothing / C if label_smoothing else target
        lp = log_softmax(x, dim=dim)
        if weight is not None: lp = lp * weight.reshape((C,) + (1,) * (x.ndim - 1 - dim))
        r = -(lp * p).sum(dim=dim)
        return r.sum() / float(r.numel()) if reduction == 'mean' else _reduced(r, reduction)
    rows, t, ts = _class_last(x, target)
    if weight is None and not label_smoothing and x.dtype is _F32: r = _xent(rows, t, ignore_index, reduction)
    else: r = _nll(log_softmax(rows, dim=1), t, weight, ignore_index, reduction, label_smoothing)
    return r.reshape(ts) if reduction in ('none', None) else r


def binary_cross_entropy(x: Tensor, target: Tensor, weight=None, reduction='mean') -> Tensor:
    if tuple(x.shape) != tuple(target.shape): raise ValueError(f"input {tuple(x.shape)} and target {tuple(target.shape)} must have the same shape")
    p, dt = _calc(x); t = _like(_nd(target), p); lp, lq = (_o._f('log', d).clip(-100.0) for d in (p, 1.0 - p))
    r = record(_as(-(t * lp + (1.0 - t) * lq), dt), (x, target), _v_bce, (_nd(x), _nd(target)))
    return _reduced(r if weight is None else r * weight, reduction)


def binary_cross_entropy_with_logits(x: Tensor, target: Tensor, weight=None, reduction='mean', pos_weight=None) -> Tensor:
    if pos_weight is None: r = softplus(x) - x * target
    else: r = (1.0 - target) * x + ((pos_weight - 1.0) * target + 1.0) * softplus(-x)
    return _reduced(r if weight is None else r * weight, reduction)


def _v_bce(g, p, t):
    log = lambda v: _o._f('log', v)
    return g * (p - t) / _o._f('hardtanh', p * (1.0 - p), 1e-12, 1.0), g * (log(1.0 - p) - log(p))


def _xlogx(t):
    """t log t, zero at t = 0"""
    return t * _where(_nd(t) > 0, t, 1.0).log()


def kl_div(x: Tensor, target: Tensor, reduction='batchmean', log_target=False) -> Tensor:
    return _reduced(target.exp() * (target - x) if log_target else _xlogx(target) - target * x, reduction)


def cosine_similarity(x1: Tensor, x2: Tensor, dim=1, eps=1e-8) -> Tensor:
    a, b = (x1 * x1).sum(dim=dim), (x2 * x2).sum(dim=dim)
    return (x1 * x2).sum(dim=dim) / (a.clamp(min=eps * eps).sqrt() * b.clamp(min=eps * eps).sqrt())


def pairwise_distance(x1: Tensor, x2: Tensor, p: float = 2.0, eps: float = 1e-6, keepdim: bool = False) -> Tensor:
    return (x1 - x2 + eps).norm(p, -1, keepdim)


def cdist(x1: Tensor, x2: Tensor, p: float = 2.0) -> Tensor:
    """Distance between every row of x1 and every row of x2."""
    return (x1.unsqueeze(-2) - x2.unsqueeze(-3)).norm(p, -1)


def triplet_margin_with_distance_loss(anchor: Tensor, positive: Tensor, negative: Tensor, distance_function=None, margin: float = 1.0,
                                      swap: bool = False, reduction: str = 'mean') -> Tensor:
    f = distance_function or pairwise_distance; dn = f(anchor, negative)
    if swap: dn = dn.minimum(f(positive, negative))
    return _reduced((f(anchor, positive) - dn + margin).clamp(min=0.0), reduction)


def triplet_margin_loss(anchor, positive, negative, margin=1.0, p=2.0, reduction='mean', eps=1e-6, swap=False) -> Tensor:
    return triplet_margin_with_distance_loss(anchor, positive, negative, lambda a, b: pairwise_distance(a, b, p, eps), margin, swap, reduction)


def cosine_embedding_loss(x1: Tensor, x2: Tensor, y: Tensor, margin: float = 0.0, reduction: str = 'mean') -> Tensor:
    c = cosine_similarity(x1, x2, dim=x1.ndim - 1, eps=1e-6)
    return _reduced(_where(_nd(y) > 0, 1.0 - c, (c - margin).clamp(min=0.0)), reduction)


def hinge_embedding_loss(x: Tensor, y: Tensor, margin=1.0, reduction='mean') -> Tensor:
    return _reduced(_where(_nd(y) == 1, x, (margin - x).clamp(min=0.0)), reduction)


def margin_ranking_loss(x1: Tensor, x2: Tensor, y: Tensor, margin: float = 0.0, reduction: str = 'mean') -> Tensor:
    return _reduced((margin - y * (x1 - x2)).clamp(min=0.0), reduction)


def multi_margin_loss(x: Tensor, target: Tensor, p: int = 1, margin: float = 1.0, weight=None, reduction: str = 'mean') -> Tensor:
    """Multi-class hinge loss."""
    x = x if x.ndim == 2 else x.reshape((1, -1)); n, C = x.shape; t = wrap(_indices(target).reshape((n, 1)))
    v = (x - x.gather(1, t) + margin).clamp(min=0.0)
    if p != 1: v = v ** float(p)
    if weight is not None: v = v * weight.index_select(0, t.reshape((n,))).reshape((n, 1))
    return _reduced(v.masked_fill(one_hot(t.reshape((n,)), C) == 1, 0.0).sum(dim=1) / float(C), reduction)


def multi_label_margin_loss(x: Tensor, target: Tensor, reduction: str = 'mean') -> Tensor:
    """Each row of target lists the classes that apply and ends at the first -1."""
    x = x if x.ndim == 2 else x.reshape((1, -1)); n, C = x.shape; t = _indices(target).reshape((n, C)); on = (t < 0).astype(_I64).cumsum(axis=1) == 0
    idx = wrap(_C.where(on, t, 0)); off = wrap(zeros((n, C), _I64)).scatter_add(1, idx, wrap(on.astype(_I64))) == 0
    v = (1.0 - x.gather(1, idx).unsqueeze(2) + x.unsqueeze(1)).clamp(min=0.0)
    return _reduced(v.masked_fill(~(wrap(on).unsqueeze(2) & off.unsqueeze(1)), 0.0).sum(dim=(1, 2)) / float(C), reduction)


def multilabel_soft_margin_loss(x: Tensor, target: Tensor, reduction: str = 'mean', weight=None) -> Tensor:
    return _reduced(binary_cross_entropy_with_logits(x, target, weight, 'none').mean(dim=-1), reduction)


def poisson_nll_loss(x: Tensor, target: Tensor, log_input: bool = True, full: bool = False, eps: float = 1e-8, reduction: str = 'mean') -> Tensor:
    r = x.exp() - target * x if log_input else x - target * (x + eps).log()
    if full:
        big = _nd(target) > 1; t = _where(big, target, 1.0)
        r = r + _where(big, t * t.log() - t + (t * (2 * math.pi)).log() * 0.5, 0.0)
    return _reduced(r, reduction)


def gaussian_nll_loss(x: Tensor, target: Tensor, var: Tensor, full: bool = False, eps: float = 1e-6, reduction: str = 'mean') -> Tensor:
    d = x - target; v = var + (var.detach().clamp(min=eps) - var.detach())       # clamped, with the gradient passed through
    r = (v.log() + d * d / v) * 0.5
    return _reduced(r + 0.5 * math.log(2 * math.pi) if full else r, reduction)


def focal_loss(x: Tensor, target: Tensor, gamma=2.0, alpha=None, reduction='mean') -> Tensor:
    """(1 - p_t) ** gamma * cross entropy (Lin et al. 2017); alpha is a number or one weight per class."""
    ce = cross_entropy(x, target, reduction='none'); r = (1.0 - (-ce).exp()) ** float(gamma) * ce
    if alpha is not None:
        if hasattr(alpha, '__len__') or isinstance(alpha, Tensor):
            a = alpha if isinstance(alpha, Tensor) else wrap(array([float(v) for v in alpha], r.dtype))
            alpha = a.index_select(0, target.reshape((-1,))).reshape(tuple(r.shape))
        r = r * alpha
    return _reduced(r, reduction)


def ctc_loss(log_probs: Tensor, targets: Tensor, input_lengths, target_lengths, blank=0, reduction='mean', zero_infinity=False) -> Tensor:
    """Connectionist temporal classification (Graves et al. 2006).

    log_probs is (T, N, C) or (T, C); targets (N, S), or all targets one after the other.
    """
    if log_probs.ndim == 2:
        r = ctc_loss(log_probs.unsqueeze(1), targets, input_lengths, target_lengths, blank, reduction, zero_infinity); return r.squeeze(0) if reduction == 'none' else r
    ints = lambda v: _indices(v).reshape(-1).tolist()
    d, dt = _calc(log_probs); T, N, C = d.shape; il, tl = ints(input_lengths), ints(target_lengths); S = max(tl, default=0); y = _indices(targets)
    if y.ndim == 2 and y.shape[0] == N: y = y[:, :S].copy()
    else:
        flat = y.reshape(-1).tolist(); rows, k = [], 0
        for n in tl: rows.append(flat[k:k + n] + [0] * (S - n)); k += n
        y = array(rows, _I64)
    loss = empty((N,), _F64); G = empty((T, N, C)) if log_probs.requires_grad and grad_mode() else None
    _C.ctc(_f32(d), _f32(G), loss._get_buf(), y.reshape((N, S))._get_buf(), T, N, C, S, il, tl, blank)
    if zero_infinity: loss = _C.where(loss == math.inf, 0.0, loss)
    out = record(loss.astype(dt), (log_probs,), _v_ctc, (G,))
    if reduction == 'mean': return (out / wrap(array([float(max(n, 1)) for n in tl], dt))).mean()
    return _reduced(out, reduction)


# ── Shapes and resampling ─────────────────────────────────────────────────────

def normalize(x: Tensor, p=2.0, dim=1, eps=1e-12) -> Tensor:
    return x / x.norm(p, dim, True).clamp(min=eps)


def _v_ctc(g, G):
    if isinstance(g, Tensor): raise NotImplementedError("ctc_loss has no second derivative")
    return G * g.reshape((1, -1, 1))


def pad(x: Tensor, pad_tuple, mode='constant', value=0) -> Tensor:
    """Pad the last axes: (left, right) of the last, then of the one before it, ... Negative amounts remove elements."""
    p = [int(v) for v in pad_tuple]; nd = x.ndim
    if len(p) % 2 or len(p) // 2 > nd: raise ValueError(f"pad: {tuple(pad_tuple)} does not fit a tensor with {nd} axes")
    amounts = [(nd - 1 - i, p[2 * i], p[2 * i + 1]) for i in range(len(p) // 2)]
    if mode != 'constant':
        for ax, lo, hi in amounts:
            n = x.shape[ax]
            if (lo, hi) == (0, 0): continue
            at = range(-lo, n + hi)
            if mode in ('replicate', 'edge'): idx = [min(max(i, 0), n - 1) for i in at]
            elif mode == 'reflect':
                if max(lo, hi) >= n: raise ValueError(f"pad: reflection needs less padding than the axis length {n}")
                idx = [-i if i < 0 else 2 * (n - 1) - i if i >= n else i for i in at]
            elif mode == 'circular': idx = [i % n for i in at]
            else: raise ValueError(f"pad: unknown mode {mode!r}")
            x = x.index_select(ax, idx)
        return x
    for ax, lo, hi in amounts:
        n = x.shape[ax]
        if n + lo + hi < 0: raise ValueError("pad: the result would have a negative length")
        if lo < 0 or hi < 0: a = max(-lo, 0); x = x.narrow(ax, min(a, n), max(n - a - max(-hi, 0), 0))
    amounts = [(ax, max(lo, 0), max(hi, 0)) for ax, lo, hi in amounts]
    if not any(lo or hi for _, lo, hi in amounts): return x
    d = _nd(x); sh, at = list(d.shape), [slice(None)] * nd
    for ax, lo, hi in amounts: at[ax] = slice(lo, lo + sh[ax]); sh[ax] += lo + hi
    out = full(tuple(sh), value, d.dtype); place = Region(tuple(sh), d.shape, tuple(at)); place.put(out, d)
    return record(out, (x,), _o._pick, (place,))


def _cubic(t):
    a = -0.75
    return [((a * (t + 1) - 5 * a) * (t + 1) + 8 * a) * (t + 1) - 4 * a, ((a + 2) * t - (a + 3)) * t * t + 1,
            ((a + 2) * (1 - t) - (a + 3)) * (1 - t) * (1 - t) + 1, ((a * (2 - t) - 5 * a) * (2 - t) + 8 * a) * (2 - t) - 4 * a]


def _aa_taps(L, O, scale, cubic):
    """Antialiased resampling (torch's antialias=True, the filters PIL uses): for each output position, the input positions
    and normalised weights of a triangle (bilinear) or Keys a=-0.5 (bicubic) filter stretched by the downscaling factor."""
    def tri(v): v = abs(v); return 1.0 - v if v < 1.0 else 0.0
    def cub(v):
        a = -0.5; v = abs(v)
        if v < 1.0: return ((a + 2.0) * v - (a + 3.0)) * v * v + 1
        if v < 2.0: return (((v - 5) * v + 8) * v - 4) * a
        return 0.0
    f, support = (cub, 2.0) if cubic else (tri, 1.0)
    ss = max(scale, 1.0); sup = support * ss; rows = []
    for o in range(O):
        c = scale * (o + 0.5); lo = max(int(c - sup + 0.5), 0); hi = min(int(c + sup + 0.5), L)
        w = [f((j + lo - c + 0.5) / ss) for j in range(hi - lo)]; t = sum(w) or 1.0
        rows.append((lo, [v / t for v in w]))
    K = max(len(w) for _, w in rows)
    idx = [[min(lo + k, L - 1) for lo, _ in rows] for k in range(K)]
    wts = [[w[k] if k < len(w) else 0.0 for _, w in rows] for k in range(K)]
    return idx, wts


def interpolate(x: Tensor, size=None, scale_factor=None, mode='nearest', align_corners=None, recompute_scale_factor=None, antialias=False) -> Tensor:
    """Resize the axes after (N, C): nearest, nearest-exact, linear / bilinear / trilinear, bicubic or area, as torch does;
    antialias=True filters when shrinking (bilinear and bicubic)."""
    n = x.ndim - 2; ins = tuple(x.shape[2:]); align_corners = bool(align_corners)
    if (size is None) == (scale_factor is None): raise ValueError("interpolate: give either size or scale_factor")
    if size is not None: outs = _tup(size, n); scale = [o / i for i, o in zip(ins, outs)]
    else:
        scale = [float(v) for v in scale_factor] if isinstance(scale_factor, (tuple, list)) else [float(scale_factor)] * n
        outs = tuple(int(math.floor(i * s)) for i, s in zip(ins, scale))
        if recompute_scale_factor: scale = [o / i for i, o in zip(ins, outs)]
    if mode == 'area': return _adaptive(x, outs, n, 'avg')
    if mode not in ('nearest', 'nearest-exact', 'linear', 'bilinear', 'trilinear', 'bicubic'): raise ValueError(f"interpolate: unknown mode {mode!r}")
    if antialias and mode not in ('bilinear', 'bicubic'): raise ValueError('antialias works with bilinear and bicubic only')
    dt = _calc(x)[1]
    for i in range(n - 1, -1, -1):
        ax, L, O, s = 2 + i, ins[i], outs[i], scale[i]
        if mode in ('nearest', 'nearest-exact'):
            half = 0.5 if mode == 'nearest-exact' else 0.0
            if L != O: x = x.index_select(ax, [min(int((o + half) / s), L - 1) for o in range(O)])
            continue
        if L == O and s == 1: continue
        sh = (O,) + (1,) * (x.ndim - 1 - ax); y = None
        if antialias and not align_corners:
            idx, wts = _aa_taps(L, O, L / O if size is not None or recompute_scale_factor else 1.0 / s, mode == 'bicubic')
            for ix, w in zip(idx, wts):
                t = x.index_select(ax, ix) * wrap(array(w, dt).reshape(sh)); y = t if y is None else y + t
            x = y; continue
        at = [o * (L - 1) / (O - 1) if O > 1 else 0.0 for o in range(O)] if align_corners else [(o + 0.5) / s - 0.5 for o in range(O)]
        if mode == 'bicubic': base = [math.floor(v) for v in at]; taps = list(zip(*[_cubic(v - b) for v, b in zip(at, base)])); first = -1
        else: at = [max(v, 0.0) for v in at]; base = [int(v) for v in at]; taps = [[1 - (v - b) for v, b in zip(at, base)], [v - b for v, b in zip(at, base)]]; first = 0
        for k, w in enumerate(taps):
            t = x.index_select(ax, [min(max(b + first + k, 0), L - 1) for b in base]) * wrap(array(list(w), dt).reshape(sh)); y = t if y is None else y + t
        x = y
    return x


upsample = interpolate


def _blocks(size, k, d, p, s):
    """(number of blocks, position in the padded axis of each element of each block)"""
    n = (size + 2 * p - d * (k - 1) - 1) // s + 1
    return n, [o * s + i * d for i in range(k) for o in range(n)]


def unfold(x: Tensor, kernel_size, dilation=1, padding=0, stride=1) -> Tensor:
    """Sliding blocks of (N, C, H, W) as columns: (N, C * kH * kW, L)."""
    k, d, p, s = (_tup(v, 2) for v in (kernel_size, dilation, padding, stride)); N, C, H, W = x.shape
    if any(p): x = pad(x, (p[1], p[1], p[0], p[0]))
    (nh, ih), (nw, iw) = _blocks(H, k[0], d[0], p[0], s[0]), _blocks(W, k[1], d[1], p[1], s[1])
    y = x.index_select(2, ih).index_select(3, iw).reshape((N, C, k[0], nh, k[1], nw))
    return y.permute(0, 1, 2, 4, 3, 5).reshape((N, C * k[0] * k[1], nh * nw))


def fold(x: Tensor, output_size, kernel_size, dilation=1, padding=0, stride=1) -> Tensor:
    """Sum of sliding blocks: the transpose of unfold."""
    (H, W), k, d, p, s = (_tup(v, 2) for v in (output_size, kernel_size, dilation, padding, stride)); N, K, L = x.shape; C = K // (k[0] * k[1])
    (nh, ih), (nw, iw) = _blocks(H, k[0], d[0], p[0], s[0]), _blocks(W, k[1], d[1], p[1], s[1])
    if nh * nw != L: raise ValueError(f"fold: expected {nh * nw} blocks, got {L}")
    y = x.reshape((N, C, k[0], k[1], nh, nw)).permute(0, 1, 2, 4, 3, 5).reshape((N, C, k[0] * nh, k[1] * nw))
    y = _index_add(_index_add(y, 3, iw, W + 2 * p[1]), 2, ih, H + 2 * p[0])
    return y if not any(p) else y.narrow(2, p[0], H).narrow(3, p[1], W)


def pixel_shuffle(x: Tensor, upscale_factor: int) -> Tensor:
    r = upscale_factor; *b, C, H, W = x.shape; b = tuple(b); k = len(b); c = C // (r * r)
    if C % (r * r): raise ValueError(f"pixel_shuffle: {C} channels are not a multiple of {r * r}")
    return x.reshape(b + (c, r, r, H, W)).permute(*range(k), k, k + 3, k + 1, k + 4, k + 2).reshape(b + (c, H * r, W * r))


def pixel_unshuffle(x: Tensor, downscale_factor: int) -> Tensor:
    r = downscale_factor; *b, C, H, W = x.shape; b = tuple(b); k = len(b)
    if H % r or W % r: raise ValueError(f"pixel_unshuffle: {(H, W)} is not a multiple of {r}")
    return x.reshape(b + (C, H // r, r, W // r, r)).permute(*range(k), k, k + 2, k + 4, k + 1, k + 3).reshape(b + (C * r * r, H // r, W // r))


def channel_shuffle(x: Tensor, groups: int) -> Tensor:
    N, C = x.shape[:2]; rest = tuple(x.shape[2:])
    return x.reshape((N, groups, C // groups, -1)).transpose(1, 2).reshape((N, C) + rest)


def unflatten(x: Tensor, dim: int, sizes: tuple) -> Tensor:
    """Split one axis into several: the inverse of flatten."""
    sh = tuple(x.shape); dim %= len(sh); return x.reshape(sh[:dim] + tuple(sizes) + sh[dim + 1:])


def affine_grid(theta: Tensor, size, align_corners: bool = False) -> Tensor:
    """Sampling grid (N, H, W, 2) of the affine maps theta (N, 2, 3), for grid_sample."""
    N, _, H, W = size
    line = lambda n: [0.0] * n if n == 1 else [2.0 * i / (n - 1) - 1.0 for i in range(n)] if align_corners else [(2.0 * i + 1.0) / n - 1.0 for i in range(n)]
    base = wrap(array([[x, y, 1.0] for y in line(H) for x in line(W)], theta.dtype))
    return (base @ theta.transpose(1, 2)).reshape((N, H, W, 2))


def _sample_at(x, ix, iy, zeros_outside):
    """x[n, :, iy[n], ix[n]] for whole-number positions given as arrays (N, h, w)."""
    N, C, H, W = x.shape; h, w = ix.shape[1:]; cx, cy = ix.clip(0, W - 1), iy.clip(0, H - 1)
    at = cy.astype(_I64) * W + cx.astype(_I64)
    v = x.reshape((N, C, H * W)).gather(2, wrap(_C.expand(at.reshape((N, 1, h * w)), (N, C, h * w)))).reshape((N, C, h, w))
    return v * wrap(_like((ix == cx) & (iy == cy), _nd(v)).reshape((N, 1, h, w))) if zeros_outside else v


def _bilinear_at(x, ix, iy, zeros_outside=True):
    """x at fractional positions ix, iy (N, h, w), differentiable in all three."""
    N, h, w = ix.shape; x0, y0 = (_o._f('floor', _nd(t)) for t in (ix, iy)); fx, fy = ix - wrap(x0), iy - wrap(y0); out = None
    for dy, wy in ((0.0, 1.0 - fy), (1.0, fy)):
        for dx, wx in ((0.0, 1.0 - fx), (1.0, fx)):
            v = _sample_at(x, x0 + dx, y0 + dy, zeros_outside) * (wy * wx).reshape((N, 1, h, w)); out = v if out is None else out + v
    return out


def grid_sample(x: Tensor, grid: Tensor, mode='bilinear', padding_mode='zeros', align_corners=False) -> Tensor:
    """x (N, C, H, W) at the positions grid (N, h, w, 2), given as (x, y) in [-1, 1]."""
    H, W = x.shape[2:]; pos = []
    for k, n in ((0, W), (1, H)):
        g = grid[..., k]; p = (g + 1.0) * ((n - 1) / 2.0) if align_corners else ((g + 1.0) * float(n) - 1.0) * 0.5
        if padding_mode == 'reflection':
            lo, span = (0.0, float(n - 1)) if align_corners else (-0.5, float(n))
            if span == 0: p = p * 0.0
            else: q = (p - lo).abs(); f = (q.detach() / span).floor(); r = q - f * span; p = _where(f % 2.0 == 0, r, span - r) + lo
        if padding_mode != 'zeros': p = p.clamp(min=0.0, max=float(n - 1))
        pos.append(p)
    if mode == 'nearest': return _sample_at(x, *(_o._f('round', _nd(p)) for p in pos), padding_mode == 'zeros')
    if mode != 'bilinear': raise ValueError(f"grid_sample: unknown mode {mode!r}")
    return _bilinear_at(x, pos[0], pos[1], padding_mode == 'zeros')


# ── Detection ─────────────────────────────────────────────────────────────────

def nms(boxes: Tensor, scores: Tensor, iou_threshold: float = 0.5) -> Tensor:
    """Indices of the boxes (x1, y1, x2, y2) that no better box overlaps by more than iou_threshold, best first."""
    b = _nd(boxes).reshape((-1, 4)).tolist(); s = _nd(scores).tolist()
    area = [(q[2] - q[0]) * (q[3] - q[1]) for q in b]; order = sorted(range(len(s)), key=lambda i: -s[i]); keep = []
    while order:
        i = order[0]; keep.append(i); x1, y1, x2, y2 = b[i]; rest = []
        for j in order[1:]:
            q = b[j]; inter = max(0.0, min(x2, q[2]) - max(x1, q[0])) * max(0.0, min(y2, q[3]) - max(y1, q[1]))
            if inter <= iou_threshold * (area[i] + area[j] - inter): rest.append(j)
        order = rest
    return wrap(array(keep, _I64))


def roi_align(x: Tensor, boxes: Tensor, output_size, spatial_scale: float = 1.0, sampling_ratio: int = -1, aligned: bool = False) -> Tensor:
    """RoIAlign (Mask R-CNN): the mean of bilinear samples in every bin. boxes (K, 5) = (image, x1, y1, x2, y2)."""
    oh, ow = _tup(output_size, 2); H, W = x.shape[2:]; f = _nd(boxes).to_flat_list(); off = 0.5 if aligned else 0.0; out = []
    for i in range(0, len(f), 5):
        x1, y1, x2, y2 = (v * spatial_scale - off for v in f[i + 1:i + 5]); bw, bh = x2 - x1, y2 - y1
        if not aligned: bw, bh = max(bw, 1.0), max(bh, 1.0)
        ny, nx = (sampling_ratio,) * 2 if sampling_ratio > 0 else (max(math.ceil(bh / oh), 1), max(math.ceil(bw / ow), 1))
        ys = [y1 + (j + 0.5) * bh / (oh * ny) for j in range(oh * ny)]; xs = [x1 + (j + 0.5) * bw / (ow * nx) for j in range(ow * nx)]
        one = x.narrow(0, int(f[i]), 1); y = one
        for ax, pos, n in ((2, ys, H), (3, xs, W)):     # samples form a grid, so the axes separate
            ok = [-1.0 <= p <= n for p in pos]; pos = [max(p, 0.0) for p in pos]; lo = [min(int(p), n - 1) for p in pos]; hi = [min(p + 1, n - 1) for p in lo]
            w = [min(p - q, 1.0) if q < n - 1 else 0.0 for p, q in zip(pos, lo)]; sh = (-1,) + (1,) * (3 - ax); dt = x.dtype
            t = lambda v: wrap(array(v, dt).reshape(sh))
            y = y.index_select(ax, lo) * t([(1 - a) * k for a, k in zip(w, ok)]) + y.index_select(ax, hi) * t([a * k for a, k in zip(w, ok)])
        out.append(avg_pool2d(y, (ny, nx)))
    return _cat(out, 0) if out else Tensor(zeros((0, x.shape[1], oh, ow)))


def roi_pool(x: Tensor, boxes: Tensor, output_size, spatial_scale: float = 1.0) -> Tensor:
    """RoIPool (Fast R-CNN): the largest value in every bin of the box, rounded to whole pixels."""
    oh, ow = _tup(output_size, 2); H, W = x.shape[2:]; f = _nd(boxes).to_flat_list(); out = []
    for i in range(0, len(f), 5):
        x1, y1, x2, y2 = (math.floor(v * spatial_scale + 0.5) for v in f[i + 1:i + 5]); h, w = max(y2 - y1 + 1, 1), max(x2 - x1 + 1, 1)
        one = x.narrow(0, int(f[i]), 1); rows = []
        for r in range(oh):
            a, b = min(max(y1 + r * h // oh, 0), H), min(max(y1 - (-(r + 1) * h // oh), 0), H); row = []
            for c in range(ow):
                p, q = min(max(x1 + c * w // ow, 0), W), min(max(x1 - (-(c + 1) * w // ow), 0), W)
                row.append(adaptive_max_pool2d(one[:, :, a:b, p:q], 1) if b > a and q > p else Tensor(zeros((1, x.shape[1], 1, 1))))
            rows.append(_cat(row, 3))
        out.append(_cat(rows, 2))
    return _cat(out, 0) if out else Tensor(zeros((0, x.shape[1], oh, ow)))


# ── Attention ─────────────────────────────────────────────────────────────────

def _attention(q, k, v, attn_mask, dropout_p, is_causal, scale):
    """(values, weights) with the whole weight matrix: for callers that need the weights, dropout, or other dtypes than float32."""
    L, S = q.shape[-2], k.shape[-2]; s = (q @ k.transpose(-2, -1)) * (scale if scale is not None else q.shape[-1] ** -0.5)
    if is_causal: s = s.masked_fill(_distance(L, S) < 0, -math.inf)
    if attn_mask is not None: s = s + _score_mask(attn_mask, _nd(s))
    w = softmax(s, dim=-1)
    if dropout_p: w = dropout(w, dropout_p)
    return w @ v, w


def _distance(T, S, offset=0):
    """(T, S): how far the key lies before the query; negative for later keys."""
    return wrap(_C.arange(T, offset, 1, _F32).reshape((T, 1)) - _C.arange(S, 0, 1, _F32))


def _score_mask(m, like):
    """The mask as numbers to add to the scores: a boolean mask is True where attention is allowed."""
    if not isinstance(m, Tensor): m = Tensor(m)
    if m.dtype == 'bool': return wrap(_like(_C.where(_nd(m), 0.0, -math.inf), like))
    return m if m.requires_grad else wrap(_like(_nd(m), like))


def _whole_attention(query, key, value, causal, offset, window, slopes, attn_mask, scale, dropout_p):
    """flash_attention with the whole weight matrix in memory"""
    (B, H, T, d), (_, G, S, _) = query.shape, key.shape; q = _nd(query)
    m = None if attn_mask is None else _score_mask(attn_mask, q)
    if causal or window is not None or slopes is not None:
        far = _distance(T, S, offset); r = wrap(zeros((T, S)))
        if causal: r = r.masked_fill(far < 0, -math.inf)
        if window is not None: r = r.masked_fill(far.abs() > window, -math.inf)
        if slopes is not None: r = r - far.abs() * wrap(array([float(x) for x in slopes]).reshape((H, 1, 1)))
        r = wrap(_like(_nd(r), q)); m = r if m is None else m + r
    if G != H: key, value = (t.unsqueeze(2).expand((B, G, H // G, S, d)).reshape((B, H, S, d)) for t in (key, value))
    return _attention(query, key, value, m, dropout_p, False, scale)[0]


def flash_attention(query: Tensor, key: Tensor, value: Tensor, causal: bool = False, offset: int = 0, window=None, slopes=None, attn_mask=None, scale=None, dropout_p: float = 0.0) -> Tensor:
    """Exact attention in memory proportional to the sequence length: the weights are computed block by block and not kept.

    query is (B, H, T, d), key and value (B, Hkv, S, d); with fewer key/value heads than query heads each serves H / Hkv of them.
    offset is the position of the first query among the keys (decoding with a cache), window leaves out keys more than that far away,
    slopes (one per head) subtracts slope * distance from the scores (ALiBi), and attn_mask is as in scaled_dot_product_attention.
    With dropout_p > 0, a mask that needs a gradient or other dtypes than float32 the whole weight matrix is computed instead.
    """
    (B, H, T, d), (_, G, S, _) = query.shape, key.shape
    if tuple(key.shape) != (B, G, S, d) or tuple(value.shape) != (B, G, S, d) or not G or H % G: raise ValueError(f"shapes do not fit: query {tuple(query.shape)}, key {tuple(key.shape)}, value {tuple(value.shape)}")
    if slopes is not None and len(slopes) != H: raise ValueError(f"{len(slopes)} slopes for {H} heads")
    scale = d ** -0.5 if scale is None else float(scale); q, k, v = (_nd(t) for t in (query, key, value))
    if dropout_p or not all(t.dtype is _F32 for t in (q, k, v)) or 0 in (B, T, S, d) or offset < 0 or _needs(attn_mask):
        return _whole_attention(query, key, value, causal, offset, window, slopes, attn_mask, scale, dropout_p)
    m, st = None, (0, 0, 0, 0)
    if attn_mask is not None:
        m = _nd(_score_mask(attn_mask, q)); sh = (1,) * (4 - m.ndim) + tuple(m.shape)
        if any(a not in (1, b) for a, b in zip(sh, (B, H, T, S))) or len(sh) != 4: raise ValueError(f"mask {tuple(m.shape)} does not fit scores {(B, H, T, S)}")
        st = tuple(_prod(sh[i + 1:]) if sh[i] > 1 else 0 for i in range(4))
    sl = None if slopes is None else array([float(x) for x in slopes])._get_buf()
    how = (sl, None if m is None else m._get_buf(), (B, H, G, T, S, d, int(bool(causal)), int(offset), 0 if window is None else int(window) + 1), st, scale)
    if _flops.active[0]: _flops.add(4 * B * H * T * S * d)
    y = empty((B, H, T, d)); _C.attention(q._get_buf(), k._get_buf(), v._get_buf(), y._get_buf(), None, None, None, None, *how)
    return record(y, (query, key, value), _v_attention, (q, k, v, how, (causal, offset, window, slopes, attn_mask, scale, 0.0)))


def scaled_dot_product_attention(query: Tensor, key: Tensor, value: Tensor, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None) -> Tensor:
    """softmax(Q K^T * scale + mask) V over the last two axes. A boolean mask is True where attention is allowed."""
    n = query.ndim; lead = tuple(query.shape[:-2]); d = query.shape[-1]
    if dropout_p or not n == key.ndim == value.ndim or n not in (2, 3, 4) or tuple(key.shape) != tuple(value.shape) or tuple(key.shape[:-2]) != lead or key.shape[-1] != d:
        return _attention(query, key, value, attn_mask, dropout_p, is_causal, scale)[0]
    m = attn_mask
    if n == 3 and m is not None:
        m = m if isinstance(m, Tensor) else Tensor(m)
        if m.ndim == 3: m = m.unsqueeze(1)
    q, k, v = (t.reshape((1,) * (3 - n) + (lead + (1,) if n == 3 else lead + (1,) * (n == 2)) + tuple(t.shape[-2:])) for t in (query, key, value)) if n < 4 else (query, key, value)
    return flash_attention(q, k, v, is_causal, attn_mask=m, scale=scale).reshape(tuple(query.shape))


def multi_head_attention_forward(
        query: Tensor, key: Tensor, value: Tensor, embed_dim_to_check: int, num_heads: int, in_proj_weight, in_proj_bias, bias_k, bias_v,
        add_zero_attn: bool, dropout_p: float, out_proj_weight: Tensor, out_proj_bias, training: bool = True, key_padding_mask=None,
        need_weights: bool = True, attn_mask=None, use_separate_proj_weight: bool = False, q_proj_weight=None, k_proj_weight=None,
        v_proj_weight=None, static_k=None, static_v=None, average_attn_weights: bool = True, is_causal: bool = False) -> tuple:
    """Multi-head attention on (L, N, E) tensors, as torch.nn.functional: (output, weights or None).

    In attn_mask and key_padding_mask, True marks the positions that are left out.
    """
    if query.ndim == 2:
        one = lambda t: None if t is None else t.unsqueeze(0)
        o, w = multi_head_attention_forward(query.unsqueeze(1), key.unsqueeze(1), value.unsqueeze(1), embed_dim_to_check, num_heads, in_proj_weight, in_proj_bias,
                                            bias_k, bias_v, add_zero_attn, dropout_p, out_proj_weight, out_proj_bias, training, one(key_padding_mask), need_weights, attn_mask,
                                            use_separate_proj_weight, q_proj_weight, k_proj_weight, v_proj_weight, static_k, static_v, average_attn_weights, is_causal)
        return o.squeeze(1), None if w is None else w.squeeze(0)
    L, N, E = query.shape; h = num_heads; hd = E // h
    if E != embed_dim_to_check or E % h: raise ValueError(f"embedding size {E} does not fit {embed_dim_to_check} with {h} heads")
    ws = (q_proj_weight, k_proj_weight, v_proj_weight) if use_separate_proj_weight else [in_proj_weight.narrow(0, i * E, E) for i in range(3)]
    bs = [None] * 3 if in_proj_bias is None else [in_proj_bias.narrow(0, i * E, E) for i in range(3)]
    q, k, v = (linear(t, w, b) for t, w, b in zip((query, key, value), ws, bs)); extra = 0
    if bias_k is not None: k, v = (_cat([t, b.expand((1, N, E))], 0) for t, b in ((k, bias_k), (v, bias_v))); extra += 1
    heads = lambda t: t.reshape((-1, N, h, hd)).permute(1, 2, 0, 3)
    q, k, v = heads(q), static_k.reshape((N, h, -1, hd)) if static_k is not None else heads(k), static_v.reshape((N, h, -1, hd)) if static_v is not None else heads(v)
    if add_zero_attn: z = wrap(zeros((N, h, 1, hd), k.dtype)); k, v = _cat([k, z], 2), _cat([v, z], 2); extra += 1
    S = k.shape[2]; mask = None
    for m, sh in ((attn_mask, None), (key_padding_mask, (N, 1, 1, -1))):
        if m is None: continue
        m = _nd(m); m = _like(_C.where(m, -math.inf, 0.0) if m.dtype == 'bool' else m, _nd(q))
        m = m.reshape(sh if sh else (N, h) + m.shape[1:] if m.ndim == 3 else (1, 1) + m.shape); t = Tensor(m)
        if extra and m.shape[-1] < S: t = pad(t, (0, S - m.shape[-1]))
        mask = t if mask is None else mask + t
    if is_causal and attn_mask is not None: is_causal = False
    p = dropout_p if training else 0.0
    out, w = _attention(q, k, v, mask, p, is_causal, None) if need_weights else (scaled_dot_product_attention(q, k, v, mask, p, is_causal), None)
    out = linear(out.permute(2, 0, 1, 3).reshape((L, N, E)), out_proj_weight, out_proj_bias)
    return out, (w.mean(dim=1) if average_attn_weights else w) if need_weights else None


def flash_attn_varlen_qkvpacked(qkv: Tensor, cu_seqlens, max_seqlen: int, dropout_p: float = 0.0, softmax_scale=None, causal: bool = True) -> Tensor:
    """Attention inside each of several sequences packed one after the other.

    qkv is (tokens, 3, heads, head_dim) and cu_seqlens the B + 1 cumulative lengths; the result is (tokens, heads, head_dim).
    """
    cu = [int(v) for v in (_nd(cu_seqlens).to_flat_list() if isinstance(cu_seqlens, Tensor) else cu_seqlens)]; out = []
    for a, b in zip(cu, cu[1:]):
        if a == b: continue
        q, k, v = qkv.narrow(0, a, b - a).permute(1, 2, 0, 3).unbind(0)
        out.append(scaled_dot_product_attention(q, k, v, dropout_p=dropout_p, is_causal=causal, scale=softmax_scale).transpose(0, 1))
    return _cat(out, 0)


def gelu_tanh(x: Tensor) -> Tensor:
    """GELU with the tanh approximation."""
    return x.gelu('tanh')


def _v_attention(g, q, k, v, how, options):
    if isinstance(g, Tensor): return _again(lambda q, k, v: _whole_attention(q, k, v, *options), (q, k, v), g)
    r = tuple(zeros(t.shape) for t in (q, k, v))
    _C.attention(q._get_buf(), k._get_buf(), v._get_buf(), None, g._get_buf(), *(t._get_buf() for t in r), *how)
    return r


def gumbel_softmax(logits: Tensor, tau: float = 1.0, hard: bool = False, dim: int = -1) -> Tensor:
    """A differentiable sample from the categorical distribution with these scores."""
    u = wrap(_rng.uniform(1e-10, 1.0, tuple(logits.shape), _calc(logits)[1])); y = softmax((logits - (-u.log()).log()) / tau, dim=dim)
    if not hard: return y
    i = y.detach().argmax(dim=dim, keepdim=True); h = wrap(zeros(tuple(y.shape), y.dtype)).scatter(dim, i, 1.0)
    return h - y.detach() + y


def _recurrence(a, u, h0):
    a = a.expand(u.shape) if tuple(a.shape) != tuple(u.shape) else a; h, out = h0, []
    for t in range(u.shape[1]): h = u[:, t] if h is None else a[:, t] * h + u[:, t]; out.append(h)
    return _o.stack(out, 1)


def linear_recurrence(a: Tensor, u: Tensor, h0: Tensor = None) -> Tensor:
    """h[t] = a[t] * h[t-1] + u[t] for u (B, T, n), with h[-1] = h0 (B, n) or 0. a broadcasts to u.

    One pass over the sequence: the state updates of state space models, RWKV and retention.
    """
    B, T, n = u.shape; sa = (1,) * (3 - a.ndim) + tuple(a.shape)
    if len(sa) != 3 or any(x not in (1, y) for x, y in zip(sa, (B, T, n))): raise ValueError(f"linear_recurrence: a {tuple(a.shape)} does not broadcast to {(B, T, n)}")
    if h0 is not None and tuple(h0.shape) != (B, n): raise ValueError(f"linear_recurrence: h0 must be {(B, n)}, not {tuple(h0.shape)}")
    if 0 in (B, T, n): return u
    A, U, H = _nd(a), _nd(u), None if h0 is None else _nd(h0)
    if _F64 in (A.dtype, U.dtype): return _recurrence(a, u, h0)
    dims = (B, T, n) + tuple(_prod(sa[i + 1:]) if sa[i] > 1 else 0 for i in range(3)); y = empty((B, T, n))
    _C.recurrence(_f32(A), _f32(U), _f32(H), y._get_buf(), None, None, None, None, dims)
    return record(_as(y, _calc(u)[1]), (a, u, h0), _v_recurrence, (A, U, H, y, dims))


def _v_recurrence(g, a, u, h0, y, dims):
    if isinstance(g, Tensor): return _again(_recurrence, (a, u, h0), g)
    B, T, n = dims[:3]; du, da, d0 = zeros((B, T, n)), zeros((B, T, n)), None if h0 is None else zeros((B, n))
    _C.recurrence(_f32(a), _f32(u), _f32(h0), _f32(y), _f32(g), _f32(du), _f32(da), _f32(d0), dims)
    return da, du, d0


def sample_tokens(logits: Tensor, temperature: float = 1.0, top_k: int = 0, top_p: float = 1.0) -> Tensor:
    """One index for each row of the scores (..., V), drawn from softmax(logits / temperature); temperature 0 takes the best.

    top_k > 0 keeps the best k; top_p < 1 keeps the fewest whose probabilities reach top_p together.
    """
    z = logits.detach().float()
    if temperature <= 0: return z.argmax(dim=-1)
    z = z / temperature; V = z.shape[-1]
    if top_k and top_k < V: z = z.masked_fill(z < z.topk(top_k, dim=-1)[0][..., -1:], -math.inf)
    if top_p < 1:
        best, order = z.sort(dim=-1, descending=True); p = softmax(best, dim=-1); drop = (p.cumsum(dim=-1) - p) >= top_p
        best = best.masked_fill(drop, -math.inf); i = gumbel_softmax(best).argmax(dim=-1, keepdim=True); return order.gather(-1, i).squeeze(-1)
    return gumbel_softmax(z).argmax(dim=-1)                              # the largest of the scores plus Gumbel noise is such a sample

