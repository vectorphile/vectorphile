"""Layers with parameters, dropout, padding and resampling. The computations are in `nn.functional`."""
from __future__ import annotations
import array as _array
import math

from vectorphile._core import _vp_core as _C
from vectorphile._core.ndarray import NDArray, _c_strides, _prod, ones, zeros
from vectorphile.core import ops as _o
from vectorphile.core.tensor import Tensor
from vectorphile.nn import functional as F
from vectorphile.nn.module import Module


def _random(shape, mode, a, b):
    """float32 array: mode 0 uniform on [a, a + b), 1 normal with mean a and standard deviation b (see manual_seed)."""
    buf = _array.array('f'); buf.frombytes(bytes(4 * _prod(shape))); _C.rng_fill_f32(buf, mode, a, b)
    return NDArray(buf, tuple(shape), _c_strides(tuple(shape)), 'float32')


def _uniform(shape, k): return Tensor(_random(shape, 0, -k, 2 * k), requires_grad=True)
def _normal(shape, std): return Tensor(_random(shape, 1, 0.0, std), requires_grad=True)
def _const(shape, one=False): return Tensor((ones if one else zeros)(shape, dtype='float32'), requires_grad=True)


class _WithBias(Module):
    """A layer whose bias is available both as `bias` and as `bias_param`."""
    bias_param = None

    def __setattr__(self, name, value):
        super().__setattr__('bias' if name == 'bias_param' else name, value)

    @property
    def bias(self): return self.__dict__.get('bias_param')

    @bias.setter
    def bias(self, value): self.__dict__['bias_param'] = value

    def __repr__(self):
        return f"{type(self).__name__}({self.extra_repr()})"

    def extra_repr(self): return ''


# ── linear ────────────────────────────────────────────────────────────────────

def _autocast(*tensors):
    """The tensors in the dtype of the active autocast region, if there is one."""
    import vectorphile.amp as amp
    if not amp.is_autocast_enabled(): return tensors
    dt = amp.get_autocast_dtype()

    def cast(t):
        if t is None or str(t._data.dtype) == dt or 'float' not in str(t._data.dtype): return t
        old = str(t._data.dtype); return _o._make(_o._nd(t).astype(dt), (t,), lambda g: g.astype(old))
    return tuple(cast(t) for t in tensors)


class Linear(_WithBias):
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        self.weight = _uniform((out_features, in_features), math.sqrt(1.0 / max(in_features, 1)))
        self.bias = _const(out_features) if bias else None

    def forward(self, x: Tensor) -> Tensor:
        x, w, b = _autocast(x, self.weight, self.bias); return F.linear(x, w, b)

    def extra_repr(self):
        return f'in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}'


class FusedLinear(Linear):
    """A linear layer followed by an activation."""
    _ACT_NAMES = {'relu', 'gelu', 'silu', 'sigmoid', 'tanh'}

    def __init__(self, in_features: int, out_features: int, activation: str = 'relu', bias: bool = True):
        if activation not in self._ACT_NAMES: raise ValueError(f'FusedLinear activation must be one of {sorted(self._ACT_NAMES)}')
        super().__init__(in_features, out_features, bias); self._activation = activation

    def forward(self, x: Tensor) -> Tensor: return getattr(F, self._activation)(super().forward(x))
    def extra_repr(self): return f'{self.in_features}, {self.out_features}, act={self._activation}, bias={self.bias is not None}'


class Flatten(Module):
    def __init__(self, start_dim=1, end_dim=-1):
        super().__init__(); self.start_dim, self.end_dim = start_dim, end_dim

    def forward(self, x: Tensor) -> Tensor:
        sh = tuple(x.shape); n = len(sh); a, b = self.start_dim % n, self.end_dim % n
        return x.reshape(sh[:a] + (_prod(sh[a:b + 1]),) + sh[b + 1:])


# ── convolution ───────────────────────────────────────────────────────────────

class _Conv(_WithBias):
    _n = 2; _transposed = False

    def _setup(self, in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias, padding_mode='zeros', output_padding=0):
        n = self._n; tup = lambda v: v if isinstance(v, str) else F._tup(v, n)
        if in_channels % groups or out_channels % groups: raise ValueError(f"{in_channels} and {out_channels} channels do not divide into {groups} groups")
        self.in_channels, self.out_channels, self.groups, self.padding_mode = in_channels, out_channels, groups, padding_mode
        self.kernel_size, self.stride, self.padding, self.dilation, self.output_padding = map(tup, (kernel_size, stride, padding, dilation, output_padding))
        a, b = (in_channels, out_channels // groups) if self._transposed else (out_channels, in_channels // groups)
        self.weight = _uniform((a, b) + self.kernel_size, math.sqrt(1.0 / (b * _prod(self.kernel_size))))
        self.bias = _const(out_channels) if bias else None

    def forward(self, x: Tensor) -> Tensor:
        p = self.padding; f = getattr(F, f'conv{"_transpose" if self._transposed else ""}{self._n}d')
        if self._transposed: return f(x, self.weight, self.bias, self.stride, p, self.output_padding, self.groups, self.dilation)
        if self.padding_mode != 'zeros':
            both = F._pads(p, self.kernel_size, self.dilation, self.stride, self._n); mode = {'border': 'replicate'}.get(self.padding_mode, self.padding_mode)
            x = F.pad(x, [v for ab in reversed(both) for v in ab], mode=mode); p = 0
        return f(x, self.weight, self.bias, self.stride, p, self.dilation, self.groups)

    def extra_repr(self):
        s = f'{self.in_channels}, {self.out_channels}, kernel_size={self.kernel_size}, stride={self.stride}, padding={self.padding}'
        return s + (f', dilation={self.dilation}' if any(d != 1 for d in self.dilation) else '') + (f', groups={self.groups}' if self.groups != 1 else '')


class Conv1d(_Conv):
    _n = 1

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True, padding_mode='zeros', device=None, dtype=None):
        super().__init__(); self._setup(in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias, padding_mode)


class Conv2d(_Conv):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True, padding_mode='zeros', device=None, dtype=None):
        super().__init__(); self._setup(in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias, padding_mode)


class Conv3d(_Conv):
    _n = 3

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True, padding_mode='zeros', device=None, dtype=None):
        super().__init__(); self._setup(in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias, padding_mode)


class ConvTranspose1d(_Conv):
    _n = 1; _transposed = True

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, output_padding=0, groups=1, bias=True, dilation=1, padding_mode='zeros', device=None, dtype=None):
        super().__init__(); self._setup(in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias, output_padding=output_padding)


class ConvTranspose2d(_Conv):
    _transposed = True

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, output_padding=0, groups=1, bias=True, dilation=1, padding_mode='zeros', device=None, dtype=None):
        super().__init__(); self._setup(in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias, output_padding=output_padding)


class ConvTranspose3d(_Conv):
    _n = 3; _transposed = True

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, output_padding=0, groups=1, bias=True, dilation=1, padding_mode='zeros', device=None, dtype=None):
        super().__init__(); self._setup(in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias, output_padding=output_padding)


# ── normalization ─────────────────────────────────────────────────────────────

class _BatchNorm(_WithBias):
    _dims = ()

    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__()
        self.num_features, self.eps, self.momentum, self.affine, self.track_running_stats = num_features, eps, momentum, affine, track_running_stats
        self.weight = _const(num_features, True) if affine else None; self.bias = _const(num_features) if affine else None
        if track_running_stats:
            self.register_buffer('running_mean', zeros(num_features, dtype='float32')); self.register_buffer('running_var', ones(num_features, dtype='float32'))
            self.register_buffer('num_batches_tracked', zeros((), dtype='int64'))
        else: self.running_mean = self.running_var = None

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim not in self._dims: raise ValueError(f"{type(self).__name__} expects {' or '.join(map(str, self._dims))} axes, got {x.ndim}")
        if x.shape[1] != self.num_features: raise ValueError(f"{type(self).__name__}: expected {self.num_features} channels, got {x.shape[1]}")
        m = self.momentum; track = self.running_mean is not None
        if self.training and track:
            self.num_batches_tracked += 1
            if m is None: m = 1.0 / float(self.num_batches_tracked.item())
        return F.batch_norm(x, self.running_mean, self.running_var, self.weight, self.bias, self.training or not track, m, self.eps)

    def extra_repr(self): return f'{self.num_features}, eps={self.eps}, momentum={self.momentum}, affine={self.affine}'


class BatchNorm1d(_BatchNorm): _dims = (2, 3)
class BatchNorm2d(_BatchNorm): _dims = (4,)
class BatchNorm3d(_BatchNorm): _dims = (5,)


class LayerNorm(_WithBias):
    def __init__(self, normalized_shape, eps=1e-5, elementwise_affine=True, bias=True):
        super().__init__()
        self.normalized_shape = (normalized_shape,) if isinstance(normalized_shape, int) else tuple(normalized_shape); self.eps, self.elementwise_affine = eps, elementwise_affine
        self.weight = _const(self.normalized_shape, True) if elementwise_affine else None
        self.bias = _const(self.normalized_shape) if elementwise_affine and bias else None

    def forward(self, x: Tensor) -> Tensor: return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
    def extra_repr(self): return f'{self.normalized_shape}, eps={self.eps}, elementwise_affine={self.elementwise_affine}'


class RMSNorm(Module):
    def __init__(self, normalized_shape, eps: float = 1e-6, elementwise_affine: bool = True):
        super().__init__()
        self.normalized_shape = (normalized_shape,) if isinstance(normalized_shape, int) else tuple(normalized_shape); self.eps, self.elementwise_affine = eps, elementwise_affine
        self.weight = _const(self.normalized_shape, True) if elementwise_affine else None

    def forward(self, x: Tensor) -> Tensor: return F.rms_norm(x, self.normalized_shape, self.weight, self.eps)
    def extra_repr(self) -> str: return f"{self.normalized_shape}, eps={self.eps}, elementwise_affine={self.elementwise_affine}"
    def __repr__(self): return f'RMSNorm({self.extra_repr()})'


class GroupNorm(_WithBias):
    def __init__(self, num_groups: int, num_channels: int, eps: float = 1e-5, affine: bool = True):
        super().__init__()
        if num_channels % num_groups: raise ValueError(f"num_channels ({num_channels}) must be divisible by num_groups ({num_groups})")
        self.num_groups, self.num_channels, self.eps, self.affine = num_groups, num_channels, eps, affine
        self.weight = _const(num_channels, True) if affine else None; self.bias = _const(num_channels) if affine else None

    def forward(self, x: Tensor) -> Tensor: return F.group_norm(x, self.num_groups, self.weight, self.bias, self.eps)
    def extra_repr(self): return f'num_groups={self.num_groups}, num_channels={self.num_channels}, eps={self.eps}, affine={self.affine}'


class _InstanceNorm(_WithBias):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=False, track_running_stats=False):
        super().__init__()
        self.num_features, self.eps, self.momentum, self.affine, self.track_running_stats = num_features, eps, momentum, affine, track_running_stats
        self.weight = _const(num_features, True) if affine else None; self.bias = _const(num_features) if affine else None; self.running_mean = self.running_var = None
        if track_running_stats:
            self.register_buffer('running_mean', zeros(num_features, dtype='float32')); self.register_buffer('running_var', ones(num_features, dtype='float32'))

    def forward(self, x: Tensor) -> Tensor:
        return F.instance_norm(x, self.running_mean, self.running_var, self.weight, self.bias, self.training or self.running_mean is None, self.momentum, self.eps)

    def extra_repr(self): return f'{self.num_features}, eps={self.eps}, affine={self.affine}'


class InstanceNorm1d(_InstanceNorm): pass
class InstanceNorm2d(_InstanceNorm): pass
class InstanceNorm3d(_InstanceNorm): pass


class LocalResponseNorm(Module):
    def __init__(self, size: int, alpha=1e-4, beta=0.75, k=1.0):
        super().__init__(); self.size, self.alpha, self.beta, self.k = size, alpha, beta, k

    def forward(self, x: Tensor) -> Tensor: return F.local_response_norm(x, self.size, self.alpha, self.beta, self.k)


# ── dropout ───────────────────────────────────────────────────────────────────

class _Dropout(Module):
    _f = staticmethod(F.dropout)

    def __init__(self, p: float = 0.5, inplace: bool = False):
        super().__init__(); F._check_p(p); self.p, self.inplace = p, inplace

    def forward(self, x: Tensor) -> Tensor: return self._f(x, self.p, self.training)
    def __repr__(self): return f'{type(self).__name__}(p={self.p})'


class Dropout(_Dropout): pass
class Dropout1d(_Dropout): _f = staticmethod(F.dropout2d)
class Dropout2d(_Dropout): _f = staticmethod(F.dropout2d)
class Dropout3d(_Dropout): _f = staticmethod(F.dropout2d)
class AlphaDropout(_Dropout): _f = staticmethod(F.alpha_dropout)


# ── embedding ─────────────────────────────────────────────────────────────────

class Embedding(Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx=None, max_norm=None, norm_type=2.0, scale_grad_by_freq=False):
        super().__init__()
        self.num_embeddings, self.embedding_dim, self.max_norm, self.norm_type, self.scale_grad_by_freq = num_embeddings, embedding_dim, max_norm, norm_type, scale_grad_by_freq
        self.padding_idx = padding_idx if padding_idx is None or padding_idx >= 0 else num_embeddings + padding_idx
        self.weight = _normal((num_embeddings, embedding_dim), 0.02)
        if self.padding_idx is not None: self.weight._data[self.padding_idx] = 0.0

    def forward(self, indices: Tensor) -> Tensor:
        return F.embedding(indices, self.weight, self.padding_idx, self.max_norm, self.norm_type, self.scale_grad_by_freq)

    def __repr__(self): return f'Embedding({self.num_embeddings}, {self.embedding_dim})'


class EmbeddingBag(Module):
    """Sum, mean or maximum of the embeddings in a bag: the rows of a 2-d x, or the parts of a 1-d x that start at offsets."""
    def __init__(self, num_embeddings: int, embedding_dim: int, mode: str = 'mean', padding_idx=None):
        super().__init__()
        self.num_embeddings, self.embedding_dim, self.mode, self.padding_idx = num_embeddings, embedding_dim, mode, padding_idx
        self.weight = _normal((num_embeddings, embedding_dim), math.sqrt(1.0 / num_embeddings))

    def forward(self, x, offsets=None):
        if x.ndim == 2: return F.embedding_bag(x, self.weight, self.mode, padding_idx=self.padding_idx)
        at = [int(v) for v in (_o._nd(offsets).to_flat_list() if isinstance(offsets, Tensor) else offsets or [0])] + [x.shape[0]]
        empty = Tensor(zeros((1, self.embedding_dim), dtype='float32'))
        return F._cat([F.embedding_bag(x.narrow(0, a, b - a).unsqueeze(0), self.weight, self.mode, padding_idx=self.padding_idx) if b > a else empty for a, b in zip(at, at[1:])], 0)


# ── three-dimensional and adaptive pooling (the others are in nn.pooling) ─────

from vectorphile.nn.pooling import (MaxPool3d, AvgPool3d, AdaptiveAvgPool3d, AdaptiveMaxPool1d, AdaptiveMaxPool3d)  # noqa: E402,F401


# ── resampling and rearranging ────────────────────────────────────────────────

class Upsample(Module):
    def __init__(self, size=None, scale_factor=None, mode='nearest', align_corners=False):
        super().__init__(); self.size, self.scale_factor, self.mode, self.align_corners = size, scale_factor, mode, align_corners

    def forward(self, x: Tensor) -> Tensor: return F.interpolate(x, self.size, self.scale_factor, self.mode, self.align_corners)


class UpsamplingNearest2d(Upsample):
    def __init__(self, size=None, scale_factor=None): super().__init__(size, scale_factor, 'nearest')


class UpsamplingBilinear2d(Upsample):
    def __init__(self, size=None, scale_factor=None): super().__init__(size, scale_factor, 'bilinear', True)


class PixelShuffle(Module):
    """(N, C r^2, H, W) -> (N, C, H r, W r)"""
    def __init__(self, upscale_factor: int): super().__init__(); self.r = upscale_factor
    def forward(self, x: Tensor) -> Tensor: return F.pixel_shuffle(x, self.r)


class PixelUnshuffle(Module):
    """(N, C, H r, W r) -> (N, C r^2, H, W)"""
    def __init__(self, downscale_factor: int): super().__init__(); self.r = downscale_factor
    def forward(self, x: Tensor) -> Tensor: return F.pixel_unshuffle(x, self.r)


class ChannelShuffle(Module):
    def __init__(self, groups: int): super().__init__(); self.groups = groups
    def forward(self, x: Tensor) -> Tensor: return F.channel_shuffle(x, self.groups)


class Unfold(Module):
    """Sliding blocks of (N, C, H, W) as columns: (N, C kH kW, L)."""
    def __init__(self, kernel_size, dilation=1, padding=0, stride=1):
        super().__init__(); self.kernel_size, self.dilation, self.padding, self.stride = (F._tup(v, 2) for v in (kernel_size, dilation, padding, stride))

    def forward(self, x: Tensor) -> Tensor: return F.unfold(x, self.kernel_size, self.dilation, self.padding, self.stride)


class Fold(Module):
    """Sum of sliding blocks: the transpose of Unfold."""
    def __init__(self, output_size, kernel_size, dilation=1, padding=0, stride=1):
        super().__init__(); self.output_size, self.kernel_size, self.dilation, self.padding, self.stride = (F._tup(v, 2) for v in (output_size, kernel_size, dilation, padding, stride))

    def forward(self, x: Tensor) -> Tensor: return F.fold(x, self.output_size, self.kernel_size, self.dilation, self.padding, self.stride)


class Unflatten(Module):
    def __init__(self, dim: int, unflattened_size): super().__init__(); self.dim, self.unflattened_size = dim, tuple(unflattened_size)
    def forward(self, x: Tensor) -> Tensor: return F.unflatten(x, self.dim, self.unflattened_size)


class _Pad(Module):
    _n = 2; _mode = 'constant'

    def __init__(self, padding, value: float = 0.0):
        super().__init__(); self.pad = (padding,) * (2 * self._n) if isinstance(padding, int) else tuple(padding); self.value = value

    def forward(self, x: Tensor) -> Tensor: return F.pad(x, self.pad, self._mode, self.value)
    def __repr__(self): return f'{type(self).__name__}({self.pad})'


class ConstantPad1d(_Pad): _n = 1
class ConstantPad2d(_Pad): pass
class ConstantPad3d(_Pad): _n = 3
class ZeroPad1d(_Pad): _n = 1
class ZeroPad2d(_Pad): pass
class ZeroPad3d(_Pad): _n = 3
class ReflectionPad1d(_Pad): _n = 1; _mode = 'reflect'
class ReflectionPad2d(_Pad): _mode = 'reflect'
class ReflectionPad3d(_Pad): _n = 3; _mode = 'reflect'
class ReplicationPad1d(_Pad): _n = 1; _mode = 'replicate'
class ReplicationPad2d(_Pad): _mode = 'replicate'
class ReplicationPad3d(_Pad): _n = 3; _mode = 'replicate'
class CircularPad1d(_Pad): _n = 1; _mode = 'circular'
class CircularPad2d(_Pad): _mode = 'circular'
class CircularPad3d(_Pad): _n = 3; _mode = 'circular'
