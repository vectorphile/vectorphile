"""Weight initialization (torch.nn.init). Values come from the native generator (seeded by manual_seed) and are written
into the tensor in place; every function returns the tensor."""
from __future__ import annotations
import math
import random as _random
from vectorphile._core.ndarray import NDArray, array as _array
from vectorphile.core.tensor import Tensor


def _prod(shape):
    r = 1
    for s in shape: r *= s
    return r


def _fill(n, mode, a, b):
    from vectorphile.nn.layers import _random as _r
    return _r((n,), mode, a, b)


def _put(tensor, nd):
    """Write the float32 values nd (any shape with the same size) into tensor, keeping its dtype and device."""
    d = tensor._data if isinstance(tensor, Tensor) else tensor
    shape = tuple(d.shape); nd = nd.reshape(shape)
    if str(d.dtype) != 'float32': nd = nd.astype(str(d.dtype))
    if type(d) is NDArray: d[...] = nd
    elif hasattr(type(d), 'from_nd'): tensor._data = type(d).from_nd(nd, d.device)
    else: tensor._data = nd
    return tensor


def _calculate_fan(tensor):
    if tensor.ndim < 2:
        raise ValueError('Fan in and fan out can not be computed for tensor with fewer than 2 dimensions')
    rf = _prod(tensor.shape[2:]) if tensor.ndim > 2 else 1
    return tensor.shape[1] * rf, tensor.shape[0] * rf


_calculate_fan_in_and_fan_out = _calculate_fan


def _calculate_correct_fan(tensor, mode):
    mode = mode.lower()
    if mode not in ('fan_in', 'fan_out'): raise ValueError(f'Mode {mode} not supported, please use one of fan_in, fan_out')
    fi, fo = _calculate_fan(tensor)
    return fi if mode == 'fan_in' else fo


def calculate_gain(nonlinearity: str, param=None) -> float:
    lin = ('linear', 'conv1d', 'conv2d', 'conv3d', 'conv_transpose1d', 'conv_transpose2d', 'conv_transpose3d', 'sigmoid')
    if nonlinearity in lin: return 1.0
    if nonlinearity == 'tanh': return 5.0 / 3
    if nonlinearity == 'relu': return math.sqrt(2.0)
    if nonlinearity == 'leaky_relu':
        slope = 0.01 if param is None else float(param)
        return math.sqrt(2.0 / (1 + slope ** 2))
    if nonlinearity == 'selu': return 3.0 / 4
    raise ValueError(f'Unsupported nonlinearity {nonlinearity}')


def uniform_(tensor, a=0.0, b=1.0, generator=None):
    return _put(tensor, _fill(_prod(tensor.shape), 0, float(a), float(b) - float(a)))


def normal_(tensor, mean=0.0, std=1.0, generator=None):
    return _put(tensor, _fill(_prod(tensor.shape), 1, float(mean), float(std)))


def trunc_normal_(tensor, mean=0.0, std=1.0, a=-2.0, b=2.0, generator=None):
    """Normal(mean, std) values redrawn until they lie in [a, b]."""
    n = _prod(tensor.shape); mean, std, a, b = map(float, (mean, std, a, b))
    nd = _fill(n, 1, mean, std)
    lo, hi = float(nd.min()) if n else 0.0, float(nd.max()) if n else 0.0
    if n and (lo < a or hi > b):                                   # only then walk the values
        vals = nd.to_flat_list(); bad = [i for i, v in enumerate(vals) if not a <= v <= b]; tries = 0
        while bad and tries < 100:
            keep = []
            for i, v in zip(bad, _fill(len(bad), 1, mean, std).to_flat_list()):
                if a <= v <= b: vals[i] = v
                else: keep.append(i)
            bad = keep; tries += 1
        for i in bad: vals[i] = min(b, max(a, vals[i]))
        nd = _array(vals, dtype='float32')
    return _put(tensor, nd)


def constant_(tensor, val):
    d = tensor._data if isinstance(tensor, Tensor) else tensor
    if type(d) is NDArray: d[...] = float(val); return tensor
    from vectorphile._core.ndarray import full
    return _put(tensor, full(tuple(d.shape), float(val), dtype='float32'))


def zeros_(tensor): return constant_(tensor, 0.0)
def ones_(tensor): return constant_(tensor, 1.0)


def eye_(tensor):
    if tensor.ndim != 2: raise ValueError('Only tensors with 2 dimensions are supported')
    from vectorphile._core.ndarray import eye
    return _put(tensor, eye(tensor.shape[0], tensor.shape[1], dtype='float32'))


def dirac_(tensor, groups=1):
    if tensor.ndim not in (3, 4, 5): raise ValueError('Only tensors with 3, 4, or 5 dimensions are supported')
    sh = tuple(tensor.shape)
    if sh[0] % groups: raise ValueError('dim 0 must be divisible by groups')
    out_g = sh[0] // groups; m = min(out_g, sh[1])
    vals = [0.0] * _prod(sh); strides = []; s = 1
    for d in reversed(sh): strides.insert(0, s); s *= d
    centre = sum((k // 2) * strides[2 + i] for i, k in enumerate(sh[2:]))
    for g in range(groups):
        for d in range(m):
            vals[(g * out_g + d) * strides[0] + d * strides[1] + centre] = 1.0
    return _put(tensor, _array(vals, dtype='float32'))


def xavier_uniform_(tensor, gain=1.0, generator=None):
    fi, fo = _calculate_fan(tensor)
    bound = math.sqrt(3.0) * gain * math.sqrt(2.0 / float(fi + fo))
    return uniform_(tensor, -bound, bound)


def xavier_normal_(tensor, gain=1.0, generator=None):
    fi, fo = _calculate_fan(tensor)
    return normal_(tensor, 0.0, gain * math.sqrt(2.0 / float(fi + fo)))


def kaiming_uniform_(tensor, a=0, mode='fan_in', nonlinearity='leaky_relu', generator=None):
    if 0 in tuple(tensor.shape): return tensor
    bound = math.sqrt(3.0) * calculate_gain(nonlinearity, a) / math.sqrt(_calculate_correct_fan(tensor, mode))
    return uniform_(tensor, -bound, bound)


def kaiming_normal_(tensor, a=0, mode='fan_in', nonlinearity='leaky_relu', generator=None):
    if 0 in tuple(tensor.shape): return tensor
    return normal_(tensor, 0.0, calculate_gain(nonlinearity, a) / math.sqrt(_calculate_correct_fan(tensor, mode)))


def orthogonal_(tensor, gain=1.0, generator=None):
    if tensor.ndim < 2: raise ValueError('Only tensors with 2 or more dimensions are supported')
    rows = tensor.shape[0]; cols = _prod(tensor.shape[1:])
    if rows * cols == 0: return tensor
    from vectorphile import linalg
    flat = _fill(rows * cols, 1, 0.0, 1.0).reshape((rows, cols)).astype('float64')
    if rows < cols: flat = flat.T.copy()
    q, r = linalg.qr(Tensor(flat))
    q, r = (t._data if isinstance(t, Tensor) else t for t in (q, r))
    d = _array([1.0 if s >= 0 else -1.0 for s in r.diagonal().to_flat_list()], dtype='float64')
    q = q * d.reshape((1, -1))
    if rows < cols: q = q.T
    return _put(tensor, (q * float(gain)).astype('float32').copy())


def sparse_(tensor, sparsity, std=0.01, generator=None):
    if tensor.ndim != 2: raise ValueError('Only tensors with 2 dimensions are supported')
    rows, cols = tensor.shape
    vals = _fill(rows * cols, 1, 0.0, float(std)).to_flat_list()
    nz = int(math.ceil(sparsity * rows))
    for c in range(cols):
        for r in _random.sample(range(rows), min(nz, rows)): vals[r * cols + c] = 0.0
    return _put(tensor, _array(vals, dtype='float32'))


def lecun_normal_(tensor):
    """LeCun normal: N(0, 1/fan_in), the initialisation self-normalising (SELU) networks need."""
    fi, _ = _calculate_fan(tensor)
    return normal_(tensor, 0.0, math.sqrt(1.0 / fi) if fi > 0 else 1.0)


def lecun_uniform_(tensor):
    fi, _ = _calculate_fan(tensor)
    lim = math.sqrt(3.0 / fi) if fi > 0 else 1.0
    return uniform_(tensor, -lim, lim)


def variance_scaling_(tensor, scale=1.0, mode='fan_in', distribution='truncated_normal'):
    """Keras variance scaling; mode fan_in, fan_out or fan_avg, distribution truncated_normal, normal or uniform."""
    fi, fo = _calculate_fan(tensor)
    n = fi if mode == 'fan_in' else fo if mode == 'fan_out' else (fi + fo) / 2.0
    std = math.sqrt(scale / max(n, 1e-8))
    if distribution == 'uniform':
        lim = math.sqrt(3.0) * std
        return uniform_(tensor, -lim, lim)
    if distribution in ('normal', 'untruncated_normal'):
        return normal_(tensor, 0.0, std)
    std /= .87962566103423978                                     # the standard deviation of a unit normal truncated to [-2, 2]
    return trunc_normal_(tensor, 0.0, std, -2 * std, 2 * std)


def glorot_uniform_(tensor): return xavier_uniform_(tensor)
def glorot_normal_(tensor): return xavier_normal_(tensor)
def he_uniform_(tensor, a=0.0): return kaiming_uniform_(tensor, a=a, nonlinearity='relu')
def he_normal_(tensor, a=0.0): return kaiming_normal_(tensor, a=a, nonlinearity='relu')


# old torch spellings
uniform, normal, constant, xavier_uniform, xavier_normal, kaiming_uniform, kaiming_normal, orthogonal, sparse, eye, dirac = (
    uniform_, normal_, constant_, xavier_uniform_, xavier_normal_, kaiming_uniform_, kaiming_normal_, orthogonal_, sparse_, eye_, dirac_)
