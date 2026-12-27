"""Quantization-Aware Training (QAT) for vectorphile.

Simulates quantization in the forward pass using fake-quantize ops with
straight-through estimators (STE) for gradient flow. After QAT training,
convert_qat() replaces fake-quantize layers with real integer weights.

Usage::

    from vectorphile.nn.qat import prepare_qat, convert_qat

    model = MyModel()
    model = prepare_qat(model, weight_bits=8, act_bits=8)
    # ... train model ...
    model = convert_qat(model)   # now uses INT8 weights
"""
from __future__ import annotations
import math as _math
from typing import Tuple

import vectorphile as vp
from vectorphile.nn import functional as F
from vectorphile.nn.module import Module
from vectorphile.nn.parameter import Parameter
from vectorphile.core.tensor import Tensor


# ── Observer ──────────────────────────────────────────────────────────────────

class MovingAverageMinMaxObserver(Module):
    """Track min/max of activations with an EMA (updated in training mode only)."""

    def __init__(self, momentum: float = 0.01):
        super().__init__()
        self.momentum = momentum
        self._min: float = float('inf')
        self._max: float = float('-inf')
        self._initialized = False

    def forward(self, x: Tensor) -> Tensor:
        if self.training or not self._initialized:
            with vp.no_grad():
                x_min, x_max = float(x.min().item()), float(x.max().item())
            if not self._initialized:
                self._min, self._max, self._initialized = x_min, x_max, True
            else:
                self._min = (1 - self.momentum) * self._min + self.momentum * x_min
                self._max = (1 - self.momentum) * self._max + self.momentum * x_max
        return x

    def get_scale_zp(self, bits: int = 8) -> Tuple[float, int]:
        """(scale, zero_point) for signed affine quantisation of the observed range."""
        q_min, q_max = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
        r_min = min(self._min if self._initialized else -1.0, 0.0)
        r_max = max(self._max if self._initialized else 1.0, 0.0)
        scale = max((r_max - r_min) / (q_max - q_min), 1e-9)
        zero_point = int(max(q_min, min(q_max, round(q_min - r_min / scale))))
        return scale, zero_point


# ── FakeQuantize ──────────────────────────────────────────────────────────────

def fake_quantize(x: Tensor, scale, zero_point, q_min: int, q_max: int) -> Tensor:
    """Quantise → dequantise with a straight-through gradient inside [q_min, q_max]
    (the gradient is zero where x was clipped, as in torch.fake_quantize)."""
    q = vp.round((x / scale + zero_point).detach())
    qc = vp.clamp(q, q_min, q_max)
    deq = (qc - zero_point) * scale
    inside = ((q >= q_min) & (q <= q_max)).float()
    return x * inside + (deq - x * inside).detach()


class FakeQuantize(Module):
    """Simulated quantisation in the forward pass, straight-through backward.

    Args:
        bits: bit-width (8, 4, ...)
        symmetric: zero_point = 0 with a range symmetric about 0 (weights), or
            affine with a tracked min/max (activations)
        per_channel: a separate scale per slice of ``channel_axis`` (weights)
        channel_axis: the output-channel axis for per_channel
    """

    def __init__(self, bits: int = 8, symmetric: bool = True,
                 per_channel: bool = False, channel_axis: int = 0):
        super().__init__()
        self.bits = bits
        self.symmetric = symmetric
        self.per_channel = per_channel
        self.channel_axis = channel_axis
        self.observer = MovingAverageMinMaxObserver()
        self.enabled = True

    def qparams(self, x: Tensor):
        q_min, q_max = -(2 ** (self.bits - 1)), 2 ** (self.bits - 1) - 1
        with vp.no_grad():
            if self.symmetric:
                if self.per_channel:
                    ax = self.channel_axis % x.ndim
                    dims = tuple(i for i in range(x.ndim) if i != ax)
                    amax = vp.amax(x.abs(), dim=dims, keepdim=True) if dims else x.abs()
                else:
                    amax = x.abs().max()
                scale = vp.clamp(amax / q_max, min=1e-9)
                return scale, 0.0, -q_max, q_max
            self.observer(x)
            scale, zp = self.observer.get_scale_zp(self.bits)
            return scale, float(zp), q_min, q_max

    def forward(self, x: Tensor) -> Tensor:
        if not self.enabled:
            return x
        scale, zp, q_min, q_max = self.qparams(x)
        return fake_quantize(x, scale, zp, q_min, q_max)


# ── QAT-aware layers ──────────────────────────────────────────────────────────

class QATLinear(Module):
    """Linear layer (weight (out, in)) with fake-quantised weights and outputs."""

    def __init__(self, in_features: int, out_features: int,
                 weight_bits: int = 8, act_bits: int = 8, bias: bool = True):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        k = 1.0 / _math.sqrt(in_features)
        self.weight = Parameter((vp.rand(out_features, in_features) * 2 - 1) * k)
        self.bias = Parameter(vp.zeros(out_features)) if bias else None
        self.weight_fq = FakeQuantize(bits=weight_bits, symmetric=True, per_channel=True)
        self.act_fq = FakeQuantize(bits=act_bits, symmetric=False)

    @property
    def _bias(self):
        return self.bias

    def forward(self, x: Tensor) -> Tensor:
        return self.act_fq(F.linear(x, self.weight_fq(self.weight), self.bias))


class QATConv2d(Module):
    """Conv2d with fake-quantised weights and outputs."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size=3,
                 stride=1, padding=1, weight_bits: int = 8, act_bits: int = 8,
                 bias: bool = True, dilation=1, groups: int = 1):
        super().__init__()
        kh, kw = (kernel_size, kernel_size) if isinstance(kernel_size, int) else tuple(kernel_size)
        self.stride, self.padding, self.dilation, self.groups = stride, padding, dilation, groups
        k = 1.0 / _math.sqrt(in_channels // groups * kh * kw)
        self.weight = Parameter((vp.rand(out_channels, in_channels // groups, kh, kw) * 2 - 1) * k)
        self.bias = Parameter(vp.zeros(out_channels)) if bias else None
        self.weight_fq = FakeQuantize(bits=weight_bits, symmetric=True, per_channel=True)
        self.act_fq = FakeQuantize(bits=act_bits, symmetric=False)

    @property
    def _bias(self):
        return self.bias

    def forward(self, x: Tensor) -> Tensor:
        out = F.conv2d(x, self.weight_fq(self.weight), self.bias, self.stride, self.padding,
                       self.dilation, self.groups)
        return self.act_fq(out)


# ── Model preparation and conversion ─────────────────────────────────────────

def prepare_qat(model: Module, weight_bits: int = 8, act_bits: int = 8) -> Module:
    """Replace every Linear and Conv2d in ``model`` with its QAT version, keeping weights.

    Returns the same model object (mutated).
    """
    from vectorphile.nn.layers import Linear, Conv2d
    for name, module in list(model._modules.items()):
        if isinstance(module, Linear):
            out_f, in_f = module.weight.shape
            q = QATLinear(in_f, out_f, weight_bits, act_bits, bias=module.bias is not None)
        elif isinstance(module, Conv2d) and not isinstance(getattr(module, 'padding', 0), str):
            oc, icg, kh, kw = module.weight.shape
            g = getattr(module, 'groups', 1)
            q = QATConv2d(icg * g, oc, (kh, kw), stride=module.stride, padding=module.padding,
                          weight_bits=weight_bits, act_bits=act_bits, bias=module.bias is not None,
                          dilation=getattr(module, 'dilation', 1), groups=g)
        else:
            if module is not None:
                prepare_qat(module, weight_bits, act_bits)
            continue
        with vp.no_grad():
            q.weight.copy_(module.weight)
            if module.bias is not None:
                q.bias.copy_(module.bias)
        setattr(model, name, q)
    return model


def convert_qat(model: Module) -> Module:
    """Freeze QAT layers: store the quantised weight values and disable fake-quant."""
    for module in model.modules():
        if isinstance(module, (QATLinear, QATConv2d)):
            with vp.no_grad():
                module.weight.copy_(module.weight_fq(module.weight))
            module.weight_fq.enabled = False
            module.act_fq.enabled = False
    return model


__all__ = ['MovingAverageMinMaxObserver', 'FakeQuantize', 'fake_quantize',
           'QATLinear', 'QATConv2d', 'prepare_qat', 'convert_qat']
