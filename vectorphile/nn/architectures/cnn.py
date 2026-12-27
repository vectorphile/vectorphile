"""Convolutional networks: LeNet-5, VGG, ResNet, DenseNet, MobileNetV2, EfficientNet, ConvNeXt.

Built from vectorphile.nn layers (convolutions, batch norm, pooling), so they run on the C kernels
and gradients reach every weight. Inputs are (N, C, H, W).
"""
from __future__ import annotations

import math as _math
from typing import Dict, List, Optional

import vectorphile as vp
import vectorphile.nn as nn
import vectorphile.nn.functional as F
from vectorphile.core.tensor import Tensor
from vectorphile.nn.module import Module


def _act(name: str, x: Tensor) -> Tensor:
    if name == 'relu':
        return F.relu(x)
    if name == 'silu':
        return F.silu(x)
    if name == 'relu6':
        return F.relu6(x)
    if name == 'gelu':
        return F.gelu(x)
    return x


def _gap(x: Tensor) -> Tensor:
    """Global average pooling: (N, C, H, W) -> (N, C)."""
    return x.mean(dim=(2, 3))


def _linspace_flat(start, stop, n):
    if n <= 1:
        return [start]
    return [start + (stop - start) * i / (n - 1) for i in range(n)]


class ConvBNReLU(Module):
    """Conv2d → BatchNorm2d → activation ('relu', 'silu', 'relu6', 'gelu' or 'none')."""

    def __init__(self, in_c: int, out_c: int, kernel_size: int = 3, stride: int = 1, padding: int = 1,
                 groups: int = 1, bias: bool = False, activation: str = 'relu'):
        super().__init__()
        self.stride, self.padding, self.activation = stride, padding, activation
        self.conv = nn.Conv2d(in_c, out_c, kernel_size, stride=stride, padding=padding, groups=groups, bias=bias)
        self.bn = nn.BatchNorm2d(out_c)

    @property
    def weight(self):
        return self.conv.weight

    def forward(self, x: Tensor) -> Tensor:
        return _act(self.activation, self.bn(self.conv(x)))


# ── LeNet-5 ───────────────────────────────────────────────────────────────────

class LeNet5(Module):
    """LeNet-5 — LeCun et al. 1998, for 32x32 inputs: two 5x5 conv + max-pool stages and three dense layers."""

    def __init__(self, num_classes: int = 10, in_channels: int = 1):
        super().__init__()
        self.c1 = nn.Conv2d(in_channels, 6, 5)
        self.c3 = nn.Conv2d(6, 16, 5)
        self.f5 = nn.Linear(400, 120)
        self.f6 = nn.Linear(120, 84)
        self.out = nn.Linear(84, num_classes)

    def forward(self, x: Tensor) -> Tensor:
        x = F.max_pool2d(F.relu(self.c1(x)), 2, 2)
        x = F.max_pool2d(F.relu(self.c3(x)), 2, 2)
        x = x.reshape(x.shape[0], -1)
        return self.out(F.relu(self.f6(F.relu(self.f5(x)))))


# ── VGG ───────────────────────────────────────────────────────────────────────

class VGGBlock(Module):
    def __init__(self, in_c: int, out_c: int, num_convs: int):
        super().__init__()
        self.convs = nn.ModuleList([ConvBNReLU(in_c if i == 0 else out_c, out_c) for i in range(num_convs)])

    def forward(self, x: Tensor) -> Tensor:
        for conv in self.convs:
            x = conv(x)
        return F.max_pool2d(x, 2, 2)


class VGG(Module):
    """VGG — Simonyan & Zisserman 2014 (with batch norm). Configurations: vgg11, vgg13, vgg16, vgg19."""

    CFGS: Dict = {
        'vgg11': [64, 'M', 128, 'M', 256, 256, 'M', 512, 512, 'M', 512, 512, 'M'],
        'vgg13': [64, 64, 'M', 128, 128, 'M', 256, 256, 'M', 512, 512, 'M', 512, 512, 'M'],
        'vgg16': [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 'M', 512, 512, 512, 'M', 512, 512, 512, 'M'],
        'vgg19': [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 256, 'M', 512, 512, 512, 512, 'M', 512, 512, 512, 512, 'M'],
    }

    def __init__(self, name: str = 'vgg16', num_classes: int = 1000, in_channels: int = 3, dropout: float = 0.5):
        super().__init__()
        self._cfg = self.CFGS[name]
        layers, in_c = [], in_channels
        for v in self._cfg:
            if v != 'M':
                layers.append(ConvBNReLU(in_c, int(v)))
                in_c = int(v)
        self.features = nn.ModuleList(layers)
        self.dropout = dropout
        self.fc1 = nn.Linear(512 * 7 * 7, 4096)
        self.fc2 = nn.Linear(4096, 4096)
        self.fc3 = nn.Linear(4096, num_classes)

    def forward(self, x: Tensor) -> Tensor:
        i = 0
        for v in self._cfg:
            if v == 'M':
                x = F.max_pool2d(x, 2, 2)
            else:
                x = self.features[i](x)
                i += 1
        x = F.adaptive_avg_pool2d(x, (7, 7)).reshape(x.shape[0], -1)
        x = F.dropout(F.relu(self.fc1(x)), self.dropout, self.training)
        x = F.dropout(F.relu(self.fc2(x)), self.dropout, self.training)
        return self.fc3(x)


# ── ResNet ────────────────────────────────────────────────────────────────────

class BasicBlock(Module):
    """ResNet basic block (two 3x3 convolutions). ResNet-18/34."""
    expansion = 1

    def __init__(self, in_c: int, out_c: int, stride: int = 1):
        super().__init__()
        self.conv1 = ConvBNReLU(in_c, out_c, 3, stride, 1)
        self.conv2 = ConvBNReLU(out_c, out_c, 3, 1, 1, activation='none')
        self.downsample = ConvBNReLU(in_c, out_c, 1, stride, 0, activation='none') if (stride != 1 or in_c != out_c) else None

    def forward(self, x: Tensor) -> Tensor:
        idn = self.downsample(x) if self.downsample is not None else x
        return F.relu(self.conv2(self.conv1(x)) + idn)


class Bottleneck(Module):
    """ResNet bottleneck block (1x1 → 3x3 → 1x1, 4x expansion). ResNet-50/101/152."""
    expansion = 4

    def __init__(self, in_c: int, mid_c: int, stride: int = 1):
        super().__init__()
        out_c = mid_c * 4
        self.conv1 = ConvBNReLU(in_c, mid_c, 1, 1, 0)
        self.conv2 = ConvBNReLU(mid_c, mid_c, 3, stride, 1)
        self.conv3 = ConvBNReLU(mid_c, out_c, 1, 1, 0, activation='none')
        self.downsample = ConvBNReLU(in_c, out_c, 1, stride, 0, activation='none') if (stride != 1 or in_c != out_c) else None

    def forward(self, x: Tensor) -> Tensor:
        idn = self.downsample(x) if self.downsample is not None else x
        return F.relu(self.conv3(self.conv2(self.conv1(x))) + idn)


class ResNet(Module):
    """ResNet — He et al. 2015. Depths 18, 34, 50, 101, 152."""

    CONFIGS = {
        18:  (BasicBlock, [2, 2, 2, 2],  64),
        34:  (BasicBlock, [3, 4, 6, 3],  64),
        50:  (Bottleneck, [3, 4, 6, 3],  64),
        101: (Bottleneck, [3, 4, 23, 3], 64),
        152: (Bottleneck, [3, 8, 36, 3], 64),
    }

    def __init__(self, depth: int = 50, num_classes: int = 1000, in_channels: int = 3):
        super().__init__()
        block_cls, layers, base = self.CONFIGS[depth]
        self.in_c = 64
        self.stem_conv = ConvBNReLU(in_channels, 64, 7, 2, 3)
        self.layer1 = self._make_layer(block_cls, base, layers[0], 1)
        self.layer2 = self._make_layer(block_cls, base * 2, layers[1], 2)
        self.layer3 = self._make_layer(block_cls, base * 4, layers[2], 2)
        self.layer4 = self._make_layer(block_cls, base * 8, layers[3], 2)
        self.fc = nn.Linear(base * 8 * block_cls.expansion, num_classes)

    def _make_layer(self, block_cls, out_c: int, num_blocks: int, stride: int) -> nn.ModuleList:
        blocks = []
        for i in range(num_blocks):
            blocks.append(block_cls(self.in_c, out_c, stride if i == 0 else 1))
            self.in_c = out_c * block_cls.expansion
        return nn.ModuleList(blocks)

    def forward(self, x: Tensor) -> Tensor:
        x = F.max_pool2d(self.stem_conv(x), 3, 2, padding=1)
        for layer in (self.layer1, self.layer2, self.layer3, self.layer4):
            for block in layer:
                x = block(x)
        return self.fc(_gap(x))


# ── DenseNet ──────────────────────────────────────────────────────────────────

class DenseLayer(Module):
    """DenseNet layer: BN-ReLU-Conv(1x1) → BN-ReLU-Conv(3x3), output concatenated to the input."""

    def __init__(self, in_c: int, growth_rate: int, bn_size: int = 4):
        super().__init__()
        inter = bn_size * growth_rate
        self.bn1 = nn.BatchNorm2d(in_c)
        self.conv1 = nn.Conv2d(in_c, inter, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(inter)
        self.conv2 = nn.Conv2d(inter, growth_rate, 3, padding=1, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        new = self.conv2(F.relu(self.bn2(self.conv1(F.relu(self.bn1(x))))))
        return vp.cat([x, new], dim=1)


class DenseBlock(Module):
    def __init__(self, num_layers: int, in_c: int, growth_rate: int):
        super().__init__()
        self.layers = nn.ModuleList([DenseLayer(in_c + i * growth_rate, growth_rate) for i in range(num_layers)])
        self.out_channels = in_c + num_layers * growth_rate

    def forward(self, x: Tensor) -> Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class Transition(Module):
    """BN-ReLU-Conv(1x1) then 2x2 average pooling."""

    def __init__(self, in_c: int, out_c: int):
        super().__init__()
        self.bn = nn.BatchNorm2d(in_c)
        self.conv = nn.Conv2d(in_c, out_c, 1, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return F.avg_pool2d(self.conv(F.relu(self.bn(x))), 2, 2)


class DenseNet(Module):
    """DenseNet — Huang et al. 2016. Depths 121, 169, 201, 264."""

    CONFIGS = {121: [6, 12, 24, 16], 169: [6, 12, 32, 32], 201: [6, 12, 48, 32], 264: [6, 12, 64, 48]}

    def __init__(self, depth: int = 121, num_classes: int = 1000, growth_rate: int = 32, init_features: int = 64,
                 in_channels: int = 3):
        super().__init__()
        cfg = self.CONFIGS[depth]
        self.stem = ConvBNReLU(in_channels, init_features, 7, 2, 3)
        blocks, trans, c = [], [], init_features
        for i, n in enumerate(cfg):
            b = DenseBlock(n, c, growth_rate)
            blocks.append(b)
            c = b.out_channels
            if i != len(cfg) - 1:
                trans.append(Transition(c, c // 2))
                c //= 2
        self.dense_blocks = nn.ModuleList(blocks)
        self.transitions = nn.ModuleList(trans)
        self.final_bn = nn.BatchNorm2d(c)
        self.fc = nn.Linear(c, num_classes)

    def forward(self, x: Tensor) -> Tensor:
        x = F.max_pool2d(self.stem(x), 3, 2, padding=1)
        for i, block in enumerate(self.dense_blocks):
            x = block(x)
            if i < len(self.transitions):
                x = self.transitions[i](x)
        return self.fc(_gap(F.relu(self.final_bn(x))))


# ── MobileNetV2 ───────────────────────────────────────────────────────────────

class InvertedResidual(Module):
    """MobileNetV2 inverted residual: 1x1 expand (ReLU6) → 3x3 depthwise (ReLU6) → 1x1 linear projection."""

    def __init__(self, in_c: int, out_c: int, stride: int, expand_ratio: int, kernel_size: int = 3,
                 activation: str = 'relu6'):
        super().__init__()
        hidden = in_c * expand_ratio
        self.use_res = stride == 1 and in_c == out_c
        layers = []
        if expand_ratio != 1:
            layers.append(ConvBNReLU(in_c, hidden, 1, 1, 0, activation=activation))
        layers.append(ConvBNReLU(hidden, hidden, kernel_size, stride, kernel_size // 2, groups=hidden, activation=activation))
        layers.append(ConvBNReLU(hidden, out_c, 1, 1, 0, activation='none'))
        self.layers = nn.ModuleList(layers)

    def forward(self, x: Tensor) -> Tensor:
        out = x
        for layer in self.layers:
            out = layer(out)
        return x + out if self.use_res else out


class MobileNetV2(Module):
    """MobileNetV2 — Sandler et al. 2018."""

    _SETTINGS = [(1, 16, 1, 1), (6, 24, 2, 2), (6, 32, 3, 2), (6, 64, 4, 2), (6, 96, 3, 1), (6, 160, 3, 2), (6, 320, 1, 1)]

    def __init__(self, num_classes: int = 1000, width_mult: float = 1.0, in_channels: int = 3, dropout: float = 0.2):
        super().__init__()
        c_in = int(32 * width_mult)
        self.stem = ConvBNReLU(in_channels, c_in, 3, 2, 1, activation='relu6')
        blocks = []
        for t, c, n, s in self._SETTINGS:
            c_out = int(c * width_mult)
            for i in range(n):
                blocks.append(InvertedResidual(c_in, c_out, s if i == 0 else 1, t))
                c_in = c_out
        self.blocks = nn.ModuleList(blocks)
        last_c = int(1280 * max(1.0, width_mult))
        self.last_conv = ConvBNReLU(c_in, last_c, 1, 1, 0, activation='relu6')
        self.dropout = dropout
        self.fc = nn.Linear(last_c, num_classes)

    def forward(self, x: Tensor) -> Tensor:
        x = self.stem(x)
        for block in self.blocks:
            x = block(x)
        return self.fc(F.dropout(_gap(self.last_conv(x)), self.dropout, self.training))


# ── EfficientNet ──────────────────────────────────────────────────────────────

class SEBlock(Module):
    """Squeeze-and-excitation: x * sigmoid(fc2(silu(fc1(mean_hw(x))))). se_channels defaults to in_c * se_ratio."""

    def __init__(self, in_c: int, se_ratio: float = 0.25, se_channels: Optional[int] = None):
        super().__init__()
        se_c = se_channels or max(1, int(in_c * se_ratio))
        self.fc1 = nn.Conv2d(in_c, se_c, 1)
        self.fc2 = nn.Conv2d(se_c, in_c, 1)

    def forward(self, x: Tensor) -> Tensor:
        s = x.mean(dim=(2, 3), keepdim=True)
        return x * F.sigmoid(self.fc2(F.silu(self.fc1(s))))


class MBConv(Module):
    """EfficientNet MBConv: 1x1 expand → kxk depthwise → squeeze-excitation → 1x1 projection (+ residual)."""

    def __init__(self, in_c: int, out_c: int, stride: int, expand_ratio: int, se_ratio: float = 0.25,
                 kernel_size: int = 3):
        super().__init__()
        expanded = in_c * expand_ratio
        self.use_res = stride == 1 and in_c == out_c
        self.expand = ConvBNReLU(in_c, expanded, 1, 1, 0, activation='silu') if expand_ratio > 1 else None
        self.depthwise = ConvBNReLU(expanded, expanded, kernel_size, stride, kernel_size // 2, groups=expanded,
                                    activation='silu')
        self.se = SEBlock(expanded, se_channels=max(1, int(in_c * se_ratio)))
        self.project = ConvBNReLU(expanded, out_c, 1, 1, 0, activation='none')

    def forward(self, x: Tensor) -> Tensor:
        out = self.expand(x) if self.expand is not None else x
        out = self.project(self.se(self.depthwise(out)))
        return x + out if self.use_res else out


class EfficientNet(Module):
    """EfficientNet — Tan & Le 2019. B0–B7 through width_mult and depth_mult (from_config('b0'), ...)."""

    _BASE = [(1, 16, 1, 1, 3), (6, 24, 2, 2, 3), (6, 40, 2, 2, 5), (6, 80, 3, 2, 3), (6, 112, 3, 1, 5),
             (6, 192, 4, 2, 5), (6, 320, 1, 1, 3)]

    CONFIGS = {
        'b0': dict(width_mult=1.0, depth_mult=1.0, dropout=0.2), 'b1': dict(width_mult=1.0, depth_mult=1.1, dropout=0.2),
        'b2': dict(width_mult=1.1, depth_mult=1.2, dropout=0.3), 'b3': dict(width_mult=1.2, depth_mult=1.4, dropout=0.3),
        'b4': dict(width_mult=1.4, depth_mult=1.8, dropout=0.4), 'b5': dict(width_mult=1.6, depth_mult=2.2, dropout=0.4),
        'b6': dict(width_mult=1.8, depth_mult=2.6, dropout=0.5), 'b7': dict(width_mult=2.0, depth_mult=3.1, dropout=0.5),
    }

    def __init__(self, width_mult: float = 1.0, depth_mult: float = 1.0, num_classes: int = 1000, dropout: float = 0.2,
                 in_channels: int = 3):
        super().__init__()
        c_in = int(32 * width_mult)
        self.stem = ConvBNReLU(in_channels, c_in, 3, 2, 1, activation='silu')
        blocks = []
        for t, c, n, s, k in self._BASE:
            c_out = int(c * width_mult)
            for i in range(max(1, int(_math.ceil(n * depth_mult)))):
                blocks.append(MBConv(c_in, c_out, s if i == 0 else 1, t, kernel_size=k))
                c_in = c_out
        self.blocks = nn.ModuleList(blocks)
        last_c = int(1280 * width_mult)
        self.last_conv = ConvBNReLU(c_in, last_c, 1, 1, 0, activation='silu')
        self.dropout = dropout
        self.fc = nn.Linear(last_c, num_classes)

    @classmethod
    def from_config(cls, name: str, **kwargs) -> 'EfficientNet':
        return cls(**{**cls.CONFIGS[name], **kwargs})

    def forward(self, x: Tensor) -> Tensor:
        x = self.stem(x)
        for block in self.blocks:
            x = block(x)
        return self.fc(F.dropout(_gap(self.last_conv(x)), self.dropout, self.training))


# ── ConvNeXt ──────────────────────────────────────────────────────────────────

class _LayerNorm2d(nn.LayerNorm):
    """LayerNorm over the channels of an (N, C, H, W) tensor."""

    def forward(self, x: Tensor) -> Tensor:
        return super().forward(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


def _drop_path(x: Tensor, p: float, training: bool) -> Tensor:
    """Stochastic depth: drop the whole residual branch per sample with probability p."""
    if not training or p <= 0:
        return x
    keep = (vp.rand(x.shape[0], *([1] * (x.dim() - 1))) >= p).float()
    return x * keep / (1 - p)


class ConvNeXtBlock(Module):
    """ConvNeXt block (Liu et al. 2022): 7x7 depthwise conv → LayerNorm → Linear(4x) → GELU → Linear,
    scaled per channel (layer scale) and added to the input with stochastic depth."""

    def __init__(self, dim: int, layer_scale_init: float = 1e-6, drop_path_rate: float = 0.0):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pw1 = nn.Linear(dim, dim * 4)
        self.pw2 = nn.Linear(dim * 4, dim)
        self.gamma = nn.Parameter(vp.full((dim,), layer_scale_init))
        self.drop_path_rate = drop_path_rate

    def forward(self, x: Tensor) -> Tensor:
        h = self.dwconv(x).permute(0, 2, 3, 1)
        h = self.pw2(F.gelu(self.pw1(self.norm(h)))) * self.gamma
        return x + _drop_path(h.permute(0, 3, 1, 2), self.drop_path_rate, self.training)


class ConvNeXt(Module):
    """ConvNeXt — Liu et al. 2022. Configurations: tiny, small, base, large."""

    CONFIGS = {
        'tiny':  dict(dims=(96, 192, 384, 768),    depths=(3, 3, 9, 3)),
        'small': dict(dims=(96, 192, 384, 768),    depths=(3, 3, 27, 3)),
        'base':  dict(dims=(128, 256, 512, 1024),  depths=(3, 3, 27, 3)),
        'large': dict(dims=(192, 384, 768, 1536),  depths=(3, 3, 27, 3)),
    }

    def __init__(self, dims=(96, 192, 384, 768), depths=(3, 3, 9, 3), num_classes=1000, drop_path_rate=0.0,
                 in_channels=3):
        super().__init__()
        rates = _linspace_flat(0.0, drop_path_rate, sum(depths))
        self.stem_conv = nn.Conv2d(in_channels, dims[0], kernel_size=4, stride=4)
        self.stem_norm = _LayerNorm2d(dims[0], eps=1e-6)
        downs, stages, k = [], [], 0
        for i, (dim, depth) in enumerate(zip(dims, depths)):
            if i > 0:
                downs.append(nn.Sequential(_LayerNorm2d(dims[i - 1], eps=1e-6), nn.Conv2d(dims[i - 1], dim, 2, stride=2)))
            stages.append(nn.Sequential(*[ConvNeXtBlock(dim, drop_path_rate=rates[k + j]) for j in range(depth)]))
            k += depth
        self.downsamples = nn.ModuleList(downs)
        self.stages = nn.ModuleList(stages)
        self.head_norm = nn.LayerNorm(dims[-1], eps=1e-6)
        self.head = nn.Linear(dims[-1], num_classes)

    @classmethod
    def tiny(cls, **kwargs): return cls(**{**cls.CONFIGS['tiny'], **kwargs})

    @classmethod
    def small(cls, **kwargs): return cls(**{**cls.CONFIGS['small'], **kwargs})

    @classmethod
    def base(cls, **kwargs): return cls(**{**cls.CONFIGS['base'], **kwargs})

    @classmethod
    def large(cls, **kwargs): return cls(**{**cls.CONFIGS['large'], **kwargs})

    def forward(self, x: Tensor) -> Tensor:
        x = self.stem_norm(self.stem_conv(x))
        for i, stage in enumerate(self.stages):
            if i > 0:
                x = self.downsamples[i - 1](x)
            x = stage(x)
        return self.head(self.head_norm(_gap(x)))
