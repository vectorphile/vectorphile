"""U-Net architectures — vanilla U-Net, ResU-Net, U-Net with attention gates.

All layers are real ``vectorphile.nn`` modules, so every forward pass is
vectorised and fully differentiable.
"""
from __future__ import annotations
from typing import Optional

import vectorphile as vp
from vectorphile.nn import functional as F
from vectorphile.nn.module import Module
from vectorphile.core.tensor import Tensor
import vectorphile.nn as nn


def _match(d: Tensor, skip: Tensor) -> Tensor:
    """Pad (or crop) decoder features ``d`` to the skip connection's H, W."""
    dh = skip.shape[2] - d.shape[2]
    dw = skip.shape[3] - d.shape[3]
    if dh == 0 and dw == 0:
        return d
    if dh < 0 or dw < 0:
        d = d[:, :, :min(d.shape[2], skip.shape[2]), :min(d.shape[3], skip.shape[3])]
        dh = skip.shape[2] - d.shape[2]
        dw = skip.shape[3] - d.shape[3]
    if dh or dw:
        d = F.pad(d, (dw // 2, dw - dw // 2, dh // 2, dh - dh // 2))
    return d


class DoubleConv(Module):
    """Two consecutive Conv3x3 → BN → ReLU blocks (standard U-Net unit)."""

    def __init__(self, in_c: int, out_c: int, mid_c: Optional[int] = None):
        super().__init__()
        mid_c = mid_c or out_c
        self.conv1 = nn.Conv2d(in_c, mid_c, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_c)
        self.conv2 = nn.Conv2d(mid_c, out_c, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)

    def forward(self, x: Tensor) -> Tensor:
        x = F.relu(self.bn1(self.conv1(x)))
        return F.relu(self.bn2(self.conv2(x)))


class _Up(Module):
    """Upsample ×2 then halve channels (bilinear + 1×1 conv, or transposed conv)."""

    def __init__(self, in_c: int, bilinear: bool = True):
        super().__init__()
        self.bilinear = bilinear
        if bilinear:
            self.conv = nn.Conv2d(in_c, in_c // 2, 1, bias=False)
        else:
            self.conv = nn.ConvTranspose2d(in_c, in_c // 2, 2, stride=2)

    def forward(self, x: Tensor) -> Tensor:
        if self.bilinear:
            x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=True)
            return F.relu(self.conv(x))
        return self.conv(x)


class _UNetBase(Module):
    block = DoubleConv

    def _build(self, in_channels, out_channels, base_channels, depth, bilinear, gates=False):
        self.depth = depth
        self.bilinear = bilinear
        self.encoder_blocks = nn.ModuleList()
        chans = []
        in_c, c = in_channels, base_channels
        for _ in range(depth):
            self.encoder_blocks.append(self.block(in_c, c))
            chans.append(c)
            in_c, c = c, min(c * 2, 1024)
        self.bottleneck = self.block(in_c, c)
        in_c = c
        self.up_convs = nn.ModuleList()
        self.decoder_blocks = nn.ModuleList()
        self.attn_gates = nn.ModuleList() if gates else None
        for skip_c in reversed(chans):
            self.up_convs.append(_Up(in_c, bilinear))
            if gates:
                self.attn_gates.append(AttentionGate(in_c // 2, skip_c, max(skip_c // 2, 1)))
            self.decoder_blocks.append(self.block(in_c // 2 + skip_c, skip_c))
            in_c = skip_c
        self.out = nn.Conv2d(in_c, out_channels, 1)

    def forward(self, x: Tensor) -> Tensor:
        """x: (B, in_channels, H, W) → (B, out_channels, H, W) logits."""
        skips = []
        for blk in self.encoder_blocks:
            x = blk(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)
        x = self.bottleneck(x)
        for i, (up, blk) in enumerate(zip(self.up_convs, self.decoder_blocks)):
            skip = skips[-1 - i]
            g = _match(up(x), skip)
            if self.attn_gates is not None:
                skip = self.attn_gates[i](g, skip)
            x = blk(vp.cat([g, skip], dim=1))
        return self.out(x)


class UNet(_UNetBase):
    """U-Net — Ronneberger, Fischer & Brox 2015.

    Args:
        in_channels: input channels
        out_channels: output channels (e.g. number of segmentation classes)
        base_channels: initial feature map count (doubles per level, capped at 1024)
        depth: number of encoder/decoder levels
        bilinear: bilinear upsampling + 1×1 conv (True) or transposed conv (False)
    """

    def __init__(self, in_channels: int = 1, out_channels: int = 2,
                 base_channels: int = 64, depth: int = 4, bilinear: bool = True):
        super().__init__()
        self._build(in_channels, out_channels, base_channels, depth, bilinear)


class ResConvBlock(Module):
    """Residual double-conv block for ResU-Net."""

    def __init__(self, in_c: int, out_c: int):
        super().__init__()
        self.double_conv = DoubleConv(in_c, out_c)
        self.skip = nn.Conv2d(in_c, out_c, 1, bias=False) if in_c != out_c else None

    def forward(self, x: Tensor) -> Tensor:
        s = x if self.skip is None else self.skip(x)
        return F.relu(self.double_conv(x) + s)


class ResUNet(_UNetBase):
    """ResU-Net — residual blocks in both encoder and decoder paths."""
    block = ResConvBlock

    def __init__(self, in_channels: int = 1, out_channels: int = 2,
                 base_channels: int = 64, depth: int = 4, bilinear: bool = True):
        super().__init__()
        self._build(in_channels, out_channels, base_channels, depth, bilinear)


class AttentionGate(Module):
    """Attention gate — Oktay et al. 2018 / Schlemper et al. 2019.

    g: gating signal (decoder), x: skip connection (encoder). Returns x scaled
    by a learned (B, 1, H, W) attention map.
    """

    def __init__(self, F_g: int, F_l: int, F_int: int):
        super().__init__()
        self.theta = nn.Conv2d(F_l, F_int, 1, bias=False)   # skip → int
        self.phi = nn.Conv2d(F_g, F_int, 1, bias=True)      # gate → int
        self.psi = nn.Conv2d(F_int, 1, 1, bias=True)        # int → 1

    def forward(self, g: Tensor, x: Tensor) -> Tensor:
        x1 = self.theta(x)
        g1 = self.phi(g)
        if g1.shape[2:] != x1.shape[2:]:
            g1 = F.interpolate(g1, size=tuple(x1.shape[2:]), mode='bilinear', align_corners=False)
        alpha = vp.sigmoid(self.psi(F.relu(x1 + g1)))
        return x * alpha


class AttentionUNet(_UNetBase):
    """Attention U-Net — attention gates on every skip connection."""

    def __init__(self, in_channels: int = 1, out_channels: int = 2,
                 base_channels: int = 64, depth: int = 4, bilinear: bool = True):
        super().__init__()
        self._build(in_channels, out_channels, base_channels, depth, bilinear, gates=True)


__all__ = ['DoubleConv', 'UNet', 'ResConvBlock', 'ResUNet', 'AttentionGate', 'AttentionUNet']
