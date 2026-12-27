"""Vision Transformers: ViT (Dosovitskiy et al. 2020), DeiT (Touvron et al. 2021), ViT with register
tokens (Darcet et al. 2023) and DeiT-III (Touvron et al. 2022).

All computed with vectorphile tensor operations, so gradients reach every weight. The layout follows
the original ViT (pre-norm blocks, [CLS] token, learned position embeddings), so the weights of a
Hugging Face ViTModel map one to one (see vectorphile.pretrained).
"""
from __future__ import annotations

from typing import Optional

import vectorphile as vp
import vectorphile.nn as nn
import vectorphile.nn.functional as F
from vectorphile.core.tensor import Tensor
from vectorphile.nn.module import Module
from vectorphile.nn.architectures.attention import _attend, _heads, _merge

LayerNorm = nn.LayerNorm
Linear = nn.Linear


class PatchEmbedding(Module):
    """Split images into non-overlapping patches and project each (a strided convolution):
    (B, C, H, W) -> (B, num_patches, embed_dim)."""

    def __init__(self, image_size: int = 224, patch_size: int = 16, in_channels: int = 3, embed_dim: int = 768):
        super().__init__()
        if image_size % patch_size:
            raise ValueError('image_size must be divisible by patch_size')
        self.patch_size = patch_size
        self.num_patches = (image_size // patch_size) ** 2
        self.patch_dim = in_channels * patch_size * patch_size
        self.proj = nn.Conv2d(in_channels, embed_dim, patch_size, stride=patch_size)

    def forward(self, x: Tensor) -> Tensor:
        y = self.proj(x)                                        # (B, D, H/P, W/P)
        B, D = y.shape[0], y.shape[1]
        return y.reshape(B, D, -1).transpose(1, 2)


class ViTAttention(Module):
    """Multi-head self-attention with separate query, key and value projections."""

    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.dropout = dropout
        self.query = nn.Linear(embed_dim, embed_dim)
        self.key = nn.Linear(embed_dim, embed_dim)
        self.value = nn.Linear(embed_dim, embed_dim)
        self.out = nn.Linear(embed_dim, embed_dim)

    def forward(self, x: Tensor) -> Tensor:
        q, k, v = (_heads(m(x), self.num_heads) for m in (self.query, self.key, self.value))
        o, _ = _attend(q, k, v, None, None, self.dropout, self.training)
        return F.dropout(self.out(_merge(o)), self.dropout, self.training)


class ViTMLP(Module):
    def __init__(self, embed_dim: int, mlp_dim: int, dropout: float = 0.0):
        super().__init__()
        self.dropout = dropout
        self.fc1 = nn.Linear(embed_dim, mlp_dim)
        self.fc2 = nn.Linear(mlp_dim, embed_dim)

    def forward(self, x: Tensor) -> Tensor:
        h = F.dropout(F.gelu(self.fc1(x)), self.dropout, self.training)
        return F.dropout(self.fc2(h), self.dropout, self.training)


class ViTBlock(Module):
    """ViT block: x + attn(LN(x)), then x + MLP(LN(x))."""

    def __init__(self, embed_dim: int, num_heads: int, mlp_dim: int, dropout: float = 0.0, eps: float = 1e-6):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim, eps=eps)
        self.attn = ViTAttention(embed_dim, num_heads, dropout)
        self.norm2 = nn.LayerNorm(embed_dim, eps=eps)
        self.mlp = ViTMLP(embed_dim, mlp_dim, dropout)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class _ViTBase(Module):
    """Patches + special tokens + positions → blocks → final norm."""

    def _build(self, image_size, patch_size, in_channels, embed_dim, num_layers, num_heads, mlp_dim, dropout,
               n_special, eps=1e-6, n_registers=0):
        self.embed_dim = embed_dim
        self.dropout_rate = dropout
        self.patch_embed = PatchEmbedding(image_size, patch_size, in_channels, embed_dim)
        self.num_patches = self.patch_embed.num_patches
        self.cls_token = nn.Parameter(vp.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(vp.randn(1, self.num_patches + n_special, embed_dim) * 0.02)
        self.blocks = nn.ModuleList([ViTBlock(embed_dim, num_heads, mlp_dim, dropout, eps) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(embed_dim, eps=eps)

    def _tokens(self, x: Tensor, special, extra=None) -> Tensor:
        """special: (1, k, D) tokens placed first; extra: (1, r, D) tokens appended after the positions are added."""
        p = self.patch_embed(x)
        B = p.shape[0]
        h = vp.cat([t.expand(B, t.shape[1], self.embed_dim) for t in special] + [p], dim=1) + self.pos_embed
        if extra is not None:
            h = vp.cat([h, extra.expand(B, extra.shape[1], self.embed_dim)], dim=1)
        h = F.dropout(h, self.dropout_rate, self.training)
        for blk in self.blocks:
            h = blk(h)
        return self.norm(h)


class ViT(_ViTBase):
    """Vision Transformer (ViT) — Dosovitskiy et al. 2020.

    Args:
        image_size, patch_size, in_channels: input layout
        num_classes: head outputs (None: return the [CLS] embedding)
        embed_dim, num_layers, num_heads, mlp_dim: transformer size
        dropout: dropout on embeddings, attention output and MLP
        representation_size: optional tanh pre-logits layer (ViT-H style)
        layer_norm_eps: LayerNorm epsilon (1e-6 as in the original; Hugging Face uses 1e-12)

    Configurations: tiny, small, base, large, huge (from_config).
    """

    CONFIGS = {
        'tiny':  dict(embed_dim=192,  num_layers=12, num_heads=3,  mlp_dim=768),
        'small': dict(embed_dim=384,  num_layers=12, num_heads=6,  mlp_dim=1536),
        'base':  dict(embed_dim=768,  num_layers=12, num_heads=12, mlp_dim=3072),
        'large': dict(embed_dim=1024, num_layers=24, num_heads=16, mlp_dim=4096),
        'huge':  dict(embed_dim=1280, num_layers=32, num_heads=16, mlp_dim=5120),
    }

    def __init__(self, image_size: int = 224, patch_size: int = 16, in_channels: int = 3, num_classes: int = 1000,
                 embed_dim: int = 768, num_layers: int = 12, num_heads: int = 12, mlp_dim: int = 3072,
                 dropout: float = 0.1, representation_size: Optional[int] = None, layer_norm_eps: float = 1e-6):
        super().__init__()
        self._build(image_size, patch_size, in_channels, embed_dim, num_layers, num_heads, mlp_dim, dropout, 1,
                    layer_norm_eps)
        self.pre_logits = nn.Linear(embed_dim, representation_size) if representation_size else None
        head_in = representation_size or embed_dim
        self.head = None
        if num_classes is not None:
            self.head = nn.Linear(head_in, num_classes)
            with vp.no_grad():
                self.head.weight.zero_()
                self.head.bias.zero_()

    @classmethod
    def from_config(cls, name: str, patch_size: int = 16, **kwargs) -> 'ViT':
        return cls(patch_size=patch_size, **{**cls.CONFIGS[name], **kwargs})

    def features(self, x: Tensor) -> Tensor:
        """All token embeddings after the final norm: (B, 1 + num_patches, embed_dim)."""
        return self._tokens(x, [self.cls_token])

    def forward(self, x: Tensor) -> Tensor:
        cls = self.features(x)[:, 0]
        if self.pre_logits is not None:
            cls = vp.tanh(self.pre_logits(cls))
        return self.head(cls) if self.head is not None else cls


class DeiT(_ViTBase):
    """Data-efficient Image Transformer — Touvron et al. 2021: a distillation token next to [CLS], with its
    own head. Training mode returns (cls_logits, dist_logits); eval mode returns their average."""

    def __init__(self, image_size: int = 224, patch_size: int = 16, in_channels: int = 3, num_classes: int = 1000,
                 embed_dim: int = 384, num_layers: int = 12, num_heads: int = 6, mlp_dim: int = 1536,
                 dropout: float = 0.0):
        super().__init__()
        self._build(image_size, patch_size, in_channels, embed_dim, num_layers, num_heads, mlp_dim, dropout, 2)
        self.dist_token = nn.Parameter(vp.zeros(1, 1, embed_dim))
        self.cls_head = nn.Linear(embed_dim, num_classes)
        self.dist_head = nn.Linear(embed_dim, num_classes)

    def forward(self, x: Tensor):
        h = self._tokens(x, [self.cls_token, self.dist_token])
        c, d = self.cls_head(h[:, 0]), self.dist_head(h[:, 1])
        if self.training:
            return c, d
        return (c + d) / 2


class ViTReg(_ViTBase):
    """ViT with register tokens (Darcet et al. 2023): extra learned tokens appended to the sequence (without
    position embeddings) that soak up global information and clean up attention maps."""

    def __init__(self, img_size: int = 224, patch_size: int = 16, in_channels: int = 3, num_classes: int = 1000,
                 embed_dim: int = 768, depth: int = 12, num_heads: int = 12, num_registers: int = 4):
        super().__init__()
        self._build(img_size, patch_size, in_channels, embed_dim, depth, num_heads, embed_dim * 4, 0.0, 1)
        self.num_registers = num_registers
        with vp.no_grad():
            self.cls_token.copy_(vp.randn(1, 1, embed_dim) * 0.02)
        self.reg_tokens = nn.Parameter(vp.randn(1, num_registers, embed_dim) * 0.02)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x: Tensor) -> Tensor:
        return self.head(self._tokens(x, [self.cls_token], self.reg_tokens)[:, 0])


class DeiT3(Module):
    """DeiT-III (Touvron et al. 2022): the ViT architecture trained with 3-Augmentation; three_aug_loss
    averages the cross-entropy over the three crops."""

    def __init__(self, img_size: int = 224, patch_size: int = 16, in_channels: int = 3, num_classes: int = 1000,
                 embed_dim: int = 768, depth: int = 12, num_heads: int = 12):
        super().__init__()
        self.vit = ViT(image_size=img_size, patch_size=patch_size, in_channels=in_channels, num_classes=num_classes,
                       embed_dim=embed_dim, num_layers=depth, num_heads=num_heads, mlp_dim=embed_dim * 4)

    @property
    def _vit(self):
        return self.vit

    def forward(self, x: Tensor) -> Tensor:
        return self.vit(x)

    def three_aug_loss(self, x_simple: Tensor, x_global: Tensor, x_local: Tensor, labels: Tensor) -> Tensor:
        return (F.cross_entropy(self(x_simple), labels) + F.cross_entropy(self(x_global), labels)
                + F.cross_entropy(self(x_local), labels)) / 3.0
