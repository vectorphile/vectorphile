"""DiT — Diffusion Transformer (Peebles & Xie 2022).

The architecture behind Stable Diffusion 3, FLUX, and PixArt.

Key ideas
---------
- Treats the noisy latent as a sequence of patches (like ViT)
- Conditioning (timestep t, class c) injected via AdaLN-Zero:
    scale, shift = MLP(embed(t) + embed(c))
    x = scale * LayerNorm(x) + shift
- Zero-init: gate weights init to 0 so each block starts as identity
- Output: predict noise ε or (ε, Σ) for learned variance

Variants implemented
--------------------
  DiT-S/2  : depth=12, hidden=384, heads=6,  patch=2  (33M params)
  DiT-B/4  : depth=12, hidden=768, heads=12, patch=4  (130M params)
  DiT-L/4  : depth=24, hidden=1024,heads=16, patch=4  (458M params)
  DiT-XL/2 : depth=28, hidden=1152,heads=16, patch=2  (675M params)
"""
from __future__ import annotations
import math as _math
from typing import Optional

import vectorphile as vp
import vectorphile.nn as nn
from vectorphile.nn import functional as F
from vectorphile.nn.module import Module
from vectorphile.core.tensor import Tensor
from vectorphile.nn.architectures.attention import GroupedQueryAttention


def _t(x):
    return x if isinstance(x, Tensor) else vp.tensor(x)


def timestep_sinusoid(t: Tensor, dim: int, max_period: float = 10000.0) -> Tensor:
    """(B,) timesteps → (B, dim) [cos | sin] features (as in DiT / ADM)."""
    t = _t(t).float().reshape(-1)
    half = dim // 2
    freqs = vp.exp(vp.arange(half).float() * (-_math.log(max_period) / half))
    args = t[:, None] * freqs[None, :]
    emb = vp.cat([vp.cos(args), vp.sin(args)], dim=-1)
    if dim % 2:
        emb = vp.cat([emb, vp.zeros(emb.shape[0], 1)], dim=-1)
    return emb


def sincos_pos_embed_2d(dim: int, grid: int) -> Tensor:
    """Fixed 2-D sin/cos position embedding, (grid*grid, dim) — as in MAE / DiT."""
    def one_d(d, pos):
        omega = 1.0 / (10000 ** (vp.arange(d // 2).float() / (d / 2.0)))
        out = pos.reshape(-1)[:, None] * omega[None, :]
        return vp.cat([vp.sin(out), vp.cos(out)], dim=1)
    g = vp.arange(grid).float()
    gh = g[:, None].expand(grid, grid).reshape(-1)   # row index
    gw = g[None, :].expand(grid, grid).reshape(-1)   # column index
    return vp.cat([one_d(dim // 2, gw), one_d(dim // 2, gh)], dim=1)


class TimestepEmbedding(Module):
    """Sinusoidal timestep features → Linear → SiLU → Linear.

    t: (B,) integer or float timesteps → (B, hidden_size)
    """
    def __init__(self, freq_dim: int = 256, hidden_size: int = 512):
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp1 = nn.Linear(freq_dim, hidden_size)
        self.mlp2 = nn.Linear(hidden_size, hidden_size)
        for l in (self.mlp1, self.mlp2):
            nn.init.normal_(l.weight, std=0.02)

    def forward(self, t: Tensor) -> Tensor:
        return self.mlp2(F.silu(self.mlp1(timestep_sinusoid(t, self.freq_dim))))


class LabelEmbedding(Module):
    """Class-label embedding with a learned null class for classifier-free guidance."""
    def __init__(self, num_classes: int, hidden_size: int, dropout_prob: float = 0.1):
        super().__init__()
        self.num_classes = num_classes
        self.dropout_prob = dropout_prob
        self.embedding_table = nn.Embedding(num_classes + 1, hidden_size)
        nn.init.normal_(self.embedding_table.weight, std=0.02)

    def forward(self, labels: Tensor, train: Optional[bool] = None,
                force_drop: Optional[Tensor] = None) -> Tensor:
        ids = _t(labels).long().reshape(-1)
        train = self.training if train is None else train
        if force_drop is not None:
            ids = vp.where(_t(force_drop).bool(), vp.full_like(ids, self.num_classes), ids)
        elif train and self.dropout_prob > 0:
            drop = vp.rand(ids.shape[0]) < self.dropout_prob
            ids = vp.where(drop, vp.full_like(ids, self.num_classes), ids)
        return self.embedding_table(ids)


class AdaLNZero(Module):
    """SiLU → zero-initialised Linear producing ``n`` modulation vectors.

    c: (B, cond_size) → (B, n, hidden_size). With n=6 the order is
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp.
    """
    def __init__(self, hidden_size: int, cond_size: int, n: int = 6):
        super().__init__()
        self.n = n
        self.linear = nn.Linear(cond_size, n * hidden_size)
        nn.init.zeros_(self.linear.weight); nn.init.zeros_(self.linear.bias)

    def forward(self, c: Tensor) -> Tensor:
        out = self.linear(F.silu(c))
        return out.reshape(out.shape[0], self.n, -1)


def _modulate(x, shift, scale):
    return x * (1 + scale[:, None, :]) + shift[:, None, :]


class DiTBlock(Module):
    """DiT block with adaLN-Zero conditioning.

        x = x + g1 * Attn(LN(x) * (1 + s1) + b1)
        x = x + g2 * MLP (LN(x) * (1 + s2) + b2)
    """
    def __init__(self, hidden_size: int, num_heads: int, cond_size: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(hidden_size, eps=1e-6, elementwise_affine=False)
        self.ln2 = nn.LayerNorm(hidden_size, eps=1e-6, elementwise_affine=False)
        self.attn = GroupedQueryAttention(hidden_size, num_heads, num_heads, bias=True)
        ffn = int(hidden_size * mlp_ratio)
        self.mlp1 = nn.Linear(hidden_size, ffn)
        self.mlp2 = nn.Linear(ffn, hidden_size)
        self.adaLN = AdaLNZero(hidden_size, cond_size, 6)

    def forward(self, x: Tensor, c: Tensor) -> Tensor:
        p = self.adaLN(c)
        sh1, s1, g1, sh2, s2, g2 = (p[:, i] for i in range(6))
        x = x + g1[:, None, :] * self.attn(_modulate(self.ln1(x), sh1, s1))
        h = self.mlp2(F.gelu(self.mlp1(_modulate(self.ln2(x), sh2, s2)), approximate='tanh'))
        return x + g2[:, None, :] * h


class FinalLayer(Module):
    """adaLN (shift, scale) → zero-initialised Linear → per-patch outputs."""
    def __init__(self, hidden_size: int, patch_size: int, out_channels: int, cond_size: int):
        super().__init__()
        self.ln = nn.LayerNorm(hidden_size, eps=1e-6, elementwise_affine=False)
        self.adaLN = AdaLNZero(hidden_size, cond_size, 2)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels)
        nn.init.zeros_(self.linear.weight); nn.init.zeros_(self.linear.bias)

    def forward(self, x: Tensor, c: Tensor) -> Tensor:
        p = self.adaLN(c)
        return self.linear(_modulate(self.ln(x), p[:, 0], p[:, 1]))


class DiT(Module):
    """Diffusion Transformer (Peebles & Xie 2022).

    Takes a noisy latent + timestep + class label and predicts noise
    (or noise and log-variance when ``learn_sigma=True``).

    Configurations::
        DiT.from_config('XL/2')   # 675M params
        DiT.from_config('L/4')    # 458M
        DiT.from_config('B/4')    # 130M
        DiT.from_config('S/2')    # 33M
    """

    CONFIGS = {
        'XL/2': dict(patch_size=2, hidden_size=1152, depth=28, num_heads=16),
        'XL/4': dict(patch_size=4, hidden_size=1152, depth=28, num_heads=16),
        'L/4':  dict(patch_size=4, hidden_size=1024, depth=24, num_heads=16),
        'L/2':  dict(patch_size=2, hidden_size=1024, depth=24, num_heads=16),
        'B/4':  dict(patch_size=4, hidden_size=768,  depth=12, num_heads=12),
        'B/2':  dict(patch_size=2, hidden_size=768,  depth=12, num_heads=12),
        'S/4':  dict(patch_size=4, hidden_size=384,  depth=12, num_heads=6),
        'S/2':  dict(patch_size=2, hidden_size=384,  depth=12, num_heads=6),
    }

    def __init__(self, input_size=32, patch_size=2, in_channels=4,
                 hidden_size=1152, depth=28, num_heads=16, mlp_ratio=4.0,
                 num_classes=1000, learn_sigma=True, class_dropout_prob=0.1):
        super().__init__()
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.out_channels = in_channels * 2 if learn_sigma else in_channels
        self.grid = input_size // patch_size
        self.num_patches = self.grid ** 2
        self.x_embedder = nn.Linear(in_channels * patch_size * patch_size, hidden_size)
        self.t_embedder = TimestepEmbedding(freq_dim=256, hidden_size=hidden_size)
        self.y_embedder = LabelEmbedding(num_classes, hidden_size, class_dropout_prob)
        self.register_buffer('pos_embed', sincos_pos_embed_2d(hidden_size, self.grid)[None])
        self.blocks = nn.ModuleList([DiTBlock(hidden_size, num_heads, hidden_size, mlp_ratio)
                                     for _ in range(depth)])
        self.final_layer = FinalLayer(hidden_size, patch_size, self.out_channels, hidden_size)

    @classmethod
    def from_config(cls, name: str, **kwargs) -> 'DiT':
        cfg = cls.CONFIGS[name.upper().replace(' ', '/')]
        return cls(**{**cfg, **kwargs})

    def _patchify(self, x: Tensor) -> Tensor:
        """(B, C, H, W) → (B, N, C*p*p), channel-major within a patch."""
        B, C, H, W = x.shape
        p = self.patch_size
        x = _t(x).reshape(B, C, H // p, p, W // p, p).permute(0, 2, 4, 1, 3, 5)
        return x.reshape(B, (H // p) * (W // p), C * p * p)

    def _unpatchify(self, x: Tensor, H: int, W: int) -> Tensor:
        """(B, N, C*p*p) → (B, C, H, W)."""
        B = x.shape[0]
        p = self.patch_size
        C = x.shape[-1] // (p * p)
        x = x.reshape(B, H // p, W // p, C, p, p).permute(0, 3, 1, 4, 2, 5)
        return x.reshape(B, C, H, W)

    def forward(self, x: Tensor, t: Tensor, y: Tensor, force_drop: Optional[Tensor] = None) -> Tensor:
        x = _t(x)
        B, C, H, W = x.shape
        h = self.x_embedder(self._patchify(x))
        if h.shape[1] == self.num_patches:
            h = h + self.pos_embed
        else:
            h = h + sincos_pos_embed_2d(h.shape[-1], H // self.patch_size)[None]
        c = self.t_embedder(t) + self.y_embedder(y, force_drop=force_drop)
        for block in self.blocks:
            h = block(h, c)
        return self._unpatchify(self.final_layer(h, c), H, W)

    def forward_with_cfg(self, x: Tensor, t: Tensor, y: Tensor, cfg_scale: float) -> Tensor:
        """Classifier-free guidance: eps = eps_uncond + s * (eps_cond - eps_uncond)."""
        x = _t(x); B = x.shape[0]
        out = self.forward(vp.cat([x, x]), vp.cat([_t(t), _t(t)]), vp.cat([_t(y), _t(y)]),
                           force_drop=vp.cat([vp.zeros(B), vp.ones(B)]))
        eps, rest = out[:, :self.in_channels], out[:, self.in_channels:]
        cond, uncond = eps[:B], eps[B:]
        guided = uncond + cfg_scale * (cond - uncond)
        return vp.cat([guided, rest[:B]], dim=1) if rest.shape[1] else guided


__all__ = ['TimestepEmbedding', 'LabelEmbedding', 'AdaLNZero', 'DiTBlock', 'FinalLayer', 'DiT',
           'timestep_sinusoid', 'sincos_pos_embed_2d']
