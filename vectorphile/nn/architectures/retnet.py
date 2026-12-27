"""RetNet — Retentive Network (Sun et al., 2023).

"Retentive Network: A Successor to Transformer for Large Language Models"
https://arxiv.org/abs/2307.08621

Two equivalent ways to compute retention:
  - parallel: the whole sequence at once, O(N^2), for training
  - recurrent: one token at a time with a fixed-size state per head, O(1) per step, for decoding
Inputs may be (N, d_model) or batched (B, N, d_model).
"""
from __future__ import annotations

import math
from typing import List, Optional, Tuple

import vectorphile as vp
import vectorphile.nn as nn
import vectorphile.nn.functional as F
from vectorphile.core.tensor import Tensor
from vectorphile.nn.module import Module


def _xpos_sincos(seq_len: int, dim: int, base: float = 10000.0, scale_base: float = 512.0):
    """xPos position encoding tables (cos, sin), each (seq_len, dim): a RoPE rotation scaled by
    ((i / (dim/2) + 0.4) ** (pos / scale_base)), returned as nested lists."""
    half = dim // 2
    theta = vp.tensor([base ** (-2 * i / dim) for i in range(half)])
    scale = vp.tensor([i / half + 0.4 for i in range(half)])
    pos = vp.arange(seq_len).float().unsqueeze(1)
    ang = pos * theta.unsqueeze(0)
    sc = vp.exp(vp.log(scale).unsqueeze(0) * (pos / scale_base))
    c = (ang.cos() * sc).repeat_interleave(2, dim=1)
    s = (ang.sin() * sc).repeat_interleave(2, dim=1)
    return c.tolist(), s.tolist()


class MultiScaleRetention(Module):
    """Multi-scale retention, the retention analogue of multi-head attention.

    Head h decays with gamma_h = 1 - 2^(-5 - floor(8h / num_heads)). The output of each head is
    group-normalised, gated by swish(W_g x) and projected back to d_model."""

    def __init__(self, d_model: int, num_heads: int = 8, expand_v: float = 2.0):
        super().__init__()
        if d_model % num_heads:
            raise ValueError('d_model must be divisible by num_heads')
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        v_dim = int(d_model * expand_v)
        self.v_dim_per_head = v_dim // num_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, v_dim, bias=False)
        self.g_proj = nn.Linear(d_model, v_dim, bias=False)
        self.out_proj = nn.Linear(v_dim, d_model, bias=False)
        self.group_norm = nn.LayerNorm(self.v_dim_per_head, elementwise_affine=False)
        self.gammas = [1.0 - 2.0 ** (-5.0 - math.floor(8.0 * h / num_heads)) for h in range(num_heads)]

    def _qkv(self, x: Tensor):
        B, N, _ = x.shape
        H = self.num_heads
        q = self.q_proj(x).reshape(B, N, H, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).reshape(B, N, H, self.head_dim).transpose(1, 2) * (self.head_dim ** -0.5)
        v = self.v_proj(x).reshape(B, N, H, self.v_dim_per_head).transpose(1, 2)
        return q, k, v

    def _finish(self, x: Tensor, r: Tensor) -> Tensor:
        B, H, N, Dv = r.shape
        r = self.group_norm(r).transpose(1, 2).reshape(B, N, H * Dv)
        return self.out_proj(F.silu(self.g_proj(x)) * r)

    def forward_parallel(self, x: Tensor) -> Tensor:
        """Parallel mode over the whole sequence, (B, N, D) or (N, D)."""
        squeeze = x.dim() == 2
        if squeeze:
            x = x.unsqueeze(0)
        q, k, v = self._qkv(x)
        N = x.shape[1]
        n = vp.arange(N).float()
        diff = n.unsqueeze(1) - n.unsqueeze(0)
        logg = vp.log(vp.tensor(self.gammas)).reshape(-1, 1, 1)
        decay = vp.where(diff >= 0, vp.exp(diff.clamp(min=0) * logg), vp.zeros(1))
        out = self._finish(x, ((q @ k.transpose(-2, -1)) * decay) @ v)
        return out[0] if squeeze else out

    def forward_recurrent(self, x_t: Tensor, state: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
        """One step: x_t (B, D) or (1, D) / (D,); state (B, H, head_dim, v_dim_per_head) or None.
        Returns (output shaped like x_t, new state)."""
        shape = tuple(x_t.shape)
        x = x_t.reshape(-1, 1, self.d_model)
        q, k, v = self._qkv(x)                                       # (B, H, 1, d)
        g = vp.tensor(self.gammas).reshape(1, -1, 1, 1)
        kv = k.transpose(-2, -1) @ v                                 # (B, H, hd, vhd)
        state = kv if state is None else g * state + kv
        out = self._finish(x, q @ state)
        return out.reshape(shape), state

    def forward(self, x: Tensor, recurrent_state=None, mode: str = 'parallel'):
        if mode == 'recurrent':
            return self.forward_recurrent(x, recurrent_state)
        return self.forward_parallel(x)


class RetNetFeedForward(Module):
    """GLU-gated FFN used in RetNet: down(sigmoid(gate x) * up x)."""

    def __init__(self, d_model: int, expand: float = 4.0 / 3.0):
        super().__init__()
        hidden = int(d_model * expand * 2)
        self.gate_proj = nn.Linear(d_model, hidden, bias=False)
        self.up_proj = nn.Linear(d_model, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, d_model, bias=False)

    def _sigmoid(self, x: Tensor) -> Tensor:
        return F.sigmoid(x)

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(F.sigmoid(self.gate_proj(x)) * self.up_proj(x))


class RetNetBlock(Module):
    """RetNet block: retention + FFN, both pre-norm with residuals."""

    def __init__(self, d_model: int, num_heads: int = 8, ffn_expand: float = 1.33):
        super().__init__()
        self.retention = MultiScaleRetention(d_model, num_heads)
        self.ffn = RetNetFeedForward(d_model, ffn_expand)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x: Tensor, state=None, mode: str = 'parallel'):
        if mode == 'recurrent':
            r, new_state = self.retention(self.norm1(x), state, mode='recurrent')
            x = x + r
            return x + self.ffn(self.norm2(x)), new_state
        x = x + self.retention(self.norm1(x))
        return x + self.ffn(self.norm2(x))


class RetNet(Module):
    """Retentive Network language model: trains in parallel mode, decodes in O(1) recurrent mode.

    Example::

        model = RetNet(vocab_size=32000, d_model=512, num_layers=6, num_heads=8)
        logits = model(token_ids)                    # list of N ids -> (N, V); (B, N) tensor -> (B, N, V)
        out, state = model.forward_recurrent(token_id, state=None)
    """

    def __init__(self, vocab_size: int, d_model: int = 512, num_layers: int = 6, num_heads: int = 8,
                 ffn_expand: float = 1.33, max_seq_len: int = 2048):
        super().__init__()
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([RetNetBlock(d_model, num_heads, ffn_expand) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self._num_layers = num_layers

    def _embed(self, token_ids) -> Tensor:
        ids = token_ids if isinstance(token_ids, Tensor) else vp.tensor([int(t) for t in token_ids])
        return self.embedding(ids.long())

    def forward(self, token_ids) -> Tensor:
        x = self._embed(token_ids)
        for blk in self.blocks:
            x = blk(x, mode='parallel')
        return self.lm_head(self.norm(x))

    def forward_recurrent(self, token_id, state: Optional[List] = None) -> Tuple[Tensor, List]:
        """One token (an int, or a (B,) tensor of ids); returns (logits (1, V) or (B, V), new state)."""
        ids = token_id if isinstance(token_id, Tensor) else vp.tensor([int(token_id)])
        x = self._embed(ids.reshape(-1))
        state = state or [None] * self._num_layers
        new_state = []
        for i, blk in enumerate(self.blocks):
            x, ns = blk(x, state=state[i], mode='recurrent')
            new_state.append(ns)
        return self.lm_head(self.norm(x)), new_state
