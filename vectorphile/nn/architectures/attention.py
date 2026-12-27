"""Attention building blocks: rotary and ALiBi positions, grouped-query, multi-query, sliding-window,
cross, linear and differential attention.

Everything is computed with vectorphile tensor operations, so gradients reach every weight.
Masks passed to these classes follow the convention of this module: a value of 1 (or True) marks a
position that must NOT be attended to. (F.scaled_dot_product_attention uses the opposite convention
for boolean masks: True = attend.)
"""
from __future__ import annotations

import math as _math
from typing import Optional, Tuple

import vectorphile as vp
import vectorphile.nn as nn
import vectorphile.nn.functional as F
from vectorphile.core.tensor import Tensor
from vectorphile.nn.module import Module

try:
    from vectorphile._core.ndarray import NDArray
except Exception:                                    # pragma: no cover
    NDArray = type(None)

__all__ = [
    'rotate_half', 'apply_rotary_pos_emb', 'RotaryEmbedding', 'ALiBiPositionBias',
    'scaled_dot_product_attention', 'causal_mask', 'sliding_window_mask',
    'GroupedQueryAttention', 'MultiQueryAttention', 'SlidingWindowAttention',
    'CrossAttention', 'LinearAttention', 'DifferentialAttention',
]


def _t(x):
    """Tensor view of x (a Tensor, an NDArray or anything vp.tensor accepts)."""
    if isinstance(x, Tensor):
        return x
    if isinstance(x, NDArray):
        return Tensor(x)
    return vp.tensor(x)


def _blocked(mask) -> Optional[Tensor]:
    """Boolean tensor, True where attention is NOT allowed, from a mask in this module's convention."""
    if mask is None:
        return None
    m = _t(mask)
    if str(m.dtype) == 'bool':
        return m
    return m > 0.5


# ── Rotary position embedding ─────────────────────────────────────────────────

def rotate_half(x):
    """Rotate the last dimension by swapping its halves and negating the second: [-x2, x1]."""
    nd = not isinstance(x, Tensor)
    t = _t(x)
    h = t.shape[-1] // 2
    out = vp.cat([-t[..., h:], t[..., :h]], dim=-1)
    return out._data if nd else out


def apply_rotary_pos_emb(q, k, cos, sin):
    """Apply RoPE to queries and keys (cos and sin broadcast against them)."""
    nd = not isinstance(q, Tensor)
    q, k, cos, sin = _t(q), _t(k), _t(cos), _t(sin)
    qr = q * cos + rotate_half(q) * sin
    kr = k * cos + rotate_half(k) * sin
    return (qr._data, kr._data) if nd else (qr, kr)


class RotaryEmbedding(Module):
    """Rotary Position Embedding (RoPE) — Su et al. 2021. Halves layout, as in LLaMA / Hugging Face."""

    def __init__(self, dim: int, max_seq_len: int = 8192, base: int = 10000):
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.base = base
        self._inv_freq = [1.0 / (base ** (i / dim)) for i in range(0, dim, 2)]
        self._build_cache(min(max_seq_len, 4096))

    def _build_cache(self, seq_len: int) -> None:
        inv = vp.tensor(self._inv_freq, dtype='float32')
        freqs = vp.arange(seq_len).float().unsqueeze(1) * inv.unsqueeze(0)
        emb = vp.cat([freqs, freqs], dim=-1)
        self._cos = emb.cos().reshape(1, 1, seq_len, self.dim).detach()
        self._sin = emb.sin().reshape(1, 1, seq_len, self.dim).detach()
        self._cached = seq_len

    def cos_sin(self, T: int, seq_offset: int = 0):
        if T + seq_offset > self._cached:
            self._build_cache(max(T + seq_offset, 2 * self._cached))
            self.max_seq_len = max(self.max_seq_len, self._cached)
        return self._cos[:, :, seq_offset:seq_offset + T], self._sin[:, :, seq_offset:seq_offset + T]

    def forward(self, q, k, seq_offset: int = 0):
        cos, sin = self.cos_sin(_t(q).shape[-2], seq_offset)
        return apply_rotary_pos_emb(_t(q), _t(k), cos, sin)


class ALiBiPositionBias(Module):
    """ALiBi (Attention with Linear Biases) — Press et al. 2021."""

    def __init__(self, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self._slopes = [2.0 ** (-8.0 * (i + 1) / num_heads) for i in range(num_heads)]

    def get_bias(self, seq_len: int):
        """(num_heads, seq_len, seq_len) additive bias: -slope_h * |i - j|."""
        pos = vp.arange(seq_len).float()
        dist = (pos.unsqueeze(1) - pos.unsqueeze(0)).abs()
        slopes = vp.tensor(self._slopes, dtype='float32').reshape(self.num_heads, 1, 1)
        return (-slopes * dist.unsqueeze(0))._data

    def forward(self, seq_len: int) -> Tensor:
        return Tensor(self.get_bias(seq_len))


# ── Core attention function and masks ─────────────────────────────────────────

def _attend(q: Tensor, k: Tensor, v: Tensor, blocked=None, bias=None, dropout_p: float = 0.0,
            training: bool = False, scale: Optional[float] = None, causal: bool = False,
            need_weights: bool = False):
    """Attention over (..., T, D) queries and (..., S, D) keys/values.

    blocked: boolean, True = not allowed. bias: additive float bias.
    Returns (output, weights or None)."""
    if not need_weights and bias is None:
        keep = None if blocked is None else ~blocked
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=keep,
                                             dropout_p=dropout_p if training else 0.0,
                                             is_causal=causal and keep is None, scale=scale)
        return out, None
    s = scale if scale is not None else 1.0 / _math.sqrt(q.shape[-1])
    scores = (q @ k.transpose(-2, -1)) * s
    if bias is not None:
        scores = scores + _t(bias)
    if causal:
        T, S = scores.shape[-2], scores.shape[-1]
        cm = vp.arange(S).unsqueeze(0) > vp.arange(T).unsqueeze(1) + (S - T)
        blocked = cm if blocked is None else (blocked | cm)
    if blocked is not None:
        scores = scores.masked_fill(blocked, float('-inf'))
    w = F.softmax(scores, dim=-1)
    if blocked is not None:                               # rows with every position blocked → zeros, not NaN
        w = vp.where(w != w, vp.zeros_like(w), w)
    if training and dropout_p > 0:
        w = F.dropout(w, dropout_p, True)
    return w @ v, w


def scaled_dot_product_attention(q, k, v, mask=None, dropout_p: float = 0.0, training: bool = False):
    """Attention returning (output, weights). mask: 1/True = blocked (this module's convention).

    Accepts Tensors (gradients flow) or NDArrays (results come back as NDArrays)."""
    nd = not isinstance(q, Tensor)
    out, w = _attend(_t(q), _t(k), _t(v), _blocked(mask), None, dropout_p, training, need_weights=True)
    return (out._data, w._data) if nd else (out, w)


def _softmax_nd(x, axis: int = -1):
    return F.softmax(_t(x), dim=axis)._data


def causal_mask(seq_len: int):
    """(seq_len, seq_len) float mask, 1.0 above the diagonal (future positions)."""
    i = vp.arange(seq_len)
    return (i.unsqueeze(0) > i.unsqueeze(1)).float()._data


def sliding_window_mask(seq_len: int, window_size: int):
    """(seq_len, seq_len) float mask, 1.0 where |i - j| >= window_size."""
    i = vp.arange(seq_len)
    return ((i.unsqueeze(0) - i.unsqueeze(1)).abs() >= window_size).float()._data


def _heads(x: Tensor, n: int) -> Tensor:
    B, T, C = x.shape
    return x.reshape(B, T, n, C // n).transpose(1, 2)


def _merge(x: Tensor) -> Tensor:
    B, H, T, D = x.shape
    return x.transpose(1, 2).reshape(B, T, H * D)


def _repeat_kv(x: Tensor, groups: int) -> Tensor:
    return x if groups == 1 else x.repeat_interleave(groups, dim=1)


# ── Grouped / multi-query / sliding-window attention ──────────────────────────

class GroupedQueryAttention(Module):
    """Grouped Query Attention (GQA) — Ainslie et al. 2023.

    forward(x, mask=None, kv_cache=None, seq_offset=0, causal=False): mask in this module's convention
    (1 = blocked), broadcastable to (B, H, T, S). kv_cache: a dict that keeps keys and values between
    calls; when it already holds keys, the RoPE offset is taken from it."""

    def __init__(self, embed_dim: int, num_q_heads: int, num_kv_heads: int,
                 dropout: float = 0.0, bias: bool = False,
                 rope: Optional[RotaryEmbedding] = None, head_dim: Optional[int] = None):
        super().__init__()
        if num_q_heads % num_kv_heads:
            raise ValueError('num_q_heads must be a multiple of num_kv_heads')
        self.embed_dim = embed_dim
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.num_groups = num_q_heads // num_kv_heads
        self.head_dim = head_dim or embed_dim // num_q_heads
        self.dropout = dropout
        if rope is True:
            rope = RotaryEmbedding(self.head_dim)
        self.rope = rope or None
        self.w_q = nn.Linear(embed_dim, num_q_heads * self.head_dim, bias=bias)
        self.w_k = nn.Linear(embed_dim, num_kv_heads * self.head_dim, bias=bias)
        self.w_v = nn.Linear(embed_dim, num_kv_heads * self.head_dim, bias=bias)
        self.w_o = nn.Linear(num_q_heads * self.head_dim, embed_dim, bias=bias)

    def forward(self, x: Tensor, mask=None, kv_cache: Optional[dict] = None, seq_offset: int = 0,
                causal: bool = False) -> Tensor:
        q = _heads(self.w_q(x), self.num_q_heads)
        k = _heads(self.w_k(x), self.num_kv_heads)
        v = _heads(self.w_v(x), self.num_kv_heads)
        if kv_cache is not None and 'k' in kv_cache and not seq_offset:
            seq_offset = kv_cache['k'].shape[2]
        if self.rope is not None:
            q, k = self.rope(q, k, seq_offset)
        if kv_cache is not None:
            if 'k' in kv_cache:
                k = vp.cat([kv_cache['k'], k], dim=2)
                v = vp.cat([kv_cache['v'], v], dim=2)
            kv_cache['k'], kv_cache['v'] = k.detach(), v.detach()
        k, v = _repeat_kv(k, self.num_groups), _repeat_kv(v, self.num_groups)
        blocked = _blocked(mask)
        T, S = q.shape[2], k.shape[2]
        if blocked is not None and blocked.shape[-1] != S:   # a (T, T) mask with cached keys before it
            if blocked.shape[-1] < S:
                pad = vp.zeros(*blocked.shape[:-1], S - blocked.shape[-1]) > 0.5
                blocked = vp.cat([pad, blocked], dim=-1)
            else:
                blocked = blocked[..., -S:]
        if causal and S > T and blocked is None:
            blocked = vp.arange(S).unsqueeze(0) > vp.arange(T).unsqueeze(1) + (S - T)
            causal = False
        out, _ = _attend(q, k, v, blocked, None, self.dropout, self.training, causal=causal and T > 1)
        return self.w_o(_merge(out))


class MultiQueryAttention(GroupedQueryAttention):
    """Multi-Query Attention (MQA) — Shazeer 2019: one key/value head shared by every query head."""

    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.0, bias: bool = True):
        super().__init__(embed_dim, num_heads, 1, dropout=dropout, bias=bias)
        self.num_heads = num_heads

    def forward(self, x: Tensor, mask=None, causal: bool = False) -> Tensor:
        return super().forward(x, mask=mask, causal=causal)


class SlidingWindowAttention(Module):
    """Sliding-window local attention (Mistral / Longformer-style): each position sees the
    window_size positions closest to it (only earlier ones when causal)."""

    def __init__(self, embed_dim: int, num_heads: int, window_size: int = 4096, dropout: float = 0.0):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.window_size = window_size
        self.dropout = dropout
        self.w_q = nn.Linear(embed_dim, embed_dim)
        self.w_k = nn.Linear(embed_dim, embed_dim)
        self.w_v = nn.Linear(embed_dim, embed_dim)
        self.w_o = nn.Linear(embed_dim, embed_dim)

    def forward(self, x: Tensor, causal: bool = True) -> Tensor:
        T = x.shape[1]
        i = vp.arange(T)
        rel = i.unsqueeze(0) - i.unsqueeze(1)                 # j - i
        blocked = rel.abs() >= self.window_size
        if causal:
            blocked = blocked | (rel > 0)
        q, k, v = (_heads(m(x), self.num_heads) for m in (self.w_q, self.w_k, self.w_v))
        out, _ = _attend(q, k, v, blocked, None, self.dropout, self.training)
        return self.w_o(_merge(out))


class CrossAttention(Module):
    """Cross-attention: queries from x, keys and values from a context sequence.

    Used in encoder-decoder models (T5, Stable Diffusion's UNet, ...).

    Args:
        d_model: query/output dimension
        d_context: key/value source dimension (default d_model)
        num_heads: attention heads
        bias: biases in the projections

    forward(x, context, mask=None): mask 1/True = blocked, broadcastable to (B, H, T, S)."""

    def __init__(self, d_model: int, d_context: int = None, num_heads: int = 8, bias: bool = True):
        super().__init__()
        d_context = d_context or d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.scale = self.head_dim ** -0.5
        self.w_q = nn.Linear(d_model, d_model, bias=bias)
        self.w_k = nn.Linear(d_context, d_model, bias=bias)
        self.w_v = nn.Linear(d_context, d_model, bias=bias)
        self.w_o = nn.Linear(d_model, d_model, bias=bias)

    def forward(self, x: Tensor, context: Tensor, mask=None) -> Tensor:
        q = _heads(self.w_q(x), self.num_heads)
        k = _heads(self.w_k(context), self.num_heads)
        v = _heads(self.w_v(context), self.num_heads)
        out, _ = _attend(q, k, v, _blocked(mask), scale=self.scale)
        return self.w_o(_merge(out))


class LinearAttention(Module):
    """Linear attention (Katharopoulos et al. 2020), O(N) in sequence length.

    phi(x) = elu(x) + 1;  out = phi(Q) (phi(K)^T V) / (phi(Q) sum_j phi(K_j))"""

    def __init__(self, d_model: int, num_heads: int = 4, eps: float = 1e-6):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.eps = eps
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)

    @staticmethod
    def _phi(x):
        if isinstance(x, Tensor):
            return F.elu(x) + 1.0
        return [v + 1.0 if v > 0 else _math.exp(v) for v in x]

    def forward(self, x: Tensor, causal: bool = False) -> Tensor:
        q = self._phi(_heads(self.w_q(x), self.num_heads))   # (B, H, T, D)
        k = self._phi(_heads(self.w_k(x), self.num_heads))
        v = _heads(self.w_v(x), self.num_heads)
        if causal:                                           # prefix sums over time
            kv = (k.unsqueeze(-1) * v.unsqueeze(-2)).cumsum(dim=2)         # (B, H, T, D, D)
            num = (q.unsqueeze(-2) @ kv).squeeze(-2)
            den = (q * k.cumsum(dim=2)).sum(dim=-1, keepdim=True)
        else:
            kv = k.transpose(-2, -1) @ v                     # (B, H, D, D)
            num = q @ kv
            den = q @ k.sum(dim=2, keepdim=True).transpose(-2, -1)
        return self.w_o(_merge(num / (den + self.eps)))


class DifferentialAttention(Module):
    """Differential attention (Ye et al., Microsoft Research 2024).

    DiffAttn(X) = (softmax(Q1 K1^T / sqrt(d)) - lambda * softmax(Q2 K2^T / sqrt(d))) V, per head,
    followed by a per-head norm scaled by (1 - lambda_init). lambda is a learnable per-head value,
    kept in logit space."""

    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.0, lambda_init: float = 0.8):
        super().__init__()
        if embed_dim % num_heads:
            raise ValueError('embed_dim must be divisible by num_heads')
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.dropout_p = dropout
        self.lambda_init = lambda_init
        self.w_q = nn.Linear(embed_dim, embed_dim * 2, bias=False)
        self.w_k = nn.Linear(embed_dim, embed_dim * 2, bias=False)
        self.w_v = nn.Linear(embed_dim, embed_dim, bias=False)
        self.w_o = nn.Linear(embed_dim, embed_dim, bias=False)
        init_logit = _math.log(lambda_init / (1.0 - lambda_init + 1e-6))
        self.lambda_logit = nn.Parameter(vp.full((num_heads,), init_logit))
        self.sub_norm = nn.LayerNorm(self.head_dim)

    @property
    def _lambda_logit(self):
        return self.lambda_logit

    def forward(self, x: Tensor, mask=None, causal: bool = False) -> Tensor:
        B, T, _ = x.shape
        H, D = self.num_heads, self.head_dim
        q = self.w_q(x).reshape(B, T, H, 2, D).permute(3, 0, 2, 1, 4)    # (2, B, H, T, D)
        k = self.w_k(x).reshape(B, T, H, 2, D).permute(3, 0, 2, 1, 4)
        v = _heads(self.w_v(x), H)
        blocked = _blocked(mask)
        a1, _ = _attend(q[0], k[0], v, blocked, None, self.dropout_p, self.training, causal=causal)
        a2, _ = _attend(q[1], k[1], v, blocked, None, self.dropout_p, self.training, causal=causal)
        lam = F.sigmoid(self.lambda_logit).reshape(1, H, 1, 1)
        out = self.sub_norm(a1 - lam * a2) * (1.0 - self.lambda_init)
        return self.w_o(_merge(out))

    def extra_repr(self) -> str:
        return f"num_heads={self.num_heads}, head_dim={self.head_dim}"
