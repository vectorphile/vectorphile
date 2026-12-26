"""Attention layers with grouped key/value heads, rotary and ALiBi positions, sliding windows and a decoding cache.

All of them run nn.functional.flash_attention: exact attention, computed block by block, that never holds the
whole weight matrix (the idea of Dao et al. 2022, "FlashAttention").

    layer = MultiheadFlashAttention(512, 8, num_kv_heads=2, causal=True, rope=True)
    out = layer(x)                                        # (B, T, 512)
    cache = layer.make_kv_cache(1, 1024)
    out = layer(prompt, kv_cache=cache); out = layer(next_token, kv_cache=cache)
"""
from __future__ import annotations
import array as _array
import math as _math
from vectorphile.nn.module import Module
from vectorphile.core.tensor import Tensor, cat as _cat
from vectorphile.core import ops as _o
from vectorphile._core.ndarray import NDArray as _NDA, array as _nd_array, zeros as _nd_zeros
from vectorphile._vp_helpers import _nd_uniform_fn
from vectorphile.nn import functional as F
from vectorphile.nn.attention import _compute_alibi_slopes, _split, _join


def _t(x):
    return x if isinstance(x, Tensor) else Tensor(x if isinstance(x, _NDA) else _nd_array(x, dtype='float32'))


def flash_attention_forward(q, k, v, causal=False, softmax_scale=None):
    """Attention of q (B, H, T, d) to k and v (B, Hkv, S, d), given as tensors, NDArrays or nested lists. Returns an NDArray."""
    return F.flash_attention(_t(q), _t(k), _t(v), causal, scale=softmax_scale)._data


def flash_attention_varlen(q, k, v, cu_seqlens_q, cu_seqlens_k, causal=False):
    """Attention inside each of several sequences packed one after the other.

    q, k and v are (tokens, H, d); the cu_seqlens hold the B + 1 cumulative lengths. Returns an NDArray like q.
    """
    q, k, v = _t(q), _t(k), _t(v); out = []; cq, ck = [int(i) for i in cu_seqlens_q], [int(i) for i in cu_seqlens_k]
    if len(cq) != len(ck): raise ValueError('cu_seqlens_q and cu_seqlens_k must describe the same number of sequences')
    for a, b, c, e in zip(cq, cq[1:], ck, ck[1:]):
        if a == b: continue
        one = lambda t, i, j: t.narrow(0, i, j - i).transpose(0, 1).unsqueeze(0)
        out.append(F.flash_attention(one(q, a, b), one(k, c, e), one(v, c, e), causal).squeeze(0).transpose(0, 1))
    return _cat(out, 0)._data


class FlashAttention(Module):
    """Attention without projections: q (B, H, T, d), k and v (B, Hkv, S, d), or all (B, T, d).

    block_size is accepted for compatibility: it never changes the result, and the kernel chooses blocks that fit the cache.
    """
    def __init__(self, block_size: int = 64, causal: bool = False, window_size: int = None, alibi_slopes=None, num_kv_heads: int = None):
        super().__init__()
        self.block_size = block_size; self.causal = causal; self.window_size = window_size; self.alibi_slopes = alibi_slopes; self.num_kv_heads = num_kv_heads

    def forward(self, q: Tensor, k: Tensor = None, v: Tensor = None) -> Tensor:
        q = _t(q); k = q if k is None else _t(k); v = k if v is None else _t(v); flat = q.ndim == 3
        if flat: q, k, v = (t.unsqueeze(1) for t in (q, k, v))
        o = F.flash_attention(q, k, v, self.causal, window=self.window_size, slopes=self.alibi_slopes)
        return o.squeeze(1) if flat else o


class RotaryEmbedding(Module):
    """Rotary position embedding: the pair (x[i], x[i + dim/2]) is turned by position * base^(-2i/dim).

    scaling_factor divides the positions. The tables grow when a position beyond them is asked for.
    """
    def __init__(self, dim: int, max_seq_len: int = 2048, base: float = 10000.0, scaling_factor: float = 1.0):
        super().__init__()
        if dim % 2: raise ValueError(f'dim must be even, got {dim}')
        self.dim = dim; self.max_seq_len = max_seq_len; self.base = base; self.scaling_factor = scaling_factor; self._tables = None; self._n = 0

    def _table(self, end):
        if end > self._n:
            n = max(end, min(2 * self._n, self.max_seq_len), 64); f = [self.base ** (-2.0 * i / self.dim) / self.scaling_factor for i in range(self.dim // 2)]
            self._tables = tuple(Tensor(_NDA(_array.array('f', [g(p * w) for p in range(n) for w in f]), (n, self.dim // 2), (self.dim // 2, 1), 'float32')) for g in (_math.cos, _math.sin)); self._n = n
        return self._tables

    def rotate(self, x: Tensor, offset: int = 0) -> Tensor:
        """x (..., T, dim), whose first token is at position offset."""
        x = _t(x); T, h = x.shape[-2], self.dim // 2
        if x.shape[-1] != self.dim: raise ValueError(f'the last axis has {x.shape[-1]} elements, not {self.dim}')
        c, s = (t[offset:offset + T] for t in self._table(offset + T)); a, b = x[..., :h], x[..., h:]
        return _cat([a * c - b * s, b * c + a * s], -1)

    def forward(self, q: Tensor, k: Tensor, offset: int = 0):
        return self.rotate(q, offset), self.rotate(k, offset)

    def __repr__(self):
        return f'RotaryEmbedding(dim={self.dim}, base={self.base}, max_seq_len={self.max_seq_len})'


class KVCache:
    """Keys and values of the tokens decoded so far. They are stored without gradients."""
    def __init__(self, batch_size: int, max_seq_len: int, num_kv_heads: int, head_dim: int):
        self.batch_size = batch_size; self.max_seq_len = max_seq_len; self.num_kv_heads = num_kv_heads; self.head_dim = head_dim; self._len = 0
        self._k_buf, self._v_buf = (_nd_zeros((batch_size, num_kv_heads, max_seq_len, head_dim), dtype='float32') for _ in range(2))

    @property
    def length(self):
        return self._len

    def update(self, k_new, v_new):
        """Append keys and values (B, Hkv, T, d); returns all of them as NDArrays."""
        k, v = (t._data if isinstance(t, Tensor) else t for t in (k_new, v_new)); a, b, B = self._len, self._len + k.shape[2], k.shape[0]
        if b > self.max_seq_len: raise ValueError(f'the cache holds {self.max_seq_len} tokens, but {b} are needed')
        if B > self.batch_size or tuple(k.shape) != tuple(v.shape) or tuple(k.shape[1::2]) != (self.num_kv_heads, self.head_dim): raise ValueError(f'keys {tuple(k.shape)} and values {tuple(v.shape)} do not fit {self!r}')
        self._k_buf[:B, :, a:b] = k; self._v_buf[:B, :, a:b] = v; self._len = b
        return self._k_buf[:B, :, :b], self._v_buf[:B, :, :b]

    def reset(self):
        self._len = 0

    def __repr__(self):
        return f'KVCache(batch={self.batch_size}, max_seq_len={self.max_seq_len}, num_kv_heads={self.num_kv_heads}, head_dim={self.head_dim})'


class MultiheadFlashAttention(Module):
    """Multi-head attention on (B, T, embed_dim), with num_kv_heads < num_heads for grouped-query and 1 for multi-query attention.

    rope turns queries and keys by their positions, alibi subtracts slope * distance from the scores, window_size
    hides keys further away than that, and dropout acts on the attention weights while training.
    """
    def __init__(self, embed_dim: int, num_heads: int, num_kv_heads: int = None, dropout: float = 0.0, causal: bool = False, rope: bool = False,
                 alibi: bool = False, block_size: int = 64, window_size: int = None, bias: bool = True):
        super().__init__()
        kv = num_heads if num_kv_heads is None else num_kv_heads
        if embed_dim % num_heads or num_heads % kv: raise ValueError(f'embed_dim {embed_dim}, num_heads {num_heads} and num_kv_heads {kv} do not divide each other')
        self.embed_dim = embed_dim; self.num_heads = num_heads; self.num_kv_heads = kv; self.head_dim = embed_dim // num_heads; self.dropout = dropout
        self.causal = causal; self.use_rope = rope; self.use_alibi = alibi; self.block_size = block_size; self.window_size = window_size; self._has_bias = bias
        k = _math.sqrt(1.0 / embed_dim)
        for n, size in (('q', embed_dim), ('k', kv * self.head_dim), ('v', kv * self.head_dim), ('o', embed_dim)):
            setattr(self, n + '_proj', Tensor(_nd_uniform_fn(-k, k, (size, embed_dim)), requires_grad=True))
            setattr(self, n + '_bias', Tensor(_nd_zeros((size,), dtype='float32'), requires_grad=True) if bias else None)
        if rope: self.rope_emb = RotaryEmbedding(self.head_dim, max_seq_len=4096)
        self._alibi_slopes = _compute_alibi_slopes(num_heads) if alibi else None

    def forward(self, query: Tensor, key: Tensor = None, value: Tensor = None, kv_cache: KVCache = None, position_offset: int = None):
        """position_offset is the position of the first token; by default the number of tokens in the cache."""
        key = query if key is None else key; value = key if value is None else value; past = kv_cache.length if kv_cache is not None else 0
        at = past if position_offset is None else position_offset
        q, k, v = (_split(F.linear(t, w, b), h) for t, w, b, h in ((query, self.q_proj, self.q_bias, self.num_heads), (key, self.k_proj, self.k_bias, self.num_kv_heads), (value, self.v_proj, self.v_bias, self.num_kv_heads)))
        if self.use_rope: q, k = self.rope_emb.rotate(q, at), self.rope_emb.rotate(k, at)
        if kv_cache is not None: k, v = (Tensor(t) for t in kv_cache.update(k, v))
        o = F.flash_attention(q, k, v, self.causal, past, self.window_size, self._alibi_slopes, dropout_p=self.dropout if self.training else 0.0)
        return F.linear(_join(o), self.o_proj, self.o_bias)

    def make_kv_cache(self, max_batch_size: int, max_seq_len: int) -> KVCache:
        return KVCache(max_batch_size, max_seq_len, self.num_kv_heads, self.head_dim)

    def __repr__(self):
        extras = [n for n, on in (('RoPE', self.use_rope), ('ALiBi', self.use_alibi), ('causal', self.causal), (f'window={self.window_size}', self.window_size)) if on]
        kind = 'MHA' if self.num_kv_heads == self.num_heads else 'MQA' if self.num_kv_heads == 1 else 'GQA'
        return f'MultiheadFlashAttention({", ".join([kind, f"embed={self.embed_dim}", f"heads={self.num_heads}"] + extras)})'
