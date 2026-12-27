"""Multi-head attention layers. The attention itself is nn.functional.flash_attention, which works block by block
and never holds the whole weight matrix."""
from __future__ import annotations
import math
from vectorphile.nn.module import Module
from vectorphile._core.ndarray import array as _array, zeros as _zeros
from vectorphile.core import ops as _ops
from vectorphile.core.tensor import Tensor, cat as _t_cat
from vectorphile.nn import functional as F
from vectorphile.nn.layers import Linear
from vectorphile._vp_helpers import _nd_uniform_fn, _nd_zeros


def flash_attn_single_head(q: Tensor, k: Tensor, v: Tensor, scale: float | None = None) -> Tensor:
    """Attention of one head: q is (T, d), k and v are (S, d)."""
    return F.scaled_dot_product_attention(q, k, v, scale=scale)


def _split(t, heads):
    """(B, T, E) -> (B, heads, T, E / heads)"""
    return t.reshape((t.shape[0], t.shape[1], heads, -1)).transpose(1, 2)


def _join(t):
    """(B, heads, T, d) -> (B, T, heads * d)"""
    B, H, T, d = t.shape
    return t.transpose(1, 2).reshape((B, T, H * d))


class MultiHeadAttention(Module):
    """Multi-head attention with one joint weight for queries, keys and values.

    Input is (T, embed_dim), or (T, batch, embed_dim) with the sequence first; attention runs along T.
    Args:
        embed_dim, num_heads: embed_dim must be divisible by num_heads
        dropout: dropout of the attention weights while training
        bias:    add a bias to every projection
        causal:  a position sees only itself and earlier ones
    """
    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.0, bias: bool = True, causal: bool = False):
        super().__init__()
        if embed_dim % num_heads: raise ValueError(f'embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})')
        self.embed_dim = embed_dim; self.num_heads = num_heads; self.head_dim = embed_dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim); self.causal = causal; self._dropout_p = dropout
        k = math.sqrt(1.0 / embed_dim); new = lambda n: Tensor(_nd_zeros(n, dtype='float32'), requires_grad=True) if bias else None
        self._qkv_weight = Tensor(_nd_uniform_fn(-k, k, (3 * embed_dim, embed_dim)), requires_grad=True)
        self._out_weight = Tensor(_nd_uniform_fn(-k, k, (embed_dim, embed_dim)), requires_grad=True)
        self._qkv_bias = new(3 * embed_dim); self._out_bias = new(embed_dim)

    def forward(self, x: Tensor, key: Tensor | None = None, value: Tensor | None = None) -> Tensor:
        E, w, b = self.embed_dim, self._qkv_weight, self._qkv_bias; own = key is None and value is None
        key = x if key is None else key; value = key if value is None else value; flat = x.ndim == 2
        lay = (lambda t: t.unsqueeze(0)) if flat else (lambda t: t.transpose(0, 1))
        if own: qkv = F.linear(lay(x), w, b); parts = [qkv[:, :, i * E:(i + 1) * E] for i in range(3)]
        else: parts = [F.linear(lay(t), w[i * E:(i + 1) * E], None if b is None else b[i * E:(i + 1) * E]) for i, t in enumerate((x, key, value))]
        q, k, v = (_split(t, self.num_heads) for t in parts)
        o = F.scaled_dot_product_attention(q, k, v, dropout_p=self._dropout_p if self.training else 0.0, is_causal=self.causal)
        o = F.linear(_join(o), self._out_weight, self._out_bias)
        return o.squeeze(0) if flat else o.transpose(0, 1)

    def __repr__(self):
        return f'MultiHeadAttention(embed_dim={self.embed_dim}, num_heads={self.num_heads}, causal={self.causal})'


# ── PyTorch-compatible MultiheadAttention (6-parameter design) ───────────────
# This class has exactly 6 trainable parameters: q/k/v/out weights + 2 biases.
class MultiheadAttention(Module):
    """torch.nn.MultiheadAttention: the same arguments, defaults (batch_first=False) and parameter names (in_proj_weight,
    in_proj_bias, out_proj.weight, out_proj.bias; q/k/v_proj_weight when kdim or vdim differ; bias_k, bias_v)."""
    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.0, bias: bool = True, add_bias_kv: bool = False,
                 add_zero_attn: bool = False, kdim=None, vdim=None, batch_first: bool = False, device=None, dtype=None):
        super().__init__()
        from vectorphile.nn import init
        if embed_dim <= 0 or num_heads <= 0: raise ValueError('embed_dim and num_heads must be greater than 0')
        if embed_dim % num_heads: raise ValueError('embed_dim must be divisible by num_heads')
        self.embed_dim, self.num_heads, self.dropout, self.batch_first = embed_dim, num_heads, dropout, batch_first
        self.kdim = kdim if kdim is not None else embed_dim; self.vdim = vdim if vdim is not None else embed_dim
        self._qkv_same_embed_dim = self.kdim == embed_dim and self.vdim == embed_dim
        self.head_dim = embed_dim // num_heads; self.add_zero_attn = add_zero_attn
        new = lambda *sh: Tensor(_zeros(sh), requires_grad=True)
        if self._qkv_same_embed_dim:
            self.in_proj_weight = new(3 * embed_dim, embed_dim)
            for n in ('q_proj_weight', 'k_proj_weight', 'v_proj_weight'): self.register_parameter(n, None)
        else:
            self.q_proj_weight, self.k_proj_weight, self.v_proj_weight = new(embed_dim, embed_dim), new(embed_dim, self.kdim), new(embed_dim, self.vdim)
            self.register_parameter('in_proj_weight', None)
        if bias: self.in_proj_bias = new(3 * embed_dim)
        else: self.register_parameter('in_proj_bias', None)
        self.out_proj = Linear(embed_dim, embed_dim, bias=bias)
        if add_bias_kv: self.bias_k, self.bias_v = new(1, 1, embed_dim), new(1, 1, embed_dim)
        else: self.bias_k = self.bias_v = None
        if self._qkv_same_embed_dim: init.xavier_uniform_(self.in_proj_weight)
        else:
            for w in (self.q_proj_weight, self.k_proj_weight, self.v_proj_weight): init.xavier_uniform_(w)
        if bias: init.zeros_(self.in_proj_bias); init.zeros_(self.out_proj.bias)
        if add_bias_kv: init.xavier_normal_(self.bias_k); init.xavier_normal_(self.bias_v)

    @property
    def dropout_p(self): return self.dropout

    def _upgrade_state_dict(self, prefix, sd):
        """Checkpoints from older vectorphile releases: q/k/v_proj_weight for every layer and out_proj_weight/out_proj_bias."""
        from ..core.tensor import Tensor
        import vectorphile as _vp
        names = [prefix + n for n in ('q_proj_weight', 'k_proj_weight', 'v_proj_weight')]
        if self._qkv_same_embed_dim and all(n in sd for n in names) and prefix + 'in_proj_weight' not in sd:
            sd[prefix + 'in_proj_weight'] = _vp.cat([v if isinstance(v, Tensor) else Tensor(v) for v in (sd.pop(n) for n in names)], 0)
        for old, new in (('out_proj_weight', 'out_proj.weight'), ('out_proj_bias', 'out_proj.bias')):
            if prefix + old in sd and prefix + new not in sd:
                sd[prefix + new] = sd.pop(prefix + old)

    def _weights(self):
        E = self.embed_dim
        if self._qkv_same_embed_dim: w = self.in_proj_weight; return w[:E], w[E:2 * E], w[2 * E:]
        return self.q_proj_weight, self.k_proj_weight, self.v_proj_weight

    def forward(self, query: Tensor, key: Tensor = None, value: Tensor = None, key_padding_mask=None, need_weights: bool = True, attn_mask=None,
                average_attn_weights: bool = True, is_causal: bool = False, prefix_k=None, prefix_v=None, **_):
        """(output, weights or None). In a boolean mask True marks what is left out; a floating mask is added to the scores.

        prefix_k and prefix_v, of shape (P, E), are put before the projected keys and values (prefix tuning)."""
        key = query if key is None else key; value = key if value is None else value; E, h = self.embed_dim, self.num_heads
        one = query.ndim == 2
        if one: query, key, value = (t.unsqueeze(0) for t in (query, key, value))
        elif not self.batch_first: query, key, value = (t.transpose(0, 1) for t in (query, key, value))
        if one and key_padding_mask is not None and getattr(key_padding_mask, 'ndim', 2) == 1: key_padding_mask = key_padding_mask.unsqueeze(0)
        N, T = query.shape[:2]; b = self.in_proj_bias; bs = (None,) * 3 if b is None else (b[:E], b[E:2 * E], b[2 * E:])
        q, k, v = (F.linear(t, w, c) for t, w, c in zip((query, key, value), self._weights(), bs)); P = 0
        if prefix_k is not None:
            P = prefix_k.shape[0]; k, v = (_t_cat([p.unsqueeze(0).expand(N, P, E), t], 1) for p, t in ((prefix_k, k), (prefix_v, v)))
        extra = 0
        if self.bias_k is not None:
            k, v = (_t_cat([t, bb.expand(N, 1, E)], 1) for t, bb in ((k, self.bias_k), (v, self.bias_v))); extra += 1
        q, k, v = (t.reshape((N, -1, h, self.head_dim)).transpose(1, 2) for t in (q, k, v))
        if self.add_zero_attn:
            z = Tensor(_zeros((N, h, 1, self.head_dim), dtype=str(k.dtype))); k, v = _t_cat([k, z], 2), _t_cat([v, z], 2); extra += 1
        mask = None
        for m, sh in ((attn_mask, None), (key_padding_mask, (N, 1, 1, -1))):
            if m is None: continue
            m = m if isinstance(m, Tensor) else Tensor(_array(m))   # tensor operations throughout, so an ONNX trace sees the mask
            m = (m.float() * 0.0).masked_fill(m, -math.inf) if str(m.dtype) == 'bool' else m.float()
            sh_m = tuple(m.shape)
            if sh is None: sh = (1, 1) + sh_m if m.ndim == 2 else (N, h) + sh_m[1:] if m.ndim == 3 and sh_m[0] == N * h else (N, 1) + sh_m[1:] if m.ndim == 3 else sh_m
            m = m.reshape(sh); m = F.pad(m, (P, extra)) if P or extra else m; mask = m if mask is None else mask + m
        p = self.dropout if self.training else 0.0; is_causal = is_causal and attn_mask is None
        out, w = F._attention(q, k, v, mask, p, is_causal, None) if need_weights else (F.scaled_dot_product_attention(q, k, v, mask, p, is_causal), None)
        out = self.out_proj(out.transpose(1, 2).reshape((N, T, E)))
        w = None if not need_weights else w.mean(dim=1) if average_attn_weights else w
        if one: return out.squeeze(0), None if w is None else w.squeeze(0)
        return out if self.batch_first else out.transpose(0, 1), w

    def extra_repr(self): return ''

    def __repr__(self):
        return f'MultiheadAttention(\n  (out_proj): NonDynamicallyQuantizableLinear(in_features={self.embed_dim}, out_features={self.embed_dim}, bias={self.in_proj_bias is not None})\n)'


# ── Transformer building blocks ─────────────────────────────────────────────

class PositionalEncoding(Module):
    """Adds sine and cosine waves of the position (Vaswani et al. 2017) to a (sequence, batch, d_model) or (sequence, d_model) tensor."""
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__(); self.d_model, self._dropout_p = d_model, dropout
        w = [math.exp(-math.log(10000.0) * (i - i % 2) / d_model) for i in range(d_model)]
        self._pe = _array([[math.cos(p * f) if i % 2 else math.sin(p * f) for i, f in enumerate(w)] for p in range(max_len)], dtype='float32')

    def forward(self, x: Tensor) -> Tensor:
        pe = self._pe[:x.shape[0]]
        return F.dropout(x + Tensor(pe.reshape((x.shape[0], 1, self.d_model)) if x.ndim == 3 else pe), self._dropout_p, self.training)


class TransformerEncoderLayer(Module):
    """Self-attention and a feed-forward network, each with dropout, a residual connection and layer normalization."""
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int = 2048, dropout: float = 0.1, activation: str = 'relu',
                 batch_first: bool = False, norm_first: bool = False, layer_norm_eps: float = 1e-5, **kwargs):
        super().__init__()
        from vectorphile.nn.layers import Linear, LayerNorm
        self.self_attn = MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=batch_first)
        self.linear1, self.linear2 = Linear(d_model, dim_feedforward), Linear(dim_feedforward, d_model)
        self.norm1, self.norm2 = LayerNorm(d_model, layer_norm_eps), LayerNorm(d_model, layer_norm_eps)
        self._act, self.dropout_p, self.norm_first = activation, dropout, norm_first

    def _drop(self, x): return F.dropout(x, self.dropout_p, self.training)
    def _ff(self, x): return self._drop(self.linear2(self._drop((self._act if callable(self._act) else getattr(F, self._act))(self.linear1(x)))))

    def forward(self, x: Tensor, src_mask=None, src_key_padding_mask=None, is_causal: bool = False) -> Tensor:
        att = lambda t: self._drop(self.self_attn(t, t, t, attn_mask=src_mask, key_padding_mask=src_key_padding_mask, need_weights=False, is_causal=is_causal)[0])
        if self.norm_first: x = x + att(self.norm1(x)); return x + self._ff(self.norm2(x))
        x = self.norm1(x + att(x)); return self.norm2(x + self._ff(x))


class TransformerEncoder(Module):
    """A stack of num_layers copies of encoder_layer (parameter names layers.0..., as in PyTorch). enable_nested_tensor and
    mask_check are accepted for compatibility; padding masks are always applied exactly."""
    def __init__(self, encoder_layer: TransformerEncoderLayer, num_layers: int, norm=None, enable_nested_tensor: bool = True,
                 mask_check: bool = True):
        super().__init__()
        import copy
        from vectorphile.nn.container import ModuleList
        self.layers = ModuleList([copy.deepcopy(encoder_layer) for _ in range(num_layers)]); self.norm = norm
        self.num_layers = num_layers

    def forward(self, x: Tensor, mask=None, src_key_padding_mask=None, is_causal: bool = False) -> Tensor:
        for lyr in self.layers: x = lyr(x, src_mask=mask, src_key_padding_mask=src_key_padding_mask, is_causal=is_causal)
        return x if self.norm is None else self.norm(x)


class TransformerDecoderLayer(Module):
    """Self-attention, attention to the encoder's output, and a feed-forward network."""
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int = 2048, dropout: float = 0.1, activation: str = 'relu',
                 batch_first: bool = False, norm_first: bool = False, layer_norm_eps: float = 1e-5, **kwargs):
        super().__init__()
        from vectorphile.nn.layers import Linear, LayerNorm
        self.self_attn, self.multihead_attn = (MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=batch_first) for _ in range(2))
        self.linear1, self.linear2 = Linear(d_model, dim_feedforward), Linear(dim_feedforward, d_model)
        self.norm1, self.norm2, self.norm3 = (LayerNorm(d_model, layer_norm_eps) for _ in range(3))
        self._act, self.dropout_p, self.norm_first = activation, dropout, norm_first

    _drop = TransformerEncoderLayer._drop; _ff = TransformerEncoderLayer._ff

    def forward(self, x: Tensor, memory: Tensor, tgt_mask=None, memory_mask=None, tgt_key_padding_mask=None, memory_key_padding_mask=None,
                tgt_is_causal: bool = False) -> Tensor:
        own = lambda t: self._drop(self.self_attn(t, t, t, attn_mask=tgt_mask, key_padding_mask=tgt_key_padding_mask, need_weights=False, is_causal=tgt_is_causal)[0])
        other = lambda t: self._drop(self.multihead_attn(t, memory, memory, attn_mask=memory_mask, key_padding_mask=memory_key_padding_mask, need_weights=False)[0])
        if self.norm_first: x = x + own(self.norm1(x)); x = x + other(self.norm2(x)); return x + self._ff(self.norm3(x))
        x = self.norm1(x + own(x)); x = self.norm2(x + other(x)); return self.norm3(x + self._ff(x))


class TransformerDecoder(Module):
    def __init__(self, decoder_layer: TransformerDecoderLayer, num_layers: int, norm=None):
        super().__init__()
        import copy
        from vectorphile.nn.container import ModuleList
        self.layers = ModuleList([copy.deepcopy(decoder_layer) for _ in range(num_layers)]); self.norm = norm
        self.num_layers = num_layers

    def forward(self, x: Tensor, memory: Tensor, tgt_mask=None, memory_mask=None, tgt_key_padding_mask=None,
                memory_key_padding_mask=None, tgt_is_causal=None, memory_is_causal=False) -> Tensor:
        for lyr in self.layers:
            x = lyr(x, memory, tgt_mask=tgt_mask, memory_mask=memory_mask, tgt_key_padding_mask=tgt_key_padding_mask,
                    memory_key_padding_mask=memory_key_padding_mask, tgt_is_causal=bool(tgt_is_causal))
        return x if self.norm is None else self.norm(x)


class Transformer(Module):
    """torch.nn.Transformer: an encoder and a decoder stack, each ending in a LayerNorm."""
    def __init__(self, d_model: int = 512, nhead: int = 8, num_encoder_layers: int = 6, num_decoder_layers: int = 6,
                 dim_feedforward: int = 2048, dropout: float = 0.1, activation='relu', custom_encoder=None, custom_decoder=None,
                 layer_norm_eps: float = 1e-5, batch_first: bool = False, norm_first: bool = False, bias: bool = True, device=None, dtype=None):
        super().__init__()
        from vectorphile.nn.layers import LayerNorm
        kw = dict(dropout=dropout, activation=activation, batch_first=batch_first, norm_first=norm_first, layer_norm_eps=layer_norm_eps)
        self.encoder = custom_encoder if custom_encoder is not None else TransformerEncoder(
            TransformerEncoderLayer(d_model, nhead, dim_feedforward, **kw), num_encoder_layers, LayerNorm(d_model, eps=layer_norm_eps))
        self.decoder = custom_decoder if custom_decoder is not None else TransformerDecoder(
            TransformerDecoderLayer(d_model, nhead, dim_feedforward, **kw), num_decoder_layers, LayerNorm(d_model, eps=layer_norm_eps))
        self.d_model, self.nhead, self.batch_first = d_model, nhead, batch_first
        from vectorphile.nn import init
        for p in self.parameters():
            if p.ndim > 1: init.xavier_uniform_(p)

    def forward(self, src: Tensor, tgt: Tensor, src_mask=None, tgt_mask=None, memory_mask=None, src_key_padding_mask=None,
                tgt_key_padding_mask=None, memory_key_padding_mask=None, src_is_causal=None, tgt_is_causal=None, memory_is_causal=False) -> Tensor:
        memory = self.encoder(src, mask=src_mask, src_key_padding_mask=src_key_padding_mask, is_causal=bool(src_is_causal))
        return self.decoder(tgt, memory, tgt_mask=tgt_mask, memory_mask=memory_mask, tgt_key_padding_mask=tgt_key_padding_mask,
                            memory_key_padding_mask=memory_key_padding_mask, tgt_is_causal=bool(tgt_is_causal))

    @staticmethod
    def generate_square_subsequent_mask(sz, device=None, dtype=None):
        """A float (sz, sz) mask: 0 on and below the diagonal, -inf above it."""
        from vectorphile._core.ndarray import array
        return Tensor(array([[0.0 if j <= i else -math.inf for j in range(sz)] for i in range(sz)], dtype='float32'))


# ── ALiBi slopes ─────────────────────────────────────────────────────────────

def _compute_alibi_slopes(num_heads: int):
    """The ALiBi slopes of the heads: 2^(-8 i / num_heads) for i = 1 .. num_heads."""
    return [2 ** (-8.0 * (i + 1) / num_heads) for i in range(num_heads)]


class _Projected(Module):
    """Query, key, value and output projections. Input (B, T, E), or (T, E) without a batch."""
    def __init__(self, embed_dim, num_heads, out_bias=True):
        super().__init__()
        if embed_dim % num_heads: raise ValueError(f'embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})')
        self.embed_dim = embed_dim; self.num_heads = num_heads; self.head_dim = embed_dim // num_heads; self.scale = 1.0 / math.sqrt(self.head_dim)
        self.q_proj, self.k_proj, self.v_proj = (Linear(embed_dim, embed_dim, bias=False) for _ in range(3)); self.out_proj = Linear(embed_dim, embed_dim, bias=out_bias)

    def _run(self, x, context=None):
        flat = x.ndim == 2; x = x.unsqueeze(0) if flat else x; c = x if context is None else context.unsqueeze(0) if context.ndim == 2 else context
        o = self.out_proj(_join(self._attend(*(_split(p(t), self.num_heads) for p, t in ((self.q_proj, x), (self.k_proj, c), (self.v_proj, c))))))
        return o.squeeze(0) if flat else o


class BlockSparseAttention(_Projected):
    """Attention inside blocks of block_size tokens, so the work grows with T * block_size instead of T^2.

    With stride > 0 the tokens of every stride-th block are visible from everywhere. causal hides later positions.
    """
    def __init__(self, embed_dim: int, num_heads: int, block_size: int = 64, stride: int = 0, causal: bool = False):
        super().__init__(embed_dim, num_heads); self.block_size = block_size; self.stride = stride; self.causal = causal

    def forward(self, x: Tensor) -> Tensor:
        return self._run(x)

    def _attend(self, q, k, v):
        B, H, T, d = q.shape; n = self.block_size; M = -(-T // n); wide = [t for g in range(0, M, self.stride) for t in range(g * n, min(T, g * n + n))] if self.stride > 0 else []
        if M == 1: return F.flash_attention(q, k, v, self.causal, scale=self.scale)
        fold = lambda t: (F.pad(t, (0, 0, 0, M * n - T)) if M * n > T else t).reshape((B, H, M, n, d)).transpose(1, 2).reshape((B * M, H, n, d))
        fq, fk, fv = fold(q), fold(k), fold(v); mask = None
        if wide:
            idx = Tensor(_array(wide, dtype='int64')); far = lambda t: t.index_select(2, idx).unsqueeze(1).expand((B, M, H, len(wide), d)).reshape((B * M, H, len(wide), d))
            fk, fv = (_t_cat([a, far(t)], 2) for a, t in ((fk, k), (fv, v)))
        if wide or M * n > T:                         # hide the padding, a block's second copy of itself and, if causal, later tokens; padded queries see all
            inf = -math.inf; c = self.causal
            rows = [[[0.0 if at >= T or (s < T and not (c and s > at)) else inf for s in range(m * n, m * n + n)] +
                     [0.0 if at >= T or (s // n != m and not (c and s > at)) else inf for s in wide] for at in range(m * n, m * n + n)] for m in range(M)]
            mask = Tensor(_array(rows, dtype='float32')).reshape((1, M, n, n + len(wide))).expand((B, M, n, n + len(wide))).reshape((B * M, 1, n, n + len(wide)))
        o = F.flash_attention(fq, fk, fv, self.causal and mask is None, attn_mask=mask, scale=self.scale)
        o = o.reshape((B, M, H, n, d)).transpose(1, 2).reshape((B, H, M * n, d))
        return o[:, :, :T] if M * n > T else o

    def __repr__(self):
        return (f'BlockSparseAttention(embed_dim={self.embed_dim}, num_heads={self.num_heads}, block_size={self.block_size}, '
                f'stride={self.stride}, causal={self.causal})')


class RingAttention(_Projected):
    """The attention that Ring Attention (Liu et al., 2023) computes, on one device.

    The result is that of full attention, in memory proportional to the sequence length. Nothing is sent between
    devices; chunk_size, the length of the part one device would hold, does not change the result.
    """
    def __init__(self, embed_dim: int, num_heads: int, chunk_size: int = 128, causal: bool = False):
        super().__init__(embed_dim, num_heads); self.chunk_size = chunk_size; self.causal = causal

    def forward(self, x: Tensor) -> Tensor:
        return self._run(x)

    def _attend(self, q, k, v):
        return F.flash_attention(q, k, v, self.causal, scale=self.scale)

    def __repr__(self):
        return f'RingAttention(embed_dim={self.embed_dim}, num_heads={self.num_heads}, chunk_size={self.chunk_size})'


class FlashDecodeAttention(_Projected):
    """One decoding step: the new token x (B, 1, E) attends to all of the past tokens kv_cache (B, S, E).

    num_splits is accepted for compatibility: the kernel divides the work among threads itself.
    """
    def __init__(self, embed_dim: int, num_heads: int, num_splits: int = 8, causal: bool = True):
        super().__init__(embed_dim, num_heads, out_bias=False); self.num_splits = num_splits; self.causal = causal

    def forward(self, x: Tensor, kv_cache: Tensor) -> Tensor:
        if x.ndim == 2 and kv_cache.ndim == 3: return self._run(x.unsqueeze(1), kv_cache).squeeze(1)      # (B, E): one token per batch row
        return self._run(x, kv_cache)

    def _attend(self, q, k, v):
        return F.flash_attention(q, k, v, scale=self.scale)

    def __repr__(self):
        return f'FlashDecodeAttention(embed_dim={self.embed_dim}, num_heads={self.num_heads}, num_splits={self.num_splits})'
