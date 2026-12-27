"""Extra nn layers — Snake, Mamba, depthwise-separable convs, MQA, linear attention,
FRN/PowerNorm, DropPath/DropBlock, relative/ALiBi position biases, MLP-Mixer, gMLP,
ViT pieces, edge-index graph convolutions, S4, causal/WaveNet convolutions.

Every layer computes with vectorphile tensor ops, so forward passes are vectorised
and gradients reach every parameter.
"""
from __future__ import annotations
import math

import vectorphile as vp
from vectorphile.nn import functional as F
from vectorphile.nn.module import Module
from vectorphile.nn.parameter import Parameter
from vectorphile.nn.activations import (  # noqa: F401  (these layers used to be defined here)
    PReLU, GLU, CELU, LogSigmoid, Tanhshrink, Softshrink, Hardshrink, Hardtanh,
    Softplus, Threshold, Swish, Softsign, Hardsigmoid, Softmin, Softmax2d)
from vectorphile.nn.layers import (  # noqa: F401
    ChannelShuffle, ConvTranspose1d, Fold, PixelShuffle, Unfold,
    Linear, LayerNorm, Conv1d, Conv2d)
from vectorphile.core.tensor import Tensor


def _t(x):
    return x if isinstance(x, Tensor) else vp.tensor(x)


def _uniform(shape, k):
    return Parameter((vp.rand(*shape) * 2 - 1) * k)


# ── Activation layers ─────────────────────────────────────────────────────────

class Snake(Module):
    """Snake activation: x + (1/a) * sin(a*x)^2 — periodic, good for periodic signals."""
    def __init__(self, a=1.0, trainable=True):
        super().__init__()
        if trainable:
            self.a = Parameter(vp.tensor([float(a)]))
        else:
            self._a = float(a)

    def forward(self, x: Tensor) -> Tensor:
        a = self.a if hasattr(self, 'a') else self._a
        return x + vp.sin(x * a).pow(2) / a


# ── Mamba ─────────────────────────────────────────────────────────────────────

class Mamba(Module):
    """Mamba selective-SSM mixer (Gu & Dao 2023), without its own norm or residual.

    x: (B, L, d_model) → (B, L, d_model).
    """
    def __init__(self, d_model: int, d_state: int = 16, expand: int = 2,
                 dt_rank: int = None, bias: bool = True, d_conv: int = 4):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = d_model * expand
        self.d_conv = d_conv
        self.dt_rank = dt_rank or math.ceil(d_model / 16)
        self.in_proj = Linear(d_model, self.d_inner * 2, bias=bias)
        self.conv1d = Conv1d(self.d_inner, self.d_inner, kernel_size=d_conv,
                             padding=d_conv - 1, groups=self.d_inner, bias=True)
        self.x_proj = Linear(self.d_inner, self.dt_rank + d_state * 2, bias=False)
        self.dt_proj = Linear(self.dt_rank, self.d_inner, bias=True)
        # S4D-real init: A = -[1..N]; dt bias so softplus(dt) ∈ [1e-3, 1e-1]
        self.A_log = Parameter(vp.log(vp.arange(1, d_state + 1).float()).unsqueeze(0)
                               .expand(self.d_inner, d_state).contiguous())
        self.D = Parameter(vp.ones(self.d_inner))
        dt = vp.exp(vp.rand(self.d_inner) * (math.log(0.1) - math.log(1e-3)) + math.log(1e-3))
        with vp.no_grad():
            self.dt_proj.bias.copy_(dt + vp.log(-vp.expm1(-dt)))
        self.out_proj = Linear(self.d_inner, d_model, bias=bias)

    def _ssm(self, u: Tensor, state=None, return_state=False):
        """u: (B, L, d_inner) after conv + SiLU → (B, L, d_inner)."""
        from vectorphile.nn.architectures.transformer import selective_scan
        R, N = self.dt_rank, self.d_state
        x_dbl = self.x_proj(u)
        dt = F.softplus(self.dt_proj(x_dbl[..., :R]))
        Bm, Cm = x_dbl[..., R:R + N], x_dbl[..., R + N:]
        return selective_scan(u, dt, -vp.exp(self.A_log), Bm, Cm, self.D, state, return_state)

    def forward(self, x: Tensor) -> Tensor:
        B, L, _ = x.shape
        u, z = self.in_proj(x).chunk(2, dim=-1)
        u = self.conv1d(u.transpose(1, 2))[..., :L].transpose(1, 2)
        y = self._ssm(F.silu(u))
        return self.out_proj(y * F.silu(z))


# ── Convolutional layers ──────────────────────────────────────────────────────

class DepthwiseSepConv2d(Module):
    """Depthwise-separable 2-D convolution (MobileNet building block)."""

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=True):
        super().__init__()
        self.dw = Conv2d(in_channels, in_channels, kernel_size, stride=stride,
                         padding=padding, groups=in_channels, bias=False)
        self.pw = Conv2d(in_channels, out_channels, 1, bias=bias)

    def forward(self, x: Tensor) -> Tensor:
        return self.pw(self.dw(x))


class DepthwiseSepConv1d(Module):
    """Depthwise-separable 1-D convolution."""

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=True):
        super().__init__()
        self.dw = Conv1d(in_channels, in_channels, kernel_size, stride=stride,
                         padding=padding, groups=in_channels, bias=False)
        self.pw = Conv1d(in_channels, out_channels, 1, bias=bias)

    def forward(self, x: Tensor) -> Tensor:
        return self.pw(self.dw(x))


# ── Transformer / attention extras ────────────────────────────────────────────

def _add_mask(scores, attn_mask):
    if attn_mask is None:
        return scores
    m = _t(attn_mask)
    if m.dtype == vp.bool:
        return scores.masked_fill(m, float('-inf'))
    return scores + m


class MultiQueryAttention(Module):
    """Multi-Query Attention: all query heads share one key/value head (Shazeer 2019).

    forward(q, k, v, attn_mask=None, need_weights=True) → (out, head-averaged weights or None).
    A boolean mask marks with True what is left out; a float mask is added to the scores.
    """

    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.0,
                 bias: bool = True, batch_first: bool = True):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.dropout_p = dropout
        self.batch_first = batch_first
        k = math.sqrt(1.0 / embed_dim)
        self.q_proj = _uniform((embed_dim, embed_dim), k)
        self.k_proj = _uniform((self.head_dim, embed_dim), k)
        self.v_proj = _uniform((self.head_dim, embed_dim), k)
        self.out_proj = _uniform((embed_dim, embed_dim), k)
        if bias:
            self.in_proj_bias = Parameter(vp.zeros(embed_dim + 2 * self.head_dim))
            self.out_proj_bias = Parameter(vp.zeros(embed_dim))
        else:
            self.in_proj_bias = None
            self.out_proj_bias = None

    def forward(self, q: Tensor, k: Tensor = None, v: Tensor = None,
                attn_mask=None, need_weights=True):
        k = q if k is None else k
        v = k if v is None else v
        if not self.batch_first:
            q, k, v = q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)
        B, Tq, E = q.shape
        H, dh = self.num_heads, self.head_dim
        b = self.in_proj_bias
        bq, bk, bv = (None, None, None) if b is None else (b[:E], b[E:E + dh], b[E + dh:])
        Q = F.linear(q, self.q_proj, bq).reshape(B, Tq, H, dh).transpose(1, 2)
        K = F.linear(k, self.k_proj, bk).unsqueeze(1)            # (B, 1, Tk, dh)
        V = F.linear(v, self.v_proj, bv).unsqueeze(1)
        scores = _add_mask(Q @ K.transpose(-2, -1) * self.scale, attn_mask)
        w = vp.softmax(scores, dim=-1)
        w_d = F.dropout(w, self.dropout_p, self.training) if self.dropout_p else w
        out = (w_d @ V).transpose(1, 2).reshape(B, Tq, E)
        out = F.linear(out, self.out_proj, self.out_proj_bias)
        if not self.batch_first:
            out = out.transpose(0, 1)
        return out, (w.mean(dim=1) if need_weights else None)


class CrossAttention(Module):
    """Cross-Attention: query from one sequence, key/value from another.

    Returns (output, weights) like MultiheadAttention.
    """

    def __init__(self, embed_dim: int, num_heads: int, kv_dim: int = None,
                 dropout: float = 0.0, bias: bool = True):
        super().__init__()
        from vectorphile.nn.attention import MultiheadAttention
        kv_dim = kv_dim or embed_dim
        self.q_proj = MultiheadAttention(embed_dim, num_heads, dropout=dropout,
                                         bias=bias, batch_first=True)
        self.kv_dim = kv_dim
        if kv_dim != embed_dim:
            self.k_proj = Linear(kv_dim, embed_dim, bias=False)
            self.v_proj = Linear(kv_dim, embed_dim, bias=False)
        else:
            self.k_proj = None
            self.v_proj = None

    def forward(self, query: Tensor, context: Tensor, attn_mask=None):
        k = self.k_proj(context) if self.k_proj is not None else context
        v = self.v_proj(context) if self.v_proj is not None else context
        return self.q_proj(query, k, v, attn_mask=attn_mask)


class LinearAttention(Module):
    """Linear attention, O(N): φ(q)(Σ φ(k)ᵀv) / φ(q)Σφ(k), φ = elu + 1."""

    def __init__(self, embed_dim: int, num_heads: int, feature_map: str = 'elu'):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.feature_map_name = feature_map
        self.q_proj = Linear(embed_dim, embed_dim, bias=False)
        self.k_proj = Linear(embed_dim, embed_dim, bias=False)
        self.v_proj = Linear(embed_dim, embed_dim, bias=False)
        self.out_proj = Linear(embed_dim, embed_dim)

    def _phi(self, x):
        if self.feature_map_name == 'relu':
            return F.relu(x) + 1e-6
        return F.elu(x) + 1.0

    def forward(self, x: Tensor, causal: bool = False) -> Tensor:
        B, T, E = x.shape
        H, dh = self.num_heads, self.head_dim
        sp = lambda t: t.reshape(B, T, H, dh).transpose(1, 2)
        q, k, v = self._phi(sp(self.q_proj(x))), self._phi(sp(self.k_proj(x))), sp(self.v_proj(x))
        if causal:
            kv = vp.cumsum(k.unsqueeze(-1) * v.unsqueeze(-2), dim=2)          # (B,H,T,dh,dh)
            out = (q.unsqueeze(-2) @ kv).squeeze(-2)
            norm = (q * vp.cumsum(k, dim=2)).sum(dim=-1, keepdim=True)
        else:
            out = q @ (k.transpose(-2, -1) @ v)
            norm = (q * k.sum(dim=2, keepdim=True)).sum(dim=-1, keepdim=True)
        out = out / vp.clamp(norm, min=1e-6)
        return self.out_proj(out.transpose(1, 2).reshape(B, T, E))


# ── Normalization extras ──────────────────────────────────────────────────────

class FilterResponseNorm(Module):
    """Filter Response Normalization with thresholded linear unit (Singh & Krishnan 2019)."""

    def __init__(self, num_features: int, eps: float = 1e-6, learnable_eps: bool = True):
        super().__init__()
        self.eps = eps
        self.gamma = Parameter(vp.ones(1, num_features, 1, 1))
        self.beta = Parameter(vp.zeros(1, num_features, 1, 1))
        self.tau = Parameter(vp.zeros(1, num_features, 1, 1))
        self.eps_param = Parameter(vp.zeros(1)) if learnable_eps else None

    def forward(self, x: Tensor) -> Tensor:
        nu2 = (x * x).mean(dim=(2, 3), keepdim=True)
        eps = self.eps + (self.eps_param.abs() if self.eps_param is not None else 0.0)
        y = self.gamma * (x * vp.rsqrt(nu2 + eps)) + self.beta
        return vp.maximum(y, self.tau)


class PowerNorm(Module):
    """Normalise by the quadratic mean over the last dimension, then scale and shift."""

    def __init__(self, num_features: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.gamma = Parameter(vp.ones(num_features))
        self.beta = Parameter(vp.zeros(num_features))

    def forward(self, x: Tensor) -> Tensor:
        return self.gamma * (x * vp.rsqrt((x * x).mean(dim=-1, keepdim=True) + self.eps)) + self.beta


# ── Regularization ────────────────────────────────────────────────────────────

class StochasticDepth(Module):
    """Stochastic Depth / DropPath: drop whole residual branches per sample ('row')
    or for the whole batch ('batch') during training."""

    def __init__(self, drop_prob: float = 0.0, mode: str = 'row'):
        super().__init__()
        self.drop_prob = drop_prob
        self.mode = mode

    def forward(self, x: Tensor) -> Tensor:
        if not self.training or self.drop_prob == 0.0:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1) if self.mode == 'row' else (1,) * x.ndim
        mask = (vp.rand(*shape) < keep).float()
        return x * mask / keep


class DropBlock2d(Module):
    """DropBlock: structured dropout of contiguous block_size² regions (Ghiasi et al. 2018)."""

    def __init__(self, drop_prob: float = 0.1, block_size: int = 7):
        super().__init__()
        self.drop_prob = drop_prob
        self.block_size = block_size

    def forward(self, x: Tensor) -> Tensor:
        if not self.training or self.drop_prob == 0:
            return x
        N, C, H, W = x.shape
        bs = min(self.block_size, H, W)
        gamma = self.drop_prob / (bs ** 2)
        seeds = (vp.rand(N, C, H, W) < gamma).float()
        block = F.max_pool2d(seeds, bs, stride=1, padding=bs // 2)[:, :, :H, :W]
        mask = 1.0 - block
        keep = float(mask.mean().item())
        return x * mask / max(keep, 1e-6)


# ── Positional encodings ──────────────────────────────────────────────────────

class RelativePositionEncoding(Module):
    """Relative position embeddings (Shaw et al. 2018): forward(T) → (T, T, head_dim)."""

    def __init__(self, max_len: int, embed_dim: int, num_heads: int):
        super().__init__()
        self.max_len = max_len
        self.head_dim = embed_dim // num_heads
        self.rel_emb = _uniform((2 * max_len - 1, self.head_dim), math.sqrt(1.0 / self.head_dim))

    def forward(self, seq_len: int) -> Tensor:
        idx = vp.arange(seq_len)
        rel = vp.clamp(idx[:, None] - idx[None, :] + self.max_len - 1, 0, 2 * self.max_len - 2)
        return self.rel_emb[rel.long()]


class ALiBiPositionBias(Module):
    """ALiBi (Press et al. 2022): forward(T) → (num_heads, T, T) additive bias."""

    def __init__(self, num_heads: int, max_seq_len: int = 2048):
        super().__init__()
        n = 2 ** math.floor(math.log2(num_heads))
        m = 2 ** (-8 / n)
        slopes = [m ** (i + 1) for i in range(n)]
        if num_heads > n:
            em = 2 ** (-4 / n)
            slopes += [em ** (i + 1) for i in range(2 * (num_heads - n))][::2][:num_heads - n]
        self.register_buffer('slopes', vp.tensor(slopes), persistent=False)
        self._max_seq_len = max_seq_len

    @property
    def _slopes(self):
        return self.slopes

    def forward(self, seq_len: int) -> Tensor:
        pos = vp.arange(seq_len).float()
        dist = (pos[:, None] - pos[None, :]).abs()
        return -dist[None] * self.slopes[:, None, None]


# ── Misc utility layers ───────────────────────────────────────────────────────

class Lambda(Module):
    """Wraps any callable as a Module."""
    def __init__(self, fn):
        super().__init__()
        self._fn = fn

    def forward(self, *args, **kwargs):
        return self._fn(*args, **kwargs)


class Residual(Module):
    """x + module(x) shortcut."""
    def __init__(self, module: Module):
        super().__init__()
        self.module = module

    def forward(self, x: Tensor, **kwargs) -> Tensor:
        return x + self.module(x, **kwargs)


class PreNorm(Module):
    """Pre-norm wrapper: module(norm(x)). Combine with Residual for x + module(norm(x))."""
    def __init__(self, dim: int, module: Module, norm_cls=None):
        super().__init__()
        self.norm = (norm_cls or LayerNorm)(dim)
        self.module = module

    def forward(self, x: Tensor, **kwargs) -> Tensor:
        return self.module(self.norm(x), **kwargs)


class Scale(Module):
    """Learnable scalar multiplier."""
    def __init__(self, init: float = 1.0, trainable: bool = True):
        super().__init__()
        if trainable:
            self.scale = Parameter(vp.tensor([float(init)]))
        else:
            self.register_buffer('scale', vp.tensor([float(init)]))

    def forward(self, x: Tensor) -> Tensor:
        return x * self.scale


class MixerMLP(Module):
    """MLP-Mixer block (Tolstikhin et al. 2021): token-mixing then channel-mixing MLPs."""

    def __init__(self, num_patches: int, hidden_dim: int, channel_dim: int, dropout: float = 0.0):
        super().__init__()
        self.token_norm = LayerNorm(channel_dim)
        self.token_mlp_fc1 = Linear(num_patches, hidden_dim)
        self.token_mlp_fc2 = Linear(hidden_dim, num_patches)
        self.channel_norm = LayerNorm(channel_dim)
        self.channel_mlp_fc1 = Linear(channel_dim, channel_dim * 4)
        self.channel_mlp_fc2 = Linear(channel_dim * 4, channel_dim)
        self.dropout_p = dropout

    def _drop(self, x):
        return F.dropout(x, self.dropout_p, self.training) if self.dropout_p else x

    def forward(self, x: Tensor) -> Tensor:
        t = self.token_norm(x).transpose(1, 2)                       # (B, C, P)
        t = self.token_mlp_fc2(self._drop(F.gelu(self.token_mlp_fc1(t))))
        x = x + self._drop(t.transpose(1, 2))
        c = self.channel_mlp_fc2(self._drop(F.gelu(self.channel_mlp_fc1(self.channel_norm(x)))))
        return x + self._drop(c)


class GatedMLP(Module):
    """gMLP block (Liu et al. 2021): x + proj_out(u * SGU(v)), SGU = spatial linear over tokens."""

    def __init__(self, dim: int, seq_len: int, ffn_dim: int = None):
        super().__init__()
        ffn_dim = ffn_dim or dim * 6
        self.seq_len = seq_len
        self.norm = LayerNorm(dim)
        self.proj_in = Linear(dim, ffn_dim)
        self.gate_norm = LayerNorm(ffn_dim // 2)
        self.gate = Linear(seq_len, seq_len)
        with vp.no_grad():                       # near-identity gate at init
            self.gate.weight.copy_((vp.rand(seq_len, seq_len) * 2 - 1) * 1e-3)
            self.gate.bias.copy_(vp.ones(seq_len))
        self.proj_out = Linear(ffn_dim // 2, dim)

    def forward(self, x: Tensor) -> Tensor:
        h = F.gelu(self.proj_in(self.norm(x)))
        u, v = h.chunk(2, dim=-1)
        T = x.shape[1]
        v = self.gate_norm(v).transpose(1, 2)                         # (B, C, T)
        if T == self.seq_len:
            v = self.gate(v)
        else:                                                          # shorter sequence: causal slice
            v = F.linear(v, self.gate.weight[:T, :T], self.gate.bias[:T])
        return x + self.proj_out(u * v.transpose(1, 2))


class PatchEmbed(Module):
    """Image → patch tokens for ViT: (B, C, H, W) → (B, num_patches, embed_dim)."""

    def __init__(self, img_size: int = 224, patch_size: int = 16,
                 in_channels: int = 3, embed_dim: int = 768):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        self.proj = Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: Tensor) -> Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)


class VisionTransformerBlock(Module):
    """Pre-LN ViT block: x + MHA(LN(x)); x + MLP(LN(x))."""

    def __init__(self, embed_dim: int, num_heads: int, mlp_ratio: float = 4.0,
                 dropout: float = 0.0, attn_dropout: float = 0.0):
        super().__init__()
        from vectorphile.nn.attention import MultiheadAttention
        self.norm1 = LayerNorm(embed_dim)
        self.attn = MultiheadAttention(embed_dim, num_heads, dropout=attn_dropout, batch_first=True)
        self.norm2 = LayerNorm(embed_dim)
        mlp_dim = int(embed_dim * mlp_ratio)
        self.fc1 = Linear(embed_dim, mlp_dim)
        self.fc2 = Linear(mlp_dim, embed_dim)
        self.dropout_p = dropout

    def forward(self, x: Tensor) -> Tensor:
        h = self.norm1(x)
        x = x + F.dropout(self.attn(h, h, h, need_weights=False)[0], self.dropout_p, self.training)
        h = self.fc2(F.dropout(F.gelu(self.fc1(self.norm2(x))), self.dropout_p, self.training))
        return x + F.dropout(h, self.dropout_p, self.training)


# ── Graph neural networks (edge_index form, (2, E) [src, dst]) ────────────────

def _edges(edge_index):
    ei = _t(edge_index).long()
    return ei[0], ei[1]


def _scatter_sum(src_vals, index, n):
    out = vp.zeros((n,) + tuple(src_vals.shape[1:]))
    return out.index_add(0, index, src_vals)


class GCNConv(Module):
    """GCN layer (Kipf & Welling 2017): h' = D^{-1/2}(A + I)D^{-1/2} X W."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True,
                 improved: bool = False, add_self_loops: bool = True):
        super().__init__()
        self.lin = Linear(in_features, out_features, bias=False)
        self.bias = Parameter(vp.zeros(out_features)) if bias else None
        self.improved = improved
        self.add_self_loops = add_self_loops

    def forward(self, x: Tensor, edge_index, edge_weight=None) -> Tensor:
        N = x.shape[0]
        src, dst = _edges(edge_index)
        w = vp.ones(src.shape[0]) if edge_weight is None else _t(edge_weight).float()
        if self.add_self_loops:
            loop = vp.arange(N)
            src, dst = vp.cat([src, loop]), vp.cat([dst, loop])
            w = vp.cat([w, vp.full((N,), 2.0 if self.improved else 1.0)])
        deg = _scatter_sum(w, dst, N)
        dinv = vp.where(deg > 0, vp.rsqrt(vp.clamp(deg, min=1e-12)), vp.zeros_like(deg))
        norm = dinv[src] * w * dinv[dst]
        h = self.lin(x)
        out = _scatter_sum(h[src] * norm.unsqueeze(-1), dst, N)
        return out + self.bias if self.bias is not None else out


class GATConv(Module):
    """GAT layer (Veličković et al. 2018) with per-destination softmax over incoming edges."""

    def __init__(self, in_features: int, out_features: int, heads: int = 1,
                 dropout: float = 0.0, concat: bool = True, bias: bool = True,
                 negative_slope: float = 0.2, add_self_loops: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.heads = heads
        self.concat = concat
        self.negative_slope = negative_slope
        self.dropout_p = dropout
        self.add_self_loops = add_self_loops
        k = math.sqrt(1.0 / in_features)
        self.lin = _uniform((in_features, heads * out_features), k)
        self.att = _uniform((1, heads, 2 * out_features), k)
        if bias:
            self.bias_param = Parameter(vp.zeros(heads * out_features if concat else out_features))
        else:
            self.bias_param = None

    def forward(self, x: Tensor, edge_index) -> Tensor:
        N = x.shape[0]
        H, Fo = self.heads, self.out_features
        src, dst = _edges(edge_index)
        if self.add_self_loops:
            loop = vp.arange(N)
            src, dst = vp.cat([src, loop]), vp.cat([dst, loop])
        h = (x @ self.lin).reshape(N, H, Fo)
        a = self.att.reshape(H, 2 * Fo)
        e_src = (h * a[:, :Fo]).sum(dim=-1)                        # (N, H)
        e_dst = (h * a[:, Fo:]).sum(dim=-1)
        e = F.leaky_relu(e_src[src] + e_dst[dst], self.negative_slope)   # (E, H)
        e = vp.exp(e - e.max().detach())
        denom = _scatter_sum(e, dst, N)
        alpha = e / vp.clamp(denom[dst], min=1e-16)
        if self.dropout_p:
            alpha = F.dropout(alpha, self.dropout_p, self.training)
        out = _scatter_sum(h[src] * alpha.unsqueeze(-1), dst, N)   # (N, H, Fo)
        out = out.reshape(N, H * Fo) if self.concat else out.mean(dim=1)
        return out + self.bias_param if self.bias_param is not None else out


class SAGEConv(Module):
    """GraphSAGE layer (Hamilton et al. 2017): W_self x + W_neigh mean_{j→i} x_j."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.lin_self = Linear(in_features, out_features, bias=False)
        self.lin_neigh = Linear(in_features, out_features, bias=bias)

    def forward(self, x: Tensor, edge_index) -> Tensor:
        N = x.shape[0]
        src, dst = _edges(edge_index)
        agg = _scatter_sum(x[src], dst, N)
        cnt = vp.clamp(_scatter_sum(vp.ones(src.shape[0]), dst, N), min=1.0)
        return self.lin_self(x) + self.lin_neigh(agg / cnt.unsqueeze(-1))


class EdgeConv(Module):
    """EdgeConv (Wang et al. 2019): max over k-NN of MLP([x_i, x_j - x_i])."""

    def __init__(self, in_features: int, out_features: int, k: int = 20):
        super().__init__()
        self.k = k
        self.fc1 = Linear(in_features * 2, out_features)
        self.fc2 = Linear(out_features, out_features)

    def _knn(self, x, k):
        with vp.no_grad():
            sq = (x * x).sum(dim=-1)
            dist = sq[:, None] + sq[None, :] - 2 * (x @ x.transpose(0, 1))
            dist = dist + vp.eye(x.shape[0]) * 1e30                 # exclude self
            return vp.topk(-dist, k, dim=1)[1]

    def forward(self, x: Tensor) -> Tensor:
        N, C = x.shape
        k = min(self.k, N - 1)
        idx = self._knn(x, k)                                       # (N, k)
        x_j = x[idx.reshape(-1)].reshape(N, k, C)
        x_i = x.unsqueeze(1).expand(N, k, C)
        h = self.fc2(F.relu(self.fc1(vp.cat([x_i, x_j - x_i], dim=-1))))
        return vp.amax(h, dim=1)


# ── State-space models ────────────────────────────────────────────────────────

class S4Block(Module):
    """Diagonal S4 (S4D) block: causal convolution with kernel
    K[t, d] = Re Σ_n C[d,n] B[d,n] Δ_d exp(t Δ_d A[d,n]),  A = -|A_re| + i A_im.
    """

    def __init__(self, d_model: int, d_state: int = 64, l_max: int = 1024, bidirectional: bool = False):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.l_max = l_max
        self.bidirectional = bidirectional
        k = math.sqrt(1.0 / d_model)
        self.A_re = Parameter(vp.rand(d_model, d_state) * -1.0 - 0.01)
        self.A_im = Parameter((vp.rand(d_model, d_state) * 2 - 1) * math.pi)
        self.B = _uniform((d_model, d_state), k)
        self.C = _uniform((d_model, d_state), k)
        self.D = _uniform((d_model,), k)
        self.log_dt = Parameter(vp.rand(d_model) * 4 - 5)
        if bidirectional:
            self.C_rev = _uniform((d_model, d_state), k)
        self.norm = LayerNorm(d_model)
        self.output_proj = Linear(d_model, d_model)

    def kernel(self, L: int, C=None) -> Tensor:
        """(d_model, L) convolution kernel."""
        dt = vp.exp(vp.clamp(self.log_dt, -20.0, 5.0)).unsqueeze(-1)          # (D, 1)
        t = vp.arange(L).float()                                               # (L,)
        dtA_re = (-self.A_re.abs() * dt).unsqueeze(-1)                         # (D, N, 1)
        dtA_im = (self.A_im * dt).unsqueeze(-1)
        mag = vp.exp(dtA_re * t)                                               # (D, N, L)
        ph = dtA_im * t
        coef = ((self.C if C is None else C) * self.B * dt).unsqueeze(-1)      # (D, N, 1)
        return (coef * mag * vp.cos(ph)).sum(dim=1)                            # (D, L)

    def _conv(self, u, K):
        """Causal depthwise conv. u: (B, D, L), K: (D, L)."""
        L = u.shape[-1]
        return F.conv1d(F.pad(u, (L - 1, 0)), K.flip(-1).unsqueeze(1), groups=self.d_model)

    def forward(self, x: Tensor) -> Tensor:
        B, L, D = x.shape
        u = x.transpose(1, 2)
        y = self._conv(u, self.kernel(L))
        if self.bidirectional:
            y = y + self._conv(u.flip(-1), self.kernel(L, self.C_rev)).flip(-1)
        y = y.transpose(1, 2) + x * self.D
        return self.output_proj(F.gelu(self.norm(y)))


# ── Signal processing layers ──────────────────────────────────────────────────

class CausalConv1d(Module):
    """Causal 1-D convolution: output at t depends only on inputs at t' <= t."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int,
                 dilation: int = 1, bias: bool = True):
        super().__init__()
        self.padding = (kernel_size - 1) * dilation
        self.conv = Conv1d(in_channels, out_channels, kernel_size,
                           padding=0, dilation=dilation, bias=bias)

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(F.pad(x, (self.padding, 0)) if self.padding else x)


class WaveNetBlock(Module):
    """WaveNet residual block: gated tanh·σ activation, 1×1 residual and skip convs.

    forward(x, skip_acc=None) → (residual_out, skip or skip_acc + skip).
    """

    def __init__(self, residual_channels: int, skip_channels: int,
                 dilation: int = 1, kernel_size: int = 2):
        super().__init__()
        self.dilated_conv = CausalConv1d(residual_channels, 2 * residual_channels,
                                         kernel_size=kernel_size, dilation=dilation)
        self.skip_conv = Conv1d(residual_channels, skip_channels, 1)
        self.res_conv = Conv1d(residual_channels, residual_channels, 1)

    def forward(self, x: Tensor, skip_acc=None):
        a, b = self.dilated_conv(x).chunk(2, dim=1)
        z = vp.tanh(a) * vp.sigmoid(b)
        skip = self.skip_conv(z)
        res = x + self.res_conv(z)
        return res, (skip if skip_acc is None else skip_acc + skip)


__all__ = [
    'PReLU', 'GLU', 'Swish', 'Snake',
    'ConvTranspose1d', 'DepthwiseSepConv2d', 'DepthwiseSepConv1d',
    'PixelShuffle', 'ChannelShuffle', 'Unfold', 'Fold',
    'MultiQueryAttention', 'CrossAttention', 'LinearAttention',
    'FilterResponseNorm', 'PowerNorm',
    'StochasticDepth', 'DropBlock2d',
    'RelativePositionEncoding', 'ALiBiPositionBias',
    'Lambda', 'Residual', 'PreNorm', 'Scale',
    'MixerMLP', 'GatedMLP', 'PatchEmbed', 'VisionTransformerBlock',
    'GCNConv', 'GATConv', 'SAGEConv', 'EdgeConv',
    'S4Block', 'Mamba',
    'CausalConv1d', 'WaveNetBlock',
    'Softsign', 'Hardsigmoid', 'Softmin', 'Softmax2d',
]
