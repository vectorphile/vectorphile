"""State space models — S4 (HiPPO, diagonal form) and Mamba (selective SSM).

All computed with vectorphile tensor operations, so gradients reach every weight.
"""
from __future__ import annotations

import math as _math
from typing import Optional, Tuple

import vectorphile as vp
import vectorphile.nn as nn
import vectorphile.nn.functional as F
from vectorphile.core.tensor import Tensor
from vectorphile.nn.module import Module
from vectorphile.nn.architectures.transformer import selective_scan


# ── HiPPO matrices and discretisation ────────────────────────────────────────

def hippo_legt_matrix(N: int):
    """HiPPO A (N, N) and B (N, 1) matrices (LegS form: A_nk = -sqrt((2n+1)(2k+1)) below the diagonal,
    -(n+1) on it; B_n = sqrt(2n+1)). Returned as NDArrays."""
    n = vp.arange(N).float()
    s = (2 * n + 1) ** 0.5
    A = -(s.unsqueeze(1) * s.unsqueeze(0)) * (n.unsqueeze(1) > n.unsqueeze(0)).float() - vp.diag(n + 1)
    return A._data, s.reshape(N, 1)._data


def discretize_zoh(A, B, dt: float):
    """Bilinear (Tustin) discretisation: A_bar = (I - dt/2 A)^-1 (I + dt/2 A), B_bar = (I - dt/2 A)^-1 dt B."""
    A = A if isinstance(A, Tensor) else Tensor(A)
    B = B if isinstance(B, Tensor) else Tensor(B)
    N = A.shape[0]
    I = vp.eye(N)
    left_inv = vp.linalg.inv(I - dt / 2 * A)
    return (left_inv @ (I + dt / 2 * A))._data, (left_inv @ (dt * B))._data


# ── S4 ────────────────────────────────────────────────────────────────────────

class S4Layer(Module):
    """S4 layer (Gu et al. 2021) in its diagonal form (S4D): each of the d_model channels runs the linear
    recurrence x' = A x + B u, y = C x + D u with A the diagonal of HiPPO, discretised by zero-order hold
    with a learned step dt, and applied as a causal convolution with kernel K_l = sum_n C_n dt B_n exp(dt A_n l).

    x: (batch, length, d_model) -> (batch, length, d_model)."""

    def __init__(self, d_model: int, d_state: int = 64, dt_min: float = 0.001, dt_max: float = 0.1):
        super().__init__()
        self.d_model, self.d_state = d_model, d_state
        A_base, B_base = hippo_legt_matrix(d_state)
        self._A_base, self._B_base = A_base, B_base
        self.register_buffer('A_diag', vp.diag(Tensor(A_base)))
        self.C = nn.Parameter(vp.randn(d_model, d_state) * 0.01)
        self.D = nn.Parameter(vp.ones(d_model))
        self.log_dt = nn.Parameter(vp.rand(d_model) * (_math.log(dt_max) - _math.log(dt_min)) + _math.log(dt_min))
        self.B_proj = nn.Parameter(Tensor(B_base).reshape(1, d_state).repeat(d_model, 1))

    def _get_kernel(self, L: int) -> Tensor:
        """Convolution kernel (d_model, L)."""
        dt = self.log_dt.exp().unsqueeze(1)                                   # (D, 1)
        dtA = dt * self.A_diag.unsqueeze(0)                                    # (D, N)
        powers = vp.exp(dtA.unsqueeze(-1) * vp.arange(L).float())             # (D, N, L)
        return ((self.C * self.B_proj * dt).unsqueeze(-1) * powers).sum(dim=1)

    def forward(self, x: Tensor) -> Tensor:
        Bsz, L, D = x.shape
        K = self._get_kernel(L)
        u = F.pad(x.transpose(1, 2), (L - 1, 0))                               # (B, D, 2L-1)
        y = F.conv1d(u, K.flip(-1).unsqueeze(1), groups=D)                     # (B, D, L)
        return y.transpose(1, 2) + x * self.D


class S4(Module):
    """S4 model: pre-LayerNorm S4 layers with residuals and dropout; with num_classes, mean-pools over time
    and classifies."""

    def __init__(self, d_model: int = 256, d_state: int = 64, num_layers: int = 6, dropout: float = 0.1,
                 num_classes: Optional[int] = None):
        super().__init__()
        self.layers = nn.ModuleList([S4Layer(d_model, d_state) for _ in range(num_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(num_layers)])
        self.dropout = dropout
        self.head = nn.Linear(d_model, num_classes) if num_classes is not None else None

    def forward(self, x: Tensor) -> Tensor:
        for layer, norm in zip(self.layers, self.norms):
            x = F.dropout(layer(norm(x)) + x, self.dropout, self.training)
        if self.head is not None:
            return self.head(x.mean(dim=1))
        return x


# ── Mamba ─────────────────────────────────────────────────────────────────────

class MambaBlock(Module):
    """Mamba selective SSM block — Gu & Dao 2023, pre-LayerNorm with a residual:
    x + out_proj(selective_scan(silu(causal_depthwise_conv(in_x)), dt, A, B, C, D) * silu(z))."""

    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4, expand: int = 2,
                 dt_rank: Optional[int] = None):
        super().__init__()
        self.d_model, self.d_state, self.d_conv = d_model, d_state, d_conv
        self.d_inner = expand * d_model
        self.dt_rank = dt_rank or max(1, int(_math.ceil(d_model / 16)))
        d_in = self.d_inner
        self.norm = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, d_in * 2, bias=False)
        self.conv1d = nn.Conv1d(d_in, d_in, d_conv, groups=d_in, padding=d_conv - 1)
        self.x_proj = nn.Linear(d_in, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, d_in)
        self.A_log = nn.Parameter(vp.log(vp.arange(1, d_state + 1).float()).unsqueeze(0).repeat(d_in, 1))
        self.D_ssm = nn.Parameter(vp.ones(d_in))
        self.out_proj = nn.Linear(d_in, d_model, bias=False)
        with vp.no_grad():
            dt0 = vp.exp(vp.rand(d_in) * (_math.log(0.1) - _math.log(1e-3)) + _math.log(1e-3))
            self.dt_proj.bias.copy_(dt0 + vp.log(-vp.expm1(-dt0)))

    def forward(self, x: Tensor) -> Tensor:
        L = x.shape[1]
        xi, z = self.in_proj(self.norm(x)).chunk(2, dim=-1)
        xi = F.silu(self.conv1d(xi.transpose(1, 2))[..., :L].transpose(1, 2))
        R, N = self.dt_rank, self.d_state
        p = self.x_proj(xi)
        dt = F.softplus(self.dt_proj(p[..., :R]))
        y = selective_scan(xi, dt, -self.A_log.exp(), p[..., R:R + N], p[..., R + N:], self.D_ssm)
        return x + self.out_proj(y * F.silu(z))


class Mamba(Module):
    """Mamba — Gu & Dao 2023. A stack of MambaBlocks and a final LayerNorm.

    vocab_size: token ids in, (B, L, vocab_size) logits out through the tied embedding;
    num_classes: (B, L, d_model) in, (B, num_classes) out after mean pooling; neither: features out."""

    def __init__(self, d_model: int = 256, d_state: int = 16, d_conv: int = 4, expand: int = 2, num_layers: int = 6,
                 vocab_size: Optional[int] = None, num_classes: Optional[int] = None):
        super().__init__()
        self.d_model, self.vocab_size = d_model, vocab_size
        self.embedding = nn.Embedding(vocab_size, d_model) if vocab_size is not None else None
        self.blocks = nn.ModuleList([MambaBlock(d_model, d_state, d_conv, expand) for _ in range(num_layers)])
        self.final_norm = nn.LayerNorm(d_model)
        self.cls = nn.Linear(d_model, num_classes) if (vocab_size is None and num_classes is not None) else None

    def forward(self, x) -> Tensor:
        h = self.embedding(x.long() if isinstance(x, Tensor) else vp.tensor(x).long()) if self.embedding is not None else x
        for block in self.blocks:
            h = block(h)
        h = self.final_norm(h)
        if self.embedding is not None:
            return h @ self.embedding.weight.transpose(0, 1)
        if self.cls is not None:
            return self.cls(h.mean(dim=1))
        return h
