"""Graph neural networks on dense adjacency matrices — GCN, GAT, GraphSAGE, GIN.

x: (N, F) node features; adj: (N, N) adjacency (a Tensor, NDArray or nested list; nonzero = edge).
All computed with vectorphile tensor operations, so gradients reach every weight.
"""
from __future__ import annotations

import math as _math
from typing import List, Optional

import vectorphile as vp
import vectorphile.nn as nn
import vectorphile.nn.functional as F
from vectorphile.core.tensor import Tensor
from vectorphile.nn.module import Module
from vectorphile.nn.architectures.attention import _t


def _adj(adj) -> Tensor:
    return _t(adj).float().detach()


def _with_self_loops(a: Tensor) -> Tensor:
    N = a.shape[0]
    eye = vp.eye(N)
    return a * (1 - eye) + eye                        # exactly one self-loop per node


def _normalize_adj(adj):
    """Symmetric normalisation with self-loops: D^-1/2 (A + I) D^-1/2."""
    a = _with_self_loops(_adj(adj))
    d = a.sum(dim=1) ** -0.5
    out = d.unsqueeze(1) * a * d.unsqueeze(0)
    return out if isinstance(adj, Tensor) else out._data


def _degree_norm_adj(adj):
    """Row normalisation with self-loops: D^-1 (A + I)."""
    a = _with_self_loops(_adj(adj))
    out = a / a.sum(dim=1, keepdim=True)
    return out if isinstance(adj, Tensor) else out._data


def _param(*shape, scale):
    return nn.Parameter(vp.randn(*shape) * scale)


# ── GCN ───────────────────────────────────────────────────────────────────────

class GCNLayer(Module):
    """Graph convolution — Kipf & Welling 2017:  H' = act(D^-1/2 (A+I) D^-1/2 H W + b)."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True, activation: str = 'relu'):
        super().__init__()
        self.activation = activation
        self.weight = _param(in_features, out_features, scale=_math.sqrt(2.0 / in_features))
        self.bias = nn.Parameter(vp.zeros(out_features)) if bias else None

    def forward(self, x: Tensor, adj) -> Tensor:
        out = _normalize_adj(_adj(adj)) @ (x @ self.weight)
        if self.bias is not None:
            out = out + self.bias
        return F.relu(out) if self.activation == 'relu' else out


class GCN(Module):
    """Graph Convolutional Network: GCN layers with dropout, then a linear GCN output layer."""

    def __init__(self, in_features: int, hidden_dims: List[int], out_features: int, dropout: float = 0.5):
        super().__init__()
        self.dropout = dropout
        dims = [in_features] + list(hidden_dims)
        self.layers = nn.ModuleList([GCNLayer(dims[i], dims[i + 1]) for i in range(len(dims) - 1)])
        self.out_layer = GCNLayer(dims[-1], out_features, activation='none')

    def forward(self, x: Tensor, adj) -> Tensor:
        a = _adj(adj)
        for layer in self.layers:
            x = F.dropout(layer(x, a), self.dropout, self.training)
        return self.out_layer(x, a)


# ── GAT ───────────────────────────────────────────────────────────────────────

class GATLayer(Module):
    """Graph attention — Veličković et al. 2018. For each head k:
    alpha_ij = softmax_j over neighbours (and self) of LeakyReLU(a_k^T [W_k h_i || W_k h_j]);
    h_i' = sum_j alpha_ij W_k h_j. Heads are concatenated (followed by ELU) or averaged."""

    def __init__(self, in_features: int, out_features: int, num_heads: int = 4, dropout: float = 0.6,
                 alpha: float = 0.2, concat: bool = True):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        self.num_heads, self.dropout, self.alpha_lr, self.concat = num_heads, dropout, alpha, concat
        self.W = _param(num_heads, in_features, out_features, scale=_math.sqrt(2.0 / in_features))
        self.a = _param(num_heads, 2 * out_features, scale=0.1)

    def forward(self, x: Tensor, adj) -> Tensor:
        a = _with_self_loops(_adj(adj))
        Fo = self.out_features
        h = x.unsqueeze(0) @ self.W                              # (H, N, Fo)
        src = (h * self.a[:, :Fo].unsqueeze(1)).sum(dim=-1)      # (H, N)
        dst = (h * self.a[:, Fo:].unsqueeze(1)).sum(dim=-1)
        e = F.leaky_relu(src.unsqueeze(2) + dst.unsqueeze(1), self.alpha_lr)   # (H, N, N)
        e = e.masked_fill(a.unsqueeze(0) == 0, float('-inf'))
        att = F.dropout(F.softmax(e, dim=-1), self.dropout, self.training)
        out = att @ h                                            # (H, N, Fo)
        if self.concat:
            return F.elu(out.permute(1, 0, 2).reshape(x.shape[0], self.num_heads * Fo))
        return out.mean(dim=0)


class GAT(Module):
    """Graph Attention Network: (num_layers - 1) multi-head GAT layers, then a single-head output layer."""

    def __init__(self, in_features: int, hidden_dim: int, out_features: int, num_heads: int = 4,
                 num_layers: int = 2, dropout: float = 0.6):
        super().__init__()
        self.dropout = dropout
        layers, in_dim = [], in_features
        for _ in range(num_layers - 1):
            layers.append(GATLayer(in_dim, hidden_dim, num_heads, dropout, concat=True))
            in_dim = hidden_dim * num_heads
        self.layers = nn.ModuleList(layers)
        self.out_layer = GATLayer(in_dim, out_features, num_heads=1, dropout=dropout, concat=False)

    def forward(self, x: Tensor, adj) -> Tensor:
        a = _adj(adj)
        for layer in self.layers:
            x = layer(F.dropout(x, self.dropout, self.training), a)
        return self.out_layer(F.dropout(x, self.dropout, self.training), a)


# ── GraphSAGE ─────────────────────────────────────────────────────────────────

class SAGELayer(Module):
    """GraphSAGE layer — Hamilton, Ying & Leskovec 2017:
    h_v' = relu(normalize(W [h_v || AGG({h_u : u in N(v)})] + b)), AGG = 'mean' or 'max' (self excluded)."""

    def __init__(self, in_features: int, out_features: int, aggregator: str = 'mean', bias: bool = True):
        super().__init__()
        self.aggregator = aggregator
        self.W = _param(in_features * 2, out_features, scale=_math.sqrt(2.0 / (in_features * 2)))
        self.b = nn.Parameter(vp.zeros(out_features)) if bias else None

    def _aggregate(self, h: Tensor, adj) -> Tensor:
        a = _adj(adj)
        a = a * (1 - vp.eye(a.shape[0]))
        a = (a != 0).float()
        deg = a.sum(dim=1, keepdim=True)
        if self.aggregator == 'max':
            big = h.unsqueeze(0).expand(a.shape[0], *h.shape)               # (N, N, F)
            m = big.masked_fill((a == 0).unsqueeze(-1), float('-inf')).max(dim=1)[0]
            return vp.where(deg > 0, m, vp.zeros_like(m))
        return (a @ h) / deg.clamp(min=1.0)

    def forward(self, x: Tensor, adj) -> Tensor:
        out = vp.cat([x, self._aggregate(x, adj)], dim=-1) @ self.W
        if self.b is not None:
            out = out + self.b
        return F.relu(out / out.norm(dim=-1, keepdim=True).clamp(min=1e-6))


class GraphSAGE(Module):
    """GraphSAGE: SAGE layers with dropout, then a linear output layer."""

    def __init__(self, in_features: int, hidden_dims: List[int], out_features: int, aggregator: str = 'mean',
                 dropout: float = 0.0):
        super().__init__()
        self.dropout = dropout
        dims = [in_features] + list(hidden_dims)
        self.layers = nn.ModuleList([SAGELayer(dims[i], dims[i + 1], aggregator) for i in range(len(dims) - 1)])
        self.out_w = _param(dims[-1], out_features, scale=0.02)
        self.out_b = nn.Parameter(vp.zeros(out_features))

    def forward(self, x: Tensor, adj) -> Tensor:
        a = _adj(adj)
        for layer in self.layers:
            x = F.dropout(layer(x, a), self.dropout, self.training)
        return x @ self.out_w + self.out_b


# ── GIN ───────────────────────────────────────────────────────────────────────

class GINLayer(Module):
    """Graph Isomorphism Network layer — Xu et al. 2019:
    h_v' = MLP((1 + eps) h_v + sum_{u in N(v)} h_u), MLP = Linear → BatchNorm → ReLU → Linear → ReLU."""

    def __init__(self, in_features: int, out_features: int, eps: float = 0.0, train_eps: bool = True,
                 mlp_hidden: Optional[int] = None):
        super().__init__()
        mlp_hidden = mlp_hidden or out_features
        self.train_eps_flag = train_eps
        if train_eps:
            self.epsilon = nn.Parameter(vp.tensor([float(eps)]))
        else:
            self.register_buffer('epsilon', vp.tensor([float(eps)]))
        self.w1 = _param(in_features, mlp_hidden, scale=_math.sqrt(2.0 / in_features))
        self.b1 = nn.Parameter(vp.zeros(mlp_hidden))
        self.w2 = _param(mlp_hidden, out_features, scale=_math.sqrt(2.0 / mlp_hidden))
        self.b2 = nn.Parameter(vp.zeros(out_features))
        self.bn_w = nn.Parameter(vp.ones(mlp_hidden))
        self.bn_b = nn.Parameter(vp.zeros(mlp_hidden))
        self.register_buffer('running_mean', vp.zeros(mlp_hidden))
        self.register_buffer('running_var', vp.ones(mlp_hidden))
        self.momentum = 0.1

    def _bn(self, x: Tensor) -> Tensor:
        if self.training and x.shape[0] > 1:
            mean = x.mean(dim=0)
            var = ((x - mean) ** 2).mean(dim=0)
            with vp.no_grad():
                n = x.shape[0]
                self.running_mean.copy_((1 - self.momentum) * self.running_mean + self.momentum * mean.detach())
                self.running_var.copy_((1 - self.momentum) * self.running_var + self.momentum * var.detach() * n / (n - 1))
        else:
            mean, var = self.running_mean, self.running_var
        return (x - mean) / (var + 1e-5) ** 0.5 * self.bn_w + self.bn_b

    def forward(self, x: Tensor, adj) -> Tensor:
        a = _adj(adj)
        a = a * (1 - vp.eye(a.shape[0]))
        h = (1 + self.epsilon) * x + a @ x
        h = F.relu(self._bn(h @ self.w1 + self.b1))
        return F.relu(h @ self.w2 + self.b2)


class GIN(Module):
    """Graph Isomorphism Network for graph classification: GIN layers, a readout ('sum', 'mean' or 'max')
    of every layer's node features, concatenated, then a two-layer MLP.

    batch: optional (N,) graph index of each node (several graphs in one adjacency); returns (num_graphs, out)."""

    def __init__(self, in_features: int, hidden_dim: int, out_features: int, num_layers: int = 5,
                 dropout: float = 0.5, readout: str = 'sum'):
        super().__init__()
        self.dropout, self.readout, self.num_layers = dropout, readout, num_layers
        self.layers = nn.ModuleList([GINLayer(in_features if i == 0 else hidden_dim, hidden_dim) for i in range(num_layers)])
        self.mlp_w1 = _param(hidden_dim * num_layers, hidden_dim, scale=0.02)
        self.mlp_b1 = nn.Parameter(vp.zeros(hidden_dim))
        self.mlp_w2 = _param(hidden_dim, out_features, scale=0.02)
        self.mlp_b2 = nn.Parameter(vp.zeros(out_features))

    def _pool(self, h: Tensor, groups=None) -> Tensor:
        if groups is None:
            if self.readout == 'max':
                return h.max(dim=0, keepdim=True)[0]
            if self.readout == 'mean':
                return h.mean(dim=0, keepdim=True)
            return h.sum(dim=0, keepdim=True)
        idx, G = groups
        if self.readout == 'max':
            return vp.cat([h[vp.tensor(ix)].max(dim=0, keepdim=True)[0] for ix in idx], dim=0)
        rows = vp.tensor([g for g, ix in enumerate(idx) for _ in ix]).long()
        order = vp.tensor([i for ix in idx for i in ix]).long()
        s = vp.zeros(G, h.shape[1]).index_add(0, rows, h[order])
        if self.readout == 'mean':
            s = s / vp.tensor([[float(len(ix))] for ix in idx])
        return s

    def forward(self, x: Tensor, adj, batch=None) -> Tensor:
        a = _adj(adj)
        groups = None
        if batch is not None:
            b = [int(v) for v in (_t(batch).reshape(-1).tolist() if not isinstance(batch, (list, tuple)) else batch)]
            G = max(b) + 1
            groups = ([[i for i, g in enumerate(b) if g == k] for k in range(G)], G)
        reprs = []
        for layer in self.layers:
            x = F.dropout(layer(x, a), self.dropout, self.training)
            reprs.append(self._pool(x, groups))
        h = F.dropout(F.relu(vp.cat(reprs, dim=-1) @ self.mlp_w1 + self.mlp_b1), self.dropout, self.training)
        return h @ self.mlp_w2 + self.mlp_b2
