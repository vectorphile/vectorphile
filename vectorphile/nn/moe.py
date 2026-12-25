"""Mixtures of experts: a router sends every token to a few of many feed-forward networks.

    moe = SparseMoE(input_dim=512, num_experts=8, expert_dim=2048, top_k=2)
    out, aux_loss = moe(x)            # add aux_loss to the training loss: it keeps the load balanced

Each expert runs once, on all of its tokens together. Router and experts get gradients.
"""
from __future__ import annotations
from typing import Optional, Tuple
from vectorphile._core.ndarray import zeros
from vectorphile.core.tensor import Tensor, cat as _cat, randn as _randn
from vectorphile.nn import functional as F
from vectorphile.nn.container import ModuleList
from vectorphile.nn.layers import Linear
from vectorphile.nn.module import Module


class Expert(Module):
    """Two linear layers with an activation ('relu', 'gelu' or 'silu') between them."""
    def __init__(self, input_dim: int, expert_dim: int, output_dim: Optional[int] = None, activation: str = 'relu', dropout: float = 0.0):
        super().__init__()
        self.fc1 = Linear(input_dim, expert_dim); self.fc2 = Linear(expert_dim, output_dim or input_dim); self._act = {'relu': F.relu, 'gelu': F.gelu, 'silu': F.silu}[activation]; self._dropout = dropout

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(F.dropout(self._act(self.fc1(x)), self._dropout, self.training))


def _dispatch(x, chosen, weights, experts, out_dim=None, capacity=None):
    """sum over k of weights[n, k] * experts[chosen[n, k]](x[n]), for x (N, D). An expert takes no more than capacity tokens."""
    N, K = chosen.shape; where = [[] for _ in experts]; w = weights.reshape((N * K,)); parts, rows = [], []
    for at, e in enumerate(chosen.to_flat_list()):
        if capacity is None or len(where[int(e)]) < capacity: where[int(e)].append(at)
    for expert, at in zip(experts, where):
        if not at: continue
        r = [i // K for i in at]; parts.append(expert(x.index_select(0, r)) * w.index_select(0, at).unsqueeze(1)); rows += r
    return Tensor(zeros((N, parts[0].shape[1]), dtype=str(parts[0]._data.dtype))).index_add(0, rows, _cat(parts, 0))


class TopKRouter(Module):
    """For tokens (N, D): the weights of the top_k experts of each (N, k), adding up to 1, their numbers (N, k) and all scores (N, experts)."""
    def __init__(self, input_dim: int, num_experts: int, top_k: int = 2, noise: float = 0.0):
        super().__init__(); self.gate = Linear(input_dim, num_experts, bias=False); self.top_k = top_k; self.noise = noise

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        s = self.gate(x)
        if self.noise > 0 and self.training: s = s + _randn(*s.shape) * self.noise
        best, i = s.topk(self.top_k, dim=-1); return F.softmax(best, dim=-1), i, s


class SparseMoE(Module):
    """Every token goes to its top_k experts. Returns (output like x, load-balancing loss of shape (1,)).

    noise is the standard deviation of the noise on the router scores while training; lb_alpha scales the loss.
    """
    def __init__(self, input_dim: int, num_experts: int = 8, expert_dim: int = 512, top_k: int = 2, output_dim: Optional[int] = None, noise: float = 0.01, lb_alpha: float = 0.01):
        super().__init__(); self.num_experts = num_experts; self.top_k = top_k; self.lb_alpha = lb_alpha
        self.router = TopKRouter(input_dim, num_experts, top_k, noise); self.experts = ModuleList(Expert(input_dim, expert_dim, output_dim) for _ in range(num_experts))

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        flat = x.reshape((-1, x.shape[-1])); w, i, s = self.router(flat); y = _dispatch(flat, i._data, w, self.experts)
        load = F.softmax(s, dim=-1).mean(dim=0)
        return y.reshape(tuple(x.shape[:-1]) + (y.shape[-1],)), ((load * load).sum() * (self.num_experts * self.lb_alpha)).reshape((1,))


class MixtureOfExperts(SparseMoE):
    """Another name for SparseMoE."""


class SwitchFeedForward(Module):
    """Switch Transformer layer (Fedus et al., 2021): each token goes to one expert.

    An expert takes at most capacity_factor * tokens / experts of them; the output is 0 for the rest. Returns (output, loss of shape (1,)).
    """
    def __init__(self, input_dim: int, num_experts: int = 8, expert_dim: int = 512, capacity_factor: float = 1.25, dropout: float = 0.1):
        super().__init__(); self.num_experts = num_experts; self.capacity_factor = capacity_factor
        self.gate = Linear(input_dim, num_experts, bias=False); self.experts = ModuleList(Expert(input_dim, expert_dim, dropout=dropout) for _ in range(num_experts))

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        flat = x.reshape((-1, x.shape[-1])); N, E = flat.shape[0], self.num_experts; p = F.softmax(self.gate(flat), dim=-1); w, i = p.topk(1, dim=-1)
        y = _dispatch(flat, i._data, w, self.experts, capacity=max(1, int(self.capacity_factor * N / E)))
        sent = F.one_hot(i.reshape((N,)), E).float().mean(dim=0)
        return y.reshape(tuple(x.shape)), ((sent * p.mean(dim=0)).sum() * E).reshape((1,))


class SortedDispatchMoE(Module):
    """Every token goes to its top_k experts, weighted by their renormalised probabilities. Returns (output, loss of shape (1,)).

    An expert takes at most capacity_factor * tokens * top_k / experts tokens; with capacity_factor=None there is no limit.
    """
    def __init__(self, dim: int, num_experts: int, expert_dim: int, top_k: int = 2, capacity_factor: Optional[float] = 1.25, dropout: float = 0.0, activation: str = 'gelu'):
        super().__init__(); self.dim = dim; self.num_experts = num_experts; self.expert_dim = expert_dim; self.top_k = top_k; self.capacity_factor = capacity_factor
        self.gate = Linear(dim, num_experts, bias=False); self.experts = ModuleList(Expert(dim, expert_dim, dim, activation, dropout) for _ in range(num_experts))

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        flat = x.reshape((-1, self.dim)); N, E, K = flat.shape[0], self.num_experts, self.top_k; s = self.gate(flat); best, i = s.topk(K, dim=-1)
        y = _dispatch(flat, i._data, F.softmax(best, dim=-1), self.experts, capacity=None if self.capacity_factor is None else max(1, int(self.capacity_factor * N * K / E)))
        load = F.softmax(s, dim=-1).mean(dim=0)
        return y.reshape(tuple(x.shape)), ((load * load).sum() * E).reshape((1,))


class MixtureOfDepths(Module):
    """Mixture of Depths (Raposo et al., 2024): only the best-scored part of the tokens goes through the block.

    The score, squashed to 0..1, blends the block's output with its input, so the router learns; the other tokens pass unchanged.
    """
    def __init__(self, block: Module, dim: int, capacity: float = 0.5):
        super().__init__(); self.block = block; self.dim = dim; self.capacity = capacity; self.router = Linear(dim, 1, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        flat = x.reshape((-1, self.dim)); N = flat.shape[0]; s = self.router(flat).reshape((N,)); best, i = s.topk(max(1, int(self.capacity * N)), dim=0)
        i = sorted(int(v) for v in i._data.to_flat_list()); some = flat.index_select(0, i)
        return flat.index_add(0, i, (self.block(some) - some) * s.index_select(0, i).sigmoid().unsqueeze(1)).reshape(tuple(x.shape))


class ExpertChoiceMoE(Module):
    """Expert choice routing (Zhou et al., 2022): every expert picks its capacity_factor * tokens / experts best tokens, so all have equal load."""
    def __init__(self, dim: int, num_experts: int, expert_dim: int, capacity_factor: float = 1.0):
        super().__init__(); self.dim = dim; self.num_experts = num_experts; self.expert_dim = expert_dim; self.capacity_factor = capacity_factor
        self.gate = Linear(dim, num_experts, bias=False); self.experts = ModuleList(Expert(dim, expert_dim, dim, 'gelu') for _ in range(num_experts))

    def forward(self, x: Tensor) -> Tensor:
        flat = x.reshape((-1, self.dim)); N = flat.shape[0]; k = min(N, max(1, int(self.capacity_factor * N / self.num_experts))); w, i = F.softmax(self.gate(flat), dim=-1).topk(k, dim=0); parts, rows = [], []
        for e, expert in enumerate(self.experts):
            r = [int(v) for v in i._data[:, e].to_flat_list()]; parts.append(expert(flat.index_select(0, r)) * w[:, e:e + 1]); rows += r
        return Tensor(zeros(tuple(flat.shape), dtype='float32')).index_add(0, rows, _cat(parts, 0)).reshape(tuple(x.shape))
