"""RetNet — Retentive Network (Sun et al., 2023).

"Retentive Network: A Successor to Transformer for Large Language Models"
https://arxiv.org/abs/2307.08621

Three computation modes:
  - Parallel: O(N²) training, same parallelism as Transformer
  - Recurrent: O(1) per-step inference, constant memory
  - Chunkwise: O(C²N/C) balanced throughput for streaming
"""
from __future__ import annotations
import math
from typing import Optional, List, Tuple
from vectorphile.nn.module import Module
from vectorphile.nn.layers import Linear, LayerNorm
from vectorphile.core.tensor import Tensor


def _xpos_sincos(seq_len: int, dim: int, base: float = 10000.0, scale_base: float = 512.0):
    """xPos positional encoding — combines RoPE-like rotation with exponential decay."""
    half = dim // 2
    theta = [base ** (-2 * i / dim) for i in range(half)]
    # scale for xPos: s_i = (i / (d/2) + alpha) ^ (n / scale_base)
    alpha = 0.4
    scale = [(i / half + alpha) for i in range(half)]
    cos_cache, sin_cache = [], []
    for pos in range(seq_len):
        c_row, s_row = [], []
        for i in range(half):
            angle = pos * theta[i]
            sc = scale[i] ** (pos / scale_base)
            c_row.extend([math.cos(angle) * sc, math.cos(angle) * sc])
            s_row.extend([math.sin(angle) * sc, math.sin(angle) * sc])
        cos_cache.append(c_row)
        sin_cache.append(s_row)
    return cos_cache, sin_cache


class MultiScaleRetention(Module):
    """Multi-scale retention — the retention analog of multi-head attention.

    Each head uses a different decay γ_h, enabling multi-scale temporal memory.
    γ_h = 1 - 2^(−5 − floor(8h/num_heads))  (from the RetNet paper)
    """
    def __init__(self, d_model: int, num_heads: int = 8, expand_v: float = 2.0):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        v_dim = int(d_model * expand_v)
        self.v_dim_per_head = v_dim // num_heads

        # Q, K, V projections
        self.q_proj = Linear(d_model, d_model, bias=False)
        self.k_proj = Linear(d_model, d_model, bias=False)
        self.v_proj = Linear(d_model, v_dim, bias=False)
        self.out_proj = Linear(v_dim, d_model, bias=False)
        self.group_norm = LayerNorm(self.v_dim_per_head)

        # Per-head decay rates γ_h
        self.gammas = [1.0 - 2.0 ** (-5.0 - math.floor(8.0 * h / num_heads))
                       for h in range(num_heads)]

    def _get_flat(self, t: Tensor):
        d = t._data
        if hasattr(d, 'to_flat_list'): return d.to_flat_list()
        if hasattr(d, '_buf') and d._buf is not None:
            import array as _ar
            if isinstance(d._buf, (bytes, bytearray)):
                return list(_ar.array('f', d._buf))
            return list(d._buf)
        return []

    def _make_tensor(self, data, shape):
        from vectorphile._core.ndarray import array as _nd
        nd = _nd(data)
        if len(shape) > 1:
            nd = nd.reshape(shape)
        return Tensor(nd)

    def forward_parallel(self, x: Tensor) -> Tensor:
        """Parallel mode: full sequence, O(N²) — for training."""
        flat = self._get_flat(x)
        sh = x._data.shape
        N, D = sh[0], sh[1]  # (seq_len, d_model)

        q = self.q_proj(x)   # (N, d_model)
        k = self.k_proj(x)
        v = self.v_proj(x)   # (N, v_dim)

        qf = self._get_flat(q); kf = self._get_flat(k); vf = self._get_flat(v)
        H, hd, vhd = self.num_heads, self.head_dim, self.v_dim_per_head

        out_all = [[0.0] * (H * vhd) for _ in range(N)]

        for h in range(H):
            g = self.gammas[h]
            # Extract head slices
            qh = [[qf[n * D + h * hd + i] for i in range(hd)] for n in range(N)]
            kh = [[kf[n * D + h * hd + i] for i in range(hd)] for n in range(N)]
            v_off = h * vhd
            vh = [[vf[n * (H * vhd) + v_off + i] for i in range(vhd)] for n in range(N)]

            # D[m, n] = γ^(m-n) if m >= n else 0  (causal retention mask)
            # out[m] = Σ_n D[m,n] * (q[m] · k[n]) * v[n]
            for m in range(N):
                attn_sum = [0.0] * vhd
                for n in range(m + 1):
                    decay = g ** (m - n)
                    dot = sum(qh[m][i] * kh[n][i] for i in range(hd))
                    dot *= decay
                    for i in range(vhd):
                        attn_sum[i] += dot * vh[n][i]
                for i in range(vhd):
                    out_all[m][h * vhd + i] = attn_sum[i]

        # Flatten and GroupNorm per head, then out_proj
        out_flat = []
        for n in range(N):
            row = []
            for h in range(H):
                head_slice = out_all[n][h * vhd:(h + 1) * vhd]
                # GroupNorm: (x - mean) / std
                mu = sum(head_slice) / vhd
                var = sum((v - mu) ** 2 for v in head_slice) / vhd + 1e-6
                std = var ** 0.5
                row.extend([(v - mu) / std for v in head_slice])
            out_flat.extend(row)

        out_t = self._make_tensor(out_flat, (N, H * vhd))
        return self.out_proj(out_t)

    def forward_recurrent(self, x_t: Tensor, state: Optional[List] = None
                          ) -> Tuple[Tensor, List]:
        """Recurrent mode: single step, O(1) — for inference.

        state: list of H matrices, each (head_dim, v_dim_per_head)
        Returns (output_t, new_state)
        """
        H, hd, vhd = self.num_heads, self.head_dim, self.v_dim_per_head
        D = self.d_model

        q = self.q_proj(x_t)
        k = self.k_proj(x_t)
        v = self.v_proj(x_t)

        qf = self._get_flat(q); kf = self._get_flat(k); vf = self._get_flat(v)

        if state is None:
            state = [[[0.0] * vhd for _ in range(hd)] for _ in range(H)]

        new_state = []
        out_flat = []

        for h in range(H):
            g = self.gammas[h]
            qh = [qf[h * hd + i] for i in range(hd)]
            kh = [kf[h * hd + i] for i in range(hd)]
            v_off = h * vhd
            vh = [vf[v_off + i] for i in range(vhd)]

            # S_t = γ * S_{t-1} + k_t ⊗ v_t
            S = state[h]
            new_S = [[g * S[i][j] + kh[i] * vh[j] for j in range(vhd)] for i in range(hd)]
            new_state.append(new_S)

            # o_t = q_t · S_t
            head_out = [sum(qh[i] * new_S[i][j] for i in range(hd)) for j in range(vhd)]

            # GroupNorm
            mu = sum(head_out) / vhd
            var = sum((v - mu) ** 2 for v in head_out) / vhd + 1e-6
            std = var ** 0.5
            out_flat.extend([(v - mu) / std for v in head_out])

        from vectorphile._core.ndarray import array as _nd_r
        nd_r = _nd_r(out_flat).reshape((1, H * vhd))
        out_t = Tensor(nd_r)
        return self.out_proj(out_t), new_state

    def forward(self, x: Tensor, recurrent_state=None, mode: str = 'parallel'):
        if mode == 'recurrent':
            return self.forward_recurrent(x, recurrent_state)
        return self.forward_parallel(x)


class RetNetFeedForward(Module):
    """GLU-gated FFN used in RetNet (SwiGLU variant)."""
    def __init__(self, d_model: int, expand: float = 4.0 / 3.0):
        super().__init__()
        hidden = int(d_model * expand * 2)  # times 2 because GLU halves it
        self.gate_proj = Linear(d_model, hidden, bias=False)
        self.up_proj   = Linear(d_model, hidden, bias=False)
        self.down_proj = Linear(hidden, d_model, bias=False)

    def _sigmoid(self, x: Tensor) -> Tensor:
        from vectorphile.nn.functional import sigmoid
        return sigmoid(x)

    def forward(self, x: Tensor) -> Tensor:
        gate = self._sigmoid(self.gate_proj(x))
        up   = self.up_proj(x)
        gated = gate * up
        return self.down_proj(gated)


class RetNetBlock(Module):
    """Single RetNet block: retention + FFN with pre-norm."""
    def __init__(self, d_model: int, num_heads: int = 8, ffn_expand: float = 1.33):
        super().__init__()
        self.retention = MultiScaleRetention(d_model, num_heads)
        self.ffn       = RetNetFeedForward(d_model, ffn_expand)
        self.norm1     = LayerNorm(d_model)
        self.norm2     = LayerNorm(d_model)

    def forward(self, x: Tensor, state=None, mode='parallel'):
        if mode == 'recurrent':
            r, new_state = self.retention(self.norm1(x), state, mode='recurrent')
            x = x + r
            x = x + self.ffn(self.norm2(x))
            return x, new_state
        x = x + self.retention(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class RetNet(Module):
    """Retentive Network language model.

    Can train in parallel mode and infer in O(1) recurrent mode.

    Example::

        model = RetNet(vocab_size=32000, d_model=512, num_layers=6, num_heads=8)

        # Training (parallel)
        logits = model(token_ids)  # (N, vocab_size)

        # Inference (recurrent, O(1) per step)
        out, state = model.forward_recurrent(token_id, state=None)
    """
    def __init__(self, vocab_size: int, d_model: int = 512,
                 num_layers: int = 6, num_heads: int = 8,
                 ffn_expand: float = 1.33, max_seq_len: int = 2048):
        super().__init__()
        self.d_model = d_model
        self.embedding = Linear(vocab_size, d_model, bias=False)
        self.blocks = [RetNetBlock(d_model, num_heads, ffn_expand)
                       for _ in range(num_layers)]
        self.norm = LayerNorm(d_model)
        self.lm_head = Linear(d_model, vocab_size, bias=False)
        self._num_layers = num_layers

        # Register blocks as submodules
        for i, blk in enumerate(self.blocks):
            setattr(self, f'block_{i}', blk)

    def _embed(self, token_ids):
        from vectorphile._core.ndarray import array as _nd
        N = len(token_ids)
        V = self.embedding.weight._data.shape[0]
        D = self.d_model
        wf = self.embedding.weight._data.to_flat_list() if hasattr(
            self.embedding.weight._data, 'to_flat_list') else []
        flat = []
        for tid in token_ids:
            flat.extend(wf[tid * D:(tid + 1) * D])
        nd = _nd(flat)
        if N > 1:
            nd = nd.reshape((N, D))
        return Tensor(nd)

    def forward(self, token_ids: list) -> Tensor:
        """Parallel mode: takes list of token ids, returns (N, vocab_size) logits."""
        x = self._embed(token_ids)
        for blk in self.blocks:
            x = blk(x, mode='parallel')
        x = self.norm(x)
        return self.lm_head(x)

    def forward_recurrent(self, token_id: int, state: Optional[List] = None
                          ) -> Tuple[Tensor, List]:
        """Recurrent mode: single token, O(1) per step.

        Returns (logits_1d, new_state) where state is list of per-block retention states.
        """
        x = self._embed([token_id])  # (1, d_model)
        if state is None:
            state = [None] * self._num_layers
        new_state = []
        for i, blk in enumerate(self.blocks):
            x, ns = blk(x, state=state[i], mode='recurrent')
            new_state.append(ns)
        x = self.norm(x)
        logits = self.lm_head(x)  # (1, vocab_size)
        return logits, new_state
