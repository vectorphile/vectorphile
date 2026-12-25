"""xLSTM — Extended Long Short-Term Memory (Beck et al., 2024).

"xLSTM: Extended Long Short-Term Memory"
https://arxiv.org/abs/2405.04517

Two new cell types:
  sLSTM — scalar memory, exponential gating, stabilized via log-space
  mLSTM — matrix memory cell, fully parallelizable like attention

Usage::

    from vectorphile.nn.architectures.xlstm import xLSTM, sLSTMCell, mLSTMCell

    model = xLSTM(vocab_size=32000, d_model=512, num_layers=6)
    logits = model(token_ids)
"""
from __future__ import annotations
import math
from typing import Optional, Tuple, List
from vectorphile.nn.module import Module
from vectorphile.nn.layers import Linear, LayerNorm
from vectorphile.core.tensor import Tensor


def _safe_exp(x: float, clamp: float = 20.0) -> float:
    return math.exp(max(-clamp, min(clamp, x)))


def _logsumexp(a: float, b: float) -> float:
    """log(exp(a) + exp(b)) in numerically stable form."""
    if a > b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


class sLSTMCell(Module):
    """Scalar LSTM cell with exponential gating (sLSTM).

    Key innovation: input and forget gates are exponential (not sigmoid),
    with log-domain normalizer m to prevent overflow.

    State: (h, c, n, m)  where m = log-normalizer, n = normalizer count
    """
    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.input_size  = input_size
        self.hidden_size = hidden_size

        # Combined projection for z, i, f, o
        self.W = Linear(input_size,  4 * hidden_size, bias=True)
        self.R = Linear(hidden_size, 4 * hidden_size, bias=False)

    def forward(self, x: Tensor, state: Optional[Tuple] = None
                ) -> Tuple[Tensor, Tuple]:
        """Single step.

        Args:
            x: (1, input_size) or (input_size,)
            state: (h, c, n, m) each (hidden_size,) flat list, or None

        Returns:
            (h_new Tensor, (h_list, c_list, n_list, m_list))
        """
        d = self.hidden_size
        if state is None:
            h = [0.0] * d; c = [0.0] * d
            n = [1.0]  * d; m = [0.0] * d
        else:
            h, c, n, m = state

        def _fl(t: Tensor):
            dat = t._data
            if hasattr(dat, 'to_flat_list'): return dat.to_flat_list()
            if hasattr(dat, '_buf') and dat._buf is not None:
                import array as _ar
                if isinstance(dat._buf, (bytes, bytearray)):
                    return list(_ar.array('f', dat._buf))
                return list(dat._buf)
            return []

        from vectorphile._core.ndarray import array as _nd

        # Make h tensor
        h_t = Tensor(_nd(h).reshape((1, d)))
        gates = self.W(x) + self.R(h_t)  # (1, 4*d)
        gf = _fl(gates)

        new_h, new_c, new_n, new_m = [], [], [], []
        for i in range(d):
            z_i = math.tanh(gf[0 * d + i])         # input transform
            i_i = gf[1 * d + i]                     # input gate (pre-exp, log-space)
            f_i = gf[2 * d + i]                     # forget gate (pre-exp, log-space)
            o_i = 1.0 / (1.0 + math.exp(-gf[3 * d + i]))  # output gate (sigmoid)

            # Stabilized exponential gating
            m_new_i = _logsumexp(f_i + m[i], i_i)
            # Stabilized gates
            fi_stable = _safe_exp(f_i + m[i] - m_new_i)
            ii_stable = _safe_exp(i_i - m_new_i)

            c_new_i = fi_stable * c[i] + ii_stable * z_i
            n_new_i = fi_stable * n[i] + ii_stable

            # Bounded normalizer to prevent division by very small n
            norm = max(abs(n_new_i), math.exp(-m_new_i))
            h_new_i = o_i * (c_new_i / norm)

            new_h.append(h_new_i)
            new_c.append(c_new_i)
            new_n.append(n_new_i)
            new_m.append(m_new_i)

        h_tensor = Tensor(_nd(new_h).reshape((1, d)))
        return h_tensor, (new_h, new_c, new_n, new_m)


class mLSTMCell(Module):
    """Matrix LSTM cell (mLSTM) — fully parallelizable.

    Key innovation: replaces the scalar hidden state c with a matrix C ∈ R^{d×d},
    allowing O(d²) memory per step and query-key-value style update.
    """
    def __init__(self, input_size: int, hidden_size: int, num_heads: int = 1):
        super().__init__()
        self.input_size  = input_size
        self.hidden_size = hidden_size
        self.num_heads   = num_heads
        self.head_dim    = hidden_size // num_heads

        # Projections
        self.q_proj = Linear(input_size, hidden_size, bias=False)
        self.k_proj = Linear(input_size, hidden_size, bias=False)
        self.v_proj = Linear(input_size, hidden_size, bias=False)
        self.i_proj = Linear(input_size, num_heads,   bias=True)   # input gate
        self.f_proj = Linear(input_size, num_heads,   bias=True)   # forget gate
        self.o_proj = Linear(input_size, hidden_size, bias=True)   # output gate
        self.norm   = LayerNorm(hidden_size)

    def forward(self, x: Tensor, state: Optional[Tuple] = None
                ) -> Tuple[Tensor, Tuple]:
        """Single step.

        state: (C, n, m) where
            C = list of num_heads matrices each (head_dim, head_dim)
            n = list of num_heads vectors each (head_dim,)
            m = list of num_heads scalars (log normalizer)
        """
        H, hd = self.num_heads, self.head_dim

        def _fl(t: Tensor):
            dat = t._data
            if hasattr(dat, 'to_flat_list'): return dat.to_flat_list()
            if hasattr(dat, '_buf') and dat._buf is not None:
                import array as _ar
                if isinstance(dat._buf, (bytes, bytearray)):
                    return list(_ar.array('f', dat._buf))
                return list(dat._buf)
            return []

        if state is None:
            C = [[[0.0] * hd for _ in range(hd)] for _ in range(H)]
            n = [[0.0] * hd for _ in range(H)]
            m = [0.0] * H
        else:
            C, n, m = state

        q_f  = _fl(self.q_proj(x))
        k_f  = _fl(self.k_proj(x))
        v_f  = _fl(self.v_proj(x))
        i_f  = _fl(self.i_proj(x))  # (H,)
        f_f  = _fl(self.f_proj(x))  # (H,)
        o_f  = _fl(self.o_proj(x))  # (hidden_size,)

        from vectorphile._core.ndarray import array as _nd

        new_C, new_n, new_m = [], [], []
        h_out = []

        for h in range(H):
            q_h = [q_f[h * hd + i] for i in range(hd)]
            k_h = [k_f[h * hd + i] for i in range(hd)]
            v_h = [v_f[h * hd + i] for i in range(hd)]

            # Stabilized gates
            m_new_h = _logsumexp(f_f[h] + m[h], i_f[h])
            fi = _safe_exp(f_f[h] + m[h] - m_new_h)
            ii = _safe_exp(i_f[h] - m_new_h)

            # C_new = fi * C + ii * (v ⊗ k)   outer product
            C_new_h = [[fi * C[h][i][j] + ii * v_h[i] * k_h[j]
                        for j in range(hd)] for i in range(hd)]
            # n_new = fi * n + ii * k
            n_new_h = [fi * n[h][i] + ii * k_h[i] for i in range(hd)]

            # h_out = o * (C_new @ q) / max(|n_new · q|, 1)
            Cq = [sum(C_new_h[i][j] * q_h[j] for j in range(hd)) for i in range(hd)]
            nq = sum(n_new_h[j] * q_h[j] for j in range(hd))
            denom = max(abs(nq), 1.0)
            o_gate = [1.0 / (1.0 + math.exp(-o_f[h * hd + i])) for i in range(hd)]
            h_h = [o_gate[i] * Cq[i] / denom for i in range(hd)]

            h_out.extend(h_h)
            new_C.append(C_new_h)
            new_n.append(n_new_h)
            new_m.append(m_new_h)

        h_tensor = Tensor(_nd(h_out).reshape((1, self.hidden_size)))
        h_tensor = self.norm(h_tensor)
        return h_tensor, (new_C, new_n, new_m)


class xLSTMBlock(Module):
    """xLSTM block: sLSTM or mLSTM + FFN with pre-norm.

    Args:
        d_model:   model dimension
        cell_type: 'slstm' or 'mlstm'
        ffn_ratio: FFN expansion ratio
    """
    def __init__(self, d_model: int, cell_type: str = 'mlstm',
                 ffn_ratio: float = 4.0, num_heads: int = 4):
        super().__init__()
        self.cell_type = cell_type
        if cell_type == 'slstm':
            self.cell = sLSTMCell(d_model, d_model)
        else:
            self.cell = mLSTMCell(d_model, d_model, num_heads=num_heads)

        hidden_ffn = int(d_model * ffn_ratio)
        self.ff1  = Linear(d_model, hidden_ffn)
        self.ff2  = Linear(hidden_ffn, d_model)
        self.norm1 = LayerNorm(d_model)
        self.norm2 = LayerNorm(d_model)

    def forward(self, x: Tensor, state=None) -> Tuple[Tensor, object]:
        """x: (1, d_model) for recurrent step."""
        normed = self.norm1(x)
        h, new_state = self.cell(normed, state)
        x = x + h
        # FFN
        from vectorphile.nn import functional as F
        h2 = self.ff2(F.gelu(self.ff1(self.norm2(x))))
        x = x + h2
        return x, new_state

    def forward_sequence(self, xs: List[Tensor]) -> List[Tensor]:
        """Process a full sequence recurrently."""
        state = None
        outputs = []
        for x in xs:
            out, state = self.forward(x, state)
            outputs.append(out)
        return outputs


class xLSTM(Module):
    """xLSTM Language Model — Beck et al. 2024.

    Stacks sLSTM and mLSTM blocks in a configurable ratio.
    Default: alternate mLSTM then sLSTM as in the paper.

    Example::

        model = xLSTM(vocab_size=32000, d_model=512, num_layers=6)

        # Recurrent inference
        state = None
        for token in prompt:
            logits, state = model.step(token, state)

        # Sequence (batch) forward for training
        logits_seq = model.forward_sequence(token_ids)  # list of (1, V) tensors
    """
    def __init__(self, vocab_size: int, d_model: int = 512,
                 num_layers: int = 6, num_heads: int = 4,
                 ffn_ratio: float = 4.0,
                 block_pattern: str = 'msmmsm'):
        super().__init__()
        self.d_model    = d_model
        self.vocab_size = vocab_size

        self.embedding = Linear(vocab_size, d_model, bias=False)
        self.norm      = LayerNorm(d_model)
        self.lm_head   = Linear(d_model, vocab_size, bias=False)

        # Build blocks according to pattern (m=mLSTM, s=sLSTM)
        pattern = (block_pattern * math.ceil(num_layers / len(block_pattern)))[:num_layers]
        self.blocks = []
        for i, t in enumerate(pattern):
            cell_type = 'slstm' if t == 's' else 'mlstm'
            blk = xLSTMBlock(d_model, cell_type=cell_type,
                             ffn_ratio=ffn_ratio, num_heads=num_heads)
            self.blocks.append(blk)
            setattr(self, f'block_{i}', blk)
        self._num_layers = num_layers

    def _embed_token(self, token_id: int) -> Tensor:
        from vectorphile._core.ndarray import array as _nd
        D = self.d_model
        wf = self.embedding.weight._data
        flat = wf.to_flat_list() if hasattr(wf, 'to_flat_list') else []
        nd = _nd(flat[token_id * D:(token_id + 1) * D]).reshape((1, D))
        return Tensor(nd)

    def step(self, token_id: int, state: Optional[List] = None
             ) -> Tuple[Tensor, List]:
        """Single recurrent step — O(d²) per token (mLSTM) or O(d) (sLSTM).

        Returns (logits (1, vocab_size), new_state)
        """
        if state is None:
            state = [None] * self._num_layers

        x = self._embed_token(token_id)
        new_state = []
        for i, blk in enumerate(self.blocks):
            x, ns = blk(x, state[i])
            new_state.append(ns)

        x = self.norm(x)
        return self.lm_head(x), new_state

    def forward_sequence(self, token_ids: list) -> List[Tensor]:
        """Process token_ids sequentially, return list of per-step logits."""
        state = None
        logits_list = []
        for tid in token_ids:
            logits, state = self.step(tid, state)
            logits_list.append(logits)
        return logits_list

    def generate(self, prompt_ids: list, max_new: int = 50,
                 temperature: float = 1.0, eos_id: Optional[int] = None) -> list:
        """Greedy/temperature-sampled generation."""
        import random
        state = None
        generated = list(prompt_ids)

        # Process prompt
        for tid in prompt_ids:
            _, state = self.step(tid, state)

        for _ in range(max_new):
            logits, state = self.step(generated[-1], state)
            lf = logits._data.to_flat_list() if hasattr(logits._data, 'to_flat_list') else []

            if temperature != 1.0:
                lf = [v / temperature for v in lf]

            # Softmax + sample
            mx = max(lf)
            exp_l = [math.exp(v - mx) for v in lf]
            s = sum(exp_l)
            probs = [v / s for v in exp_l]

            # Sample
            r = random.random()
            cumsum = 0.0
            tok = len(probs) - 1
            for i, p in enumerate(probs):
                cumsum += p
                if r < cumsum:
                    tok = i
                    break

            generated.append(tok)
            if eos_id is not None and tok == eos_id:
                break

        return generated[len(prompt_ids):]
