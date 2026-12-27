"""xLSTM — Extended Long Short-Term Memory (Beck et al., 2024).

"xLSTM: Extended Long Short-Term Memory"
https://arxiv.org/abs/2405.04517

Two cell types:
  sLSTM — scalar memory with exponential input/forget gates, stabilised in log space
  mLSTM — matrix memory per head updated with key/value outer products

Cells take one step of a batch: x (B, input_size) (or (input_size,)); states are tuples of tensors,
so gradients flow through time.

Usage::

    from vectorphile.nn.architectures.xlstm import xLSTM
    model = xLSTM(vocab_size=32000, d_model=512, num_layers=6)
    logits = model(token_ids)              # (T, V) for a list of ids, (B, T, V) for a (B, T) tensor
    logits, state = model.step(token, state)
"""
from __future__ import annotations

import math
from typing import List, Optional, Tuple

import vectorphile as vp
import vectorphile.nn as nn
import vectorphile.nn.functional as F
from vectorphile.core.tensor import Tensor
from vectorphile.nn.module import Module


def _safe_exp(x: float, clamp: float = 20.0) -> float:
    return math.exp(max(-clamp, min(clamp, x)))


def _logsumexp(a: float, b: float) -> float:
    if a > b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


def _rows(x: Tensor) -> Tuple[Tensor, bool]:
    return (x.reshape(1, -1), True) if x.dim() == 1 else (x, False)


class sLSTMCell(Module):
    """Scalar LSTM cell with exponential gating. State (h, c, n, m), each (B, hidden_size):
    m_t = max(f + m_{t-1}, i);  c_t = e^{f + m_{t-1} - m_t} c_{t-1} + e^{i - m_t} tanh(z);
    n_t likewise with 1 in place of tanh(z);  h_t = sigmoid(o) * c_t / n_t."""

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.input_size, self.hidden_size = input_size, hidden_size
        self.W = nn.Linear(input_size, 4 * hidden_size, bias=True)
        self.R = nn.Linear(hidden_size, 4 * hidden_size, bias=False)

    def init_state(self, B: int):
        d = self.hidden_size
        z = vp.zeros(B, d)
        return (z, z, vp.ones(B, d), z)

    def forward(self, x: Tensor, state: Optional[Tuple] = None) -> Tuple[Tensor, Tuple]:
        x, squeeze = _rows(x)
        h, c, n, m = state if state is not None else self.init_state(x.shape[0])
        z, i, f, o = (self.W(x) + self.R(h)).chunk(4, dim=-1)
        f = F.logsigmoid(f)                                  # forget gate in log space, <= 0
        m_new = vp.maximum(f + m, i)
        fs, is_ = vp.exp(f + m - m_new), vp.exp(i - m_new)
        c = fs * c + is_ * vp.tanh(z)
        n = fs * n + is_
        h = F.sigmoid(o) * c / vp.maximum(n.abs(), vp.exp(-m_new))
        return (h[0:1] if squeeze else h), (h, c, n, m_new)


class mLSTMCell(Module):
    """Matrix LSTM cell. Per head: C_t = f C_{t-1} + i v k^T, n_t = f n_{t-1} + i k (stabilised exponential
    gates), h = sigmoid(o) * (C_t q) / max(|n_t . q|, 1), then LayerNorm. State (C, n, m):
    (B, H, d, d), (B, H, d), (B, H)."""

    def __init__(self, input_size: int, hidden_size: int, num_heads: int = 1):
        super().__init__()
        self.input_size, self.hidden_size, self.num_heads = input_size, hidden_size, num_heads
        self.head_dim = hidden_size // num_heads
        self.q_proj = nn.Linear(input_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(input_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(input_size, hidden_size, bias=False)
        self.i_proj = nn.Linear(input_size, num_heads, bias=True)
        self.f_proj = nn.Linear(input_size, num_heads, bias=True)
        self.o_proj = nn.Linear(input_size, hidden_size, bias=True)
        self.norm = nn.LayerNorm(hidden_size)

    def init_state(self, B: int):
        H, d = self.num_heads, self.head_dim
        return (vp.zeros(B, H, d, d), vp.zeros(B, H, d), vp.zeros(B, H))

    def forward(self, x: Tensor, state: Optional[Tuple] = None) -> Tuple[Tensor, Tuple]:
        x, squeeze = _rows(x)
        B = x.shape[0]
        H, d = self.num_heads, self.head_dim
        C, n, m = state if state is not None else self.init_state(B)
        q = self.q_proj(x).reshape(B, H, d)
        k = self.k_proj(x).reshape(B, H, d) * (d ** -0.5)
        v = self.v_proj(x).reshape(B, H, d)
        i, f = self.i_proj(x), F.logsigmoid(self.f_proj(x))           # (B, H)
        m_new = vp.maximum(f + m, i)
        fs, is_ = vp.exp(f + m - m_new).unsqueeze(-1), vp.exp(i - m_new).unsqueeze(-1)
        C = fs.unsqueeze(-1) * C + is_.unsqueeze(-1) * (v.unsqueeze(-1) * k.unsqueeze(-2))
        n = fs * n + is_ * k
        num = (C @ q.unsqueeze(-1)).squeeze(-1)                        # (B, H, d)
        den = vp.maximum((n * q).sum(dim=-1, keepdim=True).abs(), vp.ones(1))
        h = self.norm((F.sigmoid(self.o_proj(x)).reshape(B, H, d) * num / den).reshape(B, H * d))
        return (h[0:1] if squeeze else h), (C, n, m_new)


class xLSTMBlock(Module):
    """xLSTM block: pre-norm sLSTM or mLSTM cell + pre-norm GELU FFN, both with residuals (one time step)."""

    def __init__(self, d_model: int, cell_type: str = 'mlstm', ffn_ratio: float = 4.0, num_heads: int = 4):
        super().__init__()
        self.cell_type = cell_type
        self.cell = sLSTMCell(d_model, d_model) if cell_type == 'slstm' else mLSTMCell(d_model, d_model, num_heads=num_heads)
        hidden = int(d_model * ffn_ratio)
        self.ff1 = nn.Linear(d_model, hidden)
        self.ff2 = nn.Linear(hidden, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x: Tensor, state=None) -> Tuple[Tensor, object]:
        h, new_state = self.cell(self.norm1(x), state)
        x = x + h
        return x + self.ff2(F.gelu(self.ff1(self.norm2(x)))), new_state

    def forward_sequence(self, xs: List[Tensor]) -> List[Tensor]:
        state, outputs = None, []
        for x in xs:
            out, state = self.forward(x, state)
            outputs.append(out)
        return outputs


class xLSTM(Module):
    """xLSTM language model — Beck et al. 2024: blocks follow block_pattern (m = mLSTM, s = sLSTM)."""

    def __init__(self, vocab_size: int, d_model: int = 512, num_layers: int = 6, num_heads: int = 4,
                 ffn_ratio: float = 4.0, block_pattern: str = 'msmmsm'):
        super().__init__()
        self.d_model, self.vocab_size = d_model, vocab_size
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        pattern = (block_pattern * math.ceil(num_layers / len(block_pattern)))[:num_layers]
        self.blocks = nn.ModuleList([xLSTMBlock(d_model, 'slstm' if t == 's' else 'mlstm', ffn_ratio, num_heads)
                                     for t in pattern])
        self._num_layers = num_layers

    def _embed_token(self, token_id) -> Tensor:
        ids = token_id if isinstance(token_id, Tensor) else vp.tensor([int(token_id)])
        return self.embedding(ids.long().reshape(-1))

    def step(self, token_id, state: Optional[List] = None) -> Tuple[Tensor, List]:
        """One token (an int, or a (B,) tensor of ids): returns (logits (1 or B, V), new state)."""
        state = state or [None] * self._num_layers
        x = self._embed_token(token_id)
        new_state = []
        for i, blk in enumerate(self.blocks):
            x, ns = blk(x, state[i])
            new_state.append(ns)
        return self.lm_head(self.norm(x)), new_state

    def forward(self, token_ids) -> Tensor:
        """Whole sequences: a list of ids -> (T, V); a (B, T) tensor -> (B, T, V)."""
        ids = token_ids if isinstance(token_ids, Tensor) else vp.tensor([int(t) for t in token_ids])
        squeeze = ids.dim() == 1
        ids = ids.long().reshape(1, -1) if squeeze else ids.long()
        state, out = None, []
        for t in range(ids.shape[1]):
            logits, state = self.step(ids[:, t], state)
            out.append(logits)
        y = vp.stack(out, dim=1)
        return y[0] if squeeze else y

    def forward_sequence(self, token_ids: list) -> List[Tensor]:
        """Per-step logits for a list of ids, each (1, V)."""
        state, out = None, []
        for tid in token_ids:
            logits, state = self.step(tid, state)
            out.append(logits)
        return out

    def generate(self, prompt_ids: list, max_new: int = 50, temperature: float = 1.0,
                 eos_id: Optional[int] = None) -> list:
        """Sample max_new tokens after the prompt (temperature 0 = greedy); returns the new tokens."""
        state, logits, new = None, None, []
        with vp.no_grad():
            for tid in prompt_ids:
                logits, state = self.step(tid, state)
            for _ in range(max_new):
                if temperature <= 0:
                    tok = int(logits[0].argmax())
                else:
                    tok = int(vp.multinomial(F.softmax(logits[0] / temperature, dim=-1), 1)[0])
                new.append(tok)
                if eos_id is not None and tok == eos_id:
                    break
                logits, state = self.step(tok, state)
        return new
