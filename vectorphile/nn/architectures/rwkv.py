"""RWKV-4 — Receptance Weighted Key Value (Peng et al. 2023).

A recurrent language model that trains in parallel over time and decodes with a
constant-size state per layer (no KV cache).

- Time mixing (WKV): token shift, then
  wkv_t = (Σ_{i<t} e^{(t-1-i)w + k_i} v_i + e^{u+k_t} v_t) / (same without v),
  computed in the numerically stable max-tracking form.
- Channel mixing: token shift, sigmoid(r) * value(relu(key)²).

Parameter names follow Hugging Face ``RwkvForCausalLM`` (``embeddings``,
``blocks.N.{pre_ln,ln1,ln2,attention,feed_forward}``, ``ln_out``, ``head``), so
HF checkpoints load with ``load_state_dict`` after stripping the ``rwkv.`` prefix.

State per layer: [att_x_prev (B, C), num (B, A), den (B, A), max (B, A), ffn_x_prev (B, C)].
"""
from __future__ import annotations
from typing import Optional, List, Tuple

import vectorphile as vp
import vectorphile.nn as nn
from vectorphile.nn import functional as F
from vectorphile.nn.module import Module
from vectorphile.core.tensor import Tensor


def _ids(x):
    t = x if isinstance(x, Tensor) else vp.tensor(x)
    t = t.long()
    return t.unsqueeze(0) if t.ndim == 1 else t


def _shift(x: Tensor, prev: Optional[Tensor]) -> Tensor:
    """x one step later in time; position 0 sees ``prev`` (or zeros)."""
    first = vp.zeros(x.shape[0], 1, x.shape[2]) if prev is None else prev.unsqueeze(1)
    return vp.cat([first, x[:, :-1]], dim=1) if x.shape[1] > 1 else first


def _wkv_loop(w, u, k, v, state):
    B, T, A = k.shape
    if state is None:
        num, den, mx = vp.zeros(B, A), vp.zeros(B, A), vp.full((B, A), -1e38)
    else:
        num, den, mx = state
    out = []
    for t in range(T):
        kt, vt = k[:, t], v[:, t]
        ww = u + kt
        p = vp.maximum(mx, ww)
        e1, e2 = vp.exp(mx - p), vp.exp(ww - p)
        out.append((e1 * num + e2 * vt) / (e1 * den + e2))
        ww = mx + w
        p = vp.maximum(ww, kt)
        e1, e2 = vp.exp(ww - p), vp.exp(kt - p)
        num, den, mx = e1 * num + e2 * vt, e1 * den + e2, p
    return vp.stack(out, dim=1), (num, den, mx)


def wkv(w: Tensor, u: Tensor, k: Tensor, v: Tensor, state=None):
    """RWKV-4 WKV. w: (A,) per-step log decay (negative), u: (A,) bonus,
    k, v: (B, T, A); state = (num, den, max) each (B, A) or None.
    Returns (out (B, T, A), new_state); the state stores sums scaled by e^-max.

    Fast path: one native linear recurrence for the numerator and one for the
    denominator, with exponents shifted by a detached per-channel maximum (exact,
    gradients included). Ranges where that could under/overflow use the stable loop."""
    from vectorphile.onnx import is_in_onnx_export
    B, T, A = k.shape
    with vp.no_grad():
        kd = k.detach()
        kmax = vp.amax(kd, dim=1)                                    # (B, A)
        m = kmax if state is None else vp.maximum(kmax, state[2].detach())
        span = float((kmax - vp.amin(kd, dim=1)).max().item())
        ud = u.detach()
        safe = span < 60 and float(ud.max().item()) < 20 and float(ud.min().item()) > -20
    if is_in_onnx_export() or k.dtype == vp.float64 or not safe:
        return _wkv_loop(w, u, k, v, state)
    m3 = m.unsqueeze(1)                                              # (B, 1, A)
    ek = vp.exp(k - m3)
    decay = vp.exp(w).reshape(1, 1, A)
    if state is None:
        num0 = den0 = None
        z = vp.zeros(B, 1, A)
        prev_n = prev_d = z
    else:
        scale = vp.exp(state[2] - m)
        num0, den0 = state[0] * scale, state[1] * scale
        prev_n, prev_d = num0.unsqueeze(1), den0.unsqueeze(1)
    num = F.linear_recurrence(decay, ek * v, num0)                   # inclusive sums
    den = F.linear_recurrence(decay, ek, den0)
    num_x = vp.cat([prev_n, num[:, :-1]], dim=1) if T > 1 else prev_n
    den_x = vp.cat([prev_d, den[:, :-1]], dim=1) if T > 1 else prev_d
    cur = vp.exp(u + k - m3)
    out = (num_x + cur * v) / (den_x + cur)
    return out, (num[:, -1], den[:, -1], m)


class RWKVTimeMixing(Module):
    """RWKV-4 time mixing (the "attention" of RWKV)."""

    def __init__(self, d_model: int, layer_id: int = 0, num_layers: int = 1,
                 attention_hidden_size: Optional[int] = None):
        super().__init__()
        A = attention_hidden_size or d_model
        self.d_model, self.attention_hidden_size = d_model, A
        r01 = layer_id / max(num_layers - 1, 1)          # 0 → 1 across depth
        r1a0 = 1.0 - layer_id / max(num_layers, 1)       # 1 → ~0 across depth
        h = vp.arange(A).float()
        self.time_decay = nn.Parameter(-5 + 8 * (h / max(A - 1, 1)) ** (0.7 + 1.3 * r01))
        zig = ((vp.arange(A) + 1) % 3 - 1).float() * 0.5
        self.time_first = nn.Parameter(vp.full((A,), 0.69314718) + zig)
        ramp = (vp.arange(d_model).float() / d_model).reshape(1, 1, d_model)
        self.time_mix_key = nn.Parameter(ramp ** r1a0)
        self.time_mix_value = nn.Parameter(ramp ** r1a0 + 0.3 * r01)
        self.time_mix_receptance = nn.Parameter(ramp ** (0.5 * r1a0))
        self.key = nn.Linear(d_model, A, bias=False)
        self.value = nn.Linear(d_model, A, bias=False)
        self.receptance = nn.Linear(d_model, A, bias=False)
        self.output = nn.Linear(A, d_model, bias=False)

    def forward(self, x: Tensor, state: Optional[list] = None):
        """x: (B, T, C). Returns (out, state) where state = [x_last, num, den, max]."""
        xx = _shift(x, None if state is None else state[0])
        mix = lambda m: x * m + xx * (1 - m)
        k = self.key(mix(self.time_mix_key))
        v = self.value(mix(self.time_mix_value))
        r = vp.sigmoid(self.receptance(mix(self.time_mix_receptance)))
        y, (num, den, mx) = wkv(-vp.exp(self.time_decay), self.time_first, k, v,
                                None if state is None else state[1:4])
        return self.output(r * y), [x[:, -1], num, den, mx]


class RWKVChannelMixing(Module):
    """RWKV-4 channel mixing (the FFN of RWKV)."""

    def __init__(self, d_model: int, ffn_ratio: int = 4, layer_id: int = 0,
                 num_layers: int = 1, intermediate_size: Optional[int] = None):
        super().__init__()
        I = intermediate_size or ffn_ratio * d_model
        r1a0 = 1.0 - layer_id / max(num_layers, 1)
        ramp = (vp.arange(d_model).float() / d_model).reshape(1, 1, d_model)
        self.time_mix_key = nn.Parameter(ramp ** r1a0)
        self.time_mix_receptance = nn.Parameter(ramp ** r1a0)
        self.key = nn.Linear(d_model, I, bias=False)
        self.receptance = nn.Linear(d_model, d_model, bias=False)
        self.value = nn.Linear(I, d_model, bias=False)

    def forward(self, x: Tensor, x_prev: Optional[Tensor] = None):
        """Returns (out, x_last)."""
        xx = _shift(x, x_prev)
        k = self.key(x * self.time_mix_key + xx * (1 - self.time_mix_key))
        r = self.receptance(x * self.time_mix_receptance + xx * (1 - self.time_mix_receptance))
        return vp.sigmoid(r) * self.value(F.relu(k) ** 2), x[:, -1]


class RWKVBlock(Module):
    """Pre-LN time mixing + pre-LN channel mixing with residuals (layer 0 adds pre_ln)."""

    def __init__(self, d_model: int, layer_id: int = 0, ffn_ratio: int = 4, num_layers: int = 1,
                 eps: float = 1e-5, attention_hidden_size=None, intermediate_size=None):
        super().__init__()
        self.layer_id = layer_id
        if layer_id == 0:
            self.pre_ln = nn.LayerNorm(d_model, eps=eps)
        self.ln1 = nn.LayerNorm(d_model, eps=eps)
        self.ln2 = nn.LayerNorm(d_model, eps=eps)
        self.attention = RWKVTimeMixing(d_model, layer_id, num_layers, attention_hidden_size)
        self.feed_forward = RWKVChannelMixing(d_model, ffn_ratio, layer_id, num_layers, intermediate_size)

    def forward(self, x: Tensor, state: Optional[list] = None):
        if self.layer_id == 0:
            x = self.pre_ln(x)
        a, att_state = self.attention(self.ln1(x), None if state is None else state[:4])
        x = x + a
        f, ffn_prev = self.feed_forward(self.ln2(x), None if state is None else state[4])
        return x + f, att_state + [ffn_prev]


class RWKV(Module):
    """RWKV-4 language model.

    Usage::
        model = RWKV(vocab_size=50277, d_model=768, num_layers=12)
        logits = model(input_ids)                         # (B, T, vocab)
        logits, states = model(input_ids, states=None, return_state=True)
        logits, states = model.forward_step(token_id, states)
        ids = model.generate([1, 2, 3], max_new_tokens=20)
    """

    CONFIGS = {
        '169m': dict(d_model=768, num_layers=12),
        '430m': dict(d_model=1024, num_layers=24),
        '1b5':  dict(d_model=2048, num_layers=24),
        '3b':   dict(d_model=2560, num_layers=32),
        '7b':   dict(d_model=4096, num_layers=32),
        '14b':  dict(d_model=5120, num_layers=40),
    }

    def __init__(self, vocab_size: int = 50277, d_model: int = 1024,
                 num_layers: int = 24, ffn_ratio: int = 4, eps: float = 1e-5,
                 attention_hidden_size: Optional[int] = None,
                 intermediate_size: Optional[int] = None, tie_weights: bool = False):
        super().__init__()
        self.d_model, self.num_layers, self.vocab_size = d_model, num_layers, vocab_size
        self.embeddings = nn.Embedding(vocab_size, d_model)
        nn.init.uniform_(self.embeddings.weight, -1e-4, 1e-4)
        self.blocks = nn.ModuleList([
            RWKVBlock(d_model, i, ffn_ratio, num_layers, eps, attention_hidden_size, intermediate_size)
            for i in range(num_layers)])
        self.ln_out = nn.LayerNorm(d_model, eps=eps)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        if tie_weights:
            self.head.weight = self.embeddings.weight

    @classmethod
    def from_config(cls, name: str, vocab_size: int = 50277, **kwargs) -> 'RWKV':
        return cls(vocab_size=vocab_size, **{**cls.CONFIGS[name], **kwargs})

    def forward(self, input_ids, states: Optional[List[list]] = None, return_state: bool = False):
        x = self.embeddings(_ids(input_ids))
        new_states = []
        for i, blk in enumerate(self.blocks):
            x, st = blk(x, None if states is None else states[i])
            new_states.append([s.detach() for s in st] if not vp.is_grad_enabled() or return_state else st)
        logits = self.head(self.ln_out(x))
        return (logits, new_states) if return_state else logits

    def forward_step(self, token_id, states: Optional[List[list]] = None, temperature: float = 1.0):
        """One decoding step. token_id: int, list of ints (batch) or (B,) tensor.
        Returns (logits (B, vocab), new_states)."""
        t = token_id if isinstance(token_id, Tensor) else vp.tensor(
            token_id if isinstance(token_id, (list, tuple)) else [token_id])
        logits, states = self.forward(t.long().reshape(-1, 1), states, return_state=True)
        logits = logits[:, -1]
        return (logits / temperature if temperature != 1.0 else logits), states

    @vp.no_grad()
    def generate(self, prompt, max_new_tokens: int = 20, temperature: float = 0.0,
                 top_k: int = 0, eos_token_id: Optional[int] = None) -> List[int]:
        """Greedy (temperature 0) or sampled generation from a list of token ids."""
        ids = list(int(i) for i in (prompt.reshape(-1).tolist() if isinstance(prompt, Tensor) else prompt))
        logits, states = self.forward(vp.tensor([ids]), None, return_state=True)
        logits = logits[:, -1]
        for _ in range(max_new_tokens):
            if temperature <= 0:
                nxt = int(logits.argmax(dim=-1).item())
            else:
                l = logits / temperature
                if top_k:
                    kth = vp.topk(l, top_k, dim=-1)[0][:, -1:]
                    l = l.masked_fill(l < kth, float('-inf'))
                nxt = int(vp.multinomial(vp.softmax(l, dim=-1), 1).item())
            ids.append(nxt)
            if eos_token_id is not None and nxt == eos_token_id:
                break
            logits, states = self.forward_step(nxt, states)
        return ids


__all__ = ['wkv', 'RWKVTimeMixing', 'RWKVChannelMixing', 'RWKVBlock', 'RWKV']
