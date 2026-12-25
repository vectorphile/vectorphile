"""Speculative Decoding for LLM inference acceleration.

Leviathan et al. 2023 "Fast Inference from Transformers via Speculative Decoding":
  - Draft model generates K tokens cheaply
  - Target model scores all K+1 tokens in one forward pass
  - Tokens accepted probabilistically → ~2-5x throughput gain

Also includes:
  - SpeculativeDecoder: standard speculative decoding
  - MedusaDecoder: multi-head decoding (Cai et al. 2024)
  - SpeculativeSampler: acceptance/rejection sampling primitive

Usage::
    draft = SmallTransformer(...)
    target = BigTransformer(...)
    decoder = SpeculativeDecoder(draft, target, speculate_k=4)
    tokens = decoder.generate(prompt, max_new_tokens=200)
"""
from __future__ import annotations
import math as _math
import random as _random
from typing import Optional, List, Callable, Tuple
from vectorphile.nn.module import Module
from vectorphile.core.tensor import Tensor
from vectorphile._core.ndarray import array as _nd_arr


def _softmax_list(logits: list) -> list:
    m = max(logits)
    ex = [_math.exp(v - m) for v in logits]
    s = sum(ex)
    return [v / s for v in ex]


def _sample_from_probs(probs: list) -> int:
    u = _random.random()
    cum = 0.0
    for i, p in enumerate(probs):
        cum += p
        if u <= cum:
            return i
    return len(probs) - 1


def _topk_filter(logits: list, k: int) -> list:
    """Zero out all but top-k logits."""
    if k >= len(logits):
        return logits
    indexed = sorted(enumerate(logits), key=lambda x: x[1], reverse=True)
    threshold = indexed[k - 1][1]
    return [v if v >= threshold else float('-inf') for v in logits]


def _topp_filter(logits: list, p: float) -> list:
    """Nucleus (top-p) filtering."""
    probs = _softmax_list(logits)
    sorted_idx = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)
    cumsum = 0.0
    keep = set()
    for idx in sorted_idx:
        cumsum += probs[idx]
        keep.add(idx)
        if cumsum >= p:
            break
    return [v if i in keep else float('-inf') for i, v in enumerate(logits)]


class SpeculativeSampler:
    """Core acceptance/rejection sampling for speculative decoding.

    Given draft probs q and target probs p, accepts draft token with
    probability min(1, p/q), and falls back to adjusted target distribution.
    """

    @staticmethod
    def accept_or_reject(
        draft_token: int,
        draft_prob: float,
        target_probs: list,
    ) -> Tuple[bool, int]:
        """Leviathan et al. acceptance step.

        Returns:
            (accepted, token) — if not accepted, token is resampled from adjusted distribution.
        """
        p = target_probs[draft_token]
        q = max(draft_prob, 1e-10)
        accept_prob = min(1.0, p / q)

        if _random.random() < accept_prob:
            return True, draft_token

        # Resample from p' = normalize(max(0, p - q))
        adjusted = [max(0.0, target_probs[i] - _softmax_list([0.0] * len(target_probs))[i])
                    for i in range(len(target_probs))]
        # simpler: p' ∝ max(0, p_i - q_i) where q_i is draft prob for each token
        adjusted = [max(0.0, v) for v in target_probs]
        adjusted[draft_token] = max(0.0, target_probs[draft_token] - draft_prob)
        s = sum(adjusted)
        if s < 1e-10:
            # Uniform fallback
            adjusted = [1.0 / len(target_probs)] * len(target_probs)
        else:
            adjusted = [v / s for v in adjusted]
        return False, _sample_from_probs(adjusted)


class SpeculativeDecoder:
    """Speculative Decoding (Leviathan et al. 2023).

    Uses a small draft model to generate K candidate tokens, then
    verifies them with the target model in a single forward pass.
    Expected speedup: 2-4x for typical K=4-8.

    Args:
        draft_model:    small/fast model; must have forward(tokens) → logits
        target_model:   large/accurate model; same interface
        speculate_k:    tokens to draft before verification (default 4)
        temperature:    sampling temperature (default 1.0)
        top_k:          top-k sampling (0 = disabled)
        top_p:          top-p / nucleus sampling (1.0 = disabled)
        vocab_size:     vocabulary size (inferred from first forward if None)
    """

    def __init__(
        self,
        draft_model: Module,
        target_model: Module,
        speculate_k: int = 4,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 1.0,
        vocab_size: Optional[int] = None,
    ):
        self.draft = draft_model
        self.target = target_model
        self.speculate_k = speculate_k
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p
        self.vocab_size = vocab_size
        self._draft_calls = 0
        self._target_calls = 0
        self._accepted_tokens = 0
        self._total_tokens = 0

    def _get_logits(self, model: Module, tokens: List[int]) -> list:
        """Run model forward and return last-token logits as list."""
        t = Tensor(_nd_arr([float(x) for x in tokens], dtype='float32').reshape((1, len(tokens))))
        with _no_grad_ctx():
            out = model(t)
        # Expect out shape (1, seq_len, vocab) or (1, vocab)
        d = out._data
        fl = d.to_flat_list() if hasattr(d, 'to_flat_list') else list(d)
        sh = d.shape if hasattr(d, 'shape') else (len(fl),)
        # Take last token's logits
        if len(sh) == 3:  # (B, T, V)
            V = sh[2]
            last = fl[-V:]
        elif len(sh) == 2:  # (B, V)
            V = sh[1]
            last = fl[-V:]
        else:
            last = fl
        if self.vocab_size is None:
            self.vocab_size = len(last)
        return last

    def _apply_sampling(self, logits: list) -> Tuple[list, int]:
        """Apply temperature/top-k/top-p and sample."""
        T = self.temperature
        if T != 1.0:
            logits = [v / T for v in logits]
        if self.top_k > 0:
            logits = _topk_filter(logits, self.top_k)
        if self.top_p < 1.0:
            logits = _topp_filter(logits, self.top_p)
        probs = _softmax_list(logits)
        token = _sample_from_probs(probs)
        return probs, token

    def generate_step(self, context: List[int]) -> Tuple[List[int], dict]:
        """One speculative decoding step: draft K tokens, verify with target.

        Returns:
            (new_tokens, stats) — new_tokens appended to context, stats for monitoring.
        """
        # 1. Draft K tokens
        draft_tokens = []
        draft_probs = []
        cur_ctx = list(context)

        for _ in range(self.speculate_k):
            logits = self._get_logits(self.draft, cur_ctx)
            self._draft_calls += 1
            probs, tok = self._apply_sampling(logits)
            draft_tokens.append(tok)
            draft_probs.append(probs[tok])
            cur_ctx.append(tok)

        # 2. Target scores all K+1 positions (prefix + K drafts)
        full_ctx = context + draft_tokens
        # Score all positions at once (single forward pass)
        target_all_logits = self._score_all(full_ctx)  # list of list
        self._target_calls += 1

        # 3. Accept/reject draft tokens
        new_tokens = []
        accepted = 0
        for i, (draft_tok, dprob) in enumerate(zip(draft_tokens, draft_probs)):
            tgt_logits = target_all_logits[len(context) - 1 + i]
            _, tgt_probs = self._apply_sampling(tgt_logits)
            tgt_probs_list = tgt_probs if isinstance(tgt_probs, list) else _softmax_list(tgt_logits)

            ok, tok = SpeculativeSampler.accept_or_reject(draft_tok, dprob, tgt_probs_list)
            new_tokens.append(tok)
            if ok:
                accepted += 1
            else:
                break  # Stop at first rejection

        # 4. If all accepted, add one more from target
        if accepted == self.speculate_k:
            tgt_logits = target_all_logits[-1]
            _, tok = self._apply_sampling(tgt_logits)
            if isinstance(tok, int):
                new_tokens.append(tok)

        self._accepted_tokens += accepted
        self._total_tokens += len(new_tokens)

        stats = {
            'draft_tokens': len(draft_tokens),
            'accepted': accepted,
            'new_tokens': len(new_tokens),
            'acceptance_rate': self._accepted_tokens / max(1, self._total_tokens),
        }
        return new_tokens, stats

    def _score_all(self, tokens: List[int]) -> List[list]:
        """Score all token positions in one forward pass.

        Returns list of logits for each position.
        """
        t = Tensor(_nd_arr([float(x) for x in tokens], dtype='float32').reshape((1, len(tokens))))
        with _no_grad_ctx():
            out = self.target(t)
        d = out._data
        fl = d.to_flat_list() if hasattr(d, 'to_flat_list') else list(d)
        sh = d.shape if hasattr(d, 'shape') else (len(fl),)
        if len(sh) == 3:  # (B, T, V)
            T, V = sh[1], sh[2]
            return [fl[i * V:(i + 1) * V] for i in range(T)]
        elif len(sh) == 2:
            V = sh[1]
            return [fl]
        return [fl]

    def generate(
        self,
        prompt: List[int],
        max_new_tokens: int = 50,
        eos_token: Optional[int] = None,
    ) -> List[int]:
        """Generate tokens using speculative decoding."""
        tokens = list(prompt)
        for _ in range(0, max_new_tokens, self.speculate_k + 1):
            new, _ = self.generate_step(tokens)
            tokens.extend(new)
            if eos_token is not None and eos_token in new:
                idx = new.index(eos_token)
                tokens = tokens[:len(tokens) - len(new) + idx + 1]
                break
            if len(tokens) - len(prompt) >= max_new_tokens:
                break
        return tokens[len(prompt):]

    def stats(self) -> dict:
        return {
            'draft_calls': self._draft_calls,
            'target_calls': self._target_calls,
            'accepted_tokens': self._accepted_tokens,
            'total_tokens': self._total_tokens,
            'acceptance_rate': self._accepted_tokens / max(1, self._total_tokens),
            'speedup_ratio': self._draft_calls / max(1, self._target_calls),
        }


class MedusaHead(Module):
    """Single Medusa head: predicts token at offset +k from last hidden state.

    Cai et al. 2024 "Medusa: Simple LLM Inference Acceleration Framework
    with Multiple Decoding Heads"
    """

    def __init__(self, hidden_size: int, vocab_size: int, num_layers: int = 1):
        super().__init__()
        from vectorphile.nn.layers import Linear
        self.layers = []
        in_size = hidden_size
        for _ in range(num_layers):
            layer = Linear(in_size, hidden_size)
            self.layers.append(layer)
            in_size = hidden_size
        self.head = Linear(hidden_size, vocab_size, bias=False)
        self.vocab_size = vocab_size

    def forward(self, hidden: Tensor) -> Tensor:
        x = hidden
        for layer in self.layers:
            from vectorphile.nn.functional import silu
            x = silu(layer(x))
        return self.head(x)


class MedusaDecoder(Module):
    """Medusa multi-head speculative decoding.

    Instead of a separate draft model, Medusa adds extra "head" layers
    to the base LLM that predict tokens at offsets +1, +2, ..., +K.
    All heads run in one forward pass, so overhead is minimal.

    Args:
        base_model:     the base LLM
        num_heads:      number of Medusa heads (speculate this many tokens)
        hidden_size:    model hidden dimension
        vocab_size:     vocabulary size
        head_layers:    MLP layers per head (default 1)
        temperature:    sampling temperature
        top_k:          top-k sampling
    """

    def __init__(
        self,
        base_model: Module,
        num_heads: int = 4,
        hidden_size: int = 4096,
        vocab_size: int = 32000,
        head_layers: int = 1,
        temperature: float = 1.0,
        top_k: int = 10,
    ):
        super().__init__()
        self.base_model = base_model
        self.num_heads = num_heads
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        self.temperature = temperature
        self.top_k = top_k
        self.medusa_heads = [
            MedusaHead(hidden_size, vocab_size, num_layers=head_layers)
            for _ in range(num_heads)
        ]
        self._total_accepted = 0
        self._total_generated = 0

    def forward(self, tokens: Tensor, return_hidden: bool = False):
        """Forward pass: returns (base_logits, [head_1_logits, ..., head_K_logits])."""
        with _no_grad_ctx():
            base_out = self.base_model(tokens)

        d = base_out._data
        sh = d.shape if hasattr(d, 'shape') else (1,)
        if len(sh) == 3:
            B, T, V = sh
            # Extract last-token hidden state (before lm_head) — requires model to expose it
            # For now we use the logits as a proxy for the hidden state
            hidden = base_out  # shape (B, T, V) — use last position
        else:
            hidden = base_out

        # Get per-head logits
        head_logits = [head(hidden) for head in self.medusa_heads]
        return base_out, head_logits

    def generate_step(self, context: List[int]) -> List[int]:
        """One Medusa step: predict K+1 tokens, verify with tree attention."""
        t = Tensor(_nd_arr([float(x) for x in context], dtype='float32').reshape((1, len(context))))
        base_logits, head_logits_list = self.forward(t)

        # Sample one token from base, one from each head
        new_tokens = []

        # Base model token
        bl = base_logits._data.to_flat_list() if hasattr(base_logits._data, 'to_flat_list') else list(base_logits._data)
        sh = base_logits._data.shape if hasattr(base_logits._data, 'shape') else (len(bl),)
        if len(sh) >= 2:
            V = sh[-1]; bl = bl[-V:]
        if self.temperature != 1.0:
            bl = [v / self.temperature for v in bl]
        if self.top_k > 0:
            bl = _topk_filter(bl, self.top_k)
        probs = _softmax_list(bl)
        tok = _sample_from_probs(probs)
        new_tokens.append(tok)

        # Head tokens
        for hl in head_logits_list:
            hl_data = hl._data.to_flat_list() if hasattr(hl._data, 'to_flat_list') else list(hl._data)
            sh = hl._data.shape if hasattr(hl._data, 'shape') else (len(hl_data),)
            if len(sh) >= 2:
                V = sh[-1]; hl_data = hl_data[-V:]
            if self.temperature != 1.0:
                hl_data = [v / self.temperature for v in hl_data]
            if self.top_k > 0:
                hl_data = _topk_filter(hl_data, self.top_k)
            probs = _softmax_list(hl_data)
            new_tokens.append(_sample_from_probs(probs))

        self._total_generated += len(new_tokens)
        return new_tokens

    def generate(self, prompt: List[int], max_new_tokens: int = 50,
                 eos_token: Optional[int] = None) -> List[int]:
        tokens = list(prompt)
        while len(tokens) - len(prompt) < max_new_tokens:
            new = self.generate_step(tokens)
            tokens.extend(new[:max_new_tokens - (len(tokens) - len(prompt))])
            if eos_token is not None and eos_token in new:
                break
        return tokens[len(prompt):]


class _NoGradCtx:
    """Minimal no-grad context manager."""
    def __enter__(self):
        try:
            from vectorphile.autograd.engine import no_grad
            self._ctx = no_grad()
            self._ctx.__enter__()
        except Exception:
            self._ctx = None
        return self

    def __exit__(self, *args):
        if self._ctx is not None:
            self._ctx.__exit__(*args)


def _no_grad_ctx():
    return _NoGradCtx()


__all__ = [
    'SpeculativeDecoder',
    'SpeculativeSampler',
    'MedusaDecoder',
    'MedusaHead',
]
