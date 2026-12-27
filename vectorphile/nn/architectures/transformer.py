"""Transformer and sequence-model architectures: GPT-2, BERT, T5, LLaMA, Mistral, Qwen2, Phi-2/3,
DeepSeek-V2 (multi-head latent attention), Gemma, Mixtral, Falcon, OPT, a small ViT, Mamba, RetNet, RWKV,
multi-token prediction and speculative decoding.

Every model computes with vectorphile tensor operations, so gradients reach every weight. Decoder
language models are causal, accept kv_caches (a list with one dict per layer) for fast decoding and
have generate(). For Hugging Face checkpoints use vectorphile.transformers, whose classes load the
original weight files.
"""
from __future__ import annotations

import math as _math
import random as _random
from typing import List, Optional, Tuple

import vectorphile as vp
import vectorphile.nn as nn
import vectorphile.nn.functional as F
from vectorphile.core.tensor import Tensor
from vectorphile.nn.module import Module
from vectorphile.nn.architectures.attention import (
    RotaryEmbedding, GroupedQueryAttention, scaled_dot_product_attention, causal_mask,
    _attend, _heads, _merge, _blocked, _t, apply_rotary_pos_emb,
)

Sequential = nn.Sequential
_ModuleList = nn.ModuleList
Linear = nn.Linear
LayerNorm = nn.LayerNorm
Embedding = nn.Embedding
Dropout = nn.Dropout


def _ids(x) -> Tensor:
    """Token ids as an int64 tensor."""
    return _t(x).long()


def _cache_len(kv_caches) -> int:
    if kv_caches and kv_caches[0] and 'k' in kv_caches[0]:
        return kv_caches[0]['k'].shape[2]
    return 0


def _gelu(x):
    return F.gelu(x, approximate='tanh')


class RMSNorm(nn.RMSNorm):
    """Root Mean Square layer normalisation — Zhang & Sennrich 2019. Used in LLaMA/T5."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__(dim, eps=eps)


# ── Sampling and generation ───────────────────────────────────────────────────

def _sample_next(logits: Tensor, temperature: float = 1.0, top_k: Optional[int] = None,
                 top_p: Optional[float] = None) -> Tensor:
    """Next token ids (B,) from last-position logits (B, V)."""
    if temperature is None or temperature <= 0:
        return logits.argmax(dim=-1)
    logits = logits / temperature
    if top_k:
        k = min(int(top_k), logits.shape[-1])
        kth = logits.topk(k, dim=-1)[0][:, -1:]
        logits = logits.masked_fill(logits < kth, float('-inf'))
    if top_p is not None and top_p < 1.0:
        srt, _ = logits.sort(dim=-1, descending=True)
        p = F.softmax(srt, dim=-1)
        keep = (p.cumsum(dim=-1) - p) <= top_p                 # always keeps the most likely token
        n = keep.long().sum(dim=-1, keepdim=True)
        thr = srt.gather(-1, n - 1)
        logits = logits.masked_fill(logits < thr, float('-inf'))
    return vp.multinomial(F.softmax(logits, dim=-1), 1).reshape(-1)


class _CausalLM:
    """generate() for decoder models whose forward(input_ids, kv_caches=None) returns (B, T, V) logits."""

    _gen_defaults = dict(temperature=1.0, top_k=None, top_p=None)

    def _num_cache_layers(self) -> int:
        return len(self.blocks)

    def generate(self, input_ids, max_new_tokens: int = 100, temperature: Optional[float] = None,
                 top_k: Optional[int] = -1, top_p: Optional[float] = -1.0,
                 eos_token_id: Optional[int] = None, use_cache: bool = True) -> List[List[int]]:
        """Autoregressive sampling (temperature 0 = greedy). Returns the full sequences as lists of ids."""
        d = self._gen_defaults
        temperature = d['temperature'] if temperature is None else temperature
        top_k = d['top_k'] if top_k == -1 else top_k
        top_p = d['top_p'] if top_p == -1.0 else top_p
        ids = _ids(input_ids)
        if ids.dim() == 1:
            ids = ids.unsqueeze(0)
        max_len = getattr(self, 'max_seq_len', None)
        was = self.training
        self.eval()
        try:
            with vp.no_grad():
                caches = [{} for _ in range(self._num_cache_layers())] if use_cache else None
                step = ids
                done = None
                for _ in range(max_new_tokens):
                    if caches is not None and max_len and _cache_len(caches) + step.shape[1] > max_len:
                        caches = [{} for _ in range(self._num_cache_layers())]
                        step = ids[:, -max_len:]
                    inp = step if caches is not None else (ids[:, -max_len:] if max_len else ids)
                    logits = self.forward(inp, kv_caches=caches) if caches is not None else self.forward(inp)
                    nxt = _sample_next(logits[:, -1], temperature, top_k, top_p)
                    if eos_token_id is not None:
                        if done is not None:
                            nxt = vp.where(done, vp.full(tuple(nxt.shape), eos_token_id).long(), nxt)
                        done = (nxt == eos_token_id) if done is None else (done | (nxt == eos_token_id))
                    ids = vp.cat([ids, nxt.unsqueeze(1)], dim=1)
                    step = nxt.unsqueeze(1)
                    if done is not None and bool(done.all()):
                        break
        finally:
            self.train(was)
        return [[int(v) for v in row] for row in ids.tolist()]


# ── Feed-forward variants ─────────────────────────────────────────────────────

class GELUMLP(Module):
    """Standard FFN with GELU — GPT-2 uses the tanh approximation, BERT the exact (erf) form."""

    def __init__(self, embed_dim: int, ffn_dim: int, dropout: float = 0.1, bias: bool = True,
                 approximate: str = 'tanh'):
        super().__init__()
        self.fc1 = nn.Linear(embed_dim, ffn_dim, bias=bias)
        self.fc2 = nn.Linear(ffn_dim, embed_dim, bias=bias)
        self.drop = nn.Dropout(dropout)
        self.approximate = approximate

    def forward(self, x: Tensor) -> Tensor:
        return self.drop(self.fc2(F.gelu(self.fc1(x), approximate=self.approximate)))


class SwiGLU(Module):
    """SwiGLU FFN — Shazeer 2020. Used in LLaMA, PaLM.  FFN(x) = W2 (silu(W1 x) * W3 x).
    ffn_dim defaults to 8/3 * embed_dim rounded up to a multiple of 256."""

    def __init__(self, embed_dim: int, ffn_dim: Optional[int] = None, bias: bool = False):
        super().__init__()
        if ffn_dim is None:
            ffn_dim = ((int(8 / 3 * embed_dim) + 255) // 256) * 256
        self.w1 = nn.Linear(embed_dim, ffn_dim, bias=bias)
        self.w2 = nn.Linear(ffn_dim, embed_dim, bias=bias)
        self.w3 = nn.Linear(embed_dim, ffn_dim, bias=bias)

    def forward(self, x: Tensor) -> Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class GeGLU(Module):
    """GeGLU FFN — Shazeer 2020 (T5 v1.1, Gemma).  FFN(x) = W2 (gelu(xW_a) * xW_b), W = [W_a | W_b]."""

    def __init__(self, embed_dim: int, ffn_dim: Optional[int] = None, bias: bool = True):
        super().__init__()
        ffn_dim = ffn_dim or embed_dim * 4
        self.w = nn.Linear(embed_dim, ffn_dim * 2, bias=bias)
        self.w2 = nn.Linear(ffn_dim, embed_dim, bias=bias)

    def forward(self, x: Tensor) -> Tensor:
        a, b = self.w(x).chunk(2, dim=-1)
        return self.w2(_gelu(a) * b)


# ── GPT-2 ─────────────────────────────────────────────────────────────────────

class GPTBlock(Module):
    """GPT-2 decoder block: pre-norm → causal multi-head attention → pre-norm → MLP."""

    def __init__(self, embed_dim: int, num_heads: int, ffn_dim: int, dropout: float = 0.1, bias: bool = True):
        super().__init__()
        self.ln1 = nn.LayerNorm(embed_dim)
        self.ln2 = nn.LayerNorm(embed_dim)
        self.drop = nn.Dropout(dropout)
        self.ffn = GELUMLP(embed_dim, ffn_dim, dropout=dropout, bias=bias)
        self.c_attn = nn.Linear(embed_dim, 3 * embed_dim, bias=bias)
        self.c_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.embed_dim = embed_dim
        self.attn_dropout = dropout

    def forward(self, x: Tensor, kv_cache: Optional[dict] = None) -> Tensor:
        q, k, v = (_heads(t, self.num_heads) for t in self.c_attn(self.ln1(x)).chunk(3, dim=-1))
        if kv_cache is not None:
            if 'k' in kv_cache:
                k = vp.cat([kv_cache['k'], k], dim=2)
                v = vp.cat([kv_cache['v'], v], dim=2)
            kv_cache['k'], kv_cache['v'] = k.detach(), v.detach()
        out, _ = _attend(q, k, v, None, None, self.attn_dropout, self.training, causal=q.shape[2] > 1)
        x = x + self.drop(self.c_proj(_merge(out)))
        return x + self.ffn(self.ln2(x))


class GPT2(_CausalLM, Module):
    """GPT-2 — Radford et al. 2019. Decoder-only transformer with learned positions and an output
    layer tied to the token embedding. Configurations: small (124M), medium, large, xl."""

    CONFIGS = {
        'small':  dict(embed_dim=768,  num_heads=12, num_layers=12),
        'medium': dict(embed_dim=1024, num_heads=16, num_layers=24),
        'large':  dict(embed_dim=1280, num_heads=20, num_layers=36),
        'xl':     dict(embed_dim=1600, num_heads=25, num_layers=48),
    }

    def __init__(self, vocab_size: int = 50257, embed_dim: int = 768, num_heads: int = 12,
                 num_layers: int = 12, max_seq_len: int = 1024, ffn_dim: Optional[int] = None,
                 dropout: float = 0.1, bias: bool = True, tie_weights: bool = True):
        super().__init__()
        ffn_dim = ffn_dim or embed_dim * 4
        self.embed_dim = embed_dim
        self.max_seq_len = max_seq_len
        self.num_layers = num_layers
        self.token_emb = nn.Embedding(vocab_size, embed_dim)
        self.pos_emb = nn.Embedding(max_seq_len, embed_dim)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([GPTBlock(embed_dim, num_heads, ffn_dim, dropout, bias) for _ in range(num_layers)])
        self.ln_f = nn.LayerNorm(embed_dim)
        self.lm_head = nn.Linear(embed_dim, vocab_size, bias=False)
        if tie_weights:
            self.lm_head.weight = self.token_emb.weight

    @classmethod
    def from_config(cls, name: str, **kwargs) -> 'GPT2':
        return cls(**{**cls.CONFIGS[name], **kwargs})

    def forward(self, input_ids, kv_caches: Optional[List[dict]] = None) -> Tensor:
        ids = _ids(input_ids)
        off = _cache_len(kv_caches)
        pos = vp.arange(off, off + ids.shape[1]).unsqueeze(0)
        x = self.drop(self.token_emb(ids) + self.pos_emb(pos))
        for i, block in enumerate(self.blocks):
            x = block(x, kv_caches[i] if kv_caches is not None else None)
        return self.lm_head(self.ln_f(x))


# ── BERT ──────────────────────────────────────────────────────────────────────

def _padding_blocked(attention_mask) -> Optional[Tensor]:
    """(B, 1, 1, T) boolean, True at padding, from a (B, T) mask with 1 = real token."""
    if attention_mask is None:
        return None
    m = _t(attention_mask)
    return (m.float() < 0.5).reshape(m.shape[0], 1, 1, m.shape[-1])


class BERTEmbeddings(Module):
    """Token + position + segment embeddings for BERT, then LayerNorm and dropout."""

    def __init__(self, vocab_size: int, embed_dim: int, max_seq_len: int = 512,
                 type_vocab_size: int = 2, dropout: float = 0.1):
        super().__init__()
        self.word_emb = nn.Embedding(vocab_size, embed_dim)
        self.pos_emb = nn.Embedding(max_seq_len, embed_dim)
        self.seg_emb = nn.Embedding(type_vocab_size, embed_dim)
        self.ln = nn.LayerNorm(embed_dim, eps=1e-12)
        self.drop = nn.Dropout(dropout)

    def forward(self, input_ids, segment_ids=None) -> Tensor:
        ids = _ids(input_ids)
        emb = self.word_emb(ids) + self.pos_emb(vp.arange(ids.shape[1]).unsqueeze(0))
        seg = _ids(segment_ids) if segment_ids is not None else vp.zeros(*ids.shape).long()
        return self.drop(self.ln(emb + self.seg_emb(seg)))


class BERTSelfAttention(Module):
    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.query = nn.Linear(embed_dim, embed_dim)
        self.key = nn.Linear(embed_dim, embed_dim)
        self.value = nn.Linear(embed_dim, embed_dim)
        self.dropout = dropout

    def forward(self, x: Tensor, mask=None) -> Tensor:
        q, k, v = (_heads(m(x), self.num_heads) for m in (self.query, self.key, self.value))
        out, _ = _attend(q, k, v, _blocked(mask), None, self.dropout, self.training)
        return _merge(out)


class BERTLayer(Module):
    def __init__(self, embed_dim: int, num_heads: int, ffn_dim: int, dropout: float = 0.1):
        super().__init__()
        self.attn = BERTSelfAttention(embed_dim, num_heads, dropout)
        self.attn_out = nn.Linear(embed_dim, embed_dim)
        self.ln1 = nn.LayerNorm(embed_dim, eps=1e-12)
        self.ffn = GELUMLP(embed_dim, ffn_dim, dropout=0.0, approximate='none')
        self.ln2 = nn.LayerNorm(embed_dim, eps=1e-12)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor, mask=None) -> Tensor:
        x = self.ln1(x + self.drop(self.attn_out(self.attn(x, mask))))
        return self.ln2(x + self.drop(self.ffn(x)))


class BERTEncoder(Module):
    def __init__(self, embed_dim: int, num_heads: int, num_layers: int, ffn_dim: int, dropout: float = 0.1):
        super().__init__()
        self.layers = nn.ModuleList([BERTLayer(embed_dim, num_heads, ffn_dim, dropout) for _ in range(num_layers)])

    def forward(self, x: Tensor, mask=None) -> Tensor:
        for layer in self.layers:
            x = layer(x, mask)
        return x


class BERT(Module):
    """BERT — Devlin et al. 2018. Bidirectional encoder; returns (sequence_output, pooled_output).
    Configurations: base (110M), large (340M). attention_mask: (B, T), 1 = real token, 0 = padding."""

    CONFIGS = {
        'base':  dict(embed_dim=768,  num_heads=12, num_layers=12, ffn_dim=3072),
        'large': dict(embed_dim=1024, num_heads=16, num_layers=24, ffn_dim=4096),
    }

    def __init__(self, vocab_size: int = 30522, embed_dim: int = 768, num_heads: int = 12,
                 num_layers: int = 12, ffn_dim: int = 3072, max_seq_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.num_layers = num_layers
        self.embeddings = BERTEmbeddings(vocab_size, embed_dim, max_seq_len, dropout=dropout)
        self.encoder = BERTEncoder(embed_dim, num_heads, num_layers, ffn_dim, dropout)
        self.pooler = nn.Linear(embed_dim, embed_dim)

    @classmethod
    def from_config(cls, name: str, **kwargs) -> 'BERT':
        return cls(**{**cls.CONFIGS[name], **kwargs})

    def forward(self, input_ids, segment_ids=None, attention_mask=None) -> Tuple[Tensor, Tensor]:
        seq = self.encoder(self.embeddings(input_ids, segment_ids), _padding_blocked(attention_mask))
        return seq, vp.tanh(self.pooler(seq[:, 0]))


class BERTForMLM(Module):
    """BERT with the masked-language-modelling head (dense → GELU → LayerNorm → decoder tied to the
    word embedding)."""

    def __init__(self, **bert_kwargs):
        super().__init__()
        self.bert = BERT(**bert_kwargs)
        embed_dim = bert_kwargs.get('embed_dim', 768)
        vocab_size = bert_kwargs.get('vocab_size', 30522)
        self.dense = nn.Linear(embed_dim, embed_dim)
        self.ln = nn.LayerNorm(embed_dim, eps=1e-12)
        self.decoder = nn.Linear(embed_dim, vocab_size)
        self.decoder.weight = self.bert.embeddings.word_emb.weight

    def forward(self, input_ids, **kwargs) -> Tensor:
        seq, _ = self.bert(input_ids, **kwargs)
        return self.decoder(self.ln(F.gelu(self.dense(seq))))


# ── T5 ────────────────────────────────────────────────────────────────────────

class T5RelativePositionBias(Module):
    """T5 relative position bias, shared by every layer of a stack. forward(seq_q, seq_k, offset=0)
    returns a (1, heads, seq_q, seq_k) additive bias."""

    def __init__(self, num_heads: int, num_buckets: int = 32, max_distance: int = 128, bidirectional: bool = True):
        super().__init__()
        self.num_buckets = num_buckets
        self.max_distance = max_distance
        self.bidirectional = bidirectional
        self.num_heads = num_heads
        self.emb = nn.Parameter(vp.randn(num_buckets, num_heads) * 0.02)

    def _bucket(self, rel: int) -> int:
        """Bucket of a relative position rel = key position - query position (as in T5)."""
        nb = self.num_buckets
        ret = 0
        if self.bidirectional:
            nb //= 2
            if rel > 0:
                ret += nb
            n = abs(rel)
        else:
            n = max(-rel, 0)
        max_exact = nb // 2
        if n < max_exact:
            return n + ret
        val = max_exact + int(_math.log(n / max_exact) / _math.log(self.max_distance / max_exact) * (nb - max_exact))
        return min(val, nb - 1) + ret

    def forward(self, seq_q: int, seq_k: int, offset: int = 0) -> Tensor:
        table = {r: self._bucket(r) for r in range(-(seq_q + offset) + 1, seq_k)}
        idx = vp.tensor([[table[j - (i + offset)] for j in range(seq_k)] for i in range(seq_q)]).long()
        return self.emb[idx.reshape(-1)].reshape(seq_q, seq_k, self.num_heads).permute(2, 0, 1).unsqueeze(0)


class T5FFN(Module):
    """T5 feed-forward with Hugging Face names: 'relu' (original T5: wo(relu(wi x))) or
    'gated-gelu' (T5 v1.1 / Flan: wo(gelu_tanh(wi_0 x) * wi_1 x)), no biases."""

    def __init__(self, embed_dim: int, ffn_dim: int, kind: str = 'gated-gelu', dropout: float = 0.0):
        super().__init__()
        self.kind = kind
        if kind.startswith('gated'):
            self.wi_0 = nn.Linear(embed_dim, ffn_dim, bias=False)
            self.wi_1 = nn.Linear(embed_dim, ffn_dim, bias=False)
        else:
            self.wi = nn.Linear(embed_dim, ffn_dim, bias=False)
        self.wo = nn.Linear(ffn_dim, embed_dim, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        if self.kind.startswith('gated'):
            act = F.silu if self.kind.endswith('silu') else (lambda t: F.gelu(t, approximate='tanh'))
            h = act(self.wi_0(x)) * self.wi_1(x)
        else:
            h = F.relu(self.wi(x))
        return self.wo(self.drop(h))


class T5Block(Module):
    """T5 encoder/decoder block: pre-RMSNorm, unscaled attention with relative bias, ReLU or
    gated-GELU FFN, and cross-attention in the decoder. ``d_kv`` is the per-head width."""

    def __init__(self, embed_dim: int, num_heads: int, ffn_dim: int, is_decoder: bool = False, dropout: float = 0.1,
                 d_kv: Optional[int] = None, ffn: str = 'gated-gelu', eps: float = 1e-6):
        super().__init__()
        self.is_decoder = is_decoder
        self.num_heads = num_heads
        self.head_dim = d_kv or embed_dim // num_heads
        self.embed_dim = embed_dim
        inner = num_heads * self.head_dim
        self.ln1 = RMSNorm(embed_dim, eps=eps)
        self.sa_q = nn.Linear(embed_dim, inner, bias=False)
        self.sa_k = nn.Linear(embed_dim, inner, bias=False)
        self.sa_v = nn.Linear(embed_dim, inner, bias=False)
        self.sa_o = nn.Linear(inner, embed_dim, bias=False)
        if is_decoder:
            self.ln_cross = RMSNorm(embed_dim, eps=eps)
            self.ca_q = nn.Linear(embed_dim, inner, bias=False)
            self.ca_k = nn.Linear(embed_dim, inner, bias=False)
            self.ca_v = nn.Linear(embed_dim, inner, bias=False)
            self.ca_o = nn.Linear(inner, embed_dim, bias=False)
        self.ln2 = RMSNorm(embed_dim, eps=eps)
        self.ffn = T5FFN(embed_dim, ffn_dim, ffn, dropout)
        self.drop = nn.Dropout(dropout)

    def _attn(self, q_lin, k_lin, v_lin, o_lin, q_inp, kv_inp, mask=None, pos_bias=None, cache=None,
              causal=False, cross=False):
        """Self-attention (cross=False: keys from q_inp, appended to the cache) or cross-attention
        (keys from kv_inp, computed once and kept in the cache)."""
        q = _heads(q_lin(q_inp), self.num_heads)
        if cross and cache is not None and 'k' in cache:
            k, v = cache['k'], cache['v']
        else:
            src = kv_inp if cross else q_inp
            k, v = _heads(k_lin(src), self.num_heads), _heads(v_lin(src), self.num_heads)
            if cache is not None and not cross and 'k' in cache:
                k, v = vp.cat([cache['k'], k], dim=2), vp.cat([cache['v'], v], dim=2)
            if cache is not None:
                cache['k'], cache['v'] = k.detach(), v.detach()
        blocked = _blocked(mask)
        T, S = q.shape[2], k.shape[2]
        if causal and T > 1:
            cm = vp.arange(S).unsqueeze(0) > vp.arange(T).unsqueeze(1) + (S - T)
            blocked = cm if blocked is None else (blocked | cm)
        out, _ = _attend(q, k, v, blocked, pos_bias, scale=1.0, need_weights=pos_bias is not None)
        return o_lin(_merge(out))

    def forward(self, x: Tensor, encoder_out: Optional[Tensor] = None, self_mask=None, cross_mask=None,
                pos_bias=None, cache: Optional[dict] = None, causal: Optional[bool] = None) -> Tensor:
        """causal defaults to True in the decoder (False when a self_mask is given)."""
        if causal is None:
            causal = self.is_decoder and self_mask is None
        sc = None if cache is None else cache.setdefault('self', {})
        x = x + self.drop(self._attn(self.sa_q, self.sa_k, self.sa_v, self.sa_o, self.ln1(x), None,
                                     mask=self_mask, pos_bias=pos_bias, cache=sc, causal=causal))
        if self.is_decoder and encoder_out is not None:
            cc = None if cache is None else cache.setdefault('cross', {})
            x = x + self.drop(self._attn(self.ca_q, self.ca_k, self.ca_v, self.ca_o, self.ln_cross(x), encoder_out,
                                         mask=cross_mask, cache=cc, cross=True))
        return x + self.drop(self.ffn(self.ln2(x)))


class T5(Module):
    """T5 (Text-To-Text Transfer Transformer) — Raffel et al. 2019. Encoder-decoder with relative
    position bias, RMSNorm, GeGLU FFN (v1.1) and no biases. Configurations: small, base, large, xl."""

    CONFIGS = {
        'small': dict(embed_dim=512,  num_heads=8,  num_layers=6,  ffn_dim=1024),
        'base':  dict(embed_dim=768,  num_heads=12, num_layers=12, ffn_dim=2048),
        'large': dict(embed_dim=1024, num_heads=16, num_layers=24, ffn_dim=2816),
        'xl':    dict(embed_dim=2048, num_heads=32, num_layers=24, ffn_dim=5120),
    }

    def __init__(self, vocab_size: int = 32128, embed_dim: int = 768, num_heads: int = 12,
                 num_layers: int = 12, ffn_dim: int = 2048, dropout: float = 0.1,
                 d_kv: Optional[int] = None, ffn: str = 'gated-gelu', num_decoder_layers: Optional[int] = None,
                 tie_word_embeddings: bool = False, num_buckets: int = 32, max_distance: int = 128,
                 eps: float = 1e-6, scale_decoder_outputs: Optional[bool] = None):
        super().__init__()
        self.num_layers = num_layers
        self.embed_dim = embed_dim
        self.tie_word_embeddings = tie_word_embeddings
        self.scale_decoder_outputs = tie_word_embeddings if scale_decoder_outputs is None else scale_decoder_outputs
        blk = dict(dropout=dropout, d_kv=d_kv, ffn=ffn, eps=eps)
        self.shared_emb = nn.Embedding(vocab_size, embed_dim)
        self.enc_blocks = nn.ModuleList([T5Block(embed_dim, num_heads, ffn_dim, False, **blk) for _ in range(num_layers)])
        self.dec_blocks = nn.ModuleList([T5Block(embed_dim, num_heads, ffn_dim, True, **blk)
                                         for _ in range(num_decoder_layers or num_layers)])
        self.enc_ln = RMSNorm(embed_dim, eps=eps)
        self.dec_ln = RMSNorm(embed_dim, eps=eps)
        self.lm_head = nn.Linear(embed_dim, vocab_size, bias=False)
        if tie_word_embeddings:
            self.lm_head.weight = self.shared_emb.weight
        self.pos_bias_enc = T5RelativePositionBias(num_heads, num_buckets, max_distance, bidirectional=True)
        self.pos_bias_dec = T5RelativePositionBias(num_heads, num_buckets, max_distance, bidirectional=False)
        self.drop = nn.Dropout(dropout)

    def _logits(self, h: Tensor) -> Tensor:
        """With tied embeddings T5 rescales the decoder output by d_model^-0.5."""
        return self.lm_head(h * (self.embed_dim ** -0.5) if self.scale_decoder_outputs else h)

    @classmethod
    def from_config(cls, name: str, **kwargs) -> 'T5':
        return cls(**{**cls.CONFIGS[name], **kwargs})

    def encode(self, input_ids, attention_mask=None) -> Tensor:
        x = self.drop(self.shared_emb(_ids(input_ids)))
        T = x.shape[1]
        bias = self.pos_bias_enc(T, T)
        pad = _padding_blocked(attention_mask)
        if pad is not None:
            bias = bias + vp.where(pad, vp.full((1,), float('-inf')), vp.zeros(1))
        for block in self.enc_blocks:
            x = block(x, pos_bias=bias)
        return self.drop(self.enc_ln(x))

    def decode(self, decoder_ids, encoder_out: Tensor, caches: Optional[List[dict]] = None,
               encoder_mask=None) -> Tensor:
        x = self.drop(self.shared_emb(_ids(decoder_ids)))
        Tq = x.shape[1]
        off = 0
        if caches and caches[0].get('self', {}).get('k') is not None:
            off = caches[0]['self']['k'].shape[2]
        bias = self.pos_bias_dec(Tq, off + Tq, offset=off)
        cm = vp.arange(off + Tq).unsqueeze(0) > vp.arange(Tq).unsqueeze(1) + off
        bias = bias.masked_fill(cm, float('-inf'))         # causal: the bias carries the mask
        cross = _padding_blocked(encoder_mask)
        for i, block in enumerate(self.dec_blocks):
            x = block(x, encoder_out=encoder_out, cross_mask=cross, pos_bias=bias, causal=False,
                      cache=caches[i] if caches is not None else None)
        return self.drop(self.dec_ln(x))

    def forward(self, input_ids, decoder_ids, attention_mask=None) -> Tensor:
        enc = self.encode(input_ids, attention_mask)
        return self._logits(self.decode(decoder_ids, enc, encoder_mask=attention_mask))

    def generate(self, input_ids, max_new_tokens: int = 50, decoder_start_token_id: int = 0,
                 eos_token_id: Optional[int] = 1, temperature: float = 0.0, top_k=None, top_p=None) -> List[List[int]]:
        was = self.training
        self.eval()
        try:
            with vp.no_grad():
                ids = _ids(input_ids)
                enc = self.encode(ids)
                out = vp.full((ids.shape[0], 1), decoder_start_token_id).long()
                caches = [{} for _ in self.dec_blocks]
                step = out
                for _ in range(max_new_tokens):
                    logits = self._logits(self.decode(step, enc, caches))
                    nxt = _sample_next(logits[:, -1], temperature, top_k, top_p)
                    out = vp.cat([out, nxt.unsqueeze(1)], dim=1)
                    step = nxt.unsqueeze(1)
                    if eos_token_id is not None and bool((out == eos_token_id).any(dim=1).all()):
                        break
        finally:
            self.train(was)
        return [[int(v) for v in row] for row in out.tolist()]


# ── LLaMA family ──────────────────────────────────────────────────────────────

class LLaMABlock(Module):
    """LLaMA / LLaMA-2 / LLaMA-3 decoder block: RMSNorm, RoPE, SwiGLU, GQA, no biases."""

    def __init__(self, embed_dim: int, num_q_heads: int, num_kv_heads: int, ffn_dim: Optional[int] = None,
                 dropout: float = 0.0, rope: Optional[RotaryEmbedding] = None):
        super().__init__()
        self.ln1 = RMSNorm(embed_dim)
        self.ln2 = RMSNorm(embed_dim)
        self.attn = GroupedQueryAttention(embed_dim, num_q_heads, num_kv_heads, dropout=dropout, bias=False, rope=rope)
        self.ffn = SwiGLU(embed_dim, ffn_dim, bias=False)

    def forward(self, x: Tensor, mask=None, kv_cache: Optional[dict] = None) -> Tensor:
        x = x + self.attn(self.ln1(x), mask=mask, kv_cache=kv_cache, causal=mask is None)
        return x + self.ffn(self.ln2(x))


class _DecoderLM(_CausalLM, Module):
    """Token embedding → blocks(x, kv_cache=...) → final norm → lm_head."""

    def _embed(self, ids: Tensor) -> Tensor:
        return self.token_emb(ids)

    def forward(self, input_ids, kv_caches: Optional[List[dict]] = None) -> Tensor:
        x = self._embed(_ids(input_ids))
        for i, block in enumerate(self.blocks):
            x = block(x, kv_cache=kv_caches[i] if kv_caches is not None else None)
        return self.lm_head(self.norm(x))


class LLaMA(_DecoderLM):
    """LLaMA family (1/2/3) — Touvron et al. 2023: RoPE, SwiGLU, RMSNorm, grouped-query attention,
    no biases. Configurations: 7b, 13b, 70b."""

    CONFIGS = {
        '7b':  dict(embed_dim=4096, num_q_heads=32, num_kv_heads=32, num_layers=32),
        '13b': dict(embed_dim=5120, num_q_heads=40, num_kv_heads=40, num_layers=40),
        '70b': dict(embed_dim=8192, num_q_heads=64, num_kv_heads=8,  num_layers=80),
    }
    _gen_defaults = dict(temperature=1.0, top_k=50, top_p=None)

    def __init__(self, vocab_size: int = 32000, embed_dim: int = 4096, num_q_heads: int = 32,
                 num_kv_heads: int = 32, num_layers: int = 32, ffn_dim: Optional[int] = None,
                 max_seq_len: int = 4096, rope_base: int = 10000, dropout: float = 0.0):
        super().__init__()
        self.num_layers = num_layers
        self.max_seq_len = max_seq_len
        self.rope = RotaryEmbedding(embed_dim // num_q_heads, max_seq_len=max_seq_len, base=rope_base)
        self.token_emb = nn.Embedding(vocab_size, embed_dim)
        self.blocks = nn.ModuleList([LLaMABlock(embed_dim, num_q_heads, num_kv_heads, ffn_dim, dropout, self.rope)
                                     for _ in range(num_layers)])
        self.norm = RMSNorm(embed_dim)
        self.lm_head = nn.Linear(embed_dim, vocab_size, bias=False)

    @classmethod
    def from_config(cls, name: str, **kwargs) -> 'LLaMA':
        return cls(**{**cls.CONFIGS[name], **kwargs})


class MistralBlock(Module):
    """Mistral block: RMSNorm + causal sliding-window GQA + SwiGLU."""

    def __init__(self, embed_dim: int, num_q_heads: int, num_kv_heads: int, ffn_dim: Optional[int],
                 window_size: int = 4096, dropout: float = 0.0, rope: Optional[RotaryEmbedding] = None):
        super().__init__()
        self.ln1 = RMSNorm(embed_dim)
        self.ln2 = RMSNorm(embed_dim)
        self.attn = GroupedQueryAttention(embed_dim, num_q_heads, num_kv_heads, dropout=dropout, bias=False, rope=rope)
        self.window_size = window_size
        self.ffn = SwiGLU(embed_dim, ffn_dim, bias=False)

    def forward(self, x: Tensor, kv_cache: Optional[dict] = None) -> Tensor:
        T = x.shape[1]
        off = kv_cache['k'].shape[2] if kv_cache and 'k' in kv_cache else 0
        i = vp.arange(T).unsqueeze(1) + off
        j = vp.arange(off + T).unsqueeze(0)
        blocked = (j > i) | (i - j >= self.window_size)
        x = x + self.attn(self.ln1(x), mask=blocked, kv_cache=kv_cache)
        return x + self.ffn(self.ln2(x))


class Mistral(_DecoderLM):
    """Mistral 7B — Jiang et al. 2023: LLaMA-style with sliding-window attention and GQA."""

    def __init__(self, vocab_size: int = 32000, embed_dim: int = 4096, num_q_heads: int = 32,
                 num_kv_heads: int = 8, num_layers: int = 32, ffn_dim: int = 14336,
                 window_size: int = 4096, max_seq_len: int = 32768, rope_base: int = 10000, dropout: float = 0.0):
        super().__init__()
        self.num_layers = num_layers
        self.max_seq_len = max_seq_len
        self.rope = RotaryEmbedding(embed_dim // num_q_heads, max_seq_len=max_seq_len, base=rope_base)
        self.token_emb = nn.Embedding(vocab_size, embed_dim)
        self.blocks = nn.ModuleList([MistralBlock(embed_dim, num_q_heads, num_kv_heads, ffn_dim, window_size, dropout, self.rope)
                                     for _ in range(num_layers)])
        self.norm = RMSNorm(embed_dim)
        self.lm_head = nn.Linear(embed_dim, vocab_size, bias=False)


class Qwen2Block(Module):
    """Qwen2 block (Qwen Team 2024): LLaMA-style with biases on the query, key and value projections."""

    def __init__(self, embed_dim: int, num_q_heads: int, num_kv_heads: int, ffn_dim: int,
                 dropout: float = 0.0, rope: Optional[RotaryEmbedding] = None):
        super().__init__()
        self.attn_norm = RMSNorm(embed_dim)
        self.ffn_norm = RMSNorm(embed_dim)
        self.attn = GroupedQueryAttention(embed_dim, num_q_heads, num_kv_heads, dropout=dropout, bias=True, rope=rope)
        self.attn.w_o = nn.Linear(embed_dim, embed_dim, bias=False)
        self.gate_proj = nn.Linear(embed_dim, ffn_dim, bias=False)
        self.up_proj = nn.Linear(embed_dim, ffn_dim, bias=False)
        self.down_proj = nn.Linear(ffn_dim, embed_dim, bias=False)
        self._dropout = dropout

    def forward(self, x: Tensor, kv_cache=None) -> Tensor:
        x = x + self.attn(self.attn_norm(x), kv_cache=kv_cache, causal=True)
        h = self.ffn_norm(x)
        return x + self.down_proj(F.silu(self.gate_proj(h)) * self.up_proj(h))


class Qwen2(_DecoderLM):
    """Qwen2 language model — Qwen Team 2024 (defaults: Qwen2-7B shapes)."""

    def __init__(self, vocab_size: int = 151936, embed_dim: int = 3584, num_q_heads: int = 28,
                 num_kv_heads: int = 4, num_layers: int = 28, ffn_dim: int = 18944,
                 max_seq_len: int = 32768, rope_base: int = 1_000_000, dropout: float = 0.0):
        super().__init__()
        self.num_layers = num_layers
        self.max_seq_len = max_seq_len
        self.rope = RotaryEmbedding(embed_dim // num_q_heads, max_seq_len=max_seq_len, base=rope_base)
        self.token_emb = nn.Embedding(vocab_size, embed_dim)
        self.blocks = nn.ModuleList([Qwen2Block(embed_dim, num_q_heads, num_kv_heads, ffn_dim, dropout, self.rope)
                                     for _ in range(num_layers)])
        self.norm = RMSNorm(embed_dim)
        self.lm_head = nn.Linear(embed_dim, vocab_size, bias=False)


class Phi3Block(Module):
    """Phi-3 block (Microsoft 2024): full multi-head attention with RoPE and a SwiGLU FFN whose gate
    and up projections share one matrix."""

    def __init__(self, embed_dim: int, num_heads: int, ffn_dim: int, dropout: float = 0.0,
                 rope: Optional[RotaryEmbedding] = None):
        super().__init__()
        self.attn_norm = RMSNorm(embed_dim)
        self.ffn_norm = RMSNorm(embed_dim)
        self.attn = GroupedQueryAttention(embed_dim, num_heads, num_heads, dropout=dropout, rope=rope)
        self.gate_up_proj = nn.Linear(embed_dim, 2 * ffn_dim, bias=False)
        self.down_proj = nn.Linear(ffn_dim, embed_dim, bias=False)

    def forward(self, x: Tensor, kv_cache=None) -> Tensor:
        x = x + self.attn(self.attn_norm(x), kv_cache=kv_cache, causal=True)
        gate, up = self.gate_up_proj(self.ffn_norm(x)).chunk(2, dim=-1)
        return x + self.down_proj(F.silu(gate) * up)


class Phi3(_DecoderLM):
    """Microsoft Phi-3 (defaults: Phi-3-mini-4k shapes)."""

    def __init__(self, vocab_size: int = 32064, embed_dim: int = 3072, num_heads: int = 32,
                 num_layers: int = 32, ffn_dim: int = 8192, max_seq_len: int = 4096,
                 rope_base: int = 10_000, dropout: float = 0.0):
        super().__init__()
        self.num_layers = num_layers
        self.max_seq_len = max_seq_len
        self.rope = RotaryEmbedding(embed_dim // num_heads, max_seq_len=max_seq_len, base=rope_base)
        self.token_emb = nn.Embedding(vocab_size, embed_dim)
        self.blocks = nn.ModuleList([Phi3Block(embed_dim, num_heads, ffn_dim, dropout, self.rope) for _ in range(num_layers)])
        self.norm = RMSNorm(embed_dim)
        self.lm_head = nn.Linear(embed_dim, vocab_size, bias=False)


# ── DeepSeek-V2 (multi-head latent attention) ─────────────────────────────────

class MultiHeadLatentAttention(Module):
    """Multi-head Latent Attention (MLA) — DeepSeek-V2 2024.

    Keys and values are rebuilt from a low-rank latent (kv_lora_rank per token), so the cache holds
    only that latent plus one shared rotary key per token. Each head's score is
    q·k_content + rope(q)·rope(k_shared), causal."""

    def __init__(self, embed_dim: int, num_heads: int, kv_lora_rank: int = 512, q_lora_rank: int = 1536,
                 head_dim: int = 128, v_head_dim: int = 128, rope: Optional[RotaryEmbedding] = None):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.v_head_dim = v_head_dim
        self.kv_lora_rank = kv_lora_rank
        self.q_lora_rank = q_lora_rank
        self.rope = rope if rope is not None and rope.dim == head_dim else RotaryEmbedding(head_dim)
        self.scale = (2 * head_dim) ** -0.5
        self.q_a = nn.Linear(embed_dim, q_lora_rank, bias=False)
        self.q_b = nn.Linear(q_lora_rank, num_heads * head_dim, bias=False)
        self.q_norm = RMSNorm(q_lora_rank)
        self.kv_down = nn.Linear(embed_dim, kv_lora_rank + head_dim, bias=False)
        self.kv_norm = RMSNorm(kv_lora_rank)
        self.kv_up = nn.Linear(kv_lora_rank, num_heads * (head_dim + v_head_dim), bias=False)
        self.out_proj = nn.Linear(num_heads * v_head_dim, embed_dim, bias=False)

    def forward(self, x: Tensor, kv_latent_cache: Optional[dict] = None) -> Tensor:
        B, T, _ = x.shape
        H, Dh, Dv = self.num_heads, self.head_dim, self.v_head_dim
        q = _heads(self.q_b(self.q_norm(self.q_a(x))), H)                         # (B, H, T, Dh)
        down = self.kv_down(x)
        latent, k_rope = down[..., :self.kv_lora_rank], down[..., self.kv_lora_rank:]
        k_rope = k_rope.unsqueeze(1)                                              # (B, 1, T, Dh)
        off = 0
        if kv_latent_cache is not None and 'latent' in kv_latent_cache:
            off = kv_latent_cache['latent'].shape[1]
        cos, sin = self.rope.cos_sin(T, off)
        q_r, k_rope = apply_rotary_pos_emb(q, k_rope, cos, sin)
        if kv_latent_cache is not None:
            if 'latent' in kv_latent_cache:
                latent = vp.cat([kv_latent_cache['latent'], latent], dim=1)
                k_rope = vp.cat([kv_latent_cache['k_rope'], k_rope], dim=2)
            kv_latent_cache['latent'], kv_latent_cache['k_rope'] = latent.detach(), k_rope.detach()
        S = latent.shape[1]
        kv = self.kv_up(self.kv_norm(latent)).reshape(B, S, H, Dh + Dv).transpose(1, 2)
        k_c, v = kv[..., :Dh], kv[..., Dh:]
        qq = vp.cat([q, q_r], dim=-1)
        kk = vp.cat([k_c, k_rope.expand(B, H, S, Dh)], dim=-1)
        blocked = vp.arange(S).unsqueeze(0) > vp.arange(T).unsqueeze(1) + (S - T) if T > 1 else None
        out, _ = _attend(qq, kk, v, blocked, scale=self.scale)
        return self.out_proj(_merge(out))


class DeepSeekV2Block(Module):
    """DeepSeek-V2 block: MLA attention + a mixture of routed experts plus always-active shared experts."""

    def __init__(self, embed_dim: int, num_heads: int, ffn_dim: int, num_experts: int = 64, top_k: int = 6,
                 kv_lora_rank: int = 512, q_lora_rank: int = 1536, shared_experts: int = 2,
                 dropout: float = 0.0, rope: Optional[RotaryEmbedding] = None):
        super().__init__()
        from vectorphile.nn.moe import SortedDispatchMoE, Expert
        self.attn_norm = RMSNorm(embed_dim)
        self.ffn_norm = RMSNorm(embed_dim)
        self.attn = MultiHeadLatentAttention(embed_dim, num_heads, kv_lora_rank=kv_lora_rank,
                                             q_lora_rank=q_lora_rank, rope=rope)
        self.moe = SortedDispatchMoE(embed_dim, num_experts, ffn_dim, top_k=top_k, capacity_factor=None, activation='silu')
        self.shared_experts = nn.ModuleList([Expert(embed_dim, ffn_dim, embed_dim, 'silu') for _ in range(shared_experts)])
        self._num_shared = shared_experts
        self.__dict__['aux_loss'] = None

    def forward(self, x: Tensor, kv_cache=None) -> Tensor:
        x = x + self.attn(self.attn_norm(x), kv_latent_cache=kv_cache)
        h = self.ffn_norm(x)
        y, aux = self.moe(h)
        self.__dict__['aux_loss'] = aux
        for exp in self.shared_experts:
            y = y + exp(h)
        return x + y


class DeepSeekV2(_DecoderLM):
    """DeepSeek-V2 — DeepSeek AI 2024: MLA + DeepSeekMoE (defaults: DeepSeek-V2-Lite shapes)."""

    def __init__(self, vocab_size: int = 102400, embed_dim: int = 2048, num_heads: int = 16,
                 num_layers: int = 27, ffn_dim: int = 1408, num_experts: int = 64, top_k: int = 6,
                 shared_experts: int = 2, kv_lora_rank: int = 512, q_lora_rank: int = 1536,
                 max_seq_len: int = 4096, rope_base: int = 10000, dropout: float = 0.0):
        super().__init__()
        self.num_layers = num_layers
        self.max_seq_len = max_seq_len
        self.rope = RotaryEmbedding(128, max_seq_len=max_seq_len, base=rope_base)
        self.token_emb = nn.Embedding(vocab_size, embed_dim)
        self.blocks = nn.ModuleList([DeepSeekV2Block(embed_dim, num_heads, ffn_dim, num_experts, top_k, kv_lora_rank,
                                                     q_lora_rank, shared_experts, dropout, self.rope)
                                     for _ in range(num_layers)])
        self.norm = RMSNorm(embed_dim)
        self.lm_head = nn.Linear(embed_dim, vocab_size, bias=False)

    def aux_loss(self) -> Tensor:
        """Sum of the blocks' load-balancing losses from the last forward pass."""
        losses = [b.aux_loss for b in self.blocks if b.aux_loss is not None]
        return sum(losses[1:], losses[0]) if losses else vp.zeros(1)


# ── Multi-token prediction ────────────────────────────────────────────────────

class MTPHead(Module):
    """Multi-token prediction head (Gloeckle et al. 2024): predicts num_heads future tokens from one pass.

    forward(hidden (B, T, D), token_embeds (B, T, D)) -> list of num_heads logits tensors (B, T, V);
    depth d feeds shared_proj([h, token_embeds]) to its own projection and output layer and passes the
    new hidden state to depth d + 1."""

    def __init__(self, embed_dim: int, vocab_size: int, num_heads: int = 4, tie_weights: bool = False):
        super().__init__()
        self.embed_dim = embed_dim
        self.vocab_size = vocab_size
        self.num_heads = num_heads
        self.shared_proj = nn.Linear(embed_dim * 2, embed_dim)
        self._depth_emb, self._depth_head = [], []
        for d in range(num_heads):
            emb = nn.Linear(embed_dim, embed_dim, bias=False)
            head = nn.Linear(embed_dim, vocab_size, bias=False)
            setattr(self, f'emb_{d}', emb)
            setattr(self, f'head_{d}', head)
            self._depth_emb.append(emb)
            self._depth_head.append(head)

    def forward(self, hidden: Tensor, token_embeds: Tensor) -> list:
        out, h = [], hidden
        for d in range(self.num_heads):
            h = self.shared_proj(vp.cat([h, token_embeds], dim=-1))
            out.append(self._depth_head[d](self._depth_emb[d](h)))
        return out


class MTPLoss(Module):
    """loss = sum_d lambda_d * CE(logits_d[:, :T-d-1], targets[:, d+1:])."""

    def __init__(self, num_heads: int = 4, lambdas=None):
        super().__init__()
        self.num_heads = num_heads
        self.lambdas = lambdas or [0.3] * num_heads

    def forward(self, logits_list: list, targets) -> Tensor:
        tgt = _ids(targets)
        T = tgt.shape[1]
        total = None
        for d, logits in enumerate(logits_list):
            s = d + 1
            if T - s <= 0:
                continue
            V = logits.shape[-1]
            loss = F.cross_entropy(logits[:, :T - s].reshape(-1, V), tgt[:, s:].reshape(-1)) * self.lambdas[d]
            total = loss if total is None else total + loss
        return total if total is not None else vp.zeros(1)


# ── Speculative decoding ──────────────────────────────────────────────────────

class SpeculativeDecoder:
    """Speculative decoding (Leviathan et al. 2023 / Chen et al. 2023).

    A small draft model proposes K tokens; the target model checks all of them in one pass. Accepted
    tokens are kept; the first rejected one is replaced by a sample from the residual distribution.

    Both models must implement ``logits = model.forward(tokens)`` with tokens a list of ints; the
    target returns (K+1)*V logits (one row per position) or the last position's V logits.
    """

    def __init__(self, draft_model, target_model, vocab_size: int, temperature: float = 1.0):
        self.draft = draft_model
        self.target = target_model
        self.V = vocab_size
        self.temp = temperature

    @staticmethod
    def _softmax(logits: list, temperature: float = 1.0) -> list:
        scaled = [v / max(temperature, 1e-9) for v in logits]
        m = max(scaled)
        exps = [_math.exp(v - m) for v in scaled]
        total = sum(exps)
        return [e / total for e in exps]

    @staticmethod
    def _sample(probs: list) -> int:
        r = _random.random()
        cum = 0.0
        for i, p in enumerate(probs):
            cum += p
            if r <= cum:
                return i
        return len(probs) - 1

    @staticmethod
    def _flat(x) -> list:
        if isinstance(x, Tensor):
            return [float(v) for v in x.reshape(-1).tolist()]
        return [float(v) for v in x]

    def _speculative_step(self, tokens: list, K: int):
        draft_tokens, draft_probs = [], []
        ctx = list(tokens)
        for _ in range(K):
            p_d = self._softmax(self._flat(self.draft.forward(ctx)), self.temp)
            tok = self._sample(p_d)
            draft_tokens.append(tok)
            draft_probs.append(p_d)
            ctx.append(tok)
        tfl = self._flat(self.target.forward(ctx))
        V = self.V
        if len(tfl) == (K + 1) * V:
            target_probs = [self._softmax(tfl[i * V:(i + 1) * V], self.temp) for i in range(K + 1)]
        else:
            target_probs = [self._softmax(tfl[-V:], self.temp)] * (K + 1)
        accepted = []
        for i, (tok, p_d) in enumerate(zip(draft_tokens, draft_probs)):
            if _random.random() < min(1.0, target_probs[i][tok] / max(p_d[tok], 1e-9)):
                accepted.append(tok)
            else:
                residual = [max(0.0, target_probs[i][v] - p_d[v]) for v in range(V)]
                r_sum = sum(residual)
                accepted.append(self._sample([r / r_sum for r in residual]) if r_sum > 1e-9
                                else self._sample(target_probs[i]))
                break
        if len(accepted) == K:
            accepted.append(self._sample(target_probs[K]))
        return accepted

    def generate(self, prompt: list, max_new_tokens: int = 128, K: int = 4, eos_token: int = -1) -> list:
        tokens, generated = list(prompt), []
        while len(generated) < max_new_tokens:
            for t in self._speculative_step(tokens, min(K, max_new_tokens - len(generated))):
                generated.append(t)
                tokens.append(t)
                if t == eos_token:
                    return generated
                if len(generated) >= max_new_tokens:
                    break
        return generated


# ── Small Vision Transformer ──────────────────────────────────────────────────

class PatchEmbed(Module):
    """Split images into patches and project each linearly: (B, C, H, W) -> (B, num_patches, embed_dim)."""

    def __init__(self, img_size: int = 224, patch_size: int = 16, in_channels: int = 3, embed_dim: int = 768):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Linear(in_channels * patch_size * patch_size, embed_dim)

    def forward(self, x: Tensor) -> Tensor:
        B, C, H, W = x.shape
        P = self.patch_size
        p = x.reshape(B, C, H // P, P, W // P, P).permute(0, 2, 4, 1, 3, 5)
        return self.proj(p.reshape(B, (H // P) * (W // P), C * P * P))


def _simple_mha(qkv_flat, B_S, S, H, head_dim, scale, causal=False):
    """Multi-head attention on a flat list laid out as (B, S, 3, H, head_dim); returns a flat (B, S, H*head_dim) list."""
    qkv = vp.tensor([float(v) for v in qkv_flat]).reshape(B_S, S, 3, H, head_dim).permute(2, 0, 3, 1, 4)
    out, _ = _attend(qkv[0], qkv[1], qkv[2], scale=scale, causal=causal and S > 1)
    return [float(v) for v in _merge(out).reshape(-1).tolist()]


class ViTBlock(Module):
    """Pre-norm ViT block: RMSNorm → multi-head attention → RMSNorm → SiLU MLP."""

    def __init__(self, embed_dim: int, num_heads: int, mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        self.norm1 = RMSNorm(embed_dim)
        self.norm2 = RMSNorm(embed_dim)
        self.attn = nn.Linear(embed_dim, embed_dim * 3)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        ffn_dim = int(embed_dim * mlp_ratio)
        self.ff1 = nn.Linear(embed_dim, ffn_dim)
        self.ff2 = nn.Linear(ffn_dim, embed_dim)
        self.num_heads = num_heads
        self.embed_dim = embed_dim
        self.dropout_p = dropout

    def forward(self, x: Tensor) -> Tensor:
        B, S, D = x.shape
        qkv = self.attn(self.norm1(x)).reshape(B, S, 3, self.num_heads, D // self.num_heads).permute(2, 0, 3, 1, 4)
        out, _ = _attend(qkv[0], qkv[1], qkv[2], None, None, self.dropout_p, self.training)
        x = x + self.out_proj(_merge(out))
        return x + self.ff2(F.silu(self.ff1(self.norm2(x))))


class ViT(Module):
    """Vision Transformer (Dosovitskiy et al. 2020): patches + [CLS] (+ optional register tokens) +
    learned positions → blocks → norm → head on [CLS]. x: (B, C, H, W) -> logits (B, num_classes)."""

    def __init__(self, img_size: int = 224, patch_size: int = 16, in_channels: int = 3, num_classes: int = 1000,
                 embed_dim: int = 768, depth: int = 12, num_heads: int = 12, mlp_ratio: float = 4.0,
                 num_registers: int = 0):
        super().__init__()
        self.patch_embed = PatchEmbed(img_size, patch_size, in_channels, embed_dim)
        self.num_registers = num_registers
        self.cls_token = nn.Parameter(vp.randn(1, 1, embed_dim) * 0.02)
        if num_registers:
            self.register_tokens = nn.Parameter(vp.randn(1, num_registers, embed_dim) * 0.02)
        self.pos_emb = nn.Embedding(self.patch_embed.num_patches + 1 + num_registers, embed_dim)
        self.blocks = nn.Sequential(*[ViTBlock(embed_dim, num_heads, mlp_ratio) for _ in range(depth)])
        self.norm = RMSNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)
        self.embed_dim = embed_dim

    def forward(self, x: Tensor) -> Tensor:
        p = self.patch_embed(x)
        B = p.shape[0]
        toks = [self.cls_token.expand(B, 1, self.embed_dim), p]
        if self.num_registers:
            toks.append(self.register_tokens.expand(B, self.num_registers, self.embed_dim))
        h = vp.cat(toks, dim=1)
        h = h + self.pos_emb(vp.arange(h.shape[1]).unsqueeze(0))
        return self.head(self.norm(self.blocks(h))[:, 0])


# ── Mamba (selective state space model) ───────────────────────────────────────

def selective_scan(u: Tensor, dt: Tensor, A: Tensor, Bm: Tensor, Cm: Tensor, D: Optional[Tensor] = None,
                   state: Optional[Tensor] = None, return_state: bool = False):
    """Mamba's selective scan. u, dt: (B, L, Din); A: (Din, N); Bm, Cm: (B, L, N); D: (Din,).

    h_t = exp(dt_t A) h_{t-1} + dt_t B_t u_t;  y_t = C_t · h_t + D u_t."""
    Bsz, L, Din = u.shape
    N = A.shape[-1]
    dA = vp.exp(dt.unsqueeze(-1) * A)                              # (B, L, Din, N)
    dBu = (dt * u).unsqueeze(-1) * Bm.unsqueeze(2)                 # (B, L, Din, N)
    from vectorphile.onnx import is_in_onnx_export
    if is_in_onnx_export() or dA.dtype == vp.float64:
        h = state if state is not None else vp.zeros(Bsz, Din, N)
        hs = []
        for t in range(L):
            h = dA[:, t] * h + dBu[:, t]
            hs.append(h)
        H = vp.stack(hs, dim=1)
    else:                                                           # native scan with a native backward
        h0 = None if state is None else state.reshape(Bsz, Din * N)
        H = F.linear_recurrence(dA.reshape(Bsz, L, Din * N), dBu.reshape(Bsz, L, Din * N), h0).reshape(Bsz, L, Din, N)
        h = H[:, -1]
    y = (H * Cm.unsqueeze(2)).sum(dim=-1)
    if D is not None:
        y = y + u * D
    return (y, h) if return_state else y


class MambaBlock(Module):
    """Mamba block (Gu & Dao 2023) with its own pre-norm and residual:
    x + out_proj(selective_scan(silu(causal_conv(in_x))) * silu(z))."""

    def __init__(self, d_model: int, d_state: int = 16, expand: int = 2, d_conv: int = 4, dt_rank='auto'):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = d_model * expand
        self.d_conv = d_conv
        self.dt_rank = max(1, (d_model + 15) // 16) if dt_rank == 'auto' else int(dt_rank)
        self.norm = RMSNorm(d_model)
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, d_conv, groups=self.d_inner, padding=d_conv - 1)
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)
        self.A_log = nn.Parameter(vp.log(vp.arange(1, d_state + 1).float()).unsqueeze(0).repeat(self.d_inner, 1))
        self.D = nn.Parameter(vp.ones(self.d_inner))
        with vp.no_grad():                                         # dt between 1e-3 and 1e-1 at the start
            dt0 = vp.exp(vp.rand(self.d_inner) * (_math.log(0.1) - _math.log(1e-3)) + _math.log(1e-3))
            self.dt_proj.bias.copy_(dt0 + vp.log(-vp.expm1(-dt0)))

    def mix(self, x: Tensor) -> Tensor:
        L = x.shape[1]
        xi, z = self.in_proj(x).chunk(2, dim=-1)
        xi = F.silu(self.conv1d(xi.transpose(1, 2))[..., :L].transpose(1, 2))
        R, N = self.dt_rank, self.d_state
        xbc = self.x_proj(xi)
        dt = F.softplus(self.dt_proj(xbc[..., :R]))
        y = selective_scan(xi, dt, -vp.exp(self.A_log), xbc[..., R:R + N], xbc[..., R + N:], self.D)
        return self.out_proj(y * F.silu(z))

    def forward(self, x: Tensor) -> Tensor:
        return x + self.mix(self.norm(x))


class Mamba(Module):
    """Mamba language model: embedding → MambaBlocks → RMSNorm → output layer."""

    def __init__(self, vocab_size: int = 50257, d_model: int = 512, depth: int = 24, d_state: int = 16, expand: int = 2):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.Sequential(*[MambaBlock(d_model, d_state, expand) for _ in range(depth)])
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids) -> Tensor:
        return self.head(self.norm(self.blocks(self.embed(_ids(input_ids)))))


# ── RetNet ────────────────────────────────────────────────────────────────────

def _retention(q: Tensor, k: Tensor, v: Tensor, gammas) -> Tensor:
    """Parallel retention: o_n = sum_{m<=n} gamma^(n-m) (q_n · k_m) v_m, per head. q, k, v: (B, H, L, D)."""
    L = q.shape[2]
    n = vp.arange(L).float()
    diff = n.unsqueeze(1) - n.unsqueeze(0)                          # n - m
    g = vp.tensor([float(x) for x in gammas]).reshape(-1, 1, 1)
    decay = vp.where(diff >= 0, vp.exp(diff.clamp(min=0) * vp.log(g)), vp.zeros(1))  # (H, L, L)
    return ((q @ k.transpose(-2, -1)) * decay) @ v


class RetentionHead(Module):
    """One retention head (Sun et al. 2023), parallel causal form:
    o_n = sum_{m<=n} gamma^(n-m) (q_n · k_m) v_m.

    forward(q, k, v, L): (L, head_dim) Tensors, or flat lists of L * head_dim values (returns the same kind)."""

    def __init__(self, head_dim: int, gamma: float = 0.9):
        super().__init__()
        self.head_dim = head_dim
        self.gamma = gamma

    def forward(self, q, k, v, L: int):
        lists = not isinstance(q, Tensor)
        q, k, v = (_t(vp.tensor([float(x) for x in a]) if not isinstance(a, Tensor) else a).reshape(1, 1, L, self.head_dim)
                   for a in (q, k, v))
        out = _retention(q, k, v, [self.gamma]).reshape(L, self.head_dim)
        return [float(x) for x in out.reshape(-1).tolist()] if lists else out


class RetNetBlock(Module):
    """RetNet block: multi-scale retention (gamma_h = 1 - 2^(-5-h)) + SiLU FFN, both pre-norm with residuals."""

    def __init__(self, d_model: int, num_heads: int = 8, ffn_dim: int = None):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        ffn_dim = ffn_dim or d_model * 4
        self.qkv_proj = nn.Linear(d_model, d_model * 3, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.ff1 = nn.Linear(d_model, ffn_dim, bias=False)
        self.ff2 = nn.Linear(ffn_dim, d_model, bias=False)
        self.norm1 = RMSNorm(d_model)
        self.norm2 = RMSNorm(d_model)
        self.heads = [RetentionHead(self.head_dim, gamma=1.0 - 2.0 ** (-5.0 - h)) for h in range(num_heads)]

    def forward(self, x: Tensor) -> Tensor:
        q, k, v = (_heads(t, self.num_heads) for t in self.qkv_proj(self.norm1(x)).chunk(3, dim=-1))
        r = _retention(q, k * (self.head_dim ** -0.5), v, [h.gamma for h in self.heads])
        x = x + self.out_proj(_merge(r))
        return x + self.ff2(F.silu(self.ff1(self.norm2(x))))


class RetNet(Module):
    """Retentive Network language model (Sun et al. 2023)."""

    def __init__(self, vocab_size: int = 50257, d_model: int = 512, depth: int = 12, num_heads: int = 8, ffn_dim: int = None):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.Sequential(*[RetNetBlock(d_model, num_heads, ffn_dim) for _ in range(depth)])
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids) -> Tensor:
        return self.head(self.norm(self.blocks(self.embed(_ids(input_ids)))))


# ── RWKV ──────────────────────────────────────────────────────────────────────

def _token_shift(x: Tensor) -> Tensor:
    """x shifted one step later in time (the first step sees zeros)."""
    return vp.cat([vp.zeros(x.shape[0], 1, x.shape[2]), x[:, :-1]], dim=1)


def rwkv_wkv(w: Tensor, u: Tensor, k: Tensor, v: Tensor) -> Tensor:
    """RWKV-4 WKV in its numerically stable recurrent form. w: (C,) negative per-step decay,
    u: (C,) bonus for the current token, k, v: (B, T, C).

    wkv_t = (sum_{i<t} e^{(t-1-i)w + k_i} v_i + e^{u+k_t} v_t) / (sum_{i<t} e^{(t-1-i)w + k_i} + e^{u+k_t})"""
    from vectorphile.nn.architectures.rwkv import wkv
    return wkv(w, u, k, v)[0]


class RWKVTimeMix(Module):
    """RWKV time mixing: token shift, then out(sigmoid(r) * WKV(k, v)) with a learnable per-channel
    decay (w = -exp(time_decay)) and current-token bonus (time_first)."""

    def __init__(self, d_model: int, layer_id: int = 0):
        super().__init__()
        self.d_model = d_model
        self.time_w = nn.Linear(d_model, d_model, bias=False)      # receptance
        self.time_k = nn.Linear(d_model, d_model, bias=False)
        self.time_v = nn.Linear(d_model, d_model, bias=False)
        self.time_out = nn.Linear(d_model, d_model, bias=False)
        self.time_decay = nn.Parameter(vp.log(vp.arange(1, d_model + 1).float() / d_model))
        self.time_first = nn.Parameter(vp.zeros(d_model))
        self.time_mix_k = nn.Parameter(vp.full((d_model,), 0.5))
        self.time_mix_v = nn.Parameter(vp.full((d_model,), 0.5))
        self.time_mix_r = nn.Parameter(vp.full((d_model,), 0.5))

    @property
    def _w(self):
        return [float(v) for v in (-vp.exp(self.time_decay)).tolist()]

    @property
    def _u(self):
        return [float(v) for v in self.time_first.tolist()]

    def forward(self, x: Tensor) -> Tensor:
        xx = _token_shift(x)
        mix = lambda m: x * m + xx * (1 - m)
        r = self.time_w(mix(self.time_mix_r))
        k = self.time_k(mix(self.time_mix_k))
        v = self.time_v(mix(self.time_mix_v))
        return self.time_out(F.sigmoid(r) * rwkv_wkv(-vp.exp(self.time_decay), self.time_first, k, v))


class RWKVChannelMix(Module):
    """RWKV channel mixing: token shift, then sigmoid(r) * value(relu(key)^2)."""

    def __init__(self, d_model: int, ffn_mult: int = 4):
        super().__init__()
        self.key = nn.Linear(d_model, d_model * ffn_mult, bias=False)
        self.value = nn.Linear(d_model * ffn_mult, d_model, bias=False)
        self.receptance = nn.Linear(d_model, d_model, bias=False)
        self.time_mix_k = nn.Parameter(vp.full((d_model,), 0.5))
        self.time_mix_r = nn.Parameter(vp.full((d_model,), 0.5))

    def forward(self, x: Tensor) -> Tensor:
        xx = _token_shift(x)
        xk = x * self.time_mix_k + xx * (1 - self.time_mix_k)
        xr = x * self.time_mix_r + xx * (1 - self.time_mix_r)
        return F.sigmoid(self.receptance(xr)) * self.value(F.relu(self.key(xk)) ** 2)


class RWKVBlock(Module):
    """RWKV block: pre-norm time mixing + pre-norm channel mixing, both with residuals."""

    def __init__(self, d_model: int, layer_id: int = 0, ffn_mult: int = 4):
        super().__init__()
        self.ln1 = RMSNorm(d_model)
        self.ln2 = RMSNorm(d_model)
        self.time_mix = RWKVTimeMix(d_model, layer_id)
        self.chan_mix = RWKVChannelMix(d_model, ffn_mult)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.time_mix(self.ln1(x))
        return x + self.chan_mix(self.ln2(x))


class RWKV(Module):
    """RWKV language model (Peng et al. 2023): linear in sequence length."""

    def __init__(self, vocab_size: int = 50257, d_model: int = 512, depth: int = 12, ffn_mult: int = 4):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.Sequential(*[RWKVBlock(d_model, i, ffn_mult) for i in range(depth)])
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids) -> Tensor:
        return self.head(self.norm(self.blocks(self.embed(_ids(input_ids)))))


# ── Gemma ─────────────────────────────────────────────────────────────────────

class GemmaBlock(Module):
    """Gemma block (Google DeepMind 2024): pre-RMSNorm, causal GQA with RoPE, GeGLU FFN, no biases."""

    def __init__(self, embed_dim: int, num_heads: int, ffn_dim: int, num_kv_heads: int = None,
                 dropout: float = 0.0, rope: RotaryEmbedding = None):
        super().__init__()
        self.attn_norm = RMSNorm(embed_dim)
        self.ffn_norm = RMSNorm(embed_dim)
        self.rope = rope if rope is not None else RotaryEmbedding(embed_dim // num_heads)
        self.attn = GroupedQueryAttention(embed_dim, num_heads, num_kv_heads or num_heads, dropout=dropout, rope=self.rope)
        self.ffn = GeGLU(embed_dim, ffn_dim, bias=False)

    def forward(self, x: Tensor, kv_cache: dict = None) -> Tensor:
        x = x + self.attn(self.attn_norm(x), kv_cache=kv_cache, causal=True)
        return x + self.ffn(self.ffn_norm(x))


class Gemma(_DecoderLM):
    """Gemma language model (defaults: Gemma-2B shapes). Embeddings are scaled by sqrt(embed_dim)
    and the output layer is tied to them."""

    def __init__(self, vocab_size: int = 256000, embed_dim: int = 2048, num_heads: int = 8, num_kv_heads: int = 1,
                 num_layers: int = 18, ffn_dim: int = 16384, max_seq_len: int = 8192, rope_base: float = 10000.0,
                 dropout: float = 0.0):
        super().__init__()
        self.num_layers = num_layers
        self.max_seq_len = max_seq_len
        self.embed_scale = _math.sqrt(embed_dim)
        self.rope = RotaryEmbedding(embed_dim // num_heads, max_seq_len=max_seq_len, base=rope_base)
        self.token_emb = nn.Embedding(vocab_size, embed_dim)
        self.blocks = nn.ModuleList([GemmaBlock(embed_dim, num_heads, ffn_dim, num_kv_heads, dropout, self.rope)
                                     for _ in range(num_layers)])
        self.norm = RMSNorm(embed_dim)
        self.lm_head = nn.Linear(embed_dim, vocab_size, bias=False)
        self.lm_head.weight = self.token_emb.weight

    def _embed(self, ids: Tensor) -> Tensor:
        return self.token_emb(ids) * self.embed_scale


# ── Mixtral ───────────────────────────────────────────────────────────────────

class MixtralExpert(Module):
    """One SwiGLU expert: w2(silu(w1 x) * w3 x)."""

    def __init__(self, embed_dim: int, ffn_dim: int):
        super().__init__()
        self.w1 = nn.Linear(embed_dim, ffn_dim, bias=False)
        self.w2 = nn.Linear(ffn_dim, embed_dim, bias=False)
        self.w3 = nn.Linear(embed_dim, ffn_dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class MixtralSparseMoE(Module):
    """Sparse mixture of experts: each token goes to its top_k experts, weighted by their softmax
    probabilities renormalised over the chosen ones."""

    def __init__(self, embed_dim: int, ffn_dim: int, num_experts: int = 8, top_k: int = 2):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.gate = nn.Linear(embed_dim, num_experts, bias=False)
        self.experts = nn.ModuleList([MixtralExpert(embed_dim, ffn_dim) for _ in range(num_experts)])
        self.__dict__['router_logits'] = None

    def forward(self, x: Tensor) -> Tensor:
        from vectorphile.nn.moe import _dispatch
        D = x.shape[-1]
        flat = x.reshape(-1, D)
        logits = self.gate(flat)
        self.__dict__['router_logits'] = logits
        best, idx = logits.topk(self.top_k, dim=-1)
        y = _dispatch(flat, idx._data, F.softmax(best, dim=-1), self.experts)
        return y.reshape(tuple(x.shape))

    def load_balancing_loss(self) -> Tensor:
        """Switch-style auxiliary loss from the last forward pass: E * sum_e f_e * P_e."""
        p = F.softmax(self.router_logits, dim=-1)
        _, idx = self.router_logits.topk(self.top_k, dim=-1)
        f = F.one_hot(idx, self.num_experts).float().sum(dim=1).mean(dim=0) / self.top_k
        return (f.detach() * p.mean(dim=0)).sum() * self.num_experts


class MixtralBlock(Module):
    """Mixtral block: causal GQA with RoPE + sparse MoE FFN, pre-RMSNorm."""

    def __init__(self, embed_dim: int, num_heads: int, ffn_dim: int, num_experts: int = 8, top_k: int = 2,
                 num_kv_heads: int = 8, max_seq_len: int = 2048, eps: float = 1e-5,
                 rope: Optional[RotaryEmbedding] = None):
        super().__init__()
        self.attn_norm = RMSNorm(embed_dim, eps=eps)
        self.ffn_norm = RMSNorm(embed_dim, eps=eps)
        self.rope = rope if rope is not None else RotaryEmbedding(embed_dim // num_heads, max_seq_len=max_seq_len)
        self.attn = GroupedQueryAttention(embed_dim, num_heads, num_kv_heads, rope=self.rope)
        self.moe = MixtralSparseMoE(embed_dim, ffn_dim, num_experts, top_k)

    def forward(self, x: Tensor, kv_cache: Optional[dict] = None) -> Tensor:
        x = x + self.attn(self.attn_norm(x), kv_cache=kv_cache, causal=True)
        return x + self.moe(self.ffn_norm(x))


class Mixtral(_DecoderLM):
    """Mixtral-style sparse-MoE language model (Mistral AI, 2023)."""

    def __init__(self, vocab_size: int = 32000, embed_dim: int = 4096, num_heads: int = 32, num_kv_heads: int = 8,
                 num_layers: int = 32, ffn_dim: int = 14336, num_experts: int = 8, top_k: int = 2,
                 max_seq_len: int = 32768):
        super().__init__()
        self.num_layers = num_layers
        self.max_seq_len = max_seq_len
        self.rope = RotaryEmbedding(embed_dim // num_heads, max_seq_len=max_seq_len, base=1_000_000)
        self.token_emb = nn.Embedding(vocab_size, embed_dim)
        self.blocks = nn.ModuleList([MixtralBlock(embed_dim, num_heads, ffn_dim, num_experts, top_k, num_kv_heads,
                                                  max_seq_len, rope=self.rope) for _ in range(num_layers)])
        self.norm = RMSNorm(embed_dim)
        self.lm_head = nn.Linear(embed_dim, vocab_size, bias=False)

    def load_balancing_loss(self) -> Tensor:
        losses = [b.moe.load_balancing_loss() for b in self.blocks if b.moe.router_logits is not None]
        return sum(losses[1:], losses[0]) / len(losses) if losses else vp.zeros(1)

    @classmethod
    def mixtral_8x7b(cls) -> 'Mixtral':
        return cls(vocab_size=32000, embed_dim=4096, num_heads=32, num_kv_heads=8,
                   num_layers=32, ffn_dim=14336, num_experts=8, top_k=2)

    @classmethod
    def mixtral_8x22b(cls) -> 'Mixtral':
        return cls(vocab_size=32000, embed_dim=6144, num_heads=48, num_kv_heads=8,
                   num_layers=56, ffn_dim=16384, num_experts=8, top_k=2)


# ── Falcon ────────────────────────────────────────────────────────────────────

class FalconMQA(Module):
    """Falcon multi-query attention: every query head shares one key/value head; causal, with RoPE."""

    def __init__(self, embed_dim: int, num_heads: int, bias: bool = False, max_seq_len: int = 2048):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.k_proj = nn.Linear(embed_dim, self.head_dim, bias=bias)
        self.v_proj = nn.Linear(embed_dim, self.head_dim, bias=bias)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.rope = RotaryEmbedding(self.head_dim, max_seq_len=max_seq_len)

    def forward(self, x: Tensor, kv_cache: Optional[dict] = None) -> Tensor:
        squeeze = x.dim() == 2
        if squeeze:
            x = x.unsqueeze(0)
        q = _heads(self.q_proj(x), self.num_heads)
        k = _heads(self.k_proj(x), 1)
        v = _heads(self.v_proj(x), 1)
        off = kv_cache['k'].shape[2] if kv_cache and 'k' in kv_cache else 0
        q, k = self.rope(q, k, off)
        if kv_cache is not None:
            if 'k' in kv_cache:
                k, v = vp.cat([kv_cache['k'], k], dim=2), vp.cat([kv_cache['v'], v], dim=2)
            kv_cache['k'], kv_cache['v'] = k.detach(), v.detach()
        T, S = q.shape[2], k.shape[2]
        blocked = vp.arange(S).unsqueeze(0) > vp.arange(T).unsqueeze(1) + (S - T) if T > 1 else None
        H = self.num_heads
        out, _ = _attend(q, k.expand(k.shape[0], H, S, self.head_dim), v.expand(v.shape[0], H, S, self.head_dim), blocked)
        y = self.out_proj(_merge(out))
        return y[0] if squeeze else y


def _flat_list(nd):
    if isinstance(nd, Tensor):
        return nd.reshape(-1).tolist()
    if hasattr(nd, 'to_flat_list'):
        return nd.to_flat_list()
    if hasattr(nd, 'tolist'):
        return nd.tolist()
    return list(nd)


class FalconBlock(Module):
    """Falcon block: one LayerNorm feeding attention and a GELU-gated FFN in parallel."""

    def __init__(self, embed_dim: int, num_heads: int, ffn_dim: int, eps: float = 1e-5):
        super().__init__()
        self.ln = nn.LayerNorm(embed_dim, eps=eps)
        self.attn = FalconMQA(embed_dim, num_heads, bias=False)
        self.ff_gate = nn.Linear(embed_dim, ffn_dim * 2, bias=False)
        self.ff_out = nn.Linear(ffn_dim, embed_dim, bias=False)

    def forward(self, x: Tensor, kv_cache: Optional[dict] = None) -> Tensor:
        h = self.ln(x)
        g, v = self.ff_gate(h).chunk(2, dim=-1)
        return x + self.attn(h, kv_cache=kv_cache) + self.ff_out(_gelu(g) * v)


class Falcon(_DecoderLM):
    """Falcon language model (TII, 2023). 7B/40B/180B configurations."""

    def __init__(self, vocab_size: int = 65024, embed_dim: int = 4544, num_heads: int = 71,
                 num_layers: int = 32, ffn_dim: int = 18176):
        super().__init__()
        self.num_layers = num_layers
        self.token_emb = nn.Embedding(vocab_size, embed_dim)
        self.blocks = nn.ModuleList([FalconBlock(embed_dim, num_heads, ffn_dim) for _ in range(num_layers)])
        self.ln_f = nn.LayerNorm(embed_dim)
        self.lm_head = nn.Linear(embed_dim, vocab_size, bias=False)

    @property
    def norm(self):
        return self.ln_f

    @classmethod
    def falcon_7b(cls) -> 'Falcon':
        return cls(vocab_size=65024, embed_dim=4544, num_heads=71, num_layers=32, ffn_dim=18176)

    @classmethod
    def falcon_40b(cls) -> 'Falcon':
        return cls(vocab_size=65024, embed_dim=8192, num_heads=128, num_layers=60, ffn_dim=32768)

    @classmethod
    def falcon_180b(cls) -> 'Falcon':
        return cls(vocab_size=65024, embed_dim=14848, num_heads=232, num_layers=80, ffn_dim=59392)


# ── Phi-2 ─────────────────────────────────────────────────────────────────────

class Phi2Block(Module):
    """Phi-2 block (Microsoft 2023): one LayerNorm feeding causal attention (rotary on the first
    rotary_dim dimensions of each head) and a GELU MLP in parallel."""

    def __init__(self, embed_dim: int, num_heads: int, ffn_dim: int, eps: float = 1e-5, rotary_dim: int = 32):
        super().__init__()
        self.ln = nn.LayerNorm(embed_dim, eps=eps)
        self.qkv_proj = nn.Linear(embed_dim, 3 * embed_dim, bias=True)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=True)
        self.fc1 = nn.Linear(embed_dim, ffn_dim, bias=True)
        self.fc2 = nn.Linear(ffn_dim, embed_dim, bias=True)
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.rotary_dim = min(rotary_dim, self.head_dim) // 2 * 2
        self.rope = RotaryEmbedding(self.rotary_dim) if self.rotary_dim else None

    def _gelu(self, x):
        return _gelu(x) if isinstance(x, Tensor) else _gelu(_t(x))._data

    def forward(self, x: Tensor, kv_cache: Optional[dict] = None) -> Tensor:
        h = self.ln(x)
        q, k, v = (_heads(t, self.num_heads) for t in self.qkv_proj(h).chunk(3, dim=-1))
        off = kv_cache['k'].shape[2] if kv_cache and 'k' in kv_cache else 0
        if self.rope is not None:
            r = self.rotary_dim
            qr, kr = self.rope(q[..., :r], k[..., :r], off)
            q, k = vp.cat([qr, q[..., r:]], dim=-1), vp.cat([kr, k[..., r:]], dim=-1)
        if kv_cache is not None:
            if 'k' in kv_cache:
                k, v = vp.cat([kv_cache['k'], k], dim=2), vp.cat([kv_cache['v'], v], dim=2)
            kv_cache['k'], kv_cache['v'] = k.detach(), v.detach()
        T, S = q.shape[2], k.shape[2]
        blocked = vp.arange(S).unsqueeze(0) > vp.arange(T).unsqueeze(1) + (S - T) if T > 1 else None
        out, _ = _attend(q, k, v, blocked)
        return x + self.out_proj(_merge(out)) + self.fc2(_gelu(self.fc1(h)))


class Phi2(_DecoderLM):
    """Phi-2 language model (Microsoft Research 2023), 2.7B by default."""

    def __init__(self, vocab_size: int = 51200, embed_dim: int = 2560, num_heads: int = 32, num_layers: int = 32,
                 ffn_dim: int = 10240, eps: float = 1e-5):
        super().__init__()
        self.num_layers = num_layers
        self.embed = nn.Embedding(vocab_size, embed_dim)
        self.blocks = nn.ModuleList([Phi2Block(embed_dim, num_heads, ffn_dim, eps) for _ in range(num_layers)])
        self.ln_f = nn.LayerNorm(embed_dim, eps=eps)
        self.lm_head = nn.Linear(embed_dim, vocab_size, bias=True)

    def _embed(self, ids: Tensor) -> Tensor:
        return self.embed(ids)

    @property
    def norm(self):
        return self.ln_f

    @classmethod
    def phi2(cls) -> 'Phi2':
        return cls(vocab_size=51200, embed_dim=2560, num_heads=32, num_layers=32, ffn_dim=10240)


# ── OPT ───────────────────────────────────────────────────────────────────────

class OPTBlock(Module):
    """OPT block (Meta AI 2022): pre-LayerNorm causal multi-head attention + ReLU FFN."""

    def __init__(self, embed_dim: int, num_heads: int, ffn_dim: int, dropout: float = 0.0, eps: float = 1e-5):
        super().__init__()
        self.self_attn_layer_norm = nn.LayerNorm(embed_dim, eps=eps)
        self.final_layer_norm = nn.LayerNorm(embed_dim, eps=eps)
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=True)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=True)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=True)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=True)
        self.fc1 = nn.Linear(embed_dim, ffn_dim, bias=True)
        self.fc2 = nn.Linear(ffn_dim, embed_dim, bias=True)
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.dropout = dropout

    def _relu(self, x_nd):
        return F.relu(_t(x_nd))._data

    def forward(self, x: Tensor, kv_cache: Optional[dict] = None) -> Tensor:
        h = self.self_attn_layer_norm(x)
        q, k, v = (_heads(m(h), self.num_heads) for m in (self.q_proj, self.k_proj, self.v_proj))
        if kv_cache is not None:
            if 'k' in kv_cache:
                k, v = vp.cat([kv_cache['k'], k], dim=2), vp.cat([kv_cache['v'], v], dim=2)
            kv_cache['k'], kv_cache['v'] = k.detach(), v.detach()
        T, S = q.shape[2], k.shape[2]
        blocked = vp.arange(S).unsqueeze(0) > vp.arange(T).unsqueeze(1) + (S - T) if T > 1 else None
        out, _ = _attend(q, k, v, blocked, None, self.dropout, self.training)
        x = x + F.dropout(self.out_proj(_merge(out)), self.dropout, self.training)
        return x + F.dropout(self.fc2(F.relu(self.fc1(self.final_layer_norm(x)))), self.dropout, self.training)


class OPT(_CausalLM, Module):
    """OPT (Open Pre-trained Transformer, Meta AI 2022), 125M by default. Learned positions are offset
    by 2, as in the released checkpoints."""

    def __init__(self, vocab_size: int = 50272, embed_dim: int = 768, num_heads: int = 12, num_layers: int = 12,
                 ffn_dim: int = 3072, max_seq_len: int = 2048, dropout: float = 0.0, eps: float = 1e-5):
        super().__init__()
        self.num_layers = num_layers
        self.max_seq_len = max_seq_len
        self.embed_tokens = nn.Embedding(vocab_size, embed_dim)
        self.embed_positions = nn.Embedding(max_seq_len + 2, embed_dim)
        self.final_layer_norm = nn.LayerNorm(embed_dim, eps=eps)
        self.blocks = nn.ModuleList([OPTBlock(embed_dim, num_heads, ffn_dim, dropout, eps) for _ in range(num_layers)])
        self.lm_head = nn.Linear(embed_dim, vocab_size, bias=False)
        self.lm_head.weight = self.embed_tokens.weight

    def forward(self, input_ids, kv_caches: Optional[List[dict]] = None) -> Tensor:
        ids = _ids(input_ids)
        off = _cache_len(kv_caches)
        x = self.embed_tokens(ids) + self.embed_positions(vp.arange(off + 2, off + 2 + ids.shape[1]).unsqueeze(0))
        for i, block in enumerate(self.blocks):
            x = block(x, kv_caches[i] if kv_caches is not None else None)
        return self.lm_head(self.final_layer_norm(x))

    @classmethod
    def opt_125m(cls) -> 'OPT':
        return cls(vocab_size=50272, embed_dim=768, num_heads=12, num_layers=12, ffn_dim=3072)

    @classmethod
    def opt_1_3b(cls) -> 'OPT':
        return cls(vocab_size=50272, embed_dim=2048, num_heads=32, num_layers=24, ffn_dim=8192)

    @classmethod
    def opt_6_7b(cls) -> 'OPT':
        return cls(vocab_size=50272, embed_dim=4096, num_heads=32, num_layers=32, ffn_dim=16384)

    @classmethod
    def opt_30b(cls) -> 'OPT':
        return cls(vocab_size=50272, embed_dim=7168, num_heads=56, num_layers=48, ffn_dim=28672)

    @classmethod
    def opt_66b(cls) -> 'OPT':
        return cls(vocab_size=50272, embed_dim=9216, num_heads=72, num_layers=64, ffn_dim=36864)
