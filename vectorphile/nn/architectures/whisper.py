"""Whisper, OpenAI's speech recognition encoder-decoder (Radford et al. 2022).

Encoder: log-mel spectrogram -> two convolutions (the second halves the length) -> sinusoidal positions -> transformer layers.
Decoder: token and learned position embeddings -> transformer layers with cross-attention -> logits through the tied embedding.
Parameters carry Hugging Face's names, so the state dict of transformers' WhisperModel (without its leading 'model.') loads as it is.
"""
from __future__ import annotations

import math
from typing import Optional

import vectorphile as vp
import vectorphile.nn as nn
import vectorphile.nn.functional as F
from vectorphile.core.tensor import Tensor


def sinusoids(length: int, channels: int, max_timescale: float = 10000.0) -> Tensor:
    step = math.log(max_timescale) / (channels // 2 - 1)
    t = vp.arange(length).float().unsqueeze(1) * vp.exp(-step * vp.arange(channels // 2).float()).unsqueeze(0)
    return vp.cat([t.sin(), t.cos()], dim=1)


class WhisperAttention(nn.Module):
    """Multi-head attention. cache: a dict that keeps this layer's keys and values between decoding steps."""

    def __init__(self, embed_dim: int, num_heads: int):
        super().__init__()
        if embed_dim % num_heads:
            raise ValueError(f'embed_dim {embed_dim} is not divisible by num_heads {num_heads}')
        self.num_heads = num_heads
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def _split(self, x):
        B, T, C = x.shape
        return x.reshape(B, T, self.num_heads, C // self.num_heads).transpose(1, 2)

    def forward(self, x: Tensor, context: Optional[Tensor] = None, causal: bool = False, cache: Optional[dict] = None) -> Tensor:
        q = self._split(self.q_proj(x))
        if context is not None and cache:                       # cross-attention: the encoder's output does not change
            k, v = cache['k'], cache['v']
        else:
            src = x if context is None else context
            k, v = self._split(self.k_proj(src)), self._split(self.v_proj(src))
            if cache:
                k, v = vp.cat([cache['k'], k], dim=2), vp.cat([cache['v'], v], dim=2)
            if cache is not None:
                cache['k'], cache['v'] = k, v
        T, S = q.shape[2], k.shape[2]
        mask = None
        if causal and T > 1 and S > T:                          # several new tokens after cached ones
            mask = vp.arange(S).unsqueeze(0) <= vp.arange(T).unsqueeze(1) + (S - T)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal and T > 1 and mask is None)
        return self.out_proj(y.transpose(1, 2).reshape(x.shape))


class WhisperEncoderLayer(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, ffn_dim: int):
        super().__init__()
        self.self_attn = WhisperAttention(embed_dim, num_heads)
        self.self_attn_layer_norm = nn.LayerNorm(embed_dim)
        self.fc1 = nn.Linear(embed_dim, ffn_dim)
        self.fc2 = nn.Linear(ffn_dim, embed_dim)
        self.final_layer_norm = nn.LayerNorm(embed_dim)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.self_attn(self.self_attn_layer_norm(x))
        return x + self.fc2(F.gelu(self.fc1(self.final_layer_norm(x))))


class WhisperDecoderLayer(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, ffn_dim: int):
        super().__init__()
        self.self_attn = WhisperAttention(embed_dim, num_heads)
        self.self_attn_layer_norm = nn.LayerNorm(embed_dim)
        self.encoder_attn = WhisperAttention(embed_dim, num_heads)
        self.encoder_attn_layer_norm = nn.LayerNorm(embed_dim)
        self.fc1 = nn.Linear(embed_dim, ffn_dim)
        self.fc2 = nn.Linear(ffn_dim, embed_dim)
        self.final_layer_norm = nn.LayerNorm(embed_dim)

    def forward(self, x: Tensor, encoder_out: Optional[Tensor] = None, cache: Optional[dict] = None) -> Tensor:
        own, cross = (None, None) if cache is None else (cache.setdefault('self', {}), cache.setdefault('cross', {}))
        x = x + self.self_attn(self.self_attn_layer_norm(x), causal=True, cache=own)
        if encoder_out is not None:
            x = x + self.encoder_attn(self.encoder_attn_layer_norm(x), encoder_out, cache=cross)
        return x + self.fc2(F.gelu(self.fc1(self.final_layer_norm(x))))


class WhisperEncoder(nn.Module):
    """(B, n_mels, frames) -> (B, frames / 2, embed_dim)"""

    def __init__(self, n_mels: int = 80, embed_dim: int = 512, num_heads: int = 8, num_layers: int = 6, ffn_dim: int = 2048,
                 max_source_positions: int = 1500):
        super().__init__()
        self.embed_dim = embed_dim
        self.conv1 = nn.Conv1d(n_mels, embed_dim, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(embed_dim, embed_dim, kernel_size=3, stride=2, padding=1)
        self.embed_positions = nn.Embedding(max_source_positions, embed_dim)
        self.embed_positions.weight = nn.Parameter(sinusoids(max_source_positions, embed_dim), requires_grad=False)
        self.layers = nn.ModuleList([WhisperEncoderLayer(embed_dim, num_heads, ffn_dim) for _ in range(num_layers)])
        self.layer_norm = nn.LayerNorm(embed_dim)

    def forward(self, mel: Tensor) -> Tensor:
        x = F.gelu(self.conv2(F.gelu(self.conv1(mel)))).transpose(1, 2)
        T, most = x.shape[1], self.embed_positions.weight.shape[0]
        if T > most:
            raise ValueError(f'the audio has {mel.shape[2]} frames; this model takes at most {2 * most} (30 seconds)')
        x = x + self.embed_positions.weight[:T]
        for layer in self.layers:
            x = layer(x)
        return self.layer_norm(x)


class WhisperDecoder(nn.Module):
    """Token ids (B, T) -> logits (B, T, vocab_size)"""

    def __init__(self, vocab_size: int = 51865, embed_dim: int = 512, num_heads: int = 8, num_layers: int = 6, ffn_dim: int = 2048,
                 max_target_positions: int = 448):
        super().__init__()
        self.vocab_size, self.embed_dim = vocab_size, embed_dim
        self.embed_tokens = nn.Embedding(vocab_size, embed_dim)
        self.embed_positions = nn.Embedding(max_target_positions, embed_dim)
        for e in (self.embed_tokens, self.embed_positions):
            nn.init.normal_(e.weight, std=0.02)
        self.layers = nn.ModuleList([WhisperDecoderLayer(embed_dim, num_heads, ffn_dim) for _ in range(num_layers)])
        self.layer_norm = nn.LayerNorm(embed_dim)

    def forward(self, tokens: Tensor, encoder_out: Optional[Tensor] = None, cache: Optional[list] = None) -> Tensor:
        """cache: an empty list on the first call; pass the same list with only the new tokens afterwards."""
        if tokens.ndim == 1:
            tokens = tokens.unsqueeze(0)
        if cache is not None and not cache:
            cache.extend({} for _ in self.layers)
        past = cache[0]['self']['k'].shape[2] if cache and cache[0] else 0
        end, most = past + tokens.shape[1], self.embed_positions.weight.shape[0]
        if end > most:
            raise ValueError(f'{end} tokens; this model takes at most {most}')
        x = self.embed_tokens(tokens) + self.embed_positions.weight[past:end]
        for i, layer in enumerate(self.layers):
            x = layer(x, encoder_out, None if cache is None else cache[i])
        return F.linear(self.layer_norm(x), self.embed_tokens.weight)


class Whisper(nn.Module):
    def __init__(self, n_mels: int = 80, vocab_size: int = 51865, embed_dim: int = 512, num_heads: int = 8, num_encoder_layers: int = 6,
                 num_decoder_layers: int = 6, ffn_dim: int = 2048, max_source_positions: int = 1500, max_target_positions: int = 448):
        super().__init__()
        self.encoder = WhisperEncoder(n_mels, embed_dim, num_heads, num_encoder_layers, ffn_dim, max_source_positions)
        self.decoder = WhisperDecoder(vocab_size, embed_dim, num_heads, num_decoder_layers, ffn_dim, max_target_positions)

    def forward(self, mel: Tensor, tokens: Tensor) -> Tensor:
        return self.decoder(tokens, self.encoder(mel))

    def generate(self, mel: Tensor, tokens: Tensor, max_new_tokens: int = 224, eos_token_id: Optional[int] = None) -> Tensor:
        """Greedy continuation of the prompt tokens (B, T); a finished row is filled with eos_token_id."""
        was, cache = self.training, []
        self.eval()
        try:
            with vp.no_grad():
                enc, out, new = self.encoder(mel), tokens, tokens
                done = [False] * tokens.shape[0]
                room = self.decoder.embed_positions.weight.shape[0] - tokens.shape[1]
                for _ in range(min(max_new_tokens, room)):
                    ids = self.decoder(new, enc, cache)[:, -1].argmax(-1).tolist()
                    ids = [eos_token_id if d else i for d, i in zip(done, ids)]
                    done = [d or i == eos_token_id for d, i in zip(done, ids)]
                    new = vp.tensor([[i] for i in ids])
                    out = vp.cat([out, new], dim=1)
                    if all(done):
                        break
            return out
        finally:
            self.train(was)

    @classmethod
    def tiny(cls, **kw) -> 'Whisper': return cls(embed_dim=384, num_heads=6, num_encoder_layers=4, num_decoder_layers=4, ffn_dim=1536, **kw)

    @classmethod
    def base(cls, **kw) -> 'Whisper': return cls(embed_dim=512, num_heads=8, num_encoder_layers=6, num_decoder_layers=6, ffn_dim=2048, **kw)

    @classmethod
    def small(cls, **kw) -> 'Whisper': return cls(embed_dim=768, num_heads=12, num_encoder_layers=12, num_decoder_layers=12, ffn_dim=3072, **kw)

    @classmethod
    def medium(cls, **kw) -> 'Whisper': return cls(embed_dim=1024, num_heads=16, num_encoder_layers=24, num_decoder_layers=24, ffn_dim=4096, **kw)

    @classmethod
    def large(cls, **kw) -> 'Whisper': return cls(embed_dim=1280, num_heads=20, num_encoder_layers=32, num_decoder_layers=32, ffn_dim=5120, **kw)


# The names this module used before it was built on vectorphile.nn
WhisperLinear, WhisperConv1d, WhisperLayerNorm, WhisperMHA = nn.Linear, nn.Conv1d, nn.LayerNorm, WhisperAttention

__all__ = [
    'WhisperLinear', 'WhisperConv1d', 'WhisperMHA', 'WhisperLayerNorm', 'WhisperAttention',
    'WhisperEncoderLayer', 'WhisperDecoderLayer', 'WhisperEncoder', 'WhisperDecoder', 'Whisper',
]
