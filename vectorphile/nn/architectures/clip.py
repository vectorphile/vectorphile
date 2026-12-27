"""CLIP — Contrastive Language-Image Pre-training (Radford et al. 2021, OpenAI).

  - Image encoder: ViT (patches + [CLS] + positions, pre-LayerNorm) -> projection
  - Text encoder: causal transformer, features taken at the end-of-text token -> projection
  - Loss: symmetric cross-entropy over the scaled cosine similarities of the batch
All computed with vectorphile tensor operations (quick-GELU as in the released models).
"""
from __future__ import annotations

import math

import vectorphile as vp
import vectorphile.nn as nn
import vectorphile.nn.functional as F
from vectorphile.core.tensor import Tensor
from vectorphile.nn.module import Module
from vectorphile.nn.architectures.attention import _attend, _heads, _merge


def _quick_gelu(x: Tensor) -> Tensor:
    return x * F.sigmoid(1.702 * x)


class CLIPLinear(nn.Linear):
    def __init__(self, in_f, out_f, bias=True):
        super().__init__(in_f, out_f, bias=bias)
        self.in_f, self.out_f = in_f, out_f


class CLIPLayerNorm(nn.LayerNorm):
    def __init__(self, dim, eps=1e-5):
        super().__init__(dim, eps=eps)


class CLIPAttention(Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.embed_dim, self.num_heads = embed_dim, num_heads
        self.head_dim = embed_dim // num_heads
        self.q = CLIPLinear(embed_dim, embed_dim)
        self.k = CLIPLinear(embed_dim, embed_dim)
        self.v = CLIPLinear(embed_dim, embed_dim)
        self.out = CLIPLinear(embed_dim, embed_dim)

    def forward(self, x: Tensor, causal: bool = False, mask=None) -> Tensor:
        q, k, v = (_heads(m(x), self.num_heads) for m in (self.q, self.k, self.v))
        o, _ = _attend(q, k, v, mask, causal=causal and x.shape[1] > 1)
        return self.out(_merge(o))


class CLIPEncoderLayer(Module):
    def __init__(self, embed_dim, num_heads, ffn_dim):
        super().__init__()
        self.ln1 = CLIPLayerNorm(embed_dim)
        self.attn = CLIPAttention(embed_dim, num_heads)
        self.ln2 = CLIPLayerNorm(embed_dim)
        self.fc1 = CLIPLinear(embed_dim, ffn_dim)
        self.fc2 = CLIPLinear(ffn_dim, embed_dim)

    def forward(self, x: Tensor, causal: bool = False, mask=None) -> Tensor:
        x = x + self.attn(self.ln1(x), causal=causal, mask=mask)
        return x + self.fc2(_quick_gelu(self.fc1(self.ln2(x))))


class CLIPTextEncoder(Module):
    """CLIP text transformer: (B, T) token ids -> (B, proj_dim). Features are read at the end-of-text token,
    which is the position of the largest id in each row (as in OpenAI's tokenizer), or at eos_token_id."""

    def __init__(self, vocab_size: int = 49408, context_length: int = 77, embed_dim: int = 512,
                 num_heads: int = 8, num_layers: int = 12, ffn_dim: int = 2048, proj_dim: int = 512,
                 eos_token_id=None):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, embed_dim)
        self.pos_emb = nn.Parameter(vp.randn(context_length, embed_dim) * 0.01)
        self.layers = nn.ModuleList([CLIPEncoderLayer(embed_dim, num_heads, ffn_dim) for _ in range(num_layers)])
        self.ln_final = CLIPLayerNorm(embed_dim)
        self.proj = CLIPLinear(embed_dim, proj_dim, bias=False)
        self.vocab_size, self.embed_dim, self.context_length = vocab_size, embed_dim, context_length
        self.eos_token_id = eos_token_id

    def forward(self, tokens) -> Tensor:
        ids = tokens if isinstance(tokens, Tensor) else vp.tensor(tokens)
        ids = ids.long()
        if ids.dim() == 1:
            ids = ids.unsqueeze(0)
        B, T = ids.shape
        x = self.token_emb(ids) + self.pos_emb[:T]
        for layer in self.layers:
            x = layer(x, causal=True)
        x = self.ln_final(x)
        if self.eos_token_id is None:
            pos = ids.argmax(dim=-1)
        else:
            pos = (ids == self.eos_token_id).long().argmax(dim=-1)
        return self.proj(x[vp.arange(B), pos])


class CLIPVisionEncoder(Module):
    """CLIP ViT image encoder: (B, C, H, W) -> (B, proj_dim)."""

    def __init__(self, image_size: int = 224, patch_size: int = 32, embed_dim: int = 768, num_heads: int = 12,
                 num_layers: int = 12, ffn_dim: int = 3072, proj_dim: int = 512, in_channels: int = 3):
        super().__init__()
        self.patch_size, self.embed_dim = patch_size, embed_dim
        self.n_patches = (image_size // patch_size) ** 2
        self.patch_proj = nn.Conv2d(in_channels, embed_dim, patch_size, stride=patch_size, bias=False)
        self.cls_token = nn.Parameter(vp.randn(1, 1, embed_dim) * embed_dim ** -0.5)
        self.pos_emb = nn.Parameter(vp.randn(self.n_patches + 1, embed_dim) * embed_dim ** -0.5)
        self.pre_ln = CLIPLayerNorm(embed_dim)
        self.layers = nn.ModuleList([CLIPEncoderLayer(embed_dim, num_heads, ffn_dim) for _ in range(num_layers)])
        self.ln = CLIPLayerNorm(embed_dim)
        self.proj = CLIPLinear(embed_dim, proj_dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        p = self.patch_proj(x)
        B, D = p.shape[0], p.shape[1]
        p = p.reshape(B, D, -1).transpose(1, 2)
        h = vp.cat([self.cls_token.expand(B, 1, D), p], dim=1) + self.pos_emb
        h = self.pre_ln(h)
        for layer in self.layers:
            h = layer(h)
        return self.proj(self.ln(h[:, 0]))


class CLIP(Module):
    """CLIP: joint image-text embedding trained with a contrastive loss.

    forward(images, tokens) -> (loss, image_features, text_features), features L2-normalised."""

    def __init__(self, vocab_size: int = 49408, context_length: int = 77, image_size: int = 224, patch_size: int = 32,
                 embed_dim: int = 512, proj_dim: int = 512, text_num_heads: int = 8, text_num_layers: int = 12,
                 vision_embed_dim: int = 768, vision_num_heads: int = 12, vision_num_layers: int = 12):
        super().__init__()
        self.text_encoder = CLIPTextEncoder(vocab_size, context_length, embed_dim, text_num_heads, text_num_layers,
                                            embed_dim * 4, proj_dim)
        self.vision_encoder = CLIPVisionEncoder(image_size, patch_size, vision_embed_dim, vision_num_heads,
                                                vision_num_layers, vision_embed_dim * 4, proj_dim)
        self.logit_scale = nn.Parameter(vp.tensor([math.log(1 / 0.07)]))

    def encode_text(self, tokens) -> Tensor:
        return self._normalize(self.text_encoder(tokens))

    def encode_image(self, images: Tensor) -> Tensor:
        return self._normalize(self.vision_encoder(images))

    def _normalize(self, x: Tensor) -> Tensor:
        return x / (x.norm(dim=-1, keepdim=True) + 1e-8)

    def logits(self, img_feat: Tensor, txt_feat: Tensor) -> Tensor:
        """Image-to-text similarity logits (B_img, B_txt), scaled by exp(logit_scale) capped at 100."""
        return (img_feat @ txt_feat.transpose(0, 1)) * self.logit_scale.exp().clamp(max=100.0)

    def forward(self, images: Tensor, tokens):
        img = self.encode_image(images)
        txt = self.encode_text(tokens)
        lg = self.logits(img, txt)
        target = vp.arange(lg.shape[0])
        loss = (F.cross_entropy(lg, target) + F.cross_entropy(lg.transpose(0, 1), target)) / 2
        return loss.reshape(1), img, txt

    @classmethod
    def clip_vit_b_32(cls) -> 'CLIP':
        return cls(embed_dim=512, proj_dim=512, vision_embed_dim=768, vision_num_heads=12, vision_num_layers=12,
                   patch_size=32)

    @classmethod
    def clip_vit_l_14(cls) -> 'CLIP':
        return cls(embed_dim=768, proj_dim=768, vision_embed_dim=1024, vision_num_heads=16, vision_num_layers=24,
                   patch_size=14)


__all__ = ['CLIPLinear', 'CLIPLayerNorm', 'CLIPAttention', 'CLIPEncoderLayer',
           'CLIPTextEncoder', 'CLIPVisionEncoder', 'CLIP']
