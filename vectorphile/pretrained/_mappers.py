"""Weight mappers — Hugging Face checkpoint names → vectorphile.nn.architectures names.

Each mapper renames keys with anchored regular expressions (first match wins; keys
that match nothing are ignored), converts values to tensors, transposes GPT-2's
Conv1D weights, and calls ``load_state_dict``. Both the classic HF key layout
(``vit.encoder.layer.N.attention.attention.query``) and the newer one
(``vit.layers.N.attention.q_proj``) are accepted.
"""
from __future__ import annotations
import re
from typing import Any, Dict, Iterable, List, Tuple

import vectorphile as vp
from vectorphile.core.tensor import Tensor
from vectorphile.nn.module import Module

Rule = Tuple[str, str]


def _to_tensor(v) -> Tensor:
    if isinstance(v, Tensor):
        return v.detach().float()
    if hasattr(v, 'shape') and hasattr(v, 'dtype') and not hasattr(v, '_data'):
        try:                                   # numpy / NDArray
            from vectorphile._core.ndarray import NDArray
            if isinstance(v, NDArray):
                return Tensor(v.astype('float32'))
        except Exception:
            pass
        return vp.tensor(v.tolist()).float()
    return vp.tensor(v).float()


def _report(name: str, mapped: int, total: int, missing: List[str]) -> None:
    pct = 100 * mapped / max(total, 1)
    msg = f'[pretrained] {name}: mapped {mapped}/{total} checkpoint tensors ({pct:.1f}%)'
    if missing:
        msg += f'; {len(missing)} model tensors not in the checkpoint: {missing[:6]}{" ..." if len(missing) > 6 else ""}'
    print(msg)


def apply_rules(model: Module, hf: Dict[str, Any], rules: Iterable[Rule], name: str,
                transpose: Iterable[str] = (), quiet: bool = False) -> Module:
    """Rename ``hf`` keys with ``rules`` and load them into ``model`` (strict=False)."""
    compiled = [(re.compile(p), r) for p, r in rules]
    tpat = [re.compile(p) for p in transpose]
    sd = {}
    for k, v in hf.items():
        for pat, rep in compiled:
            if pat.fullmatch(k):
                if rep is None:
                    break
                nk = pat.sub(rep, k)
                t = _to_tensor(v)
                if any(tp.fullmatch(nk) for tp in tpat) and t.ndim == 2:
                    t = t.transpose(0, 1).contiguous()
                sd[nk] = t
                break
    own = model.state_dict()
    shape_bad = [k for k in sd if k in own and tuple(own[k].shape) != tuple(sd[k].shape)]
    for k in shape_bad:
        if sd[k].numel() == own[k].numel():
            sd[k] = sd[k].reshape(tuple(own[k].shape))
        else:
            raise ValueError(f'{name}: {k} has shape {tuple(sd[k].shape)} in the checkpoint '
                             f'but {tuple(own[k].shape)} in the model')
    res = model.load_state_dict(sd, strict=False)
    missing = list(res['missing_keys'] if isinstance(res, dict) else getattr(res, 'missing_keys', []))
    if not quiet:
        _report(name, len(sd), len(hf), missing)
    return model


# ── GPT-2 ──────────────────────────────────────────────────────────────────────

_GPT2 = [
    (r'(?:transformer\.)?wte\.weight', 'token_emb.weight'),
    (r'(?:transformer\.)?wpe\.weight', 'pos_emb.weight'),
    (r'(?:transformer\.)?h\.(\d+)\.ln_1\.(weight|bias)', r'blocks.\1.ln1.\2'),
    (r'(?:transformer\.)?h\.(\d+)\.ln_2\.(weight|bias)', r'blocks.\1.ln2.\2'),
    (r'(?:transformer\.)?h\.(\d+)\.attn\.c_attn\.(weight|bias)', r'blocks.\1.c_attn.\2'),
    (r'(?:transformer\.)?h\.(\d+)\.attn\.c_proj\.(weight|bias)', r'blocks.\1.c_proj.\2'),
    (r'(?:transformer\.)?h\.(\d+)\.mlp\.c_fc\.(weight|bias)', r'blocks.\1.ffn.fc1.\2'),
    (r'(?:transformer\.)?h\.(\d+)\.mlp\.c_proj\.(weight|bias)', r'blocks.\1.ffn.fc2.\2'),
    (r'(?:transformer\.)?ln_f\.(weight|bias)', r'ln_f.\1'),
    (r'lm_head\.weight', 'lm_head.weight'),
]


def map_gpt2_weights(model: Module, hf: Dict[str, Any]) -> Module:
    return apply_rules(model, hf, _GPT2, 'GPT-2', transpose=[r'blocks\.\d+\.(c_attn|c_proj|ffn\.fc1|ffn\.fc2)\.weight'])


# ── BERT family ────────────────────────────────────────────────────────────────

_P = r'(?:bert\.|roberta\.|electra\.)?'
_BERT = [
    (_P + r'embeddings\.word_embeddings\.weight', 'embeddings.word_emb.weight'),
    (_P + r'embeddings\.position_embeddings\.weight', 'embeddings.pos_emb.weight'),
    (_P + r'embeddings\.token_type_embeddings\.weight', 'embeddings.seg_emb.weight'),
    (_P + r'embeddings\.LayerNorm\.(weight|bias)', r'embeddings.ln.\1'),
    (_P + r'encoder\.layer\.(\d+)\.attention\.self\.(query|key|value)\.(weight|bias)', r'encoder.layers.\1.attn.\2.\3'),
    (_P + r'encoder\.layer\.(\d+)\.attention\.output\.dense\.(weight|bias)', r'encoder.layers.\1.attn_out.\2'),
    (_P + r'encoder\.layer\.(\d+)\.attention\.output\.LayerNorm\.(weight|bias)', r'encoder.layers.\1.ln1.\2'),
    (_P + r'encoder\.layer\.(\d+)\.intermediate\.dense\.(weight|bias)', r'encoder.layers.\1.ffn.fc1.\2'),
    (_P + r'encoder\.layer\.(\d+)\.output\.dense\.(weight|bias)', r'encoder.layers.\1.ffn.fc2.\2'),
    (_P + r'encoder\.layer\.(\d+)\.output\.LayerNorm\.(weight|bias)', r'encoder.layers.\1.ln2.\2'),
    (_P + r'pooler\.dense\.(weight|bias)', r'pooler.\1'),
]


def map_bert_weights(model: Module, hf: Dict[str, Any]) -> Module:
    return apply_rules(model, hf, _BERT, 'BERT')


def map_roberta_weights(model: Module, hf: Dict[str, Any]) -> Module:
    """RoBERTa weights in the BERT layout. Note: RoBERTa numbers positions from
    padding_idx + 1; vectorphile.transformers.RobertaModel handles that exactly."""
    return apply_rules(model, hf, _BERT, 'RoBERTa')


_DISTIL = [
    (r'(?:distilbert\.)?embeddings\.word_embeddings\.weight', 'embeddings.word_emb.weight'),
    (r'(?:distilbert\.)?embeddings\.position_embeddings\.weight', 'embeddings.pos_emb.weight'),
    (r'(?:distilbert\.)?embeddings\.LayerNorm\.(weight|bias)', r'embeddings.ln.\1'),
    (r'(?:distilbert\.)?transformer\.layer\.(\d+)\.attention\.q_lin\.(weight|bias)', r'encoder.layers.\1.attn.query.\2'),
    (r'(?:distilbert\.)?transformer\.layer\.(\d+)\.attention\.k_lin\.(weight|bias)', r'encoder.layers.\1.attn.key.\2'),
    (r'(?:distilbert\.)?transformer\.layer\.(\d+)\.attention\.v_lin\.(weight|bias)', r'encoder.layers.\1.attn.value.\2'),
    (r'(?:distilbert\.)?transformer\.layer\.(\d+)\.attention\.out_lin\.(weight|bias)', r'encoder.layers.\1.attn_out.\2'),
    (r'(?:distilbert\.)?transformer\.layer\.(\d+)\.sa_layer_norm\.(weight|bias)', r'encoder.layers.\1.ln1.\2'),
    (r'(?:distilbert\.)?transformer\.layer\.(\d+)\.ffn\.lin1\.(weight|bias)', r'encoder.layers.\1.ffn.fc1.\2'),
    (r'(?:distilbert\.)?transformer\.layer\.(\d+)\.ffn\.lin2\.(weight|bias)', r'encoder.layers.\1.ffn.fc2.\2'),
    (r'(?:distilbert\.)?transformer\.layer\.(\d+)\.output_layer_norm\.(weight|bias)', r'encoder.layers.\1.ln2.\2'),
]


def map_distilbert_weights(model: Module, hf: Dict[str, Any]) -> Module:
    """DistilBERT into the BERT layout; it has no token types, so seg_emb is zeroed."""
    model = apply_rules(model, hf, _DISTIL, 'DistilBERT')
    seg = getattr(getattr(model, 'embeddings', None), 'seg_emb', None)
    if seg is not None:
        with vp.no_grad():
            seg.weight.zero_()
    return model


# ── T5 ─────────────────────────────────────────────────────────────────────────

_T5 = [
    (r'shared\.weight', 'shared_emb.weight'),
    (r'(?:encoder|decoder)\.embed_tokens\.weight', None),
    (r'encoder\.block\.0\.layer\.0\.SelfAttention\.relative_attention_bias\.weight', 'pos_bias_enc.emb'),
    (r'decoder\.block\.0\.layer\.0\.SelfAttention\.relative_attention_bias\.weight', 'pos_bias_dec.emb'),
    (r'encoder\.block\.(\d+)\.layer\.0\.SelfAttention\.([qkvo])\.weight', r'enc_blocks.\1.sa_\2.weight'),
    (r'encoder\.block\.(\d+)\.layer\.0\.layer_norm\.weight', r'enc_blocks.\1.ln1.weight'),
    (r'encoder\.block\.(\d+)\.layer\.1\.DenseReluDense\.(wi|wi_0|wi_1|wo)\.weight', r'enc_blocks.\1.ffn.\2.weight'),
    (r'encoder\.block\.(\d+)\.layer\.1\.layer_norm\.weight', r'enc_blocks.\1.ln2.weight'),
    (r'encoder\.final_layer_norm\.weight', 'enc_ln.weight'),
    (r'decoder\.block\.(\d+)\.layer\.0\.SelfAttention\.([qkvo])\.weight', r'dec_blocks.\1.sa_\2.weight'),
    (r'decoder\.block\.(\d+)\.layer\.0\.layer_norm\.weight', r'dec_blocks.\1.ln1.weight'),
    (r'decoder\.block\.(\d+)\.layer\.1\.EncDecAttention\.([qkvo])\.weight', r'dec_blocks.\1.ca_\2.weight'),
    (r'decoder\.block\.(\d+)\.layer\.1\.layer_norm\.weight', r'dec_blocks.\1.ln_cross.weight'),
    (r'decoder\.block\.(\d+)\.layer\.2\.DenseReluDense\.(wi|wi_0|wi_1|wo)\.weight', r'dec_blocks.\1.ffn.\2.weight'),
    (r'decoder\.block\.(\d+)\.layer\.2\.layer_norm\.weight', r'dec_blocks.\1.ln2.weight'),
    (r'decoder\.final_layer_norm\.weight', 'dec_ln.weight'),
    (r'lm_head\.weight', 'lm_head.weight'),
]


def map_t5_weights(model: Module, hf: Dict[str, Any]) -> Module:
    if getattr(model, 'tie_word_embeddings', False):
        hf = {k: v for k, v in hf.items() if k != 'lm_head.weight'}
    return apply_rules(model, hf, _T5, 'T5')


# ── LLaMA / Mistral / Qwen2-style decoders ─────────────────────────────────────

_LLAMA = [
    (r'(?:model\.)?embed_tokens\.weight', 'token_emb.weight'),
    (r'(?:model\.)?norm\.weight', 'norm.weight'),
    (r'lm_head\.weight', 'lm_head.weight'),
    (r'(?:model\.)?layers\.(\d+)\.input_layernorm\.weight', r'blocks.\1.ln1.weight'),
    (r'(?:model\.)?layers\.(\d+)\.post_attention_layernorm\.weight', r'blocks.\1.ln2.weight'),
    (r'(?:model\.)?layers\.(\d+)\.self_attn\.q_proj\.(weight|bias)', r'blocks.\1.attn.w_q.\2'),
    (r'(?:model\.)?layers\.(\d+)\.self_attn\.k_proj\.(weight|bias)', r'blocks.\1.attn.w_k.\2'),
    (r'(?:model\.)?layers\.(\d+)\.self_attn\.v_proj\.(weight|bias)', r'blocks.\1.attn.w_v.\2'),
    (r'(?:model\.)?layers\.(\d+)\.self_attn\.o_proj\.(weight|bias)', r'blocks.\1.attn.w_o.\2'),
    (r'(?:model\.)?layers\.(\d+)\.mlp\.gate_proj\.weight', r'blocks.\1.ffn.w1.weight'),
    (r'(?:model\.)?layers\.(\d+)\.mlp\.up_proj\.weight', r'blocks.\1.ffn.w3.weight'),
    (r'(?:model\.)?layers\.(\d+)\.mlp\.down_proj\.weight', r'blocks.\1.ffn.w2.weight'),
]


def map_llama_weights(model: Module, hf: Dict[str, Any]) -> Module:
    if 'lm_head.weight' not in hf:                       # tied embeddings
        hf = {**hf, 'lm_head.weight': hf.get('model.embed_tokens.weight', hf.get('embed_tokens.weight'))}
    return apply_rules(model, hf, _LLAMA, type(model).__name__)


def map_mistral_weights(model: Module, hf: Dict[str, Any]) -> Module:
    return map_llama_weights(model, hf)


# ── ViT ────────────────────────────────────────────────────────────────────────

_L = r'vit\.(?:encoder\.layer|layers)\.(\d+)\.'
_VIT = [
    (r'vit\.embeddings\.cls_token', 'cls_token'),
    (r'vit\.embeddings\.position_embeddings', 'pos_embed'),
    (r'vit\.embeddings\.patch_embeddings\.projection\.(weight|bias)', r'patch_embed.proj.\1'),
    (_L + r'layernorm_before\.(weight|bias)', r'blocks.\1.norm1.\2'),
    (_L + r'layernorm_after\.(weight|bias)', r'blocks.\1.norm2.\2'),
    (_L + r'attention\.(?:attention\.query|q_proj)\.(weight|bias)', r'blocks.\1.attn.query.\2'),
    (_L + r'attention\.(?:attention\.key|k_proj)\.(weight|bias)', r'blocks.\1.attn.key.\2'),
    (_L + r'attention\.(?:attention\.value|v_proj)\.(weight|bias)', r'blocks.\1.attn.value.\2'),
    (_L + r'attention\.(?:output\.dense|o_proj)\.(weight|bias)', r'blocks.\1.attn.out.\2'),
    (_L + r'(?:intermediate\.dense|mlp\.fc1)\.(weight|bias)', r'blocks.\1.mlp.fc1.\2'),
    (_L + r'(?:output\.dense|mlp\.fc2)\.(weight|bias)', r'blocks.\1.mlp.fc2.\2'),
    (r'vit\.layernorm\.(weight|bias)', r'norm.\1'),
    (r'classifier\.(weight|bias)', r'head.\1'),
]


def map_vit_weights(model: Module, hf: Dict[str, Any]) -> Module:
    return apply_rules(model, hf, _VIT, 'ViT')


# ── Dispatcher ─────────────────────────────────────────────────────────────────

_MAPPER_FNS = {
    'map_gpt2_weights':       map_gpt2_weights,
    'map_bert_weights':       map_bert_weights,
    'map_distilbert_weights': map_distilbert_weights,
    'map_roberta_weights':    map_roberta_weights,
    'map_t5_weights':         map_t5_weights,
    'map_llama_weights':      map_llama_weights,
    'map_mistral_weights':    map_mistral_weights,
    'map_vit_weights':        map_vit_weights,
}


def get_mapper(name: str):
    fn = _MAPPER_FNS.get(name)
    if fn is None:
        raise ValueError(f'Unknown weight mapper: {name!r}. Available: {list(_MAPPER_FNS)}')
    return fn
