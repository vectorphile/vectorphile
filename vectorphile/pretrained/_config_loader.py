"""Load HuggingFace config.json and convert to vectorphile model kwargs."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict


def load_hf_config(model_dir: Path) -> dict:
    """Read config.json from a downloaded model directory."""
    cfg_path = model_dir / 'config.json'
    if not cfg_path.exists():
        return {}
    with open(cfg_path, encoding='utf-8') as f:
        return json.load(f)


def hf_config_to_vectorphile(hf_cfg: dict, model_class: str) -> dict:
    """Translate a HuggingFace config dict to vectorphile constructor kwargs.

    Only the keys that differ between HF naming and vectorphile naming are
    translated; unknown keys are ignored rather than passed through.
    """
    mc = model_class.upper()

    if mc == 'GPT2':
        return dict(
            vocab_size    = hf_cfg.get('vocab_size', 50257),
            embed_dim     = hf_cfg.get('n_embd', hf_cfg.get('hidden_size', 768)),
            num_heads     = hf_cfg.get('n_head', hf_cfg.get('num_attention_heads', 12)),
            num_layers    = hf_cfg.get('n_layer', hf_cfg.get('num_hidden_layers', 12)),
            max_seq_len   = hf_cfg.get('n_positions', hf_cfg.get('max_position_embeddings', 1024)),
            dropout       = hf_cfg.get('resid_pdrop', 0.1),
        )

    if mc == 'BERT':
        return dict(
            vocab_size    = hf_cfg.get('vocab_size', 30522),
            embed_dim     = hf_cfg.get('hidden_size', 768),
            num_heads     = hf_cfg.get('num_attention_heads', 12),
            num_layers    = hf_cfg.get('num_hidden_layers', 12),
            max_seq_len   = hf_cfg.get('max_position_embeddings', 512),
            dropout       = hf_cfg.get('hidden_dropout_prob', 0.1),
        )

    if mc == 'T5':
        ffp = hf_cfg.get('feed_forward_proj', 'relu')
        return dict(
            vocab_size          = hf_cfg.get('vocab_size', 32128),
            embed_dim           = hf_cfg.get('d_model', 512),
            num_heads           = hf_cfg.get('num_heads', 8),
            num_layers          = hf_cfg.get('num_layers', 6),
            num_decoder_layers  = hf_cfg.get('num_decoder_layers') or hf_cfg.get('num_layers', 6),
            ffn_dim             = hf_cfg.get('d_ff', 2048),
            d_kv                = hf_cfg.get('d_kv', 64),
            ffn                 = 'gated-gelu' if 'gated' in ffp else 'relu',
            tie_word_embeddings = hf_cfg.get('tie_word_embeddings', True),
            scale_decoder_outputs = hf_cfg.get('scale_decoder_outputs', hf_cfg.get('tie_word_embeddings', True)),
            num_buckets         = hf_cfg.get('relative_attention_num_buckets', 32),
            max_distance        = hf_cfg.get('relative_attention_max_distance', 128),
            eps                 = hf_cfg.get('layer_norm_epsilon', 1e-6),
            dropout             = hf_cfg.get('dropout_rate', 0.1),
        )

    if mc == 'LLAMA':
        return dict(
            vocab_size    = hf_cfg.get('vocab_size', 32000),
            embed_dim     = hf_cfg.get('hidden_size', 4096),
            num_q_heads   = hf_cfg.get('num_attention_heads', 32),
            num_kv_heads  = hf_cfg.get('num_key_value_heads',
                                        hf_cfg.get('num_attention_heads', 32)),
            num_layers    = hf_cfg.get('num_hidden_layers', 32),
            ffn_dim       = hf_cfg.get('intermediate_size', 11008),
            rope_base     = hf_cfg.get('rope_theta', 10000),
        )

    if mc == 'MISTRAL':
        return dict(
            vocab_size    = hf_cfg.get('vocab_size', 32000),
            embed_dim     = hf_cfg.get('hidden_size', 4096),
            num_q_heads   = hf_cfg.get('num_attention_heads', 32),
            num_kv_heads  = hf_cfg.get('num_key_value_heads', 8),
            num_layers    = hf_cfg.get('num_hidden_layers', 32),
            ffn_dim       = hf_cfg.get('intermediate_size', 14336),
            window_size   = hf_cfg.get('sliding_window', 4096),
        )

    if mc == 'VIT':
        labels = hf_cfg.get('id2label') or {}
        return dict(
            image_size     = hf_cfg.get('image_size', 224),
            patch_size     = hf_cfg.get('patch_size', 16),
            in_channels    = hf_cfg.get('num_channels', 3),
            embed_dim      = hf_cfg.get('hidden_size', 768),
            num_heads      = hf_cfg.get('num_attention_heads', 12),
            num_layers     = hf_cfg.get('num_hidden_layers', 12),
            mlp_dim        = hf_cfg.get('intermediate_size', 3072),
            num_classes    = len(labels) if labels else hf_cfg.get('num_labels', 1000),
            dropout        = hf_cfg.get('hidden_dropout_prob', 0.0),
            layer_norm_eps = hf_cfg.get('layer_norm_eps', 1e-12),
        )

    # Generic fallback
    return {}
