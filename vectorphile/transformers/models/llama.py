"""Llama-style decoders with transformers' parameter names: Llama 1-3 (SmolLM, TinyLlama), Mistral and Qwen2 / Qwen2.5.

Pre-norm blocks with RMSNorm, rotary position embeddings, grouped-query attention and a SwiGLU MLP (Touvron et al. 2023);
Mistral adds a sliding attention window, Qwen2 biases on the query/key/value projections.
"""
import vectorphile as vp
import vectorphile.nn as nn
import vectorphile.nn.functional as F

from ..cache_utils import as_cache
from ..configuration_utils import PretrainedConfig
from ..generation import GenerationMixin
from ..modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast, SequenceClassifierOutputWithPast, TokenClassifierOutput
from ..modeling_utils import PreTrainedModel
from ._common import RMSNorm, RotaryEmbedding, act, apply_rotary_pos_emb, attend, causal_lm_loss, last_token_pool, padding_mask, \
    sequence_classification_loss


class LlamaConfig(PretrainedConfig):
    model_type = 'llama'
    keys_to_ignore_at_inference = ['past_key_values']
    defaults = dict(vocab_size=32000, hidden_size=4096, intermediate_size=11008, num_hidden_layers=32, num_attention_heads=32,
                    num_key_value_heads=None, hidden_act='silu', max_position_embeddings=2048, initializer_range=0.02, rms_norm_eps=1e-6,
                    pad_token_id=None, bos_token_id=1, eos_token_id=2, pretraining_tp=1, tie_word_embeddings=False, rope_theta=10000.0,
                    rope_scaling=None, attention_bias=False, attention_dropout=0.0, mlp_bias=False, head_dim=None)

    def __init__(self, **kw):
        super().__init__(**kw)
        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_attention_heads
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        rp = getattr(self, 'rope_parameters', None)
        if isinstance(rp, dict):   # transformers 5 keeps rope_theta and rope_type in rope_parameters
            if 'rope_theta' in rp:
                self.rope_theta = rp['rope_theta']
            if rp.get('rope_type', 'default') != 'default' and not self.rope_scaling:
                self.rope_scaling = rp

    def sliding_window_for(self, layer_idx):
        return None


class MistralConfig(LlamaConfig):
    model_type = 'mistral'
    defaults = {**LlamaConfig.defaults, 'intermediate_size': 14336, 'num_key_value_heads': 8, 'max_position_embeddings': 4096 * 32,
                'sliding_window': 4096}

    def sliding_window_for(self, layer_idx):
        return self.sliding_window


class Qwen2Config(LlamaConfig):
    model_type = 'qwen2'
    defaults = {**LlamaConfig.defaults, 'vocab_size': 151936, 'intermediate_size': 22016, 'max_position_embeddings': 32768,
                'bos_token_id': None, 'eos_token_id': None, 'use_sliding_window': False, 'sliding_window': 4096, 'max_window_layers': 28,
                'attention_bias': True, 'layer_types': None}

    def sliding_window_for(self, layer_idx):
        lt = getattr(self, 'layer_types', None)
        if lt:
            return self.sliding_window if lt[layer_idx] == 'sliding_attention' else None
        if self.use_sliding_window and self.sliding_window and layer_idx >= self.max_window_layers:
            return self.sliding_window
        return None


class LlamaAttention(nn.Module):
    qkv_bias = None   # None: config.attention_bias

    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.num_heads = config.num_attention_heads
        self.num_kv = config.num_key_value_heads
        self.scaling = self.head_dim ** -0.5
        b = config.attention_bias if self.qkv_bias is None else self.qkv_bias
        H = config.hidden_size
        self.q_proj = nn.Linear(H, self.num_heads * self.head_dim, bias=b)
        self.k_proj = nn.Linear(H, self.num_kv * self.head_dim, bias=b)
        self.v_proj = nn.Linear(H, self.num_kv * self.head_dim, bias=b)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, H, bias=config.attention_bias if self.qkv_bias is None else False)
        w = config.sliding_window_for(layer_idx)
        self.window = None if not w else int(w) - 1   # transformers keeps keys with i - j < window; the kernel keeps i - j <= window

    def forward(self, x, cos, sin, cache=None, mask=None, offset=0):
        B, T, _ = x.shape
        q = self.q_proj(x).reshape(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).reshape(B, T, self.num_kv, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).reshape(B, T, self.num_kv, self.head_dim).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        if cache is not None:
            k, v = cache.update(k, v, self.layer_idx)
        p = self.config.attention_dropout if self.training else 0.0
        y = attend(q, k, v, True, offset, mask, self.window, p, self.scaling)
        return self.o_proj(y.transpose(1, 2).reshape(B, T, self.num_heads * self.head_dim))


class Qwen2Attention(LlamaAttention):
    qkv_bias = True


class LlamaMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        H, I, b = config.hidden_size, config.intermediate_size, getattr(config, 'mlp_bias', False)
        self.gate_proj = nn.Linear(H, I, bias=b)
        self.up_proj = nn.Linear(H, I, bias=b)
        self.down_proj = nn.Linear(I, H, bias=b)
        self.act_fn = act(config.hidden_act)

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class LlamaDecoderLayer(nn.Module):
    attention_class = LlamaAttention

    def __init__(self, config, layer_idx):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = self.attention_class(config, layer_idx)
        self.mlp = LlamaMLP(config)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, x, cos, sin, cache=None, mask=None, offset=0):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, cache, mask, offset)
        return x + self.mlp(self.post_attention_layernorm(x))


class Qwen2DecoderLayer(LlamaDecoderLayer):
    attention_class = Qwen2Attention


class LlamaPreTrainedModel(PreTrainedModel):
    config_class = LlamaConfig
    base_model_prefix = 'model'
    _no_split_modules = ['LlamaDecoderLayer']
    _keys_to_ignore_on_load_unexpected = [r'rotary_emb\.inv_freq']


class LlamaModel(LlamaPreTrainedModel):
    layer_class = LlamaDecoderLayer

    def __init__(self, config):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, padding_idx=self.padding_idx)
        self.layers = nn.ModuleList([self.layer_class(config, i) for i in range(config.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = RotaryEmbedding(config)
        self.post_init()

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, new):
        self.embed_tokens = new

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None, inputs_embeds=None, use_cache=None,
                output_attentions=None, output_hidden_states=None, return_dict=None, cache_position=None, **kwargs):
        use_cache = use_cache if use_cache is not None else (self.config.use_cache and not self.training)
        cache = as_cache(past_key_values, use_cache)
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        B, T = inputs_embeds.shape[:2]
        past = cache.get_seq_length() if cache is not None else 0
        if position_ids is None:
            position_ids = vp.arange(past, past + T).unsqueeze(0)
        h = inputs_embeds
        cos, sin = self.rotary_emb(h, position_ids)
        mask = padding_mask(attention_mask, T, True)
        hs = [] if output_hidden_states else None
        for layer in self.layers:
            if hs is not None:
                hs.append(h)
            h = layer(h, cos, sin, cache, mask, past)
        h = self.norm(h)
        if hs is not None:
            hs.append(h)
        return BaseModelOutputWithPast(last_hidden_state=h, past_key_values=cache if use_cache else None,
                                       hidden_states=tuple(hs) if hs is not None else None)


class LlamaForCausalLM(LlamaPreTrainedModel, GenerationMixin):
    _tied_weights_keys = ['lm_head.weight']
    base_class = LlamaModel

    def __init__(self, config):
        super().__init__(config)
        self.model = self.base_class(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def can_generate(self):
        return True

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new):
        self.lm_head = new

    def get_decoder(self):
        return self.model

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None, inputs_embeds=None, labels=None,
                use_cache=None, output_attentions=None, output_hidden_states=None, return_dict=None, cache_position=None, logits_to_keep=0,
                **kwargs):
        out = self.model(input_ids, attention_mask=attention_mask, position_ids=position_ids, past_key_values=past_key_values,
                         inputs_embeds=inputs_embeds, use_cache=use_cache, output_hidden_states=output_hidden_states)
        h = out.last_hidden_state
        if logits_to_keep:
            h = h[:, -logits_to_keep:]
        logits = self.lm_head(h)
        loss = causal_lm_loss(logits, labels, num_items_in_batch=kwargs.get('num_items_in_batch')) if labels is not None else None
        return CausalLMOutputWithPast(loss=loss, logits=logits, past_key_values=out.past_key_values, hidden_states=out.hidden_states)


class LlamaForSequenceClassification(LlamaPreTrainedModel):
    base_class = LlamaModel

    def __init__(self, config):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.model = self.base_class(config)
        self.score = nn.Linear(config.hidden_size, self.num_labels, bias=False)
        self.post_init()

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None, inputs_embeds=None, labels=None,
                use_cache=None, output_attentions=None, output_hidden_states=None, return_dict=None, **kwargs):
        out = self.model(input_ids, attention_mask=attention_mask, position_ids=position_ids, inputs_embeds=inputs_embeds, use_cache=False,
                         past_key_values=past_key_values, output_hidden_states=output_hidden_states)
        logits = self.score(out.last_hidden_state)
        pooled = last_token_pool(self.config, logits, input_ids)
        loss = sequence_classification_loss(self.config, pooled, labels) if labels is not None else None
        return SequenceClassifierOutputWithPast(loss=loss, logits=pooled, hidden_states=out.hidden_states)


class LlamaForTokenClassification(LlamaPreTrainedModel):
    base_class = LlamaModel

    def __init__(self, config):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.model = self.base_class(config)
        p = config.classifier_dropout if config.classifier_dropout is not None else getattr(config, 'hidden_dropout', None) or 0.1
        self.dropout = nn.Dropout(p)
        self.score = nn.Linear(config.hidden_size, config.num_labels)
        self.post_init()

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, inputs_embeds=None, labels=None, **kwargs):
        out = self.model(input_ids, attention_mask=attention_mask, position_ids=position_ids, inputs_embeds=inputs_embeds, use_cache=False)
        logits = self.score(self.dropout(out.last_hidden_state))
        loss = F.cross_entropy(logits.reshape(-1, self.num_labels), labels.reshape(-1), ignore_index=-100) if labels is not None else None
        return TokenClassifierOutput(loss=loss, logits=logits)


def _family(prefix, cfg, layer):
    """The Model / ForCausalLM / ForSequenceClassification / ForTokenClassification classes of a Llama variant."""
    pre = type(f'{prefix}PreTrainedModel', (LlamaPreTrainedModel,), {'config_class': cfg, '_no_split_modules': [f'{prefix}DecoderLayer']})
    model = type(f'{prefix}Model', (pre, LlamaModel), {'layer_class': layer})
    out = {'PreTrainedModel': pre, 'Model': model}
    for suffix, base in (('ForCausalLM', LlamaForCausalLM), ('ForSequenceClassification', LlamaForSequenceClassification),
                         ('ForTokenClassification', LlamaForTokenClassification)):
        out[suffix] = type(f'{prefix}{suffix}', (pre, base), {'base_class': model})
    return out


_m = _family('Mistral', MistralConfig, LlamaDecoderLayer)
MistralPreTrainedModel, MistralModel, MistralForCausalLM = _m['PreTrainedModel'], _m['Model'], _m['ForCausalLM']
MistralForSequenceClassification, MistralForTokenClassification = _m['ForSequenceClassification'], _m['ForTokenClassification']
_q = _family('Qwen2', Qwen2Config, Qwen2DecoderLayer)
Qwen2PreTrainedModel, Qwen2Model, Qwen2ForCausalLM = _q['PreTrainedModel'], _q['Model'], _q['ForCausalLM']
Qwen2ForSequenceClassification, Qwen2ForTokenClassification = _q['ForSequenceClassification'], _q['ForTokenClassification']
