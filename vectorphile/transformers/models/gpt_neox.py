"""GPT-NeoX (Black et al. 2022) with transformers' parameter names: Pythia, GPT-NeoX-20B and fine-tunes.

Fused query/key/value projection laid out per head, partial rotary embeddings and (by default) parallel attention and MLP.
"""
import vectorphile as vp
import vectorphile.nn as nn
import vectorphile.nn.functional as F

from ..cache_utils import as_cache
from ..configuration_utils import PretrainedConfig
from ..generation import GenerationMixin
from ..modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast, SequenceClassifierOutputWithPast, TokenClassifierOutput
from ..modeling_utils import PreTrainedModel
from ._common import RotaryEmbedding, act, apply_rotary_pos_emb, attend, causal_lm_loss, last_token_pool, padding_mask, \
    sequence_classification_loss


class GPTNeoXConfig(PretrainedConfig):
    model_type = 'gpt_neox'
    keys_to_ignore_at_inference = ['past_key_values']
    defaults = dict(vocab_size=50432, hidden_size=6144, num_hidden_layers=44, num_attention_heads=64, intermediate_size=24576,
                    hidden_act='gelu', rotary_pct=0.25, rotary_emb_base=10000, attention_dropout=0.0, hidden_dropout=0.0,
                    classifier_dropout=0.1, max_position_embeddings=2048, initializer_range=0.02, layer_norm_eps=1e-5, use_cache=True,
                    bos_token_id=0, eos_token_id=2, tie_word_embeddings=False, use_parallel_residual=True, rope_scaling=None,
                    attention_bias=True)

    def __init__(self, **kw):
        super().__init__(**kw)
        rp = getattr(self, 'rope_parameters', None)
        if isinstance(rp, dict):
            self.rotary_emb_base = rp.get('rope_theta', self.rotary_emb_base)
            self.rotary_pct = rp.get('partial_rotary_factor', self.rotary_pct)
        self.rope_theta = self.rotary_emb_base
        self.partial_rotary_factor = self.rotary_pct
        self.head_dim = self.hidden_size // self.num_attention_heads


class GPTNeoXAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.num_heads = config.num_attention_heads
        self.head_size = config.hidden_size // self.num_heads
        self.scaling = self.head_size ** -0.5
        self.query_key_value = nn.Linear(config.hidden_size, 3 * config.hidden_size, bias=config.attention_bias)
        self.dense = nn.Linear(config.hidden_size, config.hidden_size, bias=config.attention_bias)

    def forward(self, x, cos, sin, cache=None, mask=None, offset=0):
        B, T, E = x.shape
        qkv = self.query_key_value(x).reshape(B, T, self.num_heads, 3 * self.head_size).transpose(1, 2)
        hd = self.head_size
        q, k, v = qkv[..., :hd], qkv[..., hd:2 * hd], qkv[..., 2 * hd:]
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        if cache is not None:
            k, v = cache.update(k, v, self.layer_idx)
        p = self.config.attention_dropout if self.training else 0.0
        y = attend(q, k, v, True, offset, mask, None, p, self.scaling)
        return self.dense(y.transpose(1, 2).reshape(B, T, E))


class GPTNeoXMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dense_h_to_4h = nn.Linear(config.hidden_size, config.intermediate_size)
        self.dense_4h_to_h = nn.Linear(config.intermediate_size, config.hidden_size)
        self.act = act(config.hidden_act)

    def forward(self, x):
        return self.dense_4h_to_h(self.act(self.dense_h_to_4h(x)))


class GPTNeoXLayer(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.use_parallel_residual = config.use_parallel_residual
        self.input_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.post_attention_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.post_attention_dropout = nn.Dropout(config.hidden_dropout)
        self.post_mlp_dropout = nn.Dropout(config.hidden_dropout)
        self.attention = GPTNeoXAttention(config, layer_idx)
        self.mlp = GPTNeoXMLP(config)

    def forward(self, x, cos, sin, cache=None, mask=None, offset=0):
        a = self.post_attention_dropout(self.attention(self.input_layernorm(x), cos, sin, cache, mask, offset))
        if self.use_parallel_residual:
            return x + a + self.post_mlp_dropout(self.mlp(self.post_attention_layernorm(x)))
        h = a + x
        return self.post_mlp_dropout(self.mlp(self.post_attention_layernorm(h))) + h


class GPTNeoXPreTrainedModel(PreTrainedModel):
    config_class = GPTNeoXConfig
    base_model_prefix = 'gpt_neox'
    _no_split_modules = ['GPTNeoXLayer']
    _keys_to_ignore_on_load_unexpected = [r'attention\.(masked_)?bias$', r'rotary_emb\.inv_freq']


class GPTNeoXModel(GPTNeoXPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.embed_in = nn.Embedding(config.vocab_size, config.hidden_size)
        self.emb_dropout = nn.Dropout(config.hidden_dropout)
        self.layers = nn.ModuleList([GPTNeoXLayer(config, i) for i in range(config.num_hidden_layers)])
        self.final_layer_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.rotary_emb = RotaryEmbedding(config)
        self.post_init()

    def get_input_embeddings(self):
        return self.embed_in

    def set_input_embeddings(self, new):
        self.embed_in = new

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, inputs_embeds=None, past_key_values=None, use_cache=None,
                output_attentions=None, output_hidden_states=None, return_dict=None, cache_position=None, **kwargs):
        use_cache = use_cache if use_cache is not None else (self.config.use_cache and not self.training)
        cache = as_cache(past_key_values, use_cache)
        if inputs_embeds is None:
            inputs_embeds = self.embed_in(input_ids)
        B, T = inputs_embeds.shape[:2]
        past = cache.get_seq_length() if cache is not None else 0
        if position_ids is None:
            position_ids = vp.arange(past, past + T).unsqueeze(0)
        h = self.emb_dropout(inputs_embeds)
        cos, sin = self.rotary_emb(h, position_ids)
        mask = padding_mask(attention_mask, T, True)
        hs = [] if output_hidden_states else None
        for layer in self.layers:
            if hs is not None:
                hs.append(h)
            h = layer(h, cos, sin, cache, mask, past)
        h = self.final_layer_norm(h)
        if hs is not None:
            hs.append(h)
        return BaseModelOutputWithPast(last_hidden_state=h, past_key_values=cache if use_cache else None,
                                       hidden_states=tuple(hs) if hs is not None else None)


class GPTNeoXForCausalLM(GPTNeoXPreTrainedModel, GenerationMixin):
    _tied_weights_keys = ['embed_out.weight']

    def __init__(self, config):
        super().__init__(config)
        self.gpt_neox = GPTNeoXModel(config)
        self.embed_out = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def can_generate(self):
        return True

    def get_output_embeddings(self):
        return self.embed_out

    def set_output_embeddings(self, new):
        self.embed_out = new

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, inputs_embeds=None, past_key_values=None, labels=None,
                use_cache=None, output_attentions=None, output_hidden_states=None, return_dict=None, logits_to_keep=0, **kwargs):
        out = self.gpt_neox(input_ids, attention_mask=attention_mask, position_ids=position_ids, inputs_embeds=inputs_embeds,
                            past_key_values=past_key_values, use_cache=use_cache, output_hidden_states=output_hidden_states)
        h = out.last_hidden_state
        if logits_to_keep:
            h = h[:, -logits_to_keep:]
        logits = self.embed_out(h)
        loss = causal_lm_loss(logits, labels, num_items_in_batch=kwargs.get('num_items_in_batch')) if labels is not None else None
        return CausalLMOutputWithPast(loss=loss, logits=logits, past_key_values=out.past_key_values, hidden_states=out.hidden_states)


class GPTNeoXForSequenceClassification(GPTNeoXPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.gpt_neox = GPTNeoXModel(config)
        self.score = nn.Linear(config.hidden_size, self.num_labels, bias=False)
        self.post_init()

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, inputs_embeds=None, past_key_values=None, labels=None,
                use_cache=None, output_attentions=None, output_hidden_states=None, return_dict=None, **kwargs):
        out = self.gpt_neox(input_ids, attention_mask=attention_mask, position_ids=position_ids, inputs_embeds=inputs_embeds, use_cache=False,
                            past_key_values=past_key_values, output_hidden_states=output_hidden_states)
        logits = self.score(out.last_hidden_state)
        pooled = last_token_pool(self.config, logits, input_ids)
        loss = sequence_classification_loss(self.config, pooled, labels) if labels is not None else None
        return SequenceClassifierOutputWithPast(loss=loss, logits=pooled, hidden_states=out.hidden_states)


class GPTNeoXForTokenClassification(GPTNeoXPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.gpt_neox = GPTNeoXModel(config)
        self.dropout = nn.Dropout(config.classifier_dropout)
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)
        self.post_init()

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, inputs_embeds=None, labels=None, **kwargs):
        out = self.gpt_neox(input_ids, attention_mask=attention_mask, position_ids=position_ids, inputs_embeds=inputs_embeds, use_cache=False)
        logits = self.classifier(self.dropout(out.last_hidden_state))
        loss = F.cross_entropy(logits.reshape(-1, self.num_labels), labels.reshape(-1), ignore_index=-100) if labels is not None else None
        return TokenClassifierOutput(loss=loss, logits=logits)
