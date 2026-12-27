"""GPT-2 (Radford et al. 2019) with transformers' parameter names: gpt2, distilgpt2, gpt2-medium/large/xl and their fine-tunes."""
import math

import vectorphile as vp
import vectorphile.nn as nn

from ..cache_utils import as_cache
from ..configuration_utils import PretrainedConfig
from ..generation import GenerationMixin
from ..modeling_outputs import (BaseModelOutputWithPastAndCrossAttentions, CausalLMOutputWithCrossAttentions,
                                SequenceClassifierOutputWithPast, TokenClassifierOutput)
from ..modeling_utils import PreTrainedModel
from ._common import Conv1D, act, attend, causal_lm_loss, last_token_pool, padding_mask, sequence_classification_loss


class GPT2Config(PretrainedConfig):
    model_type = 'gpt2'
    keys_to_ignore_at_inference = ['past_key_values']
    attribute_map = {'hidden_size': 'n_embd', 'max_position_embeddings': 'n_positions', 'num_attention_heads': 'n_head',
                     'num_hidden_layers': 'n_layer'}
    defaults = dict(vocab_size=50257, n_positions=1024, n_embd=768, n_layer=12, n_head=12, n_inner=None, activation_function='gelu_new',
                    resid_pdrop=0.1, embd_pdrop=0.1, attn_pdrop=0.1, layer_norm_epsilon=1e-5, initializer_range=0.02,
                    summary_type='cls_index', summary_use_proj=True, summary_activation=None, summary_proj_to_labels=True,
                    summary_first_dropout=0.1, scale_attn_weights=True, bos_token_id=50256, eos_token_id=50256,
                    scale_attn_by_inverse_layer_idx=False, reorder_and_upcast_attn=False)


class GPT2Attention(nn.Module):
    def __init__(self, config, layer_idx=None):
        super().__init__()
        self.embed_dim = config.n_embd
        self.num_heads = config.n_head
        self.head_dim = self.embed_dim // self.num_heads
        self.scale_attn_weights = config.scale_attn_weights
        self.scale_attn_by_inverse_layer_idx = config.scale_attn_by_inverse_layer_idx
        self.layer_idx = layer_idx
        self.c_attn = Conv1D(3 * self.embed_dim, self.embed_dim)
        self.c_proj = Conv1D(self.embed_dim, self.embed_dim)
        self.attn_dropout = nn.Dropout(config.attn_pdrop)
        self.resid_dropout = nn.Dropout(config.resid_pdrop)
        self.attn_p = config.attn_pdrop

    def forward(self, hidden_states, past_key_values=None, mask=None, offset=0):
        B, T, E = hidden_states.shape
        qkv = self.c_attn(hidden_states).reshape(B, T, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        if past_key_values is not None:
            k, v = past_key_values.update(k, v, self.layer_idx)
        scale = (1.0 / math.sqrt(self.head_dim)) if self.scale_attn_weights else 1.0
        if self.scale_attn_by_inverse_layer_idx:
            scale /= float(self.layer_idx + 1)
        y = attend(q, k, v, True, offset, mask, dropout=self.attn_p if self.training else 0.0, scale=scale)
        y = y.transpose(1, 2).reshape(B, T, E)
        return self.resid_dropout(self.c_proj(y))


class GPT2MLP(nn.Module):
    def __init__(self, intermediate_size, config):
        super().__init__()
        self.c_fc = Conv1D(intermediate_size, config.n_embd)
        self.c_proj = Conv1D(config.n_embd, intermediate_size)
        self.act = act(config.activation_function)
        self.dropout = nn.Dropout(config.resid_pdrop)

    def forward(self, x):
        return self.dropout(self.c_proj(self.act(self.c_fc(x))))


class GPT2Block(nn.Module):
    def __init__(self, config, layer_idx=None):
        super().__init__()
        inner = config.n_inner if config.n_inner is not None else 4 * config.n_embd
        self.ln_1 = nn.LayerNorm(config.n_embd, eps=config.layer_norm_epsilon)
        self.attn = GPT2Attention(config, layer_idx)
        self.ln_2 = nn.LayerNorm(config.n_embd, eps=config.layer_norm_epsilon)
        self.mlp = GPT2MLP(inner, config)

    def forward(self, x, cache=None, mask=None, offset=0):
        x = x + self.attn(self.ln_1(x), cache, mask, offset)
        return x + self.mlp(self.ln_2(x))


class GPT2PreTrainedModel(PreTrainedModel):
    config_class = GPT2Config
    base_model_prefix = 'transformer'
    _no_split_modules = ['GPT2Block']
    _keys_to_ignore_on_load_unexpected = [r'attn\.(masked_)?bias$']

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, Conv1D):
            nn.init.normal_(module.weight, 0.0, self.config.initializer_range)
            nn.init.zeros_(module.bias)
        for name, p in module._parameters.items():   # scaled residual projections (GPT-2 paper, section 2.3)
            if name == 'weight' and isinstance(module, Conv1D) and getattr(module, '_is_c_proj', False):
                nn.init.normal_(p, 0.0, self.config.initializer_range / math.sqrt(2 * self.config.n_layer))


class GPT2Model(GPT2PreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.embed_dim = config.n_embd
        self.wte = nn.Embedding(config.vocab_size, self.embed_dim)
        self.wpe = nn.Embedding(config.n_positions, self.embed_dim)
        self.drop = nn.Dropout(config.embd_pdrop)
        self.h = nn.ModuleList([GPT2Block(config, layer_idx=i) for i in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(self.embed_dim, eps=config.layer_norm_epsilon)
        for b in self.h:
            b.attn.c_proj._is_c_proj = True
            b.mlp.c_proj._is_c_proj = True
        self.post_init()

    def get_input_embeddings(self):
        return self.wte

    def set_input_embeddings(self, new):
        self.wte = new

    def forward(self, input_ids=None, past_key_values=None, attention_mask=None, token_type_ids=None, position_ids=None, inputs_embeds=None,
                use_cache=None, output_attentions=None, output_hidden_states=None, return_dict=None, cache_position=None, **kwargs):
        use_cache = use_cache if use_cache is not None else (self.config.use_cache and not self.training)
        cache = as_cache(past_key_values, use_cache)
        if inputs_embeds is None:
            inputs_embeds = self.wte(input_ids)
        B, T = inputs_embeds.shape[:2]
        past = cache.get_seq_length() if cache is not None else 0
        if position_ids is None:
            position_ids = vp.arange(past, past + T).unsqueeze(0)
        h = inputs_embeds + self.wpe(position_ids)
        if token_type_ids is not None:
            h = h + self.wte(token_type_ids)
        h = self.drop(h)
        mask = padding_mask(attention_mask, T, True)
        hs = [] if output_hidden_states else None
        for block in self.h:
            if hs is not None:
                hs.append(h)
            h = block(h, cache, mask, past)
        h = self.ln_f(h)
        if hs is not None:
            hs.append(h)
        return BaseModelOutputWithPastAndCrossAttentions(last_hidden_state=h, past_key_values=cache if use_cache else None,
                                                         hidden_states=tuple(hs) if hs is not None else None)


class GPT2LMHeadModel(GPT2PreTrainedModel, GenerationMixin):
    _tied_weights_keys = ['lm_head.weight']

    def __init__(self, config):
        super().__init__(config)
        self.transformer = GPT2Model(config)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.post_init()

    def can_generate(self):
        return True

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new):
        self.lm_head = new

    def forward(self, input_ids=None, past_key_values=None, attention_mask=None, token_type_ids=None, position_ids=None, inputs_embeds=None,
                labels=None, use_cache=None, output_attentions=None, output_hidden_states=None, return_dict=None, logits_to_keep=0, **kwargs):
        out = self.transformer(input_ids, past_key_values=past_key_values, attention_mask=attention_mask, token_type_ids=token_type_ids,
                               position_ids=position_ids, inputs_embeds=inputs_embeds, use_cache=use_cache, output_hidden_states=output_hidden_states)
        h = out.last_hidden_state
        if logits_to_keep:
            h = h[:, -logits_to_keep:]
        logits = self.lm_head(h)
        loss = causal_lm_loss(logits, labels, num_items_in_batch=kwargs.get('num_items_in_batch')) if labels is not None else None
        return CausalLMOutputWithCrossAttentions(loss=loss, logits=logits, past_key_values=out.past_key_values, hidden_states=out.hidden_states)


class GPT2ForSequenceClassification(GPT2PreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.transformer = GPT2Model(config)
        self.score = nn.Linear(config.n_embd, self.num_labels, bias=False)
        self.post_init()

    def forward(self, input_ids=None, past_key_values=None, attention_mask=None, token_type_ids=None, position_ids=None, inputs_embeds=None,
                labels=None, use_cache=None, output_attentions=None, output_hidden_states=None, return_dict=None, **kwargs):
        out = self.transformer(input_ids, past_key_values=past_key_values, attention_mask=attention_mask, token_type_ids=token_type_ids,
                               position_ids=position_ids, inputs_embeds=inputs_embeds, use_cache=False, output_hidden_states=output_hidden_states)
        logits = self.score(out.last_hidden_state)
        pooled = last_token_pool(self.config, logits, input_ids)
        loss = sequence_classification_loss(self.config, pooled, labels) if labels is not None else None
        return SequenceClassifierOutputWithPast(loss=loss, logits=pooled, hidden_states=out.hidden_states)


class GPT2ForTokenClassification(GPT2PreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.transformer = GPT2Model(config)
        p = config.classifier_dropout if config.classifier_dropout is not None else getattr(config, 'hidden_dropout', None) or 0.1
        self.dropout = nn.Dropout(p)
        self.classifier = nn.Linear(config.n_embd, config.num_labels)
        self.post_init()

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None, inputs_embeds=None, labels=None, **kwargs):
        out = self.transformer(input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids, position_ids=position_ids,
                               inputs_embeds=inputs_embeds, use_cache=False)
        logits = self.classifier(self.dropout(out.last_hidden_state))
        loss = None
        if labels is not None:
            import vectorphile.nn.functional as F
            loss = F.cross_entropy(logits.reshape(-1, self.num_labels), labels.reshape(-1), ignore_index=-100)
        return TokenClassifierOutput(loss=loss, logits=logits)
