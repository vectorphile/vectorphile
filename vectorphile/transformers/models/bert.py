"""Bidirectional encoders with transformers' parameter names: BERT (Devlin et al. 2019), RoBERTa (Liu et al. 2019),
ELECTRA (Clark et al. 2020) and DistilBERT (Sanh et al. 2019), with their classification, token, QA and masked-LM heads."""
import vectorphile as vp
import vectorphile.nn as nn
import vectorphile.nn.functional as F

from ..configuration_utils import PretrainedConfig
from ..modeling_outputs import (BaseModelOutput, BaseModelOutputWithPoolingAndCrossAttentions, MaskedLMOutput, QuestionAnsweringModelOutput,
                                SequenceClassifierOutput, TokenClassifierOutput)
from ..modeling_utils import PreTrainedModel
from ._common import act, attend, padding_mask, sequence_classification_loss


# ---------------------------------------------------------------- configs
class BertConfig(PretrainedConfig):
    model_type = 'bert'
    defaults = dict(vocab_size=30522, hidden_size=768, num_hidden_layers=12, num_attention_heads=12, intermediate_size=3072,
                    hidden_act='gelu', hidden_dropout_prob=0.1, attention_probs_dropout_prob=0.1, max_position_embeddings=512,
                    type_vocab_size=2, initializer_range=0.02, layer_norm_eps=1e-12, pad_token_id=0, position_embedding_type='absolute',
                    use_cache=True, classifier_dropout=None)


class RobertaConfig(BertConfig):
    model_type = 'roberta'
    defaults = {**BertConfig.defaults, 'vocab_size': 50265, 'pad_token_id': 1, 'bos_token_id': 0, 'eos_token_id': 2}


class XLMRobertaConfig(RobertaConfig):
    model_type = 'xlm-roberta'
    defaults = {**RobertaConfig.defaults, 'vocab_size': 30522}


class CamembertConfig(RobertaConfig):
    model_type = 'camembert'
    defaults = {**RobertaConfig.defaults, 'vocab_size': 30522}


class ElectraConfig(BertConfig):
    model_type = 'electra'
    defaults = {**BertConfig.defaults, 'embedding_size': 128, 'hidden_size': 256, 'num_attention_heads': 4, 'intermediate_size': 1024,
                'summary_type': 'first', 'summary_use_proj': True, 'summary_activation': 'gelu', 'summary_last_dropout': 0.1}


class DistilBertConfig(PretrainedConfig):
    model_type = 'distilbert'
    attribute_map = {'hidden_size': 'dim', 'num_attention_heads': 'n_heads', 'num_hidden_layers': 'n_layers'}
    defaults = dict(vocab_size=30522, max_position_embeddings=512, sinusoidal_pos_embds=False, n_layers=6, n_heads=12, dim=768,
                    hidden_dim=4 * 768, dropout=0.1, attention_dropout=0.1, activation='gelu', initializer_range=0.02, qa_dropout=0.1,
                    seq_classif_dropout=0.2, pad_token_id=0)


# ---------------------------------------------------------------- BERT encoder
class BertEmbeddings(nn.Module):
    def __init__(self, config, emb_size=None):
        super().__init__()
        E = emb_size or config.hidden_size
        self.word_embeddings = nn.Embedding(config.vocab_size, E, padding_idx=config.pad_token_id)
        self.position_embeddings = nn.Embedding(config.max_position_embeddings, E)
        self.token_type_embeddings = nn.Embedding(config.type_vocab_size, E)
        self.LayerNorm = nn.LayerNorm(E, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.register_buffer('position_ids', vp.arange(config.max_position_embeddings).unsqueeze(0), persistent=False)

    def positions(self, input_ids, T, past):
        return self.position_ids[:, past:past + T]

    def forward(self, input_ids=None, token_type_ids=None, position_ids=None, inputs_embeds=None, past_key_values_length=0):
        x = inputs_embeds if inputs_embeds is not None else self.word_embeddings(input_ids)
        B, T = x.shape[:2]
        if position_ids is None:
            position_ids = self.positions(input_ids, T, past_key_values_length)
        if token_type_ids is None:
            token_type_ids = vp.zeros((B, T), dtype=vp.long)
        x = x + self.token_type_embeddings(token_type_ids) + self.position_embeddings(position_ids)
        return self.dropout(self.LayerNorm(x))


class RobertaEmbeddings(BertEmbeddings):
    """Positions count from padding_idx + 1 over the non-padding tokens, as fairseq does."""

    def __init__(self, config, emb_size=None):
        super().__init__(config, emb_size)
        self.padding_idx = config.pad_token_id
        self.position_embeddings = nn.Embedding(config.max_position_embeddings, emb_size or config.hidden_size, padding_idx=self.padding_idx)

    def positions(self, input_ids, T, past):
        if input_ids is None:
            return vp.arange(self.padding_idx + 1, T + self.padding_idx + 1).unsqueeze(0)
        m = (input_ids != self.padding_idx).long()
        return (m.cumsum(1) + past) * m + self.padding_idx


class BertSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_attention_heads = config.num_attention_heads
        self.attention_head_size = config.hidden_size // config.num_attention_heads
        self.all_head_size = self.num_attention_heads * self.attention_head_size
        self.query = nn.Linear(config.hidden_size, self.all_head_size)
        self.key = nn.Linear(config.hidden_size, self.all_head_size)
        self.value = nn.Linear(config.hidden_size, self.all_head_size)
        self.dropout = nn.Dropout(config.attention_probs_dropout_prob)
        self.p = config.attention_probs_dropout_prob

    def forward(self, x, mask=None, past=None):
        B, T, _ = x.shape
        H, d = self.num_attention_heads, self.attention_head_size
        q, k, v = (lin(x).reshape(B, T, H, d).transpose(1, 2) for lin in (self.query, self.key, self.value))
        if past is not None:   # prefix tuning: virtual keys and values before the sequence
            k, v = vp.cat([past[0], k], 2), vp.cat([past[1], v], 2)
        y = attend(q, k, v, False, 0, mask, None, self.p if self.training else 0.0)
        return y.transpose(1, 2).reshape(B, T, self.all_head_size)


class BertSelfOutput(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(self, h, inp):
        return self.LayerNorm(self.dropout(self.dense(h)) + inp)


class BertAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.self = BertSelfAttention(config)
        self.output = BertSelfOutput(config)

    def forward(self, x, mask=None, past=None):
        return self.output(self.self(x, mask, past), x)


class BertIntermediate(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.intermediate_size)
        self.intermediate_act_fn = act(config.hidden_act)

    def forward(self, x):
        return self.intermediate_act_fn(self.dense(x))


class BertOutput(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dense = nn.Linear(config.intermediate_size, config.hidden_size)
        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(self, h, inp):
        return self.LayerNorm(self.dropout(self.dense(h)) + inp)


class BertLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attention = BertAttention(config)
        self.intermediate = BertIntermediate(config)
        self.output = BertOutput(config)

    def forward(self, x, mask=None, past=None):
        a = self.attention(x, mask, past)
        return self.output(self.intermediate(a), a)


class BertEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.layer = nn.ModuleList([BertLayer(config) for _ in range(config.num_hidden_layers)])
        self.gradient_checkpointing = False

    def forward(self, x, mask=None, hs=None, past=None):
        for i, layer in enumerate(self.layer):
            if hs is not None:
                hs.append(x)
            x = layer(x, mask, past[i] if past is not None else None)
        if hs is not None:
            hs.append(x)
        return x


class BertPooler(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.activation = nn.Tanh()

    def forward(self, h):
        return self.activation(self.dense(h[:, 0]))


class BertPreTrainedModel(PreTrainedModel):
    config_class = BertConfig
    base_model_prefix = 'bert'
    _keys_to_ignore_on_load_unexpected = [r'position_ids$', r'^cls\.', r'pooler\.']


class BertModel(BertPreTrainedModel):
    embeddings_class = BertEmbeddings

    def __init__(self, config, add_pooling_layer=True):
        super().__init__(config)
        E = getattr(config, 'embedding_size', None) or config.hidden_size
        self.embeddings = self.embeddings_class(config, E)
        if E != config.hidden_size:   # ELECTRA's smaller embeddings
            self.embeddings_project = nn.Linear(E, config.hidden_size)
        self.encoder = BertEncoder(config)
        self.pooler = BertPooler(config) if add_pooling_layer else None
        self.post_init()

    def get_input_embeddings(self):
        return self.embeddings.word_embeddings

    def set_input_embeddings(self, new):
        self.embeddings.word_embeddings = new

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None, head_mask=None, inputs_embeds=None,
                output_attentions=None, output_hidden_states=None, return_dict=None, past_key_values=None, use_cache=None, **kwargs):
        past = None
        if past_key_values is not None:
            from ..cache_utils import Cache
            past = list(past_key_values.to_legacy_cache() if isinstance(past_key_values, Cache) else past_key_values)
        n_past = past[0][0].shape[2] if past else 0
        h = self.embeddings(input_ids, token_type_ids, position_ids, inputs_embeds, past_key_values_length=n_past)
        if hasattr(self, 'embeddings_project'):
            h = self.embeddings_project(h)
        mask = padding_mask(attention_mask, h.shape[1], False)
        hs = [] if output_hidden_states else None
        h = self.encoder(h, mask, hs, past)
        pooled = self.pooler(h) if self.pooler is not None else None
        return BaseModelOutputWithPoolingAndCrossAttentions(last_hidden_state=h, pooler_output=pooled,
                                                            hidden_states=tuple(hs) if hs is not None else None)


def _token_loss(logits, labels, n):
    return F.cross_entropy(logits.reshape(-1, n), labels.reshape(-1), ignore_index=-100) if labels is not None else None


def _qa(logits, start_positions, end_positions):
    start, end = logits[..., 0], logits[..., 1]
    loss = None
    if start_positions is not None and end_positions is not None:
        T = start.shape[1]
        sp, ep = start_positions.clamp(0, T), end_positions.clamp(0, T)
        loss = (F.cross_entropy(start, sp, ignore_index=T) + F.cross_entropy(end, ep, ignore_index=T)) / 2
    return QuestionAnsweringModelOutput(loss=loss, start_logits=start, end_logits=end)


def _cls_dropout(config):
    return config.classifier_dropout if config.classifier_dropout is not None else config.hidden_dropout_prob


class BertForSequenceClassification(BertPreTrainedModel):
    _keys_to_ignore_on_load_unexpected = [r'position_ids$', r'^cls\.']

    def __init__(self, config):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.bert = BertModel(config)
        self.dropout = nn.Dropout(_cls_dropout(config))
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)
        self.post_init()

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None, head_mask=None, inputs_embeds=None,
                labels=None, output_attentions=None, output_hidden_states=None, return_dict=None, **kwargs):
        out = self.bert(input_ids, attention_mask, token_type_ids, position_ids, inputs_embeds=inputs_embeds, output_hidden_states=output_hidden_states,
                        past_key_values=kwargs.get('past_key_values'))
        logits = self.classifier(self.dropout(out.pooler_output))
        loss = sequence_classification_loss(self.config, logits, labels) if labels is not None else None
        return SequenceClassifierOutput(loss=loss, logits=logits, hidden_states=out.hidden_states)


class BertForTokenClassification(BertPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.bert = BertModel(config, add_pooling_layer=False)
        self.dropout = nn.Dropout(_cls_dropout(config))
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)
        self.post_init()

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None, inputs_embeds=None, labels=None, **kwargs):
        out = self.bert(input_ids, attention_mask, token_type_ids, position_ids, inputs_embeds=inputs_embeds)
        logits = self.classifier(self.dropout(out.last_hidden_state))
        return TokenClassifierOutput(loss=_token_loss(logits, labels, self.num_labels), logits=logits)


class BertForQuestionAnswering(BertPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.bert = BertModel(config, add_pooling_layer=False)
        self.qa_outputs = nn.Linear(config.hidden_size, config.num_labels)
        self.post_init()

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None, inputs_embeds=None, start_positions=None,
                end_positions=None, **kwargs):
        out = self.bert(input_ids, attention_mask, token_type_ids, position_ids, inputs_embeds=inputs_embeds)
        return _qa(self.qa_outputs(out.last_hidden_state), start_positions, end_positions)


class BertPredictionHeadTransform(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.transform_act_fn = act(config.hidden_act)
        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

    def forward(self, x):
        return self.LayerNorm(self.transform_act_fn(self.dense(x)))


class BertLMPredictionHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.transform = BertPredictionHeadTransform(config)
        self.decoder = nn.Linear(config.hidden_size, config.vocab_size, bias=True)
        self.bias = self.decoder.bias

    def forward(self, x):
        return self.decoder(self.transform(x))


class BertOnlyMLMHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.predictions = BertLMPredictionHead(config)

    def forward(self, x):
        return self.predictions(x)


class BertForMaskedLM(BertPreTrainedModel):
    _tied_weights_keys = ['cls.predictions.decoder.weight', 'cls.predictions.decoder.bias']
    _keys_to_ignore_on_load_unexpected = [r'position_ids$', r'pooler\.', r'cls\.seq_relationship']

    def __init__(self, config):
        super().__init__(config)
        self.bert = BertModel(config, add_pooling_layer=False)
        self.cls = BertOnlyMLMHead(config)
        self.post_init()

    def get_output_embeddings(self):
        return self.cls.predictions.decoder

    def set_output_embeddings(self, new):
        self.cls.predictions.decoder = new
        self.cls.predictions.bias = new.bias

    def tie_weights(self):
        super().tie_weights()
        self.cls.predictions.decoder.bias = self.cls.predictions.bias

    def _fix_key(self, k, own):
        if k == 'cls.predictions.bias':
            return 'cls.predictions.decoder.bias'
        return super()._fix_key(k, own)

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None, inputs_embeds=None, labels=None, **kwargs):
        out = self.bert(input_ids, attention_mask, token_type_ids, position_ids, inputs_embeds=inputs_embeds)
        logits = self.cls(out.last_hidden_state)
        return MaskedLMOutput(loss=_token_loss(logits, labels, self.config.vocab_size), logits=logits)


# ---------------------------------------------------------------- RoBERTa
class RobertaPreTrainedModel(BertPreTrainedModel):
    config_class = RobertaConfig
    base_model_prefix = 'roberta'
    _keys_to_ignore_on_load_unexpected = [r'position_ids$', r'^lm_head\.', r'pooler\.']


class RobertaModel(RobertaPreTrainedModel, BertModel):
    embeddings_class = RobertaEmbeddings


class RobertaClassificationHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.dropout = nn.Dropout(_cls_dropout(config))
        self.out_proj = nn.Linear(config.hidden_size, config.num_labels)

    def forward(self, features):
        x = self.dropout(features[:, 0, :])
        x = vp.tanh(self.dense(x))
        return self.out_proj(self.dropout(x))


class RobertaForSequenceClassification(RobertaPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.roberta = RobertaModel(config, add_pooling_layer=False)
        self.classifier = RobertaClassificationHead(config)
        self.post_init()

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None, head_mask=None, inputs_embeds=None,
                labels=None, output_attentions=None, output_hidden_states=None, return_dict=None, **kwargs):
        out = self.roberta(input_ids, attention_mask, token_type_ids, position_ids, inputs_embeds=inputs_embeds,
                           output_hidden_states=output_hidden_states, past_key_values=kwargs.get('past_key_values'))
        logits = self.classifier(out.last_hidden_state)
        loss = sequence_classification_loss(self.config, logits, labels) if labels is not None else None
        return SequenceClassifierOutput(loss=loss, logits=logits, hidden_states=out.hidden_states)


class RobertaForTokenClassification(RobertaPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.roberta = RobertaModel(config, add_pooling_layer=False)
        self.dropout = nn.Dropout(_cls_dropout(config))
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)
        self.post_init()

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None, inputs_embeds=None, labels=None, **kwargs):
        out = self.roberta(input_ids, attention_mask, token_type_ids, position_ids, inputs_embeds=inputs_embeds)
        logits = self.classifier(self.dropout(out.last_hidden_state))
        return TokenClassifierOutput(loss=_token_loss(logits, labels, self.num_labels), logits=logits)


class RobertaLMHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.layer_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.decoder = nn.Linear(config.hidden_size, config.vocab_size)
        self.bias = self.decoder.bias

    def forward(self, x):
        return self.decoder(self.layer_norm(F.gelu(self.dense(x))))


class RobertaForMaskedLM(RobertaPreTrainedModel):
    _tied_weights_keys = ['lm_head.decoder.weight', 'lm_head.decoder.bias']
    _keys_to_ignore_on_load_unexpected = [r'position_ids$', r'pooler\.']

    def __init__(self, config):
        super().__init__(config)
        self.roberta = RobertaModel(config, add_pooling_layer=False)
        self.lm_head = RobertaLMHead(config)
        self.post_init()

    def get_output_embeddings(self):
        return self.lm_head.decoder

    def set_output_embeddings(self, new):
        self.lm_head.decoder = new

    def tie_weights(self):
        super().tie_weights()
        self.lm_head.decoder.bias = self.lm_head.bias

    def _fix_key(self, k, own):
        if k == 'lm_head.bias':
            return 'lm_head.decoder.bias'
        return super()._fix_key(k, own)

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None, inputs_embeds=None, labels=None, **kwargs):
        out = self.roberta(input_ids, attention_mask, token_type_ids, position_ids, inputs_embeds=inputs_embeds)
        logits = self.lm_head(out.last_hidden_state)
        return MaskedLMOutput(loss=_token_loss(logits, labels, self.config.vocab_size), logits=logits)


def _roberta_alias(prefix, cfg):
    pre = type(f'{prefix}PreTrainedModel', (RobertaPreTrainedModel,), {'config_class': cfg})
    out = {'Model': type(f'{prefix}Model', (pre, RobertaModel), {})}
    for suffix, base in (('ForSequenceClassification', RobertaForSequenceClassification), ('ForTokenClassification', RobertaForTokenClassification),
                         ('ForMaskedLM', RobertaForMaskedLM)):
        out[suffix] = type(f'{prefix}{suffix}', (pre, base), {})
    return out


_x = _roberta_alias('XLMRoberta', XLMRobertaConfig)
XLMRobertaModel, XLMRobertaForSequenceClassification = _x['Model'], _x['ForSequenceClassification']
XLMRobertaForTokenClassification, XLMRobertaForMaskedLM = _x['ForTokenClassification'], _x['ForMaskedLM']


# ---------------------------------------------------------------- ELECTRA
class ElectraPreTrainedModel(BertPreTrainedModel):
    config_class = ElectraConfig
    base_model_prefix = 'electra'
    _keys_to_ignore_on_load_unexpected = [r'position_ids$', r'discriminator_predictions', r'generator_', r'pooler\.']


class ElectraModel(ElectraPreTrainedModel, BertModel):
    def __init__(self, config):
        BertModel.__init__(self, config, add_pooling_layer=False)


class ElectraClassificationHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.activation = act('gelu')
        self.dropout = nn.Dropout(_cls_dropout(config))
        self.out_proj = nn.Linear(config.hidden_size, config.num_labels)

    def forward(self, features):
        x = self.dropout(features[:, 0, :])
        x = self.activation(self.dense(x))
        return self.out_proj(self.dropout(x))


class ElectraForSequenceClassification(ElectraPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.electra = ElectraModel(config)
        self.classifier = ElectraClassificationHead(config)
        self.post_init()

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None, head_mask=None, inputs_embeds=None,
                labels=None, output_attentions=None, output_hidden_states=None, return_dict=None, **kwargs):
        out = self.electra(input_ids, attention_mask, token_type_ids, position_ids, inputs_embeds=inputs_embeds,
                           output_hidden_states=output_hidden_states, past_key_values=kwargs.get('past_key_values'))
        logits = self.classifier(out.last_hidden_state)
        loss = sequence_classification_loss(self.config, logits, labels) if labels is not None else None
        return SequenceClassifierOutput(loss=loss, logits=logits, hidden_states=out.hidden_states)


class ElectraForTokenClassification(ElectraPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.electra = ElectraModel(config)
        self.dropout = nn.Dropout(_cls_dropout(config))
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)
        self.post_init()

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None, inputs_embeds=None, labels=None, **kwargs):
        out = self.electra(input_ids, attention_mask, token_type_ids, position_ids, inputs_embeds=inputs_embeds)
        logits = self.classifier(self.dropout(out.last_hidden_state))
        return TokenClassifierOutput(loss=_token_loss(logits, labels, self.num_labels), logits=logits)


# ---------------------------------------------------------------- DistilBERT
class DistilEmbeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.word_embeddings = nn.Embedding(config.vocab_size, config.dim, padding_idx=config.pad_token_id)
        self.position_embeddings = nn.Embedding(config.max_position_embeddings, config.dim)
        if config.sinusoidal_pos_embds:
            import math
            n, d = config.max_position_embeddings, config.dim
            rows = [[(math.sin if j % 2 == 0 else math.cos)(p / (10000 ** (2 * (j // 2) / d))) for j in range(d)] for p in range(n)]
            with vp.no_grad():
                self.position_embeddings.weight.copy_(vp.tensor(rows))
            self.position_embeddings.weight.requires_grad_(False)
        self.LayerNorm = nn.LayerNorm(config.dim, eps=1e-12)
        self.dropout = nn.Dropout(config.dropout)
        self.register_buffer('position_ids', vp.arange(config.max_position_embeddings).unsqueeze(0), persistent=False)

    def forward(self, input_ids=None, input_embeds=None, position_ids=None):
        x = input_embeds if input_embeds is not None else self.word_embeddings(input_ids)
        T = x.shape[1]
        pos = position_ids if position_ids is not None else self.position_ids[:, :T]
        return self.dropout(self.LayerNorm(x + self.position_embeddings(pos)))


class DistilMultiHeadSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.n_heads, self.dim = config.n_heads, config.dim
        self.dropout = nn.Dropout(p=config.attention_dropout)
        self.p = config.attention_dropout
        self.q_lin = nn.Linear(config.dim, config.dim)
        self.k_lin = nn.Linear(config.dim, config.dim)
        self.v_lin = nn.Linear(config.dim, config.dim)
        self.out_lin = nn.Linear(config.dim, config.dim)

    def forward(self, x, mask=None):
        B, T, _ = x.shape
        H, d = self.n_heads, self.dim // self.n_heads
        q, k, v = (lin(x).reshape(B, T, H, d).transpose(1, 2) for lin in (self.q_lin, self.k_lin, self.v_lin))
        y = attend(q, k, v, False, 0, mask, None, self.p if self.training else 0.0)
        return self.out_lin(y.transpose(1, 2).reshape(B, T, self.dim))


class DistilFFN(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dropout = nn.Dropout(p=config.dropout)
        self.lin1 = nn.Linear(config.dim, config.hidden_dim)
        self.lin2 = nn.Linear(config.hidden_dim, config.dim)
        self.activation = act(config.activation)

    def forward(self, x):
        return self.dropout(self.lin2(self.activation(self.lin1(x))))


class DistilTransformerBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attention = DistilMultiHeadSelfAttention(config)
        self.sa_layer_norm = nn.LayerNorm(config.dim, eps=1e-12)
        self.ffn = DistilFFN(config)
        self.output_layer_norm = nn.LayerNorm(config.dim, eps=1e-12)

    def forward(self, x, mask=None):
        sa = self.sa_layer_norm(self.attention(x, mask) + x)
        return self.output_layer_norm(self.ffn(sa) + sa)


class DistilTransformer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.n_layers = config.n_layers
        self.layer = nn.ModuleList([DistilTransformerBlock(config) for _ in range(config.n_layers)])
        self.gradient_checkpointing = False


class DistilBertPreTrainedModel(PreTrainedModel):
    config_class = DistilBertConfig
    base_model_prefix = 'distilbert'
    _keys_to_ignore_on_load_unexpected = [r'position_ids$', r'^vocab_(transform|layer_norm|projector)']


class DistilBertModel(DistilBertPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.embeddings = DistilEmbeddings(config)
        self.transformer = DistilTransformer(config)
        self.post_init()

    def get_input_embeddings(self):
        return self.embeddings.word_embeddings

    def set_input_embeddings(self, new):
        self.embeddings.word_embeddings = new

    def forward(self, input_ids=None, attention_mask=None, head_mask=None, inputs_embeds=None, output_attentions=None,
                output_hidden_states=None, return_dict=None, position_ids=None, **kwargs):
        h = self.embeddings(input_ids, inputs_embeds, position_ids)
        mask = padding_mask(attention_mask, h.shape[1], False)
        hs = [] if output_hidden_states else None
        for layer in self.transformer.layer:
            if hs is not None:
                hs.append(h)
            h = layer(h, mask)
        if hs is not None:
            hs.append(h)
        return BaseModelOutput(last_hidden_state=h, hidden_states=tuple(hs) if hs is not None else None)


class DistilBertForSequenceClassification(DistilBertPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.distilbert = DistilBertModel(config)
        self.pre_classifier = nn.Linear(config.dim, config.dim)
        self.classifier = nn.Linear(config.dim, config.num_labels)
        self.dropout = nn.Dropout(config.seq_classif_dropout)
        self.post_init()

    def forward(self, input_ids=None, attention_mask=None, head_mask=None, inputs_embeds=None, labels=None, output_attentions=None,
                output_hidden_states=None, return_dict=None, **kwargs):
        out = self.distilbert(input_ids, attention_mask, inputs_embeds=inputs_embeds, output_hidden_states=output_hidden_states)
        x = F.relu(self.pre_classifier(out.last_hidden_state[:, 0]))
        logits = self.classifier(self.dropout(x))
        loss = sequence_classification_loss(self.config, logits, labels) if labels is not None else None
        return SequenceClassifierOutput(loss=loss, logits=logits, hidden_states=out.hidden_states)


class DistilBertForTokenClassification(DistilBertPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.distilbert = DistilBertModel(config)
        self.dropout = nn.Dropout(config.dropout)
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)
        self.post_init()

    def forward(self, input_ids=None, attention_mask=None, inputs_embeds=None, labels=None, **kwargs):
        out = self.distilbert(input_ids, attention_mask, inputs_embeds=inputs_embeds)
        logits = self.classifier(self.dropout(out.last_hidden_state))
        return TokenClassifierOutput(loss=_token_loss(logits, labels, self.num_labels), logits=logits)


class DistilBertForQuestionAnswering(DistilBertPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        if config.num_labels != 2:
            raise ValueError(f'config.num_labels should be 2, but it is {config.num_labels}')
        self.distilbert = DistilBertModel(config)
        self.qa_outputs = nn.Linear(config.dim, config.num_labels)
        self.dropout = nn.Dropout(config.qa_dropout)
        self.post_init()

    def forward(self, input_ids=None, attention_mask=None, inputs_embeds=None, start_positions=None, end_positions=None, **kwargs):
        out = self.distilbert(input_ids, attention_mask, inputs_embeds=inputs_embeds)
        return _qa(self.qa_outputs(self.dropout(out.last_hidden_state)), start_positions, end_positions)


class DistilBertForMaskedLM(DistilBertPreTrainedModel):
    _tied_weights_keys = ['vocab_projector.weight']
    _keys_to_ignore_on_load_unexpected = [r'position_ids$']

    def __init__(self, config):
        super().__init__(config)
        self.activation = act(config.activation)
        self.distilbert = DistilBertModel(config)
        self.vocab_transform = nn.Linear(config.dim, config.dim)
        self.vocab_layer_norm = nn.LayerNorm(config.dim, eps=1e-12)
        self.vocab_projector = nn.Linear(config.dim, config.vocab_size)
        self.post_init()

    def get_output_embeddings(self):
        return self.vocab_projector

    def set_output_embeddings(self, new):
        self.vocab_projector = new

    def forward(self, input_ids=None, attention_mask=None, inputs_embeds=None, labels=None, **kwargs):
        out = self.distilbert(input_ids, attention_mask, inputs_embeds=inputs_embeds)
        x = self.vocab_layer_norm(self.activation(self.vocab_transform(out.last_hidden_state)))
        logits = self.vocab_projector(x)
        return MaskedLMOutput(loss=_token_loss(logits, labels, self.config.vocab_size), logits=logits)
