"""Model outputs: ordered dicts whose fields are also attributes and which index like tuples, as transformers.utils.ModelOutput."""
from collections import OrderedDict


class ModelOutput(OrderedDict):
    """Fields that are None are left out of the dict and the tuple, as in transformers."""
    _fields = ()

    def __init__(self, *args, **kwargs):
        super().__init__()
        vals = dict(zip(self._fields, args))
        vals.update(kwargs)
        for k in self._fields:
            v = vals.pop(k, None)
            object.__setattr__(self, k, v)
            if v is not None:
                super().__setitem__(k, v)
        for k, v in vals.items():
            object.__setattr__(self, k, v)
            if v is not None:
                super().__setitem__(k, v)

    def __getitem__(self, k):
        if isinstance(k, (int, slice)):
            return self.to_tuple()[k]
        return super().__getitem__(k)

    def __setitem__(self, k, v):
        super().__setitem__(k, v)
        object.__setattr__(self, k, v)

    def __setattr__(self, k, v):
        if v is not None:
            super().__setitem__(k, v)
        object.__setattr__(self, k, v)

    def __getattr__(self, k):
        if k.startswith('__'):
            raise AttributeError(k)
        return None

    def to_tuple(self):
        return tuple(self[k] for k in self.keys())

    def __reduce__(self):
        return type(self), (), None, None, iter(self.items())


def _out(name, fields):
    return type(name, (ModelOutput,), {'_fields': tuple(fields)})


BaseModelOutput = _out('BaseModelOutput', ['last_hidden_state', 'hidden_states', 'attentions'])
BaseModelOutputWithPast = _out('BaseModelOutputWithPast', ['last_hidden_state', 'past_key_values', 'hidden_states', 'attentions'])
BaseModelOutputWithPooling = _out('BaseModelOutputWithPooling', ['last_hidden_state', 'pooler_output', 'hidden_states', 'attentions'])
BaseModelOutputWithPastAndCrossAttentions = _out('BaseModelOutputWithPastAndCrossAttentions',
                                                 ['last_hidden_state', 'past_key_values', 'hidden_states', 'attentions', 'cross_attentions'])
BaseModelOutputWithPoolingAndCrossAttentions = _out('BaseModelOutputWithPoolingAndCrossAttentions',
                                                    ['last_hidden_state', 'pooler_output', 'hidden_states', 'past_key_values', 'attentions',
                                                     'cross_attentions'])
CausalLMOutput = _out('CausalLMOutput', ['loss', 'logits', 'hidden_states', 'attentions'])
CausalLMOutputWithPast = _out('CausalLMOutputWithPast', ['loss', 'logits', 'past_key_values', 'hidden_states', 'attentions'])
CausalLMOutputWithCrossAttentions = _out('CausalLMOutputWithCrossAttentions',
                                         ['loss', 'logits', 'past_key_values', 'hidden_states', 'attentions', 'cross_attentions'])
MaskedLMOutput = _out('MaskedLMOutput', ['loss', 'logits', 'hidden_states', 'attentions'])
SequenceClassifierOutput = _out('SequenceClassifierOutput', ['loss', 'logits', 'hidden_states', 'attentions'])
SequenceClassifierOutputWithPast = _out('SequenceClassifierOutputWithPast', ['loss', 'logits', 'past_key_values', 'hidden_states', 'attentions'])
TokenClassifierOutput = _out('TokenClassifierOutput', ['loss', 'logits', 'hidden_states', 'attentions'])
QuestionAnsweringModelOutput = _out('QuestionAnsweringModelOutput', ['loss', 'start_logits', 'end_logits', 'hidden_states', 'attentions'])
GenerateDecoderOnlyOutput = _out('GenerateDecoderOnlyOutput', ['sequences', 'scores', 'logits', 'attentions', 'hidden_states', 'past_key_values'])
