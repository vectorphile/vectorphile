"""Auto classes: pick the configuration, model and tokenizer class from a checkpoint's config.json, as transformers.Auto*."""
import importlib

from .configuration_utils import PretrainedConfig, _HUB_KW

# model_type -> (module, config class, {task: model class})
_REGISTRY = {
    'gpt2': ('gpt2', 'GPT2Config', {'base': 'GPT2Model', 'causal': 'GPT2LMHeadModel', 'seqcls': 'GPT2ForSequenceClassification',
                                    'tokcls': 'GPT2ForTokenClassification'}),
    'llama': ('llama', 'LlamaConfig', {'base': 'LlamaModel', 'causal': 'LlamaForCausalLM', 'seqcls': 'LlamaForSequenceClassification',
                                       'tokcls': 'LlamaForTokenClassification'}),
    'mistral': ('llama', 'MistralConfig', {'base': 'MistralModel', 'causal': 'MistralForCausalLM', 'seqcls': 'MistralForSequenceClassification',
                                           'tokcls': 'MistralForTokenClassification'}),
    'qwen2': ('llama', 'Qwen2Config', {'base': 'Qwen2Model', 'causal': 'Qwen2ForCausalLM', 'seqcls': 'Qwen2ForSequenceClassification',
                                       'tokcls': 'Qwen2ForTokenClassification'}),
    'gpt_neox': ('gpt_neox', 'GPTNeoXConfig', {'base': 'GPTNeoXModel', 'causal': 'GPTNeoXForCausalLM', 'seqcls': 'GPTNeoXForSequenceClassification',
                                               'tokcls': 'GPTNeoXForTokenClassification'}),
    'bert': ('bert', 'BertConfig', {'base': 'BertModel', 'seqcls': 'BertForSequenceClassification', 'tokcls': 'BertForTokenClassification',
                                    'qa': 'BertForQuestionAnswering', 'mlm': 'BertForMaskedLM'}),
    'roberta': ('bert', 'RobertaConfig', {'base': 'RobertaModel', 'seqcls': 'RobertaForSequenceClassification',
                                          'tokcls': 'RobertaForTokenClassification', 'mlm': 'RobertaForMaskedLM'}),
    'xlm-roberta': ('bert', 'XLMRobertaConfig', {'base': 'XLMRobertaModel', 'seqcls': 'XLMRobertaForSequenceClassification',
                                                 'tokcls': 'XLMRobertaForTokenClassification', 'mlm': 'XLMRobertaForMaskedLM'}),
    'electra': ('bert', 'ElectraConfig', {'base': 'ElectraModel', 'seqcls': 'ElectraForSequenceClassification',
                                          'tokcls': 'ElectraForTokenClassification'}),
    'distilbert': ('bert', 'DistilBertConfig', {'base': 'DistilBertModel', 'seqcls': 'DistilBertForSequenceClassification',
                                                'tokcls': 'DistilBertForTokenClassification', 'qa': 'DistilBertForQuestionAnswering',
                                                'mlm': 'DistilBertForMaskedLM'}),
}


def register(model_type, module, config_cls, tasks):
    _REGISTRY[model_type] = (module, config_cls, tasks)


def _module(name):
    return importlib.import_module(f'vectorphile.transformers.models.{name}')


def _entry(model_type):
    if model_type not in _REGISTRY:
        raise ValueError(f'The model type {model_type!r} is not available in vectorphile.transformers; '
                         f'available: {", ".join(sorted(_REGISTRY))}')
    return _REGISTRY[model_type]


def config_class_for(model_type):
    mod, cfg, _ = _entry(model_type)
    return getattr(_module(mod), cfg)


class AutoConfig:
    def __init__(self):
        raise EnvironmentError('AutoConfig is created with AutoConfig.from_pretrained(path) or AutoConfig.for_model(model_type)')

    @classmethod
    def for_model(cls, model_type, *args, **kwargs):
        return config_class_for(model_type)(*args, **kwargs)

    @classmethod
    def from_pretrained(cls, path, **kwargs):
        hub = {k: kwargs.pop(k) for k in list(kwargs) if k in _HUB_KW}
        d = PretrainedConfig.get_config_dict(path, **hub)
        mt = d.get('model_type')
        if not mt:
            raise ValueError(f'{path}: config.json has no model_type')
        cfg = config_class_for(mt).from_dict(d, **kwargs)
        cfg.name_or_path = str(path)
        return cfg

    @staticmethod
    def register(model_type, config):
        _REGISTRY.setdefault(model_type, (None, config.__name__, {}))


class _AutoModel:
    task = 'base'

    def __init__(self):
        raise EnvironmentError(f'{type(self).__name__} is created with from_pretrained(path) or from_config(config)')

    @classmethod
    def _class_for(cls, config):
        mod, _, tasks = _entry(config.model_type)
        if cls.task not in tasks:
            raise ValueError(f'{config.model_type} has no {cls.__name__[4:]} head in vectorphile.transformers (it has: {", ".join(tasks)})')
        return getattr(_module(mod), tasks[cls.task])

    @classmethod
    def from_config(cls, config, **kwargs):
        return cls._class_for(config)._from_config(config, **kwargs)

    @classmethod
    def from_pretrained(cls, path, *args, config=None, **kwargs):
        if config is None or isinstance(config, str):
            hub = {k: kwargs[k] for k in kwargs if k in _HUB_KW}
            cfg_kw = {k: kwargs.pop(k) for k in list(kwargs) if k in ('num_labels', 'id2label', 'label2id', 'problem_type')}
            config = AutoConfig.from_pretrained(config or path, **hub)
            for k, v in cfg_kw.items():
                if k == 'num_labels':
                    config.num_labels = v
                elif k == 'id2label':
                    config.id2label = {int(a): b for a, b in v.items()}
                else:
                    setattr(config, k, v)
        return cls._class_for(config).from_pretrained(path, *args, config=config, **kwargs)


class AutoModel(_AutoModel):
    task = 'base'


class AutoModelForCausalLM(_AutoModel):
    task = 'causal'


class AutoModelForSequenceClassification(_AutoModel):
    task = 'seqcls'


class AutoModelForTokenClassification(_AutoModel):
    task = 'tokcls'


class AutoModelForQuestionAnswering(_AutoModel):
    task = 'qa'


class AutoModelForMaskedLM(_AutoModel):
    task = 'mlm'
