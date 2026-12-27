"""vectorphile.transformers: Hugging Face checkpoints on vectorphile, with the transformers API.

    from vectorphile.transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained('HuggingFaceTB/SmolLM2-135M')
    model = AutoModelForCausalLM.from_pretrained('HuggingFaceTB/SmolLM2-135M')
    out = model.generate(**tok('The capital of France is', return_tensors='pt'), max_new_tokens=20)
    print(tok.decode(out[0]))

Models use transformers' parameter names, so checkpoints load from the Hub unchanged and save_pretrained writes files
transformers reads. Families: GPT-2, Llama (SmolLM, TinyLlama), Mistral, Qwen2, GPT-NeoX (Pythia), BERT, RoBERTa,
XLM-RoBERTa, ELECTRA and DistilBERT.
"""
__version__ = '5.0.0.vp'

from .configuration_utils import PretrainedConfig
from .modeling_outputs import *  # noqa: F401,F403
from .modeling_outputs import ModelOutput
from .cache_utils import Cache, DynamicCache
from .generation import GenerationConfig, GenerationMixin
from .modeling_utils import PreTrainedModel
from .auto import (AutoConfig, AutoModel, AutoModelForCausalLM, AutoModelForMaskedLM, AutoModelForQuestionAnswering,
                   AutoModelForSequenceClassification, AutoModelForTokenClassification)
from .models.gpt2 import (GPT2Config, GPT2ForSequenceClassification, GPT2ForTokenClassification, GPT2LMHeadModel, GPT2Model,
                          GPT2PreTrainedModel)
from .models.llama import (LlamaConfig, LlamaForCausalLM, LlamaForSequenceClassification, LlamaForTokenClassification, LlamaModel,
                           LlamaPreTrainedModel, MistralConfig, MistralForCausalLM, MistralForSequenceClassification, MistralModel,
                           Qwen2Config, Qwen2ForCausalLM, Qwen2ForSequenceClassification, Qwen2ForTokenClassification, Qwen2Model)
from .models.gpt_neox import (GPTNeoXConfig, GPTNeoXForCausalLM, GPTNeoXForSequenceClassification, GPTNeoXForTokenClassification,
                              GPTNeoXModel)
from .models.bert import (BertConfig, BertForMaskedLM, BertForQuestionAnswering, BertForSequenceClassification, BertForTokenClassification,
                          BertModel, DistilBertConfig, DistilBertForMaskedLM, DistilBertForQuestionAnswering,
                          DistilBertForSequenceClassification, DistilBertForTokenClassification, DistilBertModel, ElectraConfig,
                          ElectraForSequenceClassification, ElectraForTokenClassification, ElectraModel, RobertaConfig, RobertaForMaskedLM,
                          RobertaForSequenceClassification, RobertaForTokenClassification, RobertaModel, XLMRobertaConfig,
                          XLMRobertaForMaskedLM, XLMRobertaForSequenceClassification, XLMRobertaModel)


def __getattr__(name):
    if name in ('AutoTokenizer', 'PreTrainedTokenizerFast', 'PreTrainedTokenizerBase', 'BatchEncoding', 'PreTrainedTokenizer'):
        from . import tokenization_utils
        return getattr(tokenization_utils, name)
    if name in ('Adafactor', 'get_scheduler', 'get_linear_schedule_with_warmup', 'get_cosine_schedule_with_warmup',
                'get_constant_schedule', 'get_constant_schedule_with_warmup', 'get_polynomial_decay_schedule_with_warmup'):
        from . import optimization
        return getattr(optimization, name)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')


class BitsAndBytesConfig:
    """Accepted so code written for bitsandbytes runs; from_pretrained refuses to load with it (vectorphile quantizes with
    vectorphile.quantize instead)."""

    def __init__(self, load_in_8bit=False, load_in_4bit=False, **kw):
        self.load_in_8bit, self.load_in_4bit = load_in_8bit, load_in_4bit
        self.__dict__.update(kw)

    def to_dict(self):
        return dict(self.__dict__)


def set_seed(seed):
    import random
    import vectorphile as vp
    random.seed(seed)
    vp.manual_seed(seed)
