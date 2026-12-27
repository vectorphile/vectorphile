"""Tokenizers with transformers' API on vectorphile.tokenizers: AutoTokenizer and PreTrainedTokenizerFast.

A checkpoint's tokenizer.json is read by vectorphile.tokenizers.Tokenizer (byte-identical encodings to Hugging Face's
Rust tokenizers); tokenizer_config.json supplies the special tokens, model_max_length, padding side and chat template.
Calling the tokenizer pads, truncates and returns lists, vectorphile tensors (return_tensors='pt') or arrays ('np').
Checkpoints with only vocab.txt (WordPiece) or vocab.json + merges.txt (byte-level BPE) are converted on load.
"""
import copy
import json
import os

from .configuration_utils import resolve_file, _HUB_KW

VERY_LARGE_INTEGER = int(1e30)
SPECIAL_TOKENS_ATTRIBUTES = ['bos_token', 'eos_token', 'unk_token', 'sep_token', 'pad_token', 'cls_token', 'mask_token']

# tokenizer_class -> (default special tokens, model_input_names)
_BERT = ({'unk_token': '[UNK]', 'sep_token': '[SEP]', 'pad_token': '[PAD]', 'cls_token': '[CLS]', 'mask_token': '[MASK]'},
         ['input_ids', 'token_type_ids', 'attention_mask'])
_ROBERTA = ({'bos_token': '<s>', 'eos_token': '</s>', 'sep_token': '</s>', 'cls_token': '<s>', 'unk_token': '<unk>', 'pad_token': '<pad>',
             'mask_token': '<mask>'}, ['input_ids', 'attention_mask'])
_GPT2 = ({'bos_token': '<|endoftext|>', 'eos_token': '<|endoftext|>', 'unk_token': '<|endoftext|>'}, ['input_ids', 'attention_mask'])
_LLAMA = ({'bos_token': '<s>', 'eos_token': '</s>', 'unk_token': '<unk>'}, ['input_ids', 'attention_mask'])
_CLASSES = {
    'BertTokenizer': _BERT, 'DistilBertTokenizer': _BERT, 'ElectraTokenizer': _BERT,
    'MPNetTokenizer': _BERT, 'RobertaTokenizer': _ROBERTA, 'BartTokenizer': _ROBERTA, 'GPT2Tokenizer': _GPT2, 'CodeGenTokenizer': _GPT2,
    'GPTNeoXTokenizer': ({**_GPT2[0], 'pad_token': '<|padding|>'}, ['input_ids', 'attention_mask']), 'LlamaTokenizer': _LLAMA, 'MistralTokenizer': _LLAMA, 'GemmaTokenizer': ({'bos_token': '<bos>',
    'eos_token': '<eos>', 'unk_token': '<unk>', 'pad_token': '<pad>'}, ['input_ids', 'attention_mask']),
    'Qwen2Tokenizer': ({'unk_token': None, 'eos_token': '<|endoftext|>', 'pad_token': '<|endoftext|>'}, ['input_ids', 'attention_mask']),
    'XLMRobertaTokenizer': (dict(_ROBERTA[0]), ['input_ids', 'attention_mask']),
    'DebertaV2Tokenizer': ({'bos_token': '[CLS]', 'eos_token': '[SEP]', 'unk_token': '[UNK]', 'sep_token': '[SEP]', 'pad_token': '[PAD]',
                            'cls_token': '[CLS]', 'mask_token': '[MASK]'}, ['input_ids', 'token_type_ids', 'attention_mask']),
    'T5Tokenizer': ({'eos_token': '</s>', 'unk_token': '<unk>', 'pad_token': '<pad>'}, ['input_ids', 'attention_mask']),
    'PreTrainedTokenizer': ({}, ['input_ids', 'token_type_ids', 'attention_mask']),
}
# model_type -> tokenizer class, for repositories whose tokenizer_config.json does not name one
_BY_MODEL = {'bert': 'BertTokenizer', 'distilbert': 'BertTokenizer', 'electra': 'BertTokenizer', 'roberta': 'RobertaTokenizer',
             'xlm-roberta': 'XLMRobertaTokenizer', 'gpt2': 'GPT2Tokenizer', 'gpt_neox': 'GPTNeoXTokenizer', 'llama': 'LlamaTokenizer',
             'mistral': 'LlamaTokenizer', 'qwen2': 'Qwen2Tokenizer', 'gemma': 'GemmaTokenizer', 'deberta-v2': 'DebertaV2Tokenizer'}


def _norm_class(name):
    if not name:
        return None
    n = name[:-4] if name.endswith('Fast') else name
    return n


def _tok_content(v):
    if isinstance(v, dict):
        return v.get('content')
    if v is None:
        return None
    return str(v)


class BatchEncoding(dict):
    """The dict the tokenizer returns; keys are also attributes. encodings holds the backend Encoding objects."""

    def __init__(self, data=None, encoding=None, tensor_type=None, n_sequences=None):
        super().__init__(data or {})
        self._encodings = encoding
        self._n_sequences = n_sequences
        if tensor_type:
            self.convert_to_tensors(tensor_type)

    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError:
            raise AttributeError(k) from None

    def __getitem__(self, k):
        if isinstance(k, int):
            return self._encodings[k]
        return super().__getitem__(k)

    @property
    def encodings(self):
        return self._encodings

    def keys(self):
        return super().keys()

    def tokens(self, batch_index=0):
        return self._encodings[batch_index].tokens

    def word_ids(self, batch_index=0):
        return self._encodings[batch_index].word_ids

    def sequence_ids(self, batch_index=0):
        return self._encodings[batch_index].sequence_ids

    def char_to_token(self, batch_or_char_index, char_index=None, sequence_index=0):
        b, c = (0, batch_or_char_index) if char_index is None else (batch_or_char_index, char_index)
        return self._encodings[b].char_to_token(c, sequence_index)

    def token_to_chars(self, batch_or_token_index, token_index=None):
        b, t = (0, batch_or_token_index) if token_index is None else (batch_or_token_index, token_index)
        return self._encodings[b].token_to_chars(t)

    def convert_to_tensors(self, tensor_type):
        import vectorphile as vp
        for k, v in list(self.items()):
            if not isinstance(v, list):
                continue
            rows = v if (v and isinstance(v[0], list)) else [v] if k != 'overflow_to_sample_mapping' else v
            if rows and isinstance(rows[0], list) and len({len(r) for r in rows}) > 1:
                raise ValueError('Unable to create tensor, you should probably activate truncation and/or padding with '
                                 "'padding=True' 'truncation=True' to have batched tensors with the same length.")
            if k == 'offset_mapping':
                arr = vp.tensor([[list(p) for p in r] for r in (v if v and isinstance(v[0], list) else [v])], dtype=vp.long)
            else:
                arr = vp.tensor(v if (v and isinstance(v[0], list)) else [v], dtype=vp.long)
            if str(tensor_type) in ('np', 'numpy'):
                arr = arr._data
            self[k] = arr
        return self

    def to(self, device):
        for k, v in list(self.items()):
            if hasattr(v, 'to'):
                self[k] = v.to(device)
        return self


class PreTrainedTokenizerBase:
    vocab_files_names = {'tokenizer_file': 'tokenizer.json'}
    padding_side = 'right'
    truncation_side = 'right'
    model_input_names = ['input_ids', 'token_type_ids', 'attention_mask']


class PreTrainedTokenizerFast(PreTrainedTokenizerBase):
    """transformers' fast tokenizer over a vectorphile.tokenizers.Tokenizer."""

    def __init__(self, tokenizer_object=None, tokenizer_file=None, tokenizer_class=None, model_input_names=None, **kwargs):
        from vectorphile.tokenizers import Tokenizer
        if tokenizer_object is None:
            if tokenizer_file is None:
                raise ValueError('PreTrainedTokenizerFast needs tokenizer_object or tokenizer_file')
            tokenizer_object = Tokenizer.from_file(tokenizer_file)
        self._tokenizer = tokenizer_object
        self._tokenizer.no_padding()
        self._tokenizer.no_truncation()
        cls_name = _norm_class(tokenizer_class) or 'PreTrainedTokenizer'
        self.tokenizer_class = cls_name
        defaults, names = _CLASSES.get(cls_name, ({}, ['input_ids', 'attention_mask'] if cls_name != 'PreTrainedTokenizer' else
                                                  ['input_ids', 'token_type_ids', 'attention_mask']))
        self.model_input_names = list(model_input_names or kwargs.pop('model_input_names', None) or names)
        self.model_max_length = int(kwargs.pop('model_max_length', None) or VERY_LARGE_INTEGER)
        self.padding_side = kwargs.pop('padding_side', None) or 'right'
        self.truncation_side = kwargs.pop('truncation_side', None) or 'right'
        self.clean_up_tokenization_spaces = bool(kwargs.pop('clean_up_tokenization_spaces', False))
        self.chat_template = kwargs.pop('chat_template', None)
        self.name_or_path = kwargs.pop('name_or_path', '')
        self.split_special_tokens = kwargs.pop('split_special_tokens', False)
        kwargs.pop('added_tokens_decoder', None)
        self._special = {}
        for k in SPECIAL_TOKENS_ATTRIBUTES:
            v = kwargs.pop(k, defaults.get(k)) if k in kwargs else defaults.get(k)
            self._special[k] = _tok_content(v)
        extra = kwargs.pop('additional_special_tokens', None) or kwargs.pop('extra_special_tokens', None) or []
        if isinstance(extra, dict):   # transformers 5: named extra special tokens
            for k, v in extra.items():
                setattr(self, k, _tok_content(v))
            extra = list(extra.values())
        self._additional = [_tok_content(t) for t in extra]
        self.init_kwargs = {k: v for k, v in kwargs.items() if not k.startswith('_')}
        to_add = [t for t in [*self._special.values(), *self._additional] if t and self._tokenizer.token_to_id(t) is None]
        if to_add:
            from vectorphile.tokenizers import AddedToken
            self._tokenizer.add_special_tokens([AddedToken(t, special=True, normalized=False) for t in to_add])

    # ------------------------------------------------------------ special tokens
    def __getattr__(self, name):
        sp = self.__dict__.get('_special')
        if sp is not None:
            if name in SPECIAL_TOKENS_ATTRIBUTES:
                return sp.get(name)
            if name.endswith('_token_id') and name[:-3] in SPECIAL_TOKENS_ATTRIBUTES:
                t = sp.get(name[:-3])
                return None if t is None else self.convert_tokens_to_ids(t)
        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")

    def __setattr__(self, name, value):
        if name in SPECIAL_TOKENS_ATTRIBUTES and '_special' in self.__dict__:
            v = _tok_content(value)
            if v is not None and self._tokenizer.token_to_id(v) is None:
                from vectorphile.tokenizers import AddedToken
                self._tokenizer.add_special_tokens([AddedToken(v, special=True, normalized=False)])
            self._special[name] = v
            return
        if name.endswith('_token_id') and name[:-3] in SPECIAL_TOKENS_ATTRIBUTES and '_special' in self.__dict__:
            self._special[name[:-3]] = None if value is None else self.convert_ids_to_tokens(int(value))
            return
        object.__setattr__(self, name, value)

    @property
    def additional_special_tokens(self):
        return list(self._additional)

    @property
    def additional_special_tokens_ids(self):
        return self.convert_tokens_to_ids(self._additional)

    @property
    def special_tokens_map(self):
        out = {k: v for k, v in self._special.items() if v is not None}
        if self._additional:
            out['additional_special_tokens'] = list(self._additional)
        return out

    @property
    def all_special_tokens(self):
        seen = []
        for t in [*self._special.values(), *self._additional]:
            if t is not None and t not in seen:
                seen.append(t)
        return seen

    @property
    def all_special_ids(self):
        return self.convert_tokens_to_ids(self.all_special_tokens)

    @property
    def backend_tokenizer(self):
        return self._tokenizer

    @property
    def is_fast(self):
        return True

    @property
    def vocab_size(self):
        return self._tokenizer.get_vocab_size(with_added_tokens=False)

    def __len__(self):
        return self._tokenizer.get_vocab_size(with_added_tokens=True)

    def get_vocab(self):
        return self._tokenizer.get_vocab(with_added_tokens=True)

    @property
    def vocab(self):
        return self.get_vocab()

    def get_added_vocab(self):
        return {t.content: i for i, t in self._tokenizer.get_added_tokens_decoder().items()}

    @property
    def added_tokens_decoder(self):
        return dict(self._tokenizer.get_added_tokens_decoder())

    def add_tokens(self, new_tokens, special_tokens=False):
        from vectorphile.tokenizers import AddedToken
        if not isinstance(new_tokens, (list, tuple)):
            new_tokens = [new_tokens]
        toks = [t if isinstance(t, AddedToken) else AddedToken(t, special=special_tokens, normalized=not special_tokens) for t in new_tokens]
        return self._tokenizer.add_special_tokens(toks) if special_tokens else self._tokenizer.add_tokens(toks)

    def add_special_tokens(self, special_tokens_dict, replace_additional_special_tokens=True):
        n = 0
        for k, v in special_tokens_dict.items():
            if k in ('additional_special_tokens', 'extra_special_tokens'):
                vals = [_tok_content(t) for t in v]
                n += self.add_tokens(vals, special_tokens=True)
                self._additional = vals if replace_additional_special_tokens else self._additional + [t for t in vals if t not in self._additional]
            else:
                c = _tok_content(v)
                if self._tokenizer.token_to_id(c) is None:
                    n += self.add_tokens([c], special_tokens=True)
                self._special[k] = c
        return n

    def num_special_tokens_to_add(self, pair=False):
        return self._tokenizer.num_special_tokens_to_add(pair)

    # ------------------------------------------------------------ conversions
    def convert_tokens_to_ids(self, tokens):
        if tokens is None:
            return None
        if isinstance(tokens, str):
            i = self._tokenizer.token_to_id(tokens)
            return i if i is not None else (self._tokenizer.token_to_id(self.unk_token) if self.unk_token else None)
        return [self.convert_tokens_to_ids(t) for t in tokens]

    def convert_ids_to_tokens(self, ids, skip_special_tokens=False):
        if isinstance(ids, int) or (hasattr(ids, 'ndim') and ids.ndim == 0):
            return self._tokenizer.id_to_token(int(ids))
        ids = _as_list(ids)
        special = set(self.all_special_ids) if skip_special_tokens else set()
        return [self._tokenizer.id_to_token(int(i)) for i in ids if int(i) not in special]

    def convert_tokens_to_string(self, tokens):
        return self._tokenizer.decoder.decode(tokens) if self._tokenizer.decoder is not None else ' '.join(tokens)

    def tokenize(self, text, pair=None, add_special_tokens=False, **kwargs):
        return self._tokenizer.encode(text, pair, add_special_tokens=add_special_tokens).tokens

    # ------------------------------------------------------------ encoding
    def _pad_trunc(self, padding, truncation, max_length, stride, pad_to_multiple_of, padding_side, is_batch):
        if padding is True:
            padding = 'longest'
        elif padding is False or padding is None:
            padding = 'do_not_pad'
        if truncation is True:
            truncation = 'longest_first'
        elif truncation is False or truncation is None:
            truncation = 'do_not_truncate' if max_length is None else 'longest_first'
        if truncation != 'do_not_truncate' and max_length is None:
            max_length = self.model_max_length if self.model_max_length < VERY_LARGE_INTEGER else None
            if max_length is None:
                truncation = 'do_not_truncate'
        if padding == 'max_length' and max_length is None:
            max_length = self.model_max_length
        if padding != 'do_not_pad' and self.pad_token is None:
            raise ValueError('Asking to pad but the tokenizer does not have a padding token. Please select a token to use as `pad_token` '
                             '`(tokenizer.pad_token = tokenizer.eos_token e.g.)` or add a new pad token via '
                             "`tokenizer.add_special_tokens({'pad_token': '[PAD]'})`.")
        bt = self._tokenizer
        if truncation == 'do_not_truncate':
            bt.no_truncation()
        else:
            bt.enable_truncation(max_length, stride=stride, strategy=truncation, direction=self.truncation_side)
        if padding == 'do_not_pad':
            bt.no_padding()
        else:
            bt.enable_padding(direction=padding_side or self.padding_side, pad_id=self.pad_token_id, pad_type_id=0, pad_token=self.pad_token,
                              length=max_length if padding == 'max_length' else None, pad_to_multiple_of=pad_to_multiple_of)

    def _convert(self, enc, return_token_type_ids, return_attention_mask, return_overflowing_tokens, return_special_tokens_mask,
                 return_offsets_mapping, return_length):
        if return_token_type_ids is None:
            return_token_type_ids = 'token_type_ids' in self.model_input_names
        if return_attention_mask is None:
            return_attention_mask = 'attention_mask' in self.model_input_names
        encs = enc.overflowing if return_overflowing_tokens else []
        rows = [enc] + list(encs) if return_overflowing_tokens else [enc]
        d = {'input_ids': [e.ids for e in rows]}
        if return_token_type_ids:
            d['token_type_ids'] = [e.type_ids for e in rows]
        if return_attention_mask:
            d['attention_mask'] = [e.attention_mask for e in rows]
        if return_special_tokens_mask:
            d['special_tokens_mask'] = [e.special_tokens_mask for e in rows]
        if return_offsets_mapping:
            d['offset_mapping'] = [[tuple(o) for o in e.offsets] for e in rows]
        if return_length:
            d['length'] = [len(e.ids) for e in rows]
        return d, rows

    def __call__(self, text=None, text_pair=None, text_target=None, add_special_tokens=True, padding=False, truncation=None,
                 max_length=None, stride=0, is_split_into_words=False, pad_to_multiple_of=None, padding_side=None, return_tensors=None,
                 return_token_type_ids=None, return_attention_mask=None, return_overflowing_tokens=False, return_special_tokens_mask=False,
                 return_offsets_mapping=False, return_length=False, verbose=True, **kwargs):
        if text is None and text_target is not None:
            text = text_target
        is_batch = isinstance(text, (list, tuple)) and (not is_split_into_words or (text and isinstance(text[0], (list, tuple))))
        if not is_batch:
            text = [text]
            if text_pair is not None:
                text_pair = [text_pair]
        inputs = list(zip(text, text_pair)) if text_pair is not None else list(text)
        self._pad_trunc(padding, truncation, max_length, stride, pad_to_multiple_of, padding_side, is_batch)
        try:
            encs = self._tokenizer.encode_batch(inputs, is_pretokenized=is_split_into_words, add_special_tokens=add_special_tokens)
        finally:
            self._tokenizer.no_padding()
            self._tokenizer.no_truncation()
        out = {}
        all_rows, mapping = [], []
        for i, e in enumerate(encs):
            d, rows = self._convert(e, return_token_type_ids, return_attention_mask, return_overflowing_tokens, return_special_tokens_mask,
                                    return_offsets_mapping, return_length)
            for k, v in d.items():
                out.setdefault(k, []).extend(v)
            all_rows.extend(rows)
            mapping.extend([i] * len(rows))
        if return_overflowing_tokens:
            out['overflow_to_sample_mapping'] = mapping
        if not is_batch and not return_overflowing_tokens:
            out = {k: v[0] for k, v in out.items()}
        return BatchEncoding(out, all_rows, tensor_type=return_tensors)

    def encode(self, text, text_pair=None, add_special_tokens=True, padding=False, truncation=None, max_length=None, stride=0,
               return_tensors=None, **kwargs):
        r = self(text, text_pair, add_special_tokens=add_special_tokens, padding=padding, truncation=truncation, max_length=max_length,
                 stride=stride, return_tensors=return_tensors, **kwargs)
        return r['input_ids']

    def encode_plus(self, *a, **k):
        return self(*a, **k)

    def batch_encode_plus(self, batch_text_or_text_pairs, **k):
        if batch_text_or_text_pairs and isinstance(batch_text_or_text_pairs[0], (list, tuple)) and not k.get('is_split_into_words'):
            a, b = zip(*batch_text_or_text_pairs)
            return self(list(a), list(b), **k)
        return self(list(batch_text_or_text_pairs), **k)

    def pad(self, encoded_inputs, padding=True, max_length=None, pad_to_multiple_of=None, padding_side=None, return_attention_mask=None,
            return_tensors=None, **kwargs):
        """Pad already-encoded inputs (a dict of lists, or a list of such dicts), as transformers' tokenizer.pad."""
        if isinstance(encoded_inputs, (list, tuple)):
            keys = encoded_inputs[0].keys()
            encoded_inputs = {k: [_as_list(x[k]) for x in encoded_inputs] for k in keys}
        else:
            encoded_inputs = {k: _as_list(v) for k, v in encoded_inputs.items()}
        ids = encoded_inputs['input_ids']
        single = ids and not isinstance(ids[0], list)
        if single:
            encoded_inputs = {k: [v] for k, v in encoded_inputs.items()}
            ids = encoded_inputs['input_ids']
        L = max(len(r) for r in ids) if padding in (True, 'longest') else (max_length or max(len(r) for r in ids))
        if padding in (False, 'do_not_pad'):
            L = None
        if L is not None and pad_to_multiple_of:
            L = -(-L // pad_to_multiple_of) * pad_to_multiple_of
        if return_attention_mask is None:
            return_attention_mask = 'attention_mask' in self.model_input_names
        side = padding_side or self.padding_side
        out = {}
        for k, rows in encoded_inputs.items():
            fill = self.pad_token_id if k == 'input_ids' else 0
            if k == 'labels':
                fill = -100
            res = []
            for r in rows:
                n = (L - len(r)) if L is not None else 0
                res.append(r + [fill] * n if side == 'right' else [fill] * n + r)
            out[k] = res
        if return_attention_mask and 'attention_mask' not in encoded_inputs:
            out['attention_mask'] = []
            for r in ids:
                n = (L - len(r)) if L is not None else 0
                out['attention_mask'].append([1] * len(r) + [0] * n if side == 'right' else [0] * n + [1] * len(r))
        elif 'attention_mask' in encoded_inputs and L is not None:
            pass
        if single:
            out = {k: v[0] for k, v in out.items()}
        return BatchEncoding(out, tensor_type=return_tensors)

    # ------------------------------------------------------------ decoding
    def decode(self, token_ids, skip_special_tokens=False, clean_up_tokenization_spaces=None, **kwargs):
        ids = _as_list(token_ids)
        if ids and isinstance(ids[0], list):
            raise TypeError('decode takes one sequence; use batch_decode for several')
        s = self._tokenizer.decode([int(i) for i in ids], skip_special_tokens=skip_special_tokens)
        clean = self.clean_up_tokenization_spaces if clean_up_tokenization_spaces is None else clean_up_tokenization_spaces
        return self.clean_up_tokenization(s) if clean else s

    def batch_decode(self, sequences, skip_special_tokens=False, clean_up_tokenization_spaces=None, **kwargs):
        return [self.decode(s, skip_special_tokens, clean_up_tokenization_spaces, **kwargs) for s in _as_list(sequences)]

    @staticmethod
    def clean_up_tokenization(s):
        for a, b in ((' .', '.'), (' ?', '?'), (' !', '!'), (' ,', ','), (" ' ", "'"), (" n't", "n't"), (" 'm", "'m"), (" 's", "'s"),
                     (" 've", "'ve"), (" 're", "'re")):
            s = s.replace(a, b)
        return s

    # ------------------------------------------------------------ chat templates
    def get_chat_template(self, chat_template=None, tools=None):
        t = chat_template or self.chat_template
        if isinstance(t, dict):
            t = t.get('tool_use' if tools else 'default') or next(iter(t.values()))
        if isinstance(t, list):
            d = {x['name']: x['template'] for x in t}
            t = d.get('tool_use' if tools else 'default') or next(iter(d.values()))
        if not t:
            raise ValueError('Cannot use apply_chat_template because this tokenizer does not have a chat template.')
        return t

    def apply_chat_template(self, conversation, tools=None, documents=None, chat_template=None, add_generation_prompt=False,
                            continue_final_message=False, tokenize=True, padding=False, truncation=False, max_length=None,
                            return_tensors=None, return_dict=True, return_assistant_tokens_mask=False, tokenizer_kwargs=None, **kwargs):
        from .jinja import render_chat
        tmpl = self.get_chat_template(chat_template, tools)
        batched = bool(conversation) and isinstance(conversation[0], (list, tuple))
        convs = conversation if batched else [conversation]
        texts = []
        for conv in convs:
            msgs = [dict(m) for m in conv]
            s = render_chat(tmpl, messages=msgs, tools=tools, documents=documents, add_generation_prompt=add_generation_prompt,
                            **{**self.special_tokens_map, **kwargs})
            if continue_final_message:
                last = msgs[-1]['content']
                last = last if isinstance(last, str) else ''.join(p.get('text', '') for p in last if isinstance(p, dict))
                i = s.rstrip().rfind(last.strip())
                if i >= 0:
                    s = s[:i + len(last.strip())]
            texts.append(s)
        if not tokenize:
            return texts if batched else texts[0]
        enc = self(texts if batched else texts[0], add_special_tokens=False, padding=padding, truncation=truncation, max_length=max_length,
                   return_tensors=return_tensors, **(tokenizer_kwargs or {}))
        return enc if return_dict else enc['input_ids']

    # ------------------------------------------------------------ files
    def _config_dict(self):
        d = {'tokenizer_class': (self.tokenizer_class or 'PreTrainedTokenizer') + 'Fast' if self.tokenizer_class != 'PreTrainedTokenizer' else
             'PreTrainedTokenizerFast'}
        d.update({k: v for k, v in self._special.items() if v is not None})
        if self._additional:
            d['additional_special_tokens'] = list(self._additional)
        d['model_max_length'] = self.model_max_length
        d['padding_side'] = self.padding_side
        d['truncation_side'] = self.truncation_side
        d['clean_up_tokenization_spaces'] = self.clean_up_tokenization_spaces
        d['model_input_names'] = list(self.model_input_names)
        added = {}
        for i, t in sorted(self._tokenizer.get_added_tokens_decoder().items()):
            added[str(i)] = {'content': t.content, 'lstrip': t.lstrip, 'normalized': t.normalized, 'rstrip': t.rstrip,
                             'single_word': t.single_word, 'special': t.special}
        d['added_tokens_decoder'] = added
        for k, v in self.init_kwargs.items():
            if k not in d and isinstance(v, (str, int, float, bool, type(None), list, dict)):
                d[k] = v
        return d

    def save_pretrained(self, save_directory, legacy_format=None, filename_prefix=None, **kwargs):
        os.makedirs(save_directory, exist_ok=True)
        self._tokenizer.save(os.path.join(save_directory, 'tokenizer.json'))
        cfg = self._config_dict()
        if self.chat_template:
            if isinstance(self.chat_template, str):
                with open(os.path.join(save_directory, 'chat_template.jinja'), 'w', encoding='utf-8', newline='') as f:
                    f.write(self.chat_template)
            else:
                cfg['chat_template'] = self.chat_template
        with open(os.path.join(save_directory, 'tokenizer_config.json'), 'w', encoding='utf-8') as f:
            json.dump(cfg, f, indent=2, ensure_ascii=False)
            f.write('\n')
        with open(os.path.join(save_directory, 'special_tokens_map.json'), 'w', encoding='utf-8') as f:
            json.dump(self.special_tokens_map, f, indent=2, ensure_ascii=False)
            f.write('\n')
        return tuple(os.path.join(save_directory, f) for f in ('tokenizer_config.json', 'special_tokens_map.json', 'tokenizer.json'))

    @classmethod
    def from_pretrained(cls, path, *inputs, **kwargs):
        return AutoTokenizer.from_pretrained(path, *inputs, **kwargs)

    def __repr__(self):
        return (f"{self.tokenizer_class}Fast(name_or_path='{self.name_or_path}', vocab_size={self.vocab_size}, "
                f"model_max_length={self.model_max_length}, padding_side='{self.padding_side}', special_tokens={self.special_tokens_map})")

    def __reduce__(self):
        return _rebuild_tok, (self._tokenizer.to_str(), self._config_dict(), self.chat_template, self.name_or_path)


PreTrainedTokenizer = PreTrainedTokenizerFast


def _rebuild_tok(js, cfg, chat_template, name):
    from vectorphile.tokenizers import Tokenizer
    cfg = dict(cfg)
    cfg.pop('added_tokens_decoder', None)
    cls_name = cfg.pop('tokenizer_class', None)
    return PreTrainedTokenizerFast(tokenizer_object=Tokenizer.from_str(js), tokenizer_class=cls_name, chat_template=chat_template,
                                   name_or_path=name, **cfg)


def _as_list(x):
    if hasattr(x, 'tolist'):
        return x.tolist()
    if isinstance(x, tuple):
        return list(x)
    return x


# ---------------------------------------------------------------- converters for repositories without tokenizer.json
def _from_wordpiece_vocab(vocab_file, cfg):
    from vectorphile.tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors, decoders
    vocab = {}
    with open(vocab_file, encoding='utf-8') as f:
        for i, line in enumerate(f):
            vocab[line.rstrip('\n')] = i
    unk = _tok_content(cfg.get('unk_token')) or '[UNK]'
    tok = Tokenizer(models.WordPiece(vocab, unk_token=unk))
    tok.normalizer = normalizers.BertNormalizer(clean_text=True, handle_chinese_chars=cfg.get('tokenize_chinese_chars', True),
                                                strip_accents=cfg.get('strip_accents'), lowercase=cfg.get('do_lower_case', True))
    tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    cls_, sep = _tok_content(cfg.get('cls_token')) or '[CLS]', _tok_content(cfg.get('sep_token')) or '[SEP]'
    tok.post_processor = processors.TemplateProcessing(single=f'{cls_}:0 $A:0 {sep}:0', pair=f'{cls_}:0 $A:0 {sep}:0 $B:1 {sep}:1',
                                                       special_tokens=[(cls_, vocab[cls_]), (sep, vocab[sep])])
    tok.decoder = decoders.WordPiece(prefix='##')
    return tok


def _from_bpe_files(vocab_file, merges_file, cfg, roberta):
    from vectorphile.tokenizers import Tokenizer, models, pre_tokenizers, processors, decoders
    with open(vocab_file, encoding='utf-8') as f:
        vocab = json.load(f)
    merges = []
    with open(merges_file, encoding='utf-8') as f:
        for line in f:
            line = line.rstrip('\n')
            if line and not line.startswith('#version'):
                merges.append(tuple(line.split(' ')))
    tok = Tokenizer(models.BPE(vocab, merges, dropout=None, continuing_subword_prefix='', end_of_word_suffix='', fuse_unk=False))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=bool(cfg.get('add_prefix_space', False)))
    tok.decoder = decoders.ByteLevel()
    if roberta:
        cls_, sep = _tok_content(cfg.get('cls_token')) or '<s>', _tok_content(cfg.get('sep_token')) or '</s>'
        tok.post_processor = processors.RobertaProcessing((sep, vocab[sep]), (cls_, vocab[cls_]), trim_offsets=cfg.get('trim_offsets', True),
                                                          add_prefix_space=bool(cfg.get('add_prefix_space', False)))
    else:
        tok.post_processor = processors.ByteLevel(trim_offsets=False)
    return tok


class AutoTokenizer:
    def __init__(self):
        raise EnvironmentError('AutoTokenizer is created with AutoTokenizer.from_pretrained(path)')

    @classmethod
    def from_pretrained(cls, path, *inputs, use_fast=True, trust_remote_code=None, **kwargs):
        hub = {k: kwargs.pop(k) for k in list(kwargs) if k in _HUB_KW}
        path = os.fspath(path)
        cfg = {}
        f = resolve_file(path, 'tokenizer_config.json', missing_ok=True, **hub)
        if f:
            with open(f, encoding='utf-8') as fh:
                cfg = json.load(fh)
        sm = resolve_file(path, 'special_tokens_map.json', missing_ok=True, **hub)
        if sm:
            with open(sm, encoding='utf-8') as fh:
                for k, v in json.load(fh).items():
                    cfg.setdefault(k, v)
        if not cfg.get('chat_template'):
            ct = resolve_file(path, 'chat_template.jinja', missing_ok=True, **hub)
            if ct:
                with open(ct, encoding='utf-8', newline='') as fh:
                    cfg['chat_template'] = fh.read()
            else:
                cj = resolve_file(path, 'chat_template.json', missing_ok=True, **hub)
                if cj:
                    with open(cj, encoding='utf-8') as fh:
                        cfg['chat_template'] = json.load(fh).get('chat_template')
        tcls = _norm_class(cfg.get('tokenizer_class'))
        model_type = None
        if not tcls or tcls in ('PreTrainedTokenizer',):
            try:
                mc = resolve_file(path, 'config.json', missing_ok=True, **hub)
                if mc:
                    with open(mc, encoding='utf-8') as fh:
                        model_type = json.load(fh).get('model_type')
            except Exception:
                model_type = None
            tcls = tcls or _BY_MODEL.get(model_type)
        from vectorphile.tokenizers import Tokenizer
        tj = resolve_file(path, 'tokenizer.json', missing_ok=True, **hub)
        if tj:
            backend = Tokenizer.from_file(tj)
        else:
            vf = resolve_file(path, 'vocab.txt', missing_ok=True, **hub)
            if vf:
                backend = _from_wordpiece_vocab(vf, cfg)
            else:
                vj = resolve_file(path, 'vocab.json', missing_ok=True, **hub)
                mg = resolve_file(path, 'merges.txt', missing_ok=True, **hub) if vj else None
                if vj and mg:
                    backend = _from_bpe_files(vj, mg, cfg, roberta=tcls in ('RobertaTokenizer', 'BartTokenizer'))
                else:
                    raise OSError(f'{path} has no tokenizer.json, vocab.txt or vocab.json + merges.txt; sentencepiece-only tokenizers '
                                  'are not available in vectorphile yet')
        cfg.update(kwargs)
        cfg.pop('tokenizer_class', None)
        cfg.pop('auto_map', None)
        for k in ('tokenizer_file', 'vocab_file', 'merges_file', 'name_or_path'):
            cfg.pop(k, None)
        if isinstance(cfg.get('model_max_length'), float) or (cfg.get('model_max_length') or 0) > VERY_LARGE_INTEGER:
            cfg['model_max_length'] = VERY_LARGE_INTEGER
        return PreTrainedTokenizerFast(tokenizer_object=backend, tokenizer_class=tcls, name_or_path=path, **cfg)

    @staticmethod
    def register(*a, **k):
        pass
