"""Model configurations: the config.json of a Hugging Face checkpoint as an object, as transformers.PretrainedConfig.

Every key of config.json becomes an attribute; unknown keys are kept and written back by save_pretrained, so a config
read here and saved again is the same file. Each model family subclasses PretrainedConfig with its defaults and the
attribute_map aliases transformers uses (n_embd -> hidden_size and so on).
"""
import copy
import json
import os

CONFIG_NAME = 'config.json'


class PretrainedConfig:
    model_type = ''
    attribute_map = {}
    keys_to_ignore_at_inference = []
    defaults = {}
    # what every config has, with transformers' defaults
    _common = dict(return_dict=True, output_hidden_states=False, output_attentions=False, torchscript=False, dtype=None,
                   tie_word_embeddings=True, is_encoder_decoder=False, is_decoder=False, add_cross_attention=False, architectures=None,
                   finetuning_task=None, id2label=None, label2id=None, problem_type=None, bos_token_id=None, pad_token_id=None,
                   eos_token_id=None, sep_token_id=None, decoder_start_token_id=None, use_cache=True, chunk_size_feed_forward=0,
                   classifier_dropout=None)

    def __init__(self, **kwargs):
        num_labels = kwargs.pop('num_labels', None)
        if 'torch_dtype' in kwargs and 'dtype' not in kwargs:
            kwargs['dtype'] = kwargs.pop('torch_dtype')
        kwargs.pop('transformers_version', None)
        vals = {**self._common, **type(self).defaults, **{self.attribute_map.get(k, k): v for k, v in kwargs.items()}}
        for k, v in vals.items():
            object.__setattr__(self, k, copy.deepcopy(v))
        if self.id2label is not None:
            self.id2label = {int(k): v for k, v in self.id2label.items()}
            if num_labels is not None and len(self.id2label) != num_labels:
                self.id2label = None
        if self.id2label is None:
            self.num_labels = 2 if num_labels is None else num_labels
        if self.label2id is None:
            self.label2id = {v: k for k, v in self.id2label.items()}
        self._user_keys = set(kwargs) - {'dtype'}

    # attribute aliases (n_embd <-> hidden_size)
    def __setattr__(self, key, value):
        object.__setattr__(self, type(self).attribute_map.get(key, key), value)

    def __getattr__(self, key):
        amap = type(self).attribute_map
        if key in amap:
            return getattr(self, amap[key])
        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{key}'")

    @property
    def num_labels(self):
        return len(self.id2label)

    @num_labels.setter
    def num_labels(self, n):
        if self.id2label is None or len(self.id2label) != n:
            object.__setattr__(self, 'id2label', {i: f'LABEL_{i}' for i in range(n)})
            object.__setattr__(self, 'label2id', {f'LABEL_{i}': i for i in range(n)})

    @property
    def use_return_dict(self):
        return self.return_dict

    @property
    def name_or_path(self):
        return self.__dict__.get('_name_or_path', '')

    @name_or_path.setter
    def name_or_path(self, v):
        object.__setattr__(self, '_name_or_path', str(v))

    def get_text_config(self, *a, **k):
        return self

    def to_dict(self):
        out = {}
        for k, v in self.__dict__.items():
            if k.startswith('_') and k != '_name_or_path':
                continue
            if k == '_user_keys':
                continue
            out[k] = copy.deepcopy(v)
        out['model_type'] = self.model_type
        if out.get('dtype') is not None and not isinstance(out['dtype'], str):
            out['dtype'] = str(out['dtype']).replace('torch.', '').replace('vectorphile.', '')
        if out.get('id2label') is not None:
            out['id2label'] = {str(k): v for k, v in out['id2label'].items()}
        return out

    def to_diff_dict(self):
        base = type(self)().to_dict()
        d = self.to_dict()
        keep = {'model_type', 'architectures', 'dtype'}
        return {k: v for k, v in d.items() if k in keep or k not in base or base[k] != v}

    def to_json_string(self, use_diff=True):
        d = self.to_diff_dict() if use_diff else self.to_dict()
        d.pop('_name_or_path', None)
        try:
            from vectorphile.transformers import __version__ as v
        except ImportError:
            v = '0'
        d['transformers_version'] = v
        return json.dumps(dict(sorted(d.items())), indent=2, sort_keys=True) + '\n'

    def save_pretrained(self, save_directory, **kwargs):
        os.makedirs(save_directory, exist_ok=True)
        with open(os.path.join(save_directory, CONFIG_NAME), 'w', encoding='utf-8') as f:
            f.write(self.to_json_string())

    def update(self, d):
        for k, v in d.items():
            setattr(self, k, v)

    @classmethod
    def from_dict(cls, d, **kwargs):
        d = dict(d)
        d.pop('model_type', None)
        d.update(kwargs)
        return cls(**d)

    @classmethod
    def get_config_dict(cls, path, **kwargs):
        f = resolve_file(path, CONFIG_NAME, **kwargs)
        with open(f, encoding='utf-8') as fh:
            return json.load(fh)

    @classmethod
    def from_pretrained(cls, path, **kwargs):
        hub = {k: kwargs.pop(k) for k in list(kwargs) if k in _HUB_KW}
        d = cls.get_config_dict(path, **hub)
        cfg = cls.from_dict(d, **kwargs)
        cfg.name_or_path = path
        return cfg

    @classmethod
    def from_json_file(cls, f):
        with open(f, encoding='utf-8') as fh:
            return cls.from_dict(json.load(fh))

    def __eq__(self, other):
        return isinstance(other, PretrainedConfig) and self.to_dict() == other.to_dict()

    def __repr__(self):
        return f'{type(self).__name__} {self.to_json_string(use_diff=False)}'


_HUB_KW = ('revision', 'token', 'cache_dir', 'local_files_only', 'subfolder', 'force_download', 'use_auth_token', 'trust_remote_code',
           'proxies', 'resume_download')


def resolve_file(path, filename, revision=None, token=None, cache_dir=None, local_files_only=False, subfolder='', missing_ok=False, **_):
    """The local path of filename in a directory or a Hub repository (downloaded to the HF cache); None if missing_ok and absent."""
    path = os.fspath(path)
    if os.path.isdir(path):
        f = os.path.join(path, subfolder or '', filename)
        if os.path.isfile(f):
            return f
        if missing_ok:
            return None
        raise OSError(f'{path} does not contain a file named {filename}')
    from vectorphile import hub
    try:
        return hub.hf_hub_download(path, filename, revision=revision, token=token, cache_dir=cache_dir, subfolder=subfolder or None,
                                   local_files_only=local_files_only)
    except Exception as e:
        if missing_ok and _is_missing(e):
            return None
        raise


def _is_missing(e):
    s = str(e)
    return isinstance(e, (FileNotFoundError, KeyError)) or '404' in s or 'not found' in s.lower() or 'EntryNotFound' in type(e).__name__
