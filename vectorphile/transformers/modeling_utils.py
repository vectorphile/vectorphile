"""PreTrainedModel: loading and saving Hugging Face checkpoints with vectorphile modules, as transformers.PreTrainedModel.

from_pretrained reads config.json and the weights (model.safetensors, sharded safetensors with an index, or
pytorch_model.bin) from a directory or the Hub, maps old names (LayerNorm gamma/beta, with or without the base model
prefix), ties the input and output embeddings when the config says so, and reports the weights it had to initialize.
save_pretrained writes the same files transformers writes, so a model saved here loads in transformers and back.
"""
import json
import math
import os
import re
import warnings

import vectorphile as vp
import vectorphile.nn as nn

from .configuration_utils import PretrainedConfig, resolve_file, _HUB_KW
from .generation import GenerationConfig, GENERATION_CONFIG_NAME

SAFE_WEIGHTS_NAME = 'model.safetensors'
SAFE_WEIGHTS_INDEX_NAME = 'model.safetensors.index.json'
WEIGHTS_NAME = 'pytorch_model.bin'
WEIGHTS_INDEX_NAME = 'pytorch_model.bin.index.json'

_NO_INIT = [False]   # set while from_pretrained builds a model whose weights are about to be read

_DTYPES = {'float32': 'float32', 'float': 'float32', 'float16': 'float16', 'half': 'float16', 'bfloat16': 'bfloat16', 'float64': 'float64'}


def _dtype_name(d):
    if d is None:
        return None
    s = str(d).replace('torch.', '').replace('vectorphile.', '')
    return _DTYPES.get(s, s)


class PreTrainedModel(nn.Module):
    config_class = PretrainedConfig
    base_model_prefix = ''
    main_input_name = 'input_ids'
    _tied_weights_keys = []
    _keys_to_ignore_on_load_unexpected = []
    _keys_to_ignore_on_load_missing = []
    _no_split_modules = []
    supports_gradient_checkpointing = True
    _supports_cache = True

    def __init__(self, config, *args, **kwargs):
        super().__init__()
        self.config = config
        self.name_or_path = config.name_or_path
        self.generation_config = GenerationConfig.from_model_config(config) if self.can_generate() else None
        self.gradient_checkpointing = False

    def can_generate(self):
        return False

    # ------------------------------------------------------------ init and tying
    def _init_weights(self, module):
        std = getattr(self.config, 'initializer_range', 0.02)
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, 0.0, std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, 0.0, std)
            if getattr(module, 'padding_idx', None) is not None:
                with vp.no_grad():
                    module.weight[module.padding_idx] = 0.0
        elif isinstance(module, nn.LayerNorm):
            if getattr(module, 'weight', None) is not None:
                nn.init.ones_(module.weight)
            if getattr(module, 'bias', None) is not None:
                nn.init.zeros_(module.bias)
        elif type(module).__name__.endswith('RMSNorm') and getattr(module, 'weight', None) is not None:
            nn.init.ones_(module.weight)

    def init_weights(self):
        if not _NO_INIT[0]:
            for m in self.modules():
                self._init_weights(m)
        self.tie_weights()

    def post_init(self):
        self.init_weights()

    def get_input_embeddings(self):
        base = getattr(self, self.base_model_prefix, None) if self.base_model_prefix else None
        if base is not None and base is not self:
            return base.get_input_embeddings()
        raise NotImplementedError

    def set_input_embeddings(self, value):
        base = getattr(self, self.base_model_prefix, None) if self.base_model_prefix else None
        if base is not None and base is not self:
            return base.set_input_embeddings(value)
        raise NotImplementedError

    def get_output_embeddings(self):
        return None

    def set_output_embeddings(self, new):
        raise NotImplementedError

    @property
    def base_model(self):
        return getattr(self, self.base_model_prefix, self)

    def tie_weights(self):
        out = self.get_output_embeddings()
        if out is not None and getattr(self.config, 'tie_word_embeddings', True):
            inp = self.get_input_embeddings()
            out.weight = inp.weight

    def _tied(self):
        out = self.get_output_embeddings()
        try:
            inp = self.get_input_embeddings()
        except NotImplementedError:
            return False
        return out is not None and out.weight is inp.weight

    def resize_token_embeddings(self, new_num_tokens=None, pad_to_multiple_of=None, mean_resizing=True):
        old = self.get_input_embeddings()
        if new_num_tokens is None:
            return old
        if pad_to_multiple_of:
            new_num_tokens = int(math.ceil(new_num_tokens / pad_to_multiple_of) * pad_to_multiple_of)
        n0, d = old.weight.shape
        if new_num_tokens == n0:
            return old
        tied = self._tied()
        new = nn.Embedding(new_num_tokens, d, padding_idx=old.padding_idx if getattr(old, 'padding_idx', None) is not None and old.padding_idx < new_num_tokens else None)
        k = min(n0, new_num_tokens)
        with vp.no_grad():
            w = old.weight.detach()
            if new_num_tokens > n0 and mean_resizing:   # new rows drawn around the old mean, as transformers does
                mu = w.mean(0, keepdim=True)
                fill = mu.expand(new_num_tokens - n0, d) + vp.randn(new_num_tokens - n0, d) * (w.std(0, keepdim=True) * 1e-2 + 1e-5)
                new.weight.copy_(vp.cat([w[:k], fill], 0))
            else:
                self._init_weights(new)
                new.weight[:k] = w[:k]
        self.set_input_embeddings(new)
        out = self.get_output_embeddings()
        if out is not None and not tied:
            lin = nn.Linear(out.weight.shape[1], new_num_tokens, bias=out.bias is not None)
            self._init_weights(lin)
            with vp.no_grad():
                lin.weight[:k] = out.weight.detach()[:k]
                if out.bias is not None:
                    lin.bias[:k] = out.bias.detach()[:k]
            self.set_output_embeddings(lin)
        self.config.vocab_size = new_num_tokens
        self.tie_weights()
        return self.get_input_embeddings()

    # ------------------------------------------------------------ helpers transformers offers
    def num_parameters(self, only_trainable=False, exclude_embeddings=False):
        emb = set()
        if exclude_embeddings:
            emb = {id(m.weight) for m in self.modules() if isinstance(m, nn.Embedding)}
        return sum(p.numel() for p in self.parameters() if (p.requires_grad or not only_trainable) and id(p) not in emb)

    def get_memory_footprint(self, return_buffers=True):
        n = sum(p.numel() * p.element_size() for p in self.parameters())
        if return_buffers:
            n += sum(b.numel() * b.element_size() for b in self.buffers())
        return n

    @property
    def dtype(self):
        for p in self.parameters():
            return p.dtype
        return vp.float32

    @property
    def device(self):
        for p in self.parameters():
            return p.device
        return vp.device('cpu')

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        self.gradient_checkpointing = True
        for m in self.modules():
            if hasattr(m, 'gradient_checkpointing'):
                m.gradient_checkpointing = True

    def gradient_checkpointing_disable(self):
        for m in self.modules():
            if hasattr(m, 'gradient_checkpointing'):
                m.gradient_checkpointing = False

    @property
    def is_gradient_checkpointing(self):
        return self.gradient_checkpointing

    def enable_input_require_grads(self):
        def hook(module, inp, out):
            out.requires_grad_(True)
        self._require_grads_hook = self.get_input_embeddings().register_forward_hook(hook)

    def disable_input_require_grads(self):
        h = getattr(self, '_require_grads_hook', None)
        if h is not None:
            h.remove()

    def warnings_issued(self):
        return {}

    # ------------------------------------------------------------ saving
    def save_pretrained(self, save_directory, is_main_process=True, state_dict=None, safe_serialization=True, max_shard_size='5GB',
                        **kwargs):
        from vectorphile import safetensors as st
        os.makedirs(save_directory, exist_ok=True)
        self.config.architectures = [type(self).__name__]
        self.config.dtype = _dtype_name(self.dtype)
        self.config.save_pretrained(save_directory)
        if self.generation_config is not None and self.can_generate():
            self.generation_config.save_pretrained(save_directory)
        sd = state_dict if state_dict is not None else self._state_tensors()
        if state_dict is None and self._tied():
            for k in self._tied_weights_keys:
                sd.pop(k, None)
        limit = _parse_size(max_shard_size)
        shards, cur, size = [], {}, 0
        for k in sorted(sd):
            t = sd[k]
            n = t.numel() * t.element_size() if hasattr(t, 'element_size') else 0
            if cur and size + n > limit:
                shards.append(cur)
                cur, size = {}, 0
            cur[k] = t
            size += n
        shards.append(cur)
        for f in os.listdir(save_directory):   # weights of an earlier save would be read too
            if re.fullmatch(r'model(-\d{5}-of-\d{5})?\.safetensors(\.index\.json)?', f):
                os.remove(os.path.join(save_directory, f))
        if len(shards) == 1:
            st.save_file(shards[0], os.path.join(save_directory, SAFE_WEIGHTS_NAME), metadata={'format': 'pt'})
        else:
            wm, total = {}, 0
            for i, sh in enumerate(shards):
                name = f'model-{i + 1:05d}-of-{len(shards):05d}.safetensors'
                st.save_file(sh, os.path.join(save_directory, name), metadata={'format': 'pt'})
                for k, t in sh.items():
                    wm[k] = name
                    total += t.numel() * t.element_size()
            with open(os.path.join(save_directory, SAFE_WEIGHTS_INDEX_NAME), 'w', encoding='utf-8') as f:
                json.dump({'metadata': {'total_size': total}, 'weight_map': wm}, f, indent=2)

    def _state_tensors(self):
        """Parameters and persistent buffers by name, without copies."""
        return dict(self.state_dict(keep_vars=True))

    # ------------------------------------------------------------ loading
    @classmethod
    def from_config(cls, config, **kwargs):
        return cls._from_config(config, **kwargs)

    @classmethod
    def _from_config(cls, config, dtype=None, torch_dtype=None, **kwargs):
        m = cls(config, **kwargs)
        d = _dtype_name(dtype or torch_dtype)
        if d and d not in ('auto', 'float32'):
            m._cast_params(d)
        return m

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *model_args, config=None, state_dict=None, dtype=None, torch_dtype=None,
                        ignore_mismatched_sizes=False, output_loading_info=False, device_map=None, quantization_config=None,
                        attn_implementation=None, low_cpu_mem_usage=None, trust_remote_code=None, use_safetensors=None, **kwargs):
        if quantization_config is not None or kwargs.pop('load_in_4bit', False) or kwargs.pop('load_in_8bit', False):
            raise NotImplementedError('Loading a model quantized with bitsandbytes is not available in vectorphile; load it in full precision.')
        path = pretrained_model_name_or_path
        hub = {k: kwargs.pop(k) for k in list(kwargs) if k in _HUB_KW}
        if config is None:
            from .auto import AutoConfig
            config = AutoConfig.from_pretrained(path, **hub)
        elif isinstance(config, (str, os.PathLike)):
            from .auto import AutoConfig
            config = AutoConfig.from_pretrained(config, **hub)
        else:
            import copy
            config = copy.deepcopy(config)
        rest = {}
        for k, v in kwargs.items():
            if k == 'num_labels':
                config.num_labels = v
            elif hasattr(config, k) or k in ('id2label', 'label2id', 'problem_type', 'pad_token_id', 'classifier_dropout'):
                setattr(config, k, {int(a): b for a, b in v.items()} if k == 'id2label' else v)
            else:
                rest[k] = v
        config.name_or_path = str(path)
        if state_dict is None:
            state_dict = load_checkpoint(path, use_safetensors=use_safetensors, **hub)
        _NO_INIT[0] = True
        try:
            model = cls(config, *model_args, **rest)
        finally:
            _NO_INIT[0] = False
        info = model._load_pretrained(state_dict, ignore_mismatched_sizes)
        if info['missing_keys'] or info['mismatched_keys']:   # initialize what the checkpoint did not provide
            fresh = set(info['missing_keys']) | {model._fix_key(k, model._state_tensors()) for k, _, _ in info['mismatched_keys']}
            for name, mod in model.named_modules():
                own = [f'{name}.{p}' if name else p for p, t in mod._parameters.items() if t is not None]
                if own and all(k in fresh for k in own):
                    model._init_weights(mod)
            model.tie_weights()
        d = _dtype_name(dtype or torch_dtype)
        if d and d not in ('auto', 'float32'):
            model._cast_params(d)
        try:
            model.generation_config = GenerationConfig.from_pretrained(path, **hub) if model.can_generate() else None
        except Exception:
            pass
        model.eval()
        if device_map not in (None, 'auto', 'cpu', {'': 'cpu'}) and isinstance(device_map, (str, int)):
            model.to(device_map)
        return (model, info) if output_loading_info else model

    def _fix_key(self, k, own):
        if k in own:
            return k
        k2 = k.replace('.gamma', '.weight').replace('.beta', '.bias') if ('LayerNorm' in k or 'layer_norm' in k or 'norm' in k) else k
        if k2 in own:
            return k2
        p = self.base_model_prefix
        for cand in (k2, k):
            if p and cand.startswith(p + '.') and cand[len(p) + 1:] in own:
                return cand[len(p) + 1:]
            if p and f'{p}.{cand}' in own:
                return f'{p}.{cand}'
        return None

    def _load_pretrained(self, state_dict, ignore_mismatched_sizes=False):
        own = self._state_tensors()
        loaded, unexpected, mismatched = set(), [], []
        for k, v in state_dict.items():
            name = self._fix_key(k, own)
            if name is None:
                if not any(re.search(p, k) for p in self._keys_to_ignore_on_load_unexpected):
                    unexpected.append(k)
                continue
            t = own[name]
            nd = v._data if isinstance(v, vp.Tensor) else v
            if tuple(nd.shape) != tuple(t.shape):
                if ignore_mismatched_sizes:
                    mismatched.append((k, tuple(nd.shape), tuple(t.shape)))
                    continue
                raise ValueError(f'{k}: the checkpoint has shape {tuple(nd.shape)}, the model expects {tuple(t.shape)} '
                                 '(pass ignore_mismatched_sizes=True to initialize it instead)')
            if str(nd.dtype) != str(t._data.dtype):
                nd = nd.astype(str(t._data.dtype))
            t._data = nd
            loaded.add(name)
        self.tie_weights()
        tied = {k for k in self._tied_weights_keys} if self._tied() else set()
        missing = [k for k in own if k not in loaded and k not in tied and not any(re.search(p, k) for p in self._keys_to_ignore_on_load_missing)]
        if missing:
            warnings.warn(f'Some weights of {type(self).__name__} were not initialized from the checkpoint and are newly initialized: '
                          f'{missing[:8]}{" ..." if len(missing) > 8 else ""}. You should probably train this model on a down-stream task.')
        return {'missing_keys': missing, 'unexpected_keys': unexpected, 'mismatched_keys': mismatched, 'error_msgs': []}


def _parse_size(s):
    if isinstance(s, int):
        return s
    m = re.fullmatch(r'\s*([\d.]+)\s*([KMG]?)I?B\s*', str(s).upper())
    if not m:
        raise ValueError(f'max_shard_size {s!r} is not like "5GB"')
    return int(float(m.group(1)) * {'': 1, 'K': 2 ** 10, 'M': 2 ** 20, 'G': 2 ** 30}[m.group(2)])


def load_checkpoint(path, use_safetensors=None, **hub):
    """Every tensor of a checkpoint (one file or shards) as a dict name -> vectorphile Tensor."""
    from vectorphile import safetensors as st
    order = [(SAFE_WEIGHTS_NAME, False, True), (SAFE_WEIGHTS_INDEX_NAME, True, True), (WEIGHTS_NAME, False, False), (WEIGHTS_INDEX_NAME, True, False)]
    if use_safetensors is True:
        order = [o for o in order if o[2]]
    elif use_safetensors is False:
        order = [o for o in order if not o[2]]
    for fname, is_index, safe in order:
        f = resolve_file(path, fname, missing_ok=True, **hub)
        if f is None:
            continue
        files = [f]
        if is_index:
            with open(f, encoding='utf-8') as fh:
                names = sorted(set(json.load(fh)['weight_map'].values()))
            files = [resolve_file(path, n, **hub) for n in names]
        out = {}
        for x in files:
            if safe:
                out.update(st.load_file(x))
            else:
                obj = vp.load(x, map_location='cpu', weights_only=True)
                out.update(obj.get('state_dict', obj) if isinstance(obj, dict) else obj)
        return out
    raise OSError(f'{path} has no model weights (looked for {", ".join(o[0] for o in order)})')
