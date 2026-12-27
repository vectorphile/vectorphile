"""Hugging Face PEFT's API on vectorphile: get_peft_model, PeftModel and the adapter configs, file-compatible with peft.

Adapters train and run on vectorphile.transformers models; save_pretrained writes adapter_config.json and
adapter_model.safetensors with peft's key names, so an adapter trained here loads in peft and the other way round.
Methods: LoRA (with rsLoRA, DoRA, PiSSA and OLoRA initialisation), AdaLoRA, LoHa, LoKr, VeRA, (IA)^3, OFT, BOFT,
FourierFT, LayerNorm tuning, prompt tuning, prefix tuning and P-tuning.
"""
import contextlib
import copy
import enum
import json
import math
import os
import re

import vectorphile as vp
import vectorphile.nn as nn
import vectorphile.nn.functional as F

CONFIG_NAME = 'adapter_config.json'
SAFETENSORS_WEIGHTS_NAME = 'adapter_model.safetensors'
WEIGHTS_NAME = 'adapter_model.bin'


class PeftType(str, enum.Enum):
    LORA = 'LORA'
    ADALORA = 'ADALORA'
    LOHA = 'LOHA'
    LOKR = 'LOKR'
    VERA = 'VERA'
    IA3 = 'IA3'
    OFT = 'OFT'
    BOFT = 'BOFT'
    FOURIERFT = 'FOURIERFT'
    LN_TUNING = 'LN_TUNING'
    PROMPT_TUNING = 'PROMPT_TUNING'
    PREFIX_TUNING = 'PREFIX_TUNING'
    P_TUNING = 'P_TUNING'


class TaskType(str, enum.Enum):
    SEQ_CLS = 'SEQ_CLS'
    SEQ_2_SEQ_LM = 'SEQ_2_SEQ_LM'
    CAUSAL_LM = 'CAUSAL_LM'
    TOKEN_CLS = 'TOKEN_CLS'
    QUESTION_ANS = 'QUESTION_ANS'
    FEATURE_EXTRACTION = 'FEATURE_EXTRACTION'


# ================================================================ configs
class PeftConfig:
    peft_type = None
    is_prompt_learning = False
    _defaults = dict(task_type=None, inference_mode=False, base_model_name_or_path=None, revision=None, auto_mapping=None,
                     modules_to_save=None)
    _own = {}

    def __init__(self, **kwargs):
        kwargs.pop('peft_type', None)
        kwargs.pop('peft_version', None)
        vals = {**self._defaults, **type(self)._own}
        for k, v in kwargs.items():
            vals[k] = v
        for k, v in vals.items():
            setattr(self, k, copy.deepcopy(v))
        if isinstance(self.task_type, TaskType):
            self.task_type = self.task_type.value
        if isinstance(getattr(self, 'target_modules', None), (list, tuple, set)):
            self.target_modules = sorted(set(self.target_modules)) if not isinstance(self.target_modules, list) else list(self.target_modules)

    def to_dict(self):
        d = {k: copy.deepcopy(v) for k, v in self.__dict__.items() if not k.startswith('_')}
        d['peft_type'] = self.peft_type.value
        for k, v in d.items():
            if isinstance(v, set):
                d[k] = sorted(v)
            elif isinstance(v, enum.Enum):
                d[k] = v.value
        return d

    def save_pretrained(self, save_directory, **kwargs):
        os.makedirs(save_directory, exist_ok=True)
        d = self.to_dict()
        d['peft_version'] = '0.22.0'
        with open(os.path.join(save_directory, CONFIG_NAME), 'w', encoding='utf-8') as f:
            json.dump(d, f, indent=2, sort_keys=True)

    @classmethod
    def from_pretrained(cls, path, subfolder=None, **kwargs):
        from vectorphile.transformers.configuration_utils import resolve_file, _HUB_KW
        hub = {k: kwargs.pop(k) for k in list(kwargs) if k in _HUB_KW}
        f = resolve_file(path, CONFIG_NAME, subfolder=subfolder or '', **hub)
        with open(f, encoding='utf-8') as fh:
            d = json.load(fh)
        d.update(kwargs)
        klass = _CONFIGS[d['peft_type']] if cls is PeftConfig else cls
        known = set(klass._defaults) | set(klass._own)
        return klass(**{k: v for k, v in d.items() if k in known})

    def __repr__(self):
        return f'{type(self).__name__}({", ".join(f"{k}={v!r}" for k, v in self.to_dict().items())})'


_TUNER = dict(target_modules=None, exclude_modules=None, layers_to_transform=None, layers_pattern=None)


class LoraConfig(PeftConfig):
    peft_type = PeftType.LORA
    _own = dict(_TUNER, r=8, lora_alpha=8, lora_dropout=0.0, fan_in_fan_out=False, bias='none', use_rslora=False, use_dora=False,
                init_lora_weights=True, rank_pattern={}, alpha_pattern={}, lora_bias=False)


class AdaLoraConfig(LoraConfig):
    peft_type = PeftType.ADALORA
    _own = dict(LoraConfig._own, target_r=8, init_r=12, tinit=0, tfinal=0, deltaT=1, beta1=0.85, beta2=0.85, orth_reg_weight=0.5,
                total_step=None)


class LoHaConfig(PeftConfig):
    peft_type = PeftType.LOHA
    _own = dict(_TUNER, r=8, alpha=8, rank_dropout=0.0, module_dropout=0.0, use_effective_conv2d=False, init_weights=True,
                rank_pattern={}, alpha_pattern={})


class LoKrConfig(PeftConfig):
    peft_type = PeftType.LOKR
    _own = dict(_TUNER, r=8, alpha=8, rank_dropout=0.0, module_dropout=0.0, use_effective_conv2d=False, decompose_both=False,
                decompose_factor=-1, rank_dropout_scale=False, init_weights=True, rank_pattern={}, alpha_pattern={})


class VeraConfig(PeftConfig):
    peft_type = PeftType.VERA
    _own = dict(_TUNER, r=256, projection_prng_key=0, save_projection=True, vera_dropout=0.0, d_initial=0.1, fan_in_fan_out=False,
                bias='none', init_weights=True)


class IA3Config(PeftConfig):
    peft_type = PeftType.IA3
    _own = dict(_TUNER, feedforward_modules=None, fan_in_fan_out=False, init_ia3_weights=True)


class OFTConfig(PeftConfig):
    peft_type = PeftType.OFT
    _own = dict(_TUNER, r=0, oft_block_size=32, module_dropout=0.0, fan_in_fan_out=False, bias='none', init_weights=True, coft=False,
                eps=6e-5, block_share=False, use_cayley_neumann=True, num_cayley_neumann_terms=5)


class BOFTConfig(PeftConfig):
    peft_type = PeftType.BOFT
    _own = dict(_TUNER, boft_block_size=4, boft_block_num=0, boft_n_butterfly_factor=1, boft_dropout=0.0, fan_in_fan_out=False,
                bias='none', init_weights=True)


class FourierFTConfig(PeftConfig):
    peft_type = PeftType.FOURIERFT
    _own = dict(_TUNER, n_frequency=1000, scaling=150.0, random_loc_seed=777, fan_in_fan_out=False, bias='none', n_frequency_pattern={},
                init_weights=False)


class LNTuningConfig(PeftConfig):
    peft_type = PeftType.LN_TUNING
    _own = dict(target_modules=None, exclude_modules=None)


class PromptLearningConfig(PeftConfig):
    is_prompt_learning = True
    _own = dict(num_virtual_tokens=None, token_dim=None, num_transformer_submodules=None, num_attention_heads=None, num_layers=None)


class PromptTuningConfig(PromptLearningConfig):
    peft_type = PeftType.PROMPT_TUNING
    _own = dict(PromptLearningConfig._own, prompt_tuning_init='RANDOM', prompt_tuning_init_text=None, tokenizer_name_or_path=None,
                tokenizer_kwargs=None)


class PrefixTuningConfig(PromptLearningConfig):
    peft_type = PeftType.PREFIX_TUNING
    _own = dict(PromptLearningConfig._own, encoder_hidden_size=None, prefix_projection=False)


class PromptEncoderConfig(PromptLearningConfig):
    peft_type = PeftType.P_TUNING
    _own = dict(PromptLearningConfig._own, encoder_reparameterization_type='MLP', encoder_hidden_size=None, encoder_num_layers=2,
                encoder_dropout=0.0)


_CONFIGS = {c.peft_type.value: c for c in (LoraConfig, AdaLoraConfig, LoHaConfig, LoKrConfig, VeraConfig, IA3Config, OFTConfig, BOFTConfig,
                                            FourierFTConfig, LNTuningConfig, PromptTuningConfig, PrefixTuningConfig, PromptEncoderConfig)}


# ================================================================ helpers
def _kaiming_uniform(t, a=math.sqrt(5)):
    nn.init.kaiming_uniform_(t, a=a)
    return t


def _param(*shape, fill=None):
    t = vp.zeros(*shape) if fill is None else vp.full(shape, float(fill))
    return nn.Parameter(t)


class _AdapterLayer(nn.Module):
    """Base of the wrappers that replace a Linear: base_layer keeps the original, adapter parameters live in ModuleDicts
    or dicts keyed by adapter name, as peft's layers do."""
    adapter_layer_names = ()

    def __init__(self, base_layer):
        super().__init__()
        self.base_layer = base_layer
        from vectorphile.transformers.models._common import Conv1D
        self.fan_in_fan_out = isinstance(base_layer, Conv1D)   # GPT-2 stores (in, out)
        w = base_layer.weight
        self.in_features, self.out_features = (w.shape[0], w.shape[1]) if self.fan_in_fan_out else (w.shape[1], w.shape[0])
        self.disable_adapters = False
        self.merged = False
        self.active_adapter = 'default'

    @property
    def weight(self):
        return self.base_layer.weight

    @property
    def bias(self):
        return self.base_layer.bias

    def get_base_layer(self):
        return self.base_layer

    def _W(self):
        """The base weight as (out, in)."""
        w = self.base_layer.weight
        return w.t() if self.fan_in_fan_out else w

    def _set_W(self, new):
        with vp.no_grad():
            self.base_layer.weight.copy_((new.t() if self.fan_in_fan_out else new).detach().contiguous())

    def delta_weight(self):
        raise NotImplementedError

    def _cached(self, name, fn):
        """fn(), a tensor computed from this layer's adapter parameters alone. With gradients off and in eval mode (evaluation,
        generation) it is kept and reused while those parameters are unchanged, so a weight that takes a solve or a large
        product (BOFT, FourierFT, LoHa, LoKr) is built once rather than at every token."""
        if self.training or vp.is_grad_enabled():
            self.__dict__.pop('_vp_cache', None)
            return fn()
        params = [p for n, p in self.named_parameters() if not n.startswith('base_layer.')]
        key = (name, self.active_adapter, tuple(bytes(p.detach().contiguous()._data._get_buf()) for p in params))
        hit = self.__dict__.get('_vp_cache')
        if hit is not None and hit[0] == key:
            return hit[1]
        val = fn()
        self.__dict__['_vp_cache'] = (key, val)
        return val

    def adapter_forward(self, x, result):
        return result + F.linear(x, self._cached('delta', self.delta_weight))

    def forward(self, x, *args, **kwargs):
        if self.disable_adapters or self.merged:
            return self.base_layer(x, *args, **kwargs)
        return self.adapter_forward(x, self.base_layer(x, *args, **kwargs))

    def merge(self, safe_merge=False, adapter_names=None):
        if self.merged:
            return
        self._set_W(self.merged_weight())
        self.merged = True

    def merged_weight(self):
        return self._W() + self.delta_weight()

    def unmerge(self):
        if not self.merged:
            return
        self._set_W(self._W() - self.delta_weight())
        self.merged = False


class _Dropout(nn.Module):
    def __init__(self, p):
        super().__init__()
        self.p = p

    def forward(self, x):
        return F.dropout(x, self.p, self.training) if self.p else x


# ---------------------------------------------------------------- LoRA family
class LoraLinear(_AdapterLayer):
    def __init__(self, base_layer, adapter_name, cfg, r, alpha):
        super().__init__(base_layer)
        self.r = {adapter_name: r}
        self.lora_alpha = {adapter_name: alpha}
        self.scaling = {adapter_name: alpha / math.sqrt(r) if cfg.use_rslora else alpha / r}
        self.lora_dropout = nn.ModuleDict({adapter_name: _Dropout(cfg.lora_dropout) if cfg.lora_dropout else nn.Identity()})
        self.lora_A = nn.ModuleDict({adapter_name: nn.Linear(self.in_features, r, bias=False)})
        self.lora_B = nn.ModuleDict({adapter_name: nn.Linear(r, self.out_features, bias=bool(cfg.lora_bias))})
        self.use_dora = {adapter_name: bool(cfg.use_dora)}
        self.lora_magnitude_vector = nn.ModuleDict()
        self.active_adapter = adapter_name
        init = cfg.init_lora_weights
        A, B = self.lora_A[adapter_name], self.lora_B[adapter_name]
        if init is False:
            pass
        elif init == 'gaussian':
            nn.init.normal_(A.weight, std=1 / r)
            nn.init.zeros_(B.weight)
        elif isinstance(init, str) and init.lower().startswith('pissa'):
            self._pissa(adapter_name)
        elif init == 'olora':
            self._olora(adapter_name)
        else:
            _kaiming_uniform(A.weight)
            nn.init.zeros_(B.weight)
        if B.bias is not None:
            nn.init.zeros_(B.bias)
        if cfg.use_dora:
            mag = nn.Module()
            with vp.no_grad():
                mag.weight = nn.Parameter(self._weight_norm(adapter_name).detach())
            self.lora_magnitude_vector[adapter_name] = mag

    def _pissa(self, a):   # PiSSA (Meng et al. 2024): principal singular vectors in the adapter, the residual in the base
        r, s = self.r[a], self.scaling[a]
        W = self._W().detach()
        U, S, Vh = vp.linalg.svd(W, full_matrices=False)
        Ur, Sr, Vr = U[:, :r], S[:r] / s, Vh[:r]
        with vp.no_grad():
            self.lora_A[a].weight.copy_(vp.diag(vp.sqrt(Sr)) @ Vr)
            self.lora_B[a].weight.copy_(Ur @ vp.diag(vp.sqrt(Sr)))
        self._set_W(W - s * (self.lora_B[a].weight @ self.lora_A[a].weight))

    def _olora(self, a):   # OLoRA (Büyükakyüz 2024): orthonormal QR factors of the weight
        r, s = self.r[a], self.scaling[a]
        W = self._W().detach()
        Q, R = vp.linalg.qr(W)
        with vp.no_grad():
            self.lora_A[a].weight.copy_(R[:r].contiguous())
            self.lora_B[a].weight.copy_(Q[:, :r].contiguous())
        self._set_W(W - s * (self.lora_B[a].weight @ self.lora_A[a].weight))

    def _lora_weight(self, a):
        return self.lora_B[a].weight @ self.lora_A[a].weight

    def _weight_norm(self, a, lora_weight=None):
        lw = self._lora_weight(a) if lora_weight is None else lora_weight
        w = self._W() + self.scaling[a] * lw
        return vp.sqrt((w * w).sum(1))

    def delta_weight(self):
        a = self.active_adapter
        return self._lora_weight(a) * self.scaling[a]

    def merged_weight(self):
        a = self.active_adapter
        if not self.use_dora[a]:
            return self._W() + self.delta_weight()
        lw = self._lora_weight(a)
        norm = self._weight_norm(a, lw).detach()
        return (self.lora_magnitude_vector[a].weight / norm).unsqueeze(1) * (self._W() + self.scaling[a] * lw)

    def merge(self, safe_merge=False, adapter_names=None):
        if self.merged:
            return
        a = self.active_adapter
        nw = self.merged_weight().detach()
        with vp.no_grad():
            if self.lora_B[a].bias is not None and self.base_layer.bias is not None:
                self.base_layer.bias.copy_(self.base_layer.bias + self.lora_B[a].bias * self.scaling[a])
        self._set_W(nw)
        self.merged = True

    def adapter_forward(self, x, result):
        a = self.active_adapter
        drop, A, B, s = self.lora_dropout[a], self.lora_A[a], self.lora_B[a], self.scaling[a]
        if not self.use_dora[a]:
            return result + B(A(drop(x))) * s
        xd = drop(x)
        base_result = result if (isinstance(drop, nn.Identity) or not self.training) else None
        lw = (B.weight @ A.weight).detach()
        norm = self._weight_norm(a, lw).detach()
        scale = (self.lora_magnitude_vector[a].weight / norm).reshape(1, -1)
        if base_result is not None:
            if self.base_layer.bias is not None:
                base_result = base_result - self.base_layer.bias
        else:
            base_result = F.linear(xd, self._W())
        return result + (scale - 1) * base_result + scale * B(A(xd)) * s


class AdaLoraLinear(_AdapterLayer):
    """SVD-form LoRA (Zhang et al. 2023): W + B diag(E) A * alpha / r."""

    def __init__(self, base_layer, adapter_name, cfg, r, alpha):
        super().__init__(base_layer)
        self.r = {adapter_name: r}
        self.lora_alpha = {adapter_name: alpha}
        self.scaling = {adapter_name: alpha if alpha > 0 else float(r)}
        self.ranknum = {adapter_name: float(r)}
        self.lora_dropout = nn.ModuleDict({adapter_name: _Dropout(cfg.lora_dropout) if cfg.lora_dropout else nn.Identity()})
        self.lora_A = nn.ParameterDict({adapter_name: nn.Parameter(vp.randn(r, self.in_features) * 0.02)})
        self.lora_B = nn.ParameterDict({adapter_name: nn.Parameter(vp.randn(self.out_features, r) * 0.02)})
        self.lora_E = nn.ParameterDict({adapter_name: nn.Parameter(vp.zeros(r, 1))})
        self.active_adapter = adapter_name

    def delta_weight(self):
        a = self.active_adapter
        return (self.lora_B[a] @ (self.lora_A[a] * self.lora_E[a])) * self.scaling[a] / (self.ranknum[a] + 1e-5)

    def adapter_forward(self, x, result):
        a = self.active_adapter
        h = self.lora_dropout[a](x) @ (self.lora_A[a] * self.lora_E[a]).t() @ self.lora_B[a].t()
        return result + h * self.scaling[a] / (self.ranknum[a] + 1e-5)


class LoHaLinear(_AdapterLayer):
    """Low-rank Hadamard product (Hyeon-Woo et al. 2022): ((W1a W1b) * (W2a W2b)) * alpha / r."""

    def __init__(self, base_layer, adapter_name, cfg, r, alpha):
        super().__init__(base_layer)
        o, i = self.out_features, self.in_features
        self.r, self.alpha, self.scaling = {adapter_name: r}, {adapter_name: alpha}, {adapter_name: alpha / r}
        self.rank_dropout, self.module_dropout = {adapter_name: cfg.rank_dropout}, {adapter_name: cfg.module_dropout}
        self.hada_w1_a = nn.ParameterDict({adapter_name: _param(o, r)})
        self.hada_w1_b = nn.ParameterDict({adapter_name: _param(r, i)})
        self.hada_w2_a = nn.ParameterDict({adapter_name: _param(o, r)})
        self.hada_w2_b = nn.ParameterDict({adapter_name: _param(r, i)})
        self.active_adapter = adapter_name
        a = adapter_name
        if cfg.init_weights:
            for t in (self.hada_w1_a[a], self.hada_w1_b[a], self.hada_w2_a[a]):
                _kaiming_uniform(t)
            nn.init.zeros_(self.hada_w2_b[a])
        else:
            for t in (self.hada_w1_a[a], self.hada_w1_b[a], self.hada_w2_a[a], self.hada_w2_b[a]):
                _kaiming_uniform(t)

    def delta_weight(self):
        a = self.active_adapter
        w = (self.hada_w1_a[a] @ self.hada_w1_b[a]) * (self.hada_w2_a[a] @ self.hada_w2_b[a]) * self.scaling[a]
        if self.training and self.rank_dropout[a]:
            drop = (vp.rand(w.shape[0]) > self.rank_dropout[a]).float().unsqueeze(1)
            w = w * drop
        return w

    def forward(self, x, *args, **kwargs):
        if self.disable_adapters or self.merged:
            return self.base_layer(x, *args, **kwargs)
        r = self.base_layer(x, *args, **kwargs)
        a = self.active_adapter
        if (not self.training) or vp.rand(1).item() > self.module_dropout[a]:
            r = r + F.linear(x, self._cached('delta', self.delta_weight))
        return r


def _factorization(dimension, factor=-1):
    if factor > 0 and dimension % factor == 0:
        return factor, dimension // factor
    if factor == -1:
        factor = dimension
    m, n = 1, dimension
    length = m + n
    while m < n:
        new_m = m + 1
        while dimension % new_m != 0:
            new_m += 1
        new_n = dimension // new_m
        if new_m + new_n > length or new_m > factor:
            break
        m, n = new_m, new_n
    if m > n:
        n, m = m, n
    return m, n


class LoKrLinear(_AdapterLayer):
    """Low-rank Kronecker product (Yeh et al. 2023): kron(W1, W2) * alpha / r, each factor full or low rank."""

    def __init__(self, base_layer, adapter_name, cfg, r, alpha):
        super().__init__(base_layer)
        a = adapter_name
        self.r, self.alpha, self.scaling = {a: r}, {a: alpha}, {a: alpha / r}
        self.rank_dropout, self.module_dropout = {a: cfg.rank_dropout}, {a: cfg.module_dropout}
        self.rank_dropout_scale = {a: cfg.rank_dropout_scale}
        in_m, in_n = _factorization(self.in_features, cfg.decompose_factor)
        out_l, out_k = _factorization(self.out_features, cfg.decompose_factor)
        use_w1 = not (cfg.decompose_both and r < max(out_l, in_m) / 2)
        use_w2 = not (r < max(out_k, in_n) / 2)
        self.lokr_w1, self.lokr_w1_a, self.lokr_w1_b = nn.ParameterDict(), nn.ParameterDict(), nn.ParameterDict()
        self.lokr_w2, self.lokr_w2_a, self.lokr_w2_b = nn.ParameterDict(), nn.ParameterDict(), nn.ParameterDict()
        if use_w1:
            self.lokr_w1[a] = _param(out_l, in_m)
        else:
            self.lokr_w1_a[a] = _param(out_l, r)
            self.lokr_w1_b[a] = _param(r, in_m)
        if use_w2:
            self.lokr_w2[a] = _param(out_k, in_n)
        else:
            self.lokr_w2_a[a] = _param(out_k, r)
            self.lokr_w2_b[a] = _param(r, in_n)
        self.active_adapter = a
        if cfg.init_weights:
            if a in self.lokr_w1:
                nn.init.zeros_(self.lokr_w1[a])
            else:
                nn.init.zeros_(self.lokr_w1_a[a])
                _kaiming_uniform(self.lokr_w1_b[a])
        else:
            for t in (self.lokr_w1, self.lokr_w1_a, self.lokr_w1_b):
                if a in t:
                    _kaiming_uniform(t[a])
        for t in (self.lokr_w2, self.lokr_w2_a, self.lokr_w2_b):
            if a in t:
                _kaiming_uniform(t[a])

    def delta_weight(self):
        a = self.active_adapter
        w1 = self.lokr_w1[a] if a in self.lokr_w1 else self.lokr_w1_a[a] @ self.lokr_w1_b[a]
        w2 = self.lokr_w2[a] if a in self.lokr_w2 else self.lokr_w2_a[a] @ self.lokr_w2_b[a]
        w = vp.kron(w1, w2) * self.scaling[a]
        w = w.reshape(self.out_features, self.in_features)
        if self.training and self.rank_dropout[a]:
            drop = (vp.rand(w.shape[0]) > self.rank_dropout[a]).float()
            if self.rank_dropout_scale[a]:
                drop = drop / drop.mean()
            w = w * drop.unsqueeze(1)
        return w

    forward = LoHaLinear.forward


class VeraLinear(_AdapterLayer):
    """VeRA (Kopiczko et al. 2024): shared frozen random A and B, trainable scaling vectors d and b."""

    def __init__(self, base_layer, adapter_name, cfg, vera_A, vera_B):
        super().__init__(base_layer)
        a = adapter_name
        r = cfg.r
        self.r = {a: r}
        self.vera_dropout = nn.ModuleDict({a: _Dropout(cfg.vera_dropout) if cfg.vera_dropout else nn.Identity()})
        self.vera_lambda_b = nn.ParameterDict({a: nn.Parameter(vp.ones(self.out_features))})
        self.vera_lambda_d = nn.ParameterDict({a: nn.Parameter(vp.randn(r))})
        object.__setattr__(self, '_vera', (vera_A, vera_B))   # shared, owned by the tuner model
        self.active_adapter = a
        if cfg.init_weights:
            with vp.no_grad():
                self.vera_lambda_d[a].fill_(cfg.d_initial)
                self.vera_lambda_b[a].zero_()

    def _AB(self):
        A, B = self._vera
        return A[self.active_adapter][:, :self.in_features], B[self.active_adapter][:self.out_features, :]

    def delta_weight(self):
        a = self.active_adapter
        A, B = self._AB()
        return (self.vera_lambda_b[a].unsqueeze(1) * B) @ (self.vera_lambda_d[a].unsqueeze(1) * A)

    def adapter_forward(self, x, result):
        a = self.active_adapter
        A, B = self._AB()
        return result + self.vera_lambda_b[a] * F.linear(self.vera_lambda_d[a] * F.linear(self.vera_dropout[a](x), A), B)


class IA3Linear(_AdapterLayer):
    """(IA)^3 (Liu et al. 2022): learned rescaling of the output, or of the input for feed-forward layers."""

    def __init__(self, base_layer, adapter_name, cfg, is_feedforward):
        super().__init__(base_layer)
        self.is_feedforward = is_feedforward
        shape = (1, self.in_features) if is_feedforward else (self.out_features, 1)
        self.ia3_l = nn.ParameterDict({adapter_name: nn.Parameter(vp.ones(*shape) if cfg.init_ia3_weights else vp.randn(*shape))})
        self.active_adapter = adapter_name

    def adapter_forward(self, x, result):
        raise RuntimeError

    def forward(self, x, *args, **kwargs):
        if self.disable_adapters or self.merged:
            return self.base_layer(x, *args, **kwargs)
        s = self.ia3_l[self.active_adapter].reshape(-1)
        if self.is_feedforward:
            return self.base_layer(x * s, *args, **kwargs)
        return self.base_layer(x, *args, **kwargs) * s

    def merge(self, safe_merge=False, adapter_names=None):
        if self.merged:
            return
        l = self.ia3_l[self.active_adapter]
        self._set_W(self._W() * (l if not self.is_feedforward else l))
        with vp.no_grad():
            if not self.is_feedforward and self.base_layer.bias is not None:
                self.base_layer.bias.copy_(self.base_layer.bias * l.reshape(-1))
        self.merged = True


def _skew(vec, n, rows, cols):
    """(b, n(n-1)/2) upper-triangle entries -> (b, n, n) skew-symmetric matrices."""
    b = vec.shape[0]
    idx = vp.tensor([r * n + c for r, c in zip(rows, cols)], dtype=vp.long)
    m = vp.zeros(b, n * n).index_add(1, idx, vec).reshape(b, n, n)
    return m - m.transpose(-2, -1)


class _OFTRotation(nn.Module):
    def __init__(self, r, n_elements, block_size, in_features, cfg):
        super().__init__()
        self.r, self.block_size, self.in_features = r, block_size, in_features
        self.weight = nn.Parameter(vp.zeros(r, n_elements))
        self.block_share = cfg.block_share
        self.use_cayley_neumann, self.num_terms = cfg.use_cayley_neumann, cfg.num_cayley_neumann_terms
        self.rows, self.cols = zip(*[(i, j) for i in range(block_size) for j in range(i + 1, block_size)]) if block_size > 1 else ((), ())

    def rotation(self):
        n = self.block_size
        Q = _skew(self.weight, n, self.rows, self.cols)
        b = Q.shape[0]
        if self.use_cayley_neumann:   # truncated Neumann series of (I + Q)(I - Q)^-1, as peft computes it
            R = vp.eye(n).unsqueeze(0).expand(b, n, n)
            if self.num_terms > 1:
                R = R + 2.0 * Q
                if self.num_terms > 2:
                    Q2 = vp.bmm(Q, Q)
                    R = R + 2.0 * Q2
                    P = Q2
                    for _ in range(3, self.num_terms - 1):
                        P = vp.bmm(P, Q)
                        R = R + 2.0 * P
                    P = vp.bmm(P, Q)
                    R = R + P
            return R
        I = vp.eye(n).unsqueeze(0).expand(b, n, n)
        return vp.linalg.solve((I + Q).transpose(-2, -1), (I - Q).transpose(-2, -1)).transpose(-2, -1)

    def forward(self, x):
        R = self.rotation()
        rank = self.in_features // self.block_size if self.block_share else self.r
        if self.block_share:
            R = R.expand(rank, self.block_size, self.block_size)
        shp = x.shape
        xr = x.reshape(*shp[:-1], rank, self.block_size)
        return vp.einsum('...rk,rkc->...rc', xr, R).reshape(*shp)


class OFTLinear(_AdapterLayer):
    """Orthogonal fine-tuning (Qiu et al. 2023): the input is rotated by a block-diagonal orthogonal matrix."""

    def __init__(self, base_layer, adapter_name, cfg):
        super().__init__(base_layer)
        bs = cfg.oft_block_size
        r = cfg.r
        if r == 0:
            r = self.in_features // bs
        elif bs == 0:
            bs = self.in_features // r
        if r * bs != self.in_features:
            raise ValueError(f'in_features {self.in_features} must equal r ({r}) x oft_block_size ({bs})')
        n_el = bs * (bs - 1) // 2
        self.oft_R = nn.ModuleDict({adapter_name: _OFTRotation(1 if cfg.block_share else r, n_el, bs, self.in_features, cfg)})
        self.module_dropout = {adapter_name: cfg.module_dropout}
        self.active_adapter = adapter_name
        if cfg.init_weights is False:
            nn.init.normal_(self.oft_R[adapter_name].weight, 0.0, 0.1)

    def forward(self, x, *args, **kwargs):
        if self.disable_adapters or self.merged:
            return self.base_layer(x, *args, **kwargs)
        return self.base_layer(self.oft_R[self.active_adapter](x), *args, **kwargs)

    def merged_weight(self):
        rot = self.oft_R[self.active_adapter]
        eye = vp.eye(self.in_features)
        M = rot(eye)   # rows of the identity rotated: x R
        return self._W() @ M.t()


class BOFTLinear(_AdapterLayer):
    """Butterfly OFT (Liu et al. 2024) with one butterfly factor, as peft runs it without its CUDA kernel."""

    def __init__(self, base_layer, adapter_name, cfg):
        super().__init__(base_layer)
        bs, bn = cfg.boft_block_size, cfg.boft_block_num
        if bs == 0 and bn != 0:
            bs = self.in_features // bn
        elif bs != 0 and bn == 0:
            bn = self.in_features // bs
        else:
            raise ValueError('Specify exactly one of boft_block_size and boft_block_num')
        if bs * bn != self.in_features:
            raise ValueError(f'in_features {self.in_features} is not divisible into blocks of {bs}')
        self.boft_block_size, self.boft_block_num = {adapter_name: bs}, {adapter_name: bn}
        self.boft_R = nn.ParameterDict({adapter_name: nn.Parameter(vp.zeros(1, bn, bs, bs))})
        self.boft_s = nn.ParameterDict({adapter_name: nn.Parameter(vp.ones(self.out_features, 1))})
        self.boft_dropout = {adapter_name: cfg.boft_dropout}
        self.active_adapter = adapter_name
        if cfg.init_weights is False:
            nn.init.normal_(self.boft_R[adapter_name], 0.0, 0.1)
            nn.init.normal_(self.boft_s[adapter_name], 1.0, 0.1)

    def _rotation(self):
        a = self.active_adapter
        R = self.boft_R[a]
        N, D, H, _ = R.shape
        R = R.reshape(N * D, H, H)
        S = 0.5 * (R - R.transpose(1, 2))
        I = vp.eye(H).unsqueeze(0).expand(N * D, H, H)
        Q = vp.linalg.solve((I + S).transpose(-2, -1), (I - S).transpose(-2, -1)).transpose(-2, -1)   # (I - S)(I + S)^-1
        if self.training and self.boft_dropout[a]:   # multiplicative dropout: some blocks replaced by the identity
            keep = (vp.rand(N * D) > self.boft_dropout[a]).float()[:, None, None]
            Q = Q * keep + I * (1 - keep)
        return vp.block_diag(*[Q[i] for i in range(N * D)])

    def forward(self, x, *args, **kwargs):
        if self.disable_adapters or self.merged:
            return self.base_layer(x, *args, **kwargs)
        rot = self._cached('rotation', self._rotation)
        r = self.base_layer(x @ rot, *args, **kwargs)
        s = self.boft_s[self.active_adapter].squeeze(-1)
        b = self.base_layer.bias
        if b is None:
            return r * s
        return (r - b) * s + b

    def merged_weight(self):
        rot = self._rotation()
        return (self._W() @ rot.t()) * self.boft_s[self.active_adapter]

    def merge(self, safe_merge=False, adapter_names=None):
        if self.merged:
            return
        self._set_W(self.merged_weight())
        self.merged = True


class _MT19937:
    """The Mersenne Twister torch's CPU generator uses, seeded as torch.manual_seed does, for peft-compatible random indices."""

    def __init__(self, seed):
        self.mt = [0] * 624
        self.mt[0] = seed & 0xffffffff
        for i in range(1, 624):
            self.mt[i] = (1812433253 * (self.mt[i - 1] ^ (self.mt[i - 1] >> 30)) + i) & 0xffffffff
        self.i = 624

    def _twist(self):
        mt = self.mt
        for i in range(624):
            y = (mt[i] & 0x80000000) | (mt[(i + 1) % 624] & 0x7fffffff)
            mt[i] = mt[(i + 397) % 624] ^ (y >> 1) ^ (0x9908b0df if y & 1 else 0)
        self.i = 0

    def u32(self):
        if self.i >= 624:
            self._twist()
        y = self.mt[self.i]
        self.i += 1
        y ^= y >> 11
        y ^= (y << 7) & 0x9d2c5680
        y ^= (y << 15) & 0xefc60000
        y ^= y >> 18
        return y & 0xffffffff

    def u64(self):
        hi, lo = self.u32(), self.u32()
        return (hi << 32) | lo


_PERM_CACHE = {}


def _torch_randperm_prefix(n, k, seed):
    """The first k entries of torch.randperm(n, generator=torch.Generator().manual_seed(seed)) (CPU)."""
    key = (n, k, seed)
    if key in _PERM_CACHE:
        return _PERM_CACHE[key]
    g = _MT19937(seed)
    swapped = {}
    out = []
    big = n >= (1 << 24)
    for i in range(min(k, n)):
        z = (g.u64() if big else g.u32()) % (n - i)
        j = i + z
        vi, vj = swapped.get(i, i), swapped.get(j, j)
        swapped[i], swapped[j] = vj, vi
        out.append(vj)
    _PERM_CACHE[key] = out
    return out


class FourierFTLinear(_AdapterLayer):
    """FourierFT (Gao et al. 2024): a few trainable 2-D spectral coefficients at random positions; delta W = Re(ifft2(S)) * scaling."""

    def __init__(self, base_layer, adapter_name, cfg, n_frequency):
        super().__init__(base_layer)
        O, I = self.out_features, self.in_features
        if n_frequency > O * I:
            raise ValueError(f'n_frequency {n_frequency} exceeds the {O * I} entries of the weight')
        flat = _torch_randperm_prefix(O * I, n_frequency, cfg.random_loc_seed)
        self.indices = {adapter_name: ([f // I for f in flat], [f % I for f in flat])}
        self.fourierft_scaling = {adapter_name: cfg.scaling}
        self.fourierft_spectrum = nn.ParameterDict({adapter_name: nn.Parameter(vp.zeros(n_frequency) if cfg.init_weights else vp.randn(n_frequency))})
        self.active_adapter = adapter_name
        u, v = self.indices[adapter_name]
        two_pi = 2 * math.pi
        ou = [[two_pi * o * uu / O for o in range(O)] for uu in u]   # (n, O)
        iv = [[two_pi * i * vv / I for i in range(I)] for vv in v]   # (n, I)
        a, b = vp.tensor(ou), vp.tensor(iv)
        self._basis = (a.cos(), a.sin(), b.cos(), b.sin())

    def delta_weight(self):
        # Re(ifft2(D))[o, i] = 1/(O I) sum_k s_k cos(2 pi (o u_k / O + i v_k / I)), as two rank-n products
        a = self.active_adapter
        s = self.fourierft_spectrum[a]
        cu, su, cv, sv = self._basis
        O, I = self.out_features, self.in_features
        w = (cu.t() * s) @ cv - (su.t() * s) @ sv
        return w * (self.fourierft_scaling[a] / (O * I))


class LNTuningLayer(nn.Module):
    """LayerNorm tuning (Zhao et al. 2024): a trainable copy of the norm layer; the original stays frozen."""

    def __init__(self, base_layer, adapter_name):
        super().__init__()
        self.base_layer = base_layer
        self.ln_tuning_layers = nn.ModuleDict({adapter_name: copy.deepcopy(base_layer)})
        self.active_adapter = adapter_name
        self.disable_adapters = False
        self.merged = False

    def forward(self, x, *args, **kwargs):
        if self.disable_adapters or self.merged:
            return self.base_layer(x, *args, **kwargs)
        return self.ln_tuning_layers[self.active_adapter](x, *args, **kwargs)

    def merge(self, *a, **k):
        if not self.merged:
            self.base_layer, self.ln_tuning_layers[self.active_adapter] = self.ln_tuning_layers[self.active_adapter], self.base_layer
            self.merged = True

    def unmerge(self):
        if self.merged:
            self.merge()
            self.merged = False


class ModulesToSaveWrapper(nn.Module):
    """A fully trained copy of a module (a classification head), as peft's modules_to_save."""

    def __init__(self, module, adapter_name):
        super().__init__()
        self.original_module = module
        self.modules_to_save = nn.ModuleDict({adapter_name: copy.deepcopy(module)})
        self.active_adapter = adapter_name
        self.disable_adapters = False
        for p in self.modules_to_save[adapter_name].parameters():
            p.requires_grad_(True)

    @property
    def weight(self):
        return self.modules_to_save[self.active_adapter].weight

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.__dict__['_modules']['modules_to_save'][self.__dict__['active_adapter']], name)

    def forward(self, *args, **kwargs):
        if self.disable_adapters:
            return self.original_module(*args, **kwargs)
        return self.modules_to_save[self.active_adapter](*args, **kwargs)


# ================================================================ injection
_OUTPUT_NAMES = ('lm_head', 'embed_out', 'score', 'classifier', 'qa_outputs', 'vocab_projector', 'out_proj', 'pre_classifier')
IA3_TARGETS = {'gpt2': ['c_attn', 'mlp.c_proj'], 'llama': ['k_proj', 'v_proj', 'down_proj'], 'mistral': ['k_proj', 'v_proj', 'down_proj'],
               'qwen2': ['k_proj', 'v_proj', 'down_proj'], 'gpt_neox': ['query_key_value', 'dense_4h_to_h'], 'bert': ['key', 'value', 'output.dense'],
               'roberta': ['key', 'value', 'output.dense'], 'electra': ['key', 'value', 'output.dense'],
               'distilbert': ['k_lin', 'v_lin', 'lin2'], 'xlm-roberta': ['key', 'value', 'output.dense']}
IA3_FEEDFORWARD = {'gpt2': ['mlp.c_proj'], 'llama': ['down_proj'], 'mistral': ['down_proj'], 'qwen2': ['down_proj'],
                   'gpt_neox': ['dense_4h_to_h'], 'bert': ['output.dense'], 'roberta': ['output.dense'], 'electra': ['output.dense'],
                   'distilbert': ['lin2'], 'xlm-roberta': ['output.dense']}
LORA_TARGETS = {'gpt2': ['c_attn'], 'llama': ['q_proj', 'v_proj'], 'mistral': ['q_proj', 'v_proj'], 'qwen2': ['q_proj', 'v_proj'],
                'gpt_neox': ['query_key_value'], 'bert': ['query', 'value'], 'roberta': ['query', 'value'], 'electra': ['query', 'value'],
                'distilbert': ['q_lin', 'v_lin'], 'xlm-roberta': ['query', 'value']}


def _is_linear(m):
    from vectorphile.transformers.models._common import Conv1D
    return isinstance(m, (nn.Linear, Conv1D))


def _matches(name, targets):
    if targets is None:
        return False
    if isinstance(targets, str):
        return re.fullmatch(targets, name) is not None
    return any(name == t or name.endswith('.' + t) for t in targets)


def _all_linear(model):
    """peft's 'all-linear': every linear layer except the output head."""
    out = model.get_output_embeddings() if hasattr(model, 'get_output_embeddings') else None
    names = set()
    for n, m in model.named_modules():
        if _is_linear(m) and m is not out:
            names.add(n.rsplit('.', 1)[-1])
    out_name = next((n for n, m in model.named_modules() if m is out), None) if out is not None else None
    if out_name:
        names.discard(out_name.rsplit('.', 1)[-1])
    return names


def _head_names(config):
    names = list(getattr(config, 'modules_to_save', None) or [])
    if getattr(config, 'task_type', None) in ('SEQ_CLS', 'TOKEN_CLS', 'QUESTION_ANS'):
        names += ['classifier', 'score', 'qa_outputs']
    return names


def _set_module(root, name, new):
    parent = root.get_submodule(name.rsplit('.', 1)[0]) if '.' in name else root
    setattr(parent, name.rsplit('.', 1)[-1], new)


def _conv1d_to_linear(m):
    """GPT-2's Conv1D as a Linear holding the transposed weight, so adapters see (out, in) everywhere."""
    from vectorphile.transformers.models._common import Conv1D
    if not isinstance(m, Conv1D):
        return m, False
    raise NotImplementedError('fan_in_fan_out layers')


class BaseTuner(nn.Module):
    prefix = ''

    def __init__(self, model, config, adapter_name='default'):
        super().__init__()
        self.model = model
        self.peft_config = {adapter_name: config}
        self.active_adapter = adapter_name
        self.targeted_module_names = []
        self._inject(config, adapter_name)
        self._mark_trainable(config)

    def forward(self, *args, **kwargs):
        return self.model(*args, **kwargs)

    def _resolve_targets(self, config):
        mt = getattr(self.model.config, 'model_type', None)
        t = config.target_modules
        if t is None:
            t = self._default_targets(mt)
            if t is None:
                raise ValueError(f'Please specify target_modules in the config: no default for model type {mt!r}.')
        if t == 'all-linear' or t == ['all-linear']:
            t = sorted(_all_linear(self.model))
        return t

    def _default_targets(self, model_type):
        return LORA_TARGETS.get(model_type)

    def _inject(self, config, adapter_name):
        targets = self._resolve_targets(config)
        if isinstance(targets, (list, tuple, set)):
            targets = list(targets)
        config.target_modules = targets if isinstance(targets, str) else sorted(set(targets))
        hits = []
        heads = _head_names(config)
        for name, m in list(self.model.named_modules()):
            if not name or not _matches(name, targets) or _matches(name, config.exclude_modules):
                continue
            if any(name == h or name.endswith('.' + h) or name.startswith(h + '.') for h in heads):
                continue
            if self._skip(name, m):
                continue
            hits.append((name, m))
        if not hits:
            raise ValueError(f'Target modules {targets} not found in the base model. Please check the target modules and try again.')
        from vectorphile.transformers.models._common import Conv1D
        if hasattr(config, 'fan_in_fan_out') and any(isinstance(m, Conv1D) for _, m in hits):
            config.fan_in_fan_out = True   # as peft sets it for GPT-2's Conv1D layers
        for name, m in hits:
            new = self._create(name, m, config, adapter_name)
            if new is not None:
                _set_module(self.model, name, new)
                self.targeted_module_names.append(name)

    def _skip(self, name, m):
        return not _is_linear(m)

    def _create(self, name, m, config, adapter_name):
        raise NotImplementedError

    def _mark_trainable(self, config):
        for n, p in self.model.named_parameters():
            p.requires_grad_(self.prefix in n)
        bias = getattr(config, 'bias', 'none')
        if bias == 'all':
            for n, p in self.model.named_parameters():
                if 'bias' in n:
                    p.requires_grad_(True)
        elif bias in ('lora_only',):
            for m in self.model.modules():
                if isinstance(m, _AdapterLayer) and m.base_layer.bias is not None:
                    m.base_layer.bias.requires_grad_(True)

    def _adapter_layers(self):
        return [m for m in self.model.modules() if isinstance(m, (_AdapterLayer, LNTuningLayer, ModulesToSaveWrapper))]

    def enable_adapter_layers(self):
        for m in self._adapter_layers():
            m.disable_adapters = False

    def disable_adapter_layers(self):
        for m in self._adapter_layers():
            m.disable_adapters = True

    def merge_and_unload(self, progressbar=False, safe_merge=False, adapter_names=None):
        return self._unload(merge=True)

    def unload(self):
        return self._unload(merge=False)

    def _unload(self, merge):
        for name, m in list(self.model.named_modules()):
            if isinstance(m, (_AdapterLayer, LNTuningLayer)):
                if merge:
                    m.merge()
                _set_module(self.model, name, m.base_layer)
            elif isinstance(m, ModulesToSaveWrapper):
                _set_module(self.model, name, m.modules_to_save[m.active_adapter] if merge else m.original_module)
        return self.model

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.__dict__['_modules']['model'], name)


class LoraModel(BaseTuner):
    prefix = 'lora_'

    def _create(self, name, m, config, adapter_name):
        key = name.rsplit('.', 1)[-1]
        r = next((v for k, v in config.rank_pattern.items() if re.search(k, name)), config.r)
        alpha = next((v for k, v in config.alpha_pattern.items() if re.search(k, name)), config.lora_alpha)
        return LoraLinear(m, adapter_name, config, r, alpha)


class AdaLoraModel(LoraModel):
    def _create(self, name, m, config, adapter_name):
        return AdaLoraLinear(m, adapter_name, config, config.init_r, config.lora_alpha)

    def forward(self, *args, **kwargs):
        out = self.model(*args, **kwargs)
        loss = getattr(out, 'loss', None)
        cfg = self.peft_config[self.active_adapter]
        if loss is not None and cfg.orth_reg_weight > 0:   # orthogonality of P and Q (AdaLoRA eq. 4)
            reg, n = 0.0, 0
            for m in self.model.modules():
                if isinstance(m, AdaLoraLinear):
                    for p, left in ((m.lora_A[m.active_adapter], True), (m.lora_B[m.active_adapter], False)):
                        pp = p @ p.t() if left else p.t() @ p
                        I = vp.eye(pp.shape[0])
                        reg = reg + ((pp - I) ** 2).sum().sqrt()
                        n += 1
            if n:
                out.loss = loss + cfg.orth_reg_weight * reg / n
        return out


class LoHaModel(BaseTuner):
    prefix = 'hada_'

    def _create(self, name, m, config, adapter_name):
        r = next((v for k, v in config.rank_pattern.items() if re.search(k, name)), config.r)
        alpha = next((v for k, v in config.alpha_pattern.items() if re.search(k, name)), config.alpha)
        return LoHaLinear(m, adapter_name, config, r, alpha)


class LoKrModel(BaseTuner):
    prefix = 'lokr_'

    def _create(self, name, m, config, adapter_name):
        r = next((v for k, v in config.rank_pattern.items() if re.search(k, name)), config.r)
        alpha = next((v for k, v in config.alpha_pattern.items() if re.search(k, name)), config.alpha)
        return LoKrLinear(m, adapter_name, config, r, alpha)


class VeraModel(BaseTuner):
    prefix = 'vera_lambda_'

    def _inject(self, config, adapter_name):
        targets = self._resolve_targets(config)
        hits = [m for n, m in self.model.named_modules() if n and _matches(n, targets) and _is_linear(m)]
        if not hits:
            raise ValueError(f'Target modules {targets} not found in the base model.')
        from vectorphile.transformers.models._common import Conv1D
        dims = [(m.weight.shape[1], m.weight.shape[0]) if isinstance(m, Conv1D) else tuple(m.weight.shape) for m in hits]
        out_dim = max(d[0] for d in dims)
        in_dim = max(d[1] for d in dims)
        g = vp.Generator().manual_seed(config.projection_prng_key) if hasattr(vp, 'Generator') else None

        def kaiming(shape):
            fan = shape[1]
            bound = math.sqrt(3.0) * math.sqrt(2) / math.sqrt(fan)
            t = vp.rand(*shape, generator=g) if g is not None else vp.rand(*shape)
            return t * (2 * bound) - bound
        self.vera_A = nn.BufferDict({adapter_name: kaiming((config.r, in_dim))}) if hasattr(nn, 'BufferDict') else None
        if self.vera_A is None:
            self.vera_A = _BufferDict({adapter_name: kaiming((config.r, in_dim))})
            self.vera_B = _BufferDict({adapter_name: kaiming((out_dim, config.r))})
        else:
            self.vera_B = nn.BufferDict({adapter_name: kaiming((out_dim, config.r))})
        super()._inject(config, adapter_name)

    def _create(self, name, m, config, adapter_name):
        return VeraLinear(m, adapter_name, config, self.vera_A, self.vera_B)


class _BufferDict(nn.Module):
    def __init__(self, d=None):
        super().__init__()
        for k, v in (d or {}).items():
            self.register_buffer(k, v)

    def __getitem__(self, k):
        return self._buffers[k]

    def __setitem__(self, k, v):
        self.register_buffer(k, v)

    def __contains__(self, k):
        return k in self._buffers

    def keys(self):
        return self._buffers.keys()

    def values(self):
        return self._buffers.values()

    def __len__(self):
        return len(self._buffers)


class IA3Model(BaseTuner):
    prefix = 'ia3_'

    def _default_targets(self, mt):
        return IA3_TARGETS.get(mt)

    def _resolve_targets(self, config):
        t = super()._resolve_targets(config)
        if config.feedforward_modules is None and config.target_modules is None:
            config.feedforward_modules = IA3_FEEDFORWARD.get(getattr(self.model.config, 'model_type', None))
        return t

    def _create(self, name, m, config, adapter_name):
        ff = _matches(name, config.feedforward_modules)
        return IA3Linear(m, adapter_name, config, ff)


class OFTModel(BaseTuner):
    prefix = 'oft_'

    def _create(self, name, m, config, adapter_name):
        return OFTLinear(m, adapter_name, config)


class BOFTModel(BaseTuner):
    prefix = 'boft_'

    def _create(self, name, m, config, adapter_name):
        return BOFTLinear(m, adapter_name, config)


class FourierFTModel(BaseTuner):
    prefix = 'fourierft_'

    def _create(self, name, m, config, adapter_name):
        n = next((v for k, v in config.n_frequency_pattern.items() if re.search(k, name)), config.n_frequency)
        return FourierFTLinear(m, adapter_name, config, n)


class LNTuningModel(BaseTuner):
    prefix = 'ln_tuning_'

    def _resolve_targets(self, config):
        if config.target_modules is not None:
            return config.target_modules
        return sorted({n.rsplit('.', 1)[-1] for n, m in self.model.named_modules()
                       if n and (isinstance(m, nn.LayerNorm) or type(m).__name__.endswith('RMSNorm'))})

    def _skip(self, name, m):
        return not (isinstance(m, nn.LayerNorm) or type(m).__name__.endswith('RMSNorm'))

    def _create(self, name, m, config, adapter_name):
        return LNTuningLayer(m, adapter_name)


_TUNERS = {PeftType.LORA: LoraModel, PeftType.ADALORA: AdaLoraModel, PeftType.LOHA: LoHaModel, PeftType.LOKR: LoKrModel,
           PeftType.VERA: VeraModel, PeftType.IA3: IA3Model, PeftType.OFT: OFTModel, PeftType.BOFT: BOFTModel,
           PeftType.FOURIERFT: FourierFTModel, PeftType.LN_TUNING: LNTuningModel}


# ================================================================ prompt learning
class PromptEmbedding(nn.Module):
    def __init__(self, config, word_embeddings):
        super().__init__()
        n = config.num_virtual_tokens * config.num_transformer_submodules
        self.embedding = nn.Embedding(n, config.token_dim)
        if config.prompt_tuning_init == 'TEXT' and config.prompt_tuning_init_text:
            from vectorphile.transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(config.tokenizer_name_or_path, **(config.tokenizer_kwargs or {}))
            ids = tok(config.prompt_tuning_init_text)['input_ids']
            ids = (ids * (n // max(1, len(ids)) + 1))[:n]
            with vp.no_grad():
                self.embedding.weight.copy_(word_embeddings(vp.tensor(ids, dtype=vp.long)).detach())
        elif config.prompt_tuning_init == 'SAMPLE_VOCAB':
            idx = vp.randint(0, word_embeddings.weight.shape[0], (n,))
            with vp.no_grad():
                self.embedding.weight.copy_(word_embeddings(idx).detach())

    def forward(self, indices):
        return self.embedding(indices)


class PromptEncoder(nn.Module):
    """P-tuning's encoder (Liu et al. 2021): an MLP or LSTM over trainable embeddings."""

    def __init__(self, config):
        super().__init__()
        d, h = config.token_dim, config.encoder_hidden_size or config.token_dim
        n = config.num_virtual_tokens * config.num_transformer_submodules
        self.embedding = nn.Embedding(n, d)
        self.kind = config.encoder_reparameterization_type
        if self.kind == 'MLP':
            self.mlp_head = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, d))
        else:
            self.lstm_head = nn.LSTM(d, h, num_layers=config.encoder_num_layers, dropout=config.encoder_dropout, bidirectional=True,
                                     batch_first=True)
            self.mlp_head = nn.Sequential(nn.Linear(2 * h, 2 * h), nn.ReLU(), nn.Linear(2 * h, d))

    def forward(self, indices):
        e = self.embedding(indices)
        if self.kind == 'MLP':
            return self.mlp_head(e)
        return self.mlp_head(self.lstm_head(e)[0])


class PrefixEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        n = config.num_virtual_tokens
        out = config.num_layers * 2 * config.token_dim
        self.prefix_projection = config.prefix_projection
        if self.prefix_projection:
            h = config.encoder_hidden_size or config.token_dim
            self.embedding = nn.Embedding(n, config.token_dim)
            self.transform = nn.Sequential(nn.Linear(config.token_dim, h), nn.Tanh(), nn.Linear(h, out))
        else:
            self.embedding = nn.Embedding(n, out)

    def forward(self, prefix):
        if self.prefix_projection:
            return self.transform(self.embedding(prefix))
        return self.embedding(prefix)


def _prepare_prompt_config(config, model):
    mc = model.config
    if config.num_layers is None:
        config.num_layers = mc.num_hidden_layers
    if config.token_dim is None:
        config.token_dim = mc.hidden_size
    if config.num_attention_heads is None:
        config.num_attention_heads = mc.num_attention_heads
    if config.num_transformer_submodules is None:
        config.num_transformer_submodules = 2 if getattr(mc, 'is_encoder_decoder', False) else 1
    kvh = getattr(mc, 'num_key_value_heads', None)
    if config.peft_type == PeftType.PREFIX_TUNING and kvh and kvh != config.num_attention_heads:
        config.token_dim = config.token_dim // config.num_attention_heads * kvh
        config.num_attention_heads = kvh
    if config.peft_type == PeftType.PREFIX_TUNING:
        hd = getattr(mc, 'head_dim', None)
        if hd and hd * config.num_attention_heads != config.token_dim:
            config.token_dim = hd * config.num_attention_heads
    return config


# ================================================================ PeftModel
class PeftModel(nn.Module):
    def __init__(self, model, peft_config, adapter_name='default', **kwargs):
        super().__init__()
        self.active_adapter = adapter_name
        self.peft_type = peft_config.peft_type
        self.special_peft_forward_args = {'adapter_names'}
        if peft_config.base_model_name_or_path is None:
            peft_config.base_model_name_or_path = getattr(model, 'name_or_path', None) or getattr(model.config, 'name_or_path', None)
        self.peft_config = {adapter_name: peft_config}
        if peft_config.is_prompt_learning:
            _prepare_prompt_config(peft_config, model)
            self.base_model = model
            for p in model.parameters():
                p.requires_grad_(False)
            self.word_embeddings = model.get_input_embeddings()
            if peft_config.peft_type == PeftType.PROMPT_TUNING:
                enc = PromptEmbedding(peft_config, self.word_embeddings)
            elif peft_config.peft_type == PeftType.P_TUNING:
                enc = PromptEncoder(peft_config)
            else:
                enc = PrefixEncoder(peft_config)
            self.prompt_encoder = nn.ModuleDict({adapter_name: enc})
            n = peft_config.num_virtual_tokens * peft_config.num_transformer_submodules
            self.prompt_tokens = {adapter_name: vp.arange(n)}
        else:
            self.base_model = _TUNERS[peft_config.peft_type](model, peft_config, adapter_name)
        self._setup_modules_to_save(peft_config, adapter_name)
        if peft_config.inference_mode:
            for p in self.parameters():
                p.requires_grad_(False)

    # --------------------------------------------------- structure
    def _inner(self):
        return self.base_model if self.peft_config[self.active_adapter].is_prompt_learning else self.base_model.model

    def get_base_model(self):
        return self._inner()

    @property
    def active_peft_config(self):
        return self.peft_config[self.active_adapter]

    @property
    def active_adapters(self):
        return [self.active_adapter]

    def _setup_modules_to_save(self, config, adapter_name):
        names = list(config.modules_to_save or [])
        if config.task_type in ('SEQ_CLS', 'TOKEN_CLS', 'QUESTION_ANS'):
            for extra in ('classifier', 'score', 'qa_outputs'):
                if extra not in names:
                    names.append(extra)
        if config.modules_to_save is None and names:
            config.modules_to_save = None if not names else names
        root = self._inner()
        wrapped = []
        for name, m in list(root.named_modules()):
            if not name or isinstance(m, ModulesToSaveWrapper):
                continue
            if any(name == t or name.endswith('.' + t) for t in names) and not any(name.startswith(w + '.') for w in wrapped):
                if not any(True for _ in m.parameters()):
                    continue
                _set_module(root, name, ModulesToSaveWrapper(m, adapter_name))
                wrapped.append(name)
        if wrapped and config.modules_to_save is not None:
            config.modules_to_save = sorted(set(config.modules_to_save) | {w.rsplit('.', 1)[-1] for w in wrapped})
        self.modules_to_save = set(wrapped)

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            mods = self.__dict__.get('_modules', {})
            if 'base_model' in mods:
                return getattr(mods['base_model'], name)
            raise

    @property
    def config(self):
        return self._inner().config

    def get_input_embeddings(self):
        return self._inner().get_input_embeddings()

    def can_generate(self):
        return hasattr(self._inner(), 'generate')

    def print_trainable_parameters(self):
        tr, tot = self.get_nb_trainable_parameters()
        print(f'trainable params: {tr:,d} || all params: {tot:,d} || trainable%: {100 * tr / tot:.4f}')

    def get_nb_trainable_parameters(self):
        tr = sum(p.numel() for p in self.parameters() if p.requires_grad)
        tot = sum(p.numel() for p in self.parameters())
        return tr, tot

    @contextlib.contextmanager
    def disable_adapter(self):
        cfg = self.active_peft_config
        if cfg.is_prompt_learning:
            old = self.__dict__.get('_prompt_off', False)
            object.__setattr__(self, '_prompt_off', True)
            try:
                yield
            finally:
                object.__setattr__(self, '_prompt_off', old)
            return
        layers = [m for m in self.modules() if isinstance(m, (_AdapterLayer, LNTuningLayer, ModulesToSaveWrapper))]
        for m in layers:
            m.disable_adapters = True
        try:
            yield
        finally:
            for m in layers:
                m.disable_adapters = False

    def merge_and_unload(self, progressbar=False, safe_merge=False, adapter_names=None):
        if self.active_peft_config.is_prompt_learning:
            raise ValueError('Prompt-learning adapters cannot be merged into the model.')
        return self.base_model.merge_and_unload()

    def unload(self):
        return self.base_model.unload()

    def set_adapter(self, adapter_name):
        if adapter_name not in self.peft_config:
            raise ValueError(f'Adapter {adapter_name} not found.')

    # --------------------------------------------------- state
    def _adapter_state(self):
        cfg = self.active_peft_config
        a = self.active_adapter
        out = {}
        if cfg.is_prompt_learning:
            enc = self.prompt_encoder[a]
            if cfg.peft_type == PeftType.PREFIX_TUNING and not getattr(enc, 'prefix_projection', False):
                out['prompt_embeddings'] = enc.embedding.weight.detach()
            elif cfg.inference_mode:
                out['prompt_embeddings'] = enc.embedding.weight.detach()
            else:
                with vp.no_grad():
                    out['prompt_embeddings'] = enc(self.prompt_tokens[a]).detach()
            for name, m in self.base_model.named_modules():
                if isinstance(m, ModulesToSaveWrapper):
                    for k, v in m.modules_to_save[a].state_dict(keep_vars=True).items():
                        out[f'base_model.{name}.{k}'] = v
            return out
        tag = f'.{a}'
        for k, v in self.state_dict(keep_vars=True).items():
            if '.original_module.' in k or '.base_layer.' in k:
                continue
            if '.modules_to_save.' in k:
                out[k.replace(f'.modules_to_save{tag}', '')] = v
                continue
            if isinstance(self.base_model, VeraModel) and k.startswith('base_model.vera_'):
                if self.active_peft_config.save_projection:
                    out[k.replace(tag, '')] = v
                continue
            if any(p in k for p in self._adapter_prefixes()):
                k2 = k.replace(tag, '')
                if k2.endswith('lora_magnitude_vector.weight'):
                    k2 = k2[:-len('.weight')]
                out[k2] = v
        return out

    def _adapter_prefixes(self):
        t = self.active_peft_config.peft_type
        return {PeftType.LORA: ('lora_',), PeftType.ADALORA: ('lora_',), PeftType.LOHA: ('hada_',), PeftType.LOKR: ('lokr_',),
                PeftType.VERA: ('vera_lambda_',), PeftType.IA3: ('ia3_',), PeftType.OFT: ('oft_',), PeftType.BOFT: ('boft_',),
                PeftType.FOURIERFT: ('fourierft_',), PeftType.LN_TUNING: ('ln_tuning_layers',)}[t]

    def save_pretrained(self, save_directory, safe_serialization=True, selected_adapters=None, **kwargs):
        from vectorphile import safetensors as st
        os.makedirs(save_directory, exist_ok=True)
        sd = {k: (v if isinstance(v, vp.Tensor) else vp.tensor(v)).detach().contiguous() for k, v in self._adapter_state().items()}
        st.save_file(sd, os.path.join(save_directory, SAFETENSORS_WEIGHTS_NAME), metadata={'format': 'pt'})
        cfg = copy.deepcopy(self.active_peft_config)
        cfg.inference_mode = True
        cfg.save_pretrained(save_directory)

    def load_adapter(self, path, adapter_name='default', is_trainable=False, **hub):
        from vectorphile.transformers.configuration_utils import resolve_file
        from vectorphile import safetensors as st
        f = resolve_file(path, SAFETENSORS_WEIGHTS_NAME, missing_ok=True, **hub)
        if f is not None:
            sd = st.load_file(f)
        else:
            sd = vp.load(resolve_file(path, WEIGHTS_NAME, **hub), map_location='cpu', weights_only=True)
        self._load_adapter_state(sd)
        if not is_trainable:
            for p in self.parameters():
                p.requires_grad_(False)
            self.eval()

    def _load_adapter_state(self, sd):
        cfg = self.active_peft_config
        a = self.active_adapter
        own = dict(self.state_dict(keep_vars=True))
        if cfg.is_prompt_learning:
            pe = sd.pop('prompt_embeddings')
            enc = self.prompt_encoder[a]
            enc.embedding.weight._data = pe._data.astype('float32') if hasattr(pe, '_data') else vp.tensor(pe)._data
            if cfg.peft_type != PeftType.PREFIX_TUNING or not getattr(enc, 'prefix_projection', False):
                object.__setattr__(self, '_use_stored_prompts', True)
        tag = f'.{a}'
        missing = []
        for k, v in sd.items():
            cands = [k]
            base, _, leaf = k.rpartition('.')
            cands.append(f'{base}{tag}.{leaf}')            # ...lora_A.weight -> ...lora_A.default.weight
            cands.append(f'{k}{tag}')                      # ...hada_w1_a -> ...hada_w1_a.default
            cands.append(f'{k}{tag}.weight')               # ...lora_magnitude_vector -> ...lora_magnitude_vector.default.weight
            cands.append(f'{base}.modules_to_save{tag}.{leaf}')
            parts = k.split('.')
            for i in range(len(parts) - 1, 0, -1):         # modules_to_save heads with nested modules (classifier.dense.weight)
                cands.append('.'.join(parts[:i]) + f'.modules_to_save{tag}.' + '.'.join(parts[i:]))
            if k.startswith('base_model.vera_'):
                cands.append(f'{k}{tag}')
            hit = next((c for c in cands if c in own), None)
            if hit is None:
                missing.append(k)
                continue
            t = own[hit]
            nd = v._data if isinstance(v, vp.Tensor) else vp.tensor(v)._data
            if tuple(nd.shape) != tuple(t.shape):
                raise ValueError(f'{k}: adapter has shape {tuple(nd.shape)}, the model expects {tuple(t.shape)}')
            t._data = nd.astype(str(t._data.dtype))
        if missing:
            import warnings
            warnings.warn(f'Unexpected keys in the adapter: {missing[:6]}')

    @classmethod
    def from_pretrained(cls, model, model_id, adapter_name='default', is_trainable=False, config=None, **kwargs):
        from vectorphile.transformers.configuration_utils import _HUB_KW
        hub = {k: kwargs.pop(k) for k in list(kwargs) if k in _HUB_KW}
        config = config or PeftConfig.from_pretrained(model_id, **hub)
        config.inference_mode = not is_trainable
        klass = cls if cls is not PeftModel else _TASK_CLASSES.get(config.task_type, PeftModel)
        pm = klass(model, config, adapter_name)
        pm.load_adapter(model_id, adapter_name, is_trainable=is_trainable, **hub)
        return pm

    # --------------------------------------------------- forward
    def _prompts(self, batch_size):
        cfg = self.active_peft_config
        a = self.active_adapter
        enc = self.prompt_encoder[a]
        if self.__dict__.get('_use_stored_prompts') or cfg.inference_mode:
            p = enc.embedding.weight
        else:
            p = enc(self.prompt_tokens[a])
        if cfg.peft_type == PeftType.PREFIX_TUNING:
            n, L, H = cfg.num_virtual_tokens, cfg.num_layers, cfg.num_attention_heads
            kv = p.unsqueeze(0).expand(batch_size, *p.shape).reshape(batch_size, n, L * 2, H, cfg.token_dim // H)
            kv = kv.permute(2, 0, 3, 1, 4)   # (2L, B, H, n, hd)
            return tuple((kv[2 * i], kv[2 * i + 1]) for i in range(L))
        return p.unsqueeze(0).expand(batch_size, *p.shape)

    def _prompt_forward(self, input_ids=None, attention_mask=None, inputs_embeds=None, labels=None, causal=False, **kwargs):
        cfg = self.active_peft_config
        if self.__dict__.get('_prompt_off'):
            return self.base_model(input_ids=input_ids, attention_mask=attention_mask, inputs_embeds=inputs_embeds, labels=labels, **kwargs)
        B = (input_ids if input_ids is not None else inputs_embeds).shape[0]
        n = cfg.num_virtual_tokens
        if attention_mask is not None:
            attention_mask = vp.cat([vp.ones(B, n, dtype=attention_mask.dtype), vp.as_tensor(attention_mask)], 1)
        kwargs.pop('position_ids', None)
        if cfg.peft_type == PeftType.PREFIX_TUNING:
            past = self._prompts(B)
            kwargs.pop('use_cache', None)   # the prefix is passed as a fresh cache that is not kept
            return self.base_model(input_ids=input_ids, attention_mask=attention_mask, inputs_embeds=inputs_embeds, labels=labels,
                                   past_key_values=past, use_cache=False, **kwargs)
        if kwargs.get('token_type_ids') is not None:
            kwargs['token_type_ids'] = vp.cat([vp.zeros(B, n, dtype=vp.long), kwargs['token_type_ids']], 1)
        if inputs_embeds is None:
            inputs_embeds = self.word_embeddings(input_ids)
        inputs_embeds = vp.cat([self._prompts(B).to(inputs_embeds.dtype), inputs_embeds], 1)
        if causal and labels is not None:
            labels = vp.cat([vp.full((B, n), -100, dtype=vp.long), labels], 1)
        return self.base_model(inputs_embeds=inputs_embeds, attention_mask=attention_mask, labels=labels, **kwargs)

    def forward(self, *args, **kwargs):
        if self.active_peft_config.is_prompt_learning:
            return self._prompt_forward(*args, **kwargs)
        return self.base_model(*args, **kwargs)

    def generate(self, *args, **kwargs):
        return self._inner().generate(*args, **kwargs)


class PeftModelForSequenceClassification(PeftModel):
    def forward(self, input_ids=None, attention_mask=None, inputs_embeds=None, labels=None, **kwargs):
        if self.active_peft_config.is_prompt_learning:
            return self._prompt_forward(input_ids=input_ids, attention_mask=attention_mask, inputs_embeds=inputs_embeds, labels=labels, **kwargs)
        return self.base_model(input_ids=input_ids, attention_mask=attention_mask, inputs_embeds=inputs_embeds, labels=labels, **kwargs)


class PeftModelForTokenClassification(PeftModelForSequenceClassification):
    pass


class PeftModelForCausalLM(PeftModel):
    def forward(self, input_ids=None, attention_mask=None, inputs_embeds=None, labels=None, **kwargs):
        if self.active_peft_config.is_prompt_learning:
            return self._prompt_forward(input_ids=input_ids, attention_mask=attention_mask, inputs_embeds=inputs_embeds, labels=labels,
                                        causal=True, **kwargs)
        return self.base_model(input_ids=input_ids, attention_mask=attention_mask, inputs_embeds=inputs_embeds, labels=labels, **kwargs)

    def generate(self, *args, **kwargs):
        cfg = self.active_peft_config
        inner = self._inner()
        if not cfg.is_prompt_learning or self.__dict__.get('_prompt_off'):
            return inner.generate(*args, **kwargs)
        return _PromptGenerator(self).generate(*args, **kwargs)


class _PromptGenerator:
    """Runs GenerationMixin.generate on the base model with the virtual tokens in the first step and in the cache afterwards."""

    def __init__(self, pm):
        self.pm = pm

    def generate(self, inputs=None, **kwargs):
        from vectorphile.transformers.cache_utils import DynamicCache
        pm, base = self.pm, self.pm._inner()
        cfg = pm.active_peft_config
        n = cfg.num_virtual_tokens
        orig_step = base._step

        def step(ids, mask, cache, use_cache):
            B = ids.shape[0]
            full_mask = vp.cat([vp.ones(B, n, dtype=mask.dtype), mask], 1)
            pos = full_mask.long().cumsum(-1) - 1
            pos = pos.masked_fill(full_mask == 0, 1)
            first = cache is None or cache.get_seq_length() == 0
            if cfg.peft_type == PeftType.PREFIX_TUNING:
                if first:
                    cache = DynamicCache(list(pm._prompts(B)))
                seen = cache.get_seq_length() - n
                new = ids[:, seen:]
                out = base(input_ids=new, attention_mask=full_mask, position_ids=pos[:, -new.shape[1]:], past_key_values=cache, use_cache=True)
                return out.logits[:, -1, :].float(), out.past_key_values
            if first:
                cache = DynamicCache()
                emb = vp.cat([pm._prompts(B), pm.word_embeddings(ids)], 1)
                out = base(inputs_embeds=emb, attention_mask=full_mask, position_ids=pos, past_key_values=cache, use_cache=True)
            else:
                seen = cache.get_seq_length() - n
                new = ids[:, seen:]
                out = base(input_ids=new, attention_mask=full_mask, position_ids=pos[:, -new.shape[1]:], past_key_values=cache, use_cache=True)
            return out.logits[:, -1, :].float(), out.past_key_values
        base._step = step
        try:
            kwargs['use_cache'] = True
            if kwargs.get('num_beams', 1) not in (None, 1):
                raise NotImplementedError('Beam search with prompt-learning adapters is not available; use greedy decoding or sampling.')
            return base.generate(inputs, **kwargs)
        finally:
            base.__dict__.pop('_step', None)


_TASK_CLASSES = {'SEQ_CLS': PeftModelForSequenceClassification, 'CAUSAL_LM': PeftModelForCausalLM, 'TOKEN_CLS': PeftModelForTokenClassification}


def get_peft_model(model, peft_config, adapter_name='default', mixed=False, autocast_adapter_dtype=True, revision=None, **kwargs):
    if peft_config.base_model_name_or_path is None:
        peft_config.base_model_name_or_path = getattr(model, 'name_or_path', None) or model.config.name_or_path
    klass = _TASK_CLASSES.get(peft_config.task_type, PeftModel)
    return klass(model, peft_config, adapter_name)


def prepare_model_for_kbit_training(model, use_gradient_checkpointing=True, gradient_checkpointing_kwargs=None):
    for p in model.parameters():
        p.requires_grad_(False)
    if use_gradient_checkpointing and hasattr(model, 'gradient_checkpointing_enable'):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs)
    return model


def get_peft_model_state_dict(model, state_dict=None, adapter_name='default', **kwargs):
    return model._adapter_state()


def set_peft_model_state_dict(model, peft_model_state_dict, adapter_name='default', **kwargs):
    model._load_adapter_state(dict(peft_model_state_dict))


class _AutoPeft:
    _task = None
    _auto = None

    @classmethod
    def from_pretrained(cls, path, adapter_name='default', is_trainable=False, config=None, **kwargs):
        import vectorphile.transformers as T
        from vectorphile.transformers.configuration_utils import _HUB_KW
        hub = {k: kwargs[k] for k in kwargs if k in _HUB_KW}
        config = config or PeftConfig.from_pretrained(path, **hub)
        auto = getattr(T, cls._auto)
        extra = {}
        if config.task_type in ('SEQ_CLS', 'TOKEN_CLS'):
            n = _head_size(path, hub)   # the base checkpoint's head is not the adapter's: size it from the saved head
            if n:
                extra['num_labels'] = n
        base = auto.from_pretrained(config.base_model_name_or_path, revision=config.revision, **{**kwargs, **extra})
        return _TASK_CLASSES.get(config.task_type, PeftModel).from_pretrained(base, path, adapter_name, is_trainable, config, **hub)


def _head_size(path, hub):
    from vectorphile.transformers.configuration_utils import resolve_file
    from vectorphile import safetensors as st
    f = resolve_file(path, SAFETENSORS_WEIGHTS_NAME, missing_ok=True, **hub)
    if f is None:
        return None
    with st.safe_open(f, framework='vp') as fh:
        keys = list(fh.keys())
        for k in keys:
            if re.search(r'\.(score|classifier|classifier\.out_proj)\.weight$', k):
                return fh.get_tensor(k).shape[0]
    return None


class AutoPeftModelForCausalLM(_AutoPeft):
    _auto = 'AutoModelForCausalLM'


class AutoPeftModelForSequenceClassification(_AutoPeft):
    _auto = 'AutoModelForSequenceClassification'


class AutoPeftModelForTokenClassification(_AutoPeft):
    _auto = 'AutoModelForTokenClassification'


class AutoPeftModel(_AutoPeft):
    _auto = 'AutoModel'


TRANSFORMERS_MODELS_TO_IA3_TARGET_MODULES_MAPPING = IA3_TARGETS
TRANSFORMERS_MODELS_TO_IA3_FEEDFORWARD_MODULES_MAPPING = IA3_FEEDFORWARD
TRANSFORMERS_MODELS_TO_LORA_TARGET_MODULES_MAPPING = LORA_TARGETS
