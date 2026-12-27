"""Pieces shared by the model families: activations, RMSNorm, rotary embeddings, GPT-2's Conv1D, attention with padding, losses."""
import math

import vectorphile as vp
import vectorphile.nn as nn
import vectorphile.nn.functional as F


def _gelu_new(x):
    return F.gelu(x, approximate='tanh')


def _quick_gelu(x):
    return x * vp.sigmoid(1.702 * x)


def _late(mod, name):
    """Looks the function up at call time, so a wrapper installed later (the ONNX tracer) is the one that runs."""
    def f(x, *a, **k):
        return getattr(mod, name)(x, *a, **k)
    f.__name__ = name
    return f


ACT2FN = {'gelu': _late(F, 'gelu'), 'gelu_new': _gelu_new, 'gelu_pytorch_tanh': _gelu_new, 'gelu_fast': _gelu_new, 'quick_gelu': _quick_gelu,
          'relu': _late(F, 'relu'), 'silu': _late(F, 'silu'), 'swish': _late(F, 'silu'), 'tanh': _late(vp, 'tanh'),
          'sigmoid': _late(vp, 'sigmoid'), 'gelu_python': _late(F, 'gelu'),
          'mish': lambda x: x * vp.tanh(F.softplus(x)), 'relu2': lambda x: F.relu(x) ** 2}


def act(name):
    if callable(name):
        return name
    try:
        return ACT2FN[name]
    except KeyError:
        raise ValueError(f'activation {name!r} is not available; choose one of {sorted(ACT2FN)}') from None


class RMSNorm(nn.Module):
    """x / sqrt(mean(x^2) + eps) * weight, computed in float32 (Zhang & Sennrich 2019), as LlamaRMSNorm."""

    def __init__(self, hidden_size, eps=1e-6, offset=0.0):
        super().__init__()
        self.weight = nn.Parameter(vp.ones(hidden_size))
        self.variance_epsilon = eps
        self.offset = offset

    def forward(self, x):
        dt = x.dtype
        h = x.float()
        h = h * vp.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
        w = self.weight + self.offset if self.offset else self.weight
        return w * h.to(dt)

    def extra_repr(self):
        return f'{tuple(self.weight.shape)}, eps={self.variance_epsilon}'


class Conv1D(nn.Module):
    """GPT-2's linear layer with the weight stored (in, out): y = x W + b."""

    def __init__(self, nf, nx):
        super().__init__()
        self.nf = nf
        self.weight = nn.Parameter(vp.empty(nx, nf))
        self.bias = nn.Parameter(vp.zeros(nf))
        nn.init.normal_(self.weight, std=0.02)

    def forward(self, x):
        return F.linear(x, self.weight.t(), self.bias)


def rope_inv_freq(config, dim):
    """Inverse frequencies and the attention scaling for the rope_scaling settings transformers supports most."""
    base = float(getattr(config, 'rope_theta', None) or (getattr(config, 'rope_parameters', None) or {}).get('rope_theta', 10000.0))
    inv = [1.0 / (base ** (i / dim)) for i in range(0, dim, 2)]
    rs = getattr(config, 'rope_scaling', None) or getattr(config, 'rope_parameters', None) or {}
    kind = rs.get('rope_type', rs.get('type', 'default')) if rs else 'default'
    scale = 1.0
    if kind == 'linear':
        f = float(rs['factor'])
        inv = [x / f for x in inv]
    elif kind == 'llama3':   # Llama 3.1: low frequencies scaled by factor, high kept, a smooth ramp between
        f, lo, hi = float(rs['factor']), float(rs.get('low_freq_factor', 1.0)), float(rs.get('high_freq_factor', 4.0))
        old = float(rs.get('original_max_position_embeddings', 8192))
        lo_wl, hi_wl = old / lo, old / hi
        out = []
        for x in inv:
            wl = 2 * math.pi / x
            if wl < hi_wl:
                out.append(x)
            elif wl > lo_wl:
                out.append(x / f)
            else:
                s = (old / wl - lo) / (hi - lo)
                out.append((1 - s) * x / f + s * x)
        inv = out
    elif kind == 'yarn':   # YaRN (Peng et al. 2023)
        f = float(rs['factor'])
        old = float(rs.get('original_max_position_embeddings') or getattr(config, 'max_position_embeddings', 2048))
        bf, bs = float(rs.get('beta_fast', 32)), float(rs.get('beta_slow', 1))
        def corr(r):
            return (dim * math.log(old / (r * 2 * math.pi))) / (2 * math.log(base))
        lo_, hi_ = max(math.floor(corr(bf)), 0), min(math.ceil(corr(bs)), dim - 1)
        if lo_ == hi_:
            hi_ += 0.001
        out = []
        for j, x in enumerate(inv):
            ramp = min(max((j - lo_) / (hi_ - lo_), 0.0), 1.0)
            extra = 1 - ramp
            out.append(x / f * (1 - extra) + x * extra)
        inv = out
        mscale = rs.get('attention_factor')
        scale = float(mscale) if mscale is not None else (0.1 * math.log(f) + 1.0 if f > 1 else 1.0)
    elif kind not in ('default', None):
        raise NotImplementedError(f'rope_scaling type {kind!r} is not available in vectorphile yet')
    return inv, scale


class RotaryEmbedding(nn.Module):
    def __init__(self, config, dim=None):
        super().__init__()
        hd = getattr(config, 'head_dim', None) or config.hidden_size // config.num_attention_heads
        pf = getattr(config, 'partial_rotary_factor', None)
        dim = dim or (int(hd * pf) if pf else hd)
        inv, self.attention_scaling = rope_inv_freq(config, dim)
        self.register_buffer('inv_freq', vp.tensor(inv), persistent=False)
        self.dim = dim

    def forward(self, x, position_ids):
        pos = position_ids.float()
        freqs = pos.unsqueeze(-1) * self.inv_freq
        emb = vp.cat([freqs, freqs], -1)
        cos, sin = emb.cos(), emb.sin()
        if self.attention_scaling != 1.0:
            cos, sin = cos * self.attention_scaling, sin * self.attention_scaling
        return cos.to(x.dtype), sin.to(x.dtype)


def rotate_half(x):
    h = x.shape[-1] // 2
    return vp.cat([-x[..., h:], x[..., :h]], -1)


def apply_rotary_pos_emb(q, k, cos, sin):
    """Rotate q and k (B, H, T, d); with cos/sin narrower than d only the first dims rotate (partial rotary)."""
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    r = cos.shape[-1]
    if r == q.shape[-1]:
        return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin
    qr, qp = q[..., :r], q[..., r:]
    kr, kp = k[..., :r], k[..., r:]
    return vp.cat([qr * cos + rotate_half(qr) * sin, qp], -1), vp.cat([kr * cos + rotate_half(kr) * sin, kp], -1)


def padding_mask(attention_mask, T, causal):
    """(mask, keep) for attend() from a (B, S) 0/1 mask, or None when nothing is padded. mask is boolean (B, 1, T, S), True where
    attention is allowed. Causal query rows that see no real key (left padding) get a zero output, as transformers' SDPA path gives:
    they attend to everything (no NaN) and keep (B, 1, T, 1) zeroes them afterwards."""
    if attention_mask is None:
        return None
    m = vp.as_tensor(attention_mask)
    if m.ndim == 4:
        return (m, None)
    from vectorphile.onnx import is_in_onnx_export
    if is_in_onnx_export():   # the graph must hold for any mask, so no shortcuts that read the example's values
        valid = m != 0
        key_ok = valid[:, None, None, :]
        if not causal:
            empty = ~valid.any(-1)
            return (key_ok | empty[:, None, None, None], (~empty).float()[:, None, None, None])
        S = m.shape[1]
        seen = (m.long().cumsum(-1) > 0)[:, S - T:]
        return (key_ok | (~seen)[:, None, :, None], seen.float()[:, None, :, None])
    if bool(m.all().item()):
        return None
    valid = m != 0
    key_ok = valid[:, None, None, :]
    if not causal:
        empty = ~valid.any(-1)   # a row with no real token at all
        if bool(empty.any().item()):
            key_ok = key_ok | empty[:, None, None, None]
            return (key_ok, (~empty).float()[:, None, None, None])
        return (key_ok, None)
    S = m.shape[1]
    seen = (m.long().cumsum(-1) > 0)[:, S - T:]          # query at absolute position p sees a real key among 0..p
    if bool(seen.all().item()):
        return (key_ok, None)
    blind = (~seen)[:, None, :, None]
    return (key_ok | blind, seen.float()[:, None, :, None])


def attend(q, k, v, causal, offset=0, mask=None, window=None, dropout=0.0, scale=None):
    """Attention on (B, H, T, d) queries and (B, Hkv, S, d) keys/values, with vectorphile's fused kernel."""
    keep = None
    if isinstance(mask, tuple):
        mask, keep = mask
    y = F.flash_attention(q, k, v, causal=causal, offset=offset, window=window, attn_mask=mask, scale=scale, dropout_p=dropout)
    return y if keep is None else y * keep


def causal_lm_loss(logits, labels, ignore_index=-100, num_items_in_batch=None):
    lg = logits[:, :-1, :].float()
    tg = labels[:, 1:]
    V = lg.shape[-1]
    if num_items_in_batch is not None:
        return F.cross_entropy(lg.reshape(-1, V), tg.reshape(-1), ignore_index=ignore_index, reduction='sum') / num_items_in_batch
    return F.cross_entropy(lg.reshape(-1, V), tg.reshape(-1), ignore_index=ignore_index)


def sequence_classification_loss(config, logits, labels):
    n = config.num_labels
    if config.problem_type is None:
        if n == 1:
            config.problem_type = 'regression'
        elif str(labels.dtype) in ('int64', 'int32', 'int16', 'int8', 'uint8'):
            config.problem_type = 'single_label_classification'
        else:
            config.problem_type = 'multi_label_classification'
    if config.problem_type == 'regression':
        return F.mse_loss(logits.squeeze(), labels.squeeze().float()) if n == 1 else F.mse_loss(logits, labels.float())
    if config.problem_type == 'single_label_classification':
        return F.cross_entropy(logits.reshape(-1, n).float(), labels.reshape(-1))
    return F.binary_cross_entropy_with_logits(logits.float(), labels.float())


def last_token_pool(config, logits, input_ids):
    """The logits at each row's last non-padding token, as transformers' decoder classification heads."""
    B = logits.shape[0]
    pad = config.pad_token_id
    if pad is None and B != 1:
        raise ValueError('Cannot handle batch sizes > 1 if no padding token is defined.')
    if pad is None or input_ids is None:
        idx = vp.full((B,), logits.shape[1] - 1, dtype=vp.long)
    else:
        T = input_ids.shape[1]
        nonpad = (input_ids != pad).long()
        idx = (vp.arange(T).unsqueeze(0) * nonpad).argmax(-1)
    return logits[vp.arange(B), idx]
