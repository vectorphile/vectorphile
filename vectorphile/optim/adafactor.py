"""Optimizers that keep the mean square of a matrix as one number per row and column."""
import math

from vectorphile._core import ops as _O
from vectorphile.optim.optimizer import Optimizer, add, average, like, rms, slot


def _factored(s, name, x, q, beta):
    """Updates the means of q over rows and over columns; returns 1 / sqrt of the matrix they stand for"""
    r, c = slot(s, name + '_row', _O.empty(x.shape[:-1], q.dtype)), slot(s, name + '_col', _O.empty(x.shape[:-2] + x.shape[-1:], q.dtype))
    average(r, q.mean(-1), beta); average(c, q.mean(-2), beta)
    return (1 / _O.sqrt(r / r.mean(-1, True))).unsqueeze(-1) * (1 / _O.sqrt(c)).unsqueeze(-2)


class AdaFactor(Optimizer):
    """Adafactor (Shazeer & Stern 2018), as used for T5. Without lr the rate follows from the step number (relative_step) and, with
    scale_parameter, from the size of the tensor. beta1 adds momentum."""

    def __init__(self, params, lr=None, eps=(1e-30, 1e-3), clip_threshold: float = 1.0, decay_rate: float = -0.8, beta1=None, weight_decay: float = 0.0, scale_parameter: bool = True,
                 relative_step: bool = None, warmup_init: bool = False):
        relative_step = lr is None if relative_step is None else relative_step
        if relative_step and lr is not None: raise ValueError("relative_step computes the rate; leave out lr or set relative_step=False")
        if warmup_init and not relative_step: raise ValueError("warmup_init needs relative_step=True")
        super().__init__(params, dict(lr=lr, eps=eps, clip_threshold=clip_threshold, decay_rate=decay_rate, beta1=beta1, weight_decay=weight_decay, scale_parameter=scale_parameter,
                                      relative_step=relative_step, warmup_init=warmup_init))

    def update(self, x, g, s, o):
        t = s['step']; lr = min(1e-6 * t if o['warmup_init'] else 1e-2, 1 / math.sqrt(t)) if o['relative_step'] else o['lr']
        if o['scale_parameter']: lr *= max(o['eps'][1], rms(x))
        beta = 1 - t ** o['decay_rate']; q = g * g + o['eps'][0]
        if x.ndim >= 2: u = _factored(s, 'exp_avg_sq', x, q, beta) * g
        else: v = slot(s, 'exp_avg_sq', x); average(v, q, beta); u = g / _O.sqrt(v)
        u = u * (lr / max(1.0, rms(u) / o['clip_threshold']))
        if o['beta1'] is not None: m = slot(s, 'exp_avg', x); average(m, u, o['beta1']); u = m
        if o['weight_decay']: x *= 1 - o['weight_decay'] * lr
        x -= u


class CAME(Optimizer):
    """Adafactor with momentum, whose steps are damped where they differ much from their mean (Luo et al. 2023)."""

    def __init__(self, params, lr: float = 2e-4, betas=(0.9, 0.999, 0.9999), eps=(1e-30, 1e-16), weight_decay: float = 0.0, clip_threshold: float = 1.0):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, clip_threshold=clip_threshold))

    def update(self, x, g, s, o):
        b1, b2, b3 = o['betas']; q = g * g + o['eps'][0]
        if x.ndim >= 2: u = _factored(s, 'exp_avg_sq', x, q, b2) * g
        else: v = slot(s, 'exp_avg_sq', x); average(v, q, b2); u = g / _O.sqrt(v)
        u = u / max(1.0, rms(u) / o['clip_threshold']); m = slot(s, 'exp_avg', x); average(m, u, b1); r = (u - m) ** 2 + o['eps'][1]
        step = _factored(s, 'exp_avg_res', x, r, b3) * m if x.ndim >= 2 else m
        if o['weight_decay']: x *= 1 - o['weight_decay'] * o['lr']
        x -= step * o['lr']


Adafactor = AdaFactor
