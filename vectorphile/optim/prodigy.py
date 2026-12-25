"""Prodigy: Adam that finds its own learning rate (Mishchenko & Defazio 2023)."""
import math

from vectorphile._core._load import C as _C
from vectorphile._core import ops as _O
from vectorphile.core.engine import enable_grad, no_grad
from vectorphile.optim.optimizer import Optimizer, add, average, average_square, calc, descend, slot, total


class Prodigy(Optimizer):
    """Leave lr at 1: the steps are lr * d, where d is an estimate of the distance from the start to the solution. estimated_lr shows it."""

    def __init__(self, params, lr: float = 1.0, betas=(0.9, 0.999), beta3: float = None, eps: float = 1e-8, weight_decay: float = 0.0, d0: float = 1e-6, d_coef: float = 1.0, growth_rate: float = math.inf):
        super().__init__(params, dict(lr=lr, betas=betas, beta3=math.sqrt(betas[1]) if beta3 is None else beta3, eps=eps, weight_decay=weight_decay, d=d0, d0=d0, d_max=d0, d_numerator=0.0,
                                      d_coef=d_coef, growth_rate=growth_rate, k=0))

    @property
    def estimated_lr(self) -> float: o = self.param_groups[0]; return o['lr'] * o['d']

    def step(self, closure=None):
        loss = None
        if closure is not None:
            with enable_grad(): loss = closure()
        with no_grad():
            o = self.param_groups[0]; (b1, b2), b3, d, k = o['betas'], o['beta3'], o['d'], o['k']; bias = math.sqrt(1 - b2 ** (k + 1)) / (1 - b1 ** (k + 1)); dlr = d * o['lr'] * bias
            up, down, work = b3 * o['d_numerator'], 0.0, []
            for group in self.param_groups:
                for p in group['params']:
                    if p.grad is None: continue
                    s = self.state.setdefault(p, {'step': 0}); s['step'] += 1; _C.own(p); x = p._data; g = p.grad._data.astype(calc(x), copy=False).contiguous()
                    if 'p0' not in s: s['p0'] = x.astype(calc(x), copy=True)
                    m, v, w = slot(s, 'exp_avg', x), slot(s, 'exp_avg_sq', x), slot(s, 's', x)
                    if o['lr'] > 0: up += (1 - b3) * d * dlr * float((g * (s['p0'] - x)).astype('float64').sum()); average(m, g, b1, d * (1 - b1)); average_square(v, g, b2, d * d * (1 - b2)); average(w, g, b3, (1 - b3) * d * dlr); down += float(abs(w).astype('float64').sum())
                    work.append((x, m, v, group))
            if o['lr'] > 0 and down > 0:
                hat = o['d_coef'] * up / down; d = max(d, hat) if d == o['d0'] else d; top = max(o['d_max'], hat); d = min(top, d * o['growth_rate'])
                for group in self.param_groups: group.update(d_numerator=up, d=d, d_max=top)
            for x, m, v, group in work:
                if group['weight_decay']: x *= 1 - group['weight_decay'] * dlr
                descend(x, m, v, dlr, 1.0, d * group['eps'])
            for group in self.param_groups: group['k'] = k + 1
        return loss
