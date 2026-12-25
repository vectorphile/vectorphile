"""Stochastic gradient descent."""
from vectorphile._core import ops as _O
from vectorphile.optim.optimizer import Optimizer, add, average, decay, fused, like, slot


class SGD(Optimizer):
    """x -= lr v with v = momentum v + (1 - dampening) g, or v = g without momentum. With nesterov, x -= lr (g + momentum v)."""

    def __init__(self, params, lr=0.01, momentum=0.0, weight_decay=0.0, nesterov=False, dampening=0.0, maximize=False):
        if nesterov and (momentum <= 0 or dampening): raise ValueError("nesterov needs momentum and no dampening")
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay, nesterov=nesterov, dampening=dampening, maximize=maximize))

    def update(self, x, g, s, o):
        mu = o['momentum']; first = 'momentum_buffer' not in s; v = slot(s, 'momentum_buffer', x) if mu else None
        if fused(0, x, g, v, None, None, o['lr'], mu, 1 - o['dampening'], o['weight_decay'], o['nesterov'], first, -1 if o['maximize'] else 1): return
        g = decay(x, g, o)
        if mu: average(v, g, 0.0 if first else mu, 1.0 if first else 1 - o['dampening']); g = g + v * mu if o['nesterov'] else v
        x -= g * o['lr']


class ASGD(Optimizer):
    """Averaged SGD (Polyak & Juditsky 1992). The average of the parameters since step t0 is in state[p]['ax']."""

    def __init__(self, params, lr=0.01, lambd=1e-4, alpha=0.75, t0=1e6, weight_decay=0.0, maximize=False):
        super().__init__(params, dict(lr=lr, lambd=lambd, alpha=alpha, t0=t0, weight_decay=weight_decay, maximize=maximize))

    def update(self, x, g, s, o):
        g = decay(x, g, o); ax = slot(s, 'ax', x); eta, mu = s.get('eta', o['lr']), s.get('mu', 1.0); t = s['step']
        x *= 1 - o['lambd'] * eta; x -= g * eta
        if mu == 1: ax[...] = x
        else: ax += (x - ax) * mu
        s['eta'] = o['lr'] / (1 + o['lambd'] * o['lr'] * t) ** o['alpha']; s['mu'] = 1 / max(1, t - o['t0'])


class Rprop(Optimizer):
    """Resilient backpropagation (Riedmiller & Braun 1993): step sizes of their own for all elements, changed by the signs of the gradients. For full batches."""

    def __init__(self, params, lr=0.01, etas=(0.5, 1.2), step_sizes=(1e-6, 50.0), maximize=False):
        super().__init__(params, dict(lr=lr, etas=etas, step_sizes=step_sizes, maximize=maximize))

    def update(self, x, g, s, o):
        g = decay(x, g, o); size, prev = slot(s, 'step_size', x, o['lr']), slot(s, 'prev', x); same = g * prev
        size *= _O.where(same > 0, o['etas'][1], _O.where(same < 0, o['etas'][0], 1.0)); size[...] = _O.clip(size, *o['step_sizes'])
        g = _O.where(same < 0, 0.0, g); x -= _O.sign(g) * size; prev[...] = g


class LARS(Optimizer):
    """Layer-wise adaptive rate scaling (You et al. 2017) for very large batches: SGD with a rate per tensor, eta |x| / (|g| + weight_decay |x|)."""

    def __init__(self, params, lr: float = 0.1, momentum: float = 0.9, weight_decay: float = 1e-4, eta: float = 0.001, eps: float = 1e-8):
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay, eta=eta, eps=eps))

    def update(self, x, g, s, o):
        from vectorphile.optim.optimizer import length
        wd = o['weight_decay']; a, b = length(x), length(g); k = o['eta'] * a / (b + wd * a + o['eps']) if a > 0 and b > 0 else 1.0
        v = slot(s, 'momentum_buffer', x); average(v, g + x * wd if wd else g, o['momentum'], k); add(x, v, -o['lr'])
