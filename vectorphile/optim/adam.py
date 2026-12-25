"""Adam and its relatives."""
import math

from vectorphile._core import ops as _O
from vectorphile.optim.optimizer import Optimizer, add, average, average_square, decay, descend, fused, length, like, shrink, slot


def adam(x, g, s, o, l2=0.0, factor=1.0, lr=None, betas=None, eps=None):
    """One step of Adam: l2 is added to the gradient (as l2 x), factor multiplies x"""
    lr, (b1, b2), eps, t = o['lr'] if lr is None else lr, betas or o['betas'], o['eps'] if eps is None else eps, s['step']; sign = -1 if o.get('maximize') else 1
    m, v = slot(s, 'exp_avg', x), slot(s, 'exp_avg_sq', x); w = slot(s, 'max_exp_avg_sq', x) if o.get('amsgrad') else None
    rate, scale = lr / (1 - b1 ** t), 1 / math.sqrt(1 - b2 ** t)
    if fused(1, x, g, m, v, w, rate, b1, b2, eps, l2, factor, scale, sign): return
    if sign < 0: g = -g
    if l2: g = g + x * l2
    average(m, g, b1); average_square(v, g, b2)
    if w is not None: w[...] = _O.maximum(w, v); v = w
    if factor != 1: x *= factor
    descend(x, m, v, rate, scale, eps)


class Adam(Optimizer):
    """Adam (Kingma & Ba 2015). weight_decay adds weight_decay * x to the gradient; with decoupled_weight_decay it is AdamW."""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, amsgrad=False, maximize=False, decoupled_weight_decay=False):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, amsgrad=amsgrad, maximize=maximize, decoupled_weight_decay=decoupled_weight_decay))

    def update(self, x, g, s, o):
        wd = o['weight_decay']
        if o['decoupled_weight_decay']: adam(x, g, s, o, 0.0, 1.0 - o['lr'] * wd)
        else: adam(x, g, s, o, wd)


class AdamW(Adam):
    """Adam with decoupled weight decay (Loshchilov & Hutter 2019): x shrinks by the factor 1 - lr * weight_decay in every step."""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01, amsgrad=False, maximize=False):
        super().__init__(params, lr, betas, eps, weight_decay, amsgrad, maximize, True)


class Adamax(Optimizer):
    """Adam with the largest gradient so far in place of the mean square."""

    def __init__(self, params, lr=2e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, maximize=False):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, maximize=maximize))

    def update(self, x, g, s, o):
        b1, b2 = o['betas']; g = decay(x, g, o); m, u = slot(s, 'exp_avg', x), slot(s, 'exp_inf', x)
        average(m, g, b1); u *= b2; u[...] = _O.maximum(u, abs(g) + o['eps']); x -= m / u * (o['lr'] / (1 - b1 ** s['step']))


class NAdam(Optimizer):
    """Adam with Nesterov momentum (Dozat 2016)."""

    def __init__(self, params, lr: float = 2e-3, betas=(0.9, 0.999), eps: float = 1e-8, weight_decay: float = 0.0, momentum_decay: float = 4e-3,
                 decoupled_weight_decay: bool = False, maximize: bool = False):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, momentum_decay=momentum_decay, decoupled_weight_decay=decoupled_weight_decay, maximize=maximize))

    def update(self, x, g, s, o):
        (b1, b2), t, lr = o['betas'], s['step'], o['lr']
        if o['decoupled_weight_decay']: shrink(x, o); g = -g if o['maximize'] else g
        else: g = decay(x, g, o)
        mu, after = (b1 * (1 - 0.5 * 0.96 ** (k * o['momentum_decay'])) for k in (t, t + 1)); p = s['mu_product'] = s.get('mu_product', 1.0) * mu
        m, v = slot(s, 'exp_avg', x), slot(s, 'exp_avg_sq', x); average(m, g, b1); average_square(v, g, b2); scale = 1 / math.sqrt(1 - b2 ** t)
        descend(x, g * (lr * (1 - mu) / (1 - p)) + m * (lr * after / (1 - p * after)), v, 1.0, scale, o['eps'])


class RAdam(Optimizer):
    """Rectified Adam (Liu et al. 2019): plain momentum until the mean square is reliable."""

    def __init__(self, params, lr: float = 1e-3, betas=(0.9, 0.999), eps: float = 1e-8, weight_decay: float = 0.0, decoupled_weight_decay: bool = False, maximize: bool = False):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, decoupled_weight_decay=decoupled_weight_decay, maximize=maximize))

    def update(self, x, g, s, o):
        (b1, b2), t = o['betas'], s['step']
        if o['decoupled_weight_decay']: shrink(x, o); g = -g if o['maximize'] else g
        else: g = decay(x, g, o)
        m, v = slot(s, 'exp_avg', x), slot(s, 'exp_avg_sq', x); average(m, g, b1); average_square(v, g, b2)
        lr, c2, last = o['lr'] / (1 - b1 ** t), 1 - b2 ** t, 2 / (1 - b2) - 1; n = last - 2 * t * b2 ** t / c2
        if n > 5: descend(x, m, v, lr * math.sqrt(c2 * (n - 4) * (n - 2) * last / ((last - 4) * (last - 2) * n)), 1.0, o['eps'])
        else: add(x, m, -lr)


class AdaBelief(Optimizer):
    """Adam that divides by the spread of the gradient around its mean (Zhuang et al. 2020)."""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-16, weight_decay=0.0):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))

    def update(self, x, g, s, o):
        (b1, b2), t = o['betas'], s['step']; shrink(x, o); m, v = slot(s, 'exp_avg', x), slot(s, 'exp_avg_var', x)
        average(m, g, b1); average_square(v, g - m, b2); v += o['eps']; descend(x, m, v, o['lr'] / (1 - b1 ** t), 1 / math.sqrt(1 - b2 ** t), o['eps'])


class Yogi(Optimizer):
    """Adam whose mean square changes slowly when gradients become small (Zaheer et al. 2018)."""

    def __init__(self, params, lr=1e-2, betas=(0.9, 0.999), eps=1e-3, weight_decay=0.0, initial_accumulator=1e-6):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, initial_accumulator=initial_accumulator))

    def update(self, x, g, s, o):
        (b1, b2), t = o['betas'], s['step']; g = decay(x, g, o); k = o['initial_accumulator']; m, v = slot(s, 'exp_avg', x, k), slot(s, 'exp_avg_sq', x, k); q = g * g
        average(m, g, b1); v -= _O.sign(v - q) * q * (1 - b2); descend(x, m, v, o['lr'] / (1 - b1 ** t), 1 / math.sqrt(1 - b2 ** t), o['eps'])


class LAMB(Optimizer):
    """Adam with a rate per tensor, |x| / |update| (You et al. 2020), for very large batches. clamp_value bounds the ratio."""

    def __init__(self, params, lr: float = 1e-3, betas=(0.9, 0.999), eps: float = 1e-6, weight_decay: float = 0.01, clamp_value: float = 10.0):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, clamp_value=clamp_value))

    def update(self, x, g, s, o):
        (b1, b2), t = o['betas'], s['step']; m, v = slot(s, 'exp_avg', x), slot(s, 'exp_avg_sq', x); average(m, g, b1); average_square(v, g, b2)
        u = like(x); descend(u, m, v, -1 / (1 - b1 ** t), 1 / math.sqrt(1 - b2 ** t), o['eps'])
        if o['weight_decay']: add(u, x.astype(u.dtype, copy=False), o['weight_decay'])
        a, b = length(x), length(u); k = a / b if a > 0 and b > 0 else 1.0; add(x, u, -o['lr'] * (k if o['clamp_value'] is None else min(k, o['clamp_value'])))


class NovoGrad(Optimizer):
    """Adam with one mean square per tensor (Ginsburg et al. 2019)."""

    def __init__(self, params, lr=1e-3, betas=(0.95, 0.98), eps=1e-8, weight_decay=0.0):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))

    def update(self, x, g, s, o):
        b1, b2 = o['betas']; n = length(g) ** 2; v = s['exp_avg_sq'] = b2 * s['exp_avg_sq'] + (1 - b2) * n if 'exp_avg_sq' in s else n
        u = g / (math.sqrt(v) + o['eps']); u = u + x * o['weight_decay'] if o['weight_decay'] else u
        m = slot(s, 'exp_avg', x); average(m, u, b1 if s['step'] > 1 else 0.0, 1.0); add(x, m, -o['lr'])


class Adan(Optimizer):
    """Adaptive Nesterov momentum (Xie et al. 2022): means of the gradient, of its change, and of the square of both. no_prox: weight decay as in AdamW."""

    def __init__(self, params, lr: float = 1e-3, betas=(0.98, 0.92, 0.99), eps: float = 1e-8, weight_decay: float = 0.0, no_prox: bool = False):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, no_prox=no_prox))

    def update(self, x, g, s, o):
        (b1, b2, b3), t, lr, wd = o['betas'], s['step'], o['lr'], o['weight_decay']; m, d, n = slot(s, 'exp_avg', x), slot(s, 'exp_avg_diff', x), slot(s, 'exp_avg_sq', x)
        change = g - s.get('previous', g); average(m, g, b1); average(d, change, b2); average_square(n, g + change * b2, b3); s['previous'] = g.copy()
        if o['no_prox']: shrink(x, o)
        descend(x, m * (lr / (1 - b1 ** t)) + d * (lr * b2 / (1 - b2 ** t)), n, 1.0, 1 / math.sqrt(1 - b3 ** t), o['eps'])
        if wd and not o['no_prox']: x /= 1 + lr * wd


class AdamMini(Optimizer):
    """Adam with one mean square per row of a matrix (Zhang et al. 2024), so that the state needs half the memory.

    Tensors whose number of elements is a multiple of `dim` use blocks of dim elements instead of rows; vectors use Adam."""

    def __init__(self, params, lr: float = 1e-3, betas=(0.9, 0.999), eps: float = 1e-8, weight_decay: float = 0.0, dim: int = None):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, dim=dim))

    def update(self, x, g, s, o):
        factor = 1 - o['lr'] * o['weight_decay']
        if x.ndim < 2: return adam(x, g, s, o, 0.0, factor)
        (b1, b2), t = o['betas'], s['step']; w = o['dim'] if o['dim'] and x.size % o['dim'] == 0 else x.shape[-1]; m = slot(s, 'exp_avg', x); average(m, g, b1)
        q = (g * g).reshape(-1, w).mean(-1, True); v = s['exp_avg_sq'] = s['exp_avg_sq'] * b2 + q * (1 - b2) if 'exp_avg_sq' in s else q * (1 - b2)
        if factor != 1: x *= factor
        x -= (m.reshape(-1, w) / (_O.sqrt(v / (1 - b2 ** t)) + o['eps']) * (o['lr'] / (1 - b1 ** t))).reshape(x.shape)


class CautiousAdam(Optimizer):
    """AdamW that leaves out the elements whose update goes against the gradient (Liang et al. 2024). normalize scales the others up to make up for them."""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, amsgrad=False, normalize=True):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, amsgrad=amsgrad, normalize=normalize))

    def update(self, x, g, s, o):
        shrink(x, o); u = like(x); adam(u, g, s, o, lr=-1.0); cautious(x, g, u, o)


def cautious(x, g, u, o):
    keep = (u * g > 0).astype(u.dtype); share = float(keep.mean()) if o['normalize'] else 1.0; add(x, u * keep, -o['lr'] / max(share, 1e-3))


class AdaDelta(Optimizer):
    """Adadelta (Zeiler 2012): the steps have the size of the earlier steps, so that no rate has to be chosen."""

    def __init__(self, params, lr=1.0, rho=0.9, eps=1e-6, weight_decay=0.0, maximize=False):
        super().__init__(params, dict(lr=lr, rho=rho, eps=eps, weight_decay=weight_decay, maximize=maximize))

    def update(self, x, g, s, o):
        g = decay(x, g, o); v, d, rho, eps = slot(s, 'square_avg', x), slot(s, 'acc_delta', x), o['rho'], o['eps']
        average_square(v, g, rho); u = _O.sqrt((d + eps) / (v + eps)) * g; average_square(d, u, rho); add(x, u, -o['lr'])


class Adagrad(Optimizer):
    """Adagrad (Duchi et al. 2011): the rate of an element falls with the sum of its squared gradients."""

    def __init__(self, params, lr=0.01, lr_decay=0.0, weight_decay=0.0, eps=1e-10, initial_accumulator_value=0.0, maximize=False):
        super().__init__(params, dict(lr=lr, lr_decay=lr_decay, weight_decay=weight_decay, eps=eps, initial_accumulator_value=initial_accumulator_value, maximize=maximize))

    def update(self, x, g, s, o):
        g = decay(x, g, o); v = slot(s, 'sum', x, o['initial_accumulator_value']); average_square(v, g, 1.0, 1.0)
        descend(x, g, v, o['lr'] / (1 + (s['step'] - 1) * o['lr_decay']), 1.0, o['eps'])


class RMSprop(Optimizer):
    """RMSprop (Hinton 2012), also centered: divided by the spread around the mean gradient."""

    def __init__(self, params, lr=0.01, alpha=0.99, eps=1e-8, weight_decay=0.0, momentum=0.0, centered=False, maximize=False):
        super().__init__(params, dict(lr=lr, alpha=alpha, eps=eps, weight_decay=weight_decay, momentum=momentum, centered=centered, maximize=maximize))

    def update(self, x, g, s, o):
        g = decay(x, g, o); v = slot(s, 'square_avg', x); average_square(v, g, o['alpha'])
        if o['centered']: a = slot(s, 'grad_avg', x); average(a, g, o['alpha']); v = v - a * a
        if not o['momentum']: return descend(x, g, v, o['lr'], 1.0, o['eps'])
        b = slot(s, 'momentum_buffer', x); b *= o['momentum']; descend(b, g, v, -1.0, 1.0, o['eps']); add(x, b, -o['lr'])
