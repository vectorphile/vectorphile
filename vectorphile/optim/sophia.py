"""Sophia: momentum divided by an estimate of the curvature and clipped (Liu et al. 2023)."""
from vectorphile._core import ops as _O
from vectorphile.optim.optimizer import Optimizer, average, average_square, shrink, slot


class Sophia(Optimizer):
    """x -= lr clip(m / (rho h), -1, 1). h is the mean square of the gradients, an estimate of the diagonal of the Hessian, renewed every k steps."""

    def __init__(self, params, lr=1e-4, betas=(0.965, 0.99), eps=1e-15, weight_decay=0.1, rho=0.04, k=10):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, rho=rho, k=k))

    def update(self, x, g, s, o):
        b1, b2 = o['betas']; m, h = slot(s, 'exp_avg', x), slot(s, 'hessian', x); average(m, g, b1)
        if s['step'] % o['k'] == 1 or o['k'] == 1: average_square(h, g, b2)
        shrink(x, o); x -= _O.clip(m / (h * o['rho'] + o['eps']), -1.0, 1.0) * o['lr']
