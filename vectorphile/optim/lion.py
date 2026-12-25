"""Lion: steps of equal size in the direction of the sign of the momentum (Chen et al. 2023)."""
from vectorphile._core import ops as _O
from vectorphile.optim.optimizer import Optimizer, add, average, shrink, slot


def _direction(x, g, s, o):
    b1, b2 = o['betas']; m = slot(s, 'exp_avg', x); u = _O.sign(m * b1 + g * (1 - b1)); average(m, g, b2); return u


class Lion(Optimizer):
    """Keeps one array per parameter, half of what Adam needs. Rates are 3 to 10 times smaller than Adam's."""

    def __init__(self, params, lr: float = 1e-4, betas=(0.9, 0.99), weight_decay: float = 0.0):
        super().__init__(params, dict(lr=lr, betas=betas, weight_decay=weight_decay))

    def update(self, x, g, s, o): shrink(x, o); add(x, _direction(x, g, s, o), -o['lr'])


class CautiousLion(Optimizer):
    """Lion that leaves out the elements whose update goes against the gradient (Liang et al. 2024)."""

    def __init__(self, params, lr=1e-4, betas=(0.9, 0.99), weight_decay=0.0, normalize=True):
        super().__init__(params, dict(lr=lr, betas=betas, weight_decay=weight_decay, normalize=normalize))

    def update(self, x, g, s, o):
        from vectorphile.optim.adam import cautious
        shrink(x, o); cautious(x, g, _direction(x, g, s, o), o)
