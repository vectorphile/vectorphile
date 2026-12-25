"""Muon: momentum turned into the nearest orthogonal matrix (Keller Jordan 2024)."""
import math

from vectorphile.optim.adam import adam
from vectorphile.optim.optimizer import Optimizer, add, average, length, shrink, slot
from vectorphile.optim.schedule_free import ScheduleFreeAdam  # noqa: F401  (was defined here)


def orthogonalize(g, steps: int = 5):
    """A matrix with the singular vectors of g and singular values near 1, by Newton-Schulz iterations with a quintic polynomial"""
    x = g.transpose() if g.shape[0] > g.shape[1] else g
    x = x / max(length(x), 1e-7)
    for _ in range(steps): a = x @ x.transpose(); x = x * 3.4445 + (a * -4.7750 + a @ a * 2.0315) @ x
    return x.transpose() if g.shape[0] > g.shape[1] else x


class Muon(Optimizer):
    """For the weight matrices of hidden layers. Tensors with more than two axes are treated as (shape[0], rest); those with fewer, such as
    biases, take steps of Adam with the rate adam_lr (lr / 10 when it is None)."""

    def __init__(self, params, lr: float = 0.02, momentum: float = 0.95, ns_steps: int = 5, weight_decay: float = 0.0, nesterov: bool = True, adam_lr: float = None, adam_betas=(0.9, 0.95)):
        super().__init__(params, dict(lr=lr, momentum=momentum, ns_steps=ns_steps, weight_decay=weight_decay, nesterov=nesterov, adam_lr=adam_lr, adam_betas=adam_betas))

    def update(self, x, g, s, o):
        if x.ndim < 2: return adam(x, g, s, o, lr=o['lr'] / 10 if o['adam_lr'] is None else o['adam_lr'], betas=o['adam_betas'], eps=1e-8)
        mu = o['momentum']; m = slot(s, 'momentum_buffer', x); average(m, g, mu); u = g * (1 - mu) + m * mu if o['nesterov'] else m; u = u.reshape(u.shape[0], -1)
        shrink(x, o); add(x, orthogonalize(u, o['ns_steps']).reshape(x.shape).contiguous(), -o['lr'] * math.sqrt(max(1.0, u.shape[0] / u.shape[1])))
