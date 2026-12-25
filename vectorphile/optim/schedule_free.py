"""AdamW without a schedule for the learning rate (Defazio et al. 2024)."""
import math

from vectorphile.optim.optimizer import Optimizer, add, average_square, descend, like, slot
from vectorphile._core._load import C as _C


class ScheduleFreeAdamW(Optimizer):
    """The parameters are a mixture of the steps and of their average. Training computes gradients at one mixture, evaluation uses the average:

        opt.train(); ... loss.backward(); opt.step() ...; opt.eval(); validate(model); opt.train()

    warmup_steps raises the rate linearly from 0; r > 0 gives later steps more weight in the average."""

    def __init__(self, params, lr: float = 0.0025, betas=(0.9, 0.999), eps: float = 1e-8, weight_decay: float = 0.0, warmup_steps: int = 0, r: float = 0.0, weight_lr_power: float = 2.0):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, warmup_steps=warmup_steps, r=r, weight_lr_power=weight_lr_power,
                                      k=0, train_mode=True, weight_sum=0.0, lr_max=-1.0))

    def _move(self, train):
        for o in self.param_groups:
            if o['train_mode'] == train: continue
            o['train_mode'] = train; b = o['betas'][0]
            for p in o['params']:
                if p in self.state: _C.own(p); x = p._data; x += (self.state[p]['z'] - x) * (1 - b if train else 1 - 1 / b)

    def train(self, mode: bool = True):
        """Puts the parameters where gradients are computed. A new optimizer is in this state."""
        self._move(mode)

    def eval(self):
        """Puts the parameters at the average, for evaluation and for saving the model"""
        self._move(False)

    def begin(self, o):
        if not o['train_mode']: raise RuntimeError("step() after eval(): call train() first")
        k = o['k']; lr = o['lr'] * min(1.0, (k + 1) / o['warmup_steps'] if o['warmup_steps'] else 1.0); o['lr_max'] = max(lr, o['lr_max'])
        w = (k + 1) ** o['r'] * o['lr_max'] ** o['weight_lr_power']; o['weight_sum'] += w; o['k'] = k + 1; self._now = lr, w / o['weight_sum'] if o['weight_sum'] > 0 else 0.0

    def update(self, x, g, s, o):
        (b1, b2), (lr, share) = o['betas'], self._now; z = s['z'] if 'z' in s else s.setdefault('z', x.astype(like(x).dtype, copy=True)); v = slot(s, 'exp_avg_sq', x); average_square(v, g, b2)
        u = like(x); descend(u, g, v, -1.0, 1 / math.sqrt(1 - b2 ** o['k']), o['eps'])
        if o['weight_decay']: add(u, x.astype(u.dtype, copy=False), o['weight_decay'])
        x += (z - x) * share; add(x, u, lr * (b1 * (1 - share) - 1)); add(z, u, -lr)


ScheduleFreeAdam = ScheduleFreeAdamW
