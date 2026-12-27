"""transformers.optimization on vectorphile: Adafactor and the learning-rate schedules transformers names."""
import math

from vectorphile.optim import Adafactor  # noqa: F401  (same arguments as transformers.optimization.Adafactor)
from vectorphile.optim.lr_scheduler import LambdaLR


def get_constant_schedule(optimizer, last_epoch=-1):
    return LambdaLR(optimizer, lambda _: 1.0, last_epoch=last_epoch)


def get_constant_schedule_with_warmup(optimizer, num_warmup_steps, last_epoch=-1):
    return LambdaLR(optimizer, lambda s: min(1.0, s / max(1, num_warmup_steps)), last_epoch=last_epoch)


def get_linear_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps, last_epoch=-1):
    def f(s):
        if s < num_warmup_steps:
            return s / max(1, num_warmup_steps)
        return max(0.0, (num_training_steps - s) / max(1, num_training_steps - num_warmup_steps))
    return LambdaLR(optimizer, f, last_epoch=last_epoch)


def get_cosine_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps, num_cycles=0.5, last_epoch=-1):
    def f(s):
        if s < num_warmup_steps:
            return s / max(1, num_warmup_steps)
        p = (s - num_warmup_steps) / max(1, num_training_steps - num_warmup_steps)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * num_cycles * 2.0 * p)))
    return LambdaLR(optimizer, f, last_epoch=last_epoch)


def get_polynomial_decay_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps, lr_end=1e-7, power=1.0, last_epoch=-1):
    lr0 = optimizer.defaults['lr']

    def f(s):
        if s < num_warmup_steps:
            return s / max(1, num_warmup_steps)
        if s > num_training_steps:
            return lr_end / lr0
        rem = 1 - (s - num_warmup_steps) / (num_training_steps - num_warmup_steps)
        return ((lr0 - lr_end) * rem ** power + lr_end) / lr0
    return LambdaLR(optimizer, f, last_epoch=last_epoch)


_SCHEDULES = {'linear': get_linear_schedule_with_warmup, 'cosine': get_cosine_schedule_with_warmup, 'constant': get_constant_schedule,
              'constant_with_warmup': get_constant_schedule_with_warmup, 'polynomial': get_polynomial_decay_schedule_with_warmup}


def get_scheduler(name, optimizer, num_warmup_steps=None, num_training_steps=None, **kw):
    fn = _SCHEDULES[str(getattr(name, 'value', name))]
    if fn is get_constant_schedule:
        return fn(optimizer)
    if fn is get_constant_schedule_with_warmup:
        return fn(optimizer, num_warmup_steps or 0)
    return fn(optimizer, num_warmup_steps or 0, num_training_steps, **kw)
