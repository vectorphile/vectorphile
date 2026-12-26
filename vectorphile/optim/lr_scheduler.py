"""Schedules for the learning rate. Call step() once per epoch, or per batch where the schedule counts batches, after the optimizer's step():

    sched = CosineAnnealingLR(opt, T_max=100)
    for epoch in range(100): train(); sched.step()

Making a schedule sets the rate for the first epoch. They follow those of PyTorch."""
from __future__ import annotations
import bisect
import math

__all__ = ['LRScheduler', 'LambdaLR', 'MultiplicativeLR', 'StepLR', 'MultiStepLR', 'ConstantLR', 'LinearLR', 'ExponentialLR', 'PolynomialLR', 'CosineAnnealingLR', 'CosineAnnealingWarmRestarts',
           'OneCycleLR', 'CyclicLR', 'SequentialLR', 'ChainedScheduler', 'ReduceLROnPlateau', 'WarmupScheduler', 'WarmupCosineDecay', 'LinearWarmup', 'get_scheduler']


class LRScheduler:
    """A schedule gives, in factor(t) or in rates(t), the rates for epoch t from those the optimizer started with (base_lrs)."""

    def __init__(self, optimizer, last_epoch: int = -1, verbose: bool = False):
        self.optimizer, self.last_epoch, self.verbose = optimizer, last_epoch, verbose
        for g in optimizer.param_groups: g.setdefault('initial_lr', g['lr'])
        self.base_lrs = [g['initial_lr'] for g in optimizer.param_groups]
        self._step_count = -1   # the first step below sets the starting rate; calls after it are counted
        self.step()

    def factor(self, t: int) -> float: raise NotImplementedError
    def rates(self, t: int) -> list: k = self.factor(t); return [b * k for b in self.base_lrs]
    def get_lr(self) -> list: return self.rates(self.last_epoch)
    def get_last_lr(self) -> list: return [g['lr'] for g in self.optimizer.param_groups]
    _last_lr = property(get_last_lr)

    def step(self, epoch: int = None):
        self._step_count = getattr(self, '_step_count', -1) + 1
        self.last_epoch = self.last_epoch + 1 if epoch is None else epoch; lrs = self.get_lr()
        for g, lr in zip(self.optimizer.param_groups, lrs): g['lr'] = lr
        if self.verbose: print(f'{type(self).__name__}: epoch {self.last_epoch}, learning rate {lrs[0]:.6g}')

    def state_dict(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k != 'optimizer' and not callable(v)}
        d['step_count'] = self._step_count
        return d

    def load_state_dict(self, d: dict):
        d = dict(d); n = d.pop('step_count', None); self.__dict__.update(d)
        if n is not None: self._step_count = n


_LRScheduler = LRScheduler


class LambdaLR(LRScheduler):
    """base * f(t), with one function or one per group"""
    def __init__(self, optimizer, lr_lambda, last_epoch=-1, verbose=False):
        self.lr_lambdas = list(lr_lambda) if isinstance(lr_lambda, (list, tuple)) else [lr_lambda] * len(optimizer.param_groups); super().__init__(optimizer, last_epoch, verbose)
    def rates(self, t): return [b * f(t) for b, f in zip(self.base_lrs, self.lr_lambdas)]
    def state_dict(self): return {k: v for k, v in super().state_dict().items() if k != 'lr_lambdas'}


class MultiplicativeLR(LambdaLR):
    """The last rate times f(t)"""
    def rates(self, t): return [g['lr'] * f(t) if t > 0 else g['lr'] for g, f in zip(self.optimizer.param_groups, self.lr_lambdas)]


class StepLR(LRScheduler):
    """Times gamma after every step_size epochs"""
    def __init__(self, optimizer, step_size: int, gamma: float = 0.1, last_epoch=-1, verbose=False): self.step_size, self.gamma = step_size, gamma; super().__init__(optimizer, last_epoch, verbose)
    def factor(self, t): return self.gamma ** (t // self.step_size)


class MultiStepLR(LRScheduler):
    """Times gamma at every milestone"""
    def __init__(self, optimizer, milestones, gamma: float = 0.1, last_epoch=-1, verbose=False): self.milestones, self.gamma = sorted(milestones), gamma; super().__init__(optimizer, last_epoch, verbose)
    def factor(self, t): return self.gamma ** bisect.bisect_right(self.milestones, t)


class ConstantLR(LRScheduler):
    """base * factor for total_iters epochs, then base"""
    def __init__(self, optimizer, factor=1.0 / 3, total_iters=5, last_epoch=-1, verbose=False): self.start_factor, self.total_iters = factor, total_iters; super().__init__(optimizer, last_epoch, verbose)
    def factor(self, t): return self.start_factor if t < self.total_iters else 1.0


class LinearLR(LRScheduler):
    """From base * start_factor to base * end_factor in total_iters epochs"""
    def __init__(self, optimizer, start_factor=1.0 / 3, end_factor=1.0, total_iters=5, last_epoch=-1, verbose=False):
        self.start_factor, self.end_factor, self.total_iters = start_factor, end_factor, total_iters; super().__init__(optimizer, last_epoch, verbose)
    def factor(self, t): return self.start_factor + min(t, self.total_iters) / self.total_iters * (self.end_factor - self.start_factor)


class ExponentialLR(LRScheduler):
    """Times gamma in every epoch"""
    def __init__(self, optimizer, gamma: float, last_epoch=-1, verbose=False): self.gamma = gamma; super().__init__(optimizer, last_epoch, verbose)
    def factor(self, t): return self.gamma ** t


class PolynomialLR(LRScheduler):
    """base * (1 - t / total_iters) ** power, not below min_lr"""
    def __init__(self, optimizer, total_iters: int = 5, power: float = 1.0, min_lr: float = 0.0, last_epoch=-1, verbose=False):
        self.total_iters, self.power, self.min_lr = total_iters, power, min_lr; super().__init__(optimizer, last_epoch, verbose)
    def rates(self, t): k = (1 - min(t, self.total_iters) / max(1, self.total_iters)) ** self.power; return [max(self.min_lr, b * k) for b in self.base_lrs]


def _cosine(start, end, x): return end + (start - end) * (1 + math.cos(math.pi * x)) / 2


class CosineAnnealingLR(LRScheduler):
    """Half a cosine wave from base down to eta_min in T_max epochs"""
    def __init__(self, optimizer, T_max: int, eta_min: float = 0.0, last_epoch=-1, verbose=False): self.T_max, self.eta_min = T_max, eta_min; super().__init__(optimizer, last_epoch, verbose)
    def rates(self, t): return [_cosine(b, self.eta_min, t / self.T_max) for b in self.base_lrs]


class CosineAnnealingWarmRestarts(LRScheduler):
    """Cosine annealing that starts again after T_0 epochs, then after T_0 * T_mult, ... step(epoch) may be given fractions of epochs."""
    def __init__(self, optimizer, T_0: int, T_mult: int = 1, eta_min: float = 0.0, last_epoch=-1, verbose=False):
        self.T_0, self.T_mult, self.eta_min = T_0, T_mult, eta_min; super().__init__(optimizer, last_epoch, verbose)

    def rates(self, t):
        n = self.T_0
        if self.T_mult == 1: t %= n
        else:
            while t >= n: t -= n; n *= self.T_mult
        return [_cosine(b, self.eta_min, t / n) for b in self.base_lrs]


class _Cycling(LRScheduler):
    """A schedule that also moves the momentum, against the rate"""
    def _momentum(self, value=None):
        for g, v in zip(self.optimizer.param_groups, value or [None] * len(self.optimizer.param_groups)):
            if 'betas' in g: v is None or g.update(betas=(v, *g['betas'][1:]))
            elif 'momentum' in g: v is None or g.update(momentum=v)
            else: raise ValueError("cycle_momentum needs an optimizer with momentum or betas")

    def _each(self, v): n = len(self.optimizer.param_groups); return list(v) if isinstance(v, (list, tuple)) else [v] * n


class OneCycleLR(_Cycling):
    """One cycle over total_steps batches: from max_lr / div_factor up to max_lr in the first pct_start of them, then down to 1 / final_div_factor of
    the start. The momentum goes from max_momentum to base_momentum and back when cycle_momentum is set."""

    def __init__(self, optimizer, max_lr, total_steps: int = None, epochs: int = None, steps_per_epoch: int = None, pct_start: float = 0.3, anneal_strategy: str = 'cos', cycle_momentum: bool = None,
                 base_momentum=0.85, max_momentum=0.95, div_factor: float = 25.0, final_div_factor: float = 1e4, three_phase: bool = False, last_epoch=-1, verbose=False):
        self.optimizer = optimizer; self.total_steps = epochs * steps_per_epoch if total_steps is None else total_steps
        if anneal_strategy not in ('cos', 'linear'): raise ValueError("anneal_strategy is 'cos' or 'linear'")
        self.max_lrs = self._each(max_lr); self.anneal_strategy, self.div_factor, self.final_div_factor = anneal_strategy, div_factor, final_div_factor; start = pct_start * self.total_steps
        self.cycle_momentum = all('betas' in g or g.get('momentum') for g in optimizer.param_groups) if cycle_momentum is None else cycle_momentum
        low, high = self._each(base_momentum), self._each(max_momentum); a, m, z = [v / div_factor for v in self.max_lrs], self.max_lrs, [v / div_factor / final_div_factor for v in self.max_lrs]
        self._phases = [(start - 1, a, m, high, low), (2 * start - 2, m, a, low, high), (self.total_steps - 1, a, z, high, high)] if three_phase else [(start - 1, a, m, high, low), (self.total_steps - 1, m, z, low, high)]
        if self.cycle_momentum: self._momentum()
        super().__init__(optimizer, last_epoch, verbose)

    def rates(self, t):
        if t > self.total_steps - 1: raise ValueError(f"OneCycleLR was made for {self.total_steps} steps")
        first = 0.0
        for i, (last, a, b, p, q) in enumerate(self._phases):
            if t <= last or i == len(self._phases) - 1: break
            first = last
        x = (t - first) / (last - first) if last > first else 1.0; go = _cosine if self.anneal_strategy == 'cos' else lambda a, b, x: a + (b - a) * x
        if self.cycle_momentum: self._momentum([go(u, v, x) for u, v in zip(p, q)])
        return [go(u, v, x) for u, v in zip(a, b)]


class CyclicLR(_Cycling):
    """Up from base_lr to max_lr in step_size_up batches and down again in step_size_down, over and over. mode 'triangular2' halves the height after
    every cycle, 'exp_range' multiplies it by gamma in every step, and scale_fn gives it as a function of the cycle or of the step ('iterations')."""

    def __init__(self, optimizer, base_lr=1e-3, max_lr=6e-3, step_size_up=2000, step_size_down=None, mode='triangular', gamma=1.0, scale_fn=None, scale_mode='cycle', cycle_momentum=False,
                 base_momentum=0.8, max_momentum=0.9, last_epoch=-1, verbose=False):
        if mode not in ('triangular', 'triangular2', 'exp_range') and scale_fn is None: raise ValueError(f"unknown mode {mode!r}")
        self.optimizer = optimizer; self.base_lr, self.max_lr, self.up, self.down, self.mode, self.gamma = base_lr, max_lr, step_size_up, step_size_up if step_size_down is None else step_size_down, mode, gamma
        self.scale_fn, self.scale_mode, self.cycle_momentum, self._low, self._high = scale_fn, scale_mode, cycle_momentum, self._each(base_momentum), self._each(max_momentum); self._bounds = self._each(base_lr), self._each(max_lr)
        if cycle_momentum: self._momentum()
        super().__init__(optimizer, last_epoch, verbose); self.base_lrs = self._bounds[0]

    def rates(self, t):
        n = self.up + self.down; c, r = divmod(t, n); x = r / self.up if r <= self.up else (n - r) / self.down
        k = x * (self.scale_fn(c + 1 if self.scale_mode == 'cycle' else t) if self.scale_fn else 1.0 if self.mode == 'triangular' else 0.5 ** c if self.mode == 'triangular2' else self.gamma ** t)
        if self.cycle_momentum: self._momentum([b - (b - a) * k for a, b in zip(self._low, self._high)])
        return [a + (b - a) * k for a, b in zip(*self._bounds)]


class WarmupCosineDecay(LRScheduler):
    """Up from 0 to base in warmup_steps, then half a cosine wave down to base * min_lr_ratio at total_steps"""
    def __init__(self, optimizer, warmup_steps: int, total_steps: int, min_lr_ratio: float = 0.0, last_epoch=-1, verbose=False):
        self.warmup_steps, self.total_steps, self.min_lr_ratio = warmup_steps, total_steps, min_lr_ratio; super().__init__(optimizer, last_epoch, verbose)
    def factor(self, t): w = self.warmup_steps; return t / w if t < w else _cosine(1.0, self.min_lr_ratio, min(1.0, (t - w) / max(1, self.total_steps - w)))


class LinearWarmup(LRScheduler):
    """Up from 0 to base in warmup_steps"""
    def __init__(self, optimizer, warmup_steps: int, last_epoch=-1, verbose=False): self.warmup_steps = warmup_steps; super().__init__(optimizer, last_epoch, verbose)
    def factor(self, t): return min(1.0, t / max(1, self.warmup_steps))


class WarmupScheduler(LRScheduler):
    """Up from 0 to base in warmup_steps, then what after_scheduler, a schedule for the same optimizer, gives from its start on"""
    def __init__(self, optimizer, warmup_steps: int, after_scheduler=None, last_epoch=-1): self.warmup_steps, self.after_scheduler = warmup_steps, after_scheduler; super().__init__(optimizer, last_epoch)

    def rates(self, t):
        w, a = self.warmup_steps, self.after_scheduler
        if t < w: return [b * t / w for b in self.base_lrs]
        if a is None: return self.base_lrs
        a.last_epoch = t - w; return a.get_lr()


class SequentialLR(LRScheduler):
    """Schedules one after the other; milestones are the epochs where the next one starts, at its own epoch 0"""
    def __init__(self, optimizer, schedulers, milestones, last_epoch=-1, verbose=False):
        if len(schedulers) != len(milestones) + 1: raise ValueError("one milestone less than schedules is needed")
        self._schedulers, self._milestones = list(schedulers), list(milestones); super().__init__(optimizer, last_epoch, verbose)

    def rates(self, t): i = bisect.bisect_right(self._milestones, t); s = self._schedulers[i]; s.last_epoch = t - (self._milestones[i - 1] if i else 0); return s.get_lr()
    def state_dict(self): return {**{k: v for k, v in super().state_dict().items() if k != '_schedulers'}, '_schedulers': [s.state_dict() for s in self._schedulers]}
    def load_state_dict(self, d): [s.load_state_dict(v) for s, v in zip(self._schedulers, d['_schedulers'])]; super().load_state_dict({k: v for k, v in d.items() if k != '_schedulers'})


class ChainedScheduler:
    """The effects of several schedules together: their factors are multiplied"""
    def __init__(self, schedulers, optimizer=None): self._schedulers = list(schedulers); self.optimizer = optimizer or self._schedulers[0].optimizer; self._set()

    def _set(self):
        for i, g in enumerate(self.optimizer.param_groups): b = g['initial_lr']; g['lr'] = b * math.prod(s.get_lr()[i] / b if b else 0.0 for s in self._schedulers)

    def step(self):
        for s in self._schedulers: s.last_epoch += 1
        self._set()

    def get_last_lr(self): return [g['lr'] for g in self.optimizer.param_groups]
    def state_dict(self): return {'_schedulers': [s.state_dict() for s in self._schedulers]}
    def load_state_dict(self, d): [s.load_state_dict(v) for s, v in zip(self._schedulers, d['_schedulers'])]; self._set()


class ReduceLROnPlateau:
    """Times factor when step(metric) has not seen a better value for more than patience epochs"""

    def __init__(self, optimizer, mode='min', factor=0.1, patience=10, threshold=1e-4, threshold_mode='rel', cooldown=0, min_lr=0.0, eps=1e-8, verbose=False):
        if factor >= 1: raise ValueError("factor has to be below 1")
        self.optimizer, self.mode, self.factor, self.patience, self.threshold, self.threshold_mode, self.cooldown, self.eps, self.verbose = optimizer, mode, factor, patience, threshold, threshold_mode, cooldown, eps, verbose
        self.min_lrs = list(min_lr) if isinstance(min_lr, (list, tuple)) else [min_lr] * len(optimizer.param_groups); self.last_epoch = 0; self.reset()

    def reset(self): self.best, self.num_bad_epochs, self.cooldown_counter = math.inf if self.mode == 'min' else -math.inf, 0, 0

    def is_better(self, a, best) -> bool:
        s = -1 if self.mode == 'min' else 1; margin = self.threshold * (abs(best) if math.isfinite(best) else 0) if self.threshold_mode == 'rel' else self.threshold; return s * a > s * best + margin

    def step(self, metrics=None, epoch=None):
        if metrics is None: return
        v = float(metrics); self.last_epoch = self.last_epoch + 1 if epoch is None else epoch
        if self.is_better(v, self.best): self.best, self.num_bad_epochs = v, 0
        else: self.num_bad_epochs += 1
        if self.cooldown_counter > 0: self.cooldown_counter -= 1; self.num_bad_epochs = 0
        if self.num_bad_epochs > self.patience:
            for g, low in zip(self.optimizer.param_groups, self.min_lrs):
                new = max(g['lr'] * self.factor, low)
                if g['lr'] - new > self.eps:
                    if self.verbose: print(f"ReduceLROnPlateau: learning rate {g['lr']:.4g} -> {new:.4g}")
                    g['lr'] = new
            self.cooldown_counter, self.num_bad_epochs = self.cooldown, 0

    def get_last_lr(self) -> list: return [g['lr'] for g in self.optimizer.param_groups]
    def state_dict(self) -> dict: return {k: v for k, v in self.__dict__.items() if k != 'optimizer'}
    def load_state_dict(self, d: dict): self.__dict__.update(d)


def get_scheduler(name: str, optimizer, **options):
    """A schedule by its name: 'cosine', 'cosine_warmup', 'linear_warmup', 'linear', 'step', 'multistep', 'exponential', 'cosine_with_restarts', 'polynomial', 'one_cycle', 'cyclic', 'plateau' or 'constant'

        get_scheduler('cosine_warmup', opt, warmup_steps=100, total_steps=1000)"""
    kinds = {'cosine': CosineAnnealingLR, 'cosine_warmup': WarmupCosineDecay, 'warmup_cosine': WarmupCosineDecay, 'linear_warmup': LinearWarmup, 'linear': LinearLR, 'step': StepLR, 'multistep': MultiStepLR,
             'exponential': ExponentialLR, 'cosine_with_restarts': CosineAnnealingWarmRestarts, 'polynomial': PolynomialLR, 'one_cycle': OneCycleLR, 'cyclic': CyclicLR, 'plateau': ReduceLROnPlateau, 'lambda': LambdaLR}
    key = name.lower().replace('-', '_')
    if key == 'constant': return LambdaLR(optimizer, lambda t: 1.0)
    if key not in kinds: raise ValueError(f"unknown schedule {name!r}; there are {', '.join([*kinds, 'constant'])}")
    return kinds[key](optimizer, **options)
