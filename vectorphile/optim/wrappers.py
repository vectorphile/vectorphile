"""Optimizers around another optimizer."""
from collections import deque

from vectorphile._core._load import C as _C
from vectorphile.core.engine import enable_grad, no_grad
from vectorphile.core.tensor import Tensor
from vectorphile.optim.optimizer import Optimizer, add, average, calc, total


class _Wrapper(Optimizer):
    """Groups, state and defaults are those of the optimizer inside"""
    def __init__(self, inner): self.optimizer = self.base_optimizer = inner
    param_groups = property(lambda self: self.optimizer.param_groups)
    state = property(lambda self: self.optimizer.state)
    defaults = property(lambda self: self.optimizer.defaults)
    def add_param_group(self, group): self.optimizer.add_param_group(group)
    def _params(self): return [p for g in self.param_groups for p in g['params']]


class Lookahead(_Wrapper):
    """Every k steps the parameters go back to a point between where they were k steps ago and where they are (Zhang et al. 2019): slow += alpha (fast - slow)."""

    def __init__(self, base_optimizer, k=5, alpha=0.5):
        super().__init__(base_optimizer); self.k, self.alpha, self._step_count = k, alpha, 0; self._slow = {p: p._data.astype(calc(p._data), copy=True) for p in self._params()}

    def step(self, closure=None):
        loss = self.optimizer.step(closure); self._step_count += 1
        if self._step_count % self.k == 0:
            with no_grad():
                for p in self._params():
                    slow = self._slow.get(p)
                    if slow is None: self._slow[p] = p._data.astype(calc(p._data), copy=True); continue
                    average(slow, p._data.astype(slow.dtype, copy=False).contiguous(), 1 - self.alpha); _C.own(p); p._data[...] = slow
        return loss

    def state_dict(self): return {'base': self.optimizer.state_dict(), 'slow': [self._slow[p].copy() for p in self._params() if p in self._slow], 'step_count': self._step_count}
    def load_state_dict(self, d): self.optimizer.load_state_dict(d['base']); self._step_count = d['step_count']; self._slow = {p: v.copy() for p, v in zip(self._params(), d['slow'])}


class GrokFast(_Wrapper):
    """Adds lamb times the slow part of the gradients to them (Lee et al. 2024): their exponential mean with decay alpha, or for window > 0 the mean of the last window steps."""

    def __init__(self, optimizer, lamb: float = 2.0, alpha: float = 0.98, window: int = 0): super().__init__(optimizer); self.lamb, self.alpha, self.window, self._slow = lamb, alpha, window, {}

    def step(self, closure=None):
        loss = None
        if closure is not None:
            with enable_grad(): loss = closure()
        with no_grad():
            for p in self._params():
                if p.grad is None: continue
                g = p.grad._data.contiguous()
                if self.window:
                    q = self._slow.setdefault(p, deque(maxlen=self.window)); q.append(g.copy())
                    if len(q) < self.window: continue
                    slow = sum(list(q)[1:], q[0]) / len(q)
                else:
                    slow = self._slow.get(p)
                    if slow is None: slow = self._slow[p] = g.copy()
                    else: average(slow, g, self.alpha)
                p.grad = Tensor(g + slow * self.lamb)
        self.optimizer.step(); return loss

    def state_dict(self): return {'optimizer': self.optimizer.state_dict(), 'slow': [self._slow.get(p) for p in self._params()], 'lamb': self.lamb, 'alpha': self.alpha, 'window': self.window}

    def load_state_dict(self, d):
        self.optimizer.load_state_dict(d['optimizer']); self.lamb, self.alpha, self.window = d['lamb'], d['alpha'], d['window']; self._slow = {p: v for p, v in zip(self._params(), d['slow']) if v is not None}


class SAM(_Wrapper):
    """Sharpness-aware minimization (Foret et al. 2021): uses the gradient at the worst point within the distance rho.

        opt = SAM(model.parameters(), SGD, lr=0.1, momentum=0.9)
        loss(model).backward(); opt.first_step(zero_grad=True); loss(model).backward(); opt.second_step(zero_grad=True)

    or opt.step(closure) after the first backward(), where closure() computes the loss and its gradients again."""

    def __init__(self, params, base_optimizer, rho=0.05, adaptive=False, **options): super().__init__(base_optimizer(params, **options)); self.rho, self.adaptive, self._saved = rho, adaptive, {}

    def first_step(self, zero_grad=False):
        """Moves to the worst point nearby"""
        with no_grad():
            ps = [p for p in self._params() if p.grad is not None]; n = sum(total(p.grad._data * abs(p._data) if self.adaptive else p.grad._data) for p in ps) ** 0.5
            for p in ps: self._saved[p] = p._data.copy(); _C.own(p); x = p._data; x += p.grad._data * (x * x if self.adaptive else 1.0) * (self.rho / (n + 1e-12))
        if zero_grad: self.zero_grad()

    def second_step(self, zero_grad=False):
        """Goes back and takes the step with the gradient from there"""
        with no_grad():
            for p, x in self._saved.items(): _C.own(p); p._data[...] = x
        self._saved = {}; self.optimizer.step()
        if zero_grad: self.zero_grad()

    def step(self, closure=None):
        if closure is None: raise RuntimeError("SAM computes gradients twice: pass a closure to step(), or call first_step() and second_step()")
        self.first_step(True)
        with enable_grad(): loss = closure()
        self.second_step(); return loss
