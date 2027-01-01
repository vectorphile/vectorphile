"""Train a model's parameters with any Optax gradient transformation."""
from __future__ import annotations

from vectorphile._core._load import C as _C
from vectorphile.core.engine import enable_grad, no_grad
from vectorphile.optim.optimizer import Optimizer, calc


class Optax(Optimizer):
    """An optimizer whose rule is an Optax gradient transformation.

        from vectorphile import optax, optim
        opt = optim.Optax(model.parameters(), optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(1e-3, weight_decay=1e-2)))
        loss.backward(); opt.step(); opt.zero_grad()

    Give the factory and its arguments instead of a finished transformation and the learning rate lives in the optimizer, so
    `opt.lr = ...` and the schedulers of `vectorphile.optim.lr_scheduler` work:

        opt = optim.Optax(model.parameters(), optax.adamw, lr=1e-3, weight_decay=1e-2)

    Keyword arguments of `step` go to the transformation: `opt.step(value=loss)` for `optax.contrib.reduce_on_plateau`.
    A parameter without a gradient is given a gradient of zeros (Optax works on all parameters at once), so a weight decay
    in the transformation still reaches it.
    """

    def __init__(self, params, transformation, lr=None, **arguments):
        from vectorphile.optax import _base, schedules
        self._factory = lr is not None or bool(arguments)
        super().__init__(params, {'lr': lr})
        if self._factory:
            if not callable(transformation) or isinstance(transformation, tuple):
                raise TypeError("with `lr` or other arguments, give the Optax factory itself (optax.adamw), not a finished transformation")
            if lr is None: raise TypeError("give `lr` along with the arguments of the factory")
            transformation = schedules.inject_hyperparams(transformation)(learning_rate=lr, **arguments)
        elif not (isinstance(transformation, tuple) and hasattr(transformation, 'init') and hasattr(transformation, 'update')):
            raise TypeError("`transformation` must be an Optax gradient transformation, such as optax.adam(1e-3)")
        self.transformation = _base.with_extra_args_support(transformation)
        self.opt_state = None

    @property
    def lr(self): return self.param_groups[0]['lr']

    @lr.setter
    def lr(self, value):
        if not self._factory: raise AttributeError("this optimizer was given a finished transformation; build it as Optax(params, optax.adamw, lr=...) to change the learning rate")
        for g in self.param_groups: g['lr'] = value

    def _params(self): return [p for g in self.param_groups for p in g['params']]

    def _arrays(self, ps):
        out = []
        for p in ps:
            x = p._data; t = calc(x)
            out.append(x if x.dtype is t else x.astype(t))
        return out

    def _begin(self, arrays):
        if self.opt_state is None:
            self.opt_state = self.transformation.init(arrays)
        if self._factory: self.opt_state.hyperparams['learning_rate'] = float(self.param_groups[0]['lr'])      # schedulers write it there

    def step(self, closure=None, **extra):
        """Changes every parameter by what the transformation returns. closure() may compute the loss and the gradients; its result is returned."""
        loss = None
        if closure is not None:
            with enable_grad(): loss = closure()
        with no_grad():
            ps = self._params(); arrays = self._arrays(ps)
            grads = [(p.grad._data.astype(a.dtype) if p.grad._data.dtype is not a.dtype else p.grad._data) if p.grad is not None else a * 0 for p, a in zip(ps, arrays)]
            self._begin(arrays)
            updates, self.opt_state = self.transformation.update(grads, self.opt_state, arrays, **extra)
            for p, u in zip(ps, updates):
                _C.own(p); x = p._data; x += u.astype(x.dtype) if u.dtype is not x.dtype else u
        return loss

    def state_dict(self) -> dict:
        from vectorphile.optax import _tree as T
        leaves = [] if self.opt_state is None else [v.copy() if hasattr(v, 'copy') else v for v in T.tree_leaves(self.opt_state)]
        return {'optax': leaves, 'lr': self.lr}

    def load_state_dict(self, d: dict):
        from vectorphile.optax import _tree as T
        if d.get('lr') is not None and self._factory: self.lr = float(d['lr'])
        if not d.get('optax'): self.opt_state = None; return
        fresh = self.transformation.init(self._arrays(self._params()))
        leaves, treedef = T.tree_flatten(fresh)
        if len(leaves) != len(d['optax']): raise ValueError("the saved state belongs to another transformation or other parameters")
        self.opt_state = treedef.unflatten([v.copy() if hasattr(v, 'copy') else v for v in d['optax']])

    def __repr__(self): return f"Optax({len(self._params())} parameters" + (f", lr={self.lr}" if self._factory else '') + ')'
