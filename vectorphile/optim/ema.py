"""An exponential moving average of the weights of a model, for evaluation."""
from vectorphile._core._load import C as _C
from vectorphile.core.engine import no_grad
from vectorphile.optim.optimizer import average, calc


class EMA:
    """shadow = decay * shadow + (1 - decay) * weights, after every step:

        ema = EMA(model, decay=0.999)
        ... opt.step(); ema.update(model)
        ema.apply_shadow(model); validate(model); ema.restore(model)

    During the first warmup_steps updates the decay rises from 0, so that the average forgets the start sooner."""

    def __init__(self, model, decay: float = 0.9999, warmup_steps: int = 0, device=None):
        self.decay, self.warmup_steps, self._step, self._backup = decay, warmup_steps, 0, {}
        self._shadow = {n: p._data.astype(calc(p._data), copy=True) for n, p in model.named_parameters()}

    def _effective_decay(self) -> float: return self.decay * min(self._step, self.warmup_steps) / self.warmup_steps if self.warmup_steps else self.decay

    def update(self, model) -> None:
        self._step += 1; d = self._effective_decay()
        for n, p in model.named_parameters():
            if n in self._shadow: average(self._shadow[n], p._data.astype(self._shadow[n].dtype, copy=False).contiguous(), d)
            else: self._shadow[n] = p._data.astype(calc(p._data), copy=True)

    def _put(self, model, values):
        with no_grad():
            for n, p in model.named_parameters():
                if n in values: _C.own(p); p._data[...] = values[n]

    def apply_shadow(self, model) -> None:
        """Puts the average into the model; restore() puts the weights back"""
        self._backup = {n: p._data.copy() for n, p in model.named_parameters() if n in self._shadow}; self._put(model, self._shadow)

    def restore(self, model) -> None: self._put(model, self._backup); self._backup = {}
    def state_dict(self) -> dict: return {'step': self._step, 'decay': self.decay, 'shadow': {k: v.copy() for k, v in self._shadow.items()}}
    def load_state_dict(self, d: dict) -> None: self._step, self.decay, self._shadow = d['step'], d['decay'], {k: v.copy() for k, v in d['shadow'].items()}
    def __repr__(self) -> str: return f'EMA(decay={self.decay}, warmup_steps={self.warmup_steps}, step={self._step}, params={len(self._shadow)})'
