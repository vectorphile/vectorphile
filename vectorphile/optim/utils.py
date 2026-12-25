"""Limits for gradients."""
import math

from vectorphile._core import ops as _O
from vectorphile.core.engine import no_grad
from vectorphile.core.tensor import Tensor
from vectorphile.optim.optimizer import total


def _with_grad(parameters): return [p for p in ([parameters] if isinstance(parameters, Tensor) else parameters) if p.grad is not None]


def get_total_norm(parameters, norm_type: float = 2.0) -> float:
    """The norm of all gradients together, as if they were one vector"""
    gs = [p.grad._data for p in _with_grad(parameters)]; k = float(norm_type)
    if not gs: return 0.0
    if k == 2: return math.sqrt(sum(total(g) for g in gs))
    if k == math.inf: return max(float(abs(g).max()) for g in gs if g.size)
    return sum(float((abs(g.astype('float64')) ** k).sum()) for g in gs) ** (1 / k)


def clip_grad_norm_(parameters, max_norm: float, norm_type: float = 2.0, error_if_nonfinite: bool = False) -> float:
    """Scales the gradients down so that their total norm is at most max_norm. Returns the norm they had."""
    ps = _with_grad(parameters); n = get_total_norm(ps, norm_type)
    if error_if_nonfinite and not math.isfinite(n): raise RuntimeError(f"the norm of the gradients is {n}")
    k = float(max_norm) / (n + 1e-6)
    if not k >= 1:
        with no_grad():
            for p in ps: p.grad = Tensor(p.grad._data * k)
    return n


def clip_grad_value_(parameters, clip_value: float) -> None:
    """Limits every element of the gradients to [-clip_value, clip_value]"""
    c = float(clip_value)
    with no_grad():
        for p in _with_grad(parameters): p.grad = Tensor(_O.clip(p.grad._data, -c, c))
