"""Perturbed functions: smooth a function by averaging it over random shifts of its input.

The average is differentiable even where the function is not (an argmax, a sort),
because the gradient is carried by the probability of each shift.  Give the input
as vectorphile Tensors to get that gradient; plain arrays give the value alone.
"""
from __future__ import annotations

from vectorphile import numpy as np
from vectorphile.core.tensor import Tensor

from . import _tree as T

__all__ = ['Gumbel', 'Normal', 'make_perturbed_fun']


def _exp(x):
    return x.exp() if isinstance(x, Tensor) else np.exp(x)


class Normal:
    """Standard normal noise"""

    def sample(self, key, sample_shape=(), dtype=float):
        return T.normal(key, sample_shape, None if dtype is float else dtype)

    def log_prob(self, inputs):
        return -0.5 * inputs ** 2


class Gumbel:
    """Standard Gumbel noise"""

    def sample(self, key, sample_shape=(), dtype=float):
        u = T.uniform(key, sample_shape, None if dtype is float else dtype, minval=np.finfo('float64').tiny, maxval=1.0)
        return -np.log(-np.log(u))

    def log_prob(self, inputs):
        return -inputs - _exp(-inputs)


def make_perturbed_fun(fun, num_samples=1000, sigma=0.1, noise=Gumbel(), use_baseline=True):
    """``mc_estimator(key, x)``: the mean of ``fun`` over ``num_samples`` noisy copies of ``x``"""
    def mc_estimator(key, x):
        is_tensor = lambda v: isinstance(v, Tensor)          # noqa: E731
        raw = T.tree_map(lambda v: v, x)                     # the arrays, Tensors unwrapped
        tensors = [v for v in T.tree_leaves(x, is_leaf=is_tensor) if isinstance(v, Tensor)]
        differentiate = any(getattr(t, 'requires_grad', False) for t in tensors)
        baseline = fun(raw) if use_baseline else None
        total = None
        for k in T.split_key(key, num_samples):
            sample = T.tree_random_like(k, raw, sampler=lambda kk, shape, dtype: noise.sample(kk, shape))
            shifted = T.tree_map(lambda a, z: a + sigma * z, raw, sample)
            value = fun(shifted)
            if differentiate:
                logp = None
                for xt, sh in zip(T.tree_leaves(x, is_leaf=is_tensor), T.tree_leaves(shifted)):
                    z = (Tensor(np.asarray(sh)) - xt) / sigma
                    term = noise.log_prob(z).sum()
                    logp = term if logp is None else logp + term
                box = _exp(logp - logp.detach())
                out = T.tree_map(lambda val: box * Tensor(np.asarray(val)), value)
                if use_baseline:
                    out = T.tree_map(lambda o, b: o + (1 - box) * Tensor(np.asarray(b)), out, baseline, is_leaf=is_tensor)
                total = out if total is None else T.tree_map(lambda a, b: a + b, total, out, is_leaf=is_tensor)
            else:
                total = value if total is None else T.tree_add(total, value)
        if differentiate:
            return T.tree_map(lambda a: a / num_samples, total, is_leaf=is_tensor)
        return T.tree_scale(1.0 / num_samples, total)
    return mc_estimator
