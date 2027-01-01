"""The optimizers people ask for by name, each a short chain of building blocks"""
from __future__ import annotations

import functools

from . import _base as base
from . import _transform as tr
from ._wrappers import chain, masked


def adabelief(learning_rate, b1=0.9, b2=0.999, eps=1e-16, eps_root=1e-16, weight_decay=None, weight_decay_mask=None, *, nesterov=False):
    args = [tr.scale_by_belief(b1=b1, b2=b2, eps=eps, eps_root=eps_root, nesterov=nesterov)]
    if weight_decay is not None: args.append(tr.add_decayed_weights(weight_decay, mask=weight_decay_mask))
    args.append(tr.scale_by_learning_rate(learning_rate))
    return chain(*args)


def adadelta(learning_rate=None, rho=0.9, eps=1e-06, weight_decay=0.0, weight_decay_mask=None):
    return chain(tr.add_decayed_weights(weight_decay, mask=weight_decay_mask), tr.scale_by_adadelta(rho=rho, eps=eps),
                 tr.scale_by_learning_rate(learning_rate))


def adafactor(learning_rate=None, min_dim_size_to_factor=128, decay_rate=0.8, decay_offset=0, multiply_by_parameter_scale=True,
              clipping_threshold=1.0, momentum=None, dtype_momentum='float32', weight_decay_rate=None, eps=1e-30, factored=True,
              weight_decay_mask=None):
    tx = [tr.scale_by_factored_rms(factored, decay_rate, decay_offset, min_dim_size_to_factor, eps)]
    if clipping_threshold is not None: tx.append(tr.clip_by_block_rms(clipping_threshold))
    if learning_rate is not None: tx.append(tr.scale_by_learning_rate(learning_rate, flip_sign=False))
    if multiply_by_parameter_scale: tx.append(tr.scale_by_param_block_rms())
    if momentum is not None: tx.append(tr.ema(momentum, debias=False, accumulator_dtype=dtype_momentum))
    if weight_decay_rate is not None: tx.append(tr.add_decayed_weights(weight_decay_rate, mask=weight_decay_mask))
    tx.append(tr.scale(-1))
    return chain(*tx)


def adagrad(learning_rate, initial_accumulator_value=0.1, eps=1e-07):
    return chain(tr.scale_by_rss(initial_accumulator_value=initial_accumulator_value, eps=eps), tr.scale_by_learning_rate(learning_rate))


def adam(learning_rate, b1=0.9, b2=0.999, eps=1e-08, eps_root=0.0, mu_dtype=None, *, nesterov=False):
    return chain(tr.scale_by_adam(b1=b1, b2=b2, eps=eps, eps_root=eps_root, mu_dtype=mu_dtype, nesterov=nesterov),
                 tr.scale_by_learning_rate(learning_rate))


nadam = functools.partial(adam, nesterov=True)
nadam.__doc__ = "Adam with Nesterov's momentum"


def adamw(learning_rate, b1=0.9, b2=0.999, eps=1e-08, eps_root=0.0, mu_dtype=None, weight_decay=0.0001, mask=None, *, nesterov=False):
    return chain(tr.scale_by_adam(b1=b1, b2=b2, eps=eps, eps_root=eps_root, mu_dtype=mu_dtype, nesterov=nesterov),
                 tr.add_decayed_weights(weight_decay, mask), tr.scale_by_learning_rate(learning_rate))


nadamw = functools.partial(adamw, nesterov=True)
nadamw.__doc__ = "AdamW with Nesterov's momentum"


def adan(learning_rate, b1=0.98, b2=0.92, b3=0.99, eps=1e-08, eps_root=1e-08, weight_decay=0.0, mask=None):
    return chain(tr.scale_by_adan(b1=b1, b2=b2, b3=b3, eps=eps, eps_root=eps_root), tr.add_decayed_weights(weight_decay, mask),
                 tr.scale_by_learning_rate(learning_rate))


def lion(learning_rate, b1=0.9, b2=0.99, mu_dtype=None, weight_decay=0.001, mask=None):
    return chain(tr.scale_by_lion(b1=b1, b2=b2, mu_dtype=mu_dtype), tr.add_decayed_weights(weight_decay, mask),
                 tr.scale_by_learning_rate(learning_rate))


def amsgrad(learning_rate, b1=0.9, b2=0.999, eps=1e-08, eps_root=0.0, mu_dtype=None, bias_correction_mu=True, bias_correction_nu=True):
    return chain(tr.scale_by_amsgrad(b1=b1, b2=b2, eps=eps, eps_root=eps_root, mu_dtype=mu_dtype, bias_correction_mu=bias_correction_mu,
                                     bias_correction_nu=bias_correction_nu), tr.scale_by_learning_rate(learning_rate))


def fromage(learning_rate, min_norm=1e-06):
    if not callable(learning_rate):
        mult = 1 / (1 + learning_rate ** 2) ** 0.5
        return chain(tr.scale_by_trust_ratio(min_norm), tr.scale_by_learning_rate(learning_rate * mult), tr.add_decayed_weights(mult - 1))
    mult_lr = lambda count: 1 / (1 + learning_rate(count) ** 2) ** 0.5      # noqa: E731
    return chain(tr.scale_by_trust_ratio(min_norm), tr.scale_by_learning_rate(lambda c: mult_lr(c) * learning_rate(c)),
                 tr.add_decayed_weights(lambda c: mult_lr(c) - 1))


def lars(learning_rate, weight_decay=0.0, weight_decay_mask=True, trust_coefficient=0.001, eps=0.0, trust_ratio_mask=True, momentum=0.9,
         nesterov=False):
    return chain(tr.add_decayed_weights(weight_decay, mask=weight_decay_mask),
                 masked(inner=tr.scale_by_trust_ratio(trust_coefficient=trust_coefficient, eps=eps), mask=trust_ratio_mask),
                 tr.scale_by_learning_rate(learning_rate), tr.trace(decay=momentum, nesterov=nesterov))


def lamb(learning_rate, b1=0.9, b2=0.999, eps=1e-06, eps_root=0.0, weight_decay=0.0, mask=None):
    return chain(tr.scale_by_adam(b1=b1, b2=b2, eps=eps, eps_root=eps_root), tr.add_decayed_weights(weight_decay=weight_decay, mask=mask),
                 tr.scale_by_trust_ratio(), tr.scale_by_learning_rate(learning_rate))


def noisy_sgd(learning_rate, eta=0.01, gamma=0.55, key=None, *, seed=None):
    return chain(tr.add_noise(eta, gamma, key, seed=seed), tr.scale_by_learning_rate(learning_rate))


def sign_sgd(learning_rate):
    return chain(tr.scale_by_sign(), tr.scale_by_learning_rate(learning_rate))


def signum(learning_rate, beta=0.9, accumulator_dtype=None):
    return chain(tr.ema(beta, debias=False, accumulator_dtype=accumulator_dtype), tr.scale_by_sign(), tr.scale_by_learning_rate(learning_rate))


def novograd(learning_rate, b1=0.9, b2=0.25, eps=1e-06, eps_root=0.0, weight_decay=0.0):
    return chain(tr.scale_by_novograd(b1=b1, b2=b2, eps=eps, eps_root=eps_root, weight_decay=weight_decay),
                 tr.scale_by_learning_rate(learning_rate))


def optimistic_gradient_descent(learning_rate, alpha=1.0, beta=1.0):
    return chain(tr.scale_by_optimistic_gradient(alpha=alpha, beta=beta), tr.scale_by_learning_rate(learning_rate))


def optimistic_adam(learning_rate, optimism=None, b1=0.9, b2=0.999, eps=1e-08, eps_root=0.0, mu_dtype=None, *, nesterov=True):
    if callable(learning_rate):
        raise ValueError('This version of `optimistic_adam` does not support learning rate schedules but `optimistic_adam_v2` does.')
    if optimism is None: optimism = learning_rate
    return chain(tr.scale_by_adam(b1=b1, b2=b2, eps=eps, eps_root=eps_root, mu_dtype=mu_dtype, nesterov=nesterov),
                 tr.scale_by_optimistic_gradient(alpha=learning_rate, beta=optimism), tr.scale_by_learning_rate(1.0))


def optimistic_adam_v2(learning_rate, *, alpha=1.0, beta=1.0, b1=0.9, b2=0.999, eps=1e-08, eps_root=0.0, mu_dtype=None, nesterov=True):
    return chain(tr.scale_by_adam(b1=b1, b2=b2, eps=eps, eps_root=eps_root, mu_dtype=mu_dtype, nesterov=nesterov),
                 tr.scale_by_optimistic_gradient(alpha=alpha, beta=beta), tr.scale_by_learning_rate(learning_rate))


def radam(learning_rate, b1=0.9, b2=0.999, eps=1e-08, eps_root=0.0, threshold=5.0, *, nesterov=False):
    return chain(tr.scale_by_radam(b1=b1, b2=b2, eps=eps, eps_root=eps_root, threshold=threshold, nesterov=nesterov),
                 tr.scale_by_learning_rate(learning_rate))


def rmsprop(learning_rate, decay=0.9, eps=1e-08, initial_scale=0.0, eps_in_sqrt=True, centered=False, momentum=None, nesterov=False,
            bias_correction=False):
    first = tr.scale_by_stddev if centered else tr.scale_by_rms
    return chain(first(decay=decay, eps=eps, initial_scale=initial_scale, eps_in_sqrt=eps_in_sqrt, bias_correction=bias_correction),
                 tr.scale_by_learning_rate(learning_rate),
                 tr.trace(decay=momentum, nesterov=nesterov) if momentum is not None else base.identity())


def sgd(learning_rate, momentum=None, nesterov=False, accumulator_dtype=None):
    if momentum is not None: opt = tr.trace(decay=momentum, nesterov=nesterov, accumulator_dtype=accumulator_dtype)
    else: opt = base.identity()
    return chain(opt, tr.scale_by_learning_rate(learning_rate))


def sm3(learning_rate, momentum=0.9, eps=1e-08):
    return chain(tr.scale_by_sm3(momentum, eps=eps), tr.scale(-learning_rate))


def yogi(learning_rate, b1=0.9, b2=0.999, eps=0.001):
    return chain(tr.scale_by_yogi(b1=b1, b2=b2, eps=eps), tr.scale_by_learning_rate(learning_rate))


def adamax(learning_rate, b1=0.9, b2=0.999, eps=1e-08):
    return chain(tr.scale_by_adamax(b1=b1, b2=b2, eps=eps), tr.scale_by_learning_rate(learning_rate))


def adamaxw(learning_rate, b1=0.9, b2=0.999, eps=1e-08, weight_decay=0.0001, mask=None):
    return chain(tr.scale_by_adamax(b1=b1, b2=b2, eps=eps), tr.add_decayed_weights(weight_decay, mask), tr.scale_by_learning_rate(learning_rate))


def rprop(learning_rate, eta_minus=0.5, eta_plus=1.2, min_step_size=1e-06, max_step_size=50.0):
    return chain(tr.scale_by_rprop(learning_rate=learning_rate, eta_minus=eta_minus, eta_plus=eta_plus, min_step_size=min_step_size,
                                   max_step_size=max_step_size), tr.scale(-1.0))


def polyak_sgd(max_learning_rate=1.0, scaling=1.0, f_min=0.0, eps=0.0, variant='sps'):
    return chain(sgd(learning_rate=scaling), tr.scale_by_polyak(max_learning_rate=max_learning_rate, f_min=f_min, eps=eps, variant=variant))


def dog(learning_rate=1.0, reps_rel=1e-06, eps=1e-08, param_dtype='float32', weight_decay=None, mask=None):
    return chain(tr.add_decayed_weights(weight_decay, mask) if weight_decay else base.identity(),
                 tr.scale_by_distance_over_gradients(reps_rel=reps_rel, eps=eps, param_dtype=param_dtype),
                 tr.scale_by_learning_rate(learning_rate))
