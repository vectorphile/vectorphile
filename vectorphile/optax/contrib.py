"""Newer and more experimental optimizers (optax.contrib)"""
from __future__ import annotations

import functools
import math
from typing import Any, NamedTuple

from vectorphile import numpy as np
from vectorphile.core.tensor import Tensor

from . import _alias as alias
from . import _base as base
from . import _transform as tr
from . import _tree as T
from . import schedules as _schedule
from ._wrappers import MaskedNode, chain, partition

__all__ = ['COCOBState', 'DAdaptAdamWState', 'DifferentiallyPrivateAggregateState', 'DoGState', 'DoWGState', 'HutchinsonState',
           'MadgradState', 'MechanicState', 'MomoAdamState', 'MomoState', 'MuonDimensionNumbers', 'MuonState', 'ProdigyState',
           'ReduceLROnPlateauState', 'SAMState', 'ScaleByAdemamixState', 'ScaleBySimplifiedAdEMAMixState', 'ScheduleFreeState', 'SophiaState',
           'SplitRealAndImaginaryArrays', 'SplitRealAndImaginaryState', 'acprop', 'ademamix', 'adopt', 'cocob', 'dadapt_adamw',
           'differentially_private_aggregate', 'dog', 'dowg', 'dpsgd', 'hutchinson_estimator_diag_hessian', 'madgrad', 'mechanize', 'momo',
           'momo_adam', 'muon', 'normalize', 'orthogonalize_via_newton_schulz', 'prodigy', 'reduce_on_plateau', 'sam', 'scale_by_acprop',
           'scale_by_ademamix', 'scale_by_adopt', 'scale_by_cocob', 'scale_by_dog', 'scale_by_dowg', 'scale_by_madgrad', 'scale_by_muon',
           'scale_by_shape', 'scale_by_simplified_ademamix', 'scale_by_sophia', 'schedule_free', 'schedule_free_adamw',
           'schedule_free_eval_params', 'schedule_free_sgd', 'simplified_ademamix', 'sophia', 'split_real_and_imaginary']

tm = T.tree_map
safe_increment = T.safe_increment
_EPS = float(np.finfo('float64').eps)


def _f(x):
    return float(T.scalar(np.asarray(x))) if not isinstance(x, (int, float)) else float(x)


def _rate(learning_rate, count):
    return _f(learning_rate(count)) if callable(learning_rate) else learning_rate


# ---------------------------------------------------------------------------
# ACProp, ADOPT, AdEMAMix
# ---------------------------------------------------------------------------

def scale_by_acprop(b1=0.9, b2=0.999, eps=1e-16, eps_root=1e-16):
    def init_fn(params):
        return tr.ScaleByBeliefState(count=0, mu=T.tree_zeros_like(params), nu=T.tree_zeros_like(params))

    def update_fn(updates, state, params=None):
        mu = T.tree_update_moment(updates, state.mu, b1, 1)
        err = tm(lambda g, m: g - m, updates, state.mu)
        nu = T.tree_update_moment_per_elem_norm(err, state.nu, b2, 2)
        nu = tm(lambda v: v + eps_root, nu)
        count_inc = safe_increment(state.count)
        if state.count == 0:
            nu_hat = tm(lambda x: 1.0, state.nu)
        else:
            nu_hat = T.tree_bias_correction(state.nu, b2, state.count)
        updates = tm(lambda m, v: m / (np.sqrt(v) + eps), updates, nu_hat)
        return updates, tr.ScaleByBeliefState(count=count_inc, mu=mu, nu=nu)
    return base.GradientTransformation(init_fn, update_fn)


def acprop(learning_rate, b1=0.9, b2=0.999, eps=1e-16, eps_root=1e-16, weight_decay=0.0, mask=None):
    return chain(scale_by_acprop(b1=b1, b2=b2, eps=eps, eps_root=eps_root), tr.add_decayed_weights(weight_decay, mask),
                 tr.scale_by_learning_rate(learning_rate))


def _adopt_clip(x):
    return x ** 0.25


def scale_by_adopt(b1=0.9, b2=0.9999, eps=1e-06, mu_dtype=None, *, nesterov=False, use_clipping=True, clip_value_fn=_adopt_clip):
    def init_fn(params):
        return tr.ScaleByAdamState(count=0, mu=T.tree_zeros_like(params, dtype=mu_dtype), nu=T.tree_zeros_like(params))

    def update_fn(updates, state, params=None):
        b2_ = b2 if state.count > 0 else 0
        b1_ = b1 if state.count > 0 else 1
        nu = T.tree_update_moment_per_elem_norm(updates, state.nu, b2_, 2)
        if use_clipping:
            c = _f(clip_value_fn(state.count))
            mu_updates = tm(lambda ud, v: np.clip(ud / np.maximum(np.sqrt(v), eps), -c, c), updates, state.nu)
        else:
            mu_updates = tm(lambda ud, v: ud / np.maximum(np.sqrt(v), eps), updates, state.nu)
        mu = T.tree_update_moment(mu_updates, state.mu, b1_, 1)
        out = T.tree_update_moment(mu_updates, mu, b1_, 1) if nesterov else mu
        return out, tr.ScaleByAdamState(count=safe_increment(state.count), mu=T.tree_cast(mu, mu_dtype), nu=nu)
    return base.GradientTransformation(init_fn, update_fn)


def adopt(learning_rate, b1=0.9, b2=0.9999, eps=1e-06, mu_dtype=None, *, nesterov=False, use_clipping=True, clip_value_fn=_adopt_clip):
    return chain(scale_by_adopt(b1=b1, b2=b2, eps=eps, mu_dtype=mu_dtype, nesterov=nesterov, use_clipping=use_clipping,
                                clip_value_fn=clip_value_fn), tr.scale_by_learning_rate(learning_rate))


class ScaleByAdemamixState(NamedTuple):
    count: Any
    count_m2: Any
    m1: Any
    m2: Any
    nu: Any


def scale_by_ademamix(b1=0.9, b2=0.999, b3=0.9999, alpha=6.0, eps=1e-08, eps_root=0.0, mu_dtype=None):
    def init_fn(params):
        z = lambda: T.tree_zeros_like(params, dtype=mu_dtype)       # noqa: E731
        return ScaleByAdemamixState(count=0, count_m2=0, m1=z(), m2=z(), nu=z())

    def update_fn(updates, state, params=None):
        c_b3 = _rate(b3, state.count_m2)
        c_alpha = _rate(alpha, state.count_m2)
        m1 = T.tree_update_moment(updates, state.m1, b1, order=1)
        m2 = T.tree_update_moment(updates, state.m2, c_b3, order=1)
        nu = T.tree_update_moment_per_elem_norm(updates, state.nu, b2, order=2)
        count_inc = safe_increment(state.count)
        m1_hat = T.tree_bias_correction(m1, b1, count_inc)
        nu_hat = T.tree_bias_correction(nu, b2, count_inc)
        updates = tm(lambda a, b, v: (a + c_alpha * b) / (np.sqrt(v + eps_root) + eps), m1_hat, m2, nu_hat)
        return updates, ScaleByAdemamixState(count=count_inc, count_m2=safe_increment(state.count_m2), m1=m1, m2=m2, nu=nu)
    return base.GradientTransformation(init_fn, update_fn)


def ademamix(learning_rate, b1=0.9, b2=0.999, b3=0.9999, alpha=5.0, eps=1e-08, eps_root=0.0, mu_dtype=None, weight_decay=0.0, mask=None):
    return chain(scale_by_ademamix(b1=b1, b2=b2, b3=b3, alpha=alpha, eps=eps, eps_root=eps_root, mu_dtype=mu_dtype),
                 tr.add_decayed_weights(weight_decay, mask), tr.scale_by_learning_rate(learning_rate))


class ScaleBySimplifiedAdEMAMixState(NamedTuple):
    t: Any
    m: Any
    n: Any


def scale_by_simplified_ademamix(b1=0.99, b2=0.95, alpha=0.0, eps=1e-08, eps_root=0.0):
    def init_fn(params):
        return ScaleBySimplifiedAdEMAMixState(t=0, m=T.tree_zeros_like(params), n=T.tree_zeros_like(params))

    def update_fn(updates, state, params=None):
        c_alpha = _rate(alpha, state.t)
        g = updates
        m = T.tree_add_scale(g, b1, state.m)
        sq = T.tree_mul(g, g)
        n = T.tree_add_scale(sq, b2, T.tree_sub(state.n, sq))
        t = safe_increment(state.t)
        n_hat = T.tree_bias_correction(n, b2, t)
        u = T.tree_div(T.tree_add_scale(m, c_alpha, g), tm(lambda x: np.sqrt(x + eps_root) + eps, n_hat))
        return u, ScaleBySimplifiedAdEMAMixState(t=t, m=m, n=n)
    return base.GradientTransformation(init_fn, update_fn)


def simplified_ademamix(learning_rate, b1=0.99, b2=0.95, alpha=0.0, eps=1e-08, eps_root=0.0, weight_decay=0.0, mask=None):
    return chain(scale_by_simplified_ademamix(b1=b1, b2=b2, alpha=alpha, eps=eps, eps_root=eps_root),
                 tr.add_decayed_weights(weight_decay, mask), tr.scale_by_learning_rate(learning_rate))


# ---------------------------------------------------------------------------
# Parameter-free: COCOB, MADGRAD, D-Adaptation, Prodigy, DoG, DoWG, Mechanic
# ---------------------------------------------------------------------------

class COCOBState(NamedTuple):
    init_particles: Any
    cumulative_gradients: Any
    scale: Any
    subgradients: Any
    reward: Any


def scale_by_cocob(alpha=100.0, eps=1e-08):
    def init_fn(params):
        z = T.tree_zeros_like(params)
        return COCOBState(init_particles=params, cumulative_gradients=z, scale=T.tree_scale(eps, T.tree_ones_like(params)),
                          subgradients=z, reward=z)

    def update_fn(updates, state, params):
        p0, cum, scale, sub, reward = state
        scale = tm(lambda L, c: np.maximum(L, np.abs(c)), scale, updates)
        sub = tm(lambda G, c: G + np.abs(c), sub, updates)
        reward = tm(lambda R, c, p, q: np.maximum(R - c * (p - q), 0), reward, updates, params, p0)
        cum = tm(lambda C, c: C - c, cum, updates)
        new = tm(lambda p, q, C, L, G, R: -p + (q + C / (L * np.maximum(G + L, alpha * L)) * (L + R)), params, p0, cum, scale, sub, reward)
        return new, COCOBState(init_particles=p0, cumulative_gradients=cum, scale=scale, subgradients=sub, reward=reward)
    return base.GradientTransformation(init_fn, update_fn)


def cocob(learning_rate=1.0, alpha=100.0, eps=1e-08, weight_decay=0.0, mask=None):
    return chain(tr.add_decayed_weights(weight_decay, mask), tr.scale_by_learning_rate(learning_rate, flip_sign=False),
                 scale_by_cocob(alpha, eps))


class MadgradState(NamedTuple):
    count: Any
    grad_sum_sq: Any
    s: Any
    x0: Any


def _cbrt(x):
    return np.cbrt(x) if hasattr(np, 'cbrt') else np.sign(x) * np.abs(x) ** (1.0 / 3.0)


def scale_by_madgrad(learning_rate, momentum=0.9, eps=1e-06):
    def init_fn(params):
        return MadgradState(count=0, grad_sum_sq=T.tree_zeros_like(params), s=T.tree_zeros_like(params), x0=tm(lambda x: x, params))

    def update_fn(updates, state, params=None):
        if params is None: raise ValueError(base.NO_PARAMS_MSG)
        count = state.count
        lamb = (_rate(learning_rate, count) + eps) * math.sqrt(count + 1)
        grad_sum_sq = tm(lambda q, g: q + lamb * g ** 2, state.grad_sum_sq, updates)
        s = tm(lambda sv, g: sv + lamb * g, state.s, updates)
        sigma = tm(lambda q: _cbrt(q) + eps, grad_sum_sq)
        z = tm(lambda x0, sv, sig: x0 - sv / sig, state.x0, s, sigma)
        x_new = tm(lambda zv, xk: (1 - momentum) * zv + momentum * xk, z, params)
        return tm(lambda n, o: n - o, x_new, params), MadgradState(count=safe_increment(count), grad_sum_sq=grad_sum_sq, s=s, x0=state.x0)
    return base.GradientTransformation(init_fn, update_fn)


def madgrad(learning_rate, momentum=0.9, weight_decay=0.0, eps=1e-06):
    return chain(tr.add_decayed_weights(weight_decay), scale_by_madgrad(learning_rate=learning_rate, momentum=momentum, eps=eps))


class DAdaptAdamWState(NamedTuple):
    exp_avg: Any
    exp_avg_sq: Any
    grad_sum: Any
    estim_lr: Any
    numerator_weighted: Any
    count: Any


def dadapt_adamw(learning_rate=1.0, betas=(0.9, 0.999), eps=1e-08, estim_lr0=1e-06, weight_decay=0.0, weight_decay_mask=None):
    """AdamW that estimates its own learning rate from the distance travelled (D-Adaptation)"""
    def init_fn(params):
        z = T.tree_zeros_like
        return DAdaptAdamWState(z(params), z(params), z(params), float(estim_lr0), 0.0, 0)

    def update_fn(updates, state, params=None, **extra_args):
        if params is None: raise ValueError(base.NO_PARAMS_MSG)
        beta1, beta2 = betas
        sb2 = beta2 ** 0.5
        sched = _rate(learning_rate, state.count)
        count_inc = safe_increment(state.count)
        bc = (1 - beta2 ** count_inc) ** 0.5 / (1 - beta1 ** count_inc)
        dlr = state.estim_lr * sched * bc
        s_weighted = tm(lambda sk, eas: sk / (np.sqrt(eas) + eps), state.grad_sum, state.exp_avg_sq)
        numerator_acum = _f(T.tree_vdot(updates, s_weighted))
        exp_avg = tm(lambda ea, g: beta1 * ea + (1 - beta1) * dlr * g, state.exp_avg, updates)
        exp_avg_sq = tm(lambda eas, g: beta2 * eas + (1 - beta2) * g * g, state.exp_avg_sq, updates)
        grad_sum = tm(lambda sk, g: sb2 * sk + (1 - sb2) * dlr * g, state.grad_sum, updates)
        grad_sum_l1 = _f(T.tree_sum(tm(np.abs, grad_sum)))
        numerator_weighted = sb2 * state.numerator_weighted + (1 - sb2) * dlr * numerator_acum
        denom = (1 - sb2) * grad_sum_l1
        d_estimate = numerator_weighted / denom if denom != 0 else float('nan')
        estim_lr = state.estim_lr if d_estimate != d_estimate else max(state.estim_lr, d_estimate)
        p_update = tm(lambda ea, eas: -ea / (np.sqrt(eas) + eps), exp_avg, exp_avg_sq)
        decay_tx = tr.add_decayed_weights(-(weight_decay * dlr), weight_decay_mask)
        p_update, _ = decay_tx.update(p_update, decay_tx.init(params), params)
        return p_update, DAdaptAdamWState(exp_avg, exp_avg_sq, grad_sum, estim_lr, numerator_weighted, count_inc)
    return base.GradientTransformationExtraArgs(init_fn, update_fn)


class ProdigyState(NamedTuple):
    exp_avg: Any
    exp_avg_sq: Any
    grad_sum: Any
    params0: Any
    estim_lr: Any
    numerator_weighted: Any
    count: Any


def prodigy(learning_rate=1.0, betas=(0.9, 0.999), beta3=None, eps=1e-08, estim_lr0=1e-06, estim_lr_coef=1.0, weight_decay=0.0,
            safeguard_warmup=False, weight_decay_mask=None):
    """Adam that estimates its own learning rate, faster to adapt than D-Adaptation"""
    beta1, beta2 = betas
    if beta3 is None: beta3 = beta2 ** 0.5
    decay_tx = tr.add_decayed_weights(weight_decay, weight_decay_mask)

    def init_fn(params):
        z = T.tree_zeros_like
        return ProdigyState(z(params), z(params), z(params), params, float(estim_lr0), 0.0, 0)

    def update_fn(updates, state, params=None, **extra_args):
        if params is None: raise ValueError(base.NO_PARAMS_MSG)
        count_inc = safe_increment(state.count)
        sched = _rate(learning_rate, state.count)
        estim_lr = state.estim_lr
        bc = (1 - beta2 ** count_inc) ** 0.5 / (1 - beta1 ** count_inc)
        dlr = estim_lr * sched * bc
        dg = tm(lambda g: estim_lr * g, updates)
        param_diff = tm(lambda p0, p: p0 - p, state.params0, params)
        numerator_acum = _f(T.tree_vdot(updates, param_diff))
        exp_avg = tm(lambda ea, d: beta1 * ea + (1 - beta1) * d, state.exp_avg, dg)
        exp_avg_sq = tm(lambda eas, d: beta2 * eas + (1 - beta2) * d * d, state.exp_avg_sq, dg)
        step = estim_lr if safeguard_warmup else dlr
        grad_sum = tm(lambda sk, d: beta3 * sk + step * d / estim_lr0, state.grad_sum, dg)
        numerator_weighted = beta3 * state.numerator_weighted + estim_lr / estim_lr0 * dlr * numerator_acum
        denominator = _f(T.tree_sum(tm(np.abs, grad_sum)))
        lr_estimate = estim_lr_coef * numerator_weighted / denominator if denominator != 0 else float('nan')
        new_estim_lr = state.estim_lr if lr_estimate != lr_estimate else max(state.estim_lr, lr_estimate)
        ascent = tm(lambda ea, eas: ea / (np.sqrt(eas) + estim_lr * eps), exp_avg, exp_avg_sq)
        ascent, _ = decay_tx.update(ascent, decay_tx.init(params), params)
        return T.tree_scale(-dlr, ascent), ProdigyState(exp_avg, exp_avg_sq, grad_sum, state.params0, new_estim_lr, numerator_weighted,
                                                        count_inc)
    return base.GradientTransformationExtraArgs(init_fn, update_fn)


class DoGState(NamedTuple):
    is_init_step: Any
    init_params: Any
    max_dist: Any
    sum_sq_norm_grads: Any


def scale_by_dog(init_step, eps=1e-08):
    kind, value = init_step

    def init_fn(params):
        if kind == 'distance': r = value
        elif kind == 'heuristic': r = value * (1 + _f(T.tree_norm(params)))
        elif kind == 'learning_rate': r = 0.0
        else: raise ValueError('Invalid init_step specification for scale_by_dog: init_step_type=%r' % (kind,))
        return DoGState(is_init_step=True, init_params=params, max_dist=float(r), sum_sq_norm_grads=0.0)

    def update_fn(updates, state, params):
        dist = _f(T.tree_norm(T.tree_sub(state.init_params, params)))
        max_dist = max(state.max_dist, dist)
        sos = state.sum_sq_norm_grads + _f(T.tree_norm(updates, squared=True))
        lr = max_dist / math.sqrt(sos + eps)
        if kind == 'learning_rate' and state.is_init_step: lr = value
        return T.tree_scale(lr, updates), DoGState(is_init_step=False, init_params=state.init_params, max_dist=max_dist, sum_sq_norm_grads=sos)
    return base.GradientTransformation(init_fn, update_fn)


def dog(learning_rate=1.0, init_step=('heuristic', 1e-06), eps=1e-08, weight_decay=None, mask=None):
    """Distance over gradients: SGD whose step is the distance travelled over the root of the summed squared gradients"""
    return chain(tr.add_decayed_weights(weight_decay, mask) if weight_decay is not None else base.identity(), scale_by_dog(init_step, eps),
                 tr.scale_by_learning_rate(learning_rate))


class DoWGState(NamedTuple):
    init_params: Any
    weighted_sq_norm_grads: Any
    estim_sq_dist: Any


def scale_by_dowg(init_estim_sq_dist=None, eps=0.0001):
    def init_fn(params):
        return DoWGState(init_params=params, estim_sq_dist=float(eps if init_estim_sq_dist is None else init_estim_sq_dist),
                         weighted_sq_norm_grads=0.0)

    def update_fn(updates, state, params):
        cur = _f(T.tree_norm(T.tree_sub(state.init_params, params), squared=True))
        est = max(state.estim_sq_dist, cur)
        weighted = est * _f(T.tree_norm(updates, squared=True)) + state.weighted_sq_norm_grads
        lr = est / (math.sqrt(weighted) + eps)
        return T.tree_scale(lr, updates), state._replace(estim_sq_dist=est, weighted_sq_norm_grads=weighted)
    return base.GradientTransformation(init_fn, update_fn)


def dowg(learning_rate=1.0, init_estim_sq_dist=None, eps=0.0001, weight_decay=None, mask=None):
    return chain(tr.add_decayed_weights(weight_decay, mask) if weight_decay is not None else base.identity(),
                 scale_by_dowg(init_estim_sq_dist, eps), tr.scale_by_learning_rate(learning_rate))


class MechanicState(NamedTuple):
    base_optimizer_state: Any
    count: Any
    r: Any
    m: Any
    v: Any
    s: Any
    x0: Any


def mechanize(base_optimizer, weight_decay=0.01, eps=1e-08, s_init=1e-06, num_betas=6):
    """Wrap an optimizer so that the size of its steps is learned as training goes (Mechanic)"""
    base_optimizer = base.with_extra_args_support(base_optimizer)

    def init_fn(params):
        z = lambda: np.zeros((num_betas,))       # noqa: E731
        return MechanicState(base_optimizer_state=base_optimizer.init(params), count=0, r=z(), m=z(), v=z(),
                             s=np.ones((num_betas,)) * s_init, x0=params)

    def update_fn(updates, state, params=None, **extra_args):
        if params is None: raise ValueError(base.NO_PARAMS_MSG)
        count_inc = safe_increment(state.count)
        new_neg, base_state = base_optimizer.update(updates, state.base_optimizer_state, params, **extra_args)
        x0 = params if state.count == 0 else state.x0
        s_sum = _f(np.sum(state.s))
        grad_norm = _f(T.tree_norm(updates))
        param_norm = _f(T.tree_norm(params))
        wd = weight_decay * s_sum * grad_norm / (param_norm + eps)
        updates = tm(lambda g, p: g + wd * p, updates, params)
        delta_prev = tm(lambda xt, x0i: (x0i - xt) / (s_sum + eps), params, x0)
        delta = tm(lambda si, ui: si - ui, delta_prev, new_neg)
        h = _f(T.tree_vdot(updates, delta_prev))
        clipped_h = np.clip(np.ones((num_betas,)) * h, -state.m, state.m)
        betas = np.asarray([1.0 - 0.1 ** i for i in range(1, num_betas + 1)])
        m = np.maximum(betas * state.m, abs(h) + eps)
        v = betas ** 2 * state.v + h ** 2
        r = betas * state.r + clipped_h * state.s
        wealth = s_init / num_betas * m + np.maximum(0.0, r)
        s = wealth / (np.sqrt(v) + eps)
        total = _f(np.sum(s))
        new_params = tm(lambda a, d: a - total * d, x0, delta)
        return tm(lambda n, o: n - o, new_params, params), MechanicState(base_optimizer_state=base_state, count=count_inc, r=r, m=m, v=v,
                                                                         s=s, x0=x0)
    return base.GradientTransformationExtraArgs(init_fn, update_fn)


# ---------------------------------------------------------------------------
# Momo: step sizes from the loss value
# ---------------------------------------------------------------------------

class MomoState(NamedTuple):
    exp_avg: Any
    barf: Any
    gamma: Any
    lb: Any
    count: Any


def momo(learning_rate=1.0, beta=0.9, lower_bound=0.0, weight_decay=0.0, adapt_lower_bound=False):
    """SGD with momentum whose step is capped by a model of the loss (pass ``value=loss`` to update)"""
    def init_fn(params):
        return MomoState(T.tree_zeros_like(params), 0.0, 0.0, float(lower_bound), 0)

    def update_fn(updates, state, params, *, value, **extra_args):
        if params is None: raise ValueError(base.NO_PARAMS_MSG)
        if value is None: raise ValueError('You need to pass the latest loss value to Momo.')
        count = state.count
        bt = 0.0 if count == 0 else beta
        barf = bt * state.barf + (1 - bt) * _f(value)
        exp_avg = tm(lambda ea, g: bt * ea + (1 - bt) * g, state.exp_avg, updates)
        gamma = bt * state.gamma + (1 - bt) * _f(T.tree_vdot(updates, params))
        norm = _f(T.tree_norm(exp_avg, squared=True))
        iprod = _f(T.tree_vdot(exp_avg, params))
        a = _rate(learning_rate, count)
        k = 1 + a * weight_decay
        this_lb = state.lb
        if adapt_lower_bound:
            cap = k * (barf - gamma) + iprod
            if cap < k * state.lb: this_lb = max(cap / (2 * k), lower_bound)
        t1 = 0.0 if norm <= _EPS else max(k * (barf - this_lb - gamma) + iprod, 0.0) / norm
        tau = min(a, t1)
        p_update = tm(lambda ea, p: -(a * weight_decay) / k * p - tau * ea, exp_avg, params)
        new_lb = max(barf + iprod - gamma - 0.5 * tau * norm, lower_bound) if adapt_lower_bound else state.lb
        return p_update, MomoState(exp_avg=exp_avg, barf=barf, gamma=gamma, lb=new_lb, count=safe_increment(count))
    return base.GradientTransformationExtraArgs(init_fn, update_fn)


class MomoAdamState(NamedTuple):
    exp_avg: Any
    exp_avg_sq: Any
    barf: Any
    gamma: Any
    lb: Any
    count: Any


def momo_adam(learning_rate=0.01, b1=0.9, b2=0.999, eps=1e-08, lower_bound=0.0, weight_decay=0.0, adapt_lower_bound=False):
    def init_fn(params):
        return MomoAdamState(T.tree_zeros_like(params), T.tree_zeros_like(params), 0.0, 0.0, float(lower_bound), 0)

    def update_fn(updates, state, params, *, value, **extra_args):
        if params is None: raise ValueError(base.NO_PARAMS_MSG)
        if value is None: raise ValueError('You need to pass the latest loss value to Momo.')
        count = state.count
        count_inc = safe_increment(count)
        barf = b1 * state.barf + (1 - b1) * _f(value)
        exp_avg = tm(lambda ea, g: b1 * ea + (1 - b1) * g, state.exp_avg, updates)
        exp_avg_sq = tm(lambda eas, g: b2 * eas + (1 - b2) * g * g, state.exp_avg_sq, updates)
        bc2 = 1 - b2 ** count_inc
        precond = tm(lambda eas: eps + np.sqrt(eas / bc2), exp_avg_sq)
        weighted = tm(lambda ea, prec: ea / prec, exp_avg, precond)
        norm = _f(T.tree_vdot(exp_avg, weighted))
        gamma = b1 * state.gamma + (1 - b1) * _f(T.tree_vdot(updates, params))
        iprod = _f(T.tree_vdot(exp_avg, params))
        a = _rate(learning_rate, count)
        bc1 = 1 - b1 ** count_inc
        k = 1 + a * weight_decay
        this_lb = state.lb
        if adapt_lower_bound:
            cap = k * (barf - gamma) + iprod
            if cap < k * bc1 * state.lb: this_lb = max(cap / (2 * bc1 * k), lower_bound)
        t1 = 0.0 if norm <= _EPS else max(k * (barf - bc1 * this_lb - gamma) + iprod, 0.0) / norm
        tau = min(a / bc1, t1)
        p_update = tm(lambda ea, prec, p: -(a * weight_decay) / k * p - tau * ea / prec, exp_avg, precond, params)
        new_lb = max((barf + iprod - gamma - 0.5 * tau * norm) / bc1, lower_bound) if adapt_lower_bound else state.lb
        return p_update, MomoAdamState(exp_avg=exp_avg, exp_avg_sq=exp_avg_sq, barf=barf, gamma=gamma, lb=new_lb, count=count_inc)
    return base.GradientTransformationExtraArgs(init_fn, update_fn)


# ---------------------------------------------------------------------------
# Schedule-free
# ---------------------------------------------------------------------------

class ScheduleFreeState(NamedTuple):
    b1: Any
    weight_sum: Any
    step_count: Any
    max_lr: Any
    base_optimizer_state: Any
    z: Any


def schedule_free_eval_params(state, params):
    """The parameters to evaluate with: schedule-free training keeps them apart from the ones it takes gradients at"""
    b1 = getattr(state, 'b1', None)
    z = getattr(state, 'z', None)
    if b1 is None or z is None:
        raise ValueError('schedule_free_eval_params requires a ScheduleFreeState as input.')
    return tm(lambda yi, zi: (yi - (1.0 - b1) * zi) / b1, params, z)


def schedule_free(base_optimizer, learning_rate, b1=0.9, weight_lr_power=2.0, state_dtype=None):
    """Wrap an optimizer so that it needs no learning-rate schedule (Defazio et al., 2024)"""
    base_optimizer = base.with_extra_args_support(base_optimizer)

    def init_fn(params):
        z = T.tree_cast(params, state_dtype) if state_dtype is not None else params
        z = tm(lambda t: t.copy() if hasattr(t, 'copy') else t, z)
        return ScheduleFreeState(b1=b1, weight_sum=0.0, step_count=1, max_lr=0.0, base_optimizer_state=base_optimizer.init(params), z=z)

    def update_fn(grads, state, params=None, **extra_args):
        lr = _rate(learning_rate, state.step_count)
        max_lr = max(state.max_lr, lr)
        weight = max_lr ** weight_lr_power
        total = state.weight_sum + weight
        if weight != weight or total != total: ck = float('nan')
        elif total == 0: ck = 0.0 if weight == 0 else float('inf')
        else: ck = weight / total
        base_updates, base_state = base_optimizer.update(grads, state.base_optimizer_state, params, **extra_args)
        z = tm(lambda p, u: T.cast(p + u, T.dtype_of(p)), state.z, base_updates)
        prev_x = tm(lambda y, zi: (y - (1.0 - b1) * zi) / b1, params, state.z)
        x = tm(lambda xi, zi: (1.0 - ck) * xi + ck * zi, prev_x, z)
        new_params = tm(lambda xi, zi: b1 * xi + (1.0 - b1) * zi, x, z)
        updates = tm(lambda n, p: n - p, new_params, params)
        return updates, ScheduleFreeState(b1=state.b1, weight_sum=total, step_count=safe_increment(state.step_count), max_lr=max_lr,
                                          base_optimizer_state=base_state, z=z)
    return base.GradientTransformationExtraArgs(init_fn, update_fn)


def schedule_free_sgd(learning_rate=1.0, warmup_steps=None, b1=0.9, weight_decay=None, weight_lr_power=2.0, state_dtype=None):
    if warmup_steps is not None:
        learning_rate = _schedule.warmup_constant_schedule(init_value=0, peak_value=learning_rate, warmup_steps=warmup_steps)
    optimizer = alias.sgd(learning_rate)
    if weight_decay is not None: optimizer = chain(tr.add_decayed_weights(weight_decay), optimizer)
    return schedule_free(optimizer, learning_rate=learning_rate, b1=b1, weight_lr_power=weight_lr_power, state_dtype=state_dtype)


def schedule_free_adamw(learning_rate=0.0025, warmup_steps=None, b1=0.9, b2=0.999, eps=1e-08, weight_decay=0.0, weight_lr_power=2.0,
                        state_dtype=None):
    if warmup_steps is not None:
        learning_rate = _schedule.warmup_constant_schedule(init_value=0, peak_value=learning_rate, warmup_steps=warmup_steps)
    optimizer = chain(tr.scale_by_rms(decay=b2, eps=eps, eps_in_sqrt=False, bias_correction=True), tr.add_decayed_weights(weight_decay),
                      tr.scale_by_learning_rate(learning_rate))
    return schedule_free(optimizer, learning_rate=learning_rate, b1=b1, weight_lr_power=weight_lr_power, state_dtype=state_dtype)


# ---------------------------------------------------------------------------
# Reduce on plateau
# ---------------------------------------------------------------------------

class ReduceLROnPlateauState(NamedTuple):
    scale: Any
    best_value: Any
    plateau_count: Any
    cooldown_count: Any
    count: Any
    avg_value: Any


def reduce_on_plateau(factor=0.1, patience=10, rtol=0.0001, atol=0.0, cooldown=0, accumulation_size=1, min_scale=0.0):
    """Shrink the updates when the loss (passed as ``value=``) has stopped improving"""
    if factor <= 0.0 or factor >= 1.0: raise ValueError('Factor must be in the range (0, 1), got factor = %s.' % (factor,))
    if rtol < 0.0 or atol < 0.0:
        raise ValueError('Both rtol and atol must be non-negative, got rtol = %s and atol = %s.' % (rtol, atol))
    if rtol == 0.0 and atol == 0.0:
        raise ValueError('At least one of rtol or atol must be positive, got rtol = %s and atol = %s.' % (rtol, atol))
    if rtol > 1.0: raise ValueError('rtol must be less than or equal to 1.0, got rtol = %s.' % (rtol,))

    def init_fn(params):
        return ReduceLROnPlateauState(best_value=float('inf'), plateau_count=0, scale=1.0, cooldown_count=0, count=0, avg_value=0.0)

    def update_scale(state):
        avg = state.avg_value
        improved = avg < (1 - rtol) * state.best_value - atol
        best = avg if improved else state.best_value
        cur = 0 if improved else safe_increment(state.plateau_count)
        if state.cooldown_count > 0:
            plateau, scale, cool = 0, state.scale, state.cooldown_count - 1
        else:
            hit = cur == patience
            plateau = 0 if hit else cur
            scale = max(state.scale * factor if hit else state.scale, min_scale)
            cool = cooldown if hit else 0
        return ReduceLROnPlateauState(plateau_count=plateau, best_value=best, scale=scale, cooldown_count=cool, count=0, avg_value=0.0)

    def update_fn(updates, state, params=None, *, value, **extra_args):
        new_count = safe_increment(state.count)
        new_state = state._replace(avg_value=(state.count * state.avg_value + _f(value)) / new_count, count=new_count)
        if new_count == accumulation_size: new_state = update_scale(new_state)
        s = new_state.scale
        return tm(lambda g: s * g, updates), new_state
    return base.GradientTransformationExtraArgs(init_fn, update_fn)


# ---------------------------------------------------------------------------
# Sharpness-aware minimization
# ---------------------------------------------------------------------------

class SAMState(NamedTuple):
    steps_since_sync: Any
    opt_state: Any
    adv_state: Any
    cache: Any


def normalize():
    def update_fn(updates, state, params=None):
        g_norm = T.tree_norm(updates)
        return tm(lambda g: g / g_norm, updates), state
    return base.GradientTransformation(base.init_empty_state, update_fn)


NormalizeState = base.EmptyState


def sam(optimizer, adv_optimizer, sync_period=2, reset_state=True, opaque_mode=False, batch_axis_name=None):
    """Sharpness-aware minimization: step uphill with ``adv_optimizer``, then apply ``optimizer`` using the gradient found there"""
    if sync_period < 1: raise ValueError('Synchronization period must be >= 1.')

    def init_fn(params):
        return SAMState(steps_since_sync=0, opt_state=optimizer.init(params), adv_state=adv_optimizer.init(params),
                        cache=None if opaque_mode else params)

    def transparent_update_fn(updates, state, params, *, grad_fn=None):
        first_step = state.steps_since_sync == 0
        last_step = state.steps_since_sync == sync_period - 1
        adv_updates, adv_state = adv_optimizer.update(updates, state.adv_state, params)
        adv_updates = tm(lambda x: -x, adv_updates)
        opt_updates, opt_state = optimizer.update(updates, state.opt_state, state.cache)
        opt_updates = tm(lambda c, p, u: c - p + u, state.cache, params, opt_updates)
        cache = params if first_step else state.cache
        out = opt_updates if last_step else adv_updates
        if reset_state: adv_state = adv_optimizer.init(params) if last_step else adv_state
        else: adv_state = state.adv_state if last_step else adv_state
        opt_state = opt_state if last_step else state.opt_state
        return out, SAMState(steps_since_sync=(state.steps_since_sync + 1) % sync_period, adv_state=adv_state, opt_state=opt_state, cache=cache)

    def opaque_update_fn(updates, state, params, *, grad_fn=None):
        if grad_fn is None: raise ValueError('grad_fn must be provided when opaque_mode=True.')
        adv_params, adv_updates, adv_state = params, updates, state.adv_state
        for i in range(sync_period - 1):
            adv_updates, adv_state = adv_optimizer.update(adv_updates, adv_state, adv_params)
            adv_updates = tm(lambda x: -x, adv_updates)
            adv_params = tr.apply_updates(adv_params, adv_updates)
            adv_updates = grad_fn(adv_params, i)
        if reset_state: adv_state = adv_optimizer.init(params)
        out, opt_state = optimizer.update(adv_updates, state.opt_state, params)
        return out, SAMState(steps_since_sync=0, adv_state=adv_state, opt_state=opt_state, cache=None)

    return base.GradientTransformationExtraArgs(init_fn, opaque_update_fn if opaque_mode else transparent_update_fn)


# ---------------------------------------------------------------------------
# Differential privacy
# ---------------------------------------------------------------------------

class DifferentiallyPrivateAggregateState(NamedTuple):
    rng_key: Any


def differentially_private_aggregate(l2_norm_clip, noise_multiplier, key=None, *, seed=None):
    """Clip each example's gradient, add noise and average: the aggregation step of DP-SGD.

    The updates must carry a leading batch axis: one gradient per example.
    """
    if seed is not None:
        if key is not None: raise ValueError('Only one of seed or key can be specified.')
        key = seed
    if key is None: key = 0
    key = T.canonicalize_key(key)
    noise_std = l2_norm_clip * noise_multiplier

    def init_fn(params):
        return DifferentiallyPrivateAggregateState(rng_key=key)

    def update_fn(updates, state, params=None):
        leaves, treedef = T.tree_flatten(updates)
        bsize = leaves[0].shape[0]
        clipped, _ = tr.per_example_global_norm_clip(leaves, l2_norm_clip)
        keys = T.split_key(state.rng_key, len(leaves) + 1)
        noised = [(g + noise_std * T.normal(r, g.shape, g.dtype)) / bsize for g, r in zip(clipped, keys[1:])]
        return treedef.unflatten(noised), DifferentiallyPrivateAggregateState(rng_key=keys[0])
    return base.GradientTransformation(init_fn, update_fn)


def dpsgd(learning_rate, l2_norm_clip, noise_multiplier, key=None, momentum=None, nesterov=False, *, seed=None):
    if seed is not None:
        if key is not None: raise ValueError('Only one of seed or key can be specified.')
        key = seed
    return chain(differentially_private_aggregate(l2_norm_clip=l2_norm_clip, noise_multiplier=noise_multiplier, key=key),
                 tr.trace(decay=momentum, nesterov=nesterov) if momentum is not None else base.identity(),
                 tr.scale_by_learning_rate(learning_rate))


# ---------------------------------------------------------------------------
# Complex parameters
# ---------------------------------------------------------------------------

class SplitRealAndImaginaryArrays(NamedTuple):
    real: Any
    imaginary: Any


class SplitRealAndImaginaryState(NamedTuple):
    inner_state: Any


def split_real_and_imaginary(inner):
    """Run ``inner`` on the real and imaginary parts of complex parameters as if they were separate real ones"""
    def split(x):
        return SplitRealAndImaginaryArrays(np.real(x), np.imag(x)) if np.iscomplexobj(x) else x

    def join(x):
        return x.real + x.imaginary * 1j if isinstance(x, SplitRealAndImaginaryArrays) else x

    def init_fn(params):
        return SplitRealAndImaginaryState(inner.init(tm(split, params)))

    def update_fn(updates, state, params=None):
        updates, inner_state = inner.update(tm(split, updates), state.inner_state, tm(split, params))
        return tm(join, updates, is_leaf=lambda x: isinstance(x, SplitRealAndImaginaryArrays)), SplitRealAndImaginaryState(inner_state)
    return base.GradientTransformation(init_fn, update_fn)


# ---------------------------------------------------------------------------
# Sophia
# ---------------------------------------------------------------------------

class HutchinsonState(NamedTuple):
    key: Any


class SophiaState(NamedTuple):
    count: Any
    mu: Any
    nu: Any
    hessian_fn_state: Any


def hutchinson_estimator_diag_hessian(random_seed=None):
    """Estimate the diagonal of the Hessian of ``obj_fn`` from one random Hessian-vector product.

    ``obj_fn(params)`` must be written with vectorphile Tensor operations: the
    product is computed exactly, by differentiating the gradient.
    """
    def init_fn(params):
        return HutchinsonState(key=T.canonicalize_key(random_seed if random_seed is not None else 0))

    def update_fn(updates, state, params=None, obj_fn=None, **extra_args):
        if params is None: raise ValueError('params must be provided to hutchinson update function.')
        if obj_fn is None: raise ValueError('obj_fn must be provided to hutchinson update function.')
        key, subkey = T.split_key(state.key)
        signs = T.tree_random_like(subkey, params, T.rademacher)
        leaves, treedef = T.tree_flatten(params)
        tensors = [Tensor(np.asarray(x), requires_grad=True) for x in leaves]
        out = obj_fn(treedef.unflatten(tensors))
        if not isinstance(out, Tensor):
            raise TypeError('`obj_fn` must be written with vectorphile Tensor operations; it returned %s' % (type(out).__name__,))
        out.backward(create_graph=True)
        dot = None
        for t, r in zip(tensors, T.tree_leaves(signs)):
            if t.grad is None: continue
            term = (t.grad * Tensor(np.asarray(r))).sum()
            dot = term if dot is None else dot + term
        for t in tensors: t.grad = None
        if dot is not None and getattr(dot, 'requires_grad', False): dot.backward()
        hv = treedef.unflatten([t.grad._data if t.grad is not None else np.zeros_like(t._data) for t in tensors])
        return tm(lambda h, r: h * r, hv, signs), HutchinsonState(key=key)
    return base.GradientTransformationExtraArgs(init_fn, update_fn)


_DEFAULT_HESSIAN = object()


def scale_by_sophia(b1=0.965, b2=0.99, eps=1e-08, gamma=0.01, clip_threshold=1.0, update_interval=10, hessian_diagonal_fn=_DEFAULT_HESSIAN,
                    mu_dtype=None, verbose=False, print_win_rate_every_n_steps=0):
    hess = base.with_extra_args_support(hutchinson_estimator_diag_hessian() if hessian_diagonal_fn is _DEFAULT_HESSIAN else hessian_diagonal_fn)

    def init_fn(params):
        return SophiaState(count=0, mu=T.tree_zeros_like(params, dtype=mu_dtype), nu=T.tree_zeros_like(params), hessian_fn_state=hess.init(params))

    def update_fn(updates, state, params=None, **hess_fn_kwargs):
        if params is None: raise ValueError("params must be provided to sophia's update function.")
        count_inc = safe_increment(state.count)
        grads = updates
        mu = T.tree_update_moment(updates, state.mu, b1, 1)
        mu_hat = T.tree_bias_correction(mu, b1, count_inc)
        updates = tm(lambda m, h: m / np.maximum(gamma * h, eps), mu_hat, state.nu)
        if clip_threshold is not None:
            if verbose and print_win_rate_every_n_steps and count_inc % print_win_rate_every_n_steps == 0:
                kept = sum(int(np.sum(np.abs(u) < clip_threshold)) for u in T.tree_leaves(updates))
                print('Sophia optimizer win rate: %s' % (kept / max(T.tree_size(updates), 1),))
            updates = tm(lambda u: np.clip(u, -clip_threshold, clip_threshold), updates)
        hess_state, nu = state.hessian_fn_state, state.nu
        if state.count % update_interval == 0:
            diag, hess_state = hess.update(grads, hess_state, params=params, **hess_fn_kwargs)
            nu = T.tree_update_moment(diag, nu, b2, 1)
        return updates, SophiaState(count=count_inc, mu=T.tree_cast(mu, mu_dtype), nu=nu, hessian_fn_state=hess_state)
    return base.GradientTransformationExtraArgs(init_fn, update_fn)


def sophia(learning_rate, b1=0.965, b2=0.99, eps=1e-08, weight_decay=0.0001, weight_decay_mask=None, gamma=0.01, clip_threshold=1.0,
           update_interval=10, hessian_diagonal_fn=_DEFAULT_HESSIAN, mu_dtype=None, verbose=False, print_win_rate_every_n_steps=0):
    """Sophia: Adam-like momentum divided by a running estimate of the Hessian's diagonal, with clipping"""
    return chain(scale_by_sophia(b1=b1, b2=b2, eps=eps, gamma=gamma, clip_threshold=clip_threshold, update_interval=update_interval,
                                 hessian_diagonal_fn=hessian_diagonal_fn, mu_dtype=mu_dtype, verbose=verbose,
                                 print_win_rate_every_n_steps=print_win_rate_every_n_steps),
                 tr.add_decayed_weights(weight_decay, mask=weight_decay_mask), tr.scale_by_learning_rate(learning_rate))


# ---------------------------------------------------------------------------
# Muon
# ---------------------------------------------------------------------------

class MuonDimensionNumbers(NamedTuple):
    """Which axes of a weight are its inputs (reduced over) and which its outputs; any others are batch axes"""
    reduction_axis: Any = 0
    output_axis: Any = 1


class MuonState(NamedTuple):
    count: Any
    mu: Any
    ns_coeffs: Any


_PRECONDITIONINGS = ['frobenius', 'spectral', 'aol', 'schatten']
_DEFAULT_NS_COEFFS = (3.4445, -4.775, 2.0315)
_DION_NS_COEFFS = [(4.0848, -6.8946, 2.927), (3.9505, -6.3029, 2.6377), (3.7418, -5.5913, 2.3037), (2.8769, -3.1427, 1.2046),
                   (2.8366, -3.0525, 1.2012)]
_NS_COEFFS_PRESET_DICT = {'standard': _DEFAULT_NS_COEFFS, 'dion': _DION_NS_COEFFS}
_is_dims = lambda x: isinstance(x, MuonDimensionNumbers)       # noqa: E731


def _axes(x, dims):
    red = (dims.reduction_axis,) if isinstance(dims.reduction_axis, int) else tuple(dims.reduction_axis)
    out = (dims.output_axis,) if isinstance(dims.output_axis, int) else tuple(dims.output_axis)
    return tuple(a % x.ndim for a in red), tuple(a % x.ndim for a in out)


def _fans(x, dims):
    red, out = _axes(x, dims)
    return math.prod(x.shape[a] for a in red), math.prod(x.shape[a] for a in out)


def scale_by_shape(weight_dimension_numbers=None, consistent_rms=None):
    def update_fn(updates, state, params=None):
        dims = weight_dimension_numbers(updates) if callable(weight_dimension_numbers) else weight_dimension_numbers

        def one(u, d):
            fan_in, fan_out = _fans(u, d)
            if consistent_rms is not None: return math.sqrt(max(fan_in, fan_out)) * consistent_rms * u
            return math.sqrt(max(1, fan_out / fan_in)) * u
        return tm(one, updates, dims), state
    return base.GradientTransformation(base.init_empty_state, update_fn)


def _ns_step(x, c, first=None, eps=1e-08):
    a = np.matmul(x, np.conj(x.T))
    if first == 'aol':
        s = np.expand_dims(1.0 / np.sqrt(np.maximum(np.sum(np.abs(a), axis=-1), eps)), -1)
        x, a = x * s, a * s * s.T
    elif first == 'schatten':
        s = 1.0 / math.sqrt(max(float(np.sqrt(np.sum(a * a))), eps))
        x, a = x * s, a * s ** 2
    b = c[1] * a + c[2] * np.matmul(a, a)
    return c[0] * x + np.matmul(b, x)


def orthogonalize_via_newton_schulz(x, ns_coeffs, ns_steps=5, preconditioning='frobenius', eps=1e-08, dimension_numbers=None):
    """Push the singular values of a matrix towards one with a few Newton-Schulz steps"""
    x = np.asarray(x)
    coeffs = np.asarray(ns_coeffs)
    if x.ndim != 2 and not _is_dims(dimension_numbers):
        raise ValueError('Input must have shape (m, n) or weight dimension numbers must be provided. Got shape=%s and dimension_numbers=%r.'
                         % (x.shape, dimension_numbers))
    if x.ndim == 2: dimension_numbers = MuonDimensionNumbers(reduction_axis=0, output_axis=1)
    if coeffs.ndim > 2 or coeffs.shape[-1] != 3:
        raise ValueError('Newton-Schulz coefficients must have shape (3,) or (n, 3), got %s' % (coeffs.shape,))
    if preconditioning not in _PRECONDITIONINGS: raise ValueError('Unknown preconditioning %s' % (preconditioning,))
    rows = coeffs.tolist()
    steps = [rows] * ns_steps if coeffs.ndim == 1 else rows

    def orth(m):
        transposed = m.shape[0] > m.shape[1]
        if transposed: m = m.T
        if preconditioning == 'frobenius': m = m / (float(np.sqrt(np.sum(m * m))) + eps)
        elif preconditioning == 'spectral': m = m / (float(np.linalg.norm(m, ord=2)) + eps)
        for i, c in enumerate(steps):
            m = _ns_step(m, c, preconditioning if (i == 0 and preconditioning in ('aol', 'schatten')) else None)
        return m.T if transposed else m

    red, out = _axes(x, dimension_numbers)
    if set(red) & set(out):
        raise ValueError('Normalized reduction axes and output axes must be disjoint, got %s and %s.' % (red, out))
    batch = tuple(sorted(set(range(x.ndim)) - set(red) - set(out)))
    order = batch + red + out
    inverse = tuple(sorted(range(x.ndim), key=lambda i: order[i]))
    shape_of = lambda axes: tuple(x.shape[a] for a in axes)       # noqa: E731
    flat = (math.prod(shape_of(batch)), math.prod(shape_of(red)), math.prod(shape_of(out)))
    stacked = np.transpose(x, order).reshape(flat)
    done = np.stack([orth(stacked[i]) for i in range(flat[0])]) if flat[0] else stacked
    return np.transpose(done.reshape(shape_of(batch) + shape_of(red) + shape_of(out)), inverse)


def scale_by_muon(ns_coeffs=_DEFAULT_NS_COEFFS, ns_steps=5, beta=0.95, eps=1e-08, mu_dtype=None, *, nesterov=True, adaptive=False,
                  preconditioning='frobenius', weight_dimension_numbers=None):
    def init_fn(params):
        coeffs = np.asarray(ns_coeffs)
        if coeffs.ndim > 2 or coeffs.shape[-1] != 3:
            raise ValueError('ns_coeffs must have shape (3,) or (n, 3), got %s' % (coeffs.shape,))
        if coeffs.ndim == 2:
            if not coeffs.shape[0] <= ns_steps: raise ValueError('Not enough coeffs to perform %d steps' % (ns_steps,))
            coeffs = coeffs[-ns_steps:]
        return MuonState(count=0, mu=T.tree_zeros_like(params, dtype=mu_dtype), ns_coeffs=coeffs)

    def update_fn(updates, state, params=None):
        dims = weight_dimension_numbers(updates) if callable(weight_dimension_numbers) else weight_dimension_numbers
        mu = T.tree_update_moment(updates, state.mu, beta, 1)
        count_inc = safe_increment(state.count)
        if nesterov: mu_hat = tr._nesterov_mu(mu, updates, beta, count_inc)
        else: mu_hat = T.tree_bias_correction(mu, beta, count_inc)
        if dims is None: dims = tm(lambda x: MuonDimensionNumbers(), mu_hat)
        out = tm(lambda x, d: orthogonalize_via_newton_schulz(x, state.ns_coeffs, ns_steps, preconditioning, eps, d), mu_hat, dims)
        if adaptive: out = tm(lambda x, y: float(np.sum(np.conj(x) * y)) * y, mu_hat, out)
        return out, MuonState(count=count_inc, mu=T.tree_cast(mu, mu_dtype), ns_coeffs=state.ns_coeffs)
    return base.GradientTransformation(init_fn, update_fn)


def muon(learning_rate, ns_coeffs=_DEFAULT_NS_COEFFS, ns_steps=5, beta=0.95, eps=1e-08, weight_decay=0.0, weight_decay_mask=None,
         mu_dtype=None, *, nesterov=True, adaptive=False, preconditioning='frobenius', adam_b1=0.9, adam_b2=0.999, adam_eps_root=0.0,
         adam_weight_decay=0.0, adam_learning_rate=None, muon_weight_dimension_numbers=None, consistent_rms=None):
    """Muon for the matrix-shaped parameters (orthogonalized momentum) and AdamW for the others"""
    if adam_learning_rate is None: adam_learning_rate = learning_rate
    if isinstance(ns_coeffs, str):
        if ns_coeffs not in _NS_COEFFS_PRESET_DICT: raise ValueError('Unknown ns_coeff preset string: %s' % (ns_coeffs,))
        ns_coeffs = _NS_COEFFS_PRESET_DICT[ns_coeffs]
    leafish = lambda x: x is None or _is_dims(x)       # noqa: E731
    if muon_weight_dimension_numbers is None:
        param_labels = lambda params: tm(lambda x: 'muon' if np.ndim(x) == 2 else 'adam', params)       # noqa: E731
        given = MuonDimensionNumbers()
    else:
        given = muon_weight_dimension_numbers

        def param_labels(params):
            dims = given(params) if callable(given) else given
            return tm(lambda d, x: tm(lambda y: 'muon' if d is not None else 'adam', x), dims, params, is_leaf=leafish)

    def dims_fn(params):
        dims = given(params) if callable(given) else given
        mask = tm(lambda label: label == 'muon', param_labels(params))
        return tm(lambda d, sub: tm(lambda m: d if m else MaskedNode(), sub), dims, mask,
                  is_leaf=lambda x: leafish(x) or isinstance(x, MaskedNode))

    return partition(
        transforms={'muon': chain(scale_by_muon(ns_coeffs=ns_coeffs, ns_steps=ns_steps, beta=beta, eps=eps, mu_dtype=mu_dtype,
                                                nesterov=nesterov, adaptive=adaptive, preconditioning=preconditioning,
                                                weight_dimension_numbers=dims_fn),
                                  scale_by_shape(weight_dimension_numbers=dims_fn, consistent_rms=consistent_rms),
                                  tr.add_decayed_weights(weight_decay, weight_decay_mask), tr.scale_by_learning_rate(learning_rate)),
                    'adam': alias.adamw(learning_rate=adam_learning_rate, b1=adam_b1, b2=adam_b2, eps=eps, eps_root=adam_eps_root,
                                        weight_decay=adam_weight_decay, mu_dtype=mu_dtype, nesterov=nesterov)},
        param_labels=param_labels)


# ---------------------------------------------------------------------------
# GaLore: gradients projected to a low rank before the optimizer sees them
# ---------------------------------------------------------------------------

class GaLoreDimensionNumbers(NamedTuple):
    reduction_axis: Any = 0
    output_axis: Any = 1


class GaLoreState(NamedTuple):
    count: Any
    base_optimizer_state: Any
    projector: Any


_is_galore_leaf = lambda x: x is None or isinstance(x, GaLoreDimensionNumbers)       # noqa: E731


def _galore_reshape(x, dims):
    if x.ndim < 2: raise ValueError('GaLore requires tensors with rank >= 2, got shape %s' % (x.shape,))
    red, out = _axes(x, dims)
    if set(red) & set(out):
        raise ValueError('Reduction axes %s and output axes %s must be disjoint. Got dim_nums=%r for shape %s' % (red, out, dims, x.shape))
    if len(set(red) | set(out)) != x.ndim:
        raise ValueError('All axes must be specified. Got reduction=%s, output=%s for tensor with %d dimensions' % (red, out, x.ndim))
    order = red + out
    inverse = tuple(sorted(range(x.ndim), key=lambda i: order[i]))
    moved = tuple(x.shape[a] for a in order)
    rows, cols = math.prod(x.shape[a] for a in red), math.prod(x.shape[a] for a in out)
    return (lambda y: np.transpose(y, order).reshape((rows, cols))), (lambda y: np.transpose(y.reshape(moved), inverse))


def scale_by_galore(rank=128, update_proj_gap=200, scale=1.0, base_optimizer=None, weight_dimension_numbers=None):
    """Run ``base_optimizer`` on gradients projected to their top ``rank`` singular directions, then project the result back.

    Parameters with fewer than two axes go through unprojected.  The projector
    comes from a 32-bit SVD of the gradient, recomputed every ``update_proj_gap`` steps.
    """
    if base_optimizer is None: base_optimizer = tr.scale_by_adam()
    if not isinstance(rank, int) or isinstance(rank, bool): raise TypeError('`rank` must be an int, got %s' % (type(rank),))
    if rank <= 0: raise ValueError('`rank` must be positive, got %s' % (rank,))

    def dims_of(params):
        w = weight_dimension_numbers
        if w is None: return [GaLoreDimensionNumbers() if x.ndim == 2 else None for x in T.tree_leaves(params)]
        if callable(w): w = w(params)
        if isinstance(w, GaLoreDimensionNumbers): return [w if x.ndim >= 2 else None for x in T.tree_leaves(params)]
        boxed = tm(lambda d, sub: tm(lambda y: _Box(d), sub), w, params, is_leaf=_is_galore_leaf)
        return [b.value for b in T.tree_leaves(boxed)]

    def init_fn(params):
        leaves, treedef = T.tree_flatten(params)
        if not leaves: return GaLoreState(count=0, base_optimizer_state=base_optimizer.init(params), projector=params)
        projectors, proxies = [], []
        for p, d in zip(leaves, dims_of(params)):
            if d is None:
                projectors.append(np.zeros((0, 0), dtype=p.dtype)); proxies.append(np.zeros_like(p)); continue
            m, n = _galore_reshape(p, d)[0](p).shape
            r = min(rank, m, n)
            projectors.append(np.zeros((m, r) if m >= n else (n, r), dtype=p.dtype))
            proxies.append(np.zeros((r, n) if m >= n else (m, r), dtype=p.dtype))
        return GaLoreState(count=0, base_optimizer_state=base_optimizer.init(treedef.unflatten(proxies)),
                           projector=treedef.unflatten(projectors))

    def update_fn(updates, state, params=None):
        leaves, treedef = T.tree_flatten(updates)
        dims = dims_of(updates)
        refresh = state.count % update_proj_gap == 0
        low, projectors, shapes = [], [], []
        for g, proj, d in zip(leaves, T.tree_leaves(state.projector), dims):
            if d is None:
                low.append(g); projectors.append(proj); shapes.append(None); continue
            to2d, back = _galore_reshape(g, d)
            g2 = to2d(g)
            m, n = g2.shape
            r = min(rank, m, n)
            left = m >= n
            if refresh:
                u, _, vh = np.linalg.svd(g2.astype('float32'), full_matrices=False)
                proj = (u[:, :r] if left else vh[:r, :].T).astype(g.dtype)
            low.append(np.matmul(proj.T, g2) if left else np.matmul(g2, proj))
            projectors.append(proj); shapes.append((left, back))
        low_updates, base_state = base_optimizer.update(treedef.unflatten(low), state.base_optimizer_state, None)
        full = []
        for u, proj, g, how in zip(T.tree_leaves(low_updates), projectors, leaves, shapes):
            if how is None:
                full.append(u); continue
            left, back = how
            full.append((scale * back(np.matmul(proj, u) if left else np.matmul(u, proj.T))).astype(g.dtype))
        return treedef.unflatten(full), GaLoreState(count=safe_increment(state.count), base_optimizer_state=base_state,
                                                   projector=treedef.unflatten(projectors))
    return base.GradientTransformation(init_fn, update_fn)


class _Box:
    __slots__ = ('value',)

    def __init__(self, value):
        self.value = value


def galore(learning_rate, rank=128, update_proj_gap=200, scale=1.0, base_optimizer=None, weight_decay=0.0, mask=None,
           weight_dimension_numbers=None):
    """GaLore: memory-saving training that keeps the optimizer's state in a low-rank space"""
    return chain(scale_by_galore(rank=rank, update_proj_gap=update_proj_gap, scale=scale, base_optimizer=base_optimizer,
                                 weight_dimension_numbers=weight_dimension_numbers), tr.add_decayed_weights(weight_decay, mask),
                 tr.scale_by_learning_rate(learning_rate))


__all__ += ['GaLoreDimensionNumbers', 'GaLoreState', 'galore', 'scale_by_galore']
