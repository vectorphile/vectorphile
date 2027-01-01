"""The building blocks: each one rescales or reshapes a tree of gradients"""
from __future__ import annotations

import functools
from typing import Any, NamedTuple

from vectorphile import numpy as np

from . import _base as base
from . import _tree as T

tm = T.tree_map
_none = T.is_none
abs_sq = T.abs_sq
safe_increment = T.safe_increment


# ---------------------------------------------------------------------------
# Numerics
# ---------------------------------------------------------------------------

def _norm(x, ord=None, axis=None, keepdims=False):     # noqa: A002
    return np.linalg.norm(np.asarray(x), ord=ord, axis=axis, keepdims=keepdims)


def safe_norm(x, min_norm, ord=None, axis=None, keepdims=False):     # noqa: A002
    """The norm of ``x``, never below ``min_norm``"""
    x = np.asarray(x)
    if axis is None and not keepdims:
        n = float(_norm(x, ord=ord))
        return min_norm if n <= min_norm else n
    norm = _norm(x, ord=ord, axis=axis, keepdims=True)
    safe = np.where(norm <= min_norm, np.ones_like(x), x)
    if not keepdims: norm = np.squeeze(norm, axis=axis)
    masked = _norm(safe, ord=ord, axis=axis, keepdims=keepdims)
    return np.where(norm <= min_norm, min_norm, masked)


def safe_root_mean_squares(x, min_rms):
    x = np.asarray(x)
    rms = float(np.sqrt(np.mean(abs_sq(x))))
    return min_rms if rms <= min_rms else rms


def _rsqrt(x):
    return 1.0 / np.sqrt(x)


def _check_params(params):
    if params is None: raise ValueError(base.NO_PARAMS_MSG)


def _reject_complex(params):
    if any(np.iscomplexobj(x) for x in T.tree_leaves(params)):
        raise ValueError('This transformation does not support complex parameters.')


def _nesterov_mu(mu, updates, b1, count_inc):
    return tm(lambda m, g: b1 * m + (1 - b1) * g,
              T.tree_bias_correction(mu, b1, safe_increment(count_inc)), T.tree_bias_correction(updates, b1, count_inc))


# ---------------------------------------------------------------------------
# States
# ---------------------------------------------------------------------------

class ScaleByRssState(NamedTuple):
    sum_of_squares: Any


class ScaleByRmsState(NamedTuple):
    nu: Any


class ScaleByRmsWithCountState(NamedTuple):
    count: Any
    nu: Any


class ScaleByRStdDevState(NamedTuple):
    mu: Any
    nu: Any


class ScaleByRStdDevWithCountState(NamedTuple):
    count: Any
    mu: Any
    nu: Any


class ScaleByAdamState(NamedTuple):
    count: Any
    mu: Any
    nu: Any


class ScaleByAmsgradState(NamedTuple):
    count: Any
    mu: Any
    nu: Any
    nu_max: Any


class ScaleByLionState(NamedTuple):
    count: Any
    mu: Any


class ScaleByAdaDeltaState(NamedTuple):
    e_g: Any
    e_x: Any


class ScaleByAdanState(NamedTuple):
    m: Any
    v: Any
    n: Any
    g: Any
    t: Any


class ScaleByBeliefState(NamedTuple):
    count: Any
    mu: Any
    nu: Any


class ScaleByRpropState(NamedTuple):
    step_sizes: Any
    prev_updates: Any


class ScaleByScheduleState(NamedTuple):
    count: Any


class ApplyEvery(NamedTuple):
    count: Any
    grad_acc: Any


class ScaleBySM3State(NamedTuple):
    mu: Any
    nu: Any


class ScaleByNovogradState(NamedTuple):
    count: Any
    mu: Any
    nu: Any


class ScaleByOptimisticGradientState(NamedTuple):
    is_initial_step: Any
    previous_gradient: Any


class ScaleByDistanceOverGradientsState(NamedTuple):
    max_dist: Any
    grad_sum_of_squares: Any
    init_params: Any


class ScaleByLBFGSState(NamedTuple):
    count: Any
    params: Any
    updates: Any
    diff_params_memory: Any
    diff_updates_memory: Any
    weights_memory: Any


class TraceState(NamedTuple):
    trace: Any


class EmaState(NamedTuple):
    count: Any
    ema: Any


class AddNoiseState(NamedTuple):
    count: Any
    rng_key: Any


class WeightDecaySchedule(NamedTuple):
    count: Any


class ZeroNansState(NamedTuple):
    found_nan: Any


class FactoredState(NamedTuple):
    count: Any
    v_row: Any
    v_col: Any
    v: Any


AddDecayedWeightsState = base.EmptyState
ScaleState = base.EmptyState
ScaleByTrustRatioState = base.EmptyState
NonNegativeParamsState = base.EmptyState


# ---------------------------------------------------------------------------
# Second-moment scalings
# ---------------------------------------------------------------------------

def scale_by_rss(initial_accumulator_value=0.1, eps=1e-07):
    def init_fn(params):
        return ScaleByRssState(sum_of_squares=T.tree_full_like(params, initial_accumulator_value))

    def update_fn(updates, state, params=None):
        sos = tm(lambda g, t: abs_sq(g) + t, updates, state.sum_of_squares)
        inv = tm(lambda t: np.where(t > 0, _rsqrt(t + eps), 0.0), sos)
        return T.tree_mul(inv, updates), ScaleByRssState(sum_of_squares=sos)
    return base.GradientTransformation(init_fn, update_fn)


def scale_by_rms(decay=0.9, eps=1e-08, initial_scale=0.0, eps_in_sqrt=True, bias_correction=False):
    def init_fn(params):
        nu = T.tree_full_like(params, initial_scale)
        if bias_correction: return ScaleByRmsWithCountState(count=0, nu=nu)
        return ScaleByRmsState(nu=nu)

    def update_fn(updates, state, params=None):
        nu = T.tree_update_moment_per_elem_norm(updates, state.nu, decay, 2)
        if bias_correction:
            count_inc = safe_increment(state.count)
            nu_hat = T.tree_bias_correction(nu, decay, count_inc)
        else:
            nu_hat = nu
        if eps_in_sqrt: scaling = tm(lambda n: _rsqrt(n + eps), nu_hat)
        else: scaling = tm(lambda n: 1 / (np.sqrt(n) + eps), nu_hat)
        updates = tm(lambda s, g: s * g, scaling, updates)
        if bias_correction: return updates, ScaleByRmsWithCountState(count=count_inc, nu=nu)
        return updates, ScaleByRmsState(nu=nu)
    return base.GradientTransformation(init_fn, update_fn)


def scale_by_stddev(decay=0.9, eps=1e-08, initial_scale=0.0, eps_in_sqrt=True, bias_correction=False):
    def init_fn(params):
        mu = T.tree_zeros_like(params)
        nu = T.tree_full_like(params, initial_scale)
        if bias_correction: return ScaleByRStdDevWithCountState(count=0, mu=mu, nu=nu)
        return ScaleByRStdDevState(mu=mu, nu=nu)

    def update_fn(updates, state, params=None):
        mu = T.tree_update_moment(updates, state.mu, decay, 1)
        nu = T.tree_update_moment_per_elem_norm(updates, state.nu, decay, 2)
        if bias_correction:
            count_inc = safe_increment(state.count)
            mu_hat = T.tree_bias_correction(mu, decay, count_inc)
            nu_hat = T.tree_bias_correction(nu, decay, count_inc)
        else:
            mu_hat, nu_hat = mu, nu
        if eps_in_sqrt: scaling = tm(lambda m, n: _rsqrt(n - abs_sq(m) + eps), mu_hat, nu_hat)
        else: scaling = tm(lambda m, n: 1 / (np.sqrt(n - abs_sq(m)) + eps), mu_hat, nu_hat)
        updates = tm(lambda s, g: s * g, scaling, updates)
        if bias_correction: return updates, ScaleByRStdDevWithCountState(count=count_inc, mu=mu, nu=nu)
        return updates, ScaleByRStdDevState(mu=mu, nu=nu)
    return base.GradientTransformation(init_fn, update_fn)


def scale_by_adam(b1=0.9, b2=0.999, eps=1e-08, eps_root=0.0, mu_dtype=None, *, nesterov=False):
    def init_fn(params):
        return ScaleByAdamState(count=0, mu=T.tree_zeros_like(params, dtype=mu_dtype), nu=T.tree_zeros_like(params))

    def update_fn(updates, state, params=None):
        mu = T.tree_update_moment(updates, state.mu, b1, 1)
        nu = T.tree_update_moment_per_elem_norm(updates, state.nu, b2, 2)
        count_inc = safe_increment(state.count)
        if nesterov: mu_hat = _nesterov_mu(mu, updates, b1, count_inc)
        else: mu_hat = T.tree_bias_correction(mu, b1, count_inc)
        nu_hat = T.tree_bias_correction(nu, b2, count_inc)
        updates = tm(lambda m, v: None if m is None else m / (np.sqrt(v + eps_root) + eps), mu_hat, nu_hat, is_leaf=_none)
        mu = T.tree_cast(mu, mu_dtype)
        nu = T.tree_cast_like(nu, state.nu)
        return updates, ScaleByAdamState(count=count_inc, mu=mu, nu=nu)
    return base.GradientTransformation(init_fn, update_fn)


def scale_by_amsgrad(b1=0.9, b2=0.999, eps=1e-08, eps_root=0.0, mu_dtype=None, bias_correction_mu=True, bias_correction_nu=True):
    def init_fn(params):
        return ScaleByAmsgradState(count=0, mu=T.tree_zeros_like(params, dtype=mu_dtype), nu=T.tree_zeros_like(params),
                                   nu_max=T.tree_zeros_like(params))

    def update_fn(updates, state, params=None):
        mu = T.tree_update_moment(updates, state.mu, b1, 1)
        nu = T.tree_update_moment_per_elem_norm(updates, state.nu, b2, 2)
        count_inc = safe_increment(state.count)
        mu_hat = T.tree_bias_correction(mu, b1, count_inc) if bias_correction_mu else mu
        nu_eff = T.tree_bias_correction(nu, b2, count_inc) if bias_correction_nu else nu
        nu_max = tm(np.maximum, state.nu_max, nu_eff)
        updates = tm(lambda m, v: None if m is None else m / (np.sqrt(v + eps_root) + eps), mu_hat, nu_max, is_leaf=_none)
        mu = T.tree_cast(mu, mu_dtype)
        return updates, ScaleByAmsgradState(count=count_inc, mu=mu, nu=nu, nu_max=nu_max)
    return base.GradientTransformation(init_fn, update_fn)


def scale_by_adamax(b1=0.9, b2=0.999, eps=1e-08):
    def init_fn(params):
        return ScaleByAdamState(count=0, mu=T.tree_zeros_like(params), nu=T.tree_zeros_like(params))

    def update_fn(updates, state, params=None):
        count_inc = safe_increment(state.count)
        mu = T.tree_update_moment(updates, state.mu, b1, 1)
        nu = T.tree_update_infinity_moment(updates, state.nu, b2, eps)
        mu_hat = T.tree_bias_correction(mu, b1, count_inc)
        return tm(lambda m, v: m / v, mu_hat, nu), ScaleByAdamState(count=count_inc, mu=mu, nu=nu)
    return base.GradientTransformation(init_fn, update_fn)


def scale_by_lion(b1=0.9, b2=0.99, mu_dtype=None, *, mode='hard', smooth_beta=1.0):
    def init_fn(params):
        return ScaleByLionState(count=0, mu=T.tree_zeros_like(params, dtype=mu_dtype))

    def update_fn(updates, state, params=None):
        def comb(g, m):
            x = (1.0 - b1) * g + b1 * m
            if mode == 'hard': return np.sign(x)
            if mode == 'smooth': return np.tanh(smooth_beta * x)
            if mode == 'refined': return np.where(np.abs(x) < 1.0, x, np.sign(x))
            raise ValueError('Unknown lion mode: %s. It needs to be one of ["hard", "smooth", "refined"].' % (mode,))
        new = tm(comb, updates, state.mu)
        mu = T.tree_cast(T.tree_update_moment(updates, state.mu, b2, 1), mu_dtype)
        return new, ScaleByLionState(count=safe_increment(state.count), mu=mu)
    return base.GradientTransformation(init_fn, update_fn)


def scale(step_size):
    def update_fn(updates, state, params=None):
        s = T.scalar(step_size)
        return tm(lambda g: s * g, updates), state
    return base.GradientTransformation(base.init_empty_state, update_fn)


def scale_by_param_block_norm(min_scale=0.001):
    def update_fn(updates, state, params):
        _check_params(params)
        return tm(lambda u, p: u * safe_norm(p, min_scale), updates, params), state
    return base.GradientTransformation(base.init_empty_state, update_fn)


def scale_by_param_block_rms(min_scale=0.001):
    def update_fn(updates, state, params):
        _check_params(params)
        return tm(lambda u, p: u * safe_root_mean_squares(p, min_scale), updates, params), state
    return base.GradientTransformation(base.init_empty_state, update_fn)


def scale_by_adadelta(rho=0.9, eps=1e-06):
    def init_fn(params):
        return ScaleByAdaDeltaState(e_g=T.tree_zeros_like(params), e_x=T.tree_zeros_like(params))

    def update_fn(updates, state, params=None):
        e_g = T.tree_update_moment(updates, state.e_g, rho, 2)
        updates = tm(lambda g, cur, prev: np.sqrt(prev + eps) / np.sqrt(cur + eps) * g, updates, e_g, state.e_x)
        e_x = T.tree_update_moment(updates, state.e_x, rho, 2)
        return updates, ScaleByAdaDeltaState(e_g=e_g, e_x=e_x)
    return base.GradientTransformation(init_fn, update_fn)


def scale_by_adan(b1=0.98, b2=0.92, b3=0.99, eps=1e-08, eps_root=0.0):
    def init_fn(params):
        z = T.tree_zeros_like
        return ScaleByAdanState(m=z(params), v=z(params), n=z(params), g=z(params), t=0)

    def update_fn(updates, state, params=None):
        g = updates
        diff = T.tree_zeros_like(g) if state.t == 0 else T.tree_sub(g, state.g)
        m = T.tree_update_moment(g, state.m, b1, 1)
        v = T.tree_update_moment(diff, state.v, b2, 1)
        sq = T.tree_add_scale(g, 1 - b2, diff)
        n = T.tree_update_moment_per_elem_norm(sq, state.n, b3, 2)
        t = safe_increment(state.t)
        m_hat = T.tree_bias_correction(m, b1, t)
        v_hat = T.tree_bias_correction(v, b2, t)
        n_hat = T.tree_bias_correction(n, b3, t)
        u = T.tree_add_scale(m_hat, 1 - b2, v_hat)
        denom = tm(lambda x: np.sqrt(x + eps_root) + eps, n_hat)
        return T.tree_div(u, denom), ScaleByAdanState(m=m, v=v, n=n, g=g, t=t)
    return base.GradientTransformation(init_fn, update_fn)


def scale_by_belief(b1=0.9, b2=0.999, eps=1e-16, eps_root=1e-16, *, nesterov=False):
    def init_fn(params):
        return ScaleByBeliefState(count=0, mu=T.tree_zeros_like(params), nu=T.tree_zeros_like(params))

    def update_fn(updates, state, params=None):
        mu = T.tree_update_moment(updates, state.mu, b1, 1)
        err = T.tree_sub(updates, mu)
        nu = T.tree_update_moment_per_elem_norm(err, state.nu, b2, 2)
        nu = tm(lambda v: v + eps_root, nu)
        count_inc = safe_increment(state.count)
        if nesterov: mu_hat = _nesterov_mu(mu, updates, b1, count_inc)
        else: mu_hat = T.tree_bias_correction(mu, b1, count_inc)
        nu_hat = T.tree_bias_correction(nu, b2, count_inc)
        updates = tm(lambda m, v: None if m is None else m / (np.sqrt(v) + eps), mu_hat, nu_hat, is_leaf=_none)
        return updates, ScaleByBeliefState(count=count_inc, mu=mu, nu=nu)
    return base.GradientTransformation(init_fn, update_fn)


def scale_by_yogi(b1=0.9, b2=0.999, eps=0.001, eps_root=0.0, initial_accumulator_value=1e-06):
    def init_fn(params):
        return ScaleByAdamState(count=0, mu=T.tree_zeros_like(params), nu=T.tree_full_like(params, initial_accumulator_value))

    def update_fn(updates, state, params=None):
        mu = T.tree_update_moment(updates, state.mu, b1, 1)
        nu = tm(lambda g, v: v - (1 - b2) * np.sign(v - abs_sq(g)) * abs_sq(g), updates, state.nu)
        count_inc = safe_increment(state.count)
        mu_hat = T.tree_bias_correction(mu, b1, count_inc)
        nu_hat = T.tree_bias_correction(nu, b2, count_inc)
        updates = tm(lambda m, v: None if m is None else m / (np.sqrt(v + eps_root) + eps), mu_hat, nu_hat, is_leaf=_none)
        return updates, ScaleByAdamState(count=count_inc, mu=mu, nu=nu)
    return base.GradientTransformation(init_fn, update_fn)


def scale_by_radam(b1=0.9, b2=0.999, eps=1e-08, eps_root=0.0, threshold=5.0, *, nesterov=False):
    ro_inf = 2.0 / (1.0 - b2) - 1.0

    def init_fn(params):
        return ScaleByAdamState(count=0, mu=T.tree_zeros_like(params), nu=T.tree_zeros_like(params))

    def update_fn(updates, state, params=None):
        mu = T.tree_update_moment(updates, state.mu, b1, 1)
        nu = T.tree_update_moment_per_elem_norm(updates, state.nu, b2, 2)
        count_inc = safe_increment(state.count)
        b2t = b2 ** count_inc
        ro = ro_inf - 2 * count_inc * b2t / (1 - b2t)
        if nesterov: mu_hat = _nesterov_mu(mu, updates, b1, count_inc)
        else: mu_hat = T.tree_bias_correction(mu, b1, count_inc)
        nu_hat = T.tree_bias_correction(nu, b2, count_inc)
        if ro >= threshold:
            r = (((ro - 4.0) * (ro - 2.0) * ro_inf) / ((ro_inf - 4.0) * (ro_inf - 2.0) * ro)) ** 0.5
            updates = tm(lambda m, v: r * m / (np.sqrt(v + eps_root) + eps), mu_hat, nu_hat)
        else:
            updates = mu_hat
        return updates, ScaleByAdamState(count=count_inc, mu=mu, nu=nu)
    return base.GradientTransformation(init_fn, update_fn)


def scale_by_rprop(learning_rate, eta_minus=0.5, eta_plus=1.2, min_step_size=1e-06, max_step_size=50.0):
    def init_fn(params):
        return ScaleByRpropState(T.tree_full_like(params, learning_rate), T.tree_zeros_like(params))

    def update_fn(updates, state, params=None):
        sign = tm(lambda g, prev: g * prev, updates, state.prev_updates)
        step_sizes = tm(lambda s, step: np.where(s == 0, step, np.clip(step * np.where(s > 0, eta_plus, eta_minus).astype(step.dtype), min_step_size, max_step_size)),
                        sign, state.step_sizes)
        prev_updates = tm(lambda s, g, step: np.where(s < 0, np.zeros_like(g), step * np.sign(g)), sign, updates, step_sizes)
        updates = tm(lambda s, g, prev: np.where(s < 0, np.zeros_like(prev), prev), sign, prev_updates, state.prev_updates)
        return updates, ScaleByRpropState(step_sizes, prev_updates)
    return base.GradientTransformation(init_fn, update_fn)


def scale_by_sign():
    def update_fn(updates, state, params=None):
        return tm(np.sign, updates), state
    return base.GradientTransformation(base.init_empty_state, update_fn)


def scale_by_schedule(step_size_fn):
    def init_fn(params):
        return ScaleByScheduleState(count=0)

    def update_fn(updates, state, params=None):
        step = T.scalar(step_size_fn(state.count))
        return tm(lambda g: step * g, updates), ScaleByScheduleState(count=safe_increment(state.count))
    return base.GradientTransformation(init_fn, update_fn)


def scale_by_learning_rate(learning_rate=None, *, flip_sign=True):
    if learning_rate is None: return base.identity()
    m = -1 if flip_sign else 1
    if callable(learning_rate):
        return scale_by_schedule(lambda count: m * learning_rate(count))
    return scale(m * learning_rate)


def scale_by_trust_ratio(min_norm=0.0, trust_coefficient=1.0, eps=0.0):
    def update_fn(updates, state, params):
        _check_params(params)

        def one(update, param):
            param_norm = safe_norm(param, min_norm)
            update_norm = safe_norm(update, min_norm)
            if param_norm == 0.0 or update_norm == 0.0: return update * 1.0
            return update * (trust_coefficient * param_norm / (update_norm + eps))
        return tm(one, updates, params), state
    return base.GradientTransformation(base.init_empty_state, update_fn)


def apply_every(k=1):
    def init_fn(params):
        return ApplyEvery(count=0, grad_acc=T.tree_zeros_like(params))

    def update_fn(updates, state, params=None):
        c = state.count % k
        acc = c != 0
        grad_acc = tm(lambda g, ga: acc * ga + g, updates, state.grad_acc)
        emit = c == k - 1
        updates = tm(lambda ga: emit * ga, grad_acc)
        return updates, ApplyEvery(count=safe_increment(state.count) % k, grad_acc=grad_acc)
    return base.GradientTransformation(init_fn, update_fn)


def _subtract_mean(g):
    if len(np.shape(g)) > 1:
        return g - g.mean(tuple(range(1, len(g.shape))), keepdims=True)
    return g


def centralize():
    def update_fn(updates, state, params=None):
        return tm(_subtract_mean, updates), state
    return base.GradientTransformation(base.init_empty_state, update_fn)


def scale_by_sm3(b1=0.9, b2=1.0, eps=1e-08):
    def zeros_for_dim(p):
        return [np.zeros((p.shape[i],), dtype=p.dtype) for i in range(p.ndim)]

    def init_fn(params):
        _reject_complex(params)
        return ScaleBySM3State(tm(zeros_for_dim, params), T.tree_zeros_like(params))

    def expanded(shape, axis):
        return [1] * axis + [shape[axis]] + [1] * (len(shape) - axis - 1)

    def new_accum(g, v):
        c0 = 1.0 - b2 if b2 != 1.0 else 1.0
        if g.ndim < 2: return c0 * g ** 2 + b2 * v[0]
        return c0 * g ** 2 + b2 * functools.reduce(np.minimum, v)

    def new_mu(g, i):
        if g.ndim < 2: return g
        return np.max(g, axis=tuple(j for j in range(g.ndim) if j != i))

    def update_fn(updates, state, params=None):
        mu = tm(lambda g, v: [np.reshape(v[i], expanded(g.shape, i)) for i in range(g.ndim)], updates, state.mu)
        accum = tm(new_accum, updates, mu)
        inv = tm(lambda t: np.where(t > 0, _rsqrt(np.where(t > 0, t + eps, 1.0)), 0.0), accum)
        up = tm(lambda g, a: g * a, updates, inv)
        nu = T.tree_update_moment(up, state.nu, b1, 1)
        mu = tm(lambda g: [new_mu(g, i) for i in range(g.ndim)], accum)
        return nu, ScaleBySM3State(mu=mu, nu=nu)
    return base.GradientTransformation(init_fn, update_fn)


def scale_by_novograd(b1=0.9, b2=0.25, eps=1e-08, eps_root=0.0, weight_decay=0.0, mu_dtype=None):
    def init_fn(params):
        return ScaleByNovogradState(count=0, mu=T.tree_zeros_like(params, dtype=mu_dtype), nu=tm(lambda p: 0.0, params))

    def nu_addition(g):
        n = _norm(g)
        return n * n

    def mu_addition(g, p, nu):
        return g / (np.sqrt(nu + eps_root) + eps) + weight_decay * p

    def update_fn(updates, state, params):
        count_inc = safe_increment(state.count)
        if count_inc == 1:
            nu = tm(nu_addition, updates)
            mu = tm(mu_addition, updates, params, nu)
        else:
            nu = T.tree_update_moment(tm(nu_addition, updates), state.nu, b2, 1)
            add = tm(mu_addition, updates, params, nu)
            mu = tm(lambda m, u: None if m is None else b1 * m + u, state.mu, add, is_leaf=_none)
        mu = T.tree_cast(mu, mu_dtype)
        return mu, ScaleByNovogradState(count=count_inc, mu=mu, nu=nu)
    return base.GradientTransformation(init_fn, update_fn)


def scale_by_optimistic_gradient(alpha=1.0, beta=1.0):
    def init_fn(params):
        return ScaleByOptimisticGradientState(is_initial_step=True, previous_gradient=T.tree_zeros_like(params))

    def update_fn(updates, state, params=None):
        first = bool(state.is_initial_step)
        new = tm(lambda g, prev: (alpha + beta) * g - beta * (g if first else prev), updates, state.previous_gradient)
        return new, ScaleByOptimisticGradientState(is_initial_step=False, previous_gradient=updates)
    return base.GradientTransformation(init_fn, update_fn)


def scale_by_distance_over_gradients(reps_rel=1e-06, eps=1e-08, param_dtype='float32', global_scale=1.0):
    def l2(x, y=0.0):
        return float(np.sqrt(np.square(x - y).sum()))

    def init_fn(params):
        return ScaleByDistanceOverGradientsState(tm(lambda x: reps_rel * (1 + l2(x)), params), tm(lambda x: 0.0, params),
                                                 T.tree_cast(params, param_dtype))

    def update_fn(updates, state, params):
        max_dist = tm(lambda d, x, y: max(d, l2(x, y)), state.max_dist, params, state.init_params)
        g_sos = tm(lambda x, y: x + float(np.square(y).sum()), state.grad_sum_of_squares, updates)
        updates = tm(lambda g, d, s: (global_scale * (d / (s + eps) ** 0.5)) * g, updates, max_dist, g_sos)
        return updates, ScaleByDistanceOverGradientsState(max_dist, g_sos, state.init_params)
    return base.GradientTransformation(init_fn, update_fn)


def scale_by_polyak(f_min=0.0, max_learning_rate=1.0, eps=0.0, variant='sps'):
    def update_fn(updates, state, params=None, *, value, **extra_args):
        grad_sq_norm = float(T.tree_norm(updates, squared=True))
        gap = float(T.scalar(np.asarray(value))) - f_min
        if variant == 'sps': pass
        elif variant == 'sps+': gap = max(gap, 0.0)
        else: raise ValueError('Invalid argument value for Polyak SGD: variant=%r' % (variant,))
        if grad_sq_norm + eps <= np.finfo('float64').eps: step = 0.0
        else: step = min(gap / (grad_sq_norm + eps), max_learning_rate)
        return T.tree_scale(step, updates), state
    return base.GradientTransformationExtraArgs(base.init_empty_state, update_fn)


def normalize_by_update_norm(scale_factor=1.0, eps=1e-06):
    def update_fn(updates, state, params=None):
        g_norm = (T.tree_norm(updates) + eps) / scale_factor
        return tm(lambda g: g / g_norm, updates), state
    return base.GradientTransformation(base.init_empty_state, update_fn)


# ---------------------------------------------------------------------------
# L-BFGS direction
# ---------------------------------------------------------------------------

def _precondition_by_lbfgs(updates, diff_params_memory, diff_updates_memory, weights_memory, identity_scale, memory_idx):
    rhos = weights_memory
    memory_size = len(rhos)
    indices = [(memory_idx + i) % memory_size for i in range(memory_size)]
    vec = updates
    alphas = [0.0] * memory_size
    for pos in range(memory_size - 1, -1, -1):
        idx = indices[pos]
        dwi = tm(lambda x: x[idx], diff_params_memory)
        dui = tm(lambda x: x[idx], diff_updates_memory)
        alpha = rhos[idx] * float(np.real(T.tree_vdot(dwi, vec)))
        vec = T.tree_cast_like(T.tree_add_scale(vec, -alpha, dui), vec)
        alphas[pos] = alpha
    vec = T.tree_scale(identity_scale, vec)
    for pos in range(memory_size):
        idx = indices[pos]
        dwi = tm(lambda x: x[idx], diff_params_memory)
        dui = tm(lambda x: x[idx], diff_updates_memory)
        beta = rhos[idx] * float(np.real(T.tree_vdot(dui, vec)))
        vec = T.tree_cast_like(T.tree_add_scale(vec, alphas[pos] - beta, dwi), vec)
    return vec


def scale_by_lbfgs(memory_size=10, scale_init_precond=True):
    if memory_size < 1: raise ValueError('memory_size must be >= 1')

    def init_fn(params):
        stacked = tm(lambda x: np.zeros((memory_size,) + tuple(np.shape(x)), dtype=T.dtype_of(x)), params)
        return ScaleByLBFGSState(count=0, params=T.tree_zeros_like(params), updates=T.tree_zeros_like(params),
                                 diff_params_memory=stacked, diff_updates_memory=stacked, weights_memory=[0.0] * memory_size)

    def update_fn(updates, state, params):
        memory_idx = state.count % memory_size
        prev_idx = (state.count - 1) % memory_size
        if state.count > 0:
            diff_params = T.tree_sub(params, state.params)
            diff_updates = T.tree_sub(updates, state.updates)
            vdot = float(np.real(T.tree_vdot(diff_updates, diff_params)))
            weight = 0.0 if vdot == 0.0 else 1.0 / vdot
        else:
            diff_params = T.tree_zeros_like(params); diff_updates = T.tree_zeros_like(updates); weight = 0.0

        def put(mem, new):
            out = mem.copy(); out[prev_idx] = new
            return out
        dpm = tm(put, state.diff_params_memory, diff_params)
        dum = tm(put, state.diff_updates_memory, diff_updates)
        wm = list(state.weights_memory); wm[prev_idx] = weight
        if scale_init_precond:
            if state.count > 0:
                num = float(np.real(T.tree_vdot(diff_updates, diff_params)))
                den = float(T.tree_norm(diff_updates, squared=True))
                identity_scale = num / den if den > 0.0 else 1.0
            else:
                update_norm = float(T.tree_norm(updates))
                identity_scale = min(1.0, 1.0 / update_norm) if update_norm > 0 else 1.0
        else:
            identity_scale = 1.0
        precond = _precondition_by_lbfgs(updates, dpm, dum, wm, identity_scale, memory_idx)
        return precond, ScaleByLBFGSState(count=safe_increment(state.count), params=params, updates=updates,
                                          diff_params_memory=dpm, diff_updates_memory=dum, weights_memory=wm)
    return base.GradientTransformation(init_fn, update_fn)


# ---------------------------------------------------------------------------
# Accumulation
# ---------------------------------------------------------------------------

def trace(decay, nesterov=False, accumulator_dtype=None):
    def init_fn(params):
        return TraceState(trace=T.tree_zeros_like(params, dtype=accumulator_dtype))

    def update_fn(updates, state, params=None):
        d = T.scalar(decay)
        f = lambda g, t: g + d * t      # noqa: E731
        new_trace = tm(lambda g, t: None if g is None else f(g, t), updates, state.trace, is_leaf=_none)
        updates = tm(f, updates, new_trace) if nesterov else new_trace
        return updates, TraceState(trace=T.tree_cast(new_trace, accumulator_dtype))
    return base.GradientTransformation(init_fn, update_fn)


def ema(decay, debias=True, accumulator_dtype=None):
    def init_fn(params):
        return EmaState(count=0, ema=T.tree_zeros_like(params, dtype=accumulator_dtype))

    def update_fn(updates, state, params=None):
        updates = new_ema = T.tree_update_moment(updates, state.ema, decay, order=1)
        count_inc = safe_increment(state.count)
        if debias: updates = T.tree_bias_correction(new_ema, decay, count_inc)
        return updates, EmaState(count=count_inc, ema=T.tree_cast(new_ema, accumulator_dtype))
    return base.GradientTransformation(init_fn, update_fn)


# ---------------------------------------------------------------------------
# Adding
# ---------------------------------------------------------------------------

def add_decayed_weights(weight_decay=0.0, mask=None):
    def init_fn(params):
        return WeightDecaySchedule(count=0) if callable(weight_decay) else base.EmptyState()

    def update_fn(updates, state, params):
        _check_params(params)
        new_state = WeightDecaySchedule(safe_increment(state.count)) if callable(weight_decay) else state
        if isinstance(weight_decay, (int, float)) and weight_decay == 0.0:
            return updates, new_state
        s = T.scalar(weight_decay(state.count) if callable(weight_decay) else weight_decay)
        return tm(lambda g, p: None if g is None else g + s * p, updates, params, is_leaf=_none), new_state

    tx = base.GradientTransformation(init_fn, update_fn)
    if mask is not None:
        from ._wrappers import masked
        return masked(tx, mask)
    return tx


def add_noise(eta, gamma, key=None, *, seed=None):
    if seed is not None:
        if key is not None: raise ValueError('Only one of seed or key can be specified.')
        key = seed
    if key is None: key = 0

    def init_fn(params):
        return AddNoiseState(count=0, rng_key=T.canonicalize_key(key))

    def update_fn(updates, state, params=None):
        count_inc = safe_increment(state.count)
        std = (T.scalar(eta) / count_inc ** gamma) ** 0.5
        rng_key, sample_key = T.split_key(state.rng_key)
        noise = T.tree_random_like(sample_key, target_tree=updates, sampler=T.normal)
        return T.tree_add_scale(updates, std, noise), AddNoiseState(count=count_inc, rng_key=rng_key)
    return base.GradientTransformation(init_fn, update_fn)


# ---------------------------------------------------------------------------
# Clipping
# ---------------------------------------------------------------------------

def clip(max_delta):
    def update_fn(updates, state, params=None):
        return T.tree_clip(updates, -max_delta, max_delta), state
    return base.GradientTransformation(base.init_empty_state, update_fn)


def clip_by_block_rms(threshold):
    def update_fn(updates, state, params=None):
        def one(u):
            return u / max(1.0, float(np.sqrt(np.mean(abs_sq(u)))) / threshold)
        return tm(one, updates), state
    return base.GradientTransformation(base.init_empty_state, update_fn)


def clip_by_global_norm(max_norm):
    def update_fn(updates, state, params=None):
        g_norm = float(T.tree_norm(updates))
        if g_norm < max_norm: return tm(lambda t: t, updates), state
        return tm(lambda t: t / g_norm * max_norm, updates), state
    return base.GradientTransformation(base.init_empty_state, update_fn)


def global_norm(updates):
    return T.tree_norm(updates)


def _have_batch_dim(grads):
    leaves = T.tree_leaves(grads)
    n = leaves[0].shape[0]
    return all(g.ndim >= 1 and g.shape[0] == n for g in leaves)


def per_example_global_norm_clip(grads, l2_norm_clip):
    if not _have_batch_dim(grads):
        raise ValueError('Unlike other transforms, `per_example_global_norm_clip` expects `grads` to have a batch dimension in the 0th axis.')
    leaves = T.tree_leaves(grads)
    n = leaves[0].shape[0]
    sq = np.zeros((n,))
    for g in leaves:
        sq = sq + np.sum(np.reshape(abs_sq(g), (n, -1)), axis=1)
    norms = np.sqrt(sq)
    with np.errstate(divide='ignore', invalid='ignore'):
        multipliers = np.nan_to_num(np.minimum(l2_norm_clip / norms, 1.0), nan=1.0)
    num_clipped = int(np.sum(multipliers < 1.0))
    clipped_sum = tm(lambda g: np.tensordot(multipliers.astype(g.dtype), g, axes=1), grads)
    return clipped_sum, num_clipped


def per_example_layer_norm_clip(grads, global_l2_norm_clip, uniform=True):
    if not _have_batch_dim(grads):
        raise ValueError('Unlike other transforms, `per_example_layer_norm_clip` expects `grads` to have a batch dimension in the 0th axis; '
                         'got shapes: %s.' % (tm(np.shape, grads),))
    leaves, treedef = T.tree_flatten(grads)
    if uniform:
        norms = [global_l2_norm_clip * (1.0 / len(leaves)) ** 0.5] * len(leaves)
    else:
        total = sum(g[0].size for g in leaves)
        norms = [global_l2_norm_clip * (g[0].size / total) ** 0.5 for g in leaves]
    pairs = [per_example_global_norm_clip(g, c) for g, c in zip(leaves, norms)]
    return treedef.unflatten([p[0] for p in pairs]), treedef.unflatten([p[1] for p in pairs])


def unitwise_norm(x, axis=None):
    sq = abs_sq(x)
    if axis is not None: s = np.sum(sq, axis=axis, keepdims=True)
    elif np.squeeze(x).ndim <= 1: s = np.sum(sq, keepdims=True)
    elif x.ndim in (2, 3): s = np.sum(sq, axis=0, keepdims=True)
    elif x.ndim == 4: s = np.sum(sq, axis=(0, 1, 2), keepdims=True)
    elif x.ndim == 5: s = np.sum(sq, axis=(0, 1, 2, 3), keepdims=True)
    else:
        raise ValueError('Expected parameter with shape in (1, 2, 3, 4, 5), got %s. Use axis parameter to specify reduction axes for other shapes.' % (x.shape,))
    return np.broadcast_to(np.sqrt(s), x.shape)


def unitwise_clip(g_norm, max_norm, grad, div_eps=1e-06):
    clipped = grad * (max_norm / np.maximum(g_norm, div_eps))
    return np.where(g_norm < max_norm, grad, clipped)


def adaptive_grad_clip(clipping, eps=0.001, axis=None):
    def update_fn(updates, state, params):
        _check_params(params)
        g_norm = tm(lambda x: unitwise_norm(x, axis=axis), updates)
        p_norm = tm(lambda x: unitwise_norm(x, axis=axis), params)
        max_norm = tm(lambda x: clipping * np.maximum(x, eps), p_norm)
        return tm(unitwise_clip, g_norm, max_norm, updates), state
    return base.GradientTransformation(base.init_empty_state, update_fn)


# ---------------------------------------------------------------------------
# Constraints
# ---------------------------------------------------------------------------

def keep_params_nonnegative():
    def update_fn(updates, state, params):
        _check_params(params)
        return tm(lambda p, u: None if p is None else np.where(p + u < 0.0, -p, u), params, updates, is_leaf=_none), state
    return base.GradientTransformation(base.init_empty_state, update_fn)


def zero_nans():
    def init_fn(params):
        return ZeroNansState(found_nan=tm(lambda p: False, params))

    def update_fn(updates, opt_state, params=None):
        found = tm(lambda p: bool(np.any(np.isnan(p))), updates)
        return tm(lambda p: np.where(np.isnan(p), np.zeros_like(p), p), updates), ZeroNansState(found_nan=found)
    return base.GradientTransformation(init_fn, update_fn)


# ---------------------------------------------------------------------------
# Adafactor's factored second moment
# ---------------------------------------------------------------------------

def _decay_rate_pow(i, exponent=0.8):
    """Adafactor's decay rate at step ``i``, in 32-bit arithmetic as Optax computes it"""
    t = np.asarray(i + 1, dtype='float32')
    return 1.0 - t ** (-exponent)


def _factored_dims(shape, factored, min_dim_size_to_factor):
    if not factored or len(shape) < 2: return None
    order = sorted(range(len(shape)), key=lambda i: shape[i])
    if shape[order[-2]] < min_dim_size_to_factor: return None
    return int(order[-2]), int(order[-1])


def scale_by_factored_rms(factored=True, decay_rate=0.8, step_offset=0, min_dim_size_to_factor=128, epsilon=1e-30, decay_rate_fn=_decay_rate_pow):
    def split(count, results, treedef):
        return FactoredState(count=count, v_row=treedef.unflatten([r[1] for r in results]), v_col=treedef.unflatten([r[2] for r in results]),
                             v=treedef.unflatten([r[3] for r in results]))

    def init_fn(params):
        leaves, treedef = T.tree_flatten(params)
        out = []
        for p in leaves:
            p = np.asarray(p)
            one = np.zeros((1,), dtype=p.dtype)
            dims = _factored_dims(p.shape, factored, min_dim_size_to_factor)
            if dims is not None:
                d1, d0 = dims
                out.append((one, np.zeros(tuple(s for i, s in enumerate(p.shape) if i != d0), dtype=p.dtype),
                            np.zeros(tuple(s for i, s in enumerate(p.shape) if i != d1), dtype=p.dtype), one))
            else:
                out.append((one, one, one, np.zeros(p.shape, dtype=p.dtype)))
        return split(0, out, treedef)

    def update_fn(grads, state, params):
        _check_params(params)
        leaves, treedef = T.tree_flatten(grads)
        rows, cols, vs, ps = (T.tree_leaves(x) for x in (state.v_row, state.v_col, state.v, params))
        rate = decay_rate_fn(state.count - step_offset, decay_rate)
        decay_t, rest_t = T.scalar(rate), T.scalar(1.0 - rate)
        out = []
        for grad, v_row, v_col, v, param in zip(leaves, rows, cols, vs, ps):
            param = np.asarray(param); dtype = param.dtype
            one = np.zeros((1,), dtype=dtype)
            new_row, new_col, new_v = one, one, one
            dims = _factored_dims(param.shape, factored, min_dim_size_to_factor)
            grad_sqr = abs_sq(grad) + epsilon
            if dims is not None:
                d1, d0 = dims
                new_row = T.cast(decay_t * v_row + rest_t * np.mean(grad_sqr, axis=d0), dtype)
                new_col = T.cast(decay_t * v_col + rest_t * np.mean(grad_sqr, axis=d1), dtype)
                reduced_d1 = d1 - 1 if d1 > d0 else d1
                row_col_mean = np.mean(new_row, axis=reduced_d1, keepdims=True)
                row_factor = (new_row / row_col_mean) ** (-0.5)
                col_factor = new_col ** (-0.5)
                update = grad * np.expand_dims(row_factor, axis=d0) * np.expand_dims(col_factor, axis=d1)
            else:
                new_v = T.cast(decay_t * v + rest_t * grad_sqr, dtype)
                update = grad * new_v ** (-0.5)
            out.append((update, new_row, new_col, new_v))
        return treedef.unflatten([r[0] for r in out]), split(safe_increment(state.count), out, treedef)
    return base.GradientTransformation(init_fn, update_fn)


# ---------------------------------------------------------------------------
# Moment helpers kept at the top level by optax
# ---------------------------------------------------------------------------

bias_correction = T.tree_bias_correction
update_moment = T.tree_update_moment
update_infinity_moment = T.tree_update_infinity_moment
update_moment_per_elem_norm = T.tree_update_moment_per_elem_norm


def apply_updates(params, updates):
    """Add the updates to the parameters, keeping each parameter's type and precision"""
    from vectorphile.core.tensor import Tensor

    def walk(p, u):
        if p is None: return None
        k = T._kind(p)
        if k == 5: return p
        if k == 0:
            u = T.unwrap(u)
            if type(p) is Tensor:
                d = p._data
                return Tensor(T.cast(d + u, d.dtype), requires_grad=bool(getattr(p, 'requires_grad', False)))
            if hasattr(p, 'dtype'): return T.cast(p + u, p.dtype)
            return p + u
        if k == 1: return T._dict_like(p, [(key, walk(p[key], u[key])) for key in T.keys_of(p)])
        out = [walk(a, b) for a, b in zip(p, u)]
        if len(out) != len(u): raise ValueError('The updates do not have the structure of the parameters')
        if k == 2: return out if type(p) is list else type(p)(out)
        if k == 3: return tuple(out) if type(p) is tuple else type(p)(out)
        return type(p)(*out)
    return walk(params, updates)


def incremental_update(new_tensors, old_tensors, step_size):
    s = T.scalar(step_size)
    return tm(lambda new, old: None if new is None else s * new + (1.0 - s) * old, new_tensors, old_tensors, is_leaf=_none)


def periodic_update(new_tensors, old_tensors, steps, update_period):
    return new_tensors if int(T.scalar(steps)) % int(update_period) == 0 else old_tensors
