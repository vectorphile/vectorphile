"""Learning-rate schedules: each is a function from the step count to a value.

A step count may be a whole number or an array of them; the result follows it.
"""
from __future__ import annotations

import functools
import inspect
import math
from typing import Any, NamedTuple

from vectorphile import numpy as np

from . import _base as base
from . import _tree as T

__all__ = ['InjectHyperparamsState', 'InjectStatefulHyperparamsState', 'WrappedSchedule', 'constant_schedule', 'cosine_decay_schedule',
           'cosine_onecycle_schedule', 'exponential_decay', 'inject_hyperparams', 'inject_stateful_hyperparams', 'join_schedules',
           'linear_onecycle_schedule', 'linear_schedule', 'piecewise_constant_schedule', 'piecewise_interpolate_schedule',
           'polynomial_schedule', 'sgdr_schedule', 'warmup_constant_schedule', 'warmup_cosine_decay_schedule',
           'warmup_exponential_decay_schedule']


def _num(count):
    """A step count as a Python number when it is a single one, else as an array"""
    c = T.scalar(count)
    return c if isinstance(c, (int, float)) else np.asarray(c)


def _is_num(c):
    return isinstance(c, (int, float))


def constant_schedule(value):
    return lambda count: value


def polynomial_schedule(init_value, end_value, power, transition_steps, transition_begin=0):
    if transition_steps <= 0: return lambda count: init_value
    if transition_begin < 0: transition_begin = 0

    def schedule(count):
        c = _num(count)
        if _is_num(c): c = min(max(c - transition_begin, 0), transition_steps)
        else: c = np.clip(c - transition_begin, 0, transition_steps)
        frac = 1 - c / transition_steps
        return (init_value - end_value) * frac ** power + end_value
    return schedule


def linear_schedule(init_value, end_value, transition_steps, transition_begin=0):
    return polynomial_schedule(init_value=init_value, end_value=end_value, power=1, transition_steps=transition_steps,
                               transition_begin=transition_begin)


def piecewise_constant_schedule(init_value, boundaries_and_scales=None):
    if boundaries_and_scales is not None and not all(scale >= 0.0 for scale in boundaries_and_scales.values()):
        raise ValueError('`piecewise_constant_schedule` expects non-negative scale factors')

    def schedule(count):
        c = _num(count)
        v = init_value
        if boundaries_and_scales is not None:
            for threshold, scale in sorted(boundaries_and_scales.items()):
                if _is_num(c): indicator = 1.0 if threshold - c > 0 else 0.0
                else: indicator = np.maximum(0.0, np.sign(threshold - c))
                v = v * indicator + (1 - indicator) * scale * v
        return v
    return schedule


def exponential_decay(init_value, transition_steps, decay_rate, transition_begin=0, staircase=False, end_value=None):
    if transition_steps <= 0: return lambda count: init_value
    if decay_rate == 0: return lambda count: init_value
    if transition_begin < 0: transition_begin = 0
    lower = decay_rate < 1.0

    def schedule(count):
        c = _num(count)
        decreased = c - transition_begin
        p = decreased / transition_steps
        if _is_num(c):
            if staircase: p = math.floor(p)
            v = init_value if decreased <= 0 else init_value * decay_rate ** p
            if end_value is not None: v = max(v, end_value) if lower else min(v, end_value)
            return v
        if staircase: p = np.floor(p)
        v = np.where(decreased <= 0, init_value, init_value * np.power(decay_rate, p))
        if end_value is not None: v = np.maximum(v, end_value) if lower else np.minimum(v, end_value)
        return v
    return schedule


def cosine_decay_schedule(init_value, decay_steps, alpha=0.0, exponent=1.0):
    if not decay_steps > 0:
        raise ValueError('The cosine_decay_schedule requires positive decay_steps, got decay_steps=%s.' % (decay_steps,))
    steps = float(decay_steps) if isinstance(decay_steps, int) else decay_steps

    def schedule(count):
        c = _num(count)
        if _is_num(c):
            c = min(float(c), steps)
            cosine = 0.5 * (1 + math.cos(math.pi * c / steps))
        else:
            c = np.minimum(c, steps)
            cosine = 0.5 * (1 + np.cos(np.pi * c / steps))
        return init_value * ((1 - alpha) * cosine ** exponent + alpha)
    return schedule


def _linear_interpolate(start, end, pct):
    return (end - start) * pct + start


def _cosine_interpolate(start, end, pct):
    return end + (start - end) / 2.0 * (math.cos(math.pi * pct) + 1)


def piecewise_interpolate_schedule(interpolate_type, init_value, boundaries_and_scales=None):
    if interpolate_type == 'linear': interpolate_fn = _linear_interpolate
    elif interpolate_type == 'cosine': interpolate_fn = _cosine_interpolate
    else: raise ValueError("`interpolate_type` must be either 'cos' or 'linear'")
    if boundaries_and_scales:
        boundaries, scales = zip(*sorted(boundaries_and_scales.items()))
        if not all(scale >= 0.0 for scale in scales):
            raise ValueError('`piecewise_interpolate_schedule` expects non-negative scale factors')
    else:
        boundaries, scales = (), ()
    bounds = (0,) + tuple(boundaries)
    values = [init_value]
    for s in scales: values.append(values[-1] * s)

    def one(c):
        out = 0.0
        for i in range(len(bounds) - 1):
            if bounds[i] <= c < bounds[i + 1]:
                pct = (c - bounds[i]) / max(bounds[i + 1] - bounds[i], 1)
                out += interpolate_fn(values[i], values[i + 1], pct)
        if bounds[-1] <= c: out += values[-1]
        return out

    def schedule(count):
        c = _num(count)
        if _is_num(c): return one(c)
        flat = [one(v) for v in np.asarray(c).ravel().tolist()]
        return np.asarray(flat).reshape(np.shape(c))
    return schedule


def linear_onecycle_schedule(transition_steps, peak_value, pct_start=0.3, pct_final=0.85, div_factor=25.0, final_div_factor=10000.0):
    if transition_steps <= 0:
        raise ValueError('A linear one-cycle schedule was set with a non-positive `transition_steps`')
    return piecewise_interpolate_schedule('linear', peak_value / div_factor,
                                          {int(pct_start * transition_steps): div_factor, int(pct_final * transition_steps): 1.0 / div_factor,
                                           transition_steps: 1.0 / final_div_factor})


def cosine_onecycle_schedule(transition_steps, peak_value, pct_start=0.3, div_factor=25.0, final_div_factor=10000.0):
    if transition_steps <= 0:
        raise ValueError('A cosine one-cycle schedule was set with a non-positive `transition_steps`')
    return piecewise_interpolate_schedule('cosine', peak_value / div_factor,
                                          {int(pct_start * transition_steps): div_factor,
                                           int(transition_steps): 1.0 / (div_factor * final_div_factor)})


def join_schedules(schedules, boundaries):
    """Run the first schedule up to the first boundary, the second from there to the next, and so on"""
    def schedule(step):
        c = _num(step)
        output = schedules[0](c)
        for boundary, sched in zip(boundaries, schedules[1:]):
            if _is_num(c):
                if not c < boundary: output = sched(c - boundary)
            else:
                output = np.where(c < boundary, output, sched(c - boundary))
        return output
    return schedule


def warmup_constant_schedule(init_value, peak_value, warmup_steps):
    return linear_schedule(init_value=init_value, end_value=peak_value, transition_steps=warmup_steps)


def warmup_cosine_decay_schedule(init_value, peak_value, warmup_steps, decay_steps, end_value=0.0, exponent=1.0):
    alpha = 0.0 if peak_value == 0.0 else end_value / peak_value
    return join_schedules([linear_schedule(init_value=init_value, end_value=peak_value, transition_steps=warmup_steps),
                           cosine_decay_schedule(init_value=peak_value, decay_steps=decay_steps - warmup_steps, alpha=alpha, exponent=exponent)],
                          [warmup_steps])


def warmup_exponential_decay_schedule(init_value, peak_value, warmup_steps, transition_steps, decay_rate, transition_begin=0, staircase=False,
                                      end_value=None):
    return join_schedules([linear_schedule(init_value=init_value, end_value=peak_value, transition_steps=warmup_steps),
                           exponential_decay(init_value=peak_value, transition_steps=transition_steps, decay_rate=decay_rate,
                                             transition_begin=transition_begin, staircase=staircase, end_value=end_value)], [warmup_steps])


def sgdr_schedule(cosine_kwargs):
    """Cosine decay with warm restarts: one warmup-and-cosine cycle per entry"""
    boundaries, schedules, step = [], [], 0
    for kwargs in cosine_kwargs:
        schedules.append(warmup_cosine_decay_schedule(**kwargs))
        boundaries.append(step + kwargs['decay_steps'])
        step += kwargs['decay_steps']
    return join_schedules(schedules, boundaries[:-1])


# ---------------------------------------------------------------------------
# Hyperparameters kept in the optimizer state, where they can be read and changed
# ---------------------------------------------------------------------------

class InjectHyperparamsState(NamedTuple):
    count: Any
    hyperparams: Any
    inner_state: Any


class InjectStatefulHyperparamsState(NamedTuple):
    count: Any
    hyperparams: Any
    hyperparams_states: Any
    inner_state: Any


class WrappedScheduleState(NamedTuple):
    count: Any


class WrappedSchedule:
    """A plain schedule given the init/update/call shape of a stateful one"""

    def __init__(self, schedule_fn):
        self.schedule_fn = schedule_fn

    def init(self):
        return WrappedScheduleState(count=0)

    def update(self, state, **extra_args):
        return WrappedScheduleState(count=T.safe_increment(state.count))

    def __call__(self, state, **extra_args):
        return self.schedule_fn(state.count)


def _is_stateful(v):
    return not isinstance(v, type) and all(callable(getattr(v, n, None)) for n in ('init', 'update')) and callable(v)


def inject_hyperparams(inner_factory, static_args=(), hyperparam_dtype=None):
    """Wrap an optimizer factory so its numeric arguments live in the state as ``state.hyperparams``"""
    static_args = {static_args} if isinstance(static_args, str) else set(static_args)
    signature = inspect.signature(inner_factory)
    if not static_args.issubset(signature.parameters):
        raise ValueError('`static_args` must be a subset of the arguments of `inner_factory`: %s is not in %s'
                         % (sorted(static_args - set(signature.parameters)), list(signature.parameters)))

    @functools.wraps(inner_factory)
    def wrapped_transform(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        sched_hps, numeric_hps, other_hps = {}, {}, {}
        for name, value in bound.arguments.items():
            if name in static_args or isinstance(value, bool): other_hps[name] = value
            elif _is_stateful(value): sched_hps[name] = value
            elif callable(value): sched_hps[name] = WrappedSchedule(value)
            elif isinstance(value, (int, float)) or hasattr(value, 'dtype'): numeric_hps[name] = value
            else: other_hps[name] = value

        def init_fn(params):
            hparams = dict(numeric_hps)
            hparams_states = {k: f.init() for k, f in sched_hps.items()}
            hparams.update({k: f(hparams_states[k]) for k, f in sched_hps.items()})
            return InjectStatefulHyperparamsState(count=0, hyperparams=hparams, hyperparams_states=hparams_states,
                                                  inner_state=inner_factory(**other_hps, **hparams).init(params))

        def update_fn(updates, state, params=None, **extra_args):
            hparams = dict(state.hyperparams)
            hparams.update({k: f(state.hyperparams_states[k], **extra_args) for k, f in sched_hps.items()})
            hparams_states = {k: f.update(state.hyperparams_states[k], **extra_args) for k, f in sched_hps.items()}
            updates, inner_state = base.with_extra_args_support(inner_factory(**other_hps, **hparams)).update(
                updates, state.inner_state, params, **extra_args)
            return updates, InjectStatefulHyperparamsState(count=T.safe_increment(state.count), hyperparams=hparams,
                                                           hyperparams_states=hparams_states, inner_state=inner_state)
        return base.GradientTransformationExtraArgs(init_fn, update_fn)
    return wrapped_transform


def inject_stateful_hyperparams(inner_factory, static_args=(), hyperparam_dtype=None):
    return inject_hyperparams(inner_factory, static_args, hyperparam_dtype)
