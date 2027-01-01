"""Transformations that wrap other transformations: chains, masks, accumulation, conditions"""
from __future__ import annotations

import collections
from typing import Any, NamedTuple

from vectorphile import numpy as np

from . import _base as base
from . import _transform as tr
from . import _tree as T

tm = T.tree_map
safe_increment = T.safe_increment


# ---------------------------------------------------------------------------
# Combining
# ---------------------------------------------------------------------------

def chain(*args):
    """Apply several transformations one after another"""
    transforms = [base.with_extra_args_support(t) for t in args]
    init_fns = [t.init for t in transforms]
    update_fns = [t.update for t in transforms]

    def init_fn(params):
        return tuple(fn(params) for fn in init_fns)

    def update_fn(updates, state, params=None, **extra_args):
        if len(update_fns) != len(state):
            raise ValueError('The number of updates and states has to be the same in chain! Make sure you have called init first!')
        new_state = []
        for s, fn in zip(state, update_fns):
            updates, new_s = fn(updates, s, params, **extra_args)
            new_state.append(new_s)
        return updates, tuple(new_state)
    return base.GradientTransformationExtraArgs(init_fn, update_fn)


def named_chain(*args):
    names = [name for name, _ in args]
    if len(names) != len(set(names)):
        raise ValueError('Named transformations must have unique names, but got %s' % (names,))
    transforms = [(name, base.with_extra_args_support(t)) for name, t in args]

    def init_fn(params):
        states = collections.OrderedDict()
        for name, tx in transforms: states[name] = tx.init(params)
        return states

    def update_fn(updates, state, params=None, **extra_args):
        new_state = collections.OrderedDict()
        for name, tx in transforms:
            updates, new_state[name] = tx.update(updates, state[name], params, **extra_args)
        return updates, new_state
    return base.GradientTransformationExtraArgs(init_fn, update_fn)


class PartitionState(NamedTuple):
    inner_states: Any


def partition(transforms, param_labels, *, mask_compatible_extra_args=False):
    """Give each group of parameters its own transformation, chosen by label"""
    transforms = {k: base.with_extra_args_support(v) for k, v in transforms.items()}

    def make_mask(labels, group):
        return tm(lambda label: label == group, labels)

    def init_fn(params):
        labels = param_labels(params) if callable(param_labels) else param_labels
        label_set = set(T.tree_leaves(labels))
        if not label_set.issubset(transforms.keys()):
            raise ValueError('Some parameters have no corresponding transformation.\nParameter labels: %s \nTransforms keys: %s \n'
                             % (sorted(label_set, key=str), sorted(transforms.keys(), key=str)))
        return PartitionState({group: masked(tx, make_mask(labels, group), mask_compatible_extra_args=mask_compatible_extra_args).init(params)
                               for group, tx in transforms.items()})

    def update_fn(updates, state, params=None, **extra_args):
        labels = param_labels(updates) if callable(param_labels) else param_labels
        new_inner = {}
        for group, tx in transforms.items():
            mtx = masked(tx, make_mask(labels, group), mask_compatible_extra_args=mask_compatible_extra_args)
            updates, new_inner[group] = mtx.update(updates, state.inner_states[group], params, **extra_args)
        return updates, PartitionState(new_inner)
    return base.GradientTransformationExtraArgs(init_fn, update_fn)


multi_transform = partition
MultiTransformState = PartitionState


# ---------------------------------------------------------------------------
# Masking
# ---------------------------------------------------------------------------

class MaskedState(NamedTuple):
    inner_state: Any


class MaskedNode(NamedTuple):
    """Stands where a masked-out parameter was; it has no leaves, so the inner transformation never sees it"""


def _mask_callable(mask):
    leaves = T.tree_leaves(tm(callable, mask))
    return len(leaves) > 0 and all(leaves)


def masked(inner, mask, *, mask_compatible_extra_args=False):
    """Apply ``inner`` only where ``mask`` is true and pass the other updates through untouched"""
    inner = base.with_extra_args_support(inner)

    def mask_pytree(pytree, mask_tree):
        return tm(lambda m, p: p if m else MaskedNode(), mask_tree, pytree)

    def maybe_mask_values(extra, base_pytree, mask_tree):
        if not mask_compatible_extra_args or not extra: return extra
        base_structure = T.tree_structure(base_pytree)
        return {k: mask_pytree(v, mask_tree) if T.tree_structure(v) == base_structure else v for k, v in extra.items()}

    def init_fn(params):
        if isinstance(params, T.ParamsPlaceholder):
            return MaskedState(inner_state=inner.init(params))
        mask_tree = mask(params) if _mask_callable(mask) else mask
        return MaskedState(inner_state=inner.init(mask_pytree(params, mask_tree)))

    def update_fn(updates, state, params=None, **extra_args):
        mask_tree = mask(updates) if _mask_callable(mask) else mask
        extra = maybe_mask_values(extra_args, updates, mask_tree)
        masked_updates = mask_pytree(updates, mask_tree)
        masked_params = None if params is None else mask_pytree(params, mask_tree)
        new_masked, new_inner = inner.update(masked_updates, state.inner_state, masked_params, **extra)
        new_updates = tm(lambda m, new_u, old_u: new_u if m else old_u, mask_tree, new_masked, updates)
        return new_updates, MaskedState(inner_state=new_inner)
    return base.GradientTransformationExtraArgs(init_fn, update_fn)


def freeze(mask):
    return masked(base.set_to_zero(), mask)


def selective_transform(optimizer, *, freeze_mask):
    def label_fn(params):
        return tm(lambda m: 'freeze' if m else 'train', freeze_mask)
    return partition({'train': optimizer, 'freeze': base.set_to_zero()}, param_labels=label_fn)


# ---------------------------------------------------------------------------
# Conditions
# ---------------------------------------------------------------------------

class ConditionallyTransformState(NamedTuple):
    inner_state: Any
    step: Any


class ConditionallyMaskState(NamedTuple):
    step: Any
    inner_state: Any


class ApplyIfFiniteState(NamedTuple):
    notfinite_count: Any
    last_finite: Any
    total_notfinite: Any
    inner_state: Any


def conditionally_transform(inner, should_transform_fn, forward_extra_args=False):
    inner = base.with_extra_args_support(inner)

    def init_fn(params):
        return ConditionallyTransformState(inner_state=inner.init(params), step=0)

    def update_fn(updates, state, params=None, **extra_args):
        kw = extra_args if forward_extra_args else {}
        if bool(T.scalar(should_transform_fn(state.step, **kw))):
            updates, new_inner = inner.update(updates, state.inner_state, params, **extra_args)
        else:
            new_inner = state.inner_state
        return updates, ConditionallyTransformState(new_inner, safe_increment(state.step))
    return base.GradientTransformationExtraArgs(init_fn, update_fn)


def conditionally_mask(inner, should_transform_fn, forward_extra_args=False):
    inner = base.with_extra_args_support(inner)

    def init_fn(params):
        return ConditionallyMaskState(step=0, inner_state=inner.init(params))

    def update_fn(updates, state, params=None, **extra_args):
        kw = extra_args if forward_extra_args else {}
        if bool(T.scalar(should_transform_fn(state.step, **kw))):
            updates, new_inner = inner.update(updates, state.inner_state, params, **extra_args)
        else:
            updates, new_inner = T.tree_zeros_like(updates), state.inner_state
        return updates, ConditionallyMaskState(step=safe_increment(state.step), inner_state=new_inner)
    return base.GradientTransformationExtraArgs(init_fn, update_fn)


def apply_if_finite(inner, max_consecutive_errors):
    """Skip an update that holds an infinity or a NaN, unless too many in a row have been skipped"""
    inner = base.with_extra_args_support(inner)

    def init(params):
        return ApplyIfFiniteState(notfinite_count=0, last_finite=True, total_notfinite=0, inner_state=inner.init(params))

    def update(updates, state, params=None, **extra_args):
        isfinite = all(bool(np.all(np.isfinite(p))) for p in T.tree_leaves(updates))
        notfinite_count = 0 if isfinite else safe_increment(state.notfinite_count)
        if isfinite or notfinite_count > max_consecutive_errors:
            updates, new_inner = inner.update(updates, state.inner_state, params, **extra_args)
        else:
            updates, new_inner = T.tree_zeros_like(updates), state.inner_state
        return updates, ApplyIfFiniteState(notfinite_count=notfinite_count, last_finite=isfinite,
                                           total_notfinite=state.total_notfinite if isfinite else safe_increment(state.total_notfinite),
                                           inner_state=new_inner)
    return base.GradientTransformationExtraArgs(init=init, update=update)


# ---------------------------------------------------------------------------
# Accumulating gradients over several steps
# ---------------------------------------------------------------------------

class ShouldSkipUpdateFunction:
    """The type of the function that decides whether MultiSteps should skip an update"""

    def __call__(self, updates, gradient_step, params): raise NotImplementedError


def skip_not_finite(updates, gradient_step, params):
    num = sum(int(np.sum(~np.isfinite(x))) for x in T.tree_leaves(updates))
    should_skip = num > 0
    return should_skip, {'should_skip': should_skip, 'num_not_finite': num}


def skip_large_updates(updates, gradient_step, params, max_squared_norm):
    norm_sq = T.tree_norm(updates, squared=True)
    should_skip = not (norm_sq < max_squared_norm)
    return should_skip, {'should_skip': should_skip, 'norm_squared': norm_sq}


class MultiStepsState(NamedTuple):
    mini_step: Any
    gradient_step: Any
    inner_opt_state: Any
    acc_grads: Any
    skip_state: Any = ()


class MultiSteps:
    """Accumulate the gradients of ``k`` mini-batches and apply the inner optimizer once"""

    def __init__(self, opt, every_k_schedule, use_grad_mean=True, should_skip_update_fn=None, accumulator_dtype='float32'):
        self._opt = base.with_extra_args_support(opt)
        if isinstance(every_k_schedule, int): self._every_k_schedule = lambda step: every_k_schedule
        else: self._every_k_schedule = every_k_schedule
        self._use_grad_mean = use_grad_mean
        self._accumulator_dtype = accumulator_dtype
        if use_grad_mean: self._acc_update = lambda grad, acc, *, n_acc: acc + (grad - acc) / (n_acc + 1)
        else: self._acc_update = lambda grad, acc, *, n_acc: grad + acc
        if should_skip_update_fn is None:
            def should_skip_update_fn(*unused_args, **unused_kwargs):
                return False, ()
        self._should_skip_update_fn = should_skip_update_fn

    @property
    def inner_opt(self):
        return self._opt

    def init(self, params):
        updates = T.tree_zeros_like(params)
        acc_grads = T.tree_zeros_like(params, dtype=self._accumulator_dtype)
        _, skip_state = self._should_skip_update_fn(updates, 0, params)
        return MultiStepsState(mini_step=0, gradient_step=0, inner_opt_state=self._opt.init(params), acc_grads=acc_grads, skip_state=skip_state)

    def update(self, updates, state, params=None, **extra_args):
        k_steps = int(T.scalar(self._every_k_schedule(state.gradient_step)))
        should_skip, skip_state = self._should_skip_update_fn(updates, state.gradient_step, params)
        should_skip = T.scalar(should_skip)
        if not isinstance(should_skip, bool) and type(should_skip).__name__ != 'bool_':
            raise ValueError('The `should_skip_update_fn` function should return a boolean scalar array, but it returned %r' % (should_skip,))
        if should_skip:
            acc = T.tree_cast_like(state.acc_grads, updates)
            zero_updates, _ = self._opt.update(acc, state.inner_opt_state, params=params, **extra_args)
            return T.tree_zeros_like(zero_updates), MultiStepsState(mini_step=state.mini_step, gradient_step=state.gradient_step,
                                                                    inner_opt_state=state.inner_opt_state, acc_grads=state.acc_grads,
                                                                    skip_state=skip_state)
        acc_grads = tm(lambda upd, acc: self._acc_update(upd, acc, n_acc=state.mini_step), updates, state.acc_grads)
        emit = state.mini_step == k_steps - 1
        if emit:
            final_updates, new_inner = self._opt.update(T.tree_cast_like(acc_grads, updates), state.inner_opt_state, params=params, **extra_args)
            new_state = MultiStepsState(mini_step=safe_increment(state.mini_step) % k_steps, gradient_step=safe_increment(state.gradient_step),
                                        inner_opt_state=new_inner, acc_grads=T.tree_zeros_like(acc_grads), skip_state=skip_state)
            return final_updates, new_state
        new_state = MultiStepsState(mini_step=safe_increment(state.mini_step) % k_steps, gradient_step=state.gradient_step,
                                    inner_opt_state=state.inner_opt_state, acc_grads=acc_grads, skip_state=skip_state)
        return T.tree_zeros_like(updates), new_state

    def has_updated(self, state):
        return state.mini_step == 0 and state.gradient_step > 0

    def gradient_transformation(self):
        return base.GradientTransformation(init=self.init, update=self.update)


# ---------------------------------------------------------------------------
# Layouts
# ---------------------------------------------------------------------------

def flatten(inner):
    """Run ``inner`` on all the parameters joined into one long vector"""
    inner = base.with_extra_args_support(inner)

    def _flatten(tree):
        return np.concatenate([np.reshape(np.asarray(p), (-1,)) for p in T.tree_leaves(tree)])

    def _unflatten(updates, flat):
        leaves, treedef = T.tree_flatten(updates)
        out, at = [], 0
        for u in leaves:
            n = int(np.size(u))
            out.append(np.reshape(flat[at:at + n], np.shape(u))); at += n
        return treedef.unflatten(out)

    def init_fn(params):
        return inner.init(_flatten(params))

    def update_fn(updates, state, params=None, **extra_args):
        if params is not None: params = _flatten(params)
        flat, state = inner.update(_flatten(updates), state, params, **extra_args)
        return _unflatten(updates, flat), state
    return base.GradientTransformationExtraArgs(init_fn, update_fn)


# ---------------------------------------------------------------------------
# Monitoring
# ---------------------------------------------------------------------------

class SnapshotState(NamedTuple):
    measurement: Any


class MonitorState(NamedTuple):
    measurements: Any
    measure_states: Any


def snapshot(measure_name, measure):
    def init(params):
        return SnapshotState({measure_name: measure(params)})

    def update(updates, state, params=None):
        return updates, SnapshotState({measure_name: measure(updates)})
    return base.GradientTransformation(init, update)


def monitor(measures):
    fixed = {}
    for name, measure in measures.items():
        if isinstance(measure, base.GradientTransformation): fixed[name] = base.with_extra_args_support(measure)
        else: fixed[name] = base.with_extra_args_support(base.stateless(lambda u, _, m=measure: m(u)))
    names = tuple(fixed)

    def init(params):
        return MonitorState({}, tuple(fixed[n].init(params) for n in names))

    def update(updates, state, params=None, **extra_args):
        measurements, states = {}, []
        for i, n in enumerate(names):
            measurements[n], s = fixed[n].update(updates, state.measure_states[i], params, **extra_args)
            states.append(s)
        return updates, MonitorState(measurements, tuple(states))
    return base.GradientTransformationExtraArgs(init, update)


def measure_with_ema(measure, decay, debias=True, accumulator_dtype=None):
    base_ema = tr.ema(decay, debias, accumulator_dtype)
    measurement_ema = base_ema._replace(init=lambda params: base_ema.init(measure(params)))
    return chain(base.stateless(lambda updates, _: measure(updates)), measurement_ema)


# ---------------------------------------------------------------------------
# Lookahead
# ---------------------------------------------------------------------------

class LookaheadState(NamedTuple):
    fast_state: Any
    steps_since_sync: Any


class LookaheadParams(NamedTuple):
    fast: Any
    slow: Any

    @classmethod
    def init_synced(cls, params):
        return cls(slow=params, fast=params)


def lookahead(fast_optimizer, sync_period, slow_step_size, reset_state=False):
    if sync_period < 1: raise ValueError('Synchronization period must be >= 1.')

    def init_fn(params):
        fast_params = getattr(params, 'fast', None)
        if fast_params is None: fast_params = params
        return LookaheadState(fast_state=fast_optimizer.init(fast_params), steps_since_sync=0)

    def update_fn(updates, state, params):
        updates, fast_state = fast_optimizer.update(updates, state.fast_state, params.fast)
        sync_next = state.steps_since_sync == sync_period - 1
        last_difference = tm(lambda f, u, s: f + u - s, params.fast, updates, params.slow)
        slow_updates = tm(lambda diff: slow_step_size * sync_next * diff, last_difference)
        fast_updates = tm(lambda up, diff: up - sync_next * (1 - slow_step_size) * diff, updates, last_difference)
        if reset_state and sync_next:
            fast_state = fast_optimizer.init(params.fast)
        return LookaheadParams(fast=fast_updates, slow=slow_updates), LookaheadState(fast_state, (state.steps_since_sync + 1) % sync_period)
    return base.GradientTransformation(init_fn, update_fn)
