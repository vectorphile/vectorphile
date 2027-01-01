"""Run a function over a large batch in smaller pieces and put the results back together (optax.microbatching)

Useful when a whole batch does not fit in memory: the function is run on one
microbatch at a time and an accumulator sums, averages or concatenates the outputs.

As in Optax, microbatch ``a`` of ``n`` holds examples ``a, a + n, a + 2n, ...``
of the batch, and concatenated outputs come back in the original order.

Where Optax uses ``jax.vmap`` to run a function per example, this module calls
the function once per example and stacks the results; pass your own ``vmap_fn``
to :func:`micro_vmap` to do that step differently.
"""
from __future__ import annotations

import collections
import dataclasses
import enum
import inspect
from typing import Any, Callable

from vectorphile import numpy as np
from vectorphile.core.tensor import Tensor

from . import _tree as T

__all__ = ['AccumulationType', 'Accumulator', 'micro_grad', 'micro_vmap', 'microbatch', 'reshape_batch_axis']

tm = T.tree_map
IndividualOutputs = collections.namedtuple('Aux', ['values', 'metrics', 'aux'])


@dataclasses.dataclass(frozen=True)
class Accumulator:
    """How to combine microbatch outputs: ``init(value)``, ``update(carry, value, index)``, ``finalize(carry)``, ``aggregate(values)``"""
    init: Callable[[Any], Any]
    update: Callable[[Any, Any, int], Any]
    finalize: Callable[[Any], Any]
    aggregate: Callable[[Any], Any]


class AccumulationType(enum.Enum):
    MEAN = enum.auto()              # average the microbatch outputs
    SUM = enum.auto()               # sum the microbatch outputs
    RUNNING_MEAN = enum.auto()      # average over the microbatches actually run
    CONCAT = enum.auto()            # concatenate the microbatch outputs along axis 0


def _arr(x):
    return np.asarray(x._data if isinstance(x, Tensor) else x)


def _floating(fn):
    def wrapper(value):
        value = _arr(value)
        if value.dtype.kind != 'f': raise ValueError('MEAN and RUNNING_MEAN Accumulators require floating-point values.')
        return fn(value)
    return wrapper


def reshape_batch_axis(tree, microbatch_size, axis=0):
    """Split the batch axis of every array in two: (number of microbatches, microbatch_size)"""
    def reshape_leaf(x):
        x = _arr(x)
        if x.shape[axis] % microbatch_size:
            raise ValueError('cannot reshape an axis of size %d into microbatches of size %d' % (x.shape[axis], microbatch_size))
        n = x.shape[axis] // microbatch_size
        y = np.reshape(x, x.shape[:axis] + (microbatch_size, n) + x.shape[axis + 1:])
        return np.swapaxes(y, axis, axis + 1)
    return tm(reshape_leaf, tree)


def _lift(acc):
    return Accumulator(lambda value: tm(acc.init, value), lambda carry, value, i: tm(lambda c, v: acc.update(c, v, i), carry, value),
                       lambda carry: tm(acc.finalize, carry), lambda values: tm(acc.aggregate, values))


def _is_acc(x):
    return isinstance(x, (Accumulator, AccumulationType))


def _compose(accumulators):
    def init(values):
        return tm(lambda acc, val: acc.init(val), accumulators, values, is_leaf=_is_acc)

    def update(carry, value, index):
        return tm(lambda acc, car, val: acc.update(car, val, index), accumulators, carry, value, is_leaf=_is_acc)

    def finalize(carry):
        return tm(lambda acc, car: acc.finalize(car), accumulators, carry, is_leaf=_is_acc)

    def aggregate(values):
        return tm(lambda acc, val: acc.aggregate(val), accumulators, values, is_leaf=_is_acc)
    return Accumulator(init, update, finalize, aggregate)


def _zeros(value):
    return np.zeros_like(_arr(value))


def _sum():
    return _lift(Accumulator(init=_zeros, update=lambda carry, value, _: carry + _arr(value), finalize=lambda x: x,
                             aggregate=lambda x: np.asarray(np.sum(_arr(x), axis=0))))


def _mean(num_microbatches):
    return _lift(Accumulator(init=_floating(_zeros), update=lambda carry, value, _: carry + _arr(value),
                             finalize=lambda carry: carry / num_microbatches, aggregate=lambda x: np.asarray(np.mean(_arr(x), axis=0))))


def _running_mean():
    def update(carry, value, index):
        p = index / (index + 1)
        return carry * p + _arr(value) * (1 - p)
    return _lift(Accumulator(init=_floating(_zeros), update=update, finalize=lambda x: x,
                             aggregate=lambda x: np.asarray(np.mean(_arr(x), axis=0))))


def _concat(num_microbatches):
    def init(value):
        value = _arr(value)
        return np.zeros((num_microbatches,) + value.shape, dtype=value.dtype)

    def update(carry, value, index):
        carry[index] = _arr(value)
        return carry

    def finalize(carry):
        if carry.ndim < 2: return np.reshape(carry, (-1,))
        return np.reshape(np.swapaxes(carry, 0, 1), (-1,) + carry.shape[2:])
    return _lift(Accumulator(init, update, finalize, lambda x: x))


def _canonicalize(tree, num_microbatches):
    def fun(acc):
        if isinstance(acc, Accumulator): return acc
        if acc is AccumulationType.MEAN: return _mean(num_microbatches)
        if acc is AccumulationType.SUM: return _sum()
        if acc is AccumulationType.RUNNING_MEAN: return _running_mean()
        if acc is AccumulationType.CONCAT: return _concat(num_microbatches)
        raise ValueError('Unknown accumulator: %s' % (acc,))
    return _compose(tm(fun, tree, is_leaf=_is_acc))


def _normalize_call(sig, args, kwargs):
    bound = sig.bind(*args, **kwargs)
    return bound.args, bound.kwargs


def _resolve_batch_args(sig, argnums, argnames, in_axes):
    positional = {inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD}
    names = list(sig.parameters.keys())
    new_argnums, new_argnames = list(argnums), []
    argnum_ax, argname_ax = list(in_axes[:len(argnums)]), []
    for i, name in enumerate(argnames):
        axis = in_axes[len(argnums) + i]
        param = sig.parameters.get(name)
        if param is not None and param.kind in positional:
            new_argnums.append(names.index(name)); argnum_ax.append(axis)
        else:
            new_argnames.append(name); argname_ax.append(axis)
    return tuple(new_argnums), tuple(new_argnames), tuple(argnum_ax + argname_ax)


def _take(tree, index, axis):
    def fun(x):
        x = _arr(x)
        if x.shape[axis] == 0: return np.zeros(x.shape[:axis] + x.shape[axis + 1:], dtype=x.dtype)
        return np.take(x, index, axis=axis)
    return tm(fun, tree)


def microbatch(fun, argnums, microbatch_size, accumulator=AccumulationType.SUM, *, argnames=(), in_axes=0, num_real_microbatches=None):
    """Make ``fun`` run on microbatches of the arguments named by ``argnums`` and ``argnames`` and combine the outputs.

    ``accumulator`` may be one AccumulationType (or Accumulator) or a tree of
    them matching the structure of what ``fun`` returns.  With
    ``num_real_microbatches`` only that many microbatches are run (the rest of
    the batch is taken to be padding).
    """
    if microbatch_size is None: return fun
    sig = inspect.signature(fun)
    if isinstance(argnums, int): argnums = (argnums,)
    if isinstance(argnames, str): argnames = (argnames,)
    if isinstance(in_axes, int): in_axes = (in_axes,) * (len(argnums) + len(argnames))
    argnums, argnames, in_axes = _resolve_batch_args(sig, argnums, argnames, in_axes)

    def microbatched_fun(*args, **kwargs):
        args, kwargs = _normalize_call(sig, args, kwargs)
        batch_args = [args[i] for i in argnums] + [kwargs[i] for i in argnames]
        sizes = [_arr(x).shape[ax] for ax, sub in zip(in_axes, batch_args) for x in T.tree_leaves(sub)]
        if len(set(sizes)) > 1: raise ValueError('Batch Arguments must have equal-size batch axes, found %s.' % (sizes,))
        batch_size = sizes[0]
        if batch_size % microbatch_size != 0:
            raise ValueError('batch_size=%r must be divisible by microbatch_size=%r.' % (batch_size, microbatch_size))
        new_args, new_kwargs = list(args), dict(kwargs)
        for i, ax in zip(argnums, in_axes): new_args[i] = reshape_batch_axis(args[i], microbatch_size, ax)
        for name, ax in zip(argnames, in_axes[len(argnums):]): new_kwargs[name] = reshape_batch_axis(kwargs[name], microbatch_size, ax)
        num_microbatches = batch_size // microbatch_size
        acc = _canonicalize(accumulator, num_microbatches)

        def f(index):
            a, k = list(new_args), dict(new_kwargs)
            for i, ax in zip(argnums, in_axes): a[i] = _take(a[i], index, ax)
            for name, ax in zip(argnames, in_axes[len(argnums):]): k[name] = _take(k[name], index, ax)
            return fun(*a, **k)

        bound = num_microbatches if num_real_microbatches is None else int(num_real_microbatches)
        first = f(0)
        carry = acc.init(first)
        if num_microbatches == 0: return acc.finalize(carry)
        for index in range(bound):
            carry = acc.update(carry, first if index == 0 else f(index), index)
        return acc.finalize(carry)
    return microbatched_fun


def _loop_vmap(fun, in_axes=0, out_axes=0):
    """Call ``fun`` once per example and stack what it returns: the stand-in for ``jax.vmap``"""
    def mapped(*args, **kwargs):
        axes = (in_axes,) * len(args) if isinstance(in_axes, int) else tuple(in_axes) + (None,) * (len(args) - len(in_axes))
        sizes = [_arr(x).shape[ax] for a, ax in zip(args, axes) if ax is not None for x in T.tree_leaves(a)]
        sizes += [_arr(x).shape[0] for v in kwargs.values() for x in T.tree_leaves(v)]
        if not sizes: raise ValueError('vmap must have at least one non-None value in in_axes')
        if len(set(sizes)) > 1: raise ValueError('vmap got inconsistent sizes for array axes to be mapped: %s' % (sizes,))
        outs = []
        for k in range(sizes[0]):
            a = [arg if ax is None else _take(arg, k, ax) for arg, ax in zip(args, axes)]
            outs.append(fun(*a, **{name: _take(v, k, 0) for name, v in kwargs.items()}))
        if not outs: raise ValueError('cannot map a function over an empty batch')
        return tm(lambda *xs: np.stack([_arr(x) for x in xs]), outs[0], *outs[1:])
    return mapped


def micro_vmap(fun, in_axes=0, out_axes=0, *, microbatch_size=None, vmap_fn=_loop_vmap, accumulator=AccumulationType.CONCAT,
               num_real_microbatches=None):
    """Apply ``fun`` to every example of a batch, a microbatch at a time, and combine the per-example outputs"""
    if out_axes != 0: raise NotImplementedError('out_axis != 0 is not currently supported')
    if isinstance(in_axes, int): in_axes = (in_axes,)

    def vmap_reduce_fn(*args, kwargs):
        output = vmap_fn(fun, in_axes, out_axes)(*args, **kwargs)
        size = T.tree_leaves(output)[0].shape[0]
        return _canonicalize(accumulator, size).aggregate(output)

    micro_vmap_fn = microbatch(vmap_reduce_fn, argnums=tuple(i for i, ax in enumerate(in_axes) if ax is not None), argnames='kwargs',
                               microbatch_size=microbatch_size, accumulator=accumulator,
                               in_axes=tuple(ax for ax in in_axes if ax is not None) + (0,), num_real_microbatches=num_real_microbatches)
    sig = inspect.signature(fun)

    def wrapped_fn(*args, **kwargs):
        args, kwargs = _normalize_call(sig, args, kwargs)
        return micro_vmap_fn(*args, kwargs=kwargs)
    return wrapped_fn


def _value_and_grad(fun, argnums):
    """(value, aux), grads of ``fun`` for the arguments in ``argnums``, by vectorphile autograd or the function's own rule"""
    own = getattr(fun, 'value_and_grad', None)
    single = isinstance(argnums, int)
    nums = (argnums,) if single else tuple(argnums)

    def vg(*args, **kwargs):
        if own is not None: return own(*args, **kwargs)
        args = list(args)
        tensors, defs = [], []
        for i in nums:
            leaves, treedef = T.tree_flatten(args[i])
            ts = [Tensor(_arr(x), requires_grad=True) for x in leaves]
            tensors.append(ts); defs.append(treedef); args[i] = treedef.unflatten(ts)
        value, aux = fun(*args, **kwargs)
        if not isinstance(value, Tensor):
            raise TypeError('The gradient of the function is needed, but it returned %s and not a vectorphile Tensor. Write it with '
                            'Tensor operations, or give it a `value_and_grad` attribute.' % (type(value).__name__,))
        value.backward()
        grads = [d.unflatten([t.grad._data if t.grad is not None else np.zeros_like(t._data) for t in ts]) for ts, d in zip(tensors, defs)]
        aux = tm(lambda x: x._data if isinstance(x, Tensor) else x, aux)
        return (np.asarray(value._data).reshape(()), aux), (grads[0] if single else tuple(grads))
    return vg


def micro_grad(fun, has_aux=False, argnums=0, *, batch_argnums=1, keep_batch_dim=True, microbatch_size=None,
               accumulator=AccumulationType.SUM, transform_fn=lambda x: x, metrics_fn=lambda x: None, num_real_microbatches=None):
    """Per-example gradients of ``fun``, passed through ``transform_fn`` (for example clipping) and combined over the batch.

    Returns a function giving ``(combined, Aux(values, metrics, aux))`` where the
    three fields of ``Aux`` are per example.  ``fun`` must return a vectorphile
    Tensor (or carry a ``value_and_grad`` attribute).  With ``keep_batch_dim``
    each example reaches ``fun`` as a batch of one.
    """
    if isinstance(batch_argnums, int): batch_argnums = (batch_argnums,)
    original_sig = inspect.signature(fun)
    inner = fun if has_aux else (lambda *args, **kwargs: (fun(*args, **kwargs), None))
    if getattr(fun, 'value_and_grad', None) is not None: inner.value_and_grad = fun.value_and_grad
    vg = _value_and_grad(inner, argnums)

    def grad_fn(*args, **kwargs):
        value_and_aux, grad = vg(*args, **kwargs)
        return transform_fn(grad), IndividualOutputs(values=value_and_aux[0], metrics=metrics_fn(grad), aux=value_and_aux[1])

    in_axes = [None] * (max(batch_argnums) + 1)
    for i in batch_argnums: in_axes[i] = 0
    micro_fun = micro_vmap(grad_fn, in_axes=in_axes, accumulator=(accumulator, AccumulationType.CONCAT), microbatch_size=microbatch_size,
                           num_real_microbatches=num_real_microbatches)
    if keep_batch_dim:
        plain = micro_fun

        def micro_fun(*args, **kwargs):
            args = list(args)
            for i in batch_argnums: args[i] = tm(lambda x: np.expand_dims(_arr(x), 1), args[i])
            return plain(*args, **kwargs)

    def final_fn(*args, **kwargs):
        args, kwargs = _normalize_call(original_sig, args, kwargs)
        return micro_fun(*args, **kwargs)
    return final_fn
