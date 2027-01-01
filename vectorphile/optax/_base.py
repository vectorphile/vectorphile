"""The two-function shape every optimizer has: ``init(params)`` and ``update(updates, state, params)``"""
from __future__ import annotations

from typing import Any, Callable, NamedTuple

from . import _tree as T

NO_PARAMS_MSG = ('You are using a transformation that requires the current value of parameters, '
                 'but you are not passing `params` when calling `update`.')


class TransformInitFn:
    """The type of ``init``: parameters in, optimizer state out"""

    def __call__(self, params): raise NotImplementedError


class TransformUpdateFn:
    """The type of ``update``: (updates, state, params) in, (new updates, new state) out"""

    def __call__(self, updates, state, params=None): raise NotImplementedError


class TransformUpdateExtraArgsFn:
    """An ``update`` that also takes extra keyword arguments, such as the loss value"""

    def __call__(self, updates, state, params=None, **extra_args): raise NotImplementedError


class GradientTransformation(NamedTuple):
    init: Callable
    update: Callable


class GradientTransformationExtraArgs(GradientTransformation):
    """A transformation whose ``update`` accepts extra keyword arguments"""
    __slots__ = ()


class EmptyState(NamedTuple):
    """The state of a transformation that remembers nothing"""


def init_empty_state(params):
    return EmptyState()


def identity():
    def update_fn(updates, state, params=None):
        return updates, state
    return GradientTransformation(init_empty_state, update_fn)


def set_to_zero():
    def update_fn(updates, state, params=None):
        return T.tree_zeros_like(updates), state
    return GradientTransformation(init_empty_state, update_fn)


def stateless(f):
    def update_fn(updates, state, params=None):
        return f(updates, params), EmptyState()
    return GradientTransformation(init_empty_state, update_fn)


def stateless_with_tree_map(f):
    def update_fn(updates, state, params=None):
        if params is not None:
            return T.tree_map(f, updates, params), EmptyState()
        return T.tree_map(lambda u: f(u, None), updates), EmptyState()
    return GradientTransformation(init_empty_state, update_fn)


def with_extra_args_support(tx):
    if isinstance(tx, GradientTransformationExtraArgs):
        return tx

    def update(updates, state, params=None, **extra_args):
        return tx.update(updates, state, params)
    return GradientTransformationExtraArgs(tx.init, update)


Schedule = Callable[[Any], Any]
