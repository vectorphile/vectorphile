"""Second-order information about a loss: Hessian-vector products and diagonals, by exact automatic differentiation"""
from __future__ import annotations

from vectorphile import numpy as np
from vectorphile.core.tensor import Tensor

from . import _tree as T

__all__ = ['fisher_diag', 'hessian_diag', 'hvp']


def _ravel(tree):
    leaves = [np.asarray(x) for x in T.tree_leaves(tree)]
    return np.concatenate([np.reshape(x, (-1,)) for x in leaves]) if leaves else np.zeros((0,))


def _unravel_like(tree, flat):
    leaves, treedef = T.tree_flatten(tree)
    out, at = [], 0
    for x in leaves:
        x = np.asarray(x)
        out.append(np.reshape(flat[at:at + x.size], x.shape)); at += x.size
    return treedef.unflatten(out)


def _tensors(params):
    leaves, treedef = T.tree_flatten(params)
    tensors = [Tensor(np.asarray(x), requires_grad=True) for x in leaves]
    return tensors, treedef.unflatten(tensors), treedef


def _scalar_out(out, what):
    if not isinstance(out, Tensor):
        raise TypeError('`%s` must be written with vectorphile Tensor operations so that it can be differentiated; it returned %s'
                        % (what, type(out).__name__))
    return out


def hvp(loss, v, params, inputs, targets):
    """The Hessian of ``loss(params, inputs, targets)`` times the flat vector ``v``, with the structure of ``params``"""
    tensors, tree, treedef = _tensors(params)
    out = _scalar_out(loss(tree, inputs, targets), 'loss')
    out.backward(create_graph=True)
    vs = T.tree_leaves(_unravel_like(params, np.asarray(v)))
    dot = None
    for t, vi in zip(tensors, vs):
        if t.grad is None: continue
        term = (t.grad * Tensor(np.asarray(vi))).sum()
        dot = term if dot is None else dot + term
    firsts = [t.grad for t in tensors]
    for t in tensors: t.grad = None
    if dot is not None and getattr(dot, 'requires_grad', False): dot.backward()
    del firsts
    return treedef.unflatten([t.grad._data if t.grad is not None else np.zeros_like(t._data) for t in tensors])


def hessian_diag(loss, params, inputs, targets):
    """The diagonal of the Hessian, as one flat vector (one Hessian-vector product per parameter)"""
    n = int(_ravel(params).size)
    out = np.zeros((n,))
    for i in range(n):
        e = np.zeros((n,)); e[i] = 1.0
        out[i] = float(np.vdot(e, _ravel(hvp(loss, e, params, inputs, targets))))
    return out


def fisher_diag(negative_log_likelihood, params, inputs, targets):
    """The diagonal of the empirical Fisher matrix: the squared gradient, as one flat vector"""
    tensors, tree, treedef = _tensors(params)
    _scalar_out(negative_log_likelihood(tree, inputs, targets), 'negative_log_likelihood').backward()
    grads = treedef.unflatten([t.grad._data if t.grad is not None else np.zeros_like(t._data) for t in tensors])
    return np.square(_ravel(grads))
