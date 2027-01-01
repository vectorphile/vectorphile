"""Projections: the nearest point of a set to a given tree of arrays"""
from __future__ import annotations

from vectorphile import numpy as np

from . import _tree as T

__all__ = ['projection_box', 'projection_halfspace', 'projection_hypercube', 'projection_hyperplane', 'projection_l1_ball',
           'projection_l1_sphere', 'projection_l2_ball', 'projection_l2_sphere', 'projection_linf_ball', 'projection_non_negative',
           'projection_simplex', 'projection_vector']

tm = T.tree_map


def projection_non_negative(tree):
    return tm(lambda x: np.maximum(x, 0), tree)


def _bound(b, tree):
    """A bound given as one number for the whole tree, or as a tree of its own"""
    if isinstance(b, (int, float)) or (hasattr(b, 'shape') and T._kind(tree) != 0):
        return tm(lambda x: b, tree)
    return b


def projection_box(tree, lower, upper):
    return tm(lambda x, lo, hi: np.clip(x, lo, hi), tree, _bound(lower, tree), _bound(upper, tree))


def projection_hypercube(tree, scale=1):
    return projection_box(tree, lower=0, upper=scale)


def _projection_unit_simplex(values):
    values = np.asarray(values)
    n = values.shape[0]
    u = np.sort(values)[::-1]
    cumsum_u = np.cumsum(u)
    ind = np.arange(n) + 1
    cond = 1 / ind + (u - cumsum_u / ind) > 0
    idx = int(np.count_nonzero(cond))
    return np.maximum(1 / idx + (values - cumsum_u[idx - 1] / idx), 0)


def _ravel(tree):
    leaves, treedef = T.tree_flatten(tree)
    leaves = [np.asarray(x) for x in leaves]
    flat = np.concatenate([np.reshape(x, (-1,)) for x in leaves]) if leaves else np.zeros((0,))

    def unravel(v):
        out, at = [], 0
        for x in leaves:
            out.append(np.reshape(v[at:at + x.size], x.shape).astype(x.dtype)); at += x.size
        return treedef.unflatten(out)
    return flat, unravel


def projection_simplex(tree, scale=1):
    values, unravel = _ravel(tree)
    s = T.scalar(scale)
    return unravel(s * _projection_unit_simplex(values / s))


def projection_l1_sphere(tree, scale=1):
    tree_abs = tm(np.abs, tree)
    tree_sign = tm(np.sign, tree)
    return T.tree_mul(tree_sign, projection_simplex(tree_abs, scale))


def projection_l1_ball(tree, scale=1):
    if T.tree_norm(tree, ord=1) <= scale: return tm(lambda x: x, tree)
    return projection_l1_sphere(tree, scale)


def projection_l2_sphere(tree, scale=1):
    return T.tree_scale(scale / T.tree_norm(tree), tree)


def projection_l2_ball(tree, scale=1):
    squared_norm = T.tree_norm(tree, squared=True)
    return T.tree_scale(scale / max(squared_norm, scale ** 2) ** 0.5, tree)


def projection_linf_ball(tree, scale=1):
    return projection_box(tree, lower=T.tree_full_like(tree, -scale), upper=T.tree_full_like(tree, scale))


def projection_vector(x, a):
    return T.tree_scale(T.tree_vdot(x, a) / T.tree_vdot(a, a), a)


def projection_hyperplane(x, a, b):
    return T.tree_add_scale(x, (b - T.tree_vdot(x, a)) / T.tree_vdot(a, a), a)


def projection_halfspace(x, a, b):
    return T.tree_add_scale(x, min((b - T.tree_vdot(x, a)) / T.tree_vdot(a, a), 0), a)
