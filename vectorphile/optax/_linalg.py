"""Small linear-algebra helpers Optax keeps at its top level"""
from __future__ import annotations

from vectorphile import numpy as np

from . import _tree as T


def _normalize_tree(x):
    return T.tree_scale(1.0 / T.tree_norm(x), x)


def power_iteration(matrix, *, v0=None, num_iters=100, error_tolerance=1e-06, precision=None, key=None):
    """The largest eigenvalue of a matrix (or of a matrix-vector product function) and its eigenvector"""
    if callable(matrix):
        mvp = matrix
        if v0 is None: raise ValueError('v0 must be provided when `matrix` is a callable.')
    else:
        matrix = np.asarray(matrix)
        mvp = lambda v: np.matmul(matrix, v)       # noqa: E731
        if v0 is None:
            v0 = T.uniform(key if key is not None else 0, shape=matrix.shape[-1:], dtype=matrix.dtype, minval=-1.0, maxval=1.0)
    eigvec = _normalize_tree(v0)
    z = mvp(eigvec)
    eig, it = 0.0, 0
    while it < num_iters:
        residual_norm = T.tree_norm(T.tree_sub(z, T.tree_scale(eig, eigvec)))
        if eig != 0 and abs(residual_norm / eig) < error_tolerance: break
        eigvec = _normalize_tree(z)
        z = mvp(eigvec)
        eig = T.tree_vdot(eigvec, z)
        it += 1
    return eig, _normalize_tree(z)


def matrix_inverse_pth_root(matrix, p, num_iters=100, ridge_epsilon=1e-06, error_tolerance=1e-06, precision=None):
    """``matrix ** (-1/p)`` for a symmetric positive semi-definite matrix, by the coupled Newton iteration"""
    matrix = np.asarray(matrix)
    n = matrix.shape[0]
    alpha = -1.0 / p
    identity = np.eye(n, dtype=matrix.dtype)
    max_ev, _ = power_iteration(matrix=matrix, num_iters=100, error_tolerance=1e-06)
    ridge = ridge_epsilon * max(float(max_ev), 1e-16)

    def mat_power(m, power):
        for _ in range(int(round(np.log2(power)))): m = np.matmul(m, m)
        return m

    if n == 1:
        return (matrix + ridge) ** alpha, 0
    damped = matrix + ridge * identity
    z = (1 + p) / (2 * float(np.linalg.norm(damped)))
    mat_m = damped * z
    error = float(np.max(np.abs(mat_m - identity)))
    mat_h = identity * z ** (1.0 / p)
    old_mat_h, run_step, i = mat_h, True, 0
    while i < num_iters and error > error_tolerance and run_step:
        mat_m_i = (1 - alpha) * identity + alpha * mat_m
        new_mat_m = np.matmul(mat_power(mat_m_i, p), mat_m)
        new_mat_h = np.matmul(mat_h, mat_m_i)
        new_error = float(np.max(np.abs(new_mat_m - identity)))
        run_step = new_error < error * 1.2
        i, mat_m, old_mat_h, mat_h, error = i + 1, new_mat_m, mat_h, new_mat_h, new_error
    error = float(np.max(np.abs(mat_m - identity)))
    return (mat_h if run_step else old_mat_h), error


def nnls(A, b, iters, unroll=1, L=None):
    """Non-negative least squares: minimize ``|A x - b|`` with ``x >= 0``, by accelerated projected gradient"""
    A = np.asarray(A); b = np.asarray(b)
    assert A.ndim == 2
    assert b.ndim in (1, 2)
    assert b.shape[0] == A.shape[0]
    Q = np.matmul(A.T, A)
    q = np.matmul(A.T, b)
    if L is None:
        fro = float(np.sqrt(np.sum(Q * Q)))
        one = float(np.max(np.sum(np.abs(Q), axis=0))) if Q.size else 0.0
        L = min(fro, one)
    if L == 0: L = 1
    x = np.zeros(A.shape[-1:] + b.shape[1:], dtype=b.dtype)
    pvec, c = x, 0.0
    for _ in range(int(iters)):
        cn = (1 + (1 + 4 * c ** 2) ** 0.5) / 2
        s = (c - 1) / cn
        xn = np.maximum(pvec - (np.matmul(Q, pvec) - q) / L, 0)
        pvec = xn + s * (xn - x)
        x, c = xn, cn
    return x


def scale_gradient(inputs, scale):
    """Leave the values as they are and multiply the gradient flowing back through them by ``scale``"""
    from vectorphile.core.tensor import Tensor
    if scale == 1.0: return inputs

    def one(x):
        if not isinstance(x, Tensor): return x
        stopped = x.detach()
        if scale == 0.0: return stopped
        return x * scale + stopped * (1.0 - scale)
    return T.tree_map(one, inputs, is_leaf=lambda x: isinstance(x, Tensor))
