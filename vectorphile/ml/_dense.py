"""Small dense linear algebra on flat row-major double buffers, backed by vectorphile's native kernels.

A matrix here is (buf, rows, cols) with buf an array('d') (or bytes) of rows*cols values. These helpers keep the
estimators free of numpy: products, SVD and symmetric eigendecomposition, SPD solves and least squares.
"""
import array as _array
import math

from vectorphile._core import _vp_kern as _K
from vectorphile._core._load import C as _C


def d(b):
    """bytes / array / list -> array('d')"""
    if isinstance(b, _array.array):
        return b
    a = _array.array('d')
    if isinstance(b, (bytes, bytearray, memoryview)):
        a.frombytes(b)
    else:
        a.extend(float(v) for v in b)
    return a


def zeros(n):
    return _array.array('d', bytes(8 * n))


def gemm(A, m, k, B, n, ta=False, tb=False):
    """op(A) (m x k) @ op(B) (k x n)"""
    if n == 1 and not tb:                       # matrix-vector products without the transpose copy
        return d(_K.tmatvec(A, k, m, B) if ta else _K.matvec(A, m, k, B))
    return d(_K.gemm(A, m, k, B, n, int(ta), int(tb)))


def augment(A, m, n, c=1.0):
    """[A | c]"""
    return d(_K.augment(A, m, n, float(c)))


def T(A, m, n):
    return d(_K.transpose(A, m, n, None))


def rows(buf, m, n):
    return [list(buf[i * n:(i + 1) * n]) for i in range(m)]


def svd(A, m, n):
    """Thin SVD: (U m x k, S k, Vt k x n) with k = min(m, n), values descending."""
    k = min(m, n)
    if m >= n:                       # tall: rows of w are the columns of A (n vectors of length m)
        w = T(A, m, n); v, s = zeros(k * k), zeros(k)
        if not _C.linalg(6, w, v, s, 1, m, k, 1)[0]:
            raise ValueError('SVD did not converge (does the matrix hold inf or nan?)')
        return T(w, k, m), s, v      # U = w^T, Vt = v
    w = _array.array('d', A); v, s = zeros(k * k), zeros(k)
    if not _C.linalg(6, w, v, s, 1, n, k, 1)[0]:
        raise ValueError('SVD did not converge (does the matrix hold inf or nan?)')
    return T(v, k, k), s, w          # A = v^T S w for wide: U = v^T, Vt = w


def eigh(A, n):
    """(values ascending, vectors as rows) of the symmetric n x n matrix A"""
    z = _array.array('d', A); w = zeros(n)
    if n and not _C.linalg(5, z, w, None, 1, 0, n, 0)[0]:
        raise ValueError('eigh did not converge (does the matrix hold inf or nan?)')
    return w, z


def cholesky(A, n):
    return d(_K.cholesky(A, n))


def cho_solve(L, n, B, m):
    """X with (L L^T) X = B, B n x m"""
    return d(_K.trsolve(L, n, _K.trsolve(L, n, B, m, 0), m, 1))


def solve_spd(A, n, B, m, jitter=0.0):
    """(A + jitter I)^-1 B for symmetric positive (semi)definite A, falling back to an eigen pseudo-inverse."""
    if jitter:
        A = d(_K.ewise(A, None, n, 3, float(jitter)))
    try:
        L = _K.cholesky(A, n)
        return d(_K.trsolve(L, n, _K.trsolve(L, n, B, m, 0), m, 1))
    except ValueError:
        return pinv_sym_apply(A, n, B, m)


def pinv_sym_apply(A, n, B, m, rcond=1e-12):
    w, V = eigh(A, n)
    top = max((abs(x) for x in w), default=0.0)
    inv = _array.array('d', [(1.0 / x if abs(x) > rcond * top else 0.0) for x in w])
    VB = gemm(V, n, n, B, m)                                  # V rows are eigenvectors: V B
    VB = d(_K.rowscale(VB, n, m, inv))
    return gemm(V, n, n, VB, m, ta=True)


def lstsq(A, m, n, b, k=1, rcond=None):
    """Minimum-norm least squares solution of A X = b (b m x k) by SVD."""
    U, S, Vt = svd(A, m, n); r = min(m, n)
    tol = (rcond if rcond is not None else max(m, n) * 2.220446049250313e-16) * (S[0] if r else 0.0)
    inv = _array.array('d', [(1.0 / s if s > tol else 0.0) for s in S])
    Ub = gemm(U, r, m, b, k, ta=True)                         # U^T b
    Ub = d(_K.rowscale(Ub, r, k, inv))
    return gemm(Vt, n, r, Ub, k, ta=True)                     # V (S^-1 U^T b)


def col_means(A, m, n, w=None):
    if w is None:
        ones = _array.array('d', [1.0 / m] * m) if m else _array.array('d')
    else:
        sw = sum(w) or 1.0
        ones = _array.array('d', [x / sw for x in w])
    return gemm(ones, 1, m, A, n)


def center(A, m, n, mu):
    """A - 1 mu^T"""
    return d(_K.ewise(A, _array.array('d', mu) * m, m * n, 6, 1.0))


def softmax_rows(Z, m, n, log=False):
    return rows(d(_K.softmax(Z, m, n, int(log))), m, n)


def argmax_rows(Z, m, n):
    a = _array.array('i'); a.frombytes(_K.argmax_rows(Z, m, n)); return a


def take(A, m, n, idx):
    """rows idx (array('i') or list) of the m x n matrix A"""
    if not isinstance(idx, _array.array) or idx.typecode != 'i':
        idx = _array.array('i', idx)
    return d(_K.take(A, m, n, idx))


def logsumexp(r):
    mx = max(r)
    if mx == -math.inf:
        return mx
    return mx + math.log(sum(math.exp(v - mx) for v in r))
