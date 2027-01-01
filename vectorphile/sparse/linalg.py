"""Linear algebra with sparse matrices and with operators that are only known by their products (scipy.sparse.linalg's API)

Direct solvers use a native LU with partial pivoting and a minimum degree column order; eigenvalues come from thick-restarted Krylov methods."""
from __future__ import annotations
import math
import warnings

import vectorphile.numpy as np
from vectorphile._core import _vp_spm as _S
from vectorphile.scipy._base import _in
from vectorphile.sparse._base import (SparseEfficiencyWarning, _CLASSES, _b, _cplx, _f64, _i64, _isnum, _order, _spread, _unz, _zbuf, csc_array, csr_array, issparse, sparray)
from vectorphile.sparse._build import diags_array, eye_array

EPS = 2.220446049250313e-16


class MatrixRankWarning(UserWarning):
    """The matrix is singular"""
class ArpackError(RuntimeError):
    """An eigenvalue iteration failed"""
    def __init__(self, info, infodict=None): RuntimeError.__init__(self, f'ARPACK error {info}' if isinstance(info, int) else info)
class ArpackNoConvergence(ArpackError):
    """Not all eigenvalues converged; those that did are in eigenvalues and eigenvectors"""
    def __init__(self, msg, eigenvalues, eigenvectors): ArpackError.__init__(self, msg); self.eigenvalues, self.eigenvectors = eigenvalues, eigenvectors


def _la(): from vectorphile.scipy import linalg; return linalg
def _arr(x): return np.asarray(_in(x))
def _fl(x): a = _arr(x); return a if a.dtype.kind in 'fc' and a.dtype not in ('float32', 'complex64') else a.astype('complex128' if a.dtype.kind == 'c' else 'float64')
def _nrm(x):
    if x.dtype.kind == 'f' and x.ndim == 1: s = _dot(x, x); return math.sqrt(s) if 1e-290 < s < 1e290 else _long(x)
    return _long(x)
def _long(x): return float(np.sqrt(np.sum(np.abs(x) ** 2)))
def _dot(a, b): r = np.dot(np.conj(a) if a.dtype.kind == 'c' else a, b); return r.item() if hasattr(r, 'item') else r
def _H(X): return np.conj(X.T) if _cplx(X) else X.T
def _square(A):
    if A.ndim != 2 or A.shape[0] != A.shape[1]: raise ValueError(f'matrix must be square (has shape {tuple(A.shape)})')
def _csc(A, name):
    if not issparse(A) or A.format not in ('csc', 'csr'): warnings.warn(f'{name} requires CSC or CSR matrix format', SparseEfficiencyWarning, 3)
    A = A if issparse(A) else csc_array(_arr(A)); return A.astype('complex128' if A.dtype.kind == 'c' else 'float64', copy=False).tocsc()._canon()


# ---------------------------------------------------------------- operators
class LinearOperator:
    """A matrix known by what it does: matvec, and optionally rmatvec, matmat and rmatmat"""
    ndim = 2
    __array_ufunc__ = None
    __array_priority__ = 2e5
    def __new__(cls, *a, **k): return object.__new__(_Custom if cls is LinearOperator else cls)
    def __init__(self, dtype, shape):
        self.dtype = None if dtype is None else np.dtype(dtype); self.shape = tuple(int(s) for s in shape)
        if len(self.shape) != 2: raise ValueError(f'invalid shape {shape!r} (must be 2-d)')
    def _init_dtype(self):
        if self.dtype is None: self.dtype = np.asarray(self.matvec(np.zeros(self.shape[-1]) + 0.5)).dtype
    def _matvec(self, x): return self.matmat(x.reshape(-1, 1))
    def _matmat(self, X): return np.stack([_arr(self.matvec(X[:, i])).reshape(-1) for i in range(X.shape[1])], axis=1)
    def _rmatvec(self, x):
        if type(self)._adjoint is LinearOperator._adjoint: raise NotImplementedError('rmatvec is not defined')
        return self.H.matvec(x)
    def _rmatmat(self, X): return np.stack([_arr(self.rmatvec(X[:, i])).reshape(-1) for i in range(X.shape[1])], axis=1) if type(self)._adjoint is LinearOperator._adjoint else self.H.matmat(X)
    def _vec(self, x, f, n, m):
        x = _arr(x)
        if tuple(x.shape) not in ((n,), (n, 1)): raise ValueError('dimension mismatch')
        return _arr(f(x)).reshape((m,) if x.ndim == 1 else (m, 1))
    def _mat(self, X, f, n):
        X = X if issparse(X) else _arr(X)
        if X.ndim != 2: raise ValueError(f'expected 2-d ndarray or matrix, not {X.ndim}-d')
        if X.shape[0] != n: raise ValueError(f'dimension mismatch: {self.shape}, {X.shape}')
        return f(X)
    def matvec(self, x): return self._vec(x, self._matvec, self.shape[1], self.shape[0])
    def rmatvec(self, x): return self._vec(x, self._rmatvec, self.shape[0], self.shape[1])
    def matmat(self, X): return self._mat(X, self._matmat, self.shape[1])
    def rmatmat(self, X): return self._mat(X, self._rmatmat, self.shape[0])
    def __call__(self, x): return self * x
    def __mul__(self, x): return self.dot(x)
    def __truediv__(self, k): return _Scaled(self, 1.0 / k)
    def dot(self, x):
        x = _in(x) if not isinstance(x, LinearOperator) else x
        if isinstance(x, LinearOperator): return _Product(self, x)
        if _isnum(x): return _Scaled(self, x)
        x = x if issparse(x) else np.asarray(x)
        if x.ndim == 1 or x.ndim == 2 and x.shape[1] == 1 and not issparse(x): return self.matvec(x)
        if x.ndim == 2: return self.matmat(x)
        raise ValueError(f'expected 1-d or 2-d array or matrix, got {x!r}')
    def __matmul__(self, x):
        if _isnum(x): raise ValueError("Scalar operands are not allowed, use '*' instead")
        return self.dot(x)
    def __rmul__(self, x): return _Scaled(self, x) if _isnum(x) else self._rdot(x)
    def __rmatmul__(self, x):
        if _isnum(x): raise ValueError("Scalar operands are not allowed, use '*' instead")
        return self._rdot(x)
    def _rdot(self, x):
        if isinstance(x, LinearOperator): return _Product(x, self)
        x = _arr(x); r = self.rmatvec(np.conj(x)) if x.ndim == 1 else self.rmatmat(np.conj(x.T)).T; return np.conj(r)
    def __pow__(self, p):
        if not isinstance(p, int) or p < 0: return NotImplemented
        r = IdentityOperator(self.shape, self.dtype)
        for _ in range(p): r = _Product(r, self)
        return r
    def __add__(self, o): return _Sum(self, o) if isinstance(o, LinearOperator) else NotImplemented
    def __neg__(self): return _Scaled(self, -1)
    def __sub__(self, o): return self + (-o)
    def __repr__(self): return f'<{self.shape[0]}x{self.shape[1]} {type(self).__name__} with {"unspecified dtype" if self.dtype is None else f"dtype={self.dtype}"}>'
    def _adjoint(self): return _Adjoint(self)
    def _transpose(self): return _Transposed(self)
    def adjoint(self): return self._adjoint()
    def transpose(self): return self._transpose()
    H = property(adjoint)
    T = property(transpose)
class _Custom(LinearOperator):
    def __init__(self, shape, matvec, rmatvec=None, matmat=None, dtype=None, rmatmat=None): super().__init__(dtype, shape); self.args = (); self._f = matvec, rmatvec, matmat, rmatmat; self._init_dtype()
    def _matvec(self, x): return self._f[0](x)
    def _matmat(self, X): return self._f[2](X) if self._f[2] else super()._matmat(X)
    def _rmatvec(self, x):
        if self._f[1] is None: raise NotImplementedError('rmatvec is not defined')
        return self._f[1](x)
    def _rmatmat(self, X): return self._f[3](X) if self._f[3] else super()._rmatmat(X)
class _Adjoint(LinearOperator):
    def __init__(self, A): super().__init__(A.dtype, A.shape[::-1]); self.A = A; self.args = (A,)
    def _matvec(self, x): return self.A.rmatvec(x)
    def _rmatvec(self, x): return self.A.matvec(x)
    def _matmat(self, X): return self.A.rmatmat(X)
    def _rmatmat(self, X): return self.A.matmat(X)
    def _adjoint(self): return self.A
class _Transposed(LinearOperator):
    def __init__(self, A): super().__init__(A.dtype, A.shape[::-1]); self.A = A; self.args = (A,)
    def _matvec(self, x): return np.conj(self.A.rmatvec(np.conj(x)))
    def _rmatvec(self, x): return np.conj(self.A.matvec(np.conj(x)))
    def _matmat(self, X): return np.conj(self.A.rmatmat(np.conj(X)))
    def _rmatmat(self, X): return np.conj(self.A.matmat(np.conj(X)))
def _optype(*a): return np.result_type(*[x.dtype if hasattr(x, 'dtype') else np.asarray([x]).dtype for x in a if x is not None])
class _Sum(LinearOperator):
    def __init__(self, A, B):
        if A.shape != B.shape: raise ValueError(f'cannot add {A!r} and {B!r}: shape mismatch')
        super().__init__(_optype(A, B), A.shape); self.args = (A, B)
    def _matvec(self, x): return self.args[0].matvec(x) + self.args[1].matvec(x)
    def _rmatvec(self, x): return self.args[0].rmatvec(x) + self.args[1].rmatvec(x)
    def _matmat(self, x): return self.args[0].matmat(x) + self.args[1].matmat(x)
    def _rmatmat(self, x): return self.args[0].rmatmat(x) + self.args[1].rmatmat(x)
class _Product(LinearOperator):
    def __init__(self, A, B):
        if A.shape[1] != B.shape[0]: raise ValueError(f'cannot multiply {A!r} and {B!r}: shape mismatch')
        super().__init__(_optype(A, B), (A.shape[0], B.shape[1])); self.args = (A, B)
    def _matvec(self, x): return self.args[0].matvec(self.args[1].matvec(x))
    def _rmatvec(self, x): return self.args[1].rmatvec(self.args[0].rmatvec(x))
    def _matmat(self, x): return self.args[0].matmat(self.args[1].matmat(x))
    def _rmatmat(self, x): return self.args[1].rmatmat(self.args[0].rmatmat(x))
class _Scaled(LinearOperator):
    def __init__(self, A, k): super().__init__(_optype(A, k), A.shape); self.args = (A, k)
    def _matvec(self, x): return self.args[1] * self.args[0].matvec(x)
    def _matmat(self, x): return self.args[1] * self.args[0].matmat(x)
    def _c(self): k = self.args[1]; return k.conjugate() if hasattr(k, 'conjugate') else k
    def _rmatvec(self, x): return self._c() * self.args[0].rmatvec(x)
    def _rmatmat(self, x): return self._c() * self.args[0].rmatmat(x)
class MatrixLinearOperator(LinearOperator):
    def __init__(self, A): super().__init__(A.dtype, A.shape); self.A = A; self.args = (A,); self._t = None
    def _matmat(self, X): return self.A.dot(X)
    def _matvec(self, x): return self.A.dot(x)
    def _r(self):
        if self._t is None: self._t = self.A.T.conj() if not issparse(self.A) else self.A.T.conj().tocsr()
        return self._t
    def _rmatvec(self, x): return self._r().dot(x)
    def _rmatmat(self, x): return self._r().dot(x)
class IdentityOperator(LinearOperator):
    def __init__(self, shape, dtype=None): super().__init__(dtype, shape)
    def _matvec(self, x): return x
    _rmatvec = _matmat = _rmatmat = _matvec
    def _adjoint(self): return self
def aslinearoperator(A):
    """A as a LinearOperator: a matrix, a sparse one, or anything with a shape and matvec"""
    if isinstance(A, LinearOperator): return A
    A = _in(A)
    if issparse(A): return MatrixLinearOperator(A if A.format in ('csr', 'csc') else A.tocsr())
    if hasattr(A, 'matvec') and hasattr(A, 'shape'): return _Custom(A.shape, A.matvec, rmatvec=getattr(A, 'rmatvec', None), rmatmat=getattr(A, 'rmatmat', None), dtype=getattr(A, 'dtype', None))
    if isinstance(A, (list, tuple)) or hasattr(A, 'ndim'): a = np.atleast_2d(np.asarray(A)); return MatrixLinearOperator(a)
    raise TypeError('type not understood')


class LaplacianNd(LinearOperator):
    """The Laplacian on a grid of any dimension, with its eigenvalues and eigenvectors known in closed form"""
    def __init__(self, grid_shape, *, boundary_conditions='neumann', dtype=np.int8):
        if boundary_conditions not in ('dirichlet', 'neumann', 'periodic'): raise ValueError(f"Unknown value {boundary_conditions!r} is given for 'boundary_conditions' parameter.")
        self.grid_shape = tuple(grid_shape); self.boundary_conditions = boundary_conditions; n = math.prod(self.grid_shape); super().__init__(dtype, (n, n))
    def _one(self, n):
        i = np.arange(n); b = self.boundary_conditions; return -4 * np.sin(np.pi * (i + 1) / (2 * (n + 1))) ** 2 if b == 'dirichlet' else -4 * np.sin(np.pi * i / (2 * n)) ** 2 if b == 'neumann' else -4 * np.sin(np.pi * np.floor((i + 1) / 2) / n) ** 2
    def _all(self):
        g = self.grid_shape; s = np.zeros(g)
        for d, n in enumerate(g): s = s + self._one(n).reshape([-1 if e == d else 1 for e in range(len(g))])
        r = s.reshape(-1); return r, np.argsort(r, kind='stable')
    def eigenvalues(self, m=None): r, q = self._all(); r = r[q]; return r if m is None else r[r.size - m:]
    def eigenvectors(self, m=None):
        _, q = self._all(); q = q if m is None else q[q.size - m:]; at = np.unravel_index(q, self.grid_shape); b = self.boundary_conditions; out = []
        for col in zip(*(a.tolist() for a in at)):
            v = np.ones(1)
            for j, n in zip(col, self.grid_shape):
                i = np.arange(n)
                if b == 'dirichlet': u = math.sqrt(2 / (n + 1)) * np.sin(np.pi * (i + 1) * (j + 1) / (n + 1))
                elif b == 'neumann': u = math.sqrt((1 if j == 0 else 2) / n) * np.cos(np.pi * (i + 0.5) * j / n)
                elif j == 0: u = np.full(n, math.sqrt(1 / n))
                elif j + 1 == n and n % 2 == 0: u = math.sqrt(1 / n) * np.where(i % 2 == 0, 1.0, -1.0)
                else: a = 2 * np.pi * (i + 0.5) * ((j + 1) // 2) / n; u = math.sqrt(2 / n) * (np.sin(a) if j % 2 else np.cos(a))
                v = (v[:, None] * u[None, :]).reshape(-1)
            out.append(v)
        return np.stack(out, axis=1)
    def tosparse(self):
        from vectorphile.sparse._build import kron
        g = self.grid_shape; r = None
        for d, n in enumerate(g):
            m = np.full(n, -2)
            if self.boundary_conditions == 'neumann': m[0] += 1; m[-1] += 1
            L = diags_array([np.ones(n - 1), m, np.ones(n - 1)], offsets=[-1, 0, 1], dtype='float64').tolil()
            if self.boundary_conditions == 'periodic': L[0, n - 1] = L[0, n - 1] + 1; L[n - 1, 0] = L[n - 1, 0] + 1
            t = kron(kron(eye_array(math.prod(g[:d])), L), eye_array(math.prod(g[d + 1:]))).tocsr(); r = t if r is None else r + t
        return r.todia().astype(self.dtype)
    def toarray(self): return self.tosparse().toarray()
    def _matvec(self, x):
        X = x.reshape(self.grid_shape + (-1,)); r = -2 * len(self.grid_shape) * X; X = X if X.dtype.kind in 'fc' else X.astype('int64')
        for d, n in enumerate(self.grid_shape):
            up, dn = np.roll(X, 1, axis=d), np.roll(X, -1, axis=d); a = [slice(None)] * X.ndim; z = [slice(None)] * X.ndim; a[d], z[d] = slice(0, 1), slice(n - 1, n)
            if self.boundary_conditions != 'periodic': k = self.boundary_conditions == 'neumann'; up[tuple(a)] = X[tuple(a)] * k; dn[tuple(z)] = X[tuple(z)] * k
            r = r + up + dn
        return r.reshape(x.shape)
    _matmat = _matvec
    def _adjoint(self): return self
    def _transpose(self): return self


# ---------------------------------------------------------------- direct solvers
def _perm_c(A, spec): return _i64(_S.colpost(A.shape[0], _b(A.indptr), _b(A.indices), _b(_least(A, spec))))
def _least(A, spec):
    n = A.shape[1]
    if spec == 'NATURAL': return np.arange(n)
    if spec not in ('COLAMD', 'MMD_ATA', 'MMD_AT_PLUS_A', None): raise ValueError(f'invalid permc_spec {spec!r}')
    if spec == 'MMD_AT_PLUS_A':
        c = A.tocoo(); q = np.flatnonzero(c.row != c.col); a, b = np.minimum(c.row[q], c.col[q]), np.maximum(c.row[q], c.col[q]); k = np.unique(a * n + b); e = np.stack([k // n, k % n], axis=1).reshape(-1).astype('int64'); p = (np.arange(k.size + 1) * 2).astype('int64'); dense = n
    else: r = A.tocsr(); p, e = r.indptr, r.indices; dense = n if spec == 'MMD_ATA' else max(16, int(10 * math.sqrt(n)))
    return _i64(_S.mindeg(n, _b(p), _b(e), dense))


class SuperLU:
    """An LU factorization Pr A Pc = L U; solve(b) uses it"""
    def __init__(self, A, spec, tol, drop=0.0):
        n = A.shape[0]; cx = _cplx(A.data); q = _perm_c(A, spec); r = _S.lu(n, _b(A.indptr), _b(A.indices), _zbuf(A.data) if cx else _b(A.data, 'float64'), _b(q), int(cx), tol, drop)
        if isinstance(r, int): raise RuntimeError('Factor is exactly singular')
        self.shape, self._cx = (n, n), cx; val = _unz if cx else _f64; self._f = []
        for p, i, x in (r[:3], r[3:6]):                                                   # sorted, so that the diagonal is at an end of each column
            p, i, x = _i64(p), _i64(i), val(x)
            if cx: _, k, _ = _order(_spread(p), i, n, n); i, x = i[k], x[k]
            self._f.append((p, i, x))
        self.perm_r = _i64(r[6]); self._q = q; c = np.zeros(n, dtype='int64'); c[q] = np.arange(n); self.perm_c = c
    @property
    def nnz(self): return int(self._f[0][1].size + self._f[1][1].size)
    @property
    def L(self): p, i, x = self._f[0]; return _CLASSES['csc', True]((x, i, p), shape=self.shape)
    @property
    def U(self): p, i, x = self._f[1]; return _CLASSES['csc', True]((x, i, p), shape=self.shape)
    def solve(self, rhs, trans='N'):
        b = _arr(rhs); n = self.shape[0]
        if b.shape[0] != n: raise ValueError('rhs is of incompatible size')
        if trans not in ('N', 'T', 'H'): raise ValueError("trans must be N, T, or H")
        if _cplx(b) and not self._cx: return self.solve(b.real, trans) + 1j * self.solve(b.imag, trans)
        k = b.size // n if n else 0; x = b.reshape(n, -1); t = 'NTH'.index(trans); inv = lambda q: np.argsort(q)
        x = x[inv(self.perm_r)] if not t else x[self._q]
        for w in ((0, 1), (1, 0))[t > 0]: x = _tri(self._f[w], n, x, self._cx, w, t, w == 0)
        r = x[self.perm_c] if not t else x[self.perm_r]; return r.reshape(b.shape)


def _tri(f, n, x, cx, upper, trans, unit):
    k = x.shape[1]; p, i, v = f; r = _S.trsolve(n, _b(p), _b(i), _zbuf(v) if cx else _b(v, 'float64'), _zbuf(x) if cx else _b(x, 'float64'), k, int(cx), upper, trans, int(unit))
    if isinstance(r, int): raise np.linalg.LinAlgError(f'A is singular: zero entry on diagonal {r}.')
    return (_unz(r, (n, k)) if cx else _f64(r).reshape(n, k))


def splu(A, permc_spec=None, diag_pivot_thresh=None, relax=None, panel_size=None, options=None):
    """The LU factorization of a square sparse matrix"""
    A = _csc(_in(A), 'splu'); _square(A); return SuperLU(A, permc_spec or (options or {}).get('ColPerm') or 'COLAMD', 1.0 if diag_pivot_thresh is None else diag_pivot_thresh)
def spilu(A, drop_tol=None, fill_factor=None, drop_rule=None, permc_spec=None, diag_pivot_thresh=None, relax=None, panel_size=None, options=None):
    """An incomplete LU factorization: elements below drop_tol (relative to their column) are left out"""
    A = _csc(_in(A), 'spilu'); _square(A); return SuperLU(A, permc_spec or 'COLAMD', 0.1 if diag_pivot_thresh is None else diag_pivot_thresh, 1e-4 if drop_tol is None else max(drop_tol, 1e-300))
def factorized(A):
    """A function that solves A x = b, with A factorized once"""
    return splu(A).solve
def use_solver(**kwargs):
    """SciPy's switch between its two direct solvers. vectorphile has one, so nothing changes"""
def spsolve(A, b, permc_spec=None, use_umfpack=True):
    """Solve A x = b; b may be a vector, a matrix or sparse"""
    A = _in(A); arr = isinstance(A, sparray); A = _csc(A, 'spsolve'); _square(A); b = _in(b); sp = issparse(b); B = b.toarray() if sp else _arr(b)
    if B.shape[0] != A.shape[0]: raise ValueError(f'matrix - rhs dimension mismatch ({A.shape} - {B.shape[0]})')
    try: x = splu(A, permc_spec).solve(_fl(B))
    except RuntimeError: warnings.warn('Matrix is exactly singular', MatrixRankWarning, 2); x = np.full(B.shape, np.nan)
    if sp and b.ndim == 2 and b.shape[1] > 1: return _CLASSES['csc' if b.format == 'csc' else 'csr', arr](x)
    return x.reshape(-1) if x.ndim == 2 and x.shape[1] == 1 else x
def spsolve_triangular(A, b, lower=True, overwrite_A=False, overwrite_b=False, unit_diagonal=False):
    """Solve with a triangular matrix"""
    A = _in(A)
    if not issparse(A) or A.format not in ('csc', 'csr'): warnings.warn('CSC or CSR matrix format is required. Converting to CSC matrix.', SparseEfficiencyWarning, 2)
    A = (A if issparse(A) else csc_array(_arr(A))).tocsc()._canon(); _square(A); b = _arr(b); n = A.shape[0]
    if b.ndim not in (1, 2): raise ValueError(f'b must have 1 or 2 dims but its shape is {tuple(b.shape)}.')
    if b.shape[0] != n: raise ValueError(f'The size of the dimensions of A must be equal to the size of the first dimension of b but the shape of A is {A.shape} and the shape of b is {tuple(b.shape)}.')
    c = A.tocoo()
    if c.row.size and not bool(np.all(c.row >= c.col if lower else c.row <= c.col)): raise np.linalg.LinAlgError('A is not triangular')
    cx = _cplx(A.data) or _cplx(b); v = A.data.astype('complex128' if cx else 'float64')
    if unit_diagonal: k = np.flatnonzero(c.row != c.col); A = csc_array((v[k], (c.row[k], c.col[k])), shape=A.shape); v = A.data
    return _tri((A.indptr, A.indices, v), n, b.reshape(n, -1).astype(v.dtype), cx, int(not lower), 0, unit_diagonal).reshape(b.shape)
def inv(A):
    """The inverse, as a sparse matrix"""
    if not (issparse(A) or hasattr(A, 'ndim')): raise TypeError('Input must be a sparse arrays')
    _square(A); return spsolve(A, eye_array(A.shape[0], format=A.format if A.format in ('csc', 'csr') else 'csc'))
def is_sptriangular(A):
    """(lower triangular, upper triangular)"""
    c = (A if issparse(A) else csr_array(_arr(A))).tocoo(); return (True, True) if not c.row.size else (bool(np.all(c.row >= c.col)), bool(np.all(c.row <= c.col)))
def spbandwidth(A):
    """(lower, upper) bandwidth"""
    c = (A if issparse(A) else csr_array(_arr(A))).tocoo(); d = c.col - c.row; return (max(-int(d.min()), 0), max(int(d.max()), 0)) if d.size else (0, 0)
def norm(x, ord=None, axis=None):
    """A norm of a sparse matrix, or of its rows or columns"""
    if not issparse(x): raise TypeError('input is not sparse. use numpy.linalg.norm')
    if axis is None and ord in (None, 'fro', 'f'): return _nrm(x.tocoo()._summed().data)
    a = abs(x.tocsr()); axis = (0, 1) if axis is None else (axis,) if isinstance(axis, int) else tuple(axis)
    if len(axis) == 2:
        r, c = (v % 2 for v in axis)
        if r == c: raise ValueError('Duplicate axes given.')
        if ord == 2: return float(svds(x.astype('float64') if x.dtype.kind in 'biu' else x, k=1, solver='lobpcg' if min(x.shape) < 2 else 'arpack', return_singular_vectors=False)[0])
        if ord in (1, -1, np.inf, -np.inf):
            s = np.asarray(a.sum(axis=r if abs(ord) == 1 else c)); return float(s.max() if ord > 0 else s.min())
        if ord in (None, 'f', 'fro'): return _nrm(x.tocoo()._summed().data)
        raise NotImplementedError if ord in (-2, 'nuc') else ValueError('Invalid norm order for matrices.')
    if len(axis) != 1: raise ValueError(f'Invalid axis {axis!r} for an array with shape {x.shape!r}')
    d = axis[0]
    if not -2 <= d < 2: raise ValueError(f'Invalid axis {axis!r} for an array with shape {x.shape!r}')
    f = lambda m: np.asarray(m.toarray() if issparse(m) else m).reshape(-1)
    if ord == np.inf: return f(a.max(axis=d))
    if ord == -np.inf: return f(a.min(axis=d))
    if ord == 0: return f((a != 0).astype('int64').sum(axis=d))
    if ord == 1: return f(a.sum(axis=d))
    if ord in (2, None): return np.sqrt(f(a.power(2).sum(axis=d)))
    return f(a.power(ord).sum(axis=d)) ** (1.0 / ord)


# ---------------------------------------------------------------- iterations for A x = b
def _system(A, M, x0, b):
    A = aslinearoperator(A); _square(A); n = A.shape[0]; b = _arr(b); shape = b.shape
    if type(A) is MatrixLinearOperator and issparse(A.A) and A.A.format == 'csc': A = MatrixLinearOperator(A.A.tocsr())       # many products: by rows they run in parallel
    if tuple(shape) not in ((n,), (n, 1)): raise ValueError(f'shapes of A {A.shape} and b {tuple(shape)} are incompatible')
    t = 'complex128' if 'c' in (A.dtype.kind, b.dtype.kind) or x0 is not None and not isinstance(x0, str) and _arr(x0).dtype.kind == 'c' else 'float64'; b = b.reshape(-1).astype(t)
    if x0 is None: x = np.zeros(n, dtype=t)
    elif isinstance(x0, str):
        if x0 != 'Mb': raise ValueError(f"x0 must be an array or 'Mb', got {x0!r}")
        x = None
    else:
        x = _arr(x0)
        if tuple(x.shape) not in ((n,), (n, 1)): raise ValueError(f'shapes of A {A.shape} and x0 {tuple(x.shape)} are incompatible')
        x = x.reshape(-1).astype(t)
    P = aslinearoperator(M) if M is not None else IdentityOperator(A.shape, A.dtype)
    if P.shape != A.shape: raise ValueError('matrix and preconditioner have different shapes')
    return A, P, (P.matvec(b).astype(t) if x is None else x), b
def _limit(b, atol, rtol): return max(float(atol), float(rtol) * _nrm(b))


def cg(A, b, x0=None, *, rtol=1e-5, atol=0., maxiter=None, M=None, callback=None):
    """Conjugate gradients, for symmetric (hermitian) positive definite A. Returns (x, info); info is 0 on success"""
    A, M, x, b = _system(A, M, x0, b); lim = _limit(b, atol, rtol); r = b - A.matvec(x) if x.any() else b.copy(); p = old = None
    if not b.any(): return b, 0
    for _ in range(maxiter if maxiter is not None else 10 * b.size):
        if _nrm(r) < lim: return x, 0
        z = M.matvec(r); rho = _dot(r, z); p = z if p is None else z + (rho / old) * p; q = A.matvec(p); a = rho / _dot(p, q); x = x + a * p; r = r - a * q; old = rho
        if callback: callback(x)
    return x, maxiter if maxiter is not None else 10 * b.size
def cgs(A, b, x0=None, *, rtol=1e-5, atol=0., maxiter=None, M=None, callback=None):
    """Conjugate gradients squared, for any square A"""
    A, M, x, b = _system(A, M, x0, b); lim = _limit(b, atol, rtol); n = maxiter if maxiter is not None else 10 * b.size
    if not b.any(): return b, 0
    r = b - A.matvec(x); s = r.copy(); old = p = q = None
    for _ in range(n):
        if _nrm(r) < lim: return x, 0
        rho = _dot(s, r)
        if abs(rho) < EPS ** 2: return x, -10
        if p is None: u = p = r
        else: beta = rho / old; u = r + beta * q; p = u + beta * (q + beta * p)
        v = A.matvec(M.matvec(p)); d = _dot(s, v)
        if d == 0: return x, -11
        a = rho / d; q = u - a * v; w = M.matvec(u + q); x = x + a * w; r = r - a * A.matvec(w); old = rho
        if callback: callback(x)
    return x, n
def bicg(A, b, x0=None, *, rtol=1e-5, atol=0., maxiter=None, M=None, callback=None):
    """Biconjugate gradients; needs products with the conjugate transpose of A too"""
    A, M, x, b = _system(A, M, x0, b); lim = _limit(b, atol, rtol); n = maxiter if maxiter is not None else 10 * b.size
    if not b.any(): return b, 0
    r = b - A.matvec(x); s = r.copy(); old = None
    for _ in range(n):
        if _nrm(r) < lim: return x, 0
        z, y = M.matvec(r), M.rmatvec(s); rho = _dot(s, z)
        if abs(rho) < EPS ** 2: return x, -10
        if old is None: p, q = z, y
        else: beta = rho / old; p = z + beta * p; q = y + (beta.conjugate() if isinstance(beta, complex) else beta) * q
        u, v = A.matvec(p), A.rmatvec(q); d = _dot(q, u)
        if d == 0: return x, -11
        a = rho / d; x = x + a * p; r = r - a * u; s = s - (a.conjugate() if isinstance(a, complex) else a) * v; old = rho
        if callback: callback(x)
    return x, n
def bicgstab(A, b, x0=None, *, rtol=1e-5, atol=0., maxiter=None, M=None, callback=None):
    """Stabilized biconjugate gradients, for any square A"""
    A, M, x, b = _system(A, M, x0, b); lim = _limit(b, atol, rtol); n = maxiter if maxiter is not None else 10 * b.size
    if not b.any(): return b, 0
    r = b - A.matvec(x); s = r.copy(); p = None
    for _ in range(n):
        if _nrm(r) < lim: return x, 0
        rho = _dot(s, r)
        if abs(rho) < EPS ** 2: return x, -10
        if p is None: p = r
        else:
            if abs(w) < EPS ** 2: return x, -11
            p = r + (rho / old) * (a / w) * (p - w * v)
        ph = M.matvec(p); v = A.matvec(ph); d = _dot(s, v)
        if d == 0: return x, -11
        a = rho / d; r = r - a * v
        if _nrm(r) < lim: return x + a * ph, 0
        sh = M.matvec(r); t = A.matvec(sh); w = _dot(t, r) / _dot(t, t); x = x + a * ph + w * sh; r = r - w * t; old = rho
        if callback: callback(x)
    return x, n


def _krylov(op, v, m, tol, cs=(), extra=(), left=None):
    """Arnoldi with a running least-squares fit. op(j, v) gives (z, A z); cs are directions projected out. Returns (zs, vs, R, H, B, y, residual), for |v| = 1"""
    vs, zs, H, R, B, g, rot = [v], [], [], [], [], [1.0], []; res = 1.0; Q = None
    for j in range(m):
        z, w = op(j, vs); w0 = _nrm(w); B.append([_dot(c, w) for c in cs])
        for c, h in zip(cs, B[-1]): w = w - h * c
        if w.dtype == 'float64' and v.dtype == 'float64':
            if Q is None or Q.shape[0] < j + 1: Q = np.concatenate([np.stack(vs, axis=0), np.zeros((min(max(j, 20), m - j), v.size))], axis=0)
            else: Q[j] = vs[j]
            b = _b(Q, 'float64'); w, h, nx = _S.orth(b, b, j + 1, v.size, _b(w, 'float64')); w, h = _f64(w), _f64(h).tolist()
        else: h, w = _twice(np.stack(vs, axis=1), w); nx = _nrm(w)
        H.append(h + [nx]); r = h + [nx]
        for i, (c, s) in enumerate(rot): r[i], r[i + 1] = c * r[i] + s * r[i + 1], -(s.conjugate() if isinstance(s, complex) else s) * r[i] + c * r[i + 1]
        a, d = r[j], r[j + 1]; t = math.hypot(abs(a), abs(d)); c, s = (1.0, 0.0) if t == 0 else (abs(a) / t, (a / abs(a) if a != 0 else 1.0) * (d.conjugate() if isinstance(d, complex) else d) / t) if a != 0 else (0.0, 1.0)
        rot.append((c, s)); r[j] = c * a + s * d; R.append(r[:j + 1]); g.append(-(s.conjugate() if isinstance(s, complex) else s) * g[j]); g[j] = c * g[j]; zs.append(z); res = abs(g[j + 1])
        if nx <= EPS * w0 or res <= tol: break
        vs.append(w / nx)
    k = len(R); y = [0.0] * k
    for i in range(k - 1, -1, -1): t = g[i] - sum(R[c][i] * y[c] for c in range(i + 1, k)); y[i] = t / R[i][i] if R[i][i] != 0 else 0.0
    return zs, vs, R, H, B, y, res
def _twice(V, w): h = _H(V) @ w; w = w - V @ h; k = _H(V) @ w; return np.atleast_1d(h + k).tolist(), w - V @ k
def _comb(vs, y): return sum((v * c for v, c in zip(vs[1:], y[1:])), vs[0] * y[0])


def gmres(A, b, x0=None, *, rtol=1e-5, atol=0., restart=None, maxiter=None, M=None, callback=None, callback_type=None):
    """Generalized minimal residuals with restarts, for any square A"""
    A, M, x, b = _system(A, M, x0, b); lim = _limit(b, atol, rtol); n = b.size; m = min(restart or 20, n); outer = maxiter if maxiter is not None else 10 * n
    if not b.any(): return b, 0
    if callback is not None and callback_type is None: callback_type = 'legacy'
    if callback_type not in (None, 'x', 'pr_norm', 'legacy'): raise ValueError(f'Unknown callback_type: {callback_type!r}')
    nb = _nrm(b); done = 0; ptol = None; legacy = callback_type == 'legacy' and maxiter is not None
    for _ in range(outer):
        r = b - A.matvec(x); nr = _nrm(r)
        if nr <= lim: return x, 0
        z = M.matvec(r); beta = _nrm(z)
        if beta == 0: return x, -10
        ptol = min(1.0, lim / nr) * (0.5 if ptol else 1.0); left = m if not legacy else min(m, maxiter - done)
        zs, vs, R, H, B, y, res = _krylov(lambda j, V: (V[j], M.matvec(A.matvec(V[j]))), z / beta, left, ptol); x = x + beta * _comb(vs, y); done += len(R)
        if callback_type in ('pr_norm', 'legacy'):
            for j in range(len(R)): callback(res * beta / nb if j == len(R) - 1 else _part(H, j) * beta / nb)
        elif callback_type == 'x': callback(x)
        if legacy and done >= maxiter: break
    return (x, 0) if _nrm(b - A.matvec(x)) <= lim else (x, outer)
def _part(H, j):
    """The residual after j + 1 steps"""
    k = j + 1; A = np.asarray([[H[c][r] if r < len(H[c]) else 0.0 for c in range(k)] for r in range(k + 1)]); e = np.zeros(k + 1, dtype=A.dtype); e[0] = 1; return _nrm(e - A @ np.linalg.lstsq(A, e, rcond=None)[0])
def lgmres(A, b, x0=None, *, rtol=1e-5, atol=0., maxiter=1000, M=None, callback=None, inner_m=30, outer_k=3, outer_v=None, store_outer_Av=True, prepend_outer_v=False):
    """GMRES that keeps the corrections of earlier rounds, which often avoids the stalling caused by restarts"""
    A, M, x, b = _system(A, M, x0, b); lim = _limit(b, atol, rtol); outer_v = [] if outer_v is None else outer_v; nb = _nrm(b)
    if nb == 0: return b, 0
    for _ in range(maxiter):
        r = A.matvec(x) - b; nr = _nrm(r)
        if callback: callback(x)
        if nr <= lim: return x, 0
        z = -M.matvec(r); beta = _nrm(z)
        if beta == 0: return x, 0
        ev = [v for v, _ in outer_v]; k = len(ev); at = (lambda j: j if j < k else None) if prepend_outer_v else (lambda j: j - inner_m if j >= inner_m else None)
        def op(j, V):
            e = at(j)
            if e is not None and e < k: v, Av = outer_v[e]; return v, (M.matvec(A.matvec(v)) if Av is None else Av)
            return V[j], M.matvec(A.matvec(V[j]))
        zs, vs, R, H, B, y, _ = _krylov(op, z / beta, inner_m + k, min(1.0, 0.5 * lim / nr)); dx = beta * _comb(zs, y); nx = _nrm(dx)
        if not math.isfinite(nx): return x, -1
        if nx > 0: outer_v.append((dx / nx, M.matvec(A.matvec(dx / nx)) if store_outer_Av else None))
        while len(outer_v) > outer_k: del outer_v[0]
        x = x + dx
    return (x, 0) if _nrm(b - A.matvec(x)) <= lim else (x, maxiter)
def gcrotmk(A, b, x0=None, *, rtol=1e-5, atol=0., maxiter=1000, M=None, callback=None, m=20, k=None, CU=None, discard_C=False, truncate='oldest'):
    """GCROT(m, k): GMRES that keeps up to k directions between the rounds"""
    A, M, x, b = _system(A, M, x0, b)
    if truncate not in ('oldest', 'smallest'): raise ValueError(f"Invalid value for 'truncate': {truncate!r}")
    lim = _limit(b, atol, rtol); k = m if k is None else k; CU = [] if CU is None else CU; r = b - A.matvec(x)
    if _nrm(b) == 0: return b, 0
    if discard_C: CU[:] = [(None, u) for c, u in CU]
    if CU:                                                                                # make A U = C hold with orthonormal C
        CU.sort(key=lambda cu: cu[0] is not None); new = []
        for c, u in CU:
            c = A.matvec(u) if c is None else c
            for p, q in new: h = _dot(p, c); c = c - h * p; u = u - h * q
            s = _nrm(c)
            if s > 1e-12 * (1 + _nrm(u)): new.append((c / s, u / s))
        CU[:] = new[::-1]
        for c, u in CU: h = _dot(c, r); x = x + h * u; r = r - h * c
    for it in range(maxiter):
        if callback: callback(x)
        beta = _nrm(r)
        if beta <= lim:
            r = b - A.matvec(x); beta = _nrm(r)
            if beta <= lim: break
        cs = [c for c, _ in CU]; f = lambda j, V: (lambda z: (z, A.matvec(z)))(M.matvec(V[j])); zs, vs, R, H, B, y, _ = _krylov(f, r / beta, m + max(k - len(CU), 0), lim / beta, cs)
        ux = _comb(zs, y); by = [sum(B[j][i] * y[j] for j in range(len(y))) for i in range(len(cs))]
        for (c, u), h in zip(CU, by): ux = ux - h * u
        hy = [sum(H[j][i] * y[j] for j in range(len(y)) if i < len(H[j])) for i in range(len(vs))]; cx = _comb(vs, hy); s = _nrm(cx)
        if s == 0 or not math.isfinite(s): break
        cx, ux = cx / s, ux / s; g = _dot(cx, r); r = r - g * cx; x = x + g * ux
        if truncate == 'oldest':
            while len(CU) >= k and CU: del CU[0]
        elif len(CU) >= k and CU and len(R):
            q = len(R); T = np.asarray([[R[c][r_] if r_ < len(R[c]) else 0.0 for c in range(q)] for r_ in range(q)]); D = np.linalg.solve(T.T, np.asarray(B)).T; W, _, _ = np.linalg.svd(D); keep = []
            for w in range(min(k - 1, W.shape[1])):
                w_ = W[:, w].tolist(); c = _comb([c for c, _ in CU], w_); u = _comb([u for _, u in CU], w_)
                for p, q_ in keep: h = _dot(p, c); c = c - h * p; u = u - h * q_
                t = _nrm(c); keep.append((c / t, u / t))
            CU[:] = keep
        CU.append((cx, ux))
    CU.append((None, x.copy()))
    if discard_C: CU[:] = [(None, u) for c, u in CU]
    return x, 0 if _nrm(b - A.matvec(x)) <= lim else maxiter
def minres(A, b, x0=None, *, rtol=1e-5, shift=0.0, maxiter=None, M=None, callback=None, show=False, check=False):
    """Minimal residuals, for symmetric A that need not be definite; solves (A - shift I) x = b"""
    A, M, x, b = _system(A, M, x0, b); n = b.size; maxiter = maxiter or 5 * n; r1 = b - A.matvec(x) + shift * x if x.any() else b.copy(); y = M.matvec(r1); beta1 = _dot(r1, y); beta1 = beta1.real if isinstance(beta1, complex) else beta1
    if beta1 < 0: raise ValueError('indefinite preconditioner')
    if beta1 == 0: return x, 0
    if _nrm(b) == 0: return b, 0
    beta1 = math.sqrt(beta1)
    if check:
        w = A.matvec(y); s = _dot(w, w); t = _dot(y, A.matvec(w))
        if abs(s - t) > (abs(s) + EPS) * EPS ** (1 / 3): raise ValueError('non-symmetric matrix')
    oldb, beta, dbar, eps, phibar, cs, sn, tn, gmax, gmin, qr = 0, beta1, 0, 0, beta1, -1, 0, 0, 0, 1.7e308, beta1; w = w2 = np.zeros(n, dtype=b.dtype); r2 = r1; stop = 0; it = 0
    while it < maxiter:
        it += 1; v = y / beta; y = A.matvec(v) - shift * v
        if it >= 2: y = y - (beta / oldb) * r1
        al = _dot(v, y); al = al.real if isinstance(al, complex) else al; y = y - (al / beta) * r2; r1, r2 = r2, y; y = M.matvec(r2); oldb = beta; q = _dot(r2, y); q = q.real if isinstance(q, complex) else q
        if q < 0: raise ValueError('non-symmetric matrix')
        beta = math.sqrt(q); tn += al * al + oldb * oldb + beta * beta
        if it == 1 and beta / beta1 <= 10 * EPS: stop = -1
        oe = eps; delta = cs * dbar + sn * al; gbar = sn * dbar - cs * al; eps = sn * beta; dbar = -cs * beta; root = math.hypot(gbar, dbar); gamma = max(math.hypot(gbar, beta), EPS); cs, sn = gbar / gamma, beta / gamma; phi = cs * phibar; phibar = sn * phibar
        w1, w2 = w2, w; w = (v - oe * w1 - delta * w2) / gamma; x = x + phi * w; gmax, gmin = max(gmax, gamma), min(gmin, gamma); an, yn = math.sqrt(tn), _nrm(x); rn = phibar
        t1 = rn / (an * yn) if yn and an else math.inf; t2 = root / an if an else math.inf
        if stop == 0:
            if it >= maxiter: stop = 6
            if gmax / gmin >= 0.1 / EPS: stop = 4
            if an * yn * EPS >= beta1: stop = 3
            if 1 + t2 <= 1: stop = 2
            if 1 + t1 <= 1: stop = 1
            if t2 <= rtol: stop = 2
            if t1 <= rtol: stop = 1
        if callback: callback(x)
        if stop: break
    return x, maxiter if stop == 6 else 0
def qmr(A, b, x0=None, *, rtol=1e-5, atol=0., maxiter=None, M1=None, M2=None, callback=None):
    """Quasi-minimal residuals; needs products with the conjugate transpose too"""
    A, _, x, b = _system(A, None, x0, b); lim = _limit(b, atol, rtol); n = maxiter if maxiter is not None else 10 * b.size; I = IdentityOperator(A.shape, A.dtype); M1 = I if M1 is None else aslinearoperator(M1); M2 = I if M2 is None else aslinearoperator(M2)
    if not b.any(): return b, 0
    r = b - A.matvec(x); vt = r.copy(); y = M1.matvec(vt); rho = _nrm(y); wt = r.copy(); z = M2.rmatvec(wt); xi = _nrm(z); gamma, eta, theta = 1.0, -1.0, 0.0; eps = p = None; C = lambda v: v.conjugate() if isinstance(v, complex) else v
    for _ in range(n):
        if _nrm(r) < lim: return x, 0
        if abs(rho) < EPS: return x, -10
        if abs(xi) < EPS: return x, -15
        v, y, w, z = vt / rho, y / rho, wt / xi, z / xi; delta = _dot(z, y)
        if abs(delta) < EPS: return x, -13
        yt, zt = M2.matvec(y), M1.rmatvec(z)
        if p is None: p, q = yt, zt
        else: p = yt - (xi * delta / eps) * p; q = zt - C(rho * delta / eps) * q
        pt = A.matvec(p); eps = _dot(q, pt)
        if abs(eps) < EPS: return x, -14
        beta = eps / delta
        if abs(beta) < EPS: return x, -11
        vt = pt - beta * v; y = M1.matvec(vt); old, rho = rho, _nrm(y); wt = A.rmatvec(q) - C(beta) * w; z = M2.rmatvec(wt); xi = _nrm(z); t0, g0 = theta, gamma; theta = rho / (g0 * abs(beta)); gamma = 1 / math.sqrt(1 + theta ** 2)
        if abs(gamma) < EPS: return x, -12
        eta = -eta * (old / beta) * (gamma / g0) ** 2; k = (t0 * gamma) ** 2; d = eta * p + (k * d if _ else 0); s = eta * pt + (k * s if _ else 0); x = x + d; r = r - s
        if callback: callback(x)
    return x, n
def tfqmr(A, b, x0=None, *, rtol=1e-5, atol=0., maxiter=None, M=None, callback=None, show=False):
    """Quasi-minimal residuals without transposed products"""
    A, M, x, b = _system(A, M, x0, b); n = maxiter if maxiter is not None else min(10000, b.size * 10)
    if not b.any(): return b, 0
    r = b - A.matvec(x) if x.any() else b.copy(); u, w, rs = r, r.copy(), r; v = M.matvec(A.matvec(r)); uh = v; d = np.zeros(b.size, dtype=b.dtype); theta = eta = 0.0; rho = _dot(rs, r); r0 = tau = _nrm(r)
    if r0 == 0: return x, 0
    lim = max(float(atol), rtol * r0)
    for it in range(n):
        even = it % 2 == 0
        if even:
            s = _dot(rs, v)
            if s == 0: return x, -1
            alpha = rho / s; un = u - alpha * v
        w = w - alpha * uh; d = u + (theta ** 2 / alpha) * eta * d; theta = _nrm(w) / tau; c = 1 / math.sqrt(1 + theta ** 2); tau *= theta * c; eta = c * c * alpha; x = x + eta * M.matvec(d)
        if callback: callback(x)
        if tau * math.sqrt(it + 1) < lim: return x, 0
        if not even: old = rho; rho = _dot(rs, w); beta = rho / old; u = w + beta * u; v = beta * uh + beta ** 2 * v; uh = M.matvec(A.matvec(u)); v = v + uh
        else: uh = M.matvec(A.matvec(un)); u = un
    return x, n


# ---------------------------------------------------------------- least squares
def _sym(a, b):
    """A stable Givens rotation"""
    if b == 0: return math.copysign(1, a) if a else 0.0, 0.0, abs(a)
    if a == 0: return 0.0, math.copysign(1, b), abs(b)
    if abs(b) > abs(a): t = a / b; s = math.copysign(1, b) / math.sqrt(1 + t * t); return s * t, s, b / s
    t = b / a; c = math.copysign(1, a) / math.sqrt(1 + t * t); return c, c * t, a / c
def lsqr(A, b, damp=0.0, atol=1e-6, btol=1e-6, conlim=1e8, iter_lim=None, show=False, calc_var=False, x0=None):
    """Least squares min |A x - b|, optionally damped. Returns (x, istop, itn, r1norm, r2norm, anorm, acond, arnorm, xnorm, var)"""
    A = aslinearoperator(A); b = _arr(b); u = b.reshape(-1); m, n = A.shape; iter_lim = 2 * n if iter_lim is None else iter_lim; var = np.zeros(n); u = u.astype('complex128' if 'c' in (A.dtype.kind, u.dtype.kind) else 'float64'); bn = _nrm(u); itn = stop = 0; ctol = 1 / conlim if conlim > 0 else 0.0; an = ac = dd = r2 = xn = xx = z = 0.0; cs2, sn2 = -1.0, 0.0
    if x0 is None: x = np.zeros(n, dtype=u.dtype); beta = bn
    else: x = _arr(x0).astype(u.dtype); u = u - A.matvec(x); beta = _nrm(u)
    if beta > 0: u = u / beta; v = A.rmatvec(u); alfa = _nrm(v)
    else: v = x.copy(); alfa = 0.0
    if alfa > 0: v = v / alfa
    w = v.copy(); rhobar, phibar, rn, r1n, r2n = alfa, beta, beta, beta, beta; arn = alfa * beta
    if arn == 0: return x, stop, itn, r1n, r2n, an, ac, arn, xn, var
    while itn < iter_lim:
        itn += 1; u = A.matvec(v) - alfa * u; beta = _nrm(u)
        if beta > 0: u = u / beta; an = math.sqrt(an ** 2 + alfa ** 2 + beta ** 2 + damp ** 2); v = A.rmatvec(u) - beta * v; alfa = _nrm(v); v = v / alfa if alfa > 0 else v
        if damp > 0: rb1 = math.hypot(rhobar, damp); c1, s1 = rhobar / rb1, damp / rb1; psi = s1 * phibar; phibar = c1 * phibar
        else: rb1, psi = rhobar, 0.0
        cs, sn, rho = _sym(rb1, beta); theta = sn * alfa; rhobar = -cs * alfa; phi = cs * phibar; phibar = sn * phibar; tau = sn * phi; dk = w / rho; x = x + (phi / rho) * w; w = v - (theta / rho) * w; dd += _nrm(dk) ** 2
        if calc_var: var = var + np.abs(dk) ** 2
        delta = sn2 * rho; gb = -cs2 * rho; rhs = phi - delta * z; zb = rhs / gb; xn = math.sqrt(xx + zb ** 2); g = math.hypot(gb, theta); cs2, sn2 = gb / g, theta / g; z = rhs / g; xx += z * z; ac = an * math.sqrt(dd); r2 += psi ** 2; rn = math.sqrt(phibar ** 2 + r2); arn = alfa * abs(tau)
        q = rn ** 2 - damp ** 2 * xx; r1n = math.copysign(math.sqrt(abs(q)), q); r2n = rn; t1 = rn / bn if bn else 0.0; t2 = arn / (an * rn + EPS); t3 = 1 / (ac + EPS); t = t1 / (1 + an * xn / bn) if bn else 0.0; rt = btol + atol * an * xn / bn if bn else 0.0
        if itn >= iter_lim: stop = 7
        if 1 + t3 <= 1: stop = 6
        if 1 + t2 <= 1: stop = 5
        if 1 + t <= 1: stop = 4
        if t3 <= ctol: stop = 3
        if t2 <= atol: stop = 2
        if t1 <= rt: stop = 1
        if stop: break
    return x, stop, itn, r1n, r2n, an, ac, arn, xn, var
def lsmr(A, b, damp=0.0, atol=1e-6, btol=1e-6, conlim=1e8, maxiter=None, show=False, x0=None):
    """Least squares with a smoothly falling |A'r|. Returns (x, istop, itn, normr, normar, norma, conda, normx)"""
    A = aslinearoperator(A); b = _arr(b).reshape(-1); b = b.astype('complex128' if 'c' in (A.dtype.kind, b.dtype.kind) else 'float64'); m, n = A.shape; maxiter = min(m, n) if maxiter is None else maxiter; u = b.copy(); nb = _nrm(b)
    if x0 is None: x = np.zeros(n, dtype=b.dtype); beta = nb
    else: x = _arr(x0).astype(b.dtype); u = u - A.matvec(x); beta = _nrm(u)
    if beta > 0: u = u / beta; v = A.rmatvec(u); al = _nrm(v)
    else: v = np.zeros(n, dtype=b.dtype); al = 0.0
    if al > 0: v = v / al
    itn = stop = 0; zb, ab, rho, rhob, cb, sb = al * beta, al, 1.0, 1.0, 1.0, 0.0; h, hb = v.copy(), np.zeros(n, dtype=b.dtype); bdd, bd, rdo, tto, thetat, zeta, d = beta, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0; nA2 = al * al; mx, mn = 0.0, 1e100; nA, cA, nx = math.sqrt(nA2), 1.0, 0.0; nr = beta; ctol = 1 / conlim if conlim > 0 else 0.0; nar = al * beta
    if nar == 0: return x, stop, itn, nr, nar, nA, cA, nx
    if nb == 0: return np.zeros(n, dtype=b.dtype), stop, itn, nr, nar, nA, cA, nx
    while itn < maxiter:
        itn += 1; u = A.matvec(v) - al * u; beta = _nrm(u)
        if beta > 0:
            u = u / beta; v = A.rmatvec(u) - beta * v; al = _nrm(v)
            if al > 0: v = v / al
        ch, sh, ah = _sym(ab, damp); ro = rho; c, s, rho = _sym(ah, beta); tn = s * al; ab = c * al; rbo, zo = rhob, zeta; tb = sb * rho; rt = cb * rho; cb, sb, rhob = _sym(cb * rho, tn); zeta = cb * zb; zb = -sb * zb
        hb = h - (tb * rho / (ro * rbo)) * hb; x = x + (zeta / (rho * rhob)) * hb; h = v - (tn / rho) * h
        ba, bc = ch * bdd, -sh * bdd; bh = c * ba; bdd = -s * ba; tto_ = thetat; ct, st, rto = _sym(rdo, tb); thetat = st * rhob; rdo = ct * rhob; bd = -st * bd + ct * bh; tto = (zo - tto_ * tto) / rto; td = (zeta - thetat * tto) / rdo; d += bc * bc; nr = math.sqrt(d + (bd - td) ** 2 + bdd ** 2)
        nA2 += beta * beta; nA = math.sqrt(nA2); nA2 += al * al; mx = max(mx, rbo); mn = min(mn, rbo) if itn > 1 else mn; cA = max(mx, rt) / min(mn, rt); nar = abs(zb); nx = _nrm(x); t1 = nr / nb; t2 = nar / (nA * nr) if nA * nr else math.inf; t3 = 1 / cA; t = t1 / (1 + nA * nx / nb); rl = btol + atol * nA * nx / nb
        if itn >= maxiter: stop = 7
        if 1 + t3 <= 1: stop = 6
        if 1 + t2 <= 1: stop = 5
        if 1 + t <= 1: stop = 4
        if t3 <= ctol: stop = 3
        if t2 <= atol: stop = 2
        if t1 <= rl: stop = 1
        if stop: break
    return x, stop, itn, nr, nar, nA, cA, nx


# ---------------------------------------------------------------- eigenvalues
def _pick(w, k, which, sym):
    """The k wanted of w, best first"""
    f = {'LM': lambda v: -abs(v), 'SM': abs, 'LA': lambda v: -v, 'SA': lambda v: v, 'LR': lambda v: -v.real, 'SR': lambda v: v.real, 'LI': lambda v: -abs(v.imag), 'SI': lambda v: abs(v.imag)}; v = w.tolist()
    if which == 'BE': o = sorted(range(len(v)), key=lambda i: v[i]); lo = k // 2; return o[len(o) - (k - lo):][::-1] + o[:lo]
    o = sorted(range(len(v)), key=lambda i: f[which](v[i])); return o[:k]
def _start(v0, n, cx, rng):
    if v0 is not None: return _fl(v0).reshape(-1)
    g = rng if rng is not None and not isinstance(rng, int) else np.random.default_rng(0 if rng is None else rng); u = np.asarray(g.uniform(-1, 1, n)); return u + 1j * np.asarray(g.uniform(-1, 1, n)) if cx else u
def _krylov_eig(op, n, k, which, ncv, maxiter, tol, v0, sym, cx, B=None, rng=None):
    """Thick-restarted Lanczos (sym) or Krylov-Schur. The basis is orthonormal in the inner product of B. Returns values, vectors and a flag for convergence"""
    la = _la(); t = 'complex128' if cx or not sym else 'float64'; m = min(n, max(ncv or max(2 * k + 1, 20), k + 2)); V = np.zeros((m + 1, n), dtype=t); W = V if B is None else np.zeros((m + 1, n), dtype=t); T = np.zeros((m + 1, m), dtype=t)
    def orth(w, j):                                                                       # against the first j vectors, twice
        if t == 'float64': w, h, _ = _S.orth(_b(V, t), _b(W, t), j, n, _b(w, t)); return _f64(w), _f64(h)
        if B is None: w = w.astype(t); v = _b(V.real, 'float64'), _b(V.imag, 'float64'); a, b, c, d, _ = _S.orthz(*v, *v, j, n, _b(w.real, 'float64'), _b(w.imag, 'float64')); return _f64(a) + 1j * _f64(b), _f64(c) + 1j * _f64(d)
        h = 0
        for _ in range(2): c = np.conj(W[:j]) @ w if t == 'complex128' else W[:j] @ w; w = w - V[:j].T @ c; h = h + c
        return w, h
    size = lambda w: math.sqrt(max(_real(_dot(w, B(w))), 0.0)) if B else _nrm(w)
    def put(j, w, s):
        V[j] = w / s
        if B: W[j] = B(V[j])
    g = np.random.default_rng(12345); w = _start(v0, n, t == 'complex128', rng).astype(t)
    if B: w = op(w)                                                                       # into the range of the operator
    s = size(w)
    if s == 0: raise ArpackError('Starting vector is zero.')
    put(0, w, s); j = 0; tol = tol or EPS; scale = 0.0; ok = False
    for it in range(maxiter or 10 * n):
        while j < m:
            w = op(V[j]).astype(t); w, h = orth(w, j + 1); T[:j + 1, j] = h; s = size(w); scale = max(scale, float(np.max(np.abs(h))), s)
            if s <= 10 * EPS * scale:                                                      # an invariant subspace: go on with a new direction
                s = 0.0
                if j + 1 < n:
                    w = np.asarray(g.normal(size=n)).astype(t); w = op(w).astype(t) if B else w; w, _ = orth(w, j + 1); q = size(w)
                    if q > 1e-10: put(j + 1, w, q)
                    else: V[j + 1] = 0
            else: put(j + 1, w, s)
            T[j + 1, j] = s; j += 1
        H = T[:m, :m]; last = T[m]
        if sym: H = (H + _H(H)) / 2; th, S = np.linalg.eigh(H); o = _pick(th, m, which, True) if which != 'BE' else _pick(th, k, which, True)
        else: S, Z = la.schur(H, output='complex'); R, th, S = _reorder(S, Z, which); o = list(range(m))
        if sym: Y = S[:, np.asarray(o)]; val = th[np.asarray(o)]
        else: Y, val = S, th
        res = np.abs(last @ Y); lim = np.maximum(np.abs(val), EPS ** (2 / 3) * max(scale, 1e-300)) * max(tol, EPS * 2); lim = np.maximum(lim, 4 * EPS * scale)                 # rounding allows no better
        if sym: good = int(np.count_nonzero(res[:k] <= lim[:k]))
        else:                                                                              # residuals of the eigenvectors, not of the Schur vectors
            X = _backsub(R); good = int(np.count_nonzero(np.abs((last @ Y) @ X)[:k] <= lim[:k]))
        if good >= k or m >= n: ok = True; break
        p = min(k + max(good, (m - k) // 2), m - 1)
        if which == 'BE': o = _pick(th, p, which, True); Y = S[:, np.asarray(o)]; val = th[np.asarray(o)]
        U = Y[:, :p]; b = last @ U; keep = V[m] + 0; kb = W[m] + 0 if B else None; V[:p] = U.T @ V[:m]
        if B: W[:p] = U.T @ W[:m]
        V[p] = keep
        if B: W[p] = kb
        T[...] = 0; T[:p, :p] = np.diag(val[:p]) if sym else R[:p, :p]; T[p, :p] = b; j = p
    if sym: X = V[:m].T @ Y[:, :k]; return val[:k], X, ok, good
    X = _backsub(R)[:, :k]; X = V[:m].T @ (Y @ X); return val[:k], X, ok, good
def _real(x): return x.real if isinstance(x, complex) else float(x)
def _reorder(R, Z, which):
    """Sorts a complex Schur form, wanted eigenvalues first, by Givens swaps"""
    m = R.shape[0]; r, z = _S.reorder(m, _zbuf(R), _zbuf(Z), ('LM', 'SM', 'LR', 'SR', 'LI', 'SI').index(which)); R = _unz(r, (m, m)); return R, np.diagonal(R) + 0, _unz(z, (m, m))
def _backsub(R):
    """Eigenvectors of a triangular matrix, as columns of length one"""
    m = R.shape[0]; return _unz(_S.trivec(m, _zbuf(R)), (m, m))


def _solver(A, sigma, M, tol):
    """x -> (A - sigma M)^-1 x"""
    n = A.shape[0]; exact = isinstance(A, (LinearOperator,)) or isinstance(M, LinearOperator)
    if exact and not isinstance(A, MatrixLinearOperator) or isinstance(M, LinearOperator) and not isinstance(M, MatrixLinearOperator):
        a, m = aslinearoperator(A), None if M is None else aslinearoperator(M); f = LinearOperator((n, n), matvec=lambda x: a.matvec(x) - sigma * (x if m is None else m.matvec(x)), dtype='complex128' if isinstance(sigma, complex) else a.dtype)
        def solve(b):
            x, info = gmres(f, b, rtol=tol or 1e-13, restart=min(n, 100), atol=0.0)
            if info: raise ValueError(f'Error in inverting A-sigma*M: function gmres did not converge (info = {info}).')
            return x
        return solve
    A = A.A if isinstance(A, MatrixLinearOperator) else A; M = M.A if isinstance(M, MatrixLinearOperator) else M
    if issparse(A) and (M is None or issparse(M)): return splu((A - sigma * (eye_array(n, format='csc') if M is None else M)).tocsc()).solve
    B = _fl(A.toarray() if issparse(A) else A) - sigma * (np.eye(n) if M is None else _fl(M.toarray() if issparse(M) else M)); la = _la(); lu = la.lu_factor(B); return lambda b: la.lu_solve(lu, b)
def _eig_ready(A, k, name):
    A = A if issparse(A) or isinstance(A, LinearOperator) else aslinearoperator(A) if hasattr(A, 'matvec') else np.atleast_2d(_arr(A)); _square(A)
    if k <= 0: raise ValueError(f'k={k} must be greater than 0.')
    return A
def _dense_of(A): return _fl(A.toarray() if issparse(A) else A)


def eigsh(A, k=6, M=None, sigma=None, which='LM', v0=None, ncv=None, maxiter=None, tol=0, return_eigenvectors=True, Minv=None, OPinv=None, mode='normal', rng=None):
    """k eigenvalues and eigenvectors of a symmetric (hermitian) matrix or operator, optionally of A x = w M x, or those nearest to sigma"""
    A = _eig_ready(_in(A), k, 'eigsh'); n = A.shape[0]; cx = A.dtype.kind == 'c'; M = _in(M)
    if cx and which == 'BE' : raise ValueError('which=BE is not available for complex matrices')
    if which not in ('LM', 'SM', 'LA', 'SA', 'BE'): raise ValueError(f'which must be one of LM, SM, LA, SA, BE, not {which!r}')
    if k >= n:
        if isinstance(A, LinearOperator) or isinstance(M, LinearOperator): raise TypeError('Cannot use scipy.linalg.eigh for LinearOperator A with k >= N. Use scipy.linalg.eigh(A.toarray()) or reduce k.')
        warnings.warn('k >= N for N * N square matrix. Attempting to use scipy.linalg.eigh instead.', RuntimeWarning, 2); r = _la().eigh(_dense_of(A), None if M is None else _dense_of(M)); return r if return_eigenvectors else r[0]
    Mo = None if M is None else aslinearoperator(M); mv = None if Mo is None else Mo.matvec
    if Mo is not None and Mo.dtype.kind == 'c': cx = True
    if sigma is None:
        Ao = aslinearoperator(A)
        if mode != 'normal': raise ValueError(f"mode={mode!r} needs sigma")
        if Mo is None: op = Ao.matvec
        else: si = aslinearoperator(Minv).matvec if Minv is not None else _solver(M, 0.0, None, tol); op = lambda x: si(Ao.matvec(x))
        back, B = (lambda w: w), mv
    else:
        so = aslinearoperator(OPinv).matvec if OPinv is not None else _solver(A, sigma, M, tol)
        if mode == 'normal': op = (lambda x: so(mv(x))) if mv else so; back = lambda w: 1.0 / w + sigma; B = mv
        elif mode == 'buckling': Ao = aslinearoperator(A); op = lambda x: so(Ao.matvec(x)); back = lambda w: sigma * w / (w - 1); B = Ao.matvec
        elif mode == 'cayley': Ao = aslinearoperator(A); op = lambda x: so(Ao.matvec(x) + sigma * (mv(x) if mv else x)); back = lambda w: sigma * (w + 1) / (w - 1); B = mv
        else: raise ValueError(f'unrecognized mode {mode!r}')
    w, V, ok, good = _krylov_eig(op, n, k, which, ncv, maxiter, tol, v0, True, cx, B, rng); w = back(w.real if _cplx(w) else w)
    q = np.argsort(w); w, V = w[q], V[:, q]
    if not ok: raise ArpackNoConvergence(f'ARPACK error -1: No convergence ({maxiter or 10 * n} iterations, {good}/{k} eigenvectors converged)', w[:0], V[:, :0])
    return (w, V) if return_eigenvectors else w
def eigs(A, k=6, M=None, sigma=None, which='LM', v0=None, ncv=None, maxiter=None, tol=0, return_eigenvectors=True, Minv=None, OPinv=None, OPpart=None, rng=None):
    """k eigenvalues and eigenvectors of any square matrix or operator"""
    A = _eig_ready(_in(A), k, 'eigs'); n = A.shape[0]; M = _in(M)
    if which not in ('LM', 'SM', 'LR', 'SR', 'LI', 'SI'): raise ValueError(f'which must be one of LM, SM, LR, SR, LI, SI, not {which!r}')
    if k >= n - 1:
        if isinstance(A, LinearOperator) or isinstance(M, LinearOperator): raise TypeError('Cannot use scipy.linalg.eig for LinearOperator A with k >= N - 1.')
        warnings.warn('k >= N - 1 for N * N square matrix. Attempting to use scipy.linalg.eig instead.', RuntimeWarning, 2); r = _la().eig(_dense_of(A), None if M is None else _dense_of(M)); return r if return_eigenvectors else r[0]
    mv = None if M is None else aslinearoperator(M).matvec; back = lambda w: w
    if sigma is None: Ao = aslinearoperator(A); si = None if M is None else aslinearoperator(Minv).matvec if Minv is not None else _solver(M, 0.0, None, tol); op = Ao.matvec if si is None else lambda x: si(Ao.matvec(x))
    else: so = aslinearoperator(OPinv).matvec if OPinv is not None else _solver(A, sigma, M, tol); op = (lambda x: so(mv(x))) if mv else so; back = lambda w: 1.0 / w + sigma
    real = A.dtype.kind != 'c' and (sigma is None or not isinstance(sigma, complex)); f = (lambda x: op(x.real) + 1j * op(x.imag)) if real else op
    w, V, ok, good = _krylov_eig(f, n, k, which, ncv, maxiter, tol, v0, False, True, None, rng); w = back(w)
    if real:                                                                              # real eigenvalues get real vectors
        for i in range(k):
            if abs(w[i].imag) <= 1e-12 * abs(w[i]) + 1e-300: v = V[:, i]; p = v[int(np.argmax(np.abs(v)))]; V[:, i] = v * (abs(p) / p); w[i] = complex(w[i].real, 0)
    if not ok: raise ArpackNoConvergence(f'ARPACK error -1: No convergence ({maxiter or 10 * n} iterations, {good}/{k} eigenvectors converged)', w[:0], V[:, :0])
    return (w, V) if return_eigenvectors else w
def svds(A, k=6, ncv=None, tol=0, which='LM', v0=None, maxiter=None, return_singular_vectors=True, solver='arpack', rng=None, options=None, random_state=None):
    """k singular values, ascending, and their vectors: (u, s, vh)"""
    A = _in(A); o = aslinearoperator(A); m, n = o.shape
    if which not in ('LM', 'SM'): raise ValueError("`which` must be in {'LM', 'SM'}.")
    if solver not in ('arpack', 'lobpcg', 'propack'): raise ValueError(f"solver must be one of {{'arpack', 'lobpcg', 'propack'}}, not {solver!r}")
    if not 0 < k <= min(m, n) - (solver != 'propack') and not (min(m, n) == 1 and k == 1): raise ValueError('`k` must be an integer satisfying `0 < k < min(A.shape)`.')
    tall = m >= n; f, g, q = (o.matmat, o.rmatmat, n) if tall else (o.rmatmat, o.matmat, m); fv, gv = (o.matvec, o.rmatvec) if tall else (o.rmatvec, o.matvec); cx = o.dtype.kind == 'c'
    if q <= max(2 * k + 1, 20):
        D = _fl(o.matmat(np.eye(n))); u, s, vh = _la().svd(D, full_matrices=False); at = np.arange(k)[::-1] if which == 'LM' else np.arange(s.size - 1, s.size - 1 - k, -1); u, s, vh = u[:, at], s[at], vh[at]
        return s if return_singular_vectors is False else (u, s, vh)
    _, X, ok, good = _krylov_eig(lambda x: gv(fv(x)), q, k, 'LA' if which == 'LM' else 'SA', ncv, maxiter, tol, v0 if v0 is not None and _arr(v0).size == q else None, True, cx, None, rng if rng is not None else random_state)
    if not ok: raise ArpackNoConvergence(f'No convergence ({good}/{k})', None, None)
    U, s, Wh = np.linalg.svd(f(X), full_matrices=False); V = X @ _H(Wh); at = np.argsort(s); s = s[at]; U, V = U[:, at], V[:, at]
    if return_singular_vectors is False: return s
    u, vh = (U, _H(V)) if tall else (V, _H(U)); return (u if return_singular_vectors != 'vh' else None), s, (vh if return_singular_vectors != 'u' else None)
def lobpcg(A, X, B=None, M=None, Y=None, tol=None, maxiter=None, largest=True, verbosityLevel=0, retLambdaHistory=False, retResidualNormsHistory=False, restartControl=20):
    """Extreme eigenvalues of a symmetric matrix from a block of starting vectors X, optionally preconditioned by M and kept orthogonal to Y"""
    mk = lambda T: None if T is None else (T if callable(T) and not hasattr(T, 'shape') else aslinearoperator(T).matmat); A, B, M = mk(_in(A)), mk(_in(B)), mk(_in(M)); X = _fl(X); n, k = X.shape; maxiter = 20 if maxiter is None else maxiter; tol = math.sqrt(1e-15) * n if tol is None else tol; b = B or (lambda x: x)
    if Y is not None: Y = _fl(Y); BY = b(Y); GY = _H(Y) @ BY; proj = lambda Z: Z - Y @ np.linalg.solve(GY, _H(BY) @ Z)
    else: proj = lambda Z: Z
    def orth(Z):                                                                          # orthonormal in B, directions that hardly count dropped
        d = np.sqrt(np.maximum(np.sum(np.conj(Z) * b(Z), axis=0).real if _cplx(Z) else np.sum(Z * b(Z), axis=0), 1e-300)); Z = Z / d; G = _H(Z) @ b(Z); w, U = np.linalg.eigh((G + _H(G)) / 2); q = np.flatnonzero(w > 1e-13 * float(w[-1])); return Z @ (U[:, q] / np.sqrt(w[q]))
    def ritz(S): AS = A(S); G = _H(S) @ AS; w, U = np.linalg.eigh((G + _H(G)) / 2); at = np.argsort(-w if largest else w)[:k]; return w[at], U[:, at], AS
    X = orth(proj(X))
    if X.shape[1] < k: raise ValueError('Linearly dependent initial approximations')
    w, U, AX = ritz(X); X, AX = X @ U, AX @ U; P = None; hw, hr = [], []; best = None
    for it in range(maxiter + 1):
        R = AX - b(X) * w; rn = np.sqrt(np.sum(np.abs(R) ** 2, axis=0)); hw.append(w); hr.append(rn); worst = float(np.max(rn))
        if best is None or worst < best[0]: best = worst, w, X
        if worst <= tol or it == maxiter: break
        act = np.flatnonzero(rn > tol); Z = R[:, act]; Z = proj(_fl(M(Z)) if M else Z); Z = Z - X @ (_H(X) @ b(Z)); parts = [X, orth(Z)]
        if P is not None:
            Q = P[:, act] if P.shape[1] == k else P
            for C in parts: Q = Q - C @ (_H(C) @ b(Q))
            if float(np.max(np.abs(Q))) > 1e-14: Q = orth(Q); parts.append(Q)
        S = np.concatenate(parts, axis=1); S = orth(S) if it % 5 == 4 else S; w, U, AS = ritz(S); new = S @ U; P = new - X @ (_H(X) @ b(new)); X, AX = new, AS @ U
    _, w, X = best
    if worst > tol: warnings.warn(f'Exited at iteration {it} with accuracies \n{rn}\nnot reaching the requested tolerance {tol}.', UserWarning, 2)
    return (w, X) + ((hw,) if retLambdaHistory else ()) + ((hr,) if retResidualNormsHistory else ())


# ---------------------------------------------------------------- functions of matrices
def onenormest(A, t=2, itmax=5, compute_v=False, compute_w=False):
    """A lower bound, usually exact, of the largest column sum, from a few products"""
    A = aslinearoperator(A); _square(A); n = A.shape[1]
    if n <= max(4 * t, 8): D = A.matmat(np.eye(n)); s = np.sum(np.abs(D), axis=0); j = int(np.argmax(s)); est, w = float(s[j]), D[:, j]
    else:
        g = np.random.default_rng(0); X = np.where(np.asarray(g.random((n, t))) < 0.5, -1.0, 1.0); X[:, 0] = 1; X = X / n; est, j, w = 0.0, 0, None; used = set(); at = None
        for it in range(itmax):
            Y = A.matmat(X); s = np.sum(np.abs(Y), axis=0); b = int(np.argmax(s))
            if float(s[b]) <= est and it: break
            est, w = float(s[b]), Y[:, b]; j = at[b] if at else j; S = np.where(Y == 0, 1.0, Y / np.maximum(np.abs(Y), 1e-300)); h = np.max(np.abs(A.rmatmat(S)), axis=1); o = [i for i in np.argsort(-h).tolist() if i not in used][:t]
            if not o or at and float(h[o[0]]) <= float(h[j]) and it > 1: break
            at = o + o[:1] * (t - len(o)); used |= set(o); X = np.zeros((n, t)); X[np.asarray(at), np.arange(t)] = 1
        if at is None or est == 0: j = j or 0
    v = np.zeros(n); v[j] = 1; r = (est,) + ((v,) if compute_v else ()) + ((w,) if compute_w else ()); return r if len(r) > 1 else est
_PADE = {3: ([120., 60., 12., 1.], 1.495585217958292e-2), 5: ([30240., 15120., 3360., 420., 30., 1.], 2.539398330063230e-1), 7: ([17297280., 8648640., 1995840., 277200., 25200., 1512., 56., 1.], 9.504178996162932e-1),
         9: ([17643225600., 8821612800., 2075673600., 302702400., 30270240., 2162160., 110880., 3960., 90., 1.], 2.097847961257068),
         13: ([64764752532480000., 32382376266240000., 7771770303897600., 1187353796428800., 129060195264000., 10559470521600., 670442572800., 33522128640., 1323241920., 40840800., 960960., 16380., 182., 1.], 5.371920351148152)}
def expm(A):
    """The matrix exponential; a sparse matrix gives a sparse one"""
    A = _in(A)
    if not issparse(A): return _la().expm(_arr(A))
    _square(A); arr = isinstance(A, sparray); A = _csc(A.tocsc(), 'expm'); n = A.shape[0]; nA = norm(A, 1); I = eye_array(n, format='csc'); s = 0
    for m, (c, th) in _PADE.items():
        if nA <= th: break
    if nA > th: s = max(0, math.ceil(math.log2(nA / th))); A = A / 2 ** s
    A2 = A @ A; pw = [I, A2]
    while 2 * len(pw) < (m + 1 if m < 13 else 8): pw.append(pw[-1] @ A2)
    if m < 13: U = sum((pw[i] * c[2 * i + 1] for i in range(1, m // 2 + 1)), I * c[1]); V = sum((pw[i] * c[2 * i] for i in range(1, m // 2 + 1)), I * c[0])
    else:
        _, A2, A4, A6 = pw; U = A6 @ (A6 * c[13] + A4 * c[11] + A2 * c[9]) + A6 * c[7] + A4 * c[5] + A2 * c[3] + I * c[1]; V = A6 @ (A6 * c[12] + A4 * c[10] + A2 * c[8]) + A6 * c[6] + A4 * c[4] + A2 * c[2] + I * c[0]
    U = A @ U; X = _CLASSES['csc', True](splu((V - U).tocsc()).solve((V + U).toarray()))
    for _ in range(s): X = X @ X
    return X if arr else _CLASSES['csc', False](X)
_THETA = {1: 2.29e-16, 2: 2.58e-8, 3: 1.39e-5, 4: 3.40e-4, 5: 2.40e-3, 6: 9.07e-3, 7: 2.38e-2, 8: 5.00e-2, 9: 8.96e-2, 10: 1.44e-1, 11: 2.14e-1, 12: 3.00e-1, 13: 4.00e-1, 14: 5.14e-1, 15: 6.41e-1, 16: 7.81e-1, 17: 9.31e-1, 18: 1.09, 19: 1.26,
          20: 1.44, 21: 1.62, 22: 1.82, 23: 2.01, 24: 2.22, 25: 2.43, 26: 2.64, 27: 2.86, 28: 3.08, 29: 3.31, 30: 3.54, 35: 4.7, 40: 6.0, 45: 7.2, 50: 8.5, 55: 9.9}
def _expm_apply(A, B, t, mu, nA):
    a = abs(t) * nA; m, s = min(((m, max(math.ceil(a / th), 1)) for m, th in _THETA.items()), key=lambda q: q[0] * q[1]) if a else (0, 1); F = B; eta = np.exp(t * mu / s) if isinstance(t * mu, complex) else math.exp(t * mu / s); big = lambda X: float(np.max(np.sum(np.abs(X).reshape(X.shape[0], -1), axis=1)))
    for _ in range(s):
        c1 = big(B)
        for j in range(m):
            B = (t / (s * (j + 1))) * A.dot(B); c2 = big(B); F = F + B
            if c1 + c2 <= EPS / 2 * big(F): break
            c1 = c2
        F = eta * F; B = F
    return F
def expm_multiply(A, B, start=None, stop=None, num=None, endpoint=None, traceA=None):
    """expm(A) @ B without forming expm(A); with start, stop and num, expm(t A) @ B for evenly spaced t"""
    A = _in(A); B = _in(B); B = _fl(B.toarray() if issparse(B) else B); n = A.shape[0]; _square(A)
    if A.shape[1] != B.shape[0]: raise ValueError(f'shapes of matrices A {A.shape} and B {tuple(B.shape)} are incompatible')
    if isinstance(A, LinearOperator):
        if traceA is None: warnings.warn('Trace of LinearOperator not available, it will be estimated. Provide `traceA` to ensure performance.', stacklevel=2); traceA = 0
        mu = traceA / n; S = A - mu * IdentityOperator(A.shape, A.dtype) if mu else A; nA = onenormest(S)
    else: A = (A if issparse(A) else csr_array(_arr(A))).tocsr(); mu = (A.trace() if traceA is None else traceA) / n; S = A - mu * eye_array(n, format='csr'); nA = norm(S, 1)
    if start is None and stop is None and num is None and endpoint is None: return _expm_apply(S, B, 1.0, mu, nA)
    ts = np.linspace(start, stop, 50 if num is None else num, endpoint=True if endpoint is None else endpoint).tolist(); F = _expm_apply(S, B, ts[0], mu, nA); out = [F]
    for a, b in zip(ts, ts[1:]): F = _expm_apply(S, F, b - a, mu, nA); out.append(F)
    return np.stack(out)
def matrix_power(A, power):
    """A to a non-negative integer power"""
    _square(A)
    if not hasattr(power, '__index__') or power < 0: raise ValueError('exponent must be >= 0')
    r, a, p = None, A, int(power)
    if p == 0: return eye_array(A.shape[0], dtype=A.dtype) if isinstance(A, sparray) else _CLASSES['dia', False](eye_array(A.shape[0], dtype=A.dtype))
    while p: r = (a if r is None else r @ a) if p & 1 else r; p >>= 1; a = a @ a if p else a
    return r
def funm_multiply_krylov(f, A, b, *, assume_a='general', t=1.0, atol=0.0, rtol=1e-6, restart_every_m=None, max_restarts=20):
    """f(t A) @ b from a Krylov space; f takes and gives a dense matrix"""
    if assume_a not in ('general', 'gen', 'hermitian', 'her'): raise ValueError(f'scipy.sparse.linalg.funm_multiply_krylov does not recognize assume_a = {assume_a!r}.')
    A = aslinearoperator(A); b = _fl(b); n = b.size
    if n != A.shape[1]: raise ValueError(f'shapes of A {A.shape} and b {tuple(b.shape)} are incompatible')
    beta = _nrm(b); cx = _cplx(b) or A.dtype.kind == 'c'
    if beta == 0: return b
    m = min(restart_every_m or min(20, n), n); T = 'complex128' if cx else 'float64'; H = np.zeros((0, 0), dtype=T); v = (b / beta).astype(T); y = np.zeros(n, dtype=T); link = 0.0
    for _ in range(max_restarts):
        V, h, subs = [v], [], []
        for j in range(m):
            w = A.matvec(V[j]).astype(T); Q = np.stack(V, axis=1); c = _H(Q) @ w; w = w - Q @ c; d = _H(Q) @ w; w = w - Q @ d; h.append(np.atleast_1d(c + d)); s = _nrm(w)
            if s <= 1e-14 * max(float(np.max(np.abs(h[-1]))), 1e-300): s = 0.0; break
            V.append(w / s); subs.append(s)
        k, o = len(h), H.shape[0]; N = np.zeros((o + k, o + k), dtype=T); N[:o, :o] = H
        for j, c in enumerate(h):
            N[o:o + c.size, o + j] = c
            if j + 1 < k: N[o + j + 1, o + j] = subs[j]
        if o: N[o, o - 1] = link
        H = N; F = _arr(f(t * H)); dy = beta * (np.stack(V[:k], axis=1) @ F[o:, 0]); y = y + dy
        if s == 0 or _nrm(dy) <= max(atol, rtol * _nrm(y)): break
        link = s; v = V[k]
    return y


__all__ = ['ArpackError', 'ArpackNoConvergence', 'LaplacianNd', 'LinearOperator', 'MatrixRankWarning', 'SuperLU', 'aslinearoperator', 'bicg', 'bicgstab', 'cg', 'cgs', 'eigs', 'eigsh', 'expm', 'expm_multiply', 'factorized', 'funm_multiply_krylov', 'gcrotmk', 'gmres', 'inv',
           'is_sptriangular', 'lgmres', 'lobpcg', 'lsmr', 'lsqr', 'matrix_power', 'minres', 'norm', 'onenormest', 'qmr', 'spbandwidth', 'spilu', 'splu', 'spsolve', 'spsolve_triangular', 'svds', 'tfqmr', 'use_solver']
