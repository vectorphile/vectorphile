"""scipy.linalg: decompositions, solvers, functions of matrices and special matrices, for real and complex numbers.
Everything is computed in double precision; float32 in gives float32 out."""
from __future__ import annotations
import builtins as _b
import functools
import itertools
import math

import vectorphile.numpy as np
from vectorphile._core import _vp_sci as _S
from vectorphile._core.complex import ComplexNDArray as _Z
from vectorphile._core.ndarray import NDArray as _N
from vectorphile.linalg import LinAlgError, _lu, _tri_nd
from vectorphile.numpy import _complex as _cx
from vectorphile.scipy._base import _in, f64 as _f64, is_tensor as _is_tensor, public as _public

_L, _EPS = np.linalg, 2.220446049250313e-16


class LinAlgWarning(RuntimeWarning):
    """A matrix is so close to singular that the result may be inaccurate"""


def _is_c(a): return a.dtype.kind == 'c'
def _z(a): return a if _is_c(a) else _Z.from_real(a, 'complex128')
def _h(a): return a.conj().swapaxes(-1, -2) if _is_c(a) else a.swapaxes(-1, -2)
def _mat(a, square=False):
    a = _f64(a)
    if a.ndim != 2: raise ValueError(f'expected a matrix, got shape {a.shape}')
    if square and a.shape[0] != a.shape[1]: raise ValueError(f'expected a square matrix, got shape {a.shape}')
    return a.contiguous()
def _finite(*arrays):
    for a in arrays:
        if not bool(np.isfinite(a.real).all() and (not _is_c(a) or np.isfinite(a.imag).all())): raise ValueError('array must not contain infs or NaNs')
def _real_if(a, tol=1000 * _EPS):
    """A complex result without an imaginary part, as real numbers"""
    return a.real if _is_c(a) and (a.size == 0 or float(np.abs(a.imag).max()) <= tol * _b.max(1.0, float(np.abs(a.real).max()))) else a
def _eye_like(a, n=None): return np.eye(n or a.shape[0], dtype=a.dtype)
def _size(a): return float(np.abs(a).max()) if a.size else 0.0
def _fro(a): return float(np.sqrt((np.abs(a) ** 2).sum()))
def _buf(z): return _cx._pack(_z(z).contiguous())


# ── products, norms and basic solvers ──────────────────────────────
def norm(a, ord=None, axis=None, keepdims=False, check_finite=True): return _L.norm(_f64(a), ord, axis, keepdims)
def det(a, overwrite_a=False, check_finite=True): r = _L.det(_mat(a, True)); return r if isinstance(r, complex) else float(r)
def inv(a, overwrite_a=False, check_finite=True, assume_a=None, lower=False): return _L.inv(_mat(a, True))


def solve(a, b, lower=False, overwrite_a=False, overwrite_b=False, check_finite=True, assume_a=None, transposed=False):
    """x with a x = b; assume_a ('sym', 'her', 'pos', 'diagonal', 'lower triangular', ...) says which part of a is read"""
    a, b, kind = _mat(a, True), _f64(b), {'positive definite': 'pos', 'symmetric': 'sym', 'hermitian': 'her', 'general': 'gen', 'tridiagonal': 'gen', 'banded': 'gen', None: 'gen'}.get(assume_a, assume_a)
    if check_finite: _finite(a, b)
    if a.shape[0] != b.shape[0]: raise ValueError(f'shapes {a.shape} and {b.shape} do not fit')
    if kind in ('sym', 'her', 'pos'):
        t = np.tril(a, -1) if lower else np.triu(a, 1); a = t + (t.swapaxes(0, 1) if kind == 'sym' else _h(t)) + np.diag(np.diag(a) if kind == 'sym' or not _is_c(a) else np.diag(a).real)
    if kind in ('upper triangular', 'lower triangular'): return solve_triangular(a, b, 1 if transposed else 0, kind[0] == 'l')
    if kind == 'diagonal': d = np.diag(a); return b / (d if b.ndim == 1 else d.reshape(-1, 1))
    if transposed: a = a.swapaxes(0, 1)
    if kind == 'pos': return cho_solve(cho_factor(a, True), b)
    return _solve(a, b)


def _solve(a, b):
    if b.size == 0: return b
    if _is_c(a) or _is_c(b): return _cx._solve(_z(a).contiguous(), _z(b).contiguous())
    x = _L.solve(a.contiguous(), (b.reshape(-1, 1) if b.ndim == 1 else b).contiguous()); return x.reshape(-1) if b.ndim == 1 else x


def solve_triangular(a, b, trans=0, lower=False, unit_diagonal=False, overwrite_b=False, check_finite=True):
    a, b = _mat(a, True), _f64(b); a = np.tril(a) if lower else np.triu(a)
    if unit_diagonal: a = a - np.diag(np.diag(a)) + np.eye(a.shape[0])
    if trans in (1, 'T'): a, lower = a.swapaxes(0, 1), not lower
    elif trans in (2, 'C'): a, lower = _h(a), not lower
    if bool((np.diag(a) == 0).any()): raise LinAlgError(f'singular matrix: resolution failed at diagonal {int(np.argmax(np.diag(a) == 0))}')
    if _is_c(a) or _is_c(b): return _solve(a, b)
    x = _tri_nd(a.contiguous(), (b.reshape(-1, 1) if b.ndim == 1 else b).contiguous(), not lower); return x.reshape(-1) if b.ndim == 1 else x


def _band_solve(rows, l, u, B):
    """Gaussian elimination with row exchanges on banded rows (lists that start at column i - l)"""
    n, w = len(rows), 2 * l + u + 1; rows = [r + [0.0] * (w - len(r)) for r in rows]           # room for the fill of exchanges
    for i in range(_b.min(l, n)): rows[i] = rows[i][l - i:] + [0.0] * (l - i)                  # the first rows start at column 0
    act = list(range(n)); out = [None] * n
    for j in range(n):
        last = _b.min(n, j + l + 1); p = _b.max(range(j, last), key=lambda i: abs(rows[act[i]][0])); act[j], act[p] = act[p], act[j]; r = rows[act[j]]; d = r[0]
        if d == 0: raise LinAlgError('singular matrix')
        y = B[act[j]]; out[j] = (r, y)
        for i in range(j + 1, last):
            q = rows[act[i]]; f = q[0] / d
            if f: rows[act[i]] = [x - f * v for x, v in zip(q[1:], r[1:])] + [0.0]; B[act[i]] = [x - f * v for x, v in zip(B[act[i]], y)]
            else: rows[act[i]] = q[1:] + [0.0]
    X = [None] * n
    for j in range(n - 1, -1, -1):
        r, y = out[j]
        for k in range(1, _b.min(w, n - j)):
            c = r[k]
            if c: y = [a - c * b for a, b in zip(y, X[j + k])]
        X[j] = [v / r[0] for v in y]
    return X


def solve_banded(l_and_u, ab, b, overwrite_ab=False, overwrite_b=False, check_finite=True):
    """x with a x = b for a matrix given by its diagonals: ab[u + i - j, j] = a[i, j]"""
    (l, u), ab, b = l_and_u, _mat(ab), _f64(b); n = ab.shape[1]
    if check_finite: _finite(ab, b)
    if l + u + 1 != ab.shape[0]: raise ValueError(f'invalid values for the number of lower and upper diagonals: l+u+1 ({l + u + 1}) does not equal ab.shape[0] ({ab.shape[0]})')
    if b.shape[0] != n: raise ValueError('shapes of ab and b are not compatible')
    A = ab.tolist(); rows = [[A[u + i - j][j] if 0 <= j < n else 0.0 for j in range(i - l, i + u + 1)] for i in range(n)]
    return np.array(_band_solve(rows, l, u, b.reshape(n, -1).tolist())).reshape(b.shape)


def _band_full(ab, lower, unsym=False):
    """The Hermitian band matrix as (l, u) form"""
    ab = _mat(ab); u = ab.shape[0] - 1; n = ab.shape[1]; full = np.zeros((2 * u + 1, n), dtype=ab.dtype)
    for k in range(u + 1):
        d = ab[k, :n - k] if lower else ab[u - k, k:]                                          # the k-th diagonal: below when lower, else above
        c = d.conj() if _is_c(ab) else d; full[u - k, k:] = c if lower else d; full[u + k, :n - k] = d if lower else c
    return full, u


def solveh_banded(ab, b, overwrite_ab=False, overwrite_b=False, lower=False, check_finite=True): return cho_solve_banded((cholesky_banded(ab, lower=lower), lower), b)
def cholesky_banded(ab, overwrite_ab=False, lower=False, check_finite=True):
    """The Cholesky factor of a positive definite band matrix, in the same band form"""
    ab = _mat(ab); w, n = ab.shape; A = ab.tolist(); cj = (lambda v: v.conjugate()) if _is_c(ab) else (lambda v: v)
    cols = [[(A[k][j] if lower else cj(A[w - 1 - k][j + k])) if j + k < n else 0.0 for k in range(w)] for j in range(n)]
    for j in range(n):
        c = cols[j]; d = c[0].real
        if not d > 0: raise LinAlgError(f'{j + 1}-th leading minor not positive definite')
        d = math.sqrt(d); c = cols[j] = [v / d for v in c]; c[0] = d
        for k in range(1, _b.min(w, n - j)):
            f = cj(c[k])
            if f: t = cols[j + k]; cols[j + k] = [t[i] - (c[k + i] * f if k + i < w else 0.0) for i in range(w)]
    out = [[0.0] * n for _ in range(w)]
    for j in range(n):
        for k in range(_b.min(w, n - j)):
            if lower: out[k][j] = cols[j][k]
            else: out[w - 1 - k][j + k] = cj(cols[j][k])
    return np.array(out).astype(ab.dtype)


def cho_solve_banded(cb_and_lower, b, overwrite_b=False, check_finite=True):
    (cb, lower), b = cb_and_lower, _f64(b); cb = _mat(cb); w, n = cb.shape; A = cb.tolist(); cj = (lambda v: v.conjugate()) if _is_c(cb) else (lambda v: v)
    cols = [[(A[k][j] if lower else cj(A[w - 1 - k][j + k])) if j + k < n else 0.0 for k in range(w)] for j in range(n)]; X = b.reshape(n, -1).tolist()
    for j in range(n):
        c = cols[j]; X[j] = y = [v / c[0] for v in X[j]]
        for k in range(1, _b.min(w, n - j)):
            f = c[k]
            if f: X[j + k] = [a - f * v for a, v in zip(X[j + k], y)]
    for j in range(n - 1, -1, -1):
        y, c = X[j], cols[j]
        for k in range(1, _b.min(w, n - j)):
            f = cj(c[k])
            if f: y = [a - f * v for a, v in zip(y, X[j + k])]
        X[j] = [v / c[0] for v in y]
    return np.array(X).reshape(b.shape)


def _toeplitz_parts(cr):
    if isinstance(cr, tuple): c, r = _f64(cr[0]).reshape(-1), _f64(cr[1]).reshape(-1)
    else: c = _f64(cr).reshape(-1); r = c.conj() if _is_c(c) else c
    return c, r


def solve_toeplitz(c_or_cr, b, check_finite=True):
    """x with T x = b by Levinson's recursion, in n^2 steps"""
    c, r = _toeplitz_parts(c_or_cr); b = _f64(b); n = c.shape[0]
    if b.shape[0] != n: raise ValueError('incompatible dimensions')
    B = b.reshape(n, -1); cplx = _is_c(c) or _is_c(r) or _is_c(B); t = np.concatenate([r[1:][::-1], c])                  # t[n - 1 + k] is the diagonal k below the main one
    if cplx: t, B = _z(t), _z(B)
    num = (lambda v: complex(v)) if cplx else float; t0 = num(t[n - 1])
    if t0 == 0: raise LinAlgError('singular principal minor')
    f = np.full((1,), 1 / t0, dtype=t.dtype); g = f; x = B[:1] / t0; zero = np.zeros((1,), dtype=t.dtype); zr = np.zeros((1, B.shape[1]), dtype=t.dtype)
    for k in range(1, n):
        row = t[n - 1 + 1:n - 1 + k + 1][::-1]; top = t[n - 1 - k:n - 1][::-1]                                        # T[k, :k] and T[0, 1:k + 1]
        ef, eg = num((row * f).sum()), num((top * g).sum()); d = 1 - ef * eg
        if d == 0: raise LinAlgError('singular principal minor')
        f0, g0 = np.concatenate([f, zero]), np.concatenate([zero, g]); f, g = (f0 - g0 * ef) / d, (g0 - f0 * eg) / d
        e = B[k:k + 1] - row.reshape(1, -1) @ x; x = np.concatenate([x, zr]) + g.reshape(-1, 1) @ e
    return x.reshape(b.shape)


def matmul_toeplitz(c_or_cr, x, check_finite=False, workers=None):
    """T x by Fourier transforms"""
    c, r = _toeplitz_parts(c_or_cr); x = _f64(x); X = x.reshape(x.shape[0], -1); m, n = c.shape[0], r.shape[0]
    if X.shape[0] != n: raise ValueError('incompatible dimensions')
    p = 1 << (m + n - 1).bit_length(); col = np.concatenate([c, np.zeros((p - m - n + 1,)), r[1:][::-1]]) if n > 1 else np.concatenate([c, np.zeros((p - m,))])
    y = np.fft.ifft(np.fft.fft(_z(col)).reshape(-1, 1) * np.fft.fft(_z(np.concatenate([X, np.zeros((p - n, X.shape[1]))])), axis=0), axis=0)[:m]
    return (y if _is_c(c) or _is_c(r) or _is_c(x) else y.real.copy()).reshape((m, *x.shape[1:]))


def solve_circulant(c, b, singular='raise', tol=None, caxis=-1, baxis=0, outaxis=0):
    c, b = np.moveaxis(_f64(c), caxis, -1), np.moveaxis(_f64(b), baxis, -1); f = np.fft.fft(_z(c)); m = f.abs(); tol = tol if tol is not None else float(m.max()) * c.shape[-1] * _EPS; bad = m <= tol
    if bool(bad.any()):
        if singular != 'lstsq': raise LinAlgError('near singular circulant matrix.')
        f = _Z(np.where(bad, 1.0, f.real), np.where(bad, 0.0, f.imag))
    q = np.fft.fft(_z(b)) / f; q = q * (~bad).astype('float64') if bool(bad.any()) else q; x = np.fft.ifft(q)
    return np.moveaxis(x if _is_c(c) or _is_c(b) else x.real.copy(), -1, outaxis)


def lstsq(a, b, cond=None, overwrite_a=False, overwrite_b=False, check_finite=True, lapack_driver=None):
    """(x, residues, rank, singular values) of the least squares problem"""
    a, b = _mat(a), _f64(b); m, n = a.shape
    if m != b.shape[0]: raise ValueError(f'shape mismatch: a and b should have the same number of rows ({m} != {b.shape[0]}).')
    u, s, vh = svd(a, False); cut = (cond if cond is not None else _EPS * _b.max(m, n)) * (float(s[0]) if s.size else 0.0); rank = int((s > cut).sum())
    B = b.reshape(m, -1); x = _h(vh[:rank]) @ ((_h(u[:, :rank]) @ B) / s[:rank].reshape(-1, 1)); d = a @ x - B
    res = (np.abs(d) ** 2).sum(axis=0) if rank == n and m > n else np.zeros((0,)); shape = (n, *b.shape[1:])
    return x.reshape(shape), (float(res[0]) if b.ndim == 1 and res.size else res), rank, s if lapack_driver != 'gelsy' else None


def pinv(a, atol=None, rtol=None, return_rank=False, check_finite=True):
    a = _mat(a); u, s, vh = svd(a, False); top = float(s[0]) if s.size else 0.0; atol = atol or 0.0; rtol = rtol if rtol is not None else (_b.max(a.shape) * _EPS if atol == 0 else 0.0)
    k = int((s > atol + rtol * top).sum()); r = _h(vh[:k]) @ (_h(u[:, :k]) / s[:k].reshape(-1, 1)); return (r, k) if return_rank else r


def pinvh(a, atol=None, rtol=None, lower=True, return_rank=False, check_finite=True):
    a = _mat(a, True); w, v = eigh(a, lower=lower); m = np.abs(w); atol = atol or 0.0; rtol = rtol if rtol is not None else (a.shape[0] * _EPS if atol == 0 else 0.0)
    ok = m > atol + rtol * _size(w); r = (v * np.where(ok, 1 / np.where(ok, w, 1.0), 0.0)) @ _h(v); return (r, int(ok.sum())) if return_rank else r


# ── decompositions ─────────────────────────────────────────────────
def cholesky(a, lower=False, overwrite_a=False, check_finite=True):
    a = _mat(a, True)
    if check_finite: _finite(a)
    a = np.tril(a) if lower else _h(np.triu(a)); a = a + _h(np.tril(a, -1)); c = _cx._cholesky(a) if _is_c(a) else _L.cholesky(a.contiguous()); return c if lower else _h(c)
def cho_factor(a, lower=False, overwrite_a=False, check_finite=True): return cholesky(a, lower), lower
def cho_solve(c_and_lower, b, overwrite_b=False, check_finite=True):
    (c, low), b = c_and_lower, _f64(b); return solve_triangular(c, solve_triangular(c, b, 0 if low else 2, low), 2 if low else 0, low)


def _lu_parts(a):
    """(LU in one matrix, the row that ends at each place) of a square or rectangular matrix"""
    m, n = a.shape
    if m == n and n and not _is_c(a):
        f, p, _, _ = _lu(a); F = _N(f, (n, n), None, a.dtype); perm = list(range(n))
        for i, j in enumerate(_N(p, (n,), None, np.dtype('int64')).tolist()): perm[i], perm[j] = perm[j], perm[i]
        return F, perm
    a, perm = a.copy(), list(range(m))
    for j in range(_b.min(m, n)):
        i = j + int(np.argmax(np.abs(a[j:, j])))
        if i != j: a[[i, j]] = a[[j, i]].copy(); perm[i], perm[j] = perm[j], perm[i]
        d = a[j, j]
        if d == 0 or j + 1 >= m: continue
        a[j + 1:, j] = a[j + 1:, j] / d
        if j + 1 < n: a[j + 1:, j + 1:] = a[j + 1:, j + 1:] - a[j + 1:, j:j + 1] @ a[j:j + 1, j + 1:]
    return a, perm


def lu(a, permute_l=False, overwrite_a=False, check_finite=True, p_indices=False):
    """(P, L, U) with a = P L U; with permute_l (P L, U); with p_indices P is an index"""
    a = _mat(a); m, n = a.shape; k = _b.min(m, n); F, perm = _lu_parts(a); L = np.tril(F[:, :k], -1) + np.eye(m, k); U = np.triu(F[:k]); at = np.argsort(np.array(perm, dtype='int64')).astype('int32')
    if permute_l: return L[at], U
    return (at if p_indices else np.eye(m)[at], L, U)


def lu_factor(a, overwrite_a=False, check_finite=True):
    a = _mat(a)
    if check_finite: _finite(a)
    F, perm = _lu_parts(a); now, piv = list(range(a.shape[0])), []
    for i in range(_b.min(a.shape)): j = now.index(perm[i], i); piv.append(j); now[i], now[j] = now[j], now[i]
    return F, np.array(piv, dtype='int32')


def lu_solve(lu_and_piv, b, trans=0, overwrite_b=False, check_finite=True):
    (F, piv), b = lu_and_piv, _f64(b); F = _f64(F); perm = list(range(F.shape[0]))
    if F.shape[0] != b.shape[0]: raise ValueError(f'shapes of LU {F.shape} and b {b.shape} are incompatible')
    for i, j in enumerate(np.asarray(_in(piv)).tolist()): perm[i], perm[j] = perm[j], perm[i]
    at = np.array(perm, dtype='int64')
    if trans == 0: return solve_triangular(F, solve_triangular(F, b[at], 0, True, True))
    return solve_triangular(F, solve_triangular(F, b, trans), trans, True, True)[np.argsort(at)]


def ldl(A, lower=True, hermitian=True, overwrite_a=False, check_finite=True):
    """(factor, d, perm) with A = factor d factor^H for a symmetric matrix that need not be positive definite (Bunch and Kaufman's pivots)"""
    a = _mat(A, True); n = a.shape[0]; herm = hermitian and _is_c(a); H = _h if herm else (lambda m: m.swapaxes(0, 1))
    if not lower:                                                                              # the same with rows and columns in reverse
        r = np.arange(n - 1, -1, -1); f, d, p = ldl(np.triu(a)[r][:, r], True, hermitian); return f[r][:, r], d[r][:, r], np.array([n - 1 - i for i in p.tolist()][::-1], dtype='int64')
    lo = np.tril(a, -1); a = lo + H(lo) + np.diag(np.diag(a).real if herm else np.diag(a)); mag = (lambda z: np.abs(z.real) + np.abs(z.imag)) if _is_c(a) else np.abs; one = lambda z: abs(z.real) + abs(z.imag); L = _eye_like(a); D = np.zeros((n, n), dtype=a.dtype); perm = list(range(n)); k, alpha = 0, (1 + math.sqrt(17)) / 8

    def swap(i, j):
        if i == j: return
        a[[i, j]] = a[[j, i]].copy(); a[:, [i, j]] = a[:, [j, i]].copy(); L[[i, j], :k] = L[[j, i], :k].copy(); perm[i], perm[j] = perm[j], perm[i]
    while k < n:
        c = mag(a[k + 1:, k]); top = float(c.max()) if k + 1 < n else 0.0; akk = one(a[k, k]); s = 1
        if _b.max(akk, top) == 0: k += 1; continue
        if akk < alpha * top:
            r = k + 1 + int(np.argmax(c)); row = mag(a[r, k:]).copy(); row[r - k] = 0.0; big = float(row.max())
            if akk * big >= alpha * top * top: pass
            elif one(a[r, r]) >= alpha * big: swap(k, r)
            else: swap(k + 1, r); s = 2
        e = k + s; P = a[k:e, k:e].copy(); D[k:e, k:e] = P
        if e < n: W = a[e:, k:e].copy(); M = _solve(P.swapaxes(0, 1), W.swapaxes(0, 1)).swapaxes(0, 1); L[e:, k:e] = M; a[e:, e:] = a[e:, e:] - M @ H(W)
        k = e
    p = np.argsort(np.array(perm, dtype='int64')); return L[p], D, np.array(perm, dtype='int64')


def qr(a, overwrite_a=False, lwork=None, mode='full', pivoting=False, check_finite=True):
    """(Q, R), with pivoting (Q, R, P): a[:, P] = Q R. mode: 'full', 'economic', 'r'"""
    a = _mat(a); m, n = a.shape
    if mode not in ('full', 'qr', 'r', 'economic', 'raw'): raise ValueError("Mode argument should be one of ['full', 'r', 'economic', 'raw']")
    if mode == 'raw': raise NotImplementedError("qr(mode='raw') returns LAPACK's own storage, which is not used here")
    P = ()
    if pivoting:
        w, order = a.copy(), list(range(n))
        for k in range(_b.min(m, n)):
            s = (np.abs(w[k:, k:]) ** 2).sum(axis=0); j = k + int(np.argmax(s > float(s.max()) * (1 - 1e-12)))
            if j != k: w[:, [k, j]] = w[:, [j, k]].copy(); order[k], order[j] = order[j], order[k]
            x = w[k:, k:k + 1].copy(); t = _fro(x)
            if t == 0: break
            x0 = x[0, 0]; x[0, 0] = x0 + t * (x0 / abs(x0) if x0 else 1.0); w[k:, k:] = w[k:, k:] - x @ ((_h(x) @ w[k:, k:]) * (2 / _fro(x) ** 2))
        P = (np.array(order, dtype='int32'),); a = a[:, P[0]]
    if mode == 'r': r = _L.qr(a, mode='r'); return (np.concatenate([r, np.zeros((m - r.shape[0], n), dtype=r.dtype)]) if r.shape[0] < m else r, *P)
    q, r = _L.qr(a.contiguous(), mode='reduced' if mode == 'economic' else 'complete'); return (q, r, *P)


def rq(a, overwrite_a=False, lwork=None, mode='full', check_finite=True):
    """(R, Q) with a = R Q"""
    a = _mat(a); m, n = a.shape; q, r = qr(_h(a[::-1]), mode='full' if mode != 'economic' else 'economic'); R = _h(r)[::-1, ::-1]; Q = _h(q)[::-1]
    return R.contiguous() if mode == 'r' else (R.contiguous(), Q.contiguous())


def qr_multiply(a, c, mode='right', pivoting=False, conjugate=False, overwrite_a=False, overwrite_c=False):
    c = _f64(c); q, *rest = qr(a, mode='economic', pivoting=pivoting); q = q.conj() if conjugate and _is_c(q) else q
    if mode == 'left': return (q @ c, *rest)
    return ((c.reshape(1, -1) @ q).reshape(-1) if c.ndim == 1 else c @ q, *rest)


def qr_insert(Q, R, u, k, which='row', rcond=None, overwrite_qru=False, check_finite=True):
    a, u = _f64(Q) @ _f64(R), _f64(u); eco = Q.shape[0] != Q.shape[1]; at = np.asarray(k); u = u.reshape(1, -1) if u.ndim == 1 and which == 'row' else u.reshape(-1, 1) if u.ndim == 1 else u; ax = 0 if which == 'row' else 1
    k = int(at); k = k + a.shape[ax] if k < 0 else k; b = np.concatenate([a[:k], u, a[k:]], 0) if ax == 0 else np.concatenate([a[:, :k], u, a[:, k:]], 1); return qr(b, mode='economic' if eco else 'full')
def qr_delete(Q, R, k, p=1, which='row', overwrite_qr=False, check_finite=True):
    a = _f64(Q) @ _f64(R); eco = Q.shape[0] != Q.shape[1]; ax = 0 if which == 'row' else 1; k = k + a.shape[ax] if k < 0 else k; return qr(np.delete(a, slice(k, k + p), ax), mode='economic' if eco else 'full')
def qr_update(Q, R, u, v, overwrite_qruv=False, check_finite=True):
    u, v = _f64(u), _f64(v); u, v = (u.reshape(-1, 1), v.reshape(-1, 1)) if u.ndim == 1 else (u, v); return qr(_f64(Q) @ _f64(R) + u @ _h(v), mode='economic' if Q.shape[0] != Q.shape[1] else 'full')


def svd(a, full_matrices=True, compute_uv=True, overwrite_a=False, check_finite=True, lapack_driver='gesdd'):
    a = _mat(a)
    if check_finite: _finite(a)
    if _is_c(a): return _cx._svd(a, full_matrices, compute_uv)
    r = _L.svd(a, full_matrices=full_matrices); return tuple(r) if compute_uv else r[1]
def svdvals(a, overwrite_a=False, check_finite=True): return svd(a, False, False)
def diagsvd(s, M, N): s = _f64(s); r = np.zeros((M, N), dtype=s.dtype); k = s.shape[0]; r[:k, :k] = np.diag(s); return r
def orth(A, rcond=None): a = _mat(A); u, s, _ = svd(a, False); return u[:, :int((s > (_EPS * _b.max(a.shape) if rcond is None else rcond) * _size(s)).sum())]
def null_space(A, rcond=None, overwrite_a=False, check_finite=True, lapack_driver='gesdd'): a = _mat(A); _, s, vh = svd(a, True); return _h(vh[int((s > (_EPS * _b.max(a.shape) if rcond is None else rcond) * _size(s)).sum()):])
def polar(a, side='right'):
    """(U, P) with a = U P (right) or a = P U (left), P positive semidefinite"""
    w, s, vh = svd(a, False); return w @ vh, (_h(vh) * s) @ vh if side == 'right' else (w * s) @ _h(w)
def subspace_angles(A, B):
    qa, qb = orth(_mat(A)), orth(_mat(B)); m = _h(qa) @ qb; c = svdvals(m); qa, qb = (qa, qb) if qa.shape[1] >= qb.shape[1] else (qb, qa); s = np.clip(svdvals(qb - qa @ (_h(qa) @ qb)), -1.0, 1.0)
    big = np.concatenate([c, np.zeros((_b.max(0, s.shape[0] - c.shape[0]),))])[::-1][:s.shape[0]]; return np.where(big ** 2 >= 0.5, np.arcsin(s), np.arccos(np.clip(big, -1.0, 1.0)))
def orthogonal_procrustes(A, B, check_finite=True):
    a, b = _mat(A), _mat(B)
    if a.shape != b.shape: raise ValueError(f'the shapes of A and B differ ({a.shape} vs {b.shape})')
    u, w, vt = svd(_h(_h(b) @ a), False); return u @ vt, float(w.sum())


def hessenberg(a, calc_q=False, overwrite_a=False, check_finite=True):
    """H (and Q) with a = Q H Q^H and H zero below the first subdiagonal"""
    a = _mat(a, True).copy(); n = a.shape[0]; q = _eye_like(a)
    for k in range(n - 2):
        x = a[k + 1:, k:k + 1].copy(); s = _fro(x)
        if s == 0 or _fro(x[1:]) == 0: continue
        x0 = x[0, 0]; x[0, 0] = x0 + s * (x0 / abs(x0) if x0 else 1.0); f = 2 / _fro(x) ** 2; xh = _h(x)
        a[k + 1:, k:] = a[k + 1:, k:] - x @ ((xh @ a[k + 1:, k:]) * f); a[:, k + 1:] = a[:, k + 1:] - ((a[:, k + 1:] @ x) * f) @ xh; q[:, k + 1:] = q[:, k + 1:] - ((q[:, k + 1:] @ x) * f) @ xh
    a = np.triu(a, -1); return (a, q) if calc_q else a


def _schur_real(a):
    n = a.shape[0]; h, v = bytearray(a.contiguous().tobytes()), bytearray(8 * n * n)
    if n: _S.schur(n, h, v, 0)
    return np.frombuffer(h, dtype='float64').reshape(n, n), np.frombuffer(v, dtype='float64').reshape(n, n)
_SORT = {'lhp': lambda w: w.real < 0, 'rhp': lambda w: w.real >= 0, 'iuc': lambda w: abs(w) <= 1, 'ouc': lambda w: abs(w) > 1}


def schur(a, output='real', lwork=None, overwrite_a=False, sort=None, check_finite=True):
    """(T, Z) with a = Z T Z^H, T upper (quasi-)triangular; with sort also the number of eigenvalues put first"""
    a = _mat(a, True)
    if check_finite: _finite(a)
    if output not in ('real', 'complex', 'r', 'c'): raise ValueError("argument must be 'real', or 'complex'")
    cplx = _is_c(a) or output[0] == 'c'; t, z = _cx.schur(_z(a)) if cplx else _schur_real(a)
    if sort is None: return t, z
    pick = _SORT[sort] if isinstance(sort, str) else sort; tc, zc = (t, z) if cplx else rsf2csf(t, z)
    ok = [bool(pick(w)) for w in np.diag(tc).tolist()]; k = _b.sum(ok); n = len(ok)
    if k in (0, n) or all(ok[:k]): return t, z, k
    I = np.eye(n, dtype='complex128'); T, Q, U, V = _buf(tc), _buf(I), _buf(I), _buf(I)
    for target in range(k):                                                                    # bring the chosen ones up by exchanges of neighbours
        j = ok.index(True, target)
        for i in range(j - 1, target - 1, -1): _S.ztri(3, n, n, T, Q, U, V, i)
        ok.insert(target, ok.pop(j))
    w = zc @ _cx._unpack(V, (n, n))
    if cplx: w, _ = _cx._qr(w); t = _h(w) @ _z(a) @ w; return np.triu(t), w, k
    first = w[:, :k]; u, _, _ = svd(np.concatenate([first.real, first.imag], 1), True)           # a real basis of the chosen subspace, then each half on its own
    m = u.T @ a @ u; t1, z1 = _schur_real(m[:k, :k]); t2, z2 = _schur_real(m[k:, k:]); r = np.zeros((n, n)); r[:k, :k] = t1; r[k:, k:] = t2; r[:k, k:] = z1.T @ m[:k, k:] @ z2
    return r, u @ block_diag(z1, z2), k


def rsf2csf(T, Z, check_finite=True):
    """A real Schur form made complex and fully triangular"""
    t, z = _z(_mat(T)), _z(_mat(Z)); s, v = _cx.schur(t); return s, z @ v


def cdf2rdf(w, v):
    """Complex eigenvalues and vectors of a real matrix as real 2 x 2 blocks"""
    w, v = _z(_f64(w)), _z(_f64(v)); n = w.shape[-1]; D, V = np.diag(w.real), v.real.copy(); i = 0; W = w.tolist()
    while i < n:
        if W[i].imag == 0: i += 1; continue
        D[i, i + 1], D[i + 1, i] = W[i].imag, -W[i].imag; V[:, i + 1] = v.imag[:, i]; i += 2
    return D, V


def _pair(a, b): return _buf(a), _buf(b), bytearray(16 * a.shape[0] ** 2), bytearray(16 * a.shape[0] ** 2)
def _qz(a, b):
    n = a.shape[0]; bufs = _pair(a, b)
    if n and _S.ztri(2, n, n, *bufs): raise LinAlgError('the eigenvalues did not converge')
    return bufs


def _real_qz(a, b, bufs):
    """The same subspaces with real bases: conjugate pairs become 2 x 2 blocks"""
    n = a.shape[0]; get = lambda i: _cx._unpack(bufs[i], (n, n)); small = 1e-10; sizes = []; i = 0
    while i < n:
        S, T = np.diag(get(0)).tolist(), np.diag(get(1)).tolist(); off = lambda j, s=S, t=T: abs((s[j] * t[j].conjugate()).imag) > small * _b.max(abs(s[j]) * abs(t[j]), 1e-300)
        if not off(i): sizes.append(1); i += 1; continue
        if i + 1 >= n: raise LinAlgError('the pair has no real Schur form')
        gap = lambda j: abs(S[j] * T[i].conjugate() - S[i].conjugate() * T[j]) / _b.max(abs(T[j]) * abs(T[i]), 1e-300); j = _b.min(range(i + 1, n), key=gap)
        for k in range(j - 1, i, -1): _S.ztri(3, n, n, *bufs, k)
        sizes.append(2); i += 2

    def basis(Q):
        out = np.zeros((n, 0)); c = 0
        for s in sizes:
            m = Q[:, c:c + s]; m = np.concatenate([m.real, m.imag], 1)
            for _ in range(2): m = m - out @ (out.T @ m)
            u, _, _ = _L.svd(m, full_matrices=False); u = u[:, :s]; u = u - out @ (out.T @ u); u, _ = _L.qr(u); out = np.concatenate([out, u], 1); c += s
        return out
    V = basis(get(3)); Q = basis(get(2)); S, T = Q.T @ a @ V, Q.T @ b @ V; c = 0
    for s in sizes:
        if s == 2: r, z = rq(T[c:c + 2, c:c + 2]); T[:, c:c + 2] = T[:, c:c + 2] @ z.T; S[:, c:c + 2] = S[:, c:c + 2] @ z.T; V[:, c:c + 2] = V[:, c:c + 2] @ z.T
        c += s
    T = np.triu(T); S = np.triu(S, -1); c = 0
    for s in sizes:
        c += s
        if c < n: S[c, c - 1] = 0.0
    sign = np.where(np.diag(T) < 0, -1.0, 1.0); return S * sign, T * sign, Q, V * sign


def qz(A, B, output='real', lwork=None, sort=None, overwrite_a=False, overwrite_b=False, check_finite=True):
    """(AA, BB, Q, Z) with A = Q AA Z^H and B = Q BB Z^H, both upper triangular (AA with 2 x 2 blocks for output='real')"""
    if sort is not None: raise ValueError('The sort input of qz() has to be None: use ordqz')
    a, b = _mat(A, True), _mat(B, True)
    if a.shape != b.shape: raise ValueError('Array dimensions must match')
    bufs = _qz(a, b); return _real_qz(a, b, bufs) if output[0] == 'r' and not (_is_c(a) or _is_c(b)) else tuple(_cx._unpack(m, a.shape) for m in bufs)


def ordqz(A, B, sort='lhp', output='real', overwrite_a=False, overwrite_b=False, check_finite=True):
    """qz with the chosen eigenvalues first: (AA, BB, alpha, beta, Q, Z)"""
    a, b = _mat(A, True), _mat(B, True); bufs = _qz(a, b); n = a.shape[0]; S, T = (np.diag(_cx._unpack(m, (n, n))).tolist() for m in bufs[:2]); inf = float('inf')
    if callable(sort): ok = [bool(v) for v in np.asarray(sort(np.array(S), np.array(T))).tolist()]
    else: pick = _SORT[sort]; ok = [pick(complex(s / t)) if t else sort == 'ouc' and s != 0 for s, t in zip(S, T)]
    k = _b.sum(ok)
    for target in range(k):
        j = ok.index(True, target)
        for i in range(j - 1, target - 1, -1): _S.ztri(3, n, n, *bufs, i)
        ok.insert(target, ok.pop(j))
    al, be = (np.diag(_cx._unpack(m, (n, n))) for m in bufs[:2])
    if output[0] == 'r' and not (_is_c(a) or _is_c(b)): aa, bb, q, z = _real_qz(a, b, bufs)
    else: aa, bb, q, z = (_cx._unpack(m, (n, n)) for m in bufs)
    return aa, bb, al, be, q, z


# ── eigenvalues ────────────────────────────────────────────────────
def _unit_columns(v): return v / np.sqrt((np.abs(v) ** 2).sum(axis=0))


def eig(a, b=None, left=False, right=True, overwrite_a=False, overwrite_b=False, check_finite=True, homogeneous_eigvals=False):
    """w and the right (and left) eigenvectors of a v = w v or a v = w b v"""
    a = _mat(a, True)
    if check_finite: _finite(a)
    if b is None: w, vr = _cx._eig(_z(a)) if _is_c(a) else ((_z(_L.eigvals(a)), None) if not (left or right) else map(_z, _L.eig(a))); hw = np.stack([w, _z(np.ones(w.shape))]); vl = None
    else:
        b = _mat(b, True); n = a.shape[0]; S, T, Q, V = (_cx._unpack(m, a.shape) for m in _qz(a, b)); al, be = np.diag(S), np.diag(T); s, t = al.tolist(), be.tolist()
        w = np.array([complex(x / y) if abs(y) > n * _EPS * _size(T) else complex('inf') if x else complex('nan') for x, y in zip(s, t)], dtype='complex128'); hw = np.stack([al, be])
        def vectors(S, T, Z):
            X = np.eye(n, dtype='complex128'); small = _EPS * (_size(S) + _size(T))
            for j in range(n):
                nrm = math.hypot(abs(s[j]), abs(t[j])) or 1.0; M = S * (t[j] / nrm) - T * (s[j] / nrm)
                if j: M1 = M[:j, :j].copy(); d = np.diag(M1); M1 = M1 + np.diag(np.where(d.abs() < small, small, 0.0)); X[:j, j] = _solve(M1, -M[:j, j])
            return _unit_columns(Z @ X)
        vr = vectors(S, T, V) if right else None
        if left: r = np.arange(n - 1, -1, -1); s, t = [v.conjugate() for v in s[::-1]], [v.conjugate() for v in t[::-1]]; vl = vectors(_h(S)[r][:, r], _h(T)[r][:, r], Q[:, r])[:, r]
    if left and b is None: vl = _unit_columns(_h(_solve(vr, np.eye(a.shape[0], dtype='complex128'))))
    if b is None and not _is_c(a):                                                              # eigenvalues of a real matrix: exact conjugates, real vectors for real values
        def tidy(v):
            if v is None: return v
            p = v[np.argmax(v.abs(), axis=0), np.arange(v.shape[1])]; return v * (p.conj() / p.abs())
        small = 10 * _EPS * _b.max(_fro(a), 1e-300); im = np.where(np.abs(w.imag) < small, 0.0, w.imag); w = _Z(w.real, im); hw = np.stack([w, _z(np.ones(w.shape))]); vr, vl = tidy(vr), tidy(vl)
        if not bool(im.any()): vr, vl = (None if v is None else v.real.copy() for v in (vr, vl))
    w = hw if homogeneous_eigvals else w; return w if not (left or right) else (w, *((vl,) if left else ()), *((vr,) if right else ()))
def eigvals(a, b=None, overwrite_a=False, check_finite=True, homogeneous_eigvals=False): return eig(a, b, False, False, homogeneous_eigvals=homogeneous_eigvals)


def eigh(a, b=None, *, lower=True, eigvals_only=False, overwrite_a=False, overwrite_b=False, type=1, check_finite=True, subset_by_index=None, subset_by_value=None, driver=None):
    a = _mat(a, True); up = 'L' if lower else 'U'
    if check_finite: _finite(a)
    if b is not None:
        t = np.tril(a, -1) if lower else _h(np.triu(a, 1)); a = t + _h(t) + np.diag(np.diag(a).real); c = cholesky(b if lower else _h(_mat(b)), True)
        a = _h(solve_triangular(c, _h(solve_triangular(c, a, 0, True)), 0, True)) if type == 1 else _h(c) @ a @ c; a = (a + _h(a)) * 0.5; up = 'L'
    w, v = _cx._eigh(a, up) if _is_c(a) else _L.eigh(a, up)
    if b is not None: v = solve_triangular(c, v, 2, True) if type in (1, 2) else c @ v
    if subset_by_index is not None: lo, hi = subset_by_index; w, v = w[lo:hi + 1], v[:, lo:hi + 1]
    elif subset_by_value is not None: ok = np.nonzero((w > subset_by_value[0]) & (w <= subset_by_value[1]))[0]; w, v = w[ok], v[:, ok]
    return w if eigvals_only else (w, v)
def eigvalsh(a, b=None, *, lower=True, overwrite_a=False, overwrite_b=False, type=1, check_finite=True, subset_by_index=None, subset_by_value=None, driver=None): return eigh(a, b, lower=lower, eigvals_only=True, type=type, subset_by_index=subset_by_index, subset_by_value=subset_by_value)


def _selected(w, v, select, select_range, only):
    if select in ('v', 'value', 1): ok = np.nonzero((w > select_range[0]) & (w <= select_range[1]))[0]; w, v = w[ok], v[:, ok]
    elif select in ('i', 'index', 2): w, v = w[select_range[0]:select_range[1] + 1], v[:, select_range[0]:select_range[1] + 1]
    return w if only else (w, v)
def eig_banded(a_band, lower=False, eigvals_only=False, overwrite_a_band=False, select='a', select_range=None, max_ev=0, check_finite=True):
    f, u = _band_full(a_band, lower); n = f.shape[1]; a = np.zeros((n, n), dtype=f.dtype)
    for k in range(_b.min(u + 1, n)): d = f[u + k, :n - k]; a = a + np.diag(d, -k)
    return _selected(*eigh(a), select, select_range, eigvals_only)
def eigvals_banded(a_band, lower=False, overwrite_a_band=False, select='a', select_range=None, check_finite=True): return eig_banded(a_band, lower, True, select=select, select_range=select_range)
def eigh_tridiagonal(d, e, eigvals_only=False, select='a', select_range=None, check_finite=True, tol=0.0, lapack_driver='auto'): d, e = _f64(d), _f64(e); return _selected(*eigh(np.diag(d) + np.diag(e, 1) + np.diag(e, -1)), select, select_range, eigvals_only)
def eigvalsh_tridiagonal(d, e, select='a', select_range=None, check_finite=True, tol=0.0, lapack_driver='auto'): return eigh_tridiagonal(d, e, True, select, select_range)


def matrix_balance(A, permute=True, scale=True, separate=False, overwrite_a=False):
    """B and T with B = T^-1 A T, T diagonal (powers of two): rows and columns of about equal size"""
    a = _mat(A, True).copy(); n = a.shape[0]; s = [1.0] * n; perm = list(range(n)); lo, hi = 0, n
    def exchange(i, j):
        if i != j: a[[i, j]] = a[[j, i]].copy(); a[:, [i, j]] = a[:, [j, i]].copy(); perm[i], perm[j] = perm[j], perm[i]
    if permute:                                                                                # isolated eigenvalues: to the end, then to the front
        again = True
        while again and hi > 1:
            again = False
            for i in range(hi - 1, -1, -1):
                r = np.abs(a[i, :hi]).tolist()
                if not any(v for j, v in enumerate(r) if j != i): exchange(i, hi - 1); hi -= 1; again = True; break
        again = True
        while again and hi - lo > 1:
            again = False
            for j in range(lo, hi):
                c = np.abs(a[lo:hi, j]).tolist()
                if not any(v for i, v in enumerate(c) if i + lo != j): exchange(j, lo); lo += 1; again = True; break
    going = scale
    while going:
        going = False
        for i in range(lo, hi):
            c, r = _fro(a[lo:hi, i]), _fro(a[i, lo:hi])
            if c == 0 or r == 0: continue
            f, g, t = 1.0, r / 2, c + r
            while c < g: f *= 2; c *= 2; g /= 2; r /= 2
            g = c / 2
            while g >= r: f /= 2; c /= 2; g /= 2; r *= 2
            if c + r < 0.95 * t: s[i] *= f; a[i] = a[i] / f; a[:, i] = a[:, i] * f; going = True
    if separate: return a, (np.array(s), np.array(perm, dtype='int64'))
    T = np.zeros((n, n)); T[np.array(perm, dtype='int64'), np.arange(n)] = np.array(s); return a, T


# ── functions of matrices ──────────────────────────────────────────
_PADE = {3: (120., 60., 12., 1.), 5: (30240., 15120., 3360., 420., 30., 1.), 7: (17297280., 8648640., 1995840., 277200., 25200., 1512., 56., 1.),
         9: (17643225600., 8821612800., 2075673600., 302702400., 30270240., 2162160., 110880., 3960., 90., 1.),
         13: (64764752532480000., 32382376266240000., 7771770303897600., 1187353796428800., 129060195264000., 10559470521600., 670442572800., 33522128640., 1323241920., 40840800., 960960., 16380., 182., 1.)}
_THETA = ((3, 1.495585217958292e-2), (5, 2.539398330063230e-1), (7, 9.504178996162932e-1), (9, 2.097847961257068))


def _norm1(a): return float(np.abs(a).sum(axis=0).max()) if a.size else 0.0
def expm(A):
    """e^A by Pade's approximation with scaling and squaring; also for stacks of matrices"""
    a = _f64(A)
    if a.ndim < 2 or a.shape[-1] != a.shape[-2]: raise LinAlgError('Last 2 dimensions of the array must be square')
    if a.ndim > 2: return np.stack([expm(m) for m in a.reshape((-1, *a.shape[-2:]))]).reshape(a.shape)
    n, I, one = a.shape[0], _eye_like(a), _norm1(a)
    if n == 0: return a
    m, s = 13, 0
    for k, t in _THETA:
        if one <= t: m = k; break
    if m == 13 and one > 4.25: s = _b.max(0, math.ceil(math.log2(one / 4.25))); a = a / 2.0 ** s
    c = _PADE[m]; a2 = a @ a
    if m == 13: a4 = a2 @ a2; a6 = a4 @ a2; u = a @ (a6 @ (a6 * c[13] + a4 * c[11] + a2 * c[9]) + a6 * c[7] + a4 * c[5] + a2 * c[3] + I * c[1]); v = a6 @ (a6 * c[12] + a4 * c[10] + a2 * c[8]) + a6 * c[6] + a4 * c[4] + a2 * c[2] + I * c[0]
    else:
        u, v, p = I * c[1], I * c[0], I
        for k in range(2, m + 1, 2): p = p @ a2; v = v + p * c[k]; u = u + p * c[k + 1]
        u = a @ u
    r = _solve(v - u, v + u)
    for _ in range(s): r = r @ r
    return r


def expm_frechet(A, E, method=None, compute_expm=True, check_finite=True):
    """e^A and its derivative in the direction E"""
    a, e = _mat(A, True), _mat(E, True); n = a.shape[0]; r = expm(np.concatenate([np.concatenate([a, e], 1), np.concatenate([np.zeros((n, n), dtype=a.dtype), a], 1)], 0)); f = r[:n, n:].copy(); return (r[:n, :n].copy(), f) if compute_expm else f
def expm_cond(A, check_finite=True):
    a = _mat(A, True); n = a.shape[0]; cols = []
    for j, i in itertools.product(range(n), range(n)): e = np.zeros((n, n)); e[i, j] = 1.0; cols.append(expm_frechet(a, e, compute_expm=False).swapaxes(0, 1).reshape(-1))
    return float(svdvals(np.stack(cols, 1))[0]) * _fro(a) / _fro(expm(a))


def _tri_c(a):
    """The complex Schur form; a real matrix keeps real eigenvalues exactly real, so that roots and logarithms of negative ones are the principal ones"""
    t, v = _cx.schur(_z(a))
    if not _is_c(a) and t.shape[0]: i = np.arange(t.shape[0]); d = np.diag(t); t[i, i] = _Z(d.real, np.where(np.abs(d.imag) <= 100 * _EPS * _b.max(_size(t), 1e-300), 0.0, d.imag))
    return t, v
def _sqrt_tri(t):
    b = _buf(t); bad = _S.ztri(1, t.shape[0], t.shape[0], b) if t.shape[0] else 0; return _cx._unpack(b, t.shape), bad


def sqrtm(A, disp=None, blocksize=None):
    """The principal square root of a matrix"""
    a = _f64(A)
    if a.ndim > 2: return np.stack([sqrtm(m) for m in a.reshape((-1, *a.shape[-2:]))]).reshape(a.shape)
    a = _mat(a, True); t, v = _tri_c(a); r, bad = _sqrt_tri(t)
    if bad: import warnings; warnings.warn('Matrix is singular. The result might be inaccurate or the array might not have a square root.', RuntimeWarning, 2)
    r = v @ r @ _h(v); r = r if _is_c(a) else _real_if(r); return (r, _fro(r @ r - a) / _b.max(_fro(a), 1e-300)) if disp is False else r


def _log_tri(t):
    """The logarithm of an upper triangular matrix: square roots until it is close to 1, then an integral by Gauss's rule"""
    n, s, I = t.shape[0], 0, np.eye(t.shape[0]); r = t
    if bool((np.diag(t).abs() == 0).any()): raise LinAlgError('the logarithm of a singular matrix does not exist')
    while _norm1(r - I) > 0.25 and s < 100: r, _ = _sqrt_tri(r); s += 1
    x, w = _gauss(10); d = r - I; out = np.zeros((n, n), dtype='complex128')
    for xi, wi in zip(x, w): out = out + _solve(I + d * xi, d) * wi
    out = np.triu(out) * 2.0 ** s; i = np.arange(n); p = np.log(np.diag(t)); m = t - np.diag(np.diag(t)); out[i, i] = p if n else out[i, i]
    for k in range(n - 1):                                                                     # the first diagonal exactly where that is well defined
        a, b = complex(t[k, k]), complex(t[k + 1, k + 1])
        if a == b: out[k, k + 1] = complex(m[k, k + 1]) / a
    return out


@functools.lru_cache(maxsize=None)
def _gauss(m):
    k = np.arange(1, m).astype('float64'); b = k / np.sqrt(4 * k * k - 1); x, v = _L.eigh(np.diag(b, 1) + np.diag(b, -1)); return tuple(((x + 1) / 2).tolist()), tuple((v[0] ** 2).tolist())


def logm(A, disp=True):
    """The principal logarithm of a matrix"""
    a = _mat(A, True); t, v = _tri_c(a); r = v @ _log_tri(t) @ _h(v); r = r if _is_c(a) else _real_if(r); return r if disp else (r, _norm1(expm(r) - a) / _b.max(_norm1(a), 1e-300))


def fractional_matrix_power(A, t):
    a = _mat(A, True)
    if float(t).is_integer(): return _L.matrix_power(a, int(t))
    w = math.floor(t); f = t - w
    if t < 0 or w: whole = _L.matrix_power(a, w); part = fractional_matrix_power(a, f); return whole @ part
    s, v = _tri_c(a); d = np.diag(s)
    if bool((d.abs() == 0).any()):
        if _size(s - np.diag(d)) > 1e-12 * _b.max(_size(s), 1e-300): raise LinAlgError('a singular matrix has no such power')
        r = v @ np.diag(d ** f) @ _h(v)
    else: r = v @ expm(_log_tri(s) * f) @ _h(v)
    return r if _is_c(a) else _real_if(r)


def _by_exp(A, f):
    a = _mat(A, True); r = f(a); return r if _is_c(a) or not _is_c(r) else r.real.copy()
def cosm(A): return _by_exp(A, lambda a: (expm(_z(a) * 1j) + expm(_z(a) * -1j)) * 0.5 if _is_c(a) else expm(_z(a) * 1j).real.copy())
def sinm(A): return _by_exp(A, lambda a: (expm(_z(a) * 1j) - expm(_z(a) * -1j)) * -0.5j if _is_c(a) else expm(_z(a) * 1j).imag.copy())
def tanm(A): return _by_exp(A, lambda a: _solve(cosm(a), sinm(a)))
def coshm(A): return _by_exp(A, lambda a: (expm(a) + expm(-a)) * 0.5)
def sinhm(A): return _by_exp(A, lambda a: (expm(a) - expm(-a)) * 0.5)
def tanhm(A): return _by_exp(A, lambda a: _solve(coshm(a), sinhm(a)))


def funm(A, func, disp=True):
    """Any function of a matrix, from its values at the eigenvalues (Parlett's recurrence)"""
    a = _mat(A, True); t, v = _tri_c(a); n = t.shape[0]; d = np.diag(t); T = t.tolist(); w = d.tolist(); vals = func(d); vals = _z(np.asarray(vals)).tolist(); F = [[0j] * n for _ in range(n)]; low = float('inf')
    for i in range(n): F[i][i] = vals[i]
    for p in range(1, n):
        for i in range(n - p):
            j = i + p; s = T[i][j] * (F[j][j] - F[i][i]) + _b.sum(T[i][k] * F[k][j] - F[i][k] * T[k][j] for k in range(i + 1, j)); den = w[j] - w[i]; low = _b.min(low, abs(den)); F[i][j] = s / den if den else s
    r = v @ np.array(F, dtype='complex128').reshape(n, n) @ _h(v); r = r if _is_c(a) else _real_if(r); err = _b.min(1.0, _b.max(_EPS, _EPS / low * _norm1(np.triu(t, 1)))) if low > 0 else 1.0; return r if disp else (r, err)


def signm(A, disp=True):
    a = _mat(A, True); w, v = _cx._eig(_z(a)); s = _solve(_h(v), _h(v * np.sign(np.where(np.abs(w.real) < 1e-13 * _b.max(_size(w), 1e-300), 0.0, w.real)))); r = _h(s); r = r if _is_c(a) else _real_if(r, 1e-8); return r if disp else (r, _norm1(r @ r - _eye_like(r)))
def cossin(X, p=None, q=None, separate=False, swap_sign=False, compute_u=True, compute_vh=True):
    """The cosine-sine decomposition of an orthogonal matrix whose upper left block is p x q"""
    if isinstance(X, (tuple, list)) and len(X) == 4: a11, a12, a21, a22 = map(_mat, X); p, q = a11.shape; x = np.concatenate([np.concatenate([a11, a12], 1), np.concatenate([a21, a22], 1)], 0)
    else: x = _mat(X, True)
    m = x.shape[0]
    if not (p and q and 0 < p < m and 0 < q < m): raise ValueError(f'invalid p={p}, q={q}, 0<p<{m} and 0<q<{m}')
    r = _b.min(p, m - p, q, m - q); n11, n12, n21, n22 = _b.min(p, q) - r, _b.min(p, m - q) - r, _b.min(m - p, q) - r, _b.min(m - p, m - q) - r
    u1, c, v1h = svd(x[:p, :q]); k = c.shape[0]; b = x[p:, :q] @ _h(v1h); u, _ = np.zeros((0, 0)), 0                       # x21 V1 has orthogonal columns of lengths s
    s = np.sqrt((np.abs(b) ** 2).sum(axis=0)); lead = c[n11:n11 + r] if n11 + r <= k else c[:0]; th = np.arctan2(s[n11:n11 + r], lead); cc, ss = np.diag(np.cos(th)), np.diag(np.sin(th)); dt = x.dtype
    D = np.zeros((m, m), dtype='float64'); sg = -1.0 if not swap_sign else 1.0; one = np.eye
    D[:n11, :n11] = one(n11); D[n11:n11 + r, n11:n11 + r] = cc; o = p + n22; D[o:o + r, n11:n11 + r] = -sg * ss; D[o + r:o + r + n21, n11 + r:n11 + r + n21] = -sg * one(n21)
    D[p:p + n22, q:q + n22] = one(n22); D[n11:n11 + r, q + n22:q + n22 + r] = sg * ss; D[o:o + r, q + n22:q + n22 + r] = cc; D[n11 + r:n11 + r + n12, q + n22 + r:q + n22 + r + n12] = sg * one(n12)
    def complete(cols, at, size):                                                               # an orthogonal matrix with the given columns at the given places
        g = np.zeros((size, size), dtype=dt); rest = [i for i in range(size) if i not in at]; fill = null_space(_h(cols)) if cols.shape[1] else _eye_like(g)
        if at: g[:, at] = cols
        if rest: g[:, rest] = fill[:, :len(rest)]
        return g
    at, cols = [], []
    for i in range(r + n21):
        if float(s[n11 + i]) > 1e-8: at.append(n22 + i); cols.append(b[:, n11 + i:n11 + i + 1] * (-sg / float(s[n11 + i])))
    u2 = complete(np.concatenate(cols, 1) if cols else np.zeros((m - p, 0), dtype=dt), at, m - p); U = block_diag(u1, u2)
    w = _h(U) @ x[:, q:]; E = D[:, q:]; v2h, _, zz = svd(_h(E).astype(dt) @ w); v2h = v2h @ zz; V = block_diag(v1h, v2h)
    if not separate: return U, D.astype(dt) if _is_c(x) else D, V
    return (u1, u2), th, (v1h, v2h)


# ── matrix equations ───────────────────────────────────────────────
def solve_sylvester(a, b, q):
    """x with a x + x b = q"""
    a, b, q = _mat(a, True), _mat(b, True), _mat(q); m, n = a.shape[0], b.shape[0]; ra, u = _tri_c(a); rb, v = _tri_c(b); f = _buf(_h(u) @ _z(q) @ v)
    if _S.ztri(0, m, n, _buf(ra), _buf(rb), f): raise LinAlgError('the equation has no unique solution')
    x = u @ _cx._unpack(f, (m, n)) @ _h(v); return x if _is_c(a) or _is_c(b) or _is_c(q) else x.real.copy()
def solve_continuous_lyapunov(a, q): a = _mat(a, True); return solve_sylvester(a, _h(a), q)
def solve_lyapunov(a, q): return solve_continuous_lyapunov(a, q)
def solve_discrete_lyapunov(a, q, method=None):
    """x with a x a^H - x + q = 0"""
    a, q = _mat(a, True), _mat(q, True); n = a.shape[0]
    if method == 'direct' or method is None and n < 10: ac = a.conj() if _is_c(a) else a; return _solve(np.eye(n * n) - np.kron(a, ac), q.reshape(-1)).reshape(n, n)
    I = np.eye(n); ah = _h(a); g = _L.inv(ah + I); b = (ah - I) @ g; c = _L.inv(a + I) @ q @ g * 2; return solve_sylvester(_h(b), b, -c)


def _riccati(a, b, q, r, e, s):
    a, b, q, r = _mat(a, True), _mat(b), _mat(q, True), _mat(r, True); ei = None
    if e is not None: ei = _L.inv(_mat(e, True)); a, b = ei @ a, ei @ b
    f = _solve(r, np.concatenate([_h(b), _h(_mat(s))], 1) if s is not None else _h(b)); n = a.shape[0]; g = b @ f[:, :n]
    if s is not None: k = f[:, n:]; q = q - _mat(s) @ k; a = a - b @ k
    return a, (g + _h(g)) * 0.5, (q + _h(q)) * 0.5, (lambda x: x if ei is None else _h(ei) @ x @ ei)
def solve_continuous_are(a, b, q, r, e=None, s=None, balanced=True):
    """x of the continuous-time algebraic Riccati equation"""
    a, g, q, back = _riccati(a, b, q, r, e, s); n = a.shape[0]; h = np.concatenate([np.concatenate([a, -g], 1), np.concatenate([-q, -_h(a)], 1)], 0); _, z, k = schur(h, 'complex' if _is_c(h) else 'real', sort='lhp')
    if k != n: raise LinAlgError('Failed to find a finite solution.')
    u, l = z[:n, :n], z[n:, :n]
    if 1 / _L.cond(u) < _EPS: raise LinAlgError('Failed to find a finite solution.')
    x = _h(_solve(_h(u), _h(l))); return back((x + _h(x)) * 0.5)


def solve_discrete_are(a, b, q, r, e=None, s=None, balanced=True):
    """x of the discrete-time algebraic Riccati equation, by doubling"""
    a, g, h, back = _riccati(a, b, q, r, e, s); I = _eye_like(a)
    for _ in range(60):
        w = _solve(I + g @ h, np.concatenate([a, g], 1)); n = a.shape[0]; wa, wg = w[:, :n], w[:, n:]; d = _h(a) @ h @ wa; g = g + a @ wg @ _h(a); a = a @ wa; h = h + d; g, h = (g + _h(g)) * 0.5, (h + _h(h)) * 0.5
        if not math.isfinite(_fro(h)): break
        if _fro(d) <= 1e-15 * _b.max(_fro(h), 1e-300): return back(h)
    raise LinAlgError('Failed to find a finite solution.')


# ── special matrices ───────────────────────────────────────────────
def _grid(m, n): return np.arange(m).reshape(-1, 1), np.arange(n).reshape(1, -1)
def _keep(v): a = np.asarray(_in(v)); return a.reshape(-1)
def toeplitz(c, r=None): c = _keep(c); r = _keep(r) if r is not None else c.conj() if _is_c(c) else c; i, j = _grid(c.shape[0], r.shape[0]); return np.concatenate([r[1:][::-1], c])[i - j + r.shape[0] - 1]
def hankel(c, r=None): c = _keep(c); r = _keep(r) if r is not None else np.zeros_like(c); i, j = _grid(c.shape[0], r.shape[0]); return np.concatenate([c, r[1:]])[i + j]
def circulant(c): c = _keep(c); i, j = _grid(c.shape[0], c.shape[0]); return c[(i - j) % c.shape[0]]
def companion(a):
    a = _f64(a).reshape(-1)
    if a.shape[0] < 2 or a[0] == 0: raise ValueError('the polynomial needs at least two coefficients, the first of them not zero')
    n = a.shape[0] - 1; m = np.zeros((n, n), dtype=a.dtype); m[0] = -a[1:] / a[0]; i = np.arange(n - 1); m[i + 1, i] = 1.0 + 0 * i; return m
def fiedler(a): a = _keep(a); return np.abs(a.reshape(-1, 1) - a.reshape(1, -1))
def fiedler_companion(a):
    a = _f64(a).reshape(-1); a = a / a[0]; n = a.shape[0] - 1; c = np.zeros((n, n), dtype=a.dtype); v = a.tolist()
    c[0, 0] = -v[1]
    for i in range(0, n, 2):
        if i: c[i, i - 1] = -v[i + 1]
        if i + 1 < n: c[i, i + 1] = -v[i + 2]; c[i + 1, _b.max(i - 1, 0)] = 1.0
        if i + 2 < n: c[i, i + 2] = 1.0
    return c
def leslie(f, s): f, s = _f64(f).reshape(-1), _f64(s).reshape(-1); n = f.shape[0]; m = np.zeros((n, n)); m[0] = f; i = np.arange(n - 1); m[i + 1, i] = s; return m
def hadamard(n, dtype=int):
    if n < 1 or n & (n - 1): raise ValueError('n must be an positive integer, and n must be a power of 2')
    h = np.ones((1, 1), dtype='int64' if dtype is int else dtype)
    while h.shape[0] < n: h = np.concatenate([np.concatenate([h, h], 1), np.concatenate([h, -h], 1)], 0)
    return h
def helmert(n, full=False): i, j = _grid(n, n); i, j = i.astype('float64'), j.astype('float64'); k = np.maximum(i, 1.0); h = np.where(i == 0, 1 / math.sqrt(n), np.where(j < i, 1.0, np.where(j == i, -i, 0.0)) / np.sqrt(k * (k + 1))); return h if full else h[1:]
def hilbert(n): i, j = _grid(n, n); return 1.0 / (i + j + 1)
def _ints(rows, exact): top = _b.max((abs(v) for r in rows for v in r), default=0); return np.array(rows, dtype='int64') if exact and top < 2 ** 63 else np.array([[float(v) for v in r] for r in rows], dtype='float64')
def invhilbert(n, exact=False):
    C = math.comb; r = [[(-1) ** (i + j) * (i + j + 1) * C(n + i, n - j - 1) * C(n + j, n - i - 1) * C(i + j, i) ** 2 for j in range(n)] for i in range(n)]; return _ints(r, exact)
def pascal(n, kind='symmetric', exact=True): f = {'symmetric': lambda i, j: math.comb(i + j, i), 'lower': math.comb, 'upper': lambda i, j: math.comb(j, i)}[kind]; return _ints([[f(i, j) for j in range(n)] for i in range(n)], exact)
def invpascal(n, kind='symmetric', exact=True):
    if kind == 'symmetric': f = lambda i, j: (-1) ** (i + j) * _b.sum(math.comb(k, i) * math.comb(k, j) for k in range(_b.max(i, j), n))
    else: f = {'lower': lambda i, j: (-1) ** (i + j) * math.comb(i, j), 'upper': lambda i, j: (-1) ** (i + j) * math.comb(j, i)}[kind]
    return _ints([[f(i, j) for j in range(n)] for i in range(n)], exact)
def dft(n, scale=None): i, j = _grid(n, n); t = (i * j % n).astype('float64') * (-2 * math.pi / n); s = {None: 1.0, 'sqrtn': math.sqrt(n), 'n': float(n)}[scale]; return _Z(np.cos(t) / s, np.sin(t) / s)
def convolution_matrix(a, n, mode='full'):
    a = _keep(a); m = a.shape[0]
    if n <= 0 or m == 0: raise ValueError('n must be a positive integer and a must not be empty')
    z = np.zeros((n - 1,), dtype=a.dtype); i, j = _grid(m + n - 1, n); k = i - j; full = np.concatenate([a, z, z, z[:1]])[np.where((k >= 0) & (k < m), k, m)] if n > 1 else a.reshape(-1, 1)
    if mode == 'full': return full
    size = _b.max(m, n) if mode == 'same' else _b.max(m, n) - _b.min(m, n) + 1; o = (m + n - 1 - size) // 2; return full[o:o + size].copy()
def block_diag(*arrs):
    ms = [m if m.ndim == 2 else m.reshape(1, -1) for m in (np.asarray(_in(a)) for a in arrs or ([],))]; dt = functools.reduce(np.promote_types, [m.dtype for m in ms]); r = np.zeros((_b.sum(m.shape[0] for m in ms), _b.sum(m.shape[1] for m in ms)), dtype=dt); i = j = 0
    for m in ms:
        if m.size: r[i:i + m.shape[0], j:j + m.shape[1]] = m
        i += m.shape[0]; j += m.shape[1]
    return r
def khatri_rao(a, b): a, b = np.asarray(_in(a)), np.asarray(_in(b)); return (a.reshape(a.shape[0], 1, -1) * b.reshape(1, b.shape[0], -1)).reshape(-1, a.shape[1])
def clarkson_woodruff_transform(input_matrix, sketch_size, seed=None):
    a = _mat(input_matrix); g = seed if hasattr(seed, 'integers') else np.random.default_rng(seed); m = a.shape[0]; s = np.zeros((sketch_size, m)); s[g.integers(0, sketch_size, m), np.arange(m)] = g.integers(0, 2, m).astype('float64') * 2 - 1; return s @ a


def _symmetry(a, atol, rtol, conj):
    a = np.asarray(_in(a))
    if a.ndim < 2 or a.shape[-1] != a.shape[-2]: raise ValueError('Input array must be square')
    t = _h(a) if conj else a.swapaxes(-1, -2)
    if not atol and not rtol: return bool((a == t).all())
    d = a.astype('complex128' if _is_c(a) else 'float64'); return _fro(d - (_h(d) if conj else d.swapaxes(-1, -2))) / 2 <= _b.max(atol or 0.0, (rtol or 0.0) * _fro(d))
def issymmetric(a, atol=None, rtol=None): return _symmetry(a, atol, rtol, False)
def ishermitian(a, atol=None, rtol=None): return _symmetry(a, atol, rtol, True)
def bandwidth(a):
    a = np.asarray(_in(a)); i, j = np.nonzero(a != 0); d = i - j; return (_b.max(0, int(d.max())), _b.max(0, -int(d.min()))) if d.size else (0, 0)


# ── types and stacks ───────────────────────────────────────────────
_STACKS = 'det inv solve lstsq pinv pinvh cholesky cho_factor lu lu_factor ldl qr rq svd svdvals orth null_space polar hessenberg schur qz eig eigvals eigh eigvalsh logm fractional_matrix_power cosm sinm tanm coshm sinhm tanhm signm funm matrix_balance'.split()
def _single(v): return v.astype('float32') if v.dtype == 'float64' else v.astype('complex64') if v.dtype == 'complex128' else v
def _shrink(r): return _single(r) if isinstance(r, (_N, _Z)) else type(r)(map(_shrink, r)) if type(r) in (tuple, list) else r
def _pile(rs):
    r = rs[0]
    if type(r) is tuple: return tuple(_pile([x[i] for x in rs]) for i in range(len(r)))
    return r if r is None or type(r) is bool else np.stack([np.asarray(x) for x in rs])


def _wrap(f, name):
    stack = name in _STACKS
    @functools.wraps(f)
    def g(*args, **kw):
        kinds = [v.dtype for v in args if hasattr(v, 'dtype') and hasattr(v, 'ndim')]; one = bool(kinds) and all(str(d).split('.')[-1] in ('float32', 'complex64', 'float16', 'bfloat16') for d in kinds)
        a = args[0] if args else None
        if stack and getattr(a, 'ndim', 2) > 2:
            a = np.asarray(_in(a)); lead = a.shape[:-2]; rest = list(args[1:]); two = name in ('solve', 'lstsq', 'qz', 'eig', 'eigh', 'eigvals', 'eigvalsh') and rest and hasattr(rest[0], 'ndim')
            b = np.asarray(_in(rest[0])) if two else None; own = b is not None and b.ndim > 2; b = b.reshape((-1, *b.shape[len(lead):])) if own else b; a = a.reshape((-1, *a.shape[-2:]))
            r = _pile([f(a[i], *((b[i] if own else b, *rest[1:]) if two else rest), **kw) for i in range(a.shape[0])]); back = lambda v: v.reshape((*lead, *v.shape[1:])) if isinstance(v, (_N, _Z)) else v; r = tuple(map(back, r)) if type(r) is tuple else back(r)
        else: r = f(*args, **kw)
        return _shrink(r) if one else r
    return g


__all__ = _public(globals())
for _n in __all__:
    if type(globals()[_n]).__name__ == 'function': globals()[_n] = _wrap(globals()[_n], _n)
__all__ += ['LinAlgError']
