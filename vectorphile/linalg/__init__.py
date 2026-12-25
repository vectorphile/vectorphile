"""Linear algebra on vectorphile's own kernels.

Every function takes one matrix or a stack of matrices (any leading axes) and is differentiable. The factorisations
run in double precision; results come back in the type of the input. Shapes and conventions follow torch.linalg.
"""
import array as _array
import math
from functools import lru_cache

from vectorphile._core._load import C as _C
from vectorphile._core.complex import ComplexNDArray
from vectorphile._core.ndarray import NDArray, _prod, array, empty, eye, full, zeros
from vectorphile.core.engine import record, wrap
from vectorphile.core.ops import _F32, _F64, _I64, _mt, _nd, broadcast_shapes, cat, stack
from vectorphile.core.tensor import Tensor

inf = math.inf


class LinAlgError(ValueError):
    """A matrix is singular, not positive definite, or an iteration did not converge."""


# ── moving between tensors and the kernels ────────────────────────────────────
# The functions _v_... give the gradient of the input from that of the result. For second derivatives they get tensors, and take the
# factors of the matrix from the differentiable functions of this module, so that these are differentiated as well.

def _matrix(x, name, square=False):
    d = _nd(x)
    if d.ndim < 2: raise ValueError(f"{name} needs a matrix, got shape {tuple(d.shape)}")
    if square and d.shape[-1] != d.shape[-2]: raise ValueError(f"{name} needs square matrices, got shape {tuple(d.shape)}")
    return d if d.dtype.is_floating_point else d.astype(_F32)


def _f64(d): return _C.cast(d, _F64)._get_buf()                 # the elements in C order as new doubles, free to be overwritten
def _zeros(n, dtype=_F64): return zeros((n,), dtype)._get_buf()
def _doubles(buf, shape): return NDArray(buf, tuple(shape), None, _F64)
def _out(buf, shape, like): return _doubles(buf, shape).astype(like.dtype)
def _run(op, a, b, c, cnt, m, n, k=0): return _C.linalg(op, a, b, c, cnt, m, n, k)


@lru_cache(maxsize=32)
def _eye(n, batch, dtype): return _C.expand(eye(n, dtype=dtype), tuple(batch) + (n, n))
def _unit(d): return _eye(d.shape[-1], tuple(d.shape[:-2]), d.dtype)


def _lu(d):
    n, cnt = d.shape[-1], _prod(d.shape[:-2]); a, p, s = _f64(d), _zeros(n * cnt, _I64), _zeros(2 * cnt)
    ok = _run(0, a, p, s, cnt, 0, n) if n and cnt else [1] * cnt
    if not n: s = _array.array('d', [1.0, 0.0] * cnt)
    return a, p, s, ok


def _lu_apply(a, p, ok, n, b, cnt, what):
    """X with A X = B; b (cnt, n, k) holds doubles and is overwritten."""
    if not all(ok): raise LinAlgError(f"{what}: the matrix is singular")
    k = len(b) // (n * cnt) if n and cnt else 0
    if k: _run(1, a, p, b, cnt, 0, n, k)
    return b


def _solve_nd(d, b, what='solve'):
    """d (..., n, n) and b (..., n, k) with the same leading axes"""
    a, p, _, ok = _lu(d)
    return _out(_lu_apply(a, p, ok, d.shape[-1], _f64(b), _prod(d.shape[:-2]), what), b.shape, b)


def _inv_nd(d, what='inv'): return _solve_nd(d, _unit(d), what)
def _inv(x): return inv(x) if isinstance(x, Tensor) else _inv_nd(x)


# ── determinants, inverses, systems ───────────────────────────────────────────

def det(a: Tensor) -> Tensor:
    d = _matrix(a, 'det', True); s = _lu(d)[2]
    r = array([0.0 if s[i] == 0 else s[i] * _exp(s[i + 1]) for i in range(0, len(s), 2)], _F64).reshape(d.shape[:-2]).astype(d.dtype)
    return record(r, (a,), _v_det, (d, r, all(s[::2])))


def _v_det(g, a, r, regular):
    one = tuple(r.shape) + (1, 1); g = g.reshape(one)
    return g * r.reshape(one) * _mt(_inv(a)) if regular else g * _cofactors(_nd(a))


def _exp(x):
    try: return math.exp(x)
    except OverflowError: return inf


def _cofactors(d):
    """The gradient of det, valid for singular matrices: det(U) det(V) U diag(products of the other values) Vh"""
    u, s, vh = _svd_nd(d, False); n = s.shape[-1]
    p = [[_prod(r[:i] + r[i + 1:]) for i in range(n)] for r in s.reshape((-1, n)).tolist()]
    q = array(p, _F64).astype(d.dtype).reshape(s.shape[:-1] + (1, n))
    sign = array(list(_lu(u @ vh)[2][::2]), _F64).astype(d.dtype).reshape(s.shape[:-1] + (1, 1))
    return sign * ((u * q) @ vh)


def slogdet(a: Tensor):
    """(sign, log|det|)"""
    d = _matrix(a, 'slogdet', True); batch = d.shape[:-2]; s = _lu(d)[2]
    return wrap(_out(s[::2], batch, d)), record(_out(s[1::2], batch, d), (a,), _v_slogdet, (d,))


def _v_slogdet(g, a): return g.reshape(tuple(g.shape) + (1, 1)) * _mt(_inv(a))


def logdet(a: Tensor) -> Tensor:
    s, l = slogdet(a)
    return l + s.log()


def inv(a: Tensor) -> Tensor:
    r = _inv_nd(_matrix(a, 'inv', True)); return record(r, (a,), _v_inv, (r,))


def _v_inv(g, r): t = _mt(r); return -(t @ g @ t)


def _solver(a, b, run, back, name):
    """Shared shape handling: b may be a vector (or a stack of vectors), and leading axes broadcast."""
    d, e = _matrix(a, name, True), _nd(b); e = e if e.dtype is d.dtype else e.astype(d.dtype); n = d.shape[-1]
    vec = e.ndim == 1 or (d.ndim > 2 and e.shape == d.shape[:-1]); eb = e.reshape(e.shape + (1,)) if vec else e
    if eb.ndim < 2 or eb.shape[-2] != n: raise ValueError(f"{name}: a matrix of shape {tuple(d.shape)} does not fit a right side of shape {tuple(e.shape)}")
    batch = broadcast_shapes(d.shape[:-2], eb.shape[:-2]); X = run(_C.expand(d, batch + (n, n)), _C.expand(eb, batch + eb.shape[-2:]))
    r = X.reshape(X.shape[:-1]) if vec else X; return record(r, (a, b), _v_solver, (d, r, back, tuple(X.shape), bool(vec)))


def _v_solver(g, a, x, back, shape, vec):
    batch = shape[:-2] + tuple(a.shape[-2:]); x, g = x.reshape(shape), g.reshape(shape)
    if tuple(a.shape) != batch: a = a.expand(batch) if isinstance(a, Tensor) else _C.expand(a, batch)
    gb = back(a, g); return -(gb @ _mt(x)), gb.reshape(shape[:-1]) if vec else gb


def solve(a: Tensor, b: Tensor) -> Tensor:
    """X with a @ X = b"""
    return _solver(a, b, _solve_nd, _back_solve, 'solve')


def _back_solve(a, g): return solve(_mt(a), g) if isinstance(a, Tensor) or isinstance(g, Tensor) else _solve_nd(_mt(a), g)


def _tri_nd(d, b, upper):
    """X with d X = b for triangular d; an upper triangle is turned round into a lower one"""
    n, cnt = d.shape[-1], _prod(d.shape[:-2]); k = b.shape[-1]
    if not (n and cnt and k): return b
    flip = (Ellipsis, slice(None, None, -1), slice(None, None, -1)); rows = (Ellipsis, slice(None, None, -1), slice(None))
    x, y = (_f64(d[flip]), _f64(b[rows])) if upper else (_f64(d), _f64(b))
    if not _doubles(x, (cnt, n * n))[:, ::n + 1].all(): raise LinAlgError("solve_triangular: the matrix is singular")
    _run(3, x, None, y, cnt, 0, n, k); r = _out(y, b.shape, b)
    return r[rows].copy() if upper else r


def _tri(d, b, upper): return solve_triangular(d, b, upper=upper) if isinstance(d, Tensor) or isinstance(b, Tensor) else _tri_nd(d, b, upper)


@lru_cache(maxsize=32)
def _mask(m, n, upper, dtype):
    i, j = _C.arange(m, 0, 1, _I64).reshape((m, 1)), _C.arange(n, 0, 1, _I64); return (i <= j if upper else i >= j).astype(dtype)


def _triangle(d, upper): return d * _mask(d.shape[-2], d.shape[-1], upper, d.dtype)
def _strict(d): return _triangle(d, False) - _diag_part(d)
def _diag_part(d): return d * _eye(d.shape[-1], (), d.dtype)


def solve_triangular(a: Tensor, b: Tensor, *, upper: bool) -> Tensor:
    """X with a @ X = b, reading only one triangle of a"""
    a = a if isinstance(a, Tensor) else wrap(a); t = record(_triangle(_matrix(a, 'solve_triangular', True), upper), (a,), _triangle, (upper,))
    return _solver(t, b if isinstance(b, Tensor) else wrap(b), lambda D, E: _tri_nd(D, E, upper), lambda D, g: _tri(_mt(D), g, not upper), 'solve_triangular')


def lu_factor(a: Tensor):
    """(LU, pivots) for lu_solve; pivots count from 1 as in LAPACK."""
    d = _matrix(a, 'lu_factor', True); f, p, _, _ = _lu(d); F = _out(f, d.shape, d)
    return record(F, (a,), _v_lu, (F, p)), wrap(NDArray(p, d.shape[:-1], None, _I64) + 1)


def _permutation(p, n, cnt):
    """The order of the rows after the exchanges p, for every matrix"""
    out = []
    for c in range(cnt):
        q = list(range(n))
        for i in range(n): j = int(p[c * n + i]); q[i], q[j] = q[j], q[i]
        out.append(q)
    return array(out, _I64)


def _v_lu(g, F, p):                                             # P^T L^-T (tril(L^T g, -1) + triu(g U^T)) U^-T
    n = F.shape[-1]; batch = tuple(F.shape[:-2]); L = _strict(F) + _eye(n, (), F.dtype); U = _triangle(F, True)
    x = _strict(_mt(L) @ _strict(g)) + _triangle(_triangle(g, True) @ _mt(U), True)
    x = _tri(_mt(L), _mt(_tri(U, _mt(x), True)), True); q = _permutation(p, n, _prod(batch)); back = q.argsort(-1)
    if not batch: return x[back.reshape(-1)]
    return x.reshape((-1, n, n))[_C.arange(q.shape[0], 0, 1, _I64).reshape((-1, 1)), back].reshape(batch + (n, n))


def lu_solve(LU, pivots, b=None) -> Tensor:
    """X with A @ X = b, from lu_factor(A): lu_solve(LU, pivots, b) or lu_solve((LU, pivots), b)"""
    if b is None: (LU, pivots), b = LU, pivots
    d = _matrix(LU, 'lu_solve', True); n = d.shape[-1]; batch = d.shape[:-2]; vec = b.ndim == 1 or (batch and tuple(b.shape) == d.shape[:-1])
    if not _doubles(_f64(d), (_prod(batch), n * n))[:, ::n + 1].all(): raise LinAlgError("lu_solve: the matrix is singular")
    q = _permutation((_nd(pivots).reshape(-1) - 1).tolist(), n, _prod(batch)); e = b.unsqueeze(-1) if vec else b
    if not batch: e = e.index_select(-2, wrap(q.reshape(-1)))
    else:
        k = e.shape[-1]; e = e.expand(tuple(batch) + (n, k)).reshape((-1, n, k))
        e = e[_C.arange(q.shape[0], 0, 1, _I64).reshape((-1, 1)), q].reshape(tuple(batch) + (n, k))
    low = record(_strict(d) + _eye(n, (), d.dtype), (LU,), _strict)
    x = solve_triangular(LU, solve_triangular(low, e, upper=False), upper=True)
    return x.squeeze(-1) if vec else x


def cholesky(a: Tensor, *, upper: bool = False) -> Tensor:
    """Lower L with a = L L^T; only the lower triangle of a is read. Raises LinAlgError unless a is positive definite."""
    d = _matrix(a, 'cholesky', True); n, cnt = d.shape[-1], _prod(d.shape[:-2]); f = _f64(d)
    if n and cnt:
        bad = [-s for s in _run(2, f, None, None, cnt, 0, n) if s < 0]
        if bad: raise LinAlgError(f"cholesky: the matrix is not positive definite (leading minor {bad[0]})")
    L = _out(f, d.shape, d); r = record(L, (a,), _v_cholesky, (L,))
    return r.transpose(-2, -1) if upper else r


def _v_cholesky(g, L):                                          # L^-T phi(L^T g) L^-1, made symmetric
    t = _mt(L); p = _triangle(t @ _triangle(g, False), False); p = p - _diag_part(p) * 0.5
    x = _tri(t, p, True); x = _mt(_tri(t, _mt(x), True)); return (x + _mt(x)) * 0.5


# ── orthogonal factorisations ─────────────────────────────────────────────────

def qr(a: Tensor, mode='reduced'):
    """(Q, R) with a = Q R; mode 'reduced', 'complete' or 'r'"""
    if mode not in ('reduced', 'complete', 'r'): raise ValueError(f"qr: unknown mode {mode!r}")
    d = _matrix(a, 'qr'); m, n = d.shape[-2:]; batch, cnt = d.shape[:-2], _prod(d.shape[:-2]); k = m if mode == 'complete' else min(m, n)
    x = _f64(_mt(d)); q = _zeros(cnt * k * m)
    if m and n and cnt: _run(4, x, q, None, cnt, m, n, k)
    R = _triangle(_mt(_out(x, batch + (n, m), d))[..., :k, :], True); Q = _mt(_out(q, batch + (k, m), d)).copy()
    return wrap(Q) if mode == 'r' else record(Q, (a,), _v_q, (d, Q, R, mode)), record(R, (a,), _v_r, (d, Q, R, mode))


def _v_q(g, a, Q, R, mode): return _v_qr(g, None, a, Q, R, mode)
def _v_r(g, a, Q, R, mode): return _v_qr(None, g, a, Q, R, mode)


def _v_qr(gq, gr, a, Q, R, mode):
    m, n = a.shape[-2:]
    if mode == 'complete' and m > n: raise NotImplementedError("qr: the complete form of a tall matrix has no gradient")
    if isinstance(gq if gr is None else gr, Tensor): Q, R = qr(a, 'reduced')
    gq = Q * 0.0 if gq is None else gq; gr = R * 0.0 if gr is None else gr

    def lift(gq, R, gr):                                        # for m >= n: (gq + Q sym(M)) R^-T, M = R gr^T - gq^T Q
        M = R @ _mt(gr) - _mt(gq) @ Q; lo = _triangle(M, False)
        return _mt(_tri(R, _mt(gq + Q @ (lo + _mt(lo) - _diag_part(M))), True))
    if m >= n: return lift(gq, R, gr)
    g1, g2 = gr[..., :, :m], gr[..., :, m:]
    return _side(lift(gq + a[..., :, m:] @ _mt(g2), R[..., :, :m], g1), Q @ g2)


def _side(a, b): return cat([a if isinstance(a, Tensor) else wrap(a), b], -1) if isinstance(b, Tensor) else _nd(cat([wrap(a), wrap(b)], -1))


def _svd_nd(d, full):
    m, n = d.shape[-2:]; batch, cnt = d.shape[:-2], _prod(d.shape[:-2]); k, l = min(m, n), max(m, n); wide = m < n
    if not (k and cnt): raise ValueError("svd: the matrix is empty")
    w = _f64(d if wide else _mt(d)); v, s = _zeros(cnt * k * k), _zeros(cnt * k)      # rows of w: the k short vectors, each l long
    if full and l > k:
        ok = _run(6, w, v, s, cnt, l, k, 0); rows = zeros((cnt, l, l), _F64); rows[:, :k] = _doubles(w, (cnt, k, l))
        _run(6, rows._get_buf(), _zeros(cnt * l * l), _zeros(cnt * l), cnt, l, l, 1)     # fills the zero rows so that all are orthonormal
        big = rows.reshape(batch + (l, l)).astype(d.dtype)
    else: ok = _run(6, w, v, s, cnt, l, k, 1); big = _out(w, batch + (k, l), d)
    if not all(ok): raise LinAlgError("svd did not converge (does the matrix hold inf or nan?)")
    small, S = _out(v, batch + (k, k), d), _out(s, batch + (k,), d)
    return (_mt(small).copy(), S, big) if wide else (_mt(big).copy(), S, small)


def _singular_values(d): return _svd_nd(_matrix(d, 'norm'), False)[1]


def svd(a: Tensor, full_matrices=True):
    """(U, S, Vh) with a = U diag(S) Vh, values from largest to smallest"""
    d = _matrix(a, 'svd'); U, S, Vh = _svd_nd(d, full_matrices); keep = (d, U, S, Vh, full_matrices)
    return record(U, (a,), _v_svd_u, keep), record(S, (a,), _v_svd_s, keep), record(Vh, (a,), _v_svd_v, keep)


def _factors(g, a, U, S, Vh, full):
    """The k = min(m, n) vectors on both sides, and the values as a row and as a column"""
    k = S.shape[-1]
    if isinstance(g, Tensor): U, S, Vh = svd(a, False)
    elif full: U, Vh = U[..., :, :k], Vh[..., :k, :]
    lead = tuple(S.shape[:-1]); return U, S.reshape(lead + (1, k)), S.reshape(lead + (k, 1)), Vh, _eye(k, (), S.dtype)


def _v_svd_s(g, a, U, S, Vh, full): U, _, _, Vh, _ = _factors(g, a, U, S, Vh, full); return (U * g.reshape(tuple(g.shape[:-1]) + (1, g.shape[-1]))) @ Vh


def _v_svd_u(g, a, U, S, Vh, full):
    if full and a.shape[-2] > a.shape[-1]: raise NotImplementedError("svd: use full_matrices=False to differentiate the singular vectors")
    U, row, col, Vh, I = _factors(g, a, U, S, Vh, full); w = _mt(U) @ g
    r = U @ ((w - _mt(w)) * ((1.0 - I) / ((row - col) * (row + col) + I)) * row) @ Vh
    return r + ((g - U @ w) / row) @ Vh if a.shape[-2] > a.shape[-1] else r


def _v_svd_v(g, a, U, S, Vh, full):
    if full and a.shape[-1] > a.shape[-2]: raise NotImplementedError("svd: use full_matrices=False to differentiate the singular vectors")
    U, row, col, Vh, I = _factors(g, a, U, S, Vh, full); w = Vh @ _mt(g)
    r = U @ ((w - _mt(w)) * ((1.0 - I) / ((row - col) * (row + col) + I)) * col) @ Vh
    return r + U @ ((g - _mt(w) @ Vh) / col) if a.shape[-1] > a.shape[-2] else r


def svdvals(a: Tensor) -> Tensor: return svd(a, False)[1]


def eigh(a: Tensor, UPLO='L'):
    """(values ascending, vectors as columns) of symmetric matrices; one triangle of a is read"""
    d = _matrix(a, 'eigh', True); n, cnt = d.shape[-1], _prod(d.shape[:-2]); up = UPLO.upper() == 'U'
    lo = _triangle(d, up); z = _f64(lo + _mt(lo) - _diag_part(lo)); w = _zeros(cnt * n)
    if n and cnt and not all(_run(5, z, w, None, cnt, 0, n)): raise LinAlgError("eigh did not converge (does the matrix hold inf or nan?)")
    W, V = _out(w, d.shape[:-1], d), _mt(_out(z, d.shape, d)).copy(); keep = (d, W, V, up)
    return record(W, (a,), _v_eigh_w, keep), record(V, (a,), _v_eigh_v, keep)


def _symmetric(a, up): lo = _triangle(a, up); return lo + _mt(lo) - _diag_part(lo)


def _v_eigh_w(g, a, W, V, up):
    if isinstance(g, Tensor): W, V = eigh(_symmetric(a, up))
    return (V * g.reshape(tuple(g.shape[:-1]) + (1, g.shape[-1]))) @ _mt(V)


def _v_eigh_v(g, a, W, V, up):
    if isinstance(g, Tensor): W, V = eigh(_symmetric(a, up))
    n = a.shape[-1]; lead = tuple(W.shape[:-1]); I = _eye(n, (), W.dtype); e = W.reshape(lead + (1, n)) - W.reshape(lead + (n, 1)) + I
    r = V @ ((_mt(V) @ g) / e * (1.0 - I)) @ _mt(V); return (r + _mt(r)) * 0.5


def eigvalsh(a: Tensor, UPLO='L') -> Tensor: return eigh(a, UPLO)[0]


def eig(a: Tensor):
    """(values, vectors as columns) of general matrices, both complex. Not differentiable."""
    d = _matrix(a, 'eig', True); n, cnt = d.shape[-1], _prod(d.shape[:-2]); w, v = _zeros(2 * cnt * n), _zeros(2 * cnt * n * n)
    if n and cnt and not all(_run(7, _f64(d), w, v, cnt, 0, n)): raise LinAlgError("eig did not converge (does the matrix hold inf or nan?)")
    def pair(b, sh, f): return wrap(ComplexNDArray(*(f(_out(b[i::2], sh, d)).copy() for i in (0, 1))))
    return pair(w, d.shape[:-1], lambda x: x), pair(v, d.shape, _mt)


def eigvals(a: Tensor) -> Tensor: return eig(a)[0]


# ── least squares, rank, condition ────────────────────────────────────────────

def _eps(d): return 2.220446049250313e-16 if d.dtype is _F64 else 1.1920929e-07


def _pinv_nd(d, rcond):
    U, S, Vh = _svd_nd(d, False); tol = max(d.shape[-2:]) * _eps(d) if rcond is None else rcond
    big = S > S[..., :1] * tol; r = _C.where(big, 1.0 / _C.where(big, S, 1.0), 0.0); return (_mt(Vh) * r.reshape(r.shape[:-1] + (1, r.shape[-1]))) @ _mt(U)


def pinv(a: Tensor, rcond=None) -> Tensor:
    """Moore-Penrose inverse; singular values below rcond * largest count as zero"""
    d = _matrix(a, 'pinv'); P = _pinv_nd(d, rcond); return record(P, (a,), _v_pinv, (d, P))


def _v_pinv(g, a, P):
    Pt, gt = _mt(P), _mt(g); x = gt @ (P @ Pt); y = (Pt @ P) @ gt
    return x - a @ (P @ x) + y - (y @ P) @ a - (Pt @ g) @ Pt


def lstsq(a: Tensor, b: Tensor, rcond=None):
    """(solution, residuals, rank, singular values) of min |a x - b|; residuals are empty unless a is tall with full rank"""
    vec = b.ndim == 1; bb = b.unsqueeze(-1) if vec else b; x = pinv(a, rcond) @ bb; m, n = a.shape[-2:]; s = svdvals(a.detach()); r = matrix_rank(a)
    res = ((a @ x - bb) ** 2).sum(dim=-2) if m > n and bool((_nd(r) == n).all()) else wrap(zeros((0,), x.dtype))
    return x.squeeze(-1) if vec else x, res, r, s


def matrix_rank(a: Tensor, tol=None, rtol=None) -> Tensor:
    d = _matrix(a, 'matrix_rank'); S = _svd_nd(d, False)[1]; rel = max(d.shape[-2:]) * _eps(d) if rtol is None else rtol
    return wrap((S > (tol if tol is not None else S[..., :1] * rel)).sum(axis=-1))


def cond(a: Tensor, p=None) -> Tensor:
    if p is None or p == 2: s = svdvals(a); return s[..., 0] / s[..., -1]
    if p == -2: s = svdvals(a); return s[..., -1] / s[..., 0]
    return matrix_norm(a, p) * matrix_norm(inv(a), p)


# ── norms ─────────────────────────────────────────────────────────────────────

def _dims(dim, nd):
    if dim is None: return tuple(range(nd))
    return tuple(d % nd for d in ((dim,) if isinstance(dim, int) else dim))


def vector_norm(a: Tensor, ord=2, dim=None, keepdim: bool = False) -> Tensor:
    ax = _dims(dim, a.ndim)
    if ord == 2: return a.norm(2, ax, keepdim) if ax else a.abs()
    x = a.abs()
    if ord == inf: return x.amax(dim=ax, keepdim=keepdim)
    if ord == -inf: return x.amin(dim=ax, keepdim=keepdim)
    if ord == 0: return a.norm(0, ax, keepdim)
    if ord == 1: return x.sum(dim=ax, keepdim=keepdim)
    return (x ** float(ord)).sum(dim=ax, keepdim=keepdim) ** (1.0 / ord)


def matrix_norm(a: Tensor, ord='fro', dim=(-2, -1), keepdim: bool = False) -> Tensor:
    if a.ndim < 2: raise ValueError("matrix_norm needs a matrix")
    r, c = _dims(dim, a.ndim)
    if ord in ('fro', None): return a.norm(2, (r, c), keepdim)
    if ord in (1, -1, inf, -inf):
        x = a.abs().sum(dim=r if abs(ord) == 1 else c, keepdim=True); other = c if abs(ord) == 1 else r
        x = x.amax(dim=other, keepdim=True) if ord > 0 else x.amin(dim=other, keepdim=True)
    elif ord in ('nuc', 2, -2):
        rest = [i for i in range(a.ndim) if i not in (r, c)]; s = svdvals(a.permute(*rest, r, c))
        x = s.sum(dim=-1) if ord == 'nuc' else s[..., 0] if ord == 2 else s[..., -1]
        if not keepdim: return x
        return x.reshape(tuple(1 if i in (r, c) else n for i, n in enumerate(a.shape)))
    else: raise ValueError(f"matrix_norm: unknown order {ord!r}")
    return x if keepdim else x.reshape(tuple(n for i, n in enumerate(a.shape) if i not in (r, c)))


def norm(a: Tensor, ord=None, dim=None, keepdim=False) -> Tensor:
    """Vector norm, or a matrix norm when ord is given for a matrix (or dim names two axes), as torch.linalg.norm"""
    if ord is None: return vector_norm(a, 2, dim, keepdim)
    if isinstance(ord, str) or (dim is None and a.ndim == 2) or (isinstance(dim, (tuple, list)) and len(dim) == 2):
        return matrix_norm(a, ord, (-2, -1) if dim is None else dim, keepdim)
    if dim is None and a.ndim != 1: raise ValueError("norm: an order for a tensor that is neither vector nor matrix needs dim")
    return vector_norm(a, ord, dim, keepdim)


# ── products ──────────────────────────────────────────────────────────────────

def diagonal(a: Tensor, offset: int = 0) -> Tensor:
    """The diagonals of the last two axes, as the last axis"""
    return a.diagonal(offset, -2, -1)


def trace(a: Tensor) -> Tensor: return diagonal(a).sum(dim=-1)


def matrix_power(a: Tensor, n: int) -> Tensor:
    d = _matrix(a, 'matrix_power', True)
    if n == 0: return a * 0.0 + wrap(_unit(d))
    base = inv(a) if n < 0 else a; n = abs(n); r = None
    while n:
        if n & 1: r = base if r is None else r @ base
        n >>= 1
        if n: base = base @ base
    return r


_PADE = (64764752532480000., 32382376266240000., 7771770303897600., 1187353796428800., 129060195264000., 10559470521600., 670442572800., 33522128640., 1323241920., 40840800., 960960., 16380., 182., 1.)


def matrix_exp(a: Tensor) -> Tensor:
    """e^a by a degree 13 Pade quotient, with scaling and squaring"""
    d = _matrix(a, 'matrix_exp', True); big = max(_nd(matrix_norm(a.detach(), 1)).reshape(-1).tolist(), default=0.0)
    if not big < inf: return a * float('nan')
    k = max(0, math.ceil(math.log2(big / 5.37))) if big > 5.37 else 0; x = a.to(dtype='float64') / 2.0 ** k; I = wrap(_eye(d.shape[-1], (), _F64)); b = _PADE
    x2 = x @ x; x4 = x2 @ x2; x6 = x4 @ x2
    u = x @ (x6 @ (x6 * b[13] + x4 * b[11] + x2 * b[9]) + x6 * b[7] + x4 * b[5] + x2 * b[3] + I * b[1])
    v = x6 @ (x6 * b[12] + x4 * b[10] + x2 * b[8]) + x6 * b[6] + x4 * b[4] + x2 * b[2] + I * b[0]
    r = solve(v - u, v + u)
    for _ in range(k): r = r @ r
    return r.to(dtype=d.dtype)


def cross(a: Tensor, b: Tensor, dim=-1) -> Tensor:
    if a.shape[dim] != 3 or b.shape[dim] != 3: raise ValueError("cross: the axis must have length 3")
    nd = max(a.ndim, b.ndim); ax = dim % nd - nd; p = lambda t, i: t.narrow(ax, i, 1)
    return cat([p(a, i) * p(b, j) - p(a, j) * p(b, i) for i, j in ((1, 2), (2, 0), (0, 1))], dim=ax)


def outer(a: Tensor, b: Tensor) -> Tensor: return a.reshape((-1, 1)) * b.reshape((1, -1))


def kron(a: Tensor, b: Tensor) -> Tensor:
    n = max(a.ndim, b.ndim); s, t = (1,) * (n - a.ndim) + tuple(a.shape), (1,) * (n - b.ndim) + tuple(b.shape)
    r = a.reshape(tuple(v for x in s for v in (x, 1))) * b.reshape(tuple(v for x in t for v in (1, x)))
    return r.reshape(tuple(x * y for x, y in zip(s, t)))


def vander(x: Tensor, N=None, increasing=False) -> Tensor:
    N = x.shape[-1] if N is None else N; c = [x * 0.0 + 1.0]
    for _ in range(N - 1): c.append(c[-1] * x)
    return stack(c[:N] if increasing else c[:N][::-1], dim=-1)


def multi_dot(arrays) -> Tensor:
    """Product of several matrices in the cheapest order; the first and last may be vectors"""
    a = list(arrays)
    if len(a) < 2: raise ValueError("multi_dot needs at least two tensors")
    first, last = a[0].ndim == 1, a[-1].ndim == 1
    if first: a[0] = a[0].unsqueeze(0)
    if last: a[-1] = a[-1].unsqueeze(-1)
    p = [t.shape[0] for t in a] + [a[-1].shape[1]]; n = len(a); cost = [[0] * n for _ in a]; cut = [[0] * n for _ in a]
    for w in range(1, n):
        for i in range(n - w):
            j = i + w; cost[i][j], cut[i][j] = min((cost[i][k] + cost[k + 1][j] + p[i] * p[k + 1] * p[j + 1], k) for k in range(i, j))
    go = lambda i, j: a[i] if i == j else go(i, cut[i][j]) @ go(cut[i][j] + 1, j)
    r = go(0, n - 1)
    if first: r = r.squeeze(0)
    return r.squeeze(-1) if last else r


def tensordot(a: Tensor, b: Tensor, axes=2) -> Tensor:
    """Sum over pairs of axes: a count (last axes of a with the first of b), or two lists"""
    if isinstance(axes, int): xa, xb = list(range(a.ndim - axes, a.ndim)), list(range(axes))
    else: xa, xb = ([v % t.ndim for v in ((s,) if isinstance(s, int) else s)] for s, t in zip(axes, (a, b)))
    if [a.shape[i] for i in xa] != [b.shape[i] for i in xb]: raise ValueError("tensordot: the paired axes differ in length")
    fa, fb = [i for i in range(a.ndim) if i not in xa], [i for i in range(b.ndim) if i not in xb]; k = _prod(a.shape[i] for i in xa)
    l = a.permute(*fa, *xa).reshape((-1, k)) if a.ndim else a.reshape((1, 1)); r = b.permute(*xb, *fb).reshape((k, -1)) if b.ndim else b.reshape((1, 1))
    return (l @ r).reshape(tuple(a.shape[i] for i in fa) + tuple(b.shape[i] for i in fb))


__all__ = ['LinAlgError', 'cholesky', 'cond', 'cross', 'det', 'diagonal', 'eig', 'eigh', 'eigvals', 'eigvalsh', 'inv', 'kron', 'logdet', 'lstsq',
           'lu_factor', 'lu_solve', 'matrix_exp', 'matrix_norm', 'matrix_power', 'matrix_rank', 'multi_dot', 'norm', 'outer', 'pinv', 'qr', 'slogdet',
           'solve', 'solve_triangular', 'svd', 'svdvals', 'tensordot', 'trace', 'vander', 'vector_norm']
