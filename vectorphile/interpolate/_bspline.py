"""B-splines: BSpline, the ways to make one from data (through the points, least squares, smoothing), and NdBSpline"""
from __future__ import annotations
import math

import vectorphile.numpy as np
from vectorphile._core import _vp_sci as _S
from vectorphile.interpolate._poly import _axis, _flat, _parts, _place, _row, band_solve
from vectorphile.scipy._base import f64, public

_NAN = float('nan')


def _bspval(t, c, k, x, nu, extra):
    """Points x coefficients' further dimensions"""
    x, t, tail = _flat(x.reshape(-1)), _flat(t), tuple(c.shape[1:]); m = math.prod(tail)
    if not m or not x.size: return np.zeros((x.size,) + tail)

    def f(c):
        out = np.empty((x.size, m)); _S.bsp(0, t.size, k, nu, int(bool(extra)), t, x.size, x, m, c, out); return out
    return _parts(f, c).reshape((x.size,) + tail)
def _basis(t, k, x, nu=0, extra=True):
    """The k + 1 basis functions that matter at every x, and the number of the first"""
    x = _flat(x); B, at = np.empty((x.size, k + 1)), np.empty(x.size, dtype='int64'); _S.bsp(1, t.size, k, nu, int(extra), _flat(t), x.size, x, 1, at, B); return at, B
def _dense(at, B, n):
    A = np.zeros((at.size, n)); i = np.arange(at.size)
    for j in range(B.shape[1]): A[i, at + j] = B[:, j]
    return A


class BSpline:
    """The sum of c[j] times the j-th B-spline of degree k on the knots t"""

    def __init__(self, t, c, k, extrapolate=True, axis=0):
        self.k = int(k); self.t = _flat(f64(t)); c = f64(c); self.extrapolate = 'periodic' if extrapolate == 'periodic' else bool(extrapolate); n = self.t.size - self.k - 1; self.axis = axis = _axis(axis, c.ndim)
        if axis: c = np.moveaxis(c, axis, 0)
        if k < 0: raise ValueError('Spline order cannot be negative.')
        if self.t.ndim != 1: raise ValueError('Knot vector must be one-dimensional.')
        if n < self.k + 1: raise ValueError(f'Need at least {2 * k + 2} knots for degree {k}')
        if (np.diff(self.t) < 0).any(): raise ValueError('Knots must be in a non-decreasing order.')
        if np.unique(self.t[k:n + 1]).size < 2: raise ValueError('Need at least two internal knots.')
        if not np.isfinite(self.t).all(): raise ValueError('Knots should not have nans or infs.')
        if c.ndim < 1: raise ValueError('Coefficients must be at least 1-dimensional.')
        if c.shape[0] < n: raise ValueError('Knots, coefficients and degree are inconsistent.')
        self.c = _flat(c)

    @classmethod
    def construct_fast(cls, t, c, k, extrapolate=True, axis=0): r = object.__new__(cls); r.t, r.c, r.k, r.extrapolate, r.axis = t, c, k, extrapolate, axis; return r
    @property
    def tck(self): return self.t, self.c, self.k
    @classmethod
    def basis_element(cls, t, extrapolate=True):
        """The one B-spline whose knots are t"""
        t = f64(t); k = t.size - 2; t = np.concatenate([np.full(k, float(t[0]) - 1), t, np.full(k, float(t[-1]) + 1)]); c = np.zeros(t.size); c[k] = 1.0; return cls.construct_fast(_flat(t), c[:t.size - k - 1], k, extrapolate)

    @classmethod
    def design_matrix(cls, x, t, k, extrapolate=False):
        """The values of every basis function (a column each) at every x"""
        x, t = f64(x), f64(t); n = t.size - k - 1
        if x.ndim != 1 or t.ndim != 1: raise ValueError('expected 1-dimensional x and t')
        if t.size < 2 * k + 2: raise ValueError(f'Length t is not enough for k={k}.')
        if extrapolate == 'periodic': a, b = float(t[k]), float(t[n]); x = a + (x - a) % (b - a)
        elif not extrapolate and x.size and (float(x.min()) < float(t[k]) or float(x.max()) > float(t[n])): raise ValueError(f'Out of bounds w/ x = {x}.')
        at, B = _basis(t, k, x)
        from vectorphile import sparse
        A = _dense(at, B, n); return sparse.csr_array(A) if hasattr(sparse, 'csr_array') else sparse.csr_matrix(A) if hasattr(sparse, 'csr_matrix') else A

    def __call__(self, x, nu=0, extrapolate=None):
        e = self.extrapolate if extrapolate is None else extrapolate; x = f64(x); shape = tuple(x.shape); z = x.reshape(-1); n = self.t.size - self.k - 1
        if e == 'periodic': a, b = float(self.t[self.k]), float(self.t[n]); z = a + (z - a) % (b - a); e = False
        return _place(_bspval(self.t, self.c[:n], self.k, z, nu, e).reshape(shape + tuple(self.c.shape[1:])), len(shape), self.axis)

    def _padded(self): m = self.t.size - self.c.shape[0]; return np.concatenate([self.c, np.zeros((m,) + tuple(self.c.shape[1:]))]) if m > 0 else self.c
    def derivative(self, nu=1): return self.antiderivative(-nu) if nu < 0 else self.construct_fast(*_splder((self.t, self._padded(), self.k), nu), extrapolate=self.extrapolate, axis=self.axis)
    def antiderivative(self, nu=1): return self.derivative(-nu) if nu < 0 else self.construct_fast(*_splanti((self.t, self._padded(), self.k), nu), extrapolate=False if self.extrapolate == 'periodic' else self.extrapolate, axis=self.axis)

    def integrate(self, a, b, extrapolate=None):
        e = self.extrapolate if extrapolate is None else extrapolate; a, b = float(a), float(b); sign = 1
        if b < a: a, b, sign = b, a, -1
        n = self.t.size - self.k - 1; s, t = float(self.t[self.k]), float(self.t[n]); T, C, K = _splanti((self.t, self._padded(), self.k), 1); F = lambda z: _bspval(T, C[:T.size - K - 1], K, np.asarray([z]), 0, True)[0]
        if e == 'periodic':
            P = t - s; turns = math.floor((b - a) / P); left = (b - a) - turns * P; r = (F(t) - F(s)) * turns if turns else 0.0; a = s + (a - s) % P; b = a + left
            r = r + (F(b) - F(a) if b <= t else F(t) - F(a) + F(b - P) - F(s))
        else:
            if not e: a, b = max(a, s), min(b, t)
            r = F(b) - F(a)
        return np.asarray(r * sign).reshape(self.c.shape[1:])

    @classmethod
    def from_power_basis(cls, pp, bc_type='not-a-knot'):
        """From a CubicSpline"""
        from vectorphile.interpolate._poly import CubicSpline
        if not isinstance(pp, CubicSpline): raise NotImplementedError(f'.from_power_basis only accepts CubicSpline instances. Got {type(pp)} instead.')
        y = np.concatenate([pp.c[3], _ppend(pp)]); x = pp.x; ends = lambda i: ([(1, pp.c[2][0])], [(1, pp.derivative()(x[-1:])[0] if pp.axis == 0 else _ppend(pp.derivative())[0])])[i]
        if bc_type == 'not-a-knot': r = make_interp_spline(x, y, 3)
        elif bc_type == 'periodic': r = make_interp_spline(x, y, 3, bc_type='periodic')
        else: r = make_interp_spline(x, y, 3, bc_type=(ends(0), ends(1)))
        r.axis, r.extrapolate = pp.axis, pp.extrapolate; return r

    def insert_knot(self, x, m=1):
        """The same function with one more knot"""
        x = float(x); t, c, k = self.t, self.c, self.k; n = t.size - k - 1; per = self.extrapolate == 'periodic'
        if x < float(t[k]) or x > float(t[n]): raise ValueError(f'Cannot insert a knot at {x}.')
        if m <= 0: raise ValueError(f'`m` must be positive, got {m = }.')
        for _ in range(m): t, c = _insert(t, c[:t.size - k - 1], k, x)
        return self.construct_fast(t, c, k, self.extrapolate, self.axis)


def _ppend(pp):
    c = pp.c; h = pp.x[-1] - pp.x[-2]; s = c[0, -1]
    for p in range(1, c.shape[0]): s = s * h + c[p, -1]
    return _row(s)
def _insert(t, c, k, x):
    n = t.size - k - 1; l = min(max(int(np.searchsorted(t, np.asarray(x), side='right')) - 1, k), n - 1)
    while l > k and float(t[l]) == float(t[l + 1]): l -= 1
    T = np.concatenate([t[:l + 1], np.asarray([x]), t[l + 1:]]); rows = []
    for i in range(l - k + 1, l + 1): d = float(t[i + k] - t[i]); f = (x - float(t[i])) / d if d else 0.0; rows.append(_row(f * c[i] + (1 - f) * c[i - 1]))
    return _flat(T), _flat(np.concatenate([c[:l - k + 1], *rows, c[l:]]))


def _shape(c): return (slice(None),) + (None,) * (c.ndim - 1)
def _splder(tck, n=1):
    t, c, k = tck
    if n < 0: return _splanti(tck, -n)
    if n > k: raise ValueError(f'Order of derivative (n = {n!r}) must be <= order of spline (k = {tck[2]!r})')
    for _ in range(n):
        d = (t[k + 1:-1] - t[1:-k - 1])[_shape(c)]; z = c[1:-1 - k] - c[:-2 - k]
        if (d == 0).any(): raise ValueError(f'The spline has internal repeated knots and is not differentiable {n} times')
        c = z * k / d; c = np.concatenate([c, np.zeros((k,) + tuple(c.shape[1:]))]); t = t[1:-1]; k -= 1
    return _flat(t), _flat(c), k
def _splanti(tck, n=1):
    t, c, k = tck
    if n < 0: return _splder(tck, -n)
    for _ in range(n):
        d = (t[k + 1:] - t[:-k - 1])[_shape(c)]; s = np.cumsum(c[:-k - 1] * d, axis=0) / (k + 1); c = np.concatenate([np.zeros((1,) + tuple(c.shape[1:])), s, np.concatenate([s[-1:]] * (k + 2))]); t = np.concatenate([t[:1], t, t[-1:]]); k += 1
    return _flat(t), _flat(c), k


# ── from data ────────────────────────────────────────────────────────────────

def _data(x, y, k, axis, check, w=None):
    x, y = f64(x), f64(y); axis = _axis(axis, y.ndim); y = np.moveaxis(y, axis, 0)
    if x.ndim != 1: raise ValueError('Expect x to be a 1D strictly increasing sequence.')
    if check and not (np.isfinite(x).all() and np.isfinite(y).all()): raise ValueError('array must not contain infs or NaNs')
    if x.size != y.shape[0]: raise ValueError(f'Shapes of x {tuple(x.shape)} and y {tuple(y.shape)} are incompatible')
    if k < 0: raise ValueError('Expect non-negative k.')
    return _flat(x), y, axis


def _not_a_knot(x, k):
    if k % 2: m = (k + 1) // 2; t = x[m:-m] if m else x
    else: m = k // 2; t = ((x[1:] + x[:-1]) / 2)[m:-m] if m else (x[1:] + x[:-1]) / 2
    return np.concatenate([np.full(k + 1, float(x[0])), t, np.full(k + 1, float(x[-1]))])
def _derivs(b, tail):
    """[(order, value), ...] of one end"""
    if b is None: return []
    if isinstance(b, str):
        n = {'clamped': 1, 'natural': 2, 'not-a-knot': 0}.get(b)
        if n is None: raise ValueError(f'Unknown boundary condition: {b}')
        return [(n, np.zeros(tail))] if n else []
    try: return [(int(o), np.broadcast_to(f64(v), tail) if tail else f64(v)) for o, v in b]
    except TypeError as e: raise ValueError('Derivatives, `bc_type`, should be specified as a pair of iterables of pairs of (order, value).') from e


def make_interp_spline(x, y, k=3, t=None, bc_type=None, axis=0, check_finite=True):
    """The B-spline of degree k through the points"""
    if isinstance(bc_type, str) and bc_type == 'periodic': bc = 'periodic'
    elif bc_type is None or isinstance(bc_type, str): bc = (None, None) if bc_type in (None, 'not-a-knot') else (bc_type, bc_type)
    else:
        try: a, b = bc_type; bc = (a, b)
        except TypeError as e: raise ValueError(f'Unknown boundary condition: {bc_type}') from e
    k = int(k); x, y, axis = _data(x, y, k, axis, check_finite); tail = tuple(y.shape[1:]); n = x.size
    if (np.diff(x) <= 0).any(): raise ValueError('Expect x to not have duplicates' if (np.diff(x) == 0).any() else 'Expect x to be a 1D strictly increasing sequence.')
    make = lambda t, c, e=True: BSpline.construct_fast(_flat(t), _flat(c), k, e, axis)
    if bc == 'periodic':
        if not np.allclose(y[0], y[-1], atol=1e-15): raise ValueError('First and last points does not match while periodic case expected')
        return _through_ring(x, y, k, make) if k > 1 else make(np.concatenate([x[:1], x, x[-1:]]) if k else np.concatenate([x, x[-1:]]), y, 'periodic')
    if k == 0:
        if any(v is not None for v in (t, *bc)): raise ValueError('Too much info for k=0: t and bc_type can only be None.')
        return make(np.concatenate([x, x[-1:]]), y)
    left, right = (_derivs(b, tail) for b in bc)
    if k == 1 and t is None:
        if left or right: raise ValueError('Too much info for k=1: bc_type can only be None.')
        return make(np.concatenate([x[:1], x, x[-1:]]), y)
    if t is None:
        if not left and not right: t = _not_a_knot(x, k)
        elif k == 3 and len(left) == len(right) == 1 or left and right: t = np.concatenate([np.full(k, float(x[0])), x, np.full(k, float(x[-1]))])
        else:                                                                                      # conditions at one end only: the other end has no knot at its outer points
            m = (k - 1) // 2; mid = x[1:-1]; mid = mid[:mid.size - m] if left else mid[m:]; t = np.concatenate([np.full(k + 1, float(x[0])), mid, np.full(k + 1, float(x[-1]))])
    t = _flat(f64(t))
    if t.ndim != 1 or (np.diff(t) < 0).any(): raise ValueError('Expect t to be a 1-D sorted array_like.')
    if t.size < n + k + 1: raise ValueError(f'Got {t.size} knots, need at least {n + k + 1}.')
    if float(x[0]) < float(t[k]) or float(x[-1]) > float(t[-k - 1]): raise ValueError(f'Out of bounds w/ x = {x}.')
    N = t.size - k - 1
    if N - n != len(left) + len(right): raise ValueError(f'The number of derivatives at boundaries does not match: expected {N - n}, got {len(left)}+{len(right)}')
    if n == 0: return make(t, np.zeros((N,) + tail))
    at, B = _basis(t, k, x); rows, rhs = [(at, B)], [y.reshape(n, -1)]
    head = [(_basis(t, k, x[:1], o), v) for o, v in left]; tails = [(_basis(t, k, x[-1:], o), v) for o, v in right]
    at = np.concatenate([a for (a, _), _ in head] + [at] + [a for (a, _), _ in tails]); B = np.concatenate([b for (_, b), _ in head] + [B] + [b for (_, b), _ in tails]); m = math.prod(tail)
    ys = [f64(v).reshape(1, m) for _, v in head] + [y.reshape(n, m)] + [f64(v).reshape(1, m) for _, v in tails]
    if any(v.dtype.kind == 'c' for v in ys): ys = [v.astype('complex128') for v in ys]
    order = np.argsort(at, kind='stable'); scale = 1.0 / np.maximum(np.abs(B).max(axis=1), 1e-300); rhs = np.concatenate(ys) * scale[:, None]
    try: c, _ = band_solve(at[order], (B * scale[:, None])[order], rhs[order], N)
    except np.linalg.LinAlgError as e: raise np.linalg.LinAlgError('Collocation matrix is singular.') from e
    return make(t, c.reshape((N,) + tail))


def _ring_knots(x, k):
    """Knots of a spline with period x[-1] - x[0]: the points themselves (between them, for even k), going on past both ends"""
    T = x[-1] - x[0]; h = np.diff(x); n = h.size; g = x[:-1] if k % 2 else np.concatenate([x[:1], x[1:-1] - h[:-1] / 2])
    base = np.concatenate([g + i * T for i in range(-(k // n + 2), k // n + 3)]); return base, T
def _through_ring(x, y, k, make):
    n = x.size - 1; base, T = _ring_knots(x, k)
    if n < 1: raise ValueError('at least two points are needed')
    i = int(np.searchsorted(base, x[0] - 1e-9 * T)); t = base[i - k:i + n + k + 1]
    at, B = _basis(t, k, x[:-1]); A = np.zeros((n, n)); r = np.arange(n)
    for j in range(k + 1): np.add.at(A, (r, (at + j) % n), B[:, j])
    c = np.linalg.solve(A.astype(y.dtype) if y.dtype.kind == 'c' else A, y[:-1].reshape(n, -1)).reshape((n,) + tuple(y.shape[1:])); N = t.size - k - 1; return make(t, c[np.arange(N) % n], 'periodic')


def make_lsq_spline(x, y, t, k=3, w=None, axis=0, check_finite=True, *, method='qr'):
    """The B-spline on the knots t that is closest to the points"""
    if method not in ('qr', 'norm-eq'): raise ValueError(f'Unknown {method =}.')
    k = int(k); x, y, axis = _data(x, y, k, axis, check_finite); t = _flat(f64(t)); w = np.ones(x.size) if w is None else f64(w); n = t.size - k - 1
    if (np.diff(x) < 0).any(): raise ValueError('Expect x to be a 1D strictly increasing sequence.')
    if x.size < k + 1: raise ValueError('Need more x points.')
    if t.ndim != 1 or (np.diff(t) < 0).any(): raise ValueError('Expect t to be a 1D strictly increasing sequence.')
    if k > 0 and ((x < t[k]) | (x > t[-k])).any(): raise ValueError(f'Out of bounds w/ x = {x}.')
    if tuple(w.shape) != tuple(x.shape): raise ValueError(f'Shapes of x {tuple(x.shape)} and w {tuple(w.shape)} are incompatible')
    at, B = _basis(t, k, x)
    if not np.isfinite(B).all(): raise ValueError('the points lie outside the knots')
    try: c, _ = band_solve(at, B * w[:, None], y.reshape(x.size, -1) * w[:, None], n)
    except np.linalg.LinAlgError as e: raise ValueError('the knots do not fit the points (Schoenberg-Whitney)') from e
    return BSpline.construct_fast(t, _flat(c.reshape((n,) + tuple(y.shape[1:]))), k, True, axis)


def make_smoothing_spline(x, y, w=None, lam=None, *, axis=0):
    """The smoothing cubic spline: squares of the errors plus lam times the integral of the squared second derivative; without lam, chosen by generalised cross-validation"""
    x, y, axis = _data(x, y, 3, axis, True); n = x.size
    if (np.diff(x) <= 0).any(): raise ValueError('``x`` should be an ascending array')
    if n < 5: raise ValueError('``x`` and ``y`` length must be at least 5')
    w = np.ones(n) if w is None else f64(w)
    if (w <= 0).any(): raise ValueError('Invalid vector of weights')
    if lam is not None and lam < 0: raise ValueError('Regularization parameter should be non-negative')
    # Reinsch's form: the second derivatives g at the inner points solve (R + lam Q' W^-1 Q) g = Q' y, and the fit is y - lam W^-1 Q g
    h = np.diff(x); a, b = 1 / h[:-1], 1 / h[1:]; m = n - 2; tail = tuple(y.shape[1:]); Y = y.reshape(n, -1); q = np.stack([a, -a - b, b], axis=1); u = 1 / w; W = np.stack([u[:-2], u[1:-1], u[2:]], axis=1)
    band = [(q * q * W).sum(axis=1), (q[:-1, 1] * q[1:, 0] * u[1:-2] + q[:-1, 2] * q[1:, 1] * u[2:-1]) if m > 1 else np.zeros(0), q[:-2, 2] * q[2:, 0] * u[2:-2] if m > 2 else np.zeros(0)]; rb = [(h[:-1] + h[1:]) / 3, h[1:-1] / 6]
    QY = q[:, 0:1] * Y[:-2] + q[:, 1:2] * Y[1:-1] + q[:, 2:3] * Y[2:]

    def factor(l):
        d0, d1, d2 = (rb[0] + l * band[0]).tolist(), (rb[1] + l * band[1]).tolist(), (l * band[2]).tolist(); D, L1, L2 = [0.0] * m, [0.0] * m, [0.0] * m             # L D L'
        for i in range(m):
            v = d0[i] - (L1[i - 1] ** 2 * D[i - 1] if i else 0) - (L2[i - 2] ** 2 * D[i - 2] if i > 1 else 0); D[i] = v
            if i + 1 < m: L1[i] = (d1[i] - (L1[i - 1] * L2[i - 1] * D[i - 1] if i else 0)) / v
            if i + 2 < m: L2[i] = d2[i] / v
        return D, L1, L2
    def fit(l):
        D, L1, L2 = factor(l); g = [QY[i] for i in range(m)]
        for i in range(m):
            if i: g[i] = g[i] - L1[i - 1] * g[i - 1]
            if i > 1: g[i] = g[i] - L2[i - 2] * g[i - 2]
        for i in range(m - 1, -1, -1): g[i] = g[i] / D[i] - (L1[i] * g[i + 1] if i + 1 < m else 0) - (L2[i] * g[i + 2] if i + 2 < m else 0)
        g = np.stack(g); r = np.zeros_like(Y); r[:-2] = r[:-2] + q[:, 0:1] * g; r[1:-1] = r[1:-1] + q[:, 1:2] * g; r[2:] = r[2:] + q[:, 2:3] * g; return Y - l * u[:, None] * r, (D, L1, L2)
    def gcv(l, j):
        s, (D, L1, L2) = fit(l); z0, z1, z2 = [0.0] * m, [0.0] * m, [0.0] * m                     # the central bands of the inverse, from the end backwards
        for i in range(m - 1, -1, -1):
            p, r = (L1[i], L2[i]); a1 = z0[i + 1] if i + 1 < m else 0.0; b1 = z1[i + 1] if i + 2 < m else 0.0; c1 = z0[i + 2] if i + 2 < m else 0.0
            z1[i] = -p * a1 - r * b1; z2[i] = -p * b1 - r * c1; z0[i] = 1 / D[i] - p * z1[i] - r * z2[i]
        tr = n - l * (sum(p * r for p, r in zip(z0, band[0].tolist())) + 2 * sum(p * r for p, r in zip(z1, band[1].tolist())) + 2 * sum(p * r for p, r in zip(z2, band[2].tolist()))); e = Y[:, j] - s[:, j]
        return float((w * e * e).sum()) / n / (1 - tr / n) ** 2
    if lam is not None: S = fit(float(lam))[0]
    else:
        from vectorphile.optimize import minimize_scalar
        cols = []
        for j in range(Y.shape[1]):
            grid = [10 ** (e / 2) * float(h.mean()) ** 3 for e in range(-16, 25)]; v = [gcv(l, j) for l in grid]; i = min(range(len(v)), key=v.__getitem__); lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
            r = minimize_scalar(lambda e: gcv(math.exp(e), j), bounds=(math.log(lo), math.log(hi)), method='bounded', options={'xatol': 1e-9}); cols.append(fit(math.exp(float(r.x)))[0][:, j:j + 1])
        S = np.concatenate(cols, axis=1)
    zero = [(2, np.zeros(S.shape[1]))]; r = make_interp_spline(x, S, 3, bc_type=(zero, zero)); return BSpline.construct_fast(r.t, _flat(r.c.reshape((-1,) + tail)), 3, True, axis)


class NdBSpline:
    """Tensor products of B-splines: one set of knots t[d] and one degree for every dimension"""

    def __init__(self, t, c, k, *, extrapolate=None):
        self.t = tuple(_flat(f64(v)) for v in t); d = len(self.t); self.k = (int(k),) * d if isinstance(k, int) else tuple(int(v) for v in k); self.c = _flat(f64(c)); self.extrapolate = True if extrapolate is None else bool(extrapolate)
        if len(self.k) != d: raise ValueError(f'{d = } != {len(self.k)} = len(k).')
        for i, (v, q) in enumerate(zip(self.t, self.k)):
            if q < 0: raise ValueError(f'Spline degree in dimension {i} cannot be negative.')
            if v.size < 2 * q + 2: raise ValueError(f'Need at least {2 * q + 2} knots for degree {q} in dimension {i}.')
            if (np.diff(v) < 0).any(): raise ValueError(f'Knots in dimension {i} must be in a non-decreasing order.')
        if self.c.ndim < d: raise ValueError(f'Coefficients must be at least {d}-dimensional.')
        if any(self.c.shape[i] != v.size - q - 1 for i, (v, q) in enumerate(zip(self.t, self.k))): raise ValueError('Knots, coefficients and degree are inconsistent.')

    def __call__(self, xi, *, nu=None, extrapolate=None):
        e = self.extrapolate if extrapolate is None else bool(extrapolate); xi = f64(xi); shape = tuple(xi.shape[:-1]); z = xi.reshape(-1, xi.shape[-1]); d = len(self.t); nu = [0] * d if nu is None else [int(v) for v in f64(nu).tolist()]
        if xi.shape[-1] != d: raise ValueError(f'Shapes: xi.shape={tuple(xi.shape)} and ndim={d}')
        if len(nu) != d or any(v < 0 for v in nu): raise ValueError(f'derivatives must be positive, got {nu = }')
        tail = tuple(self.c.shape[d:]); c = self.c.reshape(tuple(self.c.shape[:d]) + (-1,)); step = [math.prod(c.shape[i + 1:d]) for i in range(d)]; c = c.reshape(-1, c.shape[-1]); at = np.zeros((z.shape[0], 1), dtype='int64'); f = np.ones((z.shape[0], 1))
        for i in range(d):
            a, B = _basis(self.t[i], self.k[i], z[:, i], nu[i], e); w = self.k[i] + 1; j = (a[:, None] + np.arange(w)[None, :]) * step[i]
            at = (at[:, :, None] + j[:, None, :]).reshape(z.shape[0], -1); f = (f[:, :, None] * B[:, None, :]).reshape(z.shape[0], -1)
        r = sum(c[at[:, j]] * f[:, j:j + 1] for j in range(at.shape[1])) if at.shape[1] * c.shape[1] > 4096 else (c[at] * f[:, :, None]).sum(axis=1); return r.reshape(shape + tail)

    @classmethod
    def design_matrix(cls, xvals, t, k, extrapolate=True):
        z = f64(xvals); d = len(t); k = (k,) * d if isinstance(k, int) else tuple(k); A = np.ones((z.shape[0], 1))
        for i in range(d): v = f64(t[i]); a, B = _basis(v, k[i], z[:, i]); D = _dense(a, B, v.size - k[i] - 1); A = (A[:, :, None] * D[:, None, :]).reshape(z.shape[0], -1)
        from vectorphile import sparse
        return sparse.csr_array(A) if hasattr(sparse, 'csr_array') else A

    def derivative(self, nu):
        """The spline of the partial derivative"""
        c, t, k = self.c, list(self.t), list(self.k)
        for i, n in enumerate(nu):
            if n: q = np.moveaxis(c, i, 0); q = np.concatenate([q, np.zeros((k[i] + 1,) + tuple(q.shape[1:]))]); t[i], q, k[i] = _splder((t[i], q, k[i]), n); c = np.moveaxis(q[:t[i].size - k[i] - 1], 0, i)
        return NdBSpline(tuple(t), c, tuple(k), extrapolate=self.extrapolate)


__all__ = public(globals())
