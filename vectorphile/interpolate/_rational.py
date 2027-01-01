"""Interpolation by one polynomial or one rational function, and interp1d"""
from __future__ import annotations
import math
import warnings

import vectorphile.numpy as np
from vectorphile.interpolate._bspline import make_interp_spline
from vectorphile.interpolate._poly import _axis, _place
from vectorphile.scipy._base import f64, public, real

_NAN = float('nan')


class _Nodes:
    """Points along one axis of the data"""
    def _take(self, xi, yi, axis):
        self.xi, yi = f64(xi), f64(yi); self._axis = _axis(axis, yi.ndim); y = np.moveaxis(yi, self._axis, 0); self._tail = tuple(y.shape[1:])
        if self.xi.ndim != 1: raise ValueError('`xi` must be 1-dimensional.')
        if y.shape[0] != self.xi.size: raise ValueError('x and y arrays must be equal in length along interpolation axis.')
        self.yi = y.reshape(y.shape[0], -1); self.n = self.xi.size
    def _shaped(self, r, shape): return _place(r.reshape(tuple(shape) + self._tail), len(shape), self._axis)
    def __call__(self, x): x = f64(x); return self._shaped(self._at(x.reshape(-1)), x.shape)
    def derivatives(self, x, der=None): x = f64(x); r = self._all(x.reshape(-1), self.n if der is None else der); return np.stack([self._shaped(v, x.shape) for v in r])
    def derivative(self, x, der=1): x = f64(x); return self._shaped(self._all(x.reshape(-1), der + 1)[der], x.shape)


class KroghInterpolator(_Nodes):
    """The polynomial through the points; a point given several times stands for its value and derivatives"""

    def __init__(self, xi, yi, axis=0):
        self._take(xi, yi, axis); x, n = self.xi.tolist(), self.n; self.c = np.zeros_like(self.yi); y = self.yi; rep = [0] * n
        if n > 30: warnings.warn(f'{n} degrees provided, degrees higher than about thirty cause problems with numerical instability with `KroghInterpolator`', stacklevel=2)
        for i in range(1, n): rep[i] = rep[i - 1] + 1 if x[i] == x[i - 1] else 0
        start = [i - r for i, r in enumerate(rep)]; last = [y[start[i]] for i in range(n)]; table = [last[0]]           # divided differences
        for j in range(1, n):
            new = [None] * n
            for i in range(j, n): new[i] = (last[i] - last[i - 1]) / (x[i] - x[i - j]) if x[i] != x[i - j] else y[start[i] + j] / math.factorial(j)
            table.append(new[j]); last = [new[i] if new[i] is not None else last[i] for i in range(n)]
        self.c = np.stack(table)
    def _at(self, x):
        r = self.c[-1][None] * np.ones((x.size, 1))
        for i in range(self.n - 2, -1, -1): r = r * (x - self.xi[i])[:, None] + self.c[i]
        return r
    def _all(self, x, m):
        r = [np.zeros((x.size, self.yi.shape[1]), dtype=self.c.dtype) for _ in range(m)]
        for i in range(self.n - 1, -1, -1):
            d = (x - self.xi[i])[:, None]
            for k in range(m - 1, 0, -1): r[k] = r[k] * d + r[k - 1]
            r[0] = r[0] * d + self.c[i]
        return [v * math.factorial(k) for k, v in enumerate(r)]


class BarycentricInterpolator(_Nodes):
    """The polynomial through the points, in the barycentric form, which stays exact also for many points"""

    def __init__(self, xi, yi=None, axis=0, *, wi=None, rng=None, random_state=None):
        self.xi = f64(xi).reshape(-1); self.n = self.xi.size; self._ax, self.yi = axis, None
        if yi is not None: self.set_yi(yi, axis)
        self._weigh() if wi is None else setattr(self, 'wi', f64(wi))
    def _weigh(self):
        x = self.xi; d = x[:, None] - x[None, :]; i = np.arange(self.n); d[i, i] = 1.0
        if (d == 0).any(): raise ValueError('Interpolation points xi must be distinct.')
        self._cap = 4.0 / float(x.max() - x.min()) if self.n > 1 else 1.0; d = d * self._cap; self._sign, self._log = np.prod(np.sign(d), axis=1), np.log(np.abs(d)).sum(axis=1); self.wi = self._sign * np.exp(-self._log + float(self._log.min()))
        self.wi = self.wi * math.exp(-float(self._log.min())) if abs(float(self._log.min())) < 600 else self.wi
    def set_yi(self, yi, axis=None):
        if yi is None: self.yi = None; return
        self._take(self.xi, yi, self._ax if axis is None else axis)
    def add_xi(self, xi, yi=None):
        """More points"""
        xi = f64(xi).reshape(-1); old = self.yi; self.xi = np.concatenate([self.xi, xi]); self.n = self.xi.size
        if yi is not None:
            if old is None: raise ValueError('No previous yi value to update!')
            y = np.moveaxis(f64(yi), self._axis, 0) if f64(yi).ndim > 1 else f64(yi); self.yi = np.concatenate([old, y.reshape(xi.size, -1)])
        elif old is not None: raise ValueError('No update to yi provided!')
        self._weigh()
    def __call__(self, x):
        if self.yi is None: raise ValueError('No y values supplied to the interpolator')
        return _Nodes.__call__(self, x)
    def _at(self, x):
        d = x[:, None] - self.xi[None, :]; hit = d == 0; q = self.wi / np.where(hit, 1.0, d); r = (q @ self.yi) / q.sum(axis=1)[:, None]; on = hit.any(axis=1); return np.where(on[:, None], self.yi[np.argmax(hit.astype('int64'), axis=1)], r) if on.any() else r
    def _all(self, x, m):
        """Derivatives: those of the polynomial in Newton's form"""
        o = np.argsort(self.xi); k = KroghInterpolator.__new__(KroghInterpolator)
        with warnings.catch_warnings(): warnings.simplefilter('ignore'); KroghInterpolator.__init__(k, self.xi[o], self.yi[o])
        return k._all(x, m)


def krogh_interpolate(xi, yi, x, der=0, axis=0):
    """Values or derivatives (a number, or a list of orders) of the polynomial through the points"""
    P = KroghInterpolator(xi, yi, axis=axis)
    if der is None: return P.derivatives(x)
    if isinstance(der, int): return P(x) if der == 0 else P.derivative(x, der=der)
    return P.derivatives(x, der=max(der) + 1)[list(der)]
def barycentric_interpolate(xi, yi, x, axis=0, *, der=0, rng=None):
    P = BarycentricInterpolator(xi, yi, axis=axis)
    if der is None: return P.derivatives(x)
    if isinstance(der, int): return P(x) if der == 0 else P.derivative(x, der=der)
    return P.derivatives(x, der=max(der) + 1)[list(der)]


def lagrange(x, w):
    """The polynomial through the points as a poly1d (up to about 20 points)"""
    u, v = f64(x).tolist(), f64(w).tolist(); p = np.poly1d([0.0])
    for j in range(len(u)):
        q = np.poly1d([v[j]])
        for k in range(len(u)):
            if k != j: d = u[j] - u[k]; q = q * np.poly1d([1.0 / d, -u[k] / d])
        p = p + q
    return p
def pade(an, m, n=None):
    """Two poly1d whose quotient has the Taylor coefficients an; the lower one of degree m"""
    an = f64(an); N = an.size - 1 if n is None else m + n; n = N - m if n is None else n
    if n < 0: raise ValueError('Order of q <m> must be smaller than len(an)-1.')
    if N > an.size - 1: raise ValueError('Order of q+p <m+n> must be smaller than len(an).')
    a = an[:N + 1]; A = np.zeros((N + 1, N + 1), dtype=a.dtype); i = np.arange(n + 1); A[i, i] = 1.0
    for c in range(m): A[c + 1:, n + 1 + c] = -a[:N - c]
    r = np.linalg.solve(A, a); return np.poly1d(r[:n + 1][::-1]), np.poly1d(np.concatenate([np.ones(1, dtype=a.dtype), r[n + 1:]])[::-1])
def approximate_taylor_polynomial(f, x, degree, scale, order=None):
    """The Taylor polynomial of f at x, estimated from values of f no further than scale away"""
    n = (degree if order is None else order) + 1; xs = scale * np.cos(np.linspace(0, math.pi, n, endpoint=False)) + x if n > 1 else np.asarray([float(x)]); P = KroghInterpolator(xs, f64(f(xs))); d = P.derivatives(x, der=degree + 1).tolist(); return np.poly1d([v / math.factorial(i) for i, v in enumerate(d)][::-1])


# ── rational functions ───────────────────────────────────────────────────────

class _Rational:
    """A rational function in barycentric form: the quotient of sums of w f / (z - z_j) and w / (z - z_j)"""

    def _value(self, z):
        d = z[:, None] - self._z[None, :]; hit = d == 0; q = self._w / np.where(hit, 1.0, d); on = hit.any(axis=1); s = q.sum(axis=1); f = self._f.reshape(self._f.shape[0], -1); r = (q.astype(f.dtype) if f.dtype.kind == 'c' else q) @ f; r = r / s[:, None]
        far = np.isinf(np.abs(z)); r = np.where(far[:, None], ((self._w[:, None] * f).sum(axis=0) / self._w.sum())[None], r) if far.any() else r
        return np.where(on[:, None], f[np.argmax(hit.astype('int64'), axis=1)], r) if on.any() else r
    def __call__(self, z): z = f64(z); return self._value(z.reshape(-1)).reshape(tuple(z.shape) + tuple(self._f.shape[1:]))
    def _zeros(self, a):
        """Where the sum of a / (z - z_j) is 0"""
        from vectorphile.scipy.linalg import eigvals
        m = a.size; kind = 'complex128' if a.dtype.kind == 'c' or self._z.dtype.kind == 'c' else 'float64'; E, B = np.zeros((m + 1, m + 1), dtype=kind), np.eye(m + 1, dtype=kind); B[0, 0] = 0; E[0, 1:] = a; E[1:, 0] = 1; i = np.arange(1, m + 1); E[i, i] = self._z
        r = eigvals(E, B); r = r.astype('complex128'); return r[np.isfinite(np.abs(r)) & (np.abs(r) < 1e13 * max(1.0, float(np.abs(self._z).max())))]
    def poles(self):
        if getattr(self, '_poles', None) is None: self._poles = self._zeros(self._w)
        return self._poles
    def roots(self):
        if getattr(self, '_roots', None) is None: self._roots = self._zeros(self._w * self._f)
        return self._roots
    def residues(self):
        p = self.poles(); d = p[:, None] - self._z[None, :]; f = self._f; n = (self._w * f / d).sum(axis=1) if f.ndim == 1 else (1 / d) @ (self._w[:, None] * f).astype('complex128'); q = -(self._w / d ** 2).sum(axis=1); return n / (q if n.ndim == 1 else q[:, None])


class AAA(_Rational):
    """The rational function that the AAA algorithm finds for values y at the points x"""

    def __init__(self, x, y, *, rtol=None, max_terms=100, clean_up=True, clean_up_tol=1e-13):
        z, f = f64(x).reshape(-1), f64(y).reshape(-1)
        if z.size != f.size: raise ValueError('`x` and `y` must be the same size.')
        if clean_up_tol < 0: raise ValueError('`clean_up_tol` must be non-negative.')
        if int(max_terms) != max_terms or max_terms < 1: raise ValueError('`max_terms` must be an integer.' if int(max_terms) != max_terms else '`max_terms` must be greater than or equal to one.')
        ok = np.isfinite(np.abs(z)) & np.isfinite(np.abs(f)); z, f = z[ok], f[ok]; z, i = np.unique(z, return_index=True); f = f[i]; rtol = 2.220446049250313e-16 ** 0.75 if rtol is None else rtol; self._tol = clean_up_tol; self._terms(z, f, rtol, int(max_terms))
        if clean_up: self._tidy(z, f, clean_up_tol)

    def _terms(self, z, f, rtol, most):
        top = float(np.abs(f).max()) if f.size else 0.0; left = np.ones(z.size, dtype=bool); r = np.full(z.size, f.mean().item()); best = None; pick = []; self.errors = []; both = 'c' in (z.dtype.kind, f.dtype.kind)
        for _ in range(min(most, max(1, z.size - 1))):
            e = np.where(left, np.abs(f - r), -1.0); j = int(np.argmax(e)); pick.append(j); left[j] = False; g = np.nonzero(left)[0]; s = np.asarray(pick); C = 1.0 / (z[g][:, None] - z[s][None, :]); A = f[g][:, None] * C - C * f[s][None, :]
            if A.shape[0] >= len(pick): _, sv, V = np.linalg.svd(A, full_matrices=False)
            else: _, sv, V = np.linalg.svd(A, full_matrices=True)
            w = V[-1].conj() if both else V[-1]
            if A.shape[0] >= len(pick) and len(pick) > 1:                                          # several smallest singular values: their mean
                same = np.nonzero(sv == sv.min())[0].tolist()
                if len(same) > 1: w = sum(V[q].conj() if both else V[q] for q in same) / math.sqrt(len(same))
            D = C @ w if not both else C.astype('complex128') @ w.astype('complex128'); N = C @ (w * f[s]) if not both else C.astype('complex128') @ (w * f[s]).astype('complex128'); fine = D != 0; r = np.array(f); r = r.astype('complex128') if both else r; r[g] = np.where(fine, N / np.where(fine, D, 1.0), np.inf); err = float(np.abs(f - r).max()); self.errors.append(err)
            if best is None or err < best[0]: best = err, list(pick), w
            if err <= rtol * top: best = err, list(pick), w; break
        else:
            if best[0] > rtol * top: warnings.warn('AAA failed to converge within ' + str(most) + ' iterations.', RuntimeWarning, stacklevel=3)
        _, pick, w = best; s = np.asarray(pick); keep = np.nonzero(w != 0)[0]; self._z, self._f, self._w = z[s][keep], f[s][keep], w[keep]; self._poles = self._roots = None
    @property
    def support_points(self): return self._z
    @property
    def support_values(self): return self._f
    @property
    def weights(self): return self._w

    def _tidy(self, z, f, tol):
        """Poles that hardly show (doublets of a pole and a zero) are taken out"""
        p = self.poles()
        if not p.size: return 0
        size = np.abs(p[:, None] - self._z[None, :]).min(axis=1); mean = float(np.abs(f).mean()) if f.size else 0.0; small = np.nonzero(np.abs(self.residues()) < tol * mean * np.abs(p[:, None] - z[None, :]).min(axis=1))[0]
        if not small.size: return 0
        warnings.warn(f'{small.size} Froissart doublets detected.', RuntimeWarning, stacklevel=3); gone = sorted({int(np.argmin(np.abs(self._z - p[i]))) for i in small.tolist()}); keep = np.asarray([i for i in range(self._z.size) if i not in gone], dtype='int64'); s, v = self._z[keep], self._f[keep]
        if not keep.size: return 0
        g = np.nonzero(~np.isin(z, s))[0]; C = 1.0 / (z[g][:, None] - s[None, :]); V = np.linalg.svd(f[g][:, None] * C - C * v[None, :], full_matrices=C.shape[0] < C.shape[1])[2]; self._z, self._f, self._w = s, v, V[-1].conj() if V.dtype.kind == 'c' else V[-1]; self._poles = self._roots = None; return len(gone)
    def clean_up(self, cleanup_tol=1e-13):
        raise NotImplementedError('call AAA(..., clean_up_tol=...) instead')


class FloaterHormannInterpolator(_Rational):
    """A rational function through all points that has no poles on the line; it blends polynomials of degree d"""

    def __init__(self, points, values, *, d=3, axis=0):
        z, f = f64(points), f64(values)
        if z.ndim != 1: raise ValueError('`x` must be 1-D.')
        axis = _axis(axis, f.ndim); f = np.moveaxis(f, axis, 0)
        if z.size != f.shape[0]: raise ValueError('`x` and `y` must be the same size.')
        if not (np.isfinite(np.abs(f)).all()): raise ValueError('`y` must be finite.')
        if not 0 <= d < z.size: raise ValueError('`d` must satisfy 0 <= d < n')
        n = z.size - 1; D = np.abs(z[:, None] - z[None, :]); w = [sum(1.0 / math.prod(float(D[k, j]) for j in range(i, i + d + 1) if j != k) for i in range(max(0, k - d), min(n - d, k) + 1)) * (-1) ** (k - d) for k in range(n + 1)]
        self._z, self._f, self._w = z, f, np.asarray(w)


# ── interp1d ─────────────────────────────────────────────────────────────────

_ORDER = {'zero': 0, 'slinear': 1, 'quadratic': 2, 'cubic': 3}


class interp1d:
    """A function through points. kind: linear, nearest, nearest-up, zero, slinear, quadratic, cubic, previous, next, or the degree of a spline"""

    def __init__(self, x, y, kind='linear', axis=-1, copy=True, bounds_error=None, fill_value=_NAN, assume_sorted=False):
        x, y = real(x), f64(y)
        if x.ndim != 1: raise ValueError('the x array must have exactly one dimension.')
        if y.ndim == 0: raise ValueError('the y array must have at least one dimension.')
        self.axis = _axis(axis, y.ndim); y = np.moveaxis(y, self.axis, 0)
        if x.size != y.shape[0]: raise ValueError(f'x and y arrays must be equal in length along interpolation axis.')
        if not assume_sorted: o = np.argsort(x, kind='stable'); x, y = x[o], y[o]
        kind = kind if isinstance(kind, str) else int(kind); order = _ORDER.get(kind) if isinstance(kind, str) else kind; self.x, self._y, self.y, self._kind, self._spline = x, y, np.moveaxis(y, 0, self.axis), kind, None; self._tail = tuple(y.shape[1:])
        if isinstance(kind, str) and kind not in ('linear', 'nearest', 'nearest-up', 'previous', 'next', *_ORDER): raise NotImplementedError(f'{kind} is unsupported: Use fitpack routines for other types.')
        self._extra = isinstance(fill_value, str) and fill_value == 'extrapolate'; self.fill_value = fill_value
        if isinstance(fill_value, str) and not self._extra: raise ValueError(f'fill_value {fill_value!r} is not known')
        if self._extra and bounds_error: raise ValueError('Cannot extrapolate and raise at the same time.')
        given = isinstance(fill_value, (tuple, list)) or not self._extra and not (isinstance(fill_value, float) and fill_value != fill_value); self.bounds_error = (not self._extra and not given) if bounds_error is None else bounds_error
        if not self._extra: self._low, self._high = (np.broadcast_to(f64(v), self._tail) if self._tail else f64(v) for v in (fill_value if isinstance(fill_value, (tuple, list)) and len(fill_value) == 2 else (fill_value,) * 2))
        if order is not None:
            if order < 0: raise ValueError('Expect non-negative k.')
            if x.size < order + 1: raise ValueError(f'The number of derivatives at boundaries does not match: expected {order + 1 - x.size}, got 0+0')
            bad = np.isnan(x).any() or np.isnan(np.abs(y)).any()
            if order > 1 and bad: self._spline = lambda z: np.full((z.size,) + self._tail, _NAN)
            else: self._spline = make_interp_spline(x, y, k=order)
        elif x.size < 1: raise ValueError('x and y arrays must have at least 1 entry' if kind != 'linear' else 'x and y arrays must have at least 1 entry')

    def _value(self, z):
        x, y, k = self.x, self._y, self._kind; n = x.size; tail = (-1,) + (1,) * (y.ndim - 1)
        if self._spline is not None: return self._spline(z)
        if k == 'linear':
            if n == 1: return np.where((z == x[0]).reshape(tail), y[0], _NAN)
            i = np.clip(np.searchsorted(x, z), 1, n - 1); a, b = x[i - 1], x[i]; return ((y[i] - y[i - 1]) / (b - a).reshape(tail)) * (z - a).reshape(tail) + y[i - 1]
        if k in ('nearest', 'nearest-up'): i = np.searchsorted((x[1:] + x[:-1]) / 2, z, side='left' if k == 'nearest' else 'right'); return y[np.clip(i, 0, n - 1)]
        if k == 'previous': i = np.searchsorted(x, z, side='right') - 1; r = y[np.clip(i, 0, n - 1)]; return np.where((i < 0).reshape(tail), _NAN, r)
        i = np.searchsorted(x, z, side='left'); return np.where((i >= n).reshape(tail), _NAN, y[np.clip(i, 0, n - 1)])

    def __call__(self, x):
        x = real(x); z = x.reshape(-1); r = self._value(z)
        if not self._extra:
            low, high = z < self.x[0], z > self.x[-1]
            if self.bounds_error and low.any(): raise ValueError(f'A value ({float(z[int(np.argmax(low.astype("int64")))])}) in x_new is below the interpolation range\'s minimum value ({float(self.x[0])}).')
            if self.bounds_error and high.any(): raise ValueError(f'A value ({float(z[int(np.argmax(high.astype("int64")))])}) in x_new is above the interpolation range\'s maximum value ({float(self.x[-1])}).')
            s = (-1,) + (1,) * len(self._tail); r = np.where(low.reshape(s), self._low, np.where(high.reshape(s), self._high, r))
        if np.isnan(z).any(): r = np.where(np.isnan(z).reshape((-1,) + (1,) * len(self._tail)), _NAN, r)
        return _place(r.reshape(tuple(x.shape) + self._tail), x.ndim, self.axis)


__all__ = public(globals())
