"""Interpolation in several dimensions: on grids, over triangles, by radial functions"""
from __future__ import annotations
import math

import vectorphile.numpy as np
from vectorphile._core import _vp_sci as _S
from vectorphile.interpolate._bspline import NdBSpline, make_interp_spline
from vectorphile.interpolate._poly import PchipInterpolator, _flat, _parts
from vectorphile.interpolate._rational import interp1d
from vectorphile.scipy._base import f64, public, real

_NAN = float('nan')


def _coords(xi, d=None):
    """Points as rows, from an array whose last axis are the coordinates or a tuple of arrays, one per coordinate"""
    if isinstance(xi, tuple): return np.stack([v for v in np.broadcast_arrays(*[real(v) for v in xi])], axis=-1)
    x = real(xi); return x if x.ndim > 1 else x.reshape(-1, 1) if d is None or d == 1 else x.reshape(-1, d)


# ── grids ────────────────────────────────────────────────────────────────────

_SPLINES = {'slinear': 1, 'cubic': 3, 'quintic': 5}


class RegularGridInterpolator:
    """Values on a grid with steps of any size. method: linear, nearest, slinear, cubic, quintic or pchip"""

    def __init__(self, points, values, method='linear', bounds_error=True, fill_value=_NAN, *, solver=None, solver_args=None):
        if method not in ('linear', 'nearest', 'pchip', *_SPLINES): raise ValueError(f"Method '{method}' is not defined")
        self.method, self.bounds_error = method, bounds_error; v = f64(values); grid = [real(p) for p in points]
        if len(grid) > v.ndim: raise ValueError(f'There are {len(grid)} point arrays, but values has {v.ndim} dimensions')
        for i, p in enumerate(grid):
            if p.size > 1 and not (np.diff(p) > 0).all():
                if not (np.diff(p) < 0).all(): raise ValueError(f'The points in dimension {i} must be strictly ascending or descending')
                grid[i] = p[::-1]; v = np.flip(v, axis=i)
            if p.ndim != 1: raise ValueError(f'The points in dimension {i} must be 1-dimensional')
            if v.shape[i] != p.size: raise ValueError(f'There are {p.size} points and {v.shape[i]} values in dimension {i}')
            need = {'pchip': 4}.get(method, _SPLINES.get(method, 0) + 1)
            if method not in ('linear', 'nearest') and p.size < need: raise ValueError(f'There are {p.size} points in dimension {i}, but method {method} requires at least {need} points per dimension.')
        self.grid, self.values, self.fill_value = tuple(_flat(p) for p in grid), v, None if fill_value is None else fill_value; self._made = {}

    def _spline(self, k):
        if k not in self._made:
            c, t = self.values, []
            for i, p in enumerate(self.grid): s = make_interp_spline(p, np.moveaxis(c, i, 0), k); t.append(s.t); c = np.moveaxis(s.c, 0, i)
            self._made[k] = NdBSpline(tuple(t), c, k)
        return self._made[k]

    def __call__(self, xi, method=None, *, nu=None):
        method = self.method if method is None else method
        if method not in ('linear', 'nearest', 'pchip', *_SPLINES): raise ValueError(f"Method '{method}' is not defined")
        d = len(self.grid); x = _coords(xi, d)
        if x.shape[-1] != d: raise ValueError(f'The requested sample points xi have dimension {x.shape[-1]} but this RegularGridInterpolator has dimension {d}')
        shape = tuple(x.shape[:-1]); x = x.reshape(-1, d); out = np.zeros(x.shape[0], dtype=bool); hole = np.isnan(x).any(axis=1)
        for i, p in enumerate(self.grid):
            z = x[:, i]; far = (z < p[0]) | (z > p[-1])
            if self.bounds_error and far.any(): raise ValueError(f'One of the requested xi is out of bounds in dimension {i}')
            out = out | far
        if nu is not None and method not in _SPLINES: raise ValueError(f'derivatives need one of the methods {list(_SPLINES)}')
        r = getattr(self, '_' + method)(np.where(np.isnan(x), 0.0, x)) if method not in _SPLINES else self._spline(_SPLINES[method])(np.where(np.isnan(x), float(self.grid[0][0]), x), nu=nu)
        s = (-1,) + (1,) * (r.ndim - 1)
        if self.fill_value is not None and not self.bounds_error: r = np.where(out.reshape(s), self.fill_value, r)
        if hole.any(): r = np.where(hole.reshape(s), _NAN, r)
        return r.reshape(shape + tuple(self.values.shape[d:]))

    def _cells(self, x):
        at, part = [], []
        for i, p in enumerate(self.grid):
            if p.size == 1: at.append(np.zeros(x.shape[0], dtype='int64')); part.append(np.zeros(x.shape[0])); continue
            j = np.clip(np.searchsorted(p, x[:, i], side='right') - 1, 0, p.size - 2); at.append(j); part.append((x[:, i] - p[j]) / (p[j + 1] - p[j]))
        return at, part
    def _linear(self, x):
        at, part = self._cells(x); v = self.values; d = len(at); tail = tuple(v.shape[d:]); step = [math.prod(v.shape[i + 1:d]) for i in range(d)]; flat = v.reshape((-1,) + tail); base = sum(a * s for a, s in zip(at, step)); r = 0.0
        for corner in range(1 << d):
            w, o = 1.0, 0
            for i in range(d):
                if corner >> i & 1: w = w * part[i]; o += step[i]
                else: w = w * (1 - part[i])
            if o and any(corner >> i & 1 and self.grid[i].size == 1 for i in range(d)): continue
            r = r + flat[base + o] * w.reshape((-1,) + (1,) * len(tail))
        return r
    def _nearest(self, x): at, part = self._cells(x); return self.values[tuple(a + (f > 0.5).astype('int64') for a, f in zip(at, part))]
    def _pchip(self, x):
        d = len(self.grid); out = []
        for i in range(x.shape[0]):
            v = self.values
            for j in range(d - 1, -1, -1): v = PchipInterpolator(self.grid[j], np.moveaxis(v, j, 0))(x[i, j])
            out.append(v)
        return np.stack(out) if out else np.empty((0,) + tuple(self.values.shape[d:]))


def interpn(points, values, xi, method='linear', bounds_error=True, fill_value=_NAN):
    """Values on a grid, interpolated at xi"""
    if method == 'splinef2d':
        from vectorphile.interpolate._fitpack import RectBivariateSpline
        if len(points) != 2: raise ValueError('The method splinef2d can only be used for 2-dimensional input data')
        if fill_value is None: raise ValueError('The method splinef2d does not support extrapolation.')
        x = _coords(xi, 2); shape = tuple(x.shape[:-1]); x = x.reshape(-1, 2); a, b = real(points[0]), real(points[1]); ok = (x[:, 0] >= a[0]) & (x[:, 0] <= a[-1]) & (x[:, 1] >= b[0]) & (x[:, 1] <= b[-1])
        if bounds_error and not ok.all(): raise ValueError('One of the requested xi is out of bounds in dimension 0')
        return np.where(ok, RectBivariateSpline(a, b, values).ev(x[:, 0], x[:, 1]), fill_value).reshape(shape)
    if method not in ('linear', 'nearest', 'pchip', *_SPLINES): raise ValueError(f"interpn only understands the methods 'linear', 'nearest', 'slinear', 'cubic', 'quintic', 'pchip', and 'splinef2d'. You provided {method}.")
    return RegularGridInterpolator(points, values, method, bounds_error, fill_value)(xi)


# ── triangles ────────────────────────────────────────────────────────────────

class _Triangles:
    def __init__(self, points, values, fill_value=_NAN, rescale=False):
        from vectorphile.spatial import Delaunay
        ready = isinstance(points, Delaunay); p = points.points if ready else _coords(points); v = f64(values)
        if ready and rescale: raise ValueError('Rescaling is not supported when passing a Delaunay triangulation as ``points``.')
        if p.ndim != 2: raise ValueError('invalid shape for input data points')
        if p.shape[1] < 2: raise ValueError('input data must be at least 2-D')
        if v.shape[0] != p.shape[0]: raise ValueError('different number of values and points')
        self.points, self.values, self.fill_value = p, v, fill_value; self._tail = tuple(v.shape[1:]); self._v = v.reshape(v.shape[0], -1); self._move = None
        if rescale: low = p.mean(axis=0); size = p.max(axis=0) - p.min(axis=0); self._move = low, np.where(size > 0, size, 1.0)
        self._pts = _flat(self._moved(p)); self.tri = points if ready else Delaunay(self._pts); self._ready()
    def _ready(self): pass
    def _moved(self, x): return x if self._move is None else (x - self._move[0]) / self._move[1]
    def __call__(self, *args):
        x = _coords(args[0] if len(args) == 1 else tuple(args), self.points.shape[1])
        if x.shape[-1] != self.points.shape[1]: raise ValueError('number of dimensions in xi does not match x')
        shape = tuple(x.shape[:-1]); x = self._moved(x.reshape(-1, x.shape[-1])); hole = np.isnan(x).any(axis=1); s = self.tri.find_simplex(np.where(np.isnan(x), 1e300, x) if hole.any() else x); i = np.nonzero(s >= 0)[0]; r = np.full((x.shape[0], self._v.shape[1]), self.fill_value, dtype='complex128' if self._v.dtype.kind == 'c' else 'float64')
        if i.size: r[i] = self._inside(s[i], x[i])
        return r.reshape(shape + self._tail)


class LinearNDInterpolator(_Triangles):
    """Flat over every simplex of a triangulation of the points; outside, fill_value"""
    def _inside(self, s, x): b, q = self.tri._bary(s, x), self.tri.simplices[s]; return sum(self._v[q[:, j]] * b[:, j:j + 1] for j in range(q.shape[1]))


class CloughTocher2DInterpolator(_Triangles):
    """A smooth surface through points in the plane, cubic over three parts of every triangle"""

    def __init__(self, points, values, fill_value=_NAN, tol=1e-6, maxiter=400, rescale=False): self._how = tol, maxiter; super().__init__(points, values, fill_value, rescale)
    def _ready(self):
        if self._pts.shape[1] != 2: raise ValueError('input data must be 2-D')
        ptr, nbr = self.tri.vertex_neighbor_vertices; ptr, nbr = (_flat(v.astype('int64')) for v in (ptr, nbr)); n = self._pts.shape[0]; low = []

        def f(v): g = np.empty((n, v.shape[1], 2)); low.append(_S.ctgrad(n, v.shape[1], self._pts, ptr, nbr, v, self._how[0], self._how[1], g)); return g
        self.grad = _parts(f, self._v)
        if 0 in low:
            import warnings
            warnings.warn('Gradient estimation did not converge, the results may be inaccurate', stacklevel=4)
        t = self.tri; q, nb = t.simplices, t.neighbors; far = []
        for k in range(3): m = nb[:, k]; o = q[np.maximum(m, 0)].sum(axis=1) - q[:, (k + 1) % 3] - q[:, (k + 2) % 3]; far.append(np.where((m >= 0)[:, None], self._pts[np.where(m >= 0, o, 0)], _NAN))
        self._far = np.stack(far, axis=1)
    def _inside(self, s, x):
        b, q = _flat(self.tri._bary(s, x)), _flat(self.tri.simplices[s].astype('int64')); n, m = x.shape[0], self._v.shape[1]; P, N = _flat(self._pts[q.reshape(-1)]), _flat(self._far[s])

        def f(v, g): out = np.empty((n, m)); _S.cteval(m, n, q, N, P, b, _flat(v), _flat(g), out); return out
        return f(self._v.real, self.grad.real) + 1j * f(self._v.imag, self.grad.imag) if self._v.dtype.kind == 'c' else f(self._v, self.grad)


class NearestNDInterpolator:
    """The value of the nearest point"""

    def __init__(self, x, y, rescale=False, tree_options=None):
        from vectorphile.spatial import cKDTree
        p, self.values = _coords(x), np.asarray(y); self._move = None
        if self.values.shape[0] != p.shape[0]: raise ValueError('different number of values and points')
        if rescale: size = p.max(axis=0) - p.min(axis=0); self._move = p.mean(axis=0), np.where(size > 0, size, 1.0); p = (p - self._move[0]) / self._move[1]
        self.points, self.tree = p, cKDTree(p, **(tree_options or {}))
    def __call__(self, *args, **query_options):
        x = _coords(args[0] if len(args) == 1 else tuple(args), self.points.shape[1]); x = x if self._move is None else (x - self._move[0]) / self._move[1]; shape = tuple(x.shape[:-1]); d, i = self.tree.query(x.reshape(-1, x.shape[-1]), **query_options); far = i >= self.values.shape[0]
        r = self.values[np.where(far, 0, i)]; r = np.where(far.reshape((-1,) + (1,) * (r.ndim - 1)), _NAN, r) if far.any() else r; return r.reshape(shape + tuple(self.values.shape[1:]))


def griddata(points, values, xi, method='linear', fill_value=_NAN, rescale=False, simplex_tolerance=1.0):
    """Points anywhere, interpolated at xi. method: nearest, linear, or cubic (in one or two dimensions)"""
    p = _coords(points); d = p.shape[-1]
    if d == 1 and method in ('nearest', 'linear', 'cubic'):
        if isinstance(xi, tuple):
            if len(xi) != 1: raise ValueError('invalid number of dimensions in xi')
            xi = xi[0]
        return interp1d(p.reshape(-1), values, kind=method, axis=0, bounds_error=False, fill_value='extrapolate' if method == 'nearest' else fill_value)(xi)
    if method == 'nearest': return NearestNDInterpolator(p, values, rescale=rescale)(xi)
    if method == 'linear': return LinearNDInterpolator(p, values, fill_value, rescale=rescale)(xi)
    if method == 'cubic' and d == 2: return CloughTocher2DInterpolator(p, values, fill_value, rescale=rescale)(xi)
    raise ValueError(f'Unknown interpolation method {method!r} for {d} dimensional data')


# ── radial functions ─────────────────────────────────────────────────────────

_KERNELS = {'linear': lambda r: -r, 'thin_plate_spline': lambda r: np.where(r > 0, r * r * np.log(np.where(r > 0, r, 1.0)), 0.0), 'cubic': lambda r: r ** 3, 'quintic': lambda r: -r ** 5, 'multiquadric': lambda r: -np.sqrt(r * r + 1),
            'inverse_multiquadric': lambda r: 1 / np.sqrt(r * r + 1), 'inverse_quadratic': lambda r: 1 / (r * r + 1), 'gaussian': lambda r: np.exp(-r * r)}
_DEGREE = {'multiquadric': 0, 'linear': 0, 'thin_plate_spline': 1, 'cubic': 1, 'quintic': 2}


class RBFInterpolator:
    """Sums of radial functions around the points, and a polynomial. neighbors: use only so many nearest points"""

    def __init__(self, y, d, neighbors=None, smoothing=0.0, kernel='thin_plate_spline', epsilon=None, degree=None):
        y, d = real(y), f64(d); kernel = kernel.lower()
        if y.ndim != 2: raise ValueError('`y` must be a 2-dimensional array.')
        n, dim = y.shape
        if d.shape[0] != n: raise ValueError(f'Expected the first axis of `d` to have length {n}.')
        s = np.full(n, float(smoothing)) if not hasattr(smoothing, '__len__') and not getattr(smoothing, 'ndim', 0) else real(smoothing)
        if tuple(s.shape) != (n,): raise ValueError(f'Expected `smoothing` to be a scalar or have shape ({n},).')
        if kernel not in _KERNELS: raise ValueError(f'`kernel` must be one of {set(_KERNELS)}.')
        if epsilon is None:
            if kernel in ('linear', 'thin_plate_spline', 'cubic', 'quintic'): epsilon = 1.0
            else: raise ValueError(f"`epsilon` must be specified if `kernel` is not one of {{'linear', 'thin_plate_spline', 'cubic', 'quintic'}}.")
        low = _DEGREE.get(kernel, -1); degree = max(low, 0) if degree is None else int(degree)
        if degree < -1: raise ValueError('`degree` must be at least -1.')
        if -1 < degree < low:
            import warnings
            warnings.warn(f'`degree` should not be below {low} except -1 when `kernel` is \'{kernel}\'.The interpolant may not be uniquely solvable, and the smoothing parameter may have an unintuitive effect.', UserWarning, stacklevel=2)
        self.powers = [q for t in range(degree + 1) for q in _powers(dim, t)]; m = n if neighbors is None else min(int(neighbors), n)
        if len(self.powers) > m: raise ValueError(f'At least {len(self.powers)} data points are required when `degree` is {degree} and the number of dimensions is {dim}.')
        self.y, self.d_shape, self.neighbors, self.smoothing, self.kernel, self.epsilon = y, tuple(d.shape[1:]), None if neighbors is None else m, s, kernel, float(epsilon); self.d = d.reshape(n, -1)
        if neighbors is None: self._shift, self._scale, self._coef = self._system(y[None], self.d[None], s[None])
        else: from vectorphile.spatial import KDTree; self._tree = KDTree(y)

    def _poly(self, x):
        """The monomials at the points (sets x points x coordinates)"""
        return np.stack([math.prod([x[..., j] ** e for j, e in enumerate(q) if e] or [np.ones(x.shape[:-1])]) for q in self.powers], axis=-1) if self.powers else np.zeros(tuple(x.shape[:-1]) + (0,))
    def _system(self, y, d, s):
        """The coefficients for many sets of points at once"""
        b, p, _ = y.shape; r = len(self.powers); K = _KERNELS[self.kernel](_far(y * self.epsilon, y * self.epsilon)); lo, hi = y.min(axis=1), y.max(axis=1); shift, scale = (hi + lo) / 2, (hi - lo) / 2; scale = np.where(scale == 0, 1.0, scale); P = self._poly((y - shift[:, None]) / scale[:, None])
        i = np.arange(p); K[:, i, i] = K[:, i, i] + s; A = np.concatenate([np.concatenate([K, P], axis=2), np.concatenate([P.transpose(0, 2, 1), np.zeros((b, r, r))], axis=2)], axis=1); rhs = np.concatenate([d, np.zeros((b, r, d.shape[2]), dtype=d.dtype)], axis=1)
        try: c = np.linalg.solve(A.astype('complex128') if d.dtype.kind == 'c' else A, rhs)
        except np.linalg.LinAlgError as e: raise np.linalg.LinAlgError('Singular matrix. The matrix of monomials evaluated at the data point coordinates does not have full column rank' + f' ({r}).') from e
        return shift, scale, c
    def __call__(self, x):
        x = real(x)
        if x.ndim != 2: raise ValueError('`x` must be a 2-dimensional array.')
        if x.shape[1] != self.y.shape[1]: raise ValueError(f'Expected the second axis of `x` to have length {self.y.shape[1]}.')
        out = []; f = _KERNELS[self.kernel]; e = self.epsilon
        if self.neighbors is None:
            step = max(1, 4_000_000 // max(1, self.y.shape[0])); c = self._coef[0]
            for i in range(0, x.shape[0], step): z = x[i:i + step]; B = np.concatenate([f(_far(z[None] * e, self.y[None] * e))[0], self._poly((z - self._shift[0]) / self._scale[0])], axis=1); out.append((B.astype(c.dtype) if c.dtype.kind == 'c' else B) @ c)
        else:
            k = self.neighbors; _, near = self._tree.query(x, k); near = np.sort(near.reshape(-1, k), axis=1); key = near.tolist(); sets, of = {}, []                          # points with the same neighbours share a system
            for q in key: of.append(sets.setdefault(tuple(q), len(sets)))
            S = np.asarray(list(sets), dtype='int64').reshape(-1, k); of = np.asarray(of, dtype='int64'); step = max(1, 2_000_000 // (k + len(self.powers)) ** 2); order = np.argsort(of, kind='stable'); r = np.zeros((x.shape[0], self.d.shape[1]), dtype=self.d.dtype); edge = np.searchsorted(of[order], np.arange(0, S.shape[0] + step, step))
            for j, i in enumerate(range(0, S.shape[0], step)):
                q = S[i:i + step]; y = self.y[q.reshape(-1)].reshape(q.shape[0], k, -1); shift, scale, c = self._system(y, self.d[q.reshape(-1)].reshape(q.shape[0], k, -1), self.smoothing[q.reshape(-1)].reshape(-1, k)); w = order[int(edge[j]):int(edge[j + 1])]; g = of[w] - i; z = x[w]
                B = np.concatenate([f(_far(z[:, None] * e, y[g] * e))[:, 0], self._poly((z - shift[g]) / scale[g])], axis=1); r[w] = (B[:, :, None] * c[g]).sum(axis=1)
            out = [r]
        return (np.concatenate(out) if out else np.zeros((0, self.d.shape[1]))).reshape((x.shape[0],) + self.d_shape)


def _powers(dim, total):
    if dim == 1: yield (total,); return
    for a in range(total, -1, -1):
        for r in _powers(dim - 1, total - a): yield (a,) + r
def _far(a, b): return np.sqrt(((a[:, :, None, :] - b[:, None, :, :]) ** 2).sum(axis=-1))


class Rbf:
    """The older interface to radial functions: Rbf(x, y, z, values, function='multiquadric')"""

    def __init__(self, *args, **kw):
        a = [f64(v).reshape(-1) for v in args]; self.mode = kw.pop('mode', '1-D'); self.di = a[-1] if self.mode == '1-D' else f64(args[-1]); self.xi = np.stack(a[:-1], axis=1); self.N = self.xi.shape[0]
        if any(v.size != self.N for v in a[:-1]) or self.di.shape[0] != self.N: raise ValueError('All arrays must be equal length.')
        self.norm, self.smooth, self.function, eps = kw.pop('norm', 'euclidean'), kw.pop('smooth', 0.0), kw.pop('function', 'multiquadric'), kw.pop('epsilon', None); size = (self.xi.max(axis=0) - self.xi.min(axis=0)).tolist(); size = [v for v in size if v]
        self.epsilon = (math.prod(size) / self.N) ** (1 / len(size)) if eps is None and size else 1.0 if eps is None else eps; self.__dict__.update(kw); self.nodes = np.linalg.solve(self.A, self.di)
    def _f(self, r):
        e, f = self.epsilon, self.function
        if callable(f): return f(self, r) if getattr(getattr(f, '__code__', None), 'co_argcount', 1) == 2 else f(r)
        names = {'multiquadric': lambda: np.sqrt((r / e) ** 2 + 1), 'inverse_multiquadric': lambda: 1 / np.sqrt((r / e) ** 2 + 1), 'inverse': lambda: 1 / np.sqrt((r / e) ** 2 + 1), 'gaussian': lambda: np.exp(-(r / e) ** 2), 'linear': lambda: r, 'cubic': lambda: r ** 3, 'quintic': lambda: r ** 5, 'thin_plate': lambda: _KERNELS['thin_plate_spline'](r), 'thin-plate': lambda: _KERNELS['thin_plate_spline'](r)}
        if f not in names: raise ValueError('function must be a callable or one of ' + ', '.join(names))
        return names[f]()
    def _r(self, a, b):
        from vectorphile.spatial.distance import cdist
        return cdist(a, b, self.norm)
    @property
    def A(self): return self._f(self._r(self.xi, self.xi)) - np.eye(self.N) * self.smooth
    def __call__(self, *args): a = np.broadcast_arrays(*[f64(v) for v in args]); s = tuple(a[0].shape); return (self._f(self._r(np.stack([v.reshape(-1) for v in a], axis=1), self.xi)) @ self.nodes).reshape(s + tuple(self.nodes.shape[1:]))


__all__ = public(globals())
