"""Piecewise polynomials: PPoly, BPoly, NdPPoly and the interpolators made of them (cubic splines, PCHIP, Akima, Hermite)"""
from __future__ import annotations
import math

import vectorphile.numpy as np
from vectorphile._core import _vp_sci as _S
from vectorphile.scipy._base import _in, f64, public

_NAN = float('nan')


def _flat(a): return np.ascontiguousarray(a)
def _row(v): return np.asarray(v)[None]
def _parts(f, c):
    """f of real numbers, applied to the two parts of complex ones"""
    c = np.asarray(c); return f(_flat(c.real)) + 1j * f(_flat(c.imag)) if c.dtype.kind == 'c' else f(_flat(c.astype('float64')))
def _place(out, xnd, axis):
    """The axes of x, which come first, put where the axis of the data was"""
    if axis == 0: return out
    l = list(range(out.ndim)); return out.transpose(*(l[xnd:xnd + axis] + l[:xnd] + l[xnd + axis:]))
def _ppval(c, b, x, nu=0, extra=True):
    k, n = c.shape[:2]; tail = tuple(c.shape[2:]); m = math.prod(tail); x = _flat(x.reshape(-1))

    def f(c):
        out = np.empty((x.size, m)); _S.ppval(k, n, m, c, b, x.size, x, nu, int(bool(extra)), out); return out
    return _parts(f, c).reshape((x.size,) + tail) if m and x.size else np.zeros((x.size,) + tail)


def _axis(axis, nd):
    if not -nd <= axis < nd: raise ValueError(f'axis {axis} is out of bounds for data of {nd} dimensions')
    return axis % nd


class _Pieces:
    def __init__(self, c, x, extrapolate=None, axis=0):
        c = np.array(f64(c)); self.x = _flat(f64(x)); self.extrapolate = True if extrapolate is None else extrapolate if extrapolate == 'periodic' else bool(extrapolate)
        if c.ndim < 2: raise ValueError('Coefficients array must be at least 2-dimensional.')
        if not 0 <= axis < c.ndim - 1: raise ValueError(f'axis={axis} must be between 0 and {c.ndim - 2}')
        self.axis = axis; c = np.moveaxis(np.moveaxis(c, axis + 1, 0), axis + 1, 0) if axis else c; self.c = _flat(c)
        if self.x.ndim != 1: raise ValueError('x must be 1-dimensional')
        if self.x.size < 2: raise ValueError('at least 2 breakpoints are needed')
        if c.shape[0] == 0: raise ValueError('polynomial must be at least of order 0')
        if c.shape[1] != self.x.size - 1: raise ValueError('number of coefficients != len(x)-1')
        d = np.diff(self.x)
        if not ((d >= 0).all() or (d <= 0).all()): raise ValueError('`x` must be strictly increasing or decreasing.')

    @classmethod
    def construct_fast(cls, c, x, extrapolate=None, axis=0):
        """From coefficients already in place, without looking at them"""
        r = object.__new__(cls); r.c, r.x, r.axis, r.extrapolate = c, x, axis, True if extrapolate is None else extrapolate; return r
    def _same(self, c, x=None, extrapolate=None): return type(self)._plain().construct_fast(c, self.x if x is None else x, self.extrapolate if extrapolate is None else extrapolate, self.axis)
    @classmethod
    def _plain(cls): return cls

    def __call__(self, x, nu=0, extrapolate=None):
        x = f64(x); e = self.extrapolate if extrapolate is None else extrapolate; shape = tuple(x.shape); z = x.reshape(-1)
        if e == 'periodic': a, b = float(self.x[0]), float(self.x[-1]); z = a + (z - a) % (b - a); e = False
        return _place(self._at(z, nu, e).reshape(shape + tuple(self.c.shape[2:])), len(shape), self.axis)

    def extend(self, c, x):
        """More pieces, on whichever side x lies"""
        c, x = f64(c), f64(x)
        if x.ndim != 1 or c.ndim < 2 or c.shape[1] != x.size or tuple(c.shape[2:]) != tuple(self.c.shape[2:]): raise ValueError(f'Shapes of x {tuple(x.shape)} and c {tuple(c.shape)} are incompatible')
        if not x.size: return
        up = float(self.x[-1]) >= float(self.x[0]); first, last = float(x[0]), float(x[-1])
        after = first >= float(self.x[-1]) if up else first <= float(self.x[-1]); before = last <= float(self.x[0]) if up else last >= float(self.x[0])
        if not (after or before): raise ValueError('`x` is neither on the left or on the right from `self.x`.')
        k = max(c.shape[0], self.c.shape[0]); a, b = (self._raise_to(v, k) for v in (self.c, c))
        self.c = _flat(np.concatenate([a, b] if after else [b, a], axis=1)); self.x = _flat(np.concatenate([self.x, x] if after else [x, self.x]))

    def integrate(self, a, b, extrapolate=None):
        """The integral from a to b"""
        e = self.extrapolate if extrapolate is None else extrapolate; F = self.antiderivative(); a, b = float(a), float(b)
        if e == 'periodic':
            sign = 1
            if b < a: a, b, sign = b, a, -1
            s, t = float(self.x[0]), float(self.x[-1]); T = t - s; turns = math.floor((b - a) / T); left = (b - a) - turns * T; whole = F._raw(t) - F._raw(s) if turns else 0.0; a = s + (a - s) % T; b = a + left
            r = whole * turns + (F._raw(b) - F._raw(a) if b <= t else F._raw(t) - F._raw(a) + F._raw(s + left + a - t) - F._raw(s)); r = r * sign
        else:
            r = F._raw(b) - F._raw(a)
            if not e:
                lo, hi = sorted((float(self.x[0]), float(self.x[-1])))
                if min(a, b) < lo or max(a, b) > hi: r = r * _NAN
        return np.asarray(r).reshape(self.c.shape[2:])
    def _raw(self, x): return np.asarray(self._at(np.asarray([x]), 0, True)[0])


class PPoly(_Pieces):
    """Polynomials between breakpoints: on x[i] <= z < x[i + 1] the sum of c[k - 1 - p, i] * (z - x[i]) ** p"""

    @classmethod
    def _plain(cls): return PPoly
    def _at(self, z, nu, e): return _ppval(self.c, self.x, z, nu, e)
    @staticmethod
    def _raise_to(c, k): return np.concatenate([np.zeros((k - c.shape[0],) + tuple(c.shape[1:])), c]) if k > c.shape[0] else c

    def derivative(self, nu=1):
        if nu < 0: return self.antiderivative(-nu)
        k = self.c.shape[0]
        if nu >= k: return self._same(np.zeros((1,) + tuple(self.c.shape[1:])))
        c = self.c[:k - nu]; f = np.asarray([math.prod(range(p - nu + 1, p + 1)) * 1.0 for p in range(k - 1, nu - 1, -1)]); return self._same(_flat(c * f.reshape((-1,) + (1,) * (c.ndim - 1))) if nu else self.c.copy())

    def antiderivative(self, nu=1):
        if nu <= 0: return self.derivative(-nu)
        c = self.c; e = False if self.extrapolate == 'periodic' else self.extrapolate; tail = (1,) * (c.ndim - 2); h = np.diff(self.x).reshape((-1,) + tail)
        for _ in range(nu):
            k = c.shape[0]; d = np.concatenate([c / np.arange(k, 0, -1).astype('float64').reshape((-1, 1) + tail), np.zeros((1,) + tuple(c.shape[1:]))]); s = d[0]
            for p in range(1, k + 1): s = s * h + d[p]                                            # what each piece adds; the next one starts there
            d[-1] = np.concatenate([np.zeros((1,) + tuple(s.shape[1:])), np.cumsum(s, axis=0)[:-1]]); c = d
        return self._same(_flat(c), extrapolate=e)

    def solve(self, y=0.0, discontinuity=True, extrapolate=None):
        """The places where the function is y"""
        e = self.extrapolate if extrapolate is None else extrapolate; e = False if e == 'periodic' else e; c, x = self.c, self.x
        if c.dtype.kind == 'c': raise ValueError('Root finding is only for real-valued polynomials')
        flat = c.reshape(c.shape[0], c.shape[1], -1); out = [_roots(flat[:, :, j], x, float(y), discontinuity, e) for j in range(flat.shape[2])]
        if c.ndim == 2: return out[0]
        return np.ObjectArray(out).reshape(tuple(c.shape[2:]))
    def roots(self, discontinuity=True, extrapolate=None): return self.solve(0, discontinuity, extrapolate)

    @classmethod
    def from_spline(cls, tck, extrapolate=None):
        if hasattr(tck, 'tck'): t, c, k = tck.tck; extrapolate = tck.extrapolate if extrapolate is None else extrapolate
        else: t, c, k = tck
        from vectorphile.interpolate._bspline import _bspval
        t, c = _flat(f64(t)), f64(c); f = 1.0; rows = []
        for m in range(k, -1, -1): rows.append(_bspval(t, c[:t.size - k - 1], k, t[:-1], m, True) / math.factorial(m))
        r = np.stack(rows); r[:, :k] = r[:, k:k + 1] if k else r[:, :0]; return cls.construct_fast(_flat(r), t, extrapolate)

    @classmethod
    def from_bernstein_basis(cls, bp, extrapolate=None):
        if not isinstance(bp, BPoly): raise TypeError(f'.from_bernstein_basis only accepts BPoly instances. Got {type(bp)} instead.')
        h = np.diff(bp.x).reshape((-1,) + (1,) * (bp.c.ndim - 2)); k = bp.c.shape[0] - 1; c = np.zeros_like(bp.c)
        for a in range(k + 1):
            f = (-1) ** a * math.comb(k, a)
            for s in range(a, k + 1): c[k - s] = c[k - s] + f * math.comb(k - a, s - a) * (-1) ** s * bp.c[a] / h ** s
        return cls.construct_fast(_flat(c), bp.x, bp.extrapolate if extrapolate is None else extrapolate, bp.axis)


def _roots(c, x, y, jumps, extra):
    k, n = c.shape; out = []; X = x.tolist(); C = c.T.tolist(); up = X[-1] >= X[0]
    for i in range(n):
        a, b, q = X[i], X[i + 1], list(C[i]); q[-1] -= y
        if jumps and i:
            v = 0.0
            for w in C[i - 1]: v = v * (a - X[i - 1]) + w
            v -= y
            if v * q[-1] < 0 and (not out or out[-1] != a): out.append(a)
        while q and q[0] == 0: q.pop(0)
        if not q:                                                                                  # y all along this piece
            if a != b: out += [a, _NAN]
            continue
        if len(q) == 1: continue
        if len(q) == 2: r = [-q[1] / q[0]]
        elif len(q) == 3:
            u, v, w = q; d = v * v - 4 * u * w
            if d < 0: continue
            s = -(v + math.copysign(math.sqrt(d), v)) / 2; r = sorted([s / u, w / s]) if s else [0.0, 0.0]
        else: z = np.roots(np.asarray(q)); r = sorted(float(v.real) for v in z.tolist() if abs(v.imag if isinstance(v, complex) else 0.0) <= 1e-10 * max(1e-300, abs(v)) or v.imag == 0) if z.dtype.kind == 'c' else sorted(z.tolist())
        if not up: r.reverse()
        for s in r:
            z = a + s; lo, hi = (a, b) if up else (b, a); slack = 1e-10 * (hi - lo)
            if extra and (i == 0 and (z <= hi if up else z >= lo) or i == n - 1 and (z >= lo if up else z <= hi)): ok = True
            else: ok = lo - slack <= z <= hi + slack
            if ok and (extra or lo - slack <= z <= hi + slack):
                z = min(max(z, lo), hi) if lo - slack <= z <= hi + slack else z
                if not out or out[-1] != out[-1] or abs(out[-1] - z) > 1e-12 * max(1.0, abs(z)) or out[-1] < a < z: out.append(z)
    return np.asarray(out, dtype='float64') if out else np.empty(0)


class BPoly(_Pieces):
    """Polynomials between breakpoints, written with the Bernstein polynomials of each piece"""

    def _at(self, z, nu, e):
        if nu: return self.derivative(nu)._at(z, 0, e)
        x, c = self.x, self.c; k, n = c.shape[0] - 1, x.size - 1; up = float(x[-1]) >= float(x[0]); i = np.clip(np.searchsorted(x, z, side='right') - 1 if up else np.searchsorted(-x, -z, side='right') - 1, 0, n - 1)
        s = ((z - x[i]) / (x[i + 1] - x[i])).reshape((-1,) + (1,) * (c.ndim - 2)); r = sum(math.comb(k, a) * s ** a * (1 - s) ** (k - a) * c[a][i] for a in range(k + 1))
        if not e: lo, hi = sorted((float(x[0]), float(x[-1]))); r = np.where(((z >= lo) & (z <= hi)).reshape(s.shape), r, _NAN)
        return r

    @staticmethod
    def _raise_to(c, k):
        d = k - (c.shape[0] - 1) - 1
        if d <= 0: return c
        n = c.shape[0] - 1; out = np.zeros((n + d + 1,) + tuple(c.shape[1:]))
        for a in range(n + 1):
            for j in range(d + 1): out[a + j] = out[a + j] + c[a] * (math.comb(n, a) * math.comb(d, j) / math.comb(n + d, a + j))
        return out

    def derivative(self, nu=1):
        if nu < 0: return self.antiderivative(-nu)
        c = self.c; h = np.diff(self.x).reshape((-1,) + (1,) * (c.ndim - 2))
        for _ in range(nu): c = (c.shape[0] - 1) * np.diff(c, axis=0) / h if c.shape[0] > 1 else np.zeros_like(c)
        return self._same(_flat(np.array(c)))

    def antiderivative(self, nu=1):
        if nu <= 0: return self.derivative(-nu)
        c = self.c; h = np.diff(self.x).reshape((-1,) + (1,) * (c.ndim - 2))
        for _ in range(nu):
            k = c.shape[0]; d = np.concatenate([np.zeros((1,) + tuple(c.shape[1:])), np.cumsum(c, axis=0) / k * h]); end = np.cumsum(d[-1], axis=0); c = d + np.concatenate([np.zeros((1,) + tuple(end.shape[1:])), end[:-1]])
        return self._same(_flat(c), extrapolate=False if self.extrapolate == 'periodic' else self.extrapolate)

    @classmethod
    def from_power_basis(cls, pp, extrapolate=None):
        if not isinstance(pp, PPoly): raise TypeError(f'.from_power_basis only accepts PPoly instances. Got {type(pp)} instead.')
        h = np.diff(pp.x).reshape((-1,) + (1,) * (pp.c.ndim - 2)); k = pp.c.shape[0] - 1; c = np.zeros_like(pp.c)
        for a in range(k + 1):
            f = pp.c[a] / math.comb(k, k - a) * h ** (k - a)
            for j in range(k - a, k + 1): c[j] = c[j] + f * math.comb(j, k - a)
        return cls.construct_fast(_flat(c), pp.x, pp.extrapolate if extrapolate is None else extrapolate, pp.axis)

    @classmethod
    def from_derivatives(cls, xi, yi, orders=None, extrapolate=None):
        """The pieces that have the given values and derivatives (yi[i] = value, first derivative, ...) at the breakpoints xi"""
        xi = f64(xi)
        if xi.size != len(yi): raise ValueError('xi and yi need to have the same length')
        if (np.diff(xi) <= 0).any(): raise ValueError('x coordinates are not in increasing order')
        m = xi.size - 1; orders = [orders] * m if orders is None or isinstance(orders, int) else list(orders); k = max(len(yi[i]) + len(yi[i + 1]) for i in range(m)); out = []
        for i in range(m):
            y1, y2 = f64(yi[i]), f64(yi[i + 1]); n1, n2 = len(y1), len(y2)
            if orders[i] is not None:
                n = orders[i] + 1; a = min(n // 2, n1); b = min(n - a, n2); a = min(n - b, n1)
                if a + b != n: raise ValueError(f'Point {float(xi[i])} has {n1} derivatives, point {float(xi[i + 1])} has {n2} derivatives, but order {orders[i]} requested')
                if not (a <= n1 and b <= n2): raise ValueError('`order` input incompatible with length y1 or y2.')
                n1, n2 = a, b
            out.append(cls._two(float(xi[i]), float(xi[i + 1]), y1[:n1], y2[:n2]))
        return cls(np.stack([cls._raise_to(c, k) for c in out], axis=1), xi, extrapolate)

    @staticmethod
    def _two(xa, xb, ya, yb):
        """Bernstein coefficients from derivatives at both ends of a piece"""
        na, nb = len(ya), len(yb); n = na + nb; h = xb - xa; c = [None] * n
        for q in range(na):
            v = ya[q] / math.prod(range(n - q, n)) * h ** q
            for j in range(q): v = v - (-1) ** (j + q) * math.comb(q, j) * c[j]
            c[q] = v
        for q in range(nb):
            v = yb[q] / math.prod(range(n - q, n)) * (-1) ** q * h ** q
            for j in range(q): v = v - (-1) ** (j + 1) * math.comb(q, j + 1) * c[n - q + j]
            c[n - q - 1] = v
        return np.stack([f64(v) for v in c])


class CubicHermiteSpline(PPoly):
    """Cubic pieces with the given values and slopes at the points"""

    def __init__(self, x, y, dydx, axis=0, extrapolate=None):
        x, h, y, axis, d = _prepare(x, y, axis, dydx); self._set(x, y, d, axis, True if extrapolate is None else extrapolate)
    def _set(self, x, y, d, axis, extrapolate):
        h = np.diff(x).reshape((-1,) + (1,) * (y.ndim - 1)); s = np.diff(y, axis=0) / h; t = (d[:-1] + d[1:] - 2 * s) / h
        self.c, self.x, self.axis, self.extrapolate = _flat(np.stack([t / h, (s - d[:-1]) / h - t, d[:-1], y[:-1]])), x, axis, extrapolate


def _prepare(x, y, axis, dydx=None):
    x, y = f64(x), f64(y)
    if x.dtype.kind == 'c': raise ValueError('`x` must contain real values.')
    if y.ndim == 0: raise ValueError('`y` must have at least one dimension')
    axis = _axis(axis, y.ndim)
    if x.ndim != 1: raise ValueError('`x` must be 1-dimensional.')
    if x.shape[0] < 2: raise ValueError('`x` must contain at least 2 elements.')
    if x.shape[0] != y.shape[axis]: raise ValueError(f'The length of `y` along `axis`={axis} doesn\'t match the length of `x`')
    if not np.isfinite(x).all(): raise ValueError('`x` must contain only finite values.')
    if not np.isfinite(y).all(): raise ValueError('`y` must contain only finite values.')
    h = np.diff(x)
    if (h <= 0).any(): raise ValueError('`x` must be strictly increasing sequence.')
    if dydx is not None:
        dydx = f64(dydx)
        if tuple(dydx.shape) != tuple(y.shape): raise ValueError('The shapes of `y` and `dydx` must be identical.')
        if not np.isfinite(dydx).all(): raise ValueError('`dydx` must contain only finite values.')
        dydx = np.moveaxis(dydx, axis, 0)
    return _flat(x), h, np.moveaxis(y, axis, 0), axis, dydx


class PchipInterpolator(CubicHermiteSpline):
    """Cubic pieces that rise and fall only where the data do"""

    def __init__(self, x, y, axis=0, extrapolate=None):
        x, h, y, axis, _ = _prepare(x, y, axis)
        if y.dtype.kind == 'c': raise ValueError("`PchipInterpolator` only works with real values for `y`.")
        self._set(x, y, self._slopes(x, y), axis, True if extrapolate is None else extrapolate)

    @staticmethod
    def _slopes(x, y):
        h = np.diff(x).reshape((-1,) + (1,) * (y.ndim - 1)); m = np.diff(y, axis=0) / h
        if y.shape[0] == 2: return np.concatenate([m, m])
        a, b = m[:-1], m[1:]; stop = (np.sign(a) != np.sign(b)) | (a == 0) | (b == 0); w1, w2 = 2 * h[1:] + h[:-1], h[1:] + 2 * h[:-1]; s, t = np.where(stop, 1.0, a), np.where(stop, 1.0, b)
        mid = np.where(stop, 0.0, 1.0 / ((w1 / s + w2 / t) / (w1 + w2)))

        def end(h0, h1, m0, m1):
            d = ((2 * h0 + h1) * m0 - h0 * m1) / (h0 + h1); return np.where(np.sign(d) != np.sign(m0), 0.0, np.where((np.sign(m0) != np.sign(m1)) & (np.abs(d) > 3 * np.abs(m0)), 3 * m0, d))
        return np.concatenate([_row(end(h[0], h[1], m[0], m[1])), mid, _row(end(h[-1], h[-2], m[-1], m[-2]))])


class Akima1DInterpolator(CubicHermiteSpline):
    """Akima's cubic pieces, whose slopes depend only on the points near by; method 'makima' overshoots less"""

    def __init__(self, x, y, axis=0, *, method='akima', extrapolate=None):
        if method not in ('akima', 'makima'): raise NotImplementedError(f'`method`={method} is unsupported.')
        x, h, y, axis, _ = _prepare(x, y, axis)
        if y.dtype.kind == 'c': raise ValueError("`Akima1DInterpolator` only works with real values for `y`. ")
        h = h.reshape((-1,) + (1,) * (y.ndim - 1)); s = np.diff(y, axis=0) / h
        if x.size == 2: d = np.concatenate([s, s])
        else:
            a1 = 2 * s[0] - s[1]; a0 = 2 * a1 - s[0]; b1 = 2 * s[-1] - s[-2]; b0 = 2 * b1 - s[-1]; m = np.concatenate([_row(a0), _row(a1), s, _row(b1), _row(b0)]); g = np.abs(np.diff(m, axis=0))
            if method == 'makima': g = g + np.abs(m[1:] + m[:-1]) / 2
            f1, f2 = g[2:], g[:-2]; f = f1 + f2; top = float(f.max()) if f.size else 0.0; ok = f > 1e-9 * top; q = np.where(ok, f, 1.0)
            d = np.where(ok, f1 / q * m[1:-2] + f2 / q * m[2:-1], 0.5 * (m[3:] + m[:-3]))
        self._set(x, y, d, axis, False if extrapolate is None else extrapolate)
    def extend(self, c, x): raise NotImplementedError('Extending a 1-D Akima interpolator is not yet implemented')


class CubicSpline(CubicHermiteSpline):
    """The cubic spline through the points, with two continuous derivatives. bc_type: 'not-a-knot', 'clamped', 'natural', 'periodic', or a pair of (order, value)"""

    def __init__(self, x, y, axis=0, bc_type='not-a-knot', extrapolate=None):
        x, h, y, axis, _ = _prepare(x, y, axis); n = x.size; bc, y = self._ends(bc_type, y, n); extrapolate = ('periodic' if bc[0] == 'periodic' else True) if extrapolate is None else extrapolate
        if y.size == 0: self.c, self.x, self.axis, self.extrapolate = np.zeros((4, n - 1) + tuple(y.shape[1:])), x, axis, extrapolate; return
        H = h.reshape((-1,) + (1,) * (y.ndim - 1)); m = np.diff(y, axis=0) / H; zero = np.zeros_like(y[0])
        if n == 2: bc = [(1, m[0]) if b == 'not-a-knot' else b for b in bc]
        if n == 3 and bc[0] == bc[1] == 'not-a-knot':                                             # one parabola through the three points
            A = np.zeros((3, 3)); A[0, 0] = A[0, 1] = A[2, 1] = A[2, 2] = 1.0; A[1, 0], A[1, 1], A[1, 2] = h[1], 2 * (h[0] + h[1]), h[0]
            b = np.stack([2 * m[0], 3 * (h[0] * m[1] + h[1] * m[0]), 2 * m[1]]); d = _solve(A, b)
        elif n == 3 and bc[0] == 'periodic':
            t = (m / H).sum(axis=0) / (1.0 / H).sum(axis=0); d = np.stack([t, t, t])
        elif n == 2 and bc[0] == 'periodic': d = np.stack([zero, zero])
        else:
            low, mid, high = (np.zeros(n) for _ in range(3)); b = np.zeros_like(y); mid[1:-1] = 2 * (h[:-1] + h[1:]); high[1:-1] = h[:-1]; low[1:-1] = h[1:]; b[1:-1] = 3 * (H[1:] * m[:-1] + H[:-1] * m[1:])
            if bc[0] == 'periodic':                                                             # the last point is the first: a ring
                k = n - 1; diag = np.concatenate([_row(2 * (h[-1] + h[0])), mid[1:-1]]); up = np.concatenate([h[-1:], high[1:-1]]); dn = np.concatenate([h[:1], low[1:-1]]); r = np.concatenate([_row(3 * (h[0] * m[-1] + h[-1] * m[0])), b[1:-1]])
                u = np.zeros((k, 1)); g = -float(diag[0]); u[0, 0] = g; u[-1, 0] = up[-1]; v = float(dn[0]) / g; diag = np.array(diag); diag[-1] = diag[-1] - up[-1] * v; diag[0] = diag[0] - g
                q = _tri(dn, diag, up, np.concatenate([r.reshape(k, -1), u.astype(r.dtype) if r.dtype.kind == 'c' else u], axis=1)); s, z = q[:, :-1], q[:, -1:]; s = s - z * ((s[0] + v * s[-1]) / (1 + z[0] + v * z[-1])); d = np.concatenate([s, s[:1]]).reshape(y.shape)
            else:
                b0, b1 = bc
                if b0 == 'not-a-knot': w = float(x[2] - x[0]); mid[0], high[0] = h[1], w; b[0] = ((h[0] + 2 * w) * h[1] * m[0] + h[0] ** 2 * m[1]) / w
                elif b0[0] == 1: mid[0], high[0] = 1, 0; b[0] = b0[1]
                else: mid[0], high[0] = 2 * h[0], h[0]; b[0] = -0.5 * b0[1] * h[0] ** 2 + 3 * (y[1] - y[0])
                if b1 == 'not-a-knot': w = float(x[-1] - x[-3]); mid[-1], low[-1] = h[-2], w; b[-1] = (h[-1] ** 2 * m[-2] + (2 * w + h[-1]) * h[-2] * m[-1]) / w
                elif b1[0] == 1: mid[-1], low[-1] = 1, 0; b[-1] = b1[1]
                else: mid[-1], low[-1] = 2 * h[-1], h[-1]; b[-1] = 0.5 * b1[1] * h[-1] ** 2 + 3 * (y[-1] - y[-2])
                d = _tri(low, mid, high, b.reshape(n, -1)).reshape(y.shape)
        self._set(x, y, d, axis, extrapolate)

    @staticmethod
    def _ends(bc, y, n):
        if isinstance(bc, str):
            if bc == 'periodic':
                if not np.allclose(y[0], y[-1], rtol=1e-15, atol=1e-15): raise ValueError(f"The first and last `y` point along axis {0} must be identical (within machine precision) when bc_type='periodic'.")
            bc = (bc, bc)
        elif len(bc) != 2: raise ValueError('`bc_type` must contain 2 elements to specify start and end conditions.')
        elif 'periodic' in [b for b in bc if isinstance(b, str)]: raise ValueError("'periodic' `bc_type` is defined for both curve ends and cannot be used with other boundary conditions.")
        out = []
        for b in bc:
            if isinstance(b, str):
                if b == 'clamped': out.append((1, np.zeros_like(y[0])))
                elif b == 'natural': out.append((2, np.zeros_like(y[0])))
                elif b in ('not-a-knot', 'periodic'): out.append(b)
                else: raise ValueError(f"bc_type={b} is not allowed.")
            else:
                try: order, value = b
                except Exception as e: raise ValueError('A specified derivative value must be given in the form (order, value).') from e
                if order not in (1, 2): raise ValueError('The specified derivative order must be 1 or 2.')
                value = f64(value)
                if tuple(value.shape) != tuple(y.shape[1:]): raise ValueError(f'`deriv_value` shape {tuple(value.shape)} is not the expected one {tuple(y.shape[1:])}.')
                if value.dtype.kind == 'c' and y.dtype.kind != 'c': y = y.astype('complex128')
                out.append((order, value))
        return out, y


def _solve(A, b): return np.linalg.solve(A.astype(b.dtype) if b.dtype.kind == 'c' else A, b.reshape(b.shape[0], -1)).reshape(b.shape)
def _tri(low, mid, high, b):
    """A tridiagonal system"""
    n = mid.size; w = 3; at = np.clip(np.arange(n) - 1, 0, None); A = np.zeros((n, w)); A[1:, 0], A[1:, 1], A[1:, 2] = low[1:], mid[1:], high[1:]; A[0, 0], A[0, 1] = mid[0], high[0]; return band_solve(at, A, b, n)[0]


def band_solve(at, A, y, n):
    """Least squares with a banded matrix (row i: A[i] from column at[i] on): the solution and the sum of squares left"""
    rows, w = A.shape; rest = []; at = _flat(at.astype('int64'))

    def f(y):
        R, z = np.empty((n, w)), np.empty((n, y.shape[1])); r = _S.bandls(rows, n, w, y.shape[1], at, np.array(A), np.array(y), R, z)
        if r < 0: raise np.linalg.LinAlgError(f'the matrix is singular (column {int(-r - 1)})')
        rest.append(r); return z
    return _parts(f, y), sum(rest)


def pchip_interpolate(xi, yi, x, der=0, axis=0):
    """Values, or derivatives of the orders der, of the PCHIP interpolant"""
    P = PchipInterpolator(xi, yi, axis=axis); return P(x) if isinstance(der, int) and der == 0 else P(x, der) if isinstance(der, int) else [P(x, d) for d in der]


class NdPPoly:
    """Products of piecewise polynomials: c has the powers of every dimension first, then the pieces of every dimension"""

    def __init__(self, c, x, extrapolate=None):
        self.x = tuple(_flat(f64(v)) for v in x); self.c = _flat(np.array(f64(c))); self.extrapolate = True if extrapolate is None else bool(extrapolate); d = len(self.x)
        if any(v.ndim != 1 for v in self.x): raise ValueError('x arrays must all be 1-dimensional')
        if any(v.size < 2 for v in self.x): raise ValueError('x arrays must all contain at least 2 points')
        if self.c.ndim < 2 * d: raise ValueError('c must have at least 2*len(x) dimensions')
        if any((np.diff(v) < 0).any() for v in self.x): raise ValueError('x-coordinates are not in increasing order')
        if any(a != b.size - 1 for a, b in zip(self.c.shape[d:2 * d], self.x)): raise ValueError('x and c do not agree on the number of intervals')
    @classmethod
    def construct_fast(cls, c, x, extrapolate=None): r = object.__new__(cls); r.c, r.x, r.extrapolate = c, tuple(x), True if extrapolate is None else extrapolate; return r

    def __call__(self, x, nu=None, extrapolate=None):
        e = self.extrapolate if extrapolate is None else bool(extrapolate); d = len(self.x); x = f64(x); shape = tuple(x.shape[:-1]); z = x.reshape(-1, x.shape[-1]); nu = [0] * d if nu is None else [int(v) for v in nu]
        if any(v < 0 for v in nu): raise ValueError('derivatives cannot be negative')
        i = [np.clip(np.searchsorted(v, z[:, j], side='right') - 1, 0, v.size - 2) for j, v in enumerate(self.x)]; c = np.moveaxis(self.c, list(range(d, 2 * d)), list(range(d)))[tuple(i)]      # points, powers..., rest
        for j in range(d):                                                                         # one dimension after the other, by Horner's scheme
            k = c.shape[1]; s = (z[:, j] - self.x[j][i[j]]).reshape((-1,) + (1,) * (c.ndim - 2)); r = c[:, 0] * 0.0
            for p in range(k - 1, nu[j] - 1, -1): r = r * s + c[:, k - 1 - p] * float(math.prod(range(p - nu[j] + 1, p + 1)))
            c = r
        if not e: out = sum(((z[:, j] < v[0]) | (z[:, j] > v[-1])).astype('int64') for j, v in enumerate(self.x)) > 0; c = np.where(out.reshape((-1,) + (1,) * (c.ndim - 1)), _NAN, c)
        return c.reshape(shape + tuple(self.c.shape[2 * d:]))

    def _one(self, axis):
        """The polynomials along one dimension, the others counted as data"""
        d = len(self.x); axis = axis % d; c = np.moveaxis(self.c, [axis, d + axis], [0, 1]); return PPoly.construct_fast(_flat(c), self.x[axis], self.extrapolate), lambda c: _flat(np.moveaxis(c, [0, 1], [axis, d + axis]))
    def derivative(self, nu):
        r = self
        for a, n in enumerate(nu): p, back = r._one(a); r = NdPPoly.construct_fast(back(p.derivative(n).c), self.x, self.extrapolate)
        return r
    def antiderivative(self, nu): return self.derivative([-n for n in nu])

    def integrate_1d(self, a, b, axis, extrapolate=None):
        d = len(self.x)
        if not -d <= axis < d: raise ValueError('axis is out of bounds')
        p, _ = self._one(axis); r = p.integrate(a, b, self.extrapolate if extrapolate is None else bool(extrapolate)); x = [v for i, v in enumerate(self.x) if i != axis % d]
        return r if not x else NdPPoly.construct_fast(_flat(r), x, self.extrapolate)
    def integrate(self, ranges, extrapolate=None):
        if len(ranges) != len(self.x): raise ValueError('Range not a sequence of correct length')
        r = self
        for a, b in ranges: r = r.integrate_1d(a, b, 0, extrapolate)
        return r


__all__ = public(globals(), 'band_solve')
