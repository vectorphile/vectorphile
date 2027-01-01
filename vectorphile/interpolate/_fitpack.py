"""Smoothing splines with knots chosen by themselves, after P. Dierckx's method (FITPACK): splrep and its relatives, UnivariateSpline, and splines of two variables"""
from __future__ import annotations
import math
import warnings

import vectorphile.numpy as np
from vectorphile._core import _vp_sci as _S
from vectorphile.interpolate import _bspline as _B
from vectorphile.interpolate._bspline import BSpline, _basis, _bspval, _dense, _not_a_knot, _splanti, _splder, make_interp_spline
from vectorphile.interpolate._poly import PPoly, _flat
from vectorphile.scipy._base import f64, public, real

_NAN = float('nan')


def _jumps(t, k):
    """How far the k-th derivative of every basis function jumps at the inner knots"""
    n = t.size - k - 1; fac = (n - k) / float(t[n] - t[k]); v = t.tolist(); return np.asarray([[_jump(v, l, l - k - 1 + j, k, fac) for j in range(k + 2)] for l in range(k + 1, n)]).reshape(-1, k + 2)
def _jump(t, l, q, k, fac):
    # (t[q + k + 1] - t[q]) / the product of (t[l] - t[i]) over the other knots i of the basis function q, scaled
    p = 1.0
    for i in range(q, q + k + 2):
        if i != l: p *= (t[l] - t[i]) * fac
    return (t[q + k + 1] - t[q]) * fac / p


def _root(p1, f1, p2, f2, p3, f3):
    """Where the rational function through three points is 0; and the two that enclose it"""
    if p3 > 0: h1, h2, h3 = f1 * (f2 - f3), f2 * (f3 - f1), f3 * (f1 - f2); p = -(p1 * p2 * h3 + p2 * p3 * h1 + p3 * p1 * h2) / (p1 * h1 + p2 * h2 + p3 * h3)
    else: p = (p1 * (f1 - f3) * f2 - p2 * (f2 - f3) * f1) / ((f1 - f2) * f3)
    return (p, p1, f1, p2, f2) if f2 < 0 else (p, p2, f2, p3, f3)
def _smooth(solve, fp0, s, fms, p):
    """The weight p of closeness for which the sum of squares is s: solve(p) -> (result, sum of squares)"""
    acc = 0.001 * s; p1, f1, p3, f3, near, far = 0.0, fp0 - s, -1.0, fms, False, False
    for _ in range(20):
        r, fp = solve(p); f2, p2 = fp - s, p
        if abs(f2) < acc: return r, fp, 0
        if not far:
            if f2 - f3 <= acc:                                                                  # p is too large
                p3, f3, p = p2, f2, p * 0.04
                if p <= p1: p = p1 * 0.9 + p2 * 0.1
                continue
            far = f2 < 0
        if not near:
            if f1 - f2 <= acc:                                                                  # p is too small
                p1, f1, p = p2, f2, p / 0.04
                if p3 >= 0 and p >= p3: p = p2 * 0.1 + p3 * 0.9
                continue
            near = f2 > 0
        if f2 >= f1 or f2 <= f3: return r, fp, 2
        p, p1, f1, p3, f3 = _root(p1, f1, p2, f2, p3, f3)
    return r, fp, 3


def _cells(X, e, inner, ring=False):
    """The squares of the errors between the knots; a point on a knot counts half on either side"""
    part, edge, l, a = [0.0] * (len(inner) + 1), inner + [math.inf], 0, 0.0
    for x, v in zip(X, e):
        if x >= edge[l]: part[l] = a + v / 2; l += 1; a = v / 2
        else: a += v
    part[l] += a
    if ring: part[-1] += e[0]                                                                      # the first point also ends the last stretch
    return part


class _Curve:
    """Points x with values Y (one column per dimension), and the splines fitted to them"""

    def __init__(self, x, Y, w, k, xb, xe, per=False):
        self.x, self.Y, self.w, self.k, self.per, self.m = _flat(x), Y, w, k, per, x.size; self.ends = [xb], [xe]; self.WY = _flat(Y * w[:, None]); self.steps, self.fresh = [], False
        if per: self.x, self.Y, self.w, self.WY = _flat(x[:-1]), Y[:-1], w[:-1], _flat(self.WY[:-1])

    def knots(self, inner):
        k = self.k
        if not self.per: return np.asarray(self.ends[0] * (k + 1) + inner + self.ends[1] * (k + 1))
        g = self.ends[0] + inner; T = self.ends[1][0] - self.ends[0][0]; n = len(g); return np.asarray([g[i % n] + T * (i // n) for i in range(-k, n + k + 1)])

    def solve(self, t, p=None):
        """Coefficients, sum of squares, errors of the points and the mean pivot; with p, smoothed"""
        k = self.k; n = t.size - k - 1; at, B = _basis(t, k, self.x); A, y, w = B * self.w[:, None], self.WY, k + 1
        if self.per: return self._ring(t, at, A, n, p)
        if p is not None:
            J = _jumps(t, k) / p; A = np.concatenate([np.concatenate([A, np.zeros((A.shape[0], 1))], axis=1), J]); at = np.concatenate([at, np.arange(J.shape[0])]); y = np.concatenate([y, np.zeros((J.shape[0], y.shape[1]))]); w += 1
            o = np.argsort(at, kind='stable'); at, A, y = at[o], A[o], y[o]
        R, z = np.empty((n, w)), np.empty((n, y.shape[1])); r = _S.bandls(at.size, n, w, y.shape[1], _flat(at.astype('int64')), np.array(A), np.array(y), R, z)
        if r < 0: raise ValueError('the points do not settle every coefficient: too many knots for them')
        e = self.errors(t, z); return z, float(e.sum()), e, float(R[:, 0].sum()) / n
    def errors(self, t, c): return ((self.WY - _bspval(t, c, self.k, self.x, 0, True) * self.w[:, None]) ** 2).sum(axis=1)
    def _ring(self, t, at, A, n, p):
        k = self.k; N = n - k; M = np.zeros((at.size, N)); i = np.arange(at.size)
        for j in range(k + 1): np.add.at(M, (i, (at + j) % N), A[:, j])
        y = self.WY
        if p is not None:
            T = float(t[n] - t[k]); v = t.tolist(); fac = N / T; full = [v[i % N + k] + T * (i // N) for i in range(-2 * k - 2, N + 3 * k + 4)]; off = 2 * k + 2; D = np.zeros((N, N))      # full[off + i]: the i-th knot, counted from the start of the period
            for l in range(1, N):                                                                  # not at the seam, as in FITPACK
                for q in range(l - k - 1, l + 1): D[l, (q + k) % N] = D[l, (q + k) % N] + _jump(full, off + l, off + q, k, fac)
            M = np.concatenate([M, D / p]); y = np.concatenate([y, np.zeros((N, y.shape[1]))])
        Q, R = np.linalg.qr(M); d = np.abs(np.diagonal(R))
        c = np.linalg.solve(R, Q.T @ y) if float(d.min()) > 1e-13 * float(d.max()) else np.linalg.lstsq(M, y, rcond=None)[0]
        c = c[np.arange(n) % N]; e = self.errors(t, c); return c, float(e.sum()), e, float(d.sum()) / N

    def fit(self, s, nest=None):
        """Knots are added where the errors are largest until the sum of squares falls below s; then the jumps are smoothed until it is s"""
        k, m, x = self.k, self.m, self.x; X = x.tolist() + (self.ends[1] if self.per else []); acc = 0.001 * s; most = m - 1 if self.per else m - k - 1; room = 10 ** 9 if nest is None else max(0, nest - 2 * k - 2); inner, cells, plus, old, first, full = [], None, 0, 0.0, None, False
        if s <= 0 or most <= 0: return self.through() if room >= most else self._cut(room)
        if self.per:
            W = self.w ** 2; c = (self.Y * W[:, None]).sum(axis=0) / W.sum(); first = float((W[:, None] * (self.Y - c) ** 2).sum())
            if first - s < acc: t = self.knots([]); return t, np.concatenate([c[None]] * (t.size - k - 1)), first, -2
            old, plus, mid = first, 1, (m + 1) // 2; inner, cells = [X[mid - 1]], [mid - 2, m - 1 - mid]; self.steps.append(self.knots([]))
        else: cells = [m - 2]
        for _ in range(m):
            t = self.knots(inner); c, fp, e, pivot = self.solve(t); self.steps.append(t); first = fp if first is None else first; ms = fp - s
            if abs(ms) < acc: return t, c, fp, 0 if inner else -2
            if ms < 0: break
            if len(inner) >= most: return self.through()
            if len(inner) >= room: return t, c, fp, 1
            if plus:
                n1 = plus * 2
                if old - fp > acc: n1 = int(plus * ms / (old - fp))
                plus = min(plus * 2, max(n1, plus // 2, 1))
            else: plus = 1
            old = fp; part = _cells(X, e.tolist(), inner, self.per)
            for turn in range(plus):
                if turn and self.fresh: part = _cells(X, self.solve(self.knots(inner))[2].tolist(), inner, self.per)
                j, top, at, begin = None, -1.0, 0, 1
                for q, (f, r) in enumerate(zip(part, cells)):
                    if r and f > top: j, top, at = q, f, begin
                    begin += r + 1
                if j is None: break
                r = cells[j]; h = r // 2 + 1; inner.insert(j, X[at + h - 1]); part[j:j + 1] = [top * (h - 1) / r, top * (r - h) / r]; cells[j:j + 1] = [h - 1, r - h]
                if len(inner) >= most: t, c, fp, _ = self.through(); _, _, _, pivot = self.solve(t); ms = fp - s; full = True; break
                if len(inner) >= room: break
            if full: break
        if not inner: return t, c, fp, -2
        def at(p): r = self.solve(t, p); return r[0], r[1]
        c, fp, flag = _smooth(at, first, s, ms, 1 / pivot); return t, c, fp, flag

    def through(self):
        k, x = self.k, self.x
        if self.per: v = x.tolist(); t = self.knots(v[1:] if k % 2 else [(a + b) / 2 for a, b in zip(v, v[1:])]); self.steps.append(t); return t, self.solve(t)[0], 0.0, -1
        t = _not_a_knot(x, k); t = np.asarray(self.ends[0] * (k + 1) + t[k + 1:-k - 1].tolist() + self.ends[1] * (k + 1)); self.steps.append(t); c, *_ = self.solve(t); return t, c, 0.0, -1
    def _cut(self, room):
        t = _not_a_knot(self.x, self.k); g = t[self.k + 1:-self.k - 1].tolist(); g = [g[int(i * len(g) / room)] for i in range(room)] if room else []; t = self.knots(g); c, fp, *_ = self.solve(t); return t, c, fp, 1


_SAY = {0: 'The spline has a residual sum of squares fp such that abs(fp-s)/s<=0.001', -1: 'The spline is an interpolating spline (fp=0)', -2: 'The spline is weighted least-squares polynomial of degree k.',
        1: 'The required storage space exceeds the available storage space', 2: 'A theoretically impossible result was found during the iteration process for finding a smoothing spline', 3: 'The maximal number of iterations (20) allowed for finding smoothing spline with fp=s has been reached.'}
def _curve(x, Y, w, k, xb, xe, per=False):
    x, Y = real(x), real(Y); m = x.size; w = np.ones(m) if w is None else real(w); k = int(k)
    if not 1 <= k <= 5: raise TypeError(f'Given degree of the spline (k={k}) is not supported. (1<=k<=5)')
    if m <= k: raise TypeError('m > k must hold')
    if w.size != m or Y.shape[0] != m: raise TypeError('Lengths of the first three arguments must be equal')
    if (np.diff(x) < 0).any() or (np.diff(x) == 0).any() and per: raise ValueError('Error on input data')
    if per: Y = np.concatenate([Y[:-1], Y[:1]])
    xb, xe = float(x[0]) if xb is None else float(xb), float(x[-1]) if xe is None else float(xe)
    if xb > float(x[0]) or xe < float(x[-1]) or (w <= 0).any(): raise ValueError('Error on input data')
    return _Curve(x, Y, w, k, xb, xe, per)
def _pad(t, c): return np.concatenate([c, np.zeros((t.size - c.shape[0],) + tuple(c.shape[1:]))])


def splrep(x, y, w=None, xb=None, xe=None, k=3, task=0, s=None, t=None, full_output=0, per=0, quiet=1):
    """(t, c, k) of a smoothing spline: as few knots as let the weighted sum of squares be at most s"""
    y = real(y); m = y.shape[0]; s = (0.0 if w is None else m - math.sqrt(2 * m)) if s is None else float(s); C = _curve(x, y.reshape(m, 1), w, k, xb, xe, bool(per))
    if t is not None or task == -1:
        if t is None: raise TypeError('Knots must be given for task=-1')
        T = C.knots(real(t).tolist())
        try: c, fp, *_ = C.solve(T); flag = 0
        except ValueError as e: raise ValueError('Error on input data') from e
    else: T, c, fp, flag = C.fit(s)
    if flag > 0 and not full_output: warnings.warn(_SAY[flag], RuntimeWarning, stacklevel=2)
    tck = _flat(T), _flat(_pad(T, c)[:, 0]), int(k); return (tck, fp, flag, _SAY[flag]) if full_output else tck


def splprep(x, w=None, u=None, ub=None, ue=None, k=3, task=0, s=None, t=None, full_output=0, nest=None, per=0, quiet=1):
    """(tck, u) of a smoothing curve through points in space; x holds one row for every coordinate"""
    X = np.stack([real(v) for v in x]); m = X.shape[1]
    if per and (np.abs(X[:, 0] - X[:, -1]) > 0).any(): X = np.concatenate([X[:, :-1], X[:, :1]], axis=1)
    if u is None: d = np.cumsum(np.sqrt((np.diff(X, axis=1) ** 2).sum(axis=0))); u = np.concatenate([np.zeros(1), d / d[-1]])
    else: u = real(u)
    if (np.diff(u) <= 0).any(): raise ValueError('Invalid inputs.')
    s = m - math.sqrt(2 * m) if s is None else float(s); C = _curve(u, X.T, w, k, ub, ue, bool(per))
    if t is not None: T = C.knots(real(t).tolist()); c, fp, *_ = C.solve(T); flag = 0
    else: T, c, fp, flag = C.fit(s, nest)
    tck = _flat(T), [_flat(c[:, j]) for j in range(c.shape[1])], int(k); return ((tck, u), fp, flag, _SAY[flag]) if full_output else (tck, u)


def _open(tck):
    if isinstance(tck, BSpline): return tck.t, tck.c, tck.k
    t, c, k = tck; return f64(t), c, int(k)
def _many(c): return isinstance(c, (list, tuple)) and len(c) and hasattr(c[0], '__len__') and not isinstance(c[0], (int, float)) or hasattr(c, 'ndim') and c.ndim > 1


def splev(x, tck, der=0, ext=0):
    """Values or derivatives. ext: 0 goes on beyond the ends, 1 gives 0 there, 2 raises, 3 stays at the value of the end"""
    if isinstance(tck, BSpline) and tck.c.ndim > 1: raise ValueError('Calling splev() with BSpline objects with c.ndim > 1 is not allowed. Use BSpline.__call__(x) instead.')
    t, c, k = _open(tck)
    if _many(c): return [splev(x, (t, v, k), der, ext) for v in c]
    if not 0 <= der <= k: raise ValueError(f'0<=der={der}<=k={k} must hold')
    if ext not in (0, 1, 2, 3): raise ValueError(f'ext = {ext} not in (0, 1, 2, 3) ')
    x = real(x); z = x.reshape(-1); c = real(c); a, b = t[k], t[t.size - k - 1]; out = (z < a) | (z > b)
    if ext == 2 and out.any(): raise ValueError('Invalid input data')
    r = _bspval(t, c[:t.size - k - 1], k, np.clip(z, a, b) if ext == 3 and der == 0 else z, der, True); r = np.where(out, 0.0, r) if ext == 1 else r; return r.reshape(x.shape)
def splint(a, b, tck, full_output=0):
    """The integral from a to b; the spline is 0 outside its knots"""
    t, c, k = _open(tck)
    if _many(c): return [splint(a, b, (t, v, k), full_output) for v in c]
    c = real(c); n = t.size - k - 1; T, C, K = _splanti((t, _pad(t, c[:n]), k)); lo, hi = float(t[k]), float(t[n]); v = _bspval(T, C[:T.size - K - 1], K, np.asarray([min(max(float(a), lo), hi), min(max(float(b), lo), hi)]), 0, True); r = float(v[1] - v[0])
    return (r, _areas(t, k, float(a), float(b))) if full_output else r
def _areas(t, k, a, b):
    n = t.size - k - 1; T, C, K = _splanti((t, _pad(t, np.eye(n)), k)); lo, hi = float(t[k]), float(t[n]); v = _bspval(T, C[:T.size - K - 1], K, np.asarray([min(max(a, lo), hi), min(max(b, lo), hi)]), 0, True); return v[1] - v[0]
def sproot(tck, mest=10):
    """The zeros of a cubic spline"""
    t, c, k = _open(tck)
    if k != 3: raise ValueError('sproot works only for cubic (k=3) splines')
    if _many(c): return [sproot((t, v, k), mest) for v in c]
    if t.size < 8: raise TypeError(f'The number of knots {t.size}>=8')
    r = PPoly.from_spline((t, real(c), k), False).roots(discontinuity=False); lo, hi = t[3], t[t.size - 4]; r = r[~np.isnan(r)]; return r[(r >= lo) & (r <= hi)]
def spalde(x, tck):
    """All derivatives, from the 0th to the k-th, at every x"""
    t, c, k = _open(tck)
    if _many(c): return [spalde(x, (t, v, k)) for v in c]
    z = real(x); r = np.stack([_bspval(t, real(c)[:t.size - k - 1], k, z.reshape(-1), d, True) for d in range(k + 1)], axis=1); return r[0] if z.ndim == 0 else [r[i] for i in range(r.shape[0])]
def splder(tck, n=1):
    """The spline of the n-th derivative"""
    if isinstance(tck, BSpline): return tck.derivative(n)
    t, c, k = _open(tck); return _splder((t, real(c), k), n)
def splantider(tck, n=1):
    if isinstance(tck, BSpline): return tck.antiderivative(n)
    t, c, k = _open(tck); return _splanti((t, real(c), k), n)
def insert(x, tck, m=1, per=0):
    """The same spline with x as a further knot, m times"""
    if isinstance(tck, BSpline): return tck.insert_knot(x, m)
    t, c, k = _open(tck)
    if _many(c): r = [insert(x, (t, v, k), m, per) for v in c]; return r[0][0], [v[1] for v in r], k
    c = real(c)[:t.size - k - 1]
    for _ in range(m): t, c = _B._insert(t, c, k, float(x))
    return t, _pad(t, c), k


def generate_knots(x, y, *, w=None, xb=None, xe=None, k=3, s=0, nest=None, bc_type=None):
    """The sets of knots tried on the way to a smoothing spline"""
    y = real(y); C = _curve(x, y.reshape(y.shape[0], -1), w, k, xb, xe, bc_type == 'periodic'); C.fresh = True; C.fit(float(s), nest); yield from C.steps
def make_splrep(x, y, *, w=None, xb=None, xe=None, k=3, s=0, t=None, nest=None, bc_type=None):
    """A smoothing spline as a BSpline"""
    y = real(y); C = _curve(x, y.reshape(y.shape[0], 1), w, k, xb, xe, bc_type == 'periodic'); C.fresh = True
    if t is None: T, c, *_ = C.fit(float(s), nest)
    else: T = _flat(real(t)); c = _with(C, T, float(s))
    return BSpline.construct_fast(_flat(T), _flat(c[:, 0]), int(k), 'periodic' if bc_type == 'periodic' else True)
def _with(C, t, s):
    c, fp, _, pivot = C.solve(t)
    if fp >= s or s == 0: return c
    first = C.solve(C.knots([]))[1]; return _smooth(lambda p: C.solve(t, p)[:2], first, s, fp - s, 1 / pivot)[0] if first > s else C.solve(t, 1e-10)[0]
def make_splprep(x, *, w=None, u=None, ub=None, ue=None, k=3, s=0, t=None, nest=None, bc_type=None):
    """A smoothing curve in space as a BSpline, with the parameters of the points"""
    X = np.stack([real(v) for v in x]); per = bc_type == 'periodic'
    if u is None: d = np.cumsum(np.sqrt((np.diff(X, axis=1) ** 2).sum(axis=0))); u = np.concatenate([np.zeros(1), d / d[-1]])
    else: u = real(u)
    C = _curve(u, X.T, w, k, ub, ue, per); C.fresh = True
    if t is None: T, c, *_ = C.fit(float(s), nest)
    else: T = _flat(real(t)); c = _with(C, T, float(s))
    return BSpline.construct_fast(_flat(T), _flat(c), int(k), 'periodic' if per else True, axis=1), u


# ── one variable ─────────────────────────────────────────────────────────────

_EXT = {0: 0, 1: 1, 2: 2, 3: 3, 'extrapolate': 0, 'zeros': 1, 'raise': 2, 'const': 3}


class UnivariateSpline:
    """A smoothing spline of degree k: as few knots as keep the weighted sum of squares at most s (the number of points, if not given)"""

    def __init__(self, x, y, w=None, bbox=(None, None), k=3, s=None, ext=0, check_finite=False):
        x, y, w, bbox, self.ext = self.validate_input(x, y, w, bbox, k, s, ext, check_finite); self._C = _curve(x, y.reshape(-1, 1), w, k, bbox[0], bbox[1]); self._s = float(x.size if s is None else s); self._fit()
    @staticmethod
    def validate_input(x, y, w, bbox, k, s, ext, check_finite):
        x, y, bbox = real(x), real(y), list(bbox); w = None if w is None else real(w)
        if check_finite and not all(np.isfinite(v).all() for v in (x, y) + (() if w is None else (w,))): raise ValueError('x and y array must not contain NaNs or infs.')
        if s is None or s > 0:
            if not (np.diff(x) >= 0).all(): raise ValueError('x must be increasing if s > 0')
        elif not (np.diff(x) > 0).all(): raise ValueError('x must be strictly increasing if s = 0')
        if x.size != y.size: raise ValueError('x and y should have a same length')
        if w is not None and not x.size == y.size == w.size: raise ValueError('x, y, and w should have a same length')
        if len(bbox) != 2: raise ValueError('bbox shape should be (2,)')
        if not 1 <= k <= 5: raise ValueError('k should be 1 <= k <= 5')
        if s is not None and not s >= 0: raise ValueError('s should be s >= 0.0')
        if ext not in _EXT: raise ValueError(f'Unknown extrapolation mode {ext}.')
        return x, y, w, bbox, _EXT[ext]
    def _fit(self):
        t, c, self._fp, flag = self._C.fit(self._s); self._set(t, c[:, 0], self._C.k)
        if flag > 0: warnings.warn(_SAY[flag], stacklevel=3)
    def _set(self, t, c, k): self._eval_args = _flat(t), _flat(_pad(t, c)), k
    @classmethod
    def _from_tck(cls, tck, ext=0): r = object.__new__(cls); r._eval_args, r.ext, r._fp = tck, ext, _NAN; return r
    def set_smoothing_factor(self, s): self._s = float(s); self._fit()

    def __call__(self, x, nu=0, ext=None):
        x = real(x)
        if x.size == 0: return np.empty(0)
        e = self.ext if ext is None else _EXT.get(ext)
        if e is None: raise ValueError(f'Unknown extrapolation mode {ext}.')
        return splev(x, self._eval_args, nu, e)
    def get_knots(self): t, _, k = self._eval_args; return t[k:t.size - k]
    def get_coeffs(self): t, c, k = self._eval_args; return c[:t.size - k - 1]
    def get_residual(self): return self._fp
    def integral(self, a, b): return splint(a, b, self._eval_args)
    def derivatives(self, x): return spalde(x, self._eval_args)
    def roots(self):
        if self._eval_args[2] == 3: return sproot(self._eval_args)
        raise NotImplementedError('finding roots unsupported for non-cubic splines')
    def derivative(self, n=1): return UnivariateSpline._from_tck(splder(self._eval_args, n), 1 if self.ext == 3 else self.ext)
    def antiderivative(self, n=1): return UnivariateSpline._from_tck(splantider(self._eval_args, n), self.ext)


class InterpolatedUnivariateSpline(UnivariateSpline):
    """The spline through all points"""
    def __init__(self, x, y, w=None, bbox=(None, None), k=3, ext=0, check_finite=False):
        x, y, w, bbox, self.ext = self.validate_input(x, y, w, bbox, k, 0, ext, check_finite); self._C = _curve(x, y.reshape(-1, 1), w, k, bbox[0], bbox[1]); self._s = 0.0; self._fit()


class LSQUnivariateSpline(UnivariateSpline):
    """The closest spline with the inner knots t"""
    def __init__(self, x, y, t, w=None, bbox=(None, None), k=3, ext=0, check_finite=False):
        x, y, w, bbox, self.ext = self.validate_input(x, y, w, bbox, k, None, ext, check_finite); self._C = C = _curve(x, y.reshape(-1, 1), w, k, bbox[0], bbox[1]); T = C.knots(real(t).tolist()); n = T.size
        bad = 'Interior knots t must satisfy Schoenberg-Whitney conditions'
        if not (T[k + 1:n - k] - T[k:n - k - 1] > 0).all(): raise ValueError(bad)
        try: c, self._fp, *_ = C.solve(T)
        except ValueError as e: raise ValueError(bad) from e
        self._set(T, c[:, 0], k)


# ── two variables ────────────────────────────────────────────────────────────

class BivariateSpline:
    """What the splines of two variables have in common"""

    def _set(self, tx, ty, c, kx, ky, fp): self.tck, self.degrees, self.fp = (_flat(tx), _flat(ty), _flat(c.reshape(-1))), (kx, ky), fp
    def _grid(self): (tx, ty, c), (kx, ky) = self.tck, self.degrees; return tx, ty, c.reshape(tx.size - kx - 1, ty.size - ky - 1), kx, ky
    def get_residual(self): return self.fp
    def get_knots(self): return self.tck[:2]
    def get_coeffs(self): return self.tck[2]
    def _values(self, x, y, dx, dy, grid): return _surface(*self._grid(), x, y, dx, dy, grid)

    def __call__(self, x, y, dx=0, dy=0, grid=True):
        x, y = real(x), real(y)
        if grid and x.size and y.size and ((np.diff(x) < 0).any() or (np.diff(y) < 0).any()): raise ValueError('x must be sorted to evaluate on a grid.' if (np.diff(x) < 0).any() else 'y must be sorted to evaluate on a grid.')
        return self._values(x, y, dx, dy, grid)
    def ev(self, xi, yi, dx=0, dy=0): return self(xi, yi, dx=dx, dy=dy, grid=False)
    def partial_derivative(self, dx, dy):
        if dx < 0 or dy < 0: raise ValueError('order of derivative must be positive or zero')
        tx, ty, c, kx, ky = self._grid()
        if dx > kx or dy > ky: raise ValueError('order of derivative must be less than degree of spline')
        if dx: tx, c, k = _splder((tx, _pad(tx, c), kx), dx); kx = k; c = c[:tx.size - kx - 1]
        if dy: ty, d, k = _splder((ty, _pad(ty, c.T), ky), dy); ky = k; c = d[:ty.size - ky - 1].T
        r = BivariateSpline(); r._set(tx, ty, c, kx, ky, _NAN); return r
    def integral(self, xa, xb, ya, yb): tx, ty, c, kx, ky = self._grid(); return float(_areas(tx, kx, float(xa), float(xb)) @ c @ _areas(ty, ky, float(ya), float(yb)))


def _surface(tx, ty, c, kx, ky, x, y, dx=0, dy=0, grid=True):
    cut = lambda v, t, k: np.clip(v, t[k], t[t.size - k - 1])                                # outside, the value at the edge
    if grid:
        a = _bspval(tx, c, kx, cut(x.reshape(-1), tx, kx), dx, True); return _bspval(ty, a.T, ky, cut(y.reshape(-1), ty, ky), dy, True).T
    x, y = np.broadcast_arrays(x, y); at, A = _basis(tx, kx, cut(x.reshape(-1), tx, kx), dx); bt, B = _basis(ty, ky, cut(y.reshape(-1), ty, ky), dy); r = np.zeros(at.size)
    for i in range(kx + 1):
        for j in range(ky + 1): r = r + A[:, i] * B[:, j] * c[at + i, bt + j]
    return r.reshape(x.shape)


def _span(lo, hi, v): return (float(v.min()) if lo is None else float(lo)), (float(v.max()) if hi is None else float(hi))


class RectBivariateSpline(BivariateSpline):
    """A spline through values on a grid, or with s > 0 one that smooths them"""

    def __init__(self, x, y, z, bbox=(None, None, None, None), kx=3, ky=3, s=0, maxit=20):
        x, y, z = real(x), real(y), real(z)
        if not (np.diff(x) > 0).all(): raise ValueError('x must be strictly increasing')
        if not (np.diff(y) > 0).all(): raise ValueError('y must be strictly increasing')
        if x.size != z.shape[0]: raise ValueError('x dimension of z must have same number of elements as x')
        if y.size != z.shape[1]: raise ValueError('y dimension of z must have same number of elements as y')
        if not s >= 0: raise ValueError('s should be s >= 0.0')
        if len(bbox) != 4: raise ValueError('bbox shape should be (4,)')
        self._X, self._Y = _curve(x, z, None, kx, *bbox[:2]), _curve(y, z.T, None, ky, *bbox[2:]); r = self._through(z) if s == 0 else self._smoothed(z, float(s)); self._set(*r[:3], kx, ky, r[3])

    def _through(self, z): tx, a, *_ = self._X.through(); self._Y.WY = self._Y.Y = _flat(a.T); ty, c, *_ = self._Y.through(); return tx, ty, c.T, 0.0
    def _solve(self, z, tx, ty, p=None):
        X, Y = self._X, self._Y; X.WY = _flat(z); a = X.solve(tx, p if tx.size > 2 * X.k + 2 else None)[0]; Y.WY = _flat(a.T); c = Y.solve(ty, p if ty.size > 2 * Y.k + 2 else None)[0].T; e = (z - _surface(tx, ty, c, X.k, Y.k, X.x, Y.x)) ** 2; return c, float(e.sum()), e
    def _smoothed(self, z, s):
        X, Y = self._X, self._Y; in_, cells, first = ([], []), ([X.m - 2], [Y.m - 2]), None; most = X.m - X.k - 1, Y.m - Y.k - 1; gain, plus, last, old = [0.0, 0.0], [0, 0], None, None
        while True:
            tx, ty = X.knots(in_[0]), Y.knots(in_[1]); c, fp, e = self._solve(z, tx, ty); first = fp if first is None else first; ms = fp - s
            if abs(ms) < 0.001 * s: return tx, ty, c, fp
            if ms < 0: break
            if len(in_[0]) >= most[0] and len(in_[1]) >= most[1]: return self._through(z)
            if last is not None: gain[last] = old - fp
            old = fp; want = []
            for d in (0, 1):
                n = plus[d]; n1 = n * 2
                if n and gain[d] > 0.001 * s: n1 = int(n * ms / gain[d])
                want.append(min(n * 2, max(n1, n // 2, 1)) if n else 1)
            d = 0 if want[0] < want[1] or want[0] == want[1] and last != 0 else 1
            if len(in_[d]) >= most[d]: d = 1 - d
            last, plus[d] = d, want[d]; C = (X, Y)[d]; _more(C.x.tolist(), e.sum(axis=1 - d).tolist(), in_[d], cells[d], want[d], most[d])
        if not in_[0] and not in_[1]: return tx, ty, c, fp
        def at(p): r = self._solve(z, tx, ty, p); return r[0], r[1]
        c, fp, _ = _smooth(at, first, s, ms, 1.0); return tx, ty, c, fp


def _more(X, e, inner, cells, plus, most):
    """More knots where the errors are largest"""
    part = _cells(X, e, inner)
    for _ in range(plus):
        j, top, at, begin = None, -1.0, 0, 1
        for q, (f, r) in enumerate(zip(part, cells)):
            if r and f > top: j, top, at = q, f, begin
            begin += r + 1
        if j is None or len(inner) >= most: return
        r = cells[j]; h = r // 2 + 1; inner.insert(j, X[at + h - 1]); part[j:j + 1] = [top * (h - 1) / r, top * (r - h) / r]; cells[j:j + 1] = [h - 1, r - h]


def _scatter(x, y, z, w, tx, ty, kx, ky, p=None):
    """Least squares for points anywhere; of all solutions the smallest"""
    nx, ny = tx.size - kx - 1, ty.size - ky - 1; at, A = _basis(tx, kx, x); bt, B = _basis(ty, ky, y); M = np.zeros((x.size, nx * ny)); r = np.arange(x.size)
    for i in range(kx + 1):
        for j in range(ky + 1): M[r, (at + i) * ny + bt + j] = A[:, i] * B[:, j] * w
    b = z * w; N = M
    if p is not None:
        rows = []
        for t, k, n, other in ((tx, kx, nx, ny), (ty, ky, ny, nx)):
            J = _jumps(t, k)
            if J.shape[0]: D = _dense(np.arange(J.shape[0]), J, n); rows.append(np.kron(D, np.eye(other)) if t is tx else np.kron(np.eye(other), D))
        N = np.concatenate([M] + [v / p for v in rows]); b = np.concatenate([b, np.zeros(N.shape[0] - x.size)])
    c = np.linalg.lstsq(N, b, rcond=1e-15 if p is None else None)[0]; e = (M @ c - z * w) ** 2; return c.reshape(nx, ny), float(e.sum()), e
def _points(x, y, z, w, kx, ky):
    x, y, z = real(x), real(y), real(z); w = np.ones(x.size) if w is None else real(w)
    if not x.size == y.size == z.size: raise ValueError('x, y, and z should have a same length')
    if x.size != w.size: raise ValueError('x, y, z, and w should have a same length')
    if not (w >= 0).all(): raise ValueError('w should be positive')
    if x.size < (kx + 1) * (ky + 1): raise ValueError('The length of x, y and z should be at least (kx+1) * (ky+1)')
    return x, y, z, w
def _ends(t, k, lo, hi): return np.asarray([lo] * (k + 1) + sorted(t) + [hi] * (k + 1))


class LSQBivariateSpline(BivariateSpline):
    """The closest spline with the inner knots tx and ty, to points anywhere"""
    def __init__(self, x, y, z, tx, ty, w=None, bbox=(None,) * 4, kx=3, ky=3, eps=None):
        x, y, z, w = _points(x, y, z, w, kx, ky); (xa, xb), (ya, yb) = _span(*bbox[:2], x), _span(*bbox[2:], y); tx, ty = _ends(real(tx).tolist(), kx, xa, xb), _ends(real(ty).tolist(), ky, ya, yb); c, fp, _ = _scatter(x, y, z, w, tx, ty, kx, ky); self._set(tx, ty, c, kx, ky, fp)


class SmoothBivariateSpline(BivariateSpline):
    """A smoothing spline for points anywhere: knots are added until the weighted sum of squares is at most s (the number of points, if not given)"""

    def __init__(self, x, y, z, w=None, bbox=(None,) * 4, kx=3, ky=3, s=None, eps=1e-16):
        x, y, z, w = _points(x, y, z, w, kx, ky); m = x.size; s = float(m if s is None else s)
        if s < 0: raise ValueError('s should be s >= 0.0')
        (xa, xb), (ya, yb) = _span(*bbox[:2], x), _span(*bbox[2:], y); ix, iy, first = [], [], None; most = max(kx, ky) + int(math.sqrt(m / 2))
        while True:
            tx, ty = _ends(ix, kx, xa, xb), _ends(iy, ky, ya, yb); c, fp, e = _scatter(x, y, z, w, tx, ty, kx, ky); first = fp if first is None else first; ms = fp - s
            if abs(ms) <= 0.001 * s or fp < 1e-28 * float((z * w * z * w).sum() + 1e-300): break
            if ms < 0:
                if ix or iy: c, fp, _ = _smooth(lambda p: _scatter(x, y, z, w, tx, ty, kx, ky, p)[:2], first, s, ms, 1.0)
                break
            best = None                                                                           # a knot where the errors of a strip are largest, at the middle of their weight
            for d, (v, g, lo, hi) in enumerate(((x, ix, xa, xb), (y, iy, ya, yb))):
                edge = [lo] + sorted(g) + [hi]
                for a, b in zip(edge, edge[1:]):
                    i = (v >= a) & (v < b if b < hi else v <= b); f = float(e[i].sum()); q = float((e[i] * v[i]).sum()) / f if f > 0 else (a + b) / 2
                    if len(g) < most and int(i.sum()) > 1 and q - a > 1e-3 * (b - a) < b - q and (best is None or f > best[0]): best = f, d, q
            if best is None: warnings.warn('The required storage space exceeds the available storage space: nxest or nyest too small, or s too small.', stacklevel=2); break
            (ix, iy)[best[1]].append(best[2])
        self._set(tx, ty, c, kx, ky, fp)


def bisplrep(x, y, z, w=None, xb=None, xe=None, yb=None, ye=None, kx=3, ky=3, task=0, s=None, eps=1e-16, tx=None, ty=None, full_output=0, nxest=None, nyest=None, quiet=1):
    """[tx, ty, c, kx, ky] of a smoothing spline of two variables"""
    x, y, z = (real(v).reshape(-1) for v in (x, y, z)); m = x.size; box = (xb, xe, yb, ye); s = (0.0 if w is None else m - math.sqrt(2 * m)) if s is None else s
    if tx is not None: tx, ty = real(tx), real(ty); r = LSQBivariateSpline(x, y, z, tx[kx + 1:-kx - 1] if task == -1 and tx.size > 2 * kx + 1 else tx, ty[ky + 1:-ky - 1] if task == -1 and ty.size > 2 * ky + 1 else ty, w, box, kx, ky)
    else: r = SmoothBivariateSpline(x, y, z, w, box, kx, ky, s)
    tck = [*r.tck, kx, ky]; return (tck, r.fp, 0, _SAY[0]) if full_output else tck
def bisplev(x, y, tck, dx=0, dy=0):
    """Values on the grid of x and y"""
    tx, ty, c, kx, ky = tck; tx, ty, c = f64(tx), f64(ty), f64(c); x, y = (np.atleast_1d(real(v)) for v in (x, y))
    if not (0 <= dx < kx) or not (0 <= dy < ky): raise ValueError(f'0 <= dx = {dx} < kx = {kx} must hold' if not 0 <= dx < kx else f'0 <= dy = {dy} < ky = {ky} must hold')
    z = _surface(tx, ty, c.reshape(tx.size - kx - 1, ty.size - ky - 1), kx, ky, x, y, dx, dy); return z if x.size > 1 and y.size > 1 else z.reshape(-1) if z.size > 1 else float(z[0, 0])


__all__ = public(globals())
