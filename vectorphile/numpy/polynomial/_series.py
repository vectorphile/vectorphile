"""The arithmetic shared by numpy.polynomial's six families.

A family is given by its recurrence  x P_k = up(k) P_{k+1} + mid(k) P_k + down(k) P_{k-1}  and by how its members are differentiated and
integrated. Everything else (products, division, evaluation, fits, roots) follows from that and is written once, here."""
import math

import vectorphile.numpy as np
from .polyutils import _array, _coef, _trim, getdomain, mapdomain, trimcoef  # noqa: F401


def _whole(v, what):
    try: n = v.__index__()
    except AttributeError:
        if isinstance(v, float) and v.is_integer(): return int(v)
        raise TypeError(f'{what} must be an integer, received {v}') from None
    return n


class Family:
    def __init__(self, prefix, up, mid, down, differ, integ, name, line):
        self.prefix, self.up, self.mid, self.down, self.differ, self.primitive, self.name, self._line = prefix, up, mid, down, differ, integ, name, line

    # -- lists of coefficients ----------------------------------------------------------------------------------------------------------
    def _mulx(self, c):
        out = [0.0] * (len(c) + 1)
        for k, v in enumerate(c):
            out[k + 1] += self.up(k) * v
            if self.mid(k): out[k] += self.mid(k) * v
            if k and self.down(k): out[k - 1] += self.down(k) * v
        return out

    def _mul(self, a, b):
        if self.prefix == 'poly': return _trim(np.convolve(_array(a), _array(b)).tolist())
        if self.prefix == 'cheb':                                    # as symmetric Laurent series in z, x = (z + 1/z) / 2
            za, zb = ([v / 2 for v in c[:0:-1]] + [c[0]] + [v / 2 for v in c[1:]] for c in (a, b))
            z = np.convolve(_array(za), _array(zb)).tolist(); m = len(z) // 2
            return _trim([z[m]] + [2 * v for v in z[m + 1:]])
        if len(a) > len(b): a, b = b, a
        p0, p1 = [], b; total = [a[0] * v for v in b]                 # a(X) applied to b, X being "times x"
        for k in range(len(a) - 1):
            nxt = self._mulx(p1); u = self.up(k)
            for i, v in enumerate(p1): nxt[i] -= self.mid(k) * v
            for i, v in enumerate(p0): nxt[i] -= self.down(k) * v
            p0, p1 = p1, [v / u for v in nxt]
            total += [0.0] * (len(p1) - len(total)); w = a[k + 1]
            if w != 0:
                for i, v in enumerate(p1): total[i] += w * v
        return _trim(total)

    @staticmethod
    def _add(a, b, sign=1):
        n = max(len(a), len(b)); a = a + [0.0] * (n - len(a)); b = b + [0.0] * (n - len(b))
        return _trim([x + sign * y for x, y in zip(a, b)])

    def _divmod(self, a, b):
        if b[-1] == 0: raise ZeroDivisionError
        if len(a) < len(b): return [a[0] * 0], a
        if len(b) == 1: return [v / b[0] for v in a], [a[0] * 0]
        quo = [0.0] * (len(a) - len(b) + 1); rem = list(a)
        for i in range(len(a) - len(b), -1, -1):
            p = [0.0] * i + b if self.prefix == 'poly' else self._mul([0.0] * i + [1.0], b)
            q = rem[-1] / p[-1]; rem = [r - q * v for r, v in zip(rem[:-1], p[:-1])]; quo[i] = q
        return quo, _trim(rem) if rem else [0.0]

    def add(self, c1, c2): return _array(self._add(_trim(_coef(c1)), _trim(_coef(c2))))

    def sub(self, c1, c2): return _array(self._add(_trim(_coef(c1)), _trim(_coef(c2)), -1))

    def mulx(self, c):
        c = _trim(_coef(c))
        return _array(c if c == [0] else self._mulx(c))

    def mul(self, c1, c2): return _array(self._mul(_trim(_coef(c1)), _trim(_coef(c2))))

    def div(self, c1, c2):
        q, r = self._divmod(_trim(_coef(c1)), _trim(_coef(c2))); return _array(q), _array(r)

    def pow(self, c, pow, maxpower=None):
        c = _trim(_coef(c)); n = int(pow)
        if n != pow or n < 0: raise ValueError('Power must be a non-negative integer.')
        if maxpower is not None and n > maxpower: raise ValueError('Power is too large')
        out, base = [1.0], c
        while n:
            if n & 1: out = self._mul(out, base)
            n >>= 1
            if n: base = self._mul(base, base)
        return _array(out)

    def line(self, off, scl): return np.array(self._line(off, scl))

    def fromroots(self, roots):
        r = np.asarray(roots)
        if r.size == 0: return np.ones(1)
        r = sorted(_coef(r), key=lambda v: (v.real, v.imag)); p = [[float(v) if not isinstance(v, complex) else v for v in self._line(-v, 1)] for v in r]
        while len(p) > 1:
            m, odd = divmod(len(p), 2); q = [self._mul(p[i], p[i + m]) for i in range(m)]
            if odd: q[0] = self._mul(q[0], p[-1])
            p = q
        return _array(p[0])

    def to_poly(self, c):
        c = _trim(_coef(c)); p0, p1 = [], [1.0]; total = [c[0]]
        for k in range(len(c) - 1):
            nxt = [0.0] + p1; u, m, d = self.up(k), self.mid(k), self.down(k)
            for i, v in enumerate(p1): nxt[i] -= m * v
            for i, v in enumerate(p0): nxt[i] -= d * v
            p0, p1 = p1, [v / u for v in nxt]; total = self._add(total + [0.0], [c[k + 1] * v for v in p1]) + [0.0] * 0
            total += [0.0] * (k + 2 - len(total))
        return _array(_trim(total))

    def from_poly(self, pol):
        out = [0.0]
        for v in reversed(_trim(_coef(pol))): out = self._add(self._mulx(out), [v])
        return _array(out)

    # -- values -------------------------------------------------------------------------------------------------------------------------
    def val(self, x, c, tensor=True):
        c = np.asarray(c)
        if c.ndim == 0: c = c.reshape(1)
        if c.dtype.kind in 'biu': c = c.astype('float64')
        if hasattr(x, 'coef'):                                       # a series in x: change of basis
            rows, f = c.tolist(), self; b1, b2 = rows[-1] + x * 0, None
            for k in range(len(rows) - 2, -1, -1):
                new = (x - f.mid(k)) * b1 / f.up(k) + rows[k]
                if b2 is not None and f.down(k + 1): new = new - b2 * (f.down(k + 1) / f.up(k + 1))
                b1, b2 = new, b1
            return b1
        if isinstance(x, (tuple, list)): x = np.asarray(x)
        plain = type(x) in (int, float, complex) or getattr(x, 'ndim', 1) == 0
        if plain and not isinstance(x, (int, float, complex)): x = x.item()
        if not plain:
            x = np.asanyarray(x)
            if tensor: c = c.reshape(c.shape + (1,) * x.ndim)
        rows = c.tolist() if c.ndim == 1 else [c[i] for i in range(c.shape[0])]
        b1 = rows[-1] + x * 0; b2 = None
        for k in range(len(rows) - 2, -1, -1):
            t = x if not self.mid(k) else x - self.mid(k); u = self.up(k); new = rows[k] + (t * b1 if u == 1 else t * b1 / u)
            d = self.down(k + 1)
            if d and b2 is not None: new = new - (d / self.up(k + 1)) * b2
            b1, b2 = new, b1
        return b1

    def valnd(self, c, *pts):
        """At the points (x, y, ...) taken together"""
        pts = [np.asanyarray(p) for p in pts]
        if any(p.shape != pts[0].shape for p in pts): raise ValueError({2: 'x, y are incompatible', 3: 'x, y, z are incompatible'}.get(len(pts), 'ordinates are incompatible'))
        c = self.val(pts[0], c)
        for p in pts[1:]: c = self.val(p, c, tensor=False)
        return c

    def gridnd(self, c, *pts):
        """On the grid spanned by x, y, ..."""
        for p in pts: c = self.val(p, c)
        return c

    def vander(self, x, deg):
        n = _whole(deg, 'deg')
        if n < 0: raise ValueError('deg must be non-negative')
        x = np.asarray(x)
        if x.ndim == 0: x = x.reshape(1)
        x = x + 0.0; cols = [x * 0 + 1]
        for k in range(n):
            nxt = (x - self.mid(k)) * cols[k] if self.mid(k) else x * cols[k]
            if k and self.down(k): nxt = nxt - self.down(k) * cols[k - 1]
            cols.append(nxt if self.up(k) == 1 else nxt / self.up(k))
        return np.stack(cols, axis=-1)

    def vandernd(self, deg, *pts):
        if len(deg) != len(pts): raise ValueError(f'Expected {len(pts)} dimensions of degrees, got {len(deg)}')
        pts = np.broadcast_arrays(*[np.asarray(p) + 0.0 for p in pts]); v = self.vander(pts[0], deg[0])
        for p, d in zip(pts[1:], deg[1:]):
            w = self.vander(p, d); v = (v[..., None] * w[..., None, :]).reshape(v.shape[:-1] + (-1,))
        return v

    # -- calculus -----------------------------------------------------------------------------------------------------------------------
    def _axis(self, c, axis, what, n):
        c = np.array(c, ndmin=1); c = c + 0.0 if c.dtype.kind in 'biu' else c
        n, axis = _whole(n, what), _whole(axis, 'the axis')
        if n < 0: raise ValueError(f'{what} must be non-negative')
        if not -c.ndim <= axis < c.ndim: raise np.exceptions.AxisError(axis, c.ndim) if hasattr(np, 'exceptions') else ValueError(f'axis {axis} is out of bounds')
        c = np.moveaxis(c, axis, 0) if c.ndim > 1 else c
        return c, n, axis

    @staticmethod
    def _rows(c): return c.tolist() if c.ndim == 1 else [c[i] for i in range(c.shape[0])]

    @staticmethod
    def _back(rows, like, axis): return _array(rows) if like.ndim == 1 else np.moveaxis(np.stack(rows, axis=0), 0, axis)

    def der(self, c, m=1, scl=1, axis=0):
        c, n, axis = self._axis(c, axis, 'the order of derivation', m)
        if n == 0: return c if c.ndim == 1 else np.moveaxis(c, 0, axis)
        rows = self._rows(c)
        if n >= len(rows): return self._back([rows[0] * 0], c, axis)
        for _ in range(n): rows = self.differ([v * scl for v in rows])
        return self._back(rows, c, axis)

    def int(self, c, m=1, k=[], lbnd=0, scl=1, axis=0):
        c, n, axis = self._axis(c, axis, 'the order of integration', m); k = list(k) if np.iterable(k) else [k]
        if len(k) > n: raise ValueError('Too many integration constants')
        if np.ndim(lbnd) != 0: raise ValueError('lbnd must be a scalar.')
        if np.ndim(scl) != 0: raise ValueError('scl must be a scalar.')
        if n == 0: return c if c.ndim == 1 else np.moveaxis(c, 0, axis)
        rows = self._rows(c); k += [0] * (n - len(k))
        for i in range(n):
            rows = [v * scl for v in rows]
            if len(rows) == 1 and np.all(np.asarray(rows[0]) == 0): rows = [rows[0] + k[i]]; continue
            rows = self.primitive(rows); at = self.val(lbnd, _array(rows) if c.ndim == 1 else np.stack(rows, axis=0)); rows[0] = rows[0] + (k[i] - at)
        return self._back(rows, c, axis)

    # -- roots, fits, quadrature --------------------------------------------------------------------------------------------------------
    def companion(self, c):
        """The companion matrix, scaled so that it is symmetric when c is a member of the family"""
        c = _trim(_coef(c)); n = len(c) - 1
        if n < 1: raise ValueError('Series must have maximum degree of at least 1.')
        if n == 1: return np.array([[self.mid(0) - self.up(0) * c[0] / c[1]]])
        ratio = [math.sqrt(self.down(k + 1) / self.up(k)) if self.down(k + 1) else 1.0 for k in range(n - 1)]; s = [1.0] * n      # s[k] = scale[k] / scale[n-1]
        for k in range(n - 2, -1, -1): s[k] = s[k + 1] / ratio[k]
        m = [[0.0] * n for _ in range(n)]
        for k in range(n):
            m[k][k] += self.mid(k)
            if k < n - 1: m[k + 1][k] = self.up(k) * ratio[k]; m[k][k + 1] = self.down(k + 1) / ratio[k]
        for k in range(n): m[k][n - 1] -= c[k] / c[-1] * s[k] * self.up(n - 1)
        return np.array(m)

    def roots(self, c):
        c = _trim(_coef(c))
        if len(c) < 2: return np.array([], dtype='complex128' if isinstance(c[0], complex) else 'float64')
        r = np.linalg.eigvals(self.companion(c)[::-1, ::-1])
        return np.sort(np.asarray(r).reshape(-1))

    def fit(self, x, y, deg, rcond=None, full=False, w=None):
        x, y = np.asarray(x) + 0.0, np.asarray(y) + 0.0; d = np.asarray(deg)
        if d.ndim > 1 or d.dtype.kind not in 'iu' or d.size == 0: raise TypeError('deg must be an int or non-empty 1-D array of int')
        degs = [int(d.item())] if d.ndim == 0 else sorted(int(v) for v in d.tolist())
        if degs[0] < 0: raise ValueError('expected deg >= 0')
        if x.ndim != 1: raise TypeError('expected 1D vector for x')
        if x.size == 0: raise TypeError('expected non-empty vector for x')
        if y.ndim not in (1, 2): raise TypeError('expected 1D or 2D array for y')
        if len(x) != len(y): raise TypeError('expected x and y to have same length')
        top = degs[-1]; van = self.vander(x, top); used = list(range(top + 1)) if d.ndim == 0 else degs
        if d.ndim: van = van[:, np.array(used)]
        rhs = y
        if w is not None:
            w = np.asarray(w) + 0.0
            if w.ndim != 1: raise TypeError('expected 1D vector for w')
            if len(x) != len(w): raise TypeError('expected x and w to have same length')
            van = van * w[:, None]; rhs = y * (w if y.ndim == 1 else w[:, None])
        if rcond is None: rcond = len(x) * (float(np.finfo(x.dtype).eps) if x.dtype.kind == 'f' else 2.220446049250313e-16)
        scl = np.sqrt((np.abs(van) ** 2).sum(axis=0)); scl = np.where(scl == 0, 1.0, scl)
        c, resid, rank, s = np.linalg.lstsq(van / scl, rhs, rcond); c = np.asarray(c)
        c = c / (scl if c.ndim == 1 else scl[:, None])
        if d.ndim:
            whole = np.zeros((top + 1,) + c.shape[1:], dtype=c.dtype); whole[np.array(used)] = c; c = whole
        if rank != len(used) and not full:
            import warnings
            warnings.warn('The fit may be poorly conditioned', getattr(getattr(np, 'exceptions', None), 'RankWarning', RuntimeWarning), stacklevel=3)
        return (c, [resid, rank, s, rcond]) if full else c

    def gauss(self, deg, total, symmetric):
        """Points and weights: eigenvalues of the companion matrix, one Newton step, weights from orthonormal values so that nothing overflows"""
        n = _whole(deg, 'deg')
        if n <= 0: raise ValueError('deg must be a positive integer')
        x = np.asarray(np.linalg.eigvalsh(self.companion([0.0] * n + [1.0]))) + 0.0; x = np.sort(x.reshape(-1))

        def orthonormal(x):                                          # q_{n-1}, q_n and sum of q_k^2 for k < n, up to one common factor
            q0, q1, s = x * 0, x * 0 + 1, x * 0 + 1; ln = x * 0
            for k in range(n):
                r = math.sqrt(abs(self.down(k + 1) / self.up(k))); q2 = ((x - self.mid(k)) * q1 - (self.down(k) / prev if k else 0) * q0) / (self.up(k) * r)
                prev = r; q0, q1 = q1, q2
                if k < n - 1: s = s + q1 * q1
                big = np.maximum(np.abs(q0), np.abs(q1)); f = np.where(big > 1e100, 1e-100, 1.0); q0, q1, s = q0 * f, q1 * f, s * f * f; ln = ln + np.where(big > 1e100, 100.0, 0.0)
            return q0, q1, s, ln, self.up(n - 1) * r
        for _ in range(2):
            q0, q1, s, ln, a = orthonormal(x); x = x - q1 * q0 / s / a                                              # Christoffel-Darboux: q_n' q_{n-1} a = s at a root
        if symmetric: x = (x - x[::-1]) / 2
        q0, q1, s, ln, a = orthonormal(x); w = 10.0 ** (-2 * ln) / s
        if symmetric: w = (w + w[::-1]) / 2
        return x, w * (total / w.sum())


# -- derivative and integral of each family, on lists of numbers or rows ----------------------------------------------------------------------
def _d(factor, carry=None):
    def f(c):
        c = list(c); out = [None] * (len(c) - 1)
        for j in range(len(c) - 1, 0, -1):
            out[j - 1] = factor(j) * c[j]
            if carry: carry(c, j)
        return out
    return f


def _cheb_carry(c, j):
    if j > 2: c[j - 2] = c[j - 2] + j * c[j] / (j - 2)


def _leg_carry(c, j):
    if j > 2: c[j - 2] = c[j - 2] + c[j]


def _lag_carry(c, j): c[j - 1] = c[j - 1] + c[j]


def _i(terms):
    def f(c):
        out = [c[0] * 0 for _ in range(len(c) + 1)]
        for j, v in enumerate(c):
            for to, w in terms(j): out[to] = out[to] + w * v
        return out
    return f


def zero(k): return 0


FAMILIES = {
    'poly': Family('poly', lambda k: 1, zero, zero, _d(lambda j: j), _i(lambda j: [(j + 1, 1 / (j + 1))]), 'Polynomial', lambda o, s: [o, s] if s != 0 else [o]),
    'cheb': Family('cheb', lambda k: 0.5 if k else 1, zero, lambda k: 0.5, _d(lambda j: 2 * j if j > 1 else 1, _cheb_carry),
                   _i(lambda j: [(1, 1)] if j == 0 else [(2, 0.25)] if j == 1 else [(j + 1, 1 / (2 * (j + 1))), (j - 1, -1 / (2 * (j - 1)))]), 'Chebyshev', lambda o, s: [o, s] if s != 0 else [o]),
    'leg': Family('leg', lambda k: (k + 1) / (2 * k + 1), zero, lambda k: k / (2 * k + 1), _d(lambda j: 2 * j - 1, _leg_carry),
                  _i(lambda j: [(1, 1)] if j == 0 else [(j + 1, 1 / (2 * j + 1)), (j - 1, -1 / (2 * j + 1))]), 'Legendre', lambda o, s: [o, s] if s != 0 else [o]),
    'herm': Family('herm', lambda k: 0.5, zero, lambda k: k, _d(lambda j: 2 * j), _i(lambda j: [(j + 1, 1 / (2 * (j + 1)))]), 'Hermite', lambda o, s: [o, s / 2] if s != 0 else [o]),
    'herme': Family('herme', lambda k: 1, zero, lambda k: k, _d(lambda j: j), _i(lambda j: [(j + 1, 1 / (j + 1))]), 'HermiteE', lambda o, s: [o, s] if s != 0 else [o]),
    'lag': Family('lag', lambda k: -(k + 1), lambda k: 2 * k + 1, lambda k: -k, _d(lambda j: -1, _lag_carry), _i(lambda j: [(j, 1), (j + 1, -1)]), 'Laguerre',
                  lambda o, s: [o + s, -s] if s != 0 else [o]),
}

_DOC = {
    'add': 'Sum of two series', 'sub': 'Difference of two series', 'mulx': 'A series times x', 'mul': 'Product of two series', 'div': 'Quotient and remainder of two series',
    'pow': 'A series to a whole power', 'val': 'Values of the series c at x (Clenshaw)', 'der': 'Derivative of order m', 'int': 'Integral of order m, zero at lbnd plus the constants k',
    'fromroots': 'The series with the given roots', 'vander': 'Pseudo-Vandermonde matrix: every member up to deg at every x', 'fit': 'Least squares fit of degree deg (or of the listed degrees)',
    'roots': 'Roots, from the eigenvalues of the companion matrix', 'companion': 'Companion matrix', 'line': 'The series of off + scl*x'}


def module(prefix, g):
    """Fills a module's globals with the family's functions, under NumPy's names and with NumPy's argument names"""
    f = FAMILIES[prefix]; names = []

    def put(name, fn, doc):
        fn.__name__ = fn.__qualname__ = name; fn.__doc__ = doc; fn.__module__ = g['__name__']; g[name] = fn; names.append(name)

    def bind(method):
        import functools
        m = getattr(f, method)

        @functools.wraps(m)
        def fn(*a, **k): return m(*a, **k)
        return fn
    for m, doc in _DOC.items(): put(prefix + m, bind(m), f'{doc} ({f.name}).')
    put(prefix + 'val2d', lambda x, y, c: f.valnd(c, x, y), 'Values at the points (x, y).')
    put(prefix + 'val3d', lambda x, y, z, c: f.valnd(c, x, y, z), 'Values at the points (x, y, z).')
    put(prefix + 'valnd', lambda pts, c: f.valnd(c, *pts), 'Values at points of any number of dimensions.')
    put(prefix + 'grid2d', lambda x, y, c: f.gridnd(c, x, y), 'Values on the grid of x and y.')
    put(prefix + 'grid3d', lambda x, y, z, c: f.gridnd(c, x, y, z), 'Values on the grid of x, y and z.')
    put(prefix + 'vander2d', lambda x, y, deg: f.vandernd(deg, x, y), 'Pseudo-Vandermonde matrix in two variables.')
    put(prefix + 'vander3d', lambda x, y, z, deg: f.vandernd(deg, x, y, z), 'Pseudo-Vandermonde matrix in three variables.')
    g[prefix + 'trim'] = trimcoef; names.append(prefix + 'trim')
    line = f._line(0, 1); g[prefix + 'x'] = np.array(line); g[prefix + 'zero'] = np.array([0]); g[prefix + 'one'] = np.array([1])
    g[prefix + 'domain'] = np.array([0.0, 1.0] if prefix == 'lag' else [-1.0, 1.0]); names += [prefix + s for s in ('x', 'zero', 'one', 'domain')]
    if prefix != 'poly':
        put(prefix + '2poly', lambda c: f.to_poly(c), 'The same polynomial in powers of x.')
        put('poly2' + prefix, lambda pol: f.from_poly(pol), f'A polynomial in powers of x as a {f.name} series.')
    from ._classes import build
    g[f.name] = build(f, g); names.append(f.name)
    return names
