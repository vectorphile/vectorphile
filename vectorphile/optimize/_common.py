"""What the optimisers share: results, bounds, constraints, derivatives and line searches"""
from __future__ import annotations
import math

import vectorphile.numpy as np

EPS = 2.220446049250313e-16
inf = math.inf


class OptimizeWarning(UserWarning): pass


class OptimizeResult(dict):
    """A dictionary whose entries are also attributes"""
    def __getattr__(self, k):
        try: return self[k]
        except KeyError as e: raise AttributeError(k) from e
    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__
    def __dir__(self): return list(self)
    def __repr__(self):
        w = max(map(len, self), default=0) + 1
        return '\n'.join(f'{k.rjust(w)}: {v!r}' for k, v in self.items())


def is_tensor(x): return hasattr(x, 'requires_grad') and hasattr(x, '_data')
def vec(x):
    """any array, tensor, list or number as a flat float64 array"""
    if is_tensor(x): x = x._cpu_data() if hasattr(x, '_cpu_data') else x._data
    return np.asarray(x, dtype='float64').reshape(-1).copy()
def mat(x):
    if is_tensor(x): x = x._cpu_data() if hasattr(x, '_cpu_data') else x._data
    a = np.asarray(x, dtype='float64')
    return a.reshape(1, -1) if a.ndim < 2 else a
def num(v):
    """the value of an objective function as a float"""
    if isinstance(v, (int, float)): return float(v)
    if is_tensor(v): v = v._cpu_data() if hasattr(v, '_cpu_data') else v._data
    a = np.asarray(v)
    if a.size != 1: raise ValueError('The user-provided objective function must return a scalar value.')
    return float(a.reshape(-1)[0])
def tup(a): return tuple(a) if isinstance(a, (tuple, list)) else (a,)
def amax(v): return float(np.abs(v).max()) if v.size else 0.0
def norm(v): return math.sqrt(float(v @ v))


class Bounds:
    def __init__(self, lb=-inf, ub=inf, keep_feasible=False): self.lb, self.ub, self.keep_feasible = np.asarray(lb, dtype='float64'), np.asarray(ub, dtype='float64'), keep_feasible
    def __repr__(self): return f'Bounds({self.lb!r}, {self.ub!r})'
    def residual(self, x): x = np.asarray(x); return x - self.lb, self.ub - x


class LinearConstraint:
    """lb <= A x <= ub"""
    def __init__(self, A, lb=-inf, ub=inf, keep_feasible=False): self.A, self.lb, self.ub, self.keep_feasible = mat(A), lb, ub, keep_feasible
    def residual(self, x): v = self.A @ vec(x); return v - self.lb, self.ub - v


class NonlinearConstraint:
    """lb <= fun(x) <= ub"""
    def __init__(self, fun, lb, ub, jac='2-point', hess=None, keep_feasible=False, finite_diff_rel_step=None, finite_diff_jac_sparsity=None):
        self.fun, self.lb, self.ub, self.jac, self.hess, self.keep_feasible = fun, lb, ub, jac, hess, keep_feasible


def bounds_of(b, n):
    """(lower, upper) arrays, or None when nothing is bounded"""
    if b is None: return None
    if isinstance(b, Bounds): l, u = b.lb, b.ub
    else:
        b = list(b)
        if len(b) == 2 and n != 2 and not all(isinstance(v, (tuple, list)) for v in b): l, u = b
        else:
            if len(b) != n: raise ValueError('length of x0 != length of bounds')
            l = [-inf if p[0] is None else float(p[0]) for p in b]; u = [inf if p[1] is None else float(p[1]) for p in b]
    l, u = (np.broadcast_to(np.asarray(v, dtype='float64'), (n,)).copy() for v in (l, u))
    if bool((l > u).any()): raise ValueError('An upper bound is less than the corresponding lower bound.')
    return l, u


def clip(x, b): return x if b is None else np.minimum(np.maximum(x, b[0]), b[1])


def jacobian(f, x, f0=None, method='2-point', step=None, bounds=None):
    """Finite differences of a vector function: an (m, n) array. Steps stay inside the bounds."""
    n = x.size; X = x.tolist(); cols = []
    if method == 'cs':
        for i in range(n):
            h = EPS * max(1.0, abs(X[i])); z = x.astype('complex128'); z[i] = complex(X[i], h)
            cols.append(np.asarray(f(z)).imag.reshape(-1) / h)
        return np.stack(cols, axis=1)
    if f0 is None: f0 = f(x)
    lo, hi = (bounds[0].tolist(), bounds[1].tolist()) if bounds is not None else ([-inf] * n, [inf] * n)
    rel = EPS ** (1 / 3 if method == '3-point' else 1 / 2)
    st = [None] * n if step is None else np.broadcast_to(np.asarray(step, dtype='float64'), (n,)).tolist()
    for i in range(n):
        h = (st[i] if st[i] else rel * max(1.0, abs(X[i])))
        if X[i] < 0 and not st[i]: h = -h
        if method == '3-point':
            h = abs(h)
            if X[i] - h >= lo[i] and X[i] + h <= hi[i]:
                a, b = x.copy(), x.copy(); a[i] = X[i] - h; b[i] = X[i] + h
                cols.append((f(b) - f(a)) / (float(b[i]) - float(a[i]))); continue
            h = h if X[i] + 2 * h <= hi[i] else -h                       # a one-sided formula of the same order
            a, b = x.copy(), x.copy(); a[i] = X[i] + h; b[i] = X[i] + 2 * h
            cols.append((4.0 * f(a) - 3.0 * f0 - f(b)) / (2 * h)); continue
        if X[i] + h > hi[i] or X[i] + h < lo[i]:
            h = -h
            if X[i] + h > hi[i] or X[i] + h < lo[i]: h = (hi[i] - X[i]) if hi[i] - X[i] >= X[i] - lo[i] else lo[i] - X[i]
        if h == 0.0: cols.append(f0 * 0.0); continue
        z = x.copy(); z[i] = X[i] + h; cols.append((f(z) - f0) / (float(z[i]) - X[i]))
    return np.stack(cols, axis=1)


def approx_fprime(xk, f, epsilon=1.4901161193847656e-08, *args):
    x = vec(xk); scalar = []
    def g(v):
        r = f(v, *args); a = vec(r)
        if not scalar: scalar.append(np.ndim(r) == 0)
        return a
    J = jacobian(g, x, step=epsilon)
    return J[0] if scalar[0] else J


def check_grad(func, grad, x0, *args, epsilon=1.4901161193847656e-08, direction='all', seed=None, rng=None): return norm(vec(grad(vec(x0), *args)) - vec(approx_fprime(x0, func, epsilon, *args)))


class Fun:
    """An objective with its derivatives, counting calls. A tensor start makes the function receive tensors, and its gradient come from autograd."""
    def __init__(self, fun, x0, args=(), jac=None, hess=None, hessp=None, bounds=None, eps=None):
        self.args, self.bounds, self.eps, self.nfev, self.njev, self.nhev = tup(args), bounds, eps, 0, 0, 0
        self.tensor = is_tensor(x0); self.shape = tuple(x0.shape) if self.tensor else None
        self.hess_, self.hessp_ = hess if callable(hess) else None, hessp
        self._x = self._g = None; self.mode = '2-point'; self.calc = None
        if jac is True:                                                    # fun returns (value, gradient)
            self.fun = lambda x, *a: self._keep(x, fun(x, *a)); self.jac = 'both'
        else: self.fun, self.jac = fun, jac if callable(jac) else None
        if isinstance(jac, str): self.mode = jac
        if self.tensor and self.jac is None: self.jac = 'auto'

    def _keep(self, x, r): self._x, self._g = x.copy(), vec(r[1]); return r[0]
    def _t(self, x, grad=False):
        from vectorphile.core.tensor import Tensor
        t = Tensor(x.copy().reshape(self.shape)); t.requires_grad = grad; return t
    def f(self, x):
        self.nfev += 1
        v = num(self.fun(self._t(x) if self.tensor else x.copy(), *self.args))
        return inf if v != v else v
    def g(self, x, f0=None):
        self.njev += 1
        if self.jac == 'both':
            if self._x is None or not bool((self._x == x).all()): self.f(x)
            return self._g.copy()
        if self.jac == 'auto':
            t = self._t(x, True); r = self.fun(t, *self.args)
            if is_tensor(r):
                r.backward(); return vec(t.grad) if t.grad is not None else x * 0.0
            self.jac = None
        if self.jac: return vec(self.jac(self._t(x) if self.tensor else x.copy(), *self.args))
        return jacobian(lambda v: np.asarray([self.f(v)]), x, None if f0 is None else np.asarray([f0]), self.mode, self.eps, self.bounds)[0]
    def exact(self): return self.jac is not None
    def refine(self):
        """switch to central differences; False when the gradient cannot get better"""
        if self.jac is not None or self.mode != '2-point': return False
        self.mode = '3-point'; self.eps = None; return True
    def H(self, x):
        self.nhev += 1
        if self.hess_: return mat(self.hess_(x.copy(), *self.args))
        if self.hessp_: return np.stack([vec(self.hessp_(x.copy(), e, *self.args)) for e in np.eye(x.size)], axis=1)
        J = jacobian(self.g, x, method='2-point' if self.exact() else '3-point', step=None if self.exact() else 1e-4 * max(1.0, amax(x)), bounds=self.bounds); return (J + J.T) * 0.5
    def Hp(self, x, g, p):
        """Hessian times vector"""
        self.nhev += 1
        if self.hessp_: return vec(self.hessp_(x.copy(), p.copy(), *self.args))
        if self.hess_: return mat(self.hess_(x.copy(), *self.args)) @ p
        s = norm(p)
        if s == 0.0: return p * 0.0
        h = (2 * math.sqrt(EPS) if self.exact() else 1e-5) * (1 + norm(x)) / s
        return (self.g(x + h * p) - g) / h


def _cubic(a, fa, da, b, fb, db):
    """minimiser of the cubic through two points with slopes (or of the parabola, if the second slope is unknown)"""
    w = b - a
    if db is None:
        q = 2 * (fb - fa - da * w); return a - da * w * w / q if q > 0 else None
    d1 = da + db - 3 * (fb - fa) / w; q = d1 * d1 - da * db
    if q < 0: return None
    d2 = math.copysign(math.sqrt(q), w); den = db - da + 2 * d2
    return b - w * (db + d2 - d1) / den if den else None


def wolfe(F, x, p, f0, g0, a=1.0, c1=1e-4, c2=0.9, amax_=1e10):
    """A step that satisfies the strong Wolfe conditions: (a, x, f, g), or None. (Nocedal & Wright, algorithms 3.5 and 3.6)"""
    d0 = float(g0 @ p); slack = 8 * EPS * abs(f0)
    if not d0 < 0 or d0 == -inf: return None
    prev = (0.0, f0, d0, x, g0); a = min(a, amax_); lo = None
    for i in range(30):
        y = x + a * p; f = F.f(y)
        if not f <= f0 + c1 * a * d0 + slack or i and f >= prev[1] and f > f0 + slack: lo, hi = prev, (a, f, None); break
        g = F.g(y, f); d = float(g @ p)
        if abs(d) <= -c2 * d0: return a, y, f, g
        if d >= 0: lo, hi = (a, f, d, y, g), prev; break
        if a >= amax_: return a, y, f, g
        t = _cubic(prev[0], prev[1], prev[2], a, f, d); prev = (a, f, d, y, g)
        a = min(amax_, min(max(t, 1.5 * a), 10 * a) if t is not None and t > a else 3 * a)
    if lo is None: return prev[0], prev[3], prev[1], prev[4]
    for _ in range(40):
        w = hi[0] - lo[0]
        if abs(w) * amax(p) <= EPS * max(1.0, amax(x)): break
        t = _cubic(lo[0], lo[1], lo[2], hi[0], hi[1], hi[2]) if hi[1] < inf else None
        r = (t - lo[0]) / w if t is not None else 0.5
        a = lo[0] + w * (min(max(r, 0.1), 0.9) if hi[1] < inf else 0.1)
        y = x + a * p; f = F.f(y)
        if not f <= f0 + c1 * a * d0 + slack or f > lo[1] + slack: hi = (a, f, None); continue
        g = F.g(y, f); d = float(g @ p)
        if abs(d) <= -c2 * d0: return a, y, f, g
        if d * w >= 0: hi = lo
        lo = (a, f, d, y, g)
    return (lo[0], lo[3], lo[1], lo[4]) if lo[0] > 0 and lo[1] < f0 else None


def line_search(f, myfprime, xk, pk, gfk=None, old_fval=None, old_old_fval=None, args=(), c1=1e-4, c2=0.9, amax=None, extra_condition=None, maxiter=10):
    """(alpha, function calls, gradient calls, new value, old value, new slope); alpha is None when no step was found"""
    x, p = vec(xk), vec(pk); F = Fun(f, x, args, myfprime)
    f0 = F.f(x) if old_fval is None else float(old_fval); g0 = F.g(x) if gfk is None else vec(gfk)
    r = wolfe(F, x, p, f0, g0, 1.0, c1, c2, amax or 1e10)
    if r is None: return None, F.nfev, F.njev, None, f0, None
    return r[0], F.nfev, F.njev, r[2], f0, r[3]


def result(F, x, f, nit, status=0, message='Optimization terminated successfully.', **k):
    if F.tensor:
        from vectorphile.core.tensor import Tensor
        x = Tensor(x.reshape(F.shape))
    r = OptimizeResult(x=x, fun=f, success=status == 0, status=status, message=message, nit=nit, nfev=F.nfev)
    if F.njev: r.njev = F.njev
    if F.nhev: r.nhev = F.nhev
    r.update(k); return r


def rosen(x): x = np.asarray(x); return float((100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2).sum()) if x.ndim == 1 else (100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2).sum(axis=0)
def rosen_der(x):
    x = np.asarray(x, dtype='float64'); d = x * 0.0; m = x[1:-1]
    d[1:-1] = 200 * (m - x[:-2] ** 2) - 400 * (x[2:] - m ** 2) * m - 2 * (1 - m)
    d[0] = -400 * x[0] * (x[1] - x[0] ** 2) - 2 * (1 - x[0]); d[-1] = 200 * (x[-1] - x[-2] ** 2); return d
def rosen_hess(x):
    x = np.asarray(x, dtype='float64'); d = x * 0.0; o = -400 * x[:-1]
    d[0] = 1200 * x[0] ** 2 - 400 * x[1] + 2; d[-1] = 200.0; d[1:-1] = 202 + 1200 * x[1:-1] ** 2 - 400 * x[2:]
    return np.diag(o, 1) + np.diag(o, -1) + np.diag(d)
def rosen_hess_prod(x, p): return rosen_hess(x) @ np.asarray(p, dtype='float64')
