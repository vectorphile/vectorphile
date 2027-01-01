"""Functions of one variable: minima and roots"""
from __future__ import annotations
import math

import vectorphile.numpy as np
from vectorphile.optimize._common import EPS, OptimizeResult, inf, num, tup, vec

_G = 0.3819660112501051


def _bracket(f, a=0.0, b=1.0, fa=None, grow=110.0, maxiter=1000):
    """walk downhill until three points enclose a minimum: (a, b, c, fa, fb, fc)"""
    fa = f(a) if fa is None else fa; fb = f(b)
    if fa < fb: a, b, fa, fb = b, a, fb, fa
    c = b + 1.618034 * (b - a); fc = f(c)
    for _ in range(maxiter):
        if not fc < fb: return a, b, c, fa, fb, fc
        r, q = (b - a) * (fb - fc), (b - c) * (fb - fa); d = q - r; d = 2 * d if abs(d) > 1e-21 else 2e-21
        w = b - ((b - c) * q - (b - a) * r) / d; top = b + grow * (c - b)
        if (w - c) * (b - w) > 0:
            fw = f(w)
            if fw < fc: return b, w, c, fb, fw, fc
            if fw > fb: return a, b, w, fa, fb, fw
            w = c + 1.618034 * (c - b); fw = f(w)
        elif (w - top) * (top - c) >= 0: w = top; fw = f(w)
        elif (w - top) * (c - w) > 0:
            fw = f(w)
            if fw < fc: b, c, w = c, w, w + 1.618034 * (w - c); fb, fc, fw = fc, fw, f(w)
        else: w = c + 1.618034 * (c - b); fw = f(w)
        a, b, c, fa, fb, fc = b, c, w, fb, fc, fw
        if not abs(c) < 1e300: break
    raise RuntimeError('The algorithm terminated without finding a valid bracket. Consider trying different initial points.')


def _descend(f, a, b, x, fx, tol, floor, maxiter):
    """Brent's method inside [a, b]"""
    w = v = x; fw = fv = fx; e = d = 0.0; k = 0
    while k < maxiter:
        t = tol * abs(x) + floor; m = (a + b) / 2
        if abs(x - m) <= 2 * t - (b - a) / 2: break
        gold = True
        if abs(e) > t:
            r = (x - w) * (fx - fv); q = (x - v) * (fx - fw); p = (x - v) * q - (x - w) * r; q = 2 * (q - r)
            if q > 0: p = -p
            q = abs(q); old, e = e, d
            if abs(p) < abs(q * old / 2) and q * (a - x) < p < q * (b - x):
                d = p / q; u = x + d; gold = False
                if u - a < 2 * t or b - u < 2 * t: d = math.copysign(t, m - x)
        if gold: e = (a if x >= m else b) - x; d = _G * e
        u = x + (d if abs(d) >= t else math.copysign(t, d)); fu = f(u); k += 1
        if fu <= fx:
            if u >= x: a = x
            else: b = x
            v, w, x, fv, fw, fx = w, x, u, fw, fx, fu
        else:
            if u < x: a = u
            else: b = u
            if fu <= fw or w == x: v, w, fv, fw = w, u, fw, fu
            elif fu <= fv or v == x or v == w: v, fv = u, fu
    return x, fx, k


def _brent(f, tol=1.48e-8, start=None, brack=None, maxiter=500):
    a, b, c, _, fb, _ = _bracket(f, *(brack or (0.0, 1.0)), fa=start); r = _descend(f, min(a, c), max(a, c), b, fb, tol, 1e-11, maxiter); return r[:2]
def _bounded(f, a, b, xatol=1e-5, maxiter=500): x = a + _G * (b - a); r = _descend(f, a, b, x, f(x), 1.4901161193847656e-08, xatol / 3, maxiter); return r[:2]


class _Count:
    def __init__(self, f, args): self.f, self.args, self.n = f, tup(args), 0
    def __call__(self, x): self.n += 1; v = num(self.f(x, *self.args)); return inf if v != v else v


def _three(f, brack, args=None):
    if brack is None: return _bracket(f)
    b = [float(v) for v in brack]
    if len(b) == 2: return _bracket(f, *b)
    if len(b) != 3: raise ValueError('Bracketing interval must be length 2 or 3 sequence.')
    a, m, c = b if b[0] <= b[2] else b[::-1]; v = f(a), f(m), f(c)
    if not a < m < c: raise ValueError('Bracketing values (xa, xb, xc) do not fulfill this requirement: (xa < xb) and (xb < xc)')
    if not (v[1] < v[0] and v[1] < v[2]): raise ValueError('Bracketing values (xa, xb, xc) do not fulfill this requirement: (f(xb) < f(xa)) and (f(xb) < f(xc))')
    return a, m, c, *v


def minimize_scalar(fun, bracket=None, bounds=None, args=(), method=None, tol=None, options=None):
    """Minimise a function of one variable: 'brent' (default), 'bounded' (default with bounds) or 'golden'"""
    m = (method or ('bounded' if bounds is not None else 'brent')).lower(); o = dict(options or {}); f = _Count(fun, args)
    if m == 'bounded':
        if bounds is None: raise ValueError('The `bounds` parameter is mandatory for method `bounded`.')
        lo, hi = map(float, bounds)
        if lo > hi: raise ValueError('The lower bound exceeds the upper bound.')
        mx = o.get('maxiter', 500); x = lo + _G * (hi - lo); x, v, k = _descend(f, lo, hi, x, f(x), 1.4901161193847656e-08, o.get('xatol', tol or 1e-5) / 3, mx)
    elif m in ('brent', 'golden'):
        if bounds is not None: raise ValueError(f'Use of `bounds` is incompatible with \'method={m}\'.')
        a, b, c, _, fb, _ = _three(f, bracket); mx = o.get('maxiter', 500 if m == 'brent' else 5000); a, c = min(a, c), max(a, c); t = o.get('xtol', tol or (1.48e-8 if m == 'brent' else 1.4901161193847656e-08))
        if m == 'brent': x, v, k = _descend(f, a, c, b, fb, t, 1e-11, mx)
        else:
            x, v, k = b, fb, 0
            while c - a > t * (abs(x) + abs(a)) and k < mx:
                u = x + _G * (c - x) if c - x > x - a else x - _G * (x - a); w = f(u); k += 1
                if w < v: a, c = (x, c) if u > x else (a, x); x, v = u, w
                elif u > x: c = u
                else: a = u
                if c - a <= 4 * EPS * abs(x): break
    else: raise ValueError(f'Unknown solver {method}')
    return OptimizeResult(fun=v, x=x, nit=k, nfev=f.n, success=k < mx, status=0 if k < mx else 1, message='Solution found.' if k < mx else 'Maximum number of iterations exceeded.')


def bracket(func, xa=0.0, xb=1.0, args=(), grow_limit=110.0, maxiter=1000): f = _Count(func, args); return *_bracket(f, float(xa), float(xb), None, grow_limit, maxiter), f.n
def brent(func, args=(), brack=None, tol=1.48e-8, full_output=0, maxiter=500): r = minimize_scalar(func, brack, args=args, method='brent', options={'xtol': tol, 'maxiter': maxiter}); return (r.x, r.fun, r.nit, r.nfev) if full_output else r.x
def golden(func, args=(), brack=None, tol=1.4901161193847656e-08, full_output=0, maxiter=5000): r = minimize_scalar(func, brack, args=args, method='golden', options={'xtol': tol, 'maxiter': maxiter}); return (r.x, r.fun, r.nfev) if full_output else r.x
def fminbound(func, x1, x2, args=(), xtol=1e-5, maxfun=500, full_output=0, disp=1): r = minimize_scalar(func, bounds=(x1, x2), args=args, method='bounded', options={'xatol': xtol, 'maxiter': maxfun}); return (r.x, r.fun, r.status, r.nfev) if full_output else r.x


class RootResults(OptimizeResult):
    def __init__(self, root, iterations, function_calls, flag, method): super().__init__(root=root, iterations=iterations, function_calls=function_calls, converged=flag == 0, flag={0: 'converged', -1: 'sign error', -2: 'convergence error'}[flag], method=method)


def _enclosed(name, step):
    def solve(f, a, b, args=(), xtol=2e-12, rtol=4 * EPS, maxiter=100, full_output=False, disp=True):
        if xtol <= 0: raise ValueError(f'xtol too small ({xtol:g} <= 0)')
        if rtol < 4 * EPS: raise ValueError(f'rtol too small ({rtol:g} < {4 * EPS:g})')
        g = _Count(f, args); a, b = float(a), float(b); fa, fb = g(a), g(b)
        if fa * fb > 0: raise ValueError('f(a) and f(b) must have different signs')
        x, k, ok = (a, 0, True) if fa == 0 else (b, 0, True) if fb == 0 else step(g, a, b, fa, fb, xtol, rtol, maxiter)
        if not ok and disp: raise RuntimeError(f'Failed to converge after {maxiter} iterations.')
        return (x, RootResults(x, k, g.n, 0 if ok else -2, name)) if full_output else x
    solve.__name__ = solve.__qualname__ = name; solve.__doc__ = f'A root of f between a and b, where f changes sign ({name})'; solve.__module__ = 'vectorphile.optimize'; return solve


def _brentq(hyper):
    def step(f, a, b, fa, fb, xtol, rtol, maxiter):
        c, fc = a, fa; d = e = b - a
        for k in range(1, maxiter + 1):
            if fb * fc > 0: c, fc = a, fa; d = e = b - a
            if abs(fc) < abs(fb): a, b, c, fa, fb, fc = b, c, b, fb, fc, fb
            t = (xtol + rtol * abs(b)) / 2; m = (c - b) / 2
            if fb == 0 or abs(m) < t: return b, k, True
            if abs(e) > t and abs(fb) < abs(fa):
                if a == c: s = -fb * (b - a) / (fb - fa)
                elif hyper: p, q = (fa - fb) / (a - b), (fc - fb) / (c - b); s = -fb * (fc - fa) / (fc * q - fa * p)
                else: p, q = (fa - fb) / (a - b), (fc - fb) / (c - b); s = -fb * (fc * q - fa * p) / (q * p * (fc - fa))
                if 2 * abs(s) < min(abs(e), 3 * abs(m) - t): e, d = d, s
                else: d = e = m
            else: d = e = m
            a, fa = b, fb; b += d if abs(d) > t else math.copysign(t, m); fb = f(b)
        return b, maxiter, False
    return step


def _bisect(f, a, b, fa, fb, xtol, rtol, maxiter):
    for k in range(1, maxiter + 1):
        m = a + (b - a) / 2; fm = f(m)
        if fm * fa > 0: a, fa = m, fm
        else: b = m
        if fm == 0 or abs(b - a) < xtol + rtol * abs(m): return m, k, True
    return m, maxiter, False


def _ridder(f, a, b, fa, fb, xtol, rtol, maxiter):
    x = a
    for k in range(1, maxiter + 1):
        m = (a + b) / 2; fm = f(m); s = math.sqrt(fm * fm - fa * fb)
        if s == 0: return m, k, True
        x = m + (m - a) * math.copysign(1.0, fa - fb) * fm / s; fx = f(x)
        if fm * fx < 0: a, b, fa, fb = m, x, fm, fx
        elif fa * fx < 0: b, fb = x, fx
        else: a, fa = x, fx
        if fx == 0 or abs(b - a) < xtol + rtol * abs(x): return x, k, True
    return x, maxiter, False


def _itp(f, a, b, fa, fb, xtol, rtol, maxiter):
    """TOMS 748's idea (inverse cubic steps inside a shrinking bracket) with a guaranteed halving"""
    c = fc = d = fd = None
    for k in range(1, maxiter + 1):
        w = b - a
        for rep in range(2):
            x = None
            if d is not None and len({fa, fb, fc, fd}) == 4:
                P = ((a, fa), (b, fb), (c, fc), (d, fd)); x = 0.0
                for i, (u, fu) in enumerate(P):
                    t = u
                    for j, (_, fv) in enumerate(P):
                        if i != j: t *= fv / (fv - fu)
                    x += t
            if x is None or not a < x < b: x = a - fa * (b - a) / (fb - fa)
            t = 0.5 * (xtol + rtol * max(abs(a), abs(b)))
            if b - a <= 4 * t: x = (a + b) / 2
            else: x = min(max(x, a + t), b - t)
            fx = f(x)
            if fx == 0: return x, k, True
            d, fd = c, fc
            if fa * fx < 0: c, fc, b, fb = b, fb, x, fx
            else: c, fc, a, fa = a, fa, x, fx
            if b - a <= xtol + rtol * min(abs(a), abs(b)): return (a if abs(fa) < abs(fb) else b), k, True
        if b - a > w / 2:
            x = (a + b) / 2; fx = f(x); d, fd = c, fc
            if fx == 0: return x, k, True
            if fa * fx < 0: c, fc, b, fb = b, fb, x, fx
            else: c, fc, a, fa = a, fa, x, fx
    return (a if abs(fa) < abs(fb) else b), maxiter, False


brentq, brenth, bisect, ridder = _enclosed('brentq', _brentq(False)), _enclosed('brenth', _brentq(True)), _enclosed('bisect', _bisect), _enclosed('ridder', _ridder)
def toms748(f, a, b, args=(), k=1, xtol=2e-12, rtol=4 * EPS, maxiter=100, full_output=False, disp=True):
    a, b = (a, b) if a < b else (b, a); return _toms(f, a, b, args, xtol, rtol, maxiter, full_output, disp)
_toms = _enclosed('toms748', _itp)


def newton(func, x0, fprime=None, args=(), tol=1.48e-08, maxiter=50, fprime2=None, x1=None, rtol=0.0, full_output=False, disp=True):
    """Newton's method, Halley's with a second derivative, or the secant method without derivatives. An array x0 is solved element by element."""
    args = tup(args)
    if np.ndim(x0) > 0:
        shape = np.asarray(x0).shape; R = []
        flat = [np.broadcast_to(np.asarray(a, dtype='float64'), shape).reshape(-1).tolist() for a in args]; X = np.asarray(x0, dtype='float64').reshape(-1).tolist()
        for i, v in enumerate(X): R.append(newton(func, v, fprime, tuple(a[i] for a in flat), tol, maxiter, fprime2, None, rtol, True, disp)[1])
        x = np.asarray([r.root for r in R]).reshape(shape); return (x, np.asarray([r.converged for r in R]).reshape(shape), np.asarray([r.root * 0 + 0 for r in R]).reshape(shape) != 0) if full_output else x
    if tol <= 0: raise ValueError(f'tol too small ({tol:g} <= 0)')
    f = _Count(func, args); x = float(x0); name = 'newton' if fprime else 'secant'
    end = lambda x, k, ok: (x, RootResults(x, k, f.n, 0 if ok else -2, 'halley' if fprime2 else name)) if full_output else x
    close = lambda p, q: abs(p - q) <= tol + rtol * abs(q)
    if fprime:
        for k in range(maxiter):
            v = f(x)
            if v == 0: return end(x, k, True)
            d = num(fprime(x, *args))
            if d == 0:
                if disp: raise RuntimeError(f'Derivative was zero. Failed to converge after {k + 1} iterations, value is {x}.')
                return end(x, k + 1, False)
            s = v / d
            if fprime2:
                a = s * num(fprime2(x, *args)) / d / 2
                if abs(a) < 1: s /= 1 - a
            y = x - s
            if close(y, x): return end(y, k + 1, True)
            x = y
    else:
        y = float(x1) if x1 is not None else x * (1 + 1e-4) + (1e-4 if x >= 0 else -1e-4); fx, fy = f(x), f(y)
        if abs(fy) < abs(fx): x, y, fx, fy = y, x, fy, fx
        for k in range(maxiter):
            if fy == fx:
                if y != x and disp: raise RuntimeError(f'Tolerance of {y - x} reached. Failed to converge after {k + 1} iterations, value is {(x + y) / 2}.')
                return end((x + y) / 2, k + 1, y == x)
            z = (-fx / fy * y + x) / (1 - fx / fy) if abs(fy) > abs(fx) else (-fy / fx * x + y) / (1 - fy / fx)
            if close(z, y): return end(z, k + 1, True)
            x, fx, y = y, fy, z; fy = f(y)
        x = y
    if disp: raise RuntimeError(f'Failed to converge after {maxiter} iterations, value is {x}.')
    return end(x, maxiter, False)


def root_scalar(f, args=(), method=None, bracket=None, fprime=None, fprime2=None, x0=None, x1=None, xtol=None, rtol=None, maxiter=None, options=None):
    both = fprime is True; g = f
    if both: g = lambda x, *a: f(x, *a)[0]; fprime = lambda x, *a: f(x, *a)[1]
    m = method or ('brentq' if bracket is not None else 'halley' if fprime and fprime2 else 'newton' if fprime else 'secant'); k = {n: v for n, v in (('xtol', xtol), ('rtol', rtol), ('maxiter', maxiter)) if v is not None}; m = m.lower()
    S = {'brentq': brentq, 'brenth': brenth, 'bisect': bisect, 'ridder': ridder, 'toms748': toms748}
    if m in S:
        if bracket is None: raise ValueError(f'Bracket needed for {method}')
        return S[m](g, *map(float, bracket[:2]), args=args, full_output=True, disp=False, **k)[1]
    if m not in ('secant', 'newton', 'halley'): raise ValueError(f'Unknown solver {method}')
    if x0 is None: raise ValueError(f'x0 must not be None for {method}')
    if 'xtol' in k: k['tol'] = k.pop('xtol')
    return newton(g, x0, None if m == 'secant' else fprime, args, fprime2=fprime2 if m == 'halley' else None, x1=x1, full_output=True, disp=False, **k)[1]


def fixed_point(func, x0, args=(), xtol=1e-8, maxiter=500, method='del2'):
    """x = func(x), by default with Steffensen's acceleration"""
    scalar = np.ndim(x0) == 0; x = vec(x0); f = lambda v: vec(func(float(v[0]) if scalar else v, *tup(args)))
    for _ in range(maxiter):
        a = f(x)
        if method == 'del2': b = f(a); d = b - 2 * a + x; p = np.where(d != 0, x - (a - x) ** 2 / np.where(d != 0, d, 1.0), b)
        else: p = a
        e = np.where(x != 0, (p - x) / np.where(x != 0, x, 1.0), p)
        if bool((np.abs(e) < xtol).all()): return float(p[0]) if scalar else p.reshape(np.asarray(x0).shape)
        x = p
    raise RuntimeError(f'Failed to converge after {maxiter} iterations, value is {p}')
