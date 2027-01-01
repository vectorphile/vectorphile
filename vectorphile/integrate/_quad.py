"""Integrals of functions and of samples"""
from __future__ import annotations
import math
import warnings

import vectorphile.numpy as np
from vectorphile.integrate import _tables as K

EPS, inf, _BIG = 2.220446049250313e-16, math.inf, 1.7976931348623157e308
_TINY = 2.2250738585072014e-308


class IntegrationWarning(UserWarning): pass


_MSG = {1: 'The maximum number of subdivisions ({}) has been achieved. If increasing the limit yields no improvement it is advised to analyze the integrand in order to determine the difficulties.',
        2: 'The occurrence of roundoff error is detected, which prevents the requested tolerance from being achieved. The error may be underestimated.',
        3: 'Extremely bad integrand behavior occurs at some points of the integration interval.',
        4: 'The algorithm does not converge. Roundoff error is detected in the extrapolation table.',
        5: 'The integral is probably divergent, or slowly convergent.', 6: 'The integral is probably divergent, or slowly convergent.'}


def _rule(f, a, b, X, W, G):
    """Gauss-Kronrod on [a, b]: (integral, error, integral of |f|, integral of |f - mean|)"""
    c, h = (a + b) / 2, (b - a) / 2; v = [f(c + h * x) for x in X]; r = sum(map(float.__mul__, W, v)); g = sum(map(float.__mul__, G, v[1::2])); m = r / 2
    t = sum(w * abs(y) for w, y in zip(W, v)) * abs(h); d = sum(w * abs(y - m) for w, y in zip(W, v)) * abs(h); e = abs((r - g) * h)
    if d and e: e = d * min(1.0, (200 * e / d) ** 1.5)
    if t > _TINY / (50 * EPS): e = max(50 * EPS * t, e)
    return r * h, e, t, d


class _Epsilon:
    """Wynn's epsilon algorithm: guesses the limit of a sequence, and how far off the guess may be"""
    def __init__(self, first): self.t, self.last, self.calls = [first], [], 0
    def __call__(self, v):
        t = self.t; t.append(v); self.calls += 1; n = num = len(t); r, err = v, _BIG
        if n < 3: return r, max(err, 5 * EPS * abs(r))
        t.append(v); t.append(t[n - 1]); t[n + 1] = v; new = (n - 1) // 2; t[n - 1] = _BIG; k = n - 1
        for i in range(1, new + 1):
            res, e0, e1 = t[k + 2], t[k - 2], t[k - 1]; d2, d3 = res - e1, e1 - e0; r2, r3 = abs(d2), abs(d3); t2, t3 = max(abs(res), abs(e1)) * EPS, max(abs(e1), abs(e0)) * EPS
            if r2 <= t2 and r3 <= t3: del t[n:]; t[n - 1] = v; return res, max(r2 + r3, 5 * EPS * abs(res))
            e3 = t[k]; t[k] = e1; d1 = e1 - e3
            if abs(d1) <= max(abs(e1), abs(e3)) * EPS or r2 <= t2 or r3 <= t3: n = 2 * i - 1; break
            s = 1 / d1 + 1 / d2 - 1 / d3
            if abs(s * e1) <= 1e-4: n = 2 * i - 1; break
            res = e1 + 1 / s; t[k] = res; k -= 2; e = r2 + abs(res - (e1 + d2)) + r3
            if e <= err: err, r = e, res
        if n == 50: n = 49
        for i in range(0 if num % 2 else 1, num, 2): t[i] = t[i + 2]
        self.t = t[num - n:num]
        if len(self.last) < 3: self.last.append(r); err = _BIG
        else: err = sum(abs(r - q) for q in self.last); self.last = [*self.last[1:], r]
        return r, max(err, 5 * EPS * abs(r))


def _qags(f, a, b, epsabs, epsrel, limit, rule, cuts=()):
    """QUADPACK's adaptive integrator with extrapolation: (integral, error, intervals, code)"""
    ends = [a, *sorted(cuts), b]; S = []; result = err = size = dev = 0.0
    for p, q in zip(ends, ends[1:]): r, e, t, d = _rule(f, p, q, *rule); S.append((e, p, q, r)); result += r; err += e; size += t; dev += d
    bound = max(epsabs, epsrel * abs(result)); code = 0
    if err <= 100 * EPS * size and err > bound: code = 2
    if limit <= len(S): code = 1
    if result != result or code or err <= bound and err != dev or err == 0: return result, err, len(S), code
    S.sort(key=lambda t: -t[0]); eps = _Epsilon(result); area, total = result, err; best, off = result, _BIG; pos = 0; stuck = 0; extrap = noext = False; i1 = i2 = i3 = 0; rough = False; correc = 0.0; signed = abs(result) < (1 - 50 * EPS) * size; small = max(q - p for _, p, q, _ in S) * 0.375 if cuts else abs(b - a) * 0.375; large = total; test = bound; first = not cuts; direct_ = False
    for last in range(len(S) + 1, limit + 1):
        pos = min(pos, len(S) - 1); e, p, q, r = S.pop(pos); m = (p + q) / 2; r1, e1, t1, d1 = _rule(f, p, m, *rule); r2, e2, t2, d2 = _rule(f, m, q, *rule); r12, e12 = r1 + r2, e1 + e2; total += e12 - e; area += r12 - r
        if d1 != e1 and d2 != e2:
            if abs(r - r12) <= 1e-5 * abs(r12) and e12 >= 0.99 * e: i2, i1 = i2 + extrap, i1 + (not extrap)
            if last > 10 and e12 > e: i3 += 1
        S.append((e1, p, m, r1)); S.append((e2, m, q, r2)); S.sort(key=lambda t: -t[0]); bound = max(epsabs, epsrel * abs(area))
        if i1 + i2 >= 10 or i3 >= 20: code = 2
        if i2 >= 5: rough = True
        if last == limit: code = 1
        if max(abs(p), abs(q)) <= (1 + 100 * EPS) * (abs(m) + 1000 * _TINY): code = 4
        if area != area: return area, inf, last, 3
        if total <= bound: direct_ = True; break
        if code: break
        if first: first = False; large = total; test = bound; eps.t.append(area); continue
        if noext: continue
        large -= e
        if m - p > small: large += e12
        if not extrap:
            if S[pos][2] - S[pos][1] > small: continue
            extrap = True; pos = 1
        if not rough and large > test:
            z = next((i for i in range(pos, len(S)) if S[i][2] - S[i][1] > small), None)
            if z is not None: pos = z; continue
        g, ge = eps(area); stuck += 1
        if stuck > 5 and off < 1e-3 * total: code = 5
        if ge < off:
            stuck = 0; off, best, correc = ge, g, large; test = max(epsabs, epsrel * abs(g))
            if off <= test: break
        if len(eps.t) == 1: noext = True
        if code == 5: break
        pos = 0; extrap = False; small *= 0.5; large = total
    summed = lambda: (math.fsum(t[3] for t in S), total, len(S), code if code <= 2 or direct_ is False else 0)
    if direct_ or off == _BIG: return summed()
    if code or rough:
        if rough: off += correc
        code = code or 3
        if best and area:
            if off / abs(best) > total / abs(area): return summed()
        elif off > total: return summed()
        elif area == 0: return best, off, len(S), code
    if not (signed and max(abs(best), abs(area)) <= size * 0.01) and (area == 0 or not 0.01 <= best / area <= 100 or total > abs(area)): code = 6
    return best, off, len(S), code





def _order(x, w, g):
    """nodes and weights in increasing order, with the Gauss nodes at the odd places"""
    p = sorted(zip(x, w)); return tuple(q for q, _ in p), tuple(q for _, q in p), tuple(g)


_R21, _R15 = _order(K.X21, K.W21, K.G21), _order(K.X15, K.W15, K.G15)


def quad(func, a, b, args=(), full_output=0, epsabs=1.49e-8, epsrel=1.49e-8, limit=50, points=None, weight=None, wvar=None, wopts=None, maxp1=50, limlst=50, complex_func=False):
    """Integral of func from a to b (either may be infinite), and an estimate of its error"""
    args = args if isinstance(args, tuple) else (args,)
    if complex_func:
        r, i = (quad(lambda x, *q, p=p: getattr(complex(func(x, *q)), p), a, b, args, 0, epsabs, epsrel, limit, points, weight, wvar) for p in ('real', 'imag')); return complex(r[0], i[0]), complex(r[1], i[1])
    a, b = float(a), float(b)
    if a != a or b != b: raise ValueError('Integration limits must not be NaN')
    n = [0]
    def f(x): n[0] += 1; v = func(x, *args); return float(v)
    if a == b: return (0.0, 0.0, {'neval': 0}) if full_output else (0.0, 0.0)
    sign = 1.0
    if a > b: a, b, sign = b, a, -1.0
    if epsabs <= 0 and epsrel < max(50 * EPS, 5e-29): raise ValueError("If 'epsabs'<=0, 'epsrel' must be greater than both 5e-29 and 50*(machine epsilon).")
    if weight is not None: r, e, k, c = _weighted(f, a, b, epsabs, epsrel, limit, weight, wvar)
    elif a > -inf and b < inf: r, e, k, c = _qags(f, a, b, epsabs, epsrel, limit, _R21, [float(p) for p in (points if points is not None else ()) if a < p < b])
    else:
        if points is not None: raise ValueError('Infinity inputs cannot be used with break points.')
        if a == -inf and b == inf: h = lambda t: (f((1 - t) / t) + f(-(1 - t) / t)) / (t * t)
        elif b == inf: h = lambda t: f(a + (1 - t) / t) / (t * t)
        else: h = lambda t: f(b - (1 - t) / t) / (t * t)
        r, e, k, c = _qags(h, 0.0, 1.0, epsabs, epsrel, limit, _R15)
    r *= sign; msg = _MSG[c].format(limit) if c else None
    if full_output: return (r, e, {'neval': n[0], 'last': k}, msg) if c else (r, e, {'neval': n[0], 'last': k})
    if c: warnings.warn(msg, IntegrationWarning, stacklevel=2)
    return r, e


def _weighted(f, a, b, epsabs, epsrel, limit, weight, w):
    if weight in ('cos', 'sin'):
        w = float(w); g = math.cos if weight == 'cos' else math.sin
        if a > -inf and b < inf:
            n = min(max(1, int(abs(w) * (b - a) / (2 * math.pi))), 2000); return _qags(lambda x: f(x) * g(w * x), a, b, epsabs, epsrel, limit + 2 * n, _R21, [a + (b - a) * i / n for i in range(1, n)])
        if a == -inf and b == inf: p, q = _weighted(f, 0.0, b, epsabs / 2, epsrel, limit, weight, w), _weighted(lambda x: f(-x), 0.0, b, epsabs / 2, epsrel, limit, weight, w); return p[0] + (q[0] if weight == 'cos' else -q[0]), p[1] + q[1], p[2] + q[2], max(p[3], q[3])
        if a == -inf: r = _weighted(lambda x: f(-x), -b, inf, epsabs, epsrel, limit, weight, w); return r[0] if weight == 'cos' else -r[0], *r[1:]
        if w == 0: return (0.0, 0.0, 0, 0) if weight == 'sin' else _qags(lambda t: f(a + (1 - t) / t) / (t * t), 0.0, 1.0, epsabs, epsrel, limit, _R15)
        h = math.pi / abs(w); s = 0.0; x = a; ep = None; r, e = 0.0, inf                 # half a wave at a time, then the limit of the alternating sums
        for k in range(400):
            y = (math.floor(x / h + 1e-9) + 1) * h; v = _qags(lambda t: f(t) * g(w * t), x, y, epsabs * 1e-2, epsrel, limit, _R21); s += v[0]; x = y
            if ep is None: ep = _Epsilon(s); continue
            r, e = ep(s)
            if e <= max(epsabs, epsrel * abs(r)) or abs(v[0]) < 1e-3 * epsabs and k > 5: return (r, e, k, 0) if e < abs(v[0]) + epsabs else (s, abs(v[0]), k, 0)
        return r, e, k, 1
    if a == -inf or b == inf: raise ValueError(f'Cannot integrate with weight="{weight}" over an infinite interval.')
    if weight == 'cauchy':
        c = float(w)
        if not a < c < b: return _qags(lambda x: f(x) / (x - c), a, b, epsabs, epsrel, limit, _R21)
        h = min(c - a, b - c); p = _qags(lambda t: (f(c + t) - f(c - t)) / t, 0.0, h, epsabs / 2, epsrel, limit, _R21); q = _qags(lambda x: f(x) / (x - c), c + h, b, epsabs / 2, epsrel, limit, _R21) if b - c > h else _qags(lambda x: f(x) / (x - c), a, c - h, epsabs / 2, epsrel, limit, _R21) if c - a > h else (0.0, 0.0, 0, 0)
        return p[0] + q[0], p[1] + q[1], p[2] + q[2], max(p[3], q[3])
    if weight in ('alg', 'alg-loga', 'alg-logb', 'alg-log'):
        al, be = map(float, w)
        if al <= -1 or be <= -1: raise ValueError('wvar parameters (alpha, beta) must both be > -1.')
        A, B = 'loga' in weight or weight == 'alg-log', 'logb' in weight or weight == 'alg-log'; m = (a + b) / 2; L = m - a; p, q = 1 / (al + 1), 1 / (be + 1)     # u = t^(1/p) removes the end singularity
        lo = lambda u: (lambda t: f(a + t) * (b - a - t) ** be * (math.log(t) if A else 1.0) * (math.log(b - a - t) if B else 1.0) * p)(max(u, _TINY) ** p) if u else 0.0
        hi = lambda u: (lambda t: f(b - t) * (b - a - t) ** al * (math.log(b - a - t) if A else 1.0) * (math.log(t) if B else 1.0) * q)(max(u, _TINY) ** q) if u else 0.0
        r, s = _qags(lo, 0.0, L ** (al + 1), epsabs / 2, epsrel, limit, _R21), _qags(hi, 0.0, L ** (be + 1), epsabs / 2, epsrel, limit, _R21); return r[0] + s[0], r[1] + s[1], r[2] + s[2], max(r[3], s[3])
    raise ValueError(f'{weight} not a recognized weighting function.')


def _call(g, *a): return g(*a) if callable(g) else g
def dblquad(func, a, b, gfun, hfun, args=(), epsabs=1.49e-8, epsrel=1.49e-8):
    """Integral of func(y, x) for x from a to b and y from gfun(x) to hfun(x)"""
    return nquad(func, [lambda x, *_: (_call(gfun, x), _call(hfun, x)), (a, b)], args, {'epsabs': epsabs, 'epsrel': epsrel})
def tplquad(func, a, b, gfun, hfun, qfun, rfun, args=(), epsabs=1.49e-8, epsrel=1.49e-8):
    """Integral of func(z, y, x) for x from a to b, y from gfun(x) to hfun(x), z from qfun(x, y) to rfun(x, y)"""
    return nquad(func, [lambda y, x, *_: (_call(qfun, x, y), _call(rfun, x, y)), lambda x, *_: (_call(gfun, x), _call(hfun, x)), (a, b)], args, {'epsabs': epsabs, 'epsrel': epsrel})


def nquad(func, ranges, args=None, opts=None, full_output=False):
    """Integral over several variables: func(x0, x1, ...); a range may be a function of the variables after it"""
    args = tuple(args or ()); d = len(ranges); worst = [0.0]; n = [0]
    if not d: return func(*args), 0.0
    def level(i, tail):
        o = opts if isinstance(opts, dict) or opts is None else opts[i]; o = dict(_call(o, *tail) or {}); lo, hi = _call(ranges[i], *tail); r = quad(at(i, tail), lo, hi, **o)
        worst[0] = max(worst[0], r[1]); return r[0]
    def at(i, tail):
        if i: return lambda x: level(i - 1, (x, *tail))
        def g(x): n[0] += 1; return func(x, *tail)
        return g
    r = level(d - 1, args); return (r, worst[0], {'neval': n[0]}) if full_output else (r, worst[0])


def quad_vec(f, a, b, epsabs=1e-200, epsrel=1e-8, norm='2', cache_size=0, limit=10000, workers=1, points=None, quadrature=None, full_output=False, *, args=()):
    """Integral of a function whose values are arrays"""
    import heapq
    a, b = float(a), float(b); size = (lambda v: math.sqrt(float((v * v).sum()))) if norm == '2' else (lambda v: float(np.abs(v).max())); g = lambda x: np.asarray(f(x, *args), dtype='float64'); X, W, G = _R21 if a > -inf and b < inf else _R15
    if a > b: r = quad_vec(f, b, a, epsabs, epsrel, norm, points=points, limit=limit, args=args); return -r[0], r[1]
    lo, hi = a, b
    if a == -inf and b == inf: h = lambda t: (g((1 - t) / t) + g(-(1 - t) / t)) / (t * t); lo, hi = 0.0, 1.0
    elif b == inf: h = lambda t: g(a + (1 - t) / t) / (t * t); lo, hi = 0.0, 1.0
    elif a == -inf: h = lambda t: g(b - (1 - t) / t) / (t * t); lo, hi = 0.0, 1.0
    else: h = g
    def rule(p, q):
        c, w = (p + q) / 2, (q - p) / 2; V = np.stack([h(c + w * x) for x in X]); sh = V.shape[1:]; V = V.reshape(len(X), -1); r = (np.asarray(W) @ V) * w; s = (np.asarray(G) @ V[1::2]) * w; d = size((np.asarray(W) @ np.abs(V - r / (2 * w))) * abs(w)); e = size(r - s)
        if d and e: e = d * min(1.0, (200 * e / d) ** 1.5)
        return r.reshape(sh), max(e, 0.0)
    cut = [lo, *sorted(p for p in (points or ()) if lo < p < hi), hi]; H = []; total = err = None; k = 0
    for p, q in zip(cut, cut[1:]): r, e = rule(p, q); heapq.heappush(H, (-e, k, p, q, r)); k += 1; total = r if total is None else total + r; err = e if err is None else err + e
    while err > max(epsabs, epsrel * size(total)) and k < limit:
        e, _, p, q, r = heapq.heappop(H); m = (p + q) / 2
        if m in (p, q): heapq.heappush(H, (0.0, k, p, q, r)); break
        r1, e1 = rule(p, m); r2, e2 = rule(m, q); total = total + (r1 + r2 - r); k += 1; heapq.heappush(H, (-e1, k, p, m, r1)); k += 1; heapq.heappush(H, (-e2, k, m, q, r2)); err = sum(-t[0] for t in H)
        if err <= 100 * EPS * size(total): break
    total = float(total) if total.ndim == 0 else total; return total, err


def fixed_quad(func, a, b, args=(), n=5):
    """Gauss-Legendre with n points; func receives them all at once"""
    from vectorphile.scipy.special import roots_legendre
    if math.isinf(a) or math.isinf(b): raise ValueError('Gaussian quadrature is only available for finite limits.')
    x, w = roots_legendre(n); y = (b - a) * (x + 1) / 2 + a
    try: v = np.asarray(func(y, *args), dtype='float64')
    except TypeError: v = np.asarray([func(t, *args) for t in y.tolist()], dtype='float64')      # a function of plain numbers
    if v.ndim == 0: v = v * np.ones(n)
    r = (w * v).sum(axis=-1) * ((b - a) / 2); return (float(r) if np.ndim(r) == 0 else r), None


def quadrature(func, a, b, args=(), tol=1.49e-8, rtol=1.49e-8, maxiter=50, vec_func=True, miniter=1): return quad(func, a, b, args=args, limit=maxiter, epsabs=tol, epsrel=rtol)
def romberg(function, a, b, args=(), tol=1.48e-8, rtol=1.48e-8, show=False, divmax=10, vec_func=False): return quad(function, a, b, args=args, epsabs=tol, epsrel=rtol)[0]


def _samples(y, x, axis):
    """y with the chosen axis last, and the spacings"""
    y = np.moveaxis(np.asarray(_plain(y), dtype='float64'), axis, -1)
    if x is None: return y, None
    x = np.asarray(_plain(x), dtype='float64'); x = x if x.ndim == 1 else np.moveaxis(x, axis, -1)
    if x.shape[-1] != y.shape[-1]: raise ValueError('If given, length of x along axis must be the same as y.')
    return y, x[..., 1:] - x[..., :-1]
def _plain(v): return (v._cpu_data() if hasattr(v, '_cpu_data') else v._data) if hasattr(v, 'requires_grad') else v
def _out(r): return float(r) if np.ndim(r) == 0 else r


def trapezoid(y, x=None, dx=1.0, axis=-1): y, h = _samples(y, x, axis); return _out(((y[..., 1:] + y[..., :-1]) * (dx if h is None else h)).sum(axis=-1) / 2)
def cumulative_trapezoid(y, x=None, dx=1.0, axis=-1, initial=None):
    y, h = _samples(y, x, axis); r = np.cumsum((y[..., 1:] + y[..., :-1]) * (dx if h is None else h) / 2, axis=-1)
    if initial is not None: r = np.concatenate([np.zeros((*r.shape[:-1], 1)) + float(initial), r], axis=-1)
    return np.moveaxis(r, -1, axis)


def simpson(y, x=None, *, dx=1.0, axis=-1):
    """Simpson's rule, also for uneven spacing and for an even number of samples"""
    y, h = _samples(y, x, axis); n = y.shape[-1]; h = (np.zeros(max(n - 1, 0)) + dx) if h is None else h
    if n < 3: return _out((y[..., 1:] + y[..., :-1]) @ np.ones(max(n - 1, 0)) * (0.5 * float(h[0])) if n == 2 and h.ndim == 1 else ((y[..., 1:] + y[..., :-1]) * h).sum(axis=-1) / 2)
    m = n if n % 2 else n - 1; a, b = h[..., 0:m - 1:2], h[..., 1:m - 1:2]; s = a + b; p, q, r = y[..., 0:m - 2:2], y[..., 1:m - 1:2], y[..., 2:m:2]
    t = (s / 6 * (p * (2 - b / a) + q * (s * s / (a * b)) + r * (2 - a / b))).sum(axis=-1)
    if m < n:                                                             # Cartwright's correction for the last interval
        u, v = h[..., -1], h[..., -2]; t = t + y[..., -1] * ((2 * u * u + 3 * v * u) / (6 * (v + u))) + y[..., -2] * ((u * u + 3 * v * u) / (6 * v)) - y[..., -3] * (u ** 3 / (6 * v * (v + u)))
    return _out(t)


def cumulative_simpson(y, *, x=None, dx=1.0, axis=-1, initial=None):
    y, h = _samples(y, x, axis); n = y.shape[-1]
    if n < 3: return cumulative_trapezoid(np.moveaxis(y, -1, axis), None if x is None else x, dx, axis, initial)
    h = np.zeros(n - 1) + dx if h is None else h
    def part(y, h): a, b = h[..., :-1], h[..., 1:]; p, q, r = y[..., :-2], y[..., 1:-1], y[..., 2:]; return a / 6 * ((3 - a / (a + b)) * p + (3 + a * a / (b * (a + b)) + a / (a + b)) * q - a * a / (b * (a + b)) * r)
    f = part(y, h); g = part(y[..., ::-1], h[..., ::-1])[..., ::-1]; o = np.zeros((*y.shape[:-1], n - 1)); o[..., 0:n - 2:2] = f[..., ::2]; o[..., 1::2] = g[..., ::2]
    if (n - 1) % 2: o[..., -1] = g[..., -1]
    r = np.cumsum(o, axis=-1)
    if initial is not None: r = np.concatenate([np.zeros((*r.shape[:-1], 1)), r], axis=-1) + float(initial)
    return np.moveaxis(r, -1, axis)


def romb(y, dx=1.0, axis=-1, show=False):
    """Romberg's method on 2^k + 1 even samples"""
    y, _ = _samples(y, None, axis); n = y.shape[-1] - 1; k = n.bit_length() - 1
    if n < 1 or 1 << k != n: raise ValueError('Number of samples must be one plus a non-negative power of 2.')
    R = []
    for i in range(k + 1):
        s = n >> i; z = y[..., ::s]; t = ((z[..., 1:] + z[..., :-1]).sum(axis=-1)) * (s * dx / 2); row = [t]
        for j in range(1, i + 1): row.append(row[-1] + (row[-1] - R[-1][j - 1]) / (4 ** j - 1))
        R.append(row)
    return _out(R[-1][-1])


def newton_cotes(rn, equal=0):
    """Weights of the Newton-Cotes rule, and its error coefficient"""
    from fractions import Fraction as Q
    x = [Q(i) for i in range(rn + 1)] if isinstance(rn, int) else [Q(float(v)) for v in (rn.tolist() if hasattr(rn, 'tolist') else rn)]; n = len(x) - 1; w = []
    if n < 1 or x[0] != 0 or x[-1] != n: raise ValueError('The sample positions must start at 0 and end at N')
    for i in range(n + 1):
        p = [Q(1)]
        for j in range(n + 1):
            if j != i: d = x[i] - x[j]; p = [(a - x[j] * b) / d for a, b in zip([Q(0), *p], [*p, Q(0)])]
        w.append(sum(c * Q(n) ** (k + 1) / (k + 1) for k, c in enumerate(p)))
    m = n + 1 if n % 2 else n + 2; e = Q(n) ** (m + 1) / (m + 1) - sum(a * v ** m for a, v in zip(w, x)); return np.asarray([float(v) for v in w]), float(e / math.factorial(m))


simps, trapz, cumtrapz = simpson, trapezoid, cumulative_trapezoid
