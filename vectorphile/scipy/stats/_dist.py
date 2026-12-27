"""The framework of the distributions: a family gives its density and what else it knows in closed form; the rest is computed numerically."""
from __future__ import annotations
import builtins as _b
import functools
import math

import vectorphile.numpy as np
from vectorphile._core.ndarray import NDArray
from vectorphile.scipy._base import _back, _in, is_tensor

inf, nan = math.inf, math.nan


def arr(x): return np.asarray(_in(x)).astype('float64')
def out(r): return r.item() if isinstance(r, NDArray) and r.ndim == 0 else r


def rng_of(seed):
    """A generator from random_state: None, a number or a generator"""
    if seed is None: return np.random
    return seed if hasattr(seed, 'uniform') else np.random.RandomState(int(seed))


@functools.lru_cache(maxsize=4)
def _nodes(k=161, top=3.7):
    t = np.linspace(-top, top, k); s, c = np.sinh(t) * (math.pi / 2), np.cosh(t) * (math.pi / 2) * (2 * top / (k - 1)); return s, c


def integrate(f, lo, hi, k=161):
    """The integral of f(x) from lo to hi (arrays; either may be infinite), by double exponential quadrature; f gets a last axis more"""
    lo, hi = np.broadcast_arrays(arr(lo), arr(hi)); s, c = _nodes(k); a, b = lo.reshape((*lo.shape, 1)), hi.reshape((*hi.shape, 1)); fa, fb = np.isfinite(a), np.isfinite(b)
    ch, e = np.cosh(s), np.exp(s); half = np.where(fa & fb, (b - a) / 2, 0.0); a0, b0 = np.where(fa, a, 0.0), np.where(fb, b, 0.0)
    near = np.where(s < 0, a0 + half * (2 / (1 + np.exp(-2 * s))), b0 - half * (2 / (1 + np.exp(2 * s))))
    x = np.where(fa & fb, near, np.where(fa, a0 + e, np.where(fb, b0 - e, np.sinh(s)))); w = np.where(fa & fb, half / (ch * ch), np.where(fa | fb, e, ch)) * c
    y = f(x); y = np.where(np.isfinite(y), y, 0.0); return (y * w).sum(axis=-1)


class Frozen:
    """A distribution with its parameters fixed"""
    def __init__(self, dist, *args, **kw): self.dist, self.args, self.kwds = dist, args, kw
    def __getattr__(self, name):
        if name[0] == '_' or name in ('fit', 'freeze', 'nnlf'): raise AttributeError(name)
        f = getattr(self.dist, name)
        if not callable(f): return f
        if name in ('rvs', 'interval', 'moment', 'expect', 'stats', 'support', 'mean', 'var', 'std', 'median', 'entropy'): return getattr(self, '_' + name) if hasattr(type(self), '_' + name) else functools.partial(self._last, f, name)
        return functools.partial(self._first, f)
    @property
    def random_state(self): return self.dist.random_state
    @property
    def a(self): return self.support()[0]
    @property
    def b(self): return self.support()[1]
    def _first(self, f, x): return f(x, *self.args, **self.kwds)
    def _last(self, f, name, *a, **k):
        if name in ('interval', 'moment'): return f(*(a or (k.pop('confidence' if name == 'interval' else 'order'),)), *self.args, **self.kwds)
        if name == 'rvs': return f(*self.args, **self.kwds, **dict(zip(('size', 'random_state'), a)), **k)
        if name == 'stats': return f(*self.args, **self.kwds, moments=a[0] if a else k.get('moments', 'mv'))
        if name == 'expect': return f(*(a or (k.pop('func', None),)), args=self.args, **self.kwds, **k)
        return f(*self.args, **self.kwds)
    def __repr__(self): return f'<frozen {self.dist.name} {self.args} {self.kwds}>'


class _Base:
    """What continuous and discrete distributions share. A family is described by functions of arrays:
    sup(*shapes) support, ok(*shapes) valid shapes, stat(*shapes) (mean, variance, skewness, excess kurtosis), mom(k, *shapes) raw moments."""
    discrete, random_state = False, None

    def __init__(self, name='', shapes='', **fs):
        self.name, self.shapes = name, ', '.join(shapes.replace(',', ' ').split()) or None; self._names = shapes.replace(',', ' ').split(); self.numargs = len(self._names)
        for k, v in fs.items(): setattr(self, '_' + k, v)
        self.__doc__ = f"The {name} distribution" + (f", with shapes {self.shapes}" if self.shapes else '')

    def _setup(self): pass
    def __call__(self, *a, **k): return Frozen(self, *a, **k)
    freeze = __call__
    def __repr__(self): return f'<distribution {self.name}>'
    def _ok(self, *s): r = np.asarray(True); return functools.reduce(lambda x, y: x & (y > 0), s, r)
    def _sup(self, *s): return self.a, self.b
    a, b = -inf, inf

    def _parse(self, a, k, first=()):
        """(first ones), shapes, loc, scale from positional and named arguments"""
        names = [*first, *self._names, 'loc', *(() if self.discrete else ('scale',))]; v = dict(zip(names, a))
        if len(a) > len(names): raise TypeError(f'{self.name}: too many arguments')
        for n in k:
            if n not in names or n in v: raise TypeError(f'{self.name}: unexpected argument {n!r}')
        v.update(k); miss = [n for n in names if n not in v and n not in ('loc', 'scale')]
        if miss: raise TypeError(f"{self.name}: missing argument {', '.join(miss)}")
        return [v[n] for n in first], [arr(v[n]) for n in self._names], arr(v.get('loc', 0.0)), arr(v.get('scale', 1.0))

    def _call(self, core, a, k):
        """core(x, shapes, loc, scale) with everything broadcast; tensors in, tensors out"""
        ten = any(map(is_tensor, a)) or any(map(is_tensor, k.values())); (x,), s, loc, scale = self._parse(a, k, ('x' if 'x' in k else 'k' if 'k' in k else 'q' if 'q' in k else 'x',)); xs = np.broadcast_arrays(arr(x), loc, scale, *s)
        ok = np.asarray(self._ok(*xs[3:])) & (xs[2] > 0) & ~np.isnan(xs[0]); r = np.where(ok, core(xs[0], xs[3:], xs[1], xs[2]), nan); return _back(r) if ten else out(r)

    # moments
    def _raw(self, s, n=4): return [self._mom(k, *s) for k in range(1, n + 1)]
    def _stat(self, *s):
        m1, m2, m3, m4 = (np.asarray(m) * 1.0 for m in self._raw(s)); v = m2 - m1 * m1; bad = ~np.isfinite(v); w = np.where(bad | (v <= 0), 1.0, v)
        c3, c4 = m3 - 3 * m1 * m2 + 2 * m1 ** 3, m4 - 4 * m1 * m3 + 6 * m1 * m1 * m2 - 3 * m1 ** 4; v = np.where(np.isfinite(m1), np.where(np.isfinite(m2), v, inf), nan)
        return m1, v, np.where(bad | ~np.isfinite(m3), nan, c3 / w ** 1.5), np.where(bad | ~np.isfinite(m4), nan, c4 / (w * w) - 3)
    def _moments(self, a, k):
        _, s, loc, scale = self._parse(a, k); xs = np.broadcast_arrays(loc, scale, *s); s = xs[2:]; ok = np.asarray(self._ok(*s)) & (xs[1] > 0); m, v, g, h = self._stat(*s)
        return [np.where(ok, np.broadcast_to(np.asarray(t) * 1.0, xs[0].shape), nan) for t in (m * xs[1] + xs[0], v * xs[1] * xs[1], g, h)]
    def stats(self, *a, moments='mv', **k): r = dict(zip('mvsk', self._moments(a, k))); t = tuple(out(r[c]) for c in 'mvsk' if c in moments); return t if len(t) > 1 else t[0]
    def mean(self, *a, **k): return out(self._moments(a, k)[0])
    def var(self, *a, **k): return out(self._moments(a, k)[1])
    def std(self, *a, **k): return out(np.sqrt(self._moments(a, k)[1]))
    def median(self, *a, **k): return self.ppf(0.5, *a, **k)
    def interval(self, confidence, *a, **k): c = arr(confidence); return self.ppf((1 - c) / 2, *a, **k), self.ppf((1 + c) / 2, *a, **k)
    def moment(self, order, *a, **k):
        _, s, loc, scale = self._parse(a, k); n = int(order); r = 0.0
        for j in range(n + 1): r = r + math.comb(n, j) * scale ** j * loc ** (n - j) * (self._mom(j, *s) if j else 1.0)
        return out(np.asarray(r))
    def support(self, *a, **k): _, s, loc, scale = self._parse(a, k); lo, hi = self._sup(*s); return out(np.asarray(lo * scale + loc)), out(np.asarray(hi * scale + loc))
    def logcdf(self, *a, **k): return _log2(self.cdf(*a, **k), self.sf(*a, **k))
    def logsf(self, *a, **k): return _log2(self.sf(*a, **k), self.cdf(*a, **k))

    def rvs(self, *a, size=None, random_state=None, **k):
        _, s, loc, scale = self._parse(a, k); shape = np.broadcast_shapes(loc.shape, scale.shape, *(v.shape for v in s)); size = shape if size is None else (size,) if isinstance(size, int) else tuple(size)
        if not bool(np.asarray(self._ok(*s) if s else True).all()): raise ValueError('Domain error in arguments.')
        g = rng_of(random_state if random_state is not None else self.random_state); x = self._rvs(g, size, *s); r = np.asarray(x) * scale + loc if not self.discrete else (np.asarray(x) + loc).astype('int64'); r = np.broadcast_to(r, size).copy() if r.shape != size else r; return out(r)
    def _rvs(self, g, size, *s): u = np.asarray(g.uniform(size=size)).astype('float64'); xs = np.broadcast_arrays(u, *s); return self._ppf_all(xs[0], xs[1:])


def _log2(p, q):
    """log p, from q = 1 - p where p is near 1"""
    a, b = arr(p), arr(q); r = np.where(a > 0.5, np.log1p(-np.minimum(b, 0.75)), np.log(a)); r = np.where(np.isnan(a), nan, r); return _back(r) if is_tensor(p) else out(r)
def _log(r): return out(np.log(arr(r))) if not is_tensor(r) else r.log()


class rv_continuous(_Base):
    """A continuous distribution. Subclasses may define _pdf, _cdf, ... with (x, *shapes)."""
    def __init__(self, momtype=1, a=None, b=None, xtol=1e-14, badvalue=None, name=None, longname=None, shapes=None, seed=None, **fs):
        if shapes is None and not fs:
            import inspect
            for n in ('_pdf', '_logpdf', '_cdf', '_ppf'):
                if n in type(self).__dict__: shapes = ' '.join(list(inspect.signature(getattr(self, n)).parameters)[1:]); break
        _Base.__init__(self, name or 'distribution', shapes or '', **fs); self.random_state = seed
        if a is not None: self.a = a
        if b is not None: self.b = b
        own = lambda n: n in self.__dict__ or getattr(type(self), n) is not getattr(rv_continuous, n)
        if not own('_logpdf'):
            if own('_pdf'): self._logpdf = lambda x, *s: np.log(np.asarray(self._pdf(x, *s)))
            elif own('_cdf'): self._pdf = self._slope; self._logpdf = lambda x, *s: np.log(np.asarray(self._slope(x, *s)))
        if own('_sf') and not own('_cdf'): self._cdf = lambda x, *s: 1 - self._sf(x, *s)
        elif own('_cdf') and not own('_sf'): self._sf = lambda x, *s: 1 - self._cdf(x, *s)
        if own('_isf') and not own('_ppf'): self._ppf = lambda q, *s: self._isf(1 - q, *s)
        elif own('_ppf') and not own('_isf'): self._isf = lambda q, *s: self._ppf(1 - q, *s)

    # what a family may leave out
    _mid = staticmethod(lambda *s: 0.0)
    def _pdf(self, x, *s): return np.exp(self._logpdf(x, *s))
    def _logpdf(self, x, *s): raise NotImplementedError
    def _slope(self, x, *s):
        """The derivative of the distribution function; from one side only near an end of the support"""
        h = 1e-5 * np.maximum(1.0, np.abs(x)); f = lambda d: self._cdf_all(x + d, s); lo, hi = (arr(v) for v in self._sup(*s)); r = (8 * (f(h) - f(-h)) - (f(2 * h) - f(-2 * h))) / (12 * h); d = np.where(x - 2 * h < lo, h, np.where(x + 2 * h > hi, -h, 0.0))
        if bool((d != 0).any()): e = np.where(d != 0, d, 1.0); r = np.where(d != 0, (-25 * f(0.0) + 48 * f(e) - 36 * f(2 * e) + 16 * f(3 * e) - 3 * f(4 * e)) / (12 * e), r)
        return np.maximum(r, 0.0)
    def _area(self, x, s, upper):
        lo, hi = (np.broadcast_to(arr(v), x.shape) for v in self._sup(*s)); e = [v.reshape((*v.shape, 1)) for v in s]; c = np.clip(np.broadcast_to(arr(self._mid(*s)), x.shape), lo, hi); f = lambda t: self._pdf(t, *e)
        left = integrate(f, lo, np.minimum(x, c)) + np.where(x > c, integrate(f, c, np.maximum(x, c)), 0.0); right = integrate(f, np.maximum(x, c), hi) + np.where(x < c, integrate(f, np.minimum(x, c), c), 0.0)
        return np.where(x > c, right, 1 - left) if upper else np.where(x > c, 1 - right, left)
    def _cdf(self, x, *s): return self._area(x, s, False)
    def _sf(self, x, *s): return self._area(x, s, True)
    def _find(self, q, s, upper):
        """The x with cdf(x) = q (or sf(x) = q): a bracket, then Newton's steps kept inside it"""
        lo, hi = (np.broadcast_to(arr(v), q.shape).copy() for v in self._sup(*s)); F = (lambda x: q - self._sf_all(x, s)) if upper else (lambda x: self._cdf_all(x, s) - q); c = np.broadcast_to(arr(self._mid(*s)), q.shape)
        a = np.where(np.isfinite(lo), lo, np.minimum(c, np.where(np.isfinite(hi), hi, c)) - 1); b = np.where(np.isfinite(hi), hi, np.maximum(c, np.where(np.isfinite(lo), lo, c)) + 1); st = np.ones(q.shape)
        for _ in range(80):
            m1, m2 = ~np.isfinite(lo) & (F(a) > 0), ~np.isfinite(hi) & (F(b) < 0)
            if not bool((m1 | m2).any()): break
            st = st * 2.5; b = np.where(m1, a, b); a = np.where(m1, a - st, a); a = np.where(m2, b, a); b = np.where(m2, b + st, b)
        x = (a + b) / 2
        for i in range(200):
            f = F(x); a, b = np.where(f <= 0, x, a), np.where(f >= 0, x, b); d = self._pdf_all(x, s); n = x - f / np.where(d > 0, d, 1.0); good = (d > 0) & (n > a) & (n < b) & (i % 4 != 3); y = np.where(good, n, (a + b) / 2)
            if bool((np.abs(y - x) <= 4e-16 * np.abs(y) + 1e-300).all() | (b - a <= 4e-16 * np.maximum(np.abs(a), np.abs(b))).all()): break
            x = y
        return y
    def _pieces(self, g, lo, hi, c, w, s):
        """The integral of g over (x - c) / w, split at the median and where the density has a kink (_cuts)"""
        p = [c, *(np.clip(np.broadcast_to(arr(v), c.shape), lo, hi) for v in self._cuts(*s))]; p = [lo, *np.sort(np.stack(p, axis=-1), axis=-1).transpose(-1, *range(c.ndim)), hi]; return sum(np.where(b > a, integrate(g, (a - c) / w, np.where(b > a, b - c, a - c + 1) / w), 0.0) for a, b in zip(p, p[1:]))
    _cuts = staticmethod(lambda *s: ())
    def _ppf(self, q, *s): return self._find(q, s, False)
    def _isf(self, q, *s): return self._find(q, s, True)
    def _mom(self, k, *s):
        s = np.broadcast_arrays(*s) if s else s; shape = s[0].shape if s else (); lo, hi = (np.broadcast_to(arr(v), shape) for v in self._sup(*s)); c = self._ppf_all(np.full(shape, 0.5), s); e = [v.reshape((*v.shape, 1)) for v in s]; f = lambda t: self._pdf(t, *e) * t ** k
        w = np.maximum(self._ppf_all(np.full(shape, 0.75), s) - self._ppf_all(np.full(shape, 0.25), s), 1e-300); ew = w.reshape((*shape, 1)); ec = c.reshape((*shape, 1)); g = lambda t: f(ec + ew * t) * ew; return self._pieces(g, lo, hi, c, w, s)

    # the same with the edges of the support looked after
    def _inside(self, x, s):
        lo, hi = (arr(v) for v in self._sup(*s)); mid = np.where(np.isfinite(lo), np.where(np.isfinite(hi), (lo + hi) / 2, lo + 1), np.where(np.isfinite(hi), hi - 1, 0.0)); return lo, hi, mid
    def _edge(self, f, x, lo, hi, s):
        """f(x); where the formula has no value exactly at an end of the support, its value next to it"""
        r = np.asarray(f(x, *s)); bad = np.isnan(r) & ((x == lo) | (x == hi))
        if not bool(bad.any()): return r
        d = np.maximum(np.abs(x) * 1e-15, 1e-300); return np.where(bad, f(np.where(bad, np.where(x == lo, x + d, x - d), x), *s), r)
    def _pdf_all(self, x, s): lo, hi, mid = self._inside(x, s); on = (x >= lo) & (x <= hi) & np.isfinite(x); r = self._edge(self._pdf, np.where(on, x, mid), lo, hi, s); return np.where(on, r, 0.0)
    def _cdf_all(self, x, s): lo, hi, mid = self._inside(x, s); on = (x > lo) & (x < hi); return np.where(on, np.clip(self._cdf(np.where(on, x, mid), *s), 0.0, 1.0), np.where(x >= hi, 1.0, 0.0))
    def _sf_all(self, x, s): lo, hi, mid = self._inside(x, s); on = (x > lo) & (x < hi); return np.where(on, np.clip(self._sf(np.where(on, x, mid), *s), 0.0, 1.0), np.where(x >= hi, 0.0, 1.0))
    def _at(self, f, q, s, first, last): on = (q > 0) & (q < 1); r = f(np.where(on, q, 0.5), *s); r = np.where(on, r, np.where(q == 0, first, last)); return np.where((q < 0) | (q > 1), nan, r)
    def _ppf_all(self, q, s): lo, hi = self._sup(*s); return self._at(self._ppf, q, s, lo, hi)
    def _isf_all(self, q, s): lo, hi = self._sup(*s); return self._at(self._isf, q, s, hi, lo)

    def pdf(self, *a, **k): return self._call(lambda x, s, l, c: self._pdf_all((x - l) / c, s) / c, a, k)
    def logpdf(self, *a, **k):
        def f(x, s, l, c): y = (x - l) / c; lo, hi, mid = self._inside(y, s); on = (y >= lo) & (y <= hi) & np.isfinite(y); return np.where(on, self._edge(self._logpdf, np.where(on, y, mid), lo, hi, s), -inf) - np.log(c)
        return self._call(f, a, k)
    def cdf(self, *a, **k): return self._call(lambda x, s, l, c: self._cdf_all((x - l) / c, s), a, k)
    def sf(self, *a, **k): return self._call(lambda x, s, l, c: self._sf_all((x - l) / c, s), a, k)
    def ppf(self, *a, **k): return self._call(lambda q, s, l, c: self._ppf_all(q, s) * c + l, a, k)
    def isf(self, *a, **k): return self._call(lambda q, s, l, c: self._isf_all(q, s) * c + l, a, k)
    def _tail(self, own, log, one, a, k):
        if own not in self.__dict__: return log(self, *a, **k)
        def f(x, s, l, c): y = (x - l) / c; lo, hi, mid = self._inside(y, s); on = (y > lo) & (y < hi); return np.where(on, getattr(self, own)(np.where(on, y, mid), *s), np.where((y >= hi) == one, 0.0, -inf))
        return self._call(f, a, k)
    def logcdf(self, *a, **k): return self._tail('_logcdf', _Base.logcdf, True, a, k)
    def logsf(self, *a, **k): return self._tail('_logsf', _Base.logsf, False, a, k)

    def entropy(self, *a, **k):
        _, s, loc, scale = self._parse(a, k); s = np.broadcast_arrays(*s, scale)[:-1] if s else s; return out(np.asarray(self._entropy(*s) + np.log(scale)))
    def _entropy(self, *s): return self._expect(lambda x, *e: -np.where(self._pdf(x, *e) > 0, self._logpdf(x, *e), 0.0), s)
    def _expect(self, h, s):
        shape = s[0].shape if s else (); lo, hi = (np.broadcast_to(arr(v), shape) for v in self._sup(*s)); q = lambda p: self._ppf_all(np.full(shape, p), s); c, w = q(0.5), np.maximum(q(0.75) - q(0.25), 1e-300); e = [v.reshape((*shape, 1)) for v in s]; ec, ew = c.reshape((*shape, 1)), w.reshape((*shape, 1))
        g = lambda t: h(ec + ew * t, *e) * self._pdf(ec + ew * t, *e) * ew; return self._pieces(g, lo, hi, c, w, s)
    def expect(self, func=None, args=(), loc=0, scale=1, lb=None, ub=None, conditional=False, **kwds):
        """The expected value of func(x), between lb and ub"""
        d = self(*args, loc=loc, scale=scale); lo, hi = d.support(); lo, hi = lo if lb is None else _b.max(lo, lb), hi if ub is None else _b.min(hi, ub); m = _b.min(_b.max(d.median(), lo), hi); w = _b.max(d.ppf(0.75) - d.ppf(0.25), 1e-300); func = func or (lambda x: x)
        def g(t):
            x = m + w * t; p = d.pdf(x)
            try: v = np.asarray(func(x)); assert v.shape == x.shape or v.ndim == 0
            except Exception: v = np.array([func(z) for z in x.reshape(-1).tolist()]).reshape(x.shape)
            return v * p * w
        r = float(integrate(g, (lo - m) / w, 0.0) + integrate(g, 0.0, (hi - m) / w)); return r / (d.cdf(hi) - d.cdf(lo)) if conditional else r

    # estimation
    def nnlf(self, theta, x): s, loc, scale = theta[:-2], theta[-2], theta[-1]; return float(-arr(self.logpdf(x, *s, loc, scale)).sum()) if scale > 0 else inf
    def fit(self, data, *args, method='MLE', optimizer=None, **kwds):
        """Shapes, loc and scale of greatest likelihood; f0, fa, floc, fscale keep a parameter fixed"""
        x = arr(data).reshape(-1); n = self.numargs
        if not bool(np.isfinite(x).all()): raise ValueError('The data contains non-finite values.')
        names = [*self._names, 'loc', 'scale']; fixed = {}
        for i, nm in enumerate(names):
            for key in (f'f{i}' if i < n else None, f'f{nm}', f'fix_{nm}'):
                if key and key in kwds: fixed[i] = float(kwds.pop(key))
        start = {n: kwds.pop('loc', None), n + 1: kwds.pop('scale', None)}
        if kwds: raise TypeError(f'Unknown arguments: {kwds}.')
        if len(fixed) == n + 2: raise ValueError('All parameters fixed. There is nothing to optimize.')
        own = self._fit(x, fixed) if hasattr(self, '_fit') and method.upper() == 'MLE' else None
        if own is not None: return tuple(own)
        m, sd = float(x.mean()), float(x.std()) or 1.0; free = [i for i in range(n + 2) if i not in fixed]; best = None
        def penal(p):
            th = [0.0] * (n + 2)
            for i, v in fixed.items(): th[i] = v
            for i, v in zip(free, p): th[i] = v
            if not th[-1] > 0 or not bool(np.asarray(self._ok(*map(arr, th[:n])) if n else True)): return inf
            l = arr(self.logpdf(x, *th)); bad = ~np.isfinite(l); k = int(bad.sum()); return float(-np.where(bad, 0.0, l).sum()) + k * 100 * math.log(1.797e308) if k < x.size else inf
        from vectorphile.scipy.stats._simplex import minimize_simplex
        for guess in ([1.0] * n, [2.5] * n, [0.4] * n) if n and not args else ([*map(float, args)] + [1.0] * (n - len(args)),):
            try:
                d = self(*guess); m0, v0 = d.stats(); lo, hi = d.support(); sc = sd / math.sqrt(v0) if math.isfinite(v0) and v0 > 0 else sd; lc = m - sc * m0 if math.isfinite(m0) else float(np.median(x)); xa, xb = float(x.min()), float(x.max()); r = (xb - xa) or 1.0
                if math.isfinite(lo) and math.isfinite(hi) and not (lc + lo * sc < xa and lc + hi * sc > xb): sc = 1.1 * r / (hi - lo); lc = xa - 0.05 * r - lo * sc
                elif math.isfinite(lo) and lc + lo * sc >= xa: lc = xa - 0.1 * r - lo * sc if lo else xa - 0.1 * r
                elif math.isfinite(hi) and lc + hi * sc <= xb: lc = xb + 0.1 * r - hi * sc
            except Exception: lc, sc = m, sd
            th = [*guess, lc if start[n] is None else start[n], sc if start[n + 1] is None else start[n + 1]]; p, f = minimize_simplex(penal, [th[i] for i in free])
            if best is None or f < best[1] - 1e-9: best = p, f
        th = [0.0] * (n + 2)
        for i, v in fixed.items(): th[i] = v
        for i, v in zip(free, best[0]): th[i] = float(v)
        return tuple(th)
    def fit_loc_scale(self, data, *args): m, v = self.stats(*args); x = arr(data); s = float(np.sqrt(x.var() / v)); return float(x.mean()) - s * m, s


class rv_discrete(_Base):
    """A distribution on whole numbers: a family with _pmf(k, *shapes), or given values=(xk, pk)"""
    discrete = True

    def __new__(cls, *a, values=None, **k): return object.__new__(rv_sample if values is not None and cls is rv_discrete else cls)
    def __init__(self, a=0, b=inf, name=None, badvalue=None, moment_tol=1e-8, values=None, inc=1, longname=None, shapes=None, seed=None, **fs):
        if shapes is None and not fs and type(self) is not rv_sample:
            import inspect
            for n in ('_pmf', '_logpmf', '_cdf'):
                if n in type(self).__dict__: shapes = ' '.join(list(inspect.signature(getattr(self, n)).parameters)[1:]); break
        _Base.__init__(self, name or 'distribution', shapes or '', **fs); self.a, self.b, self.random_state = a, b, seed
        own = lambda n: n in self.__dict__ or getattr(type(self), n) is not getattr(rv_discrete, n)
        if own('_sf') and not own('_cdf'): self._cdf = lambda x, *s: 1 - self._sf(x, *s)
        elif own('_cdf') and not own('_sf'): self._sf = lambda x, *s: 1 - self._cdf(x, *s)
        if own('_cdf') and not own('_pmf') and not own('_logpmf'): self._pmf = lambda x, *s: self._cdf_all(x, s) - self._cdf_all(x - 1, s)

    def _tail(self, own, log, one, a, k):
        if own not in self.__dict__: return log(self, *a, **k)
        def f(x, s, l, c): y = np.floor(x - l); lo, hi = (arr(v) for v in self._sup(*s)); on = (y >= lo) & (y < hi); return np.where(on, getattr(self, own)(np.where(on, y, lo), *s), np.where((y >= hi) == one, 0.0, -inf))
        return self._call(f, a, k)
    def logcdf(self, *a, **k): return self._tail('_logcdf', _Base.logcdf, True, a, k)
    def logsf(self, *a, **k): return self._tail('_logsf', _Base.logsf, False, a, k)
    def _pmf(self, x, *s): return np.exp(self._logpmf(x, *s))
    def _logpmf(self, x, *s): return np.log(np.asarray(self._pmf(x, *s)))
    def _table(self, s, tail=1e-17, most=2_000_000):
        """All values that matter, with their probabilities along a last axis; also where it starts"""
        lo, hi = (float(arr(v).min() if i == 0 else arr(v).max()) for i, v in enumerate(self._sup(*s))); e = [v.reshape((*v.shape, 1)) for v in s]; L, H = arr(self._sup(*s)[0]), arr(self._sup(*s)[1]); L, H = L.reshape((*L.shape, 1)), H.reshape((*H.shape, 1))
        p = lambda k: np.where((k >= L) & (k <= H), self._pmf(np.clip(k, L, H), *e) if e else self._pmf(k), 0.0); a, b = lo, hi; c = lo if math.isfinite(lo) else hi if math.isfinite(hi) else 0.0
        if not math.isfinite(hi):
            w = 64.0
            while w < most:
                b = c + w; t = p(np.arange(b - 8, b + 1))
                if float(t.max()) < tail and float(p(np.arange(c, b + 1)).sum(axis=-1).min()) > (0.5 if not math.isfinite(lo) else 1 - 1e-9): break
                w *= 2
            b = c + w
        if not math.isfinite(lo):
            w = 64.0
            while w < most and float(p(np.arange(c - w, c - w + 9)).max()) >= tail: w *= 2
            a = c - w
        k = np.arange(a, b + 1).astype('float64'); return k, p(k)
    def _cdf(self, x, *s): t, p = self._table(s); c = np.cumsum(p, axis=-1); i = np.clip(np.floor(x) - t[0], 0, t.shape[0] - 1).astype('int64'); c = np.broadcast_to(c, (*x.shape, t.shape[0])); return np.take_along_axis(c, i.reshape((*x.shape, 1)), -1).reshape(x.shape)
    def _sf(self, x, *s): t, p = self._table(s); c = np.cumsum(p[..., ::-1], axis=-1)[..., ::-1] - p; i = np.clip(np.floor(x) - t[0], 0, t.shape[0] - 1).astype('int64'); c = np.broadcast_to(c, (*x.shape, t.shape[0])); return np.take_along_axis(c, i.reshape((*x.shape, 1)), -1).reshape(x.shape)
    def _mom(self, k, *s): t, p = self._table(s); return (p * t ** k).sum(axis=-1)
    def _stat(self, *s): t, p = self._table(s); m = (p * t).sum(axis=-1); d = t - m.reshape((*m.shape, 1)); v = (p * d * d).sum(axis=-1); w = np.where(v > 0, v, 1.0); return m, v, (p * d ** 3).sum(axis=-1) / w ** 1.5, (p * d ** 4).sum(axis=-1) / (w * w) - 3
    def _entropy(self, *s): t, p = self._table(s); return -np.where(p > 0, p * np.log(np.where(p > 0, p, 1.0)), 0.0).sum(axis=-1)

    def _whole(self, x, s): lo, hi = (arr(v) for v in self._sup(*s)); return lo, hi, np.where(np.isfinite(lo), lo, np.where(np.isfinite(hi), hi, 0.0))
    def _pmf_all(self, x, s): lo, hi, z = self._whole(x, s); on = (x >= lo) & (x <= hi) & (x == np.floor(x)) & np.isfinite(x); return np.where(on, self._pmf(np.where(on, x, z), *s), 0.0)
    def _cdf_all(self, x, s): lo, hi, z = self._whole(x, s); on = (x >= lo) & (x < hi); return np.where(on, np.clip(self._cdf(np.floor(np.where(on, x, z)), *s), 0.0, 1.0), np.where(x >= hi, 1.0, 0.0))
    def _sf_all(self, x, s): lo, hi, z = self._whole(x, s); on = (x >= lo) & (x < hi); return np.where(on, np.clip(self._sf(np.floor(np.where(on, x, z)), *s), 0.0, 1.0), np.where(x >= hi, 0.0, 1.0))
    def _search(self, q, s, upper):
        """The first whole number with cdf >= q (or sf <= q)"""
        lo, hi = (np.broadcast_to(arr(v), q.shape) for v in self._sup(*s)); eps = 1e-14; ok = (lambda k: self._sf_all(k, s) <= q * (1 + eps)) if upper else (lambda k: self._cdf_all(k, s) >= q * (1 - eps)); st = np.ones(q.shape)
        a = np.where(np.isfinite(lo), lo - 1, np.minimum(0.0, np.where(np.isfinite(hi), hi, 0.0)) - 1); b = np.where(np.isfinite(hi), hi, np.maximum(0.0, np.where(np.isfinite(lo), lo, 0.0)) + 1)
        for _ in range(60):
            m1, m2 = ~np.isfinite(lo) & ok(a), ~np.isfinite(hi) & ~ok(b)
            if not bool((m1 | m2).any()): break
            st = st * 2; b = np.where(m1, a, b); a = np.where(m1, a - st, a); a = np.where(m2, b, a); b = np.where(m2, b + st, b)
        while bool((b - a > 1).any()): m = np.floor((a + b) / 2); g = ok(m); a, b = np.where(g, a, m), np.where(g, m, b)
        return b
    def _ppf_all(self, q, s): lo, hi = self._sup(*s); on = (q > 0) & (q < 1); r = self._search(np.where(on, q, 0.5), s, False); return np.where((q < 0) | (q > 1), nan, np.where(on, r, np.where(q == 0, lo - 1.0, hi)))
    def _isf_all(self, q, s): lo, hi = self._sup(*s); on = (q > 0) & (q < 1); r = self._search(np.where(on, q, 0.5), s, True); return np.where((q < 0) | (q > 1), nan, np.where(on, r, np.where(q == 1, lo - 1.0, hi)))

    def pmf(self, *a, **k): return self._call(lambda x, s, l, c: self._pmf_all(x - l, s), a, k)
    def logpmf(self, *a, **k):
        def f(x, s, l, c): x = x - l; lo, hi, z = self._whole(x, s); on = (x >= lo) & (x <= hi) & (x == np.floor(x)); return np.where(on, self._logpmf(np.where(on, x, z), *s), -inf)
        return self._call(f, a, k)
    def cdf(self, *a, **k): return self._call(lambda x, s, l, c: self._cdf_all(x - l, s), a, k)
    def sf(self, *a, **k): return self._call(lambda x, s, l, c: self._sf_all(x - l, s), a, k)
    def ppf(self, *a, **k): return self._call(lambda q, s, l, c: self._ppf_all(q, s) + l, a, k)
    def isf(self, *a, **k): return self._call(lambda q, s, l, c: self._isf_all(q, s) + l, a, k)
    def entropy(self, *a, **k): _, s, _, _ = self._parse(a, k); return out(np.asarray(self._entropy(*s)))
    def expect(self, func=None, args=(), loc=0, lb=None, ub=None, conditional=False, **kw):
        t, p = self._table([arr(v) for v in args]); t = t + loc; on = (t >= (-inf if lb is None else lb)) & (t <= (inf if ub is None else ub)); func = func or (lambda x: x)
        try: v = np.asarray(func(t)); assert v.shape == t.shape or v.ndim == 0
        except Exception: v = np.array([func(z) for z in t.tolist()])
        r = float((np.where(on, v * p, 0.0)).sum()); return r / float(np.where(on, p, 0.0).sum()) if conditional else r


class rv_sample(rv_discrete):
    def __init__(self, a=0, b=inf, name=None, badvalue=None, moment_tol=1e-8, values=None, inc=1, longname=None, shapes=None, seed=None):
        xk, pk = (arr(v).reshape(-1) for v in values)
        if xk.shape != pk.shape: raise ValueError('xk and pk must have the same shape')
        if bool((pk < 0).any()): raise ValueError('All elements of pk must be non-negative.')
        if abs(float(pk.sum()) - 1) > 1e-7: raise ValueError('The sum of provided pk is not 1.')
        i = np.argsort(xk); self.xk, self.pk = xk[i], pk[i]; self._c = np.cumsum(self.pk); self._r = np.concatenate([np.cumsum(self.pk[::-1])[::-1], np.zeros((1,))]); rv_discrete.__init__(self, float(self.xk[0]), float(self.xk[-1]), name, seed=seed)
    def _table(self, s, **k): return self.xk, self.pk
    def _pmf_all(self, x, s): i = np.clip(np.searchsorted(self.xk, x), 0, self.xk.size - 1); return np.where(self.xk[i] == x, self.pk[i], 0.0)
    def _logpmf(self, x, *s): return np.log(self._pmf_all(x, s))
    def _cdf_all(self, x, s): i = np.searchsorted(self.xk, x, side='right'); return np.concatenate([np.zeros((1,)), self._c])[i]
    def _sf_all(self, x, s): return self._r[np.searchsorted(self.xk, x, side='right')]
    def _ppf_all(self, q, s): return np.where((q < 0) | (q > 1), nan, self.xk[np.clip(np.searchsorted(self._c, q - 1e-15), 0, self.xk.size - 1)])
    def _isf_all(self, q, s): return self._ppf_all(1 - q, s)
    def rvs(self, *a, size=None, random_state=None, loc=0): g = rng_of(random_state or self.random_state); u = np.asarray(g.uniform(size=size)).astype('float64'); return out(self._ppf_all(u, ()) + loc)


class rv_histogram(rv_continuous):
    """The distribution of a histogram (counts, edges)"""
    def __init__(self, histogram, *a, density=None, **k):
        h, e = (arr(v) for v in histogram); w = e[1:] - e[:-1]; h = h if density is False or density is None and float(w.max() - w.min()) < 1e-12 * float(w.max()) else h * w if density else h; self._e, self._p = e, h / h.sum() / w; self._c = np.concatenate([np.zeros((1,)), np.cumsum(self._p * w)]); super().__init__(name='histogram', a=float(e[0]), b=float(e[-1]))
    def _bin(self, x): return np.clip(np.searchsorted(self._e, x, side='right') - 1, 0, self._p.size - 1)
    def _pdf(self, x): return self._p[self._bin(x)]
    def _logpdf(self, x): return np.log(self._pdf(x))
    def _cdf(self, x): i = self._bin(x); return self._c[i] + (x - self._e[i]) * self._p[i]
    def _ppf(self, q): return np.interp(q, self._c, self._e)
    def _mom(self, k): e = self._e; return ((e[1:] ** (k + 1) - e[:-1] ** (k + 1)) / (k + 1) * self._p).sum()
    def _entropy(self): w = self._e[1:] - self._e[:-1]; return -np.where(self._p > 0, self._p * np.log(np.where(self._p > 0, self._p, 1.0)), 0.0).__mul__(w).sum()
