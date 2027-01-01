"""Moving, growing and fading windows: series.rolling(7).mean(), .expanding(), .ewm(span=12), and filling gaps with interpolate()"""
from __future__ import annotations
import math as _m

import vectorphile.numpy as np
from vectorphile._core import _vp_sci as _S

_NAN = float('nan')


def _values(s): x = np.ascontiguousarray(np.asarray(s.astype('float64').to_numpy(), dtype='float64')); return x if np.isfinite(x).all() else np.where(np.isinf(x), _NAN, x)      # an infinite number counts as missing, as in pandas
def _over(obj, f):
    """f over the numbers of a Series, or of each number column of a DataFrame"""
    from vectorphile.pandas._core import Series
    from vectorphile.pandas._frame import DataFrame
    if isinstance(obj, Series): return Series(f(_values(obj)), index=obj.index, name=obj.name)
    return DataFrame({c: Series(f(_values(obj[c])), index=obj.index, name=c) for c in obj.columns if obj[c].dtype.kind in 'fiub'}, index=obj.index)


class Rolling:
    """Windows given by a number of rows, or by a span of time ('7D') over an index of points in time"""

    def __init__(self, obj, window, min_periods=None, center=False, closed=None, on=None, step=None):
        self.obj = obj; n = len(obj); self.span = isinstance(window, str) or hasattr(window, 'total_seconds')
        if closed not in (None, 'left', 'right', 'both', 'neither'): raise ValueError("closed must be 'right', 'left', 'both' or 'neither'")
        if self.span:
            from vectorphile.pandas._time import _fixed, _point
            us = _fixed(window); t = [_point(v)._us() for v in (obj[on] if on is not None else obj.index).tolist()]
            if any(b < a for a, b in zip(t, t[1:])): raise ValueError('index must be monotonic')
            closed = closed or 'right'; lo, hi, a, b = [], [], 0, 0; back, ahead = (us / 2, us / 2) if center else (us, 0)
            for v in t:
                first, last = v - back, v + ahead
                while a < n and (t[a] < first or t[a] == first and closed in ('right', 'neither')): a += 1
                while b < n and (t[b] < last or t[b] == last and closed in ('right', 'both')): b += 1
                lo.append(min(a, b)); hi.append(b)
            self.lo, self.hi = np.asarray(lo, dtype='int64'), np.asarray(hi, dtype='int64'); self.need = 1 if min_periods is None else min_periods
        else:
            if not isinstance(window, int) or window < 0: raise ValueError('window must be an integer 0 or greater')
            shift = (window - 1) // 2 if center else 0; e = np.arange(n) + 1 + shift; s = e - window
            if closed in ('left', 'both'): s = s - 1
            if closed in ('left', 'neither'): e = e - 1
            self.lo, self.hi = np.ascontiguousarray(np.clip(s, 0, n)).astype('int64'), np.ascontiguousarray(np.clip(e, 0, n)).astype('int64'); self.need = window if min_periods is None else min_periods
            if self.need > window: raise ValueError(f'min_periods {self.need} must be <= window {window}')
        if on is not None: self.obj = obj.drop(columns=[on])

    def __getitem__(self, key): r = object.__new__(type(self)); r.__dict__.update(self.__dict__); r.obj = self.obj[key]; return r
    def __getattr__(self, name):
        if name[0] != '_' and 'obj' in self.__dict__ and hasattr(self.obj, 'columns') and name in self.obj.columns: return self[name]
        raise AttributeError(name)

    def _run(self, op, x, y=None, need=None, arg=1.0, kind=0):
        out = np.empty(len(x)); _S.windows(op, len(x), self.lo, self.hi, x, x if y is None else y, out, float(self.need if need is None else need), float(arg), kind); return out
    def _each(self, op, arg=1.0, kind=0, need=None): return _over(self.obj, lambda x: self._run(op, x, arg=arg, kind=kind, need=need))

    def count(self): return _over(self.obj, lambda x: np.where(self.hi - self.lo >= self.need, self._run(0, x), _NAN))
    def sum(self): return self._each(1)
    def mean(self): return self._each(2)
    def var(self, ddof=1): return self._each(3, ddof)
    def std(self, ddof=1): return _over(self.obj, lambda x: np.sqrt(self._run(3, x, arg=ddof)))
    def sem(self, ddof=1): return _over(self.obj, lambda x: np.sqrt(self._run(3, x, arg=ddof) / np.maximum(self._run(0, x), 1)))
    def skew(self): return self._each(4)
    def kurt(self): return self._each(5)
    def min(self): return self._each(6)
    def max(self): return self._each(7)
    def median(self): return self.quantile(0.5)
    def quantile(self, q, interpolation='linear'):
        kinds = ('linear', 'lower', 'higher', 'midpoint', 'nearest')
        if not 0 <= q <= 1: raise ValueError(f'quantile value {q} not in [0, 1]')
        if interpolation not in kinds: raise ValueError(f"Interpolation '{interpolation}' is not supported")
        return self._each(10, q, kinds.index(interpolation))
    def rank(self, method='average', ascending=True, pct=False):
        """The place of each row among the numbers of its window"""
        kinds = ('average', 'min', 'max')
        if method not in kinds: raise ValueError(f"Method '{method}' is not supported")
        return _over(self.obj, lambda x: self._run(11, x if ascending else -x, arg=float(pct), kind=kinds.index(method)))
    def nunique(self): return self._each(12)

    def _end(self, x, last):
        ok = ~np.isnan(x); n = len(x); i = np.arange(n)
        if last: at = np.concatenate([np.full(1, -1), np.maximum.accumulate(np.where(ok, i, -1))])[self.hi]
        else: at = np.concatenate([np.minimum.accumulate(np.where(ok, i, n)[::-1])[::-1], np.full(1, n)])[self.lo]
        return np.where(self._run(0, x) >= max(self.need, 1), np.concatenate([x, np.zeros(1)])[at], _NAN)
    def first(self): return _over(self.obj, lambda x: self._end(x, False))
    def last(self): return _over(self.obj, lambda x: self._end(x, True))

    def apply(self, func, raw=False, args=(), kwargs=None):
        from vectorphile.pandas._core import Series
        kw = kwargs or {}

        def f(x):
            n = self._run(0, x).tolist()
            return np.asarray([float(func(x[a:b] if raw else Series(x[a:b]), *args, **kw)) if c >= self.need and b > a else _NAN for a, b, c in zip(self.lo.tolist(), self.hi.tolist(), n)], dtype='float64')
        return _over(self.obj, f)

    def agg(self, how):
        from vectorphile.pandas._frame import DataFrame
        if isinstance(how, str): return getattr(self, how)()
        if isinstance(how, dict): return DataFrame({c: self[c].agg(h) for c, h in how.items()}, index=self.obj.index)
        if isinstance(how, (list, tuple)): return DataFrame({h if isinstance(h, str) else h.__name__: self.agg(h) for h in how}, index=self.obj.index)
        return self.apply(how)
    aggregate = agg

    def _pair(self, op, other, ddof):
        """With another Series; between columns of the same name of two DataFrames; or, for one DataFrame, between all its columns, in a dict"""
        from vectorphile.pandas._core import Series
        from vectorphile.pandas._frame import DataFrame
        me = self.obj; other = me if other is None else other
        if isinstance(me, Series) and isinstance(other, Series): return Series(self._run(op, _values(me), _values(other), arg=ddof), index=me.index, name=me.name if me.name == other.name else None)
        if isinstance(me, Series): return DataFrame({c: self._run(op, _values(me), _values(other[c]), arg=ddof) for c in other.columns}, index=me.index)
        if isinstance(other, Series): return DataFrame({c: self._run(op, _values(me[c]), _values(other), arg=ddof) for c in me.columns}, index=me.index)
        if other is me: return {(a, b): Series(self._run(op, _values(me[a]), _values(me[b]), arg=ddof), index=me.index) for a in me.columns for b in me.columns}
        return DataFrame({c: self._run(op, _values(me[c]), _values(other[c]), arg=ddof) for c in me.columns if c in other.columns}, index=me.index)
    def corr(self, other=None): return self._pair(9, other, 1)
    def cov(self, other=None, ddof=1): return self._pair(8, other, ddof)


class Expanding(Rolling):
    """Windows from the first row to each row"""

    def __init__(self, obj, min_periods=1): self.obj, self.need, self.span = obj, min_periods, False; n = len(obj); self.lo, self.hi = np.zeros(n, dtype='int64'), (np.arange(n) + 1).astype('int64')


class EWM:
    """Windows in which older rows count less and less"""

    def __init__(self, obj, com=None, span=None, halflife=None, alpha=None, min_periods=0, adjust=True, ignore_na=False):
        given = [v for v in (com, span, halflife, alpha) if v is not None]
        if len(given) != 1: raise ValueError('comass, span, halflife, and alpha are mutually exclusive' if given else 'Must pass one of comass, span, halflife, or alpha')
        if com is not None and com < 0: raise ValueError('comass must satisfy: comass >= 0')
        if span is not None and span < 1: raise ValueError('span must satisfy: span >= 1')
        if halflife is not None and halflife <= 0: raise ValueError('halflife must satisfy: halflife > 0')
        if alpha is not None and not 0 < alpha <= 1: raise ValueError('alpha must satisfy: 0 < alpha <= 1')
        self.obj, self.need, self.adjust, self.skip = obj, max(int(min_periods or 0), 1), adjust, ignore_na
        self.a = alpha if alpha is not None else 1 / (1 + com) if com is not None else 2 / (span + 1) if span is not None else 1 - _m.exp(-_m.log(2) / halflife)

    def __getitem__(self, key): r = object.__new__(EWM); r.__dict__.update(self.__dict__); r.obj = self.obj[key]; return r

    def _run(self, op, x, y=None, bias=False):
        out = np.empty(len(x)); _S.fading(op, len(x), x, x if y is None else y, out, float(self.a), int(self.adjust), int(self.skip), float(self.need), int(bias)); return out
    def mean(self): return _over(self.obj, lambda x: self._run(0, x))
    def sum(self):
        if not self.adjust: raise NotImplementedError('sum is not implemented with adjust=False')
        return _over(self.obj, lambda x: self._run(1, x))
    def var(self, bias=False): return _over(self.obj, lambda x: self._run(2, x, bias=bias))
    def std(self, bias=False): return _over(self.obj, lambda x: np.sqrt(self._run(2, x, bias=bias)))
    def _two(self, other): return _values(self.obj), _values(self.obj if other is None else other)
    def cov(self, other=None, bias=False):
        from vectorphile.pandas._core import Series
        return Series(self._run(2, *self._two(other), bias=bias), index=self.obj.index)
    def corr(self, other=None):
        from vectorphile.pandas._core import Series
        x, y = self._two(other); gone = np.isnan(x) | np.isnan(y); x, y = np.where(gone, _NAN, x), np.where(gone, _NAN, y); s = np.sqrt(self._run(2, x, bias=True) * self._run(2, y, bias=True))
        return Series(np.where(s > 0, self._run(2, x, y, True) / np.where(s > 0, s, 1.0), _NAN), index=self.obj.index)
    def agg(self, how):
        from vectorphile.pandas._frame import DataFrame
        return getattr(self, how)() if isinstance(how, str) else DataFrame({h: getattr(self, h)() for h in how}, index=self.obj.index)
    aggregate = agg


def interpolate(s, method='linear', limit=None, limit_direction=None, limit_area=None):
    """The gaps of a Series filled from the numbers around them"""
    from vectorphile.pandas._core import Series
    x = _values(s); ok = ~np.isnan(x); n = len(x)
    if ok.all() or not ok.any(): return s.copy()
    if method in ('pad', 'ffill'): return s.ffill()
    if method in ('bfill', 'backfill'): return s.bfill()
    if method in ('time', 'index', 'values') and method != 'linear':
        t = s.index.tolist()
        if method == 'time' or hasattr(t[0], 'year'):
            from vectorphile.pandas._time import _point
            t = [_point(v)._us() for v in t]
        t = np.asarray([float(v) for v in t])
    else: t = np.arange(n).astype('float64')
    if method in ('linear', 'time', 'index', 'values'): y = np.interp(t, t[ok], x[ok])
    elif method in ('nearest', 'zero', 'slinear', 'quadratic', 'cubic', 'spline', 'polynomial', 'pchip', 'akima', 'cubicspline'):
        from vectorphile import interpolate as I
        g, h = t[ok], x[ok]
        if method == 'pchip': y = np.asarray(I.PchipInterpolator(g, h)(t))
        elif method == 'akima': y = np.asarray(I.Akima1DInterpolator(g, h)(t))
        elif method == 'cubicspline': y = np.asarray(I.CubicSpline(g, h)(t))
        else: inside = (t >= g[0]) & (t <= g[-1]); y = np.full(n, _NAN); y[inside] = np.asarray(I.interp1d(g, h, kind={'spline': 'cubic', 'polynomial': 'cubic'}.get(method, method))(t[inside]))
    else: raise ValueError(f'method {method!r} is not one of the known ways to fill gaps')
    d = limit_direction or 'forward'
    if d not in ('forward', 'backward', 'both'): raise ValueError(f"Invalid limit_direction: expecting one of ['forward', 'backward', 'both'], got '{d}'.")
    if limit is not None and limit < 1: raise ValueError('Limit must be greater than 0')
    i = np.arange(n); last = np.maximum.accumulate(np.where(ok, i, -10 ** 9)); nxt = np.minimum.accumulate(np.where(ok, i, 10 ** 9)[::-1])[::-1]; far = limit if limit is not None else 10 ** 8
    fwd, bwd = i - last <= far, nxt - i <= far; keep = fwd if d == 'forward' else bwd if d == 'backward' else fwd | bwd; inner = (last >= 0) & (nxt < 10 ** 9)
    if limit_area == 'inside': keep = keep & inner
    elif limit_area == 'outside': keep = keep & ~inner
    return Series(np.where(ok, x, np.where(keep, y, _NAN)), index=s.index, name=s.name)
