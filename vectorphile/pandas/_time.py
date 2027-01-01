"""Points in time, spans and regular steps: Timestamp, Timedelta, the frequency names ('h', '15min', 'W', 'MS', ...), date_range, and grouping by time"""
from __future__ import annotations
import calendar as _cal
import datetime as _dt
import math as _m
import re as _re

_US = {'W': 604800_000_000, 'D': 86400_000_000, 'h': 3600_000_000, 'min': 60_000_000, 's': 1_000_000, 'ms': 1000, 'us': 1}
_UNITS = {**{n: 'W' for n in ('w', 'week', 'weeks')}, **{n: 'D' for n in ('d', 'day', 'days')}, **{n: 'h' for n in ('h', 'hr', 'hour', 'hours')},
          **{n: 'min' for n in ('min', 'm', 't', 'minute', 'minutes')}, **{n: 's' for n in ('s', 'sec', 'second', 'seconds')},
          **{n: 'ms' for n in ('ms', 'l', 'milli', 'millis', 'millisecond', 'milliseconds')}, **{n: 'us' for n in ('us', 'u', 'µs', 'micro', 'micros', 'microsecond', 'microseconds')}}
_ZERO = _dt.datetime(1970, 1, 1)
_ISO = _re.compile(r'(\d{4})[-/](\d{1,2})(?:[-/](\d{1,2}))?(?:[T ](\d{1,2}):(\d{2})(?::(\d{2})(?:[.,](\d{1,9}))?)?)?')
_DAYFIRST = _re.compile(r'(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})(?:[T ](\d{1,2}):(\d{2})(?::(\d{2})(?:[.,](\d{1,9}))?)?)?\s*([AaPp][Mm])?')
_MONTHS = {n.lower(): i for t in (_cal.month_name, _cal.month_abbr) for i, n in enumerate(t) if n}; _MONTHS['sept'] = 9


def _micro(t): return int((t + '000000')[:6]) if t else 0
def _afternoon(h, half): return h if not half else h % 12 + 12 * (half.lower() == 'pm')


def parse(text):
    """A datetime from the usual ways to write one; ValueError when there is no sense in it"""
    s = text.strip(); m = _ISO.fullmatch(s)
    if m: y, mo, d, h, mi, se, f = m.groups(); return _dt.datetime(int(y), int(mo), int(d or 1), int(h or 0), int(mi or 0), int(se or 0), _micro(f))
    m = _DAYFIRST.fullmatch(s)
    if m:                                                              # month first, as in pandas, unless there is no such month
        a, b, y, h, mi, se, f, half = m.groups(); a, b = int(a), int(b); a, b = (b, a) if a > 12 else (a, b)
        return _dt.datetime(int(y), a, b, _afternoon(int(h or 0), half), int(mi or 0), int(se or 0), _micro(f))
    if _re.fullmatch(r'\d{8}', s): return _dt.datetime(int(s[:4]), int(s[4:6]), int(s[6:]))
    if _re.fullmatch(r'\d{4}', s): return _dt.datetime(int(s), 1, 1)
    m = _re.fullmatch(r'(\d{4})[- ]?[Qq]([1-4])', s)
    if m: return _dt.datetime(int(m[1]), int(m[2]) * 3 - 2, 1)
    try: return _dt.datetime.fromisoformat(s.replace('Z', '+00:00'))
    except ValueError: pass
    clock = _re.search(r'(\d{1,2}):(\d{2})(?::(\d{2})(?:\.(\d+))?)?\s*([AaPp][Mm])?', s); rest = s[:clock.start()] + ' ' + s[clock.end():] if clock else s
    words = _re.findall(r'[A-Za-z]+|\d+', rest); month = [_MONTHS[w.lower()] for w in words if w.lower() in _MONTHS]; nums = [w for w in words if w.isdigit()]
    odd = [w for w in words if not w.isdigit() and w.lower() not in _MONTHS and w.lower() not in ('st', 'nd', 'rd', 'th', 'of', 'at', 't') and w.lower()[:3] not in ('mon', 'tue', 'wed', 'thu', 'fri', 'sat', 'sun')]
    year = [n for n in nums if len(n) == 4]; day = [n for n in nums if len(n) < 3]
    if len(month) != 1 or len(year) != 1 or len(day) > 1 or odd: raise ValueError(f'Unknown datetime string format, unable to parse: {text}')
    h = (_afternoon(int(clock[1]), clock[5]), int(clock[2]), int(clock[3] or 0), _micro(clock[4])) if clock else ()
    return _dt.datetime(int(year[0]), month[0], int(day[0]) if day else 1, *h)


# ── spans ────────────────────────────────────────────────────────────────────

def _span(text):
    s = text.strip(); m = _re.fullmatch(r'([+-])?\s*(?:(\d+)\s*(?:days?|d)?\s*,?\s*)?(\+\s*)?(\d+):(\d{2})(?::(\d{2})(?:\.(\d{1,9}))?)?', s, _re.I)
    if m:
        d, h, mi, se = (int(m[i] or 0) for i in (2, 4, 5, 6)); rest = (h * 3600 + mi * 60 + se) * 10 ** 6 + _micro(m[7]); d *= _US['D']
        if m[1] == '-' and m[3]: return rest - d                          # '-1 days +02:00:00', as such a span is printed
        return -d - rest if m[1] == '-' else d + rest
    neg = s.startswith('-'); parts = _re.findall(r'(\d+(?:\.\d+)?)\s*([A-Za-zµ]+)', s)
    if not parts or _re.sub(r'(\d+(?:\.\d+)?)\s*([A-Za-zµ]+)|[\s,+-]|and', '', s): raise ValueError(f'unit abbreviation w/o a number: {text!r}' if not parts else f'cannot read the time span {text!r}')
    return round(sum(float(n) * _unit(u) for n, u in parts)) * (-1 if neg else 1)


def _unit(u):
    if u == 'ns': return 0.001
    k = _UNITS.get(u.lower()) if u != 'M' else None
    if k is None: raise ValueError(f'invalid unit abbreviation: {u}')
    return _US[k]


class Timedelta(_dt.timedelta):
    """A span of time: Timedelta('1 day 2h'), Timedelta(3, 'h'), Timedelta(hours=3)"""

    def __new__(cls, value=None, unit=None, **kw):
        if value is None and not kw: raise ValueError('cannot construct a Timedelta without a value/unit or descriptive keywords')
        if kw:
            if value is not None and not isinstance(value, (int, float)): raise ValueError('give a value or keywords, not both')
            if value is not None: kw['days'] = value                      # datetime's own arithmetic calls it with days, seconds, microseconds
            us = _dt.timedelta(**{k: v for k, v in kw.items() if k != 'nanoseconds'}); return _dt.timedelta.__new__(cls, us.days, us.seconds, us.microseconds)
        if isinstance(value, _dt.timedelta): return _dt.timedelta.__new__(cls, value.days, value.seconds, value.microseconds)
        us = _span(value) if isinstance(value, str) and unit is None else round(float(value) * _unit(unit or 'ns')); return _dt.timedelta.__new__(cls, 0, 0, us)

    @property
    def value(self): return self._us() * 1000
    def _us(self): return (self.days * 86400 + self.seconds) * 10 ** 6 + self.microseconds
    @classmethod
    def _of(cls, d): return _dt.timedelta.__new__(cls, d.days, d.seconds, d.microseconds)
    def to_pytimedelta(self): return _dt.timedelta(self.days, self.seconds, self.microseconds)
    def __add__(self, o): r = _dt.timedelta.__add__(self, o); return r if r is NotImplemented else Timedelta._of(r)
    __radd__ = __add__
    def __sub__(self, o): r = _dt.timedelta.__sub__(self, o); return r if r is NotImplemented else Timedelta._of(r)
    def __rsub__(self, o): r = _dt.timedelta.__rsub__(self, o); return r if r is NotImplemented else Timedelta._of(r)
    def __mul__(self, o): r = _dt.timedelta.__mul__(self, o); return r if r is NotImplemented else Timedelta._of(r)
    __rmul__ = __mul__
    def __truediv__(self, o): r = _dt.timedelta.__truediv__(self, o); return Timedelta._of(r) if isinstance(r, _dt.timedelta) else r
    def __neg__(self): return Timedelta._of(_dt.timedelta.__neg__(self))
    def __abs__(self): return -self if self.days < 0 else self
    def isoformat(self): u = self._us(); d, r = divmod(u, _US['D']); h, r = divmod(r, _US['h']); m, r = divmod(r, _US['min']); return f'P{d}DT{h}H{m}M{r / 1e6:g}S'
    def __str__(self): r = _dt.timedelta(seconds=self.seconds, microseconds=self.microseconds); t = str(r); return f'{self.days} days {"0" if len(t.split(":")[0]) == 1 else ""}{t}' if self.days >= 0 else f'{self.days} days +{"0" if len(t.split(":")[0]) == 1 else ""}{t}'
    def __repr__(self): return f"Timedelta('{self}')"
    def __reduce__(self): return Timedelta._make, (self.days, self.seconds, self.microseconds)
    @staticmethod
    def _make(d, s, u): return _dt.timedelta.__new__(Timedelta, d, s, u)
    def _step(self, freq, how): n = _fixed(freq); return Timedelta._of(_dt.timedelta(microseconds=how(self._us(), n) * n))
    def floor(self, freq): return self._step(freq, lambda a, n: a // n)
    def ceil(self, freq): return self._step(freq, lambda a, n: -(-a // n))
    def round(self, freq): return self._step(freq, _nearest)


def _nearest(a, n): q, r = divmod(a, n); return q + (2 * r > n or 2 * r == n and q % 2)


# ── points ───────────────────────────────────────────────────────────────────

class _Point(type(_dt.datetime)):
    def __instancecheck__(cls, x): return isinstance(x, _dt.datetime)          # the plain datetimes in a Series are Timestamps too


class Timestamp(_dt.datetime, metaclass=_Point):
    """A point in time: Timestamp('2024-03-01 12:00'), Timestamp(2024, 3, 1), Timestamp(1.7e9, unit='s')"""

    def __new__(cls, value=None, month=None, day=None, *rest, unit=None, tz=None, **kw):
        if isinstance(value, bytes) or month is not None and value is not None and not isinstance(value, (str, _dt.date)):
            a = [value] + [v for v in (month, day) if v is not None] + list(rest); return _dt.datetime.__new__(cls, *a, **kw)      # as datetime itself, and when unpickled
        if value is None: return _dt.datetime.__new__(cls, kw.pop('year'), month, day, *rest, **kw)
        if isinstance(value, str): d = {'now': _dt.datetime.now, 'today': _dt.datetime.now}.get(value.strip().lower(), lambda: parse(value))()
        elif isinstance(value, _dt.datetime): d = value
        elif isinstance(value, _dt.date): d = _dt.datetime(value.year, value.month, value.day)
        elif value != value: from vectorphile.pandas._core import NaT; return NaT
        else: d = _ZERO + _dt.timedelta(microseconds=round(float(value) * _unit(unit)) if unit else int(value) // 1000)
        return Timestamp._of(d if tz is None or d.tzinfo else d.replace(tzinfo=_zone(tz)))

    @staticmethod
    def _of(d): return _dt.datetime.__new__(Timestamp, d.year, d.month, d.day, d.hour, d.minute, d.second, d.microsecond, d.tzinfo, fold=d.fold)

    def _us(self): return round((self.replace(tzinfo=None) - _ZERO) / _dt.timedelta(microseconds=1))
    value = property(lambda self: self._us() * 1000)
    quarter = property(lambda self: (self.month + 2) // 3); dayofweek = day_of_week = property(lambda self: self.weekday())
    dayofyear = day_of_year = property(lambda self: self.timetuple().tm_yday); week = weekofyear = property(lambda self: self.isocalendar()[1])
    days_in_month = daysinmonth = property(lambda self: _cal.monthrange(self.year, self.month)[1]); is_leap_year = property(lambda self: _cal.isleap(self.year))
    is_month_start = property(lambda self: self.day == 1); is_month_end = property(lambda self: self.day == self.days_in_month)
    is_quarter_start = property(lambda self: self.day == 1 and self.month % 3 == 1); is_quarter_end = property(lambda self: self.is_month_end and self.month % 3 == 0)
    is_year_start = property(lambda self: self.day == 1 and self.month == 1); is_year_end = property(lambda self: self.day == 31 and self.month == 12)
    def day_name(self): return _cal.day_name[self.weekday()]
    def month_name(self): return _cal.month_name[self.month]
    def to_pydatetime(self): return _dt.datetime(self.year, self.month, self.day, self.hour, self.minute, self.second, self.microsecond, self.tzinfo)
    def normalize(self): return self.replace(hour=0, minute=0, second=0, microsecond=0)
    def __sub__(self, o):
        if hasattr(o, 'apply_to'): return o.apply_to(self, -1)
        r = _dt.datetime.__sub__(self, o); return Timedelta._of(r) if type(r) is _dt.timedelta else r
    def __rsub__(self, o): r = _dt.datetime.__rsub__(self, o) if hasattr(_dt.datetime, '__rsub__') else NotImplemented; return Timedelta._of(r) if isinstance(r, _dt.timedelta) else r
    def __str__(self): return self.isoformat(' ')
    def __repr__(self): return f"Timestamp('{self}')"
    def _step(self, freq, how): n = _fixed(freq); return Timestamp._of(_ZERO + _dt.timedelta(microseconds=how(self._us(), n) * n)).replace(tzinfo=self.tzinfo)
    def floor(self, freq): return self._step(freq, lambda a, n: a // n)
    def ceil(self, freq): return self._step(freq, lambda a, n: -(-a // n))
    def round(self, freq): return self._step(freq, _nearest)


def _zone(tz):
    if not isinstance(tz, str): return tz
    if tz.upper() == 'UTC': return _dt.timezone.utc
    from zoneinfo import ZoneInfo
    return ZoneInfo(tz)


# ── regular steps ────────────────────────────────────────────────────────────

_DAYS = {d: i for i, d in enumerate(('MON', 'TUE', 'WED', 'THU', 'FRI', 'SAT', 'SUN'))}
_OLD = {'H': 'h', 'T': 'min', 'S': 's', 'L': 'ms', 'U': 'us', 'M': 'ME', 'Q': 'QE', 'A': 'YE', 'Y': 'YE', 'AS': 'YS', 'd': 'D', 'w': 'W'}
_YEARS = {'QE': 3, 'QS': 3, 'YE': 12, 'YS': 12, 'ME': 1, 'MS': 1}


class Freq:
    """A step in time: fixed ('15min'), weekly on a day, working days, or calendar months, quarters and years at their start or end"""

    def __init__(self, text):
        m = _re.fullmatch(r'\s*([+-]?\d*\.?\d*)\s*([A-Za-zµ]+)(?:-([A-Za-z]+))?\s*', text)
        if not m: raise ValueError(f'Invalid frequency: {text}')
        n, k, anchor = m.groups(); k = _OLD.get(k, k); self.n = n = float(n) if n not in ('', '+', '-') else -1.0 if n == '-' else 1.0; self.kind, self.anchor = k, (anchor or '').upper()
        self.us = None
        if k in _US and k != 'W': self.us = round(n * _US[k])
        elif k.lower() in _UNITS and k not in ('W', 'm') and k not in _YEARS: self.us = round(n * _US[_UNITS[k.lower()]])
        elif k == 'W': self.day = _DAYS.get(self.anchor or 'SUN')
        elif k in _YEARS:
            self.months = _YEARS[k]; mon = [a.upper() for a in _cal.month_abbr]
            self.last = (mon.index(self.anchor) if self.anchor in mon[1:] else None if self.anchor else 12) if k in ('QE', 'YE') else ((mon.index(self.anchor) - 2) % 12 + 1 if self.anchor in mon[1:] else None if self.anchor else 12) if k in ('QS', 'YS') else 12
        elif k != 'B': raise ValueError(f'Invalid frequency: {text}')
        if self.us is None and self.n != int(self.n) or self.us == 0 or self.n == 0 or getattr(self, 'day', 0) is None or getattr(self, 'last', 0) is None: raise ValueError(f'Invalid frequency: {text}')
        self.n = int(self.n) if self.us is None else self.n

    def on(self, d):
        """Whether d is a point of this step"""
        if self.us is not None: return True
        if self.kind == 'W': return d.weekday() == self.day
        if self.kind == 'B': return d.weekday() < 5
        return self._date(d, self._index(d)) == d

    # calendar steps: periods are numbered; _index gives the number of the period d lies in, _date its point (first or last day), with d's time of day
    def _index(self, d): return (d.year * 12 + d.month - 1 + (12 - self.last)) // self.months
    def _date(self, d, i):
        a = i * self.months - (12 - self.last)
        if self.kind[-1] == 'S': y, m = divmod(a, 12); return d.replace(year=y, month=m + 1, day=1)
        y, m = divmod(a + self.months - 1, 12); return d.replace(year=y, month=m + 1, day=_cal.monthrange(y, m + 1)[1])

    def forward(self, d):
        """d, or the next point of this step after it"""
        if self.on(d): return d
        if self.kind == 'W': return d + _dt.timedelta(days=(self.day - d.weekday()) % 7)
        if self.kind == 'B': return d + _dt.timedelta(days=7 - d.weekday())
        i = self._index(d); p = self._date(d, i); return p if p >= d else self._date(d, i + 1)

    def back(self, d):
        if self.on(d): return d
        if self.kind == 'W': return d - _dt.timedelta(days=(d.weekday() - self.day) % 7)
        if self.kind == 'B': return d - _dt.timedelta(days=d.weekday() - 4)
        i = self._index(d); p = self._date(d, i); return p if p <= d else self._date(d, i - 1)

    def shift(self, d, k):
        """k steps on from a point of this step"""
        if self.us is not None: return d + _dt.timedelta(microseconds=self.us * k)
        return self._units(d, k * self.n)
    def _units(self, d, k):
        if self.kind == 'W': return d + _dt.timedelta(days=7 * k)
        if self.kind == 'B': w, r = divmod(d.weekday() + k, 5); return d + _dt.timedelta(days=7 * w + r - d.weekday())
        return self._date(d, self._index(d) + k)


def as_freq(f):
    if isinstance(f, Freq): return f
    if isinstance(f, _dt.timedelta): q = Freq('D'); q.us = Timedelta(f)._us(); q.n = q.us / _US['D']; return q
    return Freq(f)
def _fixed(f):
    f = as_freq(f)
    if f.us is None: raise ValueError(f'{f.kind} is not a fixed frequency')
    return abs(f.us)


def _point(v): return v if v is None or type(v) is Timestamp else Timestamp(v)


def date_range(start=None, end=None, periods=None, freq=None, tz=None, normalize=False, name=None, inclusive='both'):
    """Regular points in time, given by any two or three of start, end, periods and freq"""
    from vectorphile.pandas._core import Index
    if freq is None and sum(v is not None for v in (start, end, periods)) < 3: freq = 'D'
    if sum(v is not None for v in (start, end, periods, freq)) != 3: raise ValueError('Of the four parameters: start, end, periods, and freq, exactly three must be specified')
    start, end = _point(start), _point(end)
    if normalize: start, end = (v and v.normalize() for v in (start, end))
    if tz is not None: start, end = (v and Timestamp(v, tz=tz) for v in (start, end))
    if freq is None:
        a = end - start; out = [Timestamp._of(start + a * (i / (periods - 1) if periods > 1 else 0)) for i in range(periods)]
    else:
        f = as_freq(freq)
        if f.us == 0: raise ValueError('the step must not be zero')
        up = f.us > 0 if f.us is not None else f.n > 0
        if f.us is not None:                                               # a fixed step: the number of points is known at once
            one = _dt.timedelta(microseconds=f.us); n = periods if periods is not None else max(0, (end - start) // one + 1)
            first = start if start is not None else end - one * (n - 1); out = [first + one * k for k in range(n)]
        elif start is not None:
            p = (f.forward if up else f.back)(start); out = []; k = 0
            while len(out) < periods if periods is not None else (p <= end if up else p >= end): out.append(p); k += 1; p = f.shift(out[0], k)
        else: p = (f.back if up else f.forward)(end); out = [f.shift(p, -k) for k in range(periods - 1, -1, -1)]
    if inclusive not in ('both', 'left', 'right', 'neither'): raise ValueError("Inclusive has to be either 'both', 'neither', 'left' or 'right'")
    if inclusive in ('right', 'neither') and out and out[0] == start: out = out[1:]
    if inclusive in ('left', 'neither') and out and out[-1] == end: out = out[:-1]
    return Index([p if type(p) is Timestamp else Timestamp._of(p) for p in out], name=name)


def bdate_range(start=None, end=None, periods=None, freq='B', **kw): return date_range(start, end, periods, freq, **kw)


def timedelta_range(start=None, end=None, periods=None, freq=None, name=None):
    from vectorphile.pandas._core import Index
    start, end = (None if v is None else Timedelta(v) for v in (start, end)); step = Timedelta._of(_dt.timedelta(microseconds=_fixed(freq))) if freq is not None else None
    if step is None and None not in (start, end, periods): step = (end - start) / max(1, periods - 1)
    elif step is None: step = Timedelta(1, 'D')
    if start is None: start = end - step * (periods - 1)
    if periods is None: periods = max(0, _m.floor((end - start) / step + 1e-12) + 1)
    return Index([start + step * i for i in range(periods)], name=name)


def to_timedelta(arg, unit=None, errors='raise'):
    from vectorphile.pandas._core import Index, Series, _isna_scalar

    def one(v):
        if _isna_scalar(v): return None
        try: return Timedelta(v, unit if not isinstance(v, str) else None)
        except (ValueError, TypeError):
            if errors == 'coerce': return None
            raise
    if isinstance(arg, Series): return arg._like([one(v) for v in arg.tolist()], 'O')
    if isinstance(arg, (list, tuple, Index)) or hasattr(arg, 'tolist'): return Index([one(v) for v in list(arg)])
    return one(arg)


def infer_freq(index):
    """The name of the step between points in time, or None when they are not regular"""
    v = [_point(x) for x in (index.tolist() if hasattr(index, 'tolist') else index)]
    if len(v) < 3: raise ValueError('Need at least 3 dates to infer frequency')
    gaps = {(b - a) for a, b in zip(v, v[1:])}
    if len(gaps) == 1:
        us = Timedelta(gaps.pop())._us()
        if us <= 0: return None
        if us % _US['W'] == 0: n = us // _US['W']; return (str(n) if n > 1 else '') + 'W-' + _cal.day_abbr[v[0].weekday()].upper()
        k = next(k for k in ('D', 'h', 'min', 's', 'ms', 'us') if us % _US[k] == 0); n = us // _US[k]; return (str(n) if n > 1 else '') + k
    if all(x.time() == v[0].time() for x in v):
        months = {(b.year - a.year) * 12 + b.month - a.month for a, b in zip(v, v[1:])}; end = {x.day == x.days_in_month for x in v} == {True}
        if len(months) == 1 and min(months) > 0 and (end or {x.day for x in v} == {1}):
            n, k, name = months.pop(), 'E' if end else 'S', _cal.month_abbr[v[0].month].upper(); few = lambda n: str(n) if n > 1 else ''
            if n % 12 == 0: return f'{few(n // 12)}Y{k}-{name}'
            if n % 3 == 0: return f'{few(n // 3)}Q{k}-{_cal.month_abbr[(v[0].month - 1) % 3 + (10 if end else 1)].upper()}'
            return f'{few(n)}M{k}'
    f = Freq('B'); return 'B' if all(f.on(x) for x in v) and all(f.shift(a, 1) == b for a, b in zip(v, v[1:])) else None


# ── groups in time ───────────────────────────────────────────────────────────

class Resampler:
    """What series.resample('D') and frame.resample('D') return: the rows of every stretch of time, also of the empty ones"""

    def __init__(self, obj, rule, closed=None, label=None, on=None, origin='start_day', offset=None, whole=True):
        self.obj, f = obj, as_freq(rule); self.freq = f; right = f.kind in ('ME', 'QE', 'YE', 'W'); closed, label = closed or ('right' if right else 'left'), label or ('right' if right else 'left')
        when = obj[on] if on is not None else obj.index; self.on = on; t = [v if v is not None and v == v else None for v in when.tolist()]
        if any(v is not None and not isinstance(v, _dt.date) for v in t) or not any(v is not None for v in t): raise TypeError('resample needs points in time as the index, or a column of them given with on=')
        t = [None if v is None else _point(v) for v in t]; known = [v for v in t if v is not None]; lo, hi = min(known), max(known)
        if f.us is not None:
            if f.us < 0: raise ValueError('the step must be positive')
            day = lo.normalize() if origin == 'start_day' else lo if origin == 'start' else Timestamp(0) if origin == 'epoch' else _point(origin)
            if offset is not None: day = day + Timedelta(offset)
            step = _dt.timedelta(microseconds=f.us); num = lambda v: (v - day) // step if closed == 'left' else -((day - v) // step) - 1
            a, b = num(lo), num(hi); self.labels = [day + step * (i + (label == 'right')) for i in range(a, b + 1)]; self.of = [None if v is None else num(v) - a for v in t]
        else:                                                                                                   # whole days: the edges are the points of the step
            low = f.back(lo.normalize()) if whole else f.forward(lo)
            if closed == 'right': low = f._units(low, -abs(f.n) + (low != lo.normalize()))
            edges = [low]
            while edges[-1] <= hi: edges.append(f.shift(edges[-1], 1))
            from bisect import bisect_left, bisect_right
            if closed == 'left': self.of = [None if v is None else bisect_right(edges, v) - 1 for v in t]
            else: end = f.kind in ('ME', 'QE', 'YE', 'W'); self.of = [None if v is None else bisect_left(edges, v.normalize() if end else v) - 1 for v in t]      # the last day of a month belongs to it as a whole
            n = max(v for v in self.of if v is not None) + 1
            self.labels = [edges[i + (label == 'right')] for i in range(n)] if whole else edges[:-1]
        self.labels = [Timestamp._of(v) for v in self.labels]; rows = [[] for _ in self.labels]
        for i, g in enumerate(self.of):
            if g is not None and g >= 0: rows[g].append(i)
        self.rows = rows

    def __iter__(self): return ((l, self.obj.iloc[r]) for l, r in zip(self.labels, self.rows))
    def __len__(self): return len(self.rows)
    @property
    def groups(self): return {l: r for l, r in zip(self.labels, self.rows)}
    def __getitem__(self, key): r = object.__new__(Resampler); r.__dict__.update(self.__dict__); r.obj = self.obj[key]; r.on = None; return r
    def __getattr__(self, name):
        if name[0] != '_' and 'obj' in self.__dict__ and hasattr(self.obj, 'columns') and name in self.obj.columns: return self[name]
        raise AttributeError(name)

    def _index(self):
        from vectorphile.pandas._core import Index
        return Index(self.labels, name=self.on if self.on is not None else getattr(self.obj.index, 'name', None))

    def _each(self, how, empty=float('nan'), numeric=True):
        from vectorphile.pandas._core import Series
        from vectorphile.pandas._frame import DataFrame
        ix = self._index()
        def one(s): s = s.reset_index(drop=True); return Series([how(s.iloc[r]) if r else empty for r in self.rows], index=ix, name=s.name)
        if isinstance(self.obj, Series): return one(self.obj)
        cols = [c for c in self.obj.columns if c != self.on and (not numeric or self.obj[c].dtype.kind in 'fiub')]; return DataFrame({c: one(self.obj[c]) for c in cols}, index=ix)

    def sum(self): return self._each(lambda s: s.sum(), 0)
    def mean(self): return self._each(lambda s: s.mean())
    def median(self): return self._each(lambda s: s.median())
    def min(self): return self._each(lambda s: s.min(), numeric=False)
    def max(self): return self._each(lambda s: s.max(), numeric=False)
    def std(self, ddof=1): return self._each(lambda s: s.std(ddof=ddof))
    def var(self, ddof=1): return self._each(lambda s: s.var(ddof=ddof))
    def prod(self): return self._each(lambda s: s.prod(), 1)
    def quantile(self, q=0.5): return self._each(lambda s: s.quantile(q))
    def count(self): return self._each(lambda s: s.count(), 0, False)
    def nunique(self): return self._each(lambda s: s.nunique(), 0, False)
    def first(self): return self._each(lambda s: (s.dropna().tolist() or [float('nan')])[0], numeric=False)
    def last(self): return self._each(lambda s: (s.dropna().tolist() or [float('nan')])[-1], numeric=False)
    def size(self):
        from vectorphile.pandas._core import Series
        return Series([len(r) for r in self.rows], index=self._index())

    def ohlc(self):
        from vectorphile.pandas._frame import DataFrame
        return DataFrame({'open': self.first(), 'high': self.max(), 'low': self.min(), 'close': self.last()}, index=self._index())

    def apply(self, how, *a, **k):
        from vectorphile.pandas._frame import DataFrame
        if isinstance(how, str): return getattr(self, how)(*a, **k)
        if isinstance(how, dict): return DataFrame({c: self[c].apply(h) for c, h in how.items()}, index=self._index())
        if isinstance(how, (list, tuple)): return DataFrame({h if isinstance(h, str) else h.__name__: self.apply(h) for h in how}, index=self._index())
        return self._each(lambda s: how(s, *a, **k), numeric=False)
    agg = aggregate = apply

    def asfreq(self, fill_value=None):
        """The rows that lie exactly on the points of the step"""
        at = {}
        for i, v in enumerate((self.obj[self.on] if self.on is not None else self.obj.index).tolist()): at.setdefault(_point(v), i)
        return _taken(self.obj, [at.get(l) for l in self.labels], self._index(), fill_value)

    def _filled(self, back):
        t = [_point(v) for v in self.obj.index.tolist()]; pos, j = [], (len(t) - 1 if back else 0)
        if back:
            for l in reversed(self.labels):
                while j >= 0 and t[j] >= l: j -= 1
                pos.append(j + 1 if j + 1 < len(t) else None)
            pos.reverse()
        else:
            for l in self.labels:
                while j < len(t) and t[j] <= l: j += 1
                pos.append(j - 1 if j else None)
        return _taken(self.obj, pos, self._index(), None)
    def ffill(self): return self._filled(False)
    def bfill(self): return self._filled(True)
    def interpolate(self, method='linear'):
        """The points of the step, filled in from all rows, also from those between the points"""
        t = [_point(v) for v in self.obj.index.tolist()]; at = {v: i for i, v in enumerate(t)}; every = sorted(set(t) | set(self.labels)); from vectorphile.pandas._core import Index
        full = _taken(self.obj, [at.get(v) for v in every], Index(every), None).interpolate(method); where = {v: i for i, v in enumerate(every)}; return _taken(full, [where[l] for l in self.labels], self._index(), None)


def _taken(obj, pos, index, fill):
    from vectorphile.pandas._core import Series
    from vectorphile.pandas._frame import DataFrame
    fill = float('nan') if fill is None else fill
    def one(s): v = s.tolist(); return Series([fill if p is None else v[p] for p in pos], index=index, name=s.name)
    return one(obj) if isinstance(obj, Series) else DataFrame({c: one(obj[c]) for c in obj.columns}, index=index)
