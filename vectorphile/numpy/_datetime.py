"""NumPy's dates and durations: datetime64, timedelta64, arrays of them, and the business-day functions.

A date is a count of units (years, months, weeks, days, hours ... attoseconds) since 1970-01-01, a duration a count of
units; NaT ("not a time") is the smallest 64-bit integer, as in NumPy. Arrays keep their counts in a native int64 array.
"""
import datetime as _pydt
import re as _re
import sys as _sys

_np = _sys.modules[__package__]

_UNITS = ('Y', 'M', 'W', 'D', 'h', 'm', 's', 'ms', 'us', 'ns', 'ps', 'fs', 'as')
_ORDER = {u: i for i, u in enumerate(_UNITS)}
_LIN = {'W': 604800 * 10 ** 18, 'D': 86400 * 10 ** 18, 'h': 3600 * 10 ** 18, 'm': 60 * 10 ** 18, 's': 10 ** 18, 'ms': 10 ** 15,
        'us': 10 ** 12, 'ns': 10 ** 9, 'ps': 10 ** 6, 'fs': 10 ** 3, 'as': 1}
_WORD = {'Y': 'years', 'M': 'months', 'W': 'weeks', 'D': 'days', 'h': 'hours', 'm': 'minutes', 's': 'seconds', 'ms': 'milliseconds',
         'us': 'microseconds', 'ns': 'nanoseconds', 'ps': 'picoseconds', 'fs': 'femtoseconds', 'as': 'attoseconds'}
NAT = -2 ** 63
_ISO = _re.compile(r'^([+-]?\d{4,})(?:-(\d{2})(?:-(\d{2})(?:[T ](\d{2})(?::(\d{2})(?::(\d{2})(?:[.,](\d+))?)?)?(Z|[+-]\d{2}(?::?\d{2})?)?)?)?)?$')
_SPEC = _re.compile(r'^[<>=|]?(datetime64|timedelta64|M8|m8)(?:\[(\d*)([A-Za-zμ]+)\])?$')


def _days_from_civil(y, m, d):
    y -= m <= 2
    era = y // 400
    yoe = y - era * 400
    doy = (153 * (m + (-3 if m > 2 else 9)) + 2) // 5 + d - 1
    return era * 146097 + yoe * 365 + yoe // 4 - yoe // 100 + doy - 719468


def _civil_from_days(z):
    z += 719468
    era = z // 146097
    doe = z - era * 146097
    yoe = (doe - doe // 1460 + doe // 36524 - doe // 146096) // 365
    doy = doe - (365 * yoe + yoe // 4 - yoe // 100)
    mp = (5 * doy + 2) // 153
    d = doy - (153 * mp + 2) // 5 + 1
    m = mp + (3 if mp < 10 else -9)
    return yoe + era * 400 + (m <= 2), m, d


def _conv_dt(v, src, dst):
    """A date counted in src units, counted in dst units (rounding down to the start of the coarser unit)."""
    if v == NAT or src == dst or not src or not dst:
        return v
    if src in ('Y', 'M'):
        if dst in ('Y', 'M'):
            return v * 12 if src == 'Y' else v // 12
        months = v * 12 if src == 'Y' else v
        return _conv_dt(_days_from_civil(1970 + months // 12, months % 12 + 1, 1), 'D', dst)
    if dst in ('Y', 'M'):
        y, m, _ = _civil_from_days(v * _LIN[src] // _LIN['D'])
        return y - 1970 if dst == 'Y' else (y - 1970) * 12 + m - 1
    return v * _LIN[src] // _LIN[dst]


def _conv_td(v, src, dst):
    """A duration in src units as dst units; years and months become days at the average Gregorian length, as NumPy's astype does."""
    if v == NAT or src == dst or not src or not dst:
        return v
    a, b = src in ('Y', 'M'), dst in ('Y', 'M')
    if a and b:
        return v * 12 if src == 'Y' else v // 12
    if a:
        return v * (146097 * _LIN['D']) // ((400 if src == 'Y' else 4800) * _LIN[dst])
    if b:
        return v * _LIN[src] * (400 if dst == 'Y' else 4800) // (146097 * _LIN['D'])
    return v * _LIN[src] // _LIN[dst]


def _finer(u1, u2, kind='M'):
    if not u1:
        return u2
    if not u2:
        return u1
    if kind == 'm' and (u1 in ('Y', 'M')) != (u2 in ('Y', 'M')):
        raise TypeError(f'Cannot get a common metadata divisor for Numpy datetime metadata [{u1}] and [{u2}] because they have '
                        'incompatible nonlinear base time units.')
    return u1 if _ORDER[u1] >= _ORDER[u2] else u2


def _parse_spec(spec):
    """(kind, unit) for a datetime64/timedelta64 dtype spec, else None."""
    if isinstance(spec, TimeDtype):
        return spec._kind, spec.unit
    if spec is datetime64:
        return 'M', ''
    if spec is timedelta64:
        return 'm', ''
    if isinstance(spec, str):
        m = _SPEC.match(spec)
        if m:
            unit = m.group(3) or ''
            unit = 'us' if unit == 'μs' else unit
            if unit and unit not in _ORDER:
                raise TypeError(f'Invalid datetime unit "{unit}" in metadata')
            if m.group(2) not in (None, '', '1'):
                raise TypeError('datetime units with a multiple (such as [5m]) are not supported')
            return ('M' if m.group(1) in ('datetime64', 'M8') else 'm'), unit
    return None


def _parse_iso(s):
    """(count, unit) for an ISO 8601 date string."""
    t = s.strip()
    if t.lower() in ('nat', ''):
        return NAT, ''
    if t == 'today':
        return (_pydt.date.today() - _pydt.date(1970, 1, 1)).days, 'D'
    if t == 'now':
        return int(_pydt.datetime.now(_pydt.timezone.utc).timestamp()), 's'
    m = _ISO.match(t)
    if not m:
        raise ValueError(f'Error parsing datetime string "{s}" at position 0')
    y, mo, d, h, mi, sec, frac, tz = m.groups()
    year = int(y)
    if mo is None:
        return year - 1970, 'Y'
    month = int(mo)
    if not 1 <= month <= 12:
        raise ValueError(f'Month out of range in datetime string "{s}"')
    if d is None:
        return (year - 1970) * 12 + month - 1, 'M'
    day = int(d)
    leap = year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)
    if not 1 <= day <= (31, 29 if leap else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)[month - 1]:
        raise ValueError(f'Day out of range in datetime string "{s}"')
    days = _days_from_civil(year, month, day)
    if h is None:
        return days, 'D'
    off = 0
    if tz and tz != 'Z':
        sign = -1 if tz[0] == '-' else 1
        digits = tz[1:].replace(':', '')
        off = sign * (int(digits[:2]) * 60 + int(digits[2:] or 0))
    if int(h) > 23 or int(mi or 0) > 59 or int(sec or 0) > 59:
        raise ValueError(f'Time out of range in datetime string "{s}"')
    minutes = days * 1440 + int(h) * 60 + int(mi or 0) - off
    if mi is None and not off:
        return days * 24 + int(h), 'h'
    if sec is None:
        return minutes, 'm'
    secs = minutes * 60 + int(sec)
    if frac is None:
        return secs, 's'
    n = len(frac)
    unit = 'ms' if n <= 3 else 'us' if n <= 6 else 'ns' if n <= 9 else 'ps' if n <= 12 else 'fs' if n <= 15 else 'as'
    p = {'ms': 3, 'us': 6, 'ns': 9, 'ps': 12, 'fs': 15, 'as': 18}[unit]
    return secs * 10 ** p + int(frac[:p].ljust(p, '0')), unit


def _fmt_dt(v, unit):
    if v == NAT:
        return 'NaT'
    if unit == 'Y':
        return f'{1970 + v:04d}'
    if unit == 'M':
        return f'{1970 + v // 12:04d}-{v % 12 + 1:02d}'
    if not unit:
        return str(v)
    days = v * _LIN[unit] // _LIN['D']
    y, m, d = _civil_from_days(days)
    out = f'{y:04d}-{m:02d}-{d:02d}'
    if unit in ('W', 'D'):
        return out
    rem = v * _LIN[unit] - days * _LIN['D']
    secs, sub = divmod(rem, 10 ** 18)
    out += f'T{secs // 3600:02d}'
    if unit == 'h':
        return out
    out += f':{secs % 3600 // 60:02d}'
    if unit == 'm':
        return out
    out += f':{secs % 60:02d}'
    if unit == 's':
        return out
    p = {'ms': 3, 'us': 6, 'ns': 9, 'ps': 12, 'fs': 15, 'as': 18}[unit]
    return out + '.' + f'{sub:018d}'[:p]


def _py_dt(v, unit):
    """What NumPy's .item() gives for a date."""
    if v == NAT:
        return None
    if unit in ('Y', 'M', 'W', 'D'):
        days = _conv_dt(v, unit, 'D')
        if not -719162 <= days <= 2932896:
            return v
        return _pydt.date(1970, 1, 1) + _pydt.timedelta(days=days)
    if unit in ('h', 'm', 's', 'ms', 'us'):
        us = _conv_dt(v, unit, 'us')
        if not -62135596800000000 <= us <= 253402300799999999:
            return v
        return _pydt.datetime(1970, 1, 1) + _pydt.timedelta(microseconds=us)
    return v


def _py_td(v, unit):
    if v == NAT:
        return None
    if unit in ('W', 'D', 'h', 'm', 's', 'ms', 'us'):
        us = _conv_td(v, unit, 'us')
        return _pydt.timedelta(microseconds=us) if abs(us) < 86399999999999999999 else v
    return v


class TimeDtype(_np.dtype):
    """The dtype of dates ('datetime64[D]') and durations ('timedelta64[s]')."""
    __slots__ = ('_kind', 'unit')

    def __init__(self, spec='datetime64', align=False, copy=False):
        ku = _parse_spec(spec)
        self._kind, self.unit = ku
        self.name = ('datetime64' if self._kind == 'M' else 'timedelta64') + (f'[{self.unit}]' if self.unit else '')

    kind = property(lambda self: self._kind)
    itemsize = property(lambda self: 8)
    type = property(lambda self: datetime64 if self._kind == 'M' else timedelta64)
    char = property(lambda self: self._kind)
    str = property(lambda self: ('<M8' if self._kind == 'M' else '<m8') + (f'[{self.unit}]' if self.unit else ''))
    names = None

    def __eq__(self, other):
        try:
            ku = _parse_spec(other)
        except TypeError:
            return False
        return ku is not None and ku == (self._kind, self.unit)

    def __ne__(self, other): return not self == other
    def __hash__(self): return hash(self.name)
    def __repr__(self): return f"dtype('{self.str}')"


def _coerce(x, kind=None, unit=None):
    """(count, unit, kind) of one scalar-like value: a datetime64/timedelta64, a Python date or timedelta, text, or an int."""
    if isinstance(x, (datetime64, timedelta64)):
        return x._v, x._u, x._kind
    if isinstance(x, _pydt.datetime):
        if x.tzinfo is not None:
            x = x.astimezone(_pydt.timezone.utc).replace(tzinfo=None)
        d = x - _pydt.datetime(1970, 1, 1)
        return (d.days * 86400 + d.seconds) * 10 ** 6 + d.microseconds, 'us', 'M'
    if isinstance(x, _pydt.date):
        return (x - _pydt.date(1970, 1, 1)).days, 'D', 'M'
    if isinstance(x, _pydt.timedelta):
        return (x.days * 86400 + x.seconds) * 10 ** 6 + x.microseconds, 'us', 'm'
    if x is None:
        return NAT, '', kind or 'M'
    if isinstance(x, str):
        if kind == 'm':
            if x.strip().lower() in ('nat', ''):
                return NAT, '', 'm'
            return int(x), unit or '', 'm'
        v, u = _parse_iso(x)
        return v, u, 'M'
    if isinstance(x, float) and x != x:
        return NAT, '', kind or 'm'
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        return int(x), unit or '', kind or 'm'
    raise TypeError(f'Could not convert object to NumPy {"datetime" if kind != "m" else "timedelta"}')


class _TimeScalar:
    __slots__ = ('_v', '_u')
    __array_priority__ = 2000
    _kind = 'M'
    ndim, shape, size = 0, (), 1

    @property
    def dtype(self): return TimeDtype(('datetime64' if self._kind == 'M' else 'timedelta64') + (f'[{self._u}]' if self._u else ''))

    def _arr(self): return TimeArray(_np.array([self._v], dtype='int64').reshape(()), self._u, self._kind)
    def astype(self, dt): return self._arr().astype(dt)[()] if _parse_spec(dt) else self._arr().astype(dt).item()
    def item(self): return (_py_dt if self._kind == 'M' else _py_td)(self._v, self._u)
    tolist = item
    def view(self, dt): return self._v
    def __int__(self): return self._v
    def __index__(self): return self._v
    def __hash__(self):
        if self._v == NAT or not self._u:
            return hash((self._kind, self._v))
        if self._kind == 'M':
            return hash(('M', _conv_dt(self._v, self._u, 'as')))
        months = self._u in ('Y', 'M')
        return hash(('m', months, _conv_td(self._v, self._u, 'M' if months else 'as')))
    def __bool__(self): return self._v != 0
    def __reduce__(self):
        return (type(self), ('NaT',) if self._v == NAT and not self._u else (self._v, self._u or None))

    def _cmp(self, other, op):
        try:
            v, u, k = _coerce(other, self._kind, self._u)
        except (TypeError, ValueError):
            return NotImplemented
        if isinstance(other, TimeArray) or hasattr(other, 'shape') and getattr(other, 'shape', ()) != ():
            return NotImplemented
        if k != self._kind:
            return op == 'ne' if op in ('eq', 'ne') else NotImplemented
        if self._v == NAT or v == NAT:
            return op == 'ne'
        t = _finer(self._u, u, 'M')
        conv = _conv_dt if self._kind == 'M' else _conv_td
        a, b = conv(self._v, self._u, t), conv(v, u, t)
        return {'eq': a == b, 'ne': a != b, 'lt': a < b, 'le': a <= b, 'gt': a > b, 'ge': a >= b}[op]

    def __eq__(self, o): return self._cmp(o, 'eq')
    def __ne__(self, o): return self._cmp(o, 'ne')
    def __lt__(self, o): return self._cmp(o, 'lt')
    def __le__(self, o): return self._cmp(o, 'le')
    def __gt__(self, o): return self._cmp(o, 'gt')
    def __ge__(self, o): return self._cmp(o, 'ge')

    def _op(self, other, name, reverse=False):
        if isinstance(other, TimeArray) or (hasattr(other, 'shape') and other.shape != ()):
            return NotImplemented if isinstance(other, TimeArray) else getattr(self._arr(), name)(other)
        a = self._arr()
        if not isinstance(other, _TimeScalar):
            try:
                v, u, k = _coerce(other, 'm', '')
            except (TypeError, ValueError):
                return NotImplemented
            if isinstance(other, (int, float)) and not isinstance(other, bool) and name not in ('__add__', '__radd__', '__sub__', '__rsub__'):
                r = getattr(a, name)(other)
                return r[()] if isinstance(r, TimeArray) else (r.item() if hasattr(r, 'item') else r)
            other = (datetime64 if k == 'M' else timedelta64)(v, u) if u or k == 'M' else timedelta64(v)
        r = getattr(a, name)(other._arr())
        if r is NotImplemented:
            return r
        return r[()] if isinstance(r, TimeArray) else (r.item() if hasattr(r, 'item') else r)

    def __add__(self, o): return self._op(o, '__add__')
    def __radd__(self, o): return self._op(o, '__radd__')
    def __sub__(self, o): return self._op(o, '__sub__')
    def __rsub__(self, o): return self._op(o, '__rsub__')
    def __mul__(self, o): return self._op(o, '__mul__')
    def __rmul__(self, o): return self._op(o, '__rmul__')
    def __truediv__(self, o): return self._op(o, '__truediv__')
    def __floordiv__(self, o): return self._op(o, '__floordiv__')
    def __mod__(self, o): return self._op(o, '__mod__')
    def __neg__(self): return (-self._arr())[()]
    def __pos__(self): return self
    def __abs__(self): return abs(self._arr())[()]


class datetime64(_TimeScalar):
    """np.datetime64: one moment, from an ISO 8601 string, a Python date or datetime, or a count with a unit."""
    __slots__ = ()
    _kind = 'M'

    def __init__(self, value=None, unit=None):
        if isinstance(unit, (tuple, list)):
            unit = unit[0]
        if unit is not None and unit not in _ORDER and unit != '':
            raise TypeError(f'Invalid datetime unit "{unit}" in metadata')
        if isinstance(value, TimeArray) and value.shape == ():
            value = value[()]
        if isinstance(value, (int,)) and not isinstance(value, bool):
            if not unit:
                raise ValueError('Converting an integer to a NumPy datetime requires a specified unit')
            self._v, self._u = int(value), unit
            return
        v, u, k = _coerce(value, 'M')
        if k != 'M':
            raise TypeError('Could not convert object to NumPy datetime')
        self._v, self._u = (_conv_dt(v, u, unit), unit) if unit else (v, u)

    def __str__(self): return _fmt_dt(self._v, self._u)
    def __repr__(self):
        if self._v == NAT and not self._u:
            return "np.datetime64('NaT','generic')"
        return f"np.datetime64('{_fmt_dt(self._v, self._u)}')"


class timedelta64(_TimeScalar):
    """np.timedelta64: a duration, a count of one unit."""
    __slots__ = ()
    _kind = 'm'

    def __init__(self, value=0, unit=None):
        if isinstance(unit, (tuple, list)):
            unit = unit[0]
        if unit is not None and unit not in _ORDER and unit != '':
            raise TypeError(f'Invalid datetime unit "{unit}" in metadata')
        if isinstance(value, TimeArray) and value.shape == ():
            value = value[()]
        v, u, k = _coerce(value, 'm', unit)
        if k != 'm':
            raise ValueError('Could not convert object to NumPy timedelta')
        self._v, self._u = (_conv_td(v, u, unit), unit) if unit else (v, u)

    def __str__(self):
        return 'NaT' if self._v == NAT else f'{self._v} {_WORD[self._u]}' if self._u else f'{self._v} generic time units'

    def __repr__(self):
        return ("np.timedelta64('NaT'" if self._v == NAT else f'np.timedelta64({self._v}') + (f",'{self._u}')" if self._u else ')')


def _ints(values):
    return _np.array(values, dtype='int64') if not hasattr(values, 'dtype') else values


class TimeArray:
    """An array of dates (kind 'M') or durations (kind 'm') in one unit: NumPy's datetime64[...] and timedelta64[...] arrays."""
    __array_priority__ = 2000

    def __init__(self, i, unit, kind):
        self._i, self.unit, self.kind = i, unit, kind

    # ---- description
    dtype = property(lambda self: TimeDtype(('datetime64' if self.kind == 'M' else 'timedelta64') + (f'[{self.unit}]' if self.unit else '')))
    shape = property(lambda self: tuple(self._i.shape))
    ndim = property(lambda self: self._i.ndim)
    size = property(lambda self: self._i.size)
    T = property(lambda self: self._new(self._i.T))
    nbytes = property(lambda self: 8 * self._i.size)
    itemsize = 8

    def _new(self, i, unit=None, kind=None): return TimeArray(i, self.unit if unit is None else unit, kind or self.kind)
    def _scalar(self, v): return (datetime64 if self.kind == 'M' else timedelta64).__new__(datetime64 if self.kind == 'M' else timedelta64)._set(v, self.unit)
    def __len__(self): return len(self._i)
    def __iter__(self): return (self[k] for k in range(len(self)))
    def __bool__(self):
        if self.size != 1:
            raise ValueError('The truth value of an array with more than one element is ambiguous. Use a.any() or a.all()')
        return bool(self._i.reshape(-1)[0])

    def __repr__(self):
        body = _np.array2string(self.astype(str), separator=', ') if self.ndim else repr(str(self[()]))
        return f"array({body}, dtype='{self.dtype.name}')"

    def __str__(self): return _np.array2string(self.astype(str)) if self.ndim else str(self[()])

    # ---- elements
    def __getitem__(self, key):
        if isinstance(key, TimeArray):
            raise IndexError('arrays used as indices must be of integer (or boolean) type')
        r = self._i[key]
        return self._new(r) if hasattr(r, 'shape') and tuple(r.shape) != () else self._scalar(int(r))

    def __setitem__(self, key, value):
        self._i[key] = self._aligned(value)

    def _aligned(self, value):
        """value as counts in this array's unit."""
        if isinstance(value, TimeArray):
            if value.kind != self.kind:
                raise TypeError('cannot mix dates and durations here')
            return value._to(self.unit)._i
        if isinstance(value, (list, tuple)) or (hasattr(value, 'shape') and getattr(value, 'shape', ()) != ()):
            return as_time(value, self.kind, self.unit)._i
        v, u, k = _coerce(value, self.kind, self.unit)
        return (_conv_dt if self.kind == 'M' else _conv_td)(v, u, self.unit)

    def _to(self, unit):
        if unit == self.unit or not unit or not self.unit:
            return self._new(self._i, unit or self.unit)
        i, src = self._i, self.unit
        slow = src in ('Y', 'M') or unit in ('Y', 'M')
        if slow:
            conv = _conv_dt if self.kind == 'M' else _conv_td
            out = _np.array([conv(v, src, unit) for v in i.reshape(-1).tolist()], dtype='int64').reshape(i.shape)
            return self._new(out, unit)
        a, b = _LIN[src], _LIN[unit]
        out = i * (a // b) if a >= b else i // (b // a)
        return self._new(_np.where(i == NAT, NAT, out), unit)

    def astype(self, dt, copy=True):
        ku = _parse_spec(dt)
        if ku:
            kind, unit = ku
            if kind != self.kind:
                if self.kind == 'm' and kind == 'M':
                    raise TypeError("Cannot cast array data from dtype('<m8') to dtype('<M8')")
                raise TypeError("Cannot cast array data from dtype('<M8') to dtype('<m8')")
            return self._to(unit).copy() if copy else self._to(unit)
        name = _np._dtype_name(dt)
        if name == 'str':
            vals = [_fmt_dt(v, self.unit) if self.kind == 'M' else str(v) if v != NAT else 'NaT' for v in self._i.reshape(-1).tolist()]
            return _np.ObjectArray(vals, self.shape, 'U')
        if name == 'object':
            return _np.ObjectArray(self._items(), self.shape, 'O')
        if name == 'bool':
            return self._i != 0
        return self._i.astype(name)

    def view(self, dt=None):
        ku = _parse_spec(dt) if dt is not None else None
        if ku:
            return TimeArray(self._i, ku[1], ku[0])
        return self._i if _np._dtype_name(dt) == 'int64' else self._i.astype(_np._dtype_name(dt))

    def _items(self):
        f = _py_dt if self.kind == 'M' else _py_td
        return [f(v, self.unit) for v in self._i.reshape(-1).tolist()]

    def tolist(self):
        if not self.ndim:
            return self._items()[0]
        return _np.ObjectArray(self._items(), self.shape, 'O').tolist()

    def item(self, *args):
        return self.reshape(-1)[args[0] if args else 0].item() if self.ndim or args else self._items()[0]

    # ---- shape
    def copy(self, order='C'): return self._new(self._i.copy())
    def reshape(self, *shape, **kw): return self._new(self._i.reshape(*shape))
    def ravel(self, order='C'): return self._new(self._i.reshape(-1))
    def flatten(self, order='C'): return self._new(self._i.reshape(-1).copy())
    def squeeze(self, axis=None): return self._new(_np.squeeze(self._i, axis))
    def transpose(self, *axes): return self._new(self._i.transpose(*axes))
    def repeat(self, n, axis=None): return self._new(_np.repeat(self._i, n, axis))
    def take(self, idx, axis=None): return self._new(_np.take(self._i, idx, axis=axis))
    def fill(self, value): self._i[...] = self._aligned(value)
    def __copy__(self): return self.copy()
    def __deepcopy__(self, memo): return self.copy()

    # ---- order and reductions (NaT sorts last and wins min/max, as in NumPy)
    def _key(self): return _np.where(self._i == NAT, 2 ** 63 - 1, self._i)
    def _unkey(self, k): return _np.where(k == 2 ** 63 - 1, NAT, k)
    def argsort(self, axis=-1, kind=None, order=None): return _np.argsort(self._key(), axis=axis, kind='stable')

    def sort(self, axis=-1, kind=None, order=None):
        self._i[...] = self._unkey(_np.sort(self._key(), axis=axis))

    def _reduce(self, fn, axis, keepdims=False):
        has = self._i == NAT
        r = fn(self._i if fn is _np.max else self._key(), axis=axis, keepdims=keepdims) if self._i.size else None
        if r is None:
            raise ValueError('zero-size array to reduction operation which has no identity')
        anyn = has.any(axis=axis, keepdims=keepdims)
        if hasattr(r, 'shape') and r.shape != ():
            return self._new(_np.where(anyn, NAT, r))
        return self._scalar(NAT if bool(anyn) else int(r))

    def min(self, axis=None, out=None, keepdims=False): return self._reduce(_np.min, axis, keepdims)
    def max(self, axis=None, out=None, keepdims=False): return self._reduce(_np.max, axis, keepdims)
    def argmin(self, axis=None): return _np.argmin(_np.where(self._i == NAT, NAT, self._i), axis=axis)
    def argmax(self, axis=None): return _np.argmax(_np.where(self._i == NAT, 2 ** 63 - 1, self._i), axis=axis)
    def ptp(self, axis=None): return self.max(axis) - self.min(axis)
    def any(self, axis=None): return (self._i != 0).any(axis=axis)
    def all(self, axis=None): return (self._i != 0).all(axis=axis)

    def _td_only(self, what):
        if self.kind != 'm':
            raise TypeError(f"ufunc {what} cannot use operands with types dtype('<M8[{self.unit}]') and dtype('<M8[{self.unit}]')")

    def sum(self, axis=None, keepdims=False):
        self._td_only('add')
        r = _np.where(self._i == NAT, 0, self._i).sum(axis=axis, keepdims=keepdims)
        bad = (self._i == NAT).any(axis=axis, keepdims=keepdims)
        return self._new(_np.where(bad, NAT, r)) if hasattr(r, 'shape') and r.shape != () else self._scalar(NAT if bool(bad) else int(r))

    def cumsum(self, axis=None):
        self._td_only('add')
        return self._new(_np.cumsum(self._i, axis=axis))

    def mean(self, axis=None, keepdims=False):
        if self.kind == 'M':
            base = self._i.reshape(-1)[0] if self.size else 0
            d = (self - self._scalar(int(base))).mean(axis=axis, keepdims=keepdims)
            return self._scalar(int(base)) + d
        s = self.sum(axis=axis, keepdims=keepdims)
        n = self.size if axis is None else self.shape[axis]
        return s / n

    def searchsorted(self, v, side='left', sorter=None):
        return _np.searchsorted(self._i, self._aligned(v), side=side)

    # ---- arithmetic
    def _other(self, o):
        """o as a TimeArray (or None when it is a plain number / integer array)."""
        if isinstance(o, TimeArray):
            return o
        if isinstance(o, _TimeScalar):
            return o._arr()
        if isinstance(o, (_pydt.date, _pydt.timedelta, str)):
            v, u, k = _coerce(o)
            return TimeArray(_np.array([v], dtype='int64').reshape(()), u, k)
        if isinstance(o, (list, tuple)) and o and isinstance(o[0], (_TimeScalar, _pydt.date, _pydt.timedelta)):
            return as_time(o)
        if isinstance(o, _np.ObjectArray):
            return as_time(o, 'M' if o._kind == 'U' else None)
        return None

    def _pair(self, o, kind):
        u = _finer(self.unit, o.unit, kind)
        a, b = self._to(u)._i, o._to(u)._i
        return a, b, u, (a == NAT) | (b == NAT)

    def _wrap(self, r, nat, unit, kind): return TimeArray(_np.where(nat, NAT, r), unit, kind)

    def __add__(self, o):
        t = self._other(o)
        if t is None:
            n = _np.asarray(o)
            if n.dtype.kind not in 'iub':
                raise TypeError('only integers and durations can be added to dates')
            return self._wrap(self._i + n.astype('int64'), self._i == NAT, self.unit, self.kind)
        if self.kind == 'M' and t.kind == 'M':
            raise TypeError("ufunc add cannot use operands with types dtype('<M8') and dtype('<M8')")
        if self.kind == 'm' and t.kind == 'M':
            return t.__add__(self)
        if self.kind == 'M':
            if t.unit in ('Y', 'M') and self.unit not in ('Y', 'M', ''):
                _finer(self.unit, t.unit, 'm')
            u = _finer(self.unit, t.unit, 'M')
            a, b = self._to(u)._i, t._to(u)._i
            return self._wrap(a + b, (a == NAT) | (b == NAT), u, 'M')
        a, b, u, nat = self._pair(t, 'm')
        return self._wrap(a + b, nat, u, 'm')

    __radd__ = __add__

    def __sub__(self, o):
        t = self._other(o)
        if t is None:
            n = _np.asarray(o)
            if n.dtype.kind not in 'iub':
                raise TypeError('only integers and durations can be subtracted from dates')
            return self._wrap(self._i - n.astype('int64'), self._i == NAT, self.unit, self.kind)
        if self.kind == 'm' and t.kind == 'M':
            raise TypeError("ufunc subtract cannot use operands with types dtype('<m8') and dtype('<M8')")
        if self.kind == 'M' and t.kind == 'M':
            a, b, u, nat = self._pair(t, 'M')
            return self._wrap(a - b, nat, u, 'm')
        if self.kind == 'M':
            if t.unit in ('Y', 'M') and self.unit not in ('Y', 'M', ''):
                _finer(self.unit, t.unit, 'm')
            u = _finer(self.unit, t.unit, 'M')
            a, b = self._to(u)._i, t._to(u)._i
            return self._wrap(a - b, (a == NAT) | (b == NAT), u, 'M')
        a, b, u, nat = self._pair(t, 'm')
        return self._wrap(a - b, nat, u, 'm')

    def __rsub__(self, o):
        t = self._other(o)
        if t is None:
            raise TypeError('a date cannot be subtracted from a number')
        return t.__sub__(self)

    def __neg__(self):
        self._td_only('negative')
        return self._wrap(-self._i, self._i == NAT, self.unit, 'm')

    def __pos__(self): return self
    def __abs__(self):
        self._td_only('absolute')
        return self._wrap(abs(self._i), self._i == NAT, self.unit, 'm')

    def _scale(self, o, div):
        self._td_only('multiply')
        n = _np.asarray(o)
        if n.dtype.kind in 'iub' and not div:
            return self._wrap(self._i * n.astype('int64'), self._i == NAT, self.unit, 'm')
        f = n.astype('float64')
        r = self._i.astype('float64') / f if div else self._i.astype('float64') * f
        bad = (self._i == NAT) | _np.isnan(r) | _np.isinf(r)
        return self._wrap(_np.trunc(_np.where(bad, 0.0, r)).astype('int64'), bad, self.unit, 'm')

    def __mul__(self, o):
        if self._other(o) is not None:
            raise TypeError("ufunc multiply cannot use operands with types dtype('<m8') and dtype('<m8')")
        return self._scale(o, False)

    __rmul__ = __mul__

    def __truediv__(self, o):
        t = self._other(o)
        if t is None:
            return self._scale(o, True)
        if self.kind != 'm' or t.kind != 'm':
            raise TypeError('only durations can be divided')
        a, b, u, nat = self._pair(t, 'm')
        return _np.where(nat, _np.nan, a.astype('float64') / _np.where(nat, 1, b).astype('float64'))

    def __floordiv__(self, o):
        t = self._other(o)
        if t is None:
            self._td_only('floor_divide')
            n = _np.asarray(o)
            if n.dtype.kind in 'iub':                    # NumPy divides a duration by an integer rounding toward zero, also for //
                d = n.astype('int64')
                q = abs(self._i) // _np.where(d == 0, 1, abs(d))
                q = _np.where((self._i < 0) != (d < 0), -q, q)
                return self._wrap(q, (self._i == NAT) | (d == 0), self.unit, 'm')
            r = _np.floor(self._i.astype('float64') / n.astype('float64'))
            return self._wrap(r.astype('int64'), self._i == NAT, self.unit, 'm')
        a, b, u, nat = self._pair(t, 'm')
        return _np.where(nat | (b == 0), 0, a // _np.where(nat | (b == 0), 1, b))

    def __mod__(self, o):
        t = self._other(o)
        if t is None or self.kind != 'm' or t.kind != 'm':
            raise TypeError('remainder needs two durations')
        a, b, u, nat = self._pair(t, 'm')
        zero = b == 0
        return self._wrap(a % _np.where(nat | zero, 1, b), nat | zero, u, 'm')

    def _cmp(self, o, op):
        t = self._other(o)
        if t is None or t.kind != self.kind:
            if op in ('eq', 'ne'):
                return _np.full(self.shape, op == 'ne', dtype=bool)
            raise TypeError('dates and durations cannot be ordered against this value')
        a, b, u, nat = self._pair(t, 'M')
        r = {'eq': a == b, 'ne': a != b, 'lt': a < b, 'le': a <= b, 'gt': a > b, 'ge': a >= b}[op]
        return (r | nat) if op == 'ne' else (r & ~nat)

    def __eq__(self, o): return self._cmp(o, 'eq')
    def __ne__(self, o): return self._cmp(o, 'ne')
    def __lt__(self, o): return self._cmp(o, 'lt')
    def __le__(self, o): return self._cmp(o, 'le')
    def __gt__(self, o): return self._cmp(o, 'gt')
    def __ge__(self, o): return self._cmp(o, 'ge')
    __hash__ = None


def _set(self, v, u):
    self._v, self._u = v, u
    return self


_TimeScalar._set = _set


def as_time(obj, kind=None, unit=None):
    """A TimeArray from a TimeArray, scalars, text, Python dates, or (with a unit) integers."""
    if isinstance(obj, TimeArray):
        if kind and kind != obj.kind:
            raise TypeError('cannot turn dates into durations or back')
        return obj._to(unit) if unit else obj
    if isinstance(obj, _TimeScalar):
        a = obj._arr()
        return a._to(unit) if unit else a
    if hasattr(obj, 'dtype') and not isinstance(obj, _np.ObjectArray):
        if obj.dtype.kind not in 'iub':
            if obj.dtype.kind == 'f' and kind:
                i = _np.where(_np.isnan(obj), 0.0, obj).astype('int64')
                return TimeArray(_np.where(_np.isnan(obj), NAT, i), unit or '', kind)
            raise TypeError('only integers become dates or durations')
        return TimeArray(obj.astype('int64'), unit or '', kind or 'M')
    if isinstance(obj, _np.ObjectArray):
        shape, flat = tuple(obj.shape), obj.reshape(-1).tolist()
    elif isinstance(obj, (list, tuple)):
        shape = _np._shape_of(obj)
        flat = _np._flat(obj, len(shape)) if shape else []
        if shape and flat and isinstance(flat[0], (list, tuple)):
            raise ValueError('setting an array element with a sequence')
    else:
        shape, flat = (), [obj]
    trip = [_coerce(v, kind, unit) for v in flat]
    kinds = {k for v, u, k in trip if v != NAT} or {kind or 'M'}
    if len(kinds) > 1 or (kind and kinds != {kind}):
        raise TypeError('cannot mix dates and durations in one array')
    k = kinds.pop()
    target = unit
    if not target:
        target = ''
        for v, u, _ in trip:
            target = _finer(target, u, k)
    conv = _conv_dt if k == 'M' else _conv_td
    vals = [conv(v, u, target) if u else v for v, u, _ in trip]
    return TimeArray(_np.array(vals, dtype='int64').reshape(shape) if vals else _np.zeros(shape, 'int64'), target, k)


def is_time_dtype(spec):
    if isinstance(spec, TimeDtype) or spec is datetime64 or spec is timedelta64:
        return True
    return isinstance(spec, str) and _SPEC.match(spec) is not None


def make(obj, spec):
    """np.array(obj, dtype=spec) for a datetime64 / timedelta64 dtype."""
    kind, unit = _parse_spec(spec)
    return as_time(obj, kind, unit or None)


def filled(shape, spec, value=None):
    kind, unit = _parse_spec(spec)
    out = TimeArray(_np.zeros(shape, 'int64'), unit, kind)
    if value is not None:
        out.fill(value)
    return out


def arange(start, stop=None, step=None, dtype=None):
    if stop is None:
        raise ValueError('arange requires both a start and a stop for NumPy datetime data types')
    kind, unit = _parse_spec(dtype) if dtype is not None else ('M', '')
    a = as_time(start, None, None) if not isinstance(start, int) else None
    b = as_time(stop, None, None) if not isinstance(stop, int) else None
    if not unit:
        unit = _finer(a.unit if a is not None else '', b.unit if b is not None else '', 'M')
        if step is not None and isinstance(step, _TimeScalar):
            unit = _finer(unit, step._u, 'M')
    lo = int(a._to(unit)._i) if a is not None else int(start)
    hi = int(b._to(unit)._i) if b is not None and (a is None or b.kind == a.kind) else (lo + int(b._to(unit)._i) if b is not None else int(stop))
    st = 1 if step is None else (int(as_time(step, 'm')._to(unit)._i) if isinstance(step, (_TimeScalar, _pydt.timedelta)) else int(step))
    return TimeArray(_np.arange(lo, hi, st, dtype='int64'), unit, a.kind if a is not None else kind)


def isnat(x):
    if isinstance(x, _TimeScalar):
        return x._v == NAT
    if isinstance(x, TimeArray):
        return x._i == NAT
    raise TypeError('ufunc isnat is only defined for np.datetime64 and np.timedelta64.')


def datetime_data(dtype):
    kind, unit = _parse_spec(dtype) or _parse_spec(getattr(dtype, 'dtype', dtype))
    return (unit or 'generic', 1)


def datetime_as_string(arr, unit=None, timezone='naive', casting='same_kind'):
    a = as_time(arr, 'M')
    if unit not in (None, 'auto'):
        a = a._to(unit)
    out = a.astype(str)
    if timezone == 'UTC':
        out = _np.ObjectArray([v + 'Z' if 'T' in v else v for v in out.reshape(-1).tolist()], out.shape, 'U')
    return out if a.ndim else out.reshape(-1).tolist()[0]


# ----------------------------------------------------------------------------- business days

_DAYNAMES = ('Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun')


def _weekmask(wm):
    if isinstance(wm, str):
        if len(wm) == 7 and set(wm) <= {'0', '1'}:
            mask = [c == '1' for c in wm]
        else:
            names = wm.replace(',', ' ').split()
            if len(names) == 1 and len(names[0]) % 3 == 0:
                names = [names[0][i:i + 3] for i in range(0, len(names[0]), 3)]
            if any(n not in _DAYNAMES for n in names):
                raise ValueError(f'Invalid business day weekmask string "{wm}"')
            mask = [d in names for d in _DAYNAMES]
    else:
        mask = [bool(v) for v in (wm.tolist() if hasattr(wm, 'tolist') else wm)]
        if len(mask) != 7:
            raise ValueError('A business day weekmask array must have length 7')
    if not any(mask):
        raise ValueError('Cannot construct a numpy.busdaycal with a weekmask of all zeros')
    return mask


def _day_list(x):
    a = as_time(x, 'M') if not isinstance(x, TimeArray) else x
    return a._to('D')._i.reshape(-1).tolist(), a.shape


class busdaycalendar:
    """np.busdaycalendar: which weekdays are working days, and which dates are holidays."""

    def __init__(self, weekmask='1111100', holidays=None):
        self._mask = _weekmask(weekmask)
        days = _day_list(holidays)[0] if holidays is not None and len(holidays) else []
        self._hol = sorted({d for d in days if d != NAT and self._mask[(d + 3) % 7]})
        self._set = set(self._hol)

    weekmask = property(lambda self: _np.array(self._mask, dtype=bool))
    holidays = property(lambda self: TimeArray(_np.array(self._hol, dtype='int64') if self._hol else _np.zeros((0,), 'int64'), 'D', 'M'))

    def _ok(self, d): return self._mask[(d + 3) % 7] and d not in self._set

    def _count(self, b, e):
        """Working days in [b, e)."""
        import bisect
        per_week = sum(self._mask)
        weeks, rest = divmod(e - b, 7)
        n = weeks * per_week + sum(1 for d in range(b + weeks * 7, b + weeks * 7 + rest) if self._mask[(d + 3) % 7])
        return n - (bisect.bisect_left(self._hol, e) - bisect.bisect_left(self._hol, b))


def _cal(weekmask, holidays, busdaycal):
    if busdaycal is not None:
        if weekmask != '1111100' or holidays is not None:
            raise ValueError('Cannot supply both the weekmask/holidays and the busdaycal parameters to a business-day function')
        return busdaycal
    return busdaycalendar(weekmask, holidays)


def _result(vals, shape, kind=None, dtype='int64'):
    if kind:
        a = TimeArray(_np.array(vals, dtype='int64').reshape(shape), 'D', 'M')
        return a if shape != () else a[()]
    a = _np.array(vals, dtype=dtype).reshape(shape)
    return a if shape != () else a.item()


def is_busday(dates, weekmask='1111100', holidays=None, busdaycal=None, out=None):
    cal = _cal(weekmask, holidays, busdaycal)
    days, shape = _day_list(dates)
    return _result([d != NAT and cal._ok(d) for d in days], shape, dtype=bool)


def busday_count(begindates, enddates, weekmask='1111100', holidays=None, busdaycal=None, out=None):
    cal = _cal(weekmask, holidays, busdaycal)
    b, e = _np.broadcast_arrays(as_time(begindates, 'M')._to('D')._i, as_time(enddates, 'M')._to('D')._i)
    shape = tuple(b.shape)
    out_vals = []
    for x, y in zip(b.reshape(-1).tolist(), e.reshape(-1).tolist()):
        if x == NAT or y == NAT:
            raise ValueError('Cannot compute a business day count with a NaT (not-a-time) date')
        out_vals.append(cal._count(x, y) if x <= y else -cal._count(y + 1, x + 1))
    return _result(out_vals, shape)


def busday_offset(dates, offsets, roll='raise', weekmask='1111100', holidays=None, busdaycal=None, out=None):
    cal = _cal(weekmask, holidays, busdaycal)
    if roll not in ('raise', 'nat', 'forward', 'following', 'backward', 'preceding', 'modifiedfollowing', 'modifiedpreceding'):
        raise ValueError(f'Invalid business day roll parameter "{roll}"')
    d, o = _np.broadcast_arrays(as_time(dates, 'M')._to('D')._i, _np.asarray(offsets).astype('int64'))
    shape, res = tuple(d.shape), []
    for day, off in zip(d.reshape(-1).tolist(), o.reshape(-1).tolist()):
        if day == NAT:
            res.append(NAT)
            continue
        if not cal._ok(day):
            if roll == 'raise':
                raise ValueError('Non-business day date in busday_offset')
            if roll == 'nat':
                res.append(NAT)
                continue
            start, step = day, 1 if roll in ('forward', 'following', 'modifiedfollowing') else -1
            while not cal._ok(day):
                day += step
            if roll in ('modifiedfollowing', 'modifiedpreceding') and _civil_from_days(day)[1] != _civil_from_days(start)[1]:
                day = start
                while not cal._ok(day):
                    day -= step
        step = 1 if off > 0 else -1
        for _ in range(abs(off)):
            day += step
            while not cal._ok(day):
                day += step
        res.append(day)
    return _result(res, shape, 'M')


# ----------------------------------------------------------------------------- NumPy functions on date arrays

def _align(arrs):
    arrs = [as_time(a) for a in arrs]
    kind = arrs[0].kind
    if any(a.kind != kind for a in arrs):
        raise TypeError('cannot combine dates with durations')
    unit = ''
    for a in arrs:
        unit = _finer(unit, a.unit, kind)
    return [a._to(unit) for a in arrs], unit, kind


def _seq(o, arrays, *args, **kw):
    al, unit, kind = _align(arrays)
    return TimeArray(o([a._i for a in al], *args, **kw), unit, kind)


def _unique(o, a, *args, **kw):
    r = o(a._key(), *args, **kw)
    return (a._new(a._unkey(r[0])),) + tuple(r[1:]) if isinstance(r, tuple) else a._new(a._unkey(r))


def _diff(o, a, n=1, axis=-1, **kw):
    out = a
    for _ in range(n):
        m = _np.moveaxis(out._i, axis, -1)
        hi, lo = m[..., 1:], m[..., :-1]
        d = _np.where((hi == NAT) | (lo == NAT), NAT, hi - lo)
        out = TimeArray(_np.moveaxis(d, -1, axis), out.unit, 'm')
    return out


def _where(o, cond, x=None, y=None):
    if x is None:
        return o(cond._i != 0 if isinstance(cond, TimeArray) else cond)
    (a, b), unit, kind = _align([x, y])
    return TimeArray(o(cond, a._i, b._i), unit, kind)


def _two(o, a, b, *args, **kw):
    (x, y), unit, kind = _align([a, b])
    return TimeArray(_np.where((x._i == NAT) | (y._i == NAT), NAT, o(x._i, y._i)), unit, kind)


def _like(value):
    def f(o, a, dtype=None, **kw):
        if dtype is not None and not is_time_dtype(dtype):
            return o(a._i, dtype=dtype)
        return filled(a.shape, dtype or a.dtype) if value is None else filled(a.shape, dtype or a.dtype, value)
    return f


def _shape_fn(o, a, *args, **kw): return a._new(o(a._i, *args, **kw))


def _split(o, a, *args, **kw): return [a._new(p) for p in o(a._i, *args, **kw)]


def _median(o, a, axis=None, **kw):
    s = _np.sort(a._key(), axis=-1 if axis is None else axis) if axis is not None else _np.sort(a._key().reshape(-1))
    n = s.shape[-1 if axis is None else axis]
    mid = _np.take(s, [(n - 1) // 2, n // 2], axis=-1 if axis is None else axis)
    lo, hi = _np.take(mid, 0, axis=-1 if axis is None else axis), _np.take(mid, 1, axis=-1 if axis is None else axis)
    r = lo + (hi - lo) // 2
    return a._new(r) if hasattr(r, 'shape') and tuple(r.shape) != () else a._scalar(int(r))


IMPL = {
    'sort': lambda o, a, axis=-1, kind=None, order=None: a._new(a._unkey(o(a._key(), axis=axis))),
    'argsort': lambda o, a, axis=-1, kind=None, order=None: a.argsort(axis),
    'unique': _unique, 'concatenate': _seq, 'stack': _seq, 'hstack': _seq, 'vstack': _seq, 'column_stack': _seq, 'dstack': _seq,
    'append': lambda o, a, values, axis=None: _seq(lambda xs, axis: o(xs[0], xs[1], axis=axis), [a, values], axis),
    'diff': _diff, 'where': _where, 'minimum': _two, 'maximum': _two, 'fmin': _two, 'fmax': _two,
    'min': lambda o, a, axis=None, **kw: a.min(axis, keepdims=kw.get('keepdims', False)),
    'max': lambda o, a, axis=None, **kw: a.max(axis, keepdims=kw.get('keepdims', False)),
    'amin': lambda o, a, axis=None, **kw: a.min(axis, keepdims=kw.get('keepdims', False)),
    'amax': lambda o, a, axis=None, **kw: a.max(axis, keepdims=kw.get('keepdims', False)),
    'argmin': lambda o, a, axis=None, **kw: a.argmin(axis), 'argmax': lambda o, a, axis=None, **kw: a.argmax(axis),
    'ptp': lambda o, a, axis=None, **kw: a.ptp(axis), 'sum': lambda o, a, axis=None, **kw: a.sum(axis, kw.get('keepdims', False)),
    'mean': lambda o, a, axis=None, **kw: a.mean(axis, kw.get('keepdims', False)), 'cumsum': lambda o, a, axis=None, **kw: a.cumsum(axis),
    'median': _median,
    'searchsorted': lambda o, a, v, side='left', sorter=None: a.searchsorted(v, side),
    'isin': lambda o, el, test, **kw: o(el._i, el._aligned(test), **kw),
    'array_equal': lambda o, a, b, **kw: isinstance(b, TimeArray) and a.shape == b.shape and bool((a == b).all()),
    'zeros_like': _like(None), 'empty_like': _like(None), 'ones_like': _like(1),
    'full_like': lambda o, a, fill_value, dtype=None, **kw: filled(a.shape, dtype or a.dtype, fill_value),
    'clip': lambda o, a, a_min=None, a_max=None, **kw: a._new(o(a._i, None if a_min is None else a._aligned(a_min), None if a_max is None else a._aligned(a_max))),
    'insert': lambda o, a, obj, values, axis=None: a._new(o(a._i, obj, a._aligned(values), axis=axis)),
    'split': _split, 'array_split': _split,
    'isnan': lambda o, a, **kw: (_ for _ in ()).throw(TypeError("ufunc 'isnan' not supported for the input types")),
    'count_nonzero': lambda o, a, axis=None, **kw: o(a._i, axis=axis),
    'shape': lambda o, a: a.shape, 'ndim': lambda o, a: a.ndim, 'size': lambda o, a, axis=None: a.size if axis is None else a.shape[axis],
    'array_repr': lambda o, a, *k, **kw: repr(a), 'array_str': lambda o, a, *k, **kw: str(a),
    'result_type': lambda o, *a: as_time(a[0]).dtype, 'iscomplexobj': lambda o, a: False, 'isrealobj': lambda o, a: True,
}
for _n in ('repeat', 'tile', 'take', 'reshape', 'ravel', 'squeeze', 'expand_dims', 'flip', 'fliplr', 'flipud', 'roll', 'delete', 'copy',
           'transpose', 'swapaxes', 'moveaxis', 'atleast_1d', 'atleast_2d', 'broadcast_to', 'compress', 'rot90', 'trim_zeros', 'diagonal'):
    IMPL[_n] = _shape_fn
SECOND = ('where', 'isin', 'append', 'minimum', 'maximum', 'searchsorted')
