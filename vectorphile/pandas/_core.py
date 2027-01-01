"""Index and Series for vectorphile.pandas.

A Series keeps numbers as a vectorphile NDArray (float64, int64 or bool; missing numbers are NaN, so an integer column with a
gap becomes float64, as in pandas) and everything else (text, mixed values, dates and times) as a Python list with None for
missing values.
"""
from __future__ import annotations

import array as _array
import builtins as _b
import collections as _coll
import datetime as _dt
import math

import vectorphile.numpy as vnp
from vectorphile._core.ndarray import NDArray, _stored

try:
    from vectorphile._core._vp_core import hash_rows as _HASH_ROWS
except ImportError:
    _HASH_ROWS = None

_NAN = float('nan')


def _isna_scalar(v):
    return v is None or (isinstance(v, float) and v != v) or v is NaT


class _NaTType:
    """Not-a-Time: the missing date/time."""
    def __repr__(self): return 'NaT'
    def __bool__(self): return False
    def __eq__(self, o): return False
    def __hash__(self): return 0


NaT = _NaTType()
NA = None


class _DatetimeDtype:
    name = 'datetime64[ns]'
    kind = 'M'
    def __eq__(self, o): return str(o) in ('datetime64[ns]', 'datetime64', 'M8[ns]') or o is _DatetimeDtype
    def __hash__(self): return hash(self.name)
    def __str__(self): return self.name
    def __repr__(self): return f"dtype('{self.name}')"


DATETIME = _DatetimeDtype()


class StringDtype(vnp.dtype):
    """The dtype of a column of text (missing values allowed), as pandas 3 has it: named 'str', not equal to object."""
    __slots__ = ()
    kind = property(lambda self: 'O')
    def __init__(self, *a, **k): self.name = 'str'
    def __eq__(self, o): return isinstance(o, StringDtype) or o in ('str', 'string') or o is str
    def __hash__(self): return hash('str')


STRING = StringDtype()


# ===================================================================== Index

class Index:
    """Row (or column) labels. RangeIndex is the 0..n-1 default."""

    def __init__(self, data=None, name=None):
        if isinstance(data, Index):
            data = data.tolist()
        self._a = None
        self._l = list(data) if data is not None else []
        self.name = name
        self._pos = None

    @classmethod
    def _arr(cls, a, name=None):
        """An Index over a 1-D NDArray of labels (row positions taken from a RangeIndex); the list is made on demand."""
        ix = cls.__new__(cls)
        ix._a, ix._l, ix.name, ix._pos = a, None, name, None
        return ix

    @property
    def _vals(self):
        if self._l is None:
            self._l = self._a.tolist()
        return self._l

    @_vals.setter
    def _vals(self, v):
        self._l, self._a = list(v), None

    def _takepos(self, pa, ident=False):
        """Labels at the positions in the int64 NDArray pa."""
        if self._a is not None:
            return Index._arr(self._a[pa], self.name)
        vals = self._vals
        return Index([vals[i] for i in pa.tolist()], self.name)

    def tolist(self): return list(self._vals)
    to_list = tolist
    def __len__(self): return len(self._l) if self._l is not None else int(self._a.shape[0])
    def __iter__(self): return iter(self._vals)
    def __contains__(self, k): return k in self._lookup()
    def __repr__(self): return f'Index({self._vals!r})'
    @property
    def values(self): return self._a if self._a is not None else vnp.array(self._vals)
    def to_numpy(self): return self.values
    @property
    def size(self): return len(self)
    @property
    def empty(self): return len(self) == 0
    @property
    def dtype(self): return vnp.dtype(self._a.dtype) if self._a is not None else vnp.array(self._vals).dtype if self._vals else vnp.dtype('object')

    def __getitem__(self, k):
        if isinstance(k, int) or (isinstance(k, NDArray) and k.ndim == 0):
            return self._vals[int(k)]
        return Index(_take_list(self._vals, _positions(k, len(self))), self.name)

    def _lookup(self):
        if self._pos is None:
            pos = {}
            for i, v in enumerate(self._vals):
                pos.setdefault(v, i)
            self._pos = pos
        return self._pos

    def get_loc(self, label):
        try:
            return self._lookup()[label]
        except (KeyError, TypeError):
            raise KeyError(label) from None

    def get_indexer(self, labels):
        pos = self._lookup()
        return [pos.get(v, -1) for v in labels]

    def equals(self, other):
        return isinstance(other, Index) and len(self) == len(other) and self.tolist() == other.tolist()

    def __eq__(self, other):
        other = other.tolist() if isinstance(other, Index) else list(other) if isinstance(other, (list, tuple)) else [other] * len(self)
        return vnp.array([a == b for a, b in zip(self._vals, other)], dtype=bool)

    __hash__ = None

    def map(self, f): return Index([f(v) for v in self._vals], self.name)
    def astype(self, t): return Index(vnp.array(self._vals).astype(t).tolist(), self.name)
    def isin(self, values): s = set(values); return vnp.array([v in s for v in self._vals], dtype=bool)
    def unique(self): return Index(list(dict.fromkeys(self._vals)), self.name)
    def difference(self, other): o = set(other); return Index([v for v in self._vals if v not in o], self.name)
    def union(self, other): return Index(list(dict.fromkeys(list(self._vals) + list(other))), self.name)
    def intersection(self, other): o = set(other); return Index([v for v in self._vals if v in o], self.name)
    def append(self, other): return Index(self._vals + list(other), self.name)
    def copy(self): return type(self)(self._vals, self.name) if type(self) is Index else RangeIndex(len(self))
    def max(self): return _b.max(self._vals)
    def min(self): return _b.min(self._vals)
    @property
    def str(self): return _StrAccessor(Series(self._vals))
    def drop(self, labels): labels = set(labels if isinstance(labels, (list, tuple, Index)) else [labels]); return Index([v for v in self._vals if v not in labels], self.name)


class RangeIndex(Index):
    def __init__(self, n=0, name=None):
        self._n = int(n)
        self.name = name
        self._pos = None

    @property
    def _vals(self): return list(range(self._n))
    def __len__(self): return self._n
    def __iter__(self): return iter(range(self._n))
    def __contains__(self, k): return isinstance(k, int) and 0 <= k < self._n
    def __repr__(self): return f'RangeIndex(start=0, stop={self._n}, step=1)'
    def tolist(self): return list(range(self._n))
    @property
    def _a(self): return None

    def _takepos(self, pa, ident=False):
        return RangeIndex(int(pa.shape[0]), self.name) if ident else Index._arr(pa, self.name)

    def get_loc(self, label):
        if isinstance(label, (int,)) and not isinstance(label, bool) and 0 <= label < self._n:
            return label
        raise KeyError(label)

    def get_indexer(self, labels):
        return [v if isinstance(v, int) and 0 <= v < self._n else -1 for v in labels]

    def equals(self, other):
        return (isinstance(other, RangeIndex) and other._n == self._n) or Index.equals(self, other)

    def __getitem__(self, k):
        if isinstance(k, int):
            if not -self._n <= k < self._n:
                raise IndexError(k)
            return k % self._n
        if isinstance(k, slice) and (k.step in (None, 1)) and (k.start in (None, 0)):
            return RangeIndex(len(range(self._n)[k]), self.name)
        return Index(_take_list(list(range(self._n)), _positions(k, self._n)), self.name)

    @property
    def values(self): return vnp.arange(self._n)


def _ensure_index(index, n):
    if index is None:
        return RangeIndex(n)
    if isinstance(index, Index):
        return index
    return Index(index.tolist() if hasattr(index, 'tolist') else list(index))


# ===================================================================== helpers

def _positions(key, n):
    """Positions for a row key: int, slice, boolean mask (list, array, Series), list/array of ints."""
    if isinstance(key, slice):
        return list(range(n))[key]
    if isinstance(key, Series):
        key = key._v
    if isinstance(key, NDArray):
        if key.dtype == 'bool':
            if key.size != n:
                raise IndexError(f'Boolean index has wrong length: {key.size} instead of {n}')
            return [i for i, k in enumerate(key.tolist()) if k]
        return [int(i) + n if int(i) < 0 else int(i) for i in key.reshape(-1).tolist()]
    if isinstance(key, vnp.ObjectArray):
        key = key.tolist()
    if isinstance(key, (list, tuple, range, Index)):
        key = list(key)
        if key and isinstance(key[0], (bool,)) or (key and type(key[0]).__name__ == 'bool_'):
            if len(key) != n:
                raise IndexError(f'Boolean index has wrong length: {len(key)} instead of {n}')
            return [i for i, k in enumerate(key) if k]
        return [int(i) + n if int(i) < 0 else int(i) for i in key]
    if isinstance(key, int):
        return [key + n if key < 0 else key]
    raise TypeError(f'cannot index rows with {type(key).__name__}')


def _posarr(key, n):
    """Positions for a row key as (int64 NDArray, ident); ident means they are 0..len-1 in order. Masks and slices stay in C."""
    if isinstance(key, Series):
        key = key._v
    if isinstance(key, NDArray) and key.dtype == 'bool' and key.ndim == 1:
        if key.size != n:
            raise IndexError(f'Boolean index has wrong length: {key.size} instead of {n}')
        pa = key.nonzero()[0]
        return pa, int(pa.shape[0]) == n
    if isinstance(key, slice):
        r = range(n)[key]
        return vnp.arange(r.start, r.stop, r.step, dtype='int64') if len(r) else vnp.zeros(0, dtype='int64'), r.start == 0 and r.step == 1
    if isinstance(key, NDArray) and key.ndim == 1 and key.dtype != 'bool':
        pa = key.astype('int64') if key.dtype != 'int64' else key
        if pa.size and int(pa.min()) < 0:
            pa = vnp.where(pa < 0, pa + n, pa)
        return pa, False
    pos = _positions(key, n)
    return (vnp.array(pos, dtype='int64') if pos else vnp.zeros(0, dtype='int64')), False


def _take_list(vals, pos):
    return [vals[i] for i in pos]


_TEXT = {str, type(None)}


def _mask(flags):
    """A bool NDArray from a list of Python bools, without per-element inference."""
    return NDArray(_array.array('B', bytes(flags)), (len(flags),), None, 'bool') if flags else vnp.zeros(0, dtype=bool)


def _infer_pure(vals):
    """_infer_values for a list holding only one plain kind of value (the usual case), or None."""
    types = set(map(type, vals))
    if types == {int}:
        try:
            return NDArray(_array.array('q', vals), (len(vals),), None, 'int64'), 'i'
        except OverflowError:
            return None
    if types == {float} or types == {int, float}:
        try:
            return NDArray(_array.array('d', vals), (len(vals),), None, 'float64'), 'f'
        except OverflowError:
            return None
    if types == {bool}:
        return _mask(vals), 'b'
    if str in types and types <= _TEXT:
        return list(vals), 'O'
    return None


def _infer_values(vals, dtype=None):
    """(storage, kind) for a list of Python values, pandas' way."""
    if dtype is not None:
        name = _dtype_name(dtype)
        if name == 'datetime':
            return [None if _isna_scalar(v) else _to_datetime_scalar(v) for v in vals], 'M'
        if name in ('object', 'str'):
            return [(None if _isna_scalar(v) else str(v)) if name == 'str' else v for v in vals], 'O'
        if name == 'bool':
            return vnp.array([bool(v) for v in vals], dtype=bool), 'b'
        if name.startswith(('int', 'uint')):
            if _b.any(_isna_scalar(v) for v in vals):
                raise ValueError('Cannot convert non-finite values (NA or inf) to integer')
            return vnp.array([int(float(v)) if isinstance(v, str) else int(v) for v in vals], dtype='int64'), 'i'
        if name.startswith(('float', 'bfloat')):
            return vnp.array([_NAN if _isna_scalar(v) else float(v) for v in vals], dtype='float64'), 'f'
    pure = _infer_pure(vals) if dtype is None and isinstance(vals, (list, tuple)) else None
    if pure is not None:
        return pure
    kinds = set()
    for v in vals:
        if _isna_scalar(v):
            kinds.add('na_f' if isinstance(v, float) else 'na')
        elif isinstance(v, bool) or type(v).__name__ == 'bool_':
            kinds.add('b')
        elif isinstance(v, int):
            kinds.add('i')
        elif isinstance(v, float):
            kinds.add('f')
        elif isinstance(v, _dt.datetime) or (isinstance(v, _dt.date)):
            kinds.add('M')
        else:
            kinds.add('O')
            break
    real = kinds - {'na', 'na_f'}
    if not real:
        if 'na' in kinds and 'na_f' not in kinds:
            return list(vals), 'O'
        return vnp.array([_NAN] * len(vals), dtype='float64') if vals else vnp.zeros(0), 'f'
    if real == {'b'} and not (kinds & {'na', 'na_f'}):
        return vnp.array([bool(v) for v in vals], dtype=bool), 'b'
    if real <= {'i'} and not (kinds & {'na', 'na_f'}):
        return vnp.array([int(v) for v in vals], dtype='int64'), 'i'
    if real <= {'i', 'f'}:
        return vnp.array([_NAN if _isna_scalar(v) else float(v) for v in vals], dtype='float64'), 'f'
    if real == {'M'}:
        return [None if _isna_scalar(v) else v for v in vals], 'M'
    return [None if (_isna_scalar(v) and not isinstance(v, float)) else v for v in vals], 'O'


def _dtype_name(t):
    s = str(getattr(t, 'name', t)) if not isinstance(t, type) else t.__name__
    if t is str or s in ('str', 'string', 'str_', 'unicode'):
        return 'str'
    if t is object or s in ('object', 'O', 'object_'):
        return 'object'
    if s.startswith('datetime64') or s in ('datetime', 'M8[ns]'):
        return 'datetime'
    if s == 'category':
        return 'object'
    try:
        return vnp._dtype_name(t)
    except TypeError:
        return 'object'


def _to_datetime_scalar(v):
    from vectorphile.pandas._time import Timestamp, parse
    if isinstance(v, _dt.datetime):
        return v
    if isinstance(v, _dt.date):
        return _dt.datetime(v.year, v.month, v.day)
    if isinstance(v, (int, float)):
        return _dt.datetime(1970, 1, 1) + _dt.timedelta(seconds=v / 1e9)
    return Timestamp._of(parse(str(v)))


def _fmt_float(v):
    """str() of a float the way pandas' astype(str) shows it."""
    if v != v:
        return 'nan'
    if v in (math.inf, -math.inf):
        return 'inf' if v > 0 else '-inf'
    return repr(float(v))


# ===================================================================== Series

def _windows():
    from vectorphile.pandas import _window
    return _window


def _times():
    from vectorphile.pandas import _time
    return _time


class Series:
    __array_priority__ = 1002

    def __init__(self, data=None, index=None, name=None, dtype=None, copy=False):
        if isinstance(data, Series):
            v, k = (data._v.copy() if isinstance(data._v, NDArray) else list(data._v)), data._kind
            index = data.index if index is None else index
            name = data.name if name is None else name
            if dtype is not None:
                v, k = _convert(v, k, dtype)
            self._set(v, k)
        elif isinstance(data, dict):
            keys = list(data.keys())
            vals = [data[k] for k in keys]
            if index is not None:
                idx = list(index)
                vals = [data.get(k, _NAN) for k in idx]
                keys = idx
            self._set(*_infer_values(vals, dtype))
            index = Index(keys)
        elif isinstance(data, NDArray):
            v = data.reshape(-1) if data.ndim > 1 else data
            k = 'b' if v.dtype == 'bool' else 'i' if v.dtype.kind in 'iu' else 'f'
            if k == 'f' and v.dtype != 'float64':
                v = v.astype('float64') if v.dtype != 'float32' else v
            if k == 'i' and v.dtype != 'int64':
                v = v.astype('int64')
            self._set(v.copy() if copy else v, k)
            if dtype is not None:
                self._set(*_convert(self._v, self._kind, dtype))
        elif isinstance(data, vnp.ObjectArray):
            self._set(*_infer_values(data.tolist(), dtype))
        elif data is None:
            self._set(*_infer_values([], dtype or 'float64'))
            if index is not None:
                self._set(vnp.full(len(list(index)), _NAN), 'f')
        elif isinstance(data, (str, int, float, bool)) or data is None:
            n = len(list(index)) if index is not None else 1
            self._set(*_infer_values([data] * n, dtype))
        else:
            if type(data).__module__ == 'numpy' or hasattr(data, '__array_interface__'):
                data = vnp.asarray(data)
                Series.__init__(self, data, index, name, dtype)
                return
            vals = list(data)
            self._set(*_infer_values(vals, dtype))
        self.index = _ensure_index(index, len(self._v))
        if len(self.index) != len(self._v):
            raise ValueError(f'Length of values ({len(self._v)}) does not match length of index ({len(self.index)})')
        self.name = name

    def _set(self, v, k):
        self._v, self._kind = v, k

    @classmethod
    def _make(cls, v, k, index, name):
        s = cls.__new__(cls)
        s._v, s._kind, s.index, s.name = v, k, index, name
        return s

    def _like(self, v, k=None, index=None, name=Ellipsis):
        return Series._make(v, self._kind if k is None else k, self.index if index is None else index, self.name if name is Ellipsis else name)

    # -- description
    @property
    def dtype(self):
        if self._kind == 'M':
            return DATETIME
        if self._kind == 'O':
            types = set(map(type, self._v))
            return STRING if str in types and types <= _TEXT else vnp.dtype('object')
        return vnp.dtype(str(self._v.dtype))

    dtypes = dtype
    def __len__(self): return len(self._v)
    @property
    def size(self): return len(self._v)
    @property
    def shape(self): return (len(self._v),)
    @property
    def ndim(self): return 1
    @property
    def empty(self): return len(self._v) == 0
    @property
    def hasnans(self): return bool(self.isna().any())
    @property
    def is_unique(self): return self.nunique(dropna=False) == len(self)
    @property
    def is_monotonic_increasing(self): v = self.tolist(); return _b.all(a <= b for a, b in zip(v, v[1:]))
    @property
    def axes(self): return [self.index]

    def __repr__(self):
        rows = list(zip(self.index.tolist(), self.tolist()))
        shown = rows if len(rows) <= 20 else rows[:10] + [('...', '...')] + rows[-10:]
        w = _b.max([len(str(i)) for i, _ in shown] + [1])
        body = '\n'.join(f'{str(i):<{w}}    {v}' for i, v in shown)
        return body + f"\n{'Name: ' + str(self.name) + ', ' if self.name is not None else ''}dtype: {self.dtype}"

    # -- conversion
    def tolist(self):
        if isinstance(self._v, NDArray):
            return self._v.tolist()
        return list(self._v)

    to_list = tolist

    @property
    def values(self):
        return self.to_numpy()

    @property
    def array(self): return self.to_numpy()

    def to_numpy(self, dtype=None, na_value=None, copy=False):
        if isinstance(self._v, NDArray):
            out = self._v
        else:
            vals = [(_NAN if v is None else v) for v in self._v] if self._kind == 'O' and _b.all(
                isinstance(v, (int, float)) or v is None for v in self._v) and self._v else self._v
            out = vnp.ObjectArray(vals, (len(vals),), 'O')
        if na_value is not None:
            out = vnp.array([na_value if _isna_scalar(v) else v for v in out.tolist()])
        return vnp.asarray(out, dtype) if dtype is not None else out

    def __array__(self, dtype=None, copy=None):
        import numpy
        return numpy.asarray(self.tolist(), dtype=dtype)

    def to_dict(self, into=dict): return dict(zip(self.index.tolist(), self.tolist()))
    def to_frame(self, name=None): from vectorphile.pandas._frame import DataFrame; return DataFrame({self.name if name is None else name: self})
    def items(self): return zip(self.index.tolist(), self.tolist())
    iteritems = items
    def keys(self): return self.index
    def __iter__(self): return iter(self.tolist())
    def copy(self, deep=True): return self._like(self._v.copy() if isinstance(self._v, NDArray) else list(self._v))

    def item(self):
        if len(self) != 1:
            raise ValueError('can only convert an array of size 1 to a Python scalar')
        return self.tolist()[0]

    # -- missing values
    def isna(self):
        if self._kind == 'f':
            m = self._v != self._v
        elif self._kind in ('i', 'b'):
            m = vnp.zeros(len(self), dtype=bool)
        else:
            types = set(map(type, self._v))
            m = vnp.zeros(len(self._v), dtype=bool) if types <= {str} else \
                _mask([v is None for v in self._v] if types <= _TEXT else [_isna_scalar(v) for v in self._v])
        return Series._make(m, 'b', self.index, self.name)

    isnull = isna
    def notna(self): return Series._make(~self.isna()._v, 'b', self.index, self.name)
    notnull = notna

    def dropna(self, **kw):
        return self[self.notna()]

    def fillna(self, value=None, method=None, inplace=False, **kw):
        if method in ('ffill', 'pad', 'bfill', 'backfill'):
            out = self.ffill() if method in ('ffill', 'pad') else self.bfill()
        else:
            if isinstance(value, (dict, Series)):
                mapping = value.to_dict() if isinstance(value, Series) else value
                vals = [mapping.get(i, v) if _isna_scalar(v) else v for i, v in zip(self.index.tolist(), self.tolist())]
            else:
                vals = [value if _isna_scalar(v) else v for v in self.tolist()]
            out = self._like(*_infer_values(vals)) if not (self._kind == 'f' and isinstance(value, (int, float))) else \
                self._like(vnp.where(self._v != self._v, float(value), self._v), 'f')
        if inplace:
            self._v, self._kind = out._v, out._kind
            return None
        return out

    def ffill(self):
        vals, last = [], None
        for v in self.tolist():
            if _isna_scalar(v):
                vals.append(last if last is not None else v)
            else:
                last = v
                vals.append(v)
        return self._like(*_infer_values(vals))

    def bfill(self):
        return Series(list(reversed(Series(list(reversed(self.tolist()))).ffill().tolist())), self.index, self.name)

    def count(self): return int((~self.isna()._v).sum()) if len(self) else 0

    # -- element access
    @property
    def iloc(self): return _SeriesILoc(self)
    @property
    def loc(self): return _SeriesLoc(self)
    @property
    def at(self): return _SeriesLoc(self)
    @property
    def iat(self): return _SeriesILoc(self)

    def _takev(self, pa):
        """Values at the positions in the int64 NDArray pa."""
        if isinstance(self._v, NDArray):
            return self._v[pa] if pa.shape[0] else self._v[0:0]
        vals = self._v
        return [vals[i] for i in pa.tolist()]

    def _take(self, pos, ident=False):
        if isinstance(pos, NDArray):
            return Series._make(self._takev(pos), self._kind, self.index._takepos(pos, ident), self.name)
        if isinstance(self._v, NDArray):
            v = self._v[vnp.array(pos, dtype='int64')] if pos else self._v[0:0]
        else:
            v = [self._v[i] for i in pos]
        idx = self.index[pos] if not isinstance(self.index, RangeIndex) or pos != list(range(len(pos))) else RangeIndex(len(pos))
        return Series._make(v, self._kind, idx if isinstance(idx, Index) else Index(idx), self.name)

    def __getitem__(self, key):
        if isinstance(key, (Series, NDArray)) and getattr(key, 'dtype', None) == 'bool' or (isinstance(key, list) and key and isinstance(key[0], bool)):
            return self._take(*_posarr(key, len(self)))
        if isinstance(key, slice):
            return self._take(*_posarr(key, len(self)))
        if isinstance(key, (list, Index, vnp.ObjectArray)) or (isinstance(key, NDArray) and key.ndim == 1):
            labels = list(key)
            if isinstance(self.index, RangeIndex) or not _b.all(l in self.index for l in labels):
                return self._take(_positions(labels, len(self)))
            return self.loc[labels]
        if key in self.index:
            return self.loc[key]
        if isinstance(key, int) and not isinstance(self.index, RangeIndex):
            return self.iloc[key]
        raise KeyError(key)

    def __setitem__(self, key, value):
        if isinstance(key, (Series, NDArray, list)) and not (isinstance(key, list) and key and not isinstance(key[0], bool)):
            pos = _positions(key, len(self))
        elif isinstance(key, slice):
            pos = _positions(key, len(self))
        else:
            pos = [self.index.get_loc(key)] if key in self.index else _positions(key, len(self))
        vals = self.tolist()
        new = value.tolist() if hasattr(value, 'tolist') and not isinstance(value, str) else list(value) if isinstance(value, (list, tuple)) else [value] * len(pos)
        for i, v in zip(pos, new):
            vals[i] = v
        self._v, self._kind = _infer_values(vals)

    def get(self, key, default=None):
        try:
            return self[key]
        except (KeyError, IndexError):
            return default

    def head(self, n=5): return self._take(*_posarr(slice(0, n) if n >= 0 else slice(0, _b.max(0, len(self) + n)), len(self)))
    def tail(self, n=5): return self._take(*_posarr(slice(_b.max(0, len(self) - n), len(self)), len(self)))

    # -- arithmetic and comparisons
    def _other(self, other):
        if isinstance(other, Series):
            if len(other) == len(self) and (other.index.equals(self.index) or isinstance(other.index, RangeIndex) and isinstance(self.index, RangeIndex)):
                return other._v if other._kind in 'fib' else other._v
            pos = other.index.get_indexer(self.index.tolist())
            ov = other.tolist()
            return [ov[p] if p >= 0 else _NAN for p in pos]
        if isinstance(other, (vnp.ObjectArray,)):
            return other.tolist()
        return other

    def _binary(self, other, op, name, rop=False):
        o = self._other(other)
        if self._kind in 'fib' and (isinstance(o, (int, float, bool)) or (isinstance(o, NDArray))):
            a = self._v
            if self._kind == 'b' and name in ('add', 'sub', 'mul', 'truediv'):
                a = a.astype('int64')
            if isinstance(o, NDArray) and o.dtype == 'bool' and name in ('add', 'sub', 'mul', 'truediv'):
                o = o.astype('int64')
            if name == 'truediv' and a.dtype.kind in 'iu':
                a = a.astype('float64')
            r = op(o, a) if rop else op(a, o)
            k = 'b' if r.dtype == 'bool' else 'i' if r.dtype.kind in 'iu' else 'f'
            if k == 'f' and r.dtype != 'float64':
                r = r.astype('float64')
            return self._like(r, k)
        a = self.tolist()
        ov = o.tolist() if hasattr(o, 'tolist') and not isinstance(o, str) else o if isinstance(o, list) else [o] * len(a)
        out = []
        for x, y in zip(a, ov):
            if name in ('eq', 'ne', 'lt', 'le', 'gt', 'ge') and (_isna_scalar(x) or _isna_scalar(y)):
                out.append(name == 'ne')
                continue
            if _isna_scalar(x) or _isna_scalar(y):
                out.append(None)
                continue
            out.append(op(y, x) if rop else op(x, y))
        return self._like(*_infer_values(out))

    def __add__(self, o): return self._binary(o, lambda a, b: a + b, 'add')
    def __radd__(self, o): return self._binary(o, lambda a, b: a + b, 'add', True)
    def __sub__(self, o): return self._binary(o, lambda a, b: a - b, 'sub')
    def __rsub__(self, o): return self._binary(o, lambda a, b: a - b, 'sub', True)
    def __mul__(self, o): return self._binary(o, lambda a, b: a * b, 'mul')
    def __rmul__(self, o): return self._binary(o, lambda a, b: a * b, 'mul', True)
    def __truediv__(self, o): return self._binary(o, lambda a, b: a / b, 'truediv')
    def __rtruediv__(self, o): return self._binary(o, lambda a, b: a / b, 'truediv', True)
    def __floordiv__(self, o): return self._binary(o, lambda a, b: a // b, 'floordiv')
    def __mod__(self, o): return self._binary(o, lambda a, b: a % b, 'mod')
    def __pow__(self, o): return self._binary(o, lambda a, b: a ** b, 'pow')
    def __eq__(self, o): return self._binary(o, lambda a, b: a == b, 'eq')
    def __ne__(self, o): return self._binary(o, lambda a, b: a != b, 'ne')
    def __lt__(self, o): return self._binary(o, lambda a, b: a < b, 'lt')
    def __le__(self, o): return self._binary(o, lambda a, b: a <= b, 'le')
    def __gt__(self, o): return self._binary(o, lambda a, b: a > b, 'gt')
    def __ge__(self, o): return self._binary(o, lambda a, b: a >= b, 'ge')
    __hash__ = None

    def _bool(self):
        if self._kind == 'b':
            return self._v
        return vnp.array([bool(v) and not _isna_scalar(v) for v in self.tolist()], dtype=bool)

    def __and__(self, o): return self._like(self._bool() & (o._bool() if isinstance(o, Series) else vnp.asarray(o, dtype=bool)), 'b')
    def __or__(self, o): return self._like(self._bool() | (o._bool() if isinstance(o, Series) else vnp.asarray(o, dtype=bool)), 'b')
    def __xor__(self, o): return self._like(self._bool() ^ (o._bool() if isinstance(o, Series) else vnp.asarray(o, dtype=bool)), 'b')
    __rand__, __ror__ = __and__, __or__
    def __invert__(self): return self._like(~self._bool(), 'b')
    def __neg__(self): return self._like(-self._v) if self._kind in 'fi' else self._binary(-1, lambda a, b: a * b, 'mul')
    def __abs__(self): return self.abs()
    def __bool__(self): raise ValueError('The truth value of a Series is ambiguous. Use a.empty, a.bool(), a.item(), a.any() or a.all().')
    def __contains__(self, key): return key in self.index

    def eq(self, o): return self == o
    def ne(self, o): return self != o
    def gt(self, o): return self > o
    def lt(self, o): return self < o
    def ge(self, o): return self >= o
    def le(self, o): return self <= o
    def add(self, o, fill_value=None): return self + o
    def sub(self, o): return self - o
    def mul(self, o): return self * o
    def div(self, o): return self / o
    truediv = div

    # -- numbers
    def _num(self, skipna=True):
        """float64 values (NaN dropped when skipna)."""
        if self._kind in 'fib':
            v = self._v.astype('float64') if self._v.dtype != 'float64' else self._v
        else:
            v = vnp.array([_NAN if _isna_scalar(x) else float(x) for x in self._v], dtype='float64') if self._v else vnp.zeros(0)
        return v[v == v] if skipna else v

    def sum(self, skipna=True, numeric_only=False, min_count=0, **kw):
        if self._kind == 'O':
            vals = [v for v in self._v if not _isna_scalar(v)]
            if vals and _b.all(isinstance(v, str) for v in vals):
                return ''.join(vals)
        if self._kind in 'ib':
            return int(self._v.astype('int64').sum()) if len(self) else 0
        v = self._num(skipna)
        return float(v.sum()) if v.size else 0.0

    def mean(self, skipna=True, numeric_only=False, **kw):
        v = self._num(skipna)
        return float(v.mean()) if v.size else _NAN

    def median(self, skipna=True, **kw):
        v = self._num(skipna)
        return float(vnp.median(v)) if v.size else _NAN

    def std(self, ddof=1, skipna=True, **kw):
        v = self._num(skipna)
        return float(vnp.std(v, ddof=ddof)) if v.size > ddof else _NAN

    def var(self, ddof=1, skipna=True, **kw):
        v = self._num(skipna)
        return float(vnp.var(v, ddof=ddof)) if v.size > ddof else _NAN

    def sem(self, ddof=1): v = self._num(); return self.std(ddof) / math.sqrt(v.size) if v.size > ddof else _NAN

    def _extreme(self, which):
        if self._kind in 'fib':
            v = self._num(True)
            if not v.size:
                return _NAN
            r = vnp.max(v) if which == 'max' else vnp.min(v)
            return int(r) if self._kind == 'i' else bool(r) if self._kind == 'b' else r
        vals = [v for v in self._v if not _isna_scalar(v)]
        return (_b.max(vals) if which == 'max' else _b.min(vals)) if vals else _NAN

    def max(self, skipna=True, **kw): return self._extreme('max')
    def min(self, skipna=True, **kw): return self._extreme('min')
    def prod(self, **kw): v = self._num(); return float(vnp.prod(v)) if v.size else 1.0

    def quantile(self, q=0.5, interpolation='linear'):
        v = self._num(True)
        if isinstance(q, (list, tuple)):
            return Series([vnp.quantile(v, x, method=interpolation) if v.size else _NAN for x in q], index=list(q), name=self.name)
        return float(vnp.quantile(v, q, method=interpolation)) if v.size else _NAN

    def abs(self): return self._like(vnp.abs(self._v)) if self._kind in 'fi' else self._like(*_infer_values([abs(v) for v in self._v]))

    def round(self, decimals=0):
        if self._kind == 'f':
            return self._like(vnp.round(self._v, decimals), 'f')
        return self.copy()

    def clip(self, lower=None, upper=None):
        return self._like(vnp.clip(self._num(False), lower, upper), 'f') if self._kind == 'f' else \
            self._like(vnp.clip(self._v, lower, upper)) if self._kind == 'i' else self.copy()

    def cumsum(self): return self._like(vnp.cumsum(self._v)) if self._kind in 'fi' else self._like(*_infer_values(_cum(self.tolist())))
    def cumprod(self): return self._like(vnp.cumprod(self._v.astype('float64')), 'f')
    def cummax(self): return self._like(*_infer_values(_cumop(self.tolist(), max)))
    def cummin(self): return self._like(*_infer_values(_cumop(self.tolist(), min)))
    def diff(self, periods=1):
        v = self._num(False).tolist()
        return self._like(vnp.array([_NAN] * periods + [v[i] - v[i - periods] for i in range(periods, len(v))], dtype='float64'), 'f')

    def shift(self, periods=1, fill_value=None):
        vals = self.tolist()
        fill = _NAN if fill_value is None and self._kind in 'fi' else fill_value
        out = ([fill] * periods + vals[:len(vals) - periods]) if periods >= 0 else (vals[-periods:] + [fill] * (-periods))
        return self._like(*_infer_values(out))

    def pct_change(self): prev = self.shift(1); return (self - prev) / prev

    def between(self, left, right, inclusive='both'):
        return (self >= left) & (self <= right) if inclusive == 'both' else (self > left) & (self < right)

    def corr(self, other, method='pearson'):
        a, b = self._num(False), other._num(False)
        ok = (a == a) & (b == b)
        a, b = a[ok], b[ok]
        if method == 'spearman':
            a, b = _rank(a.tolist()), _rank(b.tolist())
            a, b = vnp.array(a), vnp.array(b)
        if a.size < 2:
            return _NAN
        da, db = a - a.mean(), b - b.mean()
        den = math.sqrt(float((da * da).sum()) * float((db * db).sum()))
        return float((da * db).sum()) / den if den else _NAN

    def cov(self, other):
        a, b = self._num(False), other._num(False)
        ok = (a == a) & (b == b)
        a, b = a[ok], b[ok]
        return float(((a - a.mean()) * (b - b.mean())).sum()) / (a.size - 1) if a.size > 1 else _NAN

    def any(self, **kw): return bool(self._bool().any()) if len(self) else False
    def all(self, **kw): return bool(self._bool().all()) if len(self) else True

    def idxmax(self):
        v = self._num(False)
        vals = v.tolist()
        best = _b.max((i for i in range(len(vals)) if vals[i] == vals[i]), key=lambda i: vals[i])
        return self.index[best]

    def idxmin(self):
        vals = self._num(False).tolist()
        best = _b.min((i for i in range(len(vals)) if vals[i] == vals[i]), key=lambda i: vals[i])
        return self.index[best]

    def argmax(self): return int(vnp.argmax(self._num(False)))
    def argmin(self): return int(vnp.argmin(self._num(False)))

    def rank(self, method='average', ascending=True, pct=False):
        r = _rank(self._num(False).tolist(), ascending)
        if pct:
            n = _b.sum(1 for v in r if v == v)
            r = [v / n for v in r]
        return self._like(vnp.array(r, dtype='float64'), 'f')

    def describe(self):
        if self._kind in 'fi':
            v = self._num(True)
            return Series([float(v.size), self.mean(), self.std(), self.min(), self.quantile(0.25), self.median(), self.quantile(0.75), self.max()],
                          index=['count', 'mean', 'std', 'min', '25%', '50%', '75%', 'max'], name=self.name)
        vc = self.value_counts()
        return Series([self.count(), self.nunique(), vc.index[0] if len(vc) else None, int(vc.iloc[0]) if len(vc) else 0],
                      index=['count', 'unique', 'top', 'freq'], name=self.name)

    # -- values
    def unique(self):
        if isinstance(self._v, NDArray) and self._kind in 'fib' and len(self):
            r = _hash_rows([self._v], 0)                            # numbers: first occurrences, by the C hash
            if r is not None:
                return self._v[~r[1]]
        seen, out = set(), []
        nan_seen = False
        for v in self.tolist():
            if isinstance(v, float) and v != v:
                if not nan_seen:
                    nan_seen = True
                    out.append(v)
                continue
            try:
                if v in seen:
                    continue
                seen.add(v)
            except TypeError:
                if v in out:
                    continue
            out.append(v)
        return vnp.array(out) if self._kind in 'fib' else vnp.ObjectArray(out, (len(out),), 'O')

    def nunique(self, dropna=True):
        if isinstance(self._v, NDArray) and len(self) and _HASH_ROWS is not None:   # numbers: the C hash (all NaN one group)
            g = _hash_rows([self._v], 2)[0]
            nan = self._kind == 'f' and bool((self._v != self._v).any())
            return g - 1 if nan and dropna else g
        if isinstance(self._v, NDArray):                            # numbers: count changes in the sorted values, in C
            v = self._v
            nan = 0
            if self._kind == 'f':
                ok = v == v
                nan = int(v.size - int(ok.sum()))
                v = v[ok] if nan else v
            n = int(v.shape[0])
            if n == 0:
                return 0 if dropna or not nan else 1
            r = _hash_rows([v], 2)
            if r is not None:
                return r[0] + (1 if nan and not dropna else 0)
            sv = v.sort()
            return 1 + int((sv[1:] != sv[:-1]).sum()) + (1 if nan and not dropna else 0)
        if set(map(type, self._v)) <= _TEXT:
            u = set(self._v)
            return len(u) - (1 if dropna and None in u else 0)
        vals = self.dropna().tolist() if dropna else self.tolist()
        nan = _b.any(isinstance(v, float) and v != v for v in vals) or _b.any(v is None for v in vals)
        return len({v for v in vals if not _isna_scalar(v)}) + (1 if nan and not dropna else 0)

    def value_counts(self, normalize=False, sort=True, ascending=False, bins=None, dropna=True):
        if isinstance(self._v, NDArray) and self._kind in 'fib' and bins is None and len(self):
            out = self._value_counts_numeric(normalize, sort, ascending, dropna)
            if out is not None:
                return out
        vals = self.tolist()
        counts, order = {}, []
        if set(map(type, vals)) <= _TEXT:                           # text: Counter counts in C, in order of first appearance
            counts = {k: [k, c] for k, c in _coll.Counter(vals).items() if k is not None or not dropna}
            order, vals = list(counts), []
        for v in vals:
            if _isna_scalar(v):
                if dropna:
                    continue
                v = _NAN if self._kind == 'f' else None
                key = '__nan__'
            else:
                key = v
            if key not in counts:
                counts[key] = [v, 0]
                order.append(key)
            counts[key][1] += 1
        items = [counts[k] for k in order]
        if sort:
            items = sorted(items, key=lambda kv: kv[1], reverse=not ascending)
        total = _b.sum(c for _, c in items)
        idx = Index([k for k, _ in items], name=self.name)
        if normalize:
            return Series._make(vnp.array([c / total for _, c in items], dtype='float64') if items else vnp.zeros(0), 'f', idx, 'proportion')
        return Series._make(vnp.array([c for _, c in items], dtype='int64') if items else vnp.zeros(0, dtype='int64'), 'i', idx, 'count')

    def _value_counts_numeric(self, normalize, sort, ascending, dropna):
        """value_counts for numbers: group numbers from the C hash, counted with bincount; stable sort by count."""
        v = self._v
        if self._kind == 'f' and dropna:
            ok = v == v
            if not bool(ok.all()):
                v = v[ok]
        if not v.size:
            return None
        r = _hash_rows([v], 3, first=True)
        if r is None:
            return None
        g, ids, first = r
        counts = vnp.bincount(ids, minlength=g)
        values = v[first]                                           # the groups' values, in order of first appearance
        if sort:
            o = counts.argsort(descending=not ascending)
            counts, values = counts[o], values[o]
        idx = Index(values.tolist(), name=self.name)
        if normalize:
            return Series._make(counts.astype('float64') / float(v.size), 'f', idx, 'proportion')
        return Series._make(counts.astype('int64'), 'i', idx, 'count')

    def mode(self, dropna=True):
        vc = self.value_counts(dropna=dropna, sort=False)
        if not len(vc):
            return Series([], dtype=self.dtype if self._kind != 'M' else 'object', name=self.name)
        top = vc.max()
        vals = sorted((k for k, c in zip(vc.index.tolist(), vc.tolist()) if c == top), key=vnp._sort_key)
        return Series(vals, name=self.name, dtype=None)

    def isin(self, values):
        s = set(values.tolist() if hasattr(values, 'tolist') else values)
        return self._like(vnp.array([v in s for v in self.tolist()], dtype=bool) if len(self) else vnp.zeros(0, dtype=bool), 'b')

    def duplicated(self, keep='first'):
        return _duplicated_series([self], keep, self.index, self.name)

    def drop_duplicates(self, keep='first'): return self[~self.duplicated(keep)]

    def map(self, arg, na_action=None):
        if isinstance(arg, (dict, Series)):
            mapping = arg.to_dict() if isinstance(arg, Series) else arg
            vals = [mapping.get(v, _NAN) if not _isna_scalar(v) else _NAN for v in self.tolist()]
        else:
            vals = [v if (na_action == 'ignore' and _isna_scalar(v)) else arg(v) for v in self.tolist()]
        return self._like(*_infer_values(vals))

    def apply(self, func, convert_dtype=True, args=(), **kw):
        out = [func(v, *args, **kw) for v in self.tolist()]
        if out and _b.all(isinstance(o, Series) for o in out):
            from vectorphile.pandas._frame import DataFrame
            return DataFrame([o.to_dict() for o in out], index=self.index)
        return self._like(*_infer_values(out))

    def agg(self, func):
        if isinstance(func, str):
            return getattr(self, func)()
        if isinstance(func, (list, tuple)):
            return Series([self.agg(f) for f in func], index=[f if isinstance(f, str) else f.__name__ for f in func])
        return func(self)

    aggregate = agg
    def pipe(self, f, *a, **k): return f(self, *a, **k)
    def transform(self, f): return self.apply(f) if callable(f) else self.agg(f)

    def astype(self, dtype, copy=True, errors='raise'):
        v, k = _convert(self._v, self._kind, dtype, errors)
        return self._like(v, k)

    def where(self, cond, other=_NAN):
        c = cond._bool() if isinstance(cond, Series) else vnp.asarray(cond, dtype=bool)
        cv = c.tolist()
        ov = other.tolist() if isinstance(other, Series) else [other] * len(self)
        vals = [v if keep else o for v, keep, o in zip(self.tolist(), cv, ov)]
        if self._kind == 'O' or (other is None):
            return self._like([None if (isinstance(v, float) and v != v and other is None) else v for v in vals] if self._kind == 'O' else vals,
                              'O') if other is None else self._like(*_infer_values(vals))
        return self._like(*_infer_values(vals))

    def mask(self, cond, other=_NAN): return self.where(~cond if isinstance(cond, Series) else ~vnp.asarray(cond, dtype=bool), other)

    def replace(self, to_replace=None, value=None, regex=False, inplace=False):
        mapping = to_replace if isinstance(to_replace, dict) else {k: value for k in (to_replace if isinstance(to_replace, (list, tuple)) else [to_replace])}
        def rep(v):
            try:
                return mapping[v] if v in mapping else v
            except TypeError:
                return v
        out = self._like(*_infer_values([rep(v) for v in self.tolist()]))
        if inplace:
            self._v, self._kind = out._v, out._kind
            return None
        return out

    def sort_values(self, ascending=True, na_position='last', key=None, kind=None, inplace=False, ignore_index=False):
        vals = self.tolist()
        kv = key(self).tolist() if key is not None else vals
        ok = [i for i in range(len(vals)) if not _isna_scalar(kv[i])]
        na = [i for i in range(len(vals)) if _isna_scalar(kv[i])]
        ok.sort(key=lambda i: vnp._sort_key(kv[i]), reverse=not ascending)
        if not ascending:   # a stable descending sort keeps equal values in their original order, as pandas does
            groups, out = {}, []
            for i in ok:
                groups.setdefault(vnp._sort_key(kv[i]), []).append(i)
            for g in groups.values():
                out.extend(sorted(g))
            ok = out
        order = ok + na if na_position == 'last' else na + ok
        out = self._take(order)
        if ignore_index:
            out.index = RangeIndex(len(out))
        if inplace:
            self._v, self._kind, self.index = out._v, out._kind, out.index
            return None
        return out

    def sort_index(self, ascending=True):
        order = sorted(range(len(self)), key=lambda i: vnp._sort_key(self.index[i]), reverse=not ascending)
        return self._take(order)

    def nlargest(self, n=5): return self.sort_values(ascending=False).head(n)
    def nsmallest(self, n=5): return self.sort_values().head(n)

    def reset_index(self, drop=False, name=None):
        if drop:
            return self._like(self._v, index=RangeIndex(len(self)))
        from vectorphile.pandas._frame import DataFrame
        return DataFrame({self.index.name or 'index': self.index.tolist(), (name or self.name or 0): self})

    def rename(self, index=None, inplace=False):
        if index is None or isinstance(index, (str, int, tuple)):
            out = self.copy()
            out.name = index
            return out
        mapping = index if isinstance(index, dict) else None
        new = [mapping.get(i, i) if mapping else index(i) for i in self.index.tolist()]
        return self._like(self._v, index=Index(new))

    def drop(self, labels=None, index=None, errors='raise'):
        labels = index if labels is None else labels
        labs = set(labels if isinstance(labels, (list, tuple, set, Index)) else [labels])
        if errors == 'raise':
            missing = [l for l in labs if l not in self.index]
            if missing:
                raise KeyError(f'{missing} not found in axis')
        return self._take([i for i, lab in enumerate(self.index.tolist()) if lab not in labs])

    def set_axis(self, labels): return self._like(self._v, index=Index(labels))
    def reindex(self, index, fill_value=_NAN):
        pos = self.index.get_indexer(list(index))
        vals = self.tolist()
        return Series([vals[p] if p >= 0 else fill_value for p in pos], index=list(index), name=self.name)

    def rolling(self, window, min_periods=None, center=False, win_type=None, on=None, closed=None, step=None): return _windows().Rolling(self, window, min_periods, center, closed)
    def expanding(self, min_periods=1): return _windows().Expanding(self, min_periods)
    def ewm(self, com=None, span=None, halflife=None, alpha=None, min_periods=0, adjust=True, ignore_na=False): return _windows().EWM(self, com, span, halflife, alpha, min_periods, adjust, ignore_na)
    def interpolate(self, method='linear', limit=None, limit_direction=None, limit_area=None, **kw): return _windows().interpolate(self, method, limit, limit_direction, limit_area)
    def resample(self, rule, closed=None, label=None, origin='start_day', offset=None, **kw): return _times().Resampler(self, rule, closed, label, None, origin, offset)
    def asfreq(self, freq, fill_value=None): return _times().Resampler(self, freq, 'left', 'left', origin='start', whole=False).asfreq(fill_value)
    def autocorr(self, lag=1): return self.corr(self.shift(lag))
    def explode(self):
        vals, idx = [], []
        for i, v in zip(self.index.tolist(), self.tolist()):
            for x in (v if isinstance(v, (list, tuple)) else [v]):
                vals.append(x)
                idx.append(i)
        return Series(vals, index=idx, name=self.name)

    def to_string(self): return repr(self)
    def equals(self, other): return isinstance(other, Series) and self.tolist() == other.tolist()
    def groupby(self, by): from vectorphile.pandas._frame import DataFrame; return DataFrame({'__v__': self, '__k__': Series(by.tolist() if hasattr(by, 'tolist') else by, index=self.index)}).groupby('__k__')['__v__']

    @property
    def str(self): return _StrAccessor(self)
    @property
    def dt(self): return _DtAccessor(self)
    @property
    def cat(self): return _CatAccessor(self)


def _cum(vals):
    out, s = [], 0
    for v in vals:
        s = s + v
        out.append(s)
    return out


def _cumop(vals, f):
    out, m = [], None
    for v in vals:
        m = v if m is None or _isna_scalar(m) else (m if _isna_scalar(v) else f(m, v))
        out.append(m)
    return out


def _rank(vals, ascending=True):
    idx = sorted((i for i in range(len(vals)) if vals[i] == vals[i]), key=lambda i: vals[i], reverse=not ascending)
    out = [_NAN] * len(vals)
    i = 0
    while i < len(idx):
        j = i
        while j + 1 < len(idx) and vals[idx[j + 1]] == vals[idx[i]]:
            j += 1
        r = (i + j) / 2 + 1
        for k in range(i, j + 1):
            out[idx[k]] = r
        i = j + 1
    return out


_NA_KEY = ('__vp_na__',)


def _dup_keys(s):
    """A column's values as hashable keys, every missing value the same key."""
    if s._kind in 'ib':
        return s._v.tolist()
    vals = s.tolist()
    if s._kind == 'f':
        return [_NA_KEY if x != x else x for x in vals] if bool((s._v != s._v).any()) else vals
    return [_NA_KEY if _isna_scalar(x) else x for x in vals]


def _hash_rows(arrays, mode, first=False):
    """vectorphile's C row hash over 1-D number arrays (see hash_rows in the core): (number of groups, out array) or None.
    With first (mode 3), also each group's first row: (groups, ids, first rows)."""
    if _HASH_ROWS is None:
        return None
    n = int(arrays[0].shape[0])
    out = vnp.zeros(n, dtype='int64' if mode == 3 else bool)
    args = (tuple(a._get_buf() for a in arrays), ''.join(_stored(a) for a in arrays), n, mode, out._get_buf())
    if first:
        f = vnp.zeros(n, dtype='int64')
        g = _HASH_ROWS(*args, f._get_buf())
        return g, out, f[:g]
    return _HASH_ROWS(*args), out


def _duplicated_numeric(cols, keep, index, name):
    """duplicated() for number columns: one hashing pass in C."""
    r = _hash_rows([c._v for c in cols], {'first': 0, 'last': 1, False: 2}[keep])
    return None if r is None else Series._make(r[1], 'b', index, name)


def _duplicated_series(cols, keep, index, name=None):
    """duplicated() over the rows made of these Series."""
    n = len(index)
    if n > 1 and cols and keep in ('first', 'last', False) and _b.all(isinstance(c._v, NDArray) and c._kind in 'fib' for c in cols):
        r = _duplicated_numeric(cols, keep, index, name)
        if r is not None:
            return r
    if not cols:
        keys = [()] * n
    elif len(cols) == 1:
        keys = _dup_keys(cols[0])
    else:
        keys = list(zip(*[_dup_keys(c) for c in cols]))
    return _duplicated_keys(keys, keep, index, name)


def _duplicated_keys(keys, keep, index, name=None):
    n = len(keys)
    try:
        if keep == 'first':
            seen, add, out = set(), None, []
            add = seen.add
            for k in keys:
                if k in seen:
                    out.append(True)
                else:
                    add(k)
                    out.append(False)
        elif keep == 'last':
            seen, out = set(), [False] * n
            add = seen.add
            for i in range(n - 1, -1, -1):
                k = keys[i]
                if k in seen:
                    out[i] = True
                else:
                    add(k)
        else:
            counts = {}
            for k in keys:
                counts[k] = counts.get(k, 0) + 1
            out = [counts[k] > 1 for k in keys]
    except TypeError:                                                # unhashable values (lists, dicts): compare by repr
        return _duplicated_keys([repr(k) for k in keys], keep, index, name)
    return Series._make(_mask(out), 'b', index, name)


def _duplicated(rows, keep, index, name=None):
    keys = [tuple(_NA_KEY if _isna_scalar(v) else v for v in r) for r in rows]
    return _duplicated_keys(keys, keep, index, name)


def _convert(v, kind, dtype, errors='raise'):
    name = _dtype_name(dtype)
    if isinstance(v, NDArray) and kind in 'fib':                     # number to number: one C cast
        if name.startswith(('float', 'bfloat')):
            return v.astype('float64') if v.dtype != 'float64' else v.copy(), 'f'
        if name.startswith(('int', 'uint')) and (kind != 'f' or bool(((v - v) == 0).all())):    # x - x is NaN for NaN and inf
            return v.astype('int64') if v.dtype != 'int64' else v.copy(), 'i'
        if name == 'bool' and kind in 'ib':
            return v != 0, 'b'
    vals = v.tolist() if isinstance(v, NDArray) else list(v)
    if name == 'str':                                                # missing values stay missing, as in pandas 3
        types = set(map(type, vals))
        if kind == 'O' and types <= _TEXT:
            return list(vals), 'O'
        if kind == 'b':
            out = ['True' if x else 'False' for x in vals]
        elif kind == 'i':
            out = list(map(str, vals))
        else:
            out = [None if _isna_scalar(x) else _fmt_float(x) if isinstance(x, float) else str(x) for x in vals]
        return out, 'O'
    if name == 'object':
        if kind in 'fib':
            return [x for x in vals], 'O'
        return list(vals), 'O'
    if name == 'category':
        return list(vals), 'O'
    if name == 'datetime':
        return [None if _isna_scalar(x) else _to_datetime_scalar(x) for x in vals], 'M'
    try:
        if name == 'bool':
            return vnp.array([bool(x) and not _isna_scalar(x) if not isinstance(x, str) else x not in ('', 'False', 'false', '0') for x in vals], dtype=bool), 'b'
        if name.startswith(('int', 'uint')):
            if _b.any(_isna_scalar(x) or (isinstance(x, float) and math.isinf(x)) for x in vals):
                raise ValueError('Cannot convert non-finite values (NA or inf) to integer')
            return vnp.array([int(float(x)) if isinstance(x, str) else int(x) for x in vals], dtype='int64') if vals else vnp.zeros(0, dtype='int64'), 'i'
        if name.startswith(('float', 'bfloat')):
            return vnp.array([_NAN if _isna_scalar(x) else float(x) for x in vals], dtype='float64') if vals else vnp.zeros(0), 'f'
    except (ValueError, TypeError):
        if errors == 'ignore':
            return v, kind
        raise
    raise TypeError(f'data type {dtype!r} not understood')


# ===================================================================== accessors

class _SeriesILoc:
    def __init__(self, s): self._s = s

    def __getitem__(self, k):
        s = self._s
        if isinstance(k, int) or (isinstance(k, NDArray) and k.ndim == 0):
            k = int(k)
            n = len(s)
            if not -n <= k < n:
                raise IndexError('single positional indexer is out-of-bounds')
            return s._v[k] if isinstance(s._v, list) or s._v.ndim else s._v.item()
        return s._take(*_posarr(k, len(s)))

    def __setitem__(self, k, value):
        vals = self._s.tolist()
        for i, v in zip(_positions(k, len(vals)), value if isinstance(value, (list, tuple)) else [value] * len(vals)):
            vals[i] = v
        self._s._v, self._s._kind = _infer_values(vals)


class _SeriesLoc:
    def __init__(self, s): self._s = s

    def __getitem__(self, k):
        s = self._s
        if isinstance(k, (Series, NDArray)) and getattr(k, 'dtype', None) == 'bool':
            return s._take(*_posarr(k, len(s)))
        if isinstance(k, slice):
            start = s.index.get_loc(k.start) if k.start is not None else 0
            stop = s.index.get_loc(k.stop) + 1 if k.stop is not None else len(s)
            return s._take(list(range(start, stop)))
        if isinstance(k, (list, Index)) or (isinstance(k, (NDArray, vnp.ObjectArray)) and k.ndim == 1):
            labels = list(k)
            pos = s.index.get_indexer(labels)
            missing = [l for l, p in zip(labels, pos) if p < 0]
            if missing:
                raise KeyError(f'{missing[:3]} not in index')
            return s._take(pos)
        return s.iloc[s.index.get_loc(k)]

    def __setitem__(self, k, value):
        pos = s_pos = None
        s = self._s
        if k in s.index:
            s_pos = [s.index.get_loc(k)]
        else:
            s.index = Index(s.index.tolist() + [k])
            vals = s.tolist() + [value]
            s._v, s._kind = _infer_values(vals)
            return
        vals = s.tolist()
        for i in s_pos:
            vals[i] = value
        s._v, s._kind = _infer_values(vals)


class _StrAccessor:
    def __init__(self, s): self._s = s

    def _map(self, f, kind=None):
        vals = [None if _isna_scalar(v) else f(v if isinstance(v, str) else str(v)) for v in self._s.tolist()]
        return self._s._like(*_infer_values(vals if kind != 'f' else [_NAN if v is None else v for v in vals]))

    def len(self):
        raw = self._s._v
        if isinstance(raw, list) and raw and set(map(type, raw)) == {str}:
            return self._s._like(NDArray(_array.array('q', map(_b.len, raw)), (_b.len(raw),), None, 'int64'), 'i')
        vals = [_NAN if _isna_scalar(v) else len(v if isinstance(v, (str, list, tuple)) else str(v)) for v in self._s.tolist()]
        return self._s._like(*_infer_values(vals))

    def lower(self): return self._map(str.lower)
    def upper(self): return self._map(str.upper)
    def title(self): return self._map(str.title)
    def capitalize(self): return self._map(str.capitalize)
    def strip(self, chars=None): return self._map(lambda v: v.strip(chars))
    def lstrip(self, chars=None): return self._map(lambda v: v.lstrip(chars))
    def rstrip(self, chars=None): return self._map(lambda v: v.rstrip(chars))
    def zfill(self, w): return self._map(lambda v: v.zfill(w))
    def slice(self, start=None, stop=None, step=None): return self._map(lambda v: v[start:stop:step])
    def __getitem__(self, k): return self._map(lambda v: v[k] if not isinstance(k, int) or -len(v) <= k < len(v) else None)

    def startswith(self, pat, na=None): return self._bool(lambda v: v.startswith(pat), na)
    def endswith(self, pat, na=None): return self._bool(lambda v: v.endswith(pat), na)
    def isdigit(self): return self._bool(str.isdigit, None)
    def isnumeric(self): return self._bool(str.isnumeric, None)
    def isalpha(self): return self._bool(str.isalpha, None)

    def contains(self, pat, case=True, regex=True, na=None, flags=0):
        import re
        if regex:
            rx = re.compile(pat, flags | (0 if case else re.IGNORECASE))
            return self._bool(lambda v: rx.search(v) is not None, na)
        p = pat if case else pat.lower()
        return self._bool(lambda v: p in (v if case else v.lower()), na)

    def match(self, pat, case=True, na=None):
        import re
        rx = re.compile(pat, 0 if case else re.IGNORECASE)
        return self._bool(lambda v: rx.match(v) is not None, na)

    def _bool(self, f, na):
        na = False if na is None else na   # missing text tests False, as pandas' string columns do
        vals = [na if _isna_scalar(v) else f(v if isinstance(v, str) else str(v)) for v in self._s.tolist()]
        return self._s._like(*_infer_values(vals))

    def replace(self, pat, repl, n=-1, case=None, regex=False):
        import re
        if regex:
            rx = re.compile(pat)
            return self._map(lambda v: rx.sub(repl, v, count=0 if n < 0 else n))
        return self._map(lambda v: v.replace(pat, repl, n if n >= 0 else -1))

    def split(self, pat=None, n=-1, expand=False):
        out = self._s._like([None if _isna_scalar(v) else str(v).split(pat, n) for v in self._s.tolist()], 'O')
        if expand:
            from vectorphile.pandas._frame import DataFrame
            rows = out.tolist()
            w = _b.max((len(r) for r in rows if r), default=0)
            return DataFrame({i: [r[i] if r and i < len(r) else None for r in rows] for i in range(w)}, index=self._s.index)
        return out

    def join(self, sep): return self._s._like([None if _isna_scalar(v) else sep.join(v) for v in self._s.tolist()], 'O')
    def count(self, pat): import re; return self._map(lambda v: len(re.findall(pat, v)))
    def find(self, sub): return self._map(lambda v: v.find(sub))
    def pad(self, width, side='left', fillchar=' '): return self._map(lambda v: v.rjust(width, fillchar) if side == 'left' else v.ljust(width, fillchar))

    def extract(self, pat, expand=True):
        import re
        rx = re.compile(pat)
        vals = []
        for v in self._s.tolist():
            m = rx.search(v) if isinstance(v, str) else None
            vals.append(m.group(1) if m else None)
        return self._s._like(vals, 'O')

    def cat(self, others=None, sep=''):
        if others is None:
            return sep.join(v for v in self._s.tolist() if not _isna_scalar(v))
        ov = others.tolist() if hasattr(others, 'tolist') else list(others)
        return self._s._like([None if _isna_scalar(a) or _isna_scalar(b) else f'{a}{sep}{b}' for a, b in zip(self._s.tolist(), ov)], 'O')

    def get_dummies(self, sep='|'):
        from vectorphile.pandas._frame import DataFrame
        rows = [set(str(v).split(sep)) if not _isna_scalar(v) else set() for v in self._s.tolist()]
        cols = sorted(set().union(*rows)) if rows else []
        return DataFrame({c: [int(c in r) for r in rows] for c in cols}, index=self._s.index)


class _DtAccessor:
    def __init__(self, s): self._s = s

    def _get(self, f):
        vals = [_NAN if v is None else f(v) for v in self._s.tolist()]
        return self._s._like(*_infer_values(vals))

    year = property(lambda self: self._get(lambda d: d.year))
    month = property(lambda self: self._get(lambda d: d.month))
    day = property(lambda self: self._get(lambda d: d.day))
    hour = property(lambda self: self._get(lambda d: getattr(d, 'hour', 0)))
    minute = property(lambda self: self._get(lambda d: getattr(d, 'minute', 0)))
    second = property(lambda self: self._get(lambda d: getattr(d, 'second', 0)))
    dayofweek = weekday = property(lambda self: self._get(lambda d: d.weekday()))
    dayofyear = property(lambda self: self._get(lambda d: d.timetuple().tm_yday))
    quarter = property(lambda self: self._get(lambda d: (d.month - 1) // 3 + 1))
    date = property(lambda self: self._s._like([None if v is None else (v.date() if isinstance(v, _dt.datetime) else v) for v in self._s.tolist()], 'O'))

    def _stamp(self, f, k=None): vals = [None if v is None else f(_times()._point(v)) for v in self._s.tolist()]; return self._s._like(vals, k) if k else self._s._like(*_infer_values(vals))
    microsecond = property(lambda self: self._get(lambda d: getattr(d, 'microsecond', 0)))
    day_of_week = dayofweek; day_of_year = dayofyear
    days_in_month = daysinmonth = property(lambda self: self._stamp(lambda d: d.days_in_month))
    is_month_start = property(lambda self: self._stamp(lambda d: d.is_month_start)); is_month_end = property(lambda self: self._stamp(lambda d: d.is_month_end))
    is_quarter_start = property(lambda self: self._stamp(lambda d: d.is_quarter_start)); is_quarter_end = property(lambda self: self._stamp(lambda d: d.is_quarter_end))
    is_year_start = property(lambda self: self._stamp(lambda d: d.is_year_start)); is_year_end = property(lambda self: self._stamp(lambda d: d.is_year_end)); is_leap_year = property(lambda self: self._stamp(lambda d: d.is_leap_year))
    time = property(lambda self: self._s._like([None if v is None else v.time() for v in self._s.tolist()], 'O')); days = property(lambda self: self._get(lambda d: d.days))
    def day_name(self): return self._stamp(lambda d: d.day_name(), 'O')
    def month_name(self): return self._stamp(lambda d: d.month_name(), 'O')
    def normalize(self): return self._stamp(lambda d: d.normalize(), 'M')
    def floor(self, freq): return self._stamp(lambda d: d.floor(freq), 'M')
    def ceil(self, freq): return self._stamp(lambda d: d.ceil(freq), 'M')
    def round(self, freq): return self._stamp(lambda d: d.round(freq), 'M')
    def isocalendar(self):
        from vectorphile.pandas._frame import DataFrame
        c = [v.isocalendar() for v in self._s.tolist()]; return DataFrame({n: [x[i] for x in c] for i, n in enumerate(('year', 'week', 'day'))}, index=self._s.index)
    def strftime(self, fmt): return self._s._like([None if v is None else v.strftime(fmt) for v in self._s.tolist()], 'O')
    def total_seconds(self): return self._get(lambda d: d.total_seconds())


class _CatAccessor:
    def __init__(self, s): self._s = s
    @property
    def categories(self): return Index(sorted({v for v in self._s.tolist() if not _isna_scalar(v)}, key=vnp._sort_key))
    @property
    def codes(self):
        cats = {c: i for i, c in enumerate(self.categories)}
        return Series([cats.get(v, -1) for v in self._s.tolist()], index=self._s.index, name=self._s.name)
