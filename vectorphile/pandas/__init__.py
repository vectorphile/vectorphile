"""vectorphile.pandas: pandas' interface on vectorphile arrays, for code written against pandas.

    import vectorphile.pandas as pd
    df = pd.read_csv('data.csv')            # also read_parquet / read_json / read_excel
    df[df['age'] > 30].groupby('city')['income'].mean()

DataFrame, Series and Index cover the parts of pandas data-preparation code uses: selection (columns, iloc, loc, boolean masks),
missing values, type conversion, value counts, sorting, sampling, duplicates, string and date accessors, groupby, concat, merge,
statistics and correlations, and reading/writing CSV, JSON, Parquet (vectorphile's own reader/writer) and Excel .xlsx files.
Numbers are stored as vectorphile NDArrays; .values / .to_numpy() give vectorphile.numpy arrays.
"""
from __future__ import annotations

import builtins as _b
import math as _math

import vectorphile.numpy as _vnp
from vectorphile._core.ndarray import NDArray as _NDArray
from vectorphile.pandas._core import NA, NaT, DATETIME as _DATETIME, Index, RangeIndex, Series, _NAN, _isna_scalar
from vectorphile.pandas._frame import DataFrame, concat, merge
from vectorphile.pandas._io import read_csv, read_excel, read_json, read_parquet, to_datetime

__version__ = '2.2.0'   # the pandas interface level this module follows
Timestamp = __import__('datetime').datetime
Categorical = list


def isna(obj):
    if isinstance(obj, (Series, DataFrame)):
        return obj.isna()
    if isinstance(obj, (list, tuple)) or hasattr(obj, 'tolist') and not isinstance(obj, (str, bytes)):
        vals = obj.tolist() if hasattr(obj, 'tolist') else list(obj)
        return _vnp.array([_isna_scalar(v) for v in vals], dtype=bool)
    return _isna_scalar(obj)


isnull = isna


def notna(obj):
    r = isna(obj)
    return ~r if not isinstance(r, bool) else not r


notnull = notna


def unique(values):
    return Series(values.tolist() if hasattr(values, 'tolist') else list(values)).unique()


def to_numeric(arg, errors='raise', downcast=None):
    def one(v):
        if _isna_scalar(v):
            return _NAN
        if isinstance(v, bool):
            return int(v)
        if isinstance(v, (int, float)):
            return v
        s = str(v).strip()
        try:
            return int(s) if s.lstrip('+-').isdigit() else float(s) if '_' not in s else float('x')
        except ValueError:
            if errors == 'coerce':
                return _NAN
            if errors == 'ignore':
                return v
            raise ValueError(f'Unable to parse string "{v}"') from None
    if isinstance(arg, Series):
        if arg._kind in 'fi':
            return arg.copy()
        if arg._kind == 'b':
            return arg.astype('int64')
        return arg._like(*__import__('vectorphile.pandas._core', fromlist=['_infer_values'])._infer_values([one(v) for v in arg.tolist()]))
    if isinstance(arg, (list, tuple)) or hasattr(arg, 'tolist'):
        return _vnp.array([one(v) for v in (arg.tolist() if hasattr(arg, 'tolist') else arg)])
    return one(arg)


def _bin_edges_quantile(vals, q):
    qs = [i / q for i in range(q + 1)] if isinstance(q, int) else list(q)
    return [float(_vnp.quantile(_vnp.array(vals, dtype='float64'), x)) for x in qs]


def _assign_bins(values, edges, right=True, include_lowest=False):
    out = []
    for v in values:
        if _isna_scalar(v):
            out.append(None)
            continue
        k = None
        for i in range(len(edges) - 1):
            lo, hi = edges[i], edges[i + 1]
            inside = (lo < v <= hi) if right else (lo <= v < hi)
            if not inside and include_lowest and i == 0 and v == lo:
                inside = True
            if not inside and not right and i == len(edges) - 2 and v == hi:
                inside = False
            if inside:
                k = i
                break
        out.append(k)
    return out


def qcut(x, q, labels=None, retbins=False, precision=3, duplicates='raise'):
    s = x if isinstance(x, Series) else Series(list(x))
    vals = s.tolist()
    present = [float(v) for v in vals if not _isna_scalar(v)]
    edges = _bin_edges_quantile(present, q)
    uniq = sorted(set(edges))
    if len(uniq) != len(edges):
        if duplicates != 'drop':
            raise ValueError(f'Bin edges must be unique: {edges}. You can drop duplicate edges by setting the duplicates kwarg')
        edges = uniq
    codes = _assign_bins([float(v) if not _isna_scalar(v) else None for v in vals], edges, True, include_lowest=True)
    out = _label(codes, edges, labels, s, precision)
    return (out, _vnp.array(edges)) if retbins else out


def cut(x, bins, right=True, labels=None, retbins=False, precision=3, include_lowest=False, duplicates='raise'):
    s = x if isinstance(x, Series) else Series(list(x))
    vals = [float(v) if not _isna_scalar(v) else None for v in s.tolist()]
    if isinstance(bins, int):
        present = [v for v in vals if v is not None]
        lo, hi = _b.min(present), _b.max(present)
        if lo == hi:
            lo, hi = lo - 0.001 * abs(lo or 1), hi + 0.001 * abs(hi or 1)
        step = (hi - lo) / bins
        edges = [lo + i * step for i in range(bins + 1)]
        adj = (hi - lo) * 0.001
        if right:
            edges[0] -= adj
        else:
            edges[-1] += adj
    else:
        edges = [float(b) for b in bins]
    codes = _assign_bins(vals, edges, right, include_lowest)
    out = _label(codes, edges, labels, s, precision, right)
    return (out, _vnp.array(edges)) if retbins else out


def _label(codes, edges, labels, s, precision, right=True):
    if labels is False:
        return s._like(*__import__('vectorphile.pandas._core', fromlist=['_infer_values'])._infer_values(
            [_NAN if c is None else c for c in codes]))
    if labels is None:
        def fmt(v):
            return f'{round(v, precision):g}'
        names = [(f'({fmt(edges[i])}, {fmt(edges[i + 1])}]' if right else f'[{fmt(edges[i])}, {fmt(edges[i + 1])})') for i in range(len(edges) - 1)]
    else:
        names = list(labels)
    return s._like([None if c is None else names[c] for c in codes], 'O')


def get_dummies(data, columns=None, prefix=None, prefix_sep='_', drop_first=False, dtype=bool, dummy_na=False):
    if isinstance(data, Series):
        data = data.to_frame(data.name if data.name is not None else 0)
        columns = list(data.columns) if columns is None else columns
        prefix = prefix if prefix is not None else (None if data.columns[0] == 0 else None)
    cols = columns if columns is not None else [k for k, s in data._cols.items() if s._kind == 'O']
    out = {k: s.copy() for k, s in data._cols.items() if k not in cols}
    for c in cols:
        s = data._cols[c]
        cats = sorted({v for v in s.tolist() if not _isna_scalar(v)}, key=_vnp._sort_key)
        if drop_first:
            cats = cats[1:]
        p = (prefix.get(c) if isinstance(prefix, dict) else prefix) if prefix is not None else (c if c != 0 or len(cols) > 1 else None)
        for v in cats:
            name = f'{p}{prefix_sep}{v}' if p is not None else v
            vals = [x == v for x in s.tolist()]
            out[name] = Series(vals if dtype is bool else [int(b) for b in vals])
    return DataFrame(out, index=data.index)


def date_range(start=None, end=None, periods=None, freq='D'):
    import datetime as dt
    start = to_datetime(start)
    step = {'D': dt.timedelta(days=1), 'H': dt.timedelta(hours=1), 'h': dt.timedelta(hours=1), 'min': dt.timedelta(minutes=1),
            'T': dt.timedelta(minutes=1), 'S': dt.timedelta(seconds=1), 's': dt.timedelta(seconds=1), 'W': dt.timedelta(weeks=1)}[freq]
    out = []
    if periods is not None:
        out = [start + i * step for i in range(periods)]
    else:
        end = to_datetime(end)
        cur = start
        while cur <= end:
            out.append(cur)
            cur = cur + step
    return Index(out)


def crosstab(index, columns, normalize=False):
    a = index.tolist() if hasattr(index, 'tolist') else list(index)
    b = columns.tolist() if hasattr(columns, 'tolist') else list(columns)
    rows = sorted(set(a), key=_vnp._sort_key)
    cols = sorted(set(b), key=_vnp._sort_key)
    counts = {(r, c): 0 for r in rows for c in cols}
    for x, y in zip(a, b):
        counts[(x, y)] += 1
    df = DataFrame({c: [counts[(r, c)] for r in rows] for c in cols}, index=rows)
    if normalize:
        tot = _b.sum(counts.values())
        df = DataFrame({c: [counts[(r, c)] / tot for r in rows] for c in cols}, index=rows)
    return df


def set_option(*a, **k): pass
def get_option(*a, **k): return None
def reset_option(*a, **k): pass


class option_context:
    def __init__(self, *a): pass
    def __enter__(self): return self
    def __exit__(self, *a): return False


class _Options:
    class display:
        max_rows = max_columns = width = None
        float_format = None

    class mode:
        chained_assignment = None
        copy_on_write = True


options = _Options()


class _Types:
    """pd.api.types: checks on a Series, an array, a dtype or a type."""

    @staticmethod
    def _kind(x):
        if isinstance(x, Series):
            return x._kind
        if isinstance(x, Index):
            x = x.values
        if isinstance(x, _NDArray):
            return 'b' if x.dtype == 'bool' else 'i' if x.dtype.kind in 'iu' else 'f'
        if isinstance(x, _vnp.ObjectArray):
            return 'O'
        if x is _DATETIME or str(x).startswith('datetime64'):
            return 'M'
        try:
            k = _vnp.dtype(x).kind
            return {'u': 'i', 'U': 'O', 'c': 'f'}.get(k, k)
        except (TypeError, ValueError):
            return 'O'

    def is_numeric_dtype(self, x): return self._kind(x) in ('f', 'i', 'b')
    def is_bool_dtype(self, x): return self._kind(x) == 'b'
    def is_integer_dtype(self, x): return self._kind(x) == 'i'
    def is_float_dtype(self, x): return self._kind(x) == 'f'
    def is_object_dtype(self, x): return self._kind(x) == 'O' and _b.str(getattr(x, 'dtype', x)) not in ('str', 'string')
    def is_datetime64_any_dtype(self, x): return self._kind(x) == 'M'
    is_datetime64_dtype = is_datetime64_ns_dtype = is_datetime64_any_dtype

    def is_string_dtype(self, x):
        if isinstance(x, Series):
            return x._kind == 'O' and _b.all(isinstance(v, str) or v is None for v in x.tolist()[:1000])
        return self._kind(x) == 'O'

    def is_categorical_dtype(self, x): return False
    def is_list_like(self, x): return isinstance(x, (list, tuple, set, Series, Index, _NDArray, _vnp.ObjectArray))
    def is_scalar(self, x): return isinstance(x, (int, float, str, bool, bytes)) or x is None
    def is_number(self, x): return isinstance(x, (int, float)) and not isinstance(x, bool)
    def is_dict_like(self, x): return isinstance(x, dict)
    def is_hashable(self, x):
        try:
            hash(x)
            return True
        except TypeError:
            return False

    def infer_dtype(self, x, skipna=True):
        vals = [v for v in (x.tolist() if hasattr(x, 'tolist') else list(x)) if not (skipna and _isna_scalar(v))]
        if not vals:
            return 'empty'
        if _b.all(isinstance(v, bool) for v in vals):
            return 'boolean'
        if _b.all(isinstance(v, int) for v in vals):
            return 'integer'
        if _b.all(isinstance(v, (int, float)) for v in vals):
            return 'floating' if _b.any(isinstance(v, float) for v in vals) else 'integer'
        if _b.all(isinstance(v, str) for v in vals):
            return 'string'
        return 'mixed'


class _Api:
    types = _Types()


api = _Api()


class errors:
    class ParserError(ValueError): pass
    class EmptyDataError(ValueError): pass
    class SettingWithCopyWarning(Warning): pass


def __getattr__(name):
    raise AttributeError(f"vectorphile.pandas has no attribute {name!r} yet (it covers the pandas interface data-preparation "
                         'code uses; report what is missing)')


__all__ = ['DataFrame', 'Series', 'Index', 'RangeIndex', 'NA', 'NaT', 'concat', 'merge', 'read_csv', 'read_json', 'read_parquet', 'read_excel',
           'to_datetime', 'to_numeric', 'isna', 'notna', 'isnull', 'notnull', 'unique', 'qcut', 'cut', 'get_dummies', 'crosstab', 'api']
