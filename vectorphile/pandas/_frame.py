"""DataFrame for vectorphile.pandas: named Series that share one index."""
from __future__ import annotations

import builtins as _b
import math

import vectorphile.numpy as vnp
from vectorphile._core.ndarray import NDArray
from vectorphile.pandas._core import (_times, _windows, Index, RangeIndex, Series, _NAN, _duplicated, _ensure_index, _infer_values, _isna_scalar, _duplicated_series,
                                      _positions, _posarr, _dtype_name)


class _Columns(Index):
    """df.columns: an Index whose list behaviour (in, iteration, positions) code relies on."""
    pass


class DataFrame:
    __array_priority__ = 1003

    def __init__(self, data=None, index=None, columns=None, dtype=None, copy=False):
        cols = {}
        if isinstance(data, DataFrame):
            cols = {k: data._cols[k].copy() for k in data._cols}
            index = data.index if index is None else index
        elif isinstance(data, dict):
            n = None
            for k, v in data.items():
                if isinstance(v, Series):
                    s = v.copy()
                    if index is not None and not isinstance(index, RangeIndex) and not s.index.equals(_ensure_index(index, len(s))):
                        s = s.reindex(list(index))
                elif isinstance(v, (list, tuple, NDArray, vnp.ObjectArray, range, Index)) or hasattr(v, '__array_interface__') or type(v).__module__ == 'numpy':
                    s = Series(list(v) if isinstance(v, range) else v.tolist() if isinstance(v, Index) else v, dtype=dtype)
                else:   # a scalar: broadcast
                    s = None
                cols[k] = s if s is not None else v
                if s is not None and n is None:
                    n = len(s)
            if n is None:
                n = len(list(index)) if index is not None else (1 if cols else 0)
            for k, v in list(cols.items()):
                if not isinstance(v, Series):
                    cols[k] = Series([v] * n, dtype=dtype)
            if index is None:
                first = next((v for v in data.values() if isinstance(v, Series)), None)
                if first is not None and _b.all(not isinstance(v, Series) or v.index.equals(first.index) for v in data.values()):
                    index = first.index
        elif isinstance(data, (list, tuple)) or (data is not None and hasattr(data, '__iter__') and not isinstance(data, (str, NDArray, vnp.ObjectArray))
                                                 and type(data).__module__ != 'numpy'):
            rows = list(data)
            if rows and isinstance(rows[0], dict):
                keys = list(dict.fromkeys(k for r in rows for k in r)) if columns is None else list(columns)
                cols = {k: Series([r.get(k, None) for r in rows], dtype=dtype) for k in keys}
                cols = {k: (Series([_NAN if v is None else v for v in s.tolist()]) if s._kind == 'O' and _b.all(
                    v is None or isinstance(v, (int, float)) for v in s.tolist()) and _b.any(v is None for v in s.tolist()) else s) for k, s in cols.items()}
                columns = None
            elif rows and isinstance(rows[0], Series):
                keys = list(dict.fromkeys(k for r in rows for k in r.index.tolist()))
                cols = {k: Series([r.get(k) for r in rows]) for k in keys}
            else:
                width = len(rows[0]) if rows and hasattr(rows[0], '__len__') and not isinstance(rows[0], str) else 1
                names = list(columns) if columns is not None else list(range(width))
                cols = {k: Series([(r[i] if width > 1 or (hasattr(r, '__len__') and not isinstance(r, str)) else r) for r in rows], dtype=dtype)
                        for i, k in enumerate(names)}
                columns = None
        elif isinstance(data, (NDArray, vnp.ObjectArray)) or (data is not None and (type(data).__module__ == 'numpy')):
            a = vnp.asarray(data)
            if a.ndim == 1:
                a = a.reshape(-1, 1)
            names = list(columns) if columns is not None else list(range(a.shape[1]))
            if isinstance(a, NDArray):
                cols = {k: Series(a[:, j].contiguous(), dtype=dtype) for j, k in enumerate(names)}
            else:
                cols = {k: Series(a[:, j].tolist(), dtype=dtype) for j, k in enumerate(names)}
            columns = None
        elif data is None:
            cols = {k: Series([], dtype='object') for k in (columns or [])}
            columns = None
        if columns is not None:
            cols = {k: (cols[k] if k in cols else Series([_NAN] * (len(next(iter(cols.values()))) if cols else 0))) for k in columns}
        n = len(next(iter(cols.values()))) if cols else (len(list(index)) if index is not None else 0)
        self.index = _ensure_index(index, n)
        for k, s in cols.items():
            if len(s) != len(self.index):
                raise ValueError(f'Length of values ({len(s)}) does not match length of index ({len(self.index)})')
            s.index, s.name = self.index, k
        self._cols = cols

    @classmethod
    def _make(cls, cols, index):
        df = cls.__new__(cls)
        df._cols, df.index = cols, index
        for k, s in cols.items():
            s.index, s.name = index, k
        return df

    # -- description
    @property
    def columns(self):
        return _Columns(list(self._cols))

    @columns.setter
    def columns(self, names):
        names = list(names)
        if len(names) != len(self._cols):
            raise ValueError(f'Length mismatch: Expected axis has {len(self._cols)} elements, new values have {len(names)} elements')
        self._cols = {n: s for n, s in zip(names, self._cols.values())}
        for n, s in self._cols.items():
            s.name = n

    @property
    def shape(self): return (len(self.index), len(self._cols))
    def __len__(self): return len(self.index)
    @property
    def size(self): return len(self.index) * len(self._cols)
    @property
    def ndim(self): return 2
    @property
    def empty(self): return len(self.index) == 0 or not self._cols
    @property
    def dtypes(self): return Series([s.dtype for s in self._cols.values()], index=list(self._cols), dtype='object')
    @property
    def axes(self): return [self.index, self.columns]
    def keys(self): return self.columns
    def __contains__(self, k): return k in self._cols
    def __iter__(self): return iter(list(self._cols))
    @property
    def T(self): return self.transpose()

    def __repr__(self):
        cols = list(self._cols)
        n = len(self)
        rows = list(range(n)) if n <= 20 else list(range(10)) + [None] + list(range(n - 10, n))
        table = [[''] + [str(c) for c in cols]]
        idx = self.index.tolist()
        data = {c: self._cols[c].tolist() for c in cols}
        for r in rows:
            table.append(['...'] * (len(cols) + 1) if r is None else [str(idx[r])] + [_cell(data[c][r]) for c in cols])
        w = [_b.max(len(row[j]) for row in table) for j in range(len(table[0]))]
        lines = ['  '.join(cell.rjust(w[j]) for j, cell in enumerate(row)) for row in table]
        return '\n'.join(lines) + f'\n\n[{n} rows x {len(cols)} columns]'

    def info(self):
        print(f'<class DataFrame> {len(self)} rows, {len(self._cols)} columns')
        for k, s in self._cols.items():
            print(f'  {k}: {s.count()} non-null {s.dtype}')

    # -- conversion
    def to_numpy(self, dtype=None, na_value=None, copy=False):
        if not self._cols:
            return vnp.zeros((len(self), 0))
        kinds = {s._kind for s in self._cols.values()}
        if kinds <= {'f', 'i', 'b'} and dtype not in (object, str, 'object', 'str'):
            target = 'float64' if ('f' in kinds or len(kinds) > 1) else ('int64' if kinds == {'i'} else 'bool')
            arrs = [s._v.astype(target) if str(s._v.dtype) != target else s._v for s in self._cols.values()]
            out = vnp.stack(arrs, axis=1) if arrs else vnp.zeros((len(self), 0))
            return out.astype(vnp._dtype_name(dtype)) if dtype is not None else out
        vals = [s.tolist() for s in self._cols.values()]
        flat = [vals[j][i] for i in range(len(self)) for j in range(len(vals))]
        if na_value is not None:
            flat = [na_value if _isna_scalar(v) else v for v in flat]
        out = vnp.ObjectArray(flat, (len(self), len(vals)), 'O')
        return out.astype(dtype) if dtype is not None else out

    @property
    def values(self): return self.to_numpy()

    def __array__(self, dtype=None, copy=None):
        import numpy
        return numpy.asarray(self.to_numpy().tolist(), dtype=dtype)

    def to_dict(self, orient='dict'):
        if orient == 'records':
            names = list(self._cols)
            cols = [self._cols[k].tolist() for k in names]
            return [dict(zip(names, row)) for row in zip(*cols)] if cols else [{} for _ in range(len(self))]
        if orient == 'list':
            return {k: s.tolist() for k, s in self._cols.items()}
        if orient == 'index':
            recs = self.to_dict('records')
            return dict(zip(self.index.tolist(), recs))
        if orient == 'split':
            return {'index': self.index.tolist(), 'columns': list(self._cols), 'data': self.to_numpy().tolist()}
        return {k: s.to_dict() for k, s in self._cols.items()}

    def copy(self, deep=True): return DataFrame._make({k: s.copy() for k, s in self._cols.items()}, self.index)

    def iterrows(self):
        names = list(self._cols)
        cols = [self._cols[k].tolist() for k in names]
        for i, lab in enumerate(self.index.tolist()):
            yield lab, Series([c[i] for c in cols], index=names, name=lab, dtype='object')

    def itertuples(self, index=True, name='Pandas'):
        from collections import namedtuple
        names = list(self._cols)
        safe = [str(n) if str(n).isidentifier() else f'_{i + 1}' for i, n in enumerate(names)]
        T = namedtuple(name, (['Index'] if index else []) + safe, rename=True) if name else None
        cols = [self._cols[k].tolist() for k in names]
        for i, lab in enumerate(self.index.tolist()):
            row = ([lab] if index else []) + [c[i] for c in cols]
            yield T(*row) if T else tuple(row)

    def items(self): return iter(list(self._cols.items()))
    iteritems = items

    # -- column and row access
    def __getitem__(self, key):
        if isinstance(key, (Series, NDArray)) and getattr(key, 'dtype', None) == 'bool':
            return self._rows(*_posarr(key, len(self)))
        if isinstance(key, list) and key and isinstance(key[0], bool):
            return self._rows(*_posarr(key, len(self)))
        if isinstance(key, slice):
            return self._rows(*_posarr(key, len(self)))
        if isinstance(key, (list, tuple, Index, vnp.ObjectArray)) and not (isinstance(key, tuple) and key in self._cols):
            keys = list(key)
            missing = [k for k in keys if k not in self._cols]
            if missing:
                raise KeyError(f'{missing} not in index')
            return DataFrame._make({k: self._cols[k].copy() for k in keys}, self.index)
        try:
            return self._cols[key]
        except (KeyError, TypeError):
            raise KeyError(key) from None

    def __setitem__(self, key, value):
        if isinstance(key, (list, tuple)) and not (isinstance(key, tuple) and key in self._cols):
            if isinstance(value, DataFrame):
                for k, c in zip(key, value._cols):
                    self[k] = value._cols[c]
            else:
                for k in key:
                    self[k] = value
            return
        if isinstance(key, (Series, NDArray)) and getattr(key, 'dtype', None) == 'bool':
            pos = _positions(key, len(self))
            for k in list(self._cols):
                vals = self._cols[k].tolist()
                for i in pos:
                    vals[i] = value
                self._cols[k] = Series(vals, index=self.index, name=k)
            return
        n = len(self.index)
        if isinstance(value, Series):
            s = value.copy() if value.index.equals(self.index) or len(value) != n or (isinstance(value.index, RangeIndex) and isinstance(self.index, RangeIndex)) \
                else value.reindex(self.index.tolist())
            if len(s) != n and self._cols:
                s = value.reindex(self.index.tolist())
        elif isinstance(value, DataFrame):
            s = value._cols[next(iter(value._cols))].copy()
        elif isinstance(value, (list, tuple, NDArray, vnp.ObjectArray, range)) or type(value).__module__ == 'numpy':
            s = Series(list(value) if isinstance(value, range) else value)
        else:
            s = Series([value] * n if self._cols or n else [value])
        if not self._cols and not n:
            self.index = RangeIndex(len(s)) if isinstance(s.index, RangeIndex) else s.index
        if len(s) != len(self.index):
            raise ValueError(f'Length of values ({len(s)}) does not match length of index ({len(self.index)})')
        s.index, s.name = self.index, key
        self._cols[key] = s

    def __delitem__(self, key): del self._cols[key]

    def __getattr__(self, name):
        if name.startswith('_'):
            raise AttributeError(name)
        cols = self.__dict__.get('_cols', {})
        if name in cols:
            return cols[name]
        raise AttributeError(f"'DataFrame' object has no attribute {name!r}")

    def get(self, key, default=None): return self._cols.get(key, default) if not isinstance(key, list) else self[key]
    def pop(self, key): return self._cols.pop(key)

    def insert(self, loc, column, value, allow_duplicates=False):
        self[column] = value
        s = self._cols.pop(column)
        items = list(self._cols.items())
        items.insert(loc, (column, s))
        self._cols = dict(items)

    def _rows(self, pos, ident=False):
        if isinstance(pos, NDArray):
            idx = self.index._takepos(pos, ident)
            return DataFrame._make({k: Series._make(s._takev(pos), s._kind, idx, s.name) for k, s in self._cols.items()}, idx)
        idx = self.index[pos] if not (isinstance(self.index, RangeIndex) and pos == list(range(len(pos)))) else RangeIndex(len(pos))
        idx = idx if isinstance(idx, Index) else Index(idx)
        return DataFrame._make({k: s._take(pos) for k, s in self._cols.items()}, idx)

    @property
    def iloc(self): return _FrameILoc(self)
    @property
    def loc(self): return _FrameLoc(self)
    @property
    def at(self): return _FrameLoc(self)
    @property
    def iat(self): return _FrameILoc(self)

    def head(self, n=5): return self._rows(list(range(_b.min(n, len(self)))) if n >= 0 else list(range(_b.max(0, len(self) + n))))
    def tail(self, n=5): return self._rows(list(range(_b.max(0, len(self) - n), len(self))))

    # -- reshaping
    def rolling(self, window, min_periods=None, center=False, win_type=None, on=None, closed=None, step=None): return _windows().Rolling(self, window, min_periods, center, closed, on)
    def expanding(self, min_periods=1): return _windows().Expanding(self, min_periods)
    def ewm(self, com=None, span=None, halflife=None, alpha=None, min_periods=0, adjust=True, ignore_na=False): return _windows().EWM(self, com, span, halflife, alpha, min_periods, adjust, ignore_na)
    def interpolate(self, method='linear', limit=None, limit_direction=None, limit_area=None, **kw):
        return DataFrame({c: self[c].interpolate(method, limit, limit_direction, limit_area) if self[c].dtype.kind in 'fiub' else self[c] for c in self.columns}, index=self.index)
    def resample(self, rule, closed=None, label=None, on=None, origin='start_day', offset=None, **kw): return _times().Resampler(self, rule, closed, label, on, origin, offset)
    def asfreq(self, freq, fill_value=None): return _times().Resampler(self, freq, 'left', 'left', origin='start', whole=False).asfreq(fill_value)
    def drop(self, labels=None, axis=0, index=None, columns=None, inplace=False, errors='raise'):
        if labels is not None:
            if axis in (1, 'columns'):
                columns = labels
            else:
                index = labels
        out = self
        if columns is not None:
            cols = [columns] if not isinstance(columns, (list, tuple, Index, set)) else list(columns)
            missing = [c for c in cols if c not in self._cols]
            if missing and errors == 'raise':
                raise KeyError(f'{missing} not found in axis')
            out = DataFrame._make({k: s.copy() for k, s in self._cols.items() if k not in cols}, self.index)
        if index is not None:
            labs = set([index] if not isinstance(index, (list, tuple, Index, set)) else list(index))
            keep = [i for i, lab in enumerate(out.index.tolist()) if lab not in labs]
            out = out._rows(keep)
        if inplace:
            self._cols, self.index = out._cols, out.index
            return None
        return out

    def rename(self, columns=None, index=None, mapper=None, axis=None, inplace=False, errors='ignore'):
        if mapper is not None:
            columns = mapper if axis in (1, 'columns') else columns
            index = mapper if axis in (0, 'index', None) and columns is None else index
        out = self.copy()
        if columns is not None:
            f = columns.get if isinstance(columns, dict) else columns
            out._cols = {(f(k, k) if isinstance(columns, dict) else f(k)): s for k, s in out._cols.items()}
            for k, s in out._cols.items():
                s.name = k
        if index is not None:
            f = index.get if isinstance(index, dict) else index
            out.index = Index([(f(i, i) if isinstance(index, dict) else f(i)) for i in out.index.tolist()])
            for s in out._cols.values():
                s.index = out.index
        if inplace:
            self._cols, self.index = out._cols, out.index
            return None
        return out

    def select_dtypes(self, include=None, exclude=None):
        def kinds(spec):
            if spec is None:
                return None
            out = set()
            for t in ([spec] if not isinstance(spec, (list, tuple, set)) else spec):
                name = t if isinstance(t, str) else getattr(t, '__name__', str(t))
                name = {'float64': 'float', 'float32': 'float', 'int64': 'int', 'int32': 'int', 'bool_': 'bool', 'object_': 'object',
                        'str_': 'object', 'str': 'object', 'string': 'object', 'floating': 'float', 'integer': 'int', 'datetime': 'datetime',
                        'datetime64': 'datetime', 'datetime64[ns]': 'datetime', 'category': 'object', 'O': 'object'}.get(name, name)
                out |= {'float', 'int'} if name == 'number' else {name}
            return out
        inc, exc = kinds(include), kinds(exclude)
        tag = {'f': 'float', 'i': 'int', 'b': 'bool', 'O': 'object', 'M': 'datetime'}
        keep = [k for k, s in self._cols.items() if (inc is None or tag[s._kind] in inc) and (exc is None or tag[s._kind] not in exc)]
        return DataFrame._make({k: self._cols[k].copy() for k in keep}, self.index)

    def astype(self, dtype, copy=True, errors='raise'):
        if isinstance(dtype, dict):
            return DataFrame._make({k: (s.astype(dtype[k], errors=errors) if k in dtype else s.copy()) for k, s in self._cols.items()}, self.index)
        return DataFrame._make({k: s.astype(dtype, errors=errors) for k, s in self._cols.items()}, self.index)

    def isna(self): return DataFrame._make({k: s.isna() for k, s in self._cols.items()}, self.index)
    isnull = isna
    def notna(self): return DataFrame._make({k: s.notna() for k, s in self._cols.items()}, self.index)
    notnull = notna

    def fillna(self, value=None, method=None, inplace=False, **kw):
        if isinstance(value, (dict, Series)):
            m = value.to_dict() if isinstance(value, Series) else value
            out = DataFrame._make({k: (s.fillna(m[k]) if k in m else s.copy()) for k, s in self._cols.items()}, self.index)
        else:
            out = DataFrame._make({k: s.fillna(value, method=method) for k, s in self._cols.items()}, self.index)
        if inplace:
            self._cols = out._cols
            return None
        return out

    def ffill(self): return self.fillna(method='ffill')
    def bfill(self): return self.fillna(method='bfill')

    def dropna(self, axis=0, how='any', thresh=None, subset=None, inplace=False):
        if axis in (1, 'columns'):
            keep = [k for k, s in self._cols.items() if (s.count() == len(s) if how == 'any' else s.count() > 0)]
            out = DataFrame._make({k: self._cols[k].copy() for k in keep}, self.index)
        else:
            cols = [self._cols[k] for k in (subset if subset is not None else list(self._cols))] if not isinstance(subset, str) else [self._cols[subset]]
            masks = [c.isna()._v.tolist() for c in cols]
            keep = []
            for i in range(len(self)):
                nas = _b.sum(m[i] for m in masks)
                ok = (len(cols) - nas >= thresh) if thresh is not None else (nas == 0 if how == 'any' else nas < len(cols))
                if ok:
                    keep.append(i)
            out = self._rows(keep)
        if inplace:
            self._cols, self.index = out._cols, out.index
            return None
        return out

    def replace(self, to_replace=None, value=None, regex=False, inplace=False):
        out = DataFrame._make({k: s.replace(to_replace, value) for k, s in self._cols.items()}, self.index)
        if inplace:
            self._cols = out._cols
            return None
        return out

    def query(self, expr, inplace=False, local_dict=None, **kw):
        """Rows where the expression holds, e.g. 'age > 30 and city == "Paris"'. engine and parser are accepted and ignored."""
        import sys
        from vectorphile.pandas._query import evaluate
        f = sys._getframe(1)
        mask = evaluate(self, expr, local_dict if local_dict is not None else {**f.f_globals, **f.f_locals} if '@' in expr else None)
        if not isinstance(mask, Series) or mask._kind != 'b':
            raise ValueError('the query expression must give True or False for every row')
        out = self[mask]
        if inplace:
            self._cols, self.index = out._cols, out.index
            return None
        return out

    def eval(self, expr, local_dict=None, **kw):
        from vectorphile.pandas._query import evaluate
        return evaluate(self, expr, local_dict)

    def duplicated(self, subset=None, keep='first'):
        names = [subset] if isinstance(subset, str) else list(subset) if subset is not None else list(self._cols)
        return _duplicated_series([self._cols[k] for k in names], keep, self.index)

    def drop_duplicates(self, subset=None, keep='first', ignore_index=False, inplace=False):
        out = self[~self.duplicated(subset, keep)]
        if ignore_index:
            out = out.reset_index(drop=True)
        if inplace:
            self._cols, self.index = out._cols, out.index
            return None
        return out

    def sample(self, n=None, frac=None, replace=False, weights=None, random_state=None, axis=None, ignore_index=False):
        rng = vnp.random.default_rng(random_state if not hasattr(random_state, 'choice') else None)
        if hasattr(random_state, 'choice'):
            rng = random_state
        k = n if n is not None else int(round((frac if frac is not None else 1 / _b.max(len(self), 1)) * len(self)))
        if n is None and frac is None:
            k = 1
        w = None
        if weights is not None:
            w = (weights.tolist() if hasattr(weights, 'tolist') else list(weights))
            tot = _b.sum(w)
            w = [x / tot for x in w]
        pos = rng.choice(len(self), size=k, replace=replace, p=w).tolist() if k else []
        out = self._rows(pos)
        return out.reset_index(drop=True) if ignore_index else out

    def sort_values(self, by, ascending=True, na_position='last', ignore_index=False, inplace=False, kind=None, key=None):
        bys = [by] if not isinstance(by, (list, tuple)) else list(by)
        asc = [ascending] * len(bys) if isinstance(ascending, bool) else list(ascending)
        order = list(range(len(self)))
        for b_, a_ in reversed(list(zip(bys, asc))):   # stable sorts from the last key to the first
            vals = (key(self._cols[b_]) if key else self._cols[b_]).tolist()
            ok = [i for i in order if not _isna_scalar(vals[i])]
            na = [i for i in order if _isna_scalar(vals[i])]
            ok = sorted(ok, key=lambda i: vnp._sort_key(vals[i]), reverse=not a_) if a_ else _stable_desc(ok, vals)
            order = ok + na if na_position == 'last' else na + ok
        out = self._rows(order)
        if ignore_index:
            out = out.reset_index(drop=True)
        if inplace:
            self._cols, self.index = out._cols, out.index
            return None
        return out

    def sort_index(self, ascending=True):
        order = sorted(range(len(self)), key=lambda i: vnp._sort_key(self.index[i]), reverse=not ascending)
        return self._rows(order)

    def nlargest(self, n, columns): return self.sort_values(columns, ascending=False).head(n)
    def nsmallest(self, n, columns): return self.sort_values(columns).head(n)

    def reset_index(self, drop=False, inplace=False):
        if drop:
            out = DataFrame._make({k: s.copy() for k, s in self._cols.items()}, RangeIndex(len(self)))
        else:
            name = self.index.name or ('index' if 'index' not in self._cols else 'level_0')
            cols = {name: Series(self.index.tolist())}
            cols.update({k: s.copy() for k, s in self._cols.items()})
            out = DataFrame._make(cols, RangeIndex(len(self)))
        if inplace:
            self._cols, self.index = out._cols, out.index
            return None
        return out

    def set_index(self, keys, drop=True, inplace=False):
        key = keys if not isinstance(keys, list) else keys[0]
        idx = Index(self._cols[key].tolist(), name=key)
        out = DataFrame._make({k: s.copy() for k, s in self._cols.items() if not (drop and k == key)}, idx)
        if inplace:
            self._cols, self.index = out._cols, out.index
            return None
        return out

    def reindex(self, index=None, columns=None, fill_value=_NAN):
        out = self
        if columns is not None:
            out = DataFrame._make({c: (out._cols[c].copy() if c in out._cols else Series([fill_value] * len(out))) for c in columns}, out.index)
        if index is not None:
            pos = out.index.get_indexer(list(index))
            cols = {}
            for k, s in out._cols.items():
                v = s.tolist()
                cols[k] = Series([v[p] if p >= 0 else fill_value for p in pos])
            out = DataFrame._make(cols, Index(list(index)))
        return out

    def transpose(self):
        rows = self.to_numpy().tolist()
        return DataFrame({lab: [r[j] for r in rows] for j, lab in enumerate([])}) if not rows else \
            DataFrame([list(c) for c in zip(*rows)], index=list(self._cols), columns=self.index.tolist())

    def melt(self, id_vars=None, value_vars=None, var_name='variable', value_name='value'):
        ids = [id_vars] if isinstance(id_vars, str) else list(id_vars or [])
        vals = list(value_vars) if value_vars is not None else [c for c in self._cols if c not in ids]
        out = {k: [] for k in ids + [var_name, value_name]}
        for v in vals:
            for k in ids:
                out[k].extend(self._cols[k].tolist())
            out[var_name].extend([v] * len(self))
            out[value_name].extend(self._cols[v].tolist())
        return DataFrame(out)

    # -- computation
    def _numeric(self):
        return [(k, s) for k, s in self._cols.items() if s._kind in 'fib']

    def _reduce(self, name, numeric_only=None, **kw):
        cols = self._numeric() if numeric_only or numeric_only is None and name not in ('count', 'nunique', 'min', 'max') else list(self._cols.items())
        if numeric_only is None and name in ('min', 'max'):
            cols = list(self._cols.items())
        vals = [getattr(s, name)(**kw) for k, s in cols]
        return Series(vals, index=[k for k, _ in cols])

    def sum(self, numeric_only=None, **kw): return self._reduce('sum', numeric_only)
    def mean(self, numeric_only=None, **kw): return self._reduce('mean', True)
    def median(self, numeric_only=None, **kw): return self._reduce('median', True)
    def std(self, ddof=1, numeric_only=None, **kw): return self._reduce('std', True, ddof=ddof)
    def var(self, ddof=1, numeric_only=None, **kw): return self._reduce('var', True, ddof=ddof)
    def min(self, numeric_only=None, **kw): return self._reduce('min', numeric_only)
    def max(self, numeric_only=None, **kw): return self._reduce('max', numeric_only)
    def count(self): return Series([s.count() for s in self._cols.values()], index=list(self._cols))
    def nunique(self, dropna=True): return Series([s.nunique(dropna) for s in self._cols.values()], index=list(self._cols))

    def any(self, axis=0, **kw):
        if axis in (1, 'columns'):
            m = [s._bool().tolist() for s in self._cols.values()]
            return Series([_b.any(r) for r in zip(*m)] if m else [False] * len(self), index=self.index)
        return Series([s.any() for s in self._cols.values()], index=list(self._cols))

    def all(self, axis=0, **kw):
        if axis in (1, 'columns'):
            m = [s._bool().tolist() for s in self._cols.values()]
            return Series([_b.all(r) for r in zip(*m)] if m else [True] * len(self), index=self.index)
        return Series([s.all() for s in self._cols.values()], index=list(self._cols))

    def quantile(self, q=0.5, numeric_only=True):
        cols = self._numeric()
        if isinstance(q, (list, tuple)):
            return DataFrame({k: [s.quantile(x) for x in q] for k, s in cols}, index=list(q))
        return Series([s.quantile(q) for _, s in cols], index=[k for k, _ in cols])

    def corr(self, method='pearson', numeric_only=False, min_periods=1):
        cols = self._numeric() if numeric_only or True else list(self._cols.items())
        names = [k for k, _ in cols]
        k, n = len(cols), len(self)
        vals = [s._v.astype('float64') if s._v.dtype != 'float64' else s._v for _, s in cols]
        if method == 'pearson' and k and n >= 2 and not _b.any(bool((v != v).any()) for v in vals):
            X = vnp.column_stack(vals)                              # no gaps: one centred matmul for every pair
            Xc = X - X.mean(axis=0)
            C = (Xc.T @ Xc).tolist()
            d = [math.sqrt(C[i][i]) for i in range(k)]
            m = [[C[i][j] / (d[i] * d[j]) if d[i] and d[j] else _NAN for j in range(k)] for i in range(k)]
        else:                                                       # pairwise complete rows; each pair once
            m = [[_NAN] * k for _ in range(k)]
            for i in range(k):
                for j in range(i, k):
                    m[i][j] = m[j][i] = cols[i][1].corr(cols[j][1], method)
        return DataFrame({names[j]: [m[i][j] for i in range(k)] for j in range(k)}, index=names)

    def cov(self, numeric_only=True):
        cols = self._numeric()
        names = [k for k, _ in cols]
        return DataFrame({names[j]: [cols[i][1].cov(cols[j][1]) for i in range(len(cols))] for j in range(len(cols))}, index=names)

    def describe(self, include=None):
        num = self._numeric() if include != 'all' else list(self._cols.items())
        if not num:
            num = list(self._cols.items())
        parts = {k: s.describe() for k, s in num}
        idx = list(dict.fromkeys(i for d in parts.values() for i in d.index.tolist()))
        return DataFrame({k: [d.to_dict().get(i, _NAN) for i in idx] for k, d in parts.items()}, index=idx)

    def abs(self): return DataFrame._make({k: s.abs() for k, s in self._cols.items()}, self.index)
    def round(self, decimals=0): return DataFrame._make({k: s.round(decimals) for k, s in self._cols.items()}, self.index)
    def clip(self, lower=None, upper=None): return DataFrame._make({k: s.clip(lower, upper) if s._kind in 'fi' else s.copy() for k, s in self._cols.items()}, self.index)
    def cumsum(self): return DataFrame._make({k: s.cumsum() for k, s in self._numeric()}, self.index)

    def apply(self, func, axis=0, raw=False, result_type=None, args=(), **kw):
        if axis in (1, 'columns'):
            out = [func(row, *args, **kw) for _, row in self.iterrows()]
            if out and _b.all(isinstance(o, Series) for o in out):
                return DataFrame([o.to_dict() for o in out], index=self.index)
            return Series(out, index=self.index)
        res = {k: func(s, *args, **kw) for k, s in self._cols.items()}
        if res and _b.all(isinstance(v, Series) for v in res.values()):
            return DataFrame._make(res, next(iter(res.values())).index)
        return Series(list(res.values()), index=list(res))

    def agg(self, func, axis=0):
        if axis in (1, 'columns'):
            return self.apply(lambda row: func(row.tolist()) if not isinstance(func, str) else getattr(row, func)(), axis=1)
        if isinstance(func, str):
            return getattr(self, func)()
        if isinstance(func, dict):
            return Series({k: self._cols[k].agg(f) for k, f in func.items()})
        return self.apply(func)

    aggregate = agg

    def applymap(self, func): return DataFrame._make({k: s.map(func) for k, s in self._cols.items()}, self.index)
    map = applymap
    def pipe(self, f, *a, **k): return f(self, *a, **k)

    def where(self, cond, other=_NAN):
        cd = cond._cols if isinstance(cond, DataFrame) else None
        out = {}
        for k, s in self._cols.items():
            c = cd[k] if cd is not None else cond
            out[k] = s.where(c, other)
        return DataFrame._make(out, self.index)

    def mask(self, cond, other=_NAN): return self.where(~cond if isinstance(cond, DataFrame) else ~vnp.asarray(cond, dtype=bool), other)

    def __invert__(self): return DataFrame._make({k: ~s for k, s in self._cols.items()}, self.index)
    def _bin(self, other, op):
        if isinstance(other, DataFrame):
            return DataFrame._make({k: op(s, other._cols[k]) for k, s in self._cols.items() if k in other._cols}, self.index)
        return DataFrame._make({k: op(s, other) for k, s in self._cols.items()}, self.index)

    def __add__(self, o): return self._bin(o, lambda a, b: a + b)
    def __sub__(self, o): return self._bin(o, lambda a, b: a - b)
    def __mul__(self, o): return self._bin(o, lambda a, b: a * b)
    def __truediv__(self, o): return self._bin(o, lambda a, b: a / b)
    def __eq__(self, o): return self._bin(o, lambda a, b: a == b)
    def __ne__(self, o): return self._bin(o, lambda a, b: a != b)
    def __lt__(self, o): return self._bin(o, lambda a, b: a < b)
    def __gt__(self, o): return self._bin(o, lambda a, b: a > b)
    def __le__(self, o): return self._bin(o, lambda a, b: a <= b)
    def __ge__(self, o): return self._bin(o, lambda a, b: a >= b)
    def __and__(self, o): return self._bin(o, lambda a, b: a & b)
    def __or__(self, o): return self._bin(o, lambda a, b: a | b)
    __radd__, __rmul__ = __add__, __mul__
    __hash__ = None

    def isin(self, values):
        if isinstance(values, dict):
            return DataFrame._make({k: (s.isin(values[k]) if k in values else Series([False] * len(s))) for k, s in self._cols.items()}, self.index)
        return DataFrame._make({k: s.isin(values) for k, s in self._cols.items()}, self.index)

    def equals(self, other): return isinstance(other, DataFrame) and self.to_dict('list') == other.to_dict('list')

    def groupby(self, by, sort=True, dropna=True, as_index=True):
        return _GroupBy(self, by, sort, dropna, as_index)

    def merge(self, right, how='inner', on=None, left_on=None, right_on=None, suffixes=('_x', '_y')):
        return merge(self, right, how, on, left_on, right_on, suffixes)

    def join(self, other, how='left', lsuffix='', rsuffix=''):
        out = self.copy()
        for k, s in other._cols.items():
            name = k + rsuffix if k in out._cols else k
            out[name] = s.reindex(self.index.tolist())
        return out

    def assign(self, **kw):
        out = self.copy()
        for k, v in kw.items():
            out[k] = v(out) if callable(v) else v
        return out

    def explode(self, column):
        s = self._cols[column]
        rows, vals = [], []
        for i, v in enumerate(s.tolist()):
            for x in (v if isinstance(v, (list, tuple)) else [v]):
                rows.append(i)
                vals.append(x)
        out = self._rows(rows)
        out[column] = Series(vals, index=out.index)
        return out

    # -- writing
    def to_csv(self, path_or_buf=None, sep=',', index=True, header=True, na_rep='', encoding='utf-8', float_format=None, columns=None,
               lineterminator=None, quoting=None):
        from vectorphile.pandas._io import to_csv
        return to_csv(self, path_or_buf, sep, index, header, na_rep, encoding, float_format, columns, lineterminator)

    def to_json(self, path_or_buf=None, orient=None, lines=False, indent=None, force_ascii=True, date_format=None):
        from vectorphile.pandas._io import to_json
        return to_json(self, path_or_buf, orient, lines, indent, force_ascii)

    def to_parquet(self, path, engine='auto', compression='zstd', index=None, **kw):
        from vectorphile.pandas._io import to_parquet
        return to_parquet(self, path, compression, index)

    def to_excel(self, excel_writer, sheet_name='Sheet1', na_rep='', columns=None, header=True, index=True, **kw):
        from vectorphile.pandas._excel import to_excel
        return to_excel(self, excel_writer, sheet_name, na_rep, columns, header, index)

    def to_string(self, index=True): return repr(self)
    def to_records(self, index=True): return [tuple(([i] if index else []) + list(r.values())) for i, r in zip(self.index.tolist(), self.to_dict('records'))]


def _stable_desc(order, vals):
    groups = {}
    for i in order:
        groups.setdefault(vnp._sort_key(vals[i]), []).append(i)
    out = []
    for k in sorted(groups, reverse=True):
        out.extend(groups[k])
    return out


def _cell(v):
    if isinstance(v, float):
        return 'NaN' if v != v else f'{v:.6g}'
    return 'None' if v is None else str(v)


class _FrameILoc:
    def __init__(self, df): self._df = df

    def __getitem__(self, key):
        df = self._df
        rows, cols = (key if isinstance(key, tuple) and len(key) == 2 else (key, slice(None)))
        names = list(df._cols)
        col_single = isinstance(cols, int) or (isinstance(cols, NDArray) and cols.ndim == 0)
        sel = [names[int(cols)]] if col_single else [names[i] for i in _positions(cols, len(names))]
        row_single = isinstance(rows, int) or (isinstance(rows, NDArray) and rows.ndim == 0)
        if row_single:
            r = int(rows)
            r = r + len(df) if r < 0 else r
            if not 0 <= r < len(df):
                raise IndexError('single positional indexer is out-of-bounds')
            if col_single:
                return df._cols[sel[0]].iloc[r]
            return Series([df._cols[k].iloc[r] for k in sel], index=sel, name=df.index[r], dtype='object' if len({df._cols[k]._kind for k in sel}) > 1 else None)
        sub = df._rows(*_posarr(rows, len(df))) if not (isinstance(rows, slice) and rows == slice(None)) else df
        if col_single:
            return sub._cols[sel[0]].copy()
        return DataFrame._make({k: sub._cols[k].copy() for k in sel}, sub.index)

    def __setitem__(self, key, value):
        df = self._df
        rows, cols = (key if isinstance(key, tuple) else (key, slice(None)))
        names = list(df._cols)
        sel = [names[cols]] if isinstance(cols, int) else [names[i] for i in _positions(cols, len(names))]
        pos = [rows] if isinstance(rows, int) else _positions(rows, len(df))
        for k in sel:
            vals = df._cols[k].tolist()
            for i in pos:
                vals[i] = value
            df._cols[k] = Series(vals, index=df.index, name=k)


class _FrameLoc:
    def __init__(self, df): self._df = df

    def _rowpos(self, rows):
        df = self._df
        if isinstance(rows, slice):
            if rows == slice(None):
                return None
            start = df.index.get_loc(rows.start) if rows.start is not None else 0
            stop = df.index.get_loc(rows.stop) + 1 if rows.stop is not None else len(df)
            return list(range(start, stop))
        if isinstance(rows, (Series, NDArray)) and getattr(rows, 'dtype', None) == 'bool' or (isinstance(rows, list) and rows and isinstance(rows[0], bool)):
            return _positions(rows, len(df))
        if isinstance(rows, (list, Index, NDArray, vnp.ObjectArray, Series)):
            labels = list(rows)
            pos = df.index.get_indexer(labels)
            missing = [l for l, p in zip(labels, pos) if p < 0]
            if missing:
                raise KeyError(f'{missing[:3]} not in index')
            return pos
        return df.index.get_loc(rows)

    def __getitem__(self, key):
        df = self._df
        rows, cols = (key if isinstance(key, tuple) and len(key) == 2 else (key, slice(None)))
        pos = self._rowpos(rows)
        if isinstance(cols, slice) and cols == slice(None):
            sel = list(df._cols)
            col_single = False
        elif isinstance(cols, (list, Index, tuple)) or (isinstance(cols, (Series, NDArray)) and getattr(cols, 'dtype', None) == 'bool'):
            sel = [c for c, k in zip(df._cols, cols.tolist())] if getattr(cols, 'dtype', None) == 'bool' else list(cols)
            if getattr(cols, 'dtype', None) == 'bool':
                sel = [c for c, k in zip(df._cols, cols.tolist()) if k]
            col_single = False
        else:
            sel, col_single = [cols], True
        if isinstance(pos, int):
            if col_single:
                return df._cols[sel[0]].iloc[pos]
            return Series([df._cols[k].iloc[pos] for k in sel], index=sel, name=df.index[pos], dtype='object')
        sub = df if pos is None else df._rows(pos)
        if col_single:
            return sub._cols[sel[0]].copy()
        return DataFrame._make({k: sub._cols[k].copy() for k in sel}, sub.index)

    def __setitem__(self, key, value):
        df = self._df
        rows, cols = (key if isinstance(key, tuple) and len(key) == 2 else (key, slice(None)))
        pos = self._rowpos(rows)
        sel = list(df._cols) if isinstance(cols, slice) else ([cols] if not isinstance(cols, (list, tuple)) else list(cols))
        if pos is None:
            for k in sel:
                df[k] = value
            return
        pos = [pos] if isinstance(pos, int) else pos
        vals_in = value.tolist() if hasattr(value, 'tolist') and not isinstance(value, str) else (list(value) if isinstance(value, (list, tuple)) else None)
        for k in sel:
            if k not in df._cols:
                df[k] = [_NAN] * len(df)
            vals = df._cols[k].tolist()
            for j, i in enumerate(pos):
                vals[i] = vals_in[j] if vals_in is not None else value
            df._cols[k] = Series(vals, index=df.index, name=k)


class _GroupBy:
    """df.groupby(keys): .agg/.sum/.mean/.count/.size/.first/.apply and iteration over (key, frame) groups."""

    def __init__(self, df, by, sort=True, dropna=True, as_index=True, column=None):
        self._df, self._by, self._sort, self._dropna, self._as_index, self._col = df, by, sort, dropna, as_index, column
        keys = [by] if not isinstance(by, (list, tuple)) else list(by)
        self._keys = keys
        kv = [(df._cols[k].tolist() if isinstance(k, str) or k in df._cols else (k.tolist() if hasattr(k, 'tolist') else list(k))) for k in keys]
        groups = {}
        for i in range(len(df)):
            key = tuple(v[i] for v in kv)
            if dropna and _b.any(_isna_scalar(x) for x in key):
                continue
            groups.setdefault(key, []).append(i)
        self._groups = dict(sorted(groups.items(), key=lambda kv_: tuple(vnp._sort_key(x) for x in kv_[0]))) if sort else groups

    def __getitem__(self, col):
        return _GroupBy(self._df, self._by, self._sort, self._dropna, self._as_index, col)

    def __iter__(self):
        for key, pos in self._groups.items():
            yield (key[0] if len(key) == 1 else key), self._df._rows(pos)

    @property
    def groups(self): return {(k[0] if len(k) == 1 else k): self._df.index[p].tolist() for k, p in self._groups.items()}
    @property
    def ngroups(self): return len(self._groups)

    def _index(self):
        keys = list(self._groups)
        return Index([k[0] if len(k) == 1 else k for k in keys], name=self._keys[0] if len(self._keys) == 1 and isinstance(self._keys[0], str) else None)

    def _apply(self, fn):
        if self._col is not None:
            cols = [self._col] if not isinstance(self._col, list) else self._col
        else:
            cols = [c for c in self._df._cols if c not in self._keys]
        res = {}
        for c in cols:
            s = self._df._cols[c]
            res[c] = [fn(s._take(pos)) for pos in self._groups.values()]
        idx = self._index()
        if self._col is not None and not isinstance(self._col, list):
            return Series(res[self._col], index=idx, name=self._col)
        out = DataFrame(res, index=idx)
        if not self._as_index:
            out = out.reset_index()
        return out

    def sum(self, numeric_only=False): return self._apply(lambda s: s.sum())
    def mean(self, numeric_only=False): return self._apply(lambda s: s.mean())
    def median(self, numeric_only=False): return self._apply(lambda s: s.median())
    def std(self, ddof=1): return self._apply(lambda s: s.std(ddof))
    def var(self, ddof=1): return self._apply(lambda s: s.var(ddof))
    def min(self): return self._apply(lambda s: s.min())
    def max(self): return self._apply(lambda s: s.max())
    def count(self): return self._apply(lambda s: s.count())
    def nunique(self): return self._apply(lambda s: s.nunique())
    def first(self): return self._apply(lambda s: s.dropna().iloc[0] if s.count() else _NAN)
    def last(self): return self._apply(lambda s: s.dropna().iloc[-1] if s.count() else _NAN)

    def size(self):
        return Series([len(p) for p in self._groups.values()], index=self._index())

    def agg(self, func):
        if isinstance(func, str):
            return getattr(self, func)()
        if isinstance(func, dict):
            out = {k: _GroupBy(self._df, self._by, self._sort, self._dropna, True, k).agg(f) for k, f in func.items()}
            return DataFrame({k: v for k, v in out.items()}, index=self._index())
        if isinstance(func, (list, tuple)):
            return DataFrame({(f if isinstance(f, str) else f.__name__): self.agg(f) for f in func})
        return self._apply(func)

    aggregate = agg

    def apply(self, func):
        out = [func(self._df._rows(pos)) for pos in self._groups.values()]
        if out and _b.all(not isinstance(o, (DataFrame, Series)) for o in out):
            return Series(out, index=self._index())
        if out and _b.all(isinstance(o, DataFrame) for o in out):
            return concat(out)
        return Series(out, index=self._index())

    def transform(self, func):
        s = self._df._cols[self._col]
        vals = [None] * len(self._df)
        for pos in self._groups.values():
            part = s._take(pos)
            r = func(part) if callable(func) else getattr(part, func)()
            rv = r.tolist() if isinstance(r, Series) else [r] * len(pos)
            for i, v in zip(pos, rv):
                vals[i] = v
        return Series(vals, index=self._df.index, name=self._col)


# ===================================================================== module-level functions on frames

def concat(objs, axis=0, ignore_index=False, join='outer', keys=None, sort=False):
    objs = [o for o in objs if o is not None]
    if not objs:
        raise ValueError('No objects to concatenate')
    if axis in (1, 'columns'):
        cols = {}
        index = objs[0].index
        for o in objs:
            if isinstance(o, Series):
                cols[o.name if o.name is not None else len(cols)] = o.reindex(index.tolist()) if not o.index.equals(index) else o.copy()
            else:
                for k, s in o._cols.items():
                    cols[k] = s.reindex(index.tolist()) if not s.index.equals(index) else s.copy()
        return DataFrame._make(cols, index)
    if _b.all(isinstance(o, Series) for o in objs):
        vals, idx = [], []
        for o in objs:
            vals.extend(o.tolist())
            idx.extend(o.index.tolist())
        return Series(vals, index=None if ignore_index else idx, name=objs[0].name)
    frames = [o if isinstance(o, DataFrame) else o.to_frame() for o in objs]
    names = list(dict.fromkeys(k for f in frames for k in f._cols))
    if join == 'inner':
        names = [k for k in names if _b.all(k in f._cols for f in frames)]
    cols = {}
    for k in names:
        vals = []
        for f in frames:
            vals.extend(f._cols[k].tolist() if k in f._cols else [_NAN] * len(f))
        cols[k] = Series(vals)
    if ignore_index:
        index = RangeIndex(_b.sum(len(f) for f in frames))
    else:
        labels = [lab for f in frames for lab in f.index.tolist()]
        index = Index(labels)
    return DataFrame._make(cols, index)


def merge(left, right, how='inner', on=None, left_on=None, right_on=None, suffixes=('_x', '_y')):
    lk = [on] if isinstance(on, str) else list(on) if on is not None else ([left_on] if isinstance(left_on, str) else list(left_on or []))
    rk = [on] if isinstance(on, str) else list(on) if on is not None else ([right_on] if isinstance(right_on, str) else list(right_on or []))
    if not lk:
        lk = rk = [c for c in left._cols if c in right._cols]
    lrows = list(zip(*[left._cols[k].tolist() for k in lk]))
    rrows = list(zip(*[right._cols[k].tolist() for k in rk]))
    rindex = {}
    for j, key in enumerate(rrows):
        rindex.setdefault(key, []).append(j)
    pairs, matched_r = [], set()
    for i, key in enumerate(lrows):
        js = rindex.get(key, [])
        if js:
            for j in js:
                pairs.append((i, j))
                matched_r.add(j)
        elif how in ('left', 'outer'):
            pairs.append((i, None))
    if how in ('right', 'outer'):
        for j in range(len(rrows)):
            if j not in matched_r:
                pairs.append((None, j))
    out = {}
    lcols, rcols = list(left._cols), [c for c in right._cols if not (on is not None and c in rk)]
    for c in lcols:
        name = c + suffixes[0] if c in rcols and c not in lk else c
        lv = left._cols[c].tolist()
        rv = right._cols[rk[lk.index(c)]].tolist() if c in lk and on is not None else None
        out[name] = [lv[i] if i is not None else (rv[j] if rv is not None else _NAN) for i, j in pairs]
    for c in rcols:
        name = c + suffixes[1] if c in lcols else c
        rv = right._cols[c].tolist()
        out[name] = [rv[j] if j is not None else _NAN for i, j in pairs]
    return DataFrame(out)
