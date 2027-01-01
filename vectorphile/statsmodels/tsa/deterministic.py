"""Columns that depend only on time: a constant, time trends, seasonal dummies and Fourier terms (statsmodels.tsa.deterministic)"""
import math

import vectorphile.numpy as np

__all__ = ['DeterministicTerm', 'TimeTrend', 'Seasonality', 'Fourier', 'DeterministicProcess']


def _frame(values, columns, index):
    import vectorphile.pandas as pd
    return pd.DataFrame({c: values[:, j].tolist() for j, c in enumerate(columns)}, index=list(index)) if len(columns) else pd.DataFrame({}, index=list(index))


class DeterministicTerm:
    """One group of such columns: in_sample(index) for the data, out_of_sample(steps, index) for what follows it"""
    _is_dummy = False
    @property
    def is_dummy(self): return self._is_dummy
    def _key(self): return (type(self).__name__,)
    def __eq__(self, other): return isinstance(other, DeterministicTerm) and self._key() == other._key()
    def __hash__(self): return hash(self._key())
    def __repr__(self): return '%s(%s)' % (type(self).__name__, ', '.join('%s=%r' % kv for kv in self._repr_items()))
    def _repr_items(self): return []
    def in_sample(self, index): return _frame(self._values(0, len(index)), self._columns, index)
    def out_of_sample(self, steps, index, forecast_index=None):
        n = len(index)
        return _frame(self._values(n, n + steps), self._columns, forecast_index if forecast_index is not None else range(n, n + steps))


class TimeTrend(DeterministicTerm):
    """A constant and powers of time 1, 2, 3, ..."""
    _names = {1: 'trend', 2: 'trend_squared', 3: 'trend_cubed'}
    def __init__(self, constant=True, order=0): self._constant, self._order = bool(constant), int(order)
    @classmethod
    def from_string(cls, trend): return cls('c' in trend, 0 if trend in ('n', 'c') else (2 if trend == 'ctt' else 1))
    @property
    def constant(self): return self._constant
    @property
    def order(self): return self._order
    def _key(self): return ('TimeTrend', self._constant, self._order)
    def _repr_items(self): return [('constant', self._constant), ('order', self._order)]
    @property
    def _columns(self): return (['const'] if self._constant else []) + [self._names.get(k, 'trend**%d' % k) for k in range(1, self._order + 1)]
    def _values(self, start, stop):
        t = np.arange(start + 1, stop + 1, dtype='float64')
        cols = ([np.ones(stop - start)] if self._constant else []) + [t ** k for k in range(1, self._order + 1)]
        return np.column_stack(cols) if cols else np.zeros((stop - start, 0))


class Seasonality(DeterministicTerm):
    """One column of zeros and ones for each season"""
    _is_dummy = True
    def __init__(self, period, initial_period=1):
        self._period, self._initial_period = int(period), int(initial_period)
        if self._period < 2: raise ValueError('period must be >= 2')
        if not 1 <= self._initial_period <= self._period: raise ValueError('initial_period must be in {1, 2, ..., period}')
    @property
    def period(self): return self._period
    @property
    def initial_period(self): return self._initial_period
    def _key(self): return ('Seasonality', self._period, self._initial_period)
    def _repr_items(self): return [('period', self._period)]
    @property
    def _columns(self): return ['s(%d,%d)' % (i, self._period) for i in range(1, self._period + 1)]
    def _values(self, start, stop):
        out = np.zeros((stop - start, self._period))
        for i, t in enumerate(range(start, stop)): out[i, (t + self._initial_period - 1) % self._period] = 1.0
        return out


class Fourier(DeterministicTerm):
    """Pairs of sine and cosine columns with a period that need not be a whole number"""
    def __init__(self, period, order):
        self._period, self._order = float(period), int(order)
        if 2 * self._order > self._period: raise ValueError('2 * order must be <= period')
    @property
    def period(self): return self._period
    @property
    def order(self): return self._order
    def _key(self): return ('Fourier', self._period, self._order)
    def _repr_items(self): return [('period', self._period), ('order', self._order)]
    @property
    def _columns(self):
        period = '%d' % self._period if self._period == int(self._period) else '%.2f' % self._period
        return ['%s(%d,%s)' % (f, i, period) for i in range(1, self._order + 1) for f in ('sin', 'cos')]
    def _values(self, start, stop):
        locs = 2 * math.pi * np.arange(start, stop, dtype='float64') / self._period
        return np.column_stack([f((i + 1) * locs) for i in range(self._order) for f in (np.sin, np.cos)])


class DeterministicProcess:
    """Several terms side by side, without the columns that would repeat the constant"""

    def __init__(self, index, *, period=None, constant=False, order=0, seasonal=False, fourier=0, additional_terms=(), drop=False):
        self._index = list(index) if not hasattr(index, 'tolist') else index.tolist(); self._terms = []; self._drop = bool(drop)
        if seasonal and fourier: raise ValueError('seasonal and fourier can be initialized through the constructor since these will be necessarily perfectly collinear. Instead, you can pass additional components using the additional_terms input.')
        if (seasonal or fourier) and period is None: raise ValueError('period is required when seasonal or fourier is used and the index has no frequency')
        if constant or order: self._terms.append(TimeTrend(constant, order))
        if seasonal: self._terms.append(Seasonality(int(period)))
        elif fourier: self._terms.append(Fourier(float(period), order=fourier))
        for term in additional_terms:
            if not isinstance(term, DeterministicTerm): raise TypeError('All additional terms must be instances of subsclasses of DeterministicTerm')
            if term in self._terms: raise ValueError('One or more terms in additional_terms has been added through the parameters of the constructor. Terms must be unique.')
            self._terms.append(term)
        self._period, self._keep = period, None

    @property
    def index(self): return self._index
    @property
    def terms(self): return list(self._terms)

    def _table(self, start, stop):
        """(values, names) for the rows start..stop-1, with the first dummy of a group dropped when there is a constant"""
        has_const = any(isinstance(t, TimeTrend) and t.constant for t in self._terms); blocks, names = [], []
        for term in self._terms:
            v, c = term._values(start, stop), list(term._columns)
            if term.is_dummy and has_const: v, c = v[:, 1:], c[1:]
            if term.is_dummy and not has_const: has_const = True
            blocks.append(v); names += c
        return (np.column_stack(blocks) if blocks else np.zeros((stop - start, 0))), names

    def _columns_kept(self):
        if self._keep is None:
            v, names = self._table(0, len(self._index)); keep = list(range(len(names)))
            if v.shape[1]:
                zero = np.all(v == 0, axis=0).tolist(); const = (np.max(v, axis=0) == np.min(v, axis=0)).tolist(); seen = False; kept = []
                for j in keep:
                    if zero[j]: continue
                    if const[j]:
                        if seen: continue
                        seen = True
                    kept.append(j)
                keep = kept
                if self._drop and keep:
                    chosen = []
                    for j in keep:
                        if int(np.linalg.matrix_rank(v[:, chosen + [j]])) > len(chosen): chosen.append(j)
                    keep = chosen
            self._keep = keep
        return self._keep

    def in_sample(self):
        v, names = self._table(0, len(self._index)); keep = self._columns_kept()
        return _frame(v[:, keep] if keep else np.zeros((v.shape[0], 0)), [names[j] for j in keep], self._index)

    def out_of_sample(self, steps, forecast_index=None):
        n = len(self._index); v, names = self._table(n, n + steps); keep = self._columns_kept()
        return _frame(v[:, keep] if keep else np.zeros((steps, 0)), [names[j] for j in keep], forecast_index if forecast_index is not None else range(n, n + steps))

    def range(self, start, stop):
        """The columns for the rows start..stop, both included, inside or beyond the data"""
        v, names = self._table(int(start), int(stop) + 1); keep = self._columns_kept()
        return _frame(v[:, keep] if keep else np.zeros((v.shape[0], 0)), [names[j] for j in keep], range(int(start), int(stop) + 1))

    def apply(self, index): return DeterministicProcess(index, additional_terms=tuple(self._terms), drop=self._drop)
    def __str__(self): return 'DeterministicProcess(%s)' % ', '.join(repr(t) for t in self._terms)
    __repr__ = __str__
