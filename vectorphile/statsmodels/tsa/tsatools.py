"""Lags, trends and detrending (statsmodels.tsa.tsatools)"""
from typing import NamedTuple

import vectorphile.numpy as np

from ..tools.tools import _is_frame, _is_series, asfloat


class LagmatResult(NamedTuple):
    lags: object
    leads: object


def lagmat(x, maxlag, trim='forward', original='ex', use_pandas=False, *, result_object=None):
    """The lagged values of x side by side: the columns are lag 1, lag 2, ... (lag 0 first with original='in').

    trim: 'forward' drops the rows after the data ends, 'backward' the rows before all lags exist, 'both' both, 'none' neither.
    original: 'ex' leaves x out, 'in' puts it first, 'sep' returns (lags, x)."""
    x = asfloat(x)
    if x.ndim == 1: x = x[:, None]
    nobs, nvar = x.shape; maxlag = int(maxlag)
    if original not in ('ex', 'sep', 'in'): raise ValueError("original must be 'ex', 'sep' or 'in'")
    drop = nvar if original in ('ex', 'sep') else 0
    if maxlag >= nobs: raise ValueError('maxlag should be < nobs')
    lm = np.zeros((nobs + maxlag, nvar * (maxlag + 1)))
    for k in range(maxlag + 1): lm[maxlag - k:nobs + maxlag - k, nvar * (maxlag - k):nvar * (maxlag - k + 1)] = x
    t = (trim or 'none').lower()
    if t not in ('none', 'forward', 'backward', 'both'): raise ValueError('trim option not valid')
    start = maxlag if t in ('backward', 'both') else 0; stop = lm.shape[0] if t in ('none', 'backward') else nobs
    lags = lm[start:stop, drop:]
    if original == 'sep': return LagmatResult(lags, lm[start:stop, :drop])
    return lags


def lagmat2ds(x, maxlag0, maxlagex=None, dropex=0, trim='forward', use_pandas=False):
    """Lags 0..maxlag0 of the first column, then lags dropex..maxlagex of each other column"""
    x = asfloat(x)
    if x.ndim == 1: x = x[:, None]
    if x.ndim != 2: raise ValueError('Only supports 1 and 2-dimensional data.')
    maxlagex = maxlag0 if maxlagex is None else maxlagex; maxlag = max(maxlag0, maxlagex)
    parts = [lagmat(x[:, 0], maxlag, trim=trim, original='in')[:, :maxlag0 + 1]]
    for k in range(1, x.shape[1]): parts.append(lagmat(x[:, k], maxlag, trim=trim, original='in')[:, dropex:maxlagex + 1])
    return np.column_stack(parts)


def add_trend(x, trend='c', prepend=False, has_constant='skip'):
    """x with a constant ('c'), a time trend 1, 2, ... ('t'), both ('ct') or those and the squared trend ('ctt')"""
    if trend not in ('n', 'c', 't', 'ct', 'ctt'): raise ValueError("trend must be one of 'n', 'c', 't', 'ct', 'ctt'")
    if has_constant not in ('raise', 'add', 'skip'): raise ValueError("has_constant must be 'raise', 'add' or 'skip'")
    table = _is_frame(x) or _is_series(x)
    if table:
        import vectorphile.pandas as pd
        frame = x if _is_frame(x) else pd.DataFrame({x.name if x.name is not None else 0: x}); values = asfloat(frame)
    else: values = asfloat(x)
    if trend == 'n': return x if table else values.copy()
    nobs = values.shape[0]; t = np.arange(1, nobs + 1, dtype='float64')
    columns = {'c': ['const'], 't': ['trend'], 'ct': ['const', 'trend'], 'ctt': ['const', 'trend', 'trend_squared']}[trend]
    arrays = {'const': np.ones(nobs), 'trend': t, 'trend_squared': t ** 2}
    if 'c' in trend:
        v2 = values if values.ndim == 2 else values[:, None]
        is_const = (np.max(v2, axis=0) == np.min(v2, axis=0)) & (v2[0] != 0)
        if bool(np.any(is_const)):
            if has_constant == 'raise':
                raise ValueError("x contains one or more constant columns. Column(s) %s are constant. Adding a constant with trend='%s' is not allowed." % (', '.join(str(i) for i in np.where(is_const)[0].tolist()), trend))
            if has_constant == 'skip': columns = columns[1:]
    if table:
        new = {c: pd.Series(arrays[c], index=frame.index) for c in columns}; old = {c: frame[c] for c in frame.columns}
        return pd.DataFrame({**new, **old} if prepend else {**old, **new})
    trendarr = [arrays[c] for c in columns]
    return np.column_stack(trendarr + [values] if prepend else [values] + trendarr)


def detrend(x, order=1, axis=0):
    """x minus its fitted polynomial trend of this order (0: minus its mean)"""
    x = asfloat(x); flip = x.ndim == 2 and int(axis) == 1
    if x.ndim > 2: raise NotImplementedError('x.ndim > 2 is not implemented until it is needed')
    if flip: x = x.T
    nobs = x.shape[0]
    if order == 0: resid = x - np.mean(x, axis=0)
    else:
        t = np.arange(float(nobs)); trends = np.column_stack([t ** p for p in range(order, -1, -1)])
        resid = x - trends @ (np.linalg.pinv(trends) @ x)
    return resid.T if flip else resid


def add_lag(x, col=None, lags=1, drop=False, insert=True):
    """x with lagged copies of one of its columns put after that column; the first `lags` rows are dropped"""
    x = asfloat(x)
    if x.ndim == 1: x = x[:, None]
    col = 0 if col is None else col; contemp = x[:, col]; ins = col + 1 if insert is True else (x.shape[1] if insert is False else int(insert))
    ins = min(ins, x.shape[1]); ndlags = lagmat(contemp, maxlag=lags, trim='Both'); first, last = x[lags:, :ins], x[lags:, ins:]
    if drop: first = np.column_stack([first[:, i] for i in range(first.shape[1]) if i != col]) if first.shape[1] > 1 else first[:, :0]
    return np.column_stack([first, ndlags, last])


def unintegrate_levels(x, d):
    """The starting levels that unintegrate needs: the last value of x and of its first d - 1 differences"""
    x = asfloat(x)[:d]
    return np.asarray([float(np.diff(x, d - i)[0]) if d - i > 0 else float(x[0]) for i in range(d, 0, -1)])


def unintegrate(x, levels):
    """The series whose differences are x, given its starting levels (highest difference first)"""
    x, levels = asfloat(x), list(np.atleast_1d(asfloat(levels)).tolist())
    while len(levels) > 1:
        x0 = levels.pop(-1); x = np.cumsum(np.concatenate([np.asarray([x0]), x]))
    x0 = levels[0]
    return np.cumsum(np.concatenate([np.asarray([x0]), x]))


def freq_to_period(freq):
    """The number of observations in a year for a pandas frequency name"""
    f = str(freq).upper().split('-')[0]; f = f.lstrip('0123456789')
    table = {'A': 1, 'Y': 1, 'YE': 1, 'YS': 1, 'AS': 1, 'BA': 1, 'BY': 1, 'Q': 4, 'QE': 4, 'QS': 4, 'BQ': 4, 'M': 12, 'ME': 12, 'MS': 12, 'BM': 12, 'W': 52, 'D': 7, 'B': 5, 'H': 24}
    if f not in table: raise ValueError('freq %s not understood. Please report if you think this is in error.' % freq)
    return table[f]
