"""Dates (datetime64, timedelta64, business days), structured arrays and np.matrix behave as NumPy's: every case in
numpy_dates_records.json is an expression with the value NumPy 2.6.0 gave for it."""
import datetime  # noqa: F401  (used by the expressions)
import json
import os

import pytest

import vectorphile.numpy as np
import vectorphile.numpy.lib.recfunctions  # noqa: F401

with open(os.path.join(os.path.dirname(__file__), 'numpy_dates_records.json')) as _f:
    CASES = json.load(_f)


def enc(v):
    if isinstance(v, (datetime.datetime, datetime.date, datetime.timedelta)):
        return type(v).__name__ + ':' + str(v)
    if isinstance(v, bytes):
        return v.hex()
    if isinstance(v, dict):
        return {str(k): enc(x) for k, x in v.items()}
    if isinstance(v, (tuple, list)):
        return [enc(x) for x in v]
    if isinstance(v, (np.datetime64, np.timedelta64)):
        return [str(v.dtype), str(v)]
    dt = getattr(v, 'dtype', None)
    if dt is not None and getattr(dt, 'kind', '') in ('M', 'm') and hasattr(v, 'astype'):
        return [str(dt), list(v.shape), v.astype('int64').reshape(-1).tolist()]
    if hasattr(v, 'tolist'):
        return enc(v.tolist())
    if isinstance(v, bool):
        return bool(v)
    if isinstance(v, float):
        return round(v, 12) if v == v else 'nan'
    if isinstance(v, int):
        return int(v)
    if isinstance(v, np.dtype):
        return str(v)
    return repr(v) if not isinstance(v, str) else v


@pytest.mark.parametrize('expr', sorted(CASES))
def test_same_as_numpy(expr):
    assert enc(eval(expr)) == CASES[expr]


def test_there_are_enough_cases():
    assert len(CASES) > 300


def test_errors():
    with pytest.raises(TypeError):
        np.datetime64('2024-01-01') + np.timedelta64(1, 'M')          # a month has no fixed length in days
    with pytest.raises(TypeError):
        np.datetime64('2024-01-01') + np.datetime64('2024-01-02')
    with pytest.raises(ValueError):
        np.datetime64('2024-02-30')
    with pytest.raises(ValueError):
        np.datetime64(5)
    with pytest.raises(ValueError):
        np.busday_offset('2024-01-06', 1)                            # a Saturday, and roll='raise'
    with pytest.raises(ValueError):
        np.matrix(np.zeros((2, 2, 2)))
    with pytest.raises(KeyError):
        np.zeros(2, dtype=[('a', 'i4')])['b']
    with pytest.raises(ValueError):
        np.dtype([('a', 'i4'), ('a', 'f8')])


def test_pickle_and_copy():
    import copy
    import pickle
    d = np.datetime64('2024-02-29T10:30')
    assert pickle.loads(pickle.dumps(d)) == d
    t = np.timedelta64(90, 'm')
    assert pickle.loads(pickle.dumps(t)) == t
    a = np.array(['2024-01-01', 'NaT'], dtype='datetime64[D]')
    b = copy.deepcopy(a)
    b[0] = '2025-01-01'
    assert str(a[0]) == '2024-01-01' and str(b[0]) == '2025-01-01'


def test_fields_are_views():
    r = np.zeros(3, dtype=[('x', 'f8'), ('n', 'i8')])
    r['x'][1] = 2.5
    r['n'] += 4
    assert r.tolist() == [(0.0, 4), (2.5, 4), (0.0, 4)]
    r[2] = (9.0, 1)
    assert r[2].item() == (9.0, 1) and r['x'].tolist() == [0.0, 2.5, 9.0]


def test_dates_keep_their_speed():
    import time
    a = np.arange('2000-01-01', '2100-01-01', dtype='datetime64[h]')
    t0 = time.perf_counter()
    b = (a + np.timedelta64(30, 'm')).astype('datetime64[D]')
    d = np.diff(a)
    took = time.perf_counter() - t0
    assert a.size == 876600 and str(b[-1]) == '2099-12-31' and int(d.astype('int64').sum()) == a.size - 1
    assert took < 2.0
