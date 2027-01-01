"""vectorphile.pandas and time: windows, steps of the calendar, resampling. The expected values come from pandas 3.1.2 (python tests/test_pandas_time.py writes them, where pandas is installed)"""
import json
import math
import pathlib

FILE = pathlib.Path(__file__).with_name('pandas_time.json')
nan = math.nan
X = [round(1000 + 5 * math.sin(i * 1.7) + (i * 7919 % 13) / 3, 6) for i in range(40)]
G = [nan if i in (3, 4, 17, 30, 31, 32, 33, 39) else v for i, v in enumerate(X)]
STEPS = 'D h 15min W 2W W-MON B 3B MS ME 2ME QS QE YS YE QE-NOV YS-APR QS-FEB YE-JUN -1D'.split()


def plain(v):
    """Anything as lists, numbers and strings"""
    if hasattr(v, 'columns'): return [[str(c), plain(v[c])] for c in v.columns]
    if not hasattr(v, 'tolist') and not isinstance(v, (list, tuple)) and (v is None or v != v): return 'nan'
    if hasattr(v, 'tolist'): r = [plain(x) for x in v.tolist()] if isinstance(v.tolist(), list) else plain(v.tolist()); return [r, [plain(x) for x in v.index.tolist()]] if hasattr(v, 'index') and not callable(v.index) else r
    if isinstance(v, (list, tuple)): return [plain(x) for x in v]
    if hasattr(v, 'isoformat') and hasattr(v, 'year'): return v.isoformat()
    if hasattr(v, 'total_seconds'): return round(v.total_seconds(), 6)
    return v if isinstance(v, (str, bool)) else float(v)


def series(M, v=X, freq='7h', start='2024-01-03 02:00'): return M.Series(v, index=M.date_range(start, periods=len(v), freq=freq))


def cases():
    for t in ('2024-01-02', '2024-01-02 03:04', '2024-01-02T03:04:05.123456', '2024/1/2', '01/02/2024', '20240105', '2024', 'Jan 5, 2024', '5 January 2024 3:04 PM', '2024-03', '13/02/2024', '2024Q3', '2024-01-02T03:04:05Z'): yield 'stamp ' + t, lambda M, t=t: M.Timestamp(t)
    for t in ('1 day', '2h', '1 days 02:03:04', '-1 days +02:00:00', '1h30min', '15min', '00:10:00', '1.5h', '100ms'): yield 'span ' + t, lambda M, t=t: [M.Timedelta(t), str(M.Timedelta(t))]
    for f in ('h', '15min', 'D', '7s'):
        for m in ('floor', 'ceil', 'round'): yield f'{m} {f}', lambda M, f=f, m=m: getattr(M.Timestamp('2024-05-06 07:08:31.5'), m)(f)
    for f in STEPS:
        for s in ('2024-01-31 05:00', '2024-01-01'): yield f'range {f} {s}', lambda M, f=f, s=s: [M.date_range(s, periods=6, freq=f), M.date_range(end=s, periods=4, freq=f)]
    for i in ('left', 'right', 'neither', 'both'): yield 'inclusive ' + i, lambda M, i=i: M.date_range('2024-01-01', '2024-01-05', inclusive=i)
    for n, v in (('x', X), ('gaps', G), ('flat', [3.3] * 9 + X[:9])):
        for w, k in ((1, {}), (5, {}), (5, {'min_periods': 1}), (6, {'center': True}), (7, {'closed': 'left'}), (7, {'closed': 'both', 'min_periods': 3}), (30, {'min_periods': 1})):
            for f in 'sum mean var std min max median count skew kurt sem'.split(): yield f'rolling {n} {w} {k} {f}', lambda M, v=v, w=w, k=k, f=f: getattr(M.Series(v).rolling(w, **k), f)()
            yield f'rolling {n} {w} {k} quantile', lambda M, v=v, w=w, k=k: M.Series(v).rolling(w, **k).quantile(0.3)
            if w > 1: yield f'rolling {n} {w} {k} corr', lambda M, v=v, w=w, k=k: M.Series(v).rolling(w, **k).corr(M.Series(X[:len(v)][::-1]))
        for f in ('sum', 'std', 'median', 'max'): yield f'expanding {n} {f}', lambda M, v=v, f=f: getattr(M.Series(v).expanding(3), f)()
        for k in ({'span': 5}, {'alpha': 0.3, 'adjust': False}, {'halflife': 2, 'min_periods': 4}, {'com': 3, 'ignore_na': True}):
            for f in ('mean', 'var', 'std'): yield f'ewm {n} {k} {f}', lambda M, v=v, k=k, f=f: getattr(M.Series(v).ewm(**k), f)()
    for r in ('D', '2D', '5h', 'W', '2W', 'W-WED', 'MS', 'ME', '2ME', 'QS', 'YE', 'B', '2B', '90min'):
        for f in ('sum', 'mean', 'count', 'first', 'last', 'std', 'size'): yield f'resample {r} {f}', lambda M, r=r, f=f: getattr(series(M, G).resample(r), f)()
        for k in ({'closed': 'right'}, {'label': 'right'}): yield f'resample {r} {k}', lambda M, r=r, k=k: series(M).resample(r, **k).sum()
    for r in ('3h', 'D'):
        for f in ('ffill', 'bfill', 'asfreq', 'interpolate'): yield f'fill {r} {f}', lambda M, r=r, f=f: getattr(series(M).resample(r), f)()
    for f in ('D', 'B', 'W', 'ME', '14h'): yield 'asfreq ' + f, lambda M, f=f: series(M).asfreq(f)
    yield 'ohlc', lambda M: series(M).resample('D').ohlc()
    yield 'column', lambda M: M.DataFrame({'t': M.date_range('2024-01-01', periods=20, freq='9h'), 'a': X[:20], 'b': G[:20]}).resample('D', on='t').agg({'a': 'sum', 'b': 'mean'})
    for w in ('1D', '30h'):
        for c in (None, 'left', 'both', 'neither'): yield f'rolling {w} {c}', lambda M, w=w, c=c: series(M, G).rolling(w, closed=c).mean()
    for k in ({}, {'limit': 1}, {'limit': 2, 'limit_direction': 'both'}, {'limit_direction': 'backward'}, {'limit_area': 'inside'}, {'method': 'nearest'}, {'method': 'cubic'}, {'method': 'pchip'}, {'method': 'quadratic'}): yield f'interpolate {k}', lambda M, k=k: M.Series([nan] + G[1:]).interpolate(**k)


def same(a, b):
    if isinstance(a, list) and isinstance(b, list): return len(a) == len(b) and all(map(same, a, b))
    if isinstance(a, float) and isinstance(b, float): return abs(a - b) <= 1e-7 * max(1, abs(a))
    return a == b


def test_like_pandas():
    import vectorphile.pandas as P
    want, wrong = json.loads(FILE.read_text(encoding='utf8')), []
    for name, f in cases():
        got = json.loads(json.dumps(plain(f(P))))
        if not same(want[name], got): wrong.append((name, str(want[name])[:200], str(got)[:200]))
    assert not wrong, wrong[:3]


def test_refused():
    import pytest
    import vectorphile.pandas as P
    for f in (lambda: P.Timestamp('rubbish'), lambda: P.Timestamp('2024-13-01'), lambda: P.date_range('2024-01-01', periods=3, freq='0D'), lambda: P.date_range('2024-01-01'), lambda: P.Series([1.0]).rolling(2, min_periods=3).sum(), lambda: P.Series([1.0]).ewm(span=2, com=1)):
        with pytest.raises(ValueError): f()
    with pytest.raises(TypeError): P.Series([1.0, 2.0]).resample('D')


def test_values_that_stay():
    import copy, datetime, pickle
    import vectorphile.pandas as P
    t, d = P.Timestamp('2024-01-02 03:00'), P.Timedelta('1D')
    assert pickle.loads(pickle.dumps([t, d])) == [t, d] and copy.deepcopy(t) == t and type(t + d) is P.Timestamp and type((t + d) - t) is P.Timedelta and isinstance(datetime.datetime.now(), P.Timestamp)


if __name__ == '__main__':
    import warnings
    import pandas
    warnings.simplefilter('ignore'); FILE.write_text(json.dumps({n: plain(f(pandas)) for n, f in cases()}, separators=(',', ':')), encoding='utf8')
