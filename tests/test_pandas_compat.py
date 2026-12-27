"""vectorphile.pandas and the C kernels under it (hash_rows, kth_f64, argsort_rows, rle_hybrid, snappy_decompress)."""
import array
import math

import numpy as np
import pytest

import vectorphile.numpy as vnp
import vectorphile.pandas as pd
from vectorphile._core import _vp_core as C
from vectorphile._core import ndarray as N
from vectorphile.io import parquet as P

nan = float('nan')


def clean(vals):
    return [None if v is None or v != v else v for v in vals]


@pytest.mark.parametrize('dtype', ['float64', 'float32', 'int64', 'int32', 'int16', 'int8', 'uint8', 'uint16', 'uint32', 'uint64'])
@pytest.mark.parametrize('n', [1, 63, 64, 1000])
def test_argsort_is_stable_both_ways(dtype, n):
    x = np.random.default_rng(n).integers(0, 9, n).astype(dtype)
    if dtype.startswith('float'):
        x[::7], x[3::11], x[5::13] = np.nan, -0.0, np.inf
    a = N.from_numpy(x)
    assert a.argsort().tolist() == np.argsort(x, kind='stable').tolist()
    y = x.astype('float64')
    isnan = np.isnan(y)
    assert a.argsort(descending=True).tolist() == np.lexsort((np.where(isnan, 0, -y), ~isnan)).tolist()


def test_quantiles_match_numpy():
    rng = np.random.default_rng(0)
    for x in (rng.standard_normal(500), rng.integers(0, 4, 300).astype(float), np.arange(200.), np.full(100, 2.0)):
        for m in ('linear', 'lower', 'higher', 'nearest', 'midpoint'):
            q = [0, .1, .25, .5, .9, 1]
            assert np.allclose(vnp.quantile(vnp.array(x.tolist()), q, method=m).tolist(), np.quantile(x, q, method=m))
    assert math.isnan(vnp.median(vnp.array([nan] + [1.0] * 100)))


def test_duplicated_rows():
    df = pd.DataFrame({'a': [1.0, nan, 1.0, nan, -0.0, 0.0], 'b': [1, 2, 1, 2, 3, 3]})
    assert df.duplicated().tolist() == [False, False, True, True, False, True]
    assert df.duplicated(keep='last').tolist() == [True, True, False, False, True, False]
    assert df.duplicated(keep=False).tolist() == [True] * 6
    df['t'] = ['x', None, 'x', None, 'y', 'z']
    assert df.duplicated().tolist() == [False, False, True, True, False, False]


def test_counts_unique_nunique():
    s = pd.Series([2.0, nan, 1.0, 2.0, nan, 3.0, 1.0])
    vc = s.value_counts()
    assert (vc.index.tolist(), vc.tolist()) == ([2.0, 1.0, 3.0], [2, 2, 1])
    assert clean(s.value_counts(dropna=False).index.tolist()) == [2.0, None, 1.0, 3.0]
    assert clean(s.unique().tolist()) == [2.0, None, 1.0, 3.0]
    assert (s.nunique(), s.nunique(dropna=False)) == (3, 4)
    t = pd.Series(['b', None, 'a', 'b'])
    assert (t.value_counts().index.tolist(), t.value_counts().tolist()) == (['b', 'a'], [2, 1])
    assert (t.nunique(), t.nunique(dropna=False), t.isna().tolist()) == (2, 3, [False, True, False, False])
    assert pd.Series(['a', 'bbb', '']).str.len().tolist() == [1, 3, 0]


def test_row_selection_keeps_labels():
    df = pd.DataFrame({'x': [1.0, nan, 3.0, 4.0], 't': ['a', 'b', 'c', 'd']})
    kept = df[df['x'].notna()]
    assert (kept.index.tolist(), kept['x'].tolist(), kept['t'].tolist()) == ([0, 2, 3], [1.0, 3.0, 4.0], ['a', 'c', 'd'])
    assert kept['x'].loc[2] == 3.0 and kept['x'].iloc[1] == 3.0
    assert kept[kept['x'] > 3]['t'].index.tolist() == [3]
    assert df.iloc[1:3].index.tolist() == [1, 2] and df.iloc[[3, 0]]['t'].tolist() == ['d', 'a']
    assert (df['x'].head(-1).tolist()[2], df['x'].tail(2).index.tolist()) == (3.0, [2, 3])


def test_numeric_astype():
    assert pd.Series([1.9, -1.9]).astype(int).tolist() == [1, -1]
    for bad in (nan, math.inf):
        with pytest.raises(ValueError):
            pd.Series([1.0, bad]).astype(int)


def test_corr():
    x = np.random.default_rng(0).standard_normal((50, 3))
    df = pd.DataFrame({k: x[:, i].tolist() for i, k in enumerate('abc')})
    assert np.allclose(df.corr().to_numpy().tolist(), np.corrcoef(x.T))
    df['k'] = 1.0
    assert math.isnan(df.corr()['k'].iloc[3])                       # a constant column correlates with nothing, itself included


def test_rle_hybrid_matches_python_and_survives_junk():
    rng = np.random.default_rng(0)
    for _ in range(500):
        buf, w, n = rng.integers(0, 256, rng.integers(0, 80), dtype='uint8').tobytes(), int(rng.integers(0, 20)), int(rng.integers(0, 100))
        out = array.array('i', bytes(4 * n))
        try:
            k, _ = C.rle_hybrid(buf, 0, len(buf), w, n, out)
            want = P._rle_hybrid(buf, 0, len(buf), w, n)[0]
        except (ValueError, IndexError):
            continue
        assert out[:k].tolist() == want


def test_snappy():
    assert C.snappy_decompress(b'\x0b\x08abc\x11\x03') == b'abcabcabcab'   # a literal, then a copy that overlaps itself
    for bad in (b'', b'\x05', b'\xff\xff\xff\xff\x0f\x00a', b'\x04\x01\x09', b'\x03\x08ab'):
        with pytest.raises(ValueError):
            C.snappy_decompress(bad)


def test_text_dtype_and_missing_text():
    s = pd.Series(['1', None])
    assert s.dtype != object and str(s.dtype) == 'str' and s.dtype.kind == 'O' and pd.api.types.is_string_dtype(s)
    assert pd.Series(['1', 2]).dtype == object and not pd.api.types.is_object_dtype(s)
    assert pd.Series([1.0, nan]).astype(str).tolist() == ['1.0', None]          # missing stays missing (pandas 3)


def test_query():
    df = pd.DataFrame({'age': [20, 35, nan, 50], 'city': ['Paris', 'Lyon', None, 'Paris'], 'vip': [True, False, True, False], 'a b': [1, 2, 3, 4]})
    lim = 30
    for q, rows in {'age > 30 and city == "Paris"': [3], 'age > 30 & city == "Paris" | vip': [0, 2, 3], 'not vip': [1, 3], '20 < age <= 35': [1], 'city in ["Lyon"]': [1],
                    'city == ["Lyon", "Paris"]': [0, 1, 3], 'city not in ["Lyon"]': [0, 2, 3], '`a b` * 2 >= 6': [2, 3], 'age > @lim': [1, 3], 'age > age.mean()': [3],
                    'city.str.startswith("P")': [0, 3], 'index > 2': [3], 'city != "& | `x`"': [0, 1, 2, 3]}.items():
        assert df.query(q, engine='python').index.tolist() == rows, q
    for bad in ('__import__("os")', 'city.__class__', 'city.to_csv("x")', 'open("x")', 'age.map(1)', '(lambda: 1)()', 'age + 1', 'nope > 1', ''):
        with pytest.raises((ValueError, NameError, NotImplementedError)):
            df.query(bad)
