"""vectorphile.io.parquet: round trips on its own, and interchange with pyarrow when it is installed."""
import datetime as dt
import math

import pytest

from vectorphile._core import ndarray as N
from vectorphile._core.dtypes import _DType
from vectorphile.io.parquet import _snappy_decompress, read_parquet_columns, write_parquet_columns


def _cols(n=500):
    return {
        'x': N.from_nested([i / 7 for i in range(n)], _DType('float64')),
        'k': N.from_nested(list(range(-n // 2, n - n // 2)), _DType('int64')),
        'flag': N.from_nested([i % 3 == 0 for i in range(n)], _DType('bool')),
        'label': [f'c{i % 4}' for i in range(n)],
        'maybe': [None if i % 5 == 0 else f'w{i}' for i in range(n)],
        'num_null': [None if i % 6 == 0 else i * 0.25 for i in range(n)],
        'when': [dt.datetime(2023, 1, 1) + dt.timedelta(seconds=i * 61) for i in range(n)],
        'day': [dt.date(2023, 1, 1) + dt.timedelta(days=i) for i in range(n)],
    }


def _same(a, b):
    a = a.tolist() if hasattr(a, 'tolist') else list(a)
    b = b.tolist() if hasattr(b, 'tolist') else list(b)
    assert len(a) == len(b)
    for x, y in zip(a, b):
        if isinstance(x, float) and isinstance(y, float) and math.isnan(x) and math.isnan(y):
            continue
        assert x == y, (x, y)


@pytest.mark.parametrize('compression', ['zstd', 'gzip', None])
def test_round_trip(tmp_path, compression):
    cols = _cols()
    p = tmp_path / 'a.parquet'
    write_parquet_columns(p, cols, compression=compression, row_group_size=180, key_value_metadata={'k': 'v'})
    back, meta = read_parquet_columns(p)
    assert meta['num_rows'] == 500 and meta['key_value_metadata'] == {'k': 'v'}
    for k, v in cols.items():
        want = [float('nan') if x is None else x for x in v] if k == 'num_null' else v
        _same(back[k], want)
    assert str(back['x'].dtype) == 'float64' and str(back['k'].dtype) == 'int64' and str(back['flag'].dtype) == 'bool'
    sub, _ = read_parquet_columns(p, columns=['label'])
    assert list(sub) == ['label']


def test_snappy_copies_that_overlap():
    # literal 'ab' then a copy of length 6 at offset 2: 'abababab'
    data = bytes([8, (2 - 1) << 2]) + b'ab' + bytes([((6 - 4) << 2) | 1, 2])
    assert _snappy_decompress(data) == b'abababab'


def test_not_parquet(tmp_path):
    p = tmp_path / 'x.parquet'
    p.write_bytes(b'hello world, not parquet')
    with pytest.raises(ValueError):
        read_parquet_columns(p)


def test_pyarrow_interchange(tmp_path):
    pa = pytest.importorskip('pyarrow')
    pq = pytest.importorskip('pyarrow.parquet')
    cols = _cols(300)
    p = tmp_path / 'v.parquet'
    write_parquet_columns(p, cols)
    t = pq.read_table(p)
    _same(t['label'].to_pylist(), cols['label'])
    _same(t['maybe'].to_pylist(), cols['maybe'])
    _same(t['when'].to_pylist(), cols['when'])
    q = tmp_path / 'a.parquet'
    pq.write_table(pa.table({'s': ['a', None, 'b'] * 100, 'f': [1.5, None, 2.0] * 100, 'i': list(range(300))}), q, compression='snappy')
    back, _ = read_parquet_columns(q)
    _same(back['s'], ['a', None, 'b'] * 100)
    _same(back['f'], [1.5, float('nan'), 2.0] * 100)
    _same(back['i'], list(range(300)))


def test_structs_and_bytes(tmp_path):
    pa = pytest.importorskip('pyarrow')
    pq = pytest.importorskip('pyarrow.parquet')
    raw = [b'abc', None, b'\xff\xd8', b''] * 50                 # some of it valid UTF-8: the type must not depend on that
    t = pa.StructArray.from_arrays([pa.array(raw, pa.binary()), pa.array(['p', 'q', None, ''] * 50)], ['bytes', 'path'])
    p = tmp_path / 's.parquet'
    pq.write_table(pa.table({'image': t, 'tags': [[1, 2]] * 200, 'label': list(range(200))}), p, row_group_size=70)
    with pytest.raises(ValueError, match='tags'):
        read_parquet_columns(p)
    back, meta = read_parquet_columns(p, skip_lists=True)
    assert list(back) == ['image.bytes', 'image.path', 'label'] and meta['num_rows'] == 200
    _same(back['image.bytes'], raw)
    _same(back['image.path'], ['p', 'q', None, ''] * 50)
    _same(back['label'], list(range(200)))
