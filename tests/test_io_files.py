"""vectorphile.io without scipy or pyarrow, and numpy.frombuffer / tobytes."""
import io
import struct

import pytest

import vectorphile.io as vio
import vectorphile.numpy as np


@pytest.mark.parametrize('kind', ['uint8', 'int16', 'int32', 'float32', 'float64'])
@pytest.mark.parametrize('ch', [1, 2])
def test_wav_round_trip(kind, ch):
    a = np.arange(30).astype(kind)
    a = a if ch == 1 else a.reshape(-1, ch)
    b = io.BytesIO()
    vio.wavfile_write(b, 8000, a)
    rate, back = vio.wavfile_read(io.BytesIO(b.getvalue()))
    assert rate == 8000 and str(back.dtype) == kind and back.tolist() == a.tolist()


def test_wav_24_bit_and_junk():
    fmt = struct.pack('<4sIHHIIHH', b'fmt ', 16, 1, 1, 8000, 24000, 3, 24)
    body = b'WAVE' + fmt + struct.pack('<4sI', b'data', 6) + b'\x01\x00\x00\xff\xff\xff'
    rate, a = vio.wavfile_read(io.BytesIO(b'RIFF' + struct.pack('<I', len(body)) + body))
    assert a.tolist() == [256, -256]
    with pytest.raises(ValueError):
        vio.wavfile_read(io.BytesIO(b'not a wav file at all'))


def test_matrix_market(tmp_path):
    p = tmp_path / 'm.mtx'
    p.write_text('%%MatrixMarket matrix coordinate real symmetric\n% note\n3 3 3\n1 1 2.5\n3 1 -1\n3 3 4\n')
    m = vio.mmread(p)
    assert m.tolist() == [[2.5, 0, -1], [0, 0, 0], [-1, 0, 4]] and vio.mminfo(p) == (3, 3, 3, 'coordinate', 'real', 'symmetric')
    for name in ('n.mtx', 'n.mtx.gz'):
        vio.mmwrite(tmp_path / name, m)
        assert vio.mmread(tmp_path / name).tolist() == m.tolist()
    vio.mmwrite(p, np.array([[1.5, 2], [3, 4]]))
    assert vio.mmread(p).tolist() == [[1.5, 2], [3, 4]]
    p.write_text('%%MatrixMarket matrix coordinate real general\n2 2 1\n5 1 1.0\n')
    with pytest.raises(ValueError):
        vio.mmread(p)


def test_parquet(tmp_path):
    t = {'a': [1, 2, 3], 'b': ['x', None, 'z']}
    vio.write_parquet(t, tmp_path / 't.parquet')
    assert vio.read_parquet(tmp_path / 't.parquet') == t


def test_frombuffer_tobytes():
    b = bytes(range(16))
    assert np.frombuffer(b, '<u2').tolist() == list(struct.unpack('<8H', b)) and np.frombuffer(b, '>i4', count=2, offset=4).tolist() == list(struct.unpack('>2i', b[4:12]))
    a = np.frombuffer(b, np.uint8).reshape(4, 4)
    assert a.tobytes() == b and a.T.tobytes() == bytes(v for c in range(4) for v in b[c::4])
    with pytest.raises(ValueError):
        np.frombuffer(b[:3], 'int16')
