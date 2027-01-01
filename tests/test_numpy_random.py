"""np.random gives NumPy's own numbers: every case in numpy_random_streams.json was produced by NumPy 2.6.0
(the expression is the key, the value is what NumPy returned, floats as their bytes) and must come out identical here."""
import json
import os
import struct

import pytest

import vectorphile.numpy as np

with open(os.path.join(os.path.dirname(__file__), 'numpy_random_streams.json')) as _f:
    STREAMS = json.load(_f)


def enc(v):
    if isinstance(v, bytes):
        return v.hex()
    if isinstance(v, dict):
        return {str(k): enc(x) for k, x in v.items()}
    if isinstance(v, (tuple, list)):
        return [enc(x) for x in v]
    if hasattr(v, 'tolist'):
        return enc(v.tolist())
    if isinstance(v, bool):
        return bool(v)
    if isinstance(v, float):
        return struct.pack('<d', v).hex()
    if isinstance(v, int):
        return int(v)
    return repr(v)


@pytest.mark.parametrize('expr', sorted(STREAMS))
def test_stream_is_numpys(expr):
    assert enc(eval(expr)) == STREAMS[expr]


def test_there_are_enough_cases():
    assert len(STREAMS) > 350


def test_state_round_trip_and_pickle():
    import pickle
    g = np.random.default_rng(5)
    g.random(3)
    st = g.bit_generator.state
    a = g.random(4).tolist()
    g.bit_generator.state = st
    assert g.random(4).tolist() == a
    r = np.random.RandomState(9)
    r.standard_normal(3)
    r2 = pickle.loads(pickle.dumps(r))
    assert r.standard_normal(5).tolist() == r2.standard_normal(5).tolist()
    g2 = pickle.loads(pickle.dumps(g))
    assert g.integers(0, 100, 5).tolist() == g2.integers(0, 100, 5).tolist()


def test_unseeded_generators_differ():
    assert np.random.default_rng().random(4).tolist() != np.random.default_rng().random(4).tolist()


def test_out_and_dtype():
    out = np.empty(5, 'float32')
    g = np.random.default_rng(1)
    assert g.random(out=out, dtype='float32') is out
    assert str(g.standard_normal(3, dtype='float32').dtype) == 'float32'
    with pytest.raises(TypeError):
        g.random(3, dtype='int32')


def test_errors_match_numpy():
    g = np.random.default_rng(0)
    for call in (lambda: g.normal(0, -1), lambda: g.integers(5, 5), lambda: g.choice(3, 5, replace=False), lambda: g.binomial(5, 1.5),
                 lambda: g.poisson(-1), lambda: g.choice(3, p=[0.5, 0.2, 0.2]), lambda: np.random.RandomState(-1),
                 lambda: g.multinomial(5, [0.9, 0.9, 0.1]), lambda: g.dirichlet([-1.0, 1.0])):
        with pytest.raises(ValueError):
            call()


def test_moments():
    g = np.random.default_rng(3)
    x = g.multivariate_normal([1.0, -2.0], [[2.0, 0.6], [0.6, 1.0]], 20000)
    assert abs(float(x[:, 0].mean()) - 1.0) < 0.05 and abs(float(x[:, 1].mean()) + 2.0) < 0.05
    c = np.cov(x.T)
    assert abs(float(c[0, 0]) - 2.0) < 0.1 and abs(float(c[0, 1]) - 0.6) < 0.06
