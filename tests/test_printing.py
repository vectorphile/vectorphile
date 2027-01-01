"""array2string, array_str and array_repr against NumPy"""
import numpy as N
import pytest

import vectorphile.numpy as V

g = N.random.default_rng(0); X = g.normal(size=(4, 5))
CASES = {'ints': N.arange(30), 'matrix': N.arange(12).reshape(3, 4) - 5, 'floats': N.array([1., 2.5, -3.25]), 'random': X, 'long': N.arange(1200), 'big matrix': N.arange(5000.).reshape(50, 100), 'cube': N.arange(24).reshape(2, 3, 4), 'wide': g.normal(size=(3, 14)), 'tiny': N.array([1e-9, 1, 3.5]), 'huge': N.array([1e9, 1, 1.25]), 'scale': X * 1e-7, 'mixed': N.array([1e-3, 5., 1234.5]),
         'nan': N.array([1.5, N.nan, -N.inf, N.inf]), 'only nan': N.array([N.nan, N.nan]), 'neg inf': N.array([1., -N.inf]), 'zeros': N.zeros(3), 'minus zero': N.array([-0., 1]), 'bool': N.array([[True, False], [True, True]]), 'all true': N.array([True, True]), 'f32': X.astype('float32'), 'f32 thirds': N.array([1 / 3, 2 / 3], dtype='float32'), 'f32 big': N.array([3.4028235e38, 1], dtype='float32'),
         'i32': N.arange(4, dtype='int32'), 'u8': N.arange(4, dtype='uint8'), 'complex': X[0] + 1j * X[1], 'complex small': N.array([1 + 2j, -3.5j, 1e-9]), 'empty': N.zeros(0), 'empty 2': N.zeros((0, 3)), 'one': N.array([3.14159265358979]), 'digits': N.array([0.1 + 0.2, 1 / 3]), 'three': N.arange(8.).reshape(2, 2, 2), 'long f32': g.normal(size=2000).astype('float32')}


def twin(a): return V.asarray(a.tolist(), dtype=str(a.dtype)).reshape(a.shape) if a.size else V.zeros(a.shape)


@pytest.mark.parametrize('name', list(CASES))
def test_text(name):
    a = CASES[name]; b = twin(a); assert V.array2string(b) == N.array2string(a); assert V.array_repr(b) == N.array_repr(a); assert V.array_str(b) == N.array_str(a)
    for kw in (dict(precision=3), dict(separator=', ', prefix='masked_array(data=', suffix=','), dict(suppress_small=True), dict(max_line_width=40), dict(threshold=5), dict(threshold=5, edgeitems=1), dict(floatmode='fixed', precision=2), dict(floatmode='maxprec_equal'), dict(sign='+'), dict(sign=' ')): assert V.array2string(b, **kw) == N.array2string(a, **kw), kw


def test_options():
    with N.printoptions(precision=3, linewidth=50), V.printoptions(precision=3, linewidth=50): assert V.array2string(twin(X)) == N.array2string(X)
    assert V.array2string(twin(X[0]), formatter={'float_kind': lambda v: f'{v:.1f}'}) == N.array2string(X[0], formatter={'float_kind': lambda v: f'{v:.1f}'}); assert V.array_repr(V.array(['a', 'b'])).startswith("array(['a', 'b']")


def test_integer_powers_vander_and_keepdims():
    with pytest.raises(ValueError): V.power(V.asarray([2, 3]), V.asarray([-1, 2]))
    with pytest.raises(ValueError): V.power(V.asarray([2, 3]), -1)
    assert V.power(V.asarray([2, 3]), -1.0).tolist() == [.5, 1 / 3] and V.vander(V.asarray([1, 2, 3])).dtype == 'int64' and V.vander(V.asarray([1, 2, 3])).tolist() == N.vander([1, 2, 3]).tolist()
    for f in ('any', 'all'): r = getattr(V, f)(V.asarray([[1, 0]]), keepdims=True); assert r.shape == (1, 1) and r.tolist() == getattr(N, f)([[1, 0]], keepdims=True).tolist()
