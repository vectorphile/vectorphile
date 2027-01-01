"""Complex functions on their branch cuts, the order of complex numbers and their truth, against NumPy"""
import numpy as N
import pytest

import vectorphile.numpy as V

v = [0., -0., .5, -.5, 1., -1., 3., -3., 1e-9, 1e9]; Z = N.array([complex(a, b) for a in v for b in v]); g = N.random.default_rng(0); W = g.normal(size=60) + 1j * g.normal(size=60)
def ours(a): return V._complex.Z(V.asarray(a.real.tolist()), V.asarray(a.imag.tolist()))


@pytest.mark.parametrize('f', 'sqrt arcsin arccos arctan arcsinh arccosh arctanh log exp'.split())
def test_cuts(f):
    for z in (Z, W):
        with N.errstate(all='ignore'): a = getattr(N, f)(z); b = getattr(V, f)(ours(z)); b = N.asarray(b.real.tolist()) + 1j * N.asarray(b.imag.tolist())
        k = N.isfinite(a); assert N.abs(a[k] - b[k]).max() <= 1e-7 * max(1, N.abs(a[k]).max() * 1e-6), z[k][N.abs(a[k] - b[k]).argmax()]


def test_order_and_truth():
    a = N.array([1 + 2j, 1j, 0, -1, 1 + 2j, 2]); b = N.array([1 + 1j, 0, 0, 5j, 1 + 2j, 2]); x, y = ours(a), ours(b)
    for f in 'less less_equal greater greater_equal logical_and logical_or logical_xor maximum minimum'.split(): assert getattr(V, f)(x, y).tolist() == getattr(N, f)(a, b).tolist(), f
    assert V.logical_not(x).tolist() == N.logical_not(a).tolist() and V.argmax(x) == N.argmax(a) == 5 and V.argmax(ours(a[:5])) == 0 and V.compress([1, 0, 1], x).tolist() == [1 + 2j, 0]
    for f in ('floor', 'ceil', 'hypot', 'floor_divide'):
        with pytest.raises(TypeError): getattr(V, f)(*(x, y)[:2 if f in ('hypot', 'floor_divide') else 1])
