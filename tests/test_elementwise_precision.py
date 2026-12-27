"""Elementary functions keep their digits for tiny, huge and special arguments, and the type of their input."""
import math

import pytest

import vectorphile.numpy as np

TINY = [1e-300, -1e-300, 1e-20, -1e-20, 3e-9]


@pytest.mark.parametrize('name,exact', [('log1p', math.log1p), ('expm1', math.expm1), ('sinh', math.sinh), ('arcsinh', math.asinh), ('arctanh', math.atanh), ('cosh', math.cosh)])
def test_tiny_and_ordinary_arguments(name, exact):
    x = TINY + [-0.7, -0.1, 0.2, 0.9]
    for got, v in zip(getattr(np, name)(np.array(x)).tolist(), x): assert got == pytest.approx(exact(v), rel=1e-14, abs=0)


@pytest.mark.parametrize('name', 'log1p expm1 sinh cosh arcsinh arctanh cbrt exp2 reciprocal'.split())
def test_types(name):
    f = getattr(np, name)
    assert str(f(np.array([0.5], dtype='float32')).dtype) == 'float32' and str(f(np.array([0.5])).dtype) == 'float64' and type(f(0.5)) is float


def test_two_arguments():
    inf = math.inf
    assert np.hypot(np.array([3e200, 1e-200, inf, 0.0]), np.array([4e200, 0.0, math.nan, 0.0])).tolist() == pytest.approx([5e200, 1e-200, inf, 0.0], rel=1e-14, abs=0)
    assert np.arctan2(np.array([1.0, -1.0, 0.0]), np.array([0.0, -1.0, -1.0])).tolist() == pytest.approx([math.pi / 2, -3 * math.pi / 4, math.pi])
    assert str(np.hypot(np.array([1.0], dtype='float32'), 2).dtype) == 'float32' and np.arctan2(np.ones((2, 1)), np.ones(3)).shape == (2, 3) and type(np.hypot(3, 4)) is float


def test_logaddexp():
    inf = math.inf
    assert np.logaddexp(np.array([inf, -inf, inf, 1000.0, 0.0]), np.array([inf, -inf, -inf, 1000.0, -40.0])).tolist() == pytest.approx([inf, -inf, inf, 1000 + math.log(2), math.exp(-40)], rel=1e-14)
    assert np.logaddexp2(np.array([inf, -inf, 5.0]), np.array([inf, -inf, 5.0])).tolist() == [inf, -inf, 6.0]
    assert math.isnan(np.logaddexp(np.array([math.nan]), np.array([1.0])).tolist()[0])


def test_cbrt():
    assert np.cbrt(np.array([-27.0, 8.0, 0.0, 1e-300, math.inf])).tolist() == pytest.approx([-3.0, 2.0, 0.0, 1e-100, math.inf], rel=1e-15, abs=0)
