"""vectorphile.numpy's wider NumPy surface (numpy/_extra.py) against NumPy itself."""
import math

import numpy as np
import pytest

import vectorphile.numpy as vnp

rng = np.random.default_rng(0)
X = rng.standard_normal((4, 5))
V = rng.standard_normal(7)
P = np.abs(rng.standard_normal(6)) + 0.1
I = rng.integers(-20, 20, size=(3, 4))


def same(mine, ref, tol=1e-9):
    if isinstance(ref, tuple):
        assert len(mine) == len(ref)
        for m, r in zip(mine, ref):
            same(m, r, tol)
        return
    m = np.asarray(mine.tolist() if hasattr(mine, 'tolist') else mine)
    r = np.asarray(ref)
    assert m.shape == r.shape, (m.shape, r.shape)
    if r.dtype.kind in 'fc':
        assert np.allclose(m, r, atol=tol, rtol=tol, equal_nan=True), (m, r)
    else:
        assert (m == r).all(), (m, r)


UNARY = ['acos', 'asin', 'atan', 'sinh', 'cosh', 'arcsinh', 'cbrt', 'exp2', 'reciprocal', 'deg2rad', 'rad2deg', 'radians',
         'degrees', 'sinc', 'fix', 'signbit', 'isposinf', 'isneginf', 'spacing', 'i0', 'fabs', 'positive']


@pytest.mark.parametrize('name', UNARY)
def test_unary(name):
    x = np.concatenate([V, [0.0, 1.5, -2.5]]) * (0.9 if name in ('acos', 'asin') else 1.0)
    if name in ('acos', 'asin'):
        x = np.clip(x, -1, 1)
    same(getattr(vnp, name)(vnp.array(x)), getattr(np, name)(x))


def test_inverse_hyperbolic_domains():
    x = np.array([1.0, 1.5, 3.0])
    same(vnp.arccosh(vnp.array(x)), np.arccosh(x))
    y = np.array([-0.5, 0.0, 0.9])
    same(vnp.arctanh(vnp.array(y)), np.arctanh(y))


BINARY = ['arctan2', 'hypot', 'copysign', 'logaddexp', 'logaddexp2', 'float_power', 'fmod', 'nextafter',
          'equal', 'not_equal', 'greater', 'greater_equal', 'less', 'less_equal']


@pytest.mark.parametrize('name', BINARY)
def test_binary(name):
    a, b = X, np.abs(X.T[:4, :5] if X.T.shape == (5, 4) else X) + 0.5
    b = np.abs(rng.standard_normal(X.shape)) + 0.5
    if name == 'float_power':
        a = np.abs(a)
    same(getattr(vnp, name)(vnp.array(a), vnp.array(b)), getattr(np, name)(a, b))


def test_integer_ufuncs():
    a, b = I, np.abs(I.T[:3, :4]) % 5 + 1 if I.T.shape[0] >= 3 else I
    b = rng.integers(1, 6, size=I.shape)
    for name in ('bitwise_and', 'bitwise_or', 'bitwise_xor', 'left_shift', 'right_shift', 'gcd', 'lcm'):
        same(getattr(vnp, name)(vnp.array(a), vnp.array(b)), getattr(np, name)(a, b))
    same(vnp.invert(vnp.array(a)), np.invert(a))
    same(vnp.heaviside(vnp.array([-1.0, 0.0, 2.0]), 0.5), np.heaviside([-1.0, 0.0, 2.0], 0.5))
    m, e = vnp.frexp(vnp.array(V)); rm, re = np.frexp(V)
    same(m, rm); same(e, re)
    same(vnp.ldexp(vnp.array(rm), vnp.array(re)), V)
    f, i = vnp.modf(vnp.array(V)); same(f, np.modf(V)[0]); same(i, np.modf(V)[1])


def test_shape_helpers():
    same(vnp.append(vnp.array(X), vnp.array(X[:1]), axis=0), np.append(X, X[:1], axis=0))
    same(vnp.delete(vnp.array(X), [0, 2], axis=1), np.delete(X, [0, 2], axis=1))
    same(vnp.delete(vnp.array(V), slice(1, 4)), np.delete(V, slice(1, 4)))
    same(vnp.insert(vnp.array(V), 2, 9.0), np.insert(V, 2, 9.0))
    same(vnp.insert(vnp.array(V), [1, 3], [7.0, 8.0]), np.insert(V, [1, 3], [7.0, 8.0]))
    same(vnp.insert(vnp.array(X), 1, 0.0, axis=1), np.insert(X, 1, 0.0, axis=1))
    for k in range(4):
        same(vnp.rot90(vnp.array(X), k), np.rot90(X, k))
    same(vnp.fliplr(vnp.array(X)), np.fliplr(X)); same(vnp.flipud(vnp.array(X)), np.flipud(X))
    same(vnp.resize(vnp.array(V), (3, 5)), np.resize(V, (3, 5)))
    a = np.zeros((2, 3, 4))
    same(np.asarray(vnp.rollaxis(vnp.array(a), 2).shape), np.asarray(np.rollaxis(a, 2).shape))
    same(vnp.block([[vnp.array(np.eye(2)), vnp.array(np.zeros((2, 3)))]]), np.block([[np.eye(2), np.zeros((2, 3))]]))
    same(vnp.atleast_3d(vnp.array(V)).shape, np.atleast_3d(V).shape)
    same(vnp.kron(vnp.array(np.eye(2)), vnp.array(X[:2, :2])), np.kron(np.eye(2), X[:2, :2]))
    same(vnp.tensordot(vnp.array(X), vnp.array(X), axes=([1], [1])), np.tensordot(X, X, axes=([1], [1])))
    same(vnp.inner(vnp.array(X), vnp.array(X)), np.inner(X, X))
    same(vnp.cross(vnp.array(X[:, :3]), vnp.array(X[::-1, :3])), np.cross(X[:, :3], X[::-1, :3]))
    same(vnp.vdot(vnp.array(V), vnp.array(V)), np.vdot(V, V))
    same(vnp.ptp(vnp.array(X), axis=0), np.ptp(X, axis=0))
    same(vnp.ediff1d(vnp.array(V), to_begin=[0.0]), np.ediff1d(V, to_begin=[0.0]))
    same(vnp.trim_zeros(vnp.array([0.0, 0, 1, 2, 0])), np.trim_zeros(np.array([0.0, 0, 1, 2, 0])))


def test_index_helpers():
    same(vnp.tril_indices(4, -1), np.tril_indices(4, -1))
    same(vnp.triu_indices(4, 1, 5), np.triu_indices(4, 1, 5))
    same(vnp.triu_indices_from(vnp.array(X)), np.triu_indices_from(X))
    same(vnp.tri(3, 4, 1), np.tri(3, 4, 1))
    same(vnp.indices((2, 3)), np.indices((2, 3)))
    same(vnp.unravel_index(vnp.array([5, 7, 11]), (3, 4)), np.unravel_index([5, 7, 11], (3, 4)))
    same(vnp.ravel_multi_index((vnp.array([1, 2]), vnp.array([3, 0])), (3, 4)), np.ravel_multi_index(([1, 2], [3, 0]), (3, 4)))
    ix = vnp.ix_([0, 2], [1, 3]); rix = np.ix_([0, 2], [1, 3])
    same(vnp.array(X)[ix], X[rix])
    same(vnp.choose(vnp.array([0, 1, 2, 1]), [vnp.array([1, 2, 3, 4]), vnp.array([10, 20, 30, 40]), vnp.array([7, 7, 7, 7])]),
         np.choose([0, 1, 2, 1], [[1, 2, 3, 4], [10, 20, 30, 40], [7, 7, 7, 7]]))
    same(vnp.compress([True, False, True], vnp.array(X[:3]), axis=0), np.compress([True, False, True], X[:3], axis=0))
    same(vnp.extract(vnp.array(X) > 0, vnp.array(X)), np.extract(X > 0, X))
    same(vnp.select([vnp.array(V) < 0, vnp.array(V) > 1], [vnp.array(V) * 2, vnp.array(V) * 10], -1.0),
         np.select([V < 0, V > 1], [V * 2, V * 10], -1.0))
    a = vnp.array(np.zeros((3, 3))); vnp.fill_diagonal(a, 5.0); r = np.zeros((3, 3)); np.fill_diagonal(r, 5.0)
    same(a, r)
    a = vnp.array(np.arange(6.0)); vnp.put(a, [0, 2], [9.0, 8.0]); r = np.arange(6.0); np.put(r, [0, 2], [9.0, 8.0])
    same(a, r)
    a = vnp.array(np.arange(6.0)); vnp.place(a, a > 2, [1.0, 2.0]); r = np.arange(6.0); np.place(r, r > 2, [1.0, 2.0])
    same(a, r)
    same(vnp.piecewise(vnp.array(V), [vnp.array(V) < 0], [lambda x: -x, lambda x: x * 2]),
         np.piecewise(V, [V < 0], [lambda x: -x, lambda x: x * 2]))


def test_nan_reductions():
    x = X.copy(); x[1, 2] = np.nan; x[0, 0] = np.nan
    for name in ('nanargmax', 'nanargmin'):
        same(getattr(vnp, name)(vnp.array(x), axis=1), getattr(np, name)(x, axis=1))
        same(getattr(vnp, name)(vnp.array(x)), getattr(np, name)(x))
    same(vnp.nanprod(vnp.array(x), axis=0), np.nanprod(x, axis=0))
    same(vnp.nancumsum(vnp.array(x), axis=1), np.nancumsum(x, axis=1))
    same(vnp.nancumprod(vnp.array(x), axis=0), np.nancumprod(x, axis=0))
    same(vnp.nanquantile(vnp.array(x), 0.3), np.nanquantile(x, 0.3))
    same(vnp.cumulative_sum(vnp.array(X), axis=1, include_initial=True), np.cumulative_sum(X, axis=1, include_initial=True))


def test_numerical_helpers():
    xp = np.sort(rng.uniform(0, 10, 8)); fp = np.sin(xp); xq = np.linspace(-1, 11, 25)
    same(vnp.interp(vnp.array(xq), vnp.array(xp), vnp.array(fp)), np.interp(xq, xp, fp))
    same(vnp.interp(vnp.array(xq), vnp.array(xp), vnp.array(fp), left=-5, right=5), np.interp(xq, xp, fp, left=-5, right=5))
    same(vnp.interp(vnp.array(xq), vnp.array(xp), vnp.array(fp), period=10), np.interp(xq, xp, fp, period=10))
    same(vnp.gradient(vnp.array(V)), np.gradient(V))
    same(vnp.gradient(vnp.array(V), 0.5, edge_order=2), np.gradient(V, 0.5, edge_order=2))
    same(vnp.gradient(vnp.array(X)), np.gradient(X))
    xs = np.cumsum(P)
    same(vnp.gradient(vnp.array(P), vnp.array(xs)), np.gradient(P, xs))
    same(vnp.trapezoid(vnp.array(X), axis=1), np.trapezoid(X, axis=1))
    same(vnp.trapezoid(vnp.array(P), vnp.array(xs)), np.trapezoid(P, xs))
    for mode in ('full', 'same', 'valid'):
        same(vnp.convolve(vnp.array(V), vnp.array(P[:3]), mode), np.convolve(V, P[:3], mode))
        same(vnp.correlate(vnp.array(V), vnp.array(P[:3]), mode), np.correlate(V, P[:3], mode))
    same(vnp.logspace(0, 2, 5), np.logspace(0, 2, 5)); same(vnp.geomspace(1, 1000, 4), np.geomspace(1, 1000, 4))
    h, ex, ey = vnp.histogram2d(vnp.array(X[:, 0]), vnp.array(X[:, 1]), bins=3)
    rh, rex, rey = np.histogram2d(X[:, 0], X[:, 1], bins=3)
    same(h, rh); same(ex, rex); same(ey, rey)
    same(vnp.histogram_bin_edges(vnp.array(V), 4), np.histogram_bin_edges(V, 4))
    same(vnp.unwrap(vnp.array([0.0, 3.0, 6.5, 0.2, -3.5])), np.unwrap([0.0, 3.0, 6.5, 0.2, -3.5]))
    same(vnp.fromfunction(lambda i, j: i + 2 * j, (3, 4)), np.fromfunction(lambda i, j: i + 2 * j, (3, 4)))


def test_sets_bits_poly_windows():
    same(vnp.setxor1d(vnp.array([1, 2, 3, 4]), vnp.array([3, 4, 5])), np.setxor1d([1, 2, 3, 4], [3, 4, 5]))
    v, c = vnp.unique_counts(vnp.array([3, 1, 3, 2, 3])); rv, rc = np.unique_counts(np.array([3, 1, 3, 2, 3]))
    same(v, rv); same(c, rc)
    bits = np.array([[1, 0, 1, 1, 0, 0, 0, 1, 1], [0, 1, 1, 0, 0, 1, 1, 0, 1]], dtype=np.uint8)
    same(vnp.packbits(vnp.array(bits), axis=1), np.packbits(bits, axis=1))
    same(vnp.unpackbits(vnp.array(np.array([7, 200], dtype=np.uint8))), np.unpackbits(np.array([7, 200], dtype=np.uint8)))
    same(vnp.vander(vnp.array([1.0, 2.0, 3.0]), 4), np.vander([1.0, 2.0, 3.0], 4))
    p = [2.0, -3.0, 1.0, 5.0]
    same(vnp.polyval(p, vnp.array(V)), np.polyval(p, V))
    same(vnp.polyder(p, 2), np.polyder(p, 2)); same(vnp.polyint(p), np.polyint(p))
    same(vnp.polyadd(p, [1.0, 1.0]), np.polyadd(p, [1.0, 1.0])); same(vnp.polymul(p, [1.0, 2.0]), np.polymul(p, [1.0, 2.0]))
    q, r = vnp.polydiv(p, [1.0, 2.0]); rq, rr = np.polydiv(p, [1.0, 2.0])
    same(q, rq); same(r, rr)
    xs = np.linspace(0, 1, 20); ys = 3 * xs ** 2 - xs + 0.5
    same(vnp.polyfit(vnp.array(xs), vnp.array(ys), 2), np.polyfit(xs, ys, 2), tol=1e-7)
    same(np.sort(np.asarray(vnp.roots([1.0, -6.0, 11.0, -6.0]).tolist())), np.sort(np.roots([1.0, -6.0, 11.0, -6.0])), tol=1e-8)
    same(vnp.poly([1.0, 2.0, 3.0]), np.poly([1.0, 2.0, 3.0]))
    pp = vnp.poly1d([1.0, -3.0, 2.0]); rp = np.poly1d([1.0, -3.0, 2.0])
    same(pp(vnp.array(V)), rp(V)); same((pp * pp).coeffs, (rp * rp).coeffs); same(pp.deriv().coeffs, rp.deriv().coeffs)
    for name in ('bartlett', 'blackman', 'hamming', 'hanning'):
        same(getattr(vnp, name)(9), getattr(np, name)(9))
    same(vnp.kaiser(9, 5.0), np.kaiser(9, 5.0))


def test_fft():
    x = rng.standard_normal(16); z = rng.standard_normal((4, 6))
    same(vnp.fft.fft(vnp.array(x)), np.fft.fft(x), 1e-6)
    same(vnp.fft.ifft(vnp.fft.fft(vnp.array(x))), np.fft.ifft(np.fft.fft(x)), 1e-6)
    same(vnp.fft.rfft(vnp.array(x)), np.fft.rfft(x), 1e-6)
    same(vnp.fft.irfft(vnp.fft.rfft(vnp.array(x))), x, 1e-6)
    same(vnp.fft.fft2(vnp.array(z)), np.fft.fft2(z), 1e-6)
    same(vnp.fft.fftfreq(8, 0.1), np.fft.fftfreq(8, 0.1)); same(vnp.fft.rfftfreq(9), np.fft.rfftfreq(9))
    same(vnp.fft.fftshift(vnp.array(np.arange(7.0))), np.fft.fftshift(np.arange(7.0)))
    same(vnp.fft.ifftshift(vnp.fft.fftshift(vnp.array(z))), z)


def test_random_distributions_moments():
    g = vnp.random.default_rng(3)
    n = 20000
    checks = [('standard_exponential', (), 1.0), ('chisquare', (3,), 3.0), ('gumbel', (), 0.5772156649),
              ('laplace', (), 0.0), ('logistic', (), 0.0), ('rayleigh', (), math.sqrt(math.pi / 2)),
              ('weibull', (2.0,), math.gamma(1.5)), ('geometric', (0.25,), 4.0), ('power', (3.0,), 0.75),
              ('pareto', (3.0,), 0.5), ('standard_t', (10,), 0.0), ('negative_binomial', (5, 0.5), 5.0),
              ('triangular', (0.0, 1.0, 4.0), 5 / 3), ('wald', (1.0, 2.0), 1.0), ('hypergeometric', (10, 20, 6), 2.0)]
    for name, args, mean in checks:
        s = np.asarray(getattr(g, name)(*args, size=n).tolist(), dtype=float)
        assert abs(s.mean() - mean) < 0.06 * max(1.0, abs(mean)), (name, s.mean(), mean)
    mn = np.asarray(g.multinomial(10, [0.2, 0.3, 0.5], size=500).tolist())
    assert (mn.sum(1) == 10).all() and abs(mn[:, 2].mean() - 5) < 0.3
    mv = np.asarray(g.multivariate_normal([1.0, -1.0], [[1.0, 0.8], [0.8, 1.0]], size=5000).tolist())
    assert abs(np.corrcoef(mv.T)[0, 1] - 0.8) < 0.05


def test_misc():
    assert vnp.binary_repr(-5, 8) == np.binary_repr(-5, 8) and vnp.base_repr(255, 16) == np.base_repr(255, 16)
    assert list(vnp.ndindex(2, 3)) == list(np.ndindex(2, 3))
    assert vnp.iterable([1]) and not vnp.iterable(3)
    assert vnp.array_equiv(vnp.array([1, 2]), vnp.array([[1, 2], [1, 2]]))
    assert vnp.isdtype(vnp.float32, 'real floating') and not vnp.isdtype(vnp.int8, 'real floating')
    assert vnp.bool is vnp.bool_
    same(vnp.genfromtxt(__import__('io').StringIO('1,2,3\n4,,6\n'), delimiter=','), np.genfromtxt(__import__('io').StringIO('1,2,3\n4,,6\n'), delimiter=','))
    same(vnp.linalg.tensorinv(vnp.array(np.eye(4).reshape(4, 2, 2)), ind=1), np.linalg.tensorinv(np.eye(4).reshape(4, 2, 2), ind=1))


@pytest.mark.parametrize('dt', ['int64', 'int32', 'uint8', 'bool', 'float32', 'float64', 'complex128'])
@pytest.mark.parametrize('n', [1, 2, 7, 3000])
def test_sort_family_native(dt, n):
    import numpy as onp
    import vectorphile.numpy as vnp
    r = onp.random.default_rng(n)
    x, y = (r.random(n) * 40).astype(dt), r.integers(0, 5, n)
    if dt.startswith('float'):
        x[r.integers(0, n, n // 5)] = onp.nan
    assert vnp.argsort(vnp.asarray(x), kind='stable').tolist() == onp.argsort(x, kind='stable').tolist()
    if dt != 'complex128':
        assert vnp.lexsort((vnp.asarray(x), vnp.asarray(y))).tolist() == onp.lexsort((x, y)).tolist()
    got = vnp.unique(vnp.asarray(x), return_index=True, return_inverse=True, return_counts=True)
    for g, w in zip(got, onp.unique(x, return_index=True, return_inverse=True, return_counts=True)):
        onp.testing.assert_array_equal(onp.array(g.tolist()), w)
