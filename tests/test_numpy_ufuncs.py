"""Element-wise functions as NumPy has them (out, where, reduce, accumulate, at, outer), exact at the ends of the number range; statistics that skip nan, along any axis."""
import numpy as onp
import pytest

import vectorphile.numpy as np

R = onp.random.default_rng(0)


def mine(a): return np.array(a.tolist(), dtype=str(a.dtype)).reshape(a.shape)
def same(got, want, types=True):
    want = onp.asarray(want); g = onp.array(got.tolist(), dtype=str(got.dtype)).reshape(got.shape) if hasattr(got, 'dtype') else onp.asarray(got)
    onp.testing.assert_allclose(g, want, rtol=2e-6 if want.dtype == 'float32' else 1e-13)
    if types and want.ndim: assert g.dtype == want.dtype


ENDS = [0.0, -0.0, 5e-324, -5e-324, 2.2250738585072014e-308, 1.0, -1.0, 0.75, -3.7, 1e300, 1.7976931348623157e308, -1.7976931348623157e308, onp.inf, -onp.inf, onp.nan]


@pytest.mark.parametrize('dtype', ['float64', 'float32'])
def test_ends_of_the_range(dtype):
    with onp.errstate(all='ignore'):
        x = onp.array(ENDS).astype(dtype); a, b = (v.ravel() for v in onp.meshgrid(x, x))
        for f in ('signbit', 'spacing'): onp.testing.assert_array_equal(onp.array(getattr(np, f)(mine(x)).tolist(), dtype=dtype), getattr(onp, f)(x).astype(dtype))
        for f in ('copysign', 'nextafter', 'fmod', 'heaviside'): g = getattr(np, f)(mine(a), mine(b)); assert str(g.dtype) == dtype; onp.testing.assert_array_equal(onp.array(g.tolist(), dtype=dtype), getattr(onp, f)(a, b))
        m, e = np.frexp(mine(x)); M, E = onp.frexp(x); fin = onp.isfinite(x); onp.testing.assert_array_equal(onp.array(m.tolist(), dtype=dtype), M); assert onp.array(e.tolist())[fin].tolist() == E[fin].tolist()
        for k in (-2100, -1074, -3, 0, 5, 1023, 2100): onp.testing.assert_array_equal(onp.array(np.ldexp(mine(x), k).tolist(), dtype=dtype), onp.ldexp(x, k))


def test_whole_numbers():
    a, b = R.integers(-50, 50, 400), R.integers(-6, 7, 400); s = onp.abs(b)
    with onp.errstate(all='ignore'):
        for f in ('gcd', 'lcm', 'fmod', 'floor_divide', 'mod', 'bitwise_and', 'bitwise_or', 'bitwise_xor'): same(getattr(np, f)(mine(a), mine(b)), getattr(onp, f)(a, b))
        for f in ('left_shift', 'right_shift'): same(getattr(np, f)(mine(a), mine(s)), getattr(onp, f)(a, s))
        for f in ('bitwise_count', 'invert', 'floor', 'rint', 'reciprocal'): same(getattr(np, f)(mine(a[a != 0])), getattr(onp, f)(a[a != 0]))
    assert np.gcd(12, 18) == 6 and np.lcm(4, 6) == 12


def test_out_and_where():
    x, y = np.array([1.0, 4.0, 9.0]), np.zeros(3); assert np.sqrt(x, out=y) is y and y.tolist() == [1, 2, 3]
    assert np.add(x, 1, out=y, where=np.array([True, False, True])) is y and y.tolist() == [2, 2, 10]
    np.multiply(x, 2, x); assert x.tolist() == [2, 8, 18]
    with pytest.raises(TypeError): np.sqrt(x, out=np.zeros(3, dtype='int64'))
    with pytest.raises(ValueError): np.sqrt(x, out=np.zeros(2))


@pytest.mark.parametrize('name', ['add', 'multiply', 'maximum', 'minimum', 'subtract', 'divide', 'logaddexp', 'hypot', 'fmax'])
def test_methods(name):
    a, b = R.uniform(0.2, 2, (7, 5)), R.uniform(0.2, 2, (9, 5)); f, g = getattr(np, name), getattr(onp, name); i = onp.array([0, 3, 3, 1, 6, 3, 0, 0, 2]); assert isinstance(f, np.ufunc)
    for ax in (0, 1): same(f.reduce(mine(a), axis=ax), g.reduce(a, axis=ax)); same(f.accumulate(mine(a), axis=ax), g.accumulate(a, axis=ax)); same(f.reduceat(mine(a), [0, 3, 1], axis=ax), g.reduceat(a, [0, 3, 1], axis=ax))
    same(f.outer(mine(a), mine(b)), g.outer(a, b)); x = mine(a); f.at(x, mine(i), mine(b)); w = a.copy(); g.at(w, i, b); same(x, w)


@pytest.mark.parametrize('name', ['nanmax', 'nanmin', 'nansum', 'nanprod', 'nanmean', 'nanvar', 'nanstd', 'nanmedian', 'median'])
def test_nan_statistics_along_axes(name):
    a = R.normal(size=(3, 6, 4)); a[0, 1, 2] = a[2, :, 1] = onp.nan
    with pytest.warns(RuntimeWarning) if name in ('nanmax', 'nanmin', 'nanmean', 'nanvar', 'nanstd', 'nanmedian') else onp.errstate():
        import warnings
        for ax in (None, 0, 1, -1, (0, 2)):
            for kd in (False, True):
                w = getattr(onp, name)(a, axis=ax, keepdims=kd); same(getattr(np, name)(mine(a), axis=ax, keepdims=kd), w)
        warnings.warn('x', RuntimeWarning)


@pytest.mark.parametrize('method', ['inverted_cdf', 'averaged_inverted_cdf', 'closest_observation', 'interpolated_inverted_cdf', 'hazen', 'weibull', 'linear', 'median_unbiased', 'normal_unbiased', 'lower', 'higher', 'midpoint', 'nearest'])
def test_quantile_methods(method):
    a = R.normal(size=(4, 9)); q = [0, 0.1, 0.25, 0.5, 0.9, 1]
    for ax in (None, 0, 1): same(np.quantile(mine(a), q, axis=ax, method=method), onp.quantile(a, q, axis=ax, method=method)); same(np.nanpercentile(mine(a), 30, axis=ax, method=method, keepdims=True), onp.nanpercentile(a, 30, axis=ax, method=method, keepdims=True))


def test_along_axis_and_builders():
    a = R.normal(size=(3, 4, 5)); i = onp.argsort(a, axis=1); same(np.take_along_axis(mine(a), mine(i), 1), onp.take_along_axis(a, i, 1)); x, w = mine(a), a.copy(); np.put_along_axis(x, mine(i[:, :2]), 7.0, 1); onp.put_along_axis(w, i[:, :2], 7.0, 1); same(x, w)
    same(np.mgrid[0:3, 1:2:4j], onp.mgrid[0:3, 1:2:4j]); same(np.lib.stride_tricks.sliding_window_view(mine(a), (2, 3), axis=(1, 2)), onp.lib.stride_tricks.sliding_window_view(a, (2, 3), axis=(1, 2)))


def test_can_cast():
    names = ['bool', 'int8', 'uint8', 'int32', 'uint32', 'int64', 'uint64', 'float32', 'float64', 'complex64', 'complex128']
    for a in names:
        for b in names:
            for c in ('no', 'safe', 'same_kind', 'unsafe'): assert np.can_cast(a, b, c) == onp.can_cast(a, b, c), (a, b, c)
            assert str(np.result_type(a, b)) == str(onp.result_type(a, b)), (a, b)
        for v in (1, 1.0, 1j): assert str(np.result_type(a, v)) == str(onp.result_type(a, v)), (a, v)


def test_arguments_that_change_the_result():
    a = R.normal(size=(4, 5)); m = mine(a); f = a.astype('float32')
    for n in ('mean', 'var', 'std', 'sum', 'prod', 'cumsum', 'cumprod'):
        same(getattr(np, n)(m, axis=0, dtype='float32'), getattr(onp, n)(f, axis=0)); o = np.zeros((4, 5) if n[:3] == 'cum' else 5); assert getattr(np, n)(m, axis=0, out=o) is o; same(o, getattr(onp, n)(a, axis=0))
    same(np.std(m, axis=(0, 1), ddof=1, keepdims=True), onp.std(a, axis=(0, 1), ddof=1, keepdims=True)); o = np.zeros((4, 5)); assert np.clip(m, -1, 1, out=o) is o; same(o, onp.clip(a, -1, 1)); same(np.round(np.array([1234, -1250, 1350]), -2), onp.round(onp.array([1234, -1250, 1350]), -2))
    same(np.logspace([1, 2], [2, 3], 4, axis=1), onp.logspace([1, 2], [2, 3], 4, axis=1)); same(np.geomspace([1, 2.0], [100, 3], 5), onp.geomspace([1, 2.0], [100, 3], 5)); same(np.geomspace(-1, -1000, 4), onp.geomspace(-1, -1000, 4))
    x = onp.linspace(0, 3, 30); y = onp.sin(x) + 0.01 * R.normal(size=30); c, V = np.polyfit(mine(x), mine(y), 3, cov=True); C, W = onp.polyfit(x, y, 3, cov=True); onp.testing.assert_allclose(c.tolist(), C, rtol=1e-9); onp.testing.assert_allclose(V.tolist(), W, rtol=1e-8)
    full = np.polyfit(mine(x), mine(y), 3, full=True); w = onp.polyfit(x, y, 3, full=True); assert int(full[2]) == w[2]; onp.testing.assert_allclose(full[1].tolist(), w[1], rtol=1e-8); onp.testing.assert_allclose(full[3].tolist(), w[3], rtol=1e-10)
    z = np.arange(12).reshape(3, 4); np.random.default_rng(1).shuffle(z, axis=1); assert sorted(z.tolist()[0]) == [0, 1, 2, 3] and (z[1] - z[0]).tolist() == [4] * 4
    assert str(np.random.default_rng(0).random(3, dtype='float32').dtype) == 'float32' and str(np.random.randint(0, 5, 3, dtype='uint8').dtype) == 'uint8'
    b = R.normal(size=(6, 2, 3)); same(np.linalg.tensorsolve(mine(b), mine(b[..., 0].reshape(6, 2)[:, 0])), onp.linalg.tensorsolve(b, b[..., 0].reshape(6, 2)[:, 0]))
    assert np.linspace(3, -2, 1).tolist() == [3.0] and np.linspace(0, 1, 0).tolist() == []


@pytest.mark.parametrize('dt', ['float64', 'float32', 'int64', 'int32', 'uint8', 'bool', 'uint64', 'complex128'])
def test_reduceat_and_repeat_by_counts(dt):
    import numpy as N
    import vectorphile.numpy as V
    g = N.random.default_rng(1); d = g.normal(size=(12, 3)) * 9; d = (abs(d) if dt[0] == 'u' else d).astype(dt); ix = [0, 3, 3, 7, 5, 11]
    if dt[0] == 'f': d[4, 1] = N.nan
    def same(f):
        r = []
        for M in (N, V):
            try: x = f(M, M.asarray(d.tolist(), dtype=dt)); r.append((N.asarray(x.tolist()), str(x.dtype), tuple(x.shape)))
            except Exception as e: r.append(type(e))
        a, b = r
        assert a == b if isinstance(a, type) or isinstance(b, type) else a[1:] == b[1:] and N.allclose(a[0], b[0], 1e-6, equal_nan=True), (a, b)
    for op in ['add', 'multiply', 'maximum', 'minimum', 'logical_or', 'logical_and']:
        for f in (lambda M, x: getattr(M, op).reduceat(x, ix), lambda M, x: getattr(M, op).reduceat(x, [0, 2], axis=1), lambda M, x: getattr(M, op).reduceat(x[:, 0], ix), lambda M, x: getattr(M, op).reduceat(x, [0, 12])): same(f)
    for k, ax in [([1, 0, 2], 1), ([2] * 12, 0), ([3], 0), (list(range(36)), None), ([1, 2], 0), ([1, -1, 2], 1), ([1., 2, 3], 1), (2, 1)]: same(lambda M, x: M.repeat(x, k if isinstance(k, int) else M.asarray(k), ax))
