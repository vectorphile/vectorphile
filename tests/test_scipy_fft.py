"""vectorphile.scipy.fft gives what scipy.fft gives, and its transforms have the right gradients."""
import itertools

import numpy as N
import pytest
import scipy.fft as R
import scipy.special as RS

import vectorphile as vp
import vectorphile.scipy.fft as F
import vectorphile.scipy.special as S

rng = N.random.default_rng(0)
as_np = lambda a: N.array(a.tolist()) if hasattr(a, 'tolist') else N.array(a)


def same(a, b, tol=1e-9):
    a, b = N.asarray(a), as_np(b)
    assert a.shape == b.shape; N.testing.assert_allclose(b, a, rtol=tol, atol=tol * max(1, N.abs(a).max() if a.size else 1))


@pytest.mark.parametrize('name,type,norm', itertools.product(('dct', 'idct', 'dst', 'idst'), (1, 2, 3, 4), (None, 'ortho', 'forward')))
def test_cosine_and_sine(name, type, norm):
    f, g = getattr(R, name), getattr(F, name)
    for sh in ((2,), (3,), (8,), (9,), (5, 6), (4, 3, 7), (700, 256)):
        x = rng.normal(size=sh)
        for o in (None, True, False): same(f(x, type, norm=norm, orthogonalize=o), g(x, type, norm=norm, orthogonalize=o))
        same(f(x + 2j * x[::-1], type, axis=0, norm=norm), g(x + 2j * x[::-1], type, axis=0, norm=norm)); same(f(x, type, n=7), g(x, type, n=7)); same(getattr(R, name + 'n')(x, type, norm=norm), getattr(F, name + 'n')(x, type, norm=norm))
    x = rng.normal(size=(5, 8)).astype('f'); y = g(vp.numpy.asarray(x), type); assert str(y.dtype) == 'float32'; same(f(x, type), y, 1e-5)
    for n in (5, 8):                                                       # <J v, w> = <v, J' w>
        x = vp.tensor(rng.normal(size=(3, n)).tolist(), dtype=vp.float64, requires_grad=True); w = rng.normal(size=(3, n))
        (g(x, type, norm=norm) * vp.tensor(w.tolist(), dtype=vp.float64)).sum().backward(); same(w @ f(N.eye(n), type, norm=norm).T, x.grad)


@pytest.mark.parametrize('name,norm', itertools.product(('fft', 'ifft', 'rfft', 'irfft', 'hfft', 'ihfft'), (None, 'ortho', 'forward')))
def test_fourier(name, norm):
    for sh in ((8,), (9,), (5, 6), (4, 3, 7)):
        x = rng.normal(size=sh)
        if name not in ('rfft', 'ihfft'): x = x + 1j * rng.normal(size=sh)
        same(getattr(R, name)(x, norm=norm), getattr(F, name)(x, norm=norm)); same(getattr(R, name)(x, 10, 0, norm), getattr(F, name)(x, 10, 0, norm)); same(getattr(R, name + 'n')(x, norm=norm), getattr(F, name + 'n')(x, norm=norm))
        if len(sh) > 1: same(getattr(R, name + '2')(x, norm=norm), getattr(F, name + '2')(x, norm=norm)); same(getattr(R, name + 'n')(x, s=(5, 4), norm=norm), getattr(F, name + 'n')(x, s=(5, 4), norm=norm))


@pytest.mark.parametrize('n', (127, 128))
@pytest.mark.parametrize('mu,bias', [(0., 0), (1.5, .2), (-.3, -.4)])
def test_hankel(n, mu, bias):
    r = N.logspace(-7, 1, 128); d = float(N.log(r[1] / r[0])); a = (r ** (mu + 1) * N.exp(-r ** 2 / 2))[:n]; o = R.fhtoffset(d, mu, -13.8, bias)
    assert abs(F.fhtoffset(d, mu, -13.8, bias) - o) < 1e-12; same(R.fht(a, d, mu, o, bias), F.fht(a, d, mu, o, bias)); same(R.ifht(a, d, mu, o, bias), F.ifht(a, d, mu, o, bias))


def test_sizes_and_workers():
    for n in (0, 1, 5, 7, 13, 97, 1000, 12345, 99991):
        for r in (False, True): assert F.next_fast_len(n, r) == R.next_fast_len(n, real=r) and F.prev_fast_len(n, r) == R.prev_fast_len(n, real=r)
    with F.set_workers(3): assert F.get_workers() == 3
    assert F.get_workers() == 1
    with pytest.raises(ValueError): F.fft([1., 2], norm='what')
    with pytest.raises(ValueError): F.dct([1., 2], 5)


def test_loggamma():
    z = rng.uniform(-12, 12, 600) + 1j * rng.uniform(-12, 12, 600); z = N.concatenate([z, z * 20, z / 100, [5 + 0j, 2, -2.5]])
    same(RS.loggamma(z), S.loggamma(z), 1e-11); x = rng.uniform(-3, 9, 50); N.testing.assert_allclose(as_np(S.loggamma(x)), RS.loggamma(x), rtol=1e-10, atol=1e-12)
