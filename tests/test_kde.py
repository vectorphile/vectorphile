"""vectorphile.stats.gaussian_kde against scipy."""
import numpy as np
import pytest

st = pytest.importorskip('scipy.stats')
from vectorphile.stats import gaussian_kde

R = np.random.default_rng(0)


@pytest.mark.parametrize('d', [1, 3])
@pytest.mark.parametrize('bw', [None, 'silverman', 0.4])
@pytest.mark.parametrize('weighted', [False, True])
def test_matches_scipy(d, bw, weighted):
    X, Q = R.normal(size=(d, 200)), R.normal(size=(d, 50))
    w = R.random(200) if weighted else None
    a, b = gaussian_kde(X, bw, w), st.gaussian_kde(X, bw, w)
    np.testing.assert_allclose(a(Q).tolist(), b(Q), rtol=1e-10)
    np.testing.assert_allclose(a.logpdf(Q).tolist(), b.logpdf(Q), rtol=1e-10)
    np.testing.assert_allclose(a.covariance.tolist(), b.covariance, rtol=1e-10)
    if d == 1:
        assert a.integrate_box_1d(-1, .5) == pytest.approx(b.integrate_box_1d(-1, .5))
    s = np.array(a.resample(20000, seed=1).tolist())
    np.testing.assert_allclose(np.cov(s), np.cov(X, aweights=w) + b.covariance, atol=.08)


def test_singular():
    with pytest.raises(ValueError):
        gaussian_kde([[1., 2, 3], [2, 4, 6]])
