"""Distributions of vectorphile.scipy.stats, against values known in closed form or from independent high-precision integrals."""
import math

import pytest

import vectorphile.numpy as np
import vectorphile.scipy.stats as st
from vectorphile.scipy import special as sp


@pytest.mark.parametrize('name,shapes,stats,entropy', [
    ('crystalball', (2.0, 3.0), (-0.08620576370662143, math.inf, math.nan, math.nan), 1.5028381809097855),
    ('trapezoid', (0.2, 0.8), (0.5, 0.05666666666666693, 0.0, -1.0671280276816708), -0.09814355131420992),
    ('exponpow', (2.697119160358469,), (0.7662233066766485, 0.05900404927490589, -0.3473477483794558, -0.4213735623966093), -0.023913603815650185),
    ('kstwo', (10,), (0.25919311490649055, 0.006375655442925868, 0.81637733705962, 0.6994653406034024), -1.177290747736994),
])
def test_moments_and_entropy(name, shapes, stats, entropy):
    d = getattr(st, name)
    for got, want in zip(d.stats(*shapes, moments='mvsk'), stats): assert float(got) == pytest.approx(want, rel=1e-7, abs=1e-9, nan_ok=True)
    assert float(d.entropy(*shapes)) == pytest.approx(entropy, rel=1e-7)


def test_stable_special_cases():
    x = np.array([-30.0, -2.0, 0.0, 0.4, 3.0, 200.0])
    for shapes, other in (((2.0, 0.0), st.norm(0, math.sqrt(2))), ((1.0, 0.0), st.cauchy()), ((0.5, 1.0), st.levy())):
        for f in ('pdf', 'cdf'):
            for a, b in zip(getattr(st.levy_stable, f)(x, *shapes).tolist(), getattr(other, f)(x).tolist()): assert a == pytest.approx(b, rel=1e-9, abs=1e-13)
    tail = 1.5 / (math.pi * 1e8)                                         # density far out: (1 + beta) / (pi x^2) for alpha = 1
    assert float(st.levy_stable.pdf(1e4, 1.0, 0.5)) == pytest.approx(tail, rel=2e-3)
    q = np.array([0.01, 0.3, 0.99]); assert st.levy_stable.cdf(st.levy_stable.ppf(q, 1.8, -0.5), 1.8, -0.5).tolist() == pytest.approx(q.tolist(), rel=1e-10)


def test_quantiles_return():
    q = np.array([0.001, 0.2, 0.5, 0.95])
    for name, s in (('alpha', (3.57,)), ('norminvgauss', (1.25, 0.5)), ('genhyperbolic', (0.5, 1.5, -0.5)), ('rel_breitwigner', (36.5,))):
        d = getattr(st, name); assert d.cdf(d.ppf(q, *s), *s).tolist() == pytest.approx(q.tolist(), rel=1e-9); assert d.sf(d.isf(q, *s), *s).tolist() == pytest.approx(q.tolist(), rel=1e-9)


def test_bessel_far_out():
    for x in (999.0, 1001.0, 1e6, 1e12, 1e300):
        assert float(sp.kve(0.5, x)) == pytest.approx(math.sqrt(math.pi / 2) / math.sqrt(x), rel=1e-13)
        assert float(sp.ive(0.5, x)) == pytest.approx(1 / math.sqrt(2 * math.pi) / math.sqrt(x), rel=1e-13)
    for x in (999.0, 1001.0, 1e6): assert float(sp.jv(0.5, x)) == pytest.approx(math.sqrt(2 / (math.pi * x)) * math.sin(x), rel=1e-9)


def test_poisson_binomial_tail():
    assert st.poisson_binom.sf(3, [0.1, 0.5, 0.9]) == 0
    assert float(st.poisson_binom.sf(2, [0.1, 0.5, 0.9])) == pytest.approx(0.045, rel=1e-14)


def test_far_tails():
    """Where 1 - cdf is 0 as a number, its logarithm still has all digits"""
    s = st
    for got, want in ((s.geom.logsf(1e4, 0.5), -1e4 * math.log(2)), (s.rayleigh.logsf(100.0), -5000.0), (s.weibull_min.logsf(1e4, 1.5), -1e6), (s.logistic.logcdf(-900.0), -900.0),
                      (s.nct.logsf(1e4, 14, 0.24045031331198066), -111.82634596922708), (s.ncx2.logpdf(1e4, 21, 1.0560465975116415), -4858.641839175316)): assert float(got) == pytest.approx(want, rel=1e-9)
    assert float(s.vonmises.cdf(math.inf, 2.0)) == 1.0 and float(s.vonmises.sf(math.inf, 2.0)) == 0.0


def test_kolmogorov_smirnov_exact():
    assert float(st.ksone.mean(5)) == pytest.approx(0.25104, abs=1e-14)
    assert float(st.ksone.entropy(40)) == pytest.approx(-1.6015840058997, abs=1e-11)
    assert float(st.ksone.pdf(0.25, 2)) == pytest.approx(1.5, abs=1e-13)
