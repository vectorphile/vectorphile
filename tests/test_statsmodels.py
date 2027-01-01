"""vectorphile.statsmodels against real statsmodels 0.15.0.

tests/statsmodels_reference.json holds what statsmodels itself returned for every expression of
tests/statsmodels_cases.txt; scripts/make_statsmodels_reference.py writes it.  Here the same expressions run on
vectorphile.statsmodels, from the same whole-number-made data, and must agree within the tolerance of their section.
"""
import importlib
import json
import math
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import statsmodels_harness as H       # noqa: E402
import vectorphile as vp       # noqa: E402
import vectorphile.numpy as np       # noqa: E402
import vectorphile.statsmodels.api as sm       # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
CASES = H.read_cases(os.path.join(HERE, 'statsmodels_cases.txt'))
with open(os.path.join(HERE, 'statsmodels_reference.json')) as _f:
    REFERENCE = json.load(_f)['values']


def test_every_case_has_a_reference():
    names = [name for _, _, name, _ in CASES]
    assert len(names) == len(set(names)) == len(REFERENCE)
    assert all(name in REFERENCE for name in names)


@pytest.mark.parametrize('section,tol,name,expression', CASES, ids=[c[2] for c in CASES])
def test_same_as_statsmodels(section, tol, name, expression):
    d = H.difference(H.evaluate(expression), REFERENCE[name])
    assert not isinstance(d, str), d
    assert d <= tol, '%s: differs from statsmodels by %.3g (allowed %g, section %r)' % (name, d, tol, section)


def test_every_submodule_imports():
    import vectorphile.statsmodels as package
    assert vp.statsmodels is package
    for name in package._SUBMODULES: assert getattr(package, name) is importlib.import_module('vectorphile.statsmodels.' + name)
    for path in ('tsa.api', 'stats.api', 'formula.api', 'nonparametric.api', 'tsa.arima.model', 'tsa.statespace.sarimax', 'robust.robust_linear_model', 'regression.quantile_regression',
                 'distributions.empirical_distribution', 'sandbox.nonparametric.kernels'):
        importlib.import_module('vectorphile.statsmodels.' + path)
    with pytest.raises(AttributeError): package.no_such_module


def test_what_is_missing_says_so():
    """Options that are not written raise NotImplementedError instead of returning something else"""
    y = H.AR(60)
    with pytest.raises(NotImplementedError): sm.tsa.SARIMAX(y, order=(1, 0, 0), measurement_error=True)
    with pytest.raises(NotImplementedError): sm.tsa.ARIMA(y, order=(1, 0, 0)).fit(method='hannan_rissanen')
    with pytest.raises(NotImplementedError): sm.nonparametric.KDEUnivariate(y).fit(kernel='epa', fft=False).cdf
    with pytest.raises(NotImplementedError): sm.nonparametric.KDEUnivariate(y).fit(kernel='epa')


def test_autoreg_serial_correlation_has_numbers():
    """statsmodels 0.15.0 returns a table of NaN here (its column names do not match); vectorphile returns the test"""
    table = sm.tsa.AutoReg(H.AR(150), 2).fit().test_serial_correlation(lags=4)
    assert list(table.columns) == ['Ljung-Box', 'LB P-value', 'DF']
    values = table.to_numpy()
    assert bool(np.all(np.isfinite(values[-1]))) and 0.0 <= float(values[-1][1]) <= 1.0


def test_arima_fit_is_a_maximum():
    """At the fitted parameters the gradient of the log-likelihood is close to zero and nearby parameters are worse"""
    model = sm.tsa.ARIMA(H.AR(150), order=(1, 0, 1)); res = model.fit(); p = np.asarray(res.params)
    assert float(np.max(np.abs(model.score(p)))) < 1e-3
    for j in range(p.shape[0]):
        for step in (-0.01, 0.01):
            q = p.tolist(); q[j] += step
            assert model.loglike(q) < res.llf


def test_lowess_of_a_line_is_the_line():
    x = np.linspace(0.0, 10.0, 41); fit = sm.nonparametric.lowess(3.0 - 0.5 * x, x, frac=0.3)
    assert float(np.max(np.abs(fit[:, 1] - (3.0 - 0.5 * x)))) < 1e-10


def test_kde_is_a_density():
    d = sm.nonparametric.KDEUnivariate(H.N(200, 4)).fit(); step = float(d.support[1] - d.support[0]); cdf = d.cdf
    assert abs(float(np.sum(d.density)) * step - 1.0) < 1e-3
    assert bool(np.all(cdf[1:] >= cdf[:-1])) and abs(float(cdf[-1]) - 1.0) < 2e-3


def test_rlm_ignores_what_ols_cannot():
    """Gross outliers move least squares and barely move the robust fit"""
    x, clean = H.X(), H.Y(); dirty = clean + 40.0 * (np.arange(60) % 15 == 7)
    truth = np.asarray(sm.OLS(clean, x).fit().params)
    ols = float(np.max(np.abs(np.asarray(sm.OLS(dirty, x).fit().params) - truth)))
    rlm = float(np.max(np.abs(np.asarray(sm.RLM(dirty, x, M=sm.robust.norms.TukeyBiweight()).fit().params) - truth)))
    assert rlm < 0.1 and ols > 5 * rlm


def test_quantreg_splits_the_data_at_its_quantile():
    for q in (0.2, 0.5, 0.8):
        res = sm.QuantReg(H.Y(120, 3, 2), H.X(120, 3, 2)).fit(q=q); below = float(np.mean(np.asarray(res.resid) < 0))
        assert abs(below - q) < 0.05
        assert math.isnan(res.rsquared)
