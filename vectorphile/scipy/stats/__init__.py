"""scipy.stats: distributions, tests, descriptions of samples, resampling and quasi-random numbers."""
from __future__ import annotations

from vectorphile.scipy.stats import _continuous, _discrete
from vectorphile.scipy.stats._dist import rv_continuous, rv_discrete, rv_histogram

globals().update(_continuous.ALL); globals().update(_discrete.ALL)
from vectorphile.scipy.stats import _describe
from vectorphile.scipy.stats._describe import *      # noqa: E402,F401,F403
from vectorphile.scipy.stats import _tests
from vectorphile.scipy.stats._tests import *         # noqa: E402,F401,F403
from vectorphile.scipy.stats import _compare
from vectorphile.scipy.stats._compare import *       # noqa: E402,F401,F403
from vectorphile.scipy.stats._multivariate import *  # noqa: E402,F401,F403


def __getattr__(name):
    if name == 'contingency':
        import types
        m = types.SimpleNamespace(chi2_contingency=_tests.chi2_contingency, expected_freq=_tests.expected_freq, margins=_tests.margins); globals()[name] = m; return m
    if name == 'gaussian_kde':
        from vectorphile.stats import gaussian_kde
        return gaussian_kde
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
