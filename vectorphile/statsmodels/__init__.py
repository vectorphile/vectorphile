"""vectorphile.statsmodels: statsmodels' models and tests, computed by vectorphile.

    import vectorphile.statsmodels.api as sm
    results = sm.OLS(y, sm.add_constant(x)).fit()
    print(results.summary())

The module paths are statsmodels' own (regression.linear_model, genmod, discrete, tsa, stats, tools, ...), so code
written for statsmodels needs its import changed and nothing else.  Inputs may be vectorphile arrays, lists, or
vectorphile.pandas tables; with a table the parameters come back as a column labelled with the names of its columns.

The numbers are checked against statsmodels 0.15.0 itself: tests/test_statsmodels.py compares every case of
tests/statsmodels_cases.txt with what statsmodels returned for it.
"""
import importlib as _importlib

__version__ = '0.15.0'
_SUBMODULES = ('api', 'base', 'discrete', 'distributions', 'formula', 'genmod', 'nonparametric', 'regression', 'robust', 'sandbox', 'stats', 'tools', 'tsa')


def __getattr__(name):
    if name in _SUBMODULES: return _importlib.import_module('vectorphile.statsmodels.' + name)
    raise AttributeError('module %r has no attribute %r' % (__name__, name))


def __dir__(): return sorted(list(globals()) + list(_SUBMODULES))
