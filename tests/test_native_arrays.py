"""vectorphile's own arrays go through every scaler, pipeline and search, not only NumPy's arrays and lists."""
import warnings

import numpy as onp
import pytest

import vectorphile.numpy as np
from vectorphile import ml, preprocessing
from vectorphile.model_selection import GridSearchCV, cross_val_score

RNG = onp.random.default_rng(0)
X = RNG.normal(size=(90, 4)) + 3
Y = (X[:, 0] > 3).astype(int)
SCALERS = ['StandardScaler', 'MinMaxScaler', 'MaxAbsScaler', 'RobustScaler', 'Normalizer', 'PowerTransformer', 'QuantileTransformer',
           'PolynomialFeatures', 'KBinsDiscretizer', 'SplineTransformer', 'Binarizer', 'FunctionTransformer']


@pytest.mark.parametrize('dtype', ['float64', 'float32', 'int64'])
@pytest.mark.parametrize('name', SCALERS)
def test_scalers_take_native_arrays(name, dtype):
    cls = getattr(preprocessing, name, None)
    if cls is None:
        pytest.skip('not in this version')
    kw = {'n_quantiles': 20} if name == 'QuantileTransformer' else {'encode': 'ordinal'} if name == 'KBinsDiscretizer' else {}
    data = X.astype(dtype)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        want = onp.asarray(cls(**kw).fit_transform(data), dtype='float64')
        got = onp.asarray(cls(**kw).fit_transform(np.asarray(data)), dtype='float64')
    onp.testing.assert_allclose(got, want, rtol=1e-6)


def test_pipeline_search_on_native_arrays():
    pipe = ml.Pipeline([('poly', preprocessing.PolynomialFeatures(degree=2)), ('scale', preprocessing.StandardScaler()), ('clf', ml.LogisticRegression(max_iter=500))])
    x, y = np.asarray(X), np.asarray(Y)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        assert min(cross_val_score(pipe, x, y, cv=3)) > 0.8
        grid = GridSearchCV(pipe, {'clf__C': [0.1, 1.0]}, cv=3).fit(x, y)
    assert grid.best_score_ > 0.8


def test_flags():
    a = np.zeros((4, 3))
    assert a.flags.c_contiguous and a.flags['C_CONTIGUOUS'] and not a.flags['F'] and a.flags.writeable
    assert np.zeros(5).flags.f_contiguous and (a + 1j).flags.c_contiguous
    with pytest.raises(KeyError):
        a.flags['NOPE']
    assert complex(np.asarray([2.0])) == 2 + 0j
