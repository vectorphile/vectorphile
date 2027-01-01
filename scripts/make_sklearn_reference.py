"""Runs tests/sklearn_cases.py with the real scikit-learn and stores the numbers in tests/sklearn_reference.json.

    python scripts/make_sklearn_reference.py        needs scikit-learn 1.10 and NumPy (not needed to run the tests)
"""
import json
import pathlib
import sys
import types

import numpy
import sklearn
from sklearn import (calibration, covariance, cross_decomposition, dummy, isotonic, kernel_approximation, linear_model, metrics,
                     model_selection, multiclass, multioutput, random_projection)
from scipy.sparse import csr_matrix
from sklearn import neighbors
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import pairwise
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tests'))
import sklearn_cases  # noqa: E402

from sklearn import cluster, datasets, feature_extraction, feature_selection, manifold, preprocessing, tree, utils as _u  # noqa: E402
import sklearn.feature_extraction.image  # noqa: E402,F401
from sklearn.utils import arrayfuncs, class_weight, extmath, graph, multiclass as _mc, validation  # noqa: E402

utils = types.SimpleNamespace(**{k: v for m in (arrayfuncs, class_weight, extmath, graph, _mc, validation, _u) for k, v in vars(m).items() if not k.startswith('_')})
extras = types.SimpleNamespace(**{k: v for m in (cluster, feature_selection, manifold, preprocessing) for k, v in vars(m).items() if not k.startswith('_')})
lib = types.SimpleNamespace(**{m.__name__.split('.')[-1]: m for m in (calibration, covariance, cross_decomposition, dummy, isotonic, kernel_approximation, linear_model, metrics,
                                                                        model_selection, multiclass, multioutput, random_projection, pairwise)},
                            FrozenEstimator=FrozenEstimator, LogisticRegression=linear_model.LogisticRegression, Ridge=linear_model.Ridge, GaussianNB=GaussianNB, KNeighborsClassifier=KNeighborsClassifier, neighbors=neighbors, EllipticEnvelope=covariance.EllipticEnvelope, LocalOutlierFactor=neighbors.LocalOutlierFactor, LinearRegression=linear_model.LinearRegression, Lasso=linear_model.Lasso,
                            RidgeClassifier=linear_model.RidgeClassifier, feature_selection=feature_selection, tree=tree, datasets=datasets, image=feature_extraction.image, text=feature_extraction, utils=utils, extras=extras, csr_matrix=csr_matrix)
from sklearn.experimental import enable_halving_search_cv  # noqa: E402,F401
from sklearn import decomposition, ensemble, naive_bayes, svm  # noqa: E402

for k in 'MinMaxScaler MaxAbsScaler CategoricalNB FactorAnalysis NearestCentroid NearestNeighbors RadiusNeighborsClassifier VotingClassifier VotingRegressor StackingRegressor GridSearchCV KernelDensity HalvingGridSearchCV HalvingRandomSearchCV l1_min_c'.split():
    setattr(lib, k, next(getattr(m, k) for m in (preprocessing, naive_bayes, decomposition, neighbors, ensemble, model_selection, svm) if hasattr(m, k)))
out = {p.__name__: sklearn_cases.run(p, lib, numpy) for p in sklearn_cases.PARTS}
bad = [(k, v) for d in out.values() for k, v in d.items() if isinstance(v, str)]
assert not bad, bad
round_ = lambda v: [float(f'{x:.10g}') for x in v]
out = {k: {n: round_(v) for n, v in d.items()} for k, d in out.items()}
(ROOT / 'tests' / 'sklearn_reference.json').write_text(json.dumps({'scikit-learn': sklearn.__version__, 'numpy': numpy.__version__, 'parts': out}).replace('NaN', 'null'), encoding='utf-8')
print(sum(map(len, out.values())), 'cases')
