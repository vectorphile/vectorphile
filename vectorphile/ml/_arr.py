"""What the array-based estimators share: input checks, class labels, random generators, mixins."""
import warnings

import vectorphile.numpy as np
from vectorphile.ml._base import BaseEstimator


class NotFittedError(ValueError, AttributeError):
    """predict or transform was called before fit"""


class ConvergenceWarning(UserWarning):
    """An iterative fit stopped before it converged"""


def table(X, name='X'):
    """X as an n by p array of float64 without gaps"""
    if hasattr(X, 'toarray'): X = X.toarray()
    elif hasattr(X, 'to_numpy'): X = X.to_numpy()
    X = np.array(X, dtype='float64')
    if X.ndim != 2: raise ValueError(f'Expected 2D array, got {X.ndim}D array instead. Reshape {name} with {name}.reshape(-1, 1) for one column or {name}.reshape(1, -1) for one row.')
    if X.shape[0] == 0: raise ValueError(f'{name} has no rows.')
    if not bool(np.all(np.isfinite(X))): raise ValueError(f'Input {name} contains NaN or infinity.')
    return X


def column(y, n=None, name='y', dtype='float64'):
    """y as a flat array of numbers"""
    if hasattr(y, 'to_numpy'): y = y.to_numpy()
    y = np.array(y, dtype=dtype)
    if y.ndim == 2 and y.shape[1] == 1: y = y.reshape(-1)
    if y.ndim != 1: raise ValueError(f'{name} should be a 1d array, got an array of shape {y.shape} instead.')
    if n is not None and len(y) != n: raise ValueError(f'Found input variables with inconsistent numbers of samples: [{n}, {len(y)}]')
    return y


def labels(y):
    """The labels as plain Python values"""
    y = y.tolist() if hasattr(y, 'tolist') else list(y)
    return [v[0] if isinstance(v, (list, tuple)) and len(v) == 1 else v for v in y]


def classes_of(y):
    """(sorted distinct labels as an array, the position of every label in it)"""
    y = labels(y)
    c = sorted(set(y)); at = {v: i for i, v in enumerate(c)}
    return np.asarray(c), np.asarray([at[v] for v in y], dtype='int64')


def rng(random_state):
    if random_state is None: return np.random.RandomState()
    if isinstance(random_state, int): return np.random.RandomState(random_state)
    return random_state


def fitted(est, name):
    if not hasattr(est, name): raise NotFittedError(f"This {type(est).__name__} instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")


def same_width(est, X):
    if X.shape[1] != est.n_features_in_: raise ValueError(f'X has {X.shape[1]} features, but {type(est).__name__} is expecting {est.n_features_in_} features as input.')
    return X


def rows(X, idx):
    """The chosen rows of a table, whatever kind of table it is"""
    from vectorphile.ml.model_selection import _safe_indexing
    return _safe_indexing(X, idx.tolist() if hasattr(idx, 'tolist') else list(idx))


def r2_of(y, p, sample_weight=None):
    from vectorphile.ml.metrics import r2_score
    return float(r2_score(y, p, sample_weight=sample_weight))


class ClassifierMixin:
    _estimator_type = 'classifier'
    def score(self, X, y, sample_weight=None):
        """The share of right answers"""
        from vectorphile.ml.metrics import accuracy_score
        p = self.predict(X); return float(accuracy_score(y.tolist() if hasattr(y, 'tolist') else y, p.tolist() if hasattr(p, 'tolist') else p, sample_weight=sample_weight))


class RegressorMixin:
    _estimator_type = 'regressor'
    def score(self, X, y, sample_weight=None):
        """R², the share of the variance explained"""
        return r2_of(y, self.predict(X), sample_weight)


class TransformerMixin:
    def fit_transform(self, X, y=None, **fit_params):
        return (self.fit(X, **fit_params) if y is None else self.fit(X, y, **fit_params)).transform(X)


class ClusterMixin:
    _estimator_type = 'clusterer'
    def fit_predict(self, X, y=None, **kwargs):
        self.fit(X, **kwargs); return self.labels_


class OutlierMixin:
    _estimator_type = 'outlier_detector'
    def fit_predict(self, X, y=None, **kwargs): return self.fit(X, **kwargs).predict(X)


class DensityMixin:
    _estimator_type = 'density_estimator'
    def score(self, X, y=None): return None


class MetaEstimatorMixin: pass


class ClassNamePrefixFeaturesOutMixin:
    def get_feature_names_out(self, input_features=None):
        return np.asarray([f'{type(self).__name__.lower()}{i}' for i in range(self._n_features_out)], dtype=object)


class OneToOneFeatureMixin:
    def get_feature_names_out(self, input_features=None):
        return np.asarray(list(input_features) if input_features is not None else [f'x{i}' for i in range(self.n_features_in_)], dtype=object)


def is_clusterer(est): return getattr(est, '_estimator_type', None) == 'clusterer' or type(est).__module__ == 'vectorphile.ml.cluster'
def is_outlier_detector(est): return getattr(est, '_estimator_type', None) == 'outlier_detector' or type(est).__module__ == 'vectorphile.ml.anomaly'


__all__ = ['BaseEstimator', 'warnings', 'np']
