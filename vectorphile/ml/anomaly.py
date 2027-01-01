"""Anomaly detection: isolation forest, local outlier factor, a robust Gaussian envelope and the one-class SVM.

Every detector answers 1 for ordinary rows and -1 for anomalies; score_samples is lower the stranger a row is."""
import math

import vectorphile.numpy as np
from vectorphile.ml._arr import OutlierMixin, fitted, rng, same_width, table, warnings
from vectorphile.ml._base import BaseEstimator, _available_if
from vectorphile.ml.covariance import MinCovDet
from vectorphile.ml.neighbors import _K, _doubles, _ints, _Search
from vectorphile.ml.tree import ExtraTreeRegressor, Matrix


def _verdict(d): return np.where(d >= 0, 1, -1).astype('int64')


def _mean_path(n):
    """The mean depth at which a random tree isolates one of n rows"""
    n = np.asarray(n, dtype='float64'); m = np.maximum(n, 3.0)
    return np.where(n <= 1, 0.0, np.where(n <= 2, 1.0, 2.0 * (np.log(m - 1.0) + 0.5772156649015329) - 2.0 * (m - 1.0) / m))


class IsolationForest(OutlierMixin, BaseEstimator):
    """Random splits isolate an anomaly after fewer steps than an ordinary row (Liu, Ting and Zhou 2008)"""
    def __init__(self, *, n_estimators=100, max_samples='auto', contamination='auto', max_features=1.0, bootstrap=False, n_jobs=None, random_state=None, verbose=0, warm_start=False):
        self.n_estimators = n_estimators; self.max_samples = max_samples; self.contamination = contamination; self.max_features = max_features; self.bootstrap = bootstrap; self.n_jobs = n_jobs
        self.random_state = random_state; self.verbose = verbose; self.warm_start = warm_start

    def fit(self, X, y=None, sample_weight=None):
        X = table(X); n, p = X.shape; self.n_features_in_ = p; g = rng(self.random_state); m = self.max_samples; c = self.contamination
        if c != 'auto' and not 0 < c <= 0.5: raise ValueError(f"contamination must be 'auto' or between 0 and 0.5, not {c!r}")
        if m == 'auto': m = min(256, n)
        elif isinstance(m, float): m = max(1, int(m * n))
        elif m > n: warnings.warn(f'max_samples ({m}) is greater than the total number of samples ({n}). max_samples will be set to n_samples for estimation.', stacklevel=2); m = n
        self.max_samples_ = m; k = self.max_features if isinstance(self.max_features, int) else max(1, int(self.max_features * p)); deep = int(math.ceil(math.log2(max(m, 2)))); w = None
        if sample_weight is not None: w = np.asarray(sample_weight, dtype='float64'); w = w / w.sum()
        keep = self.warm_start and hasattr(self, 'estimators_'); self.estimators_ = self.estimators_ if keep else []; self.estimators_features_ = self.estimators_features_ if keep else []
        for _ in range(self.n_estimators - len(self.estimators_)):
            rows = g.randint(0, n, m) if self.bootstrap and w is None else g.choice(n, m, replace=self.bootstrap, p=w) if w is not None else g.permutation(n)[:m]
            cols = np.sort(g.permutation(p)[:k]); part = X[rows][:, cols]
            self.estimators_.append(ExtraTreeRegressor(max_features=1, max_depth=deep, random_state=int(g.randint(0, 2 ** 31 - 1))).fit(part, g.uniform(size=m))); self.estimators_features_.append(cols)
        self._paths = [np.asarray(t.tree_.depths(), dtype='float64') + _mean_path(t.tree_.n_node_samples) for t in self.estimators_]
        self.offset_ = -0.5 if c == 'auto' else float(np.percentile(self.score_samples(X), 100.0 * c))
        return self

    def score_samples(self, X):
        """Minus the anomaly score of the paper: near -1 for anomalies, above -0.5 for ordinary rows"""
        fitted(self, 'estimators_'); X = same_width(self, table(X)); total = np.zeros(X.shape[0]); whole = Matrix(X)
        for t, cols, path in zip(self.estimators_, self.estimators_features_, self._paths): total = total + path[t.apply(whole if len(cols) == X.shape[1] else X[:, cols])]
        unit = float(_mean_path(self.max_samples_)) * len(self.estimators_)
        return -(2.0 ** (-total / unit)) if unit else -np.ones(X.shape[0])

    def decision_function(self, X): return self.score_samples(X) - self.offset_
    def predict(self, X): return _verdict(self.decision_function(X))


_novel = _available_if(lambda self: self.novelty)


class LocalOutlierFactor(_Search):
    """How much sparser a row's surroundings are than its neighbours' (Breunig et al. 2000). novelty=True judges new rows, False the rows it was fitted on"""
    _estimator_type = 'outlier_detector'
    def __init__(self, n_neighbors=20, *, algorithm='auto', leaf_size=30, metric='minkowski', p=2, metric_params=None, contamination='auto', novelty=False, n_jobs=None):
        self.n_neighbors = n_neighbors; self.algorithm = algorithm; self.leaf_size = leaf_size; self.metric = metric; self.p = p; self.metric_params = metric_params; self.contamination = contamination; self.novelty = novelty; self.n_jobs = n_jobs

    def _near(self, X):
        k = self.n_neighbors_; Q, own = self._query(X); T = self._fit_X; d, i = _K.knn(T.flat(), T.n, Q.flat(), Q.n, T.p, k, self._code[0], self._code[1], int(own))
        return np.array(_doubles(d)).reshape(Q.n, k), np.array(_ints(i)).reshape(Q.n, k)

    def _density(self, d, i): return 1.0 / (np.maximum(d, self._reach[i]).mean(axis=1) + 1e-10)

    def fit(self, X, y=None):
        self._fit_rows(X); n = self.n_samples_fit_; c = self.contamination
        if c != 'auto' and not 0 < c <= 0.5: raise ValueError(f"contamination must be 'auto' or between 0 and 0.5, not {c!r}")
        if n < 2: raise ValueError('LocalOutlierFactor needs at least two rows.')
        if self.n_neighbors > n: warnings.warn(f'n_neighbors ({self.n_neighbors}) is greater than the total number of samples ({n}). n_neighbors will be set to (n_samples - 1) for estimation.', stacklevel=2)
        self.n_neighbors_ = max(1, min(self.n_neighbors, n - 1)); d, i = self._near(None); self._reach = d[:, -1]; self._lrd = self._density(d, i)
        self.negative_outlier_factor_ = -(self._lrd[i] / self._lrd[:, None]).mean(axis=1); self.offset_ = -1.5 if c == 'auto' else float(np.percentile(self.negative_outlier_factor_, 100.0 * c))
        if not self.novelty and float(self.negative_outlier_factor_.min()) < -1e7: warnings.warn('Duplicate values are leading to incorrect results. Increase the number of neighbors for more accurate results.', stacklevel=2)
        return self

    @_available_if(lambda self: not self.novelty)
    def fit_predict(self, X, y=None):
        self.fit(X); return _verdict(self.negative_outlier_factor_ - self.offset_)

    @_novel
    def score_samples(self, X): d, i = self._near(X); return -(self._lrd[i] / self._density(d, i)[:, None]).mean(axis=1)
    @_novel
    def decision_function(self, X): return self.score_samples(X) - self.offset_
    @_novel
    def predict(self, X): return _verdict(self.decision_function(X))


class EllipticEnvelope(OutlierMixin, MinCovDet):
    """Rows far from a robustly fitted Gaussian"""
    def __init__(self, *, store_precision=True, assume_centered=False, support_fraction=None, contamination=0.1, random_state=None):
        super().__init__(store_precision=store_precision, assume_centered=assume_centered, support_fraction=support_fraction, random_state=random_state); self.contamination = contamination

    def fit(self, X, y=None): super().fit(X); self.offset_ = float(np.percentile(-self.dist_, 100.0 * self.contamination)); return self
    def score_samples(self, X): return -self.mahalanobis(X)
    def decision_function(self, X): return self.score_samples(X) - self.offset_
    def predict(self, X): return _verdict(self.decision_function(X))

    def score(self, X, y, sample_weight=None):
        from vectorphile.ml.metrics import accuracy_score
        return float(accuracy_score(y.tolist() if hasattr(y, 'tolist') else y, self.predict(X).tolist(), sample_weight=sample_weight))


from vectorphile.ml.svm import OneClassSVM  # noqa: E402,F401  (libsvm's one-class solver)

__all__ = ['IsolationForest', 'LocalOutlierFactor', 'EllipticEnvelope', 'OneClassSVM']
