"""Nearest-neighbour models on vectorphile's native neighbour search (_vp_kern).

NearestNeighbors, KNeighborsClassifier / Regressor, RadiusNeighborsClassifier / Regressor and NearestCentroid with
scikit-learn's parameters and semantics: minkowski (any p), euclidean, manhattan, chebyshev and cosine metrics; uniform,
distance or callable weights; ties broken toward the lower training index; kneighbors() without X excludes each point
itself. The search is brute force in C, parallel over queries.
"""
import array as _array
import math

from vectorphile.ml._base import BaseEstimator, _available_if, accuracy, r2
from vectorphile.ml.tree import Matrix, _vector

try:
    from vectorphile._core import _vp_kern as _K
except ImportError as e:  # pragma: no cover
    raise ImportError("vectorphile's native kernel module (_vp_kern) is missing. Build it with scripts/build_vp_core_win.bat "
                      "(Windows) or scripts/build_vp_core_linux.sh.") from e

_METRICS = {'euclidean': 0, 'l2': 0, 'manhattan': 1, 'cityblock': 1, 'l1': 1, 'minkowski': 2, 'chebyshev': 3,
            'infinity': 3, 'cosine': 4}


def _metric_code(metric, p):
    if callable(metric) or metric not in _METRICS:
        raise ValueError(f'Unsupported metric {metric!r}; use one of {sorted(_METRICS)}.')
    m = _METRICS[metric]
    if m == 2:
        if p is None or p == 2:
            return 0, 2.0
        if p == 1:
            return 1, 1.0
        if p == float('inf'):
            return 3, 1.0
        if p <= 0:
            raise ValueError('Minkowski p must be positive.')
        return 2, float(p)
    return m, 2.0


def _ints(b):
    a = _array.array('i'); a.frombytes(b); return a


def _doubles(b):
    a = _array.array('d'); a.frombytes(b); return a


class _Search(BaseEstimator):
    """Fitted training rows plus native k-nearest and radius queries."""

    def _fit_rows(self, X):
        self._fit_X = Matrix(X).copy()
        if self._fit_X.n == 0:
            raise ValueError('Cannot fit on an empty dataset.')
        self.n_samples_fit_ = self._fit_X.n
        self.n_features_in_ = self._fit_X.p
        self.effective_metric_ = self.metric
        self._code = _metric_code(self.metric, self.p)

    def _query(self, X):
        if not hasattr(self, '_fit_X'):
            raise RuntimeError(f'{type(self).__name__} is not fitted yet; call fit() first.')
        if X is None:
            return self._fit_X, True
        Q = Matrix(X)
        if Q.p != self._fit_X.p:
            raise ValueError(f'X has {Q.p} features, the model was fitted with {self._fit_X.p}.')
        return Q, False

    def kneighbors(self, X=None, n_neighbors=None, return_distance=True):
        k = int(n_neighbors or getattr(self, 'n_neighbors', 5))
        Q, skip = self._query(X)
        T = self._fit_X
        d, i = _K.knn(T.flat(), T.n, Q.flat(), Q.n, T.p, k, self._code[0], self._code[1], int(skip))
        d, i = _doubles(d), _ints(i)
        idx = [list(i[q * k:(q + 1) * k]) for q in range(Q.n)]
        if not return_distance:
            return idx
        return [list(d[q * k:(q + 1) * k]) for q in range(Q.n)], idx

    def radius_neighbors(self, X=None, radius=None, return_distance=True, sort_results=True):
        Q, skip = self._query(X)
        T = self._fit_X
        r = getattr(self, 'radius', 1.0) if radius is None else radius
        c, i, d = _K.radius(T.flat(), T.n, Q.flat(), Q.n, T.p, float(r), self._code[0], self._code[1], int(skip))
        c, i, d = _ints(c), _ints(i), _doubles(d)
        idx, dist, o = [], [], 0
        for n in c:
            idx.append(list(i[o:o + n])); dist.append(list(d[o:o + n])); o += n
        return (dist, idx) if return_distance else idx

    def kneighbors_graph(self, X=None, n_neighbors=None, mode='connectivity'):
        """Rows of {column: value} (sparse adjacency): 1.0 or the distance for each neighbour."""
        dist, idx = self.kneighbors(X, n_neighbors)
        return [{j: (1.0 if mode == 'connectivity' else dv) for j, dv in zip(ix, ds)} for ds, ix in zip(dist, idx)]


def _radius_graph(self, X=None, radius=None, mode='connectivity', sort_results=False):
    """A sparse table of rows by training rows: 1, or the distance, where one lies within the radius"""
    import vectorphile.numpy as np
    from vectorphile.scipy.sparse import csr_matrix
    if mode not in ('connectivity', 'distance'):
        raise ValueError(f'Unsupported mode {mode!r}; use "connectivity" or "distance".')
    dist, idx = self.radius_neighbors(X, radius)
    ptr = [0]
    for r in idx: ptr.append(ptr[-1] + len(r))
    flat = [1.0] * ptr[-1] if mode == 'connectivity' else [v for r in dist for v in r]
    return csr_matrix((np.array(flat, dtype='float64'), np.array([j for r in idx for j in r], dtype='int64'), np.array(ptr, dtype='int64')), shape=(len(idx), self.n_samples_fit_))


class NearestNeighbors(_Search):
    """Unsupervised neighbour search."""

    def __init__(self, n_neighbors=5, radius=1.0, algorithm='auto', leaf_size=30, metric='minkowski', p=2,
                 metric_params=None, n_jobs=None):
        self.n_neighbors = n_neighbors; self.radius = radius; self.algorithm = algorithm; self.leaf_size = leaf_size
        self.metric = metric; self.p = p; self.metric_params = metric_params; self.n_jobs = n_jobs

    def fit(self, X, y=None):
        self._fit_rows(X)
        return self


def _weights(dist_rows, weights):
    if weights in (None, 'uniform'):
        return [[1.0] * len(r) for r in dist_rows]
    if weights == 'distance':
        out = []
        for r in dist_rows:
            if any(v == 0 for v in r):   # exact matches take all the weight (scikit-learn semantics)
                out.append([1.0 if v == 0 else 0.0 for v in r])
            else:
                out.append([1.0 / v for v in r])
        return out
    if callable(weights):
        return [list(weights(r)) for r in dist_rows]
    raise ValueError("weights must be 'uniform', 'distance' or a callable.")


class _Classifier:
    def _set_classes(self, y, n):
        yl = _vector(y, n)
        self.classes_ = sorted(set(yl), key=lambda v: (str(type(v)), v))
        index = {c: i for i, c in enumerate(self.classes_)}
        self._yi = [index[v] for v in yl]

    def _vote(self, dist_rows, idx_rows):
        K = len(self.classes_)
        out = []
        for ws, ix in zip(_weights(dist_rows, self.weights), idx_rows):
            pr = [0.0] * K
            for w, j in zip(ws, ix):
                pr[self._yi[j]] += w
            s = sum(pr)
            out.append([v / s for v in pr] if s > 0 else pr)
        return out

    def score(self, X, y, sample_weight=None):
        return accuracy(self.predict(X), y, sample_weight)


class _Regressor:
    def _set_targets(self, y, n):
        yl = _vector(y, n)
        self._multi = bool(yl) and hasattr(yl[0], '__len__')
        self._y = [[float(v) for v in r] for r in yl] if self._multi else [float(v) for v in yl]

    def _average(self, dist_rows, idx_rows):
        out = []
        for ws, ix in zip(_weights(dist_rows, self.weights), idx_rows):
            s = sum(ws)
            if not ix or s == 0:
                out.append([math.nan] * len(self._y[0]) if self._multi else math.nan)
            elif self._multi:
                out.append([sum(w * self._y[j][t] for w, j in zip(ws, ix)) / s for t in range(len(self._y[0]))])
            else:
                out.append(sum(w * self._y[j] for w, j in zip(ws, ix)) / s)
        return out

    def score(self, X, y, sample_weight=None):
        return r2(self.predict(X), y, sample_weight)


class KNeighborsClassifier(_Classifier, _Search):
    def __init__(self, n_neighbors=5, weights='uniform', algorithm='auto', leaf_size=30, p=2, metric='minkowski',
                 metric_params=None, n_jobs=None):
        self.n_neighbors = n_neighbors; self.weights = weights; self.algorithm = algorithm; self.leaf_size = leaf_size
        self.p = p; self.metric = metric; self.metric_params = metric_params; self.n_jobs = n_jobs

    def fit(self, X, y):
        self._fit_rows(X)
        self._set_classes(y, self._fit_X.n)
        return self

    def predict_proba(self, X):
        dist, idx = self.kneighbors(X)
        return self._vote(dist, idx)

    def predict(self, X):
        return [self.classes_[max(range(len(r)), key=r.__getitem__)] for r in self.predict_proba(X)]


class KNeighborsRegressor(_Regressor, _Search):
    def __init__(self, n_neighbors=5, weights='uniform', algorithm='auto', leaf_size=30, p=2, metric='minkowski',
                 metric_params=None, n_jobs=None):
        self.n_neighbors = n_neighbors; self.weights = weights; self.algorithm = algorithm; self.leaf_size = leaf_size
        self.p = p; self.metric = metric; self.metric_params = metric_params; self.n_jobs = n_jobs

    def fit(self, X, y):
        self._fit_rows(X)
        self._set_targets(y, self._fit_X.n)
        return self

    def predict(self, X):
        dist, idx = self.kneighbors(X)
        return self._average(dist, idx)


class RadiusNeighborsClassifier(_Classifier, _Search):
    def __init__(self, radius=1.0, weights='uniform', algorithm='auto', leaf_size=30, p=2, metric='minkowski',
                 outlier_label=None, metric_params=None, n_jobs=None):
        self.radius = radius; self.weights = weights; self.algorithm = algorithm; self.leaf_size = leaf_size
        self.p = p; self.metric = metric; self.outlier_label = outlier_label; self.metric_params = metric_params
        self.n_jobs = n_jobs

    def fit(self, X, y):
        self._fit_rows(X)
        self._set_classes(y, self._fit_X.n)
        if self.outlier_label == 'most_frequent':
            counts = [0] * len(self.classes_)
            for v in self._yi:
                counts[v] += 1
            self.outlier_label_ = self.classes_[max(range(len(counts)), key=counts.__getitem__)]
        else:
            self.outlier_label_ = self.outlier_label
        return self

    def _proba_idx(self, X):
        dist, idx = self.radius_neighbors(X)
        out = self._vote(dist, idx)
        for r, ix in zip(out, idx):
            if not ix:
                if self.outlier_label_ is None:
                    raise ValueError('No neighbours within the radius for some samples; set outlier_label or a larger radius.')
                if self.outlier_label_ in self.classes_:
                    r[self.classes_.index(self.outlier_label_)] = 1.0
        return out, idx

    def predict_proba(self, X):
        return self._proba_idx(X)[0]

    def predict(self, X):
        prob, idx = self._proba_idx(X)
        return [self.outlier_label_ if not ix else self.classes_[max(range(len(r)), key=r.__getitem__)]
                for r, ix in zip(prob, idx)]


class RadiusNeighborsRegressor(_Regressor, _Search):
    def __init__(self, radius=1.0, weights='uniform', algorithm='auto', leaf_size=30, p=2, metric='minkowski',
                 metric_params=None, n_jobs=None):
        self.radius = radius; self.weights = weights; self.algorithm = algorithm; self.leaf_size = leaf_size
        self.p = p; self.metric = metric; self.metric_params = metric_params; self.n_jobs = n_jobs

    def fit(self, X, y):
        self._fit_rows(X)
        self._set_targets(y, self._fit_X.n)
        return self

    def predict(self, X):
        """Samples with no training point within the radius predict NaN (as in scikit-learn)."""
        dist, idx = self.radius_neighbors(X)
        return self._average(dist, idx)


_euclid = _available_if(lambda self: self.metric == 'euclidean')


class NearestCentroid(BaseEstimator):
    """Nearest centroid (Rocchio) classifier, with optional shrunken centroids (Tibshirani et al. 2002)."""

    def __init__(self, metric='euclidean', shrink_threshold=None, priors='uniform'):
        self.metric = metric
        self.shrink_threshold = shrink_threshold
        self.priors = priors

    def fit(self, X, y):
        M = Matrix(X)
        n, p = M.n, M.p
        flat = M.flat()
        yl = _vector(y, n)
        self.classes_ = sorted(set(yl), key=lambda v: (str(type(v)), v))
        if len(self.classes_) < 2:
            raise ValueError('NearestCentroid needs at least two classes.')
        if self.metric not in ('euclidean', 'manhattan'):
            raise ValueError("metric must be 'euclidean' or 'manhattan'.")
        index = {c: i for i, c in enumerate(self.classes_)}
        yi = [index[v] for v in yl]
        K = len(self.classes_)
        cnt = [0] * K
        for v in yi:
            cnt[v] += 1
        cent = [[0.0] * p for _ in range(K)]
        if self.metric == 'manhattan':  # per-feature median
            for k in range(K):
                rows = [i for i in range(n) if yi[i] == k]
                for j in range(p):
                    col = sorted(flat[i * p + j] for i in rows)
                    m = len(col)
                    cent[k][j] = col[m // 2] if m % 2 else 0.5 * (col[m // 2 - 1] + col[m // 2])
        else:
            for i in range(n):
                c = cent[yi[i]]
                for j in range(p):
                    c[j] += flat[i * p + j]
            for k in range(K):
                cent[k] = [v / cnt[k] for v in cent[k]]
        prior = [c / n for c in cnt] if self.priors == 'empirical' else [1.0 / K] * K if self.priors == 'uniform' else [float(v) for v in self.priors]
        if len(prior) != K or min(prior) < 0:
            raise ValueError('priors must be non-negative, one for each class.')
        self.class_prior_ = [v / sum(prior) for v in prior]
        var = [0.0] * p
        for i in range(n):
            c = cent[yi[i]]
            for j in range(p):
                var[j] += (flat[i * p + j] - c[j]) ** 2
        self.within_class_std_dev_ = [math.sqrt(v / (n - K)) if n > K else 0.0 for v in var]
        if self.shrink_threshold:
            mean = [sum(flat[i * p + j] for i in range(n)) / n for j in range(p)]
            s = self.within_class_std_dev_
            ss = sorted(s)
            med = ss[p // 2] if p % 2 else 0.5 * (ss[p // 2 - 1] + ss[p // 2])
            s = [v + med for v in s]
            for k in range(K):
                m = math.sqrt(1.0 / cnt[k] - 1.0 / n)
                for j in range(p):
                    dev = (cent[k][j] - mean[j]) / (m * s[j])
                    dev = math.copysign(max(abs(dev) - self.shrink_threshold, 0.0), dev)
                    cent[k][j] = mean[j] + m * s[j] * dev
        self.centroids_ = cent
        self.n_features_in_ = p
        self._C = _array.array('d', [v for r in cent for v in r])
        return self

    def predict(self, X):
        if not hasattr(self, '_C'):
            raise RuntimeError('NearestCentroid is not fitted yet; call fit() first.')
        if max(self.class_prior_) - min(self.class_prior_) > 1e-8:
            return [self.classes_[int(k)] for k in self._scores(X).argmax(axis=1).tolist()]
        Q = Matrix(X)
        _, i = _K.knn(self._C, len(self.classes_), Q.flat(), Q.n, Q.p, 1, 0 if self.metric == 'euclidean' else 1, 2.0, 0)
        return [self.classes_[j] for j in _ints(i)]

    def _scores(self, X):
        """Minus the squared distance to each centroid, in units of the spread inside the classes, plus twice the log of its prior"""
        import vectorphile.numpy as np
        from vectorphile.ml.pairwise import pairwise_distances
        X = np.array(Matrix(X).flat()).reshape(-1, self.n_features_in_); s = np.array(self.within_class_std_dev_); s = np.where(s == 0, 1.0, s)
        return -pairwise_distances(X / s, np.array(self.centroids_) / s, metric=self.metric) ** 2 + 2 * np.log(np.array(self.class_prior_))

    @_euclid
    def decision_function(self, X):
        s = self._scores(X)
        return s[:, 1] - s[:, 0] if len(self.classes_) == 2 else s

    @_euclid
    def predict_log_proba(self, X):
        import vectorphile.numpy as np
        s = self._scores(X); s = s - s.max(axis=1, keepdims=True)
        return s - np.log(np.exp(s).sum(axis=1, keepdims=True))

    @_euclid
    def predict_proba(self, X):
        import vectorphile.numpy as np
        return np.exp(self.predict_log_proba(X))

    def score(self, X, y, sample_weight=None):
        return accuracy(self.predict(X), y, sample_weight)


NearestNeighbors.radius_neighbors_graph = RadiusNeighborsClassifier.radius_neighbors_graph = RadiusNeighborsRegressor.radius_neighbors_graph = _radius_graph

__all__ = ['NearestNeighbors', 'KNeighborsClassifier', 'KNeighborsRegressor', 'RadiusNeighborsClassifier',
           'RadiusNeighborsRegressor', 'NearestCentroid']
