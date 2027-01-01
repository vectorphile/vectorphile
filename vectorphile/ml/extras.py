"""Transformers and function forms that complete the scikit-learn families."""
import math

from vectorphile.ml._arr import BaseEstimator, ClassNamePrefixFeaturesOutMixin, MetaEstimatorMixin, TransformerMixin, column, fitted, labels, np, same_width, table
from vectorphile.ml._base import clone, is_classifier
from vectorphile.ml.metrics_extra import weighted_percentile


class KernelCenterer(ClassNamePrefixFeaturesOutMixin, TransformerMixin, BaseEstimator):
    """Centres a kernel matrix as if the features behind it had been centred"""
    def __init__(self): pass
    def fit(self, K, y=None):
        K = table(K, 'K')
        if K.shape[0] != K.shape[1]: raise ValueError(f'Kernel matrix must be a square matrix. Input is a {K.shape[0]}x{K.shape[1]} matrix.')
        self.n_features_in_ = self._n_features_out = K.shape[0]; self.K_fit_rows_ = K.mean(axis=0); self.K_fit_all_ = float(self.K_fit_rows_.mean()); return self
    def transform(self, K, copy=True): fitted(self, 'K_fit_rows_'); K = same_width(self, table(K, 'K')); return K - self.K_fit_rows_ - K.mean(axis=1).reshape(-1, 1) + self.K_fit_all_


def _basis(x, t, k, der=0):
    """Every B-spline of degree k on the knots t, at x: outside the knots the end polynomials go on"""
    m = len(t) - k - 1; i = np.clip(np.searchsorted(np.asarray(t), x, side='right') - 1, k, m - 1); T = np.asarray(t); N = [np.ones(len(x))]
    for d in range(1, k + 1 - der):                                                       # the d + 1 splines that are not zero on the interval
        new = [np.zeros(len(x))]
        for j in range(d): a, b = T[i + j + 1 - d], T[i + j + 1]; q = N[j] / (b - a); new[j] = new[j] + (b - x) * q; new.append((x - a) * q)
        N = new
    if der:
        new = [np.zeros(len(x))]
        for j in range(k): q = k * N[j] / (T[i + j + 1] - T[i + j + 1 - k]); new[j] = new[j] - q; new.append(q)
        N = new
    out = np.zeros((len(x), m)); at = np.arange(len(x))
    for j, v in enumerate(N): out[at, i - k + j] = v
    return out


class SplineTransformer(TransformerMixin, BaseEstimator):
    """Each column as B-spline features"""
    def __init__(self, n_knots=5, degree=3, *, knots='uniform', extrapolation='constant', include_bias=True, order='C', handle_missing='error', sparse_output=False):
        self.n_knots, self.degree, self.knots, self.extrapolation, self.include_bias, self.order, self.handle_missing, self.sparse_output = n_knots, degree, knots, extrapolation, include_bias, order, handle_missing, sparse_output

    def fit(self, X, y=None, sample_weight=None):
        X = table(X); p = X.shape[1]; w = None if sample_weight is None else column(sample_weight, len(X), 'sample_weight'); k = self.degree; self.n_features_in_ = p
        if self.extrapolation not in ('error', 'constant', 'linear', 'continue', 'periodic'): raise ValueError(f'extrapolation must be one of error, constant, linear, continue, periodic, got {self.extrapolation!r}')
        if not isinstance(self.knots, str):
            B = np.asarray(self.knots, dtype='float64')
            if B.shape[0] < 2: raise ValueError('Number of knots, knots.shape[0], must be >= 2.')
            if B.shape[1] != p: raise ValueError('knots.shape[1] == n_features is violated.')
            if not bool((np.diff(B, axis=0) > 0).all()): raise ValueError('knots must be sorted without duplicates.')
        elif self.knots == 'quantile':
            q = np.linspace(0, 1, self.n_knots) * 100; B = np.percentile(X, q, axis=0) if w is None else np.asarray([[weighted_percentile(X[:, j], w, v, average=False) for j in range(p)] for v in q.tolist()])
        else: Z = X if w is None else X[w > 0]; B = np.stack([np.linspace(float(Z[:, j].min()), float(Z[:, j].max()), self.n_knots) for j in range(p)], axis=1)
        n = B.shape[0]
        if self.extrapolation == 'periodic' and n <= k: raise ValueError(f'Periodic splines require degree < n_knots. Got n_knots={n} and degree={k}.')
        self._knots = []
        for j in range(p):
            b = B[:, j].tolist(); P = b[-1] - b[0]
            if self.extrapolation == 'periodic': t = [v - P for v in b[-(k + 1):-1]] + b + [v + P for v in b[1:k + 1]]
            else: lo, hi = b[1] - b[0], b[-1] - b[-2]; t = [b[0] - (k - i) * lo for i in range(k)] + b + [b[-1] + (i + 1) * hi for i in range(k)]
            self._knots.append(t)
        self._each = n - 1 if self.extrapolation == 'periodic' else n + k - 1; self.n_features_out_ = p * (self._each - (not self.include_bias)); return self

    def transform(self, X):
        fitted(self, '_knots'); X = same_width(self, table(X)); k = self.degree; out = []
        for j, t in enumerate(self._knots):
            x = X[:, j]; lo, hi = t[k], t[-k - 1]; e = self.extrapolation
            if lo == hi: out.append(np.zeros((len(x), self._each - (not self.include_bias)))); continue
            if e == 'error' and bool(((x < lo) | (x > hi)).any()): raise ValueError("`X` contains values beyond the limits of the knots.")
            if e == 'periodic': B = _basis(lo + np.mod(x - lo, hi - lo), t, k); B = np.concatenate([B[:, :k] + B[:, -k:], B[:, k:-k]], axis=1) if k else B
            elif e == 'continue': B = _basis(x, t, k)
            else:
                c = np.clip(x, lo, hi); B = _basis(c, t, k)
                if e == 'linear' and k: B = B + _basis(c, t, k, 1) * (x - c).reshape(-1, 1)
            out.append(B if self.include_bias else B[:, :-1])
        Z = np.concatenate(out, axis=1)
        if self.sparse_output: from vectorphile.scipy.sparse import csr_matrix; return csr_matrix(Z)
        return Z

    def get_feature_names_out(self, input_features=None): f = list(input_features) if input_features is not None else [f'x{i}' for i in range(self.n_features_in_)]; return np.asarray([f'{v}_sp_{i}' for v in f for i in range(self._each - (not self.include_bias))], dtype=object)


def r_regression(X, y, *, center=True, force_finite=True):
    """Pearson's r between every column and the target"""
    X = table(X); y = column(y, len(X)); X, y = (X - X.mean(axis=0), y - y.mean()) if center else (X, y); s = np.sqrt((X * X).sum(axis=0)) * math.sqrt(float((y * y).sum())); r = X.T @ y / np.where(s == 0, 1.0, s); return np.where(s == 0, 0.0 if force_finite else float('nan'), r)


class SequentialFeatureSelector(MetaEstimatorMixin, TransformerMixin, BaseEstimator):
    """Adds (or removes) one column at a time: the one that makes the cross-validated score best"""
    def __init__(self, estimator, *, n_features_to_select='auto', tol=None, direction='forward', scoring=None, cv=5, n_jobs=None): self.estimator, self.n_features_to_select, self.tol, self.direction, self.scoring, self.cv, self.n_jobs = estimator, n_features_to_select, tol, direction, scoring, cv, n_jobs

    def fit(self, X, y=None, **params):
        from vectorphile.ml.model_selection import check_cv, cross_val_score
        X = table(X); p = X.shape[1]; k = self.n_features_to_select; self.n_features_in_ = p; fwd = self.direction == 'forward'; y = None if y is None else labels(y)
        if self.direction not in ('forward', 'backward'): raise ValueError("direction must be 'forward' or 'backward'")
        if k == 'auto': k = p - 1 if self.tol is not None else p // 2
        elif isinstance(k, int):
            if k >= p: raise ValueError('n_features_to_select must be < n_features.')
        else: k = int(p * k)
        if self.tol is not None and self.tol < 0 and fwd: raise ValueError('tol must be strictly positive when doing forward selection')
        cv = check_cv(self.cv, y, classifier=is_classifier(self.estimator)); splits = list(cv.split(X, y)); auto = self.tol is not None and self.n_features_to_select == 'auto'; done = []; old = -math.inf
        def score(cols): v = cross_val_score(clone(self.estimator), X[:, np.asarray(cols)], y, cv=splits, scoring=self.scoring, n_jobs=self.n_jobs); return sum(v) / len(v)
        if auto and not fwd: old = score(list(range(p)))
        for _ in range(k if auto or fwd else p - k):
            S = {j: score(sorted(done + [j]) if fwd else [i for i in range(p) if i not in done and i != j]) for j in range(p) if j not in done}; j = max(S, key=S.get)
            if auto and S[j] - old < self.tol: break
            old = S[j]; done.append(j)
        self.support_ = np.asarray([(j in done) == fwd for j in range(p)]); self.n_features_to_select_ = int(self.support_.sum()); return self

    def get_support(self, indices=False): fitted(self, 'support_'); return np.where(self.support_)[0] if indices else self.support_
    def transform(self, X): return same_width(self, table(X))[:, self.get_support(True)]
    def inverse_transform(self, X): X = table(X); out = np.zeros((len(X), self.n_features_in_)); out[:, self.get_support(True)] = X; return out
    def get_feature_names_out(self, input_features=None): f = list(input_features) if input_features is not None else [f'x{i}' for i in range(self.n_features_in_)]; return np.asarray([f[i] for i in self.get_support(True).tolist()], dtype=object)


# ------------------------------------------------------------------ clustering as functions
def dbscan(X, eps=0.5, *, min_samples=5, metric='minkowski', metric_params=None, algorithm='auto', leaf_size=30, p=2, sample_weight=None, n_jobs=None):
    from vectorphile.ml.cluster import DBSCAN
    m = DBSCAN(eps=eps, min_samples=min_samples, metric=metric, p=p).fit(X, sample_weight=sample_weight); return np.asarray(m.core_sample_indices_, dtype='int64'), np.asarray(m.labels_)


def k_means(X, n_clusters, *, sample_weight=None, init='k-means++', n_init='auto', max_iter=300, verbose=False, tol=1e-4, random_state=None, copy_x=True, algorithm='lloyd', return_n_iter=False):
    from vectorphile.ml.cluster import KMeans
    m = KMeans(n_clusters=n_clusters, init=init, n_init=n_init, max_iter=max_iter, tol=tol, random_state=random_state, algorithm=algorithm).fit(X, sample_weight=sample_weight); out = np.asarray(m.cluster_centers_), np.asarray(m.labels_), float(m.inertia_); return out + (m.n_iter_,) if return_n_iter else out


def mean_shift(X, *, bandwidth=None, seeds=None, bin_seeding=False, min_bin_freq=1, cluster_all=True, max_iter=300, n_jobs=None):
    from vectorphile.ml.cluster import MeanShift
    m = MeanShift(bandwidth=bandwidth, seeds=seeds, bin_seeding=bin_seeding, min_bin_freq=min_bin_freq, cluster_all=cluster_all, max_iter=max_iter).fit(X); return np.asarray(m.cluster_centers_), np.asarray(m.labels_)


def affinity_propagation(S, *, preference=None, convergence_iter=15, max_iter=200, damping=0.5, copy=True, verbose=False, return_n_iter=False, random_state=None):
    from vectorphile.ml.cluster import AffinityPropagation
    m = AffinityPropagation(affinity='precomputed', preference=preference, convergence_iter=convergence_iter, max_iter=max_iter, damping=damping, random_state=random_state).fit(S); out = np.asarray(m.cluster_centers_indices_), np.asarray(m.labels_); return out + (m.n_iter_,) if return_n_iter else out


def ward_tree(X, *, connectivity=None, n_clusters=None, return_distance=False):
    """(the two clusters each step joins, connected parts, leaves, None): Ward's tree without connectivity constraints"""
    if connectivity is not None: raise NotImplementedError('ward_tree supports unconstrained trees only')
    from vectorphile.scipy.cluster.hierarchy import ward
    X = table(X); Z = np.asarray(ward(X)); out = Z[:, :2].astype('int64'), 1, len(X), None; return out + (Z[:, 2],) if return_distance else out


def trustworthiness(X, X_embedded, *, n_neighbors=5, metric='euclidean'):
    """How far the neighbours in a map are neighbours in the data too, from 0 to 1"""
    from vectorphile.ml.pairwise import pairwise_distances
    n = _rows_of(X); k = n_neighbors
    if k >= n / 2: raise ValueError(f'n_neighbors ({k}) should be less than n_samples / 2 ({n / 2})')
    D = np.array(pairwise_distances(X, metric=metric)); E = np.array(pairwise_distances(X_embedded)); D[np.arange(n), np.arange(n)] = math.inf; E[np.arange(n), np.arange(n)] = math.inf
    near = np.argsort(E, axis=1, kind='stable')[:, :k].tolist(); order = np.argsort(D, axis=1, kind='stable').tolist(); t = 0
    for a, o in zip(near, order): r = {j: i + 1 for i, j in enumerate(o)}; t += sum(max(r[j] - k, 0) for j in a)
    return 1 - t * 2 / (n * k * (2 * n - 3 * k - 1))


def _rows_of(X): return X.shape[0] if hasattr(X, 'shape') else len(X)


__all__ = ['KernelCenterer', 'SplineTransformer', 'r_regression', 'SequentialFeatureSelector', 'dbscan', 'k_means', 'mean_shift', 'affinity_propagation', 'ward_tree', 'trustworthiness']
