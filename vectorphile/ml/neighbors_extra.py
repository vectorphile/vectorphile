"""Kernel density, neighbour graphs and search trees."""
import math

from vectorphile.ml._arr import BaseEstimator, DensityMixin, TransformerMixin, column, fitted, np, rng, same_width, table, warnings
from vectorphile.ml.neighbors import NearestNeighbors
from vectorphile.ml.pairwise import pairwise_distances


def _csr(ids, vals, width):
    from vectorphile.scipy.sparse import csr_matrix
    ptr = [0]
    for r in ids: ptr.append(ptr[-1] + len(r))
    return csr_matrix((np.asarray([v for r in vals for v in r], dtype='float64'), np.asarray([i for r in ids for i in r], dtype='int64'), np.asarray(ptr, dtype='int64')), shape=(len(ids), width))


def _search(X, metric, p, metric_params, **kw): return X if isinstance(X, NearestNeighbors) else NearestNeighbors(metric=metric, p=p, metric_params=metric_params, **kw).fit(X)
def _self(include_self, mode): return mode == 'connectivity' if include_self == 'auto' else include_self


def _mode(mode):
    if mode not in ('connectivity', 'distance'): raise ValueError(f'Unsupported mode, must be one of "connectivity", or "distance" but got "{mode}" instead')


def kneighbors_graph(X, n_neighbors, *, mode='connectivity', metric='minkowski', p=2, metric_params=None, include_self=False, n_jobs=None):
    """A sparse matrix with a 1, or the distance, at every row's n_neighbors nearest rows"""
    _mode(mode); m = _search(X, metric, p, metric_params, n_neighbors=n_neighbors); d, i = m.kneighbors(m._fit_X if _self(include_self, mode) else None, n_neighbors); return _csr(i, d if mode == 'distance' else [[1.0] * len(r) for r in i], m._fit_X.n)


def radius_neighbors_graph(X, radius, *, mode='connectivity', metric='minkowski', p=2, metric_params=None, include_self=False, n_jobs=None):
    _mode(mode); m = _search(X, metric, p, metric_params, radius=radius); d, i = m.radius_neighbors(m._fit_X if _self(include_self, mode) else None, radius); return _csr(i, d if mode == 'distance' else [[1.0] * len(r) for r in i], m._fit_X.n)


def sort_graph_by_row_values(graph, copy=False, warn_when_not_sorted=True):
    """The same sparse graph with every row's entries from the smallest to the largest"""
    from vectorphile.scipy.sparse import csr_matrix
    g = graph.tocsr(); d, i, p = (v.tolist() for v in (g.data, g.indices, g.indptr)); moved = False
    for a, b in zip(p, p[1:]):
        o = sorted(range(a, b), key=d.__getitem__); moved = moved or o != list(range(a, b)); d[a:b], i[a:b] = [d[k] for k in o], [i[k] for k in o]
    if not moved: return graph
    if warn_when_not_sorted: warnings.warn('Precomputed sparse input was not sorted by row values. Use the function sklearn.neighbors.sort_graph_by_row_values to sort the input by row values, with warn_when_not_sorted=False to remove this warning.')
    return csr_matrix((np.asarray(d), np.asarray(i), np.asarray(p)), shape=g.shape)


class _GraphTransformer(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        X = table(X); _mode(self.mode); self._nn = NearestNeighbors(metric=self.metric, p=self.p, metric_params=self.metric_params).fit(X); self.n_features_in_ = X.shape[1]; self.n_samples_fit_ = X.shape[0]; self._n_features_out = X.shape[0]; return self
    def get_feature_names_out(self, input_features=None): return np.asarray([f'{type(self).__name__.lower()}{i}' for i in range(self.n_samples_fit_)], dtype=object)


class KNeighborsTransformer(_GraphTransformer):
    def __init__(self, *, mode='distance', n_neighbors=5, algorithm='auto', leaf_size=30, metric='minkowski', p=2, metric_params=None, n_jobs=None): self.mode, self.n_neighbors, self.algorithm, self.leaf_size, self.metric, self.p, self.metric_params, self.n_jobs = mode, n_neighbors, algorithm, leaf_size, metric, p, metric_params, n_jobs
    def kneighbors(self, X=None, n_neighbors=None, return_distance=True): return self._nn.kneighbors(X, n_neighbors or self.n_neighbors, return_distance)
    def transform(self, X):
        fitted(self, 'n_samples_fit_'); d, i = self._nn.kneighbors(same_width(self, table(X)), self.n_neighbors + (self.mode == 'distance')); return _csr(i, d if self.mode == 'distance' else [[1.0] * len(r) for r in i], self.n_samples_fit_)


class RadiusNeighborsTransformer(_GraphTransformer):
    def __init__(self, *, mode='distance', radius=1.0, algorithm='auto', leaf_size=30, metric='minkowski', p=2, metric_params=None, n_jobs=None): self.mode, self.radius, self.algorithm, self.leaf_size, self.metric, self.p, self.metric_params, self.n_jobs = mode, radius, algorithm, leaf_size, metric, p, metric_params, n_jobs
    def radius_neighbors(self, X=None, radius=None, return_distance=True): return self._nn.radius_neighbors(X, radius or self.radius, return_distance)
    def transform(self, X):
        fitted(self, 'n_samples_fit_'); d, i = self._nn.radius_neighbors(same_width(self, table(X)), self.radius); return _csr(i, d if self.mode == 'distance' else [[1.0] * len(r) for r in i], self.n_samples_fit_)


# ------------------------------------------------------------------ kernel density
def _ball(d): return 0.5 * d * math.log(math.pi) - math.lgamma(0.5 * d + 1)                       # log volume of the unit ball
def _sphere(d): return math.log(2 * math.pi) + _ball(d - 1)                                        # log surface of the unit sphere in d + 1 dimensions


def _log_norm(kernel, d, h):
    if kernel == 'gaussian': v = 0.5 * d * math.log(2 * math.pi)
    elif kernel == 'tophat': v = _ball(d)
    elif kernel == 'epanechnikov': v = _ball(d) + math.log(2 / (d + 2))
    elif kernel == 'exponential': v = _sphere(d - 1) + math.lgamma(d)
    elif kernel == 'linear': v = _ball(d) - math.log(d + 1)
    elif kernel == 'cosine':
        f, t = 0.0, 2 / math.pi
        for k in range(1, d + 1, 2): f += t; t *= -(d - k) * (d - k - 1) * (2 / math.pi) ** 2
        v = math.log(f) + _sphere(d - 1)
    else: raise ValueError(f"The 'kernel' parameter must be a str among 'gaussian', 'tophat', 'epanechnikov', 'exponential', 'linear', 'cosine'. Got {kernel!r} instead.")
    return -v - d * math.log(h)


def _log_density(Q, X, h, kernel, metric, w, **kw):
    norm = _log_norm(kernel, X.shape[1], h); D = pairwise_distances(Q, X, metric, **kw) / h; inf = float('inf')
    with np.errstate(divide='ignore', invalid='ignore'):
        if kernel == 'gaussian': L = -0.5 * D * D
        elif kernel == 'exponential': L = -D
        elif kernel == 'tophat': L = np.where(D < 1, 0.0, -inf)
        elif kernel == 'epanechnikov': L = np.where(D < 1, np.log(np.maximum(1 - D * D, 0.0)), -inf)
        elif kernel == 'linear': L = np.where(D < 1, np.log(np.maximum(1 - D, 0.0)), -inf)
        else: L = np.where(D < 1, np.log(np.maximum(np.cos(0.5 * math.pi * np.minimum(D, 1.0)), 0.0)), -inf)
        if w is not None: L = L + np.log(w)
        top = L.max(axis=1); safe = np.where(top == -inf, 0.0, top); return np.log(np.exp(L - safe.reshape(-1, 1)).sum(axis=1)) + safe + norm


class KernelDensity(DensityMixin, BaseEstimator):
    """A density made of one bump per training row; every sum is exact, whatever atol and rtol allow"""
    def __init__(self, *, bandwidth=1.0, algorithm='auto', kernel='gaussian', metric='euclidean', atol=0, rtol=0, breadth_first=True, leaf_size=40, metric_params=None): self.bandwidth, self.algorithm, self.kernel, self.metric, self.atol, self.rtol, self.breadth_first, self.leaf_size, self.metric_params = bandwidth, algorithm, kernel, metric, atol, rtol, breadth_first, leaf_size, metric_params

    def fit(self, X, y=None, sample_weight=None):
        X = table(X); n, d = X.shape; b = self.bandwidth; self.bandwidth_ = n ** (-1 / (d + 4)) if b == 'scott' else (n * (d + 2) / 4) ** (-1 / (d + 4)) if b == 'silverman' else b
        if not self.bandwidth_ > 0: raise ValueError('bandwidth must be positive')
        _log_norm(self.kernel, d, 1.0); self._X, self.n_features_in_, self._w = X, d, None if sample_weight is None else column(sample_weight, n, 'sample_weight'); return self

    def score_samples(self, X): fitted(self, '_X'); return _log_density(same_width(self, table(X)), self._X, self.bandwidth_, self.kernel, self.metric, self._w, **(self.metric_params or {})) - math.log(len(self._X) if self._w is None else float(self._w.sum()))
    def score(self, X, y=None): return float(self.score_samples(X).sum())

    def sample(self, n_samples=1, random_state=None):
        fitted(self, '_X')
        if self.kernel not in ('gaussian', 'tophat'): raise NotImplementedError('sample is defined for the gaussian and tophat kernels')
        r = rng(random_state); u = r.uniform(0, 1, size=n_samples); d = self.n_features_in_
        if self._w is None: i = (u * len(self._X)).astype('int64')
        else: c = np.cumsum(self._w); i = np.searchsorted(c, u * float(c[-1]))
        if self.kernel == 'gaussian': return r.normal(self._X[i], self.bandwidth_)
        from vectorphile.scipy.special import gammainc
        Z = r.normal(size=(n_samples, d)); s = (Z * Z).sum(axis=1); return self._X[i] + Z * (gammainc(0.5 * d, 0.5 * s) ** (1 / d) * self.bandwidth_ / np.sqrt(s)).reshape(-1, 1)


class KDTree:
    """Neighbour queries over a fixed set of points"""
    def __init__(self, X, leaf_size=40, metric='minkowski', **kwargs): self._X = table(X); self.metric = metric; self._kw = kwargs; self._nn = NearestNeighbors(metric=metric, p=kwargs.get('p', 2)).fit(self._X)
    @property
    def data(self): return self._X

    def query(self, X, k=1, return_distance=True, dualtree=False, breadth_first=False, sort_results=True):
        if k > len(self._X): raise ValueError('k must be less than or equal to the number of training points')
        d, i = self._nn.kneighbors(table(X), k); return (np.asarray(d), np.asarray(i)) if return_distance else np.asarray(i)

    def query_radius(self, X, r, return_distance=False, count_only=False, sort_results=False):
        Q = table(X); R = [float(v) for v in r] if hasattr(r, '__len__') else [float(r)] * len(Q); D, I = [], []
        for q, a in zip(Q.tolist(), R): d, i = self._nn.radius_neighbors([q], a); D.append(np.asarray(d[0], dtype='float64')); I.append(np.asarray(i[0], dtype='int64'))
        return np.asarray([len(i) for i in I]) if count_only else (I, D) if return_distance else I

    def kernel_density(self, X, h, kernel='gaussian', atol=0, rtol=1e-8, breadth_first=True, return_log=False): L = _log_density(table(X), self._X, h, kernel, 'euclidean', None); return L if return_log else np.exp(L)
    def two_point_correlation(self, X, r, dualtree=False): D = np.sort(pairwise_distances(X, self._X, self.metric, **self._kw).reshape(-1)); return np.searchsorted(D, np.asarray(r, dtype='float64').reshape(-1), side='right')


class BallTree(KDTree): pass


__all__ = ['KernelDensity', 'KDTree', 'BallTree', 'KNeighborsTransformer', 'RadiusNeighborsTransformer', 'kneighbors_graph', 'radius_neighbors_graph', 'sort_graph_by_row_values']
