"""Distances and kernels between the rows of two tables (scikit-learn's metrics.pairwise)."""
from vectorphile.ml._arr import np, table
from vectorphile.scipy.spatial.distance import cdist


def _two(X, Y=None):
    X = table(X); Y = X if Y is None else table(Y, 'Y')
    if X.shape[1] != Y.shape[1]: raise ValueError(f'Incompatible dimension for X and Y matrices: X.shape[1] == {X.shape[1]} while Y.shape[1] == {Y.shape[1]}')
    return X, Y


def _paired(X, Y):
    X, Y = _two(X, Y)
    if X.shape != Y.shape: raise ValueError(f'X and Y should be of same shape. They were respectively {X.shape} and {Y.shape} long.')
    return X, Y


def _unit(X):
    n = np.sqrt((X * X).sum(axis=1, keepdims=True)); return X / np.where(n == 0, 1.0, n)


def _gamma(gamma, X): return 1.0 / X.shape[1] if gamma is None else gamma


def euclidean_distances(X, Y=None, *, Y_norm_squared=None, squared=False, X_norm_squared=None):
    same = Y is None; X, Y = _two(X, Y); d = cdist(X, Y, 'sqeuclidean')
    if same: np.fill_diagonal(d, 0.0)
    return d if squared else np.sqrt(d)


def manhattan_distances(X, Y=None): return cdist(*_two(X, Y), 'cityblock')


def haversine_distances(X, Y=None):
    X, Y = _two(X, Y)
    if X.shape[1] != 2: raise ValueError('Haversine distance only valid in 2 dimensions')
    a, b = X[:, 0].reshape(-1, 1), Y[:, 0].reshape(1, -1); s = np.sin((a - b) / 2) ** 2
    return 2 * np.arcsin(np.sqrt(s + np.cos(a) * np.cos(b) * np.sin((X[:, 1].reshape(-1, 1) - Y[:, 1].reshape(1, -1)) / 2) ** 2))


def cosine_similarity(X, Y=None, dense_output=True): X, Y = _two(X, Y); return _unit(X) @ _unit(Y).T


def cosine_distances(X, Y=None):
    d = np.clip(1.0 - cosine_similarity(X, Y), 0.0, 2.0)
    if Y is None or Y is X: np.fill_diagonal(d, 0.0)
    return d


def nan_euclidean_distances(X, Y=None, *, squared=False, missing_values=float('nan'), copy=True):
    """Euclidean distances over the columns both rows have, scaled up for those they do not"""
    X = np.array(X, dtype='float64'); same = Y is None; Y = X if same else np.array(Y, dtype='float64')
    gx = np.isnan(X) if missing_values != missing_values else X == missing_values; gy = np.isnan(Y) if missing_values != missing_values else Y == missing_values
    hx, hy = 1.0 - gx.astype('float64'), 1.0 - gy.astype('float64'); X, Y = np.where(gx, 0.0, X), np.where(gy, 0.0, Y)
    both = hx @ hy.T; d = np.maximum((X * X) @ hy.T + hx @ (Y * Y).T - 2 * (X @ Y.T), 0.0)
    d = np.where(both == 0, float('nan'), d / np.maximum(both, 1.0) * X.shape[1])
    if same: np.fill_diagonal(d, 0.0)
    return d if squared else np.sqrt(d)


def paired_euclidean_distances(X, Y): X, Y = _paired(X, Y); return np.sqrt(((X - Y) ** 2).sum(axis=1))
def paired_manhattan_distances(X, Y): X, Y = _paired(X, Y); return np.abs(X - Y).sum(axis=1)
def paired_cosine_distances(X, Y): X, Y = _paired(X, Y); return 0.5 * ((_unit(X) - _unit(Y)) ** 2).sum(axis=1)


PAIRED_DISTANCES = dict(cosine=paired_cosine_distances, euclidean=paired_euclidean_distances, l2=paired_euclidean_distances, l1=paired_manhattan_distances, manhattan=paired_manhattan_distances, cityblock=paired_manhattan_distances)


def paired_distances(X, Y, *, metric='euclidean', **kwds):
    if metric in PAIRED_DISTANCES: return PAIRED_DISTANCES[metric](X, Y)
    if not callable(metric): raise ValueError(f'Unknown distance {metric}')
    X, Y = _paired(X, Y); return np.asarray([metric(X[i], Y[i]) for i in range(len(X))])


def linear_kernel(X, Y=None, dense_output=True): X, Y = _two(X, Y); return X @ Y.T
def polynomial_kernel(X, Y=None, degree=3, gamma=None, coef0=1): X, Y = _two(X, Y); return (_gamma(gamma, X) * (X @ Y.T) + coef0) ** degree
def sigmoid_kernel(X, Y=None, gamma=None, coef0=1): X, Y = _two(X, Y); return np.tanh(_gamma(gamma, X) * (X @ Y.T) + coef0)
def rbf_kernel(X, Y=None, gamma=None): g = _gamma(gamma, table(X)); return np.exp(-g * euclidean_distances(X, Y, squared=True))
def laplacian_kernel(X, Y=None, gamma=None): g = _gamma(gamma, table(X)); return np.exp(-g * manhattan_distances(X, Y))


def additive_chi2_kernel(X, Y=None):
    X, Y = _two(X, Y)
    if bool((X < 0).any()) or bool((Y < 0).any()): raise ValueError('X and Y should be non-negative.')
    out = np.zeros((X.shape[0], Y.shape[0]))
    for j in range(X.shape[1]):
        a, b = X[:, j].reshape(-1, 1), Y[:, j].reshape(1, -1); s = a + b; out = out - (a - b) ** 2 / np.where(s == 0, 1.0, s)
    return out


def chi2_kernel(X, Y=None, gamma=1.0): return np.exp(gamma * additive_chi2_kernel(X, Y))


PAIRWISE_DISTANCE_FUNCTIONS = dict(cityblock=manhattan_distances, cosine=cosine_distances, euclidean=euclidean_distances, haversine=haversine_distances, l2=euclidean_distances, l1=manhattan_distances,
                                   manhattan=manhattan_distances, precomputed=None, nan_euclidean=nan_euclidean_distances)
PAIRWISE_KERNEL_FUNCTIONS = dict(additive_chi2=additive_chi2_kernel, chi2=chi2_kernel, linear=linear_kernel, polynomial=polynomial_kernel, poly=polynomial_kernel, rbf=rbf_kernel, laplacian=laplacian_kernel,
                                 sigmoid=sigmoid_kernel, cosine=cosine_similarity)
def distance_metrics(): return dict(PAIRWISE_DISTANCE_FUNCTIONS)
def kernel_metrics(): return dict(PAIRWISE_KERNEL_FUNCTIONS)


def pairwise_distances(X, Y=None, metric='euclidean', *, n_jobs=None, ensure_all_finite=True, **kwds):
    """Every distance between the rows of X and Y; metric is a name scikit-learn or SciPy knows, a function, or 'precomputed'"""
    if metric == 'precomputed':
        X = np.array(X, dtype='float64')
        if Y is None and X.shape[0] != X.shape[1]: raise ValueError('A precomputed distance matrix must be square.')
        return X
    if isinstance(metric, str) and metric in PAIRWISE_DISTANCE_FUNCTIONS: return PAIRWISE_DISTANCE_FUNCTIONS[metric](X, Y, **kwds)
    X, Y = _two(X, Y)
    return np.asarray([[float(metric(a, b, **kwds)) for b in Y] for a in X]) if callable(metric) else cdist(X, Y, metric, **kwds)


def pairwise_kernels(X, Y=None, metric='linear', *, filter_params=False, n_jobs=None, **kwds):
    if metric == 'precomputed': return np.array(X, dtype='float64')
    if callable(metric): X, Y = _two(X, Y); return np.asarray([[float(metric(a, b, **kwds)) for b in Y] for a in X])
    if metric not in PAIRWISE_KERNEL_FUNCTIONS: raise ValueError(f'Unknown kernel {metric!r}')
    f = PAIRWISE_KERNEL_FUNCTIONS[metric]
    if filter_params:
        takes = f.__code__.co_varnames[:f.__code__.co_argcount]; kwds = {k: v for k, v in kwds.items() if k in takes}
    return f(X, Y, **kwds)


def _slices(n, width):
    for i in range(0, n, width): yield slice(i, min(i + width, n))


def pairwise_distances_chunked(X, Y=None, *, reduce_func=None, metric='euclidean', n_jobs=None, working_memory=None, **kwds):
    """The distances a block of rows at a time, each block within working_memory MiB (1024 by default)"""
    X = table(X); m = len(X) if Y is None else len(Y); other = X if Y is None else Y
    for s in _slices(len(X), max(1, int((working_memory or 1024) * 2 ** 20 / (8 * max(m, 1))))):
        d = pairwise_distances(X[s], other, metric, **kwds)
        if Y is None and metric in ('euclidean', 'l2', 'cosine'):
            for k in range(d.shape[0]): d[k, s.start + k] = 0.0
        yield d if reduce_func is None else reduce_func(d, s.start)


def pairwise_distances_argmin_min(X, Y, *, axis=1, metric='euclidean', metric_kwargs=None):
    d = pairwise_distances(X, Y, metric, **(metric_kwargs or {})); i = np.argmin(d, axis=axis); return i, np.min(d, axis=axis)
def pairwise_distances_argmin(X, Y, *, axis=1, metric='euclidean', metric_kwargs=None): return pairwise_distances_argmin_min(X, Y, axis=axis, metric=metric, metric_kwargs=metric_kwargs)[0]


__all__ = [k for k in list(globals()) if k.endswith(('_distances', '_kernel', '_similarity', '_metrics', '_kernels', '_chunked', '_argmin', '_min')) and not k.startswith('_')]
