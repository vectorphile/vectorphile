"""Distance functions with scipy.spatial.distance's names, metrics and conventions, computed by the native _vp_spa module."""
import math

import vectorphile.numpy as np
from vectorphile._core import _vp_spa as _S

_EUCLID, _BOOL = 16, ('dice', 'rogerstanimoto', 'russellrao', 'sokalsneath', 'yule')
_CODES = {'sqeuclidean': 0, 'cityblock': 1, 'minkowski': 2, 'chebyshev': 3, 'cosine': 4, 'correlation': 4, 'braycurtis': 5,
          'canberra': 6, 'hamming': 7, 'jaccard': 8, 'mahalanobis': 9, 'jensenshannon': 10, 'dice': 11, 'rogerstanimoto': 12,
          'russellrao': 13, 'sokalsneath': 14, 'yule': 15, 'euclidean': _EUCLID, 'seuclidean': _EUCLID}
_ALIAS = {'sqeuclid': 'sqeuclidean', 'sqe': 'sqeuclidean', 'euclid': 'euclidean', 'eu': 'euclidean', 'e': 'euclidean',
          'l2': 'euclidean', 'manhattan': 'cityblock', 'cblock': 'cityblock', 'cb': 'cityblock', 'c': 'cityblock',
          'l1': 'cityblock', 'cheby': 'chebyshev', 'chebychev': 'chebyshev', 'cheb': 'chebyshev', 'ch': 'chebyshev',
          'linf': 'chebyshev', 'infinity': 'chebyshev', 'cos': 'cosine', 'co': 'correlation', 'hamm': 'hamming', 'ha': 'hamming',
          'jacc': 'jaccard', 'ja': 'jaccard', 'j': 'jaccard', 'mahal': 'mahalanobis', 'mi': 'minkowski', 'm': 'minkowski',
          'pnorm': 'minkowski', 'js': 'jensenshannon', 'se': 'seuclidean', 's': 'seuclidean'}


def _f64(a, copy=False):
    if hasattr(a, 'detach'):
        a = a.detach().numpy()
    a = np.asarray(a)
    if str(a.dtype) != 'float64':
        return a.astype('float64').contiguous()
    return a.copy() if copy else a.contiguous()


def _2d(a, name):
    a = _f64(a)
    if a.ndim != 2:
        raise ValueError(f'{name} must be a 2-dimensional array.')
    return a


def _arr(b, shape, dtype='float64'):
    return np.frombuffer(b, dtype=dtype).reshape(shape)


def _setup(X, Y, metric, kw):
    """Resolve a named metric to (X, Y, native code, parameter, weights)."""
    name = metric.lower()
    name = _ALIAS.get(name, name)
    if name.startswith('test_'):
        name = name[5:]
    if name not in _CODES:
        raise ValueError(f'Unknown distance metric: {metric!r}')
    w, q, kw = kw.pop('w', None), 2.0, dict(kw)
    if w is not None:
        w = _f64(w)
        if w.size != X.shape[1]:
            raise ValueError('w must have the same length as the vectors.')
        if float(w.min()) < 0:
            raise ValueError('Input weights should be all non-negative')
    code = _CODES[name]
    if name == 'minkowski':
        q = float(kw.pop('p', 2.0))
        if q <= 0:
            raise ValueError('p must be greater than 0')
        code = {1.0: 1, 2.0: _EUCLID, math.inf: 3}.get(q, 2)
    elif name == 'correlation':
        def center(A):
            m = A.mean(axis=1, keepdims=True) if w is None else (A * w).sum(axis=1, keepdims=True) / float(w.sum())
            return A - m
        X, Y = center(X), None if Y is None else center(Y)
    elif name == 'seuclidean':
        V = kw.pop('V', None)
        if V is None:
            V = np.var(X if Y is None else np.concatenate([X, Y]), axis=0, ddof=1)
        w = 1.0 / _f64(V)
    elif name == 'mahalanobis':
        VI = kw.pop('VI', None)
        if VI is None:
            Z = X if Y is None else np.concatenate([X, Y])
            if Z.shape[0] <= Z.shape[1]:
                raise ValueError(f'The number of observations ({Z.shape[0]}) is too small; the covariance matrix is singular. '
                                 f'For observations with {Z.shape[1]} dimensions, at least {Z.shape[1] + 1} observations are required.')
            VI = np.linalg.inv(np.atleast_2d(np.cov(Z.T)))
        w = _f64(VI)
        if w.size != X.shape[1] ** 2:
            raise ValueError('VI must be a square matrix matching the vectors.')
    if name == 'jensenshannon':
        base = kw.pop('base', None)
        kw.pop('_scale', None)
        return X, Y, code, q, w, kw, (1.0 if base is None else 1.0 / math.sqrt(math.log(base)))
    return X, Y, code, q, w, kw, 1.0


def _run(X, Y, metric, kw):
    kw.pop('out', None)
    X, Y, code, q, w, rest, scale = _setup(X, Y, metric, kw)
    if rest:
        raise TypeError(f'Unexpected arguments for metric {metric!r}: {sorted(rest)}')
    X = _f64(X); Y = None if Y is None else _f64(Y)
    n, p = X.shape
    m = n if Y is None else Y.shape[0]
    d = np.frombuffer(_S.cdist(X, n, Y, m, p, code, q, None if w is None else _f64(w)), dtype='float64')
    return d if scale == 1.0 else d * scale


def cdist(XA, XB, metric='euclidean', *, out=None, **kwargs):
    """Distance between each row of XA and each row of XB."""
    A, B = _2d(XA, 'XA'), _2d(XB, 'XB')
    if A.shape[1] != B.shape[1]:
        raise ValueError('XA and XB must have the same number of columns (i.e. feature dimension.)')
    name = getattr(metric, '__name__', None) if metric in _FUNCS else metric
    if callable(name):
        d = np.array([[float(metric(a, b, **kwargs)) for b in B] for a in A], dtype='float64').reshape(A.shape[0], B.shape[0])
    else:
        d = _run(A, B, name, kwargs).reshape(A.shape[0], B.shape[0])
    if out is not None:
        out[...] = d
        return out
    return d


def pdist(X, metric='euclidean', *, out=None, **kwargs):
    """Condensed pairwise distances between the rows of X."""
    X = _2d(X, 'X')
    name = getattr(metric, '__name__', None) if metric in _FUNCS else metric
    if callable(name):
        n = X.shape[0]
        d = np.array([float(metric(X[i], X[j], **kwargs)) for i in range(n) for j in range(i + 1, n)], dtype='float64')
    else:
        d = _run(X, None, name, kwargs)
    if out is not None:
        out[...] = d
        return out
    return d


def _pair(u, v, metric, **kw):
    u, v = _f64(u).reshape(-1), _f64(v).reshape(-1)
    if u.size != v.size:
        raise ValueError(f'The vectors have different lengths: {u.size} and {v.size}.')
    return float(_run(u.reshape(1, -1), v.reshape(1, -1), metric, {k: a for k, a in kw.items() if a is not None})[0])


def euclidean(u, v, w=None): return _pair(u, v, 'euclidean', w=w)
def sqeuclidean(u, v, w=None): return _pair(u, v, 'sqeuclidean', w=w)
def cityblock(u, v, w=None): return _pair(u, v, 'cityblock', w=w)
def chebyshev(u, v, w=None): return _pair(u, v, 'chebyshev', w=w)
def minkowski(u, v, p=2, w=None): return _pair(u, v, 'minkowski', p=p, w=w)
def cosine(u, v, w=None): return _pair(u, v, 'cosine', w=w)
def correlation(u, v, w=None, centered=True): return _pair(u, v, 'correlation' if centered else 'cosine', w=w)
def braycurtis(u, v, w=None): return _pair(u, v, 'braycurtis', w=w)
def canberra(u, v, w=None): return _pair(u, v, 'canberra', w=w)
def hamming(u, v, w=None): return _pair(u, v, 'hamming', w=w)
def jaccard(u, v, w=None): return _pair(u, v, 'jaccard', w=w)
def dice(u, v, w=None): return _pair(u, v, 'dice', w=w)
def rogerstanimoto(u, v, w=None): return _pair(u, v, 'rogerstanimoto', w=w)
def russellrao(u, v, w=None): return _pair(u, v, 'russellrao', w=w)
def sokalsneath(u, v, w=None): return _pair(u, v, 'sokalsneath', w=w)
def yule(u, v, w=None): return _pair(u, v, 'yule', w=w)
def seuclidean(u, v, V): return _pair(u, v, 'seuclidean', V=V)
def mahalanobis(u, v, VI): return _pair(u, v, 'mahalanobis', VI=VI)


def jensenshannon(p, q, base=None, *, axis=0, keepdims=False):
    p, q = _f64(p), _f64(q)
    if p.ndim == 1 and q.ndim == 1 and not keepdims:
        return _pair(p, q, 'jensenshannon', base=base)
    p, q = np.broadcast_arrays(np.moveaxis(p, axis, -1), np.moveaxis(q, axis, -1))
    shape, k = p.shape[:-1], p.shape[-1]
    a, b = p.reshape(-1, k), q.reshape(-1, k)
    r = np.array([jensenshannon(a[i], b[i], base) for i in range(a.shape[0])]).reshape(shape)
    return np.expand_dims(r, axis) if keepdims else r


_FUNCS = {euclidean, sqeuclidean, cityblock, chebyshev, minkowski, cosine, correlation, braycurtis, canberra, hamming, jaccard,
          dice, rogerstanimoto, russellrao, sokalsneath, yule, seuclidean, mahalanobis, jensenshannon}


def num_obs_y(Y):
    k = np.asarray(Y).size
    n = int(math.ceil(math.sqrt(k * 2)))
    if k == 0 or n * (n - 1) != 2 * k:
        raise ValueError('Invalid condensed distance matrix passed. Must be some k where k=(n choose 2) for some n >= 2.')
    return n


def num_obs_dm(d):
    return np.asarray(d).shape[0]


def is_valid_y(y, warning=False, throw=False, name=None):
    try:
        if np.asarray(y).ndim != 1:
            raise ValueError('Distance matrix must have shape=1 (i.e. be one-dimensional).')
        num_obs_y(y)
    except ValueError:
        if throw:
            raise
        return False
    return True


def is_valid_dm(D, tol=0.0, throw=False, name='D', warning=False):
    D = _f64(D)
    err = None
    if D.ndim != 2 or D.shape[0] != D.shape[1]:
        err = f'Distance matrix {name!r} must be square and two-dimensional.'
    elif D.size and float(np.abs(D - D.T).max()) > tol:
        err = f'Distance matrix {name!r} must be symmetric.'
    elif D.size and float(np.abs(np.diag(D)).max()) > tol:
        err = f'Distance matrix {name!r} diagonal must be zero.'
    if err and throw:
        raise ValueError(err)
    return err is None


def squareform(X, force='no', checks=True):
    """Convert between the condensed (vector) and the square form of a distance matrix."""
    X = np.asarray(X)
    if force.lower() == 'tomatrix' and X.ndim != 1:
        raise ValueError("Forcing 'tomatrix' but input X is not a distance vector.")
    if force.lower() == 'tovector' and X.ndim != 2:
        raise ValueError("Forcing 'tovector' but input X is not a distance matrix.")
    if X.ndim == 1:
        if X.size == 0:
            return np.zeros((1, 1), dtype=X.dtype)
        n = num_obs_y(X)
        M = np.zeros((n, n), dtype=X.dtype)
        i, j = np.triu_indices(n, 1)
        M[i, j] = X
        return M + M.T
    if X.ndim != 2:
        raise ValueError(f'The first argument must be one or two dimensional array. A {X.ndim}-dimensional array is not permitted')
    if checks:
        is_valid_dm(X, throw=True, name='X')
    elif X.shape[0] != X.shape[1]:
        raise ValueError('The matrix argument must be square.')
    i, j = np.triu_indices(X.shape[0], 1)
    return X[i, j]


def directed_hausdorff(u, v, rng=0, *, seed=None):
    """(distance, index in u, index in v) of the directed Hausdorff distance."""
    from vectorphile.spatial import KDTree
    d, i = KDTree(v).query(u)
    k = int(np.argmax(d))
    return float(d[k]), k, int(i[k])


__all__ = ['cdist', 'pdist', 'squareform', 'directed_hausdorff', 'is_valid_dm', 'is_valid_y', 'num_obs_dm', 'num_obs_y'] \
    + sorted(f.__name__ for f in _FUNCS)
