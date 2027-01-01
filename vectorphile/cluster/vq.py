"""k-means and vector quantisation with the names and arguments of scipy.cluster.vq"""
from __future__ import annotations
import warnings

import vectorphile.numpy as np
from vectorphile.scipy._base import public
from vectorphile.spatial.distance import cdist


class ClusterError(Exception): pass


def _obs(x, finite=True):
    x = np.asarray(x)
    if x.dtype.kind != 'f': x = x.astype('float64')
    if finite and not np.isfinite(x).all(): raise ValueError('array must not contain infs or NaNs')
    return x


def _rng(rng):
    if hasattr(rng, 'standard_normal'): return rng
    return np.random.default_rng(rng)


def whiten(obs, check_finite=True):
    """Every column divided by its standard deviation"""
    obs = _obs(obs, check_finite); s = np.std(obs, axis=0); flat = s == 0
    if np.any(flat):
        warnings.warn('Some columns have standard deviation zero. The values of these columns will not change.', RuntimeWarning, stacklevel=2); s = np.where(flat, 1.0, s)
    return obs / s


def vq(obs, code_book, check_finite=True):
    """The nearest code of every observation and the distance to it"""
    a, b = _obs(obs, check_finite), _obs(code_book, check_finite)
    if a.ndim != b.ndim: raise ValueError('Observation and code_book should have the same rank')
    if a.ndim == 1: a, b = a[:, None], b[:, None]
    if a.ndim != 2: raise ValueError('ndim different than 1 or 2 are not supported')
    if a.shape[1] != b.shape[1]: raise ValueError(f'Number of features mismatch: {a.shape[1]} and {b.shape[1]}')
    code, dist, step = [], [], max(1, 4_000_000 // max(1, b.shape[0]))
    for i in range(0, max(1, a.shape[0]), step):
        d = np.asarray(cdist(a[i:i + step], b)); c = np.argmin(d, axis=1); code.append(c); dist.append(np.take_along_axis(d, c[:, None], 1)[:, 0])
    return np.concatenate(code).astype('int32'), np.concatenate(dist).astype(a.dtype)


def py_vq(obs, code_book, check_finite=True): return vq(obs, code_book, check_finite)


def _means(x, code, k):
    """The mean of the observations of every code and which codes have any"""
    y = x if x.ndim == 2 else x[:, None]; n = np.bincount(code, minlength=k)
    m = np.stack([np.bincount(code, weights=y[:, j], minlength=k) for j in range(y.shape[1])], 1) / np.maximum(n, 1)[:, None]
    return (m if x.ndim == 2 else m[:, 0]).astype(x.dtype), n > 0


def _lloyd(x, book, thresh):
    last = float('inf')
    while True:
        code, d = vq(x, book, False); now = float(np.mean(d)); book, has = _means(x, code, book.shape[0]); book = book[has]
        if last == now or not abs(last - now) > thresh: break
        last = now
    return book, float(np.mean(vq(x, book, False)[1]))


def _points(x, k, rng): return x[np.asarray(rng.choice(x.shape[0], size=int(k), replace=False))]


def _spread(x, k, rng):
    """Codes drawn from the normal distribution that fits the observations"""
    mu = np.mean(x, axis=0)
    if x.ndim == 1: return np.asarray(rng.standard_normal(size=k)) * float(np.std(x, ddof=1)) + mu
    c = x - mu
    if x.shape[1] > x.shape[0]:
        _, s, vh = np.linalg.svd(c, full_matrices=False); return np.asarray(rng.standard_normal(size=(k, len(s)))) @ (s[:, None] * vh / (x.shape[0] - 1.0) ** 0.5) + mu
    return np.asarray(rng.standard_normal(size=(k, x.shape[1]))) @ np.linalg.cholesky(np.atleast_2d(c.T @ c / (x.shape[0] - 1))).T + mu


def _plusplus(x, k, rng):
    y = x if x.ndim == 2 else x[:, None]; at = [int(rng.integers(y.shape[0]) if hasattr(rng, 'integers') else rng.randint(y.shape[0]))]; near = None
    for _ in range(1, k):
        d = np.asarray(cdist(y[at[-1]:at[-1] + 1], y, 'sqeuclidean'))[0]; near = d if near is None else np.minimum(near, d)
        at.append(min(int(np.searchsorted(np.cumsum(near / near.sum()), rng.uniform())), y.shape[0] - 1))
    return x[np.asarray(at)]


def kmeans(obs, k_or_guess, iter=20, thresh=1e-05, check_finite=True, *, rng=None, seed=None):
    """The best of `iter` runs of k-means: the codes and the mean distance to them"""
    x = _obs(obs, check_finite); g = np.asarray(k_or_guess)
    if iter < 1: raise ValueError(f'iter must be at least 1, got {iter}')
    if g.size < 1: raise ValueError(f'Asked for 0 clusters. Initial book was {g}')
    if g.size > 1: return _lloyd(x, _obs(g, check_finite), thresh)
    k = int(g.reshape(-1)[0])
    if k != float(g.reshape(-1)[0]): raise ValueError('If k_or_guess is a scalar, it must be an integer.')
    if k < 1: raise ValueError(f'Asked for {k} clusters.')
    rng = _rng(seed if rng is None else rng); best = None
    for _ in range(iter):
        r = _lloyd(x, _points(x, k, rng), thresh)
        if best is None or r[1] < best[1]: best = r
    return best


def kmeans2(data, k, iter=10, thresh=1e-05, minit='random', missing='warn', check_finite=True, *, rng=None, seed=None):
    """`iter` steps of k-means from the start chosen by minit ('random', 'points', '++' or 'matrix'): the codes and each observation's code"""
    if int(iter) < 1: raise ValueError(f'Invalid iter ({iter}), must be a positive integer.')
    if missing not in ('warn', 'raise'): raise ValueError(f'Unknown missing method {missing!r}')
    x = _obs(data, check_finite); g = np.asarray(k)
    if x.ndim not in (1, 2): raise ValueError('Input of rank > 2 is not supported.')
    if x.size < 1 or g.size < 1: raise ValueError('Empty input is not supported.')
    if minit == 'matrix' or g.size > 1:
        if x.ndim != g.ndim: raise ValueError("k array doesn't match data rank")
        if x.ndim > 1 and g.shape[1] != x.shape[1]: raise ValueError("k array doesn't match data dimension")
        book = _obs(g); n = g.shape[0]
    else:
        v = float(g.reshape(-1)[0]); n = int(v)
        if n < 1: raise ValueError(f'Cannot ask kmeans2 for {n} clusters (k was {g})')
        if n != v: warnings.warn('k was not an integer, was converted.', stacklevel=2)
        start = {'random': _spread, 'points': _points, '++': _plusplus}.get(minit)
        if start is None: raise ValueError(f'Unknown init method {minit!r}')
        book = start(x, n, _rng(seed if rng is None else rng))
    for _ in range(int(iter)):
        code = vq(x, book, False)[0]; new, has = _means(x, code, n)
        if not has.all():
            text = 'One of the clusters is empty. Re-run kmeans with a different initialization.'
            if missing == 'raise': raise ClusterError(text)
            warnings.warn(text, stacklevel=2); new = np.where(has if x.ndim == 1 else has[:, None], new, book)
        book = new
    return book, code


__all__ = public(globals())
