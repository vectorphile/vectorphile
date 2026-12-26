"""Model inspection: permutation_importance and partial_dependence (scikit-learn semantics).

Works on data frames (columns are shuffled in a copy), numpy arrays, vectorphile Matrix and lists of rows, with any
scorer name or callable; n_jobs runs columns in threads (the native kernels release the GIL).
"""
import array as _array
import math
import random as _random
from concurrent.futures import ThreadPoolExecutor

from vectorphile.ml.pipeline import Bunch, _workers
from vectorphile.ml.tree import Matrix


def _n(X):
    return X.shape[0] if hasattr(X, 'shape') else len(X)


def _p(X):
    if hasattr(X, 'shape'):
        return X.shape[1]
    return len(X[0])


def _take(X, idx):
    from vectorphile.ml.model_selection import _safe_indexing
    return _safe_indexing(X, idx)


def _with_column(X, j, perm):
    """a copy of X whose column j is reordered by perm"""
    if hasattr(X, 'iloc') and hasattr(X, 'columns'):
        Y = X.copy()
        col = X.iloc[:, j]
        Y[X.columns[j]] = col.iloc[perm].to_numpy() if hasattr(col.iloc[perm], 'to_numpy') else list(col.iloc[perm])
        return Y
    if isinstance(X, Matrix):
        f = X.flat(); p = X.p
        out = _array.array('d', f)
        col = f[j::p]
        out[j::p] = _array.array('d', (col[i] for i in perm))
        M = Matrix.__new__(Matrix); M.buf, M.n, M.p = out, X.n, p
        return M
    if hasattr(X, 'copy') and hasattr(X, 'ndim'):            # numpy
        Y = X.copy()
        Y[:, j] = X[perm, j]
        return Y
    rows = [list(r) for r in X]
    col = [r[j] for r in rows]
    for i, k in enumerate(perm):
        rows[i][j] = col[k]
    return rows


def _scorer_map(estimator, scoring):
    from vectorphile.ml.metrics import check_scoring, get_scorer
    if scoring is None or callable(scoring) or isinstance(scoring, str):
        return {'score': check_scoring(estimator, scoring)}, False
    if isinstance(scoring, dict):
        return {k: get_scorer(v) for k, v in scoring.items()}, True
    return {s: get_scorer(s) for s in scoring}, True


def permutation_importance(estimator, X, y, *, scoring=None, n_repeats=5, n_jobs=None, random_state=None,
                           sample_weight=None, max_samples=1.0):
    rng = random_state if isinstance(random_state, _random.Random) else _random.Random(random_state)
    n = _n(X)
    if max_samples < 1.0 or (isinstance(max_samples, int) and max_samples < n and not isinstance(max_samples, float)):
        k = int(max_samples * n) if isinstance(max_samples, float) else int(max_samples)
        idx = sorted(rng.sample(range(n), k))
        X, y = _take(X, idx), _take(y, idx)
        if sample_weight is not None:
            sample_weight = _take(sample_weight, idx)
        n = k
    scorers, multi = _scorer_map(estimator, scoring)

    def score_all(Xs):
        out = {}
        for k, s in scorers.items():
            out[k] = float(s(estimator, Xs, y, sample_weight=sample_weight) if sample_weight is not None else s(estimator, Xs, y))
        return out

    base = score_all(X)
    p = _p(X)
    seeds = [rng.getrandbits(31) for _ in range(p)]

    def column(j):
        r = _random.Random(seeds[j])
        res = {k: [] for k in scorers}
        for _ in range(n_repeats):
            perm = list(range(n)); r.shuffle(perm)
            sc = score_all(_with_column(X, j, perm))
            for k in scorers:
                res[k].append(base[k] - sc[k])
        return res

    w = _workers(n_jobs, p)
    if w > 1:
        with ThreadPoolExecutor(w) as ex:
            cols = list(ex.map(column, range(p)))
    else:
        cols = [column(j) for j in range(p)]

    def bunch(k):
        imps = [c[k] for c in cols]
        means = [sum(v) / len(v) for v in imps]
        stds = [math.sqrt(sum((x - m) ** 2 for x in v) / len(v)) for v, m in zip(imps, means)]
        return Bunch(importances_mean=_Vec(means), importances_std=_Vec(stds), importances=imps)

    if multi:
        return {k: bunch(k) for k in scorers}
    return bunch('score')


class _Vec(list):
    """a list of floats that also answers argsort / tolist / indexing by a list, as numpy arrays do"""

    def tolist(self):
        return list(self)

    def argsort(self):
        return sorted(range(len(self)), key=self.__getitem__)

    def __neg__(self):
        return _Vec(-v for v in self)

    def __getitem__(self, k):
        if isinstance(k, (list, tuple)):
            return _Vec(list.__getitem__(self, i) for i in k)
        r = list.__getitem__(self, k)
        return _Vec(r) if isinstance(k, slice) else r


def partial_dependence(estimator, X, features, *, sample_weight=None, categorical_features=None, feature_names=None,
                       response_method='auto', percentiles=(0.05, 0.95), grid_resolution=100, custom_values=None,
                       method='brute', kind='average'):
    """Brute-force partial dependence: the averaged prediction while each grid value is forced into the feature(s)."""
    from vectorphile.ml.preprocessing import _numeric
    M = _numeric(X)
    feats = [features] if isinstance(features, (int, str)) else list(features)
    names = list(X.columns) if hasattr(X, 'columns') else None
    feats = [names.index(f) if isinstance(f, str) else f for f in feats]
    grids = []
    for j in feats:
        col = sorted(v for v in M.column(j) if v == v)
        if custom_values and j in custom_values:
            grids.append(list(custom_values[j])); continue
        uniq = sorted(set(col))
        if len(uniq) <= grid_resolution:
            grids.append(uniq); continue
        lo = col[int(percentiles[0] * (len(col) - 1))]; hi = col[int(percentiles[1] * (len(col) - 1))]
        grids.append([lo + (hi - lo) * t / (grid_resolution - 1) for t in range(grid_resolution)])
    import itertools
    combos = list(itertools.product(*grids))
    clf = hasattr(estimator, 'predict_proba') and response_method in ('auto', 'predict_proba')
    avg, ind = [], []
    for c in combos:
        Xc = X
        for j, v in zip(feats, c):
            Xc = _set_column(Xc, j, v)
        pred = estimator.predict_proba(Xc) if clf else estimator.predict(Xc)
        pred = pred.tolist() if hasattr(pred, 'tolist') else list(pred)
        if clf:
            pred = [r[1] if len(r) == 2 else r for r in pred]
        ind.append(pred)
        if pred and isinstance(pred[0], list):
            avg.append([sum(r[k] for r in pred) / len(pred) for k in range(len(pred[0]))])
        else:
            avg.append(sum(pred) / len(pred))
    out = Bunch(grid_values=grids)
    if kind in ('average', 'both'):
        out['average'] = [avg]
    if kind in ('individual', 'both'):
        out['individual'] = [list(map(list, zip(*ind)))]
    return out


def _set_column(X, j, v):
    if hasattr(X, 'iloc') and hasattr(X, 'columns'):
        Y = X.copy(); Y[X.columns[j]] = v
        return Y
    if isinstance(X, Matrix):
        out = _array.array('d', X.flat()); out[j::X.p] = _array.array('d', [float(v)] * X.n)
        M = Matrix.__new__(Matrix); M.buf, M.n, M.p = out, X.n, X.p
        return M
    if hasattr(X, 'copy') and hasattr(X, 'ndim'):
        Y = X.copy(); Y[:, j] = v
        return Y
    rows = [list(r) for r in X]
    for r in rows:
        r[j] = v
    return rows


__all__ = ['permutation_importance', 'partial_dependence']
