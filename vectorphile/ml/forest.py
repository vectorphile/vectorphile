"""Random forests and Extra-Trees on the native tree engine.

The data is flattened once; a bootstrap sample is passed to each tree as per-row weights (how often each row was drawn), so no
copy is made per tree. Trees grow in parallel threads (the native builder releases the GIL); n_jobs=-1 uses every core.
"""
import array as _array
import os
import random as _random
from concurrent.futures import ThreadPoolExecutor

from vectorphile.ml.tree import (Matrix, _vector, DecisionTreeClassifier, DecisionTreeRegressor, ExtraTreeClassifier,
                                 ExtraTreeRegressor)


def _workers(n_jobs, n_trees):
    if n_jobs is None or n_jobs == 1:
        return 1
    cores = os.cpu_count() or 1
    k = cores if n_jobs < 0 else n_jobs
    return max(1, min(k, n_trees))


class _Forest:
    _tree = None
    _classifier = False

    def __init__(self, n_estimators=100, criterion=None, max_depth=None, min_samples_split=2, min_samples_leaf=1,
                 max_features='sqrt', bootstrap=True, max_samples=None, random_state=None, n_jobs=-1, class_weight=None,
                 min_impurity_decrease=0.0, oob_score=False):
        self.n_estimators = n_estimators
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.max_samples = max_samples
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.class_weight = class_weight
        self.min_impurity_decrease = min_impurity_decrease
        self.oob_score = oob_score

    _PARAMS = ('n_estimators', 'criterion', 'max_depth', 'min_samples_split', 'min_samples_leaf', 'max_features', 'bootstrap',
               'max_samples', 'random_state', 'n_jobs', 'class_weight', 'min_impurity_decrease', 'oob_score')

    def get_params(self, deep=True):
        import inspect
        own = inspect.signature(type(self).__init__).parameters
        keys = [k for k in self._PARAMS if k in own] if not any(v.kind == v.VAR_KEYWORD for v in own.values()) else list(self._PARAMS)
        return {k: getattr(self, k) for k in keys if hasattr(self, k)}

    def set_params(self, **params):
        for k, v in params.items():
            setattr(self, k, v)
        return self

    def _make_tree(self, seed):
        kw = dict(max_depth=self.max_depth, min_samples_split=self.min_samples_split, min_samples_leaf=self.min_samples_leaf,
                  max_features=self.max_features, random_state=seed, min_impurity_decrease=self.min_impurity_decrease)
        if self.criterion is not None:
            kw['criterion'] = self.criterion
        if self._classifier:
            kw['class_weight'] = self.class_weight
        return self._tree(**kw)

    def fit(self, X, y, sample_weight=None):
        from vectorphile._core import _vp_tree as _T
        M = Matrix(X)
        yl = _vector(y, M.n)
        base_w = None if sample_weight is None else _array.array('d', (float(w) for w in _vector(sample_weight, M.n, 'sample_weight')))
        proto = self._make_tree(1)
        if self._classifier:
            self.classes_ = sorted(set(yl))
            self.n_classes_ = len(self.classes_)
            index = {c: i for i, c in enumerate(self.classes_)}
            yb = _array.array('d', (float(index[c]) for c in yl))
            crit = {'gini': 0, 'entropy': 1, 'log_loss': 1}.get(proto.criterion)
            if crit is None:
                raise ValueError(f"criterion must be 'gini', 'entropy' or 'log_loss', not {proto.criterion!r}")
            if self.class_weight is not None:   # per-class factors on the whole training set, folded into the base weights
                if self.class_weight in ('balanced', 'balanced_subsample'):
                    counts = [0] * self.n_classes_
                    for c in yb:
                        counts[int(c)] += 1
                    cw = [M.n / (self.n_classes_ * max(1, k)) for k in counts]
                else:
                    cw = [float(self.class_weight.get(c, 1.0)) for c in self.classes_]
                base_w = _array.array('d', ((1.0 if base_w is None else base_w[i]) * cw[int(c)] for i, c in enumerate(yb)))
        else:
            yb = _array.array('d', (float(v) for v in yl))
            crit = proto._crit(yb)
        n_out = self.n_classes_ if self._classifier else 1
        rng = _random.Random(self.random_state)
        draws = M.n if self.max_samples is None else (int(self.max_samples * M.n) if isinstance(self.max_samples, float) else int(self.max_samples))
        jobs = [(rng.getrandbits(62) + 1, rng.getrandbits(62) + 1) for _ in range(int(self.n_estimators))]

        def grow(job):
            seed, bseed = job
            if self.bootstrap:
                w = _array.array('d'); w.frombytes(_T.bootstrap(M.n, draws, bseed, base_w))
            else:
                w = base_w
            t = self._make_tree(seed)
            if self._classifier:
                t.classes_, t.n_classes_, t._n_out = list(self.classes_), self.n_classes_, n_out
            t._grow(M, yb, w, n_out, crit)
            return t, w

        k = _workers(self.n_jobs, len(jobs))
        if k == 1:
            grown = [grow(j) for j in jobs]
        else:
            with ThreadPoolExecutor(k) as ex:
                grown = list(ex.map(grow, jobs))
        self.estimators_ = [t for t, _ in grown]
        self.n_features_in_ = M.p
        imp = [0.0] * M.p
        for t in self.estimators_:
            for j, v in enumerate(t.feature_importances_):
                imp[j] += v
        s = sum(imp)
        self.feature_importances_ = [v / s for v in imp] if s > 0 else imp
        if self.oob_score and self.bootstrap:
            self.oob_score_ = self._oob(M, yl, [w for _, w in grown])
        return self

    def _oob(self, M, yl, weights):
        """Score each row only with the trees that never saw it."""
        n, K = M.n, (self.n_classes_ if self._classifier else 1)
        acc = [[0.0] * K for _ in range(n)]
        seen = [0] * n
        for t, w in zip(self.estimators_, weights):
            out = t._raw(M)[0]
            for i in range(n):
                if w[i] == 0:
                    seen[i] += 1
                    for c in range(K):
                        acc[i][c] += out[i * K + c]
        rows = [i for i in range(n) if seen[i]]
        if not rows:
            return None
        if self._classifier:
            idx = {c: j for j, c in enumerate(self.classes_)}
            return sum(max(range(K), key=acc[i].__getitem__) == idx[yl[i]] for i in rows) / len(rows)
        ys = [float(yl[i]) for i in rows]
        pred = [acc[i][0] / seen[i] for i in rows]
        mu = sum(ys) / len(ys)
        return 1 - sum((a - b) ** 2 for a, b in zip(ys, pred)) / (sum((a - mu) ** 2 for a in ys) + 1e-12)

    def apply(self, X):
        """The leaf every row ends in, one column per tree"""
        import vectorphile.numpy as np
        M = Matrix(X)
        return np.stack([t.apply(M) for t in self.estimators_], axis=1)

    def decision_path(self, X):
        """(rows by the nodes of all trees, where every tree's nodes begin)"""
        import vectorphile.numpy as np
        from vectorphile.scipy.sparse import hstack
        M = Matrix(X)
        parts = [t.decision_path(M) for t in self.estimators_]
        return hstack(parts).tocsr(), np.cumsum(np.array([0] + [p.shape[1] for p in parts]))

    def _mean_raw(self, X):
        M = Matrix(X)
        total = None
        for t in self.estimators_:
            raw, _ = t._raw(M)
            if total is None:
                total = _array.array('d', raw)
            else:
                for i in range(len(raw)):
                    total[i] += raw[i]
        T = len(self.estimators_)
        return [v / T for v in total], M.n


class _ForestClassifier(_Forest):
    _classifier = True

    def predict_proba(self, X):
        raw, n = self._mean_raw(X)
        K = self.n_classes_
        return [raw[i * K:(i + 1) * K] for i in range(n)]

    def predict_log_proba(self, X):
        import vectorphile.numpy as np
        with np.errstate(divide='ignore'):
            return np.log(np.array(self.predict_proba(X)))

    def predict(self, X):
        return [self.classes_[max(range(len(p)), key=p.__getitem__)] for p in self.predict_proba(X)]

    def score(self, X, y):
        preds = self.predict(X)
        y = _vector(y, len(preds))
        return sum(a == b for a, b in zip(preds, y)) / len(y)


class _ForestRegressor(_Forest):
    def predict(self, X):
        return self._mean_raw(X)[0]

    def score(self, X, y):
        preds = self.predict(X)
        y2 = [float(v) for v in _vector(y, len(preds))]
        mu = sum(y2) / len(y2)
        return float(1 - sum((a - b) ** 2 for a, b in zip(y2, preds)) / (sum((v - mu) ** 2 for v in y2) + 1e-12))


class RandomForestClassifier(_ForestClassifier):
    """Breiman (2001): bootstrap samples, a random subset of features at every split."""
    _tree = DecisionTreeClassifier


class RandomForestRegressor(_ForestRegressor):
    _tree = DecisionTreeRegressor

    def __init__(self, n_estimators=100, criterion=None, max_depth=None, min_samples_split=2, min_samples_leaf=1,
                 max_features=1.0, bootstrap=True, max_samples=None, random_state=None, n_jobs=-1,
                 min_impurity_decrease=0.0, oob_score=False):
        super().__init__(n_estimators, criterion, max_depth, min_samples_split, min_samples_leaf, max_features, bootstrap,
                         max_samples, random_state, n_jobs, None, min_impurity_decrease, oob_score)


class ExtraTreesClassifier(_ForestClassifier):
    """Geurts et al. (2006): random thresholds, the whole training set for every tree by default."""
    _tree = ExtraTreeClassifier

    def __init__(self, n_estimators=100, criterion=None, max_depth=None, min_samples_split=2, min_samples_leaf=1,
                 max_features='sqrt', bootstrap=False, max_samples=None, random_state=None, n_jobs=-1, class_weight=None,
                 min_impurity_decrease=0.0, oob_score=False):
        super().__init__(n_estimators, criterion, max_depth, min_samples_split, min_samples_leaf, max_features, bootstrap,
                         max_samples, random_state, n_jobs, class_weight, min_impurity_decrease, oob_score)


class ExtraTreesRegressor(_ForestRegressor):
    _tree = ExtraTreeRegressor

    def __init__(self, n_estimators=100, criterion=None, max_depth=None, min_samples_split=2, min_samples_leaf=1,
                 max_features=1.0, bootstrap=False, max_samples=None, random_state=None, n_jobs=-1,
                 min_impurity_decrease=0.0, oob_score=False):
        super().__init__(n_estimators, criterion, max_depth, min_samples_split, min_samples_leaf, max_features, bootstrap,
                         max_samples, random_state, n_jobs, None, min_impurity_decrease, oob_score)


class RandomTreesEmbedding(_Forest):
    """Rows as the leaves they reach in trees of random splits: a sparse table of ones, one per tree"""
    _tree = ExtraTreeRegressor

    def __init__(self, n_estimators=100, *, max_depth=5, min_samples_split=2, min_samples_leaf=1, min_impurity_decrease=0.0, sparse_output=True, n_jobs=None, random_state=None):
        super().__init__(n_estimators, None, max_depth, min_samples_split, min_samples_leaf, 1, False, None, random_state, n_jobs, None, min_impurity_decrease)
        self.sparse_output = sparse_output

    _PARAMS = ('n_estimators', 'max_depth', 'min_samples_split', 'min_samples_leaf', 'min_impurity_decrease', 'sparse_output', 'n_jobs', 'random_state')

    def fit(self, X, y=None, sample_weight=None):
        M = Matrix(X)
        draw = _random.Random(self.random_state)
        super().fit(M, [draw.random() for _ in range(M.n)], sample_weight)
        self._leaves = [[k for k, v in enumerate(t.tree_.children_left.tolist()) if v < 0] for t in self.estimators_]
        self._n_features_out = sum(map(len, self._leaves))
        return self

    def transform(self, X):
        import vectorphile.numpy as np
        from vectorphile.scipy.sparse import csr_matrix
        leaf = self.apply(X)
        n, k = leaf.shape
        cols, start = [], 0
        for j, own in enumerate(self._leaves):
            cols.append(np.searchsorted(np.array(own), leaf[:, j]) + start)
            start += len(own)
        out = csr_matrix((np.ones(n * k), np.stack(cols, axis=1).reshape(-1), np.arange(0, n * k + 1, k)), shape=(n, start))
        return out if self.sparse_output else out.toarray()

    def fit_transform(self, X, y=None, sample_weight=None):
        return self.fit(X, y, sample_weight).transform(X)

    def get_feature_names_out(self, input_features=None):
        import vectorphile.numpy as np
        return np.asarray([f'randomtreesembedding_{t}_{k}' for t, own in enumerate(self._leaves) for k in own], dtype=object)
