"""More of scikit-learn's model_selection: group splitters, the permutation test and decision thresholds."""
import math
from itertools import combinations

from vectorphile.ml._arr import BaseEstimator, ClassifierMixin, MetaEstimatorMixin, fitted, labels, np, rng, rows, warnings
from vectorphile.ml._base import _available_if, clone, is_classifier
from vectorphile.ml.model_selection import ShuffleSplit, StratifiedShuffleSplit, _encode, _num_samples, _parallel, _Splitter, _to_list, check_cv, cross_val_score


def _groups(groups):
    if groups is None: raise ValueError("The 'groups' parameter should not be None.")
    return _encode(_to_list(groups))


def _split(n, test): t = set(test); return [i for i in range(n) if i not in t], sorted(t)


class LeavePGroupsOut(_Splitter):
    def __init__(self, n_groups): self.n_groups = n_groups
    def _size(self): return self.n_groups
    def get_n_splits(self, X=None, y=None, groups=None): return math.comb(len(_groups(groups)[1]), self._size())

    def split(self, X, y=None, groups=None):
        codes, names = _groups(groups); p = self._size()
        if p >= len(names): raise ValueError(f'The groups parameter contains fewer than (or equal to) n_groups ({p}) numbers of unique groups ({names}). LeavePGroupsOut expects that at least n_groups + 1 ({p + 1}) unique groups be present')
        for c in combinations(range(len(names)), p): yield _split(len(codes), [i for i, g in enumerate(codes) if g in c])


class LeaveOneGroupOut(LeavePGroupsOut):
    def __init__(self): pass
    def _size(self): return 1


class LeavePOut(_Splitter):
    def __init__(self, p): self.p = p
    def get_n_splits(self, X=None, y=None, groups=None):
        if X is None: raise ValueError("The 'X' parameter should not be None.")
        return math.comb(_num_samples(X), self.p)

    def split(self, X, y=None, groups=None):
        n = _num_samples(X)
        if n <= self.p: raise ValueError(f'p={self.p} must be strictly less than the number of samples={n}')
        for c in combinations(range(n), self.p): yield _split(n, c)


class GroupShuffleSplit(ShuffleSplit):
    """ShuffleSplit over the groups: test_size is a share of the groups, not of the rows"""
    def __init__(self, n_splits=5, *, test_size=None, train_size=None, random_state=None): super().__init__(n_splits, test_size=test_size, train_size=train_size, random_state=random_state)

    def split(self, X, y=None, groups=None):
        codes, names = _groups(groups); inner = ShuffleSplit(self.n_splits, test_size=0.2 if self.test_size is None and self.train_size is None else self.test_size, train_size=self.train_size, random_state=self.random_state)
        for tr, te in inner.split(names): tr, te = set(tr), set(te); yield [i for i, g in enumerate(codes) if g in tr], [i for i, g in enumerate(codes) if g in te]


class StratifiedGroupKFold(_Splitter):
    """Groups stay whole and each fold's class shares are kept as even as can be: the most uneven groups are placed first"""
    def __init__(self, n_splits=5, *, shuffle=False, random_state=None): self.n_splits, self.shuffle, self.random_state = int(n_splits), shuffle, random_state

    def split(self, X, y, groups=None):
        cls, names = _encode(_to_list(y)); g, gnames = _groups(groups); k, c, m = self.n_splits, len(names), len(gnames); total = [cls.count(j) for j in range(c)]
        if all(k > t for t in total): raise ValueError(f'n_splits={k} cannot be greater than the number of members in each class.')
        if k > min(total): warnings.warn(f'The least populated class in y has only {min(total)} members, which is less than n_splits={k}.', UserWarning)
        if k > m: raise ValueError(f'Cannot have number of splits n_splits={k} greater than the number of groups: {m}.')
        per = [[0.0] * c for _ in range(m)]
        for a, b in zip(g, cls): per[a][b] += 1
        order = list(range(m))
        if self.shuffle: p = np.arange(m); rng(self.random_state).shuffle(p); order = p.tolist()
        std = lambda v: math.sqrt(sum((x - sum(v) / len(v)) ** 2 for x in v) / len(v))
        order = [order[i] for i in np.argsort(-np.std(np.asarray([per[i] for i in order]), axis=1), kind='stable').tolist()]; folds = [[0.0] * c for _ in range(k)]; home = [0] * m
        for a in order:
            best, low, least = 0, math.inf, math.inf
            for f in range(k):
                e = sum(std([(folds[q][j] + (per[a][j] if q == f else 0)) / total[j] for q in range(k)]) for j in range(c)) / c; size = sum(folds[f])
                if e < low and not (low < math.inf and abs(e - low) <= 1e-8 + 1e-5 * abs(low)) or (low < math.inf and abs(e - low) <= 1e-8 + 1e-5 * abs(low) and (size < least or e < low)): best, low, least = f, e, size
            home[a] = best; folds[best] = [x + z for x, z in zip(folds[best], per[a])]
        for f in range(k): yield _split(len(g), [i for i, a in enumerate(g) if home[a] == f])


def permutation_test_score(estimator, X, y, *, groups=None, cv=None, n_permutations=100, n_jobs=None, random_state=0, verbose=0, scoring=None, params=None):
    """(score, scores with shuffled targets, p-value): how often chance does as well as the real targets"""
    y = labels(y); cv = check_cv(cv, y, classifier=is_classifier(estimator)); rs = rng(random_state); n = len(y)

    def run(t): v = cross_val_score(estimator, X, t, groups=groups, cv=cv, scoring=scoring, params=params); return sum(v) / len(v)

    def shuffled():
        if groups is None: return [y[i] for i in rs.permutation(n).tolist()]
        g, at = _to_list(groups), list(range(n))
        for name in sorted(set(g)):
            k = [i for i in range(n) if g[i] == name]
            for i, j in zip(k, rs.permutation(np.asarray(k)).tolist()): at[i] = j
        return [y[i] for i in at]
    score = run(y); null = np.asarray(_parallel(run, [(shuffled(),) for _ in range(n_permutations)], n_jobs)); return score, null, (float((null >= score).sum()) + 1.0) / (n_permutations + 1)


# ------------------------------------------------------------------ decision thresholds
def _positive(est, X, how, pos):
    """(the score of the positive class, the method that gave it)"""
    c = labels(est.classes_); ms = ('predict_proba', 'decision_function') if how == 'auto' else (how,); m = next((m for m in ms if hasattr(est, m)), None)
    if len(c) != 2: raise ValueError(f'Only binary classification is supported. Unknown label type: {len(c)} classes')
    if m is None: raise AttributeError(f'{type(est).__name__} has none of the following attributes: {", ".join(ms)}.')
    if pos is not None and pos not in c: raise ValueError(f'pos_label={pos} is not a valid label: It should be one of {c}')
    S = np.asarray(_to_list(getattr(est, m)(X)), dtype='float64'); second = pos is None or pos == c[1]
    return (S[:, 1 if second else 0] if S.ndim == 2 else S if second else -S), m


def _cut(S, t, classes, pos): c = labels(classes); p = c[1] if pos is None else pos; o = c[0] if p == c[1] else c[1]; return [p if v else o for v in (S >= t).tolist()]


class _Threshold(ClassifierMixin, MetaEstimatorMixin, BaseEstimator):
    @property
    def classes_(self): return (self.estimator_ if hasattr(self, 'estimator_') else self.estimator).classes_
    def _inner(self): return self.estimator_ if hasattr(self, 'estimator_') else self.estimator
    @_available_if(lambda s: hasattr(s._inner(), 'predict_proba'))
    def predict_proba(self, X): return self._inner().predict_proba(X)
    @_available_if(lambda s: hasattr(s._inner(), 'predict_log_proba'))
    def predict_log_proba(self, X): return self._inner().predict_log_proba(X)
    @_available_if(lambda s: hasattr(s._inner(), 'decision_function'))
    def decision_function(self, X): return self._inner().decision_function(X)


class FixedThresholdClassifier(_Threshold):
    """A two-class classifier with the cut you choose instead of 0.5"""
    def __init__(self, estimator, *, threshold='auto', pos_label=None, response_method='auto'): self.estimator, self.threshold, self.pos_label, self.response_method = estimator, threshold, pos_label, response_method
    def fit(self, X, y, **params): self.estimator_ = clone(self.estimator).fit(X, y, **params); return self
    def predict(self, X):
        S, m = _positive(self._inner(), X, self.response_method, self.pos_label); return np.asarray(_cut(S, (0.5 if m == 'predict_proba' else 0.0) if self.threshold == 'auto' else self.threshold, self.classes_, self.pos_label))


class TunedThresholdClassifierCV(_Threshold):
    """Finds, by cross-validation, the cut that makes a metric best"""
    def __init__(self, estimator, *, scoring='balanced_accuracy', response_method='auto', thresholds=100, cv=None, refit=True, n_jobs=None, random_state=None, store_cv_results=False):
        self.estimator, self.scoring, self.response_method, self.thresholds, self.cv, self.refit, self.n_jobs, self.random_state, self.store_cv_results = estimator, scoring, response_method, thresholds, cv, refit, n_jobs, random_state, store_cv_results

    def fit(self, X, y, **params):
        from vectorphile.ml.metrics import accuracy_score, get_scorer, make_scorer
        y = labels(y); sc = make_scorer(accuracy_score) if self.scoring is None else get_scorer(self.scoring); self._pos = sc._kwargs.get('pos_label')
        if len(set(y)) != 2: raise ValueError(f'Only binary classification is supported. Unknown label type: {len(set(y))} classes')

        def curve(est, A, t):
            S, _ = _positive(est, A, self.response_method, self._pos); T = np.linspace(float(S.min()), float(S.max()), self.thresholds) if isinstance(self.thresholds, int) else np.asarray(self.thresholds, dtype='float64')
            return np.asarray([sc._sign * sc._score_func(t, _cut(S, c, est.classes_, self._pos), **sc._kwargs) for c in T.tolist()], dtype='float64'), T
        if self.cv == 'prefit':
            if self.refit is True: raise ValueError("When cv='prefit', refit cannot be True.")
            self.estimator_ = self.estimator; parts = [curve(self.estimator, X, y)]
        else:
            cv = StratifiedShuffleSplit(1, test_size=self.cv, random_state=self.random_state) if isinstance(self.cv, float) and 0 < self.cv < 1 else check_cv(self.cv, y, classifier=True); splits = list(cv.split(X, y))
            if self.refit is False and len(splits) > 1: raise ValueError('When cv has several folds, refit cannot be False.')
            part = lambda e, tr: clone(e).fit(rows(X, tr), [y[i] for i in tr], **params)
            self.estimator_ = clone(self.estimator).fit(X, y, **params) if self.refit else part(self.estimator, splits[0][0])
            parts = _parallel(lambda tr, te: curve(part(self.estimator, tr), rows(X, te), [y[i] for i in te]), splits, self.n_jobs)
        if any(abs(float(T[0]) - float(T[-1])) < 1e-8 for _, T in parts): raise ValueError('The provided estimator makes constant predictions. Therefore, it is impossible to optimize the decision threshold.')
        T = np.linspace(min(float(t.min()) for _, t in parts), max(float(t.max()) for _, t in parts), self.thresholds) if isinstance(self.thresholds, int) else np.asarray(self.thresholds, dtype='float64')
        S = sum(np.interp(T, t, s) for s, t in parts) / len(parts); i = int(S.argmax()); self.best_score_, self.best_threshold_ = float(S[i]), float(T[i])
        if self.store_cv_results: self.cv_results_ = {'thresholds': T, 'scores': S}
        return self

    def predict(self, X): fitted(self, 'best_threshold_'); S, _ = _positive(self.estimator_, X, self.response_method, self._pos); return np.asarray(_cut(S, self.best_threshold_, self.classes_, self._pos))
