"""Many classes from two-class estimators: one against the rest, one against one, and output codes."""
from itertools import combinations

from vectorphile.ml._arr import BaseEstimator, ClassifierMixin, MetaEstimatorMixin, classes_of, fitted, labels, np, rng, rows
from vectorphile.ml._base import clone, is_regressor
from vectorphile.ml.model_selection import _num_samples, _parallel


def _arr(v): return np.asarray(v.tolist() if hasattr(v, 'tolist') else v, dtype='float64')


def _binary_score(est, X):
    """How sure a two-class estimator is of its second class"""
    if is_regressor(est): return _arr(est.predict(X)).reshape(-1)
    if hasattr(est, 'decision_function'):
        s = _arr(est.decision_function(X)); return s.reshape(-1) if s.ndim == 1 or s.shape[1] == 1 else s[:, 1]
    return _arr(est.predict_proba(X))[:, 1]


def _cut(est): return 0.0 if hasattr(est, 'decision_function') and not is_regressor(est) else 0.5


class _Constant:
    """Stands in for a label that was the same in every row"""
    def __init__(self, value): self.value = float(value)
    def decision_function(self, X): return np.full(_num_samples(X), self.value)
    predict = decision_function
    def predict_proba(self, X): return np.ones((_num_samples(X), 1)) * np.asarray([1 - self.value, self.value])


def _fit_binary(est, X, y, kw, names=None):
    if len(set(y)) == 1:
        from vectorphile.ml._arr import warnings
        if names is not None: warnings.warn(f'Label {names[1] if y[0] else names[0]} is present in all training examples.', stacklevel=3)
        return _Constant(y[0])
    return clone(est).fit(X, y, **kw)


def _partial(est, X, y, first, kw): return est.partial_fit(X, y, classes=[0, 1], **kw) if first else est.partial_fit(X, y, **kw)


class OneVsRestClassifier(ClassifierMixin, MetaEstimatorMixin, BaseEstimator):
    def __init__(self, estimator, *, n_jobs=None, verbose=0): self.estimator, self.n_jobs, self.verbose = estimator, n_jobs, verbose

    def _targets(self, y):
        y = labels(y)
        if isinstance(y[0], (list, tuple)): self.multilabel_ = True; return [[int(r[j]) for r in y] for j in range(len(y[0]))], np.arange(len(y[0]))
        self.multilabel_ = False; c, _ = classes_of(y); names = c.tolist()
        return [[int(v == k) for v in y] for k in (names[1:] if len(names) == 2 else names)], c

    def fit(self, X, y, **fit_params):
        Y, self.classes_ = self._targets(y); c = self.classes_.tolist(); who = [(f'not {k}', k) for k in (c[1:] if len(Y) == 1 and len(c) == 2 else c)]
        self.estimators_ = _parallel(lambda t, n: _fit_binary(self.estimator, X, t, fit_params, n), list(zip(Y, who)), self.n_jobs); self._width(); return self

    def _width(self):
        if hasattr(self.estimators_[0], 'n_features_in_'): self.n_features_in_ = self.estimators_[0].n_features_in_

    def partial_fit(self, X, y, classes=None, **kw):
        first = not hasattr(self, 'estimators_')
        if first:
            if classes is None: raise ValueError('classes must be passed on the first call to partial_fit.')
            self.classes_, _ = classes_of(classes); self.multilabel_ = False; k = len(self.classes_); self.estimators_ = [clone(self.estimator) for _ in range(1 if k == 2 else k)]
        c = self.classes_.tolist(); y = labels(y)
        if set(y) - set(c): raise ValueError('Mini-batch contains {} while classes must be subset of {}'.format(sorted(set(y)), c))
        for e, k in zip(self.estimators_, c[1:] if len(c) == 2 else c): _partial(e, X, [int(v == k) for v in y], first, kw)
        self._width(); return self

    @property
    def n_classes_(self): return len(self.classes_)

    def predict(self, X):
        fitted(self, 'estimators_'); S = np.stack([_binary_score(e, X) for e in self.estimators_], axis=1)
        if self.multilabel_: return (S > _cut(self.estimators_[0])).astype('int64')
        return self.classes_[(S[:, 0] > _cut(self.estimators_[0])).astype('int64') if len(self.estimators_) == 1 else S.argmax(axis=1)]

    def predict_proba(self, X):
        fitted(self, 'estimators_'); P = np.stack([_arr(e.predict_proba(X))[:, 1] for e in self.estimators_], axis=1)
        if P.shape[1] == 1: P = np.concatenate([1 - P, P], axis=1)
        if self.multilabel_: return P
        s = P.sum(axis=1, keepdims=True); return P / np.where(s == 0, 1.0, s)

    def decision_function(self, X):
        fitted(self, 'estimators_')
        return _arr(self.estimators_[0].decision_function(X)) if len(self.estimators_) == 1 else np.stack([_arr(e.decision_function(X)).reshape(-1) for e in self.estimators_], axis=1)


class OneVsOneClassifier(MetaEstimatorMixin, ClassifierMixin, BaseEstimator):
    def __init__(self, estimator, *, n_jobs=None): self.estimator, self.n_jobs = estimator, n_jobs
    @property
    def n_classes_(self): return len(self.classes_)

    def _pairs(self, X, codes):
        for a, b in combinations(range(len(self.classes_)), 2): k = [i for i, c in enumerate(codes) if c in (a, b)]; yield rows(X, k), [int(codes[i] == b) for i in k]

    def fit(self, X, y, **fit_params):
        self.classes_, codes = classes_of(y)
        if len(self.classes_) == 1: raise ValueError('OneVsOneClassifier can not be fit when only one class is present.')
        self.estimators_ = _parallel(lambda A, t: _fit_binary(self.estimator, A, t, fit_params), list(self._pairs(X, codes.tolist())), self.n_jobs); self.pairwise_indices_ = None; self._width(); return self

    _width = OneVsRestClassifier._width

    def partial_fit(self, X, y, classes=None, **kw):
        first = not hasattr(self, 'estimators_')
        if first:
            if classes is None: raise ValueError('classes must be passed on the first call to partial_fit.')
            self.classes_, _ = classes_of(classes); k = len(self.classes_); self.estimators_ = [clone(self.estimator) for _ in range(k * (k - 1) // 2)]; self.pairwise_indices_ = None
        c = self.classes_.tolist(); y = labels(y)
        if set(y) - set(c): raise ValueError('Mini-batch contains {} while it must be subset of {}'.format(sorted(set(y)), c))
        for e, (A, t) in zip(self.estimators_, self._pairs(X, [c.index(v) for v in y])):
            if t: _partial(e, A, t, not hasattr(e, 'coef_') and not hasattr(e, 'classes_'), kw)
        self._width(); return self

    def decision_function(self, X):
        """Votes, with the summed confidences squeezed into ±1/3 to settle ties"""
        fitted(self, 'estimators_'); n, k = _num_samples(X), len(self.classes_); votes, sure = np.zeros((n, k)), np.zeros((n, k))
        for e, (a, b) in zip(self.estimators_, combinations(range(k), 2)):
            p, s = _arr(e.predict(X)), _binary_score(e, X); sure[:, a] = sure[:, a] - s; sure[:, b] = sure[:, b] + s; votes[:, a] = votes[:, a] + (p == 0); votes[:, b] = votes[:, b] + (p == 1)
        Y = votes + sure / (3 * (np.abs(sure) + 1)); return Y[:, 1] if k == 2 else Y

    def predict(self, X): Y = self.decision_function(X); return self.classes_[(Y > _cut(self.estimators_[0])).astype('int64') if len(self.classes_) == 2 else Y.argmax(axis=1)]


class OutputCodeClassifier(MetaEstimatorMixin, ClassifierMixin, BaseEstimator):
    def __init__(self, estimator, *, code_size=1.5, random_state=None, n_jobs=None): self.estimator, self.code_size, self.random_state, self.n_jobs = estimator, code_size, random_state, n_jobs

    def fit(self, X, y, **fit_params):
        self.classes_, codes = classes_of(y); k = len(self.classes_); low = -1.0 if hasattr(self.estimator, 'decision_function') else 0.0
        self.code_book_ = np.where(rng(self.random_state).uniform(size=(k, int(k * self.code_size))) > 0.5, 1.0, low); Y = self.code_book_[codes].astype('int64').T.tolist()
        self.estimators_ = _parallel(lambda t: _fit_binary(self.estimator, X, t, fit_params), [(t,) for t in Y], self.n_jobs); self._width(); return self

    _width = OneVsRestClassifier._width

    def predict(self, X):
        from vectorphile.ml.pairwise import euclidean_distances
        fitted(self, 'estimators_'); return self.classes_[euclidean_distances(np.stack([_binary_score(e, X) for e in self.estimators_], axis=1), self.code_book_).argmin(axis=1)]
