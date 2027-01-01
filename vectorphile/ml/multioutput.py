"""Several targets at once: one estimator per target, or a chain in which each sees the targets before it."""
from vectorphile.ml._arr import BaseEstimator, ClassifierMixin, MetaEstimatorMixin, RegressorMixin, fitted, labels, np, rng, table
from vectorphile.ml._base import _available_if, clone
from vectorphile.ml.model_selection import _parallel, cross_val_predict


def _targets(Y):
    Y = labels(Y)
    if not isinstance(Y[0], (list, tuple)): raise ValueError('y must have at least two dimensions for multi-output regression but has only one.')
    return [list(c) for c in zip(*Y)]


def _list(v): return v.tolist() if hasattr(v, 'tolist') else list(v)


class _MultiOutput(MetaEstimatorMixin, BaseEstimator):
    def __init__(self, estimator, *, n_jobs=None): self.estimator, self.n_jobs = estimator, n_jobs

    def fit(self, X, y, sample_weight=None, **fit_params):
        if sample_weight is not None: fit_params['sample_weight'] = sample_weight
        self.estimators_ = _parallel(lambda t: clone(self.estimator).fit(X, t, **fit_params), [(t,) for t in _targets(y)], self.n_jobs)
        if hasattr(self.estimators_[0], 'n_features_in_'): self.n_features_in_ = self.estimators_[0].n_features_in_
        return self

    def partial_fit(self, X, y, classes=None, sample_weight=None, **kw):
        T = _targets(y); first = not hasattr(self, 'estimators_')
        if first: self.estimators_ = [clone(self.estimator) for _ in T]
        if sample_weight is not None: kw['sample_weight'] = sample_weight
        for j, (e, t) in enumerate(zip(self.estimators_, T)): e.partial_fit(X, t, **({'classes': _list(classes[j])} if classes is not None else {}), **kw)
        return self

    def predict(self, X): fitted(self, 'estimators_'); return np.asarray([list(r) for r in zip(*(_list(e.predict(X)) for e in self.estimators_))])


class MultiOutputRegressor(RegressorMixin, _MultiOutput): pass


class MultiOutputClassifier(ClassifierMixin, _MultiOutput):
    def fit(self, X, Y, sample_weight=None, **fit_params): super().fit(X, Y, sample_weight, **fit_params); self.classes_ = [e.classes_ for e in self.estimators_]; return self
    def predict_proba(self, X): fitted(self, 'estimators_'); return [e.predict_proba(X) for e in self.estimators_]

    def score(self, X, y):
        """The share of rows in which every target is right"""
        fitted(self, 'estimators_'); P = self.predict(X).tolist(); Y = labels(y)
        if not isinstance(Y[0], (list, tuple)): raise ValueError('y must have at least two dimensions for multi target classification but has only one')
        if len(Y[0]) != len(self.estimators_): raise ValueError(f'The number of outputs of Y for fit {len(self.estimators_)} and score {len(Y[0])} should be same')
        return sum(list(a) == list(b) for a, b in zip(Y, P)) / len(Y)


class _Chain(MetaEstimatorMixin, BaseEstimator):
    def fit(self, X, Y, **fit_params):
        X = table(X); Y = np.array(Y, dtype='float64'); k = Y.shape[1]; rs = rng(self.random_state); o = self.order
        o = list(range(k)) if o is None else rs.permutation(k).tolist() if isinstance(o, str) else [int(i) for i in o]
        if sorted(o) != list(range(k)): raise ValueError('invalid order')
        self.order_ = np.asarray(o); self.n_features_in_ = X.shape[1]; self.estimators_ = []; how = self._method(); A = X
        for i, j in enumerate(o):
            t = Y[:, j].tolist(); t = [int(v) for v in t] if self._int else t; self.estimators_.append(clone(self.estimator).fit(A, t, **fit_params))
            if i < k - 1:
                seen = Y[:, j] if self.cv is None else self._one(np.asarray(_list(cross_val_predict(self.estimator, A, t, cv=self.cv, method=how))))
                A = np.concatenate([A, seen.reshape(-1, 1)], axis=1)
        return self

    _int = False
    def _method(self): return 'predict'
    @staticmethod
    def _one(v): return v if v.ndim == 1 else v[:, 1]

    def _run(self, X, method):
        fitted(self, 'estimators_'); X = table(X); out = np.zeros((X.shape[0], len(self.estimators_))); how = self._method(); A = X
        for e, j in zip(self.estimators_, self.order_.tolist()):
            p = self._one(np.asarray(_list(getattr(e, method)(A)), dtype='float64')); out[:, j] = p
            f = p if how == method else self._one(np.asarray(_list(getattr(e, how)(A)), dtype='float64')); A = np.concatenate([A, f.reshape(-1, 1)], axis=1)
        return out

    def predict(self, X): return self._run(X, 'predict')


class RegressorChain(RegressorMixin, _Chain):
    def __init__(self, estimator, *, order=None, cv=None, random_state=None, verbose=False): self.estimator, self.order, self.cv, self.random_state, self.verbose = estimator, order, cv, random_state, verbose


class ClassifierChain(ClassifierMixin, _Chain):
    _int = True
    def __init__(self, estimator, *, order=None, cv=None, chain_method='predict', random_state=None, verbose=False):
        self.estimator, self.order, self.cv, self.chain_method, self.random_state, self.verbose = estimator, order, cv, chain_method, random_state, verbose

    def _method(self):
        for m in [self.chain_method] if isinstance(self.chain_method, str) else self.chain_method:
            if hasattr(self.estimator, m): return m
        raise AttributeError(f'{type(self.estimator).__name__} has none of the following attributes: {self.chain_method}.')

    def fit(self, X, Y, **fit_params): super().fit(X, Y, **fit_params); self.chain_method_ = self._method(); self.classes_ = [e.classes_ for e in self.estimators_]; return self
    def predict_proba(self, X): return self._run(X, 'predict_proba')
    def predict_log_proba(self, X): return np.log(self.predict_proba(X))
    @_available_if(lambda self: hasattr(self.estimator, 'decision_function'))
    def decision_function(self, X): return self._run(X, 'decision_function')
    def score(self, X, y, sample_weight=None): P = self.predict(X).tolist(); w = [1.0] * len(P) if sample_weight is None else _list(sample_weight); return sum(u for a, b, u in zip(labels(y), P, w) if list(a) == list(b)) / sum(w)
