"""Baselines that ignore the inputs."""
from vectorphile.ml._arr import BaseEstimator, ClassifierMixin, RegressorMixin, column, fitted, labels, np, rng
from vectorphile.ml.metrics_extra import weighted_percentile
from vectorphile.ml.model_selection import _num_samples


def _columns(y):
    """(the columns of y, whether y had one)"""
    y = labels(y)
    return ([y], True) if not isinstance(y[0], (list, tuple)) else ([list(c) for c in zip(*y)], False)


def _rows(X, like): return np.zeros((len(like), 1)) if X is None else X


class DummyClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, *, strategy='prior', random_state=None, constant=None): self.strategy, self.random_state, self.constant = strategy, random_state, constant

    def fit(self, X, y, sample_weight=None):
        if self.strategy not in ('most_frequent', 'prior', 'stratified', 'uniform', 'constant'): raise ValueError(f'Unknown strategy: {self.strategy!r}')
        Y, one = _columns(y); w = [1.0] * len(Y[0]) if sample_weight is None else column(sample_weight, len(Y[0]), 'sample_weight').tolist(); self._c, self._p = [], []
        for c in Y:
            names = sorted(set(c)); t = dict.fromkeys(names, 0.0)
            for v, u in zip(c, w): t[v] += u
            self._c.append(np.asarray(names)); self._p.append(np.asarray([t[v] / sum(w) for v in names]))
        self.n_outputs_ = len(Y); self._one = one or len(Y) == 1
        if self.strategy == 'constant':
            if self.constant is None: raise ValueError('Constant target value has to be specified when the constant strategy is used.')
            self._k = [self.constant] if self._one and not isinstance(self.constant, (list, tuple)) else labels(self.constant)
            for v, c in zip(self._k, self._c):
                if v not in c.tolist(): raise ValueError(f'The constant target value must be present in the training data. You provided constant={self.constant}. Possible values are: {c.tolist()}.')
        n = [len(c) for c in self._c]; self.classes_, self.n_classes_, self.class_prior_ = (self._c[0], n[0], self._p[0]) if self._one else (self._c, n, self._p); return self

    def _proba(self, n):
        rs = rng(self.random_state); out = []
        for k, (c, p) in enumerate(zip(self._c, self._p)):
            if self.strategy == 'prior': P = np.ones((n, 1)) * p
            elif self.strategy == 'uniform': P = np.ones((n, len(c))) / len(c)
            elif self.strategy == 'stratified': P = np.asarray(rs.multinomial(1, p, size=n), dtype='float64')
            else: P = np.zeros((n, len(c))); P[:, int(p.argmax()) if self.strategy == 'most_frequent' else c.tolist().index(self._k[k])] = 1.0
            out.append(P)
        return out

    def predict_proba(self, X): fitted(self, 'classes_'); P = self._proba(_num_samples(X)); return P[0] if self._one else P
    def predict_log_proba(self, X):
        P = self.predict_proba(X)
        with np.errstate(divide='ignore'): return np.log(P) if self._one else [np.log(p) for p in P]

    def predict(self, X):
        fitted(self, 'classes_'); n = _num_samples(X); rs = rng(self.random_state)
        if self.strategy == 'uniform': Y = [c[rs.randint(len(c), size=n)] for c in self._c]
        elif self.strategy == 'constant': Y = [np.asarray([v] * n) for v in self._k]
        else: Y = [c[P.argmax(axis=1)] for c, P in zip(self._c, self._proba(n))]
        return Y[0] if self._one else np.stack(Y, axis=1)

    def score(self, X, y, sample_weight=None): return super().score(_rows(X, y), y, sample_weight)


class DummyRegressor(RegressorMixin, BaseEstimator):
    def __init__(self, *, strategy='mean', constant=None, quantile=None): self.strategy, self.constant, self.quantile = strategy, constant, quantile

    def fit(self, X, y, sample_weight=None):
        Y, one = _columns(y); w = None if sample_weight is None else column(sample_weight, len(Y[0]), 'sample_weight').tolist(); s = self.strategy
        if s == 'mean': v = [sum(a * b for a, b in zip(c, w)) / sum(w) if w else sum(c) / len(c) for c in Y]
        elif s in ('median', 'quantile'):
            if s == 'quantile' and self.quantile is None: raise ValueError('When using `strategy="quantile", you have to specify the desired quantile in the range [0, 1].')
            q = 50.0 if s == 'median' else self.quantile * 100.0
            v = [float(np.percentile(np.asarray(c, dtype='float64'), q)) if w is None else weighted_percentile(c, w, q, average=False) for c in Y]
        elif s == 'constant':
            if self.constant is None: raise TypeError('Constant target value has to be specified when the constant strategy is used.')
            v = [self.constant] if not hasattr(self.constant, '__len__') else labels(self.constant)
            if len(v) != len(Y): raise ValueError(f'Constant target value should have shape ({len(Y)}, 1).')
        else: raise ValueError(f'Unknown strategy: {s!r}')
        self.n_outputs_ = len(Y); self._one = one or len(Y) == 1; self.constant_ = np.asarray([v]); return self

    def predict(self, X, return_std=False):
        fitted(self, 'constant_'); n = _num_samples(X); y = np.ones((n, 1)) * self.constant_; y = y.reshape(-1) if self._one else y; return (y, np.zeros(y.shape)) if return_std else y

    def score(self, X, y, sample_weight=None): return super().score(_rows(X, y), y, sample_weight)
