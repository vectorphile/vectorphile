"""Naive Bayes with scikit-learn's semantics: GaussianNB, MultinomialNB, ComplementNB, BernoulliNB and CategoricalNB.

Priors, sample weights, partial_fit, var_smoothing relative to the largest feature variance, alpha with force_alpha,
fit_prior / class_prior, binarize, ComplementNB's norm. Count models accept vectorphile CSR (text features) and run
their products natively (class counts X^T Y and log-likelihoods X W^T without densifying).
"""
import array as _array
import math

from vectorphile._core import _vp_kern as _K
from vectorphile._core import _vp_prep as _P
from vectorphile.ml import _dense as D
from vectorphile.ml._base import BaseEstimator
from vectorphile.ml._sparse import CSR, issparse
from vectorphile.ml.tree import Matrix


def _list(v):
    return list(v.tolist() if hasattr(v, 'tolist') else v)


def _classes(y):
    try:
        return sorted(set(y))
    except TypeError:
        return sorted(set(y), key=str)


def _logsumexp(r):
    m = max(r)
    if m == -math.inf:
        return m
    return m + math.log(sum(math.exp(v - m) for v in r))


class _BaseNB(BaseEstimator):
    _estimator_type = 'classifier'

    def _jll(self, X):
        raise NotImplementedError

    def predict_joint_log_proba(self, X):
        return self._jll(X)

    def predict(self, X):
        K = len(self.classes_)
        return [self.classes_[max(range(K), key=r.__getitem__)] for r in self._jll(X)]

    def predict_log_proba(self, X):
        out = []
        for r in self._jll(X):
            z = _logsumexp(r)
            out.append([v - z for v in r])
        return out

    def predict_proba(self, X):
        return [[math.exp(v) for v in r] for r in self.predict_log_proba(X)]

    def score(self, X, y, sample_weight=None):
        p = self.predict(X); y = _list(y)
        w = _list(sample_weight) if sample_weight is not None else [1.0] * len(y)
        return sum(wi for a, b, wi in zip(p, y, w) if a == b) / (sum(w) or 1.0)

    def _labels(self, y, classes, partial):
        y = _list(y)
        if partial and hasattr(self, 'classes_'):
            if classes is not None and list(classes) != list(self.classes_):
                raise ValueError(f'`classes={list(classes)!r}` is not the same as on last call to partial_fit, was: {self.classes_!r}')
            return y
        if partial and classes is None:
            raise ValueError('classes must be passed on the first call to partial_fit.')
        self.classes_ = list(classes) if classes is not None else _classes(y)
        return y

    def _onehot(self, y, sw):
        """Y (n x K) weighted one-hot of the labels"""
        K = len(self.classes_)
        idx = {c: i for i, c in enumerate(self.classes_)}
        Y = _array.array('d', bytes(8 * len(y) * K))
        for i, v in enumerate(y):
            k = idx.get(v)
            if k is None:
                raise ValueError(f'The target label(s) {[v]} in y do not exist in the initial classes {self.classes_}')
            Y[i * K + k] = sw[i] if sw is not None else 1.0
        return Y


# ---------------------------------------------------------------- Gaussian
class GaussianNB(_BaseNB):
    def __init__(self, *, priors=None, var_smoothing=1e-9):
        self.priors = priors
        self.var_smoothing = var_smoothing

    def fit(self, X, y, sample_weight=None):
        for a in ('classes_', 'theta_', 'var_', 'class_count_'):
            self.__dict__.pop(a, None)
        return self._partial(X, y, None, sample_weight, refit=True)

    def partial_fit(self, X, y, classes=None, sample_weight=None):
        return self._partial(X, y, classes, sample_weight, refit=False)

    def _partial(self, X, y, classes, sample_weight, refit):
        M = Matrix(X).copy()
        n, p = M.n, M.p
        first = not hasattr(self, 'theta_')
        y = self._labels(y, classes, partial=not refit)
        K = len(self.classes_)
        sw = _list(sample_weight) if sample_weight is not None else None
        _, _, var_all, _, _ = self._stats(M, list(range(n)), None)
        eps = self.var_smoothing * max(var_all) if var_all else 0.0
        if first:
            self.n_features_in_ = p
            self.theta_ = [[0.0] * p for _ in range(K)]
            self.var_ = [[0.0] * p for _ in range(K)]
            self.class_count_ = [0.0] * K
            self.epsilon_ = eps
        else:
            if p != self.n_features_in_:
                raise ValueError(f'Number of features {p} does not match previous data {self.n_features_in_}.')
            self.var_ = [[v - self.epsilon_ for v in r] for r in self.var_]
            self.epsilon_ = eps if refit else max(self.epsilon_, eps)
        idx = {c: i for i, c in enumerate(self.classes_)}
        groups = [[] for _ in range(K)]
        for i, v in enumerate(y):
            if v not in idx:
                raise ValueError(f'The target label(s) {[v]} in y do not exist in the initial classes {self.classes_}')
            groups[idx[v]].append(i)
        for k, rows in enumerate(groups):
            if not rows:
                continue
            nk, mu, var, _, _ = self._stats(M, rows, sw)
            n0 = self.class_count_[k]
            if n0 == 0:
                self.theta_[k], self.var_[k] = list(mu), list(var)
            else:
                tot = n0 + nk
                m0, v0 = self.theta_[k], self.var_[k]
                newm = [(n0 * a + nk * b) / tot for a, b in zip(m0, mu)]
                ssd = [n0 * va + nk * vb + (nk * n0 / tot) * (a - b) ** 2 for va, vb, a, b in zip(v0, var, m0, mu)]
                self.theta_[k], self.var_[k] = newm, [s / tot for s in ssd]
            self.class_count_[k] += nk
        self.var_ = [[v + self.epsilon_ for v in r] for r in self.var_]
        if self.priors is not None:
            pr = list(self.priors)
            if len(pr) != K:
                raise ValueError('Number of priors must match number of classes.')
            if abs(sum(pr) - 1.0) > 1e-8:
                raise ValueError('The sum of the priors should be 1.')
            if any(v < 0 for v in pr):
                raise ValueError('Priors must be non-negative.')
            self.class_prior_ = pr
        else:
            tot = sum(self.class_count_)
            self.class_prior_ = [c / tot for c in self.class_count_]
        return self

    @staticmethod
    def _stats(M, rows, sw):
        S = M.take(rows) if len(rows) != M.n else M
        if sw is None:
            st = _array.array('d'); st.frombytes(_P.colstats(S.flat(), S.n, S.p))
            p = S.p
            return float(S.n), list(st[p:2 * p]), list(st[2 * p:3 * p]), None, None
        w = [sw[i] for i in rows]; tw = sum(w)
        f = S.flat(); p = S.p
        mu = [0.0] * p
        for i in range(S.n):
            for j in range(p):
                mu[j] += w[i] * f[i * p + j]
        mu = [m / tw for m in mu]
        var = [0.0] * p
        for i in range(S.n):
            for j in range(p):
                var[j] += w[i] * (f[i * p + j] - mu[j]) ** 2
        return tw, mu, [v / tw for v in var], None, None

    def _jll(self, X):
        M = Matrix(X)
        n, p = M.n, M.p
        if p != self.n_features_in_:
            raise ValueError(f'X has {p} features, but GaussianNB is expecting {self.n_features_in_} features as input.')
        ones = _array.array('d', [1.0] * p)
        cols = []
        for k in range(len(self.classes_)):
            sd = _array.array('d', (math.sqrt(v) for v in self.var_[k]))
            Z = _P.affine(M.flat(), n, p, _array.array('d', self.theta_[k]), sd, 0)
            Z2 = _K.ewise(Z, Z, n * p, 1, 1.0)
            ss = D.d(_K.matvec(Z2, n, p, ones))
            c = (math.log(self.class_prior_[k]) if self.class_prior_[k] > 0 else -math.inf) - 0.5 * sum(math.log(2 * math.pi * v) for v in self.var_[k])
            cols.append([c - 0.5 * s for s in ss])
        return [list(r) for r in zip(*cols)]


# ---------------------------------------------------------------- discrete models
def _input(X):
    if isinstance(X, CSR):
        return X, True
    if issparse(X):
        return CSR.from_scipy(X), True
    return Matrix(X), False


def _min_value(X, sparse):
    if sparse:
        return min(X.data) if len(X.data) else 0.0
    f = X.flat()
    return min(f) if len(f) else 0.0


class _BaseDiscreteNB(_BaseNB):
    def _check_alpha(self):
        a = self.alpha
        alphas = list(a) if isinstance(a, (list, tuple)) else None
        if alphas is not None:
            if len(alphas) != self.n_features_in_:
                raise ValueError(f'When alpha is an array, it should contains `n_features`. Got {len(alphas)} elements instead of {self.n_features_in_}.')
            if any(v < 0 for v in alphas):
                raise ValueError('All values in alpha must be greater than 0.')
            lo = 1e-10
            return [max(v, lo) if not self.force_alpha else v for v in alphas]
        if a < 0:
            raise ValueError('alpha must be non-negative')
        if a < 1e-10 and not self.force_alpha:
            import warnings
            warnings.warn(f'alpha too small will result in numeric errors, setting alpha = {1e-10:.1e}. Use `force_alpha=True` to keep alpha unchanged.', UserWarning)
            return 1e-10
        return a

    def _prep(self, X):
        return X

    def _counts(self, X, sparse, Y, K):
        """feature counts (K x p) = Y^T X and class counts"""
        n, p = X.shape
        if sparse:
            FT = X.tdot(Y, K)                          # p x K
            F = D.T(FT, p, K)
        else:
            F = D.gemm(Y, K, n, X.flat(), p, ta=True)
        cc = [sum(Y[i * K + k] for i in range(n)) for k in range(K)]
        return F, cc

    def fit(self, X, y, sample_weight=None):
        for a in ('classes_', 'feature_count_', 'class_count_'):
            self.__dict__.pop(a, None)
        return self._partial(X, y, None, sample_weight, refit=True)

    def partial_fit(self, X, y, classes=None, sample_weight=None):
        return self._partial(X, y, classes, sample_weight, refit=False)

    def _partial(self, X, y, classes, sample_weight, refit):
        X, sparse = _input(X)
        X = self._prep_fit(X, sparse)
        n, p = X.shape
        y = self._labels(y, classes, partial=not refit)
        K = len(self.classes_)
        if not hasattr(self, 'feature_count_'):
            self.n_features_in_ = p
            self.feature_count_ = [[0.0] * p for _ in range(K)]
            self.class_count_ = [0.0] * K
        elif p != self.n_features_in_:
            raise ValueError(f'Number of features {p} does not match previous data {self.n_features_in_}.')
        sw = _list(sample_weight) if sample_weight is not None else None
        Y = self._onehot(y, sw)
        F, cc = self._counts(X, sparse, Y, K)
        for k in range(K):
            row = self.feature_count_[k]
            for j in range(p):
                row[j] += F[k * p + j]
            self.class_count_[k] += cc[k]
        self._update_feature_log_prob(self._check_alpha())
        self._update_class_log_prior()
        return self

    def _prep_fit(self, X, sparse):
        if _min_value(X, sparse) < 0:
            raise ValueError(f'Negative values in data passed to {type(self).__name__} (input X).')
        return X

    def _update_class_log_prior(self):
        K = len(self.classes_)
        if self.class_prior is not None:
            if len(self.class_prior) != K:
                raise ValueError('Number of priors must match number of classes.')
            self.class_log_prior_ = [math.log(v) for v in self.class_prior]
        elif self.fit_prior:
            tot = sum(self.class_count_)
            self.class_log_prior_ = [(math.log(c) if c > 0 else -math.inf) - math.log(tot) for c in self.class_count_]
        else:
            self.class_log_prior_ = [-math.log(K)] * K

    def _linear_jll(self, X, sparse, W, bias):
        """X W^T + bias (W is K x p, flat)"""
        n, p = X.shape
        K = len(self.classes_)
        if sparse:
            Z = X.dot(D.T(W, K, p), K)
        else:
            Z = D.gemm(X.flat(), n, p, W, K, tb=True)
        return [[Z[i * K + k] + bias[k] for k in range(K)] for i in range(n)]

    def _check_X(self, X):
        X, sparse = _input(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f'X has {X.shape[1]} features, but {type(self).__name__} is expecting {self.n_features_in_} features as input.')
        return X, sparse


class MultinomialNB(_BaseDiscreteNB):
    def __init__(self, *, alpha=1.0, force_alpha=True, fit_prior=True, class_prior=None):
        self.alpha = alpha
        self.force_alpha = force_alpha
        self.fit_prior = fit_prior
        self.class_prior = class_prior

    def _update_feature_log_prob(self, alpha):
        al = alpha if isinstance(alpha, list) else [alpha] * self.n_features_in_
        out = []
        for row in self.feature_count_:
            sm = [v + a for v, a in zip(row, al)]
            tot = sum(sm)
            out.append([math.log(v) - math.log(tot) if v > 0 else -math.inf for v in sm])
        self.feature_log_prob_ = out

    def _jll(self, X):
        X, sparse = self._check_X(X)
        W = _array.array('d', (v if v > -math.inf else -1e300 for r in self.feature_log_prob_ for v in r))
        return self._linear_jll(X, sparse, W, self.class_log_prior_)


class ComplementNB(_BaseDiscreteNB):
    def __init__(self, *, alpha=1.0, force_alpha=True, fit_prior=True, class_prior=None, norm=False):
        self.alpha = alpha
        self.force_alpha = force_alpha
        self.fit_prior = fit_prior
        self.class_prior = class_prior
        self.norm = norm

    def _update_feature_log_prob(self, alpha):
        p = self.n_features_in_
        al = alpha if isinstance(alpha, list) else [alpha] * p
        self.feature_all_ = [sum(r[j] for r in self.feature_count_) for j in range(p)]
        out = []
        for row in self.feature_count_:
            comp = [fa - v + a for fa, v, a in zip(self.feature_all_, row, al)]
            tot = sum(comp)
            lg = [math.log(v / tot) for v in comp]
            if self.norm:
                s = sum(lg)
                out.append([v / s for v in lg])
            else:
                out.append([-v for v in lg])
        self.feature_log_prob_ = out

    def _jll(self, X):
        X, sparse = self._check_X(X)
        W = _array.array('d', (v for r in self.feature_log_prob_ for v in r))
        K = len(self.classes_)
        bias = [0.0] * K
        if K == 1:
            bias = list(self.class_log_prior_)
        return self._linear_jll(X, sparse, W, bias)


class BernoulliNB(_BaseDiscreteNB):
    def __init__(self, *, alpha=1.0, force_alpha=True, binarize=0.0, fit_prior=True, class_prior=None):
        self.alpha = alpha
        self.force_alpha = force_alpha
        self.binarize = binarize
        self.fit_prior = fit_prior
        self.class_prior = class_prior

    def _bin(self, X, sparse):
        if self.binarize is None:
            return X
        t = self.binarize
        if sparse:
            X = X.copy()
            for i, v in enumerate(X.data):
                X.data[i] = 1.0 if v > t else 0.0
            return X
        f = X.flat()
        out = Matrix.__new__(Matrix); out.buf, out.n, out.p = _array.array('d', (1.0 if v > t else 0.0 for v in f)), X.n, X.p
        return out

    def _prep_fit(self, X, sparse):
        return self._bin(X, sparse)

    def _update_feature_log_prob(self, alpha):
        al = alpha if isinstance(alpha, list) else [alpha] * self.n_features_in_
        out = []
        for row, cc in zip(self.feature_count_, self.class_count_):
            out.append([math.log(v + a) - math.log(cc + 2 * a) for v, a in zip(row, al)])
        self.feature_log_prob_ = out

    def _jll(self, X):
        X, sparse = self._check_X(X)
        X = self._bin(X, sparse)
        K = len(self.classes_); p = self.n_features_in_
        neg = [[math.log1p(-math.exp(v)) if v < 0 else -1e300 for v in r] for r in self.feature_log_prob_]
        W = _array.array('d', (a - b for ra, rb in zip(self.feature_log_prob_, neg) for a, b in zip(ra, rb)))
        bias = [self.class_log_prior_[k] + sum(neg[k]) for k in range(K)]
        return self._linear_jll(X, sparse, W, bias)


class CategoricalNB(_BaseNB):
    def __init__(self, *, alpha=1.0, force_alpha=True, fit_prior=True, class_prior=None, min_categories=None):
        self.alpha = alpha
        self.force_alpha = force_alpha
        self.fit_prior = fit_prior
        self.class_prior = class_prior
        self.min_categories = min_categories

    def fit(self, X, y, sample_weight=None):
        rows = Matrix(X).tolist()
        y = self._labels(y, None, partial=False)
        K = len(self.classes_); p = len(rows[0]) if rows else 0
        sw = _list(sample_weight) if sample_weight is not None else [1.0] * len(y)
        ncat = [int(max(r[j] for r in rows)) + 1 for j in range(p)]
        if self.min_categories is not None:
            mc = self.min_categories if isinstance(self.min_categories, (list, tuple)) else [self.min_categories] * p
            ncat = [max(a, int(b)) for a, b in zip(ncat, mc)]
        self.n_categories_ = ncat
        cnt = [[[0.0] * ncat[j] for _ in range(K)] for j in range(p)]
        self.class_count_ = [0.0] * K
        self._add(rows, y, sw, cnt)
        self.n_features_in_ = p
        return self._finish()

    def partial_fit(self, X, y, classes=None, sample_weight=None):
        """Takes one more batch into account; the first call needs all the classes"""
        first = not hasattr(self, 'classes_')
        y = self._labels(y, classes, partial=True)
        rows = Matrix(X).tolist()
        p = len(rows[0]); K = len(self.classes_)
        if first:
            self.n_features_in_ = p; self.n_categories_ = [0] * p; self.class_count_ = [0.0] * K; self.category_count_ = [[[] for _ in range(K)] for _ in range(p)]
        least = self.min_categories if isinstance(self.min_categories, (list, tuple)) else [self.min_categories or 0] * p
        for j in range(p):                                   # a batch can bring categories not seen before
            n = self.n_categories_[j] = max(self.n_categories_[j], int(max(r[j] for r in rows)) + 1, int(least[j]))
            for c in self.category_count_[j]: c += [0.0] * (n - len(c))
        self._add(rows, y, _list(sample_weight) if sample_weight is not None else [1.0] * len(y), self.category_count_)
        return self._finish()

    def _add(self, rows, y, sw, cnt):
        idx = {c: i for i, c in enumerate(self.classes_)}; p = len(cnt)
        for r, v, w in zip(rows, y, sw):
            k = idx[v]
            self.class_count_[k] += w
            for j in range(p):
                cnt[j][k][int(r[j])] += w
        self.category_count_ = cnt

    def _finish(self):
        cnt, ncat, p, K, a = self.category_count_, self.n_categories_, self.n_features_in_, len(self.classes_), self.alpha
        self.feature_log_prob_ = [[[math.log(c + a) - math.log(sum(row) + a * ncat[j]) for c in row] for row in cnt[j]] for j in range(p)]
        if self.class_prior is not None:
            self.class_log_prior_ = [math.log(v) for v in self.class_prior]
        elif self.fit_prior:
            tot = sum(self.class_count_)
            self.class_log_prior_ = [math.log(c / tot) if c > 0 else -math.inf for c in self.class_count_]
        else:
            self.class_log_prior_ = [-math.log(K)] * K
        return self

    def _jll(self, X):
        rows = Matrix(X).tolist()
        K = len(self.classes_)
        out = []
        for r in rows:
            s = list(self.class_log_prior_)
            for j, v in enumerate(r):
                c = int(v)
                if not 0 <= c < self.n_categories_[j]:
                    raise IndexError(f'index {c} is out of bounds for feature {j} with {self.n_categories_[j]} categories')
                for k in range(K):
                    s[k] += self.feature_log_prob_[j][k][c]
            out.append(s)
        return out


__all__ = ['GaussianNB', 'MultinomialNB', 'ComplementNB', 'BernoulliNB', 'CategoricalNB']
