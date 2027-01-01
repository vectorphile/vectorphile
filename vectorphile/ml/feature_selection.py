"""Choosing features: by variance, by a test against the target, by mutual information, by what a model found important, and by
eliminating them one after the other (RFE, RFECV). Every selector has get_support, transform and inverse_transform."""
import copy
import warnings

import vectorphile.numpy as np
import vectorphile.scipy.special as special
from vectorphile.ml._arr import (MetaEstimatorMixin, NotFittedError, TransformerMixin, classes_of, column, fitted, labels, rng)
from vectorphile.ml._base import BaseEstimator, clone, is_classifier
from vectorphile.ml.extras import r_regression

__all__ = ['SelectorMixin', 'VarianceThreshold', 'SelectKBest', 'SelectPercentile', 'SelectFpr', 'SelectFdr', 'SelectFwe', 'GenericUnivariateSelect', 'SelectFromModel', 'RFE', 'RFECV', 'chi2', 'f_classif', 'f_oneway',
           'f_regression', 'mutual_info_classif', 'mutual_info_regression']


def _mat(X, nan=False):
    """X as an n by p array of float64; with nan, gaps are allowed"""
    if hasattr(X, 'toarray'): X = X.toarray()
    elif hasattr(X, 'to_numpy'): X = X.to_numpy()
    elif not hasattr(X, 'ndim'): X = [r.tolist() if hasattr(r, 'tolist') else list(r) for r in X]
    X = np.array(X.tolist() if hasattr(X, 'tolist') and not isinstance(X, np.ndarray) else X, dtype='float64')
    if X.ndim != 2: raise ValueError(f'Expected 2D array, got {X.ndim}D array instead.')
    if not nan and not bool(np.all(np.isfinite(X))): raise ValueError('Input X contains NaN or infinity.')
    return X


class SelectorMixin(TransformerMixin):
    """What every selector can do, given _get_support_mask()"""
    def _get_support_mask(self): raise NotImplementedError('A selector defines _get_support_mask.')

    def _seen(self, X):
        """Remembers the width and the column names of the data"""
        names = getattr(X, 'columns', None)
        if names is not None: self.feature_names_in_ = np.asarray([str(c) for c in names], dtype=object)
        elif hasattr(self, 'feature_names_in_'): del self.feature_names_in_

    def get_support(self, indices=False):
        mask = np.asarray(self._get_support_mask(), dtype=bool)
        return np.nonzero(mask)[0] if indices else mask

    def transform(self, X):
        mask = self.get_support(); keep = np.nonzero(mask)[0]; X = _mat(X, nan=True)
        if X.shape[1] != len(mask): raise ValueError(f'X has {X.shape[1]} features, but {type(self).__name__} is expecting {len(mask)} features as input.')
        if not len(keep):
            warnings.warn('No features were selected: either the data is too noisy or the selection test too strict.', UserWarning, stacklevel=2)
            return np.zeros((X.shape[0], 0))
        return X[:, keep]

    def inverse_transform(self, X):
        """The chosen columns back in their places, zeros in the others"""
        keep = self.get_support(indices=True); X = _mat(X, nan=True)
        if X.shape[1] != len(keep): raise ValueError('X has a different shape than during fitting.')
        out = np.zeros((X.shape[0], len(self.get_support()))); out[:, keep] = X
        return out

    def get_feature_names_out(self, input_features=None):
        mask = self.get_support(); names = input_features if input_features is not None else getattr(self, 'feature_names_in_', None)
        names = [f'x{i}' for i in range(len(mask))] if names is None else [str(v) for v in (names.tolist() if hasattr(names, 'tolist') else names)]
        if len(names) != len(mask): raise ValueError(f'input_features should have length equal to number of features ({len(mask)}), got {len(names)}')
        return np.asarray([n for n, m in zip(names, mask.tolist()) if m], dtype=object)


class VarianceThreshold(SelectorMixin, BaseEstimator):
    """Drops the features that vary no more than threshold; gaps are ignored"""
    def __init__(self, threshold=0.0): self.threshold = threshold

    def fit(self, X, y=None):
        self._seen(X); X = _mat(X, nan=True); self.n_features_in_ = X.shape[1]; v = np.nanvar(X, axis=0)
        if self.threshold == 0: v = np.fmin(v, np.nanmax(X, axis=0) - np.nanmin(X, axis=0))      # a constant column can have a tiny variance by rounding
        self.variances_ = v
        if not bool(np.any(v > self.threshold)): raise ValueError(f'No feature in X meets the variance threshold {self.threshold:.5f}' + (' (X contains only one sample)' if X.shape[0] == 1 else ''))
        return self

    def _get_support_mask(self): fitted(self, 'variances_'); return self.variances_ > self.threshold


# ---- tests against the target ----
def chi2(X, y):
    """Chi-squared statistic and p-value of every non-negative feature against the classes"""
    X = _mat(X)
    if bool(np.any(X < 0)): raise ValueError('Input X must be non-negative.')
    c, at = classes_of(y); Y = np.zeros((X.shape[0], len(c))); Y[np.arange(X.shape[0]), at] = 1.0
    seen = Y.T @ X; want = np.outer(Y.mean(axis=0), X.sum(axis=0))
    with np.errstate(divide='ignore', invalid='ignore'): s = ((seen - want) ** 2 / want).sum(axis=0)
    return s, special.chdtrc(len(c) - 1, s)


def f_oneway(*args):
    """One-way analysis of variance: do the groups share their mean?"""
    a = [np.asarray(v, dtype='float64') for v in args]; n = sum(v.shape[0] for v in a); k = len(a); sums = [v.sum(axis=0) for v in a]; total = sum(sums) ** 2 / n
    between = sum(s ** 2 / v.shape[0] for s, v in zip(sums, a)) - total; within = sum((v ** 2).sum(axis=0) for v in a) - total - between; msw = np.atleast_1d(within / (n - k))
    if bool(np.any(msw == 0)): warnings.warn(f'Features {np.nonzero(msw == 0)[0].tolist()} are constant.', UserWarning, stacklevel=2)
    with np.errstate(divide='ignore', invalid='ignore'): f = np.atleast_1d(between / (k - 1)) / msw
    return f, special.fdtrc(k - 1, n - k, f)


def f_classif(X, y):
    """The F test of every feature between the classes"""
    X = _mat(X); c, at = classes_of(y); return f_oneway(*[X[at == i] for i in range(len(c))])


def f_regression(X, y, *, center=True, force_finite=True):
    """The F test of a line through every feature alone"""
    X = _mat(X); y = column(y, X.shape[0]); r2 = np.asarray(r_regression(X, y, center=center, force_finite=force_finite)) ** 2; df = len(y) - (2 if center else 1)
    with np.errstate(divide='ignore', invalid='ignore'): f = r2 / (1 - r2) * df
    p = np.where(np.isinf(f), 0.0, special.fdtrc(1, df, np.where(np.isfinite(f), f, 1.0))); p = np.where(np.isnan(f), np.nan, p)
    if force_finite: gap = np.isnan(f); f = np.where(gap, 0.0, np.where(np.isinf(f), np.finfo('float64').max, f)); p = np.where(gap, 1.0, p)
    return f, p


# ---- mutual information by nearest neighbours (Kraskov et al. 2004; Ross 2014) ----
def _within(x, r):
    """How many of the sorted values x lie within r[i] of x[i], itself included"""
    n = len(x); lo = np.searchsorted(x, x - r, side='left'); hi = np.searchsorted(x, x + r, side='right')       # x - r rounds, so the ends are checked against the distance itself
    for _ in range(2):
        lo = np.where((lo > 0) & (x - x[np.maximum(lo - 1, 0)] <= r), lo - 1, lo); hi = np.where((hi < n) & (x[np.minimum(hi, n - 1)] - x <= r), hi + 1, hi)
        lo = np.where(x - x[np.minimum(lo, n - 1)] > r, lo + 1, lo); hi = np.where(x[np.maximum(hi - 1, 0)] - x > r, hi - 1, hi)
    return hi - lo


def _mi_mixed(c, d, k):
    """Between a number c and the class positions d"""
    n = len(c); radius = np.zeros(n); count = np.zeros(n); ks = np.ones(n)
    for v in range(int(d.max()) + 1):
        at = np.nonzero(d == v)[0]; m = len(at); count[at] = m
        if m < 2: continue
        q = min(k, m - 1); order = at[np.argsort(c[at], kind='stable')]; s = c[order]; best = np.full(m, np.inf)
        for j in range(q + 1):                                   # the q nearest and the value itself fill one window of q + 1 sorted values
            i = np.arange(j, m - q + j); best[i] = np.minimum(best[i], np.maximum(s[i] - s[i - j], s[i - j + q] - s[i]))
        radius[order] = np.nextafter(best, 0); ks[at] = q
    use = np.nonzero(count > 1)[0]; c, radius = c[use], radius[use]; order = np.argsort(c, kind='stable'); m_all = _within(c[order], radius[order])
    return max(0.0, float(special.digamma(float(len(use))) + special.digamma(ks[use]).mean() - special.digamma(count[use]).mean() - special.digamma(m_all.astype('float64')).mean()))


def _mi_numbers(x, y, k):
    """Between two numbers"""
    n = len(x); radius = np.zeros(n); step = max(1, 4_000_000 // n)
    for a in range(0, n, step):
        d = np.maximum(np.abs(x[a:a + step, None] - x[None]), np.abs(y[a:a + step, None] - y[None])); m = d.shape[0]; d[np.arange(m), np.arange(a, a + m)] = np.inf
        radius[a:a + m] = np.partition(d, k - 1, axis=1)[:, k - 1]
    radius = np.nextafter(radius, 0); out = float(special.digamma(float(n)) + special.digamma(float(k)))
    for v in (x, y): order = np.argsort(v, kind='stable'); out -= float(special.digamma(_within(v[order], radius[order]).astype('float64')).mean())
    return max(0.0, out)


def _mutual(X, y, discrete_features, by_class, k, random_state):
    sparse = hasattr(X, 'toarray'); X = _mat(X); n, p = X.shape
    if isinstance(discrete_features, str):
        if discrete_features != 'auto': raise ValueError('Invalid string value for discrete_features.')
        discrete_features = sparse
    if isinstance(discrete_features, bool): mask = np.full(p, discrete_features, dtype=bool)
    else:
        d = np.asarray(discrete_features); mask = d if str(d.dtype) == 'bool' else np.zeros(p, dtype=bool)
        if mask is not d: mask[d] = True
    num = np.nonzero(~mask)[0]; r = rng(random_state)
    if len(num):
        if sparse: raise ValueError("Sparse matrix `X` can't have continuous features.")
        Z = X[:, num]; sd = Z.std(axis=0); Z = Z / np.where(sd == 0, 1.0, sd)
        X[:, num] = Z + 1e-10 * np.maximum(1, np.abs(Z).mean(axis=0)) * r.standard_normal(size=(n, len(num)))            # a little noise breaks ties
    if by_class: y = classes_of(y)[1]
    else: y = column(y, n); sd = float(y.std()); y = y / (sd or 1.0); y = y + 1e-10 * max(1.0, float(np.abs(y).mean())) * r.standard_normal(size=n)
    out = []
    for j, disc in enumerate(mask.tolist()):
        x = X[:, j]
        if disc and by_class: from vectorphile.ml.metrics import mutual_info_score; out.append(float(mutual_info_score(x.tolist(), y.tolist())))
        elif disc: out.append(_mi_mixed(y, classes_of(x)[1], k))
        else: out.append(_mi_mixed(x, y, k) if by_class else _mi_numbers(x, y, k))
    return np.asarray(out)


def mutual_info_classif(X, y, *, discrete_features='auto', n_neighbors=3, copy=True, random_state=None, n_jobs=None):
    """What every feature tells about the class, in nats"""
    return _mutual(X, y, discrete_features, True, n_neighbors, random_state)


def mutual_info_regression(X, y, *, discrete_features='auto', n_neighbors=3, copy=True, random_state=None, n_jobs=None):
    """What every feature tells about a number, in nats"""
    return _mutual(X, y, discrete_features, False, n_neighbors, random_state)


# ---- selection by such a test ----
class _Filter(SelectorMixin, BaseEstimator):
    def _check(self, p): pass

    def fit(self, X, y=None):
        self._seen(X); sparse = X if hasattr(X, 'toarray') else None; A = _mat(X); self.n_features_in_ = A.shape[1]; self._check(A.shape[1]); A = A if sparse is None else sparse
        r = self.score_func(A) if y is None else self.score_func(A, y)
        s, p = r if isinstance(r, (tuple, list)) and len(r) == 2 and hasattr(r[0], '__len__') else (r, None)
        self.scores_ = np.asarray(s, dtype='float64'); self.pvalues_ = None if p is None else np.asarray(p, dtype='float64')
        return self

    def _clean(self): fitted(self, 'scores_'); return np.where(np.isnan(self.scores_), np.finfo('float64').min, self.scores_)
    def _p(self):
        fitted(self, 'scores_')
        if self.pvalues_ is None: raise ValueError(f'{type(self).__name__} needs a score function that returns p-values.')
        return self.pvalues_


class SelectPercentile(_Filter):
    """The best percentile of the features"""
    def __init__(self, score_func=f_classif, *, percentile=10): self.score_func = score_func; self.percentile = percentile

    def _get_support_mask(self):
        s = self._clean(); n = len(s)
        if self.percentile in (0, 100): return np.full(n, self.percentile == 100, dtype=bool)
        t = float(np.percentile(s, 100 - self.percentile)); mask = s > t; ties = np.nonzero(s == t)[0]
        if len(ties): mask[ties[:int(n * self.percentile / 100) - int(mask.sum())]] = True
        return mask


class SelectKBest(_Filter):
    """The k features with the highest scores"""
    def __init__(self, score_func=f_classif, *, k=10): self.score_func = score_func; self.k = k

    def _check(self, p):
        if self.k != 'all' and self.k > p: warnings.warn(f'k={self.k} is greater than n_features={p}. All the features will be returned.', stacklevel=3)

    def _get_support_mask(self):
        s = self._clean(); mask = np.full(len(s), self.k == 'all', dtype=bool)
        if self.k != 'all' and self.k > 0: mask[np.argsort(s, kind='stable')[-self.k:]] = True
        return mask


class SelectFpr(_Filter):
    """p-values below alpha: limits the false positives among the useless features"""
    def __init__(self, score_func=f_classif, *, alpha=5e-2): self.score_func = score_func; self.alpha = alpha
    def _get_support_mask(self): return self._p() < self.alpha


class SelectFdr(_Filter):
    """The Benjamini-Hochberg procedure: limits the share of false discoveries"""
    def __init__(self, score_func=f_classif, *, alpha=5e-2): self.score_func = score_func; self.alpha = alpha

    def _get_support_mask(self):
        p = self._p(); n = len(p); s = np.sort(p); ok = s[s <= self.alpha / n * np.arange(1, n + 1)]
        return p <= ok.max() if len(ok) else np.zeros(n, dtype=bool)


class SelectFwe(_Filter):
    """The Bonferroni correction: limits the chance of any false discovery"""
    def __init__(self, score_func=f_classif, *, alpha=5e-2): self.score_func = score_func; self.alpha = alpha
    def _get_support_mask(self): p = self._p(); return p < self.alpha / len(p)


class GenericUnivariateSelect(_Filter):
    """One of the five above, chosen by name"""
    _MODES = {'percentile': (SelectPercentile, 'percentile'), 'k_best': (SelectKBest, 'k'), 'fpr': (SelectFpr, 'alpha'), 'fdr': (SelectFdr, 'alpha'), 'fwe': (SelectFwe, 'alpha')}
    def __init__(self, score_func=f_classif, *, mode='percentile', param=1e-5): self.score_func = score_func; self.mode = mode; self.param = param

    def _one(self):
        if self.mode not in self._MODES: raise ValueError(f'mode must be one of {", ".join(self._MODES)}, not {self.mode!r}')
        kind, name = self._MODES[self.mode]; return kind(self.score_func, **{name: self.param})

    def _check(self, p): self._one()._check(p)
    def _get_support_mask(self): fitted(self, 'scores_'); s = self._one(); s.scores_, s.pvalues_ = self.scores_, self.pvalues_; return s._get_support_mask()


# ---- selection by a model ----
def _importances(est, getter, how, order=1):
    if callable(getter): v = getter(est)
    elif getter == 'auto':
        v = getattr(est, 'coef_', None); v = getattr(est, 'feature_importances_', None) if v is None else v
        if v is None: raise ValueError(f"when `importance_getter=='auto'`, the underlying estimator {type(est).__name__} should have `coef_` or `feature_importances_` attribute. Either pass a fitted estimator to feature selector or call fit before calling transform.")
    else:
        v = est
        for part in getter.split('.'): v = v[int(part)] if part.isdigit() else getattr(v, part)
    if hasattr(v, 'toarray'): v = v.toarray()
    v = np.asarray(v, dtype='float64')
    if how == 'square': return v ** 2 if v.ndim == 1 else (v ** 2).sum(axis=0)
    return np.abs(v) if v.ndim == 1 else np.linalg.norm(v, axis=0, ord=order)


def _limit(est, imp, threshold):
    if threshold is None:
        name = type(est).__name__; ratio = getattr(est, 'l1_ratio_', None) if name.endswith('CV') else getattr(est, 'l1_ratio', None)
        one = name in ('ElasticNet', 'ElasticNetCV', 'LogisticRegression', 'LogisticRegressionCV') and ratio is not None and bool(np.all(np.isclose(np.asarray(ratio, dtype='float64'), 1.0)))
        threshold = 1e-5 if getattr(est, 'penalty', None) == 'l1' or 'Lasso' in name or one else 'mean'
    if not isinstance(threshold, str): return float(threshold)
    scale, ref = threshold.split('*') if '*' in threshold else ('1', threshold); ref = ref.strip()
    if ref not in ('mean', 'median'): raise ValueError(f"Expected threshold='mean' or threshold='median' got {threshold}")
    return float(scale) * float(np.mean(imp) if ref == 'mean' else np.median(imp))


class SelectFromModel(MetaEstimatorMixin, SelectorMixin, BaseEstimator):
    """The features a model gives a weight or importance of at least threshold"""
    def __init__(self, estimator, *, threshold=None, prefit=False, norm_order=1, max_features=None, importance_getter='auto'):
        self.estimator = estimator; self.threshold = threshold; self.prefit = prefit; self.norm_order = norm_order; self.max_features = max_features; self.importance_getter = importance_getter

    def _most(self, X):
        if self.max_features is not None: self.max_features_ = self.max_features(X) if callable(self.max_features) else self.max_features

    def fit(self, X, y=None, **fit_params):
        self._seen(X); self._most(X)
        if self.prefit: self.estimator_ = copy.deepcopy(self.estimator)
        else:
            self.estimator_ = clone(self.estimator)
            self.estimator_.fit(X, **fit_params) if y is None else self.estimator_.fit(X, y, **fit_params)
        return self

    def partial_fit(self, X, y=None, **partial_fit_params):
        """One more batch for a model that learns in batches"""
        if not hasattr(self, 'estimator_'): self._seen(X); self._most(X); self.estimator_ = copy.deepcopy(self.estimator) if self.prefit else clone(self.estimator)
        if not self.prefit: self.estimator_.partial_fit(X, y, **partial_fit_params)
        return self

    def _model(self):
        if not hasattr(self, 'estimator_') and not self.prefit: fitted(self, 'estimator_')
        return getattr(self, 'estimator_', self.estimator)

    @property
    def threshold_(self): return _limit(self.estimator, _importances(self._model(), self.importance_getter, 'norm', self.norm_order), self.threshold)

    @property
    def n_features_in_(self):
        if not hasattr(self, 'estimator_'): raise AttributeError('SelectFromModel object has no n_features_in_ attribute.')
        return self.estimator_.n_features_in_

    def _get_support_mask(self):
        est = self._model(); s = _importances(est, self.importance_getter, 'norm', self.norm_order); t = _limit(est, s, self.threshold); most = getattr(self, 'max_features_', self.max_features)
        if callable(most): raise NotFittedError('When `prefit=True` and `max_features` is a callable, call `fit` before calling `transform`.')
        mask = np.ones(len(s), dtype=bool)
        if most is not None: mask = np.zeros(len(s), dtype=bool); mask[np.argsort(-s, kind='stable')[:most]] = True
        return mask & ~(s < t)


class RFE(SelectorMixin, MetaEstimatorMixin, BaseEstimator):
    """Recursive feature elimination: fit, drop the least important features, repeat"""
    def __init__(self, estimator, *, n_features_to_select=None, step=1, verbose=0, importance_getter='auto'):
        self.estimator = estimator; self.n_features_to_select = n_features_to_select; self.step = step; self.verbose = verbose; self.importance_getter = importance_getter

    @property
    def _estimator_type(self): return 'classifier' if is_classifier(self.estimator) else 'regressor'
    @property
    def classes_(self): return self.estimator_.classes_

    def fit(self, X, y, **fit_params): return self._run(X, y, None, fit_params)

    def _run(self, X, y, judge, fit_params):
        self._seen(X); X = _mat(X, nan=True); y = labels(y); p = self.n_features_in_ = X.shape[1]; want = self.n_features_to_select
        want = p // 2 if want is None else want if isinstance(want, int) else int(p * want); step = max(1, int(self.step * p)) if 0 < self.step < 1 else int(self.step)
        if want > p: warnings.warn(f'Found n_features_to_select={want} > n_features={p}. There will be no feature selection and all features will be kept.', stacklevel=3)
        keep = np.ones(p, dtype=bool); rank = np.ones(p, dtype='int64'); self.steps_ = []
        while True:
            at = np.nonzero(keep)[0]; est = clone(self.estimator).fit(X[:, at], y, **fit_params)
            if judge: self.steps_.append((len(at), judge(est, at), keep.tolist(), rank.tolist()))
            if len(at) <= want: break
            if self.verbose: print(f'Fitting estimator with {len(at)} features.')
            keep[at[np.argsort(_importances(est, self.importance_getter, 'square'), kind='stable')[:min(step, len(at) - want)]]] = False; rank[~keep] += 1
        self.estimator_, self.support_, self.ranking_, self.n_features_ = est, keep, rank, int(keep.sum())
        return self

    def _get_support_mask(self): fitted(self, 'support_'); return self.support_
    def _ask(self, name, X, *a, **k): fitted(self, 'estimator_'); return getattr(self.estimator_, name)(self.transform(X), *a, **k)
    def predict(self, X, **predict_params): return self._ask('predict', X, **predict_params)
    def score(self, X, y, **score_params): return self._ask('score', X, y, **score_params)
    def decision_function(self, X): return self._ask('decision_function', X)
    def predict_proba(self, X): return self._ask('predict_proba', X)
    def predict_log_proba(self, X): return self._ask('predict_log_proba', X) if hasattr(self.estimator_, 'predict_log_proba') else np.log(np.asarray(self.predict_proba(X)))


class RFECV(RFE):
    """RFE that finds the number of features by cross-validation"""
    def __init__(self, estimator, *, step=1, min_features_to_select=1, cv=None, scoring=None, verbose=0, n_jobs=None, importance_getter='auto'):
        self.estimator = estimator; self.step = step; self.min_features_to_select = min_features_to_select; self.cv = cv; self.scoring = scoring; self.verbose = verbose; self.n_jobs = n_jobs; self.importance_getter = importance_getter

    def _judge(self):
        from vectorphile.ml.metrics import get_scorer
        return self.scoring if callable(self.scoring) else get_scorer(self.scoring or ('accuracy' if is_classifier(self.estimator) else 'r2'))

    def _eliminate(self, want): return RFE(self.estimator, n_features_to_select=want, step=self.step, verbose=self.verbose, importance_getter=self.importance_getter)

    def fit(self, X, y, *, groups=None):
        from vectorphile.ml.model_selection import check_cv
        frame = X; X = _mat(X, nan=True); y = labels(y); p = X.shape[1]; cv = check_cv(self.cv, y, classifier=is_classifier(self.estimator)); judge = self._judge(); least = self.min_features_to_select
        if least > p: warnings.warn(f'Found min_features_to_select={least} > n_features={p}. There will be no feature selection and all features will be kept.', stacklevel=2)
        folds = []
        for tr, te in cv.split(X, y, groups):
            tr, te = np.asarray(tr), np.asarray(te); V = X[te]; yt = [y[i] for i in te.tolist()]
            folds.append(self._eliminate(min(least, p))._run(X[tr], [y[i] for i in tr.tolist()], lambda est, at: float(judge(est, V[:, at], yt)), {}).steps_[::-1])      # noqa: B023, called at once
        sizes = np.asarray([s[0] for s in folds[0]]); S = np.asarray([[s[1] for s in f] for f in folds])
        best = self._eliminate(int(sizes[int(np.argmax(S.sum(axis=0)))])).fit(X, y); self._seen(frame); self.n_features_in_ = p
        self.support_, self.n_features_, self.ranking_, self.estimator_ = best.support_, best.n_features_, best.ranking_, best.estimator_
        self.cv_results_ = {'mean_test_score': S.mean(axis=0), 'std_test_score': S.std(axis=0)}
        for what, at in (('test_score', 1), ('support', 2), ('ranking', 3)):
            for i, f in enumerate(folds): self.cv_results_[f'split{i}_{what}'] = np.asarray([s[at] for s in f])
        self.cv_results_['n_features'] = sizes
        return self

    def score(self, X, y, **score_params): return float(self._judge()(self, X, y, **score_params))
