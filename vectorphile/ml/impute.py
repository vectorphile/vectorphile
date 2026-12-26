"""Missing-value imputation with scikit-learn's semantics: SimpleImputer, MissingIndicator, KNNImputer, IterativeImputer.

Numeric columns run on the native column kernels (_vp_prep); string / object columns are handled in Python. Numeric
output is a vectorphile Matrix; when a column holds strings the output is a list of rows of Python values.
"""
import array as _array
import math
from collections import Counter

from vectorphile._core import _vp_prep as _P
from vectorphile.ml._base import BaseEstimator
from vectorphile.ml.preprocessing import (_TransformerMixin, _columns, _numeric, _from_columns, _quantiles, _colstats,
                                          _is_missing, _sorted_unique, _n_rows)
from vectorphile.ml._sparse import issparse
from vectorphile.ml.tree import Matrix

_NAN = float('nan')


def _is_nan_marker(m):
    return m is None or (isinstance(m, float) and m != m)


def _numeric_columns(X):
    """True when every value can be read as a float without guessing (numbers, bools and missing values)"""
    if isinstance(X, Matrix) or issparse(X):
        return True
    dt = getattr(X, 'dtype', None)
    if dt is not None and getattr(dt, 'kind', 'O') in 'fiub':
        return True
    dts = getattr(X, 'dtypes', None)
    if dts is not None:
        try:
            return all(getattr(d, 'kind', 'O') in 'fiub' for d in list(dts))
        except TypeError:
            pass
    return None


class _Missing:
    def __init__(self, marker):
        self.nan = _is_nan_marker(marker)
        self.marker = marker

    def __call__(self, v):
        if self.nan:
            return _is_missing(v)
        return v == self.marker


class SimpleImputer(_TransformerMixin, BaseEstimator):
    def __init__(self, *, missing_values=_NAN, strategy='mean', fill_value=None, copy=True, add_indicator=False,
                 keep_empty_features=False):
        self.missing_values = missing_values
        self.strategy = strategy
        self.fill_value = fill_value
        self.copy = copy
        self.add_indicator = add_indicator
        self.keep_empty_features = keep_empty_features

    def fit(self, X, y=None):
        if not (callable(self.strategy) or self.strategy in ('mean', 'median', 'most_frequent', 'constant')):
            raise ValueError(f"The 'strategy' parameter of SimpleImputer must be a str among {{'mean', 'median', 'most_frequent', "
                             f"'constant'}} or a callable. Got {self.strategy!r} instead.")
        numeric = _numeric_columns(X)
        miss = _Missing(self.missing_values)
        if numeric and self.strategy in ('mean', 'median') and miss.nan:
            M = _numeric(X)
            self._set_n_features(X, M.p)
            if self.strategy == 'mean':
                cnt, mu, _, _, _ = _colstats(M)
                stats = [m if c > 0 else _NAN for c, m in zip(cnt, mu)]
            else:
                stats = [q[0] for q in _quantiles(M, [0.5])]
            self._object = False
        else:
            cols = _columns(X)
            self._set_n_features(X, len(cols))
            self._object = not numeric and any(isinstance(v, str) for c in cols for v in c[:1000] if not miss(v))
            if self.strategy in ('mean', 'median') and self._object:
                raise ValueError(f"Cannot use {self.strategy} strategy with non-numeric data:\ncould not convert string to float")
            stats = []
            for c in cols:
                vals = [v for v in c if not miss(v)]
                if self.strategy == 'constant':
                    fv = self.fill_value
                    if fv is None:
                        fv = 'missing_value' if self._object else 0
                    stats.append(fv)
                elif not vals:
                    stats.append(_NAN)
                elif self.strategy == 'mean':
                    stats.append(math.fsum(float(v) for v in vals) / len(vals))
                elif self.strategy == 'median':
                    s = sorted(float(v) for v in vals); k = len(s)
                    stats.append(s[k // 2] if k % 2 else (s[k // 2 - 1] + s[k // 2]) / 2)
                elif self.strategy == 'most_frequent':
                    cnt = Counter(vals); top = max(cnt.values())
                    stats.append(_sorted_unique([v for v, k in cnt.items() if k == top])[0])    # ties: the smallest value
                else:
                    stats.append(self.strategy(vals))
        self.statistics_ = stats
        empty = [isinstance(s, float) and s != s for s in stats]
        self._valid = [j for j, e in enumerate(empty) if not e or self.keep_empty_features]
        if self.keep_empty_features:
            self.statistics_ = [0 if (isinstance(s, float) and s != s) else s for s in stats]
        if self.add_indicator:
            self.indicator_ = MissingIndicator(missing_values=self.missing_values, error_on_new=False).fit(X)
        else:
            self.indicator_ = None
        return self

    def transform(self, X):
        miss = _Missing(self.missing_values)
        stats = self.statistics_
        if not self._object and miss.nan and _numeric_columns(X):
            M = _numeric(X)
            self._check_n_features(M.p)
            buf = _array.array('d'); buf.frombytes(_P.fillnan(M.flat(), M.n, M.p, _array.array('d', [float(s) for s in stats])))
            out = Matrix.__new__(Matrix); out.buf, out.n, out.p = buf, M.n, M.p
            if len(self._valid) != M.p:
                out = out[:, self._valid]
        else:
            cols = _columns(X)
            self._check_n_features(len(cols))
            new = [[stats[j] if miss(v) else v for v in cols[j]] for j in self._valid]
            if self._object or any(isinstance(v, str) for c in new for v in c[:1000]):
                out = [list(r) for r in zip(*new)] if new else [[] for _ in range(_n_rows(X))]
            else:
                out = _from_columns([[float(v) for v in c] for c in new], _n_rows(X))
        if self.indicator_ is not None:
            ind = self.indicator_.transform(X)
            if isinstance(out, Matrix):
                out = Matrix([a + b for a, b in zip(out.tolist(), ind.tolist())])
            else:
                out = [a + b for a, b in zip(out, ind.tolist())]
        return out

    def inverse_transform(self, X):
        if not self.add_indicator:
            raise ValueError("'inverse_transform' works only when 'SimpleImputer' is instantiated with 'add_indicator=True'.")
        rows = X.tolist() if hasattr(X, 'tolist') else [list(r) for r in X]
        p = len(self._valid); feats = self.indicator_.features_
        out = []
        for r in rows:
            vals, flags = r[:p], r[p:]
            full = [_NAN] * self.n_features_in_
            for k, j in enumerate(self._valid):
                full[j] = vals[k]
            for k, j in enumerate(feats):
                if flags[k]:
                    full[j] = self.missing_values
            out.append(full)
        return out

    def get_feature_names_out(self, input_features=None):
        names = self._input_names(input_features)
        out = [names[j] for j in self._valid]
        if self.indicator_ is not None:
            out += self.indicator_.get_feature_names_out(input_features)
        return out


class MissingIndicator(_TransformerMixin, BaseEstimator):
    def __init__(self, *, missing_values=_NAN, features='missing-only', sparse='auto', error_on_new=True):
        self.missing_values = missing_values
        self.features = features
        self.sparse = sparse
        self.error_on_new = error_on_new

    def _mask(self, X):
        miss = _Missing(self.missing_values)
        return [[1.0 if miss(v) else 0.0 for v in c] for c in _columns(X)]

    def fit(self, X, y=None):
        cols = self._mask(X)
        self._set_n_features(X, len(cols))
        self.features_ = list(range(len(cols))) if self.features == 'all' else [j for j, c in enumerate(cols) if any(c)]
        return self

    def transform(self, X):
        cols = self._mask(X)
        if self.error_on_new and self.features == 'missing-only':
            new = [j for j, c in enumerate(cols) if any(c) and j not in self.features_]
            if new:
                raise ValueError(f'The features {new} have missing values in transform but have no missing values in fit.')
        return _from_columns([cols[j] for j in self.features_], _n_rows(X))

    def fit_transform(self, X, y=None):
        return self.fit(X).transform(X)

    def get_feature_names_out(self, input_features=None):
        names = self._input_names(input_features)
        return [f'missingindicator_{names[j]}' for j in self.features_]


class KNNImputer(_TransformerMixin, BaseEstimator):
    """Fill each missing value with the mean of that feature over the k nearest rows (nan_euclidean distance)."""

    def __init__(self, *, missing_values=_NAN, n_neighbors=5, weights='uniform', metric='nan_euclidean', copy=True,
                 add_indicator=False, keep_empty_features=False):
        self.missing_values = missing_values
        self.n_neighbors = n_neighbors
        self.weights = weights
        self.metric = metric
        self.copy = copy
        self.add_indicator = add_indicator
        self.keep_empty_features = keep_empty_features

    def fit(self, X, y=None):
        M = _numeric(X)
        self._set_n_features(X, M.p)
        self._fit_X = M.tolist()
        self._valid = [j for j in range(M.p) if any(r[j] == r[j] for r in self._fit_X) or self.keep_empty_features]
        return self

    @staticmethod
    def _dist(a, b):
        s, k, p = 0.0, 0, len(a)
        for x, y in zip(a, b):
            if x == x and y == y:
                s += (x - y) ** 2; k += 1
        return math.sqrt(p / k * s) if k else math.inf

    def transform(self, X):
        M = _numeric(X)
        self._check_n_features(M.p)
        out = []
        for r in M.tolist():
            if all(v == v for v in r):
                out.append(r); continue
            d = sorted(((self._dist(r, f), i) for i, f in enumerate(self._fit_X)), key=lambda t: t[0])
            new = list(r)
            for j, v in enumerate(r):
                if v == v:
                    continue
                cand = [(dd, self._fit_X[i][j]) for dd, i in d if self._fit_X[i][j] == self._fit_X[i][j] and dd < math.inf][:self.n_neighbors]
                if not cand:
                    col = [f[j] for f in self._fit_X if f[j] == f[j]]
                    new[j] = sum(col) / len(col) if col else (0.0 if self.keep_empty_features else _NAN)
                elif self.weights == 'distance':
                    if any(dd == 0 for dd, _ in cand):
                        z = [x for dd, x in cand if dd == 0]; new[j] = sum(z) / len(z)
                    else:
                        w = [1 / dd for dd, _ in cand]; new[j] = sum(wi * x for wi, (_, x) in zip(w, cand)) / sum(w)
                else:
                    new[j] = sum(x for _, x in cand) / len(cand)
            out.append(new)
        res = Matrix(out) if out else Matrix.__new__(Matrix)
        return res[:, self._valid] if len(self._valid) != M.p else res


class IterativeImputer(_TransformerMixin, BaseEstimator):
    """Round-robin regression imputation: each feature with missing values is modelled from the others (BayesianRidge)."""

    def __init__(self, estimator=None, *, missing_values=_NAN, sample_posterior=False, max_iter=10, tol=1e-3,
                 n_nearest_features=None, initial_strategy='mean', fill_value=None, imputation_order='ascending',
                 skip_complete=False, min_value=-math.inf, max_value=math.inf, verbose=0, random_state=None,
                 add_indicator=False, keep_empty_features=False):
        self.estimator = estimator
        self.missing_values = missing_values
        self.sample_posterior = sample_posterior
        self.max_iter = max_iter
        self.tol = tol
        self.n_nearest_features = n_nearest_features
        self.initial_strategy = initial_strategy
        self.fill_value = fill_value
        self.imputation_order = imputation_order
        self.skip_complete = skip_complete
        self.min_value = min_value
        self.max_value = max_value
        self.verbose = verbose
        self.random_state = random_state
        self.add_indicator = add_indicator
        self.keep_empty_features = keep_empty_features

    def _est(self):
        from vectorphile.ml._base import clone
        if self.estimator is not None:
            return clone(self.estimator)
        from vectorphile.ml.linear_model import BayesianRidge
        return BayesianRidge()

    def fit_transform(self, X, y=None):
        M = _numeric(X)
        self._set_n_features(X, M.p)
        mask = [[v != v for v in r] for r in M.tolist()]
        self.initial_imputer_ = SimpleImputer(strategy=self.initial_strategy, fill_value=self.fill_value,
                                              keep_empty_features=self.keep_empty_features).fit(M)
        Xt = self.initial_imputer_.transform(M).tolist()
        p = len(Xt[0]) if Xt else 0
        miss_cols = [j for j in range(p) if any(m[j] for m in mask)]
        order = sorted(miss_cols, key=lambda j: sum(m[j] for m in mask))
        if self.imputation_order == 'descending':
            order = order[::-1]
        elif self.imputation_order == 'roman':
            order = miss_cols
        self.imputation_sequence_ = []
        self.n_iter_ = 0
        for it in range(self.max_iter):
            prev = [list(r) for r in Xt]
            seq = []
            for j in order:
                others = [k for k in range(p) if k != j]
                tr = [i for i, m in enumerate(mask) if not m[j]]
                te = [i for i, m in enumerate(mask) if m[j]]
                if not tr or not te:
                    continue
                est = self._est().fit([[Xt[i][k] for k in others] for i in tr], [Xt[i][j] for i in tr])
                pred = list(est.predict([[Xt[i][k] for k in others] for i in te]))
                for i, v in zip(te, pred):
                    Xt[i][j] = min(max(float(v), self.min_value), self.max_value)
                seq.append((j, others, est))
            self.imputation_sequence_ = seq
            self.n_iter_ = it + 1
            num = max(abs(a - b) for r1, r2 in zip(Xt, prev) for a, b in zip(r1, r2)) if Xt else 0.0
            den = max((abs(v) for r in M.tolist() for v in r if v == v), default=1.0)
            if num < self.tol * den:
                break
        return Matrix(Xt)

    def fit(self, X, y=None):
        self.fit_transform(X)
        return self

    def transform(self, X):
        M = _numeric(X)
        mask = [[v != v for v in r] for r in M.tolist()]
        Xt = self.initial_imputer_.transform(M).tolist()
        for _ in range(self.n_iter_):
            for j, others, est in self.imputation_sequence_:
                te = [i for i, m in enumerate(mask) if m[j]]
                if te:
                    for i, v in zip(te, est.predict([[Xt[i][k] for k in others] for i in te])):
                        Xt[i][j] = min(max(float(v), self.min_value), self.max_value)
        return Matrix(Xt)


__all__ = ['SimpleImputer', 'MissingIndicator', 'KNNImputer', 'IterativeImputer']
