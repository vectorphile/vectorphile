"""Preprocessing with scikit-learn's semantics on vectorphile's native kernels.

Scalers (StandardScaler, MinMaxScaler, MaxAbsScaler, RobustScaler), Normalizer, Binarizer, encoders (OneHotEncoder with
handle_unknown, min_frequency and max_categories, OrdinalEncoder, TargetEncoder, LabelEncoder, LabelBinarizer,
MultiLabelBinarizer), FunctionTransformer, PolynomialFeatures, KBinsDiscretizer, PowerTransformer (Yeo-Johnson, Box-Cox)
and QuantileTransformer, plus scale / minmax_scale / normalize / label_binarize and friends.

Dense output is a vectorphile Matrix (shape, tolist, numpy interop); sparse output is a vectorphile CSR. Inputs may be
lists of rows, numpy arrays, data frames (feature names are kept) or Matrix / CSR.
"""
import array as _array
import bisect
import itertools
import math

from vectorphile._core import _vp_prep as _P
from vectorphile.ml._base import BaseEstimator
from vectorphile.ml._sparse import CSR, issparse
from vectorphile.ml.tree import Matrix

_NAN = float('nan')
_EPS = 2.220446049250313e-16


# ---------------------------------------------------------------- input helpers
def _mat(buf, n, p):
    m = Matrix.__new__(Matrix)
    if not isinstance(buf, _array.array):
        a = _array.array('d'); a.frombytes(buf); buf = a
    m.buf, m.n, m.p = buf, n, p
    return m


def _feature_names(X):
    cols = getattr(X, 'columns', None)
    if cols is not None and not isinstance(X, dict):
        cols = list(cols)
        if cols and all(isinstance(c, str) for c in cols):
            return cols
    return None


def _is_missing(v):
    return v is None or (isinstance(v, float) and v != v) or (v.__class__.__name__ in ('NAType', 'NaTType'))


def _to_float(v):
    if _is_missing(v):
        return _NAN
    return float(v)


def _numeric(X):
    """X as a float64 Matrix (missing values become NaN)"""
    if isinstance(X, Matrix):
        return X
    if issparse(X):
        return Matrix(X)
    if hasattr(X, 'columns') and hasattr(X, 'to_numpy'):
        try:
            return Matrix(X.to_numpy(dtype='float64', na_value=_NAN))
        except (TypeError, ValueError):
            return _from_columns([[_to_float(v) for v in c] for c in _columns(X)])
    if hasattr(X, 'dtype') and hasattr(X, 'ndim'):
        if X.ndim == 1:
            raise ValueError('Expected a 2D array, got a 1D array instead. Reshape your data with array.reshape(-1, 1) for a single '
                             'feature or array.reshape(1, -1) for a single sample.')
        if getattr(X.dtype, 'kind', 'f') in 'fiub':
            return Matrix(X.astype('float64') if str(X.dtype) != 'float64' or not X.flags['C_CONTIGUOUS'] else X)
        X = X.tolist()
    rows = list(X.tolist() if hasattr(X, 'tolist') else X)
    if rows and not isinstance(rows[0], (list, tuple)):
        raise ValueError('Expected a 2D array, got a 1D array instead. Reshape your data with array.reshape(-1, 1).')
    return Matrix([[_to_float(v) for v in r] for r in rows])


def _from_columns(cols, n=None):
    p = len(cols); n = len(cols[0]) if p else (n or 0)
    buf = _array.array('d', bytes(8 * n * p))
    for j, c in enumerate(cols):
        buf[j::p] = _array.array('d', c)
    return _mat(buf, n, p)


def _columns(X):
    """X as a list of columns (python values), for the encoders that see strings"""
    if isinstance(X, Matrix):
        return [X.column(j) for j in range(X.p)]
    if issparse(X):
        return _columns(Matrix(X))
    if hasattr(X, 'columns') and hasattr(X, 'iloc'):
        return [X.iloc[:, j].tolist() for j in range(X.shape[1])]
    if isinstance(X, dict):
        return [list(v.tolist() if hasattr(v, 'tolist') else v) for v in X.values()]
    if hasattr(X, 'ndim') and hasattr(X, 'T'):
        if X.ndim == 1:
            raise ValueError('Expected a 2D array, got a 1D array instead. Reshape your data with array.reshape(-1, 1).')
        return X.T.tolist()
    rows = list(X)
    if not rows:
        return []
    if not isinstance(rows[0], (list, tuple)):
        raise ValueError('Expected a 2D array, got a 1D array instead. Reshape your data with array.reshape(-1, 1).')
    return [list(c) for c in zip(*rows)]


def _n_rows(X):
    if hasattr(X, 'shape'):
        return X.shape[0]
    return len(X)


def _list1d(y):
    if hasattr(y, 'tolist'):
        y = y.tolist()
    y = list(y)
    if y and isinstance(y[0], list) and all(len(r) == 1 for r in y):
        y = [r[0] for r in y]
    return y


def _sort_key(v):
    if isinstance(v, (bool, int, float)):
        return (0, v, '')
    return (1, 0, str(v))


def _sorted_unique(vals):
    u = set(vals)
    try:
        return sorted(u)
    except TypeError:
        types = {type(v) for v in u if not _is_missing(v)}
        if str in types and len(types) > 1:
            raise TypeError('Encoders require their input argument must be uniformly strings or numbers. Got '
                            + str(sorted(t.__name__ for t in types)))
        return sorted(u, key=_sort_key)


class _TransformerMixin:
    def fit_transform(self, X, y=None, **fit_params):
        return self.fit(X, y, **fit_params).transform(X)

    def _set_n_features(self, X, p):
        self.n_features_in_ = p
        names = _feature_names(X)
        if names is not None:
            self.feature_names_in_ = names
        elif 'feature_names_in_' in self.__dict__:
            del self.feature_names_in_

    def _check_n_features(self, p):
        if p != self.n_features_in_:
            raise ValueError(f'X has {p} features, but {type(self).__name__} is expecting {self.n_features_in_} features as input.')

    def _input_names(self, input_features=None):
        if input_features is not None:
            return list(input_features)
        if hasattr(self, 'feature_names_in_'):
            return list(self.feature_names_in_)
        return [f'x{i}' for i in range(self.n_features_in_)]

    def get_feature_names_out(self, input_features=None):
        return self._input_names(input_features)

    def set_output(self, *, transform=None):
        return self


# ---------------------------------------------------------------- scalers
def _colstats(M):
    s = _array.array('d'); s.frombytes(_P.colstats(M.flat(), M.n, M.p))
    p = M.p
    return s[:p], s[p:2 * p], s[2 * p:3 * p], s[3 * p:4 * p], s[4 * p:5 * p]


def _handle_zeros(scale, constant=None):
    out = list(scale)
    for j, v in enumerate(out):
        if v < 10 * _EPS or v != v or (constant is not None and constant[j]):
            out[j] = 1.0
    return out


def _affine(M, shift, scale, inv=False):
    return _mat(_P.affine(M.flat(), M.n, M.p, _array.array('d', shift), _array.array('d', scale), int(inv)), M.n, M.p)


def _as_csr(X):
    return X if isinstance(X, CSR) else CSR.from_scipy(X)


class StandardScaler(_TransformerMixin, BaseEstimator):
    def __init__(self, *, copy=True, with_mean=True, with_std=True):
        self.copy = copy
        self.with_mean = with_mean
        self.with_std = with_std

    def fit(self, X, y=None, sample_weight=None):
        for a in ('mean_', 'var_', 'scale_', 'n_samples_seen_'):
            self.__dict__.pop(a, None)
        return self.partial_fit(X, y, sample_weight)

    def _stats(self, X, sample_weight):
        if issparse(X):
            if self.with_mean:
                raise ValueError('Cannot center sparse matrices: pass `with_mean=False` instead. See docstring for motivation and alternatives.')
            X = _as_csr(X); n, p = X.shape
            s1, s2 = [0.0] * p, [0.0] * p
            for j, v in zip(X.indices, X.data):
                s1[j] += v; s2[j] += v * v
            mu = [a / n for a in s1]
            return [n] * p, mu, [b / n - m * m for b, m in zip(s2, mu)], p
        M = _numeric(X)
        if sample_weight is None:
            cnt, mu, var, _, _ = _colstats(M)
            return list(cnt), list(mu), list(var), M.p
        w = _list1d(sample_weight); f = M.flat(); p = M.p
        sw, mu, var = [0.0] * p, [0.0] * p, [0.0] * p
        for i in range(M.n):
            for j in range(p):
                v = f[i * p + j]
                if v == v:
                    sw[j] += w[i]; mu[j] += w[i] * v
        mu = [mu[j] / sw[j] if sw[j] else _NAN for j in range(p)]
        for i in range(M.n):
            for j in range(p):
                v = f[i * p + j]
                if v == v:
                    var[j] += w[i] * (v - mu[j]) ** 2
        return sw, mu, [var[j] / sw[j] if sw[j] else _NAN for j in range(p)], p

    def partial_fit(self, X, y=None, sample_weight=None):
        cnt, mu, var, p = self._stats(X, sample_weight)
        if 'n_samples_seen_' in self.__dict__:
            self._check_n_features(p)
            n0 = self.n_samples_seen_ if isinstance(self.n_samples_seen_, list) else [self.n_samples_seen_] * p
            m0 = self._mu; v0 = self._var
            tot = [a + b for a, b in zip(n0, cnt)]
            newm = [(n0[j] * m0[j] + cnt[j] * mu[j]) / tot[j] if tot[j] else _NAN for j in range(p)]
            newv = [(n0[j] * v0[j] + cnt[j] * var[j] + (n0[j] * cnt[j] / tot[j]) * (m0[j] - mu[j]) ** 2) / tot[j] if tot[j] else _NAN
                    for j in range(p)]
            cnt, mu, var = tot, newm, newv
        else:
            self._set_n_features(X, p)
        self._mu, self._var = mu, var
        same = len(set(cnt)) <= 1
        self.n_samples_seen_ = (int(cnt[0]) if cnt and float(cnt[0]).is_integer() else (cnt[0] if cnt else 0)) if same else [int(c) for c in cnt]
        self.mean_ = list(mu) if (self.with_mean or self.with_std) else None
        if self.with_std:
            self.var_ = list(var)
            # scikit-learn's _is_constant_feature: a variance within round-off of zero counts as zero
            const = [v <= c * _EPS * v + (c * abs(m) * _EPS) ** 2 if v == v else True for v, m, c in zip(var, mu, cnt)]
            self.scale_ = _handle_zeros([math.sqrt(v) if v == v and v > 0 else 0.0 for v in var], const)
        else:
            self.var_ = None
            self.scale_ = None
        if not self.with_mean and not self.with_std:
            self.mean_ = None
        return self

    def transform(self, X, copy=None):
        if issparse(X):
            X = _as_csr(X).copy()
            self._check_n_features(X.shape[1])
            if self.scale_ is not None:
                X.scale_columns([1.0 / s for s in self.scale_])
            return X
        M = _numeric(X)
        self._check_n_features(M.p)
        shift = self.mean_ if (self.with_mean and self.mean_ is not None) else [0.0] * M.p
        scale = self.scale_ if self.scale_ is not None else [1.0] * M.p
        return _affine(M, shift, scale)

    def inverse_transform(self, X, copy=None):
        M = _numeric(X)
        shift = self.mean_ if (self.with_mean and self.mean_ is not None) else [0.0] * M.p
        scale = self.scale_ if self.scale_ is not None else [1.0] * M.p
        return _affine(M, shift, scale, inv=True)


def _either(pick, a, b):
    """min or max of each pair; a gap (NaN) gives way to the other value"""
    return [y if x != x else x if y != y else pick(x, y) for x, y in zip(a, b)]


class MinMaxScaler(_TransformerMixin, BaseEstimator):
    def __init__(self, feature_range=(0, 1), *, copy=True, clip=False):
        self.feature_range = feature_range
        self.copy = copy
        self.clip = clip

    def fit(self, X, y=None):
        lo, hi = self.feature_range
        if lo >= hi:
            raise ValueError(f'Minimum of desired feature range must be smaller than maximum. Got {tuple(self.feature_range)}.')
        M = _numeric(X)
        _, _, _, mn, mx = _colstats(M)
        self._span(list(mn), list(mx))
        self.n_samples_seen_ = M.n
        self._set_n_features(X, M.p)
        return self

    def partial_fit(self, X, y=None):
        """Takes one more batch into account"""
        if not hasattr(self, 'data_min_'):
            return self.fit(X)
        M = _numeric(X)
        self._check_n_features(M.p)
        _, _, _, mn, mx = _colstats(M)
        self._span(_either(min, self.data_min_, mn), _either(max, self.data_max_, mx))
        self.n_samples_seen_ += M.n
        return self

    def _span(self, mn, mx):
        lo, hi = self.feature_range
        self.data_min_, self.data_max_ = mn, mx
        self.data_range_ = [b - a for a, b in zip(mn, mx)]
        self.scale_ = [(hi - lo) / r for r in _handle_zeros(self.data_range_)]
        self.min_ = [lo - a * s for a, s in zip(mn, self.scale_)]

    def transform(self, X):
        M = _numeric(X)
        self._check_n_features(M.p)
        out = _affine(M, [-m / s for m, s in zip(self.min_, self.scale_)], [1.0 / s for s in self.scale_])
        if self.clip:
            lo, hi = self.feature_range
            b = out.buf
            for t in range(len(b)):
                v = b[t]
                if v < lo:
                    b[t] = lo
                elif v > hi:
                    b[t] = hi
        return out

    def inverse_transform(self, X):
        return _affine(_numeric(X), self.min_, self.scale_)


class MaxAbsScaler(_TransformerMixin, BaseEstimator):
    def __init__(self, *, copy=True):
        self.copy = copy

    def fit(self, X, y=None):
        if issparse(X):
            X = _as_csr(X)
            mx = [0.0] * X.shape[1]
            for j, v in zip(X.indices, X.data):
                if abs(v) > mx[j]:
                    mx[j] = abs(v)
            self.max_abs_ = mx
            self._set_n_features(X, X.shape[1])
        else:
            M = _numeric(X)
            _, _, _, mn, mx = _colstats(M)
            self.max_abs_ = [max(abs(a), abs(b)) for a, b in zip(mn, mx)]
            self._set_n_features(X, M.p)
        self.scale_ = _handle_zeros(self.max_abs_)
        self.n_samples_seen_ = _n_rows(X)
        return self

    def partial_fit(self, X, y=None):
        """Takes one more batch into account"""
        if not hasattr(self, 'max_abs_'):
            return self.fit(X)
        new = MaxAbsScaler().fit(X)
        self._check_n_features(len(new.max_abs_))
        self.max_abs_ = _either(max, self.max_abs_, new.max_abs_)
        self.scale_ = _handle_zeros(self.max_abs_)
        self.n_samples_seen_ += new.n_samples_seen_
        return self

    def transform(self, X):
        if issparse(X):
            return _as_csr(X).copy().scale_columns([1.0 / s for s in self.scale_])
        M = _numeric(X)
        self._check_n_features(M.p)
        return _affine(M, [0.0] * M.p, self.scale_)

    def inverse_transform(self, X):
        return _affine(_numeric(X), [0.0] * len(self.scale_), self.scale_, inv=True)


def _quantiles(M, qs, method=0):
    out = _array.array('d'); out.frombytes(_P.quantiles(M.flat(), M.n, M.p, _array.array('d', qs), method))
    k = len(qs)
    return [list(out[j * k:(j + 1) * k]) for j in range(M.p)]


class RobustScaler(_TransformerMixin, BaseEstimator):
    def __init__(self, *, with_centering=True, with_scaling=True, quantile_range=(25.0, 75.0), copy=True, unit_variance=False):
        self.with_centering = with_centering
        self.with_scaling = with_scaling
        self.quantile_range = quantile_range
        self.copy = copy
        self.unit_variance = unit_variance

    def fit(self, X, y=None):
        lo, hi = self.quantile_range
        if not 0 <= lo <= hi <= 100:
            raise ValueError(f'Invalid quantile range: {self.quantile_range}')
        M = _numeric(X)
        q = _quantiles(M, [lo / 100, 0.5, hi / 100])
        self.center_ = [c[1] for c in q] if self.with_centering else None
        if self.with_scaling:
            sc = _handle_zeros([c[2] - c[0] for c in q])
            if self.unit_variance:
                from vectorphile.ml.distributions import _ndtri
                adj = _ndtri(hi / 100) - _ndtri(lo / 100)
                sc = [s / adj for s in sc]
            self.scale_ = sc
        else:
            self.scale_ = None
        self._set_n_features(X, M.p)
        return self

    def transform(self, X):
        M = _numeric(X)
        self._check_n_features(M.p)
        return _affine(M, self.center_ or [0.0] * M.p, self.scale_ or [1.0] * M.p)

    def inverse_transform(self, X):
        M = _numeric(X)
        return _affine(M, self.center_ or [0.0] * M.p, self.scale_ or [1.0] * M.p, inv=True)


def _row_norm(M, norm):
    if norm not in ('l1', 'l2', 'max'):
        raise ValueError(f"'{norm}' is not a supported norm")
    f = M.flat(); p = M.p
    out = _array.array('d', f)
    for i in range(M.n):
        r = out[i * p:(i + 1) * p]
        s = math.sqrt(sum(v * v for v in r)) if norm == 'l2' else (sum(abs(v) for v in r) if norm == 'l1' else max((abs(v) for v in r), default=0.0))
        if s > 0:
            out[i * p:(i + 1) * p] = _array.array('d', (v / s for v in r))
    return _mat(out, M.n, p)


class Normalizer(_TransformerMixin, BaseEstimator):
    def __init__(self, norm='l2', *, copy=True):
        self.norm = norm
        self.copy = copy

    def fit(self, X, y=None):
        self._set_n_features(X, X.shape[1] if hasattr(X, 'shape') else len(list(X)[0]))
        return self

    def transform(self, X, copy=None):
        if issparse(X):
            return _as_csr(X).copy().normalize_rows(self.norm)
        return _row_norm(_numeric(X), self.norm)


def normalize(X, norm='l2', *, axis=1, copy=True, return_norm=False):
    if axis != 1:
        raise ValueError('only axis=1 is supported')
    return Normalizer(norm).fit(X).transform(X)


class Binarizer(_TransformerMixin, BaseEstimator):
    def __init__(self, *, threshold=0.0, copy=True):
        self.threshold = threshold
        self.copy = copy

    def fit(self, X, y=None):
        self._set_n_features(X, X.shape[1] if issparse(X) else _numeric(X).p)
        return self

    def transform(self, X, copy=None):
        t = self.threshold
        if issparse(X):
            X = _as_csr(X).copy()
            for i, v in enumerate(X.data):
                X.data[i] = 1.0 if v > t else 0.0
            return X
        M = _numeric(X)
        return _mat(_array.array('d', (1.0 if v > t else 0.0 for v in M.flat())), M.n, M.p)


def binarize(X, *, threshold=0.0, copy=True):
    return Binarizer(threshold=threshold).fit(X).transform(X)


def scale(X, *, axis=0, with_mean=True, with_std=True, copy=True):
    return StandardScaler(with_mean=with_mean, with_std=with_std).fit_transform(X)


def minmax_scale(X, feature_range=(0, 1), *, axis=0, copy=True):
    return MinMaxScaler(feature_range).fit_transform(X)


def robust_scale(X, *, axis=0, with_centering=True, with_scaling=True, quantile_range=(25.0, 75.0), copy=True, unit_variance=False):
    return RobustScaler(with_centering=with_centering, with_scaling=with_scaling, quantile_range=quantile_range,
                        unit_variance=unit_variance).fit_transform(X)


def maxabs_scale(X, *, axis=0, copy=True):
    return MaxAbsScaler().fit_transform(X)


# ---------------------------------------------------------------- label encoders
class LabelEncoder(BaseEstimator):
    def fit(self, y):
        self.classes_ = _sorted_unique(_list1d(y))
        return self

    def fit_transform(self, y):
        return self.fit(y).transform(y)

    def transform(self, y):
        y = _list1d(y)
        idx = {c: i for i, c in enumerate(self.classes_)}
        try:
            return [idx[v] for v in y]
        except KeyError:
            raise ValueError(f'y contains previously unseen labels: {sorted({str(v) for v in y if v not in idx})}')

    def inverse_transform(self, y):
        y = _list1d(y)
        n = len(self.classes_)
        bad = [v for v in y if not 0 <= int(v) < n]
        if bad:
            raise ValueError(f'y contains previously unseen labels: {bad}')
        return [self.classes_[int(v)] for v in y]


class LabelBinarizer(BaseEstimator):
    def __init__(self, *, neg_label=0, pos_label=1, sparse_output=False):
        self.neg_label = neg_label
        self.pos_label = pos_label
        self.sparse_output = sparse_output

    def fit(self, y):
        y = _list1d(y)
        if y and isinstance(y[0], (list, tuple)):
            self.y_type_, self.classes_ = 'multilabel-indicator', list(range(len(y[0])))
        else:
            self.classes_ = _sorted_unique(y)
            self.y_type_ = 'binary' if len(self.classes_) <= 2 else 'multiclass'
        self.sparse_input_ = False
        return self

    def fit_transform(self, y):
        return self.fit(y).transform(y)

    def transform(self, y):
        y = _list1d(y)
        neg, pos = self.neg_label, self.pos_label
        k = len(self.classes_)
        if self.y_type_ == 'multilabel-indicator':
            rows = [[pos if v else neg for v in r] for r in y]
        else:
            idx = {c: i for i, c in enumerate(self.classes_)}
            if self.y_type_ == 'binary':
                rows = [[pos if (k == 2 and idx.get(v, -1) == 1) else neg] for v in y]
            else:
                rows = []
                for v in y:
                    r = [neg] * k
                    if v in idx:
                        r[idx[v]] = pos
                    rows.append(r)
        width = len(rows[0]) if rows else (1 if self.y_type_ == 'binary' else k)
        if self.sparse_output:
            return CSR.from_rows([{j: v for j, v in enumerate(r) if v} for r in rows], width)
        return _from_columns([list(map(float, c)) for c in zip(*rows)]) if rows else _mat(_array.array('d'), 0, width)

    def inverse_transform(self, Y, threshold=None):
        M = _numeric(Y)
        thr = threshold if threshold is not None else (self.pos_label + self.neg_label) / 2.0
        if self.y_type_ == 'multilabel-indicator':
            return [[1 if v > thr else 0 for v in r] for r in M.tolist()]
        if M.p == 1:
            return [self.classes_[1 if r[0] > thr else 0] if len(self.classes_) > 1 else self.classes_[0] for r in M.tolist()]
        return [self.classes_[max(range(M.p), key=r.__getitem__)] for r in M.tolist()]


def label_binarize(y, *, classes, neg_label=0, pos_label=1, sparse_output=False):
    lb = LabelBinarizer(neg_label=neg_label, pos_label=pos_label, sparse_output=sparse_output)
    lb.classes_ = list(classes)
    lb.y_type_ = 'binary' if len(classes) <= 2 else 'multiclass'
    return lb.transform(y)


class MultiLabelBinarizer(BaseEstimator):
    def __init__(self, *, classes=None, sparse_output=False):
        self.classes = classes
        self.sparse_output = sparse_output

    def fit(self, y):
        self.classes_ = list(self.classes) if self.classes is not None else _sorted_unique(v for r in y for v in r)
        return self

    def fit_transform(self, y):
        return self.fit(y).transform(y)

    def transform(self, y):
        idx = {c: i for i, c in enumerate(self.classes_)}
        S = CSR.from_rows([{idx[v]: 1.0 for v in r if v in idx} for r in y], len(self.classes_))
        return S if self.sparse_output else S.toarray()

    def inverse_transform(self, yt):
        return [tuple(self.classes_[j] for j, v in enumerate(r) if v) for r in _numeric(yt).tolist()]


# ---------------------------------------------------------------- categorical encoders
def _norm_cat(v):
    """missing values compare equal to each other; numpy scalars become python values"""
    if _is_missing(v):
        return None
    if not isinstance(v, (str, bytes, int, float)) and hasattr(v, 'item'):
        try:
            return v.item()
        except Exception:
            return v
    return v


def _cat_sorted(vals):
    """categories as numpy.unique orders them, with the missing value last"""
    present = [v for v in set(vals) if v is not None]
    out = _sorted_unique(present)
    if None in set(vals):
        out.append(_NAN if present and all(isinstance(v, (int, float)) for v in present) else None)
    return out


def _cat_str(c):
    if c is None:
        return 'None'
    if isinstance(c, float) and c != c:
        return 'nan'
    return str(c)


class _BaseEncoder(_TransformerMixin, BaseEstimator):
    def _fit_categories(self, X):
        cols = _columns(X)
        self._set_n_features(X, len(cols))
        cols = [[_norm_cat(v) for v in c] for c in cols]
        if self.categories == 'auto':
            cats = [_cat_sorted(c) for c in cols]
        else:
            if len(self.categories) != len(cols):
                raise ValueError('Shape mismatch: if categories is an array, it has to be of shape (n_features,).')
            cats = [list(c) for c in self.categories]
            if getattr(self, 'handle_unknown', 'error') == 'error':
                for j, (c, given) in enumerate(zip(cols, cats)):
                    gset = {_norm_cat(g) for g in given}
                    unk = {v for v in c if v not in gset}
                    if unk:
                        raise ValueError(f'Found unknown categories {sorted(map(str, unk))} in column {j} during fit')
        self.categories_ = cats
        return cols

    @staticmethod
    def _cat_index(cats):
        return {_norm_cat(c): i for i, c in enumerate(cats)}


class OneHotEncoder(_BaseEncoder):
    def __init__(self, *, categories='auto', drop=None, sparse_output=True, dtype='float64', handle_unknown='error',
                 min_frequency=None, max_categories=None, feature_name_combiner='concat'):
        self.categories = categories
        self.drop = drop
        self.sparse_output = sparse_output
        self.dtype = dtype
        self.handle_unknown = handle_unknown
        self.min_frequency = min_frequency
        self.max_categories = max_categories
        self.feature_name_combiner = feature_name_combiner

    def fit(self, X, y=None):
        if self.handle_unknown not in ('error', 'ignore', 'infrequent_if_exist', 'warn'):
            raise ValueError(f"handle_unknown should be one of 'error', 'ignore', 'infrequent_if_exist', 'warn', got {self.handle_unknown}.")
        cols = self._fit_categories(X)
        n = len(cols[0]) if cols else 0
        enabled = (self.max_categories is not None and self.max_categories >= 1) or self.min_frequency is not None
        self._infreq = []
        for c, cats in zip(cols, self.categories_):
            if not enabled:
                self._infreq.append(None); continue
            idx = self._cat_index(cats)
            counts = [0] * len(cats)
            for v in c:
                k = idx.get(v)
                if k is not None:
                    counts[k] += 1
            infreq = set()
            if self.min_frequency is not None:
                mf = self.min_frequency if isinstance(self.min_frequency, int) and not isinstance(self.min_frequency, bool) \
                    else self.min_frequency * n
                infreq |= {i for i, k in enumerate(counts) if k < mf}
            if self.max_categories is not None and self.max_categories < len(cats) - len(infreq):
                frequent = [i for i in range(len(cats)) if i not in infreq]
                k_small = len(frequent) - self.max_categories + 1
                order = sorted(frequent, key=lambda i: counts[i])          # stable, like numpy's mergesort
                infreq |= set(order[:k_small])
            self._infreq.append(sorted(infreq) if infreq else None)
        self.infrequent_categories_ = [None if f is None else [cats[i] for i in f] for f, cats in zip(self._infreq, self.categories_)]
        self._compute_drop()
        self._layout()
        return self

    def _compute_drop(self):
        self.drop_idx_ = None
        if self.drop is None:
            return
        out = []
        for j, cats in enumerate(self.categories_):
            if self.drop == 'first':
                out.append(0)
            elif self.drop == 'if_binary':
                out.append(0 if len(cats) == 2 else None)
            else:
                want = _norm_cat(self.drop[j])
                idx = self._cat_index(cats)
                if want not in idx:
                    raise ValueError(f'The following categories were supposed to be dropped, but were not found in the training data.\n'
                                     f'Category: {self.drop[j]}, Feature: {j}')
                out.append(idx[want])
        self.drop_idx_ = out

    def _layout(self):
        """per input column: category index -> output slot (or None), the slot names, and the infrequent slot"""
        self._maps, self._widths, self._names, self._infreq_pos = [], [], [], []
        for j, cats in enumerate(self.categories_):
            infreq = set(self._infreq[j] or ())
            slots = [('cat', i) for i in range(len(cats)) if i not in infreq] + ([('infreq', None)] if infreq else [])
            d = self.drop_idx_[j] if self.drop_idx_ is not None else None
            if d is not None:
                slots.remove(('infreq', None) if d in infreq else ('cat', d))
            pos = {s: k for k, s in enumerate(slots)}
            self._maps.append([pos.get(('infreq', None) if i in infreq else ('cat', i)) for i in range(len(cats))])
            self._widths.append(len(slots))
            self._names.append(['infrequent_sklearn' if s[0] == 'infreq' else cats[s[1]] for s in slots])
            self._infreq_pos.append(pos.get(('infreq', None)))

    def transform(self, X):
        cols = _columns(X)
        self._check_n_features(len(cols))
        n = len(cols[0]) if cols else _n_rows(X)
        offs, o = [], 0
        for w in self._widths:
            offs.append(o); o += w
        rows = [[] for _ in range(n)]
        unknown_cols = set()
        for j, (c, cats) in enumerate(zip(cols, self.categories_)):
            idx = self._cat_index(cats); m = self._maps[j]; off = offs[j]
            for i, v in enumerate(c):
                k = idx.get(_norm_cat(v))
                if k is None:
                    if self.handle_unknown == 'error':
                        raise ValueError(f'Found unknown categories [{v!r}] in column {j} during transform')
                    if self.handle_unknown in ('infrequent_if_exist', 'warn') and self._infreq_pos[j] is not None:
                        rows[i].append(off + self._infreq_pos[j])
                    else:
                        unknown_cols.add(j)
                    continue
                s = m[k]
                if s is not None:
                    rows[i].append(off + s)
        if unknown_cols and self.handle_unknown == 'warn':
            import warnings
            warnings.warn(f'Found unknown categories in columns {sorted(unknown_cols)} during transform. These unknown categories '
                          'will be encoded as all zeros', UserWarning)
        data, ind, ptr = _array.array('d'), _array.array('i'), _array.array('q', [0])
        for r in rows:
            ind.extend(r); ptr.append(len(ind))
        data.frombytes(_array.array('d', [1.0]).tobytes() * len(ind))
        S = CSR(data, ind, ptr, (n, o))
        return S if self.sparse_output else S.toarray()

    def inverse_transform(self, X):
        M = _numeric(X)
        out = []
        for r in M.tolist():
            row, off = [], 0
            for j, cats in enumerate(self.categories_):
                w = self._widths[j]; seg = r[off:off + w]; off += w
                hit = [k for k, v in enumerate(seg) if v]
                if hit:
                    row.append(self._names[j][hit[0]])
                elif self.drop_idx_ is not None and self.drop_idx_[j] is not None:
                    row.append(cats[self.drop_idx_[j]])
                else:
                    row.append(None)
            out.append(row)
        return out

    def get_feature_names_out(self, input_features=None):
        names = self._input_names(input_features)
        out = []
        for f, cats in zip(names, self._names):
            for c in cats:
                out.append(self.feature_name_combiner(f, c) if callable(self.feature_name_combiner) else f'{f}_{_cat_str(c)}')
        return out


class OrdinalEncoder(_BaseEncoder):
    def __init__(self, *, categories='auto', dtype='float64', handle_unknown='error', unknown_value=None,
                 encoded_missing_value=_NAN, min_frequency=None, max_categories=None):
        self.categories = categories
        self.dtype = dtype
        self.handle_unknown = handle_unknown
        self.unknown_value = unknown_value
        self.encoded_missing_value = encoded_missing_value
        self.min_frequency = min_frequency
        self.max_categories = max_categories

    def fit(self, X, y=None):
        if self.handle_unknown == 'use_encoded_value' and self.unknown_value is None:
            raise TypeError("unknown_value should be an integer or np.nan when handle_unknown is 'use_encoded_value'")
        self._fit_categories(X)
        return self

    def transform(self, X):
        cols = _columns(X)
        self._check_n_features(len(cols))
        out = []
        for j, (c, cats) in enumerate(zip(cols, self.categories_)):
            idx = self._cat_index(cats); col = []
            for v in c:
                v = _norm_cat(v)
                if v is None:
                    col.append(float(self.encoded_missing_value)); continue
                k = idx.get(v)
                if k is None:
                    if self.handle_unknown == 'use_encoded_value':
                        col.append(float(self.unknown_value)); continue
                    raise ValueError(f'Found unknown categories [{v!r}] in column {j} during transform')
                col.append(float(k))
            out.append(col)
        return _from_columns(out, _n_rows(X))

    def inverse_transform(self, X):
        M = _numeric(X)
        return [[self.categories_[j][int(v)] if v == v and 0 <= v < len(self.categories_[j]) else None
                 for j, v in enumerate(r)] for r in M.tolist()]


class TargetEncoder(_BaseEncoder):
    """Mean-target encoding with empirical-Bayes shrinkage and cross fitting (continuous and binary targets)."""

    def __init__(self, categories='auto', target_type='auto', smooth='auto', cv=5, shuffle=True, random_state=None):
        self.categories = categories
        self.target_type = target_type
        self.smooth = smooth
        self.cv = cv
        self.shuffle = shuffle
        self.random_state = random_state

    def _encode_fit(self, cols, y):
        ym = sum(y) / len(y)
        yv = sum((v - ym) ** 2 for v in y) / len(y)
        enc = []
        for c in cols:
            s, k, ss = {}, {}, {}
            for v, t in zip(c, y):
                v = _norm_cat(v)
                s[v] = s.get(v, 0.0) + t; k[v] = k.get(v, 0) + 1; ss[v] = ss.get(v, 0.0) + t * t
            e = {}
            for v in s:
                mean = s[v] / k[v]
                if self.smooth == 'auto':
                    var = ss[v] / k[v] - mean * mean
                    den = k[v] * yv + var
                    lam = k[v] * yv / den if den > 0 else 1.0
                    e[v] = lam * mean + (1 - lam) * ym
                else:
                    e[v] = (s[v] + self.smooth * ym) / (k[v] + self.smooth)
            enc.append(e)
        return enc, ym

    def fit(self, X, y):
        self.fit_transform(X, y)
        return self

    def fit_transform(self, X, y):
        from vectorphile.ml.model_selection import KFold
        cols = self._fit_categories(X)
        y = [float(v) for v in _list1d(y)]
        self.encodings_, self.target_mean_ = self._encode_fit(cols, y)
        n = len(y); out = [[0.0] * n for _ in cols]
        cv = KFold(self.cv, shuffle=self.shuffle, random_state=self.random_state if self.shuffle else None)
        for tr, te in cv.split(list(range(n))):
            enc, ym = self._encode_fit([[c[i] for i in tr] for c in cols], [y[i] for i in tr])
            for j, c in enumerate(cols):
                for i in te:
                    out[j][i] = enc[j].get(_norm_cat(c[i]), ym)
        return _from_columns(out, n)

    def transform(self, X):
        return _from_columns([[e.get(_norm_cat(v), self.target_mean_) for v in c] for c, e in zip(_columns(X), self.encodings_)],
                             _n_rows(X))


# ---------------------------------------------------------------- function transformer
def _identity(X):
    return X


class FunctionTransformer(_TransformerMixin, BaseEstimator):
    def __init__(self, func=None, inverse_func=None, *, validate=False, accept_sparse=False, check_inverse=True,
                 feature_names_out=None, kw_args=None, inv_kw_args=None):
        self.func = func
        self.inverse_func = inverse_func
        self.validate = validate
        self.accept_sparse = accept_sparse
        self.check_inverse = check_inverse
        self.feature_names_out = feature_names_out
        self.kw_args = kw_args
        self.inv_kw_args = inv_kw_args

    def fit(self, X, y=None):
        names = _feature_names(X)
        if names is not None:
            self.feature_names_in_ = names
        shape = getattr(X, 'shape', None)
        if shape is not None and len(shape) > 1:
            self.n_features_in_ = shape[1]
        return self

    def transform(self, X):
        if self.validate:
            X = _numeric(X)
        return (self.func or _identity)(X, **(self.kw_args or {}))

    def inverse_transform(self, X):
        return (self.inverse_func or _identity)(X, **(self.inv_kw_args or {}))

    def get_feature_names_out(self, input_features=None):
        if self.feature_names_out is None:
            raise AttributeError('This FunctionTransformer has no get_feature_names_out: set feature_names_out.')
        names = self._input_names(input_features)
        if self.feature_names_out == 'one-to-one':
            return names
        return list(self.feature_names_out(self, names))


# ---------------------------------------------------------------- polynomial features
class PolynomialFeatures(_TransformerMixin, BaseEstimator):
    def __init__(self, degree=2, *, interaction_only=False, include_bias=True, order='C'):
        self.degree = degree
        self.interaction_only = interaction_only
        self.include_bias = include_bias
        self.order = order

    def _combos(self, p):
        lo, hi = self.degree if isinstance(self.degree, tuple) else (0, self.degree)
        comb = itertools.combinations if self.interaction_only else itertools.combinations_with_replacement
        out = [()] if self.include_bias else []
        for d in range(max(1, lo), hi + 1):
            out.extend(comb(range(p), d))
        return out

    def fit(self, X, y=None):
        M = _numeric(X)
        self._set_n_features(X, M.p)
        self._c = self._combos(M.p)
        self.n_output_features_ = len(self._c)
        self.powers_ = [[c.count(j) for j in range(M.p)] for c in self._c]
        return self

    def transform(self, X):
        M = _numeric(X)
        self._check_n_features(M.p)
        out = _array.array('d'); f = M.flat(); p = M.p
        for i in range(M.n):
            r = f[i * p:(i + 1) * p]
            for c in self._c:
                v = 1.0
                for j in c:
                    v *= r[j]
                out.append(v)
        return _mat(out, M.n, len(self._c))

    def get_feature_names_out(self, input_features=None):
        names = self._input_names(input_features)
        out = []
        for pw in self.powers_:
            terms = [(names[j] if k == 1 else f'{names[j]}^{k}') for j, k in enumerate(pw) if k]
            out.append(' '.join(terms) if terms else '1')
        return out


# ---------------------------------------------------------------- discretizer
class KBinsDiscretizer(_TransformerMixin, BaseEstimator):
    def __init__(self, n_bins=5, *, encode='onehot', strategy='quantile', quantile_method='linear', dtype=None,
                 subsample=200000, random_state=None):
        self.n_bins = n_bins
        self.encode = encode
        self.strategy = strategy
        self.quantile_method = quantile_method
        self.dtype = dtype
        self.subsample = subsample
        self.random_state = random_state

    def fit(self, X, y=None, sample_weight=None):
        M = _numeric(X)
        self._set_n_features(X, M.p)
        nb = [self.n_bins] * M.p if isinstance(self.n_bins, int) else list(self.n_bins)
        _, _, _, mn, mx = _colstats(M)
        edges = []
        for j in range(M.p):
            k = nb[j]
            if mn[j] == mx[j]:
                edges.append([-math.inf, math.inf]); nb[j] = 1; continue
            if self.strategy == 'uniform':
                e = [mn[j] + (mx[j] - mn[j]) * t / k for t in range(k + 1)]
            elif self.strategy == 'quantile':
                e = _quantiles(_from_columns([M.column(j)]), [t / k for t in range(k + 1)])[0]
            elif self.strategy == 'kmeans':
                from vectorphile.ml.cluster import KMeans
                init = [[mn[j] + (mx[j] - mn[j]) * (t + 0.5) / k] for t in range(k)]
                km = KMeans(n_clusters=k, init=init, n_init=1).fit([[v] for v in M.column(j)])
                cs = sorted(c[0] for c in km.cluster_centers_)
                e = [mn[j]] + [(a + b) / 2 for a, b in zip(cs, cs[1:])] + [mx[j]]
            else:
                raise ValueError(f"strategy must be 'uniform', 'quantile' or 'kmeans', got {self.strategy!r}")
            if self.strategy in ('quantile', 'kmeans'):
                e = [e[0]] + [b for a, b in zip(e, e[1:]) if b - a > 1e-8]
                nb[j] = len(e) - 1
            edges.append(e)
        self.bin_edges_ = edges
        self.n_bins_ = nb
        if self.encode != 'ordinal':
            self._ohe = OneHotEncoder(categories=[list(range(b)) for b in nb], sparse_output=self.encode == 'onehot')
            self._ohe.fit([[0] * M.p])
        return self

    def transform(self, X):
        M = _numeric(X)
        self._check_n_features(M.p)
        cols = []
        for j in range(M.p):
            inner, last = self.bin_edges_[j][1:-1], self.n_bins_[j] - 1
            cols.append([float(min(bisect.bisect_right(inner, v), last)) for v in M.column(j)])
        O = _from_columns(cols, M.n)
        if self.encode == 'ordinal':
            return O
        return self._ohe.transform([[int(v) for v in r] for r in O.tolist()])

    def inverse_transform(self, X):
        M = _numeric(X)
        return Matrix([[(self.bin_edges_[j][int(v)] + self.bin_edges_[j][int(v) + 1]) / 2 for j, v in enumerate(r)] for r in M.tolist()])


# ---------------------------------------------------------------- power and quantile transforms
def _yeo_johnson(x, lmb):
    if x >= 0:
        return math.log1p(x) if abs(lmb) < 1e-19 else ((x + 1) ** lmb - 1) / lmb
    return -math.log1p(-x) if abs(lmb - 2) < 1e-19 else -((-x + 1) ** (2 - lmb) - 1) / (2 - lmb)


def _yeo_johnson_inv(x, lmb):
    if x >= 0:
        return math.expm1(x) if abs(lmb) < 1e-19 else (x * lmb + 1) ** (1 / lmb) - 1
    return -math.expm1(-x) if abs(lmb - 2) < 1e-19 else 1 - (-(2 - lmb) * x + 1) ** (1 / (2 - lmb))


def _box_cox(x, lmb):
    return math.log(x) if lmb == 0 else (x ** lmb - 1) / lmb


class PowerTransformer(_TransformerMixin, BaseEstimator):
    def __init__(self, method='yeo-johnson', *, standardize=True, copy=True):
        self.method = method
        self.standardize = standardize
        self.copy = copy

    def _nll(self, col, lmb):
        n = len(col)
        if self.method == 'box-cox':
            t = [_box_cox(v, lmb) for v in col]
            extra = (lmb - 1) * sum(math.log(v) for v in col)
        else:
            t = [_yeo_johnson(v, lmb) for v in col]
            extra = (lmb - 1) * sum(math.copysign(1, v) * math.log1p(abs(v)) for v in col)
        m = sum(t) / n
        var = sum((v - m) ** 2 for v in t) / n
        if not var > 0:
            return math.inf
        return n / 2 * math.log(var) - extra

    def fit(self, X, y=None):
        self._fit(X)
        return self

    def fit_transform(self, X, y=None):
        return self._fit(X)

    def _fit(self, X):
        from vectorphile.ml.distributions import _brent_min
        if self.method not in ('yeo-johnson', 'box-cox'):
            raise ValueError(f"'method' must be one of ('box-cox', 'yeo-johnson'), got {self.method} instead.")
        M = _numeric(X)
        self._set_n_features(X, M.p)
        lambdas = []
        for j in range(M.p):
            col = [v for v in M.column(j) if v == v]
            if self.method == 'box-cox' and any(v <= 0 for v in col):
                raise ValueError('The Box-Cox transformation can only be applied to strictly positive data')
            if not col or max(col) == min(col):
                lambdas.append(1.0); continue
            lambdas.append(_brent_min(lambda l, c=col: self._nll(c, l)))
        self.lambdas_ = lambdas
        T = self._apply(M)
        if self.standardize:
            self._scaler = StandardScaler().fit(T)
            T = self._scaler.transform(T)
        return T

    def _apply(self, M):
        f = _box_cox if self.method == 'box-cox' else _yeo_johnson
        return _from_columns([[f(v, self.lambdas_[j]) if v == v else _NAN for v in M.column(j)] for j in range(M.p)], M.n)

    def transform(self, X):
        M = _numeric(X)
        self._check_n_features(M.p)
        T = self._apply(M)
        return self._scaler.transform(T) if self.standardize else T

    def inverse_transform(self, X):
        M = _numeric(X)
        if self.standardize:
            M = self._scaler.inverse_transform(M)
        if self.method == 'box-cox':
            def inv(v, l):
                return math.exp(v) if l == 0 else (v * l + 1) ** (1 / l)
        else:
            inv = _yeo_johnson_inv
        return _from_columns([[inv(v, self.lambdas_[j]) for v in M.column(j)] for j in range(M.p)], M.n)


def power_transform(X, method='yeo-johnson', *, standardize=True, copy=True):
    return PowerTransformer(method=method, standardize=standardize).fit_transform(X)


def _interp(x, xp, fp):
    """numpy.interp for increasing xp"""
    if x <= xp[0]:
        return fp[0]
    if x >= xp[-1]:
        return fp[-1]
    i = bisect.bisect_right(xp, x) - 1
    if xp[i + 1] == xp[i]:
        return fp[i + 1]
    return fp[i] + (fp[i + 1] - fp[i]) * (x - xp[i]) / (xp[i + 1] - xp[i])


class QuantileTransformer(_TransformerMixin, BaseEstimator):
    def __init__(self, *, n_quantiles=1000, output_distribution='uniform', ignore_implicit_zeros=False, subsample=10000,
                 random_state=None, copy=True):
        self.n_quantiles = n_quantiles
        self.output_distribution = output_distribution
        self.ignore_implicit_zeros = ignore_implicit_zeros
        self.subsample = subsample
        self.random_state = random_state
        self.copy = copy

    def fit(self, X, y=None):
        M = _numeric(X)
        self._set_n_features(X, M.p)
        nq = max(1, min(self.n_quantiles, M.n))
        self.n_quantiles_ = nq
        self.references_ = [t / (nq - 1) if nq > 1 else 0.0 for t in range(nq)]
        if self.subsample is not None and M.n > self.subsample:
            import random
            M = M.take(sorted(random.Random(self.random_state).sample(range(M.n), self.subsample)))
        q = _quantiles(M, self.references_, method=1)      # numpy's averaged_inverted_cdf, as scikit-learn uses
        for c in q:                      # monotone, as numpy.maximum.accumulate
            for t in range(1, len(c)):
                if c[t] < c[t - 1]:
                    c[t] = c[t - 1]
        self._q = q
        self.quantiles_ = [list(r) for r in zip(*q)]
        return self

    def _col(self, vals, j, inverse=False):
        from vectorphile.ml.distributions import _ndtr, _ndtri
        q, ref = self._q[j], self.references_
        nq_rev, nref_rev = [-x for x in q[::-1]], [-r for r in ref[::-1]]
        lo, hi = q[0], q[-1]
        out = []
        for v in vals:
            if v != v:
                out.append(v); continue
            if inverse:
                if self.output_distribution == 'normal':
                    v = _ndtr(v)
                out.append(_interp(v, ref, q)); continue
            if v <= lo:
                t = 0.0
            elif v >= hi:
                t = 1.0
            else:   # the average of forward and backward interpolation treats repeated quantiles as scikit-learn does
                t = 0.5 * (_interp(v, q, ref) - _interp(-v, nq_rev, nref_rev))
            if self.output_distribution == 'normal':
                t = _ndtri(min(max(t, 1e-7), 1 - 1e-7))
            out.append(t)
        return out

    def transform(self, X):
        M = _numeric(X)
        self._check_n_features(M.p)
        return _from_columns([self._col(M.column(j), j) for j in range(M.p)], M.n)

    def inverse_transform(self, X):
        M = _numeric(X)
        return _from_columns([self._col(M.column(j), j, inverse=True) for j in range(M.p)], M.n)


def quantile_transform(X, *, axis=0, n_quantiles=1000, output_distribution='uniform', ignore_implicit_zeros=False,
                       subsample=100000, random_state=None, copy=True):
    return QuantileTransformer(n_quantiles=n_quantiles, output_distribution=output_distribution, subsample=subsample,
                               random_state=random_state).fit_transform(X)


def add_dummy_feature(X, value=1.0):
    return Matrix([[value] + r for r in _numeric(X).tolist()])


__all__ = ['StandardScaler', 'MinMaxScaler', 'MaxAbsScaler', 'RobustScaler', 'Normalizer', 'Binarizer', 'LabelEncoder',
           'LabelBinarizer', 'MultiLabelBinarizer', 'OneHotEncoder', 'OrdinalEncoder', 'TargetEncoder', 'FunctionTransformer',
           'PolynomialFeatures', 'KBinsDiscretizer', 'PowerTransformer', 'QuantileTransformer', 'scale', 'minmax_scale',
           'robust_scale', 'maxabs_scale', 'normalize', 'binarize', 'label_binarize', 'power_transform', 'quantile_transform',
           'add_dummy_feature']
