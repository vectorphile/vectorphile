"""ColumnTransformer, make_column_transformer, make_column_selector and TransformedTargetRegressor (scikit-learn semantics).

Columns may be chosen by name (a string gives the transformer a 1-D column, as text vectorizers expect; a list gives a
2-D frame), by position, slice, boolean mask or a callable. Frames are duck-typed: anything with .columns and .iloc
(pandas), a dict of columns, numpy arrays, vectorphile Matrix or lists of rows. Outputs are stacked into a dense Matrix,
or a CSR when sparse parts make the result sparser than sparse_threshold.
"""
import re
from concurrent.futures import ThreadPoolExecutor

from vectorphile.ml._base import BaseEstimator, clone
from vectorphile.ml.pipeline import Bunch, _hstack, _workers, _name_estimators
from vectorphile.ml.tree import Matrix


def _is_frame(X):
    return hasattr(X, 'columns') and hasattr(X, 'iloc')


def _all_columns(X):
    if _is_frame(X):
        return list(X.columns)
    if isinstance(X, dict):
        return list(X.keys())
    return None


def _n_features(X):
    if _is_frame(X) or isinstance(X, dict):
        return len(_all_columns(X))
    if hasattr(X, 'shape'):
        return X.shape[1]
    return len(X[0]) if len(X) else 0


def _resolve(X, key):
    """the column key as (list of positions, scalar?)"""
    names = _all_columns(X)
    if callable(key):
        key = key(X)
    if isinstance(key, str):
        if names is None:
            raise ValueError('Specifying the columns using strings is only supported for dataframes.')
        return [names.index(key)], True
    if isinstance(key, int) and not isinstance(key, bool):
        return [key], True
    if isinstance(key, slice):
        if names is not None and (isinstance(key.start, str) or isinstance(key.stop, str)):
            a = names.index(key.start) if key.start is not None else 0
            b = names.index(key.stop) + 1 if key.stop is not None else len(names)
            return list(range(a, b)), False
        return list(range(*key.indices(_n_features(X)))), False
    key = list(key.tolist() if hasattr(key, 'tolist') else key)
    if not key:
        return [], False
    if all(isinstance(k, bool) for k in key):
        return [i for i, b in enumerate(key) if b], False
    if all(isinstance(k, str) for k in key):
        if names is None:
            raise ValueError('Specifying the columns using strings is only supported for dataframes.')
        missing = [k for k in key if k not in names]
        if missing:
            raise ValueError(f'A given column is not a column of the dataframe: {missing}')
        return [names.index(k) for k in key], False
    return [int(k) for k in key], False


def _select(X, idx, scalar):
    if _is_frame(X):
        return X.iloc[:, idx[0]] if scalar else X.iloc[:, idx]
    if isinstance(X, dict):
        names = list(X.keys())
        return X[names[idx[0]]] if scalar else {names[i]: X[names[i]] for i in idx}
    if isinstance(X, Matrix):
        return X.column(idx[0]) if scalar else X[:, idx]
    if hasattr(X, 'shape') and hasattr(X, 'ndim'):           # numpy arrays
        return X[:, idx[0]] if scalar else X[:, idx]
    rows = X
    return [r[idx[0]] for r in rows] if scalar else [[r[i] for i in idx] for r in rows]


class make_column_selector:
    def __init__(self, pattern=None, *, dtype_include=None, dtype_exclude=None):
        self.pattern = pattern
        self.dtype_include = dtype_include
        self.dtype_exclude = dtype_exclude

    @staticmethod
    def _kind_match(dtype, spec):
        specs = spec if isinstance(spec, (list, tuple)) else [spec]
        kind = getattr(dtype, 'kind', 'O')
        for s in specs:
            name = s if isinstance(s, str) else getattr(s, '__name__', str(s))
            if name in ('number', 'numeric') and kind in 'iufcb' and kind != 'b':
                return True
            if name in ('object', 'O', 'str') and kind in 'OSU':
                return True
            if name in ('category',) and str(dtype) == 'category':
                return True
            if name in ('bool',) and kind == 'b':
                return True
            if name in ('float', 'float64', 'floating') and kind == 'f':
                return True
            if name in ('int', 'int64', 'integer') and kind in 'iu':
                return True
            if name == str(dtype):
                return True
        return False

    def __call__(self, df):
        if not _is_frame(df):
            raise ValueError('make_column_selector can only be applied to pandas dataframes')
        cols = []
        dtypes = getattr(df, 'dtypes', None)
        for c in df.columns:
            dt = dtypes[c] if dtypes is not None else None
            if self.dtype_include is not None and not self._kind_match(dt, self.dtype_include):
                continue
            if self.dtype_exclude is not None and self._kind_match(dt, self.dtype_exclude):
                continue
            if self.pattern is not None and not re.search(self.pattern, str(c)):
                continue
            cols.append(c)
        return cols


class ColumnTransformer(BaseEstimator):
    def __init__(self, transformers, *, remainder='drop', sparse_threshold=0.3, n_jobs=None, transformer_weights=None,
                 verbose=False, verbose_feature_names_out=True, force_int_remainder_cols='deprecated'):
        self.transformers = transformers
        self.remainder = remainder
        self.sparse_threshold = sparse_threshold
        self.n_jobs = n_jobs
        self.transformer_weights = transformer_weights
        self.verbose = verbose
        self.verbose_feature_names_out = verbose_feature_names_out
        self.force_int_remainder_cols = force_int_remainder_cols

    # ------------------------------------------------------------ parameters
    def get_params(self, deep=True):
        out = {k: getattr(self, k) for k in ('transformers', 'remainder', 'sparse_threshold', 'n_jobs', 'transformer_weights',
                                              'verbose', 'verbose_feature_names_out', 'force_int_remainder_cols')}
        if deep:
            for name, t, _ in self.transformers:
                out[name] = t
                if hasattr(t, 'get_params') and not isinstance(t, type):
                    for k, v in t.get_params(deep=True).items():
                        out[f'{name}__{k}'] = v
            if hasattr(self.remainder, 'get_params'):
                for k, v in self.remainder.get_params(deep=True).items():
                    out[f'remainder__{k}'] = v
        return out

    def set_params(self, **params):
        if 'transformers' in params:
            self.transformers = params.pop('transformers')
        names = [n for n, _, _ in self.transformers]
        for k, v in params.items():
            if k in names:
                self.transformers = [(n, v if n == k else t, c) for n, t, c in self.transformers]
            elif '__' in k:
                head, rest = k.split('__', 1)
                target = self.remainder if head == 'remainder' else {n: t for n, t, _ in self.transformers}[head]
                target.set_params(**{rest: v})
            else:
                setattr(self, k, v)
        return self

    # ------------------------------------------------------------ fitting
    def _plan(self, X):
        p = _n_features(X)
        used = set()
        plan = []
        for name, t, cols in self.transformers:
            idx, scalar = _resolve(X, cols)
            if callable(cols):
                names = _all_columns(X)
                cols = [names[i] for i in idx] if names is not None else idx
            used.update(idx)
            plan.append((name, t, cols, idx, scalar))
        rest = [j for j in range(p) if j not in used]
        if self.remainder != 'drop' and rest:
            names = _all_columns(X)
            plan.append(('remainder', self.remainder, [names[j] for j in rest] if names is not None else rest, rest, False))
        self._remainder_cols = rest
        return plan

    def _run(self, X, y, plan, fit):
        def one(item):
            name, t, cols, idx, scalar = item
            if t == 'drop' or not idx and not scalar:
                return None
            part = _select(X, idx, scalar)
            if t == 'passthrough':
                return part if not scalar else [[v] for v in part]
            if fit:
                return t.fit_transform(part, y) if hasattr(t, 'fit_transform') else t.fit(part, y).transform(part)
            return t.transform(part)
        w = _workers(self.n_jobs, len(plan))
        if w > 1:
            with ThreadPoolExecutor(w) as ex:
                return list(ex.map(one, plan))
        return [one(it) for it in plan]

    def _weight(self, name, out):
        w = (self.transformer_weights or {}).get(name)
        if w is None or w == 1 or out is None:
            return out
        from vectorphile.ml.pipeline import FeatureUnion
        fu = FeatureUnion([], transformer_weights={name: w})
        return fu._weight(name, out)

    def fit(self, X, y=None, **params):
        self.fit_transform(X, y, **params)
        return self

    def fit_transform(self, X, y=None, **params):
        names = _all_columns(X)
        self.n_features_in_ = _n_features(X)
        if names is not None and all(isinstance(c, str) for c in names):
            self.feature_names_in_ = list(names)
        plan = []
        for name, t, cols, idx, scalar in self._plan(X):
            plan.append((name, t if t in ('drop', 'passthrough') else clone(t), cols, idx, scalar))
        outs = self._run(X, y, plan, fit=True)
        self.transformers_ = []
        self._outputs = []
        widths = []
        for (name, t, cols, idx, scalar), o in zip(plan, outs):
            self.transformers_.append((name, t, cols))
            if o is not None:
                o = self._weight(name, o)
                self._outputs.append(name)
            widths.append(0 if o is None else (o.shape[1] if hasattr(o, 'shape') and len(o.shape) > 1 else
                                                (len(o[0]) if isinstance(o, list) and o and isinstance(o[0], (list, tuple)) else 1)))
        if self.remainder == 'drop' and self._remainder_cols:
            rc = self._remainder_cols
            self.transformers_.append(('remainder', 'drop', [names[j] for j in rc] if names is not None else rc))
        blocks = [self._weight(n, o) for (n, *_), o in zip(plan, outs) if o is not None]
        if not blocks:
            self.sparse_output_ = False
            self.output_indices_ = {name: slice(0, 0) for name, _, _ in self.transformers_}
            return Matrix([[] for _ in range(_n_rows(X))]) if _n_rows(X) else Matrix.__new__(Matrix)
        res = _hstack(blocks, sparse_threshold=self.sparse_threshold)
        from vectorphile.ml._sparse import CSR
        self.sparse_output_ = isinstance(res, CSR)
        off = 0
        self.output_indices_ = {}
        for (name, *_), wd in zip(plan, widths):
            self.output_indices_[name] = slice(off, off + wd); off += wd
        if 'remainder' not in self.output_indices_:
            self.output_indices_['remainder'] = slice(off, off)
        self._fit_plan = [(n, t, c, i, s) for (n, _, c, i, s), (_, t, _) in zip(plan, self.transformers_)]
        return res

    def transform(self, X, **params):
        names = _all_columns(X)
        if hasattr(self, 'feature_names_in_') and names is not None:
            miss = [c for c in self.feature_names_in_ if c not in names]
            if miss:
                raise ValueError(f'columns are missing: {set(miss)}')
        plan = []
        for name, t, cols, idx, scalar in self._fit_plan:
            if names is not None and hasattr(self, 'feature_names_in_'):      # frames: find the columns by name again
                if name == 'remainder':
                    idx = [names.index(c) for c in cols]
                elif not callable(cols):
                    idx, scalar = _resolve(X, cols)
            plan.append((name, t, cols, idx, scalar))
        outs = self._run(X, None, plan, fit=False)
        blocks = [self._weight(n, o) for (n, *_), o in zip(plan, outs) if o is not None]
        if not blocks:
            return Matrix([[] for _ in range(_n_rows(X))])
        return _hstack(blocks, force_sparse=self.sparse_output_)

    # ------------------------------------------------------------ access
    @property
    def named_transformers_(self):
        return Bunch(**{n: t for n, t, _ in self.transformers_})

    def get_feature_names_out(self, input_features=None):
        out = []
        in_names = self._input_names(input_features)
        for name, t, cols in self.transformers_:
            if t == 'drop' or name not in self.output_indices_ or self.output_indices_[name].stop == self.output_indices_[name].start:
                continue
            idx, scalar = (_resolve_names(in_names, cols))
            sub = [in_names[i] for i in idx]
            if t == 'passthrough':
                feats = sub
            elif hasattr(t, 'get_feature_names_out'):
                try:
                    feats = list(t.get_feature_names_out(sub))
                except TypeError:
                    feats = list(t.get_feature_names_out())
            else:
                raise AttributeError(f'Transformer {name} (type {type(t).__name__}) does not provide get_feature_names_out.')
            out += [f'{name}__{f}' for f in feats] if self.verbose_feature_names_out else feats
        return out

    def _input_names(self, input_features=None):
        if input_features is not None:
            return list(input_features)
        if hasattr(self, 'feature_names_in_'):
            return list(self.feature_names_in_)
        return [f'x{i}' for i in range(self.n_features_in_)]


def _resolve_names(names, cols):
    if isinstance(cols, str):
        return [names.index(cols)], True
    if isinstance(cols, int):
        return [cols], True
    if isinstance(cols, slice):
        return list(range(*cols.indices(len(names)))), False
    cols = list(cols)
    if cols and all(isinstance(c, bool) for c in cols):
        return [i for i, b in enumerate(cols) if b], False
    return [names.index(c) if isinstance(c, str) else int(c) for c in cols], False


def _n_rows(X):
    if _is_frame(X) or hasattr(X, 'shape'):
        return X.shape[0]
    if isinstance(X, dict):
        return len(next(iter(X.values()))) if X else 0
    return len(X)


def make_column_transformer(*transformers, remainder='drop', sparse_threshold=0.3, n_jobs=None, verbose=False,
                            verbose_feature_names_out=True, force_int_remainder_cols='deprecated'):
    named = _name_estimators([t for t, _ in transformers])
    return ColumnTransformer([(n, t, c) for (n, t), (_, c) in zip(named, transformers)], remainder=remainder,
                             sparse_threshold=sparse_threshold, n_jobs=n_jobs, verbose=verbose,
                             verbose_feature_names_out=verbose_feature_names_out)


class TransformedTargetRegressor(BaseEstimator):
    _estimator_type = 'regressor'

    def __init__(self, regressor=None, *, transformer=None, func=None, inverse_func=None, check_inverse=True):
        self.regressor = regressor
        self.transformer = transformer
        self.func = func
        self.inverse_func = inverse_func
        self.check_inverse = check_inverse

    def _fwd(self, y, fit):
        col = [[float(v)] for v in (y.tolist() if hasattr(y, 'tolist') else y)]
        if self.transformer is not None:
            if fit:
                self.transformer_ = clone(self.transformer).fit(col)
            return [r[0] for r in self.transformer_.transform(col).tolist()]
        if self.func is not None:
            return [float(self.func(v[0])) for v in col]
        return [v[0] for v in col]

    def _inv(self, pred):
        pred = list(pred.tolist() if hasattr(pred, 'tolist') else pred)
        if self.transformer is not None:
            return [r[0] for r in self.transformer_.inverse_transform([[v] for v in pred]).tolist()]
        if self.inverse_func is not None:
            return [float(self.inverse_func(v)) for v in pred]
        return pred

    def fit(self, X, y, **fit_params):
        from vectorphile.ml.linear_model import LinearRegression
        self.regressor_ = clone(self.regressor) if self.regressor is not None else LinearRegression()
        self.regressor_.fit(X, self._fwd(y, True), **fit_params)
        if hasattr(self.regressor_, 'n_features_in_'):
            self.n_features_in_ = self.regressor_.n_features_in_
        return self

    def predict(self, X, **params):
        return self._inv(self.regressor_.predict(X, **params))

    def score(self, X, y, sample_weight=None):
        from vectorphile.ml.metrics import r2_score
        return r2_score(y, self.predict(X), sample_weight=sample_weight)


__all__ = ['ColumnTransformer', 'make_column_transformer', 'make_column_selector', 'TransformedTargetRegressor']
