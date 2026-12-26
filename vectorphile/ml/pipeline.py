"""Pipeline and FeatureUnion with scikit-learn's semantics (ColumnTransformer lives in vectorphile.ml.compose).

Pipeline: named steps, 'passthrough' / None steps, step__param routing for fit parameters, nested get_params /
set_params (so searches can tune model__C), slicing, methods present only when the final step has them (hasattr works),
classes_, feature names, and fit_transform / fit_predict shortcuts. FeatureUnion: parallel transformers whose outputs are
stacked side by side (dense Matrix, or CSR when any part is sparse), with weights.
"""
import array as _array
from concurrent.futures import ThreadPoolExecutor

from vectorphile.ml._base import BaseEstimator, _available_if, clone
from vectorphile.ml._sparse import CSR, issparse, hstack as _sp_hstack
from vectorphile.ml.tree import Matrix


class Bunch(dict):
    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError:
            raise AttributeError(k)

    def __setattr__(self, k, v):
        self[k] = v

    def __dir__(self):
        return list(self.keys())

    def __getstate__(self):
        return dict(self)

    def __setstate__(self, s):
        self.update(s)


def _is_skip(est):
    return est is None or (isinstance(est, str) and est == 'passthrough')


def _final_has(attr):
    def check(self):
        est = self._final_estimator
        return (not _is_skip(est) and hasattr(est, attr)) if attr not in ('transform', 'inverse_transform') else \
            (_is_skip(est) or hasattr(est, attr))
    return check


def _route(steps, params):
    """'step__param' fit parameters -> {step: {param: value}}"""
    out = {name: {} for name, _ in steps}
    for k, v in params.items():
        if '__' not in k:
            raise ValueError(f'Pipeline.fit does not accept the {k} parameter. You can pass parameters to specific steps of your '
                             f'pipeline using the stepname__parameter format, e.g. `Pipeline.fit(X, y, logisticregression__sample_weight=sample_weight)`.')
        step, p = k.split('__', 1)
        out.setdefault(step, {})[p] = v
    return out


class Pipeline(BaseEstimator):
    def __init__(self, steps, *, transform_input=None, memory=None, verbose=False):
        self.steps = steps
        self.transform_input = transform_input
        self.memory = memory
        self.verbose = verbose

    # ------------------------------------------------------------ parameters
    def _validate_steps(self):
        names = [n for n, _ in self.steps]
        if len(set(names)) != len(names):
            raise ValueError(f'Names provided are not unique: {names!r}')
        for n in names:
            if '__' in n:
                raise ValueError(f'Estimator names must not contain __: got {n!r}')
        for n, t in self.steps[:-1]:
            if _is_skip(t):
                continue
            if not (hasattr(t, 'fit') or hasattr(t, 'fit_transform')) or not hasattr(t, 'transform'):
                raise TypeError(f"All intermediate steps should be transformers and implement fit and transform or be the string "
                                f"'passthrough' '{t!r}' (type {type(t)}) doesn't")

    def get_params(self, deep=True):
        out = {'steps': self.steps, 'transform_input': self.transform_input, 'memory': self.memory, 'verbose': self.verbose}
        if not deep:
            return out
        for name, est in self.steps:
            out[name] = est
            if hasattr(est, 'get_params') and not isinstance(est, type):
                for k, v in est.get_params(deep=True).items():
                    out[f'{name}__{k}'] = v
        return out

    def set_params(self, **params):
        if 'steps' in params:
            self.steps = params.pop('steps')
        names = [n for n, _ in self.steps]
        nested = {}
        for k, v in params.items():
            if k in names:
                self.steps = [(n, v if n == k else e) for n, e in self.steps]
            elif '__' in k:
                head, rest = k.split('__', 1)
                nested.setdefault(head, {})[rest] = v
            elif k in ('memory', 'verbose', 'transform_input'):
                setattr(self, k, v)
            else:
                raise ValueError(f'Invalid parameter {k!r} for estimator {self}. Valid parameters are: {sorted(self.get_params())!r}.')
        for head, sub in nested.items():
            if head not in names:
                raise ValueError(f'Invalid parameter {head!r} for estimator {self}.')
            dict(self.steps)[head].set_params(**sub)
        return self

    # ------------------------------------------------------------ access
    @property
    def named_steps(self):
        return Bunch(**dict(self.steps))

    @property
    def _final_estimator(self):
        return self.steps[-1][1]

    @property
    def _estimator_type(self):
        return getattr(self._final_estimator, '_estimator_type', None)

    def __len__(self):
        return len(self.steps)

    def __getitem__(self, ind):
        if isinstance(ind, slice):
            if ind.step not in (None, 1):
                raise ValueError('Pipeline slicing only supports a step of 1')
            return type(self)(self.steps[ind], memory=self.memory, verbose=self.verbose)
        if isinstance(ind, str):
            return dict(self.steps)[ind]
        return self.steps[ind][1]

    @property
    def classes_(self):
        return self._final_estimator.classes_

    @property
    def n_features_in_(self):
        return self.steps[0][1].n_features_in_

    @property
    def feature_names_in_(self):
        return self.steps[0][1].feature_names_in_

    def __sklearn_is_fitted__(self):
        est = self._final_estimator
        return _is_skip(est) or any(k.endswith('_') and not k.startswith('_') for k in vars(est))

    # ------------------------------------------------------------ fitting
    def _fit_transforms(self, X, y, routed):
        Xt = X
        for i, (name, t) in enumerate(self.steps[:-1]):
            if _is_skip(t):
                continue
            prm = routed.get(name, {})
            if hasattr(t, 'fit_transform'):
                Xt = t.fit_transform(Xt, y, **prm)
            else:
                Xt = t.fit(Xt, y, **prm).transform(Xt)
        return Xt

    def fit(self, X, y=None, **params):
        self._validate_steps()
        routed = _route(self.steps, params)
        Xt = self._fit_transforms(X, y, routed)
        name, est = self.steps[-1]
        if not _is_skip(est):
            est.fit(Xt, y, **routed.get(name, {}))
        return self

    def fit_transform(self, X, y=None, **params):
        self._validate_steps()
        routed = _route(self.steps, params)
        Xt = self._fit_transforms(X, y, routed)
        name, est = self.steps[-1]
        if _is_skip(est):
            return Xt
        if hasattr(est, 'fit_transform'):
            return est.fit_transform(Xt, y, **routed.get(name, {}))
        return est.fit(Xt, y, **routed.get(name, {})).transform(Xt)

    @_available_if(_final_has('fit_predict'))
    def fit_predict(self, X, y=None, **params):
        self._validate_steps()
        routed = _route(self.steps, params)
        Xt = self._fit_transforms(X, y, routed)
        name, est = self.steps[-1]
        return est.fit_predict(Xt, y, **routed.get(name, {}))

    def _transform_head(self, X):
        Xt = X
        for _, t in self.steps[:-1]:
            if not _is_skip(t):
                Xt = t.transform(Xt)
        return Xt

    # ------------------------------------------------------------ prediction
    @_available_if(_final_has('predict'))
    def predict(self, X, **params):
        return self._final_estimator.predict(self._transform_head(X), **params)

    @_available_if(_final_has('predict_proba'))
    def predict_proba(self, X, **params):
        return self._final_estimator.predict_proba(self._transform_head(X), **params)

    @_available_if(_final_has('predict_log_proba'))
    def predict_log_proba(self, X, **params):
        return self._final_estimator.predict_log_proba(self._transform_head(X), **params)

    @_available_if(_final_has('decision_function'))
    def decision_function(self, X, **params):
        return self._final_estimator.decision_function(self._transform_head(X), **params)

    @_available_if(_final_has('score_samples'))
    def score_samples(self, X):
        return self._final_estimator.score_samples(self._transform_head(X))

    @_available_if(_final_has('transform'))
    def transform(self, X, **params):
        Xt = self._transform_head(X)
        est = self._final_estimator
        return Xt if _is_skip(est) else est.transform(Xt)

    @_available_if(_final_has('inverse_transform'))
    def inverse_transform(self, X, **params):
        Xt = X
        for _, t in reversed(self.steps):
            if not _is_skip(t):
                Xt = t.inverse_transform(Xt)
        return Xt

    @_available_if(_final_has('score'))
    def score(self, X, y=None, sample_weight=None, **params):
        kw = {} if sample_weight is None else {'sample_weight': sample_weight}
        return self._final_estimator.score(self._transform_head(X), y, **kw)

    def get_feature_names_out(self, input_features=None):
        names = input_features
        for _, t in self.steps:
            if _is_skip(t):
                continue
            if not hasattr(t, 'get_feature_names_out'):
                raise AttributeError(f'Estimator {t!r} does not provide get_feature_names_out.')
            names = t.get_feature_names_out(names)
        return names

    def __repr__(self):
        return f'Pipeline(steps={self.steps!r})'


def _name_estimators(estimators):
    names = [e if isinstance(e, str) else type(e).__name__.lower() for e in estimators]
    counts = {}
    for n in names:
        counts[n] = counts.get(n, 0) + 1
    seen = {}
    out = []
    for n, e in zip(names, estimators):
        if counts[n] > 1:
            seen[n] = seen.get(n, 0) + 1
            out.append((f'{n}-{seen[n]}', e))
        else:
            out.append((n, e))
    return out


def make_pipeline(*steps, memory=None, transform_input=None, verbose=False):
    return Pipeline(_name_estimators(steps), memory=memory, transform_input=transform_input, verbose=verbose)


# ---------------------------------------------------------------- stacking helpers shared with ColumnTransformer
def _as_block(X):
    """a transformer output as a Matrix or CSR"""
    if isinstance(X, (Matrix, CSR)):
        return X
    if issparse(X):
        return CSR.from_scipy(X)
    if hasattr(X, 'ndim') and getattr(X, 'ndim', 2) == 1:
        X = X.reshape(-1, 1)
    if isinstance(X, list) and X and not isinstance(X[0], (list, tuple)):
        X = [[v] for v in X]
    try:
        return Matrix(X)
    except (TypeError, ValueError) as e:
        raise TypeError(f'A transformer returned non-numeric output ({type(X).__name__}); the last step of each column '
                        f'branch must produce numbers. {e}') from None


def _n(X):
    return X.shape[0]


def _hstack(blocks, sparse_threshold=0.3, force_sparse=None):
    blocks = [_as_block(b) for b in blocks]
    blocks = [b for b in blocks if b.shape[1] > 0] or blocks[:1]
    any_sparse = any(isinstance(b, CSR) for b in blocks)
    n = blocks[0].shape[0]
    p = sum(b.shape[1] for b in blocks)
    if any_sparse:
        nnz = sum(b.nnz if isinstance(b, CSR) else b.n * b.p for b in blocks)
        density = nnz / (n * p) if n * p else 0.0
        if force_sparse or (force_sparse is None and density < sparse_threshold):
            return _sp_hstack(blocks)
    if len(blocks) == 1:
        b = blocks[0]
        return b.toarray() if isinstance(b, CSR) else b
    dense = [b.toarray() if isinstance(b, CSR) else b for b in blocks]
    out = _array.array('d', bytes(8 * n * p))
    off = 0
    for b in dense:
        f = b.flat(); q = b.p
        for i in range(n):
            out[i * p + off:i * p + off + q] = f[i * q:(i + 1) * q]
        off += q
    m = Matrix.__new__(Matrix); m.buf, m.n, m.p = out, n, p
    return m


def _workers(n_jobs, k):
    import os
    if n_jobs in (None, 1) or k <= 1:
        return 1
    cpus = os.cpu_count() or 1
    return min(k, max(1, cpus + 1 + n_jobs) if n_jobs < 0 else n_jobs)


class FeatureUnion(BaseEstimator):
    def __init__(self, transformer_list, *, n_jobs=None, transformer_weights=None, verbose=False, verbose_feature_names_out=True):
        self.transformer_list = transformer_list
        self.n_jobs = n_jobs
        self.transformer_weights = transformer_weights
        self.verbose = verbose
        self.verbose_feature_names_out = verbose_feature_names_out

    def get_params(self, deep=True):
        out = {'transformer_list': self.transformer_list, 'n_jobs': self.n_jobs, 'transformer_weights': self.transformer_weights,
               'verbose': self.verbose, 'verbose_feature_names_out': self.verbose_feature_names_out}
        if deep:
            for name, t in self.transformer_list:
                out[name] = t
                if hasattr(t, 'get_params'):
                    for k, v in t.get_params(deep=True).items():
                        out[f'{name}__{k}'] = v
        return out

    def set_params(self, **params):
        if 'transformer_list' in params:
            self.transformer_list = params.pop('transformer_list')
        names = [n for n, _ in self.transformer_list]
        for k, v in params.items():
            if k in names:
                self.transformer_list = [(n, v if n == k else t) for n, t in self.transformer_list]
            elif '__' in k:
                head, rest = k.split('__', 1)
                dict(self.transformer_list)[head].set_params(**{rest: v})
            else:
                setattr(self, k, v)
        return self

    def _active(self):
        return [(n, t) for n, t in self.transformer_list if t != 'drop' and t is not None]

    def _weight(self, name, X):
        w = (self.transformer_weights or {}).get(name)
        if w is None or w == 1:
            return X
        X = _as_block(X)
        if isinstance(X, CSR):
            X = X.copy()
            for i in range(len(X.data)):
                X.data[i] *= w
            return X
        out = Matrix.__new__(Matrix); out.buf, out.n, out.p = _array.array('d', (v * w for v in X.flat())), X.n, X.p
        return out

    def fit(self, X, y=None, **params):
        self.fit_transform(X, y, **params)
        return self

    def fit_transform(self, X, y=None, **params):
        act = self._active()

        def one(item):
            name, t = item
            if t == 'passthrough':
                return X
            return t.fit_transform(X, y) if hasattr(t, 'fit_transform') else t.fit(X, y).transform(X)
        w = _workers(self.n_jobs, len(act))
        if w > 1:
            with ThreadPoolExecutor(w) as ex:
                outs = list(ex.map(one, act))
        else:
            outs = [one(a) for a in act]
        return _hstack([self._weight(n, o) for (n, _), o in zip(act, outs)], sparse_threshold=1.0)

    def transform(self, X):
        outs = [X if t == 'passthrough' else t.transform(X) for _, t in self._active()]
        return _hstack([self._weight(n, o) for (n, _), o in zip(self._active(), outs)], sparse_threshold=1.0)

    def get_feature_names_out(self, input_features=None):
        out = []
        for name, t in self._active():
            names = list(input_features or []) if t == 'passthrough' else t.get_feature_names_out(input_features)
            out += [f'{name}__{f}' for f in names] if self.verbose_feature_names_out else list(names)
        return out

    @property
    def named_transformers(self):
        return Bunch(**dict(self.transformer_list))


def make_union(*transformers, n_jobs=None, verbose=False):
    return FeatureUnion(_name_estimators(transformers), n_jobs=n_jobs, verbose=verbose)


__all__ = ['Pipeline', 'make_pipeline', 'FeatureUnion', 'make_union', 'Bunch']
