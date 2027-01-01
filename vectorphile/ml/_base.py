"""Shared estimator plumbing: scikit-learn style parameters, cloning and scoring."""
import inspect


class BaseEstimator:
    """get_params / set_params from the constructor signatures of the whole class hierarchy, so clone-by-params works."""

    @classmethod
    def _param_names(cls):
        """the constructor's parameters (scikit-learn reads only the class's own __init__); a constructor that forwards
        **kwargs to its parent also takes the parent's parameters"""
        cached = cls.__dict__.get('_vp_param_names')
        if cached is not None:
            return cached
        names = []
        for c in cls.__mro__:
            if '__init__' in vars(c) and c is not object:
                params = inspect.signature(c.__init__).parameters
                for k, prm in params.items():
                    if k != 'self' and prm.kind not in (prm.VAR_KEYWORD, prm.VAR_POSITIONAL) and k not in names:
                        names.append(k)
                if not any(prm.kind == prm.VAR_KEYWORD for prm in params.values()):
                    break
        setattr(cls, '_vp_param_names', names)
        return names

    def get_params(self, deep=True):
        out = {}
        for k in self._param_names():
            if hasattr(self, k):
                v = getattr(self, k)
                out[k] = v
                if deep and hasattr(v, 'get_params') and not isinstance(v, type):
                    for kk, vv in v.get_params().items():
                        out[f'{k}__{kk}'] = vv
        return out

    def set_params(self, **params):
        for k, v in params.items():
            if '__' in k:
                head, rest = k.split('__', 1)
                getattr(self, head).set_params(**{rest: v})
            else:
                setattr(self, k, v)
        return self

    def __repr__(self):
        """the class name and the parameters that differ from their defaults, as scikit-learn prints them"""
        try:
            sig = {}
            for c in type(self).__mro__:
                if '__init__' in vars(c) and c is not object:
                    for k, prm in inspect.signature(c.__init__).parameters.items():
                        sig.setdefault(k, prm.default)
            parts = []
            for k, v in self.get_params(deep=False).items():
                d = sig.get(k, inspect.Parameter.empty)
                try:
                    same = d is not inspect.Parameter.empty and (v is d or (type(v) is type(d) and v == d))
                except Exception:
                    same = False
                if not same:
                    parts.append(f'{k}={v!r}')
            return f'{type(self).__name__}({", ".join(parts)})'
        except Exception:
            return f'{type(self).__name__}()'


class _available_if:
    """a method that exists only when check(self) is true, so hasattr() tells the truth"""

    def __init__(self, check):
        self.check = check

    def __call__(self, fn):
        m = _available_if(self.check)                 # a new one each time, so one check can guard several methods
        m.fn, m.__doc__, m.name = fn, fn.__doc__, fn.__name__
        return m

    def __set_name__(self, owner, name):
        self.name = name

    def __get__(self, obj, owner=None):
        if obj is None:
            return self.fn
        if not self.check(obj):
            raise AttributeError(f'This {type(obj).__name__} has no attribute {self.name!r}')
        return self.fn.__get__(obj, owner)


available_if = _available_if


def _clone_param(v):
    if hasattr(v, 'get_params') and not isinstance(v, type):
        return clone(v)
    if isinstance(v, list):
        return [_clone_param(x) for x in v]
    if isinstance(v, tuple):
        return tuple(_clone_param(x) for x in v)
    if isinstance(v, dict):
        return {k: _clone_param(x) for k, x in v.items()}
    try:
        import copy
        return copy.deepcopy(v)
    except Exception:
        return v


def clone(est, *, safe=True):
    """A new, unfitted estimator with the same parameters (estimators inside lists, tuples and dicts are cloned too)."""
    if isinstance(est, (list, tuple, set, frozenset)):
        return type(est)(clone(e, safe=safe) for e in est)
    if hasattr(type(est), '__sklearn_clone__'):
        return est.__sklearn_clone__()
    if not hasattr(est, 'get_params') or isinstance(est, type):
        if not safe:
            import copy
            return copy.deepcopy(est)
        raise TypeError(f'Cannot clone object {est!r}: it does not implement get_params.')
    params = {k: _clone_param(v) for k, v in est.get_params(deep=False).items()}
    return type(est)(**params)


_CLASSIFIER_HINTS = ('Classifier', 'SVC', 'LogisticRegression', 'NB', 'DiscriminantAnalysis', 'NearestCentroid', 'Perceptron')


def is_classifier(est):
    """True for classifiers (scikit-learn's _estimator_type, the final step of a pipeline, or the class name)."""
    t = getattr(est, '_estimator_type', None)
    if t is not None:
        return t == 'classifier'
    steps = getattr(est, 'steps', None)
    if steps:
        return is_classifier(steps[-1][1])
    inner = getattr(est, 'estimator', None)
    if inner is not None and type(est).__name__.endswith('SearchCV'):
        return is_classifier(inner)
    name = type(est).__name__
    return any(h in name for h in _CLASSIFIER_HINTS) and 'Regressor' not in name


def is_regressor(est):
    t = getattr(est, '_estimator_type', None)
    if t is not None:
        return t == 'regressor'
    steps = getattr(est, 'steps', None)
    if steps:
        return is_regressor(steps[-1][1])
    name = type(est).__name__
    return not is_classifier(est) and any(h in name for h in ('Regressor', 'Regression', 'SVR', 'Ridge', 'Lasso', 'ElasticNet', 'KernelRidge',
                                                               'GaussianProcessRegressor', 'MLPRegressor'))


def accuracy(pred, y, sample_weight=None):
    yl = list(y.tolist() if hasattr(y, 'tolist') else y)
    w = [1.0] * len(yl) if sample_weight is None else [float(v) for v in sample_weight]
    return sum(wi for a, b, wi in zip(pred, yl, w) if a == b) / (sum(w) or 1.0)


def r2(pred, y, sample_weight=None):
    yl = [float(v) for v in (y.tolist() if hasattr(y, 'tolist') else y)]
    w = [1.0] * len(yl) if sample_weight is None else [float(v) for v in sample_weight]
    sw = sum(w) or 1.0
    mu = sum(a * b for a, b in zip(yl, w)) / sw
    ss_res = sum(wi * (a - b) ** 2 for a, b, wi in zip(yl, pred, w))
    ss_tot = sum(wi * (a - mu) ** 2 for a, wi in zip(yl, w))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
