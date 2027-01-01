"""An estimator that fit() and clone() leave as it is."""
from vectorphile.ml._arr import BaseEstimator


class FrozenEstimator(BaseEstimator):
    def __init__(self, estimator): self.estimator = estimator
    def fit(self, X, y=None, *args, **kwargs): return self
    def __sklearn_clone__(self): return self
    def get_params(self, deep=True): return {'estimator': self.estimator}
    def set_params(self, **kwargs):
        if set(kwargs) - {'estimator'}: raise ValueError('You cannot set parameters of the inner estimator in a frozen estimator since calling `fit` is a no-op.')
        return super().set_params(**kwargs)

    def __getattr__(self, name):
        if name.startswith('__') or name in ('estimator', 'fit_predict', 'fit_transform'): raise AttributeError(name)
        return getattr(self.__dict__['estimator'], name)
