"""Searching by successive halving: many candidates on little data, the best of them on more, until few are left."""
import math

import vectorphile.numpy as np
from vectorphile.ml._base import is_classifier
from vectorphile.ml.model_selection import BaseSearchCV, ParameterGrid, ParameterSampler, check_cv

__all__ = ['HalvingGridSearchCV', 'HalvingRandomSearchCV']


class _Round(BaseSearchCV):
    """One round: given candidates on given splits"""
    def __init__(self, owner, cands, splits):
        self.cands = cands; self.cv = splits; self.refit = False
        self.estimator, self.scoring, self.n_jobs, self.error_score, self.return_train_score = owner.estimator, owner.scoring, owner.n_jobs, owner.error_score, owner.return_train_score

    def _candidates(self): return self.cands


class _Halving(BaseSearchCV):
    def _limits(self, X, y, cv, groups):
        n = len(X) if not hasattr(X, 'shape') else X.shape[0]; low, high = self.min_resources, self.max_resources
        if self.resource != 'n_samples' and self.resource not in self.estimator.get_params(): raise ValueError(f'Cannot use resource={self.resource} which is not supported by estimator {type(self.estimator).__name__}')
        if low in ('smallest', 'exhaust'):
            low = 1
            if self.resource == 'n_samples': low = cv.get_n_splits(X, y, groups) * 2 * (len(set(y.tolist() if hasattr(y, 'tolist') else y)) if is_classifier(self.estimator) else 1)
        if high == 'auto':
            if self.resource != 'n_samples': raise ValueError("resource can only be 'n_samples' when max_resources='auto'")
            high = n
        if low > high: raise ValueError(f'min_resources_={low} is greater than max_resources_={high}.')
        if low == 0: raise ValueError('min_resources_=0: you might have passed an empty dataset X.')
        self.min_resources_, self.max_resources_ = low, high
        return n

    def fit(self, X, y=None, *, groups=None, **fit_params):
        from vectorphile.ml._base import clone
        from vectorphile.ml.utils import resample
        if self.factor <= 1: raise ValueError('factor must be greater than 1.')
        cv = check_cv(self.cv, y, classifier=is_classifier(self.estimator))
        if getattr(cv, 'shuffle', False) and not isinstance(cv.random_state, int): raise ValueError('The cv parameter must yield consistent folds across calls to split(). Set its random_state to an int, or set shuffle=False.')
        n = self._limits(X, y, cv, groups); cands = [dict(c) for c in self._candidates()]; f = self.factor
        if self.resource != 'n_samples' and any(self.resource in c for c in cands): raise ValueError(f'Cannot use parameter {self.resource} as the resource since it is part of the searched parameters.')
        need = 1 + math.floor(math.log(len(cands), f))
        if self.min_resources == 'exhaust': self.min_resources_ = max(self.min_resources_, self.max_resources_ // f ** (need - 1)); self.min_resources_ = int(self.min_resources_)
        can = 1 + math.floor(math.log(self.max_resources_ // self.min_resources_, f)); rounds = need if self.aggressive_elimination else min(can, need); folds = [(list(a), list(b)) for a, b in cv.split(X, y, groups)]
        self.n_resources_, self.n_candidates_, done = [], [], {}
        for it in range(rounds):
            amount = min(int(f ** (max(0, it - need + can) if self.aggressive_elimination else it) * self.min_resources_), self.max_resources_); self.n_resources_.append(amount); self.n_candidates_.append(len(cands)); splits = folds
            if self.resource == 'n_samples':
                take = lambda idx: resample(idx, replace=False, random_state=self.random_state, n_samples=int(amount / n * len(idx)))      # noqa: B023, used at once
                splits = [tuple(v.tolist() if hasattr(v, 'tolist') else list(v) for v in (take(a), take(b))) for a, b in folds]
            else: cands = [{**c, self.resource: amount} for c in cands]
            if self.verbose: print(f'iter: {it}\nn_candidates: {len(cands)}\nn_resources: {amount}')
            r = _Round(self, cands, splits).fit(X, y, **fit_params); res = dict(r.cv_results_, iter=[it] * len(cands), n_resources=[amount] * len(cands)); old = len(done.get('iter', []))
            for k in set(done) | set(res): done[k] = done.get(k, [None] * old) + list(res.get(k, [None] * len(cands)))
            s = np.asarray(res['mean_test_score']); order = np.argsort(s, kind='stable').tolist(); gaps = int(np.isnan(s).sum()); last, cands_now = s, cands
            if gaps: order = order[-gaps:] + order[:-gaps]
            cands = [cands[i] for i in order[-math.ceil(len(cands) / f):]]
        self.n_remaining_candidates_, self.n_required_iterations_, self.n_possible_iterations_, self.n_iterations_, self.n_splits_, self.multimetric_ = len(cands), need, can, rounds, len(folds), False
        keep = [i for i, it in enumerate(done['iter']) if it == rounds - 1]; done = {k: done[k] for k in sorted(done)}; self.cv_results_ = {k: [v[i] for i in keep] for k, v in done.items()}
        done.pop('rank_test_score', None); self.all_cv_results_ = done; self.scorer_ = r.scorer_
        self.best_index_ = 0 if bool(np.isnan(last).all()) else int(np.nanargmax(last)); self.best_params_ = cands_now[self.best_index_]; self.best_score_ = self.cv_results_['mean_test_score'][self.best_index_]
        if self.refit:
            e = self.best_estimator_ = clone(self.estimator).set_params(**self.best_params_); e.fit(X, **fit_params) if y is None else e.fit(X, y, **fit_params)
            for k in ('classes_', 'n_features_in_'):
                if hasattr(e, k): setattr(self, k, getattr(e, k))
        return self


class HalvingGridSearchCV(_Halving):
    """Every combination of a grid, by successive halving"""
    def __init__(self, estimator, param_grid, *, factor=3, resource='n_samples', max_resources='auto', min_resources='exhaust', aggressive_elimination=False, cv=5, scoring=None, refit=True, error_score=float('nan'),
                 return_train_score=True, random_state=None, n_jobs=None, verbose=0):
        self.estimator = estimator; self.param_grid = param_grid; self.factor = factor; self.resource = resource; self.max_resources = max_resources; self.min_resources = min_resources
        self.aggressive_elimination = aggressive_elimination; self.cv = cv; self.scoring = scoring; self.refit = refit; self.error_score = error_score; self.return_train_score = return_train_score
        self.random_state = random_state; self.n_jobs = n_jobs; self.verbose = verbose

    def _candidates(self): return ParameterGrid(self.param_grid)


class HalvingRandomSearchCV(_Halving):
    """Random draws from distributions, by successive halving; 'exhaust' draws as many as the last round can use all data for"""
    def __init__(self, estimator, param_distributions, *, n_candidates='exhaust', factor=3, resource='n_samples', max_resources='auto', min_resources='smallest', aggressive_elimination=False, cv=5, scoring=None,
                 refit=True, error_score=float('nan'), return_train_score=True, random_state=None, n_jobs=None, verbose=0):
        self.estimator = estimator; self.param_distributions = param_distributions; self.n_candidates = n_candidates; self.factor = factor; self.resource = resource; self.max_resources = max_resources
        self.min_resources = min_resources; self.aggressive_elimination = aggressive_elimination; self.cv = cv; self.scoring = scoring; self.refit = refit; self.error_score = error_score
        self.return_train_score = return_train_score; self.random_state = random_state; self.n_jobs = n_jobs; self.verbose = verbose

    def _candidates(self):
        if self.n_candidates == self.min_resources == 'exhaust': raise ValueError("n_candidates and min_resources cannot be both set to 'exhaust'.")
        return ParameterSampler(self.param_distributions, self.max_resources_ // self.min_resources_ if self.n_candidates == 'exhaust' else self.n_candidates, random_state=self.random_state)
