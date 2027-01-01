"""Model selection with scikit-learn's semantics: splits, cross-validation and hyperparameter search.

train_test_split (stratified, any number of arrays, pandas / numpy / Matrix / list inputs keep their type), KFold,
StratifiedKFold (scikit-learn's exact fold allocation), GroupKFold, ShuffleSplit, StratifiedShuffleSplit, RepeatedKFold,
RepeatedStratifiedKFold, LeaveOneOut, TimeSeriesSplit, PredefinedSplit, check_cv, ParameterGrid, ParameterSampler,
cross_val_score, cross_validate, cross_val_predict, learning_curve, validation_curve, GridSearchCV and RandomizedSearchCV
(cv_results_, best_* attributes, refit, threads for n_jobs: the native kernels release the GIL).
"""
import itertools
import math
import random as _random
import time
import warnings
from concurrent.futures import ThreadPoolExecutor

from vectorphile.ml._base import BaseEstimator, clone, is_classifier
from vectorphile.ml.tree import Matrix


# ---------------------------------------------------------------- indexing that keeps the container type
def _num_samples(X):
    if hasattr(X, 'shape') and getattr(X, 'shape') is not None and len(X.shape):
        return int(X.shape[0])
    if isinstance(X, Matrix):
        return X.n
    return len(X)


def _safe_indexing(X, idx):
    """rows idx of X: pandas .iloc, numpy fancy indexing, Matrix rows or a list"""
    idx = list(idx)
    if X is None:
        return None
    if hasattr(X, 'iloc'):
        return X.iloc[idx]
    if isinstance(X, Matrix):
        import array as _a
        f = X.flat(); p = X.p
        out = _a.array('d')
        for i in idx:
            out.extend(f[i * p:(i + 1) * p])
        M = Matrix.__new__(Matrix); M.buf, M.n, M.p = out, len(idx), p
        return M
    if hasattr(X, 'shape') and hasattr(X, 'take'):
        return X.take(idx, axis=0)
    if hasattr(X, 'tocsr'):
        return X.tocsr()[idx]
    return [X[i] for i in idx]


def _to_list(y):
    if y is None:
        return None
    if hasattr(y, 'tolist'):
        return y.tolist()
    if hasattr(y, 'values') and hasattr(y.values, 'tolist'):
        return y.values.tolist()
    return list(y)


def _rng(random_state):
    """A NumPy RandomState, so that a seed gives the very splits scikit-learn gives for it"""
    from vectorphile.numpy.random import RandomState
    if random_state is None or isinstance(random_state, int):
        return RandomState(random_state)
    if isinstance(random_state, _random.Random):
        return RandomState(random_state.getrandbits(31))
    if hasattr(random_state, 'permutation') and hasattr(random_state, 'randint'):
        return random_state
    if hasattr(random_state, 'integers'):
        return RandomState(int(random_state.integers(0, 2 ** 31 - 1)))
    raise ValueError(f'{random_state!r} cannot be used to seed a numpy.random.RandomState instance')


def sample_without_replacement(n_population, n_samples, random_state=None):
    """n_samples different whole numbers below n_population"""
    rng = _rng(random_state)
    if n_samples > n_population:
        raise ValueError('n_population should be greater or equal than n_samples')
    if n_population and 0.01 < n_samples / n_population < 0.99:
        return rng.permutation(n_population).tolist()[:n_samples]
    out, seen = [], set()
    for _ in range(n_samples):
        j = int(rng.randint(n_population))
        while j in seen:
            j = int(rng.randint(n_population))
        seen.add(j); out.append(j)
    return out


def _draw(dist, rng):
    """one value of a distribution; real SciPy takes only its own kind of generator, so it gets a seed"""
    try:
        return dist.rvs(random_state=rng)
    except (ValueError, TypeError):
        return dist.rvs(random_state=int(rng.randint(0, 2 ** 31 - 1)))


def _label_key(v):
    return (0, v, '') if isinstance(v, (int, float)) and not isinstance(v, bool) else (1, 0, str(v))


def _encode(y):
    """(codes, classes) with classes sorted as numpy.unique sorts them"""
    try:
        classes = sorted(set(y))
    except TypeError:
        classes = sorted(set(y), key=_label_key)
    idx = {c: i for i, c in enumerate(classes)}
    return [idx[v] for v in y], classes


# ---------------------------------------------------------------- sizes and stratified allocation
def _validate_sizes(n, test_size, train_size, default_test=0.25):
    if test_size is None and train_size is None:
        test_size = default_test
    for name, v in (('test_size', test_size), ('train_size', train_size)):
        if v is not None and ((isinstance(v, float) and not 0 < v < 1) or (isinstance(v, int) and not 0 < v < n)):
            raise ValueError(f'{name}={v} should be either positive and smaller than the number of samples {n} or a float in the (0, 1) range')
    n_test = (math.ceil(test_size * n) if isinstance(test_size, float) else test_size) if test_size is not None else None
    n_train = (math.floor(train_size * n) if isinstance(train_size, float) else train_size) if train_size is not None else None
    if n_train is None:
        n_train = n - n_test
    elif n_test is None:
        n_test = n - n_train
    if n_train + n_test > n:
        raise ValueError(f'The sum of train_size and test_size = {n_train + n_test}, should be smaller than the number of samples {n}.')
    if n_train == 0:
        raise ValueError(f'With n_samples={n}, test_size={test_size} and train_size={train_size}, the resulting train set will be empty.')
    return int(n_train), int(n_test)


def _approximate_mode(counts, n_draws, rng):
    tot = sum(counts)
    cont = [c / tot * n_draws for c in counts]
    floored = [math.floor(c) for c in cont]
    need = n_draws - sum(floored)
    if need > 0:
        rem = [c - f for c, f in zip(cont, floored)]
        for value in sorted(set(rem), reverse=True):
            inds = [i for i, r in enumerate(rem) if r == value]
            add = min(len(inds), need)
            for i in (rng.choice(inds, size=add, replace=False).tolist()):
                floored[i] += 1
            need -= add
            if need == 0:
                break
    return floored


def _stratified_draw(codes, k, n_train, n_test, rng):
    counts = [0] * k
    for c in codes:
        counts[c] += 1
    if min(counts) < 2:
        raise ValueError('The least populated class in y has only 1 member, which is too few. The minimum number of groups for '
                         'any class cannot be less than 2.')
    if n_train < k:
        raise ValueError(f'The train_size = {n_train} should be greater or equal to the number of classes = {k}')
    if n_test < k:
        raise ValueError(f'The test_size = {n_test} should be greater or equal to the number of classes = {k}')
    n_i = _approximate_mode(counts, n_train, rng)
    t_i = _approximate_mode([c - a for c, a in zip(counts, n_i)], n_test, rng)
    by_class = [[] for _ in range(k)]
    for i, c in enumerate(codes):
        by_class[c].append(i)
    train, test = [], []
    for c in range(k):
        members = by_class[c][:]
        rng.shuffle(members)
        train.extend(members[:n_i[c]])
        test.extend(members[n_i[c]:n_i[c] + t_i[c]])
    rng.shuffle(train); rng.shuffle(test)
    return train, test


def train_test_split(*arrays, test_size=None, train_size=None, random_state=None, shuffle=True, stratify=None):
    if not arrays:
        raise ValueError('At least one array required as input')
    n = _num_samples(arrays[0])
    for a in arrays[1:]:
        if _num_samples(a) != n:
            raise ValueError(f'Found input variables with inconsistent numbers of samples: {[_num_samples(x) for x in arrays]}')
    n_train, n_test = _validate_sizes(n, test_size, train_size)
    rng = _rng(random_state)
    if not shuffle:
        if stratify is not None:
            raise ValueError('Stratified train/test split is not implemented for shuffle=False')
        train, test = list(range(n_train)), list(range(n_train, n_train + n_test))
    elif stratify is not None:
        codes, classes = _encode(_to_list(stratify))
        train, test = _stratified_draw(codes, len(classes), n_train, n_test, rng)
    else:
        perm = list(range(n)); rng.shuffle(perm)
        test, train = perm[:n_test], perm[n_test:n_test + n_train]
    out = []
    for a in arrays:
        out.append(_safe_indexing(a, train)); out.append(_safe_indexing(a, test))
    return out


# ---------------------------------------------------------------- cross-validation splitters
class _Splitter:
    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits

    def __repr__(self):
        args = ', '.join(f'{k}={v!r}' for k, v in vars(self).items() if not k.startswith('_'))
        return f'{type(self).__name__}({args})'


class KFold(_Splitter):
    def __init__(self, n_splits=5, *, shuffle=False, random_state=None):
        if int(n_splits) < 2:
            raise ValueError(f'k-fold cross-validation requires at least one train/test split by setting n_splits=2 or more, got n_splits={n_splits}.')
        if not shuffle and random_state is not None:
            raise ValueError('Setting a random_state has no effect since shuffle is False. You should leave random_state to its default (None), or set shuffle=True.')
        self.n_splits, self.shuffle, self.random_state = int(n_splits), shuffle, random_state

    def split(self, X, y=None, groups=None):
        n = _num_samples(X)
        if self.n_splits > n:
            raise ValueError(f'Cannot have number of splits n_splits={self.n_splits} greater than the number of samples: n_samples={n}.')
        idx = list(range(n))
        if self.shuffle:
            _rng(self.random_state).shuffle(idx)
        sizes = [n // self.n_splits + (1 if i < n % self.n_splits else 0) for i in range(self.n_splits)]
        cur = 0
        for s in sizes:
            ts = set(idx[cur:cur + s])
            yield [i for i in range(n) if i not in ts], sorted(ts)
            cur += s


class StratifiedKFold(_Splitter):
    def __init__(self, n_splits=5, *, shuffle=False, random_state=None):
        if int(n_splits) < 2:
            raise ValueError(f'k-fold cross-validation requires at least one train/test split by setting n_splits=2 or more, got n_splits={n_splits}.')
        if not shuffle and random_state is not None:
            raise ValueError('Setting a random_state has no effect since shuffle is False. You should leave random_state to its default (None), or set shuffle=True.')
        self.n_splits, self.shuffle, self.random_state = int(n_splits), shuffle, random_state

    def _test_folds(self, y):
        y = _to_list(y)
        if y and isinstance(y[0], (list, tuple)):
            raise ValueError('Supported target types are: binary, multiclass. Got multilabel or multioutput instead.')
        codes, classes = _encode(y)
        first = {}
        for i, c in enumerate(codes):
            first.setdefault(c, i)
        order = sorted(first, key=first.get)                              # classes by first appearance
        perm = {c: i for i, c in enumerate(order)}
        enc = [perm[c] for c in codes]
        k = len(classes)
        counts = [0] * k
        for c in enc:
            counts[c] += 1
        if self.n_splits > max(counts):
            raise ValueError(f'n_splits={self.n_splits} cannot be greater than the number of members in each class.')
        if self.n_splits > min(counts):
            warnings.warn(f'The least populated class in y has only {min(counts)} members, which is less than n_splits={self.n_splits}.',
                          UserWarning, stacklevel=3)
        y_order = sorted(enc)
        alloc = [[0] * k for _ in range(self.n_splits)]
        for i in range(self.n_splits):
            for c in y_order[i::self.n_splits]:
                alloc[i][c] += 1
        test_folds = [0] * len(enc)
        rng = _rng(self.random_state) if self.shuffle else None
        for c in range(k):
            folds = [f for f in range(self.n_splits) for _ in range(alloc[f][c])]
            if rng is not None:
                rng.shuffle(folds)
            pos = [i for i, e in enumerate(enc) if e == c]
            for i, f in zip(pos, folds):
                test_folds[i] = f
        return test_folds

    def split(self, X, y, groups=None):
        tf = self._test_folds(y)
        n = len(tf)
        for f in range(self.n_splits):
            yield [i for i in range(n) if tf[i] != f], [i for i in range(n) if tf[i] == f]


class GroupKFold(_Splitter):
    def __init__(self, n_splits=5, *, shuffle=False, random_state=None):
        self.n_splits, self.shuffle, self.random_state = int(n_splits), shuffle, random_state

    def split(self, X, y=None, groups=None):
        if groups is None:
            raise ValueError("The 'groups' parameter should not be None.")
        g = _to_list(groups)
        codes, uniq = _encode(g)
        if self.n_splits > len(uniq):
            raise ValueError(f'Cannot have number of splits n_splits={self.n_splits} greater than the number of groups: {len(uniq)}.')
        size = [0] * len(uniq)
        for c in codes:
            size[c] += 1
        if self.shuffle:                                                  # the shuffled groups are cut into n_splits equal runs
            order = _rng(self.random_state).permutation(len(uniq)).tolist()
            q, more = divmod(len(uniq), self.n_splits); at = 0
            for f in range(self.n_splits):
                take = set(order[at:at + q + (f < more)]); at += q + (f < more)
                yield [i for i, c in enumerate(codes) if c not in take], [i for i, c in enumerate(codes) if c in take]
            return
        order = sorted(range(len(uniq)), key=size.__getitem__)[::-1]      # largest first; of equal groups the last first
        fold_of = [0] * len(uniq); load = [0] * self.n_splits
        for c in order:
            f = min(range(self.n_splits), key=load.__getitem__)
            fold_of[c] = f; load[f] += size[c]
        n = len(codes)
        for f in range(self.n_splits):
            yield [i for i in range(n) if fold_of[codes[i]] != f], [i for i in range(n) if fold_of[codes[i]] == f]


class ShuffleSplit(_Splitter):
    def __init__(self, n_splits=10, *, test_size=None, train_size=None, random_state=None):
        self.n_splits, self.test_size, self.train_size, self.random_state = int(n_splits), test_size, train_size, random_state

    def split(self, X, y=None, groups=None):
        n = _num_samples(X)
        n_train, n_test = _validate_sizes(n, self.test_size, self.train_size, 0.1)
        rng = _rng(self.random_state)
        for _ in range(self.n_splits):
            perm = list(range(n)); rng.shuffle(perm)
            yield perm[n_test:n_test + n_train], perm[:n_test]


class StratifiedShuffleSplit(ShuffleSplit):
    def split(self, X, y, groups=None):
        n = _num_samples(X)
        n_train, n_test = _validate_sizes(n, self.test_size, self.train_size, 0.1)
        codes, classes = _encode(_to_list(y))
        rng = _rng(self.random_state)
        for _ in range(self.n_splits):
            yield _stratified_draw(codes, len(classes), n_train, n_test, rng)


class _Repeated(_Splitter):
    _cv = None

    def __init__(self, *, n_splits=5, n_repeats=10, random_state=None):
        self.n_splits, self.n_repeats, self.random_state = int(n_splits), int(n_repeats), random_state

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits * self.n_repeats

    def split(self, X, y=None, groups=None):
        rng = _rng(self.random_state)
        for _ in range(self.n_repeats):
            cv = self._cv(self.n_splits, shuffle=True, random_state=rng)
            yield from cv.split(X, y, groups)


class RepeatedKFold(_Repeated):
    _cv = KFold


class RepeatedStratifiedKFold(_Repeated):
    _cv = StratifiedKFold


class LeaveOneOut(_Splitter):
    def get_n_splits(self, X=None, y=None, groups=None):
        return _num_samples(X)

    def split(self, X, y=None, groups=None):
        n = _num_samples(X)
        if n <= 1:
            raise ValueError(f'Cannot perform LeaveOneOut with n_samples={n}.')
        for i in range(n):
            yield [j for j in range(n) if j != i], [i]


class TimeSeriesSplit(_Splitter):
    def __init__(self, n_splits=5, *, max_train_size=None, test_size=None, gap=0):
        self.n_splits, self.max_train_size, self.test_size, self.gap = int(n_splits), max_train_size, test_size, int(gap)

    def split(self, X, y=None, groups=None):
        n = _num_samples(X)
        folds = self.n_splits + 1
        test_size = self.test_size if self.test_size is not None else n // folds
        if folds > n:
            raise ValueError(f'Cannot have number of folds={folds} greater than the number of samples={n}.')
        if n - self.gap - test_size * self.n_splits <= 0:
            raise ValueError(f'Too many splits={self.n_splits} for number of samples={n} with test_size={test_size} and gap={self.gap}.')
        for start in range(n - self.n_splits * test_size, n, test_size):
            train_end = start - self.gap
            lo = 0 if self.max_train_size is None else max(0, train_end - self.max_train_size)
            yield list(range(lo, train_end)), list(range(start, start + test_size))


class PredefinedSplit(_Splitter):
    def __init__(self, test_fold):
        self.test_fold = _to_list(test_fold)
        self.unique_folds = sorted(set(v for v in self.test_fold if v != -1))

    def get_n_splits(self, X=None, y=None, groups=None):
        return len(self.unique_folds)

    def split(self, X=None, y=None, groups=None):
        n = len(self.test_fold)
        for f in self.unique_folds:
            yield [i for i in range(n) if self.test_fold[i] != f], [i for i in range(n) if self.test_fold[i] == f]


def check_cv(cv=5, y=None, *, classifier=False):
    if cv is None:
        cv = 5
    if isinstance(cv, int):
        if classifier and y is not None:
            yl = _to_list(y)
            if yl and not isinstance(yl[0], (list, tuple)) and not all(isinstance(v, float) and v != int(v) for v in yl[:50]):
                return StratifiedKFold(cv)
        return KFold(cv)
    if hasattr(cv, 'split'):
        return cv
    splits = list(cv)

    class _Fixed(_Splitter):
        n_splits = len(splits)

        def split(self, X=None, y=None, groups=None):
            for tr, te in splits:
                yield _to_list(tr), _to_list(te)
    return _Fixed()


# ---------------------------------------------------------------- parameter spaces
class ParameterGrid:
    def __init__(self, param_grid):
        if isinstance(param_grid, dict):
            param_grid = [param_grid]
        for g in param_grid:
            if not isinstance(g, dict):
                raise TypeError(f'Parameter grid should be a dict or a list, got: {g!r} of type {type(g).__name__}')
            for k, v in g.items():
                if isinstance(v, str) or not hasattr(v, '__iter__'):
                    raise TypeError(f'Parameter grid for parameter {k!r} needs to be a list or a numpy array, but got {v!r} '
                                    f'(of type {type(v).__name__}) instead. Single values need to be wrapped in a list with one element.')
                if len(list(v)) == 0:
                    raise ValueError(f'Parameter grid for parameter {k!r} need to be a non-empty sequence, got: {v!r}')
        self.param_grid = param_grid

    def __iter__(self):
        for g in self.param_grid:
            items = sorted(g.items())
            if not items:
                yield {}
                continue
            keys, values = zip(*items)
            for combo in itertools.product(*[list(v) for v in values]):
                yield dict(zip(keys, combo))

    def __len__(self):
        tot = 0
        for g in self.param_grid:
            n = 1
            for v in g.values():
                n *= len(list(v))
            tot += n
        return tot

    def __getitem__(self, ind):
        for i, p in enumerate(self):
            if i == ind:
                return p
        raise IndexError('ParameterGrid index out of range')


class ParameterSampler:
    def __init__(self, param_distributions, n_iter, *, random_state=None):
        if isinstance(param_distributions, dict):
            param_distributions = [param_distributions]
        self.param_distributions, self.n_iter, self.random_state = param_distributions, int(n_iter), random_state

    def _all_lists(self):
        return all(not hasattr(v, 'rvs') for d in self.param_distributions for v in d.values())

    def __iter__(self):
        rng = _rng(self.random_state)
        if self._all_lists():
            grid = list(ParameterGrid(self.param_distributions))
            n = len(grid)
            if n < self.n_iter:
                warnings.warn(f'The total space of parameters {n} is smaller than n_iter={self.n_iter}. Running {n} iterations. '
                              'For exhaustive searches, use GridSearchCV.', UserWarning, stacklevel=2)
            for i in sample_without_replacement(n, min(n, self.n_iter), rng):
                yield grid[i]
            return
        for _ in range(self.n_iter):
            d = self.param_distributions[int(rng.randint(0, len(self.param_distributions)))]
            out = {}
            for k in sorted(d):
                v = d[k]
                out[k] = _draw(v, rng) if hasattr(v, 'rvs') else list(v)[int(rng.randint(len(v)))]
            yield out

    def __len__(self):
        if self._all_lists():
            return min(self.n_iter, len(ParameterGrid(self.param_distributions)))
        return self.n_iter


# ---------------------------------------------------------------- fitting and scoring folds
def _scorers(scoring, estimator):
    from vectorphile.ml.metrics import check_scoring, get_scorer
    if scoring is None or callable(scoring) or isinstance(scoring, str):
        return {'score': check_scoring(estimator, scoring)}, False
    if isinstance(scoring, dict):
        return {k: get_scorer(v) for k, v in scoring.items()}, True
    return {s: get_scorer(s) for s in scoring}, True


def _fit_and_score(est, X, y, scorers, train, test, params, fit_params, return_train, error_score, return_estimator=False):
    est = clone(est)
    if params:
        est.set_params(**params)
    Xtr, Xte = _safe_indexing(X, train), _safe_indexing(X, test)
    ytr = _safe_indexing(y, train) if y is not None else None
    yte = _safe_indexing(y, test) if y is not None else None
    fp = {}
    for k, v in (fit_params or {}).items():
        fp[k] = _safe_indexing(v, train) if v is not None and _num_samples_safe(v) == _num_samples(X) else v
    res = {'n_test_samples': len(test)}
    t = time.perf_counter()
    try:
        est.fit(Xtr, ytr, **fp) if ytr is not None else est.fit(Xtr, **fp)
    except Exception as e:
        res['fit_time'] = time.perf_counter() - t
        res['score_time'] = 0.0
        if error_score == 'raise':
            raise
        warnings.warn(f'Estimator fit failed. The score on this train-test partition for these parameters will be set to '
                      f'{error_score}. Details: {type(e).__name__}: {e}', UserWarning, stacklevel=3)
        res['test'] = {k: float(error_score) for k in scorers}
        if return_train:
            res['train'] = {k: float(error_score) for k in scorers}
        res['failed'] = True
        return res
    res['fit_time'] = time.perf_counter() - t
    t = time.perf_counter()
    res['test'] = {k: _score(s, est, Xte, yte, error_score) for k, s in scorers.items()}
    res['score_time'] = time.perf_counter() - t
    if return_train:
        res['train'] = {k: _score(s, est, Xtr, ytr, error_score) for k, s in scorers.items()}
    if return_estimator:
        res['estimator'] = est
    res['failed'] = False
    return res


def _num_samples_safe(v):
    try:
        return _num_samples(v)
    except Exception:
        return -1


def _score(scorer, est, X, y, error_score):
    try:
        return float(scorer(est, X, y))
    except Exception:
        if error_score == 'raise':
            raise
        return float(error_score)


def _parallel(fn, jobs, n_jobs):
    jobs = list(jobs)
    if n_jobs in (None, 1) or len(jobs) <= 1:
        return [fn(*j) for j in jobs]
    import os
    cpus = os.cpu_count() or 1
    workers = max(1, cpus + 1 + n_jobs) if n_jobs < 0 else n_jobs
    with ThreadPoolExecutor(max_workers=min(workers, len(jobs))) as ex:
        return list(ex.map(lambda j: fn(*j), jobs))


def _mean_std(v):
    m = sum(v) / len(v)
    return m, math.sqrt(sum((x - m) ** 2 for x in v) / len(v))


def cross_validate(estimator, X, y=None, *, groups=None, scoring=None, cv=None, n_jobs=None, verbose=0, params=None,
                   fit_params=None, pre_dispatch='2*n_jobs', return_train_score=False, return_estimator=False,
                   return_indices=False, error_score=float('nan')):
    cv = check_cv(cv, y, classifier=is_classifier(estimator))
    scorers, multi = _scorers(scoring, estimator)
    splits = list(cv.split(X, y, groups))
    fp = params or fit_params
    res = _parallel(lambda tr, te: _fit_and_score(estimator, X, y, scorers, tr, te, None, fp, return_train_score, error_score,
                                                  return_estimator), splits, n_jobs)
    out = {'fit_time': [r['fit_time'] for r in res], 'score_time': [r['score_time'] for r in res]}
    for k in scorers:
        name = k if multi else 'score'
        out[f'test_{name}'] = [r['test'][k] for r in res]
        if return_train_score:
            out[f'train_{name}'] = [r['train'][k] for r in res]
    if return_estimator:
        out['estimator'] = [r.get('estimator') for r in res]
    if return_indices:
        out['indices'] = {'train': [s[0] for s in splits], 'test': [s[1] for s in splits]}
    return out


class _Scores(list):
    """the fold scores; mean() and std() as on a numpy array"""

    def mean(self):
        return sum(self) / len(self)

    def std(self):
        m = self.mean()
        return math.sqrt(sum((x - m) ** 2 for x in self) / len(self))

    def tolist(self):
        return list(self)


def cross_val_score(estimator, X, y=None, *, groups=None, scoring=None, cv=None, n_jobs=None, verbose=0, params=None,
                    fit_params=None, pre_dispatch='2*n_jobs', error_score=float('nan')):
    r = cross_validate(estimator, X, y, groups=groups, scoring=scoring, cv=cv, n_jobs=n_jobs, params=params,
                       fit_params=fit_params, error_score=error_score)
    return _Scores(r['test_score'])


def cross_val_predict(estimator, X, y=None, *, groups=None, cv=None, n_jobs=None, verbose=0, params=None, fit_params=None,
                      pre_dispatch='2*n_jobs', method='predict'):
    cv = check_cv(cv, y, classifier=is_classifier(estimator))
    splits = list(cv.split(X, y, groups))

    def run(tr, te):
        est = clone(estimator)
        est.fit(_safe_indexing(X, tr), _safe_indexing(y, tr), **(params or fit_params or {}))
        return te, _to_list(getattr(est, method)(_safe_indexing(X, te)))

    parts = _parallel(run, splits, n_jobs)
    n = _num_samples(X)
    out = [None] * n
    for te, pred in parts:
        for i, v in zip(te, pred):
            out[i] = v
    if any(v is None for v in out):
        raise ValueError('cross_val_predict only works for partitions')
    return out


def learning_curve(estimator, X, y, *, groups=None, train_sizes=(0.1, 0.325, 0.55, 0.775, 1.0), cv=None, scoring=None,
                   n_jobs=None, shuffle=False, random_state=None, error_score=float('nan'), return_times=False, params=None):
    cv = check_cv(cv, y, classifier=is_classifier(estimator))
    scorers, _ = _scorers(scoring, estimator)
    splits = list(cv.split(X, y, groups))
    n_max = len(splits[0][0])
    sizes = sorted(set(int(s * n_max) if isinstance(s, float) else int(s) for s in train_sizes))
    sizes = [s for s in sizes if s > 0]
    rng = _rng(random_state)
    jobs = []
    for tr, te in splits:
        tr = tr[:]
        if shuffle:
            rng.shuffle(tr)
        for s in sizes:
            jobs.append((tr[:s], te))
    res = _parallel(lambda tr, te: _fit_and_score(estimator, X, y, scorers, tr, te, None, params, True, error_score), jobs, n_jobs)
    k = len(sizes)
    train = [[res[f * k + i]['train']['score'] for f in range(len(splits))] for i in range(k)]
    test = [[res[f * k + i]['test']['score'] for f in range(len(splits))] for i in range(k)]
    if return_times:
        fit = [[res[f * k + i]['fit_time'] for f in range(len(splits))] for i in range(k)]
        sc = [[res[f * k + i]['score_time'] for f in range(len(splits))] for i in range(k)]
        return sizes, train, test, fit, sc
    return sizes, train, test


def validation_curve(estimator, X, y, *, param_name, param_range, groups=None, cv=None, scoring=None, n_jobs=None,
                     error_score=float('nan'), params=None):
    cv = check_cv(cv, y, classifier=is_classifier(estimator))
    scorers, _ = _scorers(scoring, estimator)
    splits = list(cv.split(X, y, groups))
    jobs = [(tr, te, {param_name: v}) for v in param_range for tr, te in splits]
    res = _parallel(lambda tr, te, pr: _fit_and_score(estimator, X, y, scorers, tr, te, pr, params, True, error_score), jobs, n_jobs)
    f = len(splits)
    train = [[res[i * f + j]['train']['score'] for j in range(f)] for i in range(len(param_range))]
    test = [[res[i * f + j]['test']['score'] for j in range(f)] for i in range(len(param_range))]
    return train, test


# ---------------------------------------------------------------- searches
def _rank_min(scores):
    """scikit-learn's rankdata(-scores, method='min'), with nan ranked last"""
    vals = [(-s if not math.isnan(s) else math.inf) for s in scores]
    order = sorted(vals)
    first = {}
    for i, v in enumerate(order):
        first.setdefault(v, i + 1)
    return [first[v] for v in vals]


class BaseSearchCV(BaseEstimator):
    def _candidates(self):
        raise NotImplementedError

    def fit(self, X, y=None, *, groups=None, **fit_params):
        est = self.estimator
        cv = check_cv(self.cv, y, classifier=is_classifier(est))
        scorers, multi = _scorers(self.scoring, est)
        if multi and self.refit and not callable(self.refit) and self.refit not in scorers:
            raise ValueError('For multi-metric scoring, the parameter refit must be set to a scorer key or a callable to refit an estimator with the best parameter setting on the whole data and make the best_* attributes available for that metric.')
        splits = list(cv.split(X, y, groups))
        cands = list(self._candidates())
        jobs = [(tr, te, p) for p in cands for tr, te in splits]
        res = _parallel(lambda tr, te, p: _fit_and_score(est, X, y, scorers, tr, te, p, fit_params, self.return_train_score,
                                                         self.error_score), jobs, self.n_jobs)
        nf = len(splits)
        R = {'params': cands}
        ft = [[res[i * nf + j]['fit_time'] for j in range(nf)] for i in range(len(cands))]
        st = [[res[i * nf + j]['score_time'] for j in range(nf)] for i in range(len(cands))]
        R['mean_fit_time'] = [_mean_std(v)[0] for v in ft]; R['std_fit_time'] = [_mean_std(v)[1] for v in ft]
        R['mean_score_time'] = [_mean_std(v)[0] for v in st]; R['std_score_time'] = [_mean_std(v)[1] for v in st]
        names = sorted(set(k for p in cands for k in p))
        for k in names:
            R[f'param_{k}'] = [p.get(k) for p in cands]
        for key in scorers:
            nm = key if multi else 'score'
            for part in (('test', 'train') if self.return_train_score else ('test',)):
                folds = [[res[i * nf + j][part][key] for j in range(nf)] for i in range(len(cands))]
                for j in range(nf):
                    R[f'split{j}_{part}_{nm}'] = [f[j] for f in folds]
                means = [_mean_std(f)[0] for f in folds]
                R[f'mean_{part}_{nm}'] = means
                R[f'std_{part}_{nm}'] = [_mean_std(f)[1] for f in folds]
                if part == 'test':
                    R[f'rank_test_{nm}'] = _rank_min(means)
        if all(r.get('failed') for r in res):
            raise ValueError(f'All the {len(res)} fits failed. It is very likely that your model is misconfigured.')
        self.cv_results_ = R
        self.n_splits_ = nf
        self.multimetric_ = multi
        self.scorer_ = scorers if multi else scorers['score']
        key = 'score' if not multi else (self.refit if isinstance(self.refit, str) else None)
        if callable(self.refit):
            self.best_index_ = int(self.refit(R))
        elif key is not None:
            ranks = R[f'rank_test_{key}']
            self.best_index_ = ranks.index(min(ranks))
        if hasattr(self, 'best_index_'):
            self.best_params_ = cands[self.best_index_]
            if key is not None:
                self.best_score_ = R[f'mean_test_{key}'][self.best_index_]
        if self.refit:
            self.best_estimator_ = clone(est).set_params(**self.best_params_)
            t = time.perf_counter()
            if y is not None:
                self.best_estimator_.fit(X, y, **fit_params)
            else:
                self.best_estimator_.fit(X, **fit_params)
            self.refit_time_ = time.perf_counter() - t
            if hasattr(self.best_estimator_, 'classes_'):
                self.classes_ = self.best_estimator_.classes_
            if hasattr(self.best_estimator_, 'n_features_in_'):
                self.n_features_in_ = self.best_estimator_.n_features_in_
        return self

    def _best(self, what):
        if not self.refit:
            raise AttributeError(f'This {type(self).__name__} instance was initialized with refit=False. {what} is available only after refitting on the best parameters.')
        if not hasattr(self, 'best_estimator_'):
            raise AttributeError(f'This {type(self).__name__} instance is not fitted yet.')
        return self.best_estimator_

    def predict(self, X):
        return self._best('predict').predict(X)

    def predict_proba(self, X):
        return self._best('predict_proba').predict_proba(X)

    def predict_log_proba(self, X):
        return self._best('predict_log_proba').predict_log_proba(X)

    def decision_function(self, X):
        return self._best('decision_function').decision_function(X)

    def score_samples(self, X):
        return self._best('score_samples').score_samples(X)

    def transform(self, X):
        return self._best('transform').transform(X)

    def inverse_transform(self, X):
        return self._best('inverse_transform').inverse_transform(X)

    def score(self, X, y=None):
        sc = self.scorer_ if not self.multimetric_ else self.scorer_[self.refit]
        return sc(self._best('score'), X, y)


class GridSearchCV(BaseSearchCV):
    def __init__(self, estimator, param_grid, *, scoring=None, n_jobs=None, refit=True, cv=None, verbose=0,
                 pre_dispatch='2*n_jobs', error_score=float('nan'), return_train_score=False):
        self.estimator = estimator
        self.param_grid = param_grid
        self.scoring = scoring
        self.n_jobs = n_jobs
        self.refit = refit
        self.cv = cv
        self.verbose = verbose
        self.pre_dispatch = pre_dispatch
        self.error_score = error_score
        self.return_train_score = return_train_score

    def _candidates(self):
        return ParameterGrid(self.param_grid)


class RandomizedSearchCV(BaseSearchCV):
    def __init__(self, estimator, param_distributions, *, n_iter=10, scoring=None, n_jobs=None, refit=True, cv=None, verbose=0,
                 pre_dispatch='2*n_jobs', random_state=None, error_score=float('nan'), return_train_score=False):
        self.estimator = estimator
        self.param_distributions = param_distributions
        self.n_iter = n_iter
        self.scoring = scoring
        self.n_jobs = n_jobs
        self.refit = refit
        self.cv = cv
        self.verbose = verbose
        self.pre_dispatch = pre_dispatch
        self.random_state = random_state
        self.error_score = error_score
        self.return_train_score = return_train_score

    def _candidates(self):
        return ParameterSampler(self.param_distributions, self.n_iter, random_state=self.random_state)


__all__ = ['train_test_split', 'KFold', 'StratifiedKFold', 'GroupKFold', 'ShuffleSplit', 'StratifiedShuffleSplit', 'RepeatedKFold',
           'RepeatedStratifiedKFold', 'LeaveOneOut', 'TimeSeriesSplit', 'PredefinedSplit', 'check_cv', 'ParameterGrid',
           'ParameterSampler', 'cross_val_score', 'cross_validate', 'cross_val_predict', 'learning_curve', 'validation_curve',
           'GridSearchCV', 'RandomizedSearchCV']


from vectorphile.ml.model_selection_extra import (  # noqa: E402,F401  (it builds on the classes above)
    FixedThresholdClassifier, GroupShuffleSplit, LeaveOneGroupOut, LeavePGroupsOut, LeavePOut, StratifiedGroupKFold,
    TunedThresholdClassifierCV, permutation_test_score,
)
__all__ += ['FixedThresholdClassifier', 'GroupShuffleSplit', 'LeaveOneGroupOut', 'LeavePGroupsOut', 'LeavePOut', 'StratifiedGroupKFold', 'TunedThresholdClassifierCV', 'permutation_test_score']


from vectorphile.ml.halving import HalvingGridSearchCV, HalvingRandomSearchCV  # noqa: E402,F401
__all__ += ['HalvingGridSearchCV', 'HalvingRandomSearchCV']
