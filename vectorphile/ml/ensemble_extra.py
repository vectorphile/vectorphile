"""Meta-ensembles with scikit-learn's semantics: Bagging, AdaBoost (SAMME classifier, AdaBoost.R2 regressor), Voting
and Stacking. Base learners are cloned by parameters; bagging and voting fit their members in threads (the native tree,
linear and kernel engines release the GIL).
"""
import math
import random as _random
from concurrent.futures import ThreadPoolExecutor

from vectorphile.ml._base import BaseEstimator, clone, is_classifier
from vectorphile.ml.forest import ExtraTreesClassifier, ExtraTreesRegressor  # noqa: F401  (native Extra-Trees)
from vectorphile.ml.tree import DecisionTreeClassifier, DecisionTreeRegressor, Matrix


def _list(v):
    return list(v.tolist() if hasattr(v, 'tolist') else v)


def _classes(y):
    try:
        return sorted(set(y))
    except TypeError:
        return sorted(set(y), key=str)


def _workers(n_jobs, k):
    from vectorphile.ml.pipeline import _workers as w
    return w(n_jobs, k)


def _rng(rs):
    if isinstance(rs, _random.Random):
        return rs
    return _random.Random(rs)


def _accepts_weight(est):
    import inspect
    try:
        return 'sample_weight' in inspect.signature(est.fit).parameters
    except (TypeError, ValueError):
        return False


def _cols(M, feats):
    if feats is None:
        return M
    return M[:, feats]


def _rows_of(P):
    P = _list(P)
    return [list(r) for r in P]


def _accuracy(pred, y, w=None):
    w = w or [1.0] * len(y)
    return sum(wi for a, b, wi in zip(pred, y, w) if a == b) / (sum(w) or 1.0)


def _r2(pred, y, w=None):
    from vectorphile.ml._base import r2
    return r2(list(pred), y, w)


# ---------------------------------------------------------------- bagging
class _BaseBagging(BaseEstimator):
    def __init__(self, estimator=None, n_estimators=10, *, max_samples=1.0, max_features=1.0, bootstrap=True,
                 bootstrap_features=False, oob_score=False, warm_start=False, n_jobs=None, random_state=None, verbose=0):
        self.estimator = estimator
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.bootstrap_features = bootstrap_features
        self.oob_score = oob_score
        self.warm_start = warm_start
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.verbose = verbose

    def _count(self, v, n):
        return max(1, int(v * n)) if isinstance(v, float) else int(v)

    def fit(self, X, y, sample_weight=None, **fit_params):
        M = Matrix(X).copy()
        y = _list(y)
        n, p = M.n, M.p
        if not self.bootstrap and self.oob_score:
            raise ValueError('Out of bag estimation only available if bootstrap=True')
        self._prepare_y(y)
        base = self.estimator if self.estimator is not None else self._default()
        rng = _rng(self.random_state)
        ns, nf = self._count(self.max_samples, n), self._count(self.max_features, p)
        if not 0 < ns <= n or (not self.bootstrap and ns > n):
            raise ValueError('max_samples must be in (0, n_samples]')
        if not 0 < nf <= p:
            raise ValueError('max_features must be in (0, n_features]')
        start = len(getattr(self, 'estimators_', [])) if self.warm_start else 0
        if not self.warm_start or not hasattr(self, 'estimators_'):
            self.estimators_, self.estimators_samples_, self.estimators_features_ = [], [], []
        if self.n_estimators < start:
            raise ValueError(f'n_estimators={self.n_estimators} must be larger or equal to len(estimators_)={start} when warm_start==True')
        jobs = []
        sw = _list(sample_weight) if sample_weight is not None else None
        for _ in range(start, self.n_estimators):
            seed = rng.getrandbits(31)
            r = _random.Random(seed)
            feats = sorted(r.choices(range(p), k=nf)) if self.bootstrap_features else sorted(r.sample(range(p), nf))
            rows = [r.randrange(n) for _ in range(ns)] if self.bootstrap else sorted(r.sample(range(n), ns))
            jobs.append((seed, feats, rows))
        ytarget = self._ytrain(y)

        def one(job):
            seed, feats, rows = job
            est = clone(base)
            if 'random_state' in est.get_params(deep=False):
                est.set_params(random_state=seed)
            Xf = _cols(M, feats if nf < p or self.bootstrap_features else None)
            if _accepts_weight(est):
                cnt = [0.0] * n
                for i in rows:
                    cnt[i] += 1.0
                if sw is not None:
                    cnt = [c * w for c, w in zip(cnt, sw)]
                keep = [i for i in range(n) if cnt[i] > 0]
                est.fit(Xf.take(keep), [ytarget[i] for i in keep], sample_weight=[cnt[i] for i in keep], **fit_params)
            else:
                est.fit(Xf.take(rows), [ytarget[i] for i in rows], **fit_params)
            return est, rows, feats

        w = _workers(self.n_jobs, len(jobs))
        if w > 1:
            with ThreadPoolExecutor(w) as ex:
                res = list(ex.map(one, jobs))
        else:
            res = [one(j) for j in jobs]
        for est, rows, feats in res:
            self.estimators_.append(est); self.estimators_samples_.append(rows); self.estimators_features_.append(feats)
        self.estimator_ = base
        self.n_features_in_ = p
        self._full_feats = nf == p and not self.bootstrap_features
        if self.oob_score:
            self._oob(M, y)
        return self

    def _member_input(self, M, k):
        feats = self.estimators_features_[k]
        return M if self._full_feats else M[:, feats]


class BaggingClassifier(_BaseBagging):
    _estimator_type = 'classifier'

    def _default(self):
        return DecisionTreeClassifier()

    def _prepare_y(self, y):
        self.classes_ = _classes(y)
        self.n_classes_ = len(self.classes_)

    def _ytrain(self, y):
        return y

    def _member_proba(self, est, Xk):
        K = self.n_classes_
        idx = {c: i for i, c in enumerate(self.classes_)}
        if hasattr(est, 'predict_proba'):
            P = _rows_of(est.predict_proba(Xk))
            ec = list(getattr(est, 'classes_', self.classes_))
            if ec == self.classes_:
                return P
            out = [[0.0] * K for _ in P]
            for i, r in enumerate(P):
                for c, v in zip(ec, r):
                    out[i][idx[c]] = v
            return out
        pred = _list(est.predict(Xk))
        out = [[0.0] * K for _ in pred]
        for i, c in enumerate(pred):
            out[i][idx[c]] = 1.0
        return out

    def predict_proba(self, X):
        M = Matrix(X)
        K = self.n_classes_
        acc = [[0.0] * K for _ in range(M.n)]
        for k, est in enumerate(self.estimators_):
            for i, r in enumerate(self._member_proba(est, self._member_input(M, k))):
                a = acc[i]
                for j in range(K):
                    a[j] += r[j]
        T = len(self.estimators_)
        return [[v / T for v in r] for r in acc]

    def predict_log_proba(self, X):
        return [[math.log(v) if v > 0 else -math.inf for v in r] for r in self.predict_proba(X)]

    def predict(self, X):
        return [self.classes_[max(range(self.n_classes_), key=r.__getitem__)] for r in self.predict_proba(X)]

    def decision_function(self, X):
        if not all(hasattr(e, 'decision_function') for e in self.estimators_):
            raise AttributeError('The base estimator has no decision_function')
        M = Matrix(X)
        acc = None
        for k, est in enumerate(self.estimators_):
            d = _list(est.decision_function(self._member_input(M, k)))
            acc = d if acc is None else ([a + b for a, b in zip(acc, d)] if not isinstance(d[0], list) else
                                         [[x + y for x, y in zip(a, b)] for a, b in zip(acc, d)])
        T = len(self.estimators_)
        return [a / T for a in acc] if not isinstance(acc[0], list) else [[v / T for v in a] for a in acc]

    def _oob(self, M, y):
        K = self.n_classes_
        votes = [[0.0] * K for _ in range(M.n)]
        for k, est in enumerate(self.estimators_):
            inbag = set(self.estimators_samples_[k])
            out = [i for i in range(M.n) if i not in inbag]
            if not out:
                continue
            P = self._member_proba(est, self._member_input(M.take(out), k))
            for i, r in zip(out, P):
                for j in range(K):
                    votes[i][j] += r[j]
        self.oob_decision_function_ = [[v / s for v in r] if (s := sum(r)) > 0 else [math.nan] * K for r in votes]
        pred = [self.classes_[max(range(K), key=r.__getitem__)] for r in votes]
        self.oob_score_ = _accuracy(pred, y)

    def score(self, X, y, sample_weight=None):
        return _accuracy(self.predict(X), _list(y), _list(sample_weight) if sample_weight is not None else None)


class BaggingRegressor(_BaseBagging):
    _estimator_type = 'regressor'

    def _default(self):
        return DecisionTreeRegressor()

    def _prepare_y(self, y):
        pass

    def _ytrain(self, y):
        return [float(v) for v in y]

    def predict(self, X):
        M = Matrix(X)
        acc = [0.0] * M.n
        for k, est in enumerate(self.estimators_):
            for i, v in enumerate(_list(est.predict(self._member_input(M, k)))):
                acc[i] += v
        T = len(self.estimators_)
        return [v / T for v in acc]

    def _oob(self, M, y):
        s, c = [0.0] * M.n, [0] * M.n
        for k, est in enumerate(self.estimators_):
            inbag = set(self.estimators_samples_[k])
            out = [i for i in range(M.n) if i not in inbag]
            if out:
                for i, v in zip(out, _list(est.predict(self._member_input(M.take(out), k)))):
                    s[i] += v; c[i] += 1
        self.oob_prediction_ = [a / b if b else math.nan for a, b in zip(s, c)]
        keep = [i for i in range(M.n) if c[i]]
        self.oob_score_ = _r2([self.oob_prediction_[i] for i in keep], [float(y[i]) for i in keep])

    def score(self, X, y, sample_weight=None):
        return _r2(self.predict(X), [float(v) for v in _list(y)], _list(sample_weight) if sample_weight is not None else None)


# ---------------------------------------------------------------- AdaBoost
class AdaBoostClassifier(BaseEstimator):
    """SAMME (scikit-learn >= 1.6): discrete boosting with sample weights; probabilities from the softmax of the decision."""
    _estimator_type = 'classifier'

    def __init__(self, estimator=None, *, n_estimators=50, learning_rate=1.0, algorithm='deprecated', random_state=None):
        self.estimator = estimator
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.algorithm = algorithm
        self.random_state = random_state

    def fit(self, X, y, sample_weight=None):
        M = Matrix(X).copy()
        y = _list(y)
        n = M.n
        if self.learning_rate <= 0:
            raise ValueError('learning_rate must be greater than zero')
        self.classes_ = _classes(y)
        K = self.n_classes_ = len(self.classes_)
        sw = [1.0] * n if sample_weight is None else [float(v) for v in _list(sample_weight)]
        tot = sum(sw); sw = [v / tot for v in sw]
        base = self.estimator if self.estimator is not None else DecisionTreeClassifier(max_depth=1)
        rng = _rng(self.random_state)
        self.estimators_, self.estimator_weights_, self.estimator_errors_ = [], [], []
        for it in range(self.n_estimators):
            est = clone(base)
            if 'random_state' in est.get_params(deep=False):
                est.set_params(random_state=rng.getrandbits(31))
            est.fit(M, y, sample_weight=sw)
            pred = _list(est.predict(M))
            wrong = [a != b for a, b in zip(pred, y)]
            err = sum(w for w, b in zip(sw, wrong) if b) / (sum(sw) or 1.0)
            if err <= 0:
                self.estimators_.append(est); self.estimator_weights_.append(1.0); self.estimator_errors_.append(0.0)
                break
            if err >= 1.0 - 1.0 / K:
                if not self.estimators_:
                    raise ValueError('BaseClassifier in AdaBoostClassifier ensemble is worse than random, ensemble can not be fit.')
                break
            alpha = self.learning_rate * (math.log((1.0 - err) / err) + math.log(K - 1.0))
            self.estimators_.append(est); self.estimator_weights_.append(alpha); self.estimator_errors_.append(err)
            if it == self.n_estimators - 1:
                break
            sw = [math.exp(math.log(w) + alpha * b) if w > 0 else 0.0 for w, b in zip(sw, wrong)]
            s = sum(sw)
            if not s > 0 or not math.isfinite(s):
                break
            sw = [w / s for w in sw]
        self.n_features_in_ = M.p
        self.estimator_ = base
        return self

    def _raw(self, M, upto=None):
        K = self.n_classes_
        idx = {c: i for i, c in enumerate(self.classes_)}
        acc = [[0.0] * K for _ in range(M.n)]
        tw = 0.0
        for k, (est, w) in enumerate(zip(self.estimators_, self.estimator_weights_)):
            if upto is not None and k >= upto:
                break
            off = -w / (K - 1) if K > 1 else 0.0        # SAMME's symmetric coding: w for the vote, -w / (K - 1) elsewhere
            for i, c in enumerate(_list(est.predict(M))):
                r = acc[i]
                for j in range(K):
                    r[j] += off
                r[idx[c]] += w - off
            tw += w
            yield acc, tw

    def _decision(self, acc, tw):
        K = self.n_classes_
        out = [[v / tw for v in r] for r in acc]
        if K == 2:
            return [r[1] - r[0] for r in out]
        return out

    def decision_function(self, X):
        M = Matrix(X)
        last = None
        for acc, tw in self._raw(M):
            last = (acc, tw)
        return self._decision(*last)

    def staged_decision_function(self, X):
        M = Matrix(X)
        for acc, tw in self._raw(M):
            yield self._decision(acc, tw)

    def _proba(self, dec):
        K = self.n_classes_
        out = []
        for d in dec:
            z = [-d / 2, d / 2] if K == 2 else [v / (K - 1) for v in d]
            m = max(z); e = [math.exp(v - m) for v in z]; s = sum(e)
            out.append([v / s for v in e])
        return out

    def predict_proba(self, X):
        return self._proba(self.decision_function(X))

    def staged_predict_proba(self, X):
        for d in self.staged_decision_function(X):
            yield self._proba(d)

    def predict_log_proba(self, X):
        return [[math.log(v) if v > 0 else -math.inf for v in r] for r in self.predict_proba(X)]

    def _label(self, dec):
        if self.n_classes_ == 2:
            return [self.classes_[1] if d > 0 else self.classes_[0] for d in dec]
        return [self.classes_[max(range(self.n_classes_), key=r.__getitem__)] for r in dec]

    def predict(self, X):
        return self._label(self.decision_function(X))

    def staged_predict(self, X):
        for d in self.staged_decision_function(X):
            yield self._label(d)

    def staged_score(self, X, y, sample_weight=None):
        y = _list(y)
        for p in self.staged_predict(X):
            yield _accuracy(p, y, _list(sample_weight) if sample_weight is not None else None)

    @property
    def feature_importances_(self):
        tw = sum(self.estimator_weights_)
        imp = None
        for est, w in zip(self.estimators_, self.estimator_weights_):
            fi = list(est.feature_importances_)
            imp = [w * v for v in fi] if imp is None else [a + w * v for a, v in zip(imp, fi)]
        return [v / tw for v in imp]

    def score(self, X, y, sample_weight=None):
        return _accuracy(self.predict(X), _list(y), _list(sample_weight) if sample_weight is not None else None)


class AdaBoostRegressor(BaseEstimator):
    """AdaBoost.R2 (Drucker 1997): weighted bootstrap per round, linear / square / exponential loss, weighted median."""
    _estimator_type = 'regressor'

    def __init__(self, estimator=None, *, n_estimators=50, learning_rate=1.0, loss='linear', random_state=None):
        self.estimator = estimator
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.loss = loss
        self.random_state = random_state

    def fit(self, X, y, sample_weight=None):
        import bisect
        M = Matrix(X).copy()
        y = [float(v) for v in _list(y)]
        n = M.n
        if self.loss not in ('linear', 'square', 'exponential'):
            raise ValueError(f"loss must be 'linear', 'square' or 'exponential', got {self.loss!r}")
        sw = [1.0] * n if sample_weight is None else [float(v) for v in _list(sample_weight)]
        s = sum(sw); sw = [v / s for v in sw]
        base = self.estimator if self.estimator is not None else DecisionTreeRegressor(max_depth=3)
        rng = _rng(self.random_state)
        self.estimators_, self.estimator_weights_, self.estimator_errors_ = [], [], []
        for it in range(self.n_estimators):
            cdf, c = [], 0.0
            for w in sw:
                c += w; cdf.append(c)
            idx = [min(bisect.bisect_left(cdf, rng.random() * c), n - 1) for _ in range(n)]
            est = clone(base)
            if 'random_state' in est.get_params(deep=False):
                est.set_params(random_state=rng.getrandbits(31))
            est.fit(M.take(idx), [y[i] for i in idx])
            pred = _list(est.predict(M))
            err = [abs(a - b) for a, b in zip(pred, y)]
            mx = max(err)
            if mx != 0:
                err = [e / mx for e in err]
            if self.loss == 'square':
                err = [e * e for e in err]
            elif self.loss == 'exponential':
                err = [1.0 - math.exp(-e) for e in err]
            avg = sum(w * e for w, e in zip(sw, err))
            if avg <= 0:
                self.estimators_.append(est); self.estimator_weights_.append(1.0); self.estimator_errors_.append(0.0)
                break
            if avg >= 0.5:
                if not self.estimators_:
                    self.estimators_.append(est); self.estimator_weights_.append(1.0); self.estimator_errors_.append(avg)
                break
            beta = avg / (1.0 - avg)
            alpha = self.learning_rate * math.log(1.0 / beta)
            self.estimators_.append(est); self.estimator_weights_.append(alpha); self.estimator_errors_.append(avg)
            if it == self.n_estimators - 1:
                break
            sw = [w * beta ** ((1.0 - e) * self.learning_rate) for w, e in zip(sw, err)]
            s = sum(sw)
            if not s > 0:
                break
            sw = [w / s for w in sw]
        self.n_features_in_ = M.p
        self.estimator_ = base
        return self

    def _median(self, M, upto=None):
        ests = self.estimators_[:upto] if upto else self.estimators_
        ws = self.estimator_weights_[:len(ests)]
        preds = [_list(e.predict(M)) for e in ests]
        tot = sum(ws)
        out = []
        for i in range(M.n):
            col = sorted(((preds[k][i], ws[k]) for k in range(len(ests))), key=lambda t: t[0])
            c = 0.0
            for v, w in col:
                c += w
                if c >= 0.5 * tot:
                    out.append(v); break
        return out

    def predict(self, X):
        return self._median(Matrix(X))

    def staged_predict(self, X):
        M = Matrix(X)
        for k in range(1, len(self.estimators_) + 1):
            yield self._median(M, k)

    def staged_score(self, X, y, sample_weight=None):
        """R2 after every round"""
        for p in self.staged_predict(X):
            yield _r2(p, [float(v) for v in _list(y)], _list(sample_weight) if sample_weight is not None else None)

    @property
    def feature_importances_(self):
        tw = sum(self.estimator_weights_)
        imp = None
        for est, w in zip(self.estimators_, self.estimator_weights_):
            fi = list(est.feature_importances_)
            imp = [w * v for v in fi] if imp is None else [a + w * v for a, v in zip(imp, fi)]
        return [v / tw for v in imp]

    def score(self, X, y, sample_weight=None):
        return _r2(self.predict(X), [float(v) for v in _list(y)], _list(sample_weight) if sample_weight is not None else None)


# ---------------------------------------------------------------- voting and stacking
class _Named(BaseEstimator):
    def fit_transform(self, X, y=None, **fit_params):
        """What every model says about the rows it was fitted on"""
        return self.fit(X, y, **fit_params).transform(X)

    def get_params(self, deep=True):
        out = super().get_params(deep=False)
        if deep:
            for name, est in self.estimators:
                out[name] = est
                if hasattr(est, 'get_params'):
                    for k, v in est.get_params(deep=True).items():
                        out[f'{name}__{k}'] = v
        return out

    def set_params(self, **params):
        names = [n for n, _ in self.estimators]
        rest = {}
        for k, v in params.items():
            if k in names:
                self.estimators = [(n, v if n == k else e) for n, e in self.estimators]
            elif '__' in k and k.split('__', 1)[0] in names:
                h, r = k.split('__', 1)
                dict(self.estimators)[h].set_params(**{r: v})
            else:
                rest[k] = v
        return super().set_params(**rest)

    def _fit_all(self, X, y, sample_weight=None):
        act = [(n, e) for n, e in self.estimators if e != 'drop']

        def one(item):
            e = clone(item[1])
            if sample_weight is not None:
                return e.fit(X, y, sample_weight=sample_weight)
            return e.fit(X, y)
        w = _workers(getattr(self, 'n_jobs', None), len(act))
        if w > 1:
            with ThreadPoolExecutor(w) as ex:
                fitted = list(ex.map(one, act))
        else:
            fitted = [one(a) for a in act]
        self.estimators_ = fitted
        from vectorphile.ml.pipeline import Bunch
        self.named_estimators_ = Bunch(**{n: f for (n, _), f in zip(act, fitted)})
        return fitted

    @property
    def named_estimators(self):
        from vectorphile.ml.pipeline import Bunch
        return Bunch(**dict(self.estimators))


class VotingClassifier(_Named):
    _estimator_type = 'classifier'

    def __init__(self, estimators, *, voting='hard', weights=None, n_jobs=None, flatten_transform=True, verbose=False):
        self.estimators = estimators
        self.voting = voting
        self.weights = weights
        self.n_jobs = n_jobs
        self.flatten_transform = flatten_transform
        self.verbose = verbose

    def fit(self, X, y, sample_weight=None, **params):
        y = _list(y)
        self.classes_ = _classes(y)
        self._fit_all(X, y, sample_weight)
        return self

    def _w(self):
        return list(self.weights) if self.weights is not None else [1.0] * len(self.estimators_)

    def predict_proba(self, X):
        if self.voting == 'hard':
            raise AttributeError("predict_proba is not available when voting='hard'")
        w = self._w(); tw = sum(w)
        acc = None
        for e, wi in zip(self.estimators_, w):
            P = _rows_of(e.predict_proba(X))
            acc = [[wi * v for v in r] for r in P] if acc is None else [[a + wi * v for a, v in zip(ra, r)] for ra, r in zip(acc, P)]
        return [[v / tw for v in r] for r in acc]

    def predict(self, X):
        if self.voting == 'soft':
            return [self.classes_[max(range(len(r)), key=r.__getitem__)] for r in self.predict_proba(X)]
        w = self._w()
        preds = [_list(e.predict(X)) for e in self.estimators_]
        idx = {c: i for i, c in enumerate(self.classes_)}
        out = []
        for i in range(len(preds[0])):
            votes = [0.0] * len(self.classes_)
            for k, pr in enumerate(preds):
                votes[idx[pr[i]]] += w[k]
            out.append(self.classes_[max(range(len(votes)), key=votes.__getitem__)])     # ties: the smallest class, as argmax
        return out

    def transform(self, X):
        if self.voting == 'soft':
            parts = [_rows_of(e.predict_proba(X)) for e in self.estimators_]
            return [sum((p[i] for p in parts), []) for i in range(len(parts[0]))] if self.flatten_transform else parts
        preds = [_list(e.predict(X)) for e in self.estimators_]
        return [[p[i] for p in preds] for i in range(len(preds[0]))]

    def score(self, X, y, sample_weight=None):
        return _accuracy(self.predict(X), _list(y), _list(sample_weight) if sample_weight is not None else None)


class VotingRegressor(_Named):
    _estimator_type = 'regressor'

    def __init__(self, estimators, *, weights=None, n_jobs=None, verbose=False):
        self.estimators = estimators
        self.weights = weights
        self.n_jobs = n_jobs
        self.verbose = verbose

    def fit(self, X, y, sample_weight=None, **params):
        self._fit_all(X, [float(v) for v in _list(y)], sample_weight)
        return self

    def predict(self, X):
        w = list(self.weights) if self.weights is not None else [1.0] * len(self.estimators_)
        preds = [_list(e.predict(X)) for e in self.estimators_]
        tw = sum(w)
        return [sum(w[k] * preds[k][i] for k in range(len(preds))) / tw for i in range(len(preds[0]))]

    def transform(self, X):
        preds = [_list(e.predict(X)) for e in self.estimators_]
        return [[p[i] for p in preds] for i in range(len(preds[0]))]

    def score(self, X, y, sample_weight=None):
        return _r2(self.predict(X), [float(v) for v in _list(y)], _list(sample_weight) if sample_weight is not None else None)


class _Stacking(_Named):
    def _method(self, est):
        if self.stack_method != 'auto':
            return self.stack_method
        for m in ('predict_proba', 'decision_function', 'predict'):
            if hasattr(est, m):
                return m
        return 'predict'

    def _feature(self, est, method, X):
        out = getattr(est, method)(X)
        out = _list(out)
        if out and isinstance(out[0], list):
            if method == 'predict_proba' and len(out[0]) == 2 and is_classifier(self):
                return [[r[1]] for r in out]                 # binary: one column, as scikit-learn drops the first
            return out
        if method == 'predict' and is_classifier(self):
            idx = {c: i for i, c in enumerate(self.classes_)}
            return [[float(idx.get(v, v))] for v in out]
        return [[float(v)] for v in out]

    def fit(self, X, y, sample_weight=None, **params):
        from vectorphile.ml.model_selection import check_cv, _safe_indexing
        y = _list(y)
        if is_classifier(self):
            self.classes_ = _classes(y)
        act = [(n, e) for n, e in self.estimators if e != 'drop']
        self.estimators_ = self._fit_all(X, y, sample_weight)
        self.stack_method_ = [self._method(e) for e in self.estimators_]
        n = len(y)
        if self.cv == 'prefit':
            meta = [self._feature(e, m, X) for e, m in zip(self.estimators_, self.stack_method_)]
        else:
            cv = check_cv(self.cv, y, classifier=is_classifier(self))
            splits = list(cv.split(X, y))
            meta = []
            for (_, base), m in zip(act, self.stack_method_):
                cols = [None] * n
                for tr, te in splits:
                    e = clone(base).fit(_safe_indexing(X, tr), [y[i] for i in tr])
                    for i, r in zip(te, self._feature(e, m, _safe_indexing(X, te))):
                        cols[i] = r
                meta.append(cols)
        Z = self._stack(meta, X)
        fe = self.final_estimator if self.final_estimator is not None else self._default_final()
        self.final_estimator_ = clone(fe).fit(Z, y)
        return self

    def _stack(self, meta, X):
        n = len(meta[0])
        Z = [sum((m[i] for m in meta), []) for i in range(n)]
        if self.passthrough:
            Xr = Matrix(X).tolist()
            Z = [z + x for z, x in zip(Z, Xr)]
        return Z

    def transform(self, X):
        return self._stack([self._feature(e, m, X) for e, m in zip(self.estimators_, self.stack_method_)], X)

    def predict(self, X, **params):
        return self.final_estimator_.predict(self.transform(X), **params)


class StackingClassifier(_Stacking):
    _estimator_type = 'classifier'

    def __init__(self, estimators, final_estimator=None, *, cv=None, stack_method='auto', n_jobs=None, passthrough=False, verbose=0):
        self.estimators = estimators
        self.final_estimator = final_estimator
        self.cv = cv
        self.stack_method = stack_method
        self.n_jobs = n_jobs
        self.passthrough = passthrough
        self.verbose = verbose

    def _default_final(self):
        from vectorphile.ml.linear_model import LogisticRegression
        return LogisticRegression()

    def predict_proba(self, X):
        return self.final_estimator_.predict_proba(self.transform(X))

    def decision_function(self, X):
        return self.final_estimator_.decision_function(self.transform(X))

    def score(self, X, y, sample_weight=None):
        return _accuracy(self.predict(X), _list(y), _list(sample_weight) if sample_weight is not None else None)


class StackingRegressor(_Stacking):
    _estimator_type = 'regressor'

    def __init__(self, estimators, final_estimator=None, *, cv=None, n_jobs=None, passthrough=False, verbose=0):
        self.estimators = estimators
        self.final_estimator = final_estimator
        self.cv = cv
        self.n_jobs = n_jobs
        self.passthrough = passthrough
        self.verbose = verbose
        self.stack_method = 'predict'

    def _default_final(self):
        try:
            from vectorphile.ml.linear_model import RidgeCV
            return RidgeCV()
        except Exception:
            from vectorphile.ml.linear_model import Ridge
            return Ridge()

    def fit(self, X, y, sample_weight=None, **params):
        return super().fit(X, [float(v) for v in _list(y)], sample_weight, **params)

    def score(self, X, y, sample_weight=None):
        return _r2(self.predict(X), [float(v) for v in _list(y)], _list(sample_weight) if sample_weight is not None else None)


__all__ = ['BaggingClassifier', 'BaggingRegressor', 'AdaBoostClassifier', 'AdaBoostRegressor', 'VotingClassifier',
           'VotingRegressor', 'StackingClassifier', 'StackingRegressor', 'ExtraTreesClassifier', 'ExtraTreesRegressor']
