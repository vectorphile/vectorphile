"""Linear models on vectorphile's native solvers (_vp_lin, _vp_ml, _vp_kern) with scikit-learn's parameters and semantics.

Regression    LinearRegression (least squares / non-negative), Ridge, Lasso, ElasticNet, BayesianRidge, ARDRegression,
              HuberRegressor, RANSACRegressor, TheilSenRegressor, SGDRegressor, PassiveAggressiveRegressor, KernelRidge
Classification LogisticRegression (L2 by L-BFGS; L1 / elastic-net by accelerated proximal gradient; binary or multinomial),
              RidgeClassifier, SGDClassifier, Perceptron, PassiveAggressiveClassifier
Data are dense float64; 1-D targets give coef_ as a list of p values and a float intercept_, 2-D targets a list of rows.
"""
import array as _array
import math
import random as _random

from vectorphile.ml import _dense as D
from vectorphile.ml._base import BaseEstimator, _available_if, accuracy, clone, r2
from vectorphile.ml.discriminant_analysis import LinearClassifierMixin, _encode
from vectorphile.ml.tree import Matrix, _vector

try:
    from vectorphile._core import _vp_lin as _L
    from vectorphile._core import _vp_ml as _ML
    from vectorphile._core import _vp_kern as _K
except ImportError as e:  # pragma: no cover
    raise ImportError("vectorphile's native linear-model solvers are missing. Build them with scripts/build_vp_core_win.bat "
                      "(Windows) or scripts/build_vp_core_linux.sh.") from e

_EPS = 2.220446049250313e-16


# ======================================================================= data plumbing
def _targets(y, n):
    """y -> (flat n*k buffer, k, was_1d)"""
    yl = y.tolist() if hasattr(y, 'tolist') else list(y)
    if len(yl) != n:
        raise ValueError(f'y has {len(yl)} values for {n} rows.')
    if yl and isinstance(yl[0], (list, tuple)):
        k = len(yl[0])
        return _array.array('d', [float(v) for r in yl for v in r]), k, False
    return _array.array('d', [float(v) for v in yl]), 1, True


def _weights(sample_weight, n):
    if sample_weight is None:
        return None
    w = _array.array('d', [float(v) for v in _vector(sample_weight, n, 'sample_weight')])
    if any(v < 0 for v in w):
        raise ValueError('sample_weight cannot be negative.')
    return w


def _preprocess(Xf, n, p, Y, k, sw, fit_intercept):
    """Centre X and Y with (weighted) means and rescale rows by sqrt(sw): returns (Xc, Yc, x_off, y_off)."""
    if fit_intercept:
        xo = D.col_means(Xf, n, p, sw); yo = D.col_means(Y, n, k, sw)
        Xc = D.center(Xf, n, p, xo); Yc = D.center(Y, n, k, yo)
    else:
        xo = _array.array('d', bytes(8 * p)); yo = _array.array('d', bytes(8 * k))
        Xc = _array.array('d', Xf); Yc = _array.array('d', Y)
    if sw is not None:
        s = _array.array('d', [math.sqrt(v) for v in sw])
        Xc = D.d(_K.rowscale(Xc, n, p, s)); Yc = D.d(_K.rowscale(Yc, n, k, s))
    return Xc, Yc, xo, yo


def _set_coef(est, W, p, k, xo, yo, one_d, fit_intercept):
    """W p x k -> coef_ / intercept_ with intercept = y_off - x_off . w"""
    coef = [[W[j * k + t] for j in range(p)] for t in range(k)]
    icpt = [(yo[t] - sum(xo[j] * coef[t][j] for j in range(p))) if fit_intercept else 0.0 for t in range(k)]
    if one_d:
        est.coef_, est.intercept_ = coef[0], icpt[0]
    else:
        est.coef_, est.intercept_ = coef, icpt


class _Regressor(BaseEstimator):
    def _check(self, X):
        if not hasattr(self, 'coef_'):
            raise RuntimeError(f'{type(self).__name__} is not fitted yet; call fit() first.')
        M = Matrix(X)
        if M.p != self.n_features_in_:
            raise ValueError(f'X has {M.p} features, the model was fitted with {self.n_features_in_}.')
        return M

    def predict(self, X):
        M = self._check(X)
        c = self.coef_
        multi = bool(c) and isinstance(c[0], list)
        rows = c if multi else [c]
        b = self.intercept_ if multi else [self.intercept_]
        k = len(rows)
        W = _array.array('d', [v for r in rows for v in r])
        S = D.gemm(M.flat(), M.n, M.p, W, k, tb=True)
        S = D.d(_K.ewise(S, _array.array('d', b) * M.n, M.n * k, 0, 0.0))
        return list(S) if not multi else D.rows(S, M.n, k)

    def score(self, X, y, sample_weight=None):
        pred = self.predict(X)
        if pred and isinstance(pred[0], list):
            yl = y.tolist() if hasattr(y, 'tolist') else list(y)
            k = len(pred[0])
            return sum(r2([p[t] for p in pred], [r[t] for r in yl], sample_weight) for t in range(k)) / k
        return r2(pred, y, sample_weight)


# ======================================================================= least squares and ridge
class LinearRegression(_Regressor):
    def __init__(self, *, fit_intercept=True, copy_X=True, tol=1e-6, n_jobs=None, positive=False):
        self.fit_intercept = fit_intercept
        self.copy_X = copy_X
        self.tol = tol
        self.n_jobs = n_jobs
        self.positive = positive

    def fit(self, X, y, sample_weight=None):
        M = Matrix(X); n, p = M.n, M.p
        Y, k, one = _targets(y, n); sw = _weights(sample_weight, n)
        Xc, Yc, xo, yo = _preprocess(M.flat(), n, p, Y, k, sw, self.fit_intercept)
        if self.positive:
            G = D.d(_K.gram(Xc, n, p)); XtY = D.gemm(Xc, p, n, Yc, k, ta=True)
            W = _array.array('d', bytes(8 * p * k))
            for t in range(k):
                w = _nnls_gram(G, [XtY[j * k + t] for j in range(p)], p)
                for j in range(p):
                    W[j * k + t] = w[j]
        else:
            W = D.lstsq(Xc, n, p, Yc, k)
            _, S, _ = D.svd(Xc, n, p) if p and n else (None, [], None)
            self.singular_ = list(S)
            self.rank_ = sum(1 for s in S if s > max(n, p) * _EPS * (S[0] if len(S) else 0))
        _set_coef(self, W, p, k, xo, yo, one, self.fit_intercept)
        self.n_features_in_ = p
        return self


def _nnls_gram(G, b, p, max_iter=None):
    """Lawson-Hanson active set for min ||X w - y||, w >= 0, from G = X^T X and b = X^T y."""
    w = [0.0] * p
    P = []                                                   # passive (free) set
    max_iter = max_iter or 3 * p + 30
    tol = 10 * _EPS * max((abs(v) for v in G), default=1.0) * p

    def grad():
        return [b[i] - sum(G[i * p + j] * w[j] for j in P) for i in range(p)]

    def solve_on(S):
        m = len(S)
        A = _array.array('d', [G[i * p + j] for i in S for j in S])
        r = _array.array('d', [b[i] for i in S])
        return D.lstsq(A, m, m, r, 1)

    for _ in range(max_iter):
        g = grad()
        cand = [(g[i], i) for i in range(p) if i not in P and g[i] > tol]
        if not cand:
            break
        P.append(max(cand)[1])
        for _inner in range(3 * p + 30):
            z = solve_on(P)
            if all(v > 0 for v in z):
                for i, j in enumerate(P):
                    w[j] = z[i]
                break
            alpha = min(w[j] / (w[j] - z[i]) for i, j in enumerate(P) if z[i] <= 0)
            for i, j in enumerate(P):
                w[j] = w[j] + alpha * (z[i] - w[j])
            P = [j for j in P if w[j] > tol]
            for j in range(p):
                if j not in P:
                    w[j] = 0.0
    return w


def _ridge_solve(Xc, n, p, Yc, k, alphas):
    """(X^T X + a I)^-1 X^T Y for each target's alpha, primal when n >= p, dual otherwise -> W p x k"""
    W = _array.array('d', bytes(8 * p * k))
    same = len(set(alphas)) == 1
    if n >= p:
        G = _K.gram(Xc, n, p); XtY = D.gemm(Xc, p, n, Yc, k, ta=True)
        groups = [(alphas[0], list(range(k)))] if same else [(a, [t]) for t, a in enumerate(alphas)]
        for a, ts in groups:
            B = XtY if len(ts) == k else _array.array('d', [XtY[j * k + ts[0]] for j in range(p)])
            S = D.solve_spd(G, p, B, len(ts), jitter=a)
            for j in range(p):
                for c, t in enumerate(ts):
                    W[j * k + t] = S[j * len(ts) + c]
        return W
    Kmat = D.gemm(Xc, n, p, Xc, n, tb=True)                                # X X^T
    for t, a in enumerate(alphas if not same else [alphas[0]]):
        ts = list(range(k)) if same else [t]
        B = Yc if same else _array.array('d', Yc[t::k])
        A = D.solve_spd(Kmat, n, B, len(ts), jitter=a)                      # (XX^T + aI)^-1 Y
        Wt = D.gemm(Xc, p, n, A, len(ts), ta=True)
        for j in range(p):
            for c, tt in enumerate(ts):
                W[j * k + tt] = Wt[j * len(ts) + c]
    return W


class Ridge(_Regressor):
    def __init__(self, alpha=1.0, *, fit_intercept=True, copy_X=True, max_iter=None, tol=1e-4, solver='auto', positive=False,
                 random_state=None):
        self.alpha = alpha
        self.fit_intercept = fit_intercept
        self.copy_X = copy_X
        self.max_iter = max_iter
        self.tol = tol
        self.solver = solver
        self.positive = positive
        self.random_state = random_state

    def _alphas(self, k):
        a = self.alpha
        al = [float(v) for v in (a.tolist() if hasattr(a, 'tolist') else a)] if isinstance(a, (list, tuple)) or hasattr(a, 'tolist') else [float(a)] * k
        if len(al) == 1:
            al = al * k
        if len(al) != k:
            raise ValueError(f'alpha has {len(al)} values for {k} targets.')
        if any(v < 0 for v in al):
            raise ValueError('alpha must be non-negative.')
        return al

    def _fit_xy(self, Xf, n, p, Y, k, one, sw):
        Xc, Yc, xo, yo = _preprocess(Xf, n, p, Y, k, sw, self.fit_intercept)
        al = self._alphas(k)
        if self.positive:
            Xt = D.T(Xc, n, p); W = _array.array('d', bytes(8 * p * k))
            for t in range(k):
                yt = _array.array('d', Yc[t::k]) if k > 1 else Yc
                w = D.d(_L.enet_cd(Xt, n, p, yt, 0.0, al[t], int(self.max_iter or 100000), float(self.tol) * 1e-4, 1, 0, 0, None)[0])
                for j in range(p):
                    W[j * k + t] = w[j]
        else:
            W = _ridge_solve(Xc, n, p, Yc, k, al)
        _set_coef(self, W, p, k, xo, yo, one, self.fit_intercept)
        self.n_features_in_ = p
        self.n_iter_ = None
        self.solver_ = 'cholesky' if not self.positive else 'lbfgs'
        return self

    def fit(self, X, y, sample_weight=None):
        M = Matrix(X)
        Y, k, one = _targets(y, M.n)
        return self._fit_xy(M.flat(), M.n, M.p, Y, k, one, _weights(sample_weight, M.n))


def _class_weights(class_weight, classes, codes, n):
    if class_weight is None:
        return None
    K = len(classes)
    if class_weight == 'balanced':
        cnt = [0] * K
        for c in codes:
            cnt[c] += 1
        return [n / (K * c) if c else 0.0 for c in cnt]
    return [float(class_weight.get(c, 1.0)) for c in classes]


def _row_weights(sw, cw, codes, n):
    if sw is None and cw is None:
        return None
    return _array.array('d', [(1.0 if sw is None else sw[i]) * (1.0 if cw is None else cw[codes[i]]) for i in range(n)])


class RidgeClassifier(LinearClassifierMixin, BaseEstimator):
    def __init__(self, alpha=1.0, *, fit_intercept=True, copy_X=True, max_iter=None, tol=1e-4, class_weight=None, solver='auto',
                 positive=False, random_state=None):
        self.alpha = alpha
        self.fit_intercept = fit_intercept
        self.copy_X = copy_X
        self.max_iter = max_iter
        self.tol = tol
        self.class_weight = class_weight
        self.solver = solver
        self.positive = positive
        self.random_state = random_state

    def fit(self, X, y, sample_weight=None):
        M = Matrix(X); n, p = M.n, M.p
        classes, codes = _encode(_vector(y, n))
        K = len(classes)
        if K < 2:
            raise ValueError('RidgeClassifier needs at least two classes.')
        self.classes_ = classes
        cols = 1 if K == 2 else K
        Y = _array.array('d', bytes(8 * n * cols))
        for i, c in enumerate(codes):
            if cols == 1:
                Y[i] = 1.0 if c == 1 else -1.0
            else:
                for t in range(K):
                    Y[i * K + t] = 1.0 if t == c else -1.0
        sw = _row_weights(_weights(sample_weight, n), _class_weights(self.class_weight, classes, codes, n), codes, n)
        r = Ridge(alpha=self.alpha, fit_intercept=self.fit_intercept, max_iter=self.max_iter, tol=self.tol, positive=self.positive)
        r._fit_xy(M.flat(), n, p, Y, cols, False, sw)
        self.coef_, self.intercept_ = r.coef_, r.intercept_
        self.n_features_in_ = p
        return self


# ======================================================================= elastic net
class ElasticNet(_Regressor):
    def __init__(self, alpha=1.0, *, l1_ratio=0.5, fit_intercept=True, precompute=False, max_iter=1000, copy_X=True, tol=1e-4,
                 warm_start=False, positive=False, random_state=None, selection='cyclic'):
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.fit_intercept = fit_intercept
        self.precompute = precompute
        self.max_iter = max_iter
        self.copy_X = copy_X
        self.tol = tol
        self.warm_start = warm_start
        self.positive = positive
        self.random_state = random_state
        self.selection = selection

    def fit(self, X, y, sample_weight=None, check_input=True):
        M = Matrix(X); n, p = M.n, M.p
        Y, k, one = _targets(y, n)
        sw = _weights(sample_weight, n)
        if sw is not None:                       # scikit-learn: weights rescaled to sum to n_samples
            s = sum(sw) or 1.0
            sw = _array.array('d', [v * n / s for v in sw])
        Xc, Yc, xo, yo = _preprocess(M.flat(), n, p, Y, k, sw, self.fit_intercept)
        l1r = float(self.l1_ratio); a = float(self.alpha)
        if self.selection not in ('cyclic', 'random'):
            raise ValueError("selection must be 'cyclic' or 'random'.")
        Xt = D.T(Xc, n, p)
        W = _array.array('d', bytes(8 * p * k)); its, gaps = [], []
        seed = _random.Random(self.random_state).getrandbits(63) if self.random_state is not None else _random.getrandbits(63)
        prev = None
        if self.warm_start and hasattr(self, 'coef_'):
            prev = self.coef_ if not one else [self.coef_]
        for t in range(k):
            yt = _array.array('d', Yc[t::k]) if k > 1 else Yc
            w0 = None if prev is None else _array.array('d', prev[t])
            w, gap, tol_used, it = _L.enet_cd(Xt, n, p, yt, a * l1r * n, a * (1 - l1r) * n, int(self.max_iter), float(self.tol),
                                              int(bool(self.positive)), int(self.selection == 'random'), seed, w0)
            w = D.d(w); its.append(it); gaps.append(gap / n)
            for j in range(p):
                W[j * k + t] = w[j]
            if it >= self.max_iter and gap > tol_used:
                import warnings
                warnings.warn(f'Objective did not converge (duality gap {gap:.3g} > tolerance {tol_used:.3g}); increase max_iter.',
                              RuntimeWarning, stacklevel=2)
        _set_coef(self, W, p, k, xo, yo, one, self.fit_intercept)
        self.n_iter_ = its[0] if one else its
        self.dual_gap_ = gaps[0] if one else gaps
        self.n_features_in_ = p
        return self

    @property
    def sparse_coef_(self):
        return self.coef_


class Lasso(ElasticNet):
    def __init__(self, alpha=1.0, *, fit_intercept=True, precompute=False, copy_X=True, max_iter=1000, tol=1e-4, warm_start=False,
                 positive=False, random_state=None, selection='cyclic'):
        super().__init__(alpha=alpha, l1_ratio=1.0, fit_intercept=fit_intercept, precompute=precompute, max_iter=max_iter,
                         copy_X=copy_X, tol=tol, warm_start=warm_start, positive=positive, random_state=random_state,
                         selection=selection)

    @classmethod
    def _param_names(cls):
        return [k for k in super()._param_names() if k != 'l1_ratio']


# ======================================================================= logistic regression
class LogisticRegression(LinearClassifierMixin, BaseEstimator):
    """Minimises sum_i w_i loss_i + alpha (l1_ratio ||W||_1 + (1 - l1_ratio) / 2 ||W||^2), alpha = 1 / C (scikit-learn 1.10).
    The older penalty= / C= spelling is accepted too. Two classes use one logit, more the multinomial softmax."""

    def __init__(self, *, alpha=1.0, C='deprecated', l1_ratio=0.0, penalty='deprecated', dual='deprecated', tol=1e-4,
                 fit_intercept=True, intercept_scaling='deprecated', class_weight=None, random_state=None, solver='auto',
                 max_iter=100, verbose=0, warm_start=False, multi_class='deprecated', n_jobs=None):
        self.alpha = alpha
        self.C = C
        self.l1_ratio = l1_ratio
        self.penalty = penalty
        self.dual = dual
        self.tol = tol
        self.fit_intercept = fit_intercept
        self.intercept_scaling = intercept_scaling
        self.class_weight = class_weight
        self.random_state = random_state
        self.solver = solver
        self.max_iter = max_iter
        self.verbose = verbose
        self.warm_start = warm_start
        self.multi_class = multi_class
        self.n_jobs = n_jobs

    def _strength(self):
        """(strength, l1_ratio)"""
        l1r = 0.0 if self.l1_ratio is None else float(self.l1_ratio)
        pen = self.penalty
        if pen not in ('deprecated',):
            if pen in (None, 'none'):
                return 0.0, 0.0
            if pen == 'l1':
                l1r = 1.0
            elif pen == 'l2':
                l1r = 0.0
            elif pen == 'elasticnet':
                l1r = 0.5 if self.l1_ratio in (None, 0.0) else float(self.l1_ratio)
            else:
                raise ValueError(f'Unknown penalty {pen!r}.')
        if self.C != 'deprecated':
            C = float(self.C)
            return (0.0 if math.isinf(C) else 1.0 / C), l1r
        return float(self.alpha), l1r

    def fit(self, X, y, sample_weight=None):
        M = Matrix(X); n, p = M.n, M.p
        flat = M.flat()
        if not isinstance(flat, _array.array):
            flat = D.d(bytes(flat.cast('B')))
        classes, codes = _encode(_vector(y, n))
        K = len(classes)
        if K < 2:
            raise ValueError('LogisticRegression needs at least two classes.')
        self.classes_ = classes
        sw = _row_weights(_weights(sample_weight, n), _class_weights(self.class_weight, classes, codes, n), codes, n)
        strength, l1r = self._strength()
        rows = 1 if K == 2 else K
        q = p + 1
        if l1r == 0.0 or strength == 0.0:
            C = 1e12 if strength == 0 else 1.0 / strength
            coef, it = _ML.logreg(flat, _array.array('d', [float(c) for c in codes]), sw, n, p, K, C,
                                  1 if self.fit_intercept else 0, max(int(self.max_iter), 200), float(self.tol) * 1e-2)
            coef = D.d(coef)
        else:
            if rows == 1:
                Y = _array.array('d', [float(c) for c in codes])
            else:
                Y = _array.array('d', bytes(8 * n * K))
                for i, c in enumerate(codes):
                    Y[i * K + c] = 1.0
            W0 = None
            if self.warm_start and hasattr(self, 'coef_') and len(self.coef_) == rows:
                W0 = _array.array('d', [v for r, b in zip(self.coef_, self.intercept_) for v in list(r) + [b]])
            coef, it = _L.prox_logistic(flat, n, p, Y, rows, sw, strength * l1r, strength * (1 - l1r), int(bool(self.fit_intercept)),
                                        max(int(self.max_iter) * 50, 1000), float(self.tol) * 1e-2, W0)
            coef = D.d(coef)
        self.coef_ = [list(coef[k * q:k * q + p]) for k in range(rows)]
        self.intercept_ = [coef[k * q + p] if self.fit_intercept else 0.0 for k in range(rows)]
        self.n_iter_ = [it]
        self.n_features_in_ = p
        return self

    def predict_proba(self, X):
        S, n, k = self._scores(X)
        if k == 1:
            out = []
            for s in S:
                e = 1.0 / (1.0 + math.exp(-s)) if s >= 0 else math.exp(s) / (1.0 + math.exp(s))
                out.append([1.0 - e, e])
            return out
        return D.softmax_rows(S, n, k)

    def predict_log_proba(self, X):
        S, n, k = self._scores(X)
        if k == 1:
            out = []
            for s in S:
                l1 = -math.log1p(math.exp(-s)) if s >= 0 else s - math.log1p(math.exp(s))
                l0 = -math.log1p(math.exp(s)) if s <= 0 else -s - math.log1p(math.exp(-s))
                out.append([l0, l1])
            return out
        return D.softmax_rows(S, n, k, log=True)


# ======================================================================= stochastic gradient descent
_CLS_LOSS = {'hinge': 0, 'log_loss': 1, 'log': 1, 'modified_huber': 2, 'squared_hinge': 3, 'perceptron': 4,
             'squared_error': 5, 'huber': 6, 'epsilon_insensitive': 7, 'squared_epsilon_insensitive': 8}
_REG_LOSS = {'squared_error': 5, 'huber': 6, 'epsilon_insensitive': 7, 'squared_epsilon_insensitive': 8}
_PEN = {None: 0, 'none': 0, 'l2': 1, 'l1': 2, 'elasticnet': 3}
_LR = {'constant': 0, 'optimal': 1, 'invscaling': 2, 'adaptive': 3, 'pa1': 4, 'pa2': 5}


class _BaseSGD(BaseEstimator):
    def _codes(self):
        if self.penalty not in _PEN:
            raise ValueError(f'Unknown penalty {self.penalty!r}.')
        if self.learning_rate not in _LR:
            raise ValueError(f'Unknown learning_rate {self.learning_rate!r}.')
        lr = _LR[self.learning_rate]
        if lr in (0, 2, 3) and float(self.eta0) <= 0:
            raise ValueError('eta0 must be > 0 for this learning_rate.')
        return _PEN[self.penalty], lr

    def _seed(self):
        rs = self.random_state
        return _random.Random(rs).getrandbits(63) if rs is not None else _random.getrandbits(63)

    def _avg(self):
        a = self.average
        return 0 if a is False or a is None else (1 if a is True else int(a))

    def _vmask(self, n, codes=None):
        if not self.early_stopping:
            return None
        rng = _random.Random(self.random_state)
        mask = bytearray(n)
        if codes is None:
            idx = list(range(n)); rng.shuffle(idx)
            for i in idx[:max(1, int(round(self.validation_fraction * n)))]:
                mask[i] = 1
        else:                                   # stratified
            by = {}
            for i, c in enumerate(codes):
                by.setdefault(c, []).append(i)
            for c, ids in by.items():
                rng.shuffle(ids)
                for i in ids[:max(1, int(round(self.validation_fraction * len(ids))))]:
                    mask[i] = 1
        return bytes(mask)

    def _run(self, flat, n, p, y, sw, loss, w0, b0, vmask, eps, C=1.0):
        pen, lr = self._codes()
        tol = -math.inf if self.tol is None else float(self.tol)
        eta0 = float(self.eta0)
        if lr >= 4:
            C = float(getattr(self, 'C', eta0))
        w, b, it, t, aw, ab = _L.sgd(flat, n, p, y, sw, loss, pen, float(self.alpha), float(self.l1_ratio), C, lr, eta0,
                                     float(self.power_t), float(eps), int(self.max_iter), tol, int(self.n_iter_no_change),
                                     int(bool(self.shuffle)), self._seed(), int(bool(self.fit_intercept)), self._avg(), w0, b0,
                                     vmask, float(getattr(self, 't_', 1.0) if self.warm_start else 1.0))
        if self._avg():
            return D.d(aw), ab, it, t
        return D.d(w), b, it, t


class SGDClassifier(LinearClassifierMixin, _BaseSGD):
    def __init__(self, loss='hinge', *, penalty='l2', alpha=0.0001, l1_ratio=0.15, fit_intercept=True, max_iter=1000, tol=1e-3,
                 shuffle=True, verbose=0, epsilon=0.1, n_jobs=None, random_state=None, learning_rate='optimal', eta0=0.01,
                 power_t=0.5, early_stopping=False, validation_fraction=0.1, n_iter_no_change=5, class_weight=None,
                 warm_start=False, average=False):
        self.loss = loss
        self.penalty = penalty
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.fit_intercept = fit_intercept
        self.max_iter = max_iter
        self.tol = tol
        self.shuffle = shuffle
        self.verbose = verbose
        self.epsilon = epsilon
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.learning_rate = learning_rate
        self.eta0 = eta0
        self.power_t = power_t
        self.early_stopping = early_stopping
        self.validation_fraction = validation_fraction
        self.n_iter_no_change = n_iter_no_change
        self.class_weight = class_weight
        self.warm_start = warm_start
        self.average = average

    def fit(self, X, y, coef_init=None, intercept_init=None, sample_weight=None):
        M = Matrix(X); n, p = M.n, M.p
        if self.loss not in _CLS_LOSS:
            raise ValueError(f'Unknown loss {self.loss!r}.')
        loss = _CLS_LOSS[self.loss]
        classes, codes = _encode(_vector(y, n))
        K = len(classes)
        if K < 2:
            raise ValueError('The number of classes has to be greater than one.')
        self.classes_ = classes
        sw = _row_weights(_weights(sample_weight, n), _class_weights(self.class_weight, classes, codes, n), codes, n)
        vmask = self._vmask(n, codes)
        flat = M.flat()
        problems = [1] if K == 2 else list(range(K))
        coef, icpt, its, ts = [], [], [], []
        old = self.coef_ if (self.warm_start and hasattr(self, 'coef_')) else None
        if coef_init is not None:
            old = coef_init if isinstance(coef_init[0], (list, tuple)) or hasattr(coef_init[0], 'tolist') else [coef_init]
        for r, cls in enumerate(problems):
            yb = _array.array('d', [1.0 if c == cls else -1.0 for c in codes])
            w0 = None if old is None else _array.array('d', [float(v) for v in old[r]])
            b0 = 0.0
            if intercept_init is not None:
                b0 = float(intercept_init[r])
            elif old is not None and hasattr(self, 'intercept_'):
                b0 = float(self.intercept_[r])
            w, b, it, t = self._run(flat, n, p, yb, sw, loss, w0, b0, vmask, self.epsilon)
            coef.append(list(w)); icpt.append(b); its.append(it); ts.append(t)
        self.coef_, self.intercept_ = coef, icpt
        self.n_iter_ = max(its)
        self.t_ = ts[-1]
        self.n_features_in_ = p
        return self

    def partial_fit(self, X, y, classes=None, sample_weight=None):
        saved = (self.max_iter, self.tol, self.warm_start)
        self.max_iter, self.tol, self.warm_start = 1, None, True
        try:
            if classes is not None and not hasattr(self, 'classes_'):
                pass
            return self.fit(X, y, sample_weight=sample_weight)
        finally:
            self.max_iter, self.tol, self.warm_start = saved

    @_available_if(lambda self: self.loss in ('log_loss', 'log', 'modified_huber'))
    def predict_proba(self, X):
        S, n, k = self._scores(X)
        if self.loss in ('log_loss', 'log'):
            sig = lambda z: 1.0 / (1.0 + math.exp(-z)) if z >= 0 else math.exp(z) / (1.0 + math.exp(z))
            if k == 1:
                return [[1 - sig(s), sig(s)] for s in S]
            out = []
            for i in range(n):
                r = [sig(v) for v in S[i * k:(i + 1) * k]]; s = sum(r)
                out.append([v / s for v in r] if s > 0 else [1.0 / k] * k)
            return out
        if self.loss == 'modified_huber':
            clip = lambda z: (min(max(z, -1.0), 1.0) + 1.0) / 2.0
            if k == 1:
                return [[1 - clip(s), clip(s)] for s in S]
            out = []
            for i in range(n):
                r = [clip(v) for v in S[i * k:(i + 1) * k]]; s = sum(r)
                out.append([v / s for v in r] if s > 0 else [1.0 / k] * k)
            return out
        raise AttributeError(f"probability estimates are not available for loss={self.loss!r}")

    @_available_if(lambda self: self.loss in ('log_loss', 'log', 'modified_huber'))
    def predict_log_proba(self, X):
        return [[math.log(v) if v > 0 else -math.inf for v in r] for r in self.predict_proba(X)]


class Perceptron(SGDClassifier):
    def __init__(self, *, penalty=None, alpha=0.0001, l1_ratio=0.15, fit_intercept=True, max_iter=1000, tol=1e-3, shuffle=True,
                 verbose=0, eta0=1.0, n_jobs=None, random_state=0, early_stopping=False, validation_fraction=0.1,
                 n_iter_no_change=5, class_weight=None, warm_start=False):
        super().__init__(loss='perceptron', penalty=penalty, alpha=alpha, l1_ratio=l1_ratio, fit_intercept=fit_intercept,
                         max_iter=max_iter, tol=tol, shuffle=shuffle, verbose=verbose, eta0=eta0, n_jobs=n_jobs,
                         random_state=random_state, learning_rate='constant', early_stopping=early_stopping,
                         validation_fraction=validation_fraction, n_iter_no_change=n_iter_no_change,
                         class_weight=class_weight, warm_start=warm_start)

    @classmethod
    def _param_names(cls):
        drop = {'loss', 'learning_rate', 'power_t', 'epsilon', 'average'}
        return [k for k in super()._param_names() if k not in drop]


class PassiveAggressiveClassifier(SGDClassifier):
    def __init__(self, *, C=1.0, fit_intercept=True, max_iter=1000, tol=1e-3, early_stopping=False, validation_fraction=0.1,
                 n_iter_no_change=5, shuffle=True, verbose=0, loss='hinge', n_jobs=None, random_state=None, warm_start=False,
                 class_weight=None, average=False):
        self.C = C
        self.pa_loss = loss
        super().__init__(loss='hinge', penalty=None, alpha=1.0, fit_intercept=fit_intercept, max_iter=max_iter, tol=tol,
                         shuffle=shuffle, verbose=verbose, n_jobs=n_jobs, random_state=random_state,
                         learning_rate='pa1' if loss == 'hinge' else 'pa2', eta0=1.0, early_stopping=early_stopping,
                         validation_fraction=validation_fraction, n_iter_no_change=n_iter_no_change, class_weight=class_weight,
                         warm_start=warm_start, average=average)

    def get_params(self, deep=True):
        out = {k: getattr(self, k) for k in ('C', 'fit_intercept', 'max_iter', 'tol', 'early_stopping', 'validation_fraction',
                                              'n_iter_no_change', 'shuffle', 'verbose', 'n_jobs', 'random_state', 'warm_start',
                                              'class_weight', 'average')}
        out['loss'] = self.pa_loss
        return out

    def set_params(self, **params):
        if 'loss' in params:
            self.pa_loss = params.pop('loss'); self.learning_rate = 'pa1' if self.pa_loss == 'hinge' else 'pa2'
        return super().set_params(**params)


class SGDRegressor(_BaseSGD, _Regressor):
    def __init__(self, loss='squared_error', *, penalty='l2', alpha=0.0001, l1_ratio=0.15, fit_intercept=True, max_iter=1000,
                 tol=1e-3, shuffle=True, verbose=0, epsilon=0.1, random_state=None, learning_rate='invscaling', eta0=0.01,
                 power_t=0.25, early_stopping=False, validation_fraction=0.1, n_iter_no_change=5, warm_start=False,
                 average=False):
        self.loss = loss
        self.penalty = penalty
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.fit_intercept = fit_intercept
        self.max_iter = max_iter
        self.tol = tol
        self.shuffle = shuffle
        self.verbose = verbose
        self.epsilon = epsilon
        self.random_state = random_state
        self.learning_rate = learning_rate
        self.eta0 = eta0
        self.power_t = power_t
        self.early_stopping = early_stopping
        self.validation_fraction = validation_fraction
        self.n_iter_no_change = n_iter_no_change
        self.warm_start = warm_start
        self.average = average

    def fit(self, X, y, coef_init=None, intercept_init=None, sample_weight=None):
        M = Matrix(X); n, p = M.n, M.p
        if self.loss not in _REG_LOSS:
            raise ValueError(f'Unknown loss {self.loss!r}.')
        yv = _array.array('d', [float(v) for v in _vector(y, n)])
        sw = _weights(sample_weight, n)
        w0 = None; b0 = 0.0
        if coef_init is not None:
            w0 = _array.array('d', [float(v) for v in coef_init])
        elif self.warm_start and hasattr(self, 'coef_'):
            w0 = _array.array('d', self.coef_); b0 = float(self.intercept_)
        if intercept_init is not None:
            b0 = float(intercept_init if not isinstance(intercept_init, (list, tuple)) else intercept_init[0])
        w, b, it, t = self._run(M.flat(), n, p, yv, sw, _REG_LOSS[self.loss], w0, b0, self._vmask(n), self.epsilon)
        self.coef_, self.intercept_ = list(w), b
        self.n_iter_, self.t_ = it, t
        self.n_features_in_ = p
        return self

    def partial_fit(self, X, y, sample_weight=None):
        saved = (self.max_iter, self.tol, self.warm_start)
        self.max_iter, self.tol, self.warm_start = 1, None, True
        try:
            return self.fit(X, y, sample_weight=sample_weight)
        finally:
            self.max_iter, self.tol, self.warm_start = saved


class PassiveAggressiveRegressor(SGDRegressor):
    def __init__(self, *, C=1.0, fit_intercept=True, max_iter=1000, tol=1e-3, early_stopping=False, validation_fraction=0.1,
                 n_iter_no_change=5, shuffle=True, verbose=0, loss='epsilon_insensitive', epsilon=0.1, random_state=None,
                 warm_start=False, average=False):
        self.C = C
        self.pa_loss = loss
        super().__init__(loss=loss, penalty=None, alpha=1.0, fit_intercept=fit_intercept, max_iter=max_iter, tol=tol,
                         shuffle=shuffle, verbose=verbose, epsilon=epsilon, random_state=random_state,
                         learning_rate='pa1' if loss == 'epsilon_insensitive' else 'pa2', eta0=1.0,
                         early_stopping=early_stopping, validation_fraction=validation_fraction,
                         n_iter_no_change=n_iter_no_change, warm_start=warm_start, average=average)

    def get_params(self, deep=True):
        out = {k: getattr(self, k) for k in ('C', 'fit_intercept', 'max_iter', 'tol', 'early_stopping', 'validation_fraction',
                                              'n_iter_no_change', 'shuffle', 'verbose', 'epsilon', 'random_state',
                                              'warm_start', 'average')}
        out['loss'] = self.pa_loss
        return out


# ======================================================================= Bayesian linear regression
def _var(v):
    n = len(v)
    if not n:
        return 0.0
    m = sum(v) / n
    return sum((x - m) ** 2 for x in v) / n


class BayesianRidge(_Regressor):
    def __init__(self, *, max_iter=300, tol=1e-3, alpha_1=1e-6, alpha_2=1e-6, lambda_1=1e-6, lambda_2=1e-6, alpha_init=None,
                 lambda_init=None, compute_score=False, fit_intercept=True, copy_X=True, verbose=False):
        self.max_iter = max_iter
        self.tol = tol
        self.alpha_1 = alpha_1
        self.alpha_2 = alpha_2
        self.lambda_1 = lambda_1
        self.lambda_2 = lambda_2
        self.alpha_init = alpha_init
        self.lambda_init = lambda_init
        self.compute_score = compute_score
        self.fit_intercept = fit_intercept
        self.copy_X = copy_X
        self.verbose = verbose

    def fit(self, X, y, sample_weight=None):
        M = Matrix(X); n, p = M.n, M.p
        Y = _array.array('d', [float(v) for v in _vector(y, n)])
        sw = _weights(sample_weight, n)
        Xc, yc, xo, yo = _preprocess(M.flat(), n, p, Y, 1, sw, self.fit_intercept)
        self.X_offset_ = list(xo)
        a1, a2, l1, l2 = self.alpha_1, self.alpha_2, self.lambda_1, self.lambda_2
        alpha_ = self.alpha_init if self.alpha_init is not None else 1.0 / (_var(yc) + _EPS)
        lambda_ = self.lambda_init if self.lambda_init is not None else 1.0
        XTy = D.gemm(Xc, p, n, yc, 1, ta=True)
        U, S, Vt = D.svd(Xc, n, p)
        r = len(S)
        ev = [s * s for s in S]
        self.scores_ = []

        def update(alpha_, lambda_):
            if n > p:
                # coef = Vh^T diag(1 / (ev + l/a)) Vh X^T y
                t = D.gemm(Vt, r, p, XTy, 1)
                t = _array.array('d', [t[i] / (ev[i] + lambda_ / alpha_) for i in range(r)])
                coef = D.gemm(Vt, p, r, t, 1, ta=True)
            else:
                t = D.gemm(U, r, n, yc, 1, ta=True)                         # U^T y
                t = _array.array('d', [t[i] / (ev[i] + lambda_ / alpha_) for i in range(r)])
                t = D.gemm(U, n, r, t, 1)                                   # U diag U^T y
                coef = D.gemm(Xc, p, n, t, 1, ta=True)
            res = D.gemm(Xc, n, p, coef, 1)
            rmse = sum((a - b) ** 2 for a, b in zip(yc, res))
            return coef, rmse

        coef_old = None
        it = 0
        for it in range(self.max_iter):
            coef, rmse = update(alpha_, lambda_)
            if self.compute_score:
                self.scores_.append(self._lml(n, p, ev, alpha_, lambda_, coef, rmse))
            gamma = sum(alpha_ * e / (lambda_ + alpha_ * e) for e in ev)
            lambda_ = (gamma + 2 * l1) / (sum(c * c for c in coef) + 2 * l2)
            alpha_ = (n - gamma + 2 * a1) / (rmse + 2 * a2)
            if coef_old is not None and sum(abs(a - b) for a, b in zip(coef_old, coef)) < self.tol:
                break
            coef_old = coef
        self.n_iter_ = it + 1
        self.alpha_, self.lambda_ = alpha_, lambda_
        coef, rmse = update(alpha_, lambda_)
        if self.compute_score:
            self.scores_.append(self._lml(n, p, ev, alpha_, lambda_, coef, rmse))
        # sigma = (1/alpha) Vh^T diag(1/(ev + l/a)) Vh
        sc = _array.array('d', [1.0 / (ev[i] + lambda_ / alpha_) for i in range(r)])
        SV = D.d(_K.rowscale(Vt, r, p, sc))
        Sig = D.gemm(Vt, p, r, SV, p, ta=True)
        self.sigma_ = D.rows(D.d(_K.ewise(Sig, None, p * p, 2, 1.0 / alpha_)), p, p)
        _set_coef(self, coef, p, 1, xo, yo, True, self.fit_intercept)
        self.n_features_in_ = p
        return self

    def _lml(self, n, p, ev, alpha_, lambda_, coef, rmse):
        a1, a2, l1, l2 = self.alpha_1, self.alpha_2, self.lambda_1, self.lambda_2
        if n > p:
            logdet = -sum(math.log(lambda_ + alpha_ * e) for e in ev)
        else:
            full = [lambda_] * p
            for i, e in enumerate(ev[:n]):
                full[i] += alpha_ * e
            logdet = -sum(math.log(v) for v in full)
        s = l1 * math.log(lambda_) - l2 * lambda_ + a1 * math.log(alpha_) - a2 * alpha_
        s += 0.5 * (p * math.log(lambda_) + n * math.log(alpha_) - alpha_ * rmse - lambda_ * sum(c * c for c in coef)
                    + logdet - n * math.log(2 * math.pi))
        return s

    def predict(self, X, return_std=False):
        mean = super().predict(X)
        if not return_std:
            return mean
        M = self._check(X); p = M.p
        Xc = D.center(M.flat(), M.n, p, self.X_offset_) if self.fit_intercept else M.flat()
        Sig = _array.array('d', [v for r in self.sigma_ for v in r])
        XS = D.gemm(Xc, M.n, p, Sig, p)
        prod = D.d(_K.ewise(XS, Xc, M.n * p, 1, 0.0))
        tot = D.gemm(prod, M.n, p, _array.array('d', [1.0] * p), 1)
        return mean, [math.sqrt(max(v, 0.0) + 1.0 / self.alpha_) for v in tot]


class ARDRegression(_Regressor):
    def __init__(self, *, max_iter=300, tol=1e-3, alpha_1=1e-6, alpha_2=1e-6, lambda_1=1e-6, lambda_2=1e-6, compute_score=False,
                 threshold_lambda=1e4, fit_intercept=True, copy_X=True, verbose=False):
        self.max_iter = max_iter
        self.tol = tol
        self.alpha_1 = alpha_1
        self.alpha_2 = alpha_2
        self.lambda_1 = lambda_1
        self.lambda_2 = lambda_2
        self.compute_score = compute_score
        self.threshold_lambda = threshold_lambda
        self.fit_intercept = fit_intercept
        self.copy_X = copy_X
        self.verbose = verbose

    def fit(self, X, y):
        M = Matrix(X); n, p = M.n, M.p
        Y = _array.array('d', [float(v) for v in _vector(y, n)])
        Xc, yc, xo, yo = _preprocess(M.flat(), n, p, Y, 1, None, self.fit_intercept)
        self.X_offset_ = list(xo)
        Xt = D.T(Xc, n, p)                                                   # columns as rows, for selecting features
        coef = [0.0] * p
        alpha_ = 1.0 / (_var(yc) + _EPS)
        lam = [1.0] * p
        keep = [True] * p
        a1, a2, l1, l2 = self.alpha_1, self.alpha_2, self.lambda_1, self.lambda_2
        self.scores_ = []

        def sigma_of(alpha_, lam, keep):
            ks = [j for j in range(p) if keep[j]]; m = len(ks)
            Xk_t = _array.array('d')                                         # m x n (selected columns)
            for j in ks:
                Xk_t.extend(Xt[j * n:(j + 1) * n])
            if n >= m:
                G = _K.gram(D.T(Xk_t, m, n), n, m)                           # X_k^T X_k
                A = D.d(_K.ewise(G, None, m * m, 2, alpha_))
                A = D.d(_K.ewise(A, _array.array('d', [lam[j] for j in ks]), m, 4, 0.0))
                I = _array.array('d', bytes(8 * m * m))
                for i in range(m):
                    I[i * m + i] = 1.0
                Sg = D.pinv_sym_apply(A, m, I, m)
            else:
                inv = [1.0 / lam[j] for j in ks]
                Xs = D.d(_K.rowscale(Xk_t, m, n, _array.array('d', inv)))       # (X_k * inv)^T : m x n
                B = D.gemm(Xs, n, m, Xk_t, n, ta=True)                          # (X_k inv) X_k^T : n x n
                B = D.d(_K.ewise(B, None, n, 3, 1.0 / alpha_))
                I = _array.array('d', bytes(8 * n * n))
                for i in range(n):
                    I[i * n + i] = 1.0
                Bi = D.pinv_sym_apply(B, n, I, n)
                T1 = D.gemm(Bi, n, n, Xs, m, tb=True)                           # Bi (X_k inv) : n x m
                Sg = D.gemm(Xs, m, n, T1, m)                                    # inv X_k^T Bi X_k inv
                Sg = _array.array('d', [-v for v in Sg])
                for i in range(m):
                    Sg[i * m + i] += inv[i]
            return ks, Xk_t, Sg

        def coef_of(alpha_, ks, Xk_t, Sg):
            m = len(ks)
            t = D.gemm(Xk_t, m, n, yc, 1)                                       # X_k^T y
            c = D.gemm(Sg, m, m, t, 1)
            out = [0.0] * p
            for i, j in enumerate(ks):
                out[j] = alpha_ * c[i]
            return out

        coef_old = None
        it = 0
        for it in range(self.max_iter):
            ks, Xk_t, Sg = sigma_of(alpha_, lam, keep)
            coef = coef_of(alpha_, ks, Xk_t, Sg)
            res = D.gemm(Xc, n, p, _array.array('d', coef), 1)
            rmse = sum((a - b) ** 2 for a, b in zip(yc, res))
            m = len(ks)
            gamma = [1.0 - lam[j] * Sg[i * m + i] for i, j in enumerate(ks)]
            for i, j in enumerate(ks):
                lam[j] = (gamma[i] + 2 * l1) / (coef[j] ** 2 + 2 * l2)
            alpha_ = (n - sum(gamma) + 2 * a1) / (rmse + 2 * a2)
            if self.compute_score:
                s = sum(l1 * math.log(v) - l2 * v for v in lam) + a1 * math.log(alpha_) - a2 * alpha_
                self.scores_.append(s)
            keep = [v < self.threshold_lambda for v in lam]
            coef = [c if k else 0.0 for c, k in zip(coef, keep)]
            if coef_old is not None and sum(abs(a - b) for a, b in zip(coef_old, coef)) < self.tol:
                break
            coef_old = list(coef)
            if not any(keep):
                break
        self.n_iter_ = it + 1
        if any(keep):
            ks, Xk_t, Sg = sigma_of(alpha_, lam, keep)
            coef = coef_of(alpha_, ks, Xk_t, Sg)
            m = len(ks)
            self.sigma_ = D.rows(Sg, m, m)
        else:
            ks = []
            self.sigma_ = []
        self._keep_idx = ks
        self.alpha_, self.lambda_ = alpha_, lam
        _set_coef(self, _array.array('d', coef), p, 1, xo, yo, True, self.fit_intercept)
        self.n_features_in_ = p
        return self

    def predict(self, X, return_std=False):
        mean = super().predict(X)
        if not return_std:
            return mean
        M = self._check(X); p = M.p; ks = self._keep_idx; m = len(ks)
        Xc = D.center(M.flat(), M.n, p, self.X_offset_) if self.fit_intercept else M.flat()
        if not m:
            return mean, [math.sqrt(1.0 / self.alpha_)] * M.n
        Xk = D.T(D.take(D.T(Xc, M.n, p), p, M.n, ks), m, M.n)                 # n x m
        Sig = _array.array('d', [v for r in self.sigma_ for v in r])
        XS = D.gemm(Xk, M.n, m, Sig, m)
        prod = D.d(_K.ewise(XS, Xk, M.n * m, 1, 0.0))
        tot = D.gemm(prod, M.n, m, _array.array('d', [1.0] * m), 1)
        return mean, [math.sqrt(max(v, 0.0) + 1.0 / self.alpha_) for v in tot]


# ======================================================================= robust regression
class HuberRegressor(_Regressor):
    def __init__(self, *, epsilon=1.35, max_iter=100, alpha=0.0001, warm_start=False, fit_intercept=True, tol=1e-5):
        self.epsilon = epsilon
        self.max_iter = max_iter
        self.alpha = alpha
        self.warm_start = warm_start
        self.fit_intercept = fit_intercept
        self.tol = tol

    def fit(self, X, y, sample_weight=None):
        from vectorphile.ml.gaussian_process import _lbfgsb
        M = Matrix(X); n, p = M.n, M.p
        flat = M.flat()
        yv = _array.array('d', [float(v) for v in _vector(y, n)])
        sw = _weights(sample_weight, n) or _array.array('d', [1.0] * n)
        if self.epsilon < 1.0:
            raise ValueError('epsilon should be >= 1.0.')
        eps, alpha, fi = float(self.epsilon), float(self.alpha), bool(self.fit_intercept)
        nsw = sum(sw)

        def fg(par):
            w = _array.array('d', par[:p]); b = par[p] if fi else 0.0; sigma = par[-1]
            z = D.gemm(flat, n, p, w, 1)
            lin = [yv[i] - z[i] - b for i in range(n)]
            g_w_coef = _array.array('d', bytes(8 * n))             # per-row coefficient of x_i in the gradient
            sq = 0.0; out_loss = 0.0; n_sw_out = 0.0; gb = 0.0
            for i in range(n):
                r = lin[i]; ar = abs(r); s = sw[i]
                if ar > eps * sigma:
                    out_loss += s * ar; n_sw_out += s
                    sgn = -1.0 if r < 0 else 1.0
                    g_w_coef[i] = -2.0 * eps * s * sgn
                    gb += -2.0 * eps * s * sgn
                else:
                    sq += s * r * r
                    g_w_coef[i] = -2.0 / sigma * s * r
                    gb += -2.0 / sigma * s * r
            outlier_loss = 2 * eps * out_loss - sigma * n_sw_out * eps * eps
            squared_loss = sq / sigma
            gw = D.gemm(flat, p, n, g_w_coef, 1, ta=True)
            grad = [gw[j] + 2 * alpha * w[j] for j in range(p)]
            if fi:
                grad.append(gb)
            grad.append(nsw - n_sw_out * eps * eps - squared_loss / sigma)
            loss = nsw * sigma + squared_loss + outlier_loss + alpha * sum(v * v for v in w)
            return loss, grad

        if self.warm_start and hasattr(self, 'coef_'):
            x0 = list(self.coef_) + ([self.intercept_] if fi else []) + [self.scale_]
        else:
            x0 = [0.0] * (p + (1 if fi else 0)) + [1.0]
        bounds = [(-math.inf, math.inf)] * (len(x0) - 1) + [(_EPS * 10, math.inf)]
        par, f = _lbfgsb(fg, x0, bounds, max_iter=int(self.max_iter), pgtol=float(self.tol))
        self.n_iter_ = int(self.max_iter)
        self.scale_ = par[-1]
        self.coef_ = list(par[:p])
        self.intercept_ = par[p] if fi else 0.0
        z = D.gemm(flat, n, p, _array.array('d', self.coef_), 1)
        self.outliers_ = [abs(yv[i] - z[i] - self.intercept_) > eps * self.scale_ for i in range(n)]
        self.n_features_in_ = p
        return self


def _median(v):
    s = sorted(v); n = len(s)
    if not n:
        return 0.0
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


class RANSACRegressor(BaseEstimator):
    def __init__(self, estimator=None, *, min_samples=None, residual_threshold=None, is_data_valid=None, is_model_valid=None,
                 max_trials=100, max_skips=math.inf, stop_n_inliers=math.inf, stop_score=math.inf, stop_probability=0.99,
                 loss='absolute_error', random_state=None):
        self.estimator = estimator
        self.min_samples = min_samples
        self.residual_threshold = residual_threshold
        self.is_data_valid = is_data_valid
        self.is_model_valid = is_model_valid
        self.max_trials = max_trials
        self.max_skips = max_skips
        self.stop_n_inliers = stop_n_inliers
        self.stop_score = stop_score
        self.stop_probability = stop_probability
        self.loss = loss
        self.random_state = random_state

    @staticmethod
    def _dynamic_max_trials(n_inliers, n_samples, min_samples, probability):
        inlier_ratio = n_inliers / float(n_samples)
        nom = max(_EPS, 1 - probability)
        denom = max(_EPS, 1 - inlier_ratio ** min_samples)
        if nom == 1:
            return 0
        if denom == 1:
            return math.inf
        return abs(math.ceil(math.log(nom) / math.log(denom)))

    def fit(self, X, y, sample_weight=None):
        M = Matrix(X).copy(); n, p = M.n, M.p
        flat = M.flat()
        yl = [float(v) for v in _vector(y, n)]
        base = self.estimator if self.estimator is not None else LinearRegression()
        ms = self.min_samples
        if ms is None:
            ms = p + 1
        elif 0 < ms < 1:
            ms = int(math.ceil(ms * n))
        ms = int(ms)
        if ms > n:
            raise ValueError(f'min_samples ({ms}) may not be larger than the number of samples ({n}).')
        thr = self.residual_threshold
        if thr is None:
            med = _median(yl); thr = _median([abs(v - med) for v in yl])
        if self.loss == 'absolute_error':
            lossf = lambda a, b: abs(a - b)
        elif self.loss == 'squared_error':
            lossf = lambda a, b: (a - b) ** 2
        elif callable(self.loss):
            lossf = None
        else:
            raise ValueError(f'Unknown loss {self.loss!r}.')
        rng = _random.Random(self.random_state)
        best_n, best_score, best_mask = -1, -math.inf, None
        n_trials = skip_no_inl = skip_inv_data = skip_inv_model = 0
        max_trials = self.max_trials
        sw = None if sample_weight is None else [float(v) for v in _vector(sample_weight, n, 'sample_weight')]
        rows = lambda idx: _matrix_rows(flat, p, idx)
        while n_trials < max_trials:
            n_trials += 1
            if skip_no_inl + skip_inv_data + skip_inv_model > self.max_skips:
                break
            sub = rng.sample(range(n), ms)
            Xs, ys = rows(sub), [yl[i] for i in sub]
            if self.is_data_valid is not None and not self.is_data_valid(Xs, ys):
                skip_inv_data += 1; continue
            est = clone(base)
            if sw is None:
                est.fit(Xs, ys)
            else:
                est.fit(Xs, ys, sample_weight=[sw[i] for i in sub])
            if self.is_model_valid is not None and not self.is_model_valid(est, Xs, ys):
                skip_inv_model += 1; continue
            pred = est.predict(M)
            if lossf is None:
                res = list(self.loss(yl, pred))
            else:
                res = [lossf(a, b) for a, b in zip(yl, pred)]
            mask = [r <= thr for r in res]
            ninl = sum(mask)
            if ninl < best_n:
                continue
            if ninl == 0:
                skip_no_inl += 1; continue
            inl = [i for i in range(n) if mask[i]]
            score = est.score(rows(inl), [yl[i] for i in inl])
            if ninl == best_n and score < best_score:
                continue
            best_n, best_score, best_mask = ninl, score, mask
            max_trials = min(max_trials, self._dynamic_max_trials(best_n, n, ms, self.stop_probability))
            if best_n >= self.stop_n_inliers or best_score >= self.stop_score:
                break
        if best_mask is None:
            raise ValueError('RANSAC could not find a valid consensus set; all trials were skipped or had no inliers.')
        inl = [i for i in range(n) if best_mask[i]]
        est = clone(base)
        if sw is None:
            est.fit(rows(inl), [yl[i] for i in inl])
        else:
            est.fit(rows(inl), [yl[i] for i in inl], sample_weight=[sw[i] for i in inl])
        self.estimator_ = est
        self.inlier_mask_ = best_mask
        self.n_trials_ = n_trials
        self.n_skips_no_inliers_, self.n_skips_invalid_data_, self.n_skips_invalid_model_ = skip_no_inl, skip_inv_data, skip_inv_model
        self.n_features_in_ = p
        return self

    def predict(self, X):
        return self.estimator_.predict(X)

    def score(self, X, y):
        return self.estimator_.score(X, y)


def _matrix_rows(flat, p, idx):
    m = Matrix.__new__(Matrix)
    m.buf, m.n, m.p = D.take(flat, len(flat) // p if p else 0, p, idx), len(idx), p
    return m


class TheilSenRegressor(_Regressor):
    def __init__(self, *, fit_intercept=True, max_subpopulation=1e4, n_subsamples=None, max_iter=300, tol=1e-3,
                 random_state=None, n_jobs=None, verbose=False):
        self.fit_intercept = fit_intercept
        self.max_subpopulation = max_subpopulation
        self.n_subsamples = n_subsamples
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.verbose = verbose

    def fit(self, X, y):
        from itertools import combinations
        M = Matrix(X); n, p = M.n, M.p
        flat = M.flat()
        yl = _array.array('d', [float(v) for v in _vector(y, n)])
        q = p + 1 if self.fit_intercept else p
        ns = self.n_subsamples if self.n_subsamples is not None else min(n, q)
        if ns < q and n >= q:
            raise ValueError(f'Invalid parameter since n_subsamples ({ns}) < n_features{" + 1" if self.fit_intercept else ""} ({q}).')
        if ns > n:
            raise ValueError(f'Invalid parameter since n_subsamples ({ns}) > n_samples ({n}).')
        total = math.comb(n, ns)
        npop = int(min(self.max_subpopulation, total))
        rng = _random.Random(self.random_state)
        if total <= self.max_subpopulation:
            subsets = list(combinations(range(n), ns))
        else:
            subsets = [rng.sample(range(n), ns) for _ in range(npop)]
        # design rows with a leading column of ones
        A = _array.array('d')
        if self.fit_intercept:
            for i in range(n):
                A.append(1.0); A.extend(flat[i * p:(i + 1) * p])
        else:
            A = _array.array('d', flat)
        W = _array.array('d')
        for sub in subsets:
            As = D.take(A, n, q, sub)
            W.extend(D.lstsq(As, ns, q, _array.array('d', [yl[i] for i in sub]), 1))
        m = len(subsets)
        it, med = _spatial_median(W, m, q, int(self.max_iter), float(self.tol))
        self.n_iter_ = it
        self.breakdown_ = 1 - (0.5 ** (1.0 / ns) if ns else 0.0)
        self.n_subpopulation_ = npop
        if self.fit_intercept:
            self.intercept_, self.coef_ = med[0], list(med[1:])
        else:
            self.intercept_, self.coef_ = 0.0, list(med)
        self.n_features_in_ = p
        return self


def _spatial_median(W, m, q, max_iter, tol):
    """modified Weiszfeld (Vardi & Zhang), as scikit-learn's _spatial_median"""
    if q == 1:
        return 1, [_median(list(W))]
    tol = tol ** 2
    old = list(D.col_means(W, m, q))
    it = 0
    for it in range(max_iter):
        d2 = D.d(_K.sqdist(W, m, _array.array('d', old), 1, q))
        norms = [math.sqrt(v) for v in d2]
        mask = [v >= _EPS for v in norms]
        in_x = 1 if sum(mask) < m else 0
        inv = _array.array('d', [1.0 / v if k else 0.0 for v, k in zip(norms, mask)])
        sum_inv = sum(inv)
        wx = D.gemm(inv, 1, m, W, q)                                  # sum_i x_i / |x_i - old|
        quot = [wx[j] - old[j] * sum_inv for j in range(q)]           # sum_i (x_i - old) / |.|
        qn = math.sqrt(sum(v * v for v in quot))
        if qn > _EPS:
            nd = [v / sum_inv for v in wx]
        else:
            nd = [1.0] * q; qn = 1.0
        new = [max(0.0, 1.0 - in_x / qn) * a + min(1.0, in_x / qn) * b for a, b in zip(nd, old)]
        if sum((a - b) ** 2 for a, b in zip(old, new)) < tol:
            old = new
            break
        old = new
    return it + 1, old


# ======================================================================= kernel ridge
def _kernel_spec(kernel, gamma, degree, coef0, p, params=None):
    params = dict(params or {})
    g = params.pop('gamma', gamma); dg = params.pop('degree', degree); c0 = params.pop('coef0', coef0)
    if kernel == 'linear':
        return (2, 0.0, 0.0, 0.0, 1.0)
    g = 1.0 / p if g is None else float(g)
    if kernel in ('rbf', 'gaussian'):
        return (0, 0.0, 0.0, 0.0, math.sqrt(2 * g))
    if kernel in ('poly', 'polynomial'):
        return (5, g, float(c0), float(dg), 1.0)
    if kernel == 'sigmoid':
        return (6, g, float(c0), 0.0, 1.0)
    if kernel == 'laplacian':
        return (7, g, 0.0, 0.0, 1.0)
    if kernel == 'cosine':
        return (8, 0.0, 0.0, 0.0, 1.0)
    raise ValueError(f'Unsupported kernel {kernel!r}; use linear, rbf, poly, sigmoid, laplacian, cosine, precomputed or a callable.')


def pairwise_kernels(X, Y=None, metric='linear', *, gamma=None, degree=3, coef0=1, **kwds):
    """Kernel matrix between the rows of X and Y (list of rows)."""
    A = Matrix(X); B = A if Y is None else Matrix(Y)
    return D.rows(_kmat(A, B, metric, gamma, degree, coef0, kwds), A.n, B.n)


def _kmat(A, B, kernel, gamma, degree, coef0, params):
    if callable(kernel):
        fa, fb = A.flat(), B.flat(); p = A.p
        out = _array.array('d')
        for i in range(A.n):
            x = list(fa[i * p:(i + 1) * p])
            out.extend(float(kernel(x, list(fb[j * p:(j + 1) * p]), **(params or {}))) for j in range(B.n))
        return out
    kind, a, b, c, scale = _kernel_spec(kernel, gamma, degree, coef0, A.p, params)
    fa, fb = A.flat(), B.flat()
    if scale != 1.0:
        fa = D.d(_K.ewise(fa, None, A.n * A.p, 2, scale)); fb = D.d(_K.ewise(fb, None, B.n * B.p, 2, scale))
    return D.d(_K.kernel(fa, A.n, fb, B.n, A.p, kind, a, b, c))


class KernelRidge(_Regressor):
    def __init__(self, alpha=1, *, kernel='linear', gamma=None, degree=3, coef0=1, kernel_params=None):
        self.alpha = alpha
        self.kernel = kernel
        self.gamma = gamma
        self.degree = degree
        self.coef0 = coef0
        self.kernel_params = kernel_params

    def _K(self, A, B):
        if self.kernel == 'precomputed':
            return A.flat()
        return _kmat(A, B, self.kernel, self.gamma, self.degree, self.coef0, self.kernel_params)

    def fit(self, X, y, sample_weight=None):
        M = Matrix(X).copy(); n = M.n
        Y, k, one = _targets(y, n)
        Kx = self._K(M, M)
        sw = _weights(sample_weight, n)
        if sw is not None:
            s = _array.array('d', [math.sqrt(v) for v in sw])
            Kx = D.d(_K.rowscale(D.T(D.d(_K.rowscale(Kx, n, n, s)), n, n), n, n, s))
            Y = D.d(_K.rowscale(Y, n, k, s))
        a = self.alpha
        al = [float(v) for v in (a.tolist() if hasattr(a, 'tolist') else a)] if isinstance(a, (list, tuple)) or hasattr(a, 'tolist') else [float(a)]
        if len(al) == 1:
            A = D.solve_spd(Kx, n, Y, k, jitter=al[0])
        else:
            A = _array.array('d', bytes(8 * n * k))
            for t in range(k):
                col = D.solve_spd(Kx, n, _array.array('d', Y[t::k]), 1, jitter=al[t])
                for i in range(n):
                    A[i * k + t] = col[i]
        if sw is not None:
            A = D.d(_K.rowscale(A, n, k, s))
        self._dual = A; self._k = k; self._one = one
        self.dual_coef_ = list(A) if one else D.rows(A, n, k)
        self.X_fit_ = M
        self.n_features_in_ = M.p
        return self

    def predict(self, X):
        if not hasattr(self, '_dual'):
            raise RuntimeError('KernelRidge is not fitted yet; call fit() first.')
        M = Matrix(X)
        if self.kernel != 'precomputed' and M.p != self.n_features_in_:
            raise ValueError(f'X has {M.p} features, the model was fitted with {self.n_features_in_}.')
        Kx = self._K(M, self.X_fit_)
        out = D.gemm(Kx, M.n, self.X_fit_.n, self._dual, self._k)
        return list(out) if self._one else D.rows(out, M.n, self._k)


__all__ = ['LinearRegression', 'Ridge', 'RidgeClassifier', 'Lasso', 'ElasticNet', 'LogisticRegression', 'SGDClassifier',
           'SGDRegressor', 'Perceptron', 'PassiveAggressiveClassifier', 'PassiveAggressiveRegressor', 'BayesianRidge',
           'ARDRegression', 'HuberRegressor', 'RANSACRegressor', 'TheilSenRegressor', 'KernelRidge', 'pairwise_kernels']
