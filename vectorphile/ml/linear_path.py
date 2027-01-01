"""Linear models chosen along a path: ridge and elastic net with built-in cross-validation, least angle regression,
orthogonal matching pursuit, multi-task lasso, generalized linear models and quantile regression."""
import math

from vectorphile.ml._arr import BaseEstimator, ClassifierMixin, ConvergenceWarning, RegressorMixin, classes_of, column, fitted, labels, np, r2_of, same_width, table, warnings
from vectorphile.ml.linear_model import _L, D, ElasticNet, Lasso, Ridge, _array
from vectorphile.ml.model_selection import check_cv

_EPS = 2.220446049250313e-16


def _y(y, n):
    """(y as n by k, whether it had one column)"""
    Y = np.array(y.to_numpy() if hasattr(y, 'to_numpy') else y, dtype='float64'); one = Y.ndim == 1
    if Y.shape[0] != n: raise ValueError(f'Found input variables with inconsistent numbers of samples: [{n}, {Y.shape[0]}]')
    return (Y.reshape(-1, 1) if one else Y), one


def _centre(X, Y, intercept, sw=None):
    """(X, Y) less their means and times the root of the weights, then the two means"""
    if intercept: xm, ym = np.average(X, axis=0, weights=sw), np.average(Y, axis=0, weights=sw)
    else: xm, ym = np.zeros(X.shape[1]), np.zeros(Y.shape[1])
    X, Y = X - xm, Y - ym
    if sw is not None: r = np.sqrt(sw).reshape(-1, 1); X, Y = X * r, Y * r
    return X, Y, xm, ym


class _Linear(RegressorMixin, BaseEstimator):
    def _store(self, W, xm, ym, one):
        """W is k by p"""
        b = ym - W @ xm; self.coef_, self.intercept_, self.n_features_in_ = (W[0], float(b[0]), W.shape[1]) if one else (W, b, W.shape[1]); return self
    def _raw(self, X): fitted(self, 'coef_'); X = same_width(self, table(X)); return X @ self.coef_.T + self.intercept_
    def predict(self, X): return self._raw(X)


# ------------------------------------------------------------------ ridge
def ridge_regression(X, y, alpha, *, sample_weight=None, solver='auto', max_iter=None, tol=1e-4, verbose=0, positive=False, random_state=None, return_n_iter=False, return_intercept=False, check_input=True):
    m = Ridge(alpha, fit_intercept=return_intercept, positive=positive, max_iter=max_iter, tol=tol).fit(X, y, sample_weight); out = [np.asarray(m.coef_)]
    if return_n_iter: out.append(None)
    if return_intercept: out.append(m.intercept_)
    return tuple(out) if len(out) > 1 else out[0]


def _loo(X, Y, alpha_list, intercept, sw):
    """For every alpha: (the leave-one-out residuals, the coefficients), all from one SVD"""
    U, s, Vt = np.linalg.svd(X, full_matrices=False); r = np.ones(X.shape[0]) if sw is None else np.sqrt(sw); UY, Ur = U.T @ Y, U.T @ r; tot = float((r * r).sum())
    for a in alpha_list:
        M = a / (s * s + a) - 1; c = U @ (M.reshape(-1, 1) * UY) + Y; d = (M * U * U).sum(axis=1) + 1
        if intercept: d = d - (U @ (M * Ur) + r) * r / tot
        yield c / d.reshape(-1, 1), (Vt.T @ ((s / (s * s + a)).reshape(-1, 1) * UY)).T


class _RidgeCV:
    def _search(self, X, Y, one, sw, per_target=False, classes=None):
        alphas = [float(a) for a in (self.alphas.tolist() if hasattr(self.alphas, 'tolist') else self.alphas if hasattr(self.alphas, '__len__') else [self.alphas])]
        if min(alphas) <= 0: raise ValueError('alphas must be strictly positive.')
        Xc, Yc, xm, ym = _centre(X, Y, self.fit_intercept, sw); best = None; keep = []; k = Y.shape[1]; raw = None if self.scoring is None else _score_of(self.scoring, sw)
        for a, (e, W) in zip(alphas, _loo(Xc, Yc, alphas, self.fit_intercept, sw)):
            if raw is None: keep.append(e * e); s = -(e * e).mean(axis=0) if per_target else np.asarray([-float((e * e).mean())])
            else:
                P = Yc - e
                if sw is not None: P = P / np.sqrt(sw).reshape(-1, 1)
                P = P + ym; keep.append(P)
                if classes is not None: s = [raw(classes[Y.argmax(axis=1)] if k > 1 else classes[(Y[:, 0] > 0).astype('int64')], classes[P.argmax(axis=1)] if k > 1 else classes[(P[:, 0] > 0).astype('int64')])]
                elif per_target: s = [raw(Y[:, j], P[:, j]) for j in range(k)]
                else: s = [raw(Y[:, 0] if one else Y, P[:, 0] if one else P)]
                s = np.asarray(s, dtype='float64')
            if best is None: best = [s, np.full(len(s), a), np.array(W)]
            else:
                up = s > best[0]; best[0], best[1] = np.where(up, s, best[0]), np.where(up, a, best[1]); best[2] = np.where(up.reshape(-1, 1), W, best[2])
        single = not (per_target and k > 1); self.best_score_, self.alpha_ = (float(best[0][0]), float(best[1][0])) if single else (best[0], best[1])
        if self.store_cv_results: R = np.stack(keep, axis=-1); self.cv_results_ = R[:, 0, :] if one else R
        return best[2], xm, ym


def _score_of(scoring, sw=None):
    from vectorphile.ml.metrics import get_scorer
    s = get_scorer(scoring); return lambda t, p: s._sign * s._score_func(t.tolist(), p.tolist(), **s._kwargs, **({} if sw is None else {'sample_weight': sw.tolist()}))


class RidgeCV(_RidgeCV, _Linear):
    """Ridge whose alpha is the best of a list: by efficient leave-one-out, or by the folds given in cv"""
    def __init__(self, alphas=(0.1, 1.0, 10.0), *, fit_intercept=True, scoring=None, cv=None, gcv_mode=None, store_cv_results=False, alpha_per_target=False):
        self.alphas, self.fit_intercept, self.scoring, self.cv, self.gcv_mode, self.store_cv_results, self.alpha_per_target = alphas, fit_intercept, scoring, cv, gcv_mode, store_cv_results, alpha_per_target

    def fit(self, X, y, sample_weight=None, **params):
        if self.cv is not None:
            if self.store_cv_results or self.alpha_per_target: raise ValueError('cv!=None and store_cv_results=True or alpha_per_target=True are incompatible')
            from vectorphile.ml.model_selection import GridSearchCV
            g = GridSearchCV(Ridge(fit_intercept=self.fit_intercept), {'alpha': labels(self.alphas)}, cv=self.cv, scoring=self.scoring).fit(X, y, **({} if sample_weight is None else {'sample_weight': sample_weight}))
            m = g.best_estimator_; self.alpha_, self.best_score_, self.coef_, self.intercept_, self.n_features_in_ = m.alpha, g.best_score_, np.asarray(m.coef_), np.asarray(m.intercept_) if isinstance(m.intercept_, list) else m.intercept_, m.n_features_in_; return self
        X = table(X); Y, one = _y(y, len(X)); W, xm, ym = self._search(X, Y, one, None if sample_weight is None else column(sample_weight, len(X)), self.alpha_per_target); return self._store(W, xm, ym, one)


class RidgeClassifierCV(ClassifierMixin, _RidgeCV, BaseEstimator):
    def __init__(self, alphas=(0.1, 1.0, 10.0), *, fit_intercept=True, scoring=None, cv=None, class_weight=None, store_cv_results=False): self.alphas, self.fit_intercept, self.scoring, self.cv, self.class_weight, self.store_cv_results = alphas, fit_intercept, scoring, cv, class_weight, store_cv_results

    def fit(self, X, y, sample_weight=None, **params):
        from vectorphile.ml.linear_model import RidgeClassifier, _class_weights
        if self.cv is not None:
            from vectorphile.ml.model_selection import GridSearchCV
            g = GridSearchCV(RidgeClassifier(fit_intercept=self.fit_intercept, class_weight=self.class_weight), {'alpha': labels(self.alphas)}, cv=self.cv, scoring=self.scoring).fit(X, y); m = g.best_estimator_
            self.alpha_, self.best_score_, self.coef_, self.intercept_, self.classes_, self.n_features_in_ = m.alpha, g.best_score_, np.asarray(m.coef_), np.asarray(m.intercept_), np.asarray(m.classes_), m.n_features_in_; return self
        X = table(X); self.classes_, codes = classes_of(y); k = len(self.classes_); Y = np.where(codes.reshape(-1, 1) == np.arange(k), 1.0, -1.0); Y = Y[:, 1:] if k == 2 else Y; sw = None if sample_weight is None else column(sample_weight, len(X))
        cw = _class_weights(self.class_weight, self.classes_.tolist(), codes.tolist(), len(X))
        if cw is not None: sw = np.asarray(cw)[codes] * (1.0 if sw is None else sw)
        W, xm, ym = self._search(X, Y, False, sw, classes=self.classes_); self.coef_, self.intercept_, self.n_features_in_ = W, ym - W @ xm, X.shape[1]; return self

    def decision_function(self, X): fitted(self, 'coef_'); S = same_width(self, table(X)) @ self.coef_.T + self.intercept_; return S[:, 0] if S.shape[1] == 1 else S
    def predict(self, X): S = self.decision_function(X); return self.classes_[(S > 0).astype('int64') if S.ndim == 1 else S.argmax(axis=1)]


# ------------------------------------------------------------------ elastic net paths
def _grid(X, Y, l1_ratio, eps, n_alphas, positive=False, total=None):
    """alphas from the smallest that leaves every coefficient at zero down to eps times that; X and Y are centred"""
    if l1_ratio == 0: raise ValueError('Automatic alpha grid generation is not supported for l1_ratio=0. Please supply a grid by providing your estimator with the appropriate `alphas=` argument.')
    G = X.T @ Y; top = max(0.0, float(G.max())) if positive else math.sqrt(float((G * G).sum(axis=1).max())); top /= (total or X.shape[0]) * l1_ratio
    return np.full(n_alphas, 1e-15) if top <= 1e-15 else np.geomspace(top, top * eps, n_alphas)


def _walk(X, y, alphas, l1_ratio, tol, max_iter, positive=False, w=None, selection='cyclic', seed=0):
    """(coefficients p by len(alphas), dual gaps, iterations): each fit starts from the one before"""
    n, p = X.shape; Xt = _array.array('d', X.T.reshape(-1).tolist()); yt = _array.array('d', y.reshape(-1).tolist()); w = None if w is None else _array.array('d', list(w)); C, gaps, its = [], [], []
    for a in alphas:
        w, gap, goal, it = _L.enet_cd(Xt, n, p, yt, a * l1_ratio * n, a * (1 - l1_ratio) * n, int(max_iter), float(tol), int(bool(positive)), int(selection == 'random'), int(seed or 0), w); w = D.d(w)
        if it >= max_iter and gap > goal: warnings.warn(f'Objective did not converge. You might want to increase the number of iterations. Duality gap: {gap}, tolerance: {goal}', ConvergenceWarning)
        C.append(list(w)); gaps.append(gap / n); its.append(it)
    return np.asarray(C).T, np.asarray(gaps), its


def _block_walk(X, Y, alphas, l1_ratio, tol, max_iter, W=None):
    """Multi-task elastic net: a feature's coefficients for all the targets shrink, or vanish, together"""
    n, p = X.shape; k = Y.shape[1]; G = (X.T @ X).tolist(); Q = (X.T @ Y).tolist(); W = [[0.0] * k for _ in range(p)] if W is None else [list(r) for r in W]; out, gaps, its = [], [], []; yy = float((Y * Y).sum())
    R = [[Q[j][t] - sum(G[j][i] * W[i][t] for i in range(p)) for t in range(k)] for j in range(p)]                     # X'(Y - XW)
    for a in alphas:
        l1, l2 = a * l1_ratio * n, a * (1 - l1_ratio) * n
        for it in range(1, max_iter + 1):
            big = step = 0.0
            for j in range(p):
                d = G[j][j]
                if d == 0: continue
                old = W[j]; z = [r + d * o for r, o in zip(R[j], old)]; nz = math.sqrt(sum(v * v for v in z)); s = max(1 - l1 / nz, 0.0) / (d + l2) if nz else 0.0; new = [s * v for v in z]; e = [x - o for x, o in zip(new, old)]
                if any(e):
                    W[j] = new; step = max(step, max(abs(v) for v in e))
                    for i in range(p):
                        g = G[i][j]; r = R[i]
                        for t in range(k): r[t] -= g * e[t]
                big = max(big, max(abs(v) for v in new))
            if big == 0 or step <= 1e-3 * tol ** 0.5 * big or step == 0:
                gap = _block_gap(X, Y, W, R, l1, l2)
                if gap <= tol * yy or step <= 1e-14 * big: break
        else: warnings.warn('Objective did not converge. You might want to increase the number of iterations.', ConvergenceWarning); gap = _block_gap(X, Y, W, R, l1, l2)
        out.append([list(r) for r in W]); gaps.append(gap / n); its.append(it)
    return np.asarray(out), np.asarray(gaps), its                                          # alphas by p by k


def _block_gap(X, Y, W, R, l1, l2):
    w = np.asarray(W); E = Y - X @ w; XR = np.asarray(R) - l2 * w; dual = float(np.sqrt((XR * XR).sum(axis=1)).max()); r2 = float((E * E).sum()); w2 = float((w * w).sum()); c = l1 / dual if dual > l1 else 1.0
    gap = 0.5 * r2 * (1 + c * c) if dual > l1 else r2; return gap + l1 * float(np.sqrt((w * w).sum(axis=1)).sum()) - c * float((E * Y).sum()) + 0.5 * l2 * (1 + c * c) * w2


def enet_path(X, y, *, l1_ratio=0.5, eps=1e-3, n_alphas=None, alphas=100, precompute='auto', Xy=None, copy_X=True, coef_init=None, verbose=False, return_n_iter=False, positive=False, check_input=True, tol=1e-4, max_iter=1000, **params):
    """(alphas, coefficients, dual gaps) of elastic nets from strong to weak penalties; X and y are used as given, without an intercept"""
    X = table(X); Y, one = _y(y, len(X)); alphas = n_alphas or alphas
    A = _grid(X, Y, l1_ratio, eps, alphas, positive) if isinstance(alphas, int) else np.sort(np.asarray(alphas, dtype='float64'))[::-1]
    if one: C, gaps, its = _walk(X, Y[:, 0], A.tolist(), l1_ratio, tol, max_iter, positive, None if coef_init is None else list(coef_init))
    else: C, gaps, its = _block_walk(X, Y, A.tolist(), l1_ratio, tol, max_iter); C = C.transpose(2, 1, 0)
    return (A, C, gaps, its) if return_n_iter else (A, C, gaps)


def lasso_path(X, y, *, eps=1e-3, n_alphas=None, alphas=100, **kw): return enet_path(X, y, l1_ratio=1.0, eps=eps, n_alphas=n_alphas, alphas=alphas, **kw)


class MultiTaskElasticNet(_Linear):
    def __init__(self, alpha=1.0, *, l1_ratio=0.5, fit_intercept=True, copy_X=True, max_iter=1000, tol=1e-4, warm_start=False, random_state=None, selection='cyclic'):
        self.alpha, self.l1_ratio, self.fit_intercept, self.copy_X, self.max_iter, self.tol, self.warm_start, self.random_state, self.selection = alpha, l1_ratio, fit_intercept, copy_X, max_iter, tol, warm_start, random_state, selection

    def fit(self, X, y):
        X = table(X); Y, one = _y(y, len(X))
        if one: raise ValueError('For mono-task outputs, use ElasticNet' if self._ratio() != 1 else 'For mono-task outputs, use Lasso')
        Xc, Yc, xm, ym = _centre(X, Y, self.fit_intercept); W = self.coef_.T.tolist() if self.warm_start and hasattr(self, 'coef_') else None
        C, gaps, its = _block_walk(Xc, Yc, [self.alpha], self._ratio(), self.tol, self.max_iter, W); self.dual_gap_, self.n_iter_ = float(gaps[0]), its[0]; return self._store(C[0].T, xm, ym, False)
    def _ratio(self): return self.l1_ratio


class MultiTaskLasso(MultiTaskElasticNet):
    def __init__(self, alpha=1.0, *, fit_intercept=True, copy_X=True, max_iter=1000, tol=1e-4, warm_start=False, random_state=None, selection='cyclic'):
        self.alpha, self.fit_intercept, self.copy_X, self.max_iter, self.tol, self.warm_start, self.random_state, self.selection = alpha, fit_intercept, copy_X, max_iter, tol, warm_start, random_state, selection
    def _ratio(self): return 1.0


class _PathCV(_Linear):
    _multi = False

    def fit(self, X, y, sample_weight=None, **params):
        X = table(X); Y, one = _y(y, len(X)); n = len(X); ratios = getattr(self, 'l1_ratio', 1.0); ratios = labels(ratios) if hasattr(ratios, '__len__') else [ratios]; pos = getattr(self, 'positive', False)
        if self._multi and one: raise ValueError(f'For mono-task outputs, use {type(self).__name__[9:]}')
        if not self._multi and Y.shape[1] > 1: raise ValueError(f'For multi-task outputs, use MultiTask{type(self).__name__}')
        sw = None if sample_weight is None else column(sample_weight, n, 'sample_weight'); auto = isinstance(self.alphas, int); A = []
        for r in ratios:
            if not auto: A.append(np.sort(np.asarray(self.alphas, dtype='float64'))[::-1]); continue
            a, b, _, _ = _centre(X, Y, self.fit_intercept, sw); A.append(_grid(a, b, r, self.eps, self.alphas, pos, None if sw is None else float(sw.sum())))
        folds = list(check_cv(self.cv).split(X, y)); M = []
        for r, al in zip(ratios, A):
            per = []
            for tr, te in folds:
                tr, te = np.asarray(tr), np.asarray(te); w = None if sw is None else sw[tr] * len(tr) / float(sw[tr].sum()); a, b, xm, ym = _centre(X[tr], Y[tr], self.fit_intercept, w); T, V = X[te] - xm, Y[te] - ym
                if self._multi: C, _, _ = _block_walk(a, b, al.tolist(), r, self.tol, self.max_iter); E = [((T @ c - V) ** 2).sum(axis=1) / V.shape[1] for c in C]
                else: C, _, _ = _walk(a, b, al.tolist(), r, self.tol, self.max_iter, pos); Q = (T @ C - V) ** 2; E = [Q[:, i] for i in range(Q.shape[1])]
                per.append([float(np.average(e, weights=None if sw is None else sw[te])) for e in E])
            M.append(per)
        M = np.asarray(M); mean = M.mean(axis=1); best = None
        for i, r in enumerate(ratios):
            j = int(mean[i].argmin())
            if best is None or float(mean[i, j]) < best[0]: best = (float(mean[i, j]), float(A[i][j]), r)
        self.mse_path_ = M.transpose(0, 2, 1); self.mse_path_ = self.mse_path_[0] if len(ratios) == 1 else self.mse_path_; _, self.alpha_, r = best
        self.alphas_ = A[0] if len(A) == 1 or not auto else np.stack(A)
        if hasattr(self, 'l1_ratio'): self.l1_ratio_ = r
        kw = dict(fit_intercept=self.fit_intercept, max_iter=self.max_iter, tol=self.tol)
        if self._multi: m = MultiTaskElasticNet(self.alpha_, l1_ratio=r, **kw).fit(X, Y)
        else: m = ElasticNet(self.alpha_, l1_ratio=r, positive=pos, selection=self.selection, random_state=self.random_state, **kw).fit(X.tolist(), Y[:, 0].tolist(), None if sw is None else sw.tolist())
        self.coef_, self.intercept_, self.dual_gap_, self.n_iter_, self.n_features_in_ = np.asarray(m.coef_), m.intercept_, m.dual_gap_, m.n_iter_, X.shape[1]; return self


class ElasticNetCV(_PathCV):
    def __init__(self, *, l1_ratio=0.5, eps=1e-3, alphas=100, fit_intercept=True, precompute='auto', max_iter=1000, tol=1e-4, cv=None, copy_X=True, verbose=0, n_jobs=None, positive=False, random_state=None, selection='cyclic'):
        self.l1_ratio, self.eps, self.alphas, self.fit_intercept, self.precompute, self.max_iter, self.tol, self.cv, self.copy_X, self.verbose, self.n_jobs, self.positive, self.random_state, self.selection = l1_ratio, eps, alphas, fit_intercept, precompute, max_iter, tol, cv, copy_X, verbose, n_jobs, positive, random_state, selection
    path = staticmethod(enet_path)


class LassoCV(_PathCV):
    def __init__(self, *, eps=1e-3, alphas=100, fit_intercept=True, precompute='auto', max_iter=1000, tol=1e-4, copy_X=True, cv=None, verbose=False, n_jobs=None, positive=False, random_state=None, selection='cyclic'):
        self.eps, self.alphas, self.fit_intercept, self.precompute, self.max_iter, self.tol, self.copy_X, self.cv, self.verbose, self.n_jobs, self.positive, self.random_state, self.selection = eps, alphas, fit_intercept, precompute, max_iter, tol, copy_X, cv, verbose, n_jobs, positive, random_state, selection
    path = staticmethod(lasso_path)


class MultiTaskElasticNetCV(_PathCV):
    _multi = True
    def __init__(self, *, l1_ratio=0.5, eps=1e-3, alphas=100, fit_intercept=True, max_iter=1000, tol=1e-4, cv=None, copy_X=True, verbose=0, n_jobs=None, random_state=None, selection='cyclic'):
        self.l1_ratio, self.eps, self.alphas, self.fit_intercept, self.max_iter, self.tol, self.cv, self.copy_X, self.verbose, self.n_jobs, self.random_state, self.selection = l1_ratio, eps, alphas, fit_intercept, max_iter, tol, cv, copy_X, verbose, n_jobs, random_state, selection
    path = staticmethod(enet_path)


class MultiTaskLassoCV(_PathCV):
    _multi = True
    def __init__(self, *, eps=1e-3, alphas=100, fit_intercept=True, max_iter=1000, tol=1e-4, copy_X=True, cv=None, verbose=False, n_jobs=None, random_state=None, selection='cyclic'):
        self.eps, self.alphas, self.fit_intercept, self.max_iter, self.tol, self.copy_X, self.cv, self.verbose, self.n_jobs, self.random_state, self.selection = eps, alphas, fit_intercept, max_iter, tol, copy_X, cv, verbose, n_jobs, random_state, selection
    path = staticmethod(lasso_path)


# ------------------------------------------------------------------ least angle regression
def _lars(G, c, n, max_iter, alpha_min, lasso, positive):
    """Least angle regression on X'X and X'y: (alphas, active features, one coefficient vector per alpha, steps).
    The active features move together so that they stay equally correlated with the residual; in the lasso version a
    coefficient that reaches zero leaves"""
    p = len(c); c = np.array(c); w = np.zeros(p); act, sign = [], []; path, alphas = [np.array(w)], []; it = 0; drop = False
    while True:
        rest = [j for j in range(p) if j not in act]; j, C = None, 0.0
        if rest: v = c[np.asarray(rest)]; i = int((v if positive else np.abs(v)).argmax()); j = rest[i]; C = float(v[i]) if positive else abs(float(v[i]))
        a = max(C, 0.0) / n
        if alphas and a > alphas[-1]: a = alphas[-1]
        if a <= alpha_min + 10 * _EPS:
            if alphas and abs(a - alpha_min) > 10 * _EPS: t = (alphas[-1] - alpha_min) / (alphas[-1] - a); w = path[-2] + t * (w - path[-2]); path[-1] = np.array(w); a = alpha_min
            alphas.append(a); break
        alphas.append(a)
        if it >= max_iter or len(act) >= p: break
        if not drop:
            trial = act + [j]; S = G[np.asarray(trial)][:, np.asarray(trial)]
            if float(np.linalg.eigvalsh(S).min()) < 1e-10 * max(float(np.diag(S).max()), 1e-300):                 # a copy of what is already in: it can add nothing
                warnings.warn('Regressors nearly degenerate. Dropping a regressor.', ConvergenceWarning); c[j] = 0.0; alphas.pop(); continue
            act.append(j); sign.append(1.0 if positive else math.copysign(1.0, float(c[j])))
        idx = np.asarray(act); s = np.asarray(sign); d = np.linalg.solve(G[idx][:, idx], s); A = 1 / math.sqrt(float((d * s).sum())); d = d * A; move = G[:, idx] @ d; step = C / A
        for i in rest:
            if i in act: continue
            for top, low in ((C - float(c[i]), A - float(move[i])),) + (() if positive else ((C + float(c[i]), A + float(move[i])),)):
                if low > 0 and 0 < top / low < step: step = top / low
        drop = False; out = []
        z = [(-float(w[i]) / float(v) if v else 0.0) for i, v in zip(act, d.tolist())]; zp = min([v for v in z if v > 0] or [math.inf])
        if lasso and zp < step: step = zp; out = [k for k, v in enumerate(z) if v == zp]; drop = True
        w = np.array(w); w[idx] = w[idx] + step * d; c = c - step * move
        for k in out[::-1]: w[act[k]] = 0.0; del act[k], sign[k]
        path.append(np.array(w)); it += 1
    return np.asarray(alphas), act, np.stack(path, axis=1), it


def lars_path_gram(Xy, Gram, *, n_samples, max_iter=500, alpha_min=0, method='lar', copy_X=True, eps=_EPS, copy_Gram=True, verbose=0, return_path=True, return_n_iter=False, positive=False):
    if method not in ('lar', 'lasso'): raise ValueError("method must be 'lar' or 'lasso'")
    if positive and method == 'lar': raise ValueError("Positive constraint not supported for 'lar' coding method.")
    a, act, C, it = _lars(np.array(Gram, dtype='float64'), column(Xy), n_samples, max_iter, alpha_min, method == 'lasso', positive)
    return ((a, act, C) if return_path else (float(a[-1]), act, C[:, -1])) + ((it,) if return_n_iter else ())


def lars_path(X, y, Xy=None, *, Gram=None, max_iter=500, alpha_min=0, method='lar', copy_X=True, eps=_EPS, copy_Gram=True, verbose=0, return_path=True, return_n_iter=False, positive=False):
    X = table(X); y = column(y, len(X)); return lars_path_gram(X.T @ y, X.T @ X, n_samples=len(X), max_iter=max_iter, alpha_min=alpha_min, method=method, return_path=return_path, return_n_iter=return_n_iter, positive=positive)


class Lars(_Linear):
    method, positive = 'lar', False
    def __init__(self, *, fit_intercept=True, verbose=False, precompute='auto', n_nonzero_coefs=500, eps=_EPS, copy_X=True, fit_path=True, jitter=None, random_state=None):
        self.fit_intercept, self.verbose, self.precompute, self.n_nonzero_coefs, self.eps, self.copy_X, self.fit_path, self.jitter, self.random_state = fit_intercept, verbose, precompute, n_nonzero_coefs, eps, copy_X, fit_path, jitter, random_state
    def _limits(self): return 0.0, self.n_nonzero_coefs

    def fit(self, X, y, Xy=None):
        X = table(X); Y, one = _y(y, len(X)); alpha, top = self._limits(); Xc, Yc, xm, ym = _centre(X, Y, self.fit_intercept)
        if self.jitter is not None: from vectorphile.ml._arr import rng; Yc = Yc + rng(self.random_state).uniform(high=self.jitter, size=len(X)).reshape(-1, 1)
        G = Xc.T @ Xc; R = [_lars(G, Xc.T @ Yc[:, t], len(X), top, alpha, self.method == 'lasso', self.positive) for t in range(Y.shape[1])]
        if self.fit_path: self.alphas_, self.active_, self.coef_path_ = ([r[i] for r in R] if not one else R[0][i] for i in range(3))
        else: self.alphas_ = R[0][0][-1:] if one else [r[0][-1:] for r in R]
        self.n_iter_ = R[0][3] if one else [r[3] for r in R]; return self._store(np.stack([r[2][:, -1] for r in R]), xm, ym, one)


class LassoLars(Lars):
    method = 'lasso'
    def __init__(self, alpha=1.0, *, fit_intercept=True, verbose=False, precompute='auto', max_iter=500, eps=_EPS, copy_X=True, fit_path=True, positive=False, jitter=None, random_state=None):
        self.alpha, self.fit_intercept, self.verbose, self.precompute, self.max_iter, self.eps, self.copy_X, self.fit_path, self.positive, self.jitter, self.random_state = alpha, fit_intercept, verbose, precompute, max_iter, eps, copy_X, fit_path, positive, jitter, random_state
    def _limits(self): return self.alpha, self.max_iter


class LarsCV(Lars):
    jitter, fit_path = None, True
    def __init__(self, *, fit_intercept=True, verbose=False, max_iter=500, precompute='auto', cv=None, max_n_alphas=1000, n_jobs=None, eps=_EPS, copy_X=True):
        self.fit_intercept, self.verbose, self.max_iter, self.precompute, self.cv, self.max_n_alphas, self.n_jobs, self.eps, self.copy_X = fit_intercept, verbose, max_iter, precompute, cv, max_n_alphas, n_jobs, eps, copy_X
    def _limits(self): return self.alpha_, self.max_iter

    def fit(self, X, y, **params):
        X = table(X); y = column(y, len(X)); paths = []
        for tr, te in check_cv(self.cv).split(X, y):
            tr, te = np.asarray(tr), np.asarray(te); a, b, xm, ym = _centre(X[tr], y[tr].reshape(-1, 1), self.fit_intercept); al, _, C, _ = _lars(a.T @ a, a.T @ b[:, 0], len(tr), self.max_iter, 0.0, self.method == 'lasso', self.positive)
            paths.append((al[::-1].tolist(), ((X[te] - xm) @ C - (y[te] - ym[0]).reshape(-1, 1))[:, ::-1]))
        every = sorted({v for al, _ in paths for v in al}); every = every[::max(1, len(every) // self.max_n_alphas)]; M = []
        for al, E in paths:
            if al[0] != 0: al = [0.0] + al; E = np.concatenate([E[:, :1], E], axis=1)
            if al[-1] != every[-1]: al = al + [every[-1]]; E = np.concatenate([E, E[:, -1:]], axis=1)
            M.append((np.stack([np.interp(np.asarray(every), np.asarray(al), e) for e in E]) ** 2).mean(axis=0))
        self.mse_path_ = np.stack(M, axis=1); self.cv_alphas_ = np.asarray(every); self.alpha_ = every[int(self.mse_path_.mean(axis=1).argmin())]; return super().fit(X, y)


class LassoLarsCV(LarsCV):
    method = 'lasso'
    def __init__(self, *, fit_intercept=True, verbose=False, max_iter=500, precompute='auto', cv=None, max_n_alphas=1000, n_jobs=None, eps=_EPS, copy_X=True, positive=False):
        self.fit_intercept, self.verbose, self.max_iter, self.precompute, self.cv, self.max_n_alphas, self.n_jobs, self.eps, self.copy_X, self.positive = fit_intercept, verbose, max_iter, precompute, cv, max_n_alphas, n_jobs, eps, copy_X, positive


class LassoLarsIC(_Linear):
    """The lasso whose alpha has the lowest AIC or BIC"""
    def __init__(self, criterion='aic', *, fit_intercept=True, verbose=False, precompute='auto', max_iter=500, eps=_EPS, copy_X=True, positive=False, noise_variance=None):
        self.criterion, self.fit_intercept, self.verbose, self.precompute, self.max_iter, self.eps, self.copy_X, self.positive, self.noise_variance = criterion, fit_intercept, verbose, precompute, max_iter, eps, copy_X, positive, noise_variance

    def fit(self, X, y, copy_X=None):
        if self.criterion not in ('aic', 'bic'): raise ValueError(f"criterion should be either bic or aic, got {self.criterion!r}")
        X = table(X); n, p = X.shape; Xc, Yc, xm, ym = _centre(X, column(y, n).reshape(-1, 1), self.fit_intercept); self.alphas_, _, C, self.n_iter_ = _lars(Xc.T @ Xc, Xc.T @ Yc[:, 0], n, self.max_iter, 0.0, True, self.positive); v = self.noise_variance
        if v is None:
            if n <= p + self.fit_intercept: raise ValueError('You are using LassoLarsIC in the case where the number of samples is smaller than the number of features. In this setting, getting a good estimate for the variance of the noise is not possible. Provide an estimate of the noise variance in the constructor.')
            b = np.asarray(Ridge(0.0, fit_intercept=False, positive=True, tol=1e-10).fit(Xc.tolist(), Yc[:, 0].tolist()).coef_) if self.positive else np.linalg.lstsq(Xc, Yc[:, 0])[0]; v = float(((Yc[:, 0] - Xc @ b) ** 2).sum()) / (n - p - self.fit_intercept)
        rss = ((Yc - Xc @ C) ** 2).sum(axis=0); df = (np.abs(C) > _EPS).sum(axis=0); self.noise_variance_ = v
        self.criterion_ = n * math.log(2 * math.pi * v) + rss / v + (2 if self.criterion == 'aic' else math.log(n)) * df; i = int(self.criterion_.argmin()); self.alpha_ = float(self.alphas_[i]); return self._store(C[:, i:i + 1].T, xm, ym, True)


# ------------------------------------------------------------------ orthogonal matching pursuit
def _omp(G, c, most, tol, norm):
    """Adds the feature most correlated with the residual, refits on those chosen, and repeats: one vector per step"""
    p = len(c); act, path, r = [], [], np.array(c)
    while True:
        j = int(np.abs(r).argmax())
        if j in act or float(r[j]) ** 2 < _EPS: warnings.warn('Orthogonal matching pursuit ended prematurely due to linear dependence in the dictionary. The requested precision might not have been met.', RuntimeWarning); break
        act.append(j); i = np.asarray(act); g = np.linalg.solve(G[i][:, i], c[i]); w = np.zeros(p); w[i] = g; path.append(w); r = c - G[:, i] @ g
        if tol is not None:
            if norm - float((g * c[i]).sum()) <= tol or len(act) == p: break
        elif len(act) == most: break
    return path or [np.zeros(p)]


def orthogonal_mp_gram(Gram, Xy, *, n_nonzero_coefs=None, tol=None, norms_squared=None, copy_Gram=True, copy_Xy=True, return_path=False, return_n_iter=False):
    G = np.array(Gram, dtype='float64'); Q = np.array(Xy, dtype='float64'); one = Q.ndim == 1; Q = Q.reshape(-1, 1) if one else Q; p, k = Q.shape
    if tol is not None and norms_squared is None: raise ValueError('Gram OMP needs the precomputed norms in order to evaluate the error sum of squares.')
    most = max(int(0.1 * p), 1) if n_nonzero_coefs is None else int(n_nonzero_coefs)
    if tol is None and not 0 < most <= p: raise ValueError('The number of atoms cannot be more than the number of features' if most > p else 'The number of atoms must be positive')
    N = [0.0] * k if tol is None else labels(norms_squared) if hasattr(norms_squared, '__len__') else [norms_squared] * k; P = [_omp(G, Q[:, t], most, tol, N[t]) for t in range(k)]
    if return_path: m = max(len(q) for q in P); W = np.stack([np.stack(q + [q[-1]] * (m - len(q)), axis=1) for q in P], axis=1); W = W[:, 0] if one else W
    else: W = np.stack([q[-1] for q in P], axis=1); W = W[:, 0] if one else W
    its = [len(q) for q in P]; return (W, its[0] if k == 1 else its) if return_n_iter else W


def orthogonal_mp(X, y, *, n_nonzero_coefs=None, tol=None, precompute=False, copy_X=True, return_path=False, return_n_iter=False):
    X = table(X); Y, one = _y(y, len(X)); return orthogonal_mp_gram(X.T @ X, X.T @ (Y[:, 0] if one else Y), n_nonzero_coefs=n_nonzero_coefs, tol=tol, norms_squared=(Y * Y).sum(axis=0), return_path=return_path, return_n_iter=return_n_iter)


class OrthogonalMatchingPursuit(_Linear):
    def __init__(self, *, n_nonzero_coefs=None, tol=None, fit_intercept=True, precompute='auto'): self.n_nonzero_coefs, self.tol, self.fit_intercept, self.precompute = n_nonzero_coefs, tol, fit_intercept, precompute

    def fit(self, X, y):
        X = table(X); Y, one = _y(y, len(X)); Xc, Yc, xm, ym = _centre(X, Y, self.fit_intercept); self.n_nonzero_coefs_ = None if self.tol is not None else self.n_nonzero_coefs or max(int(0.1 * X.shape[1]), 1)
        W, self.n_iter_ = orthogonal_mp(Xc, Yc, n_nonzero_coefs=self.n_nonzero_coefs_, tol=self.tol, return_n_iter=True); return self._store(W.T, xm, ym, one)


class OrthogonalMatchingPursuitCV(_Linear):
    def __init__(self, *, copy=True, fit_intercept=True, max_iter=None, cv=None, n_jobs=None, verbose=False): self.copy, self.fit_intercept, self.max_iter, self.cv, self.n_jobs, self.verbose = copy, fit_intercept, max_iter, cv, n_jobs, verbose

    def fit(self, X, y, **fit_params):
        X = table(X); y = column(y, len(X)); p = X.shape[1]; most = self.max_iter or min(max(int(0.1 * p), 5), p); E = []
        for tr, te in check_cv(self.cv).split(X, y):
            tr, te = np.asarray(tr), np.asarray(te); a, b, xm, ym = _centre(X[tr], y[tr].reshape(-1, 1), self.fit_intercept); P = orthogonal_mp(a, b[:, 0], n_nonzero_coefs=most, return_path=True); E.append((((X[te] - xm) @ P - (y[te] - ym[0]).reshape(-1, 1)) ** 2).mean(axis=0).tolist())
        m = min(len(e) for e in E); mean = [sum(e[i] for e in E) / len(E) for i in range(m)]; self.n_nonzero_coefs_ = mean.index(min(mean)) + 1
        o = OrthogonalMatchingPursuit(n_nonzero_coefs=self.n_nonzero_coefs_, fit_intercept=self.fit_intercept).fit(X, y); self.coef_, self.intercept_, self.n_iter_, self.n_features_in_ = o.coef_, o.intercept_, o.n_iter_, p; return self


# ------------------------------------------------------------------ generalized linear models
class _GLM(_Linear):
    """min over w of mean half deviance + alpha/2 |w|², by Newton's method with a line search; l1_ratio adds the lasso's penalty"""
    def _family(self): raise NotImplementedError

    def fit(self, X, y, sample_weight=None):
        X = table(X); n, p = X.shape; y = column(y, n); power, log = self._family(); u = np.ones(n) if sample_weight is None else column(sample_weight, n, 'sample_weight'); u = u / float(u.sum())
        if (power >= 2 and bool((y <= 0).any())) or (1 <= power < 2 and bool((y < 0).any())): raise ValueError(f'Some value(s) of y are out of the valid range of the loss {"HalfPoissonLoss" if power == 1 else "HalfGammaLoss" if power == 2 else "HalfTweedieLoss"!r}.')
        A = np.concatenate([X, np.ones((n, 1))], axis=1) if self.fit_intercept else X; l1r = getattr(self, 'l1_ratio', 0.0) or 0.0; l1, l2 = self.alpha * l1r, self.alpha * (1 - l1r); q = A.shape[1]; pen = np.asarray([1.0] * p + [0.0] * (q - p)); w = np.zeros(q)
        if self.warm_start and hasattr(self, 'coef_'): w = np.asarray(self.coef_.tolist() + ([self.intercept_] if self.fit_intercept else []))
        elif self.fit_intercept: m = float((u * y).sum()); w[p] = math.log(m) if log else m

        def loss(w):
            r = A @ w; mu = np.exp(np.minimum(r, 700.0)) if log else r
            if not log and power > 0 and not bool((mu > 0).all()): return math.inf
            if power == 0: v = 0.5 * (y - mu) ** 2
            elif power == 1: v = mu - y * (r if log else np.log(mu))
            elif power == 2: v = (r if log else np.log(mu)) + y / mu
            else: v = mu ** (2 - power) / (2 - power) - y * mu ** (1 - power) / (1 - power)
            return float((u * v).sum()) + 0.5 * l2 * float((pen * w * w).sum()) + l1 * float((pen * np.abs(w)).sum())
        cur = loss(w); goal = min(self.tol, 1e-4) * 1e-4
        for it in range(1, self.max_iter + 1):
            r = A @ w; mu = np.exp(np.minimum(r, 700.0)) if log else r
            if log: g, h = mu ** (1 - power) * (mu - y), (2 - power) * mu ** (2 - power) - (1 - power) * y * mu ** (1 - power); fisher = mu ** (2 - power)
            else: g, h = mu ** -power * (mu - y), (1 - power) * mu ** -power + power * y * mu ** (-power - 1); fisher = mu ** -power
            h = np.where(h > 0.1 * fisher, h, fisher); g = A.T @ (u * g) + l2 * pen * w; H = (A * (u * h).reshape(-1, 1)).T @ A + np.diag(l2 * pen + 1e-14)
            if l1: d = _prox_step(H.tolist(), g.tolist(), w.tolist(), [l1 * v for v in pen.tolist()]) - w
            else:
                if float(np.abs(g).max()) <= goal: break
                d = -np.linalg.solve(H, g)
            s = 1.0
            while s > 1e-12 and not loss(w + s * d) <= cur + 1e-15 * abs(cur): s /= 2
            if s <= 1e-12: break
            w = w + s * d; cur = loss(w)
            if float(np.abs(s * d).max()) <= 1e-12 * max(1.0, float(np.abs(w).max())): break
        else: warnings.warn('The fit did not converge. Increase the number of iterations.', ConvergenceWarning)
        self.n_iter_ = it; self.coef_, self.intercept_, self.n_features_in_ = w[:p], float(w[p]) if self.fit_intercept else 0.0, p; return self

    def predict(self, X): r = self._raw(X); return np.exp(r) if self._family()[1] else r

    def score(self, X, y, sample_weight=None):
        """D², the share of the deviance explained"""
        from vectorphile.ml.metrics_extra import d2_tweedie_score
        return d2_tweedie_score(y, self.predict(X), sample_weight=sample_weight, power=self._family()[0])


def _prox_step(H, g, w, pen):
    """The minimum of the quadratic model plus the penalties, by coordinate descent"""
    q = len(g); x = list(w); r = list(g)                                                      # r = g + H (x - w)
    for _ in range(10000):
        big = 0.0
        for j in range(q):
            h = H[j][j]; z = h * x[j] - r[j]; new = math.copysign(max(abs(z) - pen[j], 0.0), z) / h; e = new - x[j]
            if e:
                x[j] = new; big = max(big, abs(e)); row = H[j]
                for i in range(q): r[i] += e * row[i]
        if big <= 1e-13 * max(1.0, max(abs(v) for v in x)): break
    return np.asarray(x)


class PoissonRegressor(_GLM):
    def __init__(self, *, alpha=1.0, l1_ratio=0.0, fit_intercept=True, solver='auto', max_iter=100, tol=1e-4, warm_start=False, verbose=0): self.alpha, self.l1_ratio, self.fit_intercept, self.solver, self.max_iter, self.tol, self.warm_start, self.verbose = alpha, l1_ratio, fit_intercept, solver, max_iter, tol, warm_start, verbose
    def _family(self): return 1, True


class GammaRegressor(PoissonRegressor):
    def _family(self): return 2, True


class TweedieRegressor(_GLM):
    def __init__(self, *, power=0.0, alpha=1.0, l1_ratio=0.0, fit_intercept=True, link='auto', solver='auto', max_iter=100, tol=1e-4, warm_start=False, verbose=0):
        self.power, self.alpha, self.l1_ratio, self.fit_intercept, self.link, self.solver, self.max_iter, self.tol, self.warm_start, self.verbose = power, alpha, l1_ratio, fit_intercept, link, solver, max_iter, tol, warm_start, verbose
    def _family(self):
        if 0 < self.power < 1: raise ValueError('power must be at most 0 or at least 1')
        return self.power, self.power > 0 if self.link == 'auto' else self.link == 'log'


class QuantileRegressor(_Linear):
    """A line with the given share of the targets below it: the pinball loss plus an L1 penalty, solved as a linear program"""
    def __init__(self, *, quantile=0.5, alpha=1.0, fit_intercept=True, solver='highs', solver_options=None): self.quantile, self.alpha, self.fit_intercept, self.solver, self.solver_options = quantile, alpha, fit_intercept, solver, solver_options

    def fit(self, X, y, sample_weight=None):
        from vectorphile.scipy.optimize import linprog
        X = table(X); n, p = X.shape; y = column(y, n); u = np.ones(n) if sample_weight is None else column(sample_weight, n, 'sample_weight'); k = u > 0; a = float(u.sum()) * self.alpha
        if not 0 < self.quantile < 1: raise ValueError('quantile must lie strictly between 0 and 1')
        A = X[k]; b = y[k]; u = u[k]; m = A.shape[0]; A = np.concatenate([np.ones((m, 1)), A], axis=1) if self.fit_intercept else A; q = A.shape[1]; c = np.concatenate([np.full(2 * q, a), u * self.quantile, u * (1 - self.quantile)])
        if self.fit_intercept: c[0] = 0.0; c[q] = 0.0
        r = linprog(c, A_eq=np.concatenate([A, -A, np.eye(m), -np.eye(m)], axis=1), b_eq=b, method=self.solver)
        if not r.success: warnings.warn(f'Linear programming for QuantileRegressor did not succeed: {r.message}', ConvergenceWarning)
        x = np.asarray(r.x); w = x[:q] - x[q:2 * q]; self.n_iter_, self.n_features_in_ = r.nit, p; self.coef_, self.intercept_ = (w[1:], float(w[0])) if self.fit_intercept else (w, 0.0); return self


__all__ = ['ridge_regression', 'RidgeCV', 'RidgeClassifierCV', 'enet_path', 'lasso_path', 'MultiTaskElasticNet', 'MultiTaskLasso', 'ElasticNetCV', 'LassoCV', 'MultiTaskElasticNetCV', 'MultiTaskLassoCV', 'lars_path', 'lars_path_gram', 'Lars',
           'LassoLars', 'LarsCV', 'LassoLarsCV', 'LassoLarsIC', 'orthogonal_mp', 'orthogonal_mp_gram', 'OrthogonalMatchingPursuit', 'OrthogonalMatchingPursuitCV', 'PoissonRegressor', 'GammaRegressor', 'TweedieRegressor', 'QuantileRegressor']
