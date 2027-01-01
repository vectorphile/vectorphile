"""Covariance estimates: maximum likelihood, shrunk (fixed, Ledoit-Wolf, OAS) and sparse (graphical lasso)."""
import math

from vectorphile.ml._arr import BaseEstimator, ConvergenceWarning, fitted, np, same_width, table, warnings


def empirical_covariance(X, *, assume_centered=False):
    X = table(X)
    if not assume_centered: X = X - X.mean(axis=0)
    return X.T @ X / X.shape[0]


def _shrunk(C, a):
    return (1 - a) * C + np.eye(C.shape[0]) * (a * float(np.trace(C)) / C.shape[0])


def shrunk_covariance(emp_cov, shrinkage=0.1): return _shrunk(np.array(emp_cov, dtype='float64'), shrinkage)


def ledoit_wolf_shrinkage(X, assume_centered=False, block_size=1000):
    X = table(X); n, p = X.shape
    if p == 1: return 0.0
    if not assume_centered: X = X - X.mean(axis=0)
    X2 = X * X; t = float(X2.sum()) / n; mu = t / p; b = float((X2.T @ X2).sum()); d = float(((X.T @ X) ** 2).sum()) / n ** 2
    beta = (b / n - d) / (p * n); delta = (d - 2 * mu * t + p * mu * mu) / p; beta = min(beta, delta)
    return 0.0 if beta == 0 else beta / delta


def ledoit_wolf(X, *, assume_centered=False, block_size=1000):
    a = ledoit_wolf_shrinkage(X, assume_centered); return _shrunk(empirical_covariance(X, assume_centered=assume_centered), a), a


def oas(X, *, assume_centered=False):
    C = empirical_covariance(X, assume_centered=assume_centered); n, p = table(X).shape
    if p == 1: return C, 0.0
    alpha = float((C * C).mean()); mu = float(np.trace(C)) / p; den = (n + 1) * (alpha - mu * mu / p)
    a = 1.0 if den == 0 else min((alpha + mu * mu) / den, 1.0); return _shrunk(C, a), a


def log_likelihood(emp_cov, precision):
    p = precision.shape[0]; return (-float((emp_cov * precision).sum()) + float(np.linalg.slogdet(precision)[1]) - p * math.log(2 * math.pi)) / 2


class EmpiricalCovariance(BaseEstimator):
    def __init__(self, *, store_precision=True, assume_centered=False): self.store_precision, self.assume_centered = store_precision, assume_centered
    def _estimate(self, X): return empirical_covariance(X, assume_centered=True)

    def _start(self, X):
        X = table(X); self.n_features_in_ = X.shape[1]; self.location_ = np.zeros(X.shape[1]) if self.assume_centered else X.mean(axis=0); return X - self.location_

    def fit(self, X, y=None):
        self.covariance_ = self._estimate(self._start(X)); self.precision_ = np.linalg.pinv(self.covariance_) if self.store_precision else None; return self

    def get_precision(self): fitted(self, 'covariance_'); return self.precision_ if self.precision_ is not None else np.linalg.pinv(self.covariance_)
    def score(self, X_test, y=None): return log_likelihood(empirical_covariance(table(X_test) - self.location_, assume_centered=True), self.get_precision())
    def mahalanobis(self, X): D = same_width(self, table(X)) - self.location_; return ((D @ self.get_precision()) * D).sum(axis=1)

    def error_norm(self, comp_cov, norm='frobenius', scaling=True, squared=True):
        E = np.asarray(comp_cov, dtype='float64') - self.covariance_
        if norm == 'frobenius': v = float((E * E).sum())
        elif norm == 'spectral': v = float(np.linalg.svd(E.T @ E)[1].max())
        else: raise NotImplementedError('Only spectral and frobenius norms are implemented')
        if scaling: v /= E.shape[0]
        return v if squared else math.sqrt(v)


class ShrunkCovariance(EmpiricalCovariance):
    def __init__(self, *, store_precision=True, assume_centered=False, shrinkage=0.1): self.store_precision, self.assume_centered, self.shrinkage = store_precision, assume_centered, shrinkage
    def _estimate(self, X): return _shrunk(empirical_covariance(X, assume_centered=True), self.shrinkage)


class LedoitWolf(EmpiricalCovariance):
    def __init__(self, *, store_precision=True, assume_centered=False, block_size=1000): self.store_precision, self.assume_centered, self.block_size = store_precision, assume_centered, block_size
    def _estimate(self, X): C, self.shrinkage_ = ledoit_wolf(X, assume_centered=True); return C


class OAS(EmpiricalCovariance):
    def _estimate(self, X): C, self.shrinkage_ = oas(X, assume_centered=True); return C


def _lasso_gram(Q, q, alpha, beta, tol, max_iter):
    """Coordinate descent for 0.5 b'Qb - q'b + alpha |b|"""
    p = len(q); g = [sum(Q[i][j] * beta[j] for j in range(p)) for i in range(p)]
    for _ in range(max_iter):
        big = step = 0.0
        for j in range(p):
            d = Q[j][j]
            if d == 0: continue
            old = beta[j]; r = q[j] - g[j] + d * old; new = math.copysign(max(abs(r) - alpha, 0.0), r) / d
            if new != old:
                e = new - old; beta[j] = new; row = Q[j]
                for i in range(p): g[i] += e * row[i]
                step = max(step, abs(e))
            big = max(big, abs(new))
        if big == 0 or step <= tol * big: break
    return beta


def graphical_lasso(emp_cov, alpha, *, mode='cd', tol=1e-4, enet_tol=1e-4, max_iter=100, verbose=False, return_costs=False, eps=2.220446049250313e-16, return_n_iter=False):
    """The covariance and its sparse inverse under an L1 penalty on the inverse's off-diagonal (Friedman's column-wise algorithm)"""
    S = np.array(emp_cov, dtype='float64'); p = S.shape[0]
    if alpha == 0:
        P = np.linalg.inv(S); cost = (-2 * log_likelihood(S, P) + p * math.log(2 * math.pi), float((S * P).sum()) - p); out = (S, P)
        return out + (([cost],) if return_costs else ()) + ((0,) if return_n_iter else ())
    s = S.tolist(); W = [[(0.95 * v if i != j else v) for j, v in enumerate(r)] for i, r in enumerate(s)]; costs = []
    P = np.linalg.pinv(np.asarray(W)).tolist(); it = 0
    for it in range(max_iter):
        for k in range(p):
            o = [i for i in range(p) if i != k]; Q = [[W[i][j] for j in o] for i in o]; q = [s[i][k] for i in o]
            b = [-P[i][k] / (P[k][k] + 1000 * eps) for i in o]; b = _lasso_gram(Q, q, alpha, b, min(enet_tol, 1e-9), 10000)
            w = [sum(a * c for a, c in zip(r, b)) for r in Q]; P[k][k] = 1.0 / (W[k][k] - sum(a * c for a, c in zip(w, b)))
            for a, i in enumerate(o): W[i][k] = W[k][i] = w[a]; P[i][k] = P[k][i] = -P[k][k] * b[a]
        A = np.asarray(P); l1 = float(np.abs(A).sum()) - float(np.abs(np.diag(A)).sum()); gap = float((S * A).sum()) - p + alpha * l1
        if return_costs: costs.append((-2 * log_likelihood(S, A) + p * math.log(2 * math.pi) + alpha * l1, gap))
        if abs(gap) < tol: break
    else: warnings.warn(f'graphical_lasso: did not converge after {max_iter} iteration: dual gap: {gap:.3e}', ConvergenceWarning)
    return (np.asarray(W), np.asarray(P)) + ((costs,) if return_costs else ()) + ((it + 1,) if return_n_iter else ())


class GraphicalLasso(EmpiricalCovariance):
    def __init__(self, alpha=0.01, *, mode='cd', covariance=None, tol=1e-4, enet_tol=1e-4, max_iter=100, verbose=False, eps=2.220446049250313e-16, assume_centered=False):
        self.alpha, self.mode, self.covariance, self.tol, self.enet_tol, self.max_iter, self.verbose, self.eps, self.assume_centered = alpha, mode, covariance, tol, enet_tol, max_iter, verbose, eps, assume_centered

    def fit(self, X, y=None):
        C = self._start(X); S = np.array(X, dtype='float64') if self.covariance == 'precomputed' else empirical_covariance(C, assume_centered=True)
        if self.covariance == 'precomputed': self.location_ = np.zeros(self.n_features_in_)
        self.covariance_, self.precision_, self.costs_, self.n_iter_ = graphical_lasso(S, self.alpha, tol=self.tol, enet_tol=self.enet_tol, max_iter=self.max_iter, return_costs=True, return_n_iter=True); return self


def graphical_lasso_path(X, alphas, cov_init=None, X_test=None, mode='cd', tol=1e-4, enet_tol=1e-4, max_iter=100, verbose=False, eps=2.220446049250313e-16):
    """(covariances, precisions) for every alpha, and the likelihood of X_test if it is given"""
    S = empirical_covariance(X); T = None if X_test is None else empirical_covariance(X_test); covs, precs, scores = [], [], []
    for a in alphas:
        C, P = graphical_lasso(S, a, mode=mode, tol=tol, enet_tol=enet_tol, max_iter=max_iter, eps=eps); covs.append(C); precs.append(P)
        if T is not None: s = log_likelihood(T, P); scores.append(s if math.isfinite(s) else -math.inf)
    return (covs, precs) if T is None else (covs, precs, scores)


class GraphicalLassoCV(GraphicalLasso):
    """A graphical lasso whose alpha comes from cross-validation on a grid that is refined around the best value"""
    def __init__(self, *, alphas=4, n_refinements=4, cv=None, tol=1e-4, enet_tol=1e-4, max_iter=100, mode='cd', n_jobs=None, verbose=False, eps=2.220446049250313e-16, assume_centered=False):
        self.alphas, self.n_refinements, self.cv, self.tol, self.enet_tol, self.max_iter, self.mode, self.n_jobs, self.verbose, self.eps, self.assume_centered = alphas, n_refinements, cv, tol, enet_tol, max_iter, mode, n_jobs, verbose, eps, assume_centered

    def fit(self, X, y=None):
        from vectorphile.ml.model_selection import check_cv
        C = self._start(X); X = C + self.location_; S = empirical_covariance(C, assume_centered=True); given = hasattr(self.alphas, '__len__'); folds = [(X[np.asarray(a)], X[np.asarray(b)]) for a, b in check_cv(self.cv).split(X)]; path = []
        if given: grid = [float(a) for a in self.alphas]
        else: top = float(np.abs(S - np.diag(np.diag(S))).max()); grid = np.logspace(math.log10(0.01 * top), math.log10(top), self.alphas)[::-1].tolist()
        for _ in range(1 if given else self.n_refinements):
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', ConvergenceWarning)
                runs = [graphical_lasso_path(a, grid, X_test=b, tol=self.tol, enet_tol=self.enet_tol, max_iter=int(0.1 * self.max_iter) or 1, eps=self.eps)[2] for a, b in folds]
            path = sorted(path + [(a, [r[i] for r in runs]) for i, a in enumerate(grid)], key=lambda t: -t[0]); best, at, last = -math.inf, 0, 0
            for i, (_, s) in enumerate(path):
                m = sum(s) / len(s); m = math.nan if m >= 0.1 / 2.220446049250313e-16 else m
                if math.isfinite(m): last = i
                if m >= best: best, at = m, i
            if given: break
            if at == 0: hi, lo = path[0][0], path[1][0]
            elif at == last and at != len(path) - 1: hi, lo = path[at][0], path[at + 1][0]
            elif at == len(path) - 1: hi, lo = path[at][0], 0.01 * path[at][0]
            else: hi, lo = path[at - 1][0], path[at + 1][0]
            grid = np.logspace(math.log10(hi), math.log10(lo), self.alphas + 2)[1:-1].tolist()
        path.append((0.0, [EmpiricalCovariance().fit(a).score(b) for a, b in folds])); G = np.asarray([s for _, s in path]); self.cv_results_ = {'alphas': np.asarray([a for a, _ in path])}
        for i in range(G.shape[1]): self.cv_results_[f'split{i}_test_score'] = G[:, i]
        self.cv_results_['mean_test_score'] = G.mean(axis=1); self.cv_results_['std_test_score'] = G.std(axis=1); self.alpha_ = path[at][0]
        self.covariance_, self.precision_, self.costs_, self.n_iter_ = graphical_lasso(S, self.alpha_, tol=self.tol, enet_tol=self.enet_tol, max_iter=self.max_iter, return_costs=True, return_n_iter=True)
        return self


# ---- the minimum covariance determinant (Rousseeuw and Van Driessen 1999) ----
def _inverse(C):
    from vectorphile.scipy.linalg import pinvh
    return pinvh(C)


def _far(X, loc, C): D = X - loc; return ((D @ _inverse(C)) * D).sum(axis=1)


def _c_step(X, h, g, steps, start=None, centred=False):
    """Refits on the h rows nearest to the current estimate until the determinant stops falling"""
    def fit(at):
        Y = X[at]; loc = Y.mean(axis=0); C = empirical_covariance(Y); sign, ld = np.linalg.slogdet(C); return loc, C, float(ld) if float(sign) > 0 else -math.inf, at
    now = fit(g.permutation(X.shape[0])[:h] if start is None else np.argpartition(_far(X, *start), h - 1)[:h]); before = None
    while steps > 0 and (before is None or now[2] < before[2]) and not math.isinf(now[2]): before, now = now, fit(np.argpartition(_far(X, now[0], now[1]), h - 1)[:h]); steps -= 1
    if before is not None and now[2] > before[2] and steps > 0 and not math.isclose(now[2], before[2], rel_tol=1e-5, abs_tol=1e-8): now = before
    return now


def _best_of(X, h, g, steps, keep, trials=None, starts=None):
    runs = [_c_step(X, h, g, steps) for _ in range(trials)] if starts is None else [_c_step(X, h, g, steps, s) for s in starts]
    return [runs[i] for i in np.argsort(np.asarray([r[2] for r in runs]), kind='stable').tolist()[:keep]]


def fast_mcd(X, support_fraction=None, cov_computation_method=None, random_state=None):
    """(location, covariance, support, squared distances) of the h rows whose covariance has the smallest determinant"""
    from vectorphile.ml._arr import rng
    X = table(X); n, p = X.shape; g = rng(random_state); h = min(int(math.ceil(0.5 * (n + p + 1))), n) if support_fraction is None else int(support_fraction * n); mask = np.zeros(n, dtype=bool)
    if p == 1:
        x = X[:, 0]
        if h < n:
            s = np.sort(x); wide = s[h:] - s[:n - h]; at = np.nonzero(wide == wide.min())[0]; loc = float(0.5 * (s[h + at] + s[at]).mean()); mask[np.argsort(np.abs(x - loc), kind='stable')[:h]] = True
        else: loc = float(x.mean()); mask[:] = True
        C = np.asarray([[float(x[mask].var())]]); loc = np.asarray([loc]); return loc, C, mask, _far(X, loc, C)
    if n <= 500: first = _best_of(X, h, g, 2, 10, trials=30); loc, C, _, at = _best_of(X, h, g, 30, 1, starts=[r[:2] for r in first])[0]
    else:
        parts = n // 300; size = n // parts; mix = g.permutation(n); hs = int(math.ceil(size * (h / n))); first = []
        for i in range(parts): first += _best_of(X[mix[i * size:(i + 1) * size]], hs, g, 2, 10, trials=max(10, 500 // parts))
        m = min(1500, n); pick = g.permutation(n)[:m]; best = _best_of(X[pick], int(math.ceil(m * (h / n))), g, 30, 10 if n > 1500 else 1, starts=[r[:2] for r in first])
        loc, C, _, at = best[0]
        if n < 1500: at = pick[at]
        else: loc, C, _, at = _best_of(X, h, g, 30, 1, starts=[r[:2] for r in best])[0]
    mask[at] = True
    return loc, C, mask, _far(X, loc, C)


def _consistency(p, a):
    from vectorphile.scipy.stats import chi2
    return a / float(chi2.cdf(float(chi2.ppf(a, p)), p + 2)) if a < 1 else 1.0


class MinCovDet(EmpiricalCovariance):
    """A covariance that outliers cannot pull: fitted to the densest half of the rows, then once more without the outliers"""
    def __init__(self, *, store_precision=True, assume_centered=False, support_fraction=None, random_state=None): self.store_precision, self.assume_centered, self.support_fraction, self.random_state = store_precision, assume_centered, support_fraction, random_state

    def fit(self, X, y=None):
        X = table(X); self.n_features_in_ = p = X.shape[1]
        if X.shape[0] < 2: raise ValueError('MinCovDet needs at least two rows.')
        if int((np.linalg.svd(X.T @ X)[1] > 1e-8).sum()) != p: warnings.warn('The covariance matrix associated to your dataset is not full rank', stacklevel=2)
        loc, C, mask, d = fast_mcd(X, self.support_fraction, random_state=self.random_state)
        if self.assume_centered: loc = np.zeros(p); C = empirical_covariance(X[mask], assume_centered=True); d = _far(X, loc, C)
        self.raw_location_, self.raw_covariance_, self.raw_support_ = loc, C, mask; self.location_, self.support_, self.dist_ = loc, mask, d
        self.correct_covariance(X); self.reweight_covariance(X)
        return self

    def correct_covariance(self, data):
        """The raw covariance, scaled up to be right for Gaussian data"""
        n, h = len(self.dist_), int(self.support_.sum())
        if h < n and float(np.abs(self.raw_covariance_).max()) < 1e-8: raise ValueError('The covariance matrix of the support data is equal to 0, try to increase support_fraction')
        c = _consistency(self.raw_covariance_.shape[0], h / n); self.dist_ = self.dist_ / c; return self.raw_covariance_ * c

    def reweight_covariance(self, data):
        """Refits on every row that is not an outlier (the 97.5% of a Gaussian)"""
        from vectorphile.scipy.stats import chi2
        data = table(data); p = data.shape[1]; mask = self.dist_ < float(chi2.ppf(0.975, p)); Y = data[mask]; loc = np.zeros(p) if self.assume_centered else Y.mean(axis=0); C = empirical_covariance(Y, assume_centered=self.assume_centered)
        self.covariance_ = C * _consistency(p, 0.975); self.precision_ = _inverse(self.covariance_) if self.store_precision else None
        self.location_, self.support_ = loc, mask; D = data - loc; self.dist_ = ((D @ self.get_precision()) * D).sum(axis=1)
        return loc, C, mask
