"""Gaussian mixture models fitted by EM on vectorphile's native dense kernels, with scikit-learn's parameters and semantics.

GaussianMixture: covariance_type full / tied / diag / spherical; init_params kmeans / k-means++ / random / random_from_data;
weights_init / means_init / precisions_init; n_init restarts picking the best lower bound; warm_start; predict,
predict_proba, score, score_samples, bic, aic and sample.
"""
import array as _array
import math
import warnings

from vectorphile.ml import _dense as D
from vectorphile.ml._base import BaseEstimator
from vectorphile.ml.cluster import KMeans, _flat, _matrix, _nearest, _rng, _seed
from vectorphile._core import _vp_clu as _C
from vectorphile._core import _vp_kern as _K

_EPS = 2.220446049250313e-16
_LOG2PI = math.log(2 * math.pi)


def _ones(n):
    return _array.array('d', [1.0] * n)


def _lower(L, p):
    """zero the strict upper triangle"""
    L = _array.array('d', L)
    for i in range(p):
        for j in range(i + 1, p):
            L[i * p + j] = 0.0
    return L


def _prec_chol_full(cov, p):
    """upper-triangular P with P P^T = cov^-1 (scikit-learn's precisions_cholesky_)"""
    try:
        L = _lower(_K.cholesky(cov, p), p)
    except ValueError:
        raise ValueError('Fitting the mixture model failed because some components have ill-defined empirical covariance '
                         '(for instance caused by singleton or collapsed samples). Try to decrease the number of components, '
                         'increase reg_covar, or scale the input data.') from None
    I = _array.array('d', bytes(8 * p * p))
    for i in range(p):
        I[i * p + i] = 1.0
    Linv = D.d(_K.trsolve(L, p, I, p, 0))
    return D.T(Linv, p, p)


def _rowsumsq(Y, n, p):
    return D.gemm(D.d(_K.ewise(Y, Y, n * p, 1, 1.0)), n, p, _ones(p), 1)


class GaussianMixture(BaseEstimator):
    def __init__(self, n_components=1, *, covariance_type='full', tol=1e-3, reg_covar=1e-6, max_iter=100, n_init=1,
                 init_params='kmeans', weights_init=None, means_init=None, precisions_init=None, random_state=None,
                 warm_start=False, verbose=0, verbose_interval=10):
        self.n_components = n_components
        self.covariance_type = covariance_type
        self.tol = tol
        self.reg_covar = reg_covar
        self.max_iter = max_iter
        self.n_init = n_init
        self.init_params = init_params
        self.weights_init = weights_init
        self.means_init = means_init
        self.precisions_init = precisions_init
        self.random_state = random_state
        self.warm_start = warm_start
        self.verbose = verbose
        self.verbose_interval = verbose_interval

    # ------------------------------------------------------------------ parameters
    def _estimate(self, f, n, p, R):
        """(weights nk, means K x p, covariances) from responsibilities R (n x K)"""
        K = self.n_components
        nk = D.gemm(R, K, n, _ones(n), 1, ta=True)
        nk = _array.array('d', [v + 10 * _EPS for v in nk])
        inv = _array.array('d', [1.0 / v for v in nk])
        means = D.d(_K.rowscale(D.gemm(R, K, n, f, p, ta=True), K, p, inv))
        ct, reg = self.covariance_type, float(self.reg_covar)
        if ct == 'full':
            RT = D.T(R, n, K)
            covs = []
            for k in range(K):
                diff = D.center(f, n, p, means[k * p:(k + 1) * p])
                wd = D.d(_K.rowscale(diff, n, p, RT[k * n:(k + 1) * n]))
                c = D.d(_K.ewise(D.gemm(wd, p, n, diff, p, ta=True), None, p * p, 2, 1.0 / nk[k]))
                covs.append(D.d(_K.ewise(c, None, p, 3, reg)))
        elif ct == 'tied':
            X2 = D.d(_K.gram(f, n, p))
            wm = D.d(_K.rowscale(means, K, p, nk))
            M2 = D.gemm(wm, p, K, means, p, ta=True)
            tot = sum(nk)
            c = D.d(_K.ewise(X2, M2, p * p, 6, 1.0 / tot))
            covs = D.d(_K.ewise(c, None, p, 3, reg))
        else:
            X2 = D.d(_K.ewise(f, f, n * p, 1, 1.0))
            avg = D.d(_K.rowscale(D.gemm(R, K, n, X2, p, ta=True), K, p, inv))
            dg = _array.array('d', [avg[t] - means[t] ** 2 + reg for t in range(K * p)])
            covs = dg if ct == 'diag' else _array.array('d', [sum(dg[k * p:(k + 1) * p]) / p for k in range(K)])
        return nk, means, covs

    def _set_precisions(self, p):
        ct, K = self.covariance_type, self.n_components
        if ct == 'full':
            self._pc = [_prec_chol_full(c, p) for c in self._covs]
        elif ct == 'tied':
            self._pc = _prec_chol_full(self._covs, p)
        else:
            if any(v <= 0 for v in self._covs):
                raise ValueError('Fitting the mixture model failed because some components have ill-defined empirical covariance '
                                 '(for instance caused by singleton or collapsed samples). Try to decrease the number of components, '
                                 'increase reg_covar, or scale the input data.')
            self._pc = _array.array('d', [1.0 / math.sqrt(v) for v in self._covs])

    def _log_gauss(self, f, n, p):
        """n x K matrix of log N(x | mu_k, Sigma_k)"""
        ct, K, mu, pc = self.covariance_type, self.n_components, self._means, self._pc
        out = _array.array('d', bytes(8 * n * K))
        if ct in ('full', 'tied'):
            for k in range(K):
                P = pc[k] if ct == 'full' else pc
                Y = D.gemm(f, n, p, P, p)
                m = D.gemm(P, p, p, mu[k * p:(k + 1) * p], 1, ta=True)        # mu_k P
                Y = D.center(Y, n, p, m)
                q = _rowsumsq(Y, n, p)
                logdet = sum(math.log(P[j * p + j]) for j in range(p))
                c = -0.5 * p * _LOG2PI + logdet
                for i in range(n):
                    out[i * K + k] = c - 0.5 * q[i]
            return out
        X2 = D.d(_K.ewise(f, f, n * p, 1, 1.0))
        if ct == 'diag':
            prec = _array.array('d', [v * v for v in pc])                     # K x p
            mp = D.d(_K.ewise(mu, prec, K * p, 1, 1.0))
            msq = [sum(mp[k * p + j] * mu[k * p + j] for j in range(p)) for k in range(K)]
            XM = D.gemm(f, n, p, mp, K, tb=True)
            X2P = D.gemm(X2, n, p, prec, K, tb=True)
            logdet = [sum(math.log(pc[k * p + j]) for j in range(p)) for k in range(K)]
            for i in range(n):
                for k in range(K):
                    lp = msq[k] - 2 * XM[i * K + k] + X2P[i * K + k]
                    out[i * K + k] = -0.5 * (p * _LOG2PI + lp) + logdet[k]
            return out
        prec = [v * v for v in pc]                                             # spherical
        msq = [sum(mu[k * p + j] ** 2 for j in range(p)) for k in range(K)]
        XM = D.gemm(f, n, p, mu, K, tb=True)
        xn = D.gemm(X2, n, p, _ones(p), 1)
        logdet = [p * math.log(v) for v in pc]
        for i in range(n):
            for k in range(K):
                lp = (msq[k] - 2 * XM[i * K + k] + xn[i]) * prec[k]
                out[i * K + k] = -0.5 * (p * _LOG2PI + lp) + logdet[k]
        return out

    def _weighted(self, f, n, p):
        Z = self._log_gauss(f, n, p)
        K = self.n_components
        lw = [math.log(w) if w > 0 else -math.inf for w in self.weights_]
        Z = D.d(_K.ewise(Z, _array.array('d', lw) * n, n * K, 0, 1.0))
        return Z

    def _e_step(self, f, n, p):
        """(mean log-likelihood, log responsibilities n x K, per-sample log-likelihood)"""
        K = self.n_components
        Z = self._weighted(f, n, p)
        LR = D.d(_K.softmax(Z, n, K, 1))
        am = D.argmax_rows(Z, n, K)
        lse = _array.array('d', [Z[i * K + am[i]] - LR[i * K + am[i]] for i in range(n)])
        return sum(lse) / n, LR, lse

    # ------------------------------------------------------------------ fitting
    def _init_resp(self, f, n, p, rng):
        K, ip = self.n_components, self.init_params
        R = _array.array('d', bytes(8 * n * K))
        if ip == 'kmeans':
            lab = KMeans(n_clusters=K, n_init=1, random_state=rng).fit(_matrix(f, n, p)).labels_
        elif ip == 'k-means++':
            C = D.d(_C.kmeanspp(f, n, p, K, None, _seed(rng), 2 + int(math.log(K))))
            lab = _nearest(f, n, p, C, K)[0]
        elif ip == 'random_from_data':
            C = D.take(f, n, p, rng.sample(range(n), K))
            lab = _nearest(f, n, p, C, K)[0]
            lab = list(lab)
        elif ip == 'random':
            for i in range(n):
                row = [rng.random() for _ in range(K)]
                s = sum(row)
                for k in range(K):
                    R[i * K + k] = row[k] / s
            return R
        else:
            raise ValueError(f"init_params must be 'kmeans', 'k-means++', 'random' or 'random_from_data', not {ip!r}.")
        for i in range(n):
            R[i * K + lab[i]] = 1.0
        return R

    def _initialize(self, f, n, p, rng):
        K = self.n_components
        if self.means_init is not None and self.weights_init is not None and self.precisions_init is not None:
            R = None
        else:
            R = self._init_resp(f, n, p, rng)
        if R is not None:
            nk, means, covs = self._estimate(f, n, p, R)
            tot = sum(nk)
            self.weights_ = [v / tot for v in nk]
            self._means, self._covs = means, covs
        if self.weights_init is not None:
            w = [float(v) for v in (self.weights_init.tolist() if hasattr(self.weights_init, 'tolist') else self.weights_init)]
            if len(w) != K or any(v < 0 for v in w) or abs(sum(w) - 1) > 1e-6:
                raise ValueError('weights_init must be non-negative, have n_components values and sum to 1.')
            self.weights_ = w
        if self.means_init is not None:
            m = self.means_init.tolist() if hasattr(self.means_init, 'tolist') else self.means_init
            self._means = _array.array('d', [float(v) for r in m for v in r])
            if len(self._means) != K * p:
                raise ValueError(f'means_init must have shape ({K}, {p}).')
        if self.precisions_init is not None:
            self._from_precisions(self.precisions_init, p)
        else:
            self._set_precisions(p)

    def _from_precisions(self, P, p):
        ct, K = self.covariance_type, self.n_components
        P = P.tolist() if hasattr(P, 'tolist') else P
        if ct == 'full':
            mats = [_array.array('d', [float(v) for r in M for v in r]) for M in P]
            self._pc = [_lower(_K.cholesky(M, p), p) for M in mats]       # precision = L L^T, and x L carries it
            self._covs = [D.solve_spd(M, p, self._eye(p), p) for M in mats]
        elif ct == 'tied':
            M = _array.array('d', [float(v) for r in P for v in r])
            self._pc = _lower(_K.cholesky(M, p), p)
            self._covs = D.solve_spd(M, p, self._eye(p), p)
        elif ct == 'diag':
            flat = _array.array('d', [float(v) for r in P for v in r])
            self._pc = _array.array('d', [math.sqrt(v) for v in flat]); self._covs = _array.array('d', [1.0 / v for v in flat])
        else:
            self._pc = _array.array('d', [math.sqrt(float(v)) for v in P]); self._covs = _array.array('d', [1.0 / float(v) for v in P])

    @staticmethod
    def _eye(p):
        I = _array.array('d', bytes(8 * p * p))
        for i in range(p):
            I[i * p + i] = 1.0
        return I

    def _m_step(self, f, n, p, LR):
        K = self.n_components
        R = _array.array('d', [math.exp(v) for v in LR])
        nk, self._means, self._covs = self._estimate(f, n, p, R)
        tot = sum(nk)
        self.weights_ = [v / tot for v in nk]
        self._set_precisions(p)

    def fit(self, X, y=None):
        self.fit_predict(X, y)
        return self

    def fit_predict(self, X, y=None):
        if self.covariance_type not in ('full', 'tied', 'diag', 'spherical'):
            raise ValueError(f"covariance_type must be 'full', 'tied', 'diag' or 'spherical', not {self.covariance_type!r}.")
        f, n, p = _flat(X)
        K = int(self.n_components)
        if n < K:
            raise ValueError(f'Expected n_samples >= n_components but got n_components = {K}, n_samples = {n}')
        self.n_features_in_ = p
        rng = _rng(self.random_state)
        warm = self.warm_start and hasattr(self, 'converged_')
        runs = 1 if warm else int(self.n_init)
        best, best_lb = None, -math.inf
        self.converged_ = False
        for _ in range(runs):
            if not warm:
                self._initialize(f, n, p, rng)
            lb = -math.inf
            converged = False
            it = 0
            for it in range(1, int(self.max_iter) + 1):
                prev = lb
                lb, LR, _ = self._e_step(f, n, p)
                self._m_step(f, n, p, LR)
                if abs(lb - prev) < self.tol:
                    converged = True
                    break
            if lb > best_lb or best is None:
                best_lb = lb
                best = (list(self.weights_), _array.array('d', self._means), self._covs, self._pc, it, converged)
        w, m, c, pc, it, conv = best
        self.weights_, self._means, self._covs, self._pc = w, m, c, pc
        self.n_iter_, self.converged_, self.lower_bound_ = it, conv, best_lb
        if not conv and self.max_iter > 0:
            warnings.warn('Best performing initialization did not converge. Try different init parameters, or increase '
                          'max_iter, tol, or check for degenerate data.', RuntimeWarning, stacklevel=2)
        self._publish(p)
        _, LR, _ = self._e_step(f, n, p)          # labels consistent with predict
        return list(D.argmax_rows(LR, n, K))

    def _publish(self, p):
        ct, K = self.covariance_type, self.n_components
        self.means_ = D.rows(self._means, K, p)
        if ct == 'full':
            self.covariances_ = [D.rows(c, p, p) for c in self._covs]
            self.precisions_cholesky_ = [D.rows(P, p, p) for P in self._pc]
            self.precisions_ = [D.rows(D.gemm(P, p, p, P, p, tb=True), p, p) for P in self._pc]
        elif ct == 'tied':
            self.covariances_ = D.rows(self._covs, p, p)
            self.precisions_cholesky_ = D.rows(self._pc, p, p)
            self.precisions_ = D.rows(D.gemm(self._pc, p, p, self._pc, p, tb=True), p, p)
        elif ct == 'diag':
            self.covariances_ = D.rows(self._covs, K, p)
            self.precisions_cholesky_ = D.rows(self._pc, K, p)
            self.precisions_ = [[v * v for v in r] for r in self.precisions_cholesky_]
        else:
            self.covariances_ = list(self._covs)
            self.precisions_cholesky_ = list(self._pc)
            self.precisions_ = [v * v for v in self._pc]

    # ------------------------------------------------------------------ inference
    def _test(self, X):
        if not hasattr(self, 'means_'):
            raise RuntimeError('GaussianMixture is not fitted yet; call fit() first.')
        f, n, p = _flat(X)
        if p != self.n_features_in_:
            raise ValueError(f'X has {p} features, the model was fitted with {self.n_features_in_}.')
        return f, n, p

    def score_samples(self, X):
        f, n, p = self._test(X)
        return list(self._e_step(f, n, p)[2])

    def score(self, X, y=None):
        f, n, p = self._test(X)
        return self._e_step(f, n, p)[0]

    def predict_proba(self, X):
        f, n, p = self._test(X)
        K = self.n_components
        LR = self._e_step(f, n, p)[1]
        return [[math.exp(LR[i * K + k]) for k in range(K)] for i in range(n)]

    def predict(self, X):
        f, n, p = self._test(X)
        return list(D.argmax_rows(self._weighted(f, n, p), n, self.n_components))

    def _n_parameters(self):
        K, p, ct = self.n_components, self.n_features_in_, self.covariance_type
        cov = {'full': K * p * (p + 1) / 2.0, 'diag': K * p, 'tied': p * (p + 1) / 2.0, 'spherical': K}[ct]
        return int(cov + K * p + K - 1)

    def bic(self, X):
        n = _flat(X)[1]
        return -2 * self.score(X) * n + self._n_parameters() * math.log(n)

    def aic(self, X):
        n = _flat(X)[1]
        return -2 * self.score(X) * n + 2 * self._n_parameters()

    def sample(self, n_samples=1):
        if n_samples < 1:
            raise ValueError(f'Invalid value for n_samples: {n_samples}; it must be >= 1.')
        if not hasattr(self, 'means_'):
            raise RuntimeError('GaussianMixture is not fitted yet; call fit() first.')
        rng = _rng(self.random_state)
        K, p, ct = self.n_components, self.n_features_in_, self.covariance_type
        counts = [0] * K
        cum, s = [], 0.0
        for w in self.weights_:
            s += w; cum.append(s)
        for _ in range(n_samples):
            u = rng.random() * s
            k = next((j for j, c in enumerate(cum) if u < c), K - 1)
            counts[k] += 1
        Xo, yo = [], []
        chol = None
        if ct == 'tied':
            chol = _lower(_K.cholesky(self._covs, p), p)
        for k in range(K):
            mu = self._means[k * p:(k + 1) * p]
            if ct == 'full':
                L = _lower(_K.cholesky(self._covs[k], p), p)
            elif ct == 'tied':
                L = chol
            for _ in range(counts[k]):
                z = [rng.gauss(0, 1) for _ in range(p)]
                if ct in ('full', 'tied'):
                    x = [mu[i] + sum(L[i * p + j] * z[j] for j in range(i + 1)) for i in range(p)]
                elif ct == 'diag':
                    x = [mu[i] + math.sqrt(self._covs[k * p + i]) * z[i] for i in range(p)]
                else:
                    sd = math.sqrt(self._covs[k])
                    x = [mu[i] + sd * z[i] for i in range(p)]
                Xo.append(x); yo.append(k)
        return Xo, yo


__all__ = ['GaussianMixture']
