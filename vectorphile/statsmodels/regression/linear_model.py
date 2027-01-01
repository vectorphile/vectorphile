"""Linear regression: OLS, WLS, GLS, GLSAR and their results (statsmodels.regression.linear_model)"""
import math

import vectorphile.numpy as np
from vectorphile.scipy import stats as _st

from ..base.model import LikelihoodModelResults, Model, Summary, summary_table
from ..tools.tools import asfloat, pinv_extended


def _group_sums(x, groups):
    labels, inverse = np.unique(np.asarray(groups), return_inverse=True); out = np.zeros((labels.shape[0], x.shape[1]))
    np.add.at(out, inverse, x)
    return out, labels.shape[0]


class RegressionModel(Model):
    """The shared fitting of the linear models: they differ in how the data is whitened"""

    def __init__(self, endog, exog, missing='none', hasconst=None, **kwargs):
        super().__init__(endog, exog, missing=missing, hasconst=hasconst, **kwargs)
        if self.exog is None: raise ValueError('a regression needs exog')
        self.pinv_wexog, self.normalized_cov_params, self.rank = None, None, None
        self._df_model, self._df_resid = None, None
        self.initialize()

    def initialize(self):
        self.wexog = self.whiten(self.exog); self.wendog = self.whiten(self.endog); self.nobs = float(self.wexog.shape[0])

    @property
    def df_model(self):
        if self._df_model is None:
            if self.rank is None: self.rank = int(np.linalg.matrix_rank(self.exog))
            self._df_model = float(self.rank - self.k_constant)
        return self._df_model
    @df_model.setter
    def df_model(self, value): self._df_model = value

    @property
    def df_resid(self):
        if self._df_resid is None:
            if self.rank is None: self.rank = int(np.linalg.matrix_rank(self.exog))
            self._df_resid = self.nobs - self.rank
        return self._df_resid
    @df_resid.setter
    def df_resid(self, value): self._df_resid = value

    def whiten(self, x): return x

    def fit(self, method='pinv', cov_type='nonrobust', cov_kwds=None, use_t=None, **kwargs):
        """Fits by least squares. method: 'pinv' (pseudo-inverse) or 'qr'. cov_type: 'nonrobust', 'HC0'..'HC3', 'HAC', 'cluster', 'fixed scale'."""
        if method == 'pinv':
            if self.pinv_wexog is None or self.normalized_cov_params is None or self.rank is None:
                self.pinv_wexog, singular = pinv_extended(self.wexog); self.normalized_cov_params = self.pinv_wexog @ self.pinv_wexog.T
                self.wexog_singular_values = singular; self.rank = int(np.linalg.matrix_rank(np.diag(singular)))
            beta = self.pinv_wexog @ self.wendog
        elif method == 'qr':
            q, r = np.linalg.qr(self.wexog); self.exog_Q, self.exog_R = q, r
            self.normalized_cov_params = np.linalg.inv(r.T @ r); self.wexog_singular_values = np.linalg.svd(r, compute_uv=False)
            self.rank = int(np.linalg.matrix_rank(r)); self.effects = q.T @ self.wendog; beta = np.linalg.solve(r, self.effects)
            if self.pinv_wexog is None: self.pinv_wexog = pinv_extended(self.wexog)[0]
        else: raise ValueError('method has to be "pinv" or "qr"')
        if self._df_model is None: self._df_model = float(self.rank - self.k_constant)
        if self._df_resid is None: self._df_resid = self.nobs - self.rank
        cls = OLSResults if isinstance(self, OLS) else RegressionResults
        return cls(self, beta, normalized_cov_params=self.normalized_cov_params, cov_type=cov_type, cov_kwds=cov_kwds, use_t=use_t, **kwargs)

    def predict(self, params, exog=None):
        """exog @ params"""
        params = asfloat(params)
        return self._exog_for(exog) @ params

    def fit_regularized(self, method='elastic_net', alpha=0.0, L1_wt=1.0, start_params=None, profile_scale=False, refit=False, maxiter=50, cnvrg_tol=1e-10, zero_tol=1e-8, **kwargs):
        """Minimises 0.5*RSS/n + alpha*((1 - L1_wt)*|b|^2/2 + L1_wt*|b|_1) by coordinate descent; alpha may be one number or one per coefficient"""
        if method not in ('elastic_net', 'sqrt_lasso'): raise ValueError("method for fit_regularized must be 'elastic_net' or 'sqrt_lasso'")
        if method == 'sqrt_lasso': raise NotImplementedError('sqrt_lasso is not in vectorphile.statsmodels: use elastic_net')
        x, y, n, k = self.wexog, self.wendog, self.wexog.shape[0], self.wexog.shape[1]
        if L1_wt == 0:
            u, s, vt = np.linalg.svd(x, full_matrices=False); q = (u.T @ y) * s; s2 = s * s
            if np.asarray(alpha).ndim == 0: params = vt.T @ (q / (s2 + float(alpha) * n))
            else: params = np.linalg.solve(x.T @ x + n * np.diag(asfloat(alpha)), x.T @ y)
            return RegularizedResults(self, params)
        alphas = (np.zeros(k) + asfloat(alpha)).tolist(); params = [0.0] * k if start_params is None else asfloat(start_params).tolist()
        frozen = [False] * k; columns = [x[:, j] for j in range(k)]; squares = [float(c @ c) / n for c in columns]
        resid = y - x @ np.asarray(params)
        for itr in range(maxiter):
            saved = list(params)
            for j in range(k):
                if frozen[j]: continue
                b = params[j]; partial = resid + columns[j] * b            # what is left when coefficient j is taken out
                c = squares[j] + alphas[j] * (1 - L1_wt); d = -float(columns[j] @ partial) / n; l1 = alphas[j] * L1_wt
                new = 0.0 if l1 > abs(d) else ((l1 - d) / c if d >= 0 else -(l1 + d) / c)
                if new != b: resid = partial - columns[j] * new; params[j] = new
            if itr > 0:
                for j in range(k):
                    if abs(params[j]) < zero_tol: frozen[j] = True
            if max(abs(a - b) for a, b in zip(params, saved)) < cnvrg_tol: break
        params = np.asarray([0.0 if abs(p) < zero_tol else p for p in params])
        if not refit: return RegularizedResults(self, params)
        keep = np.where(params != 0)[0].tolist(); out = np.zeros(k)
        if keep:
            sub = type(self)(self.endog, self.exog[:, keep], **{key: getattr(self, key) for key in self._init_keys}).fit()
            for i, j in enumerate(keep): out[j] = sub._params[i]
        return RegularizedResults(self, out)

    def get_distribution(self, params, scale, exog=None, dist_class=None):
        fit = self.predict(params, exog)
        return _st.norm(loc=fit, scale=math.sqrt(scale))


class RegularizedResults:
    """The coefficients of a penalised fit"""
    def __init__(self, model, params): self.model, self.params = model, params; self.fittedvalues = model.predict(params)
    def predict(self, exog=None): return self.model.predict(self.params, exog)


class GLS(RegressionModel):
    """Generalized least squares. sigma: the covariance of the errors, as a matrix, or its diagonal as a vector (None for OLS)."""

    def __init__(self, endog, exog, sigma=None, missing='none', hasconst=None, **kwargs):
        if sigma is not None:
            sigma = asfloat(sigma)
            if sigma.ndim == 0: sigma = None
        self.sigma, self.cholsigmainv = sigma, None
        if sigma is not None:
            n = len(endog.values) if hasattr(endog, 'values') and hasattr(endog, 'names') else len(endog)
            if sigma.ndim == 1:
                if sigma.shape[0] != n: raise ValueError('Sigma must be a scalar, 1d of length %s or a 2d array of shape %s x %s' % (n, n, n))
                self.cholsigmainv = 1.0 / np.sqrt(sigma)
            else:
                if sigma.shape != (n, n): raise ValueError('Sigma must be a scalar, 1d of length %s or a 2d array of shape %s x %s' % (n, n, n))
                self.cholsigmainv = np.linalg.cholesky(np.linalg.inv(sigma)).T
        super().__init__(endog, exog, missing=missing, hasconst=hasconst, **kwargs)

    def whiten(self, x):
        x = asfloat(x)
        if self.sigma is None: return x
        if self.sigma.ndim == 1: return x * self.cholsigmainv if x.ndim == 1 else x * self.cholsigmainv[:, None]
        return self.cholsigmainv @ x

    def loglike(self, params):
        """The log-likelihood with the error variance profiled out"""
        nobs2 = self.nobs / 2.0; resid = self.wendog - self.wexog @ asfloat(params); ssr = float(np.sum(resid ** 2))
        llf = -math.log(ssr) * nobs2 - (1 + math.log(math.pi / nobs2)) * nobs2
        if self.sigma is not None:
            llf -= 0.5 * float(np.sum(np.log(self.sigma))) if self.sigma.ndim == 1 else 0.5 * float(np.linalg.slogdet(self.sigma)[1])
        return llf


class WLS(RegressionModel):
    """Weighted least squares. weights: one per observation, proportional to the inverse of its error variance."""

    def __init__(self, endog, exog, weights=1.0, missing='none', hasconst=None, **kwargs):
        w = asfloat(weights)
        n = len(endog.values) if hasattr(endog, 'values') and hasattr(endog, 'names') else len(endog)
        if w.ndim == 0: w = np.full((n,), float(w))
        w = w.reshape(-1)
        if w.shape[0] != n: raise ValueError('Weights must be scalar or same length as design')
        self.weights = w
        super().__init__(endog, exog, missing=missing, hasconst=hasconst, **kwargs)

    def whiten(self, x):
        x = asfloat(x); root = np.sqrt(self.weights)
        return root * x if x.ndim == 1 else root[:, None] * x

    def loglike(self, params):
        nobs2 = self.nobs / 2.0; ssr = float(np.sum((self.wendog - self.wexog @ asfloat(params)) ** 2))
        return -math.log(ssr) * nobs2 - (1 + math.log(math.pi / nobs2)) * nobs2 + 0.5 * float(np.sum(np.log(self.weights)))


class OLS(WLS):
    """Ordinary least squares. No constant is added: use add_constant for an intercept."""

    def __init__(self, endog, exog=None, missing='none', hasconst=None, **kwargs):
        if 'weights' in kwargs: raise ValueError('Weights are not supported in OLS and will be ignored. An exception will be raised in the next version.')
        super().__init__(endog, exog, missing=missing, hasconst=hasconst, **kwargs)

    def whiten(self, x): return asfloat(x)

    def loglike(self, params, scale=None):
        nobs2 = self.nobs / 2.0; nobs = float(self.nobs); resid = self.endog - self.exog @ asfloat(params); ssr = float(np.sum(resid ** 2))
        if scale is None: return -nobs2 * math.log(2 * math.pi) - nobs2 * math.log(ssr / nobs) - nobs2
        return -nobs2 * math.log(2 * math.pi) - nobs2 * math.log(scale) - 0.5 * ssr / scale

    def score(self, params, scale=None):
        params = asfloat(params); xtx, xty = self.wexog.T @ self.wexog, self.wexog.T @ self.wendog; sdr = -xty + xtx @ params
        if scale is None:
            ssr = float(self.wendog @ self.wendog - 2 * (xty @ params) + params @ xtx @ params)
            return -self.nobs * sdr / ssr
        return -sdr / scale

    def hessian(self, params, scale=None):
        params = asfloat(params); xtx, xty = self.wexog.T @ self.wexog, self.wexog.T @ self.wendog
        if scale is None:
            ssr = float(self.wendog @ self.wendog - 2 * (xty @ params) + params @ xtx @ params); ssrp = -2 * xty + 2 * (xtx @ params)
            return -self.nobs * (xtx / ssr - np.outer(ssrp, ssrp) / (2 * ssr ** 2))       # the derivative of score(); statsmodels 0.15 returns -n/2 * (xtx/ssr - outer/ssr^2) here
        return -xtx / scale


def yule_walker(x, order=1, method='adjusted', df=None, inv=False, demean=True):
    """(the AR coefficients, the standard deviation of the noise) from the Yule-Walker equations"""
    method = str(method).lower()
    if method not in ('adjusted', 'mle'): raise ValueError("ACF estimation method must be 'adjusted' or 'MLE'")
    x = asfloat(x).reshape(-1).copy()
    if demean: x = x - float(np.mean(x))
    n = df or x.shape[0]; adj = method == 'adjusted'
    if x.ndim > 1 and x.shape[1] != 1: raise ValueError('expecting a vector to estimate AR parameters')
    r = np.zeros(order + 1); r[0] = float(np.sum(x ** 2)) / n
    for k in range(1, order + 1): r[k] = float(np.sum(x[0:-k] * x[k:])) / (n - k * adj)
    idx = np.abs(np.arange(order)[:, None] - np.arange(order)[None, :]); R = r[:-1][idx]
    try: rho = np.linalg.solve(R, r[1:])
    except Exception:      # noqa: BLE001  (a singular matrix: the least-squares solution, as statsmodels does)
        rho = np.linalg.pinv(R) @ r[1:]
    sigmasq = r[0] - float(np.sum(r[1:] * rho)); sigma = math.sqrt(sigmasq) if sigmasq == sigmasq and sigmasq > 0 else float('nan')
    return (rho, sigma, np.linalg.inv(R)) if inv else (rho, sigma)


def burg(endog, order=1, demean=True):
    """(the AR coefficients, the variance of the noise) by Burg's method"""
    from ..tsa.stattools import levinson_durbin_pacf, pacf_burg
    endog = asfloat(endog).reshape(-1)
    if order < 1: raise ValueError('order must be an integer larger than 1')
    if demean: endog = endog - float(np.mean(endog))
    pacf, sigma = pacf_burg(endog, order, demean=demean)
    ar, _ = levinson_durbin_pacf(pacf)
    return ar, float(sigma[-1])


class GLSAR(GLS):
    """Least squares with errors that follow an AR(p) process. rho: the order, or the AR coefficients."""

    def __init__(self, endog, exog=None, rho=1, missing='none', hasconst=None, **kwargs):
        if isinstance(rho, (int, np.integer)): self.order = int(rho); self.rho = np.zeros(self.order)
        else:
            self.rho = np.atleast_1d(asfloat(rho)).reshape(-1); self.order = self.rho.shape[0]
        if exog is None: exog = np.ones((len(endog), 1))
        super().__init__(endog, exog, sigma=None, missing=missing, hasconst=hasconst, **kwargs)

    def iterative_fit(self, maxiter=3, rtol=1e-4, **kwargs):
        """Alternates between the regression and the AR coefficients of its residuals"""
        converged, history = False, {'params': [], 'rho': [self.rho]}
        for i in range(maxiter - 1):
            self._df_model = self._df_resid = None; self.pinv_wexog = None; self.initialize()
            results = self.fit(); history['params'].append(results._params)
            if i == 0: last = self.rho
            self.rho, _ = yule_walker(results.resid if not hasattr(results.resid, 'to_numpy') else results.resid.to_numpy(), order=self.order, df=None)
            history['rho'].append(self.rho)
            if i > 0 and bool(np.allclose(last, self.rho, rtol=rtol)): converged = True; break
            last = self.rho
        if True:       # the last coefficients whiten the data of the fit that is returned
            self._df_model = self._df_resid = None; self.pinv_wexog = None; self.initialize()
        results = self.fit(history=history, **kwargs); results.iter = i + 1 if maxiter > 1 else 1
        history['params'].append(results._params); results.converged = converged
        return results

    def whiten(self, x):
        x = asfloat(x); out = x.copy()
        for i in range(self.order): out[(i + 1):] = out[(i + 1):] - float(self.rho[i]) * x[0:-(i + 1)]
        return out[self.order:]


class RegressionResults(LikelihoodModelResults):
    """The results of a linear regression"""

    def __init__(self, model, params, normalized_cov_params=None, scale=1.0, cov_type='nonrobust', cov_kwds=None, use_t=None, **kwargs):
        super().__init__(model, params, normalized_cov_params, scale)
        self._wexog_singular_values = getattr(model, 'wexog_singular_values', None)
        self.df_model, self.df_resid, self.nobs, self.k_constant = model.df_model, model.df_resid, float(model.wexog.shape[0]), model.k_constant
        self.params = self._wrap(params); self.cov_params_default = None
        self.scale = float(self.wresid @ self.wresid) / self.df_resid if self.df_resid > 0 else float('nan')
        if cov_type == 'nonrobust':
            self.cov_type = 'nonrobust'; self.cov_kwds = {'description': 'Standard Errors assume that the covariance matrix of the errors is correctly specified.'}
            self.use_t = True if use_t is None else use_t
        else:
            cov_kwds = dict(cov_kwds or {})
            if 'use_t' in cov_kwds:
                use_t_2 = cov_kwds.pop('use_t'); use_t = use_t_2 if use_t is None else use_t
            self.get_robustcov_results(cov_type=cov_type, use_self=True, use_t=use_t, **cov_kwds)
        for key, value in kwargs.items(): setattr(self, key, value)

    def _rows(self, values):
        if not self.model.data.pandas or self.model.data.row_labels is None or len(self.model.data.row_labels) != values.shape[0]: return values
        import vectorphile.pandas as pd
        return pd.Series(values, index=list(self.model.data.row_labels))

    # residuals and fitted values
    @property
    def wresid(self): return self.model.wendog - self.model.wexog @ self._params
    @property
    def resid(self): return self._rows(self.model.endog - self.model.exog @ self._params)
    @property
    def fittedvalues(self): return self._rows(self.model.exog @ self._params)
    @property
    def resid_pearson(self): return self.wresid / math.sqrt(self.scale)

    # sums of squares
    @property
    def ssr(self): w = self.wresid; return float(w @ w)
    @property
    def uncentered_tss(self): w = self.model.wendog; return float(w @ w)
    @property
    def centered_tss(self):
        model = self.model; weights, sigma = getattr(model, 'weights', None), getattr(model, 'sigma', None)
        if weights is not None:
            mean = float(np.sum(weights * model.endog)) / float(np.sum(weights)); return float(np.sum(weights * (model.endog - mean) ** 2))
        if sigma is not None:
            iota = model.whiten(np.ones(model.endog.shape[0])); mean = float(model.wendog @ iota) / float(iota @ iota)
            return float(np.sum(model.whiten(model.endog - mean) ** 2))
        centered = model.wendog - float(np.mean(model.wendog)); return float(centered @ centered)
    @property
    def ess(self): return (self.centered_tss if self.k_constant else self.uncentered_tss) - self.ssr
    @property
    def rsquared(self): return 1 - self.ssr / (self.centered_tss if self.k_constant else self.uncentered_tss)
    @property
    def rsquared_adj(self): return 1 - (self.nobs - self.k_constant) / self.df_resid * (1 - self.rsquared)
    @property
    def mse_model(self): return self.ess / self.df_model if self.df_model else float('nan')
    @property
    def mse_resid(self): return self.ssr / self.df_resid
    @property
    def mse_total(self): return (self.centered_tss if self.k_constant else self.uncentered_tss) / (self.df_resid + self.df_model)

    @property
    def fvalue(self):
        if self.cov_type != 'nonrobust':
            k = self._params.shape[0]; mat = np.eye(k); const = self.model.data.const_idx
            if self.k_constant == 1:
                if const is None: return float('nan')
                mat = mat[[i for i in range(k) if i != const]]
                if mat.size == 0: return float('nan')
            ft = self.f_test(mat); self._cache['f_pvalue'] = float(ft.pvalue)
            return float(ft.fvalue)
        return self.mse_model / self.mse_resid
    @property
    def f_pvalue(self):
        if self.cov_type != 'nonrobust':
            self._cache.pop('f_pvalue', None); self.fvalue
            return self._cache.get('f_pvalue', float('nan'))
        if self.df_model == 0: return float('nan')
        return float(_st.f.sf(self.fvalue, self.df_model, self.df_resid))

    # likelihood and information criteria
    @property
    def llf(self): return self.model.loglike(self._params)
    @property
    def aic(self): return -2 * self.llf + 2 * (self.df_model + self.k_constant)
    @property
    def bic(self): return -2 * self.llf + math.log(self.nobs) * (self.df_model + self.k_constant)

    def info_criteria(self, crit, dk_params=0):
        """'aic', 'bic', 'aicc' or 'hqic', counting dk_params more parameters"""
        from ..tools import eval_measures as em
        k = self.df_model + self.k_constant + dk_params
        if crit.lower() not in ('aic', 'bic', 'aicc', 'hqic'): raise ValueError('Name of information criterion not recognized.')
        return getattr(em, crit.lower())(self.llf, self.nobs, k)

    @property
    def eigenvals(self):
        if self._wexog_singular_values is not None: return np.sort(self._wexog_singular_values ** 2)[::-1]
        return np.sort(np.linalg.eigvalsh(self.model.wexog.T @ self.model.wexog))[::-1]
    @property
    def condition_number(self): e = self.eigenvals; return math.sqrt(float(e[0]) / float(e[-1]))

    # covariances that stay valid when the error variance is not constant
    def _hccm(self, scale): p = self.model.pinv_wexog; return p @ (scale[:, None] * p.T)
    def _leverage(self): x = self.model.wexog; return np.sum((x @ self.normalized_cov_params) * x, axis=1)
    @property
    def cov_HC0(self): self.het_scale = self.wresid ** 2; return self._hccm(self.het_scale)
    @property
    def cov_HC1(self): self.het_scale = self.nobs / self.df_resid * self.wresid ** 2; return self._hccm(self.het_scale)
    @property
    def cov_HC2(self): self.het_scale = self.wresid ** 2 / (1 - self._leverage()); return self._hccm(self.het_scale)
    @property
    def cov_HC3(self): self.het_scale = (self.wresid / (1 - self._leverage())) ** 2; return self._hccm(self.het_scale)
    HC0_se = property(lambda self: self._wrap(np.sqrt(np.diag(self.cov_HC0))))
    HC1_se = property(lambda self: self._wrap(np.sqrt(np.diag(self.cov_HC1))))
    HC2_se = property(lambda self: self._wrap(np.sqrt(np.diag(self.cov_HC2))))
    HC3_se = property(lambda self: self._wrap(np.sqrt(np.diag(self.cov_HC3))))

    def get_robustcov_results(self, cov_type='HC1', use_t=None, use_self=False, **kwds):
        """The same fit with another covariance of the parameters.

        'HC0'..'HC3'; 'HAC' with maxlags (and kernel 'bartlett' or 'uniform', use_correction); 'cluster' with groups;
        'fixed scale' with scale; 'nonrobust'."""
        res = self if use_self else type(self)(self.model, self._params, normalized_cov_params=self.normalized_cov_params, scale=self.scale)
        res.cov_type = cov_type
        if use_t is None: use_t = self.use_t
        res.cov_kwds = {'use_t': use_t}; res.use_t = use_t; res.df_resid_inference = None
        kind = cov_type.upper() if cov_type.upper() in ('HC0', 'HC1', 'HC2', 'HC3', 'HAC') else cov_type
        xu = self.model.wexog * self.wresid[:, None]; bread = self.normalized_cov_params; nobs, k = xu.shape
        if kind == 'nonrobust': res.cov_params_default = None
        elif kind == 'fixed scale':
            res.cov_kwds['scale'] = scale = kwds.get('scale', 1.0); res.cov_params_default = scale * self.normalized_cov_params
        elif kind in ('HC0', 'HC1', 'HC2', 'HC3'):
            if kwds: raise ValueError('heteroscedasticity robust covariance does not use keywords')
            res.cov_params_default = getattr(self, 'cov_' + kind)
        elif kind == 'HAC':
            maxlags = kwds.get('maxlags'); maxlags = int(math.floor(4 * (nobs / 100.0) ** (2.0 / 9.0))) if maxlags is None else int(maxlags)
            kernel = kwds.get('kernel', 'bartlett'); use_correction = kwds.get('use_correction', False)
            if callable(kernel): weights = asfloat(kernel(maxlags)).tolist()
            elif kernel == 'bartlett': weights = [1 - i / (maxlags + 1.0) for i in range(maxlags + 1)]
            elif kernel == 'uniform': weights = [1.0] * (maxlags + 1)
            else: raise ValueError("kernel must be 'bartlett', 'uniform' or a function of the number of lags")
            S = weights[0] * (xu.T @ xu)
            for lag in range(1, maxlags + 1):
                s = xu[lag:].T @ xu[:-lag]; S = S + weights[lag] * (s + s.T)
            cov = bread @ S @ bread
            if use_correction: cov = cov * (nobs / float(nobs - k))
            res.cov_kwds.update(maxlags=maxlags, kernel=kernel, use_correction=use_correction); res.cov_params_default = cov
        elif kind == 'cluster':
            if 'groups' not in kwds: raise ValueError('cluster covariance needs groups')
            groups = np.asarray(kwds['groups'].to_numpy() if hasattr(kwds['groups'], 'to_numpy') else kwds['groups']).reshape(-1)
            use_correction = kwds.get('use_correction', True); sums, n_groups = _group_sums(xu, groups)
            cov = bread @ (sums.T @ sums) @ bread
            if use_correction: cov = cov * (n_groups / (n_groups - 1.0) * ((nobs - 1.0) / float(nobs - k)))
            res.cov_kwds.update(groups=groups, use_correction=use_correction); res.n_groups = n_groups; res.cov_params_default = cov
            if kwds.get('df_correction', None) is not False: res.df_resid_inference = n_groups - 1
        else: raise ValueError('cov_type not recognized. See docstring for available options and spelling')
        return res

    # prediction
    def predict(self, exog=None, transform=True): return self.model.predict(self._params, exog)

    def get_prediction(self, exog=None, transform=True, weights=None, row_labels=None, **kwargs):
        """Predictions with their standard errors and intervals"""
        if exog is None:
            x = self.model.exog; weights = getattr(self.model, 'weights', None) if weights is None else weights
        else: x = self.model._exog_for(exog)
        weights = 1.0 if weights is None else asfloat(weights)
        mean = x @ self._params; cov = self._cov(); var_mean = np.sum((x @ cov) * x, axis=1)
        var_resid = (self.cov_kwds['scale'] if self.cov_type == 'fixed scale' else self.scale) / weights
        return PredictionResults(mean, var_mean, var_resid, df=self.df_resid, dist='t' if self.use_t else 'norm', row_labels=row_labels)

    def get_influence(self):
        from ..stats.outliers_influence import OLSInfluence
        return OLSInfluence(self)

    def outlier_test(self, method='bonf', alpha=0.05, labels=None, order=False, cutoff=None):
        """Each observation's studentized residual with its p-value and the adjusted one"""
        from ..stats.multitest import multipletests
        resid = self.get_influence().resid_studentized_external; df = self.df_resid - 1
        unadj = _st.t.sf(np.abs(resid), df) * 2; adj = multipletests(unadj, alpha=alpha, method=method)[1]
        return np.column_stack([resid, unadj, adj])

    # comparing nested models
    def compare_f_test(self, restricted):
        """(F, p-value, difference in degrees of freedom) against a model nested in this one"""
        df_diff = restricted.df_resid - self.df_resid; f = (restricted.ssr - self.ssr) / df_diff / self.ssr * self.df_resid
        return f, float(_st.f.sf(f, df_diff, self.df_resid)), df_diff

    def compare_lr_test(self, restricted, large_sample=False):
        lrdf = restricted.df_resid - self.df_resid; stat = -2 * (restricted.llf - self.llf)
        return stat, float(_st.chi2.sf(stat, lrdf)), lrdf

    def compare_lm_test(self, restricted, demean=True, use_lr=False):
        """(LM statistic, p-value, degrees of freedom) against a model nested in this one"""
        wresid, wexog = restricted.wresid, self.model.wexog; n = wexog.shape[0]; df = int(restricted.df_resid - self.df_resid)
        scores = wexog * wresid[:, None]
        if use_lr: scores = wexog * self.wresid[:, None]; demean = False
        s = np.mean(scores, axis=0)
        if demean: scores = scores - s
        S = scores.T @ scores / n if self.cov_type in ('nonrobust', 'HC0', 'HC1', 'HC2', 'HC3') else None
        if self.cov_type == 'nonrobust': S = float(np.mean(wresid ** 2)) * (wexog.T @ wexog) / n
        if S is None: raise ValueError('compare_lm_test supports nonrobust and HC covariances')
        stat = n * float(s @ np.linalg.inv(S) @ s)
        return stat, float(_st.chi2.sf(stat, df)), df

    def remove_data(self): return None
    def save(self, fname, remove_data=False):
        import pickle
        with open(fname, 'wb') as f: pickle.dump(self, f)

    def summary(self, yname=None, xname=None, title=None, alpha=0.05, slim=False):
        """The fit as a table of text"""
        from ..stats.stattools import durbin_watson, jarque_bera, omni_normtest
        model = type(self.model).__name__; names = list(xname or self.model.exog_names); use_t = self.use_t
        ci = self.conf_int(alpha); ci = (ci.to_numpy() if hasattr(ci, 'to_numpy') else ci).tolist()
        num = lambda v, f='%#8.4g': f % v       # noqa: E731
        left = [('Dep. Variable:', str(yname or self.model.endog_names)), ('Model:', model), ('Method:', 'Least Squares'), ('No. Observations:', '%d' % self.nobs), ('Df Residuals:', '%d' % self.df_resid), ('Df Model:', '%d' % self.df_model), ('Covariance Type:', self.cov_type)]
        right = [('R-squared%s:' % ('' if self.k_constant else ' (uncentered)'), '%.3f' % self.rsquared), ('Adj. R-squared%s:' % ('' if self.k_constant else ' (uncentered)'), '%.3f' % self.rsquared_adj),
                 ('F-statistic:', num(self.fvalue)), ('Prob (F-statistic):', '%.3g' % self.f_pvalue), ('Log-Likelihood:', '%.5g' % self.llf), ('AIC:', num(self.aic, '%.4g')), ('BIC:', num(self.bic, '%.4g'))]
        extra = []
        if not slim:
            resid = self.wresid; omni, omni_p = omni_normtest(resid) if resid.shape[0] >= 8 else (float('nan'), float('nan')); jb, jb_p, skew, kurt = jarque_bera(resid)
            extra = [('Omnibus:', '%.3f' % omni), ('Durbin-Watson:', '%.3f' % durbin_watson(resid)), ('Prob(Omnibus):', '%.3f' % omni_p), ('Jarque-Bera (JB):', '%.3f' % jb),
                     ('Skew:', '%.3f' % skew), ('Prob(JB):', '%.3g' % jb_p), ('Kurtosis:', '%.3f' % kurt), ('Cond. No.', '%.3g' % self.condition_number)]
        notes = [self.cov_kwds['description']] if self.cov_type == 'nonrobust' else ['Standard Errors are heteroscedasticity robust (%s)' % self.cov_type if self.cov_type.upper().startswith('HC') else 'Standard Errors are robust (%s)' % self.cov_type]
        if self.condition_number > 1000: notes.append('The condition number is large, %.3g. This might indicate that there are strong multicollinearity or other numerical problems.' % self.condition_number)
        bse, tv, pv = np.sqrt(np.diag(self._cov())).tolist(), None, None
        tv = (self._params / np.sqrt(np.diag(self._cov()))).tolist(); pv = np.asarray(self.pvalues.to_numpy() if hasattr(self.pvalues, 'to_numpy') else self.pvalues).tolist()
        return Summary(summary_table(title or model + ' Regression Results', left, right, names, self._params.tolist(), bse, tv, pv, ci, 't' if use_t else 'z', alpha, notes, extra))


class OLSResults(RegressionResults):
    """The results of an OLS fit"""


class PredictionResults:
    """Predicted means with their standard errors; conf_int(obs=True) gives intervals for new observations"""

    def __init__(self, predicted_mean, var_pred_mean, var_resid, df=None, dist=None, row_labels=None):
        self.predicted_mean = self.predicted = predicted_mean; self.var_pred_mean, self.var_resid, self.df, self.row_labels = var_pred_mean, var_resid, df, row_labels
        self.dist = dist if dist in ('norm', 't') else 'norm'

    @property
    def se_obs(self): return np.sqrt(self.var_pred_mean + self.var_resid)
    @property
    def se_mean(self): return np.sqrt(self.var_pred_mean)
    se = se_mean
    @property
    def tvalues(self): return self.predicted_mean / self.se_mean

    def _q(self, alpha): return float(_st.t.ppf(1 - alpha / 2.0, self.df)) if self.dist == 't' else float(_st.norm.ppf(1 - alpha / 2.0))

    def conf_int(self, obs=False, alpha=0.05):
        se = self.se_obs if obs else self.se_mean; q = self._q(alpha)
        return np.column_stack([self.predicted_mean - q * se, self.predicted_mean + q * se])

    def t_test(self, value=0, alternative='two-sided'):
        stat = (self.predicted_mean - value) / self.se_mean; sf = (lambda v: _st.t.sf(v, self.df)) if self.dist == 't' else _st.norm.sf
        if alternative in ('two-sided', '2-sided', '2s'): return stat, sf(np.abs(stat)) * 2
        if alternative in ('larger', 'l'): return stat, sf(stat)
        if alternative in ('smaller', 's'): return stat, 1 - sf(stat)
        raise ValueError('invalid alternative')

    def summary_frame(self, alpha=0.05):
        """A table: mean, mean_se, mean_ci_lower, mean_ci_upper, obs_ci_lower, obs_ci_upper"""
        import vectorphile.pandas as pd
        ci, ci_obs = self.conf_int(alpha=alpha), self.conf_int(alpha=alpha, obs=True)
        data = {'mean': self.predicted_mean, 'mean_se': self.se_mean, 'mean_ci_lower': ci[:, 0], 'mean_ci_upper': ci[:, 1], 'obs_ci_lower': ci_obs[:, 0], 'obs_ci_upper': ci_obs[:, 1]}
        return pd.DataFrame(data, index=list(self.row_labels)) if self.row_labels is not None else pd.DataFrame(data)
