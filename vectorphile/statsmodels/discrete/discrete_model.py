"""Models of limited responses: Logit, Probit, Poisson, NegativeBinomial, MNLogit (statsmodels.discrete.discrete_model)"""
import math
import warnings

import vectorphile.numpy as np
from vectorphile.scipy import special as _sp
from vectorphile.scipy import stats as _st

from ..base.model import LikelihoodModelResults, Model, Summary, robust_covariance, summary_table
from ..genmod.families import links as _links
from ..tools.numdiff import approx_fprime
from ..tools.sm_exceptions import ConvergenceWarning, PerfectSeparationWarning
from ..tools.tools import asfloat

FLOAT_EPS = 2.220446049250313e-16
__all__ = ['Logit', 'Probit', 'Poisson', 'NegativeBinomial', 'MNLogit', 'DiscreteModel', 'BinaryModel', 'CountModel', 'MultinomialModel', 'DiscreteResults', 'BinaryResults', 'LogitResults', 'ProbitResults',
           'CountResults', 'PoissonResults', 'NegativeBinomialResults', 'MultinomialResults', 'DiscreteMargins']


class DiscreteModel(Model):
    """The shared fitting of these models: Newton's method on the log-likelihood"""
    k_extra = 0

    def __init__(self, endog, exog, check_rank=True, missing='none', **kwargs):
        super().__init__(endog, exog, missing=missing, **kwargs)
        if self.exog is None: raise ValueError('a discrete model needs exog')
        rank = int(np.linalg.matrix_rank(self.exog)) if check_rank else self.exog.shape[1]
        self.df_model, self.df_resid, self.nobs = float(rank - 1), float(self.exog.shape[0] - rank), self.exog.shape[0]

    def _start_params(self): return np.zeros(self.exog.shape[1])
    def score(self, params): return np.sum(self.score_obs(params), axis=0)
    def information(self, params): return -self.hessian(params)

    def _newton(self, start, maxiter, tol=1e-8, ridge=1e-10):
        """statsmodels' Newton iteration on the mean negative log-likelihood: (params, iterations, converged)"""
        nobs = float(self.exog.shape[0]); new = asfloat(start).reshape(-1); old = None; iterations = 0
        while iterations < maxiter and (old is None or bool(np.any(np.abs(new - old) > tol))):
            H = -self.hessian(new) / nobs; H = H + ridge * np.eye(H.shape[0])
            old = new; new = old - np.linalg.solve(H, -self.score(old) / nobs); iterations += 1
        return new, iterations, iterations < maxiter or not bool(np.any(np.abs(new - old) > tol))

    def _fit_params(self, start_params, method, maxiter, kwargs):
        start = self._start_params() if start_params is None else asfloat(start_params)
        if method == 'newton': return self._newton(start, maxiter, kwargs.get('tol', 1e-8), kwargs.get('ridge_factor', 1e-10))
        params, iterations, converged = self._newton(start, max(maxiter, 200), 1e-10, 1e-10)      # any other optimizer is asked for the same maximum
        return params, iterations, converged

    def fit(self, start_params=None, method='newton', maxiter=35, full_output=1, disp=1, callback=None, cov_type='nonrobust', cov_kwds=None, use_t=None, **kwargs):
        """Maximum likelihood. method 'newton' follows statsmodels' iteration exactly; other names reach the same maximum by Newton's method too.
        disp: print how the optimization ended, as statsmodels does."""
        params, iterations, converged = self._fit_params(start_params, method, maxiter, kwargs)
        llf = self.loglike(params)
        if disp:
            print('Optimization terminated successfully.' if converged else 'Warning: Maximum number of iterations has been exceeded.')
            print('         Current function value: %f' % (-llf / self.exog.shape[0])); print('         Iterations %d' % iterations)
        if not converged: warnings.warn('Maximum Likelihood optimization failed to converge. Check mle_retvals', ConvergenceWarning, stacklevel=2)
        cov = np.linalg.inv(-self.hessian(params))
        results = self._results_class(self, params, cov, cov_type=cov_type, cov_kwds=cov_kwds, use_t=use_t)
        results.mle_retvals = {'fopt': -llf / self.exog.shape[0], 'iterations': iterations, 'converged': converged, 'warnflag': int(not converged), 'score': self.score(params), 'Hessian': -self.hessian(params) / self.exog.shape[0]}
        results.mle_settings = {'optimizer': method, 'start_params': start_params, 'maxiter': maxiter}; results.converged = converged
        return results


class BinaryModel(DiscreteModel):
    """A response of zeros and ones"""
    def __init__(self, endog, exog, offset=None, check_rank=True, missing='none', **kwargs):
        super().__init__(endog, exog, check_rank=check_rank, missing=missing, **kwargs)
        if not bool(np.all((self.endog >= 0) & (self.endog <= 1))): raise ValueError('endog must be in the unit interval.')
        self._has_offset = offset is not None
        if offset is not None: self.offset = asfloat(offset).reshape(-1)

    def _linear(self, params, exog=None, offset=None):
        if offset is None and exog is None and self._has_offset: offset = self.offset
        return self._exog_for(exog) @ asfloat(params) + (0.0 if offset is None else asfloat(offset))

    def predict(self, params, exog=None, which='mean', linear=None, offset=None):
        """The probability of a one ('mean'), the linear predictor ('linear') or the variance p(1 - p) ('var')"""
        if linear is not None: which = 'linear' if linear else 'mean'
        linpred = self._linear(params, exog, offset)
        if which == 'linear': return linpred
        mu = self.cdf(linpred)
        if which == 'mean': return mu
        if which == 'var': return mu * (1 - mu)
        raise ValueError('`which` must be one of "mean", "linear", or "var"')

    def _derivative_exog(self, params, exog, method='dydx'):
        """The marginal effects of every explaining variable at every row"""
        params = asfloat(params); effects = self.pdf(exog @ params)[:, None] * params[None, :]
        if 'ex' in method: effects = effects * exog
        if 'ey' in method: effects = effects / self.predict(params, exog)[:, None]
        return effects

    def get_distribution(self, params, exog=None, offset=None): return _st.bernoulli(self.predict(params, exog=exog, offset=offset))


class Logit(BinaryModel):
    """Logistic regression"""
    _link = _links.Logit()
    def cdf(self, X): return 1 / (1 + np.exp(-asfloat(X)))
    def pdf(self, X): e = np.exp(-asfloat(X)); return e / (1 + e) ** 2
    def loglikeobs(self, params): q = 2 * self.endog - 1; return np.log(self.cdf(q * self._linear(params)))
    def loglike(self, params): return float(np.sum(self.loglikeobs(params)))
    def score_obs(self, params): return (self.endog - self.cdf(self._linear(params)))[:, None] * self.exog
    def score(self, params): return (self.endog - self.cdf(self._linear(params))) @ self.exog
    def hessian(self, params): L = self.cdf(self._linear(params)); return -(self.exog.T * (L * (1 - L))) @ self.exog


class Probit(BinaryModel):
    """Probit regression"""
    _link = _links.Probit()
    def cdf(self, X): return _st.norm.cdf(asfloat(X))
    def pdf(self, X): return np.exp(-asfloat(X) ** 2 / 2.0) / math.sqrt(2 * math.pi)
    def loglikeobs(self, params): q = 2 * self.endog - 1; return np.log(np.clip(self.cdf(q * self._linear(params)), FLOAT_EPS, 1))
    def loglike(self, params): return float(np.sum(self.loglikeobs(params)))
    def _L(self, params, clip):
        XB = self._linear(params); q = 2 * self.endog - 1; c = self.cdf(q * XB)
        return q * self.pdf(q * XB) / (np.clip(c, FLOAT_EPS, 1 - FLOAT_EPS) if clip else c), XB
    def score_obs(self, params): return self._L(params, True)[0][:, None] * self.exog
    def score(self, params): return self._L(params, True)[0] @ self.exog
    def hessian(self, params): L, XB = self._L(params, False); return (self.exog.T * (-L * (L + XB))) @ self.exog


class CountModel(DiscreteModel):
    """A response of counts. offset is added to the linear predictor; exposure is a positive quantity whose log is added."""
    def __init__(self, endog, exog, offset=None, exposure=None, missing='none', check_rank=True, **kwargs):
        super().__init__(endog, exog, check_rank=check_rank, missing=missing, **kwargs)
        n = self.endog.shape[0]
        if exposure is not None:
            self.exposure = np.log(asfloat(exposure).reshape(-1))
            if self.exposure.shape[0] != n: raise ValueError('exposure is not the same length as endog')
        if offset is not None:
            self.offset = asfloat(offset).reshape(-1)
            if self.offset.shape[0] != n: raise ValueError('offset is not the same length as endog')

    def _shift(self): return getattr(self, 'offset', 0.0) + getattr(self, 'exposure', 0.0)

    def predict(self, params, exog=None, exposure=None, offset=None, which='mean', linear=None):
        """The expected count ('mean') or the linear predictor ('linear')"""
        if linear is not None: which = 'linear' if linear else 'mean'
        if offset is None and exog is None and hasattr(self, 'offset'): offset = self.offset
        elif offset is None: offset = 0.0
        else: offset = asfloat(offset)
        if exposure is None and exog is None and hasattr(self, 'exposure'): exposure = self.exposure
        elif exposure is None: exposure = 0.0
        else: exposure = np.log(asfloat(exposure))
        x = self._exog_for(exog); linpred = x @ asfloat(params)[:x.shape[1]] + exposure + offset
        if which == 'mean': return np.exp(linpred)
        if which.startswith('lin'): return linpred
        raise ValueError('keyword which has to be "mean" and "linear"')

    def _derivative_exog(self, params, exog, method='dydx'):
        params = asfloat(params)[:exog.shape[1]]; effects = np.exp(exog @ params)[:, None] * params[None, :]
        if 'ex' in method: effects = effects * exog
        if 'ey' in method: effects = effects / np.exp(exog @ params)[:, None]
        return effects

    def _start_params_null(self): return [math.log(float(np.mean(self.endog / np.exp(self._shift()))))]


class Poisson(CountModel):
    """Poisson regression with a log link"""
    _link = _links.Log()
    def _start_params(self):
        start = 0.001 * np.ones(self.exog.shape[1])
        if self.data.const_idx is None: return np.zeros(self.exog.shape[1])
        start[self.data.const_idx] = self._start_params_null()[0]
        return start
    def loglikeobs(self, params): XB = self.exog @ asfloat(params) + self._shift(); return -np.exp(np.clip(XB, None, 700.0)) + self.endog * XB - _sp.gammaln(self.endog + 1)
    def loglike(self, params): return float(np.sum(self.loglikeobs(params)))
    def score_obs(self, params): return (self.endog - np.exp(self.exog @ asfloat(params) + self._shift()))[:, None] * self.exog
    def score(self, params): return (self.endog - np.exp(self.exog @ asfloat(params) + self._shift())) @ self.exog
    def hessian(self, params): L = np.exp(self.exog @ asfloat(params) + self._shift()); return -(self.exog.T * L) @ self.exog
    def get_distribution(self, params, exog=None, exposure=None, offset=None): return _st.poisson(self.predict(params, exog=exog, exposure=exposure, offset=offset))


class NegativeBinomial(CountModel):
    """Negative binomial regression: counts with variance mu + alpha*mu^2 ('nb2', the default), mu + alpha*mu ('nb1') or the geometric case.

    The last parameter is alpha. It is fitted by Newton's method on (coefficients, log alpha): statsmodels uses BFGS, so the two agree to about 1e-6."""
    k_extra = 1

    def __init__(self, endog, exog, loglike_method='nb2', offset=None, exposure=None, missing='none', check_rank=True, **kwargs):
        super().__init__(endog, exog, offset=offset, exposure=exposure, missing=missing, check_rank=check_rank, **kwargs)
        if loglike_method not in ('nb2', 'nb1', 'geometric'): raise ValueError('Likelihood type must "nb1", "nb2" or "geometric"')
        self.loglike_method = loglike_method; self.k_extra = 0 if loglike_method == 'geometric' else 1
        if self.k_extra: self.data.xnames = list(self.data.xnames) + ['alpha']

    def _q(self): return {'nb2': 0, 'nb1': 1, 'geometric': 0}[self.loglike_method]

    def _split(self, params):
        params = asfloat(params)
        return (params, 1.0) if self.loglike_method == 'geometric' else (params[:-1], float(params[-1]))

    def loglikeobs(self, params):
        beta, alpha = self._split(params); y = self.endog; mu = np.exp(self.exog @ beta + self._shift())
        size = 1 / alpha * mu ** self._q(); prob = size / (size + mu)
        return _sp.gammaln(size + y) - _sp.gammaln(y + 1) - _sp.gammaln(size) + size * np.log(prob) + y * np.log(1 - prob)
    def loglike(self, params): return float(np.sum(self.loglikeobs(params)))
    def score(self, params): return approx_fprime(asfloat(params), self.loglike, centered=True)
    def score_obs(self, params): return approx_fprime(asfloat(params), self.loglikeobs, centered=True)
    def hessian(self, params):
        from ..tools.numdiff import approx_hess
        return approx_hess(asfloat(params), self.loglike)

    def _fit_params(self, start_params, method, maxiter, kwargs):
        geometric = self.loglike_method == 'geometric'
        if start_params is None:
            kw = {n: getattr(self, n) for n in ('offset',) if hasattr(self, n)}
            if hasattr(self, 'exposure'): kw['exposure'] = np.exp(self.exposure)
            poisson = Poisson(self.endog, self.exog, **kw).fit(disp=0); beta = poisson._params; mu = poisson.predict(); resid = self.endog - mu
            a = float(np.sum((resid ** 2 / mu - 1) / (mu if self.loglike_method == 'nb2' else 1.0))) / poisson.df_resid          # statsmodels' first guess of alpha
            theta = beta if geometric else np.concatenate([beta, np.asarray([math.log(max(0.05, a))])])
        else:
            start = asfloat(start_params); theta = start if geometric else np.concatenate([start[:-1], np.asarray([math.log(float(start[-1]))])])
        unpack = (lambda t: t) if geometric else (lambda t: np.concatenate([t[:-1], np.exp(t[-1:])]))
        f = lambda t: self.loglike(unpack(t))       # noqa: E731
        from ..tools.numdiff import approx_hess
        value, iterations, converged = f(theta), 0, False
        for iterations in range(1, 301):
            g = approx_fprime(theta, f, centered=True); w, v = np.linalg.eigh(-approx_hess(theta, f))
            w = np.maximum(np.abs(w), 1e-8 * max(1.0, float(np.max(np.abs(w)))))            # a Newton step on a surface made concave: always uphill
            step = v @ ((v.T @ g) / w); size = 1.0
            while size > 1e-12:
                trial_value = f(theta + size * step)
                if trial_value == trial_value and trial_value >= value: break
                size /= 2
            if size <= 1e-12: converged = True; break
            moved = float(np.max(np.abs(size * step))); theta = theta + size * step; gain = trial_value - value; value = trial_value
            if moved < 1e-9 or (gain < 1e-13 and float(np.max(np.abs(g))) < 1e-6): converged = True; break
        return unpack(theta), iterations, converged

    def _derivative_exog(self, params, exog, method='dydx'): return super()._derivative_exog(self._split(params)[0], exog, method)


class MultinomialModel(DiscreteModel):
    """A response with several unordered categories"""
    def __init__(self, endog, exog, check_rank=True, missing='none', **kwargs):
        if hasattr(endog, 'to_numpy'): endog = endog.to_numpy()
        labels = np.asarray(endog).reshape(-1).tolist(); self._categories = sorted(set(labels)); codes = {c: i for i, c in enumerate(self._categories)}
        super().__init__(np.asarray([float(codes[v]) for v in labels]), exog, check_rank=check_rank, missing=missing, **kwargs)
        self.J, self.K = len(self._categories), self.exog.shape[1]
        self.wendog = (self.endog[:, None] == np.arange(self.J)[None, :]).astype('float64')
        self.df_model = self.df_model * (self.J - 1); self.df_resid = self.exog.shape[0] - self.df_model - (self.J - 1)
        self._ynames_map = {i: str(c) for i, c in enumerate(self._categories)}

    def _matrix(self, params):
        params = asfloat(params)
        return params if params.ndim == 2 else params.reshape(self.J - 1, self.K).T            # flat parameters are stored one category after the other

    def predict(self, params, exog=None, which='mean', linear=None):
        """The probability of every category ('mean'), or the linear predictors of all but the first ('linear')"""
        if linear is not None: which = 'linear' if linear else 'mean'
        lin = self._exog_for(exog) @ self._matrix(params)
        return lin if which == 'linear' else self.cdf(lin)

    def _derivative_exog(self, params, exog, method='dydx'):
        B = self._matrix(params); p = self.cdf(exog @ B); full = np.column_stack([np.zeros(self.K), B])           # K by J, the first category is the base
        avg = p @ full.T                                                                                           # n by K: the probability-weighted coefficients
        effects = p[:, :, None] * (full.T[None, :, :] - avg[:, None, :])                                           # n by J by K
        if 'ex' in method: effects = effects * exog[:, None, :]
        if 'ey' in method: effects = effects / p[:, :, None]
        return effects


class MNLogit(MultinomialModel):
    """Multinomial logit: the first category is the base; params has one column per other category"""
    def cdf(self, X):
        e = np.column_stack([np.ones(X.shape[0]), np.exp(X)]); return e / np.sum(e, axis=1, keepdims=True)
    def pdf(self, X): raise NotImplementedError('the multinomial logit has no single density: use cdf')
    def loglikeobs(self, params): return np.sum(self.wendog * np.log(self.cdf(self.exog @ self._matrix(params))), axis=1)
    def loglike(self, params): return float(np.sum(self.loglikeobs(params)))
    def score_obs(self, params):
        first = self.wendog[:, 1:] - self.cdf(self.exog @ self._matrix(params))[:, 1:]
        return (first[:, :, None] * self.exog[:, None, :]).reshape(self.exog.shape[0], -1)
    def score(self, params): return ((self.wendog[:, 1:] - self.cdf(self.exog @ self._matrix(params))[:, 1:]).T @ self.exog).reshape(-1)
    def hessian(self, params):
        X, J, K = self.exog, self.J, self.K; pr = self.cdf(X @ self._matrix(params)); H = np.zeros(((J - 1) * K, (J - 1) * K))
        for i in range(J - 1):
            for j in range(J - 1):
                w = pr[:, i + 1] * ((1 - pr[:, j + 1]) if i == j else -pr[:, j + 1])
                H[i * K:(i + 1) * K, j * K:(j + 1) * K] = -(X.T * w) @ X
        return H
    def _start_params(self): return np.zeros(self.K * (self.J - 1))


class DiscreteResults(LikelihoodModelResults):
    """The results of a discrete model"""

    def __init__(self, model, params, cov, cov_type='nonrobust', cov_kwds=None, use_t=None):
        super().__init__(model, params, normalized_cov_params=cov, scale=1.0)
        self.method, self.df_model, self.df_resid, self.nobs = 'MLE', model.df_model, model.df_resid, model.exog.shape[0]
        self.params = self._wrap(params); self.cov_params_default = None; self.k_constant = model.k_constant
        if use_t is not None: self.use_t = use_t
        if cov_type == 'nonrobust':
            self.cov_type = 'nonrobust'; self.cov_kwds = {'description': 'Standard Errors assume that the covariance matrix of the errors is correctly specified.'}
        else: robust_covariance(self, cov_type, use_t=use_t, **(cov_kwds or {}))

    @property
    def llf(self): return self.model.loglike(self._params)
    @property
    def fittedvalues(self): return self.model.exog @ self._params[:self.model.exog.shape[1]]

    def _null_model(self):
        kw = {n: getattr(self.model, n) for n in ('offset',) if hasattr(self.model, n)}
        if hasattr(self.model, 'exposure'): kw['exposure'] = np.exp(self.model.exposure)
        if isinstance(self.model, NegativeBinomial): kw['loglike_method'] = self.model.loglike_method
        return type(self.model)(self.model.endog, np.ones((self.nobs, 1)), **kw)

    @property
    def llnull(self):
        """The log-likelihood of the model with a constant only"""
        if 'llnull' not in self._cache:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore'); self._cache['llnull'] = self._null_model().fit(disp=0, maxiter=200, tol=1e-12).llf
        return self._cache['llnull']

    @property
    def prsquared(self): return 1 - self.llf / self.llnull
    @property
    def llr(self): return -2 * (self.llnull - self.llf)
    @property
    def llr_pvalue(self): return float(_st.chi2.sf(self.llr, self.df_model))
    @property
    def aic(self): return -2 * (self.llf - (self.df_model + 1 + getattr(self.model, 'k_extra', 0)))
    @property
    def bic(self): return -2 * self.llf + math.log(self.nobs) * (self.df_model + 1 + getattr(self.model, 'k_extra', 0))

    def info_criteria(self, crit, dk_params=0):
        from ..tools import eval_measures as em
        if crit.lower() not in ('aic', 'bic', 'aicc', 'hqic'): raise ValueError('Name of information criterion not recognized.')
        return getattr(em, crit.lower())(self.llf, self.nobs, self.df_model + 1 + getattr(self.model, 'k_extra', 0) + dk_params)

    def predict(self, exog=None, transform=True, **kwargs): return self.model.predict(self._params, exog, **kwargs)

    def get_margeff(self, at='overall', method='dydx', atexog=None, dummy=False, count=False):
        """Marginal effects. at: 'overall' (the average effect), 'mean', 'median' or 'zero' (the effect at those values of exog).
        method: 'dydx', 'eyex', 'dyex', 'eydx'."""
        return DiscreteMargins(self, (at, method, atexog, dummy, count))

    def get_prediction(self, exog=None, transform=True, which='mean', row_labels=None, **kwargs):
        """Predictions with standard errors by the delta method"""
        from ..genmod.generalized_linear_model import PredictionResultsMean
        model = self.model; x = model._exog_for(exog); k = x.shape[1]; linear = model.predict(self._params, exog, which='linear', **kwargs)
        var_linear = np.sum((x @ self._cov()[:k, :k]) * x, axis=1); link = model._link
        if which == 'linear': return PredictionResultsMean(linear, var_linear, self.df_resid, 't' if self.use_t else 'norm', None, None, row_labels)
        return PredictionResultsMean(link.inverse(linear), link.inverse_deriv(linear) ** 2 * var_linear, self.df_resid, 't' if self.use_t else 'norm', (linear, var_linear), link, row_labels)

    def get_robustcov_results(self, cov_type='HC1', use_t=None, **kwds):
        res = type(self)(self.model, self._params, self.normalized_cov_params); res.mle_retvals = getattr(self, 'mle_retvals', {}); res.converged = getattr(self, 'converged', True)
        return robust_covariance(res, cov_type, use_t=use_t, **kwds)

    def _summary_left(self): return []

    def summary(self, yname=None, xname=None, title=None, alpha=0.05, yname_list=None):
        names = list(xname or self.model.exog_names); ci = self.conf_int(alpha); ci = (ci.to_numpy() if hasattr(ci, 'to_numpy') else ci).tolist()
        left = [('Dep. Variable:', str(yname or self.model.endog_names)), ('Model:', type(self.model).__name__), ('Method:', 'MLE'), ('converged:', str(getattr(self, 'converged', True))), ('Covariance Type:', self.cov_type)]
        right = [('No. Observations:', '%d' % self.nobs), ('Df Residuals:', '%d' % self.df_resid), ('Df Model:', '%d' % self.df_model), ('Pseudo R-squ.:', '%#6.4g' % self.prsquared), ('Log-Likelihood:', '%#8.5g' % self.llf),
                 ('LL-Null:', '%#8.5g' % self.llnull), ('LLR p-value:', '%#6.4g' % self.llr_pvalue)]
        bse = np.sqrt(np.diag(self._cov())); params = self._params.reshape(-1)
        pv = np.asarray(self.pvalues.to_numpy() if hasattr(self.pvalues, 'to_numpy') else self.pvalues).reshape(-1).tolist()
        return Summary(summary_table(title or type(self.model).__name__ + ' Regression Results', left, right, names, params.tolist(), bse.tolist(), (params / bse).tolist(), pv, ci, 't' if self.use_t else 'z', alpha))


class BinaryResults(DiscreteResults):
    def pred_table(self, threshold=0.5):
        """Rows are the actual zeros and ones, columns what is predicted with this threshold"""
        actual = self.model.endog; pred = (self.predict() > threshold).astype('float64'); out = np.zeros((2, 2))
        for a in (0, 1):
            for p in (0, 1): out[a, p] = float(np.sum((actual == a) & (pred == p)))
        return out
    @property
    def resid_dev(self): y, p = self.model.endog, self.predict(); return -(1 - y) * np.sqrt(2 * np.abs(np.log(1 - p))) + y * np.sqrt(2 * np.abs(np.log(p)))
    @property
    def resid_pearson(self): y, p = self.model.endog, self.predict(); return (y - p) / np.sqrt(p * (1 - p))
    @property
    def resid_response(self): return self.model.endog - self.predict()


class LogitResults(BinaryResults):
    @property
    def resid_generalized(self): return self.model.endog - self.predict()


class ProbitResults(BinaryResults):
    @property
    def resid_generalized(self):
        model = self.model; XB = self.predict(which='linear'); pdf, cdf = model.pdf(XB), model.cdf(XB)
        return model.endog * pdf / cdf - (1 - model.endog) * pdf / (1 - cdf)


class CountResults(DiscreteResults):
    @property
    def resid(self): return self.model.endog - self.predict()
    resid_response = resid


class PoissonResults(CountResults):
    @property
    def resid_pearson(self): p = self.predict(); return (self.model.endog - p) / np.sqrt(p)


class NegativeBinomialResults(CountResults):
    @property
    def lnalpha(self): return math.log(float(self._params[-1]))
    @property
    def lnalpha_std_err(self): return float(np.sqrt(np.diag(self._cov()))[-1]) / float(self._params[-1])
    @property
    def aic(self): return -2 * (self.llf - (self.df_model + self.k_constant + self.model.k_extra))
    @property
    def bic(self): return -2 * self.llf + math.log(self.nobs) * (self.df_model + self.k_constant + self.model.k_extra)


class MultinomialResults(DiscreteResults):
    def __init__(self, model, params, cov, cov_type='nonrobust', cov_kwds=None, use_t=None):
        super().__init__(model, params, cov, cov_type=cov_type, cov_kwds=cov_kwds, use_t=use_t)
        self.J, self.K = model.J, model.K; self._flat = asfloat(params).reshape(-1); self.params = model._matrix(self._flat)

    @property
    def _params(self): return self._flat
    def _shape(self, flat): return flat.reshape(self.J - 1, self.K).T
    @property
    def bse(self): return self._shape(np.sqrt(np.diag(self._cov())))
    @property
    def tvalues(self): return self.params / self.bse
    @property
    def pvalues(self): return _st.norm.sf(np.abs(self.tvalues)) * 2
    @property
    def fittedvalues(self): return self.model.exog @ self.params
    @property
    def llnull(self):
        counts = np.sum(self.model.wendog, axis=0); n = float(np.sum(counts))
        return float(np.sum(np.where(counts > 0, counts * np.log(np.where(counts > 0, counts, 1.0) / n), 0.0)))
    @property
    def aic(self): return -2 * (self.llf - (self.df_model + self.J - 1))
    @property
    def bic(self): return -2 * self.llf + math.log(self.nobs) * (self.df_model + self.J - 1)
    def conf_int(self, alpha=0.05, cols=None):
        """One block per category after the first: rows are the coefficients, columns lower and upper"""
        q = float(_st.norm.ppf(1 - alpha / 2)); bse = np.sqrt(np.diag(self._cov())); flat = np.column_stack([self._flat - q * bse, self._flat + q * bse])
        return flat.reshape(self.J - 1, self.K, 2)
    def pred_table(self):
        """Rows are the actual categories, columns the most probable predicted ones"""
        pred = np.argmax(self.predict(), axis=1); actual = self.model.endog.astype('int64'); out = np.zeros((self.J, self.J))
        np.add.at(out, (actual, pred), 1.0)
        return out
    @property
    def resid_misclassified(self): return (self.model.endog != np.argmax(self.predict(), axis=1)).astype('float64')
    def summary(self, yname=None, xname=None, title=None, alpha=0.05, yname_list=None):
        lines = []; bse, z, p, ci = self.bse, self.tvalues, self.pvalues, self.conf_int(alpha)
        for j in range(self.J - 1):
            names = ['%s (y=%s)' % (n, self.model._ynames_map[j + 1]) for n in self.model.exog_names]
            lines.append(summary_table('MNLogit Regression Results' if j == 0 else 'y=%s' % self.model._ynames_map[j + 1], [('No. Observations:', '%d' % self.nobs), ('Log-Likelihood:', '%#8.5g' % self.llf)] if j == 0 else [],
                                       [('Pseudo R-squ.:', '%#6.4g' % self.prsquared), ('LL-Null:', '%#8.5g' % self.llnull)] if j == 0 else [], names, self.params[:, j].tolist(), bse[:, j].tolist(), z[:, j].tolist(), p[:, j].tolist(), ci[j].tolist(), 'z', alpha))
        return Summary('\n'.join(lines))


class DiscreteMargins:
    """Marginal effects with standard errors by the delta method: margeff, margeff_se, tvalues, pvalues, conf_int()"""

    def __init__(self, results, args):
        at, method, atexog, dummy, count = args
        if dummy or count: raise NotImplementedError('dummy=True and count=True are not in vectorphile.statsmodels: the effects are derivatives for every variable')
        if at not in ('overall', 'mean', 'median', 'zero'): raise ValueError("at must be 'overall', 'mean', 'median' or 'zero'")
        if method not in ('dydx', 'eyex', 'dyex', 'eydx'): raise ValueError("method must be 'dydx', 'eyex', 'dyex' or 'eydx'")
        model = results.model; exog = model.exog.copy(); k = exog.shape[1]; const = model.data.const_idx
        keep = [i for i in range(k) if i != const] if model.k_constant and const is not None else list(range(k))
        if at == 'mean': row = np.mean(exog, axis=0)
        elif at == 'median': row = np.median(exog, axis=0)
        elif at == 'zero': row = np.zeros(k)
        else: row = None
        if row is not None:
            if const is not None: row[const] = 1.0
            if atexog:
                for key, value in atexog.items(): row[key] = value
            exog = row[None, :]
        elif atexog:
            for key, value in atexog.items(): exog[:, key] = value
        params = results._params
        effect = lambda p: np.mean(model._derivative_exog(p, exog, method), axis=0)       # noqa: E731
        full = effect(params); multi = full.ndim == 2                                      # MNLogit: J by K
        jac = approx_fprime(params, lambda p: effect(p).reshape(-1), centered=True); cov = jac @ results._cov() @ jac.T; se = np.sqrt(np.diag(cov))
        if multi:
            J = full.shape[0]; self.margeff = full[:, keep].T; self.margeff_se = se.reshape(J, k)[:, keep].T
            idx = [j * k + i for j in range(J) for i in keep]; self.margeff_cov = cov[idx][:, idx]
        else:
            self.margeff, self.margeff_se, self.margeff_cov = full[keep], se[keep], cov[keep][:, keep]
        self.results, self.margeff_options = results, {'at': at, 'method': method}
        self._names = [model.exog_names[i] for i in keep]

    @property
    def tvalues(self): return self.margeff / self.margeff_se
    @property
    def pvalues(self): return _st.norm.sf(np.abs(self.tvalues)) * 2

    def conf_int(self, alpha=0.05):
        q = float(_st.norm.ppf(1 - alpha / 2)); lower, upper = self.margeff - q * self.margeff_se, self.margeff + q * self.margeff_se
        return np.column_stack([lower, upper]) if self.margeff.ndim == 1 else np.stack([lower, upper], axis=-1)

    def summary_frame(self, alpha=0.05):
        """A table: dy/dx, Std. Err., z, Pr(>|z|), Conf. Int. Low, Cont. Int. Hi."""
        import vectorphile.pandas as pd
        if self.margeff.ndim != 1: raise ValueError('summary_frame is for models with one equation')
        ci = self.conf_int(alpha)
        return pd.DataFrame({'dy/dx': self.margeff, 'Std. Err.': self.margeff_se, 'z': self.tvalues, 'Pr(>|z|)': self.pvalues, 'Conf. Int. Low': ci[:, 0], 'Cont. Int. Hi.': ci[:, 1]}, index=list(self._names))

    def summary(self, alpha=0.05):
        if self.margeff.ndim != 1: return Summary('marginal effects, one column per category:\n%s' % (self.margeff,))
        ci = self.conf_int(alpha).tolist()
        head = '%-12s %10s %10s %10s %10s %10s %10s' % ('', 'dy/dx', 'std err', 'z', 'P>|z|', '[%g' % (alpha / 2), '%g]' % (1 - alpha / 2))
        rows = ['%-12s %10.4f %10.3f %10.3f %10.3f %10.3f %10.3f' % (n[:12], m, s, t, p, c[0], c[1]) for n, m, s, t, p, c in zip(self._names, self.margeff.tolist(), self.margeff_se.tolist(), self.tvalues.tolist(), self.pvalues.tolist(), ci)]
        title = '%s Marginal Effects' % type(self.results.model).__name__
        return Summary('\n'.join([title.center(len(head)), '=' * len(head), 'Method: %s    At: %s' % (self.margeff_options['method'], self.margeff_options['at']), '=' * len(head), head, '-' * len(head)] + rows + ['=' * len(head)]))


Logit._results_class = LogitResults
Probit._results_class = ProbitResults
Poisson._results_class = PoissonResults
NegativeBinomial._results_class = NegativeBinomialResults
MNLogit._results_class = MultinomialResults
