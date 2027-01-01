"""Generalized linear models fitted by iteratively reweighted least squares (statsmodels.genmod.generalized_linear_model)"""
import math
import warnings

import vectorphile.numpy as np
from vectorphile.scipy import stats as _st

from ..base.model import LikelihoodModelResults, Model, Summary, robust_covariance, summary_table
from ..regression.linear_model import WLS
from ..tools.sm_exceptions import DomainWarning, PerfectSeparationWarning
from ..tools.tools import asfloat
from . import families

__all__ = ['GLM', 'GLMResults', 'PredictionResultsMean']


def _vector(x, name, n):
    if x is None: return None
    a = asfloat(x).reshape(-1) if np.asarray(asfloat(x)).ndim <= 1 else asfloat(x)
    if a.ndim > 1: raise ValueError('%s has too many dimensions' % name)
    if a.shape[0] != n: raise ValueError('%s is not the same length as endog' % name)
    return a


class GLM(Model):
    """A generalized linear model.

    family: families.Gaussian() (default), Binomial, Poisson, Gamma, InverseGaussian, NegativeBinomial, Tweedie, each with a link.
    offset is added to the linear predictor; exposure is a positive quantity whose log is added (log link only).
    freq_weights count repeated observations; var_weights are inverse variances. For Binomial, endog is zeros and ones,
    shares, or two columns: successes and failures."""
    _keep_2d = True

    def __init__(self, endog, exog, family=None, offset=None, exposure=None, freq_weights=None, var_weights=None, missing='none', **kwargs):
        if family is not None and not isinstance(family.link, tuple(family.safe_links)) and family.safe_links:
            warnings.warn('The %s link function does not respect the domain of the %s family.' % (type(family.link).__name__, type(family).__name__), DomainWarning, stacklevel=2)
        n_trials = kwargs.pop('n_trials', None)
        if kwargs: raise ValueError('unknown keyword arguments: %s' % sorted(kwargs))
        super().__init__(endog, exog, missing=missing)
        if self.endog.ndim == 2 and self.endog.shape[1] == 1: self.endog = self.endog[:, 0]
        n = self.endog.shape[0]; self.family = families.Gaussian() if family is None else family
        self.offset = _vector(offset, 'offset', n); self.exposure = None
        if exposure is not None:
            if not isinstance(self.family.link, families.links.Log): raise ValueError('exposure can only be used with the log link function')
            self.exposure = np.log(_vector(exposure, 'exposure', n))
        self._has_freq_weights, self._has_var_weights = freq_weights is not None, var_weights is not None
        self.freq_weights = np.ones(n) if freq_weights is None else _vector(freq_weights, 'freq weights', n)
        self.var_weights = np.ones(n) if var_weights is None else _vector(var_weights, 'var weights', n)
        self.iweights = self.freq_weights * self.var_weights
        self._has_offset, self._has_exposure, self.nobs = offset is not None, exposure is not None, n
        self.n_trials = np.ones(n)
        if isinstance(self.family, families.Binomial): self.endog, self.n_trials = self.family.initialize(self.endog, self.freq_weights)
        elif self.endog.ndim != 1: raise ValueError('endog must be one column for the %s family' % type(self.family).__name__)
        if n_trials is not None: self.n_trials = asfloat(n_trials)
        self._offset_exposure = (self.offset if self._has_offset else 0.0) + (self.exposure if self._has_exposure else 0.0)
        self.scaletype = None; self._init = dict(offset=offset, exposure=exposure, freq_weights=freq_weights, var_weights=var_weights)
        self.df_model = int(np.linalg.matrix_rank(self.exog)) - 1
        self.wnobs = float(np.sum(self.freq_weights)) if self._has_freq_weights else self.exog.shape[0]
        self.df_resid = self.wnobs - self.df_model - 1

    def estimate_scale(self, mu):
        """The scale (dispersion): 1 for Binomial, Poisson and NegativeBinomial, else Pearson's chi-square over the residual degrees of freedom"""
        if not self.scaletype:
            if isinstance(self.family, (families.Binomial, families.Poisson, families.NegativeBinomial)): return 1.0
            return self._estimate_x2_scale(mu)
        if isinstance(self.scaletype, float): return float(self.scaletype)
        if self.scaletype == 'x2': return self._estimate_x2_scale(mu)
        if self.scaletype == 'dev': return self.family.deviance(self.endog, mu, self.var_weights, self.freq_weights, 1.0) / self.df_resid
        raise ValueError('Scale %r with type %s not understood' % (self.scaletype, type(self.scaletype)))

    def _estimate_x2_scale(self, mu): return float(np.sum((self.endog - mu) ** 2 * self.iweights / self.family.variance(mu))) / self.df_resid

    def predict(self, params, exog=None, exposure=None, offset=None, which='mean', linear=None):
        """The mean (which='mean'), the linear predictor ('linear') or the variance function at the mean ('var_unscaled')"""
        if linear is not None: which = 'linear' if linear else 'mean'
        if offset is None and exog is None and self._has_offset: offset = self.offset
        elif offset is None: offset = 0.0
        else: offset = asfloat(offset)
        if exposure is not None and not isinstance(self.family.link, families.links.Log): raise ValueError('exposure can only be used with the log link function')
        if exposure is None and exog is None and self._has_exposure: exposure = self.exposure
        elif exposure is None: exposure = 0.0
        else: exposure = np.log(asfloat(exposure))
        if which not in ('mean', 'linear', 'var_unscaled'): raise ValueError("which must be 'mean', 'linear' or 'var_unscaled'")
        linpred = self._exog_for(exog) @ asfloat(params) + offset + exposure
        if which == 'linear': return linpred
        mean = self.family.fitted(linpred)
        return mean if which == 'mean' else self.family.variance(mean)

    def loglike(self, params, scale=None):
        mu = self.family.link.inverse(self.exog @ asfloat(params) + self._offset_exposure)
        return self.family.loglike(self.endog, mu, self.var_weights, self.freq_weights, self.estimate_scale(mu) if scale is None else scale)

    def loglike_mu(self, mu, scale=1.0): return self.family.loglike(self.endog, mu, self.var_weights, self.freq_weights, scale)

    def score_factor(self, params, scale=None):
        mu = self.predict(params); scale = self.estimate_scale(mu) if scale is None else scale
        factor = (self.endog - mu) / self.family.link.deriv(mu) / self.family.variance(mu) * self.iweights * self.n_trials
        return factor if scale == 1 else factor / scale

    def score_obs(self, params, scale=None): return self.score_factor(params, scale=scale)[:, None] * self.exog
    def score(self, params, scale=None): return self.score_factor(params, scale=scale) @ self.exog

    def hessian_factor(self, params, scale=None, observed=True):
        mu = self.predict(params); scale = self.estimate_scale(mu) if scale is None else scale; link, variance = self.family.link, self.family.variance
        eim = 1 / (link.deriv(mu) ** 2 * variance(mu)) * self.iweights * self.n_trials
        if not observed: return eim if scale == 1 else eim / scale
        tmp = (variance(mu) * link.deriv2(mu) + variance.deriv(mu) * link.deriv(mu)) * self.score_factor(params, scale=1.0) / (self.iweights * self.n_trials)
        oim = eim * (1 + tmp)
        return oim if scale == 1 else oim / scale

    def hessian(self, params, scale=None, observed=None):
        factor = self.hessian_factor(params, scale=scale, observed=True if observed is None else observed)
        return -(self.exog.T * factor) @ self.exog

    def information(self, params, scale=None): return self.hessian(params, scale=scale, observed=False)

    def fit(self, start_params=None, maxiter=100, method='IRLS', tol=1e-8, scale=None, cov_type='nonrobust', cov_kwds=None, use_t=None, full_output=True, disp=False, max_start_irls=3, **kwargs):
        """Fits the model. scale: None (see estimate_scale), 'x2', 'dev' or a number.

        method 'IRLS' uses the expected information for the standard errors; any other name ('newton', 'bfgs', ...) maximises the same likelihood
        and uses the observed information, as statsmodels does (cov_type='eim' keeps the expected one)."""
        if isinstance(scale, str):
            if scale.lower() not in ('x2', 'dev'): raise ValueError("scale must be 'x2', 'dev' or a number")
            scale = scale.lower()
        elif scale is not None: scale = float(scale)
        self.scaletype = scale
        if method.lower() == 'irls':
            return self._fit_irls(start_params, maxiter, tol, 'nonrobust' if cov_type.lower() == 'eim' else cov_type, cov_kwds, use_t, **kwargs)
        saved = self.scaletype; self.scaletype = 1.0
        first = self._fit_irls(start_params, max(maxiter, 100), min(tol, 1e-10), 'nonrobust', None, None)
        self.scaletype = saved; params = first._params; mu = self.predict(params); scale_value = self.estimate_scale(mu); self.scale = scale_value
        observed = cov_type.lower() != 'eim'; cov_p = np.linalg.inv(-self.hessian(params, observed=observed)) / scale_value
        self.mu = mu
        results = GLMResults(self, params, cov_p, scale_value, cov_type='nonrobust' if not observed else cov_type, cov_kwds=cov_kwds, use_t=use_t)
        results.method, results.fit_history, results.converged = method, {'iteration': first.fit_history['iteration']}, first.converged
        return results

    def _fit_irls(self, start_params=None, maxiter=100, tol=1e-8, cov_type='nonrobust', cov_kwds=None, use_t=None, **kwargs):
        atol = kwargs.get('atol'); atol = tol if atol is None else atol; rtol = kwargs.get('rtol', 0.0); criterion_name = kwargs.get('tol_criterion', 'deviance')
        endog, x, family = self.endog, self.exog, self.family
        if start_params is None:
            start_params = np.zeros(x.shape[1]); mu = family.starting_mu(endog); lin_pred = family.predict(mu)
        else:
            start_params = asfloat(start_params); lin_pred = x @ start_params + self._offset_exposure; mu = family.fitted(lin_pred)
        self.scale = self.estimate_scale(mu); dev = family.deviance(endog, mu, self.var_weights, self.freq_weights, self.scale)
        if dev != dev: raise ValueError('The first guess on the deviance function returned a nan.  This could be a boundary  problem and should be reported.')
        history = dict(params=[float('inf'), start_params], deviance=[float('inf'), dev]); converged, iteration, params, wlsendog = False, 0, start_params, None
        for iteration in range(maxiter):
            self.weights = self.iweights * self.n_trials * family.weights(mu)
            wlsendog = lin_pred + family.link.deriv(mu) * (endog - mu) - self._offset_exposure
            root = np.sqrt(self.weights); params = np.linalg.lstsq(root[:, None] * x, root * wlsendog, rcond=-1)[0]
            lin_pred = x @ params + self._offset_exposure; mu = family.fitted(lin_pred)
            history['params'].append(params); history['deviance'].append(family.deviance(endog, mu, self.var_weights, self.freq_weights, self.scale))
            self.scale = self.estimate_scale(mu)
            if bool(np.allclose(mu - endog, 0)): warnings.warn('Perfect separation or prediction detected, parameter may not be identified', PerfectSeparationWarning, stacklevel=2)
            crit = history[criterion_name]; a, b = crit[iteration + 1], crit[iteration + 2]
            converged = bool(np.allclose(a, b, atol=atol, rtol=rtol))
            if converged: break
        self.mu = mu; normalized = None
        if maxiter > 0:
            wls = WLS(wlsendog, x, self.weights).fit(); params, normalized = wls._params, wls.normalized_cov_params
        results = GLMResults(self, params, normalized, self.scale, cov_type=cov_type, cov_kwds=cov_kwds, use_t=use_t)
        results.method = 'IRLS'; history['iteration'] = iteration + 1 if maxiter > 0 else 0; results.fit_history = history; results.converged = converged
        return results

    def get_distribution(self, params, scale=None, exog=None, exposure=None, offset=None, var_weights=1.0, n_trials=1.0):
        if isinstance(self.family, (families.Binomial, families.Poisson, families.NegativeBinomial)): scale = 1.0
        mu = self.predict(params, exog, exposure, offset, which='mean')
        if isinstance(self.family, families.Binomial): return self.family.get_distribution(mu, scale, var_weights=var_weights, n_trials=n_trials)
        return self.family.get_distribution(mu, scale, var_weights=var_weights)


class GLMResults(LikelihoodModelResults):
    """The results of a GLM fit"""

    def __init__(self, model, params, normalized_cov_params, scale, cov_type='nonrobust', cov_kwds=None, use_t=None):
        super().__init__(model, params, normalized_cov_params=normalized_cov_params, scale=scale)
        self.family, self._endog, self.nobs = model.family, model.endog, model.endog.shape[0]
        self._freq_weights, self._var_weights, self._iweights = model.freq_weights, model.var_weights, model.iweights
        self._n_trials = model.n_trials if isinstance(self.family, families.Binomial) else 1
        self.df_resid, self.df_model = model.df_resid, model.df_model
        self.params = self._wrap(params); self.cov_params_default = None; self.use_t = False if use_t is None else use_t
        if cov_type == 'nonrobust':
            self.cov_type = 'nonrobust'; self.cov_kwds = {'description': 'Standard Errors assume that the covariance matrix of the errors is correctly specified.'}
        else: robust_covariance(self, cov_type, use_t=use_t, **(cov_kwds or {}))

    def _rows(self, values):
        data = self.model.data
        if not data.pandas or data.row_labels is None or len(data.row_labels) != values.shape[0]: return values
        import vectorphile.pandas as pd
        return pd.Series(values, index=list(data.row_labels))

    @property
    def mu(self): return self.model.predict(self._params)
    @property
    def fittedvalues(self): return self._rows(self.mu)
    @property
    def resid_response(self): return self._rows(self._n_trials * (self._endog - self.mu))
    @property
    def resid_pearson(self): return self._rows(np.sqrt(self._n_trials) * (self._endog - self.mu) * np.sqrt(self._var_weights) / np.sqrt(self.family.variance(self.mu)))
    @property
    def resid_working(self): return self._rows(self._n_trials * (self._endog - self.mu) * self.family.link.deriv(self.mu) * self._n_trials)
    @property
    def resid_deviance(self): return self._rows(self.family.resid_dev(self._endog, self.mu, var_weights=self._var_weights, scale=1.0))
    @property
    def resid_anscombe_scaled(self): return self._rows(self.family.resid_anscombe(self._endog, self.mu, var_weights=self._var_weights, scale=self.scale))
    resid_anscombe = resid_anscombe_scaled
    @property
    def resid_anscombe_unscaled(self): return self._rows(self.family.resid_anscombe(self._endog, self.mu, var_weights=self._var_weights, scale=1.0))

    @property
    def pearson_chi2(self): return float(np.sum((self._endog - self.mu) ** 2 / self.family.variance(self.mu) * self._iweights * self._n_trials))
    @property
    def deviance(self): return self.family.deviance(self._endog, self.mu, self._var_weights, self._freq_weights)

    @property
    def null(self):
        """The fitted means of the model with a constant only"""
        model, endog = self.model, self._endog; ones = np.ones((endog.shape[0], 1))
        if model._has_offset or model._has_exposure:
            init = {k: v for k, v in model._init.items() if v is not None}
            y = endog if not isinstance(self.family, families.Binomial) or np.asarray(model.n_trials).ndim == 0 or bool(np.all(model.n_trials == 1)) else np.column_stack([endog * model.n_trials, (1 - endog) * model.n_trials])
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                return GLM(y, ones, family=self.family, **init).fit(start_params=np.atleast_1d(np.asarray(self.family.link(float(np.mean(endog)))))).mu
        weights = self._iweights * self._n_trials
        return np.full(endog.shape, float(np.sum(weights * endog)) / float(np.sum(weights)))

    @property
    def null_deviance(self): return self.family.deviance(self._endog, self.null, self._var_weights, self._freq_weights)
    @property
    def llnull(self): return self.family.loglike(self._endog, self.null, var_weights=self._var_weights, freq_weights=self._freq_weights, scale=self.scale)

    def llf_scaled(self, scale=None):
        if scale is None:
            if isinstance(self.family, families.Gaussian) and isinstance(self.family.link, families.links.Power) and self.family.link.power == 1.0:
                scale = float(np.sum((self._endog - self.mu) ** 2 * self._iweights)) / self.model.wnobs
            else: scale = self.scale
        return self.family.loglike(self._endog, self.mu, var_weights=self._var_weights, freq_weights=self._freq_weights, scale=scale)

    @property
    def llf(self): return self.llf_scaled()

    def info_criteria(self, crit, scale=None, dk_params=0):
        crit = crit.lower(); k = self.df_model + 1 + dk_params
        if crit == 'aic': return -2 * self.llf + 2 * k
        if crit == 'bic': return -2 * self.llf + k * math.log(self.df_model + self.df_resid + 1)
        if crit == 'qaic':
            if scale is None: raise ValueError('scale must be provided for QAIC')
            return -2 * self.llf_scaled(scale=1) / scale + 2 * k
        raise ValueError('Name of information criterion not recognized.')

    @property
    def aic(self): return self.info_criteria('aic')
    @property
    def bic_llf(self): return self.info_criteria('bic')
    bic = bic_llf
    @property
    def bic_deviance(self): return self.deviance - (self.model.wnobs - self.df_model - 1) * math.log(self.model.wnobs)

    def pseudo_rsquared(self, kind='cs'):
        """'cs' (Cox-Snell) or 'mcf' (McFadden)"""
        kind = kind.lower()
        if kind.startswith('mcf'): return 1 - self.llf / self.llnull
        if kind.startswith('cox') or kind in ('cs', 'lr'): return 1 - math.exp((self.llnull - self.llf) * (2 / self.nobs))
        raise ValueError('only McFadden and Cox-Snell are available')

    def predict(self, exog=None, exposure=None, offset=None, transform=True, which='mean', linear=None):
        return self.model.predict(self._params, exog, exposure=exposure, offset=offset, which=which, linear=linear)

    def get_prediction(self, exog=None, exposure=None, offset=None, transform=True, which=None, average=False, agg_weights=None, row_labels=None):
        """The predicted means with standard errors by the delta method; the interval is made for the linear predictor and carried through the link"""
        x = self.model._exog_for(exog); linear = self.model.predict(self._params, exog, exposure=exposure, offset=offset, which='linear')
        cov = self._cov(); var_linear = np.sum((x @ cov) * x, axis=1); link = self.model.family.link
        if which == 'linear': return PredictionResultsMean(linear, var_linear, self.df_resid, 't' if self.use_t else 'norm', None, None, row_labels)
        mean = self.model.family.fitted(linear)
        return PredictionResultsMean(mean, link.inverse_deriv(linear) ** 2 * var_linear, self.df_resid, 't' if self.use_t else 'norm', (linear, var_linear), link, row_labels)

    def get_hat_matrix_diag(self, observed=True):
        """The leverage of each observation"""
        weights = self.model.hessian_factor(self._params, observed=observed); x = np.sqrt(weights)[:, None] * self.model.exog
        return np.sum(x * np.linalg.pinv(x).T, axis=1)

    def get_robustcov_results(self, cov_type='HC1', use_t=None, **kwds):
        res = GLMResults(self.model, self._params, self.normalized_cov_params, self.scale)
        res.method, res.fit_history, res.converged = getattr(self, 'method', 'IRLS'), getattr(self, 'fit_history', {'iteration': 0}), getattr(self, 'converged', True)
        res.use_t = self.use_t
        return robust_covariance(res, cov_type, use_t=use_t, **kwds)

    def summary(self, yname=None, xname=None, title=None, alpha=0.05):
        names = list(xname or self.model.exog_names); ci = self.conf_int(alpha); ci = (ci.to_numpy() if hasattr(ci, 'to_numpy') else ci).tolist()
        left = [('Dep. Variable:', str(yname or self.model.endog_names)), ('Model:', 'GLM'), ('Model Family:', type(self.family).__name__), ('Link Function:', type(self.family.link).__name__),
                ('Method:', self.method), ('No. Iterations:', '%d' % self.fit_history['iteration']), ('Covariance Type:', self.cov_type)]
        try: prsq = self.pseudo_rsquared('cs')
        except (ValueError, OverflowError, ZeroDivisionError): prsq = float('nan')
        right = [('No. Observations:', '%d' % self.nobs), ('Df Residuals:', '%d' % self.df_resid), ('Df Model:', '%d' % self.df_model), ('Scale:', '%#8.5g' % self.scale), ('Log-Likelihood:', '%#8.5g' % self.llf),
                 ('Deviance:', '%#8.5g' % self.deviance), ('Pearson chi2:', '%#6.3g' % self.pearson_chi2), ('Pseudo R-squ. (CS):', '%#6.4g' % prsq)]
        bse = np.sqrt(np.diag(self._cov())); tv = (self._params / bse).tolist(); pv = np.asarray(self.pvalues.to_numpy() if hasattr(self.pvalues, 'to_numpy') else self.pvalues).tolist()
        return Summary(summary_table(title or 'Generalized Linear Model Regression Results', left, right, names, self._params.tolist(), bse.tolist(), tv, pv, ci, 't' if self.use_t else 'z', alpha))


class PredictionResultsMean:
    """Predicted means of a GLM with their standard errors and intervals"""

    def __init__(self, predicted_mean, var_pred_mean, df, dist, linpred, link, row_labels=None):
        self.predicted_mean = self.predicted = predicted_mean; self.var_pred_mean, self.df, self.dist, self.linpred, self.link, self.row_labels = var_pred_mean, df, dist, linpred, link, row_labels

    @property
    def se_mean(self): return np.sqrt(self.var_pred_mean)
    se = se_mean
    @property
    def tvalues(self): return self.predicted_mean / self.se_mean
    def _q(self, alpha): return float(_st.t.ppf(1 - alpha / 2.0, self.df)) if self.dist == 't' else float(_st.norm.ppf(1 - alpha / 2.0))

    def conf_int(self, method='endpoint', alpha=0.05, **kwds):
        """'endpoint': the interval of the linear predictor carried through the link; 'delta': mean plus and minus its standard error times the quantile"""
        q = self._q(alpha); probe = np.linspace(0, 1, 6)
        linear = self.link is None or bool(np.all(self.link.inverse(probe) == probe))
        if method == 'endpoint' and not linear:
            lin, var = self.linpred; se = np.sqrt(var)
            return self.link.inverse(np.column_stack([lin - q * se, lin + q * se]))
        if method == 'delta' or linear: return np.column_stack([self.predicted_mean - q * self.se_mean, self.predicted_mean + q * self.se_mean])
        raise ValueError("method must be 'endpoint' or 'delta'")

    def summary_frame(self, alpha=0.05):
        import vectorphile.pandas as pd
        ci = self.conf_int(alpha=alpha); data = {'mean': self.predicted_mean, 'mean_se': self.se_mean, 'mean_ci_lower': ci[:, 0], 'mean_ci_upper': ci[:, 1]}
        return pd.DataFrame(data, index=list(self.row_labels)) if self.row_labels is not None else pd.DataFrame(data)
