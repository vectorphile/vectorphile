"""Robust linear regression by iteratively reweighted least squares (statsmodels.robust.robust_linear_model)"""
import math
import warnings

import vectorphile.numpy as np
from vectorphile.scipy import stats as _st

from ..base.model import LikelihoodModelResults, Model, Summary, summary_table
from ..tools.sm_exceptions import ConvergenceWarning
from ..tools.tools import asfloat
from . import norms, scale

__all__ = ['RLM', 'RLMResults', 'RLMResultsWrapper']


class _Step:
    """One weighted least-squares step: what the iteration needs from it"""
    def __init__(self, endog, exog, weights, params=None):
        w = np.sqrt(weights); wx = exog * w[:, None]
        self.params = np.linalg.pinv(wx) @ (endog * w) if params is None else params
        self.fittedvalues = exog @ self.params; self.resid = endog - self.fittedvalues; wr = self.resid * w
        self.scale = float(wr @ wr) / (wx.shape[0] - wx.shape[1]); self.weights = weights


class RLM(Model):
    """Regression that downweights outliers: M is the norm (Huber's T by default)"""

    def __init__(self, endog, exog, M=None, missing='none', **kwargs):
        super().__init__(endog, exog, missing=missing, **kwargs)
        self.M = norms.HuberT() if M is None else M
        self.pinv_wexog = np.linalg.pinv(self.exog); self.normalized_cov_params = self.pinv_wexog @ self.pinv_wexog.T
        rank = int(np.linalg.matrix_rank(self.exog)); self.df_resid, self.df_model, self.nobs = float(self.exog.shape[0] - rank), float(rank - 1), float(self.endog.shape[0])
        self.weights, self.scale = None, None

    def predict(self, params, exog=None): return self._exog_for(exog) @ asfloat(params)
    def deviance(self, tmp_results): return float(np.sum(self.M((self.endog - tmp_results.fittedvalues) / tmp_results.scale)))

    def _estimate_scale(self, resid, scale_est='mad'):
        if isinstance(scale_est, str):
            if scale_est.lower() != 'mad': raise ValueError("scale_est must be 'mad' or a scale object")
            return scale.mad(resid, center=0)
        if isinstance(scale_est, scale.HuberScale): return scale_est(self.df_resid, self.nobs, resid)
        return scale_est(resid) * math.sqrt(self.nobs / self.df_resid)

    def fit(self, maxiter=50, tol=1e-8, scale_est='mad', init=None, cov='H1', update_scale=True, conv='dev', start_params=None, start_scale=None):
        cov = cov.upper(); conv = conv.lower()
        if cov not in ('H1', 'H2', 'H3'): raise ValueError("cov must be 'H1', 'H2' or 'H3'")
        if conv not in ('weights', 'coefs', 'dev', 'sresid'): raise ValueError("conv must be one of: 'weights', 'coefs', 'dev', 'sresid'")
        ones = np.ones(self.endog.shape[0])
        if start_params is None: step = _Step(self.endog, self.exog, ones)
        else:
            start = np.atleast_1d(asfloat(start_params).reshape(-1))
            if start.shape[0] != self.exog.shape[1]: raise ValueError('start_params must by a 1-d array with %d values' % self.exog.shape[1])
            step = _Step(self.endog, self.exog, ones, params=start)
        if not start_scale: self.scale = self._estimate_scale(step.resid, scale_est)
        else: self.scale = start_scale
        key = {'coefs': 'params', 'dev': 'deviance', 'sresid': 'sresid', 'weights': 'weights'}[conv]; history = dict(params=[np.inf], scale=[])
        if key != 'params': history[key] = [np.inf]
        def record(step):
            history['params'].append(step.params); history['scale'].append(self.scale)
            if conv == 'dev': history['deviance'].append(self.deviance(step))
            elif conv == 'sresid': history['sresid'].append(step.resid / step.scale)
            elif conv == 'weights': history['weights'].append(step.weights)
        record(step); iteration = 1
        while True:
            if self.scale == 0.0:
                warnings.warn('Estimated scale is 0.0 indicating that the most last iteration produced a perfect fit of the weighted data.', ConvergenceWarning, stacklevel=2); break
            self.weights = self.M.weights(step.resid / self.scale); step = _Step(self.endog, self.exog, self.weights)
            if update_scale is True: self.scale = self._estimate_scale(step.resid, scale_est)
            record(step); iteration += 1; crit = history[key]
            if not (bool(np.any(np.abs(np.asarray(crit[-1]) - np.asarray(crit[-2])) > tol)) and iteration < maxiter): break
        res = RLMResults(self, step.params, self.normalized_cov_params, self.scale, cov=cov); history['iteration'] = iteration
        res.fit_history = history; res.fit_options = dict(cov=cov, scale_est=scale_est if isinstance(scale_est, str) else type(scale_est).__name__, norm=type(self.M).__name__, conv=conv)
        return res


class RLMResults(LikelihoodModelResults):
    """A robust fit: the parameters, one of three covariance estimates (H1, H2, H3 of Huber 1981), and the final weights"""

    def __init__(self, model, params, normalized_cov_params, scale, cov='H1'):
        super().__init__(model, params, normalized_cov_params, scale)
        self.model, self.df_model, self.df_resid, self.nobs, self.cov = model, model.df_model, model.df_resid, model.nobs, cov
        self.params = self._wrap(asfloat(params)); self._p = asfloat(params); self.cov_params_default = self.bcov_scaled

    @property
    def _params(self): return self._p
    @property
    def fittedvalues(self): return self.model.exog @ self._p
    @property
    def resid(self): return self.model.endog - self.fittedvalues
    @property
    def sresid(self): return self.resid * 0.0 if self.scale == 0.0 else self.resid / self.scale
    @property
    def bcov_unscaled(self): return self.normalized_cov_params
    @property
    def weights(self): return self.model.weights

    @property
    def bcov_scaled(self):
        model = self.model; M = model.M; sres = self.sresid; pd_ = M.psi_deriv(sres); psi2 = float(np.sum(M.psi(sres) ** 2)); m = float(np.mean(pd_))
        k = 1 + (self.df_model + 1) / self.nobs * float(np.var(pd_)) / m ** 2
        if self.cov == 'H1': return k ** 2 * (1 / self.df_resid * psi2 * self.scale ** 2) / ((1 / self.nobs * float(np.sum(pd_))) ** 2) * model.normalized_cov_params
        W_inv = np.linalg.inv((model.exog.T * pd_) @ model.exog)
        if self.cov == 'H2': return k * (1 / self.df_resid) * psi2 * self.scale ** 2 / ((1 / self.nobs) * float(np.sum(pd_))) * W_inv
        return (1 / k) / self.df_resid * psi2 * self.scale ** 2 * (W_inv @ (model.exog.T @ model.exog) @ W_inv)

    @property
    def bse(self): return self._wrap(np.sqrt(np.diag(self.bcov_scaled)))
    @property
    def tvalues(self): return self._wrap(self._p / np.sqrt(np.diag(self.bcov_scaled)))
    @property
    def pvalues(self): return self._wrap(_st.norm.sf(np.abs(self._p / np.sqrt(np.diag(self.bcov_scaled)))) * 2)
    @property
    def chisq(self): return self._wrap((self._p / np.sqrt(np.diag(self.bcov_scaled))) ** 2)
    @property
    def llf(self): raise NotImplementedError

    def predict(self, exog=None): return self.model.predict(self._p, exog)

    def summary(self, yname=None, xname=None, title=0, alpha=0.05, return_fmt='text'):
        m = self.model; bse = np.sqrt(np.diag(self.bcov_scaled)); z = self._p / bse; ci = np.column_stack([self._p - float(_st.norm.ppf(1 - alpha / 2)) * bse, self._p + float(_st.norm.ppf(1 - alpha / 2)) * bse])
        left = [('Dep. Variable:', yname or (m.endog_names if isinstance(m.endog_names, str) else 'y')), ('Model:', 'RLM'), ('Method:', 'IRLS'), ('Norm:', self.fit_options['norm']), ('Scale Est.:', self.fit_options['scale_est']),
                ('Cov Type:', self.fit_options['cov'])]
        right = [('No. Observations:', '%d' % self.nobs), ('Df Residuals:', '%d' % self.df_resid), ('Df Model:', '%d' % self.df_model), ('No. Iterations:', '%d' % self.fit_history['iteration'])]
        return Summary(summary_table('Robust linear Model Regression Results', left, right, list(xname or m.exog_names), self._p, bse, z, _st.norm.sf(np.abs(z)) * 2, ci, stat_name='z', alpha=alpha))


RLMResultsWrapper = RLMResults
