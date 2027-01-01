"""Quantile regression: the conditional median or any other quantile (statsmodels.regression.quantile_regression)"""
import math
import warnings

import vectorphile.numpy as np
from vectorphile.scipy import stats as _st

from ..base.model import LikelihoodModelResults, Model, Summary, summary_table
from ..tools.sm_exceptions import ConvergenceWarning, IterationLimitWarning
from ..tools.tools import asfloat

__all__ = ['QuantReg', 'QuantRegResults']

_KERNELS = dict(biw=lambda u: 15.0 / 16 * (1 - u ** 2) ** 2 * (np.abs(u) <= 1), cos=lambda u: np.where(np.abs(u) <= 0.5, 1 + np.cos(2 * math.pi * u), 0.0), epa=lambda u: 0.75 * (1 - u ** 2) * (np.abs(u) <= 1), gau=lambda u: _st.norm.pdf(u),
                par=lambda u: np.where(np.abs(u) <= 0.5, 4.0 / 3 - 8 * u ** 2 + 8 * np.abs(u) ** 3, np.where(np.abs(u) <= 1, 8 * (1 - np.abs(u)) ** 3 / 3.0, 0.0)))


def hall_sheather(n, q, alpha=0.05):
    z = float(_st.norm.ppf(q)); num = 1.5 * float(_st.norm.pdf(z)) ** 2.0; den = 2.0 * z ** 2.0 + 1.0
    return n ** (-1.0 / 3) * float(_st.norm.ppf(1.0 - alpha / 2.0)) ** (2.0 / 3) * (num / den) ** (1.0 / 3)


def bofinger(n, q):
    num = 9.0 / 2 * float(_st.norm.pdf(2 * float(_st.norm.ppf(q)))) ** 4; den = (2 * float(_st.norm.ppf(q)) ** 2 + 1) ** 2
    return n ** (-1.0 / 5) * (num / den) ** (1.0 / 5)


def chamberlain(n, q, alpha=0.05): return float(_st.norm.ppf(1 - alpha / 2)) * math.sqrt(q * (1 - q) / n)


class QuantReg(Model):
    """The q-th quantile of endog as a linear function of exog, by iteratively reweighted least squares"""

    def __init__(self, endog, exog, **kwargs):
        super().__init__(endog, exog, **kwargs); self.rank = int(np.linalg.matrix_rank(self.exog)); self.nobs = float(self.endog.shape[0])
        self.df_model = float(self.rank - self.k_constant); self.df_resid = self.nobs - self.rank

    def predict(self, params, exog=None): return self._exog_for(exog) @ asfloat(params)

    def fit(self, q=0.5, vcov='robust', kernel='epa', bandwidth='hsheather', max_iter=1000, p_tol=1e-6, **kwargs):
        """vcov 'robust' or 'iid'; kernel 'epa', 'cos', 'gau', 'par' or 'biw'; bandwidth 'hsheather', 'bofinger' or 'chamberlain'"""
        if q <= 0 or q >= 1: raise ValueError('q must be strictly between 0 and 1')
        if kernel not in _KERNELS: raise ValueError("kernel must be one of: %s" % ', '.join(sorted(_KERNELS)))
        bands = dict(hsheather=hall_sheather, bofinger=bofinger, chamberlain=chamberlain)
        if bandwidth not in bands: raise ValueError("bandwidth must be in 'hsheather', 'bofinger', 'chamberlain'")
        endog, exog = self.endog, self.exog; nobs = int(self.nobs); k = exog.shape[1]; n_iter = 0; xstar = exog; beta = np.ones(k); diff = 10.0; cycle = False
        history = dict(params=[], mse=[])
        while n_iter < max_iter and diff > p_tol and not cycle:
            n_iter += 1; beta0 = beta; beta = np.linalg.pinv(xstar.T @ exog) @ (xstar.T @ endog); resid = endog - exog @ beta
            mask = np.abs(resid) < 0.000001; resid = np.where(mask, ((resid >= 0) * 2 - 1) * 0.000001, resid); resid = np.abs(np.where(resid < 0, q * resid, (1 - q) * resid))
            xstar = exog / resid[:, None]; diff = float(np.max(np.abs(beta - beta0))); history['params'].append(beta); history['mse'].append(float(np.mean(resid * resid)))
            if n_iter >= 300 and n_iter % 100 == 0:
                for ii in range(2, 10):
                    if bool(np.all(beta == history['params'][-ii])): cycle = True; warnings.warn('Convergence cycle detected', ConvergenceWarning, stacklevel=2); break
        if n_iter == max_iter: warnings.warn('Maximum number of iterations (' + str(max_iter) + ') reached.', IterationLimitWarning, stacklevel=2)
        e = endog - exog @ beta; iqre = float(np.percentile(e, 75) - np.percentile(e, 25)); h = bands[bandwidth](nobs, q)
        h = min(float(np.std(endog)), iqre / 1.34) * (float(_st.norm.ppf(q + h)) - float(_st.norm.ppf(q - h))); fhat0 = 1.0 / (nobs * h) * float(np.sum(_KERNELS[kernel](e / h)))
        xtxi = np.linalg.pinv(exog.T @ exog)
        if vcov == 'robust': d = np.where(e > 0, (q / fhat0) ** 2, ((1 - q) / fhat0) ** 2); cov = xtxi @ ((exog.T * d) @ exog) @ xtxi
        elif vcov == 'iid': cov = (1.0 / fhat0) ** 2 * q * (1 - q) * xtxi
        else: raise ValueError("vcov must be 'robust' or 'iid'")
        res = QuantRegResults(self, beta, normalized_cov_params=cov); res.q, res.sparsity, res.bandwidth, res.history, res.iterations = q, 1.0 / fhat0, h, history, n_iter
        return res


class QuantRegResults(LikelihoodModelResults):
    use_t = True

    def __init__(self, model, params, normalized_cov_params=None, scale=1.0):
        super().__init__(model, params, normalized_cov_params, scale)
        self._p = asfloat(params); self.params = self._wrap(self._p); self.nobs, self.df_model, self.df_resid = model.nobs, model.df_model, model.df_resid; self.cov_params_default = normalized_cov_params

    @property
    def _params(self): return self._p
    @property
    def fittedvalues(self): return self.model.exog @ self._p
    @property
    def resid(self): return self.model.endog - self.fittedvalues
    @property
    def prsquared(self):
        """Koenker and Machado's pseudo R-squared: how much the check-function loss falls against a model with only the quantile"""
        q, endog = self.q, self.model.endog; e = self.resid; e = np.abs(np.where(e < 0, (1 - q) * e, q * e)); ered = endog - float(np.percentile(endog, q * 100)); ered = np.abs(np.where(ered < 0, (1 - q) * ered, q * ered))
        return 1 - float(np.sum(e)) / float(np.sum(ered))
    aic = bic = llf = rsquared = rsquared_adj = mse = mse_model = mse_total = centered_tss = uncentered_tss = math.nan      # as statsmodels: not defined for a quantile fit
    def predict(self, exog=None): return self.model.predict(self._p, exog)

    def summary(self, yname=None, xname=None, title=None, alpha=0.05):
        m = self.model; bse = np.sqrt(np.diag(self._cov())); t = self._p / bse; p = _st.t.sf(np.abs(t), self.df_resid) * 2; q = float(_st.t.ppf(1 - alpha / 2, self.df_resid)); ci = np.column_stack([self._p - q * bse, self._p + q * bse])
        left = [('Dep. Variable:', yname or (m.endog_names if isinstance(m.endog_names, str) else 'y')), ('Model:', 'QuantReg'), ('Method:', 'Least Squares'), ('No. Observations:', '%d' % self.nobs), ('Df Residuals:', '%d' % self.df_resid)]
        right = [('Pseudo R-squared:', '%.4g' % self.prsquared), ('Bandwidth:', '%.4g' % self.bandwidth), ('Sparsity:', '%.4g' % self.sparsity), ('Df Model:', '%d' % self.df_model)]
        return Summary(summary_table(title or 'QuantReg Regression Results', left, right, list(xname or m.exog_names), self._p, bse, t, p, ci, stat_name='t', alpha=alpha))
