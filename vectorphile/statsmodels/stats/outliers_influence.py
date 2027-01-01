"""How much single observations drive a regression, and variance inflation (statsmodels.stats.outliers_influence)"""
import math

import vectorphile.numpy as np
from vectorphile.scipy import stats as _st

from ..tools.tools import asfloat


def variance_inflation_factor(exog, exog_idx, *, standardize=True):
    """How much the variance of coefficient exog_idx grows because the column is explained by the others.

    standardize: the columns that vary are centred and scaled first, as statsmodels does since 0.15."""
    import warnings
    from ..regression.linear_model import OLS
    exog = asfloat(exog); k = exog.shape[1]; working = exog
    if standardize:
        stds, means = np.std(exog, axis=0), np.mean(exog, axis=0); safe = stds > 1e-10
        working = np.where(safe[None, :], (exog - means[None, :]) / np.where(safe, stds, 1.0)[None, :], exog)
    s = np.linalg.svd(working, compute_uv=False); cond = float(s[0]) / float(s[-1]) if float(s[-1]) > 0 else float('inf')
    if cond > 1e4: warnings.warn('The design matrix is poorly conditioned (condition number=%.2e). VIF calculations may be numerically unstable.' % cond, UserWarning, stacklevel=2)
    r2 = OLS(working[:, exog_idx], working[:, [i for i in range(k) if i != exog_idx]]).fit().rsquared
    r2 = min(max(r2, 0.0), 1.0 - 1e-15)
    return 1.0 / (1.0 - r2)


def reset_ramsey(res, degree=5):
    """Ramsey's RESET test: powers of the fitted values should not help"""
    from ..regression.linear_model import OLS
    order = degree + 1; k_vars = res.model.exog.shape[1]; fitted = np.asarray(res.model.exog @ res._params)
    powers = np.column_stack([fitted ** p for p in range(2, order)])
    exog = np.column_stack([res.model.exog, powers]); res_aux = OLS(res.model.endog, exog).fit()
    r = np.eye(degree - 1, exog.shape[1], k_vars)
    return res_aux.f_test(r)


class OLSInfluence:
    """Leverage, studentized residuals, Cook's distance, DFFITS and DFBETAS of an OLS fit"""

    def __init__(self, results):
        self.results = results; self.nobs, self.k_vars = results.model.exog.shape
        self.endog, self.exog = results.model.endog, results.model.exog
        self.resid = np.asarray(results.model.endog - results.model.exog @ results._params)
        self.model_class = type(results.model); self.scale = results.mse_resid; self.sigma_est = math.sqrt(self.scale)

    @property
    def hat_matrix_diag(self): return np.sum(self.exog * self.results.model.pinv_wexog.T, axis=1)
    @property
    def resid_press(self): return self.resid / (1 - self.hat_matrix_diag)
    @property
    def influence(self): h = self.hat_matrix_diag; return self.resid * h / (1 - h)
    @property
    def hat_diag_factor(self): h = self.hat_matrix_diag; return h / (1 - h)
    @property
    def ess_press(self): p = self.resid_press; return float(p @ p)
    @property
    def sigma2_not_obsi(self):
        """The error variance estimated without each observation in turn"""
        return (self.results.ssr - self.resid ** 2 / (1 - self.hat_matrix_diag)) / (self.results.df_resid - 1)
    @property
    def params_not_obsi(self):
        """The coefficients estimated without each observation in turn: one row per observation"""
        change = (self.exog @ self.results.normalized_cov_params) * (self.resid / (1 - self.hat_matrix_diag))[:, None]
        return self.results._params[None, :] - change
    @property
    def det_cov_params_not_obsi(self):
        k = self.k_vars; return self.sigma2_not_obsi ** k * float(np.linalg.det(self.results.normalized_cov_params)) / (1 - self.hat_matrix_diag)

    def get_resid_studentized_external(self, sigma=None):
        sigma = math.sqrt(self.scale) if sigma is None else sigma
        return self.resid / sigma / np.sqrt(1 - self.hat_matrix_diag)
    @property
    def resid_studentized_internal(self): return self.get_resid_studentized_external(sigma=None)
    @property
    def resid_studentized_external(self): return self.get_resid_studentized_external(sigma=np.sqrt(self.sigma2_not_obsi))
    resid_studentized = resid_studentized_internal
    @property
    def cooks_distance(self):
        h = self.hat_matrix_diag; d = self.resid_studentized_internal ** 2 / self.k_vars * h / (1 - h)
        return d, _st.f.sf(d, self.k_vars, self.results.df_resid)
    @property
    def dffits_internal(self): h = self.hat_matrix_diag; return self.resid_studentized_internal * np.sqrt(h / (1 - h)), 2 * math.sqrt(self.k_vars * 1.0 / self.nobs)
    @property
    def dffits(self): h = self.hat_matrix_diag; return self.resid_studentized_external * np.sqrt(h / (1 - h)), 2 * math.sqrt(self.k_vars * 1.0 / self.nobs)
    @property
    def dfbeta(self): return self.results._params[None, :] - self.params_not_obsi
    @property
    def dfbetas(self): return self.dfbeta / np.sqrt(self.sigma2_not_obsi)[:, None] / np.sqrt(np.diag(self.results.normalized_cov_params))[None, :]
    @property
    def cov_ratio(self): return self.det_cov_params_not_obsi / float(np.linalg.det(self.results.normalized_cov_params * self.results.scale))
    @property
    def resid_var(self): return self.scale * (1 - self.hat_matrix_diag)
    @property
    def resid_std(self): return np.sqrt(self.resid_var)

    def summary_frame(self):
        """A table: dfb_<name> per coefficient, cooks_d, standard_resid, hat_diag, dffits_internal, student_resid, dffits"""
        import vectorphile.pandas as pd
        dfb = self.dfbetas; data = {'dfb_' + n: dfb[:, i] for i, n in enumerate(self.results.model.exog_names)}
        data.update(cooks_d=self.cooks_distance[0], standard_resid=self.resid_studentized_internal, hat_diag=self.hat_matrix_diag, dffits_internal=self.dffits_internal[0],
                    student_resid=self.resid_studentized_external, dffits=self.dffits[0])
        labels = self.results.model.data.row_labels
        return pd.DataFrame(data, index=list(labels)) if labels is not None else pd.DataFrame(data)

    def summary_table(self, float_fmt='%6.3f'):
        frame = self.summary_frame(); cols = list(frame.columns); values = frame.to_numpy().tolist()
        head = ' '.join('%12s' % c[:12] for c in ['obs'] + cols)
        return '\n'.join([head, '-' * len(head)] + [' '.join(['%12d' % i] + [('%12s' % (float_fmt % v)) for v in row]) for i, row in enumerate(values)])


GLMInfluence = OLSInfluence
MLEInfluence = OLSInfluence
