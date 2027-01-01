"""Measures of fit and information criteria (statsmodels.tools.eval_measures)"""
import math

import vectorphile.numpy as np

from .tools import asfloat as _f


def _diff(x1, x2): return _f(x1) - _f(x2)
def mse(x1, x2, axis=0): return np.mean(_diff(x1, x2) ** 2, axis=axis)
def rmse(x1, x2, axis=0): return np.sqrt(mse(x1, x2, axis=axis))
def rmspe(y, y_hat, axis=0, zeros=float('nan')):
    y, y_hat = _f(y), _f(y_hat); error = y - y_hat
    percentage_error = np.where(y == 0, zeros, error / np.where(y == 0, 1.0, y))
    return np.sqrt(np.nanmean(percentage_error ** 2, axis=axis) * 100)
def maxabs(x1, x2, axis=0): return np.max(np.abs(_diff(x1, x2)), axis=axis)
def meanabs(x1, x2, axis=0): return np.mean(np.abs(_diff(x1, x2)), axis=axis)
def medianabs(x1, x2, axis=0): return np.median(np.abs(_diff(x1, x2)), axis=axis)
def bias(x1, x2, axis=0): return np.mean(_diff(x1, x2), axis=axis)
def medianbias(x1, x2, axis=0): return np.median(_diff(x1, x2), axis=axis)
def vare(x1, x2, ddof=0, axis=0): return np.var(_diff(x1, x2), ddof=ddof, axis=axis)
def stde(x1, x2, ddof=0, axis=0): return np.std(_diff(x1, x2), ddof=ddof, axis=axis)


def iqr(x1, x2, axis=0):
    """The interquartile range of the error"""
    d = _diff(x1, x2); d = d.reshape(-1) if axis is None else d
    s = np.sort(d, axis=0 if axis is None else axis); n = s.shape[0 if axis is None else axis]
    take = lambda q: np.take(s, int(round(q * (n - 1))), axis=0 if axis is None else axis)      # noqa: E731
    return take(0.75) - take(0.25)


def aic(llf, nobs, df_modelwc): return -2.0 * llf + 2.0 * df_modelwc
def aicc(llf, nobs, df_modelwc):
    dof_eff = nobs - df_modelwc - 1.0
    if dof_eff > 0: return -2.0 * llf + 2.0 * df_modelwc * nobs / dof_eff
    return float('inf')
def bic(llf, nobs, df_modelwc): return -2.0 * llf + math.log(nobs) * df_modelwc
def hqic(llf, nobs, df_modelwc): return -2.0 * llf + 2 * math.log(math.log(nobs)) * df_modelwc
def aic_sigma(sigma2, nobs, df_modelwc, islog=False): return (sigma2 if islog else np.log(sigma2)) + aic(0, nobs, df_modelwc) / nobs
def aicc_sigma(sigma2, nobs, df_modelwc, islog=False): return (sigma2 if islog else np.log(sigma2)) + aicc(0, nobs, df_modelwc) / nobs
def bic_sigma(sigma2, nobs, df_modelwc, islog=False): return (sigma2 if islog else np.log(sigma2)) + bic(0, nobs, df_modelwc) / nobs
def hqic_sigma(sigma2, nobs, df_modelwc, islog=False): return (sigma2 if islog else np.log(sigma2)) + hqic(0, nobs, df_modelwc) / nobs
