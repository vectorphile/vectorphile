"""Goodness of fit by the chi-square test (statsmodels.stats.gof)"""
import math

import vectorphile.numpy as np
from vectorphile.scipy import stats as _st

from ..tools.tools import asfloat

__all__ = ['chisquare', 'chisquare_power', 'chisquare_effectsize']


def chisquare(f_obs, f_exp=None, value=0, ddof=0, return_basic=True):
    """The chi-square test of observed against expected counts; value is an effect size the null hypothesis allows: (statistic, p-value)"""
    f_obs = asfloat(f_obs); n_bins = f_obs.shape[0]; nobs = float(np.sum(f_obs))
    f_exp = np.full(n_bins, nobs / float(n_bins)) if f_exp is None else asfloat(f_exp)
    stat = float(np.sum((f_obs - f_exp) ** 2 / f_exp))
    pvalue = float(_st.chi2.sf(stat, n_bins - 1 - ddof)) if value == 0 else float(_st.ncx2.sf(stat, n_bins - 1 - ddof, value ** 2 * nobs))
    return stat, pvalue


def chisquare_power(effect_size, nobs, n_bins, alpha=0.05, ddof=0):
    """The power of a chi-square goodness-of-fit test for Cohen's w"""
    df = n_bins - 1 - ddof
    return float(_st.ncx2.sf(float(_st.chi2.isf(alpha, df)), df, effect_size ** 2 * nobs))


def chisquare_effectsize(probs0, probs1, correction=None, cohen=True, axis=0):
    """Cohen's w between two sets of probabilities (its square for cohen=False); correction=(nobs, df) removes the small-sample bias"""
    probs0 = asfloat(probs0); probs1 = asfloat(probs1); probs0 = probs0 / float(np.sum(probs0)); probs1 = probs1 / float(np.sum(probs1))
    d2 = float(np.sum((probs1 - probs0) ** 2 / probs0))
    if correction is not None: nobs, df = correction; d2 = max((d2 * nobs - float(np.sum((probs1 - probs0) / probs0)) - df) / (nobs - 1.0), 0.0)
    return math.sqrt(d2) if cohen else d2
