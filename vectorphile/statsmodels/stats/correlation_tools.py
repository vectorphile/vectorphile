"""Repairing correlation and covariance matrices that are not positive semidefinite (statsmodels.stats.correlation_tools)"""
import warnings

import vectorphile.numpy as np

from ..tools.sm_exceptions import IterationLimitWarning
from ..tools.tools import asfloat
from .moment_helpers import corr2cov, cov2corr

__all__ = ['corr_clipped', 'corr_nearest', 'cov_nearest', 'clip_evals']


def clip_evals(x, value=0):
    """x with its eigenvalues raised to at least value, and whether any had to be"""
    evals, evecs = np.linalg.eigh(asfloat(x)); clipped = bool(np.any(evals < value))
    return (evecs * np.maximum(evals, value)) @ evecs.T, clipped


def corr_clipped(corr, threshold=1e-15):
    """The correlation matrix after clipping its eigenvalues and scaling the diagonal back to one: fast, not the nearest"""
    corr = asfloat(corr); x_new, clipped = clip_evals(corr, value=threshold)
    if not clipped: return corr
    std = np.sqrt(np.diag(x_new))
    return x_new / std / std[:, None]


def corr_nearest(corr, threshold=1e-15, n_fact=100):
    """The nearest correlation matrix with eigenvalues of at least threshold, by alternating projections (Higham 2002)"""
    corr = asfloat(corr); k = corr.shape[0]
    if k != corr.shape[1]: raise ValueError('matrix is not square')
    diff = np.zeros(corr.shape); x_new = corr.copy(); idx = list(range(k))
    for _ in range(int(k * n_fact)):
        x_adj = x_new - diff; x_psd, clipped = clip_evals(x_adj, value=threshold)
        if not clipped: x_new = x_psd; break
        diff = x_psd - x_adj; x_new = x_psd.copy(); x_new[idx, idx] = 1.0
    else: warnings.warn('Maximum iteration reached.', IterationLimitWarning, stacklevel=2)
    return x_new


def cov_nearest(cov, method='clipped', threshold=1e-15, n_fact=100, return_all=False):
    """A positive-definite covariance matrix close to cov: repair the correlation matrix, keep the standard deviations"""
    cov_, std_ = cov2corr(cov, return_std=True)
    if method == 'clipped': corr_ = corr_clipped(cov_, threshold=threshold)
    elif method == 'nearest': corr_ = corr_nearest(cov_, threshold=threshold, n_fact=n_fact)
    else: raise ValueError('method must be "clipped" or "nearest"')
    out = corr2cov(corr_, std_)
    return (out, corr_, std_) if return_all else out
