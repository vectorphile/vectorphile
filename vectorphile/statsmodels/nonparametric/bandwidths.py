"""Rules of thumb for the bandwidth of a kernel density estimate (statsmodels.nonparametric.bandwidths)"""
import vectorphile.numpy as np
from vectorphile.scipy import stats as _st

from ..sandbox.nonparametric import kernels
from ..tools.tools import asfloat

__all__ = ['bw_scott', 'bw_silverman', 'bw_normal_reference', 'select_bandwidth']


def _select_sigma(x, percentile=25):
    """The smaller of the standard deviation and the scaled interquartile range"""
    if not 0 < percentile < 50: raise ValueError('percentile must be between 0 and 50')
    x = asfloat(x).reshape(-1); normalize = 1.349 if percentile == 25 else float(_st.norm.ppf(1 - percentile / 100.0) - _st.norm.ppf(percentile / 100.0))
    iqr = float(np.percentile(x, 100 - percentile) - np.percentile(x, percentile)) / normalize; std = float(np.std(x, ddof=1))
    return min(std, iqr) if iqr > 0 else std


def bw_scott(x, kernel=None): return 1.059 * _select_sigma(x) * len(x) ** (-0.2)
def bw_silverman(x, kernel=None): return 0.9 * _select_sigma(x) * len(x) ** (-0.2)
def bw_normal_reference(x, kernel=None): return (kernels.Gaussian() if kernel is None else kernel).normal_reference_constant * _select_sigma(x) * len(x) ** (-0.2)


bandwidth_funcs = {'scott': bw_scott, 'silverman': bw_silverman, 'normal_reference': bw_normal_reference}


def select_bandwidth(x, bw, kernel):
    """The bandwidth by the rule named bw: 'scott', 'silverman' or 'normal_reference'"""
    bw = bw.lower()
    if bw not in bandwidth_funcs: raise ValueError('Bandwidth %s not understood' % bw)
    out = bandwidth_funcs[bw](x, kernel)
    if out == 0: raise RuntimeError('Selected KDE bandwidth is 0. Cannot estimate density. Either provide the bandwidth during initialization or use an alternative method.')
    return out
