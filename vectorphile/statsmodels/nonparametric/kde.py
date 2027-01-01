"""Kernel density estimation for one variable (statsmodels.nonparametric.kde)"""
import math

import vectorphile.numpy as np
from vectorphile.scipy import stats as _st

from ..sandbox.nonparametric import kernels
from ..tools.tools import asfloat
from . import bandwidths

__all__ = ['KDEUnivariate', 'kdensity', 'kdensityfft']

kernel_switch = dict(gau=kernels.Gaussian, epa=kernels.Epanechnikov, uni=kernels.Uniform, tri=kernels.Triangular, biw=kernels.Biweight, triw=kernels.Triweight, cos=kernels.Cosine, cos2=kernels.Cosine2, tric=kernels.Tricube)


def _bandwidth(x, bw, kern, adjust):
    if callable(bw): bw = float(bw(x, kern))
    elif isinstance(bw, str): bw = bandwidths.select_bandwidth(x, bw, kern)
    return float(bw) * adjust


def kdensity(x, kernel='gau', bw='normal_reference', weights=None, gridsize=None, adjust=1, clip=(-math.inf, math.inf), cut=3, retgrid=True):
    """The density on a grid by summing the kernel over every observation: (density, grid, bandwidth)"""
    x = asfloat(x).reshape(-1); keep = (x > clip[0]) & (x < clip[1]); n_all = x.shape[0]; x = x[keep]; nobs = x.shape[0]
    gridsize = max(nobs, 50) if gridsize is None else int(gridsize)
    if weights is None: weights, q = np.ones(nobs), nobs
    else:
        weights = asfloat(weights).reshape(-1)
        if weights.shape[0] != n_all: raise ValueError('The length of the weights must be the same as the given x.')
        weights = weights[keep]; q = float(np.sum(weights))
    kern = kernel_switch[kernel](); bw = _bandwidth(x, bw, kern, adjust); grid = np.linspace(float(np.min(x)) - cut * bw, float(np.max(x)) + cut * bw, gridsize)
    u = (x[None, :] - grid[:, None]) / bw; k = kern(u)
    if kern.domain is not None: k = np.where((u < kern.domain[0]) | (u > kern.domain[1]), 0.0, k)
    dens = (np.maximum(k, 0.0) @ weights) / (q * bw)
    return (dens, grid, bw) if retgrid else (dens, bw)


def fast_linbin(x, a, b, m):
    """Counts on a grid of m points with each observation shared between its two neighbours (as statsmodels' linbin does)"""
    m = int(m); lxi = (x - a) / ((b - a) / (m - 1)); li = lxi.astype('int64'); rem = lxi - li; keep = (li > 1) & (li < m); li, rem = li[keep], rem[keep]
    return np.bincount(li, weights=1 - rem, minlength=m + 1)[:m] + np.bincount(li + 1, weights=rem, minlength=m + 1)[:m]


def kdensityfft(x, kernel='gau', bw='normal_reference', weights=None, gridsize=None, adjust=1, clip=(-math.inf, math.inf), cut=3, retgrid=True):
    """The same for a normal kernel by the fast Fourier transform (Silverman 1982): (density, grid, bandwidth)"""
    x = asfloat(x).reshape(-1); x = x[(x > clip[0]) & (x < clip[1])]; kern = kernel_switch[kernel](); bw = _bandwidth(x, bw, kern, adjust); nobs = x.shape[0]
    m = int(2 ** math.ceil(math.log2(max(nobs, 512.0) if gridsize is None else gridsize))); a = float(np.min(x)) - cut * bw; b = float(np.max(x)) + cut * bw
    grid = np.linspace(a, b, m); delta = (b - a) / (m - 1); binned = fast_linbin(x, a, b, m) / (delta * nobs)
    y = np.fft.rfft(binned, m) / m; j = np.arange(m // 2 + 1).astype('float64'); fac = np.exp(-(j ** 2) * (2 * (math.pi * bw / (b - a)) ** 2)) / (1 - 1.0 / 3 * (j / m * math.pi) ** 2)
    f = np.fft.irfft(y * fac) * m                   # forrt, the Silverman weights and revrt of statsmodels: the weights are the same for the real and imaginary parts
    return (f, grid, bw) if retgrid else (f, bw)


class KDEUnivariate:
    """A kernel density estimate of one variable: fit() then density, support, bw, cdf, evaluate(points)"""

    def __init__(self, endog):
        self.endog = asfloat(endog)
        if self.endog.ndim != 1: raise ValueError('endog is required to have ndim 1 but has ndim %d' % self.endog.ndim)

    def fit(self, kernel='gau', bw='normal_reference', fft=True, weights=None, gridsize=None, adjust=1, cut=3, clip=(-math.inf, math.inf)):
        self.bw_method = bw if isinstance(bw, str) else 'user-given'
        if fft:
            if kernel != 'gau': raise NotImplementedError('Only gaussian kernel is available for fft')
            if weights is not None: raise NotImplementedError('Weights are not implemented for fft')
            density, grid, bw = kdensityfft(self.endog, kernel=kernel, bw=bw, adjust=adjust, gridsize=gridsize, clip=clip, cut=cut)
        else: density, grid, bw = kdensity(self.endog, kernel=kernel, bw=bw, adjust=adjust, weights=weights, gridsize=gridsize, clip=clip, cut=cut)
        self.density, self.support, self.bw, self.kernel = density, grid, bw, kernel_switch[kernel](h=bw); self._kernel_name = kernel
        self.kernel.weights = None if weights is None else asfloat(weights) / float(np.sum(asfloat(weights)))
        return self

    def _fitted(self):
        if not hasattr(self, 'density'): raise ValueError('Call fit to fit the density first')

    @property
    def cdf(self):
        """The distribution function on the support. Exact for the normal kernel (statsmodels integrates numerically)."""
        self._fitted()
        if self._kernel_name != 'gau': raise NotImplementedError('vectorphile.statsmodels has the cdf of a kernel density estimate for the normal kernel only')
        w = self.kernel.weights; z = _st.norm.cdf((self.support[:, None] - self.endog[None, :]) / self.bw)
        return np.mean(z, axis=1) if w is None else z @ w
    @property
    def sf(self): return 1 - self.cdf
    @property
    def cumhazard(self): return -np.log(self.sf)
    @property
    def icdf(self):
        """The quantiles of the data on an even grid of probabilities, by scipy's mquantiles rule (alphap = betap = 0.4)"""
        self._fitted(); x = np.sort(self.endog); n = x.shape[0]; p = np.linspace(0, 1, self.density.shape[0]); aleph = n * p + 0.4 + p * 0.2
        k = np.floor(np.clip(aleph, 1, n - 1)).astype('int64'); gamma = np.clip(aleph - k, 0, 1)
        return (1.0 - gamma) * x[(k - 1).tolist()] + gamma * x[k.tolist()]

    def evaluate(self, point):
        """The density at a point or points, summed directly"""
        self._fitted(); return self.kernel.density(self.endog, point)
