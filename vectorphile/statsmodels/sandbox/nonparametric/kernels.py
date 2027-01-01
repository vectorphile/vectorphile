"""Kernels for density estimation and smoothing (statsmodels.sandbox.nonparametric.kernels)"""
import math

import vectorphile.numpy as np

from ...tools.tools import asfloat

__all__ = ['CustomKernel', 'Uniform', 'Triangular', 'Epanechnikov', 'Biweight', 'Triweight', 'Gaussian', 'Cosine', 'Cosine2', 'Tricube']


class CustomKernel:
    """A kernel from its shape function, bandwidth h and domain (None for the whole line)"""

    def __init__(self, shape, h=1.0, domain=None, norm=None):
        if not callable(shape): raise TypeError('shape must be a callable object/function')
        self._normconst, self.domain, self.weights, self._shape, self._h = norm, domain, None, shape, h
        self._L2Norm = self._kernel_var = self._order = None

    h = property(lambda self: self._h)
    def seth(self, value): self._h = value
    def __call__(self, x): return self._shape(asfloat(x))
    L2Norm = property(lambda self: self._L2Norm)
    kernel_var = property(lambda self: self._kernel_var)
    norm_const = property(lambda self: self._normconst)

    @property
    def normal_reference_constant(self):
        """The constant of the normal-reference bandwidth for this kernel"""
        if self._order != 2 or self._L2Norm is None or self._kernel_var is None: raise NotImplementedError('Only implemented for second order kernels')
        c = math.pi ** 0.5 * 8 * self._L2Norm / (4 * 24 * self._kernel_var ** 2)
        return 2 * c ** 0.2

    def in_domain(self, xs, ys, x):
        """The observations (and their partners in ys) that lie inside the kernel's domain around every point of x"""
        xs, ys = asfloat(xs), asfloat(ys)
        if self.domain is None: return xs, ys
        u = (xs.reshape(-1, 1) - asfloat(x).reshape(1, -1)) / self.h; keep = np.all((u >= self.domain[0]) & (u <= self.domain[1]), axis=1)
        return xs[keep], ys[keep]

    def density(self, xs, x):
        """The kernel density estimate from the observations xs at the point or points x"""
        xs = asfloat(xs); n = xs.shape[0]; scalar = np.ndim(x) == 0
        if self.weights is not None: xs, weights = self.in_domain(xs, self.weights, x)
        else: xs = self.in_domain(xs, xs, x)[0]
        if xs.shape[0] == 0: return math.nan
        k = self((xs.reshape(-1, 1) - asfloat(x).reshape(1, -1)) / self.h)
        out = np.sum(k * weights[:, None], axis=0) / self.h if self.weights is not None else np.sum(k, axis=0) / (self.h * n)
        return out[:1] if scalar else out


def _kernel(name, doc, shape, domain, l2, var):
    def __init__(self, h=1.0):
        CustomKernel.__init__(self, shape=shape, h=h, domain=domain, norm=1.0); self._L2Norm, self._kernel_var, self._order = l2, var, 2
    return type(name, (CustomKernel,), {'__init__': __init__, '__doc__': doc})


Uniform = _kernel('Uniform', 'K(u) = 1/2 on [-1, 1]', lambda x: 0.5 * np.ones(x.shape), [-1.0, 1.0], 0.5, 1.0 / 3)
Triangular = _kernel('Triangular', 'K(u) = 1 - |u| on [-1, 1]', lambda x: 1 - np.abs(x), [-1.0, 1.0], 2.0 / 3.0, 1.0 / 6)
Epanechnikov = _kernel('Epanechnikov', 'K(u) = 3/4 (1 - u**2) on [-1, 1]', lambda x: 0.75 * (1 - x * x), [-1.0, 1.0], 0.6, 0.2)
Biweight = _kernel('Biweight', 'K(u) = 15/16 (1 - u**2)**2 on [-1, 1]', lambda x: 0.9375 * (1 - x * x) ** 2, [-1.0, 1.0], 5.0 / 7.0, 1.0 / 7)
Triweight = _kernel('Triweight', 'K(u) = 35/32 (1 - u**2)**3 on [-1, 1]', lambda x: 1.09375 * (1 - x * x) ** 3, [-1.0, 1.0], 350.0 / 429.0, 1.0 / 9)
Gaussian = _kernel('Gaussian', 'The normal density', lambda x: 0.3989422804014327 * np.exp(-(x ** 2) / 2.0), None, 1.0 / (2.0 * math.sqrt(math.pi)), 1.0)
Cosine = _kernel('Cosine', 'K(u) = pi/4 cos(pi u / 2) on [-1, 1]', lambda x: 0.78539816339744828 * np.cos(math.pi / 2.0 * x), [-1.0, 1.0], math.pi ** 2 / 16.0, 0.1894305308612978)
Cosine2 = _kernel('Cosine2', 'K(u) = 1 + cos(2 pi u) on [-1/2, 1/2]', lambda x: 1 + np.cos(2.0 * math.pi * x), [-0.5, 0.5], 1.5, 0.03267274151216444)
Tricube = _kernel('Tricube', 'K(u) = 70/81 (1 - |u|**3)**3 on [-1, 1]', lambda x: 0.864197530864 * (1 - np.abs(x) ** 3) ** 3, [-1.0, 1.0], 175.0 / 247.0, 35.0 / 243.0)
