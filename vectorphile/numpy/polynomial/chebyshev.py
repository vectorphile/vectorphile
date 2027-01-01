"""numpy.polynomial.chebyshev: series of Chebyshev polynomials of the first kind."""
import math

import vectorphile.numpy as np
from ._series import FAMILIES as _F, _whole, module as _module

__all__ = _module('cheb', globals()) + ['chebgauss', 'chebweight', 'chebpts1', 'chebpts2', 'chebinterpolate']


def chebgauss(deg):
    """Points and weights of Gauss-Chebyshev quadrature"""
    n = _whole(deg, 'deg')
    if n <= 0: raise ValueError('deg must be a positive integer')
    return np.cos(np.pi * np.arange(1, 2 * n, 2) / (2.0 * n)), np.ones(n) * (math.pi / n)


def chebweight(x):
    """1 / sqrt(1 - x^2)"""
    return 1. / (np.sqrt(1. + x) * np.sqrt(1. - x))


def chebpts1(npts):
    """Chebyshev points of the first kind"""
    n = int(npts)
    if n != npts: raise ValueError('npts must be integer')
    if n < 1: raise ValueError('npts must be >= 1')
    return np.sin(0.5 * np.pi / n * np.arange(-n + 1, n + 1, 2))


def chebpts2(npts):
    """Chebyshev points of the second kind, ends included"""
    n = int(npts)
    if n != npts: raise ValueError('npts must be integer')
    if n < 2: raise ValueError('npts must be >= 2')
    return np.cos(np.linspace(-np.pi, 0, n))


def chebinterpolate(func, deg, args=()):
    """The series of degree deg that agrees with func at the Chebyshev points of the first kind"""
    d = np.asarray(deg)
    if d.ndim > 0 or d.dtype.kind not in 'iu' or d.size == 0: raise TypeError('deg must be an int')
    deg = int(d.item())
    if deg < 0: raise ValueError('expected deg >= 0')
    x = chebpts1(deg + 1); c = np.dot(_F['cheb'].vander(x, deg).T, np.asarray(func(x, *args)))
    if c.ndim == 1: c = c.reshape(-1, 1); one = True
    else: one = False
    c = np.concatenate([c[:1] / (deg + 1), c[1:] / (0.5 * (deg + 1))]); return c.reshape(-1) if one else c


def _interpolate(cls, func, deg, domain=None, args=()):
    """The series of degree deg that agrees with func at the Chebyshev points of domain"""
    domain = cls.domain if domain is None else domain
    from .polyutils import mapdomain
    return cls(chebinterpolate(lambda x: func(mapdomain(x, cls.window, domain), *args), deg), domain=domain)


Chebyshev.interpolate = classmethod(_interpolate)  # noqa: F821
