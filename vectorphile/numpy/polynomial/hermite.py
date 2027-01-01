"""numpy.polynomial.hermite: series of Hermite polynomials (physicists')."""
import math  # noqa: F401

import vectorphile.numpy as np  # noqa: F401
from ._series import FAMILIES as _F, module as _module

__all__ = _module('herm', globals()) + ['hermgauss', 'hermweight']


def hermgauss(deg):
    """Points and weights of the Gauss quadrature with deg points"""
    return _F['herm'].gauss(deg, math.sqrt(math.pi), True)


def hermweight(x):
    """The weight function: exp(-x^2)"""
    return np.exp(-x ** 2)
