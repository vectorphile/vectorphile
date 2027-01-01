"""numpy.polynomial.laguerre: series of Laguerre polynomials."""
import math  # noqa: F401

import vectorphile.numpy as np  # noqa: F401
from ._series import FAMILIES as _F, module as _module

__all__ = _module('lag', globals()) + ['laggauss', 'lagweight']


def laggauss(deg):
    """Points and weights of the Gauss quadrature with deg points"""
    return _F['lag'].gauss(deg, 1.0, False)


def lagweight(x):
    """The weight function: exp(-x)"""
    return np.exp(-x)
