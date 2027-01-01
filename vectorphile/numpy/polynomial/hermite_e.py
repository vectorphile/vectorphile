"""numpy.polynomial.hermite_e: series of Hermite polynomials (probabilists')."""
import math  # noqa: F401

import vectorphile.numpy as np  # noqa: F401
from ._series import FAMILIES as _F, module as _module

__all__ = _module('herme', globals()) + ['hermegauss', 'hermeweight']


def hermegauss(deg):
    """Points and weights of the Gauss quadrature with deg points"""
    return _F['herme'].gauss(deg, math.sqrt(2 * math.pi), True)


def hermeweight(x):
    """The weight function: exp(-x^2 / 2)"""
    return np.exp(-.5 * x ** 2)
