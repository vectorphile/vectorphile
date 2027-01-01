"""numpy.polynomial.legendre: series of Legendre polynomials."""
import math  # noqa: F401

import vectorphile.numpy as np  # noqa: F401
from ._series import FAMILIES as _F, module as _module

__all__ = _module('leg', globals()) + ['leggauss', 'legweight']


def leggauss(deg):
    """Points and weights of the Gauss quadrature with deg points"""
    return _F['leg'].gauss(deg, 2.0, True)


def legweight(x):
    """The weight function: 1"""
    return x * 0.0 + 1.0
