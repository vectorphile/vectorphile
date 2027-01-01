"""Interpolation and splines, with the names of scipy.interpolate: smooth curves and surfaces through (or close to) given points"""
from vectorphile.interpolate import _bspline, _fitpack, _poly, _rational, _scatter
from vectorphile.interpolate._bspline import *      # noqa: F401,F403
from vectorphile.interpolate._fitpack import *      # noqa: F401,F403
from vectorphile.interpolate._poly import *         # noqa: F401,F403
from vectorphile.interpolate._rational import *     # noqa: F401,F403
from vectorphile.interpolate._scatter import *      # noqa: F401,F403


def interp2d(*args, **kwargs):
    """Taken out of SciPy too: its results depended on the order of the points"""
    raise NotImplementedError('interp2d is gone: use RectBivariateSpline or RegularGridInterpolator for values on a grid, and griddata or CloughTocher2DInterpolator for points anywhere')


def lerp(x, xp, fp, left=None, right=None):
    """Straight lines between the points; outside, the value at the end"""
    from vectorphile import numpy as np
    return np.interp(x, xp, fp, left, right)


__all__ = sorted({*_bspline.__all__, *_fitpack.__all__, *_poly.__all__, *_rational.__all__, *_scatter.__all__, 'interp2d', 'lerp'})
