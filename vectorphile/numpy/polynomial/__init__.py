"""numpy.polynomial: series in powers, Chebyshev, Legendre, Hermite (both kinds) and Laguerre polynomials."""
from . import chebyshev, hermite, hermite_e, laguerre, legendre, polynomial, polyutils  # noqa: F401
from ._classes import STYLE as _STYLE
from .chebyshev import Chebyshev
from .hermite import Hermite
from .hermite_e import HermiteE
from .laguerre import Laguerre
from .legendre import Legendre
from .polynomial import Polynomial

__all__ = ['set_default_printstyle', 'polynomial', 'Polynomial', 'chebyshev', 'Chebyshev', 'legendre', 'Legendre', 'hermite', 'Hermite', 'hermite_e', 'HermiteE', 'laguerre', 'Laguerre']


def set_default_printstyle(style):
    """How str() writes a series: 'ascii' or 'unicode'"""
    if style not in ('ascii', 'unicode'): raise ValueError(f"Unsupported format string '{style}'. Valid options are 'ascii' and 'unicode'")
    _STYLE['unicode'] = style == 'unicode'
