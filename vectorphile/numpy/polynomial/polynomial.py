"""numpy.polynomial.polynomial: series in powers of x, lowest first."""
import vectorphile.numpy as np
from ._series import module as _module

__all__ = _module('poly', globals()) + ['polyvalfromroots']


def polyvalfromroots(x, r, tensor=True):
    """The product of (x - r) over the roots r"""
    r = np.array(r, ndmin=1)
    if r.dtype.kind in 'biu': r = r.astype('float64')
    if isinstance(x, (tuple, list)): x = np.asarray(x)
    nd = getattr(x, 'ndim', 0)
    if nd:
        if tensor: r = r.reshape(r.shape + (1,) * nd)
        elif nd >= r.ndim: raise ValueError('x.ndim must be < r.ndim when tensor == False')
    return np.prod(x - r, axis=0)
