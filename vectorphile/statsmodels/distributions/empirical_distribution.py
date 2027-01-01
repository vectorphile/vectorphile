"""Step functions and the empirical distribution function (statsmodels.distributions.empirical_distribution)"""
import math

import vectorphile.numpy as np

from ..tools.tools import asfloat

__all__ = ['StepFunction', 'ECDF', 'ECDFDiscrete', 'monotone_fn_inverter']


class StepFunction:
    """A function that is constant between the points x: y[i] from x[i] on (side='left' makes the step after x[i], 'right' at it)"""

    def __init__(self, x, y, ival=0.0, sorted=False, side='left'):
        if side.lower() not in ('right', 'left'): raise ValueError("side can take the values 'right' or 'left'")
        self.side = side.lower(); _x, _y = asfloat(x), asfloat(y)
        if _x.shape != _y.shape: raise ValueError('x and y do not have the same shape')
        if _x.ndim != 1: raise ValueError('x and y must be 1-dimensional')
        self.x = np.concatenate([np.asarray([-math.inf]), _x]); self.y = np.concatenate([np.asarray([float(ival)]), _y])
        if not sorted: order = np.argsort(self.x).tolist(); self.x, self.y = self.x[order], self.y[order]
        self.n = self.x.shape[0]

    def __call__(self, time):
        t = asfloat(time); idx = np.searchsorted(self.x, t.reshape(-1), self.side) - 1; out = self.y[idx.tolist()]
        return float(out[0]) if t.ndim == 0 else out.reshape(t.shape)


class ECDF(StepFunction):
    """The empirical distribution function of a sample: the share of values at or below each point"""
    def __init__(self, x, side='right'):
        x = np.sort(asfloat(x).reshape(-1)); n = x.shape[0]
        super().__init__(x, np.linspace(1.0 / n, 1, n), side=side, sorted=True)


class ECDFDiscrete(StepFunction):
    """The same for values that repeat: x with a frequency weight each, or the distinct values of x with their counts"""
    def __init__(self, x, freq_weights=None, side='right'):
        x = asfloat(x).reshape(-1)
        if freq_weights is None: x, w = np.unique(x, return_counts=True)
        else: w = asfloat(freq_weights).reshape(-1)
        if w.shape[0] != x.shape[0]: raise ValueError('freq_weights needs one weight for each value of x')
        total = float(np.sum(w))
        if not total > 0: raise ValueError('the weights must add up to more than zero')
        order = np.argsort(x).tolist()
        super().__init__(x[order], np.cumsum(w[order]) / total, side=side, sorted=True)


def monotone_fn_inverter(fn, x, vectorized=True, **keywords):
    """The inverse of an increasing function: straight lines through the points (fn(x), x)"""
    from vectorphile.scipy.interpolate import interp1d
    x = asfloat(x); y = fn(x, **keywords) if vectorized else np.asarray([fn(float(v), **keywords) for v in x.tolist()]); order = np.argsort(y).tolist()
    return interp1d(y[order], x[order])
