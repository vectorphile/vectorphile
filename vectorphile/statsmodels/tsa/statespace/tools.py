"""Helpers of the state-space models (statsmodels.tsa.statespace.tools)"""
import math

import vectorphile.numpy as np

from ...tools.tools import asfloat

__all__ = ['companion_matrix', 'diff', 'is_invertible', 'constrain_stationary_univariate', 'unconstrain_stationary_univariate', 'solve_discrete_lyapunov', 'prepare_trend_spec', 'prepare_trend_data', 'concat']


def companion_matrix(polynomial):
    """The companion matrix of a lag polynomial [1, c1, c2, ...] (or of its order as a whole number): first column -c1, -c2, ..., ones above the diagonal"""
    if isinstance(polynomial, (int, np.integer)):
        n = int(polynomial); out = np.zeros((n, n))
        for i in range(n - 1): out[i, i + 1] = 1.0
        return out
    p = asfloat(polynomial).reshape(-1).tolist(); n = len(p) - 1; out = np.zeros((n, n))
    for i in range(n):
        out[i, 0] = -p[i + 1] / p[0]
        if i < n - 1: out[i, i + 1] = 1.0
    return out


def diff(series, k_diff=1, k_seasonal_diff=None, seasonal_periods=1):
    """Seasonal differences first, then ordinary ones; the result is shorter by the values that were used up"""
    out = asfloat(series)
    for _ in range(int(k_seasonal_diff or 0)): out = out[seasonal_periods:] - out[:-seasonal_periods]
    for _ in range(int(k_diff)): out = out[1:] - out[:-1]
    return out


def concat(series, axis=0, allow_mix=False):
    return np.concatenate([asfloat(s) for s in series], axis=axis)


def is_invertible(polynomial, threshold=1 - 1e-10):
    """Whether every root of the lag polynomial [1, c1, ...] lies outside the unit circle"""
    p = asfloat(polynomial).reshape(-1)
    if p.shape[0] <= 1: return True
    eig = np.linalg.eigvals(companion_matrix(p))
    return bool(np.all(np.abs(eig) < threshold))


def _constrain(x):
    """Any real numbers to the coefficients of a stationary autoregression (Monahan 1984): partial autocorrelations first, then the Levinson recursion"""
    n = len(x); r = [v / math.sqrt(1 + v * v) for v in x]; prev = []
    for k in range(n):
        cur = [prev[i] + r[k] * prev[k - i - 1] for i in range(k)] + [r[k]]; prev = cur
    return [-v for v in prev]


def _unconstrain(c):
    n = len(c); y = [-v for v in c]
    r = [0.0] * n
    for k in range(n - 1, -1, -1):
        r[k] = y[k]
        if k > 0:
            den = 1 - y[k] * y[k]; y = [(y[i] - y[k] * y[k - i - 1]) / den for i in range(k)]
    return [v / math.sqrt(1 - v * v) for v in r]


def constrain_stationary_univariate(unconstrained):
    return np.asarray(_constrain(asfloat(unconstrained).reshape(-1).tolist()), dtype='float64')


def unconstrain_stationary_univariate(constrained):
    return np.asarray(_unconstrain(asfloat(constrained).reshape(-1).tolist()), dtype='float64')


def solve_discrete_lyapunov(a, q, complex_step=False):
    """X with a X a' - X + q = 0, by doubling: the covariance a stationary state settles at"""
    a, q = asfloat(a), asfloat(q); x = q.copy(); scale = float(np.max(np.abs(q))) or 1.0
    for _ in range(64):
        step = a @ x @ a.T; x = x + step; a = a @ a
        if float(np.max(np.abs(step))) <= 1e-17 * scale: break
    return x


def prepare_trend_spec(trend):
    """(polynomial, number of terms) of a trend given as 'n', 'c', 't', 'ct', 'ctt' or as a list such as [1, 0, 1] for a + c t**2"""
    if trend is None or trend == 'n': poly = [0]
    elif trend == 'c': poly = [1]
    elif trend == 't': poly = [0, 1]
    elif trend == 'ct': poly = [1, 1]
    elif trend == 'ctt': poly = [1, 1, 1]
    elif isinstance(trend, str): raise ValueError('Invalid trend method.')
    else: poly = [int(v) for v in trend]
    return np.asarray(poly, dtype='int64'), int(sum(1 for v in poly if v))


def prepare_trend_data(polynomial_trend, k_trend, nobs, offset=1):
    """One column per term of the trend: time 1, 2, ... (or from offset) to the powers with a nonzero entry"""
    t = np.arange(offset, nobs + offset, dtype='float64'); powers = [i for i, v in enumerate(np.asarray(polynomial_trend).tolist()) if v]
    if not powers: return np.zeros((nobs, 0))
    return np.column_stack([t ** k if k else np.ones(nobs) for k in powers])
