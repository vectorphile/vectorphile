"""Tests on residuals: Durbin-Watson, Jarque-Bera, omnibus; robust skewness and kurtosis (statsmodels.stats.stattools)"""
import math

import vectorphile.numpy as np
from vectorphile.scipy import stats as _st

from ..tools.tools import asfloat


def durbin_watson(resids, axis=0):
    """Near 2 for no serial correlation, towards 0 for positive and towards 4 for negative correlation"""
    r = asfloat(resids); d = np.diff(r, 1, axis=axis)
    return np.sum(d ** 2, axis=axis) / np.sum(r ** 2, axis=axis)


def _skew_kurt(x, axis=0):
    m = np.mean(x, axis=axis, keepdims=True); d = x - m; m2, m3, m4 = np.mean(d ** 2, axis=axis), np.mean(d ** 3, axis=axis), np.mean(d ** 4, axis=axis)
    return m3 / m2 ** 1.5, m4 / m2 ** 2


def jarque_bera(resids, axis=0):
    """(the statistic, its p-value, the skewness, the kurtosis)"""
    r = asfloat(resids)
    if r.shape[axis] < 2: raise ValueError('resids must contain at least 2 elements')
    skew, kurt = _skew_kurt(r, axis); n = r.shape[axis]; jb = (n / 6.0) * (skew ** 2 + 0.25 * (kurt - 3) ** 2)
    return jb, _st.chi2.sf(jb, 2), skew, kurt


def omni_normtest(resids, axis=0):
    """D'Agostino and Pearson's test of normality: (the statistic, its p-value)"""
    r = asfloat(resids); n = r.shape[axis]
    if n < 8: raise ValueError('omni_normtest is not valid with less than 8 observations; %i samples were given.' % n)
    s, p = _st.normaltest(r, axis=axis)
    return s, p


def robust_skewness(y, axis=0):
    """Four measures of skewness: the standard one, from quartiles, from tails, and the mean-median difference"""
    y = asfloat(y)
    if axis is None: y = y.reshape(-1); axis = 0
    mu = np.mean(y, axis=axis, keepdims=True); d = y - mu
    sk1 = np.mean(d ** 3, axis=axis) / np.mean(d ** 2, axis=axis) ** 1.5
    q1, q2, q3 = np.percentile(y, [25.0, 50.0, 75.0], axis=axis)
    sk2 = (q1 + q3 - 2.0 * q2) / (q3 - q1)
    med = np.expand_dims(q2, axis)
    sk3 = (np.squeeze(mu, axis) - q2) / np.mean(np.abs(y - med), axis=axis)
    sk4 = (np.squeeze(mu, axis) - q2) / np.std(y, axis=axis)
    return sk1, sk2, sk3, sk4


def _kr3(y, alpha=5.0, beta=50.0):
    perc = (alpha, 100.0 - alpha, beta, 100.0 - beta); la, ua, lb, ub = np.percentile(y, perc).tolist()
    return (float(np.mean(y[y > ua])) - float(np.mean(y[y < la]))) / (float(np.mean(y[y > ub])) - float(np.mean(y[y < lb])))


def expected_robust_kurtosis(ab=(5.0, 50.0), dg=(2.5, 25.0)):
    """What the four kurtosis measures are for a normal distribution"""
    alpha, beta = ab; delta, gamma = dg; ppf, pdf = _st.norm.ppf, _st.norm.pdf
    q1, q2, q3, q5, q6, q7 = [float(v) for v in ppf(np.asarray([1, 2, 3, 5, 6, 7]) / 8.0).tolist()]
    out = [3.0, ((q7 - q5) + (q3 - q1)) / (q6 - q2)]
    qa, qb = float(ppf(alpha / 100.0)), float(ppf(beta / 100.0))
    out.append((2 * float(pdf(qa)) / (alpha / 100.0)) / (2 * float(pdf(qb)) / (beta / 100.0)))
    out.append(-2.0 * float(ppf(delta / 100.0)) / (-2.0 * float(ppf(gamma / 100.0))))
    return np.asarray(out)


def robust_kurtosis(y, axis=0, ab=(5.0, 50.0), dg=(2.5, 25.0), excess=True):
    """Four measures of kurtosis: the standard one, from octiles, from tail means, and from tail quantiles"""
    y = asfloat(y)
    if axis is None or (y.squeeze().ndim == 1 and y.ndim != 1): y = y.reshape(-1); axis = 0
    alpha, beta = ab; delta, gamma = dg
    perc = (12.5, 25.0, 37.5, 62.5, 75.0, 87.5, delta, 100.0 - delta, gamma, 100.0 - gamma)
    e1, e2, e3, e5, e6, e7, fd, f1md, fg, f1mg = np.percentile(y, perc, axis=axis)
    expected = expected_robust_kurtosis(ab, dg) if excess else np.zeros(4)
    mu = np.mean(y, axis=axis, keepdims=True); d = y - mu
    kr1 = np.mean(d ** 4, axis=axis) / np.mean(d ** 2, axis=axis) ** 2 - float(expected[0])
    kr2 = ((e7 - e5) + (e3 - e1)) / (e6 - e2) - float(expected[1])
    if y.ndim == 1: kr3 = _kr3(y, alpha, beta)
    else: kr3 = np.asarray([_kr3(np.take(y, i, axis=1 - axis) if y.ndim == 2 else y, alpha, beta) for i in range(y.shape[1 - axis])])
    kr3 = kr3 - float(expected[2])
    kr4 = (f1md - fd) / (f1mg - fg) - float(expected[3])
    return kr1, kr2, kr3, kr4


def _medcouple_1d(y):
    y = np.sort(asfloat(y).reshape(-1)); n = y.shape[0]
    med = float(y[(n - 1) // 2]) if n % 2 == 1 else (float(y[n // 2 - 1]) + float(y[n // 2])) / 2
    z = y - med; lower, upper = z[z <= 0.0], z[z >= 0.0]
    up, lo = upper[:, None], lower[None, :]; spread = up - lo; both_zero = (up == 0.0) & (lo == 0.0)
    h = np.where(both_zero, 0.0, (up + lo) / np.where(both_zero, 1.0, spread))
    ties = int(np.sum(lower == 0.0))
    if ties:             # values equal to the median: -1 above the anti-diagonal of their block, 0 on it, 1 below
        i, j = np.arange(ties)[:, None], np.arange(ties)[None, :]
        h[:ties, lower.shape[0] - ties:] = np.sign(i + j - (ties - 1)).astype('float64')
    return float(np.median(h))


def medcouple(y, axis=0):
    """A robust measure of skewness between -1 and 1"""
    y = asfloat(y)
    if axis is None: return _medcouple_1d(y.reshape(-1))
    if y.ndim == 1: return _medcouple_1d(y)
    moved = np.moveaxis(y, axis, -1); flat = moved.reshape(-1, moved.shape[-1])
    return np.asarray([_medcouple_1d(flat[i]) for i in range(flat.shape[0])]).reshape(moved.shape[:-1])
