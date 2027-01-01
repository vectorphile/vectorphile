"""Robust measures of spread (statsmodels.robust.scale)"""
import math

import vectorphile.numpy as np
from vectorphile.scipy import stats as _st

from ..tools.tools import asfloat
from . import norms

__all__ = ['mad', 'iqr', 'qn_scale', 'scale_tau', 'Huber', 'huber', 'HuberScale', 'hubers_scale']

_Q75 = float(_st.norm.ppf(0.75))


def mad(a, c=_Q75, axis=0, center=np.median):
    """The median absolute deviation, scaled so that it estimates the standard deviation of normal data"""
    a = asfloat(a)
    if a.size == 0: return math.nan if a.ndim <= 1 else np.full([s for i, s in enumerate(a.shape) if i != axis], math.nan)
    mid = np.expand_dims(center(a, axis=axis), axis) if callable(center) else float(center)
    out = np.median(np.abs(a - mid) / c, axis=axis)
    return float(out) if np.ndim(out) == 0 else out


def iqr(a, c=float(_st.norm.ppf(0.75)) - float(_st.norm.ppf(0.25)), axis=0):
    """The interquartile range, scaled to estimate the standard deviation of normal data"""
    a = asfloat(a)
    if a.size == 0: return math.nan
    q = np.quantile(a, [0.25, 0.75], axis=axis); out = (q[1] - q[0]) / c
    return float(out) if np.ndim(out) == 0 else out


def qn_scale(a, c=1 / (math.sqrt(2) * float(_st.norm.ppf(5 / 8))), axis=0):
    """Rousseeuw and Croux's Qn: an order statistic of the distances between all pairs"""
    a = asfloat(a)
    def one(v):
        n = v.shape[0]
        if n == 0: return math.nan
        h = n // 2 + 1; k = h * (h - 1) // 2; i, j = np.triu_indices(n, 1)
        return c * float(np.sort(np.abs(v[i.tolist()] - v[j.tolist()]))[k - 1])
    return one(a) if a.ndim == 1 else np.apply_along_axis(one, axis, a)


class Huber:
    """Huber's proposal 2: center and spread estimated together"""
    def __init__(self, c=1.5, tol=1.0e-08, maxiter=30, norm=None):
        self.c, self.maxiter, self.tol, self.norm = c, maxiter, tol, norm
        tmp = 2 * float(_st.norm.cdf(c)) - 1; self.gamma = tmp + c ** 2 * (1 - tmp) - 2 * c * float(_st.norm.pdf(c))

    def __call__(self, a, mu=None, initscale=None, axis=0):
        """(center, scale) along an axis; with mu given only the scale is estimated around it"""
        a = asfloat(a); est_mu = mu is None; n = a.shape[axis] - 1 if est_mu else a.shape[axis]
        lift = lambda v: np.expand_dims(asfloat(v), axis) if np.ndim(v) == a.ndim - 1 else asfloat(v)          # noqa: E731
        mu = lift(np.median(a, axis=axis) if est_mu else mu); scale = lift(mad(a, axis=axis) if initscale is None else initscale)
        for _ in range(self.maxiter):
            if not est_mu: nmu = mu
            elif self.norm is None: nmu = lift(np.sum(np.clip(a, mu - self.c * scale, mu + self.c * scale), axis) / a.shape[axis])
            else: nmu = lift(norms.estimate_location(a, scale, self.norm, axis, mu, self.maxiter, self.tol))
            subset = np.abs((a - mu) / scale) <= self.c
            nscale = lift(np.sqrt(np.sum(np.where(subset, (a - nmu) ** 2, (scale * self.c) ** 2 + 0.0 * a), axis) / (n * self.gamma)))
            if bool(np.all(np.abs(scale - nscale) <= nscale * self.tol)) and bool(np.all(np.abs(mu - nmu) <= nscale * self.tol)):
                out = (np.squeeze(nmu), np.squeeze(nscale)); return tuple(float(v) if np.ndim(v) == 0 else v for v in out)
            mu, scale = nmu, nscale
        raise ValueError('joint estimation of location and scale failed to converge in %d iterations' % self.maxiter)


huber = Huber()


class HuberScale:
    """Huber's scale for a robust regression: scale_est=HuberScale() in RLM.fit"""
    def __init__(self, d=2.5, tol=1e-08, maxiter=30): self.d, self.tol, self.maxiter = d, tol, maxiter

    def __call__(self, df_resid, nobs, resid):
        resid = asfloat(resid); d = self.d; h = df_resid / nobs * (d ** 2 + (1 - d ** 2) * float(_st.norm.cdf(d)) - 0.5 - d / math.sqrt(2 * math.pi) * math.exp(-0.5 * d ** 2))
        chi = lambda s: np.where(np.abs(resid / s) < d, (resid / s) ** 2 / 2, d ** 2 / 2)          # noqa: E731
        history = [math.inf, float(mad(resid))]; niter = 1
        while abs(history[niter - 1] - history[niter]) > self.tol and niter < self.maxiter:
            history.append(math.sqrt(1 / (nobs * h) * float(np.sum(chi(history[-1]))) * history[-1] ** 2)); niter += 1
        return history[-1]


def scale_tau(data, cm=4.5, cs=3, weight_mean=None, weight_scale=None, normalize=True, ddof=0):
    """Maronna and Zamar's tau: a weighted mean and a winsorized spread, down the first axis"""
    x = asfloat(data); nobs = x.shape[0]; med = np.median(x, 0); xdm = x - med; mad_x = np.median(np.abs(xdm), 0)
    weight_mean = (lambda v, c: (1 - (v / c) ** 2) ** 2 * (np.abs(v) <= c)) if weight_mean is None else weight_mean
    weight_scale = (lambda v, c: np.minimum(v ** 2, c ** 2)) if weight_scale is None else weight_scale
    wm = weight_mean(xdm / mad_x, cm); mean = np.sum(wm * x, 0) / np.sum(wm, 0); var = mad_x ** 2 * np.sum(weight_scale((x - mean) / mad_x, cs), 0) / (nobs - ddof); cf = 1.0
    if normalize: c = cs * _Q75; cf = 2 * ((1 - c ** 2) * float(_st.norm.cdf(c)) - c * float(_st.norm.pdf(c)) + c ** 2) - 1
    out = (mean, np.sqrt(var / cf)); return tuple(float(v) if np.ndim(v) == 0 else v for v in out)


hubers_scale = HuberScale()
