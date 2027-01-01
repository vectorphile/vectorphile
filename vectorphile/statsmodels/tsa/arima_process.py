"""ARMA processes in theory: autocovariances, impulse responses, roots and samples (statsmodels.tsa.arima_process)"""
import math

import vectorphile.numpy as np
from vectorphile.scipy import linalg as _la
from vectorphile.scipy import signal as _sig
from vectorphile.scipy.special import gammaln

from ..tools.tools import asfloat

__all__ = ['arma_acf', 'arma_acovf', 'arma_generate_sample', 'arma_impulse_response', 'arma2ar', 'arma2ma', 'deconvolve', 'lpol2index', 'index2lpol', 'arma_pacf', 'arma_periodogram', 'lpol_fima', 'lpol_fiar',
           'lpol_sdiff', 'ArmaProcess']

NONSTATIONARY_ERROR = 'The model\'s autoregressive parameters (ar) indicate that the process is non-stationary. arma_acovf can only be used with stationary processes.'


def _poly(x, name):
    x = asfloat(x if x is not None else [1.0]).reshape(-1)
    if x.shape[0] == 0: raise ValueError('%s must not be empty' % name)
    return x


def arma_generate_sample(ar, ma, nsample, scale=1, distrvs=None, axis=0, burnin=0):
    """A sample of the ARMA process with lag polynomials ar and ma (both start with 1; ar holds the negated coefficients)"""
    distrvs = np.random.standard_normal if distrvs is None else distrvs
    size = list(nsample) if isinstance(nsample, (tuple, list)) else [int(nsample)]
    size[axis] += burnin
    eta = scale * asfloat(distrvs(size=tuple(size))); ar, ma = _poly(ar, 'ar'), _poly(ma, 'ma')
    out = _sig.lfilter(ma, ar, eta) if eta.ndim == 1 else np.apply_along_axis(lambda v: _sig.lfilter(ma, ar, v), axis, eta)
    return np.take(out, np.arange(burnin, out.shape[axis]), axis=axis) if burnin else out


def arma_impulse_response(ar, ma, leads=100):
    """The first leads weights of the pure moving-average form: what one shock does over time"""
    impulse = np.zeros(int(leads)); impulse[0] = 1.0
    return _sig.lfilter(_poly(ma, 'ma'), _poly(ar, 'ar'), impulse)


def arma2ma(ar, ma, lags=100): return arma_impulse_response(ar, ma, leads=lags)
def arma2ar(ar, ma, lags=100): return arma_impulse_response(ma, ar, leads=lags)


def arma_acovf(ar, ma, nobs=10, sigma2=1, dtype=None):
    """The theoretical autocovariances of a stationary ARMA process"""
    ar, ma = _poly(ar, 'ar'), _poly(ma, 'ma'); p, q = ar.shape[0] - 1, ma.shape[0] - 1; m = max(p, q) + 1
    if sigma2 < 0: raise ValueError('Must have positive innovation variance.')
    if p > 0 and bool(np.any(np.abs(np.roots(ar[::-1])) <= 1.0)): raise ValueError(NONSTATIONARY_ERROR)
    psi = arma2ma(ar, ma, lags=m).tolist(); a, b = ar.tolist() + [0.0] * (m - p - 1), ma.tolist()
    A = [[0.0] * m for _ in range(m)]; rhs = [0.0] * m
    for k in range(m):
        for j in range(k + 1): A[k][j] = a[k - j]
        for j in range(1, m - k): A[k][j] += a[k + j]
        rhs[k] = sigma2 * sum(b[k + i] * psi[i] for i in range(max(q + 1 - k, 0)))
    first = np.linalg.solve(np.asarray(A), np.asarray(rhs)).tolist(); out = first[:] + [0.0] * max(nobs - m, 0)
    for k in range(m, nobs): out[k] = -sum(a[j] * out[k - j] for j in range(1, p + 1))
    return np.asarray(out[:nobs], dtype='float64')


def arma_acf(ar, ma, lags=10):
    acovf = arma_acovf(ar, ma, lags)
    return acovf / acovf[0]


def arma_pacf(ar, ma, lags=10):
    """The theoretical partial autocorrelations, from the Yule-Walker equations of each order"""
    out = np.zeros(lags); acov = arma_acf(ar, ma, lags=lags + 1); out[0] = 1.0
    for k in range(2, lags + 1):
        r = acov[:k]; out[k - 1] = float(np.linalg.solve(_la.toeplitz(r[:-1]), r[1:])[-1])
    return out


def arma_periodogram(ar, ma, worN=None, whole=0):
    """The spectral density of the process at worN frequencies: (frequencies, density)"""
    w, h = _sig.freqz(_poly(ma, 'ma'), _poly(ar, 'ar'), worN=worN, whole=bool(whole))
    sd = np.abs(h) ** 2 / math.sqrt(2 * math.pi)
    if bool(np.any(np.isnan(h))): raise ValueError('The periodogram could not be computed: the autoregressive polynomial has a root on the unit circle')
    return w, sd


def deconvolve(num, den, n=None):
    """The first n terms of num / den as a power series, and the remainder"""
    num, den = np.atleast_1d(asfloat(num)), np.atleast_1d(asfloat(den)); N, D = num.shape[0], den.shape[0]
    if D > N and n is None: return np.asarray([]), num
    n = N - D + 1 if n is None else n
    impulse = np.zeros(n); impulse[0] = 1.0
    quot = _sig.lfilter(num, den, impulse); num_approx = np.convolve(den, quot, mode='full')
    if num.shape[0] < num_approx.shape[0]: num = np.concatenate([num, np.zeros(num_approx.shape[0] - num.shape[0])])
    return quot, num - num_approx


def lpol2index(ar):
    """The nonzero coefficients of a lag polynomial and where they are"""
    ar = asfloat(ar).reshape(-1); index = np.nonzero(ar)[0]
    return ar[index], index


def index2lpol(coeffs, index):
    n = int(max(index)); ar = np.zeros(n + 1); ar[np.asarray(index)] = asfloat(coeffs)
    return ar


def lpol_fima(d, n=20):
    """The moving-average weights of fractional integration of order d"""
    j = np.arange(float(n))
    return np.exp(gammaln(d + j) - gammaln(j + 1) - gammaln(d))


def lpol_fiar(d, n=20):
    j = np.arange(float(n)); ar = -np.exp(gammaln(-d + j) - gammaln(j + 1) - gammaln(-d)); ar[0] = 1.0
    return ar


def lpol_sdiff(s): return [1] + [0] * (s - 1) + [-1]


class ArmaProcess:
    """An ARMA process given by its two lag polynomials, ar = [1, -phi1, ...] and ma = [1, theta1, ...]"""

    def __init__(self, ar=None, ma=None, nobs=100):
        self.ar, self.ma = _poly(ar, 'ar'), _poly(ma, 'ma'); self.arcoefs, self.macoefs, self.nobs = -self.ar[1:], self.ma[1:], nobs
        self.arpoly, self.mapoly = np.polynomial.Polynomial(self.ar), np.polynomial.Polynomial(self.ma)

    @classmethod
    def from_roots(cls, maroots=None, arroots=None, nobs=100):
        """The process whose lag polynomials have these roots"""
        def poly(roots):
            if roots is None or len(roots) == 0: return np.ones(1)
            c = np.real(np.poly(np.asarray(roots)))[::-1]
            return c / c[0]
        return cls(poly(arroots), poly(maroots), nobs=nobs)

    @classmethod
    def from_coeffs(cls, arcoefs=None, macoefs=None, nobs=100):
        """From the coefficients as a fitted model reports them: y[t] = arcoefs[0] y[t-1] + ... + e[t] + macoefs[0] e[t-1] + ..."""
        ar = np.concatenate([np.ones(1), -asfloat(arcoefs).reshape(-1)]) if arcoefs is not None and len(arcoefs) else np.ones(1)
        ma = np.concatenate([np.ones(1), asfloat(macoefs).reshape(-1)]) if macoefs is not None and len(macoefs) else np.ones(1)
        return cls(ar, ma, nobs=nobs)

    @classmethod
    def from_estimation(cls, model_results, nobs=None):
        nobs = nobs or int(model_results.nobs)
        return cls(np.asarray(model_results.polynomial_reduced_ar), np.asarray(model_results.polynomial_reduced_ma), nobs=nobs)

    def __mul__(self, oth):
        if isinstance(oth, ArmaProcess): ar, ma = np.convolve(self.ar, oth.ar), np.convolve(self.ma, oth.ma)
        else:
            try: ar, ma = np.convolve(self.ar, asfloat(oth[0])), np.convolve(self.ma, asfloat(oth[1]))
            except Exception as e: raise TypeError('Other type is not a valid type') from e
        return self.__class__(ar, ma, nobs=self.nobs)

    def __repr__(self): return 'ArmaProcess(%r, %r, nobs=%d) at %s' % (self.ar.tolist(), self.ma.tolist(), self.nobs, hex(id(self)))
    def __str__(self): return 'ArmaProcess\nAR: %r\nMA: %r' % (self.ar.tolist(), self.ma.tolist())

    def acovf(self, nobs=None): return arma_acovf(self.ar, self.ma, nobs=nobs or self.nobs)
    def acf(self, lags=None): return arma_acf(self.ar, self.ma, lags=lags or self.nobs)
    def pacf(self, lags=None): return arma_pacf(self.ar, self.ma, lags=lags or self.nobs)
    def periodogram(self, nobs=None): return arma_periodogram(self.ar, self.ma, worN=nobs or self.nobs)
    def impulse_response(self, leads=None): return arma_impulse_response(self.ar, self.ma, leads=leads or self.nobs)
    def arma2ma(self, lags=None): return arma2ma(self.ar, self.ma, lags=lags or self.nobs)
    def arma2ar(self, lags=None): return arma2ar(self.ar, self.ma, lags=lags or self.nobs)

    @property
    def arroots(self): return np.roots(self.ar[::-1]) if self.ar.shape[0] > 1 else np.asarray([])
    @property
    def maroots(self): return np.roots(self.ma[::-1]) if self.ma.shape[0] > 1 else np.asarray([])
    @property
    def isstationary(self): return bool(np.all(np.abs(self.arroots) > 1.0))
    @property
    def isinvertible(self): return bool(np.all(np.abs(self.maroots) > 1.0))

    def invertroots(self, retnew=False):
        """Mirror the moving-average roots inside the unit circle to the outside, which leaves the autocorrelations unchanged"""
        pr = self.maroots; wasinvertible = bool(np.all(np.abs(pr) > 1.0))
        if not wasinvertible:
            pr = np.where(np.abs(pr) < 1, 1.0 / pr, pr); c = np.real(np.poly(pr))[::-1]; mainv = c / c[0]
        else: mainv = self.ma
        if retnew: return self.__class__(self.ar, mainv, nobs=self.nobs)
        return mainv, wasinvertible

    def generate_sample(self, nsample=100, scale=1.0, distrvs=None, axis=0, burnin=0):
        return arma_generate_sample(self.ar, self.ma, nsample, scale, distrvs, axis=axis, burnin=burnin)
