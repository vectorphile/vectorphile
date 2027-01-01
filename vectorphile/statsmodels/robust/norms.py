"""The functions that replace the square in robust estimation (statsmodels.robust.norms)

Each norm has rho (what is minimized), psi (its derivative), weights (psi(z) / z, the weight in iterated least squares) and
psi_deriv.
"""
import math

import vectorphile.numpy as np

from ..tools.tools import asfloat

__all__ = ['RobustNorm', 'LeastSquares', 'HuberT', 'RamsayE', 'AndrewWave', 'TrimmedMean', 'Hampel', 'TukeyBiweight', 'TukeyQuartic', 'StudentT', 'MQuantileNorm', 'estimate_location']


class RobustNorm:
    continuous = 1
    def rho(self, z): raise NotImplementedError
    def psi(self, z): raise NotImplementedError
    def weights(self, z): raise NotImplementedError
    def psi_deriv(self, z): raise NotImplementedError
    def __call__(self, z): return self.rho(z)


class LeastSquares(RobustNorm):
    """Ordinary least squares as a norm: nothing is downweighted"""
    def rho(self, z): return asfloat(z) ** 2 * 0.5
    def psi(self, z): return asfloat(z)
    def weights(self, z): return np.ones(asfloat(z).shape)
    def psi_deriv(self, z): return np.ones(asfloat(z).shape)


class HuberT(RobustNorm):
    """Huber's T: squares up to t, straight lines beyond"""
    def __init__(self, t=1.345): self.t = t
    def _subset(self, z): return np.abs(asfloat(z)) <= self.t
    def rho(self, z): z = asfloat(z); test = self._subset(z); return np.where(test, 0.5 * z ** 2, np.abs(z) * self.t - 0.5 * self.t ** 2)
    def psi(self, z): z = asfloat(z); test = self._subset(z); return np.where(test, z, self.t * np.sign(z))
    def weights(self, z): z = asfloat(z); test = self._subset(z); return np.where(test, 1.0, self.t / np.where(test, 1.0, np.abs(z)))
    def psi_deriv(self, z): return self._subset(z).astype('float64')


class RamsayE(RobustNorm):
    """Ramsay's Ea: weights that fall off exponentially"""
    def __init__(self, a=0.3): self.a = a
    def rho(self, z): z = asfloat(z); return (1 - np.exp(-self.a * np.abs(z)) * (1 + self.a * np.abs(z))) / self.a ** 2
    def psi(self, z): z = asfloat(z); return z * np.exp(-self.a * np.abs(z))
    def weights(self, z): return np.exp(-self.a * np.abs(asfloat(z)))
    def psi_deriv(self, z): z = asfloat(z); x = np.exp(-self.a * np.abs(z)); return x + z * (-self.a * x * np.sign(z))


class AndrewWave(RobustNorm):
    """Andrew's wave: a sine up to a * pi, nothing beyond"""
    def __init__(self, a=1.339): self.a = a
    def _subset(self, z): return np.abs(asfloat(z)) <= self.a * math.pi
    def rho(self, z): z = asfloat(z); a = self.a; return np.where(self._subset(z), a ** 2 * (1 - np.cos(z / a)), 2 * a ** 2)
    def psi(self, z): z = asfloat(z); return np.where(self._subset(z), self.a * np.sin(z / self.a), 0.0)
    def weights(self, z):
        z = asfloat(z); ratio = z / self.a; small = np.abs(ratio) < 2.220446049250313e-16
        return np.where(self._subset(z), np.where(small, 1.0, np.sin(ratio) / np.where(small, 1.0, ratio)), 0.0)
    def psi_deriv(self, z): z = asfloat(z); return np.where(self._subset(z), np.cos(z / self.a), 0.0)


class TrimmedMean(RobustNorm):
    """Least squares on the values within c, nothing for the rest"""
    def __init__(self, c=2.0): self.c = c
    def _subset(self, z): return np.abs(asfloat(z)) <= self.c
    def rho(self, z): z = asfloat(z); return np.where(self._subset(z), z ** 2 * 0.5, 0.5 * self.c ** 2)
    def psi(self, z): z = asfloat(z); return np.where(self._subset(z), z, 0.0)
    def weights(self, z): return self._subset(z).astype('float64')
    def psi_deriv(self, z): return self._subset(z).astype('float64')


class Hampel(RobustNorm):
    """Hampel's three-part function: linear to a, flat to b, falling to zero at c"""
    def __init__(self, a=2.0, b=4.0, c=8.0): self.a, self.b, self.c = a, b, c
    def _subset(self, z): z = np.abs(asfloat(z)); return z <= self.a, (z <= self.b) & (z > self.a), (z <= self.c) & (z > self.b)
    def rho(self, z):
        z = np.abs(asfloat(z)); a, b, c = self.a, self.b, self.c; t1, t2, t3 = self._subset(z); t34 = ~(t1 | t2)
        dt = a * (b - a / 2.0); third = dt + a * ((c - b) ** 2 - (c - z) ** 2) / (2 * (c - b)) if c != b else dt
        out = np.where(t1, z ** 2 * 0.5, np.where(t2, a * z - a ** 2 * 0.5, np.where(t3, third, a * (b + c - a) * 0.5)))
        return out
    def psi(self, z):
        z = asfloat(z); a, b, c = self.a, self.b, self.c; t1, t2, t3 = self._subset(z); s = np.sign(z); az = np.abs(z)
        return np.where(t1, z, np.where(t2, a * s, np.where(t3, a * s * (c - az) / (c - b), 0.0)))
    def weights(self, z):
        z = asfloat(z); a, b, c = self.a, self.b, self.c; t1, t2, t3 = self._subset(z); az = np.where(np.abs(z) == 0, 1.0, np.abs(z))
        return np.where(t1, 1.0, np.where(t2, a / az, np.where(t3, a * (c - az) / (az * (c - b)), 0.0)))
    def psi_deriv(self, z):
        z = asfloat(z); t1, _, t3 = self._subset(z)
        return np.where(t1, 1.0, np.where(t3, -self.a / (self.c - self.b), 0.0))


class TukeyBiweight(RobustNorm):
    """Tukey's biweight (bisquare): weights (1 - (z/c)**2)**2 inside c, nothing outside"""
    def __init__(self, c=4.685): self.c = c
    def _subset(self, z): return np.abs(asfloat(z)) <= self.c
    def rho(self, z): z = asfloat(z); factor = self.c ** 2 / 6.0; return -(1 - (z / self.c) ** 2) ** 3 * self._subset(z) * factor + factor
    def psi(self, z): z = asfloat(z); return z * (1 - (z / self.c) ** 2) ** 2 * self._subset(z)
    def weights(self, z): z = asfloat(z); return (1 - (z / self.c) ** 2) ** 2 * self._subset(z)
    def psi_deriv(self, z): z = asfloat(z); u = 1 - (z / self.c) ** 2; return self._subset(z) * (u ** 2 - (4 * z ** 2 / self.c ** 2) * u)


class TukeyQuartic(RobustNorm):
    """Tukey's biweight with the power k in place of 2: weights (1 - (z/c)**k)**2 inside c"""
    continuous, redescending = 2, 'hard'
    def __init__(self, c=3.61752, k=4): self.c, self.k = c, k
    def _subset(self, z): return np.abs(asfloat(z)) <= self.c
    def max_rho(self): return self.rho(self.c)
    def rho(self, z):
        z = asfloat(z); c, k = self.c, self.k; x = z / c; rhoc = 0.5 * c ** 2 * (1 - 4 / (k + 2) + 1 / (k + 1))
        return np.where(self._subset(z), 0.5 * z ** 2 * (1 - 4 / (k + 2) * x ** k + 1 / (k + 1) * x ** (2 * k)), rhoc)
    def psi(self, z): z = asfloat(z); return z * (1 - (z / self.c) ** self.k) ** 2 * self._subset(z)
    def weights(self, z): z = asfloat(z); return (1 - (z / self.c) ** self.k) ** 2 * self._subset(z)
    def psi_deriv(self, z): z = asfloat(z); x = z / self.c; k = self.k; return self._subset(z) * (1 - x ** k) * (1 - (2 * k + 1) * x ** k)


class StudentT(RobustNorm):
    """The norm of a t distribution with df degrees of freedom: weights that fall off slowly and never reach zero"""
    continuous, redescending = 2, 'soft'
    def __init__(self, c=2.3849, df=4): self.c, self.df = c, df
    def max_rho(self): return math.inf
    def rho(self, z): z = asfloat(z); c, df = self.c, self.df; return (c ** 2 * df / 2.0) * np.log(df + (z / c) ** 2) - ((c ** 2 * df / 2.0) * math.log(df) if df != 0 else 0)
    def psi(self, z): z = asfloat(z); return z * self.df / (self.df + (z / self.c) ** 2)
    def weights(self, z): z = asfloat(z); return self.df / (self.df + (z / self.c) ** 2)
    def psi_deriv(self, z): x = asfloat(z) / self.c; df = self.df; return -2 * df * x ** 2 / (df + x ** 2) ** 2 + df / (df + x ** 2)


class MQuantileNorm(RobustNorm):
    """Any norm made lopsided: negative values weigh 1 - q and the others q, which estimates the q-th M-quantile"""
    def __init__(self, q, base_norm): self.q, self.base_norm = q, base_norm
    def _get_q(self, z): return np.where(asfloat(z) < 0, 1 - self.q, self.q)
    def rho(self, z): return self._get_q(z) * self.base_norm.rho(z)
    def psi(self, z): return self._get_q(z) * self.base_norm.psi(z)
    def weights(self, z): return self._get_q(z) * self.base_norm.weights(z)
    def psi_deriv(self, z): return self._get_q(z) * self.base_norm.psi_deriv(z)


def estimate_location(a, scale, norm=None, axis=0, initial=None, maxiter=30, tol=1e-06):
    """A robust center of a for a given scale, by iterating the weighted mean"""
    norm = HuberT() if norm is None else norm; a = asfloat(a); mu = np.median(a, axis) if initial is None else initial
    for _ in range(maxiter):
        w = norm.weights((a - mu) / scale); denom = np.sum(w, axis)
        if bool(np.any(denom <= 0)): return mu
        nmu = np.sum(w * a, axis) / denom
        if bool(np.all(np.abs(mu - nmu) < scale * tol)): return nmu
        mu = nmu
    raise ValueError('location estimator failed to converge in %d iterations' % maxiter)
