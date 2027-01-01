"""Link functions of generalized linear models (statsmodels.genmod.families.links)"""
import math

import vectorphile.numpy as np
from vectorphile.scipy import stats as _st

FLOAT_EPS = 2.220446049250313e-16


class Link:
    """g(mean) = linear predictor. A link gives g, its inverse and their derivatives."""
    def __call__(self, p): raise NotImplementedError
    def inverse(self, z): raise NotImplementedError
    def deriv(self, p): raise NotImplementedError
    def deriv2(self, p):
        """The second derivative of the link, by central differences unless the link gives it"""
        p = np.asarray(p, dtype='float64'); h = 1e-6 * np.maximum(np.abs(p), 0.1)
        return (self.deriv(p + h) - self.deriv(p - h)) / (2 * h)
    def inverse_deriv(self, z): return 1 / self.deriv(self.inverse(z))
    def inverse_deriv2(self, z):
        iz = self.inverse(z); return -self.deriv2(iz) / self.deriv(iz) ** 3
    def __repr__(self): return '%s()' % type(self).__name__


class Logit(Link):
    def _clean(self, p): return np.clip(p, FLOAT_EPS, 1.0 - FLOAT_EPS)
    def __call__(self, p): p = self._clean(p); return np.log(p / (1.0 - p))
    def inverse(self, z): return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype='float64')))
    def deriv(self, p): p = self._clean(p); return 1.0 / (p * (1 - p))
    def inverse_deriv(self, z): t = np.exp(np.asarray(z, dtype='float64')); return t / (1 + t) ** 2
    def deriv2(self, p): v = p * (1 - p); return (2 * p - 1) / v ** 2


class Power(Link):
    def __init__(self, power=1.0): self.power = power
    def __call__(self, p): return p if self.power == 1 else np.power(p, self.power)
    def inverse(self, z): return z if self.power == 1 else np.power(z, 1.0 / self.power)
    def deriv(self, p): return np.ones_like(np.asarray(p, dtype='float64')) if self.power == 1 else self.power * np.power(p, self.power - 1)
    def deriv2(self, p): return np.zeros_like(np.asarray(p, dtype='float64')) if self.power == 1 else self.power * (self.power - 1) * np.power(p, self.power - 2)
    def inverse_deriv(self, z): return np.ones_like(np.asarray(z, dtype='float64')) if self.power == 1 else np.power(z, (1 - self.power) / self.power) / self.power
    def inverse_deriv2(self, z): return np.zeros_like(np.asarray(z, dtype='float64')) if self.power == 1 else (1 - self.power) * np.power(z, (1 - 2 * self.power) / self.power) / self.power ** 2
    def __repr__(self): return '%s(power=%s)' % (type(self).__name__, self.power) if type(self) is Power else '%s()' % type(self).__name__


class InversePower(Power):
    def __init__(self): super().__init__(power=-1.0)
class Sqrt(Power):
    def __init__(self): super().__init__(power=0.5)
class InverseSquared(Power):
    def __init__(self): super().__init__(power=-2.0)
class Identity(Power):
    def __init__(self): super().__init__(power=1.0)


class Log(Link):
    def _clean(self, x): return np.clip(x, FLOAT_EPS, float('inf'))
    def __call__(self, p, **extra): return np.log(self._clean(p))
    def inverse(self, z): return np.exp(z)
    def deriv(self, p): return 1.0 / self._clean(p)
    def deriv2(self, p): return -1.0 / self._clean(p) ** 2
    def inverse_deriv(self, z): return np.exp(z)


class LogC(Link):
    def _clean(self, x): return np.clip(x, FLOAT_EPS, 1.0 - FLOAT_EPS)
    def __call__(self, p, **extra): return np.log(1 - self._clean(p))
    def inverse(self, z): return 1 - np.exp(z)
    def deriv(self, p): return -1.0 / (1.0 - self._clean(p))
    def deriv2(self, p): return -1.0 / (1.0 - self._clean(p)) ** 2
    def inverse_deriv(self, z): return -np.exp(z)
    def inverse_deriv2(self, z): return -np.exp(z)


class CDFLink(Logit):
    """The inverse of a distribution function as the link; the normal distribution unless dbn is given"""
    def __init__(self, dbn=None): self.dbn = _st.norm if dbn is None else dbn
    def __call__(self, p): return self.dbn.ppf(self._clean(p))
    def inverse(self, z): return self.dbn.cdf(z)
    def deriv(self, p): p = self._clean(p); return 1.0 / self.dbn.pdf(self.dbn.ppf(p))
    def deriv2(self, p): return Link.deriv2(self, self._clean(p))
    def inverse_deriv(self, z): return self.dbn.pdf(z)
    def inverse_deriv2(self, z): return Link.inverse_deriv2(self, z)


class Probit(CDFLink):
    def inverse_deriv2(self, z): return -z * self.dbn.pdf(z)
    def deriv2(self, p): p = self._clean(p); linpred = self.dbn.ppf(p); return linpred / self.dbn.pdf(linpred) ** 2


class Cauchy(CDFLink):
    def __init__(self): super().__init__(dbn=_st.cauchy)
    def __call__(self, p): return np.tan(math.pi * (self._clean(p) - 0.5))
    def inverse(self, z): return 0.5 + np.arctan(z) / math.pi
    def deriv(self, p): z = self(p); return math.pi * (1 + z ** 2)
    def deriv2(self, p): a = math.pi * (self._clean(p) - 0.5); return 2 * math.pi ** 2 * np.sin(a) / np.cos(a) ** 3
    def inverse_deriv(self, z): return 1.0 / (math.pi * (1 + np.asarray(z, dtype='float64') ** 2))
    def inverse_deriv2(self, z): z = np.asarray(z, dtype='float64'); return -2 * z / (math.pi * (z ** 2 + 1) ** 2)


class CLogLog(Logit):
    def __call__(self, p): p = self._clean(p); return np.log(-np.log(1 - p))
    def inverse(self, z): return 1 - np.exp(-np.exp(z))
    def deriv(self, p): p = self._clean(p); return 1.0 / ((p - 1) * np.log(1 - p))
    def deriv2(self, p): p = self._clean(p); fl = np.log(1 - p); return -1 / ((1 - p) ** 2 * fl) * (1 + 1 / fl)
    def inverse_deriv(self, z): return np.exp(z - np.exp(z))


class LogLog(Logit):
    def __call__(self, p): p = self._clean(p); return -np.log(-np.log(p))
    def inverse(self, z): return np.exp(-np.exp(-np.asarray(z, dtype='float64')))
    def deriv(self, p): p = self._clean(p); return -1.0 / (p * np.log(p))
    def deriv2(self, p): p = self._clean(p); return (1 + np.log(p)) / (p * np.log(p)) ** 2
    def inverse_deriv(self, z): z = np.asarray(z, dtype='float64'); return np.exp(-np.exp(-z) - z)
    def inverse_deriv2(self, z): z = np.asarray(z, dtype='float64'); return self.inverse_deriv(z) * (np.exp(-z) - 1)


class NegativeBinomial(Link):
    def __init__(self, alpha=1.0): self.alpha = alpha
    def _clean(self, x): return np.clip(x, FLOAT_EPS, float('inf'))
    def __call__(self, p): p = self._clean(p); return np.log(p / (p + 1 / self.alpha))
    def inverse(self, z): return -1 / (self.alpha * (1 - np.exp(-np.asarray(z, dtype='float64'))))
    def deriv(self, p): return 1 / (p + self.alpha * p ** 2)
    def deriv2(self, p): return -(1 + 2 * self.alpha * p) / (p + self.alpha * p ** 2) ** 2
    def inverse_deriv(self, z): t = np.exp(np.asarray(z, dtype='float64')); return t / (self.alpha * (1 - t) ** 2)
    def __repr__(self): return 'NegativeBinomial(alpha=%s)' % self.alpha


# the lower-case names statsmodels kept for a long time
logit, inverse_power, sqrt, inverse_squared, identity, log, logc, probit, cauchy, cloglog, loglog, nbinom = Logit, InversePower, Sqrt, InverseSquared, Identity, Log, LogC, Probit, Cauchy, CLogLog, LogLog, NegativeBinomial
