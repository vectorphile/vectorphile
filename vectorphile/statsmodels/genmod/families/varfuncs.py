"""Variance functions of generalized linear models (statsmodels.genmod.families.varfuncs)"""
import vectorphile.numpy as np

FLOAT_EPS = 2.220446049250313e-16


class VarianceFunction:
    """A constant variance"""
    def __call__(self, mu): return np.ones(np.asarray(mu).shape)
    def deriv(self, mu): return np.zeros_like(np.asarray(mu, dtype='float64'))


class Power:
    """|mu| ** power"""
    def __init__(self, power=1.0): self.power = power
    def __call__(self, mu): return np.power(np.abs(mu), self.power)
    def deriv(self, mu):
        mu = np.asarray(mu, dtype='float64'); der = self.power * np.abs(mu) ** (self.power - 1)
        return np.where(mu < 0, -der, der)


class Binomial:
    """mu * (1 - mu / n)"""
    def __init__(self, n=1): self.n = n
    def _clean(self, p): return np.clip(p, FLOAT_EPS, 1 - FLOAT_EPS)
    def __call__(self, mu): p = self._clean(mu / self.n); return p * (1 - p) * self.n
    def deriv(self, mu): return 1 - 2 * self._clean(mu / self.n)


class NegativeBinomial:
    """mu + alpha * mu ** 2"""
    def __init__(self, alpha=1.0): self.alpha = alpha
    def _clean(self, p): return np.clip(p, FLOAT_EPS, float('inf'))
    def __call__(self, mu): p = self._clean(mu); return p + self.alpha * p ** 2
    def deriv(self, mu): return 1 + 2 * self.alpha * self._clean(mu)


constant = VarianceFunction()
mu = Power()
mu_squared = Power(power=2)
mu_cubed = Power(power=3)
binary = Binomial()
nbinom = NegativeBinomial()
