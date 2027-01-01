"""The distribution families of generalized linear models (statsmodels.genmod.families.family)"""
import math
import warnings

import vectorphile.numpy as np
from vectorphile.scipy import special as _sp
from vectorphile.scipy import stats as _st

from ...tools.sm_exceptions import ValueWarning
from . import links as L
from . import varfuncs as V

FLOAT_EPS = 2.220446049250313e-16


class Family:
    """A distribution of the response with a link between its mean and the linear predictor"""
    links = []
    safe_links = []

    def __init__(self, link, variance, check_link=True):
        self._check_link = check_link
        if isinstance(link, type): link = link()
        if check_link:
            if not isinstance(link, L.Link): raise TypeError('The input should be a valid Link object.')
            if self.links and not any(isinstance(link, c) for c in self.links): raise ValueError('Invalid link for family, should be in %s. (got %s)' % (self.links, link))
        self.link, self.variance = link, variance

    def starting_mu(self, y): return (y + float(np.mean(y))) / 2.0
    def weights(self, mu): return 1.0 / (self.link.deriv(mu) ** 2 * self.variance(mu))
    def fitted(self, lin_pred): return self.link.inverse(lin_pred)
    def predict(self, mu): return self.link(mu)
    def _clean(self, x): return np.clip(x, FLOAT_EPS, float('inf'))

    def deviance(self, endog, mu, var_weights=1.0, freq_weights=1.0, scale=1.0): return float(np.sum(self._resid_dev(endog, mu) * freq_weights * var_weights / scale))
    def resid_dev(self, endog, mu, var_weights=1.0, scale=1.0):
        d = self._resid_dev(endog, mu) * var_weights / scale
        return np.sign(endog - mu) * np.sqrt(np.clip(d, 0.0, float('inf')))
    def loglike(self, endog, mu, var_weights=1.0, freq_weights=1.0, scale=1.0): return float(np.sum(self.loglike_obs(endog, mu, var_weights, scale) * freq_weights))
    def __repr__(self): return '%s(link=%r)' % (type(self).__name__, self.link)


class Gaussian(Family):
    links = [L.Log, L.Identity, L.InversePower]; safe_links = links
    def __init__(self, link=None, check_link=True): super().__init__(L.Identity() if link is None else link, V.constant, check_link)
    def _resid_dev(self, endog, mu): return (endog - mu) ** 2
    def loglike_obs(self, endog, mu, var_weights=1.0, scale=1.0): return (-var_weights * (endog - mu) ** 2 / scale - np.log(scale / var_weights) - math.log(2 * math.pi)) / 2
    def resid_anscombe(self, endog, mu, var_weights=1.0, scale=1.0): return (endog - mu) / scale ** 0.5 * np.sqrt(var_weights)
    def get_distribution(self, mu, scale, var_weights=1.0): return _st.norm(loc=mu, scale=np.sqrt(scale / var_weights))


class Binomial(Family):
    links = [L.Logit, L.Probit, L.Cauchy, L.Log, L.LogC, L.CLogLog, L.LogLog, L.Identity]; safe_links = [L.Logit, L.CDFLink, L.CLogLog, L.LogLog]
    def __init__(self, link=None, check_link=True): self.n = 1; super().__init__(L.Logit() if link is None else link, V.Binomial(n=1), check_link)
    def starting_mu(self, y): return (y + 0.5) / 2

    def initialize(self, endog, freq_weights):
        """(the share of successes, the number of trials) from zeros and ones, or from two columns: successes and failures"""
        if endog.ndim > 1 and endog.shape[1] > 2: raise ValueError('endog has more than 2 columns. The Binomial link supports either a single response variable or a paired response variable.')
        if endog.ndim > 1 and endog.shape[1] > 1:
            y = endog[:, 0]; self.n = np.sum(endog, axis=1); return y * 1.0 / self.n, self.n
        return endog, np.ones(endog.shape[0])

    def _resid_dev(self, endog, mu):
        endog_mu = self._clean(endog / (mu + 1e-20)); n_endog_mu = self._clean((1.0 - endog) / (1.0 - mu + 1e-20))
        return 2 * self.n * (endog * np.log(endog_mu) + (1 - endog) * np.log(n_endog_mu))

    def loglike_obs(self, endog, mu, var_weights=1.0, scale=1.0):
        n = self.n; y = endog * n
        return (_sp.gammaln(n + 1) - _sp.gammaln(y + 1) - _sp.gammaln(n - y + 1) + y * np.log((mu + 1e-20) / (1 - mu + 1e-20)) + n * np.log(1 - mu + 1e-20)) * var_weights

    def resid_anscombe(self, endog, mu, var_weights=1.0, scale=1.0):
        endog, mu = endog * self.n, mu * self.n; cox_snell = lambda x: _sp.betainc(2 / 3.0, 2 / 3.0, x) * _sp.beta(2 / 3.0, 2 / 3.0)       # noqa: E731
        resid = self.n ** (2 / 3.0) * (cox_snell(endog * 1.0 / self.n) - cox_snell(mu * 1.0 / self.n)) / (mu * (1 - mu * 1.0 / self.n) * scale ** 3) ** (1 / 6.0)
        return resid * np.sqrt(var_weights)

    def get_distribution(self, mu, scale=1.0, var_weights=1.0, n_trials=1): return _st.binom(n=n_trials, p=mu)


class Poisson(Family):
    links = [L.Log, L.Identity, L.Sqrt]; safe_links = [L.Log]
    def __init__(self, link=None, check_link=True): super().__init__(L.Log() if link is None else link, V.mu, check_link)
    def _resid_dev(self, endog, mu): return 2 * (endog * np.log(self._clean(endog / mu)) - (endog - mu))
    def loglike_obs(self, endog, mu, var_weights=1.0, scale=1.0): return var_weights / scale * (endog * np.log(mu) - mu - _sp.gammaln(endog + 1))
    def resid_anscombe(self, endog, mu, var_weights=1.0, scale=1.0): return (3 / 2.0) * (endog ** (2 / 3.0) - mu ** (2 / 3.0)) / (mu ** (1 / 6.0) * scale ** 0.5) * np.sqrt(var_weights)
    def get_distribution(self, mu, scale=1.0, var_weights=1.0): return _st.poisson(mu)


class Gamma(Family):
    links = [L.Log, L.Identity, L.InversePower]; safe_links = [L.Log]
    def __init__(self, link=None, check_link=True): super().__init__(L.InversePower() if link is None else link, V.mu_squared, check_link)
    def _resid_dev(self, endog, mu): return 2 * (-np.log(self._clean(endog / mu)) + (endog - mu) / mu)
    def loglike_obs(self, endog, mu, var_weights=1.0, scale=1.0):
        endog_mu = self._clean(endog / mu); ws = var_weights / scale
        return ws * np.log(ws * endog_mu) - ws * endog_mu - (_sp.gammaln(ws) + np.log(endog))
    def resid_anscombe(self, endog, mu, var_weights=1.0, scale=1.0): return 3 * (endog ** (1 / 3.0) - mu ** (1 / 3.0)) / mu ** (1 / 3.0) / scale ** 0.5 * np.sqrt(var_weights)
    def get_distribution(self, mu, scale, var_weights=1.0):
        s = scale / var_weights; return _st.gamma(1 / s, scale=mu * s)


class InverseGaussian(Family):
    links = [L.InverseSquared, L.InversePower, L.Identity, L.Log]; safe_links = [L.InverseSquared, L.Log]
    def __init__(self, link=None, check_link=True): super().__init__(L.InverseSquared() if link is None else link, V.mu_cubed, check_link)
    def _resid_dev(self, endog, mu): return 1.0 / (endog * mu ** 2) * (endog - mu) ** 2
    def loglike_obs(self, endog, mu, var_weights=1.0, scale=1.0):
        return (-var_weights * (endog - mu) ** 2 / (scale * endog * mu ** 2) - np.log(scale * endog ** 3 / var_weights) - math.log(2 * math.pi)) / 2
    def resid_anscombe(self, endog, mu, var_weights=1.0, scale=1.0): return np.log(endog / mu) / np.sqrt(mu * scale) * np.sqrt(var_weights)


class NegativeBinomial(Family):
    links = [L.Log, L.CLogLog, L.Identity, L.NegativeBinomial, L.Power]; safe_links = [L.Log]
    def __init__(self, link=None, alpha=None, check_link=True):
        if alpha is None:
            alpha = 1.0; warnings.warn('Negative binomial dispersion parameter alpha not set. Using default value alpha=%s.' % alpha, ValueWarning, stacklevel=2)
        self.alpha = 1.0 * alpha
        super().__init__(L.Log() if link is None else link, V.NegativeBinomial(alpha=self.alpha), check_link)
    def _resid_dev(self, endog, mu):
        endog_mu = self._clean(endog / mu); endog_alpha = endog + 1 / self.alpha; mu_alpha = mu + 1 / self.alpha
        return 2 * (endog * np.log(endog_mu) - endog_alpha * np.log(endog_alpha / mu_alpha))
    def loglike_obs(self, endog, mu, var_weights=1.0, scale=1.0):
        ll = endog * np.log(self.alpha * mu) - (endog + 1 / self.alpha) * np.log(1 + self.alpha * mu) + _sp.gammaln(endog + 1 / self.alpha) - _sp.gammaln(1 / self.alpha) - _sp.gammaln(endog + 1)
        return var_weights / scale * ll
    def resid_anscombe(self, endog, mu, var_weights=1.0, scale=1.0):
        h = lambda x: _sp.hyp2f1(2 / 3.0, 1 / 3.0, 5 / 3.0, x)       # noqa: E731
        resid = 3 / 2.0 * (endog ** (2 / 3.0) * h(-self.alpha * endog) - mu ** (2 / 3.0) * h(-self.alpha * mu)) / (mu * (1 + self.alpha * mu) * scale ** 3) ** (1 / 6.0)
        return resid * np.sqrt(var_weights)
    def __repr__(self): return 'NegativeBinomial(link=%r, alpha=%s)' % (self.link, self.alpha)


class Tweedie(Family):
    """Variance mu ** var_power: between Poisson (1) and Gamma (2) a mass at zero with positive values.

    eql=True uses the extended quasi-likelihood for llf; without it the likelihood needs Wright's Bessel function and is nan when vectorphile does not have it."""
    links = [L.Log, L.Power]; safe_links = [L.Log, L.Power]
    def __init__(self, link=None, var_power=1.0, eql=False, check_link=True):
        self.var_power, self.eql = var_power, eql
        if eql and (var_power < 1 or var_power > 2): raise ValueError('Tweedie: if EQL=True then var_power must fall between 1 and 2')
        super().__init__(L.Log() if link is None else link, V.Power(power=var_power * 1.0), check_link)

    def _resid_dev(self, endog, mu):
        p = self.var_power
        if p == 1: dev = np.where(endog == 0, mu, endog * np.log(np.where(endog == 0, 1.0, endog) / mu) + (mu - endog))
        elif p == 2: dev = ((endog - mu) / mu) - np.log(self._clean(endog) / mu)
        else: dev = endog ** (2 - p) / ((1 - p) * (2 - p)) - endog * mu ** (1 - p) / (1 - p) + mu ** (2 - p) / (2 - p)
        return 2 * dev

    def loglike_obs(self, endog, mu, var_weights=1.0, scale=1.0):
        p = self.var_power; endog = np.atleast_1d(np.asarray(endog, dtype='float64'))
        if p == 1: return Poisson().loglike_obs(endog=endog, mu=mu, var_weights=var_weights, scale=scale)
        if p == 2: return Gamma().loglike_obs(endog=endog, mu=mu, var_weights=var_weights, scale=scale)
        if not self.eql:
            log_wb = getattr(_sp, 'log_wright_bessel', None)
            if p < 1 or p > 2 or log_wb is None: return np.full(endog.shape, float('nan'))
            scale = np.zeros(endog.shape) + scale / var_weights
            theta, kappa, alpha = mu ** (1 - p) / (1 - p), mu ** (2 - p) / (2 - p), (2 - p) / (1 - p)
            ll = (endog * theta - kappa) / scale; positive = endog > 0
            safe = np.where(positive, endog, 1.0); x = ((p - 1) * scale / safe) ** alpha / ((2 - p) * scale)
            return np.where(positive, ll + np.log(1 / safe) + log_wb(-alpha, 0, x), ll)
        llf = (np.log(2 * math.pi * scale) + p * np.log(endog) - np.log(var_weights)) / -2
        u = (endog ** (2 - p) - (2 - p) * endog * mu ** (1 - p) + (1 - p) * mu ** (2 - p)) * var_weights / (scale * (1 - p) * (2 - p))
        return llf - u

    def resid_anscombe(self, endog, mu, var_weights=1.0, scale=1.0):
        if self.var_power == 3: resid = np.log(endog / mu) / np.sqrt(mu * scale)
        else:
            c = (3.0 - self.var_power) / 3.0; resid = ((1.0 / c) * (endog ** c - mu ** c) / mu ** (self.var_power / 6.0)) / scale ** 0.5
        return resid * np.sqrt(var_weights)
