"""Conversions between kinds of moments, and between covariance and correlation (statsmodels.stats.moment_helpers)"""
import math

import vectorphile.numpy as np

from ..tools.tools import asfloat

__all__ = ['cov2corr', 'corr2cov', 'mc2mnc', 'mnc2mc', 'mc2mvsk', 'mvsk2mc', 'mnc2mvsk', 'mvsk2mnc', 'cum2mc', 'mnc2cum', 'mc2cum', 'se_cov']


def mc2mnc(mc):
    """Central moments (the first one being the mean) to moments about zero"""
    mean = mc[0]; mc = [1.0] + list(mc); mc[1] = 0.0; out = [1.0, mean]
    for n in range(2, len(mc)): out.append(sum(math.comb(n, k) * mc[k] * mean ** (n - k) for k in range(n + 1)))
    return out[1:]


def mnc2mc(mnc, wmean=True):
    """Moments about zero to central moments; the first stays the mean for wmean=True"""
    mean = mnc[0]; mnc = [1.0] + list(mnc); out = [1.0]
    for n in range(1, len(mnc)): out.append(sum((-1) ** (n - k) * math.comb(n, k) * mnc[k] * mean ** (n - k) for k in range(n + 1)))
    if wmean: out[1] = mean
    return out[1:]


def cum2mc(kappa):
    """Cumulants to central moments (the first one being the mean)"""
    mc = [1.0, 0.0]; kappa0 = kappa[0]; kappa = [1.0] + list(kappa)
    for n in range(2, len(kappa)): mc.append(sum(math.comb(n - 1, k) * kappa[n - k] * mc[k] for k in range(n - 1)))
    mc[1] = kappa0
    return mc[1:]


def mnc2cum(mnc):
    """Moments about zero to cumulants"""
    mnc = [1.0] + list(mnc); kappa = [1.0]
    for n in range(1, len(mnc)):
        kappa.append(mnc[n] - sum(math.comb(n - 1, k - 1) * kappa[k] * mnc[n - k] for k in range(1, n)))
    return kappa[1:]


def mc2cum(mc): return mnc2cum(mc2mnc(mc))


def mvsk2mc(args):
    """(mean, variance, skewness, excess kurtosis) to the first four central moments"""
    mu, sig2, sk, kur = args
    return (mu, sig2, sk * sig2 ** 1.5, (kur + 3.0) * sig2 ** 2.0)


def mc2mvsk(args):
    mc, mc2, mc3, mc4 = args
    return (mc, mc2, mc3 / mc2 ** 1.5, mc4 / mc2 ** 2.0 - 3.0)


def mnc2mvsk(args):
    mnc, mnc2, mnc3, mnc4 = args; mc = mnc; mc2 = mnc2 - mnc * mnc; mc3 = mnc3 - (3 * mc * mc2 + mc ** 3); mc4 = mnc4 - (4 * mc * mc3 + 6 * mc * mc * mc2 + mc ** 4)
    return mc2mvsk((mc, mc2, mc3, mc4))


def mvsk2mnc(args):
    mc, mc2, mc3, mc4 = mvsk2mc(args); mnc = mc; mnc2 = mc2 + mc * mc; mnc3 = mc3 + 3 * mc * mc2 + mc ** 3; mnc4 = mc4 + 4 * mc * mc3 + 6 * mc * mc * mc2 + mc ** 4
    return (mnc, mnc2, mnc3, mnc4)


def cov2corr(cov, return_std=False):
    """A covariance matrix as a correlation matrix (and the standard deviations for return_std=True)"""
    cov = asfloat(cov); std = np.sqrt(np.diag(cov)); corr = cov / np.outer(std, std)
    return (corr, std) if return_std else corr


def corr2cov(corr, std):
    corr, std = asfloat(corr), asfloat(std)
    return corr * np.outer(std, std)


def se_cov(cov):
    """The standard errors in a covariance matrix: the square roots of its diagonal"""
    return np.sqrt(np.diag(asfloat(cov)))
