"""Tools for time series: autocorrelation, partial autocorrelation, unit-root and causality tests (statsmodels.tsa.stattools)"""
import math
import warnings
from typing import NamedTuple

import vectorphile.numpy as np
from vectorphile.scipy import stats as _st

from ..regression.linear_model import OLS, yule_walker
from ..tools.sm_exceptions import CollinearityWarning, InfeasibleTestError, InterpolationWarning, MissingDataError
from ..tools.tools import add_constant, asfloat
from .adfvalues import mackinnoncrit, mackinnonp
from .tsatools import add_trend, lagmat, lagmat2ds       # noqa: F401

__all__ = ['acovf', 'acf', 'pacf', 'pacf_yw', 'pacf_ols', 'pacf_burg', 'ccovf', 'ccf', 'q_stat', 'adfuller', 'kpss', 'coint', 'grangercausalitytests', 'levinson_durbin', 'levinson_durbin_pacf',
           'innovations_algo', 'innovations_filter', 'breakvar_heteroskedasticity_test', 'arma_order_select_ic', 'lagmat', 'lagmat2ds']


class AcfResult(NamedTuple):
    acf: object
    confint: object
    qstat: object
    pvalues: object
class PacfResult(NamedTuple):
    pacf: object
    confint: object
class QStatResult(NamedTuple):
    statistic: object
    pvalue: object
class CcfResult(NamedTuple):
    ccf: object
    confint: object
class LevinsonDurbinResult(NamedTuple):
    sigma_v: float
    arcoefs: object
    pacf: object
    sigma: object
    phi: object
class LevinsonDurbinPacfResult(NamedTuple):
    arcoefs: object
    acf: object
class PacfBurgResult(NamedTuple):
    pacf: object
    sigma2: object
class CointResult(NamedTuple):
    coint_t: float
    pvalue: float
    critical_values: object


class _TwoValues:
    """A result that unpacks as (statistic, pvalue) and carries the rest as attributes"""
    __slots__ = ()
    def __iter__(self): return iter((self.statistic, self.pvalue))


class ADFullerResult(_TwoValues):
    __slots__ = ('statistic', 'pvalue', 'lags', 'nobs', 'critical_values', 'icbest', 'resstore')
    def __init__(self, statistic, pvalue, lags, nobs, critical_values, icbest, resstore):
        self.statistic, self.pvalue, self.lags, self.nobs, self.critical_values, self.icbest, self.resstore = statistic, pvalue, lags, nobs, critical_values, icbest, resstore
    def __repr__(self): return 'ADFullerResult(statistic=%r, pvalue=%r, lags=%r, nobs=%r)' % (self.statistic, self.pvalue, self.lags, self.nobs)


class KPSSResult(_TwoValues):
    __slots__ = ('statistic', 'pvalue', 'lags', 'critical_values', 'resstore')
    def __init__(self, statistic, pvalue, lags, critical_values, resstore): self.statistic, self.pvalue, self.lags, self.critical_values, self.resstore = statistic, pvalue, lags, critical_values, resstore
    def __repr__(self): return 'KPSSResult(statistic=%r, pvalue=%r, lags=%r)' % (self.statistic, self.pvalue, self.lags)


class ResultsStore:
    """Extra results of a test, as attributes"""
    def __str__(self): return getattr(self, '_str', 'ResultsStore')


def _vec(x, name='x'):
    a = asfloat(x)
    if a.ndim == 2 and 1 in a.shape: a = a.reshape(-1)
    if a.ndim != 1: raise ValueError('%s is required to have ndim 1 but has ndim %d' % (name, a.ndim))
    return a


def acovf(x, adjusted=False, demean=True, fft=True, missing='none', nlag=None):
    """The autocovariance at lags 0, 1, ...; adjusted divides by n - lag instead of n"""
    if missing not in ('none', 'raise', 'conservative', 'drop'): raise ValueError("missing must be 'none', 'raise', 'conservative' or 'drop'")
    x = _vec(x); keep = ~np.isnan(x); masked = missing != 'none' and not bool(np.all(keep)); count = None
    if masked:
        if missing == 'raise': raise MissingDataError('NaNs were encountered in the data')
        if missing == 'drop' and int(np.sum(keep)) == 0: raise ValueError('All observations are missing after dropping.')
        if missing == 'conservative': x = np.where(keep, x, 0.0)
        else: x = x[keep]
        count = keep.astype('float64')
    if demean and masked:
        xo = x - float(np.sum(x)) / float(np.sum(count))
        if missing == 'conservative': xo = np.where(keep, xo, 0.0)
    elif demean: xo = x - float(np.mean(x))
    else: xo = x
    n = x.shape[0]; lag_len = n - 1 if nlag is None else int(nlag)
    if nlag is not None and nlag > n - 1: raise ValueError('nlag must be smaller than nobs - 1')
    full = np.correlate(xo, xo, 'full')[n - 1:]
    if adjusted and masked and missing == 'conservative':
        d = np.correlate(count, count, 'full')[n - 1:]; d = np.where(d == 0, 1.0, d)
    elif adjusted: d = np.arange(n, 0, -1).astype('float64')
    elif masked: d = float(np.sum(count)) * np.ones(n)
    else: d = float(n) * np.ones(n)
    acov = full / d
    return acov[:lag_len + 1].copy() if nlag is not None else acov


def q_stat(x, nobs):
    """The Ljung-Box statistics and their p-values for autocorrelations x at lags 1, 2, ..."""
    x = _vec(x); nobs = int(nobs); lags = np.arange(1, x.shape[0] + 1)
    ret = nobs * (nobs + 2) * np.cumsum((1.0 / (nobs - lags)) * x ** 2)
    return QStatResult(ret, _st.chi2.sf(ret, lags))


def acf(x, adjusted=False, nlags=None, qstat=False, fft=True, alpha=None, bartlett_confint=True, missing='none', *, result_object=None):
    """The autocorrelation at lags 0..nlags. With alpha also the confidence intervals; with qstat also the Ljung-Box statistics and p-values."""
    x = asfloat(x); nobs = x.shape[0]
    if nlags is None: nlags = min(int(10 * math.log10(nobs)), nobs - 1)
    if missing in ('drop', 'conservative'):
        nobs = int(np.sum(~np.isnan(x)))
        if nobs == 0: raise ValueError('All observations are missing after dropping.')
    avf = acovf(x, adjusted=adjusted, demean=True, fft=fft, missing=missing); out = avf[:nlags + 1] / float(avf[0]); confint = None
    if alpha is not None:
        if bartlett_confint:
            varacf = np.ones(out.shape[0]) / nobs; varacf[0] = 0
            if out.shape[0] > 1: varacf[1] = 1.0 / nobs
            if out.shape[0] > 2: varacf[2:] = varacf[2:] * (1 + 2 * np.cumsum(out[1:-1] ** 2))
        else: varacf = np.full(out.shape[0], 1.0 / nobs)
        interval = float(_st.norm.ppf(1 - alpha / 2.0)) * np.sqrt(varacf); confint = np.column_stack([out - interval, out + interval])
    qstat_vals = pvalue = None
    if qstat: qstat_vals, pvalue = q_stat(out[1:], nobs=nobs)
    if result_object or (qstat and alpha is not None): return AcfResult(out, confint, qstat_vals, pvalue)
    if not (qstat or alpha): return out
    if not qstat: return out, confint
    return out, qstat_vals, pvalue


def pacf_yw(x, nlags=None, method='adjusted'):
    x = _vec(x); nobs = x.shape[0]
    if nlags is None: nlags = max(min(int(10 * math.log10(nobs)), nobs - 1), 1)
    if method not in ('adjusted', 'mle'): raise ValueError("method must be 'adjusted' or 'mle'")
    return np.asarray([1.0] + [float(yule_walker(x, k, method=method)[0][-1]) for k in range(1, nlags + 1)])


def pacf_ols(x, nlags=None, efficient=True, adjusted=False):
    x = _vec(x); nobs = x.shape[0]
    if nlags is None: nlags = max(min(int(10 * math.log10(nobs)), nobs // 2), 1)
    if nlags > nobs // 2: raise ValueError('nlags must be smaller than nobs // 2 (%d)' % (nobs // 2))
    out = np.empty(nlags + 1); out[0] = 1.0
    if efficient:
        xlags, x0 = lagmat(x, nlags, original='sep'); xlags = add_constant(xlags); x0 = x0[:, 0]
        for k in range(1, nlags + 1): out[k] = float(np.linalg.lstsq(xlags[k:, :k + 1], x0[k:], rcond=None)[0][-1])
    else:
        xlags, x0 = lagmat(x - float(np.mean(x)), nlags, original='sep', trim='both'); x0 = x0[:, 0]
        for k in range(1, nlags + 1): out[k] = float(np.linalg.lstsq(xlags[:, :k], x0, rcond=None)[0][-1])
    if adjusted: out = out * (nobs / (nobs - np.arange(nlags + 1)))
    return out


def pacf_burg(x, nlags=None, demean=True):
    """(the partial autocorrelations, the innovation variances of each order) by Burg's method"""
    x = _vec(x)
    if demean: x = x - float(np.mean(x))
    nobs = x.shape[0]; p = nlags if nlags is not None else min(int(10 * math.log10(nobs)), nobs - 1); p = max(p, 1)
    if p > nobs - 1: raise ValueError('nlags must be smaller than nobs - 1')
    d = np.zeros(p + 1); d[0] = 2 * float(x @ x); out = np.zeros(p + 1); u = x[::-1].copy(); v = x[::-1].copy()
    d[1] = float(u[:-1] @ u[:-1]) + float(v[1:] @ v[1:]); out[1] = 2 / float(d[1]) * float(v[1:] @ u[:-1])
    for i in range(1, p):
        last_u, last_v = u.copy(), v.copy(); ci = float(out[i])
        u[1:] = last_u[:-1] - ci * last_v[1:]; v[1:] = last_v[1:] - ci * last_u[:-1]
        d[i + 1] = (1 - ci ** 2) * float(d[i]) - float(v[i]) ** 2 - float(u[-1]) ** 2
        out[i + 1] = 2 / float(d[i + 1]) * float(v[i + 1:] @ u[i:-1])
    sigma2 = (1 - out ** 2) * d / (2.0 * (nobs - np.arange(0, p + 1))); out[0] = 1
    return PacfBurgResult(out, sigma2)


def levinson_durbin(s, nlags=10, isacov=False):
    """Levinson-Durbin recursion: (innovation variance, AR coefficients, partial autocorrelations, variances of each order, the whole coefficient table)"""
    s = _vec(s, 's'); order = int(nlags); sxx = s if isacov else acovf(s, fft=False)[:order + 1]
    phi = np.zeros((order + 1, order + 1)); sig = np.zeros(order + 1)
    phi[1, 1] = float(sxx[1]) / float(sxx[0]); sig[1] = float(sxx[0]) - float(phi[1, 1]) * float(sxx[1])
    for k in range(2, order + 1):
        phi[k, k] = (float(sxx[k]) - float(phi[1:k, k - 1] @ sxx[1:k][::-1])) / float(sig[k - 1])
        for j in range(1, k): phi[j, k] = float(phi[j, k - 1]) - float(phi[k, k]) * float(phi[k - j, k - 1])
        sig[k] = float(sig[k - 1]) * (1 - float(phi[k, k]) ** 2)
    pacf_ = np.diag(phi).copy(); pacf_[0] = 1.0
    return LevinsonDurbinResult(float(sig[-1]), phi[1:, -1], pacf_, sig, phi)


def levinson_durbin_pacf(pacf, nlags=None):
    """(AR coefficients, autocorrelations) from partial autocorrelations that start with 1 at lag 0"""
    pacf = np.asarray(asfloat(pacf)).reshape(-1)
    if float(pacf[0]) != 1: raise ValueError('The first entry of the pacf corresponds to lags 0 and so must be 1.')
    pacf = pacf[1:]; n = pacf.shape[0]
    if nlags is not None:
        if nlags > n: raise ValueError('Must provide at least as many values from the pacf as the number of lags.')
        pacf = pacf[:nlags]; n = pacf.shape[0]
    acf_ = np.zeros(n + 1); acf_[1] = float(pacf[0]); nu = np.cumprod(1 - pacf ** 2); ar = pacf.copy()
    for i in range(1, n):
        prev = ar[:-(n - i)].copy(); ar[:-(n - i)] = prev - float(ar[i]) * prev[::-1]
        acf_[i + 1] = float(ar[i]) * float(nu[i - 1]) + float(prev @ acf_[1:-(n - i)][::-1])
    acf_[0] = 1
    return LevinsonDurbinPacfResult(ar, acf_)


def pacf(x, nlags=None, method='ywadjusted', alpha=None, *, result_object=None):
    """The partial autocorrelation at lags 0..nlags.

    method: 'ywadjusted' / 'yw' (Yule-Walker), 'ywm' (its maximum-likelihood form), 'ols', 'ols-inefficient', 'ols-adjusted',
    'ld' / 'ldadjusted' and 'ldb' / 'ldbiased' (Levinson-Durbin), 'burg'."""
    methods = ('ols', 'ols-inefficient', 'ols-adjusted', 'yw', 'ywa', 'ld', 'ywadjusted', 'yw_adjusted', 'ywm', 'ywmle', 'yw_mle', 'lda', 'ldadjusted', 'ld_adjusted', 'ldb', 'ldbiased', 'ld_biased', 'burg')
    if method not in methods: raise ValueError('method must be one of %s' % (methods,))
    x = asfloat(x); nobs = x.shape[0]
    if nlags is None: nlags = min(int(10 * math.log10(nobs)), nobs // 2 - 1)
    nlags = max(nlags, 1)
    if nlags > nobs // 2: raise ValueError('Can only compute partial correlations for lags up to 50%% of the sample size. The requested nlags %d must be < %d.' % (nlags, nobs // 2))
    if method in ('ols', 'ols-inefficient', 'ols-adjusted'): ret = pacf_ols(x, nlags=nlags, efficient='inefficient' not in method, adjusted='adjusted' in method)
    elif method in ('yw', 'ywa', 'ywadjusted', 'yw_adjusted'): ret = pacf_yw(x, nlags=nlags, method='adjusted')
    elif method in ('ywm', 'ywmle', 'yw_mle'): ret = pacf_yw(x, nlags=nlags, method='mle')
    elif method in ('ld', 'lda', 'ldadjusted', 'ld_adjusted'): ret = levinson_durbin(acovf(x, adjusted=True, fft=False), nlags=nlags, isacov=True).pacf
    elif method == 'burg': ret = pacf_burg(x, nlags=nlags, demean=True).pacf
    else: ret = levinson_durbin(acovf(x, adjusted=False, fft=False), nlags=nlags, isacov=True).pacf
    confint = None
    if alpha is not None:
        interval = float(_st.norm.ppf(1.0 - alpha / 2.0)) * math.sqrt(1.0 / nobs); confint = np.column_stack([ret - interval, ret + interval]); confint[0] = ret[0]
    if result_object or alpha is not None: return PacfResult(ret, confint)
    return ret


def ccovf(x, y, adjusted=True, demean=True, fft=True):
    """The cross-covariance of x and y at lags 0, 1, ...: x leads"""
    x, y = _vec(x), _vec(y, 'y'); n, m = x.shape[0], y.shape[0]
    xo, yo = (x - float(np.mean(x)), y - float(np.mean(y))) if demean else (x, y)
    d = np.minimum(np.arange(n, 0, -1), m).astype('float64') if adjusted else float(n)
    return np.correlate(xo, yo, 'full')[m - 1:] / d


def ccf(x, y, adjusted=True, fft=True, *, nlags=None, alpha=None, result_object=None):
    """The cross-correlation of x and y at lags 0, 1, ..."""
    x, y = _vec(x), _vec(y, 'y'); ret = ccovf(x, y, adjusted=adjusted, demean=True, fft=fft) / (float(np.std(x)) * float(np.std(y)))
    ret = ret[:nlags]; confint = None
    if alpha is not None:
        interval = float(_st.norm.ppf(1.0 - alpha / 2.0)) / math.sqrt(x.shape[0]); confint = np.column_stack([ret - interval, ret + interval])
    if result_object or alpha is not None: return CcfResult(ret, confint)
    return ret


def _autolag(endog, exog, startlag, maxlag, method):
    method = method.lower()
    if method not in ('aic', 'bic', 't-stat'): raise ValueError("autolag must be 'aic', 'bic' or 't-stat'")
    results = {lag: OLS(endog, exog[:, :lag]).fit() for lag in range(startlag, startlag + maxlag + 1)}
    if method == 'aic': return min((v.aic, k) for k, v in results.items())
    if method == 'bic': return min((v.bic, k) for k, v in results.items())
    bestlag, icbest = startlag + maxlag, 0.0
    for lag in range(startlag + maxlag, startlag - 1, -1):
        icbest = abs(float(results[lag].tvalues[-1])); bestlag = lag
        if icbest >= 1.6448536269514722: break
    return icbest, bestlag


def adfuller(x, maxlag=None, regression='c', autolag='AIC', store=False, regresults=False, *, result_object=None):
    """The augmented Dickey-Fuller test of a unit root: (statistic, p-value, lags used, observations used, critical values, best information criterion).

    regression: 'c' constant, 'ct' constant and trend, 'ctt' with a squared trend, 'n' neither. autolag: 'AIC', 'BIC', 't-stat' or None for maxlag lags."""
    x = _vec(x)
    if regression not in ('c', 'ct', 'ctt', 'n'): raise ValueError("regression must be one of 'c', 'ct', 'ctt', 'n'")
    if float(np.max(x)) == float(np.min(x)): raise ValueError('Invalid input, x is constant')
    if regresults: store = True
    nobs = x.shape[0]; ntrend = len(regression) if regression != 'n' else 0
    if maxlag is None:
        maxlag = int(math.ceil(12.0 * (nobs / 100.0) ** 0.25)); maxlag = min(nobs // 2 - ntrend - 1, maxlag)
        if maxlag < 0: raise ValueError('sample size is too short to use selected regression component')
    elif maxlag > nobs // 2 - ntrend - 1: raise ValueError('maxlag must be less than (nobs/2 - 1 - ntrend) where n trend is the number of included deterministic regressors')
    xdiff = np.diff(x); xdall = lagmat(xdiff[:, None], maxlag, trim='both', original='in'); nobs = xdall.shape[0]
    xdall[:, 0] = x[-nobs - 1:-1]; xdshort = xdiff[-nobs:]
    if autolag:
        full = add_trend(xdall, regression, prepend=True) if regression != 'n' else xdall; startlag = full.shape[1] - xdall.shape[1] + 1
        icbest, bestlag = _autolag(xdshort, full, startlag, maxlag, autolag); bestlag -= startlag
        xdall = lagmat(xdiff[:, None], bestlag, trim='both', original='in'); nobs = xdall.shape[0]
        xdall[:, 0] = x[-nobs - 1:-1]; xdshort = xdiff[-nobs:]; usedlag = bestlag
    else: usedlag, icbest = maxlag, None
    rhs = xdall[:, :usedlag + 1]; resols = OLS(xdshort, add_trend(rhs, regression) if regression != 'n' else rhs).fit()
    adfstat = float(resols.tvalues[0]); pvalue = mackinnonp(adfstat, regression=regression, N=1); crit = mackinnoncrit(N=1, regression=regression, nobs=nobs)
    critvalues = {'1%': float(crit[0]), '5%': float(crit[1]), '10%': float(crit[2])}; resstore = None
    if store:
        resstore = ResultsStore(); resstore.resols, resstore.maxlag, resstore.usedlag, resstore.adfstat, resstore.critvalues, resstore.nobs, resstore.icbest = resols, maxlag, usedlag, adfstat, critvalues, nobs, icbest
        resstore.H0 = 'The coefficient on the lagged level equals 1 - unit root'; resstore.HA = 'The coefficient on the lagged level < 1 - stationary'; resstore._str = 'Augmented Dickey-Fuller Test Results'
    if result_object: return ADFullerResult(adfstat, pvalue, usedlag, nobs, critvalues, icbest, resstore)
    if store: return adfstat, pvalue, critvalues, resstore
    if not autolag: return adfstat, pvalue, usedlag, nobs, critvalues
    return adfstat, pvalue, usedlag, nobs, critvalues, icbest


def _sigma_est_kpss(resids, nobs, lags):
    s_hat = float(np.sum(resids ** 2))
    for i in range(1, lags + 1): s_hat += 2 * float(resids[i:] @ resids[:nobs - i]) * (1.0 - (i / (lags + 1.0)))
    return s_hat / nobs


def _kpss_autolag(resids, nobs):
    covlags = int(nobs ** (2.0 / 9.0)); s0 = float(np.sum(resids ** 2)) / nobs; s1 = 0.0
    for i in range(1, covlags + 1):
        prod = float(resids[i:] @ resids[:nobs - i]) / (nobs / 2.0); s0 += prod; s1 += i * prod
    s_hat = s1 / s0; gamma_hat = 1.1447 * (s_hat * s_hat) ** (1.0 / 3.0)
    return int(gamma_hat * nobs ** (1.0 / 3.0))


def kpss(x, regression='c', nlags='auto', store=False, *, result_object=None):
    """The KPSS test that a series is stationary around a level ('c') or a trend ('ct'): (statistic, p-value, lags, critical values).

    The p-value is read from a table and lies between 0.01 and 0.1; a warning says when the true one is outside."""
    x = asfloat(x); nobs = x.shape[0]
    if regression not in ('c', 'ct'): raise ValueError("regression must be 'c' or 'ct'")
    if nobs != x.size: raise ValueError('x of shape %s not understood' % (tuple(x.shape),))
    x = x.reshape(-1)
    if regression == 'ct': resids = np.asarray(OLS(x, add_constant(np.arange(1, nobs + 1))).fit().resid); crit = [0.119, 0.146, 0.176, 0.216]
    else: resids = x - float(np.mean(x)); crit = [0.347, 0.463, 0.574, 0.739]
    if nlags is None: raise ValueError("None is not a valid value for nlags. nlags must be an integer, 'auto' or 'legacy'.")
    if nlags == 'legacy': nlags = min(int(math.ceil(12.0 * (nobs / 100.0) ** 0.25)), nobs - 1)
    elif nlags == 'auto': nlags = min(_kpss_autolag(resids, nobs), nobs - 1)
    else:
        if isinstance(nlags, str): raise ValueError("nlags must be an integer, 'auto' or 'legacy'")
        nlags = int(nlags)
        if nlags >= nobs: raise ValueError('lags (%d) must be < number of observations (%d)' % (nlags, nobs))
    pvals = [0.10, 0.05, 0.025, 0.01]; eta = float(np.sum(np.cumsum(resids) ** 2)) / nobs ** 2; stat = eta / _sigma_est_kpss(resids, nobs, nlags)
    p_value = float(np.interp(stat, crit, pvals)); msg = 'The test statistic is outside of the range of p-values available in the look-up table. The actual p-value is %s than the p-value returned.'
    if p_value == pvals[-1]: warnings.warn(msg % 'smaller', InterpolationWarning, stacklevel=2)
    elif p_value == pvals[0]: warnings.warn(msg % 'greater', InterpolationWarning, stacklevel=2)
    crit_dict = {'10%': crit[0], '5%': crit[1], '2.5%': crit[2], '1%': crit[3]}; rstore = None
    if store:
        rstore = ResultsStore(); rstore.lags, rstore.nobs = nlags, nobs; kind = 'level' if regression == 'c' else 'trend'
        rstore.H0, rstore.HA = 'The series is %s stationary' % kind, 'The series is not %s stationary' % kind
    if result_object: return KPSSResult(stat, p_value, nlags, crit_dict, rstore)
    if store: return stat, p_value, crit_dict, rstore
    return stat, p_value, nlags, crit_dict


def coint(y0, y1, trend='c', method='aeg', maxlag=None, autolag='aic', return_results=None):
    """The Engle-Granger test of no cointegration between y0 and the columns of y1: (t statistic, p-value, critical values at 1%, 5%, 10%)"""
    y0 = _vec(y0, 'y0'); y1 = asfloat(y1)
    if y1.ndim == 1: y1 = y1[:, None]
    if trend not in ('c', 'n', 'ct', 'ctt'): raise ValueError("trend must be one of 'c', 'n', 'ct', 'ctt'")
    if method != 'aeg': raise ValueError("method must be 'aeg'")
    nobs, k_vars = y1.shape; k_vars += 1
    res_co = OLS(y0, y1 if trend == 'n' else add_trend(y1, trend=trend, prepend=False)).fit()
    if res_co.rsquared < 1 - 100 * math.sqrt(2.220446049250313e-16): stat = adfuller(np.asarray(res_co.resid), maxlag=maxlag, autolag=autolag, regression='n')[0]
    else:
        warnings.warn('y0 and y1 are (almost) perfectly colinear.Cointegration test is not reliable in this case.', CollinearityWarning, stacklevel=2); stat = float('-inf')
    crit = np.asarray([float('nan')] * 3) if trend == 'n' else mackinnoncrit(N=k_vars, regression=trend, nobs=nobs - 1)
    return CointResult(stat, mackinnonp(stat, regression=trend, N=k_vars), crit)


def grangercausalitytests(x, maxlag, addconst=True):
    """Tests whether the second column helps to predict the first, for lags 1..maxlag (or the lags listed).

    {lag: ({'ssr_ftest': (F, p, df_denom, df_num), 'ssr_chi2test': (chi2, p, df), 'lrtest': (chi2, p, df), 'params_ftest': (F, p, df_denom, df_num)}, [restricted fit, unrestricted fit, restriction matrix])}"""
    x = asfloat(x)
    if x.ndim != 2: raise ValueError('x is required to have ndim 2 but has ndim %d' % x.ndim)
    if not bool(np.all(np.isfinite(x))): raise ValueError('x contains NaN or inf values.')
    if isinstance(maxlag, (int, np.integer)):
        if maxlag <= 0: raise ValueError('maxlag must be a positive integer')
        lags = list(range(1, int(maxlag) + 1))
    else:
        lags = [int(v) for v in maxlag]
        if not lags or min(lags) <= 0: raise ValueError('maxlag must be a non-empty list containing only positive integers')
    top = max(lags)
    if x.shape[0] <= 3 * top + int(addconst): raise ValueError('Insufficient observations. Maximum allowable lag is %d' % (int((x.shape[0] - int(addconst)) / 3) - 1))
    if not addconst: raise NotImplementedError('Not Implemented')
    out = {}
    for lag in lags:
        dta = lagmat2ds(x, lag, trim='both', dropex=1); own = add_constant(dta[:, 1:lag + 1], prepend=False); joint = add_constant(dta[:, 1:], prepend=False)
        if joint.shape[1] == dta.shape[1] - 1 or int(np.sum(np.max(joint, axis=0) == np.min(joint, axis=0))) != 1:
            raise InfeasibleTestError('The x values include a column with constant values and so the test statistic cannot be computed.')
        small, big = OLS(dta[:, 0], own).fit(), OLS(dta[:, 0], joint).fit(); tss = big.centered_tss if big.model.k_constant else big.uncentered_tss
        if tss == 0 or big.ssr == 0 or big.rsquared != big.rsquared or big.ssr / tss < 2.220446049250313e-16:
            raise InfeasibleTestError('The Granger causality test statistic cannot be computed because the VAR has a perfect fit of the data.')
        result = {}; f1 = (small.ssr - big.ssr) / big.ssr / lag * big.df_resid
        result['ssr_ftest'] = (f1, float(_st.f.sf(f1, lag, big.df_resid)), big.df_resid, lag)
        f2 = small.nobs * (small.ssr - big.ssr) / big.ssr; result['ssr_chi2test'] = (f2, float(_st.chi2.sf(f2, lag)), lag)
        lr = -2 * (small.llf - big.llf); result['lrtest'] = (lr, float(_st.chi2.sf(lr, lag)), lag)
        r = np.column_stack([np.zeros((lag, lag)), np.eye(lag), np.zeros((lag, 1))]); ft = big.f_test(r)
        result['params_ftest'] = (float(ft.fvalue), float(ft.pvalue), ft.df_denom, ft.df_num); out[lag] = (result, [small, big, r])
    return out


def innovations_algo(acov, nobs=None, rtol=None):
    """The innovations algorithm: (theta, the prediction error variances) from the autocovariances of a stationary series"""
    acov = _vec(acov, 'acov'); max_lag = acov.shape[0] - 1; nobs = acov.shape[0] if nobs is None else int(nobs)
    if nobs < 1: raise ValueError('nobs must be a positive integer')
    v = np.zeros(nobs + 1); v[0] = float(acov[0]); theta = np.zeros((nobs + 1, max_lag + 1)); a = acov.tolist(); n = nobs
    for i in range(1, nobs):
        for k in range(max(i - max_lag, 0), i):
            sub = 0.0
            for j in range(max(i - max_lag, 0), k): sub += float(theta[k, k - j]) * float(theta[i, i - j]) * float(v[j])
            theta[i, i - k] = 1.0 / float(v[k]) * (a[i - k] - sub)
        v[i] = a[0]
        for j in range(max(i - max_lag, 0), i): v[i] = float(v[i]) - float(theta[i, i - j]) ** 2 * float(v[j])
        if i >= 10 and rtol is not None and float(v[i - 10]) - float(v[i]) < rtol * a[0]:
            v[i + 1:] = float(v[i]); theta[i + 1:] = theta[i]; break
    return theta[:n, 1:], v[:n]


def innovations_filter(endog, theta):
    """The one-step prediction errors of endog given the theta of innovations_algo"""
    endog = _vec(endog, 'endog'); theta = asfloat(theta); nobs = endog.shape[0]; k = theta.shape[1]; u = np.empty(nobs); u[0] = float(endog[0])
    if theta.ndim != 2 or theta.shape[0] != nobs: raise ValueError('theta must be (nobs, q) where q is the moder order')
    for i in range(1, nobs):
        if i < k: hat = float(theta[i, :i] @ u[:i][::-1])
        else: hat = float(theta[i] @ u[i - k:i][::-1])
        u[i] = float(endog[i]) - hat
    return u


def breakvar_heteroskedasticity_test(resid, subset_length=1 / 3, alternative='two-sided', use_f=True):
    """Whether the variance of the last part of the residuals differs from that of the first part: (statistic, p-value)"""
    alternative = {'i': 'increasing', 'inc': 'increasing', 'd': 'decreasing', 'dec': 'decreasing', '2': 'two-sided', '2-sided': 'two-sided'}.get(str(alternative).lower(), str(alternative).lower())
    if alternative not in ('increasing', 'decreasing', 'two-sided'): raise ValueError("alternative must be 'increasing', 'decreasing' or 'two-sided'")
    sq = asfloat(resid) ** 2
    if sq.ndim == 1: sq = sq.reshape(-1, 1)
    nobs = sq.shape[0]; h = int(round(nobs * subset_length)) if 0 < subset_length < 1 else int(subset_length)
    num, den = sq[-h:], sq[:h]; num_dof, den_dof = np.sum(~np.isnan(num), axis=0), np.sum(~np.isnan(den), axis=0)
    num_sum, den_sum = np.nansum(num, axis=0), np.nansum(den, axis=0)
    num_sum = np.where(num_dof < 2, np.nan, num_sum); den_sum = np.where(den_dof < 2, np.nan, den_sum); stat = num_sum / den_sum
    if use_f: lower, upper = (lambda s: _st.f.cdf(s, num_dof, den_dof)), (lambda s: _st.f.sf(s, num_dof, den_dof))
    else: lower, upper = (lambda s: _st.chi2.cdf(num_dof * s, den_dof)), (lambda s: _st.chi2.sf(num_dof * s, den_dof))
    if alternative == 'increasing': p = upper(stat)
    elif alternative == 'decreasing': stat = 1.0 / stat; p = upper(stat)
    else: p = 2 * np.minimum(lower(stat), upper(stat))
    p = np.atleast_1d(np.asarray(p))
    return (float(stat[0]), float(p[0])) if stat.shape[0] == 1 else (stat, p)


def arma_order_select_ic(y, max_ar=4, max_ma=2, ic='bic', trend='c', model_kw=None, fit_kw=None):
    """The information criteria of ARMA(p, q) for every p <= max_ar and q <= max_ma, and the order with the smallest of each"""
    import vectorphile.pandas as pd
    from .arima.model import ARIMA
    ics = [ic] if isinstance(ic, str) else list(ic); model_kw, fit_kw = model_kw or {}, fit_kw or {}
    tables = {name: np.full((max_ar + 1, max_ma + 1), float('nan')) for name in ics}
    for p in range(max_ar + 1):
        for q in range(max_ma + 1):
            try: res = ARIMA(y, order=(p, 0, q), trend=trend, **model_kw).fit(**fit_kw)
            except Exception:      # noqa: BLE001  (an order that cannot be fitted stays nan, as in statsmodels)
                continue
            for name in ics: tables[name][p, q] = getattr(res, name)
    out = {}
    for name in ics:
        t = tables[name]; flat = np.where(np.isnan(t), float('inf'), t); best = int(np.argmin(flat)); out[name + '_min_order'] = (best // (max_ma + 1), best % (max_ma + 1))
        out[name] = pd.DataFrame(t, index=list(range(max_ar + 1)), columns=list(range(max_ma + 1)))          # rows: the AR order, columns: the MA order
    from ..tools.tools import Bunch
    return Bunch(out)
