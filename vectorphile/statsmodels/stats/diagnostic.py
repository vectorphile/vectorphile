"""Tests of a fitted model's assumptions: autocorrelation, unequal variance, functional form and normality (statsmodels.stats.diagnostic)"""
import math

import vectorphile.numpy as np
from vectorphile.scipy import stats as _st

from ..regression.linear_model import OLS
from ..tools.tools import asfloat

__all__ = ['acorr_ljungbox', 'acorr_breusch_godfrey', 'acorr_lm', 'het_arch', 'het_breuschpagan', 'het_white', 'het_goldfeldquandt', 'linear_reset', 'linear_rainbow', 'linear_harvey_collier', 'normal_ad', 'anderson_statistic',
           'breaks_cusumolsresid', 'recursive_olsresiduals', 'spec_white']


def _vector(x): return asfloat(x.to_numpy() if hasattr(x, 'to_numpy') else x).reshape(-1)


def _lagged(x, lags):
    """For a series x the table [1, x[t-1], ..., x[t-lags]] and x[t], for t from lags on"""
    n = x.shape[0]
    return np.column_stack([np.ones(n - lags)] + [x[lags - j:n - j] for j in range(1, lags + 1)]), x[lags:]


def acorr_ljungbox(x, lags=None, boxpierce=False, model_df=0, period=None, return_df=True, auto_lag=False):
    """Ljung and Box's test that the first autocorrelations are all zero: a table with lb_stat and lb_pvalue for each lag"""
    from ..tsa.stattools import acf
    import vectorphile.pandas as pd
    x = _vector(x); nobs = x.shape[0]
    if auto_lag: raise NotImplementedError('auto_lag is not available in vectorphile.statsmodels; pass the lags')
    if period is not None and lags is None: lags = list(range(1, min(nobs // 5, 2 * period) + 1))
    elif lags is None: lags = list(range(1, min(nobs // 5, 10) + 1))
    elif isinstance(lags, (int, np.integer)): lags = list(range(1, int(lags) + 1))
    else: lags = [int(v) for v in (lags.tolist() if hasattr(lags, 'tolist') else lags)]
    maxlag = max(lags); sacf = acf(x, nlags=maxlag, fft=False); r2 = sacf[1:maxlag + 1] ** 2
    q = (nobs * (nobs + 2) * np.cumsum(r2 / (nobs - np.arange(1, maxlag + 1)))).tolist(); idx = [l - 1 for l in lags]
    pick = lambda values: [values[i] for i in idx]                       # noqa: E731
    pval = lambda stats: [float(_st.chi2.sf(s, l - model_df)) if l - model_df > 0 else math.nan for s, l in zip(stats, lags)]      # noqa: E731
    out = {'lb_stat': pick(q), 'lb_pvalue': pval(pick(q))}
    if boxpierce: bp = (nobs * np.cumsum(r2)).tolist(); out['bp_stat'] = pick(bp); out['bp_pvalue'] = pval(pick(bp))
    return pd.DataFrame(out, index=lags)


def acorr_lm(resid, nlags=None, store=False, *, period=None, ddof=0, cov_type='nonrobust', cov_kwds=None):
    """The Lagrange-multiplier test for autocorrelation: regress the series on its own lags: (lm, its p-value, F, its p-value)"""
    resid = _vector(resid); nobs = resid.shape[0]
    maxlag = min(nobs // 5, 2 * period) if (period is not None and nlags is None) else (min(10, nobs // 5) if nlags is None else int(nlags))
    x, y = _lagged(resid, maxlag); nobs = y.shape[0]; res = OLS(y, x).fit(cov_type=cov_type, cov_kwds=cov_kwds)
    fval, fpval = float(res.fvalue), float(res.f_pvalue)
    if cov_type == 'nonrobust': lm = (nobs - ddof) * float(res.rsquared); lmpval = float(_st.chi2.sf(lm, maxlag))
    else:
        t = res.wald_test(np.column_stack([np.zeros((maxlag, 1)), np.eye(maxlag)]), use_f=False, scalar=True); lm, lmpval = float(t.statistic), float(t.pvalue)
    return lm, lmpval, fval, fpval


def het_arch(resid, nlags=None, store=False, ddof=0):
    """Engle's test for variance that depends on earlier squared residuals"""
    return acorr_lm(_vector(resid) ** 2, nlags=nlags, store=store, ddof=ddof)


def acorr_breusch_godfrey(res, nlags=None, store=False):
    """Breusch and Godfrey's test for autocorrelated residuals of a regression: (lm, its p-value, F, its p-value)"""
    x = _vector(res.resid); exog_old = res.model.exog; nobs = x.shape[0]
    if nlags is None: nlags = min(10, nobs // 5)
    x = np.concatenate([np.zeros(nlags), x]); lags, short = _lagged(x, nlags); nobs = short.shape[0]
    exog = lags if exog_old is None else np.column_stack([exog_old, lags]); k_vars = exog.shape[1]
    fit = OLS(short, exog).fit(); ft = fit.f_test(np.eye(nlags, k_vars, k_vars - nlags))
    lm = nobs * float(fit.rsquared)
    return lm, float(_st.chi2.sf(lm, nlags)), float(ft.fvalue), float(ft.pvalue)


def het_breuschpagan(resid, exog_het, robust=True):
    """Breusch and Pagan's test that the residual variance does not depend on exog_het (which must hold a constant)"""
    x = asfloat(exog_het); y = _vector(resid) ** 2
    if not robust: y = y / float(np.mean(y))
    nobs, nvars = x.shape; fit = OLS(y, x).fit()
    lm = nobs * float(fit.rsquared) if robust else float(fit.ess) / 2
    return lm, float(_st.chi2.sf(lm, nvars - 1)), float(fit.fvalue), float(fit.f_pvalue)


def het_white(resid, exog):
    """White's test: the squared residuals against the regressors, their squares and their products"""
    x = asfloat(exog); y = _vector(resid)
    if x.ndim == 1 or x.shape[1] < 2: raise ValueError('White\'s heteroskedasticity test requires exog to have at least two columns where one is a constant.')
    i0, i1 = np.triu_indices(x.shape[1]); cross = x[:, i0.tolist()] * x[:, i1.tolist()]; nobs = cross.shape[0]
    fit = OLS(y ** 2, cross).fit(); lm = nobs * float(fit.rsquared)
    return lm, float(_st.chi2.sf(lm, fit.df_model)), float(fit.fvalue), float(fit.f_pvalue)


def spec_white(resid, exog):
    """White's two-moment specification test: (statistic, p-value, degrees of freedom)"""
    x = asfloat(exog); e = _vector(resid)
    if x.ndim == 1 or x.shape[1] < 2: raise ValueError('White\'s specification test requires at least two columns where one is a constant.')
    i0, i1 = np.triu_indices(x.shape[1]); cross = x[:, i0.tolist()] * x[:, i1.tolist()]; keep = (np.max(cross, axis=0) != np.min(cross, axis=0)).tolist()
    cross = cross[:, [j for j, k in enumerate(keep) if k]]; nobs = cross.shape[0]; sqe = e * e; sqmndevs = sqe - float(np.mean(sqe))
    d = cross.T @ sqmndevs; devx = cross - np.mean(cross, axis=0); devx = devx * sqmndevs[:, None]; b = devx.T @ devx
    stat = float(d @ np.linalg.solve(b, d)); dof = cross.shape[1]
    return stat, float(_st.chi2.sf(stat, dof)), dof


def het_goldfeldquandt(y, x, idx=None, split=None, drop=None, alternative='increasing', store=False):
    """Goldfeld and Quandt's test: the residual variance of the last part of the sample against the first: (F, p-value, 'increasing' or the like)"""
    x = asfloat(x); y = _vector(y); nobs = x.shape[0]
    if split is None: split = nobs // 2
    elif 0 < split < 1: split = int(nobs * split)
    start2 = split if drop is None else (split + int(nobs * drop) if 0 < drop < 1 else split + drop)
    if idx is not None: order = np.argsort(x[:, idx]).tolist(); y = y[order]; x = x[order]
    r1 = OLS(y[:split], x[:split]).fit(); r2 = OLS(y[start2:], x[start2:]).fit(); fval = float(r2.mse_resid) / float(r1.mse_resid)
    alt = alternative.lower()
    if alt in ('i', 'inc', 'increasing'): fpval = float(_st.f.sf(fval, r1.df_resid, r2.df_resid)); ordering = 'increasing'
    elif alt in ('d', 'dec', 'decreasing'): fpval = float(_st.f.sf(1.0 / fval, r2.df_resid, r1.df_resid)); ordering = 'decreasing'
    elif alt in ('2', '2-sided', 'two-sided'): fpval = 2 * min(float(_st.f.cdf(fval, r2.df_resid, r1.df_resid)), float(_st.f.sf(fval, r2.df_resid, r1.df_resid))); ordering = 'two-sided'
    else: raise ValueError('invalid alternative')
    return fval, fpval, ordering


def linear_reset(res, power=3, test_type='fitted', use_f=False, cov_type='nonrobust', cov_kwargs=None):
    """Ramsey's RESET test: do powers of the fitted values (or of the regressors) add anything to the regression?"""
    if test_type not in ('fitted', 'exog', 'princomp'): raise ValueError("test_type must be one of: 'fitted', 'exog', 'princomp'")
    if test_type == 'princomp': raise NotImplementedError('test_type="princomp" is not available in vectorphile.statsmodels')
    exog = res.model.exog; powers = list(range(2, power + 1)) if isinstance(power, (int, np.integer)) else [int(p) for p in power]
    if min(powers) < 2: raise ValueError('power must contains distinct integers all >= 2')
    if test_type == 'fitted': aug = _vector(res.fittedvalues)[:, None]
    else:
        keep = (np.max(exog, axis=0) != np.min(exog, axis=0)).tolist(); aug = exog[:, [j for j, k in enumerate(keep) if k]]
    aug = np.column_stack([aug ** p for p in powers]); fit = type(res.model)(res.model.endog, np.column_stack([exog, aug])).fit(cov_type=cov_type, cov_kwds=cov_kwargs)
    nrestr = aug.shape[1]; nparams = np.asarray(fit.params).shape[0]
    return fit.wald_test(np.eye(nrestr, nparams, nparams - nrestr), use_f=use_f, scalar=True)


def linear_rainbow(res, frac=0.5, order_by=None, use_distance=False, center=None):
    """The rainbow test for linearity: does the middle part of the sample fit better than the whole? (F, p-value)"""
    if use_distance or center is not None: raise NotImplementedError('use_distance and center are not available in vectorphile.statsmodels')
    nobs = int(res.nobs); endog, exog = res.model.endog, res.model.exog
    if order_by is not None:
        if hasattr(order_by, 'shape'): order = np.asarray(order_by).astype('int64').reshape(-1).tolist()          # an array is the order itself: row numbers
        else:
            names = [order_by] if isinstance(order_by, str) else list(order_by); table = res.model.data.orig_exog
            if not hasattr(table, 'columns') or any(n not in list(table.columns) for n in names):
                raise TypeError('order_by must contain valid column names from the exog data used to construct res,and exog must be a pandas DataFrame.')
            keys = [np.asarray(table[n].to_numpy()).tolist() for n in names]; order = sorted(range(nobs), key=lambda i: tuple(k[i] for k in keys))
        endog, exog = endog[order], exog[order]
    low = int(math.ceil(0.5 * (1 - frac) * nobs)); upp = int(math.floor(low + frac * nobs))
    mid = OLS(endog[low:upp], exog[low:upp]).fit(); n_mid = upp - low; ss_mid, ss = float(mid.ssr), float(res.ssr)
    fstat = (ss - ss_mid) / (nobs - n_mid) / ss_mid * mid.df_resid
    return fstat, float(_st.f.sf(fstat, nobs - n_mid, mid.df_resid))


def recursive_olsresiduals(res, skip=None, lamda=0.0, alpha=0.95, order_by=None):
    """Recursive least squares: (residuals, parameters, fitted values, their variance, standardized residuals, their cumulative sum, its confidence band)"""
    y, x = res.model.endog, res.model.exog
    if order_by is not None: order = np.argsort(_vector(order_by)).tolist(); y, x = y[order], x[order]
    nobs, nvars = x.shape; skip = nvars if skip is None else int(skip)
    rparams = np.full((nobs, nvars), math.nan); rresid = np.full(nobs, math.nan); rypred = np.full(nobs, math.nan); rvarraw = np.full(nobs, math.nan)
    x0, y0 = x[:skip], y[:skip]; XTXi = np.linalg.inv(x0.T @ x0 + lamda * np.eye(nvars)); beta = XTXi @ (x0.T @ y0); rparams[skip - 1] = beta
    last = x[skip - 1]; rypred[skip - 1] = float(last @ beta); rresid[skip - 1] = float(y[skip - 1]) - float(last @ beta); rvarraw[skip - 1] = 1 + float(last @ (XTXi @ last))
    for i in range(skip, nobs):
        xi = x[i]; yp = float(xi @ beta); rypred[i] = yp; resid = float(y[i]) - yp; rresid[i] = resid
        tmp = XTXi @ xi; ft = 1.0 + float(xi @ tmp); XTXi = XTXi - np.outer(tmp, tmp) / ft; beta = beta + tmp * (resid / ft); rparams[i] = beta; rvarraw[i] = ft
    rresid_scaled = rresid / np.sqrt(rvarraw); nrr = nobs - skip; sigma2 = float(np.var(rresid_scaled[skip:], ddof=1)); rresid_standardized = rresid_scaled / math.sqrt(sigma2)
    rcusum = np.cumsum(rresid_standardized[skip - 1:])
    a = 1.143 if alpha == 0.90 else 0.948 if alpha == 0.95 else 0.850 if alpha == 0.99 else None
    if a is None: raise ValueError('alpha can only be 0.9, 0.95 or 0.99')
    crit = a * math.sqrt(nrr) + 2 * a * np.arange(0, nobs - skip) / math.sqrt(nrr)
    return rresid, rparams, rypred, rresid_standardized, rresid_scaled, rcusum, np.asarray([(-crit).tolist(), crit.tolist()])


def linear_harvey_collier(res, order_by=None, skip=None):
    """Harvey and Collier's test for linearity: a t-test that the recursive residuals have mean zero"""
    rr = recursive_olsresiduals(res, skip=skip, alpha=0.95, order_by=order_by)
    return _st.ttest_1samp(rr[3][3:], 0)          # statsmodels always starts at the fourth residual, whatever the number of regressors


def anderson_statistic(x, dist='norm', fit=True, params=(), axis=0):
    """The Anderson-Darling statistic against the normal distribution (with estimated mean and spread) or against a given cdf"""
    y = np.sort(_vector(x)); n = y.shape[0]
    if fit:
        if dist != 'norm': raise ValueError("dist must be 'norm' when fit is True")
        z = _st.norm.cdf((y - float(np.mean(y))) / float(np.std(y, ddof=1)))
    else: z = dist(y, *params) if callable(dist) else _st.norm.cdf(y, *params)
    i = np.arange(1, n + 1, dtype='float64')
    return float(-n - np.sum((2 * i - 1) / n * (np.log(z) + np.log1p(-z[::-1]))))


def normal_ad(x, axis=0):
    """The Anderson-Darling test for normality with unknown mean and variance: (statistic, p-value)"""
    x = _vector(x); ad2 = anderson_statistic(x, dist='norm', fit=True); n = x.shape[0]; a = ad2 * (1 + 0.75 / n + 2.25 / n ** 2)
    if 0.0 <= a < 0.2: p = 1 - math.exp(-13.436 + 101.14 * a - 223.73 * a ** 2)
    elif a < 0.34: p = 1 - math.exp(-8.318 + 42.796 * a - 59.938 * a ** 2)
    elif a < 0.6: p = math.exp(0.9177 - 4.279 * a - 1.38 * a ** 2)
    elif a <= 13: p = math.exp(1.2937 - 5.709 * a + 0.0186 * a ** 2)
    else: p = 0.0
    return ad2, p


def breaks_cusumolsresid(resid, ddof=0):
    """The CUSUM test for a break in the parameters, from least-squares residuals: (sup statistic, p-value, critical values)"""
    resid = _vector(resid); nobs = resid.shape[0]; s2 = float(np.sum(resid ** 2))
    if ddof > 0: s2 = s2 / (nobs - ddof) * nobs
    sup_b = float(np.max(np.abs(np.cumsum(resid) / math.sqrt(s2))))
    return sup_b, float(_st.kstwobign.sf(sup_b)), [(1, 1.63), (5, 1.36), (10, 1.22)]
