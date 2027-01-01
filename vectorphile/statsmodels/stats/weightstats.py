"""Weighted descriptive statistics, t-tests, z-tests and equivalence tests (statsmodels.stats.weightstats)"""
import math

import vectorphile.numpy as np
from vectorphile.scipy import stats as _st

from ..tools.tools import asfloat

__all__ = ['DescrStatsW', 'CompareMeans', 'ttest_ind', 'ttost_ind', 'ttost_paired', 'ztest', 'ztost', 'zconfint', '_tstat_generic', '_tconfint_generic', '_zstat_generic', '_zstat_generic2', '_zconfint_generic', '_tost_generic']


def _out(v): return float(v) if np.ndim(v) == 0 else v


def _tstat_generic(value1, value2, std_diff, dof, alternative, diff=0):
    """(t, p-value) for value1 - value2 against diff"""
    tstat = (value1 - value2 - diff) / std_diff
    if alternative in ('two-sided', '2-sided', '2s'): pvalue = _st.t.sf(np.abs(tstat), dof) * 2
    elif alternative in ('larger', 'l'): pvalue = _st.t.sf(tstat, dof)
    elif alternative in ('smaller', 's'): pvalue = _st.t.cdf(tstat, dof)
    else: raise ValueError('invalid alternative')
    return _out(tstat), _out(pvalue)


def _tconfint_generic(mean, std_mean, dof, alpha, alternative):
    if alternative in ('two-sided', '2-sided', '2s'): q = _st.t.ppf(1 - alpha / 2.0, dof); lower, upper = mean - q * std_mean, mean + q * std_mean
    elif alternative in ('larger', 'l'): q = _st.t.ppf(alpha, dof); lower, upper = mean + q * std_mean, np.inf + 0 * np.asarray(mean)
    elif alternative in ('smaller', 's'): q = _st.t.ppf(1 - alpha, dof); lower, upper = -np.inf + 0 * np.asarray(mean), mean + q * std_mean
    else: raise ValueError('invalid alternative')
    return _out(lower), _out(upper)


def _zstat_generic(value1, value2, std_diff, alternative, diff=0):
    zstat = (value1 - value2 - diff) / std_diff
    if alternative in ('two-sided', '2-sided', '2s'): pvalue = _st.norm.sf(np.abs(zstat)) * 2
    elif alternative in ('larger', 'l'): pvalue = _st.norm.sf(zstat)
    elif alternative in ('smaller', 's'): pvalue = _st.norm.cdf(zstat)
    else: raise ValueError('invalid alternative')
    return _out(zstat), _out(pvalue)


def _zstat_generic2(value, std, alternative): return _zstat_generic(value, 0, std, alternative)


def _zconfint_generic(mean, std_mean, alpha, alternative):
    if alternative in ('two-sided', '2-sided', '2s'): q = float(_st.norm.ppf(1 - alpha / 2.0)); lower, upper = mean - q * std_mean, mean + q * std_mean
    elif alternative in ('larger', 'l'): q = float(_st.norm.ppf(alpha)); lower, upper = mean + q * std_mean, np.inf + 0 * np.asarray(mean)
    elif alternative in ('smaller', 's'): q = float(_st.norm.ppf(1 - alpha)); lower, upper = -np.inf + 0 * np.asarray(mean), mean + q * std_mean
    else: raise ValueError('invalid alternative')
    return _out(lower), _out(upper)


def _tost_generic(mean1, mean2, std_diff, dof, low, upp): 
    t1, pv1 = _tstat_generic(mean1, mean2, std_diff, dof, 'larger', diff=low); t2, pv2 = _tstat_generic(mean1, mean2, std_diff, dof, 'smaller', diff=upp)
    return np.maximum(pv1, pv2), (t1, pv1), (t2, pv2)


class DescrStatsW:
    """Means, variances, tests and intervals of data whose rows carry weights (frequencies by default, ddof as in var)"""

    def __init__(self, data, weights=None, ddof=0):
        self.data = asfloat(data.to_numpy() if hasattr(data, 'to_numpy') else data)
        self.weights = np.ones(self.data.shape[0]) if weights is None else asfloat(weights).reshape(-1).astype('float64')
        self.ddof = ddof

    @property
    def sum_weights(self): return float(np.sum(self.weights))
    nobs = sum_weights
    @property
    def sum(self): return _out(self.data.T @ self.weights)
    @property
    def mean(self): return _out((self.data.T @ self.weights) / self.sum_weights)
    @property
    def demeaned(self): return self.data - self.mean
    @property
    def sumsquares(self): return _out((self.demeaned ** 2).T @ self.weights)
    def var_ddof(self, ddof=0): return _out(np.asarray(self.sumsquares) / (self.sum_weights - ddof))
    def std_ddof(self, ddof=0): return _out(np.sqrt(np.asarray(self.var_ddof(ddof=ddof))))
    @property
    def var(self): return self.var_ddof(self.ddof)
    @property
    def _var(self): return self.var_ddof(0)
    @property
    def std(self): return _out(np.sqrt(np.asarray(self.var)))
    @property
    def std_mean(self):
        """The standard error of the mean"""
        std = np.asarray(self.std)
        if self.ddof != 0: std = std * math.sqrt((self.sum_weights - self.ddof) / self.sum_weights)
        return _out(std / math.sqrt(self.sum_weights - 1))
    @property
    def cov(self):
        d = self.demeaned; d = d[:, None] if d.ndim == 1 else d
        return (d.T * self.weights) @ d / (self.sum_weights - self.ddof)
    @property
    def corrcoef(self): c = self.cov; s = np.sqrt(np.diag(c)); return c / s / s[:, None]

    def quantile(self, probs, return_pandas=True):
        """Weighted quantiles: the value where the cumulative weight reaches each share, averaged with the next value when it does so exactly"""
        probs = np.atleast_1d(asfloat(probs)).tolist(); data = self.data[:, None] if self.data.ndim == 1 else self.data; cols = []
        for j in range(data.shape[1]):
            order = np.argsort(data[:, j]).tolist(); x = data[order, j].tolist(); cw = np.cumsum(self.weights[order]).tolist(); total = cw[-1]; out = []
            for pr in probs:
                target = pr * total; i = 0
                while i < len(cw) - 1 and cw[i] < target: i += 1
                out.append((x[i] + x[min(i + 1, len(x) - 1)]) / 2 if cw[i] == target else x[i])
            cols.append(out)
        res = np.asarray(cols, dtype='float64').T
        if not return_pandas: return res[:, 0] if self.data.ndim == 1 else res
        import vectorphile.pandas as pd
        return pd.Series(res[:, 0].tolist(), index=probs) if self.data.ndim == 1 else pd.DataFrame({'col%d' % j: res[:, j].tolist() for j in range(res.shape[1])}, index=probs)

    def tconfint_mean(self, alpha=0.05, alternative='two-sided'): return _tconfint_generic(self.mean, self.std_mean, self.sum_weights - 1, alpha, alternative)
    def zconfint_mean(self, alpha=0.05, alternative='two-sided'): return _zconfint_generic(self.mean, self.std_mean, alpha, alternative)

    def ttest_mean(self, value=0, alternative='two-sided'):
        """(t, p-value, degrees of freedom) for the mean against value"""
        dof = self.sum_weights - 1; t, p = _tstat_generic(self.mean, 0, self.std_mean, dof, alternative, diff=value)
        return t, p, dof

    def ztest_mean(self, value=0, alternative='two-sided'): return _zstat_generic(self.mean, 0, self.std_mean, alternative, diff=value)

    def ttost_mean(self, low, upp):
        t1, pv1, df1 = self.ttest_mean(low, alternative='larger'); t2, pv2, df2 = self.ttest_mean(upp, alternative='smaller')
        return _out(np.maximum(pv1, pv2)), (t1, pv1, df1), (t2, pv2, df2)

    def ztost_mean(self, low, upp):
        t1, pv1 = self.ztest_mean(low, alternative='larger'); t2, pv2 = self.ztest_mean(upp, alternative='smaller')
        return _out(np.maximum(pv1, pv2)), (t1, pv1), (t2, pv2)

    def get_compare(self, other, weights=None):
        if not isinstance(other, DescrStatsW): other = DescrStatsW(other, weights=weights)
        return CompareMeans(self, other)

    def asrepeats(self):
        """The data with each row repeated as often as its weight says"""
        w = self.weights.astype('int64').tolist()
        return self.data[[i for i, k in enumerate(w) for _ in range(k)]]


class CompareMeans:
    """Two samples (DescrStatsW each): the difference of their means, tested and bounded"""

    def __init__(self, d1, d2): self.d1, self.d2 = d1, d2

    @classmethod
    def from_data(cls, data1, data2, weights1=None, weights2=None, ddof1=0, ddof2=0, usevar='pooled'): return cls(DescrStatsW(data1, weights=weights1, ddof=ddof1), DescrStatsW(data2, weights=weights2, ddof=ddof2))

    @property
    def std_meandiff_pooledvar(self):
        d1, d2 = self.d1, self.d2; var_pooled = (np.asarray(d1.sumsquares) + np.asarray(d2.sumsquares)) / (d1.nobs - 1 + d2.nobs - 1)
        return _out(np.sqrt(var_pooled * (1.0 / d1.nobs + 1.0 / d2.nobs)))
    @property
    def std_meandiff_separatevar(self):
        d1, d2 = self.d1, self.d2
        return _out(np.sqrt(np.asarray(d1._var) / (d1.nobs - 1) + np.asarray(d2._var) / (d2.nobs - 1)))

    def dof_satt(self):
        """Satterthwaite's degrees of freedom for unequal variances"""
        d1, d2 = self.d1, self.d2; sem1, sem2 = np.asarray(d1._var) / (d1.nobs - 1), np.asarray(d2._var) / (d2.nobs - 1); semsum = sem1 + sem2
        return _out(1.0 / ((sem1 / semsum) ** 2 / (d1.nobs - 1) + (sem2 / semsum) ** 2 / (d2.nobs - 1)))

    def _std_dof(self, usevar):
        if usevar == 'pooled': return self.std_meandiff_pooledvar, self.d1.nobs - 1 + self.d2.nobs - 1
        if usevar == 'unequal': return self.std_meandiff_separatevar, self.dof_satt()
        raise ValueError('usevar can only be "pooled" or "unequal"')

    def ttest_ind(self, alternative='two-sided', usevar='pooled', value=0):
        stdm, dof = self._std_dof(usevar); t, p = _tstat_generic(self.d1.mean, self.d2.mean, stdm, dof, alternative, diff=value)
        return t, p, dof

    def ztest_ind(self, alternative='two-sided', usevar='pooled', value=0):
        stdm, _ = self._std_dof(usevar)
        return _zstat_generic(self.d1.mean, self.d2.mean, stdm, alternative, diff=value)

    def tconfint_diff(self, alpha=0.05, alternative='two-sided', usevar='pooled'):
        stdm, dof = self._std_dof(usevar)
        return _tconfint_generic(np.asarray(self.d1.mean) - np.asarray(self.d2.mean), stdm, dof, alpha, alternative)

    def zconfint_diff(self, alpha=0.05, alternative='two-sided', usevar='pooled'):
        stdm, _ = self._std_dof(usevar)
        return _zconfint_generic(np.asarray(self.d1.mean) - np.asarray(self.d2.mean), stdm, alpha, alternative)

    def ttost_ind(self, low, upp, usevar='pooled'):
        tt1 = self.ttest_ind(alternative='larger', usevar=usevar, value=low); tt2 = self.ttest_ind(alternative='smaller', usevar=usevar, value=upp)
        return _out(np.maximum(tt1[1], tt2[1])), tt1, tt2

    def ztost_ind(self, low, upp, usevar='pooled'):
        tt1 = self.ztest_ind(alternative='larger', usevar=usevar, value=low); tt2 = self.ztest_ind(alternative='smaller', usevar=usevar, value=upp)
        return _out(np.maximum(tt1[1], tt2[1])), tt1, tt2

    def summary(self, use_t=True, alpha=0.05, usevar='pooled', value=0):
        d1, d2 = self.d1, self.d2; diff = np.asarray(d1.mean) - np.asarray(d2.mean)
        if use_t: tstat, pvalue, _ = self.ttest_ind(usevar=usevar, value=value); ci = self.tconfint_diff(alpha=alpha, usevar=usevar); se = self._std_dof(usevar)[0]; name = 't'
        else: tstat, pvalue = self.ztest_ind(usevar=usevar, value=value); ci = self.zconfint_diff(alpha=alpha, usevar=usevar); se = self._std_dof(usevar)[0]; name = 'z'
        head = '%-12s %10s %10s %10s %10s %10s %10s' % ('', 'coef', 'std err', name, 'P>|%s|' % name, '[%.3f' % (alpha / 2), '%.3f]' % (1 - alpha / 2))
        return '%s\n%s\n%-12s %10.4f %10.4f %10.3f %10.3f %10.3f %10.3f' % (head, '-' * len(head), 'subset #1', float(diff), float(se), float(tstat), float(pvalue), float(ci[0]), float(ci[1]))


def ttest_ind(x1, x2, alternative='two-sided', usevar='pooled', weights=(None, None), value=0):
    """The t-test that two independent samples have the same mean (or differ by value): (t, p-value, degrees of freedom)"""
    return CompareMeans(DescrStatsW(x1, weights=weights[0], ddof=0), DescrStatsW(x2, weights=weights[1], ddof=0)).ttest_ind(alternative=alternative, usevar=usevar, value=value)


def ttost_ind(x1, x2, low, upp, usevar='pooled', weights=(None, None), transform=None):
    """Two one-sided t-tests that the difference of two means lies between low and upp (equivalence)"""
    if transform:
        x1, x2 = transform(asfloat(x1)), transform(asfloat(x2)); low, upp = transform(low), transform(upp)
    return CompareMeans(DescrStatsW(x1, weights=weights[0], ddof=0), DescrStatsW(x2, weights=weights[1], ddof=0)).ttost_ind(low, upp, usevar=usevar)


def ttost_paired(x1, x2, low, upp, transform=None, weights=None):
    if transform:
        x1, x2 = transform(asfloat(x1)), transform(asfloat(x2)); low, upp = transform(low), transform(upp)
    dd = DescrStatsW(asfloat(x1) - asfloat(x2), weights=weights, ddof=0); t1, pv1, df1 = dd.ttest_mean(low, alternative='larger'); t2, pv2, df2 = dd.ttest_mean(upp, alternative='smaller')
    return _out(np.maximum(pv1, pv2)), (t1, pv1, df1), (t2, pv2, df2)


def _z_pieces(x1, x2, usevar, ddof):
    if usevar not in ('pooled', 'unequal'): raise NotImplementedError('usevar can only be "pooled" or "unequal"')
    x1 = asfloat(x1); nobs1 = x1.shape[0]; m1 = np.mean(x1, axis=0); v1 = np.var(x1, axis=0)
    if x2 is not None:
        x2 = asfloat(x2); nobs2 = x2.shape[0]; m2 = np.mean(x2, axis=0); v2 = np.var(x2, axis=0)
        if usevar == 'pooled': var = (nobs1 * v1 + nobs2 * v2) / (nobs1 + nobs2 - 2 * ddof) * (1.0 / nobs1 + 1.0 / nobs2)
        else: var = v1 / (nobs1 - ddof) + v2 / (nobs2 - ddof)
    else: var = v1 / (nobs1 - ddof); m2 = 0
    return m1, m2, np.sqrt(var)


def ztest(x1, x2=None, value=0, alternative='two-sided', usevar='pooled', ddof=1.0):
    """The z-test of one mean against value, or of two means against each other: (z, p-value)"""
    m1, m2, std_diff = _z_pieces(x1, x2, usevar, ddof)
    return _zstat_generic(m1, m2, std_diff, alternative, diff=value)


def zconfint(x1, x2=None, value=0, alpha=0.05, alternative='two-sided', usevar='pooled', ddof=1.0):
    m1, m2, std_diff = _z_pieces(x1, x2, usevar, ddof)
    return _zconfint_generic(m1 - m2, std_diff, alpha, alternative)


def ztost(x1, low, upp, x2=None, usevar='pooled', ddof=1.0):
    tt1 = ztest(x1, x2, alternative='larger', usevar=usevar, value=low, ddof=ddof); tt2 = ztest(x1, x2, alternative='smaller', usevar=usevar, value=upp, ddof=ddof)
    return _out(np.maximum(tt1[1], tt2[1])), tt1, tt2
