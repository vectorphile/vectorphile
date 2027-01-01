"""Tests and confidence intervals for proportions (statsmodels.stats.proportion)"""
import math

import vectorphile.numpy as np
from vectorphile.scipy import stats as _st

from ..tools.tools import asfloat

__all__ = ['proportion_confint', 'proportions_ztest', 'proportions_ztost', 'proportions_chisquare', 'binom_test', 'binom_tost', 'binom_test_reject_interval', 'binom_tost_reject_interval', 'proportion_effectsize',
           'samplesize_confint_proportion', 'std_prop', 'multinomial_proportions_confint', 'power_binom_tost', 'power_ztost_prop', 'confint_proportions_2indep', 'test_proportions_2indep']


def _scalar_or_array(v): return float(v) if np.ndim(v) == 0 else v


def proportion_confint(count, nobs, alpha=0.05, method='normal'):
    """A confidence interval for a proportion: method 'normal', 'agresti_coull', 'beta' (Clopper-Pearson), 'wilson' or 'jeffreys'"""
    count_a, nobs_a = asfloat(count), asfloat(nobs); q = count_a / nobs_a; alpha_2 = 0.5 * alpha
    if method == 'normal':
        dist = float(_st.norm.isf(alpha_2)) * np.sqrt(q * (1.0 - q) / nobs_a); low, upp = q - dist, q + dist
    elif method == 'binom_test': raise NotImplementedError('method="binom_test" is not available in vectorphile.statsmodels')
    elif method == 'beta':
        low, upp = _st.beta.ppf(alpha_2, count_a, nobs_a - count_a + 1), _st.beta.isf(alpha_2, count_a + 1, nobs_a - count_a)
        low = np.where(q == 0, 0.0, low); upp = np.where(q == 1, 1.0, upp)
    elif method == 'agresti_coull':
        crit = float(_st.norm.isf(alpha_2)); nobs_c = nobs_a + crit ** 2; q_c = (count_a + crit ** 2 / 2.0) / nobs_c; dist = crit * np.sqrt(q_c * (1.0 - q_c) / nobs_c); low, upp = q_c - dist, q_c + dist
    elif method == 'wilson':
        crit = float(_st.norm.isf(alpha_2)); crit2 = crit ** 2; denom = 1 + crit2 / nobs_a; center = (q + crit2 / (2 * nobs_a)) / denom
        dist = crit * np.sqrt(q * (1.0 - q) / nobs_a + crit2 / (4.0 * nobs_a ** 2)) / denom; low, upp = center - dist, center + dist
    elif method == 'jeffreys':
        low, upp = _st.beta.ppf(alpha_2, count_a + 0.5, nobs_a - count_a + 0.5), _st.beta.isf(alpha_2, count_a + 0.5, nobs_a - count_a + 0.5)
    else: raise NotImplementedError('method "%s" is not available' % method)
    if method in ('normal', 'agresti_coull'): low, upp = np.clip(low, 0, 1), np.clip(upp, 0, 1)
    return _scalar_or_array(low), _scalar_or_array(upp)


def multinomial_proportions_confint(counts, alpha=0.05, method='goodman'):
    """Simultaneous intervals for the proportions of a multinomial: Goodman's method"""
    if alpha <= 0 or alpha >= 1: raise ValueError('alpha must be in (0, 1), bounds excluded')
    counts = asfloat(counts); n = float(np.sum(counts)); k = counts.shape[0]; p = counts / n
    if method != 'goodman': raise NotImplementedError('method "%s" is not available in vectorphile.statsmodels' % method)
    chi2 = float(_st.chi2.ppf(1 - alpha / k, 1)); delta = chi2 ** 2 + (4 * n * p * chi2 * (1 - p))
    return np.column_stack([(2 * n * p + chi2 - np.sqrt(delta)) / (2 * (chi2 + n)), (2 * n * p + chi2 + np.sqrt(delta)) / (2 * (chi2 + n))])


def samplesize_confint_proportion(proportion, half_length, alpha=0.05, method='normal'):
    """The sample size for which the normal interval of a proportion has this half length"""
    if method != 'normal': raise NotImplementedError('only "normal" is available')
    q = proportion
    return q * (1 - q) / (half_length / float(_st.norm.isf(alpha / 2.0))) ** 2


def proportion_effectsize(prop1, prop2, method='normal'):
    """Cohen's h: the difference of two proportions on the arcsine scale"""
    if method != 'normal': raise ValueError('only "normal" is implemented')
    out = 2 * (np.arcsin(np.sqrt(asfloat(prop1))) - np.arcsin(np.sqrt(asfloat(prop2))))
    return _scalar_or_array(out)


def std_prop(prop, nobs):
    """The standard error of a proportion"""
    return np.sqrt(asfloat(prop) * (1.0 - asfloat(prop)) / asfloat(nobs))


def _zstat(diff, std_diff, alternative):
    z = diff / std_diff
    if alternative in ('two-sided', '2-sided', '2s'): p = _st.norm.sf(np.abs(z)) * 2
    elif alternative in ('larger', 'l'): p = _st.norm.sf(z)
    elif alternative in ('smaller', 's'): p = _st.norm.cdf(z)
    else: raise ValueError('invalid alternative')
    return _scalar_or_array(z), _scalar_or_array(p)


def proportions_ztest(count, nobs, value=None, alternative='two-sided', prop_var=False):
    """The z-test of one proportion against value, or of two proportions against each other: (z, p-value)"""
    count = asfloat(count); nobs = asfloat(nobs)
    if nobs.ndim == 0 or nobs.size == 1: nobs = nobs.reshape(-1)[0] * np.ones(count.shape if count.ndim else (1,))
    count1 = np.atleast_1d(count); prop = count1 / nobs; k_sample = count1.shape[0]
    if value is None:
        if k_sample == 1: raise ValueError('value must be provided for a 1-sample test')
        value = 0
    if k_sample == 1: diff = float(prop[0]) - value
    elif k_sample == 2: diff = float(prop[0]) - float(prop[1]) - value
    else: raise ValueError('more than two samples are not implemented yet')
    p_pooled = float(np.sum(count1)) / float(np.sum(nobs)); nobs_fact = float(np.sum(1.0 / nobs))
    if prop_var: p_pooled = prop_var
    return _zstat(diff, float(np.sqrt(np.asarray(p_pooled * (1 - p_pooled) * nobs_fact))), alternative)


def proportions_ztost(count, nobs, low, upp, prop_var='sample'):
    """Two one-sided z-tests that a proportion (or a difference of two) lies between low and upp: (p-value, lower test, upper test)"""
    if prop_var == 'limits': prop_var_low, prop_var_upp = low, upp
    elif prop_var == 'sample': prop_var_low = prop_var_upp = False
    elif prop_var == 'null': prop_var_low = prop_var_upp = 0.5 * (low + upp)
    else: prop_var_low = prop_var_upp = prop_var
    tt1 = proportions_ztest(count, nobs, alternative='larger', prop_var=prop_var_low, value=low)
    tt2 = proportions_ztest(count, nobs, alternative='smaller', prop_var=prop_var_upp, value=upp)
    return max(tt1[1], tt2[1]), tt1, tt2


def _table_proportion(count, nobs):
    count = np.atleast_1d(asfloat(count)); nobs = np.atleast_1d(asfloat(nobs)) * np.ones(count.shape[0]); table = np.column_stack([count, nobs - count])
    expected = np.sum(table, axis=0)[None, :] * np.sum(table, axis=1)[:, None] / float(np.sum(table))
    return table, expected, table.shape[0]


def proportions_chisquare(count, nobs, value=None):
    """The chi-square test that several proportions are equal, or equal to value: (statistic, p-value, (table, expected))"""
    nobs1 = np.atleast_1d(asfloat(nobs)); table, expected, n_rows = _table_proportion(count, nobs)
    if value is not None:
        full = nobs1 * np.ones(n_rows); expected = np.column_stack([full * value, full * (1 - value)]); ddof = n_rows - 1
    else: ddof = n_rows
    res = _st.chisquare(table.reshape(-1), expected.reshape(-1), ddof=ddof)
    return float(res.statistic), float(res.pvalue), (table, expected)


def binom_test(count, nobs, prop=0.5, alternative='two-sided'):
    """The exact binomial test of one proportion: the p-value"""
    if np.any(asfloat(prop) > 1.0) or np.any(asfloat(prop) < 0.0): raise ValueError('p must be in range [0,1]')
    if alternative in ('2s', 'two-sided'): return float(_st.binomtest(int(count), n=int(nobs), p=prop).pvalue)
    if alternative in ('l', 'larger'): return float(_st.binom.sf(count - 1, nobs, prop))
    if alternative in ('s', 'smaller'): return float(_st.binom.cdf(count, nobs, prop))
    raise ValueError('alternative not recognized\nshould be two-sided, larger or smaller')


def binom_tost(count, nobs, low, upp):
    """Two one-sided exact tests that a proportion lies between low and upp: (p-value, lower p-value, upper p-value)"""
    tt1 = binom_test(count, nobs, alternative='larger', prop=low); tt2 = binom_test(count, nobs, alternative='smaller', prop=upp)
    return max(tt1, tt2), tt1, tt2


def binom_test_reject_interval(value, nobs, alpha=0.05, alternative='two-sided'):
    """The counts at which the exact binomial test rejects: at or below the first, at or above the second"""
    if alternative in ('2s', 'two-sided'): alternative = '2s'; alpha = alpha / 2
    x_low = float(_st.binom.ppf(alpha, nobs, value)) - 1 if alternative in ('2s', 'smaller') else 0
    x_upp = float(_st.binom.isf(alpha, nobs, value)) + 1 if alternative in ('2s', 'larger') else nobs
    return x_low, x_upp


def binom_tost_reject_interval(low, upp, nobs, alpha=0.05):
    x_low = float(_st.binom.isf(alpha, nobs, low)) + 1; x_upp = float(_st.binom.ppf(alpha, nobs, upp)) - 1
    return x_low, x_upp


def power_binom_tost(low, upp, nobs, p_alt=None, alpha=0.05):
    """The power of the exact equivalence test when the true proportion is p_alt"""
    p_true = (low + upp) / 2 if p_alt is None else p_alt
    x_low, x_upp = binom_tost_reject_interval(low, upp, nobs, alpha=alpha)
    return float(np.maximum(_st.binom.cdf(x_upp, nobs, p_true) - _st.binom.cdf(x_low - 1, nobs, p_true), 0))


def power_ztost_prop(low, upp, nobs, p_alt, alpha=0.05, dist='norm', variance_prop=None, discrete=True, continuity=0, critval_continuity=0):
    raise NotImplementedError('power_ztost_prop is not available in vectorphile.statsmodels')


def confint_proportions_2indep(count1, nobs1, count2, nobs2, method=None, compare='diff', alpha=0.05, correction=True):
    """An interval for the difference of two independent proportions: 'wald', 'agresti-caffo' or 'newcomb' (the default)"""
    if compare != 'diff': raise NotImplementedError('only compare="diff" is available in vectorphile.statsmodels')
    method = 'newcomb' if method is None else method; p1, p2 = count1 / nobs1, count2 / nobs2; diff = p1 - p2; z = float(_st.norm.isf(alpha / 2.0))
    if method == 'wald':
        se = math.sqrt(p1 * (1 - p1) / nobs1 + p2 * (1 - p2) / nobs2); return diff - z * se, diff + z * se
    if method.startswith('agresti-caffo'):
        p1c, p2c = (count1 + 1) / (nobs1 + 2), (count2 + 1) / (nobs2 + 2); d = p1c - p2c; se = math.sqrt(p1c * (1 - p1c) / (nobs1 + 2) + p2c * (1 - p2c) / (nobs2 + 2)); return d - z * se, d + z * se
    if method in ('newcomb', 'newcombe', 'score-wilson'):
        low1, upp1 = proportion_confint(count1, nobs1, method='wilson', alpha=alpha); low2, upp2 = proportion_confint(count2, nobs2, method='wilson', alpha=alpha)
        return diff - math.sqrt((p1 - low1) ** 2 + (upp2 - p2) ** 2), diff + math.sqrt((upp1 - p1) ** 2 + (p2 - low2) ** 2)
    raise NotImplementedError('method "%s" is not available in vectorphile.statsmodels' % method)


def test_proportions_2indep(count1, nobs1, count2, nobs2, value=None, method=None, compare='diff', alternative='two-sided', correction=True, return_results=True):
    """The test that two independent proportions differ by value: 'wald' or 'agresti-caffo' (the default)"""
    from ..tools.tools import Bunch
    if compare != 'diff': raise NotImplementedError('only compare="diff" is available in vectorphile.statsmodels')
    method = 'agresti-caffo' if method is None else method; value = 0 if value is None else value; p1, p2 = count1 / nobs1, count2 / nobs2; diff = p1 - p2
    if method == 'wald': se = math.sqrt(p1 * (1 - p1) / nobs1 + p2 * (1 - p2) / nobs2); stat, p = _zstat(diff - value, se, alternative)
    elif method.startswith('agresti-caffo'):
        p1c, p2c = (count1 + 1) / (nobs1 + 2), (count2 + 1) / (nobs2 + 2); se = math.sqrt(p1c * (1 - p1c) / (nobs1 + 2) + p2c * (1 - p2c) / (nobs2 + 2)); stat, p = _zstat(p1c - p2c - value, se, alternative)
    else: raise NotImplementedError('method "%s" is not available in vectorphile.statsmodels' % method)
    if not return_results: return stat, p
    return Bunch(statistic=stat, pvalue=p, compare=compare, method=method, diff=diff, ratio=p1 / p2 if p2 else math.inf, odds_ratio=(p1 / (1 - p1)) / (p2 / (1 - p2)) if 0 < p2 < 1 and p1 < 1 else math.nan, variance=se ** 2,
                 alternative=alternative, value=value, tuple=(stat, p))
test_proportions_2indep.__test__ = False
