"""One-way analysis of variance, also for unequal variances (statsmodels.stats.oneway)"""
import math

import vectorphile.numpy as np
from vectorphile.scipy import stats as _st

from ..tools.tools import Bunch, asfloat

__all__ = ['anova_oneway', 'anova_generic', 'effectsize_oneway', 'test_scale_oneway', 'equivalence_oneway', 'equivalence_oneway_generic', 'convert_effectsize_fsqu', 'wellek_to_f2', 'f2_to_wellek', 'fstat_to_wellek', 'scale_transform']


class HolderTuple(Bunch):
    """Results that also unpack as (statistic, p-value)"""
    def __iter__(self): return iter((self.statistic, self.pvalue))
    def __len__(self): return 2
    def __getitem__(self, i): return (self.statistic, self.pvalue)[i] if isinstance(i, int) else dict.__getitem__(self, i)


def effectsize_oneway(means, vars_, nobs, use_var='unequal', ddof_between=0):
    """Cohen's f squared of a one-way layout from the groups' means, variances and sizes"""
    means, nobs = asfloat(means), asfloat(nobs); n_groups = means.shape[0]; nobs = nobs * np.ones(n_groups) if nobs.size == 1 else nobs; nobs_t = float(np.sum(nobs)); vars_ = asfloat(vars_)
    if vars_.size == 1: use_var = 'equal'
    if use_var == 'equal': vars_ = float(vars_.reshape(-1)[0]) if vars_.size == 1 else float(np.sum((nobs - 1) * vars_)) / (nobs_t - n_groups)
    weights = nobs / vars_; w_rel = weights / float(np.sum(weights)); meanw_t = float(w_rel @ means)
    f2 = float(weights @ (means - meanw_t) ** 2) / (nobs_t - ddof_between)
    if use_var.lower() == 'bf':
        meanw_t = float((nobs / nobs_t) @ means); tmp = float(np.sum((1.0 - nobs / nobs_t) * vars_)); statistic = float(np.sum(nobs * (means - meanw_t) ** 2)) / tmp
        f2 = statistic * float(np.sum(1.0 - nobs / nobs_t)) / nobs_t
        df_num = tmp ** 2 / (float(np.sum(vars_ ** 2)) + float(np.sum(nobs / nobs_t * vars_)) ** 2 - 2 * float(np.sum(nobs / nobs_t * vars_ ** 2)))
        f2 *= df_num / (n_groups - 1)
    return f2


def convert_effectsize_fsqu(f2=None, eta2=None):
    if f2 is not None: eta2 = 1 / (1 + 1 / f2)
    elif eta2 is not None: f2 = eta2 / (1 - eta2)
    return Bunch(f2=f2, eta2=eta2)


def wellek_to_f2(eps, n_groups): return 1 / n_groups * eps ** 2
def f2_to_wellek(f2, n_groups): return math.sqrt(n_groups * f2)
def fstat_to_wellek(f_stat, n_groups, nobs_mean): return f_stat * (n_groups - 1) / nobs_mean


def anova_generic(means, variances, nobs, use_var='unequal', welch_correction=True, info=None):
    """One-way ANOVA from the groups' means, variances and sizes: use_var 'unequal' (Welch), 'equal' (the classic F-test) or 'bf' (Brown-Forsythe)"""
    means, variances, nobs = asfloat(means), asfloat(variances), asfloat(nobs); options = dict(use_var=use_var, welch_correction=welch_correction)
    if means.ndim != 1: raise ValueError('data (means, ...) has to be one-dimensional')
    nobs_t = float(np.sum(nobs)); n_groups = means.shape[0]
    weights = nobs / variances if use_var == 'unequal' else nobs; w_rel = weights / float(np.sum(weights)); meanw_t = float(w_rel @ means)
    statistic = float(weights @ (means - meanw_t) ** 2) / (n_groups - 1.0); df_num = n_groups - 1.0
    if use_var == 'unequal':
        tmp = float(np.sum((1 - w_rel) ** 2 / (nobs - 1))) / (n_groups ** 2 - 1)
        if welch_correction: statistic /= 1 + 2 * (n_groups - 2) * tmp
        df_denom = 1.0 / (3.0 * tmp)
    elif use_var == 'equal':
        statistic /= float(np.sum((nobs - 1) * variances)) / (nobs_t - n_groups); df_denom = nobs_t - n_groups
    elif use_var == 'bf':
        tmp = float(np.sum((1.0 - nobs / nobs_t) * variances)); statistic = float(np.sum(nobs * (means - meanw_t) ** 2)) / tmp; df_num2 = n_groups - 1
        df_denom = tmp ** 2 / float(np.sum((1.0 - nobs / nobs_t) ** 2 * variances ** 2 / (nobs - 1)))
        df_num = tmp ** 2 / (float(np.sum(variances ** 2)) + float(np.sum(nobs / nobs_t * variances)) ** 2 - 2 * float(np.sum(nobs / nobs_t * variances ** 2)))
        options.update(df2=(df_num2, df_denom), df_num2=df_num2, pvalue2=float(_st.f.sf(statistic, df_num2, df_denom)))
    else: raise ValueError('use_var is to be one of "unequal", "equal" or "bf"')
    return HolderTuple(statistic=statistic, pvalue=float(_st.f.sf(statistic, df_num, df_denom)), df=(df_num, df_denom), df_num=df_num, df_denom=df_denom, nobs_t=nobs_t, n_groups=n_groups, means=means, nobs=nobs, vars_=variances, **options)


def _groups(data, groups):
    if groups is None: return [asfloat(g).reshape(-1) for g in data]
    data = asfloat(data).reshape(-1); labels = np.asarray(groups).tolist(); uniq = sorted(set(labels))
    return [data[[i for i, l in enumerate(labels) if l == u]] for u in uniq]


def anova_oneway(data, groups=None, use_var='unequal', welch_correction=True, trim_frac=0):
    """One-way ANOVA of several samples (a list of them, or one array with a group label for each value)"""
    if trim_frac: raise NotImplementedError('trimmed means are not available in vectorphile.statsmodels')
    args = _groups(data, groups); nobs = np.asarray([float(g.shape[0]) for g in args]); means = np.asarray([float(np.mean(g)) for g in args]); vars_ = np.asarray([float(np.var(g, ddof=1)) for g in args])
    res = anova_generic(means, vars_, nobs, use_var=use_var, welch_correction=welch_correction); res.nobs_t = float(np.sum(nobs))
    return res


def scale_transform(data, center='median', transform='abs', trim_frac=0.2, axis=0):
    """Distances from the center, which turn a test of means into a test of spread (Levene, Brown-Forsythe)"""
    x = asfloat(data)
    if center == 'median': res = x - np.median(x, axis=axis, keepdims=True)
    elif center == 'mean': res = x - np.mean(x, axis=axis, keepdims=True)
    elif isinstance(center, (int, float)): res = x - center
    else: raise NotImplementedError('center "%s" is not available in vectorphile.statsmodels' % (center,))
    if transform == 'abs': return np.abs(res)
    if transform == 'square': return res ** 2
    if transform == 'identity': return res
    if callable(transform): return transform(res)
    raise ValueError('transform should be abs, square or exp')


def test_scale_oneway(data, method='bf', center='median', transform='abs', trim_frac_mean=0.1, trim_frac_anova=0.0):
    """A test that the groups have the same spread: the ANOVA of each value's distance from its group's center"""
    xxd = [scale_transform(g, center=center, transform=transform) for g in _groups(data, None)]
    res = anova_oneway(xxd, groups=None, use_var=method, welch_correction=True); res.data_transformed = xxd
    return res
test_scale_oneway.__test__ = False


def equivalence_oneway_generic(f_stat, n_groups, nobs, equiv_margin, df, alpha=0.05, margin_type='f2'):
    """The equivalence test from an F statistic: rejects when F is below the alpha quantile of the noncentral F at the margin"""
    nobs_t = float(np.sum(asfloat(nobs))); nobs_mean = nobs_t / n_groups
    if margin_type == 'wellek': nc_null = nobs_mean * equiv_margin ** 2; es = f_stat * (n_groups - 1) / nobs_mean; type_effectsize = 'Wellek\'s psi_squared'
    elif margin_type in ('f2', 'fsqu', 'fsquared'): nc_null = nobs_t * equiv_margin; es = f_stat / nobs_t; type_effectsize = 'Cohen\'s f_squared'
    else: raise ValueError('`margin_type` should be "f2" or "wellek"')
    crit_f = float(_st.ncf.ppf(alpha, df[0], df[1], nc_null)); crit_es = crit_f * (n_groups - 1) / nobs_mean if margin_type == 'wellek' else crit_f / nobs_t
    return HolderTuple(statistic=f_stat, pvalue=float(_st.ncf.cdf(f_stat, df[0], df[1], nc_null)), effectsize=es, crit_f=crit_f, crit_es=crit_es, reject=es < crit_es, power_zero=float(_st.f.cdf(crit_f, df[0], df[1])), df=df,
                       f_stat=f_stat, type_effectsize=type_effectsize)


def equivalence_oneway(data, equiv_margin, groups=None, use_var='unequal', welch_correction=True, trim_frac=0, margin_type='f2'):
    """The test that the groups' means are close to each other, within equiv_margin (Cohen's f squared, or Wellek's psi)"""
    res0 = anova_oneway(data, groups=groups, use_var=use_var, welch_correction=welch_correction)
    return equivalence_oneway_generic(res0.statistic, res0.n_groups, res0.nobs, equiv_margin, res0.df, alpha=0.05, margin_type=margin_type)
