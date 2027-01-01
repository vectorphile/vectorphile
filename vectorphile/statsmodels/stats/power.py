"""Power and sample size of t-tests, z-tests, F-tests and chi-square tests (statsmodels.stats.power)"""
import math

import vectorphile.numpy as np
from vectorphile.scipy import optimize as _opt
from vectorphile.scipy import stats as _st

from .gof import chisquare_power

__all__ = ['ttest_power', 'normal_power', 'normal_power_het', 'normal_sample_size_one_tail', 'ftest_anova_power', 'ftest_power', 'ftest_power_f2', 'Power', 'TTestPower', 'TTestIndPower', 'NormalIndPower',
           'FTestPower', 'FTestPowerF2', 'FTestAnovaPower', 'GofChisquarePower', 'tt_solve_power', 'tt_ind_solve_power', 'zt_ind_solve_power']


def ttest_power(effect_size, nobs, alpha, df=None, alternative='two-sided'):
    """The power of a t-test for a standardized effect (Cohen's d) with nobs observations"""
    d = effect_size; df = nobs - 1 if df is None else df; alpha_ = alpha / 2.0 if alternative in ('two-sided', '2s') else alpha; power = 0.0
    if alternative not in ('two-sided', '2s', 'larger', 'smaller'): raise ValueError("alternative has to be 'two-sided', 'larger' or 'smaller'")
    if alternative in ('two-sided', '2s', 'larger'): power = float(_st.nct.sf(float(_st.t.isf(alpha_, df)), df, d * math.sqrt(nobs)))
    if alternative in ('two-sided', '2s', 'smaller'): power += float(_st.nct.cdf(float(_st.t.ppf(alpha_, df)), df, d * math.sqrt(nobs)))
    return power


def normal_power_het(diff, nobs, alpha, std_null=1.0, std_alternative=None, alternative='two-sided'):
    d = diff; std_alternative = std_null if std_alternative is None else std_alternative; alpha_ = alpha / 2.0 if alternative in ('two-sided', '2s') else alpha; power = 0.0
    if alternative not in ('two-sided', '2s', 'larger', 'smaller'): raise ValueError("alternative has to be 'two-sided', 'larger' or 'smaller'")
    if alternative in ('two-sided', '2s', 'larger'): power = float(_st.norm.sf((float(_st.norm.isf(alpha_)) * std_null - d * math.sqrt(nobs)) / std_alternative))
    if alternative in ('two-sided', '2s', 'smaller'): power += float(_st.norm.cdf((float(_st.norm.ppf(alpha_)) * std_null - d * math.sqrt(nobs)) / std_alternative))
    return power


def normal_power(effect_size, nobs, alpha, alternative='two-sided', sigma=1.0):
    """The power of a z-test"""
    d = effect_size; alpha_ = alpha / 2.0 if alternative in ('two-sided', '2s') else alpha; power = 0.0
    if alternative not in ('two-sided', '2s', 'larger', 'smaller'): raise ValueError("alternative has to be 'two-sided', 'larger' or 'smaller'")
    if alternative in ('two-sided', '2s', 'larger'): power = float(_st.norm.sf(float(_st.norm.isf(alpha_)) - d * math.sqrt(nobs) / sigma))
    if alternative in ('two-sided', '2s', 'smaller'): power += float(_st.norm.cdf(float(_st.norm.ppf(alpha_)) - d * math.sqrt(nobs) / sigma))
    return power


def normal_sample_size_one_tail(diff, power, alpha, std_null=1.0, std_alternative=None):
    std_alternative = std_null if std_alternative is None else std_alternative
    return ((std_null * float(_st.norm.isf(alpha)) + std_alternative * float(_st.norm.isf(1 - power))) / diff) ** 2


def ftest_anova_power(effect_size, nobs, alpha, k_groups=2, df=None):
    """The power of the F-test of a one-way ANOVA for Cohen's f"""
    df_num, df_denom = k_groups - 1, nobs - k_groups
    return float(_st.ncf.sf(float(_st.f.isf(alpha, df_num, df_denom)), df_num, df_denom, effect_size ** 2 * nobs))


def ftest_power(effect_size, df2, df1, alpha, nobs=None, ncc=1):
    """The power of an F-test; note the order statsmodels uses: denominator df first"""
    df_num, df_denom = df1, df2; nc = effect_size ** 2 * (df_denom + df_num + ncc)
    return float(_st.ncf.sf(float(_st.f.isf(alpha, df_num, df_denom)), df_num, df_denom, nc))


def ftest_power_f2(effect_size, df_num, df_denom, alpha, nobs=None, ncc=1):
    nc = effect_size * (df_denom + df_num + ncc)
    return float(_st.ncf.sf(float(_st.f.isf(alpha, df_num, df_denom)), df_num, df_denom, nc))


class Power:
    """Shared by the power classes: solve_power finds the one argument that was left as None"""
    _start = dict(effect_size=0.01, nobs=10.0, nobs1=10.0, alpha=0.05, power=0.8, ratio=1.0, df_num=10.0, df_denom=3.0, n_bins=2.0)
    _bounds = dict(effect_size=(1e-8, 50.0), nobs=(2.0 + 1e-6, 1e9), nobs1=(2.0 + 1e-6, 1e9), alpha=(1e-12, 1 - 1e-12), ratio=(1e-8, 1e6), df_num=(1.0, 1e8), df_denom=(1.0, 1e8), n_bins=(2.0, 1e6))

    def __init__(self, **kwds): self.__dict__.update(kwds)

    def _solve(self, extra, **kwds):
        """The one of kwds that is None, with the arguments in extra held fixed"""
        missing = [k for k, v in kwds.items() if v is None]
        if len(missing) != 1: raise ValueError('need exactly one keyword that is None')
        key = missing[0]
        if key == 'power': return self.power(**dict({k: v for k, v in kwds.items() if k != 'power'}, **extra))
        if kwds.get('effect_size') == 0:
            import warnings
            from ..tools.sm_exceptions import ConvergenceWarning
            warnings.warn('Warning: Effect size of 0 detected', ConvergenceWarning, stacklevel=2)
            return 1.0 if key == 'alpha' else (0.0 if key == 'power' else math.nan)
        target = kwds['power']; fixed = {k: v for k, v in kwds.items() if k not in ('power', key)}
        def gap(x):
            try: return self.power(**dict(fixed, **{key: x}, **extra)) - target
            except (ValueError, ZeroDivisionError): return math.nan
        lo, hi = self._bounds[key]
        if key == 'effect_size':
            lo, hi = 1e-8, 1.0
            while hi < 1e6 and not gap(hi) > 0: hi *= 2
        elif key in ('nobs', 'nobs1', 'df_denom', 'df_num'):
            hi = max(lo * 2, 4.0)
            while hi < 1e12 and not gap(hi) > 0: hi *= 2
        flo = gap(lo)
        while not flo == flo and lo < hi: lo = lo * 1.25 + 0.5; flo = gap(lo)          # too few observations for the test to exist at all
        fhi = gap(hi)
        if not (flo == flo and fhi == fhi) or flo * fhi > 0: raise ValueError('could not find a value of %s that gives the requested power' % key)
        return float(_opt.brentq(gap, lo, hi, xtol=1e-12, rtol=1e-12, maxiter=500))


class TTestPower(Power):
    """Power of the one-sample (or paired) t-test"""
    def power(self, effect_size, nobs, alpha, df=None, alternative='two-sided'): return ttest_power(effect_size, nobs, alpha, df=df, alternative=alternative)
    def solve_power(self, effect_size=None, nobs=None, alpha=None, power=None, alternative='two-sided'):
        return self._solve(dict(alternative=alternative), effect_size=effect_size, nobs=nobs, alpha=alpha, power=power)


class TTestIndPower(Power):
    """Power of the t-test of two independent samples; ratio = nobs2 / nobs1"""
    def power(self, effect_size, nobs1, alpha, ratio=1, df=None, alternative='two-sided'):
        nobs2 = nobs1 * ratio; df = nobs1 - 1 + nobs2 - 1 if df is None else df
        return ttest_power(effect_size, 1.0 / (1.0 / nobs1 + 1.0 / nobs2), alpha, df=df, alternative=alternative)
    def solve_power(self, effect_size=None, nobs1=None, alpha=None, power=None, ratio=1.0, alternative='two-sided'):
        return self._solve(dict(alternative=alternative), effect_size=effect_size, nobs1=nobs1, alpha=alpha, power=power, ratio=ratio)


class NormalIndPower(Power):
    """Power of the z-test of two independent samples (or of one sample for ratio=0)"""
    def __init__(self, ddof=0, **kwds): super().__init__(**kwds); self.ddof = ddof
    def power(self, effect_size, nobs1, alpha, ratio=1, alternative='two-sided'):
        ddof = self.ddof; nobs = 1.0 / (1.0 / (nobs1 - ddof) + 1.0 / (nobs1 * ratio - ddof)) if ratio > 0 else nobs1 - ddof
        return normal_power(effect_size, nobs, alpha, alternative=alternative)
    def solve_power(self, effect_size=None, nobs1=None, alpha=None, power=None, ratio=1.0, alternative='two-sided'):
        return self._solve(dict(alternative=alternative), effect_size=effect_size, nobs1=nobs1, alpha=alpha, power=power, ratio=ratio)


class FTestPower(Power):
    """Power of an F-test for Cohen's f: the arguments are the denominator df first, then the numerator df"""
    def power(self, effect_size, df_denom, df_num, alpha, ncc=1): return ftest_power(effect_size, df_denom, df_num, alpha, ncc=ncc)
    def solve_power(self, effect_size=None, df_num=None, df_denom=None, alpha=None, power=None, ncc=1):
        return self._solve(dict(ncc=ncc), effect_size=effect_size, df_num=df_num, df_denom=df_denom, alpha=alpha, power=power)


class FTestPowerF2(Power):
    def power(self, effect_size, df_num, df_denom, alpha, ncc=1): return ftest_power_f2(effect_size, df_num, df_denom, alpha, ncc=ncc)
    def solve_power(self, effect_size=None, df_num=None, df_denom=None, alpha=None, power=None, ncc=1):
        return self._solve(dict(ncc=ncc), effect_size=effect_size, df_num=df_num, df_denom=df_denom, alpha=alpha, power=power)


class FTestAnovaPower(Power):
    """Power of the F-test of a balanced one-way ANOVA; nobs is the total number of observations"""
    def power(self, effect_size, nobs, alpha, k_groups=2): return ftest_anova_power(effect_size, nobs, alpha, k_groups=k_groups)
    def solve_power(self, effect_size=None, nobs=None, alpha=None, power=None, k_groups=2):
        return self._solve(dict(k_groups=k_groups), effect_size=effect_size, nobs=nobs, alpha=alpha, power=power)


class GofChisquarePower(Power):
    """Power of the chi-square goodness-of-fit test"""
    def power(self, effect_size, nobs, alpha, n_bins, ddof=0): return chisquare_power(effect_size, nobs, n_bins, alpha, ddof=ddof)
    def solve_power(self, effect_size=None, nobs=None, alpha=None, power=None, n_bins=2):
        return self._solve(dict(n_bins=n_bins), effect_size=effect_size, nobs=nobs, alpha=alpha, power=power)


tt_solve_power = TTestPower().solve_power
tt_ind_solve_power = TTestIndPower().solve_power
zt_ind_solve_power = NormalIndPower().solve_power
