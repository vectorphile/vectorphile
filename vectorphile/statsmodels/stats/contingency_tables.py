"""Tables of counts: association, odds ratios, McNemar's and Cochran's tests (statsmodels.stats.contingency_tables)"""
import math

import vectorphile.numpy as np
from vectorphile.scipy import stats as _st

from ..tools.tools import Bunch, asfloat

__all__ = ['mcnemar', 'cochrans_q', 'Table', 'Table2x2', 'SquareTable']


class _Bunch(Bunch):
    def __str__(self): return '\n'.join('%-12s %s' % (k, v) for k, v in self.items())


def mcnemar(table, exact=True, correction=True):
    """McNemar's test that a 2 by 2 table of paired answers is symmetric: exact binomial, or chi-square with an optional continuity correction"""
    t = asfloat(table); n1, n2 = float(t[0, 1]), float(t[1, 0])
    if exact: statistic = min(n1, n2); pvalue = min(float(_st.binom.cdf(statistic, n1 + n2, 0.5)) * 2, 1.0)
    else: statistic = (abs(n1 - n2) - int(correction)) ** 2 / (n1 + n2); pvalue = float(_st.chi2.sf(statistic, 1))
    return _Bunch(statistic=statistic, pvalue=pvalue)


def cochrans_q(x, return_object=True):
    """Cochran's Q test that k paired yes/no answers have the same share of yes; x has one row for each subject"""
    x = asfloat(x); top = float(np.max(x)); N, k = x.shape; yes = (x == top).astype('float64'); rows, cols = np.sum(yes, axis=1), np.sum(yes, axis=0); total = float(np.sum(cols))
    q = (k - 1) * (k * float(np.sum(cols ** 2)) - total ** 2) / (k * float(np.sum(rows)) - float(np.sum(rows ** 2))); df = k - 1; p = float(_st.chi2.sf(q, df))
    return _Bunch(statistic=q, df=df, pvalue=p) if return_object else (q, p, df)


class Table:
    """A table of counts for two classifications: expected counts, residuals and tests of association"""

    def __init__(self, table, shift_zeros=True):
        self.table_orig = table; t = asfloat(table.to_numpy() if hasattr(table, 'to_numpy') else table)
        if shift_zeros and float(np.min(t)) == 0: t = np.where(t == 0, 0.5, t)
        self.table = t

    @classmethod
    def from_data(cls, data, shift_zeros=True):
        """From two columns of labels: count each pair"""
        d = np.asarray(data.to_numpy() if hasattr(data, 'to_numpy') else data); a, b = d[:, 0].tolist(), d[:, 1].tolist(); ra, rb = sorted(set(a)), sorted(set(b)); t = np.zeros((len(ra), len(rb)))
        for u, v in zip(a, b): t[ra.index(u), rb.index(v)] += 1
        return cls(t, shift_zeros)

    @property
    def marginal_probabilities(self): n = float(np.sum(self.table)); return np.sum(self.table, axis=1) / n, np.sum(self.table, axis=0) / n
    @property
    def independence_probabilities(self): row, col = self.marginal_probabilities; return np.outer(row, col)
    @property
    def fittedvalues(self): return self.independence_probabilities * float(np.sum(self.table))
    @property
    def resid_pearson(self): fit = self.fittedvalues; return (self.table - fit) / np.sqrt(fit)
    @property
    def standardized_resids(self): row, col = self.marginal_probabilities; return self.resid_pearson / np.sqrt(np.outer(1 - row, 1 - col))
    @property
    def chi2_contribs(self): fit = self.fittedvalues; return (self.table - fit) ** 2 / fit
    @property
    def local_log_oddsratios(self):
        t = np.log(self.table); out = np.full(t.shape, math.nan); out[:-1, :-1] = t[:-1, :-1] + t[1:, 1:] - t[:-1, 1:] - t[1:, :-1]
        return out
    @property
    def local_oddsratios(self): return np.exp(self.local_log_oddsratios)
    @property
    def cumulative_log_oddsratios(self):
        t = self.table; r, c = t.shape; out = np.full((r, c), math.nan)
        for i in range(r - 1):
            for j in range(c - 1):
                a, b, cc, d = float(np.sum(t[:i + 1, :j + 1])), float(np.sum(t[:i + 1, j + 1:])), float(np.sum(t[i + 1:, :j + 1])), float(np.sum(t[i + 1:, j + 1:])); out[i, j] = math.log(a * d / (b * cc))
        return out
    @property
    def cumulative_oddsratios(self): return np.exp(self.cumulative_log_oddsratios)

    def test_nominal_association(self):
        """Pearson's chi-square test of independence"""
        statistic = float(np.sum(self.chi2_contribs)); df = int((self.table.shape[0] - 1) * (self.table.shape[1] - 1))
        return _Bunch(statistic=statistic, df=df, pvalue=1 - float(_st.chi2.cdf(statistic, df)))

    def test_ordinal_association(self, row_scores=None, col_scores=None):
        """The linear-by-linear test of association for ordered categories: a z statistic"""
        t = self.table; row_scores = np.arange(t.shape[0], dtype='float64') if row_scores is None else asfloat(row_scores); col_scores = np.arange(t.shape[1], dtype='float64') if col_scores is None else asfloat(col_scores)
        if row_scores.shape[0] != t.shape[0] or col_scores.shape[0] != t.shape[1]: raise ValueError('The length of the scores must match the table')
        statistic = float(row_scores @ t @ col_scores); n = float(np.sum(t)); rtot, ctot = np.sum(t, axis=1), np.sum(t, axis=0)
        expected = float(row_scores @ rtot) * float(col_scores @ ctot) / n
        u, v = float(row_scores @ rtot), float(col_scores @ ctot); u2, v2 = float((row_scores ** 2) @ rtot), float((col_scores ** 2) @ ctot)
        sd = math.sqrt((u2 - u ** 2 / n) * (v2 - v ** 2 / n) / (n - 1)); z = (statistic - expected) / sd
        return _Bunch(statistic=statistic, null_mean=expected, null_sd=sd, zscore=z, pvalue=2 * float(_st.norm.cdf(-abs(z))))


class SquareTable(Table):
    """A square table of paired classifications: symmetry and equal margins"""

    def __init__(self, table, shift_zeros=True):
        t = asfloat(table.to_numpy() if hasattr(table, 'to_numpy') else table)
        if t.shape[0] != t.shape[1]: raise ValueError('table must be square')
        super().__init__(table, shift_zeros)

    def symmetry(self, method='bowker'):
        """Bowker's test that the table equals its transpose"""
        if method.lower() != 'bowker': raise ValueError('method for symmetry testing must be bowker')
        t = self.table; k = t.shape[0]; i, j = np.triu_indices(k, 1); i, j = i.tolist(), j.tolist(); upper, lower = t[i, j], t[j, i]
        statistic = float(np.sum((lower - upper) ** 2 / (lower + upper))); df = k * (k - 1) // 2
        return _Bunch(statistic=statistic, pvalue=1 - float(_st.chi2.cdf(statistic, df)), df=df)

    def homogeneity(self, method='stuart_maxwell'):
        """The Stuart-Maxwell test that the row and column margins are the same"""
        if self.table.shape[0] < 1: raise ValueError('table is empty')
        if method.lower() != 'stuart_maxwell': raise NotImplementedError('method="%s" is not available in vectorphile.statsmodels' % method)
        n = float(np.sum(self.table)); pr = self.table / n; k = pr.shape[0]; row, col = np.sum(pr, axis=1)[:-1], np.sum(pr, axis=0)[:-1]; d = col - row; df = k - 1
        pm = pr[:-1, :-1]; vmat = -(pm + pm.T); idx = list(range(k - 1))
        for a in idx: vmat[a, a] = float(row[a]) + float(col[a]) - 2 * float(pm[a, a])
        statistic = n * float(d @ np.linalg.solve(vmat, d))
        return _Bunch(statistic=statistic, pvalue=1 - float(_st.chi2.cdf(statistic, df)), df=df)


class Table2x2(SquareTable):
    """A 2 by 2 table: odds ratio and risk ratio with standard errors, intervals and tests"""

    def __init__(self, table, shift_zeros=True):
        t = asfloat(table.to_numpy() if hasattr(table, 'to_numpy') else table)
        if t.ndim != 2 or t.shape != (2, 2): raise ValueError('Table2x2 takes a 2x2 table as input.')
        super().__init__(table, shift_zeros)

    @property
    def log_oddsratio(self): return math.log(self.oddsratio)
    @property
    def oddsratio(self): t = self.table; return float(t[0, 0] * t[1, 1] / (t[0, 1] * t[1, 0]))
    @property
    def log_oddsratio_se(self): return math.sqrt(float(np.sum(1 / self.table)))
    def oddsratio_pvalue(self, null=1): return 2 * float(_st.norm.cdf(-abs((self.log_oddsratio - math.log(null)) / self.log_oddsratio_se)))
    def log_oddsratio_pvalue(self, null=0): return 2 * float(_st.norm.cdf(-abs((self.log_oddsratio - null) / self.log_oddsratio_se)))
    def log_oddsratio_confint(self, alpha=0.05, method='normal'): f = -float(_st.norm.ppf(alpha / 2)); return self.log_oddsratio - f * self.log_oddsratio_se, self.log_oddsratio + f * self.log_oddsratio_se
    def oddsratio_confint(self, alpha=0.05, method='normal'): lo, hi = self.log_oddsratio_confint(alpha, method=method); return math.exp(lo), math.exp(hi)
    @property
    def riskratio(self): p = self.table[:, 0] / np.sum(self.table, axis=1); return float(p[0] / p[1])
    @property
    def log_riskratio(self): return math.log(self.riskratio)
    @property
    def log_riskratio_se(self): n = np.sum(self.table, axis=1); p = self.table[:, 0] / n; return math.sqrt(float(np.sum((1 - p) / (n * p))))
    def riskratio_pvalue(self, null=1): return 2 * float(_st.norm.cdf(-abs((self.log_riskratio - math.log(null)) / self.log_riskratio_se)))
    def log_riskratio_pvalue(self, null=0): return 2 * float(_st.norm.cdf(-abs((self.log_riskratio - null) / self.log_riskratio_se)))
    def log_riskratio_confint(self, alpha=0.05, method='normal'): f = -float(_st.norm.ppf(alpha / 2)); return self.log_riskratio - f * self.log_riskratio_se, self.log_riskratio + f * self.log_riskratio_se
    def riskratio_confint(self, alpha=0.05, method='normal'): lo, hi = self.log_riskratio_confint(alpha, method=method); return math.exp(lo), math.exp(hi)

    def summary(self, alpha=0.05, float_format='%.3f', method='normal'):
        rows = [('Odds ratio', self.oddsratio, self.oddsratio_confint(alpha, method), self.oddsratio_pvalue()), ('Log odds ratio', self.log_oddsratio, self.log_oddsratio_confint(alpha, method), self.oddsratio_pvalue()),
                ('Risk ratio', self.riskratio, self.riskratio_confint(alpha, method), self.riskratio_pvalue()), ('Log risk ratio', self.log_riskratio, self.log_riskratio_confint(alpha, method), self.riskratio_pvalue())]
        head = '%-16s %10s %10s %10s %10s' % ('', 'Estimate', 'LCB', 'UCB', 'p-value')
        return '\n'.join([head, '-' * len(head)] + ['%-16s %10.3f %10.3f %10.3f %10.3f' % (n, e, c[0], c[1], p) for n, e, c, p in rows])
