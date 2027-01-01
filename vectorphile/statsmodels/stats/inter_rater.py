"""Agreement between raters (statsmodels.stats.inter_rater)"""
import vectorphile.numpy as np

from ..tools.tools import asfloat

__all__ = ['fleiss_kappa', 'aggregate_raters', 'to_table']


def aggregate_raters(data, n_cat=None):
    """Ratings (one row for each subject, one column for each rater) as counts of each category: (table, categories)"""
    d = np.asarray(data); rows = d.tolist(); cats = sorted(set(v for r in rows for v in r)) if n_cat is None else list(range(int(n_cat)))
    return np.asarray([[r.count(c) for c in cats] for r in rows], dtype='int64'), np.asarray(cats)


def to_table(data, bins=None):
    """Two raters' labels as a square table of counts: (table, categories)"""
    d = np.asarray(data); rows = d.tolist(); cats = sorted(set(v for r in rows for v in r)) if bins is None else list(range(int(bins))); t = np.zeros((len(cats), len(cats)))
    for a, b in rows: t[cats.index(a), cats.index(b)] += 1
    return t, np.asarray(cats)


def fleiss_kappa(table, method='fleiss'):
    """Fleiss' kappa (or Randolph's, for method='randolph') from a table with one row for each subject and one column for each category"""
    table = asfloat(table); n_sub, n_cat = table.shape; n_total = float(np.sum(table)); n_rat = float(np.max(np.sum(table, axis=1)))
    if n_total != n_sub * n_rat: raise AssertionError('every subject needs the same number of ratings')
    p_cat = np.sum(table, axis=0) / n_total; p_mean = float(np.mean((np.sum(table * table, axis=1) - n_rat) / (n_rat * (n_rat - 1.0))))
    if method == 'fleiss': p_mean_exp = float(np.sum(p_cat * p_cat))
    elif method.startswith('rand') or method.startswith('unif'): p_mean_exp = 1.0 / n_cat
    else: raise ValueError('method must be "fleiss" or "randolph"')
    return (p_mean - p_mean_exp) / (1 - p_mean_exp)
