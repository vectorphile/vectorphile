"""Small descriptive tests (statsmodels.stats.descriptivestats)"""
import vectorphile.numpy as np
from vectorphile.scipy import stats as _st

from ..tools.tools import asfloat

__all__ = ['sign_test']


def sign_test(samp, mu0=0):
    """The sign test that the median is mu0: (half the difference of the counts above and below, p-value)"""
    samp = asfloat(samp); pos = int(np.sum(samp > mu0)); neg = int(np.sum(samp < mu0))
    return (pos - neg) / 2.0, float(_st.binomtest(min(pos, neg), pos + neg, 0.5).pvalue)
