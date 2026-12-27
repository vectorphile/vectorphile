"""Descriptive statistics of vectorphile.scipy.stats against values worked out by hand or by definition."""
import math

import pytest

import vectorphile.numpy as np
import vectorphile.scipy.stats as st

X = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]


def test_by_hand():
    assert st.moment(X, 2) == 4 and st.skew(X) == pytest.approx(0.65625) and st.kurtosis(X, fisher=False) == pytest.approx(2.78125)
    assert st.gmean([1, 4, 16]) == pytest.approx(4) and st.hmean([1, 2, 4]) == pytest.approx(12 / 7) and st.pmean([3, 4], 2) == pytest.approx(math.sqrt(12.5))
    m = st.mode(X); assert m.mode == 4 and m.count == 3 and st.variation(X) == pytest.approx(0.4) and st.iqr(X) == pytest.approx(1.5) and st.median_abs_deviation(X) == 0.5
    d = st.describe(X); assert d.nobs == 8 and d.minmax == (2, 9) and d.variance == pytest.approx(32 / 7)
    assert st.rankdata([10, 20, 20, 5]).tolist() == [2, 3.5, 3.5, 1] and st.rankdata([10, 20, 20, 5], 'dense').tolist() == [2, 3, 3, 1] and st.tiecorrect([1, 2.5, 2.5, 4]) == pytest.approx(0.9)
    assert st.entropy([1, 1]) == pytest.approx(math.log(2)) and st.entropy([1, 1], [1, 3], base=2) == pytest.approx(0.5 * math.log2(2) + 0.5 * math.log2(2 / 3))
    assert st.wasserstein_distance([0, 1, 3], [5, 6, 8]) == pytest.approx(5) and st.percentileofscore([1, 2, 3, 3, 4], 3) == 70 and st.trim_mean([0, 1, 2, 3, 100], 0.2) == 2
    assert st.circmean([0.1, 2 * math.pi - 0.1]) % (2 * math.pi) == pytest.approx(0, abs=1e-12) or st.circmean([0.1, 2 * math.pi - 0.1]) == pytest.approx(2 * math.pi)
    assert st.lmoment([1.0, 2.0, 3.0, 4.0]).tolist() == pytest.approx([2.5, 5 / 6, 0, 0], abs=1e-12) and st.expectile([1, 2, 6]) == pytest.approx(3) and st.kstat(X, 2) == pytest.approx(32 / 7)


def test_axis_nan_and_shape():
    a = np.array([[1.0, 2.0, math.nan, 4.0], [3.0, 1.0, 8.0, 9.0]])
    for name in ('gmean', 'skew', 'kurtosis', 'sem', 'variation', 'tmean', 'zscore'):
        f = getattr(st, name); w = f(a[1]); got = f(a, axis=1); assert np.asarray(got[1]).tolist() == pytest.approx(np.asarray(w).tolist()) and math.isnan(np.asarray(got).reshape(2, -1).tolist()[0][0])
        o = f(a, axis=1, nan_policy='omit')
        if name != 'zscore': assert float(o[0]) == pytest.approx(float(f([1.0, 2.0, 4.0]))) and f(a, axis=1, keepdims=True).shape == (2, 1)
        with pytest.raises(ValueError): f(a, axis=1, nan_policy='raise')
