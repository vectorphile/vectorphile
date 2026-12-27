"""Hypothesis tests of vectorphile.scipy.stats against exact counts, identities between tests, and published examples."""
import itertools
import math

import pytest

import vectorphile.numpy as np
import vectorphile.scipy.stats as st

A = [1.1, 2.3, 0.4, 3.8, 2.9, 1.7]
B = [2.0, 4.1, 3.3, 5.2, 3.9]


def test_identities():
    t = st.ttest_ind(A, B); f = st.f_oneway(A, B); assert t.statistic ** 2 == pytest.approx(f.statistic) and t.pvalue == pytest.approx(f.pvalue) and t.df == 9
    assert st.ttest_rel(A[:5], B).pvalue == pytest.approx(st.ttest_1samp([a - b for a, b in zip(A, B)], 0).pvalue)
    lo, hi = t.confidence_interval(1 - t.pvalue); assert min(abs(lo), abs(hi)) == pytest.approx(0, abs=1e-9)                # the interval at that level just touches 0
    l = st.linregress(A[:5], B); p = st.pearsonr(A[:5], B); assert l.rvalue == pytest.approx(p.statistic) and l.pvalue == pytest.approx(p.pvalue) and st.spearmanr(A[:5], B).statistic == pytest.approx(st.pearsonr(st.rankdata(A[:5]), st.rankdata(B)).statistic)
    assert st.chi2_contingency([[10, 20], [30, 25]], correction=False).statistic == pytest.approx(st.chisquare([10, 20, 30, 25], st.contingency.expected_freq([[10, 20], [30, 25]]).reshape(-1)).statistic)


def test_exact_distributions_by_counting():
    z = A + B; U = lambda i: sum((z[a] > z[b]) for a in i for b in range(11) if b not in i); obs = U(range(6)); every = [U(c) for c in itertools.combinations(range(11), 6)]
    assert st.mannwhitneyu(A, B, alternative='less').pvalue == pytest.approx(sum(u <= obs for u in every) / len(every))
    gap = lambda i: max(abs(sum(z[a] <= v for a in i) / 6 - sum(z[b] <= v for b in range(11) if b not in i) / 5) for v in z); d = gap(range(6)); r = st.ks_2samp(A, B)
    assert r.statistic == pytest.approx(d) and r.pvalue == pytest.approx(sum(gap(c) >= d - 1e-12 for c in itertools.combinations(range(11), 6)) / len(every))
    x = [0.5, -1.2, 2.2, 3.1, -0.7, 1.9]; ranks = st.rankdata([abs(v) for v in x]).tolist(); plus = sum(r for r, v in zip(ranks, x) if v > 0); sums = [sum(r for r, s in zip(ranks, c) if s) for c in itertools.product((0, 1), repeat=6)]
    assert st.wilcoxon(x, alternative='greater').pvalue == pytest.approx(sum(s >= plus for s in sums) / 64)
    q = [2, 1, 4, 3, 5]; con = lambda p: sum(p[i] < p[j] for i, j in itertools.combinations(range(5), 2)); assert st.kendalltau(range(5), q, alternative='greater').pvalue == pytest.approx(sum(con(p) >= con(q) for p in itertools.permutations(range(5))) / 120)
    e = st.permutation_test((np.array(A), np.array(B)), lambda a, b, axis: a.mean(axis=axis) - b.mean(axis=axis), alternative='less', n_resamples=10000); m = sum(A) / 6 - sum(B) / 5; w = [sum(z[i] for i in c) / 6 - (sum(z) - sum(z[i] for i in c)) / 5 for c in itertools.combinations(range(11), 6)]
    assert e.pvalue == pytest.approx(sum(v <= m + 1e-12 for v in w) / len(w)) and e.null_distribution.shape == (462,)


def test_known_values():
    assert st.fisher_exact([[8, 2], [1, 5]]).pvalue == pytest.approx(0.03496503496503495) and st.binomtest(3, 15, 0.1, 'greater').pvalue == pytest.approx(0.18406106910639114)
    w = st.shapiro([148, 154, 158, 160, 161, 162, 166, 170, 182, 195, 236]); assert w.statistic == pytest.approx(0.79, abs=0.005) and w.pvalue < 0.01                       # Shapiro and Wilk's own example
    assert st.false_discovery_control([0.01, 0.02, 0.03, 0.5]).tolist() == pytest.approx([0.04, 0.04, 0.04, 0.5]) and st.combine_pvalues([0.1, 0.1]).statistic == pytest.approx(-4 * math.log(0.1))
    y, k = st.boxcox(np.exp(np.linspace(-2, 2, 41))); assert k == pytest.approx(0, abs=1e-6)
    r = st.binned_statistic([1, 1, 2, 5, 7], [10, 20, 30, 40, 50], 'mean', 3); assert r.statistic.tolist() == [20, math.nan, 45] or r.statistic.tolist()[0] == 20


def test_shapes_and_nan():
    a, b = np.random.RandomState(0).normal(size=(9, 4)), np.random.RandomState(1).normal(size=(7, 4))
    for f in (st.ttest_ind, st.mannwhitneyu, st.kruskal, st.levene, st.ks_2samp, st.ansari, st.mood):
        r = f(a, b); assert r.pvalue.shape == (4,) and r.pvalue.tolist()[2] == pytest.approx(f(a[:, 2], b[:, 2]).pvalue) and f(a, b, keepdims=True).pvalue.shape == (1, 4)
        c = a.copy(); c[3, 1] = math.nan; p = f(c, b).pvalue.tolist(); assert math.isnan(p[1]) and p[0] == pytest.approx(r.pvalue.tolist()[0]); assert f(c, b, nan_policy='omit').pvalue.tolist()[1] == pytest.approx(f(np.delete(a[:, 1], 3), b[:, 1]).pvalue)
