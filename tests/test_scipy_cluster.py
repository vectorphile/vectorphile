"""vectorphile.scipy.cluster gives what scipy.cluster gives."""
import itertools
import warnings

import numpy as N
import pytest
import scipy.cluster.hierarchy as R
import scipy.cluster.vq as RV
from scipy.spatial.distance import pdist, squareform

import vectorphile.scipy.cluster.hierarchy as H
import vectorphile.scipy.cluster.vq as V

rng = N.random.default_rng(1)
as_np = lambda a: N.array(a.tolist()) if hasattr(a, 'tolist') else N.array(a)


def same(a, b, tol=1e-9):
    a, b = (v if isinstance(v, tuple) else (v,) for v in (a, b)); assert len(a) == len(b)
    for u, v in zip(a, b): assert N.shape(u) == as_np(v).shape; N.testing.assert_allclose(as_np(v), u, rtol=tol, atol=tol)


@pytest.mark.parametrize('method', ['single', 'complete', 'average', 'weighted', 'centroid', 'median', 'ward'])
@pytest.mark.parametrize('n', [2, 3, 12, 150])
def test_tree(method, n):
    X = rng.normal(size=(n, 3)); Z = R.linkage(X, method); I = R.inconsistent(Z)
    same(Z, H.linkage(X, method)); same(R.leaves_list(Z), H.leaves_list(Z)); same(R.cophenet(Z), H.cophenet(Z)); same(R.maxdists(Z), H.maxdists(Z)); same(R.maxinconsts(Z, I), H.maxinconsts(Z, I))
    for d in (1, 2, 4): same(R.inconsistent(Z, d), H.inconsistent(Z, d))
    for t in (0, .5, .9, 1.1, 2):
        same(R.fcluster(Z, t), H.fcluster(Z, t)); same(R.fcluster(Z, t, 'distance'), H.fcluster(Z, t, 'distance'))
    if method not in ('centroid', 'median'):
        for k in (1, 2, 3, n - 1, n, n + 3): same(R.fcluster(Z, k, 'maxclust'), H.fcluster(Z, k, 'maxclust'))
        T = R.fcluster(Z, 1., 'distance'); same(R.leaders(Z, T), H.leaders(Z, T))
    same(R.cut_tree(Z), H.cut_tree(Z)); assert H.to_tree(Z).pre_order() == R.to_tree(Z).pre_order(); same(R.from_mlab_linkage(R.to_mlab_linkage(Z)), H.from_mlab_linkage(H.to_mlab_linkage(Z)))
    for kw in ({}, dict(truncate_mode='lastp', p=5, show_contracted=True), dict(truncate_mode='level', p=2), dict(count_sort=True), dict(distance_sort='descending'), dict(color_threshold=.5)):
        a, b = R.dendrogram(Z, no_plot=True, **kw), H.dendrogram(Z, no_plot=True, **kw)
        assert a['ivl'] == b['ivl'] and a['leaves'] == b['leaves'] and a['color_list'] == b['color_list'] and a['leaves_color_list'] == b['leaves_color_list']; same(N.array(a['icoord']), b['icoord']); same(N.array(a['dcoord']), b['dcoord'])


def test_best_leaf_order():
    """Against every possible order: scipy's own answer is not always the shortest"""
    for m in ('complete', 'average', 'ward'):
        for _ in range(4):
            X = rng.normal(size=(8, 3)); D = squareform(pdist(X)); Z = R.linkage(X, m); length = lambda o: sum(D[i, j] for i, j in zip(o[:-1], o[1:])); best = 9e9
            for f in itertools.product((0, 1), repeat=7):
                q = Z.copy(); f = N.array(f, bool); q[f, :2] = q[f, 1::-1]; best = min(best, length(R.leaves_list(q)))
            q = as_np(H.optimal_leaf_ordering(Z, X)); assert abs(length(R.leaves_list(q)) - best) < 1e-9; same(R.cophenet(Z), R.cophenet(q))


def test_checks_and_sets():
    Z = R.linkage(rng.normal(size=(6, 2))); bad = Z.copy(); bad[0, 0] = 9
    assert H.is_valid_linkage(Z) and not H.is_valid_linkage(bad) and H.is_monotonic(Z) and H.num_obs_linkage(Z) == 6 and H.is_valid_im(R.inconsistent(Z))
    with pytest.raises(ValueError): H.fcluster(bad, 1)
    with pytest.raises(ValueError): H.linkage([1., float('nan'), 2])
    assert H.is_isomorphic([1, 1, 2], [5, 5, 3]) and not H.is_isomorphic([1, 1, 2], [5, 4, 3])
    a, b = H.DisjointSet(range(6)), R.DisjointSet(range(6))
    for p in ((0, 1), (2, 3), (1, 3), (0, 2)): assert a.merge(*p) == b.merge(*p)
    assert a.n_subsets == b.n_subsets and a.subsets() == b.subsets() and [a[i] for i in range(6)] == [b[i] for i in range(6)] and a.subset_size(3) == 4


def test_vq():
    X = rng.normal(size=(500, 4)); B = X[:7]
    same(RV.vq(X, B), V.vq(X, B)); same(RV.vq(X[:, 0], B[:, 0]), V.vq(X[:, 0], B[:, 0])); same(RV.whiten(X), V.whiten(X)); same(RV.kmeans(X, B), V.kmeans(X, B)); same(RV.kmeans2(X, B, minit='matrix'), V.kmeans2(X, B, minit='matrix'))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for m in ('random', 'points', '++'): c, l = V.kmeans2(X, 5, minit=m, rng=1); assert c.shape == (5, 4) and l.shape == (500,)
    assert V.kmeans(X, 5, rng=1)[1] < 1.05 * RV.kmeans(X, 5, rng=1)[1]
    with pytest.raises(V.ClusterError): V.kmeans2(N.array([[0.], [0.1]]), N.array([[0.], [50.]]), minit='matrix', missing='raise')
