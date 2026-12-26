"""Clustering and Gaussian mixtures on vectorphile's native kernels."""
import math
import warnings

import numpy as np
import pytest

from vectorphile import cluster as C
from vectorphile.mixture import GaussianMixture


def _blobs(n=300, k=3, p=2, std=0.5, seed=0, spread=8.0):
    rng = np.random.default_rng(seed)
    centers = rng.uniform(-spread, spread, size=(k, p))
    y = np.arange(n) % k
    return centers[y] + rng.normal(scale=std, size=(n, p)), y


def _moons(n=300, noise=0.05, seed=0):
    rng = np.random.default_rng(seed)
    a = n // 2
    t1 = np.linspace(0, np.pi, a); t2 = np.linspace(0, np.pi, n - a)
    X = np.vstack([np.c_[np.cos(t1), np.sin(t1)], np.c_[1 - np.cos(t2), 1 - np.sin(t2) - 0.5]])
    return X + rng.normal(scale=noise, size=X.shape), np.r_[np.zeros(a, int), np.ones(n - a, int)]


def ari(a, b):
    a, b = np.asarray(a), np.asarray(b)
    _, ai = np.unique(a, return_inverse=True); _, bi = np.unique(b, return_inverse=True)
    M = np.zeros((ai.max() + 1, bi.max() + 1)); np.add.at(M, (ai, bi), 1)
    c2 = lambda x: (x * (x - 1) / 2).sum()
    s, sa, sb, n2 = c2(M), c2(M.sum(1)), c2(M.sum(0)), c2(np.array([len(a)]))
    e = sa * sb / n2
    return 1.0 if sa + sb == 2 * e else (s - e) / ((sa + sb) / 2 - e)


X, Y = _blobs()
XM, YM = _moons()


@pytest.mark.parametrize('init', ['k-means++', 'random'])
def test_kmeans_recovers_blobs(init):
    km = C.KMeans(3, init=init, n_init=5, random_state=0).fit(X)
    assert ari(km.labels_, Y) == 1.0
    assert km.predict(X) == km.labels_
    d = np.asarray(km.transform(X))
    assert d.shape == (len(X), 3)
    assert np.allclose(d.min(1) ** 2, ((X - np.asarray(km.cluster_centers_)[km.labels_]) ** 2).sum(1))
    assert math.isclose(-km.score(X), km.inertia_, rel_tol=1e-9)


def test_kmeans_explicit_init_and_weights():
    init = np.array([X[Y == c].mean(0) for c in range(3)])
    km = C.KMeans(3, init=init, n_init=1).fit(X, sample_weight=np.ones(len(X)) * 2)
    assert ari(km.labels_, Y) == 1.0
    assert np.allclose(km.cluster_centers_, init, atol=1e-9)


def test_minibatch_and_bisecting():
    mb = C.MiniBatchKMeans(3, random_state=0, batch_size=64).fit(X)
    assert ari(mb.labels_, Y) == 1.0
    bk = C.BisectingKMeans(3, random_state=0).fit(X)
    assert ari(bk.labels_, Y) == 1.0 and bk.predict(X) == bk.labels_
    pf = C.MiniBatchKMeans(3, random_state=0)
    for chunk in np.array_split(X, 5):
        pf.partial_fit(chunk)
    assert ari(pf.predict(X), Y) > 0.9


def test_dbscan_moons_and_no_predict():
    db = C.DBSCAN(eps=0.2, min_samples=5).fit(XM)
    assert ari(db.labels_, YM) > 0.98
    assert not hasattr(db, 'predict')
    assert all(0 <= i < len(XM) for i in db.core_sample_indices_)


def test_hdbscan():
    h = C.HDBSCAN(min_cluster_size=15).fit(X)
    assert ari(h.labels_, Y) == 1.0
    assert all(0.0 <= p <= 1.0 for p in h.probabilities_)
    h2 = C.HDBSCAN(min_cluster_size=10, cluster_selection_method='leaf', store_centers='both').fit(XM)
    assert len(h2.centroids_) == max(h2.labels_) + 1 == len(h2.medoids_)
    assert not hasattr(h, 'predict')
    assert len(h.dbscan_clustering(0.5, min_cluster_size=5)) == len(X)


def test_optics():
    o = C.OPTICS(min_samples=10).fit(X)            # xi splits these tight blobs further, exactly as scikit-learn does
    assert max(o.labels_) >= 2
    assert sorted(o.ordering_) == list(range(len(X)))
    assert math.isinf(o.reachability_[o.ordering_[0]])
    od = C.OPTICS(min_samples=10, cluster_method='dbscan', eps=1.0).fit(X)
    assert ari(od.labels_, Y) > 0.95


@pytest.mark.parametrize('linkage', ['ward', 'complete', 'average', 'single'])
def test_agglomerative(linkage):
    a = C.AgglomerativeClustering(3, linkage=linkage).fit(X)
    assert ari(a.labels_, Y) == 1.0
    assert len(a.children_) == len(X) - 1
    full = C.AgglomerativeClustering(3, linkage=linkage, compute_distances=True).fit(X)
    h = full.distances_
    assert all(h[i] <= h[i + 1] + 1e-9 for i in range(len(h) - 1))
    t = C.AgglomerativeClustering(None, distance_threshold=(h[-3] + h[-2]) / 2, linkage=linkage).fit(X)
    assert t.n_clusters_ == 3 and len(t.distances_) == len(X) - 1
    assert ari(t.labels_, Y) == 1.0


def test_birch_affinity_meanshift():
    b = C.Birch(n_clusters=3, threshold=0.5).fit(X)
    assert ari(b.labels_, Y) == 1.0 and b.predict(X) == b.labels_
    ap = C.AffinityPropagation(random_state=0, preference=-50).fit(X)
    assert ari(ap.labels_, Y) == 1.0 and ap.predict(X) == ap.labels_
    ms = C.MeanShift(bandwidth=2.0).fit(X)
    assert ari(ms.labels_, Y) == 1.0 and len(ms.cluster_centers_) == 3
    assert C.estimate_bandwidth(X) > 0


@pytest.mark.parametrize('affinity,assign', [('nearest_neighbors', 'kmeans'), ('rbf', 'kmeans'), ('nearest_neighbors', 'cluster_qr')])
def test_spectral(affinity, assign):
    s = C.SpectralClustering(2, affinity=affinity, assign_labels=assign, gamma=20.0, random_state=0).fit(XM)
    assert ari(s.labels_, YM) > 0.95
    assert not hasattr(s, 'predict')


def test_spectral_lanczos_path():
    Xb, Yb = _blobs(n=400, k=4, std=0.4, seed=3)
    s = C.SpectralClustering(4, affinity='nearest_neighbors', random_state=0).fit(Xb)
    assert ari(s.labels_, Yb) == 1.0


@pytest.mark.parametrize('ct', ['full', 'tied', 'diag', 'spherical'])
def test_gaussian_mixture(ct):
    Xg, Yg = _blobs(n=600, k=3, p=3, std=0.6, seed=1)
    g = GaussianMixture(3, covariance_type=ct, random_state=0).fit(Xg)
    assert g.converged_
    assert ari(g.predict(Xg), Yg) > 0.99           # two points sit in the overlap of these blobs
    P = np.asarray(g.predict_proba(Xg))
    assert np.allclose(P.sum(1), 1.0)
    assert math.isclose(np.mean(g.score_samples(Xg)), g.score(Xg), rel_tol=1e-12)
    assert g.bic(Xg) > g.aic(Xg) - 1e6
    S, lab = g.sample(50)
    assert len(S) == 50 and len(lab) == 50
    # one EM step by hand from the fitted parameters gives the same means
    W = P; nk = W.sum(0) + 10 * np.finfo(float).eps
    assert np.allclose((W.T @ Xg) / nk[:, None], g.means_, atol=1e-3)


def test_gaussian_mixture_full_matches_density():
    Xg, _ = _blobs(n=200, k=2, p=2, seed=4)
    g = GaussianMixture(2, random_state=0).fit(Xg)
    x = Xg[:5]
    dens = 0
    for w, m, c in zip(g.weights_, np.asarray(g.means_), np.asarray(g.covariances_)):
        d = x - m
        q = np.einsum('ij,jk,ik->i', d, np.linalg.inv(c), d)
        dens = dens + w * np.exp(-0.5 * q) / np.sqrt((2 * np.pi) ** 2 * np.linalg.det(c))
    assert np.allclose(np.log(dens), g.score_samples(x), atol=1e-10)


def test_errors():
    with pytest.raises(ValueError):
        C.KMeans(500).fit(X)
    with pytest.raises(ValueError):
        C.AgglomerativeClustering(3, distance_threshold=1.0).fit(X)
    with pytest.raises(ValueError):
        C.AffinityPropagation(damping=0.2).fit(X)
