"""Maps must unroll a spiral, keep neighbours together, and agree with exact results from SciPy."""
import math
import random

import numpy as np
import pytest
import scipy.linalg
import scipy.sparse.csgraph
from scipy.spatial.distance import cdist

import vectorphile as vp
from vectorphile.manifold import MDS, TSNE, UMAP, Isomap, LocallyLinearEmbedding, SpectralEmbedding


def _groups(n=120, seed=5):
    r = random.Random(seed)
    centres = [[r.gauss(0, 2.2) for _ in range(12)] for _ in range(6)]
    return [[m + r.gauss(0, 1) for m in centres[i % 6]] for i in range(n)]


def _roll(n=300):
    r = np.random.default_rng(0)
    u = 1.5 * np.pi * (1 + 2 * r.random(n))
    return np.stack([u * np.cos(u), 8 * r.random(n), u * np.sin(u)], 1), u


def _kept(X, Y, k):
    a, b = (np.argsort(cdist(Z, Z) + np.diag([np.inf] * len(Z)), 1)[:, :k] for Z in (np.array(X), np.array(Y)))
    return np.mean([len(set(p) & set(q)) / k for p, q in zip(a, b)])


@pytest.mark.parametrize('model', [TSNE(perplexity=12, random_state=0), UMAP(n_neighbors=12, random_state=0)])
def test_keeps_neighbours(model):
    X = _groups()
    Y = model.fit_transform(X)
    assert _kept(X, Y, 8) > 0.5
    assert np.abs(Y).max() < 200
    one = np.argmin(cdist(Y, Y) + np.diag([np.inf] * len(Y)), 1)
    assert np.mean(one % 6 == np.arange(len(Y)) % 6) > 0.9


def test_tsne_few_points_and_same_seed():
    X = _groups(8)
    a = TSNE(random_state=1).fit_transform(X)
    assert a == TSNE(random_state=1).fit_transform(X)
    assert np.isfinite(a).all()


def test_isomap_unrolls_and_uses_graph_distances():
    X, u = _roll()
    model = Isomap(n_neighbors=10)
    Y = np.array(model.fit_transform(X.tolist()))
    assert abs(np.corrcoef(Y[:, 0], np.argsort(np.argsort(u)))[0, 1]) > 0.97
    D = cdist(X, X)
    G = np.zeros_like(D)
    for i, r in enumerate(np.argsort(D + np.diag([np.inf] * len(D)), 1)[:, :10]):
        G[i, r] = G[r, i] = D[i, r]
    want = scipy.sparse.csgraph.shortest_path(G, directed=False)
    np.testing.assert_allclose(np.array(model.dist_matrix_.tolist()), want, rtol=1e-7, atol=1e-6)


def test_isomap_joins_islands():
    Y = Isomap(n_neighbors=2).fit_transform([[0.0], [1.0], [2.0], [50.0], [51.0], [52.0]])
    d = [r[0] for r in Y]
    assert np.isfinite(Y).all()
    np.testing.assert_allclose(sorted(abs(a - d[0]) for a in d), [0, 1, 2, 50, 51, 52], atol=1e-6)


def test_lle_is_the_smallest_eigenspace():
    X, u = _roll()
    model = LocallyLinearEmbedding(n_neighbors=12)
    Y = np.array(model.fit_transform(X.tolist()))
    W = np.zeros((300, 300))
    for i, r in enumerate(np.argsort(cdist(X, X) + np.diag([np.inf] * 300), 1)[:, :12]):
        Z = X[r] - X[i]
        C = Z @ Z.T
        w = np.linalg.solve(C + np.eye(12) * 1e-3 * np.trace(C), np.ones(12))
        W[i, r] = w / w.sum()
    M = np.eye(300) - W
    val, vec = scipy.linalg.eigh(M.T @ M, subset_by_index=[0, 2])
    assert model.reconstruction_error_ == pytest.approx(val[1:].sum(), rel=1e-4)
    # the same plane, whatever the signs
    np.testing.assert_allclose(np.linalg.svd(Y.T @ vec[:, 1:])[1], [1, 1], atol=1e-4)
    assert max(abs(np.corrcoef(Y[:, k], u)[0, 1]) for k in (0, 1)) > 0.8


def test_spectral_solves_the_laplacian():
    X = np.array(_groups())
    model = SpectralEmbedding(n_components=3, affinity='rbf', gamma=0.05)
    Y = np.array(model.fit_transform(X.tolist()))
    A = np.exp(-0.05 * cdist(X, X, 'sqeuclidean')) * (1 - np.eye(len(X)))
    d = A.sum(1)
    val, vec = scipy.linalg.eigh(np.diag(d) - A, np.diag(d), subset_by_index=[0, 3])
    for k in range(3):
        assert abs(np.dot(Y[:, k] * d, vec[:, k + 1])) == pytest.approx(1, abs=1e-6)


def test_mds_restores_a_plane_and_lowers_the_stress():
    P = np.random.default_rng(1).normal(size=(40, 2))
    Y = np.array(MDS().fit_transform((P @ np.array([[1, 0, 2.0], [0, 1, 1.0]])).tolist()))
    np.testing.assert_allclose(cdist(Y, Y), cdist(P @ [[1, 0, 2.0], [0, 1, 1.0]], P @ [[1, 0, 2.0], [0, 1, 1.0]]), atol=1e-5)
    X = _groups(60)
    plain, better = MDS(metric=False), MDS()
    plain.fit(X)
    better.fit(X)
    assert better.stress_ < 0.9 * plain.stress_


def test_umap_places_new_points_near_their_group():
    X = _groups(180)
    model = UMAP(n_neighbors=10, random_state=0).fit(X[:120])
    new = np.array(model.transform(X[120:]))
    near = np.argmin(cdist(new, np.array(model.embedding_)), 1)
    assert np.mean(near % 6 == np.arange(120, 180) % 6) > 0.9


def test_wrong_input_is_explained():
    with pytest.raises(ValueError, match='at least 2'):
        vp.TSNE().fit_transform([[1.0, 2.0]])
    with pytest.raises(ValueError, match='affinity'):
        SpectralEmbedding(affinity='x').fit_transform([[1.0], [2.0]])
