"""vectorphile.spatial against scipy.spatial."""
import math
import pickle

import numpy as onp
import pytest

ss = pytest.importorskip('scipy.spatial')
import vectorphile.spatial as vs
import vectorphile.spatial.distance as vd

R = onp.random.default_rng(0)
A, B = R.normal(size=(40, 5)), R.normal(size=(30, 5))
W = R.random(5)


def n(x): return onp.array(x.tolist() if hasattr(x, 'tolist') else x)
def close(a, b, tol=1e-12): onp.testing.assert_allclose(n(a), n(b), rtol=tol, atol=tol)


@pytest.mark.parametrize('m', ['euclidean', 'sqeuclidean', 'cityblock', 'chebyshev', 'cosine', 'correlation', 'braycurtis',
                               'canberra', 'hamming', 'jaccard', 'seuclidean', 'mahalanobis', 'minkowski', 'jensenshannon',
                               'dice', 'rogerstanimoto', 'russellrao', 'sokalsneath', 'yule'])
def test_metrics(m):
    a, b = A, B
    if m in ('hamming', 'jaccard'): a, b = onp.round(A), onp.round(B)
    if m in vd._BOOL: a, b = A > 0, B > 0
    if m == 'jensenshannon': a, b = abs(A), abs(B)
    kw = {'p': 3} if m == 'minkowski' else {}
    close(vd.cdist(a, b, m, **kw), ss.distance.cdist(a, b, m, **kw), 1e-9)
    close(vd.pdist(a, m, **kw), ss.distance.pdist(a, m, **kw), 1e-9)
    if m not in ('seuclidean', 'mahalanobis'):
        close(getattr(vd, m)(a[0], b[0], **kw), getattr(ss.distance, m)(a[0], b[0], **kw), 1e-9)
    if m not in ('seuclidean', 'mahalanobis', 'jensenshannon'):
        close(vd.cdist(a, b, m, w=W, **kw), ss.distance.cdist(a, b, m, w=W, **kw), 1e-9)


def test_squareform_misc():
    d = ss.distance.pdist(A)
    close(vd.squareform(d), ss.distance.squareform(d)); close(vd.squareform(vd.squareform(d)), d)
    with pytest.raises(ValueError): vd.squareform(onp.arange(5.0))
    close(vs.distance_matrix(A, B, p=1), ss.distance_matrix(A, B, p=1))
    assert vd.directed_hausdorff(A, B)[0] == pytest.approx(ss.distance.directed_hausdorff(A, B)[0])
    close(vd.cdist(A, B, lambda u, v: float(abs(u - v).sum())), ss.distance.cdist(A, B, 'cityblock'))
    for x, y in zip(vs.procrustes(A, A[:, ::-1] * 2 + 1), ss.procrustes(A, A[:, ::-1] * 2 + 1)): close(x, y, 1e-9)
    s, e = [1.0, 0, 0], [0, 1.0, 0]
    close(vs.geometric_slerp(s, e, onp.linspace(0, 1, 5)), ss.geometric_slerp(s, e, onp.linspace(0, 1, 5)))


@pytest.mark.parametrize('p', [1, 2, 3.5, math.inf])
@pytest.mark.parametrize('d', [1, 2, 3, 10])
def test_kdtree(p, d):
    X, Q = R.normal(size=(1500, d)), R.normal(size=(300, d)) * 1.5
    t, s = vs.KDTree(X), ss.cKDTree(X)
    for k in (1, 4, [2, 5]):
        (a, i), (b, j) = t.query(Q, k, p=p), s.query(Q, k, p=p)
        close(a, b); assert (n(i) == j).all()
    (a, i), (b, j) = t.query(Q, 5, p=p, distance_upper_bound=.3), s.query(Q, 5, p=p, distance_upper_bound=.3)
    close(a, b); assert (n(i) == j).all()
    r = .2 * d ** .5
    assert t.query_ball_point(Q, r, p=p) == [sorted(v) for v in s.query_ball_point(Q, r, p=p)]
    assert t.query_pairs(r / 4, p=p) == s.query_pairs(r / 4, p=p)
    u, v = vs.KDTree(Q), ss.cKDTree(Q)
    assert n(t.count_neighbors(u, [r, 2 * r], p=p)).tolist() == s.count_neighbors(v, [r, 2 * r], p=p).tolist()
    e = s.sparse_distance_matrix(v, r, p=p); g = t.sparse_distance_matrix(u, r, p=p)
    assert set(e.keys()) == set(g); close([g[k] for k in e.keys()], [e[k] for k in e.keys()], 1e-9)


def test_kdtree_edges():
    t = vs.KDTree(onp.zeros((50, 2)))
    assert n(t.query([0, 0], 3)[1]).tolist() == [0, 1, 2]
    d, i = vs.KDTree([[0.0, 0], [1, 1]]).query([0, 0], 4)
    assert n(i).tolist() == [0, 1, 2, 2] and n(d)[2] == math.inf
    assert pickle.loads(pickle.dumps(t)).query([1, 0])[0] == 1.0
    b = vs.BallTree(A, metric='canberra')
    close(b.query(B, 3)[0], onp.sort(ss.distance.cdist(B, A, 'canberra'), 1)[:, :3])
    i, d = vs.BallTree(A).query_radius(B, 1.5, return_distance=True)
    assert [len(v) for v in i] == (ss.distance.cdist(B, A) <= 1.5).sum(1).tolist()


SETS = {'uniform': R.random((400, 2)), 'grid': onp.stack(onp.meshgrid(onp.arange(15.), onp.arange(12.)), -1).reshape(-1, 2),
        'tenths': onp.stack(onp.meshgrid(onp.arange(12.), onp.arange(12.)), -1).reshape(-1, 2) * .1,
        'circle': onp.stack([onp.cos(onp.arange(100) * .0628318), onp.sin(onp.arange(100) * .0628318)], 1),
        'cluster': R.normal(size=(300, 2)) * onp.repeat([1e-7, 1.], 150)[:, None],
        'dups': onp.repeat(R.random((60, 2)), 3, 0)}


def _check_tri(t, P):
    s, nb, d = n(t.simplices), n(t.neighbors), P.shape[1]
    V = P[s]
    vol = abs(onp.linalg.det(V[:, 1:] - V[:, :1])) / math.factorial(d)
    assert vol.sum() == pytest.approx(ss.ConvexHull(P).volume, rel=1e-9)
    assert len(set(map(tuple, P[onp.unique(s)]))) == len(set(map(tuple, P)))
    for i in range(len(s)):
        for k in range(d + 1):
            if nb[i, k] >= 0:
                assert i in nb[nb[i, k]] and set(onp.delete(s[i], k)) <= set(s[nb[i, k]])
    good = vol > 1e-13 * vol.max()
    E = V[good][:, 1:] - V[good][:, :1]
    c = onp.linalg.solve(E, .5 * (E ** 2).sum(-1)[..., None])[..., 0]
    rad = onp.linalg.norm(c, axis=1)
    near = ss.cKDTree(P).query(c + V[good][:, 0])[0]
    ok = rad < 1e3 * onp.ptp(P)
    assert (near >= rad * (1 - 1e-6))[ok].all()         # empty circumspheres


@pytest.mark.parametrize('name', SETS)
def test_delaunay2(name):
    P = SETS[name]; t = vs.Delaunay(P)
    _check_tri(t, P)
    assert len(t.coplanar) == len(P) - len(set(map(tuple, P)))
    if name == 'uniform':
        e = ss.Delaunay(P)
        f = lambda a: {tuple(sorted(r)) for r in n(a).tolist()}
        assert f(t.simplices) == f(e.simplices) and f(t.convex_hull) == f(e.convex_hull)
        Q = R.random((500, 2)) * 1.2 - .1
        a, b = n(t.find_simplex(Q)), e.find_simplex(Q)
        assert ((a == -1) == (b == -1)).all()
        assert all(set(n(t.simplices)[i]) == set(e.simplices[j]) for i, j in zip(a, b) if i >= 0)
        (p, i), (q, j) = t.vertex_neighbor_vertices, e.vertex_neighbor_vertices
        assert all(sorted(n(i)[n(p)[k]:n(p)[k + 1]]) == sorted(j[q[k]:q[k + 1]]) for k in range(len(P)))


@pytest.mark.parametrize('P', [R.random((200, 3)), onp.stack(onp.meshgrid(*[onp.arange(5.)] * 3), -1).reshape(-1, 3),
                               R.normal(size=(80, 4)), onp.repeat(R.random((40, 3)), 2, 0)], ids=['r3', 'grid3', 'r4', 'dup3'])
def test_delaunay_nd(P):
    _check_tri(vs.Delaunay(P), P)


@pytest.mark.parametrize('P', [R.random((500, 2)), R.normal(size=(500, 3)), R.normal(size=(100, 5)), SETS['grid'],
                               onp.stack(onp.meshgrid(*[onp.arange(6.)] * 3), -1).reshape(-1, 3) @ onp.linalg.qr(R.normal(size=(3, 3)))[0] * .1 + 5],
                         ids=['r2', 'r3', 'r5', 'grid', 'cube'])
def test_hull(P):
    a, b = vs.ConvexHull(P), ss.ConvexHull(P)
    assert a.volume == pytest.approx(b.volume) and a.area == pytest.approx(b.area)
    if len(P) not in (216,): assert set(n(a.vertices)) == set(b.vertices)
    assert (P @ n(a.equations)[:, :-1].T + n(a.equations)[:, -1]).max() < 1e-12 * max(1, abs(P).max())
    if P.shape[1] == 2:
        v = n(a.vertices).tolist(); w = b.vertices.tolist(); k = v.index(w[0]); assert v[k:] + v[:k] == w


def test_degenerate():
    for bad in ([[0, 0], [1, 1], [2, 2.]], [[0, 0.]] * 5, [[0, 0], [1, 1.]]):
        for f in (vs.ConvexHull, vs.Delaunay):
            with pytest.raises(vs.QhullError): f(bad)
    with pytest.raises(ValueError): vs.Delaunay([[0, 0], [1, float('nan')], [2, 2], [0, 1]])


@pytest.mark.parametrize('P', [R.random((150, 2)), SETS['grid'], R.random((60, 3)), onp.stack(onp.meshgrid(*[onp.arange(4.)] * 3), -1).reshape(-1, 3)],
                         ids=['r2', 'grid2', 'r3', 'grid3'])
def test_voronoi(P):
    a, b = vs.Voronoi(P), ss.Voronoi(P)
    assert len(a.vertices) == len(b.vertices)
    d, m = ss.cKDTree(b.vertices).query(n(a.vertices)); assert d.max() < 1e-7
    def key(v, f): return {(tuple(sorted(p)), tuple(sorted(-1 if x < 0 else int(f(x)) for x in r))) for p, r in zip(n(v.ridge_points).tolist(), v.ridge_vertices)}
    assert key(a, lambda x: m[x]) == key(b, lambda x: x)
    for i in range(len(P)):
        r, s = a.regions[int(a.point_region[i])], b.regions[b.point_region[i]]
        assert sorted(-1 if x < 0 else int(m[x]) for x in r) == sorted(s)


def test_sphere_halfspace():
    P = R.normal(size=(60, 3)); P /= onp.linalg.norm(P, axis=1)[:, None]
    a, b = vs.SphericalVoronoi(P * 2 + 1, 2, [1, 1, 1]), ss.SphericalVoronoi(P * 2 + 1, 2, onp.ones(3))
    close(a.calculate_areas(), b.calculate_areas(), 1e-8)
    H = onp.array([[-1, 0., 0.], [0., -1., 0.], [2., 1., -4.], [-.5, 1., -2.]])
    f = lambda x: onp.array(sorted(map(tuple, onp.round(n(x), 9))))
    close(f(vs.HalfspaceIntersection(H, [.5, .5]).intersections), f(ss.HalfspaceIntersection(H, onp.array([.5, .5])).intersections))


def test_strided_inputs():
    import vectorphile.numpy as np
    a = np.asarray(R.normal(size=(6, 40)))
    for x in (a.T, a.T[:, ::2], a[:, 3:30], a.T.astype('float32')):
        o = n(x).astype('float64')
        close(vs.cdist(x, x), ss.distance.cdist(o, o), 1e-9)
        close(vs.KDTree(x).query(x, 2)[0], ss.cKDTree(o).query(o, 2)[0], 1e-9)
    close(vs.ConvexHull(a.T[:, 1:3]).volume, ss.ConvexHull(n(a.T[:, 1:3])).volume)
