"""Spatial algorithms with scipy.spatial's API, native (_vp_spa) and free of external libraries.

KDTree / cKDTree / BallTree, ConvexHull and Delaunay in any dimension, Voronoi (2-D and 3-D), SphericalVoronoi,
HalfspaceIntersection, procrustes, distance_matrix and the metrics of vectorphile.spatial.distance.

2-D Delaunay uses exact predicates, so grids, collinear runs and near-duplicates are handled exactly. Higher dimensions go
through the lifted convex hull; cospherical points are split by a tiny perturbation of the lifted coordinate.
"""
import math

import vectorphile.numpy as np
from vectorphile._core import _vp_spa as _S
from vectorphile.spatial import distance
from vectorphile.spatial.distance import (_arr, _f64, braycurtis, canberra, cdist, chebyshev, cityblock, correlation, cosine,
                                          directed_hausdorff, euclidean, hamming, jaccard, jensenshannon, mahalanobis,
                                          minkowski, pdist, seuclidean, sqeuclidean, squareform)

_I = 'int64'


class QhullError(RuntimeError):
    """The input is degenerate for the requested construction (flat, too few points, ...)."""


def _points(points, name='points'):
    P = _f64(points)
    if P.ndim != 2:
        raise ValueError(f'`{name}` should be a 2-dimensional array')
    if P.shape[1] < 2:
        raise ValueError('Need at least 2-D data')
    if P.shape[0] <= P.shape[1]:
        raise QhullError(f'{P.shape[0]} points in {P.shape[1]} dimensions: at least {P.shape[1] + 1} are needed')
    if not bool(np.isfinite(P).all()):
        raise ValueError(f'`{name}` cannot contain NaN or infinity')
    return P


# ── k-d tree ──────────────────────────────────────────────────────────────────

def _norm(p):
    p = float(p)
    if p < 1:
        raise ValueError('Only p-norms with 1<=p<=infinity permitted')
    return (1 if p == 1 else 2 if p == 2 else 0 if p == math.inf else 3), (p if p != math.inf else 1.0)


class KDTree:
    """k-d tree for fast exact nearest-neighbour and radius lookup."""

    def __init__(self, data, leafsize=16, compact_nodes=True, copy_data=False, balanced_tree=True, boxsize=None):
        if boxsize is not None:
            raise NotImplementedError('periodic boxes (boxsize) are not supported')
        if leafsize < 1:
            raise ValueError('leafsize must be at least 1')
        D = _f64(data, copy=copy_data)
        if D.ndim != 2:
            raise ValueError('data must be 2 dimensions')
        if not bool(np.isfinite(D).all()):
            raise ValueError('data must be finite, check for nan or inf values')
        self.data, self.leafsize, self.boxsize = D, leafsize, None
        self.n, self.m = D.shape
        if self.n:
            self.mins, self.maxes = D.min(axis=0), D.max(axis=0)
        self._tree = _S.kd_build(D, self.n, self.m, int(leafsize))

    def __reduce__(self):
        return type(self), (self.data, self.leafsize)

    def _q(self, x):
        x = _f64(x)
        if x.ndim == 0 or x.shape[-1] != self.m:
            raise ValueError(f'x must consist of vectors of length {self.m} but has shape {tuple(x.shape)}')
        if not bool(np.isfinite(x).all()):
            raise ValueError("'x' must be finite, check for nan or inf values")
        return _f64(x.reshape(-1, self.m)), tuple(x.shape[:-1])

    def query(self, x, k=1, eps=0, p=2, distance_upper_bound=math.inf, workers=1):
        """(distances, indices) of the k nearest neighbours; missing ones are (inf, n). `eps` is accepted, results are exact."""
        Q, lead = self._q(x)
        kind, q = _norm(p)
        pick = None
        if not isinstance(k, int):
            pick = [int(v) for v in np.asarray(k).reshape(-1).tolist()] if np.ndim(k) else None
            k = max(pick) if pick else int(k)
        if k < 1 or (pick and min(pick) < 1):
            raise ValueError('k must be an integer greater than or equal to 1')
        nq = Q.shape[0]
        d, i = _S.kd_knn(self._tree, Q, nq, k, kind, q, float(distance_upper_bound))
        d, i = _arr(d, (nq, k)), _arr(i, (nq, k), _I)
        if pick:
            c = np.array(pick, dtype=_I) - 1
            d, i, k = d[:, c], i[:, c], len(pick)
        elif k == 1:
            if not lead:
                return float(d[0, 0]), int(i[0, 0])
            return d.reshape(lead), i.reshape(lead)
        return d.reshape(lead + (k,)), i.reshape(lead + (k,))

    def _ball(self, Q, r, p, count=False):
        kind, q = _norm(p)
        n = Q.shape[0]
        c, i = _S.kd_radius(self._tree, Q, n, _f64(np.broadcast_to(_f64(r), (n,)), copy=True), kind, q, int(count))
        return np.frombuffer(c, dtype=_I), np.frombuffer(i, dtype=_I)

    def query_ball_point(self, x, r, p=2.0, eps=0, workers=1, return_sorted=None, return_length=False):
        """Indices (sorted) of the points within r of each x: a list, or a list of lists for several x."""
        Q, lead = self._q(x)
        r = _f64(r)
        c, i = self._ball(Q, np.broadcast_to(r, lead).reshape(-1) if r.ndim else r, p, return_length)
        if return_length:
            return c.reshape(lead) if lead else int(c[0])
        out, o, i = [], 0, i.tolist()
        for n in c.tolist():
            out.append(i[o:o + n]); o += n
        for s in reversed(lead[1:]):
            out = [out[a:a + s] for a in range(0, len(out), s)]
        return out if lead else out[0]

    def query_ball_tree(self, other, r, p=2.0, eps=0):
        return other.query_ball_point(self.data, r, p) if self.n else []

    def _pairs(self, other, r, p):
        c, j = other._ball(self.data, float(r), p)
        return np.repeat(np.arange(self.n), c), j

    def query_pairs(self, r, p=2.0, eps=0, output_type='set'):
        """Pairs i < j at distance <= r."""
        i, j = self._pairs(self, r, p)
        m = i < j
        out = np.stack([i[m], j[m]], axis=1)
        return out if output_type == 'ndarray' else set(map(tuple, out.tolist()))

    def count_neighbors(self, other, r, p=2.0, weights=None, cumulative=True):
        """Number of pairs (one point from each tree) at distance <= r, for each r."""
        rs = _f64(r)
        w1, w2 = weights if isinstance(weights, tuple) else (weights, weights)
        res = []
        for v in rs.reshape(-1).tolist():
            if weights is None:
                res.append(int(other._ball(self.data, v, p, True)[0].sum()))
            else:
                i, j = self._pairs(other, v, p)
                a = 1.0 if w1 is None else _f64(w1)[i]
                b = 1.0 if w2 is None else _f64(w2)[j]
                res.append(float((np.ones(i.shape) * a * b).sum()))
        if not cumulative:
            res = res[:1] + [b - a for a, b in zip(res, res[1:])]
        return np.array(res).reshape(rs.shape) if rs.ndim else res[0]

    def sparse_distance_matrix(self, other, max_distance, p=2.0, output_type='dict'):
        """Distances up to max_distance: {(i, j): d}, or (i, j, d) arrays with output_type='coo'."""
        i, j = self._pairs(other, max_distance, p)
        d = minkowski_distance(self.data[i], other.data[j], p) if i.size else np.zeros(0)
        if output_type == 'dict':
            return dict(zip(zip(i.tolist(), j.tolist()), d.tolist()))
        return i, j, d


cKDTree = KDTree


class BallTree:
    """scikit-learn's BallTree interface: k-d tree search for the minkowski family, native brute force for other metrics."""

    def __init__(self, X, leaf_size=40, metric='euclidean', p=2, **kwargs):
        self.data = _f64(X)
        self.metric, self._kw = metric, kwargs
        self._p = {'euclidean': 2, 'l2': 2, 'manhattan': 1, 'cityblock': 1, 'l1': 1, 'chebyshev': math.inf, 'infinity': math.inf,
                   'minkowski': p}.get(metric) if isinstance(metric, str) and not kwargs else None
        self._tree = KDTree(self.data, leaf_size) if self._p is not None else None

    def query(self, X, k=1, return_distance=True, dualtree=False, breadth_first=False, sort_results=True):
        X = _f64(X)
        if not 1 <= k <= self.data.shape[0]:
            raise ValueError('k must be less than or equal to the number of training points')
        if self._tree is not None:
            d, i = self._tree.query(X, k, p=self._p)
            d, i = d.reshape(-1, k), i.reshape(-1, k)
        else:
            D = cdist(X, self.data, self.metric, **self._kw)
            i = np.argsort(D, axis=1, kind='stable')[:, :k]
            d = np.take_along_axis(D, i, axis=1)
        return (d, i) if return_distance else i

    def query_radius(self, X, r, return_distance=False, count_only=False, sort_results=False):
        X = _f64(X)
        if self._tree is not None:
            if count_only:
                return self._tree.query_ball_point(X, r, self._p, return_length=True)
            idx = self._tree.query_ball_point(X, r, self._p)
            if not return_distance:
                return idx
            dist = [minkowski_distance(self.data[np.array(ix, dtype=_I)], x, self._p).tolist() if ix else [] for ix, x in zip(idx, X)]
        else:
            D = cdist(X, self.data, self.metric, **self._kw)
            M = D <= (_f64(r).reshape(-1, 1) if np.ndim(r) else r)
            if count_only:
                return M.sum(axis=1)
            idx = [np.nonzero(m)[0].tolist() for m in M]
            if not return_distance:
                return idx
            dist = [[float(row[j]) for j in ix] for row, ix in zip(D, idx)]
        if sort_results:
            o = [sorted(range(len(d)), key=d.__getitem__) for d in dist]
            idx, dist = [[ix[a] for a in s] for ix, s in zip(idx, o)], [[d[a] for a in s] for d, s in zip(dist, o)]
        return idx, dist


def minkowski_distance_p(x, y, p=2):
    d = np.abs(_f64(x) - _f64(y))
    return d.max(axis=-1) if p == math.inf else d.sum(axis=-1) if p == 1 else (d * d if p == 2 else d ** p).sum(axis=-1)


def minkowski_distance(x, y, p=2):
    d = minkowski_distance_p(x, y, p)
    return d if p in (1, math.inf) else np.sqrt(d) if p == 2 else d ** (1.0 / p)


def distance_matrix(x, y, p=2, threshold=1000000):
    """All pairwise p-norm distances between the rows of x and y."""
    return cdist(x, y, 'minkowski', p=p)


# ── convex hull ───────────────────────────────────────────────────────────────

def _hull(X, eps):
    n, d = X.shape
    try:
        r = _S.hull(_f64(X), n, d, eps)
    except ArithmeticError as e:
        raise QhullError(str(e)) from None
    if r is None:
        raise QhullError('initial simplex is flat: the points lie in a lower-dimensional subspace')
    v, nb, eq, area, vol = r
    m = len(area) // 8
    return _arr(v, (m, d), _I), _arr(nb, (m, d), _I), _arr(eq, (m, d + 1)), np.frombuffer(area, dtype='float64'), vol


class ConvexHull:
    """Convex hull: simplices, neighbors, equations (outward normal, offset), vertices (counter-clockwise in 2-D), area, volume."""

    def __init__(self, points, incremental=False, qhull_options=None):
        self._init(_points(points))

    def _init(self, P):
        self.points, (self.npoints, self.ndim) = P, P.shape
        c = (P.min(axis=0) + P.max(axis=0)) * 0.5
        X = P - c
        scale = float(np.abs(X).max())
        s, nb, eq, area, vol = _hull(X, 4e-15 * self.ndim * scale)
        off = eq[:, -1] - (eq[:, :-1] * c).sum(axis=1)
        self.equations = np.concatenate([eq[:, :-1], off.reshape(-1, 1)], axis=1)
        self.simplices, self.neighbors, self.nsimplex = s, nb, s.shape[0]
        self.area, self.volume = float(area.sum()), float(vol)
        self.coplanar = np.zeros((0, 3), dtype=_I)
        self.good = None
        if self.ndim == 2:
            sl, nl = s.tolist(), nb.tolist()
            out, cur, came = [], 0, sl[0][0]
            for _ in sl:                                # walk the polygon edge by edge
                out.append(came)
                k = sl[cur].index(came)
                came, cur = sl[cur][1 - k], nl[cur][k]
            V = P[np.array(out, dtype=_I)]
            W = np.roll(V, -1, axis=0)
            if float(((V[:, 0] - V[0, 0]) * (W[:, 1] - V[0, 1]) - (W[:, 0] - V[0, 0]) * (V[:, 1] - V[0, 1])).sum()) < 0:
                out.reverse()
            self.vertices = np.array(out, dtype=_I)
        else:
            self.vertices = np.unique(s)

    @property
    def min_bound(self): return self.points.min(axis=0)

    @property
    def max_bound(self): return self.points.max(axis=0)

    def add_points(self, points, restart=False):
        self._init(np.concatenate([self.points, _f64(points)]))

    def close(self):
        pass


# ── Delaunay ──────────────────────────────────────────────────────────────────

def _delaunay_nd(P):
    n, d = P.shape
    lo, hi = P.min(axis=0), P.max(axis=0)
    scale = float((hi - lo).max()) * 0.5
    if scale == 0:
        raise QhullError('all points coincide')
    X = (P - (lo + hi) * 0.5) / scale
    z = (X * X).sum(axis=1)
    noise = np.random.default_rng(0x5EED).random(n)
    best = err = None
    for jitter in (1e-11, 1e-9, 1e-12, 1e-8):
        try:
            s, nb, eq, _, _ = _hull(np.concatenate([X, (z + noise * jitter).reshape(-1, 1)], axis=1), 2e-14)
        except QhullError as e:
            err = e
            continue
        low = eq[:, d] < -1e-9
        s2, nb2 = s[low], nb[low]
        used = np.zeros(n, dtype=_I)
        used[s2.reshape(-1)] = 1
        missing = np.nonzero(used == 0)[0]
        if best is None or missing.size < best[2].size:
            remap = np.cumsum(low.astype(_I)) - 1
            remap = np.where(low, remap, -1)
            best = s2, remap[nb2.reshape(-1)].reshape(nb2.shape), missing
        if missing.size == 0:
            break
        have = np.nonzero(used)[0]                      # points missing only because they are duplicates are fine
        dd, _ = KDTree(P[have]).query(P[missing])
        if float(np.max(dd)) == 0:
            break
    if best is None:
        raise err
    s, nb, missing = best
    cop = np.zeros((0, 3), dtype=_I)
    if missing.size:
        vs = np.zeros(n, dtype=_I)
        vs[s.reshape(-1)] = np.repeat(np.arange(s.shape[0]), d + 1)
        have = np.unique(s)
        _, k = KDTree(P[have]).query(P[missing])
        near = have[k]
        cop = np.stack([missing, vs[near], near], axis=1)
    return s, nb, cop


class Delaunay:
    """Delaunay triangulation: simplices, neighbors (opposite each vertex, -1 outside), find_simplex, transform, ..."""

    def __init__(self, points, furthest_site=False, incremental=False, qhull_options=None):
        if furthest_site:
            raise NotImplementedError('furthest_site triangulations are not supported')
        self._init(_points(points))

    def _init(self, P):
        self.points, (self.npoints, self.ndim) = P, P.shape
        self.furthest_site = False
        if self.ndim == 2:
            r = _S.delaunay2(P, self.npoints)
            if r is None:
                raise QhullError('initial simplex is flat: all points are collinear')
            self.simplices, self.neighbors, self.coplanar = (np.frombuffer(b, dtype=_I).reshape(-1, 3) for b in r)
        else:
            self.simplices, self.neighbors, self.coplanar = _delaunay_nd(P)
        self.nsimplex = self.simplices.shape[0]
        self._cache = {}

    def add_points(self, points, restart=False):
        self._init(np.concatenate([self.points, _f64(points)]))

    def close(self):
        pass

    @property
    def min_bound(self): return self.points.min(axis=0)

    @property
    def max_bound(self): return self.points.max(axis=0)

    @property
    def convex_hull(self):
        """Vertices of the facets on the hull."""
        s, k = np.nonzero(self.neighbors == -1)
        d = self.ndim
        keep = (np.arange(d).reshape(1, -1) + k.reshape(-1, 1) + 1) % (d + 1)
        return self.simplices[s.reshape(-1, 1), keep]

    @property
    def vertex_to_simplex(self):
        if 'v2s' not in self._cache:
            v = np.full(self.npoints, -1, dtype=_I)
            v[self.simplices.reshape(-1)] = np.repeat(np.arange(self.nsimplex), self.ndim + 1)
            self._cache['v2s'] = v
        return self._cache['v2s']

    @property
    def vertex_neighbor_vertices(self):
        """(indptr, indices): neighbours of vertex k are indices[indptr[k]:indptr[k + 1]]."""
        if 'vnv' not in self._cache:
            n, m, s = self.npoints, self.ndim + 1, self.simplices
            keys = np.unique(np.concatenate([s[:, a] * n + s[:, b] for a in range(m) for b in range(m) if a != b]))
            cnt = np.bincount(keys // n, minlength=n)
            self._cache['vnv'] = (np.concatenate([np.zeros(1, dtype=_I), np.cumsum(cnt)]).astype(_I), keys % n)
        return self._cache['vnv']

    @property
    def transform(self):
        """Barycentric transform per simplex: c = T[:d] @ (x - T[d]); shape (nsimplex, d + 1, d)."""
        if 'T' not in self._cache:
            d = self.ndim
            V = self.points[self.simplices.reshape(-1)].reshape(-1, d + 1, d)
            r = V[:, d]
            A = (V[:, :d] - r.reshape(-1, 1, d)).transpose(0, 2, 1)
            self._cache['T'] = np.concatenate([_inv(A), r.reshape(-1, 1, d)], axis=1)
        return self._cache['T']

    def _bary(self, s, x):
        T, d = self.transform[s], self.ndim
        c = (T[:, :d] * (x - T[:, d]).reshape(-1, 1, d)).sum(axis=2)
        return np.concatenate([c, 1.0 - c.sum(axis=1, keepdims=True)], axis=1)

    def find_simplex(self, xi, bruteforce=False, tol=None):
        """Index of the simplex containing each point, -1 outside."""
        x = _f64(xi)
        lead, d = tuple(x.shape[:-1]), self.ndim
        if x.shape[-1] != d:
            raise ValueError('wrong dimensionality in xi')
        X = x.reshape(-1, d)
        tol = 100 * 2.220446049250313e-16 if tol is None else tol
        used = np.nonzero(self.vertex_to_simplex >= 0)[0]
        if 'tree' not in self._cache:
            self._cache['tree'] = KDTree(self.points[used])
        cur = self.vertex_to_simplex[used[self._cache['tree'].query(X)[1]]]
        res = np.full(X.shape[0], -1, dtype=_I)
        act = np.arange(X.shape[0])
        for _ in range(64 + 4 * int(self.nsimplex ** (1.0 / d))):   # walk toward the point, all queries at once
            if not act.size:
                break
            c = self._bary(cur, X[act])
            k = np.argmin(c, axis=1)
            m = np.take_along_axis(c, k.reshape(-1, 1), axis=1).reshape(-1)
            inside = m >= -tol
            res[act[inside]] = cur[inside]
            nxt = self.neighbors[cur, k]
            go = (~inside) & (nxt >= 0)
            act, cur = act[go], nxt[go]
        for a in act.tolist():                          # walks that cycled: test every simplex
            c = self._bary(np.arange(self.nsimplex), X[a].reshape(1, -1)).min(axis=1)
            j = int(np.argmax(c))
            res[a] = j if float(c[j]) >= -tol else -1
        return res.reshape(lead) if lead else int(res[0])


def _inv(A):
    d = A.shape[-1]
    if d == 2:
        a, b, c, e = A[:, 0, 0], A[:, 0, 1], A[:, 1, 0], A[:, 1, 1]
        det = a * e - b * c
        return np.stack([e / det, -b / det, -c / det, a / det], axis=1).reshape(-1, 2, 2)
    if d == 3:
        c0, c1, c2 = A[:, :, 0], A[:, :, 1], A[:, :, 2]
        r0, r1, r2 = np.cross(c1, c2), np.cross(c2, c0), np.cross(c0, c1)
        return np.stack([r0, r1, r2], axis=1) / (c0 * r0).sum(axis=1).reshape(-1, 1, 1)
    return np.linalg.inv(A)


def tsearch(tri, xi):
    return tri.find_simplex(xi)


# ── Voronoi ───────────────────────────────────────────────────────────────────

def _cycle(edges):
    """Order the undirected edges of one cycle (or path) into a vertex list."""
    adj = {}
    for a, b in edges:
        adj.setdefault(a, []).append(b); adj.setdefault(b, []).append(a)
    start = next((v for v, n in adj.items() if len(n) == 1), edges[0][0])
    out, prev, cur = [start], None, start
    while True:
        n = [v for v in adj[cur] if v != prev]
        if not n or n[0] == start or len(out) > len(adj):
            return out
        prev, cur = cur, n[0]
        out.append(cur)


class Voronoi:
    """Voronoi diagram: vertices, ridge_points, ridge_vertices (-1 at infinity), regions, point_region."""

    def __init__(self, points, furthest_site=False, incremental=False, qhull_options=None):
        self._init(_points(points))

    def add_points(self, points, restart=False):
        self._init(np.concatenate([self.points, _f64(points)]))

    def close(self):
        pass

    def _init(self, P):
        self.points, (self.npoints, self.ndim) = P, P.shape
        self.furthest_site = False
        d = self.ndim
        if d > 3:
            raise NotImplementedError('Voronoi diagrams are supported in 2 and 3 dimensions')
        tri = Delaunay(P)
        s, nb = tri.simplices, tri.neighbors
        V = P[s.reshape(-1)].reshape(-1, d + 1, d)
        E = V[:, 1:] - V[:, :1]
        C = (_inv(E) * (0.5 * (E * E).sum(axis=2)).reshape(-1, 1, d)).sum(axis=2)
        R = np.sqrt((C * C).sum(axis=1))
        C = C + V[:, 0]
        # cospherical neighbours share one Voronoi vertex
        a, k = np.nonzero(nb > np.arange(s.shape[0]).reshape(-1, 1))
        b = nb[a, k]
        same = np.sqrt(((C[a] - C[b]) ** 2).sum(axis=1)) <= 1e-10 * np.maximum(R[a], R[b])
        merged = bool(same.any())
        if d == 2 and not merged:
            return self._fast2(P, tri, C)
        root = list(range(s.shape[0]))

        def find(i):
            while root[i] != i:
                root[i] = root[root[i]]; i = root[i]
            return i
        for i, j in zip(a[same].tolist(), b[same].tolist()):
            i, j = find(i), find(j)
            if i != j:
                root[max(i, j)] = min(i, j)
        num, vid, keep = {}, [], []
        for i in range(len(root)):
            r = find(i)
            if r not in num:
                num[r] = len(keep); keep.append(r)
            vid.append(num[r])
        self.vertices = C[np.array(keep, dtype=_I)]

        sl, nl = s.tolist(), nb.tolist()
        ridges = {}                                     # (p, q) -> edges of the dual cell
        if d == 2:
            for t, (tv, tn) in enumerate(zip(sl, nl)):
                for e in range(3):
                    u = tn[e]
                    if u < t:
                        p, q = tv[e - 2], tv[e - 1]
                        x = vid[u] if u >= 0 else -1
                        if x != vid[t]:
                            ridges[(p, q)] = [x, vid[t]]
        else:
            loops = {}
            for t, (tv, tn) in enumerate(zip(sl, nl)):
                for i in range(4):
                    for j in range(i + 1, 4):
                        key = (tv[i], tv[j]) if tv[i] < tv[j] else (tv[j], tv[i])
                        L = loops.setdefault(key, [])
                        for e in range(4):
                            if e != i and e != j and tn[e] < t:
                                x = vid[tn[e]] if tn[e] >= 0 else -1
                                if x != vid[t]:
                                    L.append((x, vid[t]))
            for key, L in loops.items():
                L = list({(min(e), max(e)) for e in L})
                if len(L) >= 3:
                    r = _cycle(L)
                    if -1 in r:
                        c = r.index(-1); r = r[c:] + r[:c]
                    ridges[key] = r
        self.ridge_points = np.array([list(k) for k in ridges], dtype=_I).reshape(-1, 2)
        self.ridge_vertices = list(ridges.values())
        cells = [set() for _ in range(self.npoints)]    # Voronoi vertices around each point
        for t, (tv, tn) in enumerate(zip(sl, nl)):
            for v in tv:
                cells[v].add(vid[t])
            for e, u in enumerate(tn):
                if u < 0:
                    for v in tv[:e] + tv[e + 1:]:
                        cells[v].add(-1)
        around = [[] for _ in range(self.npoints)]
        if d == 2:
            for (p, q), r in ridges.items():
                around[p].append(r); around[q].append(r)
        self.regions, pr = [], []
        for c, e in zip(cells, around):
            if not c:
                pr.append(-1); continue
            pr.append(len(self.regions))
            self.regions.append(_cycle(e) if len(e) > 1 else sorted(c))
        for p, _, q in tri.coplanar.tolist():           # duplicates share the region of the point they coincide with
            pr[p] = pr[q]
        self.point_region = np.array(pr, dtype=_I)

    def _fast2(self, P, tri, C):
        """2-D diagram in general position: one vertex per triangle, regions by sorting triangles around each site."""
        s, nb, m = tri.simplices, tri.neighbors, tri.nsimplex
        self.vertices = C
        t, e = np.nonzero(nb < np.arange(m).reshape(-1, 1))
        self.ridge_points = np.stack([s[t, (e + 1) % 3], s[t, (e + 2) % 3]], axis=1)
        self.ridge_vertices = np.stack([nb[t, e], t], axis=1).tolist()
        site = s.reshape(-1)
        owner = np.repeat(np.arange(m), 3)
        D = P[s].mean(axis=1)[owner] - P[site]
        order = np.lexsort((np.arctan2(D[:, 1], D[:, 0]), site))
        flat, cnt = owner[order].tolist(), np.bincount(site, minlength=self.npoints).tolist()
        h, k = np.nonzero(nb < 0)
        after = dict(zip(s[h, (k + 1) % 3].tolist(), h.tolist()))   # hull site -> its first triangle counter-clockwise
        self.regions, pr, o = [], [], 0
        for v, c in enumerate(cnt):
            if not c:
                pr.append(-1); continue
            r = flat[o:o + c]; o += c
            if v in after:
                j = r.index(after[v])
                r = [-1] + r[j:] + r[:j]
            pr.append(len(self.regions)); self.regions.append(r)
        for p, _, q in tri.coplanar.tolist():
            pr[p] = pr[q]
        self.point_region = np.array(pr, dtype=_I)

    @property
    def ridge_dict(self):
        return dict(zip(map(tuple, self.ridge_points.tolist()), self.ridge_vertices))

    @property
    def min_bound(self): return self.points.min(axis=0)

    @property
    def max_bound(self): return self.points.max(axis=0)


class SphericalVoronoi:
    """Voronoi diagram on a 3-D sphere: vertices, regions (ordered), calculate_areas()."""

    def __init__(self, points, radius=1, center=None, threshold=1e-6):
        P = _f64(points)
        self.points, self.radius = P, float(radius)
        self.center = np.zeros(P.shape[1]) if center is None else _f64(center)
        if P.shape[1] != 3:
            raise NotImplementedError('SphericalVoronoi supports 3-D points')
        X = P - self.center
        if float(np.abs(np.sqrt((X * X).sum(axis=1)) - self.radius).max()) >= threshold * self.radius:
            raise ValueError('Radius inconsistent with generators.')
        if P.shape[0] > 1 and float(KDTree(P).query(P, 2)[0][:, 1].min()) <= threshold * self.radius:
            raise ValueError('Duplicate generators present.')
        hull = ConvexHull(X)
        self._simplices = hull.simplices
        self.vertices = hull.equations[:, :3] * self.radius + self.center
        inc = [[] for _ in range(P.shape[0])]
        for t, (tv, tn) in enumerate(zip(hull.simplices.tolist(), hull.neighbors.tolist())):
            for i in range(3):
                for j in range(3):
                    if i != j and tn[j] < t:
                        inc[tv[i]].append((tn[j], t))
        self.regions = [_cycle(e) if e else [] for e in inc]

    def sort_vertices_of_regions(self):
        """Regions are already ordered around their generator."""

    def calculate_areas(self):
        U, G, out = (self.vertices - self.center) / self.radius, (self.points - self.center) / self.radius, []
        for g, r in zip(G, self.regions):
            a = U[np.array(r, dtype=_I)]
            b = np.roll(a, -1, axis=0)
            num = np.abs((g * np.cross(a, b)).sum(axis=1))
            den = 1 + (a * b).sum(axis=1) + (a * g).sum(axis=1) + (b * g).sum(axis=1)
            out.append(2 * float(np.arctan2(num, den).sum()) * self.radius ** 2)
        return np.array(out)


class HalfspaceIntersection:
    """Intersection of halfspaces A x + b <= 0 ([A; b] rows) around a strictly interior point."""

    def __init__(self, halfspaces, interior_point, incremental=False, qhull_options=None):
        H, x = _f64(halfspaces), _f64(interior_point)
        self.halfspaces, self.interior_point, self.ndim = H, x, H.shape[1] - 1
        dist = (H[:, :-1] * x).sum(axis=1) + H[:, -1]
        if float(dist.max()) >= 0:
            raise QhullError('feasible point is not clearly inside halfspace')
        self.dual_points = -H[:, :-1] / dist.reshape(-1, 1)
        hull = ConvexHull(self.dual_points)
        self.dual_facets, self.dual_equations, self.dual_vertices = hull.simplices.tolist(), hull.equations, hull.vertices
        self.dual_area, self.dual_volume = hull.area, hull.volume
        self.is_bounded = bool((hull.equations[:, -1] < 0).all())
        self.intersections = -hull.equations[:, :-1] / hull.equations[:, -1:] + x


# ── misc ──────────────────────────────────────────────────────────────────────

def procrustes(data1, data2):
    """Similarity-align data2 to data1; returns (standardised data1, aligned data2, disparity)."""
    a, b = _f64(data1, copy=True), _f64(data2, copy=True)
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError('Input matrices must be two-dimensional')
    if tuple(a.shape) != tuple(b.shape):
        raise ValueError('Input matrices must be of same shape')
    if a.size == 0:
        raise ValueError('Input matrices must be >0 rows and >0 cols')
    a, b = a - a.mean(axis=0), b - b.mean(axis=0)
    na, nb = math.sqrt(float((a * a).sum())), math.sqrt(float((b * b).sum()))
    if na == 0 or nb == 0:
        raise ValueError('Input matrices must contain >1 unique points')
    a, b = a / na, b / nb
    u, w, vt = np.linalg.svd(b.T @ a)
    b = (b @ (u @ vt)) * float(w.sum())
    return a, b, float(((a - b) ** 2).sum())


def geometric_slerp(start, end, t, tol=1e-7):
    """Points along the great-circle arc from start to end at fractions t."""
    a, b, t = _f64(start), _f64(end), _f64(t)
    for v in (a, b):
        if abs(float((v * v).sum()) - 1) > 1e-9:
            raise ValueError('start and end must be unit vectors')
    if math.sqrt(float(((a + b) ** 2).sum())) < tol:
        raise ValueError('start and end are antipodes: the path is ambiguous')
    c = float((a * b).sum())
    o = b - a * c
    s = math.sqrt(float((o * o).sum()))
    ang = math.atan2(s, c)
    o = o / s if s > 0 else o
    T = t.reshape(-1, 1) * ang
    r = np.cos(T) * a + np.sin(T) * o
    return r if t.ndim else r[0]


__all__ = ['KDTree', 'cKDTree', 'BallTree', 'ConvexHull', 'Delaunay', 'Voronoi', 'SphericalVoronoi', 'HalfspaceIntersection',
           'QhullError', 'procrustes', 'geometric_slerp', 'distance', 'distance_matrix', 'minkowski_distance',
           'minkowski_distance_p', 'tsearch', 'cdist', 'pdist', 'squareform', 'directed_hausdorff', 'euclidean', 'sqeuclidean',
           'seuclidean', 'cityblock', 'cosine', 'correlation', 'hamming', 'jaccard', 'chebyshev', 'minkowski', 'mahalanobis',
           'braycurtis', 'canberra', 'jensenshannon']
