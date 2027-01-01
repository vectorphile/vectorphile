"""Graphs given as matrices: element (i, j) is the weight of the edge from i to j (scipy.sparse.csgraph's API, native in _vp_spm)

A dense matrix has no edge where it is zero, infinite or not a number. A sparse one has an edge wherever something is stored, even a zero."""
from __future__ import annotations
import math

import vectorphile.numpy as np
from vectorphile._core import _vp_spm as _S
from vectorphile.scipy._base import _in
from vectorphile.sparse._base import _b, _compress, _f64, _i64, _order, _ravel, _spread, csr_array, csr_matrix, issparse, sparray

NONE = -9999


class NegativeCycleError(Exception):
    """The graph has a cycle of negative length, so there is no shortest path"""


def _graph(g, square=True, zero=True):
    """(n, pointer, columns, weights)"""
    g = _in(g)
    if issparse(g): a = g.tocsr()._canon(); p, j, w = a.indptr, a.indices, a.data
    else:
        a = np.asarray(g)
        if a.ndim != 2: raise ValueError('compressed-sparse graph must be 2-D')
        q = a.astype('float64'); at = np.flatnonzero(((q != 0) & np.isfinite(q)).reshape(-1)).astype('int64'); i = at // max(a.shape[1], 1); p, j, w = _compress(i, at - i * a.shape[1], a.reshape(-1)[at], *a.shape)
    if a.ndim != 2: raise ValueError('compressed-sparse graph must be 2-D')
    if square and a.shape[0] != a.shape[1]: raise ValueError('compressed-sparse graph must be shape (N, N)')
    return a.shape[0], p, j, w.astype('float64')
def _both(n, p, j, w):
    """With every edge usable in both directions, at the smaller weight"""
    i = _spread(p); return (n,) + _compress(np.concatenate([i, j]), np.concatenate([j, i]), np.concatenate([w, w]), n, n, np.minimum)
def _dirs(g, directed): t = _graph(g); return t if directed else _both(*t)
def _make(i, j, v, n, m=None): return csr_matrix((v, (i, j)), shape=(n, m or n))


# ---------------------------------------------------------------- dense and sparse
class _Masked:
    """A dense matrix (data) and where it has no edge (mask)"""
    def __init__(self, data, mask): self.data, self.mask, self.shape = data, mask, tuple(data.shape)
    def filled(self, value=0.0): return np.where(self.mask, float(value), self.data)
    def __repr__(self): return f'masked graph(data={self.data!r}, mask={self.mask!r})'
def csgraph_from_dense(graph, null_value=0, nan_null=True, infinity_null=True):
    """A sparse graph from a dense matrix; null_value stands for no edge"""
    return csgraph_from_masked(csgraph_masked_from_dense(graph, null_value, nan_null, infinity_null))
def csgraph_masked_from_dense(graph, null_value=0, nan_null=True, infinity_null=True):
    """A masked array with the missing edges masked"""
    g = np.asarray(_in(graph)).astype('float64')
    if g.ndim != 2 or g.shape[0] != g.shape[1]: raise ValueError('compressed-sparse graph must be shape (N, N)')
    if null_value is not None and null_value != null_value: nan_null, null_value = True, None
    elif null_value is not None and math.isinf(null_value): infinity_null, null_value = True, None
    m = np.zeros(g.shape, dtype=bool) if null_value is None else g == null_value
    if infinity_null: m = m | np.isinf(g)
    if nan_null: m = m | np.isnan(g)
    return _Masked(g, m)
def csgraph_from_masked(graph):
    """A sparse graph from a masked array"""
    g, m = np.asarray(graph.data).astype('float64'), np.asarray(graph.mask)
    if g.ndim != 2 or g.shape[0] != g.shape[1]: raise ValueError('compressed-sparse graph must be shape (N, N)')
    m = np.zeros(g.shape, dtype=bool) if m.ndim == 0 else m.astype(bool); at = np.flatnonzero(~m.reshape(-1)).astype('int64'); n = g.shape[0]; return _make(at // n, at % n, g.reshape(-1)[at], n)
def csgraph_to_dense(csgraph, null_value=0):
    """A dense matrix, with null_value where there is no edge; of parallel edges the lightest counts"""
    c = _in(csgraph).tocsr(); n = c.shape[0]; p, j, v = _compress(_spread(c.indptr), c.indices, c.data.astype('float64'), n, c.shape[1], np.minimum); r = np.full(c.shape, float(null_value)); r[_spread(p), j] = v; return r
def csgraph_to_masked(csgraph): return csgraph_masked_from_dense(csgraph_to_dense(csgraph, np.inf), np.inf)


# ---------------------------------------------------------------- shortest paths
def _sources(indices, n):
    if indices is None: return np.arange(n), None
    a = np.asarray(indices)
    if a.dtype.kind not in 'iu': a = a.astype('int64')
    s = tuple(a.shape); a = np.atleast_1d(a).reshape(-1).astype('int64'); a = np.where(a < 0, a + n, a).astype('int64')
    if a.size and (int(a.min()) < 0 or int(a.max()) >= n): raise ValueError('indices out of range 0...N')
    return a, s
def _ready(graph, directed, unweighted): n, p, j, w = _dirs(graph, directed); return n, p, j, np.ones(w.size) if unweighted else w
def _give(d, q, s, n, pred): d, q = _f64(d), _i64(q).astype('int32'); shape = (-1, n) if s is None else s + (n,); shape = (n, n) if s is None else shape; return (d.reshape(shape), q.reshape(shape)) if pred else d.reshape(shape)


def dijkstra(csgraph, directed=True, indices=None, return_predecessors=False, unweighted=False, limit=np.inf, min_only=False):
    """Shortest paths from the given vertices (all by default); weights must not be negative. With min_only, from the nearest of them"""
    import warnings
    n, p, j, w = _ready(csgraph, directed, unweighted)
    if limit < 0: raise ValueError('limit must be >= 0')
    if w.size and float(w.min()) < 0: warnings.warn('Graph has negative weights: dijkstra will give inaccurate results if the graph contains negative cycles. Consider johnson or bellman_ford.', UserWarning, 2)
    src, s = _sources(indices, n); d, q, f = _S.dijkstra(n, _b(p), _b(j), _b(w, 'float64'), _b(src), float(limit), int(min_only))
    if min_only: r = _f64(d), _i64(q).astype('int32'), _i64(f).astype('int32'); return r if return_predecessors else r[0]
    return _give(d, q, s, n, return_predecessors)
def bellman_ford(csgraph, directed=True, indices=None, return_predecessors=False, unweighted=False):
    """Shortest paths where weights may be negative"""
    n, p, j, w = _ready(csgraph, directed, unweighted); src, s = _sources(indices, n); r = _S.bellman(n, _b(p), _b(j), _b(w, 'float64'), _b(src))
    if r is None: raise NegativeCycleError('Negative cycle detected')
    return _give(*r, s, n, return_predecessors)
def johnson(csgraph, directed=True, indices=None, return_predecessors=False, unweighted=False):
    """Shortest paths between all pairs where weights may be negative: Dijkstra's method on shifted weights"""
    n, p, j, w = _ready(csgraph, directed, unweighted); src, s = _sources(indices, n); i = _spread(p); r = _S.bellman(n, _b(p), _b(j), _b(w, 'float64'), _b(np.asarray([-1])))
    if r is None: raise NegativeCycleError('Negative cycle detected')
    h = _f64(r[0]); d, q, _ = _S.dijkstra(n, _b(p), _b(j), _b(np.maximum(w + h[i] - h[j], 0.0), 'float64'), _b(src), math.inf, 0); d = _f64(d).reshape(-1, n) - h[src][:, None] + h[None, :]; return _give(_b(d, 'float64'), q, s, n, return_predecessors)
def floyd_warshall(csgraph, directed=True, return_predecessors=False, unweighted=False, overwrite=False):
    """Shortest paths between all pairs in time n cubed, best for dense graphs"""
    n, p, j, w = _ready(csgraph, directed, unweighted); D = np.full((n, n), np.inf); D[_spread(p), j] = w; r = _S.floyd(n, _b(D, 'float64'))
    if r is None: raise NegativeCycleError('Negative cycle in nodes')
    return _give(*r, None, n, return_predecessors)
def shortest_path(csgraph, method='auto', directed=True, return_predecessors=False, unweighted=False, overwrite=False, indices=None):
    """Shortest paths by 'FW', 'D', 'BF' or 'J'; 'auto' picks one"""
    if method not in ('auto', 'FW', 'D', 'BF', 'J'): raise ValueError(f"unrecognized method '{method}'")
    if method == 'auto':
        n, p, j, w = _graph(csgraph); neg = bool(w.size and not unweighted and float(w.min()) < 0); method = 'J' if neg else 'D' if indices is not None or w.size < n * n / 4 else 'FW'
    if method == 'FW':
        if indices is not None: raise ValueError("Cannot specify indices with method == 'FW'.")
        return floyd_warshall(csgraph, directed, return_predecessors, unweighted)
    return {'D': dijkstra, 'BF': bellman_ford, 'J': johnson}[method](csgraph, directed, indices, return_predecessors, unweighted)
def yen(csgraph, source, sink, K, *, directed=True, return_predecessors=False, unweighted=False):
    """The K shortest paths without loops from source to sink"""
    n, p, j, w = _ready(csgraph, directed, unweighted)
    if K <= 0: raise ValueError('K must be positive')
    if source == sink: raise ValueError('source and sink must be different')
    if w.size and float(w.min()) < 0: raise ValueError('yen needs weights that are not negative')
    P, J = p.tolist(), j.tolist(); W = w.tolist(); edge = {(i, J[e]): e for i in range(n) for e in range(P[i], P[i + 1])}
    def best(src, cost):
        d, q, _ = _S.dijkstra(n, _b(p), _b(j), _b(cost, 'float64'), _b(np.asarray([src])), 1.7e308, 0); d, q = _f64(d), _i64(q).tolist()
        if not math.isfinite(d[sink]): return None
        path = [sink]
        while path[-1] != src: path.append(q[path[-1]])
        return path[::-1]
    first = best(source, w); found, wait, seen = [], [], set(); size = lambda path: sum(W[edge[e]] for e in zip(path, path[1:]))
    if first: found.append((size(first), first)); seen.add(tuple(first))
    while found and len(found) < K:
        path = found[-1][1]
        for s in range(len(path) - 1):
            head = path[:s + 1]; cost = w + 0.0
            for _, q in found:
                if q[:s + 1] == head and len(q) > s + 1: cost[edge[q[s], q[s + 1]]] = np.inf
            for v in head[:-1]: cost[P[v]:P[v + 1]] = np.inf                              # the start of the path may not be entered again
            gone = np.zeros(n, dtype=bool)
            if s: gone[np.asarray(head[:-1])] = True; cost[gone[j]] = np.inf
            t = best(path[s], cost)
            if t and tuple(head[:-1] + t) not in seen: c = head[:-1] + t; seen.add(tuple(c)); wait.append((size(c), c))
        if not wait: break
        wait.sort(); found.append(wait.pop(0))
    d = np.asarray([c for c, _ in found], dtype='float64')
    if not return_predecessors: return d
    q = np.full((len(found), n), NONE, dtype='int32')
    for r, (_, path) in enumerate(found):
        for a, b in zip(path, path[1:]): q[r, b] = a
    return d, q
def construct_dist_matrix(graph, predecessors, directed=True, null_value=np.inf):
    """The lengths of the paths described by a predecessor matrix"""
    n, p, j, w = _dirs(graph, directed); q = np.asarray(predecessors).tolist(); D = np.full((n, n), np.inf); D[_spread(p), j] = w; D = D.tolist(); out = [[null_value] * n for _ in range(n)]
    for i in range(n):
        known = {i: 0.0}; out[i][i] = 0.0
        for t in range(n):
            path = []; v = t
            while v not in known and q[i][v] != NONE: path.append(v); v = q[i][v]
            if v in known:
                for u in reversed(path): known[u] = known[v] + D[v][u]; v = u; out[i][u] = known[u]
    return np.asarray(out, dtype='float64')
def reconstruct_path(csgraph, predecessors, directed=True):
    """The tree of a list of predecessors, as a graph"""
    n, p, j, w = _dirs(csgraph, directed); q = np.asarray(predecessors).astype('int64'); k = np.flatnonzero(q >= 0).astype('int64'); src = q[k]; key = _spread(p) * n + j; at = np.searchsorted(key, src * n + k); return _make(src, k, w[at], n)


# ---------------------------------------------------------------- structure
def connected_components(csgraph, directed=True, connection='weak', return_labels=True):
    """The number of components and the component of every vertex; connection='strong' needs paths in both directions"""
    if connection.lower() not in ('weak', 'strong'): raise ValueError("connection must be 'weak' or 'strong'")
    n, p, j, w = _graph(csgraph); k, l = _S.components(n, _b(p), _b(j), int(directed and connection.lower() == 'strong')); return (k, _i64(l).astype('int32')) if return_labels else k
def _walk(g, start, directed, dfs, pred):
    n, p, j, w = _dirs(g, directed); start = int(start)
    if not 0 <= start < n: raise ValueError('i_start is out of range')
    o, q = _S.traverse(n, _b(p), _b(j), start, dfs); o, q = _i64(o).astype('int32'), _i64(q).astype('int32'); return (o, q) if pred else o
def breadth_first_order(csgraph, i_start, directed=True, return_predecessors=True):
    """The vertices reached from i_start, near ones first"""
    return _walk(csgraph, i_start, directed, 0, return_predecessors)
def depth_first_order(csgraph, i_start, directed=True, return_predecessors=True):
    """The vertices reached from i_start, following each path to its end"""
    return _walk(csgraph, i_start, directed, 1, return_predecessors)
def breadth_first_tree(csgraph, i_start, directed=True): return reconstruct_path(csgraph, breadth_first_order(csgraph, i_start, directed)[1], directed)
def depth_first_tree(csgraph, i_start, directed=True): return reconstruct_path(csgraph, depth_first_order(csgraph, i_start, directed)[1], directed)
def minimum_spanning_tree(csgraph, overwrite=False):
    """The lightest set of edges that connects everything that is connected"""
    n, p, j, w = _graph(csgraph); i = _spread(p); k = np.flatnonzero(np.frombuffer(_S.kruskal(n, _b(i), _b(j), _b(np.argsort(w, kind='stable'))), dtype='uint8') != 0); return _make(i[k], j[k], w[k], n)
def laplacian(csgraph, normed=False, return_diag=False, use_out_degree=False, *, copy=True, form='array', dtype=None, symmetrized=False):
    """Degrees on the diagonal, minus the weights; optionally scaled to ones on the diagonal"""
    from vectorphile.sparse._build import diags
    from vectorphile.sparse.linalg import LinearOperator
    g = _in(csgraph); sp = issparse(g); g = g if sp else np.asarray(g)
    if g.ndim != 2 or g.shape[0] != g.shape[1]: raise ValueError('csgraph must be a square matrix or array')
    if form not in ('array', 'function', 'lo'): raise ValueError(f'Invalid form: {form!r}')
    if normed and g.dtype.kind in 'iub' or dtype is not None: g = g.astype(dtype or 'float64')
    n = g.shape[0]
    if symmetrized: g = g + (g.T.conj() if g.dtype.kind == 'c' else g.T)
    s = np.asarray(g.sum(axis=1 if use_out_degree else 0)).reshape(-1); own = g.diagonal() if sp else np.diagonal(g) + 0; w = s - own
    if normed: iso = w == 0; d = np.where(iso, 1.0, np.sqrt(np.where(iso, 1.0, w))); one = np.where(iso, 0.0, 1.0)
    if form == 'array':
        fmt = g.format if sp else None
        if sp: c = g.tocoo(); q = np.flatnonzero(c.row != c.col); v = -c.data[q]; v = v / d[c.row[q]] / d[c.col[q]] if normed else v; L = type(c)((v, (c.row[q], c.col[q])), shape=c.shape); e = diags([one if normed else w], [0], shape=(n, n)); L = type(L)(L.tocsr() + e).asformat(fmt if fmt in ('csr', 'csc') else 'coo')
        else: L = -(g + 0); L = L / d[:, None] / d[None, :] if normed else L; i = np.arange(n); L[i, i] = one if normed else w
    else:

        def f(x): x = np.asarray(x); z = (lambda u: u) if x.ndim == 1 else (lambda u: u[:, None]); return (x * z(one) - (g @ (x / z(d)) - z(own) * (x / z(d))) / z(d)) if normed else x * z(w) - (g @ x - z(own) * x)
        L = f if form == 'function' else LinearOperator((n, n), matvec=f, matmat=f, dtype=g.dtype)
    return (L, d if normed else w) if return_diag else L
def reverse_cuthill_mckee(graph, symmetric_mode=False):
    """An order of the vertices that brings the elements close to the diagonal"""
    a = _in(graph).tocsr(); a = a if symmetric_mode else (abs(a) + abs(a).T).tocsr(); a = a._canon(); n = a.shape[0]; i = _spread(a.indptr); d = np.diff(a.indptr) + np.bincount(i[a.indices == i], minlength=n); return _i64(_S.rcm(n, _b(a.indptr), _b(a.indices), _b(d), _b(np.argsort(d, kind='stable'))))[::-1].astype('int32')


# ---------------------------------------------------------------- flows and matchings
class MaximumFlowResult:
    """flow_value, and flow: a sparse matrix with the flow of every edge (negative in the opposite direction)"""
    def __init__(self, flow_value, flow): self.flow_value, self.flow = flow_value, flow
    def __repr__(self): return f'MaximumFlowResult with value of {self.flow_value}'
def maximum_flow(csgraph, source, sink, *, method='dinic'):
    """The largest flow from source to sink through edges with integer capacities"""
    if not issparse(csgraph) or csgraph.format != 'csr': raise TypeError('graph must be in CSR format')
    if csgraph.dtype.kind not in 'iu': raise ValueError('graph capacities must be integers')
    if method not in ('edmonds_karp', 'dinic'): raise ValueError(f'{method} method is not supported yet.')
    n = csgraph.shape[0]
    if csgraph.shape[1] != n: raise ValueError('graph must be specified as a square matrix.')
    if source < 0 or source >= n: raise ValueError(f'source value ({source}) must be between 0 and {n - 1}')
    if sink < 0 or sink >= n: raise ValueError(f'sink value ({sink}) must be between 0 and {n - 1}')
    if source == sink: raise ValueError('source and sink vertices must differ')
    a = csgraph._canon(); i, c = _spread(a.indptr), a.data.astype('int64'); p, j, c = _compress(np.concatenate([i, a.indices]), np.concatenate([a.indices, i]), np.concatenate([c, np.zeros(c.size, dtype='int64')]), n, n); i = _spread(p); _, rev, _ = _order(j, i, n, n); v, f = _S.maxflow(n, _b(p), _b(j), _b(c), _b(rev), int(source), int(sink)); return MaximumFlowResult(v, csr_matrix((_i64(f).astype('int32'), j, p), shape=(n, n)))
def _pairs(g): a = _in(g).tocsr()._canon(); return a, _i64(_S.matching(a.shape[0], a.shape[1], _b(a.indptr), _b(a.indices)))
def maximum_bipartite_matching(graph, perm_type='row'):
    """The largest set of elements no two of which share a row or column: for every column its row (perm_type='row') or for every row its column; -1 without a partner"""
    if not issparse(graph): raise TypeError('graph must be sparse')
    if perm_type not in ('row', 'column'): raise ValueError('perm_type must be `row` or `column`')
    a, r = _pairs(graph)
    if perm_type == 'column': return r.astype('int32')
    c = np.full(a.shape[1], -1, dtype='int64'); k = np.flatnonzero(r >= 0); c[r[k]] = k; return c.astype('int32')
def structural_rank(graph):
    """The largest rank a matrix with these places could have"""
    return int(np.count_nonzero(_pairs(graph)[1] >= 0))
def min_weight_full_bipartite_matching(biadjacency, maximize=False):
    """The cheapest matching that uses every row (or every column, if there are fewer): (rows, columns)"""
    if not issparse(biadjacency): raise TypeError('graph must be sparse')
    a = biadjacency.tocsr()._canon(); flip = a.shape[0] > a.shape[1]; a = a.T.tocsr()._canon() if flip else a; m, n = a.shape
    if a.data.size and bool(np.any(a.data == 0)): raise ValueError('explicit zeros are not allowed in a weighted graph')
    if not m or not n: z = np.zeros(0, dtype='int32'); return z, z
    w = a.data.astype('float64'); r = _S.assign(m, n, _b(a.indptr), _b(a.indices), _b(-w if maximize else w, 'float64'))
    if r is None: raise ValueError('no full matching exists')
    r = _i64(r); i = np.arange(m)
    if flip: q = np.argsort(r); return r[q].astype('int32'), i[q].astype('int32')
    return i.astype('int32'), r.astype('int32')


__all__ = ['connected_components', 'laplacian', 'shortest_path', 'floyd_warshall', 'dijkstra', 'bellman_ford', 'johnson', 'yen', 'breadth_first_order', 'depth_first_order', 'breadth_first_tree', 'depth_first_tree', 'minimum_spanning_tree', 'reverse_cuthill_mckee',
           'maximum_flow', 'maximum_bipartite_matching', 'min_weight_full_bipartite_matching', 'structural_rank', 'construct_dist_matrix', 'reconstruct_path', 'csgraph_masked_from_dense', 'csgraph_from_dense', 'csgraph_from_masked', 'csgraph_to_dense', 'csgraph_to_masked', 'NegativeCycleError']
