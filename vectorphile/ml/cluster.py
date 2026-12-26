"""Clustering on vectorphile's native kernels (_vp_clu, _vp_kern) with scikit-learn's parameters and semantics.

KMeans (k-means++ / random, Lloyd), MiniBatchKMeans, BisectingKMeans, DBSCAN, HDBSCAN, OPTICS (xi / dbscan extraction),
AgglomerativeClustering (ward / complete / average / single, n_clusters or distance_threshold), Birch, AffinityPropagation,
MeanShift (with estimate_bandwidth), SpectralClustering (rbf / nearest-neighbours / kernel affinity; dense or Lanczos
eigensolver; kmeans or cluster_qr labels). GaussianMixture lives in vectorphile.ml.mixture and is re-exported here.
Labels come back as lists of ints; as in scikit-learn, DBSCAN, HDBSCAN, OPTICS, AgglomerativeClustering and
SpectralClustering have no predict.
"""
import array as _array
import heapq
import math
import random as _random
import warnings

from vectorphile.ml import _dense as D
from vectorphile.ml._base import BaseEstimator
from vectorphile.ml.tree import Matrix, _vector

try:
    from vectorphile._core import _vp_clu as _C
    from vectorphile._core import _vp_kern as _K
except ImportError as e:  # pragma: no cover
    raise ImportError("vectorphile's native clustering kernels are missing. Build them with scripts/build_vp_core_win.bat "
                      "(Windows) or scripts/build_vp_core_linux.sh.") from e

_EPS = 2.220446049250313e-16
_TINY = 2.2250738585072014e-308


def _ints(b):
    a = _array.array('i'); a.frombytes(b); return a


def _flat(X):
    M = X if isinstance(X, Matrix) else Matrix(X)
    return M.flat(), M.n, M.p


def _matrix(f, n, p):
    M = Matrix.__new__(Matrix); M.buf, M.n, M.p = f, n, p
    return M


def _rng(random_state):
    if isinstance(random_state, _random.Random):
        return random_state
    if random_state is not None and not isinstance(random_state, int):
        random_state = int(random_state)
    return _random.Random(random_state)


def _seed(rng):
    return rng.getrandbits(63)


def _sw(sample_weight, n):
    if sample_weight is None:
        return None
    w = _array.array('d', [float(v) for v in _vector(sample_weight, n, 'sample_weight')])
    if any(v < 0 for v in w):
        raise ValueError('sample_weight cannot be negative.')
    return w


def _mean_variance(f, n, p):
    """mean over features of the per-feature variance (scikit-learn's tolerance scale)"""
    if n == 0 or p == 0:
        return 0.0
    mu = D.col_means(f, n, p)
    cs = D.d(_K.colsumsq(f, n, p))
    return sum(max(cs[j] / n - mu[j] ** 2, 0.0) for j in range(p)) / p


def _nearest(f, n, p, C, k):
    lab, d2, inertia = _K.assign(f, n, p, C, k, None)
    return _ints(lab), D.d(d2), inertia


def _flat_rows(rows):
    return _array.array('d', [float(v) for r in rows for v in r])


# ======================================================================= k-means family
class _KMeansBase(BaseEstimator):
    def _init_centroids(self, f, n, p, k, init, rng, sw):
        if isinstance(init, str):
            if init == 'k-means++':
                return D.d(_C.kmeanspp(f, n, p, k, sw, _seed(rng), 2 + int(math.log(k))))
            if init == 'random':
                return D.take(f, n, p, rng.sample(range(n), k))
            raise ValueError(f"init must be 'k-means++', 'random', an array or a callable, not {init!r}.")
        C = init(D.rows(f, n, p), k, rng) if callable(init) else init
        C = C.tolist() if hasattr(C, 'tolist') else C
        out = _flat_rows(C)
        if len(out) != k * p:
            raise ValueError(f'init has a shape incompatible with n_clusters={k} and {p} features.')
        return out

    def _check_fitted(self):
        if not hasattr(self, 'cluster_centers_'):
            raise RuntimeError(f'{type(self).__name__} is not fitted yet; call fit() first.')

    def _test(self, X):
        self._check_fitted()
        f, n, p = _flat(X)
        if p != self.n_features_in_:
            raise ValueError(f'X has {p} features, the model was fitted with {self.n_features_in_}.')
        return f, n, p

    def _centers_flat(self):
        return _flat_rows(self.cluster_centers_)

    def predict(self, X, sample_weight=None):
        f, n, p = self._test(X)
        return list(_nearest(f, n, p, self._centers_flat(), len(self.cluster_centers_))[0])

    def fit_predict(self, X, y=None, sample_weight=None):
        return list(self.fit(X, sample_weight=sample_weight).labels_)

    def transform(self, X):
        f, n, p = self._test(X)
        k = len(self.cluster_centers_)
        d2 = D.d(_K.sqdist(f, n, self._centers_flat(), k, p))
        return [[math.sqrt(max(d2[i * k + c], 0.0)) for c in range(k)] for i in range(n)]

    def fit_transform(self, X, y=None, sample_weight=None):
        return self.fit(X, sample_weight=sample_weight).transform(X)

    def score(self, X, y=None, sample_weight=None):
        f, n, p = self._test(X)
        _, d2, _ = _nearest(f, n, p, self._centers_flat(), len(self.cluster_centers_))
        w = _sw(sample_weight, n)
        return -sum(d2[i] * (w[i] if w else 1.0) for i in range(n))


class KMeans(_KMeansBase):
    def __init__(self, n_clusters=8, *, init='k-means++', n_init='auto', max_iter=300, tol=1e-4, verbose=0, random_state=None,
                 copy_x=True, algorithm='lloyd'):
        self.n_clusters = n_clusters
        self.init = init
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.verbose = verbose
        self.random_state = random_state
        self.copy_x = copy_x
        self.algorithm = algorithm

    def _runs(self):
        explicit = not isinstance(self.init, str) and not callable(self.init)
        if self.n_init == 'auto':
            return 1 if (explicit or self.init == 'k-means++') else 10
        if explicit and int(self.n_init) != 1:
            warnings.warn('Explicit initial center position passed: performing only one init.', RuntimeWarning, stacklevel=3)
            return 1
        return int(self.n_init)

    def fit(self, X, y=None, sample_weight=None):
        f, n, p = _flat(X)
        k = int(self.n_clusters)
        if k < 1 or k > n:
            raise ValueError(f'n_samples={n} should be >= n_clusters={k}.')
        sw = _sw(sample_weight, n)
        rng = _rng(self.random_state)
        tol = _mean_variance(f, n, p) * float(self.tol)
        mu = D.col_means(f, n, p)
        Xc = D.center(f, n, p, mu)                      # centred for precision, as scikit-learn does
        explicit = not isinstance(self.init, str) and not callable(self.init)
        best = None
        for _ in range(self._runs()):
            if explicit:
                C0 = D.center(self._init_centroids(f, n, p, k, self.init, rng, sw), k, p, mu)
            else:
                C0 = self._init_centroids(Xc, n, p, k, self.init, rng, sw)
            C, lab, inertia, it = _C.lloyd(Xc, n, p, C0, k, sw, int(self.max_iter), tol)
            if best is None or inertia < best[2]:
                best = (C, lab, inertia, it)
        C, lab, inertia, it = best
        C = D.d(C)
        self.cluster_centers_ = [[C[c * p + j] + mu[j] for j in range(p)] for c in range(k)]
        self.labels_ = list(_ints(lab))
        self.inertia_ = inertia
        self.n_iter_ = it
        self.n_features_in_ = p
        found = len(set(self.labels_))
        if found < k:
            warnings.warn(f'Number of distinct clusters ({found}) found smaller than n_clusters ({k}). '
                          'Possibly due to duplicate points in X.', RuntimeWarning, stacklevel=2)
        return self


class MiniBatchKMeans(_KMeansBase):
    def __init__(self, n_clusters=8, *, init='k-means++', max_iter=100, batch_size=1024, verbose=0, compute_labels=True,
                 random_state=None, tol=0.0, max_no_improvement=10, init_size=None, n_init='auto', reassignment_ratio=0.01):
        self.n_clusters = n_clusters
        self.init = init
        self.max_iter = max_iter
        self.batch_size = batch_size
        self.verbose = verbose
        self.compute_labels = compute_labels
        self.random_state = random_state
        self.tol = tol
        self.max_no_improvement = max_no_improvement
        self.init_size = init_size
        self.n_init = n_init
        self.reassignment_ratio = reassignment_ratio

    def _init_best(self, f, n, p, k, rng, sw):
        batch = min(int(self.batch_size), n)
        init_size = self.init_size if self.init_size is not None else 3 * batch
        if init_size < k:
            init_size = 3 * k
        init_size = min(int(init_size), n)
        explicit = not isinstance(self.init, str) and not callable(self.init)
        runs = 1 if explicit else ((1 if self.init == 'k-means++' else 3) if self.n_init == 'auto' else int(self.n_init))
        vidx = rng.sample(range(n), init_size)
        Xv = D.take(f, n, p, vidx)
        wv = None if sw is None else _array.array('d', [sw[i] for i in vidx])
        best = None
        for _ in range(runs):
            C0 = self._init_centroids(Xv, init_size, p, k, self.init, rng, wv)
            _, d2, _ = _nearest(Xv, init_size, p, C0, k)
            inert = sum(d2[i] * (wv[i] if wv else 1.0) for i in range(init_size))
            if best is None or inert < best[1]:
                best = (C0, inert)
        return best[0], batch

    def fit(self, X, y=None, sample_weight=None):
        f, n, p = _flat(X)
        k = int(self.n_clusters)
        if k < 1 or k > n:
            raise ValueError(f'n_samples={n} should be >= n_clusters={k}.')
        sw = _sw(sample_weight, n)
        rng = _rng(self.random_state)
        C0, batch = self._init_best(f, n, p, k, rng, sw)
        tol = _mean_variance(f, n, p) * float(self.tol) if self.tol else 0.0
        steps = (int(self.max_iter) * n) // batch
        mni = int(self.max_no_improvement) if self.max_no_improvement is not None else 0
        C, nsteps = _C.minibatch(f, n, p, C0, k, sw, batch, steps, _seed(rng), float(self.reassignment_ratio), mni, tol)
        C = D.d(C)
        self.cluster_centers_ = D.rows(C, k, p)
        self.n_steps_ = nsteps
        self.n_iter_ = int(math.ceil(nsteps * batch / n))
        self.n_features_in_ = p
        if self.compute_labels:
            lab, d2, _ = _nearest(f, n, p, C, k)
            self.labels_ = list(lab)
            self.inertia_ = sum(d2[i] * (sw[i] if sw else 1.0) for i in range(n))
        return self

    def partial_fit(self, X, y=None, sample_weight=None):
        f, n, p = _flat(X)
        k = int(self.n_clusters)
        sw = _sw(sample_weight, n)
        if not hasattr(self, 'cluster_centers_'):
            self._prng = _rng(self.random_state)
            C = _array.array('d', self._init_centroids(f, n, p, k, self.init, self._prng, sw))
            self._counts = [0.0] * k
            self.n_features_in_ = p
            self.n_steps_ = 0
        else:
            if p != self.n_features_in_:
                raise ValueError(f'X has {p} features, the model was fitted with {self.n_features_in_}.')
            C = self._centers_flat()
        lab, _, _ = _nearest(f, n, p, C, k)
        sums = [[0.0] * p for _ in range(k)]; wsum = [0.0] * k
        for i in range(n):
            c = lab[i]; wi = sw[i] if sw else 1.0
            wsum[c] += wi
            row = sums[c]
            for j in range(p):
                row[j] += wi * f[i * p + j]
        for c in range(k):
            if wsum[c] == 0:
                continue
            tot = self._counts[c] + wsum[c]
            for j in range(p):
                C[c * p + j] = (C[c * p + j] * self._counts[c] + sums[c][j]) / tot
            self._counts[c] = tot
        self.cluster_centers_ = D.rows(C, k, p)
        self.n_steps_ += 1
        if self.compute_labels:
            lab, d2, _ = _nearest(f, n, p, C, k)
            self.labels_ = list(lab)
            self.inertia_ = sum(d2[i] * (sw[i] if sw else 1.0) for i in range(n))
        return self


class _BisectNode:
    __slots__ = ('center', 'indices', 'score', 'left', 'right', 'label')

    def __init__(self, center, indices, score):
        self.center, self.indices, self.score = center, indices, score
        self.left = self.right = None
        self.label = None

    def leaves(self):
        if self.left is None:
            yield self
        else:
            yield from self.left.leaves()
            yield from self.right.leaves()


class BisectingKMeans(_KMeansBase):
    def __init__(self, n_clusters=8, *, init='random', n_init=1, random_state=None, max_iter=300, verbose=0, tol=1e-4, copy_x=True,
                 algorithm='lloyd', bisecting_strategy='biggest_inertia'):
        self.n_clusters = n_clusters
        self.init = init
        self.n_init = n_init
        self.random_state = random_state
        self.max_iter = max_iter
        self.verbose = verbose
        self.tol = tol
        self.copy_x = copy_x
        self.algorithm = algorithm
        self.bisecting_strategy = bisecting_strategy

    def fit(self, X, y=None, sample_weight=None):
        if self.bisecting_strategy not in ('biggest_inertia', 'largest_cluster'):
            raise ValueError("bisecting_strategy must be 'biggest_inertia' or 'largest_cluster'.")
        f, n, p = _flat(X)
        k = int(self.n_clusters)
        if k < 1 or k > n:
            raise ValueError(f'n_samples={n} should be >= n_clusters={k}.')
        sw = _sw(sample_weight, n)
        rng = _rng(self.random_state)
        mu = D.col_means(f, n, p)
        Xc = D.center(f, n, p, mu)
        tol = _mean_variance(f, n, p) * float(self.tol)
        root = _BisectNode(list(D.col_means(Xc, n, p, sw)), list(range(n)), 0.0)
        for _ in range(k - 1):
            node = max(root.leaves(), key=lambda l: l.score)        # the first of equal scores, as scikit-learn
            idx = node.indices; m = len(idx)
            Xs = D.take(Xc, n, p, idx)
            ws = None if sw is None else _array.array('d', [sw[i] for i in idx])
            best = None
            for _r in range(int(self.n_init)):
                C0 = self._init_centroids(Xs, m, p, 2, self.init, rng, ws)
                C, lab, inertia, _it = _C.lloyd(Xs, m, p, C0, 2, ws, int(self.max_iter), tol)
                if best is None or inertia < best[2] * (1 - 1e-6):
                    best = (D.d(C), _ints(lab), inertia)
            C, lab, _ = best
            _, d2, _ = _nearest(Xs, m, p, C, 2)
            if self.bisecting_strategy == 'biggest_inertia':
                scores = [0.0, 0.0]
                for t in range(m):
                    scores[lab[t]] += d2[t] * (ws[t] if ws else 1.0)
            else:
                scores = [float(sum(1 for t in range(m) if lab[t] == c)) for c in (0, 1)]
            node.left = _BisectNode(list(C[:p]), [idx[t] for t in range(m) if lab[t] == 0], scores[0])
            node.right = _BisectNode(list(C[p:]), [idx[t] for t in range(m) if lab[t] == 1], scores[1])
            node.indices = None
        labels = [-1] * n
        centers = []
        for i, leaf in enumerate(root.leaves()):
            for t in leaf.indices:
                labels[t] = i
            centers.append([leaf.center[j] + mu[j] for j in range(p)])
            leaf.label = i
            leaf.indices = None
        self._tree, self._mean = root, list(mu)
        self.labels_ = labels
        self.cluster_centers_ = centers
        _, d2, _ = _nearest(f, n, p, self._centers_flat(), k)
        self.inertia_ = sum(d2[i] * (sw[i] if sw else 1.0) for i in range(n))
        self.n_features_in_ = p
        return self

    def predict(self, X):
        f, n, p = self._test(X)
        out = [0] * n
        mu = self._mean

        def rec(node, rows):
            if node.left is None:
                for r in rows:
                    out[r] = node.label
                return
            C = _array.array('d', [v + m for v, m in zip(node.left.center, mu)] + [v + m for v, m in zip(node.right.center, mu)])
            lab, _, _ = _nearest(D.take(f, n, p, rows), len(rows), p, C, 2)
            left = [r for r, l in zip(rows, lab) if l == 0]
            right = [r for r, l in zip(rows, lab) if l == 1]
            if left:
                rec(node.left, left)
            if right:
                rec(node.right, right)

        if n:
            rec(self._tree, list(range(n)))
        return out


# ======================================================================= density based
def _metric(metric, p=None):
    from vectorphile.ml.neighbors import _metric_code
    return _metric_code(metric, p)


def _radius_lists(f, n, p, eps, metric, mink_p):
    code, mp = _metric(metric, mink_p)
    cnt, idx, _dist = _K.radius(f, n, f, n, p, float(eps), code, mp, 0)
    cnt, idx = _ints(cnt), _ints(idx)
    out, pos = [], 0
    for c in cnt:
        out.append(idx[pos:pos + c]); pos += c
    return out


class DBSCAN(BaseEstimator):
    def __init__(self, eps=0.5, *, min_samples=5, metric='euclidean', metric_params=None, algorithm='auto', leaf_size=30, p=None,
                 n_jobs=None):
        self.eps = eps
        self.min_samples = min_samples
        self.metric = metric
        self.metric_params = metric_params
        self.algorithm = algorithm
        self.leaf_size = leaf_size
        self.p = p
        self.n_jobs = n_jobs

    def fit(self, X, y=None, sample_weight=None):
        if self.eps <= 0:
            raise ValueError('eps must be positive.')
        f, n, p = _flat(X)
        nb = _radius_lists(f, n, p, self.eps, self.metric, self.p)
        sw = _sw(sample_weight, n)
        if sw is None:
            core = [len(r) >= self.min_samples for r in nb]
        else:
            core = [sum(sw[j] for j in r) >= self.min_samples for r in nb]
        labels = [-1] * n
        lab = 0
        for i in range(n):                       # scikit-learn's dbscan_inner: depth-first from each unlabelled core point
            if labels[i] != -1 or not core[i]:
                continue
            stack = [i]
            while stack:
                q = stack.pop()
                if labels[q] != -1:
                    continue
                labels[q] = lab
                if core[q]:
                    stack.extend(j for j in nb[q] if labels[j] == -1)
            lab += 1
        self.labels_ = labels
        self.core_sample_indices_ = [i for i in range(n) if core[i]]
        self.components_ = [list(f[i * p:(i + 1) * p]) for i in self.core_sample_indices_]
        self.n_features_in_ = p
        return self

    def fit_predict(self, X, y=None, sample_weight=None):
        return list(self.fit(X, sample_weight=sample_weight).labels_)


def _core_distances(f, n, p, k, metric='euclidean', mink_p=None):
    """distance to the k-th nearest neighbour, the point itself counted first"""
    if k > n:
        raise ValueError(f'min_samples ({k}) must be at most the number of samples ({n}).')
    code, mp = _metric(metric, mink_p)
    d, _ = _K.knn(f, n, f, n, p, int(k), code, mp, 0)
    d = D.d(d)
    return _array.array('d', [d[i * k + k - 1] for i in range(n)])


def _single_linkage(a, b, w, n):
    """MST edges -> single-linkage rows (left, right, distance, size): scikit-learn's _process_mst + make_single_linkage"""
    order = sorted(range(n - 1), key=lambda i: w[i])
    parent = list(range(2 * n - 1)); size = [1] * n + [0] * (n - 1)
    nxt = n

    def find(x):
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root

    out = []
    for i in order:
        ca, cb = find(a[i]), find(b[i])
        s = size[ca] + size[cb]
        out.append((ca, cb, w[i], s))
        parent[ca] = parent[cb] = nxt; size[nxt] = s; nxt += 1
    return out


def _bfs_hierarchy(H, root, n):
    out, q = [], [root]
    while q:
        out.extend(q)
        q = [c for x in q if x >= n for c in (H[x - n][0], H[x - n][1])]
    return out


def _condense(H, min_cluster_size):
    """scikit-learn's _condense_tree: rows (parent, child, lambda, child_size)"""
    n = len(H) + 1
    root = 2 * (n - 1)
    relabel = [0] * (root + 1)
    relabel[root] = n
    nxt = n + 1
    result = []
    ignore = bytearray(root + 1)
    for node in _bfs_hierarchy(H, root, n):
        if ignore[node] or node < n:
            continue
        left, right, dist, _ = H[node - n]
        lam = 1.0 / dist if dist > 0 else math.inf
        lc = H[left - n][3] if left >= n else 1
        rc = H[right - n][3] if right >= n else 1
        if lc >= min_cluster_size and rc >= min_cluster_size:
            relabel[left] = nxt; nxt += 1
            result.append((relabel[node], relabel[left], lam, lc))
            relabel[right] = nxt; nxt += 1
            result.append((relabel[node], relabel[right], lam, rc))
            continue
        if lc < min_cluster_size and rc < min_cluster_size:
            parts = (left, right)
        elif lc < min_cluster_size:
            relabel[right] = relabel[node]; parts = (left,)
        else:
            relabel[left] = relabel[node]; parts = (right,)
        for part in parts:
            for sub in _bfs_hierarchy(H, part, n):
                if sub < n:
                    result.append((relabel[node], sub, lam, 1))
                ignore[sub] = 1
    return result


def _stability(T):
    parents = [r[0] for r in T]
    smallest = min(parents)
    births = {}
    for pa, ch, lam, sz in T:
        births[ch] = lam
    births[smallest] = 0.0
    res = {c: 0.0 for c in range(smallest, max(parents) + 1)}
    for pa, ch, lam, sz in T:
        res[pa] += (lam - births.get(pa, math.nan)) * sz
    return res


def _hdbscan_select(T, method, allow_single, eps, max_size):
    """scikit-learn's _get_clusters + _do_labelling + get_probabilities"""
    stab = _stability(T)
    keys = sorted(stab, reverse=True)
    node_list = keys if allow_single else keys[:-1]
    ct = [r for r in T if r[3] > 1]
    kids = {}
    for r in ct:
        kids.setdefault(r[0], []).append(r[1])
    lam_of = {r[1]: r[2] for r in ct}
    par_of = {r[1]: r[0] for r in ct}
    ct_root = min(r[0] for r in ct) if ct else None
    is_cluster = {c: True for c in node_list}
    n_samples = max(r[1] for r in T if r[3] == 1) + 1
    if max_size is None:
        max_size = n_samples + 1
    sizes = {r[1]: r[3] for r in ct}
    if allow_single:
        sizes[node_list[-1]] = sum(r[3] for r in ct if r[0] == node_list[-1])

    def bfs(node):
        out, q = [], [node]
        while q:
            out.extend(q)
            q = [c for x in q for c in kids.get(x, ())]
        return out

    def up(leaf):
        parent = par_of[leaf]
        if parent == ct_root:
            return parent if allow_single else leaf
        if 1.0 / lam_of[parent] > eps:
            return parent
        return up(parent)

    def eps_search(leaves):
        sel, processed = [], set()
        for leaf in leaves:
            if 1.0 / lam_of[leaf] < eps:
                if leaf not in processed:
                    ec = up(leaf); sel.append(ec)
                    processed.update(s for s in bfs(ec) if s != ec)
            else:
                sel.append(leaf)
        return set(sel)

    if method == 'eom':
        for node in node_list:
            sub = sum(stab[c] for c in kids.get(node, ()))
            if sub > stab[node] or sizes.get(node, 0) > max_size:
                is_cluster[node] = False; stab[node] = sub
            else:
                for s in bfs(node):
                    if s != node:
                        is_cluster[s] = False
        if eps != 0.0 and ct:
            eom = [c for c in is_cluster if is_cluster[c]]
            if len(eom) == 1 and eom[0] == ct_root:
                selected = set(eom) if allow_single else set()
            else:
                selected = eps_search(set(eom))
            for c in is_cluster:
                is_cluster[c] = c in selected
    elif method == 'leaf':
        def leaves_of(x):
            ch = kids.get(x, ())
            return [x] if not ch else [l for c in ch for l in leaves_of(c)]
        leaves = set(leaves_of(ct_root)) if ct else set()
        selected = eps_search(leaves) if eps != 0.0 else leaves
        for c in is_cluster:
            is_cluster[c] = c in selected
    else:
        raise ValueError("cluster_selection_method must be 'eom' or 'leaf'.")
    clusters = {c for c in is_cluster if is_cluster[c]}
    cmap = {c: i for i, c in enumerate(sorted(clusters))}
    root = min(r[0] for r in T)
    parent = list(range(max(r[0] for r in T) + 1))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x

    for pa, ch, lam, sz in T:                    # rows come parent-first, so the parent's root stays the representative
        if ch not in clusters:
            parent[find(ch)] = find(pa)
    lam_point = {r[1]: r[2] for r in T if r[1] < root}
    single_thr = None
    labels = [-1] * root
    for i in range(root):
        c = find(i)
        if c != root:
            labels[i] = cmap[c]
        elif len(clusters) == 1 and allow_single:
            if single_thr is None:
                single_thr = 1.0 / eps if eps != 0.0 else max(r[2] for r in T if r[0] == c)
            if lam_point[i] >= single_thr:
                labels[i] = cmap[c]
    deaths = {}
    for pa, ch, lam, sz in T:
        if pa not in deaths or lam > deaths[pa]:
            deaths[pa] = lam
    inv = {i: c for c, i in cmap.items()}
    probs = [0.0] * root
    for pa, ch, lam, sz in T:
        if ch >= root or labels[ch] == -1:
            continue
        ml = deaths.get(inv[labels[ch]], 0.0)
        if ml == 0.0 or math.isinf(lam):
            probs[ch] = 1.0
        else:
            probs[ch] = min(lam, ml) / ml
    return labels, probs


class HDBSCAN(BaseEstimator):
    def __init__(self, min_cluster_size=5, min_samples=None, cluster_selection_epsilon=0.0, max_cluster_size=None,
                 metric='euclidean', metric_params=None, alpha=1.0, algorithm='auto', leaf_size=40, n_jobs=None,
                 cluster_selection_method='eom', allow_single_cluster=False, store_centers=None, copy=False):
        self.min_cluster_size = min_cluster_size
        self.min_samples = min_samples
        self.cluster_selection_epsilon = cluster_selection_epsilon
        self.max_cluster_size = max_cluster_size
        self.metric = metric
        self.metric_params = metric_params
        self.alpha = alpha
        self.algorithm = algorithm
        self.leaf_size = leaf_size
        self.n_jobs = n_jobs
        self.cluster_selection_method = cluster_selection_method
        self.allow_single_cluster = allow_single_cluster
        self.store_centers = store_centers
        self.copy = copy

    def fit(self, X, y=None):
        if self.metric not in ('euclidean', 'l2'):
            raise NotImplementedError("HDBSCAN supports metric='euclidean'.")
        f, n, p = _flat(X)
        mcs = int(self.min_cluster_size)
        if mcs < 2:
            raise ValueError('min_cluster_size must be at least 2.')
        ms = int(self.min_samples) if self.min_samples is not None else mcs
        if ms > n:
            raise ValueError(f'min_samples ({ms}) must be at most the number of samples ({n}).')
        self.n_features_in_ = p
        if n == 1:
            self.labels_, self.probabilities_ = [-1], [0.0]
            return self
        core = _core_distances(f, n, p, ms)
        a, b, w = _C.mst(f, n, p, core, float(self.alpha))
        H = _single_linkage(_ints(a), _ints(b), D.d(w), n)
        self._single_linkage_tree_ = H
        T = _condense(H, mcs)
        if not T:
            self.labels_, self.probabilities_ = [-1] * n, [0.0] * n
        else:
            self.labels_, self.probabilities_ = _hdbscan_select(T, self.cluster_selection_method, bool(self.allow_single_cluster),
                                                                float(self.cluster_selection_epsilon), self.max_cluster_size)
        if self.store_centers:
            self._centers(f, n, p)
        return self

    def _centers(self, f, n, p):
        if self.store_centers not in ('centroid', 'medoid', 'both'):
            raise ValueError("store_centers must be None, 'centroid', 'medoid' or 'both'.")
        k = max(self.labels_) + 1 if self.labels_ else 0
        self.centroids_, self.medoids_ = [], []
        for c in range(k):
            idx = [i for i in range(n) if self.labels_[i] == c]
            wts = [self.probabilities_[i] for i in idx]
            tw = sum(wts) or 1.0
            if self.store_centers in ('centroid', 'both'):
                self.centroids_.append([sum(wts[t] * f[i * p + j] for t, i in enumerate(idx)) / tw for j in range(p)])
            if self.store_centers in ('medoid', 'both'):
                sub = D.take(f, n, p, idx); m = len(idx)
                d2 = D.d(_K.sqdist(sub, m, sub, m, p))
                best = min(range(m), key=lambda t: sum(math.sqrt(max(d2[t * m + u], 0.0)) * wts[u] for u in range(m)))
                self.medoids_.append(list(sub[best * p:(best + 1) * p]))

    def fit_predict(self, X, y=None):
        return list(self.fit(X).labels_)

    def dbscan_clustering(self, cut_distance, min_cluster_size=5):
        """DBSCAN* labels from the single-linkage tree cut at cut_distance (scikit-learn's labelling_at_cut)"""
        H = self._single_linkage_tree_; n = len(H) + 1
        parent = list(range(2 * n - 1))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]; x = parent[x]
            return x

        for i, (l, r, dist, s) in enumerate(H):
            if dist < cut_distance:
                parent[find(l)] = n + i; parent[find(r)] = n + i
        groups = {}
        for i in range(n):
            groups.setdefault(find(i), []).append(i)
        labels = [-1] * n; lab = 0
        for members in sorted(groups.values(), key=lambda m: m[0]):
            if len(members) >= min_cluster_size:
                for i in members:
                    labels[i] = lab
                lab += 1
        return labels


# ======================================================================= OPTICS
def _extend_region(steep, xward, start, min_samples):
    n = len(steep); non = 0; index = start; end = start
    while index < n:
        if steep[index]:
            non = 0; end = index
        elif not xward[index]:
            non += 1
            if non > min_samples:
                break
        else:
            return end
        index += 1
    return end


def _xi_cluster(R, P, ordering, xi, min_samples, min_cluster_size, correction):
    """scikit-learn's _xi_cluster on the reachability plot R and predecessor plot P"""
    R = list(R) + [math.inf]
    xc = 1 - xi
    n = len(R) - 1
    ratio = []
    for i in range(n):
        a, b = R[i], R[i + 1]
        if math.isinf(a) and math.isinf(b):
            ratio.append(math.nan)
        elif b == 0:
            ratio.append(math.inf if a > 0 else math.nan)
        else:
            ratio.append(a / b)
    up = [r <= xc for r in ratio]; down = [r >= 1 / xc for r in ratio]
    downward = [r > 1 for r in ratio]; upward = [r < 1 for r in ratio]
    sdas, clusters = [], []
    index, mib = 0, 0.0

    def upd(sdas, mib):
        if math.isinf(mib):
            return []
        res = [s for s in sdas if mib <= R[s['start']] * xc]
        for s in res:
            s['mib'] = max(s['mib'], mib)
        return res

    def correct(s, e):
        while s < e:
            if R[s] > R[e]:
                return s, e
            pe = P[e]
            for i in range(s, e):
                if pe == ordering[i]:
                    return s, e
            e -= 1
        return None, None

    for si in [i for i in range(n) if up[i] or down[i]]:
        if si < index:
            continue
        mib = max(mib, max(R[index:si + 1]))
        sdas = upd(sdas, mib)
        if down[si]:
            d_end = _extend_region(down, upward, si, min_samples)
            sdas.append({'start': si, 'end': d_end, 'mib': 0.0})
            index = d_end + 1
            mib = R[index]
            continue
        u_start = si
        u_end = _extend_region(up, downward, si, min_samples)
        index = u_end + 1
        mib = R[index]
        uc = []
        for Dd in sdas:
            cs, ce = Dd['start'], u_end
            if R[ce + 1] * xc < Dd['mib']:
                continue
            dmax = R[Dd['start']]
            if dmax * xc >= R[ce + 1]:
                while R[cs + 1] > R[ce + 1] and cs < Dd['end']:
                    cs += 1
            elif R[ce + 1] * xc >= dmax:
                while R[ce - 1] > dmax and ce > u_start:
                    ce -= 1
            if correction:
                cs, ce = correct(cs, ce)
            if cs is None:
                continue
            if ce - cs + 1 < min_cluster_size or cs > Dd['end'] or ce < u_start:
                continue
            uc.append((cs, ce))
        uc.reverse()
        clusters.extend(uc)
    return clusters


def _optics_dbscan(R, core, ordering, eps):
    """scikit-learn's cluster_optics_dbscan"""
    n = len(core)
    labels = [0] * n; c = -1
    for i in ordering:
        if R[i] > eps:
            if core[i] <= eps:
                c += 1
                labels[i] = c
            else:
                labels[i] = -1
        else:
            labels[i] = c
    return labels


class OPTICS(BaseEstimator):
    def __init__(self, *, min_samples=5, max_eps=math.inf, metric='minkowski', p=2, metric_params=None, cluster_method='xi',
                 eps=None, xi=0.05, predecessor_correction=True, min_cluster_size=None, algorithm='auto', leaf_size=30,
                 memory=None, n_jobs=None):
        self.min_samples = min_samples
        self.max_eps = max_eps
        self.metric = metric
        self.p = p
        self.metric_params = metric_params
        self.cluster_method = cluster_method
        self.eps = eps
        self.xi = xi
        self.predecessor_correction = predecessor_correction
        self.min_cluster_size = min_cluster_size
        self.algorithm = algorithm
        self.leaf_size = leaf_size
        self.memory = memory
        self.n_jobs = n_jobs

    def fit(self, X, y=None):
        if not (self.metric in ('euclidean', 'l2') or (self.metric == 'minkowski' and self.p in (2, None))):
            raise NotImplementedError('OPTICS supports the euclidean metric.')
        if self.cluster_method not in ('xi', 'dbscan'):
            raise ValueError("cluster_method must be 'xi' or 'dbscan'.")
        f, n, p = _flat(X)
        ms = self.min_samples
        if ms <= 1:
            ms = max(2, int(ms * n))
        ms = int(ms)
        core = _core_distances(f, n, p, ms)
        core = _array.array('d', [math.inf if c > self.max_eps else round(c, 15) for c in core])
        o, r, pr = _C.optics(f, n, p, core, float(self.max_eps))
        self.ordering_ = list(_ints(o)); self.reachability_ = list(D.d(r)); self.predecessor_ = list(_ints(pr))
        self.core_distances_ = list(core)
        if self.cluster_method == 'xi':
            mcs = self.min_cluster_size if self.min_cluster_size is not None else ms
            if mcs <= 1:
                mcs = max(2, int(mcs * n))
            Rp = [self.reachability_[i] for i in self.ordering_]
            Pp = [self.predecessor_[i] for i in self.ordering_]
            clusters = _xi_cluster(Rp, Pp, self.ordering_, float(self.xi), ms, int(mcs), self.predecessor_correction)
            lab = [-1] * n; L = 0
            for cs, ce in clusters:
                if all(v == -1 for v in lab[cs:ce + 1]):
                    lab[cs:ce + 1] = [L] * (ce - cs + 1)
                    L += 1
            labels = [0] * n
            for pos, i in enumerate(self.ordering_):
                labels[i] = lab[pos]
            self.labels_ = labels
            self.cluster_hierarchy_ = [list(c) for c in clusters]
        else:
            eps = self.max_eps if self.eps is None else self.eps
            if eps > self.max_eps:
                raise ValueError(f'Specify an epsilon smaller than {self.max_eps}. Got {eps}.')
            self.labels_ = _optics_dbscan(self.reachability_, self.core_distances_, self.ordering_, eps)
        self.n_features_in_ = p
        return self

    def fit_predict(self, X, y=None):
        return list(self.fit(X).labels_)


def cluster_optics_dbscan(*, reachability, core_distances, ordering, eps):
    return _optics_dbscan(list(reachability), list(core_distances), list(ordering), eps)


# ======================================================================= hierarchical
def _hc_cut(n_clusters, children, n):
    """scikit-learn's _hc_cut: undo the last n_clusters - 1 merges, label the subtrees in heap order"""
    if n_clusters > n:
        raise ValueError(f'Cannot extract more clusters than samples: {n_clusters} clusters were given for a tree with {n} leaves.')
    nodes = [-(max(children[-1]) + 1)]
    for _ in range(n_clusters - 1):
        these = children[-nodes[0] - n]
        heapq.heappush(nodes, -these[0])
        heapq.heappushpop(nodes, -these[1])
    labels = [0] * n
    for i, node in enumerate(nodes):
        stack = [-node]
        while stack:
            x = stack.pop()
            if x < n:
                labels[x] = i
            else:
                stack.extend(children[x - n])
    return labels


def _tree(f, n, p, linkage):
    """(children a, b, heights, sizes) of the full merge tree, scipy-style ids"""
    if linkage == 'ward':
        r = _C.ward(f, n, p)
    elif linkage in ('complete', 'average'):
        r = _C.linkage(f, n, p, 0 if linkage == 'complete' else 1)
    elif linkage == 'single':
        r = _C.linkage(f, n, p, 2)
    else:
        raise ValueError(f"linkage must be 'ward', 'complete', 'average' or 'single', not {linkage!r}.")
    a, b, h, s = r
    return _ints(a), _ints(b), D.d(h), _ints(s)


class AgglomerativeClustering(BaseEstimator):
    def __init__(self, n_clusters=2, *, metric='euclidean', memory=None, connectivity=None, compute_full_tree='auto',
                 linkage='ward', distance_threshold=None, compute_distances=False):
        self.n_clusters = n_clusters
        self.metric = metric
        self.memory = memory
        self.connectivity = connectivity
        self.compute_full_tree = compute_full_tree
        self.linkage = linkage
        self.distance_threshold = distance_threshold
        self.compute_distances = compute_distances

    def fit(self, X, y=None):
        if self.connectivity is not None:
            raise NotImplementedError('connectivity constraints are not supported yet.')
        if self.metric not in ('euclidean', 'l2', None):
            raise NotImplementedError("AgglomerativeClustering supports metric='euclidean'.")
        if (self.n_clusters is None) == (self.distance_threshold is None):
            raise ValueError('Exactly one of n_clusters and distance_threshold has to be set, and the other needs to be None.')
        f, n, p = _flat(X)
        if n < 2:
            raise ValueError(f'Found array with {n} sample(s) while a minimum of 2 is required by AgglomerativeClustering.')
        a, b, h, _s = _tree(f, n, p, self.linkage)
        self.children_ = [[a[i], b[i]] for i in range(n - 1)]
        if self.distance_threshold is not None or self.compute_distances:
            self.distances_ = list(h)
        if self.distance_threshold is not None:
            self.n_clusters_ = sum(1 for v in h if v >= self.distance_threshold) + 1
        else:
            self.n_clusters_ = int(self.n_clusters)
        self.labels_ = _hc_cut(self.n_clusters_, self.children_, n)
        self.n_leaves_ = n
        self.n_connected_components_ = 1
        self.n_features_in_ = p
        return self

    def fit_predict(self, X, y=None):
        return list(self.fit(X).labels_)


# ======================================================================= BIRCH
class _CFSub:
    __slots__ = ('n', 'ls', 'ss', 'centroid', 'sq_norm', 'child')

    def __init__(self, x=None, p=0):
        self.child = None
        if x is None:
            self.n, self.ss, self.sq_norm = 0, 0.0, 0.0
            self.ls = _array.array('d', bytes(8 * p)); self.centroid = _array.array('d', bytes(8 * p))
        else:
            self.n = 1; self.ls = _array.array('d', x); self.centroid = self.ls
            self.ss = self.sq_norm = sum(v * v for v in self.ls)

    def update(self, o):
        self.n += o.n
        self.ls = _array.array('d', [a + b for a, b in zip(self.ls, o.ls)])
        self.ss += o.ss
        self.centroid = _array.array('d', [v / self.n for v in self.ls])
        self.sq_norm = sum(v * v for v in self.centroid)

    def merge(self, o, threshold):
        nn = self.n + o.n
        ls = _array.array('d', [a + b for a, b in zip(self.ls, o.ls)])
        ss = self.ss + o.ss
        c = _array.array('d', [v / nn for v in ls])
        sqn = sum(v * v for v in c)
        if ss / nn - sqn <= threshold ** 2:
            self.n, self.ls, self.ss, self.centroid, self.sq_norm = nn, ls, ss, c, sqn
            return True
        return False


class _CFNode:
    __slots__ = ('threshold', 'bf', 'is_leaf', 'p', 'subs', 'cent', 'sqn', 'prev', 'next')

    def __init__(self, threshold, bf, is_leaf, p):
        self.threshold, self.bf, self.is_leaf, self.p = threshold, bf, is_leaf, p
        self.subs = []; self.cent = _array.array('d'); self.sqn = []
        self.prev = self.next = None

    def append(self, sc):
        self.subs.append(sc); self.cent.extend(sc.centroid); self.sqn.append(sc.sq_norm)

    def set_at(self, i, sc):
        p = self.p
        self.subs[i] = sc; self.cent[i * p:(i + 1) * p] = sc.centroid; self.sqn[i] = sc.sq_norm

    def closest(self, sc):
        m = len(self.subs)
        dots = D.d(_K.matvec(self.cent, m, self.p, sc.centroid))
        best, bi = math.inf, 0
        for i in range(m):
            v = self.sqn[i] - 2.0 * dots[i]
            if v < best:
                best, bi = v, i
        return bi

    def insert(self, sc):
        """scikit-learn's _CFNode.insert_cf_subcluster; True when this node now needs a split"""
        if not self.subs:
            self.append(sc); return False
        i = self.closest(sc)
        cl = self.subs[i]
        if cl.child is not None:
            if not cl.child.insert(sc):
                cl.update(sc); self.set_at(i, cl); return False
            s1, s2 = _split_node(cl.child, self.threshold, self.bf)
            self.set_at(i, s1); self.append(s2)
            return len(self.subs) > self.bf
        if cl.merge(sc, self.threshold):
            self.set_at(i, cl); return False
        self.append(sc)
        return len(self.subs) > self.bf


def _split_node(node, threshold, bf):
    p = node.p
    s1, s2 = _CFSub(p=p), _CFSub(p=p)
    n1, n2 = _CFNode(threshold, bf, node.is_leaf, p), _CFNode(threshold, bf, node.is_leaf, p)
    s1.child, s2.child = n1, n2
    if node.is_leaf:
        if node.prev is not None:
            node.prev.next = n1
        n1.prev = node.prev; n1.next = n2; n2.prev = n1; n2.next = node.next
        if node.next is not None:
            node.next.prev = n2
    m = len(node.subs)
    d2 = D.d(_K.sqdist(node.cent, m, node.cent, m, p))
    far = max(range(m * m), key=d2.__getitem__)       # first maximum, as argmax
    i1, i2 = divmod(far, m)
    for idx, sc in enumerate(node.subs):
        if idx == i1 or d2[i1 * m + idx] < d2[i2 * m + idx]:
            n1.append(sc); s1.update(sc)
        else:
            n2.append(sc); s2.update(sc)
    return s1, s2


class Birch(BaseEstimator):
    def __init__(self, *, threshold=0.5, branching_factor=50, n_clusters=3, compute_labels=True):
        self.threshold = threshold
        self.branching_factor = branching_factor
        self.n_clusters = n_clusters
        self.compute_labels = compute_labels

    def _insert_all(self, f, n, p):
        th, bf = float(self.threshold), int(self.branching_factor)
        for i in range(n):
            sc = _CFSub(f[i * p:(i + 1) * p])
            if self.root_.insert(sc):
                s1, s2 = _split_node(self.root_, th, bf)
                self.root_ = _CFNode(th, bf, False, p)
                self.root_.append(s1); self.root_.append(s2)

    def _new_tree(self, p):
        th, bf = float(self.threshold), int(self.branching_factor)
        if bf <= 1:
            raise ValueError('branching_factor must be > 1.')
        self.root_ = _CFNode(th, bf, True, p)
        self.dummy_leaf_ = _CFNode(th, bf, True, p)
        self.dummy_leaf_.next = self.root_; self.root_.prev = self.dummy_leaf_
        self.n_features_in_ = p

    def _finish(self, X):
        p = self.n_features_in_
        cents = _array.array('d')
        leaf = self.dummy_leaf_.next
        while leaf is not None:
            cents.extend(leaf.cent); leaf = leaf.next
        m = len(cents) // p if p else 0
        self._centers = cents
        self.subcluster_centers_ = D.rows(cents, m, p)
        self._global(m)
        if self.compute_labels and X is not None:
            self.labels_ = self.predict(X)
        return self

    def fit(self, X, y=None):
        f, n, p = _flat(X)
        self._new_tree(p)
        self._insert_all(f, n, p)
        return self._finish(_matrix(f, n, p))

    def partial_fit(self, X=None, y=None):
        if X is None:
            return self._finish(None)
        f, n, p = _flat(X)
        if not hasattr(self, 'root_'):
            self._new_tree(p)
        elif p != self.n_features_in_:
            raise ValueError(f'X has {p} features, the model was fitted with {self.n_features_in_}.')
        self._insert_all(f, n, p)
        return self._finish(_matrix(f, n, p))

    def _global(self, m):
        k = self.n_clusters
        if k is None:
            self.subcluster_labels_ = list(range(m)); return
        if isinstance(k, int):
            if m < k:
                warnings.warn(f'Number of subclusters found ({m}) by BIRCH is less than ({k}). Decrease the threshold.',
                              RuntimeWarning, stacklevel=3)
                self.subcluster_labels_ = list(range(m)); return
            self.subcluster_labels_ = AgglomerativeClustering(n_clusters=k).fit_predict(_matrix(self._centers, m, self.n_features_in_))
        else:
            self.subcluster_labels_ = list(k.fit_predict(self.subcluster_centers_))

    def predict(self, X):
        f, n, p = _flat(X)
        if p != self.n_features_in_:
            raise ValueError(f'X has {p} features, the model was fitted with {self.n_features_in_}.')
        lab, _, _ = _nearest(f, n, p, self._centers, len(self.subcluster_centers_))
        return [self.subcluster_labels_[i] for i in lab]

    def fit_predict(self, X, y=None):
        return list(self.fit(X).labels_)

    def transform(self, X):
        f, n, p = _flat(X)
        m = len(self.subcluster_centers_)
        d2 = D.d(_K.sqdist(f, n, self._centers, m, p))
        return [[math.sqrt(max(d2[i * m + c], 0.0)) for c in range(m)] for i in range(n)]


# ======================================================================= affinity propagation
class AffinityPropagation(BaseEstimator):
    def __init__(self, *, damping=0.5, max_iter=200, convergence_iter=15, copy=True, preference=None, affinity='euclidean',
                 verbose=False, random_state=None):
        self.damping = damping
        self.max_iter = max_iter
        self.convergence_iter = convergence_iter
        self.copy = copy
        self.preference = preference
        self.affinity = affinity
        self.verbose = verbose
        self.random_state = random_state

    def fit(self, X, y=None):
        if not 0.5 <= self.damping < 1:
            raise ValueError('damping must be in [0.5, 1).')
        f, n, p = _flat(X)
        if self.affinity == 'precomputed':
            if n != p:
                raise ValueError('The matrix of similarities must be a square array.')
            S = _array.array('d', f)
        elif self.affinity == 'euclidean':
            S = D.d(_K.ewise(_K.sqdist(f, n, f, n, p), None, n * n, 2, -1.0))
        else:
            raise ValueError(f"affinity must be 'euclidean' or 'precomputed', not {self.affinity!r}.")
        self.affinity_matrix_ = S
        pref = self.preference
        if pref is None:
            srt = sorted(S); m = len(srt)
            pref = srt[m // 2] if m % 2 else 0.5 * (srt[m // 2 - 1] + srt[m // 2])
        if hasattr(pref, 'tolist'):
            pref = pref.tolist()
        prefs = [float(v) for v in pref] if isinstance(pref, (list, tuple)) else [float(pref)] * n
        if len(prefs) != n:
            raise ValueError('preference must be a scalar or have one value per sample.')
        S = _array.array('d', S)
        for i in range(n):
            S[i * n + i] = prefs[i]
        v0 = S[1] if n > 1 else 0.0
        equal = n > 1 and len(set(prefs)) == 1 and all(S[i * n + j] == v0 for i in range(n) for j in range(n) if i != j)
        if n == 1 or equal:
            warnings.warn('All samples have mutually equal similarities. Returning arbitrary cluster center(s).', RuntimeWarning, stacklevel=2)
            if n == 1 or prefs[0] > S[n - 1]:
                self.cluster_centers_indices_ = list(range(n)); self.labels_ = list(range(n))
            else:
                self.cluster_centers_indices_ = [0]; self.labels_ = [0] * n
            self.n_iter_ = 0
        else:
            rng = _rng(self.random_state)
            g = rng.gauss
            S = _array.array('d', [v + (_EPS * v + _TINY * 100) * g(0.0, 1.0) for v in S])   # break degenerate ties
            lab, cen, it, conv = _C.affprop(S, n, float(self.damping), int(self.max_iter), int(self.convergence_iter))
            if not conv:
                warnings.warn('Affinity propagation did not converge, this model may return degenerate cluster centers and labels.',
                              RuntimeWarning, stacklevel=2)
            if lab is None:
                self.labels_ = [-1] * n; self.cluster_centers_indices_ = []
            else:
                self.labels_ = list(_ints(lab)); self.cluster_centers_indices_ = list(_ints(cen))
            self.n_iter_ = it
        if self.affinity != 'precomputed':
            self.cluster_centers_ = [list(f[i * p:(i + 1) * p]) for i in self.cluster_centers_indices_]
        self.n_features_in_ = p
        return self

    def predict(self, X):
        if self.affinity == 'precomputed':
            raise ValueError("predict is not supported with affinity='precomputed'.")
        f, n, p = _flat(X)
        if not self.cluster_centers_:
            warnings.warn('This model does not have any cluster centers; predicting -1 for every sample.', RuntimeWarning, stacklevel=2)
            return [-1] * n
        return list(_nearest(f, n, p, _flat_rows(self.cluster_centers_), len(self.cluster_centers_))[0])

    def fit_predict(self, X, y=None):
        return list(self.fit(X).labels_)


# ======================================================================= mean shift
def estimate_bandwidth(X, *, quantile=0.3, n_samples=None, random_state=0, n_jobs=None):
    """mean distance from each sample to its int(n * quantile)-th nearest neighbour (itself counted)"""
    f, n, p = _flat(X)
    if n_samples is not None and n_samples < n:
        idx = list(range(n)); _rng(random_state).shuffle(idx); idx = idx[:n_samples]
        f = D.take(f, n, p, idx); n = len(idx)
    k = max(1, int(n * quantile))
    d, _ = _K.knn(f, n, f, n, p, k, 0, 2.0, 0)
    d = D.d(d)
    return sum(d[i * k + k - 1] for i in range(n)) / n


def get_bin_seeds(X, bin_size, min_bin_freq=1):
    f, n, p = _flat(X)
    if bin_size == 0:
        return D.rows(f, n, p)
    bins = {}
    for i in range(n):
        key = tuple(round(f[i * p + j] / bin_size) for j in range(p))
        bins[key] = bins.get(key, 0) + 1
    seeds = [[v * bin_size for v in key] for key, c in bins.items() if c >= min_bin_freq]
    if len(seeds) == n:
        warnings.warn(f'Binning data failed with provided bin_size={bin_size}, using data points as seeds.', RuntimeWarning, stacklevel=2)
        return D.rows(f, n, p)
    return seeds


class MeanShift(BaseEstimator):
    def __init__(self, *, bandwidth=None, seeds=None, bin_seeding=False, min_bin_freq=1, cluster_all=True, n_jobs=None, max_iter=300):
        self.bandwidth = bandwidth
        self.seeds = seeds
        self.bin_seeding = bin_seeding
        self.min_bin_freq = min_bin_freq
        self.cluster_all = cluster_all
        self.n_jobs = n_jobs
        self.max_iter = max_iter

    def fit(self, X, y=None):
        f, n, p = _flat(X)
        M = _matrix(f, n, p)
        bw = self.bandwidth if self.bandwidth is not None else estimate_bandwidth(M)
        if bw <= 0:
            raise ValueError('bandwidth must be positive.')
        seeds = self.seeds
        if seeds is None and self.bin_seeding:
            seeds = get_bin_seeds(M, bw, self.min_bin_freq)
        if seeds is None:
            sf, ns = f, n
        else:
            sf, ns, sp = _flat(seeds)
            if sp != p:
                raise ValueError('seeds must have as many features as X.')
        means, counts, iters = _C.meanshift(f, n, p, sf, ns, float(bw), int(self.max_iter))
        means, counts, iters = D.d(means), _ints(counts), _ints(iters)
        inten = {}
        for s in range(ns):
            if counts[s]:
                inten[tuple(means[s * p:(s + 1) * p])] = counts[s]
        if not inten:
            raise ValueError(f'No point was within bandwidth={bw} of any seed. Try a different seeding strategy or increase the bandwidth.')
        self.n_iter_ = max(iters) if ns else 0
        srt = sorted(inten.items(), key=lambda t: (t[1], t[0]), reverse=True)
        m = len(srt)
        cents = _array.array('d', [v for c, _ in srt for v in c])
        d2 = D.d(_K.sqdist(cents, m, cents, m, p))
        uniq = [True] * m
        b2 = bw * bw
        for i in range(m):                                 # keep the densest centre of every bandwidth ball
            if uniq[i]:
                row = i * m
                for j in range(m):
                    if d2[row + j] <= b2:
                        uniq[j] = False
                uniq[i] = True
        self.cluster_centers_ = [list(cents[i * p:(i + 1) * p]) for i in range(m) if uniq[i]]
        lab, dd, _ = _nearest(f, n, p, _flat_rows(self.cluster_centers_), len(self.cluster_centers_))
        if self.cluster_all:
            self.labels_ = list(lab)
        else:
            self.labels_ = [lab[i] if dd[i] < b2 else -1 for i in range(n)]
        self.bandwidth_ = bw
        self.n_features_in_ = p
        return self

    def predict(self, X):
        f, n, p = _flat(X)
        return list(_nearest(f, n, p, _flat_rows(self.cluster_centers_), len(self.cluster_centers_))[0])

    def fit_predict(self, X, y=None):
        return list(self.fit(X).labels_)


# ======================================================================= spectral clustering
def _lanczos_top(matvec, n, k, rng, tol=1e-6, max_restarts=12):
    """k largest eigenpairs of a symmetric operator: block Lanczos (block size k + 2, so repeated eigenvalues such as
    those of a disconnected graph are resolved) with full re-orthogonalisation, Rayleigh-Ritz on the Krylov basis and
    restarts from the Ritz vectors. Returns (values, k x n vectors)."""
    bs = min(n, k + 2)
    m = min(n, max(6 * bs, 100))
    V0 = [_array.array('d', [rng.gauss(0, 1) for _ in range(n)]) for _ in range(bs)]
    vals = vecs = None
    for _ in range(max_restarts):
        Qf = _array.array('d'); r = 0

        def add(w):
            nonlocal Qf, r
            for _rep in range(2):                        # twice is enough (Kahan-Parlett)
                if r:
                    c = D.gemm(Qf, r, n, w, 1)
                    w = D.d(_K.ewise(w, D.gemm(Qf, n, r, c, 1, ta=True), n, 6, 1.0))
            b = math.sqrt(_K.vdot(w, w, n))
            if b <= 1e-10:
                return False
            Qf.extend(D.d(_K.ewise(w, None, n, 2, 1.0 / b))); r += 1
            return True

        for v in V0:
            add(_array.array('d', v))
        AQf = _array.array('d')
        done = 0                                         # basis vectors already multiplied
        while r < m and done < r:
            start, stop = done, r
            for t in range(start, stop):
                w = matvec(Qf[t * n:(t + 1) * n]); AQf.extend(w); done += 1
                if r < m:
                    add(w)
        while done < r:
            AQf.extend(matvec(Qf[done * n:(done + 1) * n])); done += 1
        Tm = D.gemm(Qf, r, n, AQf, r, tb=True)
        Tm = _array.array('d', [(Tm[i * r + j] + Tm[j * r + i]) * 0.5 for i in range(r) for j in range(r)])
        w_, Vr = D.eigh(Tm, r)
        idx = sorted(range(r), key=lambda i: -w_[i])[:bs]
        vals = [w_[i] for i in idx]
        Y = _array.array('d', [Vr[i * r + j] for i in idx for j in range(r)])
        vecs = D.gemm(Y, bs, r, Qf, n)
        AV = D.gemm(Y, bs, r, AQf, n)
        res = D.d(_K.ewise(AV, _array.array('d', [vals[t] * vecs[t * n + i] for t in range(k) for i in range(n)]) +
                           _array.array('d', bytes(8 * (bs - k) * n)), bs * n, 6, 1.0))
        worst = max(math.sqrt(_K.vdot(res[t * n:(t + 1) * n], res[t * n:(t + 1) * n], n)) / max(1.0, abs(vals[t]))
                    for t in range(k))
        if worst < tol or r >= n:
            break
        V0 = [vecs[t * n:(t + 1) * n] for t in range(bs)]
        m = min(n, int(m * 1.5))
    return vals[:k], vecs[:k * n]


def _cluster_qr(Z, n, k):
    """Damle et al.'s cluster_qr labels from an n x k embedding (scikit-learn's cluster_qr)"""
    res = [list(Z[i * k:(i + 1) * k]) for i in range(n)]
    norms = [sum(v * v for v in r) for r in res]
    piv = []
    for _ in range(k):                                    # column-pivoted QR of Z^T = greedy max residual row
        j = max(range(n), key=norms.__getitem__)
        piv.append(j)
        q = res[j]; qn = math.sqrt(sum(v * v for v in q)) or 1.0; q = [v / qn for v in q]
        for i in range(n):
            c = sum(a * b for a, b in zip(res[i], q))
            if c:
                res[i] = [a - c * b for a, b in zip(res[i], q)]
                norms[i] = sum(v * v for v in res[i])
        norms[j] = -1.0
    B = _array.array('d', [Z[j * k + t] for t in range(k) for j in piv])      # Z[piv].T (k x k)
    U, _s, Vt = D.svd(B, k, k)
    R = D.gemm(U, k, k, Vt, k)
    P = D.gemm(Z, n, k, R, k)
    return [max(range(k), key=lambda c: abs(P[i * k + c])) for i in range(n)]


class SpectralClustering(BaseEstimator):
    def __init__(self, n_clusters=8, *, eigen_solver=None, n_components=None, random_state=None, n_init=10, gamma=1.0,
                 affinity='rbf', n_neighbors=10, eigen_tol='auto', assign_labels='kmeans', degree=3, coef0=1, kernel_params=None,
                 n_jobs=None, verbose=False):
        self.n_clusters = n_clusters
        self.eigen_solver = eigen_solver
        self.n_components = n_components
        self.random_state = random_state
        self.n_init = n_init
        self.gamma = gamma
        self.affinity = affinity
        self.n_neighbors = n_neighbors
        self.eigen_tol = eigen_tol
        self.assign_labels = assign_labels
        self.degree = degree
        self.coef0 = coef0
        self.kernel_params = kernel_params
        self.n_jobs = n_jobs
        self.verbose = verbose

    def _affinity(self, f, n, p):
        """(adjacency as sparse row dicts or a dense flat n x n matrix, is_sparse)"""
        if self.affinity == 'nearest_neighbors':
            k = min(int(self.n_neighbors), n)
            _, idx = _K.knn(f, n, f, n, p, k, 0, 2.0, 0)
            idx = _ints(idx)
            rows = [dict() for _ in range(n)]
            for i in range(n):                            # 0.5 (A + A^T) of the connectivity graph, self included
                for t in range(k):
                    j = idx[i * k + t]
                    rows[i][j] = rows[i].get(j, 0.0) + 0.5
                    rows[j][i] = rows[j].get(i, 0.0) + 0.5
            return rows, True
        if self.affinity == 'precomputed':
            if n != p:
                raise ValueError('A precomputed affinity must be a square matrix.')
            return _array.array('d', f), False
        if self.affinity == 'rbf':
            g = -float(self.gamma)
            return _array.array('d', [math.exp(g * v) for v in D.d(_K.sqdist(f, n, f, n, p))]), False
        from vectorphile.ml.linear_model import _kmat
        M = _matrix(f, n, p)
        return D.d(_kmat(M, M, self.affinity, self.gamma, self.degree, self.coef0, self.kernel_params)), False

    def fit(self, X, y=None):
        f, n, p = _flat(X)
        k = int(self.n_clusters)
        if k < 1 or k > n:
            raise ValueError(f'n_samples={n} should be >= n_clusters={k}.')
        A, sparse = self._affinity(f, n, p)
        self.affinity_matrix_ = A
        rng = _rng(self.random_state)
        nc = int(self.n_components or k)
        # N = I + D^-1/2 A D^-1/2: its top eigenvectors are the normalised Laplacian's bottom ones, all eigenvalues >= 0
        deg = [sum(r.values()) for r in A] if sparse else list(D.gemm(A, n, n, _array.array('d', [1.0] * n), 1))
        dd = [math.sqrt(v) if v > 0 else 1.0 for v in deg]
        inv = _array.array('d', [1.0 / v for v in dd])
        # full eigendecomposition only for small problems; otherwise Lanczos on a native (dense) or sparse operator
        dense = self.eigen_solver == 'dense' or n <= 3 * nc + 64
        Nm = None
        if sparse:
            cols = [list(r.keys()) for r in A]
            vals = [[A[i][j] * inv[i] * inv[j] for j in cols[i]] for i in range(n)]
            if dense or n <= 5000:
                Nm = _array.array('d', bytes(8 * n * n))
                for i in range(n):
                    row = i * n
                    for j, v in zip(cols[i], vals[i]):
                        Nm[row + j] = v
            else:
                def mv(x):
                    return _array.array('d', [sum(v * x[j] for j, v in zip(cols[i], vals[i])) + x[i] for i in range(n)])
        else:
            Nm = D.d(_K.rowscale(D.T(D.d(_K.rowscale(A, n, n, inv)), n, n), n, n, inv))
        if Nm is not None:
            Nm = D.d(_K.ewise(Nm, None, n, 3, 1.0))

            def mv(x):
                return D.gemm(Nm, n, n, x, 1)
        if dense:
            w, V = D.eigh(Nm, n)
            order = sorted(range(n), key=lambda i: -w[i])[:nc]
            E = [V[i * n:(i + 1) * n] for i in order]
        else:
            _, vecs = _lanczos_top(mv, n, nc, rng)
            E = [vecs[t * n:(t + 1) * n] for t in range(nc)]
        emb = []
        for vec in E:                                     # undo the normalisation, deterministic sign
            v = [vec[i] / dd[i] for i in range(n)]
            big = max(range(n), key=lambda i: abs(v[i]))
            if v[big] < 0:
                v = [-x for x in v]
            emb.append(v)
        Z = _array.array('d', [emb[t][i] for i in range(n) for t in range(nc)])
        self.embedding_ = D.rows(Z, n, nc)
        if self.assign_labels == 'kmeans':
            self.labels_ = KMeans(n_clusters=k, n_init=int(self.n_init), random_state=rng).fit(_matrix(Z, n, nc)).labels_
        elif self.assign_labels in ('cluster_qr', 'discretize'):
            # 'discretize' (Yu & Shi) is served by cluster_qr, which solves the same rotation problem without iterating
            self.labels_ = _cluster_qr(Z, n, nc)
        else:
            raise ValueError("assign_labels must be 'kmeans', 'discretize' or 'cluster_qr'.")
        self.n_features_in_ = p
        return self

    def fit_predict(self, X, y=None):
        return list(self.fit(X).labels_)


def __getattr__(name):
    if name in ('GaussianMixture', 'BayesianGaussianMixture'):
        from vectorphile.ml import mixture
        return getattr(mixture, name)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')


__all__ = ['KMeans', 'MiniBatchKMeans', 'BisectingKMeans', 'DBSCAN', 'HDBSCAN', 'OPTICS', 'AgglomerativeClustering', 'Birch',
           'AffinityPropagation', 'MeanShift', 'SpectralClustering', 'estimate_bandwidth', 'get_bin_seeds', 'cluster_optics_dbscan',
           'GaussianMixture']
