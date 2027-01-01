"""Decision trees (CART) on vectorphile's native tree engine (_vp_tree).

Accepts lists of rows, vectorphile Tensors or any C-contiguous float64 buffer. Supports sample weights (used by bootstrap,
AdaBoost and boosting), Gini / entropy / squared-error criteria, best or random thresholds (Extra-Trees), max_features,
min_samples_leaf, min_impurity_decrease and feature importances.
"""
import array as _array
import math
import random as _random

try:
    from vectorphile._core import _vp_tree as _T
except ImportError as e:  # pragma: no cover
    raise ImportError("vectorphile's native tree engine (_vp_tree) is missing. Build it with scripts/build_vp_core_win.bat "
                      "(Windows) or scripts/build_vp_core_linux.sh.") from e


class Matrix:
    """A float64 matrix flattened once, so forests and boosting do not convert the data for every tree."""
    __slots__ = ('buf', 'n', 'p')

    def __init__(self, X):
        if isinstance(X, Matrix):
            self.buf, self.n, self.p = X.buf, X.n, X.p
            return
        if getattr(X, 'format', None) == 'csr' or (hasattr(X, 'tocsr') and hasattr(X, 'nnz')):   # sparse input: densify
            from vectorphile.ml._sparse import CSR
            D = (X if isinstance(X, CSR) else CSR.from_scipy(X)).toarray()
            self.buf, self.n, self.p = D.buf, D.n, D.p
            return
        if hasattr(X, 'to_numpy') and hasattr(X, 'columns'):                  # data frames
            X = X.to_numpy(dtype='float64')
        try:  # zero-copy for C-contiguous float64 buffers (array libraries that expose the buffer protocol)
            mv = memoryview(X)
            if mv.ndim == 2 and mv.format in ('d', '<d', '=d') and mv.c_contiguous:
                self.buf, self.n, self.p = mv, mv.shape[0], mv.shape[1]
                return
        except TypeError:
            pass
        rows = X.tolist() if hasattr(X, 'tolist') else X
        rows = [r.tolist() if hasattr(r, 'tolist') else r for r in rows]
        self.n = len(rows)
        self.p = len(rows[0]) if self.n else 0
        buf = _array.array('d')
        for r in rows:
            if len(r) != self.p:
                raise ValueError('All rows must have the same number of features.')
            buf.extend(float(v) for v in r)
        self.buf = buf

    def flat(self):
        """The data as one flat float64 buffer (row-major), without copying."""
        b = self.buf
        if isinstance(b, _array.array) or b.ndim == 1:
            return b
        return b.cast('B').cast('d')

    def copy(self):
        """An owned copy, so later changes to the caller's array cannot change a fitted model."""
        m = Matrix.__new__(Matrix)
        f = self.flat()
        buf = _array.array('d')
        if isinstance(f, _array.array):
            buf.extend(f)
        else:
            buf.frombytes(f.cast('B') if f.format != 'B' else f)   # one memcpy
        m.buf, m.n, m.p = buf, self.n, self.p
        return m

    # conveniences so transformed data reads like a 2-D array
    @property
    def shape(self):
        return (self.n, self.p)

    @property
    def ndim(self):
        return 2

    def __len__(self):
        return self.n

    def __repr__(self):
        return f'<vectorphile Matrix {self.n}x{self.p}>'

    def __iter__(self):
        f = self.flat(); p = self.p
        for i in range(self.n):
            yield list(f[i * p:(i + 1) * p])

    def row(self, i):
        if i < 0:
            i += self.n
        if not 0 <= i < self.n:
            raise IndexError('row index out of range')
        f = self.flat(); p = self.p
        return list(f[i * p:(i + 1) * p])

    def tolist(self):
        f = self.flat(); p = self.p
        return [list(f[i * p:(i + 1) * p]) for i in range(self.n)]

    def column(self, j):
        f = self.flat()
        return list(f[j::self.p]) if self.p else []

    def take(self, idx, axis=0):
        if axis != 0:
            raise ValueError('Matrix.take supports axis=0 only')
        from vectorphile._core import _vp_kern as _K
        idx = _array.array('i', idx)
        out = _array.array('d'); out.frombytes(_K.take(self.flat(), self.n, self.p, idx))
        m = Matrix.__new__(Matrix); m.buf, m.n, m.p = out, len(idx), self.p
        return m

    def __getitem__(self, key):
        rows, cols = (key if isinstance(key, tuple) else (key, None))
        if isinstance(rows, int):
            r = self.row(rows)
            return r if cols is None else r[cols]
        if isinstance(rows, slice):
            idx = list(range(*rows.indices(self.n)))
        else:
            idx = list(rows.tolist() if hasattr(rows, 'tolist') else rows)
            if idx and isinstance(idx[0], bool):
                idx = [i for i, b in enumerate(idx) if b]
        m = self.take(idx) if not (isinstance(rows, slice) and rows == slice(None)) else self
        if cols is None or cols == slice(None):
            return m
        if isinstance(cols, int):
            return m.column(cols)
        cl = list(range(*cols.indices(self.p))) if isinstance(cols, slice) else list(cols)
        return Matrix([[r[j] for j in cl] for r in m.tolist()]) if m.n else _empty(0, len(cl))

    def _reduce(self, fn, axis):
        if axis is None:
            return fn(list(self.flat()))
        if axis == 0:
            return [fn(self.column(j)) for j in range(self.p)]
        return [fn(self.row(i)) for i in range(self.n)]

    def sum(self, axis=None):
        return self._reduce(math.fsum, axis)

    def mean(self, axis=None):
        return self._reduce(lambda v: math.fsum(v) / len(v) if v else float('nan'), axis)

    def std(self, axis=None, ddof=0):
        def sd(v):
            m = math.fsum(v) / len(v)
            return math.sqrt(math.fsum((x - m) ** 2 for x in v) / (len(v) - ddof))
        return self._reduce(sd, axis)

    def min(self, axis=None):
        return self._reduce(min, axis)

    def max(self, axis=None):
        return self._reduce(max, axis)

    def __array__(self, dtype=None, copy=None):
        import numpy as np            # only when the caller already works with numpy
        a = np.frombuffer(self.flat(), dtype=np.float64, count=self.n * self.p).reshape(self.n, self.p)
        return a.astype(dtype) if dtype is not None else a.copy()

    def __reduce__(self):
        f = self.flat()
        return (_matrix_from_bytes, (bytes(f if isinstance(f, _array.array) else f.cast('B')), self.n, self.p))


def _matrix_from_bytes(b, n, p):
    buf = _array.array('d'); buf.frombytes(b)
    m = Matrix.__new__(Matrix); m.buf, m.n, m.p = buf, n, p
    return m


def _empty(n, p):
    m = Matrix.__new__(Matrix); m.buf, m.n, m.p = _array.array('d', bytes(8 * n * p)), n, p
    return m


def _vector(v, n, what='y'):
    v = v.tolist() if hasattr(v, 'tolist') else list(v)
    if len(v) != n:
        raise ValueError(f'{what} has {len(v)} values for {n} rows.')
    return v


class Tree(tuple):
    """A grown tree: the five native buffers (feature, threshold, left, right, value), readable as arrays. Node 0 is the root,
    a leaf has -1 as its children, and what every node saw of the training data is kept."""
    def __new__(cls, parts, n_features=0, n_out=1, task=0, stats=None):
        t = super().__new__(cls, parts); t.n_features, t.n_out, t.task, t.stats = n_features, n_out, task, stats
        return t

    def __reduce__(self): return (Tree, (tuple(self), self.n_features, self.n_out, self.task, self.stats))

    def _of(self, i, kind):
        import vectorphile.numpy as np
        return np.array(_array.array(kind, self[i]))

    @property
    def node_count(self): return len(self[0]) // 4
    @property
    def n_outputs(self): return 1
    @property
    def feature(self): f = self._of(0, 'i'); f[f < 0] = -2; return f
    @property
    def threshold(self): t = self._of(1, 'd'); t[self._of(0, 'i') < 0] = -2.0; return t
    @property
    def children_left(self): return self._of(2, 'i')
    @property
    def children_right(self): return self._of(3, 'i')
    @property
    def value(self): return self._of(4, 'd').reshape(self.node_count, 1, self.n_out)
    @property
    def n_leaves(self): return int((self.children_left < 0).sum())
    @property
    def max_depth(self): return max(self.depths())

    def _stat(self, k):
        import vectorphile.numpy as np
        if self.stats is None: raise AttributeError('This tree was saved without the training counts of its nodes. Fit it again.')
        return np.array(self.stats[k])

    @property
    def n_node_samples(self): return self._stat(0).astype('int64')
    @property
    def weighted_n_node_samples(self): return self._stat(1)
    @property
    def impurity(self): return self._stat(2)

    def depths(self):
        L, R = _array.array('i', self[2]), _array.array('i', self[3]); d = [0] * len(L)
        for k in range(len(L)):                                            # a parent always comes before its children
            if L[k] >= 0: d[L[k]] = d[R[k]] = d[k] + 1
        return d


def _node_stats(tree, leaf, y, w, crit):
    """(rows, weight, impurity) of every node, from the leaf every training row ended in"""
    import vectorphile.numpy as np
    L, R = tree.children_left.tolist(), tree.children_right.tolist(); m = len(L); yv = np.array(y); wv = np.ones(len(leaf)) if w is None else np.array(w)
    def up(per_row):
        c = np.bincount(leaf, weights=per_row, minlength=m).tolist()
        for k in range(m - 1, -1, -1):
            if L[k] >= 0: c[k] = c[L[k]] + c[R[k]]
        return np.array(c)
    rows, W = up((wv != 0).astype('float64')), up(wv); v = tree.value[:, 0, :]; safe = np.where(W > 0, W, 1.0)
    if tree.task == 0: imp = 1 - (v ** 2).sum(axis=1) if crit == 0 else np.abs((v * np.log2(np.where(v > 0, v, 1.0))).sum(axis=1))
    elif crit == 0:
        mid = float(yv.mean()); z = yv - mid; imp = np.maximum(up(wv * z * z) / safe - (up(wv * z) / safe) ** 2, 0.0)       # centred, so large targets lose no digits
    elif crit == 2: mean = np.maximum(v[:, 0], 1e-300); imp = up(wv * yv * np.log(np.where(yv > 0, yv, 1.0))) / safe - v[:, 0] * np.log(mean)
    else:                                                                 # the distance to the median does not add up over the children
        at = [[] for _ in range(m)]
        for i, k in enumerate(leaf.tolist()): at[k].append(i)
        imp = [0.0] * m
        for k in range(m - 1, -1, -1):
            if L[k] >= 0: at[k] = at[L[k]] + at[R[k]]
            i = np.array(at[k], dtype='int64'); imp[k] = float((wv[i] * np.abs(yv[i] - float(v[k, 0]))).sum() / max(float(W[k]), 1e-300))
        imp = np.array(imp)
    return rows.tolist(), W.tolist(), imp.tolist()


def _weakest_links(t):
    """Minimal cost-complexity pruning (Breiman et al. 1984): yields (alpha, total leaf impurity, node cut) from the full tree to its root"""
    import vectorphile.numpy as np
    L, R = t.children_left.tolist(), t.children_right.tolist(); m = len(L); up = [-1] * m; own = (t.impurity * t.weighted_n_node_samples / float(t.weighted_n_node_samples[0])).tolist()
    branch, leaves = own[:], [1] * m
    for k in range(m - 1, -1, -1):
        if L[k] >= 0: up[L[k]] = up[R[k]] = k; branch[k] = branch[L[k]] + branch[R[k]]; leaves[k] = leaves[L[k]] + leaves[R[k]]
    alpha = np.array([(own[k] - branch[k]) / (leaves[k] - 1) if leaves[k] > 1 else math.inf for k in range(m)])
    yield 0.0, branch[0], -1
    while leaves[0] > 1:
        k = int(np.argmin(alpha)); a = float(alpha[k]); gone, less = own[k] - branch[k], leaves[k] - 1; stack = [L[k], R[k]]
        while stack:
            q = stack.pop()
            if q >= 0 and alpha[q] != math.inf: alpha[q] = math.inf; stack += [L[q], R[q]]
        q = k
        while q >= 0: branch[q] += gone; leaves[q] -= less; alpha[q] = (own[q] - branch[q]) / (leaves[q] - 1) if leaves[q] > 1 else math.inf; q = up[q]
        yield a, branch[0], k


def _pruned(t, alpha):
    """The smallest tree whose every split is worth alpha"""
    import vectorphile.numpy as np
    cut = set()
    for a, _, k in _weakest_links(t):
        if a > alpha: break
        cut.add(k)
    if cut <= {-1}: return t
    F, T, L, R = (_array.array(c, t[i]) for i, c in enumerate('idii')); V, K = _array.array('d', t[4]), t.n_out; keep, out = [], {c: _array.array(c2) for c, c2 in zip('ftlrv', 'idiid')}; stack = [(0, -1, 0)]
    while stack:
        k, parent, side = stack.pop(); me = len(keep); keep.append(k); leaf = L[k] < 0 or k in cut
        out['f'].append(-1 if leaf else F[k]); out['t'].append(0.0 if leaf else T[k]); out['l'].append(-1); out['r'].append(-1); out['v'].extend(V[k * K:(k + 1) * K])
        if parent >= 0: out['r' if side else 'l'][parent] = me
        if not leaf: stack += [(R[k], me, 1), (L[k], me, 0)]
    stats = tuple(np.array(s)[np.array(keep)].tolist() for s in t.stats)
    return Tree(tuple(out[c].tobytes() for c in 'ftlrv'), t.n_features, K, t.task, stats)


class _BaseTree:
    _task = 0

    def __init__(self, criterion=None, splitter='best', max_depth=None, min_samples_split=2, min_samples_leaf=1,
                 max_features=None, random_state=None, min_impurity_decrease=0.0, class_weight=None, ccp_alpha=0.0):
        self.criterion = criterion
        self.splitter = splitter
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state
        self.min_impurity_decrease = min_impurity_decrease
        self.class_weight = class_weight
        self.ccp_alpha = ccp_alpha

    def get_params(self, deep=True):
        from vectorphile.ml._base import BaseEstimator
        return BaseEstimator.get_params.__get__(self)(deep)

    def set_params(self, **params):
        for k, v in params.items():
            setattr(self, k, v)
        return self

    @classmethod
    def _param_names(cls):
        from vectorphile.ml._base import BaseEstimator
        return BaseEstimator._param_names.__func__(cls)

    def __repr__(self):
        from vectorphile.ml._base import BaseEstimator
        return BaseEstimator.__repr__(self)

    def _n_features(self, p):
        f = self.max_features
        if f is None or (f == 'auto' and self._task == 1):
            return p
        if f in ('sqrt', 'auto'):
            return max(1, int(math.sqrt(p)))
        if f == 'log2':
            return max(1, int(math.log2(p)))
        if isinstance(f, bool):
            return p
        if isinstance(f, int):
            return max(1, min(f, p))
        if isinstance(f, float):
            return max(1, int(f * p))
        return p

    def _seed(self):
        rs = self.random_state
        if rs is None:
            return _random.getrandbits(64) or 1
        if isinstance(rs, _random.Random):
            return rs.getrandbits(64) or 1
        return (int(rs) * 0x9E3779B97F4A7C15 + 0xD1B54A32D192ED03) & 0xFFFFFFFFFFFFFFFF or 1

    def _grow(self, M, target, weight, n_out, crit):
        if M.n == 0:
            raise ValueError('Cannot fit a tree on zero rows.')
        yb = target if isinstance(target, _array.array) and target.typecode == 'd' else _array.array('d', target)
        wb = None if weight is None else (weight if isinstance(weight, _array.array) and weight.typecode == 'd'
                                          else _array.array('d', (float(w) for w in weight)))
        min_leaf = self.min_samples_leaf
        if isinstance(min_leaf, float) and min_leaf < 1:
            min_leaf = max(1, math.ceil(min_leaf * M.n))
        min_split = self.min_samples_split
        if isinstance(min_split, float) and min_split <= 1:
            min_split = max(2, math.ceil(min_split * M.n))
        depth = -1 if self.max_depth is None else int(self.max_depth)
        f, t, l, r, v, g, count = _T.build(M.buf, yb, wb, M.n, M.p, n_out, self._task, crit, depth, int(min_split),
                                           float(min_leaf), self._n_features(M.p), 1 if self.splitter == 'random' else 0,
                                           self._seed(), float(self.min_impurity_decrease))
        self.n_features_in_ = M.p
        self._n_out = n_out
        grown = Tree((f, t, l, r, v), M.p, n_out, self._task)
        grown.stats = _node_stats(grown, self._leaves(grown, M), yb, wb, crit)
        alpha = getattr(self, 'ccp_alpha', 0.0)
        if alpha < 0:
            raise ValueError(f'ccp_alpha must be 0 or more, not {alpha}')
        self.tree_ = _pruned(grown, alpha) if alpha > 0 else grown
        self.node_count = self.tree_.node_count
        if self.node_count < count:                                       # importances of what is left
            left, right = self.tree_.children_left, self.tree_.children_right
            part = self.tree_.impurity * self.tree_.weighted_n_node_samples
            f = self.tree_[0]
            g = _array.array('d', [float(part[k] - part[a] - part[b]) if a >= 0 else 0.0
                                   for k, (a, b) in enumerate(zip(left.tolist(), right.tolist()))])
            count = self.node_count
        feats = _array.array('i', f)
        gains = _array.array('d', g)
        imp = [0.0] * M.p
        for k in range(count):
            if feats[k] >= 0:
                imp[feats[k]] += gains[k]
        s = sum(imp)
        self.feature_importances_ = [x / s for x in imp] if s > 0 else [0.0] * M.p
        return self

    @staticmethod
    def _leaves(tree, M):
        """The leaf every row ends in"""
        import vectorphile.numpy as np
        f, t, l, r, _ = tree
        return np.array(_array.array('d', _T.predict(f, t, l, r, _array.array('d', range(len(f) // 4)).tobytes(), M.buf, M.n, M.p, 1))).astype('int64')

    def _rows(self, X):
        M = Matrix(X)
        if M.p != self.n_features_in_:
            raise ValueError(f'Expected {self.n_features_in_} features, got {M.p}.')
        return M

    def apply(self, X, check_input=True):
        """The number of the leaf every row ends in"""
        return self._leaves(self.tree_, self._rows(X))

    def decision_path(self, X, check_input=True):
        """A sparse table of rows by nodes: 1 where the row passes the node"""
        import vectorphile.numpy as np
        from vectorphile.scipy.sparse import csr_matrix
        leaf = self.apply(X); L, R = _array.array('i', self.tree_[2]), _array.array('i', self.tree_[3]); way = {0: [0]}
        for k in range(len(L)):
            if L[k] >= 0:
                for c in (L[k], R[k]): way[c] = way[k] + [c]
        idx, ptr = [], [0]
        for k in leaf.tolist(): idx += way[k]; ptr.append(len(idx))
        return csr_matrix((np.ones(len(idx), dtype='int64'), np.array(idx, dtype='int64'), np.array(ptr, dtype='int64')), shape=(len(leaf), len(L)))

    def cost_complexity_pruning_path(self, X, y, sample_weight=None):
        """The alphas at which the tree loses a branch, and the total impurity of the leaves from there on"""
        import vectorphile.numpy as np
        from vectorphile.ml._base import clone
        from vectorphile.ml.utils import Bunch
        t = clone(self).set_params(ccp_alpha=0.0).fit(X, y, sample_weight=sample_weight).tree_; steps = list(_weakest_links(t))
        return Bunch(ccp_alphas=np.array([a for a, _, _ in steps]), impurities=np.array([i for _, i, _ in steps]))

    def _raw(self, X):
        M = Matrix(X)
        if M.p != self.n_features_in_:
            raise ValueError(f'Expected {self.n_features_in_} features, got {M.p}.')
        f, t, l, r, v = self.tree_
        return _array.array('d', _T.predict(f, t, l, r, v, M.buf, M.n, M.p, self._n_out)), M.n

    def get_depth(self):
        f, _, l, r, _ = self.tree_
        F, L, R = _array.array('i', f), _array.array('i', l), _array.array('i', r)
        best, stack = 0, [(0, 0)]
        while stack:
            k, d = stack.pop()
            best = max(best, d)
            if F[k] >= 0:
                stack += [(L[k], d + 1), (R[k], d + 1)]
        return best

    def get_n_leaves(self):
        return sum(1 for x in _array.array('i', self.tree_[0]) if x < 0)


class DecisionTreeClassifier(_BaseTree):
    _task = 0

    def __init__(self, criterion='gini', splitter='best', max_depth=None, min_samples_split=2, min_samples_leaf=1,
                 max_features=None, random_state=None, min_impurity_decrease=0.0, class_weight=None, ccp_alpha=0.0):
        super().__init__(criterion, splitter, max_depth, min_samples_split, min_samples_leaf, max_features, random_state,
                         min_impurity_decrease, class_weight, ccp_alpha)

    def fit(self, X, y, sample_weight=None):
        M = Matrix(X)
        yl = _vector(y, M.n)
        self.classes_ = sorted(set(yl))
        self.n_classes_ = len(self.classes_)
        index = {c: i for i, c in enumerate(self.classes_)}
        codes = [float(index[c]) for c in yl]
        w = None if sample_weight is None else _vector(sample_weight, M.n, 'sample_weight')
        if self.class_weight is not None:
            if self.class_weight == 'balanced':
                counts = [0] * self.n_classes_
                for c in codes:
                    counts[int(c)] += 1
                cw = [M.n / (self.n_classes_ * max(1, k)) for k in counts]
            else:
                cw = [float(self.class_weight.get(c, 1.0)) for c in self.classes_]
            w = [(1.0 if w is None else w[i]) * cw[int(c)] for i, c in enumerate(codes)]
        crit = {'gini': 0, 'entropy': 1, 'log_loss': 1}.get(self.criterion)
        if crit is None:
            raise ValueError(f"criterion must be 'gini', 'entropy' or 'log_loss', not {self.criterion!r}")
        self._n_out = self.n_classes_
        return self._grow(M, codes, w, self.n_classes_, crit)

    def predict_proba(self, X):
        raw, n = self._raw(X)
        K = self._n_out
        return [list(raw[i * K:(i + 1) * K]) for i in range(n)]

    def predict_log_proba(self, X):
        import vectorphile.numpy as np
        with np.errstate(divide='ignore'):
            return np.log(np.array(self.predict_proba(X)))

    def predict(self, X):
        raw, n = self._raw(X)
        K, cls = self._n_out, self.classes_
        out = []
        for i in range(n):
            row = raw[i * K:(i + 1) * K]
            out.append(cls[max(range(K), key=row.__getitem__)])
        return out

    def score(self, X, y):
        preds = self.predict(X)
        y = _vector(y, len(preds))
        return sum(a == b for a, b in zip(preds, y)) / len(y)


class DecisionTreeRegressor(_BaseTree):
    _task = 1
    _n_out = 1

    def __init__(self, criterion='squared_error', splitter='best', max_depth=None, min_samples_split=2, min_samples_leaf=1,
                 max_features=None, random_state=None, min_impurity_decrease=0.0, ccp_alpha=0.0):
        super().__init__(criterion, splitter, max_depth, min_samples_split, min_samples_leaf, max_features, random_state,
                         min_impurity_decrease, None, ccp_alpha)

    _CRITERIA = {'squared_error': 0, 'mse': 0, 'friedman_mse': 0, 'poisson': 2, 'absolute_error': 3, 'mae': 3}

    def _crit(self, y):
        crit = self._CRITERIA.get(self.criterion)
        if crit is None:
            raise ValueError(f"criterion must be 'squared_error', 'friedman_mse', 'absolute_error' or 'poisson', not {self.criterion!r}")
        if crit == 2:
            if any(v < 0 for v in y):
                raise ValueError('Some value(s) of y are negative which is not allowed for Poisson regression.')
            if sum(y) <= 0:
                raise ValueError('Sum of y is not positive which is necessary for Poisson regression.')
        return crit

    def fit(self, X, y, sample_weight=None):
        M = Matrix(X)
        yl = [float(v) for v in _vector(y, M.n)]
        w = None if sample_weight is None else _vector(sample_weight, M.n, 'sample_weight')
        return self._grow(M, yl, w, 1, self._crit(yl))

    def predict(self, X):
        raw, _ = self._raw(X)
        return list(raw)

    def score(self, X, y):
        preds = self.predict(X)
        y2 = [float(v) for v in _vector(y, len(preds))]
        mu = sum(y2) / len(y2)
        ss_res = sum((a - b) ** 2 for a, b in zip(y2, preds))
        ss_tot = sum((v - mu) ** 2 for v in y2)
        return float(1 - ss_res / (ss_tot + 1e-12))


class ExtraTreeClassifier(DecisionTreeClassifier):
    """One extremely randomized tree (Geurts et al. 2006): a random threshold per candidate feature."""
    def __init__(self, criterion='gini', splitter='random', max_depth=None, min_samples_split=2, min_samples_leaf=1,
                 max_features='sqrt', random_state=None, min_impurity_decrease=0.0, class_weight=None, ccp_alpha=0.0):
        super().__init__(criterion, splitter, max_depth, min_samples_split, min_samples_leaf, max_features, random_state,
                         min_impurity_decrease, class_weight, ccp_alpha)


class ExtraTreeRegressor(DecisionTreeRegressor):
    def __init__(self, criterion='squared_error', splitter='random', max_depth=None, min_samples_split=2, min_samples_leaf=1,
                 max_features=1.0, random_state=None, min_impurity_decrease=0.0, ccp_alpha=0.0):
        super().__init__(criterion, splitter, max_depth, min_samples_split, min_samples_leaf, max_features, random_state,
                         min_impurity_decrease, ccp_alpha)


def __getattr__(name):                                                    # the exports live in their own module, which needs this one
    if name in ('export_text', 'export_graphviz'):
        from vectorphile.ml import tree_export
        return getattr(tree_export, name)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
