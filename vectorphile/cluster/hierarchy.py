"""Hierarchical clustering with the names and arguments of scipy.cluster.hierarchy, computed in native code"""
from __future__ import annotations
import math
import warnings
from bisect import insort_left

import vectorphile.numpy as np
from vectorphile._core import _vp_sci as _S
from vectorphile.scipy._base import public
from vectorphile.spatial import distance as _D

_METHODS = {'single': 0, 'complete': 1, 'average': 2, 'centroid': 3, 'median': 4, 'ward': 5, 'weighted': 6}


class ClusterWarning(UserWarning): pass


def _c(x): return np.ascontiguousarray(np.asarray(x, 'float64'))
def _condensed(y, metric):
    """Distances from what the caller gave: distances already, or one observation in each row"""
    y = _c(y)
    if y.ndim == 1: _D.is_valid_y(y, throw=True, name='y'); y = y.copy()
    elif y.ndim == 2:
        if y.shape[0] == y.shape[1] and np.allclose(np.diagonal(y), 0) and (y >= 0).all() and np.allclose(y, y.T):
            warnings.warn('The symmetric non-negative hollow observation matrix looks suspiciously like an uncondensed distance matrix', ClusterWarning, stacklevel=4)
        y = _c(_D.pdist(y, metric))
    else: raise ValueError('`y` must be 1 or 2 dimensional.')
    if not np.isfinite(y).all(): raise ValueError('The condensed distance matrix must contain only finite values.')
    return y


def linkage(y, method='single', metric='euclidean', optimal_ordering=False):
    """The tree of clusters: row i joins clusters Z[i, 0] and Z[i, 1] at the height Z[i, 2] into cluster n + i of Z[i, 3] observations"""
    if method not in _METHODS: raise ValueError(f'Invalid method: {method}')
    if method in ('centroid', 'median', 'ward') and metric != 'euclidean' and np.ndim(y) == 2: raise ValueError(f'`method={method}` requires the distance metric to be Euclidean')
    d = _condensed(y, metric); n = int(_D.num_obs_y(d)); Z = np.zeros((n - 1, 4)); keep = d.copy() if optimal_ordering else None
    _S.linkage(n, d, _METHODS[method], Z)
    if optimal_ordering: _S.hier(6, n, Z, keep, np.zeros(1), 0.0)
    return Z


def single(y): return linkage(y, 'single')
def complete(y): return linkage(y, 'complete')
def average(y): return linkage(y, 'average')
def weighted(y): return linkage(y, 'weighted')
def centroid(y): return linkage(y, 'centroid')
def median(y): return linkage(y, 'median')
def ward(y): return linkage(y, 'ward')


def optimal_leaf_ordering(Z, y, metric='euclidean'):
    """The same tree with its branches turned so that neighbouring leaves are as close as possible"""
    Z = _tree(Z).copy(); d = _condensed(y, metric)
    if _D.num_obs_y(d) != Z.shape[0] + 1: raise ValueError('Z and y must have the same number of observations')
    _S.hier(6, Z.shape[0] + 1, Z, d, np.zeros(1), 0.0); return Z


# ── checks ───────────────────────────────────────────────────────────────────

def _verdict(checks, throw, warning):
    for bad, text in checks:
        if bool(bad):
            if throw: raise ValueError(text)
            if warning: warnings.warn('scipy.cluster: ' + text, ClusterWarning, stacklevel=4)
            return False
    return True


def _shape(M, what, name, rows, throw, warning):
    n = f'{name!r} ' if name else ''; e = None
    if str(M.dtype) != 'float64': e = TypeError(f'{what} matrix {n}must contain doubles.')
    elif M.ndim != 2: e = ValueError(f'{what} matrix {n}must have shape=2 (i.e. be two-dimensional).')
    elif M.shape[1] != 4: e = ValueError(f'{what} matrix {n}must have 4 columns.')
    elif M.shape[0] < 1: e = ValueError(rows)
    if e is None: return True
    if throw: raise e
    if warning: warnings.warn(f'scipy.cluster: {e}', ClusterWarning, stacklevel=4)
    return False


def is_valid_linkage(Z, warning=False, throw=False, name=None):
    Z = np.asarray(Z); s = f'{name!r} ' if name else ''
    if not _shape(Z, 'Linkage', name, 'Linkage must be computed on at least two observations.', throw, warning): return False
    n = Z.shape[0]
    if n < 2: return True
    return _verdict([((Z[:, :2] < 0).any(), f'Linkage {s}contains negative indices.'), ((Z[:, 2] < 0).any(), f'Linkage {s}contains negative distances.'),
                     ((Z[:, 3] < 0).any(), f'Linkage {s}contains negative counts.'), ((Z[:, 3] > n + 1).any(), f'Linkage {s}contains excessive observations in a cluster'),
                     ((Z[:, :2].max(axis=1) >= np.arange(n + 1, 2 * n + 1)).any(), f'Linkage {s}uses non-singleton cluster before it is formed.'),
                     (len(np.unique(Z[:, :2])) < 2 * n, f'Linkage {s}uses the same cluster more than once.')], throw, warning)


def is_valid_im(R, warning=False, throw=False, name=None):
    R = np.asarray(R); s = f'{name!r} ' if name else ''
    if not _shape(R, 'Inconsistency', name, f'Inconsistency matrix {s}must have at least one row.', throw, warning): return False
    return _verdict([((R[:, i] < 0).any(), f'Inconsistency matrix {s}contains negative link {w}.') for i, w in enumerate(('height means', 'height standard deviations', 'counts'))], throw, warning)


def _tree(Z, name='Z'):
    Z = np.asarray(Z)
    if Z.dtype.kind in 'iu' or str(Z.dtype) == 'float32': Z = Z.astype('float64')
    is_valid_linkage(Z, throw=True, name=name); return np.ascontiguousarray(Z)


def _incons(R): R = _c(R); is_valid_im(R, throw=True, name='R'); return R
def num_obs_linkage(Z): return _tree(Z).shape[0] + 1
def is_monotonic(Z): Z = _tree(Z); return bool((Z[1:, 2] >= Z[:-1, 2]).all())
def correspond(Z, Y): Z = _tree(Z); Y = np.asarray(Y); _D.is_valid_y(Y, throw=True); return bool(_D.num_obs_y(Y) == Z.shape[0] + 1)


# ── what follows from the tree ───────────────────────────────────────────────

def _hier(op, Z, given, size, t=0.0): out = np.zeros(size); return out, _S.hier(op, Z.shape[0] + 1, Z, given, out, float(t))
_NONE = np.zeros(1)


def leaves_list(Z): Z = _tree(Z); return _hier(0, Z, _NONE, Z.shape[0] + 1)[0].astype('int32')


def cophenet(Z, Y=None):
    """The height at which each pair of observations is first in one cluster; with distances Y, their correlation too"""
    Z = _tree(Z); n = Z.shape[0] + 1; c = _hier(1, Z, _NONE, n * (n - 1) // 2)[0]
    if Y is None: return c
    Y = _c(Y); _D.is_valid_y(Y, throw=True, name='Y'); a, b = Y - Y.mean(), c - c.mean()
    return (a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()), c


def inconsistent(Z, d=2):
    """For every join: mean and deviation of the heights up to d levels below, how many there are, and how far this one stands out"""
    Z = _tree(Z)
    if d != math.floor(d) or d < 0: raise ValueError('The second argument d must be a nonnegative integer value.')
    return _hier(2, Z, _NONE, (Z.shape[0], 4), d)[0]


def _largest(Z, v): return _hier(3, Z, np.ascontiguousarray(v), Z.shape[0])[0]
def maxdists(Z): Z = _tree(Z); return _largest(Z, Z[:, 2])


def maxRstat(Z, R, i):
    Z = _tree(Z); R = _incons(R)
    if not isinstance(i, int): raise TypeError('The third argument must be an integer.')
    if i < 0 or i > 3: raise ValueError('i must be an integer between 0 and 3 inclusive.')
    if Z.shape[0] != R.shape[0]: raise ValueError('The inconsistency matrix and linkage matrix each have a different number of rows.')
    return _largest(Z, R[:, i])


def maxinconsts(Z, R): return maxRstat(Z, R, 3)


def _cut(Z, crit, t): out, _ = _hier(4, Z, np.ascontiguousarray(crit), Z.shape[0] + 1, t); return out.astype('int32')


def _at_most(Z, crit, k):
    """The lowest threshold that leaves at most k flat clusters"""
    values = np.unique(crit); lo, hi = 0, len(values) - 1; n = Z.shape[0] + 1
    if k < 1: raise ValueError('the number of clusters must be at least 1')
    if k >= n: return np.arange(1, n + 1).astype('int32')
    while lo < hi:
        m = (lo + hi) // 2
        if _hier(4, Z, crit, n, values[m])[1] > k: lo = m + 1
        else: hi = m
    return _cut(Z, crit, values[lo])


def fcluster(Z, t, criterion='inconsistent', depth=2, R=None, monocrit=None):
    """Flat clusters: the number of its cluster for every observation"""
    Z = _tree(Z)
    if criterion == 'distance': return _cut(Z, maxdists(Z), t)
    if criterion == 'inconsistent': return _cut(Z, maxinconsts(Z, inconsistent(Z, depth) if R is None else R), t)
    if criterion == 'maxclust': return _at_most(Z, maxdists(Z), t)
    if criterion in ('monocrit', 'maxclust_monocrit'):
        m = _c(monocrit)
        if m.shape != (Z.shape[0],): raise ValueError('monocrit must hold one value for each row of Z')
        return _cut(Z, m, t) if criterion == 'monocrit' else _at_most(Z, m, int(t))
    raise ValueError(f'Invalid cluster formation criterion: {criterion}')


def fclusterdata(X, t, criterion='inconsistent', metric='euclidean', depth=2, method='single', R=None):
    X = _c(X)
    if X.ndim != 2: raise TypeError('The observation matrix X must be an n by m array.')
    return fcluster(linkage(_D.pdist(X, metric), method), t, criterion, depth, R)


def leaders(Z, T):
    """The node of the tree that stands for each flat cluster, and the cluster's number"""
    Z = _tree(Z); T = np.asarray(T); n = Z.shape[0] + 1
    if str(T.dtype) != 'int32': raise TypeError('T must be a 1-D array of dtype int32.')
    if T.shape[0] != n: raise ValueError('Mismatch: len(T)!=Z.shape[0] + 1.')
    k = len(np.unique(T)); out, c = _hier(5, Z, _c(T), 2 * n, k)
    if c < 0: raise ValueError(f'T is not a valid assignment vector. Error found when examining linkage node {-1 - c} (< 2n-1).')
    out = out.reshape(-1, 2)[:k].astype('int32'); return out[:, 0].copy(), out[:, 1].copy()


def is_isomorphic(T1, T2):
    """Whether two flat clusterings differ in the numbers of the clusters only"""
    a, b = np.asarray(T1), np.asarray(T2)
    if a.ndim != 1: raise ValueError('T1 must be one-dimensional.')
    if b.ndim != 1: raise ValueError('T2 must be one-dimensional.')
    if a.shape != b.shape: raise ValueError('T1 and T2 must have the same number of elements.')
    pairs = set(zip(a.tolist(), b.tolist())); return len(pairs) == len({p for p, _ in pairs}) == len({q for _, q in pairs})


def from_mlab_linkage(Z):
    Z = _c(Z)
    if Z.shape in ((), (0,)): return Z.copy()
    if Z.ndim != 2: raise ValueError('The linkage array must be rectangular.')
    n = Z.shape[0]
    if n == 0: return Z.copy()
    if Z[:, :2].min() != 1.0 and Z[:, :2].max() != 2 * n: raise ValueError('The format of the indices is not 1..N')
    size = [1.0] * (n + 1)
    for a, b in (Z[:, :2] - 1).astype('int64').tolist(): size.append(size[a] + size[b])
    return np.concatenate([Z[:, :2] - 1.0, Z[:, 2:], np.asarray(size[n + 1:])[:, None]], axis=1)


def to_mlab_linkage(Z):
    Z = _c(Z)
    if Z.shape in ((), (0,)): return Z.copy()
    Z = _tree(Z); return np.concatenate([Z[:, :2] + 1.0, Z[:, 2:3]], axis=1)


# ── the tree as objects ──────────────────────────────────────────────────────

class ClusterNode:
    """A cluster: its number, the two clusters it was made of (None for an observation), the height of the join and its size"""

    def __init__(self, id, left=None, right=None, dist=0.0, count=1):
        if id < 0: raise ValueError('The id must be non-negative.')
        if dist < 0: raise ValueError('The distance must be non-negative.')
        if (left is None) != (right is None): raise ValueError('Only full or proper binary trees are permitted.  This node has one child.')
        if count < 1: raise ValueError('A cluster must contain at least one original observation.')
        self.id, self.left, self.right, self.dist = id, left, right, dist; self.count = count if left is None else left.count + right.count

    def _of(self, node):
        if not isinstance(node, ClusterNode): raise ValueError(f"Can't compare ClusterNode to type {type(node)}")
        return node.dist
    def __lt__(self, node): return self.dist < self._of(node)
    def __gt__(self, node): return self.dist > self._of(node)
    def __eq__(self, node): return self.dist == self._of(node)
    __hash__ = None
    def get_id(self): return self.id
    def get_count(self): return self.count
    def get_left(self): return self.left
    def get_right(self): return self.right
    def is_leaf(self): return self.left is None

    def pre_order(self, func=lambda x: x.id):
        out, todo = [], [self]
        while todo:
            n = todo.pop()
            if n.left is None: out.append(func(n))
            else: todo += (n.right, n.left)
        return out


def to_tree(Z, rd=False):
    """The root of the tree as ClusterNode; with rd also the list of all nodes"""
    Z = _tree(Z); n = Z.shape[0] + 1; d = [ClusterNode(i) for i in range(n)]
    for i, (a, b, h, c) in enumerate(Z.tolist()):
        for v in (a, b):
            if v >= i + n: raise ValueError(f'Corrupt matrix Z. Index to derivative cluster is used before it is formed. See row {i}')
        d.append(ClusterNode(i + n, d[int(a)], d[int(b)], h))
        if c != d[-1].count: raise ValueError(f'Corrupt matrix Z. The count Z[{i},3] is incorrect.')
    return (d[-1], d) if rd else d[-1]


def cut_tree(Z, n_clusters=None, height=None):
    """The number of each observation's cluster when the tree is cut into n_clusters or at a height, one column for each cut"""
    n = num_obs_linkage(Z); nodes, todo = [], [to_tree(Z)]
    while todo:
        q = todo.pop(0)
        if q.left is not None: insort_left(nodes, q); todo += (q.right, q.left)
    if height is not None and n_clusters is not None: raise ValueError('At least one of either height or n_clusters must be None')
    if height is not None: cols = np.searchsorted(np.asarray([x.dist for x in nodes]), np.asarray(height))
    elif n_clusters is not None: cols = n - np.searchsorted(np.arange(n), np.asarray(n_clusters))
    else: cols = np.arange(n)
    cols = np.atleast_1d(cols).tolist(); out = np.zeros((len(cols), n), 'int64'); now = np.arange(n)
    for i in range(n):
        if i:
            at = np.asarray(nodes[i - 1].pre_order()); part = now[at]; now = now.copy(); now[at] = part.min(); now[now > part.max()] -= 1
        for j, c in enumerate(cols):
            if c == i: out[j] = now
    return out.T


class DisjointSet:
    """Sets without common elements that can be joined quickly"""

    def __init__(self, elements=None):
        self._up, self._size, self._next, self._order = {}, {}, {}, {}; self.n_subsets = 0
        for x in elements or (): self.add(x)
    def __iter__(self): return iter(self._up)
    def __len__(self): return len(self._up)
    def __contains__(self, x): return x in self._up

    def __getitem__(self, x):
        if x not in self._up: raise KeyError(x)
        up = self._up
        while up[x] != x: up[x] = up[up[x]]; x = up[x]
        return x

    def add(self, x):
        if x in self._up: return
        self._up[x] = self._next[x] = x; self._size[x] = 1; self._order[x] = len(self._order); self.n_subsets += 1

    def merge(self, x, y):
        a, b = self[x], self[y]
        if a == b: return False
        if self._size[a] < self._size[b] or self._size[a] == self._size[b] and self._order[a] > self._order[b]: a, b = b, a
        self._up[b] = a; self._size[a] += self._size[b]; self._next[a], self._next[b] = self._next[b], self._next[a]; self.n_subsets -= 1; return True

    def connected(self, x, y): return self[x] == self[y]

    def subset(self, x):
        if x not in self._up: raise KeyError(x)
        out = [x]; y = self._next[x]
        while y != x: out.append(y); y = self._next[y]
        return set(out)
    def subset_size(self, x): return self._size[self[x]]

    def subsets(self):
        out, seen = [], set()
        for x in self._up:
            if x not in seen: s = self.subset(x); out.append(s); seen |= s
        return out


# ── drawing ──────────────────────────────────────────────────────────────────

_PALETTE = ['C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'C7', 'C8', 'C9']
_palette = list(_PALETTE)


def set_link_color_palette(palette):
    """The colours of the clusters below the threshold in dendrogram (None: the usual ones)"""
    global _palette
    if palette is None: palette = _PALETTE
    elif not isinstance(palette, (list, tuple)): raise TypeError('palette must be a list or tuple')
    if not all(isinstance(p, str) for p in palette): raise TypeError('all palette list elements must be color strings')
    _palette = list(palette)


def dendrogram(Z, p=30, truncate_mode=None, color_threshold=None, get_leaves=True, orientation='top', labels=None, count_sort=False, distance_sort=False, show_leaf_counts=True,
               no_plot=False, no_labels=False, leaf_font_size=None, leaf_rotation=None, leaf_label_func=None, show_contracted=False, link_color_func=None, ax=None, above_threshold_color='C0'):
    """The lines, colours and leaves of the drawing of a tree; drawn with matplotlib unless no_plot is set"""
    if orientation not in ('top', 'left', 'bottom', 'right'): raise ValueError("orientation must be one of 'top', 'left', 'bottom', or 'right'")
    Z = _tree(Z); n = Z.shape[0] + 1; rows = Z.tolist()
    if labels is not None and len(labels) != n: raise ValueError('Dimensions of Z and labels must be consistent.')
    if not isinstance(p, (int, float)): raise TypeError('The second argument must be a number')
    if truncate_mode not in ('lastp', 'mtica', 'level', 'none', None): raise ValueError('Invalid truncation mode.')
    p = int(p)
    if truncate_mode == 'lastp' and (p > n or p == 0): p = n
    if truncate_mode == 'mtica': truncate_mode = 'level'
    if truncate_mode == 'level' and p <= 0: p = math.inf
    if color_threshold is None or color_threshold == 'default': color_threshold = max(r[2] for r in rows) * 0.7
    icoord, dcoord, colours, ivl, lvs = [], [], [], [], [] if get_leaves else None; marks = [] if show_contracted else None
    now, below, x = 0, False, 0.0; pos, high = {}, {}

    def children(i):
        a, b = int(rows[i - n][0]), int(rows[i - n][1]); size = [rows[v - n][3] if v >= n else 1 for v in (a, b)]; dist = [rows[v - n][2] if v >= n else 0.0 for v in (a, b)]
        for how, v in ((count_sort, size), (distance_sort, dist)):
            if how == 'ascending' or how is True: return (b, a) if v[0] > v[1] else (a, b)
            if how == 'descending': return (a, b) if v[0] > v[1] else (b, a)
        return a, b

    def leaf(i):
        nonlocal x
        if lvs is not None: lvs.append(i)
        if leaf_label_func: ivl.append(leaf_label_func(i))
        elif i >= n: ivl.append(f'({int(rows[i - n][3])})' if show_leaf_counts else '')
        else: ivl.append(labels[i] if labels is not None else str(i))
        pos[i] = x + 5.0; high[i] = 0.0
        if i >= n and marks is not None:
            todo = [int(rows[i - n][1]), int(rows[i - n][0])]
            while todo:
                j = todo.pop()
                if j >= n: marks.append((x + 5.0, rows[j - n][2])); todo += (int(rows[j - n][1]), int(rows[j - n][0]))
        x += 10.0

    todo = [(2 * n - 2, 0, 0)]                                # node, level, what to do: 0 open it, 1 its left part is done, 2 both are
    while todo:
        i, level, step = todo.pop()
        if step == 0 and (i < n or truncate_mode == 'lastp' and i < 2 * n - p or truncate_mode == 'level' and i > n and level > p): leaf(i); continue
        a, b = children(i); h = rows[i - n][2]
        if step == 0: todo += ((i, level, 1), (a, level + 1, 0))
        elif step == 1:
            if h >= color_threshold or color_threshold <= 0:
                if below: now = (now + 1) % len(_palette)
                below = False; high[i] = above_threshold_color
            else: below = True; high[i] = _palette[now]
            todo += ((i, level, 2), (b, level + 1, 0))
        else:
            c = high[i]
            if link_color_func is not None:
                c = link_color_func(i)
                if not isinstance(c, str): raise TypeError('link_color_func must return a matplotlib color string!')
            icoord.append([pos[a], pos[a], pos[b], pos[b]]); dcoord.append([high[a], h, h, high[b]]); colours.append(c); pos[i] = (pos[a] + pos[b]) / 2; high[i] = h
    out = {'icoord': icoord, 'dcoord': dcoord, 'ivl': ivl, 'leaves': lvs, 'color_list': colours}
    if not no_plot: _draw(out, max(r[2] for r in rows), orientation, no_labels, leaf_font_size, leaf_rotation, marks, ax)
    if lvs is not None:
        of = [None] * len(lvs)
        for xs, ys, c in zip(icoord, dcoord, colours):
            for u, v in zip(xs, ys):
                if v == 0.0 and u % 5 == 0 and u % 2 == 1: of[(int(u) - 5) // 10] = c
        out['leaves_color_list'] = of
    return out


def _draw(r, top, orientation, no_labels, size, rotation, marks, ax):
    try:
        from matplotlib import pyplot
        from matplotlib.collections import LineCollection
        from matplotlib.patches import Ellipse
    except ImportError as e: raise ImportError('Drawing the dendrogram needs matplotlib. Use no_plot=True to only calculate it.') from e
    ax = pyplot.gca() if ax is None else ax; k = len(r['ivl']); wide, tall = k * 10, top * 1.05; side = orientation in ('left', 'right')
    lines = [list(zip(ys, xs) if side else zip(xs, ys)) for xs, ys in zip(r['icoord'], r['dcoord'])]; ax.add_collection(LineCollection(lines, colors=r['color_list']))
    (ax.set_ylim if side else ax.set_xlim)(0, wide); lim = (tall, 0) if orientation in ('left', 'bottom') else (0, tall); (ax.set_xlim if side else ax.set_ylim)(*lim)
    axis = ax.yaxis if side else ax.xaxis; axis.set_ticks_position({'top': 'bottom', 'bottom': 'top', 'left': 'right', 'right': 'left'}[orientation])
    if no_labels: axis.set_ticks([])
    else:
        axis.set_ticks([5 + 10 * i for i in range(k)], labels=r['ivl'], size=size or next(s for m, s in ((20, 12), (30, 10), (50, 8), (85, 6), (math.inf, 5)) if k <= m),
                       rotation=rotation if rotation is not None else 0 if side or k <= 20 else 45 if k <= 40 else 90)
        axis.set_tick_params(length=0)
    for u, v in marks or (): ax.add_artist(Ellipse((v, u) if side else (u, v), width=tall / 100 if side else 1.0, height=1.0 if side else tall / 100, alpha=0.5, facecolor='k'))


__all__ = public(globals())
