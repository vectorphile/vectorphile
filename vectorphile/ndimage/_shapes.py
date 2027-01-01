"""Morphology, labels, measurements and distances"""
from __future__ import annotations
import builtins as _b
import heapq
import math

import vectorphile.numpy as np
from vectorphile._core import _vp_sci as _S
from vectorphile.ndimage._filters import _axes, _extreme, _f, _full, _give, _i, _near, _seq, _spread


def generate_binary_structure(rank, connectivity):
    if connectivity < 1: connectivity = 1
    if rank < 1: return np.asarray(True, dtype=bool)
    r = np.zeros((3,) * rank)
    for d in range(rank): r = r + np.abs(np.arange(3).astype('float64') - 1).reshape((3,) + (1,) * (rank - 1 - d))
    return r <= connectivity
def iterate_structure(structure, iterations, origin=None):
    s = np.asarray(structure).astype(bool)
    if iterations < 2: return s.copy()
    k = iterations - 1; sh = tuple(n + k * (n - 1) for n in s.shape); out = np.zeros(sh, dtype=bool); out[tuple(slice(k * (n // 2), k * (n // 2) + n) for n in s.shape)] = s; out = binary_dilation(out, s, iterations=k)
    return out if origin is None else (out, [iterations * o for o in _seq(origin, s.ndim)])


def _binary(input, structure, iterations, mask, output, border, origin, axes, grow):
    a = np.asarray(input)
    if a.dtype.kind == 'c': raise TypeError('Complex type not supported')
    ax = _axes(axes, a.ndim); n = len(ax); s = generate_binary_structure(n, 1) if structure is None else np.asarray(structure).astype(bool); o = [int(v) for v in _seq(origin, n)]
    if s.ndim != n: raise RuntimeError('structure and input must have same dimensionality')
    if not s.size: raise RuntimeError('structure must not be empty')
    if grow: s = s[(slice(None, None, -1),) * n]; o = [-v - (m % 2 == 0) for v, m in zip(o, s.shape)]
    x = (_f(a) != 0).astype('float64'); s = _full(s, ax, a.ndim); o = _spread(o, ax, a.ndim); k = int(s.sum()); keep = None if mask is None else np.asarray(mask).astype(bool); first = x; i = 0
    while a.size and k:
        y = _near(x, s, o, ['constant'] * a.ndim, 1.0 if border else 0.0, k - 1 if grow else 0)
        if keep is not None: y = np.where(keep, y, first)
        i += 1; same = iterations < 1 and bool((y == x).all()); x = y
        if same or i == iterations: break
    r = x != 0
    if output is None: return r
    if hasattr(output, 'shape'): output[...] = r; return output
    return r.astype(output)
def binary_erosion(input, structure=None, iterations=1, mask=None, output=None, border_value=0, origin=0, brute_force=False, *, axes=None): return _binary(input, structure, iterations, mask, output, border_value, origin, axes, False)
def binary_dilation(input, structure=None, iterations=1, mask=None, output=None, border_value=0, origin=0, brute_force=False, *, axes=None): return _binary(input, structure, iterations, mask, output, border_value, origin, axes, True)
def binary_opening(input, structure=None, iterations=1, output=None, origin=0, mask=None, border_value=0, brute_force=False, *, axes=None): return binary_dilation(binary_erosion(input, structure, iterations, mask, None, border_value, origin, axes=axes), structure, iterations, mask, output, border_value, origin, axes=axes)
def binary_closing(input, structure=None, iterations=1, output=None, origin=0, mask=None, border_value=0, brute_force=False, *, axes=None): return binary_erosion(binary_dilation(input, structure, iterations, mask, None, border_value, origin, axes=axes), structure, iterations, mask, output, border_value, origin, axes=axes)
def binary_propagation(input, structure=None, mask=None, output=None, border_value=0, origin=0, *, axes=None): return binary_dilation(input, structure, -1, mask, output, border_value, origin, axes=axes)
def binary_hit_or_miss(input, structure1=None, structure2=None, output=None, origin1=0, origin2=None, *, axes=None):
    a = np.asarray(input); s = generate_binary_structure(len(_axes(axes, a.ndim)), 1) if structure1 is None else np.asarray(structure1).astype(bool); t = ~s if structure2 is None else structure2
    r = binary_erosion(a, s, 1, None, None, 0, origin1, axes=axes) & ~binary_dilation(a, np.asarray(t).astype(bool)[(slice(None, None, -1),) * s.ndim], 1, None, None, 0, [-o - (m % 2 == 0) for o, m in zip(_seq(origin1 if origin2 is None else origin2, s.ndim), np.asarray(t).shape)], axes=axes); return _out(r, output)
def _out(r, output):
    if output is None: return r
    if hasattr(output, 'shape'): output[...] = r; return output
    return r.astype(output)
def binary_fill_holes(input, structure=None, output=None, origin=0, *, axes=None):
    m = ~(np.asarray(input) != 0); return _out(~binary_dilation(np.zeros(m.shape, dtype=bool), structure, -1, m, None, 1, origin, axes=axes), output)


def grey_erosion(input, size=None, footprint=None, structure=None, output=None, mode='reflect', cval=0.0, origin=0, *, axes=None):
    if size is None and footprint is None and structure is None: raise ValueError('size, footprint, or structure must be specified')
    return _extreme(input, size, footprint, structure, output, mode, cval, origin, False, axes)
def grey_dilation(input, size=None, footprint=None, structure=None, output=None, mode='reflect', cval=0.0, origin=0, *, axes=None):
    if size is None and footprint is None and structure is None: raise ValueError('size, footprint, or structure must be specified')
    n = len(_axes(axes, np.ndim(input))); flip = lambda s: None if s is None else np.asarray(s)[(slice(None, None, -1),) * np.ndim(s)].copy(); s, f = flip(structure), flip(footprint); sh = s.shape if s is not None else f.shape if f is not None else _seq(size, n); return _extreme(input, size, f, s, output, mode, cval, [-o - (m % 2 == 0) for o, m in zip(_seq(origin, n), sh)], True, axes)
def grey_opening(input, size=None, footprint=None, structure=None, output=None, mode='reflect', cval=0.0, origin=0, *, axes=None): t = (size, footprint, structure); return grey_dilation(grey_erosion(input, *t, None, mode, cval, origin, axes=axes), *t, output, mode, cval, origin, axes=axes)
def grey_closing(input, size=None, footprint=None, structure=None, output=None, mode='reflect', cval=0.0, origin=0, *, axes=None): t = (size, footprint, structure); return grey_erosion(grey_dilation(input, *t, None, mode, cval, origin, axes=axes), *t, output, mode, cval, origin, axes=axes)
def _less(p, q, output, a):
    r = p ^ q if p.dtype.kind == 'b' and q.dtype.kind == 'b' else p - q
    return r if output is None else _give(_f(r), output, a)
def morphological_gradient(input, size=None, footprint=None, structure=None, output=None, mode='reflect', cval=0.0, origin=0, *, axes=None): a = np.asarray(input); t = (size, footprint, structure, None, mode, cval, origin); return _less(grey_dilation(a, *t, axes=axes), grey_erosion(a, *t, axes=axes), output, a)
def morphological_laplace(input, size=None, footprint=None, structure=None, output=None, mode='reflect', cval=0.0, origin=0, *, axes=None): a = np.asarray(input); t = (size, footprint, structure, None, mode, cval, origin); r = grey_dilation(a, *t, axes=axes) + grey_erosion(a, *t, axes=axes) - a - a; return r if output is None else _give(_f(r), output, a)
def white_tophat(input, size=None, footprint=None, structure=None, output=None, mode='reflect', cval=0.0, origin=0, *, axes=None): a = np.asarray(input); return _less(a, grey_opening(a, size, footprint, structure, None, mode, cval, origin, axes=axes), output, a)
def black_tophat(input, size=None, footprint=None, structure=None, output=None, mode='reflect', cval=0.0, origin=0, *, axes=None): a = np.asarray(input); return _less(grey_closing(a, size, footprint, structure, None, mode, cval, origin, axes=axes), a, output, a)


def label(input, structure=None, output=None):
    """Number the connected groups of nonzero elements: (labels, how many)"""
    a = np.asarray(input)
    if a.dtype.kind == 'c': raise TypeError('Complex type not supported')
    s = generate_binary_structure(a.ndim, 1) if structure is None else np.asarray(structure).astype(bool)
    if s.ndim != a.ndim: raise RuntimeError('structure and input must have equal rank')
    if any(n != 3 for n in s.shape): raise ValueError('structure dimensions must be equal to 3')
    if not bool((s == s[(slice(None, None, -1),) * s.ndim]).all()): raise ValueError('Input structure must be centrosymmetric')
    d = np.ascontiguousarray(np.stack([v.astype('int64') - 1 for v in np.nonzero(s)], axis=1)) if a.ndim else np.zeros((1, 1), dtype='int64'); y = np.zeros(a.shape, dtype='int64'); n = _S.label(a.ndim, _i(a.shape), np.ascontiguousarray((a != 0).astype('float64')), d.shape[0], d, y) if a.size else 0
    if hasattr(output, 'shape'): output[...] = y; return n
    return y.astype(output or 'int32'), n
def find_objects(input, max_label=0):
    """the smallest box around each label, as slices"""
    a = np.asarray(input)
    if a.dtype.kind not in 'iu': raise TypeError('input must be of integer type')
    m = max_label or (int(a.max()) if a.size else 0); at = np.nonzero(a > 0); v = a[at].tolist(); out = [None] * m
    if not v: return out
    o = np.argsort(np.asarray(v), kind='stable'); s = np.asarray(v)[o]; cut = [0, *(np.nonzero(s[1:] != s[:-1])[0] + 1).tolist(), len(v)]; S = s.tolist(); at = [q[o] for q in at]
    for i, j in zip(cut, cut[1:]):
        if S[i] <= m: out[S[i] - 1] = tuple(slice(int(q[i:j].min()), int(q[i:j].max()) + 1) for q in at)
    return out
def value_indices(arr, *, ignore_value=None):
    a = np.asarray(arr); f = a.reshape(-1); o = np.argsort(f, kind='stable'); s = f[o]; cut = [0, *(np.nonzero(s[1:] != s[:-1])[0] + 1).tolist(), f.size] if f.size else [0]; return {v: np.unravel_index(o[i:j], a.shape) for i, j in zip(cut, cut[1:]) for v in [int(s[i])] if v != ignore_value}


def _groups(input, labels, index):
    """(values, one list of positions for each index, whether a single result is wanted)"""
    a = np.asarray(input); f = a.reshape(-1); one = index is None or np.ndim(index) == 0
    if labels is None:
        if index is not None: raise ValueError('index given, but labels is None') if not one else ValueError('index given, but labels is None')
        return f, [np.arange(f.size)], True
    l = np.broadcast_to(np.asarray(labels), a.shape).reshape(-1)
    if index is None: return f, [np.nonzero(l > 0)[0]], True
    o = np.argsort(l, kind='stable'); s = l[o]; I = np.asarray(index).reshape(-1); lo, hi = np.searchsorted(s, I, side='left').tolist(), np.searchsorted(s, I, side='right').tolist(); return f, [o[p:q] for p, q in zip(lo, hi)], one
def _measure(input, labels, index, g, empty=0.0):
    f, G, one = _groups(input, labels, index); r = [g(f[i]) if i.size else empty for i in G]
    if one: return r[0]
    return np.asarray(r).reshape(np.asarray(index).shape)
def _py(v): return v.item() if hasattr(v, 'item') else v
def _sum(v): return _py(v.astype('float64').sum()) if v.dtype.kind != 'c' else _py(v.sum())
def sum_labels(input, labels=None, index=None):
    if labels is not None and index is not None and np.ndim(index): return _tally(input, labels, index)[1]
    return _measure(input, labels, index, _sum)
def _tally(input, labels, index):
    """counts and sums of many labels at once"""
    a = np.asarray(input); l = np.broadcast_to(np.asarray(labels), a.shape).reshape(-1).astype('int64'); I = np.asarray(index).astype('int64'); lo = min(int(l.min()), 0); n = int(l.max()) - lo + 1; j = I - lo; ok = (j >= 0) & (j < n); j = np.where(ok, j, 0); w = _f(a).reshape(-1); c, s = np.bincount(l - lo, minlength=n).astype('float64'), np.bincount(l - lo, weights=w, minlength=n); return np.where(ok, c[j], 0.0), np.where(ok, s[j], 0.0)
sum = sum_labels
def mean(input, labels=None, index=None):
    if labels is not None and index is not None and np.ndim(index): c, s = _tally(input, labels, index); return np.where(c > 0, s / np.where(c > 0, c, 1.0), math.nan)
    return _measure(input, labels, index, lambda v: _sum(v) / v.size, math.nan)
def variance(input, labels=None, index=None): return _measure(input, labels, index, lambda v: float(v.astype('float64').var()), math.nan)
def standard_deviation(input, labels=None, index=None): return _measure(input, labels, index, lambda v: float(v.astype('float64').std()), math.nan)
def median(input, labels=None, index=None): return _measure(input, labels, index, lambda v: float(np.median(v.astype('float64'))), math.nan)
def minimum(input, labels=None, index=None): return _measure(input, labels, index, lambda v: _py(v.min()), 0)
def maximum(input, labels=None, index=None): return _measure(input, labels, index, lambda v: _py(v.max()), 0)
def _where(input, labels, index, g):
    a = np.asarray(input); f, G, one = _groups(a, labels, index); r = []
    for i in G: r.append(tuple(int(q) for q in np.unravel_index(int(i[int(g(f[i]))]), a.shape)) if i.size else (0,) * a.ndim)
    return r[0] if one else r
def minimum_position(input, labels=None, index=None): return _where(input, labels, index, np.argmin)
def maximum_position(input, labels=None, index=None): return _where(input, labels, index, np.argmax if labels is None else lambda v: v.size - 1 - int(np.argmax(v[::-1])))
def extrema(input, labels=None, index=None): return minimum(input, labels, index), maximum(input, labels, index), minimum_position(input, labels, index), maximum_position(input, labels, index)
def center_of_mass(input, labels=None, index=None):
    a = _f(input); t = sum_labels(a, labels, index); r = []
    for d in range(a.ndim): sh = [1] * a.ndim; sh[d] = a.shape[d]; r.append(sum_labels(a * np.arange(a.shape[d]).reshape(tuple(sh)), labels, index))
    if np.ndim(t) == 0: return tuple(v / t if t else math.nan for v in r)
    return list(zip(*((v / t).tolist() for v in r)))
def histogram(input, min, max, bins, labels=None, index=None):
    f, G, one = _groups(input, labels, index); r = [np.histogram(f[i].astype('float64'), bins, (min, max))[0] if i.size else np.zeros(bins if isinstance(bins, int) else len(bins) - 1, dtype='int64') for i in G]; return r[0] if one else np.stack(r)
def labeled_comprehension(input, labels, index, func, out_dtype, default, pass_positions=False):
    f, G, one = _groups(input, labels, index); r = [(func(f[i], i) if pass_positions else func(f[i])) if i.size else default for i in G]; return np.asarray(r[0], dtype=out_dtype).item() if one else np.asarray([_py(v) for v in r], dtype=out_dtype).reshape(np.asarray(index).shape)


def distance_transform_edt(input, sampling=None, return_distances=True, return_indices=False, distances=None, indices=None):
    """Exact distance of every nonzero element to the nearest zero"""
    a = np.atleast_1d(np.asarray(input)); f = np.where(a != 0, math.inf, 0.0); idx = np.arange(a.size).astype('int64').reshape(a.shape).copy(); f = np.ascontiguousarray(f); _S.edt(a.ndim, _i(a.shape), np.asarray([float(s) for s in _seq(1.0 if sampling is None else sampling, a.ndim)]), f, idx); return _distances(np.sqrt(f), idx, a.shape, return_distances, return_indices, distances, indices)
def _distances(d, idx, shape, want, windices, od, oi):
    if od is not None: od[...] = d
    ft = None
    if windices or oi is not None:
        ft = np.stack([q.reshape(shape) for q in np.unravel_index(idx.reshape(-1), shape)]).astype('int32')
        if oi is not None: oi[...] = ft
    r = ([d] if want and od is None else []) + ([ft] if windices and oi is None else []); return None if not r else r[0] if len(r) == 1 else tuple(r)
def distance_transform_cdt(input, metric='chessboard', return_distances=True, return_indices=False, distances=None, indices=None):
    """Distance in steps: 'taxicab' (along the axes) or 'chessboard' (diagonals too)"""
    a = np.asarray(input); m = {'cityblock': 'taxicab', 'manhattan': 'taxicab'}.get(metric, metric) if isinstance(metric, str) else metric
    if not isinstance(m, str): s = np.asarray(m).astype(bool); m = 'taxicab' if int(s.sum()) == 2 * a.ndim + 1 else 'chessboard' if bool(s.all()) else None
    if m not in ('taxicab', 'chessboard'): raise ValueError('invalid metric provided')
    if return_indices or indices is not None: raise NotImplementedError('indices are available from distance_transform_edt only')
    x = (a != 0)
    if a.size and bool(x.all()): r = np.zeros(a.shape) - 1
    elif m == 'taxicab':
        r = np.where(x, float(_b.sum(a.shape) + 1), 0.0)
        for d in range(a.ndim): i = np.arange(a.shape[d]).astype('float64'); y = np.moveaxis(r, d, -1); y = np.minimum(np.minimum.accumulate(y - i, axis=-1) + i, np.minimum.accumulate((y + i)[..., ::-1], axis=-1)[..., ::-1] - i); r = np.moveaxis(y, -1, d)
    else:
        r = x.astype('float64'); y = r; box = np.ones((3,) * a.ndim, dtype=bool)
        while True:
            y = _near(y, box, [0] * a.ndim, ['constant'] * a.ndim, 1.0, 0)
            if not bool(y.any()): break
            r = r + y
    r = r.astype('int32')
    if distances is not None: distances[...] = r; return None
    return r
def distance_transform_bf(input, metric='euclidean', sampling=None, return_distances=True, return_indices=False, distances=None, indices=None):
    if metric == 'euclidean': return distance_transform_edt(input, sampling, return_distances, return_indices, distances, indices)
    return distance_transform_cdt(input, metric, return_distances, return_indices, distances, indices).astype('uint32')


def watershed_ift(input, markers, structure=None, output=None):
    """Flood from the markers, lowest difference first (image foresting transform)"""
    a, m = np.asarray(input), np.asarray(markers)
    if a.dtype.name not in ('uint8', 'uint16'): raise TypeError('only 8 and 16 unsigned inputs are supported')
    s = generate_binary_structure(a.ndim, 1) if structure is None else np.asarray(structure).astype(bool); D = [tuple(int(v) - 1 for v in t) for t in zip(*(q.tolist() for q in np.nonzero(s))) if any(int(v) != 1 for v in t)]; sh = a.shape; st = [1] * a.ndim
    for i in range(a.ndim - 2, -1, -1): st[i] = st[i + 1] * sh[i + 1]
    X, L = a.reshape(-1).tolist(), m.reshape(-1).tolist(); cost = [0 if v else 1 << 30 for v in L]; done = [False] * len(X); c = 0; H = []
    for i, v in enumerate(L):
        if v > 0: H.append((0, i, i))
        elif v < 0: H.append((0, len(X) + i, i))
    heapq.heapify(H); c = 2 * len(X)
    while H:
        w, _, i = heapq.heappop(H)
        if done[i] or w > cost[i]: continue
        done[i] = True; at = []; q = i
        for t in st: at.append(q // t); q %= t
        for d in D:
            j = 0
            for p, e, n, t in zip(at, d, sh, st):
                p += e
                if not 0 <= p < n: break
                j += p * t
            else:
                if not done[j]:
                    z = max(w, abs(X[i] - X[j]))
                    if z < cost[j]: cost[j] = z; L[j] = L[i]; c += 1; heapq.heappush(H, (z, c, j))
    return _out(np.asarray(L, dtype=m.dtype).reshape(sh), output)
