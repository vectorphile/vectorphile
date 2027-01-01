"""Peaks: finding them, their prominences and widths"""
from __future__ import annotations
import math
import warnings

import vectorphile.numpy as np
from vectorphile._core import _vp_sci as _S
from vectorphile.signal._filtering import _c, convolve


def _line(x):
    x = np.asarray(x)
    if x.ndim != 1: raise ValueError('`x` must be a 1-D array')
    return _c(x.astype('float64'))
def _idx(p):
    p = np.asarray(p)
    if p.size == 0: return np.zeros(0, dtype='int64')
    if p.ndim != 1: raise ValueError('`peaks` must be a 1-D array')
    if p.dtype.kind not in 'iu': raise TypeError('cannot safely cast `peaks` to integers')
    return _c(p.astype('int64'))
def _wlen(w):
    if w is None: return -1
    if not w > 1: raise ValueError(f'`wlen` must be larger than 1, was {w}')
    return math.ceil(w)
def _prom(x, p, wlen):
    k = p.size; a, l, r = np.zeros(k), np.zeros(k, dtype='int64'), np.zeros(k, dtype='int64')
    if k: _S.prominence(x.size, x, k, p, wlen, a, l, r)
    if bool((a == 0).any()): warnings.warn('some peaks have a prominence of 0', RuntimeWarning, stacklevel=3)
    return a, l, r
def _width(x, p, rel, prom, l, r):
    if rel < 0: raise ValueError('`rel_height` must be greater or equal to 0.0')
    if not p.shape == prom.shape == l.shape == r.shape: raise ValueError('arrays in `prominence_data` must have the same shape as `peaks`')
    if not p.size: return (np.zeros(0),) * 4
    h = _c(x[p] - prom * rel); a, b = l.astype('float64').copy(), r.astype('float64').copy(); _S.peakwidth(x.size, x, p.size, p, h, a, b); w = b - a
    if bool((w == 0).any()): warnings.warn('some peaks have a width of 0', RuntimeWarning, stacklevel=3)
    return w, h, a, b
def peak_prominences(x, peaks, wlen=None):
    """How far each peak stands out, and the feet it is measured from"""
    return _prom(_line(x), _idx(peaks), _wlen(wlen))
def peak_widths(x, peaks, rel_height=0.5, prominence_data=None, wlen=None):
    x, p = _line(x), _idx(peaks); a, l, r = _prom(x, p, _wlen(wlen)) if prominence_data is None else (np.asarray(v) for v in prominence_data); return _width(x, p, rel_height, np.asarray(a).astype('float64'), _c(l), _c(r))


def _bounds(v, x, p):
    """a minimum, a pair, or arrays with a value for every sample"""
    try: lo, hi = v if not (hasattr(v, 'ndim') and v.ndim == 1 and v.size != 2) else (v, None)
    except (TypeError, ValueError): lo, hi = v, None
    def pick(q):
        if hasattr(q, 'ndim') and q.ndim:
            if q.size != x.size: raise ValueError('array size of a border must match x')
            return q[p]
        return q
    return pick(lo), pick(hi)
def _within(v, lo, hi):
    k = np.ones(v.shape, dtype=bool)
    if lo is not None: k = k & (lo <= v)
    if hi is not None: k = k & (v <= hi)
    return k
def find_peaks(x, height=None, threshold=None, distance=None, prominence=None, width=None, wlen=None, rel_height=0.5, plateau_size=None):
    """Indices of the local maxima that meet every condition given, and what was measured for them"""
    x = _line(x)
    if distance is not None and distance < 1: raise ValueError('`distance` must be greater or equal to 1')
    L, R = np.zeros(x.size // 2 + 1, dtype='int64'), np.zeros(x.size // 2 + 1, dtype='int64'); k = _S.maxima(x.size, x, L, R); L, R = L[:k].copy(), R[:k].copy()
    p = (L + R) // 2; info = {}
    def keep(k):
        nonlocal p
        p = p[k]
        for n in list(info): info[n] = info[n][k]
    if plateau_size is not None: b = _bounds(plateau_size, x, p); info.update(plateau_sizes=R - L + 1, left_edges=L, right_edges=R); keep(_within(info['plateau_sizes'], *b))
    if height is not None: b = _bounds(height, x, p); info['peak_heights'] = x[p]; keep(_within(info['peak_heights'], *b))
    if threshold is not None:
        lo, hi = _bounds(threshold, x, p); a, b = x[p] - x[p - 1], x[p] - x[p + 1]; k = np.ones(p.shape, dtype=bool); info.update(left_thresholds=a, right_thresholds=b)
        if lo is not None: k = k & (np.minimum(a, b) >= lo)
        if hi is not None: k = k & (np.maximum(a, b) <= hi)
        keep(k)
    if distance is not None and p.size:
        q = p.tolist(); D = math.ceil(distance); ok = [True] * len(q)
        for j in np.argsort(x[p], kind='stable').tolist()[::-1]:                    # the highest first; it removes its lower neighbours
            if not ok[j]: continue
            for step in (-1, 1):
                i = j + step
                while 0 <= i < len(q) and abs(q[i] - q[j]) < D: ok[i] = False; i += step
        keep(np.asarray(ok))
    if prominence is not None or width is not None: info.update(zip(('prominences', 'left_bases', 'right_bases'), _prom(x, p, _wlen(wlen))))
    if prominence is not None: b = _bounds(prominence, x, p); keep(_within(info['prominences'], *b))
    if width is not None: info.update(zip(('widths', 'width_heights', 'left_ips', 'right_ips'), _width(x, p, rel_height, info['prominences'], info['left_bases'], info['right_bases']))); b = _bounds(width, x, p); keep(_within(info['widths'], *b))
    return p, info


def _extrema(data, compare, axis, order, mode):
    if int(order) != order or order < 1: raise ValueError('Order must be an int >= 1')
    n = data.shape[axis]; i = np.arange(n); f = (lambda j: j % n) if mode == 'wrap' else (lambda j: np.clip(j, 0, n - 1)); r = np.ones(data.shape, dtype=bool)
    for s in range(1, order + 1): r = r & compare(data, np.take(data, f(i + s), axis=axis)) & compare(data, np.take(data, f(i - s), axis=axis))
    return r
def argrelextrema(data, comparator, axis=0, order=1, mode='clip'):
    """Where the data compares truly with its `order` neighbours on both sides"""
    return np.nonzero(_extrema(np.asarray(data), comparator, axis, order, mode))
def argrelmin(data, axis=0, order=1, mode='clip'): return argrelextrema(data, np.less, axis, order, mode)
def argrelmax(data, axis=0, order=1, mode='clip'): return argrelextrema(data, np.greater, axis, order, mode)


def _ricker(points, a): v = np.arange(points) - (points - 1.0) / 2; q = v * v / (a * a); return 2 / (math.sqrt(3 * a) * math.pi ** 0.25) * (1 - q) * np.exp(-q / 2)
def find_peaks_cwt(vector, widths, wavelet=None, max_distances=None, gap_thresh=None, min_length=None, min_snr=1, noise_perc=10, window_size=None):
    """Peaks that persist over many widths of a wavelet"""
    v = _line(vector); W = np.atleast_1d(np.asarray(widths)).tolist(); gap = math.ceil(W[0]) if gap_thresh is None else gap_thresh; far = [w / 4.0 for w in W] if max_distances is None else np.asarray(max_distances).tolist()
    if len(far) < len(W): raise ValueError('Max_distances must have at least as many rows as matr')
    f = wavelet or _ricker; C = np.stack([convolve(v, np.asarray(f(int(min(10 * w, v.size)), w))[::-1].conj().copy(), mode='same') for w in W]); top = _extrema(C, np.greater, 1, 1, 'clip'); rows = [np.flatnonzero(top[i]).tolist() for i in range(len(W))]; have = [i for i, r in enumerate(rows) if r]
    if not have: return np.zeros(0, dtype='int64')
    lines = [[[have[-1]], [c], 0] for c in rows[have[-1]]]; done = []
    for r in range(have[-1] - 1, -1, -1):
        for l in lines: l[2] += 1
        before = [l[1][-1] for l in lines]
        for c in rows[r]:
            i = min(range(len(before)), key=lambda i: abs(c - before[i])) if before else None
            if i is not None and abs(c - before[i]) <= far[r]: lines[i][1].append(c); lines[i][0].append(r); lines[i][2] = 0
            else: lines.append([[r], [c], 0])
        for i in range(len(lines) - 1, -1, -1):
            if lines[i][2] > gap: done.append(lines.pop(i))
    n = v.size; least = math.ceil(len(W) / 4) if min_length is None else min_length; size = int(math.ceil(n / 20) if window_size is None else window_size); h, odd = divmod(size, 2); first = C[0]; out = []
    for l in done + lines:
        if len(l[0]) < least: continue
        r, c = l[0][-1], l[1][-1]; noise = float(np.percentile(first[max(c - h, 0):min(c + h + odd, n)], noise_perc))
        if abs(float(C[r, c]) / noise if noise else math.inf) >= min_snr: out.append(c)
    return np.asarray(sorted(out), dtype='int64')
