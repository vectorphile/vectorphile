"""Convolution, filtering, resampling, smoothing splines and partial fractions"""
from __future__ import annotations
import functools
import math
import warnings

import vectorphile.numpy as np
from vectorphile import ndimage as _nd
from vectorphile._core import _vp_sci as _S
from vectorphile.scipy._base import result as _result
from vectorphile.signal._design import _arr, _l, _mul, _roots, _val, cheby1, firwin, savgol_coeffs, zpk2sos
from vectorphile.signal.windows import get_window


# ── shared by the modules of signal
def _cx(a): return a.dtype.kind == 'c'
def _f(x):
    """an array of doubles, or complex"""
    a = np.asarray(x); return a.astype('complex128' if _cx(a) else 'float64')
def _like(r, *given):
    """float32 when everything given was in single precision"""
    if all(str(getattr(g, 'dtype', '')) in ('float32', 'complex64') for g in given): return r.astype('complex64' if _cx(r) else 'float32')
    return r
def _ax(axis, nd):
    if not -nd <= axis < nd: raise ValueError(f'axis {axis} is out of bounds for array of dimension {nd}')
    return axis % nd
def _last(x, axis): return x if x.ndim < 2 or axis % x.ndim == x.ndim - 1 else np.moveaxis(x, axis, -1)
def _back(x, axis): return x if x.ndim < 2 or axis % x.ndim == x.ndim - 1 else np.moveaxis(x, -1, axis)
def _c(x): return np.ascontiguousarray(x)
def _by_parts(f, x, *a, **k): return f(x.real, *a, **k) + 1j * f(x.imag, *a, **k)
@functools.lru_cache(4096)
def _fast(n):
    """the smallest 2^a 3^b 5^c that is at least n"""
    best = 1 << max(n - 1, 0).bit_length(); f = 1
    while f < best:
        t = f
        while t < best: q = -(-n // t); best = min(best, t << max(q - 1, 0).bit_length()); t *= 3
        f *= 5
    return best


# ── convolution
def _cut(r, shape, axes, up=0):
    """the middle of r, of the given size along the axes"""
    ix = [slice(None)] * r.ndim
    for a in axes: s = (r.shape[a] - shape[a] + up) // 2; ix[a] = slice(s, s + shape[a])
    return r[tuple(ix)].copy()
def _swap(mode, s1, s2, axes):
    """'valid' takes the inputs in either order, but one must be at least as large in every dimension"""
    if mode != 'valid' or not axes: return False
    a, b = all(s1[i] >= s2[i] for i in axes), all(s2[i] >= s1[i] for i in axes)
    if not (a or b): raise ValueError("For 'valid' mode, one must be at least as large as the other in every dimension")
    return not a
def _mode(m):
    if m not in ('full', 'same', 'valid'): raise ValueError("acceptable mode flags are 'valid', 'same', or 'full'")
def _shape(r, s1, s2, mode, axes): return r if mode == 'full' else _cut(r, s1, axes) if mode == 'same' else _cut(r, [a - b + 1 for a, b in zip(s1, s2)], axes)
def _pair(in1, in2):
    a, b = np.asarray(in1), np.asarray(in2)
    if a.ndim != b.ndim: raise ValueError('in1 and in2 should have the same dimensionality')
    return a, b


def fftconvolve(in1, in2, mode='full', axes=None):
    a, b = _pair(in1, in2); _mode(mode)
    if a.ndim == 0: return a * b
    if not a.size or not b.size: return np.zeros(0)
    x, y = _f(a), _f(b); nd = x.ndim; ax = list(range(nd)) if axes is None else [_ax(i, nd) for i in ([axes] if isinstance(axes, int) else axes)]
    if len(set(ax)) != len(ax): raise ValueError('all axes must be unique')
    for i in range(nd):
        if i not in ax and x.shape[i] != y.shape[i] and 1 not in (x.shape[i], y.shape[i]): raise ValueError(f'incompatible shapes for in1 and in2: {a.shape} and {b.shape}')
    ax = [i for i in ax if x.shape[i] != 1 and y.shape[i] != 1]
    if _swap(mode, x.shape, y.shape, ax): x, y = y, x
    s1, s2 = x.shape, y.shape
    if not ax: r = x * y
    else:
        full = [s1[i] + s2[i] - 1 for i in ax]; n = [_fast(v) for v in full]; F, B = (np.fft.fftn, np.fft.ifftn) if _cx(x) or _cx(y) else (np.fft.rfftn, np.fft.irfftn)
        r = B(F(x, n, axes=ax) * F(y, n, axes=ax), n, axes=ax); ix = [slice(None)] * nd
        for i, v in zip(ax, full): ix[i] = slice(0, v)
        r = r[tuple(ix)]
    return _like(_shape(r, s1, s2, mode, ax).copy(), a, b)


def oaconvolve(in1, in2, mode='full', axes=None):
    """fftconvolve in blocks of the longer input: faster when one is much longer than the other"""
    a, b = _pair(in1, in2); _mode(mode)
    if a.ndim == 0 or not a.size or not b.size or a.shape == b.shape: return fftconvolve(a, b, mode, axes)
    nd = a.ndim; ax = list(range(nd)) if axes is None else sorted(_ax(i, nd) for i in ([axes] if isinstance(axes, int) else axes)); ax = [i for i in ax if a.shape[i] != 1 and b.shape[i] != 1]; x, y = _f(a), _f(b)
    if not ax: return fftconvolve(a, b, mode, axes)
    if _swap(mode, a.shape, b.shape, ax): x, y = y, x
    i = max(ax, key=lambda i: max(x.shape[i], y.shape[i]) / min(x.shape[i], y.shape[i])); big, small = (x, y) if x.shape[i] >= y.shape[i] else (y, x); n, m = big.shape[i], small.shape[i]; N = _fast(max(8 * m, 1024))
    if n < 4 * N: return _like(fftconvolve(x, y, mode, axes), a, b)
    step = N - m + 1; out = None; ix = [slice(None)] * nd
    for s in range(0, n, step):
        ix[i] = slice(s, s + step); r = fftconvolve(big[tuple(ix)], small, 'full', ax)
        if out is None: sh = list(r.shape); sh[i] = n + m - 1; out = np.zeros(tuple(sh), dtype=r.dtype)
        ix[i] = slice(s, s + r.shape[i]); out[tuple(ix)] = out[tuple(ix)] + r
    return _like(_shape(out, x.shape, y.shape, mode, ax), a, b)


def _direct(x, y):
    """the full convolution, by definition"""
    if _cx(x): return _direct(x.real, y) + 1j * _direct(x.imag, y)
    if _cx(y): return _direct(x, y.real) + 1j * _direct(x, y.imag)
    if y.size > x.size: x, y = y, x
    if x.ndim == 1: n, m = x.size, y.size; p = np.zeros(n + 2 * (m - 1)); p[m - 1:m - 1 + n] = x; out = np.zeros(n + m - 1); _S.corr1d(1, n + m - 1, m, p, _c(y[::-1].copy()), out); return out
    p = np.zeros(tuple(a + b - 1 for a, b in zip(x.shape, y.shape))); p[tuple(slice(0, n) for n in x.shape)] = x
    return _nd.correlate(p, np.flip(y).copy(), mode='constant', origin=[m - 1 - m // 2 for m in y.shape])
def choose_conv_method(in1, in2, mode='full', measure=False):
    a, b = _pair(in1, in2)
    if measure:
        from time import perf_counter as now
        t = {}
        for k in ('fft', 'direct'):
            t[k] = float('inf')
            for _ in range(3): s = now(); convolve(a, b, mode, k); t[k] = min(t[k], now() - s)
        return min(t, key=t.get), t
    if a.dtype.kind in 'ui' or b.dtype.kind in 'ui':
        if a.size and b.size and int(np.abs(a).max()) * int(np.abs(b).max()) * min(a.size, b.size) > 2 ** 52 - 1: return 'direct'
    if a.dtype.kind == b.dtype.kind == 'b': return 'direct'
    n = math.prod(p + q - 1 for p, q in zip(a.shape, b.shape)); return 'direct' if min(a.size, b.size) < 6 * math.log2(n + 1) + 8 else 'fft'
def convolve(in1, in2, mode='full', method='auto'):
    """Convolution of arrays of any number of dimensions; 'auto' picks sums or FFTs by the sizes"""
    a, b = _pair(in1, in2); _mode(mode)
    if method not in ('auto', 'direct', 'fft'): raise ValueError("Acceptable method flags are 'auto', 'direct', or 'fft'.")
    if a.ndim == 0: return a * b
    if not a.size or not b.size: raise ValueError('the inputs cannot be empty')
    ax = range(a.ndim)
    if _swap(mode, a.shape, b.shape, ax): a, b = b, a
    if method == 'auto': method = choose_conv_method(a, b, mode)
    whole = a.dtype.kind in 'uib' and b.dtype.kind in 'uib'
    if whole and method == 'direct' and int(np.abs(a.astype('int64')).max()) * int(np.abs(b.astype('int64')).max()) * min(a.size, b.size) >= 2 ** 53 and a.ndim == 1: return np.convolve(a, b, mode) if mode != 'same' else _cut(np.convolve(a, b), a.shape, ax)
    r = fftconvolve(_f(a), _f(b)) if method == 'fft' else _direct(_f(a), _f(b)); r = _shape(r, a.shape, b.shape, mode, ax)
    if whole: t = np.result_type(a.dtype, b.dtype); return (r != 0) if np.dtype(t).kind == 'b' else np.round(r).astype(t)
    return _like(r, *(v for v in (a, b) if v.dtype.kind not in 'uib'))
def correlate(in1, in2, mode='full', method='auto'):
    a, b = _pair(in1, in2); _mode(mode); b = b.conj() if _cx(b) else b
    if a.ndim == 0: return a * b
    if _swap(mode, a.shape, b.shape, range(a.ndim)): return np.flip(convolve(np.flip(a), b, mode, method)).copy()
    return convolve(a, np.flip(b), mode, method)
def correlation_lags(in1_len, in2_len, mode='full'):
    if mode == 'full': return np.arange(-in2_len + 1, in1_len)
    if mode == 'same': n = in1_len + in2_len - 1; s = n // 2 - in1_len // 2; return np.arange(-in2_len + 1, in1_len)[s:s + in1_len].copy()
    if mode == 'valid': d = in1_len - in2_len; return np.arange(d + 1) if d >= 0 else np.arange(d, 1)
    raise ValueError(f'Mode {mode} is invalid')
_EDGE = {'fill': 'constant', 'pad': 'constant', 'wrap': 'wrap', 'circular': 'wrap', 'symm': 'reflect', 'symmetric': 'reflect'}
def convolve2d(in1, in2, mode='full', boundary='fill', fillvalue=0): return _conv2(in1, in2, mode, boundary, fillvalue, 0)
def _conv2(in1, in2, mode, boundary, fillvalue, up):
    """Convolution of images with a choice of what lies beyond the edge"""
    a, b = np.asarray(in1), np.asarray(in2); _mode(mode)
    if not a.ndim == b.ndim == 2: raise ValueError('convolve2d inputs must both be 2-D arrays')
    if boundary not in _EDGE: raise ValueError("Acceptable boundary flags are 'fill', 'circular' (or 'wrap'), and 'symmetric' (or 'symm').")
    if _swap(mode, a.shape, b.shape, (0, 1)): a, b = b, a
    s1, s2 = a.shape, b.shape; kinds = a.dtype.kind in 'uib' and b.dtype.kind in 'uib'; t = np.result_type(a.dtype, b.dtype); x, y = _f(a), _f(b); fill = complex(fillvalue) if np.ndim(fillvalue) == 0 else complex(np.asarray(fillvalue).reshape(-1)[0])
    if mode != 'valid':
        pad = [(m - 1, m - 1) for m in s2]; g = lambda v, c: _nd._filters._pad(v, pad, [_EDGE[boundary]] * 2, c); x = g(x.real, fill.real) + 1j * g(x.imag, fill.imag) if _cx(x) or fill.imag else g(x, fill.real)
    big = min(x.size, y.size) >= 6 * math.log2(x.size + y.size) + 8; r = fftconvolve(x, y) if big else _direct(x, y); r = r[s2[0] - 1:x.shape[0], s2[1] - 1:x.shape[1]]                                   # every sum within the padded image: 'full'
    if mode == 'same': r = _cut(r, s1, (0, 1), up)
    return np.round(r).astype(t) if kinds else _like(r.copy(), *(v for v in (a, b) if v.dtype.kind not in 'uib'))
def correlate2d(in1, in2, mode='full', boundary='fill', fillvalue=0):
    a, b = np.asarray(in1), np.asarray(in2); _mode(mode)
    if not a.ndim == b.ndim == 2: raise ValueError('correlate2d inputs must both be 2-D arrays')
    b = b.conj() if _cx(b) else b
    if _swap(mode, a.shape, b.shape, (0, 1)): return np.flip(convolve2d(np.flip(a), b, mode, boundary, fillvalue)).copy()
    return _conv2(a, np.flip(b).copy(), mode, boundary, fillvalue, 1)
def deconvolve(signal, divisor):
    """Quotient and remainder of polynomials"""
    n, d = np.atleast_1d(np.asarray(signal)), np.atleast_1d(np.asarray(divisor))
    if n.ndim > 1 or not n.size: raise ValueError('signal must be 1-D.')
    if d.ndim > 1 or not d.size: raise ValueError('divisor must be 1-D.')
    if d.size > n.size: return np.zeros(0), n
    i = np.zeros(n.size - d.size + 1); i[0] = 1.0; q = lfilter(n, d, i); return q, n - convolve(d, q)


# ── recursive filters
def _coefs(b, a):
    b, a = np.atleast_1d(np.asarray(b)), np.atleast_1d(np.asarray(a))
    if b.ndim != 1 or a.ndim != 1 or not b.size or not a.size: raise ValueError('the coefficients b and a must be non-empty 1-D arrays')
    B, A = b.tolist(), a.tolist()
    if A[0] == 0: raise ValueError('filter coefficient a[0] must not be zero')
    n = max(len(A), len(B)); return [v / A[0] for v in B] + [0.0] * (n - len(B)), [v / A[0] for v in A] + [0.0] * (n - len(A))
def _run(b, a, x, z):
    """x (..., n) and z (..., order) → y and the final state"""
    n, m = x.shape[-1], len(b) - 1; rows = x.size // n if n else 0
    if any(isinstance(v, complex) and v.imag for v in (*b, *a)):
        X, Z = x.reshape(rows, n).tolist() if rows else [], z.reshape(max(rows, 0), m).tolist() if m and rows else [[] for _ in range(rows)]; Y = []
        for r in range(rows):
            s, o = Z[r] + [0.0], []
            for v in X[r]:
                w = b[0] * v + s[0]
                for k in range(m): s[k] = s[k + 1] + b[k + 1] * v - a[k + 1] * w
                o.append(w)
            Y.append(o); Z[r] = s[:m]
        return _cplx(Y, x.shape), _cplx(Z, z.shape)
    b, a = [float(complex(v).real) for v in b], [float(complex(v).real) for v in a]
    if _cx(x) or _cx(z): p, u = _run(b, a, x.real.astype('float64'), z.real.astype('float64')); q, v = _run(b, a, x.imag.astype('float64') if _cx(x) else x * 0.0, z.imag.astype('float64') if _cx(z) else z * 0.0); return p + 1j * q, u + 1j * v
    if not x.size: return x.copy(), z.copy()
    if m > 24 and not any(a[1:]):                                          # a long filter without feedback: a plain convolution
        full = _nd1(x, b); full[..., :m] = full[..., :m] + z; return full[..., :n].copy(), full[..., n:].copy()
    y = np.zeros(x.shape); s = _c(z).copy() if m else np.zeros(1); _S.lfilter(m + 1, np.asarray(b), np.asarray(a), rows, n, _c(x), y, s); return y, s if m else z
def _cplx(v, shape): return np.asarray(v, dtype='complex128').reshape(shape) if math.prod(shape) else np.zeros(shape, dtype='complex128')
def _nd1(x, b):
    """full convolution of the rows of x with the list b"""
    n, m = x.shape[-1], len(b); rows = x.size // n
    if m > 200 and n > 200: N = _fast(n + m - 1); return np.fft.irfft(np.fft.rfft(x, N, axis=-1) * np.fft.rfft(np.asarray(b), N), N, axis=-1)[..., :n + m - 1].copy()
    p = np.zeros((*x.shape[:-1], n + 2 * (m - 1))); p[..., m - 1:m - 1 + n] = x; out = np.zeros((*x.shape[:-1], n + m - 1)); _S.corr1d(rows, n + m - 1, m, _c(p), np.asarray(b[::-1]), out); return out
def lfilter(b, a, x, axis=-1, zi=None):
    """Filters data along one axis; with zi (the state before) also returns the state after"""
    B, A = _coefs(b, a); x0 = np.asarray(x)
    if x0.ndim == 0: raise ValueError('x must be at least 1-D')
    ax = _ax(axis, x0.ndim); y = _last(_f(x0), ax); m = len(B) - 1; sh = (*y.shape[:-1], m)
    if zi is None: z = np.zeros(sh)
    else:
        z = np.asarray(zi)
        if z.ndim != x0.ndim: raise ValueError(f'Dimensions of parameters x and zi must match, but x.ndim={x0.ndim}, zi.ndim={z.ndim}!')
        z = _last(_f(z), ax)
        if any(p not in (1, q) for p, q in zip(z.shape[:-1], sh)) or z.shape[-1] != m: raise ValueError(f'Unexpected shape for parameter zi: expected {_back(np.zeros(sh), ax).shape}, found {np.asarray(zi).shape}.')
        z = np.broadcast_to(z, sh).copy()
    r, s = _run(B, A, y, z); g = (x0, *(v for v in (b, a) if hasattr(v, 'dtype'))); r = _like(_c(_back(r, ax)), *g); return r if zi is None else (r, _like(_c(_back(s, ax)), *g))
def lfilter_zi(b, a):
    """The state in which the response to a step has already settled"""
    b, a = _coefs(b, a)
    if sum(a) == 0: raise ValueError('Filter not stable due to sum(a) == 0, i.e., having a pole at z = 1!')
    y = sum(b) / sum(a); out, s = [], 0.0
    for p, q in zip(b[:0:-1], a[:0:-1]): s += p - y * q; out.append(s)
    return _arr(out[::-1])
def lfiltic(b, a, y, x=None):
    b, a, y, x = _l(b), _l(a), _l(y), _l(x) if x is not None else []
    if not a: raise ValueError('There must be at least one `a` coefficient.')
    if a[0] == 0: raise ValueError('First `a` filter coefficient must be non-zero.')
    N, M = len(a) - 1, len(b) - 1; y, x = y + [0.0] * (N - len(y)), x + [0.0] * (M - len(x)); z = [0.0] * max(M, N)
    for m in range(M): z[m] = sum(p * q for p, q in zip(b[m + 1:], x))
    for m in range(N): z[m] -= sum(p * q for p, q in zip(a[m + 1:], y))
    return _arr([v / a[0] for v in z])
def _sos(sos):
    s = np.atleast_2d(np.asarray(sos))
    if s.ndim != 2: raise ValueError('sos array must be 2D')
    if s.shape[1] != 6: raise ValueError('sos array must be shape (n_sections, 6)')
    r = s.tolist()
    if any(v[3] != 1 for v in r): raise ValueError('sos[:, 3] should be all ones')
    return r
def _cascade(S, x, z):
    """sections one after another; z (..., sections, 2) → y and the final states"""
    if any(isinstance(v, complex) and v.imag for s in S for v in s):
        out = []
        for i, s in enumerate(S): x, q = _run(s[:3], s[3:], x, z[..., i, :]); out.append(q)
        return x, np.stack(out, -2)
    if _cx(x) or _cx(z): a, u = _cascade(S, x.real.astype('float64'), z.real.astype('float64')); b, v = _cascade(S, x.imag.astype('float64') if _cx(x) else x * 0.0, z.imag.astype('float64') if _cx(z) else z * 0.0); return a + 1j * b, u + 1j * v
    y, z = np.zeros(x.shape), _c(z).copy()
    if x.size: _S.sosfilt(len(S), np.asarray([[float(complex(v).real) for v in s] for s in S]), x.size // x.shape[-1], x.shape[-1], _c(x), y, z)
    return y, z
def sosfilt(sos, x, axis=-1, zi=None):
    S = _sos(sos); x0 = np.asarray(x)
    if x0.ndim == 0: raise ValueError('x must be at least 1D')
    ax = _ax(axis, x0.ndim); y = _last(_f(x0), ax); sh = list(x0.shape); sh[ax] = 2; sh = (len(S), *sh)
    if zi is not None:
        zi = _f(zi)
        if zi.shape != sh: raise ValueError(f'Invalid zi shape. With axis={axis!r}, an input with shape {x0.shape!r}, and an sos array with {len(S)} sections, zi must have shape {sh!r}, got {zi.shape!r}.')
    y, z = _cascade(S, y, np.zeros((*y.shape[:-1], len(S), 2)) if zi is None else np.stack([_last(zi[i], ax) for i in range(len(S))], -2))
    y = _like(_c(_back(y, ax)), x0, *([sos] if hasattr(sos, 'dtype') else [])); return y if zi is None else (y, np.stack([_back(z[..., i, :], ax) for i in range(len(S))]))
def sosfilt_zi(sos):
    s = np.asarray(sos)
    if s.ndim != 2 or s.shape[1] != 6: raise ValueError('sos must be shape (n_sections, 6)')
    out, k = [], 1.0
    for v in s.tolist(): out.append(lfilter_zi(v[:3], v[3:]) * k); k *= sum(v[:3]) / sum(v[3:])
    return np.stack(out)


def _extend(x, n, kind):
    """n more values at both ends of the last axis"""
    if n < 1: return x
    if kind != 'constant' and kind != 'zeros' and n > x.shape[-1] - 1: raise ValueError(f'The extension length n ({n}) is too big. It must not exceed x.shape[axis]-1, which is {x.shape[-1] - 1}.')
    a, b = x[..., :1], x[..., -1:]
    if kind in ('constant', 'zeros'): o = np.ones(n) * (kind == 'constant'); return np.concatenate([a * o, x, b * o], -1)
    l, r = x[..., n:0:-1], x[..., -2:-n - 2:-1]; return np.concatenate([2 * a - l, x, 2 * b - r] if kind == 'odd' else [l, x, r], -1)
def _padded(x, padtype, padlen, taps):
    if padtype not in ('even', 'odd', 'constant', None): raise ValueError(f"Unknown value '{padtype}' given to padtype. padtype must be 'even', 'odd', 'constant', or None.")
    e = 0 if padtype is None else 3 * taps if padlen is None else padlen
    if x.shape[-1] <= e: raise ValueError(f'The length of the input vector x must be greater than padlen, which is {e}.')
    return e, _extend(x, e, padtype) if e else x
def _twice(filt, x, e):
    """forwards, then backwards, starting each time from the settled state"""
    y = filt(x, x[..., :1])[..., ::-1]; y = filt(_c(y), y[..., :1])[..., ::-1]; return _c(y[..., e:y.shape[-1] - e])
def filtfilt(b, a, x, axis=-1, padtype='odd', padlen=None, method='pad', irlen=None):
    """A filter without phase shift: applied forwards and backwards"""
    if method not in ('pad', 'gust'): raise ValueError("method must be 'pad' or 'gust'.")
    x0 = np.asarray(x); ax = _ax(axis, x0.ndim); y = _last(_f(x0), ax); B, A = _coefs(b, a)
    if method == 'gust': return _like(_c(_back(_gust(B, A, y, irlen), ax)), x0)
    e, y = _padded(y, padtype, padlen, len(B)); z = lfilter_zi(B, A); m = len(B) - 1
    def one(v, first): return _run(B, A, v, _c(first * z) if m else np.zeros((*v.shape[:-1], 0)))[0]
    return _like(_c(_back(_twice(one, y, e), ax)), x0)
def _gust(b, a, x, irlen):
    """Gustafsson's initial states: those for which filtering in either order gives the same"""
    o = len(b) - 1; n = x.shape[-1]
    if o == 0: return x * b[0] ** 2
    m = n if irlen is None or n <= 2 * irlen else irlen; z = np.zeros(o); z[0] = 1.0; h = _run(b, a, np.zeros(m), z)[0]; O = np.zeros((m, o)); f = lambda v: _run(b, a, _c(v), np.zeros((*v.shape[:-1], o)))[0]; r = lambda v: _c(v[..., ::-1])
    for k in range(o): O[k:, k] = h[:m - k]
    Or = O[::-1].copy(); S = f(Or.T).T; Sr = S[::-1].copy(); yb = r(f(r(f(x)))); d = f(r(f(r(x)))) - yb
    if m == n: M, W = np.hstack([Sr - O, Or - S]), np.hstack([Sr, Or])
    else: Z = np.zeros((m, o)); M, W = np.block([[Sr - O, Z], [Z, Or - S]]), np.block([[Sr, Z], [Z, Or]]); d = np.concatenate([d[..., :m], d[..., -m:]], -1)
    c = np.linalg.lstsq(M, d.reshape(-1, d.shape[-1]).T, rcond=None)[0]; w = (W @ c).T.reshape(d.shape)
    if m == n: return yb + w
    yb[..., :m] = yb[..., :m] + w[..., :m]; yb[..., -m:] = yb[..., -m:] + w[..., -m:]; return yb
def sosfiltfilt(sos, x, axis=-1, padtype='odd', padlen=None):
    S = _sos(sos); x0 = np.asarray(x); ax = _ax(axis, x0.ndim); taps = 2 * len(S) + 1 - min(sum(s[2] == 0 for s in S), sum(s[5] == 0 for s in S)); e, y = _padded(_last(_f(x0), ax), padtype, padlen, taps); zi = sosfilt_zi(S)
    def one(v, first):
        return _cascade(S, v, first.reshape((*first.shape, 1)) * zi)[0]
    return _like(_c(_back(_twice(one, y, e), ax)), x0)


# ── analytic signals, trends
def hilbert(x, N=None, axis=-1):
    """The analytic signal: x + i (its Hilbert transform)"""
    x0 = np.asarray(x)
    if _cx(x0): raise ValueError('x must be real.')
    ax = _ax(axis, x0.ndim); y = _last(_f(x0), ax); N = y.shape[-1] if N is None else N
    if N <= 0: raise ValueError('N must be positive.')
    w = np.zeros(N); w[0] = 1.0; w[1:(N + 1) // 2] = 2.0
    if N % 2 == 0: w[N // 2] = 1.0
    return _like(_back(np.fft.ifft(np.fft.fft(y, N, axis=-1) * w, axis=-1), ax), x0)
def hilbert2(x, N=None, axes=(-2, -1)):
    x0 = np.atleast_2d(np.asarray(x))
    if _cx(x0): raise ValueError('x must be real.')
    if len(axes) != 2: raise ValueError('axes must be a tuple of length 2')
    if axes[0] == axes[1]: raise ValueError('axes must contain 2 distinct axes')
    N = tuple(x0.shape[a] for a in axes) if N is None else (N, N) if isinstance(N, int) else tuple(N)
    if len(N) != 2 or min(N) <= 0: raise ValueError('When given as a tuple, N must hold exactly two positive integers')
    F = np.fft.fftn(_f(x0), N, axes=axes)
    for a, n in zip(axes, N): w = np.zeros(n); w[0] = 1.0; w[1:(n + 1) // 2] = 2.0; s = [1] * x0.ndim; s[a] = n; F = F * w.reshape(s)
    return _like(np.fft.ifftn(F, axes=axes), x0)
def envelope(z, bp_in=(1, None), *, n_out=None, squared=False, residual='lowpass', axis=-1):
    """The envelope of the part of a signal within a band of Fourier coefficients, and what is left outside it"""
    x0 = np.asarray(z); ax = _ax(axis, x0.ndim); x = _last(_f(x0), ax); n = x.shape[-1]
    if n < 1: raise ValueError('the signal is empty')
    if residual not in ('lowpass', 'all', None): raise ValueError(f"residual={residual!r} not in ['lowpass', 'all', None]!")
    if n_out is not None and (not isinstance(n_out, int) or n_out < 1): raise ValueError(f'n_out={n_out} is not a positive integer or None!')
    m = n_out or n; lo, hi = -(n // 2) if bp_in[0] is None else bp_in[0], (n + 1) // 2 if bp_in[1] is None else bp_in[1]; k = m / n; real = not _cx(x)
    if not -(n // 2) - n % 2 <= lo < hi <= (n + 1) // 2: raise ValueError(f'`-n//2 <= bp_in[0] < bp_in[1] <= (n+1)//2` does not hold for n={n} and bp_in={bp_in}!')
    F = np.fft.fft(x, axis=-1)
    if real:
        g = np.zeros(n); g[:n // 2 + 1] = 1.0
        if lo > 0: g[lo:hi] = 2.0
        elif hi > 0: g[1:hi] = 2.0
        F = F * g
    q = np.arange(lo, hi) % n; b = np.fft.ifft(np.take(F, q, axis=-1), m, axis=-1) * k; env = b.real ** 2 + b.imag ** 2 if squared else np.abs(b); env = _back(env, ax)
    if residual is None: return _like(env, x0)
    w = np.ones(n); w[q] = 0.0
    if residual == 'lowpass':
        if hi > 0: w[hi:(n + 1) // 2] = 0.0
        else: w[lo % n:] = 0.0; w[:(n + 1) // 2] = 0.0
    F = F * w
    if not real: r = resample(F, m, axis=-1, domain='freq')
    else:
        s = min(n, m)
        if m != n and s % 2 == 0: F[..., s // 2] = F[..., s // 2] * (2 if m < n else 0.5)
        r = k * np.fft.irfft(F[..., :min(n, m) // 2 + 1], m, axis=-1)
    return _like(np.stack([env.astype(r.dtype) if not real else env, _back(r, ax)]), x0)
def detrend(data, axis=-1, type='linear', bp=0, overwrite_data=False):
    if type not in ('linear', 'l', 'constant', 'c'): raise ValueError("Trend type must be 'linear' or 'constant'.")
    x0 = np.asarray(data); ax = _ax(axis, x0.ndim); x = _last(_f(x0), ax); n = x.shape[-1]
    if type[0] == 'c': return _like(_c(_back(x - x.mean(axis=-1, keepdims=True), ax)), x0)
    b = sorted({0, n, *(int(v) for v in _l(bp))}); out = x.copy()
    if b[-1] > n: raise ValueError('Breakpoints must be less than length of data along given axis.')
    for i, j in zip(b, b[1:]):
        t = np.arange(j - i) - (j - i - 1) / 2; s = float((t * t).sum()); y = x[..., i:j]; y = y - y.mean(axis=-1, keepdims=True); out[..., i:j] = y - (y * t).sum(axis=-1, keepdims=True) / s * t if s else y
    return _like(_c(_back(out, ax)), x0)
def vectorstrength(events, period):
    e, p = np.asarray(events).astype('float64'), np.asarray(period).astype('float64')
    if e.ndim > 1: raise ValueError('events cannot have dimensions more than 1')
    if p.ndim > 1: raise ValueError('period cannot have dimensions more than 1')
    if bool((np.atleast_1d(p) <= 0).any()): raise ValueError('periods must be positive')
    v = np.exp(np.atleast_1d(p).reshape(-1, 1) ** -1 * (2j * math.pi) * np.atleast_1d(e).reshape(1, -1)).mean(axis=1); s, a = np.abs(v), np.angle(v); return (float(s[0]), float(a[0])) if p.ndim == 0 else (s, a)


# ── resampling
def resample(x, num, t=None, axis=0, window=None, domain='time'):
    """num samples in place of the ones given, by way of the Fourier transform (the signal is taken to be periodic)"""
    if domain not in ('time', 'freq'): raise ValueError(f"Parameter domain={domain!r} not in ('time', 'freq')!")
    x0 = np.asarray(x); ax = _ax(axis, x0.ndim); y = _last(_f(x0), ax); n = y.shape[-1]; m = min(num, n); W = None
    if window is not None:
        W = window(np.fft.fftfreq(n)) if callable(window) else np.asarray(window) if hasattr(window, 'shape') else np.fft.ifftshift(get_window(window, n)) if n % 2 == 0 else np.fft.fftshift(get_window(window, n)); W = np.asarray(W).astype('float64')
        if W.shape != (n,): raise ValueError(f'window.shape={W.shape} != ({n},), i.e., window length is not equal to number of frequency bins!')
    if domain == 'time' and not _cx(y):
        F = np.fft.rfft(y, axis=-1)
        if W is not None: k = F.shape[-1]; V = W.copy(); V[1:] = (W[1:] + W[1:][::-1]) / 2; F = F * V[:k]
        F = F[..., :m // 2 + 1].copy()
        if m % 2 == 0 and num != n: F[..., m // 2] = F[..., m // 2] * (2 if num < n else 0.5)
        r = np.fft.irfft(F * (num / n), num, axis=-1)
    else:
        F = np.fft.fft(y, axis=-1) if domain == 'time' else y + 0j; F = F if W is None else F * W; G = np.zeros((*F.shape[:-1], num), dtype='complex128'); h = m // 2 + 1; G[..., :h] = F[..., :h]
        if h < m: G[..., h - m:] = F[..., h - m:]
        if m % 2 == 0:
            if num < n: G[..., m // 2] = G[..., m // 2] + F[..., n - m // 2]
            elif n < num: G[..., m // 2] = G[..., m // 2] / 2; G[..., num - m // 2] = G[..., m // 2]
        r = np.fft.ifft(G * (num / n), axis=-1)
    r = _like(_c(_back(r, ax)), x0)
    if t is None: return r
    t0, t1 = _l(t)[:2]; return r, np.arange(num) * ((t1 - t0) * n / num) + t0


_UPMODES = ('constant', 'wrap', 'edge', 'smooth', 'symmetric', 'reflect', 'antisymmetric', 'antireflect', 'line')
def _beyond(x, n, mode, cval):
    """n more values at both ends"""
    N = x.shape[-1]
    if not n: return x
    if mode == 'constant': o = np.ones((*x.shape[:-1], n)) * cval; return np.concatenate([o, x, o], -1)
    a, b = x[..., :1], x[..., -1:]; up = np.arange(1, n + 1).astype('float64')
    if mode in ('smooth', 'line'):
        l, r = (x[..., 1:2] - a, b - x[..., -2:-1]) if mode == 'smooth' and N > 1 else ((b - a) / (N - 1),) * 2 if N > 1 else (a * 0, a * 0); return np.concatenate([a - l * up[::-1], x, b + r * up], -1)
    i = list(range(-n, N + n)); P = lambda q: np.take(x, np.asarray(q, dtype='int64'), axis=-1)
    if mode == 'wrap': return P([v % N for v in i])
    if mode == 'edge': return P([min(max(v, 0), N - 1) for v in i])
    if mode in ('symmetric', 'antisymmetric'): y = P([v % (2 * N) if v % (2 * N) < N else 2 * N - 1 - v % (2 * N) for v in i]); return y if mode == 'symmetric' else y * np.asarray([1.0 if v % (2 * N) < N else -1.0 for v in i])
    if N == 1: return P([0] * len(i))
    p = 2 * (N - 1); y = P([v % p if v % p < N else p - v % p for v in i])
    if mode == 'reflect': return y
    s = np.asarray([1.0 if v % p < N else -1.0 for v in i]); return s * y + b * np.asarray([0.0 if v % p < N else 2.0 for v in i]) + (b - a) * np.asarray([2.0 * (v // p) for v in i])
def upfirdn(h, x, up=1, down=1, axis=-1, mode='constant', cval=0):
    """Puts up - 1 zeros between samples, filters with h, keeps every down-th value; only the values kept are computed"""
    h0, x0 = np.asarray(h), np.asarray(x); up, down = int(up), int(down)
    if h0.ndim != 1 or not h0.size: raise ValueError('h must be 1-D with non-zero length')
    if up < 1 or down < 1: raise ValueError('Both up and down must be >= 1')
    if mode not in _UPMODES: raise ValueError(f'mode must be one of {_UPMODES}')
    if _cx(h0): return upfirdn(h0.real, x0, up, down, axis, mode, cval) + 1j * upfirdn(h0.imag, x0, up, down, axis, mode, cval)
    if _cx(x0): return _by_parts(lambda v: upfirdn(h0, v, up, down, axis, mode, cval), x0)
    ax = _ax(axis, x0.ndim); y = _last(_f(x0), ax); w = _f(h0); n, L = y.shape[-1], -(-w.size // up); rows = y.size // n if n else 0; count = ((n - 1) * up + w.size - 1) // down + 1 if n else 0
    if not n: raise ValueError('x must not be empty along the filtered axis')
    g = math.gcd(up, down); U = up // g; w = np.concatenate([w, np.zeros(L * up - w.size)]).reshape(L, up); r = [(k * down) % up for k in range(U)]; W = _c(w[::-1][:, r].T.copy()); p = _c(_beyond(y, L - 1, mode, float(cval)))
    out = np.zeros((*y.shape[:-1], count)); _S.firdn(rows, p.shape[-1], p, L, W, count, out, np.asarray([(k * down) // up for k in range(U)], dtype='int64'), down // g, U); return _like(_c(_back(out, ax)), x0, *([h0] if h0.dtype.kind == 'f' else []))
def resample_poly(x, up, down, axis=0, window=('kaiser', 5.0), padtype='constant', cval=None):
    """Changes the sampling rate by up/down with a low-pass filter"""
    if up != int(up) or down != int(down): raise ValueError('up and down must be integers')
    if up < 1 or down < 1: raise ValueError('up and down must be >= 1')
    if cval is not None and padtype != 'constant': raise ValueError(f'cval has no effect when padtype is {padtype}')
    x0 = np.asarray(x); g = math.gcd(int(up), int(down)); up, down = int(up) // g, int(down) // g
    if up == down == 1: return x0.copy()
    ax = _ax(axis, x0.ndim); y = _last(_f(x0), ax); n = y.shape[-1]; n_out = -(-n * up // down)
    if isinstance(window, list) or hasattr(window, 'shape'):
        h = _f(window)
        if h.ndim > 1: raise ValueError('window must be 1-D')
        half = (h.size - 1) // 2
    else: half = 10 * max(up, down); h = firwin(2 * half + 1, 1.0 / max(up, down), window=window)
    pre = down - half % down; skip = (half + pre) // down; size = lambda post: ((n - 1) * up + h.size + pre + post - 1) // down + 1; post = 0
    while size(post) < n_out + skip: post += 1
    h = np.concatenate([np.zeros(pre), h * up, np.zeros(post)]); k = {'mean': np.mean, 'median': np.median, 'minimum': np.min, 'maximum': np.max}.get(padtype); base = None
    if k is not None: base = _by_parts(k, y, axis=-1, keepdims=True) if _cx(y) else k(y, axis=-1, keepdims=True); y = y - base
    elif padtype not in _UPMODES: raise ValueError('padtype must be one of: maximum, mean, median, minimum, ' + ', '.join(_UPMODES))
    r = upfirdn(h, y, up, down, -1, 'constant' if k is not None else padtype, 0 if cval is None else cval)[..., skip:skip + n_out]; r = r if base is None else r + base; return _like(_c(_back(r, ax)), x0)
def decimate(x, q, n=None, ftype='iir', axis=-1, zero_phase=True):
    """Every q-th sample, after a filter against aliasing"""
    x0 = np.asarray(x); q = int(q); ax = _ax(axis, x0.ndim); cut = lambda y: _c(y[(slice(None),) * ax + (slice(None, None, q),)]); taps = None
    if ftype == 'fir': taps = firwin((20 * q if n is None else int(n)) + 1, 1.0 / q, window='hamming')
    elif ftype == 'iir': sos = cheby1(8 if n is None else int(n), 0.05, 0.8 / q, output='sos'); return cut((sosfiltfilt if zero_phase else sosfilt)(sos, x0, axis=ax))
    elif hasattr(ftype, 'to_zpk'):
        z = ftype.to_zpk(); f = ftype.to_tf(); p = _l(z.poles) if np.size(z.poles) else []
        if p: return cut((filtfilt if zero_phase else lfilter)(f.num, f.den, x0, axis=ax))
        taps = f.num / f.den
    else: raise ValueError('invalid ftype')
    if zero_phase: return resample_poly(x0, 1, q, axis=ax, window=taps)
    y = upfirdn(taps, x0, 1, q, axis=ax); return _c(y[(slice(None),) * ax + (slice(0, -(-x0.shape[ax] // q)),)])


# ── smoothing
def savgol_filter(x, window_length, polyorder, deriv=0, delta=1.0, axis=-1, mode='interp', cval=0.0):
    """Fits a polynomial in a window around every sample"""
    if mode not in ('mirror', 'constant', 'nearest', 'interp', 'wrap'): raise ValueError("mode must be 'mirror', 'constant', 'nearest' 'wrap' or 'interp'.")
    x0 = np.asarray(x); ax = _ax(axis, x0.ndim); y = _last(_f(x0), ax); c = savgol_coeffs(window_length, polyorder, deriv, delta); r = _nd.convolve1d(y, c, axis=-1, mode='constant' if mode == 'interp' else mode, cval=cval)
    if mode == 'interp':
        w = window_length; h = w // 2; n = y.shape[-1]
        if w > n: raise ValueError("If mode is 'interp', window_length must be less than or equal to the size of x.")
        if h: E = np.stack([savgol_coeffs(w, polyorder, deriv, delta, pos=i, use='dot') for i in range(w)], 1); r[..., :h] = y[..., :w] @ E[:, :h]; r[..., n - h:] = y[..., n - w:] @ E[:, w - h:]
    return _like(_c(_back(r, ax)), x0)
def wiener(im, mysize=None, noise=None):
    x = _f(im); s = [3] * x.ndim if mysize is None else [int(mysize)] * x.ndim if np.ndim(mysize) == 0 else [int(v) for v in _l(mysize)]; k = math.prod(s); f = lambda v: _nd.correlate(v, np.ones(tuple(s)), mode='constant', origin=0) / k
    if any(v % 2 == 0 for v in s): f = lambda v: correlate(v, np.ones(tuple(s)), 'same') / k
    m = f(x); v = f(x * x) - m * m; noise = float(v.mean()) if noise is None else noise; return _like(np.where(v < noise, m, (x - m) * (1 - noise / np.where(v == 0, 1.0, v)) + m), im)
def medfilt(volume, kernel_size=None):
    v = np.atleast_1d(np.asarray(volume)); k = [3] * v.ndim if kernel_size is None else [int(kernel_size)] * v.ndim if np.ndim(kernel_size) == 0 else [int(q) for q in _l(kernel_size)]
    if any(q % 2 != 1 for q in k): raise ValueError('Each element of kernel_size should be odd.')
    if any(q > s for q, s in zip(k, v.shape)): warnings.warn('kernel_size exceeds volume extent: the volume will be zero-padded.', stacklevel=2)
    return _nd.rank_filter(v, math.prod(k) // 2, size=k, mode='constant')
def medfilt2d(input, kernel_size=3):
    if np.ndim(input) != 2: raise ValueError('the input must be a 2-D array')
    return medfilt(input, kernel_size)
def order_filter(a, domain, rank):
    d = np.asarray(domain)
    if any(s % 2 != 1 for s in d.shape): raise ValueError('Each dimension of domain argument should have an odd number of elements.')
    return _nd.rank_filter(np.asarray(a), rank, footprint=d, mode='constant')
def whittaker_henderson(signal, *, lamb='reml', order=2, weights=None):
    """Smooths by balancing closeness to the data against the size of its differences of an order; 'reml' chooses the balance from the data"""
    y = _f(signal); n = y.size; p = int(order)
    if y.ndim != 1: raise ValueError(f'Input array signal must be of shape (n,); got {y.shape}')
    if p < 1: raise ValueError('order must be at least 1')
    if n < p + 1: raise ValueError(f'Input array signal must be at least of shape ({p + 1},); got {n}.')
    w = np.ones(n) if weights is None else _f(weights); ok = np.isfinite(y)
    if w.shape != y.shape: raise ValueError('Input array weights must have the same shape as the signal array.')
    if not bool(np.isfinite(w).all()): raise ValueError('Input array weights must be finite.')
    if not bool(ok.all()):
        if weights is None or bool((w[~ok] != 0).any()): raise ValueError('Input array signal must be finite, except where the weights are zero.')
        y = np.where(ok, y, 0.0)
    if isinstance(lamb, str) and lamb != 'reml' or not isinstance(lamb, str) and lamb < 0: raise ValueError(f"Parameter lamb must be string 'reml' or a non-negative float; got lamb={lamb!r}.")
    d = [math.comb(p, k) * (-1.0) ** (p - k) for k in range(p + 1)]; W, Y = w.tolist(), (w * y).tolist(); band = [[sum(d[j] * d[j + k] for j in range(p + 1 - k) if 0 <= i - j < n - p) for k in range(min(p + 1, n - i))] for i in range(n)]
    def solve(l):
        """banded LDL^T; also the logarithm of the determinant"""
        D, L, z, ld = [], [], [], 0.0
        for i in range(n):                                                # L[i][k] is the factor for column i - k
            r = [0.0] * (p + 1); v = [0.0] * (p + 1)
            for k in range(min(p, i), 0, -1):
                j = i - k; s = l * band[j][k] - sum(v[q] * L[j][q - k] for q in range(k + 1, min(p, i) + 1) if q - k <= p); v[k] = s; r[k] = s / D[j]
            t = W[i] + l * band[i][0] - sum(v[k] * r[k] for k in range(1, min(p, i) + 1))
            if t <= 0: return None, math.inf
            D.append(t); L.append(r); ld += math.log(t); z.append(Y[i] - sum(r[k] * z[i - k] for k in range(1, min(p, i) + 1)))
        x = [a / b for a, b in zip(z, D)]
        for i in range(n - 1, -1, -1): x[i] -= sum(L[i + k][k] * x[i + k] for k in range(1, min(p, n - 1 - i) + 1))
        return np.asarray(x), ld
    def flat(): t = np.linspace(-1, 1, n); A = np.stack([t ** k for k in range(p)], 1); s = np.sqrt(w); return A @ np.linalg.lstsq(A * s.reshape(-1, 1), s * y, rcond=None)[0]
    if lamb == 'reml':
        from vectorphile.optimize import minimize_scalar
        def cost(t):
            l = math.exp(float(t)); x, ld = solve(l)
            if x is None or l * 2.2e-16 > 8: return math.inf
            r = float((w * (y - x) ** 2).sum()) + l * float((np.diff(x, n=p) ** 2).sum()); return 0.5 * ((n - p) * (1 + math.log(max(r, 1e-300) / (n - p))) - (n - p) * float(t) + ld)
        lamb = math.exp(float(minimize_scalar(cost, bracket=[-10, 10]).x))
    if lamb == 0: x = y.copy()
    else:
        x = None if weights is None and lamb * 2.2e-16 > 8 else solve(float(lamb))[0]
        if x is None: x = flat()
    return _result(x=x, lamb=lamb)


# ── splines
def _geo(z, n): return np.asarray([z ** k for k in range(n)])
def _sym1(x, c0, z):
    """two passes of a first-order filter, the signal mirrored at both ends; along the last axis"""
    n = x.shape[-1]; g = _geo(z, 2 * n); first = x[..., :1] + z / (1 - z ** (2 * n)) * (x * (g[:n] + g[n:][::-1])).sum(axis=-1, keepdims=True); y = np.concatenate([first, _run([1.0, 0.0], [1.0, -z], _c(x[..., 1:]), _c(first * z))[0]], -1) if n > 1 else first
    last = -c0 / (z - 1) * y[..., -1:]
    if n == 1: return last
    return np.concatenate([_run([c0, 0.0], [1.0, -z], _c(y[..., -2::-1]), _c(last * z))[0][..., ::-1], last], -1)
def symiirorder1(signal, c0, z1, precision=-1.0):
    x = _f(signal)
    if abs(z1) >= 1: raise ValueError('|z1| must be less than 1.0')
    if x.ndim > 2: raise ValueError('Input must be 1D or 2D')
    return _like(_sym1(x, c0, z1), signal)
def _hc(k, cs, r, w): return 0.0 if k < 0 else cs * r ** k * (math.sin(w * (k + 1)) / math.sin(w) if math.sin(w) else k + 1)
def _hs(k, cs, r, w):
    """the response of the two passes together"""
    k = abs(k)
    if w == 0: return cs * cs * (1 + r * r) / (1 - r * r) ** 3 * r ** k * (1 + (1 - r * r) / (1 + r * r) * k) if r else float(k == 0)
    return cs * cs * (1 + r * r) / (1 - r * r) / (1 - 2 * r * r * math.cos(2 * w) + r ** 4) * r ** k * (math.cos(w * k) + (1 - r * r) / (1 + r * r) / math.tan(w) * math.sin(w * k))
def _sym2(x, r, w):
    n = x.shape[-1]; cs = 1 - 2 * r * math.cos(w) + r * r; a = [1.0, -2 * r * math.cos(w), r * r]; dot = lambda y, h: (y * np.asarray(h)).sum(axis=-1, keepdims=True); C, H = lambda k: _hc(k, cs, r, w), lambda k: _hs(k, cs, r, w)
    if n < 3: raise ValueError('the signal is too short')
    y0 = C(0) * x[..., :1] + dot(x, [C(k + 1) for k in range(n)]); y1 = C(0) * x[..., 1:2] + C(1) * x[..., :1] + dot(x, [C(k + 2) for k in range(n)])
    state = lambda p, q: _c(np.concatenate([-a[1] * p - a[2] * q, -a[2] * p], -1)); y = np.concatenate([y0, y1, _run([cs, 0.0, 0.0], a, _c(x[..., 2:]), state(y1, y0))[0]], -1); b = x[..., ::-1]
    z0, z1 = dot(b, [H(k) + H(k + 1) for k in range(n)]), dot(b, [H(k - 1) + H(k + 2) for k in range(n)]); return np.concatenate([_run([cs, 0.0, 0.0], a, _c(y[..., -3::-1]), state(z1, z0))[0][..., ::-1], z1, z0], -1)
def symiirorder2(input, r, omega, precision=-1.0):
    x = _f(input)
    if r >= 1: raise ValueError('r must be less than 1.0')
    if x.ndim > 2: raise ValueError('Input must be 1D or 2D')
    return _like(_sym2(x, r, omega), input)
def _smooth(lamb): xi = 1 - 96 * lamb + 24 * lamb * math.sqrt(3 + 144 * lamb); w = math.atan2(math.sqrt(144 * lamb - 1), math.sqrt(xi)); return (24 * lamb - 1 - math.sqrt(xi)) / (24 * lamb) * math.sqrt(48 * lamb + 24 * lamb * math.sqrt(3 + 144 * lamb)) / math.sqrt(xi), w
def _spl(x, z, k): return k * _sym1(x, -z, z)
_Z3, _Z2 = -2 + math.sqrt(3), -3 + 2 * math.sqrt(2)
def cspline1d(signal, lamb=0.0): return _sym2(_f(signal), *_smooth(lamb)) if lamb != 0 else _spl(_f(signal), _Z3, 6.0)
def qspline1d(signal, lamb=0.0):
    if lamb != 0: raise ValueError('Smoothing quadratic splines not supported yet.')
    return _spl(_f(signal), _Z2, 8.0)
def cspline2d(signal, lamb=0.0, precision=-1.0): x = _f(signal); f = (lambda v: _spl(v, _Z3, 6.0)) if lamb <= 1 / 144 else (lambda v: _sym2(v, *_smooth(lamb))); return _like(_c(f(_c(f(x).T)).T), signal)
def qspline2d(signal, lamb=0.0, precision=-1.0):
    if lamb > 0: raise ValueError('lambda must be negative or zero')
    x = _f(signal); return _like(_c(_spl(_c(_spl(x, _Z2, 8.0).T), _Z2, 8.0).T), signal)
def spline_filter(Iin, lmbda=5.0): h = np.asarray([1.0, 4.0, 1.0]) / 6; return _like(sepfir2d(cspline2d(_f(Iin), lmbda), h, h), Iin)
def sepfir2d(input, hrow, hcol):
    x, r, c = _f(input), _f(hrow), _f(hcol)
    if x.ndim != 2: raise ValueError('the input must be a 2-D array')
    if r.size % 2 != 1 or c.size % 2 != 1: raise ValueError('hrow and hcol must be odd length')
    f = lambda v: _nd.convolve1d(_nd.convolve1d(v, r, axis=1, mode='reflect'), c, axis=0, mode='reflect'); return _like(_by_parts(f, x) if _cx(x) else f(x), input)
def _spline_at(c, x, dx, x0, half, basis):
    c = _f(c); t = (_f(x) - x0) / dx; n = c.size
    if not n: raise ValueError("Spline coefficients 'cj' must not be empty.")
    if not t.size: return t
    if n > 1: p = 2.0 * (n - 1); t = t - np.floor(t / p) * p; t = np.where(t > n - 1, p - t, t)
    else: t = t * 0.0
    j = np.floor(t - half).astype('int64') + 1; r = 0.0
    for i in range(4 if half == 2 else 3): r = r + c[np.clip(j + i, 0, n - 1)] * basis(np.abs(t - (j + i)))
    return r
def cspline1d_eval(cj, newx, dx=1.0, x0=0): return _spline_at(cj, newx, dx, x0, 2, lambda a: np.where(a < 1, 2 / 3 - a * a * (2 - a) / 2, np.where(a < 2, (2 - a) ** 3 / 6, 0.0)))
def qspline1d_eval(cj, newx, dx=1.0, x0=0): return _spline_at(cj, newx, dx, x0, 1.5, lambda a: np.where(a < 0.5, 0.75 - a * a, np.where(a < 1.5, (a - 1.5) ** 2 / 2, 0.0)))
def gauss_spline(x, n): s = (n + 1) / 12; return np.exp(-np.asarray(x).astype('float64') ** 2 / 2 / s) / math.sqrt(2 * math.pi * s)


# ── partial fractions
def _reduce(rtype):
    for names, f in ((('max', 'maximum'), lambda v: max(v, key=lambda q: (complex(q).real, complex(q).imag))), (('min', 'minimum'), lambda v: min(v, key=lambda q: (complex(q).real, complex(q).imag))), (('avg', 'mean'), lambda v: sum(v) / len(v))):
        if rtype in names: return f
    raise ValueError("`rtype` must be one of {'max', 'maximum', 'min', 'minimum', 'avg', 'mean'}")
def _unique(p, tol, rtype):
    f = _reduce(rtype); left = list(p); u, m = [], []
    while left: g = [q for q in left if abs(q - left[0]) <= tol]; left = [q for q in left if abs(q - left[0]) > tol]; u.append(f(g)); m.append(len(g))
    return u, m
def unique_roots(p, tol=1e-3, rtype='min'): u, m = _unique(_l(p), tol, rtype); return _arr(u), np.asarray(m, dtype='int64')
def _divide(u, v):
    u = list(u); q = []
    if len(u) < len(v): return [0.0], u
    for i in range(len(u) - len(v) + 1):
        c = u[i] / v[0]; q.append(c)
        for j, w in enumerate(v): u[i + j] -= c * w
    r = u[len(q):] or [0.0]; return q, r
def _strip(v, end=False):
    v = list(v)
    while v and v[-1 if end else 0] == 0: v.pop(-1 if end else 0)
    return v
def _add(a, b): n = max(len(a), len(b)); return [p + q for p, q in zip([0.0] * (n - len(a)) + a, [0.0] * (n - len(b)) + b)]
def _power(p, m):
    r = [1.0]
    for _ in range(m): r = _mul(r, [1.0, -p])
    return r
def _parts(poles, mult, num):
    """for every pole its residues, by rising power; the derivatives of num / (the other factors) at the pole"""
    out = []
    for i, (p, m) in enumerate(zip(poles, mult)):
        den = [1.0]
        for j, (q, k) in enumerate(zip(poles, mult)):
            if j != i: den = _mul(den, _power(q, k))
        def taylor(c):
            r = []
            for _ in range(m): c, e = _divide(c, [1.0, -p]) if len(c) > 1 else ([0.0], [c[0]]); r.append(e[-1])
            return r
        a, b, t = taylor(num), taylor(den), []
        for k in range(m): t.append((a[k] - sum(t[j] * b[k - j] for j in range(k))) / b[0])
        out += t[::-1]
    return out
def _fractions(b, a, tol, rtype, z):
    b, a = _strip(_l(b), z), _strip(_l(a), z)
    if not a: raise ValueError('Denominator `a` is zero.')
    if a[0] == 0: raise ValueError('First coefficient of determinant `a` must be non-zero.')
    p = sorted(_roots(a), key=abs)
    if not b: return np.zeros(len(p)), _arr(p), np.zeros(0)
    n, d = (b[::-1], a[::-1]) if z else (b, a); k = []
    if len(n) >= len(d): k, n = _divide(n, d)
    u, m = _unique(p, tol, rtype); o = sorted(range(len(u)), key=lambda i: abs(u[i])); u, m = [u[i] for i in o], [m[i] for i in o]; pole = [q for q, c in zip(u, m) for _ in range(c)]; r = _parts([1 / q for q in u] if z else u, m, n)
    r = [v * (-q) ** e / d[0] for v, q, e in zip(r, pole, (i + 1 for c in m for i in range(c)))] if z else [v / d[0] for v in r]; return _arr(r), _arr(pole), _arr(k[::-1] if z else k) if k else np.zeros(0)
def residue(b, a, tol=1e-3, rtype='avg'):
    """b(s) / a(s) as a sum of residues over powers of (s - pole), and a polynomial"""
    return _fractions(b, a, tol, rtype, False)
def residuez(b, a, tol=1e-3, rtype='avg'): return _fractions(b, a, tol, rtype, True)
def _together(r, p, k, tol, rtype, z):
    r, p, k = _l(r), _l(p), _strip(_l(k) if np.size(k) else [], z); f = _reduce(rtype); g = []
    for q in p:
        if g and abs(q - g[-1][0]) <= tol: g[-1].append(g[-1][0])
        else: g.append([q])
    u, m = [f(v) for v in g], [len(v) for v in g]; den = [1.0]
    for q, c in zip(u, m): den = _mul(den, _power(q, c))
    num = [0.0] if not k else _mul(k[::-1], den[::-1]) if z else _mul(k, den); i = 0
    for q, c in zip(u, m):
        rest = [1.0]
        for q2, c2 in zip(u, m):
            if q2 is not q: rest = _mul(rest, _power(q2, c2))
        for e in range(1, c + 1): t = _mul(rest, _power(q, c - e)); num = _add(num, [r[i] * v for v in (t[::-1] if z else t)]); i += 1
    if not z: num = _strip(num) or [0.0]
    return _arr(num[::-1] if z else num), _arr(den)
def invres(r, p, k, tol=1e-3, rtype='avg'): return _together(r, p, k, tol, rtype, False)
def invresz(r, p, k, tol=1e-3, rtype='avg'): return _together(r, p, k, tol, rtype, True)
