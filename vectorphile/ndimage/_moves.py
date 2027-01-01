"""Interpolation by splines, and filters in the frequency domain"""
from __future__ import annotations
import math

import vectorphile.numpy as np
from vectorphile._core import _vp_sci as _S
from vectorphile.ndimage._filters import _axis, _complex, _f, _give, _i, _pad, _seq

_CODE = {'constant': 0, 'nearest': 1, 'mirror': 2, 'reflect': 3, 'grid-mirror': 3, 'wrap': 4, 'grid-constant': 5, 'grid-wrap': 6}


def _check(order, mode):
    if not 0 <= order <= 5: raise RuntimeError('spline order not supported')
    if mode not in _CODE: raise RuntimeError(f'boundary mode not supported: {mode}')
def spline_filter1d(input, order=3, axis=-1, output='float64', mode='mirror'):
    a = np.asarray(input); _check(order, mode); axis = _axis(axis, a.ndim)
    if a.dtype.kind == 'c': return spline_filter1d(a.real, order, axis, 'float64', mode) + 1j * spline_filter1d(a.imag, order, axis, 'float64', mode)
    x = _f(a)
    if order > 1 and a.size: y = np.ascontiguousarray(np.moveaxis(x, axis, -1)).copy(); n = y.shape[-1]; _S.spline_filter(y.size // n, n, order, _CODE[mode], y); x = np.moveaxis(y, -1, axis)
    return _give(x, output, a)
def spline_filter(input, order=3, output='float64', mode='mirror'):
    a = np.asarray(input)
    if order < 2 or order > 5: raise RuntimeError('spline order not supported')
    x = a
    for d in range(a.ndim): x = spline_filter1d(x, order, d, 'float64', mode)
    return x if a.dtype.kind == 'c' else _give(x, output, a)


def _sample(a, coords, order, mode, cval, prefilter, output, shape):
    """the array at coordinates (nd x points)"""
    _check(order, mode)
    if a.ndim < 1: raise RuntimeError('input and output rank must be > 0')
    if a.dtype.kind == 'c': return _complex(lambda x, **k: _sample(x, coords, order, mode, k['cval'], prefilter, None, shape), a, cval=cval)
    x = _f(a); n = coords.shape[1]; out = np.zeros(n)
    if mode == 'constant': top = np.asarray([float(k - 1) for k in a.shape]).reshape(-1, 1); coords = np.where((coords > top) & (coords < top + 1e-11), top, np.where((coords < 0) & (coords > -1e-11), 0.0, coords))    # rounding is not outside
    if n and a.size:
        if prefilter and order > 1:
            if mode in ('nearest', 'grid-constant'): x = _pad(x, [(12, 12)] * x.ndim, ['nearest' if mode == 'nearest' else 'constant'] * x.ndim, cval); coords = coords + 12.0
            x = np.ascontiguousarray(spline_filter(x, order, 'float64', mode))
        _S.spline_eval(x.ndim, _i(x.shape), x, n, np.ascontiguousarray(coords), order, _CODE[mode], float(cval), out)
    return _give(out.reshape(shape), output, a, True)
def _shape(shape, output, a): return tuple(int(s) for s in shape) if shape is not None else output.shape if hasattr(output, 'shape') else a.shape
def _grid(shape): return [g.reshape(-1).astype('float64') for g in np.meshgrid(*(np.arange(n) for n in shape), indexing='ij')]


def map_coordinates(input, coordinates, output=None, order=3, mode='constant', cval=0.0, prefilter=True):
    a, c = np.asarray(input), np.asarray(coordinates).astype('float64')
    if c.shape[0] != a.ndim: raise RuntimeError('invalid shape for coordinate array')
    return _sample(a, c.reshape(a.ndim, -1), order, mode, cval, prefilter, output, c.shape[1:])
def geometric_transform(input, mapping, output_shape=None, output=None, order=3, mode='constant', cval=0.0, prefilter=True, extra_arguments=(), extra_keywords=None):
    import itertools
    a = np.asarray(input); s = _shape(output_shape, output, a); c = np.asarray([[float(v) for v in mapping(p, *extra_arguments, **(extra_keywords or {}))] for p in itertools.product(*map(range, s))]).T; return _sample(a, c, order, mode, cval, prefilter, output, s)
def affine_transform(input, matrix, offset=0.0, output_shape=None, output=None, order=3, mode='constant', cval=0.0, prefilter=True):
    a, M = np.asarray(input), np.asarray(matrix).astype('float64'); n = a.ndim; s = _shape(output_shape, output, a); off = [float(v) for v in _seq(offset, n)]
    if M.ndim == 2 and M.shape[1] == n + 1 and M.shape[0] in (n, n + 1):
        if M.shape[0] == n + 1 and M[n].tolist() != [0.0] * n + [1.0]: raise ValueError(f'Expected homogeneous transformation matrix with shape {M.shape} for image shape {a.shape}, but bottom row was not equal to {[0] * n + [1]}')
        off = M[:n, n].tolist(); M = M[:n, :n]
    G = _grid(s)
    if M.ndim == 1:
        if M.size != n: raise RuntimeError('affine matrix has wrong number of rows')
        c = np.stack([g * m + o for g, m, o in zip(G, M.tolist(), off)])
    else:
        if M.shape[0] != n: raise RuntimeError('affine matrix has wrong number of rows')
        if M.shape[1] != len(s): raise RuntimeError('affine matrix has wrong number of columns')
        c = M @ np.stack(G) + np.asarray(off).reshape(-1, 1)
    return _sample(a, c, order, mode, cval, prefilter, output, s)
def shift(input, shift, output=None, order=3, mode='constant', cval=0.0, prefilter=True): a = np.asarray(input); return _sample(a, np.stack([g - float(v) for g, v in zip(_grid(a.shape), _seq(shift, a.ndim))]), order, mode, cval, prefilter, output, a.shape)
def zoom(input, zoom, output=None, order=3, mode='constant', cval=0.0, prefilter=True, *, grid_mode=False):
    a = np.asarray(input); s = tuple(int(round(n * float(z))) for n, z in zip(a.shape, _seq(zoom, a.ndim))); c = []
    if hasattr(output, 'shape') and tuple(output.shape) != s: raise RuntimeError('output shape not correct')
    for g, n, m in zip(_grid(s), a.shape, s): c.append((g + 0.5) * (n / m) - 0.5 if grid_mode else np.minimum(g * ((n - 1) / (m - 1)), float(n - 1)) if m > 1 else g)
    return _sample(a, np.stack(c), order, mode, cval, prefilter, output, s)
def rotate(input, angle, axes=(1, 0), reshape=True, output=None, order=3, mode='constant', cval=0.0, prefilter=True):
    a = np.asarray(input); n = a.ndim
    if n < 2: raise ValueError('input array should be at least 2D')
    ax = sorted(_axis(q, n) for q in axes)
    if len(ax) != 2 or ax[0] == ax[1]: raise ValueError('axes should contain only two values' if len(axes) != 2 else 'axes must be different')
    q = angle % 360; c, s = {0: (1.0, 0.0), 90: (0.0, 1.0), 180: (-1.0, 0.0), 270: (0.0, -1.0)}.get(q, (math.cos(math.radians(angle)), math.sin(math.radians(angle)))); h, w = a.shape[ax[0]], a.shape[ax[1]]; H, W = h, w
    if reshape: p = [c * u + s * v for u in (0, h) for v in (0, w)]; r = [-s * u + c * v for u in (0, h) for v in (0, w)]; H, W = int(max(p) - min(p) + 0.5), int(max(r) - min(r) + 0.5)
    oh, ow = (H - 1) / 2, (W - 1) / 2; o = ((h - 1) / 2 - (c * oh + s * ow), (w - 1) / 2 - (-s * oh + c * ow)); y = np.moveaxis(a, ax, (0, 1)); rest = y.shape[2:]; y = y.reshape(h, w, -1)
    r = np.stack([affine_transform(y[:, :, i], [[c, s], [-s, c]], o, (H, W), output if isinstance(output, (str, type)) else None, order, mode, cval, prefilter) for i in range(y.shape[2])], axis=2); r = np.moveaxis(r.reshape(H, W, *rest), (0, 1), ax)
    if hasattr(output, 'shape'): output[...] = r; return output
    return r


def _fourier(input, n, axis, output, g):
    """multiply a spectrum by a function of each axis' frequency; along `axis` it may come from a real transform of length n"""
    a = np.asarray(input); axis = _axis(axis, a.ndim); r = a if a.dtype.kind == 'c' else a.astype('float64')
    for d, m in enumerate(a.shape):
        real = d == axis and n >= 0; w = np.arange(m).astype('float64') / n if real else np.where(np.arange(m) < (m + 1) // 2, np.arange(m), np.arange(m) - m).astype('float64') / m; r = r * g(d, w).reshape((m,) + (1,) * (a.ndim - 1 - d))
    if hasattr(output, 'shape'): output[...] = r; return output
    return r if output is None else r.astype(output)
def fourier_gaussian(input, sigma, n=-1, axis=-1, output=None): s = _seq(sigma, np.ndim(input)); return _fourier(input, n, axis, output, lambda d, w: np.exp(-2 * (math.pi * float(s[d]) * w) ** 2))
def fourier_uniform(input, size, n=-1, axis=-1, output=None): s = _seq(size, np.ndim(input)); return _fourier(input, n, axis, output, lambda d, w: np.sinc(w * float(s[d])))
def fourier_shift(input, shift, n=-1, axis=-1, output=None): s = _seq(shift, np.ndim(input)); return _fourier(input, n, axis, output, lambda d, w: np.exp(-2j * math.pi * float(s[d]) * w))
def fourier_ellipsoid(input, size, n=-1, axis=-1, output=None):
    from vectorphile.scipy import special as sp
    a = np.asarray(input); nd = a.ndim; axis = _axis(axis, nd); s = _seq(size, nd)
    if nd > 3: raise NotImplementedError('Only 1d, 2d and 3d inputs are supported')
    q = 0.0
    for d, m in enumerate(a.shape): real = d == axis and n >= 0; w = np.arange(m).astype('float64') / n if real else np.where(np.arange(m) < (m + 1) // 2, np.arange(m), np.arange(m) - m).astype('float64') / m; q = q + ((math.pi * float(s[d]) * w) ** 2).reshape((m,) + (1,) * (nd - 1 - d))
    t = np.sqrt(q); z = np.where(t > 0, t, 1.0); k = np.sin(z) / z if nd == 1 else 2 * sp.jv(1, z) / z if nd == 2 else 3 * (np.sin(z) - z * np.cos(z)) / z ** 3; r = a * np.where(t > 0, k, 1.0)
    if hasattr(output, 'shape'): output[...] = r; return output
    return r if output is None else r.astype(output)
