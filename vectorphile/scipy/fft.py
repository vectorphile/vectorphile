"""Fourier, cosine, sine and Hankel transforms with the names and arguments of scipy.fft. Tensors stay tensors and keep their gradients."""
from __future__ import annotations
import contextlib
import math
import warnings
from bisect import bisect_left, bisect_right

import vectorphile.fft as _T
import vectorphile.numpy as np
from vectorphile._core import _vp_sci as _S
from vectorphile._core._load import C as _K
from vectorphile._core.complex import ComplexNDArray
from vectorphile.core.engine import record
from vectorphile.scipy._base import is_tensor, tensors
from vectorphile.scipy.special import loggamma as _lg

_MODES = {None: 'forward', 'backward': 'forward', 'ortho': 'ortho', 'forward': 'backward'}


def _norm(norm):
    if norm not in _MODES: raise ValueError(f'Invalid norm value {norm!r}; should be "backward", "ortho" or "forward"')
    return norm or 'backward'


def _workers(w):
    if w is not None and (not isinstance(w, int) or w == 0): raise ValueError('workers must be a whole number other than 0')


# ── Fourier ──────────────────────────────────────────────────────────────────

def _line(name, text):
    t, a = getattr(_T, name), getattr(np.fft, name)

    def f(x, n=None, axis=-1, norm=None, overwrite_x=False, workers=None, *, plan=None):
        _workers(workers); norm = _norm(norm)
        if n is not None and n < 1: raise ValueError(f'invalid number of data points ({n}) specified')
        return t(x, n, axis, norm) if is_tensor(x) else a(np.asarray(x), n, axis, norm)
    f.__name__ = f.__qualname__ = name; f.__doc__ = text; return f


fft = _line('fft', 'The discrete Fourier transform along an axis')
ifft = _line('ifft', 'The inverse of fft')
rfft = _line('rfft', 'fft of real numbers: only the n // 2 + 1 frequencies that differ')
irfft = _line('irfft', 'The inverse of rfft, n real numbers')
hfft = _line('hfft', 'fft of a signal with Hermitian symmetry: a real spectrum')
ihfft = _line('ihfft', 'The inverse of hfft')


def _axes(x, s, axes):
    nd = x.ndim
    if s is not None: s = [int(v) for v in (s if hasattr(s, '__iter__') else (s,))]
    if axes is None: axes = list(range(nd)) if s is None else list(range(nd - len(s), nd))
    else: axes = [int(v) for v in (axes if hasattr(axes, '__iter__') else (axes,))]
    if s is not None and len(s) > nd: raise ValueError('shape requires more axes than are present')
    if s is not None and len(s) != len(axes): raise ValueError('when given, axes and shape arguments have to be of the same length')
    if any(not -nd <= a < nd for a in axes): raise ValueError('axes exceeds dimensionality of input')
    axes = [a % nd for a in axes]
    if len(set(axes)) != len(axes): raise ValueError('all axes must be unique')
    if s is not None: s = [x.shape[a] if v == -1 else v for v, a in zip(s, axes)]
    if s is not None and any(v < 1 for v in s): raise ValueError(f'invalid number of data points ({s}) specified')
    return s, axes


def _conj(x): return x.conj() if is_tensor(x) else np.conj(x)


def _block(name, text, two):
    kind = name.rstrip('2n'); one = 'ifft' if kind in ('ifft', 'irfft') else 'fft'

    def run(x, s, axes, norm, workers):
        _workers(workers); norm = _norm(norm); x = x if is_tensor(x) else np.asarray(x); s, axes = _axes(x, s, axes)
        if not axes:
            if kind in ('fft', 'ifft'): return x.astype('complex128') if not is_tensor(x) else x
            raise ValueError('at least 1 axis must be transformed')
        size = s or [None] * len(axes); call = globals()
        if kind in ('fft', 'ifft'):
            for n, a in zip(size, axes): x = call[kind](x, n, a, norm)
            return x
        if kind in ('rfft', 'ihfft'):
            x = rfft(x, size[-1], axes[-1], norm if kind == 'rfft' else _MODES[norm])
            for n, a in zip(size[:-1], axes[:-1]): x = fft(x, n, a, norm if kind == 'rfft' else _MODES[norm])
            return x if kind == 'rfft' else _conj(x)
        if kind == 'hfft': x = _conj(x); norm = _MODES[norm]
        for n, a in zip(size[:-1], axes[:-1]): x = ifft(x, n, a, norm)
        return irfft(x, size[-1], axes[-1], norm)
    if two:
        def f(x, s=None, axes=(-2, -1), norm=None, overwrite_x=False, workers=None, *, plan=None): return run(x, s, axes, norm, workers)
    else:
        def f(x, s=None, axes=None, norm=None, overwrite_x=False, workers=None, *, plan=None): return run(x, s, axes, norm, workers)
    f.__name__ = f.__qualname__ = name; f.__doc__ = text; return f


for _k, _w in (('fft', 'Fourier transform'), ('ifft', 'Inverse Fourier transform'), ('rfft', 'Fourier transform of real numbers'), ('irfft', 'Inverse of the transform of real numbers'),
               ('hfft', 'Fourier transform of a signal with Hermitian symmetry'), ('ihfft', 'Inverse of the transform of a Hermitian signal')):
    globals()[_k + '2'] = _block(_k + '2', _w + ' along two axes', True); globals()[_k + 'n'] = _block(_k + 'n', _w + ' along several axes', False)


def fftfreq(n, d=1.0, *, xp=None, device=None): return np.fft.fftfreq(n, d)
def rfftfreq(n, d=1.0, *, xp=None, device=None): return np.fft.rfftfreq(n, d)
def fftshift(x, axes=None): return _T.fftshift(x, axes) if is_tensor(x) else np.fft.fftshift(x, axes)
def ifftshift(x, axes=None): return _T.ifftshift(x, axes) if is_tensor(x) else np.fft.ifftshift(x, axes)


def _smooth(limit, primes, cache={}):
    """All numbers up to the limit with no other prime factors"""
    top, known = cache.get(primes, (0, []))
    if top < limit:
        top = max(1024, 2 * limit); known = [1]
        for p in primes:
            for v in known:                         # grows while it is read: v, v p, v p p ...
                if v * p <= top: known.append(v * p)
        known.sort(); cache[primes] = top, known
    return known


def _size(target):
    import operator
    n = operator.index(target)
    if n < 0: raise ValueError('Target length must be positive')
    return n


def next_fast_len(target, real=False):
    """The smallest size not below target that transforms fast"""
    n = _size(target)
    if n <= 6: return n
    k = _smooth(n, (2, 3, 5) if real else (2, 3, 5, 7, 11)); i = bisect_left(k, n)
    return k[i]


def prev_fast_len(target, real=False):
    """The largest size not above target that transforms fast"""
    n = _size(target)
    if n <= 6: return n
    k = _smooth(n, (2, 3, 5) if real else (2, 3, 5, 7, 11)); return k[bisect_right(k, n) - 1]


# ── cosine and sine ──────────────────────────────────────────────────────────

def _phase(n, start, step, dtype):
    """exp(-i (start + step k)) for k < n"""
    w = start + step * np.arange(n).astype('float64'); return ComplexNDArray(np.cos(w).astype(dtype), -np.sin(w).astype(dtype))


def _signs(n, dtype): s = np.ones(n, dtype=dtype); s[1::2] = -1; return s


def _line_of(x, sine, type):
    """The plain transform along the last axis; _vp_sci.dct does what is around the Fourier transform"""
    n = x.shape[-1]; F = np.fft; dt = x.dtype; one = int(str(dt) == 'float32')
    if type == 1:
        if not sine: return F.rfft(np.concatenate([x, x[..., n - 2:0:-1]], axis=-1)).real
        z = np.zeros(x.shape[:-1] + (1,), dtype=dt); return -F.rfft(np.concatenate([z, x, z, -x[..., ::-1]], axis=-1)).imag[..., 1:n + 1]
    if n == 1 and type in (2, 3): return x * (2.0 if type == 2 else 1.0)
    if type == 4 and n % 2:
        if sine: return _line_of(x[..., ::-1], 0, 4) * _signs(n, dt)
        return (F.fft(x * _phase(n, 0.0, math.pi / (2 * n), dt), 2 * n)[..., :n] * _phase(n, math.pi / (4 * n), math.pi / (2 * n), dt)).real * 2.0
    # a block of rows at a time through the same three small buffers: only the result needs fresh memory
    rows, code, size = x.size // n, 'f' if one else 'd', 4 if one else 8; y = np.empty(x.shape, dtype=dt)
    if not rows: return y
    step = min(rows, max(1, 160_000 // n)); m = n // 2 if type == 4 else n // 2 + 1; v, re, im = (np.empty(k, dtype=dt)._get_buf() for k in (step * n, step * m, step * m)); w = np.empty(step * m, dtype=dt)._get_buf() if type == 4 else None
    a, b = memoryview(np.ascontiguousarray(x)._get_buf()).cast('B'), memoryview(y._get_buf()).cast('B')
    for r in range(0, rows, step):
        k = min(step, rows - r); i, o = (u[r * n * size:(r + k) * n * size] for u in (a, b))
        if type == 2: _S.dct(0, one, sine, k, n, i, v, None, None); _K.fft(code, 2, v, None, re, im, k, n, 1, 1.0); _S.dct(1, one, sine, k, n, None, o, re, im)
        elif type == 3: _S.dct(2, one, sine, k, n, i, None, re, im); _K.fft(code, 3, re, im, v, None, k, n, 1, 1.0 / n); _S.dct(3, one, sine, k, n, v, o, None, None)
        else: _S.dct(4, one, sine, k, n, i, None, re, im); _K.fft(code, 0, re, im, v, w, k, m, 1, 1.0); _S.dct(5, one, sine, k, n, None, o, v, w)
    return y


def _raw(x, sine, type, axis):
    if isinstance(x, ComplexNDArray): return ComplexNDArray(_raw(x.real, sine, type, axis), _raw(x.imag, sine, type, axis))
    if axis == x.ndim - 1: return _line_of(x, sine, type)
    return np.ascontiguousarray(np.moveaxis(_line_of(np.ascontiguousarray(np.moveaxis(x, axis, -1)), sine, type), -1, axis))


def _ends(x, axis, first, last):
    """x with its first and last element along the axis multiplied"""
    if first == last == 1: return x
    n = x.shape[axis]; w = np.ones(n, dtype='float32' if '32' in str(x.dtype) or '64' in str(x.dtype) and 'complex' in str(x.dtype) else 'float64'); w[0] *= first; w[n - 1] *= last
    w = w.reshape((n,) + (1,) * (x.ndim - 1 - axis))
    if is_tensor(x):
        from vectorphile.core.tensor import Tensor
        w = Tensor(w)
    return x * w


def _op(x, sine, type, axis): return record(_raw(np.asarray(_data(x)), sine, type, axis), (x,), _back, (sine, type, axis)) if is_tensor(x) else _raw(x, sine, type, axis)
def _data(x): return _T._data(x)


def _back(g, sine, type, axis):
    """The transposed matrix: the sibling transform with other weights at one end"""
    if type == 1 and not sine: return _ends(_op(_ends(g, axis, 1, 1) if g.shape[axis] < 2 else _mid(g, axis, 0.5), 0, 1, axis), axis, 0.5, 0.5) * 2.0
    if type == 2: return _op(_ends(g, axis, *((1, 2) if sine else (2, 1))), sine, 3, axis)
    if type == 3: return _ends(_op(g, sine, 2, axis), axis, *((1, 0.5) if sine else (0.5, 1)))
    return _op(g, sine, type, axis)


def _mid(g, axis, k): return _ends(g, axis, 1 / k, 1 / k) * k


def _one(x, sine, type, n, axis, norm, inverse, ortho):
    if type not in (1, 2, 3, 4): raise ValueError(f'invalid transform type ({type})')
    norm = _norm(norm); ortho = norm == 'ortho' if ortho is None else ortho
    if inverse: type = {2: 3, 3: 2}.get(type, type); norm = _MODES[norm]
    if n is not None and n != x.shape[axis]:
        if n < 1: raise ValueError(f'invalid number of data points ({n}) specified')
        x = _T._length(x, int(n), axis)
    n = x.shape[axis]
    if n < 1 or type == 1 and not sine and n < 2: raise ValueError(f'invalid number of data points ({n}) specified' if n < 1 else 'DCT-I is not defined for size < 2')
    r = math.sqrt(2)
    if ortho:
        if type == 1 and not sine: x = _ends(x, axis, r, r)
        if type == 3: x = _ends(x, axis, *((1, r) if sine else (r, 1)))
    y = _op(x, sine, type, axis); m = 2 * (n + (0 if type > 1 else 1 if sine else -1))
    if ortho:
        if type == 1 and not sine: y = _ends(y, axis, 1 / r, 1 / r)
        if type == 2: y = _ends(y, axis, *((1, 1 / r) if sine else (1 / r, 1)))
    return y if norm == 'backward' else y * (1 / m if norm == 'forward' else 1 / math.sqrt(m))


def _take(x):
    if is_tensor(x): return x if x.dtype.is_floating_point or x.dtype.is_complex else x.double()
    x = np.asarray(x)
    if isinstance(x, ComplexNDArray) or x.dtype.kind == 'c': return x
    return x if x.dtype.kind == 'f' and '16' not in str(x.dtype) else x.astype('float32' if '16' in str(x.dtype) and x.dtype.kind == 'f' else 'float64')


def _family(name, sine, inverse):
    def f(x, type=2, n=None, axis=-1, norm=None, overwrite_x=False, workers=None, orthogonalize=None):
        _workers(workers); x = _take(x)
        if not -x.ndim <= axis < x.ndim: raise IndexError('axis is out of range')
        return _one(x, sine, type, n, axis % x.ndim, norm, inverse, orthogonalize)

    def g(x, type=2, s=None, axes=None, norm=None, overwrite_x=False, workers=None, *, orthogonalize=None):
        _workers(workers); x = _take(x); s, axes = _axes(x, s, axes)
        for n, a in zip(s or [None] * len(axes), axes): x = _one(x, sine, type, n, a, norm, inverse, orthogonalize)
        return x
    what = f"{'Inverse ' if inverse else ''}discrete {'sine' if sine else 'cosine'} transform of type 1, 2, 3 or 4"
    f.__name__ = f.__qualname__ = name; g.__name__ = g.__qualname__ = name + 'n'; f.__doc__ = what + ' along an axis'; g.__doc__ = what + ' along several axes'; return f, g


dct, dctn = _family('dct', 0, False)
idct, idctn = _family('idct', 0, True)
dst, dstn = _family('dst', 1, False)
idst, idstn = _family('idst', 1, True)


# ── Hankel (Hamilton's FFTLog) ───────────────────────────────────────────────

def _coefficients(n, dln, mu, offset, q, inverse):
    xp, xm = (mu + 1 + q) / 2, (mu + 1 - q) / 2; y = np.linspace(0, math.pi * (n // 2) / (n * dln), n // 2 + 1); lp = np.asarray(_lg(xp + 1j * y)); lm = np.asarray(_lg(xm + 1j * y))
    a = np.exp(lp.real - lm.real + math.log(2) * q); w = lp.imag + lm.imag + y * 2 * (math.log(2) - offset); re, im = a * np.cos(w), a * np.sin(w)
    if n % 2 == 0: im[-1] = 0
    if not (math.isfinite(float(re[0])) and math.isfinite(float(im[0]))):
        from vectorphile.scipy.special import poch
        re[0] = 2 ** q * float(poch(xm, xp - xm)); im[0] = 0
    if math.isinf(float(re[0])) and not inverse: warnings.warn('singular transform; consider changing the bias', stacklevel=3); re[0] = 0
    elif float(re[0]) == 0 and inverse: warnings.warn('singular inverse transform; consider changing the bias', stacklevel=3); re[0] = math.inf
    return ComplexNDArray(re, im)


def _hankel(a, dln, mu, offset, q, inverse):
    a = np.asarray(a); a = a if a.dtype.kind == 'f' else a.astype('float64'); n = a.shape[-1]; j = (np.arange(n) - (n - 1) / 2) * dln
    if q: a = a * np.exp(q * (j + offset) if inverse else -q * j)
    u = _coefficients(n, dln, mu, offset, q, inverse); f = np.fft.rfft(a); r = np.fft.irfft(f / np.conj(u) if inverse else f * u, n)[..., ::-1]
    if q: r = r * np.exp(q * j if inverse else -q * (j + offset))
    return r


@tensors
def fht(a, dln, mu, offset=0.0, bias=0.0):
    """The fast Hankel transform of a signal sampled at logarithmic steps dln"""
    return _hankel(a, dln, mu, offset, bias, False)


@tensors
def ifht(A, dln, mu, offset=0.0, bias=0.0):
    """The inverse of fht"""
    return _hankel(A, dln, mu, offset, bias, True)


def fhtoffset(dln, mu, initial=0.0, bias=0.0):
    """The offset nearest to `initial` with little ringing"""
    y = math.pi / (2 * dln); a, b = (np.asarray(_lg(np.asarray([(mu + 1 + s * bias) / 2 + 1j * y]))).imag[0] for s in (1, -1))
    arg = (math.log(2) - initial) / dln + (float(a) + float(b)) / math.pi; return initial + (arg - round(arg)) * dln


# ── who computes, and with how many threads ──────────────────────────────────

_threads = [1]
def get_workers(): return _threads[-1]


@contextlib.contextmanager
def set_workers(workers):
    """The number of threads asked for inside the block. vectorphile's transforms choose their own number; the value is only remembered."""
    import operator
    import os
    w = operator.index(workers); n = os.cpu_count() or 1
    if w < 0:
        if w < -n: raise ValueError(f'workers value out of range; got {w}, must not be less than {-n}')
        w += 1 + n
    elif w == 0: raise ValueError('number of workers must not be zero')
    _threads.append(w)
    try: yield
    finally: _threads.pop()


def _backend(b):
    if b != 'scipy' and not hasattr(b, '__ua_domain__'): raise ValueError(f'{b!r} is not a backend')
def set_backend(backend, coerce=False, only=False):
    """Accepted for compatibility: vectorphile computes every transform itself"""
    _backend(backend); return contextlib.nullcontext()
def skip_backend(backend): _backend(backend); return contextlib.nullcontext()
def set_global_backend(backend, coerce=False, only=False, try_last=False): _backend(backend)
def register_backend(backend): _backend(backend)


__all__ = [k + e for k in ('fft', 'ifft', 'rfft', 'irfft', 'hfft', 'ihfft') for e in ('', '2', 'n')] + [
    'fftfreq', 'rfftfreq', 'fftshift', 'ifftshift', 'next_fast_len', 'prev_fast_len', 'dct', 'idct', 'dst', 'idst', 'dctn', 'idctn', 'dstn', 'idstn', 'fht', 'ifht', 'fhtoffset',
    'set_backend', 'skip_backend', 'set_global_backend', 'register_backend', 'get_workers', 'set_workers']
