"""Discrete Fourier transforms of arrays, any length and axis, on the kernel in csrc/vp_fft.h."""
from __future__ import annotations
import math

from vectorphile._core._load import C as _C
from vectorphile._core.complex import ComplexNDArray
from vectorphile._core.ndarray import NDArray, _axis, _last, arange, zeros

_FORWARD, _INVERSE, _REAL, _BACK = range(4)


def _scale(norm, n, inverse):
    if norm not in (None, 'backward', 'ortho', 'forward'): raise ValueError(f"norm must be 'backward', 'ortho' or 'forward', not {norm!r}")
    if norm == 'ortho': return 1.0 / math.sqrt(n)
    return 1.0 / n if inverse == (norm != 'forward') else 1.0


def _float(x):
    return x if x.dtype in ('float32', 'float64') else x.astype('float32')


def _resize(x, n, axis):
    """x cut or filled with zeros to n elements along an axis."""
    have = x.shape[axis]
    if n == have: return x
    if n < 1: raise ValueError(f"cannot transform {n} points")
    lead = (slice(None),) * axis
    if n < have: return x[lead + (slice(0, n),)]
    out = zeros((*x.shape[:axis], n, *x.shape[axis + 1:]), x.dtype)
    out[lead + (slice(0, have),)] = x
    return out


def _run(kind, re, im, axis, n, scale):
    """re and im hold the input; the result has n points along the axis (n // 2 + 1 for _REAL)."""
    code, dtype = ('d' if re.dtype == 'float64' else 'f'), re.dtype
    m = n // 2 + 1 if kind == _REAL else n
    pre, post = math.prod(re.shape[:axis]), math.prod(re.shape[axis + 1:])
    shape = (*re.shape[:axis], m, *re.shape[axis + 1:])
    a = _C.buf(code, pre * m * post)
    b = _C.buf(code, pre * m * post) if kind != _BACK else None
    _C.fft(code, kind, re._get_buf(), None if im is None else im._get_buf(), a, b, pre, n, post, scale)
    a = NDArray(a, shape, None, dtype)
    return a if b is None else ComplexNDArray(a, NDArray(b, shape, None, dtype))


def _check(x):
    if x.ndim == 0: raise ValueError("a transform needs at least one axis")
    return x


def _complex_to_complex(x, n, axis, norm, inverse):
    axis = _axis(axis, _check(x).ndim)
    re, im = (x.real, x.imag) if isinstance(x, ComplexNDArray) else (_float(x), None)
    n = re.shape[axis] if n is None else int(n)
    re = _resize(re, n, axis)
    if im is not None: im = _resize(im, n, axis)
    return _run(_INVERSE if inverse else _FORWARD, re, im, axis, n, _scale(norm, n, inverse))


def fft(x, n=None, axis=-1, norm=None): return _complex_to_complex(x, n, axis, norm, False)
def ifft(x, n=None, axis=-1, norm=None): return _complex_to_complex(x, n, axis, norm, True)


def rfft(x, n=None, axis=-1, norm=None):
    if isinstance(x, ComplexNDArray): raise TypeError("rfft takes real numbers; use fft")
    y, back = _last(_float(_check(x)), axis)
    n = y.shape[-1] if n is None else int(n)
    r = _run(_REAL, _resize(y, n, y.ndim - 1), None, y.ndim - 1, n, _scale(norm, n, False))
    return r if y.shape == x.shape and _axis(axis, x.ndim) == x.ndim - 1 else ComplexNDArray(back(r.real), back(r.imag))


def irfft(x, n=None, axis=-1, norm=None):
    if not isinstance(x, ComplexNDArray): x = ComplexNDArray.from_real(_float(x))
    re, back = _last(_check(x).real, axis)
    im, _ = _last(x.imag, axis)
    n = 2 * (re.shape[-1] - 1) if n is None else int(n)
    if n < 1: raise ValueError(f"cannot transform to {n} points")
    ax = re.ndim - 1
    return back(_run(_BACK, _resize(re, n // 2 + 1, ax), _resize(im, n // 2 + 1, ax), ax, n, _scale(norm, n, True)))


_SWAPPED = {None: 'forward', 'backward': 'forward', 'forward': 'backward', 'ortho': 'ortho'}


def hfft(x, n=None, axis=-1, norm=None):
    """The real spectrum of a signal given by its first half."""
    return irfft(x.conj() if isinstance(x, ComplexNDArray) else x, n, axis, _SWAPPED[norm])


def ihfft(x, n=None, axis=-1, norm=None):
    return rfft(x, n, axis, _SWAPPED[norm]).conj()


def _axes(x, s, axes):
    if axes is None: axes = range(x.ndim) if s is None else range(x.ndim - len(s), x.ndim)
    axes = [_axis(a, x.ndim) for a in ((axes,) if isinstance(axes, int) else axes)]
    s = [None] * len(axes) if s is None else [None if v is None or v == -1 else int(v) for v in ((s,) if isinstance(s, int) else s)]
    if len(s) != len(axes): raise ValueError("one size per axis is needed")
    return list(zip(axes, s))


def fftn(x, s=None, axes=None, norm=None):
    todo = _axes(x, s, axes)
    for a, n in reversed(todo): x = fft(x, n, a, norm)
    return x if todo else ComplexNDArray.from_real(_float(x)) if isinstance(x, NDArray) else x


def ifftn(x, s=None, axes=None, norm=None):
    for a, n in reversed(_axes(x, s, axes)): x = ifft(x, n, a, norm)
    return x


def rfftn(x, s=None, axes=None, norm=None):
    todo = _axes(x, s, axes)
    x = rfft(x, todo[-1][1], todo[-1][0], norm)
    for a, n in reversed(todo[:-1]): x = fft(x, n, a, norm)
    return x


def irfftn(x, s=None, axes=None, norm=None):
    todo = _axes(x, s, axes)
    for a, n in todo[:-1]: x = ifft(x, n, a, norm)
    return irfft(x, todo[-1][1], todo[-1][0], norm)


def fft2(x, s=None, axes=(-2, -1), norm=None): return fftn(x, s, axes, norm)
def ifft2(x, s=None, axes=(-2, -1), norm=None): return ifftn(x, s, axes, norm)
def rfft2(x, s=None, axes=(-2, -1), norm=None): return rfftn(x, s, axes, norm)
def irfft2(x, s=None, axes=(-2, -1), norm=None): return irfftn(x, s, axes, norm)


def roll(x, shift, axis):
    """x with its elements moved along one axis, those pushed out coming back in at the other end."""
    if isinstance(x, ComplexNDArray): return ComplexNDArray(roll(x.real, shift, axis), roll(x.imag, shift, axis))
    axis = _axis(axis, x.ndim); n = x.shape[axis]
    k = shift % n if n else 0
    if not k: return x.copy()
    lead = (slice(None),) * axis
    out = type(x)(_C.buf(x._codes().typecode, x.size), x.shape, None, x.dtype)
    out[lead + (slice(k, None),)] = x[lead + (slice(None, n - k),)]
    out[lead + (slice(None, k),)] = x[lead + (slice(n - k, None),)]
    return out


def _shift(x, axes, inverse):
    for a in range(x.ndim) if axes is None else (axes,) if isinstance(axes, int) else axes:
        n = x.shape[a]
        x = roll(x, n - n // 2 if inverse else n // 2, a)
    return x


def fftshift(x, axes=None): return _shift(x, axes, False)
def ifftshift(x, axes=None): return _shift(x, axes, True)


def fftfreq(n, d=1.0, dtype='float32'):
    k = arange(n, dtype='float64')
    k[(n + 1) // 2:] = k[(n + 1) // 2:] - float(n)
    return (k / (n * d)).astype(dtype)


def rfftfreq(n, d=1.0, dtype='float32'):
    return (arange(n // 2 + 1, dtype='float64') / (n * d)).astype(dtype)
