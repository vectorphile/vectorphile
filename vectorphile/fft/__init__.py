"""Fourier transforms of tensors, with the names and arguments of torch.fft. All of them have gradients."""
from vectorphile._core import fft as _f
from vectorphile._core.complex import ComplexNDArray
from vectorphile._core.ndarray import NDArray, array as _array, full as _full
from vectorphile.core.engine import record, wrap
from vectorphile.core.tensor import Tensor

_SWAPPED = _f._SWAPPED


def _data(x):
    x = getattr(x, '_data', x)
    if hasattr(x, '_ensure_cpu'): x = x._ensure_cpu()
    return x if isinstance(x, (NDArray, ComplexNDArray)) else _array(x)


# ── transforms along one axis ─────────────────────────────────────────────────
# The gradient of a transform is the transform the other way with the other scale. It has as many points as the transform; the
# gradient of cutting the input is filling with zeros, and the other way round.

def _apply(name, vjp, input, n, dim, norm):
    d = _data(input); y = getattr(_f, name)(d, n, dim, norm)
    return record(y, (input,), vjp, (n or (y.shape[dim] if name != 'rfft' else d.shape[dim]), d.shape[dim], dim, norm)) if isinstance(input, Tensor) else wrap(y)


def _go(name, g, n, dim, norm): return globals()[name](g, n, dim, norm) if isinstance(g, Tensor) else getattr(_f, name)(g, n, dim, norm)


def _length(x, m, dim):
    """x cut or filled with zeros to m elements"""
    have = x.shape[dim]
    if have == m: return x
    if isinstance(x, Tensor):
        if m < have: return x.narrow(dim, 0, m)
        sh = list(x.shape); sh[dim] = m - have; d = _data(x); z = _full(tuple(sh), 0, (d.real if isinstance(d, ComplexNDArray) else d).dtype)
        from vectorphile.core.ops import cat
        return cat([x, wrap(ComplexNDArray.from_real(z) if isinstance(d, ComplexNDArray) else z)], dim)
    if isinstance(x, ComplexNDArray): return ComplexNDArray(_length(x.real, m, dim), _length(x.imag, m, dim))
    return _f._resize(x, m, dim % x.ndim)


def _middle(g, n, dim, k):
    """The spectrum g (n // 2 + 1 points) with the points that stand for two of the full spectrum multiplied by k"""
    m = n // 2 + 1; w = _full((m,), k, (_data(g).real).dtype); w[0] = 1.0
    if n % 2 == 0: w[m - 1] = 1.0
    return g * w.reshape((m,) + (1,) * (g.ndim - 1 - dim % g.ndim))


def _v_fft(g, n, m, dim, norm): return _length(_go('ifft', g, None, dim, _SWAPPED[norm]), m, dim)
def _v_ifft(g, n, m, dim, norm): return _length(_go('fft', g, None, dim, _SWAPPED[norm]), m, dim)
def _v_rfft(g, n, m, dim, norm): return _length(_go('irfft', _middle(g, n, dim, 0.5), n, dim, _SWAPPED[norm]), m, dim)
def _v_irfft(g, n, m, dim, norm): return _length(_middle(_go('rfft', g, None, dim, _SWAPPED[norm]), n, dim, 2.0), m, dim)


def fft(input, n=None, dim=-1, norm=None):
    """Transform along one axis; the input is cut or filled with zeros to n points."""
    return _apply('fft', _v_fft, input, n, dim, norm)


def ifft(input, n=None, dim=-1, norm=None):
    """The inverse of fft."""
    return _apply('ifft', _v_ifft, input, n, dim, norm)


def rfft(input, n=None, dim=-1, norm=None):
    """Transform of real numbers: the first n // 2 + 1 of the spectrum, the rest mirrors it."""
    return _apply('rfft', _v_rfft, input, n, dim, norm)


def irfft(input, n=None, dim=-1, norm=None):
    """The inverse of rfft; n is the length of the result (needed when it is odd)."""
    return _apply('irfft', _v_irfft, input, n, dim, norm)


def _tensor(x): return x if isinstance(x, Tensor) else wrap(_data(x))


def hfft(input, n=None, dim=-1, norm=None):
    """Transform of a signal with Hermitian symmetry, given by its first half; the result is real."""
    return irfft(_tensor(input).conj(), n, dim, _SWAPPED[norm])


def ihfft(input, n=None, dim=-1, norm=None):
    """The inverse of hfft."""
    return rfft(input, n, dim, _SWAPPED[norm]).conj()


# ── transforms along several axes ─────────────────────────────────────────────

def fftn(input, s=None, dim=None, norm=None):
    """Transform over several axes, all of them by default."""
    x = _tensor(input)
    for a, n in reversed(_f._axes(x, s, dim)): x = fft(x, n, a, norm)
    return x if isinstance(x._data, ComplexNDArray) else wrap(ComplexNDArray.from_real(_f._float(_data(x))))


def ifftn(input, s=None, dim=None, norm=None):
    """The inverse of fftn."""
    x = _tensor(input)
    for a, n in reversed(_f._axes(x, s, dim)): x = ifft(x, n, a, norm)
    return x


def rfftn(input, s=None, dim=None, norm=None):
    """Transform of real numbers over several axes; the last of them keeps n // 2 + 1 points."""
    x = _tensor(input); todo = _f._axes(x, s, dim); x = rfft(x, todo[-1][1], todo[-1][0], norm)
    for a, n in reversed(todo[:-1]): x = fft(x, n, a, norm)
    return x


def irfftn(input, s=None, dim=None, norm=None):
    """The inverse of rfftn."""
    x = _tensor(input); todo = _f._axes(x, s, dim)
    for a, n in todo[:-1]: x = ifft(x, n, a, norm)
    return irfft(x, todo[-1][1], todo[-1][0], norm)


def fft2(input, s=None, dim=(-2, -1), norm=None):
    """Transform over two axes."""
    return fftn(input, s, dim, norm)


def ifft2(input, s=None, dim=(-2, -1), norm=None):
    """The inverse of fft2."""
    return ifftn(input, s, dim, norm)


def rfft2(input, s=None, dim=(-2, -1), norm=None):
    """Transform of real numbers over two axes."""
    return rfftn(input, s, dim, norm)


def irfft2(input, s=None, dim=(-2, -1), norm=None):
    """The inverse of rfft2."""
    return irfftn(input, s, dim, norm)


# ── helpers ───────────────────────────────────────────────────────────────────

def _shifted(input, dim, inverse):
    r = _f._shift(_data(input), dim, inverse)
    return record(r, (input,), _v_shift, (dim, not inverse)) if isinstance(input, Tensor) else wrap(r)


def _v_shift(g, dim, inverse): return _shifted(g, dim, inverse) if isinstance(g, Tensor) else _f._shift(g, dim, inverse)


def fftshift(input, dim=None):
    """Move the zero frequency to the middle."""
    return _shifted(input, dim, False)


def ifftshift(input, dim=None):
    """The inverse of fftshift."""
    return _shifted(input, dim, True)


def fftfreq(n, d=1.0, dtype='float32'):
    """The frequencies of the points of fft, for samples d apart."""
    return wrap(_f.fftfreq(n, d, dtype))


def rfftfreq(n, d=1.0, dtype='float32'):
    """The frequencies of the points of rfft."""
    return wrap(_f.rfftfreq(n, d, dtype))


__all__ = ['fft', 'ifft', 'rfft', 'irfft', 'hfft', 'ihfft', 'fft2', 'ifft2', 'rfft2', 'irfft2', 'fftn', 'ifftn', 'rfftn', 'irfftn',
           'fftshift', 'ifftshift', 'fftfreq', 'rfftfreq']
