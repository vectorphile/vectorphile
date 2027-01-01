"""Signals: filters and their design, convolution, spectra, short-time transforms, peaks, waveforms, linear systems. Names, arguments and results are
those of scipy.signal. Arrays give arrays, tensors give tensors."""
from vectorphile.scipy._base import tensors as _tensors
from vectorphile.signal import _design, _filtering, _peaks, _spectral, _systems, _waves, windows

__all__ = ['windows']
for _m in (_design, _filtering, _spectral, _peaks, _waves, _systems):
    for _n, _v in list(vars(_m).items()):
        if _n[0] != '_' and callable(_v) and getattr(_v, '__module__', None) == _m.__name__: globals()[_n] = _v if isinstance(_v, type) else _tensors(_v); __all__.append(_n)
get_window = windows.get_window; __all__.append('get_window')
sosfreqz = freqz_sos  # noqa: F821
if 'sosfreqz' not in __all__: __all__.append('sosfreqz')
del _m, _n, _v


def fft(x):
    from vectorphile.fft import fft as f
    return f(x)
def ifft(x):
    from vectorphile.fft import ifft as f
    return f(x)
def fftfreq(n=None, d=1.0, N=None):
    from vectorphile.fft import fftfreq as f
    return f(N if N is not None else n, d)
def hann_window(n):
    from vectorphile.core.tensor import Tensor
    return Tensor(windows.hann(n).astype('float32'))
