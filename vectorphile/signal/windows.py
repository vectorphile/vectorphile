"""Window functions"""
from __future__ import annotations
import cmath
import functools
import math

import vectorphile.numpy as np
from vectorphile.scipy import special as _sp

__all__ = ['boxcar', 'triang', 'parzen', 'bohman', 'blackman', 'nuttall', 'blackmanharris', 'flattop', 'bartlett', 'barthann', 'hamming', 'kaiser', 'kaiser_bessel_derived', 'gaussian', 'general_gaussian',
           'general_cosine', 'general_hamming', 'chebwin', 'cosine', 'hann', 'exponential', 'tukey', 'taylor', 'get_window', 'dpss', 'lanczos']
_PI = math.pi


def _window(f):
    """The periodic form (sym=False) is a symmetric window one longer without its last value"""
    @functools.wraps(f)
    def g(M, *a, sym=True, xp=None, device=None, **k):
        if a and isinstance(a[-1], bool) and len(a) >= f.__code__.co_argcount: *a, sym = a
        if int(M) != M or M < 0: raise ValueError('Window length M must be a non-negative integer')
        M = int(M)
        if M <= 1: return np.ones(M)
        w = f(M if sym else M + 1, *a, **k); return w if sym else w[:-1].copy()
    return g
def _n(M): return np.arange(M).astype('float64')


@_window
def general_cosine(M, a): x = _n(M) * (2 * _PI / (M - 1)) - _PI; return sum(c * np.cos(k * x) for k, c in enumerate(a))
@_window
def boxcar(M): return np.ones(M)
@_window
def triang(M): n = np.arange(1, (M + 1) // 2 + 1).astype('float64'); w = (2 * n - 1) / M if M % 2 == 0 else 2 * n / (M + 1); return np.concatenate([w, w[::-1] if M % 2 == 0 else w[:-1][::-1]])
@_window
def parzen(M): n = np.abs(_n(M) - (M - 1) / 2); r = 2 * n / M; return np.where(n <= (M - 1) / 4, 1 - 6 * r ** 2 + 6 * r ** 3, 2 * (1 - r) ** 3)
@_window
def bohman(M): x = np.abs(2 * _n(M) / (M - 1) - 1); w = (1 - x) * np.cos(_PI * x) + np.sin(_PI * x) / _PI; w[0] = w[-1] = 0.0; return w
@_window
def bartlett(M): n = _n(M); return np.where(n <= (M - 1) / 2, 2 * n / (M - 1), 2 - 2 * n / (M - 1))
@_window
def barthann(M): f = np.abs(_n(M) / (M - 1) - 0.5); return 0.62 - 0.48 * f + 0.38 * np.cos(2 * _PI * f)
def general_hamming(M, alpha, sym=True, **k): return general_cosine(M, [alpha, 1 - alpha], sym=sym)
def blackman(M, sym=True, **k): return general_cosine(M, [0.42, 0.50, 0.08], sym=sym)
def nuttall(M, sym=True, **k): return general_cosine(M, [0.3635819, 0.4891775, 0.1365995, 0.0106411], sym=sym)
def blackmanharris(M, sym=True, **k): return general_cosine(M, [0.35875, 0.48829, 0.14128, 0.01168], sym=sym)
def flattop(M, sym=True, **k): return general_cosine(M, [0.21557895, 0.41663158, 0.277263158, 0.083578947, 0.006947368], sym=sym)
def hamming(M, sym=True, **k): return general_hamming(M, 0.54, sym)
def hann(M, sym=True, **k): return general_hamming(M, 0.5, sym)
@_window
def kaiser(M, beta): h = (M - 1) / 2; return _sp.i0(beta * np.sqrt(np.maximum(1 - ((_n(M) - h) / h) ** 2, 0.0))) / float(_sp.i0(beta))
def kaiser_bessel_derived(M, beta, *, sym=True, **k):
    if not sym: raise ValueError('Kaiser-Bessel Derived windows are only defined for symmetric shapes')
    if M < 1: return np.zeros(0)
    if M % 2: raise ValueError('Kaiser-Bessel Derived windows are only defined for even number of points')
    c = np.cumsum(kaiser(M // 2 + 1, beta)); h = np.sqrt(c[:-1] / float(c[-1])); return np.concatenate([h, h[::-1]])
@_window
def gaussian(M, std): return np.exp(-0.5 * ((_n(M) - (M - 1) / 2) / std) ** 2)
@_window
def general_gaussian(M, p, sig): return np.exp(-0.5 * np.abs((_n(M) - (M - 1) / 2) / sig) ** (2 * p))
@_window
def cosine(M): return np.sin(_PI / M * (_n(M) + 0.5))
@_window
def lanczos(M): return np.sinc(2 * _n(M) / (M - 1) - 1)
def exponential(M, center=None, tau=1.0, sym=True, **k):
    if sym and center is not None: raise ValueError('If sym==True, center must be None.')
    if M <= 1: return np.ones(M)
    return np.exp(-np.abs(_n(M) - ((M if sym else M + 1) - 1) / 2 if center is None else _n(M) - center) / tau)
@_window
def tukey(M, alpha=0.5):
    if alpha <= 0: return np.ones(M)
    if alpha >= 1: return hann(M)
    n = _n(M); e = alpha * (M - 1) / 2; k = math.floor(e); m = np.minimum(n, M - 1 - n); return np.where(m <= k, 0.5 * (1 + np.cos(_PI * (m / e - 1))), 1.0)
@_window
def chebwin(M, at):
    o = M - 1; b = math.cosh(math.acosh(10 ** (abs(at) / 20)) / o); p = []
    for k in range(M): x = b * math.cos(_PI * k / M); p.append(math.cosh(o * math.acosh(x)) if x > 1 else (2 * (M % 2) - 1) * math.cosh(o * math.acosh(-x)) if x < -1 else math.cos(o * math.acos(x)))
    if M % 2: w = np.fft.fft(np.asarray(p)).real; n = (M + 1) // 2; w = np.concatenate([w[1:n][::-1], w[:n]])
    else: w = np.fft.fft(np.asarray([v * cmath.exp(1j * _PI / M * k) for k, v in enumerate(p)])).real; n = M // 2 + 1; w = np.concatenate([w[1:n][::-1], w[1:n]])
    return w / w.max()
@_window
def taylor(M, nbar=4, sll=30, norm=True):
    A = math.acosh(10 ** (sll / 20)) / _PI; s2 = nbar ** 2 / (A ** 2 + (nbar - 0.5) ** 2); F = []
    for m in range(1, nbar): F.append((1 if m % 2 else -1) * math.prod(1 - m * m / s2 / (A ** 2 + (j - 0.5) ** 2) for j in range(1, nbar)) / (2 * math.prod(1 - m * m / (j * j) for j in range(1, nbar) if j != m)))
    W = lambda n: 1 + 2 * sum(f * np.cos(2 * _PI * (i + 1) * (n - M / 2 + 0.5) / M) for i, f in enumerate(F)); w = W(_n(M)) if F else np.ones(M); return w / float(W((M - 1) / 2)) if norm and F else w


def dpss(M, NW, Kmax=None, sym=True, norm=None, return_ratios=False, **k):
    """Slepian sequences: the windows with the most energy within a band"""
    one = Kmax is None; Kmax = 1 if one else int(Kmax); norm = norm or ('approximate' if one else 2)
    if NW <= 0: raise ValueError('NW must be positive')
    if NW >= M / 2.0: raise ValueError('NW must be less than M/2.')
    if not 0 < Kmax <= M: raise ValueError('Kmax must be greater than 0 and less than M')
    if norm not in (2, 'approximate', 'subsample'): raise ValueError(f'norm must be one of (2, "approximate", "subsample"), got {norm}')
    if M <= 1: return np.ones(M) if one else np.ones((Kmax, M))
    N = M if sym else M + 1; n = _n(N); W = NW / N; o = n[1:] * (N - n[1:]) / 2; _, V = np.linalg.eigh(np.diag(((N - 1 - 2 * n) / 2) ** 2 * math.cos(2 * _PI * W)) + np.diag(o, 1) + np.diag(o, -1)); w = V[:, ::-1][:, :Kmax].T.copy()
    for i in range(Kmax):
        if i % 2 == 0: flip = float(w[i].sum()) < 0
        else: v = w[i]; flip = float(v[v * v > max(1e-7, 1 / N)][0]) < 0
        if flip: w[i] = -w[i]
    ratio = None
    if return_ratios:
        f = np.fft.rfft(w, 2 * N, axis=-1); d = np.fft.irfft(f.real ** 2 + f.imag ** 2, 2 * N, axis=-1)[:, :N]; r = 4 * W * np.sinc(2 * W * n); r[0] = 2 * W; ratio = d @ r
    if norm != 2:
        w = w / w.max()
        if N % 2 == 0:
            if norm == 'approximate': c = N * N / (N * N + NW)
            else: s = np.fft.rfft(w[0]); s = s * np.exp(1j * _PI * (1 - 1 / N) * np.arange(N // 2 + 1)); s[0] = s[0] / 2; c = N / 2 / float(s.real.sum())
            w = w * c
    if not sym: w = w[:, :-1]
    if one: w = w[0]; ratio = None if ratio is None else float(ratio[0])
    return (w, ratio) if return_ratios else w


_ALIAS = {'bart': 'bartlett', 'brt': 'bartlett', 'bth': 'barthann', 'brthan': 'barthann', 'black': 'blackman', 'blk': 'blackman', 'blackharr': 'blackmanharris', 'bkh': 'blackmanharris', 'bman': 'bohman', 'bmn': 'bohman', 'box': 'boxcar', 'ones': 'boxcar', 'rect': 'boxcar', 'rectangular': 'boxcar',
          'cheb': 'chebwin', 'halfcosine': 'cosine', 'poisson': 'exponential', 'flat': 'flattop', 'flt': 'flattop', 'gauss': 'gaussian', 'gss': 'gaussian', 'general gaussian': 'general_gaussian', 'general gauss': 'general_gaussian', 'general_gauss': 'general_gaussian', 'ggs': 'general_gaussian', 'hamm': 'hamming', 'ham': 'hamming',
          'han': 'hann', 'ksr': 'kaiser', 'kaiser bessel derived': 'kaiser_bessel_derived', 'kbd': 'kaiser_bessel_derived', 'nutl': 'nuttall', 'nut': 'nuttall', 'parz': 'parzen', 'par': 'parzen', 'sinc': 'lanczos', 'triangle': 'triang', 'tri': 'triang', 'tuk': 'tukey', 'taylorwin': 'taylor', 'general cosine': 'general_cosine', 'general hamming': 'general_hamming'}
_NEED = ('kaiser', 'kaiser_bessel_derived', 'gaussian', 'general_gaussian', 'chebwin', 'dpss', 'general_cosine', 'general_hamming')


def get_window(window, Nx, fftbins=True, **k):
    """A window by name, by (name, parameters), or a Kaiser window from its beta. By default the periodic form."""
    if int(Nx) != Nx or Nx < 1: raise ValueError(f'Parameter {Nx=} is not a positive integer')
    name, a = window, ()
    if isinstance(window, tuple): name, *a = window
    elif not isinstance(window, str):
        try: return kaiser(Nx, float(window), sym=not fftbins)
        except (TypeError, ValueError): raise ValueError(f'{type(window)} as window type is not supported.') from None
    if isinstance(name, str):
        for end, v in (('_periodic', True), ('_symmetric', False)):
            if name.endswith(end): name, fftbins = name[:-len(end)], v
    name = _ALIAS.get(name, name)
    if name not in __all__ or name == 'get_window': raise ValueError('Unknown window type.')
    if name in _NEED and not a: raise ValueError(f"The '{name}' window needs one or more parameters -- pass a tuple.")
    return globals()[name](Nx, *a, sym=not fftbins)
