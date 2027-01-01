"""Spectra, short-time Fourier transforms, chirp z-transforms"""
from __future__ import annotations
import math
import warnings

import vectorphile.numpy as np
from vectorphile.signal._filtering import _ax, _back, _beyond, _c, _cx, _extend, _f, _fast, _last, _like, detrend as _detrend
from vectorphile.signal._design import _l
from vectorphile.signal.windows import get_window


def _frames(x, m, hop, count): return np.take(x, (np.arange(count).reshape(-1, 1) * hop + np.arange(m).reshape(1, -1)).astype('int64'), axis=-1)      # (..., count, m)
def _trend(f, d):
    if d is None or d is False or isinstance(d, str) and not d: return f
    return d(f) if callable(d) else _detrend(f, axis=-1, type=d)
def _segments(window, nperseg, n, stack=3):
    if isinstance(window, (str, tuple)):
        nperseg = 256 if nperseg is None else int(nperseg)
        if nperseg < 1: raise ValueError('nperseg must be a positive integer')
        if nperseg > n: warnings.warn(f'nperseg = {nperseg} is greater than input length  = {n}, using nperseg = {n}', stacklevel=stack + 1); nperseg = n
        return get_window(window, nperseg), nperseg
    w = _f(window)
    if w.ndim != 1: raise ValueError('window must be 1-D')
    if n < w.size: raise ValueError('window is longer than input signal')
    if nperseg is not None and nperseg != w.size: raise ValueError('value specified for nperseg is different from length of window')
    return w, w.size
def _sizes(nperseg, noverlap, nfft):
    nfft = nperseg if nfft is None else int(nfft); noverlap = nperseg // 2 if noverlap is None else int(noverlap)
    if nfft < nperseg: raise ValueError('nfft must be greater than or equal to nperseg.')
    if noverlap >= nperseg: raise ValueError('noverlap must be less than nperseg.')
    return noverlap, nfft
def _scale(w, fs, scaling):
    if scaling not in ('density', 'spectrum'): raise ValueError(f'Unknown scaling: {scaling!r}')
    return 1.0 / (fs * float((np.abs(w) ** 2).sum())) if scaling == 'density' else 1.0 / abs(complex(w.sum())) ** 2


def csd(x, y, fs=1.0, window='hann_periodic', nperseg=None, noverlap=None, nfft=None, detrend='constant', return_onesided=True, scaling='density', axis=-1, average='mean'):
    """Cross power spectral density by averaging over overlapping segments (Welch)"""
    if average not in ('mean', 'median'): raise ValueError(f"average must be 'median' or 'mean', but got {average}")
    same = y is x; x0 = np.asarray(x); y0 = x0 if same else np.asarray(y)
    if not x0.size or not y0.size: e = np.zeros(x0.shape if same else (0,)); return e, e
    X = _last(_f(x0), axis); Y = X if same else _last(_f(y0), axis); n = max(X.shape[-1], Y.shape[-1])
    if not same:
        X, Y = (v if v.shape[-1] == n else np.concatenate([v, np.zeros((*v.shape[:-1], n - v.shape[-1]))], -1) for v in (X, Y))
        try: np.broadcast_shapes(X.shape[:-1], Y.shape[:-1])
        except ValueError: raise ValueError('x and y cannot be broadcast together.') from None
    w, m = _segments(window, nperseg, n); noverlap, nfft = _sizes(m, noverlap, nfft); hop = m - noverlap; count = (n - noverlap) // hop; one = return_onesided and not _cx(X) and not _cx(Y) and not _cx(w); F = np.fft.rfft if one else np.fft.fft; w = w.conj() if _cx(w) else w
    def spec(v): return F(_trend(_frames(v, m, hop, count), detrend) * w, nfft, axis=-1)
    a = spec(X); P = a.real ** 2 + a.imag ** 2 if same else a.conj() * spec(Y); P = P * _scale(w, fs, scaling)
    if one: e = P.shape[-1] - (nfft % 2 == 0); P[..., 1:e] = P[..., 1:e] * 2
    if average == 'mean' or count == 1: P = P.mean(axis=-2)
    else: bias = 1 + sum(1.0 / (i + 1) - 1.0 / i for i in range(2, 2 * ((count - 1) // 2) + 1, 2)); P = (np.median(P.real, axis=-2) + 1j * np.median(P.imag, axis=-2) if _cx(P) else np.median(P, axis=-2)) / bias
    return (np.fft.rfftfreq if one else np.fft.fftfreq)(nfft, 1 / fs), _like(_c(_back(P, axis)), *((x0,) if same else (x0, y0)))
def welch(x, fs=1.0, window='hann_periodic', nperseg=None, noverlap=None, nfft=None, detrend='constant', return_onesided=True, scaling='density', axis=-1, average='mean'):
    """Power spectral density: periodograms of overlapping segments, averaged"""
    return csd(x, x, fs, window, nperseg, noverlap, nfft, detrend, return_onesided, scaling, axis, average)
def periodogram(x, fs=1.0, window='boxcar', nfft=None, detrend='constant', return_onesided=True, scaling='density', axis=-1):
    x = np.asarray(x)
    if not x.size: return np.zeros(x.shape), np.zeros(x.shape)
    n = x.shape[axis]; window = 'boxcar' if window is None else window; m = n if nfft is None else min(int(nfft), n)
    if m < n: x = x[(slice(None),) * _ax(axis, x.ndim) + (slice(0, m),)]
    if hasattr(window, 'shape') and window.shape[0] != m: raise ValueError('the size of the window must be the same size of the input on the specified axis')
    return csd(x, x, fs, window, m, 0, nfft, detrend, return_onesided, scaling, axis)
def coherence(x, y, fs=1.0, window='hann_periodic', nperseg=None, noverlap=None, nfft=None, detrend='constant', axis=-1):
    k = dict(fs=fs, window=window, nperseg=nperseg, noverlap=noverlap, nfft=nfft, detrend=detrend, axis=axis); f, a = welch(x, **k); return f, np.abs(csd(x, y, **k)[1]) ** 2 / a / welch(y, **k)[1]


def _short(x, fs, window, nperseg, noverlap, nfft, detrend, one, scaling, axis, boundary, padded, power):
    x0 = np.asarray(x); X = _last(_f(x0), axis)
    if not X.size: return (np.zeros(x0.shape),) * 3
    if boundary not in ('even', 'odd', 'constant', 'zeros', None): raise ValueError(f"Unknown boundary option '{boundary}', must be one of: ['even', 'odd', 'constant', 'zeros', None]")
    w, m = _segments(window, nperseg, X.shape[-1], 4); noverlap, nfft = _sizes(m, noverlap, nfft); hop = m - noverlap
    if boundary: X = _extend(X, m // 2, boundary)
    if padded: X = np.concatenate([X, np.zeros((*X.shape[:-1], (-(X.shape[-1] - m) % hop) % m))], -1)
    if one and (_cx(X) or _cx(w)): warnings.warn('Input data is complex, switching to return_onesided=False', stacklevel=4); one = False
    count = (X.shape[-1] - m) // hop + 1; F = (np.fft.rfft if one else np.fft.fft)(_trend(_frames(X, m, hop, count), detrend) * w, nfft, axis=-1); s = _scale(w, fs, scaling)
    if power:
        F = (F.real ** 2 + F.imag ** 2) * s
        if one: e = F.shape[-1] - (nfft % 2 == 0); F[..., 1:e] = F[..., 1:e] * 2
    else: F = F * math.sqrt(s)
    t = (np.arange(count) * hop + m / 2) / fs; t = t - m / 2 / fs if boundary else t; F = np.moveaxis(np.moveaxis(F, -1, -2), -2, axis - 1 if axis < 0 else axis); return (np.fft.rfftfreq if one else np.fft.fftfreq)(nfft, 1 / fs), t, _like(_c(F), x0)
def stft(x, fs=1.0, window='hann_periodic', nperseg=256, noverlap=None, nfft=None, detrend=False, return_onesided=True, boundary='zeros', padded=True, axis=-1, scaling='spectrum'):
    """Short-time Fourier transform: (frequencies, times, values)"""
    if scaling not in ('spectrum', 'psd'): raise ValueError(f"Parameter scaling={scaling!r} not in ['spectrum', 'psd']!")
    return _short(x, fs, window, nperseg, noverlap, nfft, detrend, return_onesided, 'density' if scaling == 'psd' else scaling, axis, boundary, padded, False)
def spectrogram(x, fs=1.0, window=('tukey_periodic', .25), nperseg=None, noverlap=None, nfft=None, detrend='constant', return_onesided=True, scaling='density', axis=-1, mode='psd'):
    if mode not in ('psd', 'complex', 'magnitude', 'angle', 'phase'): raise ValueError(f"unknown value for mode {mode}, must be one of ['psd', 'complex', 'magnitude', 'angle', 'phase']")
    if noverlap is None: noverlap = _segments(window, nperseg, np.asarray(x).shape[axis])[1] // 8
    f, t, S = _short(x, fs, window, nperseg, noverlap, nfft, detrend, return_onesided, scaling, axis, None, False, mode == 'psd')
    if mode == 'magnitude': S = np.abs(S)
    if mode in ('angle', 'phase'): S = np.angle(S)
    return f, t, np.unwrap(S, axis=axis - 1 if axis < 0 else axis) if mode == 'phase' else S
def istft(Zxx, fs=1.0, window='hann_periodic', nperseg=None, noverlap=None, nfft=None, input_onesided=True, boundary=True, time_axis=-1, freq_axis=-2, scaling='spectrum'):
    """The signal of a short-time Fourier transform, by overlap and add"""
    z0 = np.asarray(Zxx); nd = z0.ndim
    if nd < 2: raise ValueError('Input stft must be at least 2d!')
    ta, fa = _ax(time_axis, nd), _ax(freq_axis, nd)
    if ta == fa: raise ValueError('Must specify differing time and frequency axes!')
    Z = np.moveaxis(z0, (ta, fa), (-2, -1)) + 0j; count, k = Z.shape[-2:]; d = 2 * (k - 1) if input_onesided else k; m = d if nperseg is None else int(nperseg)
    if m < 1: raise ValueError('nperseg must be a positive integer')
    noverlap, nfft = _sizes(m, noverlap, (m if input_onesided and m == d + 1 else d) if nfft is None else nfft); hop = m - noverlap
    if scaling not in ('spectrum', 'psd'): raise ValueError(f"Parameter scaling={scaling!r} not in ['spectrum', 'psd']!")
    if isinstance(window, (str, tuple)): w = get_window(window, m)
    else:
        w = _f(window)
        if w.ndim != 1: raise ValueError('window must be 1-D')
        if w.size != m: raise ValueError(f'window must have length of {m}')
    x = (np.fft.irfft if input_onesided else np.fft.ifft)(Z, nfft, axis=-1)[..., :m] * (w * (float(w.sum()) if scaling == 'spectrum' else math.sqrt(fs * float((w * w).sum())))); L = m + (count - 1) * hop; o = _overlap(x, hop, L); norm = _overlap(np.broadcast_to(w * w, (count, m)).copy(), hop, L)
    if boundary: o, norm = o[..., m // 2:L - m // 2], norm[m // 2:L - m // 2]
    if bool((norm <= 1e-10).any()): warnings.warn('NOLA condition failed, STFT may not be invertible.' + ('' if boundary else ' Possibly due to missing boundary'), stacklevel=2)
    o = o / np.where(norm > 1e-10, norm, 1.0); o = _c(np.moveaxis(o, -1, ta - (fa < ta)) if o.ndim > 1 else o); return np.arange(o.shape[0]) / float(fs), _like(o, z0)
def _overlap(x, hop, L):
    """frames (..., count, m) added at every hop: frames that do not touch one another are laid down together"""
    count, m = x.shape[-2:]; k = -(-m // hop); out = np.zeros((*x.shape[:-2], L + k * hop), dtype=x.dtype); p = np.zeros((*x.shape[:-1], k * hop), dtype=x.dtype); p[..., :m] = x
    for s in range(min(k, count)): b = p[..., s::k, :]; n = b.shape[-2] * k * hop; e = min(s * hop + n, out.shape[-1]); out[..., s * hop:e] = out[..., s * hop:e] + _c(b).reshape((*x.shape[:-2], n))[..., :e - s * hop]
    return out[..., :L].copy()
def _over(w, hop):
    k = -(-w.size // hop); return np.concatenate([w, np.zeros(k * hop - w.size)]).reshape(k, hop).sum(axis=0)
def _checked(window, nperseg, noverlap):
    nperseg, noverlap = int(nperseg), int(noverlap)
    if nperseg < 1: raise ValueError('nperseg must be a positive integer')
    if noverlap >= nperseg: raise ValueError('noverlap must be less than nperseg.')
    if noverlap < 0: raise ValueError('noverlap must be a nonnegative integer')
    w = get_window(window, nperseg) if isinstance(window, (str, tuple)) else _f(window)
    if w.ndim != 1: raise ValueError('window must be 1-D')
    if w.size != nperseg: raise ValueError('window must have length of nperseg')
    return w, nperseg - noverlap
def check_COLA(window, nperseg, noverlap, tol=1e-10):
    """whether the overlapping windows add up to a constant"""
    w, h = _checked(window, nperseg, noverlap); b = _over(w, h); return bool(float(np.abs(b - np.median(b)).max()) < tol)
def check_NOLA(window, nperseg, noverlap, tol=1e-10): w, h = _checked(window, nperseg, noverlap); return bool(float(_over(w * w, h).min()) > tol)
def lombscargle(x, y, freqs, *, precenter=False, normalize=False, weights=None, floating_mean=False):
    """Least-squares spectrum of samples taken at uneven times"""
    t, y, f = _f(x), _f(y), _f(freqs); w = np.ones(y.shape) if weights is None else _f(weights)
    if t.ndim != 1 or not t.size or not t.shape == y.shape == w.shape: raise ValueError('Parameters x, y, weights must be 1-D arrays of equal non-zero length!')
    if f.ndim != 1 or not f.size: raise ValueError('Parameter freqs must be a 1-D array of non-zero length!')
    if bool((w < 0).any()) or float(w.sum()) <= 0: raise ValueError('Parameter weights must have only non-negative entries which sum to a positive value!')
    how = ('normalize' if normalize else 'power') if isinstance(normalize, (bool, int)) else normalize
    if how not in ('power', 'normalize', 'amplitude'): raise ValueError("Normalize must be: False (or 'power'), True (or 'normalize'), or 'amplitude'.")
    w = w / float(w.sum()); y = y - y.mean() if precenter else y; wy = w * y; Y = float(wy.sum()); out = []; step = max(1, 2_000_000 // t.size)
    for i in range(0, f.size, step):
        a = f[i:i + step].reshape(-1, 1) * t.reshape(1, -1); c, s = np.cos(a), np.sin(a); C, S = c @ w, s @ w; CC = (c * c) @ w; CS = (c * s) @ w; SS = 1 - CC; yc, ys = c @ wy, s @ wy
        if floating_mean: tau = 0.5 * np.arctan2(2 * (CS - C * S), (CC - C * C) - (SS - S * S))
        else: tau = 0.5 * np.arctan2(2 * CS, CC - SS)
        p, q = np.cos(tau), np.sin(tau); YC, YS = yc * p + ys * q, ys * p - yc * q; cc = CC * p * p + 2 * CS * p * q + SS * q * q; ss = 1 - cc            # turned by tau
        if floating_mean: Ct, St = C * p + S * q, S * p - C * q; YC, YS, cc, ss = YC - Y * Ct, YS - Y * St, cc - Ct * Ct, ss - St * St
        e = 1.1102230246251565e-16; A, B = YC / np.maximum(cc, e), YS / np.maximum(ss, e); out.append((A + 1j * B) * np.exp(1j * tau) if how == 'amplitude' else 2 * (A * YC + B * YS))
    r = np.concatenate(out)
    return r * (t.size / 4.0) if how == 'power' else r * (0.5 / (float((wy * y).sum()) - (Y * Y if floating_mean else 0))) if how == 'normalize' else r


# ── the short-time Fourier transform as an object
def _dual(win, hop):
    if hop > win.size: raise ValueError(f'hop={hop} is larger than window length of {win.size} => STFT not invertible!')
    w2 = np.abs(win) ** 2; D = w2.copy()
    for k in range(hop, win.size, hop): D[k:] = D[k:] + w2[:-k]; D[:-k] = D[:-k] + w2[k:]
    if not bool((D >= 1e-15 * float(D.max())).all()) or float(D.max()) == 0: raise ValueError('Short-time Fourier Transform not invertible!')
    return win / D
def closest_STFT_dual_window(win, hop, desired_dual=None, *, scaled=True):
    """The dual window nearest to the one desired, and the factor used"""
    w = _f(win); d = np.ones(w.shape) if desired_dual is None else _f(desired_dual)
    if w.ndim != 1 or w.shape != d.shape: raise ValueError(f'Parameters `win` and `desired_dual` are not 1d arrays of equal length (win.shape={w.shape}, desired_dual.shape={d.shape})!')
    if not bool(np.isfinite(w).all()) or not bool(np.isfinite(d).all()): raise ValueError('Parameters win and desired_dual must have finite entries!')
    if not isinstance(hop, int) or not 1 <= hop <= w.size: raise ValueError(f'Parameter hop={hop} is not an integer between 1 and len(win)={w.size}!')
    wd = _dual(w, hop); p = w.conj() * d; q = p.copy()
    for k in range(hop, w.size, hop): q[k:] = q[k:] + p[:-k]; q[:-k] = q[:-k] + p[k:]
    q = wd * q
    if not scaled: return wd + d - q, 1.0
    num, den = (q.conj() * wd).sum(), float((np.abs(q) ** 2).sum()); num = num.item() if hasattr(num, 'item') else num
    if not (abs(num) > 0 and den > 1e-15): raise ValueError('Unable to calculate scaled closest dual window due to numerically unstable scaling factor! Try setting parameter `scaled` to False.')
    return wd + num / den * (d - q), num / den


class ShortTimeFFT:
    """A short-time Fourier transform with a window, a hop and a sampling rate, its inverse and its grid of times and frequencies"""
    def __init__(self, win, hop, fs, *, fft_mode='onesided', mfft=None, dual_win=None, scale_to=None, phase_shift=0):
        w = _f(win)
        if w.ndim != 1 or not w.size: raise ValueError(f'Parameter win must be 1d, but win.shape={w.shape}!')
        if not bool(np.isfinite(w).all()): raise ValueError('Parameter win must have finite entries!')
        if not isinstance(hop, int) or hop < 1: raise ValueError(f'Parameter hop={hop} is not an integer >= 1!')
        self._win, self._hop, self._scaling, self._dual_win = w, hop, None, None; self.fs = fs; self.mfft = w.size if mfft is None else mfft
        if dual_win is not None:
            self._dual_win = _f(dual_win)
            if self._dual_win.shape != w.shape: raise ValueError(f'dual_win.shape={self._dual_win.shape} must equal win.shape={w.shape}!')
            if not bool(np.isfinite(self._dual_win).all()): raise ValueError('Parameter dual_win must be a finite array!')
        if scale_to is not None: self.scale_to(scale_to)
        self.fft_mode, self.phase_shift = fft_mode, phase_shift
    @classmethod
    def from_dual(cls, dual_win, hop, fs, *, fft_mode='onesided', mfft=None, scale_to=None, phase_shift=0): return cls(_dual(_f(dual_win), hop), hop, fs, fft_mode=fft_mode, mfft=mfft, dual_win=dual_win, scale_to=scale_to, phase_shift=phase_shift)
    @classmethod
    def from_window(cls, win_param, fs, nperseg, noverlap, *, symmetric_win=False, fft_mode='onesided', mfft=None, scale_to=None, phase_shift=0): return cls(get_window(win_param, nperseg, fftbins=not symmetric_win), nperseg - noverlap, fs, fft_mode=fft_mode, mfft=mfft, scale_to=scale_to, phase_shift=phase_shift)
    @classmethod
    def from_win_equals_dual(cls, desired_win, hop, fs, *, fft_mode='onesided', mfft=None, scale_to=None, phase_shift=0):
        w = _f(desired_win).copy()
        if w.ndim != 1 or not w.size: raise ValueError(f'Parameter desired_win is not 1d, but desired_win.shape={w.shape}!')
        if not isinstance(hop, int) or not 1 <= hop <= w.size: raise ValueError(f'Parameter hop={hop} is not an integer between 1 and len(desired_win)={w.size}!')
        if scale_to not in ('magnitude', 'psd', 'unitary', None): raise ValueError(f"Parameter scale_to={scale_to!r} not in ['magnitude', 'psd', 'unitary', None]!")
        mfft = w.size if mfft is None else mfft; k = math.sqrt(mfft) if scale_to == 'unitary' else 1.0; top = float(np.abs(w).max())
        for m in range(hop):
            a = math.sqrt(float((np.abs(w[m::hop]) ** 2).sum()))
            if not a > 1e-15 * top: raise ValueError(f'Parameter desired_win does not have valid STFT dual window for hop={hop}!')
            w[m::hop] = w[m::hop] / a
        s = cls(w / k, hop, fs, fft_mode=fft_mode, mfft=mfft, dual_win=w * k, phase_shift=phase_shift, scale_to=None if scale_to == 'unitary' else scale_to)
        if scale_to == 'unitary': s._scaling = scale_to
        return s

    win, hop, scaling = property(lambda s: s._win), property(lambda s: s._hop), property(lambda s: s._scaling)
    @property
    def fs(self): return self._fs
    @fs.setter
    def fs(self, v):
        if not v > 0: raise ValueError(f'Sampling frequency fs={v} must be positive!')
        self._fs = v
    @property
    def T(self): return 1 / self._fs
    @T.setter
    def T(self, v):
        if not v > 0: raise ValueError(f'Sampling interval T={v} must be positive!')
        self._fs = 1 / v
    @property
    def fft_mode(self): return self._fft_mode
    @fft_mode.setter
    def fft_mode(self, t):
        if t not in ('twosided', 'centered', 'onesided', 'onesided2X'): raise ValueError(f"fft_mode='{t}' not in ('twosided', 'centered', 'onesided', 'onesided2X')!")
        if t[:3] == 'one' and _cx(self._win): raise ValueError(f"One-sided spectra, i.e., fft_mode='{t}', are not allowed for complex-valued windows!")
        if t == 'onesided2X' and self._scaling is None: raise ValueError(f"For scaling is None, fft_mode='{t}' is invalid! Do scale_to('psd') or scale_to('magnitude')!")
        self._fft_mode = t
    @property
    def mfft(self): return self._mfft
    @mfft.setter
    def mfft(self, n):
        if not n >= self.m_num: raise ValueError(f'Attribute mfft={n} needs to be at least the window length m_num={self.m_num}!')
        self._mfft = n
    @property
    def phase_shift(self): return self._phase_shift
    @phase_shift.setter
    def phase_shift(self, v):
        if v is not None and not isinstance(v, int): raise ValueError(f'phase_shift={v} has the unit samples. Hence it needs to be an int or it may be None!')
        if v is not None and not -self.mfft < v < self.mfft: raise ValueError(f'-mfft < phase_shift < mfft does not hold for mfft={self.mfft}, phase_shift={v}!')
        self._phase_shift = v
    @property
    def fac_magnitude(self): return 1 if self._scaling == 'magnitude' else 1 / abs(complex(self._win.sum()))
    @property
    def fac_psd(self): return 1 if self._scaling == 'psd' else 1 / math.sqrt(float((np.abs(self._win) ** 2).sum()) / self.T)
    def scale_to(self, scaling):
        if scaling not in ('magnitude', 'psd'): raise ValueError(f"scaling={scaling!r} not in {{'magnitude', 'psd'}}!")
        if self._scaling == scaling: return
        k = self.fac_psd if scaling == 'psd' else self.fac_magnitude; self._win = self._win * k; self._dual_win = None if self._dual_win is None else self._dual_win / k; self._scaling = scaling
    @property
    def dual_win(self):
        if self._dual_win is None: self._dual_win = _dual(self._win, self._hop)
        return self._dual_win
    @property
    def invertible(self):
        try: return self.dual_win.size > 0
        except ValueError: return False

    m_num = property(lambda s: s._win.size); m_num_mid = property(lambda s: s.m_num // 2); delta_t = property(lambda s: s.T * s.hop); delta_f = property(lambda s: 1 / (s.mfft * s.T))
    onesided_fft = property(lambda s: s._fft_mode[:3] == 'one'); f_pts = property(lambda s: s.mfft // 2 + 1 if s.onesided_fft else s.mfft)
    @property
    def f(self):
        if self.onesided_fft: return np.fft.rfftfreq(self.mfft, self.T)
        f = np.fft.fftfreq(self.mfft, self.T); return np.fft.fftshift(f) if self._fft_mode == 'centered' else f
    def _ends(self): z = np.flatnonzero(np.abs(self._win)); return int(z[0]), int(z[-1])                 # first and last value of the window that is not zero
    def _need(self, n):
        if not n >= self.m_num - self.m_num_mid: raise ValueError(f'Parameter n must be >= ceil(m_num/2) = {self.m_num - self.m_num_mid}!')
    def _pre(self):
        _, e = self._ends(); k, p = -self.m_num_mid, 0
        while 0 < k - self.hop + self.m_num <= e: k -= self.hop; p -= 1
        return k, p
    k_min, p_min = property(lambda s: s._pre()[0]), property(lambda s: s._pre()[1])
    def _post(self, n):
        self._need(n); b, _ = self._ends(); q = n // self.hop; k = q * self.hop - self.m_num_mid
        while k + self.hop + b < n: k += self.hop; q += 1
        return k + self.m_num, q + 1
    def k_max(self, n): return self._post(n)[0]
    def p_max(self, n): return self._post(n)[1]
    def p_num(self, n): return self.p_max(n) - self.p_min
    @property
    def lower_border_end(self):
        k, q = -self.m_num_mid + self._ends()[0], 0
        while k + self.hop < 0: k += self.hop; q += 1
        return k + self.m_num, q + 1
    def upper_border_begin(self, n):
        self._need(n); _, e = self._ends(); a = self.m_num - self.m_num_mid; low = max((n - self.m_num) // self.hop - 1, -1)
        for q in range(n // self.hop + 1, low, -1):
            k = q * self.hop + a
            if k <= n or e < self.m_num - (k - n): break
        return (q + 1) * self.hop - self.m_num_mid, q + 1
    def p_range(self, n, p0=None, p1=None):
        top = self.p_max(n); a, b = self.p_min if p0 is None else p0, top if p1 is None else p1
        if not self.p_min <= a < b <= top: raise ValueError(f'Invalid Parameter p0={p0}, p1={p1}, i.e., self.p_min={self.p_min} <= p0 < p1 <= p_max={top} does not hold for signal length n={n}!')
        return a, b
    def t(self, n, p0=None, p1=None, k_offset=0):
        if not isinstance(n, int) or n < 1: raise ValueError(f'Parameter n={n} is not a positive integer!')
        a, b = self.p_range(n, p0, p1); return np.arange(a, b) * self.delta_t + k_offset * self.T
    def nearest_k_p(self, k, left=True): return k // self.hop * self.hop if left else -(-k // self.hop) * self.hop
    def extent(self, n, axes_seq='tf', center_bins=False):
        if axes_seq not in ('tf', 'ft'): raise ValueError(f"Parameter axes_seq={axes_seq!r} not in ['tf', 'ft']!")
        if self._fft_mode == 'twosided': raise ValueError("Attribute fft_mode=twosided must be in ['centered', 'onesided', 'onesided2X']")
        q0, q1 = (0, self.f_pts) if self.onesided_fft else (-(self.mfft // 2), (self.mfft + 1) // 2); h = 0.5 if center_bins else 0; t = (self.delta_t * (self.p_min - h), self.delta_t * (self.p_max(n) - h)); f = (self.delta_f * (q0 - h), self.delta_f * (q1 - h)); return (*t, *f) if axes_seq == 'tf' else (*f, *t)

    def _shift(self): return (self._phase_shift + self.m_num_mid) % self.m_num
    def _twice(self, X, k):
        g = np.ones(X.shape[-1]); g[1:X.shape[-1] - (self.mfft % 2 == 0)] = k; return X * g
    def _forth(self, x):
        n = self.mfft
        if self._phase_shift is not None: x = np.roll(np.concatenate([x, np.zeros((*x.shape[:-1], n - x.shape[-1]))], -1) if n > x.shape[-1] else x, -self._shift(), axis=-1)
        if self.onesided_fft: X = np.fft.rfft(x, n, axis=-1); return X if self._fft_mode == 'onesided' else self._twice(X, math.sqrt(2) if self._scaling == 'psd' else 2.0)
        X = np.fft.fft(x, n, axis=-1); return X if self._fft_mode == 'twosided' else np.fft.fftshift(X, axes=-1)
    def _back(self, X):
        n = self.mfft
        if self.onesided_fft: x = np.fft.irfft(X if self._fft_mode == 'onesided' else self._twice(X, math.sqrt(0.5) if self._scaling == 'psd' else 0.5), n, axis=-1)
        else: x = np.fft.ifft(X if self._fft_mode == 'twosided' else np.fft.ifftshift(X, axes=-1), n, axis=-1)
        return (x if self._phase_shift is None else np.roll(x, self._shift(), axis=-1))[..., :self.m_num]
    def stft(self, x, p0=None, p1=None, *, k_offset=0, padding='zeros', axis=-1): return self.stft_detrend(x, None, p0, p1, k_offset=k_offset, padding=padding, axis=axis)
    def stft_detrend(self, x, detr, p0=None, p1=None, *, k_offset=0, padding='zeros', axis=-1):
        x = _last(_f(x), axis); n = x.shape[-1]; nd = x.ndim
        if self.onesided_fft and _cx(x): raise ValueError(f"Complex-valued `x` not allowed for self.fft_mode='{self._fft_mode}'! Set property `fft_mode` to 'twosided' or 'centered'.")
        if padding not in ('zeros', 'edge', 'even', 'odd'): raise ValueError(f"Parameter padding={padding!r} not in ('zeros', 'edge', 'even', 'odd')!")
        self._need(n); a, b = self.p_range(n, p0, p1); k0 = a * self.hop - self.m_num_mid + k_offset; k1 = k0 + (b - a) * self.hop + self.m_num; w = [(0, 0)] * (nd - 1) + [(-min(k0, 0), max(k1 - n, 0))]; y = x[..., max(k0, 0):min(k1, n)]
        if w[-1] != (0, 0):
            l, r = w[-1]; c = max(l, r); q = y.shape[-1]; y = _beyond(y, c, {'zeros': 'constant', 'edge': 'edge', 'even': 'reflect', 'odd': 'antireflect'}[padding], 0.0)[..., c - l:c + q + r]
        S = np.moveaxis(self._forth(_trend(_frames(y, self.m_num, self.hop, b - a), detr) * self._win.conj()), -1, -2); return _c(np.moveaxis(S, -2, axis if axis >= 0 else axis - 1) if nd > 1 else S)
    def spectrogram(self, x, y=None, detr=None, *, p0=None, p1=None, k_offset=0, padding='zeros', axis=-1):
        f = lambda v: self.stft_detrend(v, detr, p0, p1, k_offset=k_offset, padding=padding, axis=axis); S = f(x); return S.real ** 2 + S.imag ** 2 if y is None or y is x else S * f(y).conj()
    def istft(self, S, k0=0, k1=None, *, f_axis=-2, t_axis=-1):
        S = np.asarray(S) + 0j; nd = S.ndim; fa, ta = _ax(f_axis, nd), _ax(t_axis, nd)
        if fa == ta: raise ValueError(f'f_axis={f_axis} may not be equal to t_axis={t_axis}!')
        if S.shape[fa] != self.f_pts: raise ValueError(f'S.shape[f_axis]={S.shape[fa]} must be equal to self.f_pts={self.f_pts} (S.shape={S.shape})!')
        least = self.m_num - self.m_num_mid
        if S.shape[ta] < self.p_num(least): raise ValueError(f'S.shape[t_axis]={S.shape[ta]} needs to have at least {self.p_num(least)} slices (S.shape={S.shape})!')
        S = np.moveaxis(S, (ta, fa), (-2, -1)); q_max = S.shape[-2] + self.p_min; top = (q_max - 1) * self.hop + least; k1 = top if k1 is None else k1
        if not self.k_min <= k0 < k1 <= top: raise ValueError(f'(self.k_min={self.k_min}) <= (k0={k0}) < (k1={k1}) <= (k_max={top}) is false!')
        if k1 - k0 < least: raise ValueError(f'(k1={k1}) - (k0={k0}) = {k1 - k0} has to be at least the half the window length {least}!')
        x = _overlap(self._back(S) * self.dual_win, self.hop, (S.shape[-2] - 1) * self.hop + self.m_num); s = k0 - (self.p_min * self.hop - self.m_num_mid); x = x[..., s:s + k1 - k0].copy(); return _c(np.moveaxis(x, -1, fa if fa < x.ndim else ta)) if x.ndim > 1 else x


# ── chirp z-transform
class CZT:
    """The z-transform of n points along a spiral of m points a w^-k (Bluestein)"""
    def __init__(self, n, m=None, w=None, a=1 + 0j):
        m = n if m is None else m
        if m < 1 or int(m) != m or n < 1 or int(n) != n: raise ValueError(f'Invalid number of CZT data points ({n}) or output points ({m}) specified. n and m must be positive integers.')
        if w is not None and abs(w) == 0: raise ValueError('w must not be zero')
        self.n, self.m, self.w, self.a = int(n), int(m), w, a; self._set((lambda k: np.exp(-1j * math.pi / m * ((k * k) % (2 * m)).astype('float64'))) if w is None else (lambda k: self._pow(k.astype('float64') ** 2 / 2)))
        self.w = np.exp(-2j * math.pi / m) if w is None else w
    def _pow(self, e): import cmath; return np.exp(e * cmath.log(complex(self.w)))
    def _set(self, chirp):
        import cmath
        n, m = self.n, self.m; c = chirp(np.arange(max(n, m))); N = _fast(n + m - 1); self._N = N; self._pre = np.exp(np.arange(n) * -cmath.log(complex(self.a))) * c[:n]; h = np.zeros(N, dtype='complex128'); h[:n + m - 1] = np.concatenate([(1 / c[1:n])[::-1], 1 / c[:m]]); self._H = np.fft.fft(h); self._post = c[:m]
    def __call__(self, x, *, axis=-1):
        y = _last(_f(x), axis)
        if y.shape[-1] != self.n: raise ValueError(f'CZT defined for length {self.n}, not {y.shape[-1]}')
        r = np.fft.ifft(np.fft.fft(y * self._pre, self._N, axis=-1) * self._H, axis=-1)[..., self.n - 1:self.n + self.m - 1] * self._post; return _c(_back(r, axis))
    def points(self): return czt_points(self.m, self.w, self.a)
def czt_points(m, w=None, a=1 + 0j):
    import cmath
    if m < 1 or int(m) != m: raise ValueError(f'Invalid number of CZT output points ({m}) specified. m must be a positive integer.')
    k = np.arange(int(m)).astype('float64'); return np.exp(k * (2j * math.pi / m)) * a if w is None else np.exp(k * -cmath.log(complex(w))) * a
def czt(x, m=None, w=None, a=1 + 0j, *, axis=-1): x = np.asarray(x); return CZT(x.shape[axis], m, w, a)(x, axis=axis)
class ZoomFFT(CZT):
    """The Fourier transform over a chosen range of frequencies only"""
    def __init__(self, n, fn, m=None, *, fs=2, endpoint=False):
        import cmath
        m = n if m is None else m
        if m < 1 or int(m) != m or n < 1 or int(n) != n: raise ValueError(f'Invalid number of CZT data points ({n}) or output points ({m}) specified. n and m must be positive integers.')
        f = _l(fn)
        if len(f) not in (1, 2): raise ValueError('fn must be a scalar or 2-length sequence')
        self.f1, self.f2 = f if len(f) == 2 else (0.0, f[0]); self.n, self.m, self.fs = int(n), int(m), fs; s = (self.f2 - self.f1) * m / (fs * (m - 1)) if endpoint else (self.f2 - self.f1) / fs; self.w, self.a = cmath.exp(-2j * math.pi / m * s), cmath.exp(2j * math.pi * self.f1 / fs); self._set(lambda k: np.exp(-1j * math.pi * s / m * k.astype('float64') ** 2))
def zoom_fft(x, fn, m=None, *, fs=2, endpoint=False, axis=-1): x = np.asarray(x); return ZoomFFT(x.shape[axis], fn, m, fs=fs, endpoint=endpoint)(x, axis=axis)
