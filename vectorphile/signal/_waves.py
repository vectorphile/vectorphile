"""Waveforms"""
from __future__ import annotations
import math

import vectorphile.numpy as np

_PI = math.pi


def _t(t): t = np.asarray(t); return t if t.dtype.kind == 'f' else t.astype('float64')
def sawtooth(t, width=1):
    """Rises from -1 to 1 over `width` of each period of 2 pi, then falls"""
    t, w = _t(t), _t(width); r = np.mod(t, 2 * _PI); up = r < w * 2 * _PI; a, b = np.where(w == 0, 1.0, w), np.where(w == 1, 1.0, 1 - w); y = np.where(up, r / (_PI * a) - 1, (_PI * (w + 1) - r) / (_PI * b)); return np.where((w > 1) | (w < 0), np.nan, y)
def square(t, duty=0.5): t, w = _t(t), _t(duty); y = np.where(np.mod(t, 2 * _PI) < w * 2 * _PI, 1.0, -1.0); return np.where((w > 1) | (w < 0), np.nan, y)
def gausspulse(t, fc=1000, bw=0.5, bwr=-6, tpr=-60, retquad=False, retenv=False):
    if fc < 0: raise ValueError(f'Center frequency (fc={fc:.2f}) must be >=0.')
    if bw <= 0: raise ValueError(f'Fractional bandwidth (bw={bw:.2f}) must be > 0.')
    if bwr >= 0: raise ValueError(f'Reference level for bandwidth (bwr={bwr:.2f}) must be < 0 dB')
    a = -(_PI * fc * bw) ** 2 / (4 * math.log(10 ** (bwr / 20)))
    if isinstance(t, str):
        if t != 'cutoff': raise ValueError("If `t` is a string, it must be 'cutoff'")
        if tpr >= 0: raise ValueError('Reference level for time cutoff must be < 0 dB')
        return math.sqrt(-math.log(10 ** (tpr / 20)) / a)
    t = _t(t); e = np.exp(-a * t * t); r = (e * np.cos(2 * _PI * fc * t), *((e * np.sin(2 * _PI * fc * t),) if retquad else ()), *((e,) if retenv else ())); return r if len(r) > 1 else r[0]
def chirp(t, f0, t1, f1, method='linear', phi=0, vertex_zero=True, *, complex=False):
    """A cosine whose frequency goes from f0 at time 0 to f1 at time t1"""
    t = _t(t); f0, t1, f1 = float(f0), float(t1), float(f1); b = (f1 - f0) / t1 ** 2
    if method in ('linear', 'lin', 'li'): p = 2 * _PI * (f0 * t + 0.5 * (f1 - f0) / t1 * t * t)
    elif method in ('quadratic', 'quad', 'q'): p = 2 * _PI * (f0 * t + b * t ** 3 / 3) if vertex_zero else 2 * _PI * (f1 * t + b * ((t1 - t) ** 3 - t1 ** 3) / 3)
    elif method in ('logarithmic', 'log', 'lo'):
        if f0 * f1 <= 0: raise ValueError('For a logarithmic chirp, f0 and f1 must be nonzero and have the same sign.')
        k = t1 / math.log(f1 / f0) if f0 != f1 else 0; p = 2 * _PI * f0 * t if f0 == f1 else 2 * _PI * k * f0 * ((f1 / f0) ** (t / t1) - 1)
    elif method in ('hyperbolic', 'hyp'):
        if f0 == 0 or f1 == 0: raise ValueError('For a hyperbolic chirp, f0 and f1 must be nonzero.')
        s = -f1 * t1 / (f0 - f1) if f0 != f1 else 0; p = 2 * _PI * f0 * t if f0 == f1 else 2 * _PI * (-s * f0) * np.log(np.abs(1 - t / s))
    else: raise ValueError(f"method must be 'linear', 'quadratic', 'logarithmic', or 'hyperbolic', but a value of {method!r} was given.")
    p = p + math.radians(phi); return np.exp(1j * p) if complex else np.cos(p)
def sweep_poly(t, poly, phi=0):
    """A cosine whose frequency follows a polynomial of time"""
    c = np.asarray(getattr(poly, 'coeffs', poly)).tolist(); n = len(c); t = _t(t); r = 0.0
    for i, v in enumerate(c): r = r * t + v / (n - i)
    return np.cos(2 * _PI * r * t + math.radians(phi))
def unit_impulse(shape, idx=None, dtype=float):
    r = np.zeros(shape, dtype=dtype); n = r.ndim; r[(0,) * n if idx is None else tuple(s // 2 for s in r.shape) if isinstance(idx, str) and idx == 'mid' else tuple(idx) if hasattr(idx, '__iter__') else (idx,) * n] = 1; return r


_TAPS = {2: [1], 3: [2], 4: [3], 5: [3], 6: [5], 7: [6], 8: [7, 6, 1], 9: [5], 10: [7], 11: [9], 12: [11, 10, 4], 13: [12, 11, 8], 14: [13, 12, 2], 15: [14], 16: [15, 13, 4], 17: [14], 18: [11], 19: [18, 17, 14], 20: [17], 21: [19], 22: [21], 23: [18], 24: [23, 22, 17], 25: [22],
         26: [25, 24, 20], 27: [26, 25, 22], 28: [25], 29: [27], 30: [29, 28, 7], 31: [28], 32: [31, 30, 10]}
def max_len_seq(nbits, state=None, length=None, taps=None):
    """A sequence of bits from a shift register that repeats only after 2^nbits - 1; returned with the state after it"""
    if taps is None:
        if nbits not in _TAPS: raise ValueError(f'nbits must be between {min(_TAPS)} and {max(_TAPS)} if taps is None')
        taps = _TAPS[nbits]
    else:
        taps = sorted({int(v) for v in np.asarray(taps).reshape(-1).tolist()}, reverse=True)
        if not taps or taps[-1] < 0 or taps[0] > nbits: raise ValueError('taps must be non-empty with values between zero and nbits (inclusive)')
    L = 2 ** nbits - 1 if length is None else int(length)
    if L < 0: raise ValueError('length must be greater than or equal to 0')
    s = [1] * nbits if state is None else [int(bool(v)) for v in np.asarray(state).reshape(-1).tolist()]
    if len(s) != nbits: raise ValueError('state must be a 1-D array of size nbits')
    if not any(s): raise ValueError('state must not be all zeros')
    n = L + nbits; lags = [0] + [t % nbits for t in taps]
    while len(s) < min(n, 64 * nbits): i = len(s) - nbits; v = 0; [v := v ^ s[i + t] for t in lags]; s.append(v)
    r = np.zeros(n, dtype='int8'); h = min(len(s), n); r[:h] = np.asarray(s[:h], dtype='int8'); k = 1
    while h < n:                                                          # the rule also holds with every distance times 2^k: long stretches at once
        while 2 * k * nbits <= h: k *= 2
        g = min((nbits - max(lags)) * k, n - h); b = h - nbits * k; v = r[b:b + g]
        for t in lags[1:]: v = np.bitwise_xor(v, r[b + t * k:b + t * k + g])
        r[h:h + g] = v; h += g
    return r[:L].copy(), r[L:].copy()
