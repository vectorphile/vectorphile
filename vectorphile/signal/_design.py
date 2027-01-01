"""Design of filters, and their forms: polynomials (tf), roots (zpk), second-order sections (sos)"""
from __future__ import annotations
import cmath
import math
import warnings

import vectorphile.numpy as np
from vectorphile.scipy import special as _sp
from vectorphile.signal.windows import get_window, kaiser

_PI, _EPS = math.pi, 2.220446049250313e-16


class BadCoefficients(UserWarning): pass


def _l(x):
    """any array or number as a flat list"""
    if isinstance(x, (int, float, complex)): return [x]
    if isinstance(x, (list, tuple)) and not any(hasattr(v, 'shape') for v in x): return list(x)
    v = np.atleast_1d(np.asarray(x)).reshape(-1).tolist(); return v
def _arr(v, real=False):
    v = list(v)
    if real or not any(isinstance(q, complex) for q in v): return np.asarray([float(q.real if isinstance(q, complex) else q) for q in v], dtype='float64')
    return np.asarray([complex(q) for q in v], dtype='complex128')
def _mul(a, b):
    r = [0.0] * (len(a) + len(b) - 1)
    for i, p in enumerate(a):
        for j, q in enumerate(b): r[i + j] += p * q
    return r
def _val(p, x):
    r = 0.0
    for c in p: r = r * x + c
    return r
def _prod(v): return math.prod(v, start=1.0)
def _paired(z):
    """every complex root has its conjugate"""
    p = sorted((complex(q) for q in z if complex(q).imag > 0), key=lambda q: (q.real, q.imag)); n = sorted((complex(q).conjugate() for q in z if complex(q).imag < 0), key=lambda q: (q.real, q.imag)); return len(p) == len(n) and all(a == b for a, b in zip(p, n))
def _poly(z):
    r = [1.0]
    for q in z: r = _mul(r, [1.0, -q])
    return [complex(c).real for c in r] if _paired(z) else r
def _roots(p):
    p = _l(p)
    while p and p[0] == 0: p = p[1:]
    t = 0
    while p and p[-1] == 0: p = p[:-1]; t += 1
    if len(p) < 2: return [0.0] * t
    r = np.asarray(np.roots(np.asarray(p))).tolist(); return [q.real if isinstance(q, complex) and q.imag == 0 else q for q in r] + [0.0] * t
def _cplx(v): return np.asarray([complex(q) for q in v], dtype='complex128') if len(list(v)) else np.zeros(0)


# ── forms
def normalize(b, a):
    b2 = np.atleast_2d(np.asarray(b)); a = _l(a)
    if np.ndim(b) > 2: raise ValueError('Numerator polynomial must be rank-1 or rank-2 array.')
    if all(v == 0 for v in a): raise ValueError('Denominator must have at least on nonzero element.')
    while a[0] == 0: a = a[1:]
    n = (b2 / a[0]); a = [v / a[0] for v in a]; k = 0
    while k < n.shape[1] and bool((np.abs(n[:, k]) <= 1e-14).all()): k += 1
    if k: warnings.warn('Badly conditioned filter coefficients (numerator): the results may be meaningless', BadCoefficients, stacklevel=2); k = n.shape[1] - 1 if k == n.shape[1] else k; n = n[:, k:]
    return (n[0] if n.shape[0] == 1 else n).copy(), _arr(a)
def tf2zpk(b, a): b, a = normalize(b, a); b, a = _l(b), _l(a); k = b[0]; return _cplx(_roots(b)) if len(b) > 1 else np.zeros(0), _cplx(_roots(a)) if len(a) > 1 else np.zeros(0), k
def zpk2tf(z, p, k): z, p = _l(z), _l(p); b = _poly(z); return (_arr([k * c for c in b]) if np.ndim(k) == 0 else np.stack([_arr([q * c for c in b]) for q in _l(k)])), _arr(_poly(p))
def sos2tf(sos):
    b, a = [1.0], [1.0]
    for s in np.asarray(sos).tolist(): b, a = _mul(b, s[:3]), _mul(a, s[3:])
    return _arr(b), _arr(a)
def _quad(c):
    """roots of a section's polynomial; a zero leading coefficient drops a root"""
    a, b, d = c
    if a == 0: return [0.0, 0.0] if b == 0 else [-d / b, 0.0]
    b, d = b / a, d / a; q = cmath.sqrt(b * b / 4 - d); r = [-b / 2 + q, -b / 2 - q]
    if q.imag == 0 and not isinstance(b, complex): s = -(b / 2 + math.copysign(q.real, b)); return [s, d / s if s else 0.0]
    return r
def sos2zpk(sos):
    z, p, k = [], [], 1.0
    for s in np.asarray(sos).tolist(): b, a = s[:3], s[3:]; i = next((v for v in b if v), 1.0); z += _quad(b); p += _quad(a); k *= i / a[0]
    return _cplx(z), _cplx(p), k
def _cplxreal(z, tol=None):
    """one of each conjugate pair (upper half), and the real roots, both sorted"""
    z = [complex(v) for v in _l(z)]; tol = 100 * _EPS if tol is None else tol; re = sorted(v.real for v in z if abs(v.imag) <= tol * abs(v)); up = sorted((v for v in z if v.imag > tol * abs(v)), key=lambda v: (round(v.real, 12), v.imag)); dn = [v for v in z if v.imag < -tol * abs(v)]
    if len(up) != len(dn): raise ValueError('Array contains complex value with no matching conjugate.')
    out = []
    for v in up:
        i = min(range(len(dn)), key=lambda i: abs(dn[i].conjugate() - v))
        if abs(dn[i].conjugate() - v) > max(tol, 1e-8) * abs(v) * 1e2: raise ValueError('Array contains complex value with no matching conjugate.')
        out.append((v + dn.pop(i).conjugate()) / 2)
    return out, re
def zpk2sos(z, p, k, pairing=None, *, analog=False):
    """Second-order sections, poles closest to the unit circle last, each paired with its nearest zeros"""
    z, p = _l(z), _l(p); pairing = pairing or ('minimal' if analog else 'nearest')
    if pairing not in ('nearest', 'keep_odd', 'minimal'): raise ValueError(f'pairing must be one of {("nearest", "keep_odd", "minimal")}, not {pairing}')
    if analog and pairing != 'minimal': raise ValueError('for analog zpk2sos conversion, pairing must be "minimal"')
    if analog and len(p) < len(z): raise ValueError('for analog zpk2sos conversion, must have len(p)>=len(z)')
    if not z and not p: return np.asarray([[k, 0.0, 0.0, 1.0, 0.0, 0.0]] if not analog else [[0.0, 0.0, k, 0.0, 0.0, 1.0]])
    if pairing != 'minimal':
        n = max(len(z), len(p)); p, z = p + [0.0] * (n - len(p)), z + [0.0] * (n - len(z)); ns = (n + 1) // 2
        if n % 2 and pairing == 'nearest': p.append(0.0); z.append(0.0)
    else: ns = (len(p) + 1) // 2
    zc, zr = _cplxreal(z); pc, pr = _cplxreal(p); Z = [complex(v) for v in zc] + [complex(v) for v in zr]; P = [complex(v) for v in pc] + [complex(v) for v in pr]; real = lambda v: v.imag == 0
    worst = (lambda P: min(range(len(P)), key=lambda i: abs(P[i].real))) if analog else (lambda P: min(range(len(P)), key=lambda i: abs(1 - abs(P[i]))))
    def near(v, x, which): c = [i for i in range(len(v)) if which == 'any' or real(v[i]) == (which == 'real')]; return min(c, key=lambda i: abs(v[i] - x))
    S = []
    def sec(zs, ps, g=1.0):
        b, a = [g * c for c in _poly(zs)], _poly(ps)
        return [0.0] * (3 - len(b)) + b + [0.0] * (3 - len(a)) + a
    for si in range(ns - 1, -1, -1):
        g = k if si == 0 else 1.0; p1 = P.pop(worst(P))
        if real(p1) and not any(real(v) for v in P):                                       # the only real pole left
            if pairing != 'minimal': z1 = Z.pop(near(Z, p1, 'real')); S.append(sec([z1, 0.0], [p1, 0.0], g))
            elif Z: S.append(sec([Z.pop(near(Z, p1, 'real'))], [p1], g))
            else: S.append(sec([], [p1], g))
        elif len(P) + 1 == len(Z) and not real(p1) and sum(map(real, P)) == 1 and sum(map(real, Z)) == 1: z1 = Z.pop(near(Z, p1, 'complex')); S.append(sec([z1, z1.conjugate()], [p1, p1.conjugate()], g))
        else:
            p2 = p1.conjugate() if not real(p1) else P.pop(min((i for i in range(len(P)) if real(P[i])), key=(lambda i: abs(P[i].real)) if analog else (lambda i: abs(1 - abs(P[i])))))
            if Z:
                z1 = Z.pop(near(Z, p1, 'any'))
                if not real(z1): S.append(sec([z1, z1.conjugate()], [p1, p2], g))
                elif any(map(real, Z)): z2 = Z.pop(near(Z, p1, 'real')); S.append(sec([z1, z2], [p1, p2], g))
                else: S.append(sec([z1], [p1, p2], g))
            else: S.append(sec([], [p1, p2], g))
    return np.asarray([[float(complex(v).real) for v in s] for s in reversed(S)])
def tf2sos(b, a, pairing=None, *, analog=False): return zpk2sos(*tf2zpk(b, a), pairing=pairing, analog=analog)
def _form(z, p, k, output, analog=False):
    if output == 'zpk': return _cplx(z), _cplx(p), k
    if output == 'ba': return zpk2tf(z, p, k)
    if output == 'sos': return zpk2sos(z, p, k, analog=analog)
    raise ValueError(f"'{output}' is not a valid output form.")


# ── analog prototypes
def buttap(N, **_): return np.zeros(0), _cplx([-cmath.exp(1j * _PI * m / (2 * N)) for m in range(-N + 1, N, 2)]), 1.0
def cheb1ap(N, rp, **_):
    if N == 0: return np.zeros(0), np.zeros(0), 10 ** (-rp / 20)
    e = math.sqrt(10 ** (0.1 * rp) - 1); mu = math.asinh(1 / e) / N; p = [-cmath.sinh(mu + 1j * _PI * m / (2 * N)) for m in range(-N + 1, N, 2)]; k = _prod(-q for q in p).real; return np.zeros(0), _cplx(p), k / math.sqrt(1 + e * e) if N % 2 == 0 else k
def cheb2ap(N, rs, **_):
    if N == 0: return np.zeros(0), np.zeros(0), 1.0
    d = 1 / math.sqrt(10 ** (0.1 * rs) - 1); mu = math.asinh(1 / d) / N; z = [-(1j / math.sin(m * _PI / (2 * N))).conjugate() for m in range(-N + 1, N, 2) if m]; p = []
    for m in range(-N + 1, N, 2): q = -cmath.exp(1j * _PI * m / (2 * N)); p.append(1 / complex(math.sinh(mu) * q.real, math.cosh(mu) * q.imag))
    return _cplx(z), _cplx(p), (_prod(-q for q in p) / _prod(-q for q in z)).real
def _rest(k): return cmath.sqrt((1 - k) * (1 + k))
def ellipap(N, rp, rs, **_):
    if N == 0: return np.zeros(0), np.zeros(0), 10 ** (-rp / 20)
    e2 = math.expm1(0.1 * rp * math.log(10))
    if N == 1: p = -math.sqrt(1 / e2); return np.zeros(0), _cplx([p]), -p
    e = math.sqrt(e2); c2 = e2 / math.expm1(0.1 * rs * math.log(10)); K1 = float(_sp.ellipk(c2))
    if c2 == 0: raise ValueError('Cannot design a filter with given rp and rs specifications.')
    q = math.exp(-_PI * float(_sp.ellipkm1(c2)) / K1) ** (1 / N); m = 16 * q * (sum(q ** (i * (i + 1)) for i in range(8)) / (1 + 2 * sum(q ** (i * i) for i in range(1, 9)))) ** 4; K = float(_sp.ellipk(m)); ej = lambda u, m: [float(v) for v in _sp.ellipj(u, m)[:3]]
    ks = [math.sqrt(c2)]; w = 1j / e                                      # inverse of sn at i/e, by descending Landen steps
    while ks[-1] != 0: t = _rest(ks[-1]).real; ks.append((1 - t) / (1 + t))
    for a, b in zip(ks, ks[1:]): w = 2 * w / ((1 + b) * (1 + _rest(a * w)))
    r = (_prod(1 + v for v in ks[1:]) * _PI / 2 * 2 / _PI * cmath.asin(w)).imag; sv, cv, dv = ej(K * r / (N * K1), 1 - m); z, p = [], []
    for j in range(1 - N % 2, N, 2):
        s, c, d = ej(j * K / N, m); v = -complex(c * d * sv * cv, s * dv) / (1 - (d * sv) ** 2)
        if abs(s) > 2e-16: z += [1j / (math.sqrt(m) * s), -1j / (math.sqrt(m) * s)]
        p += [v, v.conjugate()] if j or N % 2 == 0 else [complex(v.real, 0.0)]
    k = (_prod(-v for v in p) / _prod(-v for v in z)).real; return _cplx(z), _cplx(p), k / math.sqrt(1 + e2) if N % 2 == 0 else k
def besselap(N, norm='phase', **_):
    if abs(int(N)) != N: raise ValueError('Filter order must be a nonnegative integer')
    if N == 0: return np.zeros(0), np.zeros(0), 1.0
    c = [math.factorial(2 * N - k) // (2 ** (N - k) * math.factorial(k) * math.factorial(N - k)) for k in range(N, -1, -1)]; last = c[-1]; s = float(last) ** (1 / N); q = [float(v) / s ** i for i, v in enumerate(c)]     # roots scaled to about 1
    z = [complex(0.4, 0.9) ** i for i in range(N)]
    for _ in range(500):                                                  # Durand-Kerner, then Newton's method in exact rational steps
        top = 0.0
        for i in range(N): d = _val(q, z[i]) / _prod(z[i] - z[j] for j in range(N) if j != i); z[i] -= d; top = max(top, abs(d))
        if top < 1e-15: break
    from fractions import Fraction as Q
    out = []
    for r in z:
        if r.imag < -1e-9: continue
        r *= s; re, im = Q(r.real), Q(r.imag) if abs(r.imag) > 1e-9 * abs(r) else Q(0)
        for _ in range(3):
            fr = fi = dr = di = Q(0)
            for v in c: dr, di = dr * re - di * im + fr, dr * im + di * re + fi; fr, fi = fr * re - fi * im + v, fr * im + fi * re
            n = dr * dr + di * di; re, im = re - (fr * dr + fi * di) / n, im - (fi * dr - fr * di) / n; re, im = Q(float(re)), Q(float(im))
        v = complex(float(re), float(im)); out += [v] if im == 0 else [v, v.conjugate()]
    if norm == 'phase': return np.zeros(0), _cplx([v / s for v in out]), 1.0
    if norm == 'delay': return np.zeros(0), _cplx(out), float(last)
    if norm != 'mag': raise ValueError('normalization not understood')
    from vectorphile.optimize import brentq
    w = brentq(lambda w: float(last) / abs(_prod(1j * w - v for v in out)) - math.sqrt(0.5), 1e-9, 10 * s); return np.zeros(0), _cplx([v / w for v in out]), float(last) / w ** N


# ── transformations
def lp2lp_zpk(z, p, k, wo=1.0): wo = float(wo); z, p = _l(z), _l(p); return _cplx([wo * v for v in z]), _cplx([wo * v for v in p]), k * wo ** (len(p) - len(z))
def _gain(z, p): return (_prod(-v for v in z) / _prod(-v for v in p))
def lp2hp_zpk(z, p, k, wo=1.0): wo = float(wo); z, p = _l(z), _l(p); return _cplx([wo / v for v in z] + [0.0] * (len(p) - len(z))), _cplx([wo / v for v in p]), k * complex(_gain(z, p)).real
def _split(v, bw, wo, inv): v = [(bw / 2) / q if inv else q * bw / 2 for q in v]; r = [cmath.sqrt(q * q - wo * wo) for q in v]; return [a + b for a, b in zip(v, r)] + [a - b for a, b in zip(v, r)]
def lp2bp_zpk(z, p, k, wo=1.0, bw=1.0): z, p = _l(z), _l(p); d = len(p) - len(z); return _cplx(_split(z, bw, wo, False) + [0.0] * d), _cplx(_split(p, bw, wo, False)), k * bw ** d
def lp2bs_zpk(z, p, k, wo=1.0, bw=1.0): z, p = _l(z), _l(p); d = len(p) - len(z); return _cplx(_split(z, bw, wo, True) + [1j * wo] * d + [-1j * wo] * d), _cplx(_split(p, bw, wo, True)), k * complex(_gain(z, p)).real
def bilinear_zpk(z, p, k, fs): z, p = _l(z), _l(p); f = 2.0 * fs; return _cplx([(f + v) / (f - v) for v in z] + [-1.0] * (len(p) - len(z))), _cplx([(f + v) / (f - v) for v in p]), k * complex(_prod(f - v for v in z) / _prod(f - v for v in p)).real
def _subst(b, a, num, den):
    """b(s)/a(s) with s = num/den"""
    b, a = _l(b), _l(a); D = max(len(b), len(a)) - 1; P = [[1.0]]; Q = [[1.0]]
    for _ in range(D): P.append(_mul(P[-1], num)); Q.append(_mul(Q[-1], den))
    def t(c):
        r = [0.0]; n = len(c) - 1
        for i, v in enumerate(c): q = [v * w for w in _mul(P[n - i], Q[D - n + i])]; m = max(len(r), len(q)); r = [x + y for x, y in zip([0.0] * (m - len(r)) + r, [0.0] * (m - len(q)) + q)]
        return r
    b, a = t(b), t(a)
    while len(b) > 1 and b[0] == 0: b = b[1:]
    while len(b) > 1 and len(a) > 1 and b[-1] == 0 == a[-1]: b, a = b[:-1], a[:-1]
    return normalize(_arr(b), _arr(a))
def lp2lp(b, a, wo=1.0): return _subst(b, a, [1.0, 0.0], [float(wo)])
def lp2hp(b, a, wo=1.0): return _subst(b, a, [float(wo)], [1.0, 0.0])
def lp2bp(b, a, wo=1.0, bw=1.0): return _subst(b, a, [1.0, 0.0, wo * wo], [float(bw), 0.0])
def lp2bs(b, a, wo=1.0, bw=1.0): return _subst(b, a, [float(bw), 0.0], [1.0, 0.0, wo * wo])
def bilinear(b, a, fs=1.0): return _subst(b, a, [2.0 * fs, -2.0 * fs], [1.0, 1.0])


# ── designs
_BANDS = {'band': 'bandpass', 'bandpass': 'bandpass', 'pass': 'bandpass', 'bp': 'bandpass', 'bs': 'bandstop', 'bandstop': 'bandstop', 'bands': 'bandstop', 'stop': 'bandstop', 'l': 'lowpass', 'low': 'lowpass', 'lowpass': 'lowpass', 'lp': 'lowpass', 'high': 'highpass', 'highpass': 'highpass', 'h': 'highpass', 'hp': 'highpass'}
_KINDS = {'butter': 'butter', 'butterworth': 'butter', 'cauer': 'ellip', 'elliptic': 'ellip', 'ellip': 'ellip', 'bessel': 'bessel', 'bessel_phase': 'bessel', 'bessel_delay': 'bessel', 'bessel_mag': 'bessel', 'cheby1': 'cheby1', 'chebyshev1': 'cheby1', 'chebyshevi': 'cheby1', 'cheby2': 'cheby2', 'chebyshev2': 'cheby2', 'chebyshevii': 'cheby2'}


def iirfilter(N, Wn, rp=None, rs=None, btype='band', analog=False, ftype='butter', output='ba', fs=None):
    if int(N) != N or N < 0: raise ValueError('Filter order must be a nonnegative integer')
    N = int(N); W = [float(w) for w in _l(Wn)]
    if fs is not None:
        if analog: raise ValueError('fs cannot be specified for an analog filter')
        W = [2 * w / float(fs) for w in W]
    if any(w <= 0 for w in W): raise ValueError('filter critical frequencies must be greater than 0')
    if len(W) > 1 and not W[0] < W[1]: raise ValueError('Wn[0] must be less than Wn[1]')
    b, f = _BANDS.get(btype.lower()), _KINDS.get(ftype.lower())
    if b is None: raise ValueError(f"'{btype}' is an invalid bandtype for filter.")
    if f is None: raise ValueError(f"'{ftype}' is not a valid basic IIR filter.")
    if output not in ('ba', 'zpk', 'sos'): raise ValueError(f"'{output}' is not a valid output form.")
    if f in ('cheby1', 'ellip') and rp is None: raise ValueError('passband ripple (rp) must be provided to design this filter.')
    if f in ('cheby2', 'ellip') and rs is None: raise ValueError('stopband attenuation (rs) must be provided to design this filter.')
    z, p, k = buttap(N) if f == 'butter' else besselap(N, ftype.lower().split('_')[1] if '_' in ftype else 'phase') if f == 'bessel' else cheb1ap(N, rp) if f == 'cheby1' else cheb2ap(N, rs) if f == 'cheby2' else ellipap(N, rp, rs)
    if analog: w = W
    else:
        if any(v >= 1 for v in W): raise ValueError('Digital filter critical frequencies must be 0 < Wn < 1' if fs is None else f'Digital filter critical frequencies must be 0 < Wn < fs/2 (fs={fs} -> fs/2={fs / 2})')
        w = [4 * math.tan(_PI * v / 2) for v in W]
    if b in ('lowpass', 'highpass'):
        if len(w) != 1: raise ValueError('Must specify a single critical frequency Wn for lowpass or highpass filter')
        z, p, k = (lp2lp_zpk if b == 'lowpass' else lp2hp_zpk)(z, p, k, w[0])
    else:
        if len(w) != 2: raise ValueError('Wn must specify start and stop frequencies for bandpass or bandstop filter')
        z, p, k = (lp2bp_zpk if b == 'bandpass' else lp2bs_zpk)(z, p, k, math.sqrt(w[0] * w[1]), w[1] - w[0])
    if not analog: z, p, k = bilinear_zpk(z, p, k, 2.0)
    return _form(z, p, k, output, analog)
def butter(N, Wn, btype='low', analog=False, output='ba', fs=None): return iirfilter(N, Wn, btype=btype, analog=analog, output=output, ftype='butter', fs=fs)
def cheby1(N, rp, Wn, btype='low', analog=False, output='ba', fs=None): return iirfilter(N, Wn, rp=rp, btype=btype, analog=analog, output=output, ftype='cheby1', fs=fs)
def cheby2(N, rs, Wn, btype='low', analog=False, output='ba', fs=None): return iirfilter(N, Wn, rs=rs, btype=btype, analog=analog, output=output, ftype='cheby2', fs=fs)
def ellip(N, rp, rs, Wn, btype='low', analog=False, output='ba', fs=None): return iirfilter(N, Wn, rs=rs, rp=rp, btype=btype, analog=analog, output=output, ftype='ellip', fs=fs)
def bessel(N, Wn, btype='low', analog=False, output='ba', norm='phase', fs=None): return iirfilter(N, Wn, btype=btype, analog=analog, output=output, ftype='bessel_' + norm, fs=fs)


def _p10(x): return math.expm1(0.1 * abs(x) * math.log(10))
def _need(nat, gp, gs, kind):
    if kind == 'butter': return math.log10(_p10(gs) / _p10(gp)) / (2 * math.log10(nat))
    if kind == 'cheby': return math.acosh(math.sqrt(_p10(gs) / _p10(gp))) / math.acosh(nat)
    a1 = math.sqrt(_p10(gp) / _p10(gs)); a0 = 1 / nat; K = lambda m: float(_sp.ellipk(m)); return K(a0 * a0) * K(1 - a1 * a1) / (K(1 - a0 * a0) * K(a1 * a1))
def _nat(wp, ws, i, x):
    wp = list(wp); wp[i] = x; return min(abs(w * (wp[0] - wp[1]) / (w * w - wp[0] * wp[1])) for w in ws)
def band_stop_obj(wp, ind, passb, stopb, gpass, gstop, type): return _need(_nat([float(v) for v in _l(passb)], [float(v) for v in _l(stopb)], ind, float(wp)), gpass, gstop, type)
def _order(wp, ws, gp, gs, analog, fs, kind):
    if gp <= 0: raise ValueError('gpass should be larger than 0.0')
    if gs <= 0: raise ValueError('gstop should be larger than 0.0')
    if gp > gs: raise ValueError('gpass should be smaller than gstop')
    from vectorphile.optimize import fminbound
    P, S = [float(v) for v in _l(wp)], [float(v) for v in _l(ws)]
    if fs is not None:
        if analog: raise ValueError('fs cannot be specified for an analog filter')
        P, S = [2 * v / fs for v in P], [2 * v / fs for v in S]
    t = 2 * (len(P) - 1) + 1 + (P[0] >= S[0])
    if not analog: P, S = [math.tan(_PI * v / 2) for v in P], [math.tan(_PI * v / 2) for v in S]
    if t == 1: nat = S[0] / P[0]
    elif t == 2: nat = P[0] / S[0]
    elif t == 3: P[0] = fminbound(band_stop_obj, P[0], S[0] - 1e-12, args=(0, P, S, gp, gs, kind)); P[1] = fminbound(band_stop_obj, S[1] + 1e-12, P[1], args=(1, P, S, gp, gs, kind)); nat = _nat(P, S, 0, P[0])
    else: nat = min(abs((w * w - P[0] * P[1]) / (w * (P[0] - P[1]))) for w in S)
    n = math.ceil(_need(nat, gp, gs, kind)); return n, P, S, t, nat
def _unwarp(w, analog, fs): w = w if analog else [2 / _PI * math.atan(v) for v in w]; w = w if fs is None else [v * fs / 2 for v in w]; return w[0] if len(w) == 1 else np.asarray(w)
def buttord(wp, ws, gpass, gstop, analog=False, fs=None):
    n, P, S, t, nat = _order(wp, ws, gpass, gstop, analog, fs, 'butter'); W0 = _p10(gpass) ** (-1 / (2 * n)) if n else 1.0
    if t == 1: w = [W0 * P[0]]
    elif t == 2: w = [P[0] / W0]
    elif t == 3: d = math.sqrt((P[1] - P[0]) ** 2 + 4 * W0 ** 2 * P[0] * P[1]); w = sorted(abs(v) for v in (((P[1] - P[0]) + d) / (2 * W0), ((P[1] - P[0]) - d) / (2 * W0)))
    else: w = sorted(abs(-v * (P[1] - P[0]) / 2 + math.sqrt(v * v / 4 * (P[1] - P[0]) ** 2 + P[0] * P[1])) for v in (-W0, W0))
    return n, _unwarp(w, analog, fs)
def cheb1ord(wp, ws, gpass, gstop, analog=False, fs=None): n, P, *_ = _order(wp, ws, gpass, gstop, analog, fs, 'cheby'); return n, _unwarp(P, analog, fs)
def ellipord(wp, ws, gpass, gstop, analog=False, fs=None): n, P, *_ = _order(wp, ws, gpass, gstop, analog, fs, 'ellip'); return n, _unwarp(P, analog, fs)
def cheb2ord(wp, ws, gpass, gstop, analog=False, fs=None):
    n, P, S, t, nat = _order(wp, ws, gpass, gstop, analog, fs, 'cheby'); f = 1 / math.cosh(1 / n * math.acosh(math.sqrt(_p10(gstop) / _p10(gpass))))
    if t == 1: w = [P[0] / f]
    elif t == 2: w = [P[0] * f]
    elif t == 3: a = f / 2 * (P[0] - P[1]) + math.sqrt(f * f * (P[1] - P[0]) ** 2 / 4 + P[1] * P[0]); w = [a, P[1] * P[0] / a]
    else: a = 1 / (2 * f) * (P[0] - P[1]) + math.sqrt((P[1] - P[0]) ** 2 / (4 * f * f) + P[1] * P[0]); w = [a, P[0] * P[1] / a]
    return n, _unwarp(w, analog, fs)
def iirdesign(wp, ws, gpass, gstop, analog=False, ftype='ellip', output='ba', fs=None):
    P, S = _l(wp), _l(ws); f = _KINDS.get(ftype)
    if f is None: raise ValueError(f'Invalid IIR filter type: {ftype}')
    if f == 'bessel': raise ValueError(f"{ftype} does not have order selection. Use iirfilter function.")
    if len(P) != len(S) or len(P) not in (1, 2): raise ValueError('wp and ws must have one or two elements each, and the same shape')
    if len(P) == 2 and not (P[0] < S[0] < S[1] < P[1] or S[0] < P[0] < P[1] < S[1]): raise ValueError('Passband must lie strictly inside stopband or vice versa')
    b = ('lowpass', 'highpass', 'bandstop', 'bandpass')[2 * (len(P) - 1) + (P[0] >= S[0])]; n, w = {'butter': buttord, 'cheby1': cheb1ord, 'cheby2': cheb2ord, 'ellip': ellipord}[f](wp, ws, gpass, gstop, analog, fs); return iirfilter(n, w, rp=gpass, rs=gstop, analog=analog, btype=b, ftype=f, output=output, fs=fs)
def _notch(w0, Q, notch, fs):
    w0 = 2 * float(w0) / fs
    if not 0 < w0 < 1: raise ValueError('w0 should be such that 0 < w0 < 1')
    b = math.tan(w0 / float(Q) * _PI / 2); g = 1 / (1 + b); c = math.cos(w0 * _PI); n = [g, -2 * c * g, g] if notch else [1 - g, 0.0, g - 1]; return _arr(n), _arr([1.0, -2 * g * c, 2 * g - 1])
def iirnotch(w0, Q, fs=2.0): return _notch(w0, Q, True, fs)
def iirpeak(w0, Q, fs=2.0): return _notch(w0, Q, False, fs)
def iircomb(w0, Q, ftype='notch', fs=2.0, *, pass_zero=False):
    w0, Q, fs = float(w0), float(Q), float(fs); f = ftype.lower()
    if not 0 < w0 < fs / 2: raise ValueError(f'w0 must be between 0 and {fs / 2} (Nyquist), but given {w0}.')
    if f not in ('notch', 'peak'): raise ValueError('ftype must be either notch or peak.')
    N = round(fs / w0)
    if abs(w0 - fs / N) / fs > 1e-14: raise ValueError('fs must be divisible by w0.')
    w = 2 * _PI * w0 / fs / Q; G0, G = (1, 0) if f == 'notch' else (0, 1); b = math.tan(N * w / 4) if G0 or G else 0; x = (1 - b) / (1 + b); bx = (G0 + G * b) / (1 + b); by = (G0 - G * b) / (1 + b); neg = (f == 'peak' and pass_zero) or (f == 'notch' and not pass_zero); return _arr([bx] + [0.0] * (N - 1) + [-by if neg else by]), _arr([1.0] + [0.0] * (N - 1) + [-x if neg else x])
def gammatone(freq, ftype, order=None, numtaps=None, fs=None, **_):
    f = float(freq); fs = 2.0 if fs is None else float(fs)
    if not 0 < f < fs / 2: raise ValueError(f'The frequency must be between 0 and {fs / 2} (Nyquist), but given {freq}.')
    erb = lambda f: 24.7 + f / 9.26449; t = ftype.lower()
    if t == 'fir':
        o = 4 if order is None else int(order); n = max(int(fs * 0.015), 15) if numtaps is None else int(numtaps); bw = 1.019 * erb(f); w = _PI * f / (fs / 2) ; b = [(i / fs) ** (o - 1) * math.exp(-2 * _PI * bw * i / fs) * math.cos(2 * _PI * f * i / fs) for i in range(n)]; s = 2 * (2 * _PI * bw) ** o / math.factorial(o - 1) / fs; return _arr([v * s for v in b]), _arr([1.0])
    if t != 'iir': raise ValueError('ftype must be either fir or iir.')
    T = 1 / fs; B = 2 * _PI * 1.019 * erb(f); a = 2 * f * _PI * T; e, c, s = math.exp(B * T), math.cos(a), math.sin(a); g1 = -2 * cmath.exp(2j * a) * T; g2 = 2 * cmath.exp(-B * T + 1j * a) * T; r1, r2 = math.sqrt(3 + 2 ** 1.5) * s, math.sqrt(3 - 2 ** 1.5) * s
    g = abs((g1 + g2 * (c - r2)) * (g1 + g2 * (c + r2)) * (g1 + g2 * (c - r1)) * (g1 + g2 * (c + r1)) / (-2 / cmath.exp(2 * B * T) - 2 * cmath.exp(2j * a) + 2 * (1 + cmath.exp(2j * a)) / e) ** 4); b, d = [T ** 4 / g], [1.0]
    for i, q in enumerate((-4 * c, 6 * math.cos(2 * a), -4 * math.cos(3 * a), math.cos(4 * a)), 1): b.append(T ** 4 / g * q * math.exp(-i * B * T))
    for _ in range(4): d = _mul(d, [1.0, -2 * c / e, math.exp(-2 * B * T)])
    return _arr(b), _arr(d)


# ── frequency responses
def _freqs(worN, whole, fs, include=False):
    """frequencies in radians per sample"""
    if worN is None or isinstance(worN, int) or np.ndim(worN) == 0 and float(worN) == int(worN): n = 512 if worN is None else int(worN); top = 2 * _PI if whole else _PI; return np.arange(n) * (top / (n - 1 if include and not whole and n > 1 else n))
    return np.atleast_1d(np.asarray(worN)).astype('float64') * (2 * _PI / fs)
def _horner(p, x):
    r = x * 0.0
    for c in p: r = r * x + c
    return r
def freqz(b, a=1, worN=512, whole=False, plot=None, fs=2 * _PI, include_nyquist=False):
    """Frequency response of a digital filter: (frequencies, complex response)"""
    w = _freqs(worN, whole, fs, include_nyquist); a, b = _l(a), _l(b); n = w.size; uniform = isinstance(worN, int) and not include_nyquist and n * (1 if whole else 2) >= max(len(a), len(b))
    def ev(c):
        if len(c) == 1: return np.zeros(n) + c[0]
        if uniform and len(c) > 8: m = n if whole else 2 * n; return np.fft.fft(_arr(c), m)[:n]
        return _horner(c[::-1], np.exp(-1j * w))
    h = ev(b) / ev(a)
    if h.dtype.kind != 'c': h = h.astype('complex128')
    w = w * (fs / (2 * _PI))
    if plot is not None: plot(w, h)
    return w, h
def freqz_zpk(z, p, k, worN=512, whole=False, fs=2 * _PI):
    w = _freqs(worN, whole, fs); e = np.exp(1j * w); h = e * 0.0 + k
    for v in _l(z): h = h * (e - v)
    for v in _l(p): h = h / (e - v)
    return w * (fs / (2 * _PI)), h
def freqz_sos(sos, worN=512, whole=False, fs=2 * _PI):
    h = 1.0
    for s in np.asarray(sos).tolist(): w, r = freqz(s[:3], s[3:], worN, whole, fs=fs); h = h * r
    return w, h
sosfreqz = freqz_sos
def findfreqs(num, den, N, kind='ba'):
    p = (_roots(den) if kind == 'ba' else _l(den)) or [-1000.0]; z = _roots(num) if kind == 'ba' else _l(num); e = [complex(v) for v in (*[v for v in p if complex(v).imag >= 0], *[v for v in z if abs(v) < 1e5 and complex(v).imag >= 0])]
    hi = round(math.log10(max(3 * abs(v.real + (v.real == 0 and v.imag == 0) * 1e-3 if False else v.real) + 1.5 * v.imag for v in e)) + 0.5); lo = round(math.log10(0.1 * min(abs((v + (abs(v) < 1e-10)).real) + 2 * v.imag for v in e)) - 0.5); return np.logspace(lo, hi, N)
def freqs(b, a, worN=200, plot=None):
    w = findfreqs(b, a, 200 if worN is None else worN) if worN is None or isinstance(worN, int) else np.atleast_1d(np.asarray(worN)).astype('float64'); s = 1j * w; h = _horner(_l(b), s) / _horner(_l(a), s)
    if plot is not None: plot(w, h)
    return w, h
def freqs_zpk(z, p, k, worN=200):
    w = findfreqs(z, p, 200 if worN is None else worN, 'zp') if worN is None or isinstance(worN, int) else np.atleast_1d(np.asarray(worN)).astype('float64'); s = 1j * w; h = s * 0.0 + k
    for v in _l(z): h = h * (s - v)
    for v in _l(p): h = h / (s - v)
    return w, h
def group_delay(system, w=512, whole=False, fs=2 * _PI):
    w = _freqs(w, whole, fs); b, a = map(_l, system); c = _mul(b, [complex(v).conjugate() if isinstance(v, complex) else v for v in a[::-1]]); z = np.exp(-1j * w); n = _horner([v * i for i, v in enumerate(c)][::-1], z); d = _horner(c[::-1], z); bad = np.abs(d) < 10 * _EPS
    if bool(bad.any()): warnings.warn('The group delay is singular at frequencies where the denominator is zero, setting to 0', RuntimeWarning, stacklevel=2)
    return w * (fs / (2 * _PI)), np.where(bad, 0.0, (n / np.where(bad, 1.0, d)).real - (len(a) - 1))


# ── FIR
def kaiser_beta(a): return 0.1102 * (a - 8.7) if a > 50 else 0.5842 * (a - 21) ** 0.4 + 0.07886 * (a - 21) if a > 21 else 0.0
def kaiser_atten(numtaps, width): return 2.285 * (numtaps - 1) * _PI * width + 7.95
def kaiserord(ripple, width):
    A = abs(ripple)
    if A < 8: raise ValueError(f'Requested maximum ripple attenuation {A} is too small for the Kaiser formula.')
    return math.ceil((A - 7.95) / 2.285 / (_PI * width) + 1), kaiser_beta(A)
def firwin(numtaps, cutoff, *, width=None, window='hamming', pass_zero=True, scale=True, fs=None):
    """FIR filter from the ideal response cut off by a window"""
    ny = 0.5 * (2.0 if fs is None else float(fs)); c = [float(v) / ny for v in _l(cutoff)]
    if not c: raise ValueError('At least one cutoff frequency must be given.')
    if min(c) <= 0 or max(c) >= 1: raise ValueError('Invalid cutoff frequency: frequencies must be greater than 0 and less than fs/2.')
    if any(b <= a for a, b in zip(c, c[1:])): raise ValueError('Invalid cutoff frequencies: the frequencies must be strictly increasing.')
    if width is not None: window = ('kaiser', kaiser_beta(kaiser_atten(numtaps, float(width) / ny)))
    if isinstance(pass_zero, str):
        if pass_zero not in ('bandpass', 'lowpass', 'highpass', 'bandstop'): raise ValueError(f'pass_zero must be True, False, "bandpass", "lowpass", "highpass", or "bandstop", got {pass_zero}')
        pass_zero = pass_zero in ('lowpass', 'bandstop')
    ps = bool(len(c) & 1) ^ bool(pass_zero)
    if ps and numtaps % 2 == 0: raise ValueError('A filter with an even number of coefficients must have zero response at the Nyquist frequency.')
    c = [0.0] * bool(pass_zero) + c + [1.0] * ps; m = np.arange(numtaps) - 0.5 * (numtaps - 1); h = m * 0.0
    for a, b in zip(c[::2], c[1::2]): h = h + b * np.sinc(b * m) - a * np.sinc(a * m)
    h = h * get_window(window, numtaps, fftbins=False)
    if scale: a, b = c[0], c[1]; f = 0.0 if a == 0 else 1.0 if b == 1 else 0.5 * (a + b); h = h / float((h * np.cos(_PI * m * f)).sum())
    return h
def firwin2(numtaps, freq, gain, *, nfreqs=None, window='hamming', antisymmetric=False, fs=None):
    fs = 2.0 if fs is None else float(fs); ny = fs / 2; f, g = [float(v) for v in _l(freq)], [float(v) for v in _l(gain)]
    if len(f) != len(g): raise ValueError('freq and gain must be of same length.')
    if nfreqs is not None and numtaps >= nfreqs: raise ValueError(f'ntaps must be less than nfreqs, but firwin2 was called with ntaps={numtaps} and nfreqs={nfreqs}')
    if f[0] != 0 or f[-1] != ny: raise ValueError('freq must start with 0 and end with fs/2.')
    if any(b < a for a, b in zip(f, f[1:])): raise ValueError('The values in freq must be nondecreasing.')
    t = (3 if numtaps % 2 else 4) if antisymmetric else (1 if numtaps % 2 else 2)
    if t in (2, 3) and g[-1] != 0: raise ValueError(f'A Type {t * "I" if t < 4 else "IV"} filter must have zero gain at the Nyquist frequency.')
    if t in (3, 4) and g[0] != 0: raise ValueError(f'A Type {t * "I" if t < 4 else "IV"} filter must have zero gain at zero frequency.')
    n = nfreqs or 1 + 2 ** math.ceil(math.log2(numtaps))
    for i in range(len(f) - 1):
        if f[i] == f[i + 1]: f[i] -= _EPS * ny; f[i + 1] += _EPS * ny
    x = np.arange(n) * (ny / (n - 1)); y = np.interp(x, np.asarray(f), np.asarray(g)) * np.exp(-(numtaps - 1) / 2 * 1j * _PI * x / ny)
    if t > 2: y = y * 1j
    h = np.fft.irfft(y, 2 * (n - 1))[:numtaps]; h = h * get_window(window, numtaps, fftbins=False) if window is not None else h.copy()
    if t == 3: h[h.size // 2] = 0.0
    return h
def firls(numtaps, bands, desired, *, weight=None, fs=None):
    """Linear-phase filter with the least squared error over the bands"""
    ny = 0.5 * (2.0 if fs is None else float(fs)); numtaps = int(numtaps)
    if numtaps % 2 == 0 or numtaps < 1: raise ValueError('numtaps must be odd and >= 1')
    M = (numtaps - 1) // 2; B = np.asarray(bands).astype('float64').reshape(-1) / ny; D = np.asarray(desired).astype('float64').reshape(-1)
    if B.size % 2: raise ValueError('bands must contain frequency pairs.')
    if D.size != B.size: raise ValueError(f'desired must have one entry per frequency, got {D.size} gains for {B.size} frequencies.')
    b, d = B.reshape(-1, 2).tolist(), D.reshape(-1, 2).tolist(); W = [1.0] * len(b) if weight is None else [float(v) for v in _l(weight)]; n = np.arange(numtaps).astype('float64'); q = n * 0.0
    for (l, h), w in zip(b, W): q = q + w * (np.sinc(h * n) * h - np.sinc(l * n) * l)
    i = np.arange(M + 1); Q = q[np.abs(i.reshape(-1, 1) - i)] + q[i.reshape(-1, 1) + i]; n = n[:M + 1]; r = n * 0.0
    for (l, h), (p, s), w in zip(b, d, W):
        m = (s - p) / (h - l); c = p - l * m; t = w * (h * (m * h + c) * np.sinc(h * n) - l * (m * l + c) * np.sinc(l * n)); v = n[1:] * _PI; t[0] = w * (h * (m * h + c) - l * (m * l + c)) - w * m * (h * h - l * l) / 2; t[1:] = t[1:] + w * m * _PI * (np.cos(v * h) - np.cos(v * l)) / (v * v) / _PI * 1.0; r = r + t
    a = np.linalg.solve(Q, r); return np.concatenate([a[1:][::-1], 2 * a[:1], a[1:]])
def firwin_2d(hsize, window, *, fc=None, fs=2, circular=False, pass_zero=True, scale=True):
    if len(hsize) != 2: raise ValueError('hsize must be a 2-element tuple or list')
    if circular:
        if fc is None: raise ValueError('Cutoff frequency `fc` must be provided when `circular` is True')
        n = max(hsize) * 8; a, b = np.linspace(-1, 1, hsize[0]).reshape(1, -1), np.linspace(-1, 1, hsize[1]).reshape(-1, 1); r = np.sqrt(a * a + b * b); return np.interp(r.reshape(-1), np.linspace(0, 1, n), firwin(n, fc, window=window, fs=fs)).reshape(r.shape)
    if len(window) != 2: raise ValueError('window must be a 2-element tuple or list')
    if fc is None: raise ValueError('Cutoff frequency `fc` must be provided')
    return np.outer(*(firwin(n, fc, window=w, fs=fs) for n, w in zip(hsize, window)))
def minimum_phase(h, method='homomorphic', n_fft=None, *, half=True):
    h = np.asarray(h).astype('float64'); n = h.size
    if h.ndim != 1 or n <= 2: raise ValueError('h must be 1-D and at least 2 samples long')
    if method not in ('homomorphic', 'hilbert'): raise ValueError(f"method must be 'homomorphic' or 'hilbert', got {method!r}")
    m = n // 2
    if not half and method == 'hilbert': raise ValueError('`half=False` is only supported when `method="homomorphic"`')
    N = n_fft or 2 ** math.ceil(math.log2(2 * (n - 1) / 0.01))
    if N < n: raise ValueError(f'n_fft must be at least len(h)=={n}')
    H = np.fft.fft(h, N)
    if method == 'hilbert':
        r = (H * np.exp(1j * (np.arange(N) * (2 * _PI / N * m)))).real; dp, ds = float(r.max()) - 1, 0 - float(r.min()); S = 4 / (math.sqrt(1 + dp + ds) + math.sqrt(1 - dp + ds)) ** 2; r = np.sqrt(np.maximum((r + ds) * S, 0.0)) + 1e-10; k = np.zeros(N); k[1:N // 2] = 1.0; k[N // 2 + 1:] = -1.0; o = np.fft.ifft(r * np.exp(np.fft.fft(k * np.fft.ifft(np.log(r))))).real
    else:
        a = np.abs(H); a = a + 1e-7 * float(a[a > 0].min()); a = np.log(a) * (0.5 if half else 1.0); c = np.fft.ifft(a).real; w = np.zeros(N); w[0] = 1.0; w[1:N // 2] = 2.0; w[N // 2] = 1.0 if N % 2 == 0 else 2.0; o = np.fft.ifft(np.exp(np.fft.fft(c * w))).real
    return o[:m + n % 2 if half else n].copy()


def remez(numtaps, bands, desired, *, weight=None, type='bandpass', maxiter=25, grid_density=16, fs=None):
    """The linear-phase filter with the smallest worst error (Parks and McClellan)"""
    fs = 1.0 if fs is None else float(fs); kind = {'bandpass': 1, 'differentiator': 2, 'hilbert': 3}.get(type)
    if kind is None: raise ValueError("Type must be 'bandpass', 'differentiator', or 'hilbert'")
    b = [float(v) / fs for v in _l(bands)]; d = [float(v) for v in _l(desired)]; nb = len(b) // 2; W = [1.0] * nb if weight is None else [float(v) for v in _l(weight)]
    if any(y < x for x, y in zip(b, b[1:])) or b[-1] > 0.5: raise ValueError('Band edges must be increasing and at most fs/2.')
    if len(d) != nb: raise ValueError('`desired` must have half as many elements as `bands`.')
    neg = kind > 1; odd = numtaps % 2; r = numtaps // 2 + (1 if odd and not neg else 0); step = 0.5 / (grid_density * r); G, D, w = [], [], []          # H = Q(f) P(cos 2 pi f), with r coefficients in P
    for i in range(nb):
        lo, hi = b[2 * i], b[2 * i + 1]
        if neg and i == 0 and lo < step: lo = step
        n = max(int((hi - lo) / step + 0.5), 1); g = [lo + step * j for j in range(n)] + [hi]
        if i == nb - 1 and neg == bool(odd) and g[-1] > 0.5 - step: g = [v for v in g if v <= 0.5 - step]
        for f in g: G.append(f); D.append(d[i] * (f if kind == 2 else 1.0)); w.append(W[i] / f if kind == 2 and d[i] > 1e-4 else W[i])
    Q = [1.0 if odd and not neg else math.cos(_PI * f) if not neg else math.sin(2 * _PI * f) if odd else math.sin(_PI * f) for f in G]; g, x = np.asarray(G), np.cos(2 * _PI * np.asarray(G)); D, w = np.asarray(D) / np.asarray(Q), np.asarray(w) * np.asarray(Q); N = g.size
    cut = [i for i in range(1, N) if G[i] - G[i - 1] > 1.5 * step]; E = [round(i * (N - 1) / r) for i in range(r + 1)]; X = x.tolist(); starts = {0, *cut}; stops = {N - 1, *(i - 1 for i in cut)}
    for _ in range(maxiter * 4):
        xe = [X[i] for i in E]; big = 2.0; lam = [1 / math.prod(big * (a - c) for j, c in enumerate(xe) if j != i) for i, a in enumerate(xe)]; De, We = [float(D[i]) for i in E], [float(w[i]) for i in E]
        dev = sum(l * v for l, v in zip(lam, De)) / sum((-1) ** i * l / v for i, (l, v) in enumerate(zip(lam, We))); y = [v - (-1) ** i * dev / q for i, (v, q) in enumerate(zip(De, We))]; beta = [l * (a - xe[-1]) for l, a in zip(lam, xe)][:-1]
        diff = x.reshape(-1, 1) - np.asarray(xe[:-1]); hit = np.abs(diff) < 1e-15; c = np.asarray(beta) / np.where(hit, 1.0, diff); A = (c @ np.asarray(y[:-1])) / c.sum(axis=1); row = hit.any(axis=1); A = np.where(row, hit.astype('float64') @ np.asarray(y[:-1]), A); e = ((D - A) * w).tolist()
        c = [i for i in range(N) if (i in starts or (e[i] - e[i - 1]) * (1 if e[i] > 0 else -1) > 0) and (i in stops or (e[i] - e[i + 1]) * (1 if e[i] > 0 else -1) >= 0) and abs(e[i]) >= abs(dev) * (1 - 1e-6)]
        k = []
        for i in c:                                                       # alternate in sign, keeping the larger of two neighbours
            if k and (e[i] > 0) == (e[k[-1]] > 0): k[-1] = i if abs(e[i]) > abs(e[k[-1]]) else k[-1]
            else: k.append(i)
        while len(k) > r + 1:
            if len(k) - r - 1 == 1: k.pop(0 if abs(e[k[0]]) < abs(e[k[-1]]) else -1); break
            i = min(range(len(k) - 1), key=lambda i: min(abs(e[k[i]]), abs(e[k[i + 1]])))
            if i == 0 and abs(e[k[0]]) < abs(e[k[1]]): k.pop(0)
            elif i == len(k) - 2 and abs(e[k[-1]]) < abs(e[k[-2]]): k.pop()
            else: del k[i:i + 2]
        if len(k) < r + 1: raise ValueError(f'Failure to converge at iteration {_ + 1}, try reducing transition band width.')
        if k == E: break
        E = k
    M = 2 * numtaps; xs = [math.cos(2 * _PI * j / M) for j in range(numtaps + 1)]; H = []
    for v in xs:
        t = next((i for i, a in enumerate(xe[:-1]) if abs(v - a) < 1e-14), None)
        if t is not None: H.append(y[t])
        else: c = [q / (v - a) for q, a in zip(beta, xe)]; H.append(sum(q * u for q, u in zip(c, y)) / sum(c))
    mid = (numtaps - 1) / 2; out = []
    for n in range(numtaps):
        s = 0.0
        for j in range(numtaps + 1):
            f = j / M; q = 1.0 if odd and not neg else math.cos(_PI * f) if not neg else math.sin(2 * _PI * f) if odd else math.sin(_PI * f); t = H[j] * q * (math.sin(2 * _PI * f * (mid - n)) if neg else math.cos(2 * _PI * f * (n - mid))); s += t * (0.5 if j in (0, numtaps) else 1.0)
        out.append(2 * s / M)
    return _arr(out)


def savgol_coeffs(window_length, polyorder, deriv=0, delta=1.0, pos=None, use='conv'):
    if polyorder >= window_length: raise ValueError('polyorder must be less than window_length.')
    pos = (window_length // 2 if window_length % 2 else window_length / 2 - 0.5) if pos is None else pos
    if not 0 <= pos < window_length: raise ValueError('pos must be nonnegative and less than window_length.')
    if use not in ('conv', 'dot'): raise ValueError("`use` must be 'conv' or 'dot'")
    if deriv > polyorder: return np.zeros(window_length)
    x = np.arange(window_length).astype('float64') - pos; x = x[::-1].copy() if use == 'conv' else x; s = max(1.0, float(np.abs(x).max())); A = np.stack([(x / s) ** k for k in range(polyorder + 1)]); y = np.zeros(polyorder + 1); y[deriv] = math.factorial(deriv) / (delta * s) ** deriv if deriv else 1.0; return np.linalg.lstsq(A, y, rcond=None)[0]
