"""scipy.special: special functions, native and in double precision (float32 in gives float32 out)."""
from __future__ import annotations
import math
import struct

import vectorphile.numpy as np
from vectorphile._core import _vp_sci as _S
from vectorphile._core.complex import ComplexNDArray as _Z
from vectorphile._core.ndarray import NDArray as _N
from vectorphile.scipy._base import _in, public as _public, scalar as _scalar


_watch = False                                         # True while seterr asks for errors to be reported


def _map(name, *args):
    if not _watch: return _native(name, *args)
    r = _native(name, *args); _more._report(name, [_in(a) for a in args], r); return r


def _native(name, *args):
    args = [_in(a) for a in args]
    if all(type(a) in (int, float) for a in args):
        out = bytearray(8); _S.smap(name, 1, out, *(np.array([float(a)]).tobytes() for a in args)); return struct.unpack('d', out)[0]
    arrs = [np.asarray(a) for a in args]
    if any(a.dtype.kind == 'c' for a in arrs): raise TypeError(f'{name} is defined here for real numbers')
    single = all(a.dtype in ('float32', 'float16', 'bfloat16') for a, x in zip(arrs, args) if type(x) not in (int, float)); arrs = [a.astype('float64') for a in arrs]
    shape = np.broadcast_shapes(*(a.shape for a in arrs)); n = math.prod(shape); out = np.empty(shape, 'float64')
    _S.smap(name, n, out._get_buf(), *((a if a.size == 1 else np.broadcast_to(a, shape)).contiguous().copy()._get_buf() if a.shape != shape else a.contiguous()._get_buf() for a in arrs))
    r = out.astype('float32') if single else out
    return r.item() if r.ndim == 0 else r


def _define(names, n, doc):
    for name in names.split():
        exec(f'def {name}({", ".join("abcd"[:n]) if n > 1 else "x"}): return _map({name!r}, {", ".join("abcd"[:n]) if n > 1 else "x"})\n{name}.__doc__ = {doc!r}', globals())
        globals()[name].__module__ = __name__


_define('gamma gammaln gammasgn rgamma erfcx erfinv erfcinv ndtr log_ndtr ndtri ndtri_exp j0 j1 y0 y1 i0 i1 i0e i1e k0 k1 ellipk ellipe exp1 entr expit logit dawsn exprel log1p expm1 cbrt kolmogorov digamma expi erf erfc', 1, 'Element by element, as scipy.special')
_define('gammainc gammaincc gammaincinv gammainccinv beta betaln jv yv iv ive kv kve expn xlogy xlog1py rel_entr kl_div huber stdtr stdtrit owens_t eval_legendre eval_chebyt eval_chebyu eval_hermite binom', 2, 'Element by element, as scipy.special')
_define('betainc betaincc betaincinv betainccinv hyp1f1 eval_genlaguerre eval_gegenbauer lpmv', 3, 'Element by element, as scipy.special')
_define('hyp2f1', 4, 'The hypergeometric function 2F1(a, b; c; z)')
psi, jn, erf_inv, lgamma = digamma, jv, erfinv, gammaln


def loggamma(z, out=None):
    """The logarithm of the gamma function, continued through the complex plane (cut along the negative real axis)"""
    z = np.asarray(_in(z))
    if z.dtype.kind != 'c': r = np.asarray(gammaln(z)); return _scalar(np.where(np.asarray(z) < 0, np.nan, r))
    one = z.ndim == 0; w = z.astype('complex128').reshape(-1); x, y = w.real, w.imag; pole = (y == 0) & (x <= 0) & (x == np.floor(x)); mirror = (x < 0.1) & (np.abs(y) <= 7)
    # left of 0.1 the value comes from 1 - z; what is left goes up until Stirling's series is exact
    a = np.where(mirror, 1 - x, x); b = np.where(mirror, -y, y); sr, si = np.zeros(a.shape), np.zeros(a.shape); near = np.abs(b) <= 7
    for _ in range(8):
        up = near & (a < 8)
        if not up.any(): break
        sr = sr + np.where(up, 0.5 * np.log(np.where(up, a * a + b * b, 1.0)), 0.0); si = si + np.where(up, np.arctan2(b, a), 0.0); a = np.where(up, a + 1, a)
    u = a + 1j * b; r = 1 / u; q = r * r; t = np.zeros(a.shape) + 0j
    for c in (-2.955065359477124183e-2, 6.4102564102564102564e-3, -1.9175269175269175269e-3, 8.4175084175084175084e-4, -5.952380952380952381e-4, 7.9365079365079365079e-4, -2.7777777777777777778e-3, 8.3333333333333333333e-2): t = t * q + c
    v = (u - 0.5) * np.log(u) - u + 0.91893853320467274178 + t * r - (sr + 1j * si)
    if mirror.any():                                    # log(pi / sin(pi z)) - loggamma(1 - z), on the branch that joins up
        m = np.where(mirror, x, 0.5); n = np.where(mirror, y, 0.0); k = np.round(m); f = math.pi * (m - k); g = np.where(k % 2 == 0, 1.0, -1.0)
        s = g * np.sin(f) * np.cosh(math.pi * n) + 1j * (g * np.cos(f) * np.sinh(math.pi * n))
        s = np.where(pole, 1.0, s); w2 = 1.1447298858494001741 + 1j * (np.copysign(2 * math.pi, n) * np.floor(0.5 * m + 0.25)) - np.log(s) - v; v = np.where(mirror, w2, v)
    v = np.where(pole, complex('nan'), v).reshape(z.shape)
    return complex(v.reshape(-1)[0]) if one else v


def _complex_or(real_f, name):
    def f(x):
        z = _in(x)
        if type(z) is complex or type(z) is _Z or getattr(getattr(z, 'dtype', None), 'kind', '') == 'c': return getattr(np, name)(z)
        return real_f(x)
    f.__name__, f.__module__ = real_f.__name__, __name__; return f


log1p, expm1 = _complex_or(log1p, 'log1p'), _complex_or(expm1, 'expm1')
def zeta(x, q=None):
    """The Riemann zeta function, or Hurwitz's with q"""
    return _map('zeta1', x) if q is None else _map('zeta', x, q)
def zetac(x): return zeta(x) - 1
def polygamma(n, x): return _map('polygamma', n, x)
def eval_laguerre(n, x): return _map('eval_genlaguerre', n, 0.0, x)
def eval_hermitenorm(n, x): return _map('eval_hermite', n, np.asarray(_in(x), 'float64') / math.sqrt(2)) * 2.0 ** (-0.5 * np.asarray(_in(n), 'float64'))
def airy(x): return tuple(_map(f'airy{i}', x) for i in range(4))
def _agm(m, m1):
    """the arithmetic-geometric means of 1 and sqrt(m1): lists of a and c"""
    a, b, c = [m * 0 + 1.0], np.sqrt(m1), [np.sqrt(m)]
    for _ in range(9): p = a[-1]; a.append((p + b) / 2); c.append((p - b) / 2); b = np.sqrt(p * b)
    return a, c
def ellipkm1(p):
    """The complete elliptic integral of the first kind around m = 1: K(1 - p), exact for tiny p"""
    p = np.asarray(_in(p), 'float64'); z = p == 0; q = np.where(z, 1.0, p); a, _ = _agm(p * 0, q); return _scalar(np.where(z, np.inf, np.where(q < 1e-16, math.log(4) - 0.5 * np.log(q), math.pi / 2 / a[-1])))
def ellipj(u, m):
    """Jacobi's elliptic functions sn, cn, dn and the amplitude"""
    u, m = np.broadcast_arrays(np.asarray(_in(u), 'float64'), np.asarray(_in(m), 'float64')); bad = (m < 0) | (m > 1) | np.isnan(m); one = m > 1 - 1e-15; q = np.where(bad | one, 0.0, m); a, c = _agm(q, 1 - q); f = 2.0 ** 9 * a[-1] * u
    for i in range(9, 0, -1): f = (np.arcsin(np.clip(c[i] / a[i] * np.sin(f), -1.0, 1.0)) + f) / 2
    s, k = np.sin(f), np.cos(f); h = 1 / np.cosh(np.clip(u, -700.0, 700.0)); r = (np.where(one, np.tanh(u), s), np.where(one, h, k), np.where(one, h, np.sqrt((1 - q) + q * k * k)), np.where(one, 2 * np.arctan(np.tanh(u / 2)), f)); return tuple(_scalar(np.where(bad, np.nan, v)) for v in r)
def multigammaln(a, d): return d * (d - 1) / 4 * math.log(math.pi) + sum(gammaln(a - 0.5 * j) for j in range(d))
def poch(z, m): return _scalar(np.asarray(np.exp(np.asarray(gammaln(np.asarray(_in(z), 'float64') + m)) - np.asarray(gammaln(z)))) * np.asarray(gammasgn(np.asarray(_in(z), 'float64') + m)) * np.asarray(gammasgn(z)))
def pseudo_huber(delta, r): d, r = np.asarray(_in(delta), 'float64'), np.asarray(_in(r), 'float64'); return _scalar(d * d * (np.sqrt(1 + (r / d) ** 2) - 1))
def boxcox(x, lmbda): x, l = np.asarray(_in(x), 'float64'), np.asarray(_in(lmbda), 'float64'); s = np.where(l == 0, 1.0, l); return _scalar(np.where(l == 0, np.log(x), np.asarray(_map('expm1', l * np.log(x))) / s))
def inv_boxcox(y, lmbda): y, l = np.asarray(_in(y), 'float64'), np.asarray(_in(lmbda), 'float64'); s = np.where(l == 0, 1.0, l); return _scalar(np.where(l == 0, np.exp(y), np.exp(np.asarray(_map('log1p', l * y)) / s)))
def boxcox1p(x, lmbda): return boxcox(np.asarray(_in(x), 'float64') + 1.0, lmbda)
def cosm1(x): s = np.sin(np.asarray(_in(x), 'float64') * 0.5); return _scalar(-2 * s * s)
def exp2(x): return 2.0 ** x
def exp10(x): return 10.0 ** x
def radian(d, m, s): return math.radians(d + m / 60 + s / 3600)
def sinc(x): return np.sinc(x)
def log_expit(x): return _scalar(-np.logaddexp(0.0, -np.asarray(_in(x), 'float64')))
def softplus(x): return _scalar(np.logaddexp(0.0, np.asarray(_in(x), 'float64')))
def round(x): return np.round(x)
def bdtr(k, n, p): k = np.floor(np.asarray(_in(k), 'float64')); return _map('betainc', n - k, k + 1, 1 - np.asarray(p))
def pdtr(k, m): return _map('gammaincc', np.floor(np.asarray(_in(k), 'float64')) + 1, m)
def chdtr(v, x): return _map('gammainc', np.asarray(_in(v), 'float64') / 2, np.asarray(_in(x), 'float64') / 2)
def chdtrc(v, x): return _map('gammaincc', np.asarray(_in(v), 'float64') / 2, np.asarray(_in(x), 'float64') / 2)
def chdtri(v, p): return _scalar(2 * np.asarray(_map('gammainccinv', np.asarray(_in(v), 'float64') / 2, p)))
def fdtr(a, b, x): x = np.asarray(_in(x), 'float64'); return _map('betainc', np.asarray(a) / 2, np.asarray(b) / 2, a * x / (b + a * x))
def fdtrc(a, b, x): x = np.asarray(_in(x), 'float64'); return _map('betainc', np.asarray(b) / 2, np.asarray(a) / 2, b / (b + a * x))


def spherical_jn(n, z, derivative=False):
    z = np.asarray(_in(z), 'float64')
    if derivative: return _scalar(-np.asarray(spherical_jn(1, z)) if n == 0 else spherical_jn(n - 1, z) - (n + 1) / z * spherical_jn(n, z))
    s = np.where(z == 0, 1.0, z); return _scalar(np.where(z == 0, float(n == 0), np.sqrt(math.pi / (2 * s)) * np.asarray(_map('jv', n + 0.5, s))))
def spherical_yn(n, z, derivative=False):
    z = np.asarray(_in(z), 'float64')
    if derivative: return _scalar(-np.asarray(spherical_yn(1, z)) if n == 0 else spherical_yn(n - 1, z) - (n + 1) / z * spherical_yn(n, z))
    return _scalar(np.sqrt(math.pi / (2 * z)) * np.asarray(_map('yv', n + 0.5, z)))


def sph_harm_y(n, m, theta, phi):
    """Spherical harmonics; theta is the polar angle and phi the azimuth"""
    n, m, t, p = (np.asarray(_in(v), 'float64') for v in (n, m, theta, phi)); a = np.abs(m)
    r = np.asarray(_map('lpmv', a, n, np.cos(t))) * np.exp(0.5 * (np.log((2 * n + 1) / (4 * math.pi)) + np.asarray(gammaln(n - a + 1)) - np.asarray(gammaln(n + a + 1))))
    r = np.where((m < 0) & (a % 2 == 1), -r, r); return _scalar(_Z(np.asarray(r * np.cos(m * p)), np.asarray(r * np.sin(m * p))))


def lambertw(z, k=0, tol=1e-8):
    """The solutions w of w e^w = z, branch k; complex as in SciPy"""
    np_z = np.asarray(_in(z)); z = np_z if np_z.dtype.kind == 'c' else np.asarray(np_z.astype('float64') + 0j); zero = z == 0; zz = np.where(zero, 1.0 + 0j, z)
    L = np.log(zz) + 2j * math.pi * k; w = L - np.log(np.where(L == 0, 1.0 + 0j, L))
    p = np.sqrt(2 * (math.e * zz + 1)); near = np.abs(zz + 1 / math.e) < 0.3
    if k == 0: small = np.abs(zz) < 1; w = np.where(small, zz * (1 - zz * (1 - 1.5 * zz)) / (1 + 0 * zz), w); w = np.where(np.abs(zz + 0.0) > 0.3, np.where(small, np.log(1 + zz + 0j), w), w); w = np.where(near, -1 + p - p * p / 3 + 11 / 72 * p * p * p, w)
    elif k == -1: w = np.where(near & ((zz.imag >= 0)), -1 - p - p * p / 3 - 11 / 72 * p * p * p, w); w = np.where((zz.imag == 0) & (zz.real < 0) & (zz.real > -1 / math.e) & ~near, (lambda a: a - np.log(-a) + 0j)(np.log(np.where(zz.real < 0, -zz.real, 1.0))), w)
    for _ in range(60):
        e = np.exp(w); f = w * e - zz; d = e * (w + 1); d = np.where(d == 0, 1e-300 + 0j, d); s = f / (d - (w + 2) * f / np.where(w == -1, 1e-300 + 0j, 2 * w + 2)); s = np.where(np.isfinite(s), s, 0j); w = w - s
        if bool((np.abs(s) <= 1e-15 * (1 + np.abs(w))).all()): break
    return _scalar(np.where(zero, 0j if k == 0 else complex(-math.inf), w))


def comb(N, k, *, exact=False, repetition=False):
    if repetition: return comb(N + k - 1, k, exact=exact)
    if exact: return math.comb(int(N), int(k)) if 0 <= k <= N else 0
    n, j = np.asarray(_in(N), 'float64'), np.asarray(_in(k), 'float64'); return _scalar(np.where((j <= n) & (n >= 0) & (j >= 0), np.asarray(_map('binom', n, j)), 0.0))
def perm(N, k, exact=False):
    if exact: return math.perm(int(N), int(k)) if 0 <= k <= N else 0
    n, j = np.asarray(_in(N), 'float64'), np.asarray(_in(k), 'float64'); return _scalar(np.where((j <= n) & (n >= 0) & (j >= 0), np.asarray(poch(n - j + 1, j)), 0.0))
def factorial(n, exact=False):
    if exact: return math.factorial(n) if isinstance(n, int) else np.array([math.factorial(int(v)) for v in np.asarray(_in(n)).reshape(-1).tolist()]).reshape(np.asarray(n).shape)
    n = np.asarray(_in(n), 'float64'); return _scalar(np.where(n < 0, 0.0, np.asarray(gamma(np.where(n < 0, 0.0, n) + 1))))
def factorial2(n, exact=True): return math.prod(range(int(n), 0, -2)) if exact else float(math.prod(range(int(n), 0, -2)))
def stirling2(n, k): return sum((-1) ** j * math.comb(k, j) * (k - j) ** n for j in range(k + 1)) // math.factorial(k)
def bernoulli(n):
    from fractions import Fraction
    b = [Fraction(1)]
    for m in range(1, n + 1): b.append(-sum(math.comb(m + 1, j) * b[j] for j in range(m)) / (m + 1))
    return np.array([float(v) for v in b])


def logsumexp(a, axis=None, b=None, keepdims=False, return_sign=False):
    a = np.asarray(_in(a), 'float64') if np.asarray(_in(a)).dtype != 'float32' else np.asarray(_in(a)); ax = tuple(range(a.ndim)) if axis is None else axis
    m = np.asarray(np.max(a, axis=ax, keepdims=True)); m = np.where(np.isfinite(m), m, 0.0); e = np.exp(a - m); e = e if b is None else e * np.asarray(_in(b)); s = np.asarray(np.sum(e, axis=ax, keepdims=True)); r = np.log(np.abs(s) if return_sign else s) + m; sg = np.sign(s)
    if not keepdims: drop = {k % a.ndim for k in (ax if isinstance(ax, tuple) else (ax,))} if a.ndim else set(); sh = tuple(n for k, n in enumerate(a.shape) if k not in drop); r, sg = r.reshape(sh), sg.reshape(sh)
    return (_scalar(r), _scalar(sg)) if return_sign else _scalar(r)
def softmax(x, axis=None): x = np.asarray(_in(x)); x = x if x.dtype.kind == 'f' else x.astype('float64'); return np.exp(x - np.asarray(logsumexp(x, axis=axis, keepdims=True)))
def log_softmax(x, axis=None): x = np.asarray(_in(x)); x = x if x.dtype.kind == 'f' else x.astype('float64'); return x - np.asarray(logsumexp(x, axis=axis, keepdims=True))


def _golub(a, b, mu0):
    """Nodes and weights of Gaussian quadrature from the recurrence coefficients"""
    n = len(a); J = np.zeros((n, n)); i = np.arange(n); J[i, i] = np.array(a)
    if n > 1: s = np.sqrt(np.array(b[1:])); J[i[:-1], i[1:]] = s; J[i[1:], i[:-1]] = s
    x, v = np.linalg.eigh(J); return x, mu0 * v[0] ** 2
def roots_legendre(n, mu=False): x, w = _golub([0.0] * n, [k * k / (4 * k * k - 1) if k else 0.0 for k in range(n)], 2.0); x = 0.5 * (x - x[::-1]); w = 0.5 * (w + w[::-1]); return (x, w, 2.0) if mu else (x, w)
def roots_hermite(n, mu=False): x, w = _golub([0.0] * n, [k / 2 for k in range(n)], math.sqrt(math.pi)); x = 0.5 * (x - x[::-1]); w = 0.5 * (w + w[::-1]); return (x, w, math.sqrt(math.pi)) if mu else (x, w)
def roots_laguerre(n, mu=False): x, w = _golub([2.0 * k + 1 for k in range(n)], [float(k * k) for k in range(n)], 1.0); return (x, w, 1.0) if mu else (x, w)
def roots_chebyt(n, mu=False): x = np.cos(math.pi * (2 * np.arange(n)[::-1] + 1) / (2 * n)); w = np.full(n, math.pi / n); return (x, w, math.pi) if mu else (x, w)
p_roots, h_roots, l_roots = roots_legendre, roots_hermite, roots_laguerre


_own = _public(globals()) + ['psi', 'loggamma', 'jn', 'p_roots', 'h_roots', 'l_roots']
from vectorphile.scipy import _special_more as _more  # noqa: E402  (it is built on the names above)
from vectorphile.scipy._base import tensors as _tensors  # noqa: E402

for _n in _more.__all__: globals()[_n] = _tensors(getattr(_more, _n)) if type(getattr(_more, _n)).__name__ == 'function' else getattr(_more, _n)
__all__ = [*dict.fromkeys(_own + _more.__all__)]
