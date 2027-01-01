"""The rest of scipy.special: what is built from the native functions of vp_special.h and from each other."""
import math

import vectorphile.numpy as np
from vectorphile._core.complex import ComplexNDArray as _Z
from vectorphile.scipy import special as _s
from vectorphile.scipy._base import _in, scalar as _scalar

_map = _s._map


def _f(x): return np.asarray(_in(x), 'float64')
def _whole(x): return np.floor(_f(x))


def _simple(names, args, doc):
    args = args.split()
    for name in names.split():
        exec(f'def {name}({", ".join(args)}, out=None): return _map({name!r}, {", ".join(args)})', globals()); globals()[name].__doc__ = doc


_simple('agm elliprc', 'a b', 'Arithmetic-geometric mean; Carlson\'s degenerate integral RC')
_simple('elliprd elliprf elliprg', 'x y z', "Carlson's symmetric elliptic integrals")
_simple('elliprj', 'x y z p', "Carlson's symmetric elliptic integral of the third kind")
_simple('ellipkinc ellipeinc', 'phi m', 'Incomplete elliptic integrals of the first and second kind')
_simple('spence kolmogi', 'z', "Spence's function (the dilogarithm of 1 - z); the inverse of kolmogorov")
_simple('struve modstruve hyp0f1', 'v x', 'Struve functions H and L; the confluent limit function 0F1')
_simple('hyperu', 'a b x', "Tricomi's confluent hypergeometric function U")
_simple('voigt_profile', 'x sigma gamma', 'A normal distribution convolved with a Cauchy distribution')
_simple('chndtr chndtrix chndtridf chndtrinc', 'a b c', 'Noncentral chi-square distribution and its inverses, arguments as in scipy.special')
_simple('nctdtr nctdtridf nctdtrinc nctdtrit', 'a b c', "Noncentral t distribution and its inverses, arguments as in scipy.special")
_simple('ncfdtr ncfdtri ncfdtridfd ncfdtridfn ncfdtrinc', 'a b c d', 'Noncentral F distribution and its inverses, arguments as in scipy.special')
_simple('chdtriv stdtridf pdtrik', 'a b', 'The parameter of a distribution that gives a probability')
_simple('gdtrib btdtria btdtrib fdtridfd bdtrik bdtrin nbdtrik nbdtrin', 'a b c', 'The parameter of a distribution that gives a probability')
_simple('smirnov smirnovi', 'n d', "One-sided Kolmogorov-Smirnov distribution and its inverse")
_simple('powm1 tklmbda', 'x y', "x**y - 1 without loss; the distribution of Tukey's lambda")
_simple('besselpoly', 'a lmb nu', 'The integral of x^lmb J_nu(2 a x) from 0 to 1')
_simple('eval_jacobi', 'n alpha beta x', 'Jacobi polynomials')


def sici(x): "Sine and cosine integrals"; return _map('sici0', x), _map('sici1', x)
def shichi(x): "Hyperbolic sine and cosine integrals"; return _map('shichi0', x), _map('shichi1', x)


# -- distributions ------------------------------------------------------------------------------------------------------------------------
def bdtrc(k, n, p): "Binomial distribution, upper tail"; k = _whole(k); return _scalar(np.where(k < 0, 1.0, np.asarray(_map('betainc', np.maximum(k, 0) + 1, np.maximum(_whole(n) - k, 0), p))))
def bdtri(k, n, y): "The p for which bdtr(k, n, p) = y"; k = _whole(k); return _scalar(1 - np.asarray(_map('betaincinv', n - k, k + 1, y)))
def pdtrc(k, m): "Poisson distribution, upper tail"; return _map('gammainc', _whole(k) + 1, m)
def pdtri(k, y): "The m for which pdtr(k, m) = y"; return _map('gammainccinv', _whole(k) + 1, y)
def nbdtr(k, n, p): "Negative binomial distribution"; return _map('betainc', n, _whole(k) + 1, p)
def nbdtrc(k, n, p): "Negative binomial distribution, upper tail"; return _map('betaincc', n, _whole(k) + 1, p)
def nbdtri(k, n, y): "The p for which nbdtr(k, n, p) = y"; return _map('betaincinv', n, _whole(k) + 1, y)
def fdtri(dfn, dfd, p): "The x for which fdtr(dfn, dfd, x) = p"; a, b = _f(dfn) / 2, _f(dfd) / 2; w = np.asarray(_map('betaincinv', b, a, 1 - _f(p))); return _scalar((b - b * w) / (a * w))
def gdtr(a, b, x): "Gamma distribution"; return _map('gammainc', b, _f(a) * _f(x))
def gdtrc(a, b, x): "Gamma distribution, upper tail"; return _map('gammaincc', b, _f(a) * _f(x))
def gdtrix(a, b, p): "The x for which gdtr(a, b, x) = p"; return _scalar(np.asarray(_map('gammaincinv', b, p)) / _f(a))
def gdtria(p, b, x): "The a for which gdtr(a, b, x) = p"; return _scalar(np.asarray(_map('gammaincinv', b, p)) / _f(x))
def nrdtrimn(p, std, x): "The mean of a normal distribution with this probability below x"; return _scalar(_f(x) - _f(std) * np.asarray(_map('ndtri', p)))
def nrdtrisd(mn, p, x): "The standard deviation of a normal distribution with this probability below x"; return _scalar((_f(x) - _f(mn)) / np.asarray(_map('ndtri', p)))


# -- error functions of a complex number ----------------------------------------------------------------------------------------------------
def _is_z(z): return type(z) is complex or type(z) is _Z or getattr(getattr(z, 'dtype', None), 'kind', '') == 'c'


def wofz(z):
    """The Faddeeva function exp(-z^2) erfc(-iz)"""
    z = np.asarray(_in(z)); z = z if z.dtype.kind == 'c' else z + 0j
    return _scalar(np.asarray(_map('wofz0', z.real, z.imag)) + 1j * np.asarray(_map('wofz1', z.real, z.imag)))


def _z_erf(z):
    z = np.asarray(z); small = np.abs(z) < 1.5; q = np.where(small, z, 0j); t, s = q, q
    for k in range(1, 45): t = t * (-q * q) / k; s = s + t / (2 * k + 1)
    sg = np.where(z.real < 0, -1.0, 1.0); big = np.where(small, 2 + 0j, z * sg)
    return _scalar(np.where(small, s * (2 / math.sqrt(math.pi)), sg * (1 - np.exp(-big * big) * np.asarray(wofz(1j * big)))))


def _either(real, of_complex, doc):
    def f(z, out=None):
        w = _in(z); return of_complex(np.asarray(w)) if _is_z(w) else real(z)
    f.__name__ = f.__qualname__ = real.__name__; f.__doc__ = doc; return f


def _r_erfi(z): return _map('erfi', z)
_r_erfi.__name__ = 'erfi'
erf = _either(_s.erf, _z_erf, 'The error function, of real or complex numbers')
erfc = _either(_s.erfc, lambda z: _scalar(np.where(z.real > 0, np.exp(-z * z) * np.asarray(wofz(1j * z)), 1 - np.asarray(_z_erf(z)))), '1 - erf(z)')
erfcx = _either(_s.erfcx, lambda z: wofz(1j * z), 'exp(z^2) erfc(z)')
erfi = _either(_r_erfi, lambda z: _scalar(-1j * np.asarray(_z_erf(1j * z))), '-i erf(iz)')
dawsn = _either(_s.dawsn, lambda z: _scalar(np.asarray(erfi(z)) * np.exp(-z * z) * (math.sqrt(math.pi) / 2)), "Dawson's integral")


def fresnel(z):
    """Fresnel's integrals S and C"""
    w = _in(z)
    if not _is_z(w): return _map('fresnel0', z), _map('fresnel1', z)
    w = np.asarray(w); h = math.sqrt(math.pi) / 2; a, b = np.asarray(_z_erf(h * (1 + 1j) * w)), np.asarray(_z_erf(h * (1 - 1j) * w))
    return _scalar((1 + 1j) / 4 * (a - 1j * b)), _scalar((1 - 1j) / 4 * (a + 1j * b))


def modfresnelp(x):
    """Modified Fresnel integrals F+ and K+"""
    x = _f(x); w = np.asarray(wofz(x * complex(math.sqrt(.5), math.sqrt(.5)))); k = w / 2                       # erfc(x e^{-i pi/4}) e^{-ix^2} = w(x e^{i pi/4})
    e = np.exp(1j * (x * x)); return _scalar(e * k * math.sqrt(math.pi) * complex(math.sqrt(.5), math.sqrt(.5))), _scalar(k)


def modfresnelm(x):
    """Modified Fresnel integrals F- and K-"""
    a, b = modfresnelp(x); return _scalar(np.conj(np.asarray(a))), _scalar(np.conj(np.asarray(b)))


# -- Bessel functions ------------------------------------------------------------------------------------------------------------------------
def kn(n, x): "Modified Bessel function of the second kind, whole order"; return _map('kv', n, x)
def yn(n, x): "Bessel function of the second kind, whole order"; return _map('yv', n, x)
def jve(v, z): "jv(v, z) exp(-|Im z|)"; return _map('jv', v, z)
def yve(v, z): "yv(v, z) exp(-|Im z|)"; return _map('yv', v, z)
def k0e(x): "k0(x) exp(x)"; return _map('kve', 0.0, x)
def k1e(x): "k1(x) exp(x)"; return _map('kve', 1.0, x)
def hankel1(v, z): "Hankel function of the first kind"; return _scalar(np.asarray(_map('jv', v, z)) + 1j * np.asarray(_map('yv', v, z)))
def hankel2(v, z): "Hankel function of the second kind"; return _scalar(np.asarray(_map('jv', v, z)) - 1j * np.asarray(_map('yv', v, z)))
def hankel1e(v, z): "hankel1(v, z) exp(-iz)"; return _scalar(np.asarray(hankel1(v, z)) * np.exp(-1j * _f(z)))
def hankel2e(v, z): "hankel2(v, z) exp(iz)"; return _scalar(np.asarray(hankel2(v, z)) * np.exp(1j * _f(z)))


def _derivative(f, v, z, n, phase):
    if n != int(n) or n < 0: raise ValueError('n must be a non-negative integer')
    n = int(n)
    if n == 0: return f(v, z)
    v = _f(v); s, p = np.asarray(f(v - n, z)), 1.0
    for i in range(1, n + 1): p = phase * p * (n - i + 1) / i; s = s + p * np.asarray(f(v - n + i * 2, z))
    return _scalar(s / 2.0 ** n)


def jvp(v, z, n=1): "The n-th derivative of jv"; return _derivative(_s.jv, v, z, n, -1)
def yvp(v, z, n=1): "The n-th derivative of yv"; return _derivative(_s.yv, v, z, n, -1)
def ivp(v, z, n=1): "The n-th derivative of iv"; return _derivative(_s.iv, v, z, n, 1)
def kvp(v, z, n=1): "The n-th derivative of kv"; return _scalar((-1) ** n * np.asarray(_derivative(_s.kv, v, z, n, 1)))
def h1vp(v, z, n=1): "The n-th derivative of hankel1"; return _derivative(hankel1, v, z, n, -1)
def h2vp(v, z, n=1): "The n-th derivative of hankel2"; return _derivative(hankel2, v, z, n, -1)


def spherical_in(n, z, derivative=False):
    """Modified spherical Bessel function of the first kind"""
    z = _f(z)
    if derivative: return spherical_in(1, z) if n == 0 else _scalar(np.where(z == 0, 1 / 3 if n == 1 else 0.0, np.asarray(spherical_in(n - 1, z)) - (n + 1) / np.where(z == 0, 1.0, z) * np.asarray(spherical_in(n, z))))
    s = np.where(z == 0, 1.0, np.abs(z)); return _scalar(np.where(z == 0, float(n == 0), np.where((z < 0) & (n % 2 == 1), -1.0, 1.0) * np.sqrt(math.pi / (2 * s)) * np.asarray(_map('iv', n + 0.5, s))))


def spherical_kn(n, z, derivative=False):
    """Modified spherical Bessel function of the second kind"""
    z = _f(z)
    if derivative: return _scalar(-np.asarray(spherical_kn(1, z)) if n == 0 else -np.asarray(spherical_kn(n - 1, z)) - (n + 1) / z * np.asarray(spherical_kn(n, z)))
    return _scalar(np.sqrt(math.pi / (2 * z)) * np.asarray(_map('kv', n + 0.5, z)))


def riccati_jn(n, x): "x j_k(x) and its derivative for k = 0 ... n"; j, d = ([float(g(k, x, derivative=e)) for k in range(int(n) + 1)] for g, e in ((_s.spherical_jn, False), (_s.spherical_jn, True))); j, d = np.array(j), np.array(d); return x * j, j + x * d
def riccati_yn(n, x): "x y_k(x) and its derivative for k = 0 ... n"; j, d = ([float(g(k, x, derivative=e)) for k in range(int(n) + 1)] for g, e in ((_s.spherical_yn, False), (_s.spherical_yn, True))); j, d = np.array(j), np.array(d); return x * j, j + x * d


def lmbda(v, x):
    """Jahnke-Emden Lambda functions of the orders v0, v0 + 1, ..., v and their derivatives"""
    if v < 0: raise ValueError('argument must be > 0.')
    n = int(v); o = v - n + np.arange(n + 2.0); a = np.asarray(_map('hyp0f1', o + 1, -x * x / 4)); return a[:-1], -x / (2 * (o[:-1] + 1)) * a[1:]


for _k, _n in enumerate('ber bei ker kei berp beip kerp keip'.split()):
    exec(f'def {_n}(x): return _map("kelvin", {_k}.0, x)', globals()); globals()[_n].__doc__ = 'Kelvin function' + (', derivative' if _k > 3 else '')


def kelvin(x):
    """The Kelvin functions as complex numbers: Be, Ke, Be', Ke'"""
    v = [np.asarray(_map('kelvin', float(k), x)) for k in range(8)]; return tuple(_scalar(v[k] + 1j * v[k + 1]) for k in (0, 2, 4, 6))


def _zeros(f, nt, start=0.0, step=0.25):
    """The first nt sign changes of f to the right of start: a grid, bisection, then the secant rule"""
    if nt != int(nt) or nt < 1: raise ValueError('nt must be a positive integer')
    found, lo = [], start + 1e-9 if start == 0 else start
    while len(found) < nt:
        x = lo + step * np.arange(4 * nt + 41); y = np.asarray(f(x)); i = np.nonzero((y[:-1] < 0) != (y[1:] < 0))[0]
        if len(i):
            a, b, fa = x[i], x[i + 1], y[i]
            for _ in range(52): m = 0.5 * (a + b); fm = np.asarray(f(m)); left = (fm < 0) == (fa < 0); a, b = np.where(left, m, a), np.where(left, b, m)
            found += [v for v in (0.5 * (a + b)).tolist() if not found or v > found[-1] + step / 100]
        lo = float(x[-1])
    return np.array(found[:int(nt)])


def _order(n):
    if n != int(n): raise ValueError('Arguments must be integers.')
    return float(abs(int(n)))
def jn_zeros(n, nt): "Zeros of Jn"; n = _order(n); return _zeros(lambda x: _map('jv', n, x), nt, max(n, 0.5))
def yn_zeros(n, nt): "Zeros of Yn"; n = _order(n); return _zeros(lambda x: _map('yv', n, x), nt, max(n, 0.5))
def jnp_zeros(n, nt):
    """Zeros of Jn'; for n = 0 the one at 0 is left out"""
    n = _order(n); return _zeros(lambda x: jvp(n, x), nt, max(n, 0.5))
def ynp_zeros(n, nt): "Zeros of Yn'"; n = _order(n); return _zeros(lambda x: yvp(n, x), nt, max(n, 0.5))
def jnyn_zeros(n, nt): "Zeros of Jn, Jn', Yn and Yn'"; return jn_zeros(n, nt), jnp_zeros(n, nt), yn_zeros(n, nt), ynp_zeros(n, nt)


def jnjnp_zeros(nt):
    """The first nt zeros of all Jn and Jn' in order: the zeros, their order n, their number m, and 0 for Jn or 1 for Jn'"""
    if nt != int(nt) or nt > 1200: raise ValueError('Number must be integer <= 1200.')
    top, rows = 2.0 + 1.3 * math.sqrt(nt) * 1.6, []
    while True:
        rows = []
        for n in range(int(top) + 1):
            for t, g in ((0, jn_zeros), (1, jnp_zeros)):
                z = [v for v in g(n, max(1, int(top / 3) + 1)).tolist() if v <= top]
                if n == 0 and t == 1: rows.append((0.0, 0, 0, 1)); rows += [(v, 0, m, 1) for m, v in enumerate(z, 1)]
                else: rows += [(v, n, m, t) for m, v in enumerate(z, 1)]
        if len(rows) >= nt: break
        top *= 1.3
    rows.sort(key=lambda r: (round(r[0], 9), r[3])); rows = rows[:int(nt)]
    return np.array([r[0] for r in rows]), np.array([r[1] for r in rows]), np.array([r[2] for r in rows]), np.array([r[3] for r in rows])


def _y_zeros(nt, complex, f, g):
    if complex: raise NotImplementedError('the complex zeros of Y are not available')
    z = _zeros(f, nt, 0.5); return z + 0j, np.asarray(g(z)) + 0j
def y0_zeros(nt, complex=False): "Zeros of Y0 and Y0' there"; return _y_zeros(nt, complex, _s.y0, lambda z: -np.asarray(_s.y1(z)))
def y1_zeros(nt, complex=False): "Zeros of Y1 and Y1' there"; return _y_zeros(nt, complex, _s.y1, _s.y0)
def y1p_zeros(nt, complex=False): "Zeros of Y1' and Y1 there"; return _y_zeros(nt, complex, lambda x: yvp(1, x), _s.y1)


for _n in 'ber bei ker kei berp beip kerp keip'.split():
    exec(f'def {_n}_zeros(nt): return _zeros({_n}, nt, 0.3)', globals()); globals()[_n + '_zeros'].__doc__ = f'Zeros of {_n}'
def kelvin_zeros(nt): "Zeros of the eight Kelvin functions"; return tuple(globals()[n + '_zeros'](nt) for n in 'ber bei ker kei berp beip kerp keip'.split())


def _airy_zeros(nt, k):
    g = lambda j: lambda x: np.asarray(_map(f'airy{j}', -x)); a, b = _zeros(g(k), nt, 0.2, 0.05 if nt < 200 else 0.02), _zeros(g(k + 1), nt, 0.2, 0.05 if nt < 200 else 0.02); return -a, -b, g(k)(b), g(k + 1)(a)
def ai_zeros(nt): "Zeros of Ai and Ai', Ai at the zeros of Ai', Ai' at the zeros of Ai"; return _airy_zeros(nt, 0)
def bi_zeros(nt): "Zeros of Bi and Bi', Bi at the zeros of Bi', Bi' at the zeros of Bi"; return _airy_zeros(nt, 2)


def airye(z):
    """Airy functions scaled: Ai and Ai' by exp(2/3 z^1.5), Bi and Bi' by exp(-2/3 z^1.5)"""
    z = _f(z); p = np.maximum(z, 0.0); t = 2 / 3 * p * np.sqrt(p); a, ap, b, bp = (np.asarray(v) for v in _s.airy(z)); big = z > 1; s = np.where(big, t, 1.0); r = np.sqrt(np.where(big, z, 1.0))
    k1, k2 = np.asarray(_map('kve', 1 / 3, s)), np.asarray(_map('kve', 2 / 3, s)); i = [np.asarray(_map('ive', v, s)) for v in (1 / 3, 2 / 3)]; q = np.exp(-2 * s) * 2 / math.pi * math.sin(math.pi / 3)
    n1, n2 = i[0] + q * k1 / 1.0 * np.exp(0 * s), i[1] + q * k2 * np.exp(0 * s); e = np.exp(np.where(big, 0.0, t)); bad = z < 0
    return (_scalar(np.where(bad, np.nan, np.where(big, r / (math.pi * math.sqrt(3)) * k1, a * e))), _scalar(np.where(bad, np.nan, np.where(big, -r * r / (math.pi * math.sqrt(3)) * k2, ap * e))),
            _scalar(np.where(big, r / math.sqrt(3) * (i[0] + n1), b / e)), _scalar(np.where(big, r * r / math.sqrt(3) * (i[1] + n2), bp / e)))


# -- polynomials -----------------------------------------------------------------------------------------------------------------------------
def eval_chebyc(n, x): "Chebyshev polynomials C on [-2, 2]"; return _scalar(2 * np.asarray(_map('eval_chebyt', n, _f(x) / 2)))
def eval_chebys(n, x): "Chebyshev polynomials S on [-2, 2]"; return _map('eval_chebyu', n, _f(x) / 2)
def eval_sh_legendre(n, x): "Legendre polynomials on [0, 1]"; return _map('eval_legendre', n, 2 * _f(x) - 1)
def eval_sh_chebyt(n, x): "Chebyshev polynomials T on [0, 1]"; return _map('eval_chebyt', n, 2 * _f(x) - 1)
def eval_sh_chebyu(n, x): "Chebyshev polynomials U on [0, 1]"; return _map('eval_chebyu', n, 2 * _f(x) - 1)
def eval_sh_jacobi(n, p, q, x): "Jacobi polynomials on [0, 1]"; n, p, q = _f(n), _f(p), _f(q); return _scalar(np.asarray(_map('eval_jacobi', n, p - q, q - 1, 2 * _f(x) - 1)) / np.asarray(_map('binom', 2 * n + p - 1, n)))
def assoc_laguerre(x, n, k=0.0): "Generalized Laguerre polynomials"; return _map('eval_genlaguerre', n, k, x)


def _count(n):
    if n != int(n) or n < 1: raise ValueError('n must be a positive integer.')
    return int(n)
def _rule(x, w, m, mu): return (x, w, m) if mu else (x, w)


def _recurrence(n, a, b, total, mu, mirror=False):
    n = _count(n); x, w = _s._golub([a(k) for k in range(n)], [b(k) if k else 0.0 for k in range(n)], total)
    if mirror: x, w = (x - x[::-1]) / 2, (w + w[::-1]) / 2
    return _rule(x, w * (total / w.sum()), total, mu)


def roots_jacobi(n, alpha, beta, mu=False):
    """Points and weights for the weight (1 - x)^alpha (1 + x)^beta"""
    a, b, s = float(alpha), float(beta), float(alpha) + float(beta)
    if a <= -1 or b <= -1: raise ValueError('alpha and beta must be greater than -1.')
    total = math.exp((s + 1) * math.log(2) + float(_s.betaln(a + 1, b + 1)))
    return _recurrence(n, lambda k: (b - a) / (s + 2) if k == 0 else (b * b - a * a) / ((2 * k + s) * (2 * k + s + 2)),
                       lambda k: 4 * (1 + a) * (1 + b) / ((2 + s) ** 2 * (3 + s)) if k == 1 else 4 * k * (k + a) * (k + b) * (k + s) / ((2 * k + s) ** 2 * (2 * k + s + 1) * (2 * k + s - 1)), total, mu, a == b)


def roots_gegenbauer(n, alpha, mu=False):
    """Points and weights for the weight (1 - x^2)^(alpha - 1/2)"""
    if alpha < -0.5: raise ValueError('alpha must be greater than -0.5.')
    return roots_chebyt(n, mu) if alpha == 0 else roots_jacobi(n, alpha - 0.5, alpha - 0.5, mu)


def roots_genlaguerre(n, alpha, mu=False):
    """Points and weights for the weight x^alpha exp(-x)"""
    if alpha < -1: raise ValueError('alpha must be greater than -1.')
    return _recurrence(n, lambda k: 2.0 * k + alpha + 1, lambda k: k * (k + alpha), math.gamma(alpha + 1), mu)


def roots_hermitenorm(n, mu=False): "Points and weights for the weight exp(-x^2 / 2)"; return _recurrence(n, lambda k: 0.0, float, math.sqrt(2 * math.pi), mu, True)
def roots_chebyt(n, mu=False): "Points and weights for the weight 1 / sqrt(1 - x^2)"; n = _count(n); return _rule(np.sin(math.pi * np.arange(-n + 1.0, n, 2) / (2 * n)), np.full(n, math.pi / n), math.pi, mu)
def roots_chebyu(n, mu=False): "Points and weights for the weight sqrt(1 - x^2)"; n = _count(n); t = np.arange(float(n), 0, -1) * math.pi / (n + 1); return _rule(np.cos(t), math.pi * np.sin(t) ** 2 / (n + 1), math.pi / 2, mu)
def roots_chebyc(n, mu=False): "Points and weights for the weight 1 / sqrt(1 - (x/2)^2)"; x, w = roots_chebyt(n); return _rule(2 * x, 2 * w, 2 * math.pi, mu)
def roots_chebys(n, mu=False): "Points and weights for the weight sqrt(1 - (x/2)^2)"; x, w = roots_chebyu(n); return _rule(2 * x, 2 * w, math.pi, mu)
def roots_sh_legendre(n, mu=False): "Points and weights for the weight 1 on [0, 1]"; x, w = _s.roots_legendre(_count(n)); return _rule((x + 1) / 2, w / 2, 1.0, mu)
def roots_sh_chebyt(n, mu=False): "Points and weights for the weight 1 / sqrt(x - x^2)"; x, w, m = roots_chebyt(n, True); return _rule((x + 1) / 2, w, m, mu)
def roots_sh_chebyu(n, mu=False): "Points and weights for the weight sqrt(x - x^2)"; x, w, m = roots_sh_jacobi(n, 2, 1.5, True); return _rule(x, w, m, mu)


def roots_sh_jacobi(n, p1, q1, mu=False):
    """Points and weights for the weight (1 - x)^(p1 - q1) x^(q1 - 1)"""
    if p1 - q1 <= -1 or q1 <= 0: raise ValueError('(p - q) must be greater than -1, and q must be greater than 0.')
    x, w, m = roots_jacobi(n, p1 - q1, q1 - 1, True); s = 2.0 ** p1; return _rule((x + 1) / 2, w / s, m / s, mu)


t_roots, u_roots, c_roots, s_roots, j_roots, la_roots, he_roots, cg_roots = roots_chebyt, roots_chebyu, roots_chebyc, roots_chebys, roots_jacobi, roots_genlaguerre, roots_hermitenorm, roots_gegenbauer
ps_roots, ts_roots, us_roots, js_roots = roots_sh_legendre, roots_sh_chebyt, roots_sh_chebyu, roots_sh_jacobi


class orthopoly1d(np.poly1d):
    """A member of a family of orthogonal polynomials: a poly1d that knows its weights and evaluates itself by recurrence"""

    def __init__(self, roots, weights, hn, kn, wfunc, limits, monic, value):
        c = np.poly(roots) if len(roots) else np.array([1.0]); norm = math.sqrt(hn)
        if monic: norm, value, kn = norm / abs(kn), (lambda f, k: lambda x: f(x) / k)(value, kn), 1.0
        np.poly1d.__init__(self, c * float(kn)); r, w = list(roots), list(weights)
        self.__dict__.update(weights=np.array([[a, b, b / float(wfunc(a))] for a, b in zip(r, w)]) if r else np.zeros((0, 3)), weight_func=wfunc, limits=limits, normcoef=norm, _value=value)

    def __call__(self, v): return np.poly1d.__call__(self, v) if isinstance(v, np.poly1d) else self._value(v)


def _member(n, rule, hn, kn, wfunc, limits, monic, value, norm0=0):
    if n < 0: raise ValueError('n must be nonnegative.')
    if n == 0 and norm0: hn = norm0                                   # SciPy's norms of degree 0
    x, w = rule(n) if n else ([], []); return orthopoly1d(np.asarray(x).tolist() if n else [], np.asarray(w).tolist() if n else [], hn, kn, wfunc, limits, monic, value)


_G = math.gamma
def legendre(n, monic=False): "Legendre polynomial"; return _member(n, _s.roots_legendre, 2 / (2 * n + 1), math.comb(2 * n, n) / 2.0 ** n, lambda x: 1.0, (-1, 1), monic, lambda x: _map('eval_legendre', n, x))
def sh_legendre(n, monic=False): "Legendre polynomial on [0, 1]"; return _member(n, roots_sh_legendre, 1 / (2 * n + 1), float(math.comb(2 * n, n)), lambda x: 0.0 * x + 1.0, (0, 1), monic, lambda x: eval_sh_legendre(n, x))


def jacobi(n, alpha, beta, monic=False):
    """Jacobi polynomial"""
    a, b = alpha, beta; s = a + b + 1; hn = 2 ** s / (2 * n + s) * _G(n + a + 1) / _G(n + 1) * _G(n + b + 1) / (_G(n + s) if n + s else math.inf) if n else 2 ** s * _G(a + 1) * _G(b + 1) / _G(s + 1)
    return _member(n, lambda m: roots_jacobi(m, a, b), hn, float(_s.poch(n + s, n)) / 2 ** n / math.factorial(n) if n else 1.0, lambda x: (1 - x) ** a * (1 + x) ** b, (-1, 1), monic, lambda x: _map('eval_jacobi', n, a, b, x), 1.0)


def sh_jacobi(n, p, q, monic=False):
    """Jacobi polynomial on [0, 1], leading coefficient 1"""
    hn = math.factorial(n) * _G(n + q) * _G(n + p) * _G(n + p - q + 1) / ((2 * n + p) * _G(2 * n + p) ** 2) if n + p > 0 else math.pi
    return _member(n, lambda m: roots_sh_jacobi(m, p, q), hn, 1.0, lambda x: (1 - x) ** (p - q) * x ** (q - 1.0), (0, 1), monic, lambda x: eval_sh_jacobi(n, p, q, x), 1.0)


def genlaguerre(n, alpha, monic=False): "Generalized Laguerre polynomial"; return _member(n, lambda m: roots_genlaguerre(m, alpha), _G(n + alpha + 1) / _G(n + 1), (-1) ** n / _G(n + 1), lambda x: math.exp(-x) * x ** alpha, (0, math.inf), monic, lambda x: _map('eval_genlaguerre', n, alpha, x))
def laguerre(n, monic=False): "Laguerre polynomial"; return _member(n, _s.roots_laguerre, 1.0, (-1) ** n / _G(n + 1), lambda x: math.exp(-x), (0, math.inf), monic, lambda x: _s.eval_laguerre(n, x))
def hermite(n, monic=False): "Hermite polynomial H"; return _member(n, _s.roots_hermite, 2 ** n * _G(n + 1) * math.sqrt(math.pi), 2.0 ** n, lambda x: math.exp(-x * x), (-math.inf, math.inf), monic, lambda x: _map('eval_hermite', n, x))
def hermitenorm(n, monic=False): "Hermite polynomial He"; return _member(n, roots_hermitenorm, math.sqrt(2 * math.pi) * _G(n + 1), 1.0, lambda x: math.exp(-x * x / 2), (-math.inf, math.inf), monic, lambda x: _s.eval_hermitenorm(n, x))
def chebyt(n, monic=False): "Chebyshev polynomial T"; return _member(n, roots_chebyt, math.pi / 2 if n else math.pi, 2.0 ** (n - 1) if n else 1.0, lambda x: 1 / math.sqrt(1 - x * x), (-1, 1), monic, lambda x: _map('eval_chebyt', n, x))
def chebyu(n, monic=False): "Chebyshev polynomial U"; return _member(n, roots_chebyu, math.pi / 2, 2.0 ** n, lambda x: math.sqrt(1 - x * x), (-1, 1), monic, lambda x: _map('eval_chebyu', n, x), 1.0)
def chebyc(n, monic=False): "Chebyshev polynomial C on [-2, 2]"; return _member(n, roots_chebyc, 4 * math.pi * (2 if n == 0 else 1), 1.0 if n or monic else 2.0, lambda x: 1 / math.sqrt(1 - x * x / 4), (-2, 2), monic, lambda x: eval_chebyc(n, x) / (1 if n or not monic else 2), 8 * math.pi * (1 if monic else 4))
def chebys(n, monic=False): "Chebyshev polynomial S on [-2, 2]"; return _member(n, roots_chebys, math.pi, 1.0, lambda x: math.sqrt(1 - x * x / 4), (-2, 2), monic, lambda x: eval_chebys(n, x))
def sh_chebyt(n, monic=False): "Chebyshev polynomial T on [0, 1]"; return _member(n, roots_sh_chebyt, math.pi / 2 if n else math.pi, 4.0 ** n / 2 if n else 1.0, lambda x: 1 / math.sqrt(x - x * x), (0, 1), monic, lambda x: eval_sh_chebyt(n, x), 1.0)
def sh_chebyu(n, monic=False): "Chebyshev polynomial U on [0, 1]"; return _member(n, roots_sh_chebyu, math.pi / 8, 4.0 ** n, lambda x: math.sqrt(x - x * x), (0, 1), monic, lambda x: eval_sh_chebyu(n, x), 1.0)


def gegenbauer(n, alpha, monic=False):
    """Gegenbauer polynomial"""
    a = alpha; hn = math.pi * 2 ** (1 - 2 * a) * _G(n + 2 * a) / (math.factorial(n) * (n + a) * _G(a) ** 2)
    return _member(n, lambda m: roots_gegenbauer(m, a), hn, 2.0 ** n * float(_s.poch(a, n)) / math.factorial(n), lambda x: (1 - x * x) ** (a - 0.5), (-1, 1), monic, lambda x: _map('eval_gegenbauer', float(n), a, x), 1.0)


def lqn(n, z):
    """Legendre functions of the second kind Q_0(z) ... Q_n(z) and their derivatives"""
    if n != int(n) or n < 0: raise ValueError('n must be a non-negative integer.')
    n = int(n); z = float(z)
    if abs(z) == 1: return np.full(n + 1, math.inf if z > 0 else math.nan) if z > 0 else np.array([(-1) ** (k + 1) * math.inf for k in range(n + 1)]), np.full(n + 1, math.inf)
    q0 = 0.5 * math.log(abs((1 + z) / (1 - z)))
    if abs(z) < 1.02:
        q = [q0, z * q0 - 1]
        for k in range(2, n + 1): q.append(((2 * k - 1) * z * q[-1] - (k - 1) * q[-2]) / k)
    else:                                                             # Q is the solution that falls: downwards from far above, then scaled to Q_0
        up, x = 0.0, 1e-280; top = n + 40 + int(45 / math.log(abs(z) + math.sqrt(z * z - 1))); q = [0.0] * (n + 2)
        for k in range(top, 0, -1):
            if k <= n + 1: q[k] = x
            up, x = x, ((2 * k + 1) * z * x - (k + 1) * up) / k
            if abs(x) > 1e250: x, up = x * 1e-250, up * 1e-250; q = [v * 1e-250 for v in q]
        q[0] = x; q = [v * (q0 / x) for v in q]
    q = q[:max(n, 1) + 1]; d = [1 / (1 - z * z)] + [k * (q[k - 1] - z * q[k]) / (1 - z * z) for k in range(1, len(q))]; return np.array(q[:n + 1]), np.array(d[:n + 1])


# -- numbers and small functions ---------------------------------------------------------------------------------------------------------------
def inv_boxcox1p(y, lmbda): "The inverse of boxcox1p"; y, l = _f(y), _f(lmbda); s = np.where(l == 0, 1.0, l); return _scalar(np.where(l == 0, np.expm1(y), np.expm1(np.log1p(s * y) / s)))


def wrightomega(z):
    """The solution w of w + log(w) = z"""
    z = _in(z)
    if not _is_z(z): return _map('wrightomega', z)
    z = np.asarray(z); k = np.ceil((z.imag - math.pi) / (2 * math.pi)); w = np.empty(z.shape, 'complex128')
    parts = [complex(_s.lambertw(complex(np.exp(v)) if v.real < 700 else complex(math.inf), int(j))) for v, j in zip(z.reshape(-1).tolist(), k.reshape(-1).tolist())]
    return _scalar(np.array(parts, dtype='complex128').reshape(w.shape))


def _degrees(x, shift, f):
    x = np.fmod(_f(x) + shift, 360.0); x = np.where(x < 0, x + 360, x); q = np.floor(x / 90); r = np.deg2rad(x - 90 * q); s, c = np.sin(r), np.cos(r)
    return f(np.where(q == 0, s, np.where(q == 1, c, np.where(q == 2, -s, -c))), np.where(q == 0, c, np.where(q == 1, -s, np.where(q == 2, -c, s))))
def sindg(x): "The sine of degrees"; return _scalar(_degrees(x, 0.0, lambda s, c: s) + 0.0)
def cosdg(x): "The cosine of degrees"; return _scalar(_degrees(x, 0.0, lambda s, c: c) + 0.0)
def tandg(x): "The tangent of degrees"; return _scalar(_degrees(x, 0.0, lambda s, c: np.where(np.abs(c) < 1e-300, np.inf, s / np.where(np.abs(c) < 1e-300, 1.0, c))) + 0.0)
def cotdg(x): "The cotangent of degrees"; return _scalar(_degrees(x, 0.0, lambda s, c: np.where(np.abs(s) < 1e-300, np.inf, c / np.where(np.abs(s) < 1e-300, 1.0, s))) + 0.0)


def diric(x, n):
    """Dirichlet's kernel sin(n x / 2) / (n sin(x / 2))"""
    x, n = np.broadcast_arrays(_f(x), _f(n)); bad = (n <= 0) | (n != np.floor(n)); d = np.sin(x / 2); near = np.abs(d) < 1e-7; m = np.where(bad, 1.0, n)
    return _scalar(np.where(bad, np.nan, np.where(near, np.where(np.fmod(np.abs(np.round(x / 2 / math.pi)) * (m - 1), 2) == 0, 1.0, -1.0), np.sin(m * x / 2) / (m * np.where(near, 1.0, d)))))


def euler(n):
    """Euler's numbers E_0 ... E_n"""
    if n != int(n) or n < 0: raise ValueError('n must be a non-negative integer.')
    e = [1]
    for k in range(1, int(n) + 1): e.append(0 if k % 2 else -sum(math.comb(k, j) * e[j] for j in range(0, k, 2)))
    return np.array([float(v) for v in e])


def factorialk(n, k, exact=False):
    """n (n - k) (n - 2k) ..."""
    if k != int(k) or k < 1: raise ValueError(f'k must be a positive integer, received {k}')
    a = np.asarray(_in(n)); flat = a.reshape(-1).tolist()
    if exact or a.dtype.kind in 'iu': r = [math.prod(range(int(v), 0, -int(k))) if v >= 0 else 0 for v in flat]
    else: raise NotImplementedError('factorialk of fractions')
    if not exact: r = [float(v) for v in r]
    return r[0] if a.ndim == 0 else np.array(r).reshape(a.shape)


# -- what happens on errors ----------------------------------------------------------------------------------------------------------------------
class SpecialFunctionWarning(Warning):
    """A special function was asked for a value it does not have"""


class SpecialFunctionError(Exception):
    """A special function was asked for a value it does not have"""


_KINDS = 'singular underflow overflow slow loss no_result domain arg other memory'.split()
_state = dict.fromkeys(_KINDS, 'ignore', ); _state['memory'] = 'raise'


def geterr(): "What is done about each kind of error"; return dict(_state)


def seterr(**kw):
    """Sets 'ignore', 'warn' or 'raise' for kinds of errors and returns the settings before. A NaN from ordinary numbers is a 'domain' error and an
    infinity from finite numbers a 'singular' one; the other kinds are never reported."""
    old = geterr()
    if 'all' in kw: v = kw.pop('all'); kw = {**dict.fromkeys(_KINDS, v), **kw}
    for k, v in kw.items():
        if k not in _KINDS: raise ValueError(f'Invalid keyword argument {k}')
        if v not in ('ignore', 'warn', 'raise'): raise ValueError(f'Invalid action {v}')
    _state.update(kw); _s._watch = any(_state[k] != 'ignore' for k in ('singular', 'domain')); return old


class errstate:
    """seterr for the length of a with block"""
    def __init__(self, **kw): self.kw = kw
    def __enter__(self): self.old = seterr(**self.kw)
    def __exit__(self, *exc): seterr(**self.old)


def _report(name, args, r):
    """Called by the native functions while errors are watched"""
    fine = np.asarray(True); r = np.asarray(r)
    for a in args: fine = fine & np.isfinite(_f(a))
    for kind, hit in (('domain', np.isnan(r) & fine), ('singular', np.isinf(r) & fine)):
        if _state[kind] == 'ignore' or not bool(np.any(hit)): continue
        text = f'scipy.special/{name}: {"domain error" if kind == "domain" else "singularity"}'
        if _state[kind] == 'raise': raise SpecialFunctionError(text)
        import warnings
        warnings.warn(text, SpecialFunctionWarning, stacklevel=4)


__all__ = [_n for _n, _v in list(globals().items()) if _n[0] != '_' and getattr(_v, '__module__', None) == __name__]
