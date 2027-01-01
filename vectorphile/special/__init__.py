"""vectorphile.special: special mathematical functions.

A number gives a number, a list gives a list (nested lists too), an array or tensor gives an array or tensor of the same
shape. The values come from vectorphile.scipy.special, which is checked against SciPy; that module has the complete set
of functions under SciPy's own conventions.
"""
from __future__ import annotations
import functools
import math


def _listed(x): return x.tolist() if hasattr(x, 'tolist') else x


def _from(name, doc, real=None):
    """The function of vectorphile.scipy.special called `name`, for numbers, lists and arrays"""
    def f(*args):
        from vectorphile.scipy import special as S
        was_list = any(isinstance(a, (list, tuple)) for a in args)
        out = getattr(S, real or name)(*args)
        if was_list: return _listed(out)
        return float(out) if all(isinstance(a, (int, float)) for a in args) else out
    f.__name__ = f.__qualname__ = name; f.__doc__ = doc
    return f


gamma = _from('gamma', 'The gamma function.')
lgamma = _from('lgamma', 'The logarithm of the absolute value of the gamma function.', 'gammaln')
gammaln = _from('gammaln', 'The logarithm of the absolute value of the gamma function.')
digamma = _from('digamma', 'The derivative of the logarithm of the gamma function.')
psi = digamma
beta = _from('beta', 'The beta function.')
lbeta = _from('lbeta', 'The logarithm of the absolute value of the beta function.', 'betaln')
betaln = _from('betaln', 'The logarithm of the absolute value of the beta function.')
betainc = _from('betainc', 'The regularized incomplete beta function I_x(a, b), called as betainc(a, b, x).')
gammainc = _from('gammainc', 'The regularized lower incomplete gamma function P(a, x), called as gammainc(a, x).')
hyp2f1 = _from('hyp2f1', "Gauss's hypergeometric function 2F1(a, b; c; z), called as hyp2f1(a, b, c, z).")
multigammaln = _from('multigammaln', 'The logarithm of the multivariate gamma function, called as multigammaln(a, d).')
polygamma = _from('polygamma', 'The nth derivative of digamma, called as polygamma(n, x).')
erf = _from('erf', 'The error function.')
erfc = _from('erfc', 'One minus the error function, accurate for large x.')
erfinv = _from('erfinv', 'The inverse of the error function.')
ndtr = _from('ndtr', 'The area under the standard normal curve up to x.')
ndtri = _from('ndtri', 'The inverse of ndtr.')
expit = _from('expit', 'The logistic function 1 / (1 + exp(-x)).')
logit = _from('logit', 'The inverse of expit.')
log1p = _from('log1p', 'log(1 + x), accurate for small x.')
expm1 = _from('expm1', 'exp(x) - 1, accurate for small x.')
entr = _from('entr', '-x log(x), 0 at 0 and minus infinity below 0.')
xlogy = _from('xlogy', 'x log(y), 0 when x is 0.')
xlog1py = _from('xlog1py', 'x log(1 + y), 0 when x is 0.')
j0 = _from('j0', 'The Bessel function of the first kind of order 0.')
j1 = _from('j1', 'The Bessel function of the first kind of order 1.')
i0 = _from('i0', 'The modified Bessel function of order 0.')


def zeta(s, a=1.0):
    """The Hurwitz zeta function; Riemann's when a is 1. s must be above 1."""
    if isinstance(s, (int, float)) and s <= 1: raise ValueError('s must be > 1')
    return _zeta(s, a)


_zeta = _from('zeta', '')


def factorial(n: int) -> int: return math.factorial(int(n))
def comb(n: int, k: int) -> int: return math.comb(int(n), int(k))
def perm(n: int, k: int) -> int: return math.perm(int(n), int(k))


# ---------------------------------------------------------------------------
# Orthogonal polynomials (scalar only)
# ---------------------------------------------------------------------------

def legendre(n: int, x) -> float:
    xf = float(x)
    if n == 0:
        return 1.0
    if n == 1:
        return xf
    p_prev, p_curr = 1.0, xf
    for k in range(1, n):
        p_next = ((2 * k + 1) * xf * p_curr - k * p_prev) / (k + 1)
        p_prev, p_curr = p_curr, p_next
    return p_curr


def hermite(n: int, x) -> float:
    xf = float(x)
    if n == 0:
        return 1.0
    if n == 1:
        return xf
    h_prev, h_curr = 1.0, xf
    for k in range(1, n):
        h_next = xf * h_curr - k * h_prev
        h_prev, h_curr = h_curr, h_next
    return h_curr


def laguerre(n: int, x) -> float:
    xf = float(x)
    if n == 0:
        return 1.0
    if n == 1:
        return 1.0 - xf
    l_prev, l_curr = 1.0, 1.0 - xf
    for k in range(1, n):
        l_next = ((2 * k + 1 - xf) * l_curr - k * l_prev) / (k + 1)
        l_prev, l_curr = l_curr, l_next
    return l_curr


# ---------------------------------------------------------------------------
# Softmax and log-sum-exp, along the last axis unless told otherwise
# ---------------------------------------------------------------------------

def _along(name):
    def deco(f):
        @functools.wraps(f)
        def g(x, axis=-1, **kw):
            from vectorphile.scipy import special as S
            if isinstance(x, (int, float)): x = [x]
            out = getattr(S, name)(x, axis=axis, **kw)
            return _listed(out) if isinstance(x, (list, tuple)) else out
        return g
    return deco


@_along('softmax')
def softmax(x, axis=-1):
    """exp(x) over its sum along an axis (the last by default)"""


@_along('log_softmax')
def log_softmax(x, axis=-1):
    """The logarithm of softmax"""


def logsumexp(x, axis=-1, keepdims=False):
    """log(sum(exp(x))) along an axis (the last by default; None for all of x), without overflow"""
    from vectorphile.scipy import special as S
    if isinstance(x, (int, float)): return float(x)
    out = S.logsumexp(x, axis=axis, keepdims=keepdims)
    return _listed(out) if isinstance(x, (list, tuple)) else out


__all__ = [
    'gamma', 'lgamma', 'gammaln', 'digamma', 'beta', 'lbeta', 'betaln', 'factorial', 'comb', 'perm',
    'erf', 'erfc', 'erfinv', 'ndtr', 'ndtri', 'expit', 'logit', 'log1p', 'expm1', 'j0', 'j1', 'i0',
    'legendre', 'hermite', 'laguerre', 'softmax', 'log_softmax', 'logsumexp',
    'betainc', 'gammainc', 'zeta', 'hyp2f1', 'entr', 'xlogy', 'xlog1py', 'multigammaln', 'polygamma', 'psi',
]
