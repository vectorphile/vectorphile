"""Random numbers from many distributions, as in numpy.random. All of them come from one generator, which seed() restarts.

    vp.random.seed(0)
    vp.random.normal(0.0, 1.0, size=(3, 4))
    vp.random.gamma([1.0, 2.0, 5.0], size=(1000, 3))

Parameters may be numbers, lists, arrays or tensors; without a size the result has their (broadcast) shape. Results are float32 tensors,
counts and choices int64, unless dtype says otherwise. The samplers are exact, not approximations."""
from __future__ import annotations
import math

from vectorphile._core import ops as _O, rng as _rng
from vectorphile._core.ndarray import NDArray
from vectorphile.core.engine import wrap
from vectorphile.core.tensor import Tensor

seed = _rng.seed
get_state, set_state = _rng.get_state, _rng.set_state


def _shape(size): return tuple(size) if isinstance(size, (tuple, list)) else (int(size),)
def _nd(x): return x._data if isinstance(x, Tensor) else x if isinstance(x, NDArray) else _O.array(x, None if not isinstance(x, (int, float)) else 'float64')
def _u(shape): return 1.0 - _rng.uniform(0.0, 1.0, shape, 'float64')                             # from (0, 1]
def _z(shape): return _rng.normal(0.0, 1.0, shape, 'float64')


def _params(size, *ps):
    """The parameters as float64 arrays that broadcast to the shape of the result, and that shape"""
    ps = [_nd(p).astype('float64') for p in ps]; shape = _O.broadcast_shapes(*(p.shape for p in ps)) if ps else ()
    if size is not None:
        out = _shape(size)
        if ps and tuple(_O.broadcast_shapes(shape, out)) != out: raise ValueError(f"parameters of shape {tuple(shape)} do not fit into the size {out}")
        shape = out
    return (*ps, tuple(shape))


def _out(x, dtype, device='cpu'): return wrap(x.astype(dtype, copy=False), device)


# ── uniform and normal ──────────────────────────────────────────────────────────

def rand(*shape, dtype='float32', device='cpu') -> Tensor:
    """Uniform on [0, 1)"""
    return wrap(_O.rand(*shape, dtype=dtype), device)


def randn(*shape, dtype='float32', device='cpu') -> Tensor:
    """Normal with mean 0 and standard deviation 1"""
    return wrap(_O.randn(*shape, dtype=dtype), device)


def random(size=None, dtype='float32') -> Tensor: return uniform(0.0, 1.0, size, dtype)


def randint(low, high=None, size=None, dtype='int64', device='cpu') -> Tensor:
    """Integers from [low, high), or [0, low) without high"""
    return wrap(_rng.integers(low, high, () if size is None else size, dtype), device)


def uniform(low=0.0, high=1.0, size=None, dtype='float32', device='cpu') -> Tensor:
    """Uniform on [low, high)"""
    if isinstance(low, (int, float)) and isinstance(high, (int, float)): return wrap(_rng.uniform(low, high, () if size is None else size, dtype), device)
    a, b, s = _params(size, low, high); return _out(_rng.uniform(0.0, 1.0, s, 'float64') * (b - a) + a, dtype, device)


def normal(loc=0.0, scale=1.0, size=None, dtype='float32', device='cpu') -> Tensor:
    """Normal with mean loc and standard deviation scale"""
    if isinstance(loc, (int, float)) and isinstance(scale, (int, float)): return wrap(_rng.normal(loc, scale, () if size is None else size, dtype), device)
    a, b, s = _params(size, loc, scale); return _out(_z(s) * b + a, dtype, device)


standard_normal = lambda size=None, dtype='float32': normal(0.0, 1.0, size, dtype)


def lognormal(mean=0.0, sigma=1.0, size=None, dtype='float32') -> Tensor:
    """exp of a normal number"""
    a, b, s = _params(size, mean, sigma); return _out(_O.exp(_z(s) * b + a), dtype)


# ── continuous distributions with an inverse ────────────────────────────────────────────────

def exponential(scale=1.0, size=None, dtype='float32') -> Tensor: a, s = _params(size, scale); return _out(_O.log(_u(s)) * -a, dtype)
def cauchy(loc=0.0, scale=1.0, size=None, dtype='float32') -> Tensor: a, b, s = _params(size, loc, scale); return _out(_O.tan((_rng.uniform(0.0, 1.0, s, 'float64') - 0.5) * math.pi) * b + a, dtype)
def gumbel(loc=0.0, scale=1.0, size=None, dtype='float32') -> Tensor: a, b, s = _params(size, loc, scale); return _out(a - _O.log(-_O.log(_open(s))) * b, dtype)
def logistic(loc=0.0, scale=1.0, size=None, dtype='float32') -> Tensor: a, b, s = _params(size, loc, scale); u = _open(s); return _out(_O.log(u / (1.0 - u)) * b + a, dtype)
def weibull(scale=1.0, concentration=1.0, size=None, dtype='float32') -> Tensor: a, k, s = _params(size, scale, concentration); return _out((-_O.log(_u(s))) ** (1.0 / k) * a, dtype)
def rayleigh(scale=1.0, size=None, dtype='float32') -> Tensor: a, s = _params(size, scale); return _out(_O.sqrt(_O.log(_u(s)) * -2.0) * a, dtype)
def pareto(a, size=None, dtype='float32') -> Tensor: """x with P(x > t) = (1 + t)^-a, as in NumPy"""; k, s = _params(size, a); return _out(_u(s) ** (-1.0 / k) - 1.0, dtype)


def laplace(loc=0.0, scale=1.0, size=None, dtype='float32') -> Tensor:
    a, b, s = _params(size, loc, scale); u = _open(s) - 0.5; return _out(a - _O.sign(u) * _O.log1p(-2.0 * abs(u)) * b, dtype)


def triangular(left, mode, right, size=None, dtype='float32') -> Tensor:
    a, m, b, s = _params(size, left, mode, right); u = _rng.uniform(0.0, 1.0, s, 'float64')
    return _out(_O.where(u < (m - a) / (b - a), a + _O.sqrt(u * (b - a) * (m - a)), b - _O.sqrt((1.0 - u) * (b - a) * (b - m))), dtype)


def _open(shape):
    """Uniform on (0, 1), without the ends"""
    return _O.clip(_rng.uniform(0.0, 1.0, shape, 'float64'), 1e-300, 1.0 - 2.0 ** -53)


# ── gamma and what is made of it ──────────────────────────────────────────────────

def _gamma(a, shape):
    """Marsaglia and Tsang's method: about 98 of 100 proposals are accepted; those that are not are drawn again"""
    a = _O.broadcast_to(a, shape).contiguous().reshape(-1); small = a < 1.0; d = _O.where(small, a + 1.0, a) - 1.0 / 3.0; c = 1.0 / _O.sqrt(d * 9.0); n = a.size; r = _O.zeros((n,), 'float64'); todo = _O.arange(n)
    while todo.size:
        k = todo.shape; dt, z = d[todo], _z(k); v = (z * c[todo] + 1.0) ** 3; lv = _O.log(_O.clip(v, 1e-300))
        ok = (v > 0) & (_O.log(_u(k)) < z * z * 0.5 + dt * (1.0 - v + lv)); r[todo[ok]] = (dt * v)[ok]; todo = todo[~ok]
    if bool(small.any()): r = _O.where(small, r * _O.exp(_O.log(_u((n,))) / a), r)               # G(a) = G(a + 1) U^(1/a)
    return r.reshape(shape)


def gamma(shape, scale=1.0, size=None, dtype='float32') -> Tensor:
    """Gamma with the given shape and scale; its mean is shape * scale"""
    a, b, s = _params(size, shape, scale); _positive('shape', a); return _out(_gamma(a, s) * b, dtype)


def _positive(name, a):
    if not bool((a > 0).all()): raise ValueError(f"{name} has to be positive")


standard_gamma = lambda shape, size=None, dtype='float32': gamma(shape, 1.0, size, dtype)
def chi2(df, size=None, dtype='float32') -> Tensor: a, s = _params(size, df); _positive('df', a); return _out(_gamma(a * 0.5, s) * 2.0, dtype)
chisquare = chi2


def beta(a, b, size=None, dtype='float32') -> Tensor:
    x, y, s = _params(size, a, b); _positive('a', x); _positive('b', y); return _out(_beta(x, y, s), dtype)


def _beta(a, b, shape):
    # with logarithms, because for small parameters both gammas can be too small for a number
    p, q = (_O.log(_O.clip(_gamma(k + 1.0, shape), 1e-300)) + _O.log(_u(shape)) / k for k in (a, b)); m = _O.maximum(p, q); p, q = _O.exp(p - m), _O.exp(q - m); return p / (p + q)


def dirichlet(alpha, size=None, dtype='float32') -> Tensor:
    """Vectors of positive numbers with sum 1; alpha has one number per element"""
    a = _nd(alpha).astype('float64').reshape(-1); _positive('alpha', a); s = (() if size is None else _shape(size)) + a.shape
    g = _O.log(_O.clip(_gamma(a + 1.0, s), 1e-300)) + _O.log(_u(s)) / a; g = _O.exp(g - g.max(-1, True)); return _out(g / g.sum(-1, True), dtype)


def student_t(df, loc=0.0, scale=1.0, size=None, dtype='float32') -> Tensor:
    n, a, b, s = _params(size, df, loc, scale); _positive('df', n); return _out(_z(s) / _O.sqrt(_gamma(n * 0.5, s) * 2.0 / n) * b + a, dtype)


standard_t = lambda df, size=None, dtype='float32': student_t(df, 0.0, 1.0, size, dtype)
def f(dfnum, dfden, size=None, dtype='float32') -> Tensor: m, n, s = _params(size, dfnum, dfden); return _out(_gamma(m * 0.5, s) / m / (_gamma(n * 0.5, s) / n), dtype)


def vonmises(mu, kappa, size=None, dtype='float32') -> Tensor:
    """The normal distribution of the circle, on [-pi, pi] (method of Best and Fisher)"""
    m, k, s = _params(size, mu, kappa); m, k = (_O.broadcast_to(v, s).contiguous().reshape(-1) for v in (m, k)); flat = k < 1e-6; k = _O.where(flat, 1.0, k); n = k.size
    t = 1.0 + _O.sqrt(1.0 + 4.0 * k * k); rho = (t - _O.sqrt(2.0 * t)) / (2.0 * k); r = (1.0 + rho * rho) / (2.0 * rho); out = _O.zeros((n,), 'float64'); todo = _O.arange(n)
    while todo.size:
        z = _O.cos(_u(todo.shape) * math.pi); rt, kt = r[todo], k[todo]; w = (1.0 + rt * z) / (rt + z); c = kt * (rt - w); u = _u(todo.shape); ok = (c * (2.0 - c) - u > 0) | (_O.log(c / u) + 1.0 - c >= 0)
        out[todo[ok]] = (_O.sign(_rng.uniform(-1.0, 1.0, todo.shape, 'float64')) * _O.arccos(_O.clip(w, -1.0, 1.0)))[ok]; todo = todo[~ok]
    out = _O.where(flat, _rng.uniform(-math.pi, math.pi, (n,), 'float64'), out) + m; return _out(((out + math.pi) % (2 * math.pi) - math.pi).reshape(s), dtype)


# ── counts ───────────────────────────────────────────────────────────────

def bernoulli(p, size=None, dtype='float32') -> Tensor:
    """1 with probability p, else 0"""
    q, s = _params(size, p); return _out(_rng.uniform(0.0, 1.0, s, 'float64') < q, dtype)


def poisson(lam=1.0, size=None, dtype='int64') -> Tensor:
    """The number of events when lam are expected"""
    a, s = _params(size, lam)
    if not bool((a >= 0).all()): raise ValueError("lam cannot be negative")
    return _out(_poisson(_O.broadcast_to(a, s).contiguous().reshape(-1)).reshape(s), dtype)


def _poisson(a):
    r = _O.zeros(a.shape, 'float64'); big = (a >= 10.0).nonzero()[0]; at = (a < 10.0).nonzero()[0]
    if at.size:                                                                                      # multiply uniform numbers until they fall below exp(-lam)
        left = _O.exp(-a[at]); p = _u(at.shape)
        while at.size: go = p > left; at, left, p = at[go], left[go], p[go]; r[at] = r[at] + 1.0; p = p * _u(at.shape)
    lam = a[big]
    while big.size:                                                                                  # Hoermann's transformed rejection (PTRS)
        b = 0.931 + 2.53 * _O.sqrt(lam); al = -0.059 + 0.02483 * b; inv = 1.1239 + 1.1328 / (b - 3.4); vr = 0.9277 - 3.6224 / (b - 2.0)
        u, v = _rng.uniform(0.0, 1.0, big.shape, 'float64') - 0.5, _u(big.shape); us = 0.5 - abs(u); k = _O.floor((2.0 * al / us + b) * u + lam + 0.43)
        ok = (k >= 0) & (((us >= 0.07) & (v <= vr)) | (((us >= 0.013) | (v <= us)) & (_O.log(v * inv / (al / (us * us) + b)) <= k * _O.log(lam) - lam - _log_factorial(_O.maximum(k, 0.0)))))
        r[big[ok]] = k[ok]; big, lam = big[~ok], lam[~ok]
    return r


def _log_factorial(k):
    """log(k!) by Stirling's series, exact to 1e-12 also for small k because it starts from k + 8"""
    z = k + 9.0; s = (z - 0.5) * _O.log(z) - z + 0.9189385332046727 + (1 / 12 - (1 / 360 - (1 / 1260 - 1 / (1680 * z * z)) / (z * z)) / (z * z)) / z; p = k + 1.0
    for i in range(2, 9): p = p * (k + float(i))
    return s - _O.log(p)


def binomial(n, p, size=None, dtype='int64') -> Tensor:
    """The number of successes in n trials with probability p"""
    m, q, s = _params(size, n, p); m, q = (_O.broadcast_to(v, s).contiguous().reshape(-1) for v in (m, q)); r = _O.zeros(m.shape, 'float64')
    if not bool(((m >= 0) & (q >= 0) & (q <= 1)).all()): raise ValueError("binomial needs n >= 0 and 0 <= p <= 1")
    at = (m > 16).nonzero()[0]; m, q = m.contiguous(), q.contiguous()
    while at.size:                                                                                   # the middle one of n sorted uniform numbers halves the task
        k, t = m[at], q[at]; i = _O.floor(k * 0.5) + 1.0; x = _beta(i, k - i + 1.0, at.shape); low = x >= t
        r[at] = r[at] + _O.where(low, 0.0, i); m[at] = _O.where(low, i - 1.0, k - i); q[at] = _O.clip(_O.where(low, t / x, (t - x) / _O.clip(1.0 - x, 1e-300)), 0.0, 1.0); at = at[m[at] > 16]
    if m.size:
        for j in range(int(m.max())): r += (_rng.uniform(0.0, 1.0, m.shape, 'float64') < q) & (m > j)
    return _out(r.reshape(s), dtype)


def geometric(p, size=None, dtype='int64') -> Tensor:
    """The number of trials up to the first success"""
    q, s = _params(size, p); return _out(_O.maximum(_O.ceil(_O.log(_u(s)) / _O.log1p(-_O.clip(q, 0.0, 1.0 - 2.0 ** -53))), 1.0), dtype)


def negative_binomial(n, p, size=None, dtype='int64') -> Tensor:
    """The number of failures before n successes"""
    m, q, s = _params(size, n, p); return _out(_poisson((_gamma(m, s) * (1.0 - q) / q).contiguous().reshape(-1)).reshape(s), dtype)


def multinomial(input, num_samples: int, replacement: bool = False) -> Tensor:
    """Numbers of the elements of a vector of weights, or of every row of a matrix, drawn with these probabilities; see vectorphile.multinomial"""
    from vectorphile.core.ops import multinomial as f
    return f(input if isinstance(input, Tensor) else wrap(_nd(input)), num_samples, replacement)


# ── choices ──────────────────────────────────────────────────────────────

def permutation(x) -> Tensor:
    """0 .. x-1 in random order, or the rows of x in random order"""
    if isinstance(x, int): return wrap(_rng.permutation(x))
    a = _nd(x); return wrap(a.take(_rng.permutation(a.shape[0]), 0))


randperm = permutation


def shuffle(x):
    """Puts the rows of a tensor, or the elements of a list, into random order, in place. Returns it."""
    if isinstance(x, list): x[:] = [x[i] for i in _rng.permutation(len(x)).tolist()]; return x
    d = _nd(x); d[...] = d.take(_rng.permutation(d.shape[0]), 0); return x


def choice(a, size=None, replace: bool = True, p=None) -> Tensor:
    """Elements of a, or of 0 .. a-1, drawn with equal probabilities or with the probabilities p"""
    a = _O.arange(a) if isinstance(a, int) else _nd(a); n, s = a.shape[0], () if size is None else _shape(size); k = math.prod(s)
    if not replace and k > n: raise ValueError(f"cannot draw {k} different elements out of {n}")
    if p is not None:
        w = _nd(p).astype('float64')
        if w.shape != (n,) or not bool((w >= 0).all()): raise ValueError("p needs one probability per element")
        if abs(float(w.sum()) - 1.0) > 1e-6: raise ValueError("the probabilities do not add up to 1")
        if replace: c = w.cumsum(0); i = _O.clip(_O.searchsorted(c, _rng.uniform(0.0, 1.0, (k,), 'float64') * float(c[-1]), 'right'), 0, n - 1)
        else:
            if int((w > 0).sum()) < k: raise ValueError("fewer elements with a positive probability than are to be drawn")
            i = (_O.log(_O.clip(w, 1e-300)) - _O.log(-_O.log(_open((n,))))).argsort(-1, True)[:k]            # the k largest of log p + Gumbel noise
    else: i = _rng.integers(0, n, (k,)) if replace else _rng.permutation(n)[:k]
    return wrap(a.take(i.astype('int64', copy=False), 0).reshape(s + a.shape[1:]))


# ── vectors and generators ────────────────────────────────────────────────────

def multivariate_normal(mean, cov, size=None, dtype='float32') -> Tensor:
    """Normal vectors with this mean and covariance matrix"""
    from vectorphile.linalg import eigh
    m, c = _nd(mean).astype('float64'), _nd(cov).astype('float64'); w, v = (getattr(t, '_data', t) for t in eigh(c)); s = () if size is None else _shape(size)
    if bool((w < -1e-8 * max(1.0, float(abs(w).max()))).any()): raise ValueError("the covariance matrix has negative eigenvalues")
    z = _z((math.prod(s), m.size)); return _out((z @ (v * _O.sqrt(_O.clip(w, 0.0))).transpose() + m).reshape(s + m.shape), dtype)


class Generator:
    """The functions of this module as methods, as numpy.random.default_rng() gives them, with a state of its own"""
    def __init__(self, seed=None): before = get_state(); _rng.seed(seed); self._state = get_state(); set_state(before)

    def __getattr__(self, name):
        g = globals().get({'integers': 'randint'}.get(name, name))
        if name.startswith('_') or not callable(g): raise AttributeError(name)

        def call(*args, **kw):
            before = get_state(); set_state(self._state)
            try: return g(*args, **kw)
            finally: self._state = get_state(); set_state(before)
        return call


default_rng = RandomState = Generator
