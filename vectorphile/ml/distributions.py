"""Frozen random distributions for hyperparameter search (the scipy.stats subset that search spaces use).

Each has rvs(size=None, random_state=None); random_state may be None, an int, a random.Random or any object with a
random() method (a numpy Generator or RandomState works too).  uniform(loc, scale) is uniform on [loc, loc + scale],
loguniform(a, b) (alias reciprocal) is log-uniform on [a, b], randint(low, high) draws integers in [low, high).
"""
import math
import random as _random


def _rng(random_state):
    if random_state is None:
        return _random.Random()
    if isinstance(random_state, _random.Random):
        return random_state
    if isinstance(random_state, int):
        return _random.Random(random_state)
    if hasattr(random_state, 'random'):
        return random_state
    raise ValueError(f'{random_state!r} cannot be used to seed a random number generator')


def _u(r):
    v = r.random()
    return float(v)


class _Frozen:
    def rvs(self, size=None, random_state=None):
        r = _rng(random_state)
        if size is None:
            return self._one(r)
        if isinstance(size, tuple):
            n = 1
            for s in size:
                n *= s
            flat = [self._one(r) for _ in range(n)]
            return _reshape(flat, size)
        return [self._one(r) for _ in range(int(size))]

    def mean(self):
        raise NotImplementedError


def _reshape(flat, shape):
    if len(shape) == 1:
        return flat
    step = len(flat) // shape[0]
    return [_reshape(flat[i * step:(i + 1) * step], shape[1:]) for i in range(shape[0])]


class uniform(_Frozen):
    def __init__(self, loc=0.0, scale=1.0):
        if scale < 0:
            raise ValueError('scale must be non-negative')
        self.loc, self.scale = float(loc), float(scale)

    def _one(self, r):
        return self.loc + self.scale * _u(r)

    def mean(self):
        return self.loc + self.scale / 2

    def pdf(self, x):
        return 1.0 / self.scale if self.loc <= x <= self.loc + self.scale and self.scale > 0 else 0.0

    def cdf(self, x):
        if x <= self.loc:
            return 0.0
        return min(1.0, (x - self.loc) / self.scale) if self.scale > 0 else 1.0

    def ppf(self, q):
        return self.loc + q * self.scale

    def __repr__(self):
        return f'uniform(loc={self.loc}, scale={self.scale})'


class loguniform(_Frozen):
    def __init__(self, a, b):
        if not 0 < a < b:
            raise ValueError('loguniform needs 0 < a < b')
        self.a, self.b = float(a), float(b)
        self._la, self._lb = math.log(a), math.log(b)

    def _one(self, r):
        return math.exp(self._la + (self._lb - self._la) * _u(r))

    def mean(self):
        return (self.b - self.a) / (self._lb - self._la)

    def pdf(self, x):
        return 1.0 / (x * (self._lb - self._la)) if self.a <= x <= self.b else 0.0

    def cdf(self, x):
        if x <= self.a:
            return 0.0
        return min(1.0, (math.log(x) - self._la) / (self._lb - self._la))

    def ppf(self, q):
        return math.exp(self._la + q * (self._lb - self._la))

    def __repr__(self):
        return f'loguniform(a={self.a}, b={self.b})'


reciprocal = loguniform


class randint(_Frozen):
    def __init__(self, low, high=None):
        if high is None:
            low, high = 0, low
        if high <= low:
            raise ValueError('randint needs low < high')
        self.low, self.high = int(low), int(high)

    def _one(self, r):
        if hasattr(r, 'randrange'):
            return r.randrange(self.low, self.high)
        return self.low + min(int(_u(r) * (self.high - self.low)), self.high - self.low - 1)

    def mean(self):
        return (self.low + self.high - 1) / 2

    def pmf(self, k):
        return 1.0 / (self.high - self.low) if self.low <= k < self.high and k == int(k) else 0.0

    def __repr__(self):
        return f'randint(low={self.low}, high={self.high})'


class norm(_Frozen):
    def __init__(self, loc=0.0, scale=1.0):
        self.loc, self.scale = float(loc), float(scale)

    def _one(self, r):
        if hasattr(r, 'gauss'):
            return r.gauss(self.loc, self.scale)
        u1, u2 = max(_u(r), 1e-300), _u(r)
        return self.loc + self.scale * math.sqrt(-2 * math.log(u1)) * math.cos(2 * math.pi * u2)

    def mean(self):
        return self.loc

    def pdf(self, x):
        z = (x - self.loc) / self.scale
        return math.exp(-0.5 * z * z) / (self.scale * math.sqrt(2 * math.pi))

    def cdf(self, x):
        return 0.5 * (1 + math.erf((x - self.loc) / (self.scale * math.sqrt(2))))


class expon(_Frozen):
    def __init__(self, loc=0.0, scale=1.0):
        self.loc, self.scale = float(loc), float(scale)

    def _one(self, r):
        return self.loc - self.scale * math.log(1.0 - _u(r))

    def mean(self):
        return self.loc + self.scale


__all__ = ['uniform', 'loguniform', 'reciprocal', 'randint', 'norm', 'expon']


# ---------------------------------------------------------------- numeric helpers shared by preprocessing
def _ndtr(x):
    """standard normal cdf"""
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def _ndtri(p):
    """standard normal quantile: Acklam's rational approximation refined by two Newton steps (full double precision)"""
    if p <= 0.0:
        return -math.inf
    if p >= 1.0:
        return math.inf
    a = (-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00)
    b = (-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01, -1.328068155288572e+01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00)
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00)
    if p < 0.02425:
        q = math.sqrt(-2 * math.log(p))
        x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    elif p > 1 - 0.02425:
        q = math.sqrt(-2 * math.log(1 - p))
        x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    else:
        q = p - 0.5; r = q * q
        x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)
    for _ in range(2):
        e = _ndtr(x) - p
        x -= e * math.sqrt(2 * math.pi) * math.exp(x * x / 2)
    return x


def _brent_min(f, xa=-2.0, xb=2.0, tol=1.48e-8, maxiter=500):
    """scipy.optimize.brent: bracket downhill from (xa, xb), then Brent's parabolic / golden-section search"""
    gold, glimit, tiny = 1.618034, 110.0, 1e-21
    fa, fb = f(xa), f(xb)
    if fa < fb:
        xa, xb, fa, fb = xb, xa, fb, fa
    xc = xb + gold * (xb - xa); fc = f(xc)
    it = 0
    while fc < fb:
        tmp1 = (xb - xa) * (fb - fc); tmp2 = (xb - xc) * (fb - fa); val = tmp2 - tmp1
        denom = 2.0 * (tiny if abs(val) < tiny else val)
        w = xb - ((xb - xc) * tmp2 - (xb - xa) * tmp1) / denom
        wlim = xb + glimit * (xc - xb)
        it += 1
        if it > 1000:
            break
        if (w - xc) * (xb - w) > 0.0:
            fw = f(w)
            if fw < fc:
                xa, xb, fa, fb = xb, w, fb, fw; break
            elif fw > fb:
                xc, fc = w, fw; break
            w = xc + gold * (xc - xb); fw = f(w)
        elif (w - wlim) * (wlim - xc) >= 0.0:
            w = wlim; fw = f(w)
        elif (w - wlim) * (xc - w) > 0.0:
            fw = f(w)
            if fw < fc:
                xb, xc, w = xc, w, w + gold * (w - xc)
                fb, fc, fw = fc, fw, f(w)
        else:
            w = xc + gold * (xc - xb); fw = f(w)
        xa, xb, xc = xb, xc, w
        fa, fb, fc = fb, fc, fw
    # Brent
    cg = 0.3819660
    a, b = (xa, xc) if xa < xc else (xc, xa)
    x = w_ = v = xb; fx = fw_ = fv = fb
    deltax = 0.0; rat = 0.0
    for _ in range(maxiter):
        tol1 = tol * abs(x) + 1e-11; tol2 = 2.0 * tol1; xmid = 0.5 * (a + b)
        if abs(x - xmid) < (tol2 - 0.5 * (b - a)):
            break
        if abs(deltax) <= tol1:
            deltax = (a - x) if x >= xmid else (b - x)
            rat = cg * deltax
        else:
            tmp1 = (x - w_) * (fx - fv); tmp2 = (x - v) * (fx - fw_)
            p = (x - v) * tmp2 - (x - w_) * tmp1; tmp2 = 2.0 * (tmp2 - tmp1)
            if tmp2 > 0.0:
                p = -p
            tmp2 = abs(tmp2); dx_temp = deltax; deltax = rat
            if (p > tmp2 * (a - x)) and (p < tmp2 * (b - x)) and (abs(p) < abs(0.5 * tmp2 * dx_temp)):
                rat = p / tmp2; u = x + rat
                if (u - a) < tol2 or (b - u) < tol2:
                    rat = tol1 if xmid - x >= 0 else -tol1
            else:
                deltax = (a - x) if x >= xmid else (b - x)
                rat = cg * deltax
        u = x + (rat if abs(rat) >= tol1 else (tol1 if rat >= 0 else -tol1))
        fu = f(u)
        if fu > fx:
            if u < x:
                a = u
            else:
                b = u
            if fu <= fw_ or w_ == x:
                v, w_, fv, fw_ = w_, u, fw_, fu
            elif fu <= fv or v == x or v == w_:
                v, fv = u, fu
        else:
            if u >= x:
                a = x
            else:
                b = x
            v, w_, x = w_, x, u
            fv, fw_, fx = fw_, fx, fu
    return x
