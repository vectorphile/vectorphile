"""Gaussian processes on vectorphile's native kernels and SPD linear algebra (_vp_kern).

GaussianProcessRegressor   exact GP regression; hyperparameters by maximising the log marginal likelihood (with restarts)
GaussianProcessClassifier  Laplace approximation (Rasmussen & Williams, Alg. 3.1 / 3.2), one-vs-rest for multi-class
Kernels                    RBF (isotropic or per-feature length scales), Matern (nu 0.5 / 1.5 / 2.5 / inf),
                           RationalQuadratic, ExpSineSquared, DotProduct, ConstantKernel, WhiteKernel, PolynomialKernel,
                           combined with + and *; each exposes theta / bounds (log scale) like scikit-learn's kernels.
Defaults follow scikit-learn: the regressor uses C() * RBF() with fitted hyperparameters, the classifier 1.0 * RBF(1.0) with
fixed ones. Hyperparameters are fitted with bounded L-BFGS on the analytic log-marginal-likelihood gradient.
"""
import array as _array
import copy as _copy
import math
import random as _random

from vectorphile.ml._base import BaseEstimator, accuracy, r2
from vectorphile.ml.tree import Matrix, _vector

try:
    from vectorphile._core import _vp_kern as _K
except ImportError as e:  # pragma: no cover
    raise ImportError("vectorphile's native kernel module (_vp_kern) is missing. Build it with scripts/build_vp_core_win.bat "
                      "(Windows) or scripts/build_vp_core_linux.sh.") from e


def _d(b):
    if isinstance(b, _array.array):
        return b
    a = _array.array('d'); a.frombytes(b); return a


def _as_matrix(X):
    return X if isinstance(X, Matrix) else Matrix(X)


def _rows(flat, n1, n2):
    return [list(flat[i * n2:(i + 1) * n2]) for i in range(n1)]


# ======================================================================= kernels
class Kernel(BaseEstimator):
    """Base kernel. Subclasses list their hyperparameters in _hyper; a hyperparameter whose <name>_bounds is 'fixed'
    is not optimised."""
    _hyper = ()

    # ---- hyperparameters (log scale, as in scikit-learn)
    def _free(self):
        for name in self._hyper:
            if getattr(self, name + '_bounds', 'fixed') != 'fixed':
                v = getattr(self, name)
                yield name, (len(v) if isinstance(v, (list, tuple)) else 1)

    @property
    def n_dims(self):
        return len(self.theta)

    @property
    def theta(self):
        out = []
        for name, k in self._free():
            v = getattr(self, name)
            out.extend(math.log(x) for x in (v if k > 1 or isinstance(v, (list, tuple)) else [v]))
        return out

    @property
    def bounds(self):
        out = []
        for name, k in self._free():
            lo, hi = getattr(self, name + '_bounds')
            out.extend([(math.log(lo), math.log(hi))] * k)
        return out

    def _set_theta(self, theta, start=0):
        i = start
        for name, k in self._free():
            v = getattr(self, name)
            vals = [math.exp(t) for t in theta[i:i + k]]
            setattr(self, name, vals if isinstance(v, (list, tuple)) else vals[0])
            i += k
        return i

    def clone_with_theta(self, theta):
        c = _copy.deepcopy(self)
        c._set_theta(list(theta))
        return c

    # ---- evaluation
    def _mat(self, A, B=None):  # pragma: no cover - overridden
        raise NotImplementedError

    def _diag(self, A):
        return _array.array('d', (self._mat(_take_row(A, i))[0] for i in range(A.n)))

    def _gradient(self, A, h=1e-6):
        """dK/dtheta_i (log-scale hyperparameters) on A, one flat n*n buffer per free hyperparameter, by central
        differences of the native kernel matrix (two kernel evaluations each: cheap next to the O(n^3) solve)."""
        theta = self.theta
        out = []
        for i in range(len(theta)):
            up, dn = list(theta), list(theta)
            up[i] += h; dn[i] -= h
            out.append(_K.ewise(self.clone_with_theta(up)._mat(A), self.clone_with_theta(dn)._mat(A), A.n * A.n, 6, 0.5 / h))
        return out

    def __call__(self, X, Y=None, eval_gradient=False):
        A = _as_matrix(X)
        B = None if Y is None else _as_matrix(Y)
        K = self._mat(A, B)
        return _rows(K, A.n, A.n if B is None else B.n)

    def diag(self, X):
        return list(self._diag(_as_matrix(X)))

    def is_stationary(self):
        return True

    def __add__(self, other):
        return Sum(self, other if isinstance(other, Kernel) else ConstantKernel(float(other)))

    __radd__ = __add__

    def __mul__(self, other):
        return Product(self, other if isinstance(other, Kernel) else ConstantKernel(float(other)))

    def __rmul__(self, other):
        return Product(other if isinstance(other, Kernel) else ConstantKernel(float(other)), self)

    def __repr__(self):
        vals = ', '.join(f'{n}={_fmt(getattr(self, n))}' for n in self._hyper)
        return f'{type(self).__name__}({vals})'


def _fmt(v):
    return '[' + ', '.join(f'{x:.3g}' for x in v) + ']' if isinstance(v, (list, tuple)) else f'{v:.3g}'


def _take_row(A, i):
    m = Matrix.__new__(Matrix)
    m.buf, m.n, m.p = _array.array('d', A.flat()[i * A.p:(i + 1) * A.p]), 1, A.p
    return m


def _scaled(A, ls):
    """A with each column divided by its length scale."""
    flat, p = A.flat(), A.p
    if isinstance(ls, (list, tuple)):
        if len(ls) != p:
            raise ValueError(f'length_scale has {len(ls)} values for {p} features.')
        inv = [1.0 / v for v in ls]
        out = _array.array('d', (flat[i] * inv[i % p] for i in range(A.n * p)))
    else:
        out = _array.array('d', flat) if ls == 1.0 else _array.array('d', (v / ls for v in flat))
    m = Matrix.__new__(Matrix)
    m.buf, m.n, m.p = out, A.n, p
    return m


def _kern(A, B, kind, a=0.0, b=0.0, c=0.0):
    B = A if B is None else B
    return _K.kernel(A.flat(), A.n, B.flat(), B.n, A.p, kind, float(a), float(b), float(c))


class RBF(Kernel):
    """exp(-||x - y||^2 / (2 l^2)); length_scale may be one value per feature. variance scales the kernel."""
    _hyper = ('length_scale',)

    def __init__(self, length_scale=1.0, length_scale_bounds=(1e-5, 1e5), variance=1.0):
        self.length_scale = length_scale
        self.length_scale_bounds = length_scale_bounds
        self.variance = variance

    def _mat(self, A, B=None):
        As = _scaled(A, self.length_scale)
        Bs = None if B is None else _scaled(B, self.length_scale)
        K = _kern(As, Bs, 0)
        if self.variance != 1.0:
            K = _K.ewise(K, None, len(K) // 8, 2, float(self.variance))
        return _d(K)

    def _diag(self, A):
        return _array.array('d', [float(self.variance)] * A.n)


class Matern(Kernel):
    _hyper = ('length_scale',)

    def __init__(self, length_scale=1.0, length_scale_bounds=(1e-5, 1e5), nu=1.5):
        self.length_scale = length_scale
        self.length_scale_bounds = length_scale_bounds
        self.nu = nu

    def _mat(self, A, B=None):
        if self.nu not in (0.5, 1.5, 2.5, math.inf, float('inf')):
            raise NotImplementedError('Matern supports nu in {0.5, 1.5, 2.5, inf}.')
        As = _scaled(A, self.length_scale)
        Bs = None if B is None else _scaled(B, self.length_scale)
        return _d(_kern(As, Bs, 0) if math.isinf(self.nu) else _kern(As, Bs, 1, self.nu))

    def _diag(self, A):
        return _array.array('d', [1.0] * A.n)


class RationalQuadratic(Kernel):
    _hyper = ('length_scale', 'alpha')

    def __init__(self, length_scale=1.0, alpha=1.0, length_scale_bounds=(1e-5, 1e5), alpha_bounds=(1e-5, 1e5)):
        self.length_scale = length_scale
        self.alpha = alpha
        self.length_scale_bounds = length_scale_bounds
        self.alpha_bounds = alpha_bounds

    def _mat(self, A, B=None):
        As = _scaled(A, self.length_scale)
        Bs = None if B is None else _scaled(B, self.length_scale)
        return _d(_kern(As, Bs, 3, self.alpha))

    def _diag(self, A):
        return _array.array('d', [1.0] * A.n)


class ExpSineSquared(Kernel):
    _hyper = ('length_scale', 'periodicity')

    def __init__(self, length_scale=1.0, periodicity=1.0, length_scale_bounds=(1e-5, 1e5), periodicity_bounds=(1e-5, 1e5)):
        self.length_scale = length_scale
        self.periodicity = periodicity
        self.length_scale_bounds = length_scale_bounds
        self.periodicity_bounds = periodicity_bounds

    def _mat(self, A, B=None):
        return _d(_kern(A, B, 4, self.periodicity, self.length_scale))

    def _diag(self, A):
        return _array.array('d', [1.0] * A.n)


class DotProduct(Kernel):
    _hyper = ('sigma_0',)

    def __init__(self, sigma_0=1.0, sigma_0_bounds=(1e-5, 1e5)):
        self.sigma_0 = sigma_0
        self.sigma_0_bounds = sigma_0_bounds

    def _mat(self, A, B=None):
        return _d(_kern(A, B, 2, self.sigma_0))

    def _diag(self, A):
        f, p = A.flat(), A.p
        return _array.array('d', (sum(f[i * p + j] ** 2 for j in range(p)) + self.sigma_0 ** 2 for i in range(A.n)))

    def is_stationary(self):
        return False


class PolynomialKernel(Kernel):
    """(gamma x.y + coef0)^degree (hyperparameters fixed)."""

    def __init__(self, degree=3, coef0=1.0, gamma=1.0):
        self.degree = degree
        self.coef0 = coef0
        self.gamma = gamma

    def _mat(self, A, B=None):
        return _d(_kern(A, B, 5, self.gamma, self.coef0, self.degree))

    def is_stationary(self):
        return False


class ConstantKernel(Kernel):
    _hyper = ('constant_value',)

    def __init__(self, constant_value=1.0, constant_value_bounds=(1e-5, 1e5)):
        self.constant_value = constant_value
        self.constant_value_bounds = constant_value_bounds

    def _mat(self, A, B=None):
        nb = A.n if B is None else B.n
        return _array.array('d', [float(self.constant_value)]) * (A.n * nb)

    def _diag(self, A):
        return _array.array('d', [float(self.constant_value)] * A.n)


class WhiteKernel(Kernel):
    _hyper = ('noise_level',)

    def __init__(self, noise_level=1.0, noise_level_bounds=(1e-5, 1e5)):
        self.noise_level = noise_level
        self.noise_level_bounds = noise_level_bounds

    def _mat(self, A, B=None):
        if B is None:
            return _d(_K.ewise(_array.array('d', [0.0]) * (A.n * A.n), None, A.n, 3, float(self.noise_level)))
        return _array.array('d', [0.0]) * (A.n * B.n)

    def _diag(self, A):
        return _array.array('d', [float(self.noise_level)] * A.n)


class _Pair(Kernel):
    _op = 0

    def __init__(self, k1, k2):
        self.k1 = k1
        self.k2 = k2

    @property
    def theta(self):
        return self.k1.theta + self.k2.theta

    @property
    def bounds(self):
        return self.k1.bounds + self.k2.bounds

    def _set_theta(self, theta, start=0):
        return self.k2._set_theta(theta, self.k1._set_theta(theta, start))

    def _mat(self, A, B=None):
        a, b = self.k1._mat(A, B), self.k2._mat(A, B)
        return _d(_K.ewise(a, b, len(a), self._op, 0.0))

    def _diag(self, A):
        a, b = self.k1._diag(A), self.k2._diag(A)
        return _array.array('d', (x + y if self._op == 0 else x * y for x, y in zip(a, b)))

    def is_stationary(self):
        return self.k1.is_stationary() and self.k2.is_stationary()

    def __repr__(self):
        return f'{self.k1!r} {"+" if self._op == 0 else "*"} {self.k2!r}'


class Sum(_Pair):
    _op = 0


class Product(_Pair):
    _op = 1


def _default_kernel():
    """Classifier default (scikit-learn): 1.0 * RBF(1.0), both fixed."""
    return Product(ConstantKernel(1.0, 'fixed'), RBF(1.0, 'fixed'))


def _default_regression_kernel():
    """Regressor default (scikit-learn >= 1.6): C() * RBF() with fitted hyperparameters."""
    return Product(ConstantKernel(1.0), RBF(1.0))


# backward-compatible names
RBFKernel = RBF
MaternKernel = Matern
LinearKernel = DotProduct
C = ConstantKernel


class PeriodicKernel(ExpSineSquared):
    """ExpSineSquared with the older vectorphile argument names (period, variance)."""

    def __init__(self, length_scale=1.0, periodicity=1.0, period=None, variance=1.0,
                 length_scale_bounds=(1e-5, 1e5), periodicity_bounds=(1e-5, 1e5)):
        super().__init__(length_scale, period if period is not None else periodicity, length_scale_bounds, periodicity_bounds)
        self.period = period
        self.variance = variance

    def _mat(self, A, B=None):
        K = super()._mat(A, B)
        return K if self.variance == 1.0 else _d(_K.ewise(K, None, len(K), 2, float(self.variance)))

    def _diag(self, A):
        return _array.array('d', [float(self.variance)] * A.n)


class kernels:
    """scikit-learn style namespace: from vectorphile.ml.gaussian_process import kernels; kernels.RBF(...)."""
    RBF = RBF; Matern = Matern; RationalQuadratic = RationalQuadratic; ExpSineSquared = ExpSineSquared
    DotProduct = DotProduct; ConstantKernel = ConstantKernel; WhiteKernel = WhiteKernel; Sum = Sum; Product = Product
    PolynomialKernel = PolynomialKernel; Kernel = Kernel


# ======================================================================= optimiser
def _lbfgsb(fg, x0, bounds, m=10, max_iter=200, pgtol=1e-5, factr=1e7):
    """Minimise f over a box with projected L-BFGS and a backtracking Armijo search. fg(x) -> (f, grad)."""
    eps = 2.2e-16
    lo = [b[0] for b in bounds]; hi = [b[1] for b in bounds]
    clip = lambda x: [min(max(v, l), u) for v, l, u in zip(x, lo, hi)]
    x = clip(list(x0))
    f, g = fg(x)
    if not math.isfinite(f):
        return x, f
    S, Y = [], []
    for it in range(max_iter):
        free = [not ((xi <= l and gi > 0) or (xi >= u and gi < 0)) for xi, gi, l, u in zip(x, g, lo, hi)]
        pg = [gi if fr else 0.0 for gi, fr in zip(g, free)]
        if max(abs(v) for v in pg) < pgtol:
            break
        q = list(pg); al = []
        for s_, y_ in reversed(list(zip(S, Y))):
            rho = 1.0 / sum(a * b for a, b in zip(y_, s_))
            a_ = rho * sum(a * b for a, b in zip(s_, q)); al.append((a_, rho, s_, y_))
            q = [qi - a_ * yi for qi, yi in zip(q, y_)]
        if S:
            gam = sum(a * b for a, b in zip(S[-1], Y[-1])) / sum(b * b for b in Y[-1])
            q = [gam * v for v in q]
        else:
            nrm = math.sqrt(sum(v * v for v in pg)) or 1.0
            q = [v / nrm for v in q]
        for a_, rho, s_, y_ in reversed(al):
            b_ = rho * sum(a * b for a, b in zip(y_, q))
            q = [qi + (a_ - b_) * si for qi, si in zip(q, s_)]
        d = [-v if fr else 0.0 for v, fr in zip(q, free)]
        if sum(a * b for a, b in zip(d, g)) >= 0:
            d = [-v for v in pg]; S, Y = [], []
        t, xn, fn, gn = 1.0, None, math.inf, None
        for _ in range(40):
            xn = clip([xi + t * di for xi, di in zip(x, d)])
            fn, gn = fg(xn)
            if math.isfinite(fn) and fn <= f + 1e-4 * sum(gi * (a - b) for gi, a, b in zip(g, xn, x)):
                break
            t *= 0.5
        else:
            break
        s_ = [a - b for a, b in zip(xn, x)]; y_ = [a - b for a, b in zip(gn, g)]
        if sum(a * b for a, b in zip(s_, y_)) > 1e-10:
            S.append(s_); Y.append(y_)
            if len(S) > m:
                S.pop(0); Y.pop(0)
        done = (f - fn) <= factr * eps * max(abs(f), abs(fn), 1.0)
        x, f, g = xn, fn, gn
        if done:
            break
    return x, f


def _optimise(kernel, objective, optimizer, n_restarts, random_state):
    """Maximise objective(kernel, grad=True) -> (value, gradient wrt theta) over the kernel's free hyperparameters,
    from the current theta plus n_restarts random starts (log-uniform in the bounds). Returns the best kernel."""
    theta0 = kernel.theta
    if optimizer is None or not theta0:
        return kernel
    bounds = kernel.bounds

    def neg(theta, eval_gradient=True):
        try:
            v, g = objective(kernel.clone_with_theta(theta))
        except ValueError:
            return (math.inf, [0.0] * len(theta)) if eval_gradient else math.inf
        return (-v, [-x for x in g]) if eval_gradient else -v
    starts = [theta0]
    rng = random_state if isinstance(random_state, _random.Random) else _random.Random(random_state)
    for _ in range(n_restarts):
        starts.append([rng.uniform(lo, hi) for lo, hi in bounds])
    best_theta, best_val = theta0, math.inf
    for st in starts:
        th, val = optimizer(neg, st, bounds) if callable(optimizer) else _lbfgsb(neg, st, bounds)
        if val < best_val:
            best_theta, best_val = list(th), val
    return kernel.clone_with_theta(best_theta)


# ======================================================================= regression
class GaussianProcessRegressor(BaseEstimator):
    def __init__(self, kernel=None, alpha=1e-10, optimizer='fmin_l_bfgs_b', n_restarts_optimizer=0, normalize_y=False,
                 copy_X_train=True, n_targets=None, random_state=None, noise=None):
        self.kernel = kernel
        self.alpha = alpha
        self.optimizer = optimizer
        self.n_restarts_optimizer = n_restarts_optimizer
        self.normalize_y = normalize_y
        self.copy_X_train = copy_X_train
        self.n_targets = n_targets
        self.random_state = random_state
        self.noise = noise

    def _noise(self, n):
        a = self.noise if self.noise is not None else self.alpha
        if isinstance(a, (list, tuple)) or hasattr(a, 'tolist'):
            a = [float(v) for v in (a.tolist() if hasattr(a, 'tolist') else a)]
            if len(a) != n:
                raise ValueError('alpha must be a scalar or one value per training row.')
            return a
        return float(a)

    def _factor(self, kernel, grad=False):
        """(L, alpha vector, log marginal likelihood[, gradient]) for a kernel on the training data."""
        n = self._X.n
        K = kernel._mat(self._X)
        a = self._noise(n)
        K = _K.ewise(K, _array.array('d', a), n, 4, 0.0) if isinstance(a, list) else _K.ewise(K, None, n, 3, a)
        L = _K.cholesky(K, n)
        y = self._yt
        v = _K.trsolve(L, n, y, 1, 0)
        alpha = _K.trsolve(L, n, v, 1, 1)
        Ld, al = _d(L), _d(alpha)
        lml = -0.5 * sum(a * b for a, b in zip(y, al)) - sum(math.log(Ld[i * n + i]) for i in range(n)) - 0.5 * n * math.log(2 * math.pi)
        if not grad:
            return L, alpha, lml
        eye = _K.ewise(_array.array('d', [0.0]) * (n * n), None, n, 3, 1.0)
        Kinv = _K.trsolve(L, n, _K.trsolve(L, n, eye, n, 0), n, 1)
        W = _K.outer_sub(alpha, Kinv, n)                       # alpha alpha^T - K^-1
        g = [0.5 * _K.vdot(W, dK, n * n) for dK in kernel._gradient(self._X)]
        return L, alpha, lml, g

    def fit(self, X, y):
        self._X = Matrix(X).copy()
        n = self._X.n
        yl = [float(v) for v in _vector(y, n)]
        if self.normalize_y:
            mu = sum(yl) / n
            sd = math.sqrt(sum((v - mu) ** 2 for v in yl) / n) or 1.0
        else:
            mu, sd = 0.0, 1.0
        self._y_train_mean, self._y_train_std = mu, sd
        self._yt = _array.array('d', ((v - mu) / sd for v in yl))
        base = _copy.deepcopy(self.kernel) if self.kernel is not None else _default_regression_kernel()
        opt = None if self.optimizer is None else (self.optimizer if callable(self.optimizer) else 'lbfgs')
        self.kernel_ = _optimise(base, lambda k: self._factor(k, True)[2:], opt, self.n_restarts_optimizer, self.random_state)
        self.L_, self.alpha_, self.log_marginal_likelihood_value_ = self._factor(self.kernel_)
        self.n_features_in_ = self._X.p
        self.X_train_, self.y_train_ = self._X, yl
        return self

    def log_marginal_likelihood(self, theta=None, eval_gradient=False, clone_kernel=True):
        if theta is None:
            return self.log_marginal_likelihood_value_
        return self._factor(self.kernel_.clone_with_theta(theta))[2]

    def predict(self, X, return_std=False, return_cov=False):
        if not hasattr(self, 'kernel_'):  # unfitted: GP prior
            k = self.kernel if self.kernel is not None else _default_regression_kernel()
            Q = _as_matrix(X)
            mean = [0.0] * Q.n
            if return_cov:
                return mean, k(Q)
            return (mean, [math.sqrt(v) for v in k.diag(Q)]) if return_std else mean
        Q = _as_matrix(X)
        if Q.p != self._X.p:
            raise ValueError(f'X has {Q.p} features, the model was fitted with {self._X.p}.')
        n, m = self._X.n, Q.n
        Ks = self.kernel_._mat(Q, self._X)                          # m x n
        mean = _d(_K.matvec(Ks, m, n, self.alpha_))
        mu, sd = self._y_train_mean, self._y_train_std
        mean_l = [v * sd + mu for v in mean]
        if not (return_std or return_cov):
            return mean_l
        V = _K.trsolve(self.L_, n, _K.transpose(Ks, m, n, None), m, 0)   # n x m
        if return_cov:
            kss = self.kernel_._mat(Q)
            cov = _d(_K.ewise(kss, _d(_K.ewise(_K.gram(V, n, m), None, m * m, 2, -1.0)), m * m, 0, 0.0))
            return mean_l, [[v * sd * sd for v in r] for r in _rows(cov, m, m)]
        var = _d(_K.colsumsq(V, n, m))
        diag = self.kernel_._diag(Q)
        std = [math.sqrt(max(d - v, 0.0)) * sd for d, v in zip(diag, var)]
        return mean_l, std

    def sample_y(self, X, n_samples=1, random_state=0):
        mean, cov = self.predict(X, return_cov=True)
        m = len(mean)
        flat = _array.array('d', (v for r in cov for v in r))
        L = _d(_K.cholesky(_K.ewise(flat, None, m, 3, 1e-10 * max(1.0, max(abs(v) for v in flat))), m))
        rng = random_state if isinstance(random_state, _random.Random) else _random.Random(random_state)
        out = []
        for _ in range(n_samples):
            z = [rng.gauss(0, 1) for _ in range(m)]
            out.append([mean[i] + sum(L[i * m + j] * z[j] for j in range(i + 1)) for i in range(m)])
        return [list(col) for col in zip(*out)]

    def score(self, X, y, sample_weight=None):
        return r2(self.predict(X), y, sample_weight)


# ======================================================================= classification
_LAMBDAS = (0.41, 0.4, 0.37, 0.44, 0.39)
_COEFS = (-1854.8214151, 3516.89893646, 221.29346712, 128.12323805, -2010.49422654)


class _BinaryLaplaceGPC:
    def __init__(self, kernel, optimizer, n_restarts, max_iter, random_state):
        self.kernel, self.optimizer, self.n_restarts, self.max_iter, self.random_state = kernel, optimizer, n_restarts, max_iter, random_state

    def _mode(self, kernel):
        n = self.X.n
        return _K.laplace(kernel._mat(self.X), self.y, n, int(self.max_iter), 1e-10)

    def _lml_grad(self, kernel):
        """Laplace log marginal likelihood and its gradient (Rasmussen & Williams, Algorithm 5.1)."""
        n = self.X.n
        K = kernel._mat(self.X)
        f, pi, sw, L, lml, _ = _K.laplace(K, self.y, n, int(self.max_iter), 1e-10)
        pi, swd = _d(pi), _d(sw)
        a = _array.array('d', (yi - p for yi, p in zip(self.y, pi)))
        diag_sw = _K.ewise(_array.array('d', [0.0]) * (n * n), sw, n, 4, 0.0)
        R = _K.rowscale(_K.trsolve(L, n, _K.trsolve(L, n, diag_sw, n, 0), n, 1), n, n, sw)   # W^1/2 B^-1 W^1/2
        Cm = _K.trsolve(L, n, _K.rowscale(K, n, n, sw), n, 0)                                 # L \ (W^1/2 K)
        cs = _d(_K.colsumsq(Cm, n, n))
        Kd = _d(K)
        s2 = _array.array('d', (-0.5 * (Kd[i * n + i] - cs[i]) * (p * (1 - p) * (1 - 2 * p)) for i, p in enumerate(pi)))
        grads = []
        for dK in kernel._gradient(self.X):
            b = _K.matvec(dK, n, n, a)
            s1 = 0.5 * _K.vdot(a, b, n) - 0.5 * _K.vdot(R, dK, n * n)
            Rb = _K.matvec(R, n, n, b)
            KRb = _d(_K.matvec(K, n, n, Rb))
            bd = _d(b)
            grads.append(s1 + sum(s2[i] * (bd[i] - KRb[i]) for i in range(n)))
        return lml, grads

    def fit(self, X, y01):
        self.X, self.y = X, _array.array('d', y01)
        self.kernel_ = _optimise(self.kernel, self._lml_grad, self.optimizer, self.n_restarts, self.random_state)
        f, pi, sw, L, lml, _ = self._mode(self.kernel_)
        self.pi_, self.W_sr_, self.L_, self.lml_ = _d(pi), sw, L, lml
        self.resid = _array.array('d', (a - b for a, b in zip(self.y, self.pi_)))
        return self

    def latent(self, Q):
        """Posterior mean of the latent function (the MAP decision value)."""
        n, m = self.X.n, Q.n
        return _d(_K.matvec(self.kernel_._mat(Q, self.X), m, n, self.resid))

    def proba(self, Q):
        n, m = self.X.n, Q.n
        Ks = self.kernel_._mat(Q, self.X)                                   # m x n
        f_star = _d(_K.matvec(Ks, m, n, self.resid))
        v = _K.trsolve(self.L_, n, _K.transpose(Ks, m, n, self.W_sr_), m, 0)  # n x m
        var = _d(_K.colsumsq(v, n, m))
        kss = self.kernel_._diag(Q)
        out = []
        for fs, d, vv in zip(f_star, kss, var):
            var_f = max(d - vv, 1e-12)
            alpha = 1.0 / (2.0 * var_f)
            s = 0.5 * sum(_COEFS)
            for lam, c in zip(_LAMBDAS, _COEFS):
                gamma = lam * fs
                integral = math.sqrt(math.pi / alpha) * math.erf(gamma * math.sqrt(alpha / (alpha + lam * lam))) / (2 * math.sqrt(var_f * 2 * math.pi))
                s += c * integral
            out.append(min(max(s, 0.0), 1.0))
        return out


class GaussianProcessClassifier(BaseEstimator):
    def __init__(self, kernel=None, optimizer='fmin_l_bfgs_b', n_restarts_optimizer=0, max_iter_predict=100,
                 warm_start=False, copy_X_train=True, random_state=None, multi_class='one_vs_rest', n_jobs=None):
        self.kernel = kernel
        self.optimizer = optimizer
        self.n_restarts_optimizer = n_restarts_optimizer
        self.max_iter_predict = max_iter_predict
        self.warm_start = warm_start
        self.copy_X_train = copy_X_train
        self.random_state = random_state
        self.multi_class = multi_class
        self.n_jobs = n_jobs

    def fit(self, X, y):
        M = Matrix(X).copy()
        yl = _vector(y, M.n)
        self.classes_ = sorted(set(yl), key=lambda v: (str(type(v)), v))
        K = len(self.classes_)
        if K < 2:
            raise ValueError('GaussianProcessClassifier needs at least two classes.')
        if self.multi_class != 'one_vs_rest' and K > 2:
            raise ValueError("Only multi_class='one_vs_rest' is supported.")
        opt = None if self.optimizer is None else (self.optimizer if callable(self.optimizer) else 'lbfgs')
        base = self.kernel if self.kernel is not None else _default_kernel()
        targets = [self.classes_[1]] if K == 2 else self.classes_
        self.estimators_ = []
        for c in targets:
            est = _BinaryLaplaceGPC(_copy.deepcopy(base), opt, self.n_restarts_optimizer, self.max_iter_predict, self.random_state)
            self.estimators_.append(est.fit(M, [1.0 if v == c else 0.0 for v in yl]))
        self.kernel_ = self.estimators_[0].kernel_ if K == 2 else [e.kernel_ for e in self.estimators_]
        self.log_marginal_likelihood_value_ = (self.estimators_[0].lml_ if K == 2
                                               else sum(e.lml_ for e in self.estimators_) / K)
        self.n_features_in_ = M.p
        self._p = M.p
        return self

    def predict_proba(self, X):
        if not hasattr(self, 'estimators_'):
            raise RuntimeError('GaussianProcessClassifier is not fitted yet; call fit() first.')
        Q = _as_matrix(X)
        if Q.p != self._p:
            raise ValueError(f'X has {Q.p} features, the model was fitted with {self._p}.')
        if len(self.classes_) == 2:
            return [[1 - p, p] for p in self.estimators_[0].proba(Q)]
        cols = [e.proba(Q) for e in self.estimators_]
        out = []
        for r in zip(*cols):
            s = sum(r)
            out.append([v / s for v in r] if s > 0 else [1.0 / len(r)] * len(r))
        return out

    def predict(self, X):
        if len(getattr(self, 'classes_', ())) == 2:   # binary: sign of the latent mean, as scikit-learn
            Q = _as_matrix(X)
            return [self.classes_[1] if f > 0 else self.classes_[0] for f in self.estimators_[0].latent(Q)]
        return [self.classes_[max(range(len(r)), key=r.__getitem__)] for r in self.predict_proba(X)]

    def log_marginal_likelihood(self, theta=None, eval_gradient=False, clone_kernel=True):
        if theta is None:
            return self.log_marginal_likelihood_value_
        est = self.estimators_[0]
        return est._mode(est.kernel_.clone_with_theta(theta))[4]

    def score(self, X, y, sample_weight=None):
        return accuracy(self.predict(X), y, sample_weight)


# ======================================================================= Bayesian optimisation
class BayesianOptimization:
    """Maximise a black-box function with a GP surrogate (Matern 2.5, fitted hyperparameters) and Expected Improvement."""

    def __init__(self, f, pbounds, random_state=None, verbose=0, n_candidates=2000):
        self.f = f
        self.pbounds = pbounds
        self.random_state = random_state
        self.verbose = verbose
        self.n_candidates = n_candidates
        self._X, self._y = [], []
        self.res = []

    def _gp(self):
        return GaussianProcessRegressor(kernel=ConstantKernel(1.0) * Matern(1.0, nu=2.5) + WhiteKernel(1e-4, (1e-9, 1e-1)),
                                        alpha=1e-8, normalize_y=True, n_restarts_optimizer=2, random_state=0)

    def maximize(self, init_points=5, n_iter=25):
        rng = _random.Random(self.random_state)
        keys = list(self.pbounds)
        bounds = [self.pbounds[k] for k in keys]
        span = [hi - lo for lo, hi in bounds]
        unit = lambda x: [(v - lo) / s if s else 0.0 for v, (lo, _), s in zip(x, bounds, span)]

        def probe(x):
            params = {k: v for k, v in zip(keys, x)}
            val = float(self.f(**params))
            self._X.append(list(x)); self._y.append(val)
            self.res.append({'target': val, 'params': params})
            if self.verbose:
                print(f'{len(self._y):4d}  target={val:.6g}  {params}')

        for _ in range(init_points):
            probe([rng.uniform(lo, hi) for lo, hi in bounds])
        for _ in range(n_iter):
            gp = self._gp().fit([unit(x) for x in self._X], self._y)
            best = max(self._y)
            cands = [[rng.uniform(lo, hi) for lo, hi in bounds] for _ in range(self.n_candidates)]
            mu, sd = gp.predict([unit(x) for x in cands], return_std=True)
            best_ei, best_x = -math.inf, cands[0]
            for x, m, s in zip(cands, mu, sd):
                if s <= 1e-12:
                    ei = max(m - best, 0.0)
                else:
                    z = (m - best) / s
                    ei = (m - best) * 0.5 * (1 + math.erf(z / math.sqrt(2))) + s * math.exp(-z * z / 2) / math.sqrt(2 * math.pi)
                if ei > best_ei:
                    best_ei, best_x = ei, x
            probe(best_x)
        i = max(range(len(self._y)), key=self._y.__getitem__)
        self.max = {'target': self._y[i], 'params': {k: self._X[i][j] for j, k in enumerate(keys)}}
        return self


__all__ = ['GaussianProcessRegressor', 'GaussianProcessClassifier', 'BayesianOptimization', 'kernels', 'Kernel',
           'RBF', 'Matern', 'RationalQuadratic', 'ExpSineSquared', 'DotProduct', 'ConstantKernel', 'WhiteKernel',
           'PolynomialKernel', 'Sum', 'Product', 'RBFKernel', 'MaternKernel', 'PeriodicKernel', 'LinearKernel']
