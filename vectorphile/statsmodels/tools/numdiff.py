"""Derivatives by finite differences (statsmodels.tools.numdiff)"""
import vectorphile.numpy as np

EPS = 2.220446049250313e-16
_STEP = {1: EPS ** (1.0 / 2), 2: EPS ** (1.0 / 3), 3: EPS ** (1.0 / 4), 4: EPS ** (1.0 / 4)}


def _get_epsilon(x, s, epsilon, n):
    if epsilon is None: return _STEP[s] * np.maximum(np.abs(x), 0.1)
    h = np.asarray(epsilon, dtype='float64')
    return np.full((n,), float(h)) if h.ndim == 0 else h


def approx_fprime(x, f, epsilon=None, args=(), kwargs=None, centered=False):
    """The gradient (or Jacobian, one column per parameter) of f at x"""
    x = np.asarray(x, dtype='float64').reshape(-1); n = x.shape[0]; kwargs = kwargs or {}
    f0 = np.asarray(f(x, *args, **kwargs), dtype='float64'); cols = []
    eps = _get_epsilon(x, 3 if centered else 2, epsilon, n).tolist()
    for k in range(n):
        e = np.zeros(n); e[k] = eps[k]
        if centered: cols.append((np.asarray(f(x + e / 2, *args, **kwargs), dtype='float64') - np.asarray(f(x - e / 2, *args, **kwargs), dtype='float64')) / eps[k])
        else: cols.append((np.asarray(f(x + e, *args, **kwargs), dtype='float64') - f0) / eps[k])
    out = np.stack([c.reshape(-1) for c in cols], axis=-1)
    return out[0] if f0.ndim == 0 else out


def approx_fprime_cs(x, f, epsilon=None, args=(), kwargs=None):
    """The same by central differences: vectorphile's functions are not all defined for complex steps"""
    return approx_fprime(x, f, None, args, kwargs, centered=True)


def approx_hess(x, f, epsilon=None, args=(), kwargs=None, return_grad=False):
    """The Hessian of f at x by central differences (statsmodels' approx_hess3)"""
    x = np.asarray(x, dtype='float64').reshape(-1); n = x.shape[0]; kwargs = kwargs or {}
    h = _get_epsilon(x, 4, epsilon, n).tolist(); hess = np.zeros((n, n))
    ee = [np.zeros(n) for _ in range(n)]
    for i in range(n): ee[i][i] = h[i]
    call = lambda v: float(f(v, *args, **kwargs))       # noqa: E731
    for i in range(n):
        for j in range(i, n):
            value = (call(x + ee[i] + ee[j]) - call(x + ee[i] - ee[j]) - (call(x - ee[i] + ee[j]) - call(x - ee[i] - ee[j]))) / (4.0 * h[i] * h[j])
            hess[i, j] = value; hess[j, i] = value
    return hess


approx_hess3 = approx_hess
approx_hess_cs = approx_hess
approx_hess1 = approx_hess
approx_hess2 = approx_hess
