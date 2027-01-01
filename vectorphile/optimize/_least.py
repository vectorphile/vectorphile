"""Least squares, curve fitting and systems of equations"""
from __future__ import annotations
import inspect
import math
import warnings

import vectorphile.numpy as np
from vectorphile.optimize._common import EPS, OptimizeResult, OptimizeWarning, amax, bounds_of, clip, inf, jacobian, mat, norm, tup, vec

_LOSS = {'linear': None,
         'huber': lambda z: (np.where(z <= 1, z, 2 * np.sqrt(z) - 1), np.where(z <= 1, 1.0, 1 / np.sqrt(np.maximum(z, 1e-300))), np.where(z <= 1, 0.0, -0.5 * np.maximum(z, 1e-300) ** -1.5)),
         'soft_l1': lambda z: (2 * (np.sqrt(1 + z) - 1), (1 + z) ** -0.5, -0.5 * (1 + z) ** -1.5),
         'cauchy': lambda z: (np.log1p(z), 1 / (1 + z), -1 / (1 + z) ** 2),
         'arctan': lambda z: (np.arctan(z), 1 / (1 + z ** 2), -2 * z / (1 + z ** 2) ** 2)}
_MSG = {0: 'The maximum number of function evaluations is exceeded.', 1: '`gtol` termination condition is satisfied.', 2: '`ftol` termination condition is satisfied.', 3: '`xtol` termination condition is satisfied.', 4: 'Both `ftol` and `xtol` termination conditions are satisfied.'}


def least_squares(fun, x0, jac='2-point', bounds=(-inf, inf), method='trf', ftol=1e-8, xtol=1e-8, gtol=1e-8, x_scale=None, loss='linear', f_scale=1.0, diff_step=None, tr_solver=None, tr_options=None, jac_sparsity=None, max_nfev=None, verbose=0, args=(), kwargs=None, callback=None, workers=None):
    """Minimise 0.5 sum(loss(fun(x)^2)) within bounds, by Levenberg-Marquardt steps in the free variables (all three `method` names use it)"""
    if method not in ('trf', 'dogbox', 'lm'): raise ValueError("`method` must be 'trf', 'dogbox' or 'lm'.")
    x = vec(x0); n = x.size; b = bounds_of(bounds if not isinstance(bounds, tuple) else tuple(np.broadcast_to(np.asarray(v, dtype='float64'), (n,)) for v in bounds), n) if not (isinstance(bounds, tuple) and len(bounds) == 2) else tuple(np.broadcast_to(np.asarray(v, dtype='float64'), (n,)).copy() for v in bounds)
    if b is not None and bool((b[0] >= b[1]).any()): raise ValueError('Each lower bound must be strictly less than each upper bound.')
    if b is not None and bool(((x < b[0]) | (x > b[1])).any()): raise ValueError('`x0` is infeasible.')
    if b is not None and not bool((np.isfinite(b[0]) | np.isfinite(b[1])).any()): b = None
    if not callable(loss) and loss not in _LOSS: raise ValueError(f'`loss` must be one of {tuple(_LOSS)} or a callable.')
    kw = kwargs or {}; args = tup(args); cnt = [0, 0]
    def F(v): cnt[0] += 1; return vec(fun(v.copy(), *args, **kw))
    rho = loss if callable(loss) else _LOSS[loss]; c2 = f_scale ** 2
    def J(v, r):
        cnt[1] += 1
        if callable(jac): return mat(jac(v.copy(), *args, **kw))
        k = cnt[0]; h = None if diff_step is None else np.asarray(diff_step) * np.maximum(np.abs(v), 1e-300); o = jacobian(F, v, r, jac, h, b); cnt[0] = k; return o
    def cost(r): return 0.5 * float(r @ r) if rho is None else 0.5 * c2 * float(np.asarray(rho((r / f_scale) ** 2)[0]).sum())
    r = F(x)
    if not bool(np.isfinite(r).all()): raise ValueError('Residuals are not finite in the initial point.')
    if method == 'lm' and r.size < n: raise ValueError("Method 'lm' doesn't work when the number of residuals is less than the number of variables.")
    c = cost(r); A = J(x, r); lam = None; grow = 2.0; status = None; D = x * 0.0; mx = max_nfev or 100 * n * (1 if callable(jac) else 1); fixed = None if x_scale is None or isinstance(x_scale, str) else 1 / np.broadcast_to(np.asarray(x_scale, dtype='float64'), (n,))
    nit = 0
    while status is None:
        rs, As = r, A
        if rho is not None:                                               # weigh the residuals so that Gauss-Newton sees the loss
            z = rho((r / f_scale) ** 2); d1, d2 = np.asarray(z[1]), np.asarray(z[2]); w = np.sqrt(np.maximum(d1 + 2 * d2 * (r / f_scale) ** 2, EPS)); g = A.T @ (d1 * r); rs = r * d1 / w; As = A * w.reshape(-1, 1)
        else: g = A.T @ r
        opt = amax(g) if b is None else amax(clip(x - g, b) - x)
        if opt <= gtol: status = 1; break
        D = fixed if fixed is not None else np.maximum(D, np.sqrt((As * As).sum(axis=0))); Dz = np.where(D > 0, D, 1.0)
        free = np.arange(n) if b is None else np.nonzero(~(((x <= b[0]) & (g > 0)) | ((x >= b[1]) & (g < 0))))[0]
        Af = As if b is None else As[:, free]; Df = Dz if b is None else Dz[free]
        Q, R = np.linalg.qr(Af) if Af.shape[0] > Af.shape[1] else (None, Af); q = Q.T @ rs if Q is not None else rs
        if lam is None: lam = 1e-3 if fixed is None else 1e-3 * float(((As * As).sum(axis=0) / Dz ** 2).max())
        while True:
            if cnt[0] >= mx: status = 0; break
            m = Df.size; s = np.linalg.lstsq(np.concatenate([R, np.diag(Df * math.sqrt(lam))]), np.concatenate([-q, Df * 0.0]), rcond=None)[0]
            p = x * 0.0; p[free] = s; y = clip(x + p, b); p = y - x; fr = F(y); cn = cost(fr) if bool(np.isfinite(fr).all()) else inf
            Ap = As @ p; pred = -(float(rs @ Ap) + 0.5 * float(Ap @ Ap)); act = c - cn; ratio = act / pred if pred > 0 else -1.0
            small = norm(p * Dz) < xtol * (xtol + norm(x * Dz)); flat = act < ftol * c and ratio > 0.25 or pred <= ftol * c and abs(act) <= ftol * c
            if ratio > 1e-4: lam = max(lam * max(1 / 3, 1 - (2 * min(ratio, 1.0) - 1) ** 3), 1e-15); grow = 2.0; x, r, c = y, fr, cn; A = J(x, r); nit += 1
            else: lam = lam * grow; grow *= 2
            if small and flat: status = 4
            elif flat: status = 2
            elif small or lam > 1e30: status = 3
            if status is not None or ratio > 1e-4: break
    g = A.T @ (r if rho is None else np.asarray(rho((r / f_scale) ** 2)[1]) * r); mask = x * 0.0
    if b is not None: mask = np.where(x <= b[0], -1, np.where(x >= b[1], 1, 0))
    return OptimizeResult(x=x, cost=c, fun=r, jac=A, grad=g, optimality=amax(g) if b is None else amax(clip(x - g, b) - x), active_mask=mask.astype('int64'), nfev=cnt[0], njev=cnt[1], status=status, message=_MSG[status], success=status > 0)


def _covariance(J):
    s = np.linalg.svd(J, full_matrices=False); keep = s[1] > EPS * max(J.shape) * float(s[1][0]) if s[1].size else s[1]
    k = int(np.asarray(keep).sum()); V = s[2][:k]; return (V.T / s[1][:k] ** 2) @ V, k == J.shape[1]


def leastsq(func, x0, args=(), Dfun=None, full_output=False, col_deriv=False, ftol=1.49012e-8, xtol=1.49012e-8, gtol=0.0, maxfev=0, epsfcn=None, factor=100, diag=None):
    j = '2-point' if Dfun is None else (lambda x, *a: mat(Dfun(x, *a)).T) if col_deriv else Dfun; r = least_squares(func, x0, j, method='lm', ftol=ftol, xtol=xtol, gtol=max(gtol, 1e-300), max_nfev=maxfev or None, args=args); ier = r.status if 1 <= r.status <= 3 else 5 if r.status == 0 else 3
    if not full_output: return r.x, ier
    C, ok = _covariance(r.jac); return r.x, C if ok else None, {'fvec': r.fun, 'nfev': r.nfev}, r.message, ier


def curve_fit(f, xdata, ydata, p0=None, sigma=None, absolute_sigma=False, check_finite=None, bounds=(-inf, inf), method=None, jac=None, *, full_output=False, nan_policy=None, **kw):
    """Fit f(x, *parameters) to data: the parameters and their covariance"""
    y = vec(ydata); x = xdata if hasattr(xdata, 'dtype') and not hasattr(xdata, 'requires_grad') else np.asarray(vec(xdata) if hasattr(xdata, 'requires_grad') else xdata, dtype='float64') if not callable(getattr(xdata, 'keys', None)) else xdata
    if nan_policy == 'omit':
        ok = ~(np.isnan(y) | (np.isnan(x) if x.ndim == 1 else np.isnan(x).any(axis=0))); y = y[ok]; x = x[..., ok]
    if p0 is None:
        n = len([p for p in inspect.signature(f).parameters.values() if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]) - 1
        if n < 1: raise ValueError('Unable to determine number of fit parameters.')
        B = bounds_of(bounds, n) if isinstance(bounds, tuple) is False else tuple(np.broadcast_to(np.asarray(v, dtype='float64'), (n,)) for v in bounds)
        p0 = [1.0 if l == -inf and u == inf else (l + u) / 2 if l > -inf and u < inf else l + 1 if l > -inf else u - 1 for l, u in zip(B[0].tolist(), B[1].tolist())]
    p0 = vec(p0); n = p0.size; W = None
    if sigma is not None:
        s = np.asarray(sigma, dtype='float64'); W = (lambda r: (r.T / s).T) if s.ndim < 2 else None
        if W is None: L = np.linalg.cholesky(s); W = lambda r: np.linalg.solve(L, r)
    w = W or (lambda r: r); g = lambda p: w(vec(f(x, *p.tolist())) - y)
    J = (lambda p: w(mat(jac(x, *p.tolist())))) if callable(jac) else jac or '2-point'
    if 'maxfev' in kw: kw['max_nfev'] = kw.pop('maxfev')
    bounded = isinstance(bounds, tuple) and any(bool(np.isfinite(np.asarray(v, dtype='float64')).any()) for v in bounds) or not isinstance(bounds, tuple)
    if y.size < n and not bounded: raise TypeError(f'Improper input: func input vector length N={n} must not exceed func output vector length M={y.size}')
    r = least_squares(g, p0, J, bounds, method or 'trf', **{'ftol': 1.49e-8, 'xtol': 1.49e-8, 'max_nfev': 200 * (n + 1), **kw})
    if not r.success: raise RuntimeError('Optimal parameters not found: ' + r.message)
    jc = r.jac if callable(jac) else jacobian(g, r.x, r.fun, '3-point', None, tuple(np.broadcast_to(np.asarray(v, dtype='float64'), (n,)) for v in bounds) if bounded and isinstance(bounds, tuple) else None)
    C, ok = _covariance(jc)
    if not absolute_sigma:
        if y.size > n: C = C * (2 * r.cost / (y.size - n))
        else: ok = False
    if not ok: C = C * 0.0 + inf; warnings.warn('Covariance of the parameters could not be estimated', OptimizeWarning, stacklevel=2)
    return (r.x, C, {'nfev': r.nfev, 'fvec': r.fun}, r.message, r.status) if full_output else (r.x, C)


def _boxed(A, b, l, u, tol, maxiter):
    """Active-set least squares within bounds (Lawson & Hanson; Stark & Parker): x, sweeps, finished"""
    n = A.shape[1]; L, U = l.tolist(), u.tolist(); x = np.asarray([p if p > -inf else q if q < inf else 0.0 for p, q in zip(L, U)]); free = {i for i in range(n) if L[i] == -inf and U[i] == inf}; k = 0; first = bool(free); last = None
    while True:
        if not first:
            g = (A.T @ (b - A @ x)).tolist(); X = x.tolist(); best, j = tol, None
            for i in range(n):
                if i in free or L[i] == U[i] or i == last: continue
                v = g[i] if X[i] <= L[i] else -g[i]
                if v > best: best, j = v, i
            if j is None: return x, k, True
            free.add(j); last = None
        else: j = None; first = False
        while free:
            k += 1
            if k > maxiter: return x, k, False
            F = sorted(free); at = np.asarray(F, dtype='int64'); z = x.copy(); z[at] = 0.0; s = np.linalg.lstsq(A[:, at], b - A @ z, rcond=None)[0].tolist(); X = x.tolist(); t, hit = 1.0, None
            if j is not None and len(F) and (s[F.index(j)] - X[j]) * (1 if X[j] <= L[j] else -1) <= 0 and X[j] in (L[j], U[j]): free.discard(j); last = j; break      # rounding: this variable cannot move after all
            for i, v in zip(F, s):
                e = L[i] if v < L[i] else U[i] if v > U[i] else None
                if e is not None and v != X[i]:
                    q = (e - X[i]) / (v - X[i])
                    if q < t or hit is None: t, hit = min(q, t), (i, e)
            for i, v in zip(F, s): x[i] = X[i] + t * (v - X[i]) if hit else v
            if hit is None: break
            for i, v in zip(F, s):
                if (v < L[i] or v > U[i]) and abs(float(x[i]) - (L[i] if v < L[i] else U[i])) <= 1e-14 * max(1.0, abs(X[i])): x[i] = L[i] if v < L[i] else U[i]; free.discard(i)
            x[hit[0]] = hit[1]; free.discard(hit[0]); j = None


def nnls(A, b, maxiter=None, *, atol=None):
    """min |A x - b| with x >= 0: (x, |A x - b|)"""
    b = vec(b); A = mat(A) if np.ndim(A) == 2 else vec(A).reshape(b.size, -1); n = A.shape[1]
    if A.shape[0] != b.size: raise ValueError(f'Incompatible dimensions. The first dimension of A is {A.shape[0]}, while the shape of b is {tuple(b.shape)}')
    x, _, ok = _boxed(A, b, np.zeros(n), np.zeros(n) + inf, atol if atol is not None else 10 * EPS * max(A.shape) * amax(A) * max(amax(b), 1e-300), maxiter or 30 * n + 30)
    if not ok: raise RuntimeError('Maximum number of iterations reached.')
    return x, norm(A @ x - b)


def lsq_linear(A, b, bounds=(-inf, inf), method='trf', tol=1e-10, lsq_solver=None, lsmr_tol=None, max_iter=None, verbose=0, *, lsmr_maxiter=None):
    """min 0.5 |A x - b|^2 with lb <= x <= ub"""
    A, b = mat(A), vec(b); n = A.shape[1]; l, u = (np.broadcast_to(np.asarray(v, dtype='float64'), (n,)).copy() for v in ((bounds.lb, bounds.ub) if hasattr(bounds, 'lb') else bounds)); free = np.linalg.lstsq(A, b, rcond=None)[0]
    if bool(((free >= l) & (free <= u)).all()): x, k, ok, st = free, 0, True, 3
    else: x, k, ok = _boxed(A, b, l, u, tol * max(1.0, amax(A.T @ b)), max_iter or 30 * n + 30); st = 1 if ok else 0
    r = A @ x - b; g = A.T @ r
    return OptimizeResult(x=x, fun=r, cost=0.5 * float(r @ r), optimality=amax(np.minimum(np.maximum(x - g, l), u) - x), active_mask=np.where(x <= l, -1, np.where(x >= u, 1, 0)), unbounded_sol=(free,), nit=k, status=st, success=ok, message={0: 'The maximum number of iterations is exceeded.', 1: 'The first-order optimality measure is less than `tol`.', 3: 'The unconstrained solution is optimal.'}[st])


def _newton_system(f, x, jac, tol, maxfev, xtol):
    """Newton's method with a trust region on the residual; Broyden updates between Jacobians"""
    r = f(x); R = None; J = None; fresh = False; calls = 1; n = x.size; bad = 0
    while amax(r) > tol and calls < maxfev:
        if J is None: J = jac(x, r); fresh = True
        s = np.linalg.lstsq(J, -r, rcond=None)[0]; size = norm(s)
        if R is None: R = max(100 * norm(x), 100.0)
        if size > R:                                                      # dogleg between steepest descent and Newton
            g = J.T @ r; Jg = J @ g; t = float(g @ g) / (float(Jg @ Jg) or 1.0); c = -t * g; nc = norm(c)
            if nc >= R: s = c * (R / nc)
            else: d = s - c; a, h, e = float(d @ d), float(c @ d), nc * nc - R * R; s = c + d * ((-h + math.sqrt(max(h * h - a * e, 0.0))) / a)
        y = x + s; ry = f(y); calls += 1; now, was, pred = norm(ry) if bool(np.isfinite(ry).all()) else inf, norm(r), norm(r + J @ s); ratio = (was - now) / max(was - pred, 1e-300); m = norm(s)
        if ratio < 0.1: R = 0.5 * min(R, m)
        elif ratio > 0.7: R = max(R, 2 * m)
        if now < was:
            J = J + np.outer((ry - r - J @ s) / max(m * m, 1e-300), s); x, r = y, ry; bad = 0; fresh = False
            if ratio < 0.1 or now > 0.5 * was: J = None
        else:
            if not fresh: J = None
            bad += 1
        if m <= xtol * max(norm(x), 1e-300) and (fresh or now < was) or bad > 60 or R < 1e-300: break
    return x, r, calls


def root(fun, x0, args=(), method='hybr', jac=None, tol=None, callback=None, options=None):
    """Solve fun(x) = 0 for a vector x"""
    M = ('hybr', 'lm', 'broyden1', 'broyden2', 'anderson', 'linearmixing', 'diagbroyden', 'excitingmixing', 'krylov', 'df-sane')
    if method.lower() not in M: raise ValueError(f'Unknown solver {method}')
    o = dict(options or {}); args = tup(args); x = vec(x0); shape = np.asarray(x0).shape if not hasattr(x0, 'requires_grad') else tuple(x0.shape); cnt = [0]
    g = fun; dj = jac
    if jac is True: g = lambda v, *a: fun(v, *a)[0]; dj = lambda v, *a: fun(v, *a)[1]
    def f(v): cnt[0] += 1; return vec(g(v.reshape(shape).copy() if shape else v.copy(), *args))
    if method == 'lm':
        r = least_squares(lambda v: f(v), x, (lambda v: mat(dj(v, *args))) if callable(dj) else '2-point', method='lm', ftol=o.get('ftol', tol or 1.49e-8) ** 2 if tol else 1e-15, xtol=o.get('xtol', tol or 1.49e-8), gtol=1e-15); x, v = r.x, r.fun
    elif method in ('hybr', 'broyden1', 'broyden2', 'anderson', 'linearmixing', 'diagbroyden', 'excitingmixing'):
        J = (lambda v, r: mat(dj(v, *args))) if callable(dj) else (lambda v, r: jacobian(f, v, r)); x, v, _ = _newton_system(f, x, J, 1e-14, o.get('maxfev', 200 * (x.size + 1)), o.get('xtol', tol or 1.49e-8) * 1e-3)
    else: x = vec(newton_krylov(lambda v: f(v), x, f_tol=o.get('fatol', tol or 6e-6), maxiter=o.get('maxiter'))); v = f(x)
    ok = amax(v) <= max(1e-6, 10 * (tol or 0)) * max(1.0, amax(x)) and bool(np.isfinite(v).all())
    if ok and callback: callback(x, v)
    return OptimizeResult(x=x.reshape(shape) if shape else x, fun=v, success=ok, status=1 if ok else 5, nfev=cnt[0], method=method, message='The solution converged.' if ok else 'The iteration is not making good progress: no solution was found from this start.')


def fsolve(func, x0, args=(), fprime=None, full_output=False, col_deriv=False, xtol=1.49012e-08, maxfev=0, band=None, epsfcn=None, factor=100, diag=None):
    j = (lambda x, *a: mat(fprime(x, *a)).T) if fprime and col_deriv else fprime; r = root(func, x0, args, 'hybr', j, xtol, options={'maxfev': maxfev} if maxfev else None); x = r.x.reshape(-1)
    if full_output: return x, {'nfev': r.nfev, 'fvec': r.fun}, 1 if r.success else 5, r.message
    if not r.success: warnings.warn(r.message, RuntimeWarning, stacklevel=2)
    return x


class NoConvergence(Exception): pass


def newton_krylov(F, xin, iter=None, rdiff=None, method='lgmres', inner_maxiter=20, inner_M=None, outer_k=10, verbose=False, maxiter=None, f_tol=None, f_rtol=None, x_tol=None, x_rtol=None, tol_norm=None, line_search='armijo', callback=None, **kw):
    """Newton's method whose linear systems are solved by GMRES, needing only products with the Jacobian"""
    shape = np.asarray(xin).shape; f = lambda v: vec(F(v.reshape(shape) if shape else v)); x = vec(xin); r = f(x); tol = f_tol if f_tol is not None else EPS ** (1 / 3); eta = 1e-2
    for _ in range(maxiter or 100 * (x.size + 1)):
        if amax(r) <= tol: return x.reshape(shape) if shape else x
        h = (rdiff or math.sqrt(EPS)) * max(1.0, amax(x)); Jv = lambda v, x=x, r=r, h=h: (f(x + (h / (norm(v) or 1.0)) * v) - r) * ((norm(v) or 1.0) / h)
        s = _gmres(Jv, -r, eta, min(x.size, 60), 5); t, was = 1.0, norm(r)
        while True:
            y = x + t * s; ry = f(y); now = norm(ry)
            if now <= (1 - 1e-4 * t) * was: break
            t *= 0.5
            if t < 1e-10: raise NoConvergence(x)
        eta = min(0.1, 0.9 * (now / was) ** 2); x, r = y, ry
        if callback: callback(x, r)
    raise NoConvergence(x)


def _gmres(A, b, tol, m, restarts):
    x = b * 0.0; r = b; nb = norm(b)
    for _ in range(restarts):
        beta = norm(r)
        if beta <= tol * nb: break
        V = [r / beta]; H = np.zeros((m + 1, m)); k = 0
        for k in range(m):
            w = A(V[k])
            for _p in range(2):
                for i, v in enumerate(V): h = float(v @ w); H[i, k] = float(H[i, k]) + h; w = w - h * v
            t = norm(w); H[k + 1, k] = t; e = np.zeros(k + 2); e[0] = beta; y = np.linalg.lstsq(H[:k + 2, :k + 1], e, rcond=None)[0]
            if norm(H[:k + 2, :k + 1] @ y - e) <= tol * nb or t < 1e-14: break
            V.append(w / t)
        x = x + sum((V[i] * float(y[i]) for i in range(1, k + 1)), V[0] * float(y[0])); r = b - A(x)
    return x


def isotonic_regression(y, *, weights=None, increasing=True):
    """The monotone sequence closest to y (pool adjacent violators)"""
    v = vec(y).tolist(); w = [1.0] * len(v) if weights is None else vec(weights).tolist(); B = []
    for a, c in zip(v if increasing else v[::-1], w if increasing else w[::-1]):
        B.append([a, c, 1])
        while len(B) > 1 and B[-2][0] >= B[-1][0]: p, q, k = B.pop(); u = B[-1]; u[0] = (u[0] * u[1] + p * q) / (u[1] + q); u[1] += q; u[2] += k
    if not increasing: B = B[::-1]
    blocks = [0]
    for b in B: blocks.append(blocks[-1] + b[2])
    return OptimizeResult(x=np.asarray([b[0] for b in B for _ in range(b[2])]), weights=np.asarray([b[1] for b in B]), blocks=np.asarray(blocks))
