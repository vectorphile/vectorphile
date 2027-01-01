"""Local minimisers without general constraints: quasi-Newton, conjugate gradient, truncated Newton, trust region, simplex and direction set"""
from __future__ import annotations
import math

import vectorphile.numpy as np
from vectorphile.optimize._common import EPS, Fun, amax, bounds_of, clip, inf, norm, result, vec, wolfe

_LOSS = 'Desired error not necessarily achieved due to precision loss.'
_ITER = 'Maximum number of iterations has been exceeded.'
_FEV = 'Maximum number of function evaluations has been exceeded.'


def _tell(callback, x, f):
    """call back after an iteration; True asks to stop"""
    if callback is None: return False
    try: return callback(x.copy()) is True
    except StopIteration: return True


def bfgs(F, x, callback=None, gtol=1e-5, maxiter=None, norm_=inf, xrtol=0, **_):
    n = x.size; maxiter = maxiter or 200 * n; f = F.f(x); g = F.g(x, f); H = np.eye(n); fresh = True; status, msg, k = 0, None, 0
    size = amax if norm_ == inf else (lambda v: float((np.abs(v) ** norm_).sum()) ** (1 / norm_))
    while size(g) > gtol:
        if k >= maxiter: status, msg = 1, _ITER; break
        p = -(H @ g)
        r = wolfe(F, x, p, f, g, min(1.0, 1 / (norm(g) or 1.0)) if fresh else 1.0)
        if r is None:
            if F.refine(): g = F.g(x, f); H = np.eye(n); fresh = True; continue
            if not fresh: H = np.eye(n); fresh = True; continue
            status, msg = 2, _LOSS; break
        a, y, fn, gn = r; s, d = y - x, gn - g; sy = float(s @ d); k += 1
        if sy > EPS * norm(s) * norm(d):
            if fresh: H = H * (sy / float(d @ d))
            Hd = H @ d; o = np.outer(Hd, s)
            H = H + np.outer(s, s) * ((sy + float(d @ Hd)) / (sy * sy)) - (o + o.T) / sy; fresh = False
        x, f, g = y, fn, gn
        if _tell(callback, x, f): status, msg = 99, '`callback` raised `StopIteration`.'; break
        if xrtol and norm(s) <= xrtol * (xrtol + norm(x)): break
        if f == -inf: status, msg = 2, _LOSS; break
    return result(F, x, f, k, status, msg or 'Optimization terminated successfully.', jac=g, hess_inv=H)


def _two_loop(g, S, free=None):
    """- H g from the stored pairs, within the free variables"""
    q = g if free is None else g * free; use = []
    for s, y, sy in reversed(S):
        if free is not None:
            s, y = s * free, y * free; sy = float(s @ y)
            if sy <= EPS * norm(s) * norm(y): continue
        a = float(s @ q) / sy; q = q - a * y; use.append((s, y, sy, a))
    if use: q = q * (use[0][2] / float(use[0][1] @ use[0][1]))
    for s, y, sy, a in reversed(use): q = q + s * (a - float(y @ q) / sy)
    return -q


def _free(x, g, b): return (1.0 - (((x <= b[0]) & (g > 0)) | ((x >= b[1]) & (g < 0))).astype('float64'))


def _to_wall(x, p, b):
    """the largest step along p that stays inside the bounds"""
    t = np.where(p > 0, (b[1] - x) / np.where(p > 0, p, 1.0), np.where(p < 0, (b[0] - x) / np.where(p < 0, p, 1.0), inf)); return float(t.min())


def _along(F, x, p, f, g, b, a=1.0, c2=0.9):
    """A step along p, bent at the bounds: (a, x, f, g) or None"""
    if b is None: return wolfe(F, x, p, f, g, a, c2=c2)
    wall = _to_wall(x, p, b)
    if wall >= a:
        r = wolfe(F, x, p, f, g, a, c2=c2, amax_=min(wall, 1e10)); return r and (r[0], clip(r[1], b), r[2], r[3])
    for _ in range(50):
        y = clip(x + a * p, b); fn = F.f(y)
        if fn <= f + 1e-4 * float(g @ (y - x)) + 8 * EPS * abs(f) and fn < inf: return a, y, fn, F.g(y, fn)
        a *= 0.3 if fn == inf else 0.5
        if a * amax(p) <= EPS * max(1.0, amax(x)): return None
    return None


def lbfgsb(F, x, b=None, callback=None, maxcor=10, ftol=2.2204460492503131e-09, gtol=1e-5, maxiter=15000, maxfun=None, maxls=20, **_):
    """Limited-memory BFGS; bounds are handled by projection onto the box, with the curvature kept inside the free variables"""
    x = clip(x, b); n = x.size; maxfun = maxfun or 15000 * (1 if F.exact() else n + 1); f = F.f(x); g = F.g(x, f); S = []; k = 0; status, msg = 0, 'CONVERGENCE: NORM OF PROJECTED GRADIENT <= PGTOL'
    pg = (lambda x, g: amax(clip(x - g, b) - x)) if b is not None else (lambda x, g: amax(g))
    while pg(x, g) > gtol:
        if k >= maxiter: status, msg = 1, 'STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT'; break
        if F.nfev >= maxfun: status, msg = 1, 'STOP: TOTAL NO. OF F,G EVALUATIONS EXCEEDS LIMIT'; break
        free = None if b is None else _free(x, g, b); gf = g if free is None else g * free
        p = _two_loop(g, S, free)
        if not float(p @ g) < -1e-12 * norm(p) * norm(gf): p = -gf; S = []
        r = _along(F, x, p, f, g, b, 1.0 if S else min(1.0, 1 / (norm(p) or 1.0)))
        if r is None:
            if S: S = []; continue
            if F.refine(): g = F.g(x, f); continue
            status, msg = 2, 'ABNORMAL: '; break
        _, y, fn, gn = r; s, d = y - x, gn - g; sy = float(s @ d); k += 1
        if sy > EPS * float(d @ d): S = [*S[-(maxcor - 1):], (s, d, sy)] if maxcor > 1 else [(s, d, sy)]
        done = (f - fn) <= ftol * max(abs(f), abs(fn), 1.0); x, f, g = y, fn, gn
        if _tell(callback, x, f): status, msg = 99, '`callback` raised `StopIteration`.'; break
        if done: msg = 'CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH'; break
    return result(F, x, f, k, status, msg, jac=g, hess_inv=LbfgsInvHessProduct([s for s, _, _ in S], [y for _, y, _ in S], n))


class LbfgsInvHessProduct:
    """The inverse Hessian that L-BFGS holds implicitly"""
    def __init__(self, sk, yk, n=None): self.sk, self.yk, self.S = sk, yk, [(s, y, float(s @ y)) for s, y in zip(sk, yk)]; n = n or len(sk[0]); self.shape = (n, n)
    def matvec(self, v): return -_two_loop(vec(v), self.S)
    __matmul__ = dot = __call__ = matvec
    def todense(self): return np.stack([self.matvec(e) for e in np.eye(self.shape[0])], axis=1)


def cg(F, x, callback=None, gtol=1e-5, maxiter=None, **_):
    """Nonlinear conjugate gradient (Polak-Ribiere, restarted when it loses descent)"""
    n = x.size; maxiter = maxiter or 200 * n; f = F.f(x); g = F.g(x, f); p = -g; k = 0; status, msg = 0, 'Optimization terminated successfully.'; step = min(1.0, 1 / (norm(g) or 1.0)); steep = True
    while amax(g) > gtol:
        if k >= maxiter: status, msg = 1, _ITER; break
        r = wolfe(F, x, p, f, g, step, c2=0.4)
        if r is None:
            if F.refine(): g = F.g(x, f); p = -g; steep = True; step = 1 / (norm(g) or 1.0); continue
            if not steep: p = -g; steep = True; step = 1 / (norm(g) or 1.0); continue
            status, msg = 2, _LOSS; break
        a, x, f_, gn = r; k += 1; slope = float(g @ p); beta = max(0.0, float(gn @ (gn - g)) / float(g @ g))
        p = beta * p - gn; f, g = f_, gn; steep = beta == 0.0
        if float(p @ g) > -0.01 * float(g @ g): p = -g; steep = True
        step = min(1e3 * a, a * slope / (float(g @ p) or -1.0)) if float(g @ p) else 1.0
        if _tell(callback, x, f): status, msg = 99, '`callback` raised `StopIteration`.'; break
    return result(F, x, f, k, status, msg, jac=g)


def newton_cg(F, x, b=None, callback=None, xtol=1e-5, gtol=None, ftol=None, maxiter=None, maxfun=None, **_):
    """Truncated Newton: the Newton system is solved by conjugate gradients, as accurately as the gradient deserves"""
    x = clip(x, b); n = x.size; maxiter = maxiter or 200 * n; f = F.f(x); g = F.g(x, f); k = 0; status, msg = 0, 'Optimization terminated successfully.'
    if not F.exact(): F.refine(); g = F.g(x, f)
    gtol = 1e-8 if gtol is None or gtol < 0 else gtol
    while True:
        free = None if b is None else _free(x, g, b); r = -(g if free is None else g * free); gn = norm(r)
        if amax(r) <= gtol: break
        if k >= maxiter or maxfun and F.nfev >= maxfun: status, msg = 1, _ITER; break
        p = x * 0.0; d = r; rr = gn * gn; tol = min(0.5, math.sqrt(gn)) * gn
        for i in range(min(20 * n, 500)):
            Hd = F.Hp(x, g, d); Hd = Hd if free is None else Hd * free; c = float(d @ Hd)
            if c <= 3 * EPS * float(d @ d):
                if i == 0: p = r
                break
            a = rr / c; p = p + a * d; r = r - a * Hd; new = float(r @ r)
            if math.sqrt(new) <= tol: break
            d = r + (new / rr) * d; rr = new
        s = _along(F, x, p, f, g, b)
        if s is None: status, msg = (0, msg) if gn <= 1e-5 * max(1.0, abs(f)) else (2, _LOSS); break
        k += 1; step = float(np.abs(s[1] - x).sum()) / n; fall = f - s[2]; _, x, f, g = s
        if _tell(callback, x, f): status, msg = 99, '`callback` raised `StopIteration`.'; break
        if step <= xtol * EPS ** 0.25 * max(1.0, amax(x)) or ftol is not None and ftol >= 0 and fall <= ftol * max(1.0, abs(f)): break
    return result(F, x, f, k, status, msg, jac=g)


def _steihaug(F, x, g, B, R):
    """truncated conjugate gradient within a ball"""
    z = g * 0.0; r = g; d = -g; rr = float(g @ g); tol = min(0.5, math.sqrt(math.sqrt(rr))) * math.sqrt(rr)
    def edge(z, d):
        a, b_, c = float(d @ d), 2 * float(z @ d), float(z @ z) - R * R; return z + d * ((-b_ + math.sqrt(max(b_ * b_ - 4 * a * c, 0.0))) / (2 * a))
    for _ in range(max(20, 2 * g.size)):
        Bd = B(d); c = float(d @ Bd)
        if c <= 0: return edge(z, d)
        a = rr / c; zn = z + a * d
        if norm(zn) >= R: return edge(z, d)
        z = zn; r = r + a * Bd; new = float(r @ r)
        if math.sqrt(new) < tol: break
        d = (new / rr) * d - r; rr = new
    return z


def _exact(H, g, R):
    """the minimiser of a quadratic within a ball, from the eigenvalues of its matrix"""
    w, V = np.linalg.eigh(H); c = V.T @ g; lo = float(w[0])
    if lo > 0:
        p = -(V @ (c / w))
        if norm(p) <= R: return p
    size = lambda t: norm(c / (w + t))
    a = max(0.0, -lo); top = max(abs(lo), float(np.abs(w).max()), 1e-300); a0 = a + 1e-14 * top
    if size(a0) < R:                                                      # the hard case: add a piece of the lowest eigenvector
        q = np.where(w + a > 1e-12 * top, c / np.where(w + a > 1e-12 * top, w + a, 1.0), 0.0); p = -(V @ q); return p + V[:, 0] * math.sqrt(max(R * R - float(p @ p), 0.0))
    lo_, hi = a0, a + norm(g) / R + 1e-14 * top; t = lo_
    for _ in range(100):
        s = size(t)
        if abs(s - R) <= 1e-10 * R: break
        if s > R: lo_ = max(lo_, t)
        else: hi = min(hi, t)
        q = w + t; ds = -float((c * c / q ** 3).sum()) / s; tn = t + (s - R) / R * s / -ds
        t = tn if lo_ < tn < hi else (lo_ + hi) / 2
    return -(V @ (c / (w + t)))


def trust(F, x, kind, callback=None, initial_trust_radius=1.0, max_trust_radius=1000.0, eta=0.15, gtol=1e-4, maxiter=None, **_):
    n = x.size; maxiter = maxiter or 200 * n; R = initial_trust_radius; f = F.f(x); g = F.g(x, f); k = 0; status, msg = 0, 'Optimization terminated successfully.'; H = None
    full = kind in ('trust-exact', 'dogleg')
    if not F.hess_ and not F.hessp_ and not F.exact(): raise ValueError(f'Jacobian is required for {kind} minimization')
    while norm(g) > gtol:
        if k >= maxiter: status, msg = 1, _ITER; break
        if H is None: H = F.H(x) if full or F.hess_ else (lambda v, x=x, g=g: F.Hp(x, g, v))
        B = H if callable(H) else H.__matmul__
        p = _exact(H, g, R) if full else _steihaug(F, x, g, B, R)
        y = x + p; fn = F.f(y); m = -(float(g @ p) + 0.5 * float(p @ B(p))); k += 1
        if not m > 0: status, msg = 2, 'A bad approximation caused failure to predict improvement.'; break
        q = (f - fn) / m if fn < inf else -1.0
        if abs(f - fn) <= 8 * EPS * abs(f) and m <= 8 * EPS * abs(f) + 1e-300: q = 1.0
        if q < 0.25: R *= 0.25
        elif q > 0.75 and norm(p) > 0.99 * R: R = min(2 * R, max_trust_radius)
        if q > eta: x, f = y, fn; g = F.g(x, f); H = None
        elif R < 1e-15 * max(1.0, norm(x)): status, msg = 2, _LOSS; break
        if _tell(callback, x, f): status, msg = 99, '`callback` raised `StopIteration`.'; break
    return result(F, x, f, k, status, msg, jac=g, **({'hess': F.H(x)} if full else {}))


def nelder_mead(F, x, b=None, callback=None, xatol=1e-4, fatol=1e-4, maxiter=None, maxfev=None, initial_simplex=None, adaptive=False, **_):
    n = x.size; x = clip(x, b)
    if maxiter is None and maxfev is None: maxiter = maxfev = 200 * n
    maxiter, maxfev = maxiter or inf, maxfev or inf
    rho, chi, psi, sigma = (1.0, 1 + 2 / n, 0.75 - 1 / (2 * n), 1 - 1 / n) if adaptive and n > 1 else (1.0, 2.0, 0.5, 0.5)
    if initial_simplex is not None: S = [clip(vec(r), b) for r in initial_simplex]
    else:
        S = [x]
        for i in range(n):
            y = x.copy(); y[i] = 1.05 * float(y[i]) if float(y[i]) != 0 else 0.00025
            if b is not None and float(y[i]) > float(b[1][i]): y[i] = 2 * float(b[1][i]) - float(y[i])
            S.append(clip(y, b))
    if len(S) != n + 1: raise ValueError('`initial_simplex` should be an array of shape (N+1,N)')
    P = sorted(((F.f(s), i, s) for i, s in enumerate(S)), key=lambda t: t[:2]); c = n + 1; k = 0; status, msg = 0, 'Optimization terminated successfully.'
    tot = sum((p[2] for p in P[1:]), P[0][2])
    while True:
        if P[-1][0] - P[0][0] <= fatol and max(amax(p[2] - P[0][2]) for p in P[1:]) <= xatol: break
        if F.nfev >= maxfev: status, msg = 1, _FEV; break
        if k >= maxiter: status, msg = 2, _ITER; break
        k += 1; c += 1; fw, _, w = P[-1]; m = (tot - w) / n; at = lambda t: (lambda y: (F.f(y), c, y))(clip(m + t * (m - w), b))
        r = at(rho); new = None
        if r[0] < P[0][0]: e = at(rho * chi); new = e if e[0] < r[0] else r
        elif r[0] < P[-2][0]: new = r
        elif r[0] < fw:
            e = at(psi * rho); new = e if e[0] <= r[0] else None
        else:
            e = at(-psi); new = e if e[0] < fw else None
        if new: tot = tot - w + new[2]; P[-1] = new; P.sort(key=lambda t: t[:2])
        else:
            z = P[0][2]; P = [P[0], *((lambda y: (F.f(y), c + i, y))(clip(z + sigma * (p[2] - z), b)) for i, p in enumerate(P[1:]))]; c += n; P.sort(key=lambda t: t[:2]); tot = sum((p[2] for p in P[1:]), P[0][2])
        if k % 50 == 0: tot = sum((p[2] for p in P[1:]), P[0][2])
        if _tell(callback, P[0][2], P[0][0]): status, msg = 99, '`callback` raised `StopIteration`.'; break
    return result(F, P[0][2], P[0][0], k, status, msg, final_simplex=(np.stack([p[2] for p in P]), np.asarray([p[0] for p in P])))


def powell(F, x, b=None, callback=None, xtol=1e-4, ftol=1e-4, maxiter=None, maxfev=None, direc=None, **_):
    from vectorphile.optimize._scalar import _bounded, _brent
    n = x.size; x = clip(x, b)
    if maxiter is None and maxfev is None: maxiter = maxfev = 1000 * n
    maxiter, maxfev = maxiter or inf, maxfev or inf
    D = [vec(d) for d in direc] if direc is not None else list(np.eye(n)); f = F.f(x); k = 0; status, msg = 0, 'Optimization terminated successfully.'
    def along(x, f, d):
        if amax(d) == 0: return x, f, d
        h = lambda t: F.f(clip(x + t * d, b))
        if b is None: t, v = _brent(h, tol=xtol * 100, start=f)
        else:
            lo, hi = -_to_wall(x, -d, b), _to_wall(x, d, b)
            if lo > -inf and hi < inf: t, v = _bounded(h, lo, hi, xtol / 100)
            else:                                                         # an open side is folded onto a finite interval
                g_ = (lambda s: s / (1 - abs(s))); z = lambda t: t / (1 + abs(t)); t, v = _bounded(lambda s: h(g_(s)), z(lo) if lo > -inf else -1 + 1e-9, z(hi) if hi < inf else 1 - 1e-9, xtol / 100); t = g_(t)
        return (clip(x + t * d, b), v, t * d) if v < f else (x, f, d * 0.0)
    while True:
        x0, f0, big, drop = x, f, 0, 0.0
        for i, d in enumerate(D):
            was = f; x, f, _s = along(x, f, d)
            if was - f > drop: drop, big = was - f, i
        k += 1
        if _tell(callback, x, f): status, msg = 99, '`callback` raised `StopIteration`.'; break
        if 2 * (f0 - f) <= ftol * (abs(f0) + abs(f)) + 1e-20: break
        if F.nfev >= maxfev: status, msg = 1, _FEV; break
        if k >= maxiter: status, msg = 2, _ITER; break
        d = x - x0; y = clip(x + d, b); fy = F.f(y)
        if fy < f0:
            t = 2 * (f0 + fy - 2 * f) * (f0 - f - drop) ** 2 - drop * (f0 - fy) ** 2
            if t < 0:
                x, f, s = along(x, f, d)
                if amax(s) > 0: D[big] = D[-1]; D[-1] = s
    return result(F, x, f, k, status, msg, direc=np.stack(D))
