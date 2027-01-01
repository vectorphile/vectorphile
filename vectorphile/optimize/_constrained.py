"""Minimisation with constraints: sequential quadratic programming, and an augmented Lagrangian that needs no derivatives"""
from __future__ import annotations
import math

import vectorphile.numpy as np
from vectorphile.optimize._common import EPS, LinearConstraint, NonlinearConstraint, amax, clip, inf, jacobian, mat, norm, result, tup, vec
from vectorphile.optimize._local import _tell, powell


class Constraints:
    """All constraints in one form: c(x) = 0 for the first group, c(x) >= 0 for the second"""
    def __init__(self, cons, x, bounds):
        self.eq, self.ge, self.bounds, self.n = [], [], bounds, x.size
        for c in ([cons] if isinstance(cons, (dict, LinearConstraint, NonlinearConstraint)) else list(cons or ())):
            if isinstance(c, dict):
                kind = c['type'].lower()
                if kind not in ('eq', 'ineq'): raise ValueError(f"Unknown constraint type '{c['type']}'.")
                a = tup(c.get('args', ())); j = c.get('jac'); f = (lambda v, g=c['fun'], a=a: vec(g(v.copy(), *a))); jf = (lambda v, g=j, a=a: mat(g(v.copy(), *a))) if callable(j) else None
                (self.eq if kind == 'eq' else self.ge).append((f, jf, None, 0.0)); continue
            if isinstance(c, LinearConstraint): f, jf = (lambda v, A=c.A: A @ v), (lambda v, A=c.A: A)
            else: f = (lambda v, g=c.fun: vec(g(v.copy()))); jf = (lambda v, g=c.jac: mat(g(v.copy()))) if callable(c.jac) else None
            m = f(x).size; lo, hi = (np.broadcast_to(np.asarray(v, dtype='float64'), (m,)).tolist() for v in (c.lb, c.ub))
            for part, out, sign, lim in ((lambda l, u: l == u, self.eq, 1.0, lo), (lambda l, u: l != u and l > -inf, self.ge, 1.0, lo), (lambda l, u: l != u and u < inf, self.ge, -1.0, hi)):
                at = [i for i in range(m) if part(lo[i], hi[i])]
                if at: out.append((f, jf, (np.asarray(at, dtype='int64'), sign), np.asarray([lim[i] for i in at])))
    def __bool__(self): return bool(self.eq or self.ge)
    def _one(self, t, x):
        f, _, pick, lim = t; v = f(x); return v if pick is None else (v[pick[0]] - lim) * pick[1]
    def values(self, x):
        v = [self._one(t, x) for t in (*self.eq, *self.ge)]; self.meq = sum(a.size for a in v[:len(self.eq)]); return np.concatenate(v) if v else np.zeros(0)
    def jac(self, x):
        J = []
        for t in (*self.eq, *self.ge):
            j = t[1](x) if t[1] else None
            if j is None: J.append(jacobian(lambda v: self._one(t, v), x, bounds=self.bounds)); continue
            J.append(j if t[2] is None else j[t[2][0]] * t[2][1])
        return np.concatenate(J) if J else np.zeros((0, self.n))
    def violation(self, v): m = self.meq; return float(np.abs(v[:m]).sum() + np.maximum(-v[m:], 0.0).sum()) if v.size else 0.0


def qp(G, a, C, b, meq):
    """min 0.5 x'Gx + a'x with C x = b (first meq rows) and C x >= b (the rest), G positive definite: (x, multipliers), or None when infeasible.
    The dual active-set method of Goldfarb and Idnani: it starts from the free minimum and adds violated constraints one at a time."""
    L = np.linalg.cholesky(G); inv = np.linalg.solve(L, np.eye(a.size)); v = -(inv @ a); m = b.size
    if not m: return inv.T @ v, b
    D = C @ inv.T; size = np.sqrt((D * D).sum(axis=1)); b = b.copy(); sign = [1.0] * m; act, u = [], []; tol = 1e-12
    scale = np.maximum(size * max(1.0, norm(v)), np.maximum(np.abs(b), 1e-300)); isin = np.zeros(m)
    for _ in range(50 * (m + a.size) + 50):
        s = D @ v - b; e = s / scale; e = np.where(isin > 0, inf, np.concatenate([-np.abs(e[:meq]), e[meq:]]))
        left = [i for i in range(meq) if i not in act and float(e[i]) < -tol]; p = left[0] if left else int(np.argmin(e))
        if not float(e[p]) < -tol: break
        if p < meq and float(s[p]) > 0: D[p] = -D[p]; b[p] = -b[p]; sign[p] = -sign[p]
        up = 0.0; d = D[p].copy(); target = float(b[p])
        while True:
            if act: N = D[np.asarray(act, dtype='int64')].T; r = np.linalg.lstsq(N, d, rcond=None)[0]; z = d - N @ r; z = z - N @ np.linalg.lstsq(N, z, rcond=None)[0]; R = r.tolist()
            else: z, R = d, []
            zz = float(z @ z); t1, k = inf, None
            for i, j in enumerate(act):
                if j >= meq and R[i] > 1e-14 and u[i] / R[i] < t1: t1, k = u[i] / R[i], i
            t2 = (target - float(d @ v)) / zz if zz > 1e-20 * max(float(d @ d), 1e-300) else inf; t = min(t1, t2)
            if t == inf: return None
            u = [q - t * w for q, w in zip(u, R)]; up += t
            if t2 < inf: v = v + t * z
            if t == t2: act.append(p); u.append(up); isin[p] = 1.0; break
            isin[act[k]] = 0.0; del act[k], u[k]
    lam = np.zeros(m)
    for i, q in zip(act, u): lam[i] = q * sign[i]
    return inv.T @ v, lam


def slsqp(F, x, bounds=None, constraints=(), callback=None, ftol=1e-6, maxiter=100, **_):
    """Sequential quadratic programming: a quasi-Newton model of the Lagrangian, linearised constraints, an exact penalty for the line search"""
    x = clip(x, bounds); n = x.size; K = Constraints(constraints, x, bounds); I = np.eye(n)
    lo = [i for i in range(n) if bounds is not None and float(bounds[0][i]) > -inf]; hi = [i for i in range(n) if bounds is not None and float(bounds[1][i]) < inf]
    box = np.concatenate([I[np.asarray(lo, dtype='int64')]] * bool(lo) + [-I[np.asarray(hi, dtype='int64')]] * bool(hi)) if lo or hi else None; ends = np.asarray([float(bounds[0][i]) for i in lo] + [-float(bounds[1][i]) for i in hi]) if box is not None else None
    f = F.f(x); g = F.g(x, f); c = K.values(x); A = K.jac(x); meq, m = K.meq, c.size; B = np.eye(n); mu = np.zeros(m); k = 0; fresh = True; status, msg = 0, 'Optimization terminated successfully'; lam = np.zeros(m)
    if meq > n: return result(F, x, f, 0, 2, 'More equality constraints than independent variables', jac=g)
    def solve(c, g):
        C = A if box is None else np.concatenate([A, box]) if m else box; b = -c if box is None else np.concatenate([-c, ends - box @ x]); r = qp(B, g, C, b, meq)
        if r is not None: return r[0], r[1][:m]
        big = 1e4 * max(1.0, amax(g), amax(B))                            # inconsistent linearisation: let the constraints give way, at a price
        G2 = np.zeros((n + 1, n + 1)); G2[:n, :n] = B; G2[n, n] = big; give = np.concatenate([-c[:meq], np.maximum(-c[meq:], 0.0)]); C2 = np.zeros((C.shape[0] + 1, n + 1)); C2[:C.shape[0], :n] = C; C2[:m, n] = give; C2[-1, n] = -1.0
        # the variable s in [0, 1] is the part of each violation that is forgiven: c + A p - (1 - s) ... = c + A p + s * give
        r = qp(G2, np.concatenate([g, np.asarray([big])]), np.concatenate([C2[:-1], I0(n)]), np.concatenate([b, np.asarray([0.0])]), meq); return None if r is None else (r[0][:n], r[1][:m])
    while True:
        s = solve(c, g); viol = K.violation(c)
        if s is None: status, msg = 4, 'Inequality constraints incompatible'; break
        p, lam = s; gp = float(g @ p); al = np.abs(lam)
        if abs(gp) + float((al * np.abs(c)).sum()) < ftol and viol < max(ftol, 1e-12) or amax(p) <= 4 * EPS * max(1.0, amax(x)) and viol < max(ftol, 1e-12):
            if not F.refine() or ftol > 1e-7: break
            g = F.g(x, f); continue
        if k >= maxiter: status, msg = 9, 'Iteration limit reached'; break
        mu = np.maximum(al, 0.5 * (mu + al)); pen = lambda c: float((mu * np.concatenate([np.abs(c[:meq]), np.maximum(-c[meq:], 0.0)])).sum()) if m else 0.0
        m0 = f + pen(c); slope = gp - pen(c); a = 1.0; ok = False; k += 1
        if slope >= 0: slope = -float(p @ (B @ p))
        for i in range(40):
            y = clip(x + a * p, bounds); fn = F.f(y); cn = K.values(y); mn = fn + pen(cn)
            if mn <= m0 + 1e-4 * a * slope + 8 * EPS * abs(m0): ok = True; break
            if i == 0 and m and fn < inf:                                 # second-order correction: bend the step onto curved constraints
                hot = np.nonzero(np.concatenate([np.ones(meq), (lam[meq:] > 0) | (cn[meq:] < 0)]) > 0)[0]
                if hot.size and hot.size <= n:
                    w = np.linalg.lstsq(A[hot], -cn[hot], rcond=None)[0]; z = clip(y + w, bounds); fz = F.f(z); cz = K.values(z)
                    if fz + pen(cz) <= m0 + 1e-4 * slope: y, fn, cn = z, fz, cz; ok = True; break
            a = max(0.1 * a, min(0.5 * a, -slope * a * a / (2 * (mn - m0 - slope * a)))) if mn < inf else 0.1 * a
        if not ok:
            if F.refine(): g = F.g(x, f); B = np.eye(n); fresh = True; continue
            if not fresh: B = np.eye(n); fresh = True; continue
            status, msg = (0, msg) if viol < max(ftol, 1e-9) and abs(gp) < 1e-5 * max(1.0, abs(f)) else (8, 'Positive directional derivative for linesearch'); break
        gn = F.g(y, fn); An = K.jac(y); s = y - x; d = gn - g - ((An - A).T @ lam if m else 0.0); sBs = float(s @ (B @ s)); sd = float(s @ d)
        if fresh and sd > 0: B = B * min(max(float(d @ d) / sd, 1e-6), 1e8); sBs = float(s @ (B @ s))
        if sBs > 0:
            if sd < 0.2 * sBs: t = 0.8 * sBs / (sBs - sd); d = t * d + (1 - t) * (B @ s); sd = float(s @ d)
            Bs = B @ s; B = B + np.outer(d, d) / sd - np.outer(Bs, Bs) / sBs; B = (B + B.T) * 0.5
        fresh = False; fall = abs(f - fn); x, f, g, c, A = y, fn, gn, cn, An
        if _tell(callback, x, f): status, msg = 99, '`callback` raised `StopIteration`.'; break
        if (fall < ftol * 1e-2 * max(1.0, abs(f)) and norm(s) < ftol * 1e-2 * max(1.0, norm(x))) and K.violation(c) < max(ftol, 1e-12): break
    return result(F, x, f, k, status, msg, jac=g, multipliers=lam, maxcv=K.violation(c))


def I0(n): r = np.zeros((1, n + 1)); r[0, n] = 1.0; return r


def _search(F, x, bounds, xtol, ftol, maxfev, callback=None):
    """direction-set searches, restarted with fresh directions until that no longer helps (at a bound the directions can become dependent)"""
    was = inf
    for _ in range(12):
        r = powell(F, x, bounds, callback, xtol=xtol, ftol=ftol, maxfev=maxfev); x = vec(r.x)
        if r.status or was - r.fun <= max(ftol, 1e-12) * max(1.0, abs(r.fun)): break
        was = r.fun
    return r


def cobyla(F, x, bounds=None, constraints=(), callback=None, tol=None, rhobeg=1.0, maxiter=None, catol=None, **_):
    """No derivatives: an augmented Lagrangian minimised by direction-set searches (it stands in for COBYLA and COBYQA)"""
    x = clip(x, bounds); K = Constraints(constraints, x, bounds); tol = tol or 1e-6; f0 = F.f; maxfev = maxiter or 20000 * x.size
    if not K: r = _search(F, x, bounds, min(tol, 1e-6), min(tol * tol, 1e-10), maxfev, callback); r.maxcv = 0.0; return r
    c = K.values(x); meq = K.meq; lam = c * 0.0; mu = 10.0; was = inf; k = 0; status, msg = 1, 'Return from COBYLA because the objective function has been evaluated MAXFUN times.'; best = x
    for k in range(1, 60):
        def aug(y):
            v = K.values(y); t = np.concatenate([lam[:meq] - mu * v[:meq], np.maximum(lam[meq:] - mu * v[meq:], 0.0)]); return f0(y) + float((t * t - lam * lam).sum()) / (2 * mu)
        F.f = aug
        try: r = _search(F, best, bounds, 1e-7, 1e-13, F.nfev + max(200 * x.size, maxfev // 10))
        finally: del F.f
        new = vec(r.x); c = K.values(new); v = max(amax(c[:meq]), amax(np.minimum(c[meq:], 0.0))); lam = np.concatenate([lam[:meq] - mu * c[:meq], np.maximum(lam[meq:] - mu * c[meq:], 0.0)]); step = amax(new - best); best = new
        if _tell(callback, best, None): status, msg = 99, '`callback` raised `StopIteration`.'; break
        if v <= (catol or tol) and step <= 10 * tol * max(1.0, amax(best)): status, msg = 0, 'Optimization terminated successfully.'; break
        if F.nfev >= maxfev: break
        if v > 0.25 * was: mu *= 5.0
        was = v
    else: status, msg = 2, 'The constraints could not be satisfied.'
    return result(F, best, F.f(best), k, status, msg, maxcv=max(amax(c[:meq]), amax(np.minimum(c[meq:], 0.0))))
