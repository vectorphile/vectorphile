"""Searches for the lowest of many minima"""
from __future__ import annotations
import itertools
import math
import random

import vectorphile.numpy as np
from vectorphile.optimize._common import OptimizeResult, amax, bounds_of, inf, num, tup, vec


def _rng(seed): return seed if isinstance(seed, random.Random) else random.Random(seed if seed is None or isinstance(seed, (int, float, str)) else 0)
def _box(bounds):
    b = bounds_of(bounds, len(bounds.lb.reshape(-1)) if hasattr(bounds, 'lb') else len(bounds))
    if not bool((np.isfinite(b[0]) & np.isfinite(b[1])).all()): raise ValueError('bounds should be a sequence containing finite real valued (min, max) pairs for each value in x')
    return b


def differential_evolution(func, bounds, args=(), strategy='best1bin', maxiter=1000, popsize=15, tol=0.01, mutation=(0.5, 1), recombination=0.7, rng=None, callback=None, disp=False, polish=True, init='latinhypercube', atol=0, updating='immediate', workers=1, constraints=(), x0=None, *, integrality=None, vectorized=False, seed=None):
    """A population improved by adding differences of its members to each other"""
    from vectorphile.optimize import minimize
    from vectorphile.optimize._constrained import Constraints
    R = _rng(seed if rng is None else rng); lo, hi = _box(bounds); n = lo.size; L, W = lo.tolist(), (hi - lo).tolist(); args = tup(args); cnt = [0]; whole = [False] * n if integrality is None else [bool(v) for v in np.broadcast_to(np.asarray(integrality), (n,)).tolist()]
    NP = max(5, popsize * max(1, sum(w > 0 for w in W))); names = {'best1', 'best2', 'rand1', 'rand2', 'randtobest1', 'currenttobest1'}
    if strategy[:-3] not in names or strategy[-3:] not in ('bin', 'exp'): raise ValueError('Please select a valid mutation strategy')
    kind, cross = strategy[:-3], strategy[-3:]
    def real(u): return [math.floor(min(l + w * v + 0.5, l + w)) * 1.0 if q else l + w * v for l, w, v, q in zip(L, W, u, whole)]
    K = Constraints(constraints, np.asarray(real([0.5] * n)), (lo, hi)) if constraints else None
    def score(us):
        X = [real(u) for u in us]; bad = [K.violation(K.values(np.asarray(x))) if K else 0.0 for x in X]; bad = [b if b > 1e-8 else 0.0 for b in bad]
        if vectorized: cnt[0] += 1; v = np.asarray(func(np.asarray(X).T, *args)).reshape(-1).tolist()
        else: cnt[0] += sum(b == 0 for b in bad); v = [num(func(np.asarray(x), *args)) if b == 0 else inf for x, b in zip(X, bad)]
        return [(b, inf if f != f else f) for b, f in zip(bad, v)]
    if isinstance(init, str) and init == 'random': P = [[R.random() for _ in range(n)] for _ in range(NP)]
    elif isinstance(init, str):
        P = [[0.0] * n for _ in range(NP)]
        for j in range(n):
            o = list(range(NP)); R.shuffle(o)
            for i in range(NP): P[i][j] = (o[i] + R.random()) / NP
    else: P = [[min(max((v - l) / (w or 1.0), 0.0), 1.0) for v, l, w in zip(r, L, W)] for r in np.asarray(init).tolist()]; NP = len(P)
    if x0 is not None: P[0] = [min(max((v - l) / (w or 1.0), 0.0), 1.0) for v, l, w in zip(vec(x0).tolist(), L, W)]
    E = score(P); k = 0; msg, ok = 'Maximum number of iterations has been exceeded.', False; spread = 0.0
    for k in range(1, maxiter + 1):
        b = min(range(NP), key=E.__getitem__); F = mutation if isinstance(mutation, (int, float)) else R.uniform(*mutation)
        def child(i, b):
            r = R.sample(range(NP - 1), 5 if NP > 5 else 4); r = [q + (q >= i) for q in r]; g = P[b] if kind in ('best1', 'best2') else P[r[0]] if kind[:4] == 'rand' else P[i]; p = P[i]; q = [P[z] for z in r]
            if kind in ('best1', 'rand1'): v = [a + F * (c - d) for a, c, d in zip(g, q[1], q[2])]
            elif kind in ('best2', 'rand2'): v = [a + F * (c + d - e - f) for a, c, d, e, f in zip(g, q[1], q[2], q[3], q[-1])]
            else: v = [a + F * (z - a) + F * (c - d) for a, z, c, d in zip(g, P[b], q[1], q[2])]
            j = R.randrange(n)
            if cross == 'bin': t = [v[z] if z == j or R.random() < recombination else p[z] for z in range(n)]
            else:
                t = list(p); z = 0
                while z < n and (z == 0 or R.random() < recombination): t[(j + z) % n] = v[(j + z) % n]; z += 1
            return [a if 0 <= a <= 1 else R.random() for a in t]
        if vectorized or updating == 'deferred':
            C = [child(i, b) for i in range(NP)]
            for i, (t, s) in enumerate(zip(C, score(C))):
                if s <= E[i]: P[i], E[i] = t, s
        else:
            for i in range(NP):
                t = child(i, b); s = score([t])[0]
                if s <= E[i]:
                    P[i], E[i] = t, s
                    if s < E[b]: b = i
        v = [e[1] for e in E]; b = min(range(NP), key=E.__getitem__)
        if max(v) < inf: mean = sum(v) / NP; spread = math.sqrt(sum((a - mean) ** 2 for a in v) / NP); done = spread <= atol + tol * abs(mean)
        else: done = False
        if callback is not None and callback(np.asarray(real(P[b])), convergence=0.0 if spread == 0 else tol / spread) is True: msg = 'callback function requested stop early'; break
        if done: msg, ok = 'Optimization terminated successfully.', True; break
    x, f = np.asarray(real(P[b])), E[b][1]; r = OptimizeResult(x=x, fun=f, nit=k, message=msg, success=ok and E[b][0] == 0, population=np.asarray([real(p) for p in P]), population_energies=np.asarray(v))
    if polish and not all(whole) and E[b][0] == 0:
        f1 = (lambda z: num(np.asarray(func(np.asarray(z).reshape(-1, 1), *args)))) if vectorized else (lambda z: func(z, *args)); fix = [(float(a), float(a)) if q else (l, l + w) for a, q, l, w in zip(x, whole, L, W)]
        s = minimize(f1, x, method='SLSQP' if K else 'L-BFGS-B', bounds=fix, constraints=constraints if K else (), **({'options': {'ftol': 1e-12}} if K else {})); cnt[0] += s.nfev
        if s.fun < f and (not K or K.violation(K.values(s.x)) <= 1e-8): r.x, r.fun = s.x, s.fun
    if K: r.maxcv = E[b][0]
    r.nfev = cnt[0]; return r


def basinhopping(func, x0, niter=100, T=1.0, stepsize=0.5, minimizer_kwargs=None, take_step=None, accept_test=None, callback=None, interval=50, disp=False, niter_success=None, rng=None, *, seed=None, target_accept_rate=0.5, stepwise_factor=0.9, n_iter=None):
    """Random jumps, each followed by a local minimisation, accepted by the Metropolis rule"""
    from vectorphile.optimize import minimize
    R = _rng(seed if rng is None else rng); kw = dict(minimizer_kwargs or {}); niter = niter if n_iter is None else n_iter; r = minimize(func, vec(x0), **kw); calls = r.nfev; x, f = r.x, r.fun; best = r; step = stepsize; ok = same = fails = 0; k = 0; msg = 'requested number of basinhopping iterations completed successfully'
    for k in range(1, niter + 1):
        if take_step is None:
            if k % interval == 0: step = step / stepwise_factor if ok / k > target_accept_rate else step * stepwise_factor
            y = x + np.asarray([R.uniform(-step, step) for _ in range(x.size)])
        else: y = vec(take_step(x.copy()))
        s = minimize(func, y, **kw); calls += s.nfev; fails += not s.success; go = s.fun < f or T > 0 and R.random() < math.exp(min(0.0, -(s.fun - f) / T))
        if accept_test is not None: t = accept_test(f_new=s.fun, x_new=s.x, f_old=f, x_old=x); go = True if t == 'force accept' else go and bool(t)
        if go: x, f = s.x, s.fun; ok += 1
        if go and s.fun < best.fun: best = s; same = 0
        else: same += 1
        if callback is not None and callback(s.x, s.fun, go): msg = 'callback function requested stop early by returning True'; break
        if niter_success and same >= niter_success: msg = 'success condition satisfied'; break
    return OptimizeResult(x=best.x, fun=best.fun, nit=k, nfev=calls, minimization_failures=fails, lowest_optimization_result=best, success=best.success, message=[msg])


def dual_annealing(func, bounds, args=(), maxiter=1000, minimizer_kwargs=None, initial_temp=5230.0, restart_temp_ratio=2e-05, visit=2.62, accept=-5.0, maxfun=1e7, rng=None, no_local_search=False, callback=None, x0=None, *, seed=None):
    """Generalised simulated annealing (Tsallis and Stariolo) with local searches from promising points"""
    from vectorphile.optimize import minimize
    R = _rng(seed if rng is None else rng); lo, hi = _box(bounds); n = lo.size; L, W = lo.tolist(), (hi - lo).tolist(); args = tup(args); cnt = [0]; q = visit
    def f(x): cnt[0] += 1; v = num(func(np.asarray(x), *args)); return v if v == v else inf
    f2 = math.exp((4 - q) * math.log(q - 1)); f3 = math.exp((2 - q) * math.log(2) / (q - 1)); f4p = math.sqrt(math.pi) * f2 / (f3 * (3 - q)); f5 = 1 / (q - 1) - 0.5; f6 = math.pi * (1 - f5) / math.sin(math.pi * (1 - f5)) / math.exp(math.lgamma(2 - f5))
    def jump(t):
        s = math.exp(-(q - 1) * math.log(f6 / (math.exp(math.log(t) / (q - 1)) * f4p)) / (3 - q)); x, y = R.gauss(0, 1) * s, R.gauss(0, 1); v = x / math.exp((q - 1) * math.log(abs(y) or 1e-300) / (3 - q)); return max(min(v, 1e8 * R.random()), -1e8 * R.random()) if abs(v) > 1e8 else v
    def wrap(v, i): return L[i] + math.fmod(math.fmod(v - L[i], W[i]) + W[i], W[i]) if W[i] else L[i]
    kw = dict(minimizer_kwargs or {}); kw.setdefault('method', 'L-BFGS-B')
    def local(x, e):
        r = minimize(func, np.asarray(x), args=args, **{'bounds': list(zip(L, (hi.tolist()))), **kw}); cnt[0] += r.nfev; y = r.x.tolist(); ok = r.fun < e and all(l <= v <= l + w for v, l, w in zip(y, L, W)); return (y, r.fun) if ok else (x, e)
    x = [l + w * R.random() for l, w in zip(L, W)] if x0 is None else vec(x0).tolist(); e = f(x); bx, be = x, e; t1 = math.exp((q - 1) * math.log(2.0)) - 1; k = s = 0; idle = 0; msg = ['Maximum number of iteration reached']; stop = False
    if not no_local_search: bx, be = local(bx, be); x, e = bx, be
    while k < maxiter and not stop:
        t = initial_temp * t1 / (math.exp((q - 1) * math.log(s + 2.0)) - 1)
        if t < initial_temp * restart_temp_ratio: s = 0; x = [l + w * R.random() for l, w in zip(L, W)]; e = f(x); continue
        better = False; low = None
        for j in range(2 * n):
            y = [wrap(v + jump(t), i) for i, v in enumerate(x)] if j < n else [wrap(v + jump(t), i) if i == j - n else v for i, v in enumerate(x)]; v = f(y)
            if v < e:
                x, e = y, v
                if v < be: bx, be, better, idle = y, v, True, 0
            else:
                a = 1 - (1 - accept) * (v - e) / (t / (s + 1))
                if a > 0 and R.random() <= math.exp(math.log(a) / (1 - accept)): x, e = y, v
            if low is None or e < low[1]: low = (x, e)
        if not no_local_search:
            if better: bx, be = local(bx, be); x, e = bx, be
            else:
                idle += 1
                if idle >= 1000 or R.random() < math.exp(max(-700.0, -min(700.0, n * (low[1] - be) / (t / (s + 1))))) and idle > 5:
                    y, v = local(*low); idle = 0
                    if v < be: bx, be = y, v; x, e = y, v
        k += 1; s += 1
        if cnt[0] >= maxfun: msg = ['Maximum number of function call reached during annealing']; break
        if callback is not None and better and callback(np.asarray(bx), be, 0): msg = ['callback function requested stop early by returning True']; stop = True
    return OptimizeResult(x=np.asarray(bx), fun=be, nit=k, nfev=cnt[0], success=True, status=0, message=msg)


def brute(func, ranges, args=(), Ns=20, full_output=0, finish='fmin', disp=False, workers=1):
    """Try every point of a grid, then polish the best one"""
    from vectorphile.optimize import fmin
    ax = []
    for r in ranges:
        if isinstance(r, slice):
            s = r.step or (r.stop - r.start) / Ns; ax.append([r.start + (r.stop - r.start) * i / (int(abs(s)) - 1) for i in range(int(abs(s)))] if isinstance(s, complex) else [r.start + s * i for i in range(max(1, math.ceil((r.stop - r.start) / s - 1e-12)))])
        else: ax.append([r[0] + (r[1] - r[0]) * i / (Ns - 1) for i in range(Ns)])
    args = tup(args); one = len(ax) == 1; val = lambda p: num(func(p[0] if one else np.asarray(p), *args)); P = list(itertools.product(*ax)); J = [val(p) for p in P]; i = min(range(len(P)), key=J.__getitem__); x, f = np.asarray(P[i]), J[i]
    if finish is not None:
        if finish == 'fmin': y = fmin((lambda v: func(float(v[0]), *args)) if one else (lambda v: func(v, *args)), x, disp=False)
        else: r = finish(func, x, args=args); y = vec(r[0] if isinstance(r, tuple) else getattr(r, 'x', r))
        v = val(y.tolist())
        if v < f: x, f = y, v
    x = float(x[0]) if one else x
    if not full_output: return x
    sh = tuple(map(len, ax)); G = np.asarray([[p[d] for p in P] for d in range(len(ax))]); return x, f, G.reshape(sh) if one else G.reshape((len(ax), *sh)), np.asarray(J).reshape(sh)


def direct(func, bounds, *, args=(), eps=1e-4, maxfun=None, maxiter=1000, locally_biased=True, f_min=-inf, f_min_rtol=1e-4, vol_tol=1e-16, len_tol=1e-6, callback=None):
    """DIviding RECTangles (Jones): Lipschitz search over all scales at once"""
    lo, hi = _box(bounds); n = lo.size; L, W = lo.tolist(), (hi - lo).tolist(); args = tup(args); maxfun = maxfun or 1000 * n; cnt = [0]
    def f(c): cnt[0] += 1; v = num(func(np.asarray([l + w * u for l, w, u in zip(L, W, c)]), *args)); return v if v == v else 1e300
    size = (lambda k: 3.0 ** -min(k) / 2) if locally_biased else (lambda k: math.sqrt(sum(9.0 ** -v for v in k)) / 2)
    c = [0.5] * n; best = (f(c), c); G = {}; put = lambda v, c, k: G.setdefault(round(size(k), 15), []).append((v, c, k)); put(best[0], c, (0,) * n); it = 0; st, msg = 2, f'Number of iterations is larger than maxiter={maxiter}'
    for it in range(1, maxiter + 1):
        S = sorted(G); low = [min(range(len(G[s])), key=lambda i: G[s][i][0]) for s in S]; F = [G[s][i][0] for s, i in zip(S, low)]; pick = []
        for a in range(len(S)):
            up = min(((F[b] - F[a]) / (S[b] - S[a]) for b in range(a + 1, len(S))), default=inf); dn = max(((F[a] - F[b]) / (S[a] - S[b]) for b in range(a)), default=0.0)
            if up > 0 and dn <= up and (up == inf or F[a] - up * S[a] <= best[0] - eps * abs(best[0])): pick.append((S[a], low[a]))
        for s, i in pick:
            v, c, k = G[s].pop(i)
            if not G[s]: del G[s]
            m = min(k); dims = [d for d in range(n) if k[d] == m]; h = 3.0 ** -(m + 1); new = []
            for d in dims:
                a, b = list(c), list(c); a[d] -= h; b[d] += h; p, q = f(a), f(b); new.append((min(p, q), d, (p, a), (q, b)))
                for w in ((p, a), (q, b)):
                    if w[0] < best[0]: best = w
            k = list(k)
            for _, d, p, q in sorted(new, key=lambda t: t[0]): k[d] += 1; put(p[0], p[1], tuple(k)); put(q[0], q[1], tuple(k))
            put(v, c, tuple(k))
            if c is best[1] or any(best[1] is w[1] for _, _, *z in new for w in z):
                if 3.0 ** -sum(k) < vol_tol: st, msg = 4, f'The volume of the hyperrectangle containing the lowest function value found is smaller than vol_tol={vol_tol}'
                elif size(k) < len_tol: st, msg = 5, f'The side length measure of the hyperrectangle containing the lowest function value found is smaller than len_tol={len_tol}'
        if callback is not None: callback(np.asarray([l + w * u for l, w, u in zip(L, W, best[1])]))
        if f_min > -inf and (best[0] - f_min) <= f_min_rtol * (abs(f_min) or 1.0): st, msg = 3, f'The best function value found is within a relative error={f_min_rtol} of the (known) global optimum f_min'
        if st in (3, 4, 5): break
        if cnt[0] >= maxfun: st, msg = 1, f'Number of function evaluations done is larger than maxfun={maxfun}'; break
    return OptimizeResult(x=np.asarray([l + w * u for l, w, u in zip(L, W, best[1])]), fun=best[0], nfev=cnt[0], nit=it, status=st, success=st in (3, 4, 5), message=msg)


def shgo(func, bounds, args=(), constraints=None, n=100, iters=1, callback=None, minimizer_kwargs=None, options=None, sampling_method='simplicial', *, workers=1):
    """Every distinct minimum: a low-discrepancy sample whose locally lowest points each start a local minimisation. The minima are in xl and funl, lowest first."""
    from vectorphile.optimize import minimize
    from vectorphile.optimize._constrained import Constraints
    lo, hi = _box(bounds); d = lo.size; L, W = lo.tolist(), (hi - lo).tolist(); args = tup(args); cnt = [0]; g = 1.5
    for _ in range(60): g = (1 + g) ** (1 / (d + 1))
    K = Constraints(constraints, (lo + hi) / 2, (lo, hi)) if constraints else None; kw = {'method': 'SLSQP', **(minimizer_kwargs or {})}; found = []; loc = 0; used = set(); P = []
    for it in range(iters):
        for i in range(len(P), len(P) + n):
            u = [math.fmod(0.5 + (i + 1) * g ** -(j + 1), 1.0) for j in range(d)]; x = np.asarray([l + w * v for l, w, v in zip(L, W, u)])
            if K and K.violation(K.values(x)) > 0.05 * max(1.0, amax(x)): P.append((u, inf)); continue
            cnt[0] += 1; v = num(func(x, *args)); P.append((u, v if v == v else inf))
        near = 2 * d + 2; starts = []
        for i, (u, v) in enumerate(P):
            if v == inf: continue
            q = sorted((sum((a - b) ** 2 for a, b in zip(u, w)), z) for w, z in P)[1:near + 1]
            if all(v <= z for _, z in q): starts.append(i)
        for i in sorted(starts or [min(range(len(P)), key=lambda i: P[i][1])], key=lambda i: P[i][1]):
            if i in used: continue
            used.add(i); s = minimize(func, np.asarray([l + w * v for l, w, v in zip(L, W, P[i][0])]), args=args, bounds=list(zip(L, hi.tolist())), **({'constraints': constraints} if K else {}), **kw); loc += s.nfev
            if (s.success or s.status == 8) and (not K or K.violation(K.values(s.x)) < 1e-6) and all(amax((s.x - y) / np.asarray([w or 1.0 for w in W])) > 1e-4 for y, _ in found): found.append((s.x, s.fun))
        if callback is not None and found: callback(min(found, key=lambda t: t[1])[0])
    if not found: return OptimizeResult(x=None, fun=None, success=False, message='Failed to find a feasible minimizer point.', nfev=cnt[0] + loc, nlfev=loc, nit=iters)
    found.sort(key=lambda t: t[1]); return OptimizeResult(x=found[0][0], fun=found[0][1], xl=np.stack([x for x, _ in found]), funl=np.asarray([f for _, f in found]), success=True, message='Optimization terminated successfully.', nfev=cnt[0] + loc, nlfev=loc, nit=iters)
