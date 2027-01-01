"""Linear and integer programming, and the assignment problem"""
from __future__ import annotations
import heapq
import math

import vectorphile.numpy as np
from vectorphile.optimize._common import Bounds, LinearConstraint, OptimizeResult, amax, inf, mat, vec

_LP = {0: 'Optimization terminated successfully.', 1: 'Iteration limit reached.', 2: 'The problem is infeasible.', 3: 'The problem is unbounded.', 4: 'Numerical difficulties encountered.'}


def _simplex(T, basis, cols, maxiter):
    """Pivot the tableau T (its last row holds the reduced costs, its last column the values) until it is optimal: (status, pivots)"""
    m = len(basis); stall = 0
    for k in range(maxiter):
        z = T[-1, :cols]; j = int(np.argmin(z))
        if float(z[j]) >= -1e-9: return 0, k
        if stall > 50: j = int(np.nonzero(z < -1e-9)[0][0])              # Bland's rule ends any cycle
        c = T[:m, j]; ok = c > 1e-9
        if not bool(ok.any()): return 3, k
        q = np.where(ok, np.maximum(T[:m, -1], 0.0) / np.where(ok, c, 1.0), inf); t = float(q.min()); tie = np.nonzero(q <= t + 1e-12 * max(1.0, t))[0].tolist()
        i = min(tie, key=lambda r: basis[r]) if stall > 50 else max(tie, key=lambda r: float(c[r])); stall = stall + 1 if t <= 1e-12 else 0
        row = T[i] / float(T[i, j]); col = T[:, j].copy(); col[i] = 0.0; T[i] = row; T -= np.outer(col, row); T[:, j] = 0.0; T[i, j] = 1.0; basis[i] = j
    return 1, maxiter


def _lp(c, Au, bu, Ae, be, lo, hi, maxiter=None):
    """min c x with Au x <= bu, Ae x = be, lo <= x <= hi: (status, x, value, pivots, row multipliers)"""
    n = c.size; L, U = lo.tolist(), hi.tolist()
    if any(l > u for l, u in zip(L, U)): return 2, None, None, 0, None
    S = np.zeros((n, n + sum(l == -inf and u == inf for l, u in zip(L, U)))); base = np.zeros(n); k = n; cap = []     # x = base + S y with y >= 0
    for i, (l, u) in enumerate(zip(L, U)):
        if l > -inf:
            S[i, i] = 1.0; base[i] = l
            if u < inf: cap.append((i, u - l))
        elif u < inf: S[i, i] = -1.0; base[i] = u
        else: S[i, i] = 1.0; S[i, k] = -1.0; k += 1
    N = S.shape[1]; E = np.zeros((len(cap), N))
    for r, (i, _) in enumerate(cap): E[r, i] = 1.0
    mu, me, mb = Au.shape[0], Ae.shape[0], len(cap); m = mu + me + mb; A = np.concatenate([Au @ S, E, Ae @ S]); b = np.concatenate([bu - Au @ base, np.asarray([w for _, w in cap], dtype='float64').reshape(-1), be - Ae @ base]); d = S.T @ c
    if m == 0:
        if bool((d < -1e-12).any()): return 3, None, None, 0, None
        return 0, base, float(c @ base), 0, np.zeros(0)
    w = np.maximum(np.abs(A).max(axis=1), 0.0); w = np.where(w > 0, w, 1.0); A = A / w.reshape(-1, 1); b = b / w; ns = mu + mb
    M = np.zeros((m, N + ns)); M[:, :N] = A
    for i in range(ns): M[i, N + i] = 1.0
    sg = np.where(b < 0, -1.0, 1.0); M = M * sg.reshape(-1, 1); b = b * sg; sgl = sg.tolist()
    need = [i for i in range(m) if i >= ns or sgl[i] < 0]; T = np.zeros((m + 1, N + ns + len(need) + 1)); T[:m, :N + ns] = M; T[:m, -1] = b; basis = [N + i for i in range(m)]
    for q, i in enumerate(need): T[i, N + ns + q] = 1.0; basis[i] = N + ns + q
    mx = maxiter or 50 * (m + N) + 1000; its = 0
    if need:
        at = np.asarray(need, dtype='int64'); T[-1] = -T[at].sum(axis=0); T[-1, N + ns:-1] = 0.0; st, its = _simplex(T, basis, N + ns, mx)
        if st == 1: return 1, None, None, its, None
        if -float(T[-1, -1]) > 1e-8 * max(1.0, amax(b)): return 2, None, None, its, None
        for i in range(m):                                               # drive leftover artificial variables out, or drop their redundant rows
            if basis[i] >= N + ns:
                r = np.abs(T[i, :N + ns]); j = int(np.argmax(r))
                if float(r[j]) > 1e-9: row = T[i] / float(T[i, j]); col = T[:, j].copy(); col[i] = 0.0; T[i] = row; T -= np.outer(col, row); basis[i] = j
        keep = [i for i in range(m) if basis[i] < N + ns]
    else: keep = list(range(m))
    at = np.asarray(keep, dtype='int64'); full = np.concatenate([d, np.zeros(ns)]); bs = [basis[i] for i in keep]; T2 = np.zeros((len(keep) + 1, N + ns + 1)); T2[:-1, :-1] = T[at][:, :N + ns]; T2[:-1, -1] = T[at][:, -1]
    ib = np.asarray(bs, dtype='int64'); T2[-1, :-1] = full; T2[-1] -= full[ib] @ T2[:-1]; T2[-1, ib] = 0.0
    st, k2 = _simplex(T2, bs, N + ns, mx); its += k2
    if st: return st, None, None, its, None
    y = np.zeros(N + ns); ib = np.asarray(bs, dtype='int64'); Mb = M[:, ib]                 # solve once more from the original data, free of accumulated rounding
    yb = np.linalg.lstsq(Mb, b, rcond=None)[0]; tab = T2[:-1, -1]
    if amax(yb - tab) > 1e-6 * max(1.0, amax(tab)): yb = tab
    y[ib] = np.maximum(yb, 0.0); x = base + S @ y[:N]; dual = np.linalg.lstsq(Mb.T, full[ib], rcond=None)[0] * sg / w
    return 0, x, float(c @ x), its, dual


def _dense(A): return A.toarray() if hasattr(A, 'toarray') else A


def linprog(c, A_ub=None, b_ub=None, A_eq=None, b_eq=None, bounds=(0, None), method='highs', callback=None, options=None, x0=None, integrality=None):
    """min c x with A_ub x <= b_ub, A_eq x = b_eq and bounds (by default x >= 0). Solved by the simplex method, whatever `method` says."""
    if method not in ('highs', 'highs-ds', 'highs-ipm', 'interior-point', 'revised simplex', 'simplex'): raise ValueError(f"Unknown solver '{method}'")
    c = vec(c); n = c.size; none = np.zeros((0, n)); e = np.zeros(0)
    Au, bu = (none, e) if A_ub is None else (mat(_dense(A_ub)), vec(b_ub)); Ae, be = (none, e) if A_eq is None else (mat(_dense(A_eq)), vec(b_eq))
    for A, b, s in ((Au, bu, 'ub'), (Ae, be, 'eq')):
        if A.shape[1] != n: raise ValueError(f'Invalid input for linprog: A_{s} must have exactly two dimensions, and the number of columns in A_{s} must be equal to the size of c')
        if A.shape[0] != b.size: raise ValueError(f'Invalid input for linprog: b_{s} must be a 1-D array; b_{s} must not have more than one non-singleton dimension and the number of rows in A_{s} must equal the number of values in b_{s}')
    B = [(0, None)] * n if bounds is None else [tuple(bounds)] * n if len(bounds) == 2 and not any(isinstance(v, (tuple, list)) for v in bounds) and not hasattr(bounds, 'dtype') else [tuple(p) for p in (bounds.tolist() if hasattr(bounds, 'tolist') else bounds)]
    if len(B) == 1: B = B * n
    if len(B) != n: raise ValueError('Invalid input for linprog: the number of bounds must equal the size of c')
    f = lambda v, d: d if v is None or v != v else float(v); lo, hi = np.asarray([f(p[0], -inf) for p in B]), np.asarray([f(p[1], inf) for p in B])
    if integrality is not None and bool((np.asarray(integrality) != 0).any()): r = _branch(c, Au, bu, Ae, be, lo, hi, np.broadcast_to(np.asarray(integrality), (n,)).tolist(), options or {})
    else: r = _lp(c, Au, bu, Ae, be, lo, hi, (options or {}).get('maxiter'))
    st, x, v, k, dual = r[:5]; out = OptimizeResult(x=x, fun=v, success=st == 0, status=st, message=_LP[st], nit=k)
    if x is not None:
        out.slack = bu - Au @ x; out.con = be - Ae @ x
        if len(r) > 5: out.mip_gap, out.mip_node_count, out.mip_dual_bound = r[5]
        elif dual is not None:
            mu, me = bu.size, be.size; yu = dual[:mu]; ye = dual[dual.size - me:]; rc = c - (Au.T @ yu if mu else 0.0) - (Ae.T @ ye if me else 0.0)
            out.ineqlin = OptimizeResult(residual=out.slack, marginals=yu); out.eqlin = OptimizeResult(residual=out.con, marginals=ye); out.lower = OptimizeResult(residual=x - lo, marginals=np.where(x <= lo + 1e-9, np.maximum(rc, 0.0), 0.0)); out.upper = OptimizeResult(residual=hi - x, marginals=np.where(x >= hi - 1e-9, np.minimum(rc, 0.0), 0.0))
    return out


def _branch(c, Au, bu, Ae, be, lo, hi, kind, o):
    """Branch and bound, best bound first with dives; kind: 1 integer, 2 semi-continuous, 3 semi-integer"""
    n = c.size; whole = [i for i in range(n) if kind[i] in (1, 3)]; semi = [i for i in range(n) if kind[i] in (2, 3)]; gap = o.get('mip_rel_gap', 0.0) or 0.0; limit = o.get('node_limit') or 200000
    lo, hi = lo.copy(), hi.copy()
    for i in whole:
        if i not in semi: lo[i] = math.ceil(float(lo[i]) - 1e-9) if float(lo[i]) > -inf else -inf; hi[i] = math.floor(float(hi[i]) + 1e-9) if float(hi[i]) < inf else inf
    top = {i: (float(lo[i]), float(hi[i])) for i in semi}
    for i in semi: lo[i] = min(float(lo[i]), 0.0)
    exact = all(kind[i] in (1, 3) for i in range(n) if float(c[i]) != 0) and all(float(v) == round(float(v)) for v in c.tolist()) # then the objective is a whole number
    r = _lp(c, Au, bu, Ae, be, lo, hi); its = r[3]
    if r[0]: return r
    best, bx, heap, count, nodes = inf, None, [(r[2], 0, r[1], lo, hi)], 1, 0; status = 0
    def cut(v): return (math.ceil(v - 1e-6) if exact else v) >= best - max(1e-9 * max(1.0, abs(best)), gap * abs(best))
    while heap:
        v, _, x, lo, hi = heapq.heappop(heap)
        while True:                                                       # dive along the more promising child
            if cut(v): break
            nodes += 1
            if nodes > limit: heap = [(v, 0, x, lo, hi), *heap]; status = 1; break
            X = x.tolist(); j, far = None, 1e-6
            for i in whole:
                d = abs(X[i] - round(X[i]))
                if d > far: j, far = i, d
            half = None
            if j is None:
                for i in semi:
                    if 1e-7 < X[i] < top[i][0] - 1e-7: half = i; break
            if j is None and half is None:
                for i in whole: X[i] = float(round(X[i]))
                y = np.asarray(X); best, bx = float(c @ y), y; break
            i = j if j is not None else half; kids = []
            for side in (0, 1):
                l, h = lo.copy(), hi.copy()
                if j is None: h[i], l[i] = (0.0, l[i]) if side == 0 else (h[i], top[i][0])
                elif side == 0: h[i] = math.floor(X[i])
                else: l[i] = math.ceil(X[i])
                s = _lp(c, Au, bu, Ae, be, l, h); its += s[3]
                if s[0] == 0 and not cut(s[2]): kids.append((s[2], side, s[1], l, h))
            if not kids: break
            near = 1 if j is not None and X[i] - math.floor(X[i]) > 0.5 else 0; kids.sort(key=lambda q: (q[0], q[1] != near))
            if len(kids) > 1: count += 1; heapq.heappush(heap, (kids[1][0], count, *kids[1][2:]))
            v, _, x, lo, hi = kids[0]
        if status: break
    if bx is None: return (status or 2), None, None, its, None
    low = min([best, *(h[0] for h in heap)]) if status else best
    return status, bx, best, its, None, (abs(best - low) / max(abs(best), 1e-300) if best != low else 0.0, nodes, low)


def milp(c, *, integrality=None, bounds=None, constraints=None, options=None):
    """Mixed-integer linear programming by branch and bound"""
    c = vec(c); n = c.size; b = bounds if bounds is not None else Bounds(0, inf); b = b if isinstance(b, Bounds) else Bounds(*b); lo, hi = (np.broadcast_to(np.asarray(v, dtype='float64'), (n,)).copy() for v in (b.lb, b.ub)); Au, bu, Ae, be = [], [], [], []
    K = [] if constraints is None else [constraints] if isinstance(constraints, LinearConstraint) or isinstance(constraints, tuple) and not all(isinstance(q, (tuple, LinearConstraint)) for q in constraints) else constraints
    for k in K:
        k = k if isinstance(k, LinearConstraint) else LinearConstraint(*k); A = k.A; m = A.shape[0]; L, U = (np.broadcast_to(np.asarray(v, dtype='float64'), (m,)).tolist() for v in (k.lb, k.ub))
        for i in range(m):
            if L[i] == U[i]: Ae.append(A[i]); be.append(L[i]); continue
            if U[i] < inf: Au.append(A[i]); bu.append(U[i])
            if L[i] > -inf: Au.append(-A[i]); bu.append(-L[i])
    o = options or {}; none = np.zeros((0, n)); w = [0] * n if integrality is None else np.broadcast_to(np.asarray(integrality), (n,)).tolist()
    r = _branch(c, np.stack(Au) if Au else none, np.asarray(bu, dtype='float64').reshape(-1), np.stack(Ae) if Ae else none, np.asarray(be, dtype='float64').reshape(-1), lo, hi, w, o); g = r[5] if len(r) > 5 else (None, None, None)
    return OptimizeResult(x=r[1], fun=r[2], success=r[0] == 0, status=r[0], message=_LP[r[0]], mip_node_count=g[1], mip_dual_bound=g[2], mip_gap=g[0])


def linear_sum_assignment(cost_matrix, maximize=False):
    """The cheapest one-to-one assignment of rows to columns (Jonker and Volgenant's shortest augmenting paths)"""
    C = np.asarray(cost_matrix, dtype='float64')
    if C.ndim != 2: raise ValueError(f'expected a matrix (2-D array), got a {C.ndim} array')
    if maximize: C = -C
    flip = C.shape[0] > C.shape[1]; C = C.T.copy() if flip else C.copy(); n, m = C.shape
    if n == 0: return np.zeros(0, dtype='int64'), np.zeros(0, dtype='int64')
    if bool(np.isnan(C).any()) or bool((C == -inf).any()): raise ValueError('matrix contains invalid numeric entries')
    u = [0.0] * n; v = np.zeros(m); row = [-1] * m; col = [-1] * n
    for s in range(n):
        d = np.zeros(m) + inf; path = np.zeros(m) - 1; done = np.zeros(m); i, low, seen = s, 0.0, []
        while True:
            t = C[i] - v + (low - u[i]); less = (t < d) & (done == 0); d = np.where(less, t, d); path = np.where(less, float(i), path)
            w = np.where(done > 0, inf, d); j = int(np.argmin(w)); low = float(w[j])
            if low == inf: raise ValueError('cost matrix is infeasible')
            if row[j] < 0: near = np.nonzero(w <= low)[0].tolist(); j = next((q for q in near if row[q] < 0), j)
            done[j] = 1.0; seen.append(j)
            if row[j] < 0: break
            i = row[j]
        D = d.tolist(); u[s] += low
        for q in seen[:-1]: u[row[q]] += low - D[q]; v[q] = float(v[q]) - (low - D[q])
        P = path.tolist()
        while True:
            i = int(P[j]); row[j] = i; col[i], j = j, col[i]
            if i == s: break
    if flip: o = sorted(range(n), key=col.__getitem__); return np.asarray([col[i] for i in o], dtype='int64'), np.asarray(o, dtype='int64')
    return np.arange(n), np.asarray(col, dtype='int64')
