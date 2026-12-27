"""Nelder and Mead's simplex search, for likelihoods of a few parameters."""
import math


def minimize_simplex(f, x0, tol=1e-9, most=None):
    n = len(x0); most = most or 400 * n; pts = [list(map(float, x0))]
    for i in range(n): p = list(pts[0]); p[i] = p[i] * 1.05 if p[i] else 0.00025; pts.append(p)
    v = [f(p) for p in pts]; calls = n + 1
    for again in range(3):                                      # restarted: a simplex can collapse before the lowest point
        while calls < most * (again + 1):
            o = sorted(range(n + 1), key=lambda i: v[i] if v[i] == v[i] else math.inf); pts, v = [pts[i] for i in o], [v[i] for i in o]
            if max(abs(pts[i][j] - pts[0][j]) for i in range(1, n + 1) for j in range(n)) <= tol * max(1.0, max(map(abs, pts[0]))) and abs(v[-1] - v[0]) <= tol * max(1.0, abs(v[0])) * 1e-3: break
            c = [sum(p[j] for p in pts[:-1]) / n for j in range(n)]; at = lambda t: [c[j] + t * (pts[-1][j] - c[j]) for j in range(n)]
            r = at(-1.0); fr = f(r); calls += 1
            if fr < v[0]: e = at(-2.0); fe = f(e); calls += 1; pts[-1], v[-1] = (e, fe) if fe < fr else (r, fr); continue
            if fr < v[-2]: pts[-1], v[-1] = r, fr; continue
            q = at(-0.5) if fr < v[-1] else at(0.5); fq = f(q); calls += 1
            if fq < min(fr, v[-1]): pts[-1], v[-1] = q, fq; continue
            pts = [pts[0]] + [[pts[0][j] + 0.5 * (p[j] - pts[0][j]) for j in range(n)] for p in pts[1:]]; v = [v[0]] + [f(p) for p in pts[1:]]; calls += n
        i = min(range(n + 1), key=lambda i: v[i] if v[i] == v[i] else math.inf); best, low = pts[i], v[i]; pts = [best]
        if again == 2: break
        for j in range(n): p = list(best); p[j] = p[j] * 1.02 if p[j] else 0.001; pts.append(p)
        v = [low] + [f(p) for p in pts[1:]]
        if again and last - low <= 1e-12 * max(1.0, abs(low)): break
        last = low
    return best, low
