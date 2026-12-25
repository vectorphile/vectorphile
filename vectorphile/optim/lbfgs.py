"""L-BFGS: quasi-Newton steps from the last few changes of the gradient."""
from vectorphile._core._load import C as _C
from vectorphile._core import ops as _O
from vectorphile.core.engine import enable_grad, no_grad
from vectorphile.optim.optimizer import Optimizer, calc


class LBFGS(Optimizer):
    """step(closure) runs up to max_iter iterations; closure() clears the gradients, computes the loss and its gradients and returns the loss.
    line_search_fn='strong_wolfe' chooses the length of every step so that the loss falls."""

    def __init__(self, params, lr=1.0, max_iter=20, max_eval=None, tolerance_grad=1e-7, tolerance_change=1e-9, history_size=100, line_search_fn=None):
        if line_search_fn not in (None, 'strong_wolfe'): raise ValueError("line_search_fn is None or 'strong_wolfe'")
        super().__init__(params, dict(lr=lr, max_iter=max_iter, max_eval=max_iter * 5 // 4 if max_eval is None else max_eval, tolerance_grad=tolerance_grad, tolerance_change=tolerance_change,
                                      history_size=history_size, line_search_fn=line_search_fn))
        if len(self.param_groups) != 1: raise ValueError("LBFGS takes one group of parameters")
        self._s = {}

    def _gradient(self): return _O.concatenate([(p.grad._data if p.grad is not None else p._data * 0).astype(calc(p._data), copy=False).reshape(-1) for p in self.param_groups[0]['params']])

    def _place(self, x0, t, d):
        i = 0; x = x0 if d is None else x0 + d * t
        for p in self.param_groups[0]['params']: _C.own(p); p._data[...] = x[i:i + p._data.size].reshape(p._data.shape); i += p._data.size

    def step(self, closure):
        o, s = self.param_groups[0], self._s

        def value():
            with enable_grad(): return float(closure())
        with no_grad():
            first = loss = value(); g = self._gradient(); evals = 1; big = lambda a: float(abs(a).max())
            if big(g) <= o['tolerance_grad']: return first
            d, t, old, H, pairs = s.get('d'), s.get('t'), s.get('g'), s.get('H', 1.0), s.setdefault('pairs', [])
            for n in range(o['max_iter']):
                s['n'] = s.get('n', 0) + 1
                if s['n'] == 1: d, H = -g, 1.0; pairs.clear()
                else:
                    y, q = g - old, d * t; ys = float(y @ q)
                    if ys > 1e-10:
                        if len(pairs) == o['history_size']: pairs.pop(0)
                        pairs.append((y, q, 1 / ys)); H = ys / float(y @ y)
                    r, a = -g, []
                    for y, q, rho in reversed(pairs): a.append(float(q @ r) * rho); r = r - y * a[-1]
                    d = r * H
                    for (y, q, rho), k in zip(pairs, reversed(a)): d = d + q * (k - float(y @ d) * rho)
                old, before = g, loss; t = min(1.0, 1 / float(abs(g).sum())) * o['lr'] if s['n'] == 1 else o['lr']; slope = float(g @ d)
                if slope > -o['tolerance_change']: break
                x0 = _O.concatenate([p._data.astype(calc(p._data), copy=False).reshape(-1) for p in o['params']])
                if o['line_search_fn']:
                    def at(t): self._place(x0, t, d); f = value(); return f, self._gradient()
                    loss, g, t, k = _wolfe(at, t, d, loss, g, slope, o['tolerance_change']); self._place(x0, t, d); evals += k
                else:
                    self._place(x0, t, d)
                    if n != o['max_iter'] - 1: loss = value(); g = self._gradient(); evals += 1
                if evals >= o['max_eval'] or big(g) <= o['tolerance_grad'] or big(d * t) <= o['tolerance_change'] or abs(loss - before) < o['tolerance_change']: break
            s.update(d=d, t=t, g=old, H=H)
        return first

    def state_dict(self): return {**super().state_dict(), 'lbfgs': {**self._s, 'pairs': list(self._s.get('pairs', []))}}
    def load_state_dict(self, d): super().load_state_dict(d); self._s = {**d.get('lbfgs', {}), 'pairs': list(d.get('lbfgs', {}).get('pairs', []))}


def _cubic(x1, f1, g1, x2, f2, g2, lo=None, hi=None):
    """The minimum of the cubic through two points with these slopes, kept within bounds"""
    lo, hi = (min(x1, x2), max(x1, x2)) if lo is None else (lo, hi); a = g1 + g2 - 3 * (f1 - f2) / (x1 - x2); q = a * a - g1 * g2
    if q < 0: return (lo + hi) / 2
    q = q ** 0.5; x = x2 - (x2 - x1) * ((g2 + q - a) / (g2 - g1 + 2 * q)) if x1 <= x2 else x1 - (x1 - x2) * ((g1 + q - a) / (g1 - g2 + 2 * q)); return min(max(x, lo), hi)


def _wolfe(at, t, d, f, g, slope, tol, c1=1e-4, c2=0.9, most=25):
    """A step length for which the loss falls enough and its slope flattens (strong Wolfe conditions)"""
    size = float(abs(d).max()); new, gn = at(t); k = 1; sn = float(gn @ d); t0, f0, g0, s0 = 0.0, f, g, slope; ends, done, i = None, False, 0
    while i < most:
        if new > f + c1 * t * slope or (i > 1 and new >= f0): ends = [(t0, f0, g0, s0), (t, new, gn, sn)]; break
        if abs(sn) <= -c2 * slope: ends = [(t, new, gn, sn)]; done = True; break
        if sn >= 0: ends = [(t0, f0, g0, s0), (t, new, gn, sn)]; break
        lo, hi = t + 0.01 * (t - t0), t * 10; last = t; t = _cubic(t0, f0, s0, t, new, sn, lo, hi); t0, f0, g0, s0 = last, new, gn, sn; new, gn = at(t); k += 1; sn = float(gn @ d); i += 1
    if i == most: ends = [(0.0, f, g, slope), (t, new, gn, sn)]
    slow = False; low = 0 if len(ends) == 1 or ends[0][1] <= ends[1][1] else 1
    while not done and i < most:
        a, b = ends
        if abs(b[0] - a[0]) * size < tol: break
        t = _cubic(a[0], a[1], a[3], b[0], b[1], b[3]); top, bot = max(a[0], b[0]), min(a[0], b[0]); eps = 0.1 * (top - bot)
        if min(top - t, t - bot) < eps:
            if slow or t >= top or t <= bot: t = top - eps if abs(t - top) < abs(t - bot) else bot + eps; slow = False
            else: slow = True
        else: slow = False
        new, gn = at(t); k += 1; sn = float(gn @ d); i += 1; here = (t, new, gn, sn)
        if new > f + c1 * t * slope or new >= ends[low][1]: ends[1 - low] = here; low = 0 if ends[0][1] <= ends[1][1] else 1
        else:
            if abs(sn) <= -c2 * slope: done = True
            elif sn * (ends[1 - low][0] - ends[low][0]) >= 0: ends[1 - low] = ends[low]
            ends[low] = here
    t, f, g, _ = ends[low]; return f, g, t, k
