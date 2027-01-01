"""Differential equations: initial value problems (explicit and stiff) and boundary value problems"""
from __future__ import annotations
import math
import warnings

import vectorphile.numpy as np
from vectorphile.integrate import _tables as K
from vectorphile.optimize._common import OptimizeResult

EPS, inf = 2.220446049250313e-16, math.inf


class ODEintWarning(Warning): pass


def _arr(v):
    if hasattr(v, 'requires_grad'): v = v._cpu_data() if hasattr(v, '_cpu_data') else v._data
    a = np.asarray(v); return a if a.dtype.kind == 'c' else a.astype('float64')
def _rms(v): return math.sqrt(float((np.abs(v) ** 2).sum()) / v.size) if v.size else 0.0


class DenseOutput:
    """The solution inside one step"""
    def __init__(self, t0, t, f): self.t_old, self.t, self.t_min, self.t_max, self.f = t0, t, min(t0, t), max(t0, t), f
    def __call__(self, t):
        if np.ndim(t) == 0: return self.f(float(t))
        return np.stack([self.f(v) for v in np.asarray(t).reshape(-1).tolist()], axis=1)


class OdeSolution:
    """The solution over the whole range, as a function of time"""
    def __init__(self, ts, interpolants, alt_segment=False): self.ts, self.interpolants = np.asarray(ts), interpolants; self._t = [float(v) for v in ts]; self.t_min, self.t_max = min(self._t), max(self._t); self._up = self._t[-1] >= self._t[0]
    def _one(self, t):
        import bisect
        i = bisect.bisect_left(self._t, t) if self._up else bisect.bisect_left([-v for v in self._t], -t); return self.interpolants[min(max(i - 1, 0), len(self.interpolants) - 1)].f(t)
    def __call__(self, t): return self._one(float(t)) if np.ndim(t) == 0 else np.stack([self._one(v) for v in np.asarray(t).reshape(-1).tolist()], axis=1)


class OdeSolver:
    """One step at a time: step() advances t and y until status is 'finished' or 'failed'"""
    order = 4; implicit = False
    def __init__(self, fun, t0, y0, t_bound, max_step=inf, rtol=1e-3, atol=1e-6, vectorized=False, first_step=None, jac=None, jac_sparsity=None, lband=None, uband=None, min_step=0.0, **extra):
        if extra: warnings.warn(f'The following arguments have no effect for a chosen solver: {", ".join(extra)}.', stacklevel=4)
        self.nfev = self.njev = self.nlu = 0; self.t, self.t_old, self.t_bound = float(t0), None, float(t_bound); self.y = _arr(y0).copy(); self.n = self.y.size; self.raw = fun; self.vectorized = vectorized; self.dir = 1.0 if self.t_bound >= self.t else -1.0; self.status = 'running'
        if self.y.ndim != 1: raise ValueError('`y0` must be 1-dimensional.')
        if not bool(np.isfinite(self.y).all()): raise ValueError('All components of the initial state `y0` must be finite.')
        if max_step <= 0: raise ValueError('`max_step` must be positive.')
        self.rtol = np.asarray(rtol, dtype='float64'); self.atol = np.asarray(atol, dtype='float64')
        if bool((self.rtol < 100 * EPS).any()): warnings.warn(f'At least one element of `rtol` is too small. Setting `rtol = np.maximum(rtol, {100 * EPS})`.', stacklevel=4); self.rtol = np.maximum(self.rtol, 100 * EPS)
        if bool((self.atol < 0).any()): raise ValueError('`atol` must be positive.')
        self.rtol = float(self.rtol) if self.rtol.ndim == 0 else self.rtol; self.atol = float(self.atol) if self.atol.ndim == 0 else self.atol; self.max_step = max_step; self.jac_ = jac; self.f = self.fun(self.t, self.y); self.h = self._first() if first_step is None else float(first_step); self._begin()
    def fun(self, t, y):
        self.nfev += 1; r = _arr(self.raw(t, y.reshape(-1, 1) if self.vectorized else y)).reshape(-1)
        if r.size != self.n: raise ValueError(f'`fun` must return an array of the same length as `y0` ({self.n}), not {r.size}.')
        return r
    def _begin(self): pass
    def scale(self, a, b=None): m = np.abs(a) if b is None else np.maximum(np.abs(a), np.abs(b)); return self.atol + m * self.rtol
    def _first(self):
        span = abs(self.t_bound - self.t)
        if not self.n: return inf
        if span == 0: return 0.0
        s = self.scale(self.y); d0, d1 = _rms(self.y / s), _rms(self.f / s); h = min(1e-6 if d0 < 1e-5 or d1 < 1e-5 else 0.01 * d0 / d1, span); f1 = self.fun(self.t + h * self.dir, self.y + (h * self.dir) * self.f); d2 = _rms((f1 - self.f) / s) / h
        return min(100 * h, max(1e-6, h * 1e-3) if d1 <= 1e-15 and d2 <= 1e-15 else (0.01 / max(d1, d2)) ** (1 / (getattr(self, "error_order", self.order) + 1)), span, self.max_step)
    def step(self):
        if self.status != 'running': raise RuntimeError('Attempt to step on a failed or finished solver.')
        if self.n == 0 or self.t == self.t_bound: self.t_old, self.t = self.t, self.t_bound; self.status = 'finished'; self._dense = lambda y=self.y: DenseOutput(self.t_old, self.t, lambda t: y); return None
        t = self.t
        if not self._step(): self.status = 'failed'; return 'Required step size is less than spacing between numbers.'
        self.t_old = t
        if self.dir * (self.t - self.t_bound) >= 0: self.status = 'finished'
        return None
    def dense_output(self): return self._dense()
    @property
    def step_size(self): return None if self.t_old is None else abs(self.t - self.t_old)
    def _tiny(self): return 10 * abs(math.nextafter(self.t, self.dir * inf) - self.t)
    def jacobian(self, t, y, f):
        self.njev += 1
        if self.jac_ is not None: J = _arr(self.jac_(t, y) if callable(self.jac_) else self.jac_.toarray() if hasattr(self.jac_, 'toarray') else self.jac_); return J.toarray() if hasattr(J, 'toarray') else J
        s = self.atol + np.abs(y) * self.rtol; h = np.sqrt(EPS) * np.maximum(np.abs(y), np.minimum(s, 1.0) + 1e-8); k = self.nfev; Y = y.reshape(-1, 1) + np.diag(h); d = (Y - y.reshape(-1, 1)).sum(axis=1)
        if self.vectorized: F = _arr(self.raw(t, Y))
        else: F = np.stack([self.fun(t, Y[:, i]) for i in range(self.n)], axis=1); self.nfev = k + self.n
        return (F - f.reshape(-1, 1)) / d


class _RungeKutta(OdeSolver):
    def _error(self, k, h, s): return _rms((self.Ec @ k) * h / s)
    def _begin(self): self.Am = [np.asarray(r) for r in self.A]; self.Bm = np.asarray(self.B); self.Ec = np.asarray(self.E) if self.E else None; self.limits = 0
    def _step(self):
        low = self._tiny(); h = min(max(self.h, low), self.max_step); rejected = False; t, y, n = self.t, self.y, len(self.B); p = -1 / (self.error_order + 1)
        while True:
            if h < low: return False
            tn = t + h * self.dir
            if self.dir * (tn - self.t_bound) > 0: tn = self.t_bound
            H = tn - t; h = abs(H); k = [self.f]
            for i in range(1, n): k.append(self.fun(t + self.C[i] * H, y + H * (self.Am[i] @ np.stack(k))))
            M = np.stack(k); yn = y + H * (self.Bm @ M); fn = self.fun(tn, yn); s = self.scale(y, yn); e = self._error(np.concatenate([M, fn.reshape(1, -1)]), H, s)
            if e < 1:
                g = 10.0 if e == 0 else min(10.0, 0.9 * e ** p); g = min(1.0, g) if rejected else g; break
            h *= max(0.2, 0.9 * e ** p) if e == e and e < inf else 0.2; rejected = True
        self.K = M; self._last = (t, y, H, fn); self.stage = y + H * (self.Am[-1] @ np.stack(k[:-1])) if self.stiff_test else None
        if self.stiff_test:                                              # Hairer's test: is the step held back by stability, not accuracy?
            d = yn - self.stage if self.B[-1] else None; q = _rms(d) if d is not None else 0.0; lam = h * _rms(fn - k[-1]) / q if q else 0.0; self.limits = self.limits + 1 if lam > 3.25 else max(0, self.limits - 0.17) if self.limits < 1 else self.limits - 0.17
        self.t, self.y, self.f, self.h = tn, yn, fn, h * g; self.fn = fn; return True
    stiff_test = False
    def _dense(self):
        t0, y0, H, fn = self._last; Q = np.concatenate([self.K, fn.reshape(1, -1)]).T @ np.asarray(self.P); m = len(self.P[0])
        return DenseOutput(t0, t0 + H, lambda t: (lambda x: y0 + H * (Q @ np.asarray([x ** (i + 1) for i in range(m)])))((t - t0) / H))


class RK23(_RungeKutta):
    order, error_order = 3, 2; C = (0, 1 / 2, 3 / 4); A = ((0.0,), (1 / 2,), (0.0, 3 / 4)); B = (2 / 9, 1 / 3, 4 / 9); E = (5 / 72, -1 / 12, -1 / 9, 1 / 8); P = ((1.0, -4 / 3, 5 / 9), (0.0, 1.0, -2 / 3), (0.0, 4 / 3, -8 / 9), (0.0, -1.0, 1.0))


class RK45(_RungeKutta):
    order, error_order = 5, 4; C = (0, 1 / 5, 3 / 10, 4 / 5, 8 / 9, 1)
    A = ((0.0,), (1 / 5,), (3 / 40, 9 / 40), (44 / 45, -56 / 15, 32 / 9), (19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729), (9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656))
    B = (35 / 384, 0.0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84); E = (-71 / 57600, 0.0, 71 / 16695, -71 / 1920, 17253 / 339200, -22 / 525, 1 / 40)
    P = ((1.0, -8048581381 / 2820520608, 8663915743 / 2820520608, -12715105075 / 11282082432), (0.0, 0.0, 0.0, 0.0), (0.0, 131558114200 / 32700410799, -68118460800 / 10900136933, 87487479700 / 32700410799), (0.0, -1754552775 / 470086768, 14199869525 / 1410260304, -10690763975 / 1880347072),
         (0.0, 127303824393 / 49829197408, -318862633887 / 49829197408, 701980252875 / 199316789632), (0.0, -282668133 / 205662961, 2019193451 / 616988883, -1453857185 / 822651844), (0.0, 40617522 / 29380423, -110615467 / 29380423, 69997945 / 29380423))


class DOP853(_RungeKutta):
    order, error_order = 8, 7; C, A, B, E = K.C[:12], K.A[:12], K.B, None
    def _begin(self): super()._begin(); self.e3, self.e5 = np.asarray(K.E3), np.asarray(K.E5)
    def _error(self, k, h, s):
        a, b = (self.e5 @ k) / s, (self.e3 @ k) / s; p, q = float((np.abs(a) ** 2).sum()), float((np.abs(b) ** 2).sum()); d = p + 0.01 * q; return abs(h) * p / math.sqrt(d * self.n) if d > 0 else 0.0
    def _dense(self):
        t0, y0, H, fn = self._last; k = [*self.K, fn]
        for i in range(13, 16): k.append(self.fun(t0 + K.C[i] * H, y0 + H * (np.asarray(K.A[i]) @ np.stack(k))))
        d = self.y - y0; F = [d, H * k[0] - d, 2 * d - H * (fn + k[0]), *(H * (np.asarray(K.D) @ np.stack(k)))]
        def f(t):
            x = (t - t0) / H; y = d * 0.0
            for i, v in enumerate(reversed(F)): y = (y + v) * (x if i % 2 == 0 else 1 - x)
            return y + y0
        return DenseOutput(t0, t0 + H, f)


_S6 = math.sqrt(6); _MU = 3 + 3 ** (2 / 3) - 3 ** (1 / 3), complex(3 + 0.5 * (3 ** (1 / 3) - 3 ** (2 / 3)), -0.5 * (3 ** (5 / 6) + 3 ** (7 / 6)))
_T = ((0.09443876248897524, -0.14125529502095421, 0.03002919410514742), (0.25021312296533332, 0.20412935229379994, -0.38294211275726192), (1.0, 1.0, 0.0))
_TI = ((4.17871859155190428, 0.32768282076106237, 0.52337644549944951), (-4.17871859155190428, -0.32768282076106237, 0.47662355450055044), (0.50287263494578682, -2.57192694985560522, 0.59603920482822492))


class Radau(OdeSolver):
    """Implicit Runge-Kutta of order 5 (Radau IIA), for stiff problems"""
    order = 3; implicit = True
    def _begin(self): self.J = self.jacobian(self.t, self.y, self.f); self.fresh = True; self.LU = None; self.old = None; self.sol = None; self.tol = max(10 * EPS / _least(self.rtol), min(0.03, _least(self.rtol) ** 0.5)); self.I = np.eye(self.n); self.T, self.TI = np.asarray(_T), np.asarray(_TI)
    def _factor(self, h): self.nlu += 2; self.LU = np.linalg.inv(self.I * (_MU[0] / h) - self.J), np.linalg.inv(self.I.astype('complex128') * (_MU[1] / h) - self.J), h
    def _newton(self, t, y, h, Z, s):
        C = ((4 - _S6) / 10, (4 + _S6) / 10, 1.0); W = self.TI @ Z; was = None; rate = None
        for k in range(6):
            F = np.stack([self.fun(t + c * h, y + Z[i]) for i, c in enumerate(C)])
            if not bool(np.isfinite(F).all()): return False, k + 1, Z, None
            G = self.TI @ F; a = G[0] - W[0] * (_MU[0] / h); b = (G[1].astype('complex128') + G[2] * 1j) - (W[1].astype('complex128') + W[2] * 1j) * (_MU[1] / h); da = self.LU[0] @ a; db = self.LU[1] @ b
            D = np.stack([da, db.real, db.imag]); size = _rms(D / s); rate = size / was if was else None
            if rate is not None and (rate >= 1 or rate ** (6 - k) / (1 - rate) * size > self.tol): return False, k + 1, Z, rate
            W = W + D; Z = self.T @ W
            if size == 0 or rate is not None and rate / (1 - rate) * size < self.tol: return True, k + 1, Z, rate
            was = size
        return False, 6, Z, rate
    def _step(self):
        t, y, f = self.t, self.y, self.f; low = self._tiny(); h = min(max(self.h, low), self.max_step); rejected = False
        if h != self.h: self.old = None
        while True:
            if h < low: return False
            tn = t + h * self.dir
            if self.dir * (tn - self.t_bound) > 0: tn = self.t_bound
            H = tn - t; h = abs(H); s = self.scale(y); C = ((4 - _S6) / 10, (4 + _S6) / 10, 1.0); Z = np.zeros((3, self.n)) if self.sol is None else np.stack([self.sol.f(t + c * H) - y for c in C])
            while True:
                if self.LU is None or self.LU[2] != H: self._factor(H)
                ok, k, Z, rate = self._newton(t, y, H, Z, s)
                if ok or self.fresh: break
                self.J = self.jacobian(t, y, f); self.fresh = True; self.LU = None
            if not ok: h *= 0.5; self.LU = None; continue
            yn = y + Z[2]; ZE = np.asarray([(-13 - 7 * _S6) / 3, (-13 + 7 * _S6) / 3, -1 / 3]) @ Z / H; e = self.LU[0] @ (f + ZE); s = self.scale(y, yn); err = _rms(e / s); safe = 0.9 * 13 / (12 + k)
            if rejected and err > 1: e = self.LU[0] @ (self.fun(t, y + e) + ZE); err = _rms(e / s)
            def factor():
                m = 1.0 if self.old is None or err == 0 else h / self.old[0] * (self.old[1] / err) ** 0.25; return min(1.0, m) * (err ** -0.25 if err else inf)
            if err > 1: h *= max(0.2, safe * factor()); self.LU = None; rejected = True; continue
            break
        again = self.jac_ is None or callable(self.jac_); again = again and k > 2 and rate is not None and rate > 1e-3; g = min(10.0, safe * factor())
        if not again and g < 1.2: g = 1.0
        else: self.LU = None
        fn = self.fun(tn, yn)
        if again: self.J = self.jacobian(tn, yn, fn); self.fresh = True
        else: self.fresh = not (self.jac_ is None or callable(self.jac_))
        self.old = (h, max(err, 1e-300)); P = np.asarray([[13 / 3 + 7 * _S6 / 3, -23 / 3 - 22 * _S6 / 3, 10 / 3 + 5 * _S6], [13 / 3 - 7 * _S6 / 3, -23 / 3 + 22 * _S6 / 3, 10 / 3 - 5 * _S6], [1 / 3, -8 / 3, 10 / 3]]); Q = Z.T @ P
        self.sol = DenseOutput(t, tn, lambda v: (lambda x: y + Q @ np.asarray([x, x * x, x ** 3]))((v - t) / H)); self.t, self.y, self.f, self.h = tn, yn, fn, h * g; return True
    def _dense(self): return self.sol


def _least(v): return v if isinstance(v, float) else float(np.asarray(v).min())


class BDF(OdeSolver):
    """Backward differentiation formulas of order 1 to 5 with changing steps (the quasi-constant step NDF form), for stiff problems"""
    order = 1; implicit = True
    def _begin(self):
        k = (0, -0.1850, -1 / 9, -0.0823, -0.0415, 0); g = [0.0]
        for i in range(1, 6): g.append(g[-1] + 1 / i)
        self.gamma, self.alpha, self.errc = g, [(1 - a) * b for a, b in zip(k, g)], [a * b + 1 / (i + 1) for i, (a, b) in enumerate(zip(k, g))]
        self.D = [self.y, self.f * (self.h * self.dir)] + [self.y * 0.0] * 6; self.q = 1; self.same = 0; self.LU = None; self.J = self.jacobian(self.t, self.y, self.f); self.tol = max(10 * EPS / _least(self.rtol), min(0.03, _least(self.rtol) ** 0.5)); self.I = np.eye(self.n)
    def _rescale(self, f):
        q = self.q
        def R(x):
            M = [[1.0] * (q + 1)]
            for i in range(1, q + 1): M.append([0.0, *(M[-1][j] * (i - 1 - x * j) / i for j in range(1, q + 1))])
            return np.asarray(M)
        self.D[:q + 1] = list((R(f) @ R(1.0)).T @ np.stack(self.D[:q + 1])); self.LU = None; self.same = 0
    def _step(self):
        t, D = self.t, self.D; low = self._tiny(); h = self.h
        if h > self.max_step: self._rescale(self.max_step / h); h = self.max_step
        elif h < low: self._rescale(low / h); h = low
        fresh = self.jac_ is not None and not callable(self.jac_)
        while True:
            if h < low: return False
            q = self.q; tn = t + h * self.dir
            if self.dir * (tn - self.t_bound) > 0: tn = self.t_bound; self._rescale(abs(tn - t) / h)
            H = tn - t; h = abs(H); S = np.stack(D[:q + 1]); yp = S.sum(axis=0); s = self.scale(yp); psi = (np.asarray(self.gamma[1:q + 1]) @ S[1:]) / self.alpha[q]; c = H / self.alpha[q]
            while True:
                if self.LU is None: self.LU = np.linalg.inv(self.I - c * self.J); self.nlu += 1
                d = yp * 0.0; y = yp; was = None; ok = False
                for k in range(1, 5):
                    f = self.fun(tn, y)
                    if not bool(np.isfinite(f).all()): break
                    dy = self.LU @ (c * f - psi - d); size = _rms(dy / s); rate = size / was if was else None
                    if rate is not None and (rate >= 1 or rate ** (5 - k) / (1 - rate) * size > self.tol): break
                    y = y + dy; d = d + dy
                    if size == 0 or rate is not None and rate / (1 - rate) * size < self.tol: ok = True; break
                    was = size
                if ok or fresh: break
                self.J = self.jacobian(tn, yp, self.fun(tn, yp)); fresh = True; self.LU = None
            if not ok: self._rescale(0.5); h *= 0.5; continue
            safe = 0.9 * 9 / (8 + k); s = self.scale(y); err = _rms(self.errc[q] * d / s)
            if err > 1: g = max(0.2, safe * err ** (-1 / (q + 1))); self._rescale(g); h *= g; continue
            break
        self.same += 1; D[q + 2] = d - D[q + 1]; D[q + 1] = d
        for i in range(q, -1, -1): D[i] = D[i] + D[i + 1]
        self.t, self.y, self.h = tn, y, h; self._shape = (tn, h * self.dir, q, list(D[:q + 1]))
        if self.same < q + 1: return True
        lo = _rms(self.errc[q - 1] * D[q] / s) if q > 1 else inf; hi = _rms(self.errc[q + 1] * D[q + 2] / s) if q < 5 else inf; F = [inf if e == 0 else e ** (-1 / (q + i)) if e < inf else 0.0 for i, e in enumerate((lo, err, hi))]; b = max(range(3), key=F.__getitem__)
        self.q = q + b - 1; g = min(10.0, safe * F[b]); self._rescale(g); self.h = h * g; return True
    def _dense(self):
        tn, H, q, D = self._shape
        def f(t):
            y, p = D[0], 1.0
            for j in range(q): p *= (t - (tn - H * j)) / (H * (j + 1)); y = y + p * D[j + 1]
            return y
        return DenseOutput(self.t_old, tn, f)


class LSODA:
    """Chooses by itself: starts with an explicit method and changes to BDF when stability, not accuracy, limits the step"""
    def __init__(self, fun, t0, y0, t_bound, **k): self.a = (fun, t_bound, k); k2 = {n: v for n, v in k.items() if n not in ('jac', 'lband', 'uband', 'min_step', 'jac_sparsity')}; self.s = _Watched(fun, t0, y0, t_bound, **k2); self.base = [0, 0, 0]; self.steps = 0
    def __getattr__(self, n): return getattr(self.__dict__['s'], n)
    nfev = property(lambda self: self.base[0] + self.s.nfev); njev = property(lambda self: self.base[1] + self.s.njev); nlu = property(lambda self: self.base[2] + self.s.nlu)
    def step(self):
        s = self.s; self.steps += 1
        if isinstance(s, RK45) and s.status == 'running' and (s.limits >= 8 or self.steps == 3000):
            f, b, k = self.a; self.base = [self.base[0] + s.nfev, self.base[1], self.base[2]]; self.s = BDF(f, s.t, s.y, b, **{**k, 'first_step': min(max(s.h * 0.1, s._tiny()), abs(b - s.t)) or None})
        return self.s.step()
    def dense_output(self): return self.s.dense_output()


class _Watched(RK45): stiff_test = True


METHODS = {'RK23': RK23, 'RK45': RK45, 'DOP853': DOP853, 'Radau': Radau, 'BDF': BDF, 'LSODA': LSODA}


def solve_ivp(fun, t_span, y0, method='RK45', t_eval=None, dense_output=False, events=None, vectorized=False, args=None, **options):
    """Solve dy/dt = fun(t, y) over t_span. 'Radau' and 'BDF' are for stiff problems, 'LSODA' decides by itself."""
    from vectorphile.optimize._scalar import brentq
    if method not in METHODS and not (isinstance(method, type) and issubclass(method, (OdeSolver, LSODA))): raise ValueError(f'`method` must be one of {list(METHODS)} or OdeSolver class.')
    t0, tf = map(float, t_span); y0 = _arr(y0); y0 = y0.reshape(1) if y0.ndim == 0 else y0; g = fun
    if args is not None:
        if not isinstance(args, (tuple, list)): raise TypeError(f'Supplied \'args\' cannot be unpacked. Please supply `args` as a tuple (e.g. `args=({args},)`)')
        g = lambda t, y: fun(t, y, *args)
        if callable(options.get('jac')): j = options['jac']; options['jac'] = lambda t, y: j(t, y, *args)
    ev = [] if events is None else [events] if callable(events) else list(events); E = [(lambda t, y, e=e: float(e(t, y, *(args or ())))) for e in ev]; stop = [(lambda v: inf if v is None or v is False else 1 if v is True else int(v))(getattr(e, 'terminal', None)) for e in ev]; way = [getattr(e, 'direction', 0) or 0 for e in ev]
    if t_eval is not None:
        te = np.asarray(t_eval, dtype='float64').reshape(-1).tolist(); d = 1 if tf >= t0 else -1
        if any(v < min(t0, tf) or v > max(t0, tf) for v in te): raise ValueError('Values in `t_eval` are not within `t_span`.')
        if any((b - a) * d <= 0 for a, b in zip(te, te[1:])): raise ValueError('Values in `t_eval` are not properly sorted.')
    s = (METHODS.get(method, method) if isinstance(method, str) else method)(g, t0, y0, tf, vectorized=vectorized, **options); up = tf >= t0; ts, ys = ([t0], [s.y]) if t_eval is None else ([], []); knots, parts = [t0], []; at = 0; now = [e(t0, s.y) for e in E]; hit_t, hit_y = [[] for _ in E], [[] for _ in E]; status = None; message = None
    while status is None:
        message = s.step()
        if s.status == 'finished': status = 0
        elif s.status == 'failed': status = -1; break
        a, t, y = s.t_old, s.t, s.y; sol = None
        if dense_output: sol = s.dense_output(); parts.append(sol)
        if E:
            new = [e(t, y) for e in E]; act = [i for i, (p, q) in enumerate(zip(now, new)) if (p <= 0 <= q and way[i] >= 0 or p >= 0 >= q and way[i] <= 0)]
            if act:
                sol = sol or s.dense_output(); roots = sorted(((brentq(lambda v: E[i](v, sol.f(v)), a, t, xtol=4 * EPS, rtol=4 * EPS) if now[i] * new[i] < 0 else a if now[i] == 0 else t, i) for i in act), key=lambda r: r[0] if up else -r[0])
                for r, i in roots:
                    hit_t[i].append(r); hit_y[i].append(sol.f(r))
                    if len(hit_t[i]) >= stop[i]: status = 1; t, y = r, sol.f(r); break
            now = new
        if t_eval is None: ts.append(t); ys.append(y)
        else:
            while at < len(te) and (te[at] <= t if up else te[at] >= t): sol = sol or s.dense_output(); ts.append(te[at]); ys.append(sol.f(te[at])); at += 1
        knots.append(t)
    msg = {0: 'The solver successfully reached the end of the integration interval.', 1: 'A termination event occurred.'}.get(status, message); n = s.y.size
    return OptimizeResult(t=np.asarray(ts, dtype='float64'), y=np.stack(ys, axis=1) if ys else np.zeros((n, 0)), sol=OdeSolution(knots, parts) if dense_output and parts else None, t_events=[np.asarray(v, dtype='float64') for v in hit_t] if ev else None, y_events=[np.stack(v) if v else np.zeros(0) for v in hit_y] if ev else None, nfev=s.nfev, njev=s.njev, nlu=s.nlu, status=status, message=msg, success=status >= 0)


def odeint(func, y0, t, args=(), Dfun=None, col_deriv=0, full_output=0, ml=None, mu=None, rtol=None, atol=None, tcrit=None, h0=0.0, hmax=0.0, hmin=0.0, ixpr=0, mxstep=0, mxhnil=0, mxordn=12, mxords=5, printmessg=0, tfirst=False):
    """Solve dy/dt = func(y, t) at the times t; one row per time"""
    args = args if isinstance(args, tuple) else (args,); T = _arr(t).reshape(-1).tolist(); f = (lambda u, y: func(u, y, *args)) if tfirst else (lambda u, y: func(y, u, *args)); y0 = _arr(y0).reshape(-1); o = {'rtol': 1.49012e-8 if rtol is None else rtol, 'atol': 1.49012e-8 if atol is None else atol}
    if Dfun is not None: D = (lambda u, y: Dfun(u, y, *args)) if tfirst else (lambda u, y: Dfun(y, u, *args)); o['jac'] = (lambda u, y: _arr(D(u, y)).T) if col_deriv else D
    if h0: o['first_step'] = h0
    if hmax: o['max_step'] = hmax
    if len(T) < 2 or T[-1] == T[0]: Y = np.stack([y0] * len(T)); r = None
    else:
        r = solve_ivp(f, (T[0], T[-1]), y0, 'LSODA', t_eval=T, **o); Y = r.y.T
        if not r.success: warnings.warn(r.message, ODEintWarning, stacklevel=2); Y = np.concatenate([Y, np.zeros((len(T) - Y.shape[0], y0.size)) + math.nan]) if Y.shape[0] < len(T) else Y
    return (Y, {'nfe': r.nfev if r else 0, 'nje': r.njev if r else 0, 'message': 'Integration successful.' if r is None or r.success else r.message}) if full_output else Y


class ode:
    """The older step-by-step interface"""
    def __init__(self, f, jac=None): self.f, self.jac, self.o, self.m, self.fa, self.ja = f, jac, {}, 'LSODA', (), (); self.t, self._y, self.ok = 0.0, np.zeros(0), True
    y = property(lambda self: self._y)
    def set_integrator(self, name, **k): self.m = {'vode': 'BDF' if k.get('method') == 'bdf' else 'LSODA', 'zvode': 'BDF', 'lsoda': 'LSODA', 'dopri5': 'RK45', 'dop853': 'DOP853'}[name]; self.o = {'rtol': 1e-6, 'atol': 1e-12, **{a: b for a, b in k.items() if a in ('rtol', 'atol', 'max_step', 'first_step') and b}}; return self
    def set_initial_value(self, y, t=0.0): self._y = _arr(y).reshape(-1); self.t = float(t); return self
    def set_f_params(self, *a): self.fa = a; return self
    def set_jac_params(self, *a): self.ja = a; return self
    def successful(self): return self.ok
    def integrate(self, t, step=False, relax=False):
        o = dict(self.o)
        if self.jac and METHODS[self.m] in (BDF, LSODA): o['jac'] = lambda u, y: self.jac(u, y, *self.ja)
        r = solve_ivp(lambda u, y: self.f(u, y, *self.fa), (self.t, t), self._y, self.m, **o); self.ok = r.success; self._y = r.y[:, -1]; self.t = float(r.t[-1]); return self._y


class _Spline:
    """piecewise cubic from values and slopes"""
    def __init__(self, x, y, d): self.x, self.y, self.d = x, y, d; self._x = x.tolist()
    def __call__(self, t, nu=0):
        import bisect
        s = np.ndim(t) == 0; T = [float(t)] if s else np.asarray(t).reshape(-1).tolist(); i = np.asarray([min(max(bisect.bisect_right(self._x, v) - 1, 0), len(self._x) - 2) for v in T], dtype='int64'); j = i + 1; h = self.x[j] - self.x[i]; u = (np.asarray(T) - self.x[i]) / h; a, b, p, q = self.y[:, i], self.y[:, j], self.d[:, i] * h, self.d[:, j] * h; c2, c3 = 3 * (b - a) - 2 * p - q, 2 * (a - b) + p + q
        r = a + u * (p + u * (c2 + u * c3)) if nu == 0 else (p + u * (2 * c2 + 3 * u * c3)) / h; return r[:, 0] if s else r


def solve_bvp(fun, bc, x, y, p=None, S=None, fun_jac=None, bc_jac=None, tol=1e-3, max_nodes=1000, verbose=0, bc_tol=None):
    """Solve y' = fun(x, y) with bc(y(a), y(b)) = 0 by fourth-order collocation, refining the mesh until the residuals are below tol"""
    x, y = _arr(x), _arr(y); n = y.shape[0]; P = np.zeros(0) if p is None else _arr(p).reshape(-1); k = P.size; bct = tol if bc_tol is None else bc_tol
    if y.ndim != 2 or y.shape[1] != x.size: raise ValueError(f'`y` is expected to have {x.size} columns, but actually has {y.shape[-1]}.')
    if bool((x[1:] <= x[:-1]).any()): raise ValueError('`x` must be strictly increasing.')
    if S is not None: raise NotImplementedError('A singular term S is not supported.')
    f = (lambda x, y, p: _arr(fun(x, y, p))) if k else (lambda x, y, p: _arr(fun(x, y))); b = (lambda u, v, p: _arr(bc(u, v, p)).reshape(-1)) if k else (lambda u, v, p: _arr(bc(u, v)).reshape(-1))
    if f(x, y, P).shape != y.shape: raise ValueError(f'`fun` return is expected to have shape {y.shape}, but actually has {f(x, y, P).shape}.')
    if b(y[:, 0], y[:, -1], P).size != n + k: raise ValueError(f'`bc` return is expected to have shape {(n + k,)}, but actually has {b(y[:, 0], y[:, -1], P).shape}.')
    def dfun(x, y, f0, p):
        """derivatives by y, shape (n, n, m), and by p, shape (n, k, m)"""
        if fun_jac is not None: r = fun_jac(x, y, p) if k else fun_jac(x, y); return (_arr(r[0]), _arr(r[1])) if k else (_arr(r), None)
        J = []
        for i in range(n): h = math.sqrt(EPS) * (1 + np.abs(y[i])); z = y.copy(); z[i] = y[i] + h; J.append((f(x, z, p) - f0) / (z[i] - y[i]))
        Q = []
        for i in range(k): h = math.sqrt(EPS) * (1 + abs(float(p[i]))); q = p.copy(); q[i] = float(p[i]) + h; Q.append((f(x, y, q) - f0) / h)
        return np.stack(J, axis=1), np.stack(Q, axis=1) if k else None
    def dbc(u, v, p):
        if bc_jac is not None: r = bc_jac(u, v, p) if k else bc_jac(u, v); return [_arr(q) for q in r] + ([] if k else [None])
        c = b(u, v, p); out = []
        for w in range(2 + bool(k)):
            a = (u, v, p)[w]; J = []
            for i in range(a.size): h = math.sqrt(EPS) * (1 + abs(float(a[i]))); z = a.copy(); z[i] = float(a[i]) + h; q = [u, v, p]; q[w] = z; J.append((b(*q) - c) / h)
            out.append(np.stack(J, axis=1))
        return out + ([] if k else [None])
    def colloc(x, h, y, p): fy = f(x, y, p); ym = 0.5 * (y[:, 1:] + y[:, :-1]) - 0.125 * h * (fy[:, 1:] - fy[:, :-1]); fm = f(x[:-1] + 0.5 * h, ym, p); return y[:, 1:] - y[:, :-1] - h / 6 * (fy[:, :-1] + fy[:, 1:] + 4 * fm), fy, ym, fm
    def matrix(x, h, y, p, fy, ym, fm):
        m = x.size; J, Jp = dfun(x, y, fy, p); M, Mp = dfun(x[:-1] + 0.5 * h, ym, fm, p); A = np.zeros((n * m + k, n * m + k)); I = np.eye(n).reshape(n, n, 1); J0, J1 = J[:, :, :-1], J[:, :, 1:]; mul = lambda a, b: np.einsum('ijm,jkm->ikm', a, b)
        L = -I - h / 6 * (J0 + 2 * M) - h * h / 12 * mul(M, J0); R = I - h / 6 * (J1 + 2 * M) + h * h / 12 * mul(M, J1)
        L, R = np.transpose(L, (2, 0, 1)), np.transpose(R, (2, 0, 1))
        for i in range(m - 1): r = i * n; A[r:r + n, r:r + n] = L[i]; A[r:r + n, r + n:r + 2 * n] = R[i]
        if k: G = -h / 6 * (Jp[:, :, :-1] + Jp[:, :, 1:] + 4 * Mp) + h * h / 12 * mul(M, Jp[:, :, 1:] - Jp[:, :, :-1]); A[:n * (m - 1), n * m:] = np.transpose(G, (2, 0, 1)).reshape(-1, k)
        a, c, d = dbc(y[:, 0], y[:, -1], p); A[n * (m - 1):, :n] = a; A[n * (m - 1):, n * (m - 1):n * m] = c
        if k: A[n * (m - 1):, n * m:] = d
        return A
    status = nit = 0
    while True:
        m = x.size; h = x[1:] - x[:-1]; r, fy, ym, fm = colloc(x, h, y, P); c = b(y[:, 0], y[:, -1], P); lim = 2 / 3 * h * 5e-2 * tol; singular = False; inv = None; njev = 0
        for _ in range(8):
            if inv is None:
                try: inv = np.linalg.inv(matrix(x, h, y, P, fy, ym, fm)); njev += 1
                except np.linalg.LinAlgError: singular = True; break
                if not bool(np.isfinite(inv).all()): singular = True; break
                res = np.concatenate([r.T.reshape(-1), c]); s = inv @ res; cost = float(s @ s)
            a = 1.0
            for t in range(5):
                yn = y - a * s[:n * m].reshape(m, n).T; pn = P - a * s[n * m:] if k else P; r, fy, ym, fm = colloc(x, h, yn, pn); c = b(yn[:, 0], yn[:, -1], pn); res = np.concatenate([r.T.reshape(-1), c]); sn = inv @ res; cn = float(sn @ sn)
                if cn < (1 - 2 * a * 0.2) * cost: break
                if t < 4: a *= 0.5
            y, P = yn, pn
            if njev == 4 and a < 1: break
            if bool((np.abs(r) < lim * (1 + np.abs(fm))).all()) and bool((np.abs(c) < bct).all()): break
            if a == 1.0: s, cost = sn, cn
            else: inv = None
        nit += 1; sol = _Spline(x, y, fy); mid = x[:-1] + 0.5 * h; w = 0.5 * h * math.sqrt(3 / 7); total = (1.5 * r / h / (1 + np.abs(fm))) ** 2 * (32 / 45)
        for z in (mid + w, mid - w): v = sol(z); g = f(z, v, P); total = total + 49 / 90 * ((sol(z, 1) - g) / (1 + np.abs(g))) ** 2
        rms = np.sqrt(0.5 * total.sum(axis=0)); bcr = float(np.abs(c).max()) if c.size else 0.0
        if singular: status = 2; break
        R = rms.tolist(); one = sum(tol < v < 100 * tol for v in R); two = sum(v >= 100 * tol for v in R)
        if m + one + 2 * two > max_nodes: status = 1; break
        if one + two == 0:
            if bcr <= bct: status = 0; break
            if nit >= 10: status = 3; break
            continue
        X = x.tolist(); new = [X[0]]
        for i, v in enumerate(R): d = X[i + 1] - X[i]; new += [X[i] + d / 2] if tol < v < 100 * tol else [X[i] + d / 3, X[i] + 2 * d / 3] if v >= 100 * tol else []; new.append(X[i + 1])
        x = np.asarray(new); y = sol(x)
    return OptimizeResult(sol=sol, p=P if k else None, x=x, y=y, yp=fy, rms_residuals=rms, niter=nit, status=status, success=status == 0, message=['The algorithm converged to the desired accuracy.', 'The maximum number of mesh nodes is exceeded.', 'A singular Jacobian encountered when solving the collocation system.', 'The solver was unable to satisfy boundary conditions tolerance on iteration 10.'][status])
