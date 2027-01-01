"""Linear systems in continuous and discrete time: their three forms, simulation, responses, pole placement"""
from __future__ import annotations
import copy
import math
import warnings

import vectorphile.numpy as np
from vectorphile.scipy._base import result as _result
from vectorphile.signal._design import _arr, _l, freqs, freqs_zpk, freqz, freqz_zpk, normalize, tf2zpk, zpk2tf


def _m(x):
    a = np.atleast_2d(np.asarray(x)); return a if a.dtype.kind in 'fc' else a.astype('float64')
def _expm(a): from vectorphile.scipy.linalg import expm; return expm(a)


# ── forms
def abcd_normalize(A=None, B=None, C=None, D=None):
    if A is None and B is None and C is None: raise ValueError('Dimension n is undefined for parameters A = B = C = None!')
    if B is None and D is None: raise ValueError('Dimension p is undefined for parameters B = D = None!')
    if C is None and D is None: raise ValueError('Dimension q is undefined for parameters C = D = None!')
    A, B, C, D = (np.zeros((0, 0)) if v is None else _m(v) for v in (A, B, C, D)); n = A.shape[0] or B.shape[0] or C.shape[1]; p = B.shape[1] or D.shape[1]; q = C.shape[0] or D.shape[0]; out = []
    for name, v, s in (('A', A, (n, n)), ('B', B, (n, p)), ('C', C, (q, n)), ('D', D, (q, p))):
        v = v if v.size else np.zeros(s)
        if v.shape != s: raise ValueError(f'Parameter {name} has shape {v.shape} but should be {s}!')
        out.append(v)
    return tuple(out)
def tf2ss(num, den):
    num, den = normalize(num, den); num = np.atleast_2d(num); K = den.size
    if num.shape[1] > K: raise ValueError('Improper transfer function. `num` is longer than `den`.')
    num = np.concatenate([np.zeros((num.shape[0], K - num.shape[1])), num], 1); D = num[:, :1].copy()
    if K == 1: return np.zeros((1, 1)), np.zeros((1, D.shape[1])), np.zeros((D.shape[0], 1)), D
    A = np.eye(K - 1, k=-1) + (0j if den.dtype.kind == 'c' else 0.0); A[0] = -den[1:]; return A, np.eye(K - 1, 1), num[:, 1:] - D * den[1:].reshape(1, -1), D
def _charpoly(A):
    r = np.asarray([1.0]); w = np.linalg.eigvals(A).tolist() if A.size else []
    from vectorphile.signal._design import _poly
    return _arr(_poly(w)) if w else r
def ss2tf(A, B, C, D, input=0):
    A, B, C, D = abcd_normalize(A, B, C, D)
    if input >= D.shape[1]: raise ValueError('System does not have the input specified.')
    B, D = B[:, input:input + 1], D[:, input:input + 1]; den = _charpoly(A)
    if not B.size and not C.size: return D.reshape(-1), den
    return np.stack([_charpoly(A - B @ C[k:k + 1]) + (D[k, 0] - 1) * den for k in range(D.shape[0])]), den
def zpk2ss(z, p, k): return tf2ss(*zpk2tf(z, p, k))
def ss2zpk(A, B, C, D, input=0): return tf2zpk(*ss2tf(A, B, C, D, input=input))


class _System:
    """What systems of all forms have in common"""
    inputs = outputs = None; dt = None
    _kw = property(lambda s: {} if s.dt is None else {'dt': s.dt})
    zeros = property(lambda s: s.to_zpk().zeros); poles = property(lambda s: s.to_zpk().poles)
    def _as_ss(self): return self if isinstance(self, StateSpace) else self.to_ss()
    def _as_tf(self): return self if isinstance(self, TransferFunction) else self.to_tf()
    def _as_zpk(self): return self if isinstance(self, ZerosPolesGain) else self.to_zpk()
    def __repr__(self): return f'{type(self).__name__}(\n' + ''.join(f'{getattr(self, n)!r},\n' for n in self._parts) + f'dt: {self.dt!r}\n)'


def _make(cls, system, names):
    k = {2: TransferFunction, 3: ZerosPolesGain, 4: StateSpace}.get(len(system))
    if k is None: raise ValueError(f'`system` needs to be a system or have 2 (num, den), 3 (zeros, poles, gain) or 4 (A, B, C, D) arrays; got {len(system)}.')
    return k(*system, **names)
class lti(_System):
    """A system in continuous time, from (num, den), (zeros, poles, gain) or (A, B, C, D)"""
    def __new__(cls, *system): return _make(cls, system, {}) if cls is lti else object.__new__(cls)
    def __init__(self, *system): pass
    def impulse(self, X0=None, T=None, N=None): return impulse(self, X0, T, N)
    def step(self, X0=None, T=None, N=None): return step(self, X0, T, N)
    def output(self, U, T, X0=None): return lsim(self, U, T, X0)
    def bode(self, w=None, n=100): return bode(self, w, n)
    def freqresp(self, w=None, n=10000): return freqresp(self, w, n)
    def to_discrete(self, dt, method='zoh', alpha=None): s = cont2discrete(tuple(getattr(self, n) for n in self._parts), dt, method, alpha); return self._form(*s[:-1], dt=dt)
class dlti(_System):
    """A system in discrete time; dt is the time between samples"""
    def __new__(cls, *system, dt=True): return _make(cls, system, {'dt': dt}) if cls is dlti else object.__new__(cls)
    def __init__(self, *system, dt=True): pass
    def impulse(self, x0=None, t=None, n=None): return dimpulse(self, x0, t, n)
    def step(self, x0=None, t=None, n=None): return dstep(self, x0, t, n)
    def output(self, u, t, x0=None): return dlsim(self, u, t, x0)
    def bode(self, w=None, n=100): return dbode(self, w, n)
    def freqresp(self, w=None, n=10000, whole=False): return dfreqresp(self, w, n, whole)


class _Form:
    def __new__(cls, *system, dt=None):
        if len(system) == 1 and isinstance(system[0], _System): return getattr(system[0], cls._to)()
        s = object.__new__(cls if issubclass(cls, (lti, dlti)) else cls._kinds[dt is not None]); s.dt = dt; return s
    def __init__(self, *system, dt=None):
        if len(system) == 1 and isinstance(system[0], _System): return
        if len(system) != len(self._parts): raise ValueError(f'{type(self).__name__} takes {len(self._parts)} arrays')
        self._set(*system)
    def _self(self): return copy.deepcopy(self)


class TransferFunction(_Form, _System):
    """Polynomials num / den"""
    _parts, _to = ('num', 'den'), 'to_tf'
    def _set(self, num, den): self._num, self._den = normalize(num, den); self._sizes()
    def _sizes(self): self.inputs = 1; self.outputs = self._num.shape[0] if self._num.ndim > 1 else 1
    @property
    def num(self): return self._num
    @num.setter
    def num(self, v): self._num = np.atleast_1d(np.asarray(v)); self._sizes()
    @property
    def den(self): return self._den
    @den.setter
    def den(self, v): self._den = np.atleast_1d(np.asarray(v))
    def to_tf(self): return self._self()
    def to_zpk(self): return ZerosPolesGain(*tf2zpk(self.num, self.den), **self._kw)
    def to_ss(self): return StateSpace(*tf2ss(self.num, self.den), **self._kw)
class ZerosPolesGain(_Form, _System):
    """Zeros, poles and a gain"""
    _parts, _to = ('zeros', 'poles', 'gain'), 'to_zpk'; zeros = poles = None
    def _set(self, z, p, k): self.zeros, self.poles, self.gain = np.atleast_1d(np.asarray(z)), np.atleast_1d(np.asarray(p)), k; self.inputs = 1; self.outputs = self.zeros.shape[0] if self.zeros.ndim > 1 else 1
    def to_tf(self): return TransferFunction(*zpk2tf(self.zeros, self.poles, self.gain), **self._kw)
    def to_zpk(self): return self._self()
    def to_ss(self): return StateSpace(*zpk2ss(self.zeros, self.poles, self.gain), **self._kw)
class StateSpace(_Form, _System):
    """x' = A x + B u, y = C x + D u; systems multiply (one after the other) and add (side by side)"""
    _parts, _to = ('A', 'B', 'C', 'D'), 'to_ss'; __array_priority__ = 100.0; __array_ufunc__ = None
    def _set(self, *abcd): self.A, self.B, self.C, self.D = abcd_normalize(*abcd)
    inputs = property(lambda s: s.B.shape[-1]); outputs = property(lambda s: s.C.shape[0])
    def to_ss(self): return self._self()
    def to_tf(self, **k): return TransferFunction(*ss2tf(self.A, self.B, self.C, self.D, **k), **self._kw)
    def to_zpk(self, **k): return ZerosPolesGain(*ss2zpk(self.A, self.B, self.C, self.D, **k), **self._kw)
    def _with(self, *abcd): return StateSpace(*abcd, **self._kw)
    def _other(self, o):
        if isinstance(o, StateSpace):
            if type(o) is not type(self): raise TypeError(f'Cannot combine {type(self)} and {type(o)}')
            if o.dt != self.dt: raise TypeError('Cannot combine systems with different `dt`.')
            return True
        return isinstance(o, (int, float, complex)) or hasattr(o, 'shape')
    def __mul__(self, o):
        if not self._other(o): return NotImplemented
        if not isinstance(o, StateSpace): f = lambda m: m @ np.asarray(o) if np.ndim(o) else m * o; return self._with(self.A, f(self.B), self.C, f(self.D))
        return self._with(np.block([[self.A, self.B @ o.C], [np.zeros((o.A.shape[0], self.A.shape[0])), o.A]]), np.concatenate([self.B @ o.D, o.B]), np.concatenate([self.C, self.D @ o.C], 1), self.D @ o.D)
    def __rmul__(self, o):
        if isinstance(o, StateSpace) or not self._other(o): return NotImplemented
        f = lambda m: np.asarray(o) @ m if np.ndim(o) else m * o; return self._with(self.A, self.B, f(self.C), f(self.D))
    def __neg__(self): return self._with(self.A, self.B, -self.C, -self.D)
    def __add__(self, o):
        if not self._other(o): return NotImplemented
        if isinstance(o, StateSpace): n, m = self.A.shape[0], o.A.shape[0]; return self._with(np.block([[self.A, np.zeros((n, m))], [np.zeros((m, n)), o.A]]), np.concatenate([self.B, o.B]), np.concatenate([self.C, o.C], 1), self.D + o.D)
        o = np.atleast_2d(np.asarray(o))
        if o.shape != self.D.shape: raise ValueError(f'Cannot add systems with incompatible dimensions ({self.D.shape} and {o.shape})')
        return self._with(self.A, self.B, self.C, self.D + o)
    __radd__ = __add__
    def __sub__(self, o): return self + (-o) if self._other(o) else NotImplemented
    def __rsub__(self, o): return (-self) + o if self._other(o) else NotImplemented
    def __truediv__(self, o):
        if isinstance(o, StateSpace) or not self._other(o): return NotImplemented
        if np.ndim(o): raise ValueError('Cannot divide StateSpace by non-scalar arrays')
        return self * (1 / o)
for _k in (TransferFunction, ZerosPolesGain, StateSpace):
    _k._kinds = tuple(type(_k.__name__ + n, (_k, b), {'__module__': __name__, '__doc__': _k.__doc__, '__new__': _Form.__new__, '__init__': _Form.__init__}) for n, b in (('Continuous', lti), ('Discrete', dlti))); _k._form = _k
del _k


def _given(system, kind, name):
    if isinstance(system, _System):
        if not isinstance(system, kind): raise AttributeError(f"{name} can only be used with {'continuous' if kind is lti else 'discrete'}-time systems.")
        return system
    return lti(*system) if kind is lti else dlti(*system[:-1], dt=system[-1])
def cont2discrete(system, dt, method='zoh', alpha=None):
    """A continuous system sampled every dt"""
    if hasattr(system, 'to_discrete'): return system.to_discrete(dt=dt, method=method, alpha=alpha)
    if len(system) == 2: return (*ss2tf(*cont2discrete(tf2ss(*system), dt, method, alpha)[:4]), dt)
    if len(system) == 3: return (*ss2zpk(*cont2discrete(zpk2ss(*system), dt, method, alpha)[:4]), dt)
    if len(system) != 4: raise ValueError('First argument must either be a tuple of 2 (tf), 3 (zpk), or 4 (ss) arrays.')
    a, b, c, d = map(_m, system); n, m = a.shape[0], b.shape[1]; I = np.eye(n); fixed = {'bilinear': 0.5, 'tustin': 0.5, 'euler': 0.0, 'forward_diff': 0.0, 'backward_diff': 1.0}
    if method == 'gbt' or method in fixed:
        al = fixed.get(method, alpha)
        if al is None: raise ValueError('Alpha parameter must be specified for the generalized bilinear transform (gbt) method')
        if not 0 <= al <= 1: raise ValueError('Alpha parameter must be within the interval [0,1] for the gbt method')
        M = I - al * dt * a; bd = np.linalg.solve(M, dt * b); return np.linalg.solve(M, I + (1 - al) * dt * a), bd, np.linalg.solve(M.T, c.T).T, d + al * (c @ bd), dt
    if method == 'zoh': E = _expm(np.block([[a * dt, b * dt], [np.zeros((m, n + m))]])); return E[:n, :n].copy(), E[:n, n:].copy(), c, d, dt
    if method == 'foh': E = _expm(np.block([[a * dt, b * dt, np.zeros((n, m))], [np.zeros((m, n + m)), np.eye(m)], [np.zeros((m, n + 2 * m))]])); A, g = E[:n, :n].copy(), E[:n, n + m:]; return A, E[:n, n:n + m] - g + A @ g, c, d + c @ g, dt
    if method == 'impulse':
        if not np.allclose(d, 0): raise ValueError('Impulse method is only applicable to strictly proper systems')
        A = _expm(a * dt); return A, A @ b * dt, c, c @ b * dt, dt
    raise ValueError(f"Unknown transformation method '{method}'")


# ── simulation
def _march(x, A, F, n):
    """x[i + 1] = A x[i] + F[i], for n states"""
    A = [[(j, v) for j, v in enumerate(r) if v] for r in A.tolist()]; out = [x]; F = F.tolist() if F is not None else None
    for i in range(n - 1): f = F[i] if F else [0.0] * len(x); x = [sum(v * x[j] for j, v in r) + f[k] for k, r in enumerate(A)]; out.append(x)
    c = any(isinstance(v, complex) for r in out for v in r); return np.asarray(out, dtype='complex128' if c else 'float64').reshape(n, len(x))
def lsim(system, U, T, X0=None, interp=True):
    """The output of a continuous system for an input given at evenly spaced times: (times, output, states)"""
    s = _given(system, lti, 'lsim')._as_ss(); A, B, C, D = s.A, s.B, s.C, s.D; T = np.atleast_1d(np.asarray(T)).astype('float64'); n, m = B.shape; N = T.size
    if T.ndim != 1: raise ValueError('T must be a rank-1 array.')
    x = [0.0] * n if X0 is None else _l(X0); t0 = float(T[0])
    if len(x) != n: raise ValueError(f'X0 must have {n} values')
    if t0 < 0: raise ValueError('Initial time must be nonnegative')
    if t0 > 0: x = (_expm(A * t0) @ np.asarray(x).reshape(-1, 1)).reshape(-1).tolist()
    idle = U is None or not bool(np.any(np.asarray(U)))
    if not idle:
        U = _m(np.atleast_1d(np.asarray(U)).reshape(-1, 1)) if np.ndim(U) < 2 else _m(U)
        if U.shape[0] != N: raise ValueError('U must have the same number of rows as elements in T.')
        if U.shape[1] != m: raise ValueError('System does not define that many inputs.')
    F, Ad = None, A
    if N > 1:
        dt = float(T[1]) - t0
        if not np.allclose(np.diff(T), dt): raise ValueError('Time steps are not equally spaced.')
        if idle: Ad = _expm(A * dt)
        elif interp: E = _expm(np.block([[A * dt, B * dt, np.zeros((n, m))], [np.zeros((m, n + m)), np.eye(m)], [np.zeros((m, n + 2 * m))]])); Ad, g = E[:n, :n], E[:n, n + m:]; F = U[:-1] @ (E[:n, n:n + m] - g).T + U[1:] @ g.T
        else: E = _expm(np.block([[A * dt, B * dt], [np.zeros((m, n + m))]])); Ad = E[:n, :n]; F = U[:-1] @ E[:n, n:].T
    X = _march(x, Ad, F, N); y = X @ C.T; return T, np.squeeze(y if idle else y + U @ D.T), np.squeeze(X)
def _times(A, N): r = min((abs(complex(v).real) for v in np.linalg.eigvals(A).tolist()), default=0.0); return np.linspace(0.0, 7.0 / (r or 1.0), N)
def impulse(system, X0=None, T=None, N=None):
    s = _given(system, lti, 'impulse')._as_ss(); T = _times(s.A, N or 100) if T is None else np.asarray(T); x = s.B.reshape(-1) if X0 is None else (s.B + np.asarray(X0).reshape(-1, 1) if np.ndim(X0) else s.B + X0).reshape(-1); return T, lsim(s, 0.0, T, x, interp=False)[1]
def step(system, X0=None, T=None, N=None): s = _given(system, lti, 'step')._as_ss(); T = _times(s.A, N or 100) if T is None else np.asarray(T); return lsim(s, np.ones(T.shape), T, X0, interp=False)[:2]
def freqresp(system, w=None, n=10000):
    s = _given(system, lti, 'freqresp'); s = s if isinstance(s, (TransferFunction, ZerosPolesGain)) and isinstance(system, _System) else s._as_zpk()
    if s.inputs != 1 or s.outputs != 1: raise ValueError('freqresp() requires a SISO (single input, single output) system.')
    return freqs(s.num.reshape(-1), s.den, n if w is None else w) if isinstance(s, TransferFunction) else freqs_zpk(s.zeros, s.poles, s.gain, n if w is None else w)
def _bode(w, y): return w, 20.0 * np.log10(np.abs(y)), np.unwrap(np.angle(y)) * (180.0 / math.pi)
def bode(system, w=None, n=100): return _bode(*freqresp(system, w, n))
def dlsim(system, u, t=None, x0=None):
    s0 = _given(system, dlti, 'dlsim'); s = s0._as_ss(); dt = s.dt; u = _m(np.atleast_1d(np.asarray(u)).reshape(-1, 1)) if np.ndim(u) < 2 else _m(u); n = s.A.shape[0]
    if t is None: N = u.shape[0]; stop = (N - 1) * dt
    else: t = np.asarray(t).astype('float64'); stop = float(t[-1]); N = math.floor(stop / dt) + 1
    T = np.linspace(0.0, stop, N)
    if t is not None: u = np.stack([np.interp(T, t, u[:, i]) for i in range(u.shape[1])], 1)
    X = _march([0.0] * n if x0 is None else _l(x0), s.A, u @ s.B.T, N); y = X @ s.C.T + u @ s.D.T; return (T, y, X) if isinstance(s0, StateSpace) else (T, y)
def _each(system, x0, t, n, name, fill):
    s = _given(system, dlti, name)._as_ss(); t = np.arange(100 if n is None else n) * float(s.dt) if t is None else np.asarray(t); out = []
    for i in range(s.inputs): u = np.zeros((t.shape[0], s.inputs)); u[slice(0, 1) if fill == 0 else slice(None), i] = 1.0; T, y = dlsim(s, u, t, x0)[:2]; out.append(y)
    return T, tuple(out)
def dimpulse(system, x0=None, t=None, n=None): return _each(system, x0, t, n, 'dimpulse', 0)
def dstep(system, x0=None, t=None, n=None): return _each(system, x0, t, n, 'dstep', 1)
def dfreqresp(system, w=None, n=10000, whole=False):
    s = _given(system, dlti, 'dfreqresp'); s = s._as_tf() if isinstance(s, StateSpace) else s
    if s.inputs != 1 or s.outputs != 1: raise ValueError('dfreqresp requires a SISO (single input, single output) system.')
    if isinstance(s, ZerosPolesGain): return freqz_zpk(s.zeros, s.poles, s.gain, n if w is None else w, whole)
    a, b = _l(s.den), _l(s.num); k = len(a) - len(b); return freqz([0.0] * max(k, 0) + b, [0.0] * max(-k, 0) + a, n if w is None else w, whole)
def dbode(system, w=None, n=100): dt = system.dt if isinstance(system, dlti) else system[-1]; w, m, p = _bode(*dfreqresp(system, w, n)); return w / dt, m, p


# ── pole placement
def place_poles(A, B, poles, method='YT', rtol=1e-3, maxiter=30):
    """The feedback K that gives A - B K the poles asked for, with eigenvectors as independent as possible (so that the poles are least sensitive)"""
    A, B = _m(A), _m(B); P = _l(poles); n = A.shape[0]
    if method not in ('KNV0', 'YT'): raise ValueError("The method keyword must be one of 'YT' or 'KNV0'")
    if A.ndim != 2 or A.shape[1] != n: raise ValueError('A must be square')
    if len(P) > n: raise ValueError(f'maximum number of poles is {n} but you asked for {len(P)}')
    if len(P) < n: raise ValueError(f'number of poles is {len(P)} but you should provide {n}')
    rank = int(np.linalg.matrix_rank(B))
    if any(sum(abs(q - p) < 1e-14 * max(1, abs(p)) for q in P) > rank for p in P): raise ValueError('at least one of the requested pole is repeated more than rank(B) times')
    if maxiter < 1: raise ValueError('maxiter must be at least equal to 1')
    if rtol > 1: raise ValueError('rtol can not be greater than 1')
    if method == 'KNV0' and any(complex(p).imag for p in P): raise ValueError('Complex poles are not supported by KNV0')
    key = lambda q: (q.real, abs(q.imag), q.imag); re = sorted((complex(p).real for p in P if not complex(p).imag)); lo = sorted((complex(p) for p in P if complex(p).imag < 0), key=key); hi = [complex(p) for p in P if complex(p).imag > 0]
    if len(lo) != len(hi) or any(min(abs(p.conjugate() - q) for q in hi) > 1e-12 * abs(p) for p in lo): raise ValueError('Complex poles must come with their conjugates')
    order = [complex(v) for v in re] + [w for p in lo for w in (p, p.conjugate())]; asked = _arr(order) if lo else np.asarray(re); iters, change = 0, 0.0
    if rank == n:
        G = np.diag(np.asarray([p.real for p in order])); i = len(re)
        for p in lo: G[i, i + 1], G[i + 1, i] = p.imag, -p.imag; i += 2
        K = -np.linalg.lstsq(B, G - A, rcond=None)[0]; X = np.eye(n); change = iters = math.nan
    else:
        U = np.linalg.svd(B, full_matrices=True)[0]; U1 = U[:, rank:]; S = []; cols = []
        def kernel(p):
            M = U1.T @ (A - p * np.eye(n)); V = np.linalg.svd(M, full_matrices=True)[2]; V = V.conj().T if V.dtype.kind == 'c' else V.T; return V[:, n - rank:]
        for p in re: S.append((kernel(p), None))
        for p in lo: S.append((kernel(p), p))
        for k, p in S:
            v = k.sum(axis=1); v = v / float(np.sqrt((np.abs(v) ** 2).sum())); cols.append([v] if p is None else [v.real, v.imag])
        def rest(j): c = [v for i, g in enumerate(cols) if i != j for v in g]; return np.linalg.svd(np.stack(c, 1), full_matrices=True)[0][:, len(c):] if c else np.eye(n)
        def volume(): return abs(float(np.linalg.det(np.stack([v for g in cols for v in g], 1))))
        before = volume()
        if rank > 1:                                                      # replace one eigenvector (or pair) at a time by the best one for the others as they are
            for iters in range(1, maxiter + 1):
                for j, (k, p) in enumerate(S):
                    Y = rest(j); M = Y.T @ k
                    if p is None: v = k @ M.reshape(-1); s = float(np.sqrt((v * v).sum())); cols[j] = [v / s] if s > 1e-14 else cols[j]; continue
                    a, b = M[0:1], M[1:2]; H = (a.conj().T @ b - b.conj().T @ a) * -0.5j; w, V = np.linalg.eigh(H); v = k @ V[:, int(np.argmax(np.abs(w)))]; v = v / float(np.sqrt((np.abs(v) ** 2).sum())); cols[j] = [v.real, v.imag]
                now = volume(); change = abs((now - before) / now) if now else 0.0; before = now
                if change < rtol: break
            else: warnings.warn(f'Convergence was not reached after maxiter iterations.\nYou asked for a tolerance of {rtol}, we got {change}.', stacklevel=2)
        R = np.stack([v for g in cols for v in g], 1); G = np.zeros((n, n)); i = 0
        for _, p in S:
            if p is None: G[i, i] = re[i]; i += 1
            else: G[i, i] = G[i + 1, i + 1] = p.real; G[i, i + 1], G[i + 1, i] = p.imag, -p.imag; i += 2
        if before < 1e-14: raise ValueError("The poles you've chosen can't be placed. Check the controllability matrix and try another set of poles")
        K = np.linalg.lstsq(B, A - np.linalg.solve(R.T, (R @ G).T).T, rcond=None)[0]; X = R + 0j; i = len(re)
        for _ in lo: a, b = R[:, i], R[:, i + 1]; X[:, i], X[:, i + 1] = a + 1j * b, a - 1j * b; i += 2
    got = sorted((complex(v) for v in np.linalg.eigvals(A - B @ K).tolist()), key=lambda q: (q.imag != 0, *key(q))); return _result(gain_matrix=K, computed_poles=_arr(got) if any(v.imag for v in got) else np.asarray([v.real for v in got]), requested_poles=asked, X=X, rtol=change, nb_iter=iters)
