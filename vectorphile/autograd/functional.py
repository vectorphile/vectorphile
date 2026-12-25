"""Derivatives of functions: gradients, Jacobians, Hessians, products with them, checks, and checkpointing.

    grad(lambda x: (x ** 3).sum(), x)            # 3 x ** 2
    hessian(lambda x: (x ** 3).sum(), x)         # a matrix with 6 x on its diagonal
    hessian_vector_product(f, x, v)              # H v without ever forming H

All of them are exact: second derivatives come from differentiating the backward pass, not from finite differences.
"""
from __future__ import annotations
import math as _math
from typing import Callable

from vectorphile._core import rng as _rng
from vectorphile._core.ndarray import zeros as _zeros
from vectorphile.core import engine as _E, ops as _o
from vectorphile.core.engine import enable_grad, grad_mode, no_grad, record, record_many, wrap
from vectorphile.core.tensor import Tensor, ones as _ones, randn as _randn, vmap as _vmap, zeros as _t_zeros


def _leaves(x):
    """The arguments as a tuple of new leaves on the same memory, and whether there was only one"""
    one = not isinstance(x, (tuple, list)); xs = (x,) if one else tuple(x)
    return tuple((t if isinstance(t, Tensor) else Tensor(t)).detach().requires_grad_() for t in xs), one


def _or_zeros(g, x): return wrap(_zeros(tuple(x.shape), x.dtype)) if g is None else g


def grad(f, x, *args, **kw):
    """The gradient of f(x) with respect to x; for a tuple of arguments, f(*x) and a tuple of gradients. A result that is no
    single number is summed. Called with tensors instead of a function: vectorphile.core.engine.grad(outputs, inputs, ...)."""
    if not callable(f) or isinstance(f, Tensor): return _E.grad(f, x, *args, **kw)
    return grad_and_value(f, x)[0]


def grad_and_value(f: Callable, x) -> tuple:
    """(gradient, value) of f at x"""
    xs, one = _leaves(x)
    with enable_grad(): y = f(*xs)
    g = tuple(_or_zeros(g, t) for g, t in zip(_E.grad(y, xs, allow_unused=True), xs))
    return (g[0] if one else g), y.detach()


def _rows(y, xs, create_graph):
    """For every element of y its gradient with respect to each of xs, as tensors of shape y.shape + x.shape"""
    n, rows = y.numel(), []
    if not y.requires_grad: return tuple(wrap(_zeros(tuple(y.shape) + tuple(x.shape), y.dtype)) for x in xs)
    for i in range(n):
        e = _zeros((n,), y.dtype); e[i] = 1
        rows.append([_or_zeros(g, x) for g, x in zip(_E.grad(y, xs, wrap(e.reshape(tuple(y.shape))), retain_graph=True, create_graph=create_graph, allow_unused=True), xs)])
    return tuple(_o.stack([r[k] for r in rows]).reshape(tuple(y.shape) + tuple(x.shape)) if n else wrap(_zeros(tuple(y.shape) + tuple(x.shape), y.dtype)) for k, x in enumerate(xs))


def jacobian(f: Callable, x, create_graph: bool = False):
    """All first derivatives of f at x, shape f(x).shape + x.shape. A tuple of arguments gives a tuple, and so does one of results."""
    xs, one = _leaves(x)
    if create_graph: xs = (x,) if one else tuple(x)
    with enable_grad(): y = f(*xs)
    pick = lambda t: t[0] if one else t
    return tuple(pick(_rows(v, xs, create_graph)) for v in y) if isinstance(y, (tuple, list)) else pick(_rows(y, xs, create_graph))


def hessian(f: Callable, x):
    """All second derivatives of the scalar f at x, shape x.shape + x.shape. For a tuple of arguments a tuple of tuples."""
    xs, one = _leaves(x)
    with enable_grad():
        y = f(*xs)
        if y.numel() != 1: raise ValueError("hessian: the function has to return a single number")
        gs = [_or_zeros(g, t) for g, t in zip(_E.grad(y, xs, create_graph=True, allow_unused=True), xs)]
    h = tuple(_rows(g, xs, False) for g in gs); return h[0][0] if one else h


def hessian_vector_product(f: Callable, x, v):
    """The Hessian of the scalar f at x times v, at the cost of about two gradients"""
    xs, one = _leaves(x); vs = (v,) if one else tuple(v)
    with enable_grad(): gs = _E.grad(f(*xs), xs, create_graph=True, allow_unused=True)
    need = [(g, w) for g, w in zip(gs, vs) if g is not None and g.requires_grad]
    r = _E.grad([g for g, _ in need], xs, [w for _, w in need], allow_unused=True) if need else (None,) * len(xs)
    r = tuple(_or_zeros(g, t) for g, t in zip(r, xs)); return r[0] if one else r


hvp = hessian_vector_product


def vjp(f: Callable, x, v=None) -> tuple:
    """(f(x), v^T J), what a backward pass computes"""
    xs, one = _leaves(x)
    with enable_grad(): y = f(*xs)
    g = tuple(_or_zeros(g, t) for g, t in zip(_E.grad(y, xs, v, allow_unused=True), xs)); return y.detach(), g[0] if one else g


def jvp(f: Callable, x, v) -> tuple:
    """(f(x), J v), the derivative of f at x in the direction v"""
    xs, one = _leaves(x); vs = (v,) if one else tuple(v)
    with enable_grad():
        y = f(*xs); u = wrap(_zeros(tuple(y.shape), y.dtype)).requires_grad_()                      # u^T J is linear in u: its derivative in the
        gs = _E.grad(y, xs, u, create_graph=True, allow_unused=True) if y.requires_grad else ()      # direction v is J v
    need = [(g, w) for g, w in zip(gs, vs) if g is not None and g.requires_grad]
    r = _E.grad([g for g, _ in need], (u,), [w for _, w in need], allow_unused=True)[0] if need else None
    return y.detach(), _or_zeros(r, y)


def grad_and_hessian(f: Callable, x) -> tuple:
    """(gradient, Hessian) of the scalar f at x"""
    return grad(f, x), hessian(f, x)


def vmap(f: Callable, in_axes=0, out_axes=0, in_dims=None, out_dims=None) -> Callable:
    """A function that applies f to every slice of its arguments along in_axes and stacks the results along out_axes.

    in_axes may be a tuple with one entry per argument, None for arguments that are passed as they are."""
    return _vmap(f, in_axes if in_dims is None else in_dims, out_axes if out_dims is None else out_dims)


def gradcheck(f, inputs, eps=1e-4, atol=1e-3, rtol=1e-2, raise_exception=True) -> bool:
    """Compares the gradient of f(*inputs) with central differences, in double precision."""
    xs = [t.detach().double() for t in ((inputs,) if isinstance(inputs, Tensor) else inputs)]; ys = [t.detach().clone().requires_grad_() for t in xs]

    def value(ts): y = f(*ts); y = y[0] if isinstance(y, (tuple, list)) else y; return (y * (_o.cos(wrap(_o._O.arange(y.numel(), dtype='float64'))) + 1.5).reshape(tuple(y.shape))).sum()
    with enable_grad(): got = _E.grad(value(ys), ys, allow_unused=True)
    wrong = []
    with no_grad():
        for k, x in enumerate(xs):
            g = _or_zeros(got[k], x).double().reshape(-1).tolist(); flat = x.clone().reshape(-1)
            for i in range(x.numel()):
                v = flat[i].item(); d = []
                for step in (eps, -eps): flat[i] = v + step; d.append(value([*xs[:k], flat.reshape(tuple(x.shape)), *xs[k + 1:]]).item())
                flat[i] = v; n = (d[0] - d[1]) / (2 * eps)
                if not abs(n - g[i]) <= atol + rtol * max(abs(n), abs(g[i])): wrong.append(f"input {k}, element {i}: {g[i]:.6g}, differences give {n:.6g}")
    if wrong and raise_exception: raise AssertionError("gradcheck failed\n" + "\n".join(wrong[:10]))
    return not wrong


# ── tensors, with `axis` as in NumPy ───────────────────────────────────────────

def zeros(shape, requires_grad: bool = False): return _t_zeros(shape, requires_grad=requires_grad)
def ones(shape, requires_grad: bool = False): return _ones(shape, requires_grad=requires_grad)
def randn(*shape, requires_grad: bool = False): return _randn(*shape, requires_grad=requires_grad)
def cat(tensors: list, axis: int = 0): return _o.cat(tensors, axis)
def stack(tensors: list, axis: int = 0): return _o.stack(tensors, axis)


# ── checkpointing ─────────────────────────────────────────────────────────────

def checkpoint(function: Callable, *args, use_reentrant=None, preserve_rng_state: bool = True, **kwargs):
    """function(*args, **kwargs) without keeping what is computed on the way: the backward pass computes it again.

    That saves memory for the time of one more forward pass. Random numbers, as for dropout, are the same both times."""
    if not grad_mode(): return function(*args, **kwargs)
    state = _rng.get_state() if preserve_rng_state else None
    with no_grad(): out = function(*args, **kwargs)
    several = isinstance(out, (tuple, list)); outs = list(out) if several else [out]; at = [i for i, o in enumerate(outs) if isinstance(o, Tensor)]
    inputs = args if any(isinstance(a, Tensor) and a.requires_grad for a in args) else (*args, _t_zeros(1, requires_grad=True))     # parameters inside the function may need gradients

    def back(gs):
        now = _rng.get_state()
        if state is not None: _rng.set_state(state)
        try:
            with enable_grad():
                xs = [a.detach().requires_grad_(a.requires_grad) if isinstance(a, Tensor) else a for a in args]; r = function(*xs, **kwargs); r = list(r) if several else [r]
        finally: _rng.set_state(now)
        todo = [(r[i], wrap(g) if not isinstance(g, Tensor) else g) for i, g in zip(at, gs) if g is not None and r[i].requires_grad]
        if todo: _E.backward([t for t, _ in todo], [g.detach() for _, g in todo])
        return tuple(x.grad if isinstance(x, Tensor) and x.requires_grad else None for x in xs) + (None,) * (len(inputs) - len(args))
    if not at: return out
    made = record_many([outs[i]._data for i in at], inputs, back) if len(at) > 1 else (record(outs[at[0]]._data, inputs, lambda g: back([g])),)
    for i, t in zip(at, made): outs[i] = t
    return type(out)(outs) if several else outs[0]


def checkpoint_sequential(functions, segments: int, *args, **kwargs):
    """Runs the functions or modules one after the other, in so many segments, each of them checkpointed."""
    functions = list(functions.children() if hasattr(functions, 'children') and not hasattr(functions, '__iter__') else functions); size = max(1, -(-len(functions) // max(1, segments)))

    def run(part):
        def f(*xs):
            for m in part: xs = m(*xs) if isinstance(xs, tuple) else m(xs)
            return xs
        return f
    for i in range(0, len(functions), size): r = checkpoint(run(functions[i:i + size]), *args); args = r if isinstance(r, tuple) else (r,)
    return args[0] if len(args) == 1 else args


class GradientCheckpointWrapper:
    """A module whose calls are checkpointed."""
    def __init__(self, module): self._module = module
    def __call__(self, *args, **kwargs): return checkpoint(self._module, *args, **kwargs)
    def __getattr__(self, name): return getattr(self.__dict__['_module'], name)
    def parameters(self): return self._module.parameters() if hasattr(self._module, 'parameters') else []
    def __repr__(self): return f'GradientCheckpointWrapper({self._module})'


# ── dual numbers ──────────────────────────────────────────────────────────────

class DualNumber:
    """A number with its derivative (the tangent): arithmetic carries both along, exactly.

        r = f(DualNumber(3.0, 1.0)); r.primal, r.tangent       # f(3) and f'(3)
    """
    __slots__ = ('primal', 'tangent')

    def __init__(self, primal, tangent=0.0): self.primal, self.tangent = float(primal), float(tangent)
    def _chain(self, value, slope): return DualNumber(value, slope * self.tangent)

    def __add__(self, o): o = _dual(o); return DualNumber(self.primal + o.primal, self.tangent + o.tangent)
    def __sub__(self, o): o = _dual(o); return DualNumber(self.primal - o.primal, self.tangent - o.tangent)
    def __mul__(self, o): o = _dual(o); return DualNumber(self.primal * o.primal, self.tangent * o.primal + self.primal * o.tangent)
    def __truediv__(self, o): o = _dual(o); q = self.primal / o.primal; return DualNumber(q, (self.tangent - q * o.tangent) / o.primal)
    def __rsub__(self, o): return _dual(o) - self
    def __rtruediv__(self, o): return _dual(o) / self
    def __rpow__(self, o): return _dual(o) ** self
    __radd__, __rmul__ = __add__, __mul__

    def __pow__(self, o):
        o = _dual(o); y = self.primal ** o.primal; d = 0.0
        if self.tangent: d += o.primal * self.primal ** (o.primal - 1) * self.tangent
        if o.tangent: d += y * _math.log(self.primal) * o.tangent
        return DualNumber(y, d)

    def __neg__(self): return DualNumber(-self.primal, -self.tangent)
    def __abs__(self): return -self if self.primal < 0 else self
    def __lt__(self, o): return self.primal < float(o)
    def __le__(self, o): return self.primal <= float(o)
    def __gt__(self, o): return self.primal > float(o)
    def __ge__(self, o): return self.primal >= float(o)
    def exp(self): y = _math.exp(self.primal); return self._chain(y, y)
    def log(self): return self._chain(_math.log(self.primal), 1.0 / self.primal)
    def sqrt(self): y = _math.sqrt(self.primal); return self._chain(y, 0.5 / y)
    def sin(self): return self._chain(_math.sin(self.primal), _math.cos(self.primal))
    def cos(self): return self._chain(_math.cos(self.primal), -_math.sin(self.primal))
    def tanh(self): y = _math.tanh(self.primal); return self._chain(y, 1.0 - y * y)
    def relu(self): return self if self.primal > 0 else DualNumber(0.0)
    def sigmoid(self): y = 1.0 / (1.0 + _math.exp(-self.primal)) if self.primal > -700 else 0.0; return self._chain(y, y * (1.0 - y))
    def __float__(self): return self.primal
    def __repr__(self): return f'DualNumber({self.primal} + \u03b5*{self.tangent})'


def _dual(x): return x if isinstance(x, DualNumber) else DualNumber(x)


def jvp_exact(f: Callable, primals: tuple, tangents: tuple) -> tuple:
    """(value, derivative) of a function of numbers and lists of numbers in the direction of the tangents, by dual numbers."""
    r = f(*([DualNumber(a, b) for a, b in zip(p, t)] if isinstance(p, (list, tuple)) else DualNumber(p, t) for p, t in zip(primals, tangents)))
    if isinstance(r, (list, tuple)): r = [_dual(v) for v in r]; return [v.primal for v in r], [v.tangent for v in r]
    return (r.primal, r.tangent) if isinstance(r, DualNumber) else (r, 0.0)
