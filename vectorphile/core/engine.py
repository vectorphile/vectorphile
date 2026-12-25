"""Reverse-mode automatic differentiation.

An operation that makes the array `out` from tensors returns record(out, inputs, vjp, saved). When one of the inputs needs a
gradient, the result remembers where the inputs came from, and vjp(g, *saved) turns the gradient g of the result into those of
the inputs: one value, or a tuple with None for inputs that need none. Gradients of broadcast inputs are summed, and all are
converted to the type of their input, by the engine. Recording and the backward pass are C (_core/csrc/vp_tensor.h).

vjp gets arrays. For second derivatives (create_graph=True) it is called with tensors instead: a vjp written with operators and
the functions of vectorphile.core.ops works for both.
"""
from __future__ import annotations
import functools
import heapq
import inspect
import weakref

from vectorphile._core import ops as _O
from vectorphile._core._load import C as _C
from vectorphile._core.complex import ComplexNDArray
from vectorphile._core.dtypes import _resolve_dtype
from vectorphile._core.ndarray import NDArray

record, wrap, grad_mode, Node = _C.record, _C.wrap, _C.grad_mode, _C.Node
Tensor = None                                                  # set by vectorphile.core.tensor


# ── grad modes ─────────────────────────────────────────────────────────────────────────────────────

class _Mode:
    """A context manager and decorator that switches recording on or off and restores what was before."""
    _on = True

    def __new__(cls, *args, **kw):
        if len(args) == 1 and callable(args[0]) and not isinstance(args[0], type): return cls()(args[0])         # @no_grad without ()
        return object.__new__(cls)

    def __enter__(self):
        self.__dict__.setdefault('_before', []).append(grad_mode(self._on))
        return self

    def __exit__(self, *exc):
        grad_mode(self._before.pop())
        return False

    def __call__(self, f):
        cls, on = type(self), self._on
        def mode(): m = object.__new__(cls); m._on = on; return m
        if inspect.isgeneratorfunction(f):
            @functools.wraps(f)
            def steps(*args, **kw):
                it = f(*args, **kw)
                while True:
                    with mode():
                        try: v = next(it)
                        except StopIteration as e: return e.value
                    yield v
            return steps
        @functools.wraps(f)
        def inside(*args, **kw):
            with mode(): return f(*args, **kw)
        return inside


class no_grad(_Mode):
    """Operations inside are not recorded."""
    _on = False


class enable_grad(_Mode):
    """Operations inside are recorded, also within no_grad."""


class set_grad_enabled(_Mode):
    """Switches recording at once; as a context manager it also switches back."""
    def __init__(self, mode):
        self._on = bool(mode)
        self._old = grad_mode(self._on)

    def __enter__(self):
        self.__dict__.setdefault('_before', []).append(self._old)
        return self


inference_mode = no_grad
def is_grad_enabled() -> bool: return grad_mode()


# ── what the C layer calls ─────────────────────────────────────────────────────────────────────────

def fit(g, shape, dtype):
    """The gradient g summed over the axes along which its owner was broadcast, in the owner's type."""
    if isinstance(g, _Parts): return g
    if isinstance(g, (int, float)): g = _O.full(shape, float(g), 'float32')
    tensor = isinstance(g, Tensor)
    if not tensor and not isinstance(g, (NDArray, ComplexNDArray)) and not hasattr(g, '_ensure_cpu'): g = _O.as_array(g)
    dtype = _resolve_dtype(dtype)
    if g.dtype != dtype and g.dtype in ('complex64', 'complex128') and not dtype.is_complex: g = g.real
    have = tuple(g.shape)
    if have != shape:
        lead = len(have) - len(shape)
        if lead >= 0 and all(n == 1 or n == m for n, m in zip(shape, have[lead:])):
            axes = tuple(range(lead)) + tuple(lead + i for i, n in enumerate(shape) if n == 1 and have[lead + i] != 1)
            if axes: g = g.sum(axes, True)
            if tuple(g.shape) != shape: g = g.reshape(shape)
        elif lead <= 0 and all(n == 1 or n == m for n, m in zip(have, shape[-lead:] if lead else shape)): g = g.expand(shape) if tensor else _C.expand(g, shape)
        elif _O.math.prod(have) == _O.math.prod(shape): g = g.reshape(shape)
        else: raise RuntimeError(f"a gradient of shape {have} for a tensor of shape {shape}")
    if g.dtype != dtype and dtype.is_floating_point and not hasattr(g, '_ensure_cpu'): g = g.to(dtype) if tensor else g.astype(dtype)
    return g


def _run_hooks(hooks, g, device):
    if isinstance(g, _Parts): return g
    t = g if isinstance(g, Tensor) else wrap(g, device or 'cpu')
    for h in list(hooks.values()):
        r = h(t)
        if r is not None: t = r if isinstance(r, Tensor) else Tensor(r)
    return t if isinstance(g, Tensor) else t._data


def _legacy(t, fn):
    """A Node for an object with .inputs and .backward(gradient tensor), the way operations used to be recorded."""
    if isinstance(fn, tuple): raise TypeError("grad_fn must have inputs and backward(gradient)")
    def vjp(g):
        r = fn.backward(g if isinstance(g, Tensor) else wrap(g, t_device))
        return tuple(r) if isinstance(r, (tuple, list)) else (r,)
    t_device = t.device
    return _C.node(tuple(getattr(fn, 'inputs', ())), vjp, fn)


def _place(out, inputs, vjp=None, saved=(), view=False):
    """record() for a result computed on the CPU from tensors whose arrays live elsewhere: there it goes too."""
    away = next((t._data for t in inputs if isinstance(t, Tensor) and hasattr(t._data, '_ensure_cpu')), None)
    if away is None or vjp is None and not isinstance(out, NDArray): return record(out, inputs, vjp, saved, None)
    cls, dev = type(away), away.device
    back = lambda a: cls.from_nd(a, dev) if isinstance(a, NDArray) else a
    def moved(g, *s):
        r = vjp(g._ensure_cpu() if hasattr(g, '_ensure_cpu') else g, *s)
        return tuple(map(back, r)) if isinstance(r, tuple) else back(r)
    return record(cls.from_nd(out, dev), inputs, None if vjp is None else moved, saved, None)


# ── operations with several results ────────────────────────────────────────────────────────────────

class _Parts:
    """The gradients of several results of one operation on their way through one node."""
    __slots__ = ('g',)
    shape, dtype = (), 'float32'

    def __init__(self, g): self.g = g
    def copy(self): return self

    def __add__(self, other):
        g = dict(self.g)
        for k, v in other.g.items(): g[k] = g[k] + v if k in g else v
        return _Parts(g)


def record_many(outs, inputs, vjp, saved=(), base=None):
    """record() for an operation with several results; vjp gets a list with the gradient of each, None for unused ones. With a
    base the results are views of that tensor."""
    n = len(outs)
    joint = record(_Parts({}), inputs, lambda g, *s: vjp([g.g.get(i) for i in range(n)], *s), saved)
    return tuple(record(o, (joint,), lambda g, i=i: _Parts({i: g}), (), base) for i, o in enumerate(outs))


# ── the backward pass ──────────────────────────────────────────────────────────────────────────────

def _seed(t, g):
    if not isinstance(t, Tensor): raise TypeError("backward: a tensor is needed")
    if not t.requires_grad: raise RuntimeError("backward: the tensor does not require a gradient, and no operation that made it was recorded")
    d = t._data
    if g is None:
        g = _O.ones(d.shape, d.dtype if isinstance(d, NDArray) else 'float32')
        return type(d).from_nd(g, d.device) if hasattr(d, '_ensure_cpu') else ComplexNDArray.from_real(g) if isinstance(d, ComplexNDArray) else g
    if isinstance(g, Tensor): g = g._data
    return fit(g, tuple(d.shape), d.dtype) if hasattr(g, 'shape') and tuple(g.shape) == tuple(d.shape) else _C.expand(_O.as_array(g).astype(d.dtype), d.shape)


def _several(tensors, gradients):
    ts = (tensors,) if isinstance(tensors, Tensor) else tuple(tensors)
    gs = (None,) * len(ts) if gradients is None else (gradients,) if not isinstance(gradients, (tuple, list)) else tuple(gradients)
    if len(gs) != len(ts): raise ValueError(f"{len(ts)} tensors but {len(gs)} gradients")
    return ts, gs


def backward(tensors, gradient=None, retain_graph=None, create_graph=False, inputs=None):
    """Adds the gradient of the tensors to .grad of the leaves they were computed from, or of `inputs` alone.

    Without a gradient the sum of the elements is differentiated. The graph is freed unless retain_graph is set; with
    create_graph the gradients can be differentiated again."""
    ts, gs = _several(tensors, gradient)
    if inputs is not None:
        inputs = (inputs,) if isinstance(inputs, Tensor) else tuple(inputs)
        for x, g in zip(inputs, grad(ts, inputs, gs, retain_graph, create_graph, True)):
            if g is not None: x.grad = g if x.grad is None else x.grad + g
        return
    if create_graph:
        _run(ts, [g if isinstance(g, Tensor) else wrap(_seed(t, g), t.device) for t, g in zip(ts, gs)], True if retain_graph is None else retain_graph, None)
        return
    seeds = tuple(_seed(t, g) for t, g in zip(ts, gs))
    before = grad_mode(False)
    try: _C.backward(ts, seeds, bool(retain_graph), None)
    finally: grad_mode(before)


def grad(outputs, inputs, grad_outputs=None, retain_graph=None, create_graph=False, allow_unused=False):
    """The gradients of the outputs with respect to the inputs, as a tuple; .grad stays as it is."""
    ts, gs = _several(outputs, grad_outputs)
    xs = (inputs,) if isinstance(inputs, Tensor) else tuple(inputs)
    for x in xs:
        if not x.requires_grad: raise RuntimeError("grad: one of the inputs does not require a gradient")
    keys = [x._node or x for x in xs]
    wanted = dict.fromkeys(keys)
    if create_graph:
        _run(ts, [g if isinstance(g, Tensor) else wrap(_seed(t, g), t.device) for t, g in zip(ts, gs)], True if retain_graph is None else retain_graph, wanted)
        out = tuple(wanted[k] for k in keys)
    else:
        before = grad_mode(False)
        try: _C.backward(ts, tuple(_seed(t, g) for t, g in zip(ts, gs)), bool(retain_graph), wanted)
        finally: grad_mode(before)
        out = tuple(None if wanted[k] is None else wrap(wanted[k], x.device) for k, x in zip(keys, xs))
    if not allow_unused and any(g is None for g in out):
        raise RuntimeError("grad: an input was not used to compute the outputs; allow_unused=True gives None for it")
    return out


def _on(data, edge):
    """A tensor with this data at a place of the graph: the leaf itself, or a new tensor made by the node."""
    if isinstance(edge, Tensor): return edge
    t = wrap(data)
    if edge is not None: t._node = edge
    return t


def _run(ts, gs, retain, wanted):
    """The backward pass with tensors as gradients, recorded so that it can be differentiated itself."""
    pending, leaves, heap = {}, {}, []

    def give(edge, g):
        if isinstance(edge, Tensor): leaves[edge] = leaves[edge] + g if edge in leaves else g
        elif edge in pending: pending[edge] = pending[edge] + g
        else: pending[edge] = g; heapq.heappush(heap, (-edge.seq, id(edge), edge))
    with enable_grad():
        for t, g in zip(ts, gs): give(t._node or t, g)
        while heap:
            node = heapq.heappop(heap)[2]
            g = pending.pop(node)
            if node.hooks: g = _run_hooks(node.hooks, g, None)
            owner = node.owner() if node.owner is not None else None
            if owner is not None: owner.grad = g
            if wanted is not None and node in wanted: wanted[node] = g
            if node.done: raise RuntimeError("this part of the graph was freed by an earlier backward pass; call backward(retain_graph=True) the first time")
            edges = node.edges
            saved = [_on(s, edges[k]) if k >= 0 else _on(s, node) if k == -2 else wrap(s) if isinstance(s, (NDArray, ComplexNDArray)) else s for s, k in zip(node.saved or (), node.src)]
            r = node.vjp(g, *saved)
            for edge, x, shape, dtype in zip(edges, r if isinstance(r, tuple) else (r,), node.shapes, node.dtypes):
                if edge is None or x is None: continue
                if isinstance(x, (NDArray, ComplexNDArray)): x = wrap(x)
                give(edge, fit(x, shape, dtype))
        for leaf, g in leaves.items():
            hooks = leaf.__dict__.get('_backward_hooks')
            if hooks: g = _run_hooks(hooks, g, leaf.device)
            if wanted is None: leaf.grad = g if leaf.grad is None else leaf.grad + g
            elif leaf in wanted: wanted[leaf] = g


class Hook:
    """What register_hook returns; remove() takes the function out again."""
    def __init__(self, hooks, key): self._hooks, self._key = weakref.ref(hooks), key
    def remove(self):
        hooks = self._hooks()
        if hooks is not None: hooks.pop(self._key, None)
    def __enter__(self): return self
    def __exit__(self, *exc): self.remove()


class Hooks(dict):
    """Functions by the order they were added."""
    __slots__ = ('__weakref__', 'count')
    def add(self, f):
        self.count = getattr(self, 'count', 0) + 1
        self[self.count] = f
        return Hook(self, self.count)


# ── operations written by users ────────────────────────────────────────────────────────────────────

class FunctionCtx:
    """What forward() keeps for backward()."""
    def __init__(self):
        self.saved = ()
        self.needs_input_grad = ()
        self._plain = ()

    def save_for_backward(self, *tensors): self.saved = tensors
    def mark_non_differentiable(self, *tensors): self._plain = tuple(map(id, tensors))
    def mark_dirty(self, *tensors): pass
    def set_materialize_grads(self, value): self.materialize_grads = value

    @property
    def saved_tensors(self): return self.saved


class Function:
    """An operation with its own gradient.

        class Double(vp.autograd.Function):
            @staticmethod
            def forward(ctx, x): return x * 2
            @staticmethod
            def backward(ctx, g): return g * 2

        y = Double.apply(x)

    forward runs without recording. backward gets one gradient per result and returns one per argument, None for those that
    need none. save_for_backward and saved_tensors of ctx carry tensors from one to the other."""

    def __init__(self, *inputs): self.inputs = inputs          # the older way: an object with inputs and backward(gradient)

    @staticmethod
    def forward(ctx, *args, **kw): raise NotImplementedError
    @staticmethod
    def backward(ctx, *grads): raise NotImplementedError

    @classmethod
    def apply(cls, *args, **kw):
        ctx = FunctionCtx()
        ctx.needs_input_grad = tuple(isinstance(a, Tensor) and a.requires_grad for a in args)
        with no_grad(): result = cls.forward(ctx, *args, **kw)
        several = isinstance(result, (tuple, list))
        outs = [r if isinstance(r, Tensor) else Tensor(r) for r in (result if several else (result,))]
        if not grad_mode() or not any(ctx.needs_input_grad): return type(result)(outs) if several else outs[0]
        shapes = [(o.shape, o.dtype) for o in outs]

        def vjp(gs):
            if getattr(ctx, 'materialize_grads', True): gs = [_O.zeros(*s) if g is None else g for g, s in zip(gs, shapes)]
            r = cls.backward(ctx, *(g if g is None or isinstance(g, Tensor) else wrap(g) for g in gs))
            return tuple(r) if isinstance(r, (tuple, list)) else (r,)
        plain = ctx._plain
        if not several: return record(outs[0]._data, args, lambda g: vjp([g])) if id(result) not in plain else outs[0]
        made = record_many([o._data for o in outs], args, vjp)
        return type(result)(o if id(o) in plain else m for o, m in zip(outs, made))
