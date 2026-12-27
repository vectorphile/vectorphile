"""What all optimizers share: groups of parameters with their options, a state per parameter, saving and loading."""
from __future__ import annotations
import math

from vectorphile._core import ops as _O
from vectorphile._core._load import C as _C
from vectorphile._core.ndarray import NDArray, full as _full
from vectorphile.core.engine import enable_grad, no_grad
from vectorphile.core.tensor import Tensor


class State(dict):
    """The state of an optimizer. A parameter without an entry gets an empty one when it is asked for with [], as optimizers written for PyTorch expect."""
    def __missing__(self, p): s = self[p] = {}; return s


class Optimizer:
    """Changes parameters by their gradients.

    A subclass writes `update(x, g, s, o)`: x is the array of a parameter, to be changed in place, g its gradient, which must stay as it
    is, s the state (a dict that starts as {'step': 0}; step counts from 1 inside update) and o the options of the group.

        opt = SGD(model.parameters(), lr=0.1)
        opt = SGD([{'params': a}, {'params': b, 'lr': 0.01}], lr=0.1)      # groups with their own options
    """

    def __init__(self, params, defaults: dict):
        if isinstance(params, Tensor): raise TypeError("the parameters must be a list of tensors or of groups, not one tensor")
        self.defaults, self.param_groups, self.state = dict(defaults), [], State()
        params = list(params.values() if isinstance(params, dict) else params)
        for g in params if params and isinstance(params[0], dict) else [{'params': params}]: self.add_param_group(g)

    def add_param_group(self, group: dict):
        """Adds {'params': tensors, option: value, ...}; options that are missing take the optimizer's defaults"""
        p = group['params']; p = [p] if isinstance(p, Tensor) else [t[1] if isinstance(t, tuple) else t for t in p]
        have = {id(t) for g in self.param_groups for t in g['params']}; new = []
        for t in p:
            if not isinstance(t, Tensor): raise TypeError(f"an optimizer changes tensors, not {type(t).__name__}")
            if id(t) in have: raise ValueError("a parameter is in more than one group")
            new.append(t)
        self.param_groups.append({**self.defaults, **group, 'params': list({id(t): t for t in new}.values())})

    @property
    def lr(self) -> float: return self.param_groups[0]['lr']

    @lr.setter
    def lr(self, value: float):
        for g in self.param_groups: g['lr'] = value

    def zero_grad(self, set_to_none: bool = True):
        """Forgets the gradients, or sets them to zero"""
        for g in self.param_groups:
            for p in g['params']:
                if p.grad is None: continue
                if set_to_none: p.grad = None
                else: p.grad = Tensor(p.grad._data * 0)

    def step(self, closure=None):
        """Changes every parameter that has a gradient. closure() may compute the loss and the gradients again; its result is returned."""
        loss = None
        if closure is not None:
            with enable_grad(): loss = closure()
        with no_grad():
            for o in self.param_groups:
                self.begin(o)
                for p in o['params']:
                    if p.grad is not None: self._step(p, o)
        return loss

    def _step(self, p, o):
        s = self.state.get(p)
        if s is None: s = self.state[p] = {}
        s['step'] = s.get('step', 0) + 1
        g = p.grad._data; _C.own(p); x = p._data                 # a graph that still needs the old values keeps them
        if type(x) is NDArray:
            t = calc(x)
            if g.dtype is not t: g = g.astype(t)
            if x._buf is None or g._buf is None:                 # a view with gaps: work on a dense copy
                y = x.copy(); self.update(y, g.contiguous(), s, o); x[...] = y; return
        self.update(x, g, s, o)

    def begin(self, o): """Called once per step for every group"""
    def update(self, x, g, s, o): raise NotImplementedError

    def state_dict(self) -> dict:
        """Everything needed to continue later: {'state': {number of the parameter: state}, 'param_groups': options}, with copies of the arrays"""
        at = {id(p): i for i, p in enumerate(p for g in self.param_groups for p in g['params'])}
        return {'state': {at[id(p)]: {k: v.copy() if hasattr(v, 'copy') else v for k, v in s.items()} for p, s in self.state.items() if id(p) in at},
                'param_groups': [{**{k: v for k, v in g.items() if k != 'params'}, 'params': [at[id(p)] for p in g['params']]} for g in self.param_groups]}

    def load_state_dict(self, d: dict):
        """Continues from a state_dict() of an optimizer with groups of the same sizes"""
        groups = d['param_groups']
        if [len(g['params']) for g in groups] != [len(g['params']) for g in self.param_groups]: raise ValueError("the saved groups of parameters have other sizes")
        ps = [p for g in self.param_groups for p in g['params']]; at = [i for g in groups for i in g['params']]
        for g, new in zip(self.param_groups, groups): g.update({k: v for k, v in new.items() if k != 'params'})
        self.state = State()
        for p, i in zip(ps, at):
            s = d['state'].get(i, d['state'].get(str(i)))
            if s is not None: self.state[p] = {k: _state_value(v, p) for k, v in s.items()}

    def __repr__(self):
        return f"{type(self).__name__}(" + '; '.join(', '.join(f'{k}={v}' for k, v in g.items() if k != 'params') + f", {len(g['params'])} parameters" for g in self.param_groups) + ')'


def _state_value(v, p):
    if isinstance(v, list): v = _O.array(v, 'float32')
    v = v._data if isinstance(v, Tensor) else v
    if not hasattr(v, 'dtype'): return v
    return v.astype(calc(p._data), copy=True) if v.dtype.is_floating_point else v.copy()


# ── the pieces optimizers are made of; m, x and the like are arrays that are changed in place ─────────────────

def calc(x):
    """The type to compute in: half precision is computed, and its state kept, in float32"""
    return _F32 if x.dtype.is_floating_point and x.dtype != 'float64' else x.dtype


_F32 = _full((1,), 0.0, 'float32').dtype


def like(x, value=0.0):
    """An array of the shape of x for the state"""
    if type(x) is not NDArray: return x * 0.0 + value
    return _full(x.shape, value, calc(x))


def slot(s, name, x, value=0.0):
    """The array s[name], made on first use"""
    m = s.get(name)
    if m is None: m = s[name] = like(x, value)
    return m


def fused(kind, x, g, a, b, w, *c) -> bool: return type(x) is NDArray and _C.fused(kind, x, g, a, b, w, *c)


def average(m, g, beta, weight=None):
    """m = beta m + (1 - beta) g"""
    k = 1.0 - beta if weight is None else weight
    if not fused(2, m, g, None, None, None, beta, k, 0): m *= beta; m += g * k


def average_square(v, g, beta, weight=None):
    """v = beta v + (1 - beta) g^2"""
    k = 1.0 - beta if weight is None else weight
    if not fused(2, v, g, None, None, None, beta, k, 1): v *= beta; v += g * g * k


def add(x, y, k):
    """x += k y"""
    if not fused(2, x, y, None, None, None, 1.0, k, 0): x += y * k


def descend(x, m, v, lr, scale=1.0, eps=1e-8):
    """x -= lr m / (scale sqrt(v) + eps)"""
    if not fused(3, x, m, v, None, None, lr, scale, eps): x -= m / (_O.sqrt(v) * scale + eps) * lr


def decay(x, g, o):
    """The gradient with the weight decay of the group added (L2), and its sign changed for maximize"""
    if o.get('maximize'): g = -g
    wd = o.get('weight_decay', 0.0); return g + x * wd if wd else g


def shrink(x, o):
    """Decoupled weight decay: x *= 1 - lr weight_decay"""
    wd = o.get('weight_decay', 0.0)
    if wd: x *= 1.0 - o['lr'] * wd


def total(a) -> float:
    """The sum of squares, in double precision"""
    a = a._ensure_cpu() if hasattr(a, '_ensure_cpu') else a; a = a.astype('float64', copy=False).reshape(-1); return float(_C.matmul(a, a))


def length(a) -> float: return math.sqrt(total(a))
def rms(a) -> float: return math.sqrt(total(a) / max(1, a.size))
