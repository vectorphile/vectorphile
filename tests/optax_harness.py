"""Helpers that run one Optax expression either on vectorphile.optax or, when VP_OPTAX_REFERENCE=1, on real Optax.

The reference side needs `pip install optax` (which brings JAX) and is only used
by scripts/make_optax_reference.py to write tests/optax_reference.json.
"""
import math
import os
import warnings

REF = os.environ.get('VP_OPTAX_REFERENCE') == '1'
if REF:
    warnings.simplefilter('ignore')
    import jax
    jax.config.update('jax_enable_x64', True)
    import jax.numpy as np
    import optax
    tmap = jax.tree.map
    ons = optax.contrib._muon.orthogonalize_via_newton_schulz
else:
    import vectorphile.numpy as np
    from vectorphile import optax
    tmap = optax.tree.map
    ons = optax.contrib.orthogonalize_via_newton_schulz

AT = optax.microbatching.AccumulationType


def A(v, dtype='float64'):
    return np.asarray(v, dtype=dtype)


def fill(shape, seed, scale=1.0):
    """An array of fixed, unremarkable numbers"""
    n = 1
    for s in shape: n *= s
    vals = [scale * math.sin(seed * 1.37 + 0.91 * i) + 0.1 * math.cos(seed + 2.3 * i) for i in range(n)]
    return A(vals).reshape(shape)


def P():
    return {'w': fill((4, 3), 1), 'b': fill((3,), 2), 'c': {'k': fill((2, 2, 2), 3)}}


def G(t):
    return {'w': fill((4, 3), 10 + t, 0.5), 'b': fill((3,), 20 + t, 0.5), 'c': {'k': fill((2, 2, 2), 30 + t, 0.5)}}


def GB(t, n=4):
    """Per-example gradients: a leading batch axis of n"""
    return {'w': fill((n, 4, 3), 10 + t, 0.5), 'b': fill((n, 3), 20 + t, 0.5), 'c': {'k': fill((n, 2, 2, 2), 30 + t, 0.5)}}


def P2():
    return {'w': fill((4, 3), 1), 'b': fill((3,), 2)}


def CZ():
    return {'z': A([1 + 2j, 3 - 1j, -0.5 + 0.25j], 'complex128'), 'r': A([0.5, -1.5])}


def GZ(t):
    return {'z': A([0.5 - 1j, 0.2 + 0.3j, -1.0 + 0.1j], 'complex128') * (1.0 + 0.3 * t), 'r': A([0.3, -0.2]) * (1.0 + 0.1 * t)}


def plain(x):
    """Any result as nested lists of Python numbers"""
    if x is None: return None
    if isinstance(x, dict): return {str(k): plain(v) for k, v in sorted(x.items(), key=lambda kv: str(kv[0]))}
    if isinstance(x, (list, tuple)): return [plain(v) for v in x]
    if isinstance(x, bool): return bool(x)
    if isinstance(x, complex): return [x.real, x.imag]
    if isinstance(x, (int, float)): return float(x)
    if isinstance(x, str): return x
    if hasattr(x, 'tolist'):
        v = x.tolist()
        return plain(v) if isinstance(v, (list, tuple, complex)) else (bool(v) if isinstance(v, bool) else float(v))
    if callable(x): return 'fn'
    return repr(type(x).__name__)


def run(opt, steps=6, state=False, params=None, grads=None, extra=None, every=None):
    p = P() if params is None else params
    s = opt.init(p)
    g = G if grads is None else grads
    outs = []
    for t in range(steps):
        kw = extra(t, p) if extra else {}
        u, s = opt.update(g(t), s, p, **kw)
        p = optax.apply_updates(p, u)
        if every: outs.append(plain(u))
    out = {'params': plain(p)}
    if state: out['state'] = plain(s)
    if every: out['updates'] = outs
    return out


def tx(t, steps=5, state=True, **kw):
    """One transformation followed by a plain step of -0.1"""
    return run(optax.chain(t, optax.scale(-0.1)), steps=steps, state=state, **kw)


def S(sched, steps=(0, 1, 2, 3, 5, 8, 10, 13, 20, 50, 99, 100, 101, 250, 1000)):
    return [plain(sched(int(t))) for t in steps]


def quad(p):
    """A small smooth loss and its gradient, by hand"""
    leaves = [p['w'], p['b'], p['c']['k']]
    val = sum(float(np.sum(0.5 * (x - 0.3) ** 2 + 0.05 * x ** 4)) for x in leaves)
    grad = {'w': (p['w'] - 0.3) + 0.2 * p['w'] ** 3, 'b': (p['b'] - 0.3) + 0.2 * p['b'] ** 3, 'c': {'k': (p['c']['k'] - 0.3) + 0.2 * p['c']['k'] ** 3}}
    return val, grad


def descend(opt, steps=8, with_value=False, state=False):
    p = P(); s = opt.init(p)
    for _ in range(steps):
        val, g = quad(p)
        kw = {'value': val} if with_value else {}
        u, s = opt.update(g, s, p, **kw)
        p = optax.apply_updates(p, u)
    out = {'params': plain(p), 'value': quad(p)[0]}
    if state: out['state'] = plain(s)
    return out


def qf(p):
    """A smooth loss written with operators only, so that JAX and vectorphile's autograd can both differentiate it"""
    out = 0.0
    for x in (p['w'], p['b'], p['c']['k']):
        out = out + (0.5 * (x - 0.3) ** 2 + 0.05 * x ** 4).sum()
    return out


def rosen(x):
    return (100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2).sum()


def loss2(p, x, y):
    r = (p['w'] * x).sum(axis=0) + p['b'] - y
    return (r ** 2).sum() + 0.1 * (p['w'] ** 4).sum() + (p['b'] ** 3).sum()


def mloss(p, x):
    return ((p['w'] * x) ** 2).sum() + (p['b'] ** 2).sum()


def mloss_aux(p, x):
    return ((p['w'] * x) ** 2).sum() + (p['b'] ** 2).sum(), {'m': (p['w'] * x).sum()}


def ls(opt, fn=None, steps=10, params=None, info=True):
    """Drive an optimizer that needs the loss value, the gradient and the loss itself"""
    fn = fn or qf
    p = P() if params is None else params
    s = opt.init(p)
    vg = optax.value_and_grad_from_state(fn)
    trail = []
    for _ in range(steps):
        value, grad = vg(p, state=s)
        u, s = opt.update(grad, s, p, value=value, grad=grad, value_fn=fn)
        p = optax.apply_updates(p, u)
        trail.append(float(value))
    out = {'params': plain(p), 'values': trail}
    if info:
        out['lr'] = plain(optax.tree_utils.tree_get(s, 'learning_rate'))
        out['steps'] = plain(optax.tree_utils.tree_get(s, 'num_linesearch_steps'))
    return out


def assign(cost):
    i, j = optax.assignment.hungarian_algorithm(cost)
    i, j = [int(v) for v in i.tolist()], [int(v) for v in j.tolist()]
    return {'pairs': sorted(zip(i, j)), 'cost': float(sum(float(cost[a, b]) for a, b in zip(i, j)))}


NS = dict(optax=optax, np=np, math=math, A=A, fill=fill, P=P, G=G, GB=GB, P2=P2, CZ=CZ, GZ=GZ, AT=AT, tmap=tmap, ons=ons, plain=plain, run=run, tx=tx, S=S,
          quad=quad, descend=descend, qf=qf, rosen=rosen, loss2=loss2, mloss=mloss, mloss_aux=mloss_aux, ls=ls, assign=assign)


def read_cases(path):
    """[(expression, tolerance, keys not compared)] from the cases file"""
    out, tol, skip = [], 1e-9, ()
    for line in open(path, encoding='utf-8'):
        line = line.rstrip('\n')
        if line.startswith('# tol='):
            parts = line[2:].split()
            tol = float(parts[0].split('=')[1]); skip = tuple(parts[1].split('=')[1].split(',')) if len(parts) > 1 else ()
        elif line.strip() and not line.startswith('#'):
            out.append((line, tol, skip))
    return out


def evaluate(expr):
    try:
        return {'ok': plain(eval(expr, dict(NS)))}
    except Exception as e:      # noqa: BLE001  (the kind of error is part of what is compared)
        return {'err': type(e).__name__}
