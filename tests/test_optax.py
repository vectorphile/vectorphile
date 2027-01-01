"""vectorphile.optax against real Optax 0.2.9.

tests/optax_reference.json holds what Optax itself (JAX, 64-bit mode) returned
for every expression in tests/optax_cases.txt; scripts/make_optax_reference.py
writes it.  Here the same expressions run on vectorphile.optax.
"""
import gzip
import json
import math
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import optax_harness as H       # noqa: E402
import vectorphile.numpy as np
from vectorphile import optax
from vectorphile.core.tensor import Tensor

HERE = os.path.dirname(os.path.abspath(__file__))
CASES = H.read_cases(os.path.join(HERE, 'optax_cases.txt'))
with open(os.path.join(HERE, 'optax_reference.json')) as _f:
    REFERENCE = json.load(_f)


def _differs(x, y, tol, skip, path=''):
    """Where two results differ, or None"""
    if isinstance(x, dict) and isinstance(y, dict):
        if set(x) != set(y): return '%s keys %s vs %s' % (path, sorted(x), sorted(y))
        for k in x:
            if k in skip: continue
            r = _differs(x[k], y[k], tol, skip, path + '.' + k)
            if r: return r
        return None
    if isinstance(x, list) and isinstance(y, list):
        if len(x) != len(y): return '%s length %d vs %d' % (path, len(x), len(y))
        for i, (p, q) in enumerate(zip(x, y)):
            r = _differs(p, q, tol, skip, '%s[%d]' % (path, i))
            if r: return r
        return None
    if isinstance(x, bool) or isinstance(y, bool):
        return None if bool(x) == bool(y) else '%s %r vs %r' % (path, x, y)
    if isinstance(x, (int, float)) and isinstance(y, (int, float)):
        if (math.isnan(x) and math.isnan(y)) or x == y or abs(x - y) <= tol * max(1.0, abs(x), abs(y)): return None
        return '%s %r vs %r' % (path, x, y)
    return None if x == y else '%s %r vs %r' % (path, x, y)


def test_every_case_has_a_reference():
    assert len(CASES) == len(REFERENCE) == len({c for c, _, _ in CASES})
    assert all(c in REFERENCE for c, _, _ in CASES)


@pytest.mark.parametrize('expr,tol,skip', CASES, ids=[c[:70] for c, _, _ in CASES])
def test_same_as_optax(expr, tol, skip):
    want, got = REFERENCE[expr], H.evaluate(expr)
    if 'err' in want:
        assert got == want, 'Optax raises %s here' % want['err']
        return
    assert 'ok' in got, 'raised %s' % got.get('err')
    assert _differs(want['ok'], got['ok'], tol, skip) is None


# ── the names ────────────────────────────────────────────────────────────────

def test_every_optax_name_is_there():
    path = os.path.join(os.path.dirname(HERE), 'scripts', 'scorecard', 'names.json.gz')
    names = [x.split(' ')[-1].split('.', 1)[1] for x in json.load(gzip.open(path))['optax']['names']]
    missing = []
    for n in names:
        o = optax
        try:
            for part in n.split('.'): o = getattr(o, part)
        except AttributeError:
            missing.append(n)
    assert len(names) == 308
    assert missing == ['losses.kl_divergence_with_logits']        # listed for a later Optax; 0.2.9 itself does not have it


# ── what cannot be compared number for number ───────────────────────────────

def _params32():
    return {'w': np.ones((3, 2), dtype='float32'), 'b': np.ones((2,), dtype='float32')}


def _grads32():
    return {'w': np.full((3, 2), 0.5, dtype='float32'), 'b': np.full((2,), 0.1, dtype='float32')}


ALIASES = ['adabelief', 'adadelta', 'adafactor', 'adagrad', 'adam', 'adamax', 'adamaxw', 'adamw', 'adan', 'amsgrad', 'fromage', 'lamb', 'lars', 'lion', 'nadam',
           'nadamw', 'novograd', 'optimistic_adam', 'optimistic_gradient_descent', 'radam', 'rmsprop', 'rprop', 'sgd', 'sign_sgd', 'sm3', 'yogi']
CONTRIB = ['acprop', 'adopt', 'ademamix', 'simplified_ademamix', 'madgrad', 'muon', 'cocob', 'schedule_free_sgd', 'schedule_free_adamw', 'dog', 'dowg', 'prodigy',
           'dadapt_adamw']


@pytest.mark.parametrize('name', ALIASES + ['contrib.' + n for n in CONTRIB])
def test_32_bit_parameters_stay_32_bit(name):
    make = getattr(optax.contrib, name[8:]) if name.startswith('contrib.') else getattr(optax, name)
    try: opt = make(0.1)
    except TypeError: opt = make()
    p = _params32()
    state = opt.init(p)
    for _ in range(3):
        u, state = opt.update(_grads32(), state, p)
        p = optax.apply_updates(p, u)
    assert str(u['w'].dtype) == str(u['b'].dtype) == 'float32'
    assert str(p['w'].dtype) == str(p['b'].dtype) == 'float32'


def test_tensor_parameters_come_back_as_tensors():
    p = {'w': Tensor(np.ones((2, 2)), requires_grad=True), 'b': [Tensor(np.zeros((2,)), requires_grad=True)]}
    opt = optax.adamw(0.1)
    state = opt.init(p)
    u, state = opt.update({'w': np.full((2, 2), 0.5), 'b': [np.ones((2,))]}, state, p)
    new = optax.apply_updates(p, u)
    assert isinstance(new['w'], Tensor) and isinstance(new['b'][0], Tensor)
    assert np.allclose(np.asarray(new['w']), 1.0 - 0.1 * (1.0 + 1e-4 * 1.0), atol=1e-6)        # Adam's first step is the learning rate; the decay is 1e-4


def test_training_with_vectorphile_autograd():
    """A least-squares fit driven end to end: vectorphile's gradients, an Optax chain, a schedule"""
    x = H.fill((40, 3), 1); true = np.asarray([[1.5], [-2.0], [0.5]]); y = x @ true + 0.25
    params = {'w': np.zeros((3, 1)), 'b': np.zeros((1,))}
    opt = optax.chain(optax.clip_by_global_norm(5.0), optax.adam(optax.cosine_decay_schedule(0.2, 400)))
    state = opt.init(params)

    def loss_and_grads(p):
        t = {k: Tensor(v, requires_grad=True) for k, v in p.items()}
        out = ((Tensor(x) @ t['w'] + t['b'] - Tensor(y)) ** 2).mean()
        out.backward()
        return float(np.asarray(out._data)), {k: v.grad._data for k, v in t.items()}

    first = loss_and_grads(params)[0]
    for _ in range(400):
        _, grads = loss_and_grads(params)
        updates, state = opt.update(grads, state, params)
        params = optax.apply_updates(params, updates)
    assert loss_and_grads(params)[0] < 1e-4 < first
    assert np.allclose(params['w'], true, atol=1e-2) and abs(float(params['b'][0]) - 0.25) < 1e-2


def test_lbfgs_minimises_rosenbrock_with_autograd():
    opt = optax.lbfgs()
    p = np.asarray([-1.2, 1.0, 0.5, -0.7]); state = opt.init(p)
    vg = optax.value_and_grad_from_state(H.rosen)
    for _ in range(80):
        value, grad = vg(p, state=state)
        u, state = opt.update(grad, state, p, value=value, grad=grad, value_fn=H.rosen)
        p = optax.apply_updates(p, u)
    assert np.allclose(p, 1.0, atol=1e-5)


def test_a_loss_without_autograd_can_bring_its_own_gradient():
    def loss(p): return float(np.sum((p - 2.0) ** 2))
    loss.value_and_grad = lambda p: (float(np.sum((p - 2.0) ** 2)), 2.0 * (p - 2.0))
    opt = optax.chain(optax.sgd(1.0), optax.scale_by_zoom_linesearch(10))
    p = np.asarray([5.0, -3.0]); state = opt.init(p)
    for _ in range(5):
        value, grad = loss.value_and_grad(p)
        u, state = opt.update(grad, state, p, value=value, grad=grad, value_fn=loss)
        p = optax.apply_updates(p, u)
    assert np.allclose(p, 2.0, atol=1e-8)


def test_add_noise_is_normal_with_the_asked_variance():
    opt = optax.add_noise(eta=4.0, gamma=0.0, key=3)
    p = {'w': np.zeros((20000,))}
    u, state = opt.update(p, opt.init(p))
    assert abs(float(np.mean(u['w']))) < 0.06 and abs(float(np.std(u['w'])) - 2.0) < 0.06
    again, _ = opt.update(p, opt.init(p))
    assert np.array_equal(u['w'], again['w'])                       # the same key gives the same noise
    later, _ = opt.update(p, state)
    assert not np.array_equal(u['w'], later['w'])


def test_differential_privacy_noise():
    agg = optax.contrib.differentially_private_aggregate(1.0, 2.0, seed=7)
    u, _ = agg.update({'w': np.zeros((4, 20000))}, agg.init(None))
    assert abs(float(np.std(u['w'])) - 0.5) < 0.02                  # noise of 1.0 * 2.0, averaged over 4 examples


def test_perturbed_argmax_is_close_to_softmax():
    def hard(x):
        out = np.zeros_like(x); out[int(np.argmax(x))] = 1.0
        return out
    x = np.asarray([0.3, 0.1, -0.2, 0.25])
    smooth = optax.perturbations.make_perturbed_fun(hard, num_samples=20000, sigma=0.5, noise=optax.perturbations.Gumbel())
    soft = np.exp(x / 0.5) / np.sum(np.exp(x / 0.5))
    assert float(np.max(np.abs(smooth((0, 42), x) - soft))) < 0.02
    assert abs(float(np.mean(optax.perturbations.Gumbel().sample((1, 2), (50000,)))) - 0.5772) < 0.02
    n = optax.perturbations.Normal().sample((1, 2), (50000,))
    assert abs(float(np.mean(n))) < 0.02 and abs(float(np.std(n)) - 1.0) < 0.02


def _bowl(p):
    return (p['a'] ** 2 * Tensor(np.asarray([1.0, 2.0, 3.0]))).sum() + (p['b'] ** 4).sum()


def test_hutchinson_estimate_is_exact_for_a_diagonal_hessian():
    p = {'a': np.asarray([0.5, -1.0, 2.0]), 'b': np.asarray([1.0, -2.0])}
    h = optax.contrib.hutchinson_estimator_diag_hessian(random_seed=3)
    d, _ = h.update(None, h.init(p), p, obj_fn=_bowl)
    assert np.allclose(d['a'], [2.0, 4.0, 6.0]) and np.allclose(d['b'], [12.0, 48.0])
    with pytest.raises(ValueError):
        h.update(None, h.init(p), p)


def test_sophia_with_its_own_hessian_estimate_goes_downhill():
    p = {'a': np.asarray([0.5, -1.0, 2.0]), 'b': np.asarray([1.0, -2.0])}
    opt = optax.contrib.sophia(0.05, update_interval=1)
    state = opt.init(p)

    def value_and_grads(q):
        t = {k: Tensor(v, requires_grad=True) for k, v in q.items()}
        out = _bowl(t); out.backward()
        return float(np.asarray(out._data)), {k: v.grad._data for k, v in t.items()}

    first = value_and_grads(p)[0]
    for _ in range(60):
        _, g = value_and_grads(p)
        u, state = opt.update(g, state, p, obj_fn=_bowl)
        p = optax.apply_updates(p, u)
    assert value_and_grads(p)[0] < 0.2 * first


def test_projections_take_whole_trees_with_plain_bounds():
    tree = {'w': np.asarray([[-2.0, 0.5], [3.0, 0.1]]), 'b': [np.asarray([5.0, -5.0])]}
    out = optax.projections.projection_box(tree, -1.0, 1.0)
    assert out['w'].tolist() == [[-1.0, 0.5], [1.0, 0.1]] and out['b'][0].tolist() == [1.0, -1.0]
    out = optax.projections.projection_hypercube(tree)
    assert out['w'].tolist() == [[0.0, 0.5], [1.0, 0.1]]


def test_helpful_errors():
    with pytest.raises(ValueError):
        optax.adamw(0.1).update({'w': np.ones((2,))}, optax.adamw(0.1).init({'w': np.ones((2,))}))       # weight decay needs params
    with pytest.raises(TypeError):                                    # a loss that is not differentiable and brings no gradient
        optax.value_and_grad_from_state(lambda p: 1.0)(np.ones((2,)), state=optax.ScaleByBacktrackingLinesearchState(1.0, float('inf'), np.ones((2,)), None))
    with pytest.raises(ValueError):
        optax.contrib.reduce_on_plateau(factor=1.5)
    with pytest.raises(ValueError):
        optax.microbatching.microbatch(lambda x: x.sum(axis=0), 0, 4)(np.ones((6, 2)))


def test_microbatching_matches_the_whole_batch():
    x = H.fill((12, 4, 3), 3); p = H.P2()
    whole, aux = optax.microbatching.micro_grad(H.mloss)(p, x)
    for size in (1, 2, 3, 4, 6, 12):
        parts, aux_parts = optax.microbatching.micro_grad(H.mloss, microbatch_size=size)(p, x)
        assert np.allclose(parts['w'], whole['w']) and np.allclose(parts['b'], whole['b'])
        assert np.allclose(aux_parts.values, aux.values)              # per-example losses, in the original order


# ── Optax transformations driving a model ────────────────────────────────────

def _regression(seed=0):
    import vectorphile as vp
    from vectorphile import nn
    vp.manual_seed(seed)
    model = nn.Sequential(nn.Linear(3, 8), nn.Tanh(), nn.Linear(8, 1))
    x = Tensor(H.fill((64, 3), 1).astype('float32')); y = Tensor((H.fill((64, 3), 1) @ np.asarray([[1.5], [-2.0], [0.5]]) + 0.25).astype('float32'))
    return model, x, y


def _train(model, x, y, opt, steps, **extra):
    losses = []
    for _ in range(steps):
        loss = ((model(x) - y) ** 2).mean()
        opt.zero_grad(); loss.backward()
        opt.step(**({k: (float(np.asarray(loss._data)) if v == 'loss' else v) for k, v in extra.items()}))
        losses.append(float(np.asarray(loss._data)))
    return losses


def test_optax_optimizer_trains_a_model():
    from vectorphile import optim
    model, x, y = _regression()
    opt = optim.Optax(model.parameters(), optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(0.03, weight_decay=1e-4)))
    losses = _train(model, x, y, opt, 200)
    assert losses[-1] < 0.02 * losses[0]
    assert all(str(p._data.dtype) == 'float32' for p in model.parameters())


def test_optax_optimizer_is_the_same_rule_as_the_functional_form():
    from vectorphile import optim
    model, x, y = _regression()
    params = [p._data.copy() for p in model.parameters()]
    tx = optax.adam(0.05); state = tx.init(params)
    opt = optim.Optax(model.parameters(), optax.adam(0.05))
    for _ in range(5):
        loss = ((model(x) - y) ** 2).mean()
        opt.zero_grad(); loss.backward()
        grads = [p.grad._data.copy() for p in model.parameters()]
        opt.step()
        updates, state = tx.update(grads, state, params)
        params = optax.apply_updates(params, updates)
    for p, q in zip(model.parameters(), params):
        assert np.allclose(p._data, q, atol=1e-6)


def test_optax_optimizer_learning_rate_and_schedulers():
    from vectorphile import optim
    model, x, y = _regression()
    opt = optim.Optax(model.parameters(), optax.sgd, lr=0.1, momentum=0.9)
    assert opt.lr == 0.1
    sched = optim.lr_scheduler.StepLR(opt, step_size=2, gamma=0.5)
    seen = []
    for _ in range(6):
        _train(model, x, y, opt, 1); seen.append(opt.lr); sched.step()
    assert seen == pytest.approx([0.1, 0.1, 0.05, 0.05, 0.025, 0.025])
    with pytest.raises(AttributeError):
        optim.Optax(model.parameters(), optax.sgd(0.1)).lr = 0.5
    with pytest.raises(TypeError):
        optim.Optax(model.parameters(), optax.sgd(0.1), lr=0.5)
    with pytest.raises(TypeError):
        optim.Optax(model.parameters(), 'adam')


def test_optax_optimizer_takes_the_loss_for_reduce_on_plateau():
    from vectorphile import optim
    model, x, y = _regression()
    opt = optim.Optax(model.parameters(), optax.chain(optax.sgd(0.05), optax.contrib.reduce_on_plateau(patience=1, factor=0.5, rtol=0.5)))
    _train(model, x, y, opt, 12, value='loss')
    scale = optax.tree_utils.tree_get(opt.opt_state, 'scale')
    assert 0.0 < float(scale) < 1.0                                   # the loss stopped halving, so the steps were shrunk


def test_optax_optimizer_saves_and_continues():
    from vectorphile import optim
    a, x, y = _regression(1); b, _, _ = _regression(1)
    oa = optim.Optax(a.parameters(), optax.adamw, lr=0.02, weight_decay=1e-3)
    _train(a, x, y, oa, 5)
    for p, q in zip(b.parameters(), a.parameters()): p._data[...] = q._data
    ob = optim.Optax(b.parameters(), optax.adamw, lr=0.5, weight_decay=1e-3)
    ob.load_state_dict(oa.state_dict())
    assert ob.lr == 0.02
    la, lb = _train(a, x, y, oa, 5), _train(b, x, y, ob, 5)
    assert la == pytest.approx(lb, rel=1e-6)
