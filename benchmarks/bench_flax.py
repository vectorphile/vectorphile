"""
vectorphile vs Flax/Equinox benchmark suite.

Flax/Equinox are JAX-based neural network libraries. We compare
equivalent tensor ops: forward passes, activations, matrix ops.
Since Flax requires JAX, we benchmark at the tensor operation level.

Run:
    python benchmarks/bench_flax.py
"""
import time, gc

def _t(fn, reps=200):
    fn(); gc.collect()
    t0 = time.perf_counter()
    for _ in range(reps): fn()
    return (time.perf_counter() - t0) / reps

RESULTS = []

def bench(name, fl_fn, vp_fn, reps=200):
    try:
        t_fl = _t(fl_fn, reps)
        t_vp = _t(vp_fn, reps)
        ratio = t_fl / t_vp
        status = "FAST" if ratio >= 1.0 else "SLOW"
        RESULTS.append((name, ratio, status))
        print(f"  {status:4s}  {name:40s}  VP/Flax={ratio:.2f}x  (Flax={t_fl*1e3:.3f}ms  VP={t_vp*1e3:.3f}ms)")
    except Exception as e:
        RESULTS.append((name, None, "ERR"))
        print(f"  ERR   {name:40s}  {e}")

HAS_JAX = False
HAS_FLAX = False
HAS_EQX = False

try:
    import jax
    import jax.numpy as jnp
    HAS_JAX = True
    try:
        import flax.linen as nn_flax
        HAS_FLAX = True
    except ImportError:
        pass
    try:
        import equinox as eqx
        HAS_EQX = True
    except ImportError:
        pass
except ImportError:
    print("JAX not installed — skipping Flax/Equinox benchmarks")

import vectorphile as vp
import vectorphile.nn.functional as F
import vectorphile.nn as nn_vp
import numpy as np_ref

N = 10000
M, K = 256, 256

if HAS_JAX:
    a_np = np_ref.random.randn(N).astype('float32')
    b_np = np_ref.random.randn(N).astype('float32')
    m_np = np_ref.random.randn(M, K).astype('float32')
    n_np = np_ref.random.randn(K, M).astype('float32')
    x_np = np_ref.random.randn(64, K).astype('float32')

    a_jax = jnp.array(a_np)
    b_jax = jnp.array(b_np)
    m_jax = jnp.array(m_np)
    n_jax = jnp.array(n_np)
    x_jax = jnp.array(x_np)

    a_vp = vp.tensor(a_np.tolist())
    b_vp = vp.tensor(b_np.tolist())
    m_vp = vp.tensor(m_np.tolist())
    n_vp = vp.tensor(n_np.tolist())
    x_vp = vp.tensor(x_np.tolist())

    print(f"\n── JAX available (v{jax.__version__}), Flax={HAS_FLAX}, Equinox={HAS_EQX} ──")

    print("\n── Element-wise ops (N=10k) ────────────────────────")
    bench("add",     lambda: (a_jax + b_jax).block_until_ready(),  lambda: a_vp + b_vp)
    bench("mul",     lambda: (a_jax * b_jax).block_until_ready(),  lambda: a_vp * b_vp)
    bench("exp",     lambda: jnp.exp(a_jax).block_until_ready(),   lambda: vp.exp(a_vp))
    bench("sqrt",    lambda: jnp.sqrt(jnp.abs(a_jax)).block_until_ready(), lambda: vp.sqrt(vp.abs(a_vp)))
    bench("abs",     lambda: jnp.abs(a_jax).block_until_ready(),   lambda: vp.abs(a_vp))

    print("\n── Reductions ──────────────────────────────────────")
    bench("sum",  lambda: jnp.sum(a_jax).block_until_ready(),  lambda: a_vp.sum())
    bench("mean", lambda: jnp.mean(a_jax).block_until_ready(), lambda: a_vp.mean())
    bench("max",  lambda: jnp.max(a_jax).block_until_ready(),  lambda: a_vp.max())

    print("\n── Matrix ops (256×256) ────────────────────────────")
    bench("matmul", lambda: jnp.matmul(m_jax, n_jax).block_until_ready(), lambda: m_vp @ n_vp)

    print("\n── Activations (JAX/Flax equiv) ─────────────────────")
    try:
        relu_fn = jax.nn.relu
    except:
        relu_fn = lambda x: jnp.maximum(x, 0)
    try:
        sigmoid_fn = jax.nn.sigmoid
    except:
        sigmoid_fn = lambda x: 1/(1+jnp.exp(-x))
    try:
        gelu_fn = jax.nn.gelu
    except:
        gelu_fn = lambda x: x * 0.5 * (1 + jnp.tanh(0.7978845608 * (x + 0.044715 * x**3)))

    bench("relu",    lambda: relu_fn(a_jax).block_until_ready(),    lambda: F.relu(a_vp))
    bench("sigmoid", lambda: sigmoid_fn(a_jax).block_until_ready(), lambda: F.sigmoid(a_vp))
    bench("tanh",    lambda: jnp.tanh(a_jax).block_until_ready(),   lambda: F.tanh(a_vp))
    bench("gelu",    lambda: gelu_fn(a_jax).block_until_ready(),    lambda: F.gelu(a_vp))

    if HAS_FLAX:
        print("\n── Flax Dense layer (64×256→256) ───────────────────")
        import flax.linen as nn_fl
        from flax.training import train_state
        import optax as optax_lib

        class FlaxMLP(nn_fl.Module):
            @nn_fl.compact
            def __call__(self, x):
                return nn_fl.Dense(M)(x)

        model = FlaxMLP()
        key = jax.random.PRNGKey(0)
        params = model.init(key, x_jax)

        bench("flax dense forward", lambda: model.apply(params, x_jax).block_until_ready(),
              lambda: nn_vp.Linear(K, M)(x_vp))

    if HAS_EQX:
        print("\n── Equinox Linear (64×256→256) ─────────────────────")
        key = jax.random.PRNGKey(0)
        eqx_linear = eqx.nn.Linear(K, M, key=key)

        bench("equinox linear forward",
              lambda: jax.vmap(eqx_linear)(x_jax).block_until_ready(),
              lambda: nn_vp.Linear(K, M)(x_vp))

print("\n══ SUMMARY ══════════════════════════════════════════")
if RESULTS:
    wins = sum(1 for _, r, s in RESULTS if r is not None and r >= 1.0)
    total = sum(1 for _, r, s in RESULTS if r is not None)
    print(f"VP beats JAX/Flax/Equinox: {wins}/{total} ops")
    slow = [(n, r) for n, r, s in RESULTS if r is not None and r < 1.0]
    if slow:
        print("Slower:")
        for n, r in sorted(slow, key=lambda x: x[1]):
            print(f"  {n}: {r:.2f}x")
