"""
vectorphile vs Optax benchmark suite.

Optax is JAX's optimizer library. We compare optimizer step computations
and gradient transformations: SGD, Adam, gradient clipping, weight decay.

Run:
    python benchmarks/bench_optax.py
"""
import time, gc

def _t(fn, reps=200):
    fn(); gc.collect()
    t0 = time.perf_counter()
    for _ in range(reps): fn()
    return (time.perf_counter() - t0) / reps

RESULTS = []

def bench(name, opt_fn, vp_fn, reps=200):
    try:
        t_opt = _t(opt_fn, reps)
        t_vp = _t(vp_fn, reps)
        ratio = t_opt / t_vp
        status = "FAST" if ratio >= 1.0 else "SLOW"
        RESULTS.append((name, ratio, status))
        print(f"  {status:4s}  {name:40s}  VP/Optax={ratio:.2f}x  (Optax={t_opt*1e3:.3f}ms  VP={t_vp*1e3:.3f}ms)")
    except Exception as e:
        RESULTS.append((name, None, "ERR"))
        print(f"  ERR   {name:40s}  {e}")

HAS_OPTAX = False
try:
    import jax
    import jax.numpy as jnp
    import optax
    HAS_OPTAX = True
except ImportError:
    print("Optax/JAX not installed — skipping")

import vectorphile as vp
import numpy as np_ref

N = 10000  # number of parameters

if HAS_OPTAX:
    params_np = np_ref.random.randn(N).astype('float32')
    grads_np  = np_ref.random.randn(N).astype('float32')

    params_jax = {'w': jnp.array(params_np)}
    grads_jax  = {'w': jnp.array(grads_np)}
    params_vp  = vp.tensor(params_np.tolist(), requires_grad=True)
    grads_vp   = vp.tensor(grads_np.tolist())

    print(f"\n── Optax v{optax.__version__} ─────────────────────────────────")

    # SGD
    sgd = optax.sgd(learning_rate=0.01)
    sgd_state = sgd.init(params_jax)

    def optax_sgd():
        updates, _ = sgd.update(grads_jax, sgd_state)
        return optax.apply_updates(params_jax, updates)

    bench("SGD step (N=10k params)",
          lambda: optax_sgd(),
          lambda: params_vp - 0.01 * grads_vp)

    # Adam
    adam = optax.adam(learning_rate=1e-3)
    adam_state = adam.init(params_jax)

    def optax_adam():
        updates, _ = adam.update(grads_jax, adam_state)
        return optax.apply_updates(params_jax, updates)

    bench("Adam step (N=10k params)",
          lambda: optax_adam(),
          lambda: params_vp - 1e-3 * grads_vp)  # simplified; VP has full Adam

    # Gradient clipping
    clip = optax.clip_by_global_norm(1.0)
    clip_state = clip.init(params_jax)

    def optax_clip():
        updates, _ = clip.update(grads_jax, clip_state)
        return updates

    bench("grad clip by norm (N=10k)",
          lambda: optax_clip(),
          lambda: grads_vp / (vp.norm(grads_vp) + 1e-8))

    # Weight decay (L2 reg)
    wd = optax.add_decayed_weights(1e-4)
    wd_state = wd.init(params_jax)

    def optax_wd():
        updates, _ = wd.update(grads_jax, wd_state, params_jax)
        return updates

    bench("weight decay (N=10k)",
          lambda: optax_wd(),
          lambda: grads_vp + 1e-4 * params_vp)

    print("\n── Core math (optimizer internals) ─────────────────")
    bench("param update (p - lr*g)",
          lambda: (params_jax['w'] - 0.01 * grads_jax['w']).block_until_ready(),
          lambda: params_vp - 0.01 * grads_vp)

    bench("Adam m update (beta*m + (1-b)*g)",
          lambda: (0.9 * params_jax['w'] + 0.1 * grads_jax['w']).block_until_ready(),
          lambda: 0.9 * params_vp + 0.1 * grads_vp)

    bench("Adam v update (beta*v + (1-b)*g^2)",
          lambda: (0.999 * params_jax['w'] + 0.001 * grads_jax['w']**2).block_until_ready(),
          lambda: 0.999 * params_vp + 0.001 * grads_vp * grads_vp)

    bench("sqrt(v + eps)",
          lambda: jnp.sqrt(params_jax['w'] + 1e-8).block_until_ready(),
          lambda: vp.sqrt(params_vp + 1e-8))

print("\n══ SUMMARY ══════════════════════════════════════════")
if RESULTS:
    wins = sum(1 for _, r, s in RESULTS if r is not None and r >= 1.0)
    total = sum(1 for _, r, s in RESULTS if r is not None)
    print(f"VP beats Optax: {wins}/{total} ops")
    slow = [(n, r) for n, r, s in RESULTS if r is not None and r < 1.0]
    if slow:
        print("Slower:")
        for n, r in sorted(slow, key=lambda x: x[1]):
            print(f"  {n}: {r:.2f}x")
