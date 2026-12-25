"""
vectorphile vs JAX comprehensive benchmark suite.

Run:
    python benchmarks/bench_jax.py

Requires: pip install jax jaxlib
On CPU: JAX uses XLA JIT, VP uses AVX2 C kernels.
"""
import time, gc, sys

WARMUP  = 30
ITERS   = 500
REPEATS = 3

def _timeit(fn):
    for _ in range(WARMUP): fn()
    gc.collect()
    gc.disable()
    best = float('inf')
    try:
        t0 = time.perf_counter()
        for _ in range(10): fn()
        probe_ms = (time.perf_counter() - t0) / 10 * 1000
        iters = max(ITERS, min(20000, int(0.5 / max(probe_ms, 1e-6))))
        for _ in range(REPEATS):
            t0 = time.perf_counter()
            for _ in range(iters): fn()
            ms = (time.perf_counter() - t0) / iters * 1000
            if ms < best: best = ms
    finally:
        gc.enable()
    return best

_wins = {}

def _row(name, shape, vp_ms, cmp_ms, cmp_label):
    if cmp_label not in _wins:
        _wins[cmp_label] = [0, 0]
    _wins[cmp_label][1] += 1
    sp = cmp_ms / vp_ms if vp_ms > 0 else float('nan')
    flag = " OK" if sp >= 1.0 else " --"
    if sp >= 1.0:
        _wins[cmp_label][0] += 1
    print(f"{name:<40} {str(shape):<18} {vp_ms:>9.3f} {cmp_ms:>9.3f} {sp:>8.2f}x{flag}")

def _header(cmp_label):
    label = cmp_label + " (ms)"
    print(f"\n{'Op':<40} {'Shape':<18} {'VP (ms)':>9} {label:>12} {'Speedup':>9}")
    print("-" * 92)

try:
    import vectorphile as vp
    import vectorphile.nn.functional as F
except OSError as e:
    print(f"Cannot load vectorphile: {e}"); raise SystemExit(1)

import numpy as np

try:
    import jax
    import jax.numpy as jnp
    from jax import jit as jax_jit
    # Handle API differences between JAX versions
    try: jax.config.update("jax_platform_name", "cpu")
    except Exception: pass
    # Trigger XLA compilation warm-up
    _ = jax_jit(lambda x: x + 1)(jnp.ones(1))
    JAX_OK = True
    # Compatibility shims for different JAX versions
    _jax_nn = getattr(jax, 'nn', None)
    def _jax_relu(x):
        if _jax_nn is not None and hasattr(_jax_nn, 'relu'): return _jax_nn.relu(x)
        return jnp.maximum(x, 0)
    def _jax_sigmoid(x):
        if _jax_nn is not None and hasattr(_jax_nn, 'sigmoid'): return _jax_nn.sigmoid(x)
        return 1.0 / (1.0 + jnp.exp(-x))
    def _jax_gelu(x):
        if _jax_nn is not None and hasattr(_jax_nn, 'gelu'): return _jax_nn.gelu(x)
        return 0.5 * x * (1.0 + jnp.tanh(0.7978845608 * (x + 0.044715 * x**3)))
    def _jax_silu(x):
        if _jax_nn is not None and hasattr(_jax_nn, 'silu'): return _jax_nn.silu(x)
        return x * _jax_sigmoid(x)
    def _jax_softmax(x, axis=-1):
        if _jax_nn is not None and hasattr(_jax_nn, 'softmax'): return _jax_nn.softmax(x, axis=axis)
        e = jnp.exp(x - jnp.max(x, axis=axis, keepdims=True))
        return e / e.sum(axis=axis, keepdims=True)
    def _jax_log_softmax(x, axis=-1):
        if _jax_nn is not None and hasattr(_jax_nn, 'log_softmax'): return _jax_nn.log_softmax(x, axis=axis)
        return x - jnp.log(jnp.sum(jnp.exp(x - jnp.max(x, axis=axis, keepdims=True)), axis=axis, keepdims=True)) - jnp.max(x, axis=axis, keepdims=True)
    print(f"JAX version: {jax.__version__}")
    try: print(f"JAX backend: {jax.default_backend()}")
    except Exception: print("JAX backend: unknown")
except ImportError:
    print("JAX not installed — run: pip install jax jaxlib")
    raise SystemExit(0)

print(f"\nvectorphile vs JAX (XLA/CPU) Benchmark")
print(f"{'='*92}")
print(f"{'Op':<40} {'Shape':<18} {'VP (ms)':>9} {'JAX (ms)':>12} {'Speedup':>9}")

# ──────────────────────────────────────────────────────────────────────────────
# SECTION 1: Array creation
# ──────────────────────────────────────────────────────────────────────────────
_header("JAX")
print("[Array Creation]")
for n in (10000, 100000):
    _row("zeros", (n,),
         _timeit(lambda n=n: vp.zeros((n,))),
         _timeit(lambda n=n: jnp.zeros(n)), "JAX")
    _row("ones", (n,),
         _timeit(lambda n=n: vp.ones((n,))),
         _timeit(lambda n=n: jnp.ones(n)), "JAX")
    _row("eye", (min(n, 512),),
         _timeit(lambda n=n: vp.eye(min(n, 512))),
         _timeit(lambda n=n: jnp.eye(min(n, 512))), "JAX")

# ──────────────────────────────────────────────────────────────────────────────
# SECTION 2: Element-wise math
# ──────────────────────────────────────────────────────────────────────────────
print("\n[Element-wise Math]")
for n in (10000, 100000):
    a_vp = vp.randn((n,)); a_np = np.random.randn(n).astype(np.float32)
    a_jx = jnp.array(a_np)
    b_vp = vp.randn((n,)); b_np = np.random.randn(n).astype(np.float32)
    b_jx = jnp.array(b_np)
    for name, fn_vp, fn_jx in [
        ("add",   lambda a=a_vp, b=b_vp: a + b,       lambda a=a_jx, b=b_jx: a + b),
        ("mul",   lambda a=a_vp, b=b_vp: a * b,       lambda a=a_jx, b=b_jx: a * b),
        ("exp",   lambda a=a_vp: vp.exp(a),            lambda a=a_jx: jnp.exp(a)),
        ("log",   lambda a=a_vp: vp.log(vp.abs(a)+1), lambda a=a_jx: jnp.log(jnp.abs(a)+1)),
        ("sqrt",  lambda a=a_vp: vp.sqrt(vp.abs(a)),  lambda a=a_jx: jnp.sqrt(jnp.abs(a))),
        ("tanh",  lambda a=a_vp: vp.tanh(a),           lambda a=a_jx: jnp.tanh(a)),
        ("maximum", lambda a=a_vp, b=b_vp: vp.maximum(a, b), lambda a=a_jx, b=b_jx: jnp.maximum(a, b)),
        ("abs",   lambda a=a_vp: vp.abs(a),            lambda a=a_jx: jnp.abs(a)),
    ]:
        _row(name, (n,), _timeit(fn_vp), _timeit(fn_jx), "JAX")

# ──────────────────────────────────────────────────────────────────────────────
# SECTION 3: Reductions
# ──────────────────────────────────────────────────────────────────────────────
print("\n[Reductions]")
for n in (10000, 100000):
    a_vp = vp.randn((n,)); a_jx = jnp.array(np.array(a_vp._data.to_flat_list() if hasattr(a_vp._data, 'to_flat_list') else list(a_vp._data), dtype=np.float32))
    for name, fn_vp, fn_jx in [
        ("sum",  lambda a=a_vp: a.sum(),   lambda a=a_jx: jnp.sum(a)),
        ("mean", lambda a=a_vp: a.mean(),  lambda a=a_jx: jnp.mean(a)),
        ("max",  lambda a=a_vp: a.max(),   lambda a=a_jx: jnp.max(a)),
        ("min",  lambda a=a_vp: a.min(),   lambda a=a_jx: jnp.min(a)),
    ]:
        _row(name, (n,), _timeit(fn_vp), _timeit(fn_jx), "JAX")

# ──────────────────────────────────────────────────────────────────────────────
# SECTION 4: Matrix operations
# ──────────────────────────────────────────────────────────────────────────────
print("\n[Matrix Operations]")
for sz in ((128, 128), (512, 512), (1024, 1024)):
    M, N = sz
    A_vp = vp.randn((M, N)); B_vp = vp.randn((N, M))
    A_np = np.random.randn(M, N).astype(np.float32); B_np = np.random.randn(N, M).astype(np.float32)
    A_jx = jnp.array(A_np); B_jx = jnp.array(B_np)
    _row("matmul", sz,
         _timeit(lambda A=A_vp, B=B_vp: vp.matmul(A, B)),
         _timeit(lambda A=A_jx, B=B_jx: jnp.matmul(A, B)), "JAX")

# ──────────────────────────────────────────────────────────────────────────────
# SECTION 5: Activation functions
# ──────────────────────────────────────────────────────────────────────────────
print("\n[Activation Functions]")
for n in (10000, 100000):
    a_vp = vp.randn((n,)); a_np = np.random.randn(n).astype(np.float32); a_jx = jnp.array(a_np)
    for name, fn_vp, fn_jx in [
        ("relu",    lambda a=a_vp: F.relu(a),    lambda a=a_jx: _jax_relu(a)),
        ("sigmoid", lambda a=a_vp: F.sigmoid(a), lambda a=a_jx: _jax_sigmoid(a)),
        ("gelu",    lambda a=a_vp: F.gelu(a),    lambda a=a_jx: _jax_gelu(a)),
        ("silu",    lambda a=a_vp: F.silu(a),    lambda a=a_jx: _jax_silu(a)),
    ]:
        _row(name, (n,), _timeit(fn_vp), _timeit(fn_jx), "JAX")

# ──────────────────────────────────────────────────────────────────────────────
# SECTION 6: Softmax / log-softmax
# ──────────────────────────────────────────────────────────────────────────────
print("\n[Softmax / LogSoftmax]")
for n in (1000, 10000):
    a_vp = vp.randn((n,)); a_np = np.random.randn(n).astype(np.float32); a_jx = jnp.array(a_np)
    # 2D softmax (batch)
    B_vp = vp.randn((32, n)); B_np = np.random.randn(32, n).astype(np.float32); B_jx = jnp.array(B_np)
    _row("softmax 1D", (n,),     _timeit(lambda a=a_vp: F.softmax(a, dim=0)),       _timeit(lambda a=a_jx: jax.nn.softmax(a, axis=0)), "JAX")
    _row("softmax 2D", (32, n),  _timeit(lambda B=B_vp: F.softmax(B, dim=-1)),      _timeit(lambda B=B_jx: jax.nn.softmax(B, axis=-1)), "JAX")
    _row("log_softmax 2D", (32, n), _timeit(lambda B=B_vp: F.log_softmax(B, dim=-1)), _timeit(lambda B=B_jx: jax.nn.log_softmax(B, axis=-1)), "JAX")

# ──────────────────────────────────────────────────────────────────────────────
# SECTION 7: Concatenate / stack / reshape
# ──────────────────────────────────────────────────────────────────────────────
print("\n[Array Manipulation]")
for n in (10000, 100000):
    a_vp = vp.randn((n,)); b_vp = vp.randn((n,))
    a_jx = jnp.array(np.random.randn(n).astype(np.float32)); b_jx = jnp.array(np.random.randn(n).astype(np.float32))
    _row("cat x2", (n,),
         _timeit(lambda a=a_vp, b=b_vp: vp.cat([a, b])),
         _timeit(lambda a=a_jx, b=b_jx: jnp.concatenate([a, b])), "JAX")
    _row("stack x2", (n,),
         _timeit(lambda a=a_vp, b=b_vp: vp.stack([a, b])),
         _timeit(lambda a=a_jx, b=b_jx: jnp.stack([a, b])), "JAX")
    r_vp = vp.randn((n,)); r_jx = jnp.array(np.random.randn(n).astype(np.float32))
    _row("reshape", (n,),
         _timeit(lambda r=r_vp: r.reshape(n//10, 10)),
         _timeit(lambda r=r_jx: r.reshape(n//10, 10)), "JAX")

# ──────────────────────────────────────────────────────────────────────────────
# SECTION 8: JIT-compiled JAX vs VP (VP has no JIT overhead)
# ──────────────────────────────────────────────────────────────────────────────
print("\n[JIT-compiled JAX vs VP]")
for n in (10000, 100000):
    a_vp = vp.randn((n,)); b_vp = vp.randn((n,))
    a_jx = jnp.array(np.random.randn(n).astype(np.float32)); b_jx = jnp.array(np.random.randn(n).astype(np.float32))

    @jax_jit
    def _jax_add_jit(a, b): return a + b

    @jax_jit
    def _jax_relu_jit(a): return jax.nn.relu(a)

    @jax_jit
    def _jax_softmax_jit(a): return jax.nn.softmax(a, axis=-1)

    # Warm up JIT
    _ = _jax_add_jit(a_jx, b_jx)
    _ = _jax_relu_jit(a_jx)
    _ = _jax_softmax_jit(a_jx)

    _row("add (JIT)", (n,),
         _timeit(lambda a=a_vp, b=b_vp: a + b),
         _timeit(lambda a=a_jx, b=b_jx: _jax_add_jit(a, b)), "JAX-JIT")
    _row("relu (JIT)", (n,),
         _timeit(lambda a=a_vp: F.relu(a)),
         _timeit(lambda a=a_jx: _jax_relu_jit(a)), "JAX-JIT")
    _row("softmax (JIT)", (n,),
         _timeit(lambda a=a_vp: F.softmax(a, dim=-1)),
         _timeit(lambda a=a_jx: _jax_softmax_jit(a)), "JAX-JIT")

# ──────────────────────────────────────────────────────────────────────────────
# SECTION 9: FFT
# ──────────────────────────────────────────────────────────────────────────────
print("\n[FFT]")
for n in (1024, 4096, 16384):
    a_vp = vp.randn((n,)); a_np = np.random.randn(n).astype(np.float32); a_jx = jnp.array(a_np)
    _row("rfft", (n,),
         _timeit(lambda a=a_vp: vp.fft.rfft(a)),
         _timeit(lambda a=a_jx: jnp.fft.rfft(a)), "JAX")
    _row("fft", (n,),
         _timeit(lambda a=a_vp: vp.fft.fft(a)),
         _timeit(lambda a=a_jx: jnp.fft.fft(a.astype(jnp.complex64))), "JAX")

# ──────────────────────────────────────────────────────────────────────────────
# SECTION 10: Linear layer
# ──────────────────────────────────────────────────────────────────────────────
print("\n[Linear Layer (x@W+b)]")
for sz in ((64, 512), (256, 1024), (512, 1024)):
    m, k = sz
    X_vp = vp.randn((m, k)); W_vp = vp.randn((k, k)); b_vp = vp.randn((k,))
    X_np = np.random.randn(m, k).astype(np.float32); W_np = np.random.randn(k, k).astype(np.float32); b_np = np.random.randn(k).astype(np.float32)
    X_jx = jnp.array(X_np); W_jx = jnp.array(W_np); b_jx = jnp.array(b_np)
    _row("linear (x@W+b)", sz,
         _timeit(lambda X=X_vp, W=W_vp, b=b_vp: vp.matmul(X, W.T) + b),
         _timeit(lambda X=X_jx, W=W_jx, b=b_jx: X @ W.T + b), "JAX")

# ──────────────────────────────────────────────────────────────────────────────
# Summary
# ──────────────────────────────────────────────────────────────────────────────
print("\n" + "="*92)
print("SUMMARY:")
for label, (wins, total) in _wins.items():
    print(f"  VP vs {label}: {wins}/{total} = {wins/total*100:.0f}% win rate")
