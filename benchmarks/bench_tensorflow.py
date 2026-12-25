"""
vectorphile vs TensorFlow/Keras benchmark suite.

Covers: array creation, element-wise math, reductions, matrix ops,
        activations, softmax, dense layer forward pass, norm, concat/stack.

Run:
    python benchmarks/bench_tensorflow.py
"""
import time, gc

def _t(fn, reps=200):
    fn(); gc.collect()
    t0 = time.perf_counter()
    for _ in range(reps): fn()
    return (time.perf_counter() - t0) / reps

RESULTS = []

def bench(name, tf_fn, vp_fn, reps=200):
    try:
        t_tf = _t(tf_fn, reps)
        t_vp = _t(vp_fn, reps)
        ratio = t_tf / t_vp
        status = "FAST" if ratio >= 1.0 else "SLOW"
        RESULTS.append((name, ratio, status))
        print(f"  {status:4s}  {name:40s}  VP/TF={ratio:.2f}x  (TF={t_tf*1e3:.3f}ms  VP={t_vp*1e3:.3f}ms)")
    except Exception as e:
        RESULTS.append((name, None, "ERR"))
        print(f"  ERR   {name:40s}  {e}")

try:
    import tensorflow as tf
    tf.config.set_visible_devices([], 'GPU')  # CPU only for fair comparison
    HAS_TF = True
except ImportError:
    HAS_TF = False
    print("TensorFlow not installed — skipping")

import vectorphile as vp
import vectorphile.nn.functional as F

N = 10000
M, K = 256, 256

if HAS_TF:
    import numpy as np_ref
    a_np = np_ref.random.randn(N).astype('float32')
    b_np = np_ref.random.randn(N).astype('float32')
    m_np = np_ref.random.randn(M, K).astype('float32')
    n_np = np_ref.random.randn(K, M).astype('float32')

    a_tf = tf.constant(a_np)
    b_tf = tf.constant(b_np)
    m_tf = tf.constant(m_np)
    n_tf = tf.constant(n_np)

    a_vp = vp.tensor(a_np.tolist())
    b_vp = vp.tensor(b_np.tolist())
    m_vp = vp.tensor(m_np.tolist())
    n_vp = vp.tensor(n_np.tolist())

    print("\n── Element-wise ops ────────────────────────────────")
    bench("add(N=10k)",       lambda: tf.add(a_tf, b_tf),       lambda: a_vp + b_vp)
    bench("mul(N=10k)",       lambda: tf.multiply(a_tf, b_tf),  lambda: a_vp * b_vp)
    bench("exp(N=10k)",       lambda: tf.exp(a_tf),             lambda: vp.exp(a_vp))
    bench("sqrt(N=10k)",      lambda: tf.sqrt(tf.abs(a_tf)),    lambda: vp.sqrt(vp.abs(a_vp)))
    bench("abs(N=10k)",       lambda: tf.abs(a_tf),             lambda: vp.abs(a_vp))
    bench("log(N=10k)",       lambda: tf.math.log(tf.abs(a_tf)+1e-6), lambda: vp.log(vp.abs(a_vp)+1e-6))

    print("\n── Reductions ──────────────────────────────────────")
    bench("sum(N=10k)",       lambda: tf.reduce_sum(a_tf),      lambda: a_vp.sum())
    bench("mean(N=10k)",      lambda: tf.reduce_mean(a_tf),     lambda: a_vp.mean())
    bench("max(N=10k)",       lambda: tf.reduce_max(a_tf),      lambda: a_vp.max())
    bench("min(N=10k)",       lambda: tf.reduce_min(a_tf),      lambda: a_vp.min())

    print("\n── Matrix ops ──────────────────────────────────────")
    bench("matmul(256x256)",  lambda: tf.matmul(m_tf, n_tf),    lambda: m_vp @ n_vp)
    bench("norm(256x256)",    lambda: tf.norm(m_tf),             lambda: vp.norm(m_vp))
    bench("transpose(256x256)", lambda: tf.transpose(m_tf),     lambda: m_vp.T)

    print("\n── Activations ─────────────────────────────────────")
    bench("relu(N=10k)",      lambda: tf.nn.relu(a_tf),          lambda: F.relu(a_vp))
    bench("sigmoid(N=10k)",   lambda: tf.nn.sigmoid(a_tf),       lambda: F.sigmoid(a_vp))
    bench("tanh(N=10k)",      lambda: tf.nn.tanh(a_tf),          lambda: F.tanh(a_vp))
    bench("softmax(N=10k)",   lambda: tf.nn.softmax(a_tf),       lambda: F.softmax(a_vp))
    bench("gelu(N=10k)",      lambda: tf.nn.gelu(a_tf),          lambda: F.gelu(a_vp))

    print("\n── Shape ops ───────────────────────────────────────")
    chunks_tf = [tf.constant(np_ref.random.randn(100).astype('f')) for _ in range(10)]
    chunks_vp = [vp.tensor(c.numpy().tolist()) for c in chunks_tf]
    bench("concat(10x100)",   lambda: tf.concat(chunks_tf, axis=0), lambda: vp.cat(chunks_vp))
    bench("stack(10x100)",    lambda: tf.stack(chunks_tf, axis=0),  lambda: vp.stack(chunks_vp))
    bench("reshape(10k→100x100)", lambda: tf.reshape(a_tf, (100,100)), lambda: a_vp.reshape(100,100))

    # Dense layer forward
    w_np = np_ref.random.randn(K, M).astype('f')
    b_np2 = np_ref.random.randn(M).astype('f')
    x_np = np_ref.random.randn(64, K).astype('f')
    x_tf2 = tf.constant(x_np)
    w_tf2 = tf.constant(w_np)
    b_tf2 = tf.constant(b_np2)
    x_vp2 = vp.tensor(x_np.tolist())

    import vectorphile.nn as nn
    fc = nn.Linear(K, M)

    print("\n── Dense layer ─────────────────────────────────────")
    bench("linear(64×256→256)", lambda: tf.matmul(x_tf2, w_tf2) + b_tf2, lambda: fc(x_vp2))

print("\n══ SUMMARY ══════════════════════════════════════════")
if RESULTS:
    wins = sum(1 for _, r, s in RESULTS if r is not None and r >= 1.0)
    total = sum(1 for _, r, s in RESULTS if r is not None)
    print(f"VP beats TensorFlow: {wins}/{total} ops")
    slow = [(n, r) for n, r, s in RESULTS if r is not None and r < 1.0]
    if slow:
        print("Slower than TF:")
        for n, r in sorted(slow, key=lambda x: x[1]):
            print(f"  {n}: {r:.2f}x")
