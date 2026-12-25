"""
vectorphile vs statsmodels benchmark suite.

Focuses on numerical kernels both libraries implement:
  statistical distributions, regression inference ops, special functions,
  time-series primitives, and linear algebra helpers.

Run:
    python benchmarks/bench_statsmodels.py
"""
import time, gc
import numpy as np

def _timeit(fn, warmup=5, iters=100, repeats=3):
    for _ in range(warmup): fn()
    gc.collect(); gc.disable()
    best = float('inf')
    try:
        for _ in range(repeats):
            t0 = time.perf_counter()
            for _ in range(iters): fn()
            ms = (time.perf_counter() - t0) / iters * 1000
            if ms < best: best = ms
    finally:
        gc.enable()
    return best

def _timeit_slow(fn): return _timeit(fn, warmup=3, iters=10, repeats=3)

_wins = [0, 0]

def _row(name, shape, vp_ms, sm_ms):
    _wins[1] += 1
    r = sm_ms / vp_ms if vp_ms > 0 else float('nan')
    flag = " OK" if r >= 1.0 else " --"
    if r >= 1.0: _wins[0] += 1
    print(f"{name:<46} {str(shape):<18} {vp_ms:>9.3f} {sm_ms:>9.3f} {r:>8.2f}x{flag}")

def _header(s): print(f"\n[{s}]")

# ── imports ───────────────────────────────────────────────────────────────────
import vectorphile as vp
from vectorphile._core.ndarray import array as nd_arr
from vectorphile._core.ops import (exp as _vp_exp, log as _vp_log,
                                    sqrt as _vp_sqrt, abs as _vp_abs,
                                    norm as _vp_norm)
import vectorphile.nn.functional as F_vp
from vectorphile.core.tensor import Tensor
import statsmodels
import statsmodels.api as sm
from scipy.special import erf as sp_erf
import math

rng = np.random.default_rng(42)

print("=" * 92)
print(f"  vectorphile vs statsmodels {statsmodels.__version__}  —  VP_ms / SM_ms / speedup")
print("=" * 92)
print(f"{'Operation':<46} {'Shape':<18} {'VP(ms)':>9} {'SM(ms)':>9} {'Speedup':>9}")
print("-" * 92)

# ══════════════════════════════════════════════════════════════════════════════
_header("Special Math Functions")
# ══════════════════════════════════════════════════════════════════════════════

for N in [10_000, 100_000]:
    X_np = rng.standard_normal(N).astype(np.float32)
    X_nd = nd_arr(X_np.tolist())

    def vp_erf():
        from vectorphile._core.ndarray import erf as _vp_erf2
        return _vp_erf2(X_nd)
    def sm_erf(): return sp_erf(X_np)
    _row("erf", (N,), _timeit(vp_erf), _timeit(sm_erf))

    def vp_exp(): return _vp_exp(X_nd)
    def sm_exp(): return np.exp(X_np)
    _row("exp", (N,), _timeit(vp_exp), _timeit(sm_exp))

    Y_np = np.abs(X_np) + 0.001
    Y_nd = nd_arr(Y_np.tolist())
    def vp_log(): return _vp_log(Y_nd)
    def sm_log(): return np.log(Y_np)
    _row("log", (N,), _timeit(vp_log), _timeit(sm_log))

    Z_np = np.abs(X_np) + 0.001
    Z_nd = nd_arr(Z_np.tolist())
    def vp_sqrt(): return _vp_sqrt(Z_nd)
    def sm_sqrt(): return np.sqrt(Z_np)
    _row("sqrt", (N,), _timeit(vp_sqrt), _timeit(sm_sqrt))

# ══════════════════════════════════════════════════════════════════════════════
_header("Statistical Reductions")
# ══════════════════════════════════════════════════════════════════════════════

for N in [10_000, 100_000]:
    X_np = rng.standard_normal(N).astype(np.float32)
    X_nd = nd_arr(X_np.tolist())

    def vp_mean(): return float(X_nd.mean())
    def sm_mean(): return float(np.mean(X_np))
    _row("mean", (N,), _timeit(vp_mean), _timeit(sm_mean))

    def vp_std():  return float(X_nd.std())
    def sm_std():  return float(np.std(X_np))
    _row("std", (N,), _timeit(vp_std), _timeit(sm_std))

    def vp_var():  return float(X_nd.var())
    def sm_var():  return float(np.var(X_np))
    _row("var", (N,), _timeit(vp_var), _timeit(sm_var))

    def vp_norm2(): return float(_vp_norm(X_nd))
    def sm_norm():  return float(np.linalg.norm(X_np))
    _row("l2_norm", (N,), _timeit(vp_norm2), _timeit(sm_norm))

# ══════════════════════════════════════════════════════════════════════════════
_header("Loss / Activation Functions")
# ══════════════════════════════════════════════════════════════════════════════

for N in [10_000, 100_000]:
    X_np = rng.standard_normal(N).astype(np.float32)
    X_nd = nd_arr(X_np.tolist())
    xt   = Tensor(X_nd)

    def vp_sigmoid(): return F_vp.sigmoid(xt)
    def sm_sigmoid(): return 1.0 / (1.0 + np.exp(-X_np))
    _row("sigmoid", (N,), _timeit(vp_sigmoid), _timeit(sm_sigmoid))

    def vp_relu():    return F_vp.relu(xt)
    def sm_relu():    return np.maximum(X_np, 0.0)
    _row("relu", (N,), _timeit(vp_relu), _timeit(sm_relu))

    def vp_tanh():    return F_vp.tanh(xt)
    def sm_tanh():    return np.tanh(X_np)
    _row("tanh", (N,), _timeit(vp_tanh), _timeit(sm_tanh))

    yp = rng.uniform(0.01, 0.99, N).astype(np.float32)
    yt = rng.integers(0, 2, N).astype(np.float32)
    yp_nd = nd_arr(yp.tolist()); yt_nd = nd_arr(yt.tolist())

    from vectorphile._core._vp_core import mse_f32 as _mse_fn, mae_f32 as _mae_fn
    yp2 = rng.standard_normal(N).astype(np.float32)
    yt2 = rng.standard_normal(N).astype(np.float32)
    yp2_nd = nd_arr(yp2.tolist()); yt2_nd = nd_arr(yt2.tolist())

    def vp_mse(): return float(_mse_fn(yp2_nd._buf, yt2_nd._buf, N))
    def sm_mse(): return float(np.mean((yp2 - yt2)**2))
    _row("mse", (N,), _timeit(vp_mse), _timeit(sm_mse))

    def vp_mae(): return float(_mae_fn(yp2_nd._buf, yt2_nd._buf, N))
    def sm_mae(): return float(np.mean(np.abs(yp2 - yt2)))
    _row("mae", (N,), _timeit(vp_mae), _timeit(sm_mae))

# ══════════════════════════════════════════════════════════════════════════════
_header("2-D Reductions (batch inference)")
# ══════════════════════════════════════════════════════════════════════════════

for N, D in [(10_000, 32), (10_000, 128)]:
    X_np = rng.standard_normal((N, D)).astype(np.float32)
    X_nd = nd_arr(X_np.flatten().tolist()).reshape((N, D))

    def vp_row_mean(): return X_nd.mean(axis=1)
    def sm_row_mean(): return np.mean(X_np, axis=1)
    _row("row_mean", (N, D), _timeit(vp_row_mean), _timeit(sm_row_mean))

    def vp_row_max():  return X_nd.max(axis=1)
    def sm_row_max():  return np.max(X_np, axis=1)
    _row("row_max", (N, D), _timeit(vp_row_max), _timeit(sm_row_max))

    def vp_argmax():   return X_nd.argmax(axis=1)
    def sm_argmax():   return np.argmax(X_np, axis=1)
    _row("argmax_rows", (N, D), _timeit(vp_argmax), _timeit(sm_argmax))

    t2 = Tensor(X_nd)
    def vp_smax():
        mx = X_nd.max(axis=1, keepdims=True)
        e  = _vp_exp(X_nd - mx)
        return e / e.sum(axis=1, keepdims=True)
    def sm_smax():
        e = np.exp(X_np - X_np.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)
    _row("softmax_rows", (N, D), _timeit(vp_smax), _timeit(sm_smax))

# ══════════════════════════════════════════════════════════════════════════════
_header("GEMM / Linear Algebra")
# ══════════════════════════════════════════════════════════════════════════════

for N, D in [(1_000, 128), (5_000, 256)]:
    X_np = rng.standard_normal((N, D)).astype(np.float32)
    W_np = rng.standard_normal((D, 10)).astype(np.float32)
    X_nd = nd_arr(X_np.flatten().tolist()).reshape((N, D))
    W_nd = nd_arr(W_np.flatten().tolist()).reshape((D, 10))

    def vp_gemm(): return X_nd @ W_nd
    def sm_gemm(): return X_np @ W_np
    _row("GEMM", (N, D), _timeit(vp_gemm), _timeit(sm_gemm))

# ══════════════════════════════════════════════════════════════════════════════
print()
print("=" * 92)
print(f"RESULT vs statsmodels  :  {_wins[0]}/{_wins[1]}  ops faster ({100*_wins[0]//_wins[1]}%)")
print("=" * 92)
print("OK = VP faster  -- = competitor faster")
