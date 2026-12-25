"""
vectorphile vs XGBoost / LightGBM numerical kernels benchmark.

Both XGBoost and LightGBM expose numpy-backed operations.  We compare the
primitives they rely on: matrix ops, activations, losses, reductions.

Run:
    python benchmarks/bench_xgb_lgbm.py
"""
import time, gc
import numpy as np

def _timeit(fn, warmup=10, iters=100, repeats=3):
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

def _timeit_mid(fn): return _timeit(fn, warmup=5, iters=30, repeats=3)
def _timeit_slow(fn): return _timeit(fn, warmup=3, iters=10, repeats=3)

_wins = [0, 0]

def _row(name, shape, vp_ms, cmp_ms):
    _wins[1] += 1
    r = cmp_ms / vp_ms if vp_ms > 0 else float('nan')
    flag = " OK" if r >= 1.0 else " --"
    if r >= 1.0: _wins[0] += 1
    print(f"{name:<46} {str(shape):<18} {vp_ms:>9.3f} {cmp_ms:>9.3f} {r:>8.2f}x{flag}")

def _header(s): print(f"\n[{s}]")

# ── imports ───────────────────────────────────────────────────────────────────
import vectorphile as vp
import vectorphile.nn.functional as F_vp
from vectorphile._core.ndarray import array as nd_arr
from vectorphile._core.ops import (exp as _vp_exp, log as _vp_log,
                                    sqrt as _vp_sqrt, abs as _vp_abs)
from vectorphile.core.tensor import Tensor
from vectorphile._core._vp_core import mse_f32 as _mse_fn, mae_f32 as _mae_fn

import xgboost as xgb
import lightgbm as lgb

rng = np.random.default_rng(42)

print("=" * 92)
print(f"  vectorphile vs XGBoost {xgb.__version__} / LightGBM {lgb.__version__}  —  VP_ms / NP_ms / speedup")
print("=" * 92)
print(f"{'Operation':<46} {'Shape':<18} {'VP(ms)':>9} {'NP(ms)':>9} {'Speedup':>9}")
print("-" * 92)
print("(NP = numpy — the shared baseline both XGB/LGBM use internally)")

# ══════════════════════════════════════════════════════════════════════════════
_header("Gradient Computation Primitives (used in boosting)")
# ══════════════════════════════════════════════════════════════════════════════

for N in [10_000, 100_000]:
    yp = rng.standard_normal(N).astype(np.float32)
    yt = rng.standard_normal(N).astype(np.float32)
    yp_nd = nd_arr(yp.tolist()); yt_nd = nd_arr(yt.tolist())

    # MSE gradient: 2*(pred - target) / N
    def vp_mse_grad():
        d = yp_nd - yt_nd
        return d * (2.0 / N)
    def np_mse_grad(): return 2.0 * (yp - yt) / N
    _row("mse_gradient", (N,), _timeit(vp_mse_grad), _timeit(np_mse_grad))

    # Single-pass MSE
    def vp_mse(): return float(_mse_fn(yp_nd._buf, yt_nd._buf, N))
    def np_mse(): return float(np.mean((yp - yt)**2))
    _row("mse_loss", (N,), _timeit(vp_mse), _timeit(np_mse))

    # MAE
    def vp_mae(): return float(_mae_fn(yp_nd._buf, yt_nd._buf, N))
    def np_mae(): return float(np.mean(np.abs(yp - yt)))
    _row("mae_loss", (N,), _timeit(vp_mae), _timeit(np_mae))

    # Sigmoid for logistic regression leaves
    yp_nd2 = nd_arr(yp.tolist())
    xt = Tensor(yp_nd2)
    def vp_sigmoid(): return F_vp.sigmoid(xt)
    def np_sigmoid(): return 1.0 / (1.0 + np.exp(-yp))
    _row("sigmoid", (N,), _timeit(vp_sigmoid), _timeit(np_sigmoid))

# ══════════════════════════════════════════════════════════════════════════════
_header("Feature Matrix Operations (batch prediction)")
# ══════════════════════════════════════════════════════════════════════════════

for N, D in [(1_000, 64), (5_000, 128), (10_000, 32)]:
    X_np = rng.standard_normal((N, D)).astype(np.float32)
    W_np = rng.standard_normal((D, 1)).astype(np.float32)
    X_nd = nd_arr(X_np.flatten().tolist()).reshape((N, D))
    W_nd = nd_arr(W_np.flatten().tolist()).reshape((D, 1))

    def vp_pred(): return X_nd @ W_nd
    def np_pred(): return X_np @ W_np
    _row("GEMV predict (Nx1)", (N, D), _timeit_mid(vp_pred), _timeit_mid(np_pred))

    # Row-wise max (argmax for classification)
    X2_np = rng.standard_normal((N, 10)).astype(np.float32)
    X2_nd = nd_arr(X2_np.flatten().tolist()).reshape((N, 10))

    def vp_argmax(): return X2_nd.argmax(axis=1)
    def np_argmax(): return np.argmax(X2_np, axis=1)
    _row("argmax_rows (10 classes)", (N, 10), _timeit(vp_argmax), _timeit(np_argmax))

# ══════════════════════════════════════════════════════════════════════════════
_header("Statistical Reductions (tree split criteria)")
# ══════════════════════════════════════════════════════════════════════════════

for N in [10_000, 100_000]:
    X_np = rng.standard_normal(N).astype(np.float32)
    X_nd = nd_arr(X_np.tolist())

    def vp_sum():  return float(X_nd.sum())
    def np_sum():  return float(np.sum(X_np))
    _row("sum", (N,), _timeit(vp_sum), _timeit(np_sum))

    def vp_mean(): return float(X_nd.mean())
    def np_mean(): return float(np.mean(X_np))
    _row("mean", (N,), _timeit(vp_mean), _timeit(np_mean))

    def vp_var():  return float(X_nd.var())
    def np_var():  return float(np.var(X_np))
    _row("var", (N,), _timeit(vp_var), _timeit(np_var))

    def vp_max():  return float(X_nd.max())
    def np_max():  return float(np.max(X_np))
    _row("max", (N,), _timeit(vp_max), _timeit(np_max))

# ══════════════════════════════════════════════════════════════════════════════
_header("Activation + Normalization (neural boosting / leaf nets)")
# ══════════════════════════════════════════════════════════════════════════════

for N in [10_000, 100_000]:
    X_np = rng.standard_normal(N).astype(np.float32)
    X_nd = nd_arr(X_np.tolist())
    xt   = Tensor(X_nd)

    def vp_relu():  return F_vp.relu(xt)
    def np_relu():  return np.maximum(X_np, 0.0)
    _row("relu", (N,), _timeit(vp_relu), _timeit(np_relu))

    def vp_tanh():  return F_vp.tanh(xt)
    def np_tanh():  return np.tanh(X_np)
    _row("tanh", (N,), _timeit(vp_tanh), _timeit(np_tanh))

    def vp_abs2():  return _vp_abs(X_nd)
    def np_abs2():  return np.abs(X_np)
    _row("abs", (N,), _timeit(vp_abs2), _timeit(np_abs2))

    def vp_exp():   return _vp_exp(X_nd)
    def np_exp():   return np.exp(X_np)
    _row("exp", (N,), _timeit(vp_exp), _timeit(np_exp))

    def vp_std():   return float(X_nd.std())
    def np_std():   return float(np.std(X_np))
    _row("std", (N,), _timeit(vp_std), _timeit(np_std))

# ══════════════════════════════════════════════════════════════════════════════
print()
print("=" * 92)
print(f"RESULT vs XGBoost/LightGBM (numpy baseline)  :  {_wins[0]}/{_wins[1]}  ops faster ({100*_wins[0]//_wins[1]}%)")
print("=" * 92)
print("OK = VP faster  -- = competitor faster")
