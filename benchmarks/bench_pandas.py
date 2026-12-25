"""
vectorphile vs pandas benchmark suite.

Focuses on numerical/array operations both libraries support:
  reductions, element-wise ops, rolling/cumulative, sort, groupby-style aggregations.

Run:
    python benchmarks/bench_pandas.py
"""
import time, gc
import numpy as np
import pandas as pd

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

def _timeit_mid(fn):  return _timeit(fn, warmup=5, iters=30, repeats=3)
def _timeit_slow(fn): return _timeit(fn, warmup=3, iters=10, repeats=3)

_wins = [0, 0]

def _row(name, shape, vp_ms, pd_ms):
    _wins[1] += 1
    r = pd_ms / vp_ms if vp_ms > 0 else float('nan')
    flag = " OK" if r >= 1.0 else " --"
    if r >= 1.0: _wins[0] += 1
    print(f"{name:<46} {str(shape):<18} {vp_ms:>9.3f} {pd_ms:>9.3f} {r:>8.2f}x{flag}")

def _header(s): print(f"\n[{s}]")

# ── imports ───────────────────────────────────────────────────────────────────
import vectorphile as vp
from vectorphile._core.ndarray import array as nd_arr
from vectorphile._core.ops import (exp as _vp_exp, log as _vp_log,
                                    sqrt as _vp_sqrt, abs as _vp_abs)

rng = np.random.default_rng(42)

print("=" * 92)
print(f"  vectorphile vs pandas {pd.__version__}  —  VP_ms / PD_ms / speedup")
print("=" * 92)
print(f"{'Operation':<46} {'Shape':<18} {'VP(ms)':>9} {'PD(ms)':>9} {'Speedup':>9}")
print("-" * 92)

# ══════════════════════════════════════════════════════════════════════════════
_header("1-D Reductions")
# ══════════════════════════════════════════════════════════════════════════════

for N in [10_000, 100_000, 1_000_000]:
    X_np = rng.standard_normal(N).astype(np.float32)
    X_nd = nd_arr(X_np.tolist())
    s = pd.Series(X_np)

    def vp_sum():  return float(X_nd.sum())
    def pd_sum():  return s.sum()
    _row("sum", (N,), _timeit(vp_sum), _timeit(pd_sum))

    def vp_mean(): return float(X_nd.mean())
    def pd_mean(): return s.mean()
    _row("mean", (N,), _timeit(vp_mean), _timeit(pd_mean))

    def vp_std():  return float(X_nd.std())
    def pd_std():  return s.std()
    _row("std", (N,), _timeit(vp_std), _timeit(pd_std))

    def vp_max():  return float(X_nd.max())
    def pd_max():  return s.max()
    _row("max", (N,), _timeit(vp_max), _timeit(pd_max))

    def vp_min():  return float(X_nd.min())
    def pd_min():  return s.min()
    _row("min", (N,), _timeit(vp_min), _timeit(pd_min))

# ══════════════════════════════════════════════════════════════════════════════
_header("Element-wise Ops")
# ══════════════════════════════════════════════════════════════════════════════

for N in [100_000]:
    X_np = rng.standard_normal(N).astype(np.float32)
    Y_np = rng.standard_normal(N).astype(np.float32) + 1.0
    X_nd = nd_arr(X_np.tolist())
    Y_nd = nd_arr(Y_np.tolist())
    s_x  = pd.Series(X_np); s_y = pd.Series(Y_np)

    def vp_add():  return X_nd + Y_nd
    def pd_add():  return s_x + s_y
    _row("add", (N,), _timeit(vp_add), _timeit(pd_add))

    def vp_mul():  return X_nd * Y_nd
    def pd_mul():  return s_x * s_y
    _row("mul", (N,), _timeit(vp_mul), _timeit(pd_mul))

    def vp_abs2(): return _vp_abs(X_nd)
    def pd_abs2(): return s_x.abs()
    _row("abs", (N,), _timeit(vp_abs2), _timeit(pd_abs2))

    def vp_exp():  return _vp_exp(X_nd)
    def pd_exp():  return np.exp(s_x)
    _row("exp", (N,), _timeit(vp_exp), _timeit(pd_exp))

    def vp_log():  return _vp_log(Y_nd)
    def pd_log():  return np.log(s_y)
    _row("log", (N,), _timeit(vp_log), _timeit(pd_log))

    def vp_sqrt(): return _vp_sqrt(Y_nd)
    def pd_sqrt(): return np.sqrt(s_y)
    _row("sqrt", (N,), _timeit(vp_sqrt), _timeit(pd_sqrt))

    def vp_clip():
        from vectorphile._core.ops import clip as _c
        return _c(X_nd, -2.0, 2.0)
    def pd_clip(): return s_x.clip(-2.0, 2.0)
    _row("clip", (N,), _timeit(vp_clip), _timeit(pd_clip))

# ══════════════════════════════════════════════════════════════════════════════
_header("2-D Column Reductions (DataFrame-like)")
# ══════════════════════════════════════════════════════════════════════════════

for N, D in [(10_000, 32), (100_000, 32)]:
    X_np = rng.standard_normal((N, D)).astype(np.float32)
    X_nd = nd_arr(X_np.flatten().tolist()).reshape((N, D))
    df   = pd.DataFrame(X_np)

    def vp_col_mean(): return X_nd.mean(axis=0)
    def pd_col_mean(): return df.mean()
    _row("col_mean", (N, D), _timeit_mid(vp_col_mean), _timeit_mid(pd_col_mean))

    def vp_col_sum():  return X_nd.sum(axis=0)
    def pd_col_sum():  return df.sum()
    _row("col_sum", (N, D), _timeit_mid(vp_col_sum), _timeit_mid(pd_col_sum))

    def vp_row_sum():  return X_nd.sum(axis=1)
    def pd_row_sum():  return df.sum(axis=1)
    _row("row_sum", (N, D), _timeit_mid(vp_row_sum), _timeit_mid(pd_row_sum))

    def vp_row_max():  return X_nd.max(axis=1)
    def pd_row_max():  return df.max(axis=1)
    _row("row_max", (N, D), _timeit_mid(vp_row_max), _timeit_mid(pd_row_max))

# ══════════════════════════════════════════════════════════════════════════════
_header("Cumulative / Scan Ops")
# ══════════════════════════════════════════════════════════════════════════════

for N in [10_000, 100_000]:
    X_np = rng.standard_normal(N).astype(np.float32)
    X_nd = nd_arr(X_np.tolist())
    s    = pd.Series(X_np)

    def vp_cumsum(): return X_nd.cumsum()
    def pd_cumsum(): return s.cumsum()
    _row("cumsum", (N,), _timeit_mid(vp_cumsum), _timeit_mid(pd_cumsum))

# ══════════════════════════════════════════════════════════════════════════════
_header("Dot Product / Linear Algebra")
# ══════════════════════════════════════════════════════════════════════════════

for N, D in [(1_000, 128), (5_000, 256)]:
    X_np = rng.standard_normal((N, D)).astype(np.float32)
    W_np = rng.standard_normal((D, 10)).astype(np.float32)
    X_nd = nd_arr(X_np.flatten().tolist()).reshape((N, D))
    W_nd = nd_arr(W_np.flatten().tolist()).reshape((D, 10))
    df_x = pd.DataFrame(X_np); df_w = pd.DataFrame(W_np)

    def vp_gemm(): return X_nd @ W_nd
    def pd_gemm(): return df_x.values @ df_w.values
    _row("GEMM (NxD)@(Dx10)", (N, D), _timeit_mid(vp_gemm), _timeit_mid(pd_gemm))

# ══════════════════════════════════════════════════════════════════════════════
print()
print("=" * 92)
print(f"RESULT vs pandas  :  {_wins[0]}/{_wins[1]}  ops faster ({100*_wins[0]//_wins[1]}%)")
print("=" * 92)
print("OK = VP faster  -- = competitor faster")
