"""
vectorphile vs Polars benchmark suite.

Polars is a Rust-backed DataFrame library. We compare on numerical operations:
reductions, element-wise ops, and aggregations over Series/DataFrames.

Run:
    python benchmarks/bench_polars.py
"""
import time, gc
import numpy as np
import polars as pl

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

_wins = [0, 0]

def _row(name, shape, vp_ms, pl_ms):
    _wins[1] += 1
    r = pl_ms / vp_ms if vp_ms > 0 else float('nan')
    flag = " OK" if r >= 1.0 else " --"
    if r >= 1.0: _wins[0] += 1
    print(f"{name:<46} {str(shape):<18} {vp_ms:>9.3f} {pl_ms:>9.3f} {r:>8.2f}x{flag}")

def _header(s): print(f"\n[{s}]")

# ── imports ───────────────────────────────────────────────────────────────────
import vectorphile as vp
from vectorphile._core.ndarray import array as nd_arr
from vectorphile._core.ops import (exp as _vp_exp, log as _vp_log,
                                    sqrt as _vp_sqrt, abs as _vp_abs,
                                    clip as _vp_clip)
from vectorphile._core._vp_core import mse_f32 as _mse_fn, mae_f32 as _mae_fn

rng = np.random.default_rng(42)

print("=" * 92)
print(f"  vectorphile vs Polars {pl.__version__}  —  VP_ms / PL_ms / speedup")
print("=" * 92)
print(f"{'Operation':<46} {'Shape':<18} {'VP(ms)':>9} {'PL(ms)':>9} {'Speedup':>9}")
print("-" * 92)

# ══════════════════════════════════════════════════════════════════════════════
_header("1-D Reductions (Series)")
# ══════════════════════════════════════════════════════════════════════════════

for N in [10_000, 100_000, 1_000_000]:
    X_np = rng.standard_normal(N).astype(np.float32)
    X_nd = nd_arr(X_np.tolist())
    s = pl.Series(X_np)

    def vp_sum():  return float(X_nd.sum())
    def pl_sum():  return s.sum()
    _row("sum", (N,), _timeit(vp_sum), _timeit(pl_sum))

    def vp_mean(): return float(X_nd.mean())
    def pl_mean(): return s.mean()
    _row("mean", (N,), _timeit(vp_mean), _timeit(pl_mean))

    def vp_std():  return float(X_nd.std())
    def pl_std():  return s.std()
    _row("std", (N,), _timeit(vp_std), _timeit(pl_std))

    def vp_max():  return float(X_nd.max())
    def pl_max():  return s.max()
    _row("max", (N,), _timeit(vp_max), _timeit(pl_max))

    def vp_min():  return float(X_nd.min())
    def pl_min():  return s.min()
    _row("min", (N,), _timeit(vp_min), _timeit(pl_min))

# ══════════════════════════════════════════════════════════════════════════════
_header("Element-wise Ops (Series)")
# ══════════════════════════════════════════════════════════════════════════════

for N in [100_000]:
    X_np = rng.standard_normal(N).astype(np.float32)
    Y_np = rng.standard_normal(N).astype(np.float32) + 1.0
    X_nd = nd_arr(X_np.tolist())
    Y_nd = nd_arr(Y_np.tolist())
    s_x  = pl.Series(X_np); s_y = pl.Series(Y_np)

    def vp_add():  return X_nd + Y_nd
    def pl_add():  return s_x + s_y
    _row("add", (N,), _timeit(vp_add), _timeit(pl_add))

    def vp_mul():  return X_nd * Y_nd
    def pl_mul():  return s_x * s_y
    _row("mul", (N,), _timeit(vp_mul), _timeit(pl_mul))

    def vp_abs2(): return _vp_abs(X_nd)
    def pl_abs2(): return s_x.abs()
    _row("abs", (N,), _timeit(vp_abs2), _timeit(pl_abs2))

    Y2_nd = nd_arr(Y_np.tolist())
    def vp_exp():  return _vp_exp(X_nd)
    def pl_exp():  return s_x.exp()
    _row("exp", (N,), _timeit(vp_exp), _timeit(pl_exp))

    def vp_log():  return _vp_log(Y2_nd)
    def pl_log():  return s_y.log(base=2.718281828)
    _row("log", (N,), _timeit(vp_log), _timeit(pl_log))

    def vp_sqrt(): return _vp_sqrt(Y2_nd)
    def pl_sqrt(): return s_y.sqrt()
    _row("sqrt", (N,), _timeit(vp_sqrt), _timeit(pl_sqrt))

    def vp_clip(): return _vp_clip(X_nd, -2.0, 2.0)
    def pl_clip(): return s_x.clip(-2.0, 2.0)
    _row("clip", (N,), _timeit(vp_clip), _timeit(pl_clip))

# ══════════════════════════════════════════════════════════════════════════════
_header("Cumulative Ops")
# ══════════════════════════════════════════════════════════════════════════════

for N in [10_000, 100_000]:
    X_np = rng.standard_normal(N).astype(np.float32)
    X_nd = nd_arr(X_np.tolist())
    s = pl.Series(X_np)

    def vp_cumsum(): return X_nd.cumsum()
    def pl_cumsum(): return s.cum_sum()
    _row("cumsum", (N,), _timeit(vp_cumsum), _timeit(pl_cumsum))

# ══════════════════════════════════════════════════════════════════════════════
_header("Loss Functions")
# ══════════════════════════════════════════════════════════════════════════════

for N in [10_000, 100_000]:
    yp = rng.standard_normal(N).astype(np.float32)
    yt = rng.standard_normal(N).astype(np.float32)
    yp_nd = nd_arr(yp.tolist()); yt_nd = nd_arr(yt.tolist())
    sp_y = pl.Series(yp); sp_t = pl.Series(yt)

    def vp_mse(): return float(_mse_fn(yp_nd._buf, yt_nd._buf, N))
    def pl_mse(): return float(((sp_y - sp_t) ** 2).mean())
    _row("mse_loss", (N,), _timeit(vp_mse), _timeit(pl_mse))

    def vp_mae(): return float(_mae_fn(yp_nd._buf, yt_nd._buf, N))
    def pl_mae(): return float((sp_y - sp_t).abs().mean())
    _row("mae_loss", (N,), _timeit(vp_mae), _timeit(pl_mae))

# ══════════════════════════════════════════════════════════════════════════════
_header("2-D Aggregations (DataFrame)")
# ══════════════════════════════════════════════════════════════════════════════

for N, D in [(10_000, 32), (100_000, 32)]:
    X_np = rng.standard_normal((N, D)).astype(np.float32)
    X_nd = nd_arr(X_np.flatten().tolist()).reshape((N, D))
    df   = pl.DataFrame({str(i): X_np[:, i] for i in range(D)})

    def vp_col_mean(): return X_nd.mean(axis=0)
    def pl_col_mean(): return df.mean()
    _row("col_mean", (N, D), _timeit_mid(vp_col_mean), _timeit_mid(pl_col_mean))

    def vp_col_sum():  return X_nd.sum(axis=0)
    def pl_col_sum():  return df.sum()
    _row("col_sum", (N, D), _timeit_mid(vp_col_sum), _timeit_mid(pl_col_sum))

# ══════════════════════════════════════════════════════════════════════════════
print()
print("=" * 92)
print(f"RESULT vs Polars  :  {_wins[0]}/{_wins[1]}  ops faster ({100*_wins[0]//_wins[1]}%)")
print("=" * 92)
print("OK = VP faster  -- = competitor faster")
