"""
vectorphile vs SciPy comprehensive benchmark suite.

Run:
    python benchmarks/bench_scipy.py

Requires: pip install scipy
"""
import time, gc, sys
import numpy as np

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
    import vectorphile.fft as vp_fft
except OSError as e:
    print(f"Cannot load vectorphile: {e}"); raise SystemExit(1)

try:
    import scipy
    import scipy.fft as sp_fft
    import scipy.linalg as sp_linalg
    import scipy.signal as sp_signal
    import scipy.stats as sp_stats
    print(f"SciPy version: {scipy.__version__}")
except ImportError:
    print("SciPy not installed — run: pip install scipy")
    raise SystemExit(0)

print(f"\nvectorphile vs SciPy Benchmark")
print(f"{'='*92}")

# ──────────────────────────────────────────────────────────────────────────────
# SECTION 1: FFT
# ──────────────────────────────────────────────────────────────────────────────
_header("SciPy.fft")
print("[FFT / Spectral]")
for n in (1024, 4096, 16384, 65536):
    a_vp = vp.randn((n,)); a_np = np.random.randn(n).astype(np.float32)
    _row("rfft", (n,),
         _timeit(lambda a=a_vp: vp_fft.rfft(a)),
         _timeit(lambda a=a_np: sp_fft.rfft(a)), "SciPy.fft")
    _row("fft", (n,),
         _timeit(lambda a=a_vp: vp_fft.fft(a)),
         _timeit(lambda a=a_np: sp_fft.fft(a)), "SciPy.fft")
    _row("ifft", (n,),
         _timeit(lambda a=a_vp: vp_fft.ifft(vp_fft.fft(a))),
         _timeit(lambda a=a_np: sp_fft.ifft(sp_fft.fft(a))), "SciPy.fft")

# ──────────────────────────────────────────────────────────────────────────────
# SECTION 2: Linear algebra
# ──────────────────────────────────────────────────────────────────────────────
_header("SciPy.linalg")
print("[Linear Algebra]")
for n in (64, 256, 512):
    A_np = np.random.randn(n, n).astype(np.float32)
    A_vp = vp.tensor(A_np)
    # make positive definite for Cholesky
    A_pd_np = (A_np @ A_np.T + n * np.eye(n)).astype(np.float32)
    A_pd_vp = vp.tensor(A_pd_np)
    b_np = np.random.randn(n).astype(np.float32)
    b_vp = vp.tensor(b_np)

    _row("norm (matrix)", (n, n),
         _timeit(lambda A=A_vp: vp.norm(A)),
         _timeit(lambda A=A_np: sp_linalg.norm(A)), "SciPy.linalg")

    if n <= 256:
        _row("det", (n, n),
             _timeit(lambda A=A_vp: vp.linalg.det(A)),
             _timeit(lambda A=A_np: sp_linalg.det(A)), "SciPy.linalg")
        _row("inv", (n, n),
             _timeit(lambda A=A_pd_vp: vp.linalg.inv(A)),
             _timeit(lambda A=A_pd_np: sp_linalg.inv(A)), "SciPy.linalg")
        _row("solve (Ax=b)", (n,),
             _timeit(lambda A=A_pd_vp, b=b_vp: vp.linalg.solve(A, b)),
             _timeit(lambda A=A_pd_np, b=b_np: sp_linalg.solve(A, b)), "SciPy.linalg")

# ──────────────────────────────────────────────────────────────────────────────
# SECTION 3: Signal processing
# ──────────────────────────────────────────────────────────────────────────────
_header("SciPy.signal")
print("[Signal Processing]")
for n in (1024, 4096):
    sig_np = np.random.randn(n).astype(np.float32)
    ker_np = np.array([0.0625, 0.25, 0.375, 0.25, 0.0625], dtype=np.float32)
    sig_vp = vp.tensor(sig_np)
    ker_vp = vp.tensor(ker_np)
    _row("convolve 1D", (n,),
         _timeit(lambda s=sig_vp, k=ker_vp: vp.nn.functional.conv1d(s.reshape(1,1,n), k.reshape(1,1,5), padding=2).reshape(-1)),
         _timeit(lambda s=sig_np, k=ker_np: sp_signal.convolve(s, k, mode='same')), "SciPy.signal")

# ──────────────────────────────────────────────────────────────────────────────
# SECTION 4: Statistics / distributions
# ──────────────────────────────────────────────────────────────────────────────
_header("SciPy.stats")
print("[Statistics]")
for n in (10000, 100000):
    a_vp = vp.randn((n,)); a_np = np.random.randn(n).astype(np.float32)
    _row("mean", (n,),
         _timeit(lambda a=a_vp: a.mean()),
         _timeit(lambda a=a_np: sp_stats.tmean(a)), "SciPy.stats")
    _row("std", (n,),
         _timeit(lambda a=a_vp: a.std()),
         _timeit(lambda a=a_np: sp_stats.tstd(a)), "SciPy.stats")
    _row("zscore (norm)", (n,),
         _timeit(lambda a=a_vp: (a - a.mean()) / (a.std() + 1e-8)),
         _timeit(lambda a=a_np: sp_stats.zscore(a)), "SciPy.stats")

# ──────────────────────────────────────────────────────────────────────────────
# SECTION 5: Neural network ops (VP specialty)
# ──────────────────────────────────────────────────────────────────────────────
_header("SciPy (reference)")
print("[Activation Functions vs SciPy reference]")
for n in (10000, 100000):
    a_vp = vp.randn((n,)); a_np = np.random.randn(n).astype(np.float32)
    pos_np = np.abs(a_np) + 1.0; pos_vp = vp.abs(a_vp) + 1.0

    _row("log1p", (n,),
         _timeit(lambda a=a_vp: vp.log(a + 1)),
         _timeit(lambda a=a_np: np.log1p(a)), "SciPy (reference)")
    _row("sigmoid", (n,),
         _timeit(lambda a=a_vp: F.sigmoid(a)),
         _timeit(lambda a=a_np: sp_stats.logistic.cdf(a)), "SciPy (reference)")
    _row("softplus", (n,),
         _timeit(lambda a=a_vp: vp.log(vp.exp(a) + 1)),
         _timeit(lambda a=a_np: np.log1p(np.exp(a))), "SciPy (reference)")

# ──────────────────────────────────────────────────────────────────────────────
# Summary
# ──────────────────────────────────────────────────────────────────────────────
print("\n" + "="*92)
print("SUMMARY:")
for label, (wins, total) in _wins.items():
    print(f"  VP vs {label}: {wins}/{total} = {wins/total*100:.0f}% win rate")
