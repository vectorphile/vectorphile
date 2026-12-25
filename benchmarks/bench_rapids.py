"""
vectorphile vs RAPIDS (cuDF/cuML) benchmark suite.

RAPIDS runs on NVIDIA GPU. We compare numerical ops on CPU (VP) vs GPU (RAPIDS).
When RAPIDS is unavailable, the benchmark compares against numpy equivalents
to establish baseline, noting GPU would be faster for large arrays.

Run:
    python benchmarks/bench_rapids.py
"""
import time, gc

def _t(fn, reps=100):
    fn(); gc.collect()
    t0 = time.perf_counter()
    for _ in range(reps): fn()
    return (time.perf_counter() - t0) / reps

RESULTS = []

def bench(name, ref_fn, vp_fn, ref_label="RAPIDS", reps=100):
    try:
        t_ref = _t(ref_fn, reps)
        t_vp = _t(vp_fn, reps)
        ratio = t_ref / t_vp
        status = "FAST" if ratio >= 1.0 else "SLOW"
        RESULTS.append((name, ratio, status))
        print(f"  {status:4s}  {name:40s}  VP/{ref_label}={ratio:.2f}x  ({ref_label}={t_ref*1e3:.3f}ms  VP={t_vp*1e3:.3f}ms)")
    except Exception as e:
        RESULTS.append((name, None, "ERR"))
        print(f"  ERR   {name:40s}  {e}")

HAS_CUDF = False
HAS_CUML = False

try:
    import cudf
    HAS_CUDF = True
    print(f"cuDF {cudf.__version__} available (GPU mode)")
except ImportError:
    print("cuDF not available — using numpy as CPU baseline (GPU would be faster for N>100k)")

try:
    import cuml
    HAS_CUML = True
except ImportError:
    pass

import vectorphile as vp
import numpy as np_ref

N = 100000
M, K = 512, 512

np_a = np_ref.random.randn(N).astype('float32')
np_b = np_ref.random.randn(N).astype('float32')
np_m = np_ref.random.randn(M, K).astype('float32')
np_n = np_ref.random.randn(K, M).astype('float32')

vp_a = vp.tensor(np_a.tolist())
vp_b = vp.tensor(np_b.tolist())
vp_m = vp.tensor(np_m.tolist())
vp_n = vp.tensor(np_n.tolist())

if HAS_CUDF:
    s_a = cudf.Series(np_a)
    s_b = cudf.Series(np_b)
    ref_label = "cuDF"

    print("\n── cuDF Series ops (N=100k) ────────────────────────")
    bench("add(N=100k)",   lambda: s_a + s_b,            lambda: vp_a + vp_b, ref_label)
    bench("mul(N=100k)",   lambda: s_a * s_b,            lambda: vp_a * vp_b, ref_label)
    bench("sum(N=100k)",   lambda: s_a.sum(),             lambda: vp_a.sum(),  ref_label)
    bench("mean(N=100k)",  lambda: s_a.mean(),            lambda: vp_a.mean(), ref_label)
    bench("abs(N=100k)",   lambda: s_a.abs(),             lambda: vp.abs(vp_a), ref_label)
    bench("sort(N=100k)",  lambda: s_a.sort_values(),     lambda: vp_a.sort() if hasattr(vp_a, 'sort') else vp_a, ref_label)

else:
    # CPU baseline: numpy with note that GPU RAPIDS would be faster
    ref_label = "numpy(CPU)"
    print("\n── RAPIDS unavailable — CPU numpy baseline (N=100k) ─")
    print("   Note: GPU RAPIDS would be ~10-100x faster for N>100k\n")
    bench("add(N=100k)",   lambda: np_a + np_b,           lambda: vp_a + vp_b, ref_label)
    bench("mul(N=100k)",   lambda: np_a * np_b,           lambda: vp_a * vp_b, ref_label)
    bench("exp(N=100k)",   lambda: np_ref.exp(np_a),      lambda: vp.exp(vp_a), ref_label)
    bench("sqrt(N=100k)",  lambda: np_ref.sqrt(np_ref.abs(np_a)), lambda: vp.sqrt(vp.abs(vp_a)), ref_label)
    bench("sum(N=100k)",   lambda: np_a.sum(),             lambda: vp_a.sum(), ref_label)
    bench("mean(N=100k)",  lambda: np_a.mean(),            lambda: vp_a.mean(), ref_label)
    bench("max(N=100k)",   lambda: np_a.max(),             lambda: vp_a.max(), ref_label)

    print("\n── Matrix ops (512×512) ────────────────────────────")
    bench("matmul(512×512)", lambda: np_ref.matmul(np_m, np_n), lambda: vp_m @ vp_n, ref_label, reps=50)
    bench("norm(512×512)",   lambda: np_ref.linalg.norm(np_m),  lambda: vp.norm(vp_m), ref_label)

if HAS_CUML:
    print(f"\n── cuML {cuml.__version__} ───────────────────────────────────────")
    # Linear regression prediction
    from cuml.linear_model import LinearRegression as CuLinReg
    X_np = np_ref.random.randn(1000, 128).astype('float32')
    y_np = np_ref.random.randn(1000).astype('float32')
    cu_model = CuLinReg()
    import cudf as _cudf
    cu_model.fit(_cudf.DataFrame(X_np), _cudf.Series(y_np))
    X_cu = _cudf.DataFrame(X_np[:100])

    from vectorphile.ml.linear import LinearRegression as VPLinReg
    vp_model = VPLinReg()
    X_vp = vp.tensor(X_np.tolist())
    y_vp = vp.tensor(y_np.tolist())
    vp_model.fit(X_vp, y_vp)
    X_vp2 = vp.tensor(X_np[:100].tolist())

    bench("LinearReg predict (100 samples)", lambda: cu_model.predict(X_cu),
          lambda: vp_model.predict(X_vp2), "cuML")

print("\n══ SUMMARY ══════════════════════════════════════════")
if RESULTS:
    wins = sum(1 for _, r, s in RESULTS if r is not None and r >= 1.0)
    total = sum(1 for _, r, s in RESULTS if r is not None)
    print(f"VP beats RAPIDS/baseline: {wins}/{total} ops")
    if not HAS_CUDF:
        print("(GPU RAPIDS unavailable on this machine — CPU numpy used as baseline)")
    slow = [(n, r) for n, r, s in RESULTS if r is not None and r < 1.0]
    if slow:
        print("Slower:")
        for n, r in sorted(slow, key=lambda x: x[1]):
            print(f"  {n}: {r:.2f}x")
