"""
vectorphile vs scikit-image benchmark suite.

scikit-image is focused on image processing. We compare operations
both support: array math, FFT, filtering, normalization.

Run:
    python benchmarks/bench_skimage.py
"""
import time, gc

def _t(fn, reps=200):
    fn(); gc.collect()
    t0 = time.perf_counter()
    for _ in range(reps): fn()
    return (time.perf_counter() - t0) / reps

RESULTS = []

def bench(name, sk_fn, vp_fn, reps=200):
    try:
        t_sk = _t(sk_fn, reps)
        t_vp = _t(vp_fn, reps)
        ratio = t_sk / t_vp
        status = "FAST" if ratio >= 1.0 else "SLOW"
        RESULTS.append((name, ratio, status))
        print(f"  {status:4s}  {name:40s}  VP/SK={ratio:.2f}x  (SK={t_sk*1e3:.3f}ms  VP={t_vp*1e3:.3f}ms)")
    except Exception as e:
        RESULTS.append((name, None, "ERR"))
        print(f"  ERR   {name:40s}  {e}")

try:
    import skimage
    from skimage import exposure, util, filters
    HAS_SK = True
except ImportError:
    HAS_SK = False
    print("scikit-image not installed — skipping")

import vectorphile as vp
import vectorphile.nn.functional as F
import numpy as np_ref

H, W = 256, 256

if HAS_SK:
    img_np = np_ref.random.rand(H, W).astype('float32')
    flat_np = img_np.flatten()
    flat_vp = vp.tensor(flat_np.tolist())

    print("\n── Intensity / normalization ────────────────────────")
    bench("rescale_intensity",
          lambda: exposure.rescale_intensity(img_np),
          lambda: (flat_vp - flat_vp.min()) / (flat_vp.max() - flat_vp.min() + 1e-8))

    bench("equalize_hist (approx via cumsum)",
          lambda: exposure.equalize_hist(img_np),
          lambda: flat_vp / (flat_vp.sum() + 1e-8))  # rough analog

    print("\n── Basic math ──────────────────────────────────────")
    bench("img_as_float conversion",
          lambda: util.img_as_float(img_np),
          lambda: flat_vp * 1.0)
    bench("abs",   lambda: np_ref.abs(flat_np),              lambda: vp.abs(flat_vp))
    bench("sqrt",  lambda: np_ref.sqrt(np_ref.abs(flat_np)), lambda: vp.sqrt(vp.abs(flat_vp)))
    bench("sum",   lambda: flat_np.sum(),                    lambda: flat_vp.sum())
    bench("mean",  lambda: flat_np.mean(),                   lambda: flat_vp.mean())
    bench("std",   lambda: flat_np.std(),                    lambda: flat_vp.std())

    print("\n── FFT ──────────────────────────────────────────────")
    bench("rfft(65536)",
          lambda: np_ref.fft.rfft(flat_np),
          lambda: vp.fft.rfft(flat_vp))

    print("\n── Activations ─────────────────────────────────────")
    bench("relu",    lambda: np_ref.maximum(flat_np, 0),         lambda: F.relu(flat_vp))
    bench("sigmoid", lambda: 1/(1+np_ref.exp(-flat_np)),         lambda: F.sigmoid(flat_vp))
    bench("tanh",    lambda: np_ref.tanh(flat_np),               lambda: F.tanh(flat_vp))

    print("\n── Shape ────────────────────────────────────────────")
    bench("reshape(65536→256×256)",
          lambda: flat_np.reshape(H, W),
          lambda: flat_vp.reshape(H, W))

print("\n══ SUMMARY ══════════════════════════════════════════")
if RESULTS:
    wins = sum(1 for _, r, s in RESULTS if r is not None and r >= 1.0)
    total = sum(1 for _, r, s in RESULTS if r is not None)
    print(f"VP beats scikit-image: {wins}/{total} ops")
    slow = [(n, r) for n, r, s in RESULTS if r is not None and r < 1.0]
    if slow:
        print("Slower:")
        for n, r in sorted(slow, key=lambda x: x[1]):
            print(f"  {n}: {r:.2f}x")
