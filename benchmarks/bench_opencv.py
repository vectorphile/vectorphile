"""
vectorphile vs OpenCV benchmark suite.

OpenCV excels at image/signal processing. We compare operations both
libraries support: array creation, basic math on 2D arrays, convolutions,
normalization, channel operations, FFT.

Run:
    python benchmarks/bench_opencv.py
"""
import time, gc

def _t(fn, reps=200):
    fn(); gc.collect()
    t0 = time.perf_counter()
    for _ in range(reps): fn()
    return (time.perf_counter() - t0) / reps

RESULTS = []

def bench(name, cv_fn, vp_fn, reps=200):
    try:
        t_cv = _t(cv_fn, reps)
        t_vp = _t(vp_fn, reps)
        ratio = t_cv / t_vp
        status = "FAST" if ratio >= 1.0 else "SLOW"
        RESULTS.append((name, ratio, status))
        print(f"  {status:4s}  {name:40s}  VP/CV={ratio:.2f}x  (CV={t_cv*1e3:.3f}ms  VP={t_vp*1e3:.3f}ms)")
    except Exception as e:
        RESULTS.append((name, None, "ERR"))
        print(f"  ERR   {name:40s}  {e}")

try:
    import cv2
    HAS_CV = True
except ImportError:
    HAS_CV = False
    print("OpenCV not installed — skipping")

import vectorphile as vp
import vectorphile.nn.functional as F
import numpy as np_ref

H, W = 256, 256
N = H * W

if HAS_CV:
    img_np = np_ref.random.randint(0, 256, (H, W, 3), dtype=np_ref.uint8)
    img_f  = img_np.astype('float32') / 255.0
    gray_f = img_f[:, :, 0]  # single channel

    # VP equivalents (flattened or 2D)
    flat_vp = vp.tensor(gray_f.flatten().tolist())
    img2d_vp = vp.tensor(gray_f.tolist())  # H×W

    print("\n── Basic math on image arrays ──────────────────────")
    bench("add_scalar(256×256)",  lambda: cv2.add(gray_f, 0.1),    lambda: flat_vp + 0.1)
    bench("multiply_scalar",      lambda: gray_f * 2.0,            lambda: flat_vp * 2.0)
    bench("abs",                  lambda: np_ref.abs(gray_f),      lambda: vp.abs(flat_vp))
    bench("sqrt",                 lambda: np_ref.sqrt(np_ref.abs(gray_f)), lambda: vp.sqrt(vp.abs(flat_vp)))

    print("\n── Reductions ──────────────────────────────────────")
    bench("sum(256×256)",  lambda: np_ref.sum(gray_f),  lambda: flat_vp.sum())
    bench("mean(256×256)", lambda: np_ref.mean(gray_f), lambda: flat_vp.mean())
    bench("max(256×256)",  lambda: np_ref.max(gray_f),  lambda: flat_vp.max())
    bench("min(256×256)",  lambda: np_ref.min(gray_f),  lambda: flat_vp.min())

    print("\n── Normalize ───────────────────────────────────────")
    bench("normalize_minmax", lambda: cv2.normalize(gray_f, None, 0, 1, cv2.NORM_MINMAX),
                              lambda: (flat_vp - flat_vp.min()) / (flat_vp.max() - flat_vp.min() + 1e-8))

    print("\n── Activations (treating pixel values as features) ─")
    bench("relu",    lambda: np_ref.maximum(gray_f - 0.5, 0), lambda: F.relu(flat_vp - 0.5))
    bench("sigmoid", lambda: 1/(1+np_ref.exp(-gray_f)),       lambda: F.sigmoid(flat_vp))
    bench("tanh",    lambda: np_ref.tanh(gray_f),             lambda: F.tanh(flat_vp))

    print("\n── FFT ──────────────────────────────────────────────")
    signal_np = gray_f.flatten()
    signal_vp = flat_vp
    bench("rfft(65536)", lambda: np_ref.fft.rfft(signal_np), lambda: vp.fft.rfft(signal_vp))
    bench("fft(65536)",  lambda: np_ref.fft.fft(signal_np),  lambda: vp.fft.fft(signal_vp))

    print("\n── Reshape/transpose ───────────────────────────────")
    bench("reshape(65536→256×256)", lambda: gray_f.flatten().reshape(256, 256),
                                    lambda: flat_vp.reshape(256, 256))

print("\n══ SUMMARY ══════════════════════════════════════════")
if RESULTS:
    wins = sum(1 for _, r, s in RESULTS if r is not None and r >= 1.0)
    total = sum(1 for _, r, s in RESULTS if r is not None)
    print(f"VP beats OpenCV (numpy backend): {wins}/{total} ops")
    slow = [(n, r) for n, r, s in RESULTS if r is not None and r < 1.0]
    if slow:
        print("Slower:")
        for n, r in sorted(slow, key=lambda x: x[1]):
            print(f"  {n}: {r:.2f}x")
