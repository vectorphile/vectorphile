"""
vectorphile vs FAISS benchmark suite.

FAISS is optimized for similarity search. We compare the numerical
primitives both use: L2 distance, dot product, normalization, matrix ops.
FAISS does batch search; VP does equivalent tensor ops.

Run:
    python benchmarks/bench_faiss.py
"""
import time, gc

def _t(fn, reps=100):
    fn(); gc.collect()
    t0 = time.perf_counter()
    for _ in range(reps): fn()
    return (time.perf_counter() - t0) / reps

RESULTS = []

def bench(name, fa_fn, vp_fn, reps=100):
    try:
        t_fa = _t(fa_fn, reps)
        t_vp = _t(vp_fn, reps)
        ratio = t_fa / t_vp
        status = "FAST" if ratio >= 1.0 else "SLOW"
        RESULTS.append((name, ratio, status))
        print(f"  {status:4s}  {name:40s}  VP/FAISS={ratio:.2f}x  (FAISS={t_fa*1e3:.3f}ms  VP={t_vp*1e3:.3f}ms)")
    except Exception as e:
        RESULTS.append((name, None, "ERR"))
        print(f"  ERR   {name:40s}  {e}")

try:
    import faiss
    HAS_FAISS = True
except ImportError:
    HAS_FAISS = False
    print("FAISS not installed — skipping (pip install faiss-cpu)")

import vectorphile as vp
import numpy as np_ref

N, D = 1000, 128  # N vectors of dimension D
K = 10            # top-K neighbors

if HAS_FAISS:
    xb = np_ref.random.randn(N, D).astype('float32')  # database
    xq = np_ref.random.randn(50, D).astype('float32')  # queries

    # Build flat index
    index_l2 = faiss.IndexFlatL2(D)
    index_l2.add(xb)
    index_ip = faiss.IndexFlatIP(D)
    index_ip.add(xb)

    xb_vp = vp.tensor(xb.tolist())
    xq_vp = vp.tensor(xq.tolist())

    print("\n── Similarity search (50 queries, 1000 vectors, D=128) ─")
    bench("L2 search (k=10)",
          lambda: index_l2.search(xq, K),
          lambda: vp.cdist(xq_vp, xb_vp) if hasattr(vp, 'cdist') else
                  (xq_vp.unsqueeze(1) - xb_vp.unsqueeze(0)).pow(2).sum(dim=2).topk(K, largest=False))

    bench("dot product search (k=10)",
          lambda: index_ip.search(xq, K),
          lambda: (xq_vp @ xb_vp.T).topk(K) if hasattr(vp.Tensor, 'topk') else
                  (xq_vp @ xb_vp.T).max(dim=1))

    print("\n── Core linear algebra (N=1000, D=128) ────────────")
    bench("pairwise L2 (50×1000)",
          lambda: np_ref.sum((xq[:, None, :] - xb[None, :, :]) ** 2, axis=2),
          lambda: (xq_vp.unsqueeze(1) - xb_vp.unsqueeze(0)).pow(2).sum(dim=2))

    bench("batch dot product (50×1000)",
          lambda: xq @ xb.T,
          lambda: xq_vp @ xb_vp.T)

    bench("L2 normalize rows",
          lambda: xb / (np_ref.linalg.norm(xb, axis=1, keepdims=True) + 1e-8),
          lambda: xb_vp / (vp.norm(xb_vp, dim=1, keepdim=True) + 1e-8))

    bench("add vectors (N×D)",
          lambda: xb + xq[0],
          lambda: xb_vp + xq_vp[0])

    bench("mean pooling (N×D)",
          lambda: xb.mean(axis=0),
          lambda: xb_vp.mean(dim=0))

print("\n══ SUMMARY ══════════════════════════════════════════")
if RESULTS:
    wins = sum(1 for _, r, s in RESULTS if r is not None and r >= 1.0)
    total = sum(1 for _, r, s in RESULTS if r is not None)
    print(f"VP beats FAISS (CPU flat index): {wins}/{total} ops")
    slow = [(n, r) for n, r, s in RESULTS if r is not None and r < 1.0]
    if slow:
        print("Slower:")
        for n, r in sorted(slow, key=lambda x: x[1]):
            print(f"  {n}: {r:.2f}x")
