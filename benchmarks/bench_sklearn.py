"""
vectorphile vs scikit-learn comprehensive benchmark suite.

Run:
    python benchmarks/bench_sklearn.py

Requires: pip install scikit-learn
"""
import time, gc, sys
import numpy as np

WARMUP  = 5
ITERS   = 20
REPEATS = 3

def _timeit(fn, iters=ITERS):
    for _ in range(WARMUP): fn()
    gc.collect()
    gc.disable()
    best = float('inf')
    try:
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
    print(f"{name:<44} {str(shape):<18} {vp_ms:>9.3f} {cmp_ms:>9.3f} {sp:>8.2f}x{flag}")

def _header(cmp_label):
    label = cmp_label + " (ms)"
    print(f"\n{'Op':<44} {'Shape':<18} {'VP (ms)':>9} {label:>12} {'Speedup':>9}")
    print("-" * 96)

try:
    import vectorphile as vp
    import vectorphile.nn as nn
    import vectorphile.nn.functional as F
    from vectorphile.core.tensor import Tensor
except OSError as e:
    print(f"Cannot load vectorphile: {e}"); raise SystemExit(1)

try:
    import sklearn
    from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler, normalize
    from sklearn.metrics import accuracy_score
    print(f"scikit-learn version: {sklearn.__version__}")
except ImportError:
    print("scikit-learn not installed — run: pip install scikit-learn")
    raise SystemExit(0)

print(f"\nvectorphile vs scikit-learn Benchmark")
print(f"{'='*96}")

# ──────────────────────────────────────────────────────────────────────────────
# SECTION 1: Preprocessing
# ──────────────────────────────────────────────────────────────────────────────
_header("sklearn")
print("[Preprocessing]")
for n, d in ((1000, 128), (10000, 64)):
    X_np = np.random.randn(n, d).astype(np.float32)
    X_vp = vp.tensor(X_np)
    scaler = StandardScaler()
    scaler.fit(X_np)
    X_scaled_np = scaler.transform(X_np)

    _row("standardize (zscore)", (n, d),
         _timeit(lambda X=X_vp: (X - X.mean(dim=0)) / (X.std(dim=0) + 1e-8)),
         _timeit(lambda X=X_np, s=scaler: s.transform(X)), "sklearn")
    _row("l2-normalize", (n, d),
         _timeit(lambda X=X_vp: X / (vp.norm(X, dim=1, keepdim=True) + 1e-8)),
         _timeit(lambda X=X_np: normalize(X, norm='l2')), "sklearn")

# ──────────────────────────────────────────────────────────────────────────────
# SECTION 2: Linear regression (inference only — VP forward pass)
# ──────────────────────────────────────────────────────────────────────────────
_header("sklearn")
print("[Linear Regression / Inference]")
for n, d in ((1000, 128), (5000, 256)):
    X_np = np.random.randn(n, d).astype(np.float32)
    y_np = np.random.randn(n).astype(np.float32)
    X_vp = vp.tensor(X_np)

    # Fit sklearn
    lr = LinearRegression().fit(X_np, y_np)
    W_vp = vp.tensor(lr.coef_.astype(np.float32).reshape(1, -1))
    b_vp = vp.tensor(np.array([lr.intercept_], dtype=np.float32))

    _row("linear forward (x@w+b)", (n, d),
         _timeit(lambda X=X_vp, W=W_vp, b=b_vp: (X @ W.T + b).reshape(-1)),
         _timeit(lambda X=X_np, m=lr: m.predict(X)), "sklearn")

# ──────────────────────────────────────────────────────────────────────────────
# SECTION 3: Distance computations
# ──────────────────────────────────────────────────────────────────────────────
_header("sklearn")
print("[Distance Computations]")
try:
    from sklearn.metrics.pairwise import euclidean_distances, cosine_similarity
    for n, d in ((500, 64), (1000, 128)):
        X_np = np.random.randn(n, d).astype(np.float32)
        X_vp = vp.tensor(X_np)
        _row("pairwise L2 dist", (n, d),
             _timeit(lambda X=X_vp: vp.cdist(X, X)),
             _timeit(lambda X=X_np: euclidean_distances(X)), "sklearn")
        _row("cosine similarity", (n, d),
             _timeit(lambda X=X_vp: (X @ X.T) / (vp.norm(X, dim=1, keepdim=True) @ vp.norm(X, dim=1, keepdim=True).T + 1e-8)),
             _timeit(lambda X=X_np: cosine_similarity(X)), "sklearn")
except Exception as e:
    print(f"  skipped distance ops: {e}")

# ──────────────────────────────────────────────────────────────────────────────
# SECTION 4: Activation + softmax (VP neural network ops vs sklearn utils)
# ──────────────────────────────────────────────────────────────────────────────
_header("sklearn")
print("[Activation Functions vs sklearn utils]")
try:
    from sklearn.utils.extmath import softmax as sk_softmax
    for n in (1000, 10000):
        logits_np = np.random.randn(n, 10).astype(np.float32)
        logits_vp = vp.tensor(logits_np)
        _row("softmax (n×10 logits)", (n, 10),
             _timeit(lambda L=logits_vp: F.softmax(L, dim=-1)),
             _timeit(lambda L=logits_np: sk_softmax(L.astype(np.float64))), "sklearn")
except Exception as e:
    print(f"  skipped softmax vs sklearn: {e}")

# ──────────────────────────────────────────────────────────────────────────────
# SECTION 5: One-layer MLP forward pass
# ──────────────────────────────────────────────────────────────────────────────
_header("sklearn")
print("[MLP Forward Pass]")
for n, d, h in ((1000, 128, 256), (5000, 256, 512)):
    X_np = np.random.randn(n, d).astype(np.float32)
    X_vp = vp.tensor(X_np)
    W1_np = np.random.randn(h, d).astype(np.float32) * 0.01
    b1_np = np.zeros(h, dtype=np.float32)
    W2_np = np.random.randn(10, h).astype(np.float32) * 0.01
    b2_np = np.zeros(10, dtype=np.float32)
    W1_vp = vp.tensor(W1_np); b1_vp = vp.tensor(b1_np)
    W2_vp = vp.tensor(W2_np); b2_vp = vp.tensor(b2_np)

    # VP forward
    def vp_mlp():
        h1 = F.relu(X_vp @ W1_vp.T + b1_vp)
        return h1 @ W2_vp.T + b2_vp

    # sklearn MLPClassifier inference simulation with numpy
    def sk_mlp():
        h1 = np.maximum(0, X_np @ W1_np.T + b1_np)
        return h1 @ W2_np.T + b2_np

    _row("MLP 2-layer forward", (n, d),
         _timeit(vp_mlp),
         _timeit(sk_mlp), "sklearn")

# ──────────────────────────────────────────────────────────────────────────────
# SECTION 6: Matrix ops shared with sklearn internals
# ──────────────────────────────────────────────────────────────────────────────
_header("sklearn")
print("[Matrix Ops (sklearn internal patterns)]")
try:
    from sklearn.utils.extmath import safe_sparse_dot
    for n, d in ((500, 256), (1000, 512)):
        A_np = np.random.randn(n, d).astype(np.float32)
        B_np = np.random.randn(d, n).astype(np.float32)
        A_vp = vp.tensor(A_np); B_vp = vp.tensor(B_np)
        _row("matmul (A@B)", (n, d),
             _timeit(lambda A=A_vp, B=B_vp: vp.matmul(A, B)),
             _timeit(lambda A=A_np, B=B_np: safe_sparse_dot(A, B)), "sklearn")
except Exception as e:
    print(f"  skipped sklearn matmul: {e}")

# ──────────────────────────────────────────────────────────────────────────────
# Summary
# ──────────────────────────────────────────────────────────────────────────────
print("\n" + "="*96)
print("SUMMARY:")
for label, (wins, total) in _wins.items():
    print(f"  VP vs {label}: {wins}/{total} = {wins/total*100:.0f}% win rate")
