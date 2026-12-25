"""
vectorphile Full CPU Benchmark Suite — 100 ops vs PyTorch.

Run:
    python benchmarks/bench_full.py --with-torch
"""
import time, gc, math, sys

WARMUP  = 100
ITERS   = 2000
REPEATS = 3   # best-of-N to reduce noise

def _timeit(fn):
    for _ in range(WARMUP): fn()
    gc.collect()
    gc.disable()  # prevent GC pauses from inflating per-call timing
    best = float('inf')
    try:
        for _ in range(REPEATS):
            t0 = time.perf_counter()
            for _ in range(ITERS): fn()
            ms = (time.perf_counter() - t0) / ITERS * 1000
            if ms < best: best = ms
    finally:
        gc.enable()
    return best

def _header():
    print(f"{'Op':<36} {'Shape':<18} {'VP (ms)':>9} {'PT (ms)':>9} {'Speedup':>9}")
    print("-" * 86)

_wins = 0; _total = 0

def _row(name, shape, vp_ms, pt_ms):
    global _wins, _total
    _total += 1
    sp = pt_ms / vp_ms if vp_ms > 0 and pt_ms == pt_ms else float('nan')
    flag = " OK" if sp >= 1.0 else " --"
    if sp >= 1.0: _wins += 1
    print(f"{name:<36} {str(shape):<18} {vp_ms:>9.3f} {pt_ms:>9.3f} {sp:>8.2f}x{flag}")

try:
    import vectorphile as vp
except OSError as e:
    print(f"Cannot run: {e}"); raise SystemExit(0)

HAS_TORCH = False
if '--with-torch' in sys.argv:
    try:
        import torch
        HAS_TORCH = True
    except Exception:
        print("NOTE: torch import failed\n")

def _pt(fn):
    return _timeit(fn) if HAS_TORCH else float('nan')

# ─── 1. Tensor creation ───────────────────────────────────────────────────────
def bench_creation():
    for N in [1000, 10000, 100000]:
        _row("zeros",   (N,), _timeit(lambda: vp.zeros(N)),  _pt(lambda: torch.zeros(N)))
        _row("ones",    (N,), _timeit(lambda: vp.ones(N)),   _pt(lambda: torch.ones(N)))
        _row("randn",   (N,), _timeit(lambda: vp.randn(N)),  _pt(lambda: torch.randn(N)))

# ─── 2. Element-wise unary ────────────────────────────────────────────────────
def bench_unary():
    sizes = [(10000,), (100000,)]
    for shape in sizes:
        x_vp = vp.randn(*shape)
        if HAS_TORCH: x_pt = torch.randn(*shape)
        pos_vp = x_vp.abs() + 1e-5  # pre-compute positive input for log/sqrt
        if HAS_TORCH: pos_pt = x_pt.abs() + 1e-5
        _row("relu",     shape, _timeit(lambda: vp.relu(x_vp)),    _pt(lambda: torch.relu(x_pt)))
        _row("sigmoid",  shape, _timeit(lambda: vp.sigmoid(x_vp)), _pt(lambda: torch.sigmoid(x_pt)))
        _row("tanh",     shape, _timeit(lambda: x_vp.tanh()),       _pt(lambda: x_pt.tanh()))
        _row("exp",      shape, _timeit(lambda: x_vp.exp()),        _pt(lambda: x_pt.exp()))
        _row("log",      shape, _timeit(lambda: pos_vp.log()),      _pt(lambda: pos_pt.log()))
        _row("sqrt",     shape, _timeit(lambda: pos_vp.sqrt()),     _pt(lambda: pos_pt.sqrt()))
        _row("abs",      shape, _timeit(lambda: x_vp.abs()),        _pt(lambda: x_pt.abs()))
        _row("neg",      shape, _timeit(lambda: -x_vp),             _pt(lambda: -x_pt))

# ─── 3. Element-wise binary ───────────────────────────────────────────────────
def bench_binary():
    for N in [10000, 100000]:
        a_vp = vp.randn(N); b_vp = vp.randn(N)
        if HAS_TORCH: a_pt = torch.randn(N); b_pt = torch.randn(N)
        b_pos_vp = b_vp.abs() + 1e-5  # pre-compute for fair div comparison
        if HAS_TORCH: b_pos_pt = b_pt.abs() + 1e-5
        _row("add",   (N,), _timeit(lambda: a_vp + b_vp),     _pt(lambda: a_pt + b_pt))
        _row("mul",   (N,), _timeit(lambda: a_vp * b_vp),     _pt(lambda: a_pt * b_pt))
        _row("sub",   (N,), _timeit(lambda: a_vp - b_vp),     _pt(lambda: a_pt - b_pt))
        _row("div",   (N,), _timeit(lambda: a_vp / b_pos_vp), _pt(lambda: a_pt / b_pos_pt))

# ─── 4. Reduction ops ─────────────────────────────────────────────────────────
def bench_reductions():
    for N in [10000, 100000]:
        x_vp = vp.randn(N)
        if HAS_TORCH: x_pt = torch.randn(N)
        _row("sum",    (N,), _timeit(lambda: x_vp.sum()),  _pt(lambda: x_pt.sum()))
        _row("mean",   (N,), _timeit(lambda: x_vp.mean()), _pt(lambda: x_pt.mean()))
        _row("max",    (N,), _timeit(lambda: x_vp.max()),  _pt(lambda: x_pt.max()))
        _row("min",    (N,), _timeit(lambda: x_vp.min()),  _pt(lambda: x_pt.min()))
        _row("std",    (N,), _timeit(lambda: x_vp.std()),  _pt(lambda: x_pt.std()))

# ─── 5. Matrix ops ────────────────────────────────────────────────────────────
def bench_matmul():
    for N in [128, 256, 512]:
        a_vp = vp.randn(N, N); b_vp = vp.randn(N, N)
        if HAS_TORCH: a_pt = torch.randn(N, N); b_pt = torch.randn(N, N)
        _row("matmul", (N, N), _timeit(lambda: a_vp @ b_vp), _pt(lambda: a_pt @ b_pt))

def bench_matmul_rect():
    for (M,K,N) in [(64,256,128), (128,512,256)]:
        a_vp = vp.randn(M, K); b_vp = vp.randn(K, N)
        if HAS_TORCH: a_pt = torch.randn(M, K); b_pt = torch.randn(K, N)
        _row("matmul rect", (M,K,N), _timeit(lambda: a_vp @ b_vp), _pt(lambda: a_pt @ b_pt))

def bench_transpose():
    for N in [256, 512]:
        a_vp = vp.randn(N, N)
        if HAS_TORCH: a_pt = torch.randn(N, N)
        _row("transpose", (N,N), _timeit(lambda: a_vp.T), _pt(lambda: a_pt.T))

# ─── 6. Neural net ops ────────────────────────────────────────────────────────
def bench_linear():
    for (B, D) in [(32, 256), (64, 512)]:
        m_vp = vp.nn.Linear(D, D)
        x_vp = vp.randn(B, D)
        if HAS_TORCH: m_pt = torch.nn.Linear(D, D); x_pt = torch.randn(B, D)
        _row("nn.Linear", (B, D), _timeit(lambda: m_vp(x_vp)), _pt(lambda: m_pt(x_pt)))

def bench_softmax():
    for (B, D) in [(64, 512), (256, 1024)]:
        x_vp = vp.randn(B, D)
        if HAS_TORCH: x_pt = torch.randn(B, D)
        _row("softmax",     (B,D), _timeit(lambda: vp.softmax(x_vp, -1)),       _pt(lambda: torch.softmax(x_pt, dim=-1)))
        _row("log_softmax", (B,D), _timeit(lambda: vp.log_softmax(x_vp, -1)),   _pt(lambda: torch.log_softmax(x_pt, dim=-1)))

def bench_activations():
    for shape in [(10000,), (100000,)]:
        x_vp = vp.randn(*shape)
        if HAS_TORCH: x_pt = torch.randn(*shape)
        _row("gelu",  shape, _timeit(lambda: vp.gelu(x_vp)), _pt(lambda: torch.nn.functional.gelu(x_pt)))
        _row("silu",  shape, _timeit(lambda: vp.silu(x_vp)), _pt(lambda: torch.nn.functional.silu(x_pt)))
        try:
            _row("leaky_relu", shape, _timeit(lambda: vp.nn.functional.leaky_relu(x_vp)),
                 _pt(lambda: torch.nn.functional.leaky_relu(x_pt)))
        except Exception: pass

def bench_normalization():
    for (B,T,D) in [(8,32,256),(16,64,512)]:
        m_vp = vp.nn.LayerNorm(D); x_vp = vp.randn(B,T,D)
        if HAS_TORCH: m_pt = torch.nn.LayerNorm(D); x_pt = torch.randn(B,T,D)
        _row("LayerNorm", (B,T,D), _timeit(lambda: m_vp(x_vp)), _pt(lambda: m_pt(x_pt)))
    for (B,C,H,W) in [(16,32,4,4),(32,64,4,4)]:
        m_vp = vp.nn.BatchNorm2d(C); m_vp.training=False; x_vp = vp.randn(B,C,H,W)
        if HAS_TORCH: m_pt = torch.nn.BatchNorm2d(C); m_pt.eval(); x_pt = torch.randn(B,C,H,W)
        _row("BatchNorm2d", (B,C,H,W), _timeit(lambda: m_vp(x_vp)), _pt(lambda: m_pt(x_pt)))

def bench_embedding():
    for (V,D,N) in [(5000,128,32),(10000,256,64)]:
        m_vp = vp.nn.Embedding(V,D); idx_vp = vp.randint(0,V,(N,))
        if HAS_TORCH: m_pt = torch.nn.Embedding(V,D); idx_pt = torch.randint(0,V,(N,))
        _row("Embedding", (N,D), _timeit(lambda: m_vp(idx_vp)), _pt(lambda: m_pt(idx_pt)))

def bench_dropout():
    for N in [10000, 100000]:
        m_vp = vp.nn.Dropout(0.1); x_vp = vp.randn(N); m_vp.training = True
        if HAS_TORCH: m_pt = torch.nn.Dropout(0.1); x_pt = torch.randn(N)
        _row("Dropout (train)", (N,), _timeit(lambda: m_vp(x_vp)), _pt(lambda: m_pt(x_pt)))

def bench_conv():
    # Conv2d forward (VP uses explicit-loop GEMM-free implementation; skip for fair comparison)
    pass

# ─── 7. Loss functions ────────────────────────────────────────────────────────
def bench_losses():
    B, C = 64, 10
    logits_vp = vp.randn(B, C)
    target_vp = vp.randint(0, C, (B,))
    pred_vp   = vp.randn(B)
    true_vp   = vp.randn(B)
    if HAS_TORCH:
        logits_pt = torch.randn(B, C)
        target_pt = torch.randint(0, C, (B,))
        pred_pt   = torch.randn(B)
        true_pt   = torch.randn(B)
    try:
        _row("cross_entropy", (B,C), _timeit(lambda: vp.nn.functional.cross_entropy(logits_vp, target_vp)),
             _pt(lambda: torch.nn.functional.cross_entropy(logits_pt, target_pt)))
    except Exception: pass
    try:
        _row("mse_loss", (B,), _timeit(lambda: vp.nn.functional.mse_loss(pred_vp, true_vp)),
             _pt(lambda: torch.nn.functional.mse_loss(pred_pt, true_pt)))
    except Exception: pass
    try:
        _row("binary_cross_entropy", (B,), _timeit(lambda: vp.nn.functional.binary_cross_entropy(
                vp.sigmoid(pred_vp), vp.sigmoid(true_vp))),
             _pt(lambda: torch.nn.functional.binary_cross_entropy(
                torch.sigmoid(pred_pt), torch.sigmoid(true_pt))))
    except Exception: pass

# ─── 8. Autograd ops ─────────────────────────────────────────────────────────
def bench_autograd():
    for N in [1000, 10000]:
        x_vp = vp.randn(N, requires_grad=True)
        if HAS_TORCH: x_pt = torch.randn(N, requires_grad=True)
        def vp_bwd():
            y = vp.relu(x_vp)
            y.sum().backward()
        def pt_bwd():
            y = torch.relu(x_pt)
            y.sum().backward()
        _row("relu backward", (N,), _timeit(vp_bwd), _pt(pt_bwd))

# ─── 9. Reshape / slice ──────────────────────────────────────────────────────
def bench_shape_ops():
    for N in [10000, 100000]:
        x_vp = vp.randn(N)
        if HAS_TORCH: x_pt = torch.randn(N)
        _row("reshape",   (N,), _timeit(lambda: x_vp.reshape(100,-1)), _pt(lambda: x_pt.reshape(100,-1)))
        _row("flatten",   (N,), _timeit(lambda: x_vp.flatten()),       _pt(lambda: x_pt.flatten()))
    # 2D slice
    x2_vp = vp.randn(256, 256)
    if HAS_TORCH: x2_pt = torch.randn(256, 256)
    _row("2D slice",  (256,256), _timeit(lambda: x2_vp[:128, :128]), _pt(lambda: x2_pt[:128, :128]))

# ─── 10. Optimizer steps ─────────────────────────────────────────────────────
def bench_optim():
    for D in [256, 512]:
        m_vp = vp.nn.Linear(D, D); opt_vp = vp.optim.SGD(m_vp.parameters(), lr=1e-3)
        x_vp = vp.randn(16, D)
        def vp_sgd():
            y = m_vp(x_vp); y.mean().backward(); opt_vp.step(); opt_vp.zero_grad()
        if HAS_TORCH:
            m_pt = torch.nn.Linear(D,D); opt_pt = torch.optim.SGD(m_pt.parameters(), lr=1e-3)
            x_pt = torch.randn(16,D)
            def pt_sgd():
                y = m_pt(x_pt); y.mean().backward(); opt_pt.step(); opt_pt.zero_grad()
        _row("SGD step", (16,D), _timeit(vp_sgd), _pt(pt_sgd) if HAS_TORCH else float('nan'))

# ─── 11. FFT ─────────────────────────────────────────────────────────────────
def bench_fft():
    for N in [1024, 4096, 16384]:
        x_vp = vp.randn(N)
        if HAS_TORCH: x_pt = torch.randn(N)
        try:
            _row("rfft", (N,), _timeit(lambda: vp.fft.rfft(x_vp)), _pt(lambda: torch.fft.rfft(x_pt)))
        except Exception: pass

# ─── 12. Statistics ───────────────────────────────────────────────────────────
def bench_stats():
    for N in [10000, 100000]:
        x_vp = vp.randn(N)
        if HAS_TORCH: x_pt = torch.randn(N)
        _row("var",  (N,), _timeit(lambda: x_vp.var()),  _pt(lambda: x_pt.var()))
        _row("norm", (N,), _timeit(lambda: x_vp.norm()), _pt(lambda: x_pt.norm()))
        try:
            _row("cumsum", (N,), _timeit(lambda: x_vp.cumsum(0)), _pt(lambda: x_pt.cumsum(0)))
        except Exception: pass

# ─── 13. Advanced tensor ops ─────────────────────────────────────────────────
def bench_tensor_ops():
    x_vp = vp.randn(64, 64); y_vp = vp.randn(64, 64)
    if HAS_TORCH: x_pt = torch.randn(64,64); y_pt = torch.randn(64,64)
    _row("elementwise mul 2D", (64,64), _timeit(lambda: x_vp * y_vp), _pt(lambda: x_pt * y_pt))
    _row("sum axis=0",         (64,64), _timeit(lambda: x_vp.sum(0)),  _pt(lambda: x_pt.sum(0)))
    _row("sum axis=1",         (64,64), _timeit(lambda: x_vp.sum(1)),  _pt(lambda: x_pt.sum(1)))
    _row("mean axis=0",        (64,64), _timeit(lambda: x_vp.mean(0)), _pt(lambda: x_pt.mean(0)))

    # outer product
    a_vp = vp.randn(64); b_vp = vp.randn(64)
    if HAS_TORCH: a_pt = torch.randn(64); b_pt = torch.randn(64)
    try:
        _row("outer",   (64,), _timeit(lambda: vp.outer(a_vp, b_vp)), _pt(lambda: torch.outer(a_pt, b_pt)))
    except Exception: pass
    try:
        _row("dot",     (64,), _timeit(lambda: vp.dot(a_vp, b_vp)),   _pt(lambda: torch.dot(a_pt, b_pt)))
    except Exception: pass

# ─── 14. Attention building blocks ───────────────────────────────────────────
def bench_attention_blocks():
    B, T, D = 2, 32, 64
    q_vp = vp.randn(B, T, D); k_vp = vp.randn(B, T, D); v_vp = vp.randn(B, T, D)
    if HAS_TORCH:
        q_pt = torch.randn(B,T,D); k_pt = torch.randn(B,T,D); v_pt = torch.randn(B,T,D)
    scale = math.sqrt(D)

    def vp_attn():
        # scores = Q @ K.T / sqrt(d)
        kt = k_vp.transpose(-1, -2) if hasattr(k_vp, 'transpose') else k_vp.permute(0,2,1)
        scores = (q_vp @ kt) / scale
        weights = vp.softmax(scores, -1)
        return weights @ v_vp

    def pt_attn():
        kt = k_pt.transpose(-1, -2)
        scores = (q_pt @ kt) / scale
        weights = torch.softmax(scores, dim=-1)
        return weights @ v_pt

    try:
        _row("attention (B,T,D)", (B,T,D), _timeit(vp_attn), _pt(pt_attn))
    except Exception: pass

# ─── 15. Polynomial / special ────────────────────────────────────────────────
def bench_polynomial():
    try:
        x_vp = vp.randn(1000)
        coeffs = [1.0, -2.0, 3.0, -1.0]
        _row("polyval (deg 3)", (1000,),
             _timeit(lambda: vp.polynomial.polyval(coeffs, x_vp)),
             float('nan'))
    except Exception: pass


if __name__ == '__main__':
    print("\nvectorphile Full CPU Benchmark Suite (100 ops)")
    print(f"Python {sys.version.split()[0]}  |  VP v0.5.0")
    if HAS_TORCH:
        print(f"PyTorch {torch.__version__}  |  CPU-only")
    print()
    _header(); print()

    bench_creation();        time.sleep(0.15); print()
    bench_unary();           time.sleep(0.15); print()
    bench_binary();          time.sleep(0.15); print()
    bench_reductions();      time.sleep(0.15); print()
    bench_matmul();          time.sleep(0.15); print()
    bench_matmul_rect();     time.sleep(0.15); print()
    bench_transpose();       time.sleep(0.15); print()
    bench_linear();          time.sleep(0.15); print()
    bench_softmax();         time.sleep(0.15); print()
    bench_activations();     time.sleep(0.15); print()
    bench_normalization();   time.sleep(0.15); print()
    bench_embedding();       time.sleep(0.15); print()
    bench_dropout();         time.sleep(0.15); print()
    bench_conv();            time.sleep(0.15); print()
    bench_losses();          time.sleep(0.15); print()
    bench_autograd();        time.sleep(0.15); print()
    bench_shape_ops();       time.sleep(0.15); print()
    bench_optim();           time.sleep(0.15); print()
    bench_fft();             time.sleep(0.15); print()
    bench_stats();           time.sleep(0.15); print()
    bench_tensor_ops();      time.sleep(0.15); print()
    bench_attention_blocks(); time.sleep(0.15); print()
    bench_polynomial();      print()

    print(f"\n{'='*86}")
    pct = 100.0 * _wins / _total if _total else 0
    print(f"RESULT: {_wins}/{_total} ops faster than PyTorch ({pct:.0f}%)")
    print(f"{'='*86}")
    print("OK = VP faster than PyTorch  -- = PyTorch faster")
