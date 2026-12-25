"""
vectorphile vs NumPy/SciPy/Numba comprehensive benchmark suite.

Run:
    python benchmarks/bench_numpy.py
    python benchmarks/bench_numpy.py --with-scipy
    python benchmarks/bench_numpy.py --with-numba
    python benchmarks/bench_numpy.py --all
"""
import time, gc, math, sys

WARMUP  = 50
ITERS   = 1000
REPEATS = 3

def _timeit(fn):
    for _ in range(WARMUP): fn()
    gc.collect()
    gc.disable()
    best = float('inf')
    try:
        # Adaptive: run once to estimate, then scale iters for sub-microsecond ops
        t0 = time.perf_counter()
        for _ in range(10): fn()
        probe_ms = (time.perf_counter() - t0) / 10 * 1000
        iters = max(ITERS, min(50000, int(0.5 / max(probe_ms, 1e-6))))  # target ~0.5s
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
except OSError as e:
    print(f"Cannot load vectorphile: {e}"); raise SystemExit(1)

import vectorphile.nn.functional as F
import numpy as np

try:
    from vectorphile._core import _vp_core as _c_ext
except Exception:
    _c_ext = None

WITH_SCIPY = '--with-scipy' in sys.argv or '--all' in sys.argv
WITH_NUMBA = '--with-numba' in sys.argv or '--all' in sys.argv

sp_mod = False
if WITH_SCIPY:
    try:
        import scipy.fft as sp_fft
        import scipy.linalg as sp_linalg
        import scipy.special as sp_special
        sp_mod = True
    except ImportError:
        print("scipy not available"); WITH_SCIPY = False

nb_jit = None
if WITH_NUMBA:
    try:
        from numba import njit, prange
        import numba as nb
        nb_jit = njit
    except ImportError:
        print("numba not available"); WITH_NUMBA = False

print("=" * 92)
print(f"vectorphile vs NumPy{'  +SciPy' if WITH_SCIPY else ''}{'  +Numba' if WITH_NUMBA else ''} Comprehensive CPU Benchmark")
print(f"Python {sys.version.split()[0]}  |  VP v0.5.0  |  NumPy {np.__version__}")
if WITH_SCIPY:
    import scipy; print(f"SciPy {scipy.__version__}")
if WITH_NUMBA:
    import numba; print(f"Numba {numba.__version__}")
print("=" * 92)

# ──────────────────────────────────────────────────────────────────────────────
# SECTION 1: Array creation
# ──────────────────────────────────────────────────────────────────────────────
_header("NumPy")
print("[Array Creation]")
for n in (1000, 10000, 100000):
    _row("zeros", (n,),
         _timeit(lambda n=n: vp.zeros((n,))),
         _timeit(lambda n=n: np.zeros(n, dtype=np.float32)), "NumPy")
    _row("ones", (n,),
         _timeit(lambda n=n: vp.ones((n,))),
         _timeit(lambda n=n: np.ones(n, dtype=np.float32)), "NumPy")
    _row("randn", (n,),
         _timeit(lambda n=n: vp.randn((n,))),
         _timeit(lambda n=n: np.random.randn(n).astype(np.float32)), "NumPy")
    _row("rand", (n,),
         _timeit(lambda n=n: vp.rand((n,))),
         _timeit(lambda n=n: np.random.rand(n).astype(np.float32)), "NumPy")
    _row("arange", (n,),
         _timeit(lambda n=n: vp.arange(n, dtype='float32')),
         _timeit(lambda n=n: np.arange(n, dtype=np.float32)), "NumPy")
    _row("linspace", (n,),
         _timeit(lambda n=n: vp.linspace(0, 1, n)),
         _timeit(lambda n=n: np.linspace(0, 1, n, dtype=np.float32)), "NumPy")
    _row("eye", (n,),
         _timeit(lambda n=n: vp.eye(min(n, 512))),
         _timeit(lambda n=n: np.eye(min(n, 512), dtype=np.float32)), "NumPy")

# ──────────────────────────────────────────────────────────────────────────────
# SECTION 2: Element-wise math
# ──────────────────────────────────────────────────────────────────────────────
print("\n[Element-wise Math]")
for n in (10000, 100000):
    a_vp  = vp.randn((n,));  a_np  = np.random.randn(n).astype(np.float32)
    b_vp  = vp.randn((n,));  b_np  = np.random.randn(n).astype(np.float32)
    pos_vp = vp.abs(a_vp) + vp.ones((n,))
    pos_np = np.abs(a_np) + 1.0

    for op, vp_fn, np_fn in [
        ("exp",    lambda: vp.exp(pos_vp),     lambda: np.exp(pos_np)),
        ("log",    lambda: vp.log(pos_vp),     lambda: np.log(pos_np)),
        ("log2",   lambda: vp.log2(pos_vp),    lambda: np.log2(pos_np)),
        ("log10",  lambda: vp.log10(pos_vp),   lambda: np.log10(pos_np)),
        ("sqrt",   lambda: vp.sqrt(pos_vp),    lambda: np.sqrt(pos_np)),
        ("tanh",   lambda: vp.tanh(a_vp),      lambda: np.tanh(a_np)),
        ("sin",    lambda: vp.sin(a_vp),       lambda: np.sin(a_np)),
        ("cos",    lambda: vp.cos(a_vp),       lambda: np.cos(a_np)),
        ("abs",    lambda: vp.abs(a_vp),       lambda: np.abs(a_np)),
        ("neg",    lambda: -a_vp,               lambda: -a_np),
        ("add",    lambda: a_vp + b_vp,        lambda: a_np + b_np),
        ("sub",    lambda: a_vp - b_vp,        lambda: a_np - b_np),
        ("mul",    lambda: a_vp * b_vp,        lambda: a_np * b_np),
        ("div",    lambda: a_vp / b_vp,        lambda: a_np / b_np),
        ("floor",  lambda: vp.floor(a_vp),     lambda: np.floor(a_np)),
        ("ceil",   lambda: vp.ceil(a_vp),      lambda: np.ceil(a_np)),
        ("round",  lambda: vp.round(a_vp),     lambda: np.round(a_np)),
        ("clamp",   lambda: vp.clamp(a_vp, -1.0, 1.0), lambda: np.clip(a_np, -1.0, 1.0)),
        ("sign",    lambda: vp.sign(a_vp),      lambda: np.sign(a_np)),
        ("maximum", lambda a=a_vp, b=vp.randn((n,)): vp.maximum(a, b),
                    lambda a=a_np, b=np.random.randn(n).astype(np.float32): np.maximum(a, b)),
        ("minimum", lambda a=a_vp, b=vp.randn((n,)): vp.minimum(a, b),
                    lambda a=a_np, b=np.random.randn(n).astype(np.float32): np.minimum(a, b)),
    ]:
        _row(op, (n,), _timeit(vp_fn), _timeit(np_fn), "NumPy")

# ──────────────────────────────────────────────────────────────────────────────
# SECTION 3: Reductions
# ──────────────────────────────────────────────────────────────────────────────
print("\n[Reductions]")
for n in (10000, 100000):
    a_vp = vp.randn((n,)); a_np = np.random.randn(n).astype(np.float32)
    for op, vp_fn, np_fn in [
        ("sum",    lambda: vp.sum(a_vp),    lambda: np.sum(a_np)),
        ("mean",   lambda: vp.mean(a_vp),   lambda: np.mean(a_np)),
        ("max",    lambda: vp.max(a_vp),    lambda: np.max(a_np)),
        ("min",    lambda: vp.min(a_vp),    lambda: np.min(a_np)),
        ("std",    lambda: vp.std(a_vp),    lambda: np.std(a_np)),
        ("var",    lambda: vp.var(a_vp),    lambda: np.var(a_np)),
        ("norm",   lambda: vp.norm(a_vp),   lambda: np.linalg.norm(a_np)),
        ("prod",   lambda: vp.prod(a_vp),   lambda: np.prod(a_np)),
        ("argmax", lambda: vp.argmax(a_vp), lambda: np.argmax(a_np)),
        ("argmin", lambda: vp.argmin(a_vp), lambda: np.argmin(a_np)),
    ]:
        _row(op, (n,), _timeit(vp_fn), _timeit(np_fn), "NumPy")

# ──────────────────────────────────────────────────────────────────────────────
# SECTION 4: Matrix operations
# ──────────────────────────────────────────────────────────────────────────────
print("\n[Matrix Operations]")
for sz in ((128, 128), (256, 256), (512, 512)):
    m, n2 = sz
    A_vp = vp.randn((m, n2)); B_vp = vp.randn((m, n2))
    A_np = np.random.randn(m, n2).astype(np.float32); B_np = np.random.randn(m, n2).astype(np.float32)
    _row("matmul", sz,
         _timeit(lambda A=A_vp, B=B_vp: vp.matmul(A, B)),
         _timeit(lambda A=A_np, B=B_np: np.dot(A, B)), "NumPy")

for sz in ((64, 256, 128), (128, 512, 256)):
    m, k, n2 = sz
    A_vp = vp.randn((m, k)); B_vp = vp.randn((k, n2))
    A_np = np.random.randn(m, k).astype(np.float32); B_np = np.random.randn(k, n2).astype(np.float32)
    _row("matmul rect", sz,
         _timeit(lambda A=A_vp, B=B_vp: vp.matmul(A, B)),
         _timeit(lambda A=A_np, B=B_np: np.dot(A, B)), "NumPy")

for sz in ((256, 256), (512, 512)):
    m, n2 = sz
    A_vp = vp.randn((m, n2)); A_np = np.random.randn(m, n2).astype(np.float32)
    _row("transpose", sz,
         _timeit(lambda A=A_vp: A.T),
         _timeit(lambda A=A_np: A.T), "NumPy")

for n2 in (64, 128):
    a_vp = vp.randn((n2,)); b_vp = vp.randn((n2,))
    a_np = np.random.randn(n2).astype(np.float32); b_np = np.random.randn(n2).astype(np.float32)
    _row("dot",   (n2,), _timeit(lambda a=a_vp, b=b_vp: vp.dot(a, b)), _timeit(lambda a=a_np, b=b_np: np.dot(a, b)), "NumPy")
    _row("outer", (n2,), _timeit(lambda a=a_vp, b=b_vp: vp.outer(a, b)), _timeit(lambda a=a_np, b=b_np: np.outer(a, b)), "NumPy")
    _row("vdot",  (n2,), _timeit(lambda a=a_vp, b=b_vp: vp.vdot(a, b)), _timeit(lambda a=a_np, b=b_np: np.vdot(a, b)), "NumPy")

# ──────────────────────────────────────────────────────────────────────────────
# SECTION 5: Neural network activations
# ──────────────────────────────────────────────────────────────────────────────
print("\n[Neural Network Activations]")
def _np_sigmoid(x): return 1.0 / (1.0 + np.exp(-x.astype(np.float64))).astype(np.float32)
def _np_gelu(x):
    return (x * 0.5 * (1.0 + np.tanh(math.sqrt(2.0/math.pi) * (x + 0.044715 * x**3)))).astype(np.float32)
def _np_silu(x): return (x / (1.0 + np.exp(-x))).astype(np.float32)
def _np_leaky_relu(x): return np.where(x > 0, x, 0.01 * x)
def _np_hardsigmoid(x): return np.clip(x / 6.0 + 0.5, 0.0, 1.0).astype(np.float32)
def _np_hardswish(x): return (x * np.clip(x / 6.0 + 0.5, 0.0, 1.0)).astype(np.float32)
def _np_softplus(x): return np.log1p(np.exp(x.astype(np.float64))).astype(np.float32)
def _np_mish(x): return (x * np.tanh(np.log1p(np.exp(x.astype(np.float64))))).astype(np.float32)
def _np_softmax_1d(x):
    e = np.exp(x - np.max(x)); return (e / e.sum()).astype(np.float32)

for n in (10000, 100000):
    a_vp = vp.randn((n,)); a_np = np.random.randn(n).astype(np.float32)
    for op, vp_fn, np_fn in [
        ("relu",        lambda: F.relu(a_vp),        lambda: np.maximum(a_np, 0)),
        ("sigmoid",     lambda: F.sigmoid(a_vp),     lambda: _np_sigmoid(a_np)),
        ("tanh",        lambda: vp.tanh(a_vp),        lambda: np.tanh(a_np)),
        ("gelu",        lambda: F.gelu(a_vp),         lambda: _np_gelu(a_np)),
        ("silu",        lambda: F.silu(a_vp),         lambda: _np_silu(a_np)),
        ("leaky_relu",    lambda: F.leaky_relu(a_vp),    lambda: _np_leaky_relu(a_np)),
        ("hardsigmoid",   lambda: F.hardsigmoid(a_vp),  lambda: _np_hardsigmoid(a_np)),
        ("hardswish",     lambda: F.hardswish(a_vp),    lambda: _np_hardswish(a_np)),
        ("softplus",      lambda: F.softplus(a_vp),     lambda: _np_softplus(a_np)),
        ("mish",          lambda: F.mish(a_vp),         lambda: _np_mish(a_np)),
        ("softmax 1d",    lambda: F.softmax(a_vp),      lambda: _np_softmax_1d(a_np)),
    ]:
        _row(op, (n,), _timeit(vp_fn), _timeit(np_fn), "NumPy")

for sz in ((64, 512), (256, 1024)):
    m, k = sz
    A_vp = vp.randn((m, k)); A_np = np.random.randn(m, k).astype(np.float32)
    def _np_sm2d(x):
        e = np.exp(x - x.max(axis=1, keepdims=True)); return (e / e.sum(axis=1, keepdims=True)).astype(np.float32)
    _row("softmax 2d",    sz, _timeit(lambda A=A_vp: F.softmax(A)),       _timeit(lambda A=A_np: _np_sm2d(A)), "NumPy")
    _row("log_softmax 2d",sz, _timeit(lambda A=A_vp: F.log_softmax(A)),   _timeit(lambda A=A_np: (lambda s: np.log(s+1e-10))(_np_sm2d(A))), "NumPy")

# ──────────────────────────────────────────────────────────────────────────────
# SECTION 6: FFT
# ──────────────────────────────────────────────────────────────────────────────
print("\n[FFT]")
for n in (1024, 4096, 16384, 65536):
    a_vp = vp.randn((n,)); a_np = np.random.randn(n).astype(np.float32)
    _row("rfft", (n,),
         _timeit(lambda a=a_vp: vp.fft.rfft(a)),
         _timeit(lambda a=a_np: np.fft.rfft(a)), "NumPy")
    _row("fft",  (n,),
         _timeit(lambda a=a_vp: vp.fft.fft(a)),
         _timeit(lambda a=a_np: np.fft.fft(a)), "NumPy")

# ──────────────────────────────────────────────────────────────────────────────
# SECTION 7: Sorting / searching
# ──────────────────────────────────────────────────────────────────────────────
print("\n[Searching / Non-zero]")
for n in (10000, 100000):
    a_vp = vp.randn((n,)); a_np = np.random.randn(n).astype(np.float32)
    _row("argmax", (n,), _timeit(lambda a=a_vp: vp.argmax(a)), _timeit(lambda a=a_np: np.argmax(a_np)), "NumPy")
    _row("argmin", (n,), _timeit(lambda a=a_vp: vp.argmin(a)), _timeit(lambda a=a_np: np.argmin(a_np)), "NumPy")

# ──────────────────────────────────────────────────────────────────────────────
# SECTION 8: Reshape / slice / cat / stack
# ──────────────────────────────────────────────────────────────────────────────
print("\n[Memory / Layout]")
for n in (10000, 100000):
    a_vp = vp.randn((n,)); a_np = np.random.randn(n).astype(np.float32)
    b_vp = vp.randn((n,)); b_np = np.random.randn(n).astype(np.float32)
    _row("reshape",     (n,), _timeit(lambda a=a_vp: a.reshape((n//10, 10))), _timeit(lambda a=a_np: a.reshape((n//10, 10))), "NumPy")
    _row("flatten",     (n,), _timeit(lambda a=a_vp: a.reshape((n,))),        _timeit(lambda a=a_np: a.reshape((n,))),        "NumPy")
    _row("cat x2",      (n,), _timeit(lambda a=a_vp, b=b_vp: vp.cat([a, b])), _timeit(lambda a=a_np, b=b_np: np.concatenate([a, b])), "NumPy")

for sz in (256, 512):
    A_vp = vp.randn((sz, sz)); A_np = np.random.randn(sz, sz).astype(np.float32)
    _row("2d slice", (sz, sz), _timeit(lambda A=A_vp: A[::2, ::2]), _timeit(lambda A=A_np: A[::2, ::2]), "NumPy")

for n in (1000, 10000):
    arrs_vp = [vp.randn((n,)) for _ in range(8)]
    arrs_np = [np.random.randn(n).astype(np.float32) for _ in range(8)]
    _row("stack x8",    (n,), _timeit(lambda a=arrs_vp: vp.stack(a)), _timeit(lambda a=arrs_np: np.stack(a)), "NumPy")

# ──────────────────────────────────────────────────────────────────────────────
# SECTION 9: Linear algebra
# ──────────────────────────────────────────────────────────────────────────────
print("\n[Linear Algebra]")
for sz in (64, 128, 256):
    A_vp = vp.randn((sz, sz)); A_np = np.random.randn(sz, sz).astype(np.float64)
    _row("norm (matrix)", (sz, sz),
         _timeit(lambda A=A_vp: vp.norm(A)),
         _timeit(lambda A=A_np: np.linalg.norm(A)), "NumPy")

for n in (1000, 10000, 100000):
    a_vp = vp.randn((n,)); b_vp = vp.randn((n,))
    a_np = np.random.randn(n).astype(np.float32); b_np = np.random.randn(n).astype(np.float32)
    _row("vdot", (n,), _timeit(lambda a=a_vp, b=b_vp: vp.vdot(a, b)), _timeit(lambda a=a_np, b=b_np: np.vdot(a, b)), "NumPy")

# ──────────────────────────────────────────────────────────────────────────────
# SECTION 10: 2D aggregations
# ──────────────────────────────────────────────────────────────────────────────
print("\n[2D Aggregations]")
for sz in ((64, 64), (256, 256)):
    A_vp = vp.randn(sz); A_np = np.random.randn(*sz).astype(np.float32)
    for axis in (0, 1):
        _row(f"sum axis={axis}",  sz, _timeit(lambda A=A_vp, ax=axis: vp.sum(A, axis=ax)),  _timeit(lambda A=A_np, ax=axis: np.sum(A, axis=ax)),  "NumPy")
        _row(f"mean axis={axis}", sz, _timeit(lambda A=A_vp, ax=axis: vp.mean(A, axis=ax)), _timeit(lambda A=A_np, ax=axis: np.mean(A, axis=ax)), "NumPy")

# ──────────────────────────────────────────────────────────────────────────────
# SECTION 11: Tensor-specific ops
# ──────────────────────────────────────────────────────────────────────────────
print("\n[Tensor Ops]")
for sz in ((32, 64, 64), (8, 128, 128)):
    A_vp = vp.randn(sz); A_np = np.random.randn(*sz).astype(np.float32)
    B_vp = vp.randn(sz); B_np = np.random.randn(*sz).astype(np.float32)
    _row("bmm",    sz, _timeit(lambda A=A_vp, B=B_vp: vp.bmm(A, B)), _timeit(lambda A=A_np, B=B_np: np.einsum('bij,bjk->bik', A, B)), "NumPy")
    _row("sum 3d", sz, _timeit(lambda A=A_vp: vp.sum(A)), _timeit(lambda A=A_np: np.sum(A)), "NumPy")

# ──────────────────────────────────────────────────────────────────────────────
# SECTION 12: Fused operations (VP-exclusive: single-pass vs NumPy two-pass)
# ──────────────────────────────────────────────────────────────────────────────
if hasattr(vp, 'fmadd'):
    print("\n[Fused Operations]")
    for n in (10000, 100000):
        a_vp = vp.randn((n,)); b_vp = vp.randn((n,)); c_vp = vp.randn((n,))
        a_np = np.random.randn(n).astype(np.float32)
        b_np = np.random.randn(n).astype(np.float32)
        c_np = np.random.randn(n).astype(np.float32)
        _row("fmadd (a*b+c)", (n,),
             _timeit(lambda a=a_vp, b=b_vp, c=c_vp: vp.fmadd(a, b, c)),
             _timeit(lambda a=a_np, b=b_np, c=c_np: a*b + c), "NumPy")
        _row("fmasub (a*b-c)", (n,),
             _timeit(lambda a=a_vp, b=b_vp, c=c_vp: vp.fmasub(a, b, c)),
             _timeit(lambda a=a_np, b=b_np, c=c_np: a*b - c), "NumPy")

# ──────────────────────────────────────────────────────────────────────────────
# SECTION 13: In-place operations (a += b, a -= b, a *= b)
# ──────────────────────────────────────────────────────────────────────────────
print("\n[In-place Operations]")
for n in (10000, 100000):
    a_vp = vp.randn((n,)); b_vp = vp.randn((n,))
    a_np = np.random.randn(n).astype(np.float32)
    b_np = np.random.randn(n).astype(np.float32)
    def _vp_iadd(a=a_vp, b=b_vp): a += b
    def _np_iadd(a=a_np, b=b_np): a += b
    def _vp_isub(a=a_vp, b=b_vp): a -= b
    def _np_isub(a=a_np, b=b_np): a -= b
    def _vp_imul(a=a_vp, b=b_vp): a *= b
    def _np_imul(a=a_np, b=b_np): a *= b
    _row("iadd (a+=b)", (n,), _timeit(_vp_iadd), _timeit(_np_iadd), "NumPy")
    _row("isub (a-=b)", (n,), _timeit(_vp_isub), _timeit(_np_isub), "NumPy")
    _row("imul (a*=b)", (n,), _timeit(_vp_imul), _timeit(_np_imul), "NumPy")

# ──────────────────────────────────────────────────────────────────────────────
# SECTION 14: vp.where conditional select (AVX2 blendv)
# ──────────────────────────────────────────────────────────────────────────────
print("\n[Conditional Select]")
for n in (10000, 100000):
    cond_vp = vp.randn((n,)); x_vp = vp.randn((n,)); y_vp = vp.randn((n,))
    cond_np = np.random.randn(n).astype(np.float32)
    x_np = np.random.randn(n).astype(np.float32)
    y_np = np.random.randn(n).astype(np.float32)
    _row("where", (n,),
         _timeit(lambda c=cond_vp, x=x_vp, y=y_vp: vp.where(c, x, y)),
         _timeit(lambda c=cond_np, x=x_np, y=y_np: np.where(c != 0, x, y)), "NumPy")

# ──────────────────────────────────────────────────────────────────────────────
# SECTION 15: lerp and cumsum (fused/prefix ops)
# ──────────────────────────────────────────────────────────────────────────────
if hasattr(vp, 'lerp') and hasattr(vp, 'cumsum'):
    print("\n[Fused/Prefix Ops]")
    for n in (10000, 100000):
        a_vp = vp.randn((n,)); b_vp = vp.randn((n,))
        a_np = np.random.randn(n).astype(np.float32)
        b_np = np.random.randn(n).astype(np.float32)
        _row("lerp (a+t*(b-a))", (n,),
             _timeit(lambda a=a_vp, b=b_vp: vp.lerp(a, b, 0.3)),
             _timeit(lambda a=a_np, b=b_np: a + 0.3 * (b - a)), "NumPy")
        _row("cumsum", (n,),
             _timeit(lambda a=a_vp: vp.cumsum(a)),
             _timeit(lambda a=a_np: np.cumsum(a)), "NumPy")
        try:
            vp.cumprod(a_vp)  # check if C fast path (1 arg) or fallback (needs dim)
            _cumprod_vp = lambda a=a_vp: vp.cumprod(a)
        except TypeError:
            _cumprod_vp = lambda a=a_vp: vp.cumprod(a, dim=0)
        _row("cumprod", (n,),
             _timeit(_cumprod_vp),
             _timeit(lambda a=a_np: np.cumprod(a)), "NumPy")
        if hasattr(vp, 'diff'):
            _row("diff", (n,),
                 _timeit(lambda a=a_vp: vp.diff(a)),
                 _timeit(lambda a=a_np: np.diff(a)), "NumPy")

# ──────────────────────────────────────────────────────────────────────────────
# SECTION 16: ML workloads (layer_norm, linear layer)
# ──────────────────────────────────────────────────────────────────────────────
import vectorphile.nn.functional as _F2
print("\n[ML Workloads]")

def _np_layer_norm(x, eps=1e-5):
    mu = x.mean(axis=-1, keepdims=True)
    std = x.std(axis=-1, keepdims=True)
    return ((x - mu) / (std + eps)).astype(np.float32)

def _np_linear(x, w, b):
    return (x @ w.T + b).astype(np.float32)

for sz in ((256, 512), (512, 1024)):
    m, k = sz
    X_vp = vp.randn((m, k)); X_np = np.random.randn(m, k).astype(np.float32)
    W_vp = vp.randn((k, k)); W_np = np.random.randn(k, k).astype(np.float32)
    b_vp = vp.randn((k,));   b_np = np.random.randn(k).astype(np.float32)
    _row("layer_norm", sz,
         _timeit(lambda X=X_vp: _F2.layer_norm(X, k)),
         _timeit(lambda X=X_np: _np_layer_norm(X)), "NumPy")
    _row("linear (x@W+b)", sz,
         _timeit(lambda X=X_vp, W=W_vp, b=b_vp: vp.matmul(X, W.T) + b),
         _timeit(lambda X=X_np, W=W_np, b=b_np: _np_linear(X, W, b)), "NumPy")

# ──────────────────────────────────────────────────────────────────────────────
# SECTION 17: SciPy comparisons
# ──────────────────────────────────────────────────────────────────────────────
if WITH_SCIPY:
    print("\n[SciPy FFT]")
    _header("SciPy")
    for n in (1024, 4096, 16384, 65536):
        a_vp = vp.randn((n,)); a_np = np.random.randn(n).astype(np.float32)
        _row("rfft", (n,), _timeit(lambda a=a_vp: vp.fft.rfft(a)), _timeit(lambda a=a_np: sp_fft.rfft(a)), "SciPy")
        _row("fft",  (n,), _timeit(lambda a=a_vp: vp.fft.fft(a)),  _timeit(lambda a=a_np: sp_fft.fft(a)),  "SciPy")

    print("\n[SciPy Linear Algebra]")
    for sz in (64, 128, 256):
        A_vp = vp.randn((sz, sz)); A_np = np.random.randn(sz, sz).astype(np.float32)
        _row("norm (matrix)", (sz, sz),
             _timeit(lambda A=A_vp: vp.norm(A)),
             _timeit(lambda A=A_np: sp_linalg.norm(A)), "SciPy")
    # matmul vs scipy.linalg.blas
    for sz in ((256, 256), (512, 512)):
        A_vp = vp.randn(sz); B_vp = vp.randn(sz)
        A_np = np.random.randn(*sz).astype(np.float32); B_np = np.random.randn(*sz).astype(np.float32)
        try:
            import scipy.linalg.blas as sp_blas
            _row("sgemm", sz,
                 _timeit(lambda A=A_vp, B=B_vp: vp.matmul(A, B)),
                 _timeit(lambda A=A_np, B=B_np: sp_blas.sgemm(1.0, A, B)), "SciPy")
        except Exception:
            pass

# ──────────────────────────────────────────────────────────────────────────────
# SECTION 18: Numba comparisons (JIT-compiled parallel loops)
# ──────────────────────────────────────────────────────────────────────────────
if WITH_NUMBA:
    print("\n[Numba JIT parallel]")
    _header("Numba")
    from numba import njit, prange

    @njit(parallel=True, cache=True)
    def _nb_relu(x):
        out = np.empty_like(x)
        for i in prange(x.shape[0]): out[i] = x[i] if x[i] > 0.0 else 0.0
        return out

    @njit(parallel=True, cache=True)
    def _nb_exp(x):
        out = np.empty_like(x)
        for i in prange(x.shape[0]): out[i] = math.exp(x[i])
        return out

    @njit(parallel=True, cache=True)
    def _nb_tanh(x):
        out = np.empty_like(x)
        for i in prange(x.shape[0]): out[i] = math.tanh(x[i])
        return out

    @njit(parallel=True, cache=True)
    def _nb_sum(x):
        s = 0.0
        for i in prange(x.shape[0]): s += x[i]
        return s

    @njit(parallel=True, cache=True)
    def _nb_dot(a, b):
        s = 0.0
        for i in prange(a.shape[0]): s += a[i] * b[i]
        return s

    @njit(parallel=True, cache=True)
    def _nb_add(a, b):
        out = np.empty_like(a)
        for i in prange(a.shape[0]): out[i] = a[i] + b[i]
        return out

    @njit(parallel=True, cache=True)
    def _nb_mul(a, b):
        out = np.empty_like(a)
        for i in prange(a.shape[0]): out[i] = a[i] * b[i]
        return out

    # JIT warmup
    _d = np.ones(16, dtype=np.float32)
    _nb_relu(_d); _nb_exp(_d); _nb_tanh(_d); _nb_sum(_d); _nb_dot(_d, _d); _nb_add(_d, _d); _nb_mul(_d, _d)

    for n in (10000, 100000):
        a_vp = vp.randn((n,)); a_np = np.random.randn(n).astype(np.float32)
        b_vp = vp.randn((n,)); b_np = np.random.randn(n).astype(np.float32)
        for op, vp_fn, nb_fn in [
            ("relu",  lambda: F.relu(a_vp),        lambda: _nb_relu(a_np)),
            ("exp",   lambda: vp.exp(a_vp),         lambda: _nb_exp(a_np)),
            ("tanh",  lambda: vp.tanh(a_vp),        lambda: _nb_tanh(a_np)),
            ("sum",   lambda: vp.sum(a_vp),         lambda: _nb_sum(a_np)),
            ("dot",   lambda: vp.dot(a_vp, b_vp),   lambda: _nb_dot(a_np, b_np)),
            ("add",   lambda: a_vp + b_vp,           lambda: _nb_add(a_np, b_np)),
            ("mul",   lambda: a_vp * b_vp,           lambda: _nb_mul(a_np, b_np)),
        ]:
            _row(op, (n,), _timeit(vp_fn), _timeit(nb_fn), "Numba")

# ──────────────────────────────────────────────────────────────────────────────
# SECTION 19: New ops — selu, celu, outer, addmm
# ──────────────────────────────────────────────────────────────────────────────
print("\n[New Activations & Ops]")

def _np_selu(x):
    alpha = 1.6732632423543772; scale = 1.0507009873554804
    return (np.where(x > 0, scale * x, scale * alpha * (np.exp(x) - 1))).astype(np.float32)

def _np_celu(x, alpha=1.0):
    return (np.maximum(0, x) + np.minimum(0, alpha * (np.exp(x / alpha) - 1))).astype(np.float32)

for n in (10000, 100000):
    a_vp = vp.randn((n,)); a_np = np.random.randn(n).astype(np.float32)
    _row("selu", (n,),
         _timeit(lambda a=a_vp: vp.nn.functional.selu(a)),
         _timeit(lambda a=a_np: _np_selu(a)), "NumPy")
    _row("celu", (n,),
         _timeit(lambda a=a_vp: vp.nn.functional.celu(a)),
         _timeit(lambda a=a_np: _np_celu(a)), "NumPy")

print("\n[Outer Product & Fused GEMM]")
for sz in ((256, 256), (512, 512)):
    M, N = sz
    a_vp = vp.randn((M,)); b_vp = vp.randn((N,))
    a_np = np.random.randn(M).astype(np.float32)
    b_np = np.random.randn(N).astype(np.float32)
    _row("outer", sz,
         _timeit(lambda a=a_vp, b=b_vp: vp.outer(a, b)),
         _timeit(lambda a=a_np, b=b_np: np.outer(a, b).astype(np.float32)), "NumPy")

for sz in ((256, 256), (512, 512)):
    M = sz[0]; K = sz[1]; N_ = sz[0]
    A_vp = vp.randn((M, K)); B_vp = vp.randn((K, N_)); C_vp = vp.randn((M, N_))
    A_np = np.random.randn(M, K).astype(np.float32)
    B_np = np.random.randn(K, N_).astype(np.float32)
    C_np = np.random.randn(M, N_).astype(np.float32)
    _row("addmm (C+A@B)", sz,
         _timeit(lambda A=A_vp, B=B_vp, C=C_vp: vp.addmm(C, A, B)),
         _timeit(lambda A=A_np, B=B_np, C=C_np: (C + A @ B).astype(np.float32)), "NumPy")

print("\n[Normalize & Prefix Scan]")
for n in (10000, 100000):
    a_vp = vp.randn((n,)); a_np = np.random.randn(n).astype(np.float32)
    _row("normalize_l2", (n,),
         _timeit(lambda a=a_vp: vp.normalize_l2(a)),
         _timeit(lambda a=a_np: (a / max(np.linalg.norm(a), 1e-12)).astype(np.float32)), "NumPy")
    _row("scan_max (cummax)", (n,),
         _timeit(lambda a=a_vp: vp.scan_max(a)),
         _timeit(lambda a=a_np: np.maximum.accumulate(a)), "NumPy")
    _row("logsumexp", (n,),
         _timeit(lambda a=a_vp: vp.logsumexp(a)),
         _timeit(lambda a=a_np: float(np.log(np.sum(np.exp(a_np - a_np.max()))) + a_np.max())), "NumPy")
    _row("topk-10", (n,),
         _timeit(lambda a=a_vp: vp.topk(a, 10)),
         _timeit(lambda a=a_np: (np.partition(a, -10)[-10:], np.argpartition(a, -10)[-10:])), "NumPy")
    # searchsorted: sorted array of 100, search in n values
    _sorted_vp = vp.Tensor(sorted(a_vp.tolist()[:100]))
    _sorted_np = np.sort(a_np[:100])
    _row("searchsorted", (n,),
         _timeit(lambda s=_sorted_vp, q=a_vp: vp.searchsorted(s, q)),
         _timeit(lambda s=_sorted_np, q=a_np: np.searchsorted(s, q)), "NumPy")

# ──────────────────────────────────────────────────────────────────────────────
# SECTION 20: Layer norm, RMS norm, gelu_backward
# ──────────────────────────────────────────────────────────────────────────────
print("\n[Layer Norm & RMS Norm]")
import vectorphile.nn.functional as _vpF

def _np_layer_norm(x, D, eps=1e-5, w=None, b=None):
    n = x.shape[0] // D if x.ndim == 1 else x.shape[0]
    xr = x.reshape(n, D)
    mu = xr.mean(axis=1, keepdims=True)
    var = ((xr - mu) ** 2).mean(axis=1, keepdims=True)
    y = (xr - mu) / np.sqrt(var + eps)
    if w is not None: y = y * w
    if b is not None: y = y + b
    return y.reshape(x.shape).astype(np.float32)

def _np_rms_norm(x, D, eps=1e-6, w=None):
    n = x.shape[0] // D if x.ndim == 1 else x.shape[0]
    xr = x.reshape(n, D)
    rms = np.sqrt((xr ** 2).mean(axis=1, keepdims=True) + eps)
    y = xr / rms
    if w is not None: y = y * w
    return y.reshape(x.shape).astype(np.float32)

for n, D in ((10240, 64), (100352, 128)):  # n divisible by D
    a_np = np.random.randn(n).astype(np.float32)
    a_vp = vp.Tensor(a_np.tolist())
    _row("layer_norm", (n, D),
         _timeit(lambda a=a_vp: _vpF.layer_norm(a, D)),
         _timeit(lambda a=a_np: _np_layer_norm(a, D)), "NumPy")
    _row("rms_norm", (n, D),
         _timeit(lambda a=a_vp: _vpF.rms_norm(a, D)),
         _timeit(lambda a=a_np: _np_rms_norm(a, D)), "NumPy")

print("\n[GELU/SiLU Backward]")
def _np_gelu_bwd(x, g):
    sig = 1.0 / (1.0 + np.exp(-1.702 * x))
    return (g * (sig + x * sig * (1 - sig) * 1.702)).astype(np.float32)

def _np_silu_bwd(x, g):
    sig = 1.0 / (1.0 + np.exp(-x))
    return (g * sig * (1 + x * (1 - sig))).astype(np.float32)

_ce_gelu_bwd = getattr(_c_ext, 'vp_gelu_backward', None) if _c_ext is not None else None
_ce_silu_bwd = getattr(_c_ext, 'vp_silu_backward', None) if _c_ext is not None else None

for n in (10000, 100000):
    x_np = np.random.randn(n).astype(np.float32)
    g_np = np.random.randn(n).astype(np.float32)
    x_vp = vp.Tensor(x_np.tolist()); g_vp = vp.Tensor(g_np.tolist())
    if _ce_gelu_bwd is not None:
        _row("gelu_backward", (n,),
             _timeit(lambda xv=x_vp, gv=g_vp: _ce_gelu_bwd(gv._data, xv._data)),
             _timeit(lambda x=x_np, g=g_np: _np_gelu_bwd(x, g)), "NumPy")
        _row("silu_backward", (n,),
             _timeit(lambda xv=x_vp, gv=g_vp: _ce_silu_bwd(gv._data, xv._data)),
             _timeit(lambda x=x_np, g=g_np: _np_silu_bwd(x, g)), "NumPy")

# ──────────────────────────────────────────────────────────────────────────────
# SECTION 21: Cosine similarity, L2 distance, softmax_temp
# ──────────────────────────────────────────────────────────────────────────────
print("\n[Similarity & Distance Ops]")
_ce_cos = getattr(_c_ext, 'vp_cosine_sim', None) if _c_ext is not None else None
_ce_l2d = getattr(_c_ext, 'vp_l2_dist', None) if _c_ext is not None else None
_ce_sft = getattr(_c_ext, 'vp_softmax_temp', None) if _c_ext is not None else None

for n in (10000, 100000):
    a_np = np.random.randn(n).astype(np.float32)
    b_np = np.random.randn(n).astype(np.float32)
    a_vp = vp.Tensor(a_np.tolist()); b_vp = vp.Tensor(b_np.tolist())
    if _ce_cos is not None:
        _row("cosine_sim", (n,),
             _timeit(lambda a=a_vp, b=b_vp: _ce_cos(a._data._buf, b._data._buf)),
             _timeit(lambda a=a_np, b=b_np: float(np.dot(a,b) / (np.linalg.norm(a)*np.linalg.norm(b)+1e-8))), "NumPy")
    if _ce_l2d is not None:
        _row("l2_distance", (n,),
             _timeit(lambda a=a_vp, b=b_vp: _ce_l2d(a._data._buf, b._data._buf)),
             _timeit(lambda a=a_np, b=b_np: float(np.sqrt(np.sum((a-b)**2)))), "NumPy")

print("\n[Softmax with Temperature]")
for n, D in ((1024, 64), (10240, 128)):
    a_np = np.random.randn(n).astype(np.float32)
    a_vp = vp.Tensor(a_np.tolist())
    if _ce_sft is not None:
        _row("softmax_temp", (n, D),
             _timeit(lambda a=a_vp: _ce_sft(a._data._buf, D, 0.5)),
             _timeit(lambda a=a_np, D=D: (lambda x: np.exp(x*2-x.max())/np.exp(x*2-x.max()).sum())(a.reshape(-1,D)).ravel().astype(np.float32)), "NumPy")

print("\n[Fused Dropout]")
_ce_drop = getattr(_c_ext, 'vp_dropout', None) if _c_ext is not None else None
for n in (10000, 100000):
    a_np = np.random.randn(n).astype(np.float32)
    a_vp = vp.Tensor(a_np.tolist())
    if _ce_drop is not None:
        _row("dropout(p=0.5)", (n,),
             _timeit(lambda a=a_vp: _ce_drop(a._data._buf, 0.5)),
             _timeit(lambda a=a_np: (a * (np.random.rand(len(a)) > 0.5).astype(np.float32) * 2.0)), "NumPy")

# ──────────────────────────────────────────────────────────────────────────────
# SECTION 22: Fused ops: lerp, diff, cumprod, where, fmadd at scale
# ──────────────────────────────────────────────────────────────────────────────
print("\n[Fused & Misc Ops]")
for n in (10000, 100000):
    a_np = np.random.randn(n).astype(np.float32)
    b_np = np.random.randn(n).astype(np.float32)
    a_vp = vp.Tensor(a_np.tolist()); b_vp = vp.Tensor(b_np.tolist())
    # lerp
    if hasattr(vp, 'lerp'):
        _row("lerp", (n,),
             _timeit(lambda a=a_vp, b=b_vp: vp.lerp(a, b, 0.3)),
             _timeit(lambda a=a_np, b=b_np: (a + 0.3*(b-a)).astype(np.float32)), "NumPy")
    # diff (finite differences)
    if hasattr(vp, 'diff'):
        _row("diff", (n,),
             _timeit(lambda a=a_vp: vp.diff(a)),
             _timeit(lambda a=a_np: np.diff(a)), "NumPy")
    # cumsum
    if hasattr(vp, 'cumsum'):
        _row("cumsum", (n,),
             _timeit(lambda a=a_vp: vp.cumsum(a)),
             _timeit(lambda a=a_np: np.cumsum(a)), "NumPy")
    # cumprod
    if hasattr(vp, 'cumprod'):
        _row("cumprod", (n,),
             _timeit(lambda a=a_vp: vp.cumprod(a.clamp(-2, 2))),
             _timeit(lambda a=a_np: np.cumprod(np.clip(a,-2,2))), "NumPy")
    # where (conditional select)
    cond_vp = a_vp > 0.0
    cond_np = a_np > 0.0
    if hasattr(vp, 'where'):
        _row("where", (n,),
             _timeit(lambda c=cond_vp, a=a_vp, b=b_vp: vp.where(c, a, b)),
             _timeit(lambda c=cond_np, a=a_np, b=b_np: np.where(c, a, b).astype(np.float32)), "NumPy")

# ──────────────────────────────────────────────────────────────────────────────
# FINAL RESULTS
# ──────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 92)
grand_wins = 0; grand_total = 0
for lib, (w, t) in sorted(_wins.items()):
    pct = 100 * w / t if t else 0
    grand_wins += w; grand_total += t
    print(f"RESULT vs {lib:<8}: {w:>4}/{t:<4} ops faster ({pct:.0f}%)")
print("-" * 92)
pct_overall = 100 * grand_wins / grand_total if grand_total else 0
print(f"OVERALL          : {grand_wins:>4}/{grand_total:<4} ops faster ({pct_overall:.0f}%)")
print("=" * 92)
print("OK = VP faster  -- = competitor faster")
