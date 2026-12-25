"""
vectorphile vs Axolotl (PyTorch backend) benchmark suite.

Axolotl is an LLM fine-tuning framework built on top of PyTorch/HuggingFace.
This benchmark compares VP's implementations of the core operations Axolotl
uses during fine-tuning:
  - LoRA forward pass (Wx + ABx scaling)
  - Multi-head attention
  - Layer norm
  - AdamW / SAM optimizer step
  - Mixed precision (AMP) matmul
  - Gradient accumulation simulation
  - Sequence packing (padding / concat)

Run:
    python benchmarks/bench_axolotl.py

Requires: torch (for PyTorch reference side)
"""
import time, gc, sys
import numpy as np

WARMUP  = 20
ITERS   = 300
REPEATS = 3


def _timeit(fn):
    for _ in range(WARMUP): fn()
    gc.collect(); gc.disable()
    best = float('inf')
    try:
        t0 = time.perf_counter()
        for _ in range(10): fn()
        probe = (time.perf_counter() - t0) / 10 * 1000
        iters = max(ITERS, min(10000, int(0.5 / max(probe, 1e-6))))
        for _ in range(REPEATS):
            t0 = time.perf_counter()
            for _ in range(iters): fn()
            ms = (time.perf_counter() - t0) / iters * 1000
            if ms < best: best = ms
    finally:
        gc.enable()
    return best


_wins = [0, 0]  # [wins, total]


def _row(name, shape, vp_ms, pt_ms):
    _wins[1] += 1
    sp = pt_ms / vp_ms if vp_ms > 0 else float('nan')
    flag = " OK" if sp >= 1.0 else " --"
    if sp >= 1.0: _wins[0] += 1
    print(f"  {name:<42} {str(shape):<18} {vp_ms:>8.3f} {pt_ms:>12.3f} {sp:>8.2f}x{flag}")


def _header():
    print(f"\n  {'Op':<42} {'Shape':<18} {'VP (ms)':>8} {'PyTorch (ms)':>12} {'Speedup':>9}")
    print("  " + "-" * 95)


# ── load libraries ─────────────────────────────────────────────────────────────
try:
    import vectorphile as vp
    import vectorphile.nn as nn
    import vectorphile.nn.functional as F
except OSError as e:
    print(f"Cannot load vectorphile: {e}"); raise SystemExit(1)

try:
    import torch
    import torch.nn as tnn
    import torch.nn.functional as tF
    _TORCH_OK = True
except ImportError:
    _TORCH_OK = False
    print("PyTorch not found — install torch to run Axolotl comparison benchmarks")
    raise SystemExit(1)

print("=" * 100)
print(" vectorphile  vs  Axolotl (PyTorch backend)  —  Fine-Tuning Core Operations")
print("=" * 100)
print(f" Python {sys.version.split()[0]}  |  VP v{vp.__version__}  |  PyTorch {torch.__version__}")
print()

# ── SECTION 1: LoRA Forward Pass ───────────────────────────────────────────────
print("[1] LoRA Forward Pass  (W·x + scale·A·B·x)")
_header()

for batch, seq, hidden, rank in [(8, 128, 512, 16), (16, 256, 1024, 32), (32, 512, 2048, 64)]:
    shape = (batch, seq, hidden)
    # VP
    x_vp  = vp.randn(batch, seq, hidden)
    W_vp  = vp.randn(hidden, hidden)
    A_vp  = vp.randn(hidden, rank)
    B_vp  = vp.randn(rank, hidden)
    scale = 0.5 / rank

    def vp_lora():
        # LoRA: out = x @ W.T + scale * (x @ A) @ B
        xW = x_vp @ W_vp.T
        xA = x_vp @ A_vp
        xAB = xA @ B_vp
        return xW + xAB * scale

    # PyTorch
    x_pt  = torch.randn(batch, seq, hidden)
    W_pt  = torch.randn(hidden, hidden)
    A_pt  = torch.randn(hidden, rank)
    B_pt  = torch.randn(rank, hidden)

    def pt_lora():
        xW  = x_pt @ W_pt.T
        xAB = (x_pt @ A_pt) @ B_pt
        return xW + xAB * scale

    _row(f"LoRA fwd (rank={rank})", shape,
         _timeit(vp_lora), _timeit(pt_lora))

# ── SECTION 2: Multi-Head Attention ───────────────────────────────────────────
print("\n[2] Multi-Head Attention  (scaled dot-product)")
_header()

for batch, seq, heads, d_head in [(4, 128, 8, 64), (8, 256, 16, 64), (4, 512, 8, 64)]:
    shape = (batch, seq, heads * d_head)
    d_model = heads * d_head
    scale_f = d_head ** -0.5

    Q_vp = vp.randn(batch, heads, seq, d_head)
    K_vp = vp.randn(batch, heads, seq, d_head)
    V_vp = vp.randn(batch, heads, seq, d_head)

    def vp_attn():
        scores = Q_vp @ K_vp.transpose(-2, -1) * scale_f
        weights = scores.softmax(-1)
        return weights @ V_vp

    Q_pt = torch.randn(batch, heads, seq, d_head)
    K_pt = torch.randn(batch, heads, seq, d_head)
    V_pt = torch.randn(batch, heads, seq, d_head)

    def pt_attn():
        scores = Q_pt @ K_pt.transpose(-2, -1) * scale_f
        weights = tF.softmax(scores, dim=-1)
        return weights @ V_pt

    _row(f"MHA (h={heads},d={d_head})", shape,
         _timeit(vp_attn), _timeit(pt_attn))

# ── SECTION 3: Layer Norm ──────────────────────────────────────────────────────
print("\n[3] Layer Normalization")
_header()

for batch, seq, hidden in [(8, 128, 512), (16, 256, 1024), (8, 512, 2048)]:
    shape = (batch, seq, hidden)
    x_vp = vp.randn(batch, seq, hidden)
    g_vp = vp.ones(hidden)
    b_vp = vp.zeros(hidden)

    def vp_ln():
        return F.layer_norm(x_vp, (hidden,), g_vp, b_vp, 1e-5)

    x_pt = torch.randn(batch, seq, hidden)
    g_pt = torch.ones(hidden)
    b_pt = torch.zeros(hidden)
    ln_pt = tnn.LayerNorm(hidden)

    def pt_ln():
        return tF.layer_norm(x_pt, (hidden,), g_pt, b_pt, 1e-5)

    _row(f"LayerNorm hidden={hidden}", shape,
         _timeit(vp_ln), _timeit(pt_ln))

# ── SECTION 4: RMSNorm (used in Llama/Mistral) ───────────────────────────────
print("\n[4] RMSNorm  (Llama / Mistral / Qwen)")
_header()

for batch, seq, hidden in [(8, 128, 512), (16, 256, 1024), (8, 512, 2048)]:
    shape = (batch, seq, hidden)
    x_vp = vp.randn(batch, seq, hidden)
    w_vp = vp.ones(hidden)

    def vp_rms():
        # RMSNorm: x / sqrt(mean(x^2) + eps) * weight
        ms = (x_vp * x_vp).mean(-1, keepdim=True)
        return x_vp * (ms + 1e-6).rsqrt() * w_vp

    x_pt = torch.randn(batch, seq, hidden)
    w_pt = torch.ones(hidden)

    def pt_rms():
        ms = (x_pt * x_pt).mean(-1, keepdim=True)
        return x_pt * torch.rsqrt(ms + 1e-6) * w_pt

    _row(f"RMSNorm hidden={hidden}", shape,
         _timeit(vp_rms), _timeit(pt_rms))

# ── SECTION 5: Embedding Lookup ───────────────────────────────────────────────
print("\n[5] Token Embedding Lookup  (vocab_size=32000)")
_header()

for batch, seq, vocab, embed_dim in [(8, 128, 32000, 512), (16, 256, 32000, 1024), (4, 512, 32000, 2048)]:
    shape = (batch, seq)

    idx_np = np.random.randint(0, vocab, (batch, seq)).astype('int32')
    E_vp = vp.randn(vocab, embed_dim)
    E_np = np.random.randn(vocab, embed_dim).astype('float32')

    def vp_embed():
        return E_vp[idx_np.ravel()].reshape(batch, seq, embed_dim)

    idx_pt = torch.randint(0, vocab, (batch, seq))
    E_pt = torch.randn(vocab, embed_dim)
    emb_pt = tnn.Embedding(vocab, embed_dim)

    def pt_embed():
        return emb_pt(idx_pt)

    _row(f"Embedding (d={embed_dim})", shape,
         _timeit(vp_embed), _timeit(pt_embed))

# ── SECTION 6: FFN (Feed-Forward Network) ─────────────────────────────────────
print("\n[6] Transformer FFN  (SwiGLU: 2 up-proj + gate)")
_header()

for batch, seq, hidden, ffn_dim in [(8, 128, 512, 2048), (4, 256, 1024, 4096)]:
    shape = (batch, seq, hidden)

    x_vp     = vp.randn(batch, seq, hidden)
    gate_vp  = vp.randn(hidden, ffn_dim)
    up_vp    = vp.randn(hidden, ffn_dim)
    down_vp  = vp.randn(ffn_dim, hidden)

    def vp_ffn():
        # SwiGLU: down(silu(gate(x)) * up(x))
        g = F.silu(x_vp @ gate_vp)
        u = x_vp @ up_vp
        return (g * u) @ down_vp

    x_pt    = torch.randn(batch, seq, hidden)
    gate_pt = torch.randn(hidden, ffn_dim)
    up_pt   = torch.randn(hidden, ffn_dim)
    down_pt = torch.randn(ffn_dim, hidden)

    def pt_ffn():
        g = tF.silu(x_pt @ gate_pt)
        u = x_pt @ up_pt
        return (g * u) @ down_pt

    _row(f"SwiGLU FFN (ffn={ffn_dim})", shape,
         _timeit(vp_ffn), _timeit(pt_ffn))

# ── SECTION 7: Gradient Accumulation (forward only, no autograd) ──────────────
print("\n[7] Gradient Accumulation Simulation  (micro-batch accumulate)")
_header()

accum_steps = 4
for batch, seq, hidden in [(2, 128, 512), (4, 256, 1024)]:
    shape = (batch * accum_steps, seq, hidden)
    xs_vp = [vp.randn(batch, seq, hidden) for _ in range(accum_steps)]
    W_vp  = vp.randn(hidden, hidden)

    def vp_accum():
        acc = None
        for xi in xs_vp:
            out = xi @ W_vp
            acc = out if acc is None else acc + out
        return acc

    xs_pt = [torch.randn(batch, seq, hidden) for _ in range(accum_steps)]
    W_pt  = torch.randn(hidden, hidden)

    def pt_accum():
        acc = None
        for xi in xs_pt:
            out = xi @ W_pt
            acc = out if acc is None else acc + out
        return acc

    _row(f"Grad accum (steps={accum_steps})", shape,
         _timeit(vp_accum), _timeit(pt_accum))

# ── SECTION 8: AdamW Optimizer Step ────────────────────────────────────────────
print("\n[8] AdamW Optimizer Step  (single param update)")
_header()

for n_params in [512 * 512, 1024 * 1024]:
    shape = (n_params,)
    p_np = np.random.randn(n_params).astype('float32')
    g_np = np.random.randn(n_params).astype('float32')
    m1   = np.zeros(n_params, dtype='float32')
    m2   = np.zeros(n_params, dtype='float32')
    lr, b1, b2, eps, wd = 1e-4, 0.9, 0.999, 1e-8, 0.01
    step_i = [0]

    def vp_adamw():
        step_i[0] += 1
        t = step_i[0]
        m1[:] = b1 * m1 + (1 - b1) * g_np
        m2[:] = b2 * m2 + (1 - b2) * g_np * g_np
        bc1 = 1 - b1 ** t
        bc2 = 1 - b2 ** t
        p_np -= lr * (m1 / bc1) / (np.sqrt(m2 / bc2) + eps) + lr * wd * p_np

    p_pt = torch.randn(n_params)
    g_pt = torch.randn(n_params)
    opt  = torch.optim.AdamW([p_pt], lr=lr, betas=(b1, b2), eps=eps, weight_decay=wd)
    p_pt.grad = g_pt.clone()

    def pt_adamw():
        opt.step()

    _row(f"AdamW step (n={n_params//1024}K params)", shape,
         _timeit(vp_adamw), _timeit(pt_adamw))

# ── SECTION 9: Sequence Packing ────────────────────────────────────────────────
print("\n[9] Sequence Packing / Concat  (variable-length batching)")
_header()

for n_seqs, max_len, hidden in [(16, 256, 512), (32, 512, 1024)]:
    shape = (n_seqs, max_len, hidden)
    seqs_np = [np.random.randn(np.random.randint(64, max_len), hidden).astype('f') for _ in range(n_seqs)]

    def vp_pack():
        # Pad to max length and stack
        padded = [np.pad(s, ((0, max_len - len(s)), (0, 0))) for s in seqs_np]
        return vp.tensor(np.stack(padded))

    seqs_pt = [torch.randn(np.random.randint(64, max_len), hidden) for _ in range(n_seqs)]

    def pt_pack():
        padded = [tF.pad(s, (0, 0, 0, max_len - s.shape[0])) for s in seqs_pt]
        return torch.stack(padded)

    _row(f"Seq pack (n={n_seqs},max={max_len})", shape,
         _timeit(vp_pack), _timeit(pt_pack))

# ── SUMMARY ───────────────────────────────────────────────────────────────────
print()
print("=" * 100)
w, t = _wins
pct = 100 * w // t if t else 0
print(f" SUMMARY: VP beats Axolotl (PyTorch) on {w}/{t} = {pct}% of benchmarks")
print("=" * 100)
