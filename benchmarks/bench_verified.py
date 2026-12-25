"""
Result-checked CPU benchmark: vectorphile against NumPy, PyTorch, JAX and SciPy.

    python benchmarks/bench_verified.py [--quick]

Rules that every row follows:
  * all libraries get the same float32 input values,
  * a row is timed only if vectorphile's result matches PyTorch's (or SciPy's),
  * libraries take turns inside each round, and the median round is reported,
  * JAX is jit-compiled, warmed up, and waits for its result,
  * losses are printed like wins; nothing is skipped silently.
Inputs are created before timing. Every library uses its default thread count.
"""
import ctypes, os, statistics, sys, time

if os.name == 'nt':        # keep Windows from moving a background console to efficiency mode
    class _T(ctypes.Structure):
        _fields_ = [('v', ctypes.c_ulong), ('c', ctypes.c_ulong), ('s', ctypes.c_ulong)]
    _k = ctypes.windll.kernel32
    _k.GetCurrentProcess.restype = ctypes.c_void_p
    _k.SetProcessInformation(ctypes.c_void_p(_k.GetCurrentProcess()), 4, ctypes.byref(_T(1, 1, 0)), 12)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
import scipy.fft, scipy.linalg
import torch
import torch.nn.functional as TF
import jax, jax.numpy as jnp
import vectorphile as vp
import vectorphile.nn.functional as F
from vectorphile.core.tensor import Tensor

ROUNDS, TARGET = (5, 0.01) if '--quick' in sys.argv else (9, 0.02)
rng = np.random.default_rng(0)


def arr(*s, lo=None):
    a = rng.standard_normal(s, dtype=np.float32)
    return a if lo is None else np.abs(a) + np.float32(lo)


def spd(n):
    return arr(n, n) + np.eye(n, dtype=np.float32) * n


def to_vp(a):
    return Tensor(a.tolist(), dtype=vp.int64) if a.dtype.kind == 'i' else Tensor(a.tolist())


def same(x, y):
    x, y = np.asarray(x.tolist(), dtype=np.float64), np.asarray(y, dtype=np.float64)
    return x.shape == y.shape and np.allclose(x, y, rtol=2e-3, atol=2e-4 * (1 + np.abs(y).max()))


def step(lib_tensor, fn, backward):
    """forward + backward returning the gradient of the first input"""
    def run(*xs):
        x = xs[0].detach().requires_grad_(True)
        fn(x, *xs[1:]).sum().backward()
        return x.grad
    return run


# name, inputs, vp, torch, numpy/scipy or None, jax or None
M, V = arr(256, 256), arr(1_000_000)
ids = rng.integers(0, 1000, 256)
CASES = [
    ('add 1M', (V, arr(1_000_000)), lambda a, b: a + b, lambda a, b: a + b, np.add, jnp.add),
    ('add small (8)', (arr(8), arr(8)), lambda a, b: a + b, lambda a, b: a + b, np.add, jnp.add),
    ('broadcast 1000x1000+1000', (arr(1000, 1000), arr(1000)), lambda a, b: a + b, lambda a, b: a + b, np.add, jnp.add),
    ('exp 1M', (V,), vp.exp, torch.exp, np.exp, jnp.exp),
    ('log 1M', (arr(1_000_000, lo=.1),), vp.log, torch.log, np.log, jnp.log),
    ('tanh 1M', (V,), vp.tanh, torch.tanh, np.tanh, jnp.tanh),
    ('sin 1M', (V,), vp.sin, torch.sin, np.sin, jnp.sin),
    ('gelu 1M', (V,), F.gelu, TF.gelu, None, lambda x: jax.nn.gelu(x, approximate=False)),
    ('sum 1M', (V,), lambda a: a.sum(), lambda a: a.sum(), np.sum, jnp.sum),
    ('mean dim0 1000x1000', (arr(1000, 1000),), lambda a: a.mean(0), lambda a: a.mean(0), lambda a: a.mean(0), lambda a: a.mean(0)),
    ('sort 100K', (arr(100_000),), lambda a: a.sort()[0], lambda a: a.sort()[0], np.sort, jnp.sort),
    ('transpose+copy 1000x1000', (arr(1000, 1000),), lambda a: a.T.contiguous(), lambda a: a.T.contiguous(), lambda a: a.T.copy(), jnp.transpose),
    ('index a[3]', (arr(64, 64),), lambda a: a[3], lambda a: a[3], lambda a: a[3], lambda a: a[3]),
    ('matmul 64', (arr(64, 64), arr(64, 64)), lambda a, b: a @ b, lambda a, b: a @ b, np.matmul, jnp.matmul),
    ('matmul 256', (M, arr(256, 256)), lambda a, b: a @ b, lambda a, b: a @ b, np.matmul, jnp.matmul),
    ('matmul 1024', (arr(1024, 1024), arr(1024, 1024)), lambda a, b: a @ b, lambda a, b: a @ b, np.matmul, jnp.matmul),
    ('batched matmul 32x64x64', (arr(32, 64, 64), arr(32, 64, 64)), lambda a, b: a @ b, lambda a, b: a @ b, np.matmul, jnp.matmul),
    ('det 256', (spd(256) / 256,), vp.linalg.det, torch.linalg.det, scipy.linalg.det, jnp.linalg.det),
    ('solve 256', (spd(256), arr(256, 8)), vp.linalg.solve, torch.linalg.solve, scipy.linalg.solve, jnp.linalg.solve),
    ('inv 256', (spd(256),), vp.linalg.inv, torch.linalg.inv, scipy.linalg.inv, jnp.linalg.inv),
    ('softmax 256x1000', (arr(256, 1000),), lambda a: F.softmax(a, -1), lambda a: TF.softmax(a, -1), None, lambda a: jax.nn.softmax(a, -1)),
    ('layer_norm 64x128x256', (arr(64, 128, 256),), lambda a: F.layer_norm(a, (256,)), lambda a: TF.layer_norm(a, (256,)), None, None),
    ('cross_entropy 256x1000', (arr(256, 1000), ids), F.cross_entropy, TF.cross_entropy, None, None),
    ('cross_entropy grad', (arr(256, 1000), ids), step(vp, F.cross_entropy, 1), step(torch, TF.cross_entropy, 1), None, None),
    ('conv2d 3x3 64ch 56px', (arr(4, 64, 56, 56), arr(64, 64, 3, 3)), lambda a, w: F.conv2d(a, w, padding=1), lambda a, w: TF.conv2d(a, w, padding=1), None,
     lambda a, w: jax.lax.conv(a, w, (1, 1), 'SAME')),
    ('conv2d 3x3 256ch 14px', (arr(4, 256, 14, 14), arr(256, 256, 3, 3)), lambda a, w: F.conv2d(a, w, padding=1), lambda a, w: TF.conv2d(a, w, padding=1), None,
     lambda a, w: jax.lax.conv(a, w, (1, 1), 'SAME')),
    ('attention 8x8x128x64', (arr(8, 8, 128, 64),) * 3, F.scaled_dot_product_attention, TF.scaled_dot_product_attention, None, None),
    ('attention causal 1x8x1024', (arr(1, 8, 1024, 64),) * 3, lambda *q: F.scaled_dot_product_attention(*q, is_causal=True),
     lambda *q: TF.scaled_dot_product_attention(*q, is_causal=True), None, None),
    ('matmul+tanh grad 256', (M, arr(256, 256)), step(vp, lambda a, b: (a @ b).tanh(), 1), step(torch, lambda a, b: (a @ b).tanh(), 1), None, None),
]


def per_call(fn, args, n):
    t = time.perf_counter()
    for _ in range(n):
        fn(*args)
    return (time.perf_counter() - t) / n


def main():
    libs = ('PyTorch', 'NumPy/SciPy', 'JAX')
    wins = {l: [0, 0] for l in libs}
    print(f"{'operation':<27}{'VP us':>10}" + ''.join(f'{l + " us":>15}{"x":>7}' for l in libs))
    for name, data, fv, ft, fn, fj in CASES:
        runs = {'VP': (fv, [to_vp(d) for d in data]), 'PyTorch': (ft, [torch.from_numpy(d) for d in data])}
        if fn:
            runs['NumPy/SciPy'] = (fn, data)
        if fj:
            j = jax.jit(fj)
            runs['JAX'] = (lambda *a, j=j: j(*a).block_until_ready(), [jnp.asarray(d) for d in data])
        try:
            ok = same(fv(*runs['VP'][1]), ft(*runs['PyTorch'][1]).numpy())
        except Exception as e:
            print(f'{name:<27} FAILED: {type(e).__name__}: {e}'); continue
        if not ok:
            print(f'{name:<27} WRONG RESULT, not timed'); continue
        count, times = {}, {k: [] for k in runs}
        for k, (f, a) in runs.items():
            per_call(f, a, 3)
            count[k] = max(1, int(TARGET / max(per_call(f, a, 3), 1e-7)))
        for r in range(ROUNDS):
            order = list(runs)[r % len(runs):] + list(runs)[:r % len(runs)]
            for k in order:
                time.sleep(0.002)
                times[k].append(per_call(*runs[k], count[k]))
        med = {k: statistics.median(v) * 1e6 for k, v in times.items()}
        row = f"{name:<27}{med['VP']:>10.1f}"
        for l in libs:
            if l in med:
                x = med[l] / med['VP']
                wins[l][0] += x > 1; wins[l][1] += 1
                row += f'{med[l]:>15.1f}{x:>7.2f}'
            else:
                row += f"{'-':>15}{'-':>7}"
        print(row, flush=True)
    print('\nfaster than: ' + ', '.join(f'{l} {w}/{n}' for l, (w, n) in wins.items()))


if __name__ == '__main__':
    main()
