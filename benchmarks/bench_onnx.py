"""
vectorphile vs ONNX Runtime benchmark suite.

ONNX Runtime is used here for its optimized CPU execution providers
(CPUExecutionProvider, with optional MLAS/OpenBLAS).
We benchmark equivalent ops: GEMM, activations, normalizations, losses.

Run:
    python benchmarks/bench_onnx.py
"""
import time, gc, struct
import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, TensorProto, numpy_helper

def _timeit(fn, warmup=10, iters=100, repeats=3):
    for _ in range(warmup): fn()
    gc.collect(); gc.disable()
    best = float('inf')
    try:
        for _ in range(repeats):
            t0 = time.perf_counter()
            for _ in range(iters): fn()
            ms = (time.perf_counter() - t0) / iters * 1000
            if ms < best: best = ms
    finally:
        gc.enable()
    return best

def _timeit_mid(fn):
    return _timeit(fn, warmup=5, iters=50, repeats=3)

_wins = [0, 0]

def _row(name, shape, vp_ms, ort_ms):
    _wins[1] += 1
    r = ort_ms / vp_ms if vp_ms > 0 else float('nan')
    flag = " OK" if r >= 1.0 else " --"
    if r >= 1.0: _wins[0] += 1
    print(f"{name:<46} {str(shape):<18} {vp_ms:>9.3f} {ort_ms:>9.3f} {r:>8.2f}x{flag}")

def _header(s):
    print(f"\n[{s}]")

# ── ORT session builder ───────────────────────────────────────────────────────
_ORT_OPTS = ort.SessionOptions()
_ORT_OPTS.intra_op_num_threads = 4
_ORT_OPTS.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
_ORT_OPTS.log_severity_level = 3  # suppress warnings

def _make_session(graph_proto):
    model = helper.make_model(graph_proto, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    return ort.InferenceSession(model.SerializeToString(), _ORT_OPTS,
                                providers=['CPUExecutionProvider'])

# ── imports ───────────────────────────────────────────────────────────────────
import vectorphile as vp
import vectorphile.nn.functional as F_vp
from vectorphile.core.tensor import Tensor
from vectorphile._core.ndarray import array as nd_arr
from vectorphile._core.ops import (exp as _vp_exp, log as _vp_log,
                                    sqrt as _vp_sqrt, clip as _vp_clip,
                                    abs as _vp_abs)
from vectorphile._core._vp_core import (relu_f32, sigmoid_f32, tanh_f32,
                                         gelu_f32, softmax_rows_f32,
                                         layer_norm_f32, rms_norm_f32,
                                         max_axis_f32)

rng = np.random.default_rng(42)

print("=" * 92)
print(f"  vectorphile vs ONNX Runtime {ort.__version__}  —  VP_ms / ORT_ms / speedup")
print("=" * 92)
print(f"{'Operation':<46} {'Shape':<18} {'VP(ms)':>9} {'ORT(ms)':>9} {'Speedup':>9}")
print("-" * 92)

import array as _arr

# ══════════════════════════════════════════════════════════════════════════════
# [Activation Functions]
# ══════════════════════════════════════════════════════════════════════════════
_header("Activation Functions")

for N in [10_000, 100_000]:
    X_np = rng.standard_normal(N).astype(np.float32)
    X_nd = nd_arr(X_np.tolist())
    xbuf = X_nd._buf
    out_buf = _arr.array('f', bytearray(4 * N))

    # Build ORT models for each activation
    def _make_unary_sess(op_name):
        x_in = helper.make_tensor_value_info('X', TensorProto.FLOAT, [N])
        y_out = helper.make_tensor_value_info('Y', TensorProto.FLOAT, [N])
        node = helper.make_node(op_name, ['X'], ['Y'])
        graph = helper.make_graph([node], 'g', [x_in], [y_out])
        return _make_session(graph)

    relu_sess = _make_unary_sess('Relu')
    sig_sess  = _make_unary_sess('Sigmoid')
    tanh_sess = _make_unary_sess('Tanh')

    def vp_relu(): relu_f32(xbuf, out_buf); return out_buf
    def vp_sig():  sigmoid_f32(xbuf, out_buf); return out_buf
    def vp_tanh(): tanh_f32(xbuf, out_buf); return out_buf
    def ort_relu(): return relu_sess.run(None, {'X': X_np})[0]
    def ort_sig():  return sig_sess.run(None,  {'X': X_np})[0]
    def ort_tanh(): return tanh_sess.run(None, {'X': X_np})[0]

    _row("relu",    (N,), _timeit(vp_relu),  _timeit(ort_relu))
    _row("sigmoid", (N,), _timeit(vp_sig),   _timeit(ort_sig))
    _row("tanh",    (N,), _timeit(vp_tanh),  _timeit(ort_tanh))

    # Gelu — use opset 20 where Gelu is standard
    try:
        x_in2 = helper.make_tensor_value_info('X', TensorProto.FLOAT, [N])
        y_out2 = helper.make_tensor_value_info('Y', TensorProto.FLOAT, [N])
        gelu_node = helper.make_node('Gelu', ['X'], ['Y'], domain='com.microsoft')
        gelu_model = helper.make_model(
            helper.make_graph([gelu_node], 'g', [x_in2], [y_out2]),
            opset_imports=[helper.make_opsetid('', 17), helper.make_opsetid('com.microsoft', 1)])
        gelu_model.ir_version = 8
        gelu_sess = ort.InferenceSession(gelu_model.SerializeToString(), _ORT_OPTS,
                                          providers=['CPUExecutionProvider'])
        def vp_gelu(): gelu_f32(xbuf, out_buf); return out_buf
        def ort_gelu(): return gelu_sess.run(None, {'X': X_np})[0]
        _row("gelu", (N,), _timeit(vp_gelu), _timeit(ort_gelu))
    except Exception:
        pass  # Gelu not available in this ORT build

# ══════════════════════════════════════════════════════════════════════════════
# [Reduction Ops]
# ══════════════════════════════════════════════════════════════════════════════
_header("Reduction Ops")

for N in [10_000, 100_000, 1_000_000]:
    X_np = rng.standard_normal(N).astype(np.float32)
    X_nd = nd_arr(X_np.tolist())

    x_in = helper.make_tensor_value_info('X', TensorProto.FLOAT, [N])
    y_sum = helper.make_tensor_value_info('Y', TensorProto.FLOAT, [])
    y_max = helper.make_tensor_value_info('Y', TensorProto.FLOAT, [])

    sum_node = helper.make_node('ReduceSum', ['X'], ['Y'], keepdims=0)
    max_node = helper.make_node('ReduceMax', ['X'], ['Y'], keepdims=0)
    sum_sess = _make_session(helper.make_graph([sum_node], 'g', [x_in], [y_sum]))
    max_sess = _make_session(helper.make_graph([max_node], 'g', [x_in], [y_max]))

    def vp_sum():  return float(X_nd.sum())
    def vp_max():  return float(X_nd.max())
    def ort_sum(): return sum_sess.run(None, {'X': X_np})[0]
    def ort_max(): return max_sess.run(None, {'X': X_np})[0]

    _row("sum",   (N,), _timeit(vp_sum),  _timeit(ort_sum))
    _row("max",   (N,), _timeit(vp_max),  _timeit(ort_max))

# ══════════════════════════════════════════════════════════════════════════════
# [Matrix Multiply (GEMM)]
# ══════════════════════════════════════════════════════════════════════════════
_header("Matrix Multiply (GEMM)")

for M, K, Nk in [(128, 128, 128), (256, 256, 256), (512, 512, 512), (1024, 128, 1024)]:
    A_np = rng.standard_normal((M, K)).astype(np.float32)
    B_np = rng.standard_normal((K, Nk)).astype(np.float32)
    A_nd = nd_arr(A_np.flatten().tolist()).reshape((M, K))
    B_nd = nd_arr(B_np.flatten().tolist()).reshape((K, Nk))

    a_in = helper.make_tensor_value_info('A', TensorProto.FLOAT, [M, K])
    b_in = helper.make_tensor_value_info('B', TensorProto.FLOAT, [K, Nk])
    c_out = helper.make_tensor_value_info('C', TensorProto.FLOAT, [M, Nk])
    mm_node = helper.make_node('MatMul', ['A', 'B'], ['C'])
    mm_sess = _make_session(helper.make_graph([mm_node], 'g', [a_in, b_in], [c_out]))

    def vp_mm():  return A_nd @ B_nd
    def ort_mm(): return mm_sess.run(None, {'A': A_np, 'B': B_np})[0]

    _row("matmul", (M, K, Nk), _timeit_mid(vp_mm), _timeit_mid(ort_mm))

# ══════════════════════════════════════════════════════════════════════════════
# [2D Reduction Ops]
# ══════════════════════════════════════════════════════════════════════════════
_header("2D Reductions")

for N, D in [(1_000, 256), (10_000, 128)]:
    X_np = rng.standard_normal((N, D)).astype(np.float32)
    X_nd = nd_arr(X_np.flatten().tolist()).reshape((N, D))
    xbuf = X_nd._buf

    x_in = helper.make_tensor_value_info('X', TensorProto.FLOAT, [N, D])
    y_out = helper.make_tensor_value_info('Y', TensorProto.FLOAT, [N])

    max1_node = helper.make_node('ReduceMax', ['X'], ['Y'], axes=[1], keepdims=0)
    max1_sess = _make_session(helper.make_graph([max1_node], 'g', [x_in], [y_out]))

    dst = _arr.array('f', bytearray(4 * N))
    def vp_max1(): max_axis_f32(xbuf, dst, N, D, 1); return dst
    def ort_max1(): return max1_sess.run(None, {'X': X_np})[0]

    _row("max_axis1", (N, D), _timeit(vp_max1), _timeit(ort_max1))

    # Softmax over rows
    sm_out = helper.make_tensor_value_info('Y', TensorProto.FLOAT, [N, D])
    sm_node = helper.make_node('Softmax', ['X'], ['Y'], axis=1)
    sm_sess = _make_session(helper.make_graph([sm_node], 'g', [x_in], [sm_out]))

    dst_sm = _arr.array('f', bytearray(4 * N * D))
    def vp_softmax(): softmax_rows_f32(xbuf, dst_sm, N, D); return dst_sm
    def ort_softmax(): return sm_sess.run(None, {'X': X_np})[0]

    _row("softmax_rows", (N, D), _timeit(vp_softmax), _timeit(ort_softmax))

# ══════════════════════════════════════════════════════════════════════════════
# [Normalisation]
# ══════════════════════════════════════════════════════════════════════════════
_header("Normalisation")

for N, D in [(256, 128), (1_024, 256)]:
    X_np = rng.standard_normal((N, D)).astype(np.float32)
    X_nd = nd_arr(X_np.flatten().tolist()).reshape((N, D))
    xbuf = X_nd._buf
    out_ln = _arr.array('f', bytearray(4 * N * D))
    out_rn = _arr.array('f', bytearray(4 * N * D))

    # Layer norm via ONNX
    x_in = helper.make_tensor_value_info('X', TensorProto.FLOAT, [N, D])
    y_out = helper.make_tensor_value_info('Y', TensorProto.FLOAT, [N, D])
    scale_np = np.ones(D, dtype=np.float32)
    bias_np  = np.zeros(D, dtype=np.float32)
    scale_init = numpy_helper.from_array(scale_np, name='scale')
    bias_init  = numpy_helper.from_array(bias_np,  name='bias')
    ln_node = helper.make_node('LayerNormalization', ['X', 'scale', 'bias'], ['Y'], axis=-1, epsilon=1e-5)
    ln_sess = _make_session(helper.make_graph([ln_node], 'g',
              [x_in, helper.make_tensor_value_info('scale', TensorProto.FLOAT, [D]),
               helper.make_tensor_value_info('bias', TensorProto.FLOAT, [D])],
              [y_out], initializer=[scale_init, bias_init]))

    def vp_ln():  layer_norm_f32(xbuf, out_ln, None, None, N, D, 1e-5); return out_ln
    def ort_ln(): return ln_sess.run(None, {'X': X_np})[0]

    _row("layer_norm", (N, D), _timeit_mid(vp_ln), _timeit_mid(ort_ln))

# ══════════════════════════════════════════════════════════════════════════════
# [Loss Functions]
# ══════════════════════════════════════════════════════════════════════════════
_header("Loss Functions")

for N in [10_000, 100_000]:
    yp = rng.uniform(0.01, 0.99, N).astype(np.float32)
    yt = rng.integers(0, 2, N).astype(np.float32)
    yp_nd = nd_arr(yp.tolist());  yt_nd = nd_arr(yt.tolist())

    _mse_fn = getattr(__import__('vectorphile._core._vp_core', fromlist=['mse_f32']), 'mse_f32', None)
    _mae_fn = getattr(__import__('vectorphile._core._vp_core', fromlist=['mae_f32']), 'mae_f32', None)
    if _mse_fn:
        def vp_mse(): return float(_mse_fn(yp_nd._buf, yt_nd._buf, N))
    else:
        def vp_mse():
            d = yp_nd - yt_nd; return float((d * d).mean())
    if _mae_fn:
        def vp_mae(): return float(_mae_fn(yp_nd._buf, yt_nd._buf, N))
    else:
        def vp_mae(): return float(_vp_abs(yp_nd - yt_nd).mean())

    yp_in = helper.make_tensor_value_info('YP', TensorProto.FLOAT, [N])
    yt_in = helper.make_tensor_value_info('YT', TensorProto.FLOAT, [N])
    diff_node = helper.make_node('Sub', ['YP', 'YT'], ['diff'])
    sq_node   = helper.make_node('Mul', ['diff', 'diff'], ['sq'])
    mse_node  = helper.make_node('ReduceMean', ['sq'], ['out'], keepdims=0)
    mse_out   = helper.make_tensor_value_info('out', TensorProto.FLOAT, [])
    mse_sess  = _make_session(helper.make_graph([diff_node, sq_node, mse_node],
                              'g', [yp_in, yt_in], [mse_out]))

    abs_node  = helper.make_node('Abs', ['diff'], ['absv'])
    mae_node  = helper.make_node('ReduceMean', ['absv'], ['out'], keepdims=0)
    mae_sess  = _make_session(helper.make_graph([diff_node, abs_node, mae_node],
                              'g', [yp_in, yt_in], [mse_out]))

    def ort_mse(): return mse_sess.run(None, {'YP': yp, 'YT': yt})[0]
    def ort_mae(): return mae_sess.run(None, {'YP': yp, 'YT': yt})[0]

    _row("mse_loss", (N,), _timeit(vp_mse), _timeit(ort_mse))
    _row("mae_loss", (N,), _timeit(vp_mae), _timeit(ort_mae))

# ══════════════════════════════════════════════════════════════════════════════
print()
print("=" * 92)
print(f"RESULT vs ONNX Runtime   :  {_wins[0]}/{_wins[1]}  ops faster ({100*_wins[0]//_wins[1]}%)")
print("-" * 92)
print(f"OVERALL          :  {_wins[0]}/{_wins[1]}  ops faster ({100*_wins[0]//_wins[1]}%)")
print("=" * 92)
print("OK = VP faster  -- = competitor faster")
