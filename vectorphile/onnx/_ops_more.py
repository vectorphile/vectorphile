"""More ONNX operators: bit operations, quantized models, sequences, signal processing, detection, random numbers, losses
and the ai.onnx.ml operators that scikit-learn models are exported with.

They compute on arrays (vectorphile.numpy); `aop` registers one and does the conversion from and to tensors.
"""
from __future__ import annotations
import math

import vectorphile as vp
import vectorphile.numpy as np
from vectorphile.nn import functional as F
from vectorphile.onnx import _proto as P
from vectorphile.onnx import runtime as R

_NAME = {v: k for k, v in P.DTYPES.items()}


def _arr(t):
    if t is None or isinstance(t, (list, _Nothing)): return t
    return np.asarray(t._cpu_data() if hasattr(t, '_cpu_data') else t)


def _ten(a):
    if a is None or isinstance(a, (list, _Nothing, vp.Tensor)): return a
    return vp.tensor(np.asarray(a))


def aop(*names):
    """Registers f(attrs, *arrays) -> array or tuple of arrays"""
    def add(f):
        def g(a, *x):
            r = f(a, *[_arr(t) for t in x])
            return tuple(_ten(v) for v in r) if isinstance(r, tuple) else _ten(r)
        for n in names: R._OPS[n] = g
        return f
    return add


class _Nothing:
    """An optional value that is absent"""


def _ints(a): return [int(v) for v in np.asarray(a).reshape(-1).tolist()]
def _num(a, default=None): return default if a is None else np.asarray(a).reshape(-1).tolist()[0]


# ── element by element ──────────────────────────────────────────────

@aop('ThresholdedRelu')
def _thresholded(a, x): return np.where(x > a.get('alpha', 1.0), x, 0).astype(x.dtype)


@aop('Shrink')
def _shrink(a, x):
    b, l = a.get('bias', 0.0), a.get('lambd', 0.5)
    return np.where(x < -l, x + b, np.where(x > l, x - b, 0)).astype(x.dtype)


@aop('Swish')
def _swish(a, x): return (x / (1.0 + np.exp(-a.get('alpha', 1.0) * x))).astype(x.dtype)


@aop('Hardmax')
def _hardmax(a, x):
    ax = a.get('axis', -1) % x.ndim; i = np.argmax(x, axis=ax)
    return (np.expand_dims(i, ax) == np.arange(x.shape[ax]).reshape([-1 if k == ax else 1 for k in range(x.ndim)])).astype(x.dtype)


@aop('BitwiseAnd')
def _band(a, x, y): return np.bitwise_and(x, y)
@aop('BitwiseOr')
def _bor(a, x, y): return np.bitwise_or(x, y)
@aop('BitwiseXor')
def _bxor(a, x, y): return np.bitwise_xor(x, y)
@aop('BitwiseNot')
def _bnot(a, x): return np.invert(x)
@aop('BitShift')
def _bshift(a, x, y): return (np.left_shift(x, y) if a['direction'] == 'LEFT' else np.right_shift(x, y)).astype(x.dtype)


@aop('LpNormalization')
def _lpnorm(a, x):
    ax, p = a.get('axis', -1), a.get('p', 2)
    n = np.sum(np.abs(x), axis=ax, keepdims=True) if p == 1 else np.sqrt(np.sum(x * x, axis=ax, keepdims=True))
    return (x / np.where(n == 0, 1, n)).astype(x.dtype)            # a row of zeros stays zeros


@aop('MeanVarianceNormalization')
def _mvn(a, x):
    ax = tuple(a.get('axes', [0, 2, 3])); m = np.mean(x, axis=ax, keepdims=True)
    return ((x - m) / (np.sqrt(np.mean((x - m) ** 2, axis=ax, keepdims=True)) + 1e-9)).astype(x.dtype)


@aop('LRN')
def _lrn(a, x):
    n, alpha, beta, bias = a['size'], a.get('alpha', 1e-4), a.get('beta', 0.75), a.get('bias', 1.0)
    sq = x.astype('float64') ** 2; c = x.shape[1]; s = np.zeros(x.shape)
    for i in range(c):
        lo, hi = max(0, i - (n - 1) // 2), min(c, i + (n - 1) - (n - 1) // 2 + 1)
        s[:, i] = np.sum(sq[:, lo:hi], axis=1)
    return (x / (bias + alpha / n * s) ** beta).astype(x.dtype)


@aop('GlobalLpPool')
def _glp(a, x):
    p = a.get('p', 2); ax = tuple(range(2, x.ndim))
    return (np.sum(np.abs(x.astype('float64')) ** p, axis=ax, keepdims=True) ** (1.0 / p)).astype(x.dtype)


@aop('LpPool')
def _lppool(a, x):
    k, p = a['kernel_shape'], a.get('p', 2); nd = len(k); s = a.get('strides', [1] * nd); pads = a.get('pads', [0] * 2 * nd)
    if a.get('auto_pad', 'NOTSET') not in ('NOTSET', 'VALID') or any(d != 1 for d in a.get('dilations', [1] * nd)) or a.get('ceil_mode', 0):
        raise NotImplementedError('LpPool with auto_pad, dilations or ceil_mode')
    if a.get('auto_pad') == 'VALID': pads = [0] * 2 * nd
    v = np.pad(np.abs(x.astype('float64')) ** p, [(0, 0), (0, 0)] + [(pads[i], pads[i + nd]) for i in range(nd)])
    out = [(v.shape[2 + i] - k[i]) // s[i] + 1 for i in range(nd)]; r = np.zeros(tuple(x.shape[:2]) + tuple(out))
    for off in np.ndindex(*k):
        r = r + v[(slice(None), slice(None)) + tuple(slice(o, o + s[i] * (out[i] - 1) + 1, s[i]) for i, o in enumerate(off))]
    return (r ** (1.0 / p)).astype(x.dtype)


@aop('DepthToSpace')
def _d2s(a, x):
    b = a['blocksize']; n, c, h, w = x.shape
    if a.get('mode', 'DCR') == 'DCR': y = x.reshape(n, b, b, c // (b * b), h, w).transpose(0, 3, 4, 1, 5, 2)
    else: y = x.reshape(n, c // (b * b), b, b, h, w).transpose(0, 1, 4, 2, 5, 3)
    return y.reshape(n, c // (b * b), h * b, w * b)


@aop('SpaceToDepth')
def _s2d(a, x):
    b = a['blocksize']; n, c, h, w = x.shape
    return x.reshape(n, c, h // b, b, w // b, b).transpose(0, 3, 5, 1, 2, 4).reshape(n, c * b * b, h // b, w // b)


# ── making and picking ───────────────────────────────────────────────

@aop('EyeLike')
def _eyelike(a, x): return np.eye(x.shape[0], x.shape[1], k=a.get('k', 0), dtype=_NAME[a['dtype']] if 'dtype' in a else str(x.dtype))


@aop('Det')
def _det(a, x): return np.asarray(np.linalg.det(x.astype('float64'))).astype(x.dtype)


@aop('Compress')
def _compress(a, x, cond):
    c = cond.astype('bool').reshape(-1)
    if 'axis' not in a: return x.reshape(-1)[:c.shape[0]][c]
    ax = a['axis'] % x.ndim; idx = np.nonzero(c)[0]
    return np.take(x, idx, axis=ax)


@aop('ReverseSequence')
def _revseq(a, x, lens):
    b, t = a.get('batch_axis', 1), a.get('time_axis', 0); y = x.copy()
    for i, n in enumerate(_ints(lens)):
        src = [slice(None)] * x.ndim; dst = [slice(None)] * x.ndim
        src[b] = dst[b] = i; dst[t] = slice(0, n); src[t] = slice(n - 1, None, -1) if n else slice(0, 0)
        y[tuple(dst)] = x[tuple(src)]
    return y


@aop('Unique')
def _unique(a, x):
    ordered = a.get('sorted', 1)
    if 'axis' in a:
        ax = a['axis'] % x.ndim; rows = np.moveaxis(x, ax, 0); keys = [tuple(r.reshape(-1).tolist()) for r in rows]
    else:
        ax = None; keys = x.reshape(-1).tolist()
    first, inverse, order = {}, [], []
    for i, k in enumerate(keys):
        if k not in first: first[k] = i; order.append(k)
    if ordered: order = sorted(order)
    at = {k: j for j, k in enumerate(order)}; counts = [0] * len(order)
    for k in keys: inverse.append(at[k]); counts[at[k]] += 1
    idx = np.asarray([first[k] for k in order], dtype='int64')
    y = x.reshape(-1)[idx] if ax is None else np.take(x, idx, axis=ax)
    return y, idx, np.asarray(inverse, dtype='int64'), np.asarray(counts, dtype='int64')


@aop('CenterCropPad')
def _ccp(a, x, shape):
    axes = [ax % x.ndim for ax in a.get('axes', range(x.ndim))]
    for ax, want in zip(axes, _ints(shape)):
        have = x.shape[ax]
        if want < have:
            lo = (have - want) // 2; x = np.take(x, np.arange(lo, lo + want), axis=ax)
        elif want > have:
            lo = (want - have) // 2; pad = [(0, 0)] * x.ndim; pad[ax] = (lo, want - have - lo); x = np.pad(x, pad)
    return x


def _upsample(a, x, scales=None):
    s = scales if scales is not None else vp.tensor(np.asarray(a['scales'], dtype='float32'))
    return R._OPS['Resize']({'mode': a.get('mode', 'nearest'), 'coordinate_transformation_mode': 'asymmetric', 'nearest_mode': 'floor', '_opset': 13, '_outs': 1}, x, None, s)


R._OPS['Upsample'] = _upsample


# ── windows and transforms ───────────────────────────────────────────────

def _window(a, size, terms):
    n = int(_num(size)); m = n if a.get('periodic', 1) else n - 1; k = np.arange(n, dtype='float64')
    w = sum(c * np.cos(2 * math.pi * j * k / max(m, 1)) for j, c in enumerate(terms))
    return w.astype(_NAME[a.get('output_datatype', 1)])


@aop('HannWindow')
def _hann(a, n): return _window(a, n, (0.5, -0.5))
@aop('HammingWindow')
def _hamming(a, n): return _window(a, n, (25 / 46, -21 / 46))
@aop('BlackmanWindow')
def _blackman(a, n): return _window(a, n, (0.42, -0.5, 0.08))


def _as_complex(x): return x[..., 0] + 1j * x[..., 1] if x.shape[-1] == 2 else x[..., 0].astype('complex128')
def _as_pairs(z, dtype): return np.stack([np.real(z), np.imag(z)], axis=-1).astype(dtype)


@aop('DFT')
def _dft(a, x, length=None, axis=None):
    ax = int(_num(axis, a.get('axis', 1 if a.get('_opset', 20) < 20 else -2))); ax = ax % x.ndim if ax >= 0 else ax % x.ndim
    z = _as_complex(x); n = None if length is None else int(_num(length)); inv, one = a.get('inverse', 0), a.get('onesided', 0)
    if inv: r = np.fft.irfft(z, n=n, axis=ax) if one else np.fft.ifft(z, n=n, axis=ax)
    else:
        r = np.fft.fft(z, n=n, axis=ax)
        if one: r = np.take(r, np.arange(r.shape[ax] // 2 + 1), axis=ax)
    return np.expand_dims(np.real(r), -1).astype(x.dtype) if inv and one else _as_pairs(r, x.dtype)


@aop('STFT')
def _stft(a, signal, step, window=None, length=None):
    z = _as_complex(signal); hop = int(_num(step)); n = int(_num(length)) if length is not None else window.shape[0]
    w = np.ones(n) if window is None else window.astype('float64'); frames = 1 + (z.shape[1] - n) // hop
    out = np.stack([np.fft.fft(z[:, i * hop:i * hop + n] * w, axis=1) for i in range(frames)], axis=1)
    if a.get('onesided', 1): out = out[:, :, :n // 2 + 1]
    return _as_pairs(out, signal.dtype)


@aop('MelWeightMatrix')
def _mel(a, num_mel, dft_length, rate, lo, hi):
    m, n, sr, lo, hi = int(_num(num_mel)), int(_num(dft_length)), int(_num(rate)), float(_num(lo)), float(_num(hi))
    bins = n // 2 + 1; mel = lambda f: 2595.0 * math.log10(1.0 + f / 700.0)        # noqa: E731
    pts = [mel(lo) + (mel(hi) - mel(lo)) * i / (m + 2) for i in range(m + 2)]      # m + 2 steps, as ONNX defines it
    edges = [int(((n + 1) * (700.0 * (10.0 ** (p / 2595.0) - 1.0))) // sr) for p in pts]
    out = np.zeros((bins, m))
    for i in range(m):
        lower, center, upper = edges[i], edges[i + 1], edges[i + 2]
        if center == lower: out[center, i] = 1.0
        else:
            for j in range(lower, center + 1): out[j, i] = (j - lower) / (center - lower)
        for j in range(center, upper): out[j, i] = (upper - j) / (upper - center)
    return out.astype(_NAME[a.get('output_datatype', 1)])


# ── random numbers (their own streams: the values are not ONNX Runtime's) ──────────────

def _rng(a): return np.random.default_rng(int(a['seed']) if 'seed' in a else None)


@aop('RandomNormal')
def _rnormal(a): return (_rng(a).standard_normal(tuple(a['shape'])) * a.get('scale', 1.0) + a.get('mean', 0.0)).astype(_NAME[a.get('dtype', 1)])
@aop('RandomNormalLike')
def _rnormal_like(a, x): return (_rng(a).standard_normal(tuple(x.shape)) * a.get('scale', 1.0) + a.get('mean', 0.0)).astype(_NAME[a['dtype']] if 'dtype' in a else str(x.dtype))
@aop('RandomUniform')
def _runiform(a): return _rng(a).uniform(a.get('low', 0.0), a.get('high', 1.0), tuple(a['shape'])).astype(_NAME[a.get('dtype', 1)])
@aop('RandomUniformLike')
def _runiform_like(a, x): return _rng(a).uniform(a.get('low', 0.0), a.get('high', 1.0), tuple(x.shape)).astype(_NAME[a['dtype']] if 'dtype' in a else str(x.dtype))
@aop('Bernoulli')
def _bernoulli(a, x): return (_rng(a).uniform(0.0, 1.0, tuple(x.shape)) < x).astype(_NAME[a['dtype']] if 'dtype' in a else str(x.dtype))


@aop('Multinomial')
def _multinomial(a, x):
    n = a.get('sample_size', 1); p = np.exp(x.astype('float64') - np.max(x, axis=1, keepdims=True)); c = np.cumsum(p / np.sum(p, axis=1, keepdims=True), axis=1)
    u = _rng(a).uniform(0.0, 1.0, (x.shape[0], n))
    return np.minimum(np.sum(u[:, :, None] > c[:, None, :], axis=2), x.shape[1] - 1).astype(_NAME[a.get('dtype', 6)])


# ── quantized models ───────────────────────────────────────────────

def _per_axis(v, x, axis):
    v = np.asarray(v)
    return v.reshape([-1 if i == axis % x.ndim else 1 for i in range(x.ndim)]) if v.ndim == 1 and v.shape[0] > 1 else v.reshape(-1)[0]


def _range_of(dtype): i = np.iinfo(dtype); return i.min, i.max
def _rint(v): return np.round(v)                                    # halves go to the even number, as ONNX asks


def _quantize(x, scale, zero, axis=1, dtype=None):
    dtype = dtype or (str(zero.dtype) if zero is not None else 'uint8'); lo, hi = _range_of(dtype)
    z = 0 if zero is None else _per_axis(zero.astype('int64'), x, axis)
    return np.clip(_rint(x.astype('float64') / _per_axis(scale.astype('float64'), x, axis)) + z, lo, hi).astype(dtype)


def _dequantize(x, scale, zero, axis=1):
    z = 0 if zero is None else _per_axis(zero.astype('int64'), x, axis)
    return ((x.astype('int64') - z) * _per_axis(scale.astype('float64'), x, axis)).astype(str(scale.dtype))


@aop('QuantizeLinear')
def _ql(a, x, scale, zero=None): return _quantize(x, scale, zero, a.get('axis', 1), _NAME[a['output_dtype']] if a.get('output_dtype') else None)
@aop('DequantizeLinear')
def _dql(a, x, scale, zero=None): return _dequantize(x, scale, zero, a.get('axis', 1))


@aop('DynamicQuantizeLinear')
def _dynq(a, x):
    lo, hi = min(0.0, float(np.min(x))), max(0.0, float(np.max(x))); scale = (hi - lo) / 255.0 or 1.0
    zero = int(np.clip(_rint(np.asarray(-lo / scale)), 0, 255))
    y = np.clip(_rint(x.astype('float64') / scale) + zero, 0, 255).astype('uint8')
    return y, np.asarray(scale, dtype='float32'), np.asarray(zero, dtype='uint8')


@aop('MatMulInteger')
def _mmi(a, x, y, xz=None, yz=None):
    x = x.astype('int64') - (0 if xz is None else (xz.astype('int64').reshape(-1, 1) if xz.ndim == 1 and xz.shape[0] > 1 else xz.astype('int64')))
    y = y.astype('int64') - (0 if yz is None else yz.astype('int64'))
    return np.matmul(x, y).astype('int32')


def _conv_f(a, x, w, b=None):
    r = R._OPS['Conv']({**a, '_outs': 1}, vp.tensor(x), vp.tensor(w), *(() if b is None else (vp.tensor(b),)))
    return np.asarray(r._cpu_data())


@aop('ConvInteger')
def _convi(a, x, w, xz=None, wz=None):
    x = x.astype('float64') - (0 if xz is None else float(_num(xz)))
    w = w.astype('float64') - (0 if wz is None else (wz.astype('float64').reshape(-1, *[1] * (w.ndim - 1)) if wz.ndim == 1 and wz.shape[0] > 1 else float(_num(wz))))
    return _rint(_conv_f(a, x, w)).astype('int32')


@aop('QLinearMatMul')
def _qmm(a, x, xs, xz, y, ys, yz, os_, oz):
    r = np.matmul(x.astype('int64') - xz.astype('int64'), y.astype('int64') - yz.astype('int64')).astype('float64') * (float(_num(xs)) * float(_num(ys)) / float(_num(os_)))
    lo, hi = _range_of(str(oz.dtype)); return np.clip(_rint(r) + int(_num(oz)), lo, hi).astype(str(oz.dtype))


@aop('QLinearConv')
def _qconv(a, x, xs, xz, w, ws, wz, os_, oz, b=None):
    wf = w.astype('float64') - (wz.astype('float64').reshape(-1, *[1] * (w.ndim - 1)) if wz.ndim == 1 and wz.shape[0] > 1 else float(_num(wz)))
    r = _conv_f(a, x.astype('float64') - float(_num(xz)), wf, None if b is None else b.astype('float64'))
    m = float(_num(xs)) * ws.astype('float64').reshape([1, -1] + [1] * (r.ndim - 2)) / float(_num(os_))
    lo, hi = _range_of(str(oz.dtype)); return np.clip(_rint(r * m) + int(_num(oz)), lo, hi).astype(str(oz.dtype))


# ── detection ────────────────────────────────────────────────────

@aop('NonMaxSuppression')
def _nms(a, boxes, scores, most=None, iou=None, least=None):
    most = int(_num(most, 0)); iou = float(_num(iou, 0.0)); least = None if least is None else float(_num(least)); out = []
    if most == 0: return np.zeros((0, 3), dtype='int64')
    for n in range(boxes.shape[0]):
        b = boxes[n].astype('float64')
        if a.get('center_point_box', 0): x1, y1, x2, y2 = b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2
        else: y1, x1, y2, x2 = np.minimum(b[:, 0], b[:, 2]), np.minimum(b[:, 1], b[:, 3]), np.maximum(b[:, 0], b[:, 2]), np.maximum(b[:, 1], b[:, 3])
        area = ((x2 - x1) * (y2 - y1)).tolist(); x1, y1, x2, y2 = x1.tolist(), y1.tolist(), x2.tolist(), y2.tolist()
        for c in range(scores.shape[1]):
            s = scores[n, c].tolist(); order = sorted((i for i in range(len(s)) if least is None or s[i] > least), key=lambda i: -s[i]); kept = []
            for i in order:
                if len(kept) >= most: break
                ok = True
                for j in kept:
                    w = min(x2[i], x2[j]) - max(x1[i], x1[j]); h = min(y2[i], y2[j]) - max(y1[i], y1[j])
                    inter = w * h if w > 0 and h > 0 else 0.0; union = area[i] + area[j] - inter
                    if union > 0 and inter / union > iou: ok = False; break
                if ok: kept.append(i)
            out += [[n, c, i] for i in kept]
    return np.asarray(out, dtype='int64').reshape(-1, 3)


@aop('RoiAlign')
def _roi_align(a, x, rois, batch):
    oh, ow, ratio, scale = a.get('output_height', 1), a.get('output_width', 1), a.get('sampling_ratio', 0), a.get('spatial_scale', 1.0)
    off = 0.5 if a.get('coordinate_transformation_mode', 'half_pixel') == 'half_pixel' else 0.0; is_max = a.get('mode', 'avg') == 'max'
    c, h, w = x.shape[1:]; out = np.zeros((rois.shape[0], c, oh, ow)); xs = x.astype('float64')
    for r, (roi, bi) in enumerate(zip(rois.astype('float64').tolist(), _ints(batch))):
        x1, y1, x2, y2 = [v * scale - off for v in roi]; rw, rh = x2 - x1, y2 - y1
        if not off: rw, rh = max(rw, 1.0), max(rh, 1.0)
        bw, bh = rw / ow, rh / oh; gy = ratio or math.ceil(rh / oh); gx = ratio or math.ceil(rw / ow); img = xs[bi]
        for py in range(oh):
            for px in range(ow):
                vals = []
                for iy in range(gy):
                    yy = y1 + py * bh + (iy + 0.5) * bh / gy
                    for ix in range(gx):
                        xx = x1 + px * bw + (ix + 0.5) * bw / gx
                        if yy < -1.0 or yy > h or xx < -1.0 or xx > w: vals.append(np.zeros((c,))); continue
                        y, xq = max(yy, 0.0), max(xx, 0.0); y0, x0 = int(y), int(xq)
                        if y0 >= h - 1: y0 = ya = h - 1; y = float(y0)
                        else: ya = y0 + 1
                        if x0 >= w - 1: x0 = xa = w - 1; xq = float(x0)
                        else: xa = x0 + 1
                        ly, lx = y - y0, xq - x0; hy, hx = 1.0 - ly, 1.0 - lx
                        parts = [hy * hx * img[:, y0, x0], hy * lx * img[:, y0, xa], ly * hx * img[:, ya, x0], ly * lx * img[:, ya, xa]]
                        vals.append(np.max(np.stack(parts), axis=0) if is_max else parts[0] + parts[1] + parts[2] + parts[3])
                stacked = np.stack(vals); out[r, :, py, px] = np.max(stacked, axis=0) if is_max else np.mean(stacked, axis=0)
    return out.astype(x.dtype)


def _grid_sample(a, x, grid):
    mode = {'bilinear': 'bilinear', 'linear': 'bilinear', 'nearest': 'nearest', 'bicubic': 'bicubic', 'cubic': 'bicubic'}[a.get('mode', 'linear' if a.get('_opset', 20) >= 20 else 'bilinear')]
    return F.grid_sample(x, grid, mode=mode, padding_mode=a.get('padding_mode', 'zeros'), align_corners=bool(a.get('align_corners', 0)))


def _affine_grid(a, theta, size): return F.affine_grid(theta, tuple(R._list(size)), align_corners=bool(a.get('align_corners', 0)))


R._OPS['GridSample'] = _grid_sample; R._OPS['AffineGrid'] = _affine_grid


@aop('Col2Im')
def _col2im(a, x, image, block):
    img, blk = _ints(image), _ints(block); nd = len(img)
    r = F.fold(vp.tensor(x), tuple(img), tuple(blk), dilation=tuple(a.get('dilations', [1] * nd)), padding=tuple(a.get('pads', [0] * 2 * nd)[:nd]), stride=tuple(a.get('strides', [1] * nd)))
    return np.asarray(r._cpu_data())


# ── losses ───────────────────────────────────────────────────────

def _nll(a, logp, target, weight=None):
    red, ignore = a.get('reduction', 'mean'), a.get('ignore_index'); c = logp.shape[1]
    t = target.astype('int64'); keep = np.ones(t.shape, dtype='bool') if ignore is None else t != ignore
    safe = np.where(keep, t, 0); picked = np.take_along_axis(np.moveaxis(logp.astype('float64'), 1, -1), np.expand_dims(safe, -1), axis=-1)[..., 0]
    w = np.ones((c,)) if weight is None else weight.astype('float64'); wt = np.where(keep, w[safe], 0.0); loss = -picked * wt
    if red == 'none': return loss.astype(logp.dtype)
    if red == 'sum': return np.asarray(np.sum(loss)).astype(logp.dtype)
    total = float(np.sum(wt))
    return np.asarray(float(np.sum(loss)) / total if total else float('nan')).astype(logp.dtype)


@aop('NegativeLogLikelihoodLoss')
def _nll_op(a, x, target, weight=None): return _nll(a, x, target, weight)


@aop('SoftmaxCrossEntropyLoss')
def _sce(a, scores, target, weight=None):
    z = scores.astype('float64'); m = np.max(z, axis=1, keepdims=True); logp = z - m - np.log(np.sum(np.exp(z - m), axis=1, keepdims=True))
    loss = _nll(a, logp.astype(scores.dtype), target, weight)
    return (loss, logp.astype(scores.dtype)) if a.get('_outs', 1) > 1 else loss


# ── sequences and optional values ──────────────────────────────────────────

def _seq(f):
    return lambda a, *x: f(a, *x)


R._OPS['SequenceConstruct'] = lambda a, *x: R.Sequence(x)
R._OPS['SequenceEmpty'] = lambda a: R.Sequence()
R._OPS['SequenceLength'] = lambda a, s: vp.tensor(len(s), dtype='int64')
R._OPS['SequenceAt'] = lambda a, s, i: s[int(i.item())]
R._OPS['SequenceInsert'] = lambda a, s, t, i=None: R.Sequence(s + [t]) if i is None else (lambda k: R.Sequence(s[:k] + [t] + s[k:]))(int(i.item()) % (len(s) + 1) if int(i.item()) < 0 else int(i.item()))
R._OPS['SequenceErase'] = lambda a, s, i=None: R.Sequence(s[:-1]) if i is None else (lambda k: R.Sequence(s[:k] + s[k + 1:]))(int(i.item()) % len(s))
R._OPS['ConcatFromSequence'] = lambda a, s: vp.stack(s, a['axis']) if a.get('new_axis', 0) else vp.cat(s, a['axis'])
R._OPS['Optional'] = lambda a, x=None: _Nothing() if x is None else x
R._OPS['OptionalHasElement'] = lambda a, x=None: vp.tensor(x is not None and not isinstance(x, _Nothing), dtype='bool')


def _optional_get(a, x=None):
    if x is None or isinstance(x, _Nothing): raise ValueError('the optional value is empty')
    return x


R._OPS['OptionalGetElement'] = _optional_get


def _split_to_sequence(a, x, split=None):
    ax = a.get('axis', 0) % x.ndim; n = x.shape[ax]
    if split is None: sizes, squeeze = [1] * n, not a.get('keepdims', 1)
    elif split.ndim == 0: k = int(split.item()); sizes, squeeze = [k] * (n // k) + ([n % k] if n % k else []), False
    else: sizes, squeeze = R._list(split), False
    out, at = R.Sequence(), 0
    for k in sizes:
        piece = x.narrow(ax, at, k); at += k
        out.append(piece.squeeze(ax) if squeeze else piece)
    return out


R._OPS['SplitToSequence'] = _split_to_sequence


# ── ai.onnx.ml: what scikit-learn models are exported with ──────────────────────────

def ml(*names):
    def add(f):
        def g(a, *x):
            r = f(a, *[_arr(t) for t in x])
            return tuple(_ten(v) for v in r) if isinstance(r, tuple) else _ten(r)
        for n in names: R._OPS['ai.onnx.ml.' + n] = g
        return f
    return add


def _post(a, s):
    kind = a.get('post_transform', 'NONE')
    if kind == 'NONE': return s
    if kind == 'LOGISTIC': return 1.0 / (1.0 + np.exp(-s))
    if kind == 'SOFTMAX': e = np.exp(s - np.max(s, axis=1, keepdims=True)); return e / np.sum(e, axis=1, keepdims=True)
    if kind == 'SOFTMAX_ZERO':
        e = np.where(s == 0, 0.0, np.exp(s - np.max(s, axis=1, keepdims=True))); t = np.sum(e, axis=1, keepdims=True); return e / np.where(t == 0, 1.0, t)
    if kind == 'PROBIT': return math.sqrt(2.0) * _erfinv(2.0 * s - 1.0)
    raise NotImplementedError('post_transform ' + kind)


def _erfinv(y):
    x = np.zeros_like(y)
    for _ in range(60): x = x - (np.asarray(vp.erf(vp.tensor(x))._cpu_data()) - y) / (2.0 / math.sqrt(math.pi) * np.exp(-x * x))
    return x


def _labels(a, picks):
    if 'classlabels_ints' in a: return np.asarray(a['classlabels_ints'], dtype='int64')[picks]
    if 'classlabels_int64s' in a: return np.asarray(a['classlabels_int64s'], dtype='int64')[picks]
    raise NotImplementedError('class labels that are strings')


@ml('Scaler')
def _scaler(a, x):
    off, sc = np.asarray(a.get('offset', [0.0])), np.asarray(a.get('scale', [1.0]))
    return ((x.astype('float64') - off) * sc).astype('float32')


@ml('Normalizer')
def _normalizer(a, x):
    v = x.astype('float64'); kind = a.get('norm', 'MAX')
    n = np.max(v, axis=-1, keepdims=True) if kind == 'MAX' else np.sum(np.abs(v), axis=-1, keepdims=True) if kind == 'L1' else np.sqrt(np.sum(v * v, axis=-1, keepdims=True))
    return (v / np.where(n == 0, 1.0, n)).astype('float32')


@ml('Binarizer')
def _binarizer(a, x): return (x > a.get('threshold', 0.0)).astype(x.dtype)


@ml('Imputer')
def _imputer(a, x):
    if x.dtype.kind == 'f':
        v, miss = np.asarray(a['imputed_value_floats'], dtype=str(x.dtype)), a.get('replaced_value_float', 0.0)
        return np.where(np.isnan(x) if miss != miss else x == miss, v, x).astype(x.dtype)
    return np.where(x == a.get('replaced_value_int64', 0), np.asarray(a['imputed_value_int64s'], dtype=str(x.dtype)), x).astype(x.dtype)


@ml('ArrayFeatureExtractor')
def _afe(a, x, i): return np.take(x, i.astype('int64').reshape(-1), axis=-1) if x.ndim > 1 else x[i.astype('int64').reshape(-1)].reshape(1, -1)


@ml('LinearRegressor')
def _linreg(a, x):
    t = a.get('targets', 1); w = np.asarray(a['coefficients'], dtype='float64').reshape(t, -1)
    return _post(a, x.astype('float64').reshape(x.shape[0] if x.ndim > 1 else 1, -1) @ w.T + np.asarray(a.get('intercepts', [0.0] * t))).astype('float32')


@ml('LinearClassifier')
def _lincls(a, x):
    b = np.asarray(a.get('intercepts', [0.0]), dtype='float64'); w = np.asarray(a['coefficients'], dtype='float64').reshape(b.shape[0], -1)
    s = x.astype('float64').reshape(x.shape[0] if x.ndim > 1 else 1, -1) @ w.T + b; n = len(a.get('classlabels_ints', a.get('classlabels_int64s', [])))
    if s.shape[1] == 1 and n == 2:                                  # one score for a two-class model
        s = _post(a, s); s = np.concatenate([1.0 - s if a.get('post_transform', 'NONE') == 'LOGISTIC' else -s, s], axis=1)
    else: s = _post(a, s)
    return _labels(a, np.argmax(s, axis=1)), s.astype('float32')


def _trees(a, prefix, x):
    """The summed (or averaged) leaf values of every tree for every row: {target or class: column}"""
    ids = a['nodes_treeids']; nid = a['nodes_nodeids']; at = {(t, n): i for i, (t, n) in enumerate(zip(ids, nid))}
    feat, val, mode = a['nodes_featureids'], a['nodes_values'], a['nodes_modes']; yes, no = a['nodes_truenodeids'], a['nodes_falsenodeids']
    miss = a.get('nodes_missing_value_tracks_true', [0] * len(ids))
    leaves = {}
    for t, n, k, w in zip(a[prefix + '_treeids'], a[prefix + '_nodeids'], a[prefix + '_ids'], a[prefix + '_weights']): leaves.setdefault((t, n), []).append((k, w))
    width = 1 + max(a[prefix + '_ids']); rows = x.astype('float64').reshape(x.shape[0] if x.ndim > 1 else 1, -1).tolist(); out = np.zeros((len(rows), width))
    how = a.get('aggregate_function', 'SUM'); trees = sorted(set(ids))
    if how in ('MIN', 'MAX'): out[...] = float('inf') if how == 'MIN' else -float('inf')
    for r, row in enumerate(rows):
        acc = out[r].tolist()
        for t in trees:
            i = at[(t, 0)] if (t, 0) in at else min(v for (tt, _), v in at.items() if tt == t)
            while mode[i] != 'LEAF':
                v, c, m = row[feat[i]], val[i], mode[i]
                if v != v: go = bool(miss[i])
                else: go = v <= c if m == 'BRANCH_LEQ' else v < c if m == 'BRANCH_LT' else v >= c if m == 'BRANCH_GTE' else v > c if m == 'BRANCH_GT' else v == c if m == 'BRANCH_EQ' else v != c
                i = at[(t, yes[i] if go else no[i])]
            for k, w in leaves.get((t, nid[i]), ()):
                acc[k] = min(acc[k], w) if how == 'MIN' else max(acc[k], w) if how == 'MAX' else acc[k] + w
        out[r] = acc
    if how == 'AVERAGE': out = out / len(trees)
    return out


@ml('TreeEnsembleRegressor')
def _tree_reg(a, x):
    s = _trees(a, 'target', x); t = a.get('n_targets', s.shape[1])
    return _post(a, s[:, :t] + np.asarray(a.get('base_values', [0.0] * t))).astype('float32')


@ml('TreeEnsembleClassifier')
def _tree_cls(a, x):
    s = _trees(a, 'class', x); n = len(a.get('classlabels_int64s', a.get('classlabels_ints', [])))
    if 'base_values' in a: s = s + np.asarray(a['base_values'])[:s.shape[1]]
    if s.shape[1] == 1 and n == 2:
        p = _post(a, s) if a.get('post_transform', 'NONE') != 'NONE' else s
        s = np.concatenate([1.0 - p, p], axis=1)
    else: s = _post(a, s[:, :n] if n else s)
    return _labels(a, np.argmax(s, axis=1)), s.astype('float32')


@ml('SVMRegressor')
def _svr(a, x):
    v = x.astype('float64').reshape(x.shape[0] if x.ndim > 1 else 1, -1); coef = np.asarray(a['coefficients'], dtype='float64'); rho = a.get('rho', [0.0])[0]
    if a.get('n_supports', 0):
        sv = np.asarray(a['support_vectors'], dtype='float64').reshape(a['n_supports'], -1); s = _kernel(a, v, sv) @ coef + rho
    else: s = v @ coef + rho
    return s.reshape(-1, 1).astype('float32')


def _kernel(a, x, sv):
    kind = a.get('kernel_type', 'LINEAR'); g, c0, d = (list(a.get('kernel_params', [])) + [0.0, 0.0, 3.0])[:3] if a.get('kernel_params') else (0.0, 0.0, 3.0)
    if kind == 'LINEAR': return x @ sv.T
    if kind == 'POLY': return (g * (x @ sv.T) + c0) ** d
    if kind == 'SIGMOID': return np.tanh(g * (x @ sv.T) + c0)
    return np.exp(-g * (np.sum(x * x, axis=1, keepdims=True) - 2.0 * (x @ sv.T) + np.sum(sv * sv, axis=1)))


@ml('OneHotEncoder')
def _ohe(a, x):
    cats = np.asarray(a['cats_int64s'], dtype='int64'); hit = np.expand_dims(x.astype('int64'), -1) == cats
    if not a.get('zeros', 1) and not bool(np.all(np.any(hit, axis=-1))): raise ValueError('OneHotEncoder met a value that is not one of its categories')
    return hit.astype('float32')


@ml('LabelEncoder')
def _label_encoder(a, x):
    for kin, kout, dt in (('keys_int64s', 'values_int64s', 'int64'), ('keys_int64s', 'values_floats', 'float32'), ('keys_floats', 'values_int64s', 'int64'), ('keys_floats', 'values_floats', 'float32')):
        if kin in a and kout in a:
            table = dict(zip(a[kin], a[kout])); default = a.get('default_int64', -1) if dt == 'int64' else a.get('default_float', -0.0)
            return np.asarray([table.get(v, default) for v in x.reshape(-1).tolist()], dtype=dt).reshape(x.shape)
    raise NotImplementedError('LabelEncoder with strings')


@ml('FeatureVectorizer')
def _fv(a, *x): return np.concatenate([v.astype('float32').reshape(v.shape[0] if v.ndim > 1 else 1, -1) for v in x], axis=1)
