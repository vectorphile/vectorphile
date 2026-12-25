"""N-dimensional image processing — pure vectorphile, no scipy.

All functions operate on vectorphile Tensors and use only VP's own NDArray.
"""
from __future__ import annotations
import math
import struct
import array as _array
from typing import Union, Tuple, Optional
from vectorphile.core.tensor import Tensor
from vectorphile._core.ndarray import array as _nd, NDArray as _NDArray

# C fast path for separable 2D convolution + rank filters
try:
    import vectorphile._core._vp_core as _C
    _conv2d_sep = getattr(_C, 'conv2d_sep_axis_f32', None)
    _sep_conv_2d_f32 = getattr(_C, 'sep_conv_2d_f32', None)
    _sep_conv_2d_asym_f32 = getattr(_C, 'sep_conv_2d_asym_f32', None)
    _median_filter_2d_f32 = getattr(_C, 'median_filter_2d_f32', None)
    _maximum_filter_2d_f32 = getattr(_C, 'maximum_filter_2d_f32', None)
    _uniform_filter_2d_f32 = getattr(_C, 'uniform_filter_2d_f32', None)
except Exception:
    _conv2d_sep = None
    _sep_conv_2d_f32 = None
    _sep_conv_2d_asym_f32 = None
    _median_filter_2d_f32 = None
    _maximum_filter_2d_f32 = None
    _uniform_filter_2d_f32 = None

_MODE_MAP = {'reflect': 0, 'constant': 1, 'nearest': 2, 'wrap': 2}


def _flat(t):
    if isinstance(t, Tensor):
        d = t._data
    else:
        d = t
    return list(d.to_flat_list() if hasattr(d, 'to_flat_list') else d)


def _make(vals, shape):
    nd = _nd(vals, dtype='float32')
    nd = nd.reshape(shape)
    return Tensor(nd)


def _shape(t):
    if isinstance(t, Tensor):
        return t._data.shape
    return t.shape


def _get_buf(t):
    """Get raw buffer from Tensor._data._buf — returns any buffer-protocol object (no copy)."""
    nd = t._data if isinstance(t, Tensor) else t
    buf = nd._get_buf() if hasattr(nd, '_get_buf') else nd._buf
    return buf  # array.array/bytearray/memoryview all support buffer protocol


def _make_from_buf(buf, shape):
    """Create Tensor from a bytearray buffer and shape."""
    n = 1
    for s in shape:
        n *= s
    floats = struct.unpack(f'{n}f', bytes(buf[:n * 4]))
    return _make(list(floats), shape)


def _kernel_to_buf(kernel):
    """Convert list of floats to bytearray of float32."""
    return bytearray(struct.pack(f'{len(kernel)}f', *kernel))


# ── Gaussian kernel ───────────────────────────────────────────────────────────

def _gaussian_kernel_1d(sigma: float, radius: int) -> list:
    """Return 1D Gaussian kernel values (unnormalized sum to 1)."""
    k = [math.exp(-0.5 * (i ** 2) / (sigma ** 2)) for i in range(-radius, radius + 1)]
    s = sum(k)
    return [v / s for v in k]


def _compute_strides(shape):
    strides = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        strides[i] = strides[i + 1] * shape[i + 1]
    return strides


def _make_from_array_buf(arr_buf, shape):
    """Create Tensor directly from array.array('f') buffer."""
    strides = tuple(_compute_strides(shape))
    nd = _NDArray(arr_buf, tuple(shape), strides, 'float32', 0, True)
    return Tensor(nd)


def _fast_convolve_axis(t, kernel, axis, mode, cval):
    """Convolve tensor along a single axis using C kernel when possible."""
    shape = _shape(t)
    ndim = len(shape)
    mode_int = _MODE_MAP.get(mode, 0)

    if _conv2d_sep is not None:
        try:
            src_buf = _get_buf(t)
            if src_buf is None:
                raise ValueError("no buf")

            # Flatten shape to 2D: treat as (H, W)
            if ndim == 1:
                H, W = 1, shape[0]
                c_axis = 1
            elif ndim == 2:
                H, W = shape[0], shape[1]
                c_axis = axis
            else:
                W = shape[-1]
                H = 1
                for s in shape[:-1]:
                    H *= s
                c_axis = 1 if axis == ndim - 1 else 0

            K = len(kernel)
            ker_buf = _kernel_to_buf(kernel)
            dst_buf = bytearray(H * W * 4)

            _conv2d_sep(src_buf, dst_buf, H, W, K, ker_buf, c_axis, mode_int)

            # Build output array.array('f') from dst_buf (no bytes() copy needed)
            out_arr = _array.array('f')
            out_arr.frombytes(dst_buf)
            return _make_from_array_buf(out_arr, shape)
        except Exception:
            pass

    # Fallback to pure Python
    return _convolve_axis(t, kernel, axis, mode, cval)


def _convolve_axis(t: Tensor, kernel: list, axis: int, mode: str, cval: float) -> Tensor:
    """Convolve tensor along a single axis with a 1D kernel (pure Python fallback)."""
    shape = _shape(t)
    flat = _flat(t)
    ndim = len(shape)
    radius = len(kernel) // 2
    n = shape[axis]

    strides = [1] * ndim
    for i in range(ndim - 2, -1, -1):
        strides[i] = strides[i + 1] * shape[i + 1]

    out = []
    total = 1
    for s in shape:
        total *= s

    def get_val(indices):
        idx = indices[axis]
        if idx < 0 or idx >= n:
            if mode == 'constant':
                return cval
            elif mode == 'reflect':
                if idx < 0:
                    idx = -idx
                else:
                    idx = 2 * n - idx - 2
                idx = max(0, min(n - 1, idx))
            elif mode == 'nearest':
                idx = max(0, min(n - 1, idx))
            elif mode == 'wrap':
                idx = idx % n
            else:
                idx = max(0, min(n - 1, idx))
        new_indices = list(indices)
        new_indices[axis] = idx
        pos = sum(new_indices[i] * strides[i] for i in range(ndim))
        return flat[pos]

    for linear in range(total):
        rem = linear
        indices = []
        for s in reversed(shape):
            indices.append(rem % s)
            rem //= s
        indices.reverse()
        val = sum(kernel[k] * get_val([*indices[:axis], indices[axis] + (k - radius), *indices[axis+1:]]) for k in range(len(kernel)))
        out.append(val)

    return _make(out, shape)


def gaussian_filter(input: Tensor, sigma: float, order: int = 0,
                    mode: str = 'reflect', cval: float = 0.0, truncate: float = 4.0) -> Tensor:
    """Apply Gaussian filter to an N-D Tensor (pure VP)."""
    shape = _shape(input)
    ndim = len(shape)
    radius = int(truncate * sigma + 0.5)
    kernel = _gaussian_kernel_1d(sigma, radius)
    if ndim == 2 and _sep_conv_2d_f32 is not None:
        try:
            H, W = shape
            buf = _get_buf(input)
            if buf is not None:
                K = len(kernel)
                ker_buf = _array.array('f', kernel)
                mode_int = _MODE_MAP.get(mode, 0)
                out_ba = _sep_conv_2d_f32(buf, H, W, ker_buf, K, mode_int)
                out_arr = _array.array('f'); out_arr.frombytes(out_ba)
                return _make_from_array_buf(out_arr, shape)
        except Exception:
            pass
    result = input
    for axis in range(ndim):
        result = _fast_convolve_axis(result, kernel, axis, mode, cval)
    return result


def gaussian_filter1d(input: Tensor, sigma: float, axis: int = -1,
                      order: int = 0, mode: str = 'reflect',
                      cval: float = 0.0, truncate: float = 4.0) -> Tensor:
    """Apply 1D Gaussian filter along one axis."""
    shape = _shape(input)
    ndim = len(shape)
    if axis < 0:
        axis = ndim + axis
    radius = int(truncate * sigma + 0.5)
    kernel = _gaussian_kernel_1d(sigma, radius)
    return _fast_convolve_axis(input, kernel, axis, mode, cval)


def uniform_filter(input: Tensor, size: int = 3, mode: str = 'reflect', cval: float = 0.0) -> Tensor:
    """Uniform (mean) filter over all axes — C sliding-window for 2D."""
    shape = _shape(input)
    ndim = len(shape)
    if ndim == 2 and _uniform_filter_2d_f32 is not None:
        try:
            H, W = shape
            buf = _get_buf(input)
            if buf is not None:
                mode_int = _MODE_MAP.get(mode, 0)
                out_ba = _uniform_filter_2d_f32(buf, H, W, size, mode_int)
                out_arr = _array.array('f'); out_arr.frombytes(out_ba)
                return _make_from_array_buf(out_arr, shape)
        except Exception:
            pass
    kernel = [1.0 / size] * size
    result = input
    for axis in range(ndim):
        result = _fast_convolve_axis(result, kernel, axis, mode, cval)
    return result


def uniform_filter1d(input: Tensor, size: int, axis: int = -1,
                     mode: str = 'reflect', cval: float = 0.0) -> Tensor:
    """Uniform filter along one axis."""
    shape = _shape(input)
    ndim = len(shape)
    if axis < 0:
        axis = ndim + axis
    kernel = [1.0 / size] * size
    return _fast_convolve_axis(input, kernel, axis, mode, cval)


def median_filter(input: Tensor, size: int = 3, mode: str = 'reflect', cval: float = 0.0) -> Tensor:
    """Median filter using C qsort kernel for 2D arrays."""
    import array as _ar
    shape = _shape(input)
    ndim = len(shape)
    if ndim == 2 and _median_filter_2d_f32 is not None:
        try:
            H, W = shape
            nd = input._data if isinstance(input, Tensor) else input
            buf = nd._get_buf() if hasattr(nd, '_get_buf') else nd._buf
            if buf is not None:
                out_ba = _median_filter_2d_f32(buf, H, W, size)
                fa = _ar.array('f'); fa.frombytes(out_ba)
                from vectorphile._core.ndarray import NDArray as _NDA, _c_strides, _DType
                nd_out = _NDA(fa, (H, W), _c_strides((H, W)), _DType('float32'))
                return Tensor(nd_out)
        except Exception:
            pass
    # Python fallback
    flat = _flat(input)
    radius = size // 2
    strides = [1] * ndim
    for i in range(ndim - 2, -1, -1):
        strides[i] = strides[i + 1] * shape[i + 1]
    total = 1
    for s in shape: total *= s
    out = []
    for linear in range(total):
        rem = linear; indices = []
        for s in reversed(shape): indices.append(rem % s); rem //= s
        indices.reverse()
        window = []; axis = ndim - 1; n = shape[axis]
        for k in range(-radius, radius + 1):
            idx = indices[axis] + k
            if idx < 0 or idx >= n:
                window.append(cval if mode == 'constant' else flat[linear])
            else:
                ni = list(indices); ni[axis] = idx
                pos = sum(ni[i] * strides[i] for i in range(ndim))
                window.append(flat[pos])
        window.sort(); out.append(window[len(window) // 2])
    return _make(out, shape)


def maximum_filter(input: Tensor, size: int = 3, mode: str = 'reflect', cval: float = 0.0) -> Tensor:
    """Maximum filter using C kernel for 2D arrays."""
    import array as _ar
    shape = _shape(input)
    ndim = len(shape)
    if ndim == 2 and _maximum_filter_2d_f32 is not None:
        try:
            H, W = shape
            nd = input._data if isinstance(input, Tensor) else input
            buf = nd._get_buf() if hasattr(nd, '_get_buf') else nd._buf
            if buf is not None:
                out_ba = _maximum_filter_2d_f32(buf, H, W, size)
                fa = _ar.array('f'); fa.frombytes(out_ba)
                from vectorphile._core.ndarray import NDArray as _NDA, _c_strides, _DType
                nd_out = _NDA(fa, (H, W), _c_strides((H, W)), _DType('float32'))
                return Tensor(nd_out)
        except Exception:
            pass
    # Python fallback
    flat = _flat(input)
    radius = size // 2
    strides = [1] * ndim
    for i in range(ndim - 2, -1, -1):
        strides[i] = strides[i + 1] * shape[i + 1]
    total = 1
    for s in shape: total *= s
    out = []
    for linear in range(total):
        rem = linear; indices = []
        for s in reversed(shape): indices.append(rem % s); rem //= s
        indices.reverse()
        best = None
        for axis in range(ndim):
            n = shape[axis]
            for k in range(-radius, radius + 1):
                idx = indices[axis] + k
                if idx < 0 or idx >= n:
                    v = cval if mode == 'constant' else flat[linear]
                else:
                    ni = list(indices); ni[axis] = idx
                    pos = sum(ni[i] * strides[i] for i in range(ndim))
                    v = flat[pos]
                if best is None or v > best: best = v
        out.append(best if best is not None else 0.0)
    return _make(out, shape)


def minimum_filter(input: Tensor, size: int = 3, mode: str = 'reflect', cval: float = 0.0) -> Tensor:
    """Minimum filter over a sliding window."""
    shape = _shape(input)
    ndim = len(shape)
    flat = _flat(input)
    radius = size // 2

    strides = [1] * ndim
    for i in range(ndim - 2, -1, -1):
        strides[i] = strides[i + 1] * shape[i + 1]

    total = 1
    for s in shape:
        total *= s

    out = []
    for linear in range(total):
        rem = linear
        indices = []
        for s in reversed(shape):
            indices.append(rem % s)
            rem //= s
        indices.reverse()
        best = None
        for axis in range(ndim):
            n = shape[axis]
            for k in range(-radius, radius + 1):
                idx = indices[axis] + k
                if idx < 0 or idx >= n:
                    v = cval if mode == 'constant' else flat[linear]
                else:
                    new_indices = list(indices)
                    new_indices[axis] = idx
                    pos = sum(new_indices[i] * strides[i] for i in range(ndim))
                    v = flat[pos]
                if best is None or v < best:
                    best = v
        out.append(best if best is not None else 0.0)

    return _make(out, shape)


def laplace(input: Tensor, mode: str = 'reflect', cval: float = 0.0) -> Tensor:
    """Laplace filter (sum of second derivatives along each axis)."""
    shape = _shape(input)
    ndim = len(shape)
    kernel = [1.0, -2.0, 1.0]
    result_nd = None
    for axis in range(ndim):
        contrib = _fast_convolve_axis(input, kernel, axis, mode, cval)
        contrib_nd = contrib._data if isinstance(contrib, Tensor) else contrib
        if result_nd is None:
            result_nd = contrib_nd
        else:
            result_nd = result_nd + contrib_nd
    return Tensor(result_nd)


def sobel(input: Tensor, axis: int = -1, mode: str = 'reflect', cval: float = 0.0) -> Tensor:
    """Sobel edge detection filter along one axis."""
    shape = _shape(input)
    ndim = len(shape)
    if axis < 0:
        axis = ndim + axis
    if ndim == 2 and _sep_conv_2d_asym_f32 is not None:
        try:
            H, W = shape
            buf = _get_buf(input)
            if buf is not None:
                mode_int = _MODE_MAP.get(mode, 0)
                _ar = _array
                if axis == 1:  # derivative along W (cols), smooth along H (rows)
                    kr = _ar.array('f', [-1.0, 0.0, 1.0])  # derivative along W
                    kc = _ar.array('f', [1.0, 2.0, 1.0])   # smooth along H
                else:           # axis=0: derivative along H, smooth along W
                    kr = _ar.array('f', [1.0, 2.0, 1.0])   # smooth along W
                    kc = _ar.array('f', [-1.0, 0.0, 1.0])  # derivative along H
                out_ba = _sep_conv_2d_asym_f32(buf, H, W, kr, 3, kc, 3, mode_int)
                out_arr = _ar.array('f'); out_arr.frombytes(out_ba)
                return _make_from_array_buf(out_arr, shape)
        except Exception:
            pass
    result = _fast_convolve_axis(input, [-1.0, 0.0, 1.0], axis, mode, cval)
    for ax in range(ndim):
        if ax != axis:
            result = _fast_convolve_axis(result, [1.0, 2.0, 1.0], ax, mode, cval)
    return result


def prewitt(input: Tensor, axis: int = -1, mode: str = 'reflect', cval: float = 0.0) -> Tensor:
    """Prewitt edge detection filter."""
    shape = _shape(input)
    ndim = len(shape)
    if axis < 0:
        axis = ndim + axis
    result = _fast_convolve_axis(input, [-1.0, 0.0, 1.0], axis, mode, cval)
    for ax in range(ndim):
        if ax != axis:
            result = _fast_convolve_axis(result, [1.0, 1.0, 1.0], ax, mode, cval)
    return result


def convolve(input: Tensor, weights: Tensor, mode: str = 'reflect', cval: float = 0.0) -> Tensor:
    """N-D convolution with arbitrary kernel tensor."""
    shape = _shape(input)
    kshape = _shape(weights)
    ndim = len(shape)
    flat_in = _flat(input)
    flat_k = _flat(weights)

    strides_in = [1] * ndim
    for i in range(ndim - 2, -1, -1):
        strides_in[i] = strides_in[i + 1] * shape[i + 1]

    total = 1
    for s in shape:
        total *= s

    radii = [ks // 2 for ks in kshape]
    strides_k = [1] * ndim
    for i in range(ndim - 2, -1, -1):
        strides_k[i] = strides_k[i + 1] * kshape[i + 1]

    out = []
    for linear in range(total):
        rem = linear
        indices = []
        for s in reversed(shape):
            indices.append(rem % s)
            rem //= s
        indices.reverse()
        val = 0.0
        import itertools
        for kidx in itertools.product(*[range(ks) for ks in kshape]):
            kpos = sum(kidx[i] * strides_k[i] for i in range(ndim))
            kw = flat_k[kpos]
            src = []
            valid = True
            for i in range(ndim):
                s_idx = indices[i] + kidx[i] - radii[i]
                n = shape[i]
                if s_idx < 0 or s_idx >= n:
                    if mode == 'constant':
                        val += kw * cval
                        valid = False
                        break
                    elif mode == 'reflect':
                        if s_idx < 0:
                            s_idx = -s_idx
                        else:
                            s_idx = 2 * n - s_idx - 2
                        s_idx = max(0, min(n - 1, s_idx))
                    elif mode == 'nearest':
                        s_idx = max(0, min(n - 1, s_idx))
                    elif mode == 'wrap':
                        s_idx = s_idx % n
                src.append(s_idx)
            else:
                pos = sum(src[i] * strides_in[i] for i in range(ndim))
                val += kw * flat_in[pos]
        out.append(val)

    return _make(out, shape)


def zoom(input: Tensor, zoom_factor: float, mode: str = 'nearest') -> Tensor:
    """Zoom (rescale) an N-D tensor."""
    shape = _shape(input)
    flat = _flat(input)
    ndim = len(shape)
    new_shape = tuple(max(1, int(round(s * zoom_factor))) for s in shape)

    strides = [1] * ndim
    for i in range(ndim - 2, -1, -1):
        strides[i] = strides[i + 1] * shape[i + 1]

    total_new = 1
    for s in new_shape:
        total_new *= s

    out = []
    for linear in range(total_new):
        rem = linear
        new_idx = []
        for s in reversed(new_shape):
            new_idx.append(rem % s)
            rem //= s
        new_idx.reverse()
        src_idx = []
        for i in range(ndim):
            si = int(round(new_idx[i] / zoom_factor))
            si = max(0, min(shape[i] - 1, si))
            src_idx.append(si)
        pos = sum(src_idx[i] * strides[i] for i in range(ndim))
        out.append(flat[pos])

    return _make(out, new_shape)


def rotate(input: Tensor, angle: float, reshape: bool = True,
           mode: str = 'constant', cval: float = 0.0) -> Tensor:
    """Rotate a 2-D tensor by angle degrees."""
    shape = _shape(input)
    if len(shape) != 2:
        raise ValueError("rotate only supports 2D tensors")
    flat = _flat(input)
    H, W = shape
    rad = math.radians(angle)
    cos_a, sin_a = math.cos(rad), math.sin(rad)
    cy, cx = H / 2.0, W / 2.0
    if reshape:
        corners = [(-cy, -cx), (-cy, W - 1 - cx), (H - 1 - cy, -cx), (H - 1 - cy, W - 1 - cx)]
        new_ys = [cos_a * y - sin_a * x for y, x in corners]
        new_xs = [sin_a * y + cos_a * x for y, x in corners]
        new_H = int(math.ceil(max(new_ys) - min(new_ys))) + 1
        new_W = int(math.ceil(max(new_xs) - min(new_xs))) + 1
        ny, nx = new_H / 2.0, new_W / 2.0
    else:
        new_H, new_W = H, W
        ny, nx = cy, cx

    out = []
    for r in range(new_H):
        for c in range(new_W):
            dy = r - ny
            dx = c - nx
            src_y = cos_a * dy + sin_a * dx + cy
            src_x = -sin_a * dy + cos_a * dx + cx
            sr, sc = int(round(src_y)), int(round(src_x))
            if 0 <= sr < H and 0 <= sc < W:
                out.append(flat[sr * W + sc])
            else:
                out.append(cval)

    return _make(out, (new_H, new_W))


def label(input: Tensor, structure=None) -> Tuple[Tensor, int]:
    """Label connected components in a binary tensor (2D)."""
    shape = _shape(input)
    flat = _flat(input)
    total = len(flat)
    labels = [0] * total
    current = 0

    def neighbors_1d(idx):
        yield idx - 1
        yield idx + 1

    def neighbors_2d(r, c):
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            yield r + dr, c + dc

    if len(shape) == 1:
        for i in range(total):
            if flat[i] != 0 and labels[i] == 0:
                current += 1
                stack = [i]
                while stack:
                    p = stack.pop()
                    if p < 0 or p >= total:
                        continue
                    if flat[p] == 0 or labels[p] != 0:
                        continue
                    labels[p] = current
                    for nb in neighbors_1d(p):
                        if 0 <= nb < total and flat[nb] != 0 and labels[nb] == 0:
                            stack.append(nb)
    elif len(shape) == 2:
        H, W = shape
        for r in range(H):
            for c in range(W):
                idx = r * W + c
                if flat[idx] != 0 and labels[idx] == 0:
                    current += 1
                    stack = [(r, c)]
                    while stack:
                        pr, pc = stack.pop()
                        if pr < 0 or pr >= H or pc < 0 or pc >= W:
                            continue
                        pidx = pr * W + pc
                        if flat[pidx] == 0 or labels[pidx] != 0:
                            continue
                        labels[pidx] = current
                        for nr, nc in neighbors_2d(pr, pc):
                            if 0 <= nr < H and 0 <= nc < W:
                                nidx = nr * W + nc
                                if flat[nidx] != 0 and labels[nidx] == 0:
                                    stack.append((nr, nc))

    return _make(labels, shape), current


def find_objects(labeled: Tensor):
    """Find bounding slices of labeled regions."""
    shape = _shape(labeled)
    flat = _flat(labeled)
    max_label = int(max(flat)) if flat else 0
    if max_label == 0:
        return []
    ndim = len(shape)
    mins = [[None] * ndim for _ in range(max_label)]
    maxs = [[None] * ndim for _ in range(max_label)]
    strides = [1] * ndim
    for i in range(ndim - 2, -1, -1):
        strides[i] = strides[i + 1] * shape[i + 1]

    for linear, lv in enumerate(flat):
        lv = int(lv)
        if lv == 0:
            continue
        rem = linear
        idx = []
        for s in reversed(shape):
            idx.append(rem % s)
            rem //= s
        idx.reverse()
        li = lv - 1
        for d in range(ndim):
            if mins[li][d] is None or idx[d] < mins[li][d]:
                mins[li][d] = idx[d]
            if maxs[li][d] is None or idx[d] > maxs[li][d]:
                maxs[li][d] = idx[d]

    result = []
    for li in range(max_label):
        if mins[li][0] is None:
            result.append(None)
        else:
            result.append(tuple(slice(mins[li][d], maxs[li][d] + 1) for d in range(ndim)))
    return result
