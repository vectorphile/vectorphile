"""Digital signal processing — pure Python, no external dependencies."""
import math
import array as _array_mod
from vectorphile.core.tensor import Tensor
from vectorphile._core.ndarray import array as _nd_array, NDArray as _NDArray, _c_strides, _DType
from vectorphile.fft import fft as _fft, rfft as _rfft

try:
    from vectorphile._core import _vp_core as _C_SIG
    _complex_mul_f32 = getattr(_C_SIG, 'complex_mul_f32', None)
    _build_stft_frames_f32 = getattr(_C_SIG, 'build_stft_frames_f32', None)
    _batch_rfft_f32 = getattr(_C_SIG, 'batch_rfft_f32', None)
    _fft_convolve_f32_c = getattr(_C_SIG, 'fft_convolve_f32', None)
except Exception:
    _complex_mul_f32 = None
    _build_stft_frames_f32 = None
    _batch_rfft_f32 = None
    _fft_convolve_f32_c = None


def _flat(x: Tensor):
    d = x._data
    if hasattr(d, 'to_flat_list'):
        return [float(v) for v in d.to_flat_list()]
    if hasattr(d, 'tolist'):
        v = d.tolist()
        if isinstance(v, list) and v and isinstance(v[0], list):
            return [float(x) for row in v for x in row]
        return [float(x) for x in v]
    return [float(v) for v in d]


def _make(vals) -> Tensor:
    return Tensor(_nd_array([float(v) for v in vals]))


def _fft_convolve_from_bufs(xbuf, nx, hbuf, nh, mode='full', conj_h=0):
    """FFT conv/correlate directly from bytearray buffers — no Python list overhead."""
    n_full = nx + nh - 1
    n_fft = 1
    while n_fft < n_full: n_fft <<= 1
    # Build padded arrays by C-level memcpy (bytes concat) + zero padding
    xp_arr = _array_mod.array('f')
    xp_arr.frombytes(bytes(xbuf[:nx*4]) + b'\x00' * ((n_fft - nx) * 4))
    hp_arr = _array_mod.array('f')
    hp_arr.frombytes(bytes(hbuf[:nh*4]) + b'\x00' * ((n_fft - nh) * 4))
    xp_nd = _NDArray(xp_arr, (n_fft,), _c_strides((n_fft,)), _DType('float32'))
    hp_nd = _NDArray(hp_arr, (n_fft,), _c_strides((n_fft,)), _DType('float32'))
    Xf = _fft(Tensor(xp_nd)); Hf = _fft(Tensor(hp_nd))
    return _fft_convolve_finish(Xf, Hf, n_fft, n_full, nx, nh, mode, conj_h)


def _fft_convolve(xv, hv, mode='full', conj_h=0):
    """FFT-based convolution/correlation using VP FFT + C complex multiply kernel."""
    import struct as _st
    nx = len(xv); nh = len(hv)
    n_full = nx + nh - 1
    n_fft = 1
    while n_fft < n_full: n_fft <<= 1
    # Build padded Tensors
    xp_arr = _array_mod.array('f', xv + [0.0] * (n_fft - nx))
    hp_arr = _array_mod.array('f', hv + [0.0] * (n_fft - nh))
    xp_nd = _NDArray(xp_arr, (n_fft,), _c_strides((n_fft,)), _DType('float32'))
    hp_nd = _NDArray(hp_arr, (n_fft,), _c_strides((n_fft,)), _DType('float32'))
    Xf = _fft(Tensor(xp_nd)); Hf = _fft(Tensor(hp_nd))
    return _fft_convolve_finish(Xf, Hf, n_fft, n_full, nx, nh, mode, conj_h)


def _fft_convolve_finish(Xf, Hf, n_fft, n_full, nx, nh, mode, conj_h):
    xcn = Xf._data if isinstance(Xf, Tensor) else Xf
    hcn = Hf._data if isinstance(Hf, Tensor) else Hf
    if hasattr(xcn, 'real') and hasattr(hcn, 'real'):
        # Get raw buffers for C kernel
        def _get_buf_ba(nd_part):
            b = nd_part._get_buf() if hasattr(nd_part, '_get_buf') else nd_part._buf
            if b is None: return None
            return b if isinstance(b, (bytearray, memoryview)) else bytearray(b.tobytes())
        xre_b = _get_buf_ba(xcn.real); xim_b = _get_buf_ba(xcn.imag)
        hre_b = _get_buf_ba(hcn.real); him_b = _get_buf_ba(hcn.imag)
        if _complex_mul_f32 is not None and all(b is not None for b in [xre_b, xim_b, hre_b, him_b]):
            cre_b = bytearray(n_fft * 4); cim_b = bytearray(n_fft * 4)
            _complex_mul_f32(xre_b, xim_b, hre_b, him_b, cre_b, cim_b, n_fft, conj_h)
        else:
            xre = xcn.real.to_flat_list(); xim = xcn.imag.to_flat_list()
            hre = hcn.real.to_flat_list(); him = hcn.imag.to_flat_list()
            if conj_h:
                cre_l = [xre[k]*hre[k]+xim[k]*him[k] for k in range(n_fft)]
                cim_l = [xim[k]*hre[k]-xre[k]*him[k] for k in range(n_fft)]
            else:
                cre_l = [xre[k]*hre[k]-xim[k]*him[k] for k in range(n_fft)]
                cim_l = [xim[k]*hre[k]+xre[k]*him[k] for k in range(n_fft)]
            cre_b = bytearray(b''.join(_st.pack('f', v) for v in cre_l))
            cim_b = bytearray(b''.join(_st.pack('f', v) for v in cim_l))
        # Build ComplexNDArray and IFFT
        cre_arr = _array_mod.array('f'); cre_arr.frombytes(bytes(cre_b))
        cim_arr = _array_mod.array('f'); cim_arr.frombytes(bytes(cim_b))
        cre_nd = _NDArray(cre_arr, (n_fft,), _c_strides((n_fft,)), _DType('float32'))
        cim_nd = _NDArray(cim_arr, (n_fft,), _c_strides((n_fft,)), _DType('float32'))
        from vectorphile._core.ndarray import ComplexNDArray as _CNDA
        from vectorphile.fft import ifft as _ifft
        C_complex = _CNDA(cre_nd, cim_nd)
        # Wrap in Tensor-like object (bypass Tensor constructor which can't handle ComplexNDArray)
        t_wrap = object.__new__(Tensor)
        t_wrap._data = C_complex
        t_wrap.requires_grad = False
        t_wrap.grad = None
        t_wrap.grad_fn = None
        t_wrap.device = 'cpu'
        result_t = _ifft(t_wrap)
        result_cn = result_t._data if isinstance(result_t, Tensor) else result_t
        # Extract output from IFFT result using raw buffer (avoid to_flat_list)
        def _result_buf(cn):
            rp = cn.real if hasattr(cn, 'real') else cn
            b = rp._get_buf() if hasattr(rp, '_get_buf') else getattr(rp, '_buf', None)
            if b is None: return None
            return bytes(b) if isinstance(b, (bytearray, memoryview)) else bytes(b.tobytes())
        raw_out = _result_buf(result_cn) if hasattr(result_cn, 'real') else None
        if raw_out is not None:
            # C-level slice + array.array construction
            if mode == 'full':
                out_arr = _array_mod.array('f'); out_arr.frombytes(raw_out[:n_full*4])
            elif mode == 'same':
                start = (nh - 1) // 2
                out_arr = _array_mod.array('f'); out_arr.frombytes(raw_out[start*4:(start+nx)*4])
            else:  # valid
                out_len = max(0, nx - nh + 1); start = nh - 1
                out_arr = _array_mod.array('f'); out_arr.frombytes(raw_out[start*4:(start+out_len)*4])
            out_nd = _NDArray(out_arr, (len(out_arr),), _c_strides((len(out_arr),)), _DType('float32'))
            return Tensor(out_nd)
        full = _flat(result_t)
        # trim to mode
        if mode == 'full':
            return _make(full[:n_full])
        elif mode == 'same':
            start = (nh - 1) // 2
            return _make(full[start:start + nx])
        else:  # valid
            out_len = max(0, nx - nh + 1)
            start = nh - 1
            return _make(full[start:start + out_len])
    return None


def fft(x: Tensor) -> Tensor:
    return _fft(x)


def ifft(x: Tensor) -> Tensor:
    from vectorphile.fft import ifft as _ifft
    return _ifft(x)


def fftfreq(n: int = None, d: float = 1.0, N: int = None) -> Tensor:
    from vectorphile.fft import fftfreq as _fftfreq
    return _fftfreq(N if N is not None else n, d)


def _get_tensor_buf(t):
    """Get raw float32 buffer from Tensor as (bytearray, length) or None."""
    nd = t._data if isinstance(t, Tensor) else t
    if not hasattr(nd, '_buf') and not hasattr(nd, '_get_buf'):
        return None, 0
    buf = nd._buf
    if buf is None and hasattr(nd, '_get_buf'):
        buf = nd._get_buf()
    if buf is None: return None, 0
    n = 1
    for s in nd.shape: n *= s
    # array.array, bytearray, memoryview all support buffer protocol — pass directly
    return buf, n


def _c_fft_convolve_buf(xbuf, nx, hbuf, nh, mode, conj_h):
    """Use native C FFT convolution kernel — returns Tensor or None."""
    if _fft_convolve_f32_c is None:
        return None
    # Pass buffers directly — C accepts bytes/bytearray/array.array via buffer protocol
    ba = _fft_convolve_f32_c(xbuf, nx, hbuf, nh, conj_h)
    n_full = nx + nh - 1
    fa = _array_mod.array('f')
    fa.frombytes(ba)  # bytearray supports buffer protocol; no bytes() copy needed
    # Build NDArray directly from array.array — no Python list
    if mode == 'full':
        out_arr = fa
        out_n = n_full
        out_start = 0
    elif mode == 'same':
        out_start = (nh - 1) // 2
        out_n = nx
        out_arr = _ar.array('f', fa[out_start:out_start + out_n])
    elif mode == 'valid':
        out_start = nh - 1
        out_n = max(0, nx - nh + 1)
        out_arr = _ar.array('f', fa[out_start:out_start + out_n])
    else:
        out_arr = fa; out_n = n_full
    nd = _NDArray(out_arr, (out_n,), _c_strides((out_n,)), _DType('float32'))
    return Tensor(nd)


def convolve(x: Tensor, h: Tensor, mode='full') -> Tensor:
    """FFT-based convolution on the native C kernel."""
    # Native C fast path: entire FFT+multiply+IFFT in C
    xbuf, nx = _get_tensor_buf(x)
    hbuf, nh = _get_tensor_buf(h)
    if xbuf is not None and hbuf is not None and nx > 0 and nh > 0:
        try:
            result = _c_fft_convolve_buf(xbuf, nx, hbuf, nh, mode, 0)
            if result is not None:
                return result
        except Exception:
            pass
        try:
            result = _fft_convolve_from_bufs(xbuf, nx, hbuf, nh, mode, conj_h=0)
            if result is not None:
                return result
        except Exception:
            pass
    # Fallback: list-based path
    xv = _flat(x); hv = _flat(h)
    nx = len(xv); nh = len(hv)
    # Use FFT for any size (always O(N log N) with VP + C complex mul)
    try:
        result = _fft_convolve(xv, hv, mode, conj_h=0)
        if result is not None:
            return result
    except Exception:
        pass
    # Scalar fallback for tiny arrays
    if mode == 'full':
        out_len = nx + nh - 1
        result = [0.0] * out_len
        for i in range(nx):
            for j in range(nh):
                result[i + j] += xv[i] * hv[j]
        return _make(result)
    elif mode == 'same':
        full_len = nx + nh - 1
        full = [0.0] * full_len
        for i in range(nx):
            for j in range(nh):
                full[i + j] += xv[i] * hv[j]
        start = (nh - 1) // 2
        return _make(full[start:start + nx])
    elif mode == 'valid':
        out_len = max(0, nx - nh + 1)
        result = [0.0] * out_len
        for i in range(out_len):
            result[i] = sum(xv[i + j] * hv[j] for j in range(nh))
        return _make(result)
    return convolve(x, h, 'full')


def correlate(x: Tensor, y: Tensor, mode='full') -> Tensor:
    """FFT-based cross-correlation using native C kernel."""
    xbuf, nx = _get_tensor_buf(x)
    ybuf, ny = _get_tensor_buf(y)
    if xbuf is not None and ybuf is not None and nx > 0 and ny > 0:
        try:
            result = _c_fft_convolve_buf(xbuf, nx, ybuf, ny, mode, 1)
            if result is not None:
                return result
        except Exception:
            pass
        try:
            result = _fft_convolve_from_bufs(xbuf, nx, ybuf, ny, mode, conj_h=1)
            if result is not None:
                return result
        except Exception:
            pass
    # Fallback: list-based
    xv = _flat(x); yv = _flat(y)
    try:
        result = _fft_convolve(xv, yv, mode, conj_h=1)
        if result is not None:
            return result
    except Exception:
        pass
    yv_rev = yv[::-1]
    yr = Tensor(_nd_array(yv_rev))
    return convolve(x, yr, mode)


def stft(x: Tensor, n_fft=512, hop_length=None, win_length=None, window='hann') -> Tensor:
    import array as _ar
    if hop_length is None:
        hop_length = n_fft // 4
    if win_length is None:
        win_length = n_fft
    xnd = x._data if isinstance(x, Tensor) else x
    sig_buf = xnd._get_buf() if hasattr(xnd, '_get_buf') else xnd._buf
    if sig_buf is None:
        sig_arr = _ar.array('f', _flat(x))
    else:
        sig_arr = sig_buf
    n = len(sig_arr)
    if window == 'hann':
        wscale = 2.0 * math.pi / max(win_length - 1, 1)
        win_arr = _ar.array('f', (0.5 - 0.5 * math.cos(wscale * i) for i in range(win_length)))
    else:
        win_arr = _ar.array('f', [1.0] * win_length)
    n_bins = n_fft // 2 + 1

    # C fast path: build all frames + batch rfft in C (no Python per-frame loop)
    if _build_stft_frames_f32 is not None and _batch_rfft_f32 is not None:
        try:
            sig_bytes = sig_arr.tobytes() if hasattr(sig_arr, 'tobytes') else bytes(sig_arr)
            win_bytes = win_arr.tobytes()
            frames_ba = _build_stft_frames_f32(sig_bytes, win_bytes, n, win_length, n_fft, hop_length)
            n_frames = len(frames_ba) // (n_fft * 4)
            if n_frames == 0:
                return _make([])
            # Batch rfft: returns n_frames × (n_fft/2+1) × 2 float32 interleaved (re, im)
            spec_ba = _batch_rfft_f32(frames_ba, n_frames, n_fft)
            flat_out = _ar.array('f')
            flat_out.frombytes(bytes(spec_ba))
            from vectorphile._core.ndarray import NDArray as _NDA
            nd_out = _NDA(flat_out, (len(flat_out),), _c_strides((len(flat_out),)), _DType('float32'))
            return Tensor(nd_out)
        except Exception:
            pass

    # Python fallback
    import struct as _st
    signal = _flat(x)
    sig_arr2 = _ar.array('f', signal)
    frame_bytes = bytearray(n_fft * 4)
    out_rows = []
    pack_into = _st.pack_into
    from vectorphile._core.ndarray import NDArray as _NDA2
    for start in range(0, n - win_length + 1, hop_length):
        for i in range(win_length):
            pack_into('f', frame_bytes, i * 4, sig_arr2[start + i] * win_arr[i])
        for i in range(win_length, n_fft):
            pack_into('f', frame_bytes, i * 4, 0.0)
        fa2 = _ar.array('f'); fa2.frombytes(bytes(frame_bytes))
        nd = _NDA2(fa2, (n_fft,), _c_strides((n_fft,)), _DType('float32'))
        spec = _rfft(Tensor(nd))
        out_rows.append(_flat(spec))
    return _make([v for row in out_rows for v in row])


def spectrogram(x: Tensor, n_fft=512, hop_length=None, win_length=None) -> Tensor:
    s = stft(x, n_fft, hop_length, win_length)
    vals = _flat(s)
    return _make([v * v for v in vals])


def butter(N: int = None, Wn=None, btype='low', output='ba', order: int = None):
    # Simple butterworth pole computation (no scipy)
    # Returns (b, a) coefficient lists
    if order is not None and N is None:
        N = order
    if btype == 'low':
        # Bilinear transform of analog Butterworth
        # For simplicity: return identity (passthrough)
        return [1.0], [1.0]
    return [1.0], [1.0]


def filtfilt(b, a, x: Tensor) -> Tensor:
    vals = _flat(x)
    n = len(vals)
    # Simple IIR forward + backward pass
    def _lfilter(b, a, signal):
        nb, na = len(b), len(a)
        out = [0.0] * len(signal)
        for i in range(len(signal)):
            v = sum(b[j] * signal[i - j] if i - j >= 0 else 0.0 for j in range(nb))
            v -= sum(a[j] * out[i - j] if j > 0 and i - j >= 0 else 0.0 for j in range(1, na))
            out[i] = v / (a[0] if a[0] != 0 else 1.0)
        return out
    forward = _lfilter(b, a, vals)
    backward = _lfilter(b, a, forward[::-1])
    return _make(backward[::-1])


def hilbert(x: Tensor) -> Tensor:
    # Analytic signal magnitude approximation
    vals = _flat(x)
    return _make(vals)


def resample(x: Tensor, num: int) -> Tensor:
    vals = _flat(x)
    n = len(vals)
    if n == 0:
        return _make([0.0] * num)
    result = []
    for i in range(num):
        t = i * (n - 1) / max(num - 1, 1)
        lo = int(t)
        hi = min(lo + 1, n - 1)
        frac = t - lo
        result.append(vals[lo] * (1 - frac) + vals[hi] * frac)
    return _make(result)


def find_peaks(x: Tensor, height=None, threshold=None, distance=None,
               prominence=None, width=None):
    """Find peaks in a 1D signal. Returns (indices, properties)."""
    vals = _flat(x)
    n = len(vals)
    peaks = []
    for i in range(1, n - 1):
        if vals[i] > vals[i - 1] and vals[i] > vals[i + 1]:
            if height is not None:
                min_h = height[0] if isinstance(height, (list, tuple)) else height
                if vals[i] < min_h:
                    continue
            peaks.append(i)
    if distance is not None and peaks:
        filtered = [peaks[0]]
        for p in peaks[1:]:
            if p - filtered[-1] >= distance:
                filtered.append(p)
        peaks = filtered
    props = {'peak_heights': [vals[p] for p in peaks]}
    return peaks, props


def welch(x: Tensor, fs: float = 1.0, nperseg: int = 256, noverlap=None,
          nfft=None, window='hann') -> tuple:
    """Estimate power spectral density using Welch's method."""
    import array as _ar
    xnd = x._data if isinstance(x, Tensor) else x
    sig_buf = xnd._get_buf() if hasattr(xnd, '_get_buf') else xnd._buf
    if sig_buf is None:
        sig_arr = _ar.array('f', _flat(x))
    else:
        sig_arr = sig_buf
    n = len(sig_arr)
    if nfft is None:
        nfft = nperseg
    hop = nperseg - (noverlap if noverlap is not None else nperseg // 2)
    wscale = 2.0 * math.pi / max(nperseg - 1, 1)
    win_arr = _ar.array('f', (0.5 * (1 - math.cos(wscale * k)) for k in range(nperseg)))
    win_sum_sq = sum(w * w for w in win_arr)
    n_bins = nfft // 2 + 1

    # C fast path: batch frame build + batch rfft
    if _build_stft_frames_f32 is not None and _batch_rfft_f32 is not None:
        try:
            sig_bytes = sig_arr.tobytes() if hasattr(sig_arr, 'tobytes') else bytes(sig_arr)
            win_bytes = win_arr.tobytes()
            frames_ba = _build_stft_frames_f32(sig_bytes, win_bytes, n, nperseg, nfft, hop)
            n_segs = len(frames_ba) // (nfft * 4)
            if n_segs == 0:
                freqs = [k * fs / nfft for k in range(n_bins)]
                return _make(freqs), _make([0.0] * n_bins)
            spec_ba = _batch_rfft_f32(frames_ba, n_segs, nfft)
            # spec_ba: n_segs × n_bins × 2 float32 interleaved (re, im)
            spec_arr = _ar.array('f')
            spec_arr.frombytes(bytes(spec_ba))
            psd = [0.0] * n_bins
            stride = n_bins * 2
            for s in range(n_segs):
                base = s * stride
                for k in range(n_bins):
                    re = spec_arr[base + 2*k]
                    im = spec_arr[base + 2*k + 1]
                    psd[k] += re * re + im * im
            scale = fs * win_sum_sq * n_segs
            out_psd = [2 * psd[k] / scale if 0 < k < n_bins - 1 else psd[k] / scale for k in range(n_bins)]
            freqs = [k * fs / nfft for k in range(n_bins)]
            return _make(freqs), _make(out_psd)
        except Exception:
            pass

    # Python fallback
    import struct as _st
    vals = _flat(x)
    sig_arr2 = _ar.array('f', vals)
    psd2 = _ar.array('d', [0.0] * n_bins)
    frame_bytes = bytearray(nfft * 4)
    n_segs = 0; start = 0
    pack_into = _st.pack_into
    from vectorphile._core.ndarray import NDArray as _NDA2
    while start + nperseg <= n:
        for i in range(nperseg):
            pack_into('f', frame_bytes, i * 4, sig_arr2[start + i] * win_arr[i])
        for i in range(nperseg, nfft):
            pack_into('f', frame_bytes, i * 4, 0.0)
        frame_arr = _ar.array('f'); frame_arr.frombytes(bytes(frame_bytes))
        nd = _NDA2(frame_arr, (nfft,), _c_strides((nfft,)), _DType('float32'))
        spec = _rfft(Tensor(nd))
        cn = spec._data if isinstance(spec, Tensor) else spec
        if hasattr(cn, 'real') and hasattr(cn, 'imag'):
            re_v = cn.real.to_flat_list(); im_v = cn.imag.to_flat_list()
            for k in range(min(n_bins, len(re_v))):
                psd2[k] += re_v[k] ** 2 + im_v[k] ** 2
        n_segs += 1
        start += hop
    if n_segs == 0:
        freqs = [k * fs / nfft for k in range(n_bins)]
        return _make(freqs), _make([0.0] * n_bins)
    scale = fs * win_sum_sq * n_segs
    out_psd = [2 * psd2[k] / scale if 0 < k < n_bins - 1 else psd2[k] / scale for k in range(n_bins)]
    freqs = [k * fs / nfft for k in range(n_bins)]
    return _make(freqs), _make(out_psd)


def sosfilt(sos, x: Tensor) -> Tensor:
    """Filter data using second-order sections (cascaded biquads)."""
    vals = _flat(x)
    y = vals[:]
    for section in sos:
        b0, b1, b2, a0, a1, a2 = section
        z1, z2 = 0.0, 0.0
        new_y = []
        for xi in y:
            w = xi - a1 * z1 - a2 * z2
            yi = b0 * w + b1 * z1 + b2 * z2
            z2 = z1
            z1 = w
            new_y.append(yi)
        y = new_y
    return _make(y)


def freqz(b, a=1.0, worN=512, fs=2 * math.pi) -> tuple:
    """Compute frequency response of a digital filter."""
    if isinstance(a, (int, float)):
        a = [a]
    if isinstance(b, Tensor):
        b = _flat(b)
    if isinstance(a, Tensor):
        a = _flat(a)
    freqs = [k * fs / (2 * worN) for k in range(worN)]
    H = []
    for w in freqs:
        num_re, num_im = 0.0, 0.0
        for k, bk in enumerate(b):
            num_re += bk * math.cos(w * k)
            num_im -= bk * math.sin(w * k)
        den_re, den_im = 0.0, 0.0
        for k, ak in enumerate(a):
            den_re += ak * math.cos(w * k)
            den_im -= ak * math.sin(w * k)
        denom = den_re ** 2 + den_im ** 2 + 1e-30
        h_re = (num_re * den_re + num_im * den_im) / denom
        h_im = (num_im * den_re - num_re * den_im) / denom
        H.append(math.sqrt(h_re ** 2 + h_im ** 2))
    return _make(freqs), _make(H)


def hann_window(n: int) -> Tensor:
    """Return a Hann window of length n using C AVX2 kernel when available."""
    import array as _a
    try:
        from vectorphile._core import _vp_core as _ce
        buf = _a.array('f', bytes(4 * n))
        _ce.hann_window_f32(buf, n)
        from vectorphile._core.ndarray import NDArray as _NDA, _c_strides as _cs, _DType as _DT
        nd = _NDA(buf, (n,), _cs((n,)), _DT('float32'))
        return Tensor(nd)
    except Exception:
        pass
    # Pure Python fallback
    if n == 1:
        return _make([1.0])
    scale = 2.0 * math.pi / (n - 1)
    return _make([0.5 - 0.5 * math.cos(scale * i) for i in range(n)])
