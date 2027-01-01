"""Short-time Fourier transforms and windows as in torch: of tensors, with gradients"""
from __future__ import annotations

from vectorphile.core.tensor import Tensor
from vectorphile.signal import windows as _w


def _window(f):
    def g(window_length, periodic=True, *a, dtype=None, device=None, requires_grad=False, **k): t = Tensor(f(window_length, not periodic, *a, **k).astype(str(dtype).split('.')[-1] if dtype else 'float32')); t.requires_grad = requires_grad; return t
    return g
hann_window = _window(lambda n, sym: _w.hann(n, sym=sym))
hamming_window = _window(lambda n, sym, alpha=0.54, beta=0.46: _w.general_cosine(n, [alpha, beta], sym=sym))
blackman_window = _window(lambda n, sym: _w.blackman(n, sym=sym))
bartlett_window = _window(lambda n, sym: _w.bartlett(n, sym=sym))
kaiser_window = _window(lambda n, sym, beta=12.0: _w.kaiser(n, beta, sym=sym))


def _full(window, win_length, n_fft, like):
    import vectorphile as vp
    if win_length > n_fft or win_length < 1: raise RuntimeError(f'expected 0 < win_length <= n_fft, but got win_length={win_length}')
    if isinstance(window, str): window = Tensor(_w.get_window(window, win_length).astype(str(like)))
    w = vp.ones(win_length).to(like) if window is None else window
    if w.shape[-1] != win_length: raise RuntimeError(f'expected a 1D window tensor of size equal to win_length={win_length}, but got window with size {tuple(w.shape)}')
    a = (n_fft - win_length) // 2; return w if win_length == n_fft else vp.nn.functional.pad(w, (a, n_fft - win_length - a))
def stft(input, n_fft, hop_length=None, win_length=None, window=None, center=True, pad_mode='reflect', normalized=False, onesided=None, return_complex=True):
    """The spectra of overlapping frames: (..., frequencies, frames), complex, or with return_complex=False real with a last dimension of 2"""
    import vectorphile as vp
    from vectorphile import fft as F
    hop = n_fft // 4 if hop_length is None else hop_length; real = not input.dtype in ('complex64', 'complex128'); one = real if onesided is None else onesided
    if hop < 1: raise RuntimeError(f'expected hop_length > 0, but got hop_length={hop}')
    if input.ndim not in (1, 2): raise RuntimeError(f'expected a 1D or 2D tensor, but got {input.ndim}D')
    w = _full(window, win_length or n_fft, n_fft, input.dtype if real else 'float32' if input.dtype == 'complex64' else 'float64'); x = input
    if center: h = n_fft // 2; x = vp.nn.functional.pad(x.reshape(1, -1) if x.ndim == 1 else x, (h, h), mode=pad_mode)
    elif x.ndim == 1: x = x.reshape(1, -1)
    n = x.shape[-1]
    if n < n_fft: raise RuntimeError(f'expected n_fft <= the length of the signal, but got n_fft={n_fft} and {n} samples')
    k = 1 + (n - n_fft) // hop; i = (vp.arange(k).reshape(-1, 1) * hop + vp.arange(n_fft).reshape(1, -1)).long(); z = (F.rfft if one else F.fft)(x[:, i] * w, n=n_fft, dim=-1, norm='ortho' if normalized else None).transpose(-1, -2)
    z = z[0] if input.ndim == 1 else z; return z if return_complex else vp.view_as_real(z)
def istft(input, n_fft, hop_length=None, win_length=None, window=None, center=True, normalized=False, onesided=None, length=None, return_complex=False):
    """The signal whose stft is closest to the one given"""
    import vectorphile as vp
    from vectorphile import fft as F
    hop = n_fft // 4 if hop_length is None else hop_length; z = input; one = (z.shape[-2] != n_fft) if onesided is None else onesided
    if z.ndim not in (2, 3): raise RuntimeError(f'expected a tensor with 2 or 3 dimensions, but got {z.ndim}')
    if z.shape[-2] != (n_fft // 2 + 1 if one else n_fft): raise RuntimeError(f'expected the frequency dimension (3rd to the last) of the input tensor to match n_fft / 2 + 1 or n_fft, but got {z.shape[-2]}')
    b = z if z.ndim == 3 else z.reshape(1, *z.shape); w = _full(window, win_length or n_fft, n_fft, 'float32' if z.dtype == 'complex64' else 'float64'); k = b.shape[-1]; f = (F.irfft if one else F.ifft)(b.transpose(-1, -2), n=n_fft, dim=-1, norm='ortho' if normalized else None)
    f = f if one or return_complex else f.real; m = -(-n_fft // hop); total = n_fft + hop * (k - 1); pad = vp.nn.functional.pad
    def lay(v): v = pad(v, (0, m * hop - n_fft)).reshape(v.shape[0], k, m, hop); return sum(pad(v[:, :, j], (0, 0, j, m - 1 - j)) for j in range(m)).reshape(v.shape[0], -1)[:, :total]
    x, e = lay(f * w), lay((w * w).reshape(1, 1, -1).expand(1, k, n_fft)); a = n_fft // 2 if center else 0; end = a + length if length is not None else total - a; short = max(end - total, 0); end = min(end, total); x, e = x[:, a:end], e[:, a:end]
    if float(e.detach().abs().min()) < 1e-11: raise RuntimeError('window overlap add min: 1')
    x = x / e; x = pad(x, (0, short)) if short else x; return x if z.ndim == 3 else x[0]
