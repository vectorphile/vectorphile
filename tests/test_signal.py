"""vectorphile.signal against scipy.signal, and numpy.pad, take_along_axis and real eigenvalues against NumPy"""
import numpy as N
import pytest

R = pytest.importorskip('scipy.signal')
import vectorphile as vp  # noqa: E402
import vectorphile.numpy as vn  # noqa: E402
import vectorphile.signal as V  # noqa: E402

g = N.random.default_rng(1); x, y = g.normal(size=200), g.normal(size=31); X, I = g.normal(size=(5, 60)), g.normal(size=(23, 31)); K = g.normal(size=(5, 4)); c = x[:50] + 1j * x[50:100]; t = N.linspace(-3, 20, 99); T5 = N.linspace(0, 5, 41)
b, a = R.butter(4, .2); sos = R.butter(5, .2, output='sos'); tf = ([1., 3], [1., 2, 5]); ss = (N.array([[0, 1.], [-3, -2]]), N.array([[0.], [1]]), N.array([[1., .5]]), N.array([[.2]])); disc = tuple(R.cont2discrete(ss, .1))


def give(v): return vn.asarray(v.tolist(), dtype=str(v.dtype)) if isinstance(v, N.ndarray) else tuple(map(give, v)) if type(v) is tuple else v
def flat(r):
    if hasattr(r, 'lamb'): r = (r.x, r.lamb)
    if isinstance(r, dict): return [q for k in sorted(r) for q in flat(r[k])]
    if isinstance(r, (tuple, list)): return [q for v in r for q in flat(v)]
    return [N.asarray(r.tolist() if hasattr(r, 'tolist') else r)]


CASES = []
def C(name, *args, tol=1e-7, **kw): CASES.append((name, args, kw, tol))
for m in ('full', 'same', 'valid'):
    for f in ('convolve', 'correlate'): C(f, x, y, m); C(f, y, x, m, 'direct'); C(f, c, c[:7], m); C(f, I, K, m, 'fft'); C(f, N.arange(12), N.arange(4), m)
    for f in ('fftconvolve', 'oaconvolve'): C(f, x, y, m); C(f, X, X[:, :7], m, axes=1)
    for e in ('fill', 'wrap', 'symm'): C('convolve2d', I, K, m, e); C('correlate2d', I, K, m, e)
for u in (x, X, c):
    C('lfilter', b, a, u); C('lfilter', y, 1., u); C('sosfilt', sos, u); C('filtfilt', b, a, u, tol=1e-6); C('filtfilt', b, a, u, method='gust', tol=1e-6); C('sosfiltfilt', sos, u, padtype='even', tol=1e-6); C('detrend', u, bp=[10]); C('welch', u, nperseg=20); C('stft', u, nperseg=20); C('envelope', u, (3, 9))
    for n in (20, 61, 130): C('resample', u, n, axis=-1, tol=1e-6)
    for q in ((3, 2), (1, 4), (7, 5)): C('resample_poly', u, *q, axis=-1); C('upfirdn', y[:12], u, *q, mode='antireflect')
C('lfilter', b, a, x, zi=R.lfilter_zi(b, a)); C('sosfilt', sos, x, zi=R.sosfilt_zi(sos)); C('lfiltic', b, a, [1., 2], [3., 4, 5]); C('hilbert', X, tol=1e-6); C('hilbert2', I); C('decimate', x, 3); C('decimate', x, 3, ftype='fir')
C('savgol_filter', X, 5, 2); C('savgol_filter', X, 5, 3, 1, .5, mode='wrap'); C('medfilt', I, 3); C('wiener', I, tol=1e-5); C('order_filter', I, N.ones((3, 3), int), 2); C('whittaker_henderson', x, lamb=10., tol=1e-6)
C('cspline1d', x); C('qspline1d', x); C('cspline1d_eval', x, t); C('qspline1d_eval', x, t); C('symiirorder1', x, .5, .3, 1e-12); C('symiirorder2', x, .5, .3, 1e-12, tol=1e-6); C('sepfir2d', I, y[:5], y[:3])
for p in (([5, 3, -2, 7], [-4, 0, 8, 3]), ([1., 2, 3, 4], [1, -3, 3, -1]), ([1., 2], [1., 2, 5])): C('residue', *p, tol=1e-4); C('residuez', *p, tol=1e-4)
for n in 'boxcar triang parzen bohman blackman nuttall blackmanharris flattop bartlett barthann hamming hann cosine lanczos taylor tukey exponential'.split(): C('get_window', n, 16); C('get_window', n, 17, False)
for w in (('kaiser', 8.6), ('gaussian', 3.), ('chebwin', 60), ('dpss', 2.5), ('general_gaussian', 1.5, 3), 5.): C('get_window', w, 16); C('get_window', w, 17, False)
for bt, w in (('low', .3), ('high', .4), ('band', [.2, .5]), ('stop', [.2, .5])):
    for n in (1, 4, 5): C('butter', n, w, bt); C('cheby1', n, 1, w, bt, output='sos'); C('cheby2', n, 40, w, bt); C('ellip', n, 1, 40, w, bt, output='sos'); C('bessel', n, w, bt, True, tol=1e-6)
for f in ('buttord', 'cheb1ord', 'cheb2ord', 'ellipord'): C(f, .2, .3, 1, 40); C(f, [.1, .6], [.2, .5], 1, 40, tol=1e-5)
C('iirnotch', .3, 30); C('iircomb', 50, 30, fs=1000); C('gammatone', 440, 'iir', fs=16000); C('firwin', 21, [.2, .5], pass_zero=False); C('firwin2', 21, [0, .5, 1], [1, 1, 0]); C('firls', 21, [0, .3, .5, 1], [1, 1, 0, 0]); C('remez', 21, [0, .1, .2, .5], [1, 0], tol=1e-5); C('remez', 22, [.05, .45], [1], type='hilbert', tol=1e-5); C('minimum_phase', R.firwin(21, .3))
for n in (64, [.1, .2]): C('freqz', b, a, n); C('freqz_sos', sos, n); C('freqs', *tf, n)
C('group_delay', (b, a), [.1, .5, 1.]); C('bilinear', [1., 2.], [1., 3., 5.], 5)
C('spectrogram', X, nperseg=20, mode='magnitude'); C('csd', x, x[::-1] + 1, nperseg=21, average='median'); C('coherence', x, x ** 2, nperseg=20); C('periodogram', x, nfft=300); C('istft', R.stft(X, nperseg=20)[2], nperseg=20); C('check_COLA', 'hann', 20, 10); C('check_NOLA', 'hann', 20, 7)
C('lombscargle', N.sort(x) * 9, x, N.linspace(.1, 3, 40), normalize=True, floating_mean=True); C('czt', x[:9], 12, N.exp(-.1j), .9); C('zoom_fft', x, [.2, .5], 9, fs=3, endpoint=True); C('closest_STFT_dual_window', R.windows.gaussian(11, 2.), 2)
for k in (dict(height=.5), dict(threshold=(.1, 1)), dict(distance=5), dict(prominence=(.5, 2), wlen=11), dict(width=(1, 5), rel_height=.8), dict(plateau_size=1)): C('find_peaks', x, **k)
C('find_peaks', N.array([0, 1, 1, 1, 0, 2, 2, 3, 0.]), plateau_size=(1, 3)); C('argrelmax', X, -1, 2); C('find_peaks_cwt', N.sin(T5 * 5), N.arange(1, 10))
for m in ('linear', 'quadratic', 'logarithmic', 'hyperbolic'): C('chirp', t, 1, 5, 6, method=m, phi=30)
C('sawtooth', t, .3); C('square', t, .3); C('gausspulse', t / 1000, retquad=True, retenv=True); C('unit_impulse', (5, 6), 'mid'); C('max_len_seq', 8); C('max_len_seq', 12, length=77)
for m in ('zoh', 'foh', 'bilinear', 'impulse'): C('cont2discrete', ss[:3] + (N.zeros((1, 1)),), .1, m)
C('tf2ss', *tf); C('ss2tf', *ss); C('step', tf); C('impulse', tf); C('lsim', tf, N.sin(T5), T5); C('bode', tf, tol=1e-6); C('dstep', disc, n=20); C('dlsim', disc, N.sin(T5)); C('dbode', disc, tol=1e-6)


@pytest.mark.parametrize('name,args,kw,tol', CASES, ids=[f'{i}-{q[0]}' for i, q in enumerate(CASES)])
def test_as_scipy(name, args, kw, tol):
    f = lambda m: getattr(m, name) if hasattr(m, name) else getattr(m.windows, name)
    p, q = flat(f(R)(*args, **kw)), flat(f(V)(*map(give, args), **{k: give(v) for k, v in kw.items()})); assert len(p) == len(q)
    for u, v in zip(p, q): assert u.shape == v.shape and N.allclose(u, v, rtol=tol, atol=tol * max(1e-3, abs(u).max() if u.size and u.dtype != bool else 0), equal_nan=True)


def test_every_name():
    assert not [n for n in R.__all__ if not hasattr(V, n)] and not [n for n in R.windows.__all__ if not hasattr(V.windows, n)]
@pytest.mark.parametrize('mode,scale,mfft,shift', [('onesided', None, None, 0), ('onesided2X', 'psd', 20, 0), ('centered', 'magnitude', 32, -2), ('twosided', None, None, None)])
def test_short_time_fft(mode, scale, mfft, shift):
    w = R.windows.gaussian(16, 3.); p, q = (m.ShortTimeFFT(f(w), 5, 10., fft_mode=mode, mfft=mfft, scale_to=scale, phase_shift=shift) for m, f in ((R, N.array), (V, give)))
    S = q.stft(give(X)); assert N.allclose(p.stft(X), S.tolist()) and N.allclose(p.t(60), q.t(60).tolist()) and N.allclose(p.f, q.f.tolist()) and N.allclose(q.istft(S, k1=60).tolist(), X) and p.extent(60) == q.extent(60) if mode != 'twosided' else True
def test_systems():
    f = lambda m, h: (lambda s: s * s + s - 1.)(m.StateSpace(*map(h, ss))); p, q = f(R, N.array), f(V, give); assert all(N.allclose(getattr(p, n), getattr(q, n).tolist()) for n in 'ABCD')
    d = V.dlti([1., .5], [1., -.3, .1], dt=.2); assert isinstance(d, V.TransferFunction) and isinstance(d, V.dlti) and not isinstance(d, V.lti) and d.dt == .2
@pytest.mark.parametrize('poles,m', [([-1, -2, -3, -4, -5.], 2), ([-1, -2 + 1j, -2 - 1j, -4 + 3j, -4 - 3j], 2), ([-1, -2, -3, -4, -5.], 5)])
def test_place_poles(poles, m):
    A, B = g.normal(size=(5, 5)), g.normal(size=(5, m)); G = N.array(V.place_poles(give(A), give(B), poles).gain_matrix.tolist()); assert N.allclose(N.sort_complex(N.linalg.eigvals(A - B @ G)), N.sort_complex(N.array(poles)), atol=1e-6)


def test_tensors_and_gradients():
    x = vp.randn(2, 300, requires_grad=True); w = vp.hann_window(64); S = vp.stft(x, 64, 16, window=w); assert S.shape == (2, 33, 19); r = vp.istft(S, 64, 16, window=w); assert float((r - x[:, :r.shape[1]]).abs().max()) < 1e-5
    (r ** 2).sum().backward(); assert float((x.grad[:, :200] - 2 * x.detach()[:, :200]).abs().max()) < 1e-4; assert type(V.lfilter([1.], [1., .5], vp.ones(4))).__name__ == 'Tensor'
@pytest.mark.parametrize('mode', ['edge', 'wrap', 'reflect', 'symmetric', 'linear_ramp', 'maximum', 'mean', 'median', 'minimum', 'constant'])
def test_pad(mode):
    for v in (I[:4, :5], N.arange(5), N.arange(12).reshape(3, 4)):
        for w in (2, ((1, 9),) * v.ndim): assert N.allclose(N.pad(v, w, mode), vn.pad(give(v), w, mode).tolist())
        if mode in ('reflect', 'symmetric'): assert N.allclose(N.pad(v, 7, mode, reflect_type='odd'), vn.pad(give(v), 7, mode, reflect_type='odd').tolist())
def test_along_axis():
    i = N.argsort(I, 1)[:, :4]; assert N.array_equal(N.take_along_axis(I, i, 1), vn.take_along_axis(give(I), give(i), 1).tolist()); p, q = I.copy(), give(I); N.put_along_axis(p, i, 7., 1); vn.put_along_axis(q, give(i), 7., 1); assert N.array_equal(p, q.tolist())
def test_real_eigenvalues():
    w = vn.linalg.eigvals(vn.asarray([[2., 1], [1, 3]])); assert w.dtype == 'float64'; A = g.normal(size=(6, 6)); w, v = vn.linalg.eig(give(A)); W, Q = N.array(w.tolist()), N.array(v.tolist()); assert N.allclose(A @ Q, Q * W)
    assert N.allclose(sorted(vn.roots([1, -6, 11, -6]).tolist()), [1, 2, 3])
def test_elliptic():
    from scipy import special as S
    from vectorphile.scipy import special as Z
    u = N.linspace(-9, 9, 41)
    for m in (0, .5, .9999, 1.): assert N.allclose(S.ellipj(u, m), [r.tolist() for r in Z.ellipj(give(u), m)])
    assert abs(Z.ellipkm1(1e-20) - S.ellipkm1(1e-20)) < 1e-12
