"""vectorphile.numpy.ma against numpy.ma: values, masks, types and how they print"""
import copy
import pickle
import warnings

import numpy as N
import pytest

import vectorphile.numpy as V

g = N.random.default_rng(4); warnings.simplefilter('ignore')
A = N.round(g.normal(size=(5, 6)) * 4, 1); A[1, 2] = 0; M = g.random((5, 6)) < .3; M[:, 1] = True; B = N.round(g.normal(size=(5, 6)) * 3); B[0, 0] = 0; K = g.random((5, 6)) < .2; W = g.random((5, 6))


def arrs(m, dt, how):
    a, b = A.astype(dt) if dt != 'uint8' else abs(A).astype(dt), B.astype(dt) if dt != 'uint8' else abs(B).astype(dt)
    if dt == 'complex128': a, b = A + 1j * B, B - 2j * A
    f = lambda x, k: m.ma.array(m.asarray(x.tolist(), dtype=dt), mask=m.asarray(k.tolist())) if how == 'mask' else m.ma.array(m.asarray(x.tolist(), dtype=dt)) if how == 'none' else m.ma.array(m.asarray(x.tolist(), dtype=dt), mask=how == 'all')
    return f(a, M), f(b, K)


def plain(x, ma):
    """What can be compared: masked entries by their place only. Whether nothing masked is kept as nomask or as an array of False is not compared: numpy.ma has no rule for it"""
    if x is ma.masked: return 'masked'
    if isinstance(x, ma.MaskedArray): k = N.asarray(N.asarray(ma.getmaskarray(x)).tolist(), dtype=bool).reshape(tuple(x.shape)); d = N.asarray(N.asarray(ma.getdata(x)).tolist()).reshape(tuple(x.shape)); return 'ma', tuple(x.shape), N.where(k, 0, d), k, x.dtype.kind
    if isinstance(x, (list, tuple)): return [plain(v, ma) for v in x]
    if hasattr(x, 'ndim') and x.ndim: return 'a', tuple(x.shape), N.asarray(x.tolist()).reshape(tuple(x.shape)), x.dtype.kind
    return x.item() if hasattr(x, 'item') else x


def alike(a, b):
    if isinstance(a, (list, tuple)): return isinstance(b, (list, tuple)) and len(a) == len(b) and all(alike(x, y) for x, y in zip(a, b))
    if isinstance(a, N.ndarray): return isinstance(b, N.ndarray) and a.shape == b.shape and N.allclose(a, b, rtol=1e-6, atol=2e-6, equal_nan=True)
    if isinstance(a, (float, complex)): return isinstance(b, (int, float, complex)) and bool(N.isclose(a, b, rtol=1e-6, equal_nan=True))
    return a == b


def same(f, *how):
    r = []
    for m in (N, V):
        try: r.append(plain(f(m, *arrs(m, *how)) if how else f(m), m.ma))
        except Exception as e: r.append(e)
    a, b = r
    if isinstance(a, Exception): assert isinstance(b, Exception), (repr(a), b); return
    if isinstance(b, Exception): raise b
    assert alike(a, b), (a, b)


def change(f):
    def g(m, x, y): x = x.copy(); f(m, x, y); return x
    return g


ONE = 'exp conjugate sin cos arctan arcsinh sinh cosh tanh abs absolute fabs negative floor ceil logical_not sqrt log log2 log10 tan arcsin arccos arccosh arctanh angle'.split()
TWO = 'add subtract multiply arctan2 equal not_equal less_equal greater_equal less greater logical_and logical_or logical_xor bitwise_and bitwise_or bitwise_xor hypot divide true_divide floor_divide remainder fmod mod maximum minimum'.split()
QUIRKS = 'arctan2 hypot sort unique intersect setxor isin in1d union setdiff round'.split() + ['sort last', 'sort front', 'sort flat', 'set hard', 'set hard cell']      # bool only: numpy.ma cannot tell True from masked when it sorts, and computes in half precision
OPS = {'+': lambda a, b: a + b, '-': lambda a, b: a - b, '*': lambda a, b: a * b, '/': lambda a, b: a / b, '//': lambda a, b: a // b, '%': lambda a, b: a % b, '**': lambda a, b: a ** b, '==': lambda a, b: a == b, '!=': lambda a, b: a != b, '<': lambda a, b: a < b, '>=': lambda a, b: a >= b, '&': lambda a, b: a & b, '|': lambda a, b: a | b, '^': lambda a, b: a ^ b}
KEEP = {f'{n} {ax} {kd}': (lambda m, a, b, n=n, ax=ax, kd=kd: getattr(a, n)(axis=ax, keepdims=kd)) for n in 'sum prod mean var std min max any all ptp count'.split() for ax in (None, 0, 1, -1) for kd in (False, True)}
MORE = {
    'ddof': lambda m, a, b: a.var(axis=0, ddof=2), 'std ddof': lambda m, a, b: a.std(axis=1, ddof=1), 'var all ddof': lambda m, a, b: a[0].var(ddof=3), 'argmax': lambda m, a, b: a.argmax(axis=0), 'argmin': lambda m, a, b: a.argmin(axis=1), 'argmin all': lambda m, a, b: a.argmin(), 'cumsum': lambda m, a, b: a.cumsum(axis=1), 'cumsum all': lambda m, a, b: a.cumsum(), 'cumprod': lambda m, a, b: a.cumprod(axis=0),
    'anom': lambda m, a, b: a.anom(axis=0), 'sort': change(lambda m, a, b: a.sort(axis=0)), 'sort last': lambda m, a, b: m.ma.sort(a), 'sort front': lambda m, a, b: m.ma.sort(a, axis=1, endwith=False), 'sort flat': lambda m, a, b: m.ma.sort(a, axis=None), 'compressed': lambda m, a, b: a.compressed(), 'filled': lambda m, a, b: a.filled(), 'filled 7': lambda m, a, b: a.filled(7), 'tolist': lambda m, a, b: a.tolist(),
    'T': lambda m, a, b: a.T, 'reshape': lambda m, a, b: a.reshape(3, 10), 'reshape F': lambda m, a, b: a.reshape((3, 10), order='F'), 'ravel': lambda m, a, b: a.ravel(), 'ravel F': lambda m, a, b: a.ravel(order='F'), 'swapaxes': lambda m, a, b: a.swapaxes(0, 1), 'repeat': lambda m, a, b: a.repeat(2, axis=1), 'take': lambda m, a, b: a.take([0, 2, 2], axis=1), 'take masked': lambda m, a, b: a[0].take(m.ma.array([0, 2], mask=[0, 1])), 'diagonal': lambda m, a, b: a.diagonal(1), 'trace': lambda m, a, b: a.trace(),
    'compress': lambda m, a, b: a.compress([True, False, True], axis=0), 'round': lambda m, a, b: a.round(0), 'clip': lambda m, a, b: a.clip(0, 2), 'nonzero': lambda m, a, b: a.nonzero(), 'astype': lambda m, a, b: a.astype('float32'), 'astype int': lambda m, a, b: a.astype('int64'), 'real': lambda m, a, b: a.real, 'imag': lambda m, a, b: a.imag, 'neg': lambda m, a, b: -a, 'abs': lambda m, a, b: abs(a), 'fill': lambda m, a, b: a.fill_value, 'min fill': lambda m, a, b: m.ma.minimum_fill_value(a), 'max fill': lambda m, a, b: m.ma.maximum_fill_value(a),
    'row': lambda m, a, b: a[1], 'cell': lambda m, a, b: [a[0, 1], a[2, 3]], 'block': lambda m, a, b: a[1:4, ::2], 'fancy': lambda m, a, b: a[[0, 2], [1, 3]], 'where mask': lambda m, a, b: a[a > 1], 'newaxis': lambda m, a, b: a[None, 0], 'iter': lambda m, a, b: [r.sum() for r in a],
    'set': change(lambda m, a, b: a.__setitem__((0, 1), 5)), 'set row': change(lambda m, a, b: a.__setitem__(1, b[2])), 'set masked': change(lambda m, a, b: a.__setitem__((slice(None), 2), m.ma.masked)), 'set where': change(lambda m, a, b: a.__setitem__(a > 1, 9)), 'set hard': change(lambda m, a, b: (a.harden_mask(), a.__setitem__(slice(0, 3), 4))), 'set hard cell': change(lambda m, a, b: (a.harden_mask(), a.__setitem__((0, 1), 4))),
    'mask =': change(lambda m, a, b: setattr(a, 'mask', [True, False] * 3)), 'mask = 1': change(lambda m, a, b: setattr(a, 'mask', True)), 'mask = no': change(lambda m, a, b: setattr(a, 'mask', m.ma.nomask)), 'put': change(lambda m, a, b: a.put([0, 7, 9], [1, 2, 3])), 'put masked': change(lambda m, a, b: a.put([0, 7, 9], m.ma.array([1, 2, 3], mask=[0, 1, 0]))), 'putmask': change(lambda m, a, b: m.ma.putmask(a, a > 0, b)), '+=': change(lambda m, a, b: a.__iadd__(b)), '*=': change(lambda m, a, b: a.__imul__(b)), '/=': change(lambda m, a, b: a.__itruediv__(b)), '**=': change(lambda m, a, b: a.__ipow__(2)),
    'dot': lambda m, a, b: a.dot(b.T), 'dot strict': lambda m, a, b: m.ma.dot(a, b.T, strict=True), 'inner': lambda m, a, b: m.ma.inner(a[0], b[0]), 'outer': lambda m, a, b: m.ma.outer(a[0], b[1]), 'add outer': lambda m, a, b: m.ma.add.outer(a[0], b[1]), 'add reduce': lambda m, a, b: m.ma.add.reduce(a, axis=1), 'multiply reduce': lambda m, a, b: m.ma.multiply.reduce(a), 'max reduce': lambda m, a, b: m.ma.maximum.reduce(a, axis=0), 'accumulate': lambda m, a, b: m.ma.add.accumulate(a, axis=1), 'power': lambda m, a, b: m.ma.power(a, -1.5), 'power 0': lambda m, a, b: m.ma.power(b, -1.0),
    'convolve': lambda m, a, b: m.ma.convolve(a[0], b[1][:3]), 'convolve quiet': lambda m, a, b: m.ma.convolve(a[0], b[1][:3], propagate_mask=False), 'correlate': lambda m, a, b: m.ma.correlate(a[0], b[1][:3], mode='same'), 'allequal': lambda m, a, b: [m.ma.allequal(a, a), m.ma.allequal(a, b), m.ma.allequal(a, a, fill_value=False)], 'allclose': lambda m, a, b: [m.ma.allclose(a, a), m.ma.allclose(a, b), m.ma.allclose(a, a, masked_equal=False)],
    'concatenate': lambda m, a, b: m.ma.concatenate([a, b]), 'concatenate 1': lambda m, a, b: m.ma.concatenate([a, m.asarray(B.tolist())], axis=1), 'stack': lambda m, a, b: m.ma.stack([a, b]), 'vstack': lambda m, a, b: m.ma.vstack([a, b[0]]), 'hstack': lambda m, a, b: m.ma.hstack([a, b]), 'dstack': lambda m, a, b: m.ma.dstack([a, b]), 'column_stack': lambda m, a, b: m.ma.column_stack([a[0], b[0]]), 'append': lambda m, a, b: m.ma.append(a, b), 'append 0': lambda m, a, b: m.ma.append(a, b, axis=0), 'expand': lambda m, a, b: m.ma.expand_dims(a, 1), 'atleast': lambda m, a, b: [m.ma.atleast_2d(a[0]), m.ma.atleast_3d(a)], 'hsplit': lambda m, a, b: list(m.ma.hsplit(a, 3)), 'diag': lambda m, a, b: [m.ma.diag(a), m.ma.diag(a[0], 1), m.ma.diagflat(a[0])], 'resize': lambda m, a, b: m.ma.resize(a, (4, 9)), 'squeeze': lambda m, a, b: a[:1].squeeze(),
    'diff': lambda m, a, b: m.ma.diff(a), 'diff 2': lambda m, a, b: m.ma.diff(a, n=2, axis=0), 'diff pre': lambda m, a, b: m.ma.diff(a, prepend=0), 'ediff1d': lambda m, a, b: m.ma.ediff1d(a), 'ediff1d ends': lambda m, a, b: m.ma.ediff1d(a, to_end=m.ma.masked, to_begin=1), 'where': lambda m, a, b: m.ma.where(a > 0, a, b), 'where masked': lambda m, a, b: m.ma.where(a > 0, a, m.ma.masked), 'where one': lambda m, a, b: m.ma.where(a > 0), 'choose': lambda m, a, b: m.ma.choose(m.asarray((B > 0).astype(int).tolist()), [a, b]),
    'count_masked': lambda m, a, b: [m.ma.count_masked(a), m.ma.count_masked(a, axis=0)], 'average': lambda m, a, b: m.ma.average(a), 'average w': lambda m, a, b: m.ma.average(a, axis=0, weights=m.asarray(W.tolist()), returned=True), 'average w1': lambda m, a, b: m.ma.average(a, axis=1, weights=[1, 2, 3, 4, 5, 6.], returned=True), 'average r': lambda m, a, b: m.ma.average(a, axis=1, returned=True), 'median': lambda m, a, b: m.ma.median(a), 'median 0': lambda m, a, b: m.ma.median(a, axis=0), 'median 1': lambda m, a, b: m.ma.median(a, axis=1, keepdims=True),
    'cov': lambda m, a, b: m.ma.cov(a), 'cov y': lambda m, a, b: m.ma.cov(a, b), 'cov cols': lambda m, a, b: m.ma.cov(a, rowvar=False, bias=True), 'corrcoef': lambda m, a, b: m.ma.corrcoef(a), 'vander': lambda m, a, b: m.ma.vander(a[0], 3), 'polyfit': lambda m, a, b: m.ma.polyfit(m.ma.arange(30.) / 9, a.ravel(), 2), 'along': lambda m, a, b: m.ma.apply_along_axis(lambda v: v.sum(), 0, a), 'along same': lambda m, a, b: m.ma.apply_along_axis(lambda v: v * 2, 1, a), 'over': lambda m, a, b: m.ma.apply_over_axes(m.ma.sum, a, [0, 1]), 'ndenumerate': lambda m, a, b: list(m.ma.ndenumerate(a)),
    'mask_rowcols': lambda m, a, b: [m.ma.mask_rowcols(b), m.ma.mask_rows(b), m.ma.mask_cols(b)], 'compress_rows': lambda m, a, b: [m.ma.compress_rows(b), m.ma.compress_cols(b), m.ma.compress_nd(b)], 'clump': lambda m, a, b: [m.ma.clump_masked(a), m.ma.clump_unmasked(a)], 'contiguous': lambda m, a, b: [m.ma.notmasked_contiguous(a), m.ma.notmasked_contiguous(a, axis=0), m.ma.notmasked_contiguous(a, axis=1)], 'edges': lambda m, a, b: [m.ma.notmasked_edges(a), m.ma.notmasked_edges(a, axis=1), m.ma.flatnotmasked_edges(a.ravel())],
    'unique': lambda m, a, b: m.ma.unique(b, return_index=True, return_inverse=True), 'intersect': lambda m, a, b: m.ma.intersect1d(a, b), 'setxor': lambda m, a, b: m.ma.setxor1d(a, b), 'isin': lambda m, a, b: m.ma.isin(a, b), 'in1d': lambda m, a, b: m.ma.in1d(a, b, invert=True).ravel(), 'union': lambda m, a, b: m.ma.union1d(a, b), 'setdiff': lambda m, a, b: m.ma.setdiff1d(a, b), 'mr_': lambda m, a, b: m.ma.mr_[a[0], 0, b[1]],
    'ones_like': lambda m, a, b: m.ma.ones_like(a), 'masked_all_like': lambda m, a, b: m.ma.masked_all_like(a), 'equal v': lambda m, a, b: m.ma.masked_equal(a, 0), 'inside': lambda m, a, b: m.ma.masked_inside(a, 1, -1), 'outside': lambda m, a, b: m.ma.masked_outside(a, -2, 2), 'greater v': lambda m, a, b: m.ma.masked_greater(a, 1), 'values': lambda m, a, b: m.ma.masked_values(a, 0), 'invalid': lambda m, a, b: m.ma.masked_invalid(a), 'where cond': lambda m, a, b: m.ma.masked_where(b > 0, a), 'getmask': lambda m, a, b: [m.ma.getmaskarray(a), m.ma.is_masked(a)], 'mask_or': lambda m, a, b: m.ma.mask_or(a.mask, b.mask),
    'np sum': lambda m, a, b: m.sum(a, axis=0), 'np mean': lambda m, a, b: m.mean(a), 'np add': lambda m, a, b: m.add(a, 1), 'np sqrt': lambda m, a, b: m.sqrt(a), 'np left': lambda m, a, b: m.asarray(B.tolist()) + a, 'np max': lambda m, a, b: m.max(a, axis=1), 'np asarray': lambda m, a, b: m.asarray(b).shape,
}


@pytest.mark.parametrize('how', ['mask', 'none', 'false', 'all'])
@pytest.mark.parametrize('dt', ['float64', 'float32', 'int64', 'int32', 'bool', 'complex128'])
def test_as_numpy(dt, how):
    wrong = []; cases = {**{n: (lambda m, a, b, n=n: getattr(m.ma, n)(a)) for n in ONE}, **{n: (lambda m, a, b, n=n: getattr(m.ma, n)(a, b)) for n in TWO}, **{'op ' + n: (lambda m, a, b, f=f: f(a, b)) for n, f in OPS.items()}, **{'op 2 ' + n: (lambda m, a, b, f=f: f(a, 2)) for n, f in OPS.items()}, **{'op r2 ' + n: (lambda m, a, b, f=f: f(2, a)) for n, f in OPS.items()}, **{'op masked ' + n: (lambda m, a, b, f=f: f(a, m.ma.masked)) for n, f in OPS.items()}, **KEEP, **MORE}
    for n, f in cases.items():
        if dt == 'bool' and (n in ONE or n in QUIRKS or n.startswith('ptp')): continue
        if dt == 'complex128' and n in ('cov', 'cov y', 'cov cols', 'corrcoef', 'trace'): continue      # numpy.ma drops the imaginary parts here
        try: same(f, dt, how)
        except Exception as e: wrong.append((n, type(e).__name__, str(e)[:230]))
    assert not wrong, f'{len(wrong)} of {len(cases)}\n' + '\n'.join(map(str, wrong))


@pytest.mark.parametrize('n', range(18))
def test_printing(n):
    F = [lambda m: m.ma.array([1.5, 2, 3], mask=[0, 1, 0]), lambda m: m.ma.array([[1.5, 2, 3], [4, 5, 6]], mask=[[0, 1, 0], [1, 1, 0]]), lambda m: m.ma.array([1, 2, 3], mask=[0, 0, 1], fill_value=7), lambda m: m.ma.array([1, 2, 3]), lambda m: m.ma.arange(30) * 1.0, lambda m: m.ma.array(m.arange(60), mask=[0, 1, 0] * 20), lambda m: m.ma.array(m.arange(1200), mask=False), lambda m: m.ma.array(m.arange(2400).reshape(40, 60), mask=False), lambda m: m.ma.masked_all(3), lambda m: m.ma.array([True, False], mask=[0, 1]), lambda m: m.ma.array(2, mask=0),
         lambda m: m.ma.array([1, 2], mask=[0, 1], dtype='float32'), lambda m: m.ma.array(m.arange(8.).reshape(2, 2, 2), mask=[[[0, 1], [0, 0]], [[1, 1], [0, 0]]]), lambda m: m.ma.masked, lambda m: m.ma.array([1 + 2j, 3], mask=[1, 0]), lambda m: m.ma.array([], dtype=float), lambda m: m.ma.array([[1, 2, 3]], mask=[[0, 0, 1]]), lambda m: m.ma.array([1e-9, 1e9], mask=[0, 0])]
    a, b = F[n](N), F[n](V); assert repr(a).replace('np.float64(1e+20)', '1e+20') == repr(b); assert str(a) == str(b)


def test_objects():
    ma = V.ma; x = ma.array([1., 2, 3], mask=[0, 1, 0], fill_value=-1); assert pickle.loads(pickle.dumps(ma.masked)) is ma.masked and copy.deepcopy(ma.masked) is ma.masked and pickle.loads(pickle.dumps(ma.nomask)) is ma.nomask
    y = pickle.loads(pickle.dumps(x)); assert y.tolist() == [1, None, 3] and y.fill_value == -1 and float(x[0]) == 1
    with pytest.raises(ma.MaskError): ma.masked[...] = 1
    with pytest.raises(ma.MaskError): ma.array([1, 2, 3], mask=[0, 1])
    with pytest.raises(TypeError): ma.array([1, 2]).__itruediv__(2)
    assert ma.array([1, ma.masked, 3]).tolist() == [1, None, 3] and (1 + ma.masked) is ma.masked and ma.array([4, 5], mask=True).sum() is ma.masked and f'{ma.masked}' == '--'
    assert [n for n in N.ma.__all__ if not hasattr(ma, n)] == [] and [n for n in 'filled mask data compressed harden_mask'.split() if not hasattr(x, n)] == []
    import vectorphile as vp; assert vp.ma is V.ma
