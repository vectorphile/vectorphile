"""vectorphile.numpy against NumPy: the results data code depends on (dtypes, return forms, values)."""
import io
import math

import pytest

np = pytest.importorskip('numpy')
import vectorphile.numpy as vnp


def same(a, b, tol=1e-9):
    """a (vectorphile) equals b (NumPy) in shape, kind and values."""
    if isinstance(b, tuple):
        assert isinstance(a, tuple) and len(a) == len(b)
        for x, y in zip(a, b):
            same(x, y, tol)
        return
    if isinstance(b, (np.generic, int, float, bool, str)) or (isinstance(b, np.ndarray) and b.ndim == 0 and not hasattr(a, 'shape')):
        b = b.item() if hasattr(b, 'item') else b
        assert not hasattr(a, 'shape') or getattr(a, 'ndim', 1) == 0, f'expected a scalar, got {a!r}'
        a = a.item() if hasattr(a, 'item') else a
        if isinstance(b, float):
            assert (math.isnan(a) and math.isnan(b)) or abs(a - b) <= tol * max(1.0, abs(b)), (a, b)
        else:
            assert a == b, (a, b)
        return
    assert tuple(a.shape) == b.shape, (a.shape, b.shape)
    kind = vnp.dtype(a.dtype).kind
    assert kind == b.dtype.kind or (kind == 'U' and b.dtype.kind == 'U'), (a.dtype, b.dtype)
    av, bv = a.tolist(), b.tolist()
    if b.dtype.kind == 'f':
        fa, fb = np.asarray(av, dtype=float), np.asarray(bv, dtype=float)
        assert np.allclose(fa, fb, rtol=tol, atol=tol, equal_nan=True), (av, bv)
    else:
        assert av == bv, (av, bv)


def test_array_dtypes_follow_numpy():
    for v in ([1, 2, 3], [1.5, 2], [True, False], ['a', 'b'], [[1, 2], [3, 4]], [1, 2.5, True], range(4), 3, 2.5):
        same(vnp.array(v), np.array(v))
    same(vnp.asarray([1, 2], dtype=vnp.float32), np.asarray([1, 2], dtype=np.float32))
    same(vnp.array(['3', '4']).astype(int), np.array(['3', '4']).astype(int))
    same(vnp.array([1, 2]).astype(str), np.array([1, 2]).astype(str))
    assert vnp.array([1.0]).dtype == vnp.float64 and vnp.array([1]).dtype == np.int64
    assert isinstance(vnp.array([1]), vnp.ndarray) and isinstance(vnp.array(['x']), vnp.ndarray)
    assert isinstance(3, vnp.integer) and not isinstance(True, vnp.integer) and isinstance(2.0, vnp.floating)
    assert vnp.issubdtype(vnp.array([1]).dtype, vnp.integer) and vnp.issubdtype(vnp.array([1.0]).dtype, vnp.floating)
    assert vnp.issubdtype(vnp.array([1.0]).dtype, vnp.number) and not vnp.issubdtype(vnp.array(['a']).dtype, vnp.number)


def test_creation():
    same(vnp.zeros(3), np.zeros(3))
    same(vnp.zeros((2, 3), dtype=vnp.int64), np.zeros((2, 3), dtype=np.int64))
    same(vnp.ones(4), np.ones(4))
    same(vnp.full(3, 7), np.full(3, 7))
    same(vnp.full((2,), 0.5), np.full((2,), 0.5))
    same(vnp.arange(5), np.arange(5))
    same(vnp.arange(1, 2, 0.25), np.arange(1, 2, 0.25))
    same(vnp.linspace(0, 1, 11), np.linspace(0, 1, 11))
    same(vnp.linspace(2, 3, 4, endpoint=False), np.linspace(2, 3, 4, endpoint=False))
    same(vnp.eye(3), np.eye(3))


def test_reductions_are_numbers():
    a = [[1.0, 2.0, 7.0], [4.0, 5.0, 6.0]]
    for f in ('sum', 'mean', 'max', 'min', 'std', 'var', 'median', 'prod', 'argmax', 'argmin'):
        same(getattr(vnp, f)(vnp.array(a)), getattr(np, f)(np.array(a)))
        if f not in ('median',):
            same(getattr(vnp, f)(vnp.array(a), axis=0), getattr(np, f)(np.array(a), axis=0))
    same(vnp.sum(vnp.array([1, 2, 3])), np.sum(np.array([1, 2, 3])))
    same(vnp.mean(vnp.array([1, 2, 4])), np.mean(np.array([1, 2, 4])))
    same(vnp.std(vnp.array([1.0, 2, 4]), ddof=1), np.std(np.array([1.0, 2, 4]), ddof=1))
    same(vnp.sum(vnp.array([True, False, True])), np.sum(np.array([True, False, True])))
    assert vnp.all(vnp.array([1, 1])) is True and vnp.any(vnp.array([0, 0])) is False
    assert f'{vnp.mean(vnp.array([1.0, 2.0])):.2f}' == '1.50'


def test_percentile_and_quantile():
    v = [3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0]
    for q in (0, 5, 25, 50, 75, 95, 100):
        same(vnp.percentile(vnp.array(v), q), np.percentile(np.array(v), q))
    same(vnp.percentile(vnp.array(v), [10, 90]), np.percentile(np.array(v), [10, 90]))
    same(vnp.quantile(vnp.array(v), 0.3), np.quantile(np.array(v), 0.3))
    m = [[1.0, 5.0, 2.0], [8.0, 3.0, 4.0]]
    same(vnp.percentile(vnp.array(m), 50, axis=1), np.percentile(np.array(m), 50, axis=1))
    same(vnp.median(vnp.array(m), axis=0), np.median(np.array(m), axis=0))


def test_unique_sort_argsort_where():
    for v in ([3, 1, 3, 2, 1], [2.5, float('nan'), 1.0, 2.5], ['b', 'a', 'c', 'a']):
        same(vnp.unique(vnp.array(v)), np.unique(np.array(v)))
        same(vnp.unique(vnp.array(v), return_counts=True), np.unique(np.array(v), return_counts=True))
        same(vnp.unique(vnp.array(v), return_inverse=True, return_index=True), np.unique(np.array(v), return_inverse=True, return_index=True))
        same(vnp.sort(vnp.array(v)), np.sort(np.array(v)))
    same(vnp.argsort(vnp.array([3, 1, 2, 1])), np.argsort(np.array([3, 1, 2, 1]), kind='stable'))
    same(vnp.argsort(vnp.array(['c', 'a', 'b'])), np.argsort(np.array(['c', 'a', 'b'])))
    a = vnp.array([1, -2, 3])
    same(vnp.where(a > 0, a, 0), np.where(np.array([1, -2, 3]) > 0, np.array([1, -2, 3]), 0))
    same(vnp.where(a > 0, 1.0, 0.0), np.where(np.array([1, -2, 3]) > 0, 1.0, 0.0))
    same(vnp.where(a > 0), np.where(np.array([1, -2, 3]) > 0))
    same(vnp.where(a > 0, 'pos', 'neg'), np.where(np.array([1, -2, 3]) > 0, 'pos', 'neg'))


def test_counting_and_bins():
    same(vnp.bincount(vnp.array([0, 1, 1, 3])), np.bincount(np.array([0, 1, 1, 3])))
    same(vnp.bincount(vnp.array([0, 1]), minlength=4), np.bincount(np.array([0, 1]), minlength=4))
    same(vnp.bincount(vnp.array([0, 1, 1]), weights=vnp.array([0.5, 1.0, 2.0])), np.bincount(np.array([0, 1, 1]), weights=np.array([0.5, 1.0, 2.0])))
    v = [0.1, 0.4, 0.4, 0.9, 1.0, 0.0, 0.55]
    same(vnp.histogram(vnp.array(v), bins=5), np.histogram(np.array(v), bins=5))
    same(vnp.histogram(vnp.array(v), bins=vnp.linspace(0, 1, 11)), np.histogram(np.array(v), bins=np.linspace(0, 1, 11)))
    same(vnp.histogram(vnp.array(v), bins=4, range=(0.2, 1.0)), np.histogram(np.array(v), bins=4, range=(0.2, 1.0)))
    same(vnp.digitize(vnp.array([0.2, 0.6]), vnp.array([0.0, 0.5, 1.0])), np.digitize(np.array([0.2, 0.6]), np.array([0.0, 0.5, 1.0])))


def test_elementwise():
    x = [0.0, 0.5, 2.0, float('nan'), float('inf')]
    for f in ('sin', 'cos', 'exp', 'isnan', 'isfinite', 'isinf', 'abs'):
        same(getattr(vnp, f)(vnp.array(x)), getattr(np, f)(np.array(x)))
    same(vnp.sqrt(vnp.array([4.0, 9.0])), np.sqrt(np.array([4.0, 9.0])))
    same(vnp.log(vnp.array([1.0, math.e])), np.log(np.array([1.0, math.e])))
    same(vnp.round(vnp.array([1.234, 5.678]), 1), np.round(np.array([1.234, 5.678]), 1))
    same(vnp.clip(vnp.array([-1.0, 0.5, 2.0]), 0, 1), np.clip(np.array([-1.0, 0.5, 2.0]), 0, 1))
    same(vnp.maximum(vnp.array([1.0, 5.0]), 3.0), np.maximum(np.array([1.0, 5.0]), 3.0))
    same(vnp.maximum(vnp.array([1, 5]), vnp.array([3, 2])), np.maximum(np.array([1, 5]), np.array([3, 2])))
    same(vnp.minimum(vnp.array([1.0, float('nan')]), 0.5), np.minimum(np.array([1.0, float('nan')]), 0.5))
    assert vnp.allclose(vnp.array([1.0, 2.0]), vnp.array([1.0, 2.0 + 1e-10]))
    assert not vnp.allclose(vnp.array([1.0]), vnp.array([1.1]))
    same(vnp.nan_to_num(vnp.array([float('nan'), 1.0])), np.nan_to_num(np.array([float('nan'), 1.0])))


def test_joins_and_shapes():
    a, b = [[1, 2], [3, 4]], [[5, 6]]
    same(vnp.concatenate([vnp.array(a), vnp.array(b)]), np.concatenate([np.array(a), np.array(b)]))
    same(vnp.concatenate([vnp.array([1, 2]), vnp.array([0.5])]), np.concatenate([np.array([1, 2]), np.array([0.5])]))
    same(vnp.concatenate([vnp.array(['a']), vnp.array(['b', 'c'])]), np.concatenate([np.array(['a']), np.array(['b', 'c'])]))
    same(vnp.stack([vnp.array([1, 2]), vnp.array([3, 4])]), np.stack([np.array([1, 2]), np.array([3, 4])]))
    same(vnp.stack([vnp.array([1, 2]), vnp.array([3, 4])], axis=1), np.stack([np.array([1, 2]), np.array([3, 4])], axis=1))
    same(vnp.vstack([vnp.array([1, 2]), vnp.array([3, 4])]), np.vstack([np.array([1, 2]), np.array([3, 4])]))
    same(vnp.hstack([vnp.array([1, 2]), vnp.array([3])]), np.hstack([np.array([1, 2]), np.array([3])]))
    same(vnp.c_[vnp.array([1, 2]), vnp.array([3, 4])], np.c_[np.array([1, 2]), np.array([3, 4])])
    same(vnp.column_stack([vnp.array([1.0, 2.0]), vnp.array([[3.0], [4.0]])]), np.column_stack([np.array([1.0, 2.0]), np.array([[3.0], [4.0]])]))
    same(vnp.ascontiguousarray(vnp.array(a).T), np.ascontiguousarray(np.array(a).T))
    same(vnp.expand_dims(vnp.array([1, 2]), 0), np.expand_dims(np.array([1, 2]), 0))
    same(vnp.repeat(vnp.array([1, 2]), 2), np.repeat(np.array([1, 2]), 2))
    same(vnp.tile(vnp.array([1, 2]), 2), np.tile(np.array([1, 2]), 2))
    for x, y in zip(vnp.array_split(vnp.arange(7), 3), np.array_split(np.arange(7), 3)):
        same(x, y)


def test_text_arrays_index_like_numpy():
    labels = vnp.array(['cat', 'dog', 'cat', 'bird'])
    ref = np.array(['cat', 'dog', 'cat', 'bird'])
    same(labels[labels == 'cat'], ref[ref == 'cat'])
    same(labels[vnp.array([2, 0])], ref[np.array([2, 0])])
    same(labels[1:3], ref[1:3])
    assert labels[1] == ref[1]
    same(labels == 'dog', ref == 'dog')
    same(vnp.isin(labels, ['cat', 'bird']), np.isin(ref, ['cat', 'bird']))
    assert labels.tolist() == ref.tolist() and len(labels) == 4
    m = vnp.array([['a', 'b'], ['c', 'd']])
    same(m[:, 1], np.array([['a', 'b'], ['c', 'd']])[:, 1])


def test_random_shapes_and_reproducibility():
    r1, r2 = vnp.random.default_rng(0), vnp.random.default_rng(0)
    assert r1.permutation(10).tolist() == r2.permutation(10).tolist()
    assert sorted(vnp.random.default_rng(1).permutation(6).tolist()) == list(range(6))
    c = vnp.random.default_rng(2).choice(100, 10, replace=False)
    assert len(set(c.tolist())) == 10 and c.dtype == vnp.int64
    assert vnp.random.default_rng(3).integers(0, 5, size=(2, 3)).shape == (2, 3)
    assert vnp.random.default_rng(3).random(4).dtype == vnp.float64
    vnp.random.seed(5)
    a = vnp.random.rand(3)
    vnp.random.seed(5)
    assert a.tolist() == vnp.random.rand(3).tolist()
    assert 0 <= vnp.random.beta(2.0, 2.0) <= 1
    assert vnp.random.randint(0, 3, size=5).shape == (5,)


def test_npy_npz_interchange(tmp_path):
    a = vnp.array([[1.5, 2.0], [3.0, 4.0]])
    b = vnp.array([1, 2, 3])
    t = vnp.array(['x', 'yy'])
    p = tmp_path / 'a.npy'
    vnp.save(p, a)
    same(vnp.load(p), np.load(p))                                 # NumPy reads what vectorphile wrote
    np.save(tmp_path / 'n.npy', np.arange(6, dtype=np.int32).reshape(2, 3))
    same(vnp.load(tmp_path / 'n.npy'), np.load(tmp_path / 'n.npy'))   # and the other way
    vnp.savez_compressed(tmp_path / 'z.npz', train=b, labels=t, w=a)
    with np.load(tmp_path / 'z.npz') as z:
        same(vnp.load(tmp_path / 'z.npz')['train'], z['train'])
        same(vnp.load(tmp_path / 'z.npz')['labels'], z['labels'])
    np.savez(tmp_path / 'n.npz', tr=np.array([3, 1]), f=np.array([True, False]), fo=np.asfortranarray(np.arange(6.0).reshape(2, 3)))
    z = vnp.load(tmp_path / 'n.npz')
    same(z['tr'], np.array([3, 1]))
    same(z['f'], np.array([True, False]))
    same(z['fo'], np.arange(6.0).reshape(2, 3))
    assert sorted(z.files) == ['f', 'fo', 'tr']
