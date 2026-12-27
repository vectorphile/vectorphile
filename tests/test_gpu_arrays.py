"""Arrays on an NVIDIA GPU (vectorphile.gpu, _core/_vp_gpu): every result must equal the one computed on the CPU."""
import subprocess
import sys

import numpy as np
import pytest

import vectorphile as vp
from vectorphile import gpu

pytestmark = pytest.mark.skipif(gpu.device() is None, reason='no NVIDIA GPU')
rng = np.random.default_rng(0)


@pytest.fixture(autouse=True)
def on(monkeypatch): monkeypatch.setattr(gpu, '_CUDA_OK', True)


def put(a): return gpu.to_gpu(vp._core.ndarray.array(np.ascontiguousarray(a)))


def same(g, want, rtol=1e-5, atol=1e-5):
    assert isinstance(g, gpu.GArray) and g._nd is None, 'computed on the CPU'
    got = np.asarray(gpu.to_cpu(g))
    assert got.shape == np.shape(want) and got.dtype == np.float32
    np.testing.assert_allclose(got, want, rtol=rtol, atol=atol)


@pytest.mark.parametrize('sa,sb', [((5, 7), (5, 7)), ((3, 1, 5), (4, 1)), ((7, 1), (1, 9)), ((2, 3, 4, 5), (3, 1, 5)), ((6, 2), (1,)), ((0, 3), (1, 3))])
def test_arithmetic(sa, sb):
    a, b = rng.normal(size=sa).astype('f'), (rng.random(sb) + .5).astype('f')
    A, B = put(a), put(b)
    for f in (lambda x, y: x + y, lambda x, y: x - y, lambda x, y: x * y, lambda x, y: x / y, lambda x, y: x % y, lambda x, y: abs(x) ** y): same(f(A, B), f(a, b))
    for f in (lambda x: 2 - x, lambda x: x - 2, lambda x: 3 / (abs(x) + 1), lambda x: -x, lambda x: 2 ** x, lambda x: x * 0.5): same(f(A), f(a))


@pytest.mark.parametrize('sa,sb', [((3, 4), (4, 5)), ((65, 17), (17, 129)), ((200, 130), (130, 1)), ((6, 9, 16), (6, 16, 8)), ((6, 9, 16), (16, 8)), ((9, 16), (2, 3, 16, 8)), ((4, 0), (0, 3))])
def test_matmul(sa, sb):
    a, b = rng.normal(size=sa).astype('f'), rng.normal(size=sb).astype('f')
    same(put(a) @ put(b), a @ b, atol=1e-4)


def test_functions_and_shapes():
    a = rng.normal(size=(4, 6, 50)).astype('f')
    A, e = put(a), np.exp(a - a.max(-1, keepdims=True))
    same(A.softmax(-1), e / e.sum(-1, keepdims=True))
    same(A.relu(), np.maximum(a, 0))
    same(A.sigmoid(), 1 / (1 + np.exp(-a)))
    same(A.transpose((2, 0, 1)), a.transpose(2, 0, 1))
    same(A.T, a.T)
    same(A.reshape(24, -1) + 1, a.reshape(24, -1) + 1)
    with pytest.raises(ValueError): A.transpose((0, 0, 1))


@pytest.mark.parametrize('shape', [(10,), (3, 20001), (5000, 7), (2, 3, 4, 5)])
def test_reductions(shape):
    a = rng.normal(size=shape).astype('f')
    A = put(a)
    for axis in (None, 0, -1, (0, len(shape) - 1) if len(shape) > 1 else 0):
        for keep in (False, True):
            same(A.sum(axis, keepdims=keep), a.astype('d').sum(axis, keepdims=keep), atol=1e-3)
            same(A.max(axis, keepdims=keep), a.max(axis, keepdims=keep))
            same(A.min(axis, keepdims=keep), a.min(axis, keepdims=keep))
    b = a.copy(); b.flat[-1] = np.nan
    assert np.isnan(np.asarray(gpu.to_cpu(put(b).max()))) and np.isnan(np.asarray(gpu.to_cpu(put(b).sum())))


def test_other_types_stay_on_the_cpu():
    a = np.arange(6).reshape(2, 3)
    r = put(a) + put(a)
    assert np.array_equal(np.asarray(gpu.to_cpu(r)), a + a) and r.dtype == 'int64'


def test_memory_is_reused_and_returned():
    C = gpu.device()
    a = put(np.ones(1 << 20, 'f'))
    before = C.cache_info()
    for _ in range(50): b = a + a
    used, held, _ = C.cache_info()
    assert used - before[0] <= 5 << 20 and held - before[1] <= 10 << 20
    del b
    C.empty_cache()
    used, held, _ = C.cache_info()
    assert used == held


def test_refusals():
    C = gpu.device()
    b = C.alloc(16)
    for f in (lambda: C.unary('neg', (5,), (b, 0, (1,))), lambda: C.unary('neg', (4,), (b, 1, (1,))), lambda: C.unary('none', (4,), (b, 0, (1,))), lambda: C.gemm(1, 4, 4, 4, (b, 0, (0, 4, 1)), (b, 0, (0, 4, 1)))):
        with pytest.raises(ValueError): f()
    with pytest.raises(MemoryError): C.alloc(1 << 45)


def test_device_information():
    assert vp.cuda.device_count() >= 1 and vp.cuda.get_device_name(0) not in ('', 'unknown')
    m = vp.cuda.memory_info(0)
    assert 0 < m['free'] <= m['total']


def test_tensors_stay_on_the_cpu_unless_asked():
    code = 'import vectorphile as vp; print(vp.cuda.is_available(), vp.ones(2).to("cuda").device)'
    import os
    env = {k: v for k, v in os.environ.items() if k != 'VECTORPHILE_GPU'}
    run = lambda e: subprocess.run([sys.executable, '-c', code], env=e, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=60).stdout.split()
    assert run(env) == ['False', 'cpu']
    assert run({**env, 'VECTORPHILE_GPU': '1'})[0] == 'True'
