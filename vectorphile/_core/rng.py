"""The random numbers of the library: one seeded generator (Philox, in the C core) that every module draws from."""
import math
import os
import time

from vectorphile._core._load import C as _C
from vectorphile._core.dtypes import _resolve_dtype

UNIFORM, NORMAL, BERNOULLI = range(3)
get_state, set_state = _C.rng_get_state, _C.rng_set_state


def seed(value=None) -> int:
    """Restart the generator. Without a value it starts from the clock and process id."""
    if value is None: value = time.time_ns() ^ (os.getpid() << 40)
    value = int(value) & 0xFFFFFFFFFFFFFFFF
    _C.rng_seed(value)
    return value


def _shape(shape):
    if shape is None: return ()
    if isinstance(shape, (tuple, list)): return tuple(int(s) for s in shape)
    return (int(shape),)


def _f32(shape, mode, a, b):
    from vectorphile._core.ndarray import NDArray
    buf = _C.buf('f', math.prod(shape))
    _C.rng_fill_f32(buf, mode, a, b)
    return NDArray(buf, shape)


def uniform(low=0.0, high=1.0, shape=(), dtype='float32'):
    """Numbers from [low, high)."""
    shape, dtype = _shape(shape), _resolve_dtype(dtype)
    if dtype != 'float64': return _finish(_f32(shape, UNIFORM, float(low), float(high)), dtype)
    x = _f32(shape, UNIFORM, 0.0, 1.0).astype('float64')       # 24 random bits, then 24 more behind them
    x += _f32(shape, UNIFORM, 0.0, 2.0 ** -24).astype('float64')
    x *= float(high) - float(low)
    x += float(low)
    return x


def normal(mean=0.0, std=1.0, shape=(), dtype='float32'):
    shape, dtype = _shape(shape), _resolve_dtype(dtype)
    if dtype != 'float64': return _finish(_f32(shape, NORMAL, float(mean), float(std)), dtype)
    from vectorphile._core.arith import fn
    r = fn('sqrt', fn('log', 1.0 - uniform(shape=shape, dtype='float64')) * -2.0)
    r *= fn('cos', uniform(0.0, 2.0 * math.pi, shape, 'float64'))
    r *= float(std)
    r += float(mean)
    return r


def bernoulli(p, shape, dtype='float32'):
    """1 with probability p, else 0."""
    return _finish(_f32(_shape(shape), BERNOULLI, float(p), 1.0), _resolve_dtype(dtype))


def integers(low, high=None, shape=(), dtype='int64'):
    """Integers from [low, high), or from [0, low) when high is missing."""
    from vectorphile._core.ndarray import NDArray
    if high is None: low, high = 0, low
    low, high = int(low), int(high)
    if high <= low: raise ValueError(f"no integers in [{low}, {high})")
    shape = _shape(shape)
    buf = _C.buf('q', math.prod(shape))
    _C.rng_fill_i64(buf, low, high)
    return _finish(NDArray(buf, shape, None, 'int64'), _resolve_dtype(dtype))


def permutation(n):
    """0 .. n-1 in random order."""
    from vectorphile._core.ndarray import arange
    x = arange(int(n))
    _C.rng_permute_i64(x._buf)
    return x


def random() -> float:
    """One number from [0, 1), as a Python float."""
    return uniform(shape=(), dtype='float64').item()


def _finish(x, dtype):
    return x if x.dtype is dtype else x.astype(dtype)
