"""Buffers with undefined contents. The pool is part of the C core, which takes a buffer back when its array goes away."""
from vectorphile._core._load import C as _C

alloc = _C.buf                                                 # alloc(type code, n)
clear = _C.buf_clear


def alloc_f32(n: int):
    return alloc('f', n)


def release(buf) -> None:
    """Nothing to do: the last reference to a buffer returns it to the pool."""
