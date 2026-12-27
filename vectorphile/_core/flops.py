"""Floating-point operation counting for vectorphile.utils.flop_counter. The compute kernels (matmul, linear, convolution,
attention) report here; `active` stays [0] unless a counter is open, so the check they make costs one list read."""
import threading

active = [0]
_tl = threading.local()


def add_matmul(n):
    """From ops.matmul: counted unless the @ wrapper below already counts this product."""
    if not getattr(_tl, 'inner', 0):
        add(n)


def add(n):
    """Adds n operations to the counters open in this thread (a counter in another thread is not touched)."""
    for c in getattr(_tl, 'stack', ()):
        c._add(int(n))


_lock = threading.Lock()
_saved = {}


def _counting(orig):
    import math

    def matmul(a, b):
        _tl.inner = getattr(_tl, 'inner', 0) + 1   # ops.matmul, if the native slot falls back to it, does not count again
        try:
            r = orig(a, b)
        finally:
            _tl.inner -= 1
        if r is not NotImplemented and getattr(_tl, 'stack', None):
            add(2 * math.prod(r.shape) * (a.shape[-1] if a.ndim else 1))
        return r
    return matmul


def push(c):
    """Opens counter c in this thread. Tensor @ runs in the native extension; while any counter is open it goes through a
    counting wrapper instead (other threads pass straight through it)."""
    st = getattr(_tl, 'stack', None)
    if st is None:
        st = _tl.stack = []
    with _lock:
        if not active[0]:
            from vectorphile.core.tensor import Tensor
            _saved['matmul'] = Tensor.__dict__.get('__matmul__')
            Tensor.__matmul__ = _counting(Tensor.__matmul__)
        active[0] += 1
    st.append(c)


def pop(c):
    _tl.stack.remove(c)
    with _lock:
        active[0] -= 1
        if not active[0]:
            from vectorphile.core.tensor import Tensor
            orig = _saved.pop('matmul', None)
            if orig is None:
                del Tensor.__matmul__
            else:
                Tensor.__matmul__ = orig
