"""What the modules of vectorphile.scipy have in common"""
from __future__ import annotations
import functools

import vectorphile.numpy as np
from vectorphile._core.complex import ComplexNDArray
from vectorphile._core.ndarray import NDArray


def is_tensor(x): return hasattr(x, 'requires_grad') and hasattr(x, '_data')
def _in(x):
    if is_tensor(x): return np.asarray(x._cpu_data() if hasattr(x, '_cpu_data') else x._data)
    return type(x)(_in(v) for v in x) if type(x) in (list, tuple) and x and any(map(is_tensor, x)) else x


def _back(x):
    from vectorphile.core.tensor import Tensor
    if isinstance(x, (NDArray, ComplexNDArray)): return Tensor(x)
    if type(x) in (list, tuple): return type(x)(map(_back, x))
    return x


def tensors(f):
    """Lets a function of arrays take tensors too, and then return tensors"""
    @functools.wraps(f)
    def g(*a, **k):
        if any(is_tensor(v) or type(v) in (list, tuple) and any(map(is_tensor, v)) for v in (*a, *k.values())): return _back(f(*map(_in, a), **{n: _in(v) for n, v in k.items()}))
        return f(*a, **k)
    return g


def public(ns, *skip):
    """__all__ of a module: what is defined in it and not hidden; its functions are made to take tensors"""
    out = []
    for n, v in list(ns.items()):
        if n[0] == '_' or getattr(v, '__module__', None) != ns['__name__'] or n in skip: continue
        if type(v).__name__ == 'function': ns[n] = tensors(v)
        out.append(n)
    return out


def f64(x):
    """As an array of doubles (complex numbers stay complex)"""
    a = np.asarray(_in(x)); return a if a.dtype.kind == 'c' else a if a.dtype == 'float64' else a.astype('float64')


def real(x):
    a = f64(x)
    if a.dtype.kind == 'c': raise TypeError('this function takes real numbers')
    return a


def scalar(r): return r.item() if isinstance(r, (NDArray, ComplexNDArray)) and r.ndim == 0 else r


class Result(tuple):
    """A tuple whose values also have names; with(...) more names that are not part of the tuple"""
    def __new__(cls, pairs, more=()):
        self = tuple.__new__(cls, [v for _, v in pairs]); self.__dict__.update(pairs); self.__dict__.update(more); return self
    def __repr__(self): return 'Result(' + ', '.join(f'{k}={v!r}' for k, v in self.__dict__.items()) + ')'
    def __reduce__(self): return _result, (dict(self.__dict__), len(self))


def _result(d, n): items = list(d.items()); return Result(items[:n], dict(items[n:]))
def result(*names, **kw):
    """result('statistic', 'pvalue', statistic=1, pvalue=2, df=3): the names given first make the tuple"""
    names = names or tuple(kw); return Result([(n, kw[n]) for n in names], {k: v for k, v in kw.items() if k not in names})
