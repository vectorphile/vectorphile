"""numpy.char: the older names for numpy.strings, with a few of its own."""
import vectorphile.numpy as np
from . import strings as _s
from .strings import *  # noqa: F401,F403
from .strings import _apply, _numbers, _objects, _text

__all__ = [n for n in _s.__all__ if n != 'slice'] + ['join', 'split', 'rsplit', 'splitlines', 'array', 'asarray', 'compare_chararrays', 'chararray']
del slice  # noqa: F821  (numpy.char has none)


def _stripped(name):
    def f(x1, x2):
        a, b = _text(x1), _text(x2); a = [v.rstrip() for v in a[0]], a[1]; b = [v.rstrip() for v in b[0]], b[1]
        op = {'equal': lambda p, q: p == q, 'not_equal': lambda p, q: p != q, 'less': lambda p, q: p < q, 'less_equal': lambda p, q: p <= q, 'greater': lambda p, q: p > q, 'greater_equal': lambda p, q: p >= q}[name]
        return _apply(op, 'bool', a, b)
    f.__name__ = f.__qualname__ = name; f.__doc__ = f'{name}, without the spaces at the end.'; globals()[name] = f


for _n in 'equal not_equal less less_equal greater greater_equal'.split(): _stripped(_n)


def partition(a, sep):
    """Before the first sep, sep, after it, along a new last axis"""
    return np.stack([np.asarray(p) for p in _s.partition(a, sep)], axis=-1)


def rpartition(a, sep):
    """Before the last sep, sep, after it, along a new last axis"""
    return np.stack([np.asarray(p) for p in _s.rpartition(a, sep)], axis=-1)


def multiply(a, i):
    """Repeats every element i times"""
    try: return _s.multiply(a, i)
    except TypeError: raise ValueError('Can only multiply by integers') from None


def join(sep, seq):
    """sep between the characters of every element"""
    return _apply(lambda p, s: p.join(s), 'text', _text(sep), _text(seq))


def _lists(f, a):
    v, shape = _text(a); return _objects([f(s) for s in v]).reshape(shape)


def split(a, sep=None, maxsplit=None):
    """A list of words for every element"""
    return _lists(lambda s: s.split(sep, -1 if maxsplit is None else maxsplit), a)


def rsplit(a, sep=None, maxsplit=None):
    """A list of words for every element, split from the right"""
    return _lists(lambda s: s.rsplit(sep, -1 if maxsplit is None else maxsplit), a)


def splitlines(a, keepends=None):
    """A list of lines for every element"""
    return _lists(lambda s: s.splitlines(bool(keepends)), a)


def compare_chararrays(a1, a2, cmp, rstrip):
    """Compares with '<', '<=', '==', '>=', '>' or '!='; rstrip leaves spaces at the end out"""
    names = {'==': 'equal', '!=': 'not_equal', '<': 'less', '<=': 'less_equal', '>': 'greater', '>=': 'greater_equal'}
    if cmp not in names: raise ValueError("comparison must be '==', '!=', '<', '>', '<=', '>='")
    return (globals()[names[cmp]] if rstrip else getattr(_s, names[cmp]))(a1, a2)


class chararray:
    """An array of text with the string functions as methods; spaces at the end do not count"""
    __array_priority__ = 100

    def __init__(self, shape, itemsize=1, unicode=False, buffer=None, offset=0, strides=None, order='C'):
        if buffer is not None: raise TypeError('chararray from a buffer is not supported; use numpy.char.array')
        self._a = np.full(shape, '', dtype='str')

    @classmethod
    def _of(cls, a):
        r = cls.__new__(cls); r._a = a; return r

    shape = property(lambda self: self._a.shape)
    ndim = property(lambda self: self._a.ndim)
    size = property(lambda self: self._a.size)
    dtype = property(lambda self: self._a.dtype)
    T = property(lambda self: chararray._of(self._a.T))

    def __array__(self, dtype=None, copy=None): return self._a
    def tolist(self): return self._a.tolist()
    def __len__(self): return len(self._a)
    def __iter__(self): return (self[i] for i in range(len(self)))
    def __repr__(self): return 'chararray' + np.array_repr(self._a)[5:]
    def __str__(self): return np.array_str(self._a)

    def __getitem__(self, i):
        r = self._a[i]
        return r.rstrip() if isinstance(r, (str, bytes)) else chararray._of(r)

    def __setitem__(self, i, v): self._a[i] = getattr(v, '_a', v)
    def argsort(self, axis=-1, kind=None, order=None): return self._a.argsort(axis)
    def __add__(self, o): return _wrap(_s.add(self, getattr(o, '_a', o)))
    def __radd__(self, o): return _wrap(_s.add(o, self))
    def __mul__(self, i): return _wrap(multiply(self, i))
    __rmul__ = __mul__
    def __mod__(self, i): return _wrap(_s.mod(self._a, i))
    __hash__ = None


def _wrap(r): return chararray._of(r) if getattr(getattr(r, 'dtype', None), 'kind', '') in ('U', 'S') else r


def _method(name):
    def f(self, *a, **k): return _wrap(globals()[name](self._a, *a, **k))
    f.__name__ = name; f.__doc__ = globals()[name].__doc__; setattr(chararray, name, f)


for _n in ('capitalize center count decode encode endswith expandtabs find index isalnum isalpha isdigit islower isspace istitle isupper ljust lower lstrip partition replace rfind rindex rjust rpartition rsplit '
           'rstrip split splitlines startswith strip swapcase title translate upper zfill isnumeric isdecimal').split(): _method(_n)
for _n, _d in dict(__eq__='equal', __ne__='not_equal', __lt__='less', __le__='less_equal', __gt__='greater', __ge__='greater_equal').items():
    setattr(chararray, _n, (lambda name: lambda self, o: globals()[name](self._a, getattr(o, '_a', o)))(_d))
chararray.join = lambda self, seq: _wrap(join(self._a, seq))


def array(obj, itemsize=None, copy=True, unicode=None, order=None):
    """Text, or numbers turned into text, as a chararray"""
    a = np.array(getattr(obj, '_a', obj)); a = a if a.dtype.kind in 'UO' else a.astype('str')
    if a.dtype.kind == 'O' and all(isinstance(v, str) for v in a.reshape(-1).tolist()): a = a.astype('str')
    if itemsize: a = _apply(lambda s: s[:itemsize], 'text', _text(a))
    return chararray._of(a)


def asarray(obj, itemsize=None, unicode=None, order=None):
    """array() that leaves a chararray as it is"""
    return obj if isinstance(obj, chararray) and not itemsize else array(obj, itemsize, copy=False, unicode=unicode, order=order)
