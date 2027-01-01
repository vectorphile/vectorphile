"""numpy.strings: operations on arrays of text, element by element."""
import vectorphile.numpy as np

__all__ = ['equal', 'not_equal', 'less', 'less_equal', 'greater', 'greater_equal', 'add', 'multiply', 'isalpha', 'isdigit', 'isspace', 'isalnum', 'islower', 'isupper', 'istitle',
           'isdecimal', 'isnumeric', 'str_len', 'find', 'rfind', 'index', 'rindex', 'count', 'startswith', 'endswith', 'lstrip', 'rstrip', 'strip', 'replace', 'expandtabs', 'center',
           'ljust', 'rjust', 'zfill', 'partition', 'rpartition', 'slice', 'upper', 'lower', 'swapcase', 'capitalize', 'title', 'mod', 'decode', 'encode', 'translate']
_slice = slice


def _text(a):
    """Text as a flat list and its shape; NumPy drops NULs at the end of an element, and so does this"""
    if isinstance(a, (str, bytes)): return [a.rstrip('\0' if isinstance(a, str) else b'\0')], ()
    a = np.asarray(getattr(a, '_a', a)); flat = a.reshape(-1).tolist()
    if any(not isinstance(v, (str, bytes)) for v in flat): raise TypeError('string operation on non-string array')
    return [v.rstrip('\0' if isinstance(v, str) else b'\0') for v in flat], tuple(a.shape)


def _numbers(a):
    if isinstance(a, int): return [int(a)], ()
    a = np.asarray(a)
    if a.dtype.kind not in 'iub': raise TypeError(f"unsupported type {a.dtype} for operand, integers are needed")
    return a.reshape(-1).tolist(), tuple(a.shape)


def _build(out, shape, kind):
    if kind == 'text':
        r = np.array(out, dtype='str') if all(isinstance(v, str) for v in out) else _objects(out)
        return r.reshape(shape)
    return np.array(out, dtype=kind).reshape(shape) if shape else out[0]


def _objects(values): return np.ObjectArray(values, None, 'O')


def _apply(f, kind, *args):
    """f over broadcast (values, shape) pairs"""
    shape = args[0][1] if all(s == args[0][1] or s == () for _, s in args) else np.broadcast_shapes(*(s for _, s in args)); n = 1
    for d in shape: n *= d
    cols = []
    for v, s in args:
        if s == shape: cols.append(v)
        elif len(v) == 1: cols.append(v * n)
        else: cols.append([v[i] for i in np.broadcast_to(np.arange(len(v)).reshape(s), shape).reshape(-1).tolist()])
    out = list(map(f, *cols))
    if kind == 'parts': return tuple(_build([p[i] for p in out], shape, 'text') for i in range(3))
    return _build(out, shape, kind)


def _like(x, sample): return x.encode('ascii') if sample and isinstance(sample[0], bytes) and isinstance(x, str) else x


def _make(name, kind, doc):
    def f(a): return _apply(lambda s: getattr(s, name)(), kind, _text(a))
    f.__name__ = f.__qualname__ = name; f.__doc__ = doc; globals()[name] = f


for _n in 'isalpha isdigit isspace isalnum islower isupper istitle isdecimal isnumeric'.split(): _make(_n, 'bool', f'str.{_n} of every element.')
for _n in 'upper lower swapcase capitalize title'.split(): _make(_n, 'text', f'str.{_n} of every element.')


def _compare(name, op):
    def f(x1, x2): return _apply(op, 'bool', _text(x1), _text(x2))
    f.__name__ = f.__qualname__ = name; f.__doc__ = f'{name}, element by element.'; globals()[name] = f


for _n, _op in dict(equal=lambda a, b: a == b, not_equal=lambda a, b: a != b, less=lambda a, b: a < b, less_equal=lambda a, b: a <= b, greater=lambda a, b: a > b, greater_equal=lambda a, b: a >= b).items():
    _compare(_n, _op)


def str_len(x):
    """The length of every element"""
    return _apply(len, 'int64', _text(x))


def add(x1, x2):
    """Joins the texts of two arrays"""
    return _apply(lambda a, b: a + b, 'text', _text(x1), _text(x2))


def multiply(a, i):
    """Repeats every element i times"""
    return _apply(lambda s, n: s * max(n, 0), 'text', _text(a), _numbers(i))


def mod(a, values):
    """a % values, element by element"""
    v = np.asarray(values)
    return _apply(lambda s, x: s % x, 'text', _text(a), (v.reshape(-1).tolist(), tuple(v.shape)))


def _search(name, kind):
    def f(a, sub, start=0, end=None):
        t = _text(a); s = _text(sub)
        if end is None: return _apply(lambda x, y, b: getattr(x, name)(y, b), kind, t, s, _numbers(start))
        return _apply(lambda x, y, b, e: getattr(x, name)(y, b, e), kind, t, s, _numbers(start), _numbers(end))
    f.__name__ = f.__qualname__ = name; f.__doc__ = f'str.{name} of every element.'; globals()[name] = f


for _n in 'find rfind index rindex count'.split(): _search(_n, 'int64')
for _n in 'startswith endswith'.split(): _search(_n, 'bool')


def _stripper(name):
    def f(a, chars=None):
        t = _text(a)
        return _apply(lambda s: getattr(s, name)(), 'text', t) if chars is None else _apply(lambda s, c: getattr(s, name)(c), 'text', t, _text(chars))
    f.__name__ = f.__qualname__ = name; f.__doc__ = f'str.{name} of every element.'; globals()[name] = f


for _n in 'strip lstrip rstrip'.split(): _stripper(_n)


def replace(a, old, new, count=-1):
    """Every old replaced by new, at most count times each"""
    return _apply(lambda s, o, n, c: s.replace(o, n, c), 'text', _text(a), _text(old), _text(new), _numbers(count))


def expandtabs(a, tabsize=8):
    """Tabs written as spaces"""
    return _apply(lambda s, n: s.expandtabs(n), 'text', _text(a), _numbers(tabsize))


def _pad(name):
    def f(a, width, fillchar=' '):
        t, c = _text(a), _text(fillchar)
        if any(len(v) != 1 for v in c[0]): raise TypeError('The fill character must be exactly one character long')
        return _apply(lambda s, n, x: getattr(s, name)(n, _like(x, t[0])), 'text', t, _numbers(width), c)
    f.__name__ = f.__qualname__ = name; f.__doc__ = f'str.{name} of every element.'; globals()[name] = f


for _n in 'ljust rjust center'.split(): _pad(_n)


def zfill(a, width):
    """Zeros in front, after a sign"""
    return _apply(lambda s, n: s.zfill(n), 'text', _text(a), _numbers(width))


def partition(a, sep):
    """Three arrays: before the first sep, sep itself, after it"""
    return _apply(lambda s, p: s.partition(p), 'parts', _text(a), _text(sep))


def rpartition(a, sep):
    """Three arrays: before the last sep, sep itself, after it"""
    return _apply(lambda s, p: s.rpartition(p), 'parts', _text(a), _text(sep))


def slice(a, start=None, stop=np._NoValue if hasattr(np, '_NoValue') else ..., step=None):
    """The part [start:stop:step] of every element; one number alone is the stop"""
    if stop is ... or stop is getattr(np, '_NoValue', ...): start, stop = None, start
    part = [([None], ()) if v is None else _numbers(v) for v in (start, stop, step)]
    if any(v == 0 for v in part[2][0]): raise ValueError('slice step cannot be zero')
    return _apply(lambda s, b, e, k: s[_slice(b, e, k)], 'text', _text(a), *part)


def encode(a, encoding=None, errors=None):
    """Text to bytes; the bytes are kept in an array of objects"""
    return _apply(lambda s: s.encode(encoding or 'utf-8', errors or 'strict'), 'text', _text(a))


def decode(a, encoding=None, errors=None):
    """Bytes to text"""
    return _apply(lambda s: s.decode(encoding or 'utf-8', errors or 'strict'), 'text', _text(a))


def translate(a, table, deletechars=None):
    """Characters exchanged by a table, as str.translate"""
    t = _text(a)
    if t[0] and isinstance(t[0][0], bytes): return _apply(lambda s: s.translate(table, deletechars or b''), 'text', t)
    return _apply(lambda s: s.translate(table), 'text', t)
