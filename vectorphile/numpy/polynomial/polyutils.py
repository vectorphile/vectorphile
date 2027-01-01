"""numpy.polynomial.polyutils: coefficient arrays, trimming and domains."""
import vectorphile.numpy as np

__all__ = ['as_series', 'trimseq', 'trimcoef', 'getdomain', 'mapdomain', 'mapparms', 'format_float']


def _coef(c, name='Coefficient array'):
    """A one-dimensional series as a list of Python numbers"""
    a = np.asarray(c)
    if a.ndim == 0: a = a.reshape(1)
    if a.ndim != 1: raise ValueError(f'{name} is not 1-d')
    if a.size == 0: raise ValueError(f'{name} is empty')
    if a.dtype.kind not in 'biufc': raise ValueError('Coefficient arrays have no common type')
    return [complex(v) for v in a.tolist()] if a.dtype.kind == 'c' else [float(v) for v in a.tolist()]


def _trim(c):
    n = len(c)
    while n > 1 and c[n - 1] == 0: n -= 1
    return c[:n]


def _array(c):
    return np.array(c, dtype='complex128' if any(isinstance(v, complex) for v in c) else 'float64')


def trimseq(seq):
    """The sequence without its trailing zeros; one element always stays"""
    n = len(seq)
    if n == 0 or seq[n - 1] != 0: return seq
    while n > 1 and seq[n - 1] == 0: n -= 1
    return seq[:n]


def as_series(alist, trim=True):
    """The inputs as one-dimensional arrays of one common type"""
    rows = [_coef(a) for a in alist]
    if trim: rows = [_trim(r) for r in rows]
    kind = 'complex128' if any(isinstance(v, complex) for r in rows for v in r) else 'float64'
    return [np.array(r, dtype=kind) for r in rows]


def trimcoef(c, tol=0):
    """The coefficients without trailing ones that are no larger than tol"""
    if tol < 0: raise ValueError('tol must be non-negative')
    c = _coef(c); keep = [i for i, v in enumerate(c) if abs(v) > tol]
    return _array(c[:keep[-1] + 1]) if keep else _array(c[:1]) * 0


def getdomain(x):
    """The smallest interval (or rectangle in the complex plane) that holds the points"""
    x = _coef(x)
    if any(isinstance(v, complex) for v in x):
        re, im = [v.real for v in x], [v.imag for v in x]
        return np.array([complex(min(re), min(im)), complex(max(re), max(im))])
    return np.array([min(x), max(x)])


def mapparms(old, new):
    """offset and scale of the line that takes the domain old to the domain new"""
    old, new = _coef(old), _coef(new); length = old[1] - old[0]
    return (old[1] * new[0] - old[0] * new[1]) / length, (new[1] - new[0]) / length


def mapdomain(x, old, new):
    """The points x moved by the line that takes old to new"""
    off, scl = mapparms(old, new)
    if hasattr(x, 'coef'): return x * scl + off                      # a series in place of numbers
    if type(x) not in (int, float, complex): x = np.asanyarray(x)
    return off + scl * x


def format_float(x, parens=False):
    """A coefficient as text, to the precision of np.set_printoptions"""
    if not isinstance(x, float): return str(x)
    opts = np.get_printoptions(); digits = opts['precision']
    if x != x: return opts['nanstr']
    if x in (float('inf'), float('-inf')): return opts['infstr']
    fixed = opts['floatmode'] == 'fixed'; how = dict(precision=digits, unique=not fixed, trim='k' if fixed else '0', sign=opts['sign'] == '+')
    if x != 0 and (abs(x) >= 1e8 or abs(x) < 10 ** min(0, -(digits - 1) // 2)):
        s = np.format_float_scientific(x, **how); return f'({s})' if parens else s
    return np.format_float_positional(x, **how)
