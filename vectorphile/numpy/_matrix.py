"""np.matrix: the always-two-dimensional array where * is matrix multiplication and ** a matrix power."""
import sys as _sys

_np = _sys.modules[__package__]


def _from_string(s):
    rows = [[_num(tok) for tok in row.replace(',', ' ').split()] for row in s.split(';')]
    if len({len(r) for r in rows}) > 1:
        raise ValueError('Rows not the same size.')
    return rows


def _num(tok):
    try:
        return int(tok)
    except ValueError:
        try:
            return float(tok)
        except ValueError:
            return complex(tok)


class matrix:
    """np.matrix(data): a 2-D matrix from nested lists, an array, or text such as '1 2; 3 4'."""
    __array_priority__ = 3000

    def __init__(self, data, dtype=None, copy=True):
        if isinstance(data, matrix):
            a = data._a
            a = a.astype(dtype) if dtype is not None else (a.copy() if copy else a)
        else:
            if isinstance(data, str):
                data = _from_string(data)
            a = _np.array(data, dtype=dtype, copy=copy)
        if a.ndim > 2:
            if a.size and any(s != 1 for s in tuple(a.shape)[:a.ndim - 2]):
                raise ValueError('matrix must be 2-dimensional')
            a = a.reshape(tuple(a.shape)[-2:])
        elif a.ndim < 2:
            a = a.reshape((1, a.size))
        object.__setattr__(self, '_a', a)

    # ---- description
    A = property(lambda self: self._a)
    A1 = property(lambda self: self._a.reshape(-1))
    T = property(lambda self: _wrap(self._a.T))
    H = property(lambda self: _wrap(_np.conj(self._a.T) if self._a.dtype.kind == 'c' else self._a.T))
    shape = property(lambda self: tuple(self._a.shape))
    ndim = 2
    size = property(lambda self: self._a.size)
    dtype = property(lambda self: self._a.dtype)
    real = property(lambda self: _wrap(_np.real(self._a)))
    imag = property(lambda self: _wrap(_np.imag(self._a)))
    flat = property(lambda self: iter(self._a.reshape(-1).tolist()))

    @property
    def I(self):
        m, n = self.shape
        return _wrap(_np.linalg.inv(self._a) if m == n else _np.linalg.pinv(self._a))

    getA, getA1, getT, getH, getI = (lambda self: self.A), (lambda self: self.A1), (lambda self: self.T), (lambda self: self.H), (lambda self: self.I)

    def __array__(self, dtype=None, copy=None): return self._a if dtype is None else self._a.astype(dtype)
    def __len__(self): return self.shape[0]
    def __iter__(self): return (_wrap(self._a[i:i + 1]) for i in range(self.shape[0]))
    def __repr__(self): return 'matrix(' + _np.array2string(self._a, separator=', ', prefix='matrix(') + ')'
    def __str__(self): return str(self._a)
    def __bool__(self): return bool(self._a)
    def __float__(self): return float(self._a.reshape(-1)[0]) if self.size == 1 else float(self._a)
    def __int__(self): return int(self._a.reshape(-1)[0]) if self.size == 1 else int(self._a)
    def __copy__(self): return _wrap(self._a.copy())
    def __deepcopy__(self, memo): return _wrap(self._a.copy())
    __hash__ = None

    # ---- elements: results stay two-dimensional unless a single element is picked
    def __getitem__(self, index):
        out = self._a[index]
        if not hasattr(out, 'shape') or tuple(out.shape) == ():
            return out.item() if hasattr(out, 'item') else out
        if out.ndim == 1:
            column = isinstance(index, tuple) and len(index) > 1 and isinstance(index[1], int) and not isinstance(index[1], bool)
            out = out.reshape((out.size, 1)) if column else out.reshape((1, out.size))
        return _wrap(out)

    def __setitem__(self, index, value):
        self._a[index] = value._a if isinstance(value, matrix) else value

    # ---- arithmetic
    def _elem(self, other): return other._a if isinstance(other, matrix) else other

    def __mul__(self, other):
        if isinstance(other, matrix) or hasattr(other, 'shape') and tuple(other.shape) != () or isinstance(other, (list, tuple)):
            return _wrap(_np.dot(self._a, asmatrix(other)._a))
        return _wrap(self._a * other)

    def __rmul__(self, other):
        if hasattr(other, 'shape') and tuple(other.shape) != () or isinstance(other, (list, tuple)):
            return _wrap(_np.dot(asmatrix(other)._a, self._a))
        return _wrap(other * self._a)

    def __matmul__(self, other): return _wrap(_np.dot(self._a, asmatrix(other)._a))
    def __rmatmul__(self, other): return _wrap(_np.dot(asmatrix(other)._a, self._a))
    def __pow__(self, n): return _wrap(_np.linalg.matrix_power(self._a, n))
    def __add__(self, other): return _wrap(self._a + self._elem(other))
    def __radd__(self, other): return _wrap(self._elem(other) + self._a)
    def __sub__(self, other): return _wrap(self._a - self._elem(other))
    def __rsub__(self, other): return _wrap(self._elem(other) - self._a)
    def __truediv__(self, other): return _wrap(self._a / self._elem(other))
    def __rtruediv__(self, other): return _wrap(self._elem(other) / self._a)
    def __floordiv__(self, other): return _wrap(self._a // self._elem(other))
    def __mod__(self, other): return _wrap(self._a % self._elem(other))
    def __neg__(self): return _wrap(-self._a)
    def __pos__(self): return self
    def __abs__(self): return _wrap(abs(self._a))
    def __invert__(self): return _wrap(~self._a)
    def __and__(self, other): return _wrap(self._a & self._elem(other))
    def __or__(self, other): return _wrap(self._a | self._elem(other))
    def __xor__(self, other): return _wrap(self._a ^ self._elem(other))
    def __eq__(self, other): return _wrap(self._a == self._elem(other))
    def __ne__(self, other): return _wrap(self._a != self._elem(other))
    def __lt__(self, other): return _wrap(self._a < self._elem(other))
    def __le__(self, other): return _wrap(self._a <= self._elem(other))
    def __gt__(self, other): return _wrap(self._a > self._elem(other))
    def __ge__(self, other): return _wrap(self._a >= self._elem(other))

    def __imul__(self, other):
        object.__setattr__(self, '_a', (self * other)._a)
        return self

    def __iadd__(self, other):
        object.__setattr__(self, '_a', self._a + self._elem(other))
        return self

    def __isub__(self, other):
        object.__setattr__(self, '_a', self._a - self._elem(other))
        return self

    # ---- reductions keep two dimensions along an axis
    def _red(self, name, axis, *args, **kw):
        fn = getattr(_np, name)
        if axis is None:
            r = fn(self._a, *args, **kw)
            return r.item() if hasattr(r, 'item') and getattr(r, 'shape', ()) == () else r
        r = fn(self._a, *args, axis=axis, **kw)
        return _wrap(_np.expand_dims(r, axis % 2)) if hasattr(r, 'shape') else r

    def sum(self, axis=None, dtype=None, out=None): return self._red('sum', axis)
    def mean(self, axis=None, dtype=None, out=None): return self._red('mean', axis)
    def prod(self, axis=None, dtype=None, out=None): return self._red('prod', axis)
    def std(self, axis=None, dtype=None, out=None, ddof=0): return self._red('std', axis, ddof=ddof)
    def var(self, axis=None, dtype=None, out=None, ddof=0): return self._red('var', axis, ddof=ddof)
    def max(self, axis=None, out=None): return self._red('max', axis)
    def min(self, axis=None, out=None): return self._red('min', axis)
    def argmax(self, axis=None, out=None): return self._red('argmax', axis)
    def argmin(self, axis=None, out=None): return self._red('argmin', axis)
    def any(self, axis=None, out=None): return self._red('any', axis)
    def all(self, axis=None, out=None): return self._red('all', axis)
    def ptp(self, axis=None, out=None): return self._red('ptp', axis)
    def cumsum(self, axis=None, dtype=None, out=None): return _wrap(_np.cumsum(self._a, axis=axis))
    def cumprod(self, axis=None, dtype=None, out=None): return _wrap(_np.cumprod(self._a, axis=axis))

    # ---- shape
    def tolist(self): return self._a.tolist()
    def item(self, *args): return self._a.item(*args)
    def copy(self, order='C'): return _wrap(self._a.copy())
    def astype(self, dtype, **kw): return _wrap(self._a.astype(dtype))
    def flatten(self, order='C'): return _wrap(self._a.reshape((1, self.size)).copy())
    def ravel(self, order='C'): return _wrap(self._a.reshape((1, self.size)))
    def reshape(self, *shape, **kw): return _wrap(self._a.reshape(*shape))
    def transpose(self, *axes): return self.T
    def squeeze(self, axis=None): return _wrap(_np.squeeze(self._a, axis))
    def dot(self, other): return self * asmatrix(other)
    def trace(self, offset=0): return _np.trace(self._a, offset)
    def diagonal(self, offset=0): return _wrap(_np.diagonal(self._a, offset))
    def conj(self): return _wrap(_np.conj(self._a))
    conjugate = conj
    def round(self, decimals=0): return _wrap(_np.round(self._a, decimals))
    def clip(self, a_min=None, a_max=None): return _wrap(_np.clip(self._a, a_min, a_max))
    def nonzero(self): return _np.nonzero(self._a)
    def fill(self, value): self._a[...] = value
    def sort(self, axis=-1): object.__setattr__(self, '_a', _np.sort(self._a, axis=axis))
    def argsort(self, axis=-1): return _wrap(_np.argsort(self._a, axis=axis))
    def view(self, kind=None): return self._a if kind is _np.ndarray else self
    def __getattr__(self, name):
        if name.startswith('__'):
            raise AttributeError(name)
        return getattr(object.__getattribute__(self, '_a'), name)


def _wrap(a):
    m = object.__new__(matrix)
    a = _np.asarray(a)
    if a.ndim != 2:
        a = a.reshape((1, a.size)) if a.ndim < 2 else a.reshape(tuple(a.shape)[-2:])
    object.__setattr__(m, '_a', a)
    return m


def asmatrix(data, dtype=None):
    """data as a matrix, without copying when it already is an array."""
    if isinstance(data, matrix) and dtype is None:
        return data
    return matrix(data, dtype=dtype, copy=False)


def bmat(obj, ldict=None, gdict=None):
    """A matrix built from blocks: nested lists of matrices/arrays, or text naming variables ('A B; C D')."""
    if isinstance(obj, str):
        import inspect
        frame = inspect.currentframe().f_back
        while frame is not None and frame.f_globals.get('__name__', '').startswith('vectorphile.numpy'):
            frame = frame.f_back
        glob = gdict if gdict is not None else (frame.f_globals if frame else {})
        loc = ldict if ldict is not None else (frame.f_locals if frame else {})
        rows = []
        for row in obj.split(';'):
            names = row.replace(',', ' ').split()
            try:
                rows.append([loc[n] if n in loc else glob[n] for n in names])
            except KeyError as e:
                raise NameError(f'name {e.args[0]!r} is not defined') from None
        obj = rows
    if isinstance(obj, (list, tuple)) and obj and isinstance(obj[0], (list, tuple)):
        return _wrap(_np.concatenate([_np.concatenate([asmatrix(b)._a for b in row], axis=1) for row in obj], axis=0))
    if isinstance(obj, (list, tuple)):
        return _wrap(_np.concatenate([asmatrix(b)._a for b in obj], axis=1))
    return asmatrix(obj)
