"""The seven sparse formats, as arrays (csr_array: * works on elements) and as matrices (csr_matrix: * is the matrix product).

Every format can become coordinates (tocoo) and be made from them; arithmetic runs on compressed rows. Indices are int64."""
from __future__ import annotations
import operator
import warnings

import vectorphile.numpy as np
from vectorphile._core import _vp_spm as _S
from vectorphile.scipy._base import _back, _in, is_tensor

NDArray = np.ndarray
_NAMES = {'csr': 'Compressed Sparse Row', 'csc': 'Compressed Sparse Column', 'coo': 'COOrdinate', 'bsr': 'Block Sparse Row', 'dia': 'DIAgonal', 'lil': 'List of Lists', 'dok': 'Dictionary Of Keys'}
_FORMATS = ('csr', 'csc', 'coo', 'bsr', 'dia', 'lil', 'dok')


class SparseWarning(Warning): pass
class SparseEfficiencyWarning(SparseWarning): pass


# ---------------------------------------------------------------- small helpers
def _ints(x): a = np.asarray(x); return a.astype('int64') if a.dtype != 'int64' or not a.size else a
def _b(a, dtype='int64'): return (a if a.dtype == dtype else a.astype(dtype)).contiguous()._get_buf()
def _i64(b): return np.frombuffer(b, dtype='int64')
def _f64(b): return np.frombuffer(b, dtype='float64')
def _cplx(a): return a.dtype.kind == 'c'
def _zbuf(a):
    """Complex numbers as pairs of doubles"""
    z = np.zeros(2 * a.size); r = a.reshape(-1); z[0::2] = r.real.astype('float64'); z[1::2] = r.imag.astype('float64'); return z._get_buf()
def _unz(b, shape=-1): z = _f64(b); return (z[0::2] + 1j * z[1::2]).reshape(shape)
def _isnum(x): return np.isscalar(x) or isinstance(x, (int, float, complex)) or getattr(x, 'ndim', None) == 0 and not issparse(x)
def issparse(x):
    """Is x a sparse array or matrix?"""
    return isinstance(x, _Sparse)
def isspmatrix(x):
    """Is x a sparse matrix (not a sparse array)?"""
    return isinstance(x, spmatrix)


def _norm_shape(s, nd=None):
    s = (s,) if isinstance(s, int) else tuple(operator.index(v) for v in s)
    if any(v < 0 for v in s): raise ValueError("'shape' elements cannot be negative")
    if nd and len(s) not in nd: raise ValueError(f'shape must have {" or ".join(map(str, nd))} dimensions, got {s}')
    return s


def _order(i, j, m, n): p, q, dup = _S.order(_b(i), _b(j), m, n); return _i64(p), _i64(q), dup


def _group(v, first, op=np.add):
    """op over the runs of v that begin at first"""
    if not first.size: return v[:0]
    if v.dtype.kind == 'b' and op is np.add: op = np.logical_or; return np.add.reduceat(v.astype('int64'), first) > 0
    r = np.asarray(op.reduceat(v, first)); return r if r.dtype == v.dtype else r.astype(v.dtype)


def _wide(v):
    """Values as the kernels take them, float64 (1) or int64 (0); None for complex and uint64"""
    k = v.dtype.kind; return None if k not in 'fiub' or v.dtype == 'uint64' else (_b(v, 'float64' if k == 'f' else 'int64'), int(k == 'f'))
def _narrow(r, real, t):
    p, j, v = r; v = np.frombuffer(v, dtype='float64' if real else 'int64'); return _i64(p), _i64(j), v if v.dtype == t else v != 0 if t.kind == 'b' else v.astype(t)


def _compress(i, j, v, m, n, op=np.add):
    """Coordinates into compressed rows with sorted columns; entries in the same place are combined"""
    w = _wide(v) if op is np.add else None
    if w: return _narrow(_S.compress(_b(i), _b(j), w[0], m, n, w[1]), w[1], v.dtype)
    p, q, dup = _order(i, j, m, n); j, v = j[q], v[q]
    if dup:
        i = i[q]; new = np.ones(i.size, dtype=bool); new[1:] = (i[1:] != i[:-1]) | (j[1:] != j[:-1]); at = np.flatnonzero(new)
        v = _group(v, at, op); j = j[at]; p = np.concatenate([np.zeros(1, dtype='int64'), np.cumsum(np.bincount(i[at], minlength=m))]).astype('int64')
    return p, j, v


def _spread(p): return np.repeat(np.arange(p.size - 1), np.diff(p)).astype('int64') if p.size > 1 else np.zeros(0, dtype='int64')
def _gather(p, rows):
    """Positions of all entries of the given rows, row after row, and the new pointer"""
    a = p[rows]; k = p[rows + 1] - a; q = np.concatenate([np.zeros(1, dtype='int64'), np.cumsum(k)]).astype('int64')
    return (np.repeat(a - q[:-1], k) + np.arange(int(q[-1]))).astype('int64') if rows.size else np.zeros(0, dtype='int64'), q


def _member(keys, table):
    """For sorted table: position of every key, and whether it is there"""
    if not table.size: return np.zeros(keys.shape, dtype='int64'), np.zeros(keys.shape, dtype=bool)
    k = np.minimum(np.searchsorted(table, keys), table.size - 1); return k, table[k] == keys


def _dtype(x): return np.dtype(x) if x is not None else None
def _rt(*a): return np.result_type(*a)


def _parts(f, x, y):
    """A bilinear f on real numbers, used for complex ones"""
    cx, cy = _cplx(x), _cplx(y)
    if not cx and not cy: return f(x, y)
    a, b = (x.real, x.imag) if cx else (x, None), (y.real, y.imag) if cy else (y, None)
    re, im = f(a[0], b[0]), None
    if b[1] is not None: im = f(a[0], b[1])
    if a[1] is not None: t = f(a[1], b[0]); im = t if im is None else im + t
    if a[1] is not None and b[1] is not None: re = re - f(a[1], b[1])
    return re + 1j * im


# ---------------------------------------------------------------- what all formats share
class _Sparse:
    __array_priority__ = 10.1e4
    __array_ufunc__ = None
    __hash__ = object.__hash__
    format = 'und'

    # shape and type
    @property
    def shape(self): return self._shape
    @shape.setter
    def shape(self, s): n = self.reshape(s); self.__dict__.update(n.__dict__)
    @property
    def ndim(self): return len(self._shape)
    @property
    def dtype(self): return self.data.dtype
    @property
    def nnz(self): return self.getnnz()
    @property
    def size(self): return self.getnnz()
    @property
    def T(self): return self.transpose()
    @property
    def mT(self): return self.swapaxes(-1, -2) if self.ndim > 2 else self.transpose()
    @property
    def real(self): return self._with(self.data.real)
    @property
    def imag(self): return self._with(self.data.imag)
    def __len__(self): raise TypeError('sparse array length is ambiguous; use getnnz() or shape[0]')
    def __bool__(self):
        if all(s == 1 for s in self.shape): return bool(self.nnz and self.toarray().item())
        raise ValueError('The truth value of an array with more than one element is ambiguous. Use a.any() or a.all().')
    def __repr__(self):
        kind = 'sparse array' if isinstance(self, sparray) else 'sparse matrix'
        return f"<{_NAMES[self.format]} {kind} of dtype '{self.dtype}'\n\twith {self.nnz} stored elements and shape {self.shape}>"
    def __str__(self):
        c = self.tocoo(); k = min(c.nnz, 50); rows = zip(*(x[:k].tolist() for x in c.coords)); return repr(self) + '\n  Coords\tValues\n' + '\n'.join(f'  {tuple(r)}\t{v}' for r, v in zip(rows, c.data[:k].tolist())) + ('\n  :\t:' if c.nnz > k else '')

    # which class a result gets
    @classmethod
    def _of(cls, fmt): return _CLASSES[fmt, issubclass(cls, sparray)]
    def _new(self, fmt, *a, **k): return self._of(fmt)(*a, **k)
    def _coo(self, coords, data, shape, fmt=None):
        c = self._of('coo').__new__(self._of('coo')); c.coords = tuple(coords); c.data = data; c._shape = tuple(shape); c.has_canonical_format = False
        return c.asformat(fmt) if fmt else c
    def _csr(self, p, j, v, shape):
        c = self._of('csr').__new__(self._of('csr')); c.indptr, c.indices, c.data, c._shape = p, j, v, tuple(shape); return c

    # conversions
    def asformat(self, fmt, copy=False):
        if fmt is None or fmt == self.format: return self.copy() if copy else self
        if fmt not in _FORMATS: raise ValueError(f'Format {fmt} is unknown.')
        return getattr(self, 'to' + fmt)()
    def tocsr(self, copy=False):
        c = self.tocoo()
        if self.ndim > 2: raise ValueError(f'Cannot convert. CSR must be 1D or 2D. Got {self.ndim}D')
        i, j = c._pair(); m, n = c._two(); return self._csr(*_compress(i, j, c.data, m, n), self.shape)
    def tocsc(self, copy=False):
        if self.ndim != 2: raise ValueError('CSC arrays must be 2-dimensional')
        c = self.tocoo(); p, j, v = _compress(c.coords[1], c.coords[0], c.data, self.shape[1], self.shape[0]); r = self._of('csc').__new__(self._of('csc')); r.indptr, r.indices, r.data, r._shape = p, j, v, self.shape; return r
    def tobsr(self, blocksize=None, copy=False): return self._new('bsr', self, blocksize=blocksize)
    def todia(self, copy=False): return self._new('dia', self)
    def tolil(self, copy=False): return self._new('lil', self)
    def todok(self, copy=False): return self._new('dok', self)
    def toarray(self, order=None, out=None):
        c = self.tocoo(); r = np.zeros(self.shape, dtype=self.dtype) if out is None else out
        if out is not None:
            if tuple(out.shape) != self.shape: raise ValueError('out array must be of the right shape')
            out[...] = 0
        if c.data.size:
            c = c._summed(); r[c.coords] = c.data
        return r
    def todense(self, order=None, out=None): return self.toarray(order, out)
    def tolist(self): return self.toarray().tolist()
    def to_tensor(self): from vectorphile.core.tensor import Tensor; return Tensor(self.toarray())
    def copy(self): return self._with(self.data.copy())
    def astype(self, dtype, casting='unsafe', copy=True):
        d = np.dtype(dtype)
        if not np.can_cast(self.dtype, d, casting): raise TypeError(f'Cannot cast from {self.dtype} to {d} according to the rule {casting!r}')
        return self._with(self.data.astype(d)) if copy or d != self.dtype else self
    def conjugate(self, copy=True): return self._with(np.conj(self.data)) if _cplx(self.data) else self.copy() if copy else self
    conj = conjugate
    def getformat(self): return self.format
    def get_shape(self): return self.shape
    def set_shape(self, s): self.shape = s
    def getmaxprint(self): return 50
    def getH(self): return self.transpose().conjugate()
    H = property(getH)

    # structure
    def _cr(self):
        """Compressed rows without duplicates, 1-D ones as one row"""
        return (self if self.format == 'csr' else self.tocsr())._canon()
    def getnnz(self, axis=None):
        if axis is None: return int(self.data.size)
        i, j = self.tocoo().coords; a = axis % 2; return np.bincount(j if a == 0 else i, minlength=self.shape[1 - a])
    def count_nonzero(self, axis=None):
        c = self.tocoo()._summed(); k = c.data != 0
        if axis is None: return int(np.count_nonzero(k))
        a = axis % self.ndim; return np.bincount(c.coords[1 - a][k], minlength=self.shape[1 - a])
    def nonzero(self): c = self.tocoo(); k = np.flatnonzero(c.data != 0); return tuple(x[k] for x in c.coords)
    def transpose(self, axes=None, copy=False):
        if self.ndim == 1: return self.copy() if copy else self
        ax = tuple(range(self.ndim))[::-1] if axes is None else tuple(a % self.ndim for a in axes)
        if sorted(ax) != list(range(self.ndim)): raise ValueError("axes don't match matrix")
        if axes is not None and self.ndim == 2 and not isinstance(self, sparray): raise ValueError('Sparse matrices do not support an \'axes\' parameter because swapping dimensions is the only logical permutation.')
        c = self.tocoo(); return self._coo([c.coords[a] for a in ax], c.data.copy() if copy else c.data, [self.shape[a] for a in ax], {'csr': 'csc', 'csc': 'csr'}.get(self.format, self.format) if self.ndim == 2 and ax == (1, 0) else self.format)
    def swapaxes(self, a, b): ax = list(range(self.ndim)); ax[a], ax[b] = ax[b], ax[a]; return self.transpose(ax) if isinstance(self, sparray) else self.transpose() if ax != sorted(ax) else self
    def reshape(self, *shape, order='C', copy=False):
        s = shape[0] if len(shape) == 1 and not isinstance(shape[0], int) else shape; s = tuple(int(v) for v in s); total = int(np.prod(self.shape)) if self.shape else 1
        if s.count(-1) == 1:
            k = 1
            for v in s: k *= v if v != -1 else 1
            if not k or total % k: raise ValueError(f'cannot reshape array of size {total} into shape {s}')
            s = tuple(total // k if v == -1 else v for v in s)
        q = 1
        for v in s: q *= v
        if q != total or min(s, default=0) < 0: raise ValueError(f'cannot reshape array of size {total} into shape {s}')
        if not isinstance(self, sparray) and len(s) != 2: raise ValueError('matrix shape must be two-dimensional')
        if s == self.shape: return self.copy() if copy else self
        c = self.tocoo(); flat = _ravel(c.coords, self.shape, order); return self._coo(_unravel(flat, s, order), c.data.copy() if copy else c.data, s, self.format if len(s) <= 2 and (len(s) == 2 or self.format in ('csr', 'coo', 'dok')) else 'coo')
    def diagonal(self, k=0):
        m, n = self.shape; d = min(m + min(k, 0), n - max(k, 0)); c = self.tocoo()._summed()
        if d <= 0: return np.zeros(0, dtype=self.dtype)
        i, j = c.coords; at = np.flatnonzero(j - i == k); r = np.zeros(d, dtype=self.dtype); r[i[at] + min(k, 0)] = c.data[at]; return r
    def trace(self, offset=0): r = self.diagonal(offset).sum(); return r.item() if hasattr(r, 'item') else r
    def setdiag(self, values, k=0):
        m, n = self.shape; d = min(m + min(k, 0), n - max(k, 0))
        if k >= 0 and k >= n or k < 0 and -k >= m: raise ValueError('k exceeds array dimensions')
        v = np.asarray(_in(values)); d = min(d, v.size) if v.ndim else d; at = np.arange(d); self[at - min(k, 0), at + max(k, 0)] = v[:d] if v.ndim else values
    def resize(self, *shape):
        s = _norm_shape(shape[0] if len(shape) == 1 else shape); c = self.tocoo(); k = np.ones(c.data.size, dtype=bool)
        if len(s) != self.ndim: raise ValueError('resize keeps the number of dimensions')
        for x, v in zip(c.coords, s): k = k & (x < v)
        k = np.flatnonzero(k); n = self._coo([x[k] for x in c.coords], c.data[k], s, self.format); self.__dict__.update(n.__dict__)
    def getrow(self, i): r = self.tocsr()[[operator.index(i) + (self.shape[0] if i < 0 else 0)]]; return r
    def getcol(self, j): return self.tocsr()[:, [operator.index(j) + (self.shape[1] if j < 0 else 0)]]
    def __iter__(self):
        r = self.tocsr()
        for i in range(self.shape[0]): yield r[i]

    # numbers
    def __neg__(self): return self._with(-self.data)
    def __pos__(self): return self
    def __abs__(self): return self._with(np.abs(self.data))
    def __round__(self, n=0): return self._with(np.round(self.data, n))
    def power(self, n, dtype=None):
        if not _isnum(n): raise NotImplementedError('input is not scalar')
        if not n: raise NotImplementedError('zero power is not supported as it would densify the matrix.\nUse `np.ones(A.shape, dtype=A.dtype)` for this case.')
        a = self._clean(); return a._with((a.data if dtype is None else a.data.astype(dtype)) ** n)
    def _clean(self):
        if self.format in ('lil', 'dok'): return self.tocsr()
        if self.format in ('csr', 'csc'): return self._canon()
        return self.tocoo()._summed() if self.format == 'coo' else self
    def _scaled(self, k): d = np.asarray(self.data * k); return self._with(d)
    def _binary(self, o, name):
        """self + o, self - o, o - self, elementwise larger and smaller"""
        if self.shape != o.shape: raise ValueError(f'inconsistent shapes {self.shape} and {o.shape}')
        t = _rt(self.dtype, o.dtype); op = ('add', 'sub', 'mul', 'max', 'min').index(name) if name != 'rsub' else 1
        if self.ndim <= 2 and t.kind in 'fi' and self.format in ('csr', 'csc') and o.format in ('csr', 'csc', 'coo'):
            a, b = self._canon(), o.asformat(self.format)._canon()
            if name == 'rsub': a, b = b, a
            return a._merged(b, op, t)
        fmt = 'dok' if self.format == 'dok' and name == 'add' else o.format if self.format == 'dia' and name == 'add' and o.format in ('csc', 'bsr') else self.format if self.format in ('csr', 'csc', 'bsr') or self.format == o.format == 'dia' else 'csr' if self.ndim <= 2 else 'coo'
        a, b = self.tocoo(), o.tocoo(); t = _rt(self.dtype, o.dtype); x, y = a.data.astype(t), b.data.astype(t)
        if name in ('max', 'min'):
            a, b = a._summed(), b._summed(); x, y = a.data.astype(t), b.data.astype(t); f = np.maximum if name == 'max' else np.minimum; ka, kb = _ravel(a.coords, self.shape), _ravel(b.coords, self.shape)
            p, q = np.argsort(ka), np.argsort(kb); ka, kb, x, y = ka[p], kb[q], x[p], y[q]; at, hit = _member(ka, kb); rest = np.ones(kb.size, dtype=bool); rest[at[hit]] = False; z = np.zeros(ka.size, dtype=t)
            z[hit] = y[at[hit]]; key = np.concatenate([ka, kb[rest]]); v = np.concatenate([f(x, z), f(y[rest], np.zeros(int(rest.sum()), dtype=t))]).astype(t); c = self._coo(_unravel(key, self.shape), v, self.shape)
        else:
            if name == 'sub': y = -y
            if name == 'rsub': x = -x
            c = self._coo([np.concatenate([u, w]) for u, w in zip(a.coords, b.coords)], np.concatenate([x, y]), self.shape)._summed()
        k = np.flatnonzero(c.data != 0)
        if k.size < c.data.size: c = self._coo([u[k] for u in c.coords], c.data[k], self.shape)
        return c.asformat(fmt)
    def _addlike(self, o, name, f):
        o = _in(o)
        if issparse(o): return self._binary(o, name)
        if _isnum(o):
            if o == 0: return self.copy() if name != 'rsub' else -self
            raise NotImplementedError('adding a nonzero scalar to a sparse array is not supported')
        if not isinstance(o, _Dense) and not isinstance(o, (list, tuple)) and not hasattr(o, '__array__'): return NotImplemented
        return f(self.toarray(), np.asarray(o))
    def __add__(self, o): return self._addlike(o, 'add', lambda a, b: a + b)
    __radd__ = __add__
    def __sub__(self, o): return self._addlike(o, 'sub', lambda a, b: a - b)
    def __rsub__(self, o): return self._addlike(o, 'rsub', lambda a, b: b - a)
    def maximum(self, o): return self._extreme2(o, 'max', np.maximum)
    def minimum(self, o): return self._extreme2(o, 'min', np.minimum)
    def _extreme2(self, o, name, f):
        o = _in(o)
        if issparse(o): return self._binary(o, name)
        if _isnum(o):
            if (o <= 0 if name == 'max' else o >= 0): a = self._cr(); return a._with(np.asarray(f(a.data, o)))._drop0()
            warnings.warn(f'Taking {name}imum with {"> 0" if name == "max" else "< 0"} number results to a dense matrix.', SparseEfficiencyWarning, 3); return self._of('csr')(f(self.toarray(), o))
        return f(self.toarray(), np.asarray(o))
    def _drop0(self): self.eliminate_zeros(); return self
    def multiply(self, o):
        """Element by element, with broadcasting"""
        o = _in(o)
        if _isnum(o): return self._scaled(o)
        if not issparse(o):
            o = np.asarray(o); s = np.broadcast_shapes(self.shape, tuple(o.shape)); a = self if s == self.shape else self._spread(s); c = a.tocoo()
            v = np.broadcast_to(o, s)[c.coords] if o.shape != s else o[c.coords]; r = self._coo(c.coords, np.asarray(c.data * v), s); return r.asformat('csr') if self.format == 'csr' and isinstance(self, sparray) and len(s) <= 2 else r
        s = np.broadcast_shapes(self.shape, o.shape); a, b = (x if x.shape == s else x._spread(s) for x in (self, o)); t = _rt(self.dtype, o.dtype)
        if len(s) <= 2 and t.kind in 'fib' and a.format in ('csr', 'csc') and b.format in ('csr', 'csc', 'coo'): return a._canon()._merged(b.asformat(a.format)._canon(), 2, t)
        a, b = a.tocoo()._summed(), b.tocoo()._summed(); ka, kb = _ravel(a.coords, s), _ravel(b.coords, s); q = np.argsort(kb); at, hit = _member(ka, kb[q]); k = np.flatnonzero(hit)
        v = np.asarray(a.data[k] * b.data[q][at[k]]); z = np.flatnonzero(v != 0); return self._coo([u[k][z] for u in a.coords], v[z], s).asformat(self.format if self.format in ('csc', 'bsr') else 'csr' if len(s) <= 2 else 'coo')
    def _spread(self, s):
        """Repeated along dimensions of size one, as in broadcasting"""
        c = self.tocoo(); old = (1,) * (len(s) - self.ndim) + self.shape; z = np.zeros(c.data.size, dtype='int64'); co, v = [z] * (len(s) - self.ndim) + list(c.coords), c.data
        for d, (a, b) in enumerate(zip(old, s)):
            if a == b: continue
            n = v.size; co = [np.tile(x, b) if i != d else np.repeat(np.arange(b), n) for i, x in enumerate(co)]; v = np.tile(v, b)
        return self._coo([x.astype('int64') for x in co], v, s)
    def _divide(self, o, back=False):
        o = _in(o)
        if back: raise TypeError('dividing by a sparse array is not supported') if not isinstance(o, _Dense) else NotImplementedError('dividing a dense array by a sparse one is not supported')
        if _isnum(o): return self._with(np.asarray(self.data / o)) if self.dtype.kind not in 'biu' else self._with(np.asarray(self.data.astype('float64') / o))
        with np.errstate(all='ignore'):
            if issparse(o):
                if o.shape != self.shape: raise ValueError('inconsistent shapes')
                return self.toarray().astype(_rt(self.dtype, o.dtype, 'float32' if self.dtype.kind == 'f' else 'float64')) / o.toarray()
            return self.multiply(1.0 / np.asarray(o))
    def __truediv__(self, o): return self._divide(o)
    def __rtruediv__(self, o): return NotImplemented
    def __floordiv__(self, o): return NotImplemented

    # comparisons
    def _compare(self, o, f, name):
        o = _in(o)
        if _isnum(o):
            if name in ('eq', 'ne') and o != o: return self._csr2(np.full(self.shape, name == 'ne'))
            if not bool(f(0, o)): a = self._cr(); r = a._with(np.asarray(f(a.data, o)).astype(bool))._drop0(); return r.asformat(self.format if self.format in ('csr', 'csc', 'bsr') else 'csr')
            warnings.warn(f'Comparing a sparse matrix with a scalar using {name} gives a dense result', SparseEfficiencyWarning, 3); return self._csr2(np.asarray(f(self.toarray(), o)))
        if not issparse(o): return f(self.toarray(), np.asarray(o)) if isinstance(o, (_Dense, list, tuple)) or hasattr(o, '__array__') else name == 'ne'
        if self.shape != o.shape:
            if name in ('eq', 'ne'): return name == 'ne'
            raise ValueError('inconsistent shapes')
        if bool(f(0, 0)):
            warnings.warn(f'Comparing sparse matrices using {name} is inefficient', SparseEfficiencyWarning, 3); return self._csr2(np.asarray(f(self.toarray(), o.toarray())))
        t = _rt(self.dtype, o.dtype); d = self._binary(o, 'sub') if t.kind not in 'b' else self.astype('int64')._binary(o.astype('int64'), 'sub'); return d._with(np.asarray(f(d.data, 0)).astype(bool))._drop0()
    def _csr2(self, dense): return self._of('csr')(dense)
    def __eq__(self, o): return self._compare(o, operator.eq, 'eq')
    def __ne__(self, o): return self._compare(o, operator.ne, 'ne')
    def __lt__(self, o): return self._compare(o, operator.lt, 'lt')
    def __gt__(self, o): return self._compare(o, operator.gt, 'gt')
    def __le__(self, o): return self._compare(o, operator.le, 'le')
    def __ge__(self, o): return self._compare(o, operator.ge, 'ge')

    # products
    def _matmul(self, o):
        t = is_tensor(o); o = _in(o)
        if _isnum(o): raise ValueError("Scalar operands are not allowed, use '*' instead")
        if not issparse(o):
            if hasattr(o, '_matvec') and hasattr(o, 'matmat'): return NotImplemented
            o = np.asarray(o); r = self._dense(o); return _back(r) if t else r
        if self.shape[-1] != o.shape[-2 if o.ndim > 1 else 0]: raise ValueError(f'matmul: dimension mismatch with signature (n,k={self.shape[-1]}),(k={o.shape[-2 if o.ndim > 1 else 0]},m)->(n,m)')
        a, b = self._cr(), o if o.ndim > 1 else o.reshape((o.shape[0], 1)); b = b._cr(); T = _rt(self.dtype, o.dtype); m, n = a._two()[0], b.shape[1]; box = []
        def f(x, y): p, j, v = _S.matmat(_b(a.indptr), _b(a.indices), _b(x, 'float64'), _b(b.indptr), _b(b.indices), _b(y, 'float64'), m, n); box[:] = p, j; return _f64(v)
        v = _parts(f, a.data, b.data); r = self._csr(_i64(box[0]), _i64(box[1]), v if v.dtype == T else (v != 0) if T.kind == 'b' else v.astype(T), (m, n))
        s = self.shape[:-1] + (o.shape[1:] if o.ndim > 1 else ())
        if s == (): return r.toarray().item()
        return r.asformat('csc' if self.format == 'csc' else 'bsr' if self.format == o.format == 'bsr' else 'csr') if s == r.shape else r.reshape(s)
    def _dense(self, x):
        if x.ndim == 0: raise ValueError("Scalar operands are not allowed, use '*' instead")
        if self.shape[-1] != x.shape[-2 if x.ndim > 1 else 0]: raise ValueError(f'matmul: dimension mismatch with signature (n,k={self.shape[-1]}),(k={x.shape[-2 if x.ndim > 1 else 0]},m)->(n,m)')
        a = self if self.format in ('csr', 'csc') else self.tocsr(); m, k = a._two()[a.format == 'csc'], 1; product = _S.matvec if a.format == 'csr' else _S.matvect
        for s in x.shape[1:]: k *= s
        f = lambda v, y: _f64(product(_b(a.indptr), _b(a.indices), _b(v, 'float64'), _b(y, 'float64'), m, k)); T = _rt(self.dtype, x.dtype)
        if x.ndim > 2: raise ValueError('sparse times an array of more than two dimensions is not supported')
        r = _parts(f, a.data, x) if a.data.size and k else np.zeros(m * k); r = r if r.dtype == T else r != 0 if T.kind == 'b' else r.astype(T); r = r.reshape(self.shape[:-1] + tuple(x.shape[1:])); return r.item() if r.ndim == 0 else r
    def __matmul__(self, o): return self._matmul(o)
    def __rmatmul__(self, o):
        t = is_tensor(o); o = _in(o)
        if _isnum(o): raise ValueError("Scalar operands are not allowed, use '*' instead")
        o = np.asarray(o); r = self.transpose()._dense(o.T if o.ndim > 1 else o); r = r.T if getattr(r, 'ndim', 0) > 1 else r; return _back(r) if t else r
    def dot(self, o): return self._scaled(_in(o)) if _isnum(_in(o)) else self._matmul(o)

    # statistics
    def _outaxis(self, axis):
        if axis is None: return None
        if isinstance(axis, tuple): axis = axis if len(axis) > 1 else axis[0]
        if isinstance(axis, tuple): axis = tuple(sorted(a % self.ndim for a in axis)); return None if len(axis) == self.ndim else axis
        if not -self.ndim <= axis < self.ndim: raise ValueError('axis out of range')
        return axis % self.ndim
    def _keep(self, r, axis, out=None):
        """A matrix keeps two dimensions, an array loses the axis"""
        if not isinstance(self, sparray): r = r.reshape((1, -1) if axis == 0 else (-1, 1))
        if out is not None: out[...] = r; return out
        return r
    def sum(self, axis=None, dtype=None, out=None):
        k = self.dtype.kind; T = np.dtype(dtype) if dtype is not None else np.dtype('int64') if k in 'bi' else np.dtype('uint64') if k == 'u' else self.dtype; axis = self._outaxis(axis); short = self.format in ('csr', 'csc') and self.ndim == 2; c = self if short else self.tocoo(); v = c.data.astype(T if T.kind not in 'u' else 'int64')
        if axis is None: r = v.sum() if v.size else np.zeros(1, dtype=v.dtype)[0]; return r.item() if hasattr(r, 'item') else r
        rest = [d for d in range(self.ndim) if d != axis and not (isinstance(axis, tuple) and d in axis)]; s = tuple(self.shape[d] for d in rest); n = 1
        for q in s: n *= q
        at = (c.indices if axis == (c.format == 'csc') else _spread(c.indptr)) if short else _ravel([c.coords[d] for d in rest], s) if rest else None; g = lambda w: np.bincount(at, weights=w.astype('float64'), minlength=n) if w.size else np.zeros(n)
        r = g(v.real) + 1j * g(v.imag) if _cplx(v) else g(v); return self._keep(r.astype(T).reshape(s), axis, out)
    def mean(self, axis=None, dtype=None, out=None):
        a = self._outaxis(axis); T = np.dtype(dtype) if dtype is not None else self.dtype if self.dtype.kind in 'fc' else np.dtype('float64'); n = 1
        for d in range(self.ndim) if a is None else a if isinstance(a, tuple) else (a,): n *= self.shape[d]
        r = self.astype('complex128' if _cplx(self.data) else 'float64').sum(axis) / n; return r if a is None else self._keep(np.asarray(r).astype(T), a, out)
    def _ends(self, axis, out, f, nan=False, explicit=False):
        c = self.tocoo()._summed(); v = c.data; n = 1; axis = self._outaxis(axis); g = np.maximum if f == 'max' else np.minimum
        for q in self.shape: n *= q
        if not n: raise ValueError('zero-size array to reduction operation')
        if nan: k = np.flatnonzero(~np.isnan(v)); full = v.size; c = self._coo([x[k] for x in c.coords], v[k], self.shape); v = c.data
        else: full = v.size
        if axis is None:
            z = np.zeros(1, dtype=v.dtype)
            if not v.size: return z[0]
            r = getattr(v, f)(); return r if full == n or explicit else getattr(np.asarray([r, 0], dtype=v.dtype), f)()
        i = c.coords[1 - axis]; m = self.shape[1 - axis]; q = np.argsort(i, kind='stable'); i, v = i[q], v[q]; r = np.zeros(m, dtype=v.dtype)
        if i.size:
            new = np.ones(i.size, dtype=bool); new[1:] = i[1:] != i[:-1]; at = np.flatnonzero(new); w = np.asarray(g.reduceat(v, at)).astype(v.dtype); cnt = np.diff(np.concatenate([at, np.asarray([i.size])])); part = cnt < self.shape[axis]
            if not explicit: w = np.where(part, g(w, np.zeros(w.size, dtype=w.dtype)), w).astype(v.dtype)
            r[i[at]] = w
        k = np.flatnonzero(r != 0); z = np.zeros(k.size, dtype='int64'); co = [k.astype('int64')] if isinstance(self, sparray) else [z, k] if axis == 0 else [k, z]; return self._coo(co, r[k], (m,) if isinstance(self, sparray) else (1, m) if axis == 0 else (m, 1))
    def max(self, axis=None, out=None, *, explicit=False): return self._ends(axis, out, 'max', explicit=explicit)
    def min(self, axis=None, out=None, *, explicit=False): return self._ends(axis, out, 'min', explicit=explicit)
    def nanmax(self, axis=None, out=None, *, explicit=False): return self._ends(axis, out, 'max', True, explicit)
    def nanmin(self, axis=None, out=None, *, explicit=False): return self._ends(axis, out, 'min', True, explicit)
    def _arg(self, axis, f):
        c = self.tocoo()._summed(); axis = self._outaxis(axis); best = f == 'argmax'
        if axis is None: i, j, m, n = np.zeros(c.data.size, dtype='int64'), _ravel(c.coords, self.shape), 1, int(np.prod(self.shape))
        else: i, j, m, n = c.coords[1 - axis], c.coords[axis], self.shape[1 - axis], self.shape[axis]
        if not n: raise ValueError(f"Can't apply the operation when the axis has no elements")
        p, j, v = _compress(i, j, c.data, m, n); r = []; P = p.tolist()
        for x in range(m):
            a, b = P[x], P[x + 1]
            if a == b: r.append(0); continue
            w = v[a:b]; at = int(getattr(w, f)()); top = w[at]
            if b - a < n and (top <= 0 if best else top >= 0):
                J = j[a:b]; miss = np.flatnonzero(J != np.arange(b - a)); z = int(miss[0]) if miss.size else b - a      # the first place that is not stored
                r.append(min(z, int(J[at])) if top == 0 else z)
            else: r.append(int(j[a + at]))
        return r[0] if axis is None else self._keep(np.asarray(r, dtype='int64'), axis)
    def argmax(self, axis=None, out=None, *, explicit=False): return self._arg(axis, 'argmax')
    def argmin(self, axis=None, out=None, *, explicit=False): return self._arg(axis, 'argmin')

    # indexing: every format answers through compressed rows
    def __getitem__(self, key): return self._get(key)
    def _get(self, key):
        a = self._cr(); key = _key(key, self.shape); one = self.ndim == 1
        if one: key = (0,) + key
        m, n = a._two(); r, c = key
        if isinstance(r, int) and isinstance(c, int): lo, hi = int(a.indptr[r]), int(a.indptr[r + 1]); at, hit = _member(np.asarray([c]), a.indices[lo:hi]); return a.data[lo + int(at[0])] if bool(hit[0]) else np.zeros(1, dtype=self.dtype)[0]
        if isinstance(r, NDArray) and isinstance(c, NDArray) or r is None:
            if r is None: r, c = c
            r, c = np.broadcast_arrays(r, c); k, hit = _member((r * n + c).reshape(-1), _spread(a.indptr) * n + a.indices); v = np.zeros(k.size, dtype=self.dtype); v[hit] = a.data[k[hit]]
            if self.format in ('lil', 'dok') and not isinstance(self, sparray): return self._new(self.format, v.reshape(r.shape if r.ndim > 1 else (1, -1)))
            if not isinstance(self, sparray): return v.reshape(r.shape if r.ndim > 1 else (1, -1)) if r.ndim < 2 else self._of('csr')(v.reshape(r.shape))
            q = np.flatnonzero(hit); return self._coo([x for x in _unravel(q, tuple(r.shape))], v[q], tuple(r.shape))
        keep = [not isinstance(r, int), not isinstance(c, int)]
        if isinstance(c, NDArray) and c.ndim > 1 or isinstance(r, NDArray) and r.ndim > 1:
            R = r if isinstance(r, NDArray) else np.arange(m)[r] if isinstance(r, slice) else np.asarray([r]); C = c if isinstance(c, NDArray) else np.arange(n)[c] if isinstance(c, slice) else np.asarray([c])
            if one or isinstance(r, int): return self._get((np.broadcast_to(R, C.shape), C)) if not one else self._new('csr', self.reshape((1, n)))._get((np.zeros(C.shape, dtype='int64'), C))
            raise IndexError('an index with more than one dimension goes with an integer or another such index')
        w = _wide(a.data); all_ = lambda k, n: isinstance(k, slice) and k.step == 1 and k.start == 0 and k.stop == n
        if w and a.indptr.size and not one:
            turn = self.format == 'csc'; b = self._canon() if turn else a                    # compressed columns: the same with the two exchanged
            (x, y), (kx, ky), (m, n) = ((c, r), keep[::-1], (n, m)) if turn else ((r, c), keep, (m, n)); full = lambda k, n: np.asarray([k], dtype='int64') if isinstance(k, int) else np.arange(n)[k].astype('int64') if isinstance(k, slice) else k.astype('int64')
            t = (_b(b.indptr), _b(b.indices), _b(b.data, 'float64' if w[1] else 'int64')); R = full(x, m); near = not ky or isinstance(y, slice) and y.step == 1; lo, hi = (0, n) if not near else (y, y + 1) if not ky else (y.start, max(y.stop, y.start))
            if not (all_(x, m) and (not near or all_(y, n))): t = _S.pick(*t, _b(R), lo, hi)
            if not near: C = full(y, n); t = _S.pickcols(*t, _b(C), n); hi, lo = C.size, 0
            p, j, v = _narrow(t, w[1], self.dtype); s = (R.size, hi - lo); a = self._csr(p, j, v, s)
            if turn: a = a._flip('csc', s[::-1])
            if isinstance(self, sparray) and not all(keep): return a.reshape(tuple(q for q, k in zip(a.shape, keep) if k)).asformat('csr' if self.format == 'csr' else 'coo')
            return a.asformat(self.format if self.format in ('csr', 'csc', 'lil', 'dok') else 'csr')
        if keep[0] and not (isinstance(r, slice) and r == slice(None)):
            R = np.arange(m)[r] if isinstance(r, slice) else r; q, p = _gather(a.indptr, R); a = self._csr(p, a.indices[q], a.data[q], (R.size, n))
        elif not keep[0]: lo, hi = int(a.indptr[r]), int(a.indptr[r + 1]); a = self._csr(np.asarray([0, hi - lo]), a.indices[lo:hi], a.data[lo:hi], (1, n))
        else: a = self._csr(a.indptr, a.indices, a.data, (m, n))
        if keep[1] and not (isinstance(c, slice) and c == slice(None)) or not keep[1]:
            i = _spread(a.indptr); m = a.shape[0]
            if isinstance(c, slice) and c.step == 1 or not keep[1]: lo, hi = (c, c + 1) if not keep[1] else (c.start, max(c.stop, c.start)); q = np.flatnonzero((a.indices >= lo) & (a.indices < hi)); a = self._csr(*_compress(i[q], a.indices[q] - lo, a.data[q], m, hi - lo), (m, hi - lo))
            else:
                C = np.arange(n)[c] if isinstance(c, slice) else c; p, q, _ = _order(a.indices, i, n, m); g, p = _gather(p, C); q = q[g]; a = self._csr(*_compress(i[q], _spread(p), a.data[q], m, C.size), (m, C.size))
        if isinstance(self, sparray) and not all(keep): return a.reshape(tuple(s for s, k in zip(a.shape, keep) if k)).asformat('csr' if self.format == 'csr' else 'coo')
        return a.asformat(self.format if self.format in ('csr', 'csc', 'lil', 'dok') else 'csr')
    def __setitem__(self, key, x):
        x = _in(x); key = _key(key, self.shape); s = self.shape; full = lambda k, n: np.asarray([k]) if isinstance(k, int) else np.arange(n)[k] if isinstance(k, slice) else k
        if len(key) == 2 and key[0] is None: key = key[1]
        if self.ndim == 1: at = [full(key[0], s[0])]
        elif all(isinstance(k, NDArray) for k in key): at = list(np.broadcast_arrays(*key))
        else: r, c = full(key[0], s[0]), full(key[1], s[1]); at = [np.broadcast_to(r.reshape(-1, 1), (r.size, c.size)), np.broadcast_to(c.reshape(1, -1), (r.size, c.size))]
        shape = tuple(at[0].shape); x = x.toarray() if issparse(x) else np.asarray(x)
        while x.ndim > len(shape) and x.shape[0] == 1: x = x[0]
        if x.ndim == 1 and len(shape) == 2 and shape[1] == 1 and x.size == shape[0] and isinstance(key[-1], int): x = x.reshape(-1, 1)
        if x.ndim == 2 and len(shape) == 1 and x.size == shape[0]: x = x.reshape(-1)
        v = np.broadcast_to(x, shape).astype(self.dtype).reshape(-1); new = _ravel([a.reshape(-1).astype('int64') for a in at], s); c = self.tocoo()._summed(); old = _ravel(c.coords, s)
        q = np.argsort(new, kind='stable'); new, v = new[q], v[q]
        if new.size > 1: last = np.ones(new.size, dtype=bool); last[:-1] = new[1:] != new[:-1]; new, v = new[last], v[last]
        _, gone = _member(old, new); _, was = _member(new, np.sort(old)); stay = np.flatnonzero(~gone); put = np.flatnonzero((v != 0) | was) if x.size == 1 or self.format in ('lil', 'dok') else np.arange(v.size)
        if self.format in ('lil', 'dok'): put = np.flatnonzero(v != 0)
        n = self._coo(_unravel(np.concatenate([old[stay], new[put]]), s), np.concatenate([c.data[stay], v[put]]), s, self.format); self.__dict__.update(n.__dict__)
    def sum_duplicates(self): n = self.tocoo()._summed().asformat(self.format); self.__dict__.update(n.__dict__)
    def eliminate_zeros(self): c = self.tocoo(); k = np.flatnonzero(c.data != 0); self.__dict__.update(self._coo([x[k] for x in c.coords], c.data[k], self.shape, self.format).__dict__)


def _unary(name):
    def f(self): a = self._clean(); return a._with(np.asarray(getattr(np, name)(a.data)))
    f.__name__ = name; f.__doc__ = f'{name} of every element (it keeps zeros)'; return f
for _n in 'sin tan arcsin arctan sinh tanh arcsinh arctanh rint sign expm1 log1p deg2rad rad2deg floor ceil trunc sqrt'.split(): setattr(_Sparse, _n, _unary(_n))
_Dense = (np.ndarray, type(np.zeros(1, dtype='complex128')))


def _ravel(co, s, order='C'):
    k = None
    for x, n in (zip(co, s) if order == 'C' else zip(co[::-1], s[::-1])): k = x if k is None else k * n + x
    return k if k is not None else np.zeros(1, dtype='int64')
def _unravel(k, s, order='C'):
    out = []
    for n in (s[::-1] if order == 'C' else s)[:-1]: n = max(n, 1); out.append(k % n); k = k // n
    out.append(k); return out[::-1] if order == 'C' else out


def _key(key, shape):
    """An index as a tuple of plain integers, full slices and int64 arrays (negative ones resolved); (None, (rows, columns)) for a mask of the whole"""
    key = key if isinstance(key, tuple) else (key,); nd = len(shape)
    if len(key) == 1 and (issparse(key[0]) or getattr(key[0], 'ndim', 0) == nd and np.asarray(key[0]).dtype.kind == 'b') and nd > 1:
        k = key[0]
        if tuple(k.shape) != shape: raise IndexError(f'bool index shape {tuple(k.shape)} does not match shape {shape}')
        return None, tuple(_ints(x) for x in k.nonzero())
    if Ellipsis in [k for k in key if k is Ellipsis]:
        at = [i for i, k in enumerate(key) if k is Ellipsis]
        if len(at) > 1: raise IndexError('an index can only have a single ellipsis')
        key = key[:at[0]] + (slice(None),) * (nd - len(key) + 1) + key[at[0] + 1:]
    if len(key) > nd: raise IndexError('too many indices for the sparse array')
    key = key + (slice(None),) * (nd - len(key)); out = []
    for k, n in zip(key, shape):
        k = _in(k)
        if isinstance(k, slice): a = range(*k.indices(n)); out.append(slice(None) if len(a) == n and a.step == 1 else slice(a.start, a.stop, 1) if a.step == 1 else slice(a.start, a.stop if a.stop >= 0 else None, a.step) if len(a) else slice(0, 0, 1))
        elif hasattr(k, '__index__') and not isinstance(k, (bool, list, tuple)) and getattr(k, 'ndim', 0) == 0:
            k = operator.index(k)
            if not -n <= k < n: raise IndexError(f'index ({k}) out of range')
            out.append(k % n)
        else:
            if issparse(k): k = k.toarray()
            k = np.asarray(k)
            if k.dtype.kind == 'b':
                if k.size != n: raise IndexError(f'bool index has {k.size} entries, the axis {n}')
                k = np.flatnonzero(k)
            elif k.size and k.dtype.kind not in 'iu': raise IndexError('Index dimension must be integers, slices or booleans')
            k = _ints(k)
            if k.size and (int(k.min()) < -n or int(k.max()) >= n): raise IndexError(f'index ({int(k.max())}) out of range')
            out.append(np.where(k < 0, k + n, k).astype('int64'))
    return tuple(out)


class sparray:
    """Base of the sparse arrays: * multiplies elements, @ matrices, and a row is one-dimensional"""
    def __mul__(self, o): return self.multiply(o)
    __rmul__ = __mul__
    def __pow__(self, n): return self.power(n)


class spmatrix:
    """Base of the sparse matrices: * is the matrix product and everything stays two-dimensional"""
    def __mul__(self, o): return self.dot(o)
    def __rmul__(self, o): return self._scaled(_in(o)) if _isnum(_in(o)) else self.__rmatmul__(o)
    def asfptype(self): return self if self.dtype.kind in 'fc' else self.astype('float64')
    def __pow__(self, n):
        from vectorphile.sparse._build import eye
        if self.shape[0] != self.shape[1]: raise TypeError('matrix is not square')
        if not isinstance(n, int) or n < 0: raise ValueError('exponent must be a non-negative integer')
        r, a = None, self.tocsr()
        if n == 0: return eye(self.shape[0], dtype=self.dtype, format='csr')
        while n: r = (a if r is None else r @ a) if n & 1 else r; n >>= 1; a = a @ a if n else a
        return r


# ---------------------------------------------------------------- coordinates
class _coo(_Sparse):
    format = 'coo'
    def __init__(self, arg, shape=None, dtype=None, copy=False, *, maxprint=None):
        arg = _in(arg); nd = isinstance(self, sparray)
        if issparse(arg): c = arg.tocoo(); self.coords, self.data, self._shape = tuple(c.coords), c.data, arg.shape
        elif isinstance(arg, tuple) and _shapelike(arg, nd): self._shape = _norm_shape(arg, None if nd else (2,)); self.coords = tuple(np.zeros(0, dtype='int64') for _ in self._shape); self.data = np.zeros(0, dtype=dtype or 'float64')
        elif isinstance(arg, tuple) and len(arg) == 2 and isinstance(arg[1], (tuple, list)) and not _isnum(arg[1][0] if len(arg[1]) else 0):
            v, co = arg; self.data = np.asarray(v); self.data = self.data.reshape(-1); self.coords = tuple(_ints(c).reshape(-1) for c in co)
            if any(c.size != self.data.size for c in self.coords): raise ValueError('all index and data arrays must have the same length')
            if shape is None:
                if not self.data.size: raise ValueError('cannot infer dimensions from zero sized index arrays')
                shape = tuple(int(c.max()) + 1 for c in self.coords)
            self._shape = _norm_shape(shape)
            if len(self._shape) != len(self.coords): raise ValueError(f'{len(self.coords)} index arrays do not fit a shape of {len(self._shape)} dimensions')
            for x, c in enumerate(self.coords):
                if c.size and int(c.max()) >= self._shape[x]: raise ValueError(f'axis {x} index {int(c.max())} exceeds matrix dimension {self._shape[x]}')
                if c.size and int(c.min()) < 0: raise ValueError(f'negative axis {x} index: {int(c.min())}')
        else:
            M = np.asarray(arg)
            if M.dtype.kind not in 'biufc': raise ValueError(f'unrecognized sparse input of type {type(arg).__name__}')
            if not nd: M = M.reshape(1, -1) if M.ndim == 1 else M.reshape(1, 1) if M.ndim == 0 else M
            if not nd and M.ndim != 2: raise TypeError(f'expected 2D array or matrix, not {M.ndim}D')
            self._shape = tuple(M.shape); f = M.reshape(-1); k = np.flatnonzero(f != 0).astype('int64'); self.coords = tuple(_unravel(k, self._shape)); self.data = f[k]
        if shape is not None and _norm_shape(shape) != self._shape: raise ValueError(f'inconsistent shapes: {_norm_shape(shape)} != {self._shape}')
        if dtype is not None and self.data.dtype != np.dtype(dtype): self.data = self.data.astype(dtype)
        if copy: self.data, self.coords = self.data.copy(), tuple(c.copy() for c in self.coords)
        self.has_canonical_format = False
    @property
    def row(self): return self.coords[-2] if self.ndim > 1 else np.zeros(self.data.size, dtype='int64')
    @row.setter
    def row(self, r): self.coords = (_ints(r),) + self.coords[1:]
    @property
    def col(self): return self.coords[-1]
    @col.setter
    def col(self, c): self.coords = self.coords[:-1] + (_ints(c),)
    def _pair(self): return (np.zeros(self.data.size, dtype='int64'), self.coords[0]) if self.ndim == 1 else self.coords
    def _two(self): return (1, self.shape[0]) if self.ndim == 1 else self.shape
    def tocoo(self, copy=False): return self.copy() if copy else self
    def _with(self, v): return self._coo(tuple(c.copy() for c in self.coords), v, self._shape)
    def _summed(self):
        """The same entries in row order, one per place"""
        if self.ndim > 2 or self.ndim == 0:
            if self.data.size < 2: return self
            k = _ravel(self.coords, self.shape); q = np.argsort(k, kind='stable'); k = k[q]; v = self.data[q]; new = np.ones(k.size, dtype=bool); new[1:] = k[1:] != k[:-1]; at = np.flatnonzero(new); return self._coo(_unravel(k[at], self.shape) if self.ndim else (), _group(v, at), self.shape)
        i, j = self._pair(); m, n = self._two(); p, j, v = _compress(i, j, self.data, m, n); return self._coo((_spread(p), j) if self.ndim == 2 else (j,), v, self.shape)
    def __getitem__(self, key):
        if self.ndim > 2: raise NotImplementedError('indexing needs one or two dimensions')
        if not isinstance(self, sparray): raise TypeError("'coo_matrix' object is not subscriptable")
        return self._get(key)
    def _matmul(self, o):
        if self.ndim < 3: return super()._matmul(o)
        raise ValueError('products need one or two dimensions')


def _shapelike(a, nd):
    try: return all(not isinstance(v, (bool, float)) and not hasattr(v, 'shape') and operator.index(v) >= 0 for v in a) and (nd or len(a) == 2)
    except TypeError: return False


# ---------------------------------------------------------------- compressed rows and columns
class _Cs(_Sparse):
    def __init__(self, arg, shape=None, dtype=None, copy=False, *, maxprint=None):
        arg = _in(arg); csr = self.format == 'csr'; nds = (1, 2) if csr and isinstance(self, sparray) else (2,)
        if isinstance(arg, tuple) and not _shapelike(arg, isinstance(self, sparray)) and len(arg) == 3:
            v, j, p = arg; self.data, self.indices, self.indptr = np.asarray(v), _ints(j), _ints(p)
            if shape is None: k = self.indptr.size - 1; n = int(self.indices.max()) + 1 if self.indices.size else 0; shape = (k, n) if csr else (n, k)
            self._shape = _norm_shape(shape, nds); self.check_format()
        elif isinstance(arg, tuple) and _shapelike(arg, isinstance(self, sparray)):
            self._shape = _norm_shape(arg, nds); m = self._two()[0]; self.data, self.indices, self.indptr = np.zeros(0, dtype=dtype or 'float64'), np.zeros(0, dtype='int64'), np.zeros(m + 1, dtype='int64')
        else:
            if issparse(arg) and arg.format == self.format: s = arg
            else:
                s = arg if issparse(arg) else self._of('coo')(arg, shape=shape, dtype=dtype)
                if s.ndim not in nds: raise ValueError(f'{self.format.upper()} arrays do not have {s.ndim} dimensions')
                s = s.asformat(self.format)
            self.data, self.indices, self.indptr, self._shape = s.data, s.indices, s.indptr, s.shape
        if shape is not None and _norm_shape(shape) != self._shape: raise ValueError(f'inconsistent shapes: {_norm_shape(shape)} != {self._shape}')
        if dtype is not None and self.data.dtype != np.dtype(dtype): self.data = self.data.astype(dtype)
        if copy: self.data, self.indices, self.indptr = self.data.copy(), self.indices.copy(), self.indptr.copy()
    def _two(self):
        """(compressed axis, other axis)"""
        s = (1, self._shape[0]) if len(self._shape) == 1 else self._shape; return s if self.format == 'csr' else s[::-1]
    def check_format(self, full_check=True):
        m, n = self._two(); p, j = self.indptr, self.indices
        if p.size != m + 1: raise ValueError(f'index pointer size {p.size} should be {m + 1}')
        if int(p[0]) != 0: raise ValueError('index pointer should start with 0')
        if j.size != self.data.shape[0]: raise ValueError('indices and data should have the same size')
        if int(p[-1]) > j.size: raise ValueError('Last value of index pointer should be less than the size of index and data arrays')
        if m and int(np.diff(p).min()) < 0: raise ValueError('index pointer values must form a non-decreasing sequence')
        if int(p[-1]) < j.size: self.prune()
        if j.size and int(j.max()) >= n: raise ValueError('indices must be < ' + str(n))
        if j.size and int(j.min()) < 0: raise ValueError('indices must be >= 0')
    def prune(self): k = int(self.indptr[-1]); self.data, self.indices = self.data[:k], self.indices[:k]
    def getnnz(self, axis=None): return int(self.indptr[-1]) if axis is None else super().getnnz(axis)
    def tocoo(self, copy=True):
        i, j = _spread(self.indptr), self.indices; return self._coo((j,) if self.ndim == 1 else (i, j) if self.format == 'csr' else (j, i), self.data, self._shape)
    def _with(self, v): n = type(self).__new__(type(self)); n.data, n.indices, n.indptr, n._shape = v, self.indices.copy(), self.indptr.copy(), self._shape; return n
    def _state(self):
        """(sorted, sorted without duplicates)"""
        s = _S.state(_b(self.indptr), _b(self.indices)) if self.indices.size > 1 else 2; return s > 0, s > 1
    def _merged(self, o, op, t):
        """Add, subtract, multiply, larger or smaller, with o in the same format and both without duplicates"""
        real = int(t.kind == 'f'); d = 'float64' if real else 'int64'; n = type(self).__new__(type(self))
        n.indptr, n.indices, n.data = _narrow(_S.merge(_b(self.indptr), _b(self.indices), _b(self.data, d), _b(o.indptr), _b(o.indices), _b(o.data, d), op, real), real, t); n._shape = self._shape; return n
    def _turned(self):
        """The same matrix compressed along the other axis"""
        w = _wide(self.data); f = 'csc' if self.format == 'csr' else 'csr'
        if not w or self.ndim != 2: return None
        n = self._of(f).__new__(self._of(f)); n.indptr, n.indices, n.data = _narrow(_S.flip(_b(self.indptr), _b(self.indices), w[0], self._two()[1], w[1]), w[1], self.dtype); n._shape = self._shape; return n
    def tocsr(self, copy=False): return self._as('csr', copy)
    def tocsc(self, copy=False): return self._as('csc', copy)
    def _as(self, f, copy):
        if self.format == f: return self.copy() if copy else self
        r = self._turned(); return r if r is not None else getattr(super(), 'to' + f)()
    def _canon(self):
        if self._state()[1]: return self
        m, n = self._two(); r = self._with(self.data); r.indptr, r.indices, r.data = _compress(_spread(self.indptr), self.indices, self.data, m, n); return r
    has_sorted_indices = property(lambda self: self._state()[0], lambda self, v: None)
    has_canonical_format = property(lambda self: self._state()[1], lambda self, v: None)
    def sum_duplicates(self): self.__dict__.update(self._canon().__dict__)
    def sorted_indices(self): r = self.copy(); r.sort_indices(); return r
    def sort_indices(self):
        if not self._state()[0]: m, n = self._two(); _, q, _ = _order(_spread(self.indptr), self.indices, m, n); self.indices, self.data = self.indices[q], self.data[q]
    def eliminate_zeros(self):
        k = self.data != 0
        if int(np.count_nonzero(k)) < self.data.size: c = np.concatenate([np.zeros(1, dtype='int64'), np.cumsum(k.astype('int64'))]); self.indptr = c[self.indptr].astype('int64'); q = np.flatnonzero(k); self.indices, self.data = self.indices[q], self.data[q]
    def _flip(self, fmt, shape): n = self._of(fmt).__new__(self._of(fmt)); n.data, n.indices, n.indptr, n._shape = self.data, self.indices, self.indptr, shape; return n
    def transpose(self, axes=None, copy=False):
        if axes is not None or self.ndim == 1: return super().transpose(axes, copy)
        r = self._flip('csc' if self.format == 'csr' else 'csr', self._shape[::-1]); return r.copy() if copy else r


class _csr(_Cs):
    format = 'csr'
    def tocsr(self, copy=False): return self.copy() if copy else self
class _csc(_Cs):
    format = 'csc'
    def tocsc(self, copy=False): return self.copy() if copy else self


# ---------------------------------------------------------------- blocks, diagonals, lists, dictionary
class _bsr(_Sparse):
    """Compressed rows of dense blocks: data has the shape (blocks, R, C)"""
    format = 'bsr'
    def __init__(self, arg, shape=None, dtype=None, copy=False, blocksize=None, *, maxprint=None):
        arg = _in(arg)
        if isinstance(arg, tuple) and not _shapelike(arg, False) and len(arg) == 3:
            v, j, p = arg; self.data, self.indices, self.indptr = np.asarray(v), _ints(j), _ints(p); R, C = self.data.shape[1:]; k = self.indptr.size - 1
            self._shape = _norm_shape(shape, (2,)) if shape is not None else (k * R, (int(self.indices.max()) + 1 if self.indices.size else 0) * C)
            if self.indptr.size != self._shape[0] // R + 1: raise ValueError('index pointer does not fit the shape')
            if self.indices.size and int(self.indices.max()) >= self._shape[1] // C: raise ValueError('a block column index is too large')
        elif isinstance(arg, tuple) and _shapelike(arg, False):
            R, C = blocksize or (1, 1); self._shape = _norm_shape(arg, (2,)); self.data, self.indices, self.indptr = np.zeros((0, R, C), dtype=dtype or 'float64'), np.zeros(0, dtype='int64'), np.zeros(self._shape[0] // R + 1, dtype='int64')
        else:
            a = arg if issparse(arg) else self._of('coo')(arg, shape=shape, dtype=dtype); a = a.tocoo()._summed(); R, C = blocksize or (arg.blocksize if getattr(arg, 'format', 0) == 'bsr' else (1, 1)); self._shape = a.shape; m, n = a.shape
            if m % R or n % C: raise ValueError(f'invalid blocksize {(R, C)} for shape {a.shape}')
            i, j = a.coords; key = (i // R) * (n // C if n else 1) + j // C; u, at = np.unique(key, return_inverse=True); self.data = np.zeros((u.size, R, C), dtype=a.dtype)
            if u.size: self.data[at.reshape(-1), i % R, j % C] = a.data
            w = max(n // C, 1); self.indices = (u % w).astype('int64'); self.indptr = np.concatenate([np.zeros(1, dtype='int64'), np.cumsum(np.bincount(u // w, minlength=m // R))]).astype('int64') if m else np.zeros(1, dtype='int64')
        if shape is not None and _norm_shape(shape) != self._shape: raise ValueError('inconsistent shapes')
        if dtype is not None: self.data = self.data.astype(dtype)
        if copy: self.data = self.data.copy()
    @property
    def blocksize(self): return tuple(self.data.shape[1:])
    def getnnz(self, axis=None): return int(self.indptr[-1]) * self.data.shape[1] * self.data.shape[2] if axis is None else super().getnnz(axis)
    def tocoo(self, copy=True):
        R, C = self.blocksize; k = self.indices.size; i, j = _spread(self.indptr), self.indices; o = np.ones((k, R, C), dtype='int64')
        return self._coo(((i[:, None, None] * R + np.arange(R)[None, :, None]) * o, (j[:, None, None] * C + np.arange(C)[None, None, :]) * o), self.data, self._shape)._flat()
    def tobsr(self, blocksize=None, copy=False): return self if blocksize in (None, self.blocksize) else self._new('bsr', self.tocoo(), blocksize=blocksize)
    def _with(self, v): n = type(self).__new__(type(self)); n.data, n.indices, n.indptr, n._shape = v, self.indices.copy(), self.indptr.copy(), self._shape; return n
    def transpose(self, axes=None, copy=False): return self._new('bsr', super().transpose(axes).tocoo(), blocksize=self.blocksize[::-1])
    def has_sorted_indices(self): return True
    def check_format(self, full_check=True): pass
def _flat(self): return self._coo([c.reshape(-1).astype('int64') for c in self.coords], self.data.reshape(-1), self._shape)
_coo._flat = _flat


class _dia(_Sparse):
    """Diagonals: data[k, j] is the element in column j of the diagonal offsets[k]"""
    format = 'dia'
    def __init__(self, arg, shape=None, dtype=None, copy=False, *, maxprint=None):
        arg = _in(arg)
        if issparse(arg) and arg.format == 'dia': self.data, self.offsets, self._shape = arg.data, arg.offsets, arg.shape
        elif isinstance(arg, tuple) and _shapelike(arg, False): self._shape = _norm_shape(arg, (2,)); self.data, self.offsets = np.zeros((0, 0), dtype=dtype or 'float64'), np.zeros(0, dtype='int64')
        elif isinstance(arg, tuple) and len(arg) == 2 and shape is not None:
            v, o = arg; self.data, self.offsets, self._shape = np.atleast_2d(np.asarray(v)), _ints(np.atleast_1d(np.asarray(o))), _norm_shape(shape, (2,))
            if self.data.shape[0] != self.offsets.size: raise ValueError(f'number of diagonals ({self.data.shape[0]}) does not match the number of offsets ({self.offsets.size})')
            if len(set(self.offsets.tolist())) < self.offsets.size: raise ValueError('offset array contains duplicate values')
        elif isinstance(arg, tuple) and len(arg) == 2 and not hasattr(arg, 'dtype'): raise ValueError('expected a shape argument')
        else:
            c = (arg if issparse(arg) else self._of('coo')(arg, shape=shape, dtype=dtype)).tocoo()._summed(); i, j = c.coords; self._shape = c.shape; o, at = np.unique(j - i, return_inverse=True); self.offsets = o.astype('int64')
            if o.size > 100: warnings.warn(f'Constructing a DIA matrix with {o.size} diagonals is inefficient', SparseEfficiencyWarning, 3)
            self.data = np.zeros((o.size, int(j.max()) + 1 if j.size else 0), dtype=c.dtype)
            if j.size: self.data[at.reshape(-1), j] = c.data
        if dtype is not None: self.data = self.data.astype(dtype)
        if copy: self.data, self.offsets = self.data.copy(), self.offsets.copy()
    def _mask(self): w = self.data.shape[1]; i = np.arange(w)[None, :] - self.offsets[:, None]; return (i >= 0) & (i < self._shape[0]) & (np.arange(w)[None, :] < self._shape[1]), i
    def getnnz(self, axis=None):
        if axis is not None: return super().getnnz(axis)
        m, n = self._shape; w = min(n, self.data.shape[1]); return sum(max(min(m + k, w) - max(k, 0), 0) for k in self.offsets.tolist())
    def tocoo(self, copy=True):
        if not self.offsets.size: z = np.zeros(0, dtype='int64'); return self._coo((z, z), self.data.reshape(-1), self._shape)
        k, i = self._mask(); k = np.flatnonzero((k & (self.data != 0)).reshape(-1)); j = np.broadcast_to(np.arange(self.data.shape[1])[None, :], i.shape); return self._coo((i.reshape(-1)[k].astype('int64'), j.reshape(-1)[k].astype('int64')), self.data.reshape(-1)[k], self._shape)
    def todia(self, copy=False): return self.copy() if copy else self
    def _with(self, v): n = type(self).__new__(type(self)); n.data, n.offsets, n._shape = v, self.offsets.copy(), self._shape; return n
    def sum_duplicates(self): pass


class _lil(_Sparse):
    """Lists: rows[i] holds the columns of row i and data[i] their values. Quick to change element by element"""
    format = 'lil'
    def __init__(self, arg, shape=None, dtype=None, copy=False, *, maxprint=None):
        arg = _in(arg)
        if isinstance(arg, tuple) and _shapelike(arg, False): self._shape = _norm_shape(arg, (2,)); self._t = np.dtype(dtype or 'float64'); self.rows = [[] for _ in range(arg[0])]; self.data = [[] for _ in range(arg[0])]
        elif issparse(arg) and arg.format == 'lil': self._shape, self._t, self.rows, self.data = arg.shape, np.dtype(dtype or arg.dtype), [list(r) for r in arg.rows], [list(r) for r in arg.data]
        else:
            c = (arg if issparse(arg) else self._of('coo')(arg, shape=shape, dtype=dtype)).tocsr()._canon(); p, j = c.indptr.tolist(), c.indices.tolist(); self._t = np.dtype(dtype or c.dtype); v = c.data.astype(self._t).tolist(); self._shape = c.shape
            self.rows = [j[a:b] for a, b in zip(p, p[1:])]; self.data = [v[a:b] for a, b in zip(p, p[1:])]
    @property
    def dtype(self): return self._t
    def getnnz(self, axis=None): return sum(map(len, self.rows)) if axis is None else super().getnnz(axis)
    def tocoo(self, copy=True):
        k = np.asarray([len(r) for r in self.rows], dtype='int64'); return self._coo((np.repeat(np.arange(k.size), k).astype('int64') if k.size else k, np.asarray([c for r in self.rows for c in r], dtype='int64')), np.asarray([v for r in self.data for v in r], dtype=self._t), self._shape)
    def tolil(self, copy=False): return self.copy() if copy else self
    def copy(self): return type(self)(self)
    def _via(name, back=True):
        def f(self, *a, **k): r = getattr(self.tocsr(), name)(*a, **k); return r.tolil() if back and issparse(r) else r
        return f
    _scaled, _divide, conjugate, real, imag = _via('_scaled'), _via('_divide'), _via('conjugate'), property(lambda self: self.tocsr().real.tolil()), property(lambda self: self.tocsr().imag.tolil())
    __neg__, __abs__, __round__, power, conj = _via('__neg__', False), _via('__abs__', False), _via('__round__', False), _via('power', False), conjugate
    def mean(self, *a, **k): return self.tocsr().mean(*a, **k)
    def astype(self, dtype, casting='unsafe', copy=True): return type(self)(self, dtype=dtype)
    def __setitem__(self, key, x):
        from bisect import bisect_left
        if isinstance(key, tuple) and len(key) == 2 and all(isinstance(k, int) for k in key) and _isnum(x):
            i, j = _key(key, self._shape); r, d = self.rows[i], self.data[i]; k = bisect_left(r, j); hit = k < len(r) and r[k] == j; x = np.asarray([x]).astype(self._t)[0]
            if x == 0:
                if hit: del r[k], d[k]
            elif hit: d[k] = x
            else: r.insert(k, j); d.insert(k, x)
        else: super().__setitem__(key, x)
    def getrowview(self, i): n = type(self)((1, self._shape[1]), dtype=self._t); n.rows[0], n.data[0] = self.rows[i], self.data[i]; return n


class _dok(_Sparse):
    """A dictionary from places to values"""
    format = 'dok'
    def __init__(self, arg, shape=None, dtype=None, copy=False, *, maxprint=None):
        arg = _in(arg); nd = isinstance(self, sparray)
        if isinstance(arg, tuple) and _shapelike(arg, nd): self._shape = _norm_shape(arg, (1, 2)); self._t = np.dtype(dtype or 'float64'); self._dict = {}
        else:
            c = (arg if issparse(arg) else self._of('coo')(arg, shape=shape, dtype=dtype)).tocoo()._summed(); self._shape = c.shape; self._t = np.dtype(dtype or c.dtype)
            self._dict = dict(zip(c.coords[0].tolist() if c.ndim == 1 else zip(*(x.tolist() for x in c.coords)), c.data.astype(self._t).tolist()))
    @property
    def dtype(self): return self._t
    @property
    def data(self): return np.asarray(list(self._dict.values()), dtype=self._t)
    def getnnz(self, axis=None): return len(self._dict) if axis is None else super().getnnz(axis)
    def __len__(self): return len(self._dict)
    def tocoo(self, copy=True): k = list(self._dict); return self._coo((np.asarray(k, dtype='int64'),) if self.ndim == 1 else [np.asarray([x[d] for x in k], dtype='int64') for d in (0, 1)], self.data, self._shape)
    def todok(self, copy=False): return self.copy() if copy else self
    def copy(self): n = type(self)(self._shape, dtype=self._t); n._dict = dict(self._dict); return n
    def _with(self, v): n = type(self)(self._shape, dtype=v.dtype); n._dict = dict(zip(self._dict, v.tolist())); return n
    def _plain(self, key): return isinstance(key, int) if self.ndim == 1 else isinstance(key, tuple) and len(key) == 2 and all(isinstance(k, int) for k in key)
    def _at(self, key): k = _key(key, self._shape); return k[0] if self.ndim == 1 else k
    def __getitem__(self, key): return self._dict.get(self._at(key), np.zeros(1, dtype=self._t)[0]) if self._plain(key) else self._get(key)
    def __setitem__(self, key, x):
        if not (self._plain(key) and _isnum(x)): return super().__setitem__(key, x)
        k = self._at(key); x = np.asarray([x]).astype(self._t)[0]
        if x == 0: self._dict.pop(k, None)
        else: self._dict[k] = x
    def __delitem__(self, key): del self._dict[self._at(key)]
    def __contains__(self, key): return key in self._dict
    def get(self, key, default=0): return self._dict.get(self._at(key), default)
    def keys(self): return self._dict.keys()
    def values(self): return self._dict.values()
    def items(self): return self._dict.items()
    def pop(self, key, *d): return self._dict.pop(key, *d)
    def setdefault(self, key, d=None): return self._dict.setdefault(key, d)
    def clear(self): self._dict.clear()
    def update(self, v): raise NotImplementedError('Direct update to DOK sparse format is not allowed.')


_CLASSES = {}
for _k in (_csr, _csc, _coo, _bsr, _dia, _lil, _dok):
    for _arr in (True, False):
        _name = _k.format + ('_array' if _arr else '_matrix'); _doc = f'Sparse {"array" if _arr else "matrix"} in the {_k.format.upper()} format. ' + (_k.__doc__ or '')
        globals()[_name] = _CLASSES[_k.format, _arr] = type(_name, ((sparray, _k) if _arr else (spmatrix, _k)), {'__doc__': _doc, '__module__': 'vectorphile.sparse', '__hash__': object.__hash__})
def _is(fmt):
    def f(x): return isinstance(x, _CLASSES[fmt, False])
    f.__name__ = f'isspmatrix_{fmt}'; f.__doc__ = f'Is x a {fmt}_matrix?'; return f
for _k in _FORMATS: globals()['isspmatrix_' + _k] = _is(_k)
