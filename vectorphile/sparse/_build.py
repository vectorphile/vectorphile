"""Making sparse arrays: diagonals, blocks, products, random ones, files"""
from __future__ import annotations
import math

import vectorphile.numpy as np
from vectorphile.scipy._base import _in
from vectorphile.sparse._base import (_CLASSES, _Dense, _b, _ints, _isnum, _norm_shape, _ravel, _rt, _unravel, _zbuf, coo_array, coo_matrix, issparse, sparray)


def _coo(i, j, v, shape, arr=True, fmt=None): c = _CLASSES['coo', arr]((v, (i, j)), shape=shape); return c.asformat(fmt) if fmt else c
def _any(a): return any(isinstance(x, sparray) for x in a)
def _as(x): return x if issparse(x) else coo_array(np.atleast_2d(np.asarray(_in(x))))


def diags_array(diagonals, /, *, offsets=0, shape=None, format=None, dtype=None): return _diags(diagonals, offsets, shape, format, dtype, True)
def diags(diagonals, offsets=0, shape=None, format=None, dtype=None):
    """A matrix from its diagonals"""
    return _diags(diagonals, offsets, shape, format, dtype, False)
def _diags(d, off, shape, fmt, dtype, arr):
    if _isnum(off):
        d = [_in(d)] if not len(d) or _isnum(d[0]) else [np.atleast_1d(np.asarray(_in(d[0])))] if len(d) == 1 else None
        if d is None: raise ValueError('Different number of diagonals and offsets.')
        off = [off]
    d = [np.atleast_1d(np.asarray(_in(x))) for x in d]; off = [int(o) for o in off]
    if len(d) != len(off): raise ValueError('Different number of diagonals and offsets.')
    if shape is None: m = d[0].size + abs(off[0]); shape = (m, m)
    shape = _norm_shape(shape); m, n = shape; t = np.dtype(dtype) if dtype is not None else _rt(*[x.dtype for x in d]); t = t if t.kind in 'fc' or dtype is not None else np.dtype(t); w = max([min(m + o, n - o) + max(0, o) for o in off] + [0]); data = np.zeros((len(d), w), dtype=t)
    for r, (x, o) in enumerate(zip(d, off)):
        k = max(0, o); L = min(m + o, n - o, min(m, n))
        if L < 0: raise ValueError(f'Offset {o} (index {r}) out of bounds')
        if x.size != L and x.size != 1: raise ValueError(f'Diagonal length (index {r}: {x.size} at offset {o}) does not agree with array size ({m}, {n}).')
        if L: data[r, k:k + L] = x if x.size == L else np.full(L, x[0])
    a = _CLASSES['dia', arr]((data, off), shape=shape); return a.asformat(fmt) if fmt else a
def spdiags(data, diags, m=None, n=None, format=None):
    """A matrix from the rows of data, each a diagonal"""
    if m is None: m = n = len(np.atleast_2d(np.asarray(data))[0])
    elif n is None: m, n = m
    a = _CLASSES['dia', False]((data, diags), shape=(m, n)); return a.asformat(format) if format else a
def eye_array(m, n=None, *, k=0, dtype=float, format=None): return _eye(m, n, k, dtype, format, True)
def eye(m, n=None, k=0, dtype=float, format=None):
    """Ones on a diagonal"""
    return _eye(m, n, k, dtype, format, False)
def _eye(m, n, k, dtype, fmt, arr):
    m, n = int(m), int(m if n is None else n); a = np.arange(max(min(m + min(k, 0), n - max(k, 0)), 0)); c = _coo(a - min(k, 0), a + max(k, 0), np.ones(a.size, dtype=dtype or 'float64'), (m, n), arr); return c.asformat(fmt or 'dia')
def identity(n, dtype='d', format=None): return eye(n, n, dtype='float64' if dtype == 'd' else dtype, format=format)


def kron(A, B, format=None):
    """The Kronecker product"""
    A, B = _in(A), _in(B); arr = _any((A, B)) or not (issparse(A) or issparse(B)); a, b = _as(A).tocoo(), _as(B).tocoo(); (m, n), (p, q) = a.shape, b.shape; r = lambda x, s, y: (x[:, None] * s + y[None, :]).reshape(-1)
    c = _coo(r(a.row, p, b.row), r(a.col, q, b.col), (a.data[:, None] * b.data[None, :]).reshape(-1), (m * p, n * q), arr); return c.asformat(format if format else 'bsr' if (A.format if issparse(A) else '') == 'bsr' else 'coo')
def kronsum(A, B, format=None):
    """kron(I, A) + kron(B, I)"""
    a, b = _as(_in(A)), _as(_in(B))
    if a.shape[0] != a.shape[1] or b.shape[0] != b.shape[1]: raise ValueError('A and B must be square')
    arr = _any((A, B)); r = kron(_eye(b.shape[0], None, 0, a.dtype, None, arr), a) + kron(b, _eye(a.shape[0], None, 0, b.dtype, None, arr)); return r.asformat(format or 'csr')


def block_array(blocks, *, format=None, dtype=None): return _blocks(blocks, format, dtype, True)
def bmat(blocks, format=None, dtype=None):
    """One matrix from a grid of blocks; None stands for zeros"""
    return _blocks(blocks, format, dtype, _any(b for r in blocks for b in r))
def _blocks(bl, fmt, dtype, arr):
    bl = [[None if b is None else _as(_in(b)) for b in r] for r in bl]; M, N = len(bl), len(bl[0]) if bl else 0; h, w = [None] * M, [None] * N; out = []
    if any(len(r) != N for r in bl): raise ValueError('blocks must be 2-D')
    for r in range(M):
        for c in range(N):
            b = bl[r][c]
            if b is None: continue
            if h[r] is None: h[r] = b.shape[0]
            if w[c] is None: w[c] = b.shape[1]
            if h[r] != b.shape[0]: raise ValueError(f'blocks[{r},:] has incompatible row dimensions. Got blocks[{r},{c}].shape[0] == {b.shape[0]}, expected {h[r]}.')
            if w[c] != b.shape[1]: raise ValueError(f'blocks[:,{c}] has incompatible column dimensions. Got blocks[{r},{c}].shape[1] == {b.shape[1]}, expected {w[c]}.')
    if None in h: raise ValueError(f'blocks[{h.index(None)},:] are all None')
    if None in w: raise ValueError(f'blocks[:,{w.index(None)}] are all None')
    t = np.dtype(dtype) if dtype is not None else _rt(*[b.dtype for r in bl for b in r if b is not None]); i, j, v = [np.zeros(0, dtype='int64')], [np.zeros(0, dtype='int64')], [np.zeros(0, dtype=t)]
    for r in range(M):
        for c in range(N):
            if bl[r][c] is not None: b = bl[r][c].tocoo(); i.append(b.row + sum(h[:r])); j.append(b.col + sum(w[:c])); v.append(b.data.astype(t))
    return _coo(np.concatenate(i), np.concatenate(j), np.concatenate(v), (sum(h), sum(w)), arr, fmt)
def _stack(b, fmt, dtype, down):
    b = [_in(x) for x in b]; f = [x.format if issparse(x) else None for x in b]; want = fmt or ('csr' if down and set(f) == {'csr'} else 'csc' if not down and set(f) == {'csc'} else 'csr' if not down and set(f) == {'csr'} else 'coo')
    b = [x.reshape((1, -1)) if issparse(x) and x.ndim == 1 else x for x in b]; return _blocks([[x] for x in b] if down else [b], want, dtype, _any(b))
def hstack(blocks, format=None, dtype=None):
    """Side by side"""
    return _stack(blocks, format, dtype, False)
def vstack(blocks, format=None, dtype=None):
    """On top of each other"""
    return _stack(blocks, format, dtype, True)
def block_diag(mats, format=None, dtype=None):
    """Blocks along the diagonal"""
    b = [_as(_in(m)) for m in mats]; i, j, v, r, c = [], [], [], 0, 0; t = np.dtype(dtype) if dtype is not None else _rt(*[x.dtype for x in b])
    for x in b: x = x.tocoo(); i.append(x.row + r); j.append(x.col + c); v.append(x.data.astype(t)); r += x.shape[0]; c += x.shape[1]
    return _coo(np.concatenate(i), np.concatenate(j), np.concatenate(v), (r, c), _any(mats) or not any(map(issparse, mats)), format)


def _rng(r): return r if r is not None and not isinstance(r, int) else np.random.default_rng(r)
def random_array(shape, *, density=0.01, format='coo', dtype=None, rng=None, data_sampler=None, random_state=None):
    """Random places, with values from [0, 1) or from data_sampler(size=...)"""
    return _random(_norm_shape(shape), density, format, dtype, rng if rng is not None else random_state, data_sampler, True)
def random(m, n, density=0.01, format='coo', dtype=None, rng=None, data_rvs=None, random_state=None):
    """A random matrix of the given density"""
    f = None if data_rvs is None else lambda size=None: data_rvs(size); return _random((int(m), int(n)), density, format, dtype, rng if rng is not None else random_state, f, False)
def rand(m, n, density=0.01, format='coo', dtype=None, rng=None, random_state=None): return random(m, n, density, format, dtype, rng, None, random_state)
def _random(s, d, fmt, dtype, rng, f, arr):
    if not 0 <= d <= 1: raise ValueError('density expected to be 0 <= density <= 1')
    g = _rng(rng); n = math.prod(s); k = round(d * n); t = np.dtype(dtype or 'float64'); u = getattr(g, 'random', None) or g.random_sample
    if k * 3 > n: at = np.sort(np.argsort(np.asarray(u(n)))[:k])
    else:
        at = np.zeros(0, dtype='int64')
        while at.size < k: at = np.unique(np.concatenate([at, (np.asarray(u(k + 8)) * n).astype('int64')]))
        at = at[np.sort(np.argsort(np.asarray(u(at.size)))[:k])]
    v = np.asarray(f(size=k)) if f else np.asarray(u(k)) if t.kind == 'f' else np.asarray(u(k)) + 1j * np.asarray(u(k)) if t.kind == 'c' else (np.asarray(u(k)) * 100 + 1).astype('int64')
    return _CLASSES['coo', arr]((v.astype(t), tuple(_unravel(at.astype('int64'), s))), shape=s).asformat(fmt)


def find(A):
    """Rows, columns and values of the nonzero elements"""
    c = _as(_in(A)).tocoo()._summed(); k = np.flatnonzero(c.data != 0); return c.row[k], c.col[k], c.data[k]
def _tri(A, k, fmt, f):
    c = _as(_in(A)).tocoo(); q = np.flatnonzero(f(c.row + k, c.col)); return _coo(c.row[q], c.col[q], c.data[q], c.shape, not issparse(A) or isinstance(A, sparray), fmt)
def tril(A, k=0, format=None):
    """The part on and below the k-th diagonal"""
    return _tri(A, k, format, lambda i, j: i >= j)
def triu(A, k=0, format=None):
    """The part on and above the k-th diagonal"""
    return _tri(A, k, format, lambda i, j: i <= j)
def swapaxes(A, axis1, axis2): return A.swapaxes(axis1, axis2)
def permute_dims(A, axes=None, copy=False): return A.transpose(axes, copy=copy)
def matrix_transpose(A): return A.mT
def expand_dims(A, /, *, axis=0):
    c = A.tocoo(); a = axis % (A.ndim + 1); co = list(c.coords); co.insert(a, np.zeros(c.data.size, dtype='int64')); s = list(A.shape); s.insert(a, 1); return coo_array((c.data, tuple(co)), shape=tuple(s))


def get_index_dtype(arrays=(), maxval=None, check_contents=False):
    """The type of index arrays; vectorphile always uses int64"""
    return np.int64
def safely_cast_index_arrays(A, idx_dtype=np.int64, msg=''):
    """The index arrays of A as idx_dtype, or a ValueError if a number does not fit"""
    out = []; lim = np.iinfo(idx_dtype).max; a = A.coords if A.format == 'coo' else (A.offsets,) if A.format == 'dia' else (A.indices, A.indptr)
    for x in a:
        if x.size and int(np.abs(x).max()) > lim: raise ValueError(f'{msg or "an index"} is too large for {idx_dtype}')
        out.append(x.astype(idx_dtype))
    return tuple(out) if len(out) > 1 else out[0]


def save_npz(file, matrix, compressed=True):
    """Save in SciPy's .npz layout"""
    f = matrix.format; d = {'format': np.asarray(f.encode()), 'shape': np.asarray(matrix.shape), 'data': matrix.data}
    if f in ('csr', 'csc', 'bsr'): d.update(indices=matrix.indices, indptr=matrix.indptr)
    elif f == 'dia': d['offsets'] = matrix.offsets
    elif f == 'coo': d.update(row=matrix.row, col=matrix.col) if matrix.ndim == 2 else d.update(coords=np.stack(matrix.coords))
    else: raise NotImplementedError(f'Save is not implemented for sparse matrix of format {f}.')
    if isinstance(matrix, sparray): d['_is_array'] = np.asarray(True)
    d['format'] = np.asarray(list(f.encode()), dtype='uint8') if d['format'].dtype.kind not in 'S' else d['format']
    (np.savez_compressed if compressed else np.savez)(file, **d)
def load_npz(file):
    """Load a file of save_npz, or of SciPy's"""
    with np.load(file) as z:
        f = z['format']; f = f.item() if hasattr(f, 'item') and f.size == 1 else bytes(f.tolist()) if hasattr(f, 'tolist') else f; f = f.decode() if isinstance(f, bytes) else str(f); K = _CLASSES[f, '_is_array' in z.files]; s = tuple(z['shape'].tolist())
        if f in ('csr', 'csc', 'bsr'): return K((z['data'], z['indices'], z['indptr']), shape=s)
        if f == 'dia': return K((z['data'], z['offsets']), shape=s)
        return K((z['data'], (z['row'], z['col']) if 'row' in z.files else tuple(z['coords'])), shape=s)
