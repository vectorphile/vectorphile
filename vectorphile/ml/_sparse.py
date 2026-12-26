"""A compressed sparse row matrix for vectorphile's text and one-hot features.

CSR holds data (array 'd'), indices (array 'i', column of each value) and indptr (array 'q', n + 1 row offsets). It keeps
what the estimators need: row selection, horizontal stacking, densifying, products with dense matrices and row norms,
with the loops in the native _vp_prep kernels.
"""
import array as _array

from vectorphile._core import _vp_prep as _P


class CSR:
    __slots__ = ('data', 'indices', 'indptr', 'shape')
    format = 'csr'

    def __init__(self, data, indices, indptr, shape):
        self.data = data if isinstance(data, _array.array) and data.typecode == 'd' else _array.array('d', data)
        self.indices = indices if isinstance(indices, _array.array) and indices.typecode == 'i' else _array.array('i', indices)
        self.indptr = indptr if isinstance(indptr, _array.array) and indptr.typecode == 'q' else _array.array('q', indptr)
        self.shape = (int(shape[0]), int(shape[1]))

    # ------------------------------------------------------------ construction
    @classmethod
    def from_rows(cls, rows, p):
        """rows: one dict {column: value} (or list of (column, value)) per row"""
        data, ind, ptr = _array.array('d'), _array.array('i'), _array.array('q', [0])
        for r in rows:
            items = sorted(r.items()) if isinstance(r, dict) else sorted(r)
            for j, v in items:
                if v:
                    ind.append(j); data.append(v)
            ptr.append(len(data))
        return cls(data, ind, ptr, (len(ptr) - 1, p))

    @classmethod
    def from_scipy(cls, S):
        S = S.tocsr()
        return cls(_array.array('d', S.data.astype('float64').tobytes()) if hasattr(S.data, 'tobytes') else S.data,
                   [int(i) for i in S.indices], [int(i) for i in S.indptr], S.shape)

    @classmethod
    def from_dense(cls, M):
        from vectorphile.ml.tree import Matrix
        M = Matrix(M); f = M.flat(); p = M.p
        data, ind, ptr = _array.array('d'), _array.array('i'), _array.array('q', [0])
        for i in range(M.n):
            row = f[i * p:(i + 1) * p]
            for j, v in enumerate(row):
                if v != 0.0:
                    ind.append(j); data.append(v)
            ptr.append(len(data))
        return cls(data, ind, ptr, (M.n, p))

    # ------------------------------------------------------------ basics
    @property
    def nnz(self):
        return self.indptr[-1]

    @property
    def ndim(self):
        return 2

    def __len__(self):
        return self.shape[0]

    def __repr__(self):
        return f'<{self.shape[0]}x{self.shape[1]} vectorphile CSR matrix with {self.nnz} stored values>'

    def tocsr(self):
        return self

    def copy(self):
        return CSR(_array.array('d', self.data), _array.array('i', self.indices), _array.array('q', self.indptr), self.shape)

    def toarray(self):
        from vectorphile.ml.tree import Matrix
        n, p = self.shape
        buf = _array.array('d'); buf.frombytes(_P.csr_dense(self.data, self.indices, self.indptr, n, p))
        M = Matrix.__new__(Matrix); M.buf, M.n, M.p = buf, n, p
        return M

    todense = toarray

    def tolist(self):
        return self.toarray().tolist()

    def __array__(self, dtype=None, copy=None):
        return self.toarray().__array__(dtype)

    def take_rows(self, idx):
        d, c, r = self.data, self.indices, self.indptr
        data, ind, ptr = _array.array('d'), _array.array('i'), _array.array('q', [0])
        for i in idx:
            a, b = r[i], r[i + 1]
            data.extend(d[a:b]); ind.extend(c[a:b]); ptr.append(len(data))
        return CSR(data, ind, ptr, (len(ptr) - 1, self.shape[1]))

    def __getitem__(self, key):
        if isinstance(key, tuple):
            rows, cols = key
            out = self[rows]
            if cols == slice(None):
                return out
            return out.toarray()[:, cols]
        if isinstance(key, slice):
            return self.take_rows(range(*key.indices(self.shape[0])))
        if isinstance(key, int):
            return self.take_rows([key])
        key = list(key.tolist() if hasattr(key, 'tolist') else key)
        if key and isinstance(key[0], bool):
            key = [i for i, b in enumerate(key) if b]
        return self.take_rows(key)

    def getrow(self, i):
        return self.take_rows([i])

    # ------------------------------------------------------------ algebra
    def dot(self, W, k=None):
        """self (n x p) @ W (p x k), W a flat buffer or Matrix; returns array('d') n x k"""
        from vectorphile.ml.tree import Matrix
        if isinstance(W, Matrix):
            k, W = W.p, W.flat()
        out = _array.array('d'); out.frombytes(_P.csr_matvec(self.data, self.indices, self.indptr, self.shape[0], self.shape[1], W, k))
        return out

    def tdot(self, R, k):
        """self^T (p x n) @ R (n x k); returns array('d') p x k"""
        out = _array.array('d'); out.frombytes(_P.csr_tmatvec(self.data, self.indices, self.indptr, self.shape[0], self.shape[1], R, k))
        return out

    def normalize_rows(self, norm='l2'):
        _P.csr_normalize(self.data, self.indptr, self.shape[0], {'l2': 2, 'l1': 1, 'max': 0}[norm])
        return self

    def scale_columns(self, w):
        d, c = self.data, self.indices
        for t in range(len(d)):
            d[t] *= w[c[t]]
        return self

    def sum(self, axis=None):
        if axis is None:
            return sum(self.data)
        if axis == 0:
            out = [0.0] * self.shape[1]
            for j, v in zip(self.indices, self.data):
                out[j] += v
            return out
        r, d = self.indptr, self.data
        return [sum(d[r[i]:r[i + 1]]) for i in range(self.shape[0])]


def hstack(blocks):
    """stack CSR and dense blocks side by side into one CSR"""
    from vectorphile.ml.tree import Matrix
    bl = [b if isinstance(b, CSR) else (CSR.from_scipy(b) if hasattr(b, 'tocsr') else CSR.from_dense(b)) for b in blocks]
    n = bl[0].shape[0]
    for b in bl:
        if b.shape[0] != n:
            raise ValueError('blocks must have the same number of rows')
    data, ind, ptr = _array.array('d'), _array.array('i'), _array.array('q', [0])
    offs, o = [], 0
    for b in bl:
        offs.append(o); o += b.shape[1]
    for i in range(n):
        for b, off in zip(bl, offs):
            a, e = b.indptr[i], b.indptr[i + 1]
            data.extend(b.data[a:e])
            if off:
                ind.extend(j + off for j in b.indices[a:e])
            else:
                ind.extend(b.indices[a:e])
        ptr.append(len(data))
    return CSR(data, ind, ptr, (n, o))


def issparse(X):
    return isinstance(X, CSR) or (hasattr(X, 'tocsr') and hasattr(X, 'nnz'))
