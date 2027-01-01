"""Matrix Market files (.mtx, .mtx.gz), as scipy.io: 'coordinate' files give a sparse coo_matrix, 'array' files a dense array."""
import gzip


def _open(source, mode):
    return gzip.open(source, mode + 't', encoding='utf-8') if str(source).endswith('.gz') else open(source, mode, encoding='utf-8')


def _header(f):
    head = f.readline().lower().split()
    if len(head) != 5 or head[0] != '%%matrixmarket' or head[1] != 'matrix' or head[2] not in ('coordinate', 'array'):
        raise ValueError('not a Matrix Market file')
    if head[3] not in ('real', 'integer', 'pattern', 'double', 'complex') or head[4] not in ('general', 'symmetric', 'skew-symmetric', 'hermitian'):
        raise ValueError(f'Matrix Market field {head[3]} {head[4]} is not supported')
    line = f.readline()
    while line and (line.startswith('%') or not line.strip()):
        line = f.readline()
    return head[2:], [int(v) for v in line.split()]


def mminfo(source):
    with _open(source, 'r') as f:
        (form, field, sym), size = _header(f)
    r, c = size[:2]
    return r, c, size[2] if form == 'coordinate' else r * c, form, 'real' if field == 'double' else field, sym


def mmread(source):
    import vectorphile.numpy as np
    from vectorphile.sparse import coo_matrix
    with _open(source, 'r') as f:
        (form, field, sym), size = _header(f)
        body = [ln.split() for ln in f if ln.strip() and not ln.startswith('%')]
    sign = -1 if sym == 'skew-symmetric' else 1
    num = (lambda w: int(w[0])) if field == 'integer' else (lambda w: complex(float(w[0]), float(w[1]))) if field == 'complex' else (lambda w: float(w[0]))
    other = (lambda v: complex(v).conjugate()) if sym == 'hermitian' else (lambda v: sign * v)
    R, C = size[:2]
    if form == 'array':
        out = [[0] * C for _ in range(R)]
        it = iter(num(ln) for ln in body)
        for c in range(C):
            for r in range(0 if sym == 'general' else c + (sign < 0), R):
                out[r][c] = v = next(it)
                if sym != 'general' and r != c:
                    out[c][r] = other(v)
        return np.array(out)
    if len(body) != size[2]:
        raise ValueError(f'Matrix Market file lists {len(body)} entries, not {size[2]}')
    row, col = [int(ln[0]) - 1 for ln in body], [int(ln[1]) - 1 for ln in body]
    val = [1.0] * len(body) if field == 'pattern' else [num(ln[2:]) for ln in body]
    if row and not (0 <= min(row) and max(row) < R and 0 <= min(col) and max(col) < C):
        raise ValueError('Matrix Market entry lies outside the matrix')
    if sym != 'general':
        off = [i for i in range(len(row)) if row[i] != col[i]]
        row, col, val = row + [col[i] for i in off], col + [row[i] for i in off], val + [other(val[i]) for i in off]
    return coo_matrix((val, (row, col)), shape=(R, C))


def mmwrite(target, a, comment='', field=None, precision=None):
    one = (lambda v: repr(float(v))) if precision is None else (lambda v: f'{v:.{precision}e}')
    def kind(vals): return 'complex' if any(isinstance(v, complex) for v in vals) else 'integer' if all(isinstance(v, int) for v in vals) else 'real'
    def text(k): return (lambda v: f'{one(complex(v).real)} {one(complex(v).imag)}') if k == 'complex' else (lambda v: str(int(v))) if k == 'integer' else one
    with _open(target, 'w') as f:
        if hasattr(a, 'nnz'):
            a = a.tocoo(); row, col, val = a.row.tolist(), a.col.tolist(), a.data.tolist(); k = field or kind(val); fmt = text(k)
            f.write(f'%%MatrixMarket matrix coordinate {k} general\n%{comment}\n{a.shape[0]} {a.shape[1]} {len(val)}\n')
            f.writelines(f'{r + 1} {c + 1}\n' if k == 'pattern' else f'{r + 1} {c + 1} {fmt(v)}\n' for r, c, v in zip(row, col, val))
            return
        rows = a.tolist() if hasattr(a, 'tolist') else [list(r) for r in a]
        k = field or kind([v for r in rows for v in r]); fmt = text(k)
        f.write(f'%%MatrixMarket matrix array {k} general\n%{comment}\n{len(rows)} {len(rows[0]) if rows else 0}\n')
        f.writelines(fmt(r[c]) + '\n' for c in range(len(rows[0]) if rows else 0) for r in rows)
