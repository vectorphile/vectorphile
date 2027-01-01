"""More made-up datasets, files in svmlight format and folders of text. The generators draw the same numbers as scikit-learn's for the same seed."""
import os

import vectorphile.numpy as np
from vectorphile.ml._arr import rng, table
from vectorphile.ml.pipeline import Bunch

__all__ = ['make_hastie_10_2', 'make_multilabel_classification', 'make_sparse_coded_signal', 'make_sparse_uncorrelated', 'make_spd_matrix', 'make_sparse_spd_matrix', 'make_biclusters', 'make_checkerboard',
           'dump_svmlight_file', 'load_svmlight_file', 'load_svmlight_files', 'load_files', 'clear_data_home', 'load_linnerud']


def _csr(data, idx, ptr, shape):
    from vectorphile.scipy.sparse import csr_matrix
    return csr_matrix((np.asarray(data, dtype='float64'), np.asarray(idx, dtype='int64'), np.asarray(ptr, dtype='int64')), shape=shape)


def make_hastie_10_2(n_samples=12000, *, random_state=None):
    """Ten normal numbers; the class is 1 where their squares add up to more than 9.34, else -1"""
    X = rng(random_state).normal(size=(n_samples, 10)); return X, np.where((X ** 2).sum(axis=1) > 9.34, 1.0, -1.0)


def make_multilabel_classification(n_samples=100, n_features=20, *, n_classes=5, n_labels=2, length=50, allow_unlabeled=True, sparse=False, return_indicator='dense', return_distributions=False, random_state=None):
    """Documents as word counts, each about several topics at once"""
    g = rng(random_state); pc = g.uniform(size=n_classes); pc = pc / pc.sum(); upto = np.cumsum(pc); pw = g.uniform(size=(n_features, n_classes)); pw = pw / pw.sum(axis=0); X = np.zeros((n_samples, n_features)); Y = []
    for i in range(n_samples):
        k = n_classes + 1
        while (not allow_unlabeled and k == 0) or k > n_classes: k = int(g.poisson(n_labels))
        y = set()
        while len(y) != k: y.update(np.searchsorted(upto, g.uniform(size=k - len(y))).tolist())
        y = list(y); m = 0
        while m == 0: m = int(g.poisson(length))
        if not y: words = g.randint(n_features, size=m)
        else: w = np.cumsum(pw[:, np.asarray(y)].sum(axis=1)); words = np.searchsorted(w / w[-1], g.uniform(size=m))
        X[i] = np.bincount(words, minlength=n_features).astype('float64'); Y.append(y)
    if sparse: from vectorphile.scipy.sparse import csr_matrix; X = csr_matrix(X)
    if return_indicator:
        D = np.zeros((n_samples, n_classes), dtype='int64')
        for i, y in enumerate(Y): D[i, np.asarray(y, dtype='int64')] = 1
        Y = D
        if return_indicator == 'sparse': from vectorphile.scipy.sparse import csr_matrix; Y = csr_matrix(D)
    return (X, Y, pc, pw) if return_distributions else (X, Y)


def make_sparse_coded_signal(n_samples, *, n_components, n_features, n_nonzero_coefs, random_state=None):
    """(signals, dictionary, code): every signal adds up n_nonzero_coefs atoms of unit length"""
    g = rng(random_state); D = g.standard_normal(size=(n_features, n_components)); D = D / np.sqrt((D ** 2).sum(axis=0)); X = np.zeros((n_components, n_samples))
    for i in range(n_samples): idx = np.arange(n_components); g.shuffle(idx); idx = idx[:n_nonzero_coefs]; X[idx, i] = g.standard_normal(size=n_nonzero_coefs)
    return tuple(np.squeeze(v.T) for v in (D @ X, D, X))


def make_sparse_uncorrelated(n_samples=100, n_features=10, *, random_state=None):
    """A target that depends on the first four features only"""
    g = rng(random_state); X = g.normal(loc=0, scale=1, size=(n_samples, n_features)); return X, g.normal(loc=X[:, 0] + 2 * X[:, 1] - 2 * X[:, 2] - 1.5 * X[:, 3], scale=np.ones(n_samples))


def make_spd_matrix(n_dim, *, random_state=None):
    """A random symmetric positive definite matrix"""
    g = rng(random_state); A = g.uniform(size=(n_dim, n_dim)); U, _, V = np.linalg.svd(A.T @ A); return U @ (1.0 + np.diag(g.uniform(size=n_dim))) @ V


def make_sparse_spd_matrix(n_dim=1, *, alpha=0.95, norm_diag=False, smallest_coef=0.1, largest_coef=0.9, sparse_format=None, random_state=None):
    """A symmetric positive definite matrix, most of whose Cholesky factor is 0 (a share alpha of it). Its numbers are our own for a seed."""
    g = rng(random_state); k = int(round((1 - alpha) * n_dim * n_dim)); low = np.zeros(n_dim * n_dim); low[g.permutation(n_dim * n_dim)[:k]] = g.uniform(smallest_coef, largest_coef, size=k)
    low = np.tril(low.reshape(n_dim, n_dim), -1); p = g.permutation(n_dim); C = low[p].T[p] - np.eye(n_dim); P = C.T @ C
    if norm_diag: d = 1.0 / np.sqrt(np.diag(P)); P = P * d[:, None] * d[None]
    if sparse_format is None: return P
    from vectorphile.scipy.sparse import csr_matrix
    return csr_matrix(P).asformat(sparse_format)


def _blocks(shape, rows, cols, fill, noise, shuffle, g, seed):
    r = np.repeat(np.arange(len(rows)), rows); c = np.repeat(np.arange(len(cols)), cols); out = fill(r, c)
    if noise > 0: out = out + g.normal(scale=noise, size=shape)
    if shuffle: h = rng(seed); a, b = h.permutation(shape[0]), h.permutation(shape[1]); out, r, c = out[a][:, b], r[a], c[b]
    return out, r, c


def make_biclusters(shape, n_clusters, *, noise=0.0, minval=10, maxval=100, shuffle=True, random_state=None):
    """(table, rows, columns): constant blocks along the diagonal, shuffled"""
    g = rng(random_state); level = g.uniform(minval, maxval, n_clusters); even = np.full(n_clusters, 1.0 / n_clusters); a, b = g.multinomial(shape[0], even), g.multinomial(shape[1], even)
    out, r, c = _blocks(shape, a, b, lambda r, c: np.where(r[:, None] == c[None], level[r][:, None] * np.ones((1, shape[1])), 0.0), noise, shuffle, g, random_state)
    k = np.arange(n_clusters)[:, None]; return out, r[None] == k, c[None] == k


def make_checkerboard(shape, n_clusters, *, noise=0.0, minval=10, maxval=100, shuffle=True, random_state=None):
    """(table, rows, columns): a board of constant blocks, shuffled"""
    g = rng(random_state); nr, nc = n_clusters if hasattr(n_clusters, '__len__') else (n_clusters, n_clusters); a, b = g.multinomial(shape[0], np.full(nr, 1.0 / nr)), g.multinomial(shape[1], np.full(nc, 1.0 / nc))
    level = np.asarray([[float(g.uniform(minval, maxval)) for _ in range(nc)] for _ in range(nr)]); out, r, c = _blocks(shape, a, b, lambda r, c: level[r][:, c], noise, shuffle, g, random_state)
    return out, r[None] == np.repeat(np.arange(nr), nc)[:, None], c[None] == np.tile(np.arange(nc), nr)[:, None]


# ---- files ----
def dump_svmlight_file(X, y, f, *, zero_based=True, comment=None, query_id=None, multilabel=False):
    """Writes the svmlight / libsvm text format: a target and the values that are not 0, one row per line"""
    X = table(X); n = X.shape[0]; Y = y.toarray() if hasattr(y, 'toarray') else np.asarray(y)
    if Y.ndim == 2 and Y.shape[1] == 1 and not multilabel: Y = Y.reshape(-1)
    if Y.ndim != 1 and not multilabel: raise ValueError(f'expected y of shape (n_samples,), got {Y.shape}')
    if Y.shape[0] != n: raise ValueError(f'X.shape[0] and y.shape[0] should be the same, got {n} and {Y.shape[0]} instead.')
    if query_id is not None and len(query_id) != n: raise ValueError(f'expected query_id of shape (n_samples,), got {np.asarray(query_id).shape}')
    out = []
    if comment:
        comment = comment.decode('ascii') if isinstance(comment, bytes) else comment
        if '\0' in comment: raise ValueError('comment string contains NUL byte')
        out += ['# Generated by dump_svmlight_file from vectorphile', f'# Column indices are {"zero" if zero_based else "one"}-based', '#'] + [f'# {s}' for s in comment.splitlines()]
    num = lambda v: str(v) if isinstance(v, int) else f'{v:.16g}'
    for i, (row, t) in enumerate(zip(X.tolist(), Y.tolist())):
        t = ','.join(str(j) for j, v in enumerate(t) if v) if multilabel and isinstance(t, list) else num(t)
        out.append(' '.join([t] + ([f'qid:{int(query_id[i])}'] if query_id is not None else []) + [f'{j + (not zero_based)}:{num(v)}' for j, v in enumerate(row) if v]))
    data = ('\n'.join(out) + '\n').encode()
    if hasattr(f, 'write'): f.write(data)
    else:
        with open(f, 'wb') as h: h.write(data)


def _svmlight(f, multilabel, offset, length):
    if hasattr(f, 'read'): raw = f.read()
    elif isinstance(f, int): raise TypeError('load_svmlight_file takes a path or an open file.')
    else:
        import bz2
        import gzip
        name = os.fspath(f)
        with (gzip.open if name.endswith('.gz') else bz2.open if name.endswith('.bz2') else open)(name, 'rb') as h: raw = h.read()
    if offset or length > 0:                                                # whole lines only: the one that starts after offset up to the one that holds the end
        a = 0 if offset == 0 else raw.find(b'\n', offset) + 1 or len(raw); b = len(raw)
        if length > 0 and offset + length < len(raw): b = raw.find(b'\n', offset + length) + 1 or len(raw)
        raw = raw[a:b]
    data, idx, ptr, y, q = [], [], [0], [], []
    for no, line in enumerate(raw.decode('utf-8').splitlines(), 1):
        part = line.split('#', 1)[0].split()
        if not part: continue
        if multilabel: y.append(tuple(sorted(float(v) for v in part.pop(0).split(','))) if ':' not in part[0] else ())
        else: y.append(float(part.pop(0)))
        if part and part[0].startswith('qid:'): q.append(int(part.pop(0)[4:]))
        last = -1
        for p in part:
            j, _, v = p.partition(':'); j = int(j)
            if j < 0: raise ValueError(f'Invalid index {j} in SVMlight/LibSVM data file.')
            if j <= last: raise ValueError(f'Feature indices in SVMlight/LibSVM data file should be sorted and unique (line {no}).')
            last = j; idx.append(j); data.append(float(v))
        ptr.append(len(idx))
    return data, idx, ptr, y if multilabel else np.asarray(y), np.asarray(q, dtype='int64')


def load_svmlight_files(files, *, n_features=None, dtype='float64', multilabel=False, zero_based='auto', query_id=False, offset=0, length=-1):
    """[X1, y1, X2, y2, ...] of several files that share their features"""
    part = offset != 0 or length > 0
    if part and n_features is None: raise ValueError('n_features is required when offset or length is specified.')
    if part and zero_based == 'auto': zero_based = True
    read = [_svmlight(f, multilabel, offset, length) for f in files]; shift = zero_based is False or zero_based == 'auto' and all(r[1] and min(r[1]) > 0 for r in read)
    if shift: read = [(d, [j - 1 for j in i], p, y, q) for d, i, p, y, q in read]
    most = max([max(r[1]) for r in read if r[1]] or [0]) + 1
    if n_features is not None and n_features < most: raise ValueError(f'n_features was set to {n_features}, but input file contains {most} features')
    out = []
    for d, i, p, y, q in read: out += [_csr(d, i, p, (len(p) - 1, n_features or most)), y] + ([q] if query_id else [])
    return out


def load_svmlight_file(f, *, n_features=None, dtype='float64', multilabel=False, zero_based='auto', query_id=False, offset=0, length=-1):
    """(X, y) of a file in svmlight / libsvm format, X sparse; .gz and .bz2 are opened too"""
    return tuple(load_svmlight_files([f], n_features=n_features, dtype=dtype, multilabel=multilabel, zero_based=zero_based, query_id=query_id, offset=offset, length=length))


def load_files(container_path, *, description=None, categories=None, load_content=True, shuffle=True, encoding=None, decode_error='strict', random_state=0, allowed_extensions=None):
    """Text files in one folder per class"""
    top = os.fspath(container_path); names = [d for d in sorted(os.listdir(top)) if os.path.isdir(os.path.join(top, d)) and (categories is None or d in categories)]; files, target = [], []
    for k, d in enumerate(names):
        for f in sorted(os.listdir(os.path.join(top, d))):
            if allowed_extensions is None or os.path.splitext(f)[1] in allowed_extensions: files.append(os.path.join(top, d, f)); target.append(k)
    if shuffle: order = np.arange(len(files)); rng(random_state).shuffle(order); files = [files[i] for i in order.tolist()]; target = [target[i] for i in order.tolist()]
    out = Bunch(filenames=np.asarray(files), target_names=names, target=np.asarray(target, dtype='int64'), DESCR=description)
    if load_content:
        data = []
        for f in files:
            with open(f, 'rb') as h: data.append(h.read())
        out['data'] = [d.decode(encoding, decode_error) for d in data] if encoding is not None else data
    return out


_LINNERUD = ([[5, 162, 60], [2, 110, 60], [12, 101, 101], [12, 105, 37], [13, 155, 58], [4, 101, 42], [8, 101, 38], [6, 125, 40], [15, 200, 40], [17, 251, 250], [17, 120, 38], [13, 210, 115], [14, 215, 105], [1, 50, 50],
              [6, 70, 31], [12, 210, 120], [4, 60, 25], [11, 230, 80], [15, 225, 73], [2, 110, 43]],
             [[191, 36, 50], [189, 37, 52], [193, 38, 58], [162, 35, 62], [189, 35, 46], [182, 36, 56], [211, 38, 56], [167, 34, 60], [176, 31, 74], [154, 33, 56], [169, 34, 50], [166, 33, 52], [154, 34, 64], [247, 46, 50],
              [193, 36, 46], [202, 37, 62], [176, 37, 54], [157, 32, 52], [156, 33, 54], [138, 33, 68]])


def load_linnerud(*, return_X_y=False, as_frame=False):
    """Linnerud's fitness club: three exercises (chin-ups, sit-ups, jumps) and three body measures (weight, waist, pulse) of twenty men"""
    X, Y = (np.asarray(v, dtype='float64') for v in _LINNERUD); xn, yn = ['Chins', 'Situps', 'Jumps'], ['Weight', 'Waist', 'Pulse']; frame = None
    if as_frame:
        from vectorphile.data import DataFrame
        cols = lambda A, names: {n: A[:, j].tolist() for j, n in enumerate(names)}
        frame = DataFrame({**cols(X, xn), **cols(Y, yn)}); X, Y = DataFrame(cols(X, xn)), DataFrame(cols(Y, yn))
    return (X, Y) if return_X_y else Bunch(data=X, target=Y, feature_names=xn, target_names=yn, frame=frame, DESCR=load_linnerud.__doc__)


def clear_data_home(data_home=None):
    """Deletes the files datasets.py downloaded into its cache folder (openml, california housing); anything else in the folder stays"""
    from vectorphile.ml.datasets import get_data_home
    home = get_data_home(data_home); gone = []
    for name in os.listdir(home):
        if name.startswith(('openml', 'cal_housing', 'california')):
            p = os.path.join(home, name); gone.append(p)
            if os.path.isdir(p):
                for base, dirs, files in os.walk(p, topdown=False):
                    for f in files: os.remove(os.path.join(base, f))
                    for d in dirs: os.rmdir(os.path.join(base, d))
                os.rmdir(p)
            else: os.remove(p)
    return gone
