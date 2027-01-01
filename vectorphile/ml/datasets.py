"""Datasets: the classic bundled tables, downloadable real-world sets and synthetic generators.

Loaders return a Bunch (data, target, feature_names, target_names, frame, DESCR) or (X, y) with return_X_y=True.
data is a Matrix (dense float64), target a list; as_frame=True gives vectorphile DataFrames instead.
Generators follow scikit-learn's algorithms (same shapes, defaults and geometry) and return (Matrix, list).
"""
import csv
import gzip
import io
import json
import math
import os
import random as _random
import tarfile
import urllib.request

from vectorphile.ml.pipeline import Bunch
from vectorphile.ml.tree import Matrix

_HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), '_datasets')
_META = None


def _meta(key):
    global _META
    if _META is None:
        with open(os.path.join(_HERE, 'meta.json'), encoding='utf-8') as f:
            _META = json.load(f)
    return _META[key]


def get_data_home(data_home=None):
    """Where downloaded datasets are cached: data_home, else $VECTORPHILE_DATA, else ~/vectorphile_data."""
    d = data_home or os.environ.get('VECTORPHILE_DATA') or os.path.join(os.path.expanduser('~'), 'vectorphile_data')
    d = os.fspath(d)
    os.makedirs(d, exist_ok=True)
    return d


def _rng(random_state):
    if isinstance(random_state, _random.Random):
        return random_state
    if random_state is not None and not isinstance(random_state, int):
        if hasattr(random_state, 'integers'):
            return _random.Random(int(random_state.integers(0, 2 ** 31 - 1)))
        if hasattr(random_state, 'randint'):
            return _random.Random(int(random_state.randint(0, 2 ** 31 - 1)))
    return _random.Random(random_state)


def _frame(rows, feature_names, target, target_name):
    from vectorphile.data import DataFrame, Series
    cols = {n: [r[j] for r in rows] for j, n in enumerate(feature_names)}
    data = DataFrame(cols, columns=list(feature_names))
    frame = DataFrame({**cols, **({target_name: list(target)} if not isinstance(target_name, list) else
                                  {n: [t[j] for t in target] for j, n in enumerate(target_name)})},
                      columns=list(feature_names) + (target_name if isinstance(target_name, list) else [target_name]))
    tgt = Series(list(target), name=target_name) if not isinstance(target_name, list) else \
        DataFrame({n: [t[j] for t in target] for j, n in enumerate(target_name)}, columns=target_name)
    return data, tgt, frame


def _finish(rows, target, feature_names, target_names, descr, return_X_y, as_frame, target_column='target', **extra):
    if as_frame:
        data, tgt, frame = _frame(rows, feature_names, target, target_column)
    else:
        data, tgt, frame = Matrix(rows), list(target), None
    if return_X_y:
        return data, tgt
    return Bunch(data=data, target=tgt, frame=frame, feature_names=list(feature_names),
                 target_names=list(target_names) if target_names is not None else None, DESCR=descr, **extra)


def _read_header_csv(name):
    """sklearn's bundled csv layout: first line n_samples, n_features, class names...; then rows with the label last."""
    with open(os.path.join(_HERE, name), encoding='utf-8') as f:
        rd = csv.reader(f)
        head = next(rd)
        rows, target = [], []
        for r in rd:
            if r:
                rows.append([float(v) for v in r[:-1]])
                target.append(int(r[-1]))
    return head, rows, target


def _load_simple(key, file, descr, return_X_y, as_frame):
    _, rows, target = _read_header_csv(file)
    m = _meta(key)
    return _finish(rows, target, m['feature_names'], m['target_names'], descr, return_X_y, as_frame, m['target_column'])


def load_iris(*, return_X_y=False, as_frame=False):
    """Fisher's iris: 150 flowers, 4 measurements, 3 species."""
    return _load_simple('iris', 'iris.csv', 'Iris plants dataset (Fisher, 1936): 150 samples, 4 features, 3 classes.', return_X_y, as_frame)


def load_wine(*, return_X_y=False, as_frame=False):
    """UCI wine recognition: 178 wines, 13 chemical measurements, 3 cultivars."""
    return _load_simple('wine', 'wine_data.csv', 'Wine recognition dataset (UCI): 178 samples, 13 features, 3 classes.', return_X_y, as_frame)


def load_breast_cancer(*, return_X_y=False, as_frame=False):
    """Wisconsin diagnostic breast cancer: 569 tumours, 30 features, malignant or benign."""
    return _load_simple('breast_cancer', 'breast_cancer.csv',
                        'Breast cancer Wisconsin (diagnostic) dataset (UCI): 569 samples, 30 features, 2 classes.', return_X_y, as_frame)


def load_digits(*, n_class=10, return_X_y=False, as_frame=False):
    """UCI optical handwritten digits: 1,797 8x8 images, pixel values 0..16. The Bunch also has images (n, 8, 8)."""
    with gzip.open(os.path.join(_HERE, 'digits.csv.gz'), 'rt', encoding='utf-8') as f:
        rows, target = [], []
        for line in f:
            v = line.strip().split(',')
            if len(v) < 65:
                continue
            t = int(float(v[-1]))
            if t < n_class:
                rows.append([float(x) for x in v[:-1]])
                target.append(t)
    m = _meta('digits')
    images = [[r[i * 8:(i + 1) * 8] for i in range(8)] for r in rows]
    return _finish(rows, target, m['feature_names'], list(range(n_class)), 'Optical recognition of handwritten digits (UCI): 8x8 images.',
                   return_X_y, as_frame, m['target_column'], images=images)


def load_diabetes(*, return_X_y=False, as_frame=False, scaled=True):
    """Efron et al. diabetes progression: 442 patients, 10 baseline variables, a quantitative target one year on.
    scaled=True centres every column and divides it by its standard deviation times sqrt(n_samples), as scikit-learn does."""
    with gzip.open(os.path.join(_HERE, 'diabetes_data_raw.csv.gz'), 'rt', encoding='utf-8') as f:
        rows = [[float(x) for x in line.split()] for line in f if line.strip()]
    with gzip.open(os.path.join(_HERE, 'diabetes_target.csv.gz'), 'rt', encoding='utf-8') as f:
        target = [float(line) for line in f if line.strip()]
    if scaled:
        n, p = len(rows), len(rows[0])
        for j in range(p):
            col = [r[j] for r in rows]
            mu = sum(col) / n
            sd = math.sqrt(sum((v - mu) ** 2 for v in col) / n) or 1.0
            for r in rows:
                r[j] = (r[j] - mu) / sd / math.sqrt(n)
    m = _meta('diabetes')
    return _finish(rows, target, m['feature_names'], None, 'Diabetes dataset (Efron et al., 2004): 442 samples, 10 features.',
                   return_X_y, as_frame, m['target_column'])


# ---------------------------------------------------------------- downloads

def _fetch(url, path, timeout=60):
    req = urllib.request.Request(url, headers={'User-Agent': 'vectorphile-datasets'})
    tmp = path + '.part'
    with urllib.request.urlopen(req, timeout=timeout) as r, open(tmp, 'wb') as f:
        while True:
            b = r.read(1 << 16)
            if not b:
                break
            f.write(b)
    os.replace(tmp, path)
    return path


def fetch_california_housing(*, data_home=None, download_if_missing=True, return_X_y=False, as_frame=False, n_retries=3, delay=1.0):
    """1990 California census block groups: 20,640 rows, 8 features, median house value in units of $100,000."""
    home = os.path.join(get_data_home(data_home), 'california_housing')
    os.makedirs(home, exist_ok=True)
    cache = os.path.join(home, 'cal_housing.csv')
    if not os.path.exists(cache):
        if not download_if_missing:
            raise OSError('Data not found and download_if_missing is False')
        tgz = os.path.join(home, 'cal_housing.tgz')
        err = None
        for _ in range(max(1, n_retries)):
            try:
                _fetch('https://ndownloader.figshare.com/files/5976036', tgz)
                err = None
                break
            except OSError as e:
                err = e
                import time
                time.sleep(delay)
        if err:
            raise err
        with tarfile.open(tgz, 'r:gz') as t:
            raw = t.extractfile('CaliforniaHousing/cal_housing.data').read().decode('ascii')
        with open(cache, 'w', encoding='ascii') as f:
            f.write(raw)
        os.remove(tgz)
    rows, target = [], []
    with open(cache, encoding='ascii') as f:
        for line in f:
            v = line.strip().split(',')
            if len(v) < 9:
                continue
            lon, lat, age, rooms, beds, pop, hh, inc, val = (float(x) for x in v)
            rows.append([inc, age, rooms / hh, beds / hh, pop, pop / hh, lat, lon])
            target.append(val / 100000.0)
    names = ['MedInc', 'HouseAge', 'AveRooms', 'AveBedrms', 'Population', 'AveOccup', 'Latitude', 'Longitude']
    return _finish(rows, target, names, ['MedHouseVal'], 'California housing (Pace and Barry, 1997): 20,640 block groups.',
                   return_X_y, as_frame, 'MedHouseVal')


_OPENML = 'https://api.openml.org'


def _openml_json(path, home, name):
    fn = os.path.join(home, name)
    if not os.path.exists(fn):
        _fetch(_OPENML + path, fn)
    with open(fn, encoding='utf-8') as f:
        return json.load(f)


def _arff_split(line):
    """One ARFF data line into values: comma separated, ' or \" quoting with backslash escapes, ? for missing."""
    out, cur, q, i, n, quoted = [], [], None, 0, len(line), False
    while i < n:
        c = line[i]
        if q:
            if c == '\\' and i + 1 < n:
                cur.append(line[i + 1]); i += 2; continue
            if c == q:
                q = None
            else:
                cur.append(c)
        elif c in '\'"':
            q, quoted = c, True
        elif c == ',':
            out.append((''.join(cur) if quoted else ''.join(cur).strip(), quoted)); cur, quoted = [], False
        else:
            cur.append(c)
        i += 1
    out.append((''.join(cur) if quoted else ''.join(cur).strip(), quoted))
    return out


def _parse_arff(text):
    attrs, rows, in_data = [], [], False
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith('%'):
            continue
        if not in_data:
            low = line.lower()
            if low.startswith('@attribute'):
                rest = line[len('@attribute'):].strip()
                if rest[0] in '\'"':
                    end = rest.index(rest[0], 1)
                    name, typ = rest[1:end], rest[end + 1:].strip()
                else:
                    name, typ = rest.split(None, 1)
                kind = 'nominal' if typ.startswith('{') else typ.split()[0].lower()
                attrs.append((name, 'numeric' if kind in ('numeric', 'real', 'integer') else kind))
            elif low.startswith('@data'):
                in_data = True
            continue
        if line.startswith('{'):   # sparse row: {index value, ...}
            r = [0.0 if attrs[j][1] == 'numeric' else None for j in range(len(attrs))]
            for tok in line[1:-1].split(','):
                if tok.strip():
                    j, v = tok.strip().split(None, 1)
                    r[int(j)] = _arff_value(v.strip().strip('\'"'), attrs[int(j)][1], False)
            rows.append(r)
            continue
        vals = _arff_split(line)
        rows.append([_arff_value(v, attrs[j][1], qd) for j, (v, qd) in enumerate(vals[:len(attrs)])])
    return attrs, rows


def _arff_value(v, kind, quoted):
    if v == '?' and not quoted:
        return float('nan') if kind == 'numeric' else None
    if kind == 'numeric':
        try:
            return float(v)
        except ValueError:
            return float('nan')
    return v


def fetch_openml(name=None, *, version='active', data_id=None, data_home=None, target_column='default-target', cache=True,
                 return_X_y=False, as_frame='auto', n_retries=3, delay=1.0, parser='auto', **_ignored):
    """Download a dataset from OpenML by name (and version) or data_id. Nominal and string columns come back as str,
    numeric ones as float, missing values as NaN or None. Columns OpenML marks ignore or row-identifier are left out."""
    if data_id is None and name is None:
        raise ValueError('Give name or data_id')
    home = os.path.join(get_data_home(data_home), 'openml')
    os.makedirs(home, exist_ok=True)
    if data_id is None:
        q = f'/api/v1/json/data/list/data_name/{name}/limit/2/' + ('status/active/' if version == 'active' else f'data_version/{version}')
        lst = _openml_json(q, home, f'list_{name}_{version}.json')
        ds = sorted(lst['data']['dataset'], key=lambda d: int(d['did']))
        data_id = int(ds[0]['did'])
    desc = _openml_json(f'/api/v1/json/data/{data_id}', home, f'desc_{data_id}.json')['data_set_description']
    feats = _openml_json(f'/api/v1/json/data/features/{data_id}', home, f'features_{data_id}.json')['data_features']['feature']
    arff = os.path.join(home, f'data_{data_id}.arff')
    if not os.path.exists(arff):
        err = None
        for _ in range(max(1, n_retries)):
            try:
                _fetch(f'{_OPENML}/data/v1/download/{desc["file_id"]}', arff, timeout=300)
                err = None
                break
            except OSError as e:
                err = e
                import time
                time.sleep(delay)
        if err:
            raise err
    with open(arff, 'rb') as f:
        blob = f.read()
    if blob[:2] == b'\x1f\x8b':
        blob = gzip.decompress(blob)
    attrs, rows = _parse_arff(blob.decode('utf-8', errors='replace'))
    skip = {f['name'] for f in feats if str(f.get('is_ignore')).lower() == 'true' or str(f.get('is_row_identifier')).lower() == 'true'}
    if target_column == 'default-target':
        tc = desc.get('default_target_attribute')
        targets = [t for t in (tc.split(',') if tc else []) if t]
    elif target_column is None:
        targets = []
    else:
        targets = [target_column] if isinstance(target_column, str) else list(target_column)
    names = [a[0] for a in attrs]
    kinds = dict(attrs)
    fcols = [n for n in names if n not in skip and n not in targets]
    fidx = [names.index(n) for n in fcols]
    tidx = [names.index(t) for t in targets]
    X = [[r[j] for j in fidx] for r in rows]
    if len(tidx) == 1:
        y = [r[tidx[0]] for r in rows]
    elif tidx:
        y = [[r[j] for j in tidx] for r in rows]
    else:
        y = None
    numeric = all(kinds[n] == 'numeric' for n in fcols)
    if as_frame == 'auto':
        as_frame = not numeric
    if as_frame:
        from vectorphile.data import DataFrame, Series
        data = DataFrame({n: [r[j] for r in X] for j, n in enumerate(fcols)}, columns=fcols)
        allc = [n for n in names if n in set(fcols) | set(targets)]   # file order, as scikit-learn keeps it
        frame = DataFrame({n: [r[names.index(n)] for r in rows] for n in allc}, columns=allc)
        tgt = (Series(y, name=targets[0]) if len(targets) == 1 else
               DataFrame({t: [r[names.index(t)] for r in rows] for t in targets}, columns=targets) if targets else None)
    else:
        if not numeric:
            raise ValueError('This dataset has nominal or string columns; use as_frame=True')
        data, frame, tgt = Matrix(X), None, y
    if return_X_y:
        return data, tgt
    cats = {n: sorted({r[names.index(n)] for r in rows if r[names.index(n)] is not None})
            for n in fcols + targets if kinds[n] == 'nominal'}
    return Bunch(data=data, target=tgt, frame=frame, feature_names=fcols, target_names=targets, categories=cats,
                 DESCR=desc.get('description', ''), details=desc, url=f'https://www.openml.org/d/{data_id}')


# ---------------------------------------------------------------- generators

def _normal(r, n):
    g = r.gauss
    return [g(0.0, 1.0) for _ in range(n)]


def _matmul(A, B):
    """rows of A (n x k lists) times B (k x m lists)"""
    Bt = list(zip(*B))
    return [[sum(a * b for a, b in zip(row, col)) for col in Bt] for row in A]


def _shuffle_rows(r, X, y):
    idx = list(range(len(X)))
    r.shuffle(idx)
    return [X[i] for i in idx], [y[i] for i in idx]


def make_classification(n_samples=100, n_features=20, *, n_informative=2, n_redundant=2, n_repeated=0, n_classes=2,
                        n_clusters_per_class=2, weights=None, flip_y=0.01, class_sep=1.0, hypercube=True, shift=0.0, scale=1.0,
                        shuffle=True, random_state=None, return_X_y=True):
    """Gaussian clusters on the vertices of a hypercube in the informative subspace (Guyon, 2003), plus redundant
    (linear mixes of the informative ones), repeated and noise features, and a fraction flip_y of labels randomised."""
    r = _rng(random_state)
    if n_informative + n_redundant + n_repeated > n_features:
        raise ValueError('Number of informative, redundant and repeated features must sum to less than the number of total features')
    if n_informative < math.log2(n_classes * n_clusters_per_class):
        raise ValueError('n_classes * n_clusters_per_class must be smaller or equal 2**n_informative')
    if weights is not None and len(weights) not in (n_classes, n_classes - 1):
        raise ValueError('Weights specified but incompatible with number of classes.')
    n_useless = n_features - n_informative - n_redundant - n_repeated
    n_clusters = n_classes * n_clusters_per_class
    if weights is None:
        weights = [1.0 / n_classes] * n_classes
    else:
        weights = list(weights)
        if len(weights) == n_classes - 1:
            weights.append(1.0 - sum(weights))
    per = [int(n_samples * weights[k % n_classes] / n_clusters_per_class) for k in range(n_clusters)]
    for i in range(n_samples - sum(per)):
        per[i % n_clusters] += 1
    # distinct hypercube vertices
    seen, verts = set(), []
    space = 2 ** n_informative
    while len(verts) < n_clusters:
        v = r.randrange(space) if n_informative <= 60 else tuple(r.randrange(2) for _ in range(n_informative))
        if v in seen:
            continue
        seen.add(v)
        verts.append([float((v >> b) & 1) for b in range(n_informative)] if isinstance(v, int) else [float(b) for b in v])
    cents = [[(c * 2 * class_sep) - class_sep for c in v] for v in verts]
    if not hypercube:
        for k in range(n_clusters):
            s = r.random()
            cents[k] = [c * s for c in cents[k]]
        col = [r.random() for _ in range(n_informative)]
        cents = [[c * col[j] for j, c in enumerate(row)] for row in cents]
    X, y = [], []
    for k in range(n_clusters):
        A = [[2 * r.random() - 1 for _ in range(n_informative)] for _ in range(n_informative)]
        block = [_normal(r, n_informative) for _ in range(per[k])]
        block = _matmul(block, A) if block else []
        for row in block:
            X.append([v + cents[k][j] for j, v in enumerate(row)])
            y.append(k % n_classes)
    if n_redundant:
        B = [[2 * r.random() - 1 for _ in range(n_redundant)] for _ in range(n_informative)]
        red = _matmul(X, B)
        for row, extra in zip(X, red):
            row.extend(extra)
    if n_repeated:
        n_used = n_informative + n_redundant
        picks = [int((n_used - 1) * r.random() + 0.5) for _ in range(n_repeated)]
        for row in X:
            row.extend(row[j] for j in picks)
    if n_useless:
        for row in X:
            row.extend(_normal(r, n_useless))
    if flip_y >= 0:
        for i in range(n_samples):
            if r.random() < flip_y:
                y[i] = r.randrange(n_classes)
    sh = [(2 * r.random() - 1) * class_sep for _ in range(n_features)] if shift is None else (
        [float(shift)] * n_features if isinstance(shift, (int, float)) else list(shift))
    sc = [1 + 100 * r.random() for _ in range(n_features)] if scale is None else (
        [float(scale)] * n_features if isinstance(scale, (int, float)) else list(scale))
    X = [[(v + sh[j]) * sc[j] for j, v in enumerate(row)] for row in X]
    if shuffle:
        X, y = _shuffle_rows(r, X, y)
        perm = list(range(n_features))
        r.shuffle(perm)
        X = [[row[j] for j in perm] for row in X]
    return Matrix(X), y


def make_regression(n_samples=100, n_features=100, *, n_informative=10, n_targets=1, bias=0.0, effective_rank=None,
                    tail_strength=0.5, noise=0.0, shuffle=True, coef=False, random_state=None):
    """A random linear model: y = X @ w + bias + noise, with only n_informative non-zero weights (uniform on [0, 100))."""
    r = _rng(random_state)
    n_informative = min(n_features, n_informative)
    if effective_rank is None:
        X = [_normal(r, n_features) for _ in range(n_samples)]
    else:
        X = make_low_rank_matrix(n_samples, n_features, effective_rank=effective_rank, tail_strength=tail_strength, random_state=r)
        X = X.tolist()
    w = [[100 * r.random() for _ in range(n_targets)] if j < n_informative else [0.0] * n_targets for j in range(n_features)]
    Y = _matmul(X, w)
    Y = [[v + bias + (r.gauss(0.0, noise) if noise > 0 else 0.0) for v in row] for row in Y]
    if shuffle:
        X, Y = _shuffle_rows(r, X, Y)
        perm = list(range(n_features))
        r.shuffle(perm)
        X = [[row[j] for j in perm] for row in X]
        w = [w[j] for j in perm]
    y = [row[0] for row in Y] if n_targets == 1 else Y
    out = (Matrix(X), y)
    if coef:
        return out + ([row[0] for row in w] if n_targets == 1 else w,)
    return out


def _orthonormal_columns(r, rows, k):
    """k orthonormal columns of a rows x k Gaussian matrix (modified Gram-Schmidt), returned as rows."""
    cols = []
    for _ in range(k):
        v = _normal(r, rows)
        for q in cols:
            d = sum(a * b for a, b in zip(v, q))
            v = [a - d * b for a, b in zip(v, q)]
        nv = math.sqrt(sum(a * a for a in v)) or 1.0
        cols.append([a / nv for a in v])
    return [[cols[j][i] for j in range(k)] for i in range(rows)]


def make_low_rank_matrix(n_samples=100, n_features=100, *, effective_rank=10, tail_strength=0.5, random_state=None):
    """A matrix with a bell-shaped singular spectrum: (1 - tail) exp(-(i/rank)^2) + tail exp(-0.1 i/rank)."""
    r = _rng(random_state)
    n = min(n_samples, n_features)
    U = _orthonormal_columns(r, n_samples, n)
    V = _orthonormal_columns(r, n_features, n)
    s = [(1 - tail_strength) * math.exp(-((i / effective_rank) ** 2)) + tail_strength * math.exp(-0.1 * i / effective_rank) for i in range(n)]
    return Matrix([[sum(U[a][i] * s[i] * V[b][i] for i in range(n)) for b in range(n_features)] for a in range(n_samples)])


def make_blobs(n_samples=100, n_features=2, *, centers=None, cluster_std=1.0, center_box=(-10.0, 10.0), shuffle=True,
               random_state=None, return_centers=False):
    """Isotropic Gaussian blobs. centers is a count (drawn uniformly in center_box) or explicit coordinates;
    n_samples is a total split evenly (remainder to the first blobs) or a per-blob list."""
    r = _rng(random_state)
    if isinstance(n_samples, int):
        if centers is None:
            centers = 3
        if isinstance(centers, int):
            centers = [[r.uniform(*center_box) for _ in range(n_features)] for _ in range(centers)]
        else:
            centers = [list(c) for c in centers]
            n_features = len(centers[0])
        k = len(centers)
        per = [n_samples // k] * k
        for i in range(n_samples % k):
            per[i] += 1
    else:
        per = list(n_samples)
        if centers is None:
            centers = [[r.uniform(*center_box) for _ in range(n_features)] for _ in range(len(per))]
        else:
            centers = [list(c) for c in centers]
            n_features = len(centers[0])
    stds = [float(cluster_std)] * len(centers) if isinstance(cluster_std, (int, float)) else list(cluster_std)
    X, y = [], []
    for k, (c, m) in enumerate(zip(centers, per)):
        for _ in range(m):
            X.append([c[j] + stds[k] * r.gauss(0.0, 1.0) for j in range(n_features)])
            y.append(k)
    if shuffle:
        X, y = _shuffle_rows(r, X, y)
    return (Matrix(X), y, Matrix(centers)) if return_centers else (Matrix(X), y)


def _halves(n_samples):
    if isinstance(n_samples, int):
        return n_samples // 2, n_samples - n_samples // 2
    return int(n_samples[0]), int(n_samples[1])


def _linspace(a, b, n, endpoint=True):
    if n <= 0:
        return []
    if n == 1:
        return [float(a)]
    step = (b - a) / ((n - 1) if endpoint else n)
    return [a + i * step for i in range(n)]


def make_moons(n_samples=100, *, shuffle=True, noise=None, random_state=None):
    """Two interleaving half circles."""
    r = _rng(random_state)
    n_out, n_in = _halves(n_samples)
    X = [[math.cos(t), math.sin(t)] for t in _linspace(0, math.pi, n_out)] + \
        [[1 - math.cos(t), 1 - math.sin(t) - 0.5] for t in _linspace(0, math.pi, n_in)]
    y = [0] * n_out + [1] * n_in
    if shuffle:
        X, y = _shuffle_rows(r, X, y)
    if noise is not None:
        X = [[v + r.gauss(0.0, noise) for v in row] for row in X]
    return Matrix(X), y


def make_circles(n_samples=100, *, shuffle=True, noise=None, random_state=None, factor=0.8):
    """A large circle containing a smaller one (radius factor)."""
    if not 0 <= factor < 1:
        raise ValueError("'factor' has to be between 0 and 1.")
    r = _rng(random_state)
    n_out, n_in = _halves(n_samples)
    X = [[math.cos(t), math.sin(t)] for t in _linspace(0, 2 * math.pi, n_out, endpoint=False)] + \
        [[factor * math.cos(t), factor * math.sin(t)] for t in _linspace(0, 2 * math.pi, n_in, endpoint=False)]
    y = [0] * n_out + [1] * n_in
    if shuffle:
        X, y = _shuffle_rows(r, X, y)
    if noise is not None:
        X = [[v + r.gauss(0.0, noise) for v in row] for row in X]
    return Matrix(X), y


def make_friedman1(n_samples=100, n_features=10, *, noise=0.0, random_state=None):
    """Friedman #1: y = 10 sin(pi x0 x1) + 20 (x2 - 0.5)^2 + 10 x3 + 5 x4 + noise; x uniform on [0, 1], extra features unused."""
    if n_features < 5:
        raise ValueError('n_features must be at least five.')
    r = _rng(random_state)
    X = [[r.random() for _ in range(n_features)] for _ in range(n_samples)]
    y = [10 * math.sin(math.pi * x[0] * x[1]) + 20 * (x[2] - 0.5) ** 2 + 10 * x[3] + 5 * x[4] + noise * r.gauss(0.0, 1.0) for x in X]
    return Matrix(X), y


def make_friedman2(n_samples=100, *, noise=0.0, random_state=None):
    r = _rng(random_state)
    X = [[100 * r.random(), 40 * math.pi + 520 * math.pi * r.random(), r.random(), 1 + 10 * r.random()] for _ in range(n_samples)]
    y = [math.sqrt(x[0] ** 2 + (x[1] * x[2] - 1 / (x[1] * x[3])) ** 2) + noise * r.gauss(0.0, 1.0) for x in X]
    return Matrix(X), y


def make_friedman3(n_samples=100, *, noise=0.0, random_state=None):
    r = _rng(random_state)
    X = [[100 * r.random(), 40 * math.pi + 520 * math.pi * r.random(), r.random(), 1 + 10 * r.random()] for _ in range(n_samples)]
    y = [math.atan((x[1] * x[2] - 1 / (x[1] * x[3])) / x[0]) + noise * r.gauss(0.0, 1.0) for x in X]
    return Matrix(X), y


def make_gaussian_quantiles(*, mean=None, cov=1.0, n_samples=100, n_features=2, n_classes=3, shuffle=True, random_state=None):
    """An isotropic Gaussian cut into n_classes concentric shells holding equal numbers of points."""
    r = _rng(random_state)
    mean = [0.0] * n_features if mean is None else list(mean)
    sd = math.sqrt(cov)
    X = [[mean[j] + sd * r.gauss(0.0, 1.0) for j in range(n_features)] for _ in range(n_samples)]
    order = sorted(range(n_samples), key=lambda i: sum((X[i][j] - mean[j]) ** 2 for j in range(n_features)))
    y = [0] * n_samples
    step = n_samples // n_classes
    for c in range(n_classes):
        for i in order[c * step:(c + 1) * step if c < n_classes - 1 else n_samples]:
            y[i] = c
    Xs, ys = [X[i] for i in order], [y[i] for i in order]
    if shuffle:
        Xs, ys = _shuffle_rows(r, Xs, ys)
    return Matrix(Xs), ys


def make_swiss_roll(n_samples=100, *, noise=0.0, random_state=None, hole=False):
    r = _rng(random_state)
    X, t = [], []
    for _ in range(n_samples):
        if hole:
            while True:
                a, h = 1.5 * math.pi * (1 + 2 * r.random()), 21 * r.random()
                if not (9 * math.pi / 4 < a < 15 * math.pi / 4 and 7 < h < 14):
                    break
        else:
            a, h = 1.5 * math.pi * (1 + 2 * r.random()), 21 * r.random()
        X.append([a * math.cos(a) + noise * r.gauss(0, 1), h + noise * r.gauss(0, 1), a * math.sin(a) + noise * r.gauss(0, 1)])
        t.append(a)
    return Matrix(X), t


def make_s_curve(n_samples=100, *, noise=0.0, random_state=None):
    r = _rng(random_state)
    X, t = [], []
    for _ in range(n_samples):
        a = 3 * math.pi * (r.random() - 0.5)
        X.append([math.sin(a) + noise * r.gauss(0, 1), 2.0 * r.random() + noise * r.gauss(0, 1),
                  math.copysign(1.0, a) * (math.cos(a) - 1) + noise * r.gauss(0, 1)])
        t.append(a)
    return Matrix(X), t


__all__ = ['get_data_home', 'load_iris', 'load_wine', 'load_breast_cancer', 'load_digits', 'load_diabetes',
           'fetch_california_housing', 'fetch_openml', 'make_classification', 'make_regression', 'make_low_rank_matrix',
           'make_blobs', 'make_moons', 'make_circles', 'make_friedman1', 'make_friedman2', 'make_friedman3',
           'make_gaussian_quantiles', 'make_swiss_roll', 'make_s_curve']


from vectorphile.ml.datasets_extra import (make_hastie_10_2, make_multilabel_classification, make_sparse_coded_signal, make_sparse_uncorrelated, make_spd_matrix, make_sparse_spd_matrix,  # noqa: E402,F401
                                          make_biclusters, make_checkerboard, dump_svmlight_file, load_svmlight_file, load_svmlight_files, load_files, clear_data_home, load_linnerud)
