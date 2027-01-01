"""Helpers for writing estimators: input checks, weights, batches, resampling and a few exact numeric routines."""
import functools
import inspect
import math
import numbers

from vectorphile.ml._arr import NotFittedError, labels as _labels, np, rng as check_random_state, rows as _rows, warnings
from vectorphile.ml._base import _available_if as available_if
from vectorphile.ml.model_selection import _approximate_mode, _num_samples, sample_without_replacement


class Bunch(dict):
    """A dict whose keys are attributes too"""
    def __getattr__(self, k):
        try: return self[k]
        except KeyError: raise AttributeError(k) from None
    def __setattr__(self, k, v): self[k] = v
    def __dir__(self): return list(self)


# ------------------------------------------------------------------ checks
def assert_all_finite(X, *, allow_nan=False, estimator_name=None, input_name=''):
    X = np.asarray(X)
    if X.dtype.kind != 'f': return
    for what, bad in (('NaN', not allow_nan and bool(np.isnan(X).any())), ('infinity or a value too large for dtype(\'%s\')' % X.dtype, bool(np.isinf(X).any()))):
        if bad: raise ValueError(f'Input {input_name + " " if input_name else ""}contains {what}.')


def check_array(array, accept_sparse=False, *, dtype='numeric', order=None, copy=False, ensure_all_finite=True, ensure_2d=True, allow_nd=False, ensure_min_samples=1, ensure_min_features=1, estimator=None, input_name=''):
    """The input as an array, or a ValueError that says what is wrong with it"""
    if hasattr(array, 'tocsr'):
        if not accept_sparse: raise TypeError("Sparse data was passed, but dense data is required. Use '.toarray()' to convert to a dense numpy array.")
        return array
    a = array.to_numpy() if hasattr(array, 'to_numpy') else array; a = np.array(a) if copy or not hasattr(a, 'dtype') else np.asarray(a)
    if dtype == 'numeric': a = a.astype('float64') if a.dtype.kind in 'OUS' else a
    elif dtype is not None:
        want = [np.dtype(d) for d in (dtype if isinstance(dtype, (list, tuple)) else [dtype])]; a = a if a.dtype in want else a.astype(want[0])
    if ensure_2d and a.ndim < 2: raise ValueError(f'Expected 2D array, got {"scalar" if a.ndim == 0 else "1D"} array instead:\narray={a}.\nReshape your data either using array.reshape(-1, 1) if your data has a single feature or array.reshape(1, -1) if it contains a single sample.')
    if not allow_nd and a.ndim >= 3: raise ValueError(f'Found array with dim {a.ndim}, while dim <= 2 is required.')
    if ensure_all_finite: assert_all_finite(a, allow_nan=ensure_all_finite == 'allow-nan', input_name=input_name)
    if ensure_min_samples > 0 and a.ndim and a.shape[0] < ensure_min_samples: raise ValueError(f'Found array with {a.shape[0]} sample(s) (shape={tuple(a.shape)}) while a minimum of {ensure_min_samples} is required.')
    if ensure_min_features > 0 and a.ndim == 2 and a.shape[1] < ensure_min_features: raise ValueError(f'Found array with {a.shape[1]} feature(s) (shape={tuple(a.shape)}) while a minimum of {ensure_min_features} is required.')
    return a


def check_consistent_length(*arrays):
    n = [_num_samples(a) for a in arrays if a is not None]
    if len(set(n)) > 1: raise ValueError(f'Found input variables with inconsistent numbers of samples: {n}')


def column_or_1d(y, *, dtype=None, input_name='y', warn=False):
    y = np.asarray(y.to_numpy() if hasattr(y, 'to_numpy') else y); y = y if dtype is None else y.astype(dtype)
    if y.ndim == 1: return y
    if y.ndim == 2 and y.shape[1] == 1:
        if warn: from vectorphile.ml.exceptions import DataConversionWarning; warnings.warn('A column-vector y was passed when a 1d array was expected. Please change the shape of y to (n_samples, ), for example using ravel().', DataConversionWarning, stacklevel=2)
        return y.reshape(-1)
    raise ValueError(f'y should be a 1d array, got an array of shape {tuple(y.shape)} instead.')


def check_X_y(X, y, accept_sparse=False, *, dtype='numeric', copy=False, ensure_all_finite=True, ensure_2d=True, allow_nd=False, multi_output=False, ensure_min_samples=1, ensure_min_features=1, y_numeric=False, estimator=None):
    if y is None: raise ValueError('estimator requires y to be passed, but the target y is None')
    X = check_array(X, accept_sparse, dtype=dtype, copy=copy, ensure_all_finite=ensure_all_finite, ensure_2d=ensure_2d, allow_nd=allow_nd, ensure_min_samples=ensure_min_samples, ensure_min_features=ensure_min_features, input_name='X')
    y = check_array(y, dtype=None, ensure_2d=False, input_name='y') if multi_output else column_or_1d(y, warn=True); assert_all_finite(y, input_name='y'); check_consistent_length(X, y)
    return X, y.astype('float64') if y_numeric and y.dtype.kind in 'OUS' else y


def as_float_array(X, *, copy=True, ensure_all_finite=True):
    X = np.asarray(X); assert_all_finite(X, allow_nan=ensure_all_finite == 'allow-nan') if ensure_all_finite else None
    return (np.array(X) if copy else X) if X.dtype.kind == 'f' else X.astype('float32' if X.dtype.kind in 'iub' and X.dtype.itemsize <= 4 else 'float64')


def check_scalar(x, name, target_type, *, min_val=None, max_val=None, include_boundaries='both'):
    types = target_type if isinstance(target_type, tuple) else (target_type,)
    if not isinstance(x, types): raise TypeError(f'{name} must be an instance of {types[0].__name__ if len(types) == 1 else "{" + ", ".join(t.__name__ for t in types) + "}"}, not {type(x).__name__}.')
    if include_boundaries not in ('left', 'right', 'both', 'neither'): raise ValueError(f"Unknown value for `include_boundaries`: {include_boundaries!r}. Possible values are: ('left', 'right', 'both', 'neither').")
    low, high = include_boundaries in ('left', 'both'), include_boundaries in ('right', 'both')
    if min_val is not None and not (x >= min_val if low else x > min_val): raise ValueError(f'{name} == {x}, must be {">=" if low else ">"} {min_val}.')
    if max_val is not None and not (x <= max_val if high else x < max_val): raise ValueError(f'{name} == {x}, must be {"<=" if high else "<"} {max_val}.')
    return x


def check_symmetric(array, *, tol=1e-10, raise_warning=True, raise_exception=False):
    a = np.asarray(array)
    if a.ndim != 2 or a.shape[0] != a.shape[1]: raise ValueError(f'array must be 2-dimensional and square. shape = {tuple(a.shape)}')
    if bool((np.abs(a - a.T) <= tol).all()): return a
    if raise_exception: raise ValueError('Array must be symmetric')
    if raise_warning: warnings.warn('Array is not symmetric, and will be converted to symmetric by average with its transpose.', stacklevel=2)
    return 0.5 * (a + a.T)


def check_is_fitted(estimator, attributes=None, *, msg=None, all_or_any=all):
    """Raises NotFittedError unless the estimator has what fit() leaves: names that end in an underscore"""
    if isinstance(estimator, type): raise TypeError(f'{estimator} is a class, not an instance.')
    if not hasattr(estimator, 'fit'): raise TypeError(f'{estimator} is not an estimator instance.')
    if attributes is not None: ok = all_or_any([hasattr(estimator, a) for a in ([attributes] if isinstance(attributes, str) else attributes)])
    elif hasattr(estimator, '__sklearn_is_fitted__'): ok = estimator.__sklearn_is_fitted__()
    else: ok = any(k.endswith('_') and not k.startswith('__') for k in vars(estimator))
    if not ok: raise NotFittedError((msg or "This %(name)s instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.") % {'name': type(estimator).__name__})


def has_fit_parameter(estimator, parameter): return parameter in inspect.signature(estimator.fit).parameters
def indexable(*iterables): out = [v.tocsr() if hasattr(v, 'tocsr') else v if v is None or hasattr(v, '__getitem__') or hasattr(v, 'iloc') else np.asarray(v) for v in iterables]; check_consistent_length(*out); return out


# ------------------------------------------------------------------ targets
def type_of_target(y, input_name='', raise_unknown=False):
    """'binary', 'multiclass', 'continuous', 'multilabel-indicator', 'multiclass-multioutput', 'continuous-multioutput' or 'unknown'"""
    if isinstance(y, str) or not hasattr(y, '__len__'): raise ValueError(f'Expected array-like (array or non-string sequence), got {y!r}')
    y = np.asarray(y.to_numpy() if hasattr(y, 'to_numpy') else y)
    if y.ndim not in (1, 2) or (y.ndim == 2 and y.shape[1] == 0) or y.dtype.kind == 'O' and not all(isinstance(v, str) for v in y.reshape(-1).tolist()):
        if raise_unknown: raise ValueError(f'Unknown label type for {input_name or "data"}: {y!r}')
        return 'unknown'
    multi = y.ndim == 2 and y.shape[1] > 1; flat = y.reshape(-1).tolist(); names = set(flat)
    if multi and (y.dtype.kind in 'biu' or y.dtype.kind == 'f' and all(v == int(v) for v in names if math.isfinite(v))) and len(names) <= 2: return 'multilabel-indicator'
    end = '-multioutput' if multi else ''
    if y.dtype.kind == 'f' and any(not math.isfinite(v) or v != int(v) for v in names): assert_all_finite(y, input_name=input_name); return 'continuous' + end
    return 'multiclass' + end if len(names) > 2 or multi else 'binary'


def is_multilabel(y): return hasattr(y, '__len__') and not isinstance(y, str) and type_of_target(y) == 'multilabel-indicator'


def unique_labels(*ys):
    if not ys: raise ValueError('No argument has been passed.')
    kinds = {type_of_target(y) for y in ys}; kinds = {'multiclass'} if kinds == {'binary', 'multiclass'} else kinds
    if len(kinds) > 1: raise ValueError(f'Mix type of y not allowed, got types {kinds}')
    if kinds == {'multilabel-indicator'}:
        w = {np.asarray(y).shape[1] for y in ys}
        if len(w) > 1: raise ValueError('Multi-label binary indicator input with different numbers of labels')
        return np.arange(w.pop())
    if kinds - {'binary', 'multiclass'}: raise ValueError(f'Unknown label type: {ys!r}')
    names = {v for y in ys for v in _labels(y)}
    if len({isinstance(v, str) for v in names}) > 1: raise ValueError('Mix of label input types (string and number)')
    return np.asarray(sorted(names))


def compute_class_weight(class_weight, *, classes, y, sample_weight=None):
    """One weight per class; 'balanced' gives rows / (classes * rows of the class)"""
    c, y = _labels(classes), _labels(y)
    if set(y) - set(c): raise ValueError('classes should include all valid labels that can be in y')
    if class_weight is None or (isinstance(class_weight, dict) and not class_weight): return np.ones(len(c))
    if isinstance(class_weight, str):
        if class_weight != 'balanced': raise ValueError(f"The 'class_weight' parameter of compute_class_weight must be 'balanced', a dict or None. Got {class_weight!r} instead.")
        if set(c) - set(y): raise ValueError('classes should have valid labels that are in y')
        w = [1.0] * len(y) if sample_weight is None else [float(v) for v in sample_weight]; t = dict.fromkeys(c, 0.0)
        for v, u in zip(y, w): t[v] += u
        return np.asarray([sum(w) / (len(c) * t[v]) for v in c])
    lost = [v for v in c if v not in class_weight]
    if lost and len(c) - len(lost) != len(class_weight): raise ValueError(f'The classes, {lost}, are not in class_weight')
    return np.asarray([float(class_weight.get(v, 1.0)) for v in c])


def compute_sample_weight(class_weight, y, *, indices=None):
    Y = _labels(y); cols = [list(c) for c in zip(*Y)] if isinstance(Y[0], (list, tuple)) else [Y]; out = np.ones(len(Y))
    if class_weight is None: return out
    if len(cols) > 1 and not isinstance(class_weight, str) and (not isinstance(class_weight, (list, tuple)) or len(class_weight) != len(cols)): raise ValueError('For multi-output, number of elements in class_weight should match number of outputs.')
    if indices is not None and class_weight != 'balanced': raise ValueError(f"The only valid class_weight for subsampling is 'balanced'. Given {class_weight}.")
    for k, c in enumerate(cols):
        names = sorted(set(c)); part = c if indices is None else [c[int(i)] for i in indices]; seen = sorted(set(part)); w = dict.fromkeys(names, 0.0)
        cw = class_weight if isinstance(class_weight, str) or len(cols) == 1 else class_weight[k]; w.update(zip(seen, compute_class_weight(cw, classes=seen if indices is not None else names, y=part).tolist())); out = out * np.asarray([w[v] for v in c])
    return out


# ------------------------------------------------------------------ batches and resampling
def gen_batches(n, batch_size, *, min_batch_size=0):
    """Slices of batch_size that cover range(n); a last one shorter than min_batch_size joins the one before"""
    a = 0
    for _ in range(int(n // batch_size)):
        b = a + batch_size
        if b + min_batch_size > n: continue
        yield slice(a, b); a = b
    if a < n: yield slice(a, n)


def gen_even_slices(n, n_packs, *, n_samples=None):
    if n_packs < 1: raise ValueError(f'gen_even_slices got n_packs={n_packs}, must be >=1')
    a = 0
    for i in range(n_packs):
        k = n // n_packs + (i < n % n_packs)
        if k: b = a + k; yield slice(a, b if n_samples is None else min(n_samples, b), None); a = b


def resample(*arrays, replace=True, n_samples=None, random_state=None, stratify=None, sample_weight=None):
    """The same random rows of every array: with replacement, or without"""
    if not arrays: return None
    check_consistent_length(*arrays); r = check_random_state(random_state); n = _num_samples(arrays[0]); m = n if n_samples is None else n_samples
    if m > n and not replace: raise ValueError(f'Cannot sample {m} out of arrays with dim {n} when replace is False')
    if stratify is not None:
        y = _labels(stratify); y = [' '.join(map(str, v)) if isinstance(v, (list, tuple)) else v for v in y]; names = sorted(set(y)); at = [[i for i, v in enumerate(y) if v == c] for c in names]; idx = []
        for k, q in zip(_approximate_mode([len(a) for a in at], m, r), at): idx += r.choice(np.asarray(q), k, replace=replace).tolist()
        idx = r.permutation(np.asarray(idx)).tolist()
    elif sample_weight is not None: w = np.asarray(sample_weight, dtype='float64'); idx = r.choice(n, size=m, p=w / float(w.sum()), replace=replace).tolist()
    elif replace: idx = r.randint(0, n, size=m).tolist()
    else: idx = np.arange(n); r.shuffle(idx); idx = idx[:m].tolist()
    out = [_rows(a, idx) for a in arrays]; return out[0] if len(out) == 1 else out


def shuffle(*arrays, random_state=None, n_samples=None): return resample(*arrays, replace=False, n_samples=n_samples, random_state=random_state)


def deprecated(extra=''):
    """A decorator that warns when the function is called or the class is created"""
    def wrap(o):
        kind = 'Class' if isinstance(o, type) else 'Function'; msg = f'{kind} {o.__name__} is deprecated' + (f'; {extra}' if extra else '')
        if isinstance(o, type):
            new = o.__new__
            def __new__(cls, *a, **k): warnings.warn(msg, FutureWarning, stacklevel=2); return object.__new__(cls) if new is object.__new__ else new(cls, *a, **k)
            o.__new__ = __new__; return o
        @functools.wraps(o)
        def f(*a, **k): warnings.warn(msg, FutureWarning, stacklevel=2); return o(*a, **k)
        return f
    return wrap


# ------------------------------------------------------------------ numbers
def safe_sqr(X, *, copy=True): return X.power(2) if hasattr(X, 'tocsr') else np.asarray(X) ** 2
def safe_sparse_dot(a, b, *, dense_output=False): r = a @ b; return r.toarray() if dense_output and hasattr(r, 'toarray') else r
def density(w): return 0 if w is None else (w.nnz / (w.shape[0] * w.shape[1]) if hasattr(w, 'nnz') else float((np.asarray(w) != 0).sum()) / np.asarray(w).size)
def fast_logdet(A): s, v = np.linalg.slogdet(np.asarray(A)); return float(v) if s > 0 else -math.inf
def min_pos(X): v = [x for x in np.asarray(X).reshape(-1).tolist() if x > 0]; return min(v) if v else float(np.finfo('float64').max)


def weighted_mode(a, w, *, axis=0):
    """(the value with the most weight, that weight) along an axis; of equals the smallest"""
    a = np.asarray(a); w = np.asarray(w, dtype='float64')
    if axis is None: a, w, axis = a.reshape(-1), w.reshape(-1) if w.ndim else np.full(a.size, float(w)), 0
    w = w if w.shape == a.shape else np.full(a.shape, float(w)); A, W = np.moveaxis(a, axis, 0), np.moveaxis(w, axis, 0); shape = A.shape[1:]; A, W = A.reshape(A.shape[0], -1).T.tolist(), W.reshape(W.shape[0], -1).T.tolist(); M, S = [], []
    for x, u in zip(A, W):
        t = {}
        for v, k in zip(x, u): t[v] = t.get(v, 0.0) + k
        best = min(t, key=lambda v: (-t[v], v)); M.append(best); S.append(t[best])
    f = lambda v: np.expand_dims(np.asarray(v, dtype='float64').reshape(shape), axis) if shape else np.asarray(v, dtype='float64'); return f(M), f(S)


def murmurhash3_32(key, seed=0, positive=False):
    """The 32-bit MurmurHash3 of text, bytes or a 32-bit whole number (or an array of these numbers)"""
    if hasattr(key, 'tolist') and getattr(key, 'ndim', 0): return np.asarray([murmurhash3_32(int(v), seed, positive) for v in key.reshape(-1).tolist()]).reshape(key.shape)
    b = key.encode() if isinstance(key, str) else key if isinstance(key, (bytes, bytearray)) else int(key).to_bytes(4, 'little', signed=True); M = 0xffffffff; h = seed & M; rot = lambda v, k: ((v << k) | (v >> (32 - k))) & M; mix = lambda k: rot(k * 0xcc9e2d51 & M, 15) * 0x1b873593 & M; n = len(b) // 4 * 4
    for i in range(0, n, 4): h = (rot(h ^ mix(int.from_bytes(b[i:i + 4], 'little')), 13) * 5 + 0xe6546b64) & M
    if b[n:]: h ^= mix(int.from_bytes(b[n:], 'little'))
    h ^= len(b); h = (h ^ h >> 16) * 0x85ebca6b & M; h = (h ^ h >> 13) * 0xc2b2ae35 & M; h ^= h >> 16; return h if positive or h < 2 ** 31 else h - 2 ** 32


def single_source_shortest_path_length(graph, source, *, cutoff=None):
    """{node: number of steps from source}"""
    g = graph.tocsr() if hasattr(graph, 'tocsr') else None; near = (lambda v: g.indices[int(g.indptr[v]):int(g.indptr[v + 1])].tolist()) if g is not None else (lambda v, G=np.asarray(graph): np.where(G[v] != 0)[0].tolist()); seen, level, front = {}, 0, [source]
    while front:
        nxt = []
        for v in front:
            if v not in seen: seen[v] = level; nxt += near(v)
        if cutoff is not None and cutoff <= level: break
        level += 1; front = nxt
    return seen


__all__ = ['Bunch', 'as_float_array', 'assert_all_finite', 'available_if', 'check_X_y', 'check_array', 'check_consistent_length', 'check_is_fitted', 'check_random_state', 'check_scalar', 'check_symmetric', 'column_or_1d',
           'compute_class_weight', 'compute_sample_weight', 'density', 'deprecated', 'fast_logdet', 'gen_batches', 'gen_even_slices', 'has_fit_parameter', 'indexable', 'is_multilabel', 'min_pos', 'murmurhash3_32', 'resample',
           'safe_sparse_dot', 'safe_sqr', 'sample_without_replacement', 'shuffle', 'single_source_shortest_path_length', 'type_of_target', 'unique_labels', 'weighted_mode']
