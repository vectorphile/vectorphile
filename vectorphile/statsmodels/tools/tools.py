"""add_constant and the other small helpers of statsmodels.tools.tools"""
import vectorphile.numpy as np


def _is_frame(x): return type(x).__name__ == 'DataFrame' and hasattr(x, 'columns')
def _is_series(x): return type(x).__name__ == 'Series' and hasattr(x, 'index') and hasattr(x, 'to_numpy')


def asfloat(x):
    """Any table, column or array-like as a float64 array"""
    if _is_frame(x) or _is_series(x): x = x.to_numpy()
    a = np.asarray(x)
    if str(a.dtype) == 'object': a = np.asarray([[float(v) for v in row] for row in a.tolist()] if a.ndim == 2 else [float(v) for v in a.tolist()])
    return a if str(a.dtype) == 'float64' else a.astype('float64')


def add_constant(data, prepend=True, has_constant='skip'):
    """The data with a column of ones, first unless prepend is False. A table gets a column named 'const'.

    has_constant: what to do when the data already has a constant column: 'skip' returns it as it is, 'raise' is an error, 'add' adds another."""
    if has_constant not in ('skip', 'raise', 'add'): raise ValueError("has_constant must be 'skip', 'raise' or 'add'")
    if _is_frame(data) or _is_series(data):
        import vectorphile.pandas as pd
        frame = data if _is_frame(data) else pd.DataFrame({data.name if data.name is not None else 0: data})
        values = asfloat(frame)
        if has_constant != 'add' and _has_constant(values):
            if has_constant == 'raise': raise ValueError('The data already contains a constant')
            return frame
        columns = {str(c): frame[c] for c in frame.columns}
        ones = pd.Series([1.0] * len(frame), index=frame.index)
        return pd.DataFrame({'const': ones, **columns} if prepend else {**columns, 'const': ones})
    x = asfloat(data)
    if x.ndim == 1: x = x[:, None]
    elif x.ndim > 2: raise ValueError('Only implemented for 2-dimensional arrays')
    if has_constant != 'add' and _has_constant(x):
        if has_constant == 'raise': raise ValueError('The column(s) %s are constant.' % ', '.join(str(i) for i in np.where(_constant_columns(x))[0].tolist()))
        return x
    ones = np.ones((x.shape[0], 1))
    return np.column_stack([ones, x] if prepend else [x, ones])


def _constant_columns(x): return (np.max(x, axis=0) == np.min(x, axis=0)) & np.all(x != 0.0, axis=0) if x.shape[0] else np.zeros(x.shape[1], dtype='bool')
def _has_constant(x): return bool(np.any(_constant_columns(x)))


def pinv_extended(x, rcond=1e-15):
    """(the pseudo-inverse, the singular values of x)"""
    x = np.asarray(x); u, s, vt = np.linalg.svd(x, full_matrices=False); s_orig = s.copy()
    cutoff = rcond * float(np.max(s)) if s.size else 0.0
    inv = np.where(s > cutoff, 1.0 / np.where(s > cutoff, s, 1.0), 0.0)
    return vt.T @ (inv[:, None] * u.T), s_orig


def isestimable(c, d):
    """Whether the contrast c can be estimated with the design d"""
    c, d = np.atleast_2d(asfloat(c)), asfloat(d)
    if c.shape[1] != d.shape[1]: raise ValueError('Contrast should have %d columns' % d.shape[1])
    return int(np.linalg.matrix_rank(np.vstack([c, d]))) == int(np.linalg.matrix_rank(d))


def rank(X, cond=1.0e-12):
    s = np.linalg.svd(asfloat(X), compute_uv=False)
    return int(np.sum(s > cond * float(np.max(s))))


def fullrank(x, r=None):
    """The columns of x that carry its rank, as an orthonormal-scaled basis"""
    x = asfloat(x); u, s, vt = np.linalg.svd(x, full_matrices=False); r = r if r is not None else int(np.linalg.matrix_rank(x))
    order = np.argsort(-s)[:r]
    return u[:, order] * s[order]


def unsqueeze(data, axis, oldshape):
    newshape = list(oldshape); newshape[axis] = 1
    return np.asarray(data).reshape(newshape)


def nan_dot(A, B):
    """A @ B where a NaN times zero counts as zero"""
    A, B = asfloat(A), asfloat(B)
    should_be_nan = (np.isnan(A).astype('float64') @ (B != 0).astype('float64') + (A != 0).astype('float64') @ np.isnan(B).astype('float64')) > 0
    C = np.nan_to_num(A) @ np.nan_to_num(B)
    return np.where(should_be_nan, np.nan, C)


def maybe_unwrap_results(results): return getattr(results, '_results', results)


class Bunch(dict):
    def __init__(self, *args, **kwargs): super().__init__(*args, **kwargs); self.__dict__ = self
