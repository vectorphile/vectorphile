"""Masked arrays, with the names and rules of numpy.ma: a value under the mask takes part in nothing, and an operation masks what it cannot compute.

Arrays with named fields do not exist in vectorphile, so the few functions that are only about them raise NotImplementedError."""
from __future__ import annotations

import builtins as _b

import vectorphile.numpy as np

NDArray = np.ndarray
MaskType = bool_ = np.bool_


class MAError(Exception): pass
class MaskError(MAError): pass


class _Nomask:
    """No mask at all: false in every sense, but not the same as mask=False, which makes an array of False"""
    shape, ndim, size, dtype = (), 0, 1, np.dtype('bool')
    def __bool__(self): return False
    def __repr__(self): return 'False'
    def __eq__(self, o): return bool(o) is False if isinstance(o, (bool, int, _Nomask)) else o == False  # noqa: E712
    def __hash__(self): return hash(False)
    def __invert__(self): return True
    def __or__(self, o): return o
    __ror__ = __or__
    def __and__(self, o): return self
    __rand__ = __and__
    def any(self, *a, **k): return False
    all = any
    def sum(self, *a, **k): return 0
    def tolist(self): return False
    item = tolist
    def copy(self): return self
    def __reduce__(self): return 'nomask'
nomask = _Nomask()


# ---------------------------------------------------------------- fill values
_FILL = {'b': True, 'c': 1e20 + 0j, 'f': 1e20, 'i': 999999, 'u': 999999, 'O': '?', 'S': 'N/A', 'U': 'N/A'}
def _kind(x): return x.dtype.kind if hasattr(x, 'dtype') else np.dtype(x).kind if isinstance(x, (str, type)) else np.asarray(x).dtype.kind
def default_fill_value(obj): return _FILL.get(_kind(obj), 999999)
def _edge(obj, low):
    d = obj.dtype if hasattr(obj, 'dtype') else np.dtype(obj) if isinstance(obj, (str, type)) else np.asarray(obj).dtype
    if d.kind == 'b': return not low
    if d.kind in 'iu': i = np.iinfo(d); return int(i.min if low else i.max)
    if d.kind == 'f': return -np.inf if low else np.inf
    if d.kind == 'c': return complex(-np.inf, -np.inf) if low else complex(np.inf, np.inf)
    raise TypeError(f'Unsuitable type {d} for calculating {"max" if low else "min"}imum.')
def minimum_fill_value(obj): return _edge(obj, False)
def maximum_fill_value(obj): return _edge(obj, True)
def _fit_fill(v, dtype, strict=False):
    if v is None: return None
    try:
        v = v.item() if hasattr(v, 'item') else v; k = dtype.kind
        if k == 'b': return bool(v)
        if k in 'iu':
            w = int(v); i = np.iinfo(dtype)
            if not i.min <= w <= i.max: raise OverflowError
            return w
        if k == 'f': return float(v)
        return complex(v) if k == 'c' else v
    except (TypeError, ValueError, OverflowError):
        if strict: raise TypeError(f'Cannot convert fill_value {v} to dtype {dtype}') from None
        return None
def common_fill_value(a, b): x, y = getattr(a, 'fill_value', None), getattr(b, 'fill_value', None); return x if x == y else None
def set_fill_value(a, fill_value):
    if isinstance(a, MaskedArray): a.set_fill_value(fill_value)


# ---------------------------------------------------------------- masks
def getdata(a, subok=True): return a._data if isinstance(a, MaskedArray) else np.asarray(a)
def getmask(a): return a.mask if isinstance(a, MaskedArray) else nomask
def getmaskarray(arr):
    m = getmask(arr); return np.zeros(np.shape(getdata(arr)), dtype='bool') if m is nomask else m
def is_mask(m): return m is nomask or isinstance(m, NDArray) and m.dtype.kind == 'b'
def make_mask_descr(ndtype): return np.dtype('bool')
def make_mask_none(newshape, dtype=None): return np.zeros(newshape, dtype='bool')
def _shrunk(m): return nomask if m is not nomask and not bool(m.any()) else m
def make_mask(m, copy=False, shrink=True, dtype=None):
    if m is nomask: return nomask
    m = filled(m, True) if isinstance(m, MaskedArray) else np.asarray(m); m = m.astype('bool') if copy or m.dtype.kind != 'b' else m; return _shrunk(m) if shrink else m
def mask_or(m1, m2, copy=False, shrink=True):
    none = lambda m: m is nomask or m is False
    if none(m1): return make_mask(m2, copy=copy, shrink=shrink) if not none(m2) else nomask
    if none(m2): return make_mask(m1, copy=copy, shrink=shrink)
    return make_mask(np.logical_or(np.asarray(m1), np.asarray(m2)), copy=copy, shrink=shrink)
def flatten_mask(mask): return np.asarray(mask).reshape(-1).astype('bool')
def _join(a, b):
    """Either mask, broadcast together; nomask only when both are"""
    return b if a is nomask else a if b is nomask else np.logical_or(a, b)


# ---------------------------------------------------------------- printing, by NumPy's layout
class _MaskedPrintOption:
    def __init__(self, display): self._display, self._enabled = display, True
    def display(self): return self._display
    def set_display(self, s): self._display = s
    def enabled(self): return self._enabled
    def enable(self, shrink=1): self._enabled = shrink
    def __str__(self): return str(self._display)
    __repr__ = __str__
masked_print_option = _MaskedPrintOption('--')


def _text(data, mask, sep, prefix='', suffix=''):
    """The masked entries as --, the others as they are"""
    from vectorphile.numpy import _extra, _print
    show = masked_print_option.display()
    def item(i): x = v[i]; return show if m[i] else str(x.item() if hasattr(x, 'item') else x)
    if not data.ndim: return show if bool(mask) else str(data.item())
    v, m = data.reshape(-1), mask.reshape(-1); return _print.layout(tuple(data.shape), item, sep, _extra._PRINT, prefix, suffix, data.size > _extra._PRINT['threshold']) if data.size else '[]'


# ---------------------------------------------------------------- operations on elements
def _quiet(f, *a, **k):
    with np.errstate(all='ignore'): return f(*a, **k)
def _source(*a):
    for x in a:
        if isinstance(x, MaskedArray): return x
    return None
def _give(r, m, *src):
    """The result: a plain number, the constant masked, or a masked array"""
    if not getattr(r, 'ndim', 0):
        if m is not nomask and bool(m): return masked
        return r.item() if hasattr(r, 'item') else r
    if m is not nomask and tuple(np.shape(m)) != tuple(r.shape): m = np.broadcast_to(np.asarray(m), r.shape) + False
    s = _source(*src); return _made(r, m, None if s is None else s._fill, False if s is None else s._hard)
def _made(d, m, fill=None, hard=False):
    n = MaskedArray.__new__(MaskedArray); n._data, n._mask, n._hard, n._shared = d, m, hard, False; n._fill = _fit_fill(fill, d.dtype); return n
def _keep(r, d, m):
    """Under the mask stays what the first operand had there"""
    if m is nomask or not getattr(r, 'ndim', 0) or r.dtype.kind not in 'fiuc': return r
    if r.dtype != d.dtype: d = d.astype(r.dtype) if not (d.dtype.kind == 'c' and r.dtype.kind != 'c') else d.real.astype(r.dtype)
    return np.where(m, d, r).astype(r.dtype)


class _Masked1:
    """A function of one array; where outside says so, or the answer is not finite, the result is masked"""
    def __init__(self, name, outside=None, fill=0): self.__name__, self._out, self.fill = name, outside, fill; self.__doc__ = getattr(np, name).__doc__
    def __call__(self, a, *args, **k):
        d, m = getdata(a), getmask(a); r = _quiet(getattr(np, self.__name__), d, *args, **k)
        if self._out: m = _join(np.logical_or(np.logical_not(np.isfinite(r)), _quiet(self._out, d)), m)
        return _give(_keep(np.asarray(r), d, m) if np.ndim(r) else r, m, a)
    def __repr__(self): return f'Masked version of {self.__name__}'


class _Masked2:
    """A function of two arrays"""
    def __init__(self, name, outside=None, fill=0): self.__name__, self._out, self.fill = name, outside, fill; self.__doc__ = getattr(np, name).__doc__
    def __call__(self, a, b, *args, **k):
        x, y = getdata(a), getdata(b); r = _quiet(getattr(np, self.__name__), x, y, *args, **k); m = _join(getmask(a), getmask(b))
        if self._out: m = _join(np.logical_or(np.logical_not(np.isfinite(r)), _quiet(self._out, x, y)), m)
        return _give(_keep(np.asarray(r), x, m) if np.ndim(r) else r, m, a, b)
    def reduce(self, target, axis=0, dtype=None):
        t = filled(target, self.fill); r = getattr(np, self.__name__).reduce(t, axis=axis, dtype=dtype); m = getmask(target); return _give(r, m if m is nomask else m.all(axis=axis), target)
    def outer(self, a, b):
        x, y = getdata(a), getdata(b); r = getattr(np, self.__name__).outer(x, y); m = nomask if getmask(a) is getmask(b) is nomask else np.logical_or.outer(getmaskarray(a), getmaskarray(b)); return _give(r, m, a, b)
    def accumulate(self, target, axis=0): return _give(getattr(np, self.__name__).accumulate(filled(target, self.fill), axis=axis), nomask, target)
    def __repr__(self): return f'Masked version of {self.__name__}'


def _beyond(x, v): return np.logical_or(x < -v, x > v)
def _tiny(a, b): return np.logical_not(np.abs(a) * 2.2250738585072014e-308 < np.abs(b))
for _n in 'exp conjugate sin cos arctan arcsinh sinh cosh tanh abs absolute angle fabs negative floor ceil logical_not'.split(): globals()[_n] = _Masked1(_n)
for _n, _f in {'sqrt': lambda x: x < 0, 'log': lambda x: x <= 0, 'log2': lambda x: x <= 0, 'log10': lambda x: x <= 0, 'tan': lambda x: np.abs(np.cos(x)) < 1e-35, 'arcsin': lambda x: _beyond(x, 1.0), 'arccos': lambda x: _beyond(x, 1.0), 'arccosh': lambda x: x < 1, 'arctanh': lambda x: _beyond(x, 1 - 1e-15)}.items(): globals()[_n] = _Masked1(_n, _f)
for _n, _v in dict(add=0, subtract=0, multiply=1, arctan2=0, equal=0, not_equal=0, less_equal=0, greater_equal=0, less=0, greater=0, logical_and=1, logical_or=0, logical_xor=0, bitwise_and=0, bitwise_or=0, bitwise_xor=0, hypot=0).items(): globals()[_n] = _Masked2(_n, fill=_v)
for _n in 'divide true_divide floor_divide remainder fmod mod'.split(): globals()[_n] = _Masked2(_n, _tiny, 1)
alltrue, sometrue = logical_and.reduce, logical_or.reduce  # noqa: F821
del _n, _f, _v


class _Extreme:
    """minimum and maximum: of two arrays, or of everything in one"""
    def __init__(self, name): self.__name__ = name; self._low = name == 'maximum'; self._f = _Masked2(name)
    def __call__(self, a, b=None): return self.reduce(a) if b is None else self._f(a, b)
    def reduce(self, target, axis=None): target = asarray(target); return (target.max if self._low else target.min)(axis=axis)
    def outer(self, a, b): return self._f.outer(a, b)
maximum, minimum = _Extreme('maximum'), _Extreme('minimum')


def power(a, b, third=None):
    if third is not None: raise MaskError('3-argument power not supported.')
    x, y = getdata(a), getdata(b); m = _join(getmask(a), getmask(b)); r = _quiet(np.power, x, y); bad = np.logical_not(np.isfinite(r))
    if np.ndim(r):
        r = _keep(r, x, m)
        if m is not nomask: bad = np.logical_and(bad, np.logical_not(m))
        if bool(bad.any()): m = _join(bad, m); r = np.where(bad, _FILL[r.dtype.kind], r).astype(r.dtype)
    elif bool(bad): return masked
    return _give(r, m, a, b)


# ---------------------------------------------------------------- the array
def _hides(x): return x is masked or isinstance(x, MaskedArray) or isinstance(x, (list, tuple)) and _b.any(_hides(v) for v in x)
def _apart(x):
    """Nested lists with masked entries: (numbers, mask)"""
    if x is masked: return 0.0, True
    if isinstance(x, MaskedArray): return x._data.tolist(), getmaskarray(x).tolist()
    if isinstance(x, (list, tuple)): p = [_apart(v) for v in x]; return [a for a, _ in p], [b for _, b in p]
    v = x.tolist() if hasattr(x, 'tolist') else x; return v, np.zeros(np.shape(v), dtype='bool').tolist() if isinstance(v, list) else False


class MaskedArray:
    """An array with a mask: where the mask is True, the value is left out of every calculation"""
    __array_priority__ = 1100
    __array_ufunc__ = None
    __hash__ = None
    _baseclass = NDArray

    def __init__(self, data=None, mask=nomask, dtype=None, copy=False, subok=True, ndmin=0, fill_value=None, keep_mask=True, hard_mask=None, shrink=True, order=None):
        old = nomask; src = data if isinstance(data, MaskedArray) else None
        if data is masked: d, old = np.asarray(0.0), np.asarray(True)
        elif src is not None: d, old = src._data, src._mask
        elif isinstance(data, (list, tuple)) and _hides(data): p, q = _apart(data); d, old = np.asarray(p), np.asarray(q)
        else: d = np.asarray(data)
        if dtype is not None and d.dtype != np.dtype(dtype): d = d.astype(dtype)
        elif copy: d = d.copy()
        if d.ndim < ndmin:
            d = d.reshape((1,) * (ndmin - d.ndim) + tuple(d.shape)); old = old if old is nomask else old.reshape(d.shape)
        if copy and old is not nomask: old = old.copy()
        if mask is nomask: m = old if keep_mask else nomask; m = _shrunk(m) if shrink and src is None and m is not nomask and data is not masked else m
        else:
            m = np.full(d.shape, bool(mask), dtype='bool') if mask is True or mask is False or mask is masked else np.asarray(getdata(mask) if isinstance(mask, MaskedArray) else mask).astype('bool')
            if tuple(m.shape) != tuple(d.shape):
                if m.size == 1: m = np.full(d.shape, bool(m.reshape(-1)[0]), dtype='bool')
                elif m.size == d.size: m = m.reshape(d.shape)
                else: raise MaskError(f'Mask and data not compatible: data size is {d.size}, mask size is {m.size}.')
            if keep_mask and old is not nomask: m = np.logical_or(m, old)
        self._data, self._mask, self._shared = d, m, src is not None and not copy
        self._hard = bool(hard_mask) if hard_mask is not None else src._hard if src is not None else False
        self._fill = _fit_fill(fill_value, d.dtype, True) if fill_value is not None else _fit_fill(src._fill, d.dtype) if src is not None else None

    # what it is made of
    data = property(lambda self: self._data)
    baseclass = property(lambda self: self._baseclass)
    dtype = property(lambda self: self._data.dtype, lambda self, d: self._become(self.astype(d)))
    ndim = property(lambda self: self._data.ndim)
    size = property(lambda self: self._data.size)
    itemsize = property(lambda self: self._data.dtype.itemsize)
    nbytes = property(lambda self: self.size * self.itemsize)
    flags = property(lambda self: self._data.flags)
    hardmask = property(lambda self: self._hard)
    sharedmask = property(lambda self: self._shared)
    real = property(lambda self: self._each(lambda d: d.real, self._mask))
    imag = property(lambda self: self._each(lambda d: d.imag if d.dtype.kind == 'c' else np.zeros_like(d), self._mask))
    T = property(lambda self: self.transpose())
    mT = property(lambda self: self.swapaxes(-1, -2))
    flat = property(lambda self: _Flat(self), lambda self, v: _Flat(self).__setitem__(slice(None), v))
    @property
    def shape(self): return tuple(self._data.shape)
    @shape.setter
    def shape(self, s): self._become(self.reshape(s))
    @property
    def mask(self): return self._mask
    @mask.setter
    def mask(self, m):
        if m is nomask and self._mask is nomask: return
        m = np.full(self.shape, True, dtype='bool') if m is masked else np.broadcast_to(np.asarray(False if m is nomask else getdata(m)).astype('bool'), self.shape) + False if np.size(m) in (1, self._data.shape[-1] if self.ndim else 1) or np.shape(m) == self.shape else np.asarray(m).astype('bool').reshape(self.shape)
        self._mask = np.logical_or(m, self._mask) if self._hard and self._mask is not nomask else m
    recordmask = mask
    @property
    def fill_value(self):
        if self._fill is not None: return self._fill
        v, d = default_fill_value(self._data), self._data.dtype; return v % 2 ** (8 * d.itemsize - (d.kind == 'i')) if d.kind in 'iu' and d.itemsize < 4 else v     # as much of 999999 as fits
    @fill_value.setter
    def fill_value(self, v): self._fill = _fit_fill(v, self.dtype, True)
    def get_fill_value(self): return self.fill_value
    def set_fill_value(self, value=None): self.fill_value = value
    def _become(self, o): self._data, self._mask, self._fill = o._data, o._mask, o._fill
    def _each(self, f, m=None):
        """f of the numbers and, unless m is given, of the mask"""
        d = f(self._data); m = (nomask if self._mask is nomask else f(self._mask)) if m is None else m; return _made(np.asarray(d), m if m is nomask else np.asarray(m), self._fill, self._hard)
    def harden_mask(self): self._hard = True; return self
    def soften_mask(self): self._hard = False; return self
    def unshare_mask(self):
        if self._shared and self._mask is not nomask: self._mask = self._mask.copy()
        self._shared = False; return self
    def shrink_mask(self): self._mask = _shrunk(self._mask); return self
    def ids(self): return id(self._data), id(self._mask)
    def iscontiguous(self): return True
    def view(self, dtype=None, type=None, fill_value=None):
        r = _made(self._data if dtype is None or isinstance(dtype, _b.type) and issubclass(dtype, MaskedArray) else self._data.view(dtype), self._mask, self._fill, self._hard); r._shared = True
        if fill_value is not None: r.fill_value = fill_value
        return r
    def copy(self, order=None): return self._each(lambda x: x.copy())
    __copy__ = copy
    def __deepcopy__(self, memo): return self.copy()
    def __reduce__(self): return _rebuild, (self._data, None if self._mask is nomask else self._mask, self._fill, self._hard)
    def __array__(self, dtype=None, copy=None): return self._data if dtype is None else self._data.astype(dtype)

    # to other things
    def filled(self, fill_value=None):
        m = self._mask
        if m is nomask or not bool(m.any()): return self._data
        v = self.fill_value if fill_value is None else fill_value; d = self._data
        if np.ndim(v): return np.where(m, np.asarray(v), d).astype(d.dtype)
        v = _fit_fill(v, d.dtype, True); r = d.copy()
        if not r.ndim: return np.asarray(v).astype(d.dtype)
        r[m] = v; return r
    def compressed(self): d = self._data.reshape(-1); return d if self._mask is nomask else d[np.logical_not(self._mask.reshape(-1))]
    def tolist(self, fill_value=None):
        if fill_value is not None: return self.filled(fill_value).tolist()
        d = self._data.tolist()
        if self._mask is nomask: return d
        def mix(a, m): return [mix(x, y) for x, y in zip(a, m)] if isinstance(m, list) else None if m else a
        return mix(d, self._mask.tolist())
    def tobytes(self, fill_value=None, order='C'): return self.filled(fill_value).tobytes()
    def tofile(self, *a, **k): raise NotImplementedError('MaskedArray.tofile() not implemented yet.')
    def toflex(self): raise NotImplementedError('arrays with named fields do not exist in vectorphile')
    torecords = toflex
    def item(self, *a):
        r = self if not a else self.reshape(-1)[a[0]] if len(a) == 1 and isinstance(a[0], int) else self[a if len(a) > 1 else a[0]]
        if isinstance(r, MaskedArray) and r is not masked: r = masked if bool(getmaskarray(r).any()) else r._data.item()
        return r
    def _number(self, f):
        if self.size > 1: raise TypeError('Only length-1 arrays can be converted to Python scalars')
        if bool(getmaskarray(self).any()): return None
        return f(self._data.item())
    def __float__(self):
        r = self._number(float)
        if r is None: import warnings; warnings.warn('Warning: converting a masked element to nan.', stacklevel=2); return float('nan')
        return r
    def __int__(self):
        r = self._number(int)
        if r is None: raise MaskError('Cannot convert masked element to a Python int.')
        return r
    def __bool__(self):
        if self.size > 1: raise ValueError('The truth value of an array with more than one element is ambiguous. Use a.any() or a.all()')
        return bool(self.filled(False).any()) if self.size else False
    def __len__(self): return len(self._data)
    def __iter__(self): return (self[i] for i in range(len(self)))
    def __contains__(self, v): return bool((self == v).any()) if v is not masked else bool(getmaskarray(self).any())
    def __str__(self): return _text(self._data, getmaskarray(self), ' ') if self._mask is not nomask or not self.ndim else np.array2string(self._data)
    def __repr__(self):
        d, m, one = self._data, self._mask, _b.all(s == 1 for s in self.shape[:-1]); keys = ['data', 'mask', 'fill_value']
        if d.dtype.kind not in 'bcfiUO' or d.dtype not in ('int64', 'float64', 'complex128', 'bool') and d.dtype.kind in 'cfi' or not self.size or m is not nomask and bool(m.all()): keys.append('dtype')
        head = 'masked_array('; pre = {k: ' ' * 2 for k in keys}
        if one:
            pre = {k: ' ' * (len(head) + 4 - len(k)) for k in keys}; pre['data'] = ''
        p = {k: (head if one and k == 'data' else pre[k]) + k + '=' for k in ('data', 'mask')}
        v = {'data': _text(d, m, ', ', p['data'], ',') if m is not nomask else np.array2string(d, separator=', ', prefix=p['data'], suffix=',') if self.ndim else str(d.item()),
             'mask': 'False' if m is nomask else np.array2string(m, separator=', ', prefix=p['mask'], suffix=',') if self.ndim else str(bool(m)), 'fill_value': repr(self.fill_value), 'dtype': str(d.dtype)}
        body = ',\n'.join(f'{pre[k]}{k}={v[k]}' for k in keys); return head + ('' if one else '\n') + body + ')'

    # picking and setting
    def __getitem__(self, key):
        key = _plain_key(key); d = self._data[key]; m = nomask if self._mask is nomask else self._mask[key]
        if not hasattr(d, 'ndim') or not d.ndim and not (key is Ellipsis or isinstance(key, tuple) and Ellipsis in [k for k in key if k is Ellipsis]): return masked if m is not nomask and bool(m) else d
        return _made(d, m, self._fill, self._hard)
    def __setitem__(self, key, value):
        if self is masked: raise MaskError('Cannot alter the masked element.')
        key = key.filled(False) if isinstance(key, MaskedArray) and key.dtype.kind == 'b' else _plain_key(key)        # a[a > 1] = 9 leaves the masked ones alone
        if value is masked:
            if self._mask is nomask: self._mask = np.zeros(self.shape, dtype='bool')
            self._mask[key] = True; return
        v, m = (np.asarray(p) for p in _apart(value)) if isinstance(value, (list, tuple)) and _hides(value) else (value._data, value._mask) if isinstance(value, MaskedArray) else (value, nomask)
        if self._mask is nomask:
            self._data[key] = v
            if m is not nomask: self._mask = np.zeros(self.shape, dtype='bool'); self._mask[key] = m
        elif not self._hard: self._data[key] = v; self._mask[key] = False if m is nomask else m
        else:
            old, now = self._mask[key], self._data[key]
            if not np.ndim(now):
                if not bool(old): self._data[key] = v; self._mask[key] = False if m is nomask else m
            else: hide = old if m is nomask else np.logical_or(old, m); self._data[key] = np.where(hide, now, v).astype(self.dtype); self._mask[key] = hide
    def put(self, indices, values, mode='raise'):
        i = np.asarray(indices).reshape(-1).astype('int64'); n = self.size; i = i % n if mode == 'wrap' else np.clip(i, 0, n - 1) if mode == 'clip' else np.where(i < 0, i + n, i); f = self.reshape(-1); v = np.resize(getdata(values).reshape(-1), i.shape); m = getmask(values); m = m if m is nomask else np.resize(m.reshape(-1), i.shape)
        if self._hard and self._mask is not nomask: q = np.flatnonzero(np.logical_not(f._mask[i])); i, v, m = i[q], v[q], m if m is nomask else m[q]
        d = f._data.copy(); d[i] = v.astype(d.dtype)
        if m is not nomask or f._mask is not nomask: w = getmaskarray(f).copy(); w[i] = False if m is nomask else m; self._mask = w.reshape(self.shape)
        self._data[...] = d.reshape(self.shape)
    def fill(self, v): self._data[...] = v
    def take(self, indices, axis=None, out=None, mode='raise'):
        i, im = getdata(indices), getmask(indices); r = np.take(self._data, i, axis); m = nomask if self._mask is nomask else np.take(self._mask, i, axis); im = im if im is nomask else im.reshape((1,) * (0 if axis is None else axis % self.ndim) + tuple(im.shape) + (1,) * (0 if axis is None else self.ndim - 1 - axis % self.ndim)); m = _join(m, im) if im is not nomask else m; r = _give(r, m, self); return r if out is None else _into(out, r)
    def compress(self, condition, axis=None, out=None): c = filled(condition, False) if isinstance(condition, MaskedArray) else np.asarray(condition); r = self._each(lambda x: np.compress(c, x, axis=axis)); return r if out is None else _into(out, r)
    def choose(self, choices, out=None, mode='raise'): return choose(self, choices, out, mode)

    # form
    def reshape(self, *s, order='C'): s = s[0] if len(s) == 1 else s; return self._each((lambda x: x.reshape(s)) if order != 'F' else lambda x: x.transpose().reshape(tuple(reversed(s)) if isinstance(s, (tuple, list)) else s).transpose())
    def ravel(self, order='C'): return self._each(lambda x: x.reshape(-1) if order != 'F' else x.transpose().reshape(-1))
    def flatten(self, order='C'): return self.copy().ravel(order)
    def transpose(self, *axes): return self._each(lambda x: x.transpose(*axes) if axes else x.transpose())
    def swapaxes(self, a, b): return self._each(lambda x: np.swapaxes(x, a, b))
    def squeeze(self, axis=None): return self._each(lambda x: np.squeeze(x, axis) if axis is not None else np.squeeze(x))
    def repeat(self, repeats, axis=None): return self._each(lambda x: np.repeat(x, repeats, axis))
    def diagonal(self, offset=0, axis1=0, axis2=1): return self._each(lambda x: np.diagonal(x, offset, axis1, axis2))
    def resize(self, *a, **k): raise ValueError('A masked array does not own its data and therefore cannot be resized.\nUse the numpy.ma.resize function instead.')
    def astype(self, dtype, copy=True, **k): return _made(_quiet(self._data.astype, dtype), self._mask if self._mask is nomask else self._mask.copy(), self._fill, self._hard)
    def byteswap(self, *a, **k): return self._each(lambda d: d.byteswap(), self._mask)
    def conjugate(self): return self._each(np.conjugate, self._mask)
    conj = conjugate
    def round(self, decimals=0, out=None): r = self._each(lambda d: np.round(d, decimals), self._mask); r = r if self.ndim else _give(r._data, r._mask, self); return r if out is None else _into(out, r)
    def clip(self, min=None, max=None, out=None, **k): r = self._each(lambda d: np.clip(d, *(None if v is None else getdata(v) for v in (min, max))), self._mask); return r if out is None else _into(out, r)
    def searchsorted(self, v, side='left', sorter=None): return np.searchsorted(self._data, v, side=side, sorter=sorter)
    def nonzero(self): return np.nonzero(self.filled(0))

    # over an axis
    def _gone(self, axis, keepdims=False): return nomask if self._mask is nomask else self._mask.all(axis=axis, keepdims=keepdims) if axis is not None or keepdims else bool(self._mask.all())
    def _over(self, r, axis, keepdims, out, m=None):
        m = self._gone(axis, keepdims) if m is None else m; r = _give(r, m, self) if not np.ndim(r) else _made(_blank(np.asarray(r), m), m, self._fill); return r if out is None else _into(out, r)
    def count(self, axis=None, keepdims=False):
        if self._mask is nomask:
            if axis is not None or keepdims: return np.ones(self.shape, dtype='int64').sum(axis=axis, keepdims=keepdims)
            return self.size
        r = np.logical_not(self._mask).astype('int64').sum(axis=axis, keepdims=keepdims); return r if np.ndim(r) else int(r)
    def sum(self, axis=None, dtype=None, out=None, keepdims=False): return self._over(np.sum(self.filled(0), axis=axis, dtype=dtype, keepdims=keepdims), axis, keepdims, out)
    def prod(self, axis=None, dtype=None, out=None, keepdims=False): return self._over(np.prod(self.filled(1), axis=axis, dtype=dtype, keepdims=keepdims), axis, keepdims, out)
    product = prod
    def any(self, axis=None, out=None, keepdims=False): return self._over(np.any(self.filled(False), axis=axis, keepdims=keepdims), axis, keepdims, out)
    def all(self, axis=None, out=None, keepdims=False): return self._over(np.all(self.filled(True), axis=axis, keepdims=keepdims), axis, keepdims, out)
    def mean(self, axis=None, dtype=None, out=None, keepdims=False):
        if self._mask is nomask: return self._over(np.mean(self._data, axis=axis, dtype=dtype, keepdims=keepdims), axis, keepdims, out)
        n = self.count(axis, keepdims); T = np.mean(self._data.reshape(-1)[:1] if self.size else np.zeros(1), axis=0, keepdims=True).dtype; s = np.sum(self.filled(0).astype(T), axis=axis, dtype=dtype, keepdims=keepdims)
        if not np.ndim(s): return self._over(s / n if n else masked, axis, keepdims, out) if n else (masked if out is None else _into(out, masked))
        return self._over((s / np.maximum(n, 1)).astype(s.dtype), axis, keepdims, out)
    def anom(self, axis=None, dtype=None): return self - (self.mean(axis, dtype) if axis is None else self.mean(axis, dtype, keepdims=True))
    def var(self, axis=None, dtype=None, out=None, ddof=0, keepdims=False, mean=None):
        n = self.count(axis, keepdims) - ddof; c = self - (self.mean(axis, dtype, keepdims=True) if mean is None else mean); s = (c * c if self.dtype.kind != 'c' else c.real * c.real + c.imag * c.imag)
        if s is masked: return masked if out is None else _into(out, masked)
        s = np.sum(s.filled(0), axis=axis, keepdims=keepdims)
        if not np.ndim(s): return self._over(s / n, axis, keepdims, out) if n > 0 else (masked if out is None and (self._mask is not nomask or ddof) else _into(out, masked) if out is not None else masked)
        m = self._gone(axis, keepdims); low = n <= 0; m = _join(low, m) if m is not nomask or bool(np.any(low)) else m; return self._over((s / np.maximum(n, 1)).astype(s.dtype), axis, keepdims, out, m)
    def std(self, axis=None, dtype=None, out=None, ddof=0, keepdims=False, mean=None): r = self.var(axis, dtype, None, ddof, keepdims, mean); r = r if r is masked else sqrt(r) if not np.ndim(r) else _made(np.sqrt(r._data), r._mask, r._fill); return r if out is None else _into(out, r)  # noqa: F821
    def _end(self, low, axis, out, fill_value, keepdims):
        f = np.max if low else np.min; v = _edge(self._data, low) if fill_value is None else fill_value; return self._over(f(self.filled(v), axis=axis, keepdims=keepdims), axis, keepdims, out)
    def max(self, axis=None, out=None, fill_value=None, keepdims=False): return self._end(True, axis, out, fill_value, keepdims)
    def min(self, axis=None, out=None, fill_value=None, keepdims=False): return self._end(False, axis, out, fill_value, keepdims)
    def ptp(self, axis=None, out=None, fill_value=None, keepdims=False): r = self.max(axis, None, fill_value, keepdims) - self.min(axis, None, fill_value, keepdims); return r if out is None else _into(out, r)
    def argmin(self, axis=None, fill_value=None, out=None, *, keepdims=False): return _arg(np.argmin, self.filled(_edge(self._data, False) if fill_value is None else fill_value), axis, keepdims)
    def argmax(self, axis=None, fill_value=None, out=None, *, keepdims=False): return _arg(np.argmax, self.filled(_edge(self._data, True) if fill_value is None else fill_value), axis, keepdims)
    def cumsum(self, axis=None, dtype=None, out=None): r = _made(np.cumsum(self.filled(0), axis=axis, dtype=dtype), self._run(axis), self._fill); return r if out is None else _into(out, r)
    def cumprod(self, axis=None, dtype=None, out=None): r = _made(np.cumprod(self.filled(1), axis=axis, dtype=dtype), self._run(axis), self._fill); return r if out is None else _into(out, r)
    def _run(self, axis): return self._mask if self._mask is nomask or axis is not None else self._mask.reshape(-1)
    def _sortable(self, endwith, fill_value): return self.filled(fill_value if fill_value is not None else (np.nan if self.dtype.kind == 'f' else _edge(self._data, False)) if endwith else _edge(self._data, True))
    def argsort(self, axis=-1, kind=None, order=None, endwith=True, fill_value=None, *, stable=False):
        d = self._sortable(endwith, fill_value); return np.argsort(d if axis is not None else d.reshape(-1), axis=-1 if axis is None else axis, kind='stable')
    def sort(self, axis=-1, kind=None, order=None, endwith=True, fill_value=None, *, stable=False):
        if self is masked: return
        if self._mask is nomask: self._data[...] = np.sort(self._data, axis=axis); return
        s = self.argsort(axis, endwith=endwith, fill_value=fill_value); self._data[...], self._mask = np.take_along_axis(self._data, s, axis), np.take_along_axis(self._mask, s, axis)
    def argpartition(self, kth, axis=-1, **k): return self.argsort(axis)
    def partition(self, kth, axis=-1, **k): self.sort(axis)
    def trace(self, offset=0, axis1=0, axis2=1, dtype=None, out=None):
        d = self.diagonal(offset, axis1, axis2); r = np.sum(d.filled(0), axis=-1, dtype=dtype); r = _give(r, nomask if d._mask is nomask or not np.ndim(r) else d._mask.all(axis=-1), self); return r if out is None else _into(out, r)
    def dot(self, b, out=None, strict=False): r = dot(self, b, strict); return r if out is None else _into(out, r)

    # operators
    def _compare(self, o, name):
        if isinstance(o, str) or o is None: return NotImplemented
        x, y = self._data, getdata(o); r = _quiet(getattr(np, name), x, y); m = _join(self._mask, getmask(o))
        if m is not nomask and name in ('equal', 'not_equal') and np.ndim(r): same = np.equal(getmaskarray(self), getmaskarray(o)); r = np.where(np.broadcast_to(m, r.shape), same if name == 'equal' else np.logical_not(same), r).astype('bool')
        return _give(r, m) if np.ndim(r) else masked if m is not nomask and bool(m) else bool(r)
    def __eq__(self, o): return self._compare(o, 'equal')
    def __ne__(self, o): return self._compare(o, 'not_equal')
    def __lt__(self, o): return self._compare(o, 'less')
    def __le__(self, o): return self._compare(o, 'less_equal')
    def __gt__(self, o): return self._compare(o, 'greater')
    def __ge__(self, o): return self._compare(o, 'greater_equal')
    def __neg__(self): return negative(self)  # noqa: F821
    def __pos__(self): return self.copy()
    def __abs__(self): return absolute(self)  # noqa: F821
    def __invert__(self): r = self._each(np.invert, self._mask); return r if self.ndim else _give(r._data, r._mask)
    def __matmul__(self, o): return matmul(self, o)
    def __rmatmul__(self, o): return matmul(o, self)
    def __divmod__(self, o): return self // o, self % o
    def __rdivmod__(self, o): return o // self, o % self
    def _change(self, o, f):
        if self is masked: raise MaskError('Cannot alter the masked element.')
        r = f(self, o)
        if r is masked: self._mask = np.full(self.shape, True, dtype='bool'); return self
        d = np.asarray(getdata(r))
        if not np.can_cast(d.dtype, self.dtype, 'same_kind'): raise TypeError(f"Cannot cast ufunc output from {d.dtype!r} to {self.dtype!r} with casting rule 'same_kind'")
        self._data[...] = d.astype(self.dtype); self._mask = getmask(r) if isinstance(r, MaskedArray) else self._mask; return self


def _operators():
    def pair(name, f):
        def left(self, o): return NotImplemented if isinstance(o, str) or o is None else f(self, o)
        def right(self, o): return NotImplemented if isinstance(o, str) or o is None else f(o, self)
        def inplace(self, o): return self._change(o, f)
        for n, g in ((f'__{name}__', left), (f'__r{name}__', right), (f'__i{name}__', inplace)): g.__name__ = n; setattr(MaskedArray, n, g)
    g = globals()
    for name, f in dict(add='add', sub='subtract', mul='multiply', truediv='true_divide', floordiv='floor_divide', mod='remainder', pow='power', xor='bitwise_xor').items(): pair(name, g[f])
    pair('and', g['bitwise_and']); pair('or', g['bitwise_or']); pair('lshift', lambda a, b: left_shift(a, b)); pair('rshift', lambda a, b: right_shift(a, b))
_operators()


def _rebuild(d, m, fill, hard): return _made(d, nomask if m is None else m, fill, hard)
def _plain_key(k): return tuple(_plain_key(v) for v in k) if isinstance(k, tuple) else k._data if isinstance(k, MaskedArray) else k
def _blank(r, m):
    """Nothing to show under the mask"""
    return r if m is nomask or r.dtype.kind not in 'fiuc' or not bool(np.any(m)) else np.where(m, 0, r).astype(r.dtype)
def _into(out, r):
    if isinstance(out, MaskedArray): out[...] = r if r is not masked else masked
    elif r is masked: out[...] = np.nan if out.dtype.kind == 'f' else 0
    else: out[...] = getdata(r)
    return out
def _arg(f, d, axis, keep): r = f(d, axis=axis); return np.expand_dims(np.asarray(r), axis) if keep and axis is not None else np.asarray(r).reshape((1,) * d.ndim) if keep else r


class _Flat:
    def __init__(self, a): self._a, self._i = a, 0
    def __iter__(self): return iter(self._a.ravel())
    def __len__(self): return self._a.size
    def __next__(self):
        if self._i >= self._a.size: raise StopIteration
        self._i += 1; return self._a.ravel()[self._i - 1]
    def __getitem__(self, k): return self._a.ravel()[k]
    def __setitem__(self, k, v): f = self._a.ravel().copy(); f[k] = v; self._a._data[...] = f._data.reshape(self._a.shape); self._a._mask = f._mask if f._mask is nomask else f._mask.reshape(self._a.shape)


class MaskedConstant(MaskedArray):
    """The one masked value"""
    def __init__(self): self._data, self._mask, self._hard, self._shared, self._fill = np.asarray(0.0), np.asarray(True), False, False, None
    def __repr__(self): return 'masked'
    def __str__(self): return str(masked_print_option.display())
    def __format__(self, spec): return format(str(self), '') if spec else str(self)
    def __reduce__(self): return 'masked'
    def __copy__(self): return self
    def __deepcopy__(self, memo): return self
    def copy(self, *a, **k): return self
    def __bool__(self): return False
masked = masked_singleton = MaskedConstant()
masked_array = MaskedArray


# ---------------------------------------------------------------- making them
def array(data, dtype=None, copy=False, order=None, mask=nomask, fill_value=None, keep_mask=True, hard_mask=False, shrink=True, subok=True, ndmin=0): return MaskedArray(data, mask, dtype, copy, subok, ndmin, fill_value, keep_mask, hard_mask, shrink)
def asarray(a, dtype=None, order=None): return a if isinstance(a, MaskedArray) and dtype is None else MaskedArray(a, dtype=dtype)
asanyarray = asarray
def isMaskedArray(x): return isinstance(x, MaskedArray)
isMA = isarray = isMaskedArray
def is_masked(x): m = getmask(x); return m is not nomask and bool(m.any())
def filled(a, fill_value=None): return a.filled(fill_value) if isinstance(a, MaskedArray) else np.asarray(a)
def _from(name):
    def f(*a, fill_value=None, hardmask=False, **k): r = _made(getattr(np, name)(*a, **k), nomask, None, hardmask); r._fill = _fit_fill(fill_value, r.dtype); return r
    f.__name__ = name; f.__doc__ = getattr(np, name).__doc__; return f
arange, empty, ones, zeros, identity, frombuffer, fromfunction = (_from(n) for n in 'arange empty ones zeros identity frombuffer fromfunction'.split())
def indices(dimensions, dtype=int, sparse=False): r = np.indices(dimensions, dtype=dtype); return _made(r, nomask)
def _like(name):
    def f(a, dtype=None, **k): d = getattr(np, name)(getdata(a), dtype=dtype); return _made(d, nomask if getmask(a) is nomask else getmask(a).copy(), getattr(a, '_fill', None))
    f.__name__ = name; return f
empty_like, ones_like, zeros_like = _like('empty_like'), _like('ones_like'), _like('zeros_like')
def masked_all(shape, dtype=float): return _made(np.empty(shape, dtype=dtype), np.ones(shape, dtype='bool'))
def masked_all_like(arr): d = getdata(arr); return _made(np.empty_like(d), np.ones(d.shape, dtype='bool'))
def masked_where(condition, a, copy=True):
    c = make_mask(filled(condition, True) if isinstance(condition, MaskedArray) else condition, shrink=False); d = np.asarray(getdata(a)); s = np.shape(c)
    if s and s != tuple(d.shape): raise IndexError(f'Inconsistent shape between the condition and the input (got {s} and {tuple(d.shape)})')
    m = c if s else np.full(d.shape, bool(c), dtype='bool'); return _made(d.copy() if copy else d, _shrunk(np.logical_or(m, getmaskarray(a))) if getmask(a) is nomask else np.logical_or(m, getmaskarray(a)), getattr(a, '_fill', None))
def _by(f):
    def g(x, value, copy=True): return masked_where(f(x, value), x, copy=copy)
    return g
masked_greater, masked_greater_equal, masked_less, masked_less_equal, masked_not_equal = (_by(globals()[n]) for n in 'greater greater_equal less less_equal not_equal'.split())
def masked_equal(x, value, copy=True): r = masked_where(equal(x, value), x, copy=copy); r.fill_value = value; return r  # noqa: F821
def masked_inside(x, v1, v2, copy=True): lo, hi = (v2, v1) if v2 < v1 else (v1, v2); y = filled(x); return masked_where(np.logical_and(y >= lo, y <= hi), x, copy=copy)
def masked_outside(x, v1, v2, copy=True): lo, hi = (v2, v1) if v2 < v1 else (v1, v2); y = filled(x); return masked_where(np.logical_or(y < lo, y > hi), x, copy=copy)
def masked_object(x, value, copy=True, shrink=True): x = np.asarray(getdata(x)); return MaskedArray(x, np.equal(x, value), copy=copy, shrink=shrink, fill_value=value)
def masked_values(x, value, rtol=1e-5, atol=1e-8, copy=True, shrink=True):
    x = filled(x, value); m = np.isclose(x, value, atol=atol, rtol=rtol) if x.dtype.kind in 'fc' else np.equal(x, value); r = MaskedArray(x, m, copy=copy, fill_value=value); return r.shrink_mask() if shrink else r
def masked_invalid(a, copy=True): d = getdata(a); m = np.logical_not(np.isfinite(d)); r = masked_where(m, a, copy=copy); r._mask = getmaskarray(r); return r
def fix_invalid(a, mask=nomask, copy=True, fill_value=None):
    a = MaskedArray(a, mask, copy=copy); bad = np.logical_not(np.isfinite(a._data))
    if not bool(np.any(bad)): return a
    a._mask = np.logical_or(getmaskarray(a), bad); a._data[bad] = a.fill_value if fill_value is None else fill_value; return a


# ---------------------------------------------------------------- the methods as functions
def _method(name, rename=None):
    def f(a, *args, **k): a = asarray(a); return getattr(a, name)(*args, **k)
    f.__name__ = name; f.__doc__ = f'MaskedArray.{name} as a function'; return f
for _n in ('all any argmax argmin anom anomalies:anom compressed copy count cumprod cumsum diagonal harden_mask ids max:max min:min mean nonzero prod product put ravel repeat shrink_mask soften_mask squeeze std sum swapaxes trace var ptp transpose reshape').split():
    _p, _, _q = _n.partition(':'); globals()[_p] = _method(_q or _p)
del _n, _p, _q
amax, amin = max, min  # noqa: F821
def compress(condition, a, axis=None, out=None): return asarray(a).compress(condition, axis, out)
def take(a, indices, axis=None, out=None, mode='raise'): return asarray(a).take(indices, axis, out, mode)
def argsort(a, axis=-1, kind=None, order=None, endwith=True, fill_value=None, *, stable=None): return asarray(a).argsort(axis, kind, order, endwith, fill_value)
def sort(a, axis=-1, kind=None, order=None, endwith=True, fill_value=None, *, stable=None):
    a = MaskedArray(a, copy=True)
    if axis is None: a, axis = a.flatten(), 0
    a.sort(axis, endwith=endwith, fill_value=fill_value); return a
def round_(a, decimals=0, out=None): r = asarray(a).round(decimals); return r if out is None else _into(out, r)
round = around = round_
def clip(a, a_min=None, a_max=None, out=None, **k): return asarray(a).clip(a_min, a_max, out)
def shape(a): return np.shape(getdata(a))
def size(a, axis=None): return np.size(getdata(a), axis)
def ndim(a): return np.ndim(getdata(a))
def resize(x, new_shape): m = getmask(x); return _made(np.resize(getdata(x), new_shape), m if m is nomask else np.resize(m, new_shape), getattr(x, '_fill', None))
def putmask(a, mask, values):
    if not isinstance(a, MaskedArray): np.putmask(a, np.asarray(mask), getdata(values)); return
    v, m = getdata(values), getmask(values)
    if a._mask is nomask and m is not nomask: a._mask = np.zeros(a.shape, dtype='bool')
    if a._mask is not nomask:
        q = np.asarray(mask) if not a._hard else np.logical_and(mask, np.logical_not(a._mask))
        if not a._hard: np.putmask(a._mask, np.asarray(mask), np.asarray(False) if m is nomask else m)
        elif m is not nomask: np.putmask(a._mask, q, m)
    np.putmask(a._data, np.asarray(mask), v)
def left_shift(a, n): m = getmask(a); return _give(np.left_shift(filled(a, 0), getdata(n)), _join(m, getmask(n)), a)
def right_shift(a, n): m = getmask(a); return _give(np.right_shift(filled(a, 0), getdata(n)), _join(m, getmask(n)), a)


# ---------------------------------------------------------------- joining and rearranging: the same for numbers and mask
def _parts(x): return [getdata(v) for v in x], nomask if _b.all(getmask(v) is nomask for v in x) else [getmaskarray(v) for v in x]
def _joined(name):
    def f(arrays, *a, **k): x = [v if hasattr(v, 'dtype') else array(v) for v in arrays]; d, m = _parts(x); g = getattr(np, name); return _made(g(d, *a, **k), nomask if m is nomask else _shrunk(g(m, *a, **k)) if name == 'concatenate' else g(m, *a, **k), getattr(_source(*x), '_fill', None))
    f.__name__ = name; return f
concatenate, stack, vstack, hstack, dstack, column_stack = (_joined(n) for n in 'concatenate stack vstack hstack dstack column_stack'.split())
row_stack = vstack
def append(a, b, axis=None): return concatenate([a, b], axis) if axis is not None else concatenate([asarray(a).ravel(), asarray(b).ravel()], 0)
def _shaped(name):
    def f(a, *args, **k): r = asarray(a)._each(lambda x: getattr(np, name)(x, *args, **k)); return r
    f.__name__ = name; return f
expand_dims, atleast_1, atleast_2, atleast_3, diagflat = (_shaped(n) for n in 'expand_dims atleast_1d atleast_2d atleast_3d diagflat'.split())
def _some(f):
    def g(*a): r = [f(x) for x in a]; return r[0] if len(r) == 1 else tuple(r)
    return g
atleast_1d, atleast_2d, atleast_3d = _some(atleast_1), _some(atleast_2), _some(atleast_3)
def hsplit(a, n): a = asarray(a); d = np.hsplit(a._data, n); m = [nomask] * len(d) if a._mask is nomask else np.hsplit(a._mask, n); return [_made(x, y, a._fill) for x, y in zip(d, m)]
def diag(v, k=0): return asarray(v)._each(lambda x: np.diag(x, k))
def diff(a, n=1, axis=-1, prepend=None, append=None):
    if n < 0: raise ValueError(f'order must be non-negative but got {n!r}')
    a = asarray(a); axis = axis % a.ndim; ext = lambda v: asarray(v) if np.ndim(getdata(v)) else _made(np.full([1 if d == axis else s for d, s in enumerate(a.shape)], getdata(v)), nomask)
    if prepend is not None or append is not None: a = concatenate([*([ext(prepend)] if prepend is not None else []), a, *([ext(append)] if append is not None else [])], axis)
    cut = lambda s: (slice(None),) * axis + (s,)
    for _ in range(n): a = (not_equal if a.dtype.kind == 'b' else subtract)(a[cut(slice(1, None))], a[cut(slice(None, -1))])  # noqa: F821
    return a
def ediff1d(arr, to_end=None, to_begin=None): a = asarray(arr).ravel(); d = a[1:] - a[:-1]; p = [x for x in (to_begin, d, to_end) if x is not None]; return hstack(p) if len(p) > 1 else d
def choose(indices, choices, out=None, mode='raise'):
    i = filled(indices, 0); m = _join(nomask if _b.all(getmask(c) is nomask for c in choices) else np.choose(i, [getmaskarray(c) for c in choices], mode=mode), getmask(indices)); r = _give(np.choose(i, [getdata(c) for c in choices], mode=mode), m); return r if out is None else _into(out, r)
def where(condition, x=None, y=None):
    if x is None and y is None: return nonzero(condition)  # noqa: F821
    if x is None or y is None: raise ValueError('Must provide both \'x\' and \'y\' or neither.')
    c, dx, dy = getdata(condition), getdata(x), getdata(y); T = dx.dtype if y is masked else dy.dtype if x is masked else None; q = np.asarray(np.where(c, getmaskarray(x), getmaskarray(y))).astype('bool'); r = np.where(c, dx, dy); r = r if T is None else r.astype(T)
    cm = getmask(condition); return _give(r, _shrunk(_join(q, cm)), x, y)


# ---------------------------------------------------------------- products
def dot(a, b, strict=False, out=None):
    x, y = asarray(a), asarray(b)
    if strict:
        if x.ndim == y.ndim == 2: x, y = mask_rowcols(x, 0), mask_rowcols(y, 1)
    r = np.dot(x.filled(0), y.filled(0)); m = nomask
    if x._mask is not nomask or y._mask is not nomask: m = np.logical_not(np.dot(np.logical_not(getmaskarray(x)).astype('int64'), np.logical_not(getmaskarray(y)).astype('int64')).astype('bool') if np.ndim(r) else bool(np.dot(np.logical_not(getmaskarray(x)).astype('int64'), np.logical_not(getmaskarray(y)).astype('int64'))))
    r = _give(r, m, a, b); return r if out is None else _into(out, r)
def matmul(a, b):
    x, y = asarray(a), asarray(b); r = np.matmul(x.filled(0), y.filled(0))
    return _give(r, nomask if x._mask is nomask and y._mask is nomask else np.logical_not(np.asarray(np.matmul(np.logical_not(getmaskarray(x)).astype('int64'), np.logical_not(getmaskarray(y)).astype('int64'))).astype('bool')), a, b)
def inner(a, b): x, y = filled(a, 0), filled(b, 0); return _give(np.inner(np.atleast_1d(x), np.atleast_1d(y)), nomask, a, b)
innerproduct = inner
def outer(a, b): x, y = filled(a, 0).reshape(-1), filled(b, 0).reshape(-1); return _give(np.outer(x, y), nomask if getmask(a) is getmask(b) is nomask else np.logical_or.outer(getmaskarray(a).reshape(-1), getmaskarray(b).reshape(-1)), a, b)
outerproduct = outer
def _slide(f, a, v, mode, propagate):
    if propagate: m = np.logical_or(f(getmaskarray(a).astype('int64'), np.ones(np.shape(v), dtype='int64'), mode=mode) != 0, f(np.ones(np.shape(a), dtype='int64'), getmaskarray(v).astype('int64'), mode=mode) != 0); r = f(getdata(a), getdata(v), mode=mode)
    else: m = f(np.logical_not(getmaskarray(a)).astype('int64'), np.logical_not(getmaskarray(v)).astype('int64'), mode=mode) == 0; r = f(filled(a, 0), filled(v, 0), mode=mode)
    return _made(r, m)
def convolve(a, v, mode='full', propagate_mask=True): return _slide(np.convolve, a, v, mode, propagate_mask)
def correlate(a, v, mode='valid', propagate_mask=True): return _slide(np.correlate, a, v, mode, propagate_mask)
def allequal(a, b, fill_value=True):
    m = _shrunk(_join(getmask(a), getmask(b))); same = np.equal(getdata(a), getdata(b))
    if m is nomask: return bool(np.all(same))
    return bool(np.all(np.logical_or(same, m))) if fill_value else False
def allclose(a, b, masked_equal=True, rtol=1e-5, atol=1e-8):
    m = _join(getmask(a), getmask(b)); same = np.isclose(getdata(a), getdata(b), rtol, atol); return bool(np.all(same if m is nomask else np.where(m, masked_equal, same)))


# ---------------------------------------------------------------- statistics
def count_masked(arr, axis=None): r = getmaskarray(arr).astype('int64').sum(axis=axis); return r if np.ndim(r) else int(r)
def average(a, axis=None, weights=None, returned=False, *, keepdims=False):
    a = asarray(a); M = getmask(a)
    if weights is None: r = a.mean(axis, keepdims=keepdims); n = a.count(axis, keepdims=keepdims); n = n * 1.0
    else:
        w = asarray(weights)
        if w.shape != a.shape:
            if axis is None: raise TypeError('Axis must be specified when shapes of a and weights differ.')
            if w.ndim != 1 or w.shape[0] != a.shape[axis]: raise ValueError('Shape of weights must be consistent with shape of a along specified axis.')
            s = [1] * a.ndim; s[axis] = -1; w = w.reshape(s); w = _made(np.broadcast_to(w._data, a.shape) + 0, w._mask if w._mask is nomask else np.broadcast_to(w._mask, a.shape) + False)
        if M is not nomask: w = _made(np.where(M, 0, w._data).astype(w.dtype), _join(w._mask, M))
        n = w.sum(axis, keepdims=keepdims); r = (a * w).sum(axis, keepdims=keepdims) / n
    if not returned: return r
    n = n if np.shape(getdata(n)) == np.shape(getdata(r)) else np.broadcast_to(getdata(n), np.shape(getdata(r))) + 0; n = n.astype(r.dtype) if getattr(r, 'ndim', 0) and r.dtype.kind == 'c' and np.ndim(getdata(n)) else n; return r, n._data if isinstance(n, MaskedArray) and M is nomask and np.shape(getdata(weights)) != a.shape else asarray(n) if np.ndim(getdata(n)) and weights is not None else n
def median(a, axis=None, out=None, overwrite_input=False, keepdims=False):
    a = asarray(a); ax = tuple(range(a.ndim)) if axis is None else tuple(sorted(v % a.ndim for v in (axis if isinstance(axis, tuple) else (axis,)))); rest = [d for d in range(a.ndim) if d not in ax]; n = 1
    for d in ax: n *= a.shape[d]
    form = lambda x: x.transpose((*rest, *ax)).reshape((*(a.shape[d] for d in rest), n)); d, m = form(a._data), form(getmaskarray(a)); T = str(d.dtype) if d.dtype.kind in 'fc' else 'float64'; d = d.astype(T)
    s = np.sort(np.where(m, complex(np.inf, np.inf) if d.dtype.kind == 'c' else np.inf, d), axis=-1); k = np.asarray(np.logical_not(m).astype('int64').sum(axis=-1)); lo, hi = np.maximum((k - 1) // 2, 0), np.minimum(k // 2, _b.max(n - 1, 0)); pick = lambda i: np.take_along_axis(s, np.expand_dims(i, -1), -1)[..., 0]; x, y = pick(lo), pick(hi)
    r = np.where(np.equal(x, y), x, (x + y) / 2).astype(T); bad = np.logical_and(np.isnan(d), np.logical_not(m)).any(axis=-1); r = np.where(bad, np.nan, r); g = k == 0; q = nomask if a._mask is nomask else g
    if keepdims: s = tuple(1 if i in ax else v for i, v in enumerate(a.shape)); r = r.reshape(s); q = q if q is nomask else q.reshape(s)
    r = np.asarray(r); r = _give(r, q, a) if not np.ndim(r) else _made(_blank(r, q), q); return r if out is None else _into(out, r)
def _centred(x, y, rowvar):
    x = MaskedArray(x, copy=True, ndmin=2, dtype='complex128' if _kind(x) == 'c' else 'float64'); rowvar = True if x.shape[0] == 1 else rowvar
    if y is not None: y = MaskedArray(y, ndmin=2, dtype=x.dtype); x = concatenate([x, y] if rowvar else [x, y], 0 if rowvar else 1)
    x = x if rowvar else x.T; return x - x.mean(axis=1, keepdims=True)
def cov(x, y=None, rowvar=True, bias=False, allow_masked=True, ddof=None):
    if not allow_masked and (is_masked(x) or is_masked(y)): raise ValueError('Cannot process masked data.')
    ddof = (0 if bias else 1) if ddof is None else ddof
    if y is not None and np.shape(getdata(x)) == np.shape(getdata(y)): m = _join(getmask(x), getmask(y)); x, y = (MaskedArray(v, m if m is not nomask else nomask) for v in (x, y))      # pairs count together
    c = _centred(x, y, rowvar); k = np.logical_not(getmaskarray(c)).astype('float64'); f = k @ k.T - ddof; d = c.filled(0); r = _quiet(np.divide, d @ np.conj(d.T), f); low = f <= 0; return _give(np.squeeze(np.where(low, 0, r)), np.squeeze(low))
def corrcoef(x, y=None, rowvar=True, allow_masked=True):
    c = cov(x, y, rowvar, allow_masked=allow_masked)
    if not np.ndim(getdata(c)): return c if c is masked else c / c
    s = sqrt(real_part(diag(c))); return c / multiply.outer(s, s)  # noqa: F821
def real_part(a): return a.real if a.dtype.kind == 'c' else a
def vander(x, n=None): r = np.vander(getdata(x), n); m = getmask(x); return r if m is nomask else np.where(m.reshape(-1, 1), 0, r).astype(r.dtype)
def polyfit(x, y, deg, rcond=None, full=False, w=None, cov=False):
    x, y = asarray(x), asarray(y); m = _join(getmask(x), getmaskarray(y).any(axis=1) if y.ndim == 2 else getmask(y)); k = slice(None) if m is nomask else np.flatnonzero(np.logical_not(m))
    if w is not None: w = asarray(w); g = getmask(w); k = np.flatnonzero(np.logical_not(_join(g, m))) if g is not nomask else k; w = w._data[k]
    return np.polyfit(x._data[k], y._data[k], deg, rcond=rcond, full=full, w=w, cov=cov)


# ---------------------------------------------------------------- along axes
def apply_along_axis(func1d, axis, arr, *args, **k):
    a = asarray(arr); axis = axis % a.ndim; rest = tuple(s for d, s in enumerate(a.shape) if d != axis); b = a.transpose((*(d for d in range(a.ndim) if d != axis), axis)).reshape((-1, a.shape[axis])); out = [func1d(b[i], *args, **k) for i in range(b.shape[0])]; first = np.ndim(getdata(out[0]))
    if not first: r = MaskedArray(list(out)); return r.reshape(rest) if rest else out[0]
    r = stack([asarray(v) for v in out], 0); s = r.shape[1:]; r = r.reshape((*rest, *s)); n = len(rest); return r.transpose((*range(axis), *range(n, n + len(s)), *range(axis, n)))
def apply_over_axes(func, a, axes):
    v = asarray(a); n = v.ndim
    for ax in ([axes] if np.ndim(axes) == 0 else axes):
        ax = ax + n if ax < 0 else ax; r = asarray(func(v, ax)); v = r if r.ndim == n else expand_dims(r, ax)
        if v.ndim != n: raise ValueError('function is not returning an array of the correct shape')
    return v
def ndenumerate(a, compressed=True):
    a = asarray(a); m = getmaskarray(a)
    for i in np.ndindex(*a.shape):
        if not bool(m[i]): yield i, a._data[i]
        elif not compressed: yield i, masked


# ---------------------------------------------------------------- rows, columns and runs
def mask_rowcols(a, axis=None):
    a = asarray(a)
    if a.ndim != 2: raise NotImplementedError('mask_rowcols works for 2D arrays only.')
    m = a._mask
    if m is nomask or not bool(m.any()): return a
    r, c = m.any(axis=1), m.any(axis=0); n = m
    if axis in (None, 0): n = np.logical_or(n, r.reshape(-1, 1))
    if axis in (None, 1, -1): n = np.logical_or(n, c.reshape(1, -1))
    return _made(a._data.copy(), n, a._fill, a._hard)
def mask_rows(a, axis=None): return mask_rowcols(a, 0)
def mask_cols(a, axis=None): return mask_rowcols(a, 1)
def compress_nd(x, axis=None):
    x = asarray(x); m = x._mask; axes = tuple(range(x.ndim)) if axis is None else tuple(v % x.ndim for v in (axis if isinstance(axis, (tuple, list)) else (axis,)))
    if m is nomask or not bool(m.any()): return x._data
    if bool(m.all()): return np.zeros(0)
    d = x._data
    for ax in axes: d = np.take(d, np.flatnonzero(np.logical_not(m.any(axis=tuple(i for i in range(x.ndim) if i != ax)))), axis=ax)
    return d
def compress_rowcols(x, axis=None):
    if np.ndim(getdata(x)) != 2: raise NotImplementedError('compress_rowcols works for 2D arrays only.')
    return compress_nd(x, axis)
def compress_rows(a): return compress_rowcols(a, 0)
def compress_cols(a): return compress_rowcols(a, 1)
def _runs(m):
    """Slices over the stretches of True"""
    m = np.asarray(m).astype('int64'); e = np.flatnonzero(np.diff(np.concatenate([np.zeros(1, dtype='int64'), m, np.zeros(1, dtype='int64')]))).tolist(); return [slice(a, b, None) for a, b in zip(e[::2], e[1::2])]
def clump_masked(a): m = getmask(a); return [] if m is nomask else _runs(m.reshape(-1))
def clump_unmasked(a): m = getmask(a); return [slice(0, np.size(getdata(a)))] if m is nomask else _runs(np.logical_not(m.reshape(-1)))
flatnotmasked_contiguous = clump_unmasked
def flatnotmasked_edges(a):
    m = getmask(a)
    if m is nomask or not bool(m.any()): return np.asarray([0, np.size(getdata(a)) - 1])
    k = np.flatnonzero(np.logical_not(m)); return np.asarray([int(k[0]), int(k[-1])]) if k.size else None
def notmasked_contiguous(a, axis=None):
    a = asarray(a)
    if a.ndim > 2: raise NotImplementedError('Currently limited to at most 2D array.')
    if axis is None or a.ndim == 1: return flatnotmasked_contiguous(a)
    b = a if axis % 2 else a.T; return [flatnotmasked_contiguous(b[i]) for i in range(b.shape[0])]
def notmasked_edges(a, axis=None):
    a = asarray(a)
    if axis is None or a.ndim == 1: return flatnotmasked_edges(a)
    m = getmaskarray(a); i = [MaskedArray(np.asarray(x), m) for x in np.indices(a.shape)]; return [tuple(x.min(axis).compressed() for x in i), tuple(x.max(axis).compressed() for x in i)]


# ---------------------------------------------------------------- sets: all masked values count as one
def unique(ar1, return_index=False, return_inverse=False):
    a = asarray(ar1).ravel(); m = getmaskarray(a); k, h = np.flatnonzero(np.logical_not(m)), np.flatnonzero(m); u, i, v = np.unique(a._data[k], return_index=True, return_inverse=True); any_ = h.size > 0
    d = np.concatenate([u, a._data[h[:1]]]) if any_ else u; r = _made(d, np.concatenate([np.zeros(u.size, dtype='bool'), np.ones(1, dtype='bool')]) if any_ else nomask if a._mask is nomask else np.zeros(u.size, dtype='bool'), a._fill); out = [r]
    if return_index: out.append(np.concatenate([k[i], h[:1]]))
    if return_inverse: w = np.full(a.size, u.size, dtype='int64'); w[k] = v; out.append(w.reshape(np.shape(getdata(ar1))))
    return tuple(out) if len(out) > 1 else r
def _set(a, b, unique_): return (asarray(a).ravel(), asarray(b).ravel()) if unique_ else (unique(a), unique(b))
def _again(a): """Sorted, with a flag for every value equal to the next"""; s = a.copy(); s.sort(); m = getmaskarray(s); return s, np.logical_and(np.equal(m[1:], m[:-1]), np.logical_or(m[1:], np.equal(s._data[1:], s._data[:-1])))
def intersect1d(ar1, ar2, assume_unique=False): s, e = _again(concatenate(_set(ar1, ar2, assume_unique))); return s[:-1][e]
def setxor1d(ar1, ar2, assume_unique=False): s, e = _again(concatenate(_set(ar1, ar2, assume_unique))); f = np.ones(1, dtype='bool'); n = np.concatenate([f, np.logical_not(e), f]); return s[np.logical_and(n[1:], n[:-1])] if s.size else s
def in1d(ar1, ar2, assume_unique=False, invert=False):
    a, b = asarray(ar1).ravel(), asarray(ar2).ravel(); m, n = getmaskarray(a), getmaskarray(b); r = np.isin(a._data, b._data[np.logical_not(n)]) if b.size else np.zeros(a.size, dtype='bool'); r = np.where(m, bool(n.any()), r).astype('bool'); r = np.logical_not(r) if invert else r; return _made(r, m if a._mask is not nomask else nomask)
def isin(element, test_elements, assume_unique=False, invert=False): return in1d(element, test_elements, assume_unique, invert).reshape(np.shape(getdata(element)))
def union1d(ar1, ar2): return unique(concatenate([asarray(ar1).ravel(), asarray(ar2).ravel()]))
def setdiff1d(ar1, ar2, assume_unique=False): a = asarray(ar1).ravel() if assume_unique else unique(ar1); return a[in1d(a, ar2, invert=True)._data]


# ---------------------------------------------------------------- np.r_ for masked arrays; arrays with fields
class _MR:
    def __getitem__(self, key):
        key = key if isinstance(key, tuple) else (key,); d = np.r_[tuple(getdata(k) if hasattr(k, 'dtype') or isinstance(k, (list, tuple)) else k for k in key)]
        if _b.all(getmask(k) is nomask for k in key): return _made(d, nomask)
        return _made(d, np.r_[tuple(k if isinstance(k, str) else np.zeros(np.r_[k].shape, dtype='bool') if isinstance(k, slice) else getmaskarray(k) if np.ndim(getdata(k)) else np.atleast_1d(getmaskarray(k)) for k in key)].astype('bool'))
    def __len__(self): return 0
mr_ = _MR()
def _fields(name):
    def f(*a, **k): raise NotImplementedError(f'{name}: arrays with named fields do not exist in vectorphile')
    f.__name__ = name; return f
fromflex, flatten_structured_array = _fields('fromflex'), _fields('flatten_structured_array')
class mvoid(MaskedArray):
    """A row of an array with named fields, which vectorphile does not have"""
    def __init__(self, *a, **k): _fields('mvoid')()


import sys as _sys  # noqa: E402
core = extras = _sys.modules[__name__]
np._complex._masked = (MaskedArray, MaskedConstant), core
_sys.modules['vectorphile.numpy.ma'] = core; np.ma = core
