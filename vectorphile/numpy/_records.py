"""NumPy's structured arrays (records with named fields), np.recarray and np.lib.recfunctions.

A structured array keeps one native array per field (a column), all with the array's shape in front; a field of a
structured type is itself a structured array, a field with a sub-shape a column with more axes.
"""
import sys as _sys

_np = _sys.modules[__package__]


def _is_struct_spec(spec):
    if isinstance(spec, StructDtype):
        return True
    if isinstance(spec, list):
        return bool(spec) and all(isinstance(f, tuple) and len(f) in (2, 3) for f in spec)
    if isinstance(spec, dict):
        return 'names' in spec and 'formats' in spec or bool(spec) and all(isinstance(v, tuple) for v in spec.values())
    return isinstance(spec, str) and ',' in spec and '[' not in spec.split(',')[0]


class StructDtype(_np.dtype):
    """The dtype of a structured array: field names, each with its own dtype (and an optional sub-shape)."""
    __slots__ = ('names', '_types', '_shapes', '_titles', '_rec')

    def __init__(self, spec=None, align=False, copy=False):
        names, types, shapes, titles = [], [], [], {}
        if isinstance(spec, StructDtype):
            names, types, shapes, titles = list(spec.names), list(spec._types), list(spec._shapes), dict(spec._titles)
        else:
            if isinstance(spec, str):
                spec = [(f'f{i}', part.strip()) for i, part in enumerate(spec.split(','))]
            elif isinstance(spec, dict):
                if 'names' in spec:
                    spec = list(zip(spec['names'], spec['formats']))
                else:
                    spec = [(k, v[0]) for k, v in sorted(spec.items(), key=lambda kv: kv[1][1] if len(kv[1]) > 1 else 0)]
            for f in spec:
                name, fmt = f[0], f[1]
                if isinstance(name, tuple):
                    titles[name[1]] = name[0]
                    name = name[1]
                if not isinstance(name, str):
                    raise TypeError('field names must be strings')
                if name in names:
                    raise ValueError(f"field '{name}' occurs more than once")
                shape = ()
                if len(f) == 3:
                    shape = (f[2],) if isinstance(f[2], int) else tuple(f[2])
                if isinstance(fmt, tuple) and len(fmt) == 2 and not _is_struct_spec(list(fmt)):
                    fmt, shape = fmt[0], ((fmt[1],) if isinstance(fmt[1], int) else tuple(fmt[1]))
                if isinstance(fmt, str) and fmt[:1] == '(' and ')' in fmt:
                    inner, fmt = fmt[1:fmt.index(')')], fmt[fmt.index(')') + 1:]
                    shape = tuple(int(v) for v in inner.split(',') if v.strip())
                if isinstance(fmt, str) and fmt[:1].isdigit() and not fmt.isdigit():
                    k = 0
                    while fmt[k].isdigit():
                        k += 1
                    n, fmt = int(fmt[:k]), fmt[k:]
                    shape = (n,) if n != 1 else ()
                names.append(name)
                types.append((fmt, _np.dtype(fmt)))
                shapes.append(shape)
        self.names, self._types, self._shapes, self._titles = tuple(names), types, shapes, titles
        self.name = 'void' + str(8 * self.itemsize)
        self._rec = False

    kind = property(lambda self: 'V')
    char = property(lambda self: 'V')
    type = property(lambda self: record if self._rec else void)
    str = property(lambda self: '|V' + str(self.itemsize))
    fields = property(lambda self: {n: (self._types[i][1], self._offset(i)) for i, n in enumerate(self.names)})
    descr = property(lambda self: [(n,) + self._fmt(i) for i, n in enumerate(self.names)])
    isbuiltin, hasobject, shape, ndim, subdtype, metadata, isnative, alignment = 0, False, (), 0, None, None, True, 1

    def _width(self, i):
        fmt, dt = self._types[i]
        w = dt.itemsize
        if dt.kind == 'U' and isinstance(fmt, str):
            digits = ''.join(c for c in fmt if c.isdigit())
            w = (4 if 'U' in fmt else 1) * int(digits or 1)
        n = 1
        for s in self._shapes[i]:
            n *= s
        return w * n

    def _offset(self, i): return sum(self._width(k) for k in range(i))
    itemsize = property(lambda self: sum(self._width(k) for k in range(len(self.names))))

    def _fmt(self, i):
        fmt, dt = self._types[i]
        if isinstance(dt, StructDtype):
            s = dt.descr
        elif dt.kind == 'U' and isinstance(fmt, str):
            s = fmt if fmt[:1] in '<>|' else ('<' if 'U' in fmt else '|') + fmt
        else:
            s = dt.str
        return (s, self._shapes[i]) if self._shapes[i] else (s,)

    def __len__(self): return len(self.names)

    def __getitem__(self, key):
        if isinstance(key, list):
            return StructDtype([(n,) + self._raw(self.names.index(n)) for n in key])
        i = key if isinstance(key, int) else self._index(key)
        return self._types[i][1]

    def _raw(self, i): return (self._types[i][0], self._shapes[i]) if self._shapes[i] else (self._types[i][0],)
    def _spec(self): return [(n,) + self._raw(i) for i, n in enumerate(self.names)]

    def _index(self, name):
        try:
            return self.names.index(name)
        except ValueError:
            raise KeyError(f'Field named {name!r} not found.') from None

    def __eq__(self, other):
        if not _is_struct_spec(other):
            return False
        o = other if isinstance(other, StructDtype) else StructDtype(other)
        return self.names == o.names and [t[1] for t in self._types] == [t[1] for t in o._types] and self._shapes == o._shapes

    def __ne__(self, other): return not self == other
    def __hash__(self): return hash((self.names, tuple(str(t[1]) for t in self._types)))
    def __repr__(self): return ('dtype((numpy.record, {}))' if self._rec else 'dtype({})').format(self.descr)
    __str__ = lambda self: str(self.descr)


def _leading(obj):
    """(shape, flat records) of nested lists; tuples and scalars are records."""
    shape, x = [], obj
    while isinstance(x, list):
        shape.append(len(x))
        if not x:
            break
        x = x[0]
    flat = [obj]
    for _ in shape:
        flat = [v for sub in flat for v in sub]
    return tuple(shape), flat


def _column(values, fmt, dt, lead, sub):
    if isinstance(dt, StructDtype):
        return make(values if lead else values[0], dt) if not sub else make([list(v) for v in values], dt).reshape(lead + sub)
    col = _np.array(values, dtype=dt) if values else _np.zeros((0,) + sub, dt)
    return col.reshape(lead + sub)


def make(obj, spec):
    """np.array(obj, dtype=spec) for a structured dtype."""
    dt = spec if isinstance(spec, StructDtype) else StructDtype(spec)
    if isinstance(obj, StructuredArray):
        return obj.astype(dt)
    if isinstance(obj, void):
        obj = obj.item()
    if hasattr(obj, 'tolist') and not isinstance(obj, (list, tuple)):
        obj = obj.tolist()
    lead, flat = _leading(obj)
    cols = {}
    for i, name in enumerate(dt.names):
        vals = [(r[i] if isinstance(r, (tuple, void)) else r) for r in flat]
        vals = [v.item() if isinstance(v, void) else v for v in vals]
        cols[name] = _column(vals, dt._types[i][0], dt._types[i][1], lead, dt._shapes[i])
    return StructuredArray(cols, dt, lead)


def filled(shape, spec, value=None, ones=False):
    dt = spec if isinstance(spec, StructDtype) else StructDtype(spec)
    shape = _np._shape(shape)
    cols = {}
    for i, name in enumerate(dt.names):
        fdt, sub = dt._types[i][1], dt._shapes[i]
        if isinstance(fdt, StructDtype):
            cols[name] = filled(shape + sub, fdt, None, ones)
        elif fdt.kind in 'UO':
            cols[name] = _np.ObjectArray(['' if fdt.kind == 'U' else (1 if ones else 0)] * _prod(shape + sub), shape + sub, fdt.kind)
        else:
            cols[name] = (_np.ones if ones else _np.zeros)(shape + sub, fdt)
    out = StructuredArray(cols, dt, shape)
    if value is not None:
        out[...] = value
    return out


def _setall(col, value):
    """col[...] = value, also for text and object columns."""
    if isinstance(col, _np.ObjectArray):
        n = col.size
        vals = value.reshape(-1).tolist() if hasattr(value, 'reshape') else (list(value) if isinstance(value, (list, tuple)) else [value] * n)
        if len(vals) != n:
            raise ValueError(f'could not broadcast {len(vals)} values into a field of {n}')
        col._v[:] = vals
    else:
        col[...] = value


def _prod(shape):
    n = 1
    for s in shape:
        n *= s
    return n


class void:
    """One record of a structured array: indexed by field name or position; it writes through to the array it came from."""
    __slots__ = ('_arr', '_idx')

    def __init__(self, arr, idx=()):
        object.__setattr__(self, '_arr', arr)
        object.__setattr__(self, '_idx', idx)

    dtype = property(lambda self: self._arr.dtype)
    shape, ndim, size = (), 0, 1

    def _get(self, name):
        v = self._arr._cols[name][self._idx]
        return v

    def __getitem__(self, key):
        if isinstance(key, str):
            return self._get(self.dtype.names[self.dtype._index(key)])
        if isinstance(key, list):
            return void(self._arr[key], self._idx)
        if isinstance(key, slice):
            return tuple(self._get(n) for n in self.dtype.names[key])
        return self._get(self.dtype.names[key])

    def __setitem__(self, key, value):
        name = key if isinstance(key, str) else self.dtype.names[key]
        self.dtype._index(name)
        self._arr._cols[name][self._idx] = value

    def __len__(self): return len(self.dtype.names)
    def __iter__(self): return (self._get(n) for n in self.dtype.names)

    def item(self):
        return tuple(v.item() if isinstance(v, void) else (v.tolist() if hasattr(v, 'tolist') else v) for v in self)

    tolist = item

    def __eq__(self, other):
        if isinstance(other, void):
            other = other.item()
        return isinstance(other, tuple) and self.item() == other

    def __ne__(self, other): return not self == other
    def __hash__(self): return hash(self.item())
    def __repr__(self): return f'np.void({self.item()!r}, dtype={self.dtype.descr})'
    def __str__(self): return str(self.item())
    def copy(self): return self._arr[self._idx if isinstance(self._idx, tuple) else (self._idx,)].copy()[()] if False else void(make(self.item(), self.dtype))


class record(void):
    """A record whose fields are also attributes (np.record)."""
    __slots__ = ()

    def __getattr__(self, name):
        if name.startswith('_'):
            raise AttributeError(name)
        try:
            return self[name]
        except KeyError:
            raise AttributeError(f"'record' object has no attribute '{name}'") from None

    def __setattr__(self, name, value):
        if name in self.dtype.names:
            self[name] = value
        else:
            object.__setattr__(self, name, value)


class StructuredArray:
    """An array of records: arr['field'] is a column (writes go through), arr[i] one record."""
    __array_priority__ = 1500
    _record = void

    def __init__(self, cols, dtype, shape):
        self._cols, self._dt, self._shape = cols, dtype, tuple(shape)

    dtype = property(lambda self: self._dt)
    shape = property(lambda self: self._shape)
    ndim = property(lambda self: len(self._shape))
    size = property(lambda self: _prod(self._shape))
    itemsize = property(lambda self: self._dt.itemsize)
    nbytes = property(lambda self: self._dt.itemsize * self.size)
    T = property(lambda self: self)

    def _new(self, cols, shape, dtype=None): return type(self)(cols, dtype or self._dt, shape)

    def _map(self, fn, shape_of=None):
        cols = {n: fn(c) for n, c in self._cols.items()}
        if shape_of is None:
            first = next(iter(cols.values())) if cols else None
            k = len(self._dt._shapes[0]) if cols else 0
            shape = tuple(first.shape)[:len(first.shape) - k] if first is not None else self._shape
        else:
            shape = shape_of
        return self._new(cols, shape)

    def __len__(self):
        if not self._shape:
            raise TypeError('len() of unsized object')
        return self._shape[0]

    def __iter__(self): return (self[i] for i in range(len(self)))

    def __getitem__(self, key):
        if isinstance(key, str):
            return self._cols[self._dt.names[self._dt._index(key)]]
        if isinstance(key, list) and key and all(isinstance(k, str) for k in key):
            return self._new({k: self._cols[k] for k in key}, self._shape, self._dt[key])
        if key is Ellipsis or (isinstance(key, tuple) and key == ()):
            return self if self._shape else self._record(self, ())
        probe = _np.zeros(self._shape, 'int8')[key] if self._shape else None
        if probe is not None and not (hasattr(probe, 'shape') and tuple(probe.shape) != ()) and not isinstance(key, (slice, list)) \
                and not hasattr(key, 'shape'):
            return self._record(self, key)
        return self._new({n: c[key] for n, c in self._cols.items()}, tuple(probe.shape))

    def __setitem__(self, key, value):
        if isinstance(key, str):
            _setall(self._cols[self._dt.names[self._dt._index(key)]], value)
            return
        if isinstance(key, list) and key and all(isinstance(k, str) for k in key):
            sub = self[key]
            sub[...] = value
            return
        names = self._dt.names
        if isinstance(value, StructuredArray):
            if len(value._dt.names) != len(names):
                raise ValueError('structures must have the same number of fields')
            for n, m in zip(names, value._dt.names):
                self._cols[n][key] = value._cols[m]
            return
        if isinstance(value, void):
            value = value.item()
        if isinstance(value, tuple):
            if len(value) != len(names):
                raise ValueError(f'could not assign tuple of length {len(value)} to structure with {len(names)} fields.')
            for n, v in zip(names, value):
                self._cols[n][key] = v
            return
        if isinstance(value, list):
            value = make(value, self._dt)
            for n in names:
                self._cols[n][key] = value._cols[n]
            return
        for n in names:
            self._cols[n][key] = value

    def tolist(self):
        if not self._shape:
            return self._record(self, ()).item()
        flat = self.reshape(-1)
        cols = [flat._cols[n] for n in self._dt.names]
        lists = [c.tolist() for c in cols]
        rows = [tuple(tuple(v) if isinstance(v, list) and isinstance(self._dt._types[j][1], StructDtype) is False and False else v
                      for j, v in enumerate(r)) for r in zip(*lists)] if lists else [() for _ in range(flat._shape[0])]
        for s in reversed(self._shape[1:]):
            rows = [rows[i:i + s] for i in range(0, len(rows), s)]
        return rows

    def item(self, *args):
        return self.reshape(-1)[args[0] if args else 0].item() if self._shape else self._record(self, ()).item()

    def copy(self, order='C'): return self._new({n: c.copy() for n, c in self._cols.items()}, self._shape)
    __copy__ = copy
    def __deepcopy__(self, memo): return self.copy()

    def reshape(self, *shape, **kw):
        shape = shape[0] if len(shape) == 1 and not isinstance(shape[0], int) else shape
        shape = tuple(_np.zeros(self._shape, 'int8').reshape(shape).shape)
        return self._new({n: c.reshape(shape + tuple(c.shape)[len(self._shape):]) for n, c in self._cols.items()}, shape)

    def ravel(self, order='C'): return self.reshape(-1)
    def flatten(self, order='C'): return self.reshape(-1).copy()
    def squeeze(self, axis=None): return self.reshape(tuple(s for s in self._shape if s != 1))
    def take(self, idx, axis=None): return (self.reshape(-1) if axis is None else self)[_np.asarray(idx)]
    def repeat(self, n, axis=None):
        flat = self.reshape(-1) if axis is None else self
        return flat[_np.repeat(_np.arange(flat._shape[0]), n)]

    def fill(self, value): self[...] = value

    def astype(self, dt, copy=True):
        if not _is_struct_spec(dt):
            raise TypeError('a structured array can only be cast to another structured dtype')
        dt = dt if isinstance(dt, StructDtype) else StructDtype(dt)
        if len(dt.names) != len(self._dt.names):
            raise TypeError('Cannot cast array data between structures with a different number of fields')
        cols = {}
        for i, (new, old) in enumerate(zip(dt.names, self._dt.names)):
            c = self._cols[old]
            cols[new] = c.astype(dt._types[i][1]) if dt._types[i][1] != self._dt._types[i][1] else (c.copy() if copy else c)
        return self._new(cols, self._shape, dt)

    def view(self, kind=None, type=None):
        kind = type if type is not None else kind
        if kind is recarray or kind is StructuredArray or kind is _np.ndarray:
            cls = recarray if kind is recarray else StructuredArray
            return cls(self._cols, self._dt, self._shape)
        if _is_struct_spec(kind):
            return self.astype(kind, copy=False)
        raise TypeError('only views as np.recarray, np.ndarray or another structured dtype with as many fields are supported')

    def _keys(self, order):
        names = [order] if isinstance(order, str) else list(order or self._dt.names)
        for n in names:
            self._dt._index(n)
        return names + [n for n in self._dt.names if n not in names]

    def argsort(self, axis=-1, kind=None, order=None):
        if self.ndim != 1:
            raise ValueError('argsort of a structured array needs one dimension')
        names = self._keys(order)
        lists = [self._cols[n].tolist() for n in names]
        return _np.array(sorted(range(self._shape[0]), key=lambda i: tuple(_k(c[i]) for c in lists)), dtype='int64')

    def sort(self, axis=-1, kind=None, order=None):
        idx = self.argsort(order=order)
        for n, c in self._cols.items():
            _setall(c, c[idx])

    def __eq__(self, other):
        if isinstance(other, (tuple, void)):
            other = make(other.item() if isinstance(other, void) else other, self._dt)
        if not isinstance(other, StructuredArray) or len(other._dt.names) != len(self._dt.names):
            return False
        out = None
        for n, m in zip(self._dt.names, other._dt.names):
            e = self._cols[n] == other._cols[m]
            k = len(self._dt._shapes[self._dt.names.index(n)])
            for _ in range(k):
                e = e.all(axis=-1)
            out = e if out is None else out & e
        return out

    def __ne__(self, other):
        e = self == other
        return True if e is False else ~e

    __hash__ = None

    def __repr__(self):
        body = repr(self.tolist()) if self._shape else repr(self.tolist())
        return f'{"rec.array" if isinstance(self, recarray) else "array"}({body}, dtype={self._dt.descr})'

    __str__ = lambda self: str(self.tolist())


def _k(v): return tuple(v) if isinstance(v, list) else v


class recarray(StructuredArray):
    """np.recarray: a structured array whose fields are also attributes."""
    _record = record

    def __new__(cls, *args, **kw):
        if len(args) == 3 and isinstance(args[0], dict):
            return object.__new__(cls)
        shape = args[0] if args else kw.get('shape')
        dtype = kw.get('dtype', args[1] if len(args) > 1 else None)
        if dtype is None:
            dtype = list(zip(kw['names'] if not isinstance(kw['names'], str) else kw['names'].replace(',', ' ').split(),
                             kw['formats'] if not isinstance(kw['formats'], str) else kw['formats'].split(',')))
        base = filled(shape, dtype)
        self = object.__new__(cls)
        StructuredArray.__init__(self, base._cols, base._dt, base._shape)
        return self

    def __init__(self, *args, **kw):
        if len(args) == 3 and isinstance(args[0], dict):
            StructuredArray.__init__(self, *args)

    def __getattr__(self, name):
        if name.startswith('_'):
            raise AttributeError(name)
        cols = object.__getattribute__(self, '_cols')
        if name in cols:
            return cols[name]
        raise AttributeError(f"recarray has no attribute '{name}'")

    def __setattr__(self, name, value):
        if not name.startswith('_') and name in self.__dict__.get('_cols', {}):
            _setall(self._cols[name], value)
        else:
            object.__setattr__(self, name, value)

    def field(self, attr, val=None):
        name = self._dt.names[attr] if isinstance(attr, int) else attr
        if val is None:
            return self._cols[name]
        _setall(self._cols[name], val)


# ----------------------------------------------------------------------------- np.rec

def _names(names, n):
    if names is None:
        return [f'f{i}' for i in range(n)]
    return names.replace(',', ' ').split() if isinstance(names, str) else list(names)


def fromarrays(arrayList, dtype=None, shape=None, formats=None, names=None, titles=None, aligned=False, byteorder=None):
    arrs = [_np.asarray(a) for a in arrayList]
    if dtype is None:
        fmts = formats.split(',') if isinstance(formats, str) else formats
        nm = _names(names, len(arrs))
        dtype = [(n, (fmts[i].strip() if fmts else a.dtype)) + ((tuple(a.shape[len(arrs[0].shape if shape is None else _np._shape(shape)):]),)
                                                               if a.ndim > len(arrs[0].shape if shape is None else _np._shape(shape)) else ())
                 for i, (n, a) in enumerate(zip(nm, arrs))]
    dt = StructDtype(dtype)
    lead = tuple(arrs[0].shape)[:len(arrs[0].shape) - len(dt._shapes[0])] if shape is None else _np._shape(shape)
    cols = {}
    for i, (n, a) in enumerate(zip(dt.names, arrs)):
        fdt = dt._types[i][1]
        if tuple(a.shape)[:len(lead)] != lead:
            raise ValueError(f'array-shape mismatch in array {i} ("{n}")')
        cols[n] = a.astype(fdt) if not isinstance(fdt, StructDtype) and a.dtype != fdt else a.copy()
    return recarray(cols, dt, lead)


def fromrecords(recList, dtype=None, shape=None, formats=None, names=None, titles=None, aligned=False, byteorder=None):
    rows = recList.tolist() if hasattr(recList, 'tolist') else [tuple(r) for r in recList]
    if dtype is None and formats is None:
        cols = [_np.array([r[i] for r in rows]) for i in range(len(rows[0]))]
        return fromarrays(cols, names=names)
    if dtype is None:
        fmts = formats.split(',') if isinstance(formats, str) else formats
        dtype = list(zip(_names(names, len(fmts)), [f.strip() if isinstance(f, str) else f for f in fmts]))
    base = make([tuple(r) for r in rows], dtype)
    return recarray(base._cols, base._dt, base._shape)


def rec_array(obj, dtype=None, shape=None, offset=0, strides=None, formats=None, names=None, titles=None, aligned=False, byteorder=None, copy=True):
    if isinstance(obj, StructuredArray):
        out = obj.copy() if copy else obj
        return recarray(out._cols, out._dt, out._shape)
    if obj is None:
        return recarray(shape, dtype=dtype if dtype is not None else list(zip(_names(names, 0), formats.split(','))))
    if isinstance(obj, (list, tuple)) and obj and isinstance(obj[0], (list, tuple)) and (dtype is not None or formats is not None or isinstance(obj[0], tuple)):
        return fromrecords(obj, dtype=dtype, formats=formats, names=names)
    if isinstance(obj, (list, tuple)):
        return fromarrays(obj, dtype=dtype, formats=formats, names=names)
    raise ValueError('Unknown input type')


class _Rec:
    """np.rec: record arrays."""
    recarray, record, fromarrays, fromrecords = recarray, record, staticmethod(fromarrays), staticmethod(fromrecords)
    array = staticmethod(rec_array)

    @staticmethod
    def format_parser(formats, names, titles, aligned=False, byteorder=None):
        fmts = formats.split(',') if isinstance(formats, str) else list(formats)
        class _P: dtype = StructDtype(list(zip(_names(names, len(fmts)), [f.strip() if isinstance(f, str) else f for f in fmts])))
        return _P()


rec = _Rec()


# ----------------------------------------------------------------------------- np.lib.recfunctions

class _RecFunctions:
    """np.lib.recfunctions: helpers for adding, dropping, renaming and converting fields."""

    @staticmethod
    def get_names(adtype): return tuple(n if not isinstance(t[1], StructDtype) else (n, _RecFunctions.get_names(t[1])) for n, t in zip(adtype.names, adtype._types))

    @staticmethod
    def get_names_flat(adtype):
        out = []
        for n, t in zip(adtype.names, adtype._types):
            out.append(n)
            if isinstance(t[1], StructDtype):
                out.extend(_RecFunctions.get_names_flat(t[1]))
        return tuple(out)

    @staticmethod
    def append_fields(base, names, data, dtypes=None, fill_value=-1, usemask=False, asrecarray=False):
        names = [names] if isinstance(names, str) else list(names)
        data = [data] if isinstance(names, list) and len(names) == 1 and not (isinstance(data, (list, tuple)) and len(data) == 1 and hasattr(data[0], '__len__') and not isinstance(data[0], str)) else list(data)
        dtypes = [dtypes] * len(names) if dtypes is not None and not isinstance(dtypes, (list, tuple)) else dtypes
        cols, spec = dict(base._cols), base._dt._spec()
        for i, (n, d) in enumerate(zip(names, data)):
            a = _np.asarray(d, dtype=dtypes[i] if dtypes else None)
            if tuple(a.shape)[:1] != base.shape[:1]:
                raise ValueError('the new field must have as many rows as the array')
            cols[n] = a
            spec.append((n, a.dtype) + ((tuple(a.shape[base.ndim:]),) if a.ndim > base.ndim else ()))
        return (recarray if asrecarray or isinstance(base, recarray) else StructuredArray)(cols, StructDtype(spec), base.shape)

    rec_append_fields = staticmethod(lambda base, names, data, dtypes=None: _RecFunctions.append_fields(base, names, data, dtypes, asrecarray=True))

    @staticmethod
    def drop_fields(base, drop_names, usemask=True, asrecarray=False):
        drop = {drop_names} if isinstance(drop_names, str) else set(drop_names)
        keep = [n for n in base.dtype.names if n not in drop]
        out = base[keep].copy()
        return recarray(out._cols, out._dt, out._shape) if asrecarray else StructuredArray(out._cols, out._dt, out._shape)

    rec_drop_fields = staticmethod(lambda base, drop_names: _RecFunctions.drop_fields(base, drop_names, asrecarray=True))

    @staticmethod
    def rename_fields(base, namemapper):
        spec = [(namemapper.get(n, n),) + base.dtype._raw(i) for i, n in enumerate(base.dtype.names)]
        return type(base)({namemapper.get(n, n): c for n, c in base._cols.items()}, StructDtype(spec), base.shape)

    @staticmethod
    def structured_to_unstructured(arr, dtype=None, copy=False, casting='unsafe'):
        cols = []
        for i, n in enumerate(arr.dtype.names):
            c = arr._cols[n]
            c = _RecFunctions.structured_to_unstructured(c) if isinstance(c, StructuredArray) else c
            cols.append(c.reshape(tuple(arr.shape) + (-1,)))
        out = _np.concatenate(cols, axis=-1) if cols else _np.zeros(tuple(arr.shape) + (0,))
        return out.astype(dtype) if dtype is not None else out

    @staticmethod
    def unstructured_to_structured(arr, dtype=None, names=None, align=False, copy=False, casting='unsafe'):
        a = _np.asarray(arr)
        if dtype is None:
            dtype = [(n, a.dtype) for n in (names or [f'f{i}' for i in range(a.shape[-1])])]
        dt = StructDtype(dtype)
        cols, k = {}, 0
        for i, n in enumerate(dt.names):
            w = _prod(dt._shapes[i])
            part = a[..., k:k + w]
            cols[n] = part.reshape(tuple(a.shape[:-1]) + dt._shapes[i]).astype(dt._types[i][1])
            k += w
        if k != a.shape[-1]:
            raise ValueError('The length of the last dimension of arr must be equal to the number of fields in dtype')
        return StructuredArray(cols, dt, tuple(a.shape[:-1]))

    @staticmethod
    def stack_arrays(arrays, defaults=None, usemask=False, asrecarray=False, autoconvert=False):
        arrays = [arrays] if isinstance(arrays, StructuredArray) else list(arrays)
        return concatenate(None, arrays)

    @staticmethod
    def merge_arrays(seqarrays, fill_value=-1, flatten=False, usemask=False, asrecarray=False):
        cols, spec = {}, []
        for k, a in enumerate(seqarrays):
            if isinstance(a, StructuredArray):
                for i, n in enumerate(a.dtype.names):
                    cols[n] = a._cols[n]
                    spec.append((n,) + a.dtype._raw(i))
            else:
                a = _np.asarray(a)
                cols[f'f{k}'] = a
                spec.append((f'f{k}', a.dtype))
        first = next(iter(cols.values()))
        return (recarray if asrecarray else StructuredArray)(cols, StructDtype(spec), (first.shape[0],))

    @staticmethod
    def repack_fields(a, align=False, recurse=False): return a

    @staticmethod
    def require_fields(array, required_dtype):
        dt = StructDtype(required_dtype)
        out = filled(array.shape, dt)
        for n in dt.names:
            if n in array.dtype.names:
                out[n] = array[n]
        return out

    @staticmethod
    def apply_along_fields(func, arr):
        return func(_RecFunctions.structured_to_unstructured(arr), axis=-1)

    @staticmethod
    def assign_fields_by_name(dst, src, zero_unassigned=True):
        for n in dst.dtype.names:
            if n in src.dtype.names:
                dst[n] = src[n]
            elif zero_unassigned:
                dst[n] = 0

    @staticmethod
    def join_by(key, r1, r2, jointype='inner', r1postfix='1', r2postfix='2', defaults=None, usemask=True, asrecarray=False):
        keys = [key] if isinstance(key, str) else list(key)
        k1 = list(zip(*[r1[k].tolist() for k in keys]))
        k2 = {}
        for j, kv in enumerate(zip(*[r2[k].tolist() for k in keys])):
            k2.setdefault(kv, []).append(j)
        pairs = sorted(((kv, i, j) for i, kv in enumerate(k1) for j in k2.get(kv, [])), key=lambda t: t[0])
        i1 = _np.array([p[1] for p in pairs], dtype='int64')
        i2 = _np.array([p[2] for p in pairs], dtype='int64')
        cols, spec = {}, []
        for i, n in enumerate(r1.dtype.names):
            nm = n if n in keys or n not in r2.dtype.names else n + r1postfix
            cols[nm] = r1._cols[n][i1]
            spec.append((nm,) + r1.dtype._raw(i))
        for i, n in enumerate(r2.dtype.names):
            if n in keys:
                continue
            nm = n if n not in r1.dtype.names else n + r2postfix
            cols[nm] = r2._cols[n][i2]
            spec.append((nm,) + r2.dtype._raw(i))
        return (recarray if asrecarray else StructuredArray)(cols, StructDtype(spec), (len(pairs),))


recfunctions = _RecFunctions()


# ----------------------------------------------------------------------------- NumPy functions on structured arrays

def concatenate(o, arrays, axis=0, **kw):
    first = arrays[0]
    cols = {n: _np.concatenate([a._cols[m] for a, m in zip(arrays, [a.dtype.names[i] for a in arrays])], axis=axis or 0)
            for i, n in enumerate(first.dtype.names)}
    lead = tuple(_np.concatenate([_np.zeros(a.shape, 'int8') for a in arrays], axis=axis or 0).shape)
    return type(first)(cols, first.dtype, lead)


def _sorted(o, a, axis=-1, kind=None, order=None):
    out = a.copy()
    out.sort(order=order)
    return out


def _unique(o, a, return_index=False, return_inverse=False, return_counts=False, **kw):
    flat = a.reshape(-1)
    rows = flat.tolist()
    order = sorted(range(len(rows)), key=lambda i: rows[i])
    firsts, inverse, counts = [], [0] * len(rows), []
    for i in order:
        if firsts and rows[firsts[-1]] == rows[i]:
            counts[-1] += 1
        else:
            firsts.append(i)
            counts.append(1)
        inverse[i] = len(firsts) - 1
    out = (flat[_np.array(firsts, dtype='int64')],)
    if return_index:
        out += (_np.array(firsts, dtype='int64'),)
    if return_inverse:
        out += (_np.array(inverse, dtype='int64'),)
    if return_counts:
        out += (_np.array(counts, dtype='int64'),)
    return out[0] if len(out) == 1 else out


IMPL = {
    'concatenate': concatenate, 'hstack': concatenate, 'sort': _sorted, 'unique': _unique,
    'append': lambda o, a, values, axis=None: concatenate(o, [a.reshape(-1), (values if isinstance(values, StructuredArray) else make(values, a.dtype)).reshape(-1)]),
    'argsort': lambda o, a, axis=-1, kind=None, order=None: a.argsort(order=order),
    'copy': lambda o, a, **kw: a.copy(), 'reshape': lambda o, a, shape, **kw: a.reshape(shape), 'ravel': lambda o, a, **kw: a.reshape(-1),
    'take': lambda o, a, idx, axis=None, **kw: a.take(idx, axis), 'repeat': lambda o, a, n, axis=None: a.repeat(n, axis),
    'squeeze': lambda o, a, axis=None: a.squeeze(axis), 'atleast_1d': lambda o, a: a if a.ndim else a.reshape(1),
    'zeros_like': lambda o, a, dtype=None, **kw: filled(a.shape, dtype or a.dtype), 'empty_like': lambda o, a, dtype=None, **kw: filled(a.shape, dtype or a.dtype),
    'ones_like': lambda o, a, dtype=None, **kw: filled(a.shape, dtype or a.dtype, ones=True),
    'array_equal': lambda o, a, b, **kw: isinstance(b, StructuredArray) and a.shape == b.shape and (a == b) is not False and bool((a == b).all()),
    'delete': lambda o, a, obj, axis=None: a.reshape(-1)[o(_np.arange(a.size), obj)],
    'flip': lambda o, a, axis=None: a.reshape(-1)[::-1].reshape(a.shape) if axis is None else a[::-1],
    'shape': lambda o, a: a.shape, 'ndim': lambda o, a: a.ndim, 'size': lambda o, a, axis=None: a.size,
    'array_repr': lambda o, a, *k, **kw: repr(a), 'array_str': lambda o, a, *k, **kw: str(a), 'result_type': lambda o, *a: a[0].dtype,
    'isin': lambda o, el, test, **kw: _np.array([r in set(make(test, el.dtype).tolist() if not isinstance(test, StructuredArray) else test.tolist())
                                                for r in el.reshape(-1).tolist()], dtype=bool).reshape(el.shape),
}
