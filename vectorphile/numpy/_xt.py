"""How the NumPy layer reaches its extension arrays: dates (_datetime), structured arrays (_records) and np.matrix (_matrix).

Native arrays hold numbers only. These three kinds live in Python classes of their own, and this module sends dtype specs,
np.array(...) and the NumPy functions they support to them.
"""
import operator as _op
import sys as _sys

import importlib as _il

DT, ST, MX = (_il.import_module(f'{__package__}.{m}') for m in ('_datetime', '_records', '_matrix'))

_np = _sys.modules[__package__]

TimeArray, StructuredArray, recarray, matrix = DT.TimeArray, ST.StructuredArray, ST.recarray, MX.matrix
ARRAYS = (TimeArray, StructuredArray, matrix)
IMPL = {TimeArray: DT.IMPL, StructuredArray: ST.IMPL, recarray: ST.IMPL}
_TIME_SCALARS = (DT.datetime64, DT.timedelta64)
_TIME_NAMES = frozenset(p + n for p in ('', '<', '>', '=') for n in ('datetime64', 'timedelta64', 'M8', 'm8'))
_OPS = {'add': _op.add, 'subtract': _op.sub, 'multiply': _op.mul, 'divide': _op.truediv, 'true_divide': _op.truediv, 'floor_divide': _op.floordiv,
        'remainder': _op.mod, 'mod': _op.mod, 'equal': _op.eq, 'not_equal': _op.ne, 'less': _op.lt, 'less_equal': _op.le, 'greater': _op.gt,
        'greater_equal': _op.ge, 'negative': _op.neg, 'absolute': abs, 'positive': _op.pos, 'matmul': _op.matmul, 'power': _op.pow}
UFUNC_TYPES = frozenset((TimeArray, StructuredArray, recarray, matrix, DT.datetime64, DT.timedelta64))


def ext_dtype(spec):
    """The dtype class for a datetime/timedelta or structured spec, else None."""
    c = spec.__class__
    if c is str:
        if spec[-1:] == ']' or spec in _TIME_NAMES:
            return DT.TimeDtype if DT.is_time_dtype(spec) else None
        return ST.StructDtype if ',' in spec else None
    if c is list or c is dict:
        return ST.StructDtype if ST._is_struct_spec(spec) else None
    if c is DT.TimeDtype or spec is DT.datetime64 or spec is DT.timedelta64:
        return DT.TimeDtype
    if c is ST.StructDtype:
        return ST.StructDtype
    return None


def filled(shape, dtype, value=None, ones=False):
    if ext_dtype(dtype) is DT.TimeDtype:
        return DT.filled(_np._shape(shape), dtype, 1 if ones and value is None else value)
    return ST.filled(shape, dtype, value, ones)


def astype(a, spec):
    cls = ext_dtype(spec)
    if cls is None:
        return None
    return DT.make(a, spec) if cls is DT.TimeDtype else ST.make(a, spec)


def array(obj, dtype, copy):
    """np.array for the extension kinds: the new array, a 1-tuple holding a plain array to carry on with, or None."""
    t = obj.__class__
    if dtype is not None:
        cls = ext_dtype(dtype)
        if cls is DT.TimeDtype:
            out = DT.make(obj._a if t is matrix else obj, dtype)
            return out.copy() if copy and out is obj else out
        if cls is ST.StructDtype:
            return ST.make(obj, dtype)
    if t is TimeArray:
        return (obj.copy() if copy else obj) if dtype is None else obj.astype(dtype)
    if t is StructuredArray or t is recarray:
        if dtype is not None:
            raise TypeError('a structured array can only be cast to another structured dtype')
        return obj.copy() if copy else obj
    if t is matrix:
        return (obj._a,)
    if t in _TIME_SCALARS:
        return obj._arr() if dtype is None else obj._arr().astype(dtype)
    if t is ST.void or t is ST.record:
        return ST.make(obj.item(), obj.dtype)
    if t is list or t is tuple:
        x = obj
        while (x.__class__ is list or x.__class__ is tuple) and x:
            x = x[0]
        c = x.__class__
        if c in _TIME_SCALARS:
            out = DT.as_time(list(obj) if t is tuple else obj)
            return out if dtype is None else out.astype(dtype)
        if c is TimeArray and obj and obj[0].__class__ is TimeArray:
            out = DT._seq(lambda xs: _np.stack(xs), list(obj))
            return out if dtype is None else out.astype(dtype)
        if c is matrix:
            return (_unmatrix(obj),)
    return None


def _unmatrix(x):
    if x.__class__ is matrix:
        return x._a
    if x.__class__ is list or x.__class__ is tuple:
        return [_unmatrix(v) for v in x]
    return x


def ufunc_call(name, args):
    """An element-wise function given dates, durations, records or matrices."""
    if any(a.__class__ is matrix for a in args):
        if name == 'matmul':
            return MX._wrap(_np.matmul(*[_unmatrix(a) for a in args]))
        return MX._wrap(getattr(_np, name)(*[_unmatrix(a) for a in args]))
    if name in ('maximum', 'minimum', 'fmax', 'fmin'):
        return DT.IMPL[name](getattr(_np, name)._f, *args)
    if name == 'isnat':
        return DT.isnat(args[0])
    if name in ('isfinite',):
        return ~DT.isnat(args[0])
    f = _OPS.get(name)
    if f is None:
        raise TypeError(f"ufunc '{name}' is not supported for dates, durations or structured arrays")
    return f(*args)


# Functions that already work on the extension arrays through the arrays' own methods: they are left unwrapped,
# so plain arrays pay nothing for them.
NATIVE = frozenset(('repeat', 'take', 'reshape', 'ravel', 'squeeze', 'expand_dims', 'delete', 'copy', 'transpose', 'atleast_1d',
                    'atleast_2d', 'shape', 'ndim', 'size', 'min', 'max', 'amin', 'amax', 'argmin', 'argmax', 'ptp', 'count_nonzero',
                    'iscomplexobj', 'isrealobj', 'sum', 'cumsum'))


def install(ns):
    """Put the extension types into the NumPy namespace and let the functions they support find them."""
    names = set()
    for table in IMPL.values():
        names.update(table)
    names -= NATIVE
    second = set(DT.SECOND)
    ND = _np._NDArray

    def wrap(name, orig):
        two = name in second

        def f(*args, **kw):
            if args:
                a = args[0]
                c = a.__class__
                if c is ND and not two:
                    return orig(*args, **kw)
                if (c is list or c is tuple) and a:
                    c = a[0].__class__
                    if c is ND:
                        return orig(*args, **kw)
                table = IMPL.get(c)
                if table is None and two and len(args) > 1:
                    table = IMPL.get(args[1].__class__) or (IMPL.get(args[2].__class__) if len(args) > 2 else None)
                if table is not None:
                    impl = table.get(name)
                    if impl is not None:
                        return impl(orig, *args, **kw)
                    raise TypeError(f'np.{name} is not supported for {c.__name__}')
            return orig(*args, **kw)
        f.__name__, f.__qualname__, f.__doc__, f.__wrapped__ = name, name, orig.__doc__, orig
        f.__module__ = getattr(orig, '__module__', __name__)
        return f

    for n in sorted(names):
        orig = ns.get(n)
        if orig is None or isinstance(orig, _np.ufunc) or not callable(orig):
            continue
        ns[n] = wrap(n, orig)
    ns.update(datetime64=DT.datetime64, timedelta64=DT.timedelta64, isnat=DT.isnat, busday_count=DT.busday_count,
              busday_offset=DT.busday_offset, is_busday=DT.is_busday, busdaycalendar=DT.busdaycalendar,
              datetime_as_string=DT.datetime_as_string, datetime_data=DT.datetime_data, matrix=MX.matrix, asmatrix=MX.asmatrix,
              bmat=MX.bmat, recarray=ST.recarray, record=ST.record, void=ST.void, rec=ST.rec)
    ns['lib'].recfunctions = ST.recfunctions
    _sys.modules[__package__ + '.lib.recfunctions'] = ST.recfunctions
    _sys.modules[__package__ + '.rec'] = ST.rec
