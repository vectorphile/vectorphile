"""Subscripts with index arrays and masks, NumPy's rules. Integers, slices, None and Ellipsis alone never get here: the C core
handles them as views."""
import math
import operator
import sys

from vectorphile._core._load import C as _C
from vectorphile._core.dtypes import _KERNEL_CODES

_CODES = {name: code for code, name in _KERNEL_CODES.items()}
_FULL = slice(None)


class Plan:
    """How x[key] picks its elements, for any x of the shape `source`: take(x), put(x, value) and add(x, value)."""
    __slots__ = ('source', 'shape', 'basic', 'order', 'pre', 'n', 'post', 'positions', 'count', 'mask')

    def __init__(self, shape, key):
        self.source = shape
        self.basic = self.order = self.mask = None
        items = _items(shape, key)
        if len(items) == 1 and type(items[0]) is tuple and items[0][0].shape == shape and shape:      # x[mask]
            self.mask = items[0][0]
            self.count = _C.t_nonzero(self.mask._get_buf(), None)
            self.shape = (self.count,)
            return
        basic, index, axis, ax = [], [], 0, 0                  # axis counts the axes of the basic view, ax those of x
        blocks, last = 0, False                                # groups of index arrays that something else separates
        for it in items:
            if it is None: basic.append(None); axis += 1; last = False; continue
            if type(it) is slice: basic.append(it); axis += 1; ax += 1; last = False; continue
            if not last: blocks += 1
            last = True
            if type(it) is bool:                               # True adds an axis of length 1, False an empty one
                basic.append(None)
                index.append((axis, 1, _ints(0 if it else ()).reshape((1,) if it else (0,)))); axis += 1; continue
            if type(it) is tuple:                              # a mask picks from as many axes as it has
                mask = it[0]
                if mask.shape != shape[ax:ax + mask.ndim]:
                    raise IndexError(f"a mask of shape {mask.shape} does not fit axes {ax} to {ax + mask.ndim - 1} of shape {shape}")
                for size, ix in zip(mask.shape, nonzero(mask)): basic.append(_FULL); index.append((axis, size, ix)); axis += 1; ax += 1
                continue
            basic.append(_FULL); index.append((axis, shape[ax], it)); axis += 1; ax += 1
        if any(b is None or b != _FULL for b in basic): self.basic = tuple(basic)
        sizes = _sizes(shape, basic)
        axes = [a for a, _, _ in index]
        out = broadcast_shapes(*(ix.shape for _, _, ix in index))
        first = axes[0] if blocks == 1 else 0
        rest = [i for i in range(len(sizes)) if i not in axes]
        if axes != list(range(first, first + len(axes))): self.order = tuple(rest[:first] + axes + rest[first:])
        self.count = math.prod(out)
        self.positions = _C.buf('q', self.count)
        if not index: self.positions[0] = 0
        else: _C.t_ravel(self.positions, tuple(s for _, s, _ in index), tuple(_C.expand(ix, out)._get_buf() if ix.size != 1 else ix._get_buf() for _, _, ix in index))
        before, after = [sizes[i] for i in rest[:first]], [sizes[i] for i in rest[first:]]
        self.pre, self.n, self.post = math.prod(before), math.prod(s for _, s, _ in index), math.prod(after)
        self.shape = (*before, *out, *after)

    def _view(self, x):
        if self.basic is not None: x = x[self.basic]
        return x if self.order is None else x.transpose(self.order)

    def take(self, x):
        cls, code = type(x), _CODES[x.dtype]
        out = _C.buf(code, math.prod(self.shape))
        if self.mask is not None: _C.t_compress(self.mask._get_buf(), x._codes(), out, x.itemsize, 0)
        else: _C.axis_take(0, _STORED[code], self._view(x)._codes(), self.positions, out, self.pre, self.n, self.count, self.post)
        return cls(out, self.shape, None, x.dtype)

    def put(self, x, value):
        """x[key] = value"""
        if self.mask is not None and _single(value):
            x[...] = _C.where(self.mask, _element(value), x)
            return
        self._write(1, x, value)

    def add(self, x, value):
        """x[key] += value, where an element picked twice gets both"""
        if x.dtype.itemsize == 2 and x.dtype.is_floating_point:                                         # half: summed in float32
            y = x.astype('float32'); self.add(y, value.astype('float32')); x[...] = y
        else: self._write(2, x, value)

    def _write(self, mode, x, value):
        from vectorphile._core.arith import operand
        if not isinstance(value, (bool, int, float)):
            v = operand(value)
            if v is None: raise TypeError(f"cannot assign {type(value).__name__} to elements of an array")
            while v.ndim > len(self.shape) and v.shape[0] == 1: v = v.reshape(v.shape[1:])
            value = _C.expand(_C.cast(v, x.dtype), self.shape)
        else: value = _C.full(self.shape, value, x.dtype)
        code = _STORED[_CODES[x.dtype]]
        if self.mask is not None:
            y = _C.full(x.shape, 0, x.dtype) if mode == 2 else x
            self._into(y, lambda b: _C.t_compress(self.mask._get_buf(), b, value._codes(), x.itemsize, 1))
            if mode == 2: x += y
            return
        self._into(self._view(x), lambda y: _C.axis_take(mode, code, y, self.positions, value._codes(), self.pre, self.n, self.count, self.post))

    @staticmethod
    def _into(x, write):
        """Call write on the memory of x; where that has gaps, on a copy that is then stored back."""
        try: m = memoryview(x)
        except (BufferError, ValueError): m = None             # bfloat16 has no buffer format
        if m is not None and m.c_contiguous: write(x); return
        y = x._codes()
        if x.dtype == 'bfloat16' and y is x._view[0]: write(y); return
        y = y[:]
        write(y)
        x[...] = type(x)(y, x.shape, None, x.dtype)


class Region:
    """x[key] for a key of integers, slices, None and Ellipsis: a view, also where it is a single element."""
    __slots__ = ('source', 'shape', 'key')

    def __init__(self, source, shape, key): self.source, self.shape, self.key = source, shape, key
    def take(self, x): return _C.region(x, self.key)
    def put(self, x, value): x[self.key] = value

    def add(self, x, value):
        v = _C.region(x, self.key)
        v += value


class Strided:
    """The elements a view has in the array it comes from: sizes, steps and the first position in an array of the shape `source`."""
    __slots__ = ('source', 'shape', 'steps', 'first', '_positions')

    def __init__(self, source, shape, steps, first):
        self.source, self.shape, self.steps, self.first, self._positions = source, shape, steps, first, None

    @classmethod
    def of(cls, base, view):
        """The place of `view` in `base`, two arrays that share their memory."""
        _, steps, first = view._geom()
        _, old, start = base._geom()
        self = cls(base.shape, view.shape, steps, first - start)
        if old != _steps(base.shape):                          # base has its elements in another order than a dense array: number them
            n = math.prod(base.shape)
            low = start + sum((s - 1) * o for s, o in zip(base.shape, old) if o < 0 and s)
            high = start + sum((s - 1) * o for s, o in zip(base.shape, old) if o > 0 and s)
            number = _C.full((high - low + 1,), 0, 'int64')
            _C.strided(number, base.shape, old, start - low)[...] = _C.arange(n, 0, 1, 'int64').reshape(base.shape)
            self._positions = _C.strided(number, view.shape, steps, first - low).copy().reshape(-1)
        return self

    def positions(self):
        if self._positions is None:
            self._positions = _C.strided(_C.arange(math.prod(self.source), 0, 1, 'int64'), self.shape, self.steps, self.first).copy().reshape(-1)
        return self._positions

    def _overlaps(self):
        reach = 0
        for step, n in sorted((abs(s), n) for s, n in zip(self.steps, self.shape) if n > 1):
            if step <= reach: return True
            reach += step * (n - 1)
        return False

    def _view(self, x):
        """The view of a dense array x."""
        return _C.strided(x, self.shape, self.steps, self.first + x.offset)

    def _plan(self): return Plan((math.prod(self.source),), self.positions())

    def take(self, x):
        return self._view(x.contiguous()) if self._positions is None or self._overlaps() else self._plan().take(x.reshape(-1)).reshape(self.shape)

    def put(self, x, value):
        if self._positions is None: self._view(x)[...] = value; return
        if not isinstance(value, (int, float)): value = _C.expand(value, self.shape).reshape(-1)
        self._plan().put(x.reshape(-1), value)

    def add(self, x, value):
        if self._positions is None and not self._overlaps():
            v = self._view(x)
            v += value
        else: self._plan().add(x.reshape(-1), value.reshape(-1))


def _steps(shape):
    out, n = [1] * len(shape), 1
    for i in range(len(shape) - 1, -1, -1): out[i] = n; n *= shape[i]
    return tuple(out)


_STORED = {c: {'e': 'H', 'E': 'H', '?': 'B'}.get(c, c) for c in _KERNEL_CODES}


def _single(v):
    return isinstance(v, (bool, int, float)) or getattr(v, 'size', None) == 1


def _element(v):
    """A one-element value as a number or 0-d array."""
    from vectorphile._core.arith import operand
    return v if isinstance(v, (bool, int, float)) else operand(v).reshape(())


def _ints(v):
    from vectorphile._core.ndarray import from_nested
    if type(v) is int: return _C.full((), v, 'int64')
    return _C.full((0,), None, 'int64') if v == () else from_nested(v).astype('int64')


def _items(shape, key):
    """The key as a list: slices, None, True, False, int64 arrays, (mask,). Ellipsis and missing axes become slices."""
    items, used, dots = [], 0, None
    for k in key if type(key) is tuple else (key,):
        t = type(k)
        if k is None or t is bool: pass
        elif t is slice: used += 1
        elif k is Ellipsis:
            if dots is not None: raise IndexError("an index can only have a single ellipsis ('...')")
            dots = len(items)
        elif t is int: used += 1
        else:
            k = _array(k)
            if k.dtype == 'bool':
                if k.ndim == 0: k = bool(k.item())
                else: used += k.ndim; k = (k,)
            elif k.dtype.is_floating_point: raise IndexError("indices must be integers, booleans, slices, None or Ellipsis, not floating point numbers")
            else: used += 1; k = k if k.dtype == 'int64' else k.astype('int64')
        items.append(k)
    if used > len(shape): raise IndexError(f"too many indices: the array has {len(shape)} axes, but {used} were indexed")
    rest = [_FULL] * (len(shape) - used)
    if dots is None: items += rest
    else: items[dots:dots + 1] = rest
    return [_ints(k) if type(k) is int else k for k in items]


def _array(k):
    from vectorphile._core.arith import operand
    data = getattr(k, '_data', None)                           # a Tensor
    if data is not None: k = data
    if isinstance(k, (list, tuple, range)) and len(k) == 0: return _ints(())
    a = operand(k)
    if a is None:
        if hasattr(k, '__index__'): return _ints(operator.index(k))
        raise IndexError(f"cannot index an array with {type(k).__name__}")
    return a


def _sizes(shape, basic):
    out, ax = [], 0
    for b in basic:
        if b is None: out.append(1)
        else: out.append(shape[ax] if b == _FULL else len(range(*b.indices(shape[ax])))); ax += 1
    return out


def broadcast_shapes(*shapes):
    out = []
    for s in shapes:
        s = list(s)
        if len(s) < len(out): s = [1] * (len(out) - len(s)) + s
        else: out = [1] * (len(s) - len(out)) + out
        for i, n in enumerate(s):
            if out[i] == 1: out[i] = n
            elif n != 1 and n != out[i]: raise ValueError(f"shapes {', '.join(str(tuple(t)) for t in shapes)} cannot be broadcast together")
    return tuple(out)


def nonzero(x):
    """The positions of the elements that are not zero: one int64 array per axis."""
    from vectorphile._core.ndarray import NDArray
    m = x if x.dtype == 'bool' else x != 0
    if m.ndim == 0: m = m.reshape(1)
    k = _C.t_nonzero(m._get_buf(), None)
    flat = _C.buf('q', k)
    _C.t_nonzero(m._get_buf(), flat)
    flat = NDArray(flat, (k,), None, 'int64')
    if m.ndim == 1: return (flat,)
    out, step = [], m.size
    for i, s in enumerate(m.shape):
        step //= s or 1
        q = flat if step == 1 else flat // step
        out.append(q if i == 0 else q % s)
    return tuple(out)


def getitem(x, key):
    return Plan(x.shape, key).take(x)


def setitem(x, key, value):
    Plan(x.shape, key).put(x, getattr(value, '_data', value))
