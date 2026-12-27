"""Element types: their names, codes and sizes."""
import sys


class _DType(str):
    """Name of an element type. There is one object per name, so types can be compared with `is`; they also equal the
    names, types and dtype objects NumPy and PyTorch use."""
    _made: dict = {}

    def __new__(cls, name):
        if type(name) is cls: return name
        name = str(name)
        self = cls._made.get(name)
        if self is None:
            self = str.__new__(cls, name)
            floating = 'float' in name
            self.kind = 'b' if name == 'bool' else 'f' if floating else 'c' if 'complex' in name else 'u' if name[:1] == 'u' else 'i'   # as NumPy's
            self.typecode = _TYPECODES.get(name)               # what array.array stores it as
            self.itemsize = _SIZES.get(self.typecode, 16 if name == 'complex128' else 8)
            self.is_floating_point = floating
            self.is_complex = self.kind == 'c'
            self.is_signed = name != 'bool' and name[:1] != 'u'
            cls._made[name] = self
        return self

    @property
    def name(self): return str(self)

    def __reduce__(self): return _DType, (str(self),)

    __hash__ = str.__hash__

    def __eq__(self, other):
        if self is other: return True
        if isinstance(other, str): return str.__eq__(self, other)
        other = _foreign(other)
        return NotImplemented if other is None else str.__eq__(self, other)

    def __ne__(self, other):
        r = self.__eq__(other)
        return r if r is NotImplemented else not r


_TYPECODES = {'float32': 'f', 'float64': 'd', 'int8': 'b', 'int16': 'h', 'int32': 'i', 'int64': 'q', 'uint8': 'B', 'uint16': 'H', 'uint32': 'I',
              'uint64': 'Q', 'bool': 'B', 'float16': 'H', 'bfloat16': 'H'}
_SIZES = {'f': 4, 'd': 8, 'b': 1, 'B': 1, 'h': 2, 'H': 2, 'i': 4, 'I': 4, 'q': 8, 'Q': 8}
_HALF = {'float16': 0, 'bfloat16': 1}                          # kept as 16-bit codes, computed in float32
_KERNEL_CODES = {'f': 'float32', 'd': 'float64', 'q': 'int64', 'i': 'int32', 'B': 'uint8', '?': 'bool', 'h': 'int16', 'b': 'int8', 'H': 'uint16', 'I': 'uint32',
                 'Q': 'uint64', 'e': 'float16', 'E': 'bfloat16'}
_ALIASES = {'float': 'float32', 'double': 'float64', 'half': 'float16', 'int': 'int32', 'long': 'int64', 'short': 'int16', 'char': 'int8', 'byte': 'uint8',
            'bool_': 'bool', 'complex': 'complex64', 'cfloat': 'complex64', 'cdouble': 'complex128', 'f2': 'float16', 'f4': 'float32', 'f8': 'float64', 'i1': 'int8',
            'i2': 'int16', 'i4': 'int32', 'i8': 'int64', 'u1': 'uint8', 'u2': 'uint16', 'u4': 'uint32', 'u8': 'uint64', 'b1': 'bool', '?': 'bool', 'f': 'float32',
            'd': 'float64', 'fp16': 'float16', 'bf16': 'bfloat16', 'fp32': 'float32', 'longlong': 'int64', 'intc': 'int32', 'single': 'float32'}
_PYTHON = {bool: 'bool', int: 'int64', float: 'float64', complex: 'complex128'}
_KNOWN = frozenset(_TYPECODES) | {'complex64', 'complex128'}


def _foreign(d):
    """The name of a type given as a Python type, NumPy type or dtype, or PyTorch dtype; None for anything else."""
    try: n = _PYTHON.get(d)
    except TypeError: return None                              # not hashable
    if n is not None: return n
    n = getattr(d, '_dtname', None)                            # vectorphile.numpy's scalar types (np.float64 & co)
    if n is not None: return n if n in _KNOWN else None
    np = sys.modules.get('numpy')
    if np is not None and (isinstance(d, np.dtype) or isinstance(d, type) and issubclass(d, np.generic)):
        n = np.dtype(d).name
    elif type(d).__name__ == 'dtype': n = str(d).rpartition('.')[2]
    return n if n in _KNOWN else None


def _resolve_dtype(dtype):
    """The _DType for any way of naming one; None means float32."""
    if type(dtype) is _DType: return dtype
    if dtype is None: return float32
    if isinstance(dtype, str):
        name = dtype.rpartition('.')[2].lstrip('<=|')
        name = _ALIASES.get(name, name)
    else: name = _foreign(dtype)
    if name not in _KNOWN: raise TypeError(f"unknown dtype {dtype!r}")
    return _DType(name)


float32, float64, float16, bfloat16 = (_DType(n) for n in ('float32', 'float64', 'float16', 'bfloat16'))
int8, int16, int32, int64 = (_DType(n) for n in ('int8', 'int16', 'int32', 'int64'))
uint8, uint16, uint32, uint64 = (_DType(n) for n in ('uint8', 'uint16', 'uint32', 'uint64'))
bool_ = _DType('bool')
