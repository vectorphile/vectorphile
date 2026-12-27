"""MATLAB 5 .mat files (the format of scipy.io.loadmat / savemat, MATLAB before v7.3) in pure Python.

loadmat returns {name: value}: numeric and logical (uint8, as scipy) arrays become vectorphile NDArrays with MATLAB's shape (at least 2-D, as
scipy gives them), char arrays strings (or lists of strings for several rows), cell arrays lists (nested by shape), structs
dicts (a list of dicts for a struct array). Compressed variables (miCOMPRESSED, written by MATLAB by default) are read too.
savemat writes numeric arrays and strings uncompressed or compressed."""
import array as _array
import struct
import sys
import zlib

from vectorphile._core.ndarray import NDArray, _c_strides

_MI = {1: 'b', 2: 'B', 3: 'h', 4: 'H', 5: 'i', 6: 'I', 7: 'f', 9: 'd', 12: 'q', 13: 'Q', 16: 'B', 17: 'H', 18: 'I'}
_MI_SIZE = {1: 1, 2: 1, 3: 2, 4: 2, 5: 4, 6: 4, 7: 4, 9: 8, 12: 8, 13: 8, 16: 1, 17: 2, 18: 4}
# mxClass -> (vectorphile dtype, array typecode)
_MX = {6: ('float64', 'd'), 7: ('float32', 'f'), 8: ('int8', 'b'), 9: ('uint8', 'B'), 10: ('int16', 'h'), 11: ('uint16', 'H'),
       12: ('int32', 'i'), 13: ('uint32', 'I'), 14: ('int64', 'q'), 15: ('uint64', 'Q')}
_CELL, _STRUCT, _OBJECT, _CHAR, _SPARSE = 1, 2, 3, 4, 5
_TYPECODE_SIZE = {c: _array.array(c).itemsize for c in 'bBhHiIqQfd'}


class _Reader:
    def __init__(self, data, swap):
        self.d, self.swap = data, swap
        self.e = '>' if (sys.byteorder == 'little') == swap else '<'

    def element(self, pos):
        """(type, payload bytes, position after the element)."""
        first, = struct.unpack_from(self.e + 'I', self.d, pos)
        if first >> 16:   # small data element: type and size in one word, data in the next four bytes
            n, t = first >> 16, first & 0xFFFF
            return t, self.d[pos + 4:pos + 4 + n], pos + 8
        t, n = struct.unpack_from(self.e + 'II', self.d, pos)
        body = self.d[pos + 8:pos + 8 + n]
        end = pos + 8 + n
        if t != 15:
            end += (-n) % 8
        return t, body, end

    def numbers(self, t, body):
        a = _array.array(_MI[t])
        a.frombytes(bytes(body[:len(body) - len(body) % _MI_SIZE[t]]))
        if self.swap and _MI_SIZE[t] > 1:
            a.byteswap()
        return a

    def matrix(self, body):
        """(name, value) of a miMATRIX payload."""
        sub = _Reader(body, self.swap)
        pos = 0
        t, flags_b, pos = sub.element(pos)
        flags = sub.numbers(t, flags_b)
        cls, is_complex, is_logical = flags[0] & 0xFF, bool(flags[0] & 0x800), bool(flags[0] & 0x200)
        if cls == _OBJECT:
            raise ValueError('MATLAB objects are not supported')
        if cls == _SPARSE:
            raise ValueError('sparse matrices are not supported; save them full')
        t, dims_b, pos = sub.element(pos)
        dims = list(sub.numbers(t, dims_b))
        t, name_b, pos = sub.element(pos)
        name = bytes(name_b).decode('latin-1')
        n = 1
        for d in dims:
            n *= d
        if cls == _CELL:
            items = []
            for _ in range(n):
                t, b, pos = sub.element(pos)
                items.append(sub.matrix(b)[1] if t == 14 and len(b) else None)
            return name, _fortran_nested(items, dims)
        if cls == _STRUCT:
            t, b, pos = sub.element(pos)
            flen = sub.numbers(t, b)[0]
            t, b, pos = sub.element(pos)
            raw = bytes(b)
            fields = [raw[i:i + flen].split(b'\0', 1)[0].decode('latin-1') for i in range(0, len(raw), flen)]
            recs = []
            for _ in range(n):
                rec = {}
                for f in fields:
                    t, b, pos = sub.element(pos)
                    rec[f] = sub.matrix(b)[1] if t == 14 and len(b) else None
                recs.append(rec)
            return name, recs[0] if n == 1 else _fortran_nested(recs, dims)
        t, real_b, pos = sub.element(pos)
        real = sub.numbers(t, real_b)
        if cls == _CHAR:
            chars = ''.join(map(chr, real))
            if len(dims) == 2 and dims[0] > 1:   # rows of a char matrix, stored column by column
                rows, cols = dims
                return name, [''.join(chars[c * rows + r] for c in range(cols)) for r in range(rows)]
            return name, chars
        dt, code = _MX[cls]   # logical arrays stay uint8, as scipy returns them
        value = _to_ndarray(real, code, dt, dims)
        if is_complex:
            t, imag_b, pos = sub.element(pos)
            from vectorphile._core.complex import ComplexNDArray
            im = _to_ndarray(sub.numbers(t, imag_b), code, dt, dims)
            fdt = 'float64' if dt in ('float64', 'int64', 'uint64', 'int32', 'uint32') else 'float32'
            value = ComplexNDArray(value.astype(fdt), im.astype(fdt), 'complex128' if fdt == 'float64' else 'complex64')
        return name, value


def _to_ndarray(nums, code, dt, dims):
    """Values stored column-major (possibly in a smaller type, as MATLAB compresses) as an NDArray of MATLAB's shape."""
    if nums.typecode != code:
        nums = _array.array(code, nums)
    shape = tuple(reversed(dims))
    a = NDArray(nums, shape, _c_strides(shape), 'uint8' if dt == 'bool' else dt)   # C order of the reversed shape = Fortran order
    if dt == 'bool':
        a = a.astype('bool')
    return a.transpose(tuple(range(len(dims) - 1, -1, -1))).copy() if len(dims) > 1 else a


def _fortran_nested(items, dims):
    """A flat column-major list as nested lists of MATLAB's shape (a plain list for a row or column)."""
    if len(dims) == 2 and (dims[0] == 1 or dims[1] == 1):
        return items
    rows, cols = dims[0], dims[1] if len(dims) > 1 else 1
    return [[items[c * rows + r] for c in range(cols)] for r in range(rows)]


def loadmat(file_name, mdict=None, appendmat=True, variable_names=None, **kwargs):
    """The variables of a MATLAB 5 .mat file as a dict (plus __header__, __version__, __globals__, as scipy)."""
    path = str(file_name)
    if appendmat and not path.endswith('.mat'):
        import os
        if not os.path.exists(path):
            path += '.mat'
    with open(path, 'rb') as f:
        data = f.read()
    if len(data) < 128:
        raise ValueError('not a MATLAB 5 file (too short)')
    if data[:9] == b'\x89HDF\r\n\x1a\n'[:9] or data[512:520] == b'\x89HDF\r\n\x1a\n':
        raise ValueError('MATLAB v7.3 files are HDF5; read them with vectorphile.io.read_hdf5')
    endian = data[126:128]
    if endian not in (b'IM', b'MI'):
        raise ValueError('not a MATLAB 5 file (no endian indicator)')
    swap = (endian == b'MI') == (sys.byteorder == 'little')
    rd = _Reader(memoryview(data), swap)
    out = {'__header__': data[:116].rstrip(b' \0'), '__version__': '1.0', '__globals__': []}
    pos = 128
    while pos + 8 <= len(data):
        t, body, pos = rd.element(pos)
        if t == 15:   # compressed: one element inside
            inner = zlib.decompress(bytes(body))
            t, body, _ = _Reader(memoryview(inner), swap).element(0)
            if t != 14:
                continue
            name, value = _Reader(memoryview(inner), swap).matrix(body)
        elif t == 14:
            name, value = rd.matrix(body)
        else:
            continue
        if variable_names is None or name in variable_names:
            out[name] = value
    if mdict is not None:
        mdict.update(out)
        return mdict
    return out


def _element(t, payload):
    pad = (-len(payload)) % 8
    return struct.pack('<II', t, len(payload)) + payload + b'\0' * pad


def _matrix_bytes(name, value):
    if isinstance(value, str):
        chars = _array.array('H', map(ord, value)).tobytes()
        body = _element(6, struct.pack('<II', _CHAR, 0)) + _element(5, struct.pack('<ii', 1, len(value))) + \
            _element(1, name.encode('latin-1')) + _element(4, chars)
        return _element(14, body)
    from vectorphile._core.ndarray import array as _nd_array
    a = value if isinstance(value, NDArray) else _nd_array(value, dtype=None if not isinstance(value, (int, float)) else 'float64')
    dt = str(a.dtype)
    logical = dt == 'bool'
    if logical:
        a, dt = a.astype('uint8'), 'uint8'
    cls = next((k for k, (d, _) in _MX.items() if d == dt), None)
    if cls is None:
        a, dt, cls = a.astype('float64'), 'float64', 6
    shape = tuple(a.shape) or (1, 1)
    if len(shape) == 1:
        shape = (1, shape[0])
    a = a.reshape(shape)
    fortran = a.transpose(tuple(range(len(shape) - 1, -1, -1))).copy() if len(shape) > 1 else a
    raw = bytes(fortran._get_buf())
    mi = {v: k for k, v in _MI.items() if k < 16}[_MX[cls][1]]
    flags = cls | (0x200 if logical else 0)
    body = _element(6, struct.pack('<II', flags, 0)) + _element(5, struct.pack('<' + 'i' * len(shape), *shape)) + \
        _element(1, name.encode('latin-1')) + _element(mi, raw)
    return _element(14, body)


def savemat(file_name, mdict, appendmat=True, format='5', long_field_names=False, do_compression=False, oned_as='row'):
    """Writes numeric arrays (NDArray, Tensor, lists, numbers) and strings as a MATLAB 5 .mat file."""
    path = str(file_name)
    if appendmat and not path.endswith('.mat'):
        path += '.mat'
    head = b'MATLAB 5.0 MAT-file, written by vectorphile'.ljust(116, b' ') + b'\0' * 8 + struct.pack('<H', 0x0100) + b'IM'
    parts = [head]
    for name, value in mdict.items():
        if name.startswith('__'):
            continue
        value = getattr(value, '_data', value)
        m = _matrix_bytes(name, value)
        if do_compression:
            c = zlib.compress(m)
            m = struct.pack('<II', 15, len(c)) + c   # compressed elements are not padded
        parts.append(m)
    with open(path, 'wb') as f:
        f.write(b''.join(parts))
