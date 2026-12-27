"""The parts of the ONNX protobuf schema (onnx.proto, IR version 8) that an exporter writes, encoded in pure Python."""
import struct

# TensorProto.DataType
FLOAT, UINT8, INT8, UINT16, INT16, INT32, INT64, STRING, BOOL, FLOAT16, DOUBLE, UINT32, UINT64 = 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13
BFLOAT16 = 16
DTYPES = {'float32': FLOAT, 'float64': DOUBLE, 'float16': FLOAT16, 'bfloat16': BFLOAT16, 'int8': INT8, 'uint8': UINT8, 'int16': INT16,
          'uint16': UINT16, 'int32': INT32, 'int64': INT64, 'uint32': UINT32, 'uint64': UINT64, 'bool': BOOL}

# AttributeProto.AttributeType
_A_FLOAT, _A_INT, _A_STRING, _A_TENSOR, _A_GRAPH, _A_FLOATS, _A_INTS, _A_STRINGS = 1, 2, 3, 4, 5, 6, 7, 8


def _varint(n):
    if n < 0:
        n += 1 << 64
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _key(field, wire):
    return _varint(field << 3 | wire)


def f_int(field, v):
    return _key(field, 0) + _varint(int(v))


def f_bytes(field, b):
    if isinstance(b, str):
        b = b.encode('utf-8')
    return _key(field, 2) + _varint(len(b)) + b


def f_float(field, v):
    return _key(field, 5) + struct.pack('<f', float(v))


def f_packed_ints(field, vals):
    body = b''.join(_varint(int(v)) for v in vals)
    return f_bytes(field, body) if vals else b''


def f_packed_floats(field, vals):
    return f_bytes(field, struct.pack(f'<{len(vals)}f', *vals)) if vals else b''


class TensorBytes(bytes):
    """An encoded TensorProto that remembers its parts, so it can be re-encoded with its data in an external file."""
    pass


def tensor(name, dims, dtype, raw):
    """TensorProto with raw little-endian data."""
    t = TensorBytes(f_packed_ints(1, dims) + f_int(2, DTYPES[dtype]) + f_bytes(8, name) + f_bytes(9, raw))
    t.parts = (name, tuple(dims), dtype, raw)
    return t


def external_tensor(name, dims, dtype, location, offset, length):
    """TensorProto whose data lives in location at offset (data_location = EXTERNAL)."""
    entry = lambda k, v: f_bytes(13, f_bytes(1, k) + f_bytes(2, v))
    return (f_packed_ints(1, dims) + f_int(2, DTYPES[dtype]) + f_bytes(8, name)
            + entry('location', location) + entry('offset', str(offset)) + entry('length', str(length)) + f_int(14, 1))


def attribute(name, value):
    out = f_bytes(1, name)
    if isinstance(value, bool) or isinstance(value, int):
        return out + f_int(20, _A_INT) + f_int(3, int(value))
    if isinstance(value, float):
        return out + f_int(20, _A_FLOAT) + f_float(2, value)
    if isinstance(value, (str, bytes)):
        return out + f_int(20, _A_STRING) + f_bytes(4, value)
    if isinstance(value, Tensor_):
        return out + f_int(20, _A_TENSOR) + f_bytes(5, value.bytes)
    if isinstance(value, Graph_):
        return out + f_int(20, _A_GRAPH) + f_bytes(6, value.bytes)
    vals = list(value)
    if vals and all(isinstance(v, float) for v in vals):
        return out + f_int(20, _A_FLOATS) + b''.join(_key(7, 5) + struct.pack('<f', v) for v in vals)
    if vals and all(isinstance(v, (str, bytes)) for v in vals):
        return out + f_int(20, _A_STRINGS) + b''.join(f_bytes(9, v) for v in vals)
    return out + f_int(20, _A_INTS) + b''.join(f_int(8, int(v)) for v in vals)


class Tensor_:
    def __init__(self, b):
        self.bytes = b


class Graph_:
    def __init__(self, b):
        self.bytes = b


def node(op_type, inputs, outputs, name='', domain='', **attrs):
    out = b''.join(f_bytes(1, i) for i in inputs) + b''.join(f_bytes(2, o) for o in outputs)
    if name:
        out += f_bytes(3, name)
    out += f_bytes(4, op_type)
    if domain:
        out += f_bytes(7, domain)
    for k, v in attrs.items():
        if v is not None:
            out += f_bytes(5, attribute(k, v))
    return out


def value_info(name, dtype, shape):
    """shape: ints and names (strings, for dynamic axes), or None for an unknown rank."""
    tt = f_int(1, DTYPES[dtype])
    if shape is not None:
        dims = b''.join(f_bytes(1, b'' if d is None else f_bytes(2, d) if isinstance(d, str) else f_int(1, d)) for d in shape)
        tt += f_bytes(2, dims)
    return f_bytes(1, name) + f_bytes(2, f_bytes(1, tt))


def graph(name, nodes, inputs, outputs, initializers, value_infos=()):
    return (b''.join(f_bytes(1, n) for n in nodes) + f_bytes(2, name) + b''.join(f_bytes(5, t) for t in initializers)
            + b''.join(f_bytes(11, v) for v in inputs) + b''.join(f_bytes(12, v) for v in outputs)
            + b''.join(f_bytes(13, v) for v in value_infos))


def model(graph_bytes, opset=17, producer='vectorphile', producer_version='', ir_version=8):
    return (f_int(1, ir_version) + f_bytes(2, producer) + f_bytes(3, producer_version) + f_bytes(7, graph_bytes)
            + f_bytes(8, f_bytes(1, '') + f_int(2, opset)))
