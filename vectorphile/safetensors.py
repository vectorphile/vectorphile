"""Safetensors files: read and write the format Hugging Face and PyTorch use, with vectorphile tensors.

The API mirrors safetensors.torch: save_file / load_file for dicts of tensors, save_model / load_model for a Module's
state_dict, load / save for bytes, and safe_open for lazy per-tensor reads. Files are byte-compatible with the safetensors
library: an 8-byte little-endian header length, a JSON header (dtype, shape, data_offsets per tensor, optional
__metadata__ of strings), then the raw little-endian data.
"""
import array as _array
import json
import os
import struct
import sys

from vectorphile._core.ndarray import NDArray, _rebuild

_TO_ST = {'float32': 'F32', 'float64': 'F64', 'float16': 'F16', 'bfloat16': 'BF16', 'int64': 'I64', 'int32': 'I32',
          'int16': 'I16', 'int8': 'I8', 'uint8': 'U8', 'bool': 'BOOL', 'uint16': 'U16', 'uint32': 'U32', 'uint64': 'U64'}
_FROM_ST = {v: k for k, v in _TO_ST.items()}
_CODE = {'F32': 'f', 'F64': 'd', 'F16': 'H', 'BF16': 'H', 'I64': 'q', 'I32': 'i', 'I16': 'h', 'I8': 'b', 'U8': 'B', 'BOOL': 'B',
         'U16': 'H', 'U32': 'I', 'U64': 'Q'}
_SIZE = {'F32': 4, 'F64': 8, 'F16': 2, 'BF16': 2, 'I64': 8, 'I32': 4, 'I16': 2, 'I8': 1, 'U8': 1, 'BOOL': 1, 'U16': 2, 'U32': 4,
         'U64': 8}


def _nd(t):
    if isinstance(t, NDArray):
        return t
    d = getattr(t, '_data', None)
    if isinstance(d, NDArray):
        return d
    if hasattr(t, 'detach') and hasattr(t, 'cpu') and hasattr(t, 'numpy'):   # a torch tensor
        t = t.detach().cpu().numpy()
    from vectorphile._core.ndarray import array
    return array(t, copy=False)


def _bytes(nd):
    codes = nd._codes()
    if sys.byteorder != 'little' and isinstance(codes, _array.array) and codes.itemsize > 1:
        codes = _array.array(codes.typecode, codes); codes.byteswap()
    return memoryview(codes).cast('B') if not isinstance(codes, (bytes, bytearray)) else codes


def _serialize(tensors, metadata=None):
    if metadata is not None and not all(isinstance(k, str) and isinstance(v, str) for k, v in metadata.items()):
        raise ValueError('metadata must map strings to strings')
    header, blobs, off = {}, [], 0
    for name in sorted(tensors):
        nd = _nd(tensors[name])
        dt = _TO_ST.get(str(nd.dtype))
        if dt is None:
            raise ValueError(f'{name}: dtype {nd.dtype} cannot be stored in safetensors')
        b = _bytes(nd)
        n = len(b)
        header[name] = {'dtype': dt, 'shape': list(nd.shape), 'data_offsets': [off, off + n]}
        blobs.append(b)
        off += n
    if metadata:
        header['__metadata__'] = dict(metadata)
    h = json.dumps(header, separators=(',', ':')).encode('utf-8')
    h += b' ' * ((8 - len(h) % 8) % 8)
    return struct.pack('<Q', len(h)) + h, blobs


def save(tensors, metadata=None):
    """The safetensors encoding of a dict of tensors, as bytes."""
    head, blobs = _serialize(tensors, metadata)
    return head + b''.join(bytes(b) for b in blobs)


def save_file(tensors, filename, metadata=None):
    head, blobs = _serialize(tensors, metadata)
    tmp = os.fspath(filename) + '.tmp'
    with open(tmp, 'wb') as f:
        f.write(head)
        for b in blobs:
            f.write(b)
    os.replace(tmp, filename)


def _parse_header(buf):
    if len(buf) < 8:
        raise ValueError('not a safetensors file: too short')
    (n,) = struct.unpack('<Q', bytes(buf[:8]))
    if n > len(buf) - 8:
        raise ValueError('not a safetensors file: header length exceeds the file')
    header = json.loads(bytes(buf[8:8 + n]).decode('utf-8'))
    return header, 8 + n


def _tensor(raw, info, as_nd=False):
    dt = info['dtype']
    if dt not in _CODE:
        raise ValueError(f'unsupported safetensors dtype {dt}')
    a = _array.array(_CODE[dt]); a.frombytes(bytes(raw))
    if sys.byteorder != 'little' and a.itemsize > 1:
        a.byteswap()
    nd = _rebuild(a, tuple(info['shape']), _FROM_ST[dt])
    if as_nd:
        return nd
    from vectorphile.core.tensor import Tensor
    return Tensor(nd)


def load(data, device='cpu'):
    """dict name -> Tensor from safetensors bytes."""
    header, start = _parse_header(data)
    out = {}
    for name, info in header.items():
        if name == '__metadata__':
            continue
        a, b = info['data_offsets']
        out[name] = _tensor(memoryview(data)[start + a:start + b], info)
    return _to(out, device)


def load_file(filename, device='cpu'):
    with open(filename, 'rb') as f:
        data = f.read()
    return load(data, device)


def _to(d, device):
    if device in (None, 'cpu'):
        return d
    return {k: v.to(device) for k, v in d.items()}


class safe_open:
    """Lazy reader: with safe_open(path, framework='vp') as f: f.keys(), f.get_tensor(name), f.metadata()."""

    def __init__(self, filename, framework='vp', device='cpu'):
        self._f = open(filename, 'rb')
        head = self._f.read(8)
        (n,) = struct.unpack('<Q', head)
        self._header = json.loads(self._f.read(n).decode('utf-8'))
        self._start = 8 + n
        self._device = device

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._f.close()

    def keys(self):
        return [k for k in self._header if k != '__metadata__']

    def metadata(self):
        return self._header.get('__metadata__')

    def get_tensor(self, name):
        info = self._header[name]
        a, b = info['data_offsets']
        self._f.seek(self._start + a)
        t = _tensor(self._f.read(b - a), info)
        return t if self._device in (None, 'cpu') else t.to(self._device)

    def get_slice(self, name):
        return self.get_tensor(name)


def save_model(model, filename, metadata=None, force_contiguous=True):
    """Write a Module's state_dict (parameters and buffers) to filename."""
    sd = model.state_dict()
    seen, tensors = {}, {}
    for k, v in sd.items():
        nd = _nd(v)
        key = id(nd)
        if key in seen:            # shared weights are stored once, under the first name, as safetensors.torch does
            continue
        seen[key] = k
        tensors[k] = nd
    save_file(tensors, filename, metadata)


def load_model(model, filename, strict=True, device='cpu'):
    """Load filename into model. Returns (missing, unexpected) key lists; strict=True raises if either is non-empty
    (shared weights stored once are not counted as missing)."""
    state = load_file(filename, device)
    if hasattr(model, '_upgraded_state_dict'):
        state = model._upgraded_state_dict(state)
    own = model.state_dict()
    missing = [k for k in own if k not in state]
    if missing:   # a tied weight is saved under one name; find it by identity
        ids = {}
        for k, v in own.items():
            ids.setdefault(id(_nd(v)), []).append(k)
        missing = [k for k in missing if not any(o in state for o in ids.get(id(_nd(own[k])), []))]
    unexpected = [k for k in state if k not in own]
    if strict and (missing or unexpected):
        raise RuntimeError(f'Error(s) in loading state_dict: missing {missing}, unexpected {unexpected}')
    model.load_state_dict({k: v for k, v in state.items() if k in own}, strict=False)
    return missing, unexpected


__all__ = ['save', 'save_file', 'load', 'load_file', 'safe_open', 'save_model', 'load_model']
