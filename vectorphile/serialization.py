"""PyTorch checkpoint files (.pt, .pth, .bin) without PyTorch.

load() reads the zip format torch.save has written since PyTorch 1.6 (archive/data.pkl plus one raw file per storage) and
gives vectorphile tensors; save() writes the same format, which torch.load reads. Only tensors, parameters, plain Python
containers and numbers are rebuilt: any other class in the pickle is refused unless weights_only=False, so loading a file
never runs code from it by default.
"""
from __future__ import annotations
import array as _array
import collections
import io
import os
import pickle
import sys
import zipfile

from vectorphile._core.ndarray import NDArray

_STORAGE = {'FloatStorage': 'float32', 'DoubleStorage': 'float64', 'HalfStorage': 'float16', 'BFloat16Storage': 'bfloat16',
            'LongStorage': 'int64', 'IntStorage': 'int32', 'ShortStorage': 'int16', 'CharStorage': 'int8', 'ByteStorage': 'uint8',
            'BoolStorage': 'bool'}
_DTYPE_STORAGE = {v: k for k, v in _STORAGE.items()}
_CODE = {'float32': 'f', 'float64': 'd', 'float16': 'H', 'bfloat16': 'H', 'int64': 'q', 'int32': 'i', 'int16': 'h', 'int8': 'b',
         'uint8': 'B', 'bool': 'B'}
_TORCH_DTYPES = {'float32', 'float64', 'float16', 'bfloat16', 'int64', 'int32', 'int16', 'int8', 'uint8', 'bool', 'float', 'double',
                 'half', 'long', 'int', 'short'}


class _StorageType:
    def __init__(self, dtype): self.dtype = dtype


class _Lazy:
    """A tensor of the legacy format, whose storage bytes come after the pickle; resolved once they are read."""
    def __init__(self, holder, args, param=None): self.holder, self.args, self.param = holder, args, param

    def resolve(self):
        t = _rebuild_tensor(self.holder.value(), *self.args)
        return _rebuild_parameter(t, self.param) if self.param is not None else t


class _Holder:
    def __init__(self, dtype, root=None, offset=0): self.dtype, self.buf, self.root, self.offset = dtype, None, root, offset

    def value(self):
        if self.root is not None:
            buf, dt = self.root.value()
            return _array.array(buf.typecode, buf[self.offset:]), dt
        return self.buf, self.dtype


def _rebuild_tensor(storage, storage_offset, size, stride, requires_grad=False, backward_hooks=None, metadata=None):
    from vectorphile.core.tensor import Tensor
    if isinstance(storage, _Holder) and storage.buf is None and storage.root is None or isinstance(storage, _Holder) and storage.root is not None and storage.root.buf is None:
        return _Lazy(storage, (storage_offset, size, stride, requires_grad))
    if isinstance(storage, _Holder): storage = storage.value()
    buf, dtype = storage
    size = tuple(size)
    nd = NDArray(buf, size, tuple(stride) if size else (), dtype, storage_offset) if buf is not None else NDArray(_array.array(_CODE[dtype]), size, None, dtype)
    t = Tensor(nd.copy() if size else nd.copy())
    if requires_grad: t.requires_grad = True
    return t


def _rebuild_parameter(data, requires_grad, backward_hooks=None, *extra):
    from vectorphile.nn.parameter import Parameter
    if isinstance(data, _Lazy): return _Lazy(data.holder, data.args, requires_grad)
    return Parameter(data, requires_grad)


def _rebuild_from_type_v2(func, new_type, args, state):
    return func(*args)


_ALLOWED = {
    ('collections', 'OrderedDict'): collections.OrderedDict,
    ('torch._utils', '_rebuild_tensor_v2'): _rebuild_tensor,
    ('torch._utils', '_rebuild_tensor'): _rebuild_tensor,
    ('torch._utils', '_rebuild_parameter'): _rebuild_parameter,
    ('torch._utils', '_rebuild_parameter_with_state'): _rebuild_parameter,
    ('torch._tensor', '_rebuild_from_type_v2'): _rebuild_from_type_v2,
    ('builtins', 'set'): set, ('builtins', 'frozenset'): frozenset, ('builtins', 'slice'): slice, ('builtins', 'complex'): complex,
    ('builtins', 'tuple'): tuple, ('builtins', 'list'): list, ('builtins', 'dict'): dict,
}


class _Unpickler(pickle.Unpickler):
    def __init__(self, f, archive, prefix, weights_only):
        super().__init__(f)
        self._archive, self._prefix, self._weights_only, self._loaded = archive, prefix, weights_only, {}

    def find_class(self, module, name):
        if module == 'torch' and name in _STORAGE: return _StorageType(_STORAGE[name])
        if module == 'torch' and name in _TORCH_DTYPES: return name
        if module == 'torch' and name == 'Size': return tuple
        if module == 'torch' and name == 'device': return str
        if (module, name) in _ALLOWED: return _ALLOWED[(module, name)]
        if module.startswith('numpy'):
            if self._weights_only and not (module.endswith('multiarray') and name in ('_reconstruct', 'scalar')) and name not in ('ndarray', 'dtype'):
                raise pickle.UnpicklingError(f'weights_only load refuses {module}.{name}')
            return super().find_class(module, name)
        if self._weights_only:
            raise pickle.UnpicklingError(f'weights_only load refuses {module}.{name}: pass weights_only=False only for a file you trust')
        return super().find_class(module, name)

    def persistent_load(self, pid):
        kind = pid[0] if isinstance(pid, tuple) else pid
        if kind != 'storage': raise pickle.UnpicklingError(f'unknown persistent id {kind!r}')
        _, stype, key, location, numel = pid[:5]
        dtype = stype.dtype if isinstance(stype, _StorageType) else 'uint8'
        hit = self._loaded.get(key)
        if hit is None:
            raw = self._archive.read(f'{self._prefix}data/{key}')
            if not isinstance(stype, _StorageType):                 # an untyped storage: the dtype comes with the tensor
                buf = _array.array('B'); buf.frombytes(raw)
            else:
                buf = _array.array(_CODE[dtype]); buf.frombytes(raw)
                if sys.byteorder != 'little' and buf.itemsize > 1: buf.byteswap()
            hit = self._loaded[key] = (buf, dtype)
        return hit


class _LegacyUnpickler(_Unpickler):
    def __init__(self, f, weights_only):
        pickle.Unpickler.__init__(self, f)
        self._weights_only, self.holders = weights_only, {}

    def persistent_load(self, pid):
        if pid[0] != 'storage': raise pickle.UnpicklingError(f'unknown persistent id {pid[0]!r}')
        _, stype, key, location, numel = pid[:5]; view = pid[5] if len(pid) > 5 else None
        dtype = stype.dtype if isinstance(stype, _StorageType) else 'uint8'
        root = self.holders.get(key)
        if root is None: root = self.holders[key] = _Holder(dtype)
        if view is not None:
            vkey, off, _size = view
            return self.holders.setdefault(vkey, _Holder(dtype, root, off))
        return root


_LEGACY_MAGIC = 0x1950a86a20f9469cfc6c


def _resolve(obj):
    if isinstance(obj, _Lazy): return obj.resolve()
    if isinstance(obj, collections.OrderedDict): return collections.OrderedDict((k, _resolve(v)) for k, v in obj.items())
    if isinstance(obj, dict): return {k: _resolve(v) for k, v in obj.items()}
    if isinstance(obj, list): return [_resolve(v) for v in obj]
    if isinstance(obj, tuple): return tuple(_resolve(v) for v in obj)
    return obj


def _load_legacy(fh, weights_only):
    import struct
    safe = lambda: _LegacyUnpickler(fh, True).load()
    if safe() != _LEGACY_MAGIC: raise RuntimeError('not a PyTorch checkpoint')
    if safe() != 1001: raise RuntimeError('unsupported legacy PyTorch checkpoint version')
    sys_info = safe()
    up = _LegacyUnpickler(fh, weights_only)
    obj = up.load()
    keys = safe()
    little = sys_info.get('little_endian', True) if isinstance(sys_info, dict) else True
    for key in keys:
        h = up.holders[key]
        (numel,) = struct.unpack('<q' if little else '>q', fh.read(8))
        buf = _array.array(_CODE[h.dtype]); buf.frombytes(fh.read(numel * buf.itemsize))
        if (sys.byteorder == 'little') != little and buf.itemsize > 1: buf.byteswap()
        h.buf = buf
    return _resolve(obj)


def _is_zip(f):
    pos = f.tell(); head = f.read(4); f.seek(pos)
    return head[:2] == b'PK'


def load(f, map_location=None, pickle_module=None, *, weights_only=None, mmap=None, **kwargs):
    """The object torch.save wrote to f (a path or a binary file), with vectorphile tensors in place of torch tensors."""
    own = not hasattr(f, 'read')
    fh = open(os.fspath(f), 'rb') if own else f
    try:
        if not _is_zip(fh):
            pos = fh.tell()
            try: return _load_legacy(fh, weights_only is not False)
            except pickle.UnpicklingError: raise
            except Exception: fh.seek(pos)
            data = fh.read()
            if weights_only: raise RuntimeError('not a PyTorch zip checkpoint; weights_only=True refuses a plain pickle')
            try:                                                    # vectorphile's own pickle format (vectorphile.checkpoint)
                obj = pickle.loads(data)
                return obj.get('obj', obj) if isinstance(obj, dict) and 'obj' in obj and 'version' in obj else obj
            except Exception as e:
                raise RuntimeError('not a PyTorch zip checkpoint, and the legacy pre-1.6 format is not supported') from e
        with zipfile.ZipFile(fh) as z:
            names = z.namelist()
            pkl = next((n for n in names if n.endswith('/data.pkl') or n == 'data.pkl'), None)
            if pkl is None: raise RuntimeError('no data.pkl in the checkpoint')
            prefix = pkl[:-len('data.pkl')]
            obj = _Unpickler(io.BytesIO(z.read(pkl)), z, prefix, weights_only is not False).load()
        if map_location not in (None, 'cpu') and not callable(map_location) and not isinstance(map_location, dict):
            obj = _move(obj, str(map_location))
        return obj
    finally:
        if own: fh.close()


def _move(obj, device):
    from vectorphile.core.tensor import Tensor
    if isinstance(obj, Tensor): return obj.to(device)
    if isinstance(obj, dict): return type(obj)((k, _move(v, device)) for k, v in obj.items())
    if isinstance(obj, (list, tuple)): return type(obj)(_move(v, device) for v in obj)
    return obj


# ----------------------------------------------------------------------------------------------- save

class _Global:
    """A torch global (module, name) written into the pickle without torch being importable here."""
    def __init__(self, module, name): self.module, self.name = module, name
    def __call__(self, *a, **k): raise TypeError('a placeholder for a torch global')


class _Pickler(pickle._Pickler):
    dispatch = dict(pickle._Pickler.dispatch)

    def __init__(self, f, storages):
        super().__init__(f, protocol=2)
        self._storages = storages

    def _save_global(self, obj):
        self.write(pickle.GLOBAL + f'{obj.module}\n{obj.name}\n'.encode('utf-8'))
        self.memoize(obj)

    dispatch[_Global] = _save_global

    def persistent_id(self, obj):
        if isinstance(obj, _StorageRef): return ('storage', _Global('torch', _DTYPE_STORAGE[obj.dtype]), obj.key, 'cpu', obj.numel)
        return None

    def reducer_override(self, obj):
        return NotImplemented


class _StorageRef:
    def __init__(self, key, dtype, numel): self.key, self.dtype, self.numel = key, dtype, numel


class _TensorReduce:
    """Pickles as torch._utils._rebuild_tensor_v2(storage, 0, size, stride, requires_grad, OrderedDict())."""
    def __init__(self, ref, shape, requires_grad, param):
        self.ref, self.shape, self.requires_grad, self.param = ref, shape, requires_grad, param

    def __reduce__(self):
        from vectorphile._core.ndarray import _c_strides
        t = (_Global('torch._utils', '_rebuild_tensor_v2'), (self.ref, 0, tuple(self.shape), _c_strides(tuple(self.shape)), self.requires_grad and not self.param, collections.OrderedDict()))
        if self.param: return _Global('torch._utils', '_rebuild_parameter'), (_TensorProxy(t), self.requires_grad, collections.OrderedDict())
        return t


class _TensorProxy:
    def __init__(self, red): self.red = red
    def __reduce__(self): return self.red


def _prepare(obj, storages, memo):
    """A copy of obj in which every tensor is replaced by its pickling stand-in; the raw bytes go to storages."""
    from vectorphile.core.tensor import Tensor
    if isinstance(obj, (Tensor, NDArray)):
        if id(obj) in memo: return memo[id(obj)]
        nd = obj._data if isinstance(obj, Tensor) else obj
        if hasattr(nd, '_ensure_cpu'): nd = nd._ensure_cpu()
        if type(nd).__name__ == 'GArray': nd = nd.to_nd() if hasattr(nd, 'to_nd') else nd
        nd = nd.copy(); dtype = str(nd.dtype)
        if dtype not in _DTYPE_STORAGE: raise TypeError(f'cannot save a tensor of dtype {dtype}')
        key = str(len(storages))
        codes = nd._codes()
        raw = bytes(memoryview(codes).cast('B')) if not isinstance(codes, (bytes, bytearray)) else bytes(codes)
        storages.append((key, raw))
        ref = _StorageRef(key, dtype, nd.size)
        r = memo[id(obj)] = _TensorReduce(ref, nd.shape, bool(getattr(obj, 'requires_grad', False)), type(obj).__name__ == 'Parameter')
        return r
    if isinstance(obj, collections.OrderedDict): return collections.OrderedDict((k, _prepare(v, storages, memo)) for k, v in obj.items())
    if isinstance(obj, dict): return {k: _prepare(v, storages, memo) for k, v in obj.items()}
    if isinstance(obj, list): return [_prepare(v, storages, memo) for v in obj]
    if isinstance(obj, tuple) and not hasattr(obj, '_fields'): return tuple(_prepare(v, storages, memo) for v in obj)
    from vectorphile.nn.module import Module
    if isinstance(obj, Module): raise TypeError('save the state_dict() of a Module, not the Module itself')
    return obj


def save(obj, f, pickle_module=None, pickle_protocol=2, _use_new_zipfile_serialization=True):
    """Write obj (tensors, state dicts, containers of them, numbers, strings) to f in the format torch.load reads."""
    storages = []
    body = _prepare(obj, storages, {})
    buf = io.BytesIO(); _Pickler(buf, storages).dump(body)
    name = 'archive'
    own = not hasattr(f, 'write')
    path = os.fspath(f) if own else None
    target = open(path + '.tmp', 'wb') if own else f
    try:
        with zipfile.ZipFile(target, 'w', compression=zipfile.ZIP_STORED) as z:
            z.writestr(f'{name}/data.pkl', buf.getvalue())
            z.writestr(f'{name}/byteorder', 'little')
            for key, raw in storages: z.writestr(f'{name}/data/{key}', raw)
            z.writestr(f'{name}/version', '3\n')
            z.writestr(f'{name}/.data/serialization_id', '0')
    finally:
        if own: target.close()
    if own: os.replace(path + '.tmp', path)
