"""vectorphile.onnxruntime: ONNX Runtime's Python interface, running on vectorphile.

    from vectorphile import onnxruntime as ort
    session = ort.InferenceSession('model.onnx', providers=['CPUExecutionProvider'])
    y, = session.run(None, {session.get_inputs()[0].name: x})

Sessions, session and run options, OrtValue, IO binding, model metadata, profiling and the helper functions are here
under ONNX Runtime's names, so that code written for it needs only its import changed.  What runs underneath is
vectorphile.onnx, on the CPU: 'CPUExecutionProvider' is the one provider, and asking for another falls back to it with
a warning, as ONNX Runtime does when a provider is not installed.

With graph optimization on (the default), nodes whose inputs are all stored in the model are computed once when the
session is made.  `optimized_model_filepath` saves the model as it was loaded.
"""
from __future__ import annotations

import json
import os
import threading
import time
import warnings

import vectorphile as _vp
import vectorphile.numpy as _np
from vectorphile.onnx import runtime as _rt
from vectorphile.onnx.runtime import _fields, _text

__version__ = '1.32.0'
_PROVIDER = 'CPUExecutionProvider'
_ALL_PROVIDERS = ['TensorrtExecutionProvider', 'CUDAExecutionProvider', 'MIGraphXExecutionProvider', 'ROCMExecutionProvider', 'OpenVINOExecutionProvider', 'DnnlExecutionProvider',
                  'VitisAIExecutionProvider', 'QNNExecutionProvider', 'NnapiExecutionProvider', 'VSINPUExecutionProvider', 'JsExecutionProvider', 'CoreMLExecutionProvider',
                  'ArmNNExecutionProvider', 'ACLExecutionProvider', 'DmlExecutionProvider', 'RknpuExecutionProvider', 'WebNNExecutionProvider', 'WebGpuExecutionProvider',
                  'XnnpackExecutionProvider', 'CANNExecutionProvider', 'AzureExecutionProvider', 'CPUExecutionProvider']
_state = {'severity': 2, 'verbosity': 0, 'seed': None, 'telemetry': False, 'logger': None}


# ── errors, with ONNX Runtime's names; each is also the Python error vectorphile.onnx raises for it ───────

class Fail(RuntimeError): """A general failure"""
class InvalidArgument(ValueError, TypeError): """An input with a wrong name, type or shape"""
class NoSuchFile(FileNotFoundError): """The model file is not there"""
class NoModel(RuntimeError): """There is no model"""
class EngineError(RuntimeError): """An error inside the engine"""
class RuntimeException(RuntimeError): """An error while running a node"""
class InvalidProtobuf(ValueError): """The bytes are not an ONNX model"""
class ModelLoaded(RuntimeError): """The model is already loaded"""
class NotImplemented(NotImplementedError): """The model needs an operator or a feature that is not there"""      # noqa: A001  (ONNX Runtime's own name)
class InvalidGraph(ValueError): """The graph is not valid"""
class EPFail(RuntimeError): """An execution provider failed"""
class ModelLoadCanceled(RuntimeError): """Loading was cancelled"""
class NotFound(LookupError): """Not found"""
class _UnknownOperator(InvalidGraph, NotImplementedError): """The graph names an operator vectorphile does not have: ONNX Runtime calls that an invalid graph"""


def _message(code, name, text): return '[ONNXRuntimeError] : %d : %s : %s' % (code, name, text)


# ── the fixed sets of values ──────────────────────────────────────────

class _Enum(int):
    """A named whole number, compared and printed as ONNX Runtime's enumerations are"""
    _names: dict = {}

    def __new__(cls, value, name=None):
        self = int.__new__(cls, value); self._name = name if name is not None else next((k for k, v in cls._names.items() if v == value), str(value)); return self

    @property
    def name(self): return self._name
    @property
    def value(self): return int(self)
    def __repr__(self): return '<%s.%s: %d>' % (type(self).__name__, self._name, int(self))
    __str__ = lambda self: '%s.%s' % (type(self).__name__, self._name)       # noqa: E731


def _enum(name, **members):
    cls = type(name, (_Enum,), {'_names': dict(members), '__doc__': 'One of: ' + ', '.join(members)})
    for k, v in members.items(): setattr(cls, k, cls(v, k))
    cls.__members__ = {k: getattr(cls, k) for k in members}
    return cls


GraphOptimizationLevel = _enum('GraphOptimizationLevel', ORT_DISABLE_ALL=0, ORT_ENABLE_BASIC=1, ORT_ENABLE_EXTENDED=2, ORT_ENABLE_LAYOUT=3, ORT_ENABLE_ALL=99)
ExecutionMode = _enum('ExecutionMode', ORT_SEQUENTIAL=0, ORT_PARALLEL=1)
ExecutionOrder = _enum('ExecutionOrder', DEFAULT=0, PRIORITY_BASED=1, MEMORY_EFFICIENT=2)
OrtAllocatorType = _enum('OrtAllocatorType', INVALID=-1, ORT_DEVICE_ALLOCATOR=0, ORT_ARENA_ALLOCATOR=1)
OrtMemType = _enum('OrtMemType', CPU_INPUT=-2, CPU_OUTPUT=-1, CPU=-1, DEFAULT=0)
OrtSparseFormat = _enum('OrtSparseFormat', ORT_SPARSE_UNDEFINED=0, ORT_SPARSE_COO=1, ORT_SPARSE_CSRC=2, ORT_SPARSE_BLOCK_SPARSE=4)
_TYPES = {'float32': 'tensor(float)', 'float64': 'tensor(double)', 'float16': 'tensor(float16)', 'bfloat16': 'tensor(bfloat16)', 'int8': 'tensor(int8)', 'int16': 'tensor(int16)', 'int32': 'tensor(int32)',
          'int64': 'tensor(int64)', 'uint8': 'tensor(uint8)', 'uint16': 'tensor(uint16)', 'uint32': 'tensor(uint32)', 'uint64': 'tensor(uint64)', 'bool': 'tensor(bool)'}
_ELEMENT = {'float32': 1, 'uint8': 2, 'int8': 3, 'uint16': 4, 'int16': 5, 'int32': 6, 'int64': 7, 'bool': 9, 'float16': 10, 'float64': 11, 'uint32': 12, 'uint64': 13, 'bfloat16': 16}
_BY_ELEMENT = {v: k for k, v in _ELEMENT.items()}


# ── devices and memory ──────────────────────────────────────────────

class OrtDevice:
    """Where a value lives. Only the CPU exists here."""
    def __init__(self, device_type=0, mem_type=0, device_id=0, vendor_id=0):
        if int(device_type) != 0: raise RuntimeException(_message(1, 'FAIL', 'vectorphile runs ONNX models on the CPU only'))
        self._type, self._mem, self._id, self._vendor = int(device_type), int(mem_type), int(device_id), int(vendor_id)

    @staticmethod
    def make(ort_device_name, device_id=0, vendor_id=0):
        if str(ort_device_name).lower() != 'cpu': raise RuntimeException(_message(1, 'FAIL', "the device %r is not available: vectorphile runs ONNX models on the CPU only" % (ort_device_name,)))
        return OrtDevice(0, 0, device_id, vendor_id)

    @staticmethod
    def cpu(): return 0
    @staticmethod
    def cuda(): return 1
    @staticmethod
    def default_memory(): return 0
    def device_id(self): return self._id
    def device_type(self): return self._type
    def device_mem_type(self): return self._mem
    def device_vendor_id(self): return self._vendor
    def _get_c_device(self): return self
    def __repr__(self): return 'OrtDevice(cpu, %d)' % self._id


class OrtMemoryInfo:
    def __init__(self, name='Cpu', alloc_type=OrtAllocatorType.ORT_ARENA_ALLOCATOR, id=0, mem_type=OrtMemType.DEFAULT):      # noqa: A002
        self.name, self.alloc_type, self.id, self.mem_type, self.device_type = name, alloc_type, id, mem_type, 0

    @staticmethod
    def create_v2(name, device_type=0, vendor_id=0, device_id=0, mem_type=0, alignment=0, alloc_type=OrtAllocatorType.ORT_DEVICE_ALLOCATOR): return OrtMemoryInfo(name, alloc_type, device_id, mem_type)
    def __repr__(self): return 'OrtMemoryInfo(%r, id=%d)' % (self.name, self.id)


class OrtArenaCfg:
    """Settings of a memory arena: kept and reported, not needed by vectorphile's own allocator"""
    def __init__(self, *args):
        keys = ('max_mem', 'arena_extend_strategy', 'initial_chunk_size_bytes', 'max_dead_bytes_per_chunk')
        self.config = dict(args[0]) if len(args) == 1 and isinstance(args[0], dict) else dict(zip(keys, args))


def create_and_register_allocator(mem_info, arena_cfg=None): _state.setdefault('allocators', []).append((mem_info, arena_cfg))
def create_and_register_allocator_v2(provider_type, mem_info, provider_options=None, arena_cfg=None): _state.setdefault('allocators', []).append((mem_info, arena_cfg))


# ── values ─────────────────────────────────────────────────────────

class SparseTensor:
    """A sparse tensor in coordinate or compressed-row form"""
    def __init__(self, dense_shape, values, indices=None, inner=None, outer=None):
        self._shape, self._values, self._indices, self._inner, self._outer = [int(v) for v in _np.asarray(dense_shape).reshape(-1).tolist()], _np.asarray(values), indices, inner, outer

    @staticmethod
    def sparse_coo_from_numpy(dense_shape, values, coo_indices, ort_device=None): return SparseTensor(dense_shape, values, indices=_np.asarray(coo_indices).astype('int64'))
    @staticmethod
    def sparse_csr_from_numpy(dense_shape, values, inner_indices, outer_indices, ort_device=None):
        return SparseTensor(dense_shape, values, inner=_np.asarray(inner_indices).astype('int64'), outer=_np.asarray(outer_indices).astype('int64'))

    def values(self): return self._values
    def dense_shape(self): return list(self._shape)
    def format(self): return OrtSparseFormat.ORT_SPARSE_COO if self._indices is not None else OrtSparseFormat.ORT_SPARSE_CSRC
    def data_type(self): return 'sparse_' + _TYPES[str(self._values.dtype)]
    def device_name(self): return 'cpu'
    def as_coo_view(self):
        if self._indices is None: raise RuntimeException(_message(1, 'FAIL', 'this sparse tensor is not in COO form'))
        return _View(indices=lambda: self._indices)
    def as_csrc_view(self):
        if self._inner is None: raise RuntimeException(_message(1, 'FAIL', 'this sparse tensor is not in CSR form'))
        return _View(inner=lambda: self._inner, outer=lambda: self._outer)
    def as_blocksparse_view(self): raise RuntimeException(_message(1, 'FAIL', 'this sparse tensor is not in block-sparse form'))
    def to_cuda(self, ort_device): raise RuntimeException(_message(1, 'FAIL', 'vectorphile runs ONNX models on the CPU only'))

    def to_dense(self):
        """The dense array (an addition: ONNX Runtime has no such method)"""
        out = _np.zeros(tuple(self._shape), dtype=str(self._values.dtype)); flat = out.reshape(-1); vals = self._values.tolist()
        if self._indices is not None:
            idx = self._indices.tolist()
            if self._indices.ndim == 2:
                strides = [1] * len(self._shape)
                for i in range(len(self._shape) - 2, -1, -1): strides[i] = strides[i + 1] * self._shape[i + 1]
                idx = [sum(a * b for a, b in zip(row, strides)) for row in idx]
            for i, v in zip(idx, vals): flat[i] = v
        else:
            inner, outer, cols = self._inner.tolist(), self._outer.tolist(), self._shape[1]
            for r in range(len(outer) - 1):
                for k in range(outer[r], outer[r + 1]): flat[r * cols + inner[k]] = vals[k]
        return flat.reshape(tuple(self._shape))


class _View:
    def __init__(self, **parts): self.__dict__.update(parts)


class OrtValue:
    """A value given to or returned by a session: a tensor, a sequence of tensors or a sparse tensor"""
    def __init__(self, ortvalue, numpy_obj=None): self._v = ortvalue._v if isinstance(ortvalue, OrtValue) else ortvalue; self._numpy_obj = numpy_obj

    @classmethod
    def ortvalue_from_numpy(cls, numpy_obj, device_type='cpu', device_id=0, vendor_id=-1):
        if str(device_type).lower() != 'cpu': raise RuntimeException(_message(1, 'FAIL', 'vectorphile runs ONNX models on the CPU only'))
        return cls(_array(numpy_obj), numpy_obj)

    @classmethod
    def ortvalue_from_numpy_with_onnx_type(cls, data, onnx_element_type):
        if onnx_element_type not in _BY_ELEMENT: raise InvalidArgument(_message(2, 'INVALID_ARGUMENT', 'ONNX element type %r is not supported' % (onnx_element_type,)))
        a = _array(data)
        if a.dtype.itemsize != _np.dtype(_BY_ELEMENT[onnx_element_type]).itemsize: raise InvalidArgument(_message(2, 'INVALID_ARGUMENT', 'the array and the ONNX type have elements of different sizes'))
        return cls(_np.frombuffer(a.tobytes(), dtype=_BY_ELEMENT[onnx_element_type]).reshape(a.shape), data)

    @classmethod
    def ortvalue_from_shape_and_type(cls, shape, element_type='float32', device_type='cpu', device_id=0, vendor_id=-1):
        if str(device_type).lower() != 'cpu': raise RuntimeException(_message(1, 'FAIL', 'vectorphile runs ONNX models on the CPU only'))
        dtype = _BY_ELEMENT[element_type] if isinstance(element_type, int) else str(_np.dtype(element_type))
        return cls(_np.zeros(tuple(int(s) for s in shape), dtype=dtype))

    @classmethod
    def ort_value_from_sparse_tensor(cls, sparse_tensor): return cls(sparse_tensor)
    @classmethod
    def from_dlpack(cls, data, is_bool_tensor=False):
        a = _array(data if not hasattr(data, '__dlpack__') or hasattr(data, 'shape') else _np.from_dlpack(data))
        return cls(a.astype('bool') if is_bool_tensor else a)

    def has_value(self): return self._v is not None
    def is_tensor(self): return isinstance(self._v, _np.ndarray)
    def is_sparse_tensor(self): return isinstance(self._v, SparseTensor)
    def is_tensor_sequence(self): return isinstance(self._v, list)
    def as_sparse_tensor(self):
        if not self.is_sparse_tensor(): raise RuntimeException(_message(1, 'FAIL', 'the value is not a sparse tensor'))
        return self._v
    def numpy(self):
        if self.is_tensor_sequence(): return [_np.asarray(x) for x in self._v]
        if self.is_sparse_tensor(): raise RuntimeException(_message(1, 'FAIL', 'a sparse tensor has no dense array: use as_sparse_tensor()'))
        return self._v
    def shape(self): return list(self._v.dense_shape()) if self.is_sparse_tensor() else list(self._v.shape)
    def data_type(self): return self._v.data_type() if self.is_sparse_tensor() else 'seq(%s)' % _TYPES[str(self._v[0].dtype)] if self.is_tensor_sequence() else _TYPES[str(self._v.dtype)]
    def element_type(self): return _ELEMENT[str((self._v.values() if self.is_sparse_tensor() else self._v).dtype)]
    def device_name(self): return 'cpu'
    def tensor_size_in_bytes(self): return int(self._v.size) * int(self._v.dtype.itemsize)
    def data_ptr(self): return id(self._v)
    def update_inplace(self, np_arr):
        a = _array(np_arr)
        if tuple(a.shape) != tuple(self._v.shape) or str(a.dtype) != str(self._v.dtype): raise InvalidArgument(_message(2, 'INVALID_ARGUMENT', 'the new values must have the shape and type of the old ones'))
        self._v[...] = a
    def to_dlpack(self): return self._v.__dlpack__() if hasattr(self._v, '__dlpack__') else self._v
    def __dlpack__(self, stream=None): return self.to_dlpack()
    def __dlpack_device__(self): return (1, 0)
    def _get_c_value(self): return self


def _array(x):
    """Any array-like as a vectorphile array, without needing the library it came from"""
    if isinstance(x, OrtValue): return x.numpy()
    if isinstance(x, _vp.Tensor): return _np.asarray(x.detach()._cpu_data())
    if isinstance(x, _np.ndarray): return x
    if hasattr(x, 'dtype') and hasattr(x, 'tobytes') and hasattr(x, 'shape') and str(x.dtype) in _TYPES:      # for instance a NumPy array
        return _np.frombuffer(x.tobytes(), dtype=str(x.dtype)).reshape(tuple(x.shape))
    return _np.asarray(x)


# ── what a model says about itself ──────────────────────────────────────

class NodeArg:
    """An input or output of a model: its name, its type ('tensor(float)') and its shape (names or None for sizes left open)"""
    def __init__(self, name, type, shape): self._name, self._type, self._shape = name, type, shape      # noqa: A002
    name = property(lambda self: self._name)
    type = property(lambda self: self._type)
    shape = property(lambda self: None if self._shape is None else list(self._shape))
    def __repr__(self): return 'NodeArg(name=%r, type=%r, shape=%r)' % (self._name, self._type, self.shape)
    def __iter__(self): return iter((self._name, self._type, self._shape))        # it still unpacks like vectorphile.onnx's own


class ModelMetadata:
    def __init__(self, **k): self.__dict__.update(k)
    def __repr__(self): return 'ModelMetadata(producer_name=%r, graph_name=%r, version=%d)' % (self.producer_name, self.graph_name, self.version)


def _metadata(raw, graph):
    out = dict(producer_name='', graph_name=graph.name, domain='', description='', graph_description=graph.doc, version=0, custom_metadata_map={})
    for k, v in _fields(raw):
        if k == 2 and not isinstance(v, int): out['producer_name'] = _text(v)
        elif k == 4 and not isinstance(v, int): out['domain'] = _text(v)
        elif k == 5 and isinstance(v, int): out['version'] = v
        elif k == 6 and not isinstance(v, int): out['description'] = _text(v)
        elif k == 14 and not isinstance(v, int):
            e = dict(_fields(v)); out['custom_metadata_map'][_text(e.get(1, b''))] = _text(e.get(2, b''))
    return ModelMetadata(**out)


# ── options ────────────────────────────────────────────────────────

class _Config:
    def _entries(self): return self.__dict__.setdefault('_config', {})


class SessionOptions(_Config):
    """How a session is made. Threads, memory arenas and the execution mode are kept and reported; vectorphile's engine
    does its own threading. What changes behaviour: graph_optimization_level, enable_profiling, profile_file_prefix,
    optimized_model_filepath, free dimension overrides and added initializers."""

    def __init__(self):
        self.enable_cpu_mem_arena = True; self.enable_mem_pattern = True; self.enable_mem_reuse = True; self.enable_profiling = False
        self.execution_mode = ExecutionMode.ORT_SEQUENTIAL; self.execution_order = ExecutionOrder.DEFAULT; self.graph_optimization_level = GraphOptimizationLevel.ORT_ENABLE_ALL
        self.inter_op_num_threads = 0; self.intra_op_num_threads = 0; self.log_severity_level = -1; self.log_verbosity_level = 0; self.logid = ''
        self.optimized_model_filepath = ''; self.profile_file_prefix = 'onnxruntime_profile_'; self.use_deterministic_compute = False; self.use_per_session_threads = True
        self._dims, self._denotations, self._initializers, self._providers = {}, {}, {}, []

    def add_session_config_entry(self, key, value): self._entries()[str(key)] = str(value)
    def get_session_config_entry(self, key):
        if key not in self._entries(): raise RuntimeError('Session config entry %r was not found.' % (key,))
        return self._entries()[key]
    def add_free_dimension_override_by_name(self, name, value): self._dims[str(name)] = int(value)
    def add_free_dimension_override_by_denotation(self, denotation, value): self._denotations[str(denotation)] = int(value)
    def add_initializer(self, name, ort_value): self._initializers[str(name)] = _array(ort_value)
    def add_external_initializers(self, names, ort_values):
        for n, v in zip(names, ort_values): self.add_initializer(n, v)
    def add_external_initializers_from_files_in_memory(self, names, buffers, lengths): self.__dict__.setdefault('_files', {}).update({n: bytes(b)[:int(k)] for n, b, k in zip(names, buffers, lengths)})
    def add_provider(self, name, options=None): self._providers.append((name, dict(options or {})))
    def add_provider_for_devices(self, devices, options=None): self._providers.append((_PROVIDER, dict(options or {})))
    def has_providers(self): return bool(self._providers)
    def register_custom_ops_library(self, path): raise NotImplemented(_message(9, 'NOT_IMPLEMENTED', 'custom operator libraries are compiled for ONNX Runtime itself and cannot be loaded by vectorphile'))
    def set_provider_selection_policy(self, policy): self._policy = policy
    def set_provider_selection_policy_delegate(self, delegate): self._policy = delegate
    def set_load_cancellation_flag(self, value): self._cancel = bool(value)
    def set_ep_context_data_read_func(self, func): self._ep_read = func
    def clear_ep_context_data_read_func(self): self._ep_read = None


class RunOptions(_Config):
    """Options of one run. `terminate = True` stops a run at its next node."""
    def __init__(self):
        self.log_severity_level = -1; self.log_verbosity_level = 0; self.logid = ''; self.terminate = False; self.only_execute_path_to_fetches = False; self._adapters = []

    def add_run_config_entry(self, key, value): self._entries()[str(key)] = str(value)
    def get_run_config_entry(self, key):
        if key not in self._entries(): raise RuntimeError('Run config entry %r was not found.' % (key,))
        return self._entries()[key]
    def add_active_adapter(self, adapter): self._adapters.append(adapter)


# ── sessions ───────────────────────────────────────────────────────

def _providers(providers, provider_options=None):
    """(names that will be used, their options): only the CPU provider exists, others are dropped with a warning"""
    names, options = [], {}
    given = list(providers or [_PROVIDER]); opts = list(provider_options or [])
    if provider_options is not None and len(opts) != len(given): raise ValueError("'providers' and 'provider_options' should be the same length if both are given.")
    for i, p in enumerate(given):
        name, o = (p[0], dict(p[1])) if isinstance(p, (tuple, list)) else (p, dict(opts[i]) if i < len(opts) else {})
        if name == _PROVIDER: names.append(name); options[name] = o
        else: warnings.warn("Specified provider '%s' is not in available provider names. Available providers: '%s'" % (name, _PROVIDER), UserWarning, stacklevel=3)
    if _PROVIDER not in names: names.append(_PROVIDER); options[_PROVIDER] = {}
    return names, options


class InferenceSession(_rt.InferenceSession):
    """A loaded model, with the interface of onnxruntime.InferenceSession"""

    def __init__(self, path_or_bytes, sess_options=None, providers=None, provider_options=None, **kwargs):
        self._sess_options = sess_options if sess_options is not None else SessionOptions(); o = self._sess_options
        self._provider_names, self._provider_options = _providers(providers or [p for p, _ in o._providers] or None, provider_options)
        self._fallback, self._profile, self._profile_start = True, None, 0
        if isinstance(path_or_bytes, (str, os.PathLike)):
            self._model_path = os.fspath(path_or_bytes)
            if not os.path.isfile(self._model_path): raise NoSuchFile(_message(3, 'NO_SUCHFILE', "Load model from %s failed. File doesn't exist" % (self._model_path,)))
            with open(self._model_path, 'rb') as f: raw = f.read()
        elif isinstance(path_or_bytes, (bytes, bytearray, memoryview)): self._model_path, raw = None, bytes(path_or_bytes)
        elif hasattr(path_or_bytes, 'SerializeToString'): self._model_path, raw = None, path_or_bytes.SerializeToString()       # an onnx.ModelProto
        else: raise TypeError('Unable to load from type %r' % (type(path_or_bytes),))
        try: super().__init__(raw if self._model_path is None else self._model_path)
        except NotImplementedError as e: raise _UnknownOperator(_message(10, 'INVALID_GRAPH', str(e))) from e
        except (ValueError, IndexError, KeyError, UnicodeDecodeError, OverflowError) as e: raise InvalidProtobuf(_message(7, 'INVALID_PROTOBUF', 'Load model failed: %s' % (e,))) from e
        g = self._graph
        for name, value in o._initializers.items():
            if name not in g.constants: raise InvalidArgument(_message(2, 'INVALID_ARGUMENT', 'the model has no initializer %r' % (name,)))
            g.constants[name] = _vp.tensor(value)
        self._meta = _metadata(raw, g)
        fix = lambda arg: NodeArg(arg.name, arg.type, None if arg.shape is None else [o._dims.get(s, s) if isinstance(s, str) else s for s in arg.shape])      # noqa: E731
        g.inputs = [fix(a) for a in g.inputs]; g.outputs = [fix(a) for a in g.outputs]; g.overridable = [fix(a) for a in g.overridable]
        self.folded_nodes = g.fold(self.opset) if int(o.graph_optimization_level) != 0 else 0
        if o.optimized_model_filepath:
            with open(o.optimized_model_filepath, 'wb') as f: f.write(raw)
        if o.enable_profiling: self._profile, self._profile_start = [], time.time_ns()

    # what the model says about itself
    def get_inputs(self): return list(self._graph.inputs)
    def get_outputs(self): return list(self._graph.outputs)
    def get_overridable_initializers(self): return list(self._graph.overridable)
    def get_modelmeta(self): return self._meta
    def get_session_options(self): return self._sess_options
    def get_providers(self): return list(self._provider_names)
    def get_provider_options(self): return {k: dict(v) for k, v in self._provider_options.items()}
    def set_providers(self, providers=None, provider_options=None): self._provider_names, self._provider_options = _providers(providers, provider_options)
    def enable_fallback(self): self._fallback = True
    def disable_fallback(self): self._fallback = False
    def get_input_memory_infos(self): return [OrtMemoryInfo('Cpu') for _ in self._graph.inputs]
    def get_output_memory_infos(self): return [OrtMemoryInfo('Cpu') for _ in self._graph.outputs]
    def get_input_epdevices(self): return [None for _ in self._graph.inputs]
    def get_provider_graph_assignment_info(self): return [{'provider': _PROVIDER, 'nodes': len(self._graph.nodes)}]
    def set_ep_dynamic_options(self, options): self._provider_options.setdefault(_PROVIDER, {}).update(options)
    def release_captured_graph(self): return None

    # running
    def run(self, output_names, input_feed, run_options=None):
        """The outputs with these names (all of them for None), as arrays, for inputs given by name"""
        if run_options is not None and run_options.terminate: raise RuntimeException(_message(1, 'FAIL', 'Exiting due to terminate flag being set to true.'))
        g = self._graph; needed = [a.name for a in g.inputs]; missing = [n for n in needed if n not in input_feed]
        if missing: raise ValueError('Required inputs (%s) are missing from input feed (%s).' % (missing, list(input_feed)))
        for n in input_feed:
            if n not in needed and n not in {a.name for a in g.overridable}: raise InvalidArgument(_message(2, 'INVALID_ARGUMENT', 'Invalid input name: %s' % (n,)))
        feed = {k: _array(v) for k, v in input_feed.items()}; before = _rt._PROFILE
        if self._profile is not None: _rt._PROFILE = self._profile
        try: return super().run(output_names, feed, run_options)
        except InvalidArgument: raise
        except (ValueError, TypeError) as e: raise InvalidArgument(_message(2, 'INVALID_ARGUMENT', str(e))) from e
        finally: _rt._PROFILE = before

    def run_with_ort_values(self, output_names, input_dict_ort_values, run_options=None):
        return [OrtValue(v) for v in self.run(output_names, {k: v.numpy() for k, v in input_dict_ort_values.items()}, run_options)]

    def run_with_ortvaluevector(self, run_options, feed_names, feeds, fetch_names, fetches, fetch_devices):
        fetches[:] = [OrtValue(v) for v in self.run(list(fetch_names), dict(zip(feed_names, feeds)), run_options)]

    def run_async(self, output_names, input_feed, callback, user_data, run_options=None):
        """Runs on another thread, then calls callback(results, user_data, error message)"""
        def work():
            try: callback(self.run(output_names, input_feed, run_options), user_data, '')
            except Exception as e:      # noqa: BLE001  (the error goes to the callback, as in ONNX Runtime)
                callback(None, user_data, str(e))
        t = threading.Thread(target=work, daemon=True); t.start(); return t

    def io_binding(self): return IOBinding(self)

    def run_with_iobinding(self, iobinding, run_options=None):
        b = iobinding._iobinding if isinstance(iobinding, IOBinding) else iobinding
        names = list(b._outputs) or [o.name for o in self._graph.outputs]
        for name, value in zip(names, self.run(names, b._inputs, run_options)):
            target = b._outputs.get(name)
            if isinstance(target, OrtValue) and target.is_tensor() and tuple(target._v.shape) == tuple(value.shape) and str(target._v.dtype) == str(value.dtype): target._v[...] = value
            else: target = OrtValue(value)
            b._results[name] = target

    def create_ortvalue_from_shape_and_type(self, shape, element_type, device_type='cpu', device_id=0): return OrtValue.ortvalue_from_shape_and_type(shape, element_type, device_type, device_id)

    # profiling
    def get_profiling_start_time_ns(self): return self._profile_start

    def end_profiling(self):
        """Writes what every node took to a JSON file in Chrome's trace format and returns its name ('' when profiling was off)"""
        if self._profile is None: return ''
        path = '%s_%s.json' % (self._sess_options.profile_file_prefix, time.strftime('%Y-%m-%d_%H-%M-%S'))
        base = self._profile[0][2] if self._profile else 0
        events = [{'cat': 'Node', 'pid': os.getpid(), 'tid': threading.get_ident(), 'dur': d // 1000, 'ts': (t - base) // 1000, 'ph': 'X', 'name': '%s_kernel_time' % (name,),
                   'args': {'op_name': op, 'provider': _PROVIDER}} for op, name, t, d in self._profile]
        with open(path, 'w') as f: json.dump(events, f)
        self._profile = None
        return path


class SessionIOBinding:
    """Inputs and outputs bound to a session ahead of a run"""
    def __init__(self, session): self._session, self._inputs, self._outputs, self._results = session, {}, {}, {}

    def bind_input(self, name, device_type='cpu', device_id=0, element_type=None, shape=None, buffer_ptr=None):
        if isinstance(device_type, OrtValue): self._inputs[name] = device_type.numpy(); return
        if isinstance(buffer_ptr, int) or buffer_ptr is None: raise InvalidArgument(_message(2, 'INVALID_ARGUMENT', 'binding raw memory addresses is not supported: use bind_cpu_input or bind_ortvalue_input'))
        self._inputs[name] = _array(buffer_ptr)

    def bind_cpu_input(self, name, arr_on_cpu): self._inputs[name] = _array(arr_on_cpu)
    def bind_ortvalue_input(self, name, ortvalue): self._inputs[name] = ortvalue.numpy()
    def bind_output(self, name, device_type='cpu', device_id=0, element_type=None, shape=None, buffer_ptr=None):
        if str(device_type).lower() != 'cpu': raise RuntimeException(_message(1, 'FAIL', 'vectorphile runs ONNX models on the CPU only'))
        self._outputs[name] = None
    def bind_ortvalue_output(self, name, ortvalue): self._outputs[name] = ortvalue
    def synchronize_inputs(self): return None
    def synchronize_outputs(self): return None
    def get_outputs(self): return [self._results[n] for n in (list(self._outputs) or list(self._results))]
    def get_outputs_as_ortvaluevector(self): return self.get_outputs()
    def copy_outputs_to_cpu(self): return [v.numpy() for v in self.get_outputs()]
    def clear_binding_inputs(self): self._inputs.clear()
    def clear_binding_outputs(self): self._outputs.clear(); self._results.clear()


class IOBinding(SessionIOBinding):
    def __init__(self, session): super().__init__(session); self._iobinding = self


# ── functions ───────────────────────────────────────────────────────

def get_available_providers(): return [_PROVIDER]
def get_all_providers(): return list(_ALL_PROVIDERS)
def get_device(): return 'CPU'
def get_version_string(): return __version__
def get_build_info(): return 'vectorphile %s: ONNX models run by vectorphile.onnx on the CPU (interface of ONNX Runtime %s)' % (_vp.__version__, __version__)
def has_collective_ops(): return False
def set_seed(seed): _state['seed'] = int(seed); _np.random.seed(int(seed) % (2 ** 32))
def set_default_logger_severity(severity):
    if int(severity) not in (0, 1, 2, 3, 4): raise ValueError('severity must be 0 (verbose) to 4 (fatal)')
    _state['severity'] = int(severity)
def set_default_logger_verbosity(verbosity): _state['verbosity'] = int(verbosity)
def set_default_logger_callback(callback): _state['logger'] = callback
def enable_telemetry_events(): _state['telemetry'] = True       # vectorphile sends nothing either way
def disable_telemetry_events(): _state['telemetry'] = False


from vectorphile.onnxruntime import backend, capi       # noqa: E402,F401
