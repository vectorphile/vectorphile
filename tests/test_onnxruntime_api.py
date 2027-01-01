"""vectorphile.onnxruntime against ONNX Runtime's own Python interface.

tests/onnxruntime_api_reference.json.gz holds three small models and what ONNX Runtime 1.32.0 reported for them
through its interface: inputs, metadata, results, which error each mistake raises, defaults of the options, values,
bindings, profiling (scripts/make_onnxruntime_reference.py writes it).  tests/onnxruntime_probe.py asks vectorphile
the same questions here.
"""
import base64
import gzip
import json
import os
import sys
import warnings

import pytest

import vectorphile as vp
import vectorphile.numpy as np
from vectorphile import onnxruntime as ort

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from onnxruntime_probe import probe       # noqa: E402

with gzip.open(os.path.join(HERE, 'onnxruntime_api_reference.json.gz'), 'rt', encoding='ascii') as _f: REFERENCE = json.load(_f)
MODELS = {k: base64.b64decode(v) for k, v in REFERENCE['models'].items()}
EXPECTED = REFERENCE['expected']
X = np.asarray([[1.0, -2.0, 0.5], [0.25, 3.0, -1.0]], dtype='float32')


@pytest.fixture(scope='module')
def ours(tmp_path_factory): return probe(ort, np, MODELS, str(tmp_path_factory.mktemp('ort')))


@pytest.mark.parametrize('fact', sorted(EXPECTED))
def test_same_as_onnxruntime(ours, fact): assert ours[fact] == EXPECTED[fact]


def test_how_many_facts(): assert len(EXPECTED) >= 53 and REFERENCE['onnxruntime'] == ort.__version__


def test_every_name_of_the_scorecard_is_there():
    with gzip.open(os.path.join(os.path.dirname(HERE), 'scripts', 'scorecard', 'names.json.gz'), 'rt') as f: names = json.load(f)['onnxruntime']['names']
    missing = []
    for entry in names:
        target = ort
        try:
            for part in entry.split(' ')[-1].split('.')[1:]: target = getattr(target, part)
        except AttributeError: missing.append(entry)
    assert len(names) >= 144 and not missing


def test_reached_from_vectorphile_and_under_onnxruntimes_module_paths():
    assert vp.onnxruntime is ort
    from vectorphile.onnxruntime.capi import onnxruntime_inference_collection as collection
    from vectorphile.onnxruntime.capi import onnxruntime_pybind11_state as state
    assert collection.InferenceSession is ort.InferenceSession and collection.OrtValue is ort.OrtValue and state.InvalidArgument is ort.InvalidArgument and state.SessionOptions is ort.SessionOptions


def test_errors_are_also_the_plain_python_errors():
    s = ort.InferenceSession(MODELS['linear'])
    with pytest.raises(ValueError, match="Required inputs"): s.run(None, {})
    with pytest.raises(TypeError): s.run(None, {'X': X.astype('float64')})
    with pytest.raises(ort.InvalidArgument, match='INVALID_ARGUMENT'): s.run(None, {'X': X, 'extra': X})
    with pytest.raises(FileNotFoundError): ort.InferenceSession('no/such/model.onnx')
    with pytest.raises(NotImplementedError, match='NoSuchOperator'): ort.InferenceSession(MODELS['unknown'])
    with pytest.raises(TypeError): ort.InferenceSession(12)


def test_a_provider_that_is_not_there_falls_back_with_a_warning():
    with pytest.warns(UserWarning, match='CUDAExecutionProvider'): s = ort.InferenceSession(MODELS['linear'], providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
    assert s.get_providers() == ['CPUExecutionProvider']
    with warnings.catch_warnings():
        warnings.simplefilter('error'); s = ort.InferenceSession(MODELS['linear'], providers=[('CPUExecutionProvider', {'arena_extend_strategy': 'kSameAsRequested'})])
    assert s.get_provider_options() == {'CPUExecutionProvider': {'arena_extend_strategy': 'kSameAsRequested'}}
    with pytest.raises(ValueError): ort.InferenceSession(MODELS['linear'], providers=['CPUExecutionProvider'], provider_options=[{}, {}])
    with pytest.raises(ort.RuntimeException): ort.OrtValue.ortvalue_from_numpy(X, 'cuda')
    with pytest.raises(ort.RuntimeException): ort.OrtDevice.make('cuda', 0)
    assert ort.OrtDevice.make('cpu', 0).device_type() == ort.OrtDevice.cpu() and ort.get_available_providers() == ['CPUExecutionProvider'] and not ort.has_collective_ops()


def test_nodes_with_fixed_inputs_are_computed_once_when_the_session_is_made():
    on = ort.InferenceSession(MODELS['linear']); options = ort.SessionOptions(); options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    off = ort.InferenceSession(MODELS['linear'], options)
    assert on.folded_nodes == 1 and off.folded_nodes == 0 and len(on._graph.nodes) == 3 and len(off._graph.nodes) == 4
    assert np.array_equal(on.run(None, {'X': X})[0], off.run(None, {'X': X})[0])
    w = np.ones((3, 2), dtype='float32')        # W may be replaced by the caller, so nothing that depends on it was fixed
    assert np.allclose(on.run(None, {'X': X, 'W': w})[0], np.maximum(X @ w + np.asarray([1.0, -2.0], dtype='float32'), 0))


def test_a_run_can_be_stopped_and_the_optimized_model_saved(tmp_path):
    options = ort.SessionOptions(); options.optimized_model_filepath = str(tmp_path / 'saved.onnx')
    s = ort.InferenceSession(MODELS['linear'], options); stop = ort.RunOptions(); stop.terminate = True
    with pytest.raises(ort.RuntimeException, match='terminate'): s.run(None, {'X': X}, stop)
    again = ort.InferenceSession(str(tmp_path / 'saved.onnx'))
    assert np.array_equal(again.run(None, {'X': X})[0], s.run(None, {'X': X})[0]) and s.end_profiling() == ''


def test_values():
    v = ort.OrtValue.ortvalue_from_numpy(X.copy()); v.update_inplace(X * 2)
    assert np.array_equal(v.numpy(), X * 2) and v.tensor_size_in_bytes() == 24
    with pytest.raises(ort.InvalidArgument): v.update_inplace(np.zeros((3, 3), dtype='float32'))
    assert np.array_equal(ort.OrtValue.ortvalue_from_numpy(vp.tensor([1.0, 2.0])).numpy(), np.asarray([1.0, 2.0], dtype='float32'))
    as16 = ort.OrtValue.ortvalue_from_numpy_with_onnx_type(np.asarray([1, 2], dtype='uint16'), 10)
    assert as16.data_type() == 'tensor(float16)' and as16.shape() == [2]
    with pytest.raises(ort.InvalidArgument): ort.OrtValue.ortvalue_from_numpy_with_onnx_type(np.asarray([1, 2], dtype='uint8'), 10)
    seq = ort.OrtValue([np.zeros((2,), dtype='float32'), np.ones((3,), dtype='float32')])
    assert seq.is_tensor_sequence() and seq.data_type() == 'seq(tensor(float))' and [list(a.shape) for a in seq.numpy()] == [[2], [3]]


def test_sparse_tensors():
    coo = ort.SparseTensor.sparse_coo_from_numpy(np.asarray([3, 4], dtype='int64'), np.asarray([1.5, 2.5, 3.5], dtype='float32'), np.asarray([1, 6, 11], dtype='int64'))
    assert coo.dense_shape() == [3, 4] and coo.format() == ort.OrtSparseFormat.ORT_SPARSE_COO and coo.data_type() == 'sparse_tensor(float)' and coo.device_name() == 'cpu'
    assert coo.to_dense().tolist() == [[0, 1.5, 0, 0], [0, 0, 2.5, 0], [0, 0, 0, 3.5]] and coo.as_coo_view().indices().tolist() == [1, 6, 11]
    pairs = ort.SparseTensor.sparse_coo_from_numpy(np.asarray([3, 4], dtype='int64'), np.asarray([1.5, 2.5], dtype='float32'), np.asarray([[0, 1], [2, 3]], dtype='int64'))
    assert pairs.to_dense().tolist() == [[0, 1.5, 0, 0], [0, 0, 0, 0], [0, 0, 0, 2.5]]
    csr = ort.SparseTensor.sparse_csr_from_numpy(np.asarray([2, 3], dtype='int64'), np.asarray([1.0, 2.0, 3.0], dtype='float32'), np.asarray([0, 2, 1], dtype='int64'), np.asarray([0, 2, 3], dtype='int64'))
    assert csr.to_dense().tolist() == [[1, 0, 2], [0, 3, 0]] and csr.format() == ort.OrtSparseFormat.ORT_SPARSE_CSRC and csr.as_csrc_view().outer().tolist() == [0, 2, 3]
    with pytest.raises(ort.RuntimeException): csr.as_coo_view()
    value = ort.OrtValue.ort_value_from_sparse_tensor(coo)
    assert value.is_sparse_tensor() and not value.is_tensor() and value.shape() == [3, 4] and value.as_sparse_tensor() is coo


def test_the_backend_interface():
    rep = ort.backend.prepare(MODELS['linear'], 'CPU'); want = ort.InferenceSession(MODELS['linear']).run(None, {'X': X})[0]
    assert np.array_equal(rep.run(X)[0], want) and np.array_equal(rep.run({'X': X})[0], want) and np.array_equal(ort.backend.run(MODELS['linear'], [X])[0], want)
    assert ort.backend.supports_device('CPU') and not ort.backend.supports_device('CUDA:0')
    assert ort.backend.is_compatible(MODELS['linear']) and not ort.backend.is_compatible(MODELS['unknown']) and not ort.backend.is_compatible(MODELS['linear'], 'CUDA')
    with pytest.raises(RuntimeError): ort.backend.prepare(MODELS['linear'], 'CUDA')
    with pytest.raises(RuntimeError): rep.run([X, X])


def test_numpy_arrays_go_in_directly():
    real = pytest.importorskip('numpy')
    s = ort.InferenceSession(MODELS['linear']); x = real.asarray(X.tolist(), dtype='float32')
    assert np.array_equal(s.run(None, {'X': x})[0], s.run(None, {'X': X})[0])
    assert ort.OrtValue.ortvalue_from_numpy(x).shape() == [2, 3]


def test_small_things():
    ort.set_seed(3); ort.set_default_logger_severity(3); ort.set_default_logger_verbosity(0); ort.disable_telemetry_events(); ort.enable_telemetry_events()
    with pytest.raises(ValueError): ort.set_default_logger_severity(9)
    with pytest.raises(NotImplementedError): ort.SessionOptions().register_custom_ops_library('custom.dll')
    assert 'vectorphile' in ort.get_build_info() and repr(ort.GraphOptimizationLevel.ORT_ENABLE_ALL) == '<GraphOptimizationLevel.ORT_ENABLE_ALL: 99>'
    assert ort.GraphOptimizationLevel(1) == ort.GraphOptimizationLevel.ORT_ENABLE_BASIC and ort.GraphOptimizationLevel(1).name == 'ORT_ENABLE_BASIC'
    s = ort.InferenceSession(MODELS['linear']); name, kind, shape = s.get_inputs()[0]
    assert (name, kind, shape) == ('X', 'tensor(float)', ['batch', 3]) and repr(s.get_inputs()[0]) == "NodeArg(name='X', type='tensor(float)', shape=['batch', 3])"
    s.disable_fallback(); s.enable_fallback(); s.set_providers(['CPUExecutionProvider'])
    assert len(s.get_input_memory_infos()) == 1 and repr(ort.OrtMemoryInfo('Cpu')) == "OrtMemoryInfo('Cpu', id=0)"
