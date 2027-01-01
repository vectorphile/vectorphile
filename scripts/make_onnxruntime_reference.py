"""Write tests/onnxruntime_api_reference.json.gz: three small models and what ONNX Runtime's Python interface reports for them.

Run it with a Python that has numpy, onnx and onnxruntime installed; the test suite needs none of them.

    python scripts/make_onnxruntime_reference.py
"""
import base64
import gzip
import json
import os
import sys
import tempfile

import numpy as np
import onnx
import onnxruntime as ort
import onnxruntime.backend        # noqa: F401
from onnx import TensorProto as TP
from onnx import helper as H
from onnx import numpy_helper as NH

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ort.set_default_logger_severity(4)       # the models here are odd on purpose; their warnings are not needed
sys.path.insert(0, os.path.join(ROOT, 'tests'))
from onnxruntime_probe import probe        # noqa: E402


def linear():
    """Y = Relu(X @ W + (B + B)); W may be replaced by the caller, and B + B can be computed when the model is loaded"""
    W = NH.from_array(np.asarray([[1.0, 2.0], [3.0, -4.0], [0.5, 0.25]], dtype='float32'), 'W'); B = NH.from_array(np.asarray([0.5, -1.0], dtype='float32'), 'B')
    g = H.make_graph([H.make_node('Add', ['B', 'B'], ['B2'], name='double'), H.make_node('MatMul', ['X', 'W'], ['XW'], name='product'), H.make_node('Add', ['XW', 'B2'], ['Z'], name='shift'),
                      H.make_node('Relu', ['Z'], ['Y'], name='relu')], 'g1',
                     [H.make_tensor_value_info('X', TP.FLOAT, ['batch', 3]), H.make_tensor_value_info('W', TP.FLOAT, [3, 2])], [H.make_tensor_value_info('Y', TP.FLOAT, ['batch', 2])], [W, B], doc_string='graph doc')
    m = H.make_model(g, opset_imports=[H.make_opsetid('', 17)], producer_name='vp-test', domain='ai.test', model_version=7, doc_string='model doc', ir_version=8)
    H.set_model_props(m, {'author': 'someone', 'k': 'v'})
    onnx.checker.check_model(m); return m.SerializeToString()


def two():
    """S = Shape(B), T = Cast(A) * ReduceSum(B): whole numbers and fractions in, two outputs"""
    g = H.make_graph([H.make_node('Shape', ['B'], ['S']), H.make_node('Cast', ['A'], ['Af'], to=TP.FLOAT), H.make_node('ReduceSum', ['B'], ['R'], keepdims=0), H.make_node('Mul', ['Af', 'R'], ['T'])], 'g2',
                     [H.make_tensor_value_info('A', TP.INT64, [2]), H.make_tensor_value_info('B', TP.FLOAT, [None, 'n'])], [H.make_tensor_value_info('S', TP.INT64, [2]), H.make_tensor_value_info('T', TP.FLOAT, [2])])
    m = H.make_model(g, opset_imports=[H.make_opsetid('', 17)], ir_version=8); onnx.checker.check_model(m); return m.SerializeToString()


def unknown():
    g = H.make_graph([H.make_node('NoSuchOperator', ['X'], ['Y'])], 'g3', [H.make_tensor_value_info('X', TP.FLOAT, [1])], [H.make_tensor_value_info('Y', TP.FLOAT, [1])])
    return H.make_model(g, opset_imports=[H.make_opsetid('', 17)], ir_version=8).SerializeToString()


models = {'linear': linear(), 'two': two(), 'unknown': unknown()}
with tempfile.TemporaryDirectory() as folder: expected = probe(ort, np, models, folder)
path = os.path.join(ROOT, 'tests', 'onnxruntime_api_reference.json.gz')
with gzip.GzipFile(path, 'wb', mtime=0) as f:
    f.write(json.dumps({'onnxruntime': ort.__version__, 'models': {k: base64.b64encode(v).decode('ascii') for k, v in models.items()}, 'expected': expected}, sort_keys=True).encode('ascii'))
print('%d facts from ONNX Runtime %s -> %s' % (len(expected), ort.__version__, path))
for k, v in expected.items(): print(' ', k, '=', json.dumps(v)[:150])
