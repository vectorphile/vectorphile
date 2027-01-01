"""Write tests/onnx_reference.json.gz: small ONNX models, their inputs, and what ONNX Runtime itself returns for them.

Run it with a Python that has onnx and onnxruntime installed; the test suite needs neither.

    python scripts/make_onnx_reference.py
"""
import base64
import gzip
import json
import math
import os

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto as TP
from onnx import helper as H

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def fill(shape, seed=1, scale=1.0, dtype='float32'):
    n = int(np.prod(shape)) if shape else 1
    v = [scale * math.sin(seed * 1.37 + 0.91 * i) + 0.1 * math.cos(seed + 2.3 * i) for i in range(n)]
    return np.asarray(v, dtype='float64').reshape(shape).astype(dtype)


def ints(shape, seed=1, lo=0, hi=10, dtype='int64'):
    n = int(np.prod(shape)) if shape else 1
    return np.asarray([lo + (7 * i * i + 3 * i + seed * 5) % (hi - lo) for i in range(n)], dtype=dtype).reshape(shape)


A = lambda v, dtype='float32': np.asarray(v, dtype=dtype)       # noqa: E731
I = lambda v: np.asarray(v, dtype='int64')                        # noqa: E731
CASES = []


def case(name, op, inputs, outs=1, opset=21, domain='', tol=1e-5, check='values', consts=(), **attrs):
    CASES.append(dict(name=name, op=op, inputs=inputs, outs=outs, opset=opset, domain=domain, tol=tol, check=check, consts=consts, attrs=attrs))


X = fill((2, 3, 4), 1); Y = fill((2, 3, 4), 2); IMG = fill((1, 2, 6, 6), 3); U8 = ints((2, 6), 2, 0, 255, 'uint8'); V8 = ints((2, 6), 3, 0, 255, 'uint8')

# element by element
for op in 'Abs Neg Exp Sin Cos Tan Atan Sinh Cosh Tanh Asinh Erf Sign Floor Ceil Round Relu Sigmoid Softplus Softsign Mish HardSwish Identity'.split(): case(op, op, [X * 2])
for op in 'Log Sqrt Reciprocal'.split(): case(op, op, [np.abs(X) + 0.5])
for op in 'Asin Acos Atanh'.split(): case(op, op, [X * 0.8])
case('Acosh', 'Acosh', [np.abs(X) + 1.5])
for op in 'Add Sub Mul Div Pow Max Min Sum Mean'.split(): case(op, op, [np.abs(X) + 0.5, np.abs(Y[:, :1]) + 0.5])
for op in 'Equal Less LessOrEqual Greater GreaterOrEqual'.split(): case(op, op, [ints((2, 3), 1, 0, 3, 'int32'), ints((2, 3), 2, 0, 3, 'int32')])
for op in 'And Or Xor'.split(): case(op, op, [ints((2, 3), 1, 0, 2).astype(bool), ints((2, 3), 2, 0, 2).astype(bool)])
case('Not', 'Not', [ints((2, 3), 1, 0, 2).astype(bool)])
case('Div ints', 'Div', [I([7, -7, 9, -9]), I([2, 2, -4, -4])]); case('Mod', 'Mod', [I([7, -7, 9, -9]), I([2, 3, -4, -4])]); case('Mod fmod', 'Mod', [A([7.5, -7.5, 9, -9]), A([2, 3, -4, -4])], fmod=1)
case('Elu', 'Elu', [X * 2], alpha=0.5); case('Celu', 'Celu', [X * 2], alpha=0.5); case('LeakyRelu', 'LeakyRelu', [X * 2], alpha=0.2); case('Selu', 'Selu', [X * 2])
case('HardSigmoid', 'HardSigmoid', [X * 4], alpha=0.3, beta=0.4); case('Gelu', 'Gelu', [X * 2]); case('Gelu tanh', 'Gelu', [X * 2], approximate='tanh'); case('PRelu', 'PRelu', [X * 2, A([0.1, 0.2, 0.3, 0.4])])
case('ThresholdedRelu', 'ThresholdedRelu', [X * 3], alpha=0.7); case('Shrink', 'Shrink', [X * 3], bias=0.2, lambd=0.6); case('Shrink plain', 'Shrink', [X * 3])
case('Softmax', 'Softmax', [X], axis=1); case('LogSoftmax', 'LogSoftmax', [X], axis=-1); case('Hardmax', 'Hardmax', [X], axis=1); case('Hardmax last', 'Hardmax', [X])
case('Clip', 'Clip', [X * 3, A(-0.5), A(0.7)]); case('Clip low', 'Clip', [X * 3, A(-0.5)]); case('Where', 'Where', [X > 0, X, Y]); case('IsNaN', 'IsNaN', [A([1.0, float('nan'), 3.0])]); case('IsInf', 'IsInf', [A([1.0, float('inf'), -float('inf')])])
case('Cast', 'Cast', [X * 10], to=TP.INT32); case('Cast to bool', 'Cast', [A([0.0, 0.3, -2.0])], to=TP.BOOL); case('CastLike', 'CastLike', [X * 10, I([1])])
for op in 'BitwiseAnd BitwiseOr BitwiseXor'.split(): case(op, op, [U8, V8])
case('BitwiseNot', 'BitwiseNot', [U8]); case('BitShift left', 'BitShift', [U8, ints((2, 6), 1, 0, 4, 'uint8')], direction='LEFT'); case('BitShift right', 'BitShift', [U8, ints((2, 6), 1, 0, 4, 'uint8')], direction='RIGHT')

# reductions, ordering
for op in 'ReduceSum ReduceMean ReduceMax ReduceMin ReduceProd ReduceL1 ReduceL2 ReduceLogSumExp ReduceSumSquare'.split():
    case(op, op, [X, I([1])]) if op == 'ReduceSum' or True else None
    case(op + ' all', op, [X], keepdims=0)
case('ReduceLogSum', 'ReduceLogSum', [np.abs(X) + 0.5, I([0, 2])], keepdims=0)
case('ArgMax', 'ArgMax', [X], axis=1); case('ArgMin', 'ArgMin', [X], axis=2, keepdims=0); case('ArgMax last', 'ArgMax', [A([1, 3, 3, 2])], axis=0, select_last_index=1)
case('TopK', 'TopK', [X, I([2])], outs=2, axis=1); case('TopK smallest', 'TopK', [X, I([2])], outs=2, axis=-1, largest=0)
case('CumSum', 'CumSum', [X, I(1)]); case('CumSum reverse', 'CumSum', [X, I(2)], reverse=1, exclusive=1)
case('NonZero', 'NonZero', [(X > 0).astype('float32')]); case('Unique', 'Unique', [I([2, 1, 1, 3, 4, 3])], outs=4); case('Unique unsorted', 'Unique', [A([2, 1, 1, 3, 4, 3])], outs=4, sorted=0)
case('Unique rows', 'Unique', [I([[1, 0], [1, 0], [0, 1], [1, 0]])], outs=4, axis=0)

# shapes
case('Reshape', 'Reshape', [X, I([4, -1])]); case('Reshape zero', 'Reshape', [X, I([0, -1])]); case('Flatten', 'Flatten', [X], axis=2); case('Transpose', 'Transpose', [X], perm=[2, 0, 1])
case('Squeeze', 'Squeeze', [X[:, :1], I([1])]); case('Unsqueeze', 'Unsqueeze', [X, I([0, 3])]); case('Concat', 'Concat', [X, Y], axis=1); case('Split', 'Split', [X, I([1, 3])], outs=2, axis=2)
case('Split even', 'Split', [X], outs=3, axis=1, num_outputs=3); case('Slice', 'Slice', [X, I([1, 0]), I([3, 4]), I([1, 2]), I([1, 2])]); case('Slice back', 'Slice', [X, I([-1]), I([-5]), I([2]), I([-1])])
case('Expand', 'Expand', [X[:, :1], I([2, 3, 4])]); case('Tile', 'Tile', [X, I([1, 2, 1])]); case('Shape', 'Shape', [X]); case('Shape part', 'Shape', [X], start=1); case('Size', 'Size', [X])
case('Pad', 'Pad', [X, I([0, 1, 2, 0, 0, 1])]); case('Pad reflect', 'Pad', [X, I([0, 1, 2, 0, 1, 1])], mode='reflect'); case('Pad edge', 'Pad', [X, I([0, 1, 2, 0, 1, 1])], mode='edge')
case('Pad value', 'Pad', [X, I([1, 1]), A(2.5), I([2])]); case('Gather', 'Gather', [X, I([[2, 0], [1, 1]])], axis=1); case('GatherElements', 'GatherElements', [X, ints((2, 3, 2), 1, 0, 4)], axis=2)
case('GatherND', 'GatherND', [X, I([[0, 1], [1, 2]])]); case('ScatterElements', 'ScatterElements', [X, ints((2, 3, 1), 1, 0, 4), Y[:, :, :1]], axis=2)
case('ScatterND', 'ScatterND', [X, I([[0, 1], [1, 2]]), fill((2, 4), 5)]); case('ScatterND add', 'ScatterND', [X, I([[0, 1], [0, 1]]), fill((2, 4), 5)], reduction='add')
case('OneHot', 'OneHot', [I([0, 2, 1]), I(3), A([0.5, 2.0])]); case('Range', 'Range', [A(1.0), A(6.0), A(1.5)]); case('ConstantOfShape', 'ConstantOfShape', [I([2, 3])], value=H.make_tensor('v', TP.FLOAT, [1], [1.5]))
case('Trilu', 'Trilu', [fill((4, 4), 1)]); case('Trilu lower', 'Trilu', [fill((4, 4), 1), I(-1)], upper=0); case('EyeLike', 'EyeLike', [fill((3, 4), 1)], k=1); case('EyeLike int', 'EyeLike', [fill((3, 3), 1)], dtype=TP.INT64)
case('Compress', 'Compress', [X, np.asarray([True, False, True])], axis=1); case('Compress flat', 'Compress', [X, np.asarray([True, False, True, True])])
case('ReverseSequence', 'ReverseSequence', [fill((4, 3, 2), 1), I([2, 4, 1])]); case('ReverseSequence batch first', 'ReverseSequence', [fill((3, 4, 2), 1), I([2, 4, 1])], batch_axis=0, time_axis=1)
case('DepthToSpace', 'DepthToSpace', [fill((1, 8, 2, 3), 1)], blocksize=2); case('DepthToSpace CRD', 'DepthToSpace', [fill((1, 8, 2, 3), 1)], blocksize=2, mode='CRD'); case('SpaceToDepth', 'SpaceToDepth', [fill((1, 2, 4, 6), 1)], blocksize=2)
case('CenterCropPad', 'CenterCropPad', [fill((5, 4), 1), I([3, 7])]); case('CenterCropPad axes', 'CenterCropPad', [fill((5, 4, 3), 1), I([2])], axes=[1])
case('Einsum', 'Einsum', [fill((2, 3), 1), fill((3, 4), 2)], equation='ij,jk->ik'); case('Det', 'Det', [fill((2, 3, 3), 1)])

# layers
W = fill((4, 2, 3, 3), 5, 0.5); B = fill((4,), 6)
case('Conv', 'Conv', [IMG, W, B]); case('Conv stride pad', 'Conv', [IMG, W], strides=[2, 2], pads=[1, 1, 1, 1]); case('Conv dilated', 'Conv', [IMG, W], dilations=[2, 2]); case('Conv same', 'Conv', [IMG, W], auto_pad='SAME_UPPER', strides=[2, 2])
case('Conv groups', 'Conv', [IMG, fill((4, 1, 3, 3), 5)], group=2); case('Conv 1d', 'Conv', [fill((2, 3, 8), 1), fill((2, 3, 3), 2)]); case('ConvTranspose', 'ConvTranspose', [IMG, fill((2, 3, 3, 3), 5, 0.5)], strides=[2, 2])
case('ConvTranspose pads', 'ConvTranspose', [IMG, fill((2, 3, 3, 3), 5, 0.5), fill((3,), 1)], strides=[2, 2], pads=[1, 1, 1, 1], output_padding=[1, 1])
case('MaxPool', 'MaxPool', [IMG], kernel_shape=[2, 2], strides=[2, 2]); case('MaxPool pads', 'MaxPool', [IMG], kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1]); case('MaxPool ceil', 'MaxPool', [IMG], kernel_shape=[3, 3], strides=[2, 2], ceil_mode=1)
case('AveragePool', 'AveragePool', [IMG], kernel_shape=[2, 2], strides=[2, 2]); case('AveragePool pads', 'AveragePool', [IMG], kernel_shape=[3, 3], pads=[1, 1, 1, 1]); case('AveragePool count', 'AveragePool', [IMG], kernel_shape=[3, 3], pads=[1, 1, 1, 1], count_include_pad=1)
case('GlobalAveragePool', 'GlobalAveragePool', [IMG]); case('GlobalMaxPool', 'GlobalMaxPool', [IMG]); case('GlobalLpPool', 'GlobalLpPool', [IMG], p=3); case('LpPool', 'LpPool', [IMG], kernel_shape=[2, 2], strides=[2, 2], p=2)
case('LpPool pads', 'LpPool', [IMG], kernel_shape=[3, 3], pads=[1, 1, 1, 1], p=1)
case('BatchNormalization', 'BatchNormalization', [IMG, A([1.5, 0.5]), A([0.1, -0.2]), A([0.3, -0.1]), A([0.8, 1.7])]); case('InstanceNormalization', 'InstanceNormalization', [IMG, A([1.5, 0.5]), A([0.1, -0.2])])
case('LayerNormalization', 'LayerNormalization', [X, fill((4,), 2) + 1.5, fill((4,), 3)]); case('GroupNormalization', 'GroupNormalization', [fill((2, 4, 3, 3), 1), A([1, 2, 0.5, 1.5]), A([0, 0.1, 0.2, 0.3])], num_groups=2)
case('LRN', 'LRN', [fill((1, 5, 3, 3), 1)], size=3); case('LRN wide', 'LRN', [fill((1, 5, 3, 3), 1)], size=5, alpha=0.01, beta=0.5, bias=2.0); case('LpNormalization', 'LpNormalization', [X], axis=1); case('LpNormalization 1', 'LpNormalization', [X], p=1)
case('MeanVarianceNormalization', 'MeanVarianceNormalization', [IMG]); case('Gemm', 'Gemm', [fill((3, 4), 1), fill((5, 4), 2), fill((5,), 3)], transB=1, alpha=0.5, beta=2.0); case('MatMul', 'MatMul', [fill((2, 3, 4), 1), fill((4, 5), 2)])
case('Dropout', 'Dropout', [X]); case('Resize nearest', 'Resize', [IMG, None, A([1, 1, 2, 2])], mode='nearest'); case('Resize linear', 'Resize', [IMG, None, A([1, 1, 1.5, 2])], mode='linear')
case('Resize sizes', 'Resize', [IMG, None, None, I([1, 2, 9, 4])], mode='linear', coordinate_transformation_mode='align_corners'); case('Resize cubic', 'Resize', [IMG, None, A([1, 1, 2, 2])], mode='cubic', tol=1e-4)
case('Resize asymmetric', 'Resize', [IMG, None, A([1, 1, 2, 3])], mode='nearest', coordinate_transformation_mode='asymmetric', nearest_mode='floor'); case('Upsample', 'Upsample', [IMG, A([1, 1, 2, 3])], opset=9, mode='nearest')
case('LSTM', 'LSTM', [fill((5, 2, 3), 1), fill((1, 16, 3), 2, 0.5), fill((1, 16, 4), 3, 0.5), fill((1, 32), 4, 0.2)], outs=3, hidden_size=4)
case('LSTM both ways', 'LSTM', [fill((5, 2, 3), 1), fill((2, 16, 3), 2, 0.5), fill((2, 16, 4), 3, 0.5)], outs=3, hidden_size=4, direction='bidirectional')
case('GRU', 'GRU', [fill((5, 2, 3), 1), fill((1, 12, 3), 2, 0.5), fill((1, 12, 4), 3, 0.5), fill((1, 24), 4, 0.2)], outs=2, hidden_size=4, linear_before_reset=1); case('GRU plain', 'GRU', [fill((5, 2, 3), 1), fill((1, 12, 3), 2, 0.5), fill((1, 12, 4), 3, 0.5)], outs=2, hidden_size=4)
case('RNN', 'RNN', [fill((5, 2, 3), 1), fill((1, 4, 3), 2, 0.5), fill((1, 4, 4), 3, 0.5), fill((1, 8), 4, 0.2)], outs=2, hidden_size=4)
case('GridSample', 'GridSample', [IMG, fill((1, 4, 5, 2), 7, 0.9)], tol=1e-4); case('GridSample nearest', 'GridSample', [IMG, fill((1, 4, 5, 2), 7, 0.9)], mode='nearest', padding_mode='border', align_corners=1, tol=1e-4)
case('AffineGrid', 'AffineGrid', [fill((2, 2, 3), 1), I([2, 3, 4, 5])], tol=1e-5); case('Col2Im', 'Col2Im', [fill((1, 8, 9), 1), I([4, 4]), I([2, 2])])

# windows and transforms
for op in ('HannWindow', 'HammingWindow', 'BlackmanWindow'):
    case(op, op, [I(8)]); case(op + ' symmetric', op, [I(9)], periodic=0, output_datatype=TP.DOUBLE)
case('DFT', 'DFT', [fill((2, 8, 1), 1)], tol=1e-4); case('DFT onesided', 'DFT', [fill((2, 8, 1), 1)], onesided=1, tol=1e-4); case('DFT complex', 'DFT', [fill((2, 8, 2), 1)], tol=1e-4); case('DFT inverse', 'DFT', [fill((2, 8, 2), 1)], inverse=1, tol=1e-4)
case('DFT length', 'DFT', [fill((2, 8, 1), 1), I(6)], tol=1e-4); case('STFT', 'STFT', [fill((1, 32, 1), 1), I(4), fill((8,), 2)], tol=1e-4); case('STFT full', 'STFT', [fill((1, 32, 1), 1), I(8), None, I(16)], onesided=0, tol=1e-4)
case('MelWeightMatrix', 'MelWeightMatrix', [I(6), I(32), I(8000), A(0.0), A(4000.0)])

# quantized
SC = A(0.05); ZP = np.asarray(120, dtype='uint8')
case('QuantizeLinear', 'QuantizeLinear', [X * 4, SC, ZP]); case('QuantizeLinear int8', 'QuantizeLinear', [X * 4, SC, np.asarray(-3, dtype='int8')]); case('QuantizeLinear per axis', 'QuantizeLinear', [X * 4, A([0.05, 0.1, 0.02]), np.asarray([1, 100, 200], dtype='uint8')], axis=1)
case('QuantizeLinear halves', 'QuantizeLinear', [A([0.5, 1.5, 2.5, -0.5, -1.5, 300.0, -300.0]), A(1.0), np.asarray(0, dtype='uint8')])
case('DequantizeLinear', 'DequantizeLinear', [U8, SC, ZP]); case('DequantizeLinear per axis', 'DequantizeLinear', [ints((2, 3, 2), 1, 0, 255, 'uint8'), A([0.05, 0.1, 0.02]), np.asarray([1, 100, 200], dtype='uint8')], axis=1)
case('DynamicQuantizeLinear', 'DynamicQuantizeLinear', [X * 4], outs=3); case('DynamicQuantizeLinear positive', 'DynamicQuantizeLinear', [np.abs(X) + 1.0], outs=3)
case('MatMulInteger', 'MatMulInteger', [ints((3, 4), 1, 0, 255, 'uint8'), ints((4, 2), 2, 0, 255, 'uint8'), np.asarray(12, dtype='uint8'), np.asarray(100, dtype='uint8')])
case('ConvInteger', 'ConvInteger', [ints((1, 2, 5, 5), 1, 0, 255, 'uint8'), ints((3, 2, 3, 3), 2, 0, 255, 'uint8'), np.asarray(10, dtype='uint8'), np.asarray(128, dtype='uint8')], pads=[1, 1, 1, 1])
case('QLinearMatMul', 'QLinearMatMul', [ints((3, 4), 1, 0, 255, 'uint8'), A(0.02), np.asarray(120, dtype='uint8'), ints((4, 2), 2, 0, 255, 'uint8'), A(0.03), np.asarray(110, dtype='uint8'), A(0.1), np.asarray(128, dtype='uint8')], tol=1.01)
case('QLinearConv', 'QLinearConv', [ints((1, 2, 5, 5), 1, 0, 255, 'uint8'), A(0.02), np.asarray(120, dtype='uint8'), ints((3, 2, 3, 3), 2, 0, 255, 'uint8'), A(0.01), np.asarray(128, dtype='uint8'), A(0.05), np.asarray(100, dtype='uint8'),
                              ints((3,), 3, -500, 500, 'int32')], pads=[1, 1, 1, 1], tol=1.01)

# detection
BOXES = A([[[0, 0, 1, 1], [0, 0.1, 1, 1.1], [0, -0.1, 1, 0.9], [0, 10, 1, 11], [0, 10.1, 1, 11.1], [0, 100, 1, 101]]]); SCORES = A([[[0.9, 0.75, 0.6, 0.95, 0.5, 0.3], [0.1, 0.8, 0.7, 0.2, 0.6, 0.9]]])
case('NonMaxSuppression', 'NonMaxSuppression', [BOXES, SCORES, I([3]), A([0.5]), A([0.0])]); case('NonMaxSuppression threshold', 'NonMaxSuppression', [BOXES, SCORES, I([2]), A([0.5]), A([0.55])])
case('NonMaxSuppression centers', 'NonMaxSuppression', [A([[[0.5, 0.5, 1, 1], [0.5, 0.6, 1, 1], [0.5, 10.5, 1, 1]]]), A([[[0.9, 0.75, 0.6]]]), I([3]), A([0.5])], center_point_box=1)
ROIS = A([[0, 0, 4, 4], [1, 1.5, 5, 4.5], [0.5, 0, 3, 6]])
case('RoiAlign', 'RoiAlign', [IMG, ROIS, I([0, 0, 0])], output_height=2, output_width=3, sampling_ratio=2, tol=1e-4); case('RoiAlign max', 'RoiAlign', [IMG, ROIS, I([0, 0, 0])], output_height=2, output_width=2, mode='max', spatial_scale=0.5, tol=1e-4)
case('RoiAlign old corners', 'RoiAlign', [IMG, ROIS, I([0, 0, 0])], output_height=3, output_width=2, coordinate_transformation_mode='output_half_pixel', tol=1e-4)

# losses
LOGITS = fill((4, 5), 1, 2.0); TARGET = I([1, 4, 0, 2])
case('SoftmaxCrossEntropyLoss', 'SoftmaxCrossEntropyLoss', [LOGITS, TARGET]); case('SoftmaxCrossEntropyLoss sum', 'SoftmaxCrossEntropyLoss', [LOGITS, TARGET], outs=2, reduction='sum')
case('SoftmaxCrossEntropyLoss weights', 'SoftmaxCrossEntropyLoss', [LOGITS, TARGET, A([0.5, 1, 2, 1, 3])], reduction='mean'); case('SoftmaxCrossEntropyLoss ignore', 'SoftmaxCrossEntropyLoss', [LOGITS, TARGET], reduction='none', ignore_index=4)
case('SoftmaxCrossEntropyLoss images', 'SoftmaxCrossEntropyLoss', [fill((2, 3, 2, 2), 1), ints((2, 2, 2), 1, 0, 3)]); case('NegativeLogLikelihoodLoss', 'NegativeLogLikelihoodLoss', [LOGITS, TARGET])
case('NegativeLogLikelihoodLoss weights', 'NegativeLogLikelihoodLoss', [LOGITS, TARGET, A([0.5, 1, 2, 1, 3])], reduction='sum')

# sequences
case('SequenceConstruct', 'SequenceConstruct', [X, Y]); case('SplitToSequence', 'SplitToSequence', [X], axis=1); case('SplitToSequence sizes', 'SplitToSequence', [X, I([1, 3])], axis=2); case('SplitToSequence squeezed', 'SplitToSequence', [X], axis=0, keepdims=0)

# random numbers: only the shape, the type and the range can agree
case('RandomNormal', 'RandomNormal', [], check='shape', shape=[200, 50], mean=2.0, scale=0.5, seed=1.0); case('RandomUniform', 'RandomUniform', [], check='shape', shape=[200, 50], low=-1.0, high=3.0, seed=1.0)
case('RandomNormalLike', 'RandomNormalLike', [fill((100, 100), 1)], check='shape', seed=1.0); case('RandomUniformLike', 'RandomUniformLike', [fill((100, 100), 1)], check='shape', seed=1.0)
case('Bernoulli', 'Bernoulli', [np.full((100, 100), 0.3, dtype='float32')], check='type', seed=1.0); case('Multinomial', 'Multinomial', [A([[0.0, 1.0, 2.0]] * 4)], check='shape', sample_size=500, seed=1.0)

# ai.onnx.ml
ML = 'ai.onnx.ml'; T = fill((5, 4), 1, 2.0)
case('Scaler', 'Scaler', [T], domain=ML, offset=[0.1, 0.2, 0.3, 0.4], scale=[2.0, 0.5, 1.0, 3.0]); case('Normalizer', 'Normalizer', [T], domain=ML, norm='L2'); case('Normalizer max', 'Normalizer', [T], domain=ML, norm='MAX'); case('Normalizer l1', 'Normalizer', [T], domain=ML, norm='L1')
case('Binarizer', 'Binarizer', [T], domain=ML, threshold=0.4); case('Imputer', 'Imputer', [A([[1, float('nan'), 3], [float('nan'), 5, 6]])], domain=ML, imputed_value_floats=[9.0, 8.0, 7.0], replaced_value_float=float('nan'))
case('Imputer zeros', 'Imputer', [A([[1, 0, 3], [0, 5, float('nan')]])], domain=ML, imputed_value_floats=[9.0, 8.0, 7.0]); case('Imputer one value', 'Imputer', [A([[1, -1, 3], [-1, 5, 6]])], domain=ML, imputed_value_floats=[9.0], replaced_value_float=-1.0)
case('ArrayFeatureExtractor', 'ArrayFeatureExtractor', [T, I([2, 0])], domain=ML); case('LinearRegressor', 'LinearRegressor', [T], domain=ML, coefficients=[0.5, -1.0, 2.0, 0.25], intercepts=[0.3])
case('LinearRegressor two', 'LinearRegressor', [T], domain=ML, coefficients=[0.5, -1.0, 2.0, 0.25, 1.0, 1.0, -1.0, 0.0], intercepts=[0.3, -0.2], targets=2)
case('LinearClassifier', 'LinearClassifier', [T], outs=2, domain=ML, coefficients=[0.5, -1.0, 2.0, 0.25, 1.0, 1.0, -1.0, 0.0, -0.5, 0.3, 0.1, 0.9], intercepts=[0.3, -0.2, 0.1], classlabels_ints=[3, 5, 9], post_transform='SOFTMAX')
case('LinearClassifier binary', 'LinearClassifier', [T], outs=2, domain=ML, coefficients=[0.5, -1.0, 2.0, 0.25], intercepts=[0.3], classlabels_ints=[0, 1], post_transform='LOGISTIC')
TREE = dict(nodes_treeids=[0, 0, 0, 0, 0, 1, 1, 1], nodes_nodeids=[0, 1, 2, 3, 4, 0, 1, 2], nodes_featureids=[0, 1, 0, 0, 0, 2, 0, 0], nodes_values=[0.2, -0.5, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0],
            nodes_modes=['BRANCH_LEQ', 'BRANCH_LT', 'LEAF', 'LEAF', 'LEAF', 'BRANCH_GT', 'LEAF', 'LEAF'], nodes_truenodeids=[1, 3, 0, 0, 0, 1, 0, 0], nodes_falsenodeids=[2, 4, 0, 0, 0, 2, 0, 0],
            nodes_missing_value_tracks_true=[0] * 8, nodes_hitrates=[1.0] * 8)
case('TreeEnsembleRegressor', 'TreeEnsembleRegressor', [T], domain=ML, n_targets=1, target_treeids=[0, 0, 0, 1, 1], target_nodeids=[2, 3, 4, 1, 2], target_ids=[0] * 5, target_weights=[1.5, -2.0, 0.5, 10.0, 20.0], base_values=[0.25], **TREE)
case('TreeEnsembleRegressor average', 'TreeEnsembleRegressor', [T], domain=ML, n_targets=1, target_treeids=[0, 0, 0, 1, 1], target_nodeids=[2, 3, 4, 1, 2], target_ids=[0] * 5, target_weights=[1.5, -2.0, 0.5, 10.0, 20.0], aggregate_function='AVERAGE', **TREE)
case('TreeEnsembleClassifier', 'TreeEnsembleClassifier', [T], outs=2, domain=ML, class_treeids=[0, 0, 0, 1, 1], class_nodeids=[2, 3, 4, 1, 2], class_ids=[0, 1, 2, 1, 2], class_weights=[1.5, 2.0, 0.5, 1.0, 2.5], classlabels_int64s=[10, 20, 30],
     post_transform='SOFTMAX', **TREE)
case('OneHotEncoder', 'OneHotEncoder', [I([[1, 5], [3, 1]])], domain=ML, cats_int64s=[1, 3, 5]); case('LabelEncoder', 'LabelEncoder', [I([1, 5, 3, 7])], domain=ML, opset=4, keys_int64s=[1, 3, 5], values_int64s=[10, 30, 50], default_int64=-1)
case('FeatureVectorizer', 'FeatureVectorizer', [T, T[:, :2]], domain=ML, inputdimensions=[4, 2])
case('SVMRegressor', 'SVMRegressor', [T], domain=ML, coefficients=[0.5, -1.0, 0.25], support_vectors=[float(v) for v in fill((3, 4), 2).reshape(-1)], n_supports=3, kernel_type='RBF', kernel_params=[0.3, 0.0, 3.0], rho=[0.1])


def pack(a):
    a = np.asarray(a)                       # (ascontiguousarray would turn a single number into an array of one)
    return {'dtype': str(a.dtype), 'shape': list(a.shape), 'bytes': base64.b64encode(a.astype(a.dtype.newbyteorder('<')).tobytes()).decode('ascii')}


def build(c):
    names = ['' if v is None else 'x%d' % i for i, v in enumerate(c['inputs'])]
    outs = ['y%d' % i for i in range(c['outs'])]
    node = H.make_node(c['op'], names, outs, domain=c['domain'], **c['attrs'])
    ins = [H.make_tensor_value_info(n, H.np_dtype_to_tensor_dtype(np.asarray(v).dtype), list(np.asarray(v).shape)) for n, v in zip(names, c['inputs']) if n]
    imports = [H.make_opsetid('', c['opset'] if c['domain'] == '' else 21)] + ([H.make_opsetid(c['domain'], c['opset'] if c['opset'] < 10 else 3)] if c['domain'] else [])
    m = H.make_model(H.make_graph([node], 'g', ins, [H.make_empty_tensor_value_info(o) for o in outs]), opset_imports=imports, ir_version=10)
    inferred = onnx.shape_inference.infer_shapes(m)
    found = {v.name: v for v in list(inferred.graph.value_info) + list(inferred.graph.output)}
    del m.graph.output[:]
    m.graph.output.extend([found[o] if o in found and found[o].type.WhichOneof('value') else H.make_empty_tensor_value_info(o) for o in outs])
    return m.SerializeToString(), {n: np.asarray(v) for n, v in zip(names, c['inputs']) if n}


def main():
    out, failed = [], []
    for c in CASES:
        try:
            raw, feeds = build(c)
            res = ort.InferenceSession(raw, providers=['CPUExecutionProvider']).run(None, feeds)
        except Exception as e:      # noqa: BLE001
            failed.append('%s: %s' % (c['name'], str(e)[:160])); continue
        out.append({'name': c['name'], 'op': (c['domain'] + '.' if c['domain'] else '') + c['op'], 'model': base64.b64encode(raw).decode('ascii'), 'tol': c['tol'], 'check': c['check'],
                    'inputs': {n: pack(v) for n, v in feeds.items()}, 'outputs': [[pack(x) for x in r] if isinstance(r, list) else pack(r) for r in res]})
    with gzip.open(os.path.join(ROOT, 'tests', 'onnx_reference.json.gz'), 'wt', encoding='ascii') as f:
        json.dump({'onnxruntime': ort.__version__, 'cases': out}, f, separators=(',', ':'))
    print('%d cases written, %d operators, ONNX Runtime %s' % (len(out), len({c['op'] for c in out}), ort.__version__))
    for line in failed: print('  NOT BUILT', line)


if __name__ == '__main__':
    main()
