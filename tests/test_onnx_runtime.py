"""vectorphile.onnx.InferenceSession: single operators against values worked out by hand from the ONNX definitions, and how it refuses what it cannot run."""
import math
import struct

import pytest

import vectorphile as vp
import vectorphile.numpy as np
import vectorphile.onnx as vonnx
from vectorphile.onnx import _proto as P

NAN = float('nan')


def _const(name, v, dtype=None):
    a = np.asarray(v, dtype=dtype or ('int64' if np.asarray(v).dtype.kind in 'iu' else 'float32'))
    return P.tensor(name, a.shape, str(a.dtype), a.tobytes())


def model(op, inputs, n_out=1, opset=17, consts=(), **attrs):
    """A model of one node; inputs are arrays (None: left out). Those numbered in consts are stored in the model."""
    names = ['' if v is None else f'x{i}' for i, v in enumerate(inputs)]
    arrs = {n: np.asarray(v) for n, v in zip(names, inputs) if n}
    fixed = {f'x{i}' for i in consts}
    g = P.graph('g', [P.node(op, names, [f'y{i}' for i in range(n_out)], **attrs)], [P.value_info(n, str(a.dtype), a.shape) for n, a in arrs.items() if n not in fixed],
                [P.value_info(f'y{i}', 'float32', None) for i in range(n_out)], [_const(n, a, str(a.dtype)) for n, a in arrs.items() if n in fixed])
    return P.model(g, opset), {n: a for n, a in arrs.items() if n not in fixed}


def run(op, *inputs, n_out=1, opset=17, **attrs):
    b, feeds = model(op, inputs, n_out, opset, **attrs)
    r = vonnx.InferenceSession(b).run(None, feeds)
    return r[0] if n_out == 1 else r


def f32(v): return np.asarray(v, dtype='float32')
def i64(v): return np.asarray(v, dtype='int64')


def same(got, want, tol=1e-5):
    want = np.asarray(want)
    assert tuple(got.shape) == tuple(want.shape), f'{got.shape} is not {want.shape}'
    assert np.allclose(got, want, atol=tol), f'{got.tolist()} is not {want.tolist()}'


def test_whole_number_division_and_remainder():
    same(run('Div', i64([7, -7, 7, -7, 6]), i64([2, 2, -2, -2, -3])), [3, -3, -3, 3, -2])     # towards zero
    same(run('Mod', i64([-4, 7, 5]), i64([3, -3, 8])), [2, -2, 5])                            # the sign of the divisor
    same(run('Mod', f32([-4.3, 7.2]), f32([2.1, -3.4]), fmod=1), [-0.1, 0.4])                 # the sign of the dividend


def test_round_goes_to_the_even_number():
    same(run('Round', f32([0.5, 1.5, 2.5, -1.5, -2.5])), [0, 2, 2, -2, -2])


@pytest.mark.parametrize('starts,ends,axes,steps,want', [
    ([1], [3], [1], [1], [[1, 2], [5, 6]]), ([-1], [-100], [1], [-1], [[3, 2, 1, 0], [7, 6, 5, 4]]), ([0], [2**63 - 1], [1], [2], [[0, 2], [4, 6]]),
    ([3], [0], [1], [-2], [[3, 1], [7, 5]]), ([-100, -1], [100, 100], [0, 1], [1, 1], [[3], [7]]), ([2], [1], [1], [1], [[], []])])
def test_slice(starts, ends, axes, steps, want):
    same(run('Slice', f32([[0, 1, 2, 3], [4, 5, 6, 7]]), i64(starts), i64(ends), i64(axes), i64(steps)), np.asarray(want, dtype='float32').reshape(2 if len(axes) == 1 else 2, -1))


def test_pad():
    x = f32([[1, 2, 3]])
    same(run('Pad', x, i64([0, 2, 0, 1]), f32(9.0)), [[9, 9, 1, 2, 3, 9]])
    same(run('Pad', x, i64([0, 2, 0, 1]), mode='reflect'), [[3, 2, 1, 2, 3, 2]])
    same(run('Pad', x, i64([0, 2, 0, 1]), mode='edge'), [[1, 1, 1, 2, 3, 3]])
    same(run('Pad', x, i64([0, -1, 1, 0])), [[2, 3], [0, 0]])


def test_shapes():
    x = f32(np.arange(24).reshape(2, 3, 4))
    assert run('Reshape', x, i64([0, -1])).shape == (2, 12) and run('Flatten', x, axis=2).shape == (6, 4) and run('Flatten', x, axis=0).shape == (1, 24)
    assert run('Unsqueeze', x, i64([0, -1])).shape == (1, 2, 3, 4, 1) and run('Squeeze', f32(np.zeros((1, 3, 1)))).shape == (3,) and run('Squeeze', f32(np.zeros((1, 3, 1))), i64([-1])).shape == (1, 3)
    assert run('Transpose', x).shape == (4, 3, 2) and run('Expand', f32(np.zeros((3, 1))), i64([2, 1, 6])).shape == (2, 3, 6)
    same(run('Shape', x, start=-2), [3, 4])
    a, b = run('Split', f32([[1, 2, 3, 4, 5]]), i64([2, 3]), n_out=2, axis=1)
    same(a, [[1, 2]]); same(b, [[3, 4, 5]])
    a, b = run('Split', f32([1, 2, 3, 4, 5]), n_out=2, opset=18, num_outputs=2)
    same(a, [1, 2, 3]); same(b, [4, 5])


def test_picking():
    x = f32([[1, 2, 3], [4, 5, 6]])
    same(run('Gather', x, i64([[0, -1]]), axis=1), [[[1, 3]], [[4, 6]]])
    same(run('Gather', x, i64(1)), [4, 5, 6])
    same(run('GatherElements', x, i64([[-1, 0], [1, 1]]), axis=1), [[3, 1], [5, 5]])
    same(run('GatherND', x, i64([[0, 1], [1, 2]])), [2, 6])
    same(run('GatherND', x, i64([[1], [0]]), batch_dims=1), [2, 4])
    same(run('ScatterElements', x, i64([[0], [2]]), f32([[9], [8]]), axis=1), [[9, 2, 3], [4, 5, 8]])
    same(run('ScatterND', f32([1, 2, 3]), i64([[2], [0]]), f32([9, 8])), [8, 2, 9])
    same(run('OneHot', i64([1, -1]), i64(3), f32([0, 5])), [[0, 5, 0], [0, 0, 5]])
    same(run('OneHot', i64([1, 0]), i64(3), f32([0, 1]), axis=0), [[0, 1], [1, 0], [0, 0]])
    same(run('NonZero', f32([[1, 0], [1, 1]])), [[0, 1, 1], [0, 0, 1]])
    v, i = run('TopK', x, i64([2]), n_out=2, largest=0)
    same(v, [[1, 2], [4, 5]]); same(i, [[0, 1], [0, 1]])


def test_running_sum():
    x = f32([1, 2, 3])
    same(run('CumSum', x, i64(0)), [1, 3, 6]); same(run('CumSum', x, i64(0), exclusive=1), [0, 1, 3])
    same(run('CumSum', x, i64(0), reverse=1), [6, 5, 3]); same(run('CumSum', x, i64(0), reverse=1, exclusive=1), [5, 3, 0])


def test_reductions():
    x = f32([[1, 2], [3, 4]])
    same(run('ReduceSum', x, i64([1])), [[3], [7]]); same(run('ReduceSum', x, keepdims=0), 10.0); same(run('ReduceSum', x, noop_with_empty_axes=1), x)
    same(run('ReduceMean', x, axes=[0], keepdims=0), [2, 3]); same(run('ReduceProd', x, axes=[-1], keepdims=0), [2, 12]); same(run('ReduceL2', f32([3, 4])), [5])
    same(run('ReduceLogSumExp', f32([0, 0]), keepdims=0), math.log(2)); same(run('ReduceMax', x), [[4]]); same(run('ReduceMean', i64([1, 2, 6]), keepdims=0), 3)
    same(run('ArgMax', f32([[1, 3, 3]]), axis=1, keepdims=0), [1]); same(run('ArgMax', f32([[1, 3, 3]]), axis=1, keepdims=0, select_last_index=1), [2]); same(run('ArgMin', x, axis=0), [[0, 0]])


def test_activations():
    x = f32([-2, 0, 1])
    same(run('Selu', x), [1.6732632 * (math.exp(-2) - 1) * 1.0507010, 0, 1.0507010]); same(run('Elu', x, alpha=2.0), [2 * (math.exp(-2) - 1), 0, 1])
    same(run('HardSigmoid', x), [0.1, 0.5, 0.7]); same(run('LeakyRelu', x), [-0.02, 0, 1]); same(run('PRelu', x, f32([0.5])), [-1, 0, 1])
    same(run('Clip', x, None, f32(0.5)), [-2, 0, 0.5]); same(run('Softplus', f32([0])), [math.log(2)]); same(run('Trilu', f32([[1, 2], [3, 4]]), upper=0), [[1, 0], [3, 4]])


def test_convolution_and_its_padding():
    x = f32(np.arange(1, 6).reshape(1, 1, 5)); w = f32(np.ones((1, 1, 3)))
    same(run('Conv', x, w), [[[6, 9, 12]]]); same(run('Conv', x, w, pads=[2, 0]), [[[1, 3, 6, 9, 12]]]); same(run('Conv', x, w, auto_pad='SAME_UPPER', strides=[2]), [[[3, 9, 9]]])
    same(run('Conv', x, f32(np.ones((1, 1, 2))), auto_pad='SAME_LOWER'), [[[1, 3, 5, 7, 9]]])
    y = f32([[[1, 2]]])
    same(run('ConvTranspose', y, w, strides=[2]), [[[1, 1, 3, 2, 2]]])
    same(run('ConvTranspose', y, w, f32([10]), strides=[2], pads=[1, 0], output_padding=[1]), [[[11, 13, 12, 12, 10]]])


def test_pooling():
    x = f32([[[1, 2, 3, 4, 5]]])
    same(run('MaxPool', x, kernel_shape=[2], strides=[2]), [[[2, 4]]]); same(run('MaxPool', x, kernel_shape=[2], strides=[2], ceil_mode=1), [[[2, 4, 5]]])
    same(run('AveragePool', x, kernel_shape=[3], pads=[1, 1]), [[[1.5, 2, 3, 4, 4.5]]]); same(run('AveragePool', x, kernel_shape=[3], pads=[1, 1], count_include_pad=1), [[[1, 2, 3, 4, 3]]])
    same(run('AveragePool', x, kernel_shape=[2], strides=[2], ceil_mode=1), [[[1.5, 3.5, 5]]]); same(run('GlobalAveragePool', x), [[[3]]])


def test_resize():
    x = f32([[[[1, 2], [3, 4]]]]); s = f32([1, 1, 2, 2]); none = f32([])
    same(run('Resize', x, None, s), np.repeat(np.repeat(x, 2, axis=2), 2, axis=3))
    y = f32([[[1, 2]]])
    same(run('Resize', y, None, None, i64([1, 1, 4]), mode='linear'), [[[1, 1.25, 1.75, 2]]])
    same(run('Resize', y, none, None, i64([1, 1, 3]), mode='linear', coordinate_transformation_mode='align_corners'), [[[1, 1.5, 2]]])
    same(run('Resize', f32([[[1, 2, 3, 4]]]), None, None, i64([1, 1, 4]), mode='cubic'), [[[1, 2, 3, 4]]])
    import vectorphile.nn.functional as F
    vp.manual_seed(0); z = vp.randn(1, 2, 5, 7)
    same(run('Resize', np.asarray(z), None, None, i64([1, 2, 9, 11]), mode='cubic', coordinate_transformation_mode='pytorch_half_pixel'), np.asarray(F.interpolate(z, size=(9, 11), mode='bicubic', align_corners=False)), 1e-4)


@pytest.mark.parametrize('kind', ['LSTM', 'GRU', 'RNN'])
def test_recurrent_layers_step_by_step(kind):
    g = {'LSTM': 4, 'GRU': 3, 'RNN': 1}[kind]; H = 2
    r = np.random.default_rng(0); x, w, rec, b = (f32(r.random(s) - 0.5) for s in ((4, 1, 3), (2, g * H, 3), (2, g * H, H), (2, 2 * g * H)))
    sig = lambda v: 1 / (1 + np.exp(-v)); out = run(kind, x, w, rec, b, n_out=2, hidden_size=H, direction='bidirectional')
    for d, order in ((0, range(4)), (1, range(3, -1, -1))):
        h = c = np.zeros(H); wb, rb = b[d][:g * H], b[d][g * H:]
        for t in order:
            p, q = w[d] @ x[t, 0] + wb, rec[d] @ h + rb
            if kind == 'RNN': h = np.tanh(p + q)
            elif kind == 'LSTM':
                z = p + q; i, o, f, n = (z[k * H:(k + 1) * H] for k in range(4)); c = sig(f) * c + sig(i) * np.tanh(n); h = sig(o) * np.tanh(c)
            else:
                u, s = sig(p[:H] + q[:H]), sig(p[H:2 * H] + q[H:2 * H]); n = np.tanh(p[2 * H:] + rec[d][2 * H:] @ (s * h) + rb[2 * H:]); h = (1 - u) * n + u * h
            same(out[0][t, d, 0], h)
        same(out[1][d, 0], h)


def test_layer_and_group_norm():
    x = f32([[1, 3], [2, 6]]); same(run('LayerNormalization', x, f32([1, 2]), f32([0, 1])), [[-1, 3], [-1, 3]], 1e-4)
    y = f32([[[1, 3], [2, 6]]]); same(run('GroupNormalization', y, f32([1, 2]), f32([0, 1]), opset=18, num_groups=2), [[[-1, 1], [-1, 3]]], 1e-4)


def test_branches_and_loops():
    const = lambda n, v: P.node('Constant', [], [n], value=P.Tensor_(_const('', v)))
    branch = lambda v: P.Graph_(P.graph('b', [const('k', f32([v])), P.node('Add', ['x', 'k'], ['r'])], [], [P.value_info('r', 'float32', [1])], []))   # x is taken from outside
    g = P.graph('g', [P.node('If', ['c'], ['y'], then_branch=branch(1.0), else_branch=branch(-1.0))], [P.value_info('c', 'bool', []), P.value_info('x', 'float32', [1])], [P.value_info('y', 'float32', [1])], [])
    s = vonnx.InferenceSession(P.model(g))
    for c, want in ((True, [6]), (False, [4])): same(s.run(None, {'c': np.asarray(c), 'x': f32([5])})[0], want)
    body = P.Graph_(P.graph('b', [P.node('Add', ['v', 'v'], ['w']), P.node('Identity', ['go'], ['go2']), P.node('Identity', ['w'], ['w2'])],
                            [P.value_info('i', 'int64', []), P.value_info('go', 'bool', []), P.value_info('v', 'float32', [1])], [P.value_info('go2', 'bool', []), P.value_info('w', 'float32', [1]), P.value_info('w2', 'float32', [1])], []))
    g = P.graph('g', [P.node('Loop', ['n', '', 'x'], ['last', 'all'], body=body)], [P.value_info('n', 'int64', []), P.value_info('x', 'float32', [1])], [P.value_info('last', 'float32', [1]), P.value_info('all', 'float32', None)], [])
    last, every = vonnx.InferenceSession(P.model(g)).run(None, {'n': i64(3), 'x': f32([1])})
    same(last, [8]); same(every, [[2], [4], [8]])


def test_the_kinds_of_numbers_are_kept():
    assert run('Add', i64([1]), i64([2])).dtype == 'int64' and run('Cast', f32([1.7]), to=P.INT32).dtype == 'int32' and run('Equal', f32([1]), f32([1])).dtype == 'bool'
    assert run('Sqrt', np.asarray([4.0], dtype='float64')).dtype == 'float64' and run('ArgMax', f32([1, 2])).dtype == 'int64'


def test_numbers_stored_one_by_one():                          # float_data and int64_data instead of raw bytes
    t = P.f_packed_ints(1, [2]) + P.f_int(2, P.FLOAT) + P.f_bytes(4, struct.pack('<2f', 1.5, -2)) + P.f_bytes(8, 'k')
    g = P.graph('g', [P.node('Add', ['x', 'k'], ['y'])], [P.value_info('x', 'float32', [2])], [P.value_info('y', 'float32', [2])], [t])
    same(vonnx.InferenceSession(P.model(g)).run(['y'], {'x': f32([1, 1])})[0], [2.5, -1])


def test_wrong_use_is_refused_with_the_reason():
    b, feeds = model('Relu', [f32([[1, 2]])]); s = vonnx.InferenceSession(b)
    with pytest.raises(ValueError, match='missing'): s.run(None, {})
    with pytest.raises(ValueError, match='no input'): s.run(None, {**feeds, 'z': f32([1])})
    with pytest.raises(ValueError, match='shape'): s.run(None, {'x0': f32([[1, 2, 3]])})
    with pytest.raises(TypeError, match='float32'): s.run(None, {'x0': i64([[1, 2]])})
    with pytest.raises(ValueError, match='no output'): s.run(['nothing'], feeds)
    with pytest.raises(NotImplementedError, match='NoSuchThing'): vonnx.InferenceSession(model('NoSuchThing', [f32([1])])[0])
    with pytest.raises(ValueError): vonnx.InferenceSession(b[:-9])


def test_data_in_a_side_file(tmp_path, monkeypatch):
    monkeypatch.setattr(vonnx, '_EXTERNAL_LIMIT', 1000)
    m = vp.nn.Linear(64, 32); x = vp.randn(2, 64); p = tmp_path / 'm.onnx'; vonnx.export(m, (x,), str(p), input_names=['x'])
    assert (tmp_path / 'm.onnx.data').exists()
    with vp.no_grad(): same(vonnx.InferenceSession(str(p)).run(None, {'x': np.asarray(x)})[0], np.asarray(m(x)))


def test_a_model_may_not_read_outside_its_folder(tmp_path):
    (tmp_path / 'secret').write_bytes(b'\0' * 8); (tmp_path / 'in').mkdir()
    g = P.graph('g', [P.node('Identity', ['k'], ['y'])], [], [P.value_info('y', 'float32', [2])], [P.external_tensor('k', (2,), 'float32', '../secret', 0, 8)])
    (tmp_path / 'in' / 'm.onnx').write_bytes(P.model(g))
    with pytest.raises(ValueError, match='outside'): vonnx.InferenceSession(str(tmp_path / 'in' / 'm.onnx'))


def test_inputs_of_mixed_types_are_refused():
    with pytest.raises(TypeError, match='different types'): run('Add', f32([1]), np.asarray([1.0], dtype='float64'))


@pytest.mark.parametrize('d', ['float16', 'bfloat16'])
def test_half_precision_models_are_written_in_float32(d):
    import io
    m = vp.nn.Sequential(vp.nn.Linear(4, 3), vp.nn.LayerNorm(3), vp.nn.GELU()).to(getattr(vp, d)); x = vp.randn(2, 4); f = io.BytesIO(); vonnx.export(m, (x.to(getattr(vp, d)),), f, input_names=['x'])
    s = vonnx.InferenceSession(f.getvalue()); assert s.get_inputs()[0].type == s.get_outputs()[0].type == 'tensor(float)'
    y, = s.run(None, {'x': x})
    with vp.no_grad(): same(y, np.asarray(m.to(vp.float32)(x)), 1e-5)
