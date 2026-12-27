"""vectorphile.onnx: the exporter's graphs (structure) and their numbers, in vectorphile's own runner and in onnxruntime (when it is installed)."""
import io
import os
import struct
import warnings

import pytest

import vectorphile as vp
import vectorphile.nn as nn
import vectorphile.nn.functional as F
import vectorphile.onnx as vonnx


# ---------------------------------------------------------------- a small protobuf reader, enough for ModelProto

def _fields(b):
    i, out = 0, []
    while i < len(b):
        key, i = _varint(b, i)
        f, w = key >> 3, key & 7
        if w == 0:
            v, i = _varint(b, i)
        elif w == 2:
            n, i = _varint(b, i)
            v, i = b[i:i + n], i + n
        elif w == 5:
            v, i = struct.unpack('<f', b[i:i + 4])[0], i + 4
        elif w == 1:
            v, i = b[i:i + 8], i + 8
        else:
            raise ValueError(w)
        out.append((f, v))
    return out


def _varint(b, i):
    n = s = 0
    while True:
        c = b[i]
        i += 1
        n |= (c & 0x7F) << s
        s += 7
        if c < 0x80:
            return n, i


def _graph(model_bytes):
    g = [v for f, v in _fields(model_bytes) if f == 7][0]
    gf = _fields(g)
    nodes = [_fields(v) for f, v in gf if f == 1]
    ops = [[v for f, v in n if f == 4][0].decode() for n in nodes]
    inits = [_fields(v) for f, v in gf if f == 5]
    inputs = [_fields(v) for f, v in gf if f == 11]
    return ops, inits, inputs, nodes


def _input_dims(vi):
    """Dims of a ValueInfoProto: ints, or the dim_param string for a dynamic axis."""
    tp = _fields([v for f, v in vi if f == 2][0])
    tt = _fields([v for f, v in tp if f == 1][0])
    shape = _fields([v for f, v in tt if f == 2][0])
    dims = []
    for f, d in shape:
        df = _fields(d)
        dims.append(next((v.decode() if isinstance(v, bytes) else v for k, v in df if k in (1, 2)), None))
    return dims


def _export(model, args, **kw):
    f = io.BytesIO()
    vonnx.export(model, args, f, opset_version=17, **kw)
    return f.getvalue()


@pytest.fixture(params=['vectorphile', 'onnxruntime'])
def ort(request):
    """Both runners must give the model's numbers; onnxruntime only where it is installed"""
    return vonnx if request.param == 'vectorphile' else pytest.importorskip('onnxruntime')


def _close(model, sess, feeds, tol=1e-4):
    import numpy as np
    with vp.no_grad():
        ref = model(*feeds.values())
    got = sess.run(None, {k: np.asarray(v._data) for k, v in feeds.items()})[0]
    r = np.asarray(ref._data)
    assert got.shape == r.shape
    assert float(np.abs(got - r).max() / (np.abs(r).max() + 1e-9)) < tol


# ---------------------------------------------------------------- structure

def test_mlp_graph_and_dynamic_batch():
    vp.manual_seed(0)
    m = nn.Sequential(nn.Linear(8, 16), nn.GELU(), nn.LayerNorm(16), nn.Linear(16, 3))
    b = _export(m, (vp.randn(4, 8),), input_names=['x'], output_names=['y'], dynamic_axes={'x': {0: 'batch'}})
    ops, inits, inputs, _ = _graph(b)
    assert ops.count('MatMul') == 2 and 'LayerNormalization' in ops and 'Erf' in ops
    assert _input_dims(inputs[0]) == ['batch', 8]
    assert len(inits) >= 4


def test_is_in_onnx_export_only_while_tracing():
    seen = []

    class M(nn.Module):
        def forward(self, x):
            seen.append(vonnx.is_in_onnx_export())
            return x * 2

    _export(M(), (vp.randn(2, 3),))
    assert seen == [True] and not vonnx.is_in_onnx_export()


def test_scan_becomes_one_loop_node():
    def step(states, xs):
        h = states[0] * 0.5 + xs[0]
        return [h], h * 2

    class Rec(nn.Module):
        def forward(self, x):
            return vonnx.scan(step, [x[:, 0] * 0], [x], dim=1)[1][0]

    x = vp.randn(2, 7, 3)
    eager = Rec()(x)
    ref, h = [], x[:, 0] * 0
    for t in range(7):
        h = h * 0.5 + x[:, t]
        ref.append(h * 2)
    assert float((eager - vp.stack(ref, 1)).abs().max()) < 1e-6
    ops, *_ = _graph(_export(Rec(), (x,), input_names=['x'], dynamic_axes={'x': {0: 'b', 1: 't'}}))
    assert ops.count('Scan') == 1


def test_general_adaptive_pool_without_dividing_sizes():
    m = nn.Sequential(nn.Conv2d(3, 4, 3), nn.AdaptiveAvgPool2d(5))
    ops, *_ = _graph(_export(m, (vp.randn(1, 3, 8, 8),)))   # 6 -> 5 does not divide
    assert 'ReduceMean' in ops and 'Concat' in ops


def test_untraced_function_reference_warns():
    silu = F.silu   # saved before export: the tracer's wrapper is bypassed

    class Bad(nn.Module):
        def __init__(self):
            super().__init__()
            self.l = nn.Linear(4, 4)

        def forward(self, x):
            return self.l(silu(x))

    class Good(Bad):
        def forward(self, x):
            return self.l(F.silu(x))

    for cls, expect in ((Bad, True), (Good, False)):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            _export(cls(), (vp.randn(3, 4),), input_names=['x'], dynamic_axes={'x': {0: 'b'}})
        assert any('outside the trace' in str(x.message) for x in w) == expect


def test_large_models_write_external_data(tmp_path, monkeypatch):
    monkeypatch.setattr(vonnx, '_EXTERNAL_LIMIT', 10_000)
    m = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 4))
    p = tmp_path / 'm.onnx'
    vonnx.export(m, (vp.randn(2, 64),), str(p))
    assert (tmp_path / 'm.onnx.data').exists() and p.stat().st_size < 10_000
    _, inits, _, _ = _graph(p.read_bytes())
    big = [t for t in inits if any(f == 14 and v == 1 for f, v in t)]   # data_location = EXTERNAL
    assert len(big) == 2
    with pytest.raises(ValueError):
        vonnx.export(m, (vp.randn(2, 64),), io.BytesIO())   # a file object cannot hold the side file
    with pytest.raises(ValueError):
        vonnx.export(m, (vp.randn(2, 64),), str(p), external_data=False)


def test_hf_padding_mask_is_traced():
    import vectorphile.transformers as T
    vp.manual_seed(0)
    m = T.BertForSequenceClassification(T.BertConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                                                     num_attention_heads=2, vocab_size=50)).eval()

    class W(nn.Module):
        def __init__(self):
            super().__init__()
            self.m = m

        def forward(self, ids, mask):
            return self.m(input_ids=ids, attention_mask=mask).logits

    ops, *_ = _graph(_export(W(), (vp.ones(1, 8, dtype='int64'), vp.ones(1, 8, dtype='int64')), input_names=['ids', 'mask'],
                             dynamic_axes={'ids': {0: 'b', 1: 's'}, 'mask': {0: 'b', 1: 's'}}))
    assert 'Not' in ops or 'Equal' in ops   # the mask comparison is in the graph, though the example mask has no padding


# ---------------------------------------------------------------- numbers, in both runners

def test_cnn_matches_onnxruntime(ort):
    vp.manual_seed(0)
    m = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.BatchNorm2d(8), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(8, 16, 3, stride=2),
                      nn.SiLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(16, 5)).eval()
    s = ort.InferenceSession(_export(m, (vp.randn(2, 3, 16, 16),), input_names=['x'], dynamic_axes={'x': {0: 'b'}}))
    _close(m, s, {'x': vp.randn(5, 3, 16, 16)})


def test_lstm_and_attention_match_onnxruntime(ort):
    vp.manual_seed(0)

    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(30, 16)
            self.rnn = nn.LSTM(16, 16, batch_first=True, bidirectional=True)
            self.att = nn.MultiheadAttention(32, 4, batch_first=True)
            self.out = nn.Linear(32, 3)

        def forward(self, ids):
            h, _ = self.rnn(self.emb(ids))
            a, _ = self.att(h, h, h)
            return self.out(a.mean(1))

    m = M().eval()
    s = ort.InferenceSession(_export(m, (vp.randint(0, 30, (2, 9)),), input_names=['ids'], dynamic_axes={'ids': {0: 'b', 1: 's'}}))
    _close(m, s, {'ids': vp.randint(0, 30, (3, 14))})


def test_scan_matches_onnxruntime_at_other_lengths(ort):

    def step(states, xs):
        h = vp.tanh(states[0] * 0.9 + xs[0])
        return [h], h.sum(-1)

    class Rec(nn.Module):
        def forward(self, x):
            return vonnx.scan(step, [x[:, 0] * 0], [x], dim=1)[1][0]

    m = Rec()
    s = ort.InferenceSession(_export(m, (vp.randn(2, 5, 4),), input_names=['x'], dynamic_axes={'x': {0: 'b', 1: 't'}}))
    _close(m, s, {'x': vp.randn(3, 11, 4)})


def test_llama_matches_onnxruntime_with_padding(ort):
    import vectorphile.transformers as T
    vp.manual_seed(0)
    lm = T.LlamaForCausalLM(T.LlamaConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                                          num_key_value_heads=2, vocab_size=100)).eval()

    class W(nn.Module):
        def __init__(self):
            super().__init__()
            self.m = lm

        def forward(self, ids, mask):
            return self.m(input_ids=ids, attention_mask=mask, use_cache=False).logits

    m = W()
    s = ort.InferenceSession(_export(m, (vp.randint(1, 100, (1, 16)), vp.ones(1, 16, dtype='int64')), input_names=['ids', 'mask'],
                                     dynamic_axes={'ids': {0: 'b', 1: 's'}, 'mask': {0: 'b', 1: 's'}}))
    mask = vp.ones(3, 11, dtype='int64')
    mask[2, :4] = 0   # left padding
    _close(m, s, {'ids': vp.randint(1, 100, (3, 11)), 'mask': mask})
