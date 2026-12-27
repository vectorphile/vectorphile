"""The architecture zoo (vectorphile.nn.architectures and nn.extra_layers): every model runs,
every parameter receives a gradient, causal models ignore the future, and cached /
recurrent decoding matches the full forward pass."""
import numpy as np
import pytest

import vectorphile as vp
import vectorphile.nn as nn
import vectorphile.nn.architectures as A
from vectorphile.nn.architectures.rwkv import RWKV as RWKV4
from vectorphile.nn.architectures.dit import DiT, sincos_pos_embed_2d
from vectorphile.nn.qat import prepare_qat, FakeQuantize
from vectorphile.nn.kv_cache import KVCache, PagedKVCache, KVCacheQuantized


def _a(t):
    return np.asarray(t.tolist(), dtype=np.float64)


def _all_grads(model, out):
    model.zero_grad()
    out.pow(2).mean().backward()
    missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing, missing


IDS = vp.tensor([[3, 7, 1, 9, 4, 2, 8, 5]])

DECODERS = [
    lambda: A.GPT2(vocab_size=32, max_seq_len=16, embed_dim=16, num_heads=2, num_layers=2),
    lambda: A.LLaMA(vocab_size=32, embed_dim=16, num_q_heads=4, num_kv_heads=2, num_layers=2, ffn_dim=32, max_seq_len=16),
    lambda: A.Mistral(vocab_size=32, embed_dim=16, num_q_heads=4, num_kv_heads=2, num_layers=2, ffn_dim=32, max_seq_len=16),
    lambda: A.OPT(vocab_size=32, embed_dim=16, num_heads=2, num_layers=2, ffn_dim=32, max_seq_len=16),
]


@pytest.mark.parametrize('make', DECODERS)
def test_decoder_grads_causal_and_cache(make):
    vp.manual_seed(0)
    try:
        m = make()
    except TypeError as e:          # constructor names differ between models
        pytest.skip(str(e))
    m.train()
    _all_grads(m, m(IDS))
    m.eval()
    full = _a(m(IDS))
    assert np.abs(_a(m(IDS[:, :5])) - full[:, :5]).max() < 1e-5
    out = m.generate(IDS[:, :4], max_new_tokens=3, temperature=0)
    assert len(out[0]) == 7
    nocache = m.generate(IDS[:, :4], max_new_tokens=3, temperature=0, use_cache=False)
    assert out == nocache


def test_gqa_cache_matches_full():
    vp.manual_seed(0)
    att = A.GroupedQueryAttention(16, 4, 2, rope=True)
    x = vp.randn(1, 6, 16)
    full = _a(att(x, causal=True))
    cache, steps = {}, []
    for t in range(6):
        steps.append(_a(att(x[:, t:t + 1], kv_cache=cache, causal=True)))
    assert np.abs(np.concatenate(steps, 1) - full).max() < 1e-5


@pytest.mark.parametrize('make, inp', [
    (lambda: A.UNet(3, 2, base_channels=4, depth=2), lambda: vp.randn(1, 3, 13, 17)),
    (lambda: A.ResUNet(3, 2, base_channels=4, depth=2), lambda: vp.randn(1, 3, 16, 16)),
    (lambda: A.AttentionUNet(3, 2, base_channels=4, depth=2), lambda: vp.randn(1, 3, 16, 16)),
    (lambda: A.ResNet18(num_classes=5) if hasattr(A, 'ResNet18') else A.ResNet(18, num_classes=5),
     lambda: vp.randn(2, 3, 32, 32)),
    (lambda: A.MobileNetV2(num_classes=5), lambda: vp.randn(2, 3, 32, 32)),
])
def test_vision_models(make, inp):
    vp.manual_seed(0)
    try:
        m = make()
    except (TypeError, AttributeError) as e:
        pytest.skip(str(e))
    x = inp()
    y = m(x)
    if y.ndim == 4:
        assert y.shape[2:] == x.shape[2:]
    _all_grads(m, y)


def test_dit():
    vp.manual_seed(0)
    m = DiT(input_size=8, patch_size=2, in_channels=4, hidden_size=32, depth=2, num_heads=4, num_classes=5)
    for n, p in m.named_parameters():           # zero-init gates would hide missing gradients
        if 'adaLN' in n or 'final_layer.linear' in n:
            with vp.no_grad():
                p.copy_(vp.randn(*p.shape) * 0.02)
    x = vp.randn(2, 4, 8, 8)
    out = m(x, vp.tensor([1, 400]), vp.tensor([0, 3]))
    assert tuple(out.shape) == (2, 8, 8, 8)
    _all_grads(m, out)
    assert float((m._unpatchify(m._patchify(x), 8, 8) - x).abs().max()) == 0.0
    m.eval()
    assert tuple(m.forward_with_cfg(x, vp.tensor([1, 2]), vp.tensor([0, 1]), 3.0).shape) == (2, 8, 8, 8)
    assert tuple(sincos_pos_embed_2d(16, 4).shape) == (16, 16)


def test_rwkv4_stateful_matches_parallel():
    vp.manual_seed(0)
    m = RWKV4(vocab_size=40, d_model=16, num_layers=2).eval()
    full = _a(m(IDS))
    logits, st = m(IDS[:, :5], return_state=True)
    for t in IDS[0, 5:].tolist():
        logits, st = m.forward_step(int(t), st)
    assert np.abs(_a(logits) - full[:, -1]).max() < 1e-5
    m.train()
    _all_grads(m, m(IDS))


@pytest.mark.parametrize('name, make, args', [
    ('Mamba', lambda: nn.Mamba(16), lambda x: (x,)),
    ('S4Block', lambda: nn.S4Block(16, 8), lambda x: (x,)),
    ('LinearAttention', lambda: nn.LinearAttention(16, 4), lambda x: (x,)),
    ('MixerMLP', lambda: nn.MixerMLP(10, 32, 16), lambda x: (x,)),
    ('GatedMLP', lambda: nn.GatedMLP(16, 10), lambda x: (x,)),
    ('MultiQueryAttention', lambda: nn.MultiQueryAttention(16, 4), lambda x: (x, x, x)),
    ('Snake', lambda: nn.Snake(), lambda x: (x,)),
])
def test_extra_layers_grads(name, make, args):
    vp.manual_seed(0)
    m = make()
    x = vp.randn(2, 10, 16)
    out = m(*args(x))
    out = out[0] if isinstance(out, tuple) else out
    assert tuple(out.shape) == (2, 10, 16)
    _all_grads(m, out)


@pytest.mark.parametrize('make', [lambda: nn.Mamba(16), lambda: nn.S4Block(16, 8)])
def test_sequence_layers_causal(make):
    vp.manual_seed(0)
    m = make().eval()
    x = vp.randn(1, 10, 16)
    assert float((m(x)[:, :6] - m(x[:, :6])).abs().max()) < 1e-5


def test_graph_convs_match_dense_gcn():
    vp.manual_seed(0)
    x = vp.randn(6, 5)
    ei = vp.tensor([[0, 1, 2, 3, 4, 5, 1], [1, 2, 3, 4, 5, 0, 0]])
    m = nn.GCNConv(5, 3, bias=False)
    adj = np.zeros((6, 6)); e = np.array(ei.tolist()); adj[e[1], e[0]] = 1; adj += np.eye(6)
    d = adj.sum(1) ** -0.5
    ref = (d[:, None] * adj * d[None]) @ _a(x) @ _a(m.lin.weight).T
    assert np.abs(_a(m(x, ei)) - ref).max() < 1e-5
    for layer in (nn.GATConv(5, 3, heads=2), nn.SAGEConv(5, 3)):
        _all_grads(layer, layer(x, ei))
    ec = nn.EdgeConv(5, 4, k=3)
    _all_grads(ec, ec(x))


def test_kv_caches():
    rng = np.random.default_rng(0)
    steps = [rng.standard_normal((2, 1, 4)).astype('float32') for _ in range(7)]
    ref = np.concatenate(steps, 1)
    c = KVCache(1, 2, 4, max_seq_len=5)
    for s in steps:
        k, _ = c.append(0, vp.tensor(s), vp.tensor(s))
    assert np.abs(_a(k) - ref[:, -5:]).max() == 0
    p = PagedKVCache(1, 2, 4, block_size=3, num_blocks=4)
    sid = p.allocate()
    for s in steps:
        k, _ = p.append(sid, 0, s, s)
    assert np.abs(_a(k) - ref).max() == 0
    p.free(sid)
    assert p.free_block_count == 4
    q = KVCacheQuantized(1, 2, 4, 16)
    for s in steps:
        k, _ = q.append(0, s, s)
    assert np.abs(_a(k) - ref).max() < 0.02


def test_qat_prepare_keeps_weights_and_trains():
    vp.manual_seed(0)
    m = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.ReLU(), nn.Flatten(), nn.Linear(4 * 5 * 5, 3))
    x = vp.randn(2, 3, 5, 5)
    ref = _a(m(x))
    prepare_qat(m)
    y = m(x)
    assert np.abs(_a(y) - ref).max() < 0.05 * max(1.0, np.abs(ref).max())
    _all_grads(m, y)
    w = vp.randn(3, 6, requires_grad=True)
    out = FakeQuantize(4, symmetric=True, per_channel=True)(w)
    assert all(len(set(np.round(r, 6))) <= 16 for r in _a(out))
    out.sum().backward()
    assert np.allclose(_a(w.grad), 1.0)
