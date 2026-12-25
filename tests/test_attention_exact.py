"""Attention layers against PyTorch, against dense masks, and decoding with a cache against the full forward pass."""
import math
import pytest
import vectorphile as vp
import vectorphile.nn as nn
from vectorphile.nn import functional as F
from vectorphile.core.tensor import Tensor

torch = pytest.importorskip('torch')


def pair(*shape):
    t = torch.randn(shape, requires_grad=True)
    return Tensor(t.tolist(), requires_grad=True), t


def same(a, t, tol=2e-5):
    assert a is not None and t is not None and tuple(a.shape) == tuple(t.shape)
    a = torch.tensor((a._data if isinstance(a, Tensor) else a).tolist()); t = t.detach()
    assert (a.isnan() == t.isnan()).all()
    assert (a - t).nan_to_num().abs().max() <= tol * (1 + t.nan_to_num().abs().max())


def dense(q, k, v, allowed=None, bias=None):
    g = q.shape[1] // k.shape[1]; k, v = k.repeat_interleave(g, 1), v.repeat_interleave(g, 1); s = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])
    if bias is not None: s = s + bias
    if allowed is not None: s = s.masked_fill(~allowed, -math.inf)
    return s.softmax(-1) @ v


@pytest.mark.parametrize('T,S,d,H,G', [(5, 9, 8, 4, 2), (50, 70, 17, 3, 1), (130, 33, 16, 2, 2)])
@pytest.mark.parametrize('mode', ['plain', 'causal', 'window', 'alibi', 'bool mask', 'float mask'])
def test_flash_attention(T, S, d, H, G, mode):
    torch.manual_seed(1); (q, tq), (k, tk), (v, tv) = pair(2, H, T, d), pair(2, G, S, d), pair(2, G, S, d); (w, tw) = pair(2, H, T, d)
    dist = torch.arange(T)[:, None] + 3 - torch.arange(S)[None]; kw = {}; allowed = bias = None
    if mode == 'causal': kw = dict(causal=True, offset=3); allowed = dist >= 0
    if mode == 'window': kw = dict(window=T); allowed = (dist - 3).abs() <= T
    if mode == 'alibi': sl = [0.5 ** (h + 1) for h in range(H)]; kw = dict(offset=3, slopes=sl); bias = -torch.tensor(sl)[:, None, None] * dist.abs()
    if mode == 'bool mask': allowed = torch.rand(2, 1, T, S) < .7; allowed[..., 0] = True; kw = dict(attn_mask=Tensor(vp._core.ndarray.array(allowed.tolist(), dtype='bool')))
    if mode == 'float mask': bias = torch.randn(H, T, S); kw = dict(attn_mask=Tensor(bias.tolist()))
    y, t = F.flash_attention(q, k, v, **kw), dense(tq, tk, tv, allowed, bias); same(y, t)
    (y * w).sum().backward(); (t * tw).sum().backward()
    for a, b in ((q, tq), (k, tk), (v, tv)): same(a.grad, b.grad)


@pytest.mark.parametrize('shape', [(6, 8), (3, 6, 8), (2, 3, 6, 8)])
def test_sdpa_ranks(shape):
    (q, a), (k, b), (v, c) = pair(*shape), pair(*shape), pair(*shape); y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    t = torch.nn.functional.scaled_dot_product_attention(a, b, c, is_causal=True); same(y, t); y.sum().backward(); t.sum().backward(); same(v.grad, c.grad)


@pytest.mark.parametrize('causal', [False, True])
def test_multi_head_attention_matches_torch(causal):
    E, H, T, B = 16, 4, 7, 3; m = nn.MultiHeadAttention(E, H, causal=causal); t = torch.nn.MultiheadAttention(E, H)
    with torch.no_grad():
        for p, q in ((t.in_proj_weight, m._qkv_weight), (t.in_proj_bias, m._qkv_bias), (t.out_proj.weight, m._out_weight), (t.out_proj.bias, m._out_bias)): p.copy_(torch.tensor(q.tolist()))
    x, tx = pair(T, B, E); mask = torch.triu(torch.ones(T, T, dtype=torch.bool), 1) if causal else None
    y, ty = m(x), t(tx, tx, tx, attn_mask=mask, need_weights=False)[0]; same(y, ty); y.square().sum().backward(); ty.square().sum().backward()
    same(x.grad, tx.grad); same(m._qkv_weight.grad, t.in_proj_weight.grad); same(m._out_bias.grad, t.out_proj.bias.grad)
    first = y.tolist(); m(pair(T, B, E)[0]); assert y.tolist() == first                      # a later call leaves earlier results alone
    c, tc = pair(5, B, E)
    if not causal: same(m(x, c), t(tx, tc, tc, need_weights=False)[0])


@pytest.mark.parametrize('kw', [dict(rope=True), dict(alibi=True), dict(window_size=3), dict(num_kv_heads=2, rope=True)])
def test_decoding_with_a_cache_equals_the_full_pass(kw):
    m = nn.MultiheadFlashAttention(32, 4, causal=True, **kw); x, _ = pair(2, 11, 32); full = torch.tensor(m(x).tolist()); c = m.make_kv_cache(2, 11)
    parts = [m(x[:, a:b], kv_cache=c) for a, b in ((0, 6), (6, 7), (7, 10), (10, 11))]
    got = torch.cat([torch.tensor(p.tolist()) for p in parts], 1); assert (got - full).abs().max() < 1e-5
    with pytest.raises(ValueError): m(x[:, :1], kv_cache=c)


@pytest.mark.parametrize('causal', [False, True])
@pytest.mark.parametrize('stride', [0, 2])
@pytest.mark.parametrize('T', [4, 16, 18])
def test_block_sparse(T, stride, causal):
    m = nn.BlockSparseAttention(16, 2, block_size=4, stride=stride, causal=causal) if hasattr(nn, 'BlockSparseAttention') else vp.nn.attention.BlockSparseAttention(16, 2, 4, stride, causal)
    x, tx = pair(2, T, 16); i = torch.arange(T); a = i[:, None] // 4 == i[None] // 4
    if stride: a = a | ((i // 4) % stride == 0)[None]
    if causal: a = a & (i[None] <= i[:, None])
    p = lambda l: torch.tensor(l.weight.tolist()); s = lambda l: (tx @ p(l).T).reshape(2, T, 2, 8).transpose(1, 2)
    t = dense(s(m.q_proj), s(m.k_proj), s(m.v_proj), a).transpose(1, 2).reshape(2, T, 16) @ p(m.out_proj).T + torch.tensor(m.out_proj.bias.tolist())
    y = m(x); same(y, t); y.square().sum().backward(); t.square().sum().backward(); same(x.grad, tx.grad); assert all(q.grad is not None for q in m.parameters())


def test_dropout_only_while_training():
    m = nn.MultiheadFlashAttention(16, 2, dropout=.5, causal=True); x, _ = pair(1, 6, 16); assert m(x).tolist() != m(x).tolist(); m.eval(); assert m(x).tolist() == m(x).tolist()
