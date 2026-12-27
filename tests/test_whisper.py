import pytest

import vectorphile as vp
from vectorphile.nn.architectures.whisper import Whisper


def small():
    vp.manual_seed(0)
    return Whisper(n_mels=8, vocab_size=30, embed_dim=16, num_heads=2, num_encoder_layers=1, num_decoder_layers=2, ffn_dim=32,
                   max_source_positions=10, max_target_positions=12)


def test_every_weight_trains():
    m = small()
    m(vp.randn(2, 8, 20), vp.randint(0, 30, (2, 5))).pow(2).mean().backward()
    assert [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None] == []


def test_cache_and_generate():
    m = small().eval()
    mel, ids = vp.randn(2, 8, 20), vp.randint(0, 30, (2, 6))
    full, cache = m(mel, ids), []
    enc = m.encoder(mel)
    parts = vp.cat([m.decoder(ids[:, a:b], enc, cache) for a, b in ((0, 2), (2, 5), (5, 6))], dim=1)
    assert (full - parts).abs().max().item() < 1e-5
    want = ids[:, :2]
    for _ in range(4):
        want = vp.cat([want, m(mel, want)[:, -1].argmax(-1).reshape(2, 1)], dim=1)
    assert m.generate(mel, ids[:, :2], 4).tolist() == want.tolist()
    with pytest.raises(ValueError):
        m.encoder(vp.randn(1, 8, 40))
