"""Older recurrent checkpoints (cell_<layer>_<direction>.*) load into the current layers."""
import pytest

import vectorphile as vp
import vectorphile.nn as nn
import vectorphile.safetensors as vst


@pytest.mark.parametrize('cls', [nn.LSTM, nn.GRU, nn.RNN])
@pytest.mark.parametrize('bi', [False, True])
def test_old_names(cls, bi, tmp_path):
    def make():
        return nn.Sequential(cls(5, 7, 2, batch_first=True, bidirectional=bi))
    a, b, old = make(), make(), {}
    for k, v in a.state_dict().items():
        n, rest = k.split('.')[1].split('_l')
        layer, d = rest[0], int(rest.endswith('_reverse'))
        old[f'0.cell_{layer}_{d}.{n}'] = v
    vst.save_file(old, str(tmp_path / 'm.safetensors'))
    assert vst.load_model(b, str(tmp_path / 'm.safetensors')) == ([], [])
    x = vp.randn(3, 4, 5)
    assert a(x)[0].tolist() == b(x)[0].tolist()
