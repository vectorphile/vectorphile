"""Recurrent layers with the torch.nn API: RNN, LSTM, GRU, their cells, and the nn.utils.rnn packing helpers.

Parameter names, shapes, gate order and initialisation follow PyTorch (weight_ih_l0, weight_hh_l0_reverse, ...; LSTM gates
i, f, g, o; GRU gates r, z, n with the reset gate applied to W_hn h + b_hn), so torch state dicts load as they are.
The input projection of each layer is done for all time steps in one matmul; the loop only carries the recurrent part.
Packed sequences are honoured: each sequence stops at its own length, and the reverse direction starts at its last
element.
"""
from __future__ import annotations

import math
from collections import namedtuple

from vectorphile.nn.module import Module
from vectorphile.nn.parameter import Parameter
from vectorphile.core.tensor import Tensor


def _vp():
    import vectorphile
    return vectorphile


def _F():
    from vectorphile.nn import functional
    return functional


# ============================================================================ packing


class PackedSequence(namedtuple('PackedSequence', ['data', 'batch_sizes', 'sorted_indices', 'unsorted_indices'])):
    """Time-major packed batch: data holds step 0 of every sequence, then step 1 of those still running, and so on."""

    def __new__(cls, data, batch_sizes=None, sorted_indices=None, unsorted_indices=None):
        if unsorted_indices is None and sorted_indices is not None:
            unsorted_indices = _invert(sorted_indices)
        return super().__new__(cls, data, batch_sizes, sorted_indices, unsorted_indices)

    def to(self, *args, **kwargs):
        return self._replace(data=self.data.to(*args, **kwargs))

    def cpu(self):
        return self

    def float(self):
        return self._replace(data=self.data.float())

    def double(self):
        return self._replace(data=self.data.double())

    @property
    def is_cuda(self):
        return False

    def is_pinned(self):
        return False


def _as_list(x):
    if x is None:
        return None
    if isinstance(x, Tensor):
        return [int(v) for v in x.tolist()]
    return [int(v) for v in x]


def _invert(idx):
    vp = _vp()
    lst = _as_list(idx)
    inv = [0] * len(lst)
    for new, old in enumerate(lst):
        inv[old] = new
    return vp.tensor(inv, dtype=vp.int64)


def pack_padded_sequence(input, lengths, batch_first=False, enforce_sorted=True):
    vp = _vp()
    lens = _as_list(lengths)
    if enforce_sorted:
        if any(lens[i] < lens[i + 1] for i in range(len(lens) - 1)):
            raise RuntimeError('`lengths` array must be sorted in decreasing order when `enforce_sorted` is True. You can pass '
                               '`enforce_sorted=False` to pack_padded_sequence and/or pack_sequence to sidestep this requirement '
                               'if you do not need ONNX exportability.')
        sorted_idx = None
        order = list(range(len(lens)))
    else:
        order = sorted(range(len(lens)), key=lambda i: -lens[i])
        sorted_idx = vp.tensor(order, dtype=vp.int64)
    if min(lens) <= 0:
        raise RuntimeError("Length of all samples has to be greater than 0, but found an element in 'lengths' that is <= 0")
    x = input.transpose(0, 1) if batch_first else input          # (T, B, *)
    if sorted_idx is not None:
        x = x.index_select(1, sorted_idx)
    slens = [lens[i] for i in order]
    T = slens[0]
    batch_sizes = [sum(1 for L in slens if L > t) for t in range(T)]
    data = vp.cat([x[t, :bs] for t, bs in enumerate(batch_sizes)], 0)
    return PackedSequence(data, vp.tensor(batch_sizes, dtype=vp.int64), sorted_idx,
                          _invert(sorted_idx) if sorted_idx is not None else None)


def pad_packed_sequence(sequence, batch_first=False, padding_value=0.0, total_length=None):
    vp = _vp()
    data, bsz = sequence.data, _as_list(sequence.batch_sizes)
    B, T = bsz[0], len(bsz)
    if total_length is not None and total_length < T:
        raise ValueError(f'Expected total_length to be at least the length of the longest sequence ({T}), got {total_length}')
    steps, off = [], 0
    feat = tuple(data.shape[1:])
    for bs in bsz:
        piece = data[off:off + bs]
        if bs < B:
            piece = vp.cat([piece, vp.full((B - bs,) + feat, padding_value, dtype=data.dtype)], 0)
        steps.append(piece)
        off += bs
    for _ in range((total_length or T) - T):
        steps.append(vp.full((B,) + feat, padding_value, dtype=data.dtype))
    out = vp.stack(steps, 0)                                      # (T, B, *) in sorted order
    lengths = [sum(1 for b in bsz if b > i) for i in range(B)]
    if sequence.unsorted_indices is not None:
        out = out.index_select(1, sequence.unsorted_indices)
        uns = _as_list(sequence.unsorted_indices)
        lengths = [lengths[uns[i]] for i in range(B)]
    if batch_first:
        out = out.transpose(0, 1)
    return out, vp.tensor(lengths, dtype=vp.int64)


def pad_sequence(sequences, batch_first=False, padding_value=0.0, padding_side='right'):
    vp = _vp()
    seqs = list(sequences)
    L = max(s.shape[0] for s in seqs)
    out = []
    for s in seqs:
        n = s.shape[0]
        if n < L:
            pad = vp.full((L - n,) + tuple(s.shape[1:]), padding_value, dtype=s.dtype)
            s = vp.cat([s, pad] if padding_side == 'right' else [pad, s], 0)
        out.append(s)
    res = vp.stack(out, 0)                                        # (B, T, *)
    return res if batch_first else res.transpose(0, 1)


def pack_sequence(sequences, enforce_sorted=True):
    lengths = [s.shape[0] for s in sequences]
    return pack_padded_sequence(pad_sequence(sequences), lengths, enforce_sorted=enforce_sorted)


def unpad_sequence(padded_sequences, lengths, batch_first=False):
    x = padded_sequences if batch_first else padded_sequences.transpose(0, 1)
    return [x[i, :L] for i, L in enumerate(_as_list(lengths))]


def unpack_sequence(packed_sequences):
    padded, lengths = pad_packed_sequence(packed_sequences, batch_first=True)
    return unpad_sequence(padded, lengths, batch_first=True)


# ============================================================================ cells


def _dtype(dtype):
    return _vp().float32 if dtype is None else dtype


def _uniform(shape, k, dtype):
    vp = _vp()
    from vectorphile.nn import init
    t = vp.empty(*shape, dtype=dtype)
    init.uniform_(t, -k, k)
    return Parameter(t)


def _lin(x, w, b):
    out = x @ w.T
    return out if b is None else out + b


def _rnn_step(gi, h, w_hh, b_hh, nonlin):
    pre = gi + _lin(h, w_hh, b_hh)
    return pre.tanh() if nonlin == 'tanh' else pre.relu()


def _lstm_step(gi, h, c, w_hh, b_hh, w_hr):
    g = gi + _lin(h, w_hh, b_hh)
    H = c.shape[-1]
    i = g[:, :H].sigmoid()
    f = g[:, H:2 * H].sigmoid()
    gg = g[:, 2 * H:3 * H].tanh()
    o = g[:, 3 * H:].sigmoid()
    c2 = f * c + i * gg
    h2 = o * c2.tanh()
    if w_hr is not None:
        h2 = h2 @ w_hr.T
    return h2, c2


def _gru_step(gi, h, w_hh, b_hh):
    gh = _lin(h, w_hh, b_hh)
    H = h.shape[-1]
    r = (gi[:, :H] + gh[:, :H]).sigmoid()
    z = (gi[:, H:2 * H] + gh[:, H:2 * H]).sigmoid()
    n = (gi[:, 2 * H:] + r * gh[:, 2 * H:]).tanh()
    return (1.0 - z) * n + z * h


class RNNCellBase(Module):
    def __init__(self, input_size, hidden_size, bias, num_chunks, device=None, dtype=None):
        super().__init__()
        self.input_size, self.hidden_size, self.bias = input_size, hidden_size, bias
        k = 1.0 / math.sqrt(hidden_size) if hidden_size > 0 else 0.0
        dt = _dtype(dtype)
        self.weight_ih = _uniform((num_chunks * hidden_size, input_size), k, dt)
        self.weight_hh = _uniform((num_chunks * hidden_size, hidden_size), k, dt)
        if bias:
            self.bias_ih = _uniform((num_chunks * hidden_size,), k, dt)
            self.bias_hh = _uniform((num_chunks * hidden_size,), k, dt)
        else:
            self.register_parameter('bias_ih', None)
            self.register_parameter('bias_hh', None)

    def extra_repr(self):
        s = f'{self.input_size}, {self.hidden_size}'
        if not self.bias:
            s += ', bias=False'
        if getattr(self, 'nonlinearity', 'tanh') != 'tanh':
            s += f', nonlinearity={self.nonlinearity}'
        return s

    def reset_parameters(self):
        from vectorphile.nn import init
        k = 1.0 / math.sqrt(self.hidden_size) if self.hidden_size > 0 else 0.0
        for p in self.parameters():
            init.uniform_(p, -k, k)

    def _prep(self, x, hx, n_states=1):
        vp = _vp()
        batched = x.dim() == 2
        if not batched:
            x = x.unsqueeze(0)
        if hx is None:
            z = vp.zeros(x.shape[0], self.hidden_size, dtype=x.dtype)
            hx = z if n_states == 1 else tuple(z for _ in range(n_states))
        elif not batched:
            hx = hx.unsqueeze(0) if n_states == 1 else tuple(h.unsqueeze(0) for h in hx)
        return x, hx, batched


class RNNCell(RNNCellBase):
    def __init__(self, input_size, hidden_size, bias=True, nonlinearity='tanh', device=None, dtype=None):
        if nonlinearity not in ('tanh', 'relu'):
            raise ValueError(f'Unknown nonlinearity: {nonlinearity}')
        super().__init__(input_size, hidden_size, bias, 1, device, dtype)
        self.nonlinearity = nonlinearity

    def forward(self, input, hx=None):
        x, h, batched = self._prep(input, hx)
        out = _rnn_step(_lin(x, self.weight_ih, self.bias_ih), h, self.weight_hh, self.bias_hh, self.nonlinearity)
        return out if batched else out.squeeze(0)


class LSTMCell(RNNCellBase):
    def __init__(self, input_size, hidden_size, bias=True, device=None, dtype=None):
        super().__init__(input_size, hidden_size, bias, 4, device, dtype)

    def forward(self, input, hx=None):
        x, (h, c), batched = self._prep(input, hx, 2)
        h2, c2 = _lstm_step(_lin(x, self.weight_ih, self.bias_ih), h, c, self.weight_hh, self.bias_hh, None)
        return (h2, c2) if batched else (h2.squeeze(0), c2.squeeze(0))


class GRUCell(RNNCellBase):
    def __init__(self, input_size, hidden_size, bias=True, device=None, dtype=None):
        super().__init__(input_size, hidden_size, bias, 3, device, dtype)

    def forward(self, input, hx=None):
        x, h, batched = self._prep(input, hx)
        out = _gru_step(_lin(x, self.weight_ih, self.bias_ih), h, self.weight_hh, self.bias_hh)
        return out if batched else out.squeeze(0)


# ============================================================================ multi-layer recurrent modules


class RNNBase(Module):
    _CHUNKS = {'RNN_TANH': 1, 'RNN_RELU': 1, 'LSTM': 4, 'GRU': 3}

    def __init__(self, mode, input_size, hidden_size, num_layers=1, bias=True, batch_first=False, dropout=0.0,
                 bidirectional=False, proj_size=0, device=None, dtype=None):
        super().__init__()
        if not (isinstance(dropout, (int, float)) and 0 <= dropout <= 1):
            raise ValueError('dropout should be a number in range [0, 1]')
        if proj_size < 0 or (proj_size and mode != 'LSTM'):
            raise ValueError('proj_size argument is only supported for LSTM, not RNN or GRU')
        if proj_size and proj_size >= hidden_size:
            raise ValueError('proj_size has to be smaller than hidden_size')
        self.mode, self.input_size, self.hidden_size = mode, input_size, hidden_size
        self.num_layers, self.bias, self.batch_first = int(num_layers), bias, batch_first
        self.dropout, self.bidirectional, self.proj_size = float(dropout), bidirectional, proj_size
        dirs = 2 if bidirectional else 1
        gate = self._CHUNKS[mode] * hidden_size
        real_h = proj_size if proj_size > 0 else hidden_size
        k = 1.0 / math.sqrt(hidden_size) if hidden_size > 0 else 0.0
        dt = _dtype(dtype)
        names_all = []
        for layer in range(self.num_layers):
            for d in range(dirs):
                in_sz = input_size if layer == 0 else real_h * dirs
                sfx = f'_l{layer}' + ('_reverse' if d else '')
                names = [f'weight_ih{sfx}', f'weight_hh{sfx}']
                setattr(self, names[0], _uniform((gate, in_sz), k, dt))
                setattr(self, names[1], _uniform((gate, real_h), k, dt))
                if bias:
                    names += [f'bias_ih{sfx}', f'bias_hh{sfx}']
                    setattr(self, names[2], _uniform((gate,), k, dt))
                    setattr(self, names[3], _uniform((gate,), k, dt))
                if proj_size > 0:
                    names.append(f'weight_hr{sfx}')
                    setattr(self, names[-1], _uniform((proj_size, hidden_size), k, dt))
                names_all += names
        self._flat_weights_names = names_all

    def _upgrade_state_dict(self, prefix, state):
        """Older checkpoints name the weights cell_<layer>_<direction>.weight_ih; shapes and gate order are the same."""
        for layer in range(self.num_layers):
            for d in range(2 if self.bidirectional else 1):
                for n in ('weight_ih', 'weight_hh', 'bias_ih', 'bias_hh'):
                    old = f'{prefix}cell_{layer}_{d}.{n}'
                    if old in state:
                        state[f'{prefix}{n}_l{layer}' + ('_reverse' if d else '')] = state.pop(old)

    @property
    def _flat_weights(self):
        return [getattr(self, n) for n in self._flat_weights_names]

    @property
    def all_weights(self):
        dirs = 2 if self.bidirectional else 1
        per = len(self._flat_weights_names) // (self.num_layers * dirs)
        w = self._flat_weights
        return [w[i:i + per] for i in range(0, len(w), per)]

    def flatten_parameters(self):
        pass

    def reset_parameters(self):
        from vectorphile.nn import init
        k = 1.0 / math.sqrt(self.hidden_size) if self.hidden_size > 0 else 0.0
        for p in self.parameters():
            init.uniform_(p, -k, k)

    def extra_repr(self):
        s = f'{self.input_size}, {self.hidden_size}'
        if self.proj_size:
            s += f', proj_size={self.proj_size}'
        if self.num_layers != 1:
            s += f', num_layers={self.num_layers}'
        if not self.bias:
            s += ', bias=False'
        if self.batch_first:
            s += ', batch_first=True'
        if self.dropout:
            s += f', dropout={self.dropout}'
        if self.bidirectional:
            s += ', bidirectional=True'
        return s

    def _weights(self, layer, d):
        sfx = f'_l{layer}' + ('_reverse' if d else '')
        return tuple(getattr(self, n + sfx, None) for n in ('weight_ih', 'weight_hh', 'bias_ih', 'bias_hh', 'weight_hr'))

    def _run(self, x, lengths, h0, c0):
        """x: (T, B, F) time-major. lengths: per batch row or None. h0/c0: per (layer, dir) of (B, H)."""
        vp, F = _vp(), _F()
        T, B = x.shape[0], x.shape[1]
        dirs = 2 if self.bidirectional else 1
        lstm, gru = self.mode == 'LSTM', self.mode == 'GRU'
        nonlin = 'relu' if self.mode == 'RNN_RELU' else 'tanh'
        masks = None
        if lengths is not None and min(lengths) < T:
            masks = [vp.tensor([[1.0] if L > t else [0.0] for L in lengths], dtype=x.dtype) for t in range(T)]
        hn, cn = [], []
        layer_in = x
        for layer in range(self.num_layers):
            outs_dir = []
            for d in range(dirs):
                w_ih, w_hh, b_ih, b_hh, w_hr = self._weights(layer, d)
                gi_all = _lin(layer_in.reshape(T * B, layer_in.shape[-1]), w_ih, b_ih).reshape(T, B, w_ih.shape[0])
                idx = layer * dirs + d
                h = h0[idx]
                c = c0[idx] if lstm else None
                outs = [None] * T
                for t in (range(T - 1, -1, -1) if d else range(T)):
                    gi = gi_all[t]
                    if lstm:
                        h2, c2 = _lstm_step(gi, h, c, w_hh, b_hh, w_hr)
                    elif gru:
                        h2 = _gru_step(gi, h, w_hh, b_hh)
                    else:
                        h2 = _rnn_step(gi, h, w_hh, b_hh, nonlin)
                    if masks is not None:
                        m = masks[t]
                        h = h2 * m + h * (1.0 - m)
                        if lstm:
                            c = c2 * m + c * (1.0 - m)
                        outs[t] = h2 * m
                    else:
                        h = h2
                        if lstm:
                            c = c2
                        outs[t] = h2
                hn.append(h)
                if lstm:
                    cn.append(c)
                outs_dir.append(vp.stack(outs, 0))
            layer_in = outs_dir[0] if dirs == 1 else vp.cat(outs_dir, -1)
            if self.dropout and self.training and layer < self.num_layers - 1:
                layer_in = F.dropout(layer_in, self.dropout, True)
        return layer_in, hn, cn

    def forward(self, input, hx=None):
        vp = _vp()
        packed = isinstance(input, PackedSequence)
        lstm = self.mode == 'LSTM'
        if packed:
            x, lens_t = pad_packed_sequence(input)                       # (T, B, F) in the caller's batch order
            lengths = _as_list(lens_t)
            batched = True
        else:
            batched = input.dim() == 3
            x = input if batched else input.unsqueeze(1)
            if batched and self.batch_first:
                x = x.transpose(0, 1)
            lengths = None
        B = x.shape[1]
        n = self.num_layers * (2 if self.bidirectional else 1)
        real_h = self.proj_size if self.proj_size > 0 else self.hidden_size
        if hx is None:
            h0 = [vp.zeros(B, real_h, dtype=x.dtype) for _ in range(n)]
            c0 = [vp.zeros(B, self.hidden_size, dtype=x.dtype) for _ in range(n)] if lstm else None
        else:
            hh, cc = hx if lstm else (hx, None)
            if not batched:
                hh = hh.unsqueeze(1)
                cc = cc.unsqueeze(1) if cc is not None else None
            h0 = [hh[i] for i in range(n)]
            c0 = [cc[i] for i in range(n)] if lstm else None
        out, hn, cn = self._run(x, lengths, h0, c0)
        h_n = vp.stack(hn, 0)
        c_n = vp.stack(cn, 0) if lstm else None
        if packed:
            out_p = pack_padded_sequence(out, lengths, enforce_sorted=False)
            out = PackedSequence(out_p.data, input.batch_sizes, input.sorted_indices, input.unsorted_indices)
        elif not batched:
            out, h_n = out.squeeze(1), h_n.squeeze(1)
            c_n = c_n.squeeze(1) if lstm else None
        elif self.batch_first:
            out = out.transpose(0, 1)
        return (out, (h_n, c_n)) if lstm else (out, h_n)


class RNN(RNNBase):
    def __init__(self, input_size, hidden_size, num_layers=1, nonlinearity='tanh', bias=True, batch_first=False, dropout=0.0,
                 bidirectional=False, device=None, dtype=None):
        if nonlinearity not in ('tanh', 'relu'):
            raise ValueError(f"Unknown nonlinearity '{nonlinearity}'. Select from 'tanh' or 'relu'.")
        super().__init__('RNN_TANH' if nonlinearity == 'tanh' else 'RNN_RELU', input_size, hidden_size, num_layers, bias,
                         batch_first, dropout, bidirectional, 0, device, dtype)
        self.nonlinearity = nonlinearity


class LSTM(RNNBase):
    def __init__(self, input_size, hidden_size, num_layers=1, bias=True, batch_first=False, dropout=0.0, bidirectional=False,
                 proj_size=0, device=None, dtype=None):
        super().__init__('LSTM', input_size, hidden_size, num_layers, bias, batch_first, dropout, bidirectional, proj_size,
                         device, dtype)


class GRU(RNNBase):
    def __init__(self, input_size, hidden_size, num_layers=1, bias=True, batch_first=False, dropout=0.0, bidirectional=False,
                 device=None, dtype=None):
        super().__init__('GRU', input_size, hidden_size, num_layers, bias, batch_first, dropout, bidirectional, 0, device, dtype)
