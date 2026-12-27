"""WAV files with scipy.io.wavfile's results: (rate, array), one column a channel; 8-bit samples are uint8, 24-bit ones are int32
shifted left by 8, float files are float32 or float64."""
import struct

import vectorphile.numpy as np

_KIND = {(1, 8): 'uint8', (1, 16): 'int16', (1, 32): 'int32', (1, 64): 'int64', (3, 32): 'float32', (3, 64): 'float64'}


def read(filename):
    if hasattr(filename, 'read'):
        d = filename.read()
    else:
        with open(filename, 'rb') as f:
            d = f.read()
    if d[:4] != b'RIFF' or d[8:12] != b'WAVE':
        raise ValueError('not a WAV file')
    p, fmt = 12, None
    while p + 8 <= len(d):
        kind, n = struct.unpack_from('<4sI', d, p)
        p += 8
        if kind == b'fmt ':
            tag, ch, rate, _, block, bits = struct.unpack_from('<HHIIHH', d, p)
            if tag == 0xFFFE and n >= 26:                             # extensible: the real format starts the GUID
                tag = struct.unpack_from('<H', d, p + 24)[0]
            fmt = tag, ch, rate, bits
        elif kind == b'data':
            if fmt is None:
                raise ValueError('WAV file has no format chunk')
            tag, ch, rate, bits = fmt
            raw = d[p:p + n]
            if (tag, bits) == (1, 24):
                m = len(raw) // 3
                out = bytearray(4 * m)
                for i in range(3):
                    out[i + 1::4] = raw[i:3 * m:3]
                raw, bits = bytes(out), 32
            if (tag, bits) not in _KIND or ch < 1:
                raise ValueError(f'WAV format {tag} with {bits} bits is not supported')
            step = ch * bits // 8
            a = np.frombuffer(raw[:len(raw) // step * step], dtype=_KIND[tag, bits])
            return rate, a.reshape(-1, ch) if ch > 1 else a
        p += n + (n & 1)
    raise ValueError('WAV file has no data')


def write(filename, rate, data):
    a = np.asarray(data)
    kind = str(a.dtype)
    if kind not in _KIND.values():
        raise ValueError(f'cannot write {kind} samples to a WAV file; convert to int16 or float32')
    tag, bits = next(k for k, v in _KIND.items() if v == kind)
    ch = 1 if a.ndim == 1 else a.shape[1]
    raw = a.tobytes()
    block = ch * bits // 8
    fmt = struct.pack('<HHIIHH', tag, ch, int(rate), int(rate) * block, block, bits)
    extra = b'' if tag == 1 else b'\0\0'
    fact = b'' if tag == 1 else struct.pack('<4sII', b'fact', 4, a.shape[0])
    body = b'WAVE' + struct.pack('<4sI', b'fmt ', len(fmt + extra)) + fmt + extra + fact + struct.pack('<4sI', b'data', len(raw)) + raw + b'\0' * (len(raw) & 1)
    out = b'RIFF' + struct.pack('<I', len(body)) + body
    if hasattr(filename, 'write'):
        filename.write(out)
    else:
        with open(filename, 'wb') as f:
            f.write(out)
