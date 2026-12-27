"""Image, with Pillow's names and results.

Reads PNG, JPEG (baseline and progressive), WebP (lossy and lossless), GIF, BMP and TIFF (first frame of animations); writes PNG and BMP. Modes: 1, L, LA, P, RGB, RGBA,
CMYK and I;16. Decoded pixels, convert() and resize() equal Pillow's. Pixels are held as bytes, row by row.
"""
from __future__ import annotations

import builtins as _b
import enum
import io as _io
import os
import struct
import zlib

from vectorphile._core import _vp_img as _C

MAX_IMAGE_PIXELS = 178956970
_CH = {'1': 1, 'L': 1, 'P': 1, 'LA': 2, 'RGB': 3, 'RGBA': 4, 'CMYK': 4, 'I;16': 2}


class Resampling(enum.IntEnum):
    NEAREST = 0
    LANCZOS = 1
    BILINEAR = 2
    BICUBIC = 3
    BOX = 4
    HAMMING = 5


class Transpose(enum.IntEnum):
    FLIP_LEFT_RIGHT = 0
    FLIP_TOP_BOTTOM = 1
    ROTATE_90 = 2
    ROTATE_180 = 3
    ROTATE_270 = 4
    TRANSPOSE = 5
    TRANSVERSE = 6


globals().update({m.name: m for e in (Resampling, Transpose) for m in e})


class DecompressionBombError(Exception):
    pass


def _bomb(w, h):
    if w < 1 or h < 1:
        raise ValueError('image has no pixels')
    if w * h > MAX_IMAGE_PIXELS:
        raise DecompressionBombError(f'Image size ({w * h} pixels) exceeds limit of {MAX_IMAGE_PIXELS} pixels')


def _pick(data, c, order):
    """Interleaved pixels made from channels of data (c channels) in the given order; an int >= 1000 is the constant n - 1000."""
    n = len(data) // c
    out = bytearray(n * len(order))
    for i, k in enumerate(order):
        out[i::len(order)] = data[k::c] if k < 1000 else bytes([k - 1000]) * n
    return bytes(out)


class Image:
    def __init__(self, mode='L', size=(0, 0), data=b'', palette=None, info=None, format=None):
        self.mode, self.size, self._d, self._pal = mode, (int(size[0]), int(size[1])), data, palette
        self.info, self.format = info or {}, format

    width = property(lambda self: self.size[0])
    height = property(lambda self: self.size[1])

    def __repr__(self): return f'<vectorphile.PIL.Image.Image mode={self.mode} size={self.size[0]}x{self.size[1]}>'
    def __eq__(self, o): return isinstance(o, Image) and (self.mode, self.size, self._d, self._pal) == (o.mode, o.size, o._d, o._pal)
    __hash__ = None
    def __enter__(self): return self
    def __exit__(self, *a): pass
    def load(self): return None
    def close(self): pass
    def tobytes(self): return self._d
    def getbands(self): return ('I;16',) if self.mode == 'I;16' else tuple(self.mode)
    def _new(self, data, size=None, mode=None): return Image(mode or self.mode, size or self.size, data, self._pal if (mode or self.mode) == 'P' else None, dict(self.info))
    def copy(self): return self._new(self._d)

    def _shape(self):
        c = _CH[self.mode]
        return (self.size[1], self.size[0]) + ((c,) if c > 1 and self.mode != 'I;16' else ())

    @property
    def __array_interface__(self):                                   # numpy.asarray(image)
        data = bytes(map(_b.bool, self._d)) if self.mode == '1' else self._d
        return {'version': 3, 'shape': self._shape(), 'typestr': {'1': '|b1', 'I;16': '<u2'}.get(self.mode, '|u1'), 'data': data}

    def _ndarray(self):                                              # vectorphile arrays
        import array
        from vectorphile._core import ndarray as N
        a = array.array('H' if self.mode == 'I;16' else 'B', self._d)
        a = N.NDArray(a, self._shape(), None, 'uint16' if self.mode == 'I;16' else 'uint8')
        return a != 0 if self.mode == '1' else a

    def getdata(self, band=None):
        c = _CH[self.mode]
        if self.mode == 'I;16':
            return list(struct.unpack(f'<{len(self._d) // 2}H', self._d))
        if band is not None:
            return list(self._d[band::c])
        return list(self._d) if c == 1 else list(zip(*[iter(self._d)] * c))

    def putdata(self, values):
        values = list(values)
        self._d = bytes(values) if _CH[self.mode] == 1 else bytes(v for px in values for v in px)

    def getpixel(self, xy):
        x, y = xy
        if not (0 <= x < self.size[0] and 0 <= y < self.size[1]):
            raise IndexError('image index out of range')
        c = _CH[self.mode]
        px = self._d[(y * self.size[0] + x) * c:][:c]
        return px[0] if c == 1 else px[0] | px[1] << 8 if self.mode == 'I;16' else tuple(px)

    # -- conversion
    def convert(self, mode=None):
        m, d = self.mode, self._d
        if mode is None:
            mode = 'RGB' if m == 'P' else m
        if mode == m:
            return self.copy()
        if mode not in ('L', 'LA', 'RGB', 'RGBA'):
            raise ValueError(f'conversion from {m} to {mode} not supported')
        if m == 'I;16':
            if any(d[1::2]):                                         # over 255 is clipped to white, as Pillow does
                d = bytes(255 if hi else lo for lo, hi in zip(d[::2], d[1::2]))
            else:
                d = d[::2]
            return self._new(d, mode='L').convert(mode)
        if m == '1':
            return self._new(d, mode='L').convert(mode)
        if m == 'P':
            pal = self._pal.ljust(768, b'\0')
            r, g, b = (d.translate(pal[i:768:3]) for i in range(3))
            alpha = self.info.get('transparency')
            if mode in ('LA', 'RGBA') and alpha is not None:
                t = bytearray(b'\xff' * 256)
                if isinstance(alpha, bytes):
                    t[:len(alpha)] = alpha[:256]
                else:
                    t[alpha] = 0
                a = d.translate(bytes(t))
            else:
                a = b'\xff' * len(d)
            if mode in ('L', 'LA'):
                lum = d.translate(_C.luma(pal[:768], 3))
                return self._new(lum if mode == 'L' else _merge(lum, a), mode=mode)
            return self._new(_merge(r, g, b, a) if mode == 'RGBA' else _merge(r, g, b), mode=mode)
        if m == 'CMYK':
            k = d[3::4]
            chans = []
            for i in range(3):                                       # Pillow's: 255-k, less c*(255-k)/255 rounded
                out = bytearray(len(k))
                cache = {}
                for j, pair in enumerate(zip(d[i::4], k)):
                    v = cache.get(pair)
                    if v is None:
                        nk = 255 - pair[1]
                        t = pair[0] * nk + 128
                        v = cache[pair] = max(0, nk - (((t >> 8) + t) >> 8))
                    out[j] = v
                chans.append(out)
            return self._new(_merge(*chans), mode='RGB').convert(mode)
        c = _CH[m]
        if mode in ('L', 'LA'):
            lum = d if m == 'L' else d[::2] if m == 'LA' else _C.luma(d, c)
            if mode == 'L':
                return self._new(lum, mode='L')
            return self._new(_merge(lum, d[3::4] if m == 'RGBA' else b'\xff' * len(lum)), mode='LA')
        order = {'L': (0, 0, 0, 1255), 'LA': (0, 0, 0, 1), 'RGB': (0, 1, 2, 1255), 'RGBA': (0, 1, 2, 3)}[m]
        return self._new(_pick(d, c, order[:len(mode)]), mode=mode)

    def split(self):
        c = _CH[self.mode]
        return tuple(Image('L', self.size, self._d[i::c]) for i in range(c)) if c > 1 else (self.copy(),)

    # -- geometry
    def resize(self, size, resample=None, box=None, reducing_gap=None):
        nw, nh = (int(v) for v in size)
        if nw < 1 or nh < 1:
            raise ValueError('height and width must be > 0')
        _bomb(nw, nh)
        im = self.crop(box) if box is not None else self
        f = 3 if resample is None else int(resample)
        if f not in range(6):
            raise ValueError(f'Unknown resampling filter ({resample}).')
        if (nw, nh) == im.size:
            return im.copy()
        if self.mode in ('1', 'P') or self.mode == 'I;16' and resample is None:
            f = 0
        if self.mode == 'I;16' and f:
            raise ValueError('I;16 images resize with NEAREST only')
        d = im._d
        premul = f and self.mode in ('LA', 'RGBA')
        c = _CH[self.mode]
        if premul:
            d = _alpha(d, c, True)
        d = _C.resize(d, im.size[0], im.size[1], c, nw, nh, f)
        return self._new(_alpha(d, c, False) if premul else d, (nw, nh))

    def thumbnail(self, size, resample=3):
        w, h = self.size
        s = min(size[0] / w, size[1] / h)
        if s < 1:
            im = self.resize((max(1, round(w * s)), max(1, round(h * s))), resample)
            self._d, self.size = im._d, im.size

    def crop(self, box=None):
        if box is None:
            return self.copy()
        x0, y0, x1, y1 = (int(round(v)) for v in box)
        if x1 < x0 or y1 < y0:
            raise ValueError("Coordinate 'right' or 'lower' is less than 'left' or 'upper'")
        w, h = self.size
        c = _CH[self.mode]
        a, b = min(max(x0, 0), w), min(max(x1, 0), w)
        left, right, blank = bytes((min(max(-x0, 0), x1 - x0)) * c), None, bytes((x1 - x0) * c)
        rows = []
        for y in range(y0, y1):
            row = left + self._d[(y * w + a) * c:(y * w + b) * c] if 0 <= y < h and b > a else blank
            rows.append(row.ljust((x1 - x0) * c, b'\0'))
        return self._new(b''.join(rows), (x1 - x0, y1 - y0))

    def transpose(self, method):
        m, (w, h), c = int(method), self.size, _CH[self.mode]
        chans = [self._d[i::c] for i in range(c)]
        if m == 3:
            return self._new(_merge(*[p[::-1] for p in chans]))
        flip = lambda p, w: b''.join(p[i:i + w][::-1] for i in range(0, len(p), w))
        turn = lambda p: b''.join(p[x::w] for x in range(w))         # columns become rows
        if m == 0:
            return self._new(_merge(*[flip(p, w) for p in chans]))
        if m == 1:
            return self._new(b''.join(self._d[y * w * c:(y + 1) * w * c] for y in range(h - 1, -1, -1)))
        f = {5: turn, 6: lambda p: turn(p)[::-1], 2: lambda p: flip(turn(p)[::-1], h), 4: lambda p: flip(turn(p), h)}.get(m)
        if f is None:
            raise ValueError('unknown transpose method')
        return self._new(_merge(*[f(p) for p in chans]), (h, w))

    def rotate(self, angle, resample=0, expand=False):
        a = angle % 360
        if a == 0:
            return self.copy()
        if a == 180 or (a in (90, 270) and (expand or self.size[0] == self.size[1])):
            return self.transpose({90: 2, 180: 3, 270: 4}[a])
        raise NotImplementedError('rotate: multiples of 90 degrees (with expand for images that are not square)')

    # -- writing
    def save(self, fp, format=None, **params):
        if format is None:
            format = os.path.splitext(str(getattr(fp, 'name', fp)))[1][1:]
        format = format.upper()
        if format == 'PNG':
            data = _write_png(self, params.get('compress_level', 6))
        elif format == 'BMP':
            data = _write_bmp(self)
        else:
            raise ValueError(f'vectorphile.PIL writes PNG and BMP, not {format or "an unnamed format"}')
        if hasattr(fp, 'write'):
            fp.write(data)
        else:
            with _b.open(fp, 'wb') as f:
                f.write(data)


def _merge(*chans):
    if len(chans) == 1:
        return bytes(chans[0])
    out = bytearray(len(chans[0]) * len(chans))
    for i, p in enumerate(chans):
        out[i::len(chans)] = p
    return bytes(out)


_MUL = {}


def _alpha(d, c, on):
    """Colours multiplied by alpha (on) or divided by it again, with Pillow's rounding."""
    a = d[c - 1::c]
    if a.count(255) == len(a):
        return d
    out = []
    for i in range(c - 1):
        if on:
            out.append(bytes((((t := v * k + 128) >> 8) + t) >> 8 for v, k in zip(d[i::c], a)))
        else:
            out.append(bytes(v if k in (0, 255) else min(255, 255 * v // k) for v, k in zip(d[i::c], a)))
    return _merge(*out, a)


# ===================================================================== making images

def new(mode, size, color=0):
    c = _CH[mode]
    _bomb(*size)
    px = bytes([color] * c if mode != 'I;16' else color.to_bytes(2, 'little')) if isinstance(color, int) else bytes(color)
    if isinstance(color, int) and mode in ('RGB', 'RGBA', 'LA') and color:
        px = color.to_bytes(4, 'little')[:c]
    return Image(mode, size, px * (size[0] * size[1]), bytes(v for i in range(256) for v in (i, i, i)) if mode == 'P' else None)


def frombytes(mode, size, data):
    if len(data) != size[0] * size[1] * _CH[mode]:
        raise ValueError('not enough image data' if len(data) < size[0] * size[1] * _CH[mode] else 'cannot decode image data')
    return Image(mode, size, bytes(data))


def fromarray(obj, mode=None):
    """An image from a uint8 or bool array, (H, W) or (H, W, 2 to 4): vectorphile, numpy, or anything array-like."""
    if not hasattr(obj, 'shape'):
        import vectorphile.numpy as vnp
        obj = vnp.array(obj, dtype='uint8')
    shape, dt = tuple(obj.shape), str(obj.dtype)
    m = {'uint8': {2: 'L'}, 'bool': {2: '1'}, 'uint16': {2: 'I;16'}}.get(dt, {}).get(len(shape)) or \
        (len(shape) == 3 and dt == 'uint8' and {2: 'LA', 3: 'RGB', 4: 'RGBA'}.get(shape[2])) or None
    if m is None:
        raise TypeError(f'Cannot handle this data type: {shape}, {dt}')
    if mode and mode != m and _CH.get(mode) == _CH[m]:
        m = mode
    if hasattr(obj, '_get_buf'):
        a = obj.contiguous()
        data = (a.astype('uint8') if dt == 'bool' else a)._get_buf().tobytes()
    else:
        data = obj.tobytes()
    if dt == 'bool':
        data = data.translate(bytes([0]) + b'\xff' * 255)
    return Image(m, (shape[1], shape[0]), data)


def merge(mode, bands):
    return Image(mode, bands[0].size, _merge(*[b._d for b in bands]))


# ===================================================================== reading

def open(fp, mode='r', formats=None):
    if hasattr(fp, 'read'):
        data = fp.read()
    else:
        with _b.open(fp, 'rb') as f:
            data = f.read()
    for sig, fmt, f in ((b'\x89PNG\r\n\x1a\n', 'PNG', _read_png), (b'\xff\xd8\xff', 'JPEG', _read_jpeg), (b'GIF87a', 'GIF', _read_gif), (b'GIF89a', 'GIF', _read_gif),
                        (b'BM', 'BMP', _read_bmp), (b'II*\0', 'TIFF', _read_tiff), (b'MM\0*', 'TIFF', _read_tiff), (b'RIFF', 'WEBP', _read_webp)):
        if data.startswith(sig) and (fmt != 'WEBP' or data[8:12] == b'WEBP'):
            try:
                im = f(data)
            except (IndexError, struct.error, zlib.error, KeyError, TypeError) as e:
                raise OSError(f'{fmt} file is truncated or damaged ({e})') from None
            except ValueError as e:
                raise OSError(str(e)) from None
            im.format = fmt
            return im
    raise UnidentifiedImageError(f'cannot identify image file {fp!r}')


def _chunks(data, p, end):
    while p + 8 <= end:
        kind, n = struct.unpack_from('<4sI', data, p)
        if p + 8 + n > end:
            raise ValueError('WebP file is truncated')
        yield kind, data[p + 8:p + 8 + n]
        p += 8 + n + (n & 1)


def _read_webp(data):
    size = struct.unpack_from('<I', data, 4)[0]
    if size + 8 > len(data):
        raise ValueError('WebP file is truncated')
    canvas = alpha = at = None
    flag = False
    todo = [(k, b) for k, b in _chunks(data, 12, size + 8)]
    while todo:
        kind, body = todo.pop(0)
        if kind == b'VP8X':
            flag = bool(body[0] & 16)
            canvas = int.from_bytes(body[4:7], 'little') + 1, int.from_bytes(body[7:10], 'little') + 1
            _bomb(*canvas)
        elif kind == b'ANMF' and canvas:                             # an animation: its first frame
            at = 2 * int.from_bytes(body[:3], 'little'), 2 * int.from_bytes(body[3:6], 'little')
            todo = list(_chunks(body, 16, len(body)))
        elif kind == b'ALPH' and canvas:
            alpha = body if alpha is None else alpha
        elif kind in (b'VP8 ', b'VP8L'):
            w, h, c, px = _C.webp_decode(body, kind == b'VP8L', alpha if kind == b'VP8 ' else None)
            im = Image('RGBA' if c == 4 else 'RGB', (w, h), px)
            if at is not None:
                if at[0] + w > canvas[0] or at[1] + h > canvas[1]:
                    raise ValueError('WebP animation frame lies outside the image')
                if flag:
                    im = im.convert('RGBA')
                elif c == 4:
                    im = im.convert('RGB')
                if (w, h) != canvas:
                    n, st, x = len(im.mode), canvas[0] * len(im.mode), at[0] * len(im.mode)
                    out = bytearray(st * canvas[1])
                    for y in range(h):
                        o = (at[1] + y) * st + x
                        out[o:o + w * n] = im._d[y * w * n:(y + 1) * w * n]
                    im = Image(im.mode, canvas, bytes(out))
            elif canvas and canvas != (w, h):
                raise ValueError('WebP image size does not match its header')
            elif flag and c == 3 and kind == b'VP8 ':
                im = im.convert('RGBA')
            return im
    raise ValueError('WebP file holds no image')


def _read_jpeg(data):
    w, h, c, px = _C.jpeg_decode(data)
    if c == 4:
        px = px.translate(bytes(range(255, -1, -1)))                 # stored inverted, by Adobe's convention
    return Image({1: 'L', 3: 'RGB', 4: 'CMYK'}[c], (w, h), px)


_EXPAND = {b: [bytes(((v >> s) & ((1 << b) - 1)) for v in range(256)) for s in range(8 - b, -1, -b)] for b in (1, 2, 4)}


def _unpack(rows, w, bits):
    """Rows of 1, 2 or 4-bit samples (each row padded to a byte) to one byte a sample."""
    per, st = 8 // bits, (w * bits + 7) // 8
    out = _merge(*[rows.translate(t) for t in _EXPAND[bits]])
    return out if st * per == w else b''.join(out[i:i + w] for i in range(0, len(out), st * per))


def _read_png(data):
    p, idat, pal, info, hdr = 8, [], None, {}, None
    while p + 8 <= len(data):
        n, kind = struct.unpack_from('>I4s', data, p)
        body = data[p + 8:p + 8 + n]
        if len(body) < n:
            raise ValueError('PNG file is truncated')
        if kind in (b'IHDR', b'PLTE') and zlib.crc32(kind + body) != struct.unpack_from('>I', data, p + 8 + n)[0]:
            raise ValueError(f'broken PNG file (bad checksum in {kind.decode()})')
        p += 12 + n
        if kind == b'IHDR':
            hdr = struct.unpack('>IIBBBBB', body)
            _bomb(hdr[0], hdr[1])
        elif kind == b'PLTE':
            pal = body
        elif kind == b'tRNS':
            info['transparency'] = body
        elif kind == b'IDAT':
            idat.append(body)
        elif kind == b'IEND':
            break
    if hdr is None or not idat:
        raise ValueError('PNG file has no image data')
    w, h, bits, ct, _, _, lace = hdr
    c = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}.get(ct)
    if c is None or bits not in {0: (1, 2, 4, 8, 16), 3: (1, 2, 4, 8)}.get(ct, (8, 16)) or (ct == 3 and pal is None):
        raise ValueError('bad PNG header')
    bpp = max(1, bits * c // 8)
    size = lambda pw, ph: ((pw * bits * c + 7) // 8 + 1) * ph if pw and ph else 0
    passes = [(0, 0, 1, 1)] if not lace else [(0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)]
    dims = [((w - x + dx - 1) // dx, (h - y + dy - 1) // dy) for x, y, dx, dy in passes]
    total = sum(size(*d) for d in dims)
    raw = zlib.decompressobj().decompress(b''.join(idat), total)

    def plane(raw, pw, ph):
        d = _C.png_unfilter(raw, (pw * bits * c + 7) // 8, bpp, ph)
        return _unpack(d, pw, bits) if bits < 8 else d
    nb = c * bits // 8 if bits >= 8 else 1
    if not lace:
        px = plane(raw, w, h)
    else:
        out, pos = bytearray(w * h * nb), 0
        for (x0, y0, dx, dy), (pw, ph) in zip(passes, dims):
            if pw < 1 or ph < 1:
                continue
            d = plane(raw[pos:pos + size(pw, ph)], pw, ph)
            pos += size(pw, ph)
            for r in range(ph):
                base = (y0 + r * dy) * w * nb
                row = d[r * pw * nb:(r + 1) * pw * nb]
                for k in range(nb):
                    out[base + x0 * nb + k:base + w * nb:dx * nb] = row[k::nb]
        px = bytes(out)
    if bits == 16:
        if ct == 0:
            return Image('I;16', (w, h), _merge(px[1::2], px[::2]), info=info)
        px = px[::2]
    if ct == 3:
        return Image('P', (w, h), px, pal, info)
    if bits < 8:
        px = px.translate(bytes(min(255, v * (255 // ((1 << bits) - 1))) for v in range(256)))
    return Image('1' if bits == 1 else {0: 'L', 2: 'RGB', 4: 'LA', 6: 'RGBA'}[ct], (w, h), px, info=info)


def _read_gif(data):
    w, h, flags, bg = struct.unpack_from('<HHBB', data, 6)
    _bomb(w, h)
    p, pal, trans = 13, None, None
    if flags & 128:
        n = 3 << ((flags & 7) + 1)
        pal, p = data[p:p + n], p + n

    def blocks(p):
        parts = []
        while data[p]:
            parts.append(data[p + 1:p + 1 + data[p]])
            p += 1 + data[p]
        return b''.join(parts), p + 1
    while True:
        t = data[p]
        if t == 0x21:
            kind = data[p + 1]
            body, p = blocks(p + 2)
            if kind == 0xF9 and body[0] & 1:
                trans = body[3]
        elif t == 0x2C:
            x, y, fw, fh, fl = struct.unpack_from('<HHHHB', data, p + 1)
            p += 10
            if fl & 128:
                n = 3 << ((fl & 7) + 1)
                pal, p = data[p:p + n], p + n
            if not fw or not fh:
                raise ValueError('GIF frame has no pixels')
            _bomb(max(w, x + fw), max(h, y + fh))
            lit = data[p]
            body, p = blocks(p + 1)
            px = _C.lzw_decode(body, lit, fw * fh, False)
            if fl & 64:                                              # interlaced rows
                order = [*range(0, fh, 8), *range(4, fh, 8), *range(2, fh, 4), *range(1, fh, 2)]
                rows = [None] * fh
                for i, r in enumerate(order):
                    rows[r] = px[i * fw:(i + 1) * fw]
                px = b''.join(rows)
            if (x, y, fw, fh) != (0, 0, w, h):                       # a frame smaller than the canvas
                w, h = max(w, x + fw), max(h, y + fh)
                out = bytearray(bytes([trans or 0]) * (w * h))
                for r in range(fh):
                    out[(y + r) * w + x:(y + r) * w + x + fw] = px[r * fw:(r + 1) * fw]
                px = bytes(out)
            return Image('P', (w, h), px, pal or bytes(v for i in range(256) for v in (i, i, i)), {} if trans is None else {'transparency': trans})
        else:
            raise ValueError('GIF file has no image')


def _read_bmp(data):
    off, hs = struct.unpack_from('<II', data, 10)
    if hs == 12:
        w, h, _, bits = struct.unpack_from('<HHHH', data, 18)
        comp, ncol, ent = 0, 0, 3
    else:
        w, h, _, bits, comp, _, _, _, ncol = struct.unpack_from('<iiHHIIiiI', data, 18)
        ent = 4
    up, h = h > 0, abs(h)
    _bomb(w, h)
    if comp not in (0, 3, 6) or bits not in (1, 4, 8, 16, 24, 32):
        raise ValueError(f'this kind of BMP (compression {comp}, {bits} bits) is not supported')
    st = (w * bits + 31) // 32 * 4
    if off + st * h > len(data) + (3 if bits < 32 else 0):
        raise ValueError('BMP file is truncated')
    used = (w * bits + 7) // 8
    d = b''.join(data[off + y * st:off + y * st + used] for y in (range(h - 1, -1, -1) if up else range(h)))
    if bits <= 8:
        n = min(ncol or 1 << bits, 256)
        raw = data[14 + hs:14 + hs + n * ent]
        pal = _merge(raw[2::ent], raw[1::ent], raw[::ent])
        return Image('P', (w, h), _unpack(d, w, bits) if bits < 8 else d, pal)
    if bits == 24:
        return Image('RGB', (w, h), _pick(d, 3, (2, 1, 0)))
    masks = struct.unpack_from('<III', data, 54) if comp else (0x7C00, 0x3E0, 0x1F) if bits == 16 else (0xFF0000, 0xFF00, 0xFF)
    amask = struct.unpack_from('<I', data, 66)[0] if comp and hs >= 56 else 0
    if bits == 32:
        if any(m not in (0xFF, 0xFF00, 0xFF0000, 0xFF000000) for m in masks):
            raise ValueError('unsupported BMP colour masks')
        ch = [(m.bit_length() - 1) // 8 for m in masks + ((amask,) if amask else ())]
        return Image('RGBA' if amask else 'RGB', (w, h), _pick(d, 4, ch))
    v = struct.unpack(f'<{w * h}H', d)
    chans = []
    for m in masks:
        sh = (m & -m).bit_length() - 1
        top = m >> sh
        t = [i * 255 // top for i in range(top + 1)]
        chans.append(bytes(t[(x & m) >> sh] for x in v))
    return Image('RGB', (w, h), _merge(*chans))


def _packbits(d, size):
    out, p = bytearray(), 0
    while p < len(d) and len(out) < size:
        n = d[p]
        if n < 128:
            out += d[p + 1:p + 2 + n]
            p += 2 + n
        else:
            if n > 128:
                out += d[p + 1:p + 2] * (257 - n)
            p += 2 if n > 128 else 1
    return bytes(out)


def _read_tiff(data):
    e = '<' if data[:2] == b'II' else '>'
    p = struct.unpack_from(e + 'I', data, 4)[0]
    tags = {}
    for i in range(struct.unpack_from(e + 'H', data, p)[0]):
        tag, typ, n = struct.unpack_from(e + 'HHI', data, p + 2 + 12 * i)
        f = {1: 'B', 3: 'H', 4: 'I', 7: 'B'}.get(typ)
        if f and n < 1 << 24:
            sz = struct.calcsize(f) * n
            at = p + 10 + 12 * i if sz <= 4 else struct.unpack_from(e + 'I', data, p + 10 + 12 * i)[0]
            tags[tag] = struct.unpack_from(f'{e}{n}{f}', data, at)
    one = lambda t, d=None: tags[t][0] if t in tags else d
    w, h, bits, comp, photo, c = one(256), one(257), one(258, 1), one(259, 1), one(262, 1), one(277, 1)
    _bomb(w, h)
    if bits not in (1, 4, 8, 16) or any(b != bits for b in tags.get(258, ())) or one(284, 1) != 1 or one(266, 1) != 1 or one(339, 1) != 1 \
            or (photo, c) not in ((0, 1), (1, 1), (1, 2), (2, 3), (2, 4), (3, 1), (5, 4)) or (bits < 8 and c > 1):
        raise ValueError('this kind of TIFF is not supported')
    if comp not in (1, 5, 8, 32946, 32773):
        raise ValueError(f'TIFF compression {comp} is not supported')
    tiled = 322 in tags
    tw, th = (one(322), one(323)) if tiled else (w, min(one(278, h), h))
    _bomb(tw, th)
    offs, counts = tags[324 if tiled else 273], tags.get(325 if tiled else 279)
    nb = c * bits // 8 if bits >= 8 else 1
    st, across = (tw * c * bits + 7) // 8, (w + tw - 1) // tw
    out = bytearray(w * h * nb)
    for i in range(across * ((h + th - 1) // th)):
        x, y = i % across * tw, i // across * th
        rows = th if tiled else min(th, h - y)
        d = data[offs[i]:offs[i] + (counts[i] if counts else st * rows)]
        need = st * rows
        if comp == 5:
            d = _C.lzw_decode(d, 8, need, True)
        elif comp in (8, 32946):
            d = zlib.decompressobj().decompress(d, need)
        elif comp == 32773:
            d = _packbits(d, need)
        if len(d) < need:
            raise ValueError('TIFF file is truncated')
        if one(317, 1) == 2:                                         # rows stored as differences: PNG's "sub" filter
            if bits != 8:
                raise ValueError('this TIFF predictor is not supported')
            d = _C.png_unfilter(b''.join(b'\x01' + d[k:k + st] for k in range(0, need, st)), st, c, rows)
        elif one(317, 1) != 1:
            raise ValueError('this TIFF predictor is not supported')
        if bits < 8:
            d = _unpack(d[:need], tw, bits)
        n = min(tw, w - x) * nb
        for r in range(min(rows, h - y)):
            at = ((y + r) * w + x) * nb
            out[at:at + n] = d[r * tw * nb:r * tw * nb + n]
    px = bytes(out)
    if bits == 16:
        if c == 1 and photo == 1:
            return Image('I;16', (w, h), px if e == '<' else _merge(px[1::2], px[::2]))
        if photo in (0, 3):
            raise ValueError('this kind of TIFF is not supported')
        px = px[1::2] if e == '<' else px[::2]
    if photo == 3:
        cm = tags[320]
        n = len(cm) // 3
        return Image('P', (w, h), px, bytes(cm[k * n + i] >> 8 for i in range(n) for k in range(3)))
    if bits < 8:
        px = px.translate(bytes(min(255, v * (255 // ((1 << bits) - 1))) for v in range(256)))
    if photo == 0:
        px = px.translate(bytes(range(255, -1, -1)))
    return Image('1' if bits == 1 else {(0, 1): 'L', (1, 1): 'L', (1, 2): 'LA', (2, 3): 'RGB', (2, 4): 'RGBA', (5, 4): 'CMYK'}[photo, c], (w, h), px)


# ===================================================================== writing

def _write_png(im, level=6):
    if im.mode == 'CMYK':
        raise ValueError('cannot write mode CMYK as PNG')
    bits, ct = {'1': (1, 0), 'L': (8, 0), 'LA': (8, 4), 'P': (8, 3), 'RGB': (8, 2), 'RGBA': (8, 6), 'I;16': (16, 0)}[im.mode]
    (w, h), d = im.size, im._d
    if bits == 1:
        d = b''.join(int(''.join('1' if v else '0' for v in d[y * w:(y + 1) * w]).ljust(-(-w // 8) * 8, '0'), 2).to_bytes(-(-w // 8), 'big') for y in range(h))
    elif bits == 16:
        d = _merge(d[1::2], d[::2])
    st = len(d) // h
    chunk = lambda k, b: struct.pack('>I', len(b)) + k + b + struct.pack('>I', zlib.crc32(k + b))
    raw = b''.join(b'\0' + d[i:i + st] for i in range(0, len(d), st))
    out = b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, bits, ct, 0, 0, 0))
    if ct == 3:
        out += chunk(b'PLTE', im._pal[:768])
    t = im.info.get('transparency')
    if ct == 3 and t is not None:
        out += chunk(b'tRNS', t if isinstance(t, bytes) else b'\xff' * t + b'\0')
    return out + chunk(b'IDAT', zlib.compress(raw, level)) + chunk(b'IEND', b'')


def _write_bmp(im):
    im = im if im.mode in ('L', 'RGB') else im.convert('RGB')
    (w, h), c = im.size, _CH[im.mode]
    d = im._d if c == 1 else _pick(im._d, 3, (2, 1, 0))
    pal = b''.join(bytes((i, i, i, 0)) for i in range(256)) if c == 1 else b''
    st = (w * c + 3) // 4 * 4
    body = b''.join(d[y * w * c:(y + 1) * w * c].ljust(st, b'\0') for y in range(h - 1, -1, -1))
    off = 54 + len(pal)
    return b'BM' + struct.pack('<IHHI', off + len(body), 0, 0, off) + struct.pack('<IiiHHIIiiII', 40, w, h, 1, 8 * c, 0, len(body), 3780, 3780, 256 if c == 1 else 0, 0) + pal + body
