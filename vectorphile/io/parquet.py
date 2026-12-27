"""Apache Parquet files, read and written without pyarrow.

    cols, meta = read_parquet_columns(path)        # {name: NDArray | list}, schema details
    write_parquet_columns(path, {'x': [...], 'label': [...]})

Reading covers flat schemas (one value per row in each column) as written by pyarrow/pandas, Spark, Polars and DuckDB: all
physical types, PLAIN / dictionary / RLE / delta / byte-stream-split encodings, data pages v1 and v2, and UNCOMPRESSED, SNAPPY,
GZIP and ZSTD compression (ZSTD through Python 3.14's compression.zstd). Numbers without nulls come back as NDArrays; numbers with
nulls as float64 with NaN (as pandas does); text, dates and times as lists with None for nulls. Writing makes files every Parquet
reader accepts: PLAIN values, dictionary-encoded text, definition levels for nulls, ZSTD (or GZIP) compression.
"""
from __future__ import annotations

import array as _array
import datetime as _dt
import io as _io
import math
import struct
import zlib

from vectorphile._core import ndarray as _N
from vectorphile._core.dtypes import _DType

try:
    from vectorphile._core import _vp_core as _VC
except ImportError:                                                  # no C core: the pure-Python decoders below
    _VC = None
_RLE_C = getattr(_VC, 'rle_hybrid', None)
_SNAPPY_C = getattr(_VC, 'snappy_decompress', None)

MAGIC = b'PAR1'
BOOLEAN, INT32, INT64, INT96, FLOAT, DOUBLE, BYTE_ARRAY, FIXED_LEN_BYTE_ARRAY = range(8)
PLAIN, PLAIN_DICTIONARY, RLE, BIT_PACKED, DELTA_BINARY_PACKED, DELTA_LENGTH_BYTE_ARRAY, DELTA_BYTE_ARRAY, RLE_DICTIONARY, \
    BYTE_STREAM_SPLIT = 0, 2, 3, 4, 5, 6, 7, 8, 9
UNCOMPRESSED, SNAPPY, GZIP, LZO, BROTLI, LZ4, ZSTD, LZ4_RAW = range(8)
_CODEC_NAMES = {0: 'UNCOMPRESSED', 1: 'SNAPPY', 2: 'GZIP', 3: 'LZO', 4: 'BROTLI', 5: 'LZ4', 6: 'ZSTD', 7: 'LZ4_RAW'}


# ===================================================================== Thrift compact protocol

class _TReader:
    def __init__(self, buf, pos=0):
        self.b, self.p = buf, pos

    def varint(self):
        n = s = 0
        b = self.b
        while True:
            c = b[self.p]
            self.p += 1
            n |= (c & 0x7F) << s
            if c < 0x80:
                return n
            s += 7

    def zigzag(self):
        n = self.varint()
        return (n >> 1) ^ -(n & 1)

    def value(self, t):
        if t == 1:
            return True
        if t == 2:
            return False
        if t == 3:
            v = self.b[self.p]
            self.p += 1
            return v - 256 if v > 127 else v
        if t in (4, 5, 6):
            return self.zigzag()
        if t == 7:
            v = struct.unpack_from('<d', self.b, self.p)[0]
            self.p += 8
            return v
        if t == 8:
            n = self.varint()
            v = bytes(self.b[self.p:self.p + n])
            self.p += n
            return v
        if t in (9, 10):
            h = self.b[self.p]
            self.p += 1
            size, et = h >> 4, h & 0x0F
            if size == 15:
                size = self.varint()
            if et in (1, 2):
                out = []
                for _ in range(size):
                    out.append(self.b[self.p] == 1)
                    self.p += 1
                return out
            return [self.value(et) for _ in range(size)]
        if t == 11:
            size = self.varint()
            if not size:
                return {}
            h = self.b[self.p]
            self.p += 1
            kt, vt = h >> 4, h & 0x0F
            return {self.value(kt): self.value(vt) for _ in range(size)}
        if t == 12:
            return self.struct()
        raise ValueError(f'Parquet metadata: unknown Thrift type {t}')

    def struct(self):
        out, last = {}, 0
        while True:
            h = self.b[self.p]
            self.p += 1
            if h == 0:
                return out
            delta, t = h >> 4, h & 0x0F
            fid = last + delta if delta else self.zigzag()
            out[fid] = self.value(t)
            last = fid


class _TWriter:
    """Thrift compact encoding of nested (field id, type, value) lists. Types: 'i32', 'i64', 'bin', 'bool', 'struct', 'list:<t>'."""
    def __init__(self):
        self.out = bytearray()

    def varint(self, n):
        while True:
            if n < 0x80:
                self.out.append(n)
                return
            self.out.append((n & 0x7F) | 0x80)
            n >>= 7

    def zigzag(self, n):
        self.varint((n << 1) ^ (n >> 63))

    _CODE = {'bool': 1, 'i8': 3, 'i16': 4, 'i32': 5, 'i64': 6, 'double': 7, 'bin': 8, 'struct': 12}

    def struct(self, fields):
        last = 0
        for fid, t, v in fields:
            if v is None:
                continue
            code = 9 if t.startswith('list') else (1 if v else 2) if t == 'bool' else self._CODE[t]
            delta = fid - last
            if 0 < delta <= 15:
                self.out.append((delta << 4) | code)
            else:
                self.out.append(code)
                self.zigzag(fid)
            last = fid
            if t != 'bool':
                self.value(t, v)
        self.out.append(0)

    def value(self, t, v):
        if t in ('i8',):
            self.out.append(v & 0xFF)
        elif t in ('i16', 'i32', 'i64'):
            self.zigzag(int(v))
        elif t == 'double':
            self.out += struct.pack('<d', v)
        elif t == 'bin':
            b = v.encode('utf-8') if isinstance(v, str) else v
            self.varint(len(b))
            self.out += b
        elif t == 'struct':
            self.struct(v)
        elif t.startswith('list:'):
            et = t[5:]
            code = 1 if et == 'bool' else self._CODE[et]
            if len(v) < 15:
                self.out.append((len(v) << 4) | code)
            else:
                self.out.append(0xF0 | code)
                self.varint(len(v))
            for x in v:
                if et == 'bool':
                    self.out.append(1 if x else 2)
                else:
                    self.value(et, x)
        else:
            raise ValueError(t)


# ===================================================================== decompression

def _snappy_decompress(src):
    """Raw Snappy (the block format Parquet uses)."""
    src = memoryview(src)
    p, n, s = 0, 0, 0
    while True:
        c = src[p]
        p += 1
        n |= (c & 0x7F) << s
        if c < 0x80:
            break
        s += 7
    out = bytearray()
    end = len(src)
    if n > end * 32 + 64:
        raise ValueError('corrupt Snappy data')
    while p < end:
        tag = src[p]
        p += 1
        kind = tag & 3
        if kind == 0:
            ln = tag >> 2
            if ln >= 60:
                nb = ln - 59
                ln = int.from_bytes(src[p:p + nb], 'little')
                p += nb
            ln += 1
            out += src[p:p + ln]
            p += ln
            continue
        if kind == 1:
            ln = ((tag >> 2) & 7) + 4
            off = ((tag >> 5) << 8) | src[p]
            p += 1
        elif kind == 2:
            ln = (tag >> 2) + 1
            off = src[p] | (src[p + 1] << 8)
            p += 2
        else:
            ln = (tag >> 2) + 1
            off = int.from_bytes(src[p:p + 4], 'little')
            p += 4
        if off == 0 or off > len(out):
            raise ValueError('corrupt Snappy data')
        start = len(out) - off
        if off >= ln:
            out += out[start:start + ln]
        else:   # the copy overlaps what it writes: repeat the pattern
            pat = out[start:]
            q, r = divmod(ln, off)
            out += pat * q + pat[:r]
    if len(out) != n:
        raise ValueError('corrupt Snappy data (length mismatch)')
    return bytes(out)


def _zstd():
    try:
        from compression import zstd
        return zstd
    except ImportError:
        return None


def _decompress(codec, data, size):
    if codec == UNCOMPRESSED:
        return data
    if codec == SNAPPY:
        return _SNAPPY_C(data) if _SNAPPY_C else _snappy_decompress(data)
    if codec == GZIP:
        return zlib.decompress(data, 47)        # gzip or zlib header
    if codec == ZSTD:
        z = _zstd()
        if z is None:
            raise ValueError('this Parquet file uses ZSTD, which needs Python 3.14 (compression.zstd)')
        return z.decompress(data)
    raise ValueError(f'Parquet compression {_CODEC_NAMES.get(codec, codec)} is not supported (use SNAPPY, GZIP, ZSTD or none)')


# ===================================================================== value decoding

def _rle_hybrid(buf, pos, end, width, count):
    """RLE / bit-packed hybrid values (levels, dictionary indices, booleans)."""
    out = []
    mask = (1 << width) - 1
    nbytes = (width + 7) // 8
    while len(out) < count and pos < end:
        h = s = 0
        while True:
            c = buf[pos]
            pos += 1
            h |= (c & 0x7F) << s
            if c < 0x80:
                break
            s += 7
        if h & 1:
            groups = min(h >> 1, (count - len(out) + 7) // 8)          # a corrupt header cannot ask for more than is left
            nb = groups * width
            if width:
                v = int.from_bytes(buf[pos:pos + nb], 'little')
                out.extend((v >> (i * width)) & mask for i in range(groups * 8))
            else:
                out.extend([0] * (groups * 8))
            pos += (h >> 1) * width
        else:
            run = min(h >> 1, count - len(out))
            v = int.from_bytes(buf[pos:pos + nbytes], 'little') if nbytes else 0
            pos += nbytes
            out.extend([v] * run)
    del out[count:]
    return out, pos


def _rle_arr(buf, pos, end, width, count):
    """_rle_hybrid's values as an int32 NDArray (decoded in C when the core has it)."""
    if _RLE_C is not None and width <= 32:
        out = _array.array('i', bytes(4 * count))
        k, _ = _RLE_C(buf, pos, end, width, count, out)
        if k < count:
            del out[k:]
        return _N.array(out, None)
    vals, _ = _rle_hybrid(buf, pos, end, width, count)
    return _N.array(_array.array('i', vals), None) if vals else _N.zeros((0,), _DType('int32'))


def _width(n):
    return max(0, int(n).bit_length())


def _delta_binary(buf, pos, count):
    """DELTA_BINARY_PACKED integers. Returns (values, position after)."""
    r = _TReader(buf, pos)
    block, minis, total = r.varint(), r.varint(), r.varint()
    first = r.zigzag()
    out = [first] if total else []
    per_mini = block // minis if minis else 0
    while len(out) < total:
        min_delta = r.zigzag()
        widths = list(buf[r.p:r.p + minis])
        r.p += minis
        for w in widths:
            if len(out) >= total:
                break
            nb = per_mini * w // 8
            v = int.from_bytes(buf[r.p:r.p + nb], 'little') if w else 0
            mask = (1 << w) - 1
            for i in range(per_mini):
                if len(out) >= total:
                    break
                out.append(out[-1] + min_delta + ((v >> (i * w)) & mask))
            r.p += nb
        # skip unused miniblocks of the last block (their widths are present but data is not)
    return out[:count], r.p


def _plain(buf, pos, end, ptype, n, type_length):
    if ptype == DOUBLE or ptype == FLOAT or ptype == INT32 or ptype == INT64:
        code = {DOUBLE: 'd', FLOAT: 'f', INT32: 'i', INT64: 'q'}[ptype]
        a = _array.array(code)
        a.frombytes(bytes(buf[pos:pos + n * a.itemsize]))
        return a
    if ptype == BOOLEAN:
        nb = (n + 7) // 8
        v = int.from_bytes(buf[pos:pos + nb], 'little')
        return [bool((v >> i) & 1) for i in range(n)]
    if ptype == BYTE_ARRAY:
        out = []
        unpack = struct.unpack_from
        for _ in range(n):
            ln = unpack('<I', buf, pos)[0]
            pos += 4
            out.append(bytes(buf[pos:pos + ln]))
            pos += ln
        return out
    if ptype == FIXED_LEN_BYTE_ARRAY:
        return [bytes(buf[pos + i * type_length:pos + (i + 1) * type_length]) for i in range(n)]
    if ptype == INT96:
        out = []
        for i in range(n):
            nanos, jday = struct.unpack_from('<qi', buf, pos + 12 * i)
            out.append((jday - 2440588) * 86400 * 10**9 + nanos)     # nanoseconds since 1970
        return out
    raise ValueError(f'Parquet physical type {ptype} is not supported')


def _byte_stream_split(buf, pos, ptype, n):
    size = {FLOAT: 4, DOUBLE: 8, INT32: 4, INT64: 8}[ptype]
    raw = bytes(buf[pos:pos + n * size])
    joined = bytes(raw[k * n + i] for i in range(n) for k in range(size))
    return _plain(joined, 0, len(joined), ptype, n, 0)


def _decode_values(buf, pos, end, enc, ptype, n, type_length, dictionary):
    if enc in (PLAIN_DICTIONARY, RLE_DICTIONARY):
        width = buf[pos]
        idx = _rle_arr(buf, pos + 1, end, width, n)
        if dictionary is None:
            raise ValueError('Parquet data page refers to a dictionary the column does not have')
        if isinstance(dictionary, _array.array):
            d = _N.array(dictionary, None)
            if idx.size and (int(idx.min()) < 0 or int(idx.max()) >= len(dictionary)):
                raise ValueError('Parquet dictionary index out of range')
            return d[idx.astype('int64')] if idx.size else _N.zeros((0,), str(d.dtype))
        return [dictionary[i] for i in idx.tolist()]
    if enc == PLAIN:
        return _plain(buf, pos, end, ptype, n, type_length)
    if enc == RLE and ptype == BOOLEAN:
        ln = struct.unpack_from('<I', buf, pos)[0]
        return (_rle_arr(buf, pos + 4, pos + 4 + ln, 1, n) != 0).tolist()
    if enc == DELTA_BINARY_PACKED:
        vals, _ = _delta_binary(buf, pos, n)
        return _array.array('q' if ptype == INT64 else 'i', vals)
    if enc == DELTA_LENGTH_BYTE_ARRAY:
        lens, p = _delta_binary(buf, pos, n)
        out = []
        for ln in lens:
            out.append(bytes(buf[p:p + ln]))
            p += ln
        return out
    if enc == DELTA_BYTE_ARRAY:
        pre, p = _delta_binary(buf, pos, n)
        suf_lens, p = _delta_binary(buf, p, n)
        out, prev = [], b''
        for a, b in zip(pre, suf_lens):
            cur = prev[:a] + bytes(buf[p:p + b])
            p += b
            out.append(cur)
            prev = cur
        return out
    if enc == BYTE_STREAM_SPLIT:
        return _byte_stream_split(buf, pos, ptype, n)
    raise ValueError(f'Parquet encoding {enc} is not supported')


# ===================================================================== reading

class _Column:
    def __init__(self, el, max_def, path):
        self.name = path
        self.ptype = el.get(1)
        self.type_length = el.get(2, 0)
        self.converted = el.get(6)
        self.logical = el.get(10) or {}
        self.scale = el.get(7, 0)
        self.max_def = max_def
        self.optional = el.get(3, 0) == 1


def _schema(elements, skip_lists=False):
    """The leaf columns. Fields of a struct are named 'struct.field'. A list (or map) column is refused, or, with skip_lists, left out;
    every leaf's place in the file is kept in .leaf."""
    cols, pos, leaf = [], [1], [0]

    def walk(path, depth, inside_list):
        el = elements[pos[0]]
        pos[0] += 1
        name = path + (el.get(4, b'').decode('utf-8'),)
        lst = inside_list or el.get(3) == 2
        depth += 1 if el.get(3, 0) in (1, 2) else 0
        if el.get(5):
            for _ in range(el.get(5)):
                walk(name, depth, lst)
            return
        i = leaf[0]
        leaf[0] += 1
        if lst:
            if skip_lists:
                return
            raise ValueError(f'Parquet column {name[0]!r} is a list; vectorphile reads flat tables and structs')
        c = _Column(el, depth, '.'.join(name))
        c.leaf = i
        cols.append(c)
    for _ in range(elements[0].get(5, 0)):
        walk((), 0, False)
    return cols


def read_metadata(f):
    f.seek(0, 2)
    size = f.tell()
    if size < 12:
        raise ValueError('not a Parquet file (too short)')
    f.seek(size - 8)
    tail = f.read(8)
    if tail[4:] != MAGIC:
        raise ValueError('not a Parquet file (no PAR1 footer)')
    ml = struct.unpack('<I', tail[:4])[0]
    f.seek(size - 8 - ml)
    return _TReader(f.read(ml)).struct()


def _chunk(f, col, cmeta):
    """All values of one column chunk: (values, present mask or None)."""
    codec = cmeta.get(4, 0)
    start = cmeta.get(11) if cmeta.get(11) else cmeta.get(9)
    start = min(start, cmeta.get(9)) if cmeta.get(11) else start
    f.seek(start)
    raw = f.read(cmeta.get(7))
    total = cmeta.get(5)
    pos, dictionary = 0, None
    pieces, present = [], [] if col.max_def else None
    got = 0
    while got < total and pos < len(raw):
        r = _TReader(raw, pos)
        ph = r.struct()
        pos = r.p
        ptype_page, csize, usize = ph.get(1), ph.get(3), ph.get(2)
        body = raw[pos:pos + csize]
        pos += csize
        if ptype_page == 2:                                   # dictionary page
            dh = ph.get(7, {})
            data = _decompress(codec, body, usize)
            dictionary = _plain(data, 0, len(data), col.ptype, dh.get(1, 0), col.type_length)
            continue
        if ptype_page == 0:                                   # data page v1
            hdr = ph.get(5, {})
            n = hdr.get(1)
            data = _decompress(codec, body, usize)
            p = 0
            if col.max_def:
                ln = struct.unpack_from('<I', data, p)[0]
                levels = _rle_arr(data, p + 4, p + 4 + ln, _width(col.max_def), n)
                p += 4 + ln
            else:
                levels = None
            enc = hdr.get(2)
        elif ptype_page == 3:                                 # data page v2: levels are never compressed
            hdr = ph.get(8, {})
            n = hdr.get(1)
            dl, rl = hdr.get(5, 0), hdr.get(6, 0)
            lv = body[rl:rl + dl]
            levels = _rle_arr(lv, 0, len(lv), _width(col.max_def), n) if col.max_def else None
            values = body[rl + dl:]
            data = _decompress(codec, values, usize - rl - dl) if hdr.get(7, True) else values
            p = 0
            enc = hdr.get(4)
        else:
            continue
        if levels is not None:
            if levels.size < n:
                raise ValueError('Parquet page has fewer definition levels than values')
            ok = levels == col.max_def
            nvals = int(ok.sum())
        else:
            nvals = n
        pieces.append(_decode_values(data, p, len(data), enc, col.ptype, nvals, col.type_length, dictionary))
        if present is not None:
            present.append(ok)
        got += n
    return pieces, present


def _convert(col, vals):
    """Physical values to Python/vectorphile ones by the column's logical type."""
    lt, ct = col.logical, col.converted
    if col.ptype == BYTE_ARRAY or col.ptype == FIXED_LEN_BYTE_ARRAY:
        if 1 in lt or 12 in lt or 4 in lt or ct in (0, 4, 19):       # a column the file does not mark as text stays bytes, as in pyarrow
            out = []
            for v in vals:
                try:
                    out.append(v.decode('utf-8'))
                except UnicodeDecodeError:
                    out.append(v)
            return out
        if 5 in lt or ct == 5:                                 # decimal
            scale = (lt.get(5) or {}).get(1, col.scale)
            return [int.from_bytes(v, 'big', signed=True) / 10 ** scale for v in vals]
        return list(vals)
    if 6 in lt or ct == 6:                                     # date: days since 1970
        base = _dt.date(1970, 1, 1)
        return [base + _dt.timedelta(days=int(v)) for v in _tolist(vals)]
    if 8 in lt or ct in (9, 10) or col.ptype == INT96:         # timestamp
        unit = (lt.get(8) or {}).get(2, {})
        per = 10**3 if (1 in unit or ct == 9) else 10**9 if (3 in unit or col.ptype == INT96) else 10**6
        base = _dt.datetime(1970, 1, 1)
        return [base + _dt.timedelta(microseconds=int(v) * 10**6 // per) for v in _tolist(vals)]
    if 5 in lt or ct == 5:
        scale = (lt.get(5) or {}).get(1, col.scale)
        return [int(v) / 10 ** scale for v in _tolist(vals)]
    return vals


def _tolist(v):
    return v.tolist() if hasattr(v, 'tolist') else list(v)


def _numeric_kind(col):
    if col.ptype in (DOUBLE, FLOAT):
        return 'float64' if col.ptype == DOUBLE else 'float32'
    if col.ptype in (INT32, INT64) and not (6 in col.logical or 8 in col.logical or 5 in col.logical or col.converted in (5, 6, 9, 10)):
        bits = ((col.logical.get(10) or {}).get(1) or (32 if col.ptype == INT32 else 64))
        signed = (col.logical.get(10) or {}).get(2, True) and col.converted not in (11, 12, 13, 14)
        return ('int' if signed else 'uint') + str(bits) if bits in (8, 16, 32, 64) else 'int64'
    if col.ptype == BOOLEAN:
        return 'bool'
    return None


def read_parquet_columns(source, columns=None, skip_lists=False):
    """{name: values} and {'num_rows', 'schema': {name: kind}, 'key_value_metadata'} for a Parquet file (path, bytes or file)."""
    f = source if hasattr(source, 'read') else _io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else open(str(source), 'rb')
    try:
        meta = read_metadata(f)
        cols = _schema(meta[2], skip_lists)
        want = [c for c in cols if columns is None or c.name in columns]
        if columns is not None:
            missing = set(columns) - {c.name for c in cols}
            if missing:
                raise KeyError(f'Parquet file has no column {sorted(missing)[0]!r}')
        out = {}
        for c in want:
            pieces, present = [], [] if c.max_def else None
            for rg in meta.get(4, []):
                cm = rg[1][c.leaf].get(3)
                p, pr = _chunk(f, c, cm)
                pieces.extend(p)
                if present is not None:
                    present.extend(pr)
            out[c.name] = _assemble(c, pieces, present)
        kv = {k.get(1, b'').decode(): (k.get(2) or b'').decode('utf-8', 'replace') for k in meta.get(5, []) or []}
        kinds = {c.name: (_numeric_kind(c) or 'object') for c in want}
        return out, {'num_rows': meta.get(3, 0), 'schema': kinds, 'key_value_metadata': kv, 'created_by': (meta.get(6) or b'').decode()}
    finally:
        if not hasattr(source, 'read'):
            f.close()


def _assemble(col, pieces, present):
    kind = _numeric_kind(col)
    if kind and kind != 'bool':
        arrays = [p if isinstance(p, _N.NDArray) else _N.array(p if isinstance(p, _array.array) else _array.array('q', p), None) for p in pieces]
        vals = _N.from_nested([], _DType(kind)) if not arrays else arrays[0] if len(arrays) == 1 else _concat(arrays)
        if str(vals.dtype) != kind:
            vals = vals.astype(kind)
        mask = _present_mask(present)
        if mask is None or bool(mask.all()):
            return vals
        out = _N.full((mask.size,), float('nan'), _DType('float64'))
        out[mask] = vals.astype('float64')
        return out
    vals = []
    for p in pieces:
        vals.extend(_convert(col, p.tolist() if isinstance(p, _N.NDArray) else list(p) if isinstance(p, _array.array) else p))
    mask = _present_mask(present)
    if kind == 'bool' and (mask is None or bool(mask.all())):
        return _N.from_nested(vals, _DType('bool')) if vals else _N.zeros((0,), _DType('bool'))
    if mask is None or bool(mask.all()):
        return vals
    it = iter(vals)
    return [next(it) if ok else None for ok in mask.tolist()]


def _present_mask(present):
    """The per-page masks of present values as one bool NDArray (None for a required column)."""
    if present is None:
        return None
    if not present:
        return _N.zeros((0,), _DType('bool'))
    return present[0] if len(present) == 1 else _concat(present)


def _concat(arrays):
    from vectorphile._core import ops as _O
    return _O.concatenate(arrays, 0)


# ===================================================================== writing

def _encode_rle_levels(levels, width):
    """Definition levels as RLE runs (one run per stretch of equal values)."""
    out = bytearray()
    nbytes = (width + 7) // 8
    i, n = 0, len(levels)
    while i < n:
        j = i
        while j < n and levels[j] == levels[i]:
            j += 1
        run = j - i
        h = run << 1
        while True:
            if h < 0x80:
                out.append(h)
                break
            out.append((h & 0x7F) | 0x80)
            h >>= 7
        out += int(levels[i]).to_bytes(nbytes, 'little')
        i = j
    return bytes(out)


def _bitpack_indices(idx, width):
    """Dictionary indices: bit width byte, then bit-packed groups of 8."""
    out = bytearray([width])
    n = len(idx)
    groups = (n + 7) // 8
    h = (groups << 1) | 1
    while True:
        if h < 0x80:
            out.append(h)
            break
        out.append((h & 0x7F) | 0x80)
        h >>= 7
    padded = list(idx) + [0] * (groups * 8 - n)
    v = 0
    for i, x in enumerate(padded):
        v |= int(x) << (i * width)
    out += v.to_bytes(groups * width, 'little')
    return bytes(out)


def _column_kind(values):
    """('double' | 'int64' | 'bool' | 'text' | 'datetime' | 'date', python values, present flags)."""
    if isinstance(values, _N.NDArray):
        k = str(values.dtype)
        if k == 'bool':
            return 'bool', values.tolist(), None
        if k.startswith(('int', 'uint')):
            return 'int64', values, None
        vals = values.astype('float64')
        return 'double', vals, None
    vals = list(values)
    nonnull = [v for v in vals if v is not None and not (isinstance(v, float) and math.isnan(v))]
    present = None if len(nonnull) == len(vals) else [v is not None and not (isinstance(v, float) and math.isnan(v)) for v in vals]
    if nonnull and all(isinstance(v, bool) for v in nonnull):
        return 'bool', vals, present
    if nonnull and all(isinstance(v, int) and not isinstance(v, bool) for v in nonnull) and present is None:
        return 'int64', vals, None
    if nonnull and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in nonnull):
        return 'double', [float('nan') if v is None else float(v) for v in vals], None
    if nonnull and all(isinstance(v, _dt.datetime) for v in nonnull):
        return 'datetime', vals, present
    if nonnull and all(isinstance(v, _dt.date) for v in nonnull):
        return 'date', vals, present
    return 'text', vals, present


def _compress(data, codec):
    if codec == ZSTD:
        return _zstd().compress(data)
    if codec == GZIP:
        co = zlib.compressobj(6, zlib.DEFLATED, 31)
        return co.compress(data) + co.flush()
    return data


def _page(kind, data, n, codec, enc, def_bytes=b''):
    body = def_bytes + data
    comp = _compress(body, codec)
    w = _TWriter()
    if kind == 'dict':
        w.struct([(1, 'i32', 2), (2, 'i32', len(body)), (3, 'i32', len(comp)), (7, 'struct', [(1, 'i32', n), (2, 'i32', PLAIN)])])
    else:
        w.struct([(1, 'i32', 0), (2, 'i32', len(body)), (3, 'i32', len(comp)),
                  (5, 'struct', [(1, 'i32', n), (2, 'i32', enc), (3, 'i32', RLE), (4, 'i32', RLE)])])
    return bytes(w.out) + comp, len(w.out) + len(body), len(w.out) + len(comp)


def write_parquet_columns(path, columns, compression='zstd', key_value_metadata=None, row_group_size=1_000_000):
    """Writes {name: NDArray | list} as a Parquet file. compression: 'zstd' (falls back to 'gzip' before Python 3.14), 'gzip', None."""
    codec = {'zstd': ZSTD, 'gzip': GZIP, None: UNCOMPRESSED, 'none': UNCOMPRESSED, 'uncompressed': UNCOMPRESSED,
             'snappy': ZSTD}.get(compression.lower() if isinstance(compression, str) else compression, ZSTD)
    if codec == ZSTD and _zstd() is None:
        codec = GZIP
    names = list(columns)
    n = len(columns[names[0]]) if names else 0
    for k in names:
        if len(columns[k]) != n:
            raise ValueError(f'column {k!r} has {len(columns[k])} values, others {n}')
    out = bytearray(MAGIC)
    schema = [[(4, 'bin', 'schema'), (5, 'i32', len(names))]]
    groups = []
    kinds = {k: _column_kind(columns[k]) for k in names}
    for k in names:
        kind, _, present = kinds[k]
        el = [(1, 'i32', {'double': DOUBLE, 'int64': INT64, 'bool': BOOLEAN, 'text': BYTE_ARRAY, 'datetime': INT64, 'date': INT32}[kind]),
              (3, 'i32', 1 if present is not None or kind in ('text', 'datetime', 'date') else 0), (4, 'bin', k)]
        if kind == 'text':
            el += [(6, 'i32', 0), (10, 'struct', [(1, 'struct', [])])]
        elif kind == 'datetime':
            el += [(6, 'i32', 10), (10, 'struct', [(8, 'struct', [(1, 'bool', False), (2, 'struct', [(2, 'struct', [])])])])]
        elif kind == 'date':
            el += [(6, 'i32', 6), (10, 'struct', [(6, 'struct', [])])]
        schema.append(el)
    starts = list(range(0, n, row_group_size)) or [0]
    for s0 in starts:
        e0 = min(n, s0 + row_group_size)
        chunks = []
        for k in names:
            kind, vals, present = kinds[k]
            part = vals[s0:e0]
            pr = present[s0:e0] if present is not None else None
            optional = pr is not None or kind in ('text', 'datetime', 'date')
            if optional and pr is None:
                pr = [v is not None for v in (part.tolist() if hasattr(part, 'tolist') else part)]
            def_bytes = b''
            if optional:
                lv = _encode_rle_levels([1 if p else 0 for p in pr], 1)
                def_bytes = struct.pack('<I', len(lv)) + lv
            col_start = len(out)
            dict_off = None
            encs = [PLAIN, RLE]
            if kind == 'text':
                items = [v if isinstance(v, (bytes, str)) else str(v) for v, ok in zip(part, pr) if ok]
                uniq, idx_of = [], {}
                idx = []
                for v in items:
                    j = idx_of.get(v)
                    if j is None:
                        j = idx_of[v] = len(uniq)
                        uniq.append(v)
                    idx.append(j)
                dict_data = b''.join(struct.pack('<I', len(b)) + b for b in (u.encode('utf-8') if isinstance(u, str) else u for u in uniq))
                page, ulen, clen = _page('dict', dict_data, len(uniq), codec, PLAIN)
                dict_off = len(out)
                out += page
                tot_u, tot_c = ulen, clen
                width = max(1, _width(len(uniq) - 1)) if uniq else 1
                data = _bitpack_indices(idx, width) if idx else bytes([width])
                page, ulen, clen = _page('data', data, e0 - s0, codec, RLE_DICTIONARY, def_bytes)
                data_off = len(out)
                out += page
                tot_u, tot_c = tot_u + ulen, tot_c + clen
                encs = [PLAIN, RLE, RLE_DICTIONARY]
            else:
                if kind == 'double':
                    arr = part if isinstance(part, _N.NDArray) else _N.from_nested(list(part), _DType('float64'))
                    data = bytes(arr.contiguous()._get_buf()) if len(part) else b''
                elif kind == 'int64':
                    arr = part.astype('int64') if isinstance(part, _N.NDArray) else _N.from_nested(list(part), _DType('int64'))
                    data = bytes(arr.contiguous()._get_buf()) if len(part) else b''
                elif kind == 'bool':
                    bits = [bool(v) for v, ok in zip(part, pr or [True] * len(part)) if ok]
                    v = 0
                    for i, b in enumerate(bits):
                        v |= int(b) << i
                    data = v.to_bytes((len(bits) + 7) // 8, 'little')
                elif kind == 'datetime':
                    base = _dt.datetime(1970, 1, 1)
                    data = struct.pack(f'<{sum(pr)}q', *[int((v.replace(tzinfo=None) - base) / _dt.timedelta(microseconds=1)) for v, ok in zip(part, pr) if ok])
                else:   # date
                    base = _dt.date(1970, 1, 1)
                    data = struct.pack(f'<{sum(pr)}i', *[(v - base).days for v, ok in zip(part, pr) if ok])
                page, tot_u, tot_c = _page('data', data, e0 - s0, codec, PLAIN, def_bytes)
                data_off = len(out)
                out += page
            ptype = {'double': DOUBLE, 'int64': INT64, 'bool': BOOLEAN, 'text': BYTE_ARRAY, 'datetime': INT64, 'date': INT32}[kind]
            cmeta = [(1, 'i32', ptype), (2, 'list:i32', encs), (3, 'list:bin', [k]), (4, 'i32', codec), (5, 'i64', e0 - s0),
                     (6, 'i64', tot_u), (7, 'i64', tot_c), (9, 'i64', data_off), (11, 'i64', dict_off)]
            chunks.append([(2, 'i64', col_start), (3, 'struct', cmeta)])
        groups.append([(1, 'list:struct', chunks), (2, 'i64', sum(c[1][2][6][2] for c in chunks)), (3, 'i64', e0 - s0)])
    kv = [[(1, 'bin', k), (2, 'bin', v)] for k, v in (key_value_metadata or {}).items()]
    meta = [(1, 'i32', 1), (2, 'list:struct', schema), (3, 'i64', n), (4, 'list:struct', groups),
            (5, 'list:struct', kv if kv else None), (6, 'bin', 'vectorphile')]
    w = _TWriter()
    w.struct(meta)
    out += w.out + struct.pack('<I', len(w.out)) + MAGIC
    data = bytes(out)
    if hasattr(path, 'write'):
        path.write(data)
    else:
        with open(str(path), 'wb') as fh:
            fh.write(data)


__all__ = ['read_parquet_columns', 'write_parquet_columns', 'read_metadata']
