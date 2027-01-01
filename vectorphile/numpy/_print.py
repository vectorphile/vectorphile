"""Arrays as text, by NumPy's rules: the shortest digits that are read back as the same number, columns lined up, lines of 75 characters, long arrays cut in the middle"""
from __future__ import annotations

import math
import struct

DEFAULTS = {'precision': 8, 'threshold': 1000, 'edgeitems': 3, 'linewidth': 75, 'suppress': False, 'nanstr': 'nan', 'infstr': 'inf', 'sign': '-', 'floatmode': 'maxprec', 'formatter': None}


def _short(v, single):
    """(digits, exponent) of the shortest decimal number that gives v again"""
    if single and v:
        for p in range(9):
            s = f'{v:.{p}e}'
            try:
                if struct.unpack('f', struct.pack('f', float(s)))[0] == v: break
            except OverflowError: continue
    else: s = repr(v) if 'e' in repr(v) else f'{v:.{max(len(repr(v).replace("-", "").replace(".", "").strip("0")) - 1, 0)}e}'
    m, e = s.lstrip('-').split('e'); return m.replace('.', ''), int(e)


def _plain(v, single, precision, unique=True):
    """Without an exponent, and without zeros at the end"""
    neg = '-' if math.copysign(1, v) < 0 else ''
    if not v: return neg + '0.'
    if unique:
        d, e = _short(v, single)
        if len(d) - 1 - e <= precision: whole = d[:e + 1].ljust(e + 1, '0') if e >= 0 else '0'; return neg + whole + '.' + (d[e + 1:] if e >= 0 else '0' * (-e - 1) + d).rstrip('0')
    return neg + f'{abs(v):.{precision}f}'.rstrip('0') if precision else neg + f'{abs(v):.0f}.'


def _power(v, single, precision, unique=True):
    """With an exponent: (sign and first digit, further digits, exponent)"""
    neg = '-' if math.copysign(1, v) < 0 else ''
    if not v: return neg + '0', '', '+00'
    d, e = _short(v, single)
    if not unique or len(d) - 1 > precision: m, x = f'{abs(v):.{precision}e}'.split('e'); d, e = m.replace('.', ''), int(x)
    d = d[0] + d[1:].rstrip('0'); return neg + d[0], d[1:], f'{e:+03d}'


def floats(values, single, o, sign=None):
    """A function that writes one of these numbers so that all of them line up"""
    sign = sign or o['sign']; fin = [v for v in values if math.isfinite(v)]; size = [abs(v) for v in fin if v]; mode, prec = o['floatmode'], o['precision']; unique = mode != 'fixed'; prec = 8 if prec is None else prec
    exp = bool(size) and (max(size) >= 1e8 or not o['suppress'] and (min(size) < 1e-4 or max(size) / min(size) > 1000)); plus = lambda s: '+' + s if s[0] != '-' and sign == '+' else s; room = sign == ' ' and not any(math.copysign(1, v) < 0 for v in values)
    if exp: p = [_power(v, single, prec, unique) for v in fin]; right = prec if mode == 'fixed' else max(len(q[1]) for q in p); left = max(len(plus(q[0])) for q in p); tail = max(len(q[2]) for q in p); wide = left + right + tail + 2
    elif fin: p = [_plain(v, single, prec, unique).split('.') for v in fin]; right = prec if mode == 'fixed' else max(len(q[1]) for q in p); left = max(len(plus(q[0])) for q in p); wide = left + right + 1
    else: left = right = wide = 0
    odd = [len(('-' if v < 0 else '+' if sign == '+' else '') + o['infstr']) if math.isinf(v) else len(o['nanstr']) + (sign == '+') for v in values if not math.isfinite(v)]; wide = max([wide, *odd]) + room; left += room
    def write(v):
        if v != v: return ('+' if sign == '+' else '').__add__(o['nanstr']).rjust(wide)
        if math.isinf(v): return (('-' if v < 0 else '+' if sign == '+' else '') + o['infstr']).rjust(wide)
        if exp: a, b, c = _power(v, single, prec, unique); return (plus(a).rjust(left) + '.' + b.ljust(right, '0') + 'e' + c[0] + c[1:].rjust(tail - 1, '0')).rjust(wide)
        a, b = _plain(v, single, right if mode == 'maxprec_equal' else prec, mode != 'maxprec_equal' and unique).split('.'); return (plus(a).rjust(left) + '.' + b.ljust(right, '0' if mode in ('fixed', 'maxprec_equal') else ' ')).rjust(wide)
    return write


def writer(kind, values, itemsize, o, scalar=False):
    f = o['formatter'] or {}; name = {'b': 'bool', 'i': 'int', 'u': 'int', 'f': 'float', 'c': 'complexfloat'}.get(kind, 'object')
    for k in (name, *({'int': ('int_kind',), 'float': ('float_kind',), 'complexfloat': ('complex_kind',)}.get(name, ())), 'all'):
        if k in f: return f[k]
    if kind == 'b': return lambda v: str(bool(v)) if scalar else 'True'.rjust(5) if v else 'False'
    if kind in 'iu': g = '' if o['sign'] == '-' else o['sign']; w = max([len(f'{v:{g}}') for v in values], default=0); return lambda v: f'{v:{g}}'.rjust(w)
    if kind == 'f': return floats(values, itemsize == 4, o)
    if kind == 'c':
        a, b = floats([v.real for v in values], itemsize == 8, o), floats([v.imag for v in values], itemsize == 8, o, '+')
        def write(v): s = b(v.imag); n = len(s.rstrip()); return a(v.real) + s[:n] + 'j' + s[n:]
        return write
    return repr if kind in 'US' else str


def layout(shape, item, sep, o, prefix='', suffix='', cut=False):
    """Nested brackets around item(position)"""
    step, edge = [1] * len(shape), o['edgeitems']; hang0 = ' ' + ' ' * len(prefix); wide0 = o['linewidth'] - len(suffix)
    for d in range(len(shape) - 2, -1, -1): step[d] = step[d + 1] * shape[d + 1]
    def rec(at, axis, hang, wide):
        if axis == len(shape): return item(at)
        items = shown(shape[axis], edge, cut); s = ''
        if axis == len(shape) - 1:
            room = wide - max(len(sep.rstrip()), 1); line = hang
            for i, x in enumerate(items):
                w = '...' if x is None else item(at + x)
                if len(line) + len(w) > room and len(line) > len(hang): s += line.rstrip() + '\n'; line = hang
                line += w + (sep if i < len(items) - 1 else '')
            s += line
        else: s = (sep.rstrip() + '\n' * (len(shape) - axis - 1)).join(hang + ('...' if x is None else rec(at + x * step[axis], axis + 1, hang + ' ', wide - 1)) for x in items)
        return '[' + s[len(hang):] + ']'
    return rec(0, 0, hang0, wide0)


def shown(n, edge, cut): return [*range(edge), None, *range(n - edge, n)] if cut and 2 * edge < n else list(range(n))


def text(a, sep=' ', prefix='', suffix='', **k):
    o = {**DEFAULTS, **{n: v for n, v in k.items() if v is not None}}; size = 1; shape = tuple(a.shape)
    for s in shape: size *= s
    if not size: return '[]'
    cut = size > o['threshold']; where = [0]
    for s in shape: where = [w * s + i for w in where for i in shown(s, o['edgeitems'], cut) if i is not None]
    flat = a.reshape(-1); v = dict(zip(where, [flat[w] for w in where] if cut else flat.tolist())); v = {i: x.item() if hasattr(x, 'item') else x for i, x in v.items()}; f = writer(a.dtype.kind, list(v.values()), getattr(a.dtype, 'itemsize', 8), o, not shape)
    return layout(shape, lambda at: f(v[at]), sep, o, prefix, suffix, cut) if shape else f(v[0]).strip()
