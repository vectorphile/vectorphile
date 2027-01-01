"""One number as text: numpy.format_float_positional and format_float_scientific."""
import math

inf = math.inf


def _trimmed(whole, frac, trim, least, unique, keep=False):
    """digits after the point, cut or padded as NumPy's trim says; the point included where it belongs"""
    frac = frac.rstrip('0') if unique and not keep or trim != 'k' else frac
    if trim == 'k' and least and unique: frac = frac.ljust(least, '0')
    if trim == '0' and not frac: frac = '0'
    return whole + ('' if trim == '-' and not frac else '.' + frac)


def _digits_of(x, precision, places, unique):
    """x as a decimal: the shortest one that reads back as x, or the exact value rounded when that has too many digits"""
    from decimal import ROUND_HALF_EVEN, Context, Decimal
    d = Decimal(repr(x)) if unique else Decimal(x)
    if precision is None: return d
    if places: cut = -precision
    else: cut = d.adjusted() - precision + 1
    if d and d.as_tuple().exponent >= cut: return d
    return Decimal(x).quantize(Decimal(1).scaleb(cut), rounding=ROUND_HALF_EVEN, context=Context(prec=1100))


def format_float_positional(x, precision=None, unique=True, fractional=True, trim='k', sign=False, pad_left=None, pad_right=None, min_digits=None):
    """A number written without an exponent, as numpy.format_float_positional does"""
    x = float(x)
    if not unique and precision is None: raise TypeError('in non-unique mode `precision` must be supplied')
    if x != x or x in (inf, -inf): return ('+' if sign and x > 0 else '') + str(x)
    if x != x or x in (inf, -inf): s = 'nan' if x != x else 'inf' if x > 0 else '-inf'
    else:
        if not fractional and precision is not None and precision < 1: raise ValueError('precision must be greater than 0 if fractional=False')
        d = _digits_of(x, precision, fractional, unique); whole, _, frac = format(abs(d), 'f').partition('.')
        if precision is not None and fractional and (not unique or not d and x): frac = frac.ljust(precision, '0')
        least = min_digits if fractional or min_digits is None else max(0, min_digits - len(whole) if whole != '0' else min_digits + len(frac) - len(frac.lstrip('0')) if d else min_digits - 1)
        s = ('-' if math.copysign(1, x) < 0 else '') + _trimmed(whole, frac, trim, least, unique, not d and x)
    if sign and not s.startswith('-') and x == x: s = '+' + s
    left, dot, right = s.partition('.')
    if pad_left is not None: left = left.rjust(pad_left)
    if pad_right is not None: right = right.ljust(pad_right) if dot else ' ' * (pad_right + 1)
    return left + dot + right


def format_float_scientific(x, precision=None, unique=True, trim='k', sign=False, pad_left=None, exp_digits=None, min_digits=None):
    """A number written with an exponent, as numpy.format_float_scientific does"""
    x = float(x)
    if not unique and precision is None: raise TypeError('in non-unique mode `precision` must be supplied')
    if x != x or x in (inf, -inf): return ('+' if sign and x > 0 else '') + str(x)
    if x != x or x in (inf, -inf): s = 'nan' if x != x else 'inf' if x > 0 else '-inf'
    else:
        d = _digits_of(x, None if precision is None else precision + 1, False, unique); ds = ''.join(map(str, d.as_tuple().digits)); ex = d.adjusted() if x else 0
        frac = ds[1:] if x else ''
        if not unique: frac = frac.ljust(precision, '0')[:precision]
        s = ('-' if math.copysign(1, x) < 0 else '') + _trimmed(ds[0], frac, trim, min_digits, unique) + f"e{'+' if ex >= 0 else '-'}{abs(ex):0{exp_digits or 2}d}"
    if sign and not s.startswith('-') and x == x: s = '+' + s
    if pad_left is not None: s = ' ' * max(0, pad_left - len(s.split('.')[0])) + s
    return s
