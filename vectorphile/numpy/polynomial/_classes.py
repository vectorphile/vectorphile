"""Polynomial, Chebyshev, Legendre, Hermite, HermiteE and Laguerre: series with a domain and a window."""
import os

import vectorphile.numpy as np
from . import polyutils as pu

_SUP, _SUB = str.maketrans('0123456789', '⁰¹²³⁴⁵⁶⁷⁸⁹'), str.maketrans('0123456789', '₀₁₂₃₄₅₆₇₈₉')
STYLE = {'unicode': os.name != 'nt'}


class ABCPolyBase:
    """A series with coefficients coef, on a domain that is mapped to the window in which the series itself is evaluated"""
    __hash__ = None
    __array_ufunc__ = None
    __array_priority__ = 1000
    maxpower = 100

    def __init__(self, coef, domain=None, window=None, symbol='x'):
        self.coef = pu.as_series([coef], trim=False)[0]
        for name, v in (('domain', domain), ('window', window)):
            v = pu.as_series([getattr(type(self), name) if v is None else v], trim=False)[0]
            if len(v) != 2: raise ValueError(f'{name.capitalize()} has wrong number of elements.')
            setattr(self, name, v)
        if not isinstance(symbol, str): raise TypeError('Symbol must be a non-empty string')
        if not symbol.isidentifier(): raise ValueError('Symbol string must be a valid Python identifier')
        self._symbol = symbol

    symbol = property(lambda self: self._symbol)

    # -- comparing and combining
    def has_samecoef(self, other): return len(self.coef) == len(other.coef) and bool(np.all(self.coef == other.coef))
    def has_samedomain(self, other): return bool(np.all(self.domain == other.domain))
    def has_samewindow(self, other): return bool(np.all(self.window == other.window))
    def has_sametype(self, other): return isinstance(other, type(self))

    def _get_coefficients(self, other):
        if not isinstance(other, ABCPolyBase): return other
        if not isinstance(other, type(self)): raise TypeError('Polynomial types differ')
        if not self.has_samedomain(other): raise TypeError('Domains differ')
        if not self.has_samewindow(other): raise TypeError('Windows differ')
        if self.symbol != other.symbol: raise ValueError('Polynomial symbols differ')
        return other.coef

    def _new(self, coef, domain=None, window=None): return type(self)(coef, self.domain if domain is None else domain, self.window if window is None else window, self.symbol)

    def _do(self, other, op, swap=False):
        other = self._get_coefficients(other)
        try: return self._new(op(other, self.coef) if swap else op(self.coef, other))
        except (TypeError, ValueError): return NotImplemented

    def __add__(self, o): return self._do(o, self._family.add)
    def __radd__(self, o): return self._do(o, self._family.add, True)
    def __sub__(self, o): return self._do(o, self._family.sub)
    def __rsub__(self, o): return self._do(o, self._family.sub, True)
    def __mul__(self, o): return self._do(o, self._family.mul)
    def __rmul__(self, o): return self._do(o, self._family.mul, True)
    def __neg__(self): return self._new(-self.coef)
    def __pos__(self): return self

    def __truediv__(self, o):
        if not isinstance(o, (int, float, complex)) or isinstance(o, bool): raise TypeError(f"unsupported types for true division: '{type(self)}', '{type(o)}'")
        return self.__floordiv__(o)

    def __divmod__(self, o, swap=False):
        o = self._get_coefficients(o)
        try: q, r = self._family.div(o, self.coef) if swap else self._family.div(self.coef, o)
        except ZeroDivisionError: raise
        except (TypeError, ValueError): return NotImplemented
        return self._new(q), self._new(r)

    def __rdivmod__(self, o): return self.__divmod__(o, True)
    def __floordiv__(self, o): r = self.__divmod__(o); return r if r is NotImplemented else r[0]
    def __mod__(self, o): r = self.__divmod__(o); return r if r is NotImplemented else r[1]
    def __rfloordiv__(self, o): r = self.__divmod__(o, True); return r if r is NotImplemented else r[0]
    def __rmod__(self, o): r = self.__divmod__(o, True); return r if r is NotImplemented else r[1]
    def __rtruediv__(self, o): return NotImplemented
    def __pow__(self, n): return self._new(self._family.pow(self.coef, n, maxpower=self.maxpower))

    def __eq__(self, o):
        return (isinstance(o, type(self)) and self.has_samedomain(o) and self.has_samewindow(o) and self.has_samecoef(o) and self.symbol == o.symbol)

    def __ne__(self, o): return not self == o
    def __iter__(self): return iter(self.coef)
    def __len__(self): return len(self.coef)
    def __call__(self, arg): return self._family.val(pu.mapdomain(arg, self.domain, self.window), self.coef)

    # -- shape of the series
    def copy(self): return self._new(self.coef)
    def degree(self): return len(self) - 1
    def cutdeg(self, deg): return self.truncate(deg + 1)
    def trim(self, tol=0): return self._new(pu.trimcoef(self.coef, tol))

    def truncate(self, size):
        n = int(size)
        if n != size or n < 1: raise ValueError('size must be a positive integer')
        return self._new(self.coef if n >= len(self.coef) else self.coef[:n])

    def convert(self, domain=None, kind=None, window=None):
        kind = type(self) if kind is None else kind
        return self(kind.identity(kind.domain if domain is None else domain, window=kind.window if window is None else window, symbol=self.symbol))

    def mapparms(self): return pu.mapparms(self.domain, self.window)

    def integ(self, m=1, k=[], lbnd=None):
        off, scl = self.mapparms()
        return self._new(self._family.int(self.coef, m, k, 0 if lbnd is None else off + scl * lbnd, 1. / scl))

    def deriv(self, m=1): return self._new(self._family.der(self.coef, m, self.mapparms()[1]))
    def roots(self): return pu.mapdomain(self._family.roots(self.coef), self.window, self.domain)

    def linspace(self, n=100, domain=None):
        d = self.domain if domain is None else np.asarray(domain); x = np.linspace(d[0], d[1], n); return x, self(x)

    # -- making one
    @classmethod
    def fit(cls, x, y, deg, domain=None, rcond=None, full=False, w=None, window=None, symbol='x'):
        window = cls.window if window is None else window
        if domain is None:
            domain = pu.getdomain(x)
            if domain[0] == domain[1]: domain = np.array([domain[0] - 1, domain[1] + 1])
        elif isinstance(domain, list) and not domain: domain = cls.domain
        r = cls._family.fit(pu.mapdomain(np.asarray(x), domain, window), y, deg, rcond=rcond, full=full, w=w)
        return (cls(r[0], domain, window, symbol), r[1]) if full else cls(r, domain, window, symbol)

    @classmethod
    def fromroots(cls, roots, domain=[], window=None, symbol='x'):
        roots = np.asarray(roots); window = cls.window if window is None else window
        domain = pu.getdomain(roots) if domain is None else cls.domain if isinstance(domain, list) and not domain else domain
        off, scl = pu.mapparms(domain, window); return cls(cls._family.fromroots(off + scl * roots) / scl ** roots.size, domain, window, symbol)

    @classmethod
    def identity(cls, domain=None, window=None, symbol='x'):
        domain = cls.domain if domain is None else domain; window = cls.window if window is None else window
        off, scl = pu.mapparms(window, domain); return cls(cls._family.line(off, scl), domain, window, symbol)

    @classmethod
    def basis(cls, deg, domain=None, window=None, symbol='x'):
        n = int(deg)
        if n != deg or n < 0: raise ValueError('deg must be non-negative integer')
        return cls([0] * n + [1], domain, window, symbol)

    @classmethod
    def cast(cls, series, domain=None, window=None):
        return series.convert(cls.domain if domain is None else domain, cls, cls.window if window is None else window)

    def __getstate__(self): return dict(self.__dict__)
    def __setstate__(self, d): self.__dict__.update(d)

    # -- as text
    def __repr__(self):
        c, d, w = (np.array_repr(a)[6:-1] for a in (self.coef, self.domain, self.window))
        return f"{type(self).__name__}({c}, domain={d}, window={w}, symbol='{self.symbol}')"

    def __format__(self, spec):
        if spec == '': return str(self)
        if spec not in ('ascii', 'unicode'): raise ValueError(f"Unsupported format string '{spec}' passed to {type(self)}.__format__. Valid options are 'ascii' and 'unicode'")
        return self._text(spec == 'unicode')

    def __str__(self): return self._text(STYLE['unicode'])

    def _text(self, uni):
        c = self.coef.tolist(); out = pu.format_float(c[0]); width = np.get_printoptions()['linewidth']; width = 1 if width < 1 else width
        arg = self._argument(pu.format_float)
        for k, v in enumerate(c[1:], 1):
            if isinstance(v, complex): term = f'+ {v}'
            else: term = '+ ' + pu.format_float(v, parens=True) if v >= 0 else '- ' + pu.format_float(-v, parens=True)
            term += self._term(k, arg, uni); used = len(out.rpartition('\n')[2]) + 1 + len(term) + (2 if k < len(c) - 1 else 0)
            out += ' ' + (term.replace(' ', '\n', 1) if used >= width else term)
        return out

    def _argument(self, text):
        """The variable as the series sees it: x, or (offset + scale x)"""
        off, scl = self.mapparms(); s = self.symbol
        if off == 0 and scl == 1: return s
        return f'({text(off)} + {s})' if scl == 1 else f'({text(scl)}{s})' if off == 0 else f'({text(off)} + {text(scl)}{s})'

    def _term(self, k, arg, uni):
        b = self.basis_name
        if b is None: return f'·{arg}{str(k).translate(_SUP) if k > 1 else ""}' if uni else f' {arg}**{k}' if k > 1 else f' {arg}'
        return f'·{b}{str(k).translate(_SUB)}({arg})' if uni else f' {b}_{k}({arg})'

    def _repr_latex_(self):
        f = lambda v, p=False: rf'\text{{{pu.format_float(v, parens=p)}}}'
        term = self._argument(f); needs = term != self.symbol; term = term[1:-1] if needs else term; parts = []
        for i, c in enumerate(self.coef.tolist()):
            text = f(c) if i == 0 else f' + ({f(c)})' if isinstance(c, complex) else f' + {f(c, True)}' if c >= 0 else f' - {f(-c, True)}'
            if self.basis_name is None: b = '' if i == 0 else (rf'\left({term}\right)' if needs else term) + (f'^{{{i}}}' if i > 1 else '')
            else: b = f'{{{self.basis_name}}}_{{{i}}}({term})'
            part = rf'{text}\,{b}' if b else text
            parts.append(part if c != 0 else rf'\color{{LightGray}}{{{part}}}')
        return rf'${self.symbol} \mapsto {"".join(parts)}$'


def build(family, g):
    names = {'poly': None, 'cheb': 'T', 'leg': 'P', 'herm': 'H', 'herme': 'He', 'lag': 'L'}
    return type(family.name, (ABCPolyBase,), {'_family': family, 'basis_name': names[family.prefix], 'domain': g[family.prefix + 'domain'], 'window': g[family.prefix + 'domain'],
                                              '__module__': g['__name__'], '__doc__': f'A {family.name} series: coefficients, domain, window and the name of its variable.'})
