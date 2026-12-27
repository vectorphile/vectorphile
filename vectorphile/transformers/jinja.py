"""A small Jinja2 interpreter for chat templates, set up as transformers renders them (trim_blocks, lstrip_blocks, loop controls).

Covers what chat templates use: output and statements with whitespace control, if/elif/else, for with loop variables,
else and an inline filter, set (also block set and namespace attributes), macros with call, break/continue, raw,
generation blocks, the usual filters and tests, Python string/dict/list methods, raise_exception, namespace, range and
strftime_now. Undefined names are empty and falsy, and their attributes are undefined too.
"""
import json
import math
import re


class TemplateError(Exception):
    pass


class Undefined:
    def __init__(self, name=''):
        self._name = name

    def __bool__(self):
        return False

    def __str__(self):
        return ''

    def __iter__(self):
        return iter(())

    def __len__(self):
        return 0

    def __getattr__(self, k):
        if k.startswith('__'):
            raise AttributeError(k)
        return Undefined(f'{self._name}.{k}')

    def __getitem__(self, k):
        return Undefined(f'{self._name}[{k!r}]')

    def __eq__(self, o):
        return isinstance(o, Undefined)

    def __hash__(self):
        return 0

    def __call__(self, *a, **k):
        raise TemplateError(f'{self._name} is undefined and cannot be called')

    def __add__(self, o):
        return o

    __radd__ = __add__

    def __repr__(self):
        return 'Undefined'


class Namespace:
    def __init__(self, **kw):
        self.__dict__.update(kw)

    def __getitem__(self, k):
        return self.__dict__[k]

    def __contains__(self, k):
        return k in self.__dict__


class _Loop:
    def __init__(self, items, depth=1):
        self._items, self.length, self.index0, self.depth = items, len(items), 0, depth

    index = property(lambda s: s.index0 + 1)
    revindex = property(lambda s: s.length - s.index0)
    revindex0 = property(lambda s: s.length - s.index0 - 1)
    first = property(lambda s: s.index0 == 0)
    last = property(lambda s: s.index0 == s.length - 1)
    previtem = property(lambda s: s._items[s.index0 - 1] if s.index0 > 0 else Undefined('previtem'))
    nextitem = property(lambda s: s._items[s.index0 + 1] if s.index0 + 1 < s.length else Undefined('nextitem'))

    def cycle(self, *args):
        return args[self.index0 % len(args)]


class _Break(Exception):
    pass


class _Continue(Exception):
    pass


# ---------------------------------------------------------------- lexer
_TOKEN = re.compile(r'''
    (?P<ws>\s+)
  | (?P<str>'(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*")
  | (?P<num>\d+\.\d*(?:[eE][-+]?\d+)?|\d+(?:[eE][-+]?\d+)?)
  | (?P<name>[A-Za-z_][A-Za-z0-9_]*)
  | (?P<op>\*\*|//|==|!=|<=|>=|-%\}|-\}\}|\+%\}|%\}|\}\}|[-+*/%~<>=()\[\]{}.,:|?!])
''', re.X)
_ESC = {'n': '\n', 't': '\t', 'r': '\r', '\\': '\\', "'": "'", '"': '"', '0': '\0', 'b': '\b', 'f': '\f'}


def _unescape(s):
    out, i = [], 0
    while i < len(s):
        c = s[i]
        if c == '\\' and i + 1 < len(s):
            n = s[i + 1]
            if n == 'u' and i + 5 < len(s):
                out.append(chr(int(s[i + 2:i + 6], 16)))
                i += 6
                continue
            if n == 'x' and i + 3 < len(s):
                out.append(chr(int(s[i + 2:i + 4], 16)))
                i += 4
                continue
            out.append(_ESC.get(n, '\\' + n))
            i += 2
        else:
            out.append(c)
            i += 1
    return ''.join(out)


def _lex_tag(src, i, closer):
    """Tokens of a tag body starting at i up to its closer ('}}' or '%}'); returns (tokens, index after closer, strip-after)."""
    toks = []
    while True:
        m = _TOKEN.match(src, i)
        if not m:
            raise TemplateError(f'unexpected character {src[i:i + 10]!r} in template')
        i = m.end()
        kind = m.lastgroup
        v = m.group(kind)
        if kind == 'ws':
            continue
        if kind == 'op' and v in ('}}', '-}}', '%}', '-%}', '+%}'):
            if v.lstrip('-+') != closer:
                if v == '}}' or v == '-}}':   # a dict literal closing inside a statement
                    toks.append(('op', '}'))
                    toks.append(('op', '}'))
                    continue
                raise TemplateError(f'expected {closer}, found {v}')
            return toks, i, v[0] if v[0] in '-+' else ''
        if kind == 'str':
            toks.append(('str', _unescape(v[1:-1])))
        elif kind == 'num':
            toks.append(('num', float(v) if ('.' in v or 'e' in v.lower()) else int(v)))
        else:
            toks.append((kind, v))


def _tokenize(src):
    """A flat list of ('text', s) / ('out', tokens) / ('stmt', tokens) with Jinja's whitespace control applied."""
    parts, i, n = [], 0, len(src)
    strip_next = False
    trim_nl = False
    while i < n:
        j = src.find('{', i)
        while j != -1 and j + 1 < n and src[j + 1] not in '{%#':
            j = src.find('{', j + 1)
        if j == -1 or j + 1 >= n:
            text = src[i:]
            i = n
            tag = None
        else:
            text = src[i:j]
            tag = src[j:j + 2]
        if trim_nl:
            if text.startswith('\r\n'):
                text = text[2:]
            elif text.startswith('\n'):
                text = text[1:]
        if strip_next:
            text = text.lstrip()
        strip_next = trim_nl = False
        if tag is None:
            parts.append(('text', text))
            break
        k = j + 2
        mod = src[k] if k < n and src[k] in '-+' else ''
        if mod:
            k += 1
        if mod == '-':
            text = text.rstrip()
        elif tag in ('{%', '{#') and mod != '+':   # lstrip_blocks: spaces and tabs from the line start to the tag
            p = src.rfind('\n', 0, j)
            seg = src[p + 1:j]
            if seg and seg.strip(' \t') == '' and text.endswith(seg):
                text = text[:len(text) - len(seg)]
        parts.append(('text', text))
        if tag == '{#':
            e = src.find('#}', k)
            if e == -1:
                raise TemplateError('unclosed comment')
            strip_next = src[e - 1] == '-'
            trim_nl = not strip_next
            i = e + 2
            continue
        closer = '}}' if tag == '{{' else '%}'
        toks, i, after = _lex_tag(src, k, closer)
        if tag == '{%' and toks and toks[0] == ('name', 'raw'):
            m = re.compile(r'\{%-?\s*endraw\s*-?%\}').search(src, i)
            if not m:
                raise TemplateError('unclosed raw block')
            body = src[i:m.end()]
            raw = src[i:m.start()]
            if after == '-':
                raw = raw.lstrip()
            elif raw.startswith('\n'):
                raw = raw[1:]
            if body[m.start() - i + 2] == '-':
                raw = raw.rstrip()
            parts.append(('text', raw))
            end_tag = m.group(0)
            strip_next = end_tag.endswith('-%}')
            trim_nl = not strip_next
            i = m.end()
            continue
        parts.append(('out' if tag == '{{' else 'stmt', toks))
        strip_next = after == '-'
        trim_nl = tag == '{%' and after == ''
    return parts


# ---------------------------------------------------------------- parser
class _P:
    def __init__(self, toks):
        self.t, self.i = toks, 0

    def peek(self, k=0):
        return self.t[self.i + k] if self.i + k < len(self.t) else (None, None)

    def next(self):
        tok = self.peek()
        self.i += 1
        return tok

    def at(self, kind, val=None):
        k, v = self.peek()
        return k == kind and (val is None or v == val)

    def accept(self, kind, val=None):
        if self.at(kind, val):
            return self.next()
        return None

    def expect(self, kind, val=None):
        tok = self.accept(kind, val)
        if tok is None:
            raise TemplateError(f'expected {val or kind}, found {self.peek()[1]!r}')
        return tok

    def done(self):
        return self.i >= len(self.t)

    # expressions, lowest precedence first
    def expr(self, with_cond=True):
        e = self.or_()
        if with_cond and self.at('name', 'if'):
            self.next()
            c = self.or_()
            o = None
            if self.accept('name', 'else'):
                o = self.expr()
            return ('cond', c, e, o)
        return e

    def or_(self):
        e = self.and_()
        while self.accept('name', 'or'):
            e = ('or', e, self.and_())
        return e

    def and_(self):
        e = self.not_()
        while self.accept('name', 'and'):
            e = ('and', e, self.not_())
        return e

    def not_(self):
        if self.accept('name', 'not'):
            return ('not', self.not_())
        return self.cmp()

    def cmp(self):
        e = self.concat()
        while True:
            k, v = self.peek()
            if k == 'op' and v in ('==', '!=', '<', '>', '<=', '>='):
                self.next()
                e = ('bin', v, e, self.concat())
            elif k == 'name' and v == 'in':
                self.next()
                e = ('in', e, self.concat())
            elif k == 'name' and v == 'not' and self.peek(1) == ('name', 'in'):
                self.next()
                self.next()
                e = ('not', ('in', e, self.concat()))
            else:
                return e

    def concat(self):
        e = self.add()
        while self.accept('op', '~'):
            e = ('cat', e, self.add())
        return e

    def add(self):
        e = self.mul()
        while True:
            k, v = self.peek()
            if k == 'op' and v in '+-' and len(v) == 1:
                self.next()
                e = ('bin', v, e, self.mul())
            else:
                return e

    def mul(self):
        e = self.unary()
        while True:
            k, v = self.peek()
            if k == 'op' and v in ('*', '/', '//', '%'):
                self.next()
                e = ('bin', v, e, self.unary())
            else:
                return e

    def unary(self):
        if self.accept('op', '-'):
            return ('neg', self.unary())
        if self.accept('op', '+'):
            return self.unary()
        return self.power()

    def power(self):
        e = self.filtered()
        if self.accept('op', '**'):
            return ('bin', '**', e, self.unary())
        return e

    def filtered(self):
        e = self.postfix(self.primary())
        while True:
            if self.accept('op', '|'):
                name = self.expect('name')[1]
                args, kw = self.call_args() if self.at('op', '(') else ([], {})
                e = ('filter', name, e, args, kw)
            elif self.at('name', 'is'):
                self.next()
                neg = bool(self.accept('name', 'not'))
                name = self.expect('name')[1]
                args = []
                if self.at('op', '('):
                    args, _ = self.call_args()
                elif not self.done() and self.peek()[0] in ('str', 'num') or (self.peek()[0] == 'name' and self.peek()[1] not in
                                                                              ('and', 'or', 'else', 'if', 'not', 'in', 'is', 'recursive')):
                    args = [self.postfix(self.primary())]
                e = ('test', name, e, args, neg)
            else:
                return e

    def call_args(self):
        self.expect('op', '(')
        args, kw = [], {}
        while not self.accept('op', ')'):
            if self.at('name') and self.peek(1) == ('op', '='):
                k = self.next()[1]
                self.next()
                kw[k] = self.expr()
            else:
                args.append(self.expr())
            if not self.accept('op', ','):
                self.expect('op', ')')
                break
        return args, kw

    def postfix(self, e):
        while True:
            if self.accept('op', '.'):
                k, v = self.next()
                e = ('attr', e, v if k == 'name' else v)
            elif self.at('op', '['):
                self.next()
                parts = [None, None, None]
                j = 0
                is_slice = False
                while not self.at('op', ']'):
                    if self.accept('op', ':'):
                        is_slice = True
                        j += 1
                        continue
                    parts[j] = self.expr()
                self.expect('op', ']')
                e = ('slice', e, *parts) if is_slice else ('item', e, parts[0])
            elif self.at('op', '('):
                args, kw = self.call_args()
                e = ('call', e, args, kw)
            else:
                return e

    def primary(self):
        k, v = self.next()
        if k == 'str':
            while self.at('str'):   # adjacent string literals join
                v += self.next()[1]
            return ('lit', v)
        if k == 'num':
            return ('lit', v)
        if k == 'name':
            if v in ('true', 'True'):
                return ('lit', True)
            if v in ('false', 'False'):
                return ('lit', False)
            if v in ('none', 'None'):
                return ('lit', None)
            return ('name', v)
        if k == 'op' and v == '(':
            if self.accept('op', ')'):
                return ('tuple', [])
            e = self.expr()
            if self.at('op', ','):
                items = [e]
                while self.accept('op', ','):
                    if self.at('op', ')'):
                        break
                    items.append(self.expr())
                self.expect('op', ')')
                return ('tuple', items)
            self.expect('op', ')')
            return e
        if k == 'op' and v == '[':
            items = []
            while not self.accept('op', ']'):
                items.append(self.expr())
                if not self.accept('op', ','):
                    self.expect('op', ']')
                    break
            return ('list', items)
        if k == 'op' and v == '{':
            items = []
            while not self.accept('op', '}'):
                key = self.expr()
                self.expect('op', ':')
                items.append((key, self.expr()))
                if not self.accept('op', ','):
                    self.expect('op', '}')
                    break
            return ('dict', items)
        raise TemplateError(f'unexpected {v!r} in expression')

    def target(self):
        names = [self.expect('name')[1]]
        while self.accept('op', ','):
            names.append(self.expect('name')[1])
        return names


def _parse(parts):
    pos = [0]

    def block(ends):
        body = []
        while pos[0] < len(parts):
            kind, val = parts[pos[0]]
            if kind == 'text':
                if val:
                    body.append(('text', val))
                pos[0] += 1
            elif kind == 'out':
                p = _P(val)
                body.append(('out', p.expr()))
                pos[0] += 1
            else:
                p = _P(val)
                kw = p.peek()[1]
                if kw in ends:
                    return body, kw, p
                pos[0] += 1
                p.next()
                if kw == 'if':
                    branches = []
                    cond = p.expr()
                    while True:
                        b, end, q = block(('elif', 'else', 'endif'))
                        branches.append((cond, b))
                        pos[0] += 1
                        if end == 'elif':
                            q.next()
                            cond = q.expr()
                        elif end == 'else':
                            b, _, _ = block(('endif',))
                            pos[0] += 1
                            branches.append((None, b))
                            break
                        else:
                            break
                    body.append(('if', branches))
                elif kw == 'for':
                    tgt = p.target()
                    p.expect('name', 'in')
                    it = p.expr(with_cond=False)
                    cond = p.expr() if p.accept('name', 'if') else None
                    p.accept('name', 'recursive')
                    b, end, _ = block(('else', 'endfor'))
                    pos[0] += 1
                    other = []
                    if end == 'else':
                        other, _, _ = block(('endfor',))
                        pos[0] += 1
                    body.append(('for', tgt, it, cond, b, other))
                elif kw == 'set':
                    if p.at('name') and p.peek(1) == ('op', '.'):
                        obj = p.next()[1]
                        p.next()
                        attr = p.expect('name')[1]
                        p.expect('op', '=')
                        body.append(('setattr', obj, attr, p.expr()))
                    else:
                        tgt = p.target()
                        if p.accept('op', '='):
                            body.append(('set', tgt, p.expr()))
                        else:
                            b, _, _ = block(('endset',))
                            pos[0] += 1
                            body.append(('setblock', tgt[0], b))
                elif kw == 'macro':
                    name = p.expect('name')[1]
                    p.expect('op', '(')
                    params = []
                    while not p.accept('op', ')'):
                        pn = p.expect('name')[1]
                        dflt = p.expr() if p.accept('op', '=') else None
                        params.append((pn, dflt))
                        if not p.accept('op', ','):
                            p.expect('op', ')')
                            break
                    b, _, _ = block(('endmacro',))
                    pos[0] += 1
                    body.append(('macro', name, params, b))
                elif kw == 'call':
                    call = p.expr()
                    b, _, _ = block(('endcall',))
                    pos[0] += 1
                    body.append(('callblock', call, b))
                elif kw == 'filter':
                    name = p.expect('name')[1]
                    args, kwa = p.call_args() if p.at('op', '(') else ([], {})
                    b, _, _ = block(('endfilter',))
                    pos[0] += 1
                    body.append(('filterblock', name, args, kwa, b))
                elif kw in ('generation',):
                    b, _, _ = block(('endgeneration',))
                    pos[0] += 1
                    body.extend(b)
                elif kw == 'break':
                    body.append(('break',))
                elif kw == 'continue':
                    body.append(('continue',))
                elif kw == 'do':
                    body.append(('do', p.expr()))
                else:
                    raise TemplateError(f'unknown tag {kw!r}')
        if ends:
            raise TemplateError(f'missing {" or ".join(ends)}')
        return body, None, None

    b, _, _ = block(())
    return b


# ---------------------------------------------------------------- runtime
def _s(v):
    if isinstance(v, Undefined):
        return ''
    if isinstance(v, bool):
        return 'True' if v else 'False'
    if v is None:
        return 'None'
    if isinstance(v, float) and v.is_integer() and abs(v) < 1e16:
        return repr(v)
    return str(v)


def _getattr(o, k):
    if isinstance(o, Undefined):
        return Undefined(k)
    if isinstance(o, dict):
        if k in o:
            return o[k]
        if hasattr(o, k):
            return getattr(o, k)
        return Undefined(k)
    try:
        return getattr(o, k)
    except AttributeError:
        try:
            return o[k]
        except Exception:
            return Undefined(k)


def _getitem(o, k):
    if isinstance(o, Undefined):
        return Undefined(str(k))
    try:
        return o[k]
    except (KeyError, IndexError, TypeError):
        if isinstance(k, str):
            try:
                return getattr(o, k)
            except AttributeError:
                pass
        return Undefined(str(k))


def _tojson(v, indent=None, separators=None, sort_keys=False, ensure_ascii=False):
    def conv(x):
        if isinstance(x, Undefined):
            return None
        if isinstance(x, Namespace):
            return dict(x.__dict__)
        return x
    def walk(x):
        x = conv(x)
        if isinstance(x, dict):
            return {k: walk(val) for k, val in x.items()}
        if isinstance(x, (list, tuple)):
            return [walk(val) for val in x]
        return x
    return json.dumps(walk(v), ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)


def _attr_path(o, path):
    for part in str(path).split('.'):
        o = _getitem(o, int(part)) if part.isdigit() else _getattr(o, part)
    return o


def _default(v, d='', boolean=False):
    return d if isinstance(v, Undefined) or (boolean and not v) else v


def _join(v, sep='', attribute=None):
    if attribute is not None:
        v = [_attr_path(x, attribute) for x in v]
    return sep.join(_s(x) for x in v)


def _map(env, v, *args, **kw):
    if 'attribute' in kw:
        dflt = kw.get('default')
        return [(_attr_path(x, kw['attribute']) if not isinstance(_attr_path(x, kw['attribute']), Undefined) or dflt is None else dflt) for x in v]
    name, rest = args[0], args[1:]
    return [env.filters[name](x, *rest) for x in v]


def _select(env, v, args, neg, attr=None):
    out = []
    for x in v:
        val = _attr_path(x, attr) if attr else x
        ok = env.tests[args[0]](val, *args[1:]) if args else bool(val)
        if ok != neg:
            out.append(x)
    return out


def _indent(s, width=4, first=False, blank=False):
    pad = ' ' * width if isinstance(width, int) else str(width)
    lines = str(s).split('\n')
    out = []
    for i, ln in enumerate(lines):
        if (i == 0 and not first) or (not ln.strip() and not blank):
            out.append(ln)
        else:
            out.append(pad + ln)
    return '\n'.join(out)


def _strftime_now(fmt):
    import datetime
    return datetime.datetime.now().strftime(fmt)


def _raise(msg):
    raise TemplateError(msg)


class Environment:
    def __init__(self):
        self.filters = {
            'trim': lambda s, chars=None: _s(s).strip(chars), 'length': len, 'count': len, 'upper': lambda s: _s(s).upper(),
            'lower': lambda s: _s(s).lower(), 'title': lambda s: _s(s).title(), 'capitalize': lambda s: _s(s).capitalize(),
            'tojson': _tojson, 'default': _default, 'd': _default, 'first': lambda v: next(iter(v), Undefined('first')),
            'last': lambda v: list(v)[-1] if len(list(v)) else Undefined('last'), 'join': _join, 'string': _s,
            'int': lambda v, d=0: int(float(v)) if _num(v) else d, 'float': lambda v, d=0.0: float(v) if _num(v) else d,
            'list': lambda v: list(v), 'reverse': lambda v: v[::-1] if isinstance(v, (str, list, tuple)) else list(v)[::-1],
            'replace': lambda s, a, b, n=-1: _s(s).replace(a, b, n), 'items': lambda d: list(d.items()), 'abs': abs,
            'round': lambda v, p=0, method='common': round(v, p) if method == 'common' else (math.floor if method == 'floor' else math.ceil)(v),
            'safe': lambda s: s, 'e': lambda s: s, 'escape': lambda s: s, 'indent': _indent, 'wordcount': lambda s: len(_s(s).split()),
            'unique': lambda v: list(dict.fromkeys(v)), 'sort': lambda v, reverse=False, attribute=None: sorted(
                v, key=(lambda x: _attr_path(x, attribute)) if attribute else None, reverse=reverse),
            'dictsort': lambda d, case_sensitive=False, by='key', reverse=False: sorted(d.items(), key=lambda kv: kv[0 if by == 'key' else 1],
                                                                                         reverse=reverse),
            'min': lambda v: min(v), 'max': lambda v: max(v), 'sum': lambda v, attribute=None, start=0: sum(
                (_attr_path(x, attribute) for x in v) if attribute else v, start),
            'center': lambda s, w=80: _s(s).center(w), 'striptags': lambda s: re.sub(r'<[^>]*>', '', _s(s)),
            'batch': lambda v, n, fill=None: [list(v)[i:i + n] for i in range(0, len(list(v)), n)],
            'pprint': lambda v: repr(v), 'urlencode': lambda s: s,
        }
        self.filters['map'] = lambda v, *a, **k: _map(self, v, *a, **k)
        self.filters['select'] = lambda v, *a: _select(self, v, a, False)
        self.filters['reject'] = lambda v, *a: _select(self, v, a, True)
        self.filters['selectattr'] = lambda v, attr, *a: _select(self, v, a, False, attr)
        self.filters['rejectattr'] = lambda v, attr, *a: _select(self, v, a, True, attr)
        self.tests = {
            'defined': lambda v: not isinstance(v, Undefined), 'undefined': lambda v: isinstance(v, Undefined),
            'none': lambda v: v is None, 'string': lambda v: isinstance(v, str), 'number': lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
            'integer': lambda v: isinstance(v, int) and not isinstance(v, bool), 'float': lambda v: isinstance(v, float),
            'mapping': lambda v: isinstance(v, (dict, Namespace)), 'iterable': lambda v: isinstance(v, (list, tuple, dict, str, set)),
            'sequence': lambda v: isinstance(v, (list, tuple, str)), 'boolean': lambda v: isinstance(v, bool),
            'true': lambda v: v is True, 'false': lambda v: v is False, 'even': lambda v: v % 2 == 0, 'odd': lambda v: v % 2 == 1,
            'divisibleby': lambda v, n: v % n == 0, 'in': lambda v, c: v in c, 'eq': lambda a, b: a == b, 'equalto': lambda a, b: a == b,
            'ne': lambda a, b: a != b, 'lt': lambda a, b: a < b, 'gt': lambda a, b: a > b, 'le': lambda a, b: a <= b, 'ge': lambda a, b: a >= b,
            'callable': callable, 'lower': lambda v: isinstance(v, str) and v.islower(), 'upper': lambda v: isinstance(v, str) and v.isupper(),
            'sameas': lambda a, b: a is b,
        }
        self.globals = {'range': range, 'namespace': Namespace, 'raise_exception': _raise, 'strftime_now': _strftime_now, 'dict': dict,
                        'len': len, 'list': list}

    def from_string(self, src):
        return Template(self, _parse(_tokenize(src)))


def _num(v):
    try:
        float(v)
        return True
    except (TypeError, ValueError):
        return False


class _Macro:
    def __init__(self, tmpl, name, params, body, scope):
        self.tmpl, self.name, self.params, self.body, self.scope = tmpl, name, params, body, scope

    def __call__(self, *args, caller=None, **kw):
        local = dict(self.scope)
        for i, (pn, dflt) in enumerate(self.params):
            if i < len(args):
                local[pn] = args[i]
            elif pn in kw:
                local[pn] = kw[pn]
            else:
                local[pn] = self.tmpl.ev(dflt, local) if dflt is not None else Undefined(pn)
        local['varargs'] = list(args[len(self.params):])
        local['kwargs'] = {k: v for k, v in kw.items() if k not in dict(self.params)}
        if caller is not None:
            local['caller'] = caller
        out = []
        self.tmpl.run(self.body, local, out)
        return ''.join(out)


class Template:
    def __init__(self, env, body):
        self.env, self.body = env, body

    def render(self, **ctx):
        scope = dict(self.env.globals)
        scope.update(ctx)
        out = []
        self.run(self.body, scope, out)
        return ''.join(out)

    def run(self, body, scope, out):
        for node in body:
            op = node[0]
            if op == 'text':
                out.append(node[1])
            elif op == 'out':
                out.append(_s(self.ev(node[1], scope)))
            elif op == 'if':
                for cond, b in node[1]:
                    if cond is None or self.ev(cond, scope):
                        self.run(b, scope, out)
                        break
            elif op == 'for':
                _, tgt, it, cond, b, other = node
                items = self.ev(it, scope)
                if isinstance(items, dict):
                    items = list(items.keys())
                items = list(items) if not isinstance(items, Undefined) else []
                if cond is not None:
                    keep = []
                    for x in items:
                        inner = dict(scope)
                        self._bind(inner, tgt, x)
                        if self.ev(cond, inner):
                            keep.append(x)
                    items = keep
                if not items:
                    self.run(other, scope, out)
                    continue
                loop = _Loop(items)
                inner = dict(scope)   # a for loop has its own scope; outer names set inside do not leak (use namespace)
                inner['loop'] = loop
                for idx, x in enumerate(items):
                    loop.index0 = idx
                    self._bind(inner, tgt, x)
                    try:
                        self.run(b, inner, out)
                    except _Continue:
                        continue
                    except _Break:
                        break
            elif op == 'set':
                self._bind(scope, node[1], self.ev(node[2], scope))
            elif op == 'setattr':
                obj = scope.get(node[1])
                if isinstance(obj, Namespace):
                    setattr(obj, node[2], self.ev(node[3], scope))
                else:
                    raise TemplateError(f'cannot assign attribute on {node[1]}')
            elif op == 'setblock':
                buf = []
                self.run(node[2], scope, buf)
                scope[node[1]] = ''.join(buf)
            elif op == 'macro':
                scope[node[1]] = _Macro(self, node[1], node[2], node[3], scope)
            elif op == 'callblock':
                body_nodes = node[2]

                def caller(*a, _b=body_nodes, _s=scope):
                    buf = []
                    self.run(_b, dict(_s), buf)
                    return ''.join(buf)
                call = node[1]
                fn = self.ev(call[1], scope)
                args = [self.ev(a, scope) for a in call[2]]
                kw = {k: self.ev(v, scope) for k, v in call[3].items()}
                out.append(_s(fn(*args, caller=caller, **kw)))
            elif op == 'filterblock':
                buf = []
                self.run(node[4], scope, buf)
                out.append(_s(self.env.filters[node[1]](''.join(buf), *[self.ev(a, scope) for a in node[2]],
                                                         **{k: self.ev(v, scope) for k, v in node[3].items()})))
            elif op == 'break':
                raise _Break()
            elif op == 'continue':
                raise _Continue()
            elif op == 'do':
                self.ev(node[1], scope)

    def _bind(self, scope, tgt, val):
        if len(tgt) == 1:
            scope[tgt[0]] = val
        else:
            vals = list(val)
            if len(vals) != len(tgt):
                raise TemplateError(f'cannot unpack {len(vals)} values into {len(tgt)} names')
            for n, v in zip(tgt, vals):
                scope[n] = v

    def ev(self, e, s):
        op = e[0]
        if op == 'lit':
            return e[1]
        if op == 'name':
            return s[e[1]] if e[1] in s else Undefined(e[1])
        if op == 'attr':
            return _getattr(self.ev(e[1], s), e[2])
        if op == 'item':
            return _getitem(self.ev(e[1], s), self.ev(e[2], s))
        if op == 'slice':
            o = self.ev(e[1], s)
            a, b, c = (None if x is None else self.ev(x, s) for x in e[2:5])
            return o[a:b:c] if not isinstance(o, Undefined) else o
        if op == 'call':
            fn = self.ev(e[1], s)
            args = [self.ev(a, s) for a in e[2]]
            kw = {k: self.ev(v, s) for k, v in e[3].items()}
            if isinstance(fn, Undefined):
                raise TemplateError(f'{fn._name} is undefined and cannot be called')
            return fn(*args, **kw)
        if op == 'filter':
            name = e[1]
            if name not in self.env.filters:
                raise TemplateError(f'no filter named {name!r}')
            v = self.ev(e[2], s)
            return self.env.filters[name](v, *[self.ev(a, s) for a in e[3]], **{k: self.ev(x, s) for k, x in e[4].items()})
        if op == 'test':
            name = e[1]
            v = self.ev(e[2], s)
            if name not in self.env.tests:
                raise TemplateError(f'no test named {name!r}')
            r = bool(self.env.tests[name](v, *[self.ev(a, s) for a in e[3]]))
            return r != e[4]
        if op == 'cond':
            if self.ev(e[1], s):
                return self.ev(e[2], s)
            return self.ev(e[3], s) if e[3] is not None else Undefined('')
        if op == 'or':
            a = self.ev(e[1], s)
            return a if a else self.ev(e[2], s)
        if op == 'and':
            a = self.ev(e[1], s)
            return self.ev(e[2], s) if a else a
        if op == 'not':
            return not self.ev(e[1], s)
        if op == 'in':
            a, b = self.ev(e[1], s), self.ev(e[2], s)
            if isinstance(b, Undefined):
                return False
            if isinstance(b, Namespace):
                return a in b.__dict__
            return a in b
        if op == 'cat':
            return _s(self.ev(e[1], s)) + _s(self.ev(e[2], s))
        if op == 'neg':
            return -self.ev(e[1], s)
        if op == 'bin':
            o, a, b = e[1], self.ev(e[2], s), self.ev(e[3], s)
            if o == '+':
                if isinstance(a, Undefined):
                    return b
                if isinstance(b, Undefined):
                    return a
                return a + b
            if o == '-':
                return a - b
            if o == '*':
                return a * b
            if o == '/':
                return a / b
            if o == '//':
                return a // b
            if o == '%':
                return a % b
            if o == '**':
                return a ** b
            if o == '==':
                return a == b
            if o == '!=':
                return a != b
            if o == '<':
                return a < b
            if o == '>':
                return a > b
            if o == '<=':
                return a <= b
            if o == '>=':
                return a >= b
        if op == 'list':
            return [self.ev(x, s) for x in e[1]]
        if op == 'tuple':
            return tuple(self.ev(x, s) for x in e[1])
        if op == 'dict':
            return {self.ev(k, s): self.ev(v, s) for k, v in e[1]}
        raise TemplateError(f'cannot evaluate {op}')


_ENV = Environment()
_CACHE = {}


def render_chat(template, **ctx):
    t = _CACHE.get(template)
    if t is None:
        t = _CACHE[template] = _ENV.from_string(template)
    return t.render(**ctx)
