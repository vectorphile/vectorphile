"""DataFrame.query / eval: pandas' expression language, evaluated from the syntax tree (nothing is passed to Python's eval)."""
import ast
import io
import operator as op
import tokenize

from ._core import Series

_BIN = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv, ast.FloorDiv: op.floordiv, ast.Mod: op.mod, ast.Pow: op.pow}
_CMP = {ast.Eq: op.eq, ast.NotEq: op.ne, ast.Lt: op.lt, ast.LtE: op.le, ast.Gt: op.gt, ast.GtE: op.ge}
_BLOCKED = {'apply', 'map', 'pipe', 'agg', 'aggregate', 'transform'}


def _prepare(expr):
    """The expression as Python source (& and | bind like and/or, `odd names` and @variables become plain names), with their meanings."""
    quoted, out, i = {}, [], 0
    while i < len(expr):                                             # `column name` outside string literals
        ch = expr[i]
        if ch in '"\'':
            j = i + 1
            while j < len(expr) and expr[j] != ch:
                j += 2 if expr[j] == '\\' else 1
            out.append(expr[i:j + 1])
            i = j + 1
        elif ch == '`':
            j = expr.find('`', i + 1)
            if j < 0:
                raise SyntaxError('unmatched ` in the expression')
            name = f'_quoted_{len(quoted)}_'
            quoted[name] = expr[i + 1:j]
            out.append(name)
            i = j + 1
        else:
            out.append('_local_' if ch == '@' else ch)
            i += 1
    toks = tokenize.generate_tokens(io.StringIO(''.join(out).replace('\n', ' ').strip()).readline)
    swap = {'&': ' and ', '|': ' or '}
    return tokenize.untokenize((t.type, swap.get(t.string, t.string) if t.type == tokenize.OP else t.string) for t in toks), quoted


def evaluate(df, expr, local=None):
    if not isinstance(expr, str) or not expr.strip():
        raise ValueError('expr cannot be an empty string')
    src, quoted = _prepare(expr)
    tree = ast.parse(src.strip(), mode='eval').body

    def name(n):
        if n in quoted:
            return df[quoted[n]]
        if n.startswith('_local_'):
            if n[7:] in (local or {}):
                return local[n[7:]]
            raise NameError(f"local variable '{n[7:]}' is not defined")
        if n in df.columns:
            return df[n]
        if n == 'index':
            return Series(df.index.tolist(), index=df.index)
        raise NameError(f"name '{n}' is not defined")

    def inside(a, b):
        b = b.tolist() if hasattr(b, 'tolist') else b if isinstance(b, (list, tuple, set)) else [b]
        return a.isin(b) if isinstance(a, Series) else a in b

    def compare(o, a, b):
        if isinstance(o, (ast.In, ast.NotIn)) or (isinstance(o, (ast.Eq, ast.NotEq)) and isinstance(b, (list, tuple))):
            r = inside(a, b)
            return r if isinstance(o, (ast.In, ast.Eq)) else (~r if isinstance(r, Series) else not r)
        if type(o) not in _CMP:
            raise NotImplementedError(f"'{type(o).__name__}' is not supported in query expressions")
        return _CMP[type(o)](a, b)

    def both(a, b, conj):
        if isinstance(a, Series) or isinstance(b, Series):
            return a & b if conj else a | b
        return (a and b) if conj else (a or b)

    def ev(n):
        if isinstance(n, ast.Constant):
            return n.value
        if isinstance(n, ast.Name):
            return name(n.id)
        if isinstance(n, (ast.List, ast.Tuple, ast.Set)):
            return [ev(e) for e in n.elts]
        if isinstance(n, ast.BoolOp):
            r = ev(n.values[0])
            for v in n.values[1:]:
                r = both(r, ev(v), isinstance(n.op, ast.And))
            return r
        if isinstance(n, ast.UnaryOp):
            v = ev(n.operand)
            if isinstance(n.op, (ast.Not, ast.Invert)):
                return ~v if isinstance(v, Series) else not v
            return -v if isinstance(n.op, ast.USub) else v
        if isinstance(n, ast.BinOp) and type(n.op) in _BIN:
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Pow) and not isinstance(a, Series) and not isinstance(b, Series) and (abs(a) > 1e6 or abs(b) > 1e3):
                raise ValueError('number too large in the expression')
            return _BIN[type(n.op)](a, b)
        if isinstance(n, ast.Compare):
            r, a = None, ev(n.left)
            for o, c in zip(n.ops, n.comparators):
                b = ev(c)
                one = compare(o, a, b)
                r, a = one if r is None else both(r, one, True), b
            return r
        if isinstance(n, ast.Attribute):
            if n.attr.startswith('_') or n.attr.startswith('to_') or n.attr in _BLOCKED:
                raise ValueError(f"'{n.attr}' is not allowed in query expressions")
            v = ev(n.value)
            if isinstance(v, (str, int, float, list)) or v is None:
                raise ValueError('only columns have methods in query expressions')
            return getattr(v, n.attr)
        if isinstance(n, ast.Call):
            if not isinstance(n.func, ast.Attribute):
                raise ValueError('only methods of columns can be called in query expressions')
            return ev(n.func)(*[ev(a) for a in n.args], **{k.arg: ev(k.value) for k in n.keywords if k.arg})
        if isinstance(n, ast.Subscript) and isinstance(n.slice, (ast.Constant, ast.UnaryOp)):
            return ev(n.value)[ev(n.slice)]
        raise NotImplementedError(f"'{type(n).__name__}' is not supported in query expressions")
    return ev(tree)
