"""From a formula and a table to the numbers a model needs: what patsy does for statsmodels, for the common cases

'y ~ x1 + np.log(x2) + C(group) + x1:x2' names the explained column on the left and terms on the right.
  +  adds terms;  - removes them ('- 1' or '+ 0' removes the intercept);  a:b is the interaction;  a*b is a + b + a:b;
  a/b is a + a:b;  (a + b)**2 is all interactions up to that order.
A column of text or of booleans, or anything inside C(...), is categorical: one column for each level, without the first
when the columns would otherwise repeat what is already there (treatment coding, names like group[T.b]).
C(g, Treatment(reference='b')) chooses the level that is left out, C(g, Sum) codes deviations from the mean.
I(...) protects arithmetic (I(x**2)); center(x) and standardize(x) remember the mean and spread of the fitted data.
"""
import math
import re

import vectorphile.numpy as np

__all__ = ['design', 'design_exog', 'DesignInfo', 'Treatment', 'Sum']


class Treatment:
    """Dummy coding that leaves out one level: the first, or reference"""
    def __init__(self, reference=None): self.reference = reference
class Sum:
    """Deviation coding: each level against the mean of all; omit names the level without a column (the last by default)"""
    def __init__(self, omit=None): self.omit = omit


class _Categorical:
    def __init__(self, values, contrast=None, levels=None): self.values, self.contrast, self.levels = values, contrast, levels


def _C(values, contrast=None, levels=None):
    return _Categorical(values, contrast() if isinstance(contrast, type) else contrast, levels)


# ---- the formula as terms ------------------------------------------------------------------------------------------
_TOKEN = re.compile(r'\s*(\*\*|[-+*/:~()]|[A-Za-z_][A-Za-z0-9_.]*|\d+\.?\d*|.)')


def _tokens(text):
    """Operators, numbers and factors; a name followed by (...) is one factor with everything up to its closing bracket"""
    out, i, n = [], 0, len(text)
    while i < n:
        m = _TOKEN.match(text, i)
        if not m: break
        tok = m.group(1); i = m.end()
        if re.match(r'[A-Za-z_]', tok):
            j = i
            while j < n and text[j] == ' ': j += 1
            if j < n and text[j] == '(':
                depth, k, quote = 0, j, None
                while k < n:
                    c = text[k]
                    if quote: quote = None if c == quote else quote
                    elif c in '"\'': quote = c
                    elif c in '([{': depth += 1
                    elif c in ')]}':
                        depth -= 1
                        if depth == 0: break
                    k += 1
                if depth != 0: raise SyntaxError('unbalanced brackets in formula: %s' % text)
                tok = tok + text[j:k + 1]; i = k + 1
            out.append(('factor', _normal(tok)))
        elif re.match(r'\d', tok): out.append(('number', tok))
        elif tok.strip(): out.append(('op', tok))
    return out


def _normal(code):
    """A factor's text the way patsy prints it: one space around operators and after commas, none inside brackets"""
    out, quote = [], None
    for c in code:
        if quote: out.append(c); quote = None if c == quote else quote
        elif c in '"\'': out.append(c); quote = c
        elif c != ' ': out.append(c)
    s = ''.join(out); parts = re.split(r'("[^"]*"|\'[^\']*\')', s)
    for i in range(0, len(parts), 2):
        p = parts[i]; p = re.sub(r'\*\*', '\x00', p); p = re.sub(r'(?<=[\w)\]])([-+*/<>]|==|!=|<=|>=)(?=[\w(\[.-])', r' \1 ', p); p = p.replace('\x00', ' ** ').replace(',', ', ')
        parts[i] = p
    return ''.join(parts)


class _Parser:
    """Terms as tuples of factor texts; the empty tuple is the intercept"""
    def __init__(self, tokens): self.t, self.i = tokens, 0
    def peek(self): return self.t[self.i] if self.i < len(self.t) else (None, None)
    def take(self): tok = self.peek(); self.i += 1; return tok

    def expr(self):
        kind, val = self.peek(); terms, removed = [], []
        if (kind, val) in (('op', '+'), ('op', '-')): sign = self.take()[1]
        else: sign = '+'
        while True:
            part = self.product()
            if sign == '+':
                for t in part:
                    if t == ('0',): removed.append(()); terms = [x for x in terms if x != ()]
                    elif t not in terms: terms.append(t)
                    if t in removed and t != ('0',): removed.remove(t)
            else:
                for t in part:
                    if t == ('0',):
                        if () not in terms: terms.insert(0, ())
                    else: terms = [x for x in terms if x != t]; removed.append(t)
            kind, val = self.peek()
            if (kind, val) in (('op', '+'), ('op', '-')): sign = self.take()[1]
            else: break
        self.removed = removed
        return terms

    def product(self):
        left = self.interaction()
        while self.peek() in (('op', '*'), ('op', '/')):
            op = self.take()[1]; right = self.interaction()
            if op == '*': left = _union(_union(left, right), _cross(left, right))
            else: whole = [tuple(_dedupe(f for t in left for f in t))]; left = _union(left, _cross(whole, right))
        return left

    def interaction(self):
        left = self.power()
        while self.peek() == ('op', ':'): self.take(); left = _cross(left, self.power())
        return left

    def power(self):
        base = self.atom()
        if self.peek() == ('op', '**'):
            self.take(); kind, val = self.take()
            if kind != 'number': raise SyntaxError('** needs a whole number in a formula; use I(x**2) for arithmetic')
            out = base
            for _ in range(int(float(val)) - 1): out = _union(out, _cross(out, base))
            return out
        return base

    def atom(self):
        kind, val = self.take()
        if kind == 'number':
            if float(val) == 1: return [()]
            if float(val) == 0: return [('0',)]
            raise SyntaxError('a number in a formula can only be 0 or 1; use I(...) for arithmetic')
        if kind == 'factor': return [(val,)]
        if (kind, val) == ('op', '('):
            inner = self.expr()
            if self.take() != ('op', ')'): raise SyntaxError('missing ) in formula')
            return inner
        raise SyntaxError('unexpected %r in formula' % (val,))


def _dedupe(items):
    seen = []
    for f in items:
        if f not in seen: seen.append(f)
    return seen


def _union(a, b): return a + [t for t in b if t not in a]
def _cross(a, b):
    out = []
    for x in a:
        for y in b:
            t = tuple(_dedupe(list(x) + list(y)))
            if t not in out: out.append(t)
    return out


def parse(formula):
    """(left side or None, terms of the right side): each term a tuple of factor texts, () for the intercept"""
    if '~' in formula: lhs, rhs = formula.split('~', 1)
    else: lhs, rhs = None, formula
    p = _Parser(_tokens(rhs)); terms = p.expr()
    if p.i != len(p.t): raise SyntaxError('could not read the formula from %r on' % (p.t[p.i][1],))
    if () not in terms and () not in getattr(p, 'removed', []): terms.insert(0, ())
    terms = [t for t in terms if t != ('0',)]
    lhs = _normal(lhs.strip()) if lhs is not None and lhs.strip() else None
    return lhs, terms


# ---- evaluating factors ---------------------------------------------------------------------------------------------
def _column(data, name):
    try: col = data[name]
    except Exception as e: raise KeyError('the formula uses %r, which is not a column of the data' % name) from e
    values = col.tolist() if hasattr(col, 'tolist') else list(col)
    if values and all(isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool) or v is None for v in values):
        return np.asarray([math.nan if v is None else float(v) for v in values], dtype='float64')
    return values


class _Env(dict):
    """Names in a factor: the columns of the data first, then the helpers, then what the caller passed"""
    def __init__(self, data, extra, state, fitting): super().__init__(); self.data, self.extra, self.state, self.fitting = data, extra, state, fitting
    def __missing__(self, key):
        try: return _column(self.data, key)
        except KeyError: pass
        if key in self.extra: return self.extra[key]
        if key in __builtins__ if isinstance(__builtins__, dict) else hasattr(__builtins__, key): return (__builtins__[key] if isinstance(__builtins__, dict) else getattr(__builtins__, key))
        raise NameError('the formula uses %r, which is neither a column of the data nor a known function' % key)


def _evaluate(code, data, extra, state, fitting):
    env = _Env(data, extra, state, fitting)
    def remembered(kind, x, compute):
        key = (code, kind)
        if fitting: state[key] = compute(np.asarray(x, dtype='float64'))
        return state[key]
    def center(x): return np.asarray(x, dtype='float64') - remembered('center', x, lambda v: float(np.nanmean(v)))
    def standardize(x, center=True, rescale=True, ddof=0):
        m, s = remembered('standardize', x, lambda v: (float(np.nanmean(v)), float(np.nanstd(v, ddof=ddof)))); x = np.asarray(x, dtype='float64')
        return ((x - m) if center else x) / (s if rescale else 1.0)
    helpers = dict(np=np, numpy=np, math=math, I=lambda x: x, C=_C, Q=lambda name: _column(data, name), Treatment=Treatment, Sum=Sum, center=center, standardize=standardize, scale=standardize)
    env.extra = dict(helpers, **extra)
    return eval(code, {'__builtins__': {}}, env)        # noqa: S307  (a formula is code the caller wrote, as it is in patsy)


class _Factor:
    """One factor of the formula on the fitted data: numbers, or levels with their coding"""
    def __init__(self, code, value):
        self.code = code; contrast, levels = None, None
        if isinstance(value, _Categorical): contrast, levels, value = value.contrast, value.levels, value.values
        values = value.tolist() if hasattr(value, 'tolist') else list(value)
        self.categorical = (contrast is not None or levels is not None or code.startswith('C(') or (hasattr(value, 'dtype') and str(value.dtype) == 'bool')
                            or any(isinstance(v, (str, bool, np.bool_)) for v in values))
        if self.categorical:
            present = [v for v in values if not _missing(v)]
            self.levels = list(levels) if levels is not None else sorted(set(present), key=lambda v: (str(type(v).__name__) if not isinstance(v, (int, float)) else '', v))
            self.contrast = contrast if contrast is not None else Treatment()
        else: self.levels, self.contrast = None, None

    def missing(self, value):
        if isinstance(value, _Categorical): value = value.values
        if self.categorical: return [_missing(v) for v in (value.tolist() if hasattr(value, 'tolist') else list(value))]
        return np.isnan(np.asarray(value, dtype='float64')).tolist() if np.asarray(value, dtype='float64').ndim == 1 else np.any(np.isnan(np.asarray(value, dtype='float64')), axis=1).tolist()

    def columns(self, value, full):
        """(matrix, names of the columns' own part) for this factor, with all levels (full) or with contrasts"""
        if isinstance(value, _Categorical): value = value.values
        if not self.categorical:
            v = np.asarray(value, dtype='float64')
            if v.ndim == 1: return v[:, None], ['']
            return v, ['[%d]' % j for j in range(v.shape[1])]
        values = value.tolist() if hasattr(value, 'tolist') else list(value); levels = self.levels; index = {lv: i for i, lv in enumerate(levels)}
        for v in values:
            if v not in index and not _missing(v): raise ValueError('the level %r of %s was not in the data the model was fitted with' % (v, self.code))
        pos = [index.get(v, 0) for v in values]; n, k = len(values), len(levels)
        if full:
            m = np.zeros((n, k)); m[list(range(n)), pos] = 1.0
            return m, ['[%s]' % _label(lv) for lv in levels]
        if isinstance(self.contrast, Sum):
            omit = k - 1 if self.contrast.omit is None else (self.contrast.omit if isinstance(self.contrast.omit, int) and self.contrast.omit not in index else index[self.contrast.omit]); keep = [i for i in range(k) if i != omit]
            code = np.zeros((k, k - 1))
            for j, i in enumerate(keep): code[i, j] = 1.0
            code[omit, :] = -1.0
            return code[pos], ['[S.%s]' % _label(levels[i]) for i in keep]
        ref = 0
        if self.contrast.reference is not None:
            r = self.contrast.reference; ref = index[r] if r in index else int(r)
        keep = [i for i in range(k) if i != ref]; m = np.zeros((n, k)); m[list(range(n)), pos] = 1.0
        return m[:, keep], ['[T.%s]' % _label(levels[i]) for i in keep]


def _missing(v): return v is None or (isinstance(v, float) and v != v)
def _label(v): return str(int(v)) if isinstance(v, float) and v == int(v) and not isinstance(v, bool) else str(v)


class DesignInfo:
    """What a formula became: the columns' names, which columns belong to which term, and how to build them again for new data"""
    def __init__(self, formula, lhs, terms, factors, plan, column_names, term_names, term_slices, state, extra):
        self.formula, self.lhs, self.terms, self.factors, self.plan = formula, lhs, terms, factors, plan
        self.column_names, self.term_names, self.term_slices, self.state, self.extra = column_names, term_names, term_slices, state, extra
        self.term_name_slices = dict(zip(term_names, term_slices))
    def slice(self, name): return self.term_name_slices[name]
    def describe(self): return ' + '.join('1' if t == () else ':'.join(t) for t in self.terms)


def _subsets(items):
    """All subsets, smaller first, in a stable order"""
    out = [[]]
    for size in range(1, len(items) + 1):
        def rec(start, cur):
            if len(cur) == size: out.append(list(cur)); return
            for i in range(start, len(items)): rec(i + 1, cur + [items[i]])
        rec(0, [])
    return out


def _codings(term, categorical, used):
    """For one term: the groups of columns it adds, each a dict factor -> True for all levels, False for contrasts (patsy's rule, after R)"""
    cats = [f for f in term if f in categorical]; new = []
    for subset in _subsets(cats):
        key = frozenset((f, False) for f in subset)
        if key not in used: new.append(key)
    used.update(new); subs = [set(s) for s in new]; changed = True
    while changed:
        changed = False
        for a in range(len(subs)):
            for b in range(len(subs)):
                if a == b: continue
                short, long = subs[a], subs[b]
                if len(long) == len(short) + 1 and short < long:
                    extra = next(iter(long - short))
                    if extra[1] is False:
                        merged = set(short) | {(extra[0], True)}; subs = [s for i, s in enumerate(subs) if i not in (a, b)] + [merged]; changed = True; break
            if changed: break
    return [dict(s) for s in subs]


def _build(plan, values, factors, n):
    """The design matrix from the plan: for each group of columns the product of its factors' columns, the leftmost changing fastest"""
    blocks, names = [], []
    for term, coding in plan:
        parts = []
        for f in term:
            if f in coding or not factors[f].categorical:
                m, labels = factors[f].columns(values[f], coding.get(f, False)) if factors[f].categorical else factors[f].columns(values[f], False)
                parts.append((f, m, labels))
        if not parts: blocks.append(np.ones((n, 1))); names.append('Intercept'); continue
        counts = [p[1].shape[1] for p in parts]; combos = [[]]
        for c in reversed(counts): combos = [rest + [i] for rest in combos for i in range(c)]
        for combo_rev in combos:
            combo = combo_rev[::-1]; col = np.ones(n); label = []
            for (f, m, labels), j in zip(parts, combo): col = col * m[:, j]; label.append(f + labels[j])
            blocks.append(col[:, None]); names.append(':'.join(label))
    return (np.column_stack(blocks) if blocks else np.zeros((n, 0))), names


def _rows(data):
    for key in (data.keys() if hasattr(data, 'keys') else list(data.columns)):
        return len(data[key])
    return 0


def _take(data, rows):
    """The rows of a table or dict that a subset asks for"""
    if rows is None: return data
    rows = rows.tolist() if hasattr(rows, 'tolist') else list(rows)
    if rows and isinstance(rows[0], (bool, np.bool_)): rows = [i for i, r in enumerate(rows) if r]
    keys = list(data.keys()) if hasattr(data, 'keys') else list(data.columns)
    return {k: [(data[k].tolist() if hasattr(data[k], 'tolist') else list(data[k]))[i] for i in rows] for k in keys}


def design(formula, data, subset=None, drop_cols=None, eval_env=None):
    """(y, X, column names, name of y, DesignInfo) for a formula and a table or dict of columns; rows with missing values are dropped"""
    data = _take(data, subset); extra = dict(eval_env or {}); lhs, terms = parse(formula); state = {}; n = _rows(data)
    codes = _dedupe(f for t in terms for f in t); values = {f: _evaluate(f, data, extra, state, True) for f in codes}; factors = {f: _Factor(f, values[f]) for f in codes}
    y = None
    if lhs is not None:
        yv = _evaluate(lhs, data, extra, state, True); y = np.asarray(yv, dtype='float64') if not isinstance(yv, list) or not any(isinstance(v, str) for v in yv) else None
        if y is None: raise ValueError('the left side of a formula must be numbers here; code a text column as 0 and 1 first')
    bad = [False] * n
    for f in codes: bad = [a or b for a, b in zip(bad, factors[f].missing(values[f]))]
    if y is not None: bad = [a or b for a, b in zip(bad, (np.isnan(y) if y.ndim == 1 else np.any(np.isnan(y), axis=1)).tolist())]
    keep = [i for i, b in enumerate(bad) if not b]
    if len(keep) < n:
        values = {f: ([v[i] for i in keep] if isinstance(v, list) else (_Categorical([(v.values.tolist() if hasattr(v.values, 'tolist') else list(v.values))[i] for i in keep], v.contrast, v.levels) if isinstance(v, _Categorical) else v[keep]))
                  for f, v in values.items()}
        y = y[keep] if y is not None else None; n = len(keep)
    categorical = {f for f in codes if factors[f].categorical}
    buckets, order = {}, []
    for t in terms:
        key = frozenset(f for f in t if f not in categorical)
        if key not in buckets: buckets[key] = []; order.append(key)
        buckets[key].append(t)
    if frozenset() in buckets: order.remove(frozenset()); order.insert(0, frozenset())
    plan, term_order = [], []
    for key in order:
        used = set()
        for t in sorted(buckets[key], key=len):
            groups = _codings(t, categorical, used); term_order.append((t, len(groups)))
            for coding in groups: plan.append((t, coding))
    X, names = _build(plan, values, factors, n)
    term_names, term_slices, at, p = [], [], 0, 0
    for t, count in term_order:
        width = 0
        for term, coding in plan[p:p + count]: width += _build([(term, coding)], values, factors, n)[0].shape[1]
        p += count; term_names.append('Intercept' if t == () else ':'.join(t)); term_slices.append(slice(at, at + width)); at += width
    if drop_cols:
        drop = set(drop_cols); keep_cols = [j for j, c in enumerate(names) if c not in drop]; X = X[:, keep_cols]; names = [names[j] for j in keep_cols]
    info = DesignInfo(formula, lhs, [t for t, _ in term_order], factors, plan, names, term_names, term_slices, state, extra); info.rows_kept = keep
    return y, X, names, lhs, info


def design_exog(info, data):
    """The right side of a fitted formula for new data"""
    n = _rows(data); codes = list(info.factors); values = {f: _evaluate(f, data, info.extra, info.state, False) for f in codes}
    X, names = _build(info.plan, values, info.factors, n)
    if names != info.column_names: keep = [names.index(c) for c in info.column_names]; X = X[:, keep]
    return X
