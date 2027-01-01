"""Running ONNX models on vectorphile, with the interface of onnxruntime and without needing it.

    s = vectorphile.onnx.InferenceSession('model.onnx')
    y, = s.run(None, {s.get_inputs()[0].name: x})

Every node is computed by the operations of vectorphile.core.ops and nn.functional, on the CPU. The operators are those the exporter writes and the usual
ones of other exporters (opset 11 to 21); UNSUPPORTED names what a model has beyond that, when it is loaded rather than halfway through a run."""
from __future__ import annotations
import math
import os
import struct
from collections import namedtuple
from time import perf_counter_ns as _clock

import vectorphile as vp
import vectorphile.numpy as vnp
from vectorphile.nn import functional as F
from vectorphile.onnx import _proto as P

__all__ = ['InferenceSession']
_NAME = {v: k for k, v in P.DTYPES.items()}
_SIZE = {'float64': 8, 'int64': 8, 'uint64': 8, 'float32': 4, 'int32': 4, 'uint32': 4, 'float16': 2, 'bfloat16': 2, 'int16': 2, 'uint16': 2, 'int8': 1, 'uint8': 1, 'bool': 1}
Arg = namedtuple('Arg', 'name type shape')
Node = namedtuple('Node', 'op inputs outputs attrs name domain')


# ── reading the file ───────────────────────────────────────────────

def _varint(b, i):
    n = s = 0
    while True:
        c = b[i]; i += 1; n |= (c & 127) << s; s += 7
        if c < 128: return n, i


def _fields(b):
    """(number, value) of every field of a message: an integer, 4 or 8 raw bytes, or a memoryview"""
    i, n = 0, len(b)
    while i < n:
        k, i = _varint(b, i); wire = k & 7
        if wire == 0: v, i = _varint(b, i)
        elif wire == 2:
            m, i = _varint(b, i); v = b[i:i + m]; i += m
            if len(v) != m: raise ValueError('the ONNX file is cut off')
        elif wire in (1, 5): m = 8 if wire == 1 else 4; v = b[i:i + m]; i += m
        else: raise ValueError('this is not an ONNX file')
        yield k >> 3, v


def _signed(n): return n - (1 << 64) if n >> 63 else n


def _ints(v):
    if isinstance(v, int): return [_signed(v)]
    out, i = [], 0
    while i < len(v): n, i = _varint(v, i); out.append(_signed(n))
    return out


def _text(v): return bytes(v).decode('utf-8')


def _tensor(b, folder):
    dims, kind, raw, name, typed, place, outside = [], None, None, '', [], {}, False
    for k, v in _fields(b):
        if k == 1: dims += _ints(v)
        elif k == 2: kind = v
        elif k == 8: name = _text(v)
        elif k == 9: raw = v
        elif k in (4, 10): typed += struct.unpack(f'<{len(v) // (4 if k == 4 else 8)}{"f" if k == 4 else "d"}', v)
        elif k in (5, 7, 11): typed += _ints(v)
        elif k == 13: e = dict(_fields(v)); place[_text(e[1])] = _text(e[2])
        elif k == 14: outside = v == 1
    dtype = _NAME.get(kind)
    if dtype is None or dtype == 'string': raise NotImplementedError(f'ONNX tensor {name!r} has an unsupported type ({kind})')
    size = math.prod(dims) * _SIZE[dtype]
    if outside:
        path = os.path.normpath(os.path.join(folder, place['location']))
        if os.path.isabs(place['location']) or os.path.relpath(path, folder or '.').startswith('..'): raise ValueError('the model refers to data outside its folder')
        with open(path, 'rb') as f: f.seek(int(place.get('offset', 0))); raw = f.read(int(place.get('length', size)))
    if raw is None and typed:
        if dtype in ('float16', 'bfloat16'): raw = struct.pack(f'<{len(typed)}H', *typed)
        else: return name, vp.tensor(vnp.array(typed, dtype=dtype).reshape(tuple(dims)))
    raw = bytes(raw or b'')
    if len(raw) != size: raise ValueError(f'ONNX tensor {name!r} has {len(raw)} bytes, its shape {tuple(dims)} needs {size}')
    if not size: return name, vp.zeros(*dims, dtype=dtype)
    return name, vp.tensor(vnp.frombuffer(raw, dtype=dtype).reshape(tuple(dims)))


def _attribute(b, folder):
    name, kind, vals = '', 0, {}
    for k, v in _fields(b):
        if k == 1: name = _text(v)
        elif k == 20: kind = v
        else: vals.setdefault(k, []).append(v)
    one = lambda k: vals[k][-1]
    if kind == 1 or not kind and 2 in vals: return name, struct.unpack('<f', one(2))[0] if 2 in vals else 0.0
    if kind == 2 or not kind and 3 in vals: return name, _signed(one(3)) if 3 in vals else 0
    if kind == 3: return name, _text(one(4)) if 4 in vals else ''
    if kind == 4: return name, _tensor(one(5), folder)[1]
    if kind == 5: return name, _Graph(one(6), folder)
    if kind == 6: return name, [x for v in vals.get(7, ()) for x in struct.unpack(f'<{len(v) // 4}f', v)]
    if kind == 7: return name, [x for v in vals.get(8, ()) for x in _ints(v)]
    if kind == 8: return name, [_text(v) for v in vals.get(9, ())]
    raise NotImplementedError(f'ONNX attribute {name!r} has an unsupported kind ({kind})')


def _argument(b):
    name, kind, shape = '', 1, None
    for k, v in _fields(b):
        if k == 1: name = _text(v)
        elif k == 2:
            for k1, t in _fields(v):
                if k1 != 1: continue
                for k2, x in _fields(t):
                    if k2 == 1: kind = x
                    elif k2 == 2:
                        shape = []
                        for _, d in _fields(x):
                            e = dict(_fields(d)); shape.append(e[1] if 1 in e else _text(e[2]) if 2 in e else None)
    dt = {'float32': 'float', 'float64': 'double'}.get(_NAME.get(kind), _NAME.get(kind))
    return Arg(name, f'tensor({dt})', shape)


class _Graph:
    def __init__(self, b, folder):
        self.nodes, self.constants, self.inputs, self.outputs = [], {}, [], []
        for k, v in _fields(b):
            if k == 1: self.nodes.append(self._node(v, folder))
            elif k == 5: n, t = _tensor(v, folder); self.constants[n] = t
            elif k == 11: self.inputs.append(_argument(v))
            elif k == 12: self.outputs.append(_argument(v))
        self.overridable = [a for a in self.inputs if a.name in self.constants]      # stored values that a caller may replace
        self.inputs = [a for a in self.inputs if a.name not in self.constants]
        self.name = ''; self.doc = ''
        for k, v in _fields(b):
            if k == 2 and not isinstance(v, int): self.name = _text(v)
            elif k == 10 and not isinstance(v, int): self.doc = _text(v)
        self.needs = set()                                     # values that inner graphs take from outside
        self._plan()

    def _plan(self):
        self.needs = set()
        for n in self.nodes:
            for a in n.attrs.values():
                if isinstance(a, _Graph): self.needs |= a.outside()
        last = {x: i for i, n in enumerate(self.nodes) for x in n.inputs}
        keep = {o.name for o in self.outputs} | self.needs | set(self.constants)
        self.drop = [[] for _ in self.nodes]                   # what is no longer needed after each node
        for x, i in last.items():
            if x and x not in keep: self.drop[i].append(x)

    @staticmethod
    def _node(b, folder):
        ins, outs, attrs, op, name, domain = [], [], {}, '', '', ''
        for k, v in _fields(b):
            if k == 1: ins.append(_text(v))
            elif k == 2: outs.append(_text(v))
            elif k == 3: name = _text(v)
            elif k == 4: op = _text(v)
            elif k == 5: a, x = _attribute(v, folder); attrs[a] = x
            elif k == 7: domain = _text(v)
        return Node(op, ins, outs, attrs, name, domain)

    def outside(self):
        made = {o for n in self.nodes for o in n.outputs} | {a.name for a in self.inputs} | set(self.constants)
        return ({x for n in self.nodes for x in n.inputs} | self.needs | {o.name for o in self.outputs}) - made - {''}

    def operators(self):
        for n in self.nodes:
            yield n.op if n.domain in ('', 'ai.onnx') else f'{n.domain}.{n.op}'
            for a in n.attrs.values():
                if isinstance(a, _Graph): yield from a.operators()

    def fold(self, opset):
        """Computes once, now, every node whose inputs are all stored in the model; returns how many nodes that removed"""
        kept, before = [], len(self.nodes); fixed = set(self.constants) - {a.name for a in self.overridable}      # a value the caller may replace is not fixed
        for n in self.nodes:
            name = n.op if n.domain in ('', 'ai.onnx') else f'{n.domain}.{n.op}'
            if name in _DEEP or name in _RANDOM or any(isinstance(a, _Graph) for a in n.attrs.values()) or not all(i == '' or i in fixed for i in n.inputs) or name not in _OPS:
                kept.append(n); continue
            try:
                with vp.no_grad(): r = _OPS[name]({**n.attrs, '_outs': len(n.outputs), '_opset': opset}, *[self.constants[i] if i else None for i in n.inputs])
            except Exception:       # noqa: BLE001  (left for the run, where the error names the node)
                kept.append(n); continue
            for o, v in zip(n.outputs, r if type(r) in (tuple, list) else (r,)):
                if o: self.constants[o] = v; fixed.add(o)
        self.nodes = kept; self._plan()
        return before - len(kept)

    def run(self, feeds, outer, opset, wanted=None):
        env = {**outer, **self.constants, **feeds}
        for n, drop in zip(self.nodes, self.drop):
            t0 = _clock() if _PROFILE is not None else 0
            try:
                x = [env[i] if i else None for i in n.inputs]
                if n.domain in ('', 'ai.onnx') and n.op in _ALIKE and len({t.dtype for t in x if t is not None}) > 1: raise TypeError(f'inputs of different types: {[str(t.dtype) for t in x if t is not None]}')
                f = _OPS[n.op if n.domain in ('', 'ai.onnx') else f'{n.domain}.{n.op}']; r = f(n.attrs, env, opset, *x) if n.op in _DEEP else f({**n.attrs, '_outs': len(n.outputs), '_opset': opset}, *x)
            except Exception as e:
                e.add_note(f'in the ONNX node {n.op} {n.name!r}, for {n.outputs[0]!r}'); raise
            for o, v in zip(n.outputs, r if type(r) in (tuple, list) else (r,)):
                if o: env[o] = v
            if _PROFILE is not None: _PROFILE.append((n.op, n.name or n.outputs[0], t0, _clock() - t0))
            if wanted is None:
                for d in drop: env.pop(d, None)
        return [env[o] for o in (wanted or [o.name for o in self.outputs])]


# ── operators ───────────────────────────────────────────────────

_OPS, _DEEP = {}, {'Scan', 'If', 'Loop'}
_RANDOM = {'RandomNormal', 'RandomNormalLike', 'RandomUniform', 'RandomUniformLike', 'Bernoulli', 'Multinomial', 'Dropout'}
_PROFILE = None                      # a list while a session is profiling: (operator, node, start in ns, duration in ns)


class Sequence(list):
    """An ONNX sequence: one value that holds several tensors (a plain list or tuple from an operator means several outputs)"""

_ALIKE = set('Add Sub Mul Div MatMul Gemm Conv ConvTranspose Concat Max Min Sum Mean PRelu Mod Equal Less LessOrEqual Greater GreaterOrEqual LayerNormalization Einsum'.split())   # one type for all inputs


def op(*names):
    def add(f):
        for n in names: _OPS[n] = f
        return f
    return add


def _list(t): return [int(v) for v in vnp.asarray(t._data).reshape(-1).tolist()]
def _whole(t): return not t.dtype.is_floating_point
def _simple(name, f): _OPS[name] = lambda a, *x: f(*x)


for _n, _k in dict(Abs='abs', Neg='neg', Exp='exp', Log='log', Sqrt='sqrt', Sin='sin', Cos='cos', Tan='tan', Asin='asin', Acos='acos', Atan='atan', Sinh='sinh', Cosh='cosh', Tanh='tanh', Asinh='asinh',
                   Acosh='acosh', Atanh='atanh', Erf='erf', Sign='sign', Floor='floor', Ceil='ceil', Round='round', Relu='relu', Sigmoid='sigmoid', Reciprocal='reciprocal', MatMul='matmul', Pow='pow', Equal='eq',
                   Less='lt', LessOrEqual='le', Greater='gt', GreaterOrEqual='ge', And='logical_and', Or='logical_or', Xor='logical_xor', Not='logical_not', IsNaN='isnan', IsInf='isinf').items(): _simple(_n, getattr(vp, _k))
_simple('Add', lambda x, y: x + y); _simple('Sub', lambda x, y: x - y); _simple('Mul', lambda x, y: x * y); _simple('Identity', lambda x: x)
_simple('Softplus', F.softplus); _simple('Softsign', lambda x: x / (x.abs() + 1.0)); _simple('Mish', F.mish); _simple('HardSwish', F.hardswish); _simple('Einsum', None)
_simple('Where', vp.where); _simple('PRelu', lambda x, s: vp.where(x < 0, x * s, x)); _simple('Shape', None); _simple('Size', lambda x: vp.tensor(x.numel(), dtype='int64'))
_OPS['Einsum'] = lambda a, *x: vp.einsum(a['equation'], *x)
_OPS['Elu'] = lambda a, x: F.elu(x, a.get('alpha', 1.0)); _OPS['Celu'] = lambda a, x: F.celu(x, a.get('alpha', 1.0)); _OPS['LeakyRelu'] = lambda a, x: F.leaky_relu(x, a.get('alpha', 0.01))
_OPS['Selu'] = lambda a, x: vp.where(x > 0, x, a.get('alpha', 1.67326319217681884765625) * (vp.exp(x) - 1.0)) * a.get('gamma', 1.05070102214813232421875)
_OPS['HardSigmoid'] = lambda a, x: (x * a.get('alpha', 0.2) + a.get('beta', 0.5)).clamp(0.0, 1.0)
_OPS['Gelu'] = lambda a, x: F.gelu(x, a.get('approximate', 'none')); _OPS['Dropout'] = lambda a, x, *_: (x, vp.ones(*x.shape, dtype='bool'))
_OPS['Softmax'] = lambda a, x: F.softmax(x, dim=a.get('axis', -1)); _OPS['LogSoftmax'] = lambda a, x: F.log_softmax(x, dim=a.get('axis', -1))
_OPS['Cast'] = lambda a, x: x.to(_NAME[a['to']]); _OPS['CastLike'] = lambda a, x, y: x.to(y.dtype); _OPS['Trilu'] = lambda a, x, k=None: (vp.triu if a.get('upper', 1) else vp.tril)(x, 0 if k is None else int(k.item()))
_OPS['Concat'] = lambda a, *x: vp.cat(x, a['axis']); _OPS['Transpose'] = lambda a, x: x.permute(*a.get('perm', range(x.ndim)[::-1])) if x.ndim else x


@op('Div')
def _div(a, x, y): return x / y if not _whole(x) else vp.where((x % y != 0) & ((x < 0) != (y < 0)), x // y + 1, x // y).to(x.dtype)          # whole numbers are cut towards zero


@op('Mod')
def _mod(a, x, y): return vp.fmod(x, y) if a.get('fmod') else x % y


def _fold(f):
    def g(a, *x):
        r = x[0]
        for v in x[1:]: r = f(r, v)
        return r
    return g


_OPS['Max'], _OPS['Min'], _OPS['Sum'] = _fold(vp.maximum), _fold(vp.minimum), _fold(lambda x, y: x + y)
_OPS['Mean'] = lambda a, *x: _OPS['Sum'](a, *x) / len(x)


@op('Clip')
def _clip(a, x, lo=None, hi=None):
    if lo is None and a.get('min') is not None: lo = a['min']
    if hi is None and a.get('max') is not None: hi = a['max']
    lo, hi = (v.item() if hasattr(v, 'item') else v for v in (lo, hi))
    return x if lo is None and hi is None else x.clamp(lo, hi)


@op('Constant')
def _constant(a):
    if 'value' in a: return a['value']
    for k, t in (('value_float', 'float32'), ('value_int', 'int64'), ('value_floats', 'float32'), ('value_ints', 'int64')):
        if k in a: return vp.tensor(a[k], dtype=t)
    raise NotImplementedError('ONNX Constant without a number')


@op('ConstantOfShape')
def _filled(a, shape): v = a.get('value'); return vp.full(tuple(_list(shape)), 0.0 if v is None else v.reshape(-1)[0].item(), dtype='float32' if v is None else v.dtype)


@op('Shape')
def _shape(a, x): return vp.tensor(list(x.shape)[slice(a.get('start'), a.get('end'))], dtype='int64')


@op('Range')
def _range(a, lo, hi, step):
    n = max(0, math.ceil((hi.item() - lo.item()) / step.item())); return (vp.arange(n, dtype='int64').to(lo.dtype) * step + lo).to(lo.dtype)


# shapes
@op('Reshape')
def _reshape(a, x, shape):
    s = _list(shape)
    return x.reshape(tuple(x.shape[i] if n == 0 and not a.get('allowzero') else n for i, n in enumerate(s)))


@op('Flatten')
def _flatten(a, x): k = a.get('axis', 1); k += x.ndim * (k < 0); return x.reshape((math.prod(x.shape[:k]), -1) if x.numel() else (math.prod(x.shape[:k]), math.prod(x.shape[k:])))


def _axes(a, given, nd):
    v = a.get('axes') if given is None else _list(given)
    return None if v is None else sorted(i + nd * (i < 0) for i in v)


@op('Squeeze')
def _squeeze(a, x, axes=None):
    ax = _axes(a, axes, x.ndim); ax = [i for i, n in enumerate(x.shape) if n == 1] if ax is None else ax
    if any(x.shape[i] != 1 for i in ax): raise ValueError(f'Squeeze: axes {ax} of a value of shape {tuple(x.shape)} are not all 1')
    return x.reshape(tuple(n for i, n in enumerate(x.shape) if i not in ax))


@op('Unsqueeze')
def _unsqueeze(a, x, axes=None):
    given = a['axes'] if axes is None else _list(axes); nd = x.ndim + len(given); ax = {i + nd * (i < 0) for i in given}; it = iter(x.shape)
    return x.reshape(tuple(1 if i in ax else next(it) for i in range(nd)))


@op('Expand')
def _expand(a, x, shape): return x.expand(*vnp.broadcast_shapes(tuple(x.shape), tuple(_list(shape))))


@op('Tile')
def _tile(a, x, n): return vp.tile(x, tuple(_list(n)))


@op('Split')
def _split(a, x, sizes=None):
    ax = a.get('axis', 0); s = a.get('split') if sizes is None else _list(sizes); n = x.shape[ax]
    if s is None: k = a.get('num_outputs') or a['_outs']; c = -(-n // k); s = [max(0, min(c, n - i * c)) for i in range(k)]
    return vp.split(x, s, ax)


@op('Slice')
def _slice(a, x, starts=None, ends=None, axes=None, steps=None):
    lo, hi = (a[k] if v is None else _list(v) for k, v in (('starts', starts), ('ends', ends)))
    ax = a.get('axes', list(range(len(lo)))) if axes is None else _list(axes); st = [1] * len(lo) if steps is None else _list(steps)
    for i, b, e, s in zip(ax, lo, hi, st):
        n = x.shape[i]
        if s > 0: x = x[(slice(None),) * (i % x.ndim) + (slice(max(-n, min(n, b)), max(-n, min(n, e)), s),)]
        else:                                                  # backwards; an end below -n means "down to the first"
            b = min(n - 1, b + n * (b < 0)); e = -1 if e < -n else min(n - 1, e + n * (e < 0)); x = vp.index_select(x, i, vp.tensor(list(range(b, e, s)), dtype='int64'))
    return x


@op('Pad')
def _pad(a, x, pads=None, value=None, axes=None):
    p = a['pads'] if pads is None else _list(pads); v = a.get('value', 0.0) if value is None else value.item(); mode = a.get('mode', 'constant'); k = len(p) // 2
    for i, lo, hi in zip(range(x.ndim) if axes is None else _list(axes), p[:k], p[k:]):
        i %= x.ndim; n = x.shape[i]
        if lo < 0 or hi < 0: x = x[(slice(None),) * i + (slice(max(0, -lo), n - max(0, -hi)),)]; lo, hi, n = max(0, lo), max(0, hi), x.shape[i]
        if not (lo or hi): continue
        if mode == 'constant':
            side = lambda m: [vp.full((*x.shape[:i], m, *x.shape[i + 1:]), v, dtype=x.dtype)] if m else []
            x = vp.cat([*side(lo), x, *side(hi)], i); continue
        at = range(-lo, n + hi)
        if mode == 'reflect': at = [0 if n == 1 else n - 1 - abs(n - 1 - j % (2 * n - 2)) for j in at]
        elif mode == 'edge': at = [min(n - 1, max(0, j)) for j in at]
        else: at = [j % n for j in at]
        x = vp.index_select(x, i, vp.tensor(at, dtype='int64'))
    return x


@op('Gather')
def _gather(a, x, i):
    ax = a.get('axis', 0) % x.ndim; n = x.shape[ax]; i = i.to('int64'); i = vp.where(i < 0, i + n, i).to('int64')
    return vp.index_select(x, ax, i.reshape(-1)).reshape((*x.shape[:ax], *i.shape, *x.shape[ax + 1:]))


@op('GatherElements')
def _gather_each(a, x, i): ax = a.get('axis', 0); i = i.to('int64'); return vp.gather(x, ax, vp.where(i < 0, i + x.shape[ax], i).to('int64'))


@op('GatherND')
def _gather_nd(a, x, i):
    b = a.get('batch_dims', 0); k = i.shape[-1]; lead = tuple(x.shape[:b])
    if b: x, i = x.reshape((-1, *x.shape[b:])), i.reshape((math.prod(lead), *i.shape[b:]))
    here = tuple(i[..., j] for j in range(k))
    if not b: return x[here] if k else x
    row = vp.arange(x.shape[0]).reshape((-1,) + (1,) * (i.ndim - 2)); r = x[(row, *here)]
    return r.reshape((*lead, *r.shape[1:]))


@op('ScatterElements', 'Scatter')
def _scatter_each(a, x, i, y):
    ax = a.get('axis', 0); i = i.to('int64'); i = vp.where(i < 0, i + x.shape[ax], i).to('int64'); how = a.get('reduction', 'none')
    return vp.scatter(x, ax, i, y) if how == 'none' else vp.scatter_add(x, ax, i, y) if how == 'add' else vp.scatter_reduce(x, ax, i, y, {'mul': 'prod', 'max': 'amax', 'min': 'amin'}[how])


@op('ScatterND')
def _scatter_nd(a, x, i, y):
    how = a.get('reduction', 'none')
    if how not in ('none', 'add'): raise NotImplementedError(f'ONNX ScatterND with reduction {how!r}')
    return vp.index_put(x, tuple(i[..., j] for j in range(i.shape[-1])), y, accumulate=how == 'add')


@op('OneHot')
def _one_hot(a, i, depth, values):
    d = int(depth.reshape(-1)[0].item()); off, on = values[0], values[1]; ax = a.get('axis', -1); ax += (i.ndim + 1) * (ax < 0); i = i.to('int64'); i = vp.where(i < 0, i + d, i)
    return vp.where(i.unsqueeze(ax) == vp.arange(d).reshape((d,) + (1,) * (i.ndim - ax)), on, off).to(values.dtype)


@op('NonZero')
def _nonzero(a, x): return vp.nonzero(x).transpose(0, 1)


@op('CumSum')
def _cumsum(a, x, axis):
    ax = int(axis.reshape(-1)[0].item()) % x.ndim; y = vp.flip(x, (ax,)) if a.get('reverse') else x; r = vp.cumsum(y, ax); r = r - y if a.get('exclusive') else r
    return vp.flip(r, (ax,)) if a.get('reverse') else r


# reductions
def _reduction(name, f):
    def g(a, x, axes=None):
        ax = _axes(a, axes, x.ndim)
        if not ax:
            if a.get('noop_with_empty_axes'): return x
            ax = list(range(x.ndim))
        return f(x, tuple(ax), bool(a.get('keepdims', 1))) if ax else f(x.reshape(1), (0,), False)
    _OPS[name] = g


def _prod(x, ax, keep):
    for i in reversed(ax): x = vp.prod(x, i, keepdim=keep)
    return x


for _n, _f in dict(ReduceSum=vp.sum, ReduceMean=vp.mean, ReduceMax=vp.amax, ReduceMin=vp.amin, ReduceLogSumExp=vp.logsumexp).items(): _reduction(_n, lambda x, ax, keep, f=_f: f(x, ax, keepdim=keep).to(x.dtype))
_reduction('ReduceProd', _prod); _reduction('ReduceL1', lambda x, ax, keep: vp.sum(x.abs(), ax, keepdim=keep)); _reduction('ReduceL2', lambda x, ax, keep: vp.sqrt(vp.sum(x * x, ax, keepdim=keep)))
_reduction('ReduceSumSquare', lambda x, ax, keep: vp.sum(x * x, ax, keepdim=keep)); _reduction('ReduceLogSum', lambda x, ax, keep: vp.log(vp.sum(x, ax, keepdim=keep)))


@op('ArgMax')
def _argmax(a, x, f=vp.argmax):
    ax = a.get('axis', 0) % x.ndim; keep = bool(a.get('keepdims', 1))
    return x.shape[ax] - 1 - f(vp.flip(x, (ax,)), ax, keep) if a.get('select_last_index') else f(x, ax, keep)


_OPS['ArgMin'] = lambda a, x: _argmax(a, x, vp.argmin)


@op('TopK')
def _topk(a, x, k): r = vp.topk(x, int(k.reshape(-1)[0].item()), a.get('axis', -1), bool(a.get('largest', 1)), True); return r[0], r[1]


# networks
@op('Gemm')
def _gemm(a, x, y, c=None):
    r = (x.t() if a.get('transA') else x) @ (y.t() if a.get('transB') else y); k = a.get('alpha', 1.0); r = r if k == 1 else r * k
    return r if c is None else r + (c if a.get('beta', 1.0) == 1 else c * a['beta'])


def _window(a, x, kernel):
    """(strides, dilations, padding before, padding after) of a sliding window"""
    n = len(kernel); st, di = a.get('strides', [1] * n), a.get('dilations', [1] * n); p = a.get('pads', [0] * 2 * n); auto = a.get('auto_pad', 'NOTSET')
    if auto in ('SAME_UPPER', 'SAME_LOWER'):
        tot = [max(0, (-(-s // t) - 1) * t + (k - 1) * d + 1 - s) for s, t, k, d in zip(x.shape[2:], st, kernel, di)]; lo = [(t + (auto == 'SAME_LOWER')) // 2 for t in tot]; p = lo + [t - l for t, l in zip(tot, lo)]
    elif auto == 'VALID': p = [0] * 2 * n
    return tuple(st), tuple(di), list(p[:n]), list(p[n:])


def _padded(x, lo, hi, value=0.0): return _pad({'pads': [0, 0, *lo, 0, 0, *hi], 'value': value}, x) if any(lo) or any(hi) else x


@op('Conv')
def _conv(a, x, w, b=None):
    st, di, lo, hi = _window(a, x, w.shape[2:]); n = w.ndim - 2
    if lo != hi: x = _padded(x, lo, hi); lo = [0] * n
    return (F.conv1d, F.conv2d, F.conv3d)[n - 1](x, w, b, st, tuple(lo), di, a.get('group', 1))


@op('ConvTranspose')
def _conv_back(a, x, w, b=None):
    n = w.ndim - 2; st, di = tuple(a.get('strides', [1] * n)), tuple(a.get('dilations', [1] * n)); extra = a.get('output_padding', [0] * n); p = a.get('pads', [0] * 2 * n)
    if a.get('auto_pad', 'NOTSET') not in ('NOTSET', 'VALID') or a.get('output_shape'): raise NotImplementedError('ONNX ConvTranspose with auto_pad or output_shape')
    y = (F.conv_transpose1d, F.conv_transpose2d, F.conv_transpose3d)[n - 1](x, w, b, st, 0, 0, a.get('group', 1), di)
    lo, hi = p[:n], [q - e for q, e in zip(p[n:], extra)]
    if any(e > 0 for e in (-h for h in hi)):                   # the rows added at the end hold the bias, as nothing reaches them
        y = _padded(y, [0] * n, [max(0, -h) for h in hi]) if b is None else _padded(y - b.reshape((1, -1) + (1,) * n), [0] * n, [max(0, -h) for h in hi]) + b.reshape((1, -1) + (1,) * n)
    return y[(slice(None), slice(None), *(slice(l, s - max(0, h)) for l, h, s in zip(lo, hi, y.shape[2:])))]


def _pool(a, x, most):
    k = tuple(a['kernel_shape']); st, di, lo, hi = _window(a, x, k); n = len(k); size = [s + l + h for s, l, h in zip(x.shape[2:], lo, hi)]; fill = -math.inf if most else 0.0; more = [0] * n
    if a.get('ceil_mode'):
        for i in range(n):
            reach = (k[i] - 1) * di[i] + 1; m = -(-(size[i] - reach) // st[i])
            if m * st[i] >= size[i] - hi[i]: m -= 1              # a window may not start in the padding behind
            more[i] = max(0, m * st[i] + reach - size[i])
    if any(d != 1 for d in di) or n == 3 and not most:
        if not most: raise NotImplementedError('ONNX AveragePool with dilations or in three dimensions')
    y = _padded(x, lo, [h + m for h, m in zip(hi, more)], fill)
    if most: return (F.max_pool1d, F.max_pool2d, F.max_pool3d)[n - 1](y, k, st, 0, di)
    f = (F.avg_pool1d, F.avg_pool2d)[n - 1]; r = f(y, k, st)
    if not (any(more) or (any(lo) or any(hi)) and not a.get('count_include_pad')): return r
    one = vp.ones(1, 1, *x.shape[2:]); one = _padded(_padded(one, lo, hi, 1.0) if a.get('count_include_pad') else _padded(one, lo, hi), [0] * n, more)
    return r / f(one, k, st)


@op('MaxPool')
def _maxpool(a, x):
    if a['_outs'] > 1: raise NotImplementedError('ONNX MaxPool with positions')
    return _pool(a, x, True)


_OPS['AveragePool'] = lambda a, x: _pool(a, x, False)
_OPS['GlobalAveragePool'] = lambda a, x: vp.mean(x, tuple(range(2, x.ndim)), keepdim=True); _OPS['GlobalMaxPool'] = lambda a, x: vp.amax(x, tuple(range(2, x.ndim)), keepdim=True)


@op('BatchNormalization')
def _batch_norm(a, x, w, b, mean, var):
    if a.get('training_mode'): raise NotImplementedError('ONNX BatchNormalization in training mode')
    s = (1, -1) + (1,) * (x.ndim - 2); k = w / vp.sqrt(var + a.get('epsilon', 1e-5)); return x * k.reshape(s) + (b - mean * k).reshape(s)


@op('LayerNormalization')
def _layer_norm(a, x, w, b=None): ax = a.get('axis', -1) % x.ndim; s = tuple(x.shape[ax:]); return F.layer_norm(x, s, w.expand(*s).contiguous(), None if b is None else b.expand(*s).contiguous(), a.get('epsilon', 1e-5))


@op('InstanceNormalization')
def _instance_norm(a, x, w, b): return F.group_norm(x, x.shape[1], w, b, a.get('epsilon', 1e-5))


@op('GroupNormalization')
def _group_norm(a, x, w, b):
    if a['_opset'] < 21: w, b = (vp.repeat_interleave(t, x.shape[1] // a['num_groups'], 0) for t in (w, b))
    return F.group_norm(x, a['num_groups'], w, b, a.get('epsilon', 1e-5))


@op('Resize')
def _resize(a, x, roi=None, scales=None, sizes=None):
    mode, coord, near = a.get('mode', 'nearest'), a.get('coordinate_transformation_mode', 'half_pixel'), a.get('nearest_mode', 'round_prefer_floor')
    if coord == 'tf_crop_and_resize' or a.get('antialias') or a.get('axes') or a.get('keep_aspect_ratio_policy', 'stretch') != 'stretch': raise NotImplementedError('this form of ONNX Resize')
    if sizes is not None and sizes.numel(): new = _list(sizes); by = [m / n for m, n in zip(new, x.shape)]
    else: by = [float(v) for v in scales.tolist()]; new = [math.floor(n * s) for n, s in zip(x.shape, by)]
    cubic = a.get('cubic_coeff_a', -0.75)
    for ax, (n, m, s) in enumerate(zip(tuple(x.shape), new, by)):
        if n == m and s == 1: continue
        at = [{'half_pixel': (i + .5) / s - .5, 'pytorch_half_pixel': (i + .5) / s - .5 if m > 1 else 0.0, 'asymmetric': i / s, 'align_corners': i * (n - 1) / (m - 1) if m > 1 else 0.0}[coord] for i in range(m)]
        if mode == 'nearest':
            pick = {'floor': math.floor, 'ceil': math.ceil, 'round_prefer_floor': lambda v: math.ceil(v - .5), 'round_prefer_ceil': lambda v: math.floor(v + .5)}[near]
            x = vp.index_select(x, ax, vp.tensor([min(n - 1, max(0, pick(v))) for v in at], dtype='int64')); continue
        taps = []
        for v in at:
            f = math.floor(v); t = v - f
            if mode == 'linear': taps.append([(f, 1 - t), (f + 1, t)]); continue
            near1 = lambda d: ((cubic + 2) * d - (cubic + 3)) * d * d + 1; far = lambda d: ((cubic * d - 5 * cubic) * d + 8 * cubic) * d - 4 * cubic
            w = [(f - 1, far(1 + t)), (f, near1(t)), (f + 1, near1(1 - t)), (f + 2, far(2 - t))]
            if a.get('exclude_outside'): w = [(j, k if 0 <= j < n else 0.0) for j, k in w]; tot = sum(k for _, k in w); w = [(j, k / tot) for j, k in w]
            taps.append(w)
        shape = (m,) + (1,) * (x.ndim - ax - 1); r = None
        for q in range(len(taps[0])):
            part = vp.index_select(x, ax, vp.tensor([min(n - 1, max(0, t[q][0])) for t in taps], dtype='int64')) * vp.tensor([t[q][1] for t in taps], dtype=x.dtype).reshape(shape); r = part if r is None else r + part
        x = r
    return x


_ACT = {'Tanh': vp.tanh, 'Sigmoid': vp.sigmoid, 'Relu': vp.relu}


def _recurrent(kind):
    gates = {'LSTM': 4, 'GRU': 3, 'RNN': 1}[kind]; usual = {'LSTM': ['Sigmoid', 'Tanh', 'Tanh'], 'GRU': ['Sigmoid', 'Tanh'], 'RNN': ['Tanh']}[kind]

    def f(a, x, w, r, b=None, lens=None, h0=None, c0=None, peep=None):
        way = a.get('direction', 'forward'); dirs = 2 if way == 'bidirectional' else 1; acts = a.get('activations') or usual * dirs
        if a.get('layout') or a.get('clip') or peep is not None or a.get('input_forget') or any(v not in _ACT for v in acts) or lens is not None and any(n != x.shape[0] for n in _list(lens)):
            raise NotImplementedError(f'this form of ONNX {kind}')
        T, N = x.shape[:2]; H = a['hidden_size']; ys, hs, cs = [], [], []
        for d in range(dirs):
            back = way == 'reverse' or d == 1; act = [_ACT[v] for v in acts[d * len(usual):(d + 1) * len(usual)]]; W, R = w[d].t(), r[d].t()
            Wb = Rb = vp.zeros(gates * H)
            if b is not None: Wb, Rb = b[d][:gates * H], b[d][gates * H:]
            h = vp.zeros(N, H, dtype=x.dtype) if h0 is None else h0[d]; c = vp.zeros(N, H, dtype=x.dtype) if c0 is None else c0[d]; out = [None] * T; whole = x @ W + Wb
            for t in range(T - 1, -1, -1) if back else range(T):
                if kind == 'GRU':
                    z = [whole[t][:, i * H:(i + 1) * H] for i in range(3)]; q = h @ R + Rb; u, s = act[0](z[0] + q[:, :H]), act[0](z[1] + q[:, H:2 * H])
                    n = act[1](z[2] + (s * q[:, 2 * H:] if a.get('linear_before_reset') else (s * h) @ R[:, 2 * H:] + Rb[2 * H:])); h = (1.0 - u) * n + u * h
                else:
                    z = whole[t] + h @ R + Rb
                    if kind == 'RNN': h = act[0](z)
                    else: i, o, g, n = (z[:, j * H:(j + 1) * H] for j in range(4)); c = act[0](g) * c + act[0](i) * act[1](n); h = act[0](o) * act[2](c)
                out[t] = h
            ys.append(vp.stack(out, 0) if T else vp.zeros(0, N, H)); hs.append(h); cs.append(c)
        return (vp.stack(ys, 1), vp.stack(hs, 0)) + ((vp.stack(cs, 0),) if kind == 'LSTM' else ())
    return f


for _n in ('LSTM', 'GRU', 'RNN'): _OPS[_n] = _recurrent(_n)


# graphs inside graphs
@op('If')
def _if(a, env, opset, c): return a['then_branch' if c.item() else 'else_branch'].run({}, env, opset)


@op('Loop')
def _loop(a, env, opset, most=None, go=None, *state):
    g, state, rows = a['body'], list(state), None; i = 0; go = True if go is None else bool(go.item()); most = None if most is None else int(most.item())
    while go and (most is None or i < most):
        out = g.run(dict(zip([p.name for p in g.inputs], [vp.tensor(i, dtype='int64'), vp.tensor(True), *state])), env, opset); go = bool(out[0].item()); k = len(state); state = out[1:1 + k]
        rows = rows or [[] for _ in out[1 + k:]]; i += 1
        for l, v in zip(rows, out[1 + k:]): l.append(v)
    if rows is None and len(g.outputs) > 1 + len(state): raise NotImplementedError('an ONNX Loop with collected results that never ran')
    return [*state, *(vp.stack(l, 0) for l in rows or ())]


@op('Scan')
def _scan(a, env, opset, *x):
    g, m = a['body'], a['num_scan_inputs']; k = len(x) - m; state, xs = list(x[:k]), x[k:]; outs = len(g.outputs) - k; names = [p.name for p in g.inputs]
    ia, oa, idir, odir = (a.get(n, [0] * q) for n, q in (('scan_input_axes', m), ('scan_output_axes', outs), ('scan_input_directions', m), ('scan_output_directions', outs)))
    T = xs[0].shape[ia[0]]; rows = [[] for _ in range(outs)]
    if not T: raise NotImplementedError('an ONNX Scan over nothing')
    for t in range(T):
        r = g.run(dict(zip(names, [*state, *(vp.select(v, ax, T - 1 - t if d else t) for v, ax, d in zip(xs, ia, idir))])), env, opset); state = r[:k]
        for l, v in zip(rows, r[k:]): l.append(v)
    return [*state, *(vp.stack(l[::-1] if d else l, ax) for l, ax, d in zip(rows, oa, odir))]


# ── sessions ────────────────────────────────────────────────────

def _out(v):
    """A result as arrays: a sequence gives a list, an empty optional gives None"""
    if isinstance(v, list): return [_out(x) for x in v]
    return vnp.asarray(v._cpu_data()) if hasattr(v, '_cpu_data') else None


from vectorphile.onnx import _ops_more        # noqa: E402,F401  (registers more operators)


class InferenceSession:
    """A loaded model. path_or_bytes: the .onnx file or its contents. The other arguments of onnxruntime are accepted and not needed."""

    def __init__(self, path_or_bytes, sess_options=None, providers=None, **kw):
        if isinstance(path_or_bytes, (bytes, bytearray, memoryview)): b, folder = memoryview(path_or_bytes), ''
        else:
            folder = os.path.dirname(os.path.abspath(path_or_bytes))
            with open(path_or_bytes, 'rb') as f: b = memoryview(f.read())
        graph, self.opset, self.producer = None, 0, ''
        for k, v in _fields(b):
            if k == 7: graph = v
            elif k == 2 and not isinstance(v, int): self.producer = _text(v)
            elif k == 8 and not isinstance(v, int):
                e = dict(_fields(v))
                if _text(e.get(1, b'')) in ('', 'ai.onnx'): self.opset = e.get(2, 0)
        if graph is None: raise ValueError('this is not an ONNX model')
        self._graph = _Graph(graph, folder)
        missing = sorted(set(self._graph.operators()) - set(_OPS))
        if missing: raise NotImplementedError(f'vectorphile cannot run these ONNX operators yet: {", ".join(missing)}')

    def get_inputs(self): return list(self._graph.inputs)
    def get_outputs(self): return list(self._graph.outputs)
    def get_providers(self): return ['CPUExecutionProvider']

    def run(self, output_names, input_feed, run_options=None):
        """The outputs with these names (all for None) as arrays, for inputs given by name"""
        g, feeds = self._graph, {}; known = {a.name: a for a in g.inputs}
        for n in input_feed:
            if n not in known and n not in g.constants: raise ValueError(f'the model has no input {n!r}; it has {list(known)}')
        for n, arg in known.items():
            if n not in input_feed: raise ValueError(f'the input {n!r} is missing')
            v = input_feed[n]; t = v.detach() if isinstance(v, vp.Tensor) else vp.tensor(vnp.asarray(v)); want = {'float': 'float32', 'double': 'float64'}.get(arg.type[7:-1], arg.type[7:-1])
            if str(t.dtype).replace('vectorphile.', '') != want: raise TypeError(f'the input {n!r} must be {want}, not {t.dtype}')
            if arg.shape is not None and (len(arg.shape) != t.ndim or any(isinstance(s, int) and s != m for s, m in zip(arg.shape, t.shape))): raise ValueError(f'the input {n!r} has the shape {tuple(t.shape)}, the model expects {arg.shape}')
            feeds[n] = t
        for n in set(input_feed) - set(known): feeds[n] = vp.tensor(vnp.asarray(input_feed[n]))
        if output_names is not None:
            for n in output_names:
                if n not in {o.name for o in g.outputs}: raise ValueError(f'the model has no output {n!r}')
        with vp.no_grad(): r = dict(zip([o.name for o in g.outputs], g.run(feeds, {}, self.opset)))
        return [_out(r[n]) for n in (output_names or [o.name for o in g.outputs])]
