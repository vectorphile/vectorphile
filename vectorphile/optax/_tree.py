"""Pytrees: nested dicts, lists, tuples and named tuples whose leaves are arrays.

Optax describes every optimizer as a function over such trees, so this module
is the ground the rest of the package stands on.  The rules are those of JAX:
a plain ``dict`` is visited in sorted key order, an ``OrderedDict`` in its own
order, ``None`` is an empty subtree, and a named tuple with no fields is an
empty subtree too (that is how a masked-out parameter disappears).

A leaf may be a vectorphile array, a Python number, or a vectorphile ``Tensor``.
Tensors are unwrapped to their arrays on the way in, so the optimizer math is
always done on plain arrays.
"""
from __future__ import annotations

import collections
import functools

from vectorphile import numpy as np
from vectorphile._core.ndarray import NDArray as _ND
from vectorphile.core.tensor import Tensor as _Tensor


class _Leaf:
    __slots__ = ()

    def __repr__(self):
        return '*'


LEAF = _Leaf()
_NO = object()


class ParamsPlaceholder:
    """Stands where the parameters would be, to find which parts of a state mirror them"""
    __slots__ = ()

    def __repr__(self):
        return 'ParamsPlaceholder()'


class DictKey:
    __slots__ = ('key',)

    def __init__(self, key): self.key = key
    def __repr__(self): return 'DictKey(key=%r)' % (self.key,)
    def __str__(self): return '[%r]' % (self.key,)
    def __eq__(self, o): return type(o) is DictKey and o.key == self.key
    def __hash__(self): return hash(('d', self.key))


class SequenceKey:
    __slots__ = ('idx',)

    def __init__(self, idx): self.idx = idx
    def __repr__(self): return 'SequenceKey(idx=%r)' % (self.idx,)
    def __str__(self): return '[%r]' % (self.idx,)
    def __eq__(self, o): return type(o) is SequenceKey and o.idx == self.idx
    def __hash__(self): return hash(('s', self.idx))


class GetAttrKey:
    __slots__ = ('name',)

    def __init__(self, name): self.name = name
    def __repr__(self): return 'GetAttrKey(name=%r)' % (self.name,)
    def __str__(self): return '.%s' % (self.name,)
    def __eq__(self, o): return type(o) is GetAttrKey and o.name == self.name
    def __hash__(self): return hash(('a', self.name))


def unwrap(x):
    """The array inside a Tensor; anything else as it is"""
    return x._data if type(x) is _Tensor else x


def _kind(t):
    """0 leaf, 1 dict, 2 list, 3 tuple, 4 named tuple, 5 empty"""
    tp = type(t)
    if tp is _ND or tp is float or tp is int or tp is bool: return 0
    if tp is dict: return 1
    if tp is tuple: return 3
    if tp is list: return 2
    if t is None or tp is ParamsPlaceholder: return 5
    if isinstance(t, tuple): return 4 if hasattr(t, '_fields') else 3
    if isinstance(t, dict): return 1
    if isinstance(t, list): return 2
    return 0


def keys_of(d):
    if isinstance(d, collections.OrderedDict): return list(d)
    try: return sorted(d)
    except TypeError: return list(d)


def _dict_like(d, pairs):
    if type(d) is dict: return dict(pairs)
    if isinstance(d, collections.defaultdict): return collections.defaultdict(d.default_factory, pairs)
    return type(d)(pairs)


def _seq_check(tree, rest):
    n = len(tree)
    for r in rest:
        if not isinstance(r, (list, tuple)) or len(r) != n:
            raise ValueError('The trees do not have the same structure: expected a sequence of %d items, found %r' % (n, r))


def tree_map(f, tree, *rest, is_leaf=None):
    """Apply ``f`` to every leaf of ``tree`` (and the matching parts of ``rest``)"""
    if is_leaf is not None and is_leaf(tree):
        return f(tree, *rest)
    k = _kind(tree)
    if k == 0:
        if rest: return f(unwrap(tree), *[unwrap(r) for r in rest])
        return f(unwrap(tree))
    if k == 5: return tree
    if k == 1:
        for r in rest:
            if not isinstance(r, dict) or len(r) != len(tree):
                raise ValueError('The trees do not have the same structure: expected a dict with keys %r, found %r' % (keys_of(tree), r))
        return _dict_like(tree, [(key, tree_map(f, tree[key], *[r[key] for r in rest], is_leaf=is_leaf)) for key in keys_of(tree)])
    _seq_check(tree, rest)
    if rest: out = [tree_map(f, c, *[r[i] for r in rest], is_leaf=is_leaf) for i, c in enumerate(tree)]
    else: out = [tree_map(f, c, is_leaf=is_leaf) for c in tree]
    if k == 2: return out if type(tree) is list else type(tree)(out)
    if k == 3: return tuple(out) if type(tree) is tuple else type(tree)(out)
    return type(tree)(*out)


def tree_leaves(tree, is_leaf=None):
    out = []
    _leaves(tree, is_leaf, out)
    return out


def _leaves(tree, is_leaf, out):
    if is_leaf is not None and is_leaf(tree):
        out.append(tree); return
    k = _kind(tree)
    if k == 0: out.append(unwrap(tree))
    elif k == 5: return
    elif k == 1:
        for key in keys_of(tree): _leaves(tree[key], is_leaf, out)
    else:
        for c in tree: _leaves(c, is_leaf, out)


def tree_leaves_with_path(tree, is_leaf=None):
    out = []
    _paths(tree, is_leaf, (), out)
    return out


def _paths(tree, is_leaf, path, out):
    if is_leaf is not None and is_leaf(tree):
        out.append((path, tree)); return
    k = _kind(tree)
    if k == 0: out.append((path, unwrap(tree)))
    elif k == 5: return
    elif k == 1:
        for key in keys_of(tree): _paths(tree[key], is_leaf, path + (DictKey(key),), out)
    elif k == 4:
        for name in tree._fields: _paths(getattr(tree, name), is_leaf, path + (GetAttrKey(name),), out)
    else:
        for i, c in enumerate(tree): _paths(c, is_leaf, path + (SequenceKey(i),), out)


class TreeDef:
    """The shape of a tree with its leaves taken out"""
    __slots__ = ('skeleton', 'num_leaves')

    def __init__(self, skeleton, num_leaves):
        self.skeleton = skeleton; self.num_leaves = num_leaves

    def unflatten(self, leaves):
        it = iter(leaves)
        out = _fill(self.skeleton, it)
        for _ in it: raise ValueError('Too many leaves for this tree: expected %d' % self.num_leaves)
        return out

    def __eq__(self, other):
        return isinstance(other, TreeDef) and _same(self.skeleton, other.skeleton)

    def __ne__(self, other): return not self.__eq__(other)
    def __hash__(self): return hash(self.num_leaves)
    def __repr__(self): return 'TreeDef(%r)' % (self.skeleton,)


def _fill(sk, it):
    if sk is LEAF:
        try: return next(it)
        except StopIteration: raise ValueError('Too few leaves for this tree') from None
    k = _kind(sk)
    if k == 0 or k == 5: return sk
    if k == 1: return _dict_like(sk, [(key, _fill(sk[key], it)) for key in keys_of(sk)])
    out = [_fill(c, it) for c in sk]
    if k == 2: return out if type(sk) is list else type(sk)(out)
    if k == 3: return tuple(out) if type(sk) is tuple else type(sk)(out)
    return type(sk)(*out)


def _same(a, b):
    if a is LEAF or b is LEAF: return a is b
    if type(a) is not type(b): return False
    k = _kind(a)
    if k == 5: return True
    if k == 0: return True
    if k == 1: return keys_of(a) == keys_of(b) and all(_same(a[key], b[key]) for key in a)
    return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))


def tree_flatten(tree, is_leaf=None):
    leaves = tree_leaves(tree, is_leaf)
    if is_leaf is None: sk = tree_map(lambda _: LEAF, tree)
    else: sk = tree_map(lambda _: LEAF, tree, is_leaf=is_leaf)
    return leaves, TreeDef(sk, len(leaves))


def tree_structure(tree, is_leaf=None):
    return tree_flatten(tree, is_leaf)[1]


def tree_unflatten(treedef, leaves):
    return treedef.unflatten(leaves)


def tree_reduce(f, tree, initializer=_NO, is_leaf=None):
    leaves = tree_leaves(tree, is_leaf)
    if initializer is _NO: return functools.reduce(f, leaves)
    return functools.reduce(f, leaves, initializer)


def tree_all(tree):
    return all(tree_leaves(tree))


# ---------------------------------------------------------------------------
# Leaf helpers
# ---------------------------------------------------------------------------

def is_none(x):
    return x is None


def scalar(x):
    """A zero-dimensional array as a Python number, so that it cannot widen what it multiplies"""
    if type(x) is _ND and x.shape == ():
        return x.item()
    return x


def abs_sq(x):
    """|x|^2, real for a complex input"""
    tp = type(x)
    if tp is _ND or tp is float or tp is int: return x * x
    if np.iscomplexobj(x): return (np.conj(x) * x).real
    return x * x


def dtype_of(x):
    d = getattr(x, 'dtype', None)
    if d is not None: return d
    if isinstance(x, bool): return np.dtype('bool')
    if isinstance(x, int): return np.dtype('int64')
    if isinstance(x, complex): return np.dtype('complex128')
    return np.dtype('float64')


def cast(x, dtype):
    if dtype is None: return x
    if hasattr(x, 'astype'):
        return x if x.dtype == dtype else x.astype(dtype)
    return np.asarray(x, dtype=dtype)


def safe_increment(count):
    """Add one to a step counter, stopping at the largest value its type can hold"""
    if type(count) is int:
        return count + 1 if count < 2147483647 else count
    if type(count) is float:
        return count + 1.0
    arr = np.asarray(count)
    kind = arr.dtype.kind if hasattr(arr.dtype, 'kind') else 'f'
    if kind in 'iu': top = np.iinfo(arr.dtype).max
    elif kind == 'f': top = np.finfo(arr.dtype).max
    else:
        raise ValueError('Cannot safely increment count with dtype %s, valid dtypes are subdtypes of "jnp.integer" or "jnp.floating".' % (arr.dtype,))
    return np.where(arr < top, arr + 1, top).astype(arr.dtype)


# ---------------------------------------------------------------------------
# Tree arithmetic (optax.tree / optax.tree_utils)
# ---------------------------------------------------------------------------

def tree_add(tree_x, tree_y, *other_trees):
    return tree_map(lambda *leaves: sum(leaves[1:], leaves[0]), tree_x, tree_y, *other_trees)


def tree_sub(tree_x, tree_y):
    return tree_map(lambda x, y: x - y, tree_x, tree_y)


def tree_mul(tree_x, tree_y):
    return tree_map(lambda x, y: x * y, tree_x, tree_y)


def tree_div(tree_x, tree_y):
    return tree_map(lambda x, y: x / y, tree_x, tree_y)


def tree_scale(scalar_, tree):
    s = scalar(scalar_)
    return tree_map(lambda x: s * x, tree)


def tree_add_scale(tree_x, scalar_, tree_y):
    s = scalar(scalar_)
    return tree_map(lambda x, y: None if x is None else x + s * y, tree_x, tree_y, is_leaf=is_none)


def _vdot(a, b):
    a = np.asarray(a); b = np.asarray(b)
    if a.shape != b.shape:
        raise AssertionError('vdot needs two arrays of one shape, got %r and %r' % (a.shape, b.shape))
    return np.vdot(a, b)


def tree_vdot(tree_x, tree_y):
    return tree_sum(tree_map(_vdot, tree_x, tree_y))


def tree_sum(tree, associative_reduction=False):
    sums = tree_leaves(tree_map(np.sum, tree))
    if not associative_reduction:
        total = 0
        for s in sums: total = total + s
        return total
    if not sums: return 0
    while len(sums) > 1:
        nxt = [sums[i] + sums[i + 1] for i in range(0, len(sums) - 1, 2)]
        if len(sums) % 2: nxt.append(sums[-1])
        sums = nxt
    return sums[0]


def tree_max(tree):
    out = -float('inf')
    for leaf in tree_leaves(tree):
        if np.size(leaf): out = max(out, np.max(leaf))
    return out


def tree_min(tree):
    out = float('inf')
    for leaf in tree_leaves(tree):
        if np.size(leaf): out = min(out, np.min(leaf))
    return out


def tree_size(tree):
    return sum(int(np.size(leaf)) for leaf in tree_leaves(tree))


def tree_conj(tree):
    return tree_map(np.conj, tree)


def tree_real(tree):
    return tree_map(np.real, tree)


def tree_norm(tree, ord=None, squared=False):     # noqa: A002  (optax's own argument name)
    if ord is None or ord == 2:
        sq = tree_sum(tree_map(abs_sq, tree))
        return sq if squared else np.sqrt(sq)
    if ord == 1:
        ret = tree_sum(tree_map(np.abs, tree))
    elif ord == float('inf') or ord in ('inf', 'infinity'):
        ret = tree_max(tree_map(np.abs, tree))
    else:
        raise ValueError('Unsupported ord: %s' % (ord,))
    return ret * ret if squared else ret


def tree_batch_shape(tree, shape=()):
    return tree_map(lambda x: np.broadcast_to(x, tuple(shape) + tuple(np.shape(x))), tree)


def tree_zeros_like(tree, dtype=None):
    if dtype is None: return tree_map(_zeros, tree)
    return tree_map(lambda x: np.zeros(np.shape(x), dtype=dtype), tree)


def _zeros(x):
    if type(x) is _ND: return np.zeros(x.shape, dtype=x.dtype)
    return np.zeros_like(np.asarray(x))


def tree_ones_like(tree, dtype=None):
    return tree_map(lambda x: np.ones(np.shape(x), dtype=dtype or dtype_of(x)), tree)


def tree_full_like(tree, fill_value, dtype=None):
    return tree_map(lambda x: np.full(np.shape(x), fill_value, dtype=dtype or dtype_of(x)), tree)


def tree_clip(tree, min_value=None, max_value=None):
    return tree_map(lambda g: np.clip(g, min_value, max_value), tree)


def tree_update_moment(updates, moments, decay, order):
    d = scalar(decay)
    if order == 1:
        return tree_map(lambda g, t: (1 - d) * g + d * t if g is not None else None, updates, moments, is_leaf=is_none)
    if order == 2:
        return tree_map(lambda g, t: (1 - d) * (g * g) + d * t if g is not None else None, updates, moments, is_leaf=is_none)
    return tree_map(lambda g, t: (1 - d) * g ** order + d * t if g is not None else None, updates, moments, is_leaf=is_none)


def tree_update_infinity_moment(updates, moments, decay, eps):
    d = scalar(decay)
    return tree_map(lambda g, t: np.maximum(np.abs(g) + eps, d * t) if g is not None else g, updates, moments, is_leaf=is_none)


def tree_update_moment_per_elem_norm(updates, moments, decay, order):
    d = scalar(decay)

    def orderth_norm(g):
        if not np.iscomplexobj(g):
            return g * g if order == 2 else g ** order
        half = order / 2
        if float(half).is_integer(): half = int(half)
        return abs_sq(g) ** half

    return tree_map(lambda g, t: (1 - d) * orderth_norm(g) + d * t if g is not None else None, updates, moments, is_leaf=is_none)


def tree_bias_correction(moment, decay, count):
    bc = 1 - scalar(decay) ** scalar(count)
    return tree_map(lambda t: t / bc, moment)


def tree_where(condition, tree_x, tree_y):
    c = scalar(condition)
    if isinstance(c, (bool, int, float)) or type(c).__name__ == 'bool_':
        return tree_map(lambda x, y: x, tree_x, tree_y) if c else tree_map(lambda x, y: y, tree_x, tree_y)
    return tree_map(lambda x, y: np.where(c, x, y), tree_x, tree_y)


def tree_allclose(a, b, rtol=1e-05, atol=1e-08, equal_nan=False):
    flags = tree_leaves(tree_map(lambda x, y: bool(np.allclose(x, y, rtol=rtol, atol=atol, equal_nan=equal_nan)), a, b))
    return all(flags)


def tree_cast(tree, dtype):
    if dtype is None: return tree
    return tree_map(lambda t: cast(t, dtype), tree)


def tree_cast_like(tree, other_tree):
    return tree_map(lambda t, o: cast(t, o.dtype) if hasattr(o, 'dtype') else t, tree, other_tree)


def _lower_dtype(d1, d2):
    p = np.promote_types(d1, d2)
    if p == d1: return d2
    if p == d2: return d1
    raise ValueError('Cannot compare dtype of dtype1=%r and dtype2=%r. Neither %s nor %s can be promoted to the other.' % (d1, d2, d1, d2))


def _higher_dtype(d1, d2):
    return d2 if _lower_dtype(d1, d2) == d1 else d1


def tree_dtype(tree, mixed_dtype_handler=None):
    leaves = tree_leaves(tree)
    if not leaves: return np.dtype('float32')
    dtypes = [dtype_of(x) for x in leaves]
    if mixed_dtype_handler is None:
        first = dtypes[0]
        bad = ['Expected dtype=%r for %s but got %s.' % (first, ''.join(str(k) for k in path), dtype_of(x))
               for path, x in tree_leaves_with_path(tree) if dtype_of(x) != first]
        if bad: raise ValueError('\n'.join(bad))
        return first
    if mixed_dtype_handler == 'promote': return functools.reduce(np.promote_types, dtypes)
    if mixed_dtype_handler == 'highest': return functools.reduce(_higher_dtype, dtypes)
    if mixed_dtype_handler == 'lowest': return functools.reduce(_lower_dtype, dtypes)
    raise ValueError('Invalid value for mixed_dtype_handler=%r, possible values are: None, "promote", "highest", "lowest".' % (mixed_dtype_handler,))


# ---------------------------------------------------------------------------
# Random keys.  A key is a tuple of whole numbers; splitting it never changes it.
# ---------------------------------------------------------------------------

def canonicalize_key(key):
    if isinstance(key, tuple): return tuple(int(k) for k in key)
    if hasattr(key, 'tolist'):
        v = key.tolist()
        return tuple(int(k) for k in v) if isinstance(v, list) else (int(v),)
    if isinstance(key, list): return tuple(int(k) for k in key)
    return (int(key),)


def split_key(key, num=2):
    words = np.random.SeedSequence(list(canonicalize_key(key))).generate_state(2 * num)
    words = [int(w) for w in (words.tolist() if hasattr(words, 'tolist') else words)]
    return [(words[2 * i], words[2 * i + 1]) for i in range(num)]


def _generator(key):
    return np.random.Generator(np.random.PCG64(list(canonicalize_key(key))))


def normal(key, shape=(), dtype=None):
    out = _generator(key).standard_normal(tuple(shape) if shape else None)
    return cast(np.asarray(out), dtype) if dtype is not None else out


def uniform(key, shape=(), dtype=None, minval=0.0, maxval=1.0):
    out = _generator(key).random(tuple(shape) if shape else None) * (maxval - minval) + minval
    return cast(np.asarray(out), dtype) if dtype is not None else out


def rademacher(key, shape=(), dtype=None):
    out = _generator(key).integers(0, 2, tuple(shape) if shape else None) * 2 - 1
    return cast(np.asarray(out), dtype or 'float64')


def tree_split_key_like(rng_key, target_tree):
    leaves, treedef = tree_flatten(target_tree)
    return treedef.unflatten(split_key(rng_key, len(leaves)))


def tree_random_like(rng_key, target_tree, sampler=normal, dtype=None):
    leaves, treedef = tree_flatten(target_tree)
    keys = split_key(rng_key, len(leaves))
    return treedef.unflatten([sampler(k, np.shape(leaf), dtype or dtype_of(leaf)) for leaf, k in zip(leaves, keys)])


# ---------------------------------------------------------------------------
# Looking values up in an optimizer state by name
# ---------------------------------------------------------------------------

class NamedTupleKey:
    """The path step into a field of a named tuple"""
    __slots__ = ('tuple_name', 'name')

    def __init__(self, tuple_name, name):
        object.__setattr__(self, 'tuple_name', tuple_name); object.__setattr__(self, 'name', name)

    def __setattr__(self, k, v): raise AttributeError('NamedTupleKey is read-only')
    def __str__(self): return '%s.%s' % (self.tuple_name, self.name)
    def __repr__(self): return 'NamedTupleKey(tuple_name=%r, name=%r)' % (self.tuple_name, self.name)
    def __eq__(self, o): return type(o) is NamedTupleKey and (o.tuple_name, o.name) == (self.tuple_name, self.name)
    def __hash__(self): return hash((self.tuple_name, self.name))


def _is_named_tuple(x):
    return isinstance(x, tuple) and hasattr(x, '_fields')


def _node_has_keys(node, keys):
    if _is_named_tuple(node) and (any(key in node._fields for key in keys) or type(node).__name__ in keys): return True
    return isinstance(node, dict) and any(key in node for key in keys)


def _named_paths(tree, is_leaf=None):
    stop = is_leaf if is_leaf else (lambda _: False)
    out = []
    for path, node in tree_leaves_with_path(tree, is_leaf=lambda x: stop(x) or _is_named_tuple(x)):
        if stop(node) or not _is_named_tuple(node):
            out.append((path, node))
        else:
            for field in node._fields:
                out += [(path + (NamedTupleKey(type(node).__name__, field),) + p, v) for p, v in _named_paths(getattr(node, field), is_leaf)]
    return out


def _children_with_path(path, node):
    if _is_named_tuple(node): return [(path + (NamedTupleKey(type(node).__name__, f),), getattr(node, f)) for f in node._fields]
    if isinstance(node, dict): return [(path + (DictKey(k),), v) for k, v in node.items()]
    raise ValueError('Subtree must be a dict or a NamedTuple. Got %s' % (type(node),))


def _flatten_to_key(path, node, key):
    if _is_named_tuple(node):
        if key == type(node).__name__: return (path, node)
        return (path + (NamedTupleKey(type(node).__name__, key),), getattr(node, key))
    if isinstance(node, dict) and key in node: return (path + (DictKey(key),), node[key])
    return (path, node)


def _get_all(tree, key):
    has_key = lambda node: _node_has_keys(node, (key,))      # noqa: E731
    subtrees = [(p, s) for p, s in _named_paths(tree, is_leaf=has_key) if has_key(s)]
    found = [_flatten_to_key(p, s, key) for p, s in subtrees]
    for path, subtree in subtrees:
        for cpath, child in _children_with_path(path, subtree):
            found += [(cpath + p, v) for p, v in _get_all(child, key)]
    return found


def tree_get_all_with_path(tree, key, filtering=None):
    found = _get_all(tree, key)
    if filtering: found = [(p, v) for p, v in found if filtering(p, v)]
    return found


def tree_get(tree, key, default=None, filtering=None):
    found = tree_get_all_with_path(tree, key, filtering=filtering)
    if len(found) > 1: raise KeyError("Found multiple values for '%s' in %s." % (key, tree))
    return found[0][1] if found else default


def _key_name(k):
    if isinstance(k, NamedTupleKey): return k.name
    if isinstance(k, DictKey):
        if isinstance(k.key, (str, int)): return k.key
        raise KeyError('Hashable keys not supported')
    if isinstance(k, GetAttrKey): return k.name
    if isinstance(k, SequenceKey): return k.idx
    raise KeyError("Tree key '%s' of type '%s' not valid." % (k, type(k)))


def tree_set(tree, filtering=None, /, **kwargs):
    for key in kwargs:
        if not tree_get_all_with_path(tree, key, filtering):
            if filtering: raise KeyError("Found no values matching '%s' given the filtering operation in %s" % (key, tree))
            raise KeyError("Found no values matching '%s' in %s" % (key, tree))
    names = tuple(kwargs)
    has_any = lambda node: _node_has_keys(node, names)       # noqa: E731

    def replace(path, node):
        if not has_any(node): return node
        if _is_named_tuple(node) and type(node).__name__ in kwargs and (filtering is None or filtering(path, node)):
            return kwargs[type(node).__name__]
        new = {}
        for cpath, child in _children_with_path(path, node):
            k = _key_name(cpath[-1])
            if k in kwargs and (filtering is None or filtering(cpath, child)): new[k] = kwargs[k]
            elif isinstance(child, (dict, list, tuple)): new[k] = replace(cpath, child)
            else: new[k] = child
        return node._replace(**new) if _is_named_tuple(node) else new

    treedef = tree_structure(tree, is_leaf=has_any)
    return treedef.unflatten([replace(p, n) for p, n in _named_paths(tree, is_leaf=has_any)])


def tree_map_params(initable, f, state, /, *rest, transform_non_params=None, is_leaf=None):
    placeholder = ParamsPlaceholder()
    init = initable.init if hasattr(initable, 'init') else initable
    marked = init(placeholder)

    def one(maybe_placeholder, value):
        if isinstance(maybe_placeholder, ParamsPlaceholder):
            return tree_map(f, value, *rest, is_leaf=is_leaf)
        return transform_non_params(value) if transform_non_params is not None else value

    return tree_map(one, marked, state, is_leaf=lambda v: isinstance(v, ParamsPlaceholder))
