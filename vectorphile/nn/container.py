"""Containers: ModuleList, ModuleDict, ParameterList, ParameterDict. What they hold is registered under its index or key."""
from __future__ import annotations
from vectorphile.nn.module import Module
from vectorphile.core.tensor import Tensor


class _Held(Module):
    """Common to all containers: _held is the name of the table (_modules or _parameters) with the contents."""
    _held = '_modules'

    @property
    def _items(self): return getattr(self, self._held)

    def __len__(self): return len(self._items)

    def forward(self, *args, **kwargs):
        raise NotImplementedError(f'{type(self).__name__} has no forward: call what it holds')

    def __repr__(self):
        show = (lambda v: f'Tensor{tuple(v.shape)}') if self._held == '_parameters' else repr
        return f'{type(self).__name__}(\n' + '\n'.join(f'  ({k}): {show(v)}' for k, v in self._items.items()) + '\n)'


class _List(_Held):
    def __init__(self, items=None):
        super().__init__(); self.extend(items or ())

    def _put(self, items):
        table = self._items; table.clear(); table.update((str(i), v) for i, v in enumerate(items))

    def append(self, item):
        self._items[str(len(self))] = item; return self

    def extend(self, items):
        for v in items: self.append(v)
        return self

    def insert(self, index: int, item):
        v = list(self); v.insert(index, item); self._put(v)

    def __getitem__(self, i):
        v = list(self._items.values()); return type(self)(v[i]) if isinstance(i, slice) else v[i]

    def __setitem__(self, i, item):
        v = list(self); v[i] = item; self._put(v)

    def __delitem__(self, i):
        v = list(self); del v[i]; self._put(v)

    def __iter__(self): return iter(list(self._items.values()))


class _Dict(_Held):
    def __init__(self, items=None):
        super().__init__(); self.update(items or {})

    def update(self, items):
        for k, v in items.items() if hasattr(items, 'items') else items: self[k] = v

    def __setitem__(self, key: str, item): self._items[key] = item

    def __getitem__(self, key: str): return self._items[key]

    def __delitem__(self, key: str): del self._items[key]

    def __contains__(self, key): return key in self._items

    def __iter__(self): return iter(self._items)

    def pop(self, key: str): return self._items.pop(key)

    def keys(self): return self._items.keys()

    def values(self): return self._items.values()

    def items(self): return self._items.items()


class ModuleList(_List): pass


class ModuleDict(_Dict): pass


class ParameterList(_List): _held = '_parameters'


class ParameterDict(_Dict): _held = '_parameters'
