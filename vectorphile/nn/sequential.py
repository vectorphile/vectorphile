"""Sequential container."""
from collections import OrderedDict
from vectorphile.nn.module import Module
from vectorphile.core.tensor import Tensor


class Sequential(Module):
    def __init__(self, *args):
        super().__init__()
        if len(args) == 1 and isinstance(args[0], OrderedDict):
            for key, module in args[0].items():
                self._modules[key] = module
                setattr(self, key, module)
        else:
            for i, module in enumerate(args):
                self._modules[str(i)] = module
                object.__setattr__(self, str(i), module)

    def forward(self, x: Tensor) -> Tensor:
        for module in self._modules.values(): x = module(x)
        return x

    def append(self, module: Module) -> 'Sequential':
        self.add_module(str(len(self._modules)), module)
        return self

    def _renumber(self, mods):
        for k in list(self._modules): self.__dict__.pop(k, None)
        self._modules.clear()
        for i, m in enumerate(mods): self.add_module(str(i), m)

    def extend(self, modules) -> 'Sequential':
        for m in modules: self.append(m)
        return self

    def insert(self, index: int, module: Module) -> 'Sequential':
        mods = list(self._modules.values()); mods.insert(index, module); self._renumber(mods); return self

    def pop(self, index=-1):
        mods = list(self._modules.values()); m = mods.pop(index); self._renumber(mods); return m

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            keys = list(self._modules.keys())[idx]
            return Sequential(OrderedDict((k, self._modules[k]) for k in keys))
        return list(self._modules.values())[idx]

    def __setitem__(self, idx, module):
        key = list(self._modules.keys())[idx]
        self.add_module(key, module)

    def __delitem__(self, idx):
        keys = list(self._modules.keys())
        for k in (keys[idx] if isinstance(idx, slice) else [keys[idx]]):
            del self._modules[k]; self.__dict__.pop(k, None)
        if all(k.isdigit() for k in self._modules): self._renumber(list(self._modules.values()))

    def __add__(self, other):
        return Sequential(*self, *other)

    def __len__(self):
        return len(self._modules)

    def __iter__(self):
        return iter(self._modules.values())

    def __repr__(self):
        lines = ['Sequential(']
        for i, (name, m) in enumerate(self._modules.items()):
            lines.append(f'  ({name}): {repr(m)}')
        lines.append(')')
        return '\n'.join(lines)
