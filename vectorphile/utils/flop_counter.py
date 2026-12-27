"""Counts the floating-point operations of a forward (or backward) pass, as torch.utils.flop_counter.FlopCounterMode does.

    from vectorphile.utils.flop_counter import FlopCounterMode
    with FlopCounterMode(model) as fc:
        model(x)
    fc.get_total_flops()          # all operations
    fc.get_flop_counts()          # {'Global': {...}, 'layer1': {...}, ...} per module, when a module is given

A multiply-add counts as two operations. Matrix products, linear layers, convolutions (also transposed) and attention
are counted, which is what dominates a network's cost; elementwise work is left out, as torch does. Only operations of the
thread that opened the counter are counted, so a model training in another thread does not disturb it."""
from collections import defaultdict

from vectorphile._core import flops as _flops


class FlopCounterMode:
    def __init__(self, mods=None, depth=2, display=False, custom_mapping=None):
        self.depth, self.display = depth, display
        self.mods = mods if isinstance(mods, (list, tuple)) else ([mods] if mods is not None else [])
        self.total, self._per, self._active, self._hooks = 0, defaultdict(int), [], []

    def _add(self, n):
        self.total += n
        for name in self._active:
            self._per[name] += n

    def __enter__(self):
        self.total, self._per = 0, defaultdict(int)
        for root in self.mods:
            for name, mod in root.named_modules():
                key = name or 'Global'
                self._hooks.append(mod.register_forward_pre_hook(lambda m, i, k=key: self._active.append(k)))
                self._hooks.append(mod.register_forward_hook(lambda m, i, o, k=key: self._active.remove(k) if k in self._active else None))
        _flops.push(self)
        return self

    def __exit__(self, *exc):
        _flops.pop(self)
        for h in self._hooks:
            h.remove()
        self._hooks, self._active = [], []
        if self.display:
            print(f'Total floating-point operations: {self.total:,}')
        return False

    def get_total_flops(self):
        return self.total

    def get_flop_counts(self):
        out = {'Global': {'total': self.total}}
        for k, v in self._per.items():
            if k != 'Global' and k.count('.') < self.depth:
                out[k] = {'total': v}
        return out

    def get_module_flops(self):
        """{module name: operations inside it}, at every depth."""
        return dict(self._per)
