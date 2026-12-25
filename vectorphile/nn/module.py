"""Base Module class — mirrors PyTorch's nn.Module API."""
from __future__ import annotations
from typing import Dict, Iterator, List, Optional, Tuple, Any
from collections import OrderedDict

from vectorphile._core.ndarray import NDArray, array
from vectorphile.core.tensor import Tensor


class Module:
    def __init__(self):
        self._parameters: OrderedDict = OrderedDict()
        self._modules: OrderedDict = OrderedDict()
        self._buffers: OrderedDict = OrderedDict()
        self.training: bool = True

    def __setattr__(self, name: str, value):
        if isinstance(value, Tensor) and (value.requires_grad or name in self.__dict__.get('_parameters', ())):
            self._parameters[name] = value
        elif isinstance(value, Module):
            self._modules[name] = value
        elif 'training' in self.__dict__:                       # the name no longer stands for what was registered
            self._parameters.pop(name, None); self._modules.pop(name, None)
            if name in self._buffers: self._buffers[name] = value
        super().__setattr__(name, value)

    def parameters(self) -> Iterator:
        for _, p in self.named_parameters(): yield p

    def _named(self, table, prefix, seen):
        """The entries of the table of this module and of all modules in it, each object once."""
        for name, p in getattr(self, table).items():
            if p is not None and id(p) not in seen:
                seen.add(id(p)); yield (f'{prefix}.{name}' if prefix else name), p
        for name, m in self._modules.items():
            if m is not None: yield from m._named(table, f'{prefix}.{name}' if prefix else name, seen)

    def named_parameters(self, prefix='') -> Iterator[Tuple[str, Any]]:
        yield from self._named('_parameters', prefix, set())

    def buffers(self) -> Iterator:
        for _, b in self.named_buffers(): yield b

    def named_buffers(self, prefix='') -> Iterator[Tuple[str, Any]]:
        yield from self._named('_buffers', prefix, set())

    def children(self) -> Iterator['Module']:
        yield from self._modules.values()

    def named_children(self) -> Iterator[Tuple[str, 'Module']]:
        yield from self._modules.items()

    def modules(self) -> Iterator['Module']:
        yield self
        for m in self._modules.values():
            yield from m.modules()

    def named_modules(self, prefix='') -> Iterator[Tuple[str, 'Module']]:
        yield prefix or '', self
        for name, m in self._modules.items():
            full = f'{prefix}.{name}' if prefix else name
            yield from m.named_modules(prefix=full)

    def _entries(self, prefix=''):
        """Every parameter and buffer under every name it has, so shared ones appear more than once."""
        for name, v in [*self._parameters.items(), *self._buffers.items()]:
            if v is not None: yield prefix + name, v
        for name, m in self._modules.items():
            if m is not None: yield from m._entries(f'{prefix}{name}.')

    def state_dict(self) -> OrderedDict:
        """Copies of all parameters and buffers."""
        return OrderedDict((k, (v._data if isinstance(v, Tensor) else v).copy()) for k, v in self._entries())

    def load_state_dict(self, state_dict: dict, strict=True):
        """Copy the values into the parameters and buffers. Arrays, tensors and nested lists are accepted."""
        own = dict(self._entries()); missing = [k for k in own if k not in state_dict]; unexpected = [k for k in state_dict if k not in own]
        if strict and unexpected: raise KeyError(f'Unexpected key "{unexpected[0]}" in state_dict')
        if strict and missing: raise KeyError(f'Missing key "{missing[0]}" in state_dict')
        new = {}
        for k, v in state_dict.items():
            if k not in own: continue
            d = own[k]._data if isinstance(own[k], Tensor) else own[k]; v = v._data if isinstance(v, Tensor) else v
            if hasattr(v, '_ensure_cpu'): v = v._ensure_cpu()
            if not isinstance(v, NDArray): v = array(v.tolist() if hasattr(v, 'tolist') else v, dtype=str(d.dtype))
            if v.size != d.size or (v.ndim == d.ndim and v.shape != d.shape): raise ValueError(f'"{k}" has the shape {v.shape}, the model expects {tuple(d.shape)}')
            new[k] = v.astype(str(d.dtype)).reshape(tuple(d.shape)).copy()
        for k, v in new.items():                                # only after every value has been checked
            if isinstance(own[k], Tensor):
                d = own[k]._data; own[k]._data = type(d).from_nd(v, d.device) if type(d).__name__ == 'GArray' else v
            else: own[k][...] = v
        return {'missing_keys': missing, 'unexpected_keys': unexpected}

    def train(self, mode=True) -> 'Module':
        self.training = mode
        for m in self._modules.values():
            m.train(mode)
        return self

    def eval(self) -> 'Module':
        return self.train(False)

    def zero_grad(self):
        for p in self.parameters():
            p.grad = None

    def forward(self, *args, **kwargs):
        raise NotImplementedError

    def register_forward_hook(self, hook):
        """Register a hook called after forward(). Returns a handle with .remove()."""
        if not hasattr(self, '_forward_hooks'):
            self._forward_hooks = {}
        h_id = id(hook)
        self._forward_hooks[h_id] = hook
        class _Handle:
            def __init__(self, hooks, key):
                self._hooks = hooks; self._key = key
            def remove(self):
                self._hooks.pop(self._key, None)
        return _Handle(self._forward_hooks, h_id)

    def register_backward_hook(self, hook):
        """Register a hook called after backward(). Returns a handle with .remove()."""
        if not hasattr(self, '_backward_hooks'):
            self._backward_hooks = {}
        h_id = id(hook)
        self._backward_hooks[h_id] = hook
        class _Handle:
            def __init__(self, hooks, key):
                self._hooks = hooks; self._key = key
            def remove(self):
                self._hooks.pop(self._key, None)
        return _Handle(self._backward_hooks, h_id)

    def __call__(self, *args, **kwargs):
        result = self.forward(*args, **kwargs)
        if hasattr(self, '_forward_hooks') and self._forward_hooks:
            for hook in list(self._forward_hooks.values()):
                hook_out = hook(self, args, result)
                if hook_out is not None: result = hook_out
        return result

    def __repr__(self):
        lines = [self.__class__.__name__ + '(']
        for name, m in self._modules.items():
            mod_str = repr(m)
            mod_str = '  ' + mod_str.replace('\n', '\n  ')
            lines.append(f'  ({name}): {mod_str}')
        lines.append(')')
        return '\n'.join(lines)

    def register_buffer(self, name: str, tensor):
        self._buffers[name] = tensor
        object.__setattr__(self, name, tensor)

    def apply(self, fn) -> 'Module':
        for m in self.modules():
            fn(m)
        return self

    def _cast_params(self, dtype: str) -> 'Module':
        """Cast the floating-point parameters (with their gradients) and buffers in place."""
        for t in [*self.parameters(), *self.buffers()]:
            for u in (t, getattr(t, 'grad', None)):
                d = getattr(u, '_data', None)
                if d is not None and 'float' in str(d.dtype): u._data = d.astype(dtype)
        return self

    def half(self) -> 'Module':
        """Cast all parameters to float16 (FP16)."""
        return self._cast_params('float16')

    def float(self) -> 'Module':
        """Cast all parameters to float32."""
        return self._cast_params('float32')

    def double(self) -> 'Module':
        """Cast all parameters to float64."""
        return self._cast_params('float64')

    def cpu(self) -> 'Module':
        """Move all parameters to CPU."""
        return self.to(device='cpu')

    def cuda(self, device_id: int = 0) -> 'Module':
        """Move all parameters to CUDA device."""
        return self.to(device='cuda')

    def to(self, device=None, dtype=None) -> 'Module':
        """Move and/or cast all parameters to device/dtype.

        Args:
            device: 'cpu' or 'cuda' (string). Device moves are recorded but not
                    physically performed in pure-VP mode.
            dtype: target dtype string, e.g. 'float16', 'bfloat16', 'float32'.
        """
        if dtype is not None:
            dtype_str = str(dtype) if not isinstance(dtype, str) else dtype
            self._cast_params(dtype_str)
        if device is not None:
            dev_str = str(device) if not isinstance(device, str) else device
            self._device = dev_str
            for p in self.parameters():
                try:
                    p.device = dev_str
                except Exception:
                    pass
        return self

    def requires_grad_(self, requires_grad: bool = True) -> 'Module':
        for p in self.parameters():
            p.requires_grad = requires_grad
        return self

    def freeze(self) -> 'Module':
        return self.requires_grad_(False)

    def unfreeze(self) -> 'Module':
        return self.requires_grad_(True)
