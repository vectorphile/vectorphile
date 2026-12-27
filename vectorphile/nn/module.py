"""Base Module class — mirrors PyTorch's nn.Module API."""
from __future__ import annotations
from typing import Dict, Iterator, List, Optional, Tuple, Any
from collections import OrderedDict

from vectorphile._core.ndarray import NDArray, array
from vectorphile.core.tensor import Tensor


class _Handle:
    """What register_*_hook returns: remove() detaches the hook; usable as a context manager."""
    def __init__(self, table, key): self._table, self.id = table, key
    def remove(self): self._table.pop(self.id, None)
    def __enter__(self): return self
    def __exit__(self, *exc): self.remove()


class Module:
    call_super_init = False
    dump_patches = False
    T_destination = dict

    def __init__(self):
        self._parameters: OrderedDict = OrderedDict()
        self._modules: OrderedDict = OrderedDict()
        self._buffers: OrderedDict = OrderedDict()
        self.training: bool = True

    def __setattr__(self, name: str, value):
        if isinstance(value, Tensor) and type(value).__name__ == 'Buffer':
            self._buffers[name] = value
        elif isinstance(value, Tensor) and (type(value).__name__ == 'Parameter' or (value.requires_grad and value.grad_fn is None)
                                            or (name in self.__dict__.get('_parameters', ()) and value.grad_fn is None)):
            self._parameters[name] = value                      # a computed tensor (with a grad_fn) is never a parameter, as in torch
        elif isinstance(value, Tensor) and name in self.__dict__.get('_parameters', ()):
            self._parameters.pop(name)
        elif isinstance(value, Module):
            self._modules[name] = value
        elif 'training' in self.__dict__:                       # the name no longer stands for what was registered
            self._parameters.pop(name, None); self._modules.pop(name, None)
            if name in self._buffers: self._buffers[name] = value
        super().__setattr__(name, value)

    def parameters(self, recurse=True) -> Iterator:
        for _, p in self.named_parameters(recurse=recurse): yield p

    def _named(self, table, prefix, seen, recurse=True, dedup=True):
        """The entries of the table of this module and, with recurse, of all modules in it, each object once."""
        for name, p in getattr(self, table).items():
            if p is not None and (not dedup or id(p) not in seen):
                seen.add(id(p)); yield (f'{prefix}.{name}' if prefix else name), p
        if recurse:
            for name, m in self._modules.items():
                if m is not None: yield from m._named(table, f'{prefix}.{name}' if prefix else name, seen, True, dedup)

    def named_parameters(self, prefix='', recurse=True, remove_duplicate=True) -> Iterator[Tuple[str, Any]]:
        yield from self._named('_parameters', prefix, set(), recurse, remove_duplicate)

    def buffers(self, recurse=True) -> Iterator:
        for _, b in self.named_buffers(recurse=recurse): yield b

    def named_buffers(self, prefix='', recurse=True, remove_duplicate=True) -> Iterator[Tuple[str, Any]]:
        yield from self._named('_buffers', prefix, set(), recurse, remove_duplicate)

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
        skip = self.__dict__.get('_non_persistent_buffers_set', ())
        for name, v in [*self._parameters.items(), *((n, b) for n, b in self._buffers.items() if n not in skip)]:
            if v is not None: yield prefix + name, v
        for name, m in self._modules.items():
            if m is not None: yield from m._entries(f'{prefix}{name}.')

    def state_dict(self, *args, destination=None, prefix='', keep_vars=False) -> OrderedDict:
        """Copies of all parameters and persistent buffers (with keep_vars, the tensors themselves)."""
        if args: destination, prefix = args[0], (args[1] if len(args) > 1 else prefix)
        out = OrderedDict() if destination is None else destination
        for k, v in self._entries(prefix):
            out[k] = v if keep_vars else (v._data if isinstance(v, Tensor) else v).copy()
        return out

    def _upgraded_state_dict(self, state_dict):
        """state_dict with the key names of older checkpoints rewritten by the modules that define _upgrade_state_dict."""
        ups = [(n, m) for n, m in self.named_modules() if hasattr(type(m), '_upgrade_state_dict')]
        if not ups: return state_dict
        state_dict = dict(state_dict)
        for n, m in ups: m._upgrade_state_dict(n + '.' if n else '', state_dict)
        return state_dict

    def load_state_dict(self, state_dict: dict, strict=True):
        """Copy the values into the parameters and buffers. Arrays, tensors and nested lists are accepted."""
        state_dict = self._upgraded_state_dict(state_dict)
        own = dict(self._entries()); unexpected = [k for k in state_dict if k not in own]
        missing = [k for k in own if k not in state_dict and not k.endswith('num_batches_tracked')]   # older BatchNorm checkpoints lack it, as torch allows
        if strict and unexpected: raise KeyError(f'Unexpected key "{unexpected[0]}" in state_dict')
        if strict and missing: raise KeyError(f'Missing key "{missing[0]}" in state_dict')
        new = {}
        for k, v in state_dict.items():
            if k not in own: continue
            d = own[k]._data if isinstance(own[k], Tensor) else own[k]; v = v._data if isinstance(v, Tensor) else v
            if hasattr(v, '_ensure_cpu'): v = v._ensure_cpu()
            if not isinstance(v, NDArray): v = array(v, dtype=str(d.dtype))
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

    def zero_grad(self, set_to_none: bool = True):
        for p in self.parameters():
            if set_to_none or p.grad is None: p.grad = None
            else: p.grad = p.grad * 0.0

    def forward(self, *args, **kwargs):
        raise NotImplementedError

    # ---------------------------------------------------------------- hooks

    def _hook_table(self, name):
        t = self.__dict__.get(name)
        if t is None: t = OrderedDict(); object.__setattr__(self, name, t)
        return t

    def _add_hook(self, table, hook, prepend=False, **flags):
        t = self._hook_table(table); key = object()
        t[key] = (hook, flags)
        if prepend: t.move_to_end(key, last=False)
        return _Handle(t, key)

    def register_forward_pre_hook(self, hook, *, prepend=False, with_kwargs=False):
        """hook(module, args) -> None or new args (hook(module, args, kwargs) -> None or (args, kwargs) with with_kwargs)."""
        return self._add_hook('_forward_pre_hooks', hook, prepend, with_kwargs=with_kwargs)

    def register_forward_hook(self, hook, *, prepend=False, with_kwargs=False, always_call=False):
        """hook(module, args, output) -> None or a replacement output (hook(module, args, kwargs, output) with with_kwargs)."""
        return self._add_hook('_forward_hooks', hook, prepend, with_kwargs=with_kwargs)

    def register_full_backward_hook(self, hook, prepend=False):
        """hook(module, grad_input, grad_output) is called when the gradient of the output is known. grad_input holds
        the gradients of the tensor inputs that need one, when they are known by then, else None."""
        return self._add_hook('_module_backward_hooks', hook, prepend)

    register_backward_hook = register_full_backward_hook

    def register_full_backward_pre_hook(self, hook, prepend=False):
        """hook(module, grad_output) -> None or a replacement grad_output, called before the gradient flows into the module."""
        return self._add_hook('_module_backward_pre_hooks', hook, prepend)

    def register_state_dict_pre_hook(self, hook): return self._add_hook('_state_dict_pre_hooks', hook)
    def register_state_dict_post_hook(self, hook): return self._add_hook('_state_dict_hooks', hook)
    def _register_state_dict_hook(self, hook): return self._add_hook('_state_dict_hooks', hook)
    def register_load_state_dict_pre_hook(self, hook): return self._add_hook('_load_state_dict_pre_hooks', hook)
    def register_load_state_dict_post_hook(self, hook): return self._add_hook('_load_state_dict_post_hooks', hook)

    def __call__(self, *args, **kwargs):
        d = self.__dict__
        pre = d.get('_forward_pre_hooks')
        if pre:
            for hook, fl in list(pre.values()):
                if fl.get('with_kwargs'):
                    r = hook(self, args, kwargs)
                    if r is not None: args, kwargs = r
                else:
                    r = hook(self, args)
                    if r is not None: args = r if isinstance(r, tuple) else (r,)
        result = self.forward(*args, **kwargs)
        post = d.get('_forward_hooks')
        if post:
            for hook, fl in list(post.values()):
                r = hook(self, args, kwargs, result) if fl.get('with_kwargs') else hook(self, args, result)
                if r is not None: result = r
        if (d.get('_module_backward_hooks') or d.get('_module_backward_pre_hooks')) and isinstance(result, Tensor) and result.requires_grad:
            self._attach_backward_hooks(args, result)
        return result

    def _attach_backward_hooks(self, args, out):
        ins = [a for a in args if isinstance(a, Tensor) and a.requires_grad]
        def on_grad(g):
            for hook, _ in list(self.__dict__.get('_module_backward_pre_hooks', {}).values()):
                r = hook(self, (g,))
                if r is not None: g = r[0] if isinstance(r, tuple) else r
            for hook, _ in list(self.__dict__.get('_module_backward_hooks', {}).values()):
                hook(self, tuple(getattr(a, 'grad', None) for a in ins) or (None,), (g,))
            return g
        out.register_hook(on_grad)

    # ---------------------------------------------------------------- registration and lookup

    def add_module(self, name, module):
        if module is not None and not isinstance(module, Module): raise TypeError(f'{type(module).__name__} is not a Module subclass')
        if not isinstance(name, str) or '.' in name or name == '': raise KeyError(f'module name can\'t contain ".", got: {name}')
        self._modules[name] = module; object.__setattr__(self, name, module)

    register_module = add_module

    def register_parameter(self, name, param):
        if '.' in name or name == '': raise KeyError(f'parameter name can\'t contain ".", got: {name}')
        if param is not None and not isinstance(param, Tensor): raise TypeError(f'cannot assign {type(param).__name__} as parameter {name!r}')
        self._parameters[name] = param; object.__setattr__(self, name, param)

    def get_submodule(self, target=''):
        m = self
        for part in target.split('.') if target else ():
            if part not in m._modules: raise AttributeError(f'{type(m).__name__} has no attribute `{part}`')
            m = m._modules[part]
        return m

    def set_submodule(self, target, module, strict=False):
        parent, _, name = target.rpartition('.')
        self.get_submodule(parent).add_module(name, module)

    def get_parameter(self, target):
        mod, _, name = target.rpartition('.'); m = self.get_submodule(mod)
        if name not in m._parameters: raise AttributeError(f'{type(m).__name__} has no parameter `{name}`')
        return m._parameters[name]

    def get_buffer(self, target):
        mod, _, name = target.rpartition('.'); m = self.get_submodule(mod)
        if name not in m._buffers: raise AttributeError(f'{type(m).__name__} has no buffer `{name}`')
        return m._buffers[name]

    def get_extra_state(self): raise RuntimeError('Reached a code path in Module.get_extra_state() that should never be called.')
    def set_extra_state(self, state): raise RuntimeError('Reached a code path in Module.set_extra_state() that should never be called.')

    def __delattr__(self, name):
        for t in ('_parameters', '_buffers', '_modules'):
            table = self.__dict__.get(t)
            if table is not None and name in table:
                del table[name]
                self.__dict__.pop(name, None); return
        object.__delattr__(self, name)

    def extra_repr(self): return ''

    def __repr__(self):
        extra = self.extra_repr(); kids = [f'({k}): ' + repr(m).replace('\n', '\n  ') for k, m in self._modules.items()]
        if not kids: return f'{type(self).__name__}({extra})'
        lines = ([extra] if extra else []) + kids
        return f'{type(self).__name__}(\n  ' + '\n  '.join(lines) + '\n)'

    def register_buffer(self, name: str, tensor, persistent=True):
        if isinstance(tensor, NDArray): tensor = Tensor(tensor)          # buffers are tensors without gradients, as in torch
        self._buffers[name] = tensor
        nps = self.__dict__.get('_non_persistent_buffers_set')
        if nps is None: nps = set(); object.__setattr__(self, '_non_persistent_buffers_set', nps)
        (nps.discard if persistent else nps.add)(name)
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

    def to(self, *args, **kwargs) -> 'Module':
        """to(device), to(dtype), to(device, dtype), to(tensor) or keywords device=, dtype=, non_blocking=, memory_format=."""
        device, dtype = kwargs.pop('device', None), kwargs.pop('dtype', None)
        for a in args:
            if isinstance(a, Tensor): device, dtype = a.device, a.dtype
            elif isinstance(a, str) and (a.split(':')[0] in ('cpu', 'cuda', 'mps', 'meta', 'gpu', 'xpu')): device = a
            elif a is not None and type(a).__name__ == 'device': device = str(a)
            elif a is not None and not isinstance(a, bool): dtype = a
        if dtype is not None:
            dt = str(dtype).replace('vectorphile.', '').replace('torch.', '')
            if 'float' in dt or 'bfloat' in dt: self._cast_params(dt)
        if device is not None:
            dev_str = str(device); self._device = dev_str
            for p in self.parameters():
                try: p.device = dev_str
                except Exception: pass
        return self

    def type(self, dst_type): return self.to(dtype=dst_type)
    def bfloat16(self) -> 'Module': return self._cast_params('bfloat16')
    def share_memory(self) -> 'Module': return self
    def to_empty(self, *, device=None, recurse=True) -> 'Module': return self.to(device) if device is not None else self
    def compile(self, *args, **kwargs): return None
    def ipu(self, device=None): return self
    def xpu(self, device=None): return self
    def mtia(self, device=None): return self

    def requires_grad_(self, requires_grad: bool = True) -> 'Module':
        for p in self.parameters():
            p.requires_grad = requires_grad
        return self

    def freeze(self) -> 'Module':
        return self.requires_grad_(False)

    def unfreeze(self) -> 'Module':
        return self.requires_grad_(True)
