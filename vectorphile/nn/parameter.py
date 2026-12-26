"""Parameter and Buffer (torch.nn.parameter): tensors a Module registers as what it learns or as state it keeps."""
from __future__ import annotations
from vectorphile.core.tensor import Tensor


class Parameter(Tensor):
    """A tensor that a Module registers as a parameter when it is assigned to one of its attributes.
    Parameter(data, requires_grad=True) shares the memory of data."""

    def __init__(self, data=None, requires_grad=True):
        if data is None:
            from vectorphile._core.ndarray import zeros
            data = zeros((0,), dtype='float32')
        dev = getattr(data, 'device', 'cpu')
        super().__init__(data._data if isinstance(data, Tensor) else data, device=None)
        if dev is not None and str(dev) != 'cpu' and isinstance(data, Tensor): self._data = data._data
        self.requires_grad = bool(requires_grad)

    def __repr__(self): return 'Parameter containing:\n' + super().__repr__()

    def __reduce_ex__(self, proto):
        return _rebuild_parameter, (Tensor(self._data), self.requires_grad)


def _rebuild_parameter(t, requires_grad): return Parameter(t, requires_grad)


class Buffer(Tensor):
    """A tensor that a Module registers as a buffer when it is assigned to one of its attributes."""
    def __init__(self, data=None, *, persistent=True):
        super().__init__(data._data if isinstance(data, Tensor) else data)
        self.persistent = persistent


class UninitializedParameter(Parameter):
    def __init__(self, requires_grad=True, device=None, dtype=None): super().__init__(None, requires_grad)


def is_lazy(param): return isinstance(param, UninitializedParameter)
