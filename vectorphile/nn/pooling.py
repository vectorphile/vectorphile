"""Pooling layers. The computations are in `nn.functional`."""
from __future__ import annotations
from vectorphile.core.tensor import Tensor
from vectorphile.nn import functional as F
from vectorphile.nn.module import Module


class _MaxPool(Module):
    def __init__(self, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False):
        super().__init__(); self.kernel_size, self.padding, self.dilation, self.ceil_mode = kernel_size, padding, dilation, ceil_mode; self.stride = kernel_size if stride is None else stride

    def forward(self, x: Tensor) -> Tensor: return self._f(x, self.kernel_size, self.stride, self.padding, self.dilation, self.ceil_mode)
    def __repr__(self): return f'{type(self).__name__}(kernel_size={self.kernel_size}, stride={self.stride}, padding={self.padding})'


class _AvgPool(Module):
    def __init__(self, kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True):
        super().__init__(); self.kernel_size, self.padding, self.ceil_mode, self.count_include_pad = kernel_size, padding, ceil_mode, count_include_pad; self.stride = kernel_size if stride is None else stride

    def forward(self, x: Tensor) -> Tensor: return self._f(x, self.kernel_size, self.stride, self.padding, self.ceil_mode, self.count_include_pad)
    __repr__ = _MaxPool.__repr__


class _Adaptive(Module):
    def __init__(self, output_size): super().__init__(); self.output_size = output_size
    def forward(self, x: Tensor) -> Tensor: return self._f(x, self.output_size)
    def __repr__(self): return f'{type(self).__name__}(output_size={self.output_size})'


class MaxPool1d(_MaxPool): _f = staticmethod(F.max_pool1d)
class MaxPool2d(_MaxPool): _f = staticmethod(F.max_pool2d)
class MaxPool3d(_MaxPool): _f = staticmethod(F.max_pool3d)
class AvgPool1d(_AvgPool): _f = staticmethod(F.avg_pool1d)
class AvgPool2d(_AvgPool): _f = staticmethod(F.avg_pool2d)
class AvgPool3d(_AvgPool): _f = staticmethod(F.avg_pool3d)
class AdaptiveAvgPool1d(_Adaptive): _f = staticmethod(F.adaptive_avg_pool1d)
class AdaptiveAvgPool2d(_Adaptive): _f = staticmethod(F.adaptive_avg_pool2d)
class AdaptiveAvgPool3d(_Adaptive): _f = staticmethod(F.adaptive_avg_pool3d)
class AdaptiveMaxPool1d(_Adaptive): _f = staticmethod(F.adaptive_max_pool1d)
class AdaptiveMaxPool2d(_Adaptive): _f = staticmethod(F.adaptive_max_pool2d)
class AdaptiveMaxPool3d(_Adaptive): _f = staticmethod(F.adaptive_max_pool3d)


def GlobalAvgPool2d(): return AdaptiveAvgPool2d(1)
