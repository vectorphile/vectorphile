"""Images of any number of dimensions: filters, morphology, labels and measurements, interpolation. Names, arguments and results are those of
scipy.ndimage. Arrays give arrays, tensors give tensors."""
from vectorphile.ndimage import _filters, _moves, _shapes
from vectorphile.scipy._base import tensors as _tensors

__all__ = []
for _m in (_filters, _shapes, _moves):
    for _n, _v in list(vars(_m).items()):
        if _n[0] != '_' and callable(_v) and getattr(_v, '__module__', None) == _m.__name__: globals()[_n] = _tensors(_v); __all__.append(_n)
minimum_filter1d.__name__, maximum_filter1d.__name__ = 'minimum_filter1d', 'maximum_filter1d'  # noqa: F821
del _m, _n, _v
