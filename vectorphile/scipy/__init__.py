"""SciPy's functions, computed by vectorphile alone: the same names, arguments and results as in scipy.linalg, scipy.stats and so on.

    from vectorphile.scipy import stats, signal, linalg

Arrays give arrays and tensors give tensors. The heavy parts are native (_core/csrc/vp_sci.c, vp_spa.c)."""
import importlib

_MODULES = ('cluster', 'fft', 'integrate', 'interpolate', 'io', 'linalg', 'ndimage', 'optimize', 'signal', 'sparse', 'spatial', 'special', 'stats')


def __getattr__(name):
    if name not in _MODULES: raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
    try: m = importlib.import_module(f'{__name__}.{name}')
    except ModuleNotFoundError as e:
        if e.name != f'{__name__}.{name}': raise
        m = importlib.import_module(f'vectorphile.{name}')
    globals()[name] = m
    return m


def __dir__(): return [*globals(), *_MODULES]
