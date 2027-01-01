"""SciPy's functions, computed by vectorphile alone: the same names, arguments and results as in scipy.linalg, scipy.stats and so on.

    from vectorphile.scipy import stats, signal, linalg

Arrays give arrays and tensors give tensors. The heavy parts are native (_core/csrc/vp_sci.c, vp_spa.c)."""
import importlib
import importlib.machinery
import os
import sys

_MODULES = ('cluster', 'constants', 'fft', 'integrate', 'interpolate', 'io', 'linalg', 'ndimage', 'optimize', 'signal', 'sparse', 'spatial', 'special', 'stats')


def __getattr__(name):
    if name not in _MODULES: raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
    try: m = importlib.import_module(f'{__name__}.{name}')
    except ModuleNotFoundError as e:
        if e.name != f'{__name__}.{name}': raise
        m = importlib.import_module(f'vectorphile.{name}')
    globals()[name] = m
    return m


def __dir__(): return [*globals(), *_MODULES]


class _Alias:
    """Lets `import vectorphile.scipy.signal` and `from vectorphile.scipy.signal.windows import hann` find the modules that live directly in
    vectorphile. They are the same module objects, never second copies."""

    def find_spec(self, name, path=None, target=None):
        if not name.startswith(__name__ + '.'): return None
        rest = name[len(__name__) + 1:].split('.')
        here = os.path.join(os.path.dirname(__file__), rest[0])
        if rest[0] not in _MODULES or os.path.isdir(here) or os.path.exists(here + '.py') and len(rest) == 1: return None
        real = 'vectorphile.' + '.'.join(rest)
        m = sys.modules.get(real)
        if m is None:
            try: m = importlib.import_module(real)
            except ModuleNotFoundError as e:
                if not real.startswith(e.name or '\0'): raise
                m = getattr(sys.modules.get(name.rpartition('.')[0]), rest[-1], None)      # a namespace that is not a file of its own
                if m is None: return None
        return importlib.machinery.ModuleSpec(name, self, origin=real, loader_state=(m, getattr(m, '__spec__', None)))

    def create_module(self, spec): return spec.loader_state[0]

    def exec_module(self, module):
        spec = module.__spec__
        try: module.__spec__ = spec.loader_state[1]         # the import system has just put the alias's spec there
        except AttributeError: pass


if not any(type(f).__name__ == '_Alias' and type(f).__module__ == __name__ for f in sys.meta_path): sys.meta_path.insert(0, _Alias())
