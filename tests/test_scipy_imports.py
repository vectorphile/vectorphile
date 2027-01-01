"""vectorphile.scipy and vectorphile.numpy can be imported with every form of the import statement."""
import importlib
import sys

import pytest

S = 'cluster fft integrate interpolate io linalg ndimage optimize signal sparse spatial special stats signal.windows spatial.distance cluster.vq cluster.hierarchy'.split()


@pytest.mark.parametrize('name', S)
def test_scipy_module(name):
    m = importlib.import_module('vectorphile.scipy.' + name)
    top = importlib.import_module('vectorphile.scipy')
    for part in name.split('.'): top = getattr(top, part)
    assert m is top


@pytest.mark.parametrize('name', ['linalg', 'fft', 'random', 'testing', 'lib', 'exceptions'])
def test_numpy_module(name):
    import vectorphile.numpy as np
    assert importlib.import_module('vectorphile.numpy.' + name) is getattr(np, name)


def test_no_second_copies():
    import vectorphile.scipy.signal as a
    import vectorphile.signal as b
    from vectorphile.scipy.signal.windows import hann
    assert a is b and hann is b.windows.hann and b.__spec__.name == 'vectorphile.signal'
    assert importlib.reload(b) is b
    with pytest.raises(ModuleNotFoundError): importlib.import_module('vectorphile.scipy.nothing')
    with pytest.raises(ModuleNotFoundError): importlib.import_module('vectorphile.scipy.signal.nothing')
