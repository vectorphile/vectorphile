"""vectorphile.sparse against scipy.sparse. The checks are scripts in sparse_checks, so that each can also be run on its own; every one leaves what failed in FAILED"""
import os
import runpy

import pytest

pytest.importorskip('scipy')
import numpy as np  # noqa: E402
import scipy.io  # noqa: E402
import scipy.sparse as A  # noqa: E402
import vectorphile.io as vio  # noqa: E402
import vectorphile.sparse as B  # noqa: E402

HERE = os.path.join(os.path.dirname(__file__), 'sparse_checks')


@pytest.mark.parametrize('name', ['formats', 'solvers', 'large'])
def test_against_scipy(name): r = runpy.run_path(os.path.join(HERE, name + '.py')); assert not r['FAILED'], r['FAILED']


@pytest.mark.parametrize('name', ['scipy.sparse', 'scipy.sparse.linalg', 'scipy.sparse.csgraph'])
def test_every_name(name):
    import importlib
    a, b = importlib.import_module(name), importlib.import_module('vectorphile.' + name); old = {'base', 'bsr', 'compressed', 'construct', 'coo', 'csc', 'csr', 'data', 'dia', 'dok', 'extract', 'lil', 'sparsetools', 'sputils', 'dsolve', 'eigen', 'interface', 'isolve', 'matfuncs', 'test'}
    assert [n for n in getattr(a, '__all__', dir(a)) if not n.startswith('_') and n not in old and not hasattr(b, n)] == []


@pytest.mark.parametrize('kind', ['real', 'integer', 'complex', 'symmetric', 'hermitian', 'skew'])
def test_matrix_market(kind, tmp_path):
    g = np.random.default_rng(3); D = np.round(g.normal(size=(7, 7)) * 9) * (g.random((7, 7)) < .4)
    if kind in ('complex', 'hermitian'): D = D + 1j * np.round(g.normal(size=(7, 7)) * 9) * (D != 0)
    if kind == 'integer': D = D.astype(int)
    if kind != 'integer' and kind not in ('real', 'complex'): D = D + D.conj().T if kind != 'skew' else D - D.T
    p = str(tmp_path / 'a.mtx'); scipy.io.mmwrite(p, A.coo_array(D)); r = vio.mmread(p); assert np.array_equal(np.asarray(r.toarray().tolist()), D)
    for f in ('coo', 'csr', 'csc'): vio.mmwrite(p, getattr(B, f + '_array')(D)); assert np.array_equal(scipy.io.mmread(p).toarray(), D)
    scipy.io.mmwrite(p, D); assert np.array_equal(np.asarray(vio.mmread(p).tolist()), D); vio.mmwrite(p, B.csr_array(D).toarray()); assert np.array_equal(scipy.io.mmread(p), D)
