"""numpy.strings, numpy.char, scipy.constants, number formatting, sorting and covariance against the originals."""
import itertools
import warnings

import pytest

N = pytest.importorskip('numpy')
SC = pytest.importorskip('scipy.constants')
import vectorphile.numpy as V                      # noqa: E402
import vectorphile.scipy.constants as VC           # noqa: E402

S = ['ab c', 'Déjà', '', ' x1 ', '12', 'aab', 'Hello World\t.']
EXPR = [
    "s.find(S,'a')",
    "s.find(S,'a',1)",
    "s.find(S,['a','b','','x','2','a','W'],0,3)",
    "s.rfind(S,'a')",
    "s.count(S,'a')",
    "s.index(S,'a')",
    "s.index(['ab','ba'],'a')",
    "s.startswith(S,'a')",
    "s.endswith(S,'c')",
    "s.partition(S,'a')",
    "s.rpartition(S,'a')",
    "c.partition(S,'a')",
    "c.rpartition(S,'a')",
    'c.split(S)',
    "c.rsplit(S,'a',1)",
    "c.splitlines(['a\\\\nb','c'],True)",
    's.slice(S,1,3)',
    's.slice(S,2)',
    's.slice(S,None,None,-1)',
    's.slice(S,1,None)',
    's.multiply(S,2)',
    "s.multiply([['a'],['b']],[1,2,3])",
    'c.multiply(S,1.5)',
    "s.mod(['%d','%x'],[3,255])",
    "s.mod('%s!',['a','b'])",
    "s.encode(S,'utf8')",
    's.decode(s.encode(S))',
    "s.center(S,7,'*')",
    's.center(S,6)',
    "s.ljust(S,6,'-')",
    's.rjust(S,6)',
    "s.zfill(['-1','+2.5','7'],5)",
    "c.join('-',S)",
    "c.join(['-','.'],['ab','cd'])",
    's.str_len(S)',
    "s.upper('abc')",
    "s.isalpha('a')",
    "s.find('abc','c')",
    "s.add(S,'x')",
    "s.add([['a'],['b']],['c','d'])",
    "s.add([1],['a'])",
    "s.replace(S,'a','ZZ')",
    "s.replace(S,'a','ZZ',1)",
    's.expandtabs(S,4)',
    's.strip(S)',
    "s.lstrip(S,' a')",
    "s.rstrip(S,['c','a','x',' ','2','b','.'])",
    "s.translate(S,{97:'Q'})",
    "s.equal(S,'12')",
    "c.equal(['a ','b'],['a','b '])",
    "s.equal(['a ','b'],['a','b '])",
    "c.compare_chararrays(['a ','b'],['a','c'],'<=',True)",
    "c.array(['a ','b'])+'c'",
    "c.array(['a ','b'])[0]",
    "c.array(['ab','b']).upper()",
    "c.array(['ab','b'])*2",
    "c.array(['ab','b '])=='b'",
    "c.asarray(['x1','y']).isalnum()",
    "c.array(['a-b']).split('-')",
    "s.center(S,5,'ab')",
    "s.upper(np.array([['a','b'],['c','d']]))",
]
EXPR += [f's.{n}(S)' for n in 'isalpha isdigit isspace isalnum islower isupper istitle isdecimal isnumeric upper lower swapcase capitalize title'.split()]
EXPR += [f"s.{n}(S,'ab')" for n in 'less less_equal greater greater_equal not_equal'.split()]


def norm(x):
    if isinstance(x, tuple): return tuple(map(norm, x))
    return getattr(x, 'shape', ()), x.tolist() if hasattr(x, 'tolist') else x


@pytest.mark.parametrize('expr', EXPR)
def test_text(expr):
    r = []
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for L in (V, N):
            try: r.append(norm(eval(expr, dict(s=L.strings, c=L.char, np=L, S=L.array(S)))))
            except Exception as e: r.append(isinstance(e, Exception) and 'error')
    assert r[0] == r[1]


def test_modules():
    import vectorphile.ma, vectorphile.numpy.ma                # noqa: E401
    assert vectorphile.numpy.ma is vectorphile.ma
    for m in ('strings', 'char', 'ma', 'polynomial'): assert not [n for n in getattr(N, m).__all__ if not hasattr(getattr(V, m), n)]


def test_constants():
    for n in SC.__all__:
        if n not in ('codata', 'constants'): assert callable(getattr(SC, n)) and hasattr(VC, n) or getattr(SC, n) == getattr(VC, n), n
    assert SC.physical_constants == VC.physical_constants and SC.find('electron') == VC.find('electron') and SC.find() == VC.find()
    for a, b in itertools.product('CKFR', repeat=2): assert VC.convert_temperature(41., a, b) == pytest.approx(SC.convert_temperature(41., a, b), abs=1e-12)
    with pytest.warns(VC.ConstantWarning): VC.value('Wien displacement law constant')


def test_numbers_as_text():
    for v, pr, u, t, s in itertools.product((0.0, -0.0, 0.126, 1.0, 3e10, 1 / 3, -2.5, 123456.789, 1e-9, 2.5e-300, 1e22, 0.05, 99.996, float('nan'), float('inf')), (None, 0, 2, 5, 20), (True, False), 'k.0-', (False, True)):
        if pr is None and not u: continue
        k = dict(precision=pr, unique=u, trim=t, sign=s)
        assert V.format_float_positional(v, **k) == N.format_float_positional(v, **k) and V.format_float_scientific(v, **k) == (lambda r: r.replace('.e', 'e') if t == '-' else r)(N.format_float_scientific(v, **k)), (v, k)      # NumPy now and then leaves the point with '-'


@pytest.mark.parametrize('kind', ('float64', 'float32', 'int64', 'int32', 'uint64'))
def test_sort(kind):
    r = N.random.default_rng(0)
    for n, how in itertools.product((1, 2, 48, 49, 5000, 99999, 100000, 300001), ('random', 'few', 'sorted', 'reversed', 'nan')):
        a = r.normal(size=n) * 1e6; a = {'few': lambda: N.round(a / 5e5), 'sorted': lambda: N.sort(a), 'reversed': lambda: -N.sort(a)}.get(how, lambda: a)()
        a = (N.abs(a) if kind[0] == 'u' else a).astype(kind)
        if how == 'nan' and kind[0] == 'f': a[::3] = N.nan; a[1::7] = N.inf; a[2::11] = -N.inf
        s = V.sort(V.frombuffer(a.tobytes(), dtype=kind)); assert str(s.dtype) == kind and N.array_equal(N.frombuffer(s.tobytes(), dtype=kind), N.sort(a), equal_nan=kind[0] == 'f')
    c = r.normal(size=(30, 40, 50)); v = V.array(c.tolist())
    for ax in (0, 1, 2, -1, None): assert N.array_equal(N.array(V.sort(v, axis=ax).tolist()), N.sort(c, axis=ax))


def test_covariance_and_singular_values():
    r = N.random.default_rng(1); x = r.normal(size=(3, 8)); w, a = r.integers(1, 4, 8), r.random(8)
    for k in ({}, dict(bias=True), dict(ddof=0), dict(fweights=w), dict(aweights=a), dict(fweights=w, aweights=a), dict(rowvar=False), dict(y=x[0])):
        o, b = (L.cov(L.array(x.tolist()), **{n: L.array(q.tolist()) if hasattr(q, 'tolist') else q for n, q in k.items()}) for L in (V, N)); assert N.allclose(N.array(o.tolist()), b, rtol=1e-12)
    assert N.allclose(V.linalg.svd(V.array(x.tolist()), compute_uv=False).tolist(), N.linalg.svd(x, compute_uv=False))
    assert N.allclose(V.linalg.svd(V.array((x @ x.T).tolist()), compute_uv=False, hermitian=True).tolist(), N.linalg.svd(x @ x.T, compute_uv=False))


def test_joining_text_along_any_axis():
    a = [['a', 'b'], ['c', 'd']]
    for ax in (0, 1, -1): assert V.concatenate([V.array(a), V.array(a)], axis=ax).tolist() == N.concatenate([a, a], axis=ax).tolist()
    for ax in (0, 1, 2): assert V.stack([V.array(a), V.array(a)], axis=ax).tolist() == N.stack([a, a], axis=ax).tolist()
