"""scipy.special against SciPy itself: every family over a wide range of arguments. As a script it prints the largest error of each."""
import warnings

import numpy as N
import pytest

S = pytest.importorskip('scipy.special')
import vectorphile.numpy as V                      # noqa: E402
import vectorphile.scipy.special as W              # noqa: E402

R = N.random.default_rng(5)
u = lambda a, b, n=60: R.uniform(a, b, n)
lg = lambda a, b, n=60: 10 ** R.uniform(a, b, n)
P = R.uniform(0.01, 0.99, 60)
I = lambda a, b, n=60: R.integers(a, b, n).astype(float)
X = N.concatenate([u(-30, 30), u(-2, 2), [0.0]])

# name: (arguments, tolerance). The tolerances above 1e-10 are SciPy's own accuracy there (its Struve, Kelvin and inverse functions).
CASES = {
    'agm': ((lg(-3, 3), lg(-3, 3)), 1e-13), 'elliprc': ((lg(-3, 3), u(-5, 5)), 1e-12), 'elliprf': ((lg(-3, 3), lg(-3, 3), lg(-3, 3)), 1e-13), 'elliprd': ((lg(-3, 3), lg(-3, 3), lg(-3, 3)), 1e-13),
    'elliprg': ((lg(-3, 3), lg(-3, 3), lg(-3, 3)), 1e-13), 'elliprj': ((lg(-2, 2), lg(-2, 2), lg(-2, 2), lg(-2, 2)), 1e-12), 'ellipkinc': ((u(-7, 7), u(-3, 0.99)), 1e-11), 'ellipeinc': ((u(-7, 7), u(-3, 1)), 1e-11),
    'sici': ((N.abs(X),), 1e-11), 'shichi': ((X,), 1e-11), 'spence': ((lg(-3, 3),), 1e-12), 'fresnel': ((X,), 1e-11), 'erfi': ((u(-5, 5),), 1e-12), 'voigt_profile': ((u(-5, 5), lg(-2, 1), lg(-2, 1)), 1e-11),
    'struve': ((u(-1, 8), lg(-1, 2)), 1e-9), 'modstruve': ((u(-1, 8), lg(-1, 1.5)), 1e-9), 'hyp0f1': ((lg(-1, 1), u(-50, 50)), 1e-9), 
    'chndtr': ((lg(-1, 1.5), lg(-0.5, 1), lg(-1, 1.5)), 1e-9), 'ncfdtr': ((lg(0, 1), lg(0, 1), lg(-1, 1), lg(-1, 1)), 1e-9), 'nctdtr': ((lg(0, 1), u(-3, 3), u(-3, 3)), 1e-9),
    'chndtrix': ((P, lg(0, 1), lg(-1, 1)), 1e-7), 'ncfdtri': ((lg(0, 1), lg(0, 1), lg(-1, 1), P), 1e-7), 'nctdtrit': ((lg(0.3, 1), u(-3, 3), P), 1e-7),
    'chdtriv': ((P, lg(-0.5, 1.3)), 1e-7), 'pdtrik': ((u(0.6, 0.99), lg(-1, 0)), 1e-7), 'gdtrib': ((lg(-1, 1), P, lg(0, 1)), 1e-7), 'btdtria': ((P, lg(0, 1), P[::-1]), 1e-7), 'btdtrib': ((lg(0, 1), P, P[::-1]), 1e-7),
    'bdtrc': ((I(0, 9), I(10, 30), P), 1e-12), 'bdtri': ((I(0, 9), I(10, 30), P), 1e-11), 'pdtrc': ((I(0, 9), lg(-1, 1)), 1e-12), 'pdtri': ((I(0, 9), P), 1e-11), 'nbdtr': ((I(0, 9), I(1, 30), P), 1e-12), 'nbdtrc': ((I(0, 9), I(1, 30), P), 1e-12),
    'nbdtri': ((I(0, 9), I(1, 30), P), 1e-11), 'fdtri': ((lg(0, 1), lg(0, 1), P), 1e-10), 'gdtr': ((lg(-1, 1), lg(-1, 1), lg(-1, 1)), 1e-12), 'gdtrc': ((lg(-1, 1), lg(-1, 1), lg(-1, 1)), 1e-11), 'gdtrix': ((lg(-1, 1), lg(-1, 1), P), 1e-10),
    'gdtria': ((P, lg(-1, 1), lg(-1, 1)), 1e-10), 'nrdtrimn': ((P, lg(-1, 1), X[:60]), 1e-12), 'nrdtrisd': ((X[:60], P, X[60:120]), 1e-12), 'smirnov': ((I(1, 60), P), 1e-9), 'smirnovi': ((I(1, 60), P), 1e-9), 'kolmogi': ((P,), 1e-11),
    'powm1': ((lg(-1, 1), u(-2, 2)), 1e-13), 'tklmbda': ((u(-2, 2), u(-1, 1)), 1e-9), 'wrightomega': ((X,), 1e-12), 'besselpoly': ((u(0, 2), u(0, 3), I(0, 5)), 1e-10), 'eval_jacobi': ((I(0, 12), u(-0.5, 3), u(-0.5, 3), u(-1, 1)), 1e-10),
    'eval_sh_jacobi': ((I(0, 8), u(2, 4), u(0.5, 2), P), 1e-9), 'eval_chebyc': ((I(0, 9), u(-2, 2)), 1e-12), 'eval_chebys': ((I(0, 9), u(-2, 2)), 1e-12), 'eval_sh_legendre': ((I(0, 9), P), 1e-12), 'eval_sh_chebyt': ((I(0, 9), P), 1e-12),
    'eval_sh_chebyu': ((I(0, 9), P), 1e-12), 'assoc_laguerre': ((lg(-1, 1), I(0, 6), I(0, 4)), 1e-11), 'kelvin': ((lg(-1, 1.6),), 1e-8), 'airye': ((X,), 1e-10), 'k0e': ((lg(-2, 2),), 1e-12), 'k1e': ((lg(-2, 2),), 1e-12), 'kn': ((I(0, 5), lg(-1, 1)), 1e-12),
    'yn': ((I(0, 5), lg(-1, 1)), 1e-10), 'hankel1': ((u(0, 4), lg(-1, 1)), 1e-10), 'hankel2e': ((u(0, 4), lg(-1, 1)), 1e-10), 'sindg': ((u(-900, 900),), 1e-12), 'cosdg': ((u(-900, 900),), 1e-12), 'tandg': ((u(-80, 80),), 1e-12), 'cotdg': ((u(5, 170),), 1e-12),
    'inv_boxcox1p': ((P, u(-1, 1)), 1e-12), 'diric': ((X, I(1, 9, X.size)), 1e-9), 'modfresnelp': ((N.abs(X),), 1e-10), 'modfresnelm': ((N.abs(X),), 1e-10), 'wofz': ((X + 1j * R.uniform(-3, 12, X.size),), 1e-11), 'erf': ((u(-4, 4) + 1j * u(-4, 4),), 1e-11),
    'erfc': ((u(-4, 4) + 1j * u(-4, 4),), 1e-10), 'erfcx': ((u(-3, 9) + 1j * u(-4, 4),), 1e-11), 'dawsn': ((u(-4, 4) + 1j * u(-4, 4),), 1e-10)}
SINGLE = '''jn_zeros(0, 5) jn_zeros(3, 6) jnp_zeros(0, 4) jnp_zeros(2, 5) yn_zeros(1, 5) ynp_zeros(2, 4) jnyn_zeros(1, 3) jnjnp_zeros(40) y1_zeros(3) y1p_zeros(3) kelvin_zeros(3) ber_zeros(4) ai_zeros(6) bi_zeros(5)
    jvp(1.5,2.0,2) yvp(1,2.0,1) ivp(2,1.5,3) kvp(1,1.5,2) h1vp(1,2.0,1) h2vp(1,2.0,2) spherical_in(2,1.5) spherical_in(1,1.5,True) spherical_kn(2,1.5) spherical_kn(0,1.5,True) riccati_jn(4,2.5) riccati_yn(4,2.5) lmbda(3,1.5) lmbda(2.5,1.5)
    roots_jacobi(6,0.5,1) roots_jacobi(5,0,0,True) roots_genlaguerre(7,0.5) roots_gegenbauer(6,1.5) roots_hermitenorm(7) roots_chebyt(5) roots_chebyu(5) roots_chebyc(5,True) roots_chebys(5,True) roots_sh_legendre(5) roots_sh_chebyt(5) roots_sh_chebyu(5)
    roots_sh_jacobi(5,3,1.5,True) roots_jacobi(80,-0.5,0.3) lqn(4,0.5) lqn(5,1.5) lqn(4,20.0) euler(12) euler(0) factorialk(9,3) factorialk(9,3,exact=True) geterr()'''.split('\n')
SINGLE = [e.replace('@', ' ') for line in SINGLE for e in __import__('re').sub(r', +', ',', line).split()]
ORTHO = dict(legendre=(), chebyt=(), chebyu=(), chebyc=(), chebys=(), laguerre=(), hermite=(), hermitenorm=(), sh_legendre=(), sh_chebyt=(), sh_chebyu=(), jacobi=(0.5, 1.5), sh_jacobi=(3, 1.5), genlaguerre=(0.5,), gegenbauer=(1.5,))


def flat(v):
    if isinstance(v, (tuple, list)): return [flat(x) for x in v]
    return N.asarray(v.tolist() if hasattr(v, 'tolist') else v)


def error(a, b, scale=None):
    """The largest relative error; infinities and NaNs have to agree"""
    if isinstance(b, list): return max(map(error, a, b), default=0) if len(a) == len(b) else N.inf
    if a.shape != b.shape: return N.inf
    ok = N.isfinite(b)
    if (N.isfinite(a) != ok).any(): return N.inf
    return float((N.abs(a[ok] - b[ok]) / N.maximum(N.abs(b[ok]), 1e-3)).max(initial=0))


def measure(name):
    args, _ = CASES[name]
    with warnings.catch_warnings(): warnings.simplefilter('ignore'); b = getattr(S, name)(*args)
    return error(flat(getattr(W, name)(*(V.array(a.tolist()) for a in args))), flat(b))


@pytest.mark.parametrize('name', CASES)
def test_function(name): assert measure(name) <= CASES[name][1]


@pytest.mark.parametrize('expr', SINGLE)
def test_single(expr):
    a, b = eval('W.' + expr), eval('S.' + expr)
    assert a == b if isinstance(b, dict) else error(flat(a), flat(b)) < 1e-8


@pytest.mark.parametrize('name', ORTHO)
@pytest.mark.parametrize('monic', (False, True))
def test_polynomials(name, monic):
    for n in (0, 1, 4):
        a, b = (getattr(L, name)(n, *ORTHO[name], monic=monic) for L in (W, S))
        assert error(flat(a.coeffs), flat(b.coeffs)) < 1e-9 and error(flat(a(0.3)), flat(b(0.3))) < 1e-9 and a.normcoef == pytest.approx(b.normcoef, rel=1e-10)
        if n: assert error(flat(a.weights), flat(b.weights)) < 1e-8


def test_where_scipy_is_wrong():
    """Values worked out from the definitions by quadrature or differences, where SciPy 1.18 loses digits, gives NaN or has another sign"""
    from scipy.integrate import quad
    for a, b, x in ((0.6122853326077736, 0.5007477075627609, 12.569111357684607), (2.307351160791761, 0.9264766466872789, 6.144527073825266), (0.4, -1.3, 2.0)):
        q = quad(lambda t: N.exp(-x * t ** 4) * 4 * t ** (4 * a - 1) * (1 + t ** 4) ** (b - a - 1), 0, N.inf, epsabs=0, epsrel=1e-13, limit=500)[0] / S.gamma(a)
        assert W.hyperu(a, b, x) == pytest.approx(q, rel=1e-11)
    assert W.modfresnelp(-0.7)[0].imag == pytest.approx(quad(lambda t: N.sin(t * t), -0.7, 0)[0] + N.sqrt(N.pi / 8), rel=1e-12)
    assert W.besselpoly(-1.66, 1.7, 4) == pytest.approx(quad(lambda x: x ** 1.7 * S.jv(4, 2 * -1.66 * x), 0, 1)[0], rel=1e-11)
    z, d = W.y0_zeros(3); assert error(flat(z), flat(S.y0_zeros(3)[0])) < 1e-9 and error(flat(d.real), -S.y1(flat(z).real)) < 1e-9


def test_errors_can_be_reported():
    with W.errstate(all='raise'), pytest.raises(W.SpecialFunctionError): W.spence(-1.0)
    with W.errstate(singular='warn'), pytest.warns(W.SpecialFunctionWarning): W.gammaln(0.0)
    assert W.spence(-1.0) != W.spence(-1.0) and W.geterr()['domain'] == 'ignore'


def test_tensors_and_single_precision():
    import vectorphile as vp
    r = W.struve(1, vp.tensor([1.0, 2.0])); assert type(r).__name__ == 'Tensor'
    assert str(W.spence(V.array([0.5], dtype='float32')).dtype) == 'float32'


if __name__ == '__main__':
    for n in CASES:
        try: e = measure(n)
        except Exception as x: e = repr(x)[:120]
        if isinstance(e, str) or e > CASES[n][1]: print(n, e, CASES[n][1])
