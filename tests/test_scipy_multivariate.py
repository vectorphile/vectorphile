"""scipy.stats: distributions of vectors and the Anderson-Darling test, against SciPy"""
import numpy as N
import pytest

S = pytest.importorskip('scipy.stats')
import vectorphile.numpy as np
from vectorphile.scipy import stats as V

R = N.random.default_rng(0)
A = R.normal(size=(3, 3)); C = A @ A.T + N.eye(3); M = R.normal(size=3); X = R.normal(size=(6, 3))
v = lambda a: np.asarray(N.asarray(a).tolist())
def same(a, b, tol=1e-10): assert N.allclose(N.asarray(a.tolist() if hasattr(a, 'tolist') else a, float), N.asarray(b, float), rtol=tol, atol=tol)


def test_normal():
    a, b = V.multivariate_normal(v(M), v(C)), S.multivariate_normal(M, C)
    same(a.pdf(v(X)), b.pdf(X)); same(a.logpdf(v(X[0])), b.logpdf(X[0])); same(a.entropy(), b.entropy()); same(V.multivariate_normal.pdf(v(X[:, 0])), S.multivariate_normal.pdf(X[:, 0]))
    flat = N.diag([1.0, 2.0, 0.0]); p = N.array([[.3, .4, 0.0], [.3, .4, 1.0]]); same(V.multivariate_normal.pdf(v(p), None, v(flat), allow_singular=True), S.multivariate_normal.pdf(p, None, flat, allow_singular=True))
    with pytest.raises(Exception): V.multivariate_normal.pdf(v(p), None, v(flat))
    m, c = V.multivariate_normal.fit(v(X)); w = S.multivariate_normal.fit(X); same(m, w[0]); same(c, w[1])
    r = N.asarray(a.rvs(40000, random_state=1).tolist()); same(r.mean(0), M, 0.06); same(N.cov(r.T), C, 0.12); assert a.rvs().shape == (3,)


def test_t_multinomial_dirichlet():
    same(V.multivariate_t.logpdf(v(X), v(M), v(C), 4), S.multivariate_t.logpdf(X, M, C, 4)); assert V.multivariate_t.rvs(v(M), v(C), 5, size=7, random_state=0).shape == (7, 3)
    p = [.2, .3, .5]; k = N.array([[3, 4, 3], [0, 0, 10], [1, 1, 1]]); same(V.multinomial.pmf(v(k), 10, p), S.multinomial.pmf(k, 10, p)); same(V.multinomial.cov(10, p), S.multinomial.cov(10, p)); assert N.asarray(V.multinomial.rvs(10, p, 5, random_state=0).tolist()).sum(1).tolist() == [10] * 5
    a = [1.5, 2.5, 3.0]; x = R.dirichlet(a, 5).T; same(V.dirichlet.logpdf(v(x), a), S.dirichlet.logpdf(x, a)); same(V.dirichlet.entropy(a), S.dirichlet.entropy(a)); same(V.dirichlet.var(a), S.dirichlet.var(a)); same(V.dirichlet.cov(a), S.dirichlet.cov(a))
    same(V.dirichlet.rvs(a, 20000, random_state=0).mean(axis=0), N.array(a) / 7, 0.01)


@pytest.mark.filterwarnings('ignore')
@pytest.mark.parametrize('dist', ['norm', 'expon', 'logistic', 'gumbel_l', 'gumbel_r'])
def test_anderson(dist):
    x = N.abs(R.normal(2, 1, 60)); a, b = V.anderson(v(x), dist), S.anderson(x, dist); same(a.statistic, b.statistic, 1e-5); same(a.critical_values, b.critical_values, 1.1e-3)
