"""nu-SVM, one-class SVM and linear SVMs on the native solvers."""
import numpy as np
import pytest
from scipy import optimize

from vectorphile.ml import svm as S


def _cls(n=300, p=4, K=2, seed=0):
    r = np.random.RandomState(seed)
    m = r.randn(K, p) * 2
    y = r.randint(0, K, n)
    return m[y] + r.randn(n, p), y


@pytest.mark.parametrize('nu', [0.1, 0.3, 0.6])
def test_nusvc_nu_bounds_support_vectors(nu):
    X, y = _cls(seed=1)
    m = S.NuSVC(nu=nu).fit(X, y)
    assert len(m.support_) >= nu * len(X) - 2
    assert m.score(X, y) > 0.85
    d = np.array(m.decision_function(X))
    assert np.all((d > 0) == (np.array(m.predict(X)) == 1))


def test_nusvc_multiclass_probability_and_infeasible():
    X, y = _cls(300, 4, 3, seed=2)
    m = S.NuSVC(nu=0.2, probability=True).fit(X, y)
    P = np.array(m.predict_proba(X))
    assert np.allclose(P.sum(1), 1) and m.score(X, y) > 0.85
    yb = np.r_[np.zeros(95), np.ones(5)].astype(int)
    with pytest.raises(ValueError):
        S.NuSVC(nu=0.5).fit(np.random.RandomState(0).randn(100, 2), yb)


def test_nusvr():
    r = np.random.RandomState(3)
    X = r.uniform(-3, 3, (300, 2)); y = np.sin(X[:, 0]) + 0.1 * X[:, 1] + 0.05 * r.randn(300)
    m = S.NuSVR(nu=0.3, C=10).fit(X, y)
    assert m.score(X, y) > 0.95
    assert len(m.support_) >= 0.3 * 300 - 2


def test_one_class_svm_outlier_fraction():
    r = np.random.RandomState(4)
    X = r.randn(500, 3)
    for nu in (0.05, 0.2):
        m = S.OneClassSVM(nu=nu, gamma=0.2).fit(X)
        frac = np.mean(np.array(m.predict(X)) == -1)
        assert abs(frac - nu) < 0.03
        far = m.predict(np.full((1, 3), 8.0))
        assert far == [-1]
        assert np.allclose(np.array(m.score_samples(X)) - m.offset_, m.decision_function(X))


def _sq_hinge(W, X, y, C):
    w, b = W[:-1], W[-1]
    m = np.maximum(0, 1 - y * (X @ w + b))
    return 0.5 * W @ W + C * np.sum(m * m)


@pytest.mark.parametrize('dual', [True, False])
def test_linear_svc_reaches_optimum(dual):
    X, y = _cls(400, 5, 2, seed=5)
    yy = 2 * y - 1
    m = S.LinearSVC(C=0.5, dual=dual, tol=1e-8, max_iter=20000).fit(X, y)
    W = np.r_[m.coef_[0], m.intercept_[0]]
    ref = optimize.minimize(_sq_hinge, np.zeros(6), args=(X, yy, 0.5), method='L-BFGS-B', options={'gtol': 1e-10, 'maxiter': 5000})
    assert _sq_hinge(W, X, yy, 0.5) <= ref.fun + 1e-5


def test_linear_svc_variants():
    X, y = _cls(500, 6, 3, seed=6)
    for kw in (dict(), dict(loss='hinge'), dict(penalty='l1', dual=False), dict(class_weight='balanced', C=0.1)):
        m = S.LinearSVC(**kw).fit(X, y)
        assert m.score(X, y) > 0.85 and len(m.coef_) == 3, kw
    l1 = S.LinearSVC(penalty='l1', dual=False, C=0.01).fit(X, y)
    assert sum(abs(v) < 1e-10 for r in l1.coef_ for v in r) > 0


@pytest.mark.parametrize('loss', ['epsilon_insensitive', 'squared_epsilon_insensitive'])
def test_linear_svr(loss):
    r = np.random.RandomState(7)
    X = r.randn(400, 5); w = r.randn(5); y = X @ w + 2 + 0.1 * r.randn(400)
    m = S.LinearSVR(loss=loss, C=10, max_iter=20000, tol=1e-6).fit(X, y)
    assert np.allclose(m.coef_, w, atol=0.05) and abs(m.intercept_ - 2) < 0.1
