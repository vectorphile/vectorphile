"""Native linear models and discriminant analysis, checked against closed forms and scipy."""
import math

import numpy as np
import pytest
from scipy import optimize

from vectorphile.ml import discriminant_analysis as DA
from vectorphile.ml import linear_model as L


def _reg(n=300, p=8, seed=0, noise=0.5):
    r = np.random.RandomState(seed)
    X = r.randn(n, p); w = r.randn(p); y = X @ w + 1.5 + noise * r.randn(n)
    return X, y, w


def _cls(n=400, p=5, K=3, seed=0):
    r = np.random.RandomState(seed)
    means = r.randn(K, p) * 2.5
    y = r.randint(0, K, n)
    X = means[y] + r.randn(n, p)
    return X, y


def test_linear_regression_matches_lstsq_and_weights():
    X, y, _ = _reg()
    m = L.LinearRegression().fit(X, y)
    A = np.c_[np.ones(len(X)), X]
    ref = np.linalg.lstsq(A, y, rcond=None)[0]
    assert abs(m.intercept_ - ref[0]) < 1e-10 and np.allclose(m.coef_, ref[1:], atol=1e-10)
    sw = np.random.RandomState(1).uniform(0.5, 2, len(X))
    m = L.LinearRegression().fit(X, y, sample_weight=sw)
    s = np.sqrt(sw)
    ref = np.linalg.lstsq(A * s[:, None], y * s, rcond=None)[0]
    assert np.allclose(m.coef_, ref[1:], atol=1e-9)
    two = L.LinearRegression().fit(X, np.c_[y, -y])
    assert np.allclose(np.array(two.predict(X))[:, 1], -np.array(m.fit(X, y).predict(X)), atol=1e-8)


def test_positive_least_squares_is_nnls():
    X, y, w = _reg(seed=3)
    m = L.LinearRegression(positive=True, fit_intercept=False).fit(X, y - 1.5)
    ref = optimize.nnls(X, y - 1.5)[0]
    assert np.all(np.array(m.coef_) >= 0) and np.allclose(m.coef_, ref, atol=1e-8)


def test_ridge_closed_form_primal_and_dual():
    for n, p in ((200, 10), (20, 60)):
        X, y, _ = _reg(n, p)
        a = 2.5
        m = L.Ridge(alpha=a).fit(X, y)
        Xc = X - X.mean(0); yc = y - y.mean()
        ref = np.linalg.solve(Xc.T @ Xc + a * np.eye(p), Xc.T @ yc)
        assert np.allclose(m.coef_, ref, atol=1e-9)
        assert abs(m.intercept_ - (y.mean() - X.mean(0) @ ref)) < 1e-9


def test_ridge_classifier():
    X, y = _cls()
    m = L.RidgeClassifier().fit(X, y)
    assert m.score(X, y) > 0.9 and len(m.coef_) == 3
    yb = (y == 1).astype(int)
    mb = L.RidgeClassifier().fit(X, yb)
    assert len(mb.coef_) == 1 and mb.score(X, yb) > 0.85


@pytest.mark.parametrize('l1_ratio', [1.0, 0.5])
def test_elastic_net_kkt(l1_ratio):
    X, y, _ = _reg(200, 12, seed=2)
    a = 0.3
    m = L.ElasticNet(alpha=a, l1_ratio=l1_ratio, tol=1e-10, max_iter=100000).fit(X, y)
    n = len(X); w = np.array(m.coef_)
    Xc = X - X.mean(0); yc = y - y.mean()
    g = Xc.T @ (yc - Xc @ w) / n - a * (1 - l1_ratio) * w          # = a * l1 * subgradient(|w|)
    lam = a * l1_ratio
    on = np.abs(w) > 1e-10
    assert np.allclose(g[on], lam * np.sign(w[on]), atol=1e-6)
    assert np.all(np.abs(g[~on]) <= lam + 1e-6)
    lasso = L.Lasso(alpha=5.0).fit(X, y)
    assert sum(abs(c) < 1e-12 for c in lasso.coef_) > 0


def _logistic_objective(W, b, X, y, alpha, l1r):
    K = len(np.unique(y))
    if K == 2:
        z = X @ W[0] + b[0]; f = np.sum(np.logaddexp(0, z) - y * z)
    else:
        Z = X @ W.T + b; f = np.sum(np.logaddexp.reduce(Z, axis=1) - Z[np.arange(len(y)), y])
    return f + alpha * (l1r * np.abs(W).sum() + 0.5 * (1 - l1r) * (W ** 2).sum())


@pytest.mark.parametrize('l1r,K', [(0.0, 2), (0.0, 3), (1.0, 2), (0.5, 3)])
def test_logistic_regression_reaches_the_optimum(l1r, K):
    X, y = _cls(300, 6, K, seed=4)
    a = 0.7
    m = L.LogisticRegression(alpha=a, l1_ratio=l1r, max_iter=500).fit(X, y)
    W, b = np.array(m.coef_), np.array(m.intercept_)
    f = _logistic_objective(W, b, X, y, a, l1r)
    rows = 1 if K == 2 else K
    if l1r == 0.0:   # smooth: compare with scipy's optimum
        def obj(t):
            return _logistic_objective(t[:rows * 6].reshape(rows, 6), t[rows * 6:], X, y, a, 0.0)
        ref = optimize.minimize(obj, np.zeros(rows * 7), method='L-BFGS-B', options={'maxiter': 5000, 'gtol': 1e-10}).fun
        assert f <= ref + 1e-5
    else:            # perturbations do not improve the objective
        rng = np.random.RandomState(0)
        for _ in range(20):
            d = rng.randn(*W.shape) * 1e-3
            assert _logistic_objective(W + d, b, X, y, a, l1r) >= f - 1e-9
    P = np.array(m.predict_proba(X))
    assert np.allclose(P.sum(1), 1) and m.score(X, y) > 0.8
    assert np.allclose(np.exp(m.predict_log_proba(X)), P, atol=1e-10)


def test_logistic_regression_old_spelling():
    X, y = _cls(200, 4, 2, seed=1)
    a = L.LogisticRegression(C=0.5).fit(X, y)
    b = L.LogisticRegression(alpha=2.0).fit(X, y)
    assert np.allclose(a.coef_, b.coef_, atol=1e-8)
    c = L.LogisticRegression(penalty='l1', C=0.5).fit(X, y)
    assert np.abs(np.array(c.coef_)).sum() < np.abs(np.array(a.coef_)).sum()


@pytest.mark.parametrize('loss', ['hinge', 'log_loss', 'modified_huber', 'squared_hinge', 'perceptron'])
def test_sgd_classifier(loss):
    X, y = _cls(600, 5, 3, seed=5)
    m = L.SGDClassifier(loss=loss, random_state=0).fit(X, y)
    assert m.score(X, y) > 0.85
    if loss in ('log_loss', 'modified_huber'):
        assert np.allclose(np.array(m.predict_proba(X)).sum(1), 1)


@pytest.mark.parametrize('loss', ['squared_error', 'huber', 'epsilon_insensitive', 'squared_epsilon_insensitive'])
def test_sgd_regressor(loss):
    X, y, _ = _reg(800, 5, seed=6)
    m = L.SGDRegressor(loss=loss, random_state=0, max_iter=3000, epsilon=0.1 if 'eps' in loss else 1.35).fit(X, y)
    assert m.score(X, y) > 0.9


def test_sgd_options():
    X, y = _cls(800, 5, 2, seed=7)
    for kw in (dict(penalty='l1'), dict(penalty='elasticnet'), dict(average=True), dict(early_stopping=True),
               dict(learning_rate='adaptive', eta0=0.1), dict(learning_rate='pa1', penalty=None, eta0=1.0),
               dict(class_weight='balanced')):
        assert L.SGDClassifier(random_state=0, **kw).fit(X, y).score(X, y) > 0.85, kw
    assert L.Perceptron().fit(X, y).score(X, y) > 0.85
    assert L.PassiveAggressiveClassifier(random_state=0).fit(X, y).score(X, y) > 0.85
    Xr, yr, _ = _reg(500, 4, seed=8)
    assert L.PassiveAggressiveRegressor(random_state=0).fit(Xr, yr).score(Xr, yr) > 0.8


def test_bayesian_ridge_and_ard():
    X, y, w = _reg(300, 6, seed=9, noise=0.3)
    b = L.BayesianRidge(compute_score=True).fit(X, y)
    assert np.allclose(b.coef_, w, atol=0.1) and b.alpha_ > 1
    mean, std = b.predict(X[:5], return_std=True)
    assert len(std) == 5 and all(s > 0 for s in std)
    Xs = np.c_[X, np.random.RandomState(1).randn(300, 6)]
    a = L.ARDRegression().fit(Xs, y)
    assert np.allclose(a.coef_[:6], w, atol=0.1) and np.all(np.abs(a.coef_[6:]) < 0.1)
    _, s2 = a.predict(Xs[:3], return_std=True)
    assert len(s2) == 3


def test_robust_regressors_ignore_outliers():
    X, y, w = _reg(400, 3, seed=10, noise=0.1)
    yo = y.copy(); yo[:40] += 50
    for m in (L.HuberRegressor(max_iter=500), L.RANSACRegressor(random_state=0), L.TheilSenRegressor(random_state=0)):
        m.fit(X, yo)
        coef = m.estimator_.coef_ if hasattr(m, 'estimator_') else m.coef_
        assert np.allclose(coef, w, atol=0.15), type(m).__name__
    h = L.HuberRegressor(max_iter=500).fit(X, yo)
    assert sum(h.outliers_[:40]) >= 38


@pytest.mark.parametrize('kernel', ['linear', 'rbf', 'poly', 'laplacian', 'sigmoid', 'cosine'])
def test_kernel_ridge_closed_form(kernel):
    X, y, _ = _reg(120, 4, seed=11)
    m = L.KernelRidge(alpha=0.5, kernel=kernel, gamma=0.2).fit(X, y)
    Kx = np.array(L.pairwise_kernels(X, metric=kernel, gamma=0.2))
    if kernel == 'rbf':
        ref = np.exp(-0.2 * ((X[:, None] - X[None]) ** 2).sum(-1))
        assert np.allclose(Kx, ref, atol=1e-12)
    if kernel == 'laplacian':
        assert np.allclose(Kx, np.exp(-0.2 * np.abs(X[:, None] - X[None]).sum(-1)), atol=1e-12)
    dual = np.linalg.solve(Kx + 0.5 * np.eye(len(X)), y)
    assert np.allclose(m.dual_coef_, dual, atol=1e-7)
    assert np.allclose(m.predict(X[:7]), Kx[:7] @ dual, atol=1e-7)


def _lda_reference(X, y):
    K = np.unique(y); pri = np.array([np.mean(y == k) for k in K])
    mu = np.array([X[y == k].mean(0) for k in K])
    S = sum(pri[i] * np.cov(X[y == k].T, bias=True) for i, k in enumerate(K))
    W = np.linalg.solve(S, mu.T).T
    b = -0.5 * np.sum(W * mu, 1) + np.log(pri)
    return X @ W.T + b


@pytest.mark.parametrize('solver', ['svd', 'lsqr', 'eigen'])
def test_lda_matches_gaussian_posterior(solver):
    X, y = _cls(500, 4, 3, seed=12)
    m = DA.LinearDiscriminantAnalysis(solver=solver).fit(X, y)
    ref = _lda_reference(X, y)
    Pref = np.exp(ref - ref.max(1, keepdims=True)); Pref /= Pref.sum(1, keepdims=True)
    assert np.allclose(m.predict_proba(X), Pref, atol=1e-8)
    if solver != 'lsqr':
        T = np.array(m.transform(X))
        assert T.shape == (500, 2)
        assert abs(sum(m.explained_variance_ratio_) - 1) < 1e-8


def test_lda_shrinkage_and_binary():
    X, y = _cls(300, 6, 2, seed=13)
    for sh in ('auto', 0.3):
        m = DA.LinearDiscriminantAnalysis(solver='lsqr', shrinkage=sh).fit(X, y)
        assert m.score(X, y) > 0.9 and len(m.coef_) == 1
    with pytest.raises(NotImplementedError):
        DA.LinearDiscriminantAnalysis(shrinkage=0.1).fit(X, y)


def test_qda_matches_gaussian_posterior():
    X, y = _cls(600, 3, 3, seed=14)
    m = DA.QuadraticDiscriminantAnalysis(store_covariance=True).fit(X, y)
    logp = []
    for k in range(3):
        Xk = X[y == k]; mu = Xk.mean(0); C = np.cov(Xk.T, bias=True)
        d = X - mu
        logp.append(-0.5 * (np.sum(d @ np.linalg.inv(C) * d, 1) + np.log(np.linalg.det(C))) + np.log(np.mean(y == k)))
    logp = np.array(logp).T
    P = np.exp(logp - logp.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
    assert np.allclose(m.predict_proba(X), P, atol=1e-8)
    assert np.allclose(m.covariance_[0], np.cov(X[y == 0].T, bias=True), atol=1e-10)
    e = DA.QuadraticDiscriminantAnalysis(solver='eigen', shrinkage=0.1).fit(X, y)
    r = DA.QuadraticDiscriminantAnalysis(reg_param=0.5).fit(X, y)
    assert e.score(X, y) > 0.9 and r.score(X, y) > 0.9


def test_qda_rank_deficient_raises():
    X = np.random.RandomState(0).randn(20, 30); y = np.r_[np.zeros(10), np.ones(10)]
    with pytest.raises(ValueError):
        DA.QuadraticDiscriminantAnalysis().fit(X, y)


def test_params_and_clone():
    from vectorphile.ml._base import clone
    for m in (L.Ridge(alpha=3), L.LogisticRegression(alpha=0.2, l1_ratio=0.5), L.SGDClassifier(loss='log_loss'),
              L.Lasso(alpha=0.2), DA.LinearDiscriminantAnalysis(solver='lsqr'), L.KernelRidge(kernel='rbf')):
        c = clone(m)
        assert c.get_params() == m.get_params()
    assert 'l1_ratio' not in L.Lasso().get_params()
