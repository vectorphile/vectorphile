"""MLPClassifier / MLPRegressor on vectorphile's native _vp_nn kernels."""
import array
import math
import warnings

import numpy as np
import pytest

from vectorphile.neural_network import MLPClassifier, MLPRegressor
from vectorphile._core import _vp_nn as N


def _data(n=600, p=8, k=3, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(scale=3, size=(k, p))
    y = np.arange(n) % k
    return centers[y] + rng.normal(size=(n, p)), y


def _numeric_grad(units, P, X, Y, act, out, loss, alpha, sw=None):
    n, p = X.shape; K = Y.shape[1]
    f = lambda q: N.loss_grad(X, n, p, Y, K, sw, array.array('i', units), q, act, out, loss, alpha)[0]
    g = np.empty_like(P); h = 1e-6
    for i in range(len(P)):
        a, b = P.copy(), P.copy(); a[i] += h; b[i] -= h
        g[i] = (f(a) - f(b)) / (2 * h)
    return g


@pytest.mark.parametrize('act,out,loss', [(3, 2, 1), (2, 1, 2), (1, 0, 0), (0, 3, 3)])
def test_native_gradient_matches_finite_differences(act, out, loss):
    rng = np.random.default_rng(1)
    X = rng.normal(size=(40, 5)); units = [5, 7, 4, 3]
    if out == 2:
        Y = np.eye(3)[rng.integers(0, 3, 40)]
    elif out == 1:
        Y = rng.integers(0, 2, (40, 3)).astype(float)
    elif out == 3:
        Y = rng.poisson(2.0, (40, 3)).astype(float)
    else:
        Y = rng.normal(size=(40, 3))
    n_par = sum(a * b + b for a, b in zip(units[:-1], units[1:]))
    P = rng.normal(scale=0.3, size=n_par)
    if act == 3:                                        # keep relu units away from the kink
        P[:5 * 7] += 0.0
    sw = rng.uniform(0.5, 2.0, 40)
    _, g = N.loss_grad(X, 40, 5, Y, 3, sw, array.array('i', units), P, act, out, loss, 0.1)
    g = np.frombuffer(g)
    num = _numeric_grad(units, P, X, Y, act, out, loss, 0.1, sw)
    assert np.allclose(g, num, atol=1e-6, rtol=1e-4)


@pytest.mark.parametrize('solver', ['adam', 'sgd', 'lbfgs'])
def test_classifier_solvers(solver):
    X, y = _data()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = MLPClassifier((20,), solver=solver, random_state=0, max_iter=300, learning_rate_init=0.01 if solver == 'sgd' else 0.001).fit(X, y)
    assert m.score(X, y) > 0.97
    P = np.asarray(m.predict_proba(X))
    assert P.shape == (len(X), 3) and np.allclose(P.sum(1), 1)
    assert list(np.asarray(m.classes_)[P.argmax(1)]) == m.predict(X)
    assert len(m.coefs_) == 2 and np.asarray(m.coefs_[0]).shape == (8, 20)
    assert m.out_activation_ == 'softmax' and m.n_layers_ == 3


def test_binary_string_labels_and_multilabel():
    X, y = _data(k=2)
    lab = np.where(y == 1, 'yes', 'no')
    m = MLPClassifier((10,), random_state=0, max_iter=300).fit(X, lab)
    assert m.out_activation_ == 'logistic' and m.score(X, lab) > 0.97
    assert set(m.predict(X)) <= {'yes', 'no'}
    Y = np.c_[y, 1 - y, (X[:, 0] > 0).astype(int)]
    ml = MLPClassifier((30,), random_state=0, max_iter=500).fit(X, Y)
    pred = np.asarray(ml.predict(X))
    assert pred.shape == Y.shape and (pred == Y).mean() > 0.9


def test_early_stopping_and_partial_fit():
    X, y = _data(n=1000)
    m = MLPClassifier((20,), early_stopping=True, random_state=0, max_iter=500).fit(X, y)
    assert m.n_iter_ < 500 and m.best_validation_score_ > 0.95 and len(m.validation_scores_) == m.n_iter_
    pf = MLPClassifier((20,), random_state=0, learning_rate_init=0.01)
    for _ in range(20):
        for chunk in np.array_split(np.arange(len(X)), 5):
            pf.partial_fit(X[chunk], y[chunk], classes=[0, 1, 2])
    assert pf.score(X, y) > 0.95
    with pytest.raises(ValueError):
        MLPClassifier().partial_fit(X, y)


def test_regressor():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(800, 5)); y = np.sin(X[:, 0]) + X[:, 1] ** 2 * 0.5 + 0.05 * rng.normal(size=800)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for solver in ('adam', 'lbfgs'):
            r = MLPRegressor(hidden_layer_sizes=(50,), solver=solver, random_state=0, max_iter=500).fit(X, y)
            assert r.score(X, y) > 0.95
            assert isinstance(r.predict(X[:3])[0], float)
    r2 = MLPRegressor(hidden_layer_sizes=(30,), random_state=0, max_iter=400).fit(X, np.c_[y, -y])
    assert np.asarray(r2.predict(X)).shape == (800, 2) and r2.score(X, np.c_[y, -y]) > 0.9
    yp = rng.poisson(np.exp(0.5 * X[:, 0]))
    rp = MLPRegressor(loss='poisson', hidden_layer_sizes=(10,), random_state=0, max_iter=300).fit(X, yp)
    assert min(rp.predict(X)) > 0


def test_weights_and_warm_start():
    X, y = _data()
    w = np.where(y == 0, 5.0, 1.0)
    m = MLPClassifier((10,), random_state=0, max_iter=50).fit(X, y, sample_weight=w)
    assert m.score(X, y) > 0.9
    ws = MLPClassifier((10,), random_state=0, max_iter=5, warm_start=True)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        ws.fit(X, y); first = ws.n_iter_; ws.fit(X, y)
    assert ws.n_iter_ == first + 5
    assert len(ws.loss_curve_) == ws.n_iter_
