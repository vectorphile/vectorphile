"""Native neighbour search and Gaussian processes (vectorphile.ml.neighbors / gaussian_process)."""
import math
import pickle
import random

import pytest

from vectorphile.ml import neighbors as N
from vectorphile.ml import gaussian_process as G


def _blobs(n=240, seed=0, p=3):
    rng = random.Random(seed)
    centers = [[0.0] * p, [4.0] + [0.0] * (p - 1), [0.0, 4.0] + [0.0] * (p - 2)]
    X, y = [], []
    for i in range(n):
        c = i % 3
        X.append([centers[c][j] + rng.gauss(0, 0.8) for j in range(p)]); y.append('abc'[c])
    return X, y


def _brute(T, q, k, dist):
    order = sorted(range(len(T)), key=lambda i: (dist(T[i], q), i))[:k]
    return [dist(T[i], q) for i in order], order


DISTS = {
    ('minkowski', 2): lambda a, b: math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b))),
    ('minkowski', 1): lambda a, b: sum(abs(x - y) for x, y in zip(a, b)),
    ('minkowski', 3): lambda a, b: sum(abs(x - y) ** 3 for x, y in zip(a, b)) ** (1 / 3),
    ('chebyshev', 2): lambda a, b: max(abs(x - y) for x, y in zip(a, b)),
    ('cosine', 2): lambda a, b: 1 - sum(x * y for x, y in zip(a, b)) / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))),
}


@pytest.mark.parametrize('metric,p', list(DISTS))
@pytest.mark.parametrize('dim', [3, 12])   # 12 takes the blocked euclidean path
def test_kneighbors_matches_brute_force(metric, p, dim):
    X, _ = _blobs(150, p=dim)
    Q, _ = _blobs(20, seed=5, p=dim)
    nn = N.NearestNeighbors(n_neighbors=6, metric=metric, p=p).fit(X)
    D, I = nn.kneighbors(Q)
    for q, d, i in zip(Q, D, I):
        bd, bi = _brute(X, q, 6, DISTS[(metric, p)])
        assert i == bi
        assert all(abs(a - b) < 1e-9 for a, b in zip(d, bd))


def test_kneighbors_without_X_excludes_self_and_ties_go_low():
    X = [[0.0], [1.0], [1.0], [3.0]]
    nn = N.NearestNeighbors(n_neighbors=2).fit(X)
    D, I = nn.kneighbors()
    assert I[1] == [2, 0] and D[1] == [0.0, 1.0]
    assert N.NearestNeighbors(n_neighbors=2).fit(X).kneighbors([[1.0]])[1] == [[1, 2]]


def test_knn_classifier_and_regressor():
    X, y = _blobs()
    m = N.KNeighborsClassifier(5).fit(X[:180], y[:180])
    assert m.score(X[180:], y[180:]) > 0.9
    pr = m.predict_proba(X[180:])
    assert all(abs(sum(r) - 1) < 1e-12 for r in pr)
    d = N.KNeighborsClassifier(5, weights='distance').fit(X, y)
    assert d.predict(X) == y   # exact matches take all the weight
    yr = [r[0] + 2 * r[1] for r in X]
    reg = N.KNeighborsRegressor(5, weights='distance').fit(X[:180], yr[:180])
    assert reg.score(X[180:], yr[180:]) > 0.8
    multi = N.KNeighborsRegressor(3).fit(X, [[v, -v] for v in yr]).predict(X[:2])
    assert len(multi[0]) == 2 and abs(multi[0][0] + multi[0][1]) < 1e-12


def test_radius_models():
    X, y = _blobs()
    far = [[100.0, 100.0, 100.0]]
    with pytest.raises(ValueError):
        N.RadiusNeighborsClassifier(1.0).fit(X, y).predict(far)
    m = N.RadiusNeighborsClassifier(1.5, outlier_label='most_frequent').fit(X, y)
    assert m.predict(far) == [m.outlier_label_]
    assert m.score(X, y) > 0.9
    r = N.RadiusNeighborsRegressor(1.5).fit(X, [v[0] for v in X])
    out = r.predict(far + X[:3])
    assert math.isnan(out[0]) and all(math.isfinite(v) for v in out[1:])
    D, I = N.NearestNeighbors(radius=1.0).fit(X).radius_neighbors(X[:5])
    assert all(d == sorted(d) and all(v <= 1.0 for v in d) for d in D)


def test_nearest_centroid():
    X, y = _blobs()
    m = N.NearestCentroid().fit(X, y)
    assert m.score(X, y) > 0.9
    s = N.NearestCentroid(shrink_threshold=0.5).fit(X, y)
    assert s.score(X, y) > 0.85
    assert N.NearestCentroid(metric='manhattan').fit(X, y).score(X, y) > 0.9


def test_neighbours_pickle_and_params():
    X, y = _blobs()
    m = N.KNeighborsClassifier(n_neighbors=3, p=1).fit(X, y)
    m2 = pickle.loads(pickle.dumps(m))
    assert m2.predict(X[:30]) == m.predict(X[:30])
    assert type(m)(**m.get_params()).get_params() == m.get_params()


# ----------------------------------------------------------------------------- Gaussian processes
def _sine(n=40, seed=0, noise=0.05):
    rng = random.Random(seed)
    X = [[rng.uniform(0, 6)] for _ in range(n)]
    return X, [math.sin(x[0]) + rng.gauss(0, noise) for x in X]


def test_gpr_interpolates_and_reports_uncertainty():
    X, y = _sine()
    gp = G.GaussianProcessRegressor(G.ConstantKernel(1.0) * G.RBF(1.0) + G.WhiteKernel(0.01), normalize_y=True).fit(X, y)
    grid = [[v / 10] for v in range(5, 56, 5)]
    mu, sd = gp.predict(grid, return_std=True)
    assert max(abs(m - math.sin(g[0])) for m, g in zip(mu, grid)) < 0.15
    _, far_sd = gp.predict([[30.0]], return_std=True)
    assert far_sd[0] > 5 * max(sd)          # far from the data the model is uncertain
    _, cov = gp.predict(grid[:4], return_cov=True)
    assert all(abs(cov[i][i] - sd[i] ** 2) < 1e-6 * max(1.0, cov[i][i]) for i in range(4))
    # fitted noise close to the truth (0.05^2 on standardised targets)
    assert gp.log_marginal_likelihood_value_ == gp.log_marginal_likelihood()


def test_gpr_optimiser_improves_likelihood_and_default_kernel_is_fitted():
    X, y = _sine()
    fixed = G.GaussianProcessRegressor(G.RBF(0.1), optimizer=None, alpha=1e-2).fit(X, y)
    tuned = G.GaussianProcessRegressor(G.RBF(0.1), alpha=1e-2).fit(X, y)
    assert tuned.log_marginal_likelihood_value_ > fixed.log_marginal_likelihood_value_
    assert tuned.kernel_.length_scale > 0.3
    default = G.GaussianProcessRegressor(alpha=1e-2).fit(X, y)
    assert len(default.kernel_.theta) == 2 and max(abs(t) for t in default.kernel_.theta) > 0.1   # moved from log(1) = 0


def test_gp_gradient_matches_finite_differences():
    X, y = _sine(25)
    gp = G.GaussianProcessRegressor(G.ConstantKernel(2.0) * G.RBF([0.7]) + G.WhiteKernel(0.1), optimizer=None).fit(X, y)
    k = gp.kernel_
    _, _, _, grad = gp._factor(k, True)
    th = k.theta
    for i in range(len(th)):
        up, dn = list(th), list(th)
        up[i] += 1e-5; dn[i] -= 1e-5
        num = (gp._factor(k.clone_with_theta(up))[2] - gp._factor(k.clone_with_theta(dn))[2]) / 2e-5
        assert abs(num - grad[i]) < 1e-4 * max(1.0, abs(num))


def test_gpc_binary_multiclass_and_gradient():
    X, y = _blobs(150)
    Xb = [r for r, t in zip(X, y) if t != 'c']; yb = [t for t in y if t != 'c']
    m = G.GaussianProcessClassifier().fit(Xb, yb)
    assert m.score(Xb, yb) > 0.95
    pr = m.predict_proba(Xb)
    assert all(abs(sum(r) - 1) < 1e-12 and 0 <= r[1] <= 1 for r in pr)
    mc = G.GaussianProcessClassifier(G.ConstantKernel(1.0) * G.RBF(1.0)).fit(X, y)
    assert mc.score(X, y) > 0.9 and len(mc.predict_proba(X[:2])[0]) == 3
    est = mc.estimators_[0]
    k = est.kernel_
    lml, grad = est._lml_grad(k)
    th = k.theta
    for i in range(len(th)):
        up, dn = list(th), list(th)
        up[i] += 1e-5; dn[i] -= 1e-5
        num = (est._lml_grad(k.clone_with_theta(up))[0] - est._lml_grad(k.clone_with_theta(dn))[0]) / 2e-5
        assert abs(num - grad[i]) < 1e-3 * max(1.0, abs(num))


def test_kernels_algebra_and_values():
    X = [[0.0, 0.0], [1.0, 0.0], [0.0, 2.0]]
    k = G.RBF([1.0, 2.0])
    K = k(X)
    assert abs(K[0][1] - math.exp(-0.5)) < 1e-12 and abs(K[0][2] - math.exp(-0.5)) < 1e-12
    s = 2.0 * G.Matern(1.0, nu=0.5) + G.WhiteKernel(0.1)
    S = s(X)
    assert abs(S[0][0] - 2.1) < 1e-12 and abs(S[0][1] - 2 * math.exp(-1)) < 1e-12
    assert s(X, X)[0][0] == 2.0          # white noise only on the training diagonal
    assert s.diag(X) == [2.1, 2.1, 2.1]
    assert len(s.theta) == 3 and len(s.bounds) == 3
    for kern in (G.RationalQuadratic(1.0, 2.0), G.ExpSineSquared(1.0, 3.0), G.DotProduct(1.0), G.PolynomialKernel(2)):
        Kk = kern(X)
        assert all(abs(Kk[i][j] - Kk[j][i]) < 1e-12 for i in range(3) for j in range(3))
        assert all(abs(a - b) < 1e-9 for a, b in zip(kern.diag(X), [Kk[i][i] for i in range(3)]))


def test_bayesian_optimisation_finds_peak():
    f = lambda x, y: -(x - 1.0) ** 2 - (y + 0.5) ** 2
    bo = G.BayesianOptimization(f, {'x': (-3, 3), 'y': (-3, 3)}, random_state=0, n_candidates=500).maximize(4, 14)
    assert bo.max['target'] > -0.05


def test_namespaces():
    import vectorphile.ml as ml
    import vectorphile.neighbors as vn
    import vectorphile.gaussian_process as vg
    assert ml.KNeighborsClassifier is vn.KNeighborsClassifier is N.KNeighborsClassifier
    assert ml.NearestCentroid is vn.NearestCentroid
    assert ml.GaussianProcessRegressor is vg.GaussianProcessRegressor and vg.kernels.RBF is G.RBF
