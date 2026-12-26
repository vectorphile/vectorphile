"""Datasets, regression-tree criteria, forest bootstrap and method availability."""
import array
import math
import pickle
import random

import pytest

import vectorphile.ml as ml
from vectorphile.ml import datasets as D


def test_bundled_loaders_shapes_and_names():
    for f, shape, k in [(D.load_iris, (150, 4), 3), (D.load_wine, (178, 13), 3), (D.load_breast_cancer, (569, 30), 2),
                        (D.load_digits, (1797, 64), 10)]:
        b = f()
        assert b.data.shape == shape
        assert len(b.target) == shape[0] and len(set(b.target)) == k
        assert len(b.feature_names) == shape[1]
    d = D.load_digits()
    assert len(d.images) == 1797 and len(d.images[0]) == 8 and len(d.images[0][0]) == 8
    X, y = D.load_diabetes(return_X_y=True)
    assert X.shape == (442, 10)
    col = X.column(0)
    assert abs(sum(col)) < 1e-9 and abs(sum(v * v for v in col) - 1.0) < 1e-9   # centred, unit norm (scaled=True)
    assert D.load_diabetes(scaled=False).data.row(0)[0] == 59.0


def test_loader_as_frame():
    b = D.load_iris(as_frame=True)
    assert b.frame.shape == (150, 5)
    assert b.frame.columns[-1] == 'target'
    assert b.data.shape == (150, 4)


def test_generators():
    X, y = D.make_classification(300, 8, n_informative=4, n_classes=3, random_state=0)
    assert X.shape == (300, 8) and set(y) == {0, 1, 2}
    X2, y2 = D.make_classification(300, 8, n_informative=4, n_classes=3, random_state=0)
    assert X.tolist() == X2.tolist() and y == y2   # seeded
    X, y, coef = D.make_regression(100, 5, n_informative=2, coef=True, random_state=1)
    assert sum(1 for c in coef if c != 0) == 2
    fit = ml.LinearRegression().fit(X, y)
    assert ml.r2_score(y, fit.predict(X)) > 0.999999
    X, y = D.make_blobs(90, 3, centers=3, random_state=0)
    assert X.shape == (90, 3) and sorted(set(y)) == [0, 1, 2] and y.count(0) == 30
    X, y = D.make_moons(101, noise=0.05, random_state=0)
    assert X.shape == (101, 2) and y.count(0) == 50
    X, y = D.make_circles(100, factor=0.3, random_state=0)
    r = [math.hypot(*row) for row in X.tolist()]
    assert all((abs(v - 1) < 1e-9) if c == 0 else (abs(v - 0.3) < 1e-9) for v, c in zip(r, y))
    X, y = D.make_friedman1(50, random_state=0)
    assert X.shape == (50, 10)
    L = D.make_low_rank_matrix(20, 10, effective_rank=3, random_state=0)
    assert L.shape == (20, 10)


def test_arff_parser():
    attrs, rows = D._parse_arff("""% comment
@relation t
@attribute 'a b' numeric
@attribute c {x,y}
@attribute s string
@data
1.5,x,'hello, world'
?,y,"it\\'s"
2,?,plain
""")
    assert [a[0] for a in attrs] == ['a b', 'c', 's']
    assert rows[0] == [1.5, 'x', 'hello, world']
    assert math.isnan(rows[1][0]) and rows[1][2] == "it's"
    assert rows[2][1] is None


def _data(n=400, seed=0):
    r = random.Random(seed)
    X = [[r.random() * 4, r.random() * 4, r.random()] for _ in range(n)]
    y = [abs(math.sin(a) * 3 + b + r.gauss(0, 0.2)) for a, b, _ in X]
    return X, y


@pytest.mark.parametrize('crit', ['squared_error', 'friedman_mse', 'absolute_error', 'poisson'])
def test_regression_tree_criteria(crit):
    X, y = _data()
    t = ml.DecisionTreeRegressor(criterion=crit, max_depth=5, random_state=0).fit(X, y)
    assert ml.r2_score(y, t.predict(X)) > 0.8
    pickle.loads(pickle.dumps(t))


def test_absolute_error_leaf_is_weighted_median():
    X = [[0.0], [0.0], [0.0], [1.0], [1.0]]
    y = [1.0, 2.0, 10.0, 5.0, 7.0]
    t = ml.DecisionTreeRegressor(criterion='absolute_error', max_depth=1).fit(X, y)
    assert t.predict([[0.0], [1.0]]) == [2.0, 6.0]
    t = ml.DecisionTreeRegressor(criterion='absolute_error', max_depth=0).fit(X, y, sample_weight=[1, 1, 5, 1, 1])
    assert t.predict([[0.0]]) == [10.0]


def test_poisson_rejects_negative_targets():
    with pytest.raises(ValueError):
        ml.DecisionTreeRegressor(criterion='poisson').fit([[0.0], [1.0]], [1.0, -1.0])


def test_zero_weight_rows_are_ignored():
    X = [[0.0], [1.0], [2.0], [3.0]]
    y = [0.0, 0.0, 100.0, 1.0]
    t = ml.DecisionTreeRegressor().fit(X, y, sample_weight=[1, 1, 0, 1])
    assert t.predict([[0.0], [3.0]]) == [0.0, 1.0]


def test_native_bootstrap_counts():
    from vectorphile._core import _vp_tree as T
    c = array.array('d'); c.frombytes(T.bootstrap(1000, 1000, 7))
    assert sum(c) == 1000 and all(v >= 0 for v in c)
    assert 0.55 < sum(1 for v in c if v > 0) / 1000 < 0.72   # about 1 - 1/e of the rows are drawn
    w = array.array('d', [2.0] * 1000)
    c2 = array.array('d'); c2.frombytes(T.bootstrap(1000, 1000, 7, w))
    assert list(c2) == [2 * v for v in c]


@pytest.mark.parametrize('cls', [ml.RandomForestRegressor, ml.ExtraTreesRegressor])
def test_forest_regression_criteria(cls):
    X, y = _data(300)
    for crit in ('squared_error', 'absolute_error', 'poisson'):
        m = cls(n_estimators=15, criterion=crit, random_state=0).fit(X, y)
        assert ml.r2_score(y, m.predict(X)) > 0.8


def test_forest_classifier_class_weight_and_oob():
    X, y = _data(300)
    lab = [int(v > 2) for v in y]
    m = ml.RandomForestClassifier(n_estimators=25, class_weight='balanced', oob_score=True, random_state=0).fit(X, lab)
    assert m.oob_score_ > 0.8
    assert m.estimators_[0].classes_ == [0, 1]
    assert len(m.predict_proba(X[:3])[0]) == 2


def test_sgd_predict_proba_availability():
    X, y = _data(100)
    lab = [int(v > 2) for v in y]
    assert not hasattr(ml.SGDClassifier(loss='hinge').fit(X, lab), 'predict_proba')
    assert not hasattr(ml.Perceptron().fit(X, lab), 'predict_proba')
    m = ml.SGDClassifier(loss='log_loss', random_state=0).fit(X, lab)
    assert hasattr(m, 'predict_proba') and len(m.predict_proba(X[:2])[0]) == 2
    pipe = ml.Pipeline([('s', ml.StandardScaler()), ('m', ml.SGDClassifier(loss='hinge'))]).fit(X, lab)
    assert not hasattr(pipe, 'predict_proba')


def test_trsolve_many_rhs():
    from vectorphile._core import _vp_kern as K
    n, m = 70, 130
    r = random.Random(0)
    A = [[r.gauss(0, 1) for _ in range(n)] for _ in range(n)]
    S = array.array('d', (sum(A[i][k] * A[j][k] for k in range(n)) + (n if i == j else 0) for i in range(n) for j in range(n)))
    L = K.cholesky(S, n)
    B = array.array('d', (r.gauss(0, 1) for _ in range(n * m)))
    for trans in (0, 1):
        Xb = array.array('d'); Xb.frombytes(K.trsolve(L, n, B, m, trans))
        Lf = array.array('d'); Lf.frombytes(L)
        op = (lambda i, k: Lf[i * n + k]) if trans == 0 else (lambda i, k: Lf[k * n + i])
        for i in range(0, n, 7):
            for c in range(0, m, 11):
                assert abs(sum(op(i, k) * Xb[k * m + c] for k in range(n)) - B[i * m + c]) < 1e-9
