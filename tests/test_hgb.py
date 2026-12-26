"""Native histogram gradient boosting (vectorphile.ml.hgb): every interface, loss and option."""
import math
import pickle
import random

import pytest

from vectorphile.ml import hgb


def _data(n=600, p=6, seed=0, task='bin'):
    rng = random.Random(seed)
    X, y = [], []
    for _ in range(n):
        x = [rng.gauss(0, 1) for _ in range(p)]
        s = 1.5 * x[0] - x[1] + 0.5 * x[2] * x[3]
        if task == 'bin':
            y.append(int(s + rng.gauss(0, 0.3) > 0))
        elif task == 'multi':
            y.append(['a', 'b', 'c'][0 if s < -0.7 else (1 if s < 0.7 else 2)])
        elif task == 'count':
            y.append(float(sum(1 for _ in range(int(math.exp(0.5 * x[0]) * 3)))))
        else:
            y.append(s + rng.gauss(0, 0.1))
        X.append(x)
    return X, y


def _split(X, y, k=450):
    return X[:k], X[k:], y[:k], y[k:]


def _acc(m, X, y):
    return sum(a == b for a, b in zip(m.predict(X), y)) / len(y)


def _r2(pred, y):
    mu = sum(y) / len(y)
    return 1 - sum((a - b) ** 2 for a, b in zip(pred, y)) / sum((v - mu) ** 2 for v in y)


CLASSIFIERS = [hgb.HistGradientBoostingClassifier, hgb.GradientBoostingClassifier, hgb.XGBClassifier, hgb.LGBMClassifier]
REGRESSORS = [hgb.HistGradientBoostingRegressor, hgb.GradientBoostingRegressor, hgb.XGBRegressor, hgb.LGBMRegressor]


@pytest.mark.parametrize('cls', CLASSIFIERS)
def test_binary_classification(cls):
    Xa, Xb, ya, yb = _split(*_data())
    m = cls().fit(Xa, ya)
    assert m.classes_ == [0, 1]
    assert _acc(m, Xb, yb) > 0.85
    pr = m.predict_proba(Xb)
    assert all(abs(sum(r) - 1) < 1e-9 and 0 <= r[0] <= 1 for r in pr)
    dec = m.decision_function(Xb)
    assert all((d > 0) == (r[1] > 0.5) for d, r in zip(dec, pr))


@pytest.mark.parametrize('cls', CLASSIFIERS)
def test_multiclass_string_labels(cls):
    Xa, Xb, ya, yb = _split(*_data(task='multi'))
    m = cls().fit(Xa, ya)
    assert m.classes_ == ['a', 'b', 'c']
    assert _acc(m, Xb, yb) > 0.75
    assert len(m.predict_proba(Xb)[0]) == 3


@pytest.mark.parametrize('cls', REGRESSORS)
def test_regression(cls):
    Xa, Xb, ya, yb = _split(*_data(task='reg'))
    m = cls().fit(Xa, ya)
    assert _r2(m.predict(Xb), yb) > 0.8
    assert abs(m.score(Xb, yb) - _r2(m.predict(Xb), yb)) < 1e-9


@pytest.mark.parametrize('loss', ['absolute_error', 'huber'])
def test_robust_losses(loss):
    X, y = _data(task='reg')
    y = list(y)
    for i in range(0, len(y), 25):   # outliers
        y[i] += 50
    Xa, Xb, ya, yb = _split(X, y)
    clean = [v for i, v in enumerate(yb) if (i + 450) % 25]

    def med_err(model):
        pred = [v for i, v in enumerate(model.fit(Xa, ya).predict(Xb)) if (i + 450) % 25]
        return sorted(abs(a - b) for a, b in zip(pred, clean))[len(clean) // 2]
    # robust losses must beat squared error on the clean rows (min_samples_leaf > 1: a single-row median leaf would
    # just memorise an outlier, in scikit-learn as well)
    robust = med_err(hgb.GradientBoostingRegressor(loss=loss, min_samples_leaf=5))
    squared = med_err(hgb.GradientBoostingRegressor(loss='squared_error', min_samples_leaf=5))
    assert robust < 0.8 * squared and robust < 0.5


def test_poisson():
    Xa, Xb, ya, yb = _split(*_data(task='count'))
    m = hgb.XGBRegressor(objective='count:poisson', n_estimators=60, learning_rate=0.1).fit(Xa, ya)
    pred = m.predict(Xb)
    assert min(pred) > 0
    assert _r2(pred, yb) > 0.5


def test_missing_values_are_learned():
    X, y = _data()
    # feature 0 carries the signal; hide it for a third of the rows of class 1 only -> NaN itself is informative
    X = [list(r) for r in X]
    for i, (r, t) in enumerate(zip(X, y)):
        if t == 1 and i % 3 == 0:
            r[0] = float('nan')
    Xa, Xb, ya, yb = _split(X, y)
    m = hgb.LGBMClassifier(n_estimators=50).fit(Xa, ya)
    assert _acc(m, Xb, yb) > 0.85
    # unseen NaN in a feature that never had missing values must still predict
    probe = [list(r) for r in Xb[:5]]
    for r in probe:
        r[5] = float('nan')
    assert len(m.predict(probe)) == 5


def test_early_stopping_eval_set():
    Xa, Xb, ya, yb = _split(*_data(task='reg'))
    m = hgb.XGBRegressor(n_estimators=2000, learning_rate=0.3, early_stopping_rounds=10).fit(Xa, ya, eval_set=[(Xb, yb)])
    assert m.n_iter_ < 2000
    assert m.best_iteration == m.n_iter_ - 1
    assert len(m.evals_result_['validation_0']['rmse']) >= m.n_iter_


def test_hgb_internal_early_stopping():
    X, y = _data(n=800, task='reg')
    m = hgb.HistGradientBoostingRegressor(max_iter=1000, early_stopping=True, n_iter_no_change=5).fit(X, y)
    assert m.n_iter_ < 1000
    assert len(m.validation_score_) > 0 and len(m.train_score_) > 0


def test_sample_and_class_weights():
    X, y = _data()
    w = [0.0 if t == 1 else 1.0 for t in y]   # zero weight on class 1 -> model leans to class 0
    m = hgb.HistGradientBoostingClassifier(max_iter=30).fit(X, y, sample_weight=w)
    assert sum(m.predict(X)) < 0.2 * len(y)
    yb = [1 if (i % 10 == 0) else 0 for i in range(len(y))]
    bal = hgb.LGBMClassifier(class_weight='balanced', n_estimators=30).fit(X, yb)
    assert 0 < sum(bal.predict(X))


def test_subsampling_and_seeds():
    X, y = _data()
    a = hgb.XGBClassifier(subsample=0.7, colsample_bytree=0.5, random_state=3, n_estimators=30).fit(X, y)
    b = hgb.XGBClassifier(subsample=0.7, colsample_bytree=0.5, random_state=3, n_estimators=30).fit(X, y)
    c = hgb.XGBClassifier(subsample=0.7, colsample_bytree=0.5, random_state=4, n_estimators=30).fit(X, y)
    assert a.predict_proba(X) == b.predict_proba(X)
    assert a.predict_proba(X) != c.predict_proba(X)


def test_ranking_orders_relevance():
    rng = random.Random(0)
    X, y, group = [], [], []
    for _ in range(60):
        for _ in range(10):
            x = [rng.gauss(0, 1) for _ in range(4)]
            X.append(x); y.append(max(0, min(3, round(x[0] + 1.5 + rng.gauss(0, 0.3)))))
        group.append(10)
    for cls in (hgb.LGBMRanker, hgb.XGBRanker):
        m = cls(n_estimators=50).fit(X, y, group=group)
        s = m.predict(X)
        conc = sum((s[i] > s[j]) == (y[i] > y[j]) for q in range(60) for i in range(q * 10, q * 10 + 10)
                   for j in range(q * 10, q * 10 + 10) if y[i] != y[j])
        tot = sum(1 for q in range(60) for i in range(q * 10, q * 10 + 10) for j in range(q * 10, q * 10 + 10) if y[i] != y[j])
        assert conc / tot > 0.85
    with pytest.raises(ValueError):
        hgb.LGBMRanker().fit(X, y)


def test_staged_predict_and_apply_and_importances():
    X, y = _data(task='reg')
    m = hgb.GradientBoostingRegressor(n_estimators=20).fit(X, y)
    stages = list(m.staged_predict(X[:10]))
    assert len(stages) == 20 and stages[-1] == m.predict(X[:10])
    leaves = m.apply(X[:3])
    assert len(leaves) == 3 and len(leaves[0]) == 20
    imp = m.feature_importances_
    assert abs(sum(imp) - 1) < 1e-9 and imp[0] == max(imp)
    lg = hgb.LGBMRegressor(n_estimators=10).fit(X, y)
    assert all(float(v).is_integer() for v in lg.feature_importances_)   # LightGBM default: split counts


def test_params_clone_and_pickle():
    m = hgb.LGBMClassifier(num_leaves=7, learning_rate=0.05, min_data_in_leaf=5)
    params = m.get_params()
    assert params['num_leaves'] == 7 and params['min_child_samples'] == 5
    clone = type(m)(**params)
    assert clone.get_params() == params
    r = hgb.HistGradientBoostingRegressor(loss='absolute_error', max_iter=7)
    assert type(r)(**r.get_params()).get_params() == r.get_params()
    X, y = _data()
    m.fit(X, y)
    m2 = pickle.loads(pickle.dumps(m))
    assert m2.predict_proba(X[:20]) == m.predict_proba(X[:20])


def test_errors():
    X, y = _data()
    with pytest.raises(RuntimeError):
        hgb.XGBClassifier().predict(X)
    with pytest.raises(ValueError):
        hgb.XGBClassifier().fit(X, [0] * len(X))
    m = hgb.XGBRegressor(n_estimators=3).fit(X, [float(v) for v in y])
    with pytest.raises(ValueError):
        m.predict([r[:3] for r in X])
    with pytest.raises(ValueError):
        hgb.XGBRegressor(objective='reg:nonsense').fit(X, y)


def test_namespaces_serve_native_engine():
    import vectorphile.ml as ml
    import vectorphile.ensemble as ens
    from vectorphile.ml import boost, lgbm
    assert ml.XGBClassifier is hgb.XGBClassifier is boost.XGBClassifier
    assert ml.LGBMRegressor is hgb.LGBMRegressor is lgbm.LGBMRegressor
    assert ml.GradientBoostingClassifier is ens.GradientBoostingClassifier is hgb.GradientBoostingClassifier
    assert ens.HistGradientBoostingRegressor is hgb.HistGradientBoostingRegressor
