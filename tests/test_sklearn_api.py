"""vectorphile.ml against scikit-learn: the same calls, the stored numbers of the real library (see sklearn_cases.py)."""
import json
import math
import pathlib
import sys
import types

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import sklearn_cases  # noqa: E402
import vectorphile.ml as ml
import vectorphile.numpy as np
from vectorphile.ml import (calibration, covariance, cross_decomposition, datasets, dummy, extras, feature_selection, image, isotonic, kernel_approximation, linear_path, metrics, model_selection, multiclass, multioutput, neighbors_extra,
                            pairwise, random_projection, text, tree, utils)
from vectorphile.ml.frozen import FrozenEstimator
from vectorphile.scipy.sparse import csr_matrix

REF = json.loads((pathlib.Path(__file__).parent / 'sklearn_reference.json').read_text(encoding='utf-8'))['parts']
LIB = types.SimpleNamespace(calibration=calibration, covariance=covariance, cross_decomposition=cross_decomposition, dummy=dummy, isotonic=isotonic, kernel_approximation=kernel_approximation,
                            linear_model=linear_path, metrics=metrics, model_selection=model_selection, multiclass=multiclass, multioutput=multioutput, pairwise=pairwise, random_projection=random_projection,
                            FrozenEstimator=FrozenEstimator, LogisticRegression=ml.LogisticRegression, Ridge=ml.Ridge, GaussianNB=ml.GaussianNB, KNeighborsClassifier=ml.KNeighborsClassifier,
                            neighbors=neighbors_extra, EllipticEnvelope=ml.EllipticEnvelope, LocalOutlierFactor=ml.LocalOutlierFactor, LinearRegression=ml.LinearRegression, Lasso=ml.Lasso, RidgeClassifier=ml.RidgeClassifier, feature_selection=feature_selection, tree=tree,
                            datasets=datasets, image=image, text=text, utils=utils, extras=extras, csr_matrix=csr_matrix)
for _k in 'MinMaxScaler MaxAbsScaler CategoricalNB FactorAnalysis NearestCentroid NearestNeighbors RadiusNeighborsClassifier VotingClassifier VotingRegressor StackingRegressor GridSearchCV KernelDensity HalvingGridSearchCV HalvingRandomSearchCV l1_min_c'.split(): setattr(LIB, _k, getattr(ml, _k))
_done = {}


def _result(part):
    if part not in _done: _done[part] = sklearn_cases.run(next(p for p in sklearn_cases.PARTS if p.__name__ == part), LIB, np)
    return _done[part]


@pytest.mark.parametrize('part,name', [(p, n) for p, d in REF.items() for n in d])
def test_same_as_scikit_learn(part, name):
    got, want = _result(part)[name], REF[part][name]
    assert not isinstance(got, str), got
    assert len(got) == len(want)
    rel = 1e-4 if name.startswith(('calL', 'OneVsRestClassifierL', 'OneVsOneClassifierL', 'chainL', 'mocL', 'fzL', 'ttL')) else 1e-6      # two iterative logistic regressions, each stopped near the optimum
    for a, b in zip(got, want):
        assert (b is None and a != a) or math.isclose(a, b, rel_tol=rel, abs_tol=max(rel * 0.1, 1e-7)), (a, b)


# where scikit-learn 1.10 is itself off, the answer is checked against its definition
def test_least_angle_path_keeps_correlations_equal_and_ends_at_least_squares():
    r = np.random.RandomState(1); X = r.randn(50, 25); y = r.randn(50); _, _, C = linear_path.lars_path(X, y)
    assert float(np.abs(C[:, -1] - np.linalg.lstsq(X, y)[0]).max()) < 1e-9
    for i in range(1, C.shape[1] - 1):
        c = np.abs(X.T @ (y - X @ C[:, i]))[np.abs(C[:, i]) > 1e-12]; assert float(c.max() - c.min()) < 1e-9


def test_positive_least_angle_path_ends_at_non_negative_least_squares():
    from vectorphile.scipy.optimize import nnls
    r = np.random.RandomState(1); X = r.randn(60, 6); X[:, 5] = X[:, 0] * .7 + X[:, 5] * .5; y = X @ np.asarray([1.5, 0, -2, 0, .3, 0]) + r.randn(60)
    _, _, C = linear_path.lars_path(X, y, method='lasso', positive=True); w, res = nnls(X, y); assert float(C.min()) >= 0
    assert math.isclose(float(((y - X @ C[:, -1]) ** 2).sum()), float(res) ** 2, rel_tol=1e-9)


def test_ridge_classifier_cv_reports_the_leave_one_out_accuracy():
    r = np.random.RandomState(1); X = r.randn(40, 3); y = (X[:, 0] + r.randn(40) > 0).astype('int64').tolist(); m = linear_path.RidgeClassifierCV((1.0,), scoring='accuracy').fit(X, y); hits = 0
    for i in range(40):
        k = [j for j in range(40) if j != i]; hits += ml.RidgeClassifier(1.0).fit(X[np.asarray(k)].tolist(), [y[j] for j in k]).predict(X[i:i + 1].tolist())[0] == y[i]
    assert math.isclose(m.best_score_, hits / 40)


def test_spd_matrices_are_symmetric_and_positive():
    for A in (datasets.make_spd_matrix(7, random_state=0), datasets.make_sparse_spd_matrix(9, alpha=.8, random_state=0), datasets.make_sparse_spd_matrix(9, alpha=.5, norm_diag=True, random_state=1)):
        assert float(np.abs(A - A.T).max()) < 1e-10 and float(np.linalg.eigvalsh(A).min()) > 0
    assert float(np.abs(np.diag(A) - 1).max()) < 1e-12


def test_mutual_information_counts_neighbours_exactly():
    """scikit-learn finds the neighbours of a small class by brute force, where rounding can move a point over the edge"""
    from vectorphile.scipy.special import digamma
    r = np.random.RandomState(3); x = r.randn(60); d = [int(v) for v in r.randint(0, 9, 60).tolist()]; k = 3; z = x / x.std(); total, used = 0.0, 0
    for i in range(60):
        own = sorted(abs(float(z[i] - z[j])) for j in range(60) if j != i and d[j] == d[i])
        if not own: continue
        q = min(k, len(own)); near = sum(abs(float(z[i] - z[j])) < own[q - 1] for j in range(60) if d.count(d[j]) > 1); used += 1; total += float(digamma(float(q)) - digamma(float(len(own) + 1)) - digamma(float(near)))
    assert math.isclose(float(feature_selection.mutual_info_classif(x.reshape(-1, 1), d, random_state=0)[0]), max(0.0, total / used + float(digamma(float(used)))), abs_tol=1e-9)


def test_pruned_trees_are_the_path_of_the_full_tree():
    r = np.random.RandomState(0); X = r.randn(200, 3); y = (X[:, 0] + r.randn(200) > 0).astype('int64').tolist(); path = tree.DecisionTreeClassifier(random_state=0).cost_complexity_pruning_path(X, y); sizes = []
    for a, total in list(zip(path.ccp_alphas.tolist(), path.impurities.tolist()))[::6]:
        m = tree.DecisionTreeClassifier(random_state=0, ccp_alpha=a + 1e-12).fit(X, y); t = m.tree_; leaf = t.children_left < 0; sizes.append(t.node_count)
        assert math.isclose(float((t.impurity * t.n_node_samples)[leaf].sum()) / 200, max(v for b, v in zip(path.ccp_alphas.tolist(), path.impurities.tolist()) if b <= a + 1e-12), abs_tol=1e-9)
    assert sizes == sorted(sizes, reverse=True) and float(path.impurities[-1]) > float(path.impurities[0])


def test_the_drawing_of_a_forest_tree_and_pickles():
    import pickle
    r = np.random.RandomState(0); X = r.randn(80, 3); y = (X[:, 0] > 0).astype('int64').tolist(); f = ml.RandomForestClassifier(n_estimators=3, random_state=0).fit(X, y); t = pickle.loads(pickle.dumps(f.estimators_[1]))
    assert tree.export_graphviz(t, filled=True) == tree.export_graphviz(f.estimators_[1], filled=True) and int(t.tree_.n_node_samples[0]) < 80 == int(t.tree_.weighted_n_node_samples[0])


def test_isolation_forest():
    """Scores by the formula of the paper; the numbers in the comment are scikit-learn's on the same rows"""
    r = np.random.RandomState(0); X = r.randn(400, 4); X[:10] = X[:10] + 5; f = ml.IsolationForest(n_estimators=200, random_state=0).fit(X); s = f.score_samples(X)
    assert -0.45 < float(s.mean()) < -0.41 and float(s[:10].max()) < -0.6 and bool((f.predict(X)[:10] == -1).all())                # -0.430, planted rows -0.705
    assert int((ml.IsolationForest(contamination=0.1, random_state=0).fit_predict(X) == -1).sum()) == 40
    t, cols = f.estimators_[0], f.estimators_features_[0]; n = t.tree_.n_node_samples; assert int(n[0]) == f.max_samples_ == 256 and t.tree_.max_depth <= 8 and len(cols) == 4


def test_forest_paths_leaves_and_stages():
    from vectorphile.ml.forest import RandomTreesEmbedding
    r = np.random.RandomState(0); X = r.randn(120, 4); y = X[:, 0] + X[:, 1]; c = (y > 0).astype('int64'); f = ml.RandomForestClassifier(n_estimators=5, random_state=0).fit(X, c); leaf = f.apply(X); D, start = f.decision_path(X); D = D.toarray()
    assert leaf.shape == (120, 5) and all(D[i, int(start[j] + leaf[i, j])] == 1 for i in range(120) for j in range(5)) and float(np.abs(np.exp(f.predict_log_proba(X)) - np.asarray(f.predict_proba(X))).max()) < 1e-12
    e = RandomTreesEmbedding(7, max_depth=3, random_state=0); Z = e.fit_transform(X).toarray(); assert set(Z.sum(axis=1).tolist()) == {7.0} and Z.shape[1] == len(e.get_feature_names_out()) <= 56 and bool((Z == e.transform(X).toarray()).all())
    g = ml.GradientBoostingClassifier(n_estimators=6).fit(X, c); last = list(g.staged_decision_function(X)); assert len(last) == 6 and np.allclose(last[-1], g.decision_function(X))
    a = ml.AdaBoostRegressor(n_estimators=8, random_state=0).fit(X, y); assert math.isclose(list(a.staged_score(X, y))[-1], a.score(X, y))
