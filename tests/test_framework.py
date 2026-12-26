"""The scikit-learn-compatible framework layer: model selection, preprocessing, imputation, column transformers,
pipelines, text vectorizers, decompositions, naive Bayes, meta-ensembles and inspection (values checked against
scikit-learn 1.10 when the layer was written)."""
import math
import pickle

import numpy as np
import pytest

import vectorphile.ml as V
from vectorphile.ml.model_selection import (KFold, StratifiedKFold, TimeSeriesSplit, ParameterGrid, GridSearchCV,
                                            RandomizedSearchCV, cross_val_score, cross_val_predict, train_test_split)
from vectorphile.ml.distributions import loguniform, randint, uniform, _ndtri, _ndtr


def _clf_data(n=300, seed=0):
    r = np.random.RandomState(seed)
    X = r.randn(n, 5)
    y = (X[:, 0] + 0.5 * X[:, 1] - X[:, 2] > 0).astype(int)
    return X, y


def test_kfold_and_stratified_folds_match_sklearn_layout():
    folds = list(KFold(3).split(list(range(10))))
    assert [te for _, te in folds] == [[0, 1, 2, 3], [4, 5, 6], [7, 8, 9]]
    y = [0] * 6 + [1] * 4
    tests = [te for _, te in StratifiedKFold(2).split(np.zeros((10, 1)), y)]
    assert tests == [[0, 1, 2, 6, 7], [3, 4, 5, 8, 9]]
    ts = list(TimeSeriesSplit(3).split(list(range(8))))
    assert ts[0] == ([0, 1], [2, 3]) and ts[-1] == ([0, 1, 2, 3, 4, 5], [6, 7])


def test_parameter_grid_order_and_split():
    g = list(ParameterGrid({'b': [1, 2], 'a': ['x', 'y']}))
    assert g == [{'a': 'x', 'b': 1}, {'a': 'x', 'b': 2}, {'a': 'y', 'b': 1}, {'a': 'y', 'b': 2}]
    X, y = _clf_data()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)
    assert Xtr.shape == (240, 5) and Xte.shape == (60, 5)
    assert abs(np.mean(yte) - np.mean(y)) < 0.02


def test_search_and_cross_validation():
    X, y = _clf_data()
    s = cross_val_score(V.LogisticRegression(max_iter=300), X, y, cv=5)
    assert len(s) == 5 and s.mean() > 0.9
    gs = GridSearchCV(V.LogisticRegression(max_iter=300), {'C': [0.001, 1.0]}, cv=3, n_jobs=2).fit(X, y)
    assert gs.best_params_ == {'C': 1.0} and gs.cv_results_['rank_test_score'] == [2, 1]
    assert hasattr(gs, 'predict_proba') and len(gs.predict(X)) == 300
    rs = RandomizedSearchCV(V.LogisticRegression(max_iter=300), {'C': loguniform(1e-3, 10)}, n_iter=4, cv=3, random_state=0).fit(X, y)
    assert len(rs.cv_results_['params']) == 4 and 'mean_fit_time' in rs.cv_results_
    pred = cross_val_predict(V.GaussianNB(), X, y, cv=3)
    assert len(pred) == 300


def test_distributions():
    assert abs(_ndtri(0.975) - 1.959963984540054) < 1e-12
    assert abs(_ndtr(_ndtri(0.3)) - 0.3) < 1e-14
    r = loguniform(1e-3, 1e3).rvs(size=200, random_state=0)
    assert all(1e-3 <= v <= 1e3 for v in r)
    assert all(1 <= v < 5 for v in randint(1, 5).rvs(size=50, random_state=1))
    assert all(2 <= v <= 5 for v in uniform(2, 3).rvs(size=50, random_state=1))


def test_scalers_and_imputer():
    X = np.array([[1.0, np.nan, 3.0], [4.0, 5.0, np.nan], [7.0, 8.0, 9.0], [1.0, 2.0, 3.0]])
    imp = V.SimpleImputer(strategy='median').fit(X)
    assert imp.statistics_ == [2.5, 5.0, 3.0]
    Xi = imp.transform(X)
    Z = np.asarray(V.StandardScaler().fit_transform(Xi))
    assert np.allclose(Z.mean(0), 0) and np.allclose(Z.std(0), 1)
    M = np.asarray(V.MinMaxScaler().fit_transform(Xi))
    assert M.min() == 0 and M.max() == 1
    mf = V.SimpleImputer(strategy='most_frequent').fit([['a', 'x'], ['b', None], ['a', 'y']])
    assert mf.transform([[None, None]]) == [['a', 'x']]
    r = np.asarray(V.RobustScaler().fit_transform(Xi))
    assert np.allclose(np.median(r, 0), 0)


def test_one_hot_infrequent_and_unknown():
    X = [['a'], ['a'], ['a'], ['b'], ['b'], ['c'], ['d']]
    enc = V.OneHotEncoder(max_categories=3, handle_unknown='infrequent_if_exist', sparse_output=False).fit(X)
    assert enc.get_feature_names_out() == ['x0_a', 'x0_b', 'x0_infrequent_sklearn']
    assert np.asarray(enc.transform([['c'], ['z'], ['a']])).tolist() == [[0, 0, 1], [0, 0, 1], [1, 0, 0]]
    ign = V.OneHotEncoder(handle_unknown='ignore').fit(X)
    assert ign.transform([['z']]).nnz == 0
    with pytest.raises(ValueError):
        V.OneHotEncoder().fit(X).transform([['z']])


def test_column_transformer_pipeline_on_frame():
    pd = pytest.importorskip('pandas')
    df = pd.DataFrame({'n': [1.0, 2.0, np.nan, 4.0] * 10, 'c': ['p', 'q', 'p', None] * 10,
                       't': ['good film', 'bad film', 'good good', 'awful'] * 10})
    y = [1, 0, 1, 0] * 10
    ct = V.ColumnTransformer([('num', V.Pipeline([('i', V.SimpleImputer()), ('s', V.StandardScaler())]), ['n']),
                              ('cat', V.OneHotEncoder(handle_unknown='ignore'), ['c']),
                              ('txt', V.TfidfVectorizer(), 't')])
    pipe = V.Pipeline([('prep', ct), ('model', V.LogisticRegression())])
    pipe.fit(df, y)
    assert pipe.score(df, y) == 1.0
    assert 'model__C' in pipe.get_params() and 'prep__num__s__with_mean' in pipe.get_params()
    pipe.set_params(model__C=0.5)
    assert pipe.named_steps.model.C == 0.5
    assert ct.get_feature_names_out()[:4] == ['num__n', 'cat__c_p', 'cat__c_q', 'cat__c_None']
    clone = V.clone(pipe)
    assert clone is not pipe and not hasattr(clone.steps[1][1], 'coef_')
    again = pickle.loads(pickle.dumps(pipe))
    assert list(again.predict(df)) == list(pipe.predict(df))
    assert not hasattr(V.Pipeline([('s', V.StandardScaler()), ('m', V.LinearRegression())]), 'predict_proba')


def test_text_vectorizers():
    docs = ['The cat sat.', 'The dog sat on the log', 'cats and dogs']
    cv = V.CountVectorizer().fit(docs)
    assert sorted(cv.vocabulary_) == ['and', 'cat', 'cats', 'dog', 'dogs', 'log', 'on', 'sat', 'the']
    X = cv.transform(docs).toarray()
    assert X.tolist()[1] == [0, 0, 0, 1, 0, 1, 1, 1, 2]
    tf = V.TfidfVectorizer(ngram_range=(1, 2), stop_words='english').fit_transform(docs)
    norms = [math.sqrt(sum(v * v for v in r)) for r in tf.toarray().tolist()]
    assert all(abs(v - 1) < 1e-12 for v in norms)
    idf = V.TfidfVectorizer().fit(docs).idf_
    assert abs(max(idf) - (math.log(4 / 2) + 1)) < 1e-12
    from vectorphile.ml.text import murmurhash3_32
    assert murmurhash3_32('hello') == 613153351 and murmurhash3_32('the', positive=True) == 3162218338


def test_pca_and_decompositions():
    r = np.random.RandomState(0)
    X = r.randn(200, 6) @ r.randn(6, 6)
    p = V.PCA(3).fit(X)
    Z = np.asarray(p.transform(X))
    assert Z.shape == (200, 3)
    C = np.cov(Z.T)
    assert np.allclose(np.diag(C), p.explained_variance_) and abs(C[0, 1]) < 1e-9
    full = V.PCA().fit(X)
    assert abs(sum(full.explained_variance_ratio_) - 1) < 1e-12
    rec = np.asarray(full.inverse_transform(full.transform(X)))
    assert np.allclose(rec, X)
    assert V.PCA(0.95).fit(X).n_components_ <= 6
    W = np.asarray(V.NMF(2, random_state=0).fit_transform(np.abs(X)))
    assert (W >= 0).all()
    t = V.TruncatedSVD(2).fit(X)
    assert len(t.explained_variance_ratio_) == 2


def test_naive_bayes_and_sparse():
    X, y = _clf_data()
    g = V.GaussianNB().fit(X, y)
    P = np.asarray(g.predict_proba(X))
    assert np.allclose(P.sum(1), 1) and g.score(X, y) > 0.8
    docs = ['good great', 'bad awful', 'great fun', 'awful boring'] * 10
    lab = [1, 0, 1, 0] * 10
    T = V.TfidfVectorizer().fit_transform(docs)
    for cls in (V.MultinomialNB, V.ComplementNB, V.BernoulliNB):
        assert cls().fit(T, lab).score(T, lab) == 1.0


def test_meta_ensembles():
    X, y = _clf_data()
    ada = V.AdaBoostClassifier(n_estimators=30, random_state=0).fit(X, y)
    assert ada.score(X, y) > 0.9 and np.allclose(np.asarray(ada.predict_proba(X)).sum(1), 1)
    bag = V.BaggingClassifier(n_estimators=10, random_state=0, oob_score=True).fit(X, y)
    assert bag.oob_score_ > 0.8
    reg = V.AdaBoostRegressor(random_state=0).fit(X, X[:, 0])
    assert len(reg.predict(X)) == 300
    st = V.StackingClassifier([('nb', V.GaussianNB()), ('t', V.DecisionTreeClassifier(max_depth=3))]).fit(X, y)
    assert st.score(X, y) > 0.85


def test_permutation_importance():
    X, y = _clf_data()
    m = V.LogisticRegression().fit(X, y)
    r = V.permutation_importance(m, X, y, n_repeats=3, random_state=0)
    order = sorted(range(5), key=lambda j: -r.importances_mean[j])
    assert set(order[:3]) == {0, 1, 2}
    assert r.importances_mean[3] < 0.05 and r.importances_mean[4] < 0.05
