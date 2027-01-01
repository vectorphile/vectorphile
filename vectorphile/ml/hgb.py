"""Gradient-boosted trees on vectorphile's native histogram engine (_vp_hgb).

One engine, four familiar interfaces:
  HistGradientBoostingClassifier / Regressor   scikit-learn names and defaults
  GradientBoostingClassifier / Regressor       scikit-learn's classic GBM (depth-3 trees, no regularisation)
  XGBClassifier / XGBRegressor / XGBRanker     XGBoost names and defaults (depth-wise, lambda = 1, lr 0.3)
  LGBMClassifier / LGBMRegressor / LGBMRanker  LightGBM names and defaults (leaf-wise, 31 leaves, min 20 rows per leaf)

Features are quantised once into at most 255 bins with a separate bin for missing values (NaN), so every estimator
handles missing data natively and learns which side missing values go to. Trees grow best-first from gradient /
hessian histograms (the larger child's histogram comes from subtraction), in parallel over features. Supported:
sample weights, class weights, row / column subsampling, L1 / L2 leaf regularisation, minimum split gain, early stopping
on an eval set or an internal validation split, multi-class softmax, Poisson, absolute and pseudo-Huber losses and
LambdaRank (NDCG) ranking. Fitted models pickle as plain bytes.
"""
import array as _array
import inspect
import math
import random as _random

from vectorphile.ml.tree import Matrix, _vector

try:
    from vectorphile._core import _vp_hgb as _H
except ImportError as e:  # pragma: no cover
    raise ImportError("vectorphile's native boosting engine (_vp_hgb) is missing. Build it with scripts/build_vp_core_win.bat "
                      "(Windows) or scripts/build_vp_core_linux.sh.") from e

_LOSS = {'squared_error': 0, 'log_loss': 1, 'softmax': 2, 'poisson': 3, 'lambdarank': 4, 'absolute_error': 5, 'huber': 6}


def _flat(M):
    b = M.buf
    if isinstance(b, _array.array):
        return b
    return b.cast('B').cast('d') if b.ndim != 1 else b


def _take(M, idx):
    """Rows idx of a Matrix as a new Matrix."""
    flat, p = _flat(M), M.p
    out = _array.array('d')
    for i in idx:
        out.extend(flat[i * p:(i + 1) * p])
    m = Matrix.__new__(Matrix)
    m.buf, m.n, m.p = out, len(idx), p
    return m


def _doubles(b):
    a = _array.array('d'); a.frombytes(b); return a


def _ints(b):
    a = _array.array('i'); a.frombytes(b); return a


def _sigmoid(z):
    return 1.0 / (1.0 + math.exp(-z)) if z >= 0 else math.exp(z) / (1.0 + math.exp(z))


def _wmedian(vals, w):
    pairs = sorted(zip(vals, w))
    tot, acc = sum(w), 0.0
    for v, wi in pairs:
        acc += wi
        if acc >= 0.5 * tot:
            return v
    return pairs[-1][0] if pairs else 0.0


class _Booster:
    """Shared fit / predict machinery. Subclasses translate their own parameter names in _config()."""
    _is_classifier = False
    _is_ranker = False

    # ---- scikit-learn style parameters
    def get_params(self, deep=True):
        names = []
        for cls in type(self).__mro__:
            if '__init__' in vars(cls) and cls is not object:
                for k, prm in inspect.signature(cls.__init__).parameters.items():
                    if k != 'self' and prm.kind not in (prm.VAR_KEYWORD, prm.VAR_POSITIONAL) and k not in names:
                        names.append(k)
        return {k: getattr(self, k) for k in names if hasattr(self, k)}

    def set_params(self, **params):
        for k, v in params.items():
            setattr(self, k, v)
        return self

    def __repr__(self):
        return f'{type(self).__name__}()'

    # ---- engine
    def _config(self, n):  # pragma: no cover - overridden
        raise NotImplementedError

    def _loss_name(self, K):  # pragma: no cover - overridden
        raise NotImplementedError

    def _fit_engine(self, X, y, sample_weight=None, eval_set=None, group=None, eval_group=None, patience=None):
        M = Matrix(X)
        n, p = M.n, M.p
        if n == 0:
            raise ValueError('Cannot fit on an empty dataset.')
        yl = _vector(y, n)
        cfg = self._config(n)
        if patience is not None:
            cfg['patience'] = patience
        w = None if sample_weight is None else [float(v) for v in _vector(sample_weight, n, 'sample_weight')]

        if self._is_classifier:
            self.classes_ = sorted(set(yl), key=lambda v: (str(type(v)), v))
            index = {c: i for i, c in enumerate(self.classes_)}
            yv = [float(index[v]) for v in yl]
            self.n_classes_ = K = len(self.classes_)
            if K < 2:
                raise ValueError('Classification needs at least two classes.')
            cw = getattr(self, 'class_weight', None)
            if cw is not None:
                if cw == 'balanced':
                    counts = [0] * K
                    for v in yv:
                        counts[int(v)] += 1
                    cwv = [n / (K * c) if c else 0.0 for c in counts]
                else:
                    cwv = [float(cw.get(c, 1.0)) for c in self.classes_]
                w = [(1.0 if w is None else w[i]) * cwv[int(yv[i])] for i in range(n)]
        else:
            yv = [float(v) for v in yl]
            K = 1
        loss = self._loss_name(K)
        self._loss = _LOSS[loss]
        KT = K if loss == 'softmax' else 1
        self._KT = KT

        # validation data: an explicit eval set, or an internal split for early stopping
        V = vy = vw = None
        if eval_set:
            Xe, ye = eval_set[-1][0], eval_set[-1][1]
            V = Matrix(Xe)
            yel = _vector(ye, V.n)
            vy = [float(self._class_index[v]) for v in yel] if self._is_classifier else [float(v) for v in yel]
        elif cfg.get('val_fraction'):
            rng = _random.Random(cfg['seed'])
            idx = list(range(n)); rng.shuffle(idx)
            if self._is_classifier:  # stratified
                by = {}
                for i in idx:
                    by.setdefault(yv[i], []).append(i)
                vi = []
                for rows in by.values():
                    vi.extend(rows[:max(1, int(round(len(rows) * cfg['val_fraction'])))])
                vs = set(vi)
                ti = [i for i in range(n) if i not in vs]
            else:
                nv = max(1, int(n * cfg['val_fraction']))
                vi, ti = sorted(idx[:nv]), sorted(idx[nv:])
            V, vy, vw = _take(M, vi), [yv[i] for i in vi], None if w is None else [w[i] for i in vi]
            M, yv, w = _take(M, ti), [yv[i] for i in ti], None if w is None else [w[i] for i in ti]
            n = M.n

        base = self._base_score(loss, yv, w, KT)
        codes, edges, offsets = _H.bin(_flat(M), n, p, cfg['max_bin'])
        vcodes = _H.apply_bins(_flat(V), V.n, p, edges, offsets) if V is not None else None
        d = lambda v: None if v is None else _array.array('d', v)
        grp = None
        if self._is_ranker:
            if group is None:
                raise ValueError('Ranking needs group sizes (group=[n_rows_query_1, n_rows_query_2, ...]).')
            grp = _array.array('i', [int(g) for g in group])
            if sum(grp) != n:
                raise ValueError('group sizes must add up to the number of rows.')
        res = _H.fit(codes, n, p, edges, offsets, _array.array('d', yv), d(w), grp, K, self._loss, _array.array('d', base),
                     int(cfg['rounds']), float(cfg['lr']), int(cfg['max_depth']), int(cfg['num_leaves']), float(cfg['mcw']),
                     int(cfg['min_data']), float(cfg['lam']), float(cfg['alpha']), float(cfg['gamma']), float(cfg['subsample']),
                     float(cfg['colsample']), int(cfg['seed']) & 0xFFFFFFFFFFFFFFFF, vcodes, V.n if V is not None else 0,
                     d(vy), d(vw), int(cfg.get('patience') or 0), float(cfg.get('tol', 0.0)), float(cfg.get('delta', 1.0)),
                     int(cfg.get('track', 0)))
        (self._feat, self._thr, self._left, self._right, self._ml, self._val, self._ts, gimp, scnt, tl, vl,
         done, best) = res
        self._base = base
        self._edges, self._offsets = edges, offsets
        self.n_features_in_ = p
        self._n_trees = len(self._ts) // 4 - 1
        self.n_iter_ = self._n_trees // KT
        self._done_rounds, self._best_round = done, best
        self._train_loss, self._valid_loss = list(_doubles(tl)), (list(_doubles(vl)) if V is not None else None)
        self._gain_imp, self._split_cnt = list(_doubles(gimp)), list(_ints(scnt))
        return self

    @property
    def _class_index(self):
        return {c: i for i, c in enumerate(self.classes_)}

    def _base_score(self, loss, y, w, KT):
        n = len(y)
        ww = w if w is not None else [1.0] * n
        sw = sum(ww) or 1.0
        user = getattr(self, 'base_score', None)
        if user is not None and loss in ('squared_error', 'absolute_error', 'huber'):
            return [float(user)]
        if loss in ('squared_error',):
            return [sum(a * b for a, b in zip(y, ww)) / sw]
        if loss in ('absolute_error', 'huber'):
            return [_wmedian(y, ww)]
        if loss == 'poisson':
            m = sum(a * b for a, b in zip(y, ww)) / sw
            return [math.log(max(m, 1e-12))]
        if loss == 'log_loss':
            q = min(max(sum(a * b for a, b in zip(y, ww)) / sw, 1e-12), 1 - 1e-12)
            return [math.log(q / (1 - q))]
        if loss == 'softmax':
            pri = [0.0] * KT
            for a, b in zip(y, ww):
                pri[int(a)] += b
            return [math.log(max(v / sw, 1e-12)) for v in pri]
        return [0.0] * KT

    def _check(self):
        if not hasattr(self, '_ts'):
            raise RuntimeError(f'{type(self).__name__} is not fitted yet; call fit() first.')

    def _raw(self, X, n_trees=-1):
        self._check()
        M = Matrix(X)
        if M.p != self.n_features_in_:
            raise ValueError(f'X has {M.p} features, the model was fitted with {self.n_features_in_}.')
        out = _doubles(_H.predict(self._feat, self._thr, self._left, self._right, self._ml, self._val, self._ts, n_trees,
                                  _flat(M), M.n, M.p, self._KT))
        KT, b = self._KT, self._base
        return [[out[i * KT + k] + b[k] for k in range(KT)] for i in range(M.n)]

    def apply(self, X):
        """Leaf index (within each tree) of every row, shape (n_rows, n_trees)."""
        self._check()
        M = Matrix(X)
        out = _ints(_H.leaves(self._feat, self._thr, self._left, self._right, self._ml, self._val, self._ts, _flat(M), M.n, M.p))
        t = self._n_trees
        return [list(out[i * t:(i + 1) * t]) for i in range(M.n)]

    @property
    def feature_importances_(self):
        self._check()
        imp = self._split_cnt if getattr(self, 'importance_type', 'gain') == 'split' else self._gain_imp
        if getattr(self, 'importance_type', 'gain') == 'split':
            return [float(v) for v in imp]
        s = sum(imp)
        return [v / s if s > 0 else 0.0 for v in imp]

    # ---- predictions
    def _proba_rows(self, raw):
        if self._KT == 1:
            out = []
            for r in raw:
                q = _sigmoid(r[0]); out.append([1 - q, q])
            return out
        out = []
        for r in raw:
            mx = max(r); e = [math.exp(v - mx) for v in r]; s = sum(e)
            out.append([v / s for v in e])
        return out

    def _transform(self, raw):
        if self._loss == 3:
            return [math.exp(min(r[0], 700)) for r in raw]
        return [r[0] for r in raw]


class _ClassifierMixin:
    _is_classifier = True

    def decision_function(self, X):
        raw = self._raw(X)
        return [r[0] for r in raw] if self._KT == 1 else raw

    def predict_proba(self, X):
        return self._proba_rows(self._raw(X))

    def predict(self, X):
        return [self.classes_[max(range(len(r)), key=r.__getitem__)] for r in self.predict_proba(X)]

    def predict_log_proba(self, X):
        import vectorphile.numpy as np
        with np.errstate(divide='ignore'):
            return np.log(np.array(self.predict_proba(X)))

    def staged_decision_function(self, X):
        """decision_function after every round"""
        for t in range(1, self.n_iter_ + 1):
            raw = self._raw(X, t * self._KT)
            yield [r[0] for r in raw] if self._KT == 1 else raw

    def staged_predict_proba(self, X):
        for t in range(1, self.n_iter_ + 1):
            yield self._proba_rows(self._raw(X, t * self._KT))

    def staged_predict(self, X):
        for pr in self.staged_predict_proba(X):
            yield [self.classes_[max(range(len(r)), key=r.__getitem__)] for r in pr]

    def score(self, X, y, sample_weight=None):
        pred, yl = self.predict(X), list(y.tolist() if hasattr(y, 'tolist') else y)
        w = [1.0] * len(yl) if sample_weight is None else list(sample_weight)
        return sum(wi for a, b, wi in zip(pred, yl, w) if a == b) / (sum(w) or 1.0)


class _RegressorMixin:
    def predict(self, X):
        return self._transform(self._raw(X))

    def staged_predict(self, X):
        for t in range(1, self.n_iter_ + 1):
            yield self._transform(self._raw(X, t))

    def score(self, X, y, sample_weight=None):
        pred, yl = self.predict(X), [float(v) for v in (y.tolist() if hasattr(y, 'tolist') else y)]
        w = [1.0] * len(yl) if sample_weight is None else [float(v) for v in sample_weight]
        sw = sum(w) or 1.0
        mu = sum(a * b for a, b in zip(yl, w)) / sw
        ss_res = sum(wi * (a - b) ** 2 for a, b, wi in zip(yl, pred, w))
        ss_tot = sum(wi * (a - mu) ** 2 for a, wi in zip(yl, w))
        return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0


# ======================================================================= scikit-learn HistGradientBoosting
class _HGB(_Booster):
    def __init__(self, loss='auto', learning_rate=0.1, max_iter=100, max_leaf_nodes=31, max_depth=None,
                 min_samples_leaf=20, l2_regularization=0.0, max_features=1.0, max_bins=255, early_stopping='auto',
                 validation_fraction=0.1, n_iter_no_change=10, tol=1e-7, random_state=None, class_weight=None, verbose=0,
                 categorical_features=None, monotonic_cst=None, interaction_cst=None, warm_start=False, scoring='loss'):
        self.loss = loss; self.learning_rate = learning_rate; self.max_iter = max_iter; self.max_leaf_nodes = max_leaf_nodes
        self.max_depth = max_depth; self.min_samples_leaf = min_samples_leaf; self.l2_regularization = l2_regularization
        self.max_features = max_features; self.max_bins = max_bins; self.early_stopping = early_stopping
        self.validation_fraction = validation_fraction; self.n_iter_no_change = n_iter_no_change; self.tol = tol
        self.random_state = random_state; self.class_weight = class_weight; self.verbose = verbose
        self.categorical_features = categorical_features; self.monotonic_cst = monotonic_cst
        self.interaction_cst = interaction_cst; self.warm_start = warm_start; self.scoring = scoring

    def _config(self, n):
        es = self.early_stopping == 'auto' and n > 10000 or self.early_stopping is True
        return dict(rounds=self.max_iter, lr=self.learning_rate, max_depth=-1 if self.max_depth is None else self.max_depth,
                    num_leaves=self.max_leaf_nodes or 0, mcw=1e-3, min_data=self.min_samples_leaf, lam=self.l2_regularization,
                    alpha=0.0, gamma=0.0, subsample=1.0, colsample=float(self.max_features), max_bin=min(int(self.max_bins), 255),
                    seed=_seed(self.random_state), val_fraction=self.validation_fraction if es and self.validation_fraction else 0,
                    patience=self.n_iter_no_change if es else 0, tol=self.tol, track=1)

    def fit(self, X, y, sample_weight=None):
        self._fit_engine(X, y, sample_weight)
        self.train_score_ = [-v for v in self._train_loss]
        self.validation_score_ = [-v for v in self._valid_loss] if self._valid_loss else []
        return self


class HistGradientBoostingClassifier(_ClassifierMixin, _HGB):
    def _loss_name(self, K):
        return 'log_loss' if K == 2 else 'softmax'


class HistGradientBoostingRegressor(_RegressorMixin, _HGB):
    def __init__(self, loss='squared_error', quantile=None, **kw):
        super().__init__(loss=loss, **kw)
        self.quantile = quantile

    def _loss_name(self, K):
        m = {'squared_error': 'squared_error', 'absolute_error': 'absolute_error', 'poisson': 'poisson', 'auto': 'squared_error'}
        if self.loss not in m:
            raise ValueError(f'Unsupported loss {self.loss!r}; use one of {sorted(m)}.')
        return m[self.loss]


# ======================================================================= scikit-learn GradientBoosting
class _GB(_Booster):
    def __init__(self, loss=None, learning_rate=0.1, n_estimators=100, subsample=1.0, criterion='friedman_mse',
                 min_samples_split=2, min_samples_leaf=1, min_weight_fraction_leaf=0.0, max_depth=3,
                 min_impurity_decrease=0.0, init=None, random_state=None, max_features=None, alpha=0.9, verbose=0,
                 max_leaf_nodes=None, warm_start=False, validation_fraction=0.1, n_iter_no_change=None, tol=1e-4,
                 ccp_alpha=0.0):
        self.loss = loss; self.learning_rate = learning_rate; self.n_estimators = n_estimators; self.subsample = subsample
        self.criterion = criterion; self.min_samples_split = min_samples_split; self.min_samples_leaf = min_samples_leaf
        self.min_weight_fraction_leaf = min_weight_fraction_leaf; self.max_depth = max_depth
        self.min_impurity_decrease = min_impurity_decrease; self.init = init; self.random_state = random_state
        self.max_features = max_features; self.alpha = alpha; self.verbose = verbose; self.max_leaf_nodes = max_leaf_nodes
        self.warm_start = warm_start; self.validation_fraction = validation_fraction
        self.n_iter_no_change = n_iter_no_change; self.tol = tol; self.ccp_alpha = ccp_alpha

    def _config(self, n):
        msl = self.min_samples_leaf
        msl = int(math.ceil(msl * n)) if isinstance(msl, float) and msl < 1 else int(msl)
        mf = self.max_features
        col = 1.0
        if mf is not None and mf != 1.0:
            p = getattr(self, '_p_hint', 1)
            k = {'sqrt': math.sqrt(p), 'log2': math.log2(max(p, 2)), 'auto': p}.get(mf, mf * p if isinstance(mf, float) else mf)
            col = max(1.0, float(k)) / max(p, 1)
        es = self.n_iter_no_change is not None
        return dict(rounds=self.n_estimators, lr=self.learning_rate, max_depth=-1 if self.max_depth is None else self.max_depth,
                    num_leaves=self.max_leaf_nodes or 0, mcw=0.0, min_data=max(msl, 1), lam=0.0, alpha=0.0,
                    gamma=0.5 * self.min_impurity_decrease * n if self.min_impurity_decrease else 0.0,
                    subsample=self.subsample, colsample=col, max_bin=255, seed=_seed(self.random_state),
                    val_fraction=self.validation_fraction if es else 0, patience=self.n_iter_no_change or 0, tol=self.tol,
                    delta=getattr(self, '_delta', 1.0), track=1)

    def fit(self, X, y, sample_weight=None, monitor=None):
        M = Matrix(X)
        self._p_hint = M.p
        if self._loss_name(2 if self._is_classifier else 1) == 'huber':  # delta = alpha-quantile of |y - median|
            yl = [float(v) for v in _vector(y, M.n)]
            med = sorted(yl)[len(yl) // 2]
            dev = sorted(abs(v - med) for v in yl)
            self._delta = max(dev[min(len(dev) - 1, int(self.alpha * len(dev)))], 1e-12)
        self._fit_engine(M, y, sample_weight)
        self.n_estimators_ = self.n_iter_
        self.train_score_ = list(self._train_loss)
        return self


class GradientBoostingClassifier(_ClassifierMixin, _GB):
    def __init__(self, loss='log_loss', **kw):
        super().__init__(loss=loss, **kw)

    def _loss_name(self, K):
        if self.loss not in ('log_loss', 'deviance'):
            raise ValueError(f'Unsupported loss {self.loss!r}; use "log_loss".')
        return 'log_loss' if K == 2 else 'softmax'


class GradientBoostingRegressor(_RegressorMixin, _GB):
    def __init__(self, loss='squared_error', **kw):
        super().__init__(loss=loss, **kw)

    def _loss_name(self, K):
        m = {'squared_error': 'squared_error', 'ls': 'squared_error', 'absolute_error': 'absolute_error', 'lad': 'absolute_error',
             'huber': 'huber'}
        if self.loss not in m:
            raise ValueError(f'Unsupported loss {self.loss!r}; use one of {sorted(m)}.')
        return m[self.loss]


# ======================================================================= XGBoost interface
class _XGB(_Booster):
    def __init__(self, n_estimators=100, learning_rate=None, max_depth=None, min_child_weight=None, subsample=None,
                 colsample_bytree=None, reg_lambda=None, reg_alpha=None, gamma=None, objective=None, max_leaves=None,
                 max_bin=None, grow_policy=None, random_state=None, n_jobs=None, early_stopping_rounds=None, eval_metric=None,
                 base_score=None, tree_method=None, booster=None, verbosity=None, importance_type=None, device=None,
                 use_label_encoder=None, scale_pos_weight=None, max_delta_step=None, seed=None, **kwargs):
        self.n_estimators = n_estimators; self.learning_rate = learning_rate; self.max_depth = max_depth
        self.min_child_weight = min_child_weight; self.subsample = subsample; self.colsample_bytree = colsample_bytree
        self.reg_lambda = reg_lambda; self.reg_alpha = reg_alpha; self.gamma = gamma; self.objective = objective
        self.max_leaves = max_leaves; self.max_bin = max_bin; self.grow_policy = grow_policy
        self.random_state = random_state if random_state is not None else seed; self.n_jobs = n_jobs
        self.early_stopping_rounds = early_stopping_rounds; self.eval_metric = eval_metric; self.base_score = base_score
        self.tree_method = tree_method; self.booster = booster; self.verbosity = verbosity
        self.importance_type = importance_type; self.device = device; self.use_label_encoder = use_label_encoder
        self.scale_pos_weight = scale_pos_weight; self.max_delta_step = max_delta_step
        for k, v in kwargs.items():  # xgboost aliases
            setattr(self, {'eta': 'learning_rate', 'lambda': 'reg_lambda', 'alpha': 'reg_alpha', 'min_split_loss': 'gamma'}.get(k, k), v)

    @staticmethod
    def _d(v, default):
        return default if v is None else v

    def _config(self, n):
        d = self._d
        return dict(rounds=self.n_estimators, lr=d(self.learning_rate, 0.3), max_depth=d(self.max_depth, 6) if d(self.max_depth, 6) > 0 else -1,
                    num_leaves=d(self.max_leaves, 0), mcw=d(self.min_child_weight, 1.0), min_data=1, lam=d(self.reg_lambda, 1.0),
                    alpha=d(self.reg_alpha, 0.0), gamma=0.5 * d(self.gamma, 0.0), subsample=d(self.subsample, 1.0),
                    colsample=d(self.colsample_bytree, 1.0), max_bin=min(d(self.max_bin, 256), 255), seed=_seed(self.random_state),
                    tol=0.0, delta=1.0)

    def fit(self, X, y, sample_weight=None, eval_set=None, verbose=False, early_stopping_rounds=None, group=None, qid=None,
            eval_group=None, eval_qid=None, **_):
        if qid is not None and group is None:
            group = _qid_groups(qid)
        if self._is_classifier and self.scale_pos_weight not in (None, 1, 1.0):
            yl = _vector(y, Matrix(X).n)
            pos = sorted(set(yl), key=lambda v: (str(type(v)), v))[-1]
            base_w = [1.0] * len(yl) if sample_weight is None else list(sample_weight)
            sample_weight = [w * (self.scale_pos_weight if v == pos else 1.0) for v, w in zip(yl, base_w)]
        es = early_stopping_rounds if early_stopping_rounds is not None else self.early_stopping_rounds
        self._fit_engine(X, y, sample_weight, eval_set=eval_set, group=group, patience=es if eval_set else 0)
        metric = self.eval_metric or {0: 'rmse', 1: 'logloss', 2: 'mlogloss', 3: 'poisson-nloglik', 4: 'ndcg', 5: 'mae', 6: 'mphe'}[self._loss]
        self.evals_result_ = {'validation_0': {metric: self._valid_loss}} if self._valid_loss is not None else {}
        if self._loss == 0 and self._valid_loss is not None:
            self.evals_result_['validation_0'][metric] = [math.sqrt(v) for v in self._valid_loss]
        self.best_iteration = self._best_round - 1
        self.best_score = min(self._valid_loss) if self._valid_loss else None
        return self

    def get_booster(self):
        return self


class XGBClassifier(_ClassifierMixin, _XGB):
    def _loss_name(self, K):
        obj = self.objective or ('binary:logistic' if K == 2 else 'multi:softprob')
        if obj.startswith('binary:'):
            if K != 2:
                raise ValueError(f'objective {obj!r} needs exactly two classes, got {K}.')
            return 'log_loss'
        if obj.startswith('multi:'):
            return 'softmax' if K > 2 else 'log_loss'
        raise ValueError(f'Unsupported objective {obj!r} for XGBClassifier.')


class XGBRegressor(_RegressorMixin, _XGB):
    def _loss_name(self, K):
        m = {'reg:squarederror': 'squared_error', 'reg:linear': 'squared_error', 'reg:absoluteerror': 'absolute_error',
             'reg:pseudohubererror': 'huber', 'count:poisson': 'poisson'}
        obj = self.objective or 'reg:squarederror'
        if obj not in m:
            raise ValueError(f'Unsupported objective {obj!r}; use one of {sorted(m)}.')
        return m[obj]


class XGBRanker(_RegressorMixin, _XGB):
    _is_ranker = True

    def _loss_name(self, K):
        return 'lambdarank'


# ======================================================================= LightGBM interface
class _LGBM(_Booster):
    def __init__(self, boosting_type='gbdt', num_leaves=31, max_depth=-1, learning_rate=0.1, n_estimators=100,
                 subsample_for_bin=200000, objective=None, class_weight=None, min_split_gain=0.0, min_child_weight=1e-3,
                 min_child_samples=20, subsample=1.0, subsample_freq=0, colsample_bytree=1.0, reg_alpha=0.0, reg_lambda=0.0,
                 random_state=None, n_jobs=None, importance_type='split', max_bin=255, verbose=-1, **kwargs):
        self.boosting_type = boosting_type; self.num_leaves = num_leaves; self.max_depth = max_depth
        self.learning_rate = learning_rate; self.n_estimators = n_estimators; self.subsample_for_bin = subsample_for_bin
        self.objective = objective; self.class_weight = class_weight; self.min_split_gain = min_split_gain
        self.min_child_weight = min_child_weight; self.min_child_samples = min_child_samples; self.subsample = subsample
        self.subsample_freq = subsample_freq; self.colsample_bytree = colsample_bytree; self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda; self.random_state = random_state; self.n_jobs = n_jobs
        self.importance_type = importance_type; self.max_bin = max_bin; self.verbose = verbose
        alias = {'min_data_in_leaf': 'min_child_samples', 'feature_fraction': 'colsample_bytree', 'bagging_fraction': 'subsample',
                 'bagging_freq': 'subsample_freq', 'lambda_l1': 'reg_alpha', 'lambda_l2': 'reg_lambda', 'num_iterations': 'n_estimators',
                 'n_iter': 'n_estimators', 'min_gain_to_split': 'min_split_gain', 'min_sum_hessian_in_leaf': 'min_child_weight',
                 'eta': 'learning_rate', 'seed': 'random_state'}
        for k, v in kwargs.items():
            setattr(self, alias.get(k, k), v)

    def _config(self, n):
        return dict(rounds=self.n_estimators, lr=self.learning_rate, max_depth=self.max_depth if self.max_depth and self.max_depth > 0 else -1,
                    num_leaves=self.num_leaves, mcw=self.min_child_weight, min_data=self.min_child_samples, lam=self.reg_lambda,
                    alpha=self.reg_alpha, gamma=0.5 * self.min_split_gain,
                    subsample=self.subsample if self.subsample_freq and self.subsample_freq > 0 else 1.0,
                    colsample=self.colsample_bytree, max_bin=min(int(self.max_bin), 255), seed=_seed(self.random_state),
                    tol=0.0, delta=getattr(self, 'alpha', 0.9) if (self.objective or '') == 'huber' else 1.0)

    def fit(self, X, y, sample_weight=None, eval_set=None, eval_names=None, eval_metric=None, callbacks=None,
            early_stopping_rounds=None, group=None, eval_group=None, init_score=None, categorical_feature='auto', **_):
        es = early_stopping_rounds
        for cb in callbacks or ():
            es = getattr(cb, 'stopping_rounds', es)
        self._fit_engine(X, y, sample_weight, eval_set=eval_set, group=group, patience=es if eval_set else 0)
        name = {0: 'l2', 1: 'binary_logloss', 2: 'multi_logloss', 3: 'poisson', 4: 'ndcg', 5: 'l1', 6: 'huber'}[self._loss]
        self.evals_result_ = {'valid_0': {name: self._valid_loss}} if self._valid_loss is not None else {}
        self.best_iteration_ = self._best_round if self._valid_loss is not None else 0
        self.n_estimators_ = self.n_iter_
        return self

    @property
    def booster_(self):
        return self


class LGBMClassifier(_ClassifierMixin, _LGBM):
    def _loss_name(self, K):
        obj = self.objective or ('binary' if K == 2 else 'multiclass')
        if obj in ('binary', 'cross_entropy', 'xentropy'):
            return 'log_loss'
        if obj in ('multiclass', 'softmax', 'multiclassova'):
            return 'softmax' if K > 2 else 'log_loss'
        raise ValueError(f'Unsupported objective {obj!r} for LGBMClassifier.')


class LGBMRegressor(_RegressorMixin, _LGBM):
    def _loss_name(self, K):
        m = {'regression': 'squared_error', 'l2': 'squared_error', 'mse': 'squared_error', 'regression_l2': 'squared_error',
             'regression_l1': 'absolute_error', 'l1': 'absolute_error', 'mae': 'absolute_error', 'huber': 'huber',
             'poisson': 'poisson'}
        obj = self.objective or 'regression'
        if obj not in m:
            raise ValueError(f'Unsupported objective {obj!r}; use one of {sorted(m)}.')
        return m[obj]


class LGBMRanker(_RegressorMixin, _LGBM):
    _is_ranker = True

    def _loss_name(self, K):
        return 'lambdarank'


def _qid_groups(qid):
    q = list(qid.tolist() if hasattr(qid, 'tolist') else qid)
    sizes, last = [], object()
    for v in q:
        if v != last:
            sizes.append(0); last = v
        sizes[-1] += 1
    return sizes


def _seed(rs):
    if rs is None:
        return 0
    if isinstance(rs, _random.Random):
        return rs.randrange(2 ** 62)
    return int(rs)


def early_stopping(stopping_rounds, first_metric_only=False, verbose=True, min_delta=0.0):
    """LightGBM-style callback object: pass in fit(callbacks=[early_stopping(20)])."""
    class _ES:
        pass
    cb = _ES(); cb.stopping_rounds = stopping_rounds
    return cb
