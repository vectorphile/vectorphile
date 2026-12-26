"""Multi-layer perceptrons on vectorphile's native _vp_nn kernels, with scikit-learn's parameters and semantics.

MLPClassifier (binary / multi-class / multi-label) and MLPRegressor (squared error or poisson), solvers 'adam', 'sgd'
(constant / invscaling / adaptive learning rate, momentum, Nesterov) and 'lbfgs'; L2 penalty alpha, mini-batches,
early stopping on a held-out validation fraction, partial_fit and warm_start, sample weights.
"""
import array as _array
import math
import random as _random
import warnings

from vectorphile.ml._base import BaseEstimator
from vectorphile.ml.tree import Matrix, _vector

try:
    from vectorphile._core import _vp_nn as _N
except ImportError as e:  # pragma: no cover
    raise ImportError("vectorphile's native neural-network kernels are missing. Build them with scripts/build_vp_core_win.bat "
                      "(Windows) or scripts/build_vp_core_linux.sh.") from e

_ACT = {'identity': 0, 'logistic': 1, 'tanh': 2, 'relu': 3}
_OUT = {'identity': 0, 'logistic': 1, 'softmax': 2, 'exp': 3}
_LOSS = {'squared_error': 0, 'log_loss': 1, 'binary_log_loss': 2, 'poisson': 3}


class ConvergenceWarning(UserWarning):
    pass


def _flat(X):
    M = X if isinstance(X, Matrix) else Matrix(X)
    f = M.flat()
    if not isinstance(f, _array.array):
        f = _array.array('d', f)
    return f, M.n, M.p


def _rows_take(f, p, idx):
    out = _array.array('d')
    for i in idx:
        out.extend(f[i * p:(i + 1) * p])
    return out


class _BaseMLP(BaseEstimator):
    _classifier = False

    def __init__(self, hidden_layer_sizes=(100,), activation='relu', *, solver='adam', alpha=0.0001, batch_size='auto',
                 learning_rate='constant', learning_rate_init=0.001, power_t=0.5, max_iter=200, shuffle=True, random_state=None,
                 tol=1e-4, verbose=False, warm_start=False, momentum=0.9, nesterovs_momentum=True, early_stopping=False,
                 validation_fraction=0.1, beta_1=0.9, beta_2=0.999, epsilon=1e-8, n_iter_no_change=10, max_fun=15000):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.activation = activation
        self.solver = solver
        self.alpha = alpha
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.learning_rate_init = learning_rate_init
        self.power_t = power_t
        self.max_iter = max_iter
        self.shuffle = shuffle
        self.random_state = random_state
        self.tol = tol
        self.verbose = verbose
        self.warm_start = warm_start
        self.momentum = momentum
        self.nesterovs_momentum = nesterovs_momentum
        self.early_stopping = early_stopping
        self.validation_fraction = validation_fraction
        self.beta_1 = beta_1
        self.beta_2 = beta_2
        self.epsilon = epsilon
        self.n_iter_no_change = n_iter_no_change
        self.max_fun = max_fun

    # ------------------------------------------------------------------ checks
    def _validate(self):
        if self.activation not in _ACT:
            raise ValueError(f"activation must be one of {sorted(_ACT)}, not {self.activation!r}.")
        if self.solver not in ('adam', 'sgd', 'lbfgs'):
            raise ValueError(f"solver must be 'adam', 'sgd' or 'lbfgs', not {self.solver!r}.")
        if self.learning_rate not in ('constant', 'invscaling', 'adaptive'):
            raise ValueError("learning_rate must be 'constant', 'invscaling' or 'adaptive'.")
        if self.alpha < 0 or self.learning_rate_init <= 0 or self.max_iter < 1:
            raise ValueError('alpha must be >= 0, learning_rate_init > 0 and max_iter >= 1.')
        if not 0 <= self.momentum <= 1 or not 0 <= self.beta_1 < 1 or not 0 <= self.beta_2 < 1 or self.epsilon <= 0:
            raise ValueError('momentum must be in [0, 1], beta_1 and beta_2 in [0, 1) and epsilon > 0.')
        if self.early_stopping and not 0 < self.validation_fraction < 1:
            raise ValueError('validation_fraction must be in (0, 1).')
        h = self.hidden_layer_sizes
        h = list(h) if hasattr(h, '__iter__') else [h]
        if any(int(v) <= 0 for v in h):
            raise ValueError(f'hidden_layer_sizes must be > 0, got {h}.')
        return [int(v) for v in h]

    # ------------------------------------------------------------------ parameters
    def _init_params(self, units, rng):
        factor = 2.0 if self.activation == 'logistic' else 6.0
        W, B = _array.array('d'), _array.array('d')
        u = rng.uniform
        for fi, fo in zip(units[:-1], units[1:]):
            bound = math.sqrt(factor / (fi + fo))
            W.extend(u(-bound, bound) for _ in range(fi * fo))
            B.extend(u(-bound, bound) for _ in range(fo))
        return W + B

    def _unpack(self):
        P, units = self._P, self._units
        coefs, inters, o = [], [], 0
        for fi, fo in zip(units[:-1], units[1:]):
            coefs.append([list(P[o + r * fo:o + (r + 1) * fo]) for r in range(fi)]); o += fi * fo
        for fo in units[1:]:
            inters.append(list(P[o:o + fo])); o += fo
        self.coefs_, self.intercepts_ = coefs, inters

    def _pack_from_attrs(self):
        P = _array.array('d')
        for c in self.coefs_:
            for r in c:
                P.extend(float(v) for v in r)
        for b in self.intercepts_:
            P.extend(float(v) for v in b)
        return P

    def _codes(self):
        loss = self.loss if not self._classifier else ('binary_log_loss' if self.out_activation_ == 'logistic' else 'log_loss')
        return _ACT[self.activation], _OUT[self.out_activation_], _LOSS[loss]

    # ------------------------------------------------------------------ core
    def _forward(self, f, n):
        if not hasattr(self, '_P'):
            raise RuntimeError(f'{type(self).__name__} is not fitted yet; call fit() first.')
        a, o, _ = self._codes()
        out = _array.array('d'); out.frombytes(_N.forward(f, n, self._units[0], self._ubuf, self._P, a, o))
        return out

    def _split(self, n, y_strat, rng):
        idx = list(range(n))
        n_val = max(1, int(math.ceil(self.validation_fraction * n)))
        if y_strat is None:
            rng.shuffle(idx)
            return idx[n_val:], idx[:n_val]
        groups = {}
        for i, c in enumerate(y_strat):
            groups.setdefault(c, []).append(i)
        val = []
        for c in sorted(groups, key=str):
            g = groups[c]; rng.shuffle(g)
            val.extend(g[:int(round(len(g) * n_val / n))])
        vs = set(val)
        train = [i for i in idx if i not in vs]
        rng.shuffle(train)
        return train, val

    def _fit(self, X, y, sample_weight=None, incremental=False):
        hidden = self._validate()
        f, n, p = _flat(X)
        Y, K, y_strat = self._encode_targets(y, n, incremental)
        sw = None
        if sample_weight is not None:
            sw = _array.array('d', [float(v) for v in _vector(sample_weight, n, 'sample_weight')])
        units = [p] + hidden + [K]
        first = not hasattr(self, '_P') or (not self.warm_start and not incremental)
        if not first and list(self._units) != units:
            raise ValueError(f'The network shape {units} does not match the fitted one {list(self._units)}.')
        if first:
            self._rng = _random.Random(self.random_state)
            self._units = units
            self._ubuf = _array.array('i', units)
            self._P = self._init_params(units, self._rng)
            self.n_iter_, self.t_ = 0, 0
            self.n_outputs_ = K
            self.n_layers_ = len(units)
            self.n_features_in_ = p
            self.out_activation_ = self._out_activation()
            self.loss_curve_ = []
            self._no_improvement_count = 0
            if self.early_stopping:
                self.validation_scores_, self.best_validation_score_, self.best_loss_ = [], -math.inf, None
            else:
                self.validation_scores_, self.best_validation_score_, self.best_loss_ = None, None, math.inf
        elif p != self.n_features_in_:
            raise ValueError(f'X has {p} features, the model was fitted with {self.n_features_in_}.')
        if self.solver == 'lbfgs':
            if incremental:
                raise AttributeError("partial_fit is only available for stochastic optimizers ('sgd' and 'adam').")
            self._fit_lbfgs(f, n, p, Y, K, sw)
        else:
            self._fit_stochastic(f, n, p, Y, K, sw, y_strat, incremental or not first)
        self._unpack()
        return self

    def _fit_lbfgs(self, f, n, p, Y, K, sw):
        a, o, l = self._codes()
        loss, it, nfev, status = _N.lbfgs(f, n, p, Y, K, sw, self._ubuf, self._P, a, o, l, float(self.alpha),
                                          int(self.max_iter), int(self.max_fun), float(self.tol))
        self.n_iter_ = it
        self.loss_ = loss
        self.loss_curve_ = None
        self.best_loss_ = None
        if status != 0:
            warnings.warn(f'lbfgs failed to converge after {it} iterations ({nfev} function evaluations). Increase the '
                          'number of iterations (max_iter) or scale the data.', ConvergenceWarning, stacklevel=3)

    def _fit_stochastic(self, f, n, p, Y, K, sw, y_strat, keep_optimizer):
        if not keep_optimizer or not hasattr(self, '_S1'):
            self._S1 = _array.array('d', bytes(8 * len(self._P)))
            self._S2 = _array.array('d', bytes(8 * len(self._P)))
            self._lr = float(self.learning_rate_init)
            self._adam_t = 0
        early = self.early_stopping
        incremental_call = getattr(self, '_incremental', False)
        if early and incremental_call:
            raise ValueError('partial_fit does not support early_stopping=True')
        rng = self._rng
        if early:
            tr, va = self._split(n, y_strat if self.n_outputs_ == 1 or not self._classifier else None, rng)
            if len(va) < 2:
                raise ValueError("The validation set is too small. Increase 'validation_fraction' or the size of your dataset.")
            fv, Yv_rows = _rows_take(f, p, va), va
            ft, Yt = _rows_take(f, p, tr), _rows_take(Y, K, tr)
            swt = None if sw is None else _array.array('d', [sw[i] for i in tr])
            swv = None if sw is None else [sw[i] for i in va]
            nt = len(tr)
        else:
            ft, Yt, swt, nt = f, Y, sw, n
        batch = min(200, nt) if self.batch_size == 'auto' else int(self.batch_size)
        if self.batch_size != 'auto' and (batch < 1 or batch > nt):
            warnings.warn('Got `batch_size` less than 1 or larger than sample size. It is going to be clipped', UserWarning, stacklevel=3)
        batch = max(1, min(batch, nt))
        a, o, l = self._codes()
        solver = 1 if self.solver == 'adam' else 0
        best_P = None
        for _ in range(int(self.max_iter)):
            lr = self._lr if solver == 0 else float(self.learning_rate_init)
            loss, self._adam_t = _N.epoch(ft, nt, p, Yt, K, swt, self._ubuf, self._P, a, o, l, float(self.alpha), batch,
                                          int(bool(self.shuffle)), rng.getrandbits(63), solver, self._S1, self._S2, lr,
                                          float(self.momentum), int(bool(self.nesterovs_momentum)), float(self.beta_1),
                                          float(self.beta_2), float(self.epsilon), int(self._adam_t))
            self.n_iter_ += 1
            self.loss_ = loss
            self.t_ += nt
            self.loss_curve_.append(loss)
            if self.verbose:
                print('Iteration %d, loss = %.8f' % (self.n_iter_, loss))
            if early:
                score = self._val_score(fv, len(va), Y, K, Yv_rows, swv)
                self.validation_scores_.append(score)
                if score < self.best_validation_score_ + self.tol:
                    self._no_improvement_count += 1
                else:
                    self._no_improvement_count = 0
                if score > self.best_validation_score_:
                    self.best_validation_score_ = score
                    best_P = _array.array('d', self._P)
            else:
                if loss > self.best_loss_ - self.tol:
                    self._no_improvement_count += 1
                else:
                    self._no_improvement_count = 0
                if loss < self.best_loss_:
                    self.best_loss_ = loss
            if solver == 0 and self.learning_rate == 'invscaling':
                self._lr = float(self.learning_rate_init) / (self.t_ + 1) ** self.power_t
            if self._no_improvement_count > self.n_iter_no_change:
                stop = True
                if solver == 0 and self.learning_rate == 'adaptive' and self._lr > 1e-6:
                    self._lr /= 5.0
                    stop = False
                if stop:
                    break
                self._no_improvement_count = 0
            if incremental_call:
                break
            if self.n_iter_ == self.max_iter:
                warnings.warn(f"Stochastic Optimizer: Maximum iterations ({self.max_iter}) reached and the optimization hasn't "
                              'converged yet.', ConvergenceWarning, stacklevel=3)
        if early and best_P is not None:
            self._P = best_P

    def _val_score(self, fv, nv, Y, K, rows, swv):
        out = self._forward(fv, nv)
        return self._score_rows(out, nv, Y, K, rows, swv)


class MLPClassifier(_BaseMLP):
    _classifier = True

    def _encode_targets(self, y, n, incremental):
        yl = y.tolist() if hasattr(y, 'tolist') else list(y)
        if len(yl) != n:
            raise ValueError(f'y has {len(yl)} values for {n} rows.')
        multilabel = bool(yl) and isinstance(yl[0], (list, tuple))
        if multilabel:
            K = len(yl[0])
            if not hasattr(self, 'classes_') or not (incremental or self.warm_start):
                self.classes_ = list(range(K))
            self._multilabel = True
            Y = _array.array('d', [float(v) for r in yl for v in r])
            return Y, K, None
        self._multilabel = False
        if hasattr(self, 'classes_') and (incremental or self.warm_start):
            classes = self.classes_
            unseen = set(yl) - set(classes)
            if unseen:
                raise ValueError(f'y contains labels {sorted(unseen, key=str)} not seen in the classes {classes}.')
        else:
            classes = sorted(set(yl), key=lambda v: (isinstance(v, str), v))
            self.classes_ = classes
        index = {c: i for i, c in enumerate(classes)}
        k = len(classes)
        if k < 2 and not incremental:
            raise ValueError('MLPClassifier needs samples of at least 2 classes.')
        if k <= 2:
            Y = _array.array('d', [1.0 if index[v] == 1 else 0.0 for v in yl])
            return Y, 1, yl
        Y = _array.array('d', bytes(8 * n * k))
        for i, v in enumerate(yl):
            Y[i * k + index[v]] = 1.0
        return Y, k, yl

    def _out_activation(self):
        return 'logistic' if self._multilabel or len(self.classes_) <= 2 else 'softmax'

    def fit(self, X, y, sample_weight=None):
        self._incremental = False
        return self._fit(X, y, sample_weight)

    def partial_fit(self, X, y, classes=None, sample_weight=None):
        if self.solver not in ('sgd', 'adam'):
            raise AttributeError("partial_fit is only available for stochastic optimizers ('sgd' and 'adam').")
        self._incremental = True
        try:
            if not hasattr(self, '_P'):
                if classes is None:
                    raise ValueError('classes must be passed on the first call to partial_fit.')
                cl = classes.tolist() if hasattr(classes, 'tolist') else list(classes)
                self.classes_ = sorted(cl, key=lambda v: (isinstance(v, str), v))
                return self._first_partial(X, y, sample_weight)
            return self._fit(X, y, sample_weight, incremental=True)
        finally:
            self._incremental = False

    def _first_partial(self, X, y, sample_weight):
        """initialise the network for the declared classes, then train one incremental epoch"""
        hidden = self._validate()
        f, n, p = _flat(X)
        Y, K, ys = self._encode_targets(y, n, True)
        units = [p] + hidden + [K]
        self._rng = _random.Random(self.random_state)
        self._units, self._ubuf = units, _array.array('i', units)
        self._P = self._init_params(units, self._rng)
        self.n_iter_, self.t_, self.n_outputs_, self.n_layers_, self.n_features_in_ = 0, 0, K, len(units), p
        self.out_activation_ = self._out_activation()
        self.loss_curve_, self._no_improvement_count = [], 0
        self.validation_scores_, self.best_validation_score_, self.best_loss_ = None, None, math.inf
        return self._fit(X, y, sample_weight, incremental=True)

    def _proba_flat(self, X):
        f, n, p = _flat(X)
        if p != self.n_features_in_:
            raise ValueError(f'X has {p} features, the model was fitted with {self.n_features_in_}.')
        return self._forward(f, n), n

    def predict_proba(self, X):
        out, n = self._proba_flat(X)
        K = self.n_outputs_
        if K == 1 and not self._multilabel:
            return [[1.0 - out[i], out[i]] for i in range(n)]
        return [list(out[i * K:(i + 1) * K]) for i in range(n)]

    def predict_log_proba(self, X):
        return [[math.log(v) if v > 0 else -math.inf for v in r] for r in self.predict_proba(X)]

    def _labels(self, out, n):
        K = self.n_outputs_
        if self._multilabel:
            return [[1 if out[i * K + k] > 0.5 else 0 for k in range(K)] for i in range(n)]
        if K == 1:
            c0, c1 = self.classes_[0], self.classes_[-1]
            return [c1 if out[i] > 0.5 else c0 for i in range(n)]
        cl = self.classes_
        res = []
        for i in range(n):
            row = out[i * K:(i + 1) * K]
            res.append(cl[max(range(K), key=row.__getitem__)])
        return res

    def predict(self, X):
        out, n = self._proba_flat(X)
        return self._labels(out, n)

    def _score_rows(self, out, nv, Y, K, rows, swv):
        pred = self._labels(out, nv)
        if self._multilabel:
            truth = [[int(Y[r * K + k] > 0.5) for k in range(K)] for r in rows]
        elif K == 1:
            truth = [self.classes_[1] if Y[r] > 0.5 else self.classes_[0] for r in rows]
        else:
            truth = [self.classes_[max(range(K), key=lambda k: Y[r * K + k])] for r in rows]
        w = swv or [1.0] * nv
        return sum(wi for a, b, wi in zip(pred, truth, w) if a == b) / sum(w)

    def score(self, X, y, sample_weight=None):
        pred = self.predict(X)
        yl = y.tolist() if hasattr(y, 'tolist') else list(y)
        if self._multilabel:
            yl = [list(r) for r in yl]
        w = sample_weight.tolist() if hasattr(sample_weight, 'tolist') else (list(sample_weight) if sample_weight is not None else [1.0] * len(yl))
        return sum(wi for a, b, wi in zip(pred, yl, w) if a == b) / sum(w)


class MLPRegressor(_BaseMLP):
    def __init__(self, loss='squared_error', hidden_layer_sizes=(100,), activation='relu', *, solver='adam', alpha=0.0001,
                 batch_size='auto', learning_rate='constant', learning_rate_init=0.001, power_t=0.5, max_iter=200, shuffle=True,
                 random_state=None, tol=1e-4, verbose=False, warm_start=False, momentum=0.9, nesterovs_momentum=True,
                 early_stopping=False, validation_fraction=0.1, beta_1=0.9, beta_2=0.999, epsilon=1e-8, n_iter_no_change=10,
                 max_fun=15000):
        super().__init__(hidden_layer_sizes, activation, solver=solver, alpha=alpha, batch_size=batch_size,
                         learning_rate=learning_rate, learning_rate_init=learning_rate_init, power_t=power_t, max_iter=max_iter,
                         shuffle=shuffle, random_state=random_state, tol=tol, verbose=verbose, warm_start=warm_start,
                         momentum=momentum, nesterovs_momentum=nesterovs_momentum, early_stopping=early_stopping,
                         validation_fraction=validation_fraction, beta_1=beta_1, beta_2=beta_2, epsilon=epsilon,
                         n_iter_no_change=n_iter_no_change, max_fun=max_fun)
        self.loss = loss

    def _encode_targets(self, y, n, incremental):
        if self.loss not in ('squared_error', 'poisson'):
            raise ValueError(f"loss must be 'squared_error' or 'poisson', not {self.loss!r}.")
        yl = y.tolist() if hasattr(y, 'tolist') else list(y)
        if len(yl) != n:
            raise ValueError(f'y has {len(yl)} values for {n} rows.')
        if yl and isinstance(yl[0], (list, tuple)):
            K = len(yl[0]); self._y1d = False
            Y = _array.array('d', [float(v) for r in yl for v in r])
        else:
            K = 1; self._y1d = True
            Y = _array.array('d', [float(v) for v in yl])
        if self.loss == 'poisson' and any(v < 0 for v in Y):
            raise ValueError("loss='poisson' requires non-negative y.")
        return Y, K, None

    def _out_activation(self):
        return 'exp' if self.loss == 'poisson' else 'identity'

    def fit(self, X, y, sample_weight=None):
        self._incremental = False
        return self._fit(X, y, sample_weight)

    def partial_fit(self, X, y, sample_weight=None):
        if self.solver not in ('sgd', 'adam'):
            raise AttributeError("partial_fit is only available for stochastic optimizers ('sgd' and 'adam').")
        self._incremental = True
        try:
            return self._fit(X, y, sample_weight, incremental=hasattr(self, '_P'))
        finally:
            self._incremental = False

    def predict(self, X):
        f, n, p = _flat(X)
        if p != getattr(self, 'n_features_in_', p):
            raise ValueError(f'X has {p} features, the model was fitted with {self.n_features_in_}.')
        out = self._forward(f, n)
        K = self.n_outputs_
        if K == 1 and self._y1d:
            return list(out)
        return [list(out[i * K:(i + 1) * K]) for i in range(n)]

    @staticmethod
    def _r2(pred, truth, K, w):
        tot = 0.0
        for k in range(K):
            yt = [t[k] for t in truth]; yp = [q[k] for q in pred]
            sw = sum(w)
            mu = sum(wi * v for wi, v in zip(w, yt)) / sw
            ss_res = sum(wi * (a - b) ** 2 for wi, a, b in zip(w, yt, yp))
            ss_tot = sum(wi * (a - mu) ** 2 for wi, a in zip(w, yt))
            tot += (1.0 - ss_res / ss_tot) if ss_tot > 0 else (1.0 if ss_res == 0 else 0.0)
        return tot / K

    def _score_rows(self, out, nv, Y, K, rows, swv):
        pred = [list(out[i * K:(i + 1) * K]) for i in range(nv)]
        truth = [list(Y[r * K:(r + 1) * K]) for r in rows]
        return self._r2(pred, truth, K, swv or [1.0] * nv)

    def score(self, X, y, sample_weight=None):
        pred = self.predict(X)
        yl = y.tolist() if hasattr(y, 'tolist') else list(y)
        if self._y1d:
            pred = [[v] for v in pred]; yl = [[float(v)] for v in yl]
        w = sample_weight.tolist() if hasattr(sample_weight, 'tolist') else (list(sample_weight) if sample_weight is not None else [1.0] * len(yl))
        return self._r2(pred, yl, self.n_outputs_, w)


__all__ = ['MLPClassifier', 'MLPRegressor', 'ConvergenceWarning']
