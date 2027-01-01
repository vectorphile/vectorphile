"""Support vector machines on vectorphile's native SMO solver (_vp_ml.svm, the libsvm algorithm).

SVC: C-support vector classification, one-vs-one for more than two classes (as libsvm), class weights, Platt-scaled
probabilities (pairwise coupling for multiclass). SVR: epsilon-support vector regression. Kernels: linear, rbf, poly, sigmoid.
"""
import array as _array
import math

from vectorphile.ml.tree import Matrix, _vector

try:
    from vectorphile._core import _vp_ml as _M
except ImportError as e:  # pragma: no cover
    raise ImportError("vectorphile's native solvers (_vp_ml) are missing. Build them with scripts/build_vp_core_win.bat "
                      "(Windows) or scripts/build_vp_core_linux.sh.") from e

_KERNELS = {'linear': 0, 'rbf': 1, 'poly': 2, 'sigmoid': 3}


def _rows(M, idx):
    out = _array.array('d')
    p, buf = M.p, M.buf
    if isinstance(buf, memoryview):
        flat = buf.cast('B').cast('d')
        for i in idx:
            out.extend(flat[i * p:(i + 1) * p])
    else:
        for i in idx:
            out.extend(buf[i * p:(i + 1) * p])
    return out


def _flat(M):
    return M.buf if not isinstance(M.buf, memoryview) else M.buf.cast('B').cast('d')


def _platt(dec, labels):
    """Sigmoid 1 / (1 + exp(A f + B)) fitted to decisions f for labels in {0, 1} (Lin, Lin & Weng 2007, Newton's method)."""
    prior1 = sum(labels); prior0 = len(labels) - prior1
    hi, lo = (prior1 + 1.0) / (prior1 + 2.0), 1.0 / (prior0 + 2.0)
    t = [hi if y else lo for y in labels]
    A, B = 0.0, math.log((prior0 + 1.0) / (prior1 + 1.0))
    def fval(A, B):
        s = 0.0
        for f, ti in zip(dec, t):
            z = f * A + B
            s += ti * z + math.log1p(math.exp(-z)) if z >= 0 else (ti - 1) * z + math.log1p(math.exp(z))
        return s
    fv = fval(A, B)
    for _ in range(100):
        h11 = h22 = 1e-12; h21 = g1 = g2 = 0.0
        for f, ti in zip(dec, t):
            z = f * A + B
            if z >= 0:
                p = math.exp(-z) / (1.0 + math.exp(-z)); q = 1.0 / (1.0 + math.exp(-z))
            else:
                p = 1.0 / (1.0 + math.exp(z)); q = math.exp(z) / (1.0 + math.exp(z))
            d2 = p * q; h11 += f * f * d2; h22 += d2; h21 += f * d2; d1 = ti - p; g1 += f * d1; g2 += d1
        if abs(g1) < 1e-5 and abs(g2) < 1e-5:
            break
        det = h11 * h22 - h21 * h21
        dA, dB = -(h22 * g1 - h21 * g2) / det, -(-h21 * g1 + h11 * g2) / det
        gd, step = g1 * dA + g2 * dB, 1.0
        while step >= 1e-10:
            nA, nB = A + step * dA, B + step * dB
            nf = fval(nA, nB)
            if nf < fv + 1e-4 * step * gd:
                A, B, fv = nA, nB, nf
                break
            step /= 2
        else:
            break
    return A, B


def _couple(r, k):
    """Class probabilities from pairwise ones r[i][j] = P(i | i or j) (Wu, Lin & Weng 2004, method 2)."""
    Q = [[0.0] * k for _ in range(k)]
    for i in range(k):
        for j in range(k):
            if i != j:
                Q[i][i] += r[j][i] ** 2
                Q[i][j] = -r[j][i] * r[i][j]
    p = [1.0 / k] * k
    for _ in range(max(100, k)):
        Qp = [sum(Q[t][j] * p[j] for j in range(k)) for t in range(k)]
        pQp = sum(p[t] * Qp[t] for t in range(k))
        if max(abs(Qp[t] - pQp) for t in range(k)) < 0.005 / k:
            break
        for t in range(k):
            diff = (-Qp[t] + pQp) / Q[t][t]
            p[t] += diff
            pQp = (pQp + diff * (diff * Q[t][t] + 2 * Qp[t])) / (1 + diff) / (1 + diff)
            for j in range(k):
                Qp[j] = (Qp[j] + diff * Q[t][j]) / (1 + diff)
                p[j] /= (1 + diff)
    return p


class _SVMBase:
    _PARAMS = ('C', 'kernel', 'degree', 'gamma', 'coef0', 'tol', 'cache_size', 'max_iter')

    def get_params(self, deep=True):
        return {k: getattr(self, k) for k in self._PARAMS}

    def set_params(self, **params):
        for k, v in params.items():
            setattr(self, k, v)
        return self

    def _setup(self, M):
        if self.kernel not in _KERNELS:
            raise ValueError(f"kernel must be one of {sorted(_KERNELS)}, not {self.kernel!r}")
        if self.gamma == 'scale':
            flat = _flat(M); N = len(flat)
            mean = sum(flat) / N
            var = sum((v - mean) ** 2 for v in flat) / N
            self._gamma = 1.0 / (M.p * var) if var > 0 else 1.0
        elif self.gamma == 'auto':
            self._gamma = 1.0 / M.p
        else:
            self._gamma = float(self.gamma)
        self.n_features_in_ = M.p
        return _KERNELS[self.kernel]

    def _solve(self, M, idx, target, task, C, Cn, eps=0.1):
        X = _rows(M, idx)
        coef, b, it = _M.svm(X, _array.array('d', target), len(idx), M.p, task, _KERNELS[self.kernel], self._gamma, float(self.coef0),
                             int(self.degree), float(C), float(Cn), float(eps), float(self.tol),
                             int(self.max_iter) if self.max_iter and self.max_iter > 0 else 10_000_000, float(self.cache_size))
        coef = _array.array('d', coef)
        sv = [t for t in range(len(idx)) if coef[t] != 0.0]
        return {'sv': [idx[t] for t in sv], 'coef': _array.array('d', (coef[t] for t in sv)), 'b': b, 'iter': it}

    def _decide(self, model, M, SVbuf):
        n_sv = len(model['coef'])
        if not n_sv:
            return [model['b']] * M.n
        return list(_array.array('d', _M.kernel_decision(SVbuf, model['coef'], n_sv, _flat(M), M.n, M.p, _KERNELS[self.kernel],
                                                         self._gamma, float(self.coef0), int(self.degree), model['b'])))


class SVC(_SVMBase):
    """C-support vector classification (Cortes & Vapnik 1995) solved by SMO."""
    _PARAMS = _SVMBase._PARAMS + ('class_weight', 'probability', 'decision_function_shape', 'random_state')

    def __init__(self, C=1.0, kernel='rbf', degree=3, gamma='scale', coef0=0.0, tol=1e-3, cache_size=200, max_iter=-1,
                 class_weight=None, probability=False, decision_function_shape='ovr', random_state=None):
        self.C, self.kernel, self.degree, self.gamma, self.coef0, self.tol = C, kernel, degree, gamma, coef0, tol
        self.cache_size, self.max_iter, self.class_weight, self.probability = cache_size, max_iter, class_weight, probability
        self.decision_function_shape, self.random_state = decision_function_shape, random_state

    def fit(self, X, y, sample_weight=None):
        M = Matrix(X)
        self._setup(M)
        yl = _vector(y, M.n)
        self.classes_ = sorted(set(yl))
        k = len(self.classes_)
        if k < 2:
            raise ValueError('SVC needs at least two classes.')
        by = {c: [i for i, v in enumerate(yl) if v == c] for c in self.classes_}
        if self.class_weight == 'balanced':
            cw = {c: M.n / (k * len(by[c])) for c in self.classes_}
        else:
            cw = {c: float((self.class_weight or {}).get(c, 1.0)) for c in self.classes_}
        self._pairs = []
        for a in range(k):
            for b in range(a + 1, k):
                ca, cb = self.classes_[a], self.classes_[b]
                idx = by[ca] + by[cb]
                target = [1.0] * len(by[ca]) + [-1.0] * len(by[cb])
                m = self._solve(M, idx, target, 0, self.C * cw[ca], self.C * cw[cb])
                m['a'], m['b_cls'] = a, b
                self._pairs.append(m)
        # One shared support-vector table, as libsvm stores it
        used = sorted({i for m in self._pairs for i in m['sv']})
        self.support_ = used
        self.support_vectors_ = [list(r) for r in (_rows(M, [i]) for i in used)]
        pos = {i: t for t, i in enumerate(used)}
        self._SV = _rows(M, used)
        for m in self._pairs:
            m['rows'] = _rows(M, m['sv'])
        self.n_support_ = [sum(1 for i in used if yl[i] == c) for c in self.classes_]
        self.n_iter_ = [m['iter'] for m in self._pairs]
        if self.probability:
            for m in self._pairs:
                dec = self._decide(m, M, m['rows'])
                ca = self.classes_[m['a']]
                rows = [i for i in range(M.n) if yl[i] in (ca, self.classes_[m['b_cls']])]
                m['platt'] = _platt([dec[i] for i in rows], [1 if yl[i] == ca else 0 for i in rows])
        del pos
        return self

    def _pair_decisions(self, X):
        M = Matrix(X)
        if M.p != self.n_features_in_:
            raise ValueError(f'Expected {self.n_features_in_} features, got {M.p}.')
        return [self._decide(m, M, m['rows']) for m in self._pairs], M.n

    def decision_function(self, X):
        dec, n = self._pair_decisions(X)
        k = len(self.classes_)
        if k == 2:
            return [-v for v in dec[0]]   # positive means classes_[1], as scikit-learn
        if self.decision_function_shape == 'ovo':
            return [[d[i] for d in dec] for i in range(n)]
        out = []
        for i in range(n):
            votes, conf = [0] * k, [0.0] * k
            for m, d in zip(self._pairs, dec):
                v = d[i]
                votes[m['a'] if v > 0 else m['b_cls']] += 1
                conf[m['a']] += v; conf[m['b_cls']] -= v
            # votes, broken by a monotone squash of the summed confidences (as scikit-learn's ovr shape)
            out.append([votes[c] + conf[c] / (3 * (abs(conf[c]) + 1)) for c in range(k)])
        return out

    def predict(self, X):
        dec, n = self._pair_decisions(X)
        k = len(self.classes_)
        out = []
        for i in range(n):
            votes = [0] * k
            for m, d in zip(self._pairs, dec):
                votes[m['a'] if d[i] > 0 else m['b_cls']] += 1
            out.append(self.classes_[max(range(k), key=lambda c: (votes[c], -c))])
        return out

    def predict_proba(self, X):
        if not self.probability:
            raise AttributeError('predict_proba is available when probability=True')
        dec, n = self._pair_decisions(X)
        k = len(self.classes_)
        out = []
        for i in range(n):
            r = [[0.0] * k for _ in range(k)]
            for m, d in zip(self._pairs, dec):
                A, B = m['platt']
                z = d[i] * A + B
                pa = math.exp(-z) / (1.0 + math.exp(-z)) if z >= 0 else 1.0 / (1.0 + math.exp(z))
                pa = min(max(pa, 1e-7), 1 - 1e-7)
                r[m['a']][m['b_cls']], r[m['b_cls']][m['a']] = pa, 1 - pa
            out.append([r[0][1], r[1][0]] if k == 2 else _couple(r, k))
        return out

    def predict_log_proba(self, X):
        import vectorphile.numpy as np
        with np.errstate(divide='ignore'):
            return np.log(np.array(self.predict_proba(X)))

    def score(self, X, y):
        preds = self.predict(X)
        y = _vector(y, len(preds))
        return sum(a == b for a, b in zip(preds, y)) / len(y)


class SVR(_SVMBase):
    """epsilon-support vector regression (Vapnik 1995; Smola & Schoelkopf 2004) solved by SMO."""
    _PARAMS = _SVMBase._PARAMS + ('epsilon',)

    def __init__(self, kernel='rbf', degree=3, gamma='scale', coef0=0.0, tol=1e-3, C=1.0, epsilon=0.1, cache_size=200,
                 max_iter=-1):
        self.kernel, self.degree, self.gamma, self.coef0, self.tol, self.C = kernel, degree, gamma, coef0, tol, C
        self.epsilon, self.cache_size, self.max_iter = epsilon, cache_size, max_iter

    def fit(self, X, y, sample_weight=None):
        M = Matrix(X)
        self._setup(M)
        yl = [float(v) for v in _vector(y, M.n)]
        m = self._solve(M, list(range(M.n)), yl, 1, self.C, self.C, self.epsilon)
        m['rows'] = _rows(M, m['sv'])
        self._model = m
        self.support_ = m['sv']
        self.dual_coef_ = list(m['coef'])
        self.intercept_ = m['b']
        self.n_iter_ = m['iter']
        return self

    def predict(self, X):
        M = Matrix(X)
        if M.p != self.n_features_in_:
            raise ValueError(f'Expected {self.n_features_in_} features, got {M.p}.')
        return self._decide(self._model, M, self._model['rows'])

    def score(self, X, y):
        preds = self.predict(X)
        y2 = [float(v) for v in _vector(y, len(preds))]
        mu = sum(y2) / len(y2)
        return float(1 - sum((a - b) ** 2 for a, b in zip(y2, preds)) / (sum((v - mu) ** 2 for v in y2) + 1e-12))


# ======================================================================= nu-SVM
class NuSVC(SVC):
    """nu-support vector classification (Schoelkopf et al. 2000): nu bounds the fraction of margin errors from above and
    of support vectors from below. One-vs-one for more than two classes, libsvm's nu solver."""
    _PARAMS = ('nu', 'kernel', 'degree', 'gamma', 'coef0', 'tol', 'cache_size', 'max_iter', 'class_weight', 'probability',
               'decision_function_shape', 'random_state')

    def __init__(self, *, nu=0.5, kernel='rbf', degree=3, gamma='scale', coef0=0.0, shrinking=True, probability=False, tol=1e-3,
                 cache_size=200, class_weight=None, verbose=False, max_iter=-1, decision_function_shape='ovr',
                 break_ties=False, random_state=None):
        super().__init__(C=1.0, kernel=kernel, degree=degree, gamma=gamma, coef0=coef0, tol=tol, cache_size=cache_size,
                         max_iter=max_iter, class_weight=class_weight, probability=probability,
                         decision_function_shape=decision_function_shape, random_state=random_state)
        self.nu = nu
        self.shrinking = shrinking
        self.verbose = verbose
        self.break_ties = break_ties

    def fit(self, X, y, sample_weight=None):
        if not 0 < float(self.nu) <= 1:
            raise ValueError('nu must be in (0, 1].')
        yl = _vector(y, len(y))
        counts = {}
        for v in yl:
            counts[v] = counts.get(v, 0) + 1
        cs = sorted(counts)
        for a in range(len(cs)):
            for b in range(a + 1, len(cs)):
                n1, n2 = counts[cs[a]], counts[cs[b]]
                if self.nu * (n1 + n2) / 2 > min(n1, n2):
                    raise ValueError('specified nu is infeasible')
        return super().fit(X, y, sample_weight)

    def _solve(self, M, idx, target, task, C, Cn, eps=0.1):
        return super()._solve(M, idx, target, 2, 1.0, 1.0, float(self.nu))


class NuSVR(SVR):
    """nu-support vector regression: nu replaces epsilon and bounds the fraction of support vectors."""
    _PARAMS = ('nu', 'C', 'kernel', 'degree', 'gamma', 'coef0', 'tol', 'cache_size', 'max_iter')

    def __init__(self, *, nu=0.5, C=1.0, kernel='rbf', degree=3, gamma='scale', coef0=0.0, shrinking=True, tol=1e-3,
                 cache_size=200, verbose=False, max_iter=-1):
        super().__init__(kernel=kernel, degree=degree, gamma=gamma, coef0=coef0, tol=tol, C=C, epsilon=0.0, cache_size=cache_size,
                         max_iter=max_iter)
        self.nu = nu
        self.shrinking = shrinking
        self.verbose = verbose

    def fit(self, X, y, sample_weight=None):
        if not 0 < float(self.nu) <= 1:
            raise ValueError('nu must be in (0, 1].')
        M = Matrix(X)
        self._setup(M)
        yl = [float(v) for v in _vector(y, M.n)]
        m = _SVMBase._solve(self, M, list(range(M.n)), yl, 3, self.C, self.C, float(self.nu))
        m['rows'] = _rows(M, m['sv'])
        self._model = m
        self.support_ = m['sv']
        self.dual_coef_ = list(m['coef'])
        self.intercept_ = m['b']
        self.n_iter_ = m['iter']
        return self


# ======================================================================= linear SVM (liblinear)
def _lin():
    from vectorphile._core import _vp_lin
    return _vp_lin


class LinearSVC:
    """Linear support vector classification (liblinear): L2 penalty with squared hinge (default) or hinge loss by dual
    coordinate descent; L1 penalty with squared hinge by accelerated proximal gradient. One-vs-rest for multi-class. The
    intercept is learnt as an extra feature of value intercept_scaling (and so regularised, as in liblinear)."""

    def __init__(self, penalty='l2', loss='squared_hinge', *, dual='auto', tol=1e-4, C=1.0, multi_class='ovr', fit_intercept=True,
                 intercept_scaling=1, class_weight=None, verbose=0, random_state=None, max_iter=1000):
        self.penalty, self.loss, self.dual, self.tol, self.C, self.multi_class = penalty, loss, dual, tol, C, multi_class
        self.fit_intercept, self.intercept_scaling, self.class_weight = fit_intercept, intercept_scaling, class_weight
        self.verbose, self.random_state, self.max_iter = verbose, random_state, max_iter

    _P = ('penalty', 'loss', 'dual', 'tol', 'C', 'multi_class', 'fit_intercept', 'intercept_scaling', 'class_weight', 'verbose',
          'random_state', 'max_iter')

    def get_params(self, deep=True):
        return {k: getattr(self, k) for k in self._P}

    def set_params(self, **params):
        for k, v in params.items():
            setattr(self, k, v)
        return self

    def fit(self, X, y, sample_weight=None):
        import random as _random
        from vectorphile.ml.discriminant_analysis import _encode
        M = Matrix(X); n, p = M.n, M.p
        flat = _flat(M)
        if self.penalty == 'l1' and self.loss == 'hinge':
            raise ValueError("penalty='l1' is not supported with loss='hinge'.")
        if self.multi_class != 'ovr':
            raise NotImplementedError("Only multi_class='ovr' is supported.")
        classes, codes = _encode(_vector(y, n))
        K = len(classes)
        if K < 2:
            raise ValueError('LinearSVC needs at least two classes.')
        self.classes_ = classes
        if self.class_weight == 'balanced':
            cnt = [codes.count(k) for k in range(K)]
            cw = [n / (K * c) for c in cnt]
        else:
            cw = [float((self.class_weight or {}).get(c, 1.0)) for c in classes]
        bias = float(self.intercept_scaling) if self.fit_intercept else 0.0
        seed = _random.Random(self.random_state).getrandbits(63)
        lossc = 1 if self.loss == 'hinge' else 2
        problems = [1] if K == 2 else list(range(K))
        self.coef_, self.intercept_, its = [], [], []
        for cls in problems:
            yb = _array.array('d', [1.0 if c == cls else -1.0 for c in codes])
            Cp = float(self.C) * cw[cls]
            Cn = float(self.C) * (cw[1 - cls] if K == 2 else 1.0)
            primal = self.dual is False or (self.dual == 'auto' and n > p)
            if self.penalty == 'l1':
                w, it = _l1_squared_hinge(flat, n, p, yb, Cp, Cn, bias, float(self.tol), int(self.max_iter))
            elif primal and lossc == 2:
                w, it = _l2_squared_hinge_newton(flat, n, p, yb, Cp, Cn, bias, float(self.tol), int(self.max_iter))
            else:
                w, it = _lin().linear_svc(flat, n, p, yb, Cp, Cn, lossc, bias, _dual_eps(self.tol), int(self.max_iter), seed)
                w = _array.array('d', w)
            self.coef_.append(list(w[:p])); self.intercept_.append(w[p] * bias if self.fit_intercept else 0.0); its.append(it)
        self.n_iter_ = max(its)
        if self.n_iter_ >= self.max_iter:
            import warnings
            warnings.warn('Liblinear failed to converge, increase the number of iterations.', RuntimeWarning, stacklevel=2)
        self.n_features_in_ = p
        return self

    def decision_function(self, X):
        from vectorphile.ml import _dense as D
        M = Matrix(X)
        if M.p != self.n_features_in_:
            raise ValueError(f'X has {M.p} features, the model was fitted with {self.n_features_in_}.')
        k = len(self.coef_)
        W = _array.array('d', [v for r in self.coef_ for v in r])
        S = D.gemm(_flat(M), M.n, M.p, W, k, tb=True)
        S = D.d(D._K.ewise(S, _array.array('d', self.intercept_) * M.n, M.n * k, 0, 0.0))
        return list(S) if k == 1 else D.rows(S, M.n, k)

    def predict(self, X):
        d = self.decision_function(X)
        if d and not isinstance(d[0], list):
            return [self.classes_[1 if v > 0 else 0] for v in d]
        return [self.classes_[max(range(len(r)), key=r.__getitem__)] for r in d]

    def score(self, X, y):
        pr = self.predict(X); yl = _vector(y, len(pr))
        return sum(a == b for a, b in zip(pr, yl)) / len(yl)


def _dual_eps(tol):
    return float(tol)


def _l2_squared_hinge_newton(flat, n, p, y, Cp, Cn, bias, tol, max_iter):
    """Primal Newton for 0.5 ||w||^2 + sum_i C_i max(0, 1 - y_i w.x_i)^2 (generalised Hessian I + 2 X_I^T C X_I, which is
    exact on the active set), with a backtracking line search; the bias feature is part of w."""
    from vectorphile.ml import _dense as D
    from vectorphile._core import _vp_kern as K
    q = p + 1
    A = D.augment(flat, n, p, bias)
    Cv = [Cp if v > 0 else Cn for v in y]
    sq2c = [math.sqrt(2.0 * c) for c in Cv]

    yv = _array.array('d', y); Cv = _array.array('d', Cv)
    Cy = D.d(K.ewise(Cv, yv, n, 1, 0.0))

    def fgrad(w):
        z = D.gemm(A, n, q, w, 1)
        m = D.d(K.ewise(z, yv, n, 7, 0.0))                              # max(0, 1 - y z)
        cm = D.d(K.ewise(m, Cv, n, 1, 0.0))
        f = 0.5 * K.vdot(w, w, q) + K.vdot(cm, m, n)
        r = D.d(K.ewise(D.d(K.ewise(m, Cy, n, 1, 0.0)), None, n, 2, -2.0))
        g = D.gemm(A, q, n, r, 1, ta=True)
        act = [i for i, v in enumerate(m) if v > 0]
        return f, D.d(K.ewise(g, w, q, 0, 0.0)), act

    w = _array.array('d', bytes(8 * q))
    f, g, act = fgrad(w)
    g0 = math.sqrt(sum(v * v for v in g)) or 1.0
    it = 0
    for it in range(1, max_iter + 1):
        gn = math.sqrt(sum(v * v for v in g))
        if gn <= tol * g0:
            break
        if act:
            Xa = D.take(A, n, q, act)
            sc = _array.array('d', [sq2c[i] for i in act])
            Xa = D.d(K.rowscale(Xa, len(act), q, sc))
            H = D.d(K.gram(Xa, len(act), q))
        else:
            H = _array.array('d', bytes(8 * q * q))
        H = D.d(K.ewise(H, None, q, 3, 1.0))
        d = D.solve_spd(H, q, _array.array('d', [-v for v in g]), 1)
        gd = sum(a * b for a, b in zip(g, d))
        step = 1.0
        while True:
            wn = _array.array('d', [w[j] + step * d[j] for j in range(q)])
            fn, gnw, actn = fgrad(wn)
            if fn <= f + 0.01 * step * gd or step < 1e-10:
                break
            step *= 0.5
        if f - fn <= 1e-15 * max(1.0, abs(f)):
            w, f, g, act = wn, fn, gnw, actn
            break
        w, f, g, act = wn, fn, gnw, actn
    return w, it


def _l1_squared_hinge(flat, n, p, y, Cp, Cn, bias, tol, max_iter):
    """min ||w||_1 + sum_i C_i max(0, 1 - y_i w.x_i)^2 by FISTA with backtracking (the bias feature is penalised too)."""
    from vectorphile.ml import _dense as D
    q = p + 1
    A = D.augment(flat, n, p, bias)
    Cv = _array.array('d', [Cp if v > 0 else Cn for v in y])

    from vectorphile._core import _vp_kern as K
    yv = _array.array('d', y)
    Cy = D.d(K.ewise(Cv, yv, n, 1, 0.0))

    def fg(w):
        z = D.gemm(A, n, q, w, 1)
        m = D.d(K.ewise(z, yv, n, 7, 0.0))
        f = K.vdot(D.d(K.ewise(m, Cv, n, 1, 0.0)), m, n)
        r = D.d(K.ewise(D.d(K.ewise(m, Cy, n, 1, 0.0)), None, n, 2, -2.0))
        return f, D.gemm(A, q, n, r, 1, ta=True)

    w = _array.array('d', bytes(8 * q)); v = _array.array('d', w); t = 1.0; L = 1.0
    F_old = math.inf; it = 0
    for it in range(1, max_iter * 10 + 1):
        fv, g = fg(v)
        while True:
            thr = 1.0 / L
            wn = _array.array('d', [0.0] * q)
            for j in range(q):
                u = v[j] - g[j] / L
                wn[j] = u - thr if u > thr else u + thr if u < -thr else 0.0
            fn, _ = fg(wn)
            d = [wn[j] - v[j] for j in range(q)]
            if fn <= fv + sum(g[j] * d[j] for j in range(q)) + 0.5 * L * sum(x * x for x in d) + 1e-12:
                break
            L *= 2.0
        Fn = fn + sum(abs(x) for x in wn)
        if Fn > F_old:
            t = 1.0; v = _array.array('d', w); F_old = math.inf; continue
        tn = 0.5 * (1 + math.sqrt(1 + 4 * t * t)); mom = (t - 1) / tn
        step = max(abs(wn[j] - w[j]) for j in range(q))
        v = _array.array('d', [wn[j] + mom * (wn[j] - w[j]) for j in range(q)])
        w = wn; t = tn
        rel = (F_old - Fn) / max(1.0, abs(Fn)) if F_old < math.inf else math.inf
        F_old = Fn
        if step <= tol * max(1.0, max(abs(x) for x in w)) and rel < tol * 1e-2:
            break
        L *= 0.9
    return w, it


class LinearSVR:
    """Linear support vector regression (liblinear dual coordinate descent): epsilon-insensitive (L1) or squared
    epsilon-insensitive (L2) loss with an L2 penalty."""

    def __init__(self, *, epsilon=0.0, tol=1e-4, C=1.0, loss='epsilon_insensitive', fit_intercept=True, intercept_scaling=1.0,
                 dual='auto', verbose=0, random_state=None, max_iter=1000):
        self.epsilon, self.tol, self.C, self.loss, self.fit_intercept = epsilon, tol, C, loss, fit_intercept
        self.intercept_scaling, self.dual, self.verbose, self.random_state, self.max_iter = intercept_scaling, dual, verbose, random_state, max_iter

    _P = ('epsilon', 'tol', 'C', 'loss', 'fit_intercept', 'intercept_scaling', 'dual', 'verbose', 'random_state', 'max_iter')

    def get_params(self, deep=True):
        return {k: getattr(self, k) for k in self._P}

    def set_params(self, **params):
        for k, v in params.items():
            setattr(self, k, v)
        return self

    def fit(self, X, y, sample_weight=None):
        import random as _random
        M = Matrix(X); n, p = M.n, M.p
        yv = _array.array('d', [float(v) for v in _vector(y, n)])
        bias = float(self.intercept_scaling) if self.fit_intercept else 0.0
        lossc = 1 if self.loss == 'epsilon_insensitive' else 2
        w, it = _lin().linear_svr(_flat(M), n, p, yv, float(self.C), float(self.epsilon), lossc, bias, float(self.tol),
                                  int(self.max_iter), _random.Random(self.random_state).getrandbits(63))
        w = _array.array('d', w)
        self.coef_ = list(w[:p]); self.intercept_ = w[p] * bias if self.fit_intercept else 0.0
        self.n_iter_ = it
        self.n_features_in_ = p
        return self

    def predict(self, X):
        from vectorphile.ml import _dense as D
        M = Matrix(X)
        if M.p != self.n_features_in_:
            raise ValueError(f'X has {M.p} features, the model was fitted with {self.n_features_in_}.')
        z = D.gemm(_flat(M), M.n, M.p, _array.array('d', self.coef_), 1)
        return [v + self.intercept_ for v in z]

    def score(self, X, y):
        from vectorphile.ml._base import r2
        return r2(self.predict(X), y)


def l1_min_c(X, y, *, loss='squared_hinge', fit_intercept=True, intercept_scaling=1.0):
    """The smallest C at which an L1-penalized linear classifier still uses a feature"""
    import vectorphile.numpy as np
    from vectorphile.ml._arr import classes_of, table
    if loss not in ('squared_hinge', 'log'):
        raise ValueError("loss must be 'squared_hinge' or 'log'.")
    X = table(X); c, at = classes_of(y)
    Y = np.where(at[:, None] == np.arange(len(c))[None], 1.0, -1.0)
    Y = Y[:, 1:] if len(c) == 2 else Y
    most = float(np.abs(Y.T @ X).max())
    if fit_intercept:
        most = max(most, abs(intercept_scaling) * float(np.abs(Y.sum(axis=0)).max()))
    if most == 0:
        raise ValueError('Ill-posed l1_min_c calculation: l1 will always select zero coefficients for this data')
    return (0.5 if loss == 'squared_hinge' else 2.0) / most


class OneClassSVM(_SVMBase):
    """One-class SVM for novelty / outlier detection (Schoelkopf et al. 2001), libsvm's solver: nu bounds the fraction of
    training outliers from above and of support vectors from below."""
    _PARAMS = ('kernel', 'degree', 'gamma', 'coef0', 'tol', 'nu', 'cache_size', 'max_iter')

    def __init__(self, *, kernel='rbf', degree=3, gamma='scale', coef0=0.0, tol=1e-3, nu=0.5, shrinking=True, cache_size=200,
                 verbose=False, max_iter=-1, random_state=None):
        self.kernel, self.degree, self.gamma, self.coef0, self.tol, self.nu = kernel, degree, gamma, coef0, tol, nu
        self.shrinking, self.cache_size, self.verbose, self.max_iter, self.random_state = shrinking, cache_size, verbose, max_iter, random_state

    def fit(self, X, y=None, sample_weight=None):
        if not 0 < float(self.nu) <= 1:
            raise ValueError('nu must be in (0, 1].')
        M = Matrix(X)
        self._setup(M)
        m = _SVMBase._solve(self, M, list(range(M.n)), [1.0] * M.n, 4, 1.0, 1.0, float(self.nu))
        m['rows'] = _rows(M, m['sv'])
        self._model = m
        self.support_ = m['sv']
        self.support_vectors_ = [list(m['rows'][t * M.p:(t + 1) * M.p]) for t in range(len(m['sv']))]
        self.dual_coef_ = [list(m['coef'])]
        self.intercept_ = [m['b']]
        self.offset_ = -m['b']
        self.n_iter_ = m['iter']
        return self

    def decision_function(self, X):
        M = Matrix(X)
        if M.p != self.n_features_in_:
            raise ValueError(f'Expected {self.n_features_in_} features, got {M.p}.')
        return self._decide(self._model, M, self._model['rows'])

    def score_samples(self, X):
        return [v + self.offset_ for v in self.decision_function(X)]

    def predict(self, X):
        return [1 if v > 0 else -1 for v in self.decision_function(X)]

    def fit_predict(self, X, y=None):
        return self.fit(X).predict(X)
