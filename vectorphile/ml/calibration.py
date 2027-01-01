"""Probabilities that mean what they say: Platt's sigmoid, isotonic regression, or one temperature."""
import math

from vectorphile.ml._arr import BaseEstimator, ClassifierMixin, MetaEstimatorMixin, classes_of, column, fitted, labels, np, rows, warnings
from vectorphile.ml._base import clone
from vectorphile.ml.frozen import FrozenEstimator
from vectorphile.ml.isotonic import IsotonicRegression
from vectorphile.ml.model_selection import LeaveOneOut, _parallel, check_cv, cross_val_predict


def _arr(v): return np.asarray(v.tolist() if hasattr(v, 'tolist') else v, dtype='float64')


class _Sigmoid:
    """1 / (1 + exp(a f + b)), fitted by Newton's method to Platt's smoothed targets"""
    def fit(self, f, y, w=None):
        f = f.reshape(-1); big = float(np.abs(f).max()); scale = big if big >= 30 else 1.0; f = f / scale; w = np.ones(len(f)) if w is None else w; pos = y > 0
        u = w if self.weighted else np.ones(len(f)); n1, n0 = float(u[pos].sum()), float(u[~pos].sum()); t = np.where(pos, (n1 + 1) / (n1 + 2), 1 / (n0 + 2)); a, b = 0.0, math.log((n0 + 1) / (n1 + 1))

        def loss(a, b): z = -(a * f + b); return float((w * (np.logaddexp(0.0, z) - t * z)).sum())
        cur = loss(a, b)
        for _ in range(100):
            z = -(a * f + b); p = 1 / (1 + np.exp(-z)); g = w * (t - p); h = w * p * (1 - p) + 1e-300; ga, gb = float((g * f).sum()), float(g.sum())
            haa, hab, hbb = float((h * f * f).sum()) + 1e-12, float((h * f).sum()), float(h.sum()) + 1e-12; det = haa * hbb - hab * hab
            if max(abs(ga), abs(gb)) < 1e-10 or det <= 0: break
            da, db = -(hbb * ga - hab * gb) / det, -(haa * gb - hab * ga) / det; s = 1.0
            while s > 1e-10 and not loss(a + s * da, b + s * db) <= cur: s /= 2
            new = loss(a + s * da, b + s * db)
            if s <= 1e-10: break
            a, b = a + s * da, b + s * db
            if cur - new <= 1e-15 * abs(cur): break
            cur = new
        self.a_, self.b_ = a / scale, b; return self

    weighted = False
    def predict(self, f): return 1 / (1 + np.exp(np.clip(self.a_ * f.reshape(-1) + self.b_, -700, 700)))


def _logits(S):
    if S.ndim == 1 or S.shape[1] == 1: S = S.reshape(-1, 1); return np.concatenate([-S, S], axis=1)
    return np.log(S + 1e-12) if bool(((S >= 0) & (S <= 1)).all()) and bool((np.abs(S.sum(axis=1) - 1) < 1e-8).all()) else S


def _softmax(Z): E = np.exp(Z - Z.max(axis=1, keepdims=True)); return E / E.sum(axis=1, keepdims=True)


class _Temperature:
    """softmax(beta * logits), with the one number beta that makes the log loss smallest"""
    def fit(self, S, codes, w=None):
        Z = _logits(S); n = len(codes); w = np.ones(n) if w is None else w; at = np.arange(n); own = Z[at, codes]; lo, hi = math.exp(-10), math.exp(10)
        def slope(beta): return float((w * ((_softmax(beta * Z) * Z).sum(axis=1) - own)).sum())     # the loss is convex in beta, so its slope crosses zero once
        if slope(lo) >= 0: self.beta_ = lo; return self
        if slope(hi) <= 0: self.beta_ = hi; return self
        for _ in range(200):
            mid = math.sqrt(lo * hi)
            if hi / lo < 1 + 1e-14: break
            if slope(mid) < 0: lo = mid
            else: hi = mid
        self.beta_ = math.sqrt(lo * hi); return self
    def predict(self, S): return _softmax(self.beta_ * _logits(S))


def _raw(est, X, method):
    """The scores to calibrate, one column per class (one in all for two classes). Probabilities become logits, except for the
    isotonic fit, for which only their order counts"""
    if not hasattr(est, 'predict_proba'): S = _arr(est.decision_function(X)); return S if S.ndim == 2 else S.reshape(-1, 1)
    P = _arr(est.predict_proba(X)); two = P.shape[1] == 2
    if method == 'isotonic': return P[:, 1:] if two else P
    P = np.clip(P, 2.220446049250313e-16, 1 - 2.220446049250313e-16)
    if method == 'temperature': L = np.log(P); return L - L.mean(axis=1, keepdims=True)
    P = P[:, 1:] if two else P; return np.log(P / (1 - P))


class _Calibrated:
    def __init__(self, estimator, method, classes): self.estimator, self.method, self.classes = estimator, method, classes

    def learn(self, S, codes, w):
        k = len(self.classes); self.where = [1] if k == 2 else [self.classes.tolist().index(c) for c in labels(self.estimator.classes_)]
        if self.method == 'temperature': self.calibrators = [_Temperature().fit(S, codes, w)]; return self
        self.calibrators = []
        for j, c in enumerate(self.where):
            y = (codes == c).astype('float64')
            if self.method == 'isotonic': m = IsotonicRegression(out_of_bounds='clip').fit(S[:, j], y, w)
            else: m = _Sigmoid(); m.weighted = w is not None; m.fit(S[:, j], y, w)
            self.calibrators.append(m)
        return self

    def predict_proba(self, X):
        S = _raw(self.estimator, X, self.method); k = len(self.classes)
        if self.method == 'temperature': return self.calibrators[0].predict(S)
        P = np.zeros((S.shape[0], k))
        for j, (c, m) in enumerate(zip(self.where, self.calibrators)): P[:, c] = m.predict(S[:, j])
        if k == 2: P[:, 0] = 1 - P[:, 1]
        else: s = P.sum(axis=1, keepdims=True); P = np.where(s == 0, 1 / k, P / np.where(s == 0, 1.0, s))
        return np.where((P > 1) & (P <= 1 + 1e-5), 1.0, P)


class CalibratedClassifierCV(ClassifierMixin, MetaEstimatorMixin, BaseEstimator):
    """Each fold's estimator is calibrated on the rows it did not see, and the calibrated copies are averaged.
    With ensemble=False one estimator is fitted on all rows and calibrated on its cross-validated scores."""
    def __init__(self, estimator=None, *, method='sigmoid', cv=None, n_jobs=None, ensemble='auto'): self.estimator, self.method, self.cv, self.n_jobs, self.ensemble = estimator, method, cv, n_jobs, ensemble

    def fit(self, X, y, sample_weight=None, **fit_params):
        if self.method not in ('sigmoid', 'isotonic', 'temperature'): raise ValueError(f"method must be 'sigmoid', 'isotonic' or 'temperature', got {self.method!r}")
        from vectorphile.ml.svm import LinearSVC
        est = LinearSVC(random_state=0) if self.estimator is None else self.estimator; y = labels(y); self.classes_, codes = classes_of(y); w = None if sample_weight is None else column(sample_weight, len(y), 'sample_weight')
        folds = self.cv if isinstance(self.cv, int) else getattr(self.cv, 'n_splits', None); low = min(y.count(c) for c in self.classes_.tolist())
        if folds and low < folds: raise ValueError(f'Requesting {folds}-fold cross-validation but provided less than {folds} examples for at least one class.')
        if isinstance(self.cv, LeaveOneOut): raise ValueError('LeaveOneOut cross-validation does not allow all classes to be present in test splits. Please use a cross-validation generator that allows all classes to appear in every test and train split.')
        together = isinstance(est, FrozenEstimator) if self.ensemble == 'auto' else not self.ensemble; cv = check_cv(self.cv, y, classifier=True); takes = w is not None and _takes_weight(est)
        if w is not None and not takes: warnings.warn(f'Since {type(est).__name__} does not appear to accept sample_weight, sample weights will only be used for the calibration itself.')
        if together:
            S = _raw_cv(est, X, y, cv, w if takes else None, self.method, fit_params); m = clone(est).fit(X, y, **fit_params, **({'sample_weight': w} if takes else {}))
            self.calibrated_classifiers_ = [_Calibrated(m, self.method, self.classes_).learn(S, codes, w)]
        else:
            def one(tr, te):
                m = clone(est).fit(rows(X, tr), [y[i] for i in tr], **fit_params, **({'sample_weight': w[np.asarray(tr)]} if takes else {})); te_ = np.asarray(te)
                return _Calibrated(m, self.method, self.classes_).learn(_raw(m, rows(X, te), self.method), codes[te_], None if w is None else w[te_])
            self.calibrated_classifiers_ = _parallel(one, list(cv.split(X, y)), self.n_jobs)
        m = self.calibrated_classifiers_[0].estimator
        if hasattr(m, 'n_features_in_'): self.n_features_in_ = m.n_features_in_
        return self

    def predict_proba(self, X): fitted(self, 'calibrated_classifiers_'); return sum(c.predict_proba(X) for c in self.calibrated_classifiers_) / len(self.calibrated_classifiers_)
    def predict(self, X): return self.classes_[self.predict_proba(X).argmax(axis=1)]


def _takes_weight(est):
    import inspect
    return 'sample_weight' in inspect.signature(est.fit).parameters


def _raw_cv(est, X, y, cv, w, method, kw):
    out = None
    for tr, te in cv.split(X, y):
        m = clone(est).fit(rows(X, tr), [y[i] for i in tr], **kw, **({'sample_weight': w[np.asarray(tr)]} if w is not None else {})); S = _raw(m, rows(X, te), method)
        if out is None: out = np.zeros((len(y), S.shape[1]))
        out[np.asarray(te)] = S
    return out


def calibration_curve(y_true, y_prob, *, pos_label=None, n_bins=5, strategy='uniform'):
    """(the share of positives, the mean predicted probability) in every bin that has rows"""
    y = labels(y_true); p = column(y_prob, len(y), 'y_prob'); names = sorted(set(y))
    if bool((p < 0).any()) or bool((p > 1).any()): raise ValueError('y_prob has values outside [0, 1].')
    if len(names) > 2: raise ValueError(f'Only binary classification is supported. Provided labels {names}.')
    if pos_label is None:
        if not (set(names) <= {0, 1} or set(names) <= {-1, 1}): raise ValueError(f'y_true takes value in {set(names)} and pos_label is not specified: either make y_true take value in {{0, 1}} or {{-1, 1}} or pass pos_label explicitly.')
        pos_label = 1
    if n_bins == 'cube_root': n_bins = math.ceil(len(y) ** (1 / 3))
    if strategy == 'uniform': edges = np.linspace(0.0, 1.0, n_bins + 1)
    elif strategy == 'quantile': edges = np.percentile(p, np.linspace(0, 1, n_bins + 1) * 100)
    else: raise ValueError("Invalid entry to 'strategy' input. Strategy must be either 'quantile' or 'uniform'.")
    at = np.searchsorted(edges[1:-1], p).tolist(); n, s, t = [0] * n_bins, [0.0] * n_bins, [0] * n_bins
    for b, v, c in zip(at, p.tolist(), y): n[b] += 1; s[b] += v; t[b] += c == pos_label
    k = [b for b in range(n_bins) if n[b]]; return np.asarray([t[b] / n[b] for b in k]), np.asarray([s[b] / n[b] for b in k])
