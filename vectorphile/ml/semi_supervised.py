"""Semi-supervised learning — pure Python, no third-party dependencies."""
from vectorphile.ml._base import BaseEstimator
import math
import random as _random
from typing import List, Optional, Union


def _dist_sq(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b))


def _rbf_weight(dist_sq, gamma):
    return math.exp(-gamma * dist_sq)


# ── Label Propagation ─────────────────────────────────────────────────────────

class LabelPropagation(BaseEstimator):
    """Label Propagation using an RBF affinity graph.

    Unlabeled samples receive soft labels by propagating information from
    labeled neighbors through the graph.  Labeled samples clamp their labels
    at every iteration (hard clamping).

    Usage::
        lp = LabelPropagation(kernel='rbf', gamma=20, max_iter=1000)
        lp.fit(X, y)        # y: int labels; -1 marks unlabeled
        preds = lp.predict(X_test)
    """

    def __init__(self, kernel='rbf', gamma=20.0, n_neighbors=7,
                 max_iter=1000, tol=1e-3):
        self.kernel = kernel
        self.gamma = gamma
        self.n_neighbors = n_neighbors
        self.max_iter = max_iter
        self.tol = tol

    def _build_affinity(self, X):
        n = len(X)
        if self.kernel == 'rbf':
            W = [[_rbf_weight(_dist_sq(X[i], X[j]), self.gamma)
                  for j in range(n)] for i in range(n)]
            # Zero diagonal
            for i in range(n): W[i][i] = 0.0
        else:
            # kNN graph
            W = [[0.0] * n for _ in range(n)]
            for i in range(n):
                dists = [(j, _dist_sq(X[i], X[j])) for j in range(n) if j != i]
                dists.sort(key=lambda t: t[1])
                for j, _ in dists[:self.n_neighbors]:
                    W[i][j] = 1.0
                    W[j][i] = 1.0
        return W

    def _row_normalize(self, W):
        n = len(W)
        T = []
        for i in range(n):
            s = sum(W[i]) + 1e-15
            T.append([w / s for w in W[i]])
        return T

    def fit(self, X, y):
        X2 = [[float(v) for v in row] for row in X]
        y2 = list(y)
        self.classes_ = sorted(set(v for v in y2 if v != -1))
        n_classes = len(self.classes_)
        cls_idx = {c: i for i, c in enumerate(self.classes_)}
        n = len(X2)

        W = self._build_affinity(X2)
        T = self._row_normalize(W)  # row-stochastic

        # F: label distribution (n, n_classes)
        F = [[0.0] * n_classes for _ in range(n)]
        Y = [[0.0] * n_classes for _ in range(n)]  # clamping matrix
        for i, label in enumerate(y2):
            if label != -1:
                ci = cls_idx[label]
                Y[i][ci] = 1.0
                F[i][ci] = 1.0

        for _ in range(self.max_iter):
            F_prev = [row[:] for row in F]
            # F = T @ F (propagate)
            F_new = [[sum(T[i][j] * F[j][c] for j in range(n))
                      for c in range(n_classes)] for i in range(n)]
            # Clamp labeled nodes
            for i, label in enumerate(y2):
                if label != -1:
                    F_new[i] = Y[i][:]
            F = F_new
            # Check convergence
            diff = max(abs(F[i][c] - F_prev[i][c])
                       for i in range(n) for c in range(n_classes))
            if diff < self.tol:
                break

        self.label_distributions_ = F
        self.X_train_ = X2
        self.y_train_ = y2
        self.T_ = T
        return self

    def predict_proba(self, X=None):
        """Return label distributions for training samples (or given X)."""
        return self.label_distributions_

    def predict(self, X=None):
        F = self.label_distributions_
        return [self.classes_[max(range(len(self.classes_)), key=lambda c: row[c])]
                for row in F]

    def score(self, X, y):
        preds = self.predict(X)
        y2 = [self.classes_[i] if isinstance(y[i], int) and y[i] < len(self.classes_)
              else y[i] for i in range(len(y))]
        return sum(a == b for a, b in zip(preds, y2)) / max(len(y), 1)


# ── Label Spreading ───────────────────────────────────────────────────────────

class LabelSpreading(BaseEstimator):
    """Label Spreading — softer variant of Label Propagation.

    Uses a regularized update: F = alpha * T @ F + (1 - alpha) * Y,
    so labels can "spread" even from incorrectly labeled nodes.

    Usage::
        ls = LabelSpreading(kernel='rbf', gamma=20, alpha=0.2)
        ls.fit(X, y)
        preds = ls.predict()
    """

    def __init__(self, kernel='rbf', gamma=20.0, n_neighbors=7,
                 alpha=0.2, max_iter=1000, tol=1e-3):
        self.kernel = kernel
        self.gamma = gamma
        self.n_neighbors = n_neighbors
        self.alpha = alpha
        self.max_iter = max_iter
        self.tol = tol

    def _build_normalized_laplacian(self, X):
        n = len(X)
        if self.kernel == 'rbf':
            W = [[_rbf_weight(_dist_sq(X[i], X[j]), self.gamma)
                  for j in range(n)] for i in range(n)]
            for i in range(n): W[i][i] = 0.0
        else:
            W = [[0.0] * n for _ in range(n)]
            for i in range(n):
                dists = [(j, _dist_sq(X[i], X[j])) for j in range(n) if j != i]
                dists.sort(key=lambda t: t[1])
                for j, _ in dists[:self.n_neighbors]:
                    W[i][j] = 1.0
                    W[j][i] = 1.0
        # Symmetric normalized: D^{-1/2} W D^{-1/2}
        d = [sum(W[i]) + 1e-15 for i in range(n)]
        d_inv_sqrt = [1.0 / math.sqrt(di) for di in d]
        S = [[d_inv_sqrt[i] * W[i][j] * d_inv_sqrt[j]
              for j in range(n)] for i in range(n)]
        return S

    def fit(self, X, y):
        X2 = [[float(v) for v in row] for row in X]
        y2 = list(y)
        self.classes_ = sorted(set(v for v in y2 if v != -1))
        n_classes = len(self.classes_)
        cls_idx = {c: i for i, c in enumerate(self.classes_)}
        n = len(X2)

        S = self._build_normalized_laplacian(X2)
        Y = [[0.0] * n_classes for _ in range(n)]
        for i, label in enumerate(y2):
            if label != -1:
                ci = cls_idx[label]
                Y[i][ci] = 1.0
        # Uniform prior for unlabeled
        for i, label in enumerate(y2):
            if label == -1:
                for c in range(n_classes):
                    Y[i][c] = 1.0 / n_classes

        F = [row[:] for row in Y]
        alpha = self.alpha
        for _ in range(self.max_iter):
            F_prev = [row[:] for row in F]
            SF = [[sum(S[i][j] * F[j][c] for j in range(n)) for c in range(n_classes)]
                  for i in range(n)]
            F = [[alpha * SF[i][c] + (1 - alpha) * Y[i][c]
                  for c in range(n_classes)] for i in range(n)]
            diff = max(abs(F[i][c] - F_prev[i][c])
                       for i in range(n) for c in range(n_classes))
            if diff < self.tol:
                break

        self.label_distributions_ = F
        self.X_train_ = X2
        self.y_train_ = y2
        return self

    def predict_proba(self, X=None):
        return self.label_distributions_

    def predict(self, X=None):
        F = self.label_distributions_
        return [self.classes_[max(range(len(self.classes_)), key=lambda c: row[c])]
                for row in F]

    def score(self, X, y):
        preds = self.predict(X)
        return sum(a == b for a, b in zip(preds, y)) / max(len(y), 1)


# ── Self-Training ─────────────────────────────────────────────────────────────

class SelfTrainingClassifier(BaseEstimator):
    """Self-training wrapper: iteratively adds confident unlabeled predictions.

    Wraps any classifier with a `predict_proba` method.  At each iteration,
    unlabeled samples predicted with high confidence are added to the labeled
    set and the base classifier is retrained.

    Usage::
        from vectorphile.ml import KNeighborsClassifier
        st = SelfTrainingClassifier(KNeighborsClassifier(n_neighbors=3),
                                    threshold=0.75, max_iter=10)
        st.fit(X, y)   # y: labels; None marks unlabeled
        preds = st.predict(X_test)
    """

    def __init__(self, base_classifier, threshold=0.75, max_iter=10,
                 criterion='threshold', k_best=10, verbose=False):
        self.base_classifier = base_classifier
        self.threshold = threshold
        self.max_iter = max_iter
        self.criterion = criterion
        self.k_best = k_best
        self.verbose = verbose

    def fit(self, X, y):
        X2 = [[float(v) for v in row] for row in X]
        y2 = [yi for yi in y]
        labeled_mask = [yi is not None and yi != -1 for yi in y2]
        unlabeled_mask = [not m for m in labeled_mask]

        X_l = [X2[i] for i in range(len(X2)) if labeled_mask[i]]
        y_l = [y2[i] for i in range(len(y2)) if labeled_mask[i]]
        X_u_idx = [i for i in range(len(X2)) if unlabeled_mask[i]]

        self.classes_ = sorted(set(y_l))

        for iteration in range(self.max_iter):
            if not X_u_idx:
                break
            self.base_classifier.fit(X_l, y_l)
            X_u = [X2[i] for i in X_u_idx]

            if hasattr(self.base_classifier, 'predict_proba'):
                probas = self.base_classifier.predict_proba(X_u)
                max_probs = [max(row) for row in probas]
                preds = [self.classes_[row.index(max(row))] for row in probas]
            else:
                raw_preds = self.base_classifier.predict(X_u)
                max_probs = [1.0] * len(raw_preds)
                preds = raw_preds

            if self.criterion == 'threshold':
                newly_labeled = [i for i, p in enumerate(max_probs) if p >= self.threshold]
            else:  # k_best
                sorted_idx = sorted(range(len(max_probs)), key=lambda i: -max_probs[i])
                newly_labeled = sorted_idx[:self.k_best]

            if not newly_labeled:
                break

            for li in newly_labeled:
                orig_i = X_u_idx[li]
                X_l.append(X2[orig_i])
                y_l.append(preds[li])

            added = set(X_u_idx[li] for li in newly_labeled)
            X_u_idx = [i for i in X_u_idx if i not in added]

            if self.verbose:
                print(f'Iter {iteration+1}: added {len(newly_labeled)} samples')

        # Final fit on all labeled
        self.base_classifier.fit(X_l, y_l)
        self.transduction_ = y2[:]
        return self

    def predict(self, X):
        return self.base_classifier.predict([[float(v) for v in row] for row in X])

    def predict_proba(self, X):
        if hasattr(self.base_classifier, 'predict_proba'):
            return self.base_classifier.predict_proba([[float(v) for v in row] for row in X])
        preds = self.predict(X)
        cls_idx = {c: i for i, c in enumerate(self.classes_)}
        result = []
        for p in preds:
            row = [0.0] * len(self.classes_)
            if p in cls_idx:
                row[cls_idx[p]] = 1.0
            result.append(row)
        return result

    def score(self, X, y):
        preds = self.predict(X)
        return sum(a == b for a, b in zip(preds, y)) / max(len(y), 1)


# ── Co-Training ───────────────────────────────────────────────────────────────

class CoTraining(BaseEstimator):
    """Co-training with two views (feature splits).

    Two classifiers are trained on different feature views.  Each teaches
    the other by contributing its most confident unlabeled predictions.

    Usage::
        from vectorphile.ml import LogisticRegression
        ct = CoTraining(LogisticRegression(), LogisticRegression(),
                        view1_cols=[0,1], view2_cols=[2,3])
        ct.fit(X, y)
        preds = ct.predict(X_test)
    """

    def __init__(self, clf1, clf2, view1_cols, view2_cols,
                 k=5, max_iter=50):
        self.clf1 = clf1
        self.clf2 = clf2
        self.view1_cols = list(view1_cols)
        self.view2_cols = list(view2_cols)
        self.k = k
        self.max_iter = max_iter

    def _view(self, X, cols):
        return [[row[c] for c in cols] for row in X]

    def fit(self, X, y):
        X2 = [[float(v) for v in row] for row in X]
        y2 = list(y)
        labeled = [i for i, yi in enumerate(y2) if yi is not None and yi != -1]
        unlabeled = [i for i, yi in enumerate(y2) if yi is None or yi == -1]
        self.classes_ = sorted(set(y2[i] for i in labeled))

        X_l = [X2[i] for i in labeled]
        y_l = [y2[i] for i in labeled]

        for _ in range(self.max_iter):
            if not unlabeled:
                break
            v1_l = self._view(X_l, self.view1_cols)
            v2_l = self._view(X_l, self.view2_cols)
            self.clf1.fit(v1_l, y_l)
            self.clf2.fit(v2_l, y_l)

            X_u = [X2[i] for i in unlabeled]
            v1_u = self._view(X_u, self.view1_cols)
            v2_u = self._view(X_u, self.view2_cols)

            def _top_k(clf, Xu, k):
                if hasattr(clf, 'predict_proba'):
                    probas = clf.predict_proba(Xu)
                    scores = [max(row) for row in probas]
                    preds = [self.classes_[row.index(max(row))] for row in probas]
                else:
                    preds = clf.predict(Xu)
                    scores = [1.0] * len(preds)
                top = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
                return [(i, preds[i]) for i in top]

            added = set()
            for i, label in _top_k(self.clf1, v1_u, self.k):
                if i not in added:
                    X_l.append(X_u[i])
                    y_l.append(label)
                    added.add(i)
            for i, label in _top_k(self.clf2, v2_u, self.k):
                if i not in added:
                    X_l.append(X_u[i])
                    y_l.append(label)
                    added.add(i)

            unlabeled = [unlabeled[i] for i in range(len(unlabeled)) if i not in added]

        # Final fit
        v1_l = self._view(X_l, self.view1_cols)
        v2_l = self._view(X_l, self.view2_cols)
        self.clf1.fit(v1_l, y_l)
        self.clf2.fit(v2_l, y_l)
        return self

    def predict(self, X):
        X2 = [[float(v) for v in row] for row in X]
        v1 = self._view(X2, self.view1_cols)
        v2 = self._view(X2, self.view2_cols)
        p1 = self.clf1.predict(v1)
        p2 = self.clf2.predict(v2)
        # Majority: use clf1 as default, tie-break with clf2
        return [a if a == b else a for a, b in zip(p1, p2)]

    def score(self, X, y):
        preds = self.predict(X)
        return sum(a == b for a, b in zip(preds, y)) / max(len(y), 1)


__all__ = [
    'LabelPropagation',
    'LabelSpreading',
    'SelfTrainingClassifier',
    'CoTraining',
]
