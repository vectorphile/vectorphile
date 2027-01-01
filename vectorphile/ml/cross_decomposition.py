"""Partial least squares and canonical correlation: directions in X and Y that vary together."""
from vectorphile.ml._arr import BaseEstimator, ClassNamePrefixFeaturesOutMixin, ConvergenceWarning, RegressorMixin, TransformerMixin, fitted, np, same_width, table, warnings

_EPS = 2.220446049250313e-16


def _prepare(est, X, y):
    X = table(X); Y = np.array(y.to_numpy() if hasattr(y, 'to_numpy') else y, dtype='float64'); est._predict_1d = Y.ndim == 1; Y = Y.reshape(-1, 1) if Y.ndim == 1 else Y; est.n_features_in_ = X.shape[1]
    if len(Y) != len(X): raise ValueError(f'Found input variables with inconsistent numbers of samples: [{len(X)}, {len(Y)}]')
    est._x_mean, est._y_mean = X.mean(axis=0), Y.mean(axis=0); X, Y = X - est._x_mean, Y - est._y_mean; out = []
    for A in (X, Y): s = A.std(axis=0, ddof=1) if est.scale else np.ones(A.shape[1]); out.append(np.where(s == 0, 1.0, s))
    est._x_std, est._y_std = out; return X / out[0], Y / out[1]


def _transform(est, X, y, A, B):
    fitted(est, 'x_weights_'); T = (same_width(est, table(X)) - est._x_mean) / est._x_std @ A
    if y is None: return T
    Y = np.array(y, dtype='float64'); Y = Y.reshape(-1, 1) if Y.ndim == 1 else Y; return T, (Y - est._y_mean) / est._y_std @ B


class _PLS(ClassNamePrefixFeaturesOutMixin, TransformerMixin, RegressorMixin, BaseEstimator):
    _canonical, _b, algorithm = False, False, 'nipals'

    def _first(self, X, Y):
        """The pair of directions with the largest covariance (or, for CCA, correlation)"""
        if self.algorithm == 'svd': U, _, Vt = np.linalg.svd(X.T @ Y, full_matrices=False); return U[:, 0], Vt[0]
        live = np.where((np.abs(Y) > _EPS).any(axis=0))[0]
        if len(live) == 0: return None
        t = Y[:, int(live[0])]; old = 100.0; PX, PY = (np.linalg.pinv(X, rcond=1e3 * _EPS * max(X.shape)), np.linalg.pinv(Y, rcond=1e3 * _EPS * max(Y.shape))) if self._b else (None, None)
        for i in range(self.max_iter):
            a = PX @ t if self._b else X.T @ t / (t @ t); a = a / (np.sqrt(a @ a) + _EPS); s = X @ a; b = PY @ s if self._b else Y.T @ s / (s @ s)
            if self._canonical: b = b / (np.sqrt(b @ b) + _EPS)
            t = Y @ b / (b @ b + _EPS); d = a - old
            if float(d @ d) < self.tol or Y.shape[1] == 1: break
            old = a
        else: warnings.warn('Maximum number of iterations reached', ConvergenceWarning)
        self.n_iter_.append(i + 1); return a, b

    def fit(self, X, y):
        X, Y = _prepare(self, X, y); n, p = X.shape; q = Y.shape[1]; k = self.n_components; most = min(n, p, q) if self._canonical else min(n, p); self.n_iter_ = []
        if not 1 <= k <= most: raise ValueError(f'`n_components` upper bound is {most}. Got {k} instead. Reduce `n_components`.')
        W, C, P, Q = np.zeros((p, k)), np.zeros((q, k)), np.zeros((p, k)), np.zeros((q, k))
        for i in range(k):
            Y = np.where((np.abs(Y) < 10 * _EPS).all(axis=0), 0.0, Y) if self.algorithm == 'nipals' else Y; r = self._first(X, Y)
            if r is None: warnings.warn(f'y residual is constant at iteration {i}'); break
            a, b = r; s = np.sign(a[int(np.abs(a).argmax())]); a, b = a * s, b * s; t = X @ a; u = Y @ b / (1 if self._canonical else b @ b); xl = t @ X / (t @ t); X = X - np.outer(t, xl); v = u if self._canonical else t; yl = v @ Y / (v @ v); Y = Y - np.outer(v, yl)
            W[:, i], C[:, i], P[:, i], Q[:, i] = a, b, xl, yl
        self.x_weights_, self.y_weights_, self.x_loadings_, self.y_loadings_ = W, C, P, Q; self.x_rotations_, self.y_rotations_ = W @ np.linalg.pinv(P.T @ W), C @ np.linalg.pinv(Q.T @ C)
        self.coef_ = (self.x_rotations_ @ Q.T * self._y_std).T / self._x_std; self.intercept_ = self._y_mean; self._n_features_out = k; return self

    def transform(self, X, y=None, copy=True): return _transform(self, X, y, self.x_rotations_ if hasattr(self, 'x_rotations_') else None, getattr(self, 'y_rotations_', None))
    def fit_transform(self, X, y=None): return self.fit(X, y).transform(X, y)

    def inverse_transform(self, X, y=None):
        fitted(self, 'x_loadings_'); A = table(X) @ self.x_loadings_.T * self._x_std + self._x_mean; return A if y is None else (A, table(y) @ self.y_loadings_.T * self._y_std + self._y_mean)

    def predict(self, X, copy=True): fitted(self, 'coef_'); P = (same_width(self, table(X)) - self._x_mean) @ self.coef_.T + self.intercept_; return P.reshape(-1) if self._predict_1d else P


class PLSRegression(_PLS):
    def __init__(self, n_components=2, *, scale=True, max_iter=500, tol=1e-6, copy=True): self.n_components, self.scale, self.max_iter, self.tol, self.copy = n_components, scale, max_iter, tol, copy
    def fit(self, X, y):
        super().fit(X, y); Xs = (table(X) - self._x_mean) / self._x_std; self.x_scores_ = Xs @ self.x_rotations_; Y = np.array(y, dtype='float64'); Y = (Y.reshape(len(Xs), -1) - self._y_mean) / self._y_std; U = []
        for i in range(self.n_components): b = self.y_weights_[:, i]; U.append(Y @ b / (b @ b)); Y = Y - np.outer(self.x_scores_[:, i], self.y_loadings_[:, i])
        self.y_scores_ = np.stack(U, axis=1); return self


class PLSCanonical(_PLS):
    _canonical = True
    def __init__(self, n_components=2, *, scale=True, algorithm='nipals', max_iter=500, tol=1e-6, copy=True): self.n_components, self.scale, self.algorithm, self.max_iter, self.tol, self.copy = n_components, scale, algorithm, max_iter, tol, copy


class CCA(_PLS):
    _canonical = _b = True
    def __init__(self, n_components=2, *, scale=True, max_iter=500, tol=1e-6, copy=True): self.n_components, self.scale, self.max_iter, self.tol, self.copy = n_components, scale, max_iter, tol, copy


class PLSSVD(ClassNamePrefixFeaturesOutMixin, TransformerMixin, BaseEstimator):
    def __init__(self, n_components=2, *, scale=True, copy=True): self.n_components, self.scale, self.copy = n_components, scale, copy
    def fit(self, X, y):
        X, Y = _prepare(self, X, y); k = self.n_components; most = min(X.shape[0], X.shape[1], Y.shape[1])
        if k > most: raise ValueError(f'`n_components` upper bound is {most}. Got {k} instead. Reduce `n_components`.')
        U, _, Vt = np.linalg.svd(X.T @ Y, full_matrices=False); U, V = U[:, :k], Vt[:k].T; s = np.sign(U[np.abs(U).argmax(axis=0), np.arange(k)]); self.x_weights_, self.y_weights_, self._n_features_out = U * s, V * s, k; return self
    def transform(self, X, y=None): return _transform(self, X, y, getattr(self, 'x_weights_', None), getattr(self, 'y_weights_', None))
    def fit_transform(self, X, y=None): return self.fit(X, y).transform(X, y)
