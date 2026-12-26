"""Linear and quadratic discriminant analysis on vectorphile's native dense kernels.

LinearDiscriminantAnalysis    solvers 'svd' (default), 'lsqr' and 'eigen'; shrinkage None, a float or 'auto' (Ledoit-Wolf);
                              transform() to the discriminant directions, explained_variance_ratio_.
QuadraticDiscriminantAnalysis per-class covariance through an SVD, reg_param, store_covariance.
Parameters, attributes and results follow scikit-learn.
"""
import array as _array
import math

from vectorphile.ml import _dense as D
from vectorphile.ml._base import BaseEstimator, accuracy
from vectorphile.ml.tree import Matrix, _vector


def _encode(y):
    yl = y.tolist() if hasattr(y, 'tolist') else list(y)
    classes = sorted(set(yl), key=lambda v: (str(type(v)), v))
    index = {c: i for i, c in enumerate(classes)}
    return classes, [index[v] for v in yl]


def _split_rows(flat, n, p, codes, K):
    """rows of each class as their own flat buffers"""
    idx = [_array.array('i') for _ in range(K)]
    for i, c in enumerate(codes):
        idx[c].append(i)
    return [D.take(flat, n, p, ix) for ix in idx]


class LinearClassifierMixin:
    """decision_function / predict / predict_proba from coef_ (K x p or 1 x p) and intercept_."""

    def _check(self, X):
        if not hasattr(self, 'coef_'):
            raise RuntimeError(f'{type(self).__name__} is not fitted yet; call fit() first.')
        M = Matrix(X)
        if M.p != self.n_features_in_:
            raise ValueError(f'X has {M.p} features, the model was fitted with {self.n_features_in_}.')
        return M

    def _scores(self, X):
        M = self._check(X); k = len(self.coef_)
        W = _array.array('d', [v for r in self.coef_ for v in r])
        S = D.gemm(M.flat(), M.n, M.p, W, k, tb=True)
        b = _array.array('d', self.intercept_) * M.n
        return D.d(D._K.ewise(S, b, M.n * k, 0, 0.0)), M.n, k

    def decision_function(self, X):
        S, n, k = self._scores(X)
        if k == 1:
            return list(S)
        return D.rows(S, n, k)

    def predict(self, X):
        S, n, k = self._scores(X)
        if k == 1:
            return [self.classes_[1 if s > 0 else 0] for s in S]
        cl = self.classes_
        return [cl[i] for i in D.argmax_rows(S, n, k)]

    def score(self, X, y, sample_weight=None):
        return accuracy(self.predict(X), y, sample_weight)


class LinearDiscriminantAnalysis(LinearClassifierMixin, BaseEstimator):
    def __init__(self, solver='svd', shrinkage=None, priors=None, n_components=None, store_covariance=False, tol=1e-4,
                 covariance_estimator=None):
        self.solver = solver
        self.shrinkage = shrinkage
        self.priors = priors
        self.n_components = n_components
        self.store_covariance = store_covariance
        self.tol = tol
        self.covariance_estimator = covariance_estimator

    # ---- statistics
    def _means(self, parts, p):
        return [list(D.col_means(part, len(part) // p, p)) if len(part) else [0.0] * p for part in parts]

    def _cov(self, A, m, p):
        """biased covariance of the rows of A, shrunk by self.shrinkage"""
        mu = D.col_means(A, m, p); Xc = D.center(A, m, p, mu)
        S = D.d(D._K.ewise(D._K.gram(Xc, m, p), None, p * p, 2, 1.0 / m))
        sh = self.shrinkage
        if sh is None:
            return S
        if sh == 'auto':
            # Ledoit-Wolf on standardised data, then scaled back (as scikit-learn does)
            sd = [math.sqrt(S[j * p + j]) or 1.0 for j in range(p)]
            Z = D.d(D._K.ewise(Xc, _array.array('d', [1.0 / s for s in sd]) * m, m * p, 1, 0.0))
            E = D.d(D._K.ewise(D._K.gram(Z, m, p), None, p * p, 2, 1.0 / m))
            s = _ledoit_wolf(Z, m, p, E)
            mu_t = sum(E[j * p + j] for j in range(p)) / p
            out = _array.array('d', [(1 - s) * E[i] for i in range(p * p)])
            for j in range(p):
                out[j * p + j] += s * mu_t
            for i in range(p):
                for j in range(p):
                    out[i * p + j] *= sd[i] * sd[j]
            return out
        s = float(sh)
        if not 0 <= s <= 1:
            raise ValueError('shrinkage must be in [0, 1], None or "auto".')
        mu_t = sum(S[j * p + j] for j in range(p)) / p
        out = _array.array('d', [(1 - s) * v for v in S])
        for j in range(p):
            out[j * p + j] += s * mu_t
        return out

    def fit(self, X, y):
        M = Matrix(X); n, p = M.n, M.p
        flat = M.flat()
        classes, codes = _encode(_vector(y, n))
        K = len(classes)
        if K < 2:
            raise ValueError('LinearDiscriminantAnalysis needs at least 2 classes.')
        if n <= K:
            raise ValueError('The number of samples must be more than the number of classes.')
        self.classes_ = classes; self.n_features_in_ = p
        counts = [0] * K
        for c in codes:
            counts[c] += 1
        if self.priors is None:
            pri = [c / n for c in counts]
        else:
            pri = [float(v) for v in self.priors]; s = sum(pri); pri = [v / s for v in pri]
        self.priors_ = pri
        parts = _split_rows(flat, n, p, codes, K)
        self.means_ = self._means(parts, p)
        self.xbar_ = [sum(pri[k] * self.means_[k][j] for k in range(K)) for j in range(p)]
        max_comp = min(K - 1, p)
        if self.n_components is not None and self.n_components > max_comp:
            raise ValueError('n_components cannot be larger than min(n_features, n_classes - 1).')
        self._max_components = self.n_components or max_comp
        solver = self.solver
        if solver == 'svd':
            if self.shrinkage is not None:
                raise NotImplementedError('shrinkage is not supported with the svd solver.')
            self._solve_svd(parts, counts, n, p, K, pri)
        elif solver in ('lsqr', 'eigen'):
            Sw = _array.array('d', bytes(8 * p * p))
            for k in range(K):
                m = counts[k]
                if m:
                    C = self._cov(parts[k], m, p)
                    for i in range(p * p):
                        Sw[i] += pri[k] * C[i]
            self.covariance_ = D.rows(Sw, p, p)
            Mt = _array.array('d', [self.means_[k][j] for j in range(p) for k in range(K)])     # p x K
            if solver == 'lsqr':
                W = D.lstsq(Sw, p, p, Mt, K)                                                   # p x K
                coef = [[W[j * K + k] for j in range(p)] for k in range(K)]
            else:
                St = self._cov(flat, n, p)
                Sb = _array.array('d', [St[i] - Sw[i] for i in range(p * p)])
                vals, vecs = _gen_eigh(Sb, Sw, p)                                              # descending, vectors as rows
                self.explained_variance_ratio_ = [v / (sum(vals) or 1.0) for v in vals][:self._max_components]
                self.scalings_ = [[vecs[c * p + j] for c in range(p)] for j in range(p)]       # columns = eigenvectors
                # coef = means @ V V^T
                Vr = vecs                                                                      # p x p (rows = vectors)
                MV = D.gemm(_array.array('d', [v for r in self.means_ for v in r]), K, p, Vr, p, tb=True)   # K x p
                C2 = D.gemm(MV, K, p, Vr, p)
                coef = D.rows(C2, K, p)
            self.coef_ = coef
            self.intercept_ = [-0.5 * sum(self.means_[k][j] * coef[k][j] for j in range(p)) + math.log(pri[k]) for k in range(K)]
        else:
            raise ValueError(f'Unknown solver {solver!r}.')
        if K == 2:
            self.coef_ = [[self.coef_[1][j] - self.coef_[0][j] for j in range(p)]]
            self.intercept_ = [self.intercept_[1] - self.intercept_[0]]
        return self

    def _solve_svd(self, parts, counts, n, p, K, pri):
        Xc = _array.array('d')
        for k in range(K):
            if counts[k]:
                Xc.extend(D.center(parts[k], counts[k], p, self.means_[k]))
        cs = D.d(D._K.colsumsq(Xc, n, p))
        mean_c = D.col_means(Xc, n, p)
        std = [math.sqrt(max(cs[j] / n - mean_c[j] ** 2, 0.0)) or 1.0 for j in range(p)]
        fac = 1.0 / n
        sc = _array.array('d', [math.sqrt(fac) / s for s in std]) * n
        Z = D.d(D._K.ewise(Xc, sc, n * p, 1, 0.0))
        _, S, Vt = D.svd(Z, n, p)
        rank = sum(1 for s in S if s > self.tol)
        # scalings (p x rank) = (Vt[:rank] / std).T / S[:rank]
        scal = [[Vt[c * p + j] / std[j] / S[c] for c in range(rank)] for j in range(p)]
        if self.store_covariance:
            self.covariance_ = self._within_cov(parts, counts, p, K, pri)
        fac2 = 1.0 if K == 1 else 1.0 / (K - 1)
        # B (K x rank) = (sqrt(n pri fac2) (means - xbar)) @ scalings
        B = _array.array('d')
        for k in range(K):
            w = math.sqrt(n * pri[k] * fac2)
            diff = [w * (self.means_[k][j] - self.xbar_[j]) for j in range(p)]
            B.extend(sum(diff[j] * scal[j][c] for j in range(p)) for c in range(rank))
        _, S2, Vt2 = D.svd(B, K, rank)
        tot = sum(s * s for s in S2) or 1.0
        self.explained_variance_ratio_ = [s * s / tot for s in S2][:self._max_components]
        r2 = sum(1 for s in S2 if s > self.tol * (S2[0] if len(S2) else 0))
        # scalings_ = scal @ Vt2.T[:, :r2]  (p x r2)
        self.scalings_ = [[sum(scal[j][c] * Vt2[t * rank + c] for c in range(rank)) for t in range(r2)] for j in range(p)]
        coef = [[sum((self.means_[k][j] - self.xbar_[j]) * self.scalings_[j][t] for j in range(p)) for t in range(r2)] for k in range(K)]
        self.intercept_ = [-0.5 * sum(v * v for v in coef[k]) + math.log(pri[k]) for k in range(K)]
        self.coef_ = [[sum(coef[k][t] * self.scalings_[j][t] for t in range(r2)) for j in range(p)] for k in range(K)]
        for k in range(K):
            self.intercept_[k] -= sum(self.xbar_[j] * self.coef_[k][j] for j in range(p))

    def _within_cov(self, parts, counts, p, K, pri):
        out = [[0.0] * p for _ in range(p)]
        for k in range(K):
            if counts[k]:
                C = self._cov(parts[k], counts[k], p)
                for i in range(p):
                    for j in range(p):
                        out[i][j] += pri[k] * C[i * p + j]
        return out

    def transform(self, X):
        if self.solver == 'lsqr':
            raise NotImplementedError("transform is not available with solver='lsqr'.")
        M = self._check(X); p = M.p; k = self._max_components
        if self.solver == 'svd':
            Xc = D.center(M.flat(), M.n, p, self.xbar_)
        else:
            Xc = M.flat()
        k = min(k, len(self.scalings_[0]))
        W = _array.array('d', [self.scalings_[j][t] for j in range(p) for t in range(k)])
        return D.rows(D.gemm(Xc, M.n, p, W, k), M.n, k)

    def fit_transform(self, X, y):
        return self.fit(X, y).transform(X)

    def predict_proba(self, X):
        S, n, k = self._scores(X)
        if k == 1:
            out = []
            for s in S:
                e = 1.0 / (1.0 + math.exp(-s)) if s >= 0 else math.exp(s) / (1.0 + math.exp(s))
                out.append([1.0 - e, e])
            return out
        return D.softmax_rows(S, n, k)

    def predict_log_proba(self, X):
        return [[math.log(v) if v > 0 else -math.inf for v in r] for r in self.predict_proba(X)]


def _ledoit_wolf(Z, n, p, emp):
    """scikit-learn's ledoit_wolf_shrinkage for centred data Z (n x p) with emp = Z^T Z / n"""
    Z2 = D.d(D._K.ewise(Z, Z, n * p, 1, 0.0))
    trace = [emp[j * p + j] for j in range(p)]
    mu = sum(trace) / p
    beta_ = sum(D.d(D._K.gram(Z2, n, p)))                       # sum((Z^2)^T Z^2)
    G = D.d(D._K.gram(Z, n, p))
    delta_ = sum(v * v for v in G) / (n * n)
    beta = 1.0 / (p * n) * (beta_ / n - delta_)
    delta = (delta_ - 2.0 * mu * sum(trace) + p * mu * mu) / p
    beta = min(beta, delta)
    return 0.0 if beta == 0 else beta / delta


def _gen_eigh(A, B, n):
    """Generalised symmetric problem A v = w B v with B positive definite: values descending, vectors as rows,
    normalised so that v^T B v = 1 (LAPACK / scipy convention)."""
    L = D.cholesky(B, n)
    # M = L^-1 A L^-T
    Y = D.d(D._K.trsolve(L, n, A, n, 0))                 # L^-1 A
    Yt = D.T(Y, n, n)
    M = D.d(D._K.trsolve(L, n, Yt, n, 0))                # L^-1 (L^-1 A)^T = L^-1 A L^-T (A symmetric)
    w, V = D.eigh(M, n)                                  # rows: eigenvectors u, ascending
    U = D.T(V, n, n)                                     # columns u
    X = D.d(D._K.trsolve(L, n, U, n, 1))                 # L^-T U: columns are the generalised vectors
    order = list(range(n - 1, -1, -1))
    vals = [w[i] for i in order]
    Xt = D.T(X, n, n)                                    # rows = vectors
    vecs = _array.array('d')
    for i in order:
        vecs.extend(Xt[i * n:(i + 1) * n])
    return vals, vecs


class QuadraticDiscriminantAnalysis(BaseEstimator):
    def __init__(self, solver='svd', shrinkage=None, priors=None, reg_param=0.0, store_covariance=False, tol=1e-4,
                 covariance_estimator=None):
        self.solver = solver
        self.shrinkage = shrinkage
        self.covariance_estimator = covariance_estimator
        self.priors = priors
        self.reg_param = reg_param
        self.store_covariance = store_covariance
        self.tol = tol

    def fit(self, X, y):
        M = Matrix(X); n, p = M.n, M.p
        classes, codes = _encode(_vector(y, n))
        K = len(classes)
        if K < 2:
            raise ValueError('QuadraticDiscriminantAnalysis needs at least 2 classes.')
        self.classes_ = classes; self.n_features_in_ = p
        counts = [0] * K
        for c in codes:
            counts[c] += 1
        if self.priors is None:
            self.priors_ = [c / n for c in counts]
        else:
            pri = [float(v) for v in self.priors]; s = sum(pri); self.priors_ = [v / s for v in pri]
        parts = _split_rows(M.flat(), n, p, codes, K)
        self.means_, self.scalings_, self.rotations_ = [], [], []
        cov = [] if self.store_covariance else None
        reg = float(self.reg_param)
        if self.solver == 'svd' and self.shrinkage is not None:
            raise NotImplementedError("shrinkage not supported with 'svd' solver.")
        if self.solver not in ('svd', 'eigen'):
            raise ValueError(f'Unknown solver {self.solver!r}.')
        shrink = LinearDiscriminantAnalysis(shrinkage=self.shrinkage)
        for k in range(K):
            m = counts[k]
            if m < 2:
                raise ValueError(f'y has only 1 sample in class {classes[k]}, covariance is ill defined.')
            mu = list(D.col_means(parts[k], m, p)); self.means_.append(mu)
            if self.solver == 'svd':
                Xc = D.center(parts[k], m, p, mu)
                _, S, Vt = D.svd(Xc, m, p)
                r = len(S)
                S2 = [(1 - reg) * (sv * sv) / m + reg for sv in S]
                rot = [[Vt[c * p + j] for c in range(r)] for j in range(p)]                 # p x r (Vt.T)
            else:
                Cv = shrink._cov(parts[k], m, p)
                w, V = D.eigh(Cv, p)
                order = sorted(range(p), key=lambda i: -w[i])
                S2 = [w[i] for i in order]; r = p
                rot = [[V[i * p + j] for i in order] for j in range(p)]
            rank = sum(1 for v in S2 if v > self.tol)
            if rank < p:
                if self.solver == 'svd' and m <= p:
                    raise ValueError(f'The covariance matrix of class {classes[k]} is not full rank. When using '
                                     f"solver='svd' the number of samples in each class should be more than the number of "
                                     f'features, but class {classes[k]} has {m} samples and {p} features. Try '
                                     "solver='eigen' and setting shrinkage for regularization.")
                raise ValueError(f'The covariance matrix of class {classes[k]} is not full rank. Increase the value of '
                                 f"`{'shrinkage' if self.solver == 'eigen' else 'reg_param'}` to reduce the collinearity.")
            self.scalings_.append(S2)
            self.rotations_.append(rot)
            if cov is not None:
                cov.append([[sum(S2[c] * rot[i][c] * rot[j][c] for c in range(r)) for j in range(p)] for i in range(p)])
        if cov is not None:
            self.covariance_ = cov
        return self

    def _decision(self, X):
        if not hasattr(self, 'means_'):
            raise RuntimeError('QuadraticDiscriminantAnalysis is not fitted yet; call fit() first.')
        M = Matrix(X); n, p = M.n, M.p
        if p != self.n_features_in_:
            raise ValueError(f'X has {p} features, the model was fitted with {self.n_features_in_}.')
        flat = M.flat(); K = len(self.classes_)
        cols = []
        for k in range(K):
            S2 = self.scalings_[k]; R = self.rotations_[k]; r = len(S2)
            W = _array.array('d', [R[j][c] / math.sqrt(S2[c]) if S2[c] > 0 else 0.0 for j in range(p) for c in range(r)])
            Xm = D.center(flat, n, p, self.means_[k])
            Z = D.gemm(Xm, n, p, W, r)
            norm2 = D.d(D._K.colsumsq(D.T(Z, n, r), r, n))          # per-row sums of squares
            logdet = sum(math.log(s) for s in S2 if s > 0)
            lp = math.log(self.priors_[k]) if self.priors_[k] > 0 else -math.inf
            cols.append([-0.5 * (v + logdet) + lp for v in norm2])
        return [[cols[k][i] for k in range(K)] for i in range(n)]

    def decision_function(self, X):
        d = self._decision(X)
        if len(self.classes_) == 2:
            return [r[1] - r[0] for r in d]
        return d

    def predict(self, X):
        return [self.classes_[max(range(len(r)), key=r.__getitem__)] for r in self._decision(X)]

    def predict_proba(self, X):
        out = []
        for r in self._decision(X):
            mx = max(r); e = [math.exp(v - mx) for v in r]; s = sum(e); out.append([v / s for v in e])
        return out

    def predict_log_proba(self, X):
        out = []
        for r in self._decision(X):
            lse = D.logsumexp(r); out.append([v - lse for v in r])
        return out

    def score(self, X, y, sample_weight=None):
        return accuracy(self.predict(X), y, sample_weight)


__all__ = ['LinearDiscriminantAnalysis', 'QuadraticDiscriminantAnalysis', 'LinearClassifierMixin']
