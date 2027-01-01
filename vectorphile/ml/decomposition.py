"""Matrix decompositions with scikit-learn's semantics on vectorphile's native dense kernels.

PCA (full SVD / covariance eigh / randomized, n_components as int, variance fraction or 'mle', whitening, svd_flip signs),
IncrementalPCA, TruncatedSVD (exact or randomized, dense or CSR input), NMF (coordinate descent = HALS and
multiplicative updates, nndsvd / nndsvda / nndsvdar / random init, L1 / L2 penalties), FactorAnalysis (SVD-based EM),
FastICA (parallel / deflation, logcosh / exp / cube) and KernelPCA (linear, rbf, poly, sigmoid, cosine, laplacian kernels,
inverse transform by kernel ridge). Outputs are vectorphile Matrix objects; fitted arrays are lists.
"""
import array as _array
import math
import random as _random

from vectorphile._core import _vp_kern as _K
from vectorphile.ml import _dense as D
from vectorphile.ml._base import BaseEstimator
from vectorphile.ml._sparse import CSR, issparse
from vectorphile.ml.tree import Matrix


def _mat(buf, n, p):
    m = Matrix.__new__(Matrix)
    m.buf, m.n, m.p = D.d(buf), n, p
    return m


def _dense_input(X):
    M = Matrix(X)
    f = M.flat()
    return (f if isinstance(f, _array.array) else D.d(bytes(f.cast('B')))), M.n, M.p


def _rows(buf, n, p):
    return [list(buf[i * p:(i + 1) * p]) for i in range(n)]


def _flat(rows):
    a = _array.array('d')
    for r in rows:
        a.extend(r)
    return a


def _vflip(U, Vt, n, k, p):
    """svd_flip(u_based_decision=False): the largest-magnitude entry of each row of Vt becomes positive"""
    for t in range(k):
        row = Vt[t * p:(t + 1) * p]
        j = max(range(p), key=lambda q: abs(row[q])) if p else 0
        if p and row[j] < 0:
            for q in range(p):
                Vt[t * p + q] = -Vt[t * p + q]
            if U is not None:
                for i in range(n):
                    U[i * k + t] = -U[i * k + t]


def _uflip(U, Vt, n, k, p):
    """svd_flip(u_based_decision=True): the largest-magnitude entry of each column of U becomes positive"""
    for t in range(k):
        col = U[t::k]
        i = max(range(n), key=lambda q: abs(col[q])) if n else 0
        if n and col[i] < 0:
            for q in range(n):
                U[q * k + t] = -U[q * k + t]
            if Vt is not None:
                for q in range(p):
                    Vt[t * p + q] = -Vt[t * p + q]


def _orthonormal(Y, n, k):
    """Q with the span of the columns of Y (n x k), by Cholesky QR applied twice"""
    for _ in range(2):
        G = D.d(_K.gram(Y, n, k))
        tr = sum(G[i * k + i] for i in range(k)) or 1.0
        for i in range(k):
            G[i * k + i] += 1e-14 * tr
        L = D.cholesky(G, k)
        Yt = D.T(Y, n, k)
        Y = D.T(D.d(_K.trsolve(L, k, Yt, n, 0)), k, n)
    return Y


def _xdot(X, n, p, W, k, sparse):
    """X (n x p) @ W (p x k)"""
    return X.dot(W, k) if sparse else D.gemm(X, n, p, W, k)


def _xtdot(X, n, p, R, k, sparse):
    """X^T (p x n) @ R (n x k)"""
    return X.tdot(R, k) if sparse else D.gemm(X, p, n, R, k, ta=True)


def randomized_svd(M, n_components, *, n_oversamples=10, n_iter='auto', power_iteration_normalizer='auto', transpose='auto',
                   flip_sign=True, random_state=None, svd_lapack_driver='gesdd'):
    """(U, S, Vt) as lists, by Halko et al.'s randomized range finder; M dense or CSR"""
    sparse = isinstance(M, CSR) or issparse(M)
    if sparse:
        X = M if isinstance(M, CSR) else CSR.from_scipy(M); n, p = X.shape
    else:
        X, n, p = _dense_input(M)
    U, S, Vt, k = _rsvd(X, n, p, n_components, n_oversamples, n_iter, random_state, sparse)
    if flip_sign:
        _vflip(U, Vt, n, k, p)
    return _rows(U, n, k), list(S), _rows(Vt, k, p)


def _rsvd(X, n, p, k, n_oversamples=10, n_iter='auto', random_state=None, sparse=False):
    rng = random_state if isinstance(random_state, _random.Random) else _random.Random(random_state)
    l = min(k + n_oversamples, n, p)
    if n_iter == 'auto':
        n_iter = 7 if k < 0.1 * min(n, p) else 4
    Om = _array.array('d', (rng.gauss(0, 1) for _ in range(p * l)))
    Q = _orthonormal(_xdot(X, n, p, Om, l, sparse), n, l)
    for _ in range(n_iter):
        Z = _orthonormal(_xtdot(X, n, p, Q, l, sparse), p, l)
        Q = _orthonormal(_xdot(X, n, p, Z, l, sparse), n, l)
    Bt = _xtdot(X, n, p, Q, l, sparse)                 # p x l = (Q^T X)^T
    B = D.T(Bt, p, l)                                   # l x p
    Ub, S, Vt = D.svd(B, l, p)
    r = min(l, p)
    U = D.gemm(Q, n, l, Ub, r)
    return _take_cols(U, n, r, k), S[:k], Vt[:k * p], k


def _take_cols(A, n, m, k):
    if k == m:
        return A
    out = _array.array('d')
    for i in range(n):
        out.extend(A[i * m:i * m + k])
    return out


def _assess_dimension(spectrum, rank, n_samples):
    """Minka's log-likelihood of a PCA model of the given rank (scikit-learn's _assess_dimension)"""
    n_features = len(spectrum)
    if rank >= n_features:
        return -math.inf
    pu = -rank * math.log(2.0)
    for i in range(1, rank + 1):
        pu += math.lgamma((n_features - i + 1) / 2.0) - math.log(math.pi) * (n_features - i + 1) / 2.0
    pl = sum(math.log(s) for s in spectrum[:rank])
    pl = -pl * n_samples / 2.0
    v = max(1e-15, sum(spectrum[rank:]) / (n_features - rank))
    pv = -math.log(v) * n_samples * (n_features - rank) / 2.0
    m = n_features * rank - rank * (rank + 1.0) / 2.0
    pp = math.log(2.0 * math.pi) * (m + rank) / 2.0
    pa = 0.0
    sc = list(spectrum)
    for i in range(rank, n_features):
        sc[i] = v
    for i in range(rank):
        for j in range(i + 1, n_features):
            pa += math.log((spectrum[i] - spectrum[j]) * (1.0 / sc[j] - 1.0 / sc[i])) + math.log(n_samples)
    return pu + pl + pv + pp - pa / 2.0 - rank * math.log(n_samples) / 2.0


class _Projector(BaseEstimator):
    def fit_transform(self, X, y=None):
        return self.fit(X).transform(X)

    def get_feature_names_out(self, input_features=None):
        pre = type(self).__name__.lower()
        return [f'{pre}{i}' for i in range(len(self.components_))]


class PCA(_Projector):
    def __init__(self, n_components=None, *, copy=True, whiten=False, svd_solver='auto', tol=0.0, iterated_power='auto',
                 n_oversamples=10, power_iteration_normalizer='auto', random_state=None):
        self.n_components = n_components
        self.copy = copy
        self.whiten = whiten
        self.svd_solver = svd_solver
        self.tol = tol
        self.iterated_power = iterated_power
        self.n_oversamples = n_oversamples
        self.power_iteration_normalizer = power_iteration_normalizer
        self.random_state = random_state

    def fit(self, X, y=None):
        self._fit(X)
        return self

    def fit_transform(self, X, y=None):
        U, S, n, k = self._fit(X)
        if U is not None:              # X_new = U * S (or U * sqrt(n - 1) when whitening), as scikit-learn returns it
            if self.whiten:
                out = _array.array('d', (v * math.sqrt(n - 1) for v in U))
            else:
                out = D.d(_K.rowscale(D.T(U, n, k), k, n, _array.array('d', S[:k])))
                out = D.T(out, k, n)
            return _mat(out, n, k)
        return self.transform(X)

    def _fit(self, X):
        if issparse(X):
            raise TypeError('PCA only support sparse inputs with the "arpack" solver, while "auto" was passed. See TruncatedSVD '
                            'for a possible alternative.')
        A, n, p = _dense_input(X)
        if n < 1:
            raise ValueError('Found array with 0 sample(s) while a minimum of 1 is required by PCA.')
        self.n_features_in_ = p
        names = getattr(X, 'columns', None)
        if names is not None and all(isinstance(c, str) for c in list(names)):
            self.feature_names_in_ = list(names)
        nc = self.n_components
        r = min(n, p)
        if nc is None:
            nc = r if self.svd_solver != 'arpack' else r - 1
        if isinstance(nc, int) and not isinstance(nc, bool) and not 0 <= nc <= r:
            raise ValueError(f"n_components={nc} must be between 0 and min(n_samples, n_features)={r} with svd_solver='full'")
        mu = D.col_means(A, n, p)
        Xc = D.center(A, n, p, mu)
        self.mean_ = list(mu)
        self.n_samples_ = n
        solver = self.svd_solver
        if solver == 'auto':
            if p <= 1000 and n >= 10 * p:
                solver = 'covariance_eigh'
            elif max(n, p) <= 500 or nc == 'mle' or (isinstance(nc, float) and 0 < nc < 1):
                solver = 'full'
            elif 1 <= nc < 0.8 * r:
                solver = 'randomized'
            else:
                solver = 'full'
        U = None
        if solver == 'covariance_eigh':
            C = D.d(_K.gram(Xc, n, p))
            w, Z = D.eigh(C, p)
            order = list(range(p - 1, -1, -1))
            ev_all = [max(w[i], 0.0) / (n - 1) if n > 1 else 0.0 for i in order]
            Vt = _array.array('d')
            for i in order:
                Vt.extend(Z[i * p:(i + 1) * p])
            S_all = [math.sqrt(e * (n - 1)) for e in ev_all]
            _vflip(None, Vt, n, p, p)
            total = sum(ev_all)
            ev_all, S_all, kmax = ev_all[:r], S_all[:r], r
        elif solver in ('full', 'arpack'):
            U, S, Vt = D.svd(Xc, n, p)
            S_all = list(S)
            ev_all = [s * s / (n - 1) if n > 1 else 0.0 for s in S_all]
            _vflip(U, Vt, n, r, p)
            total = sum(ev_all)
            kmax = r
        elif solver == 'randomized':
            if not isinstance(nc, int):
                raise ValueError("n_components must be an int with svd_solver='randomized'")
            U, S, Vt, _ = _rsvd(Xc, n, p, nc, self.n_oversamples, self.iterated_power, self.random_state)
            _vflip(U, Vt, n, nc, p)
            S_all = list(S); ev_all = [s * s / (n - 1) for s in S_all]
            total = sum(D.d(_K.colsumsq(Xc, n, p))) / (n - 1)
            kmax = nc
        else:
            raise ValueError(f'Unrecognized svd_solver={self.svd_solver!r}')
        ratio_all = [e / total if total > 0 else 0.0 for e in ev_all]
        if nc == 'mle':
            spec = ev_all
            ll = [_assess_dimension(spec, rk, n) for rk in range(1, len(spec))]
            k = (max(range(len(ll)), key=lambda i: ll[i]) + 1) if ll else 1
        elif isinstance(nc, float) and 0 < nc < 1.0:
            cum, k = 0.0, len(ratio_all)
            for i, v in enumerate(ratio_all):
                cum += v
                if cum > nc:
                    k = i + 1; break
            k = min(k, len(ratio_all))
        else:
            k = int(nc)
        k = min(k, kmax)
        self.n_components_ = k
        self.components_ = _rows(Vt, k, p)
        self._comp = _array.array('d', Vt[:k * p])
        self.explained_variance_ = ev_all[:k]
        self.explained_variance_ratio_ = ratio_all[:k]
        self.singular_values_ = S_all[:k]
        if k < r:
            rest = ev_all[k:] if solver != 'randomized' else []
            if solver == 'randomized':
                self.noise_variance_ = (total - sum(self.explained_variance_)) / max(r - k, 1)
            else:
                self.noise_variance_ = sum(rest) / len(rest) if rest else 0.0
        else:
            self.noise_variance_ = 0.0
        self._solver = solver
        if U is not None:
            ku = len(S_all) if solver != 'randomized' else nc
            U = _take_cols(U, n, ku, k)
        return U, S_all, n, k

    def transform(self, X):
        A, n, p = _dense_input(X)
        if p != self.n_features_in_:
            raise ValueError(f'X has {p} features, but PCA is expecting {self.n_features_in_} features as input.')
        k = self.n_components_
        Xc = D.center(A, n, p, self.mean_)
        Z = D.gemm(Xc, n, p, self._comp, k, tb=True)
        if self.whiten:
            s = _array.array('d', (1.0 / math.sqrt(e) if e > 0 else 0.0 for e in self.explained_variance_))
            Z = D.T(D.d(_K.rowscale(D.T(Z, n, k), k, n, s)), k, n)
        return _mat(Z, n, k)

    def inverse_transform(self, X):
        Z, n, k = _dense_input(X)
        p = self.n_features_in_
        if self.whiten:
            s = _array.array('d', (math.sqrt(e) for e in self.explained_variance_))
            Z = D.T(D.d(_K.rowscale(D.T(Z, n, k), k, n, s)), k, n)
        R = D.gemm(Z, n, k, self._comp, p)
        return _mat(D.d(_K.ewise(R, _array.array('d', self.mean_) * n, n * p, 0, 1.0)) if n else R, n, p)

    def get_covariance(self):
        k, p = self.n_components_, self.n_features_in_
        ev = list(self.explained_variance_)
        if self.whiten:
            comp = [[c * math.sqrt(e) for c in row] for row, e in zip(self.components_, ev)]
            diff = [1.0 - self.noise_variance_ / e if e > 0 else 0.0 for e in ev]
            diff = [max(d * e, 0.0) for d, e in zip(diff, ev)]
            comp = self.components_
        else:
            comp = self.components_
            diff = [max(e - self.noise_variance_, 0.0) for e in ev]
        cov = [[sum(comp[t][i] * diff[t] * comp[t][j] for t in range(k)) for j in range(p)] for i in range(p)]
        for i in range(p):
            cov[i][i] += self.noise_variance_
        return cov

    def get_precision(self):
        cov = self.get_covariance(); p = len(cov)
        I = _array.array('d', [1.0 if i == j else 0.0 for i in range(p) for j in range(p)])
        return _rows(D.solve_spd(_flat(cov), p, I, p), p, p)

    def score_samples(self, X):
        A, n, p = _dense_input(X)
        Xc = D.center(A, n, p, self.mean_)
        prec = _flat(self.get_precision())
        Y = D.gemm(Xc, n, p, prec, p)
        _, logdet = _logdet(prec, p)
        return [-0.5 * sum(Xc[i * p + j] * Y[i * p + j] for j in range(p)) - 0.5 * (p * math.log(2 * math.pi) - logdet)
                for i in range(n)]

    def score(self, X, y=None):
        s = self.score_samples(X)
        return sum(s) / len(s)


def _logdet(A, p):
    L = D.cholesky(A, p)
    return 1, 2.0 * sum(math.log(L[i * p + i]) for i in range(p))


class IncrementalPCA(PCA):
    def __init__(self, n_components=None, *, whiten=False, copy=True, batch_size=None):
        self.n_components = n_components
        self.whiten = whiten
        self.copy = copy
        self.batch_size = batch_size

    def fit(self, X, y=None):
        A, n, p = _dense_input(X)
        bs = self.batch_size or 5 * p
        for a in ('n_samples_seen_', 'components_', 'singular_values_'):
            self.__dict__.pop(a, None)
        M = _mat(A, n, p)
        for s in range(0, n, bs):
            e = min(n, s + bs)
            if self.n_components is not None and e - s < self.n_components and s > 0:
                continue
            self.partial_fit(M.take(list(range(s, e))))
        return self

    def fit_transform(self, X, y=None):
        return self.fit(X).transform(X)

    def partial_fit(self, X, y=None, check_input=True):
        A, n, p = _dense_input(X)
        k = self.n_components if self.n_components is not None else (p if not hasattr(self, 'components_') else self.n_components_)
        seen = getattr(self, 'n_samples_seen_', 0)
        mu_b = D.col_means(A, n, p)
        var_b = [v / n for v in D.d(_K.colsumsq(D.center(A, n, p, mu_b), n, p))]
        if seen == 0:
            mean, var, tot = list(mu_b), var_b, n
            Xc = D.center(A, n, p, mu_b)
            stack, rows = Xc, n
        else:
            tot = seen + n
            mean = [(seen * a + n * b) / tot for a, b in zip(self.mean_, mu_b)]
            var = [(seen * va + n * vb + seen * n / tot * (a - b) ** 2) / tot for va, vb, a, b in zip(self.var_, var_b, self.mean_, mu_b)]
            Xc = D.center(A, n, p, mu_b)
            corr = [math.sqrt(seen * n / tot) * (a - b) for a, b in zip(self.mean_, mu_b)]
            top = _array.array('d')
            for t in range(len(self.singular_values_)):
                top.extend(v * self.singular_values_[t] for v in self.components_[t])
            stack = top + Xc + _array.array('d', corr)
            rows = len(self.singular_values_) + n + 1
        U, S, Vt = D.svd(stack, rows, p)
        r = min(rows, p)
        _vflip(U, Vt, rows, r, p)
        k = min(k, r)
        self.n_samples_seen_ = tot
        self.mean_, self.var_ = mean, var
        self.components_ = _rows(Vt, k, p)
        self._comp = _array.array('d', Vt[:k * p])
        self.singular_values_ = list(S[:k])
        ev = [s * s / (tot - 1) for s in S]
        self.explained_variance_ = ev[:k]
        totv = sum(var) * tot / (tot - 1)
        self.explained_variance_ratio_ = [s * s / (totv * (tot - 1)) if totv else 0.0 for s in S[:k]]
        self.noise_variance_ = sum(ev[k:]) / len(ev[k:]) if k < min(tot, p) and ev[k:] else 0.0
        self.n_components_ = k
        self.n_features_in_ = p
        return self


class TruncatedSVD(_Projector):
    def __init__(self, n_components=2, *, algorithm='randomized', n_iter=5, n_oversamples=10, power_iteration_normalizer='auto',
                 random_state=None, tol=0.0):
        self.n_components = n_components
        self.algorithm = algorithm
        self.n_iter = n_iter
        self.n_oversamples = n_oversamples
        self.power_iteration_normalizer = power_iteration_normalizer
        self.random_state = random_state
        self.tol = tol

    def _input(self, X):
        if isinstance(X, CSR) or issparse(X):
            S = X if isinstance(X, CSR) else CSR.from_scipy(X)
            return S, S.shape[0], S.shape[1], True
        A, n, p = _dense_input(X)
        return A, n, p, False

    def fit(self, X, y=None):
        self.fit_transform(X)
        return self

    def fit_transform(self, X, y=None):
        A, n, p, sparse = self._input(X)
        k = self.n_components
        if not 0 < k <= p:
            raise ValueError(f'n_components must be in [1, n_features]; got {k}')
        if self.algorithm == 'arpack' or (not sparse and p <= 2000 and n * p <= 4_000_000 and self.algorithm != 'randomized'):
            G = D.d(_K.gram(A, n, p)) if not sparse else D.d(A.tdot(A.toarray().flat(), p))
            w, Z = D.eigh(G, p)
            order = list(range(p - 1, p - 1 - k, -1))
            Vt = _array.array('d')
            for i in order:
                Vt.extend(Z[i * p:(i + 1) * p])
            S = [math.sqrt(max(w[i], 0.0)) for i in order]
        else:
            _, S, Vt, _ = _rsvd(A, n, p, k, self.n_oversamples, self.n_iter, self.random_state, sparse)
            S = list(S)
        _vflip(None, Vt, n, k, p)
        self.components_ = _rows(Vt, k, p)
        self._comp = _array.array('d', Vt)
        self.singular_values_ = S
        Z = _xdot(A, n, p, D.T(self._comp, k, p), k, sparse)
        ev = []
        for t in range(k):
            col = Z[t::k]; m = sum(col) / n
            ev.append(sum((v - m) ** 2 for v in col) / n)
        if sparse:
            s1, s2 = [0.0] * p, [0.0] * p
            for j, v in zip(A.indices, A.data):
                s1[j] += v; s2[j] += v * v
            full = sum(b / n - (a / n) ** 2 for a, b in zip(s1, s2))
        else:
            mu = D.col_means(A, n, p)
            full = sum(D.d(_K.colsumsq(D.center(A, n, p, mu), n, p))) / n
        self.explained_variance_ = ev
        self.explained_variance_ratio_ = [e / full if full else 0.0 for e in ev]
        self.n_features_in_ = p
        return _mat(Z, n, k)

    def transform(self, X):
        A, n, p, sparse = self._input(X)
        k = len(self.components_)
        return _mat(_xdot(A, n, p, D.T(self._comp, k, p), k, sparse), n, k)

    def inverse_transform(self, X):
        Z, n, k = _dense_input(X)
        return _mat(D.gemm(Z, n, k, self._comp, self.n_features_in_), n, self.n_features_in_)


# ---------------------------------------------------------------- NMF
def _nndsvd(A, n, p, k, variant, rng, eps=1e-6):
    U, S, Vt = D.svd(A, n, p)
    r = min(n, p)
    _vflip(U, Vt, n, r, p)
    W = _array.array('d', bytes(8 * n * k)); H = _array.array('d', bytes(8 * k * p))
    for i in range(n):
        W[i * k] = math.sqrt(S[0]) * abs(U[i * r])
    for j in range(p):
        H[j] = math.sqrt(S[0]) * abs(Vt[j])
    for t in range(1, k):
        x = [U[i * r + t] for i in range(n)]; y = Vt[t * p:(t + 1) * p]
        xp = [max(v, 0) for v in x]; xn = [max(-v, 0) for v in x]
        yp = [max(v, 0) for v in y]; yn = [max(-v, 0) for v in y]
        xpn, ypn = math.sqrt(sum(v * v for v in xp)), math.sqrt(sum(v * v for v in yp))
        xnn, ynn = math.sqrt(sum(v * v for v in xn)), math.sqrt(sum(v * v for v in yn))
        mp, mn = xpn * ypn, xnn * ynn
        if mp > mn:
            u, v, sig = [a / xpn for a in xp], [a / ypn for a in yp], mp
        else:
            u, v, sig = [a / xnn for a in xn], [a / ynn for a in yn], mn
        lbd = math.sqrt(S[t] * sig)
        for i in range(n):
            W[i * k + t] = lbd * u[i]
        for j in range(p):
            H[t * p + j] = lbd * v[j]
    for b in (W, H):
        for i in range(len(b)):
            if b[i] < eps:
                b[i] = 0.0
    if variant in ('nndsvda', 'nndsvdar'):
        avg = sum(A) / (n * p)
        for b in (W, H):
            for i in range(len(b)):
                if b[i] == 0:
                    b[i] = avg if variant == 'nndsvda' else abs(avg * rng.gauss(0, 1) / 100)
    return W, H


def _hals(X, W, H, n, p, k, l1W, l2W, l1H, l2H, shuffle, rng, update_H=True):
    """one pass of scikit-learn's coordinate descent: W then H, component by component"""
    def upd(Wm, rows, HHt, XHt, l1, l2):
        order = list(range(k))
        if shuffle:
            rng.shuffle(order)
        viol = 0.0
        for t in order:
            hess = HHt[t * k + t] + l2
            for i in range(rows):
                g = -XHt[i * k + t] + l1
                for r_ in range(k):
                    g += Wm[i * k + r_] * HHt[r_ * k + t]
                g += l2 * Wm[i * k + t]
                pg = min(0.0, g) if Wm[i * k + t] == 0 else g
                viol += abs(pg)
                if hess != 0:
                    Wm[i * k + t] = max(Wm[i * k + t] - g / hess, 0.0)
        return viol
    Ht = D.T(H, k, p)
    HHt = D.d(_K.gram(Ht, p, k))
    XHt = D.gemm(X, n, p, Ht, k)
    v = upd(W, n, HHt, XHt, l1W, l2W)
    if update_H:
        WtW = D.d(_K.gram(W, n, k))
        XtW = D.gemm(X, p, n, W, k, ta=True)
        Ht = D.T(H, k, p)
        v += upd(Ht, p, WtW, XtW, l1H, l2H)
        H[:] = D.T(Ht, p, k)
    return v


class NMF(_Projector):
    def __init__(self, n_components='auto', *, init=None, solver='cd', beta_loss='frobenius', tol=1e-4, max_iter=200,
                 random_state=None, alpha_W=0.0, alpha_H='same', l1_ratio=0.0, verbose=0, shuffle=False):
        self.n_components = n_components
        self.init = init
        self.solver = solver
        self.beta_loss = beta_loss
        self.tol = tol
        self.max_iter = max_iter
        self.random_state = random_state
        self.alpha_W = alpha_W
        self.alpha_H = alpha_H
        self.l1_ratio = l1_ratio
        self.verbose = verbose
        self.shuffle = shuffle

    def _penalties(self, n, p):
        aH = self.alpha_W if self.alpha_H == 'same' else self.alpha_H
        return (self.alpha_W * self.l1_ratio * p, self.alpha_W * (1 - self.l1_ratio) * p,
                aH * self.l1_ratio * n, aH * (1 - self.l1_ratio) * n)

    def fit_transform(self, X, y=None, W=None, H=None):
        A, n, p = _dense_input(X)
        if any(v < 0 for v in A):
            raise ValueError('Negative values in data passed to NMF (input X)')
        k = p if self.n_components in (None, 'auto') and H is None else (len(H) if self.n_components == 'auto' else self.n_components)
        rng = self.random_state if isinstance(self.random_state, _random.Random) else _random.Random(self.random_state)
        init = self.init or ('nndsvda' if k <= min(n, p) else 'random')
        if init == 'custom' or (W is not None and H is not None):
            Wb, Hb = _flat(W), _flat(H)
        elif init == 'random':
            avg = math.sqrt(sum(A) / (n * p) / k)
            Hb = _array.array('d', (avg * abs(rng.gauss(0, 1)) for _ in range(k * p)))
            Wb = _array.array('d', (avg * abs(rng.gauss(0, 1)) for _ in range(n * k)))
        else:
            Wb, Hb = _nndsvd(A, n, p, k, init, rng)
        l1W, l2W, l1H, l2H = self._penalties(n, p)
        it = 0
        if self.solver == 'cd':
            v0 = None
            for it in range(1, self.max_iter + 1):
                v = _hals(A, Wb, Hb, n, p, k, l1W, l2W, l1H, l2H, self.shuffle, rng)
                if v0 is None:
                    v0 = v
                if v0 == 0 or v / v0 <= self.tol:
                    break
        else:
            eps = 2.220446049250313e-16
            err0 = None; prev = None
            for it in range(1, self.max_iter + 1):
                XHt = D.gemm(A, n, p, Hb, k, tb=True)
                HHt = D.gemm(Hb, k, p, Hb, k, tb=True)
                WHHt = D.gemm(Wb, n, k, HHt, k)
                for i in range(n * k):
                    Wb[i] *= XHt[i] / (WHHt[i] + l1W + l2W * Wb[i] + eps)
                WtX = D.gemm(Wb, k, n, A, p, ta=True)
                WtW = D.gemm(Wb, k, n, Wb, k, ta=True)
                WtWH = D.gemm(WtW, k, k, Hb, p)
                for i in range(k * p):
                    Hb[i] *= WtX[i] / (WtWH[i] + l1H + l2H * Hb[i] + eps)
                if it % 10 == 0:
                    err = self._err(A, Wb, Hb, n, p, k)
                    if err0 is not None and (prev - err) / err0 < self.tol:
                        break
                    if err0 is None:
                        err0 = err
                    prev = err
        self.n_iter_ = it
        self.n_components_ = k
        self._H = Hb
        self.components_ = _rows(Hb, k, p)
        self.reconstruction_err_ = self._err(A, Wb, Hb, n, p, k)
        self.n_features_in_ = p
        return _mat(Wb, n, k)

    @staticmethod
    def _err(A, W, H, n, p, k):
        R = D.gemm(W, n, k, H, p)
        return math.sqrt(sum((a - b) ** 2 for a, b in zip(A, R)))

    def fit(self, X, y=None, **params):
        self.fit_transform(X, **params)
        return self

    def transform(self, X):
        A, n, p = _dense_input(X)
        k = self.n_components_
        avg = math.sqrt(sum(A) / (n * p) / k) if n * p else 0.0
        W = _array.array('d', [avg] * (n * k))
        l1W, l2W, _, _ = self._penalties(n, p)
        rng = _random.Random(0)
        v0 = None
        for _ in range(self.max_iter):
            v = _hals(A, W, self._H, n, p, k, l1W, l2W, 0, 0, False, rng, update_H=False)
            v0 = v if v0 is None else v0
            if v0 == 0 or v / v0 <= self.tol:
                break
        return _mat(W, n, k)

    def inverse_transform(self, X):
        Z, n, k = _dense_input(X)
        return _mat(D.gemm(Z, n, k, self._H, self.n_features_in_), n, self.n_features_in_)


# ---------------------------------------------------------------- factor analysis
class FactorAnalysis(_Projector):
    def __init__(self, n_components=None, *, tol=1e-2, copy=True, max_iter=1000, noise_variance_init=None,
                 svd_method='randomized', iterated_power=3, rotation=None, random_state=0):
        self.n_components = n_components
        self.tol = tol
        self.copy = copy
        self.max_iter = max_iter
        self.noise_variance_init = noise_variance_init
        self.svd_method = svd_method
        self.iterated_power = iterated_power
        self.rotation = rotation
        self.random_state = random_state

    def fit(self, X, y=None):
        A, n, p = _dense_input(X)
        k = self.n_components or p
        mu = D.col_means(A, n, p)
        Xc = D.center(A, n, p, mu)
        self.mean_ = list(mu)
        var = [v / n for v in D.d(_K.colsumsq(Xc, n, p))]
        psi = list(self.noise_variance_init) if self.noise_variance_init is not None else [1.0] * p
        nsqrt = math.sqrt(n)
        llconst = p * math.log(2 * math.pi) + k
        old_ll = -math.inf
        SMALL = 1e-12
        W = None
        for it in range(self.max_iter):
            sqrt_psi = [math.sqrt(s) + SMALL for s in psi]
            Y = _array.array('d', (Xc[i * p + j] / (sqrt_psi[j] * nsqrt) for i in range(n) for j in range(p)))
            U, S, Vt = D.svd(Y, n, p)
            r = min(n, p)
            s2 = [s * s for s in S]
            unexp = sum(s2[k:])
            Sk = s2[:k]
            W = [[math.sqrt(max(Sk[t] - 1.0, 0.0)) * Vt[t * p + j] * sqrt_psi[j] for j in range(p)] for t in range(min(k, r))]
            ll = sum(math.log(s) for s in Sk) + unexp + sum(math.log(s) for s in psi)
            ll = -n / 2.0 * (llconst + ll)
            if ll - old_ll < self.tol:
                break
            old_ll = ll
            psi = [max(var[j] - sum(W[t][j] ** 2 for t in range(len(W))), SMALL) for j in range(p)]
        self.n_iter_ = it + 1
        self.components_ = W
        self.noise_variance_ = psi
        self.loglike_ = [old_ll]
        if self.rotation in ('varimax', 'quartimax'):
            self.components_ = _rotate(W, self.rotation)
        self.n_features_in_ = p
        return self

    def transform(self, X):
        A, n, p = _dense_input(X)
        Xc = D.center(A, n, p, self.mean_)
        W = self.components_; k = len(W)
        Wpsi = [[W[t][j] / self.noise_variance_[j] for j in range(p)] for t in range(k)]
        cov_z = [[(1.0 if a == b else 0.0) + sum(W[a][j] * Wpsi[b][j] for j in range(p)) for b in range(k)] for a in range(k)]
        inv = _rows(D.solve_spd(_flat(cov_z), k, _array.array('d', [1.0 if i == j else 0.0 for i in range(k) for j in range(k)]), k), k, k)
        tmp = D.gemm(Xc, n, p, _flat(Wpsi), k, tb=True)
        return _mat(D.gemm(tmp, n, k, _flat(inv), k), n, k)

    def get_covariance(self):
        W = self.components_; p = len(self.noise_variance_)
        cov = [[sum(W[t][i] * W[t][j] for t in range(len(W))) for j in range(p)] for i in range(p)]
        for i in range(p):
            cov[i][i] += self.noise_variance_[i]
        return cov

    def get_precision(self):
        """The inverse of get_covariance, through a matrix as small as the number of factors"""
        import vectorphile.numpy as np
        W = np.array(self.components_); noise = np.array(self.noise_variance_); S = W / noise
        return np.diag(1.0 / noise) - S.T @ np.linalg.inv(np.eye(W.shape[0]) + S @ W.T) @ S

    def score_samples(self, X):
        """The log-likelihood of every row"""
        import vectorphile.numpy as np
        from vectorphile.ml._arr import table
        D = table(X) - np.array(self.mean_); P = self.get_precision()
        return -0.5 * (D * (D @ P)).sum(axis=1) - 0.5 * (D.shape[1] * math.log(2 * math.pi) - float(np.linalg.slogdet(P)[1]))

    def score(self, X, y=None):
        return float(self.score_samples(X).mean())


def _rotate(W, method, tol=1e-6, max_iter=100):
    k = len(W); p = len(W[0]) if k else 0
    comp = [[W[t][j] for t in range(k)] for j in range(p)]        # p x k
    R = [[1.0 if i == j else 0.0 for j in range(k)] for i in range(k)]
    gamma = 1.0 if method == 'varimax' else 0.0
    var = 0.0
    for _ in range(max_iter):
        L = [[sum(comp[j][a] * R[a][b] for a in range(k)) for b in range(k)] for j in range(p)]
        col2 = [sum(L[j][b] ** 2 for j in range(p)) for b in range(k)]
        T = [[L[j][b] ** 3 - (gamma / p) * L[j][b] * col2[b] for b in range(k)] for j in range(p)]
        G = _flat([[sum(comp[j][a] * T[j][b] for j in range(p)) for b in range(k)] for a in range(k)])
        U, S, Vt = D.svd(G, k, k)
        R = _rows(D.gemm(U, k, k, Vt, k), k, k)
        old, var = var, sum(S)
        if old != 0 and var < old * (1 + tol):
            break
    L = [[sum(comp[j][a] * R[a][b] for a in range(k)) for b in range(k)] for j in range(p)]
    return [[L[j][t] for j in range(p)] for t in range(k)]


# ---------------------------------------------------------------- FastICA
def _gfun(fun, u, alpha=1.0):
    if fun == 'logcosh':
        t = math.tanh(alpha * u)
        return t, alpha * (1 - t * t)
    if fun == 'exp':
        e = math.exp(-u * u / 2)
        return u * e, (1 - u * u) * e
    if fun == 'cube':
        return u ** 3, 3 * u * u
    raise ValueError(f"Unknown function {fun!r}; should be one of 'logcosh', 'exp' or 'cube'")


def _sym_decorrelation(W, k):
    G = D.gemm(W, k, k, W, k, tb=True)
    w, Z = D.eigh(G, k)
    inv = [1.0 / math.sqrt(max(v, 1e-300)) for v in w]
    M = D.gemm(Z, k, k, W, k)                          # u^T W (rows of Z are the eigenvectors)
    M = D.d(_K.rowscale(M, k, k, _array.array('d', inv)))
    return D.gemm(Z, k, k, M, k, ta=True)              # u diag(1/sqrt(s)) u^T W


class FastICA(_Projector):
    def __init__(self, n_components=None, *, algorithm='parallel', whiten='unit-variance', fun='logcosh', fun_args=None,
                 max_iter=200, tol=1e-4, w_init=None, whiten_solver='svd', random_state=None):
        self.n_components = n_components
        self.algorithm = algorithm
        self.whiten = whiten
        self.fun = fun
        self.fun_args = fun_args
        self.max_iter = max_iter
        self.tol = tol
        self.w_init = w_init
        self.whiten_solver = whiten_solver
        self.random_state = random_state

    def fit(self, X, y=None):
        self._fit(X)
        return self

    def fit_transform(self, X, y=None):
        return self._fit(X)

    def _fit(self, X):
        A, n, p = _dense_input(X)
        k = self.n_components or min(n, p)
        rng = self.random_state if isinstance(self.random_state, _random.Random) else _random.Random(self.random_state)
        alpha = (self.fun_args or {}).get('alpha', 1.0)
        if self.whiten:
            mu = D.col_means(A, n, p)
            Xc = D.center(A, n, p, mu)
            self.mean_ = list(mu)
            U, S, Vt = D.svd(Xc, n, p)
            r = min(n, p)
            _uflip(U, Vt, n, r, p)
            # K = (V / S)^T[:k] * sqrt(n): whitening rows
            Kw = _array.array('d')
            for t in range(k):
                Kw.extend(Vt[t * p + j] / S[t] * math.sqrt(n) for j in range(p))
            X1 = D.gemm(Xc, n, p, Kw, k, tb=True)       # n x k whitened
        else:
            X1 = A; Kw = None; self.mean_ = [0.0] * p; k = p
        if self.w_init is not None:
            W = _flat(self.w_init)
        else:
            W = _array.array('d', (rng.gauss(0, 1) for _ in range(k * k)))
        it = 0
        if self.algorithm == 'parallel':
            W = _sym_decorrelation(W, k)
            for it in range(1, self.max_iter + 1):
                WX = D.gemm(X1, n, k, W, k, tb=True)     # n x k projections (column t = w_t . x)
                gwx = _array.array('d', bytes(8 * n * k)); gp = [0.0] * k
                for i in range(n * k):
                    g, d = _gfun(self.fun, WX[i], alpha)
                    gwx[i] = g; gp[i % k] += d
                Wn = D.gemm(gwx, k, n, X1, k, ta=True)   # k x k: sum_i g(w_t x_i) x_i
                for t in range(k):
                    for j in range(k):
                        Wn[t * k + j] = Wn[t * k + j] / n - gp[t] / n * W[t * k + j]
                Wn = _sym_decorrelation(Wn, k)
                lim = max(abs(abs(sum(Wn[t * k + j] * W[t * k + j] for j in range(k))) - 1) for t in range(k))
                W = Wn
                if lim < self.tol:
                    break
        else:
            for t in range(k):
                w = [W[t * k + j] for j in range(k)]
                nw = math.sqrt(sum(v * v for v in w)); w = [v / nw for v in w]
                for it in range(1, self.max_iter + 1):
                    proj = [sum(X1[i * k + j] * w[j] for j in range(k)) for i in range(n)]
                    gd = [_gfun(self.fun, u, alpha) for u in proj]
                    w1 = [sum(X1[i * k + j] * gd[i][0] for i in range(n)) / n - sum(g[1] for g in gd) / n * w[j] for j in range(k)]
                    for s in range(t):                    # Gram-Schmidt against found components
                        ws = W[s * k:(s + 1) * k]; d_ = sum(a * b for a, b in zip(w1, ws))
                        w1 = [a - d_ * b for a, b in zip(w1, ws)]
                    nw = math.sqrt(sum(v * v for v in w1)); w1 = [v / nw for v in w1]
                    lim = abs(abs(sum(a * b for a, b in zip(w1, w))) - 1)
                    w = w1
                    if lim < self.tol:
                        break
                W[t * k:(t + 1) * k] = _array.array('d', w)
        self.n_iter_ = it
        self._W = W
        if Kw is not None:
            comp = D.gemm(W, k, k, Kw, p)                # unmixing = W K
            if self.whiten == 'unit-variance':
                S_ = D.gemm(Xc, n, p, comp, k, tb=True)
                sd = []
                for t in range(k):
                    col = S_[t::k]; m = sum(col) / n
                    sd.append(math.sqrt(sum((v - m) ** 2 for v in col) / n) or 1.0)
                for t in range(k):
                    for j in range(p):
                        comp[t * p + j] /= sd[t]
            self.whitening_ = _rows(Kw, k, p)
        else:
            comp = W
        self._comp = comp
        self.components_ = _rows(comp, k, p)
        self.mixing_ = _pinv(self.components_)
        self.n_features_in_ = p
        self.n_components_ = k
        return self.transform(X)

    def transform(self, X, copy=True):
        A, n, p = _dense_input(X)
        Xc = D.center(A, n, p, self.mean_)
        k = self.n_components_
        return _mat(D.gemm(Xc, n, p, self._comp, k, tb=True), n, k)

    def inverse_transform(self, X, copy=True):
        Z, n, k = _dense_input(X)
        p = self.n_features_in_
        R = D.gemm(Z, n, k, _flat(self.mixing_), p, tb=True)
        return _mat(_array.array('d', (R[i] + self.mean_[i % p] for i in range(n * p))), n, p)


def _pinv(rows):
    """pseudo-inverse of a k x p matrix given as rows -> p x k rows"""
    k = len(rows); p = len(rows[0])
    U, S, Vt = D.svd(_flat(rows), k, p)
    r = min(k, p)
    tol = max(k, p) * 2.220446049250313e-16 * (S[0] if r else 0)
    out = [[0.0] * k for _ in range(p)]
    for t in range(r):
        if S[t] > tol:
            for j in range(p):
                vj = Vt[t * p + j] / S[t]
                for i in range(k):
                    out[j][i] += vj * U[i * r + t]
    return out


# ---------------------------------------------------------------- kernel PCA
def _kernel(A, na, B, nb, p, kernel, gamma, degree, coef0):
    if callable(kernel):
        Ar, Br = _rows(A, na, p), _rows(B, nb, p)
        return _array.array('d', (kernel(a, b) for a in Ar for b in Br))
    if kernel == 'linear':
        return D.gemm(A, na, p, B, nb, tb=True)
    g = gamma if gamma is not None else 1.0 / p
    if kernel == 'rbf':
        s = math.sqrt(2 * g)
        As = _array.array('d', (v * s for v in A)); Bs = _array.array('d', (v * s for v in B))
        return D.d(_K.kernel(As, na, Bs, nb, p, 0, 0.0, 0.0, 0.0))
    if kernel == 'poly':
        return D.d(_K.kernel(A, na, B, nb, p, 5, g, coef0, float(degree)))
    if kernel == 'sigmoid':
        return D.d(_K.kernel(A, na, B, nb, p, 6, g, coef0, 0.0))
    if kernel == 'cosine':
        return D.d(_K.kernel(A, na, B, nb, p, 8, 0.0, 0.0, 0.0))
    if kernel == 'laplacian':
        return D.d(_K.kernel(A, na, B, nb, p, 7, g, 0.0, 0.0))
    raise ValueError(f'Unknown kernel {kernel!r}')


class KernelPCA(_Projector):
    def __init__(self, n_components=None, *, kernel='linear', gamma=None, degree=3, coef0=1, kernel_params=None, alpha=1.0,
                 fit_inverse_transform=False, eigen_solver='auto', tol=0, max_iter=None, iterated_power='auto',
                 remove_zero_eig=False, random_state=None, copy_X=True, n_jobs=None):
        self.n_components = n_components
        self.kernel = kernel
        self.gamma = gamma
        self.degree = degree
        self.coef0 = coef0
        self.kernel_params = kernel_params
        self.alpha = alpha
        self.fit_inverse_transform = fit_inverse_transform
        self.eigen_solver = eigen_solver
        self.tol = tol
        self.max_iter = max_iter
        self.iterated_power = iterated_power
        self.remove_zero_eig = remove_zero_eig
        self.random_state = random_state
        self.copy_X = copy_X
        self.n_jobs = n_jobs

    def _k(self, A, na, B, nb, p):
        return _kernel(A, na, B, nb, p, self.kernel, self.gamma, self.degree, self.coef0)

    def fit(self, X, y=None):
        A, n, p = _dense_input(X)
        self._X, self._n, self.n_features_in_ = _array.array('d', A), n, p
        Kx = self._k(A, n, A, n, p)
        self._kcol = [sum(Kx[i * n:(i + 1) * n]) / n for i in range(n)]
        self._kall = sum(self._kcol) / n
        Kc = _array.array('d', (Kx[i * n + j] - self._kcol[i] - self._kcol[j] + self._kall for i in range(n) for j in range(n)))
        w, Z = D.eigh(Kc, n)
        k = self.n_components or n
        order = list(range(n - 1, -1, -1))
        if self.remove_zero_eig or self.n_components is None:
            order = [i for i in order if w[i] > 0]
        order = order[:k]
        lam = [w[i] for i in order]
        U = _array.array('d', bytes(8 * n * len(order)))
        for t, i in enumerate(order):
            for q in range(n):
                U[q * len(order) + t] = Z[i * n + q]
        _uflip(U, None, n, len(order), 0)
        self.eigenvalues_ = lam
        self.eigenvectors_ = _rows(U, n, len(order))
        self._U, self._k_out = U, len(order)
        if self.fit_inverse_transform:
            Xt = self._project(Kc, n)
            Kt = _kernel(Xt, n, Xt, n, self._k_out, self.kernel, self.gamma, self.degree, self.coef0)
            for i in range(n):
                Kt[i * n + i] += self.alpha
            self._dual = D.solve_spd(Kt, n, A, p, jitter=1e-12)
            self._Xt_fit = Xt
        return self

    def _project(self, Kc, m):
        k, n = self._k_out, self._n
        scale = _array.array('d', (1.0 / math.sqrt(l) if l > 0 else 0.0 for l in self.eigenvalues_))
        Us = D.T(D.d(_K.rowscale(D.T(self._U, n, k), k, n, scale)), k, n)
        return D.gemm(Kc, m, n, Us, k)

    def transform(self, X):
        A, m, p = _dense_input(X)
        n = self._n
        Kx = self._k(A, m, self._X, n, p)
        rowm = [sum(Kx[i * n:(i + 1) * n]) / n for i in range(m)]
        Kc = _array.array('d', (Kx[i * n + j] - rowm[i] - self._kcol[j] + self._kall for i in range(m) for j in range(n)))
        return _mat(self._project(Kc, m), m, self._k_out)

    def fit_transform(self, X, y=None):
        self.fit(X)
        n, k = self._n, self._k_out
        sq = _array.array('d', (math.sqrt(max(l, 0.0)) for l in self.eigenvalues_))
        return _mat(D.T(D.d(_K.rowscale(D.T(self._U, n, k), k, n, sq)), k, n), n, k)

    def inverse_transform(self, X):
        if not self.fit_inverse_transform:
            raise ValueError('The fit_inverse_transform parameter was not set to True when instantiating and hence the inverse '
                             'transform is not available.')
        Z, m, k = _dense_input(X)
        Kz = _kernel(Z, m, self._Xt_fit, self._n, k, self.kernel, self.gamma, self.degree, self.coef0)
        return _mat(D.gemm(Kz, m, self._n, self._dual, self.n_features_in_), m, self.n_features_in_)

    def get_feature_names_out(self, input_features=None):
        return [f'kernelpca{i}' for i in range(self._k_out)]


__all__ = ['PCA', 'IncrementalPCA', 'TruncatedSVD', 'NMF', 'FactorAnalysis', 'FastICA', 'KernelPCA', 'randomized_svd']
