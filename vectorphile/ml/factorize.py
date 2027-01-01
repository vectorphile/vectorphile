"""Matrices as products of simpler ones: non-negative factorisation with every beta loss, dictionary learning and sparse
coding, sparse principal components, topics by latent Dirichlet allocation, and the Bernoulli restricted Boltzmann
machine. Parameters, attributes and random draws follow scikit-learn."""
import itertools
import math

from vectorphile.ml._arr import BaseEstimator, ClassNamePrefixFeaturesOutMixin, ConvergenceWarning, TransformerMixin, fitted, np, rng, same_width, table, warnings
from vectorphile.ml.linear_path import _lars, orthogonal_mp_gram

_EPS = 2.220446049250313e-16
_TINY = 1.1920928955078125e-07                                # what divisions are kept away from zero by


def _batches(n, size): return [slice(i, min(i + size, n)) for i in range(0, n, size)]


def svd_flip(u, v, u_based_decision=True):
    """Makes the signs of singular vectors definite: the largest entry of each column of u (or row of v) is positive"""
    by = u.T if u_based_decision else v
    s = np.sign(by[np.arange(by.shape[0]), np.abs(by).argmax(axis=1)])
    return (None if u is None else u * s), (None if v is None else v * s.reshape(-1, 1))


def rsvd(X, k, random_state=None, n_oversamples=10, n_iter='auto', flip_sign=True):
    """The k leading singular triplets from a random projection with power iterations"""
    M = X; turned = X.shape[0] < X.shape[1]
    if n_iter == 'auto': n_iter = 7 if k < 0.1 * min(X.shape) else 4
    if turned: M = X.T
    Q = rng(random_state).normal(size=(M.shape[1], k + n_oversamples))
    for _ in range(n_iter): Q = np.linalg.qr(M @ Q)[0]; Q = np.linalg.qr(M.T @ Q)[0]
    Q = np.linalg.qr(M @ Q)[0]; U, s, Vt = np.linalg.svd(Q.T @ M, full_matrices=False); U = Q @ U
    if flip_sign: U, Vt = svd_flip(U, Vt, not turned)
    return (Vt[:k].T, s[:k], U[:, :k].T) if turned else (U[:, :k], s[:k], Vt[:k])


class _Parts(ClassNamePrefixFeaturesOutMixin, TransformerMixin, BaseEstimator):
    """What has components_: one row per part found"""
    @property
    def _n_features_out(self): return self.components_.shape[0]

    def _seen(self, X, name='components_'):
        fitted(self, name); return same_width(self, table(X))


# ------------------------------------------------------------------ non-negative factorisation
def _loss(beta):
    names = {'frobenius': 2, 'kullback-leibler': 1, 'itakura-saito': 0}
    if isinstance(beta, str):
        if beta not in names: raise ValueError(f"The 'beta_loss' parameter must be a number or one of {sorted(names)}. Got {beta!r} instead.")
        return names[beta]
    return beta


def _nonneg(X, who):
    if float(X.min()) < 0: raise ValueError(f'Negative values in data passed to {who}.')
    return X


def _divergence(X, W, H, beta, root=False):
    """The beta divergence between X and WH"""
    WH = W @ H
    if beta == 2: r = float(((X - WH) ** 2).sum()) / 2
    else:
        on = X > _TINY; x = X[on]; y = np.maximum(WH[on], _TINY)
        if beta == 1: r = float((x * np.log(x / y)).sum()) + float((W.sum(axis=0) * H.sum(axis=1)).sum()) - float(x.sum())
        elif beta == 0: q = x / y; r = float(q.sum()) - X.size - float(np.log(q).sum())
        else: r = (float((x ** beta).sum()) - beta * float((x * y ** (beta - 1)).sum()) + float((WH ** beta).sum()) * (beta - 1)) / (beta * (beta - 1))
    return math.sqrt(2 * max(r, 0.0)) if root else r


def _gamma(beta): return 1 / (2 - beta) if beta < 1 else 1 / (beta - 1) if beta > 2 else 1.0


def _ratio(X, W, H, beta, l1, l2, side):
    """The two halves of the gradient whose quotient is the multiplicative step, for W ('w') or H ('h')"""
    into = (lambda M: M @ H.T) if side == 'w' else (lambda M: W.T @ M); own = W if side == 'w' else H
    if beta == 2: top = into(X); low = W @ (H @ H.T) if side == 'w' else (W.T @ W) @ H
    else:
        WH = W @ H; safe = np.maximum(WH, _TINY) if beta < 2 else WH
        top = into(X / safe if beta == 1 else X / safe ** 2 if beta == 0 else X * safe ** (beta - 2))
        if beta == 1:
            s = H.sum(axis=1).reshape(1, -1) if side == 'w' else W.sum(axis=0).reshape(-1, 1)
            if side == 'h': s = np.where(s == 0, 1.0, s)
            low = np.zeros(own.shape) + s
        else: low = into((np.maximum(WH, _TINY) if beta < 1 else WH) ** (beta - 1))
    if l1 > 0: low = low + l1
    if l2 > 0: low = low + l2 * own
    return top, np.where(low == 0, _TINY, low)


def _step(X, W, H, beta, l1, l2, gamma, side):
    top, low = _ratio(X, W, H, beta, l1, l2, side); d = top / low
    if gamma != 1: d = d ** gamma
    return (W if side == 'w' else H) * d


def _descend(X, W, Ht, l1, l2, shuffle, r):
    """One pass of coordinate descent over the columns of W: (W, how far the gradient was from zero)"""
    G = Ht.T @ Ht; C = X @ Ht - l1 if l1 else X @ Ht; k = W.shape[1]; off = 0.0; W = np.array(W)
    if l2: G = G + l2 * np.eye(k)
    for t in (r.permutation(k).tolist() if shuffle else range(k)):
        w = W[:, t]; g = W @ G[:, t] - C[:, t]; h = float(G[t, t]); off += float(np.abs(np.where(w == 0, np.minimum(g, 0.0), g)).sum())
        if h != 0: W[:, t] = np.maximum(w - g / h, 0.0)
    return W, off


def _start(X, k, init, random_state):
    """The first W and H"""
    n, p = X.shape
    if init not in (None, 'random', 'nndsvd', 'nndsvda', 'nndsvdar'): raise ValueError(f"Invalid init parameter: got {init!r} instead of one of {(None, 'random', 'nndsvd', 'nndsvda', 'nndsvdar')!r}")
    if init not in (None, 'random') and k > min(n, p): raise ValueError(f"init = '{init}' can only be used when n_components <= min(n_samples, n_features)")
    init = init or ('nndsvda' if k <= min(n, p) else 'random'); mean = float(X.mean())
    if init == 'random': r = rng(random_state); a = math.sqrt(mean / k); H = np.abs(a * r.standard_normal(size=(k, p))); return np.abs(a * r.standard_normal(size=(n, k))), H
    U, S, V = rsvd(X, k, random_state); W = np.zeros((n, k)); H = np.zeros((k, p)); S = S.tolist()
    W[:, 0] = math.sqrt(S[0]) * np.abs(U[:, 0]); H[0] = math.sqrt(S[0]) * np.abs(V[0])
    for j in range(1, k):
        x, y = U[:, j], V[j]; best = None
        for a, b in ((np.maximum(-x, 0.0), np.maximum(-y, 0.0)), (np.maximum(x, 0.0), np.maximum(y, 0.0))):
            na, nb = math.sqrt(float((a * a).sum())), math.sqrt(float((b * b).sum()))
            if best is None or na * nb > best[0]: best = (na * nb, a / na if na else a, b / nb if nb else b)
        f = math.sqrt(S[j] * best[0]); W[:, j] = f * best[1]; H[j] = f * best[2]
    W = np.where(W < 1e-6, 0.0, W); H = np.where(H < 1e-6, 0.0, H)
    if init == 'nndsvda': W = np.where(W == 0, mean, W); H = np.where(H == 0, mean, H)
    elif init == 'nndsvdar':
        r = rng(random_state)
        for M in (W, H):
            o = M == 0; m = int(o.sum())
            if m: M[o] = np.abs(mean * r.standard_normal(size=m) / 100)
    return W, H


class _NMF(_Parts):
    def _ready(self, X, W, H, update_H):
        """Checks the settings: the first W and H, and the penalties"""
        n, p = X.shape; self._beta = _loss(self.beta_loss); k = self.n_components
        if float(X.min()) == 0 and self._beta <= 0: raise ValueError('When beta_loss <= 0 and X contains zeros, the solver may diverge. Please add small values to X, or use a positive beta_loss.')
        if k is None: k = p
        if not update_H or self.init == 'custom':
            if H is None or (update_H and W is None): raise ValueError("init='custom' needs both W and H.")
            H = np.array(table(H, 'H'))
            if k == 'auto': k = H.shape[0]
            if H.shape != (k, p): raise ValueError(f'Array with wrong shape passed to NMF (input H). Expected {(k, p)}, but got {H.shape}')
            _nonneg(H, 'NMF (input H)')
            if update_H:
                W = np.array(table(W, 'W')); _nonneg(W, 'NMF (input W)')
                if W.shape != (n, k): raise ValueError(f'Array with wrong shape passed to NMF (input W). Expected {(n, k)}, but got {W.shape}')
            else:
                if W is not None: warnings.warn('When update_H=False, the provided initial W is not used.', RuntimeWarning)
                W = np.full((n, k), math.sqrt(float(X.mean()) / k)) if getattr(self, 'solver', 'mu') == 'mu' else np.zeros((n, k))
        else:
            if W is not None or H is not None: warnings.warn("When init!='custom', provided W or H are ignored. Set  init='custom' to use them as initialization.", RuntimeWarning)
            k = p if k == 'auto' else k; W, H = _start(X, k, self.init, self.random_state)
        self._k = k; return W, H

    def _penalty(self, X):
        n, p = X.shape; aW = self.alpha_W; aH = aW if self.alpha_H == 'same' else self.alpha_H; r = self.l1_ratio
        return p * aW * r, n * aH * r, p * aW * (1 - r), n * aH * (1 - r)

    def fit(self, X, y=None, **params): self.fit_transform(X, **params); return self

    def inverse_transform(self, X):
        fitted(self, 'components_'); return np.asarray(X) @ self.components_


class NMF(_NMF):
    """X as W times H with nothing negative in either. solver 'cd' (coordinate descent, squared error only) or 'mu'
    (multiplicative updates, any beta_loss: 'frobenius', 'kullback-leibler', 'itakura-saito' or a number)"""
    def __init__(self, n_components='auto', *, init=None, solver='cd', beta_loss='frobenius', tol=1e-4, max_iter=200, random_state=None, alpha_W=0.0, alpha_H='same', l1_ratio=0.0, verbose=0, shuffle=False):
        self.n_components, self.init, self.solver, self.beta_loss, self.tol, self.max_iter, self.random_state, self.alpha_W, self.alpha_H, self.l1_ratio, self.verbose, self.shuffle = n_components, init, solver, beta_loss, tol, max_iter, random_state, alpha_W, alpha_H, l1_ratio, verbose, shuffle

    def _solve(self, X, W=None, H=None, update_H=True):
        if self.solver not in ('cd', 'mu'): raise ValueError(f"The 'solver' parameter of NMF must be 'cd' or 'mu'. Got {self.solver!r} instead.")
        if self.solver == 'cd' and _loss(self.beta_loss) != 2: raise ValueError(f"Invalid beta_loss parameter: solver 'cd' does not handle beta_loss = {self.beta_loss!r}")
        if self.solver == 'mu' and self.init == 'nndsvd': warnings.warn("The multiplicative update ('mu') solver cannot update zeros present in the initialization, and so leads to poorer results when used jointly with init='nndsvd'. You may try init='nndsvda' or init='nndsvdar' instead.", UserWarning)
        _nonneg(X, 'NMF (input X)'); W, H = self._ready(X, W, H, update_H); l1W, l1H, l2W, l2H = self._penalty(X); it = 0
        if self.solver == 'cd':
            r = rng(self.random_state) if self.shuffle else None; Ht = H.T; first = None; Xt = X.T
            for it in range(1, self.max_iter + 1):
                W, v = _descend(X, W, Ht, l1W, l2W, self.shuffle, r)
                if update_H: Ht, u = _descend(Xt, Ht, W, l1H, l2H, self.shuffle, r); v += u
                if first is None: first = v
                if first == 0 or v / first <= self.tol: break
            H = np.array(Ht.T) if update_H else H
        else:
            b, g = self._beta, _gamma(self._beta); first = last = _divergence(X, W, H, b, True)
            for it in range(1, self.max_iter + 1):
                W = _step(X, W, H, b, l1W, l2W, g, 'w')
                if b < 1: W = np.where(W < _EPS, 0.0, W)
                if update_H:
                    H = _step(X, W, H, b, l1H, l2H, g, 'h')
                    if b <= 1: H = np.where(H < _EPS, 0.0, H)
                if self.tol > 0 and it % 10 == 0:
                    e = _divergence(X, W, H, b, True)
                    if (last - e) / first < self.tol: break
                    last = e
        if it == self.max_iter and self.tol > 0: warnings.warn(f'Maximum number of iterations {self.max_iter} reached. Increase it to improve convergence.', ConvergenceWarning)
        return W, H, it

    def fit_transform(self, X, y=None, W=None, H=None):
        X = table(X); W, H, self.n_iter_ = self._solve(X, W, H); self.components_, self.n_components_, self.n_features_in_ = H, H.shape[0], X.shape[1]
        self.reconstruction_err_ = _divergence(X, W, H, self._beta, True); return W

    def transform(self, X): return self._solve(self._seen(X), H=self.components_, update_H=False)[0]


def non_negative_factorization(X, W=None, H=None, n_components='auto', *, init=None, update_H=True, solver='cd', beta_loss='frobenius', tol=1e-4, max_iter=200, alpha_W=0.0, alpha_H='same', l1_ratio=0.0, random_state=None, verbose=0, shuffle=False):
    """(W, H, iterations) of an NMF; with update_H=False only W is found, for the H given"""
    return NMF(n_components, init=init, solver=solver, beta_loss=beta_loss, tol=tol, max_iter=max_iter, random_state=random_state, alpha_W=alpha_W, alpha_H=alpha_H, l1_ratio=l1_ratio, verbose=verbose, shuffle=shuffle)._solve(table(X), W, H, update_H)


class _Settled:
    """Stops a fit by mini-batches: when a step changes little, or the smoothed cost has stopped falling"""
    def __init__(self, tol, patience): self.tol, self.patience, self.mean, self.low, self.bad = tol, patience, None, None, 0

    def __call__(self, cost, change, size, n):
        a = min(size / (n + 1), 1); self.mean = cost if self.mean is None else self.mean * (1 - a) + cost * a
        if self.tol > 0 and change <= self.tol: return True
        if self.low is None or self.mean < self.low: self.bad = 0; self.low = self.mean
        else: self.bad += 1
        return self.patience is not None and self.bad >= self.patience


def _norm(M): return math.sqrt(float((M * M).sum()))


class MiniBatchNMF(_NMF):
    """NMF fitted a batch of rows at a time, which also allows partial_fit"""
    def __init__(self, n_components='auto', *, init=None, batch_size=1024, beta_loss='frobenius', tol=1e-4, max_no_improvement=10, max_iter=200, alpha_W=0.0, alpha_H='same', l1_ratio=0.0, forget_factor=0.7, fresh_restarts=False, fresh_restarts_max_iter=30, transform_max_iter=None, random_state=None, verbose=0):
        self.n_components, self.init, self.batch_size, self.beta_loss, self.tol, self.max_no_improvement, self.max_iter, self.alpha_W, self.alpha_H, self.l1_ratio, self.forget_factor, self.fresh_restarts, self.fresh_restarts_max_iter, self.transform_max_iter, self.random_state, self.verbose = n_components, init, batch_size, beta_loss, tol, max_no_improvement, max_iter, alpha_W, alpha_H, l1_ratio, forget_factor, fresh_restarts, fresh_restarts_max_iter, transform_max_iter, random_state, verbose

    def _begin(self, X, W, H):
        _nonneg(X, 'MiniBatchNMF (input X)'); W, H = self._ready(X, W, H, True); self._size = min(self.batch_size, len(X)); self._rho = self.forget_factor ** (self._size / len(X))
        self._top, self._low = np.array(H), np.ones(H.shape); return W, H

    def _weights(self, X, H, times):
        W = np.full((X.shape[0], H.shape[0]), math.sqrt(float(X.mean()) / H.shape[0])); l1, _, l2, _ = self._penalty(X); g = _gamma(self._beta)
        for _ in range(times):
            old = W; W = _step(X, W, H, self._beta, l1, l2, g, 'w')
            if self.tol > 0 and _norm(W - old) / _norm(W) <= self.tol: break
        return W

    def _advance(self, X, W, H):
        """One batch: (its weights, the new components, its cost per row)"""
        l1W, l1H, l2W, l2H = self._penalty(X); b, g = self._beta, _gamma(self._beta)
        W = self._weights(X, H, self.fresh_restarts_max_iter) if self.fresh_restarts or W is None else _step(X, W, H, b, l1W, l2W, g, 'w')
        if b < 1: W = np.where(W < _EPS, 0.0, W)
        cost = (_divergence(X, W, H, b) + l1W * float(W.sum()) + l1H * float(H.sum()) + l2W * float((W ** 2).sum()) + l2H * float((H ** 2).sum())) / len(X)
        top, low = _ratio(X, W, H, b, l1H, l2H, 'h'); self._top = self._top * self._rho + top * (H if g == 1 else H ** (1 / g)); self._low = self._low * self._rho + low
        H = self._top / self._low; H = H if g == 1 else H ** g
        return W, (np.where(H < _EPS, 0.0, H) if b <= 1 else H), cost

    def fit_transform(self, X, y=None, W=None, H=None):
        X = table(X); n = len(X); self.n_features_in_ = X.shape[1]; W, H = self._begin(X, W, H); parts = _batches(n, self._size); done = _Settled(self.tol, self.max_no_improvement); i = -1
        for i, b in zip(range(self.max_iter * len(parts)), itertools.cycle(parts)):
            w, new, cost = self._advance(X[b], W[b], H)
            if not self.fresh_restarts: W[b] = w
            change = _norm(new - H) / _norm(new); H = new
            if i and done(cost, change, w.shape[0], n): break
        self._transform_iter = self.max_iter if self.transform_max_iter is None else self.transform_max_iter
        if self.fresh_restarts: W = self._weights(X, H, self._transform_iter)
        self.n_steps_ = i + 1; self.n_iter_ = -(-self.n_steps_ // len(parts)); self.components_, self.n_components_ = H, H.shape[0]
        if self.n_iter_ == self.max_iter and self.tol > 0: warnings.warn(f'Maximum number of iterations {self.max_iter} reached. Increase it to improve convergence.', ConvergenceWarning)
        self.reconstruction_err_ = _divergence(X, W, H, self._beta, True); return W

    def partial_fit(self, X, y=None, W=None, H=None):
        X = table(X)
        if not hasattr(self, 'components_'): self.n_features_in_ = X.shape[1]; _, self.components_ = self._begin(X, W, H); self.n_steps_ = 0
        same_width(self, X); _nonneg(X, 'MiniBatchNMF (input X)'); _, self.components_, _ = self._advance(X, None, self.components_); self.n_components_ = self.components_.shape[0]; self.n_steps_ += 1; return self

    def transform(self, X): X = _nonneg(self._seen(X), 'MiniBatchNMF (input X)'); return self._weights(X, self.components_, self.max_iter if self.transform_max_iter is None else self.transform_max_iter)


# ------------------------------------------------------------------ sparse coding and dictionary learning
def _lasso_codes(G, C, reg, start, positive, width, max_iter):
    """The lasso of every column of C at once: minimises w'Gw/2 - c'w + reg |w|. Coordinate descent moves all samples
    together and lets go of those that have settled; the few that will not settle are solved by following the path"""
    n, k = C.shape[1], G.shape[0]; W = np.zeros((n, k)) if start is None else np.array(start); B = C.T; left = np.arange(n); d = np.diag(G).tolist(); scale = max(float(np.abs(B).max()) if n else 0.0, 1e-300)
    for sweep in range(400):
        w, b = W[left], B[left]; moved = np.zeros(len(left))
        for t in range(k):
            if d[t] <= 0: w[:, t] = 0.0; continue
            old = np.array(w[:, t]); g = b[:, t] - w @ G[:, t] + old * d[t]
            new = np.maximum(g - reg, 0.0) / d[t] if positive else np.sign(g) * np.maximum(np.abs(g) - reg, 0.0) / d[t]
            w[:, t] = new; moved = np.maximum(moved, np.abs(new - old) * d[t])
        W[left] = w; left = left[moved > 1e-13 * scale]
        if not len(left): return W
    for i in left.tolist(): W[i] = _lars(G, B[i], width, max_iter, reg / width, True, positive)[2][:, -1]
    return W


def sparse_encode(X, dictionary, *, gram=None, cov=None, algorithm='lasso_lars', n_nonzero_coefs=None, alpha=None, copy_cov=True, init=None, max_iter=1000, n_jobs=None, check_input=True, verbose=0, positive=False):
    """Every row of X as a combination of few rows of the dictionary: the code, one row per sample. algorithm is
    'lasso_lars' or 'lasso_cd' (penalty alpha), 'lars' or 'omp' (n_nonzero_coefs atoms) or 'threshold'"""
    X, D = table(X), table(dictionary, 'dictionary'); n, p = X.shape; k = len(D)
    if D.shape[1] != p: raise ValueError(f'Dictionary and X have different numbers of features:dictionary.shape: {D.shape} X.shape{X.shape}')
    if algorithm not in ('lasso_lars', 'lasso_cd', 'lars', 'omp', 'threshold'): raise ValueError(f"The 'algorithm' parameter of sparse_encode must be one of 'lars', 'lasso_cd', 'lasso_lars', 'omp' or 'threshold'. Got {algorithm!r} instead.")
    if positive and algorithm in ('omp', 'lars'): raise ValueError(f"Positive constraint not supported for '{algorithm}' coding method.")
    C = D @ X.T if cov is None else np.array(cov, dtype='float64'); reg = 1.0 if alpha is None else float(alpha)
    if algorithm == 'threshold': W = np.sign(C) * np.maximum(np.abs(C) - reg, 0.0); return np.array((np.maximum(W, 0.0) if positive else W).T)
    G = D @ D.T if gram is None else np.array(gram, dtype='float64')
    if algorithm in ('lasso_lars', 'lasso_cd'): return _lasso_codes(G, C, reg, init, positive, p, max_iter)
    m = int(min(max(p / 10, 1), k) if n_nonzero_coefs is None else n_nonzero_coefs)
    if algorithm == 'omp': return np.array(orthogonal_mp_gram(G, C, n_nonzero_coefs=m).T).reshape(n, k)
    return np.stack([_lars(G, C[:, i], p, m, 0.0, False, False)[2][:, -1] for i in range(n)])


def _renew(D, X, code, A, B, r, positive):
    """Each atom in turn set to its best value for the code, one nothing uses replaced by a sample; then scaled to length 1 at most"""
    for k in range(len(D)):
        a = float(A[k, k])
        if a > 1e-6: d = D[k] + (B[:, k] - A[k] @ D) / a
        else: x = X[int(r.choice(len(X)))]; d = x + r.normal(0, 0.01 * (float(x.std()) or 1), size=len(x)); code[:, k] = 0.0
        if positive: d = np.maximum(d, 0.0)
        D[k] = d / max(_norm(d), 1)


class _Coder(_Parts):
    def _encode(self, X, D):
        a = self.transform_alpha if self.transform_alpha is not None else getattr(self, 'alpha', None)
        W = sparse_encode(X, D, algorithm=self.transform_algorithm, n_nonzero_coefs=self.transform_n_nonzero_coefs, alpha=a, max_iter=self.transform_max_iter, positive=self.positive_code)
        return np.concatenate([np.maximum(W, 0.0), np.maximum(-W, 0.0)], axis=1) if self.split_sign else W

    def _decode(self, W, D):
        W = table(W); k = len(D) * (2 if self.split_sign else 1)
        if W.shape[1] != k: raise ValueError(f'The number of components in the code is different from the number of components in the dictionary.Expected {k}, got {W.shape[1]}.')
        return (W[:, :len(D)] - W[:, len(D):] if self.split_sign else W) @ D

    def transform(self, X): return self._encode(self._seen(X), self.components_)
    def inverse_transform(self, X): fitted(self, 'components_'); return self._decode(X, self.components_)


class SparseCoder(_Coder):
    """Codes samples with a dictionary that is given, not learnt"""
    def __init__(self, dictionary, *, transform_algorithm='omp', transform_n_nonzero_coefs=None, transform_alpha=None, split_sign=False, n_jobs=None, positive_code=False, transform_max_iter=1000):
        self.dictionary, self.transform_algorithm, self.transform_n_nonzero_coefs, self.transform_alpha, self.split_sign, self.n_jobs, self.positive_code, self.transform_max_iter = dictionary, transform_algorithm, transform_n_nonzero_coefs, transform_alpha, split_sign, n_jobs, positive_code, transform_max_iter

    @property
    def n_components_(self): return len(self.dictionary)
    @property
    def n_features_in_(self): return np.asarray(self.dictionary).shape[1]
    @property
    def _n_features_out(self): return self.n_components_
    def fit(self, X, y=None): same_width(self, table(X)); return self
    def transform(self, X, y=None): return self._encode(table(X), table(self.dictionary))
    def inverse_transform(self, X): return self._decode(X, table(self.dictionary))


class DictionaryLearning(_Coder):
    """A dictionary with which the samples have sparse codes, found by improving code and dictionary in turn"""
    def __init__(self, n_components=None, *, alpha=1, max_iter=1000, tol=1e-8, fit_algorithm='lars', transform_algorithm='omp', transform_n_nonzero_coefs=None, transform_alpha=None, n_jobs=None, code_init=None, dict_init=None, callback=None, verbose=False, split_sign=False, random_state=None, positive_code=False, positive_dict=False, transform_max_iter=1000):
        self.n_components, self.alpha, self.max_iter, self.tol, self.fit_algorithm, self.transform_algorithm, self.transform_n_nonzero_coefs, self.transform_alpha, self.n_jobs, self.code_init, self.dict_init, self.callback, self.verbose, self.split_sign, self.random_state, self.positive_code, self.positive_dict, self.transform_max_iter = n_components, alpha, max_iter, tol, fit_algorithm, transform_algorithm, transform_n_nonzero_coefs, transform_alpha, n_jobs, code_init, dict_init, callback, verbose, split_sign, random_state, positive_code, positive_dict, transform_max_iter

    def fit(self, X, y=None): self.fit_transform(X); return self

    def fit_transform(self, X, y=None):
        X = table(X); r = rng(self.random_state); k = X.shape[1] if self.n_components is None else self.n_components; self.n_features_in_ = X.shape[1]
        if self.code_init is not None and self.dict_init is not None: code, D = np.array(self.code_init, dtype='float64'), np.array(self.dict_init, dtype='float64')
        else: code, S, D = np.linalg.svd(X, full_matrices=False); code, D = svd_flip(code, D); D = S.reshape(-1, 1) * D
        m = len(D); code, D = np.array(code[:, :k]), np.array(D[:k])
        if k > m: code = np.concatenate([code, np.zeros((len(code), k - m))], axis=1); D = np.concatenate([D, np.zeros((k - m, D.shape[1]))])
        E, it = [], -1
        for it in range(self.max_iter):
            code = sparse_encode(X, D, algorithm='lasso_' + self.fit_algorithm, alpha=self.alpha, init=code, positive=self.positive_code, max_iter=self.transform_max_iter)
            _renew(D, X, code, code.T @ code, X.T @ code, r, self.positive_dict)
            E.append(0.5 * float(((X - code @ D) ** 2).sum()) + self.alpha * float(np.abs(code).sum()))
            if it > 0 and E[-2] - E[-1] < self.tol * E[-1]: break
            if it % 5 == 0 and self.callback is not None: self.callback({'dictionary': D, 'code': code, 'errors': E, 'ii': it})
        self.components_, self.error_, self.n_iter_ = D, E, it + 1; return code


class MiniBatchDictionaryLearning(_Coder):
    """Dictionary learning a batch of samples at a time, which also allows partial_fit"""
    def __init__(self, n_components=None, *, alpha=1, max_iter=1000, fit_algorithm='lars', n_jobs=None, batch_size=256, shuffle=True, dict_init=None, transform_algorithm='omp', transform_n_nonzero_coefs=None, transform_alpha=None, verbose=False, split_sign=False, random_state=None, positive_code=False, positive_dict=False, transform_max_iter=1000, callback=None, tol=1e-3, max_no_improvement=10):
        self.n_components, self.alpha, self.max_iter, self.fit_algorithm, self.n_jobs, self.batch_size, self.shuffle, self.dict_init, self.transform_algorithm, self.transform_n_nonzero_coefs, self.transform_alpha, self.verbose, self.split_sign, self.random_state, self.positive_code, self.positive_dict, self.transform_max_iter, self.callback, self.tol, self.max_no_improvement = n_components, alpha, max_iter, fit_algorithm, n_jobs, batch_size, shuffle, dict_init, transform_algorithm, transform_n_nonzero_coefs, transform_alpha, verbose, split_sign, random_state, positive_code, positive_dict, transform_max_iter, callback, tol, max_no_improvement

    def _begin(self, X):
        k = X.shape[1] if self.n_components is None else self.n_components; self.n_features_in_ = X.shape[1]; self._rng = rng(self.random_state)
        if self.dict_init is not None: D = np.array(self.dict_init, dtype='float64')
        else: _, S, D = rsvd(X, k, self._rng); D = S.reshape(-1, 1) * D
        D = np.array(D[:k]) if k <= len(D) else np.concatenate([D, np.zeros((k - len(D), D.shape[1]))])
        self._A, self._B = np.zeros((k, k)), np.zeros((X.shape[1], k)); return D

    def _advance(self, X, D, step):
        m = len(X); code = sparse_encode(X, D, algorithm='lasso_' + self.fit_algorithm, alpha=self.alpha, positive=self.positive_code, max_iter=self.transform_max_iter)
        cost = (0.5 * float(((X - code @ D) ** 2).sum()) + self.alpha * float(np.abs(code).sum())) / m
        theta = (step + 1) * m if step < m - 1 else m ** 2 + step + 1 - m; beta = (theta + 1 - m) / (theta + 1)
        self._A = self._A * beta + code.T @ code / m; self._B = self._B * beta + X.T @ code / m; _renew(D, X, code, self._A, self._B, self._rng, self.positive_dict); return cost

    def fit(self, X, y=None):
        X = table(X); n = len(X); D = self._begin(X)
        if self.shuffle: X = X[self._order(n)]
        size = min(self.batch_size, n); parts = _batches(n, size); done = _Settled(self.tol, self.max_no_improvement); i = -1
        for i, b in zip(range(self.max_iter * len(parts)), itertools.cycle(parts)):
            old = np.array(D); x = X[b]; cost = self._advance(x, D, i)
            if i + 1 > min(100, n / len(x)) and done(cost, _norm(D - old) / len(D), len(x), n): break
            if self.callback is not None: self.callback({'dictionary': D, 'i': i, 'batch_cost': cost})
        self.n_steps_ = i + 1; self.n_iter_ = -(-self.n_steps_ // len(parts)); self.components_ = D; return self

    def _order(self, n): o = np.arange(n); self._rng.shuffle(o); return o

    def partial_fit(self, X, y=None):
        X = table(X)
        if not hasattr(self, 'components_'): self.components_ = self._begin(X); self.n_steps_ = 0
        same_width(self, X); self._advance(X, self.components_, self.n_steps_); self.n_steps_ += 1; return self


def dict_learning(X, n_components, *, alpha, max_iter=100, tol=1e-8, method='lars', n_jobs=None, dict_init=None, code_init=None, callback=None, verbose=False, random_state=None, return_n_iter=False, positive_dict=False, positive_code=False, method_max_iter=1000):
    """(code, dictionary, the cost after every step) of a dictionary learning"""
    m = DictionaryLearning(n_components, alpha=alpha, max_iter=max_iter, tol=tol, fit_algorithm=method, dict_init=dict_init, callback=callback, code_init=code_init, random_state=random_state, positive_code=positive_code, positive_dict=positive_dict, transform_max_iter=method_max_iter)
    code = m.fit_transform(X); return (code, m.components_, m.error_) + ((m.n_iter_,) if return_n_iter else ())


def dict_learning_online(X, n_components=2, *, alpha=1, max_iter=100, return_code=True, dict_init=None, callback=None, batch_size=256, verbose=False, shuffle=True, n_jobs=None, method='lars', random_state=None, positive_dict=False, positive_code=False, method_max_iter=1000, tol=1e-3, max_no_improvement=10):
    """(code, dictionary) of a dictionary learning by mini-batches"""
    m = MiniBatchDictionaryLearning(n_components, alpha=alpha, max_iter=max_iter, fit_algorithm=method, batch_size=batch_size, shuffle=shuffle, dict_init=dict_init, random_state=random_state, transform_algorithm='lasso_' + method, transform_alpha=alpha, positive_code=positive_code, positive_dict=positive_dict, transform_max_iter=method_max_iter, callback=callback, tol=tol, max_no_improvement=max_no_improvement).fit(X)
    return (m.transform(X), m.components_) if return_code else m.components_


class _SparsePCA(_Parts):
    def fit(self, X, y=None):
        r = rng(self.random_state); X = table(X); self.n_features_in_ = X.shape[1]; self.mean_ = X.mean(axis=0)
        C = self._find(X - self.mean_, X.shape[1] if self.n_components is None else self.n_components, r); s = np.sqrt((C * C).sum(axis=1)).reshape(-1, 1)
        self.components_ = C / np.where(s == 0, 1.0, s); self.n_components_ = len(C); return self

    def transform(self, X):
        C = self._seen(X) - self.mean_; V = self.components_; return np.array(np.linalg.solve(V @ V.T + self.ridge_alpha * np.eye(len(V)), V @ C.T).T)

    def inverse_transform(self, X): fitted(self, 'components_'); return table(X) @ self.components_ + self.mean_


class SparsePCA(_SparsePCA):
    """Principal components made of few features each"""
    def __init__(self, n_components=None, *, alpha=1, ridge_alpha=0.01, max_iter=1000, tol=1e-8, method='lars', n_jobs=None, U_init=None, V_init=None, verbose=False, random_state=None):
        self.n_components, self.alpha, self.ridge_alpha, self.max_iter, self.tol, self.method, self.n_jobs, self.U_init, self.V_init, self.verbose, self.random_state = n_components, alpha, ridge_alpha, max_iter, tol, method, n_jobs, U_init, V_init, verbose, random_state

    def _find(self, X, k, r):
        t = lambda M: None if M is None else np.asarray(M).T
        code, D, self.error_, self.n_iter_ = dict_learning(X.T, k, alpha=self.alpha, tol=self.tol, max_iter=self.max_iter, method=self.method, random_state=r, code_init=t(self.V_init), dict_init=t(self.U_init), return_n_iter=True)
        return np.array(svd_flip(code, D)[0].T)


class MiniBatchSparsePCA(_SparsePCA):
    """SparsePCA fitted a batch of features at a time"""
    def __init__(self, n_components=None, *, alpha=1, ridge_alpha=0.01, max_iter=1000, callback=None, batch_size=3, verbose=False, shuffle=True, n_jobs=None, method='lars', random_state=None, tol=1e-3, max_no_improvement=10):
        self.n_components, self.alpha, self.ridge_alpha, self.max_iter, self.callback, self.batch_size, self.verbose, self.shuffle, self.n_jobs, self.method, self.random_state, self.tol, self.max_no_improvement = n_components, alpha, ridge_alpha, max_iter, callback, batch_size, verbose, shuffle, n_jobs, method, random_state, tol, max_no_improvement

    def _find(self, X, k, r):
        m = MiniBatchDictionaryLearning(k, alpha=self.alpha, max_iter=self.max_iter, batch_size=self.batch_size, shuffle=self.shuffle, fit_algorithm=self.method, random_state=r, transform_algorithm='lasso_' + self.method, transform_alpha=self.alpha, callback=self.callback, tol=self.tol, max_no_improvement=self.max_no_improvement).fit(X.T)
        self.n_iter_ = m.n_iter_; return np.array(m.transform(X.T).T)


# ------------------------------------------------------------------ topics
def _elog(M):
    """The expected logarithm of draws from the Dirichlet distributions in the rows of M"""
    from vectorphile.scipy.special import digamma
    return digamma(M) - digamma(M.sum(axis=1)).reshape(-1, 1)


class LatentDirichletAllocation(_Parts):
    """Topics in counts of words, by variational Bayes: every document a mixture of topics, every topic a distribution over words"""
    def __init__(self, n_components=10, *, doc_topic_prior=None, topic_word_prior=None, learning_method='batch', learning_decay=0.7, learning_offset=10.0, max_iter=10, batch_size=128, evaluate_every=-1, total_samples=1e6, perp_tol=1e-1, mean_change_tol=1e-3, max_doc_update_iter=100, n_jobs=None, verbose=0, random_state=None):
        self.n_components, self.doc_topic_prior, self.topic_word_prior, self.learning_method, self.learning_decay, self.learning_offset, self.max_iter, self.batch_size, self.evaluate_every, self.total_samples, self.perp_tol, self.mean_change_tol, self.max_doc_update_iter, self.n_jobs, self.verbose, self.random_state = n_components, doc_topic_prior, topic_word_prior, learning_method, learning_decay, learning_offset, max_iter, batch_size, evaluate_every, total_samples, perp_tol, mean_change_tol, max_doc_update_iter, n_jobs, verbose, random_state

    def _begin(self, p):
        if self.learning_method not in ('batch', 'online'): raise ValueError(f"The 'learning_method' parameter must be 'batch' or 'online'. Got {self.learning_method!r} instead.")
        k = self.n_components; self.n_features_in_ = p; self.random_state_ = rng(self.random_state); self.n_batch_iter_, self.n_iter_ = 1, 0
        self.doc_topic_prior_ = 1 / k if self.doc_topic_prior is None else self.doc_topic_prior; self.topic_word_prior_ = 1 / k if self.topic_word_prior is None else self.topic_word_prior
        self.components_ = self.random_state_.gamma(100.0, 0.01, (k, p)); self.exp_dirichlet_component_ = np.exp(_elog(self.components_))

    def _documents(self, X, random=False, stats=False):
        """The topics of each document, and how often each topic gave each word. All documents move together; one that has settled stays"""
        T = self.exp_dirichlet_component_; n, k = len(X), T.shape[0]; D = self.random_state_.gamma(100.0, 0.01, (n, k)) if random else np.ones((n, k)); E = np.exp(_elog(D)); left = np.arange(n); Tt = T.T
        for _ in range(self.max_doc_update_iter):
            d, e, x = D[left], E[left], X[left]; new = e * ((x / (e @ T + _EPS)) @ Tt) + self.doc_topic_prior_
            D[left] = new; E[left] = np.exp(_elog(new)); left = left[np.abs(new - d).mean(axis=1) >= self.mean_change_tol]
            if not len(left): break
        return D, (E.T @ (X / (E @ T + _EPS)) * T if stats else None)

    def _learn(self, X, total, batch):
        S = self._documents(X, True, True)[1]
        if batch: self.components_ = self.topic_word_prior_ + S
        else: w = (self.learning_offset + self.n_batch_iter_) ** -self.learning_decay; self.components_ = self.components_ * (1 - w) + w * (self.topic_word_prior_ + float(total) / len(X) * S)
        self.exp_dirichlet_component_ = np.exp(_elog(self.components_)); self.n_batch_iter_ += 1

    def fit(self, X, y=None):
        X = _nonneg(table(X), 'LatentDirichletAllocation.fit'); self._begin(X.shape[1]); last = None
        for i in range(self.max_iter):
            for b in (_batches(len(X), self.batch_size) if self.learning_method == 'online' else [slice(0, len(X))]): self._learn(X[b], len(X), self.learning_method == 'batch')
            if self.evaluate_every > 0 and (i + 1) % self.evaluate_every == 0:
                v = self._perplexity(X)
                if last and abs(last - v) < self.perp_tol: break
                last = v
            self.n_iter_ += 1
        self.bound_ = self._perplexity(X); return self

    def partial_fit(self, X, y=None):
        X = _nonneg(table(X), 'LatentDirichletAllocation.partial_fit')
        if not hasattr(self, 'components_'): self._begin(X.shape[1])
        same_width(self, X)
        for b in _batches(len(X), self.batch_size): self._learn(X[b], self.total_samples, False)
        return self

    def transform(self, X, *, normalize=True):
        D = self._documents(_nonneg(self._seen(X), 'LatentDirichletAllocation.transform'))[0]; return D / D.sum(axis=1).reshape(-1, 1) if normalize else D

    def fit_transform(self, X, y=None, *, normalize=True): return self.fit(X, y).transform(X, normalize=normalize)

    def _bound(self, X, D, sub):
        from vectorphile.scipy.special import gammaln
        d, t = _elog(D), _elog(self.components_); a = d.max(axis=1).reshape(-1, 1); b = t.max(axis=1).reshape(-1, 1)
        P = np.exp(d - a) @ np.exp(t - b + b); S = float((X * np.log(np.where(X > 0, P, 1.0)) + X * a).sum())
        def part(prior, M, e): m = M.shape[1]; return float(((prior - M) * e).sum()) + float((gammaln(M) - math.lgamma(prior)).sum()) + float((math.lgamma(prior * m) - gammaln(M.sum(axis=1))).sum())
        S += part(self.doc_topic_prior_, D, d)
        return S * (float(self.total_samples) / len(X) if sub else 1) + part(self.topic_word_prior_, self.components_, t)

    def _perplexity(self, X, sub=False):
        return math.exp(-self._bound(X, self._documents(X)[0], sub) / (float(X.sum()) * (float(self.total_samples) / len(X) if sub else 1)))

    def score(self, X, y=None): X = _nonneg(self._seen(X), 'LatentDirichletAllocation.score'); return self._bound(X, self._documents(X)[0], False)
    def perplexity(self, X, sub_sampling=False): return self._perplexity(_nonneg(self._seen(X), 'LatentDirichletAllocation.perplexity'), sub_sampling)


# ------------------------------------------------------------------ restricted Boltzmann machine
def _expit(Z): return 1 / (1 + np.exp(-Z))


class BernoulliRBM(_Parts):
    """A layer of hidden on-off units over visible values in [0, 1], fitted by persistent contrastive divergence"""
    def __init__(self, n_components=256, *, learning_rate=0.1, batch_size=10, n_iter=10, verbose=0, random_state=None):
        self.n_components, self.learning_rate, self.batch_size, self.n_iter, self.verbose, self.random_state = n_components, learning_rate, batch_size, n_iter, verbose, random_state

    def _hidden(self, v): return _expit(v @ self.components_.T + self.intercept_hidden_)
    def _visible(self, h, r): P = _expit(h @ self.components_ + self.intercept_visible_); return (r.uniform(size=P.shape) < P).astype('float64')
    def transform(self, X): return self._hidden(self._seen(X))

    def _begin(self, p, r):
        k = self.n_components; self.n_features_in_ = p; self.components_ = r.normal(0, 0.01, (k, p)); self.intercept_hidden_, self.intercept_visible_, self.h_samples_ = np.zeros(k), np.zeros(p), np.zeros((self.batch_size, k))

    def _learn(self, v, r):
        h = self._hidden(v); w = self._visible(self.h_samples_, r); g = self._hidden(w); lr = self.learning_rate / len(v)
        self.components_ = self.components_ + lr * (h.T @ v - g.T @ w); self.intercept_hidden_ = self.intercept_hidden_ + lr * (h.sum(axis=0) - g.sum(axis=0)); self.intercept_visible_ = self.intercept_visible_ + lr * (v.sum(axis=0) - w.sum(axis=0))
        self.h_samples_ = np.floor(np.where(r.uniform(size=g.shape) < g, 1.0, g))

    def fit(self, X, y=None):
        X = table(X); r = rng(self.random_state); self._begin(X.shape[1], r)
        for _ in range(self.n_iter):
            for b in _batches(len(X), self.batch_size): self._learn(X[b], r)
        return self

    def partial_fit(self, X, y=None):
        X = table(X)
        if not hasattr(self, 'random_state_'): self.random_state_ = rng(self.random_state)
        if not hasattr(self, 'components_'): self._begin(X.shape[1], self.random_state_)
        self._learn(same_width(self, X), self.random_state_); return self

    def gibbs(self, v):
        """One step of Gibbs sampling: hidden units drawn given v, then visible ones given those"""
        v = self._seen(v)
        if not hasattr(self, 'random_state_'): self.random_state_ = rng(self.random_state)
        P = self._hidden(v); return self._visible((self.random_state_.uniform(size=P.shape) < P).astype('float64'), self.random_state_) > 0.5

    def _energy(self, v): return -(v @ self.intercept_visible_) - np.logaddexp(0.0, v @ self.components_.T + self.intercept_hidden_).sum(axis=1)

    def score_samples(self, X):
        """The pseudo-likelihood: how much likelier a sample is than itself with one random value flipped"""
        v = self._seen(X); n, p = v.shape; i = np.arange(n), rng(self.random_state).randint(0, p, n); w = np.array(v); w[i] = 1 - w[i]
        return -p * np.logaddexp(0.0, -(self._energy(w) - self._energy(v)))


__all__ = ['NMF', 'MiniBatchNMF', 'non_negative_factorization', 'SparseCoder', 'sparse_encode', 'DictionaryLearning', 'MiniBatchDictionaryLearning', 'dict_learning', 'dict_learning_online', 'SparsePCA', 'MiniBatchSparsePCA', 'LatentDirichletAllocation', 'BernoulliRBM', 'svd_flip']
