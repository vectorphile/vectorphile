"""Maps of high-dimensional data.

Everything runs on vectorphile tensors: exact eigenvectors instead of power iteration, whole matrices instead of Python loops.
"""
from __future__ import annotations
import math
import random
from typing import List, Optional

from vectorphile.ml._base import BaseEstimator


def _points(X):
    """Any table as a float64 tensor (n, d)."""
    import vectorphile as vp
    if hasattr(X, 'tolist'):
        X = X.tolist()
    rows = [list(r) if hasattr(r, '__len__') else [r] for r in X]
    if len(rows) < 2:
        raise ValueError(f'a map needs at least 2 points, got {len(rows)}')
    return vp.tensor([[float(v) for v in r] for r in rows], dtype=vp.float64)


def _sq(A, B=None):
    """Squared distances between the rows."""
    B = A if B is None else B
    return ((A * A).sum(1, keepdim=True) + (B * B).sum(1, keepdim=True).T - 2.0 * (A @ B.T)).clamp(min=0.0)


def _nearest(D, k, own=True):
    """(distances, indices) of the k nearest columns of each row; own: the diagonal is the point itself."""
    import vectorphile as vp
    if own:
        D = D + vp.diag(vp.full((D.shape[0],), 1e300, dtype=vp.float64))
    d, i = (-D).topk(k, dim=1)
    return -d, i


def _k(wanted, n):
    if wanted < 1:
        raise ValueError(f'n_neighbors must be at least 1, got {wanted}')
    return min(int(wanted), n - 1)


def _signs(V):
    """Eigenvectors are free in their sign; make the largest entry positive, so that results repeat."""
    import vectorphile as vp
    cols = V.T.tolist()
    return V * vp.tensor([[1.0 if max(c, key=abs) >= 0 else -1.0 for c in cols]], dtype=vp.float64)


def _classical(D2, k):
    """Classical scaling of squared distances."""
    import vectorphile as vp
    B = -0.5 * (D2 - D2.mean(0, keepdim=True) - D2.mean(1, keepdim=True) + D2.mean())
    w, V = vp.linalg.eigh(0.5 * (B + B.T))
    n = D2.shape[0]
    pick = [n - 1 - i for i in range(min(k, n))]
    return _signs(V[:, pick]) * w[pick].clamp(min=0.0).sqrt()


class _Map(BaseEstimator):
    embedding_: Optional[List[List[float]]] = None

    def fit(self, X, y=None):
        self.fit_transform(X)
        return self


class TSNE(_Map):
    """t-distributed stochastic neighbour embedding (van der Maaten & Hinton, 2008)."""

    def __init__(self, n_components: int = 2, perplexity: float = 30.0, learning_rate='auto', n_iter: int = 1000,
                 early_exaggeration: float = 12.0, random_state: Optional[int] = None, verbose: int = 0,
                 metric: str = 'euclidean'):
        self.n_components = n_components
        self.perplexity = perplexity
        self.learning_rate = learning_rate
        self.n_iter = n_iter
        self.early_exaggeration = early_exaggeration
        self.random_state = random_state
        self.verbose = verbose
        self.metric = metric

    def _joint(self, D):
        """Neighbour probabilities; every row gets the width that gives the wanted perplexity."""
        import vectorphile as vp
        n = D.shape[0]
        goal = math.log(min(self.perplexity, max(1.0, (n - 1) / 3)))
        off = 1.0 - vp.eye(n, dtype=vp.float64)
        D = D - (D + (1.0 - off) * 1e300).min(1, keepdim=True)[0]
        beta = 1.0 / (D * off).mean(1, keepdim=True).clamp(min=1e-300)
        lo, hi = beta * 0.0, beta * 0.0 + float('inf')
        P = off
        for _ in range(60):
            P = (-(D * beta)).clamp(min=-700.0, max=0.0).exp() * off
            s = P.sum(1, keepdim=True).clamp(min=1e-300)
            H = s.log() + beta * (D * P).sum(1, keepdim=True) / s
            P = P / s
            if (H - goal).abs().max().item() < 1e-6:
                break
            wide = H > goal
            lo, hi = vp.where(wide, beta, lo), vp.where(wide, hi, beta)
            beta = vp.where(hi == float('inf'), beta * 2.0, 0.5 * (lo + vp.where(hi == float('inf'), beta, hi)))
        return ((P + P.T) / (2.0 * n)).clamp(min=1e-12)

    def fit_transform(self, X, y=None) -> List[List[float]]:
        import vectorphile as vp
        if self.metric not in ('euclidean', 'precomputed'):
            raise ValueError(f"metric must be 'euclidean' or 'precomputed', got {self.metric!r}")
        X = _points(X)
        n, k = X.shape[0], self.n_components
        rng = random.Random(self.random_state)
        lr = max(n / self.early_exaggeration / 4, 50.0) if self.learning_rate == 'auto' else float(self.learning_rate)
        with vp.no_grad():
            P = self._joint(X * X if self.metric == 'precomputed' else _sq(X)).float()
            Y = vp.tensor([[rng.gauss(0, 1e-4) for _ in range(k)] for _ in range(n)])
            step, gains, off, Q = vp.zeros(n, k), vp.ones(n, k), 1.0 - vp.eye(n), P
            for it in range(self.n_iter):
                early = it < min(250, self.n_iter // 2)
                near = off / (1.0 + _sq(Y))
                Q = (near / near.sum()).clamp(min=1e-12)
                W = ((self.early_exaggeration if early else 1.0) * P - Q) * near
                grad = 4.0 * (W.sum(1, keepdim=True) * Y - W @ Y)
                # a gain grows while a point keeps its direction and shrinks when it turns
                turned = (grad * step > 0).float()
                gains = (turned * gains * 0.8 + (1.0 - turned) * (gains + 0.2)).clamp(min=0.01)
                step = (0.5 if early else 0.8) * step - lr * gains * grad
                Y = Y + step
                Y = Y - Y.mean(0, keepdim=True)
                if self.verbose and it % 100 == 0:
                    print(f't-SNE iter {it}, KL={(off * P * (P / Q).log()).sum().item():.4f}')
            self.kl_divergence_ = (off * P * (P / Q).log()).sum().item()
        self.embedding_ = Y.tolist()
        return self.embedding_


class MDS(_Map):
    """Multidimensional scaling: classical scaling, then (metric=True) SMACOF steps that lower the stress."""

    def __init__(self, n_components: int = 2, metric: bool = True, random_state: Optional[int] = None, max_iter: int = 300,
                 n_init: int = 1, eps: float = 1e-6, dissimilarity: str = 'euclidean'):
        self.n_components = n_components
        self.metric = metric
        self.random_state = random_state
        self.max_iter = max_iter
        self.n_init = n_init
        self.eps = eps
        self.dissimilarity = dissimilarity

    def fit_transform(self, X, y=None) -> List[List[float]]:
        import vectorphile as vp
        X = _points(X)
        with vp.no_grad():
            D = X if self.dissimilarity == 'precomputed' else _sq(X).sqrt()
            n = D.shape[0]
            Y = _classical(D * D, self.n_components)
            d = _sq(Y).sqrt()
            stress = 0.5 * ((d - D) ** 2).sum().item()
            for _ in range(self.max_iter if self.metric else 0):
                R = vp.where(d > 1e-12, D / d.clamp(min=1e-12), d * 0.0)
                Y = (R.sum(1, keepdim=True) * Y - R @ Y) / n
                d = _sq(Y).sqrt()
                now = 0.5 * ((d - D) ** 2).sum().item()
                done = stress - now <= self.eps * max(stress, 1e-300)
                stress = now
                if done:
                    break
        self.stress_ = stress
        self.embedding_ = Y.tolist()
        return self.embedding_


class Isomap(_Map):
    """Isometric mapping: distances are measured along the neighbour graph."""

    def __init__(self, n_components: int = 2, n_neighbors: int = 5):
        self.n_components = n_components
        self.n_neighbors = n_neighbors

    def fit_transform(self, X, y=None) -> List[List[float]]:
        import vectorphile as vp
        X = _points(X)
        n = X.shape[0]
        with vp.no_grad():
            D = _sq(X).sqrt()
            full = D.tolist()
            near = _nearest(D, _k(self.n_neighbors, n))[1].tolist()
            G = [[float('inf')] * n for _ in range(n)]
            for i in range(n):
                G[i][i] = 0.0
                for j in near[i]:
                    G[i][int(j)] = G[int(j)][i] = full[i][int(j)]
            # separate islands are joined by the shortest bridge, otherwise their distance would be infinite
            home = list(range(n))

            def root(i):
                while home[i] != i:
                    home[i] = home[home[i]]
                    i = home[i]
                return i
            for i in range(n):
                for j in near[i]:
                    home[root(i)] = root(int(j))
            if len({root(i) for i in range(n)}) > 1:
                for d, i, j in sorted((full[i][j], i, j) for i in range(n) for j in range(i)):
                    if root(i) != root(j):
                        G[i][j] = G[j][i] = d
                        home[root(i)] = root(j)
            T = vp.tensor(G, dtype=vp.float64)
            for k in range(n):
                T = vp.minimum(T, T[:, k:k + 1] + T[k:k + 1, :])
            self.dist_matrix_ = T
            self.embedding_ = _classical(T * T, self.n_components).tolist()
        return self.embedding_


class LocallyLinearEmbedding(_Map):
    """Locally linear embedding: every point stays the same mixture of its neighbours."""

    def __init__(self, n_components: int = 2, n_neighbors: int = 5, reg: float = 1e-3, max_iter: int = 100,
                 random_state: Optional[int] = None):
        self.n_components = n_components
        self.n_neighbors = n_neighbors
        self.reg = reg
        self.max_iter = max_iter
        self.random_state = random_state

    def fit_transform(self, X, y=None) -> List[List[float]]:
        import vectorphile as vp
        X = _points(X)
        n, k = X.shape[0], _k(self.n_neighbors, X.shape[0])
        with vp.no_grad():
            near = _nearest(_sq(X), k)[1].tolist()
            one, eye, W = vp.ones(k, 1, dtype=vp.float64), vp.eye(k, dtype=vp.float64), [[0.0] * n for _ in range(n)]
            for i in range(n):
                at = [int(j) for j in near[i]]
                Z = X[at] - X[i:i + 1]
                C = Z @ Z.T
                t = C.trace().item()
                w = vp.linalg.solve(C + eye * (self.reg * t if t > 0 else self.reg), one)
                for j, v in zip(at, (w / w.sum()).flatten().tolist()):
                    W[i][j] = v
            M = vp.eye(n, dtype=vp.float64) - vp.tensor(W, dtype=vp.float64)
            w, V = vp.linalg.eigh(M.T @ M)
            # the smallest eigenvalue is 0 and belongs to the constant vector
            pick = list(range(1, min(self.n_components, n - 1) + 1))
            self.reconstruction_error_ = w[pick].sum().item()
            self.embedding_ = _signs(V[:, pick]).tolist()
        return self.embedding_


class SpectralEmbedding(_Map):
    """Laplacian eigenmaps. affinity: 'nearest_neighbors' (weighted neighbour graph), 'rbf' or 'precomputed'."""

    def __init__(self, n_components: int = 2, n_neighbors: Optional[int] = 10, gamma: Optional[float] = None,
                 random_state: Optional[int] = None, affinity: str = 'nearest_neighbors'):
        self.n_components = n_components
        self.n_neighbors = n_neighbors
        self.gamma = gamma
        self.random_state = random_state
        self.affinity = affinity

    def fit_transform(self, X, y=None) -> List[List[float]]:
        import vectorphile as vp
        X = _points(X)
        n = X.shape[0]
        with vp.no_grad():
            if self.affinity == 'precomputed':
                A = X
            elif self.affinity in ('rbf', 'nearest_neighbors'):
                D = _sq(X)
                A = (-(self.gamma or 1.0 / max(D.mean().item(), 1e-300)) * D).exp()
                if self.affinity == 'nearest_neighbors':
                    keep = [[0.0] * n for _ in range(n)]
                    for i, r in enumerate(_nearest(D, _k(self.n_neighbors or max(n // 10, 1), n))[1].tolist()):
                        for j in r:
                            keep[i][int(j)] = keep[int(j)][i] = 1.0
                    A = A * vp.tensor(keep, dtype=vp.float64)
            else:
                raise ValueError(f"affinity must be 'nearest_neighbors', 'rbf' or 'precomputed', got {self.affinity!r}")
            A = A * (1.0 - vp.eye(n, dtype=vp.float64))
            r = A.sum(1).clamp(min=1e-300).rsqrt() if hasattr(A, 'rsqrt') else 1.0 / A.sum(1).clamp(min=1e-300).sqrt()
            L = vp.eye(n, dtype=vp.float64) - A * r.unsqueeze(0) * r.unsqueeze(1)
            w, V = vp.linalg.eigh(0.5 * (L + L.T))
            pick = list(range(1, min(self.n_components, n - 1) + 1))
            self.affinity_matrix_ = A
            self.embedding_ = _signs(V[:, pick] * r.unsqueeze(1)).tolist()
        return self.embedding_


class UMAP(_Map):
    """Uniform manifold approximation and projection (McInnes et al., 2018), with the expected instead of sampled repulsion."""

    def __init__(self, n_components: int = 2, n_neighbors: int = 15, min_dist: float = 0.1, n_epochs: int = 300,
                 learning_rate: float = 1.0, random_state: Optional[int] = None, metric: str = 'euclidean',
                 spread: float = 1.0, negative_sample_rate: int = 5):
        self.n_components = n_components
        self.n_neighbors = n_neighbors
        self.min_dist = min_dist
        self.n_epochs = n_epochs
        self.learning_rate = learning_rate
        self.random_state = random_state
        self.metric = metric
        self.spread = spread
        self.negative_sample_rate = negative_sample_rate

    def _curve(self):
        """a, b so that 1 / (1 + a·d^2b) follows 1 up to min_dist and falls off exponentially after it."""
        xs = [3.0 * self.spread * i / 100 for i in range(1, 101)]
        ys = [1.0 if x <= self.min_dist else math.exp(-(x - self.min_dist) / self.spread) for x in xs]
        error = lambda p: sum((1.0 / (1.0 + math.exp(p[0]) * x ** (2 * math.exp(p[1]))) - y) ** 2 for x, y in zip(xs, ys))
        p, step = [0.0, 0.0], 0.5
        best = error(p)
        while step > 1e-5:
            for q in ([p[0] + step, p[1]], [p[0] - step, p[1]], [p[0], p[1] + step], [p[0], p[1] - step]):
                e = error(q)
                if e < best:
                    best, p = e, q
                    break
            else:
                step /= 2
        return math.exp(p[0]), math.exp(p[1])

    @staticmethod
    def _strength(d):
        """Membership of the neighbours at the sorted distances d: the nearest counts fully, together they weigh log2(k)."""
        rho, goal, lo, hi, s = next((v for v in d if v > 0), 0.0), math.log2(max(len(d), 2)), 0.0, float('inf'), 1.0
        for _ in range(64):
            t = sum(math.exp(-max(0.0, v - rho) / s) for v in d)
            if abs(t - goal) < 1e-5:
                break
            if t > goal:
                hi = s
                s = (lo + hi) / 2
            else:
                lo = s
                s = s * 2 if hi == float('inf') else (lo + hi) / 2
        s = max(s, 1e-3 * sum(d) / len(d), 1e-12)
        return [math.exp(-max(0.0, v - rho) / s) for v in d]

    def fit_transform(self, X, y=None) -> List[List[float]]:
        import vectorphile as vp
        if self.metric != 'euclidean':
            raise ValueError(f"metric must be 'euclidean', got {self.metric!r}")
        X = _points(X)
        n, k = X.shape[0], _k(self.n_neighbors, X.shape[0])
        rng = random.Random(self.random_state)
        with vp.no_grad():
            d, near = _nearest(_sq(X), k)
            G = [[0.0] * n for _ in range(n)]
            for i, (r, js) in enumerate(zip(d.sqrt().tolist(), near.tolist())):
                for j, v in zip(js, self._strength(r)):
                    G[i][int(j)] = v
            G = vp.tensor(G, dtype=vp.float64)
            G = G + G.T - G * G.T
            start = SpectralEmbedding(self.n_components, affinity='precomputed').fit_transform(G)
            wide = [max(abs(r[c]) for r in start) or 1.0 for c in range(len(start[0]))]
            Y = vp.tensor([[10.0 * v / w + rng.gauss(0, 1e-2) for v, w in zip(r, wide)] for r in start])
            P, off, (a, b) = G.float(), 1.0 - vp.eye(n), self._curve()
            push = off * P.sum(1, keepdim=True) * (self.negative_sample_rate / n)
            push = 0.5 * (push + push.T)
            m, v = vp.zeros_like(Y), vp.zeros_like(Y)
            for it in range(1, self.n_epochs + 1):
                D = _sq(Y) + 1e-3
                f = a * D ** b
                W = 2.0 * b * (P * f - push) / (D * (1.0 + f))
                g = W.sum(1, keepdim=True) * Y - W @ Y
                m, v = 0.9 * m + 0.1 * g, 0.99 * v + 0.01 * g * g
                rate = 0.4 * self.learning_rate * (1.0 - (it - 1) / self.n_epochs)
                Y = Y - rate * (m / (1.0 - 0.9 ** it)) / ((v / (1.0 - 0.99 ** it)).sqrt() + 1e-6)
            Y = Y - Y.mean(0, keepdim=True)
        self._X, self.embedding_ = X, Y.tolist()
        return self.embedding_

    def transform(self, X) -> List[List[float]]:
        """New points go between their nearest known neighbours; the map itself stays as it is."""
        import vectorphile as vp
        if self.embedding_ is None:
            raise ValueError('call fit before transform')
        with vp.no_grad():
            rows = X.tolist() if hasattr(X, 'tolist') else X
            A = vp.tensor([[float(v) for v in r] for r in rows], dtype=vp.float64)
            d, near = _nearest(_sq(A, self._X), min(self.n_neighbors, self._X.shape[0]), own=False)
        out = []
        for r, js in zip(d.sqrt().tolist(), near.tolist()):
            w = [1.0 / v ** 2 if v > 1e-9 else 1e18 for v in r]
            out.append([sum(q * self.embedding_[int(j)][c] for q, j in zip(w, js)) / sum(w) for c in range(self.n_components)])
        return out


__all__ = ['TSNE', 'MDS', 'Isomap', 'LocallyLinearEmbedding', 'SpectralEmbedding', 'UMAP']
