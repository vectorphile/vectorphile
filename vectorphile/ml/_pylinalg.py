"""Small pure-Python linear algebra on lists of rows (used by the manifold learners)."""
import math
import random as _random


def _col(X, j):
    return [X[i][j] for i in range(len(X))]


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _mat_mul(A, B):
    n, k = len(A), len(A[0])
    m = len(B[0])
    C = [[0.0] * m for _ in range(n)]
    for i in range(n):
        for l in range(k):
            if A[i][l] == 0.0:
                continue
            for j in range(m):
                C[i][j] += A[i][l] * B[l][j]
    return C


def _transpose(A):
    n, m = len(A), len(A[0])
    return [[A[i][j] for i in range(n)] for j in range(m)]


def _norm(v):
    return math.sqrt(sum(x ** 2 for x in v))


def _normalize(v):
    n = _norm(v)
    return [x / (n + 1e-15) for x in v]


def _mean_center(X):
    n, p = len(X), len(X[0])
    mu = [sum(_col(X, j)) / n for j in range(p)]
    return [[X[i][j] - mu[j] for j in range(p)] for i in range(n)], mu


def _power_iter_top_k(C, k, n_iter=200, seed=42):
    """Approximate top-k eigenvectors of symmetric matrix C via deflation + power iteration."""
    p = len(C)
    rng = _random.Random(seed)
    eigenvecs = []
    eigenvals = []
    # Working copy of C (deflated)
    Cd = [row[:] for row in C]
    for _ in range(k):
        # Random init
        v = _normalize([rng.gauss(0, 1) for _ in range(p)])
        for _ in range(n_iter):
            # v <- Cd @ v
            new_v = [sum(Cd[i][j] * v[j] for j in range(p)) for i in range(p)]
            lam = _norm(new_v)
            if lam < 1e-15:
                break
            v = [x / lam for x in new_v]
        lam = sum(sum(Cd[i][j] * v[j] for j in range(p)) * v[i] for i in range(p))
        eigenvecs.append(v)
        eigenvals.append(lam)
        # Deflate: Cd -= lam * v @ v^T
        for i in range(p):
            for j in range(p):
                Cd[i][j] -= lam * v[i] * v[j]
    return eigenvals, eigenvecs


