"""vectorphile.linear_model: linear models for regression and classification (scikit-learn compatible).

Everything lives in vectorphile.ml.linear_model and runs on vectorphile's native solvers.
"""
from typing import List

from vectorphile.ml.linear_model import (  # noqa: F401
    LinearRegression, Ridge, RidgeClassifier, Lasso, ElasticNet, LogisticRegression,
    SGDClassifier, SGDRegressor, Perceptron, PassiveAggressiveClassifier, PassiveAggressiveRegressor,
    BayesianRidge, ARDRegression, HuberRegressor, RANSACRegressor, TheilSenRegressor,
)


def _inv_sym(A: List[List[float]]) -> List[List[float]]:
    """Invert symmetric positive definite matrix via Cholesky."""
    n = len(A)
    # Cholesky L s.t. A = L L^T
    L = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = sum(L[i][k] * L[j][k] for k in range(j))
            if i == j:
                val = A[i][i] - s
                L[i][j] = math.sqrt(max(val, 1e-15))
            else:
                L[i][j] = (A[i][j] - s) / (L[j][j] + 1e-15)
    # Invert L
    Li = [[0.0] * n for _ in range(n)]
    for i in range(n):
        Li[i][i] = 1.0 / (L[i][i] + 1e-15)
        for j in range(i):
            Li[i][j] = -sum(L[i][k] * Li[k][j] for k in range(j, i)) / (L[i][i] + 1e-15)
    # A^{-1} = Li^T @ Li
    return _mat_mat(_transpose(Li), Li)



__all__ = [
    'LinearRegression', 'Ridge', 'RidgeClassifier', 'Lasso', 'ElasticNet', 'LogisticRegression',
    'BayesianRidge', 'ARDRegression', 'HuberRegressor',
    'Perceptron', 'SGDClassifier', 'SGDRegressor',
    'PassiveAggressiveClassifier', 'PassiveAggressiveRegressor',
    'RANSACRegressor', 'TheilSenRegressor',
]
