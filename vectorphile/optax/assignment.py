"""The assignment problem"""
from __future__ import annotations

from vectorphile import numpy as np

__all__ = ['hungarian_algorithm']


def hungarian_algorithm(cost_matrix):
    """The cheapest one-to-one matching of rows to columns of a cost matrix.

    Returns ``(row_indices, column_indices)``, rows in increasing order; with more
    rows than columns (or the reverse) only the smaller side is fully matched.
    """
    cost = np.asarray(cost_matrix, dtype='float64')
    if cost.ndim != 2: raise ValueError('The cost matrix must have two dimensions, got shape %s' % (cost.shape,))
    transposed = cost.shape[0] > cost.shape[1]
    if transposed: cost = cost.T
    n, m = cost.shape
    if n == 0 or m == 0:
        return np.zeros((0,), dtype='int32'), np.zeros((0,), dtype='int32')
    a = cost.tolist()
    inf = float('inf')
    u = [0.0] * (n + 1); v = [0.0] * (m + 1)
    match = [0] * (m + 1); way = [0] * (m + 1)
    for i in range(1, n + 1):
        match[0] = i
        j0 = 0
        minv = [inf] * (m + 1)
        used = [False] * (m + 1)
        while True:
            used[j0] = True
            i0 = match[j0]; delta = inf; j1 = 0
            row = a[i0 - 1]; ui = u[i0]
            for j in range(1, m + 1):
                if not used[j]:
                    cur = row[j - 1] - ui - v[j]
                    if cur < minv[j]: minv[j] = cur; way[j] = j0
                    if minv[j] < delta: delta = minv[j]; j1 = j
            for j in range(m + 1):
                if used[j]: u[match[j]] += delta; v[j] -= delta
                else: minv[j] -= delta
            j0 = j1
            if match[j0] == 0: break
        while True:
            j1 = way[j0]
            match[j0] = match[j1]
            j0 = j1
            if j0 == 0: break
    pairs = sorted((match[j] - 1, j - 1) for j in range(1, m + 1) if match[j] != 0)
    if transposed: pairs = sorted((c, r) for r, c in pairs)
    return np.asarray([p[0] for p in pairs], dtype='int32'), np.asarray([p[1] for p in pairs], dtype='int32')
