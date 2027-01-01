"""Sparse tensors in the style of torch.sparse"""
from __future__ import annotations
import math
from typing import List, Optional, Tuple
from vectorphile.core.tensor import Tensor



def coo_tensor(indices, values, size, dtype=None):
    """Create a sparse COO tensor (like torch.sparse_coo_tensor)."""
    return SparseCOOTensor(indices, values, size, dtype=dtype)


class SparseCOOTensor:
    """N-dimensional sparse COO tensor."""

    def __init__(self, indices, values, size, dtype=None):
        if hasattr(indices, "tolist"):
            idx = indices.tolist()
        elif hasattr(indices, "_data"):
            idx = indices._data.tolist()
        else:
            idx = [list(r) for r in indices]
        if hasattr(values, "tolist"):
            vals = values.tolist()
        elif hasattr(values, "_data"):
            vals = values._data.tolist()
        else:
            vals = list(values)
        self.indices_data = idx
        self.values_data = vals
        self.size = tuple(size)
        self.dtype = dtype or "float32"
        self.is_sparse = True

    def to_dense(self):
        from vectorphile._core.ndarray import array as _nd
        total = 1
        for s in self.size:
            total *= s
        flat = [0.0] * total
        ndim = len(self.indices_data)
        nnz = len(self.values_data)
        for i in range(nnz):
            coords = [self.indices_data[d][i] for d in range(ndim)]
            lin = 0
            for d, c in enumerate(coords):
                stride = 1
                for d2 in range(d + 1, ndim):
                    stride *= self.size[d2]
                lin += c * stride
            flat[lin] = float(self.values_data[i])
        nd = _nd(flat, dtype=self.dtype)
        if len(self.size) > 1:
            nd = nd.reshape(self.size)
        from vectorphile.core.tensor import Tensor
        return Tensor(nd)

    def coalesce(self):
        from collections import defaultdict
        ndim = len(self.indices_data)
        nnz = len(self.values_data)
        accum = defaultdict(float)
        for i in range(nnz):
            key = tuple(self.indices_data[d][i] for d in range(ndim))
            accum[key] += float(self.values_data[i])
        new_idx = [[] for _ in range(ndim)]
        new_vals = []
        for key, val in accum.items():
            for d, c in enumerate(key):
                new_idx[d].append(c)
            new_vals.append(val)
        return SparseCOOTensor(new_idx, new_vals, self.size, dtype=self.dtype)

    @property
    def nnz(self):
        return len(self.values_data)

    @property
    def shape(self):
        return self.size

    def __repr__(self):
        return f"SparseCOOTensor(size={self.size}, nnz={self.nnz}, dtype={self.dtype})"
