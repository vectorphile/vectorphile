"""Sparse matrices in coordinate form, and products and lookups with gradients."""
from __future__ import annotations
from typing import List, Tuple

from vectorphile._core.ndarray import array as _array, zeros as _zeros
from vectorphile.core import ops as _o
from vectorphile.core.engine import wrap
from vectorphile.core.tensor import Tensor


class SparseTensor:
    """The elements of a tensor that are not zero: `indices`, a list of (row, column, ...), `values`, a list of numbers, and the shape."""

    def __init__(self, indices: List[Tuple[int, ...]], values: List[float], shape: Tuple[int, ...], requires_grad: bool = False):
        self.indices, self.values, self.shape = [tuple(int(k) for k in i) for i in indices], [float(v) for v in values], tuple(shape)
        self.requires_grad, self.grad = requires_grad, None
        if len(self.indices) != len(self.values): raise ValueError(f"{len(self.indices)} positions but {len(self.values)} values")

    def _at(self): return tuple(_array([i[k] for i in self.indices], 'int64') for k in range(len(self.shape)))

    def to_dense(self) -> Tensor:
        """The whole tensor. Values at the same place are added up."""
        r = wrap(_zeros(self.shape))
        if self.values: r = _o.index_put(r, tuple(wrap(i) for i in self._at()), wrap(_array(self.values)), accumulate=True)
        return r.requires_grad_(self.requires_grad)

    @classmethod
    def from_dense(cls, tensor: Tensor, threshold: float = 0.0, requires_grad: bool = False) -> 'SparseTensor':
        """The elements of a tensor whose size is above the threshold"""
        d = _o._nd(tensor); at = [i.tolist() for i in (abs(d) > threshold).nonzero()]
        return cls(list(zip(*at)), d[abs(d) > threshold].tolist(), d.shape, requires_grad)

    def nnz(self) -> int: return len(self.values)

    def density(self) -> float:
        n = 1
        for s in self.shape: n *= s
        return self.nnz() / max(1, n)

    def coalesce(self) -> 'SparseTensor':
        """The same matrix with every position once, in order"""
        d = {}
        for i, v in zip(self.indices, self.values): d[i] = d.get(i, 0.0) + v
        k = sorted(d); return SparseTensor(k, [d[i] for i in k], self.shape, self.requires_grad)

    def __add__(self, other: 'SparseTensor') -> 'SparseTensor':
        if self.shape != other.shape: raise ValueError(f"shapes {self.shape} and {other.shape} differ")
        return SparseTensor(self.indices + other.indices, self.values + other.values, self.shape).coalesce()

    def __mul__(self, scalar: float) -> 'SparseTensor': return SparseTensor(self.indices, [v * scalar for v in self.values], self.shape, self.requires_grad)
    __rmul__ = __mul__
    def __matmul__(self, dense: Tensor) -> Tensor: return sparse_mm(self, dense)
    def __repr__(self) -> str: return f'SparseTensor(shape={self.shape}, nnz={self.nnz()}, density={self.density():.4f}, requires_grad={self.requires_grad})'


def sparse_mm(sparse: SparseTensor, dense: Tensor) -> Tensor:
    """The product of a sparse (M, K) and a dense (K, N) matrix or (K,) vector; the gradient flows into the dense one."""
    M, K = sparse.shape
    if dense.shape[0] != K: raise ValueError(f"sparse_mm: shapes {sparse.shape} and {tuple(dense.shape)} do not fit")
    rows, cols = sparse._at(); v = wrap(_array(sparse.values, dense.dtype).reshape((-1,) + (1,) * (dense.ndim - 1)))
    return wrap(_zeros((M,) + tuple(dense.shape[1:]), dense.dtype)).index_add(0, wrap(rows), dense.index_select(0, wrap(cols)) * v)


def sparse_embedding_lookup(weight: Tensor, indices: List[int]) -> Tensor:
    """The rows of weight with these numbers; only these rows get a gradient."""
    if weight.ndim != 2: raise ValueError("sparse_embedding_lookup: weight must be a matrix")
    n = weight.shape[0]; return weight.index_select(0, [int(i) % n for i in indices])


if not hasattr(Tensor, 'to_sparse'): Tensor.to_sparse = lambda self, threshold=0.0: SparseTensor.from_dense(self, threshold, self.requires_grad)

__all__ = ['SparseTensor', 'sparse_mm', 'sparse_embedding_lookup']
