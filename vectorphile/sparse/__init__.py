"""Sparse arrays and matrices with SciPy's API, computed natively (_vp_spm).

    csr_array, csc_array, coo_array, bsr_array, dia_array, lil_array, dok_array      and the same as ..._matrix
    linalg                    solvers, LU, eigenvalues, singular values, matrix functions
    csgraph                   shortest paths, components, spanning trees, flows, matchings

coo_tensor and SparseCOOTensor are PyTorch's sparse tensors."""
from __future__ import annotations
import importlib as _il

from vectorphile.sparse._base import *                                                     # noqa: F401,F403
from vectorphile.sparse._base import (SparseEfficiencyWarning, SparseWarning, bsr_array, bsr_matrix, coo_array, coo_matrix, csc_array, csc_matrix, csr_array, csr_matrix, dia_array, dia_matrix,
                                      dok_array, dok_matrix, issparse, isspmatrix, isspmatrix_bsr, isspmatrix_coo, isspmatrix_csc, isspmatrix_csr, isspmatrix_dia, isspmatrix_dok,
                                      isspmatrix_lil, lil_array, lil_matrix, sparray, spmatrix)
from vectorphile.sparse._build import (block_array, block_diag, bmat, diags, diags_array, expand_dims, eye, eye_array, find, get_index_dtype, hstack, identity, kron, kronsum, load_npz, matrix_transpose,
                                       permute_dims, rand, random, random_array, safely_cast_index_arrays, save_npz, spdiags, swapaxes, tril, triu, vstack)
from vectorphile.sparse._tensor import SparseCOOTensor, coo_tensor

__all__ = [n for n in dir() if n[0] != '_' and n not in ('annotations', 'np', 'operator', 'warnings', 'NDArray', 'is_tensor')]


def __getattr__(name):
    if name in ('linalg', 'csgraph'): m = _il.import_module('vectorphile.sparse.' + name); globals()[name] = m; return m
    raise AttributeError(f"module 'vectorphile.sparse' has no attribute {name!r}")
