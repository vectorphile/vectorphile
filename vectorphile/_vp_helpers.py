"""Functions on arrays under the names that older modules import from here with `*`. New code uses vectorphile._core.ops."""
from __future__ import annotations
import itertools as _itertools
import math as _math
import operator as _operator

from vectorphile._core import ops as _O, rng as _rng
from vectorphile._core.ndarray import (NDArray, _binary_op, _broadcast_shapes, _c_strides, _elementwise_binary, _elementwise_unary, _prod, arange as _nd_arange,  # noqa: F401
                                       array as _nd_array, empty as _nd_empty, eye as _nd_eye, full as _nd_full, linspace as _nd_linspace, ones as _nd_ones, zeros as _nd_zeros)
from vectorphile._core.ops import (abs as _nd_abs_fn, argsort as _nd_argsort_fn, bincount as _nd_bincount_fn, broadcast_to as _nd_broadcast_to_fn, ceil as _math_ceil, clip as _nd_clip_fn,  # noqa: F401
                                   concatenate as _nd_concatenate_fn, cos as _math_cos, cumprod as _nd_cumprod_fn, cumsum as _nd_cumsum_fn, diag as _nd_diag_fn, diff as _nd_diff_fn, dot as _nd_dot_fn,
                                   einsum as _nd_einsum_fn, erf as _math_erf, exp as _math_exp, flip as _nd_flip_fn, floor as _math_floor, gradient as _nd_gradient_fn, histogram as _nd_histogram_fn,
                                   isinf as _nd_isinf_fn, isnan as _nd_isnan_fn, log as _math_log, log10 as _math_log10, log1p as _nd_log1p, log2 as _math_log2, matmul as _nd_matmul_fn, max as _nd_max_fn,
                                   maximum as _nd_maximum_fn, mean as _nd_mean_fn, min as _nd_min_fn, minimum as _nd_minimum_fn, moveaxis as _nd_moveaxis_fn, nonzero as _nd_nonzero_fn, norm as _nd_norm_fn,
                                   outer as _nd_outer_fn, pad as _nd_pad_fn, power as _nd_power_fn, prod as _nd_prod_fn, rand as _nd_rand_fn, randint as _nd_randint_fn, randn as _nd_randn_fn,
                                   reshape as _nd_reshape_fn, roll as _nd_roll_fn, searchsorted as _nd_searchsorted_fn, sign as _nd_sign_fn, sin as _math_sin, sort as _nd_sort_fn, split as _nd_split_fn,
                                   sqrt as _math_sqrt, stack as _nd_stack_fn, std as _nd_std_fn, sum as _nd_sum_fn, swapaxes as _nd_swapaxes_fn, tan as _math_tan, tanh as _math_tanh, tile as _nd_tile_fn,
                                   transpose as _nd_transpose_fn, tril as _nd_tril_fn, triu as _nd_triu_fn, var as _nd_var_fn, where as _nd_where_fn)

manual_seed = _rng.seed


def _to_nd(x) -> NDArray: return _O.as_array(x)
def _nd_zeros_like(a, dtype=None): a = _O.as_array(a); return _nd_zeros(a.shape, dtype or a.dtype)
def _nd_ones_like(a, dtype=None): a = _O.as_array(a); return _nd_ones(a.shape, dtype or a.dtype)
def _nd_full_like(a, fill_value, dtype=None): a = _O.as_array(a); return _nd_full(a.shape, fill_value, dtype or a.dtype)
def _nd_round_fn(a, decimals=0): return _O.as_array(a).round(decimals)
def _nd_squeeze_fn(a, axis=None): return _O.as_array(a).squeeze(axis)
def _nd_expand_dims_fn(a, axis): return _O.as_array(a).unsqueeze(axis)
def _nd_uniform_fn(low=0.0, high=1.0, size=None): return _rng.uniform(low, high, (1,) if size is None else size)
def _nd_normal_fn(loc=0.0, scale=1.0, size=None): return _rng.normal(loc, scale, (1,) if size is None else size)


class _vp_random:
    """The random functions in one place, as numpy.random"""
    rand, randn, randint, uniform, normal, seed, permutation = map(staticmethod, (_nd_rand_fn, _nd_randn_fn, _nd_randint_fn, _nd_uniform_fn, _nd_normal_fn, manual_seed, _rng.permutation))


__all__ = [_n for _n in dir() if not _n.startswith('__')]
