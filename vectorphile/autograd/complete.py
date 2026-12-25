"""Differentiable operations under the names this module had while it patched them in. All are those of vectorphile.core.ops and
vectorphile.nn.functional."""
from vectorphile.core.ops import (abs, cat, chunk, clamp, clamp as t_clamp, exp, exp as t_exp, expand as t_expand, flatten as t_flatten, getitem as t_getitem,  # noqa: F401, A004
                                  log as t_log, log_softmax, masked_fill as t_masked_fill, matmul as t_matmul, mean as t_mean, permute as t_permute, pow as t_pow,
                                  reshape as t_reshape, softmax, split as t_split, sqrt as t_sqrt, squeeze as t_squeeze, stack, sum as t_sum, transpose as t_transpose,
                                  unsqueeze as t_unsqueeze, where)
from vectorphile.core.ops import abs as t_abs  # noqa: F401
from vectorphile.nn.functional import cross_entropy, dropout, embedding, gelu, l1_loss, layer_norm, linear, mse_loss, nll_loss, silu  # noqa: F401


def install(vp_module=None):
    """Nothing to do: the operations are differentiable as they are."""
