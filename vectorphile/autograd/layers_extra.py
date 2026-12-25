"""Transposed convolution and adaptive pooling under the names this module had while it patched them in; see vectorphile.nn.functional."""
from vectorphile.nn.functional import adaptive_max_pool2d, conv_transpose2d, instance_norm  # noqa: F401


def install():
    """Nothing to do: the layers are differentiable as they are."""
