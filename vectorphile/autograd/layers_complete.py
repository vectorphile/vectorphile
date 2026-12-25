"""Convolution, pooling and normalisation under the names this module had while it patched them in; see vectorphile.nn.functional."""
from vectorphile.nn.functional import (adaptive_avg_pool1d, adaptive_avg_pool2d, avg_pool2d, batch_norm, conv1d, conv2d, group_norm, max_pool2d, rms_norm)  # noqa: F401


def install():
    """Nothing to do: the layers are differentiable as they are."""
