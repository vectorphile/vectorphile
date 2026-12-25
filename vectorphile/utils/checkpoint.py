"""Gradient checkpointing with the interface of torch.utils.checkpoint: less memory for one more forward pass.

    from vectorphile.utils.checkpoint import checkpoint, checkpoint_sequential
    y = checkpoint(block, x)
    y = checkpoint_sequential(blocks, 6, x)
"""
from vectorphile.autograd.functional import checkpoint, checkpoint_sequential

__all__ = ['checkpoint', 'checkpoint_sequential']
