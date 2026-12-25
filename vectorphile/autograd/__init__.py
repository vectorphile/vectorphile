"""Automatic differentiation: the backward pass, gradient modes, custom functions and derivatives of functions."""
from vectorphile.autograd.engine import (
    backward, no_grad, enable_grad, set_grad_enabled, inference_mode, is_grad_enabled, Function,
    AddBackward, SubBackward, MulBackward, DivBackward, MatMulBackward,
    ExpBackward, LogBackward, SqrtBackward, SumBackward, MeanBackward,
    ReLUBackward, SigmoidBackward, TanhBackward,
    SinBackward, CosBackward,
)
from vectorphile.autograd.functional import (
    grad, jacobian, hessian, vmap, checkpoint,
    zeros, ones, randn, cat, stack, gradcheck, grad_and_value,
    hessian_vector_product, hvp, jvp, vjp, grad_and_hessian,
    DualNumber, jvp_exact,
    checkpoint_sequential, GradientCheckpointWrapper,
)
from vectorphile.autograd.sparse import SparseTensor, sparse_mm, sparse_embedding_lookup

__all__ = [
    'backward', 'no_grad', 'enable_grad', 'set_grad_enabled', 'inference_mode', 'is_grad_enabled', 'Function',
    'AddBackward', 'SubBackward', 'MulBackward', 'DivBackward', 'MatMulBackward',
    'ExpBackward', 'LogBackward', 'SqrtBackward', 'SumBackward', 'MeanBackward',
    'ReLUBackward', 'SigmoidBackward', 'TanhBackward', 'SinBackward', 'CosBackward',
    'grad', 'jacobian', 'hessian', 'vmap', 'checkpoint', 'gradcheck', 'grad_and_value',
    'hessian_vector_product', 'hvp', 'jvp', 'vjp', 'grad_and_hessian',
    'zeros', 'ones', 'randn', 'cat', 'stack',
    'DualNumber', 'jvp_exact',
    'checkpoint_sequential', 'GradientCheckpointWrapper',
    'SparseTensor', 'sparse_mm', 'sparse_embedding_lookup',
]
