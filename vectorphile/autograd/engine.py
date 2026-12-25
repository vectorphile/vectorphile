"""The engine of vectorphile.core.engine under its older name, with the classes that once recorded each operation."""
from vectorphile.core import engine as _E, ops as _o
from vectorphile.core.engine import (Function, FunctionCtx, Node, backward, enable_grad, grad, grad_mode, inference_mode, is_grad_enabled, no_grad, record,  # noqa: F401
                                     record_many, set_grad_enabled, wrap)


def _old(name, f, count):
    """The class for operation f: made from its tensors (count of them) and options, with backward(gradient) for the gradients of the tensors."""
    def __init__(self, *args, **options): self.inputs, self.rest, self.options = args[:count], args[count:], options

    def backward(self, gradient):
        with enable_grad(): xs = [x.detach().requires_grad_() for x in self.inputs]; y = f(*xs, *self.rest, **self.options)
        return list(grad(y, xs, gradient))
    return type(name, (Function,), {'__init__': __init__, 'backward': backward, '__doc__': f"What {f.__name__} passes back."})


AddBackward, SubBackward = _old('AddBackward', _o.add, 2), _old('SubBackward', _o.sub, 2)
MulBackward, DivBackward = _old('MulBackward', _o.mul, 2), _old('DivBackward', _o.div, 2)
MatMulBackward = _old('MatMulBackward', _o.matmul, 2)
SumBackward, MeanBackward = _old('SumBackward', _o.sum, 1), _old('MeanBackward', _o.mean, 1)
LogBackward, ReLUBackward = _old('LogBackward', _o.log, 1), _old('ReLUBackward', _o.relu, 1)
SinBackward, CosBackward = _old('SinBackward', _o.sin, 1), _old('CosBackward', _o.cos, 1)
# these also got the result of the operation
ExpBackward = _old('ExpBackward', lambda x, *_: _o.exp(x), 1)
SqrtBackward = _old('SqrtBackward', lambda x, *_: _o.sqrt(x), 1)
SigmoidBackward = _old('SigmoidBackward', lambda x, *_: _o.sigmoid(x), 1)
TanhBackward = _old('TanhBackward', lambda x, *_: _o.tanh(x), 1)
