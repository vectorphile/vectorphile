"""Activation layers. The functions and their gradients are in vectorphile/core/unary.py."""
from vectorphile.nn.module import Module
from vectorphile.core.tensor import Tensor
from vectorphile.nn import functional as F


class ReLU(Module):
    def __init__(self, inplace=False):
        super().__init__()
        self.inplace = inplace

    def forward(self, x: Tensor) -> Tensor:
        return x.relu()

    def __repr__(self): return 'ReLU()'


class ReLU6(Module):
    def __init__(self, inplace=False):
        super().__init__()
        self.inplace = inplace

    def forward(self, x: Tensor) -> Tensor:
        return F.relu6(x)

    def __repr__(self): return 'ReLU6()'


class LeakyReLU(Module):
    def __init__(self, negative_slope=0.01, inplace=False):
        super().__init__()
        self.negative_slope = negative_slope
        self.inplace = inplace

    def forward(self, x: Tensor) -> Tensor:
        return F.leaky_relu(x, self.negative_slope)

    def __repr__(self): return f'LeakyReLU(negative_slope={self.negative_slope})'


class ELU(Module):
    def __init__(self, alpha=1.0, inplace=False):
        super().__init__()
        self.alpha = alpha
        self.inplace = inplace

    def forward(self, x: Tensor) -> Tensor:
        return F.elu(x, self.alpha)

    def __repr__(self): return f'ELU(alpha={self.alpha})'


class SELU(Module):
    def __init__(self, inplace=False):
        super().__init__()
        self.inplace = inplace

    def forward(self, x: Tensor) -> Tensor:
        return F.selu(x)

    def __repr__(self): return 'SELU()'


class CELU(Module):
    def __init__(self, alpha=1.0, inplace=False):
        super().__init__()
        self.alpha = alpha
        self.inplace = inplace

    def forward(self, x: Tensor) -> Tensor:
        return F.celu(x, self.alpha)

    def __repr__(self): return f'CELU(alpha={self.alpha})'


class GELU(Module):
    def __init__(self, approximate='none'):
        super().__init__()
        self.approximate = approximate

    def forward(self, x: Tensor) -> Tensor:
        return F.gelu(x, self.approximate)

    def __repr__(self): return f'GELU(approximate={self.approximate})'


class Sigmoid(Module):
    def forward(self, x: Tensor) -> Tensor:
        return x.sigmoid()

    def __repr__(self): return 'Sigmoid()'


class Tanh(Module):
    def forward(self, x: Tensor) -> Tensor:
        return x.tanh()

    def __repr__(self): return 'Tanh()'


class SiLU(Module):
    def __init__(self, inplace=False):
        super().__init__()
        self.inplace = inplace

    def forward(self, x: Tensor) -> Tensor:
        return F.silu(x)

    def __repr__(self): return 'SiLU()'


class Mish(Module):
    def __init__(self, inplace=False):
        super().__init__()
        self.inplace = inplace

    def forward(self, x: Tensor) -> Tensor:
        return F.mish(x)

    def __repr__(self): return 'Mish()'


class Hardswish(Module):
    def __init__(self, inplace=False):
        super().__init__()
        self.inplace = inplace

    def forward(self, x: Tensor) -> Tensor:
        return F.hardswish(x)

    def __repr__(self): return 'Hardswish()'


class Hardsigmoid(Module):
    def __init__(self, inplace=False):
        super().__init__()
        self.inplace = inplace

    def forward(self, x: Tensor) -> Tensor:
        return F.hardsigmoid(x)

    def __repr__(self): return 'Hardsigmoid()'


class Hardtanh(Module):
    def __init__(self, min_val=-1.0, max_val=1.0, inplace=False):
        super().__init__()
        self.min_val = min_val
        self.max_val = max_val
        self.inplace = inplace

    def forward(self, x: Tensor) -> Tensor:
        return F.hardtanh(x, self.min_val, self.max_val)

    def __repr__(self): return f'Hardtanh(min_val={self.min_val}, max_val={self.max_val})'


class Softplus(Module):
    def __init__(self, beta=1.0, threshold=20.0):
        super().__init__()
        self.beta = beta
        self.threshold = threshold

    def forward(self, x: Tensor) -> Tensor:
        return F.softplus(x, self.beta, self.threshold)

    def __repr__(self): return f'Softplus(beta={self.beta}, threshold={self.threshold})'


class Softsign(Module):
    def forward(self, x: Tensor) -> Tensor:
        return F.softsign(x)

    def __repr__(self): return 'Softsign()'


class Tanhshrink(Module):
    def forward(self, x: Tensor) -> Tensor:
        return F.tanhshrink(x)

    def __repr__(self): return 'Tanhshrink()'


class LogSigmoid(Module):
    def forward(self, x: Tensor) -> Tensor:
        return F.logsigmoid(x)

    def __repr__(self): return 'LogSigmoid()'


class Softshrink(Module):
    def __init__(self, lambd=0.5):
        super().__init__()
        self.lambd = lambd

    def forward(self, x: Tensor) -> Tensor:
        return F.softshrink(x, self.lambd)

    def __repr__(self): return f'Softshrink(lambd={self.lambd})'


class Hardshrink(Module):
    def __init__(self, lambd=0.5):
        super().__init__()
        self.lambd = lambd

    def forward(self, x: Tensor) -> Tensor:
        return F.hardshrink(x, self.lambd)

    def __repr__(self): return f'Hardshrink(lambd={self.lambd})'


class Threshold(Module):
    def __init__(self, threshold, value, inplace=False):
        super().__init__()
        self.threshold = threshold
        self.value = value
        self.inplace = inplace

    def forward(self, x: Tensor) -> Tensor:
        return F.threshold(x, self.threshold, self.value)

    def __repr__(self): return f'Threshold(threshold={self.threshold}, value={self.value})'


class GLU(Module):
    def __init__(self, dim=-1):
        super().__init__()
        self.dim = dim

    def forward(self, x: Tensor) -> Tensor:
        return F.glu(x, self.dim)

    def __repr__(self): return f'GLU(dim={self.dim})'


class Swish(Module):
    """x * sigmoid(beta * x)"""
    def __init__(self, beta=1.0):
        super().__init__()
        self.beta = beta

    def forward(self, x: Tensor) -> Tensor:
        return x * (x * self.beta).sigmoid() if self.beta != 1.0 else F.silu(x)

    def __repr__(self): return f'Swish(beta={self.beta})'


class Softmax(Module):
    def __init__(self, dim=-1):
        super().__init__()
        self.dim = dim

    def forward(self, x: Tensor) -> Tensor:
        return F.softmax(x, self.dim)

    def __repr__(self): return f'Softmax(dim={self.dim})'


class LogSoftmax(Module):
    def __init__(self, dim=-1):
        super().__init__()
        self.dim = dim

    def forward(self, x: Tensor) -> Tensor:
        return F.log_softmax(x, self.dim)

    def __repr__(self): return f'LogSoftmax(dim={self.dim})'


class Softmin(Module):
    def __init__(self, dim=-1):
        super().__init__()
        self.dim = dim

    def forward(self, x: Tensor) -> Tensor:
        return F.softmin(x, self.dim)

    def __repr__(self): return f'Softmin(dim={self.dim})'


class Softmax2d(Module):
    """Softmax over the channels of (N, C, H, W) input"""
    def forward(self, x: Tensor) -> Tensor:
        return F.softmax2d(x)

    def __repr__(self): return 'Softmax2d()'


class PReLU(Module):
    """x where x > 0, weight * x elsewhere, with a learned weight (one, or one per channel)."""
    def __init__(self, num_parameters=1, init=0.25):
        super().__init__()
        from vectorphile._core.ndarray import full
        self.num_parameters = num_parameters
        self.weight = Tensor(full((num_parameters,), init, dtype='float32'), requires_grad=True)

    def forward(self, x: Tensor) -> Tensor:
        return F.prelu(x, self.weight)

    def __repr__(self): return f'PReLU(num_parameters={self.num_parameters})'


class Identity(Module):
    """Returns its input unchanged; accepts and ignores any arguments."""
    def __init__(self, *args, **kwargs):
        super().__init__()

    def forward(self, x: Tensor) -> Tensor:
        return x

    def __repr__(self): return 'Identity()'
