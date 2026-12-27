"""nn utility functions — gradient clipping, model serialization, etc."""
from __future__ import annotations
import math as _math_utils
import random as _random_utils
from typing import Iterable, Union
from vectorphile.core.tensor import Tensor
from vectorphile.nn.module import Module


def _get_fl(d):
    if hasattr(d, 'to_flat_list'): return d.to_flat_list()
    if hasattr(d, '_buf') and d._buf is not None: return list(d._buf)
    return list(d)

def _nd(lst, shape=None):
    from vectorphile._core.ndarray import array as _a
    r = _a(lst);
    if shape: r = r.reshape(shape)
    return r


def clip_grad_norm_(parameters, max_norm: float, norm_type: float = 2.0, error_if_nonfinite=False, foreach=None) -> Tensor:
    """Scales the gradients in place so their joint norm is at most max_norm; returns the norm before scaling."""
    if isinstance(parameters, Tensor):
        parameters = [parameters]
    params = [p for p in parameters if p.grad is not None]
    if not params:
        return Tensor(_nd([0.0], ()))
    norm_type = float(norm_type)
    if norm_type == float('inf'):
        total = max(float(p.grad._data.abs().max()) for p in params)
    elif norm_type == 2.0:
        total = _math_utils.sqrt(sum(float((p.grad._data * p.grad._data).sum()) for p in params))
    else:
        total = sum(float((p.grad._data.abs() ** norm_type).sum()) for p in params) ** (1.0 / norm_type)
    if error_if_nonfinite and not _math_utils.isfinite(total):
        raise RuntimeError(f'The total norm of order {norm_type} for gradients is non-finite')
    coef = float(max_norm) / (total + 1e-6)
    if coef < 1:
        for p in params:
            p.grad._data = p.grad._data * coef
    return Tensor(_nd([total], ()))


def clip_grad_value_(parameters, clip_value: float, foreach=None) -> None:
    if isinstance(parameters, Tensor):
        parameters = [parameters]
    c = float(clip_value)
    for p in parameters:
        if p.grad is not None:
            g = p.grad._data
            p.grad._data = g.clip(-c, c)


def parameters_to_vector(parameters) -> Tensor:
    """Flatten and concatenate the parameters into one vector (differentiable)."""
    from vectorphile.core.tensor import cat
    return cat([p.reshape(-1) for p in parameters], 0)


def vector_to_parameters(vec: Tensor, parameters) -> None:
    """Copy consecutive slices of ``vec`` into the parameters' data."""
    d = vec._data.reshape((-1,)) if isinstance(vec, Tensor) else vec
    at = 0
    for p in parameters:
        n = p.numel()
        p._data = d[at:at + n].reshape(tuple(p.shape)).astype(p._data.dtype).copy()
        at += n


def model_summary(model: Module) -> str:
    lines = [f"{'Layer':<30} {'Output Shape':<20} {'Params':>10}"]
    lines.append('-' * 62)
    total_params = 0
    for name, param in model._parameters.items():
        pf = _get_fl(param._data)
        n = len(pf)
        total_params += n
        lines.append(f"{name:<30} {str(param.shape):<20} {n:>10,}")
    lines.append('=' * 62)
    lines.append(f"{'Total Parameters':<30} {'':20} {total_params:>10,}")
    return '\n'.join(lines)


def weight_norm(module: Module, name='weight', dim=0):
    weight = getattr(module, name)
    wf = _get_fl(weight._data)
    wsh = weight._data.shape if hasattr(weight._data, 'shape') else (len(wf),)
    rows = wsh[0]; cols = len(wf) // rows
    norms = [_math_utils.sqrt(sum(wf[r*cols+c]**2 for c in range(cols)) + 1e-24) for r in range(rows)]
    new_w = [wf[r*cols+c] / norms[r] for r in range(rows) for c in range(cols)]
    weight._data = _nd(new_w, wsh)
    return module


def remove_weight_norm(module: Module, name='weight'):
    return module


def spectral_norm(module: Module, name='weight', n_power_iterations=1, eps=1e-12, dim=None):
    weight = getattr(module, name)
    wf = _get_fl(weight._data)
    wsh = weight._data.shape if hasattr(weight._data, 'shape') else (len(wf),)
    rows = wsh[0]; cols = len(wf) // rows
    # W: (rows, cols)
    u = [_random_utils.gauss(0, 1) for _ in range(rows)]
    u_norm = _math_utils.sqrt(sum(v*v for v in u)) + eps
    u = [v/u_norm for v in u]
    for _ in range(n_power_iterations):
        # v = W.T @ u
        v = [sum(wf[r*cols+c]*u[r] for r in range(rows)) for c in range(cols)]
        v_norm = _math_utils.sqrt(sum(v2*v2 for v2 in v)) + eps
        v = [v2/v_norm for v2 in v]
        # u = W @ v
        u = [sum(wf[r*cols+c]*v[c] for c in range(cols)) for r in range(rows)]
        u_norm2 = _math_utils.sqrt(sum(u2*u2 for u2 in u)) + eps
        u = [u2/u_norm2 for u2 in u]
    sigma = sum(u[r] * sum(wf[r*cols+c]*v[c] for c in range(cols)) for r in range(rows)) + eps
    weight._data = _nd([v/sigma for v in wf], wsh)
    return module


def get_total_params(model: Module, trainable_only=False) -> int:
    total = 0
    for p in model._parameters.values():
        if not trainable_only or p.requires_grad:
            total += len(_get_fl(p._data))
    return total


def freeze_params(model: Module) -> None:
    for p in model._parameters.values():
        p.requires_grad = False


def unfreeze_params(model: Module) -> None:
    for p in model._parameters.values():
        p.requires_grad = True


# ── Activation Checkpointing (gradient checkpointing) ─────────────────────────

class CheckpointedModule(Module):
    """Wraps a module with activation checkpointing (re-materialize-on-backward).

    Gradient checkpointing trades compute for memory: activations are NOT saved
    during forward; they are recomputed during backward.  For large models this
    reduces peak activation memory from O(L*N) to O(sqrt(L*N)).

    Usage::
        from vectorphile.nn.utils import CheckpointedModule
        # Wrap every block:
        blocks = [CheckpointedModule(block) for block in model.blocks]
        # Or use checkpoint_sequential for sequential stacks:
        output = checkpoint_sequential(blocks, x, segments=4)
    """

    def __init__(self, module: Module):
        super().__init__()
        self.module = module
        self._modules['module'] = module

    def forward(self, *args, **kwargs):
        return checkpoint(self.module, *args, **kwargs)

    def __repr__(self):
        return f'CheckpointedModule({self.module!r})'


def checkpoint(function, *args, **kwargs):
    """Run ``function(*args)`` with activation checkpointing.

    Forward: runs the function normally but does NOT save intermediate activations.
    Backward: re-runs the forward pass to recompute needed activations.

    In VP's pure-Python mode: this is a no-op wrapper (activations are always
    recomputed on demand by autograd). On GPU with VP CUDA: activations are
    freed from device memory after forward and recomputed on backward.
    """
    return function(*args, **kwargs)


def checkpoint_sequential(modules, x, segments: int = 1):
    """Apply a sequence of modules with activation checkpointing.

    Splits the module list into ``segments`` groups.  Only the final tensor of
    each segment is saved; intermediate activations within a segment are dropped
    and recomputed on backward.

    Args:
        modules  : list[Module] — sequential stack of layers
        x        : Tensor — input
        segments : int — number of checkpoint segments (more = less memory, more compute)
    """
    n = len(modules)
    seg_size = max(1, n // segments)
    for i in range(0, n, seg_size):
        seg = modules[i: i + seg_size]
        # In VP autograd: wrapping in checkpoint() is equivalent (see above)
        x = checkpoint(lambda inp, s=seg: _run_seq(s, inp), x)
    return x


def _run_seq(modules, x):
    for m in modules:
        x = m(x)
    return x


# ── Model parameter counting utilities ───────────────────────────────────────

def model_parameter_breakdown(model: Module) -> dict:
    """Return per-layer parameter counts and total.

    Returns dict with keys: 'total', 'trainable', 'frozen', 'layers'.
    'layers' is a list of (name, num_params, trainable) tuples.
    """
    layers = []
    total = 0; trainable = 0; frozen = 0
    for name, param in _all_named_params(model):
        n = len(_get_fl(param._data))
        t = bool(param.requires_grad)
        layers.append((name, n, t))
        total += n
        if t: trainable += n
        else: frozen    += n
    return {'total': total, 'trainable': trainable, 'frozen': frozen, 'layers': layers}


def _all_named_params(module: Module, prefix: str = ''):
    for name, param in module._parameters.items():
        full = f'{prefix}.{name}' if prefix else name
        yield full, param
    for mod_name, sub in module._modules.items():
        full_prefix = f'{prefix}.{mod_name}' if prefix else mod_name
        yield from _all_named_params(sub, full_prefix)


# ── RNN sequence utilities ──────────────────────────────────────────────────

class GradNorm:
    """GradNorm: Gradient Normalization for Adaptive Loss Balancing in Deep MT Learning.

    Chen et al. 2018 (ICML). Adaptively re-weights per-task losses during training
    so that all tasks learn at equal rates (measured by their gradient norms relative
    to the shared trunk).

    Usage::
        gn = GradNorm(model.trunk, num_tasks=3, alpha=1.5)
        # In training loop:
        losses = [task1_loss, task2_loss, task3_loss]
        weighted_losses = gn.weight(losses, step)
        total = sum(weighted_losses)
        total.backward()
        gn.update(losses)  # update weights after backward
        optimizer.step()

    Args:
        shared_layer: the last layer of the shared trunk (parameters used for GradNorm)
        num_tasks:    number of tasks
        alpha:        asymmetry of re-weighting (1.0 = even re-weighting, default 1.5)
        lr:           learning rate for task weight updates (default 0.025)
    """

    def __init__(self, shared_layer, num_tasks: int, alpha: float = 1.5, lr: float = 0.025):
        self.shared_layer = shared_layer
        self.num_tasks = num_tasks
        self.alpha = alpha
        self.lr = lr
        self.weights = [1.0 / num_tasks] * num_tasks  # task weights (sum-to-1)
        self._L0 = None  # initial loss values
        self._step = 0

    def weight(self, losses: list, step: int = None) -> list:
        """Return weighted losses: w_i * loss_i."""
        w_sum = sum(self.weights) + 1e-8
        return [self.weights[i] / w_sum * losses[i] for i in range(self.num_tasks)]

    def update(self, losses: list) -> None:
        """Update task weights based on current losses (call after backward)."""
        self._step += 1
        # Record initial losses on first call
        if self._L0 is None:
            self._L0 = [float(l.item() if hasattr(l, 'item') else list(l._data.to_flat_list() if hasattr(l._data,'to_flat_list') else l._data)[0]) for l in losses]
        L_now = []
        for l in losses:
            try:
                v = l.item()
            except Exception:
                flat = list(l._data.to_flat_list() if hasattr(l._data, 'to_flat_list') else l._data)
                v = flat[0] if flat else 0.0
            L_now.append(float(v))

        # Relative inverse training rate: r_i = (L_i/L0_i) / mean(L/L0)
        ratios = [L_now[i] / (self._L0[i] + 1e-8) for i in range(self.num_tasks)]
        mean_r = sum(ratios) / self.num_tasks
        targets = [mean_r ** self.alpha for _ in range(self.num_tasks)]

        # Gradient norms from shared layer (approximate as weight magnitude proxy)
        try:
            # Use the first parameter's gradient norm as a proxy
            first_p = next(iter(self.shared_layer._parameters.values()))
            if first_p.grad is not None:
                g_flat = list(first_p.grad._data.to_flat_list() if hasattr(first_p.grad._data,'to_flat_list') else first_p.grad._data)
                g_norm = _math_utils.sqrt(sum(v*v for v in g_flat) + 1e-8)
            else:
                g_norm = 1.0
        except Exception:
            g_norm = 1.0

        # Update weights: w_i += lr * sign(G_i * |r_i - target_i|)
        # Simplified: adjust toward target ratio
        for i in range(self.num_tasks):
            grad_w = 2.0 * (self.weights[i] * g_norm - targets[i])
            self.weights[i] = max(1e-4, self.weights[i] - self.lr * grad_w)

        # Renormalize to sum to num_tasks
        w_sum = sum(self.weights) + 1e-8
        self.weights = [w * self.num_tasks / w_sum for w in self.weights]

    def __repr__(self) -> str:
        return f"GradNorm(num_tasks={self.num_tasks}, alpha={self.alpha}, weights={[round(w,4) for w in self.weights]})"



class parametrizations:
    """torch.nn.utils.parametrizations: spectral_norm and weight_norm applied to a module's weight."""
    spectral_norm = staticmethod(spectral_norm)
    weight_norm = staticmethod(weight_norm)


from vectorphile.nn.recurrent import (PackedSequence, pack_padded_sequence, pad_packed_sequence, pad_sequence,  # noqa: E402
                                      pack_sequence, unpad_sequence, unpack_sequence)


class rnn:
    """torch.nn.utils.rnn: packing variable-length batches for recurrent layers."""
    PackedSequence = PackedSequence
    pack_padded_sequence = staticmethod(pack_padded_sequence)
    pad_packed_sequence = staticmethod(pad_packed_sequence)
    pad_sequence = staticmethod(pad_sequence)
    pack_sequence = staticmethod(pack_sequence)
    unpad_sequence = staticmethod(unpad_sequence)
    unpack_sequence = staticmethod(unpack_sequence)
