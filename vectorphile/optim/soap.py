"""SOAP: Adam in the eigenvectors of Shampoo's preconditioner (Vyas et al. 2024)."""
import math

from vectorphile._core.ndarray import NDArray
from vectorphile._core import ops as _O
from vectorphile.optim.adam import adam
from vectorphile.optim.optimizer import Optimizer, average, average_square, descend, like, shrink, slot


def _basis(q):
    """The eigenvectors of a symmetric matrix, those of the largest eigenvalues first"""
    from vectorphile.linalg import eigh
    n = q.shape[0]; v = eigh(q.astype('float64') + _O.diag(_O.full((n,), 1e-30, 'float64')))[1]; v = getattr(v, '_data', v); return _O.flip(v, 1).astype(q.dtype).contiguous()


class SOAP(Optimizer):
    """Every tensor is treated as the matrix (shape[0], rest). Sides longer than soap_max_rank are not preconditioned, vectors take steps of Adam.
    The first step only collects statistics. The eigenvectors are computed again every precond_freq steps."""

    def __init__(self, params, lr=3e-3, betas=(0.95, 0.95), shampoo_beta=0.95, eps=1e-8, weight_decay=0.01, precond_freq=10, soap_max_rank=1024):
        super().__init__(params, dict(lr=lr, betas=betas, shampoo_beta=shampoo_beta, eps=eps, weight_decay=weight_decay, precond_freq=precond_freq, soap_max_rank=soap_max_rank))

    def update(self, x, g, s, o):
        if x.ndim < 2: return adam(x, g, s, o, 0.0, 1 - o['lr'] * o['weight_decay'])
        (b1, b2), t = o['betas'], s['step'] - 1; g = g.reshape(g.shape[0], -1); sides = [n <= o['soap_max_rank'] for n in g.shape]
        turn = lambda a, back=False: self._turn(a, s, sides, back)
        if t:
            p = turn(g); m, v = slot(s, 'exp_avg', g), slot(s, 'exp_avg_sq', g); average(m, p, b1); average_square(v, p, b2)
            u = like(g); descend(u, m, v, -1.0, 1.0, o['eps']); shrink(x, o); x -= turn(u, True).reshape(x.shape) * (o['lr'] * math.sqrt(1 - b2 ** t) / (1 - b1 ** t))
        new = t % o['precond_freq'] == 0
        if new and t: m = turn(s['exp_avg'], True)
        for i, on in enumerate(sides):
            if on: q = slot(s, f'gg{i}', _O.empty((g.shape[i],) * 2, g.dtype)); average(q, (g.transpose() @ g if i else g @ g.transpose()).contiguous(), o['shampoo_beta']); s[f'q{i}'] = _basis(q) if new else s[f'q{i}']
        if new and t: s['exp_avg'] = turn(m).contiguous()

    @staticmethod
    def _turn(a, s, sides, back):
        """a in the eigenvectors, or back"""
        if sides[0]: a = (s['q0'] if back else s['q0'].transpose()) @ a
        return (a @ (s['q1'].transpose() if back else s['q1']) if sides[1] else a).contiguous()
