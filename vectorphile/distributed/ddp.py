"""DistributedDataParallel: one model in several processes, each with its own part of the data.

    dist.init_process_group(rank=rank, world_size=n)
    model = dist.DistributedDataParallel(model)                # all start from the weights of rank 0
    loss_fn(model(x), y).backward()                            # every gradient becomes the mean over the processes
    optimizer.step()"""
from __future__ import annotations
from vectorphile.nn.module import Module
from . import process_group as _pg


class DistributedDataParallel(Module):
    """rank and world_size are those of the process group; they are accepted for older code."""

    def __init__(self, module: Module, rank: int = -1, world_size: int = -1, shared_grads=None, process_group=None):
        super().__init__()
        self.module = module
        self.rank, self.world_size = _pg.get_rank() if rank < 0 else rank, _pg.get_world_size() if world_size < 1 else world_size
        self._handles = []
        if _pg.get_world_size() > 1:
            for t in [*module.parameters(), *module.buffers()]: _pg.broadcast(t)
            self._handles = [p.register_hook(self._mean) for p in module.parameters() if p.requires_grad]

    @property
    def model(self): return self.module

    @staticmethod
    def _mean(grad):
        g = grad.detach().clone(); _pg.all_reduce(g, 'mean'); return g

    def forward(self, *args, **kwargs): return self.module(*args, **kwargs)

    def remove_hooks(self):
        """Gradients stay those of this process from now on; all_reduce_grads() averages them when wanted"""
        for h in self._handles: h.remove()
        self._handles = []

    def all_reduce_grads(self):
        """Averages the gradients over the processes, for use after remove_hooks()"""
        if self._handles: return                               # done already, during backward
        for p in self.module.parameters():
            if p.grad is not None: _pg.all_reduce(p.grad, 'mean')
