"""Processes that compute together: they add up, share out and pass on tensors over sockets, in a ring.

    import vectorphile.distributed as dist
    dist.init_process_group(rank=rank, world_size=world_size)      # in each process, with its own rank from 0
    dist.all_reduce(t)                                             # t becomes the sum over all processes
    dist.barrier()
    dist.destroy_process_group()

Rank r listens on port master_port + r + 1 of master_addr, where all processes run, and sends to rank r + 1. The functions are
those of torch.distributed. With one process, or none started, each has the result it would have with one. A process that asks for
something else than its neighbour, or that is gone, is an error in the others and not a wrong result."""
from __future__ import annotations
import array as _arr
import select
import socket
import struct
import threading
import time

import vectorphile.numpy as _np

_rank, _world_size, _initialized = -1, 1, False
_socks: list = []                                              # [from the rank before, to the rank after]
_patience = 1800.0                                             # seconds to wait for a neighbour that is still computing
_HELLO = struct.Struct('<8s4I')
_HEAD = struct.Struct('<8s8sQ')
_OPS = {'sum': _np.add, 'mean': _np.add, 'avg': _np.add, 'prod': _np.multiply, 'product': _np.multiply, 'max': _np.maximum, 'min': _np.minimum}


def is_initialized() -> bool: return _initialized
def get_rank() -> int: return _rank
def get_world_size() -> int: return _world_size


def init_process_group(rank: int, world_size: int, master_addr: str = '127.0.0.1', master_port: int = 29500, timeout: float = 60.0):
    """Joins the ring; returns when both neighbours are there, or fails after timeout seconds"""
    global _rank, _world_size, _socks, _initialized
    if _initialized: raise RuntimeError('this process is already in a group; call destroy_process_group() first')
    if not 0 <= rank < world_size: raise ValueError(f'rank {rank} is not one of the {world_size} ranks')
    if world_size > 1: _socks = _ring(rank, world_size, master_addr, master_port, time.monotonic() + timeout)
    _rank, _world_size, _initialized = rank, world_size, True


def _ring(rank, world, addr, port, deadline):
    before, after, found = (rank - 1) % world, (rank + 1) % world, []
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        # On Windows, SO_REUSEADDR would let two programs share a port and get each other's connections; elsewhere it only skips the wait after a run
        if hasattr(socket, 'SO_EXCLUSIVEADDRUSE'): listener.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        else: listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try: listener.bind((addr, port + rank + 1))
        except OSError as e: raise RuntimeError(f'rank {rank} cannot listen on {addr}:{port + rank + 1}, another program may use it; choose another master_port ({e})') from e
        listener.listen()
        listener.settimeout(0.2)

        def wait():                                            # only the rank before, of this group, is let in
            while not found and time.monotonic() < deadline:
                try: c, _ = listener.accept()
                except TimeoutError: continue
                except OSError: return
                try:
                    c.settimeout(2)
                    if _read(c, _HELLO.size) == _HELLO.pack(b'vp-ring1', before, rank, world, port): c.sendall(b'ok'); found.append(c); continue
                except OSError: pass
                c.close()
        t = threading.Thread(target=wait, daemon=True); t.start()
        to = None
        while to is None:
            if time.monotonic() > deadline: raise RuntimeError(f'rank {rank}: timeout connecting to rank {after}')
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                s.settimeout(max(0.1, min(5.0, deadline - time.monotonic()))); s.connect((addr, port + after + 1)); s.sendall(_HELLO.pack(b'vp-ring1', rank, after, world, port))
                if _read(s, 2) == b'ok': to = s
            except OSError: pass
            finally:
                if to is None: s.close(); time.sleep(0.05)
        t.join(max(0.0, deadline - time.monotonic()) + 3)
        if not found: to.close(); raise RuntimeError(f'rank {rank}: timeout waiting for rank {before}')
    finally: listener.close()
    for s in (found[0], to): s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1); s.setblocking(False)
    return [found[0], to]


def _read(s, n):
    b = b''
    while len(b) < n:
        c = s.recv(n - len(b))
        if not c: raise ConnectionError('closed')
        b += c
    return b


def destroy_process_group():
    global _rank, _world_size, _socks, _initialized
    for s in _socks: s.close()
    _rank, _world_size, _socks, _initialized = -1, 1, [], False


def _exchange(out, n):
    """Sends out to the rank after while n bytes come from the rank before: done one after the other, large tensors would block all ranks"""
    a, got = memoryview(out), bytearray(n)
    b = memoryview(got)
    while a or b:
        r, w, _ = select.select(_socks[:1] if b else [], _socks[1:] if a else [], [], _patience)
        if not r and not w: raise RuntimeError(f'rank {_rank}: no sign of the other ranks for {_patience:.0f} seconds')
        try:
            if w: a = a[_socks[1].send(a[:1 << 20]):]
            if r:
                k = _socks[0].recv_into(b)
                if not k: raise ConnectionError('closed')
                b = b[k:]
        except BlockingIOError: pass
        except OSError as e: raise RuntimeError(f'rank {_rank}: the connection to a neighbour is lost ({e})') from e
    return got


def _agree(what, x):
    """All ranks must be in the same operation, with tensors of one type and size"""
    mine = _HEAD.pack(what.encode()[:8], str(x.dtype).encode()[:8], x.size)
    theirs = bytes(_exchange(mine, _HEAD.size))
    if theirs != mine:
        w, d, n = _HEAD.unpack(theirs); t = lambda b: b.rstrip(b'\0').decode()
        raise RuntimeError(f'rank {_rank} is in {what} with {x.size} numbers of type {x.dtype}, the rank before it in {t(w)} with {n} of type {t(d)}')


def _flat(t):
    """The numbers of a tensor or array.array, as an array of one dimension of its own"""
    if isinstance(t, _arr.array): return _np.frombuffer(bytes(t), dtype={'f': 'float32', 'd': 'float64'}[t.typecode]).copy()
    d = t._cpu_data() if hasattr(t, '_cpu_data') else t
    return _np.array(d).reshape(-1)


def _store(t, x):
    if isinstance(t, _arr.array): t[:] = _arr.array(t.typecode, x.tobytes())
    else:
        d = t._data if hasattr(t, '_data') else t
        d[...] = x.reshape(d.shape)


def _like(t, x):
    from vectorphile.core.tensor import Tensor
    return Tensor(x.reshape(tuple(t.shape)))


def all_reduce(tensor, op: str = 'sum'):
    """The tensor becomes the sum (or mean, prod, max, min) over all ranks, the same to the last bit on each"""
    f = _OPS.get(str(op).lower().rsplit('.', 1)[-1])
    if f is None: raise ValueError(f'unknown reduction {op!r}; there are {", ".join(_OPS)}')
    W, mean = _world_size, str(op).lower().rsplit('.', 1)[-1] in ('mean', 'avg')
    if W == 1: return
    x = _flat(tensor)
    if mean and 'float' not in str(x.dtype): raise TypeError(f'a mean needs fractions, not {x.dtype}')
    _agree(f'red-{str(op).lower().rsplit(".", 1)[-1]}', x)
    cut = [x.size * i // W for i in range(W + 1)]; part = lambda i: slice(cut[i % W], cut[i % W + 1]); size = x.itemsize
    move = lambda i, j: _np.frombuffer(bytes(_exchange(x[part(i)].tobytes(), (cut[j % W + 1] - cut[j % W]) * size)), dtype=x.dtype)
    for s in range(W - 1):                                     # each part goes round and is added to on its way
        i = _rank - s - 1; y = move(i + 1, i)
        if y.size: x[part(i)] = f(x[part(i)], y)
    if mean and x[part(_rank + 1)].size: x[part(_rank + 1)] = x[part(_rank + 1)] / W
    for s in range(W - 1):                                     # then the finished parts go round
        i = _rank - s; y = move(i + 1, i)
        if y.size: x[part(i)] = y
    _store(tensor, x)


def _everyones(what, x):
    _agree(what, x); all_, b = [None] * _world_size, x.tobytes(); all_[_rank] = x
    for s in range(1, _world_size): b = bytes(_exchange(b, len(b))); all_[(_rank - s) % _world_size] = _np.frombuffer(b, dtype=x.dtype).copy()
    return all_


def all_gather(tensors, tensor=None):
    """all_gather(list, tensor) fills the list with the tensor of every rank, as PyTorch does; all_gather(tensor) returns it"""
    mine = tensors if tensor is None else tensor
    out = [mine] if _world_size == 1 else [_like(mine, v) for v in _everyones('gather', _flat(mine))]
    if tensor is None: return out
    tensors[:] = out


def gather(tensor, gather_list=None, dst: int = 0):
    """The tensors of all ranks, on rank dst: put into gather_list, or returned without one (None on the other ranks)"""
    if isinstance(gather_list, int): gather_list, dst = None, gather_list
    out = all_gather(tensor)
    if _world_size > 1 and _rank != dst: return None
    if gather_list is None: return out
    gather_list[:] = out


def broadcast(tensor, src: int = 0):
    """Every rank gets the tensor of rank src"""
    if _world_size == 1: return
    x = _flat(tensor); _agree('bcast', x); b = x.tobytes(); step = 1 << 20; far = (_rank - src) % _world_size; last = _world_size - 1; got = bytearray()
    for i in range(0, len(b), step):                           # in pieces, so that the ranks pass on while they receive
        n = min(step, len(b) - i); piece = b[i:i + n] if far == 0 else bytes(_exchange(b'', n)); got += piece
        if far != last: _exchange(piece, 0)
    if far: _store(tensor, _np.frombuffer(bytes(got), dtype=x.dtype))


def scatter(tensor, scatter_list=None, src: int = 0):
    """scatter(tensor, list, src) gives each rank its tensor from the list of rank src; scatter(list, src) returns it"""
    if isinstance(tensor, (list, tuple)):
        parts, src = tensor, scatter_list if isinstance(scatter_list, int) else src
        if _world_size == 1: return parts[0] if parts else None
        out = _like(parts[_rank], _flat(parts[_rank])); scatter(out, parts, src); return out
    if _world_size == 1:
        if scatter_list: _store(tensor, _flat(scatter_list[0]))
        return
    if _rank == src:
        if len(scatter_list) != _world_size: raise ValueError(f'scatter needs {_world_size} tensors, one per rank, not {len(scatter_list)}')
        x = _np.concatenate([_flat(t) for t in scatter_list])
    else: x = _np.zeros(tensor.numel() * _world_size, dtype=str(tensor.dtype).rsplit('.', 1)[-1])
    broadcast(x, src); n = x.size // _world_size; _store(tensor, x[_rank * n:(_rank + 1) * n])


def reduce_scatter(output, input_list, op: str = 'sum'):
    """Each rank gets the sum over all ranks of the tensor they have for it in their list"""
    x = _np.concatenate([_flat(t) for t in input_list]); all_reduce(x, op); n = x.size // len(input_list); r = max(_rank, 0); _store(output, x[r * n:(r + 1) * n])


def reduce(tensor, dst: int = 0, op: str = 'sum'):
    """As all_reduce, on rank dst alone; the others keep what they have"""
    x = _flat(tensor); all_reduce(x, op)
    if _world_size > 1 and _rank == dst: _store(tensor, x)


def barrier():
    """Returns once every rank is here"""
    if _world_size > 1: _everyones('barrier', _np.zeros(1, dtype='uint8'))
