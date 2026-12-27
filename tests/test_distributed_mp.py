"""vectorphile.distributed with real processes: what each rank ends up with, and that mistakes are errors rather than wrong numbers."""
import multiprocessing as mp
import random
import socket
import traceback

import pytest

import vectorphile as vp
import vectorphile.distributed as dist


def free_port(n):
    """A port p with p + 1 to p + n free"""
    while True:
        p, held = random.randrange(20000, 48000), []
        try:
            for i in range(1, n + 1): s = socket.socket(); held.append(s); s.bind(('127.0.0.1', p + i))
            return p
        except OSError: pass
        finally:
            for s in held: s.close()


def _worker(job, rank, world, port, q):
    try:
        dist.init_process_group(rank, world, master_port=port, timeout=60)
        q.put((rank, None, job(rank, world)))
        dist.barrier(); dist.destroy_process_group()
    except Exception: q.put((rank, traceback.format_exc(), None))


def together(job, world):
    """What job(rank, world) returned in each of the processes"""
    ctx = mp.get_context('spawn'); q = ctx.Queue(); port = free_port(world); ps = [ctx.Process(target=_worker, args=(job, r, world, port, q), daemon=True) for r in range(world)]
    for p in ps: p.start()
    try: got = {r: (e, v) for r, e, v in (q.get(timeout=100) for _ in ps)}
    finally:
        for p in ps:
            p.join(10)
            if p.is_alive(): p.terminate()
    for r, (e, _) in got.items(): assert e is None, f'rank {r}: {e}'
    return [got[r][1] for r in range(world)]


def _collectives(rank, world):
    out = {}
    for op in ('sum', 'mean', 'max', 'min', 'prod'):
        t = vp.tensor([[rank + 1.0, 2.0], [-rank, 1.0], [0.5, rank]]); dist.all_reduce(t, op); out[op] = t.tolist()
    for d in ('float64', 'int64', 'uint8', 'float16'): t = vp.tensor([1, 2, rank], dtype=d); dist.all_reduce(t); out[d] = (str(t.dtype).rsplit('.', 1)[-1], t.tolist())
    t = vp.tensor(rank + 1.0); dist.all_reduce(t); out['one'] = t.item()
    t = vp.tensor([float(rank)] * 3); dist.broadcast(t, src=world - 1); out['broadcast'] = t.tolist()
    l = [None] * world; dist.all_gather(l, vp.tensor([[rank, 7]])); out['all_gather'] = [v.tolist() for v in l]
    g = dist.gather(vp.tensor([rank]), dst=1); out['gather'] = g and [v.tolist() for v in g]
    t = vp.zeros(2); dist.scatter(t, [vp.tensor([i, i + 0.5]) for i in range(world)] if rank == 1 else None, src=1); out['scatter'] = t.tolist()
    t = vp.zeros(2); dist.reduce_scatter(t, [vp.tensor([i, rank], dtype='float32') for i in range(world)]); out['reduce_scatter'] = t.tolist()
    t = vp.tensor([1.0]); dist.reduce(t, dst=0); out['reduce'] = t.tolist()
    return out


@pytest.mark.parametrize('world', [2, 3])
def test_every_operation(world):
    from math import prod
    R = range(world)
    for rank, o in enumerate(together(_collectives, world)):
        for op, f in dict(sum=sum, mean=lambda v: sum(v) / world, max=max, min=min, prod=prod).items():
            want = [f([r + 1 for r in R]), f([2] * world), f([-r for r in R]), f([1] * world), f([.5] * world), f(list(R))]
            assert [v for row in o[op] for v in row] == pytest.approx(want, abs=1e-6), op
        for d in ('float64', 'int64', 'uint8', 'float16'): assert o[d] == (d, [world, 2 * world, sum(R)])
        assert o['one'] == sum(r + 1 for r in R) and o['broadcast'] == [world - 1.0] * 3 and o['all_gather'] == [[[r, 7]] for r in R]
        assert o['gather'] == ([[r] for r in R] if rank == 1 else None) and o['scatter'] == [rank, rank + 0.5]
        assert o['reduce_scatter'] == [rank * world, sum(R)] and o['reduce'] == [world if rank == 0 else 1.0]


def _large(rank, world):
    t = vp.full((3_000_001,), rank + 1.0); dist.all_reduce(t); u = vp.full((1_500_000,), float(rank)); dist.broadcast(u, 0)
    return t.min().item(), t.max().item(), u.abs().max().item()


def test_large_tensors_do_not_block(): assert together(_large, 2) == [(3.0, 3.0, 0.0)] * 2


def _train(rank, world):
    vp.manual_seed(rank); m = vp.nn.Sequential(vp.nn.Linear(4, 8), vp.nn.Sequential(vp.nn.Tanh(), vp.nn.Sequential(vp.nn.Linear(8, 1))))   # other weights in each process, and nested
    d = dist.DistributedDataParallel(m); o = vp.optim.SGD(d.parameters(), lr=0.1); start = [p.tolist() for p in m.parameters()]
    vp.manual_seed(9); X = vp.randn(12, 4); Y = X.sum(1, keepdim=True); k = 12 // world; here = slice(rank * k, (rank + 1) * k)
    for _ in range(3): o.zero_grad(); ((d(X[here]) - Y[here]) ** 2).mean().backward(); o.step()
    return start, [p.tolist() for p in m.parameters()], X.tolist()


def test_training_in_two_processes_equals_training_in_one():
    a, b = together(_train, 2); assert a[1] == b[1] and a[0] == b[0]
    m = vp.nn.Sequential(vp.nn.Linear(4, 8), vp.nn.Tanh(), vp.nn.Linear(8, 1)); X = vp.tensor(a[2]); Y = X.sum(1, keepdim=True)
    with vp.no_grad():
        for p, v in zip(m.parameters(), a[0]): p.copy_(vp.tensor(v))
    o = vp.optim.SGD(m.parameters(), lr=0.1)
    for _ in range(3): o.zero_grad(); ((m(X) - Y) ** 2).mean().backward(); o.step()
    for p, v in zip(m.parameters(), a[1]): assert float((p - vp.tensor(v)).abs().max()) < 1e-5


def _disagree(rank, world):
    try: dist.all_reduce(vp.ones(3 + rank)); return 'nothing'
    except RuntimeError as e: return str(e)
    finally: dist.destroy_process_group()


def test_ranks_that_disagree_are_told(): assert all('numbers of type' in m or 'lost' in m for m in together(_disagree, 2))


def test_a_port_in_use_and_a_missing_rank_are_errors():
    p = free_port(2)
    with socket.socket() as s:
        s.bind(('127.0.0.1', p + 1)); s.listen()
        with pytest.raises(RuntimeError, match='master_port'): dist.init_process_group(0, 2, master_port=p, timeout=1)
    with pytest.raises(RuntimeError, match='timeout'): dist.init_process_group(0, 2, master_port=free_port(2), timeout=1)
    assert not dist.is_initialized()


def test_alone():
    dist.init_process_group(0, 1); t = vp.tensor([1.0, 2.0])
    try:
        dist.all_reduce(t); dist.broadcast(t); dist.reduce(t); dist.barrier(); u = vp.zeros(2); dist.scatter(u, [t]); assert t.tolist() == u.tolist() == [1, 2] and dist.gather(t)[0] is t and dist.all_gather(t)[0] is t
        with pytest.raises(ValueError): dist.all_reduce(t, 'median')
    finally: dist.destroy_process_group()


def _touch(rank, world, q): q.put(rank)


def test_launch():
    q = mp.get_context('spawn').Queue(); dist.launch(_touch, 2, q); assert sorted(q.get(timeout=20) for _ in range(2)) == [0, 1]
