"""
vectorphile.nn.kv_cache — Production-grade KV cache management.

Provides:
  - KVCache          : simple growing cache for single-sequence decode
  - PagedKVCache     : vLLM-style block-based cache for continuous batching
  - KVCacheQuantized : INT8-compressed KV cache (halves memory vs FP32)
  - ContinuousBatcher: manages a pool of requests with dynamic batching

All storage is preallocated vectorphile NDArrays updated with slice writes.
"""
from __future__ import annotations
import math
from typing import List, Optional, Tuple, Dict

import vectorphile.numpy as _np
from vectorphile._core.ndarray import NDArray
from vectorphile.core.tensor import Tensor


def _in(x):
    """Tensor/NDArray/list → (float32 NDArray of shape (H, T, Dh), was_tensor)."""
    if isinstance(x, Tensor):
        d, t = x.detach()._data, True
    else:
        d, t = (x if isinstance(x, NDArray) else _np.asarray(x)), False
    d = d.astype('float32')
    if d.ndim == 2:
        d = d.reshape((d.shape[0], 1, d.shape[1]))
    return d, t


def _out(d, as_tensor):
    return Tensor(d) if as_tensor else d


# ── Simple growing KV cache ──────────────────────────────────────────────────

class KVCache:
    """Per-layer KV cache for single-sequence autoregressive decoding.

    Buffers are preallocated as (num_heads, max_seq_len, head_dim); appends are
    slice writes. When full the cache rolls (oldest positions are dropped).

    Usage::
        cache = KVCache(num_layers=32, num_heads=8, head_dim=64, max_seq_len=2048)
        k_full, v_full = cache.append(layer_idx=0, k_new=k, v_new=v)   # k: (H, T, Dh)
    """

    def __init__(self, num_layers: int, num_heads: int, head_dim: int,
                 max_seq_len: int = 2048, dtype: str = 'float32'):
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.dtype = dtype
        shape = (num_heads, max_seq_len, head_dim)
        self._k_bufs = [_np.zeros(shape, dtype=dtype) for _ in range(num_layers)]
        self._v_bufs = [_np.zeros(shape, dtype=dtype) for _ in range(num_layers)]
        self._lens = [0] * num_layers

    @property
    def seq_len(self) -> int:
        return self._lens[-1]

    @property
    def _seq_len(self) -> int:
        return self._lens[-1]

    def append(self, layer_idx: int, k_new, v_new):
        """Append (H, T, Dh) keys/values; return the full (H, seq_len, Dh) K and V."""
        k, as_t = _in(k_new)
        v, _ = _in(v_new)
        T, M = k.shape[1], self.max_seq_len
        kb, vb = self._k_bufs[layer_idx], self._v_bufs[layer_idx]
        s = self._lens[layer_idx]
        if T >= M:
            kb[:, :, :] = k[:, T - M:]; vb[:, :, :] = v[:, T - M:]; s = M
        else:
            if s + T > M:                       # roll: drop the oldest positions
                drop = s + T - M
                kb[:, :s - drop] = kb[:, drop:s].copy(); vb[:, :s - drop] = vb[:, drop:s].copy()
                s -= drop
            kb[:, s:s + T] = k; vb[:, s:s + T] = v
            s += T
        self._lens[layer_idx] = s
        return _out(kb[:, :s].copy(), as_t), _out(vb[:, :s].copy(), as_t)

    def reset(self):
        self._lens = [0] * self.num_layers

    def __repr__(self):
        return (f'KVCache(layers={self.num_layers}, heads={self.num_heads}, '
                f'head_dim={self.head_dim}, seq_len={self.seq_len}/'
                f'{self.max_seq_len})')


# ── Paged KV cache (vLLM style) ───────────────────────────────────────────────

class PagedKVCache:
    """Block-based paged KV cache for continuous batching (vLLM 2023).

    Physical memory is one (num_layers, num_blocks, num_heads, block_size, head_dim)
    store per K and V. Each sequence owns a list of block ids taken from a free list
    on demand and returned when it finishes.

    Usage::
        pool  = PagedKVCache(num_layers=32, num_heads=8, head_dim=64,
                             block_size=16, num_blocks=1024)
        seq_a = pool.allocate()
        k_full, v_full = pool.append(seq_a, layer=0, k_new=k, v_new=v)
        pool.free(seq_a)
    """

    def __init__(self, num_layers: int, num_heads: int, head_dim: int,
                 block_size: int = 16, num_blocks: int = 512,
                 dtype: str = 'float32'):
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.block_size = block_size
        self.num_blocks = num_blocks
        self.dtype = dtype
        shape = (num_layers, num_blocks, num_heads, block_size, head_dim)
        self._k_store = _np.zeros(shape, dtype=dtype)
        self._v_store = _np.zeros(shape, dtype=dtype)
        self._free_blocks: List[int] = list(range(num_blocks))
        self._sequences: Dict[int, dict] = {}
        self._next_seq_id = 0

    def allocate(self) -> int:
        """Allocate a new sequence slot and return its ID."""
        sid = self._next_seq_id
        self._next_seq_id += 1
        self._sequences[sid] = {'block_ids': [], 'lens': [0] * self.num_layers}
        return sid

    def free(self, seq_id: int):
        """Release all blocks held by this sequence."""
        st = self._sequences.pop(seq_id, None)
        if st:
            self._free_blocks.extend(st['block_ids'])

    def seq_len(self, seq_id: int) -> int:
        return self._sequences[seq_id]['lens'][0]

    def append(self, seq_id: int, layer: int, k_new, v_new):
        """Append (H, T, Dh) K/V for one layer; return the sequence's full K/V."""
        k, as_t = _in(k_new)
        v, _ = _in(v_new)
        st = self._sequences[seq_id]
        blocks, bs = st['block_ids'], self.block_size
        s = st['lens'][layer]
        T = k.shape[1]
        need = -(-(s + T) // bs)
        while len(blocks) < need:
            if not self._free_blocks:
                raise RuntimeError('PagedKVCache: out of physical blocks')
            blocks.append(self._free_blocks.pop(0))
        t = 0
        while t < T:
            pos = s + t
            bid, off = blocks[pos // bs], pos % bs
            n = min(bs - off, T - t)
            self._k_store[layer, bid, :, off:off + n] = k[:, t:t + n]
            self._v_store[layer, bid, :, off:off + n] = v[:, t:t + n]
            t += n
        s += T
        st['lens'][layer] = s
        used = blocks[:-(-s // bs)]
        H, Dh = self.num_heads, self.head_dim
        kk = self._k_store[layer][used].transpose(1, 0, 2, 3).reshape((H, len(used) * bs, Dh))[:, :s]
        vv = self._v_store[layer][used].transpose(1, 0, 2, 3).reshape((H, len(used) * bs, Dh))[:, :s]
        return _out(kk.copy(), as_t), _out(vv.copy(), as_t)

    @property
    def free_block_count(self) -> int:
        return len(self._free_blocks)

    def __repr__(self):
        used = self.num_blocks - len(self._free_blocks)
        return (f'PagedKVCache(layers={self.num_layers}, heads={self.num_heads}, '
                f'block_size={self.block_size}, blocks={used}/{self.num_blocks}, '
                f'sequences={len(self._sequences)})')


# ── INT8-quantized KV cache ───────────────────────────────────────────────────

class KVCacheQuantized:
    """INT8 KV cache: per-token, per-head absmax quantisation (scale = absmax / 127).

    Codes are stored as int8 (a quarter of fp32 memory) and dequantised on read.
    """

    def __init__(self, num_layers: int, num_heads: int, head_dim: int,
                 max_seq_len: int = 2048):
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        shape = (num_heads, max_seq_len, head_dim)
        self._k_int8 = [_np.zeros(shape, dtype='int8') for _ in range(num_layers)]
        self._v_int8 = [_np.zeros(shape, dtype='int8') for _ in range(num_layers)]
        self._k_scale = [_np.ones((num_heads, max_seq_len, 1), dtype='float32') for _ in range(num_layers)]
        self._v_scale = [_np.ones((num_heads, max_seq_len, 1), dtype='float32') for _ in range(num_layers)]
        self._lens = [0] * num_layers

    @property
    def _seq_len(self) -> int:
        return self._lens[-1]

    @property
    def seq_len(self) -> int:
        return self._lens[-1]

    @staticmethod
    def _quantize(x):
        scale = _np.maximum(_np.abs(x).max(axis=-1, keepdims=True), 1e-9) / 127.0
        codes = _np.clip(_np.round(x / scale), -128, 127).astype('int8')
        return codes, scale.astype('float32')

    def append(self, layer_idx: int, k_new, v_new):
        """Append (H, T, Dh) K/V and return the dequantised full fp32 K/V."""
        k, as_t = _in(k_new)
        v, _ = _in(v_new)
        s = self._lens[layer_idx]
        T = min(k.shape[1], self.max_seq_len - s)
        if T > 0:
            kc, ks = self._quantize(k[:, :T]); vc, vs = self._quantize(v[:, :T])
            self._k_int8[layer_idx][:, s:s + T] = kc; self._k_scale[layer_idx][:, s:s + T] = ks
            self._v_int8[layer_idx][:, s:s + T] = vc; self._v_scale[layer_idx][:, s:s + T] = vs
            s += T
            self._lens[layer_idx] = s
        kk = self._k_int8[layer_idx][:, :s].astype('float32') * self._k_scale[layer_idx][:, :s]
        vv = self._v_int8[layer_idx][:, :s].astype('float32') * self._v_scale[layer_idx][:, :s]
        return _out(kk, as_t), _out(vv, as_t)

    def reset(self):
        self._lens = [0] * self.num_layers

    def __repr__(self):
        return (f'KVCacheQuantized(layers={self.num_layers}, heads={self.num_heads}, '
                f'head_dim={self.head_dim}, seq_len={self.seq_len}/{self.max_seq_len}, '
                f'dtype=int8)')


# ── Continuous batcher ────────────────────────────────────────────────────────

class ContinuousBatcher:
    """Continuous batching scheduler (Orca 2022 / vLLM 2023 style).

    Maintains a pool of in-flight requests and dynamically merges them into
    batches at each decode step.  New requests are added while ongoing ones
    continue; finished sequences are dropped without waiting for others.

    Usage::
        batcher = ContinuousBatcher(max_batch=8, max_seq_len=512)
        req_id = batcher.add_request(prompt_tokens=[1, 2, 3], max_new=50)
        while batcher.has_pending():
            batch = batcher.next_batch()   # list of (req_id, tokens_so_far)
            # ... run model on batch ...
            for req_id, logits in model_outputs:
                next_tok = sample(logits)
                done = batcher.step(req_id, next_tok)
        results = batcher.get_results()    # {req_id: generated_tokens}
    """

    def __init__(self, max_batch: int = 8, max_seq_len: int = 2048,
                 eos_token: int = -1):
        self.max_batch   = max_batch
        self.max_seq_len = max_seq_len
        self.eos_token   = eos_token
        self._queue:     List[dict] = []   # waiting requests
        self._running:   Dict[int, dict] = {}
        self._finished:  Dict[int, List[int]] = {}
        self._next_id    = 0

    def add_request(self, prompt_tokens: List[int],
                    max_new_tokens: int = 128) -> int:
        """Enqueue a new generation request. Returns request ID."""
        rid = self._next_id
        self._next_id += 1
        self._queue.append({
            'id': rid,
            'prompt': list(prompt_tokens),
            'tokens': list(prompt_tokens),
            'generated': [],
            'max_new': max_new_tokens,
        })
        return rid

    def next_batch(self) -> List[Tuple[int, List[int]]]:
        """Return (req_id, full_token_sequence) for each request in this step's batch."""
        # Fill running slots from queue
        while len(self._running) < self.max_batch and self._queue:
            req = self._queue.pop(0)
            self._running[req['id']] = req
        return [(rid, req['tokens']) for rid, req in self._running.items()]

    def step(self, req_id: int, next_token: int) -> bool:
        """Record the next token for req_id. Returns True if the request is done."""
        if req_id not in self._running:
            return True
        req = self._running[req_id]
        req['tokens'].append(next_token)
        req['generated'].append(next_token)
        done = (next_token == self.eos_token
                or len(req['generated']) >= req['max_new']
                or len(req['tokens']) >= self.max_seq_len)
        if done:
            self._finished[req_id] = req['generated']
            del self._running[req_id]
        return done

    def has_pending(self) -> bool:
        """True if there are running or queued requests."""
        return bool(self._running or self._queue)

    def get_results(self) -> Dict[int, List[int]]:
        """Return generated tokens for all finished requests."""
        return dict(self._finished)

    def queue_depth(self) -> int:
        return len(self._queue)

    def running_count(self) -> int:
        return len(self._running)

    def __repr__(self):
        return (f'ContinuousBatcher(running={len(self._running)}, '
                f'queued={len(self._queue)}, '
                f'finished={len(self._finished)})')


__all__ = [
    'KVCache', 'PagedKVCache', 'KVCacheQuantized', 'ContinuousBatcher',
]
