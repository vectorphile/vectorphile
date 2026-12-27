"""Key/value caches for decoding, as transformers.cache_utils: a DynamicCache grows by one step at a time."""
import vectorphile as vp


class Cache:
    is_compileable = False


class DynamicCache(Cache):
    """Per layer, keys and values of shape (batch, kv_heads, seq, head_dim). update() appends and returns the whole sequence."""

    def __init__(self, *args, config=None, **kwargs):
        self.key_cache, self.value_cache = [], []
        if args and isinstance(args[0], (list, tuple)):
            for k, v in args[0]:
                self.key_cache.append(k)
                self.value_cache.append(v)

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        while len(self.key_cache) <= layer_idx:
            self.key_cache.append(None)
            self.value_cache.append(None)
        if self.key_cache[layer_idx] is None:
            self.key_cache[layer_idx], self.value_cache[layer_idx] = key_states, value_states
        else:
            self.key_cache[layer_idx] = vp.cat([self.key_cache[layer_idx], key_states], dim=-2)
            self.value_cache[layer_idx] = vp.cat([self.value_cache[layer_idx], value_states], dim=-2)
        return self.key_cache[layer_idx], self.value_cache[layer_idx]

    def get_seq_length(self, layer_idx=0):
        if len(self.key_cache) <= layer_idx or self.key_cache[layer_idx] is None:
            return 0
        return self.key_cache[layer_idx].shape[-2]

    def get_max_cache_shape(self):
        return None

    def reorder_cache(self, beam_idx):
        for i in range(len(self.key_cache)):
            if self.key_cache[i] is not None:
                self.key_cache[i] = self.key_cache[i].index_select(0, beam_idx)
                self.value_cache[i] = self.value_cache[i].index_select(0, beam_idx)

    def crop(self, max_length):
        for i in range(len(self.key_cache)):
            if self.key_cache[i] is not None:
                self.key_cache[i] = self.key_cache[i][..., :max_length, :]
                self.value_cache[i] = self.value_cache[i][..., :max_length, :]

    def __len__(self):
        return len(self.key_cache)

    def __getitem__(self, i):
        return self.key_cache[i], self.value_cache[i]

    def __iter__(self):
        for i in range(len(self)):
            yield self.key_cache[i], self.value_cache[i]

    def to_legacy_cache(self):
        return tuple(zip(self.key_cache, self.value_cache))

    @classmethod
    def from_legacy_cache(cls, past):
        return cls(past or ())


def as_cache(past, use_cache):
    """The DynamicCache to use for a forward call: the one passed, one built from legacy tuples, or a new one when caching."""
    if past is None:
        return DynamicCache() if use_cache else None
    if isinstance(past, Cache):
        return past
    return DynamicCache.from_legacy_cache(past)
