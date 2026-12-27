"""Text generation for causal language models, as transformers' GenerationMixin.generate.

Greedy decoding, sampling (temperature, top-k, top-p, min-p, typical is not offered), repetition penalty, n-gram blocking,
beam search, several sequences per prompt, left-padded batches and a key/value cache so each step runs one position.
"""
import copy
import json
import math
import os

import vectorphile as vp

from .cache_utils import DynamicCache

GENERATION_CONFIG_NAME = 'generation_config.json'


class GenerationConfig:
    _defaults = dict(max_length=20, max_new_tokens=None, min_length=0, min_new_tokens=None, early_stopping=False, do_sample=False,
                     num_beams=1, temperature=1.0, top_k=50, top_p=1.0, min_p=None, repetition_penalty=1.0, no_repeat_ngram_size=0,
                     length_penalty=1.0, num_return_sequences=1, pad_token_id=None, bos_token_id=None, eos_token_id=None,
                     use_cache=True, output_scores=False, return_dict_in_generate=False, bad_words_ids=None, forced_eos_token_id=None,
                     renormalize_logits=False)

    def __init__(self, **kwargs):
        kwargs.pop('transformers_version', None)
        kwargs.pop('_from_model_config', None)
        for k, v in {**self._defaults, **kwargs}.items():
            setattr(self, k, copy.deepcopy(v))
        self._set = set(kwargs)

    @classmethod
    def from_model_config(cls, config):
        kw = {k: getattr(config, k, None) for k in ('bos_token_id', 'eos_token_id', 'pad_token_id', 'decoder_start_token_id')}
        g = cls(**{k: v for k, v in kw.items() if v is not None})
        g._from_model_config = True
        return g

    @classmethod
    def from_pretrained(cls, path, config_file_name=GENERATION_CONFIG_NAME, **kwargs):
        from .configuration_utils import resolve_file, _HUB_KW
        hub = {k: kwargs.pop(k) for k in list(kwargs) if k in _HUB_KW}
        f = resolve_file(path, config_file_name, **hub)
        with open(f, encoding='utf-8') as fh:
            d = json.load(fh)
        d.update(kwargs)
        return cls(**d)

    def to_dict(self):
        return {k: copy.deepcopy(v) for k, v in self.__dict__.items() if not k.startswith('_')}

    def to_diff_dict(self):
        return {k: v for k, v in self.to_dict().items() if k in self._set or self._defaults.get(k, object()) != v}

    def save_pretrained(self, save_directory, config_file_name=GENERATION_CONFIG_NAME, **kwargs):
        os.makedirs(save_directory, exist_ok=True)
        d = self.to_diff_dict()
        from . import __version__
        d['transformers_version'] = __version__
        with open(os.path.join(save_directory, config_file_name), 'w', encoding='utf-8') as f:
            json.dump(dict(sorted(d.items())), f, indent=2)
            f.write('\n')

    def update(self, **kwargs):
        rest = {}
        for k, v in kwargs.items():
            if k in self._defaults or hasattr(self, k):
                setattr(self, k, v)
                self._set.add(k)
            else:
                rest[k] = v
        return rest

    def __repr__(self):
        return f'GenerationConfig {json.dumps(self.to_diff_dict(), indent=2)}'


def _ids(x):
    if x is None:
        return []
    return list(x) if isinstance(x, (list, tuple, set)) else [int(x)]


def _apply_processors(logits, seqs, g, cur_new, eos):
    """logits (N, V) as a Python-side list of per-row edits applied with tensor ops, in transformers' processor order."""
    V = logits.shape[-1]
    if g.repetition_penalty and g.repetition_penalty != 1.0:   # CTRL (Keskar et al. 2019): divide positive scores of seen tokens
        idx = seqs
        sel = logits.gather(1, idx)
        sel = vp.where(sel < 0, sel * g.repetition_penalty, sel / g.repetition_penalty)
        logits = logits.scatter(1, idx, sel)
    if g.no_repeat_ngram_size and g.no_repeat_ngram_size > 0:
        n = g.no_repeat_ngram_size
        rows = seqs.tolist()
        ban = []
        for r, s in enumerate(rows):
            if len(s) + 1 < n:
                continue
            prefix = tuple(s[len(s) - n + 1:]) if n > 1 else ()
            for i in range(len(s) - n + 1):
                if tuple(s[i:i + n - 1]) == prefix:
                    ban.append((r, s[i + n - 1]))
        if ban:
            m = [[0.0] * V for _ in range(logits.shape[0])]
            for r, t in ban:
                m[r][t] = -math.inf
            logits = logits + vp.tensor(m)
    if g.bad_words_ids:
        singles = [w[0] for w in g.bad_words_ids if len(w) == 1]
        if singles:
            m = [0.0] * V
            for t in singles:
                m[t] = -math.inf
            logits = logits + vp.tensor(m)
    min_new = g.min_new_tokens if g.min_new_tokens is not None else 0
    if eos and cur_new < min_new:
        m = [0.0] * V
        for t in eos:
            if t < V:
                m[t] = -math.inf
        logits = logits + vp.tensor(m)
    return logits


def _warp(logits, g):
    if g.temperature and g.temperature != 1.0:
        logits = logits / g.temperature
    V = logits.shape[-1]
    if g.top_k and 0 < g.top_k < V:
        kth = vp.topk(logits, g.top_k, dim=-1)[0][:, -1:]
        logits = logits.masked_fill(logits < kth, -math.inf)
    if g.top_p is not None and g.top_p < 1.0:   # nucleus sampling (Holtzman et al. 2019), keeping at least one token
        srt, idx = vp.sort(logits, dim=-1, descending=False)
        cum = srt.softmax(-1).cumsum(-1)
        drop = cum <= (1 - g.top_p)
        drop[:, -1] = False
        mask = drop.scatter(1, idx, drop)
        logits = logits.masked_fill(mask, -math.inf)
    if g.min_p:
        p = logits.softmax(-1)
        thr = p.max(-1, keepdim=True)[0] * g.min_p
        logits = logits.masked_fill(p < thr, -math.inf)
    return logits


class GenerationMixin:
    main_input_name = 'input_ids'

    def can_generate(self):
        return True

    def prepare_inputs_for_generation(self, input_ids, past_key_values=None, attention_mask=None, **kw):
        past = past_key_values.get_seq_length() if past_key_values is not None else 0
        ids = input_ids[:, past:] if past else input_ids
        out = {'input_ids': ids, 'past_key_values': past_key_values, 'use_cache': True}
        if attention_mask is not None:
            out['attention_mask'] = attention_mask
            if self._accepts_position_ids():
                pos = attention_mask.long().cumsum(-1) - 1
                pos = pos.masked_fill(attention_mask == 0, 1)
                out['position_ids'] = pos[:, -ids.shape[1]:]
        return out

    def _accepts_position_ids(self):
        import inspect
        return 'position_ids' in inspect.signature(self.forward).parameters

    def _resolve_generation_config(self, generation_config, kwargs):
        g = copy.deepcopy(generation_config or getattr(self, 'generation_config', None) or GenerationConfig.from_model_config(self.config))
        model_kwargs = g.update(**kwargs)
        if g.pad_token_id is None:
            g.pad_token_id = getattr(self.config, 'pad_token_id', None)
        if g.eos_token_id is None:
            g.eos_token_id = getattr(self.config, 'eos_token_id', None)
        return g, model_kwargs

    def generate(self, inputs=None, generation_config=None, logits_processor=None, stopping_criteria=None, streamer=None, **kwargs):
        g, mk = self._resolve_generation_config(generation_config, kwargs)
        input_ids = inputs if inputs is not None else mk.pop('input_ids', None)
        attention_mask = mk.pop('attention_mask', None)
        for k in ('token_type_ids', 'position_ids', 'output_attentions', 'output_hidden_states'):
            mk.pop(k, None)
        if input_ids is None:
            bos = g.bos_token_id if g.bos_token_id is not None else self.config.bos_token_id
            input_ids = vp.full((1, 1), bos, dtype=vp.long)
        if not isinstance(input_ids, vp.Tensor):
            input_ids = vp.tensor(input_ids, dtype=vp.long)
        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)
        input_ids = input_ids.long()
        eos = _ids(g.eos_token_id)
        pad = g.pad_token_id if g.pad_token_id is not None else (eos[0] if eos else 0)
        if attention_mask is None:
            if g.pad_token_id is not None and (input_ids == g.pad_token_id).any().item() and g.pad_token_id not in eos:
                attention_mask = (input_ids != g.pad_token_id).long()
            else:
                attention_mask = vp.ones(tuple(input_ids.shape), dtype=vp.long)
        attention_mask = vp.as_tensor(attention_mask).long()
        T0 = input_ids.shape[1]
        max_new = g.max_new_tokens if g.max_new_tokens is not None else max(0, g.max_length - T0)
        nrs = max(1, int(g.num_return_sequences or 1))
        with vp.no_grad():
            if g.num_beams and g.num_beams > 1:
                out = self._beam_search(input_ids, attention_mask, g, max_new, eos, pad, nrs)
            else:
                if nrs > 1:
                    input_ids = input_ids.repeat_interleave(nrs, 0)
                    attention_mask = attention_mask.repeat_interleave(nrs, 0)
                out = self._sample(input_ids, attention_mask, g, max_new, eos, pad, streamer, logits_processor, stopping_criteria)
        if g.return_dict_in_generate:
            from .modeling_outputs import GenerateDecoderOnlyOutput
            return GenerateDecoderOnlyOutput(sequences=out)
        return out

    def _step(self, ids, mask, cache, use_cache):
        inp = self.prepare_inputs_for_generation(ids, past_key_values=cache if use_cache else None, attention_mask=mask)
        if not use_cache:
            inp['use_cache'] = False
            inp['past_key_values'] = None
        out = self(**inp, return_dict=True)
        return out.logits[:, -1, :].float(), out.past_key_values if use_cache else None

    def _sample(self, ids, mask, g, max_new, eos, pad, streamer=None, logits_processor=None, stopping_criteria=None):
        use_cache = g.use_cache is not False and getattr(self, '_supports_cache', True)
        cache = DynamicCache() if use_cache else None
        N = ids.shape[0]
        done = vp.zeros((N,), dtype=vp.bool)
        if streamer is not None:
            streamer.put(ids.cpu())
        for step in range(max_new):
            logits, cache = self._step(ids, mask, cache, use_cache)
            logits = _apply_processors(logits, ids, g, step, eos)
            if logits_processor:
                for p in logits_processor:
                    logits = p(ids, logits)
            if g.do_sample:
                logits = _warp(logits, g)
                nxt = vp.multinomial(logits.softmax(-1), 1).squeeze(1)
            else:
                nxt = logits.argmax(-1)
            nxt = vp.where(done, vp.full_like(nxt, pad), nxt)
            ids = vp.cat([ids, nxt.unsqueeze(1)], 1)
            mask = vp.cat([mask, vp.ones((N, 1), dtype=mask.dtype)], 1)
            if streamer is not None:
                streamer.put(nxt.cpu())
            if eos:
                hit = vp.zeros((N,), dtype=vp.bool)
                for e in eos:
                    hit = hit | (nxt == e)
                done = done | hit
                if done.all().item():
                    break
            if stopping_criteria is not None and any(bool(vp.as_tensor(c(ids, logits)).all().item()) for c in stopping_criteria):
                break
        if streamer is not None:
            streamer.end()
        return ids

    def _beam_search(self, ids, mask, g, max_new, eos, pad, nrs):
        """Beam search with transformers' length-normalized scores (sum log p / length ** length_penalty)."""
        B, T0 = ids.shape
        K = g.num_beams
        lp = g.length_penalty
        ids = ids.repeat_interleave(K, 0)
        mask = mask.repeat_interleave(K, 0)
        use_cache = g.use_cache is not False
        cache = DynamicCache() if use_cache else None
        scores = vp.tensor([[0.0] + [-1e9] * (K - 1)] * B).reshape(-1)
        finished = [[] for _ in range(B)]
        closed = [False] * B
        for step in range(max_new):
            logits, cache = self._step(ids, mask, cache, use_cache)
            logits = _apply_processors(logits, ids, g, step, eos)
            logp = logits.log_softmax(-1)
            V = logp.shape[-1]
            cand = (scores.unsqueeze(1) + logp).reshape(B, K * V)
            top_s, top_i = vp.topk(cand, 2 * K, dim=-1)
            top_s, top_i = top_s.tolist(), top_i.tolist()
            new_src, new_tok, new_sc = [], [], []
            cur_len = ids.shape[1] - T0 + 1
            for b in range(B):
                picked = []
                for s, i in zip(top_s[b], top_i[b]):
                    beam, tok = divmod(i, V)
                    if closed[b]:
                        break
                    if eos and tok in eos:
                        seq = ids[b * K + beam].tolist() + [tok]
                        finished[b].append((s / (cur_len ** lp), seq))
                        continue
                    picked.append((b * K + beam, tok, s))
                    if len(picked) == K:
                        break
                while len(picked) < K:
                    picked.append((b * K, pad, -1e9))
                if len(finished[b]) >= K:
                    finished[b].sort(key=lambda x: -x[0])
                    finished[b] = finished[b][:K]
                    best_open = max(p[2] for p in picked) / (cur_len ** lp)
                    if g.early_stopping is True or finished[b][-1][0] >= best_open:
                        closed[b] = True
                for src, tok, s in picked:
                    new_src.append(src)
                    new_tok.append(tok)
                    new_sc.append(s)
            src = vp.tensor(new_src, dtype=vp.long)
            ids = vp.cat([ids.index_select(0, src), vp.tensor(new_tok, dtype=vp.long).unsqueeze(1)], 1)
            mask = vp.cat([mask.index_select(0, src), vp.ones((B * K, 1), dtype=mask.dtype)], 1)
            scores = vp.tensor(new_sc)
            if cache is not None:
                cache.reorder_cache(src)
            if all(closed):
                break
        rows = []
        cur_len = ids.shape[1] - T0
        sc = scores.tolist()
        for b in range(B):
            pool = list(finished[b])
            if not closed[b]:
                pool += [(sc[b * K + j] / (max(1, cur_len) ** lp), ids[b * K + j].tolist()) for j in range(K)]
            pool.sort(key=lambda x: -x[0])
            rows += [s for _, s in pool[:nrs]]
        L = max(len(r) for r in rows)
        return vp.tensor([r + [pad] * (L - len(r)) for r in rows], dtype=vp.long)
