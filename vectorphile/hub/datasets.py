"""Hugging Face Hub datasets, read from the Parquet copy the Hub keeps of each one (no datasets library, no code from the repo)."""
import json
import re
import urllib.error
import urllib.parse
import urllib.request

from . import _hf_token, hf_hub_download

SERVER = 'https://datasets-server.huggingface.co'


def _api(path, repo, config=None, token=None):
    q = {'dataset': repo, **({'config': config} if config else {})}
    headers = {'User-Agent': 'vectorphile'}
    tok = _hf_token(token)
    if tok:
        headers['Authorization'] = f'Bearer {tok}'
    try:
        with urllib.request.urlopen(urllib.request.Request(f'{SERVER}/{path}?{urllib.parse.urlencode(q)}', headers=headers), timeout=60) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        try:
            msg = json.load(e).get('error', '')
        except (ValueError, AttributeError):
            msg = ''
        if e.code in (401, 403, 404):
            raise FileNotFoundError(f'{repo} was not found on Hugging Face, or it is private or gated (then set HF_TOKEN). {msg}'.strip()) from None
        raise OSError(f'Hugging Face could not serve {repo}: {msg or e}') from None


def _slice(spec):
    m = re.fullmatch(r'([^\[\]+]+?)(?:\[(-?\d+%?)?:(-?\d+%?)?\])?', spec.strip())
    if not m:
        raise ValueError(f'split {spec!r} is not understood; use a name such as train, or train[:1000]')
    return m.groups()


def load_dataset(repo, config=None, split=None, max_rows=None, columns=None, token=None, report=lambda *_: None):
    """[(split, {column: values}, rows)], features. features maps each column to the Hub's description of it ({'_type': 'ClassLabel',
    'names': [...]}, {'_type': 'Image'}, {'_type': 'Value', 'dtype': 'string'}, ...). Struct fields are columns named 'struct.field',
    so an image's file is in 'image.bytes'. max_rows is shared evenly between the splits; list columns are left out."""
    from vectorphile.io.parquet import read_parquet_columns
    files = _api('parquet', repo, config, token).get('parquet_files') or []
    if not files:
        raise OSError(f'Hugging Face has no Parquet copy of {repo}')
    configs = list(dict.fromkeys(f['config'] for f in files))
    if config is None:
        if len(configs) > 1 and 'default' not in configs:
            raise ValueError(f'{repo} has several configurations; choose one of: {", ".join(configs[:40])}')
        config = 'default' if 'default' in configs else configs[0]
    files = [f for f in files if f['config'] == config]
    if not files:
        raise ValueError(f'{repo} has no configuration {config!r}; it has: {", ".join(configs[:40])}')
    features = _api('info', repo, config, token).get('dataset_info', {}).get('features') or {}
    names = list(dict.fromkeys(f['split'] for f in files))
    want = [_slice(s) for s in split.split('+')] if split else [(n, None, None) for n in names]
    for n, _, _ in want:
        if n not in names:
            raise ValueError(f'{repo} has no split {n!r}; it has: {", ".join(names)}')
    per, parts = max(1, int(max_rows) // len(want)) if max_rows else None, []
    for n, lo, hi in want:
        shards, cols, rows = [f for f in files if f['split'] == n], {}, 0
        plain = lo is None and (hi is None or (not hi.endswith('%') and int(hi) >= 0))
        need = min((int(v) for v in (per, hi) if v is not None), default=None) if plain else None
        for i, f in enumerate(shards):
            if need is not None and rows >= need:
                break
            report(f'Downloading {n}' + (f' ({i + 1} of {len(shards)})' if len(shards) > 1 else ''))
            path = urllib.parse.unquote(f['url'].split('/resolve/', 1)[1]).split('refs/convert/parquet/', 1)[1]
            got, meta = read_parquet_columns(hf_hub_download(repo, path, revision='refs/convert/parquet', repo_type='dataset', token=token), columns, skip_lists=True)
            for k, v in got.items():
                cols.setdefault(k, []).append(v)
            rows += meta['num_rows']
        cols = {k: _join(v) for k, v in cols.items()}
        at = lambda v, d: d if v is None else rows * int(v[:-1]) // 100 if v.endswith('%') else int(v)
        s = slice(at(lo, 0), at(hi, rows))
        idx = range(rows)[s][:per]
        if len(idx) < rows:
            cols = {k: v[idx.start:idx.stop] for k, v in cols.items()}
        parts.append((n, cols, len(idx)))
    return parts, features


def _join(pieces):
    if len(pieces) == 1:
        return pieces[0]
    if all(hasattr(p, 'dtype') for p in pieces):
        import vectorphile.numpy as vnp
        return vnp.concatenate(pieces)
    return [v for p in pieces for v in (p.tolist() if hasattr(p, 'tolist') else p)]
