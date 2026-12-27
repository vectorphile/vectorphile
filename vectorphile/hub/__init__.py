"""Model Hub — save, load, and share vectorphile models."""
from __future__ import annotations
import os
import json
import pickle
import hashlib
import math
from pathlib import Path
from typing import Any, Dict, Optional

_HUB_DIR = Path.home() / '.vectorphile' / 'hub'


def _ensure_hub():
    _HUB_DIR.mkdir(parents=True, exist_ok=True)


# ── Save / Load ───────────────────────────────────────────────────────────────

def save_model(model: Any, name: str, version: str = '1.0.0',
               metadata: Optional[Dict] = None, path: Optional[str] = None) -> str:
    """Save any vectorphile model to disk.

    Returns the saved path.
    """
    _ensure_hub()
    save_dir = Path(path) if path else _HUB_DIR / name / version
    save_dir.mkdir(parents=True, exist_ok=True)

    model_path = save_dir / 'model.pkl'
    with open(model_path, 'wb') as f:
        pickle.dump(model, f, protocol=4)

    meta = {
        'name': name,
        'version': version,
        'class': type(model).__name__,
        'module': type(model).__module__,
        **(metadata or {}),
    }
    # Save parameters separately if model has params
    if hasattr(model, 'parameters'):
        params = {}
        for i, p in enumerate(model.parameters()):
            d = p._data if hasattr(p, '_data') else p
            flat = d.to_flat_list() if hasattr(d, 'to_flat_list') else list(d) if hasattr(d, '__iter__') else [float(d)]
            sh = d.shape if hasattr(d, 'shape') else (len(flat),)
            params[f'param_{i}'] = {'flat': flat, 'shape': list(sh)}
        if params:
            with open(save_dir / 'params.pkl', 'wb') as _pf:
                pickle.dump(params, _pf, protocol=4)
            meta['has_params'] = True

    with open(save_dir / 'metadata.json', 'w') as f:
        json.dump(meta, f, indent=2)

    checksum = _file_hash(model_path)
    meta['checksum'] = checksum
    with open(save_dir / 'metadata.json', 'w') as f:
        json.dump(meta, f, indent=2)

    return str(model_path)


def load_model(name: str, version: str = '1.0.0', path: Optional[str] = None) -> Any:
    """Load a vectorphile model from disk."""
    load_dir = Path(path) if path else _HUB_DIR / name / version
    model_path = load_dir / 'model.pkl'
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found at {model_path}. "
                                f"Save it first with vp.hub.save_model()")
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    return model


def save_checkpoint(model: Any, path: str, metadata: Optional[Dict] = None) -> str:
    """Save a model checkpoint to a file path."""
    import pickle
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'wb') as f:
        pickle.dump({'model': model, 'metadata': metadata or {}}, f, protocol=4)
    return path


def load_checkpoint(path: str) -> Any:
    """Load a model checkpoint from a file path."""
    import pickle
    with open(path, 'rb') as f:
        data = pickle.load(f)
    if isinstance(data, dict) and 'model' in data:
        return data['model']
    return data


def save_weights(model: Any, path: str) -> None:
    """Save only the weights/parameters of a model."""
    if not hasattr(model, 'parameters'):
        raise AttributeError("Model does not have a parameters() method")
    params = {}
    for i, p in enumerate(model.parameters()):
        d = p._data if hasattr(p, '_data') else p
        flat = d.to_flat_list() if hasattr(d, 'to_flat_list') else list(d) if hasattr(d, '__iter__') else [float(d)]
        sh = d.shape if hasattr(d, 'shape') else (len(flat),)
        params[f'param_{i}'] = {'flat': flat, 'shape': list(sh)}
    with open(path, 'wb') as f:
        pickle.dump(params, f, protocol=4)


def load_weights(model: Any, path: str) -> None:
    """Load weights into an existing model (in-place)."""
    if not hasattr(model, 'parameters'):
        raise AttributeError("Model does not have a parameters() method")
    with open(path, 'rb') as f:
        data = pickle.load(f)
    from vectorphile._core.ndarray import array as _nd_array
    params = list(model.parameters())
    for i, p in enumerate(params):
        key = f'param_{i}'
        if key in data and hasattr(p, '_data'):
            entry = data[key]
            if isinstance(entry, dict):
                p._data = _nd_array(entry['flat'], dtype='float32').reshape(tuple(entry['shape']))
            else:
                flat = entry.to_flat_list() if hasattr(entry, 'to_flat_list') else list(entry)
                p._data = _nd_array(flat, dtype='float32')


# ── Registry / listing ────────────────────────────────────────────────────────

def list_local_models() -> list:
    """List all models saved in the local hub."""
    _ensure_hub()
    models = []
    for name_dir in _HUB_DIR.iterdir():
        if name_dir.is_dir():
            for ver_dir in name_dir.iterdir():
                meta_file = ver_dir / 'metadata.json'
                if meta_file.exists():
                    with open(meta_file) as f:
                        meta = json.load(f)
                    models.append(meta)
    return models


def delete_model(name: str, version: str = '1.0.0') -> None:
    """Remove a model from the local hub."""
    import shutil
    target = _HUB_DIR / name / version
    if target.exists():
        shutil.rmtree(target)
        print(f"Deleted {name}@{version}")
    else:
        raise FileNotFoundError(f"Model {name}@{version} not found in local hub")


# ── Checkpoint system ─────────────────────────────────────────────────────────

class Checkpointer:
    """Manage training checkpoints — save best model, resume training."""

    def __init__(self, dirpath: str, monitor: str = 'val_loss',
                 mode: str = 'min', save_top_k: int = 3, verbose: bool = True):
        self.dirpath = Path(dirpath)
        self.dirpath.mkdir(parents=True, exist_ok=True)
        self.monitor = monitor
        self.mode = mode
        self.save_top_k = save_top_k
        self.verbose = verbose
        self._scores: list = []
        self._best = None

    def __call__(self, model: Any, epoch: int, metrics: Dict) -> bool:
        """Call after each epoch. Returns True if this was the best checkpoint."""
        score = metrics.get(self.monitor)
        if score is None:
            return False
        is_better = (self._best is None or
                     (self.mode == 'min' and score < self._best) or
                     (self.mode == 'max' and score > self._best))
        path = self.dirpath / f'epoch_{epoch:04d}_{self.monitor}_{score:.4f}.pkl'
        with open(path, 'wb') as f:
            pickle.dump(model, f, protocol=4)
        self._scores.append((score, path, epoch))
        if is_better:
            self._best = score
            best_path = self.dirpath / 'best.pkl'
            with open(best_path, 'wb') as f:
                pickle.dump(model, f, protocol=4)
            if self.verbose:
                print(f"[Checkpoint] Epoch {epoch}: {self.monitor}={score:.4f} (new best)")
        # Prune old checkpoints
        if self.mode == 'min':
            self._scores.sort(key=lambda x: x[0])
        else:
            self._scores.sort(key=lambda x: x[0], reverse=True)
        while len(self._scores) > self.save_top_k:
            _, old_path, _ = self._scores.pop()
            if old_path.exists() and old_path.name != 'best.pkl':
                old_path.unlink()
        return is_better

    def load_best(self) -> Any:
        best_path = self.dirpath / 'best.pkl'
        if not best_path.exists():
            raise FileNotFoundError("No best checkpoint found. Run training first.")
        with open(best_path, 'rb') as f:
            return pickle.load(f)

    def load_latest(self) -> Any:
        if not self._scores:
            raise FileNotFoundError("No checkpoints recorded in this session.")
        latest_path = max(self.dirpath.glob('epoch_*.pkl'),
                          key=lambda p: p.stat().st_mtime)
        with open(latest_path, 'rb') as f:
            return pickle.load(f)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _file_hash(path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()[:16]


def model_card(model: Any, name: str = '', description: str = '',
               metrics: Optional[Dict] = None) -> str:
    """Generate a text model card for documentation."""
    lines = [
        f"# Model Card: {name or type(model).__name__}",
        f"\n**Class:** `{type(model).__module__}.{type(model).__name__}`",
    ]
    if description:
        lines.append(f"\n## Description\n{description}")
    if hasattr(model, 'parameters'):
        def _param_size(p):
            d = p._data if hasattr(p, '_data') else p
            sh = d.shape if hasattr(d, 'shape') else (1,)
            return math.prod(sh) if sh else 1
        total = sum(_param_size(p) for p in model.parameters())
        lines.append(f"\n**Parameters:** {total:,}")
    if metrics:
        lines.append("\n## Metrics")
        for k, v in metrics.items():
            lines.append(f"- {k}: {v}")
    return '\n'.join(lines)


# ── torch.hub API: downloads into the same cache PyTorch uses ($TORCH_HOME/hub), so either library reuses the other's files

_hub_dir_override = None


def get_dir() -> str:
    """The hub cache: set_dir(), else $TORCH_HOME/hub, else $XDG_CACHE_HOME/torch/hub, else ~/.cache/torch/hub."""
    if _hub_dir_override: return _hub_dir_override
    home = os.environ.get('TORCH_HOME') or os.path.join(os.environ.get('XDG_CACHE_HOME') or os.path.join(os.path.expanduser('~'), '.cache'), 'torch')
    return os.path.join(home, 'hub')


def set_dir(d) -> None:
    global _hub_dir_override
    _hub_dir_override = os.path.expanduser(os.fspath(d))


def download_url_to_file(url: str, dst: str, hash_prefix: Optional[str] = None, progress: bool = True) -> None:
    """Download url to dst through a temporary file; with hash_prefix, the SHA-256 of the file must start with it."""
    import shutil
    import sys
    import tempfile
    import urllib.request
    dst = os.path.expanduser(os.fspath(dst)); os.makedirs(os.path.dirname(dst) or '.', exist_ok=True)
    req = urllib.request.Request(url, headers={'User-Agent': 'vectorphile'})
    h = hashlib.sha256() if hash_prefix else None
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(dst) or '.', suffix='.partial')
    try:
        with os.fdopen(fd, 'wb') as out, urllib.request.urlopen(req, timeout=60) as r:
            total = int(r.headers.get('Content-Length') or 0); done = 0; last = -1
            while True:
                chunk = r.read(1 << 20)
                if not chunk: break
                out.write(chunk); done += len(chunk)
                if h: h.update(chunk)
                if progress and total:
                    pct = int(100 * done / total)
                    if pct != last and pct % 10 == 0: sys.stderr.write(f'\rDownloading {os.path.basename(dst)}: {pct}%'); last = pct
        if progress and total: sys.stderr.write('\n')
        if h and not h.hexdigest().startswith(hash_prefix):
            raise RuntimeError(f'invalid hash value (expected "{hash_prefix}", got "{h.hexdigest()}")')
        shutil.move(tmp, dst)
    finally:
        if os.path.exists(tmp): os.remove(tmp)


def load_state_dict_from_url(url: str, model_dir: Optional[str] = None, map_location=None, progress: bool = True, check_hash: bool = False,
                             file_name: Optional[str] = None, weights_only: bool = True) -> Dict:
    """The checkpoint at url as vectorphile tensors, downloaded once into model_dir (get_dir()/checkpoints). With check_hash,
    the file name's -<sha256 prefix> part is checked, as torch.hub does."""
    import re
    from urllib.parse import urlparse
    from vectorphile.serialization import load
    model_dir = model_dir or os.path.join(get_dir(), 'checkpoints')
    os.makedirs(model_dir, exist_ok=True)
    fname = file_name or os.path.basename(urlparse(url).path)
    cached = os.path.join(model_dir, fname)
    if not os.path.exists(cached):
        m = re.search(r'-([a-f0-9]*)\.', fname) if check_hash else None
        download_url_to_file(url, cached, m.group(1) if m else None, progress)
    return load(cached, map_location=map_location, weights_only=weights_only)


# ---------------------------------------------------------------- Hugging Face Hub (same cache layout as huggingface_hub)

def hf_cache_dir() -> str:
    """$HF_HUB_CACHE, else $HF_HOME/hub, else ~/.cache/huggingface/hub."""
    if os.environ.get('HF_HUB_CACHE'):
        return os.environ['HF_HUB_CACHE']
    home = os.environ.get('HF_HOME') or os.path.join(os.environ.get('XDG_CACHE_HOME') or os.path.join(os.path.expanduser('~'), '.cache'), 'huggingface')
    return os.path.join(home, 'hub')


def _hf_token(token=None):
    if token and token is not True:
        return token
    for var in ('HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN'):
        if os.environ.get(var):
            return os.environ[var]
    home = os.environ.get('HF_HOME') or os.path.join(os.path.expanduser('~'), '.cache', 'huggingface')
    try:
        with open(os.path.join(home, 'token'), encoding='utf-8') as f:
            return f.read().strip() or None
    except OSError:
        return None


def _repo_folder(repo_id, repo_type='model'):
    return f"{repo_type}s--{repo_id.replace('/', '--')}"


def hf_hub_download(repo_id: str, filename: str, revision: Optional[str] = None, token=None, cache_dir: Optional[str] = None,
                    repo_type: str = 'model', subfolder: Optional[str] = None, local_files_only: bool = False,
                    endpoint: Optional[str] = None) -> str:
    """Path of `filename` from a Hugging Face Hub repository, downloaded once into the cache (snapshots/<commit>/<file>).
    Set HF_HUB_OFFLINE=1 or local_files_only=True to use the cache only."""
    import urllib.error
    import urllib.parse
    import urllib.request
    revision = revision or 'main'
    if subfolder:
        filename = f'{subfolder}/{filename}'
    root = os.path.join(cache_dir or hf_cache_dir(), _repo_folder(repo_id, repo_type))
    ref_file = os.path.join(root, 'refs', revision)

    def cached():
        commit = revision
        if os.path.exists(ref_file):
            with open(ref_file, encoding='utf-8') as f:
                commit = f.read().strip()
        p = os.path.join(root, 'snapshots', commit, *filename.split('/'))
        return p if os.path.exists(p) else None
    def known_missing():
        commit = revision
        if os.path.exists(ref_file):
            with open(ref_file, encoding='utf-8') as f:
                commit = f.read().strip()
        return os.path.exists(os.path.join(root, '.no_exist', commit, *filename.split('/')))
    offline = local_files_only or os.environ.get('HF_HUB_OFFLINE', '').lower() in ('1', 'true', 'yes')
    hit = cached()
    if hit and (offline or len(revision) == 40 or os.path.exists(ref_file)):
        return hit
    if not hit and known_missing():   # a 404 seen before for this commit, recorded as transformers does
        raise FileNotFoundError(f'{filename} not found in {repo_id}@{revision}')
    if offline:
        raise FileNotFoundError(f'{filename} of {repo_id} is not in the cache and the hub is offline')
    base = endpoint or os.environ.get('HF_ENDPOINT') or 'https://huggingface.co'
    prefix = '' if repo_type == 'model' else f'{repo_type}s/'
    url = f"{base}/{prefix}{repo_id}/resolve/{urllib.parse.quote(revision, safe='')}/{urllib.parse.quote(filename)}"
    headers = {'User-Agent': 'vectorphile'}
    tok = _hf_token(token)
    if tok:
        headers['Authorization'] = f'Bearer {tok}'
    req = urllib.request.Request(url, headers=headers, method='HEAD')
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            commit = r.headers.get('X-Repo-Commit') or revision
    except urllib.error.HTTPError as e:
        if e.code in (301, 302, 307, 308):
            commit = e.headers.get('X-Repo-Commit') or revision
        elif e.code == 404:
            commit = e.headers.get('X-Repo-Commit')
            if commit and e.headers.get('X-Error-Code') == 'EntryNotFound':
                marker = os.path.join(root, '.no_exist', commit, *filename.split('/'))
                os.makedirs(os.path.dirname(marker), exist_ok=True)
                open(marker, 'w').close()
                if commit != revision:
                    os.makedirs(os.path.dirname(ref_file), exist_ok=True)
                    with open(ref_file, 'w', encoding='utf-8') as f:
                        f.write(commit)
            raise FileNotFoundError(f'{filename} not found in {repo_id}@{revision}') from None
        elif e.code in (401, 403):
            raise PermissionError(f'{repo_id} is gated or private: set HF_TOKEN') from None
        else:
            raise
    except urllib.error.URLError:
        if hit:
            return hit
        raise
    dst = os.path.join(root, 'snapshots', commit, *filename.split('/'))
    if not os.path.exists(dst):
        _download_with_headers(url, dst, headers)
    if commit != revision:
        os.makedirs(os.path.dirname(ref_file), exist_ok=True)
        with open(ref_file, 'w', encoding='utf-8') as f:
            f.write(commit)
    return dst


def _download_with_headers(url, dst, headers):
    import shutil
    import tempfile
    import urllib.request
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(dst), suffix='.incomplete')
    try:
        with os.fdopen(fd, 'wb') as out, urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120) as r:
            shutil.copyfileobj(r, out, 1 << 20)
        shutil.move(tmp, dst)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def hf_list_files(repo_id: str, revision: Optional[str] = None, token=None, repo_type: str = 'model') -> list:
    """File names in a Hub repository (the cached snapshot's when offline)."""
    import json as _json
    import urllib.request
    revision = revision or 'main'
    base = os.environ.get('HF_ENDPOINT') or 'https://huggingface.co'
    if os.environ.get('HF_HUB_OFFLINE', '').lower() not in ('1', 'true', 'yes'):
        headers = {'User-Agent': 'vectorphile'}
        tok = _hf_token(token)
        if tok:
            headers['Authorization'] = f'Bearer {tok}'
        url = f'{base}/api/{repo_type}s/{repo_id}/revision/{revision}'
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=30) as r:
                return [s['rfilename'] for s in _json.load(r).get('siblings', [])]
        except Exception:
            pass
    root = os.path.join(hf_cache_dir(), _repo_folder(repo_id, repo_type), 'snapshots')
    out = []
    if os.path.isdir(root):
        for snap in os.listdir(root):
            for dp, _, fs in os.walk(os.path.join(root, snap)):
                out += [os.path.relpath(os.path.join(dp, f), os.path.join(root, snap)).replace(os.sep, '/') for f in fs]
    return sorted(set(out))
