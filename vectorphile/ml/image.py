"""Patches of pictures and the graph of neighbouring pixels."""
import vectorphile.numpy as np
from vectorphile.ml._arr import BaseEstimator, TransformerMixin, rng

__all__ = ['extract_patches_2d', 'reconstruct_from_patches_2d', 'PatchExtractor', 'grid_to_graph', 'img_to_graph']


def _count(h, w, ph, pw, most):
    n = (h - ph + 1) * (w - pw + 1)
    if not most: return n
    if isinstance(most, int): return min(most, n)
    if 0 < most < 1: return int(most * n)
    raise ValueError(f'Invalid value for max_patches: {most!r}')


def extract_patches_2d(image, patch_size, *, max_patches=None, random_state=None):
    """Every patch of a picture, or max_patches of them drawn at random"""
    image = np.asarray(image); h, w = image.shape[:2]; ph, pw = patch_size
    if ph > h: raise ValueError('Height of the patch should be less than the height of the image.')
    if pw > w: raise ValueError('Width of the patch should be less than the width of the image.')
    n = _count(h, w, ph, pw, max_patches)
    if max_patches: g = rng(random_state); i = g.randint(h - ph + 1, size=n); j = g.randint(w - pw + 1, size=n)
    else: i = np.repeat(np.arange(h - ph + 1), w - pw + 1); j = np.tile(np.arange(w - pw + 1), h - ph + 1)
    return image[i[:, None, None] + np.arange(ph)[None, :, None], j[:, None, None] + np.arange(pw)[None, None, :]]


def reconstruct_from_patches_2d(patches, image_size):
    """The picture whose patches these are: where they overlap, their mean"""
    patches = np.asarray(patches); h, w = image_size[:2]; ph, pw = patches.shape[1:3]; nh, nw = h - ph + 1, w - pw + 1; out = np.zeros(tuple(image_size)); P = patches.reshape((nh, nw) + tuple(patches.shape[1:])).astype('float64')
    for a in range(ph):
        for b in range(pw): out[a:a + nh, b:b + nw] += P[:, :, a, b]        # the pixel (a, b) of every patch at once
    times = lambda n, p, k: np.minimum(np.minimum(np.arange(1, n + 1), n - np.arange(n)), min(p, k)).astype('float64')
    c = times(h, ph, nh)[:, None] * times(w, pw, nw)[None]
    return out / (c if out.ndim == 2 else c[:, :, None])


class PatchExtractor(TransformerMixin, BaseEstimator):
    """The patches of a set of pictures; without patch_size a tenth of their height and width"""
    def __init__(self, *, patch_size=None, max_patches=None, random_state=None): self.patch_size = patch_size; self.max_patches = max_patches; self.random_state = random_state
    def fit(self, X, y=None): return self

    def transform(self, X):
        X = np.asarray(X); g = rng(self.random_state); size = (X.shape[1] // 10, X.shape[2] // 10) if self.patch_size is None else tuple(self.patch_size)
        if len(size) != 2: raise ValueError(f'patch_size must be a tuple of two integers. Got {self.patch_size} instead.')
        out = np.concatenate([extract_patches_2d(im, size, max_patches=self.max_patches, random_state=g) for im in X]).astype('float64')
        return out[..., 0] if out.ndim == 4 and out.shape[-1] == 1 else out


def _graph(shape, mask, img, return_as, dtype):
    from vectorphile.scipy.sparse import coo_matrix
    at = np.arange(int(np.prod(np.asarray(shape)))).reshape(shape); a = np.concatenate([at[:, :, :-1].reshape(-1), at[:, :-1].reshape(-1), at[:-1].reshape(-1)]); b = np.concatenate([at[:, :, 1:].reshape(-1), at[:, 1:].reshape(-1), at[1:].reshape(-1)])
    flat = None if img is None else img.reshape(-1); weight = np.ones(len(a), dtype=dtype or 'int64') if img is None else np.abs(flat[a] - flat[b]); own = np.ones(at.size, dtype=dtype or 'int64') if img is None else flat
    if mask is not None:
        keep = np.asarray(mask).astype('bool').reshape(-1); new = np.cumsum(keep.astype('int64')) - 1; use = keep[a] & keep[b]; a, b, weight, own = new[a[use]], new[b[use]], weight[use], own[keep]
    d = np.arange(len(own)); v = np.concatenate([weight, weight, own]); G = coo_matrix((v.astype(dtype) if dtype else v, (np.concatenate([a, b, d]), np.concatenate([b, a, d]))), shape=(len(own), len(own)))
    return G.toarray() if return_as in (np.ndarray, 'array') else return_as(G) if callable(return_as) else G


def grid_to_graph(n_x, n_y, n_z=1, *, mask=None, return_as=None, dtype=None):
    """Which pixels of a grid touch: a sparse table with 1 for neighbours and for a pixel with itself"""
    return _graph((n_x, n_y, n_z), mask, None, return_as, dtype)


def img_to_graph(img, *, mask=None, return_as=None, dtype=None):
    """Neighbouring pixels of a picture, weighted by how much their values differ"""
    img = np.asarray(img); return _graph(tuple(np.atleast_3d(img).shape), mask, img, return_as, dtype)
