"""Fewer columns with the distances between rows nearly kept (Johnson-Lindenstrauss)."""
import math

from vectorphile.ml._arr import BaseEstimator, ClassNamePrefixFeaturesOutMixin, TransformerMixin, fitted, np, rng, same_width, table, warnings
from vectorphile.ml.model_selection import sample_without_replacement


def johnson_lindenstrauss_min_dim(n_samples, *, eps=0.1):
    """Columns enough to keep every distance between n_samples rows within a factor 1 ± eps"""
    e, n = np.asarray(eps, dtype='float64'), np.asarray(n_samples, dtype='float64')
    if bool((e <= 0).any()) or bool((e >= 1).any()): raise ValueError(f'The JL bound is defined for eps in ]0, 1[, got {eps!r}')
    if bool((n <= 0).any()): raise ValueError(f'The JL bound is defined for n_samples greater than zero, got {n_samples!r}')
    v = np.floor(4 * np.log(n) / (e ** 2 / 2 - e ** 3 / 3)).astype('int64'); return int(v) if v.ndim == 0 else v


class _Projection(ClassNamePrefixFeaturesOutMixin, TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        X = table(X); n, p = X.shape; self.n_features_in_ = p
        if self.n_components == 'auto':
            self.n_components_ = k = johnson_lindenstrauss_min_dim(n, eps=self.eps)
            if not 0 < k <= p: raise ValueError(f'eps={self.eps} and n_samples={n} lead to a target dimension of {k} which is ' + ('invalid' if k <= 0 else f'larger than the original space with n_features={p}'))
        else:
            self.n_components_ = k = self.n_components
            if k > p: warnings.warn(f'The number of components is higher than the number of features: n_features < n_components ({p} < {k}).The dimensionality of the problem will not be reduced.')
        self.components_ = self._matrix(k, p); self._n_features_out = k
        if self.compute_inverse_components: self.inverse_components_ = np.linalg.pinv(self.components_)
        return self
    def transform(self, X): fitted(self, 'components_'); return same_width(self, table(X)) @ self.components_.T
    def inverse_transform(self, X): fitted(self, 'components_'); return table(X) @ (self.inverse_components_ if self.compute_inverse_components else np.linalg.pinv(self.components_)).T


class GaussianRandomProjection(_Projection):
    def __init__(self, n_components='auto', *, eps=0.1, compute_inverse_components=False, random_state=None): self.n_components, self.eps, self.compute_inverse_components, self.random_state = n_components, eps, compute_inverse_components, random_state
    def _matrix(self, k, p): return rng(self.random_state).normal(loc=0.0, scale=1 / math.sqrt(k), size=(k, p))


class SparseRandomProjection(_Projection):
    """Mostly zeros, with ±sqrt(1 / density / n_components) elsewhere; density is 1 / sqrt(columns) unless given"""
    def __init__(self, n_components='auto', *, density='auto', eps=0.1, dense_output=False, compute_inverse_components=False, random_state=None): self.n_components, self.density, self.eps, self.dense_output, self.compute_inverse_components, self.random_state = n_components, density, eps, dense_output, compute_inverse_components, random_state
    def _matrix(self, k, p):
        r = rng(self.random_state); self.density_ = d = 1 / math.sqrt(p) if self.density == 'auto' else self.density
        if not 0 < d <= 1: raise ValueError(f'Expected density in range ]0, 1], got: {d!r}')
        if d == 1: return (r.binomial(1, 0.5, size=(k, p)) * 2 - 1) / math.sqrt(k)
        at = [sample_without_replacement(p, int(r.binomial(p, d)), r) for _ in range(k)]; s = (r.binomial(1, 0.5, size=sum(map(len, at))) * 2 - 1).tolist(); M = [[0.0] * p for _ in range(k)]; i = 0
        for row, cols in zip(M, at):
            for c in cols: row[c] = s[i] * math.sqrt(1 / d) / math.sqrt(k); i += 1
        return np.asarray(M)
