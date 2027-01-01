"""Features whose dot products come close to a kernel, so that a linear model can stand in for a kernel one."""
import math

from vectorphile.ml._arr import BaseEstimator, ClassNamePrefixFeaturesOutMixin, TransformerMixin, fitted, np, rng, same_width, table, warnings
from vectorphile.ml.pairwise import pairwise_kernels


class _Sampler(ClassNamePrefixFeaturesOutMixin, TransformerMixin, BaseEstimator):
    def _project(self, X): P = np.cos(X @ self.random_weights_ + self.random_offset_); return P * math.sqrt(2.0 / self.n_components)
    def _in(self, X): fitted(self, 'n_features_in_'); return same_width(self, table(X))


class RBFSampler(_Sampler):
    """Random Fourier features of the RBF kernel"""
    def __init__(self, *, gamma=1.0, n_components=100, random_state=None): self.gamma, self.n_components, self.random_state = gamma, n_components, random_state
    def fit(self, X, y=None):
        X = table(X); r = rng(self.random_state); v = float(X.var()); self.n_features_in_ = p = X.shape[1]; self._gamma = (1 / (p * v) if v else 1.0) if self.gamma == 'scale' else self.gamma
        self.random_weights_ = math.sqrt(2 * self._gamma) * r.normal(size=(p, self.n_components)); self.random_offset_ = r.uniform(0, 2 * math.pi, size=self.n_components); self._n_features_out = self.n_components; return self
    def transform(self, X): return self._project(self._in(X))


class SkewedChi2Sampler(_Sampler):
    def __init__(self, *, skewedness=1.0, n_components=100, random_state=None): self.skewedness, self.n_components, self.random_state = skewedness, n_components, random_state
    def fit(self, X, y=None):
        X = table(X); r = rng(self.random_state); self.n_features_in_ = p = X.shape[1]; self.random_weights_ = np.log(np.tan(math.pi / 2 * r.uniform(size=(p, self.n_components)))) / math.pi
        self.random_offset_ = r.uniform(0, 2 * math.pi, size=self.n_components); self._n_features_out = self.n_components; return self
    def transform(self, X):
        X = self._in(X)
        if bool((X <= -self.skewedness).any()): raise ValueError('X may not contain entries smaller than -skewedness.')
        return self._project(np.log(X + self.skewedness))


class AdditiveChi2Sampler(TransformerMixin, BaseEstimator):
    def __init__(self, *, sample_steps=2, sample_interval=None): self.sample_steps, self.sample_interval = sample_steps, sample_interval
    def fit(self, X, y=None):
        X = table(X)
        if bool((X < 0).any()): raise ValueError('Negative values in data passed to X in AdditiveChi2Sampler.fit')
        if self.sample_interval is None and self.sample_steps not in (1, 2, 3): raise ValueError('If sample_steps is not in [1, 2, 3], you need to provide sample_interval')
        self.n_features_in_ = X.shape[1]; return self

    def transform(self, X):
        fitted(self, 'n_features_in_'); X = same_width(self, table(X)); h = self.sample_interval or {1: 0.8, 2: 0.5, 3: 0.4}[self.sample_steps]
        if bool((X < 0).any()): raise ValueError('Negative values in data passed to X in AdditiveChi2Sampler.transform')
        lx = h * np.log(np.where(X > 0, X, 1.0)); out = [np.sqrt(X * h)]
        for j in range(1, self.sample_steps): f = np.sqrt(2 * X * h / math.cosh(math.pi * j * h)); out += [f * np.cos(j * lx), f * np.sin(j * lx)]
        return np.concatenate(out, axis=1)

    def get_feature_names_out(self, input_features=None):
        f = list(input_features) if input_features is not None else [f'x{i}' for i in range(self.n_features_in_)]; n = 'additivechi2sampler'
        return np.asarray([f'{n}_{v}_sqrt' for v in f] + [f'{n}_{v}_{s}{j}' for j in range(1, self.sample_steps) for s in ('cos', 'sin') for v in f], dtype=object)


class PolynomialCountSketch(_Sampler):
    """The polynomial kernel by count sketches multiplied in the Fourier domain"""
    def __init__(self, *, gamma=1.0, degree=2, coef0=0, n_components=100, random_state=None): self.gamma, self.degree, self.coef0, self.n_components, self.random_state = gamma, degree, coef0, n_components, random_state
    def fit(self, X, y=None):
        X = table(X); r = rng(self.random_state); self.n_features_in_ = X.shape[1]; p = X.shape[1] + (self.coef0 != 0); self.indexHash_ = r.randint(0, high=self.n_components, size=(self.degree, p)); self.bitHash_ = r.choice([-1, 1], size=(self.degree, p)); self._n_features_out = self.n_components; return self
    def transform(self, X):
        X = self._in(X) * math.sqrt(self.gamma); X = np.concatenate([X, np.full((X.shape[0], 1), math.sqrt(self.coef0))], axis=1) if self.coef0 != 0 else X; F = None
        for d in range(self.degree):
            H = np.zeros((X.shape[1], self.n_components)); H[np.arange(X.shape[1]), self.indexHash_[d]] = self.bitHash_[d].astype('float64'); f = np.fft.fft(X @ H, axis=1); F = f if F is None else F * f
        return np.real(np.fft.ifft(F, axis=1))


class Nystroem(ClassNamePrefixFeaturesOutMixin, TransformerMixin, BaseEstimator):
    """The kernel against a random choice of the training rows"""
    def __init__(self, kernel='rbf', *, gamma=None, coef0=None, degree=None, kernel_params=None, n_components=100, random_state=None, n_jobs=None): self.kernel, self.gamma, self.coef0, self.degree, self.kernel_params, self.n_components, self.random_state, self.n_jobs = kernel, gamma, coef0, degree, kernel_params, n_components, random_state, n_jobs
    def _k(self, X, Y=None):
        own = {k: v for k, v in dict(gamma=self.gamma, coef0=self.coef0, degree=self.degree).items() if v is not None}
        if own and (callable(self.kernel) or self.kernel == 'precomputed'): raise ValueError("Don't pass gamma, coef0 or degree to Nystroem if using a callable or precomputed kernel")
        return pairwise_kernels(X, Y, self.kernel, filter_params=not callable(self.kernel), **(self.kernel_params or {}), **own)
    def fit(self, X, y=None):
        X = table(X); n = len(X); k = min(n, self.n_components); self.n_features_in_ = X.shape[1]
        if self.n_components > n: warnings.warn('n_components > n_samples. This is not possible.\nn_components was set to n_samples, which results in inefficient evaluation of the full kernel.')
        self.component_indices_ = rng(self.random_state).permutation(n)[:k]; self.components_ = X[self.component_indices_]; U, s, Vt = np.linalg.svd(self._k(self.components_)); self.normalization_ = U / np.sqrt(np.maximum(s, 1e-12)) @ Vt; self._n_features_out = k; return self
    def transform(self, X): fitted(self, 'components_'); return self._k(same_width(self, table(X)), self.components_) @ self.normalization_.T
