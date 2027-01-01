"""Isotonic regression: the best fit that never goes down (or never goes up)."""
from vectorphile.ml._arr import BaseEstimator, RegressorMixin, TransformerMixin, column, fitted, np, warnings


def isotonic_regression(y, *, sample_weight=None, y_min=None, y_max=None, increasing=True):
    """Pool-adjacent-violators: neighbours in the wrong order are merged into their weighted mean"""
    y = column(y).tolist(); w = [1.0] * len(y) if sample_weight is None else column(sample_weight, len(y), 'sample_weight').tolist()
    if not increasing: y, w = y[::-1], w[::-1]
    mean, weight, size = [], [], []
    for v, u in zip(y, w):
        mean.append(v); weight.append(u); size.append(1)
        while len(mean) > 1 and mean[-2] >= mean[-1]:
            m, u2, k = mean.pop(), weight.pop(), size.pop(); t = weight[-1] + u2
            mean[-1] = (mean[-1] * weight[-1] + m * u2) / t if t else mean[-1]; weight[-1] = t; size[-1] += k
    out = [m for m, k in zip(mean, size) for _ in range(k)]
    out = np.asarray(out if increasing else out[::-1], dtype='float64')
    if y_min is not None or y_max is not None: out = np.clip(out, -np.inf if y_min is None else y_min, np.inf if y_max is None else y_max)
    return out


def check_increasing(x, y):
    """Whether y tends to rise with x (the sign of Spearman's correlation); warns when its 95% interval holds zero"""
    from vectorphile.scipy.stats import spearmanr
    rho = float(spearmanr(x, y)[0]); n = len(x)
    if rho not in (-1.0, 1.0) and n > 3:
        import math
        f = 0.5 * math.log((1 + rho) / (1 - rho)); s = 1 / math.sqrt(n - 3); lo, hi = math.tanh(f - 1.96 * s), math.tanh(f + 1.96 * s)
        if (lo > 0) != (hi > 0): warnings.warn('Confidence interval of the Spearman correlation coefficient spans zero. Determination of ``increasing`` may be suspect.')
    return rho >= 0


class IsotonicRegression(RegressorMixin, TransformerMixin, BaseEstimator):
    def __init__(self, *, y_min=None, y_max=None, increasing=True, out_of_bounds='nan'):
        self.y_min, self.y_max, self.increasing, self.out_of_bounds = y_min, y_max, increasing, out_of_bounds

    def fit(self, X, y, sample_weight=None):
        x = column(X, name='X'); y = column(y, len(x)); w = np.ones(len(x)) if sample_weight is None else column(sample_weight, len(x), 'sample_weight')
        self.increasing_ = check_increasing(x, y) if self.increasing == 'auto' else self.increasing
        keep = w > 0; x, y, w = x[keep], y[keep], w[keep]
        o = np.lexsort((y, x)); x, y, w = x[o].tolist(), y[o].tolist(), w[o].tolist(); ux, uy, uw = [], [], []
        for a, b, c in zip(x, y, w):                                              # equal x values become one point
            if ux and a - ux[-1] < 2.220446049250313e-16: uy[-1] += b * c; uw[-1] += c
            else: ux.append(a); uy.append(b * c); uw.append(c)
        v = isotonic_regression([a / b for a, b in zip(uy, uw)], sample_weight=uw, y_min=self.y_min, y_max=self.y_max, increasing=self.increasing_).tolist()
        self.X_min_, self.X_max_ = ux[0], ux[-1]
        k = [i for i in range(len(v)) if i in (0, len(v) - 1) or v[i] != v[i - 1] or v[i] != v[i + 1]]      # points inside a flat stretch say nothing
        self.X_thresholds_, self.y_thresholds_ = np.asarray([ux[i] for i in k]), np.asarray([v[i] for i in k]); self.n_features_in_ = 1
        return self

    def predict(self, T):
        fitted(self, 'X_thresholds_'); T = column(T, name='T')
        if self.out_of_bounds not in ('nan', 'clip', 'raise'): raise ValueError("The argument ``out_of_bounds`` must be in 'nan', 'clip', 'raise'.")
        outside = (T < self.X_min_) | (T > self.X_max_)
        if self.out_of_bounds == 'raise' and bool(outside.any()): raise ValueError('A value in x_new is outside the interpolation range.')
        p = np.interp(T, self.X_thresholds_, self.y_thresholds_)
        return np.where(outside, float('nan'), p) if self.out_of_bounds == 'nan' else p

    def transform(self, T): return self.predict(T)
    def get_feature_names_out(self, input_features=None): return np.asarray(['isotonicregression0'], dtype=object)
