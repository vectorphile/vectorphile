"""Lowess: a smooth curve through a scatter of points by local weighted lines (statsmodels.nonparametric.smoothers_lowess)"""
import math

import vectorphile.numpy as np

from ..tools.tools import asfloat

__all__ = ['lowess']

_CHUNK = 2_000_000         # numbers in one block of neighbourhoods


def _plan(xv, delta):
    """Which points get a regression of their own, which repeat the value of an equal x, which are interpolated"""
    out_n = len(xv); fits, copies, lines = [], [], []; i, last = 0, -1
    while True:
        fits.append(i)
        if last < i - 1: lines.append((last, i))
        last = i; k = last; cut = xv[last] + delta
        for k in range(last + 1, out_n):
            if xv[k] > cut: break
            if xv[k] == xv[last]: copies.append((k, i)); last = k
        i = max(k - 1, last + 1)
        if last >= out_n - 1: return fits, copies, lines


def _windows(xs, targets, k):
    """For each target (ascending) the start of its k nearest neighbours in the sorted xs, and the distance to the farthest"""
    n = len(xs); left, right = 0, k; starts, radii = [], []
    for v in targets:
        while right < n and v > (xs[left] + xs[right]) / 2.0: left += 1; right += 1
        starts.append(left); radii.append(max(v - xs[left], xs[right - 1] - v))
    return starts, radii


def _lowess(y, x, xvals, resid_weights, frac, it, delta, given_xvals):
    """The fitted values at xvals and the robustness weights of the observations"""
    if not 0 <= frac <= 1: raise ValueError('Lowess `frac` must be in the range [0,1]!')
    n, out_n = x.shape[0], xvals.shape[0]; k = min(max(int(frac * n + 1e-10), 2), n); xl, xv = x.tolist(), xvals.tolist()
    fits, copies, lines = _plan(xv, delta); starts, radii = _windows(xl, [xv[i] for i in fits], k)
    tv = np.asarray([xv[i] for i in fits]); rad = np.asarray(radii); own = y[fits] if not given_xvals else np.full(len(fits), math.nan); offs = np.arange(k); rows = max(1, _CHUNK // k)
    for _ in range(it + 1):
        parts = []
        for a in range(0, len(fits), rows):
            idx = np.asarray(starts[a:a + rows])[:, None] + offs[None, :]; t = tv[a:a + rows]; r = rad[a:a + rows]; xj = x[idx]
            w = (1.0 - (np.abs(xj - t[:, None]) / np.where(r > 0, r, 1.0)[:, None]) ** 3) ** 3 * resid_weights[idx]
            ok = (np.sum(w > 1e-12, axis=1) >= 2) & (r > 0); w = w / np.where(ok, np.sum(w, axis=1), 1.0)[:, None]
            mx = np.sum(w * xj, axis=1); dx = xj - mx[:, None]; sq = np.maximum(np.sum(w * dx ** 2, axis=1), 1e-12)
            parts.append(np.where(ok, np.sum(w * (1.0 + ((t - mx) / sq)[:, None] * dx) * y[idx], axis=1), own[a:a + rows]))
        fitted = np.concatenate(parts).tolist(); out = [0.0] * out_n
        for i, v in zip(fits, fitted): out[i] = v
        for target, source in copies: out[target] = out[source]
        for last, i in lines:                       # the points skipped because of delta lie on the line between their fitted neighbours
            denom = xv[i] - xv[last]
            for j in range(last + 1, i): a = (xv[j] - xv[last]) / denom; out[j] = a * out[i] + (1.0 - a) * out[last]
        y_fit = np.asarray(out, dtype='float64')
        if not given_xvals:
            res = np.abs(y - y_fit); med = float(np.median(res)); res = (res > 0).astype('float64') if med == 0 else res / (6.0 * med)
            resid_weights = (1.0 - np.minimum(res, 1.0) ** 2) ** 2
    return y_fit, resid_weights


def lowess(endog, exog, frac=2.0 / 3.0, it=3, delta=0.0, xvals=None, is_sorted=False, missing='drop', return_sorted=True):
    """The lowess smooth of endog against exog.

    frac is the share of the data used for each local line, it the number of reweightings that tame outliers, delta a
    distance within which fits are interpolated instead of computed (saves time on large data).  Returns the sorted
    x with the fitted values as two columns; with return_sorted=False, or with xvals given, the fitted values only."""
    y, x = asfloat(endog), asfloat(exog); given = xvals is not None
    if x.ndim != 1: raise ValueError('exog must be a vector')
    if y.ndim != 1: raise ValueError('endog must be a vector')
    if y.shape[0] != x.shape[0]: raise ValueError('exog and endog must have same length')
    if missing not in ('none', 'drop', 'raise'): raise ValueError("missing can only be 'none', 'drop' or 'raise'")
    if given:
        xvals = asfloat(xvals)
        if xvals.ndim != 1: raise ValueError('exog_predict must be a vector')
    valid, all_valid = None, True
    if missing != 'none':
        valid = np.isfinite(x) & np.isfinite(y); all_valid = bool(np.all(valid))
        if not all_valid:
            if missing == 'raise': raise ValueError('nan or inf found in data')
            x, y = x[valid], y[valid]
    order = None
    if not is_sorted: order = np.argsort(x, kind='stable').tolist(); x, y = x[order], y[order]
    if not given:
        fitted, _ = _lowess(y, x, x, np.ones(x.shape[0]), frac, it, delta, False)
        if return_sorted: return np.column_stack([x, fitted])
        out_valid, n_all = valid, asfloat(exog).shape[0]
    else:
        if delta != 0.0: raise ValueError("Cannot have non-zero 'delta' and 'xvals' values")
        if missing == 'raise' and not bool(np.all(np.isfinite(xvals))): raise ValueError("NaN values in xvals with missing='raise'")
        out_valid = np.isfinite(xvals) if missing != 'none' else None; all_valid = out_valid is None or bool(np.all(out_valid)); n_all = xvals.shape[0]
        targets = xvals if all_valid else xvals[out_valid]; order = None
        if not is_sorted: order = np.argsort(targets, kind='stable').tolist(); targets = targets[order]
        weights = _lowess(y, x, x, np.ones(x.shape[0]), frac, it - 1, delta, False)[1] if it > 0 else np.ones(x.shape[0])
        fitted, _ = _lowess(y, x, targets, weights, frac, 0, 0.0, True)
    if order is not None:
        back = [0.0] * len(order)
        for position, value in zip(order, fitted.tolist()): back[position] = value
        fitted = np.asarray(back, dtype='float64')
    if not all_valid:
        full = np.full(n_all, math.nan); full[np.where(out_valid)[0].tolist()] = fitted; fitted = full
    return fitted
