"""More scikit-learn metrics: thresholds, rankings, likelihood ratios and the D² family."""
import math

from vectorphile.ml._arr import labels as _flat, np, warnings
from vectorphile.ml.metrics import UndefinedMetricWarning, _avg, _binary_clf_curve, _multi, _reg_inputs, _weighted_median, _weights, confusion_matrix, mean_tweedie_deviance

_NAN = float('nan')


def _undefined(msg): warnings.warn(msg, UndefinedMetricWarning, stacklevel=3)


def class_likelihood_ratios(y_true, y_pred, *, labels=None, sample_weight=None, replace_undefined_by=_NAN):
    """(LR+, LR-): how much a positive, or a negative, prediction changes the odds of the positive class"""
    names = sorted(set(_flat(y_true)) | set(_flat(y_pred)))
    if len(names) > 2: raise ValueError('class_likelihood_ratios only supports binary classification problems, got targets of type: multiclass')
    r = replace_undefined_by
    if isinstance(r, dict):
        if set(r) != {'LR+', 'LR-'} or r['LR+'] < 1 or not (r['LR-'] != r['LR-'] or 0 <= r['LR-'] <= 1): raise ValueError("The dictionary passed as `replace_undefined_by` needs to be in the form {'LR+': value from 1 to inf or nan, 'LR-': value from 0 to 1 or nan}")
        up, un = r['LR+'], r['LR-']
    else: up = un = r
    cm = confusion_matrix(y_true, y_pred, sample_weight=sample_weight, labels=labels)
    (tn, fp), (fn, tp) = ([float(v) for v in row] for row in cm); pos, neg = tp + fn, tn + fp
    if pos == 0: _undefined('No samples of the positive class are present in `y_true`.')
    if fp == 0: _undefined('`positive_likelihood_ratio` is ill-defined: there are no false positives.'); lp = up
    else: lp = tp * neg / (fp * pos) if pos else _NAN
    if tn == 0: _undefined('`negative_likelihood_ratio` is ill-defined: there are no true negatives.'); ln = un
    else: ln = fn * neg / (tn * pos) if pos else _NAN
    return float(lp), float(ln)


def confusion_matrix_at_thresholds(y_true, y_score, *, pos_label=None, sample_weight=None):
    """(tn, fp, fn, tp, thresholds) when everything scoring at least the threshold is called positive"""
    fps, tps, t = (np.asarray(v, dtype='float64') for v in _binary_clf_curve(y_true, y_score, pos_label, sample_weight))
    return fps[-1] - fps, fps, tps[-1] - tps, tps, t


def metric_at_thresholds(y_true, y_score, metric_func, *, sample_weight=None, metric_params=None):
    """(the metric at every distinct score used as the threshold, the thresholds), highest threshold first"""
    y, s = _flat(y_true), [float(v) for v in _flat(y_score)]; kw = dict(metric_params or {})
    o = sorted(range(len(s)), key=s.__getitem__)[::-1]; w = _weights(sample_weight, len(s))
    if w: o = [i for i in o if w[i] != 0]; kw['sample_weight'] = [w[i] for i in o]
    y, s = [y[i] for i in o], [s[i] for i in o]; t = sorted(set(s), reverse=True)
    return np.asarray([metric_func(y, [int(v >= c) for v in s], **kw) for c in t]), np.asarray(t)


def det_curve(y_true, y_score, pos_label=None, sample_weight=None, drop_intermediate=False):
    """(false positive rate, false negative rate, thresholds) for a detection error tradeoff curve"""
    if len(set(_flat(y_true))) != 2: raise ValueError('Only one class is present in y_true. Detection error tradeoff curve is not defined in that case.')
    f, t, c = _binary_clf_curve(y_true, y_score, pos_label, sample_weight); f, t, c = [0.0] + f, [0.0] + t, [math.inf] + c
    if drop_intermediate and len(f) > 2:
        k = [0] + [i for i in range(1, len(f) - 1) if t[i] != t[i - 1] or t[i + 1] != t[i]] + [len(f) - 1]; f, t, c = ([v[i] for i in k] for v in (f, t, c))
    a = max(i for i, v in enumerate(f) if v == f[0]); b = next(i for i, v in enumerate(t) if v >= t[-1]) + 1
    return (np.asarray([v / f[-1] for v in f[a:b]][::-1]), np.asarray([(t[-1] - v) / t[-1] for v in t[a:b]][::-1]), np.asarray(c[a:b][::-1]))


def _pair(y_true, y_score, indicator=True):
    y, s = np.array(y_true, dtype='float64'), np.array(y_score, dtype='float64')
    if y.ndim != 2 or (indicator and not set(y.reshape(-1).tolist()) <= {0.0, 1.0}): raise ValueError('y_true must be a multilabel indicator: one row per sample, one column of 0 and 1 per label')
    if y.shape != s.shape: raise ValueError('y_true and y_score have different shape')
    return y.tolist(), s.tolist()


def coverage_error(y_true, y_score, *, sample_weight=None):
    """How far down the ranking one must go, on average, to cover every true label"""
    Y, S = _pair(y_true, y_score); out = []
    for y, s in zip(Y, S):
        low = min([b for a, b in zip(y, s) if a] or [math.inf]); out.append(float(sum(v >= low for v in s)))
    return float(_avg(out, _weights(sample_weight, len(out))))


def label_ranking_average_precision_score(y_true, y_score, *, sample_weight=None):
    """For every true label, the share of the labels ranked at least as high that are true; averaged"""
    Y, S = _pair(y_true, y_score); out = []
    for y, s in zip(Y, S):
        good = [b for a, b in zip(y, s) if a]
        out.append(1.0 if len(good) in (0, len(y)) else sum(sum(v >= g for v in good) / sum(v >= g for v in s) for g in good) / len(good))
    return float(_avg(out, _weights(sample_weight, len(out))))


def label_ranking_loss(y_true, y_score, *, sample_weight=None):
    """The share of (true, false) label pairs in the wrong order; a tie is wrong"""
    Y, S = _pair(y_true, y_score); out = []
    for y, s in zip(Y, S):
        good, bad = [b for a, b in zip(y, s) if a], [b for a, b in zip(y, s) if not a]
        out.append(sum(b >= g for g in good for b in bad) / (len(good) * len(bad)) if good and bad else 0.0)
    return float(_avg(out, _weights(sample_weight, len(out))))


def dcg_score(y_true, y_score, *, k=None, log_base=2, sample_weight=None, ignore_ties=False):
    """Discounted cumulative gain; tied scores share the mean of the gains they could have had"""
    Y, S = _pair(y_true, y_score, indicator=False); out = []
    for y, s in zip(Y, S):
        d = [math.log(log_base) / math.log(i + 2) if k is None or i < k else 0.0 for i in range(len(s))]
        o = sorted(range(len(s)), key=lambda i: -s[i]) if not ignore_ties else np.argsort(np.asarray(s)).tolist()[::-1]; total, i = 0.0, 0
        while i < len(o):
            j = i + 1
            while not ignore_ties and j < len(o) and s[o[j]] == s[o[i]]: j += 1
            total += sum(y[q] for q in o[i:j]) / (j - i) * sum(d[i:j]); i = j
        out.append(total)
    return float(_avg(out, _weights(sample_weight, len(out))))


# ------------------------------------------------------------------ regression
def _pinball(t, p, a, w): return _avg([a * (x - y) if x >= y else (a - 1) * (x - y) for x, y in zip(t, p)], w)


def mean_pinball_loss(y_true, y_pred, *, sample_weight=None, alpha=0.5, multioutput='uniform_average'):
    T, P, w, multi = _reg_inputs(y_true, y_pred, sample_weight); v = _multi([_pinball(t, p, alpha, w) for t, p in zip(T, P)], multioutput, multi)
    return np.asarray(v) if isinstance(v, list) else float(v)


def weighted_percentile(v, w=None, rank=50.0, average=True):
    """The inverted-CDF percentile of weighted values; average takes the middle of a flat step, as scikit-learn does"""
    v = [float(x) for x in v]; w = [1.0] * len(v) if w is None else [float(x) for x in w]
    o = [i for i in sorted(range(len(v)), key=v.__getitem__) if w[i] > 0]
    if not o: return _NAN
    c, cum = 0.0, []
    for i in o: c += w[i]; cum.append(c)
    goal = rank / 100.0 * c; eps = 2.220446049250313e-16
    a = next((i for i, x in enumerate(cum) if x >= goal), len(o) - 1); lo = v[o[a]]
    return 0.5 * (lo + v[o[min(a + 1, len(o) - 1)]]) if average and abs(cum[a] - goal) <= 4 * eps * max(c, 1.0) else lo


def _few(n):
    if n < 2: _undefined('D^2 score is not well-defined with less than two samples.'); return True
    return False


def d2_pinball_score(y_true, y_pred, *, sample_weight=None, alpha=0.5, multioutput='uniform_average'):
    T, P, w, multi = _reg_inputs(y_true, y_pred, sample_weight)
    if _few(len(T[0])): return _NAN
    out = []
    for t, p in zip(T, P):
        a = _pinball(t, p, alpha, w); b = _pinball(t, [weighted_percentile(t, w, alpha * 100)] * len(t), alpha, w); out.append(1 - a / b if b else (1.0 if a == 0 else 0.0))
    v = _multi(out, multioutput, multi); return np.asarray(v) if isinstance(v, list) else float(v)


def d2_tweedie_score(y_true, y_pred, *, sample_weight=None, power=0):
    T, P, w, multi = _reg_inputs(y_true, y_pred, sample_weight)
    if multi and len(T) > 1: raise ValueError('Multioutput not supported in d2_tweedie_score')
    if _few(len(T[0])): return _NAN
    return float(1 - mean_tweedie_deviance(T[0], P[0], sample_weight=sample_weight, power=power) / mean_tweedie_deviance(T[0], [_avg(T[0], w)] * len(T[0]), sample_weight=sample_weight, power=power))


# ------------------------------------------------------------------ probabilities
def _onehot(y_true, proba, labels, pos_label=None):
    y = _flat(y_true); P = np.array(proba, dtype='float64').tolist()
    if len(y) != len(P): raise ValueError(f'Found input variables with inconsistent numbers of samples: [{len(y)}, {len(P)}]')
    names = sorted(set(_flat(labels) if labels is not None else y))
    if not isinstance(P[0], list) or len(P[0]) == 1:
        P = [[1 - v, v] for v in (r[0] if isinstance(r, list) else r for r in P)]
        if pos_label is not None: names = [v for v in names if v != pos_label] + [pos_label]
    if len(names) == 1 and labels is None: raise ValueError('y_true contains only one label. Please provide the list of all expected class labels explicitly through the labels argument.')
    if len(names) != len(P[0]): raise ValueError(f'The number of classes in labels is different from that in y_proba: {len(names)} and {len(P[0])}')
    return [[float(v == c) for c in names] for v in y], P


def _null(Y, w): m = [_avg([r[j] for r in Y], w) for j in range(len(Y[0]))]; return [m] * len(Y)


def d2_log_loss_score(y_true, y_proba=None, *, sample_weight=None, labels=None, y_pred=None):
    """The share of the log loss of always predicting the class shares that the model removes"""
    y_proba = y_pred if y_proba is None else y_proba
    if _few(len(y_proba)): return _NAN
    Y, P = _onehot(y_true, y_proba, labels); w = _weights(sample_weight, len(Y)); eps = 2.220446049250313e-16
    loss = lambda Q: _avg([-sum(a * math.log(min(max(b, eps), 1 - eps)) for a, b in zip(y, q) if a) for y, q in zip(Y, Q)], w)
    return float(1 - loss(P) / loss(_null(Y, w)))


def d2_brier_score(y_true, y_proba, *, sample_weight=None, pos_label=None, labels=None):
    if _few(len(y_proba)): return _NAN
    Y, P = _onehot(y_true, y_proba, labels, pos_label); w = _weights(sample_weight, len(Y))
    loss = lambda Q: _avg([sum((a - b) ** 2 for a, b in zip(y, q)) for y, q in zip(Y, Q)], w)
    return float(1 - loss(P) / loss(_null(Y, w)))


def consensus_score(a, b, *, similarity='jaccard'):
    """How alike two sets of biclusters are: each matched with its best partner (Hungarian), averaged over the larger set"""
    from vectorphile.scipy.optimize import linear_sum_assignment
    if similarity == 'jaccard': similarity = lambda ar, ac, br, bc: (lambda i: i / (ar.sum() * ac.sum() + br.sum() * bc.sum() - i))((ar * br).sum() * (ac * bc).sum())
    A, B = (list(zip(*(np.array(v, dtype='float64') for v in s))) for s in (a, b)); M = [[float(similarity(*x, *y)) for y in B] for x in A]
    r, c = linear_sum_assignment(1.0 - np.asarray(M)); return float(sum(M[int(i)][int(j)] for i, j in zip(r, c)) / max(len(A), len(B)))


__all__ = ['class_likelihood_ratios', 'confusion_matrix_at_thresholds', 'metric_at_thresholds', 'det_curve', 'coverage_error', 'label_ranking_average_precision_score', 'label_ranking_loss', 'dcg_score',
           'mean_pinball_loss', 'd2_pinball_score', 'd2_tweedie_score', 'd2_log_loss_score', 'd2_brier_score', 'consensus_score']
