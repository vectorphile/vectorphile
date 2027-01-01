"""Evaluation metrics with scikit-learn's definitions, edge cases and argument names; no numpy needed.

Classification: accuracy, balanced accuracy, confusion matrix, precision / recall / F-beta (binary, micro, macro, weighted,
per class), Matthews correlation, Cohen's kappa, log loss, ROC AUC (binary, one-vs-rest, one-vs-one), ROC and
precision-recall curves, average precision, top-k accuracy, Brier score, Hamming / zero-one loss, Jaccard, hinge loss,
classification_report.  Regression: R2, (root) mean squared error, MAE, median AE, explained variance, max error, MAPE,
mean squared log error, Poisson / gamma / Tweedie deviance, D2.  Clustering: silhouette (native distance kernel),
Davies-Bouldin, Calinski-Harabasz, (adjusted) Rand, (normalised / adjusted) mutual information, homogeneity,
completeness, V-measure, Fowlkes-Mallows, contingency matrix.  Scorers: get_scorer / make_scorer / get_scorer_names.
Results are Python floats, lists and lists of lists.
"""
import array as _array
import bisect
import math
import warnings

_EPS = 2.220446049250313e-16


class UndefinedMetricWarning(UserWarning):
    pass


# ---------------------------------------------------------------- inputs
def _v(a):
    if hasattr(a, 'tolist'):
        a = a.tolist()
    elif not isinstance(a, list):
        a = list(a)
    return a


def _flat1(a):
    a = _v(a)
    if a and isinstance(a[0], (list, tuple)):
        if all(len(r) == 1 for r in a):
            return [r[0] for r in a]
    return a


def _key(v):
    return (0, v, '') if isinstance(v, (int, float)) and not isinstance(v, bool) else (1, 0, str(v))


def _labels_of(*ys):
    s = set()
    for y in ys:
        s.update(y)
    try:
        return sorted(s)
    except TypeError:
        return sorted(s, key=_key)


def _weights(sample_weight, n):
    if sample_weight is None:
        return None
    w = [float(x) for x in _v(sample_weight)]
    if len(w) != n:
        raise ValueError(f'sample_weight has {len(w)} values for {n} samples.')
    return w


def _check_pair(y_true, y_pred):
    yt, yp = _flat1(y_true), _flat1(y_pred)
    if len(yt) != len(yp):
        raise ValueError(f'Found input variables with inconsistent numbers of samples: [{len(yt)}, {len(yp)}]')
    return yt, yp


def _avg(values, w):
    if w is None:
        return sum(values) / len(values) if values else 0.0
    s = sum(w)
    return sum(v * x for v, x in zip(values, w)) / s


def _zero_div(zero_division, what):
    if zero_division == 'warn':
        warnings.warn(f'{what} is ill-defined and being set to 0.0. Use `zero_division` parameter to control this behavior.',
                      UndefinedMetricWarning, stacklevel=4)
        return 0.0
    return float(zero_division)


# ======================================================================= classification
def accuracy_score(y_true, y_pred, *, normalize=True, sample_weight=None):
    yt, yp = _check_pair(y_true, y_pred)
    w = _weights(sample_weight, len(yt))
    hits = [1.0 if (list(a) == list(b) if isinstance(a, (list, tuple)) else a == b) else 0.0 for a, b in zip(yt, yp)]
    if not normalize:
        return float(sum(h * (w[i] if w else 1.0) for i, h in enumerate(hits)))
    return _avg(hits, w)


def zero_one_loss(y_true, y_pred, *, normalize=True, sample_weight=None):
    if normalize:
        return 1.0 - accuracy_score(y_true, y_pred, sample_weight=sample_weight)
    yt, _ = _check_pair(y_true, y_pred)
    w = _weights(sample_weight, len(yt))
    return (sum(w) if w else len(yt)) - accuracy_score(y_true, y_pred, normalize=False, sample_weight=sample_weight)


def confusion_matrix(y_true, y_pred, *, labels=None, sample_weight=None, normalize=None):
    yt, yp = _check_pair(y_true, y_pred)
    labels = _labels_of(yt, yp) if labels is None else _v(labels)
    if not labels:
        raise ValueError("'labels' should contains at least one label.")
    idx = {c: i for i, c in enumerate(labels)}
    k = len(labels)
    w = _weights(sample_weight, len(yt))
    cm = [[0] * k for _ in range(k)] if w is None else [[0.0] * k for _ in range(k)]
    for i, (a, b) in enumerate(zip(yt, yp)):
        ia, ib = idx.get(a), idx.get(b)
        if ia is None or ib is None:
            continue
        cm[ia][ib] += 1 if w is None else w[i]
    if normalize == 'true':
        cm = [[v / s if s else 0.0 for v in r] for r, s in ((r, sum(r)) for r in cm)]
    elif normalize == 'pred':
        cs = [sum(cm[i][j] for i in range(k)) for j in range(k)]
        cm = [[cm[i][j] / cs[j] if cs[j] else 0.0 for j in range(k)] for i in range(k)]
    elif normalize == 'all':
        s = sum(map(sum, cm))
        cm = [[v / s if s else 0.0 for v in r] for r in cm]
    elif normalize is not None:
        raise ValueError("normalize must be one of {'true', 'pred', 'all', None}")
    return cm


def multilabel_confusion_matrix(y_true, y_pred, *, sample_weight=None, labels=None):
    yt, yp = _check_pair(y_true, y_pred)
    labels = _labels_of(yt, yp) if labels is None else _v(labels)
    w = _weights(sample_weight, len(yt))
    out = []
    for c in labels:
        tp = fp = fn = tn = 0.0
        for i, (a, b) in enumerate(zip(yt, yp)):
            wi = w[i] if w else 1.0
            if a == c and b == c:
                tp += wi
            elif b == c:
                fp += wi
            elif a == c:
                fn += wi
            else:
                tn += wi
        out.append([[tn, fp], [fn, tp]])
    return out


def balanced_accuracy_score(y_true, y_pred, *, sample_weight=None, adjusted=False):
    cm = confusion_matrix(y_true, y_pred, sample_weight=sample_weight)
    rec = [r[i] / sum(r) for i, r in enumerate(cm) if sum(r) > 0]
    if len(rec) < len(cm):
        warnings.warn('y_pred contains classes not in y_true', UserWarning, stacklevel=2)
    score = sum(rec) / len(rec) if rec else 0.0
    if adjusted:
        chance = 1.0 / len(cm)
        score = (score - chance) / (1 - chance)
    return score


def _prf_counts(yt, yp, labels, w):
    idx = {c: i for i, c in enumerate(labels)}
    k = len(labels)
    tp, pred, true = [0.0] * k, [0.0] * k, [0.0] * k
    for i, (a, b) in enumerate(zip(yt, yp)):
        wi = w[i] if w else 1.0
        ia, ib = idx.get(a), idx.get(b)
        if ia is not None:
            true[ia] += wi
        if ib is not None:
            pred[ib] += wi
        if ia is not None and a == b:
            tp[ia] += wi
    return tp, pred, true


def precision_recall_fscore_support(y_true, y_pred, *, beta=1.0, labels=None, pos_label=1, average=None,
                                    warn_for=('precision', 'recall', 'f-score'), sample_weight=None, zero_division='warn'):
    if beta < 0:
        raise ValueError('beta should be >=0 in the F-beta score')
    yt, yp = _check_pair(y_true, y_pred)
    present = _labels_of(yt, yp)
    w = _weights(sample_weight, len(yt))
    if average == 'binary':
        if len(present) > 2:
            raise ValueError(f"Target is multiclass but average='binary'. Please choose another average setting, one of "
                             "[None, 'micro', 'macro', 'weighted'].")
        if present and pos_label not in present:
            if len(present) >= 2:
                raise ValueError(f'pos_label={pos_label!r} is not a valid label. It should be one of {present}')
        labels = [pos_label]
    elif labels is None:
        labels = present
    else:
        labels = _v(labels)
    tp, pred, true = _prf_counts(yt, yp, labels, w)
    if average == 'micro':
        tp, pred, true = [sum(tp)], [sum(pred)], [sum(true)]
    b2 = beta * beta

    def div(a, b, what):
        return a / b if b else _zero_div(zero_division, what)

    with warnings.catch_warnings():
        if 'precision' not in warn_for:
            warnings.simplefilter('ignore', UndefinedMetricWarning)
        P = [div(t, p, 'Precision') for t, p in zip(tp, pred)]
    with warnings.catch_warnings():
        if 'recall' not in warn_for:
            warnings.simplefilter('ignore', UndefinedMetricWarning)
        R = [div(t, s, 'Recall') for t, s in zip(tp, true)]
    F = []
    for t, p, s in zip(tp, pred, true):
        denom = (1 + b2) * t + b2 * (s - t) + (p - t)
        if math.isinf(beta):
            F.append(div(t, s, 'F-score'))
        elif denom == 0:
            with warnings.catch_warnings():
                if 'f-score' not in warn_for:
                    warnings.simplefilter('ignore', UndefinedMetricWarning)
                F.append(_zero_div(zero_division, 'F-score'))
        else:
            F.append((1 + b2) * t / denom)
    if average is None:
        return P, R, F, [int(s) if w is None else s for s in true]
    if average == 'weighted':
        tw = sum(true)
        if tw == 0:
            z = _zero_div(zero_division, 'Precision') if zero_division != 'warn' else 0.0
            return z, z, z, None
        avg = lambda v: sum(a * b for a, b in zip(v, true)) / tw
    elif average in ('macro', 'micro', 'binary'):
        avg = lambda v: sum(v) / len(v) if v else 0.0
    else:
        raise ValueError(f"average has to be one of (None, 'micro', 'macro', 'weighted', 'binary'), not {average!r}")
    return float(avg(P)), float(avg(R)), float(avg(F)), None


def precision_score(y_true, y_pred, *, labels=None, pos_label=1, average='binary', sample_weight=None, zero_division='warn'):
    return precision_recall_fscore_support(y_true, y_pred, labels=labels, pos_label=pos_label, average=average,
                                           warn_for=('precision',), sample_weight=sample_weight, zero_division=zero_division)[0]


def recall_score(y_true, y_pred, *, labels=None, pos_label=1, average='binary', sample_weight=None, zero_division='warn'):
    return precision_recall_fscore_support(y_true, y_pred, labels=labels, pos_label=pos_label, average=average,
                                           warn_for=('recall',), sample_weight=sample_weight, zero_division=zero_division)[1]


def fbeta_score(y_true, y_pred, *, beta, labels=None, pos_label=1, average='binary', sample_weight=None, zero_division='warn'):
    return precision_recall_fscore_support(y_true, y_pred, beta=beta, labels=labels, pos_label=pos_label, average=average,
                                           warn_for=('f-score',), sample_weight=sample_weight, zero_division=zero_division)[2]


def f1_score(y_true, y_pred, *, labels=None, pos_label=1, average='binary', sample_weight=None, zero_division='warn'):
    return fbeta_score(y_true, y_pred, beta=1.0, labels=labels, pos_label=pos_label, average=average,
                       sample_weight=sample_weight, zero_division=zero_division)


def jaccard_score(y_true, y_pred, *, labels=None, pos_label=1, average='binary', sample_weight=None, zero_division='warn'):
    yt, yp = _check_pair(y_true, y_pred)
    present = _labels_of(yt, yp)
    w = _weights(sample_weight, len(yt))
    labels = [pos_label] if average == 'binary' else (present if labels is None else _v(labels))
    tp, pred, true = _prf_counts(yt, yp, labels, w)
    if average == 'micro':
        tp, pred, true = [sum(tp)], [sum(pred)], [sum(true)]
    J = [t / (p + s - t) if (p + s - t) else _zero_div(zero_division, 'Jaccard') for t, p, s in zip(tp, pred, true)]
    if average is None:
        return J
    if average == 'weighted':
        tw = sum(true)
        return sum(a * b for a, b in zip(J, true)) / tw if tw else 0.0
    return sum(J) / len(J)


def matthews_corrcoef(y_true, y_pred, *, sample_weight=None):
    cm = confusion_matrix(y_true, y_pred, sample_weight=sample_weight)
    k = len(cm)
    t_sum = [sum(r) for r in cm]
    p_sum = [sum(cm[i][j] for i in range(k)) for j in range(k)]
    n_correct = sum(cm[i][i] for i in range(k))
    n = sum(t_sum)
    cov_ytyp = n_correct * n - sum(a * b for a, b in zip(t_sum, p_sum))
    cov_ypyp = n * n - sum(b * b for b in p_sum)
    cov_ytyt = n * n - sum(a * a for a in t_sum)
    if cov_ypyp * cov_ytyt == 0:
        return 0.0
    return cov_ytyp / math.sqrt(cov_ytyt * cov_ypyp)


def cohen_kappa_score(y1, y2, *, labels=None, weights=None, sample_weight=None):
    cm = confusion_matrix(y1, y2, labels=labels, sample_weight=sample_weight)
    k = len(cm)
    s0 = [sum(r) for r in cm]
    s1 = [sum(cm[i][j] for i in range(k)) for j in range(k)]
    tot = sum(s0)
    if tot == 0:
        return math.nan
    if weights is None:
        W = [[0.0 if i == j else 1.0 for j in range(k)] for i in range(k)]
    elif weights == 'linear':
        W = [[abs(i - j) for j in range(k)] for i in range(k)]
    elif weights == 'quadratic':
        W = [[(i - j) ** 2 for j in range(k)] for i in range(k)]
    else:
        raise ValueError('Unknown kappa weighting type.')
    num = sum(W[i][j] * cm[i][j] for i in range(k) for j in range(k))
    den = sum(W[i][j] * s0[i] * s1[j] / tot for i in range(k) for j in range(k))
    if den == 0:
        return math.nan
    return 1.0 - num / den


def hamming_loss(y_true, y_pred, *, sample_weight=None):
    yt, yp = _check_pair(y_true, y_pred)
    w = _weights(sample_weight, len(yt))
    if yt and isinstance(yt[0], (list, tuple)):
        k = len(yt[0])
        vals = [sum(1 for a, b in zip(r, q) if a != b) / k for r, q in zip(yt, yp)]
    else:
        vals = [0.0 if a == b else 1.0 for a, b in zip(yt, yp)]
    return _avg(vals, w)


def _proba_matrix(y_prob, n):
    P = _v(y_prob)
    if P and not isinstance(P[0], (list, tuple)):
        return [[1.0 - float(p), float(p)] for p in P]
    if P and len(P[0]) == 1:
        return [[1.0 - float(r[0]), float(r[0])] for r in P]
    return [[float(v) for v in r] for r in P]


def log_loss(y_true, y_proba=None, *, normalize=True, sample_weight=None, labels=None, y_pred=None):
    if y_proba is None:
        y_proba = y_pred
    yt = _flat1(y_true)
    P = _proba_matrix(y_proba, len(yt))
    if len(P) != len(yt):
        raise ValueError(f'Found input variables with inconsistent numbers of samples: [{len(P)}, {len(yt)}]')
    if any(v > 1 for r in P for v in r):
        raise ValueError('y_prob contains values greater than 1')
    if any(v < 0 for r in P for v in r):
        raise ValueError('y_prob contains values lower than 0')
    cls = _labels_of(yt) if labels is None else _labels_of(_v(labels))
    if len(cls) == 1:
        if labels is None:
            raise ValueError(f'y_true contains only one label ({cls[0]}). Please provide the list of all expected class labels '
                             'explicitly through the labels argument.')
        raise ValueError(f'The labels array needs to contain at least two labels for log_loss, got {cls}.')
    if len(cls) != len(P[0]):
        raise ValueError(f'y_true and y_prob contain different number of classes: {len(cls)} vs {len(P[0])}. Please provide the '
                         'true labels explicitly through the labels argument.' if labels is None else
                         f'The number of classes in labels is different from that in y_prob. Classes found in labels: {cls}')
    tol = math.sqrt(_EPS)
    if any(abs(sum(r) - 1) > tol for r in P):
        warnings.warn('The y_prob values do not sum to one. Make sure to pass probabilities.', UserWarning, stacklevel=2)
    idx = {c: i for i, c in enumerate(cls)}
    w = _weights(sample_weight, len(yt))
    losses = []
    for a, r in zip(yt, P):
        j = idx.get(a)
        if j is None:
            raise ValueError(f'y_true contains values not in labels: {a!r}')
        q = min(max(r[j], _EPS), 1 - _EPS)
        losses.append(-math.log(q))
    if not normalize:
        return float(sum(l * (w[i] if w else 1.0) for i, l in enumerate(losses)))
    return _avg(losses, w)


def brier_score_loss(y_true, y_proba=None, *, sample_weight=None, pos_label=None, labels=None, scale_by_half='auto', y_prob=None):
    if y_proba is None:
        y_proba = y_prob
    yt = _flat1(y_true)
    P = _v(y_proba)
    w = _weights(sample_weight, len(yt))
    if P and isinstance(P[0], (list, tuple)) and len(P[0]) > 2:
        cls = _labels_of(yt) if labels is None else _v(labels)
        idx = {c: i for i, c in enumerate(cls)}
        vals = [sum((r[j] - (1.0 if idx[a] == j else 0.0)) ** 2 for j in range(len(r))) for a, r in zip(yt, P)]
        half = scale_by_half is True
        return _avg(vals, w) * (0.5 if half else 1.0)
    if P and isinstance(P[0], (list, tuple)):
        P = [r[-1] for r in P]
    cls = _labels_of(yt)
    pos = pos_label if pos_label is not None else (cls[-1] if cls else 1)
    vals = [(float(p) - (1.0 if a == pos else 0.0)) ** 2 for a, p in zip(yt, P)]
    return _avg(vals, w) * (0.5 if scale_by_half is True else 1.0)


def hinge_loss(y_true, pred_decision, *, labels=None, sample_weight=None):
    yt = _flat1(y_true)
    D = _v(pred_decision)
    w = _weights(sample_weight, len(yt))
    if D and isinstance(D[0], (list, tuple)):
        cls = _labels_of(yt) if labels is None else _v(labels)
        idx = {c: i for i, c in enumerate(cls)}
        vals = []
        for a, r in zip(yt, D):
            j = idx[a]
            m = r[j] - max(v for t, v in enumerate(r) if t != j)
            vals.append(max(0.0, 1 - m))
        return _avg(vals, w)
    cls = _labels_of(yt)
    pos = cls[-1]
    vals = [max(0.0, 1 - (1.0 if a == pos else -1.0) * float(d)) for a, d in zip(yt, D)]
    return _avg(vals, w)


# ---------------------------------------------------------------- ranking
def _binary_clf_curve(y_true, y_score, pos_label=None, sample_weight=None):
    yt, ys = _flat1(y_true), [float(v) for v in _flat1(y_score)]
    if len(yt) != len(ys):
        raise ValueError(f'Found input variables with inconsistent numbers of samples: [{len(yt)}, {len(ys)}]')
    cls = _labels_of(yt)
    if pos_label is None:
        if not (set(cls) <= {0, 1} or set(cls) <= {-1, 1} or set(cls) <= {0} or set(cls) <= {-1} or set(cls) <= {1}):
            raise ValueError(f'y_true takes value in {set(cls)} and pos_label is not specified: either make y_true take value in '
                             '{0, 1} or {-1, 1} or pass pos_label explicitly.')
        pos_label = 1
    y = [1.0 if a == pos_label else 0.0 for a in yt]
    w = _weights(sample_weight, len(yt))
    order = sorted(range(len(ys)), key=ys.__getitem__)[::-1]       # stable ascending, reversed, as argsort(mergesort)[::-1]
    tps, fps, thr = [], [], []
    ct = cf = 0.0
    n = len(order)
    for pos, i in enumerate(order):
        wi = w[i] if w else 1.0
        ct += y[i] * wi
        cf += (1.0 - y[i]) * wi
        if pos == n - 1 or ys[order[pos + 1]] != ys[i]:
            tps.append(ct); fps.append(cf); thr.append(ys[i])
    return fps, tps, thr


def roc_curve(y_true, y_score, *, pos_label=None, sample_weight=None, drop_intermediate=True):
    fps, tps, thr = _binary_clf_curve(y_true, y_score, pos_label, sample_weight)
    if drop_intermediate and len(fps) > 2:
        keep = [0]
        for i in range(1, len(fps) - 1):
            if (fps[i + 1] - 2 * fps[i] + fps[i - 1]) != 0 or (tps[i + 1] - 2 * tps[i] + tps[i - 1]) != 0:
                keep.append(i)
        keep.append(len(fps) - 1)
        fps = [fps[i] for i in keep]; tps = [tps[i] for i in keep]; thr = [thr[i] for i in keep]
    tps = [0.0] + tps; fps = [0.0] + fps; thr = [math.inf] + thr
    if fps[-1] <= 0:
        warnings.warn('No negative samples in y_true, false positive value should be meaningless', UndefinedMetricWarning, stacklevel=2)
        fpr = [math.nan] * len(fps)
    else:
        fpr = [v / fps[-1] for v in fps]
    if tps[-1] <= 0:
        warnings.warn('No positive samples in y_true, true positive value should be meaningless', UndefinedMetricWarning, stacklevel=2)
        tpr = [math.nan] * len(tps)
    else:
        tpr = [v / tps[-1] for v in tps]
    return fpr, tpr, thr


def auc(x, y):
    x, y = [float(v) for v in _v(x)], [float(v) for v in _v(y)]
    if len(x) < 2:
        raise ValueError(f'At least 2 points are needed to compute area under curve, but x.shape = {len(x)}')
    direction = 1
    dx = [b - a for a, b in zip(x, x[1:])]
    if any(d < 0 for d in dx):
        if all(d <= 0 for d in dx):
            direction = -1
        else:
            raise ValueError(f'x is neither increasing nor decreasing : {x}.')
    return direction * sum((x[i + 1] - x[i]) * (y[i + 1] + y[i]) / 2 for i in range(len(x) - 1))


def _binary_auc(yt, ys, w, max_fpr=None):
    if len(set(yt)) != 2:
        raise ValueError('Only one class is present in y_true. ROC AUC score is not defined in that case.')
    fpr, tpr, _ = roc_curve(yt, ys, sample_weight=w, pos_label=1)
    if max_fpr is None or max_fpr == 1:
        return auc(fpr, tpr)
    stop = bisect.bisect_right(fpr, max_fpr)
    x_interp = [fpr[stop - 1], fpr[stop]]
    y_interp = [tpr[stop - 1], tpr[stop]]
    t = y_interp[0] + (y_interp[1] - y_interp[0]) * (max_fpr - x_interp[0]) / (x_interp[1] - x_interp[0])
    pa = auc(fpr[:stop] + [max_fpr], tpr[:stop] + [t])
    min_area = 0.5 * max_fpr ** 2
    return 0.5 * (1 + (pa - min_area) / (max_fpr - min_area))


def roc_auc_score(y_true, y_score, *, average='macro', sample_weight=None, max_fpr=None, multi_class='raise', labels=None):
    yt = _flat1(y_true)
    S = _v(y_score)
    w = _weights(sample_weight, len(yt))
    two_d = bool(S) and isinstance(S[0], (list, tuple)) and len(S[0]) > 1
    cls = _labels_of(yt) if labels is None else _v(labels)
    if yt and isinstance(yt[0], (list, tuple)):                                  # multilabel indicator
        k = len(yt[0])
        scores = [_binary_auc([r[j] for r in yt], [s[j] for s in S], w, max_fpr) for j in range(k)]
        return _average_scores(scores, [sum(r[j] for r in yt) for j in range(k)], average)
    if not two_d:
        ys = [float(s[0]) if isinstance(s, (list, tuple)) else float(s) for s in S]
        if len(cls) > 2:
            raise ValueError("multi_class must be in ('ovo', 'ovr') for multiclass y_true")
        pos = cls[-1] if cls else 1
        return _binary_auc([1 if a == pos else 0 for a in yt], ys, w, max_fpr)
    if len(S[0]) == 2 and len(cls) <= 2 and multi_class == 'raise':
        pos = cls[-1]
        return _binary_auc([1 if a == pos else 0 for a in yt], [float(s[1]) for s in S], w, max_fpr)
    if multi_class == 'raise':
        raise ValueError("multi_class must be in ('ovo', 'ovr')")
    if max_fpr is not None and max_fpr != 1:
        raise ValueError("Partial AUC computation not available in multiclass setting, 'max_fpr' must be set to `None`, "
                         f"received `max_fpr={max_fpr}` instead")
    if len(cls) != len(S[0]):
        raise ValueError(f"Number of classes in y_true not equal to the number of columns in 'y_score'")
    if any(abs(sum(r) - 1) > 1e-8 * max(1, len(r)) * 10 for r in S):
        raise ValueError('Target scores need to be probabilities for multiclass roc_auc, i.e. they should sum up to 1.0 over classes')
    if multi_class == 'ovr':
        scores, sup = [], []
        for j, c in enumerate(cls):
            yb = [1 if a == c else 0 for a in yt]
            sup.append(sum(yb[i] * (w[i] if w else 1.0) for i in range(len(yb))))
            scores.append(_binary_auc(yb, [r[j] for r in S], w))
        return _average_scores(scores, sup, average)
    if multi_class == 'ovo':                                                      # Hand & Till
        k = len(cls); idx = {c: i for i, c in enumerate(cls)}
        pair_scores, prevalence = [], []
        for a in range(k):
            for b in range(a + 1, k):
                sel = [i for i, v in enumerate(yt) if idx[v] in (a, b)]
                ya = [1 if idx[yt[i]] == a else 0 for i in sel]
                s_ab = _binary_auc(ya, [S[i][a] for i in sel], None)
                s_ba = _binary_auc([1 - v for v in ya], [S[i][b] for i in sel], None)
                pair_scores.append((s_ab + s_ba) / 2); prevalence.append(len(sel))
        if average == 'weighted':
            return sum(s * p for s, p in zip(pair_scores, prevalence)) / sum(prevalence)
        return sum(pair_scores) / len(pair_scores)
    raise ValueError("multi_class must be in ('ovo', 'ovr')")


def _average_scores(scores, support, average):
    if average is None:
        return scores
    if average == 'weighted':
        s = sum(support)
        return sum(a * b for a, b in zip(scores, support)) / s if s else 0.0
    if average in ('macro', 'micro'):
        return sum(scores) / len(scores)
    raise ValueError(f'average has to be one of (None, macro, weighted), not {average!r}')


def precision_recall_curve(y_true, y_score=None, *, pos_label=None, sample_weight=None, drop_intermediate=False, probas_pred=None):
    if y_score is None:
        y_score = probas_pred
    fps, tps, thr = _binary_clf_curve(y_true, y_score, pos_label, sample_weight)
    if drop_intermediate and len(fps) > 2:
        keep = [0] + [i for i in range(1, len(tps) - 1) if tps[i] != tps[i - 1] or tps[i + 1] != tps[i]] + [len(tps) - 1]
        fps = [fps[i] for i in keep]; tps = [tps[i] for i in keep]; thr = [thr[i] for i in keep]
    ps = [a + b for a, b in zip(tps, fps)]
    precision = [t / p if p != 0 else 0.0 for t, p in zip(tps, ps)]
    if tps[-1] == 0:
        warnings.warn('No positive class found in y_true, recall is set to one for all thresholds which is equivalent to '
                      'treating all samples as positive', UndefinedMetricWarning, stacklevel=2)
        recall = [1.0] * len(tps)
    else:
        recall = [t / tps[-1] for t in tps]
    return precision[::-1] + [1.0], recall[::-1] + [0.0], thr[::-1]


def average_precision_score(y_true, y_score, *, average='macro', pos_label=1, sample_weight=None):
    yt = _flat1(y_true)
    S = _v(y_score)
    w = _weights(sample_weight, len(yt))

    def binary(y, s):
        p, r, _ = precision_recall_curve(y, s, pos_label=1, sample_weight=w)
        return -sum((r[i + 1] - r[i]) * p[i] for i in range(len(r) - 1))

    if S and isinstance(S[0], (list, tuple)) and len(S[0]) > 1:
        if yt and isinstance(yt[0], (list, tuple)):
            cols = [[r[j] for r in yt] for j in range(len(S[0]))]
        else:
            cls = _labels_of(yt)
            cols = [[1 if a == c else 0 for a in yt] for c in cls]
        scores = [binary(cols[j], [r[j] for r in S]) for j in range(len(S[0]))]
        return _average_scores(scores, [sum(c) for c in cols], average)
    ys = [float(s[0]) if isinstance(s, (list, tuple)) else float(s) for s in S]
    cls = _labels_of(yt)
    if len(cls) > 2:
        raise ValueError('multiclass y_true needs a 2-D y_score')
    if cls and pos_label not in cls and len(cls) == 2:
        raise ValueError(f'pos_label={pos_label} is not a valid label. It should be one of {cls}')
    return binary([1 if a == pos_label else 0 for a in yt], ys)


def top_k_accuracy_score(y_true, y_score, *, k=2, normalize=True, sample_weight=None, labels=None):
    yt = _flat1(y_true)
    S = _v(y_score)
    w = _weights(sample_weight, len(yt))
    cls = _labels_of(yt) if labels is None else _v(labels)
    idx = {c: i for i, c in enumerate(cls)}
    hits = []
    if S and not isinstance(S[0], (list, tuple)):
        thr = 0.5 if all(0 <= float(v) <= 1 for v in S) else 0.0
        if k == 1:
            hits = [1.0 if (float(s) > thr) == (idx[a] == 1) else 0.0 for a, s in zip(yt, S)]
        else:
            hits = [1.0] * len(yt)
    else:
        nc = len(S[0])
        if nc != len(cls):
            raise ValueError(f"Number of classes in 'y_true' ({len(cls)}) not equal to the number of classes in 'y_score' ({nc}).")
        for a, r in zip(yt, S):
            order = sorted(range(nc), key=r.__getitem__)[::-1]                  # stable argsort, reversed
            hits.append(1.0 if idx[a] in order[:k] else 0.0)
    if not normalize:
        return float(sum(h * (w[i] if w else 1.0) for i, h in enumerate(hits)))
    return _avg(hits, w)


def classification_report(y_true, y_pred, *, labels=None, target_names=None, sample_weight=None, digits=2, output_dict=False,
                          zero_division='warn'):
    yt, yp = _check_pair(y_true, y_pred)
    labels = _labels_of(yt, yp) if labels is None else _v(labels)
    names = [str(c) for c in labels] if target_names is None else list(target_names)
    P, R, F, S = precision_recall_fscore_support(yt, yp, labels=labels, sample_weight=sample_weight, zero_division=zero_division)
    rep = {n: {'precision': p, 'recall': r, 'f1-score': f, 'support': s} for n, p, r, f, s in zip(names, P, R, F, S)}
    acc = accuracy_score(yt, yp, sample_weight=sample_weight)
    tot = sum(S)
    for avg in ('macro', 'weighted'):
        p, r, f, _ = precision_recall_fscore_support(yt, yp, labels=labels, average=avg, sample_weight=sample_weight,
                                                     zero_division=zero_division)
        rep[f'{avg} avg'] = {'precision': p, 'recall': r, 'f1-score': f, 'support': tot}
    rep['accuracy'] = acc
    if output_dict:
        return rep
    width = max([len(n) for n in names] + [len('weighted avg'), digits])
    head = ' ' * (width + 1) + ''.join(f'{h:>10}' for h in ('precision', 'recall', 'f1-score', 'support'))
    lines = [head, '']
    for n in names:
        d = rep[n]
        lines.append(f'{n:>{width}} ' + ''.join(f'{d[m]:>10.{digits}f}' for m in ('precision', 'recall', 'f1-score')) + f'{d["support"]:>10}')
    lines.append('')
    lines.append(f'{"accuracy":>{width}} ' + ' ' * 20 + f'{acc:>10.{digits}f}' + f'{tot:>10}')
    for avg in ('macro avg', 'weighted avg'):
        d = rep[avg]
        lines.append(f'{avg:>{width}} ' + ''.join(f'{d[m]:>10.{digits}f}' for m in ('precision', 'recall', 'f1-score')) + f'{d["support"]:>10}')
    return '\n'.join(lines) + '\n'


# ======================================================================= regression
def _reg_inputs(y_true, y_pred, sample_weight):
    yt, yp = _v(y_true), _v(y_pred)
    if len(yt) != len(yp):
        raise ValueError(f'Found input variables with inconsistent numbers of samples: [{len(yt)}, {len(yp)}]')
    multi = bool(yt) and isinstance(yt[0], (list, tuple))
    if multi:
        k = len(yt[0])
        if yp and not isinstance(yp[0], (list, tuple)):
            raise ValueError('y_true and y_pred have different number of output')
        T = [[float(r[j]) for r in yt] for j in range(k)]
        P = [[float(r[j]) for r in yp] for j in range(k)]
    else:
        T = [[float(v[0]) if isinstance(v, (list, tuple)) else float(v) for v in yt]]
        P = [[float(v[0]) if isinstance(v, (list, tuple)) else float(v) for v in yp]]
    return T, P, _weights(sample_weight, len(yt)), multi


def _multi(values, multioutput, multi, weights_for_variance=None):
    if multioutput == 'raw_values':
        return values if multi else values
    if multioutput == 'uniform_average' or multioutput is None:
        return sum(values) / len(values)
    if multioutput == 'variance_weighted':
        wv = weights_for_variance
        s = sum(wv)
        if s == 0:
            return sum(values) / len(values)
        return sum(a * b for a, b in zip(values, wv)) / s
    mw = [float(v) for v in _v(multioutput)]
    return sum(a * b for a, b in zip(values, mw)) / sum(mw)


def mean_squared_error(y_true, y_pred, *, sample_weight=None, multioutput='uniform_average'):
    T, P, w, multi = _reg_inputs(y_true, y_pred, sample_weight)
    vals = [_avg([(a - b) ** 2 for a, b in zip(t, p)], w) for t, p in zip(T, P)]
    return _multi(vals, multioutput, multi)


def root_mean_squared_error(y_true, y_pred, *, sample_weight=None, multioutput='uniform_average'):
    T, P, w, multi = _reg_inputs(y_true, y_pred, sample_weight)
    vals = [math.sqrt(_avg([(a - b) ** 2 for a, b in zip(t, p)], w)) for t, p in zip(T, P)]
    return _multi(vals, multioutput, multi)


def mean_absolute_error(y_true, y_pred, *, sample_weight=None, multioutput='uniform_average'):
    T, P, w, multi = _reg_inputs(y_true, y_pred, sample_weight)
    vals = [_avg([abs(a - b) for a, b in zip(t, p)], w) for t, p in zip(T, P)]
    return _multi(vals, multioutput, multi)


def _weighted_median(v, w):
    if w is None:
        s = sorted(v); n = len(s)
        return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])
    order = sorted(range(len(v)), key=v.__getitem__)
    cum, tot = 0.0, sum(w)
    for i in order:                       # scikit-learn's _weighted_percentile (lower weighted median)
        cum += w[i]
        if cum >= 0.5 * tot:
            return v[i]
    return v[order[-1]]


def median_absolute_error(y_true, y_pred, *, multioutput='uniform_average', sample_weight=None):
    T, P, w, multi = _reg_inputs(y_true, y_pred, sample_weight)
    vals = [_weighted_median([abs(a - b) for a, b in zip(t, p)], w) for t, p in zip(T, P)]
    return _multi(vals, multioutput, multi)


def max_error(y_true, y_pred):
    T, P, _, multi = _reg_inputs(y_true, y_pred, None)
    if multi:
        raise ValueError('Multioutput not supported in max_error')
    return max(abs(a - b) for a, b in zip(T[0], P[0]))


def mean_absolute_percentage_error(y_true, y_pred, *, sample_weight=None, multioutput='uniform_average'):
    T, P, w, multi = _reg_inputs(y_true, y_pred, sample_weight)
    vals = [_avg([abs(b - a) / max(abs(a), _EPS) for a, b in zip(t, p)], w) for t, p in zip(T, P)]
    return _multi(vals, multioutput, multi)


def mean_squared_log_error(y_true, y_pred, *, sample_weight=None, multioutput='uniform_average'):
    T, P, w, multi = _reg_inputs(y_true, y_pred, sample_weight)
    if any(v <= -1 for t in T for v in t) or any(v <= -1 for p in P for v in p):
        raise ValueError('Mean Squared Logarithmic Error cannot be used when targets contain values less than or equal to -1.')
    vals = [_avg([(math.log1p(a) - math.log1p(b)) ** 2 for a, b in zip(t, p)], w) for t, p in zip(T, P)]
    return _multi(vals, multioutput, multi)


def root_mean_squared_log_error(y_true, y_pred, *, sample_weight=None, multioutput='uniform_average'):
    T, P, w, multi = _reg_inputs(y_true, y_pred, sample_weight)
    vals = [math.sqrt(_avg([(math.log1p(a) - math.log1p(b)) ** 2 for a, b in zip(t, p)], w)) for t, p in zip(T, P)]
    return _multi(vals, multioutput, multi)


def _r2_parts(t, p, w):
    mu = _avg(t, w)
    ww = w or [1.0] * len(t)
    num = sum(wi * (a - b) ** 2 for wi, a, b in zip(ww, t, p))
    den = sum(wi * (a - mu) ** 2 for wi, a in zip(ww, t))
    return num, den


def r2_score(y_true, y_pred, *, sample_weight=None, multioutput='uniform_average', force_finite=True):
    T, P, w, multi = _reg_inputs(y_true, y_pred, sample_weight)
    if len(T[0]) < 2:
        warnings.warn('R^2 score is not well-defined with less than two samples.', UndefinedMetricWarning, stacklevel=2)
        return math.nan
    vals, dens = [], []
    for t, p in zip(T, P):
        num, den = _r2_parts(t, p, w)
        dens.append(den)
        if den == 0:
            vals.append((1.0 if num == 0 else 0.0) if force_finite else (math.nan if num == 0 else -math.inf))
        else:
            vals.append(1.0 - num / den)
    return _multi(vals, multioutput, multi, dens)


def explained_variance_score(y_true, y_pred, *, sample_weight=None, multioutput='uniform_average', force_finite=True):
    T, P, w, multi = _reg_inputs(y_true, y_pred, sample_weight)
    vals, dens = [], []
    for t, p in zip(T, P):
        diff = [a - b for a, b in zip(t, p)]
        md = _avg(diff, w)
        num = _avg([(d - md) ** 2 for d in diff], w)
        mt = _avg(t, w)
        den = _avg([(a - mt) ** 2 for a in t], w)
        dens.append(den)
        if den == 0:
            vals.append((1.0 if num == 0 else 0.0) if force_finite else (math.nan if num == 0 else -math.inf))
        else:
            vals.append(1.0 - num / den)
    return _multi(vals, multioutput, multi, dens)


def mean_tweedie_deviance(y_true, y_pred, *, sample_weight=None, power=0):
    T, P, w, _ = _reg_inputs(y_true, y_pred, sample_weight)
    t, p = T[0], P[0]
    if power == 0:
        dev = [(a - b) ** 2 for a, b in zip(t, p)]
    elif power == 1:
        dev = [2 * ((a * math.log(a / b) if a > 0 else 0.0) - a + b) for a, b in zip(t, p)]
    elif power == 2:
        dev = [2 * (math.log(b / a) + a / b - 1) for a, b in zip(t, p)]
    else:
        q = power
        dev = [2 * ((max(a, 0) ** (2 - q)) / ((1 - q) * (2 - q)) - a * b ** (1 - q) / (1 - q) + b ** (2 - q) / (2 - q))
               for a, b in zip(t, p)]
    return _avg(dev, w)


def mean_poisson_deviance(y_true, y_pred, *, sample_weight=None):
    return mean_tweedie_deviance(y_true, y_pred, sample_weight=sample_weight, power=1)


def mean_gamma_deviance(y_true, y_pred, *, sample_weight=None):
    return mean_tweedie_deviance(y_true, y_pred, sample_weight=sample_weight, power=2)


def d2_absolute_error_score(y_true, y_pred, *, sample_weight=None, multioutput='uniform_average'):
    T, P, w, multi = _reg_inputs(y_true, y_pred, sample_weight)
    vals = []
    for t, p in zip(T, P):
        num = _avg([abs(a - b) for a, b in zip(t, p)], w)
        med = _weighted_median(t, w)
        den = _avg([abs(a - med) for a in t], w)
        vals.append(1.0 - num / den if den else (1.0 if num == 0 else 0.0))
    return _multi(vals, multioutput, multi)


# ======================================================================= clustering
def contingency_matrix(labels_true, labels_pred, *, eps=None, sparse=False, dtype=int):
    lt, lp = _check_pair(labels_true, labels_pred)
    ct, cp = _labels_of(lt), _labels_of(lp)
    it, ip = {c: i for i, c in enumerate(ct)}, {c: i for i, c in enumerate(cp)}
    M = [[0] * len(cp) for _ in ct]
    for a, b in zip(lt, lp):
        M[it[a]][ip[b]] += 1
    if eps is not None:
        M = [[v + eps for v in r] for r in M]
    return M


def _comb2(x):
    return x * (x - 1) / 2.0


def pair_confusion_matrix(labels_true, labels_pred):
    M = contingency_matrix(labels_true, labels_pred)
    n = sum(map(sum, M))
    nc = [sum(r) for r in M]
    nk = [sum(M[i][j] for i in range(len(M))) for j in range(len(M[0]))] if M else []
    sum_sq = sum(v * v for r in M for v in r)
    C11 = sum_sq - n
    C01 = sum(v * v for v in nk) - sum_sq
    C10 = sum(v * v for v in nc) - sum_sq
    C00 = n * n - C01 - C10 - sum_sq
    return [[C00, C01], [C10, C11]]


def rand_score(labels_true, labels_pred):
    (tn, fp), (fn, tp) = pair_confusion_matrix(labels_true, labels_pred)
    num, den = tn + tp, tn + fp + fn + tp
    if num == den or den == 0:
        return 1.0
    return num / den


def adjusted_rand_score(labels_true, labels_pred):
    (tn, fp), (fn, tp) = pair_confusion_matrix(labels_true, labels_pred)
    tn, fp, fn, tp = float(tn), float(fp), float(fn), float(tp)
    if fn == 0 and fp == 0:
        return 1.0
    return 2.0 * (tp * tn - fn * fp) / ((tp + fn) * (fn + tn) + (tp + fp) * (fp + tn))


def _entropy(labels):
    labels = _flat1(labels)
    n = len(labels)
    if n == 0:
        return 1.0
    cnt = {}
    for v in labels:
        cnt[v] = cnt.get(v, 0) + 1
    if len(cnt) == 1:
        return 0.0
    return -sum((c / n) * (math.log(c) - math.log(n)) for c in cnt.values())


def mutual_info_score(labels_true, labels_pred, *, contingency=None):
    M = contingency_matrix(labels_true, labels_pred) if contingency is None else _v(contingency)
    tot = float(sum(map(sum, M)))
    if len(M) == 1 or (M and len(M[0]) == 1):
        return 0.0
    pi = [sum(r) for r in M]
    pj = [sum(M[i][j] for i in range(len(M))) for j in range(len(M[0]))]
    mi = 0.0
    lt = math.log(tot); lsi, lsj = math.log(sum(pi)), math.log(sum(pj))
    for i, r in enumerate(M):
        for j, v in enumerate(r):
            if v:
                c = v / tot
                term = c * (math.log(v) - lt) + c * (-math.log(pi[i] * pj[j]) + lsi + lsj)
                if abs(term) >= _EPS:
                    mi += term
    return max(0.0, mi)


def _gen_avg(u, v, method):
    if method == 'min':
        return min(u, v)
    if method == 'geometric':
        return math.sqrt(u * v)
    if method == 'arithmetic':
        return (u + v) / 2
    if method == 'max':
        return max(u, v)
    raise ValueError("'average_method' must be 'min', 'geometric', 'arithmetic', or 'max'")


def normalized_mutual_info_score(labels_true, labels_pred, *, average_method='arithmetic'):
    lt, lp = _check_pair(labels_true, labels_pred)
    ct, cp = set(lt), set(lp)
    if (len(ct) == len(cp) == 1) or (len(ct) == len(cp) == 0):
        return 1.0
    mi = mutual_info_score(lt, lp)
    if mi == 0:
        return 0.0
    return float(mi / _gen_avg(_entropy(lt), _entropy(lp), average_method))


def _expected_mutual_info(M, n):
    a = [sum(r) for r in M]
    b = [sum(M[i][j] for i in range(len(M))) for j in range(len(M[0]))]
    N = int(n)
    lg = [0.0] * (N + 2)
    for i in range(2, N + 2):
        lg[i] = lg[i - 1] + math.log(i - 1)            # lg[i] = log((i-1)!)
    lf = lambda x: lg[int(x) + 1]
    emi = 0.0
    for ai in a:
        for bj in b:
            lo = max(1, int(ai + bj - N))
            hi = int(min(ai, bj))
            for nij in range(lo, hi + 1):
                term = (nij / N) * (math.log(N * nij) - math.log(ai * bj))
                lp = (lf(ai) + lf(bj) + lf(N - ai) + lf(N - bj) - lf(N) - lf(nij) - lf(ai - nij) - lf(bj - nij)
                      - lf(N - ai - bj + nij))
                emi += term * math.exp(lp)
    return emi


def adjusted_mutual_info_score(labels_true, labels_pred, *, average_method='arithmetic'):
    lt, lp = _check_pair(labels_true, labels_pred)
    n = len(lt)
    ct, cp = set(lt), set(lp)
    if (len(ct) == len(cp) == 1) or (len(ct) == len(cp) == 0):
        return 1.0
    M = contingency_matrix(lt, lp)
    mi = mutual_info_score(lt, lp, contingency=M)
    emi = _expected_mutual_info(M, n)
    h_true, h_pred = _entropy(lt), _entropy(lp)
    normalizer = _gen_avg(h_true, h_pred, average_method)
    denominator = normalizer - emi
    if denominator < 0:
        denominator = min(denominator, -_EPS)
    else:
        denominator = max(denominator, _EPS)
    return float((mi - emi) / denominator)


def homogeneity_completeness_v_measure(labels_true, labels_pred, *, beta=1.0):
    lt, lp = _check_pair(labels_true, labels_pred)
    if not lt:
        return 1.0, 1.0, 1.0
    h_c, h_k = _entropy(lt), _entropy(lp)
    mi = mutual_info_score(lt, lp)
    hom = mi / h_c if h_c else 1.0
    com = mi / h_k if h_k else 1.0
    v = 0.0 if hom + com == 0 else (1 + beta) * hom * com / (beta * hom + com)
    return float(hom), float(com), float(v)


def homogeneity_score(labels_true, labels_pred):
    return homogeneity_completeness_v_measure(labels_true, labels_pred)[0]


def completeness_score(labels_true, labels_pred):
    return homogeneity_completeness_v_measure(labels_true, labels_pred)[1]


def v_measure_score(labels_true, labels_pred, *, beta=1.0):
    return homogeneity_completeness_v_measure(labels_true, labels_pred, beta=beta)[2]


def fowlkes_mallows_score(labels_true, labels_pred, *, sparse=False):
    lt, lp = _check_pair(labels_true, labels_pred)
    n = len(lt)
    M = contingency_matrix(lt, lp)
    tk = sum(v * v for r in M for v in r) - n
    pk = sum(sum(M[i][j] for i in range(len(M))) ** 2 for j in range(len(M[0]))) - n
    qk = sum(sum(r) ** 2 for r in M) - n
    return math.sqrt(tk / pk) * math.sqrt(tk / qk) if tk != 0 else 0.0


def _cluster_input(X, labels):
    from vectorphile.ml.tree import Matrix
    M = X if isinstance(X, Matrix) else Matrix(X)
    f = M.flat()
    lab = _flat1(labels)
    if len(lab) != M.n:
        raise ValueError(f'Found input variables with inconsistent numbers of samples: [{M.n}, {len(lab)}]')
    cls = _labels_of(lab)
    idx = {c: i for i, c in enumerate(cls)}
    k = len(cls)
    if not 1 < k < M.n:
        raise ValueError(f'Number of labels is {k}. Valid values are 2 to n_samples - 1 (inclusive)')
    return f, M.n, M.p, [idx[v] for v in lab], k


def silhouette_samples(X, labels, *, metric='euclidean', **kwds):
    from vectorphile._core import _vp_kern as _K
    if metric not in ('euclidean', 'l2'):
        raise NotImplementedError("silhouette supports metric='euclidean'.")
    f, n, p, lab, k = _cluster_input(X, labels)
    count = [0] * k
    for c in lab:
        count[c] += 1
    out = [0.0] * n
    chunk = max(1, min(n, 2_000_000 // max(1, n)))
    for s in range(0, n, chunk):
        m = min(chunk, n - s)
        d2 = _array.array('d'); d2.frombytes(_K.sqdist(f[s * p:(s + m) * p], m, f, n, p))
        for r in range(m):
            sums = [0.0] * k
            row = r * n
            for j in range(n):
                v = d2[row + j]
                sums[lab[j]] += math.sqrt(v) if v > 0 else 0.0
            i = s + r; c = lab[i]
            if count[c] <= 1:
                out[i] = 0.0
                continue
            a = sums[c] / (count[c] - 1)
            b = min(sums[t] / count[t] for t in range(k) if t != c)
            out[i] = (b - a) / max(a, b) if max(a, b) > 0 else 0.0
    return out


def silhouette_score(X, labels, *, metric='euclidean', sample_size=None, random_state=None, **kwds):
    if sample_size is not None:
        import random as _r
        from vectorphile.ml.tree import Matrix
        M = X if isinstance(X, Matrix) else Matrix(X)
        lab = _flat1(labels)
        idx = list(range(M.n)); _r.Random(random_state).shuffle(idx); idx = sorted(idx[:sample_size])
        f = M.flat(); p = M.p
        sub = _array.array('d')
        for i in idx:
            sub.extend(f[i * p:(i + 1) * p])
        S = Matrix.__new__(Matrix); S.buf, S.n, S.p = sub, len(idx), p
        X, labels = S, [lab[i] for i in idx]
    s = silhouette_samples(X, labels, metric=metric)
    return float(sum(s) / len(s))


def _centroids(f, n, p, lab, k):
    C = [[0.0] * p for _ in range(k)]
    cnt = [0] * k
    for i in range(n):
        c = lab[i]; cnt[c] += 1
        row = C[c]
        for j in range(p):
            row[j] += f[i * p + j]
    return [[v / cnt[c] for v in C[c]] for c in range(k)], cnt


def davies_bouldin_score(X, labels):
    f, n, p, lab, k = _cluster_input(X, labels)
    C, cnt = _centroids(f, n, p, lab, k)
    intra = [0.0] * k
    for i in range(n):
        c = lab[i]
        intra[c] += math.sqrt(sum((f[i * p + j] - C[c][j]) ** 2 for j in range(p)))
    intra = [intra[c] / cnt[c] for c in range(k)]
    cd = [[math.sqrt(sum((C[a][j] - C[b][j]) ** 2 for j in range(p))) for b in range(k)] for a in range(k)]
    if all(abs(v) < _EPS for v in intra) or all(abs(v) < _EPS for r in cd for v in r):
        return 0.0
    scores = []
    for a in range(k):
        best = -math.inf
        for b in range(k):
            d = cd[a][b] if cd[a][b] != 0 else math.inf
            v = (intra[a] + intra[b]) / d
            if v > best:
                best = v
        scores.append(best)
    return float(sum(scores) / k)


def calinski_harabasz_score(X, labels):
    f, n, p, lab, k = _cluster_input(X, labels)
    C, cnt = _centroids(f, n, p, lab, k)
    mean = [sum(f[i * p + j] for i in range(n)) / n for j in range(p)]
    extra = sum(cnt[c] * sum((C[c][j] - mean[j]) ** 2 for j in range(p)) for c in range(k))
    intra = sum(sum((f[i * p + j] - C[lab[i]][j]) ** 2 for j in range(p)) for i in range(n))
    return 1.0 if intra == 0.0 else float(extra * (n - k) / (intra * (k - 1.0)))


# ======================================================================= scorers
class _Scorer:
    def __init__(self, fn, sign, response, kwargs, name):
        self._score_func, self._sign, self._response, self._kwargs, self._name = fn, sign, response, kwargs, name

    def __repr__(self):
        return f'make_scorer({self._score_func.__name__}{"" if self._sign > 0 else ", greater_is_better=False"})'

    def _get_response(self, est, X):
        methods = self._response if isinstance(self._response, (list, tuple)) else [self._response]
        for m in methods:
            if hasattr(est, m):
                out = getattr(est, m)(X)
                if m == 'predict_proba' and self._binary_column:
                    out = _v(out)
                    if out and isinstance(out[0], (list, tuple)) and len(out[0]) == 2:
                        out = [r[1] for r in out]
                return out
        raise AttributeError(f'{type(est).__name__} has none of the methods {methods}')

    _binary_column = False

    def __call__(self, estimator, X, y_true, sample_weight=None, **kw):
        y_pred = self._get_response(estimator, X)
        if self._binary_column is False and self._response != 'predict' and self._name in ('roc_auc', 'average_precision'):
            pass
        extra = dict(self._kwargs)
        if sample_weight is not None:
            extra['sample_weight'] = sample_weight
        return self._sign * self._score_func(y_true, y_pred, **extra)


def make_scorer(score_func, *, response_method='predict', greater_is_better=True, **kwargs):
    return _Scorer(score_func, 1 if greater_is_better else -1, response_method, kwargs, getattr(score_func, '__name__', 'score'))


class _BinaryProbaScorer(_Scorer):
    """roc_auc / average_precision: positive-class column for binary problems, the full matrix otherwise"""

    def __call__(self, estimator, X, y_true, sample_weight=None, **kw):
        methods = self._response
        out = None
        for m in methods:
            if hasattr(estimator, m):
                out = _v(getattr(estimator, m)(X)); break
        if out is None:
            raise AttributeError(f'{type(estimator).__name__} has none of the methods {methods}')
        if out and isinstance(out[0], (list, tuple)) and len(out[0]) == 2:
            out = [r[1] for r in out]
        extra = dict(self._kwargs)
        if sample_weight is not None:
            extra['sample_weight'] = sample_weight
        return self._sign * self._score_func(y_true, out, **extra)


def _build_scorers():
    S = {}
    S['accuracy'] = make_scorer(accuracy_score)
    S['balanced_accuracy'] = make_scorer(balanced_accuracy_score)
    S['matthews_corrcoef'] = make_scorer(matthews_corrcoef)
    S['explained_variance'] = make_scorer(explained_variance_score)
    S['r2'] = make_scorer(r2_score)
    S['max_error'] = make_scorer(max_error, greater_is_better=False)
    S['neg_max_error'] = S['max_error']
    S['neg_mean_squared_error'] = make_scorer(mean_squared_error, greater_is_better=False)
    S['neg_root_mean_squared_error'] = make_scorer(root_mean_squared_error, greater_is_better=False)
    S['neg_mean_absolute_error'] = make_scorer(mean_absolute_error, greater_is_better=False)
    S['neg_median_absolute_error'] = make_scorer(median_absolute_error, greater_is_better=False)
    S['neg_mean_absolute_percentage_error'] = make_scorer(mean_absolute_percentage_error, greater_is_better=False)
    S['neg_mean_squared_log_error'] = make_scorer(mean_squared_log_error, greater_is_better=False)
    S['neg_root_mean_squared_log_error'] = make_scorer(root_mean_squared_log_error, greater_is_better=False)
    S['neg_mean_poisson_deviance'] = make_scorer(mean_poisson_deviance, greater_is_better=False)
    S['neg_mean_gamma_deviance'] = make_scorer(mean_gamma_deviance, greater_is_better=False)
    S['d2_absolute_error_score'] = make_scorer(d2_absolute_error_score)
    S['neg_log_loss'] = make_scorer(log_loss, response_method='predict_proba', greater_is_better=False)
    S['neg_brier_score'] = _BinaryProbaScorer(brier_score_loss, -1, ['predict_proba'], {}, 'brier')
    S['roc_auc'] = _BinaryProbaScorer(roc_auc_score, 1, ['decision_function', 'predict_proba'], {}, 'roc_auc')
    S['average_precision'] = _BinaryProbaScorer(average_precision_score, 1, ['decision_function', 'predict_proba'], {}, 'ap')
    for mc in ('ovr', 'ovo'):
        S[f'roc_auc_{mc}'] = make_scorer(roc_auc_score, response_method='predict_proba', multi_class=mc)
        S[f'roc_auc_{mc}_weighted'] = make_scorer(roc_auc_score, response_method='predict_proba', multi_class=mc, average='weighted')
    S['top_k_accuracy'] = make_scorer(top_k_accuracy_score, response_method=['decision_function', 'predict_proba'])
    for name, fn in (('precision', precision_score), ('recall', recall_score), ('f1', f1_score), ('jaccard', jaccard_score)):
        S[name] = make_scorer(fn, average='binary')
        for avg in ('macro', 'micro', 'weighted'):
            S[f'{name}_{avg}'] = make_scorer(fn, average=avg)
    for name, fn in (('adjusted_rand_score', adjusted_rand_score), ('rand_score', rand_score),
                     ('homogeneity_score', homogeneity_score), ('completeness_score', completeness_score),
                     ('v_measure_score', v_measure_score), ('mutual_info_score', mutual_info_score),
                     ('adjusted_mutual_info_score', adjusted_mutual_info_score),
                     ('normalized_mutual_info_score', normalized_mutual_info_score), ('fowlkes_mallows_score', fowlkes_mallows_score)):
        S[name] = make_scorer(fn)
    return S


_SCORERS = _build_scorers()


def get_scorer_names():
    return sorted(_SCORERS)


def get_scorer(scoring):
    if callable(scoring):
        return scoring
    if scoring not in _SCORERS:
        raise ValueError(f'{scoring!r} is not a valid scoring value. Use get_scorer_names() to get valid options.')
    return _SCORERS[scoring]


def check_scoring(estimator, scoring=None, *, allow_none=False):
    if scoring is None:
        if hasattr(estimator, 'score'):
            return lambda est, X, y, sample_weight=None, **kw: est.score(X, y) if sample_weight is None else est.score(X, y, sample_weight=sample_weight)
        if allow_none:
            return None
        raise TypeError(f"If no scoring is specified, the estimator passed should have a 'score' method. The estimator {estimator!r} does not.")
    return get_scorer(scoring)


# ---------------------------------------------------------------- short names kept from the earlier API
def mse(y_true, y_pred):
    return mean_squared_error(y_true, y_pred)


def rmse(y_true, y_pred):
    return root_mean_squared_error(y_true, y_pred)


def mae(y_true, y_pred):
    return mean_absolute_error(y_true, y_pred)


__all__ = [n for n in dir() if not n.startswith('_') and n not in ('annotations', 'bisect', 'math', 'warnings')]


from vectorphile.ml.metrics_extra import *  # noqa: E402,F401,F403  (it builds on the functions above)
from vectorphile.ml.pairwise import *  # noqa: E402,F401,F403
from vectorphile.ml import metrics_extra as _e, pairwise as _p  # noqa: E402
__all__ += _e.__all__ + _p.__all__
