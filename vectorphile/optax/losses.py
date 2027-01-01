"""Loss functions.  Each returns one value per example; take the mean yourself."""
from __future__ import annotations

import math
import operator

from vectorphile import numpy as np

from . import _tree as T

__all__ = ['binary_dice_loss', 'binary_logistic_loss', 'binary_sparsemax_loss', 'convex_kl_divergence', 'cosine_distance', 'cosine_similarity',
           'ctc_loss', 'ctc_loss_with_forward_probs', 'dice_loss', 'generalized_kl_divergence', 'hinge_loss', 'huber_loss', 'kl_divergence',
           'kl_divergence_with_log_targets', 'l2_loss', 'log_cosh', 'make_fenchel_young_loss', 'multiclass_generalized_dice_loss',
           'multiclass_hinge_loss', 'multiclass_logistic_loss', 'multiclass_perceptron_loss', 'multiclass_sparsemax_loss', 'ntxent',
           'perceptron_loss', 'poly_loss_cross_entropy', 'ranking_softmax_loss', 'safe_softmax_cross_entropy', 'sigmoid_binary_cross_entropy',
           'sigmoid_focal_loss', 'smooth_labels', 'softmax_cross_entropy', 'softmax_cross_entropy_with_integer_labels', 'sparsemax_loss',
           'squared_error', 'triplet_margin_loss']

_INF = float('inf')


# ---------------------------------------------------------------------------
# Small numeric helpers
# ---------------------------------------------------------------------------

def _arr(x):
    return np.asarray(T.unwrap(x))


def _kind(x):
    d = getattr(x, 'dtype', None)
    if d is None: return 'b' if isinstance(x, bool) else 'i' if isinstance(x, int) else 'f'
    return getattr(d, 'kind', 'f')


def _check_floating(x, what='logits'):
    if _kind(x) not in 'fc':
        raise ValueError('`%s` must have a floating-point dtype, got %s' % (what, getattr(x, 'dtype', type(x).__name__)))


def _check_integer(x, what='labels'):
    if _kind(x) not in 'iu':
        raise ValueError('`%s` must have an integer dtype, got %s' % (what, getattr(x, 'dtype', type(x).__name__)))


def _check_same_shape(a, b):
    if a.shape != b.shape:
        raise ValueError('Arrays must have equal shapes, got %s and %s' % (a.shape, b.shape))


def _softplus(x):
    return np.logaddexp(x, 0.0)


def _log_sigmoid(x):
    return -_softplus(-x)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _sum(a, axis=None, where=None, keepdims=False):
    if where is not None: a = np.where(where, a, 0.0)
    return np.sum(a, axis=axis, keepdims=keepdims)


def _logsumexp(x, axis=-1, where=None, keepdims=False):
    xm = np.where(where, x, -_INF) if where is not None else x
    mx = np.max(xm, axis=axis, keepdims=True)
    mx = np.where(np.isfinite(mx), mx, 0.0)
    out = np.log(_sum(np.exp(xm - mx), axis=axis, keepdims=True)) + mx
    return out if keepdims else np.squeeze(out, axis=axis)


def _log_softmax(x, axis=-1, where=None):
    xm = np.where(where, x, -_INF) if where is not None else x
    mx = np.max(xm, axis=axis, keepdims=True)
    mx = np.where(np.isfinite(mx), mx, 0.0)
    shifted = x - mx
    out = shifted - np.log(_sum(np.exp(shifted), axis=axis, where=where, keepdims=True))
    return np.where(where, out, -_INF) if where is not None else out


def _softmax(x, axis=-1, where=None):
    xm = np.where(where, x, -_INF) if where is not None else x
    mx = np.max(xm, axis=axis, keepdims=True)
    mx = np.where(np.isfinite(mx), mx, 0.0)
    un = np.exp(x - mx)
    out = un / _sum(un, axis=axis, where=where, keepdims=True)
    return np.where(where, out, 0.0) if where is not None else out


def _one_hot(labels, num_classes, dtype='float64'):
    labels = _arr(labels)
    return (np.expand_dims(labels, -1) == np.arange(num_classes)).astype(dtype)


def _float_dtype(x):
    d = getattr(x, 'dtype', None)
    return d if d is not None and getattr(d, 'kind', 'f') == 'f' else np.dtype('float64')


def _rows(x):
    """The 1-D slices of ``x`` along its last axis, and the shape the results go back into"""
    x = _arr(x)
    lead = x.shape[:-1]
    return np.reshape(x, (-1, x.shape[-1])), lead


def _back(values, lead):
    out = np.asarray(values)
    return out.reshape(lead) if lead else T.scalar(out.reshape(()))


def _axis(axis, ndim):
    axis = operator.index(axis)
    if 0 <= axis < ndim: return axis
    if -ndim <= axis < 0: return axis + ndim
    raise ValueError('axis %d is out of bounds for array of dimension %d' % (axis, ndim))


# ---------------------------------------------------------------------------
# Regression
# ---------------------------------------------------------------------------

def squared_error(predictions, targets=None):
    predictions = _arr(predictions); _check_floating(predictions, 'predictions')
    if targets is not None:
        targets = _arr(targets); _check_same_shape(predictions, targets)
        return (predictions - targets) ** 2
    return predictions ** 2


def l2_loss(predictions, targets=None):
    return 0.5 * squared_error(predictions, targets)


def huber_loss(predictions, targets=None, *, delta=1.0):
    predictions = _arr(predictions); _check_floating(predictions, 'predictions')
    errors = predictions - _arr(targets) if targets is not None else predictions
    abs_errors = np.abs(errors)
    quadratic = np.minimum(abs_errors, delta)
    linear = abs_errors - quadratic
    return 0.5 * quadratic ** 2 + delta * linear


def log_cosh(predictions, targets=None):
    predictions = _arr(predictions); _check_floating(predictions, 'predictions')
    errors = predictions - _arr(targets) if targets is not None else predictions
    return np.logaddexp(errors, -errors) - math.log(2.0)


def cosine_similarity(predictions, targets, *, epsilon=0.0, axis=-1, where=None):
    a = _arr(predictions); b = _arr(targets)
    _check_floating(a, 'predictions'); _check_floating(b, 'targets')
    if where is not None:
        a = np.where(where, a, 0); b = np.where(where, b, 0)
    a_norm = np.sqrt(np.maximum(_sum(np.square(a), axis=axis, where=where, keepdims=True), epsilon))
    b_norm = np.sqrt(np.maximum(_sum(np.square(b), axis=axis, where=where, keepdims=True), epsilon))
    return _sum((a / a_norm) * (b / b_norm), axis=axis, where=where)


def cosine_distance(predictions, targets, *, epsilon=0.0, axis=-1, where=None):
    return 1.0 - cosine_similarity(predictions, targets, epsilon=epsilon, axis=axis, where=where)


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------

def sigmoid_binary_cross_entropy(logits, labels):
    logits = _arr(logits); _check_floating(logits)
    labels = _arr(labels).astype(logits.dtype)
    return -labels * _log_sigmoid(logits) - (1.0 - labels) * _log_sigmoid(-logits)


binary_logistic_loss = sigmoid_binary_cross_entropy


def hinge_loss(predictor_outputs, targets):
    return np.maximum(0, 1 - _arr(predictor_outputs) * _arr(targets))


def perceptron_loss(predictor_outputs, targets):
    p = _arr(predictor_outputs); t = _arr(targets)
    _check_same_shape(p, t)
    return np.maximum(0, -p * t)


def _sparse_plus(x):
    return np.where(x <= -1.0, 0.0, np.where(x >= 1.0, x, (x + 1.0) ** 2 / 4))


def sparsemax_loss(logits, labels):
    logits = _arr(logits)
    return _sparse_plus(np.where(_arr(labels), -logits, logits))


binary_sparsemax_loss = sparsemax_loss


def safe_softmax_cross_entropy(logits, labels):
    logits = _arr(logits); labels = _arr(labels); _check_floating(logits)
    lsm = _log_softmax(logits, axis=-1)
    return -np.sum(np.where(labels != 0.0, labels * np.where(labels != 0.0, lsm, 0.0), 0.0), axis=-1)


def softmax_cross_entropy(logits, labels, axis=-1, where=None):
    logits = _arr(logits); labels = _arr(labels); _check_floating(logits)
    if where is not None:
        where = _arr(where)
        if where.ndim != logits.ndim: where = np.expand_dims(where, axis)
    log_probs = _log_softmax(logits, axis, where)
    if where is None: return -np.sum(labels * log_probs, axis=axis)
    return -np.sum(np.where(where, labels * np.where(where, log_probs, 0.0), 0.0), axis=axis)


def softmax_cross_entropy_with_integer_labels(logits, labels, axis=-1, where=None):
    logits = _arr(logits); labels = _arr(labels)
    _check_floating(logits); _check_integer(labels)
    if where is not None:
        where = _arr(where)
        if where.ndim != logits.ndim: where = np.expand_dims(where, axis)
    if isinstance(axis, int):
        axis = _axis(axis, logits.ndim)
    elif isinstance(axis, tuple):
        logit_axis = tuple(_axis(a, logits.ndim) for a in axis)
        batch_axis = tuple(x for x in range(logits.ndim) if x not in logit_axis)
        axis = len(batch_axis)
        logits = logits.transpose(batch_axis + logit_axis)
        logits = logits.reshape(logits.shape[:len(batch_axis)] + (-1,))
        if where is not None:
            where = np.broadcast_to(where, where.shape).transpose(batch_axis + logit_axis)
            where = where.reshape(where.shape[:len(batch_axis)] + (-1,))
    else:
        raise ValueError("Keyword argument 'axis' must be of type 'int' or 'tuple[int, ...]' but actual type is %s." % (type(axis),))
    label_logits = np.squeeze(np.take_along_axis(logits, np.expand_dims(labels, axis), axis=axis), axis=axis)
    out = _logsumexp(logits, axis=axis, where=where) - label_logits
    if where is not None: out = np.where(np.any(where, axis), out, 0.0)
    return out


multiclass_logistic_loss = softmax_cross_entropy_with_integer_labels


def multiclass_hinge_loss(scores, labels):
    scores = _arr(scores)
    one_hot = _one_hot(labels, scores.shape[-1], scores.dtype)
    return np.max(scores + 1.0 - one_hot, axis=-1) - np.sum(scores * one_hot, axis=-1)


def multiclass_perceptron_loss(scores, labels):
    scores = _arr(scores)
    one_hot = _one_hot(labels, scores.shape[-1], scores.dtype)
    return np.max(scores, axis=-1) - np.sum(scores * one_hot, axis=-1)


def poly_loss_cross_entropy(logits, labels, *, epsilon=2.0, axis=-1, where=None):
    logits = _arr(logits); labels = _arr(labels)
    _check_floating(logits); _check_floating(labels, 'labels')
    p = _softmax(logits, axis=axis, where=where)
    one_minus_pt = _sum(labels * (1 - p), axis=axis, where=where)
    return softmax_cross_entropy(logits=logits, labels=labels, axis=axis, where=where) + epsilon * one_minus_pt


def kl_divergence(log_predictions, targets, axis=-1, where=None):
    lp = _arr(log_predictions); t = _arr(targets)
    _check_floating(lp, 'log_predictions'); _check_floating(t, 'targets')
    loss = t * (np.where(t == 0, 0.0, np.log(np.where(t == 0, 1.0, t))) - lp)
    return _sum(loss, axis=axis, where=where)


def kl_divergence_with_log_targets(log_predictions, log_targets, axis=-1, where=None):
    lp = _arr(log_predictions); lt = _arr(log_targets)
    _check_floating(lp, 'log_predictions'); _check_floating(lt, 'log_targets')
    return _sum(np.exp(lt) * (lt - lp), axis=axis, where=where)


def generalized_kl_divergence(log_predictions, targets, axis=-1, where=None):
    lp = _arr(log_predictions); t = _arr(targets)
    return kl_divergence(lp, t, axis=axis, where=where) + _sum(np.exp(lp) - t, axis=axis, where=where)


convex_kl_divergence = generalized_kl_divergence


def ctc_loss_with_forward_probs(logits, logit_paddings, labels, label_paddings, *, blank_id=0, log_epsilon=-100000.0):
    """Connectionist temporal classification loss, with the forward probabilities it was computed from.

    ``logits`` is (batch, time, classes); ``labels`` is (batch, label length); the
    padding arrays hold 1.0 where a position is padding.
    """
    logits = _arr(logits); logit_paddings = _arr(logit_paddings); labels = _arr(labels); label_paddings = _arr(label_paddings)
    if logits.ndim != 3: raise ValueError('`logits` must have rank 3, got shape %s' % (logits.shape,))
    if labels.ndim != 2: raise ValueError('`labels` must have rank 2, got shape %s' % (labels.shape,))
    _check_same_shape(labels, label_paddings)
    if logits.shape[:2] != logit_paddings.shape:
        raise ValueError('Arrays must have equal shapes, got %s and %s' % (logits.shape[:2], logit_paddings.shape))
    batch, maxlen, num_classes = logits.shape
    if labels.shape[0] != batch:
        raise ValueError('Expected `labels` to have batch size %d, got %d.' % (batch, labels.shape[0]))
    maxlabel = labels.shape[1]
    logprobs = _log_softmax(logits, axis=-1)
    labellens = (maxlabel - np.sum(label_paddings, axis=1)).astype('int64')
    repeat = np.zeros((batch, maxlabel))
    if maxlabel > 1: repeat[:, :-1] = (labels[:, :-1] == labels[:, 1:]).astype('float64')
    phi_probs = logprobs[:, :, blank_id]                                    # (batch, time)
    one_hot = _one_hot(labels, num_classes)                                 # (batch, label, classes)
    emit_probs = np.einsum('btk,bnk->btn', logprobs, one_hot)               # (batch, time, label)
    phi = np.ones((batch, maxlabel + 1)) * log_epsilon
    phi[:, 0] = 0.0
    emit = np.ones((batch, maxlabel)) * log_epsilon

    def update_phi(p, added):
        return np.concatenate([p[:, :1], np.logaddexp(p[:, 1:], added)], axis=-1)

    all_phi = np.zeros((maxlen, batch, maxlabel + 1)); all_emit = np.zeros((maxlen, batch, maxlabel))
    for t in range(maxlen):
        prev_phi_orig = phi
        prev_phi = update_phi(phi, emit + log_epsilon * repeat)
        lp_emit = emit_probs[:, t, :]
        lp_phi = np.reshape(phi_probs[:, t], (batch, 1))
        pad = np.reshape(logit_paddings[:, t], (batch, 1))
        next_emit = np.logaddexp(prev_phi[:, :-1] + lp_emit, emit + lp_emit)
        next_phi = update_phi(prev_phi + lp_phi, emit + lp_phi + log_epsilon * (1.0 - repeat))
        emit = pad * emit + (1.0 - pad) * next_emit
        phi = pad * prev_phi_orig + (1.0 - pad) * next_phi
        all_phi[t] = phi; all_emit[t] = emit
    if maxlen:
        all_phi[-1] = update_phi(all_phi[-1], all_emit[-1])
    all_phi = np.minimum(all_phi, 0.0)
    all_emit = np.minimum(all_emit, 0.0)
    last = all_phi[-1]
    per_seq = -np.sum(last * _one_hot(labellens, maxlabel + 1), axis=1)
    return np.maximum(per_seq, 0.0), all_phi, all_emit


def ctc_loss(logits, logit_paddings, labels, label_paddings, *, blank_id=0, log_epsilon=-100000.0):
    return ctc_loss_with_forward_probs(logits, logit_paddings, labels, label_paddings, blank_id=blank_id, log_epsilon=log_epsilon)[0]


def sigmoid_focal_loss(logits, labels, *, alpha=None, gamma=2.0):
    logits = _arr(logits); _check_floating(logits)
    labels = _arr(labels).astype(logits.dtype)
    ce = sigmoid_binary_cross_entropy(logits, labels)
    y_prime = np.where(labels >= 0.5, labels, 1.0 - labels)
    x_prime = np.where(labels >= 0.5, -logits, logits)
    with np.errstate(divide='ignore', invalid='ignore'):
        log_one_minus_p_t = _log_sigmoid(x_prime) + np.log(y_prime) + _softplus(-x_prime + np.log1p(-y_prime) - np.log(y_prime))
    loss = ce * np.exp(gamma * log_one_minus_p_t)
    if alpha is None: return loss
    return (alpha * labels + (1.0 - alpha) * (1.0 - labels)) * loss


def multiclass_sparsemax_loss(scores, labels):
    from .projections import _projection_unit_simplex
    rows, lead = _rows(scores)
    lab = np.reshape(_arr(labels), (-1,)).tolist()
    out = []
    for i in range(rows.shape[0]):
        s = rows[i]; label = int(lab[i])
        proba = _projection_unit_simplex(s)
        s = s - s[label]
        s[label] = 0.0
        out.append(float(np.dot(proba, np.where(proba != 0, s, 0.0))) + 0.5 * (1.0 - float(np.dot(proba, proba))))
    return _back(out, lead)


def make_fenchel_young_loss(max_fun):
    """The Fenchel-Young loss built from a max function: ``max_fun(scores) - <targets, scores>`` along the last axis"""
    def fenchel_young_loss(scores, targets, *args, **kwargs):
        rows, lead = _rows(scores)
        trows, _ = _rows(np.broadcast_to(_arr(targets), _arr(scores).shape))
        out = [float(T.scalar(np.asarray(max_fun(rows[i], *args, **kwargs)))) - float(np.vdot(trows[i], rows[i])) for i in range(rows.shape[0])]
        return _back(out, lead)
    return fenchel_young_loss


def smooth_labels(labels, alpha, *, axis=-1, where=None):
    labels = _arr(labels); _check_floating(labels, 'labels')
    if where is None: num = labels.shape[axis]
    else: num = np.sum(_arr(where), axis=axis, keepdims=True)
    return (1.0 - alpha) * labels + alpha / num


# ---------------------------------------------------------------------------
# Segmentation
# ---------------------------------------------------------------------------

def _reduce_loss(loss, reduction, axis=None):
    if reduction == 'mean': return np.mean(loss, axis=axis)
    if reduction == 'sum': return np.sum(loss, axis=axis)
    if reduction == 'none': return loss
    raise ValueError('Unsupported reduction: %s' % (reduction,))


def dice_loss(predictions, targets, *, class_weights=None, smooth=1.0, alpha=0.5, beta=0.5, apply_softmax=True, reduction='mean',
              ignore_background=False, axis=None):
    predictions = _arr(predictions); targets = _arr(targets)
    _check_floating(predictions, 'predictions')
    if predictions.ndim == targets.ndim - 1: predictions = predictions[..., None]
    if targets.ndim == predictions.ndim - 1: targets = targets[..., None]
    if not apply_softmax:
        sums = np.sum(predictions, axis=-1)
        if not np.allclose(sums, 1.0, rtol=1e-05):
            raise ValueError('When apply_softmax=False, predictions must be valid probability distributions that sum to 1 along the class '
                             'axis. Found sum range: [%.6f, %.6f]' % (float(np.min(sums)), float(np.max(sums))))
    probs = predictions
    if apply_softmax:
        probs = _sigmoid(predictions) if predictions.shape[-1] == 1 else _softmax(predictions, axis=-1)
    axis = tuple(range(1, probs.ndim - 1)) if axis is None else axis
    intersection = np.sum(probs * targets, axis=axis)
    pred_sum = np.sum(probs, axis=axis)
    target_sum = np.sum(targets, axis=axis)
    coeff = (intersection + smooth) / (intersection + alpha * (pred_sum - intersection) + beta * (target_sum - intersection) + smooth)
    dice = 1.0 - coeff
    if class_weights is not None:
        class_weights = _arr(class_weights)
        if class_weights.ndim != 1: raise ValueError('`class_weights` must have rank 1, got shape %s' % (class_weights.shape,))
        dice = dice * class_weights
    if ignore_background and probs.shape[-1] > 1: dice = dice[..., 1:]
    return _reduce_loss(dice, reduction, axis=-1)


def multiclass_generalized_dice_loss(predictions, targets, *, smooth=1.0, apply_softmax=True, ignore_background=False):
    targets = _arr(targets)
    freq = np.sum(targets, axis=tuple(range(targets.ndim - 1)))
    weights = 1.0 / (freq ** 2 + 1e-07)
    weights = weights / np.sum(weights) * len(weights)
    return np.mean(dice_loss(predictions, targets, class_weights=weights, smooth=smooth, apply_softmax=apply_softmax, reduction='none',
                             ignore_background=ignore_background))


def binary_dice_loss(predictions, targets, *, smooth=1.0, apply_sigmoid=True):
    predictions = _arr(predictions); targets = _arr(targets)
    if predictions.ndim == targets.ndim and predictions.shape[-1] != 1:
        predictions = predictions[..., None]; targets = targets[..., None]
    return dice_loss(predictions, targets, smooth=smooth, apply_softmax=apply_sigmoid, reduction='mean')


# ---------------------------------------------------------------------------
# Self-supervised and ranking
# ---------------------------------------------------------------------------

def ntxent(embeddings, labels, temperature=0.07):
    """Normalized temperature-scaled cross entropy (the SimCLR loss)"""
    embeddings = _arr(embeddings); labels = _arr(labels)
    if labels.shape[0] != embeddings.shape[0]:
        raise ValueError('Labels and embeddings must have the same leading dimension, found %d for labels and %d for embeddings.'
                         % (labels.shape[0], embeddings.shape[0]))
    out_dtype = _float_dtype(embeddings)
    acc = 'float64' if out_dtype == np.dtype('float64') else 'float32'
    n = labels.shape[0]
    emb = embeddings.astype(acc)
    eps = np.finfo(acc).eps
    norm2 = np.sum(np.square(emb), axis=-1, keepdims=True)
    u = emb / np.sqrt(np.maximum(norm2, eps))
    xcs = np.matmul(u, np.swapaxes(u, -1, -2)) / temperature
    equal = np.expand_dims(labels, 1) == np.expand_dims(labels, 0)
    diffs = ~equal
    matches = equal & ~np.eye(n, dtype='bool')
    xcs_diffs = np.where(diffs, xcs, -_INF)
    m = np.max(xcs_diffs, axis=-1, keepdims=True)
    has_diffs = m > -_INF
    m_safe = np.where(has_diffs, m, 0.0)
    sum_diffs = np.sum(np.exp(xcs_diffs - m_safe), axis=-1, keepdims=True)
    log_sum_diffs = np.log(np.where(has_diffs, sum_diffs, 1.0))
    active = matches & has_diffs
    logits = np.where(active, m_safe - xcs + log_sum_diffs, 0.0)
    pair_loss = np.where(active, _softplus(logits), 0.0)
    count = float(np.sum(matches))
    total = float(np.sum(pair_loss))
    return total / count if count else float('nan')


def triplet_margin_loss(anchors, positives, negatives, axis=-1, norm_degree=2, margin=1.0, eps=1e-06):
    a = _arr(anchors); p = _arr(positives); n = _arr(negatives)
    pos = np.power(np.sum(np.power(a - p, norm_degree), axis=axis) + eps, 1 / norm_degree)
    neg = np.power(np.sum(np.power(a - n, norm_degree), axis=axis) + eps, 1 / norm_degree)
    return np.maximum(pos - neg + margin, 0)


def ranking_softmax_loss(logits, labels, *, where=None, weights=None, reduce_fn=np.mean):
    logits = _arr(logits); _check_floating(logits)
    labels = _arr(labels).astype(logits.dtype)
    if where is not None:
        where = _arr(where)
        labels = np.where(where, labels, np.zeros_like(labels))
        logits = np.where(where, logits, -np.ones_like(logits) * _INF)
    if weights is not None: labels = labels * _arr(weights)
    lsm = _log_softmax(logits, axis=-1)
    prod = np.where(labels != 0, labels * np.where(labels != 0, lsm, 0.0), 0.0) if where is not None else labels * lsm
    loss = -_sum(prod, axis=-1, where=where)
    if where is not None: where = np.any(where, axis=-1)
    if reduce_fn is None:
        return np.where(where, loss, 0.0) if where is not None else loss
    if where is None: return reduce_fn(loss)
    picked = loss[where] if getattr(loss, 'ndim', 0) else loss
    if reduce_fn is np.mean:
        if np.size(picked) == 0:
            return float('nan') if bool(np.any(np.isnan(loss))) else 0.0
        return np.mean(picked)
    return reduce_fn(picked)
