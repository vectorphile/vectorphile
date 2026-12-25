"""Loss modules. The computations are in `nn.functional`."""
from __future__ import annotations
from vectorphile.core.tensor import Tensor
from vectorphile.nn import functional as F
from vectorphile.nn.module import Module


class _Loss(Module):
    """Calls the functional loss with the settings given to the constructor."""
    def __init__(self, **settings):
        super().__init__(); self._names = tuple(settings)
        for k, v in settings.items(): setattr(self, k, v)

    def forward(self, *args) -> Tensor: return self._f(*args, **{k: getattr(self, k) for k in self._names})
    def __repr__(self): return f"{type(self).__name__}({', '.join(f'{k}={getattr(self, k)!r}' for k in self._names if not isinstance(getattr(self, k), Tensor))})"


class MSELoss(_Loss):
    _f = staticmethod(F.mse_loss)
    def __init__(self, reduction='mean'): super().__init__(reduction=reduction)


class L1Loss(_Loss):
    _f = staticmethod(F.l1_loss)
    def __init__(self, reduction='mean'): super().__init__(reduction=reduction)


class MAELoss(L1Loss): pass


class SmoothL1Loss(_Loss):
    _f = staticmethod(F.smooth_l1_loss)
    def __init__(self, reduction='mean', beta=1.0): super().__init__(reduction=reduction, beta=beta)


class HuberLoss(_Loss):
    _f = staticmethod(F.huber_loss)
    def __init__(self, reduction='mean', delta=1.0): super().__init__(reduction=reduction, delta=delta)


class CrossEntropyLoss(_Loss):
    _f = staticmethod(F.cross_entropy)
    def __init__(self, reduction='mean', ignore_index=-100, label_smoothing=0.0, weight=None):
        super().__init__(reduction=reduction, ignore_index=ignore_index, label_smoothing=label_smoothing, weight=weight)


class NLLLoss(_Loss):
    _f = staticmethod(F.nll_loss)
    def __init__(self, reduction='mean', ignore_index=-100, weight=None): super().__init__(reduction=reduction, ignore_index=ignore_index, weight=weight)


class BCELoss(_Loss):
    _f = staticmethod(F.binary_cross_entropy)
    def __init__(self, weight=None, reduction='mean'): super().__init__(weight=weight, reduction=reduction)


class BCEWithLogitsLoss(_Loss):
    _f = staticmethod(F.binary_cross_entropy_with_logits)
    def __init__(self, reduction='mean', weight=None, pos_weight=None): super().__init__(reduction=reduction, weight=weight, pos_weight=pos_weight)


class KLDivLoss(_Loss):
    _f = staticmethod(F.kl_div)
    def __init__(self, reduction='mean', log_target=False): super().__init__(reduction=reduction, log_target=log_target)


class CosineSimilarityLoss(Module):
    """1 - cosine similarity, averaged"""
    def __init__(self, dim=1, eps=1e-8): super().__init__(); self.dim, self.eps = dim, eps
    def forward(self, x1: Tensor, x2: Tensor) -> Tensor: return (1.0 - F.cosine_similarity(x1, x2, self.dim, self.eps)).mean()


class CosineEmbeddingLoss(_Loss):
    _f = staticmethod(F.cosine_embedding_loss)
    def __init__(self, margin=0.0, reduction='mean'): super().__init__(margin=margin, reduction=reduction)


class TripletMarginLoss(_Loss):
    _f = staticmethod(F.triplet_margin_loss)
    def __init__(self, margin=1.0, p=2, eps=1e-6, reduction='mean', swap=False): super().__init__(margin=margin, p=p, eps=eps, reduction=reduction, swap=swap)


class MarginRankingLoss(_Loss):
    _f = staticmethod(F.margin_ranking_loss)
    def __init__(self, margin=0.0, reduction='mean'): super().__init__(margin=margin, reduction=reduction)


class HingeEmbeddingLoss(_Loss):
    _f = staticmethod(F.hinge_embedding_loss)
    def __init__(self, margin=1.0, reduction='mean'): super().__init__(margin=margin, reduction=reduction)


class SoftMarginLoss(_Loss):
    _f = staticmethod(F.soft_margin_loss)
    def __init__(self, reduction='mean'): super().__init__(reduction=reduction)


class MultiMarginLoss(_Loss):
    _f = staticmethod(F.multi_margin_loss)
    def __init__(self, p=1, margin=1.0, weight=None, reduction='mean'): super().__init__(p=p, margin=margin, weight=weight, reduction=reduction)


class MultiLabelMarginLoss(_Loss):
    _f = staticmethod(F.multi_label_margin_loss)
    def __init__(self, reduction='mean'): super().__init__(reduction=reduction)


class MultiLabelSoftMarginLoss(_Loss):
    _f = staticmethod(F.multilabel_soft_margin_loss)
    def __init__(self, weight=None, reduction='mean'): super().__init__(weight=weight, reduction=reduction)


class PoissonNLLLoss(_Loss):
    _f = staticmethod(F.poisson_nll_loss)
    def __init__(self, log_input=True, full=False, eps=1e-8, reduction='mean'): super().__init__(log_input=log_input, full=full, eps=eps, reduction=reduction)


class GaussianNLLLoss(_Loss):
    _f = staticmethod(F.gaussian_nll_loss)
    def __init__(self, full=False, eps=1e-6, reduction='mean'): super().__init__(full=full, eps=eps, reduction=reduction)


class FocalLoss(_Loss):
    """(1 - p_t) ** gamma * cross entropy (Lin et al. 2017), for classes of very different sizes."""
    _f = staticmethod(F.focal_loss)
    def __init__(self, gamma=2.0, alpha=None, reduction='mean'): super().__init__(gamma=gamma, alpha=alpha, reduction=reduction)


class CTCLoss(_Loss):
    """Connectionist temporal classification (Graves et al. 2006); label 0 is the blank by default."""
    _f = staticmethod(F.ctc_loss)
    def __init__(self, blank=0, reduction='mean', zero_infinity=False): super().__init__(blank=blank, reduction=reduction, zero_infinity=zero_infinity)
