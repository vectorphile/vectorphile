"""Optimizers, learning rate schedules and limits for gradients."""
from vectorphile.optim.optimizer import Optimizer
from vectorphile.optim.sgd import ASGD, LARS, SGD, Rprop
from vectorphile.optim.adam import AdaBelief, AdaDelta, Adagrad, Adam, Adamax, AdamMini, AdamW, Adan, CautiousAdam, LAMB, NAdam, NovoGrad, RAdam, RMSprop, Yogi
from vectorphile.optim.lion import CautiousLion, Lion
from vectorphile.optim.adafactor import CAME, AdaFactor
from vectorphile.optim.muon import Muon
from vectorphile.optim.soap import SOAP
from vectorphile.optim.sophia import Sophia
from vectorphile.optim.prodigy import Prodigy
from vectorphile.optim.schedule_free import ScheduleFreeAdamW
from vectorphile.optim.lbfgs import LBFGS
from vectorphile.optim.wrappers import GrokFast, Lookahead, SAM
from vectorphile.optim.ema import EMA
from vectorphile.optim.optax_bridge import Optax
from vectorphile.optim.utils import clip_grad_norm_, clip_grad_value_, get_total_norm
from vectorphile.optim import lr_scheduler
from vectorphile.optim.lr_scheduler import (
    ChainedScheduler, ConstantLR, CosineAnnealingLR, CosineAnnealingWarmRestarts, CyclicLR, ExponentialLR, LambdaLR, LinearLR, LinearWarmup, LRScheduler, MultiplicativeLR, MultiStepLR,
    OneCycleLR, PolynomialLR, ReduceLROnPlateau, SequentialLR, StepLR, WarmupCosineDecay, WarmupScheduler, get_scheduler)

Adadelta, Adafactor = AdaDelta, AdaFactor

__all__ = [
    'Optimizer', 'SGD', 'ASGD', 'Rprop', 'LARS', 'Adam', 'AdamW', 'Adamax', 'NAdam', 'RAdam', 'AdaBelief', 'Yogi', 'LAMB', 'NovoGrad', 'Adan', 'AdamMini', 'CautiousAdam', 'Adadelta', 'AdaDelta',
    'Adagrad', 'RMSprop', 'Lion', 'CautiousLion', 'Adafactor', 'AdaFactor', 'CAME', 'Muon', 'SOAP', 'Sophia', 'Prodigy', 'ScheduleFreeAdamW', 'LBFGS', 'GrokFast', 'Lookahead', 'SAM', 'EMA', 'Optax',
    'clip_grad_norm_', 'clip_grad_value_', 'get_total_norm', 'lr_scheduler',
    'LRScheduler', 'LambdaLR', 'MultiplicativeLR', 'StepLR', 'MultiStepLR', 'ConstantLR', 'LinearLR', 'ExponentialLR', 'PolynomialLR', 'CosineAnnealingLR', 'CosineAnnealingWarmRestarts',
    'OneCycleLR', 'CyclicLR', 'SequentialLR', 'ChainedScheduler', 'ReduceLROnPlateau', 'WarmupScheduler', 'WarmupCosineDecay', 'LinearWarmup', 'get_scheduler',
]
