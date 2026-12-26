from vectorphile.nn.module import Module
from vectorphile.nn import functional as F
from vectorphile.nn.layers import (Linear, FusedLinear, Conv1d, Conv2d, ConvTranspose2d,
                                    BatchNorm1d, BatchNorm2d, LayerNorm, Dropout, Embedding, Flatten,
                                    InstanceNorm1d, InstanceNorm2d, GroupNorm,
                                    Conv3d, MaxPool3d as MaxPool3dLayer, AvgPool3d as AvgPool3dLayer,
                                    AdaptiveAvgPool3d,
                                    Upsample, PixelShuffle, PixelUnshuffle, ChannelShuffle,
                                    ZeroPad2d, ReflectionPad2d, ConstantPad2d,
                                    ConstantPad1d, ConstantPad3d,
                                    ReflectionPad1d, ReplicationPad1d, ReplicationPad2d,
                                    UpsamplingNearest2d, UpsamplingBilinear2d,
                                    ConvTranspose3d,
                                    AdaptiveMaxPool1d, AdaptiveMaxPool3d)
from vectorphile.nn.parameter import Parameter, Buffer, UninitializedParameter
from vectorphile.nn import parameter
from vectorphile.nn.activations import (
    ReLU, LeakyReLU, ELU, GELU, Sigmoid, Tanh, Softmax, LogSoftmax,
    SELU, SiLU, Mish, Hardswish, ReLU6, Identity,
)
from vectorphile.nn.losses import (
    MSELoss, MAELoss, L1Loss, SmoothL1Loss, CrossEntropyLoss, BCELoss, BCEWithLogitsLoss,
    NLLLoss, HuberLoss, KLDivLoss, CosineSimilarityLoss,
    TripletMarginLoss, MultiLabelMarginLoss, PoissonNLLLoss, FocalLoss, CTCLoss,
)
from vectorphile.nn.sequential import Sequential
from vectorphile.nn.pooling import (
    MaxPool1d, MaxPool2d, MaxPool3d,
    AvgPool1d, AvgPool2d, AvgPool3d,
    AdaptiveAvgPool1d, AdaptiveAvgPool2d, AdaptiveMaxPool2d,
    GlobalAvgPool2d,
)
from vectorphile.nn.recurrent import (
    RNNCell, LSTMCell, GRUCell,
    RNN, LSTM, GRU,
)
from vectorphile.nn.attention import (
    MultiHeadAttention, MultiheadAttention,
    flash_attn_single_head,
    TransformerEncoderLayer, TransformerEncoder,
    TransformerDecoderLayer, TransformerDecoder,
    Transformer, PositionalEncoding,
    BlockSparseAttention, RingAttention, FlashDecodeAttention,
)
from vectorphile.nn.flash_attention import (
    FlashAttention, RotaryEmbedding, KVCache, MultiheadFlashAttention,
)
from vectorphile.nn.kv_cache import (
    KVCache as SimpleKVCache,
    PagedKVCache,
    KVCacheQuantized,
    ContinuousBatcher,
)
from vectorphile.nn.container import (
    ModuleList, ModuleDict, ParameterList, ParameterDict,
)
from vectorphile.nn.layers import (
    BatchNorm3d, Dropout1d, Dropout2d, Dropout3d, AlphaDropout, EmbeddingBag, Unflatten, ZeroPad1d, ZeroPad3d, ReflectionPad3d,
    ReplicationPad3d, CircularPad1d, CircularPad2d, CircularPad3d,
)
from vectorphile.nn.losses import (
    CosineEmbeddingLoss, MarginRankingLoss, HingeEmbeddingLoss, SoftMarginLoss, MultiMarginLoss, MultiLabelSoftMarginLoss, GaussianNLLLoss,
)
from vectorphile.nn.norm import (
    GroupNorm, InstanceNorm1d, InstanceNorm2d, InstanceNorm3d,
    RMSNorm, LocalResponseNorm,
)
from vectorphile.nn import init
from vectorphile.nn import functional as F
from vectorphile.nn import architectures
from vectorphile.nn import lr_schedulers
from vectorphile.nn import hooks
from vectorphile.nn import einops
from vectorphile.nn.keras_model import (
    Model, History,
    EarlyStopping, ReduceLROnPlateau, ModelCheckpoint,
    LambdaCallback, CSVLogger, TensorBoard,
    Sequential as KerasSequential,
)
from vectorphile.nn.extra_layers import (
    PReLU, GLU, CELU, LogSigmoid, Tanhshrink, Softshrink, Hardshrink, Swish, Snake,
    Hardtanh, Softplus, Threshold,
    Softsign, Hardsigmoid, Softmin, Softmax2d,
    ConvTranspose1d, DepthwiseSepConv2d, DepthwiseSepConv1d,
    PixelShuffle, ChannelShuffle, Unfold, Fold,
    MultiQueryAttention, CrossAttention, LinearAttention,
    FilterResponseNorm, PowerNorm,
    StochasticDepth, DropBlock2d,
    RelativePositionEncoding, ALiBiPositionBias,
    Lambda, Residual, PreNorm, Scale,
    MixerMLP, GatedMLP, PatchEmbed, VisionTransformerBlock,
    GCNConv, GATConv, SAGEConv, EdgeConv,
    S4Block, Mamba,
    CausalConv1d, WaveNetBlock,
)
from vectorphile.nn.lr_schedulers import (
    LRScheduler, StepLR, MultiStepLR, ExponentialLR,
    CosineAnnealingLR, CosineAnnealingWarmRestarts,
    OneCycleLR, WarmupCosineDecay, LinearWarmup, PolynomialLR,
    ReduceLROnPlateauScheduler, get_scheduler,
)
from vectorphile.nn.einops import rearrange, reduce, repeat, pack, unpack, EinMix
from vectorphile.nn import pruning
from vectorphile.nn.moe import MixtureOfExperts, SparseMoE, SwitchFeedForward
# PEFT components available via nn namespace
try:
    from vectorphile.peft import LoRALinear, QLoRALinear, DoRALinear, IA3Linear, AdapterLayer
except ImportError:
    pass
from vectorphile.nn.pruning import (
    prune_unstructured, prune_structured, global_unstructured_prune,
    remove_pruning, apply_mask, sparsity,
    GradualMagnitudePruner, LotteryTicketPruner,
)
from vectorphile.nn.hooks import (
    RemovableHook, HooksMixin,
    register_forward_hook, register_backward_hook,
    FeatureExtractor, GradientRecorder,
)
from vectorphile.nn.utils import (
    clip_grad_norm_, clip_grad_value_,
    parameters_to_vector, vector_to_parameters,
    model_summary, weight_norm, spectral_norm,
    get_total_params, freeze_params, unfreeze_params,
    CheckpointedModule, checkpoint, checkpoint_sequential,
    model_parameter_breakdown, GradNorm,
    PackedSequence, pad_sequence, pack_padded_sequence, pad_packed_sequence,
)

# ── Missing nn classes ────────────────────────────────────────────────────────

















__all__ = [
    # Core
    'Module', 'Model', 'Sequential', 'KerasSequential', 'F', 'init',
    # Keras API
    'History', 'EarlyStopping', 'ReduceLROnPlateau', 'ModelCheckpoint',
    'LambdaCallback', 'CSVLogger', 'TensorBoard',
    # Extra layers
    'PReLU', 'GLU', 'CELU', 'LogSigmoid', 'Tanhshrink', 'Softshrink', 'Hardshrink', 'Swish', 'Snake',
    'Softsign', 'Hardsigmoid', 'Softmin', 'Softmax2d',
    'Hardtanh', 'Softplus', 'Threshold',
    'ConvTranspose1d', 'DepthwiseSepConv2d', 'DepthwiseSepConv1d',
    'PixelShuffle', 'ChannelShuffle', 'Unfold', 'Fold',
    'MultiQueryAttention', 'CrossAttention', 'LinearAttention',
    'FilterResponseNorm', 'PowerNorm',
    'StochasticDepth', 'DropBlock2d',
    'RelativePositionEncoding', 'ALiBiPositionBias',
    'Lambda', 'Residual', 'PreNorm', 'Scale',
    'MixerMLP', 'GatedMLP', 'PatchEmbed', 'VisionTransformerBlock',
    'GCNConv', 'GATConv', 'SAGEConv', 'EdgeConv',
    'S4Block', 'Mamba',
    'CausalConv1d', 'WaveNetBlock',
    # Linear / Conv
    'Linear', 'FusedLinear', 'MultiHeadAttention', 'Conv2d', 'BatchNorm1d', 'BatchNorm2d', 'LayerNorm', 'Dropout', 'Embedding',
    # Activations
    'ReLU', 'LeakyReLU', 'ELU', 'GELU', 'Sigmoid', 'Tanh', 'Softmax', 'LogSoftmax',
    'SELU', 'SiLU', 'Mish', 'Hardswish',
    # Losses
    'MSELoss', 'MAELoss', 'L1Loss', 'SmoothL1Loss', 'CrossEntropyLoss', 'BCELoss', 'BCEWithLogitsLoss',
    'NLLLoss', 'HuberLoss', 'KLDivLoss', 'CosineSimilarityLoss',
    'TripletMarginLoss', 'MultiLabelMarginLoss', 'PoissonNLLLoss', 'FocalLoss', 'CTCLoss',
    # Pooling
    'MaxPool1d', 'MaxPool2d', 'MaxPool3d',
    'AvgPool1d', 'AvgPool2d', 'AvgPool3d',
    'AdaptiveAvgPool1d', 'AdaptiveAvgPool2d', 'AdaptiveMaxPool2d',
    'AdaptiveMaxPool1d', 'AdaptiveMaxPool3d',
    'AdaptiveAvgPool3d',
    'GlobalAvgPool2d',
    # Padding
    'ZeroPad2d', 'ConstantPad1d', 'ConstantPad2d', 'ConstantPad3d',
    'ReflectionPad1d', 'ReflectionPad2d',
    'ReplicationPad1d', 'ReplicationPad2d',
    # Conv/Upsample
    'ConvTranspose3d', 'UpsamplingNearest2d', 'UpsamplingBilinear2d',
    # Recurrent
    'RNNCell', 'LSTMCell', 'GRUCell', 'RNN', 'LSTM', 'GRU',
    # Attention / Transformer
    'MultiheadAttention',
    'BlockSparseAttention', 'RingAttention', 'FlashDecodeAttention',
    'TransformerEncoderLayer', 'TransformerEncoder',
    'TransformerDecoderLayer', 'TransformerDecoder',
    'Transformer', 'PositionalEncoding',
    # Container
    'ModuleList', 'ModuleDict', 'ParameterList', 'ParameterDict',
    # Norm
    'GroupNorm', 'InstanceNorm1d', 'InstanceNorm2d', 'InstanceNorm3d',
    'RMSNorm', 'LocalResponseNorm',
    # Utils
    'CheckpointedModule', 'checkpoint', 'checkpoint_sequential', 'model_parameter_breakdown',
    'clip_grad_norm_', 'clip_grad_value_',
    'parameters_to_vector', 'vector_to_parameters',
    'model_summary', 'weight_norm', 'spectral_norm',
    'get_total_params', 'freeze_params', 'unfreeze_params',
    'PackedSequence', 'pad_sequence', 'pack_padded_sequence', 'pad_packed_sequence',
    # KV Cache & Serving
    'SimpleKVCache', 'PagedKVCache', 'KVCacheQuantized', 'ContinuousBatcher',
    # Architecture zoo
    'architectures',
    # LR schedulers
    'lr_schedulers', 'hooks', 'einops',
    'LRScheduler', 'StepLR', 'MultiStepLR', 'ExponentialLR',
    'CosineAnnealingLR', 'CosineAnnealingWarmRestarts',
    'OneCycleLR', 'WarmupCosineDecay', 'LinearWarmup', 'PolynomialLR',
    'ReduceLROnPlateauScheduler', 'get_scheduler',
    # Einops
    'rearrange', 'reduce', 'repeat', 'pack', 'unpack', 'EinMix',
    # Hooks
    'RemovableHook', 'HooksMixin',
    'register_forward_hook', 'register_backward_hook',
    'FeatureExtractor', 'GradientRecorder',
]

from vectorphile.nn import modules  # noqa: E402,F401  (torch.nn.modules.* paths)
