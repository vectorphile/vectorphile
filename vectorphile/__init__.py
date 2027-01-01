"""
vectorphile — Unified ML/DL Python Library
==========================================

The one library that replaces PyTorch + scikit-learn + NumPy + Pandas + SciPy.

Quick start:
    import vectorphile as vp

    # Tensors (PyTorch-like)
    x = vp.tensor([1, 2, 3], dtype='float32')
    y = vp.randn(3, 4)
    z = x @ y

    # Neural networks
    model = vp.nn.Sequential(
        vp.nn.Linear(4, 128),
        vp.nn.ReLU(),
        vp.nn.Linear(128, 10),
    )

    # ML algorithms
    clf = vp.ml.RandomForestClassifier(n_estimators=100)
    clf.fit(X_train, y_train)

    # DataFrames
    df = vp.data.read_csv('data.csv')
    df.groupby('category').mean()
"""

__version__ = '0.5.0'
__author__ = 'vectorphile'
__license__ = 'Apache-2.0'

# ── Tensors and operations ───────────────────────────────────────────────────
import sys as _sys

import vectorphile.core.tensor
from vectorphile.core.engine import enable_grad, inference_mode, is_grad_enabled, no_grad, set_grad_enabled

# Every public name of vectorphile.core.tensor: the classes, the functions that make tensors and all operations. From here on sum, max,
# min, abs, round, pow, all, any and complex are those of tensors; Python's own are in `_b`.
globals().update({_k: _v for _k, _v in vars(_sys.modules['vectorphile.core.tensor']).items() if _k[0] != '_' and _k not in ('annotations', 'math', 'weakref')})
import builtins as _b

from vectorphile.core.extra import (clamp_fast, elu_fast, embedding_lookup, fmadd, fmasub, hardsigmoid_fast, hardswish_fast, l2_distance, layer_norm_fast,
                                    normalize_l2, rms_norm_fast, rope_apply, scaled_add, scan_max, softmax_temp, swish_fast)

clip = clamp

# ── Autograd, networks, optimizers, data loading ─────────────────────────────
from vectorphile import autograd
from vectorphile.autograd import gradcheck
from vectorphile import nn
from vectorphile.nn import functional as F
functional = F
from vectorphile import optim
from vectorphile import utils
from vectorphile.utils.data import Dataset, TensorDataset, DataLoader


# ── Files and random numbers ─────────────────────────────────────────────────
def save(obj, f, pickle_module=None, pickle_protocol=2, _use_new_zipfile_serialization=True) -> None:
    """Writes tensors, state dicts and containers of them in the PyTorch checkpoint format (torch.load reads it); any other
    object goes to vectorphile's own pickle checkpoint."""
    from vectorphile import serialization as _s
    try: _s.save(obj, f)
    except TypeError:
        from vectorphile.checkpoint import save as _save
        _save(obj, f)


def load(f, map_location=None, pickle_module=None, *, weights_only=None, mmap=None, **kwargs):
    """What save() or torch.save wrote, with vectorphile tensors. A PyTorch checkpoint is read without running code from it
    unless weights_only=False."""
    from vectorphile import serialization as _s
    return _s.load(f, map_location, weights_only=weights_only, mmap=mmap)


def manual_seed(seed: int) -> int:
    """Restarts the generator that all random numbers of the library come from. Returns the seed."""
    from vectorphile._core import rng as _rng
    return _rng.seed(seed)


def seed(s: int = None) -> int:
    """manual_seed(s); without a number the generator starts from the clock. Returns the seed."""
    from vectorphile._core import rng as _rng
    return _rng.seed(s)


class Generator:
    """A random-number source of its own (torch.Generator): manual_seed(s) restarts it, and functions that take
    generator= draw from it instead of the library-wide generator."""
    def __init__(self, device='cpu'):
        import random as _r
        self.device, self._seed, self._r = str(device), 67280421310721, _r.Random(67280421310721)

    def manual_seed(self, seed):
        self._seed = int(seed); self._r.seed(self._seed); return self

    def seed(self):
        import time as _t
        return self.manual_seed(int(_t.time_ns()) & 0xFFFFFFFFFFFF)._seed

    def initial_seed(self): return self._seed
    def get_state(self): return self._r.getstate()
    def set_state(self, state): self._r.setstate(state); return self

    def randbits(self, k=63): return self._r.getrandbits(k)


_DETERMINISTIC = {'on': False, 'warn_only': False}


def use_deterministic_algorithms(mode: _b.bool, *, warn_only: _b.bool = False) -> None:
    """Records the request (torch.use_deterministic_algorithms). vectorphile's CPU kernels are deterministic for a fixed seed."""
    _DETERMINISTIC.update(on=_b.bool(mode), warn_only=_b.bool(warn_only))


def are_deterministic_algorithms_enabled() -> _b.bool:
    return _DETERMINISTIC['on']


# memory formats (accepted by Tensor.contiguous / Module.to for compatibility; storage is always row-major)
contiguous_format, channels_last, channels_last_3d, preserve_format = 'contiguous_format', 'channels_last', 'channels_last_3d', 'preserve_format'


def get_rng_state():
    """The state of the random generator, for set_rng_state"""
    from vectorphile._core import rng as _rng
    return _rng.get_state()


def set_rng_state(state) -> None:
    """Continues the random numbers from where get_rng_state() was called"""
    from vectorphile._core import rng as _rng
    _rng.set_state(state)


# ── Lazy submodule registry — imported on first attribute access ──────────────
# This keeps `import vectorphile` fast (< 1 s) while keeping full API coverage.
_LAZY_MODULES = {
    # core submodules (lazy — keep import time fast)
    'linalg': 'vectorphile.linalg',
    'stats': 'vectorphile.stats',
    'random': 'vectorphile.random',
    'fft': 'vectorphile.fft',
    'signal': 'vectorphile.signal',
    'sparse': 'vectorphile.sparse',
    'optimize': 'vectorphile.optimize',
    'amp': 'vectorphile.amp',
    # data / ml
    'data': 'vectorphile.data',
    'statsmodels': 'vectorphile.statsmodels',
    'ml': 'vectorphile.ml',
    # v0.2.0
    'integrate': 'vectorphile.integrate',
    'interpolate': 'vectorphile.interpolate',
    'spatial': 'vectorphile.spatial',
    'ndimage': 'vectorphile.ndimage',
    'transforms': 'vectorphile.transforms',
    'polynomial': 'vectorphile.polynomial',
    'io': 'vectorphile.io',
    'ma': 'vectorphile.ma',
    'viz': 'vectorphile.viz',
    'hub': 'vectorphile.hub',
    'quantization': 'vectorphile.quantization',
    # v0.3.0
    'backend': 'vectorphile.backend',
    'tokenizers': 'vectorphile.tokenizers',
    'distributed': 'vectorphile.distributed',
    'export': 'vectorphile.export',
    'rl': 'vectorphile.rl',
    'pretrained': 'vectorphile.pretrained',
    # v0.4.0
    'metrics': 'vectorphile.metrics',
    'callbacks': 'vectorphile.callbacks',
    'trainer': 'vectorphile.trainer',
    'text': 'vectorphile.text',
    'vision': 'vectorphile.vision',
    'datasets': 'vectorphile.data.datasets',
    'jax': 'vectorphile.jax',
    'optax': 'vectorphile.optax', 'onnxruntime': 'vectorphile.onnxruntime',
    # v0.5.0
    'diffusion': 'vectorphile.diffusion',
    'generation': 'vectorphile.generation',
    'timeseries': 'vectorphile.timeseries',
    'interpret': 'vectorphile.interpret',
    'nlp': 'vectorphile.nlp',
    'audio': 'vectorphile.audio',
    'graph': 'vectorphile.graph',
    'symbolic': 'vectorphile.symbolic',
    'automl': 'vectorphile.automl',
    'checkpoint': 'vectorphile.checkpoint',
    'fx': 'vectorphile.fx',
    'profiler': 'vectorphile.profiler',
    'federated': 'vectorphile.federated',
    'vp_logging': 'vectorphile.logging',
    'keras': 'vectorphile.keras',
    'causal': 'vectorphile.causal',
    'image': 'vectorphile.image',
    'bench': 'vectorphile.bench',
    'cv': 'vectorphile.cv',
    'gpu': 'vectorphile.gpu',
    'metal': 'vectorphile.metal',
    'peft': 'vectorphile.peft',
    'privacy': 'vectorphile.privacy',
    'special': 'vectorphile.special',
    'serve': 'vectorphile.serve',
    'uncertainty': 'vectorphile.uncertainty',
    'meta': 'vectorphile.meta',
    'onnx': 'vectorphile.onnx',
    'agents': 'vectorphile.agents',
    'retrieval': 'vectorphile.retrieval',
    'pipeline': 'vectorphile.pipeline',
    'preprocessing': 'vectorphile.preprocessing',
    'model_selection': 'vectorphile.model_selection',
    'cluster': 'vectorphile.cluster',
    'mixture': 'vectorphile.mixture',
    'neural_network': 'vectorphile.neural_network',
    'impute': 'vectorphile.impute',
    'compose': 'vectorphile.compose',
    'inspection': 'vectorphile.inspection',
    'tree': 'vectorphile.tree',
    'base': 'vectorphile.base',
    'decomposition': 'vectorphile.decomposition',
    'feature_extraction': 'vectorphile.feature_extraction',
    'manifold': 'vectorphile.manifold',
    'svm': 'vectorphile.svm',
    'neighbors': 'vectorphile.neighbors',
    'naive_bayes': 'vectorphile.naive_bayes',
    'linear_model': 'vectorphile.linear_model',
    'ensemble': 'vectorphile.ensemble',
    'gaussian_process': 'vectorphile.gaussian_process',
    'distributions': 'vectorphile.distributions',
}

# Lazy submodule attribute names that forward to a sub-attribute
_LAZY_FROM = {
    'stft': ('vectorphile.signal._torch', 'stft'), 'istft': ('vectorphile.signal._torch', 'istft'), 'hann_window': ('vectorphile.signal._torch', 'hann_window'), 'hamming_window': ('vectorphile.signal._torch', 'hamming_window'),
    'blackman_window': ('vectorphile.signal._torch', 'blackman_window'), 'bartlett_window': ('vectorphile.signal._torch', 'bartlett_window'), 'kaiser_window': ('vectorphile.signal._torch', 'kaiser_window'),
    # module_name → (lazy_module_key, attr_name)
    'ModelCheckpoint': ('checkpoint', 'ModelCheckpoint'),
    'EarlyStopping': ('checkpoint', 'EarlyStopping'),
    'TensorRTExporter': ('export', 'TensorRTExporter'),
    'TorchDynamo': ('export', 'TorchDynamo'),
    'jit': ('vectorphile.jit', 'jit'),
    'script': ('vectorphile.jit', 'script'),
    'trace': ('vectorphile.jit', 'trace'),
    'ScriptModule': ('vectorphile.jit', 'ScriptModule'),
    'profile': ('profiler', 'profile'),
    'OpTimer': ('profiler', 'OpTimer'),
    'MemoryTracker': ('profiler', 'MemoryTracker'),
    'SummaryWriter': ('vp_logging', 'SummaryWriter'),
    'MetricLogger': ('vp_logging', 'MetricLogger'),
    'benchmark': ('bench', 'benchmark'),
    'benchmark_model': ('bench', 'benchmark_model'),
    'Pipeline': ('pipeline', 'Pipeline'),
    'make_pipeline': ('pipeline', 'make_pipeline'),
    'GridSearchCV': ('pipeline', 'GridSearchCV'),
    'RandomizedSearchCV': ('pipeline', 'RandomizedSearchCV'),
    'cross_val_score': ('pipeline', 'cross_val_score'),
    'KFold': ('model_selection', 'KFold'),
    'StratifiedKFold': ('model_selection', 'StratifiedKFold'),
    'LeaveOneOut': ('model_selection', 'LeaveOneOut'),
    'ShuffleSplit': ('model_selection', 'ShuffleSplit'),
    'TimeSeriesSplit': ('model_selection', 'TimeSeriesSplit'),
    'DBSCAN': ('cluster', 'DBSCAN'),
    'GaussianMixture': ('cluster', 'GaussianMixture'),
    'AgglomerativeCluster': ('cluster', 'AgglomerativeCluster'),
    'MeanShift': ('cluster', 'MeanShift'),
    'SpectralClustering': ('cluster', 'SpectralClustering'),
    'TruncatedSVD': ('decomposition', 'TruncatedSVD'),
    'NMF': ('decomposition', 'NMF'),
    'FastICA': ('decomposition', 'FastICA'),
    'FactorAnalysis': ('decomposition', 'FactorAnalysis'),
    'TSNE': ('manifold', 'TSNE'),
    'MDS': ('manifold', 'MDS'),
    'Isomap': ('manifold', 'Isomap'),
    'LocallyLinearEmbedding': ('manifold', 'LocallyLinearEmbedding'),
    'SpectralEmbedding': ('manifold', 'SpectralEmbedding'),
    'SVC': ('svm', 'SVC'),
    'SVR': ('svm', 'SVR'),
    'LinearSVC': ('svm', 'LinearSVC'),
    'LinearSVR': ('svm', 'LinearSVR'),
    'OneClassSVM': ('svm', 'OneClassSVM'),
    'KNeighborsClassifier': ('neighbors', 'KNeighborsClassifier'),
    'KNeighborsRegressor': ('neighbors', 'KNeighborsRegressor'),
    'NearestNeighbors': ('neighbors', 'NearestNeighbors'),
    'RadiusNeighborsClassifier': ('neighbors', 'RadiusNeighborsClassifier'),
    'RadiusNeighborsRegressor': ('neighbors', 'RadiusNeighborsRegressor'),
    'NearestCentroid': ('neighbors', 'NearestCentroid'),
    'GaussianNB': ('naive_bayes', 'GaussianNB'),
    'MultinomialNB': ('naive_bayes', 'MultinomialNB'),
    'BernoulliNB': ('naive_bayes', 'BernoulliNB'),
    'ComplementNB': ('naive_bayes', 'ComplementNB'),
    'CategoricalNB': ('naive_bayes', 'CategoricalNB'),
    'BayesianRidge': ('linear_model', 'BayesianRidge'),
    'HuberRegressor': ('linear_model', 'HuberRegressor'),
    'Perceptron': ('linear_model', 'Perceptron'),
    'SGDClassifier': ('linear_model', 'SGDClassifier'),
    'SGDRegressor': ('linear_model', 'SGDRegressor'),
    'PassiveAggressiveClassifier': ('linear_model', 'PassiveAggressiveClassifier'),
    'PassiveAggressiveRegressor': ('linear_model', 'PassiveAggressiveRegressor'),
    'RANSACRegressor': ('linear_model', 'RANSACRegressor'),
    'VotingClassifier': ('ensemble', 'VotingClassifier'),
    'VotingRegressor': ('ensemble', 'VotingRegressor'),
    'BaggingClassifier': ('ensemble', 'BaggingClassifier'),
    'BaggingRegressor': ('ensemble', 'BaggingRegressor'),
    'AdaBoostClassifier': ('ensemble', 'AdaBoostClassifier'),
    'AdaBoostRegressor': ('ensemble', 'AdaBoostRegressor'),
    'GradientBoostingClassifier': ('ensemble', 'GradientBoostingClassifier'),
    'GradientBoostingRegressor': ('ensemble', 'GradientBoostingRegressor'),
    'HistGradientBoostingClassifier': ('ensemble', 'HistGradientBoostingClassifier'),
    'HistGradientBoostingRegressor': ('ensemble', 'HistGradientBoostingRegressor'),
    'StackingClassifier': ('ensemble', 'StackingClassifier'),
    'StackingRegressor': ('ensemble', 'StackingRegressor'),
    'ExtraTreesClassifier': ('ensemble', 'ExtraTreesClassifier'),
    'ExtraTreesRegressor': ('ensemble', 'ExtraTreesRegressor'),
    'GaussianProcessRegressor': ('gaussian_process', 'GaussianProcessRegressor'),
    'GaussianProcessClassifier': ('gaussian_process', 'GaussianProcessClassifier'),
    'CountVectorizer': ('feature_extraction', 'CountVectorizer'),
    'TfidfVectorizer': ('feature_extraction', 'TfidfVectorizer'),
    'TfidfTransformer': ('feature_extraction', 'TfidfTransformer'),
    'HashingVectorizer': ('feature_extraction', 'HashingVectorizer'),
    'DictVectorizer': ('feature_extraction', 'DictVectorizer'),
    'LabelEncoder': ('preprocessing', 'LabelEncoder'),
    'OrdinalEncoder': ('preprocessing', 'OrdinalEncoder'),
    'OneHotEncoder': ('preprocessing', 'OneHotEncoder'),
    'LabelBinarizer': ('preprocessing', 'LabelBinarizer'),
    'SimpleImputer': ('preprocessing', 'SimpleImputer'),
    'PolynomialFeatures': ('preprocessing', 'PolynomialFeatures'),
    'Binarizer': ('preprocessing', 'Binarizer'),
    'FunctionTransformer': ('preprocessing', 'FunctionTransformer'),
    'KBinsDiscretizer': ('preprocessing', 'KBinsDiscretizer'),
    'RobustScaler': ('preprocessing', 'RobustScaler'),
    'Normalizer': ('preprocessing', 'Normalizer'),
    'PowerTransformer': ('preprocessing', 'PowerTransformer'),
    # data convenience
    'DataFrame': ('data', 'DataFrame'),
    'Series': ('data', 'Series'),
    'read_csv': ('data', 'read_csv'),
    'read_json': ('data', 'read_json'),
    # ml convenience
    'LinearRegression': ('ml', 'LinearRegression'),
    'Ridge': ('ml', 'Ridge'),
    'Lasso': ('ml', 'Lasso'),
    'ElasticNet': ('ml', 'ElasticNet'),
    'LogisticRegression': ('ml', 'LogisticRegression'),
    'DecisionTreeClassifier': ('ml', 'DecisionTreeClassifier'),
    'DecisionTreeRegressor': ('ml', 'DecisionTreeRegressor'),
    'RandomForestClassifier': ('ml', 'RandomForestClassifier'),
    'RandomForestRegressor': ('ml', 'RandomForestRegressor'),
    'KMeans': ('ml', 'KMeans'),
    'PCA': ('ml', 'PCA'),
    'StandardScaler': ('ml', 'StandardScaler'),
    'MinMaxScaler': ('ml', 'MinMaxScaler'),
    'train_test_split': ('ml', 'train_test_split'),
    'accuracy_score': ('ml', 'accuracy_score'),
    # inference
    'PagedKVCache': ('vectorphile.nn.kv_cache', 'PagedKVCache'),
    'KVCacheQuantized': ('vectorphile.nn.kv_cache', 'KVCacheQuantized'),
    'ContinuousBatcher': ('vectorphile.nn.kv_cache', 'ContinuousBatcher'),
    'SpeculativeDecoder': ('vectorphile.nn.architectures.transformer', 'SpeculativeDecoder'),
}


def __getattr__(name):
    import importlib as _importlib
    if name == 'bool': return 'bool'                           # no variable of this module: it would hide Python's bool in this file
    if name in _LAZY_MODULES: r = _importlib.import_module(_LAZY_MODULES[name])
    elif name in _LAZY_FROM:
        where, attr = _LAZY_FROM[name]
        r = getattr(_importlib.import_module(where) if where.startswith('vectorphile.') else globals().get(where) or __getattr__(where), attr)
    else: raise AttributeError(f"module 'vectorphile' has no attribute {name!r}")
    globals()[name] = r
    return r


def __dir__(): return sorted({*globals(), *_LAZY_MODULES, *_LAZY_FROM})


# ── Devices ──────────────────────────────────────────────────────────────────
from vectorphile import cuda


class device(str):
    """A device name that is also a string ('cpu', 'cuda', 'cuda:1'), with .type and .index as torch.device has.
    device('cuda', 1) == 'cuda:1'; device(existing_device) returns the same name."""
    def __new__(cls, type_or_name='cpu', index=None):
        name = str(type_or_name)
        if index is not None and ':' not in name:
            name = f'{name}:{int(index)}'
        return super().__new__(cls, name)

    @property
    def type(self): return self.split(':', 1)[0]

    @property
    def index(self):
        part = self.split(':', 1)
        return int(part[1]) if len(part) > 1 and part[1] else None

    def __repr__(self): return f"device(type='{self.type}'" + (f", index={self.index})" if self.index is not None else ')')


def is_available() -> _b.bool:
    """True when tensors can be moved to a GPU"""
    return cuda.is_available()


is_cuda_available = is_available


def is_metal_available() -> _b.bool:
    """True on Apple Silicon with the Metal backend"""
    return __getattr__('backend').is_metal_available()


def is_arm_neon() -> _b.bool:
    """True on an ARM processor with NEON"""
    return __getattr__('backend').is_arm_neon()


def is_mojo_available() -> _b.bool:
    """True when the Mojo toolchain is installed"""
    return mojo.is_available()


class mojo:
    """The optional Mojo kernels"""
    @staticmethod
    def is_available() -> _b.bool:
        try:
            from vectorphile._core.mojo_backend import is_available as f
            return f()
        except Exception: return False


class backends:
    """Settings that programs written for PyTorch look at. They have no effect here."""
    class cudnn: enabled, benchmark, deterministic, allow_tf32 = True, False, False, True

    class cuda:
        class matmul: allow_tf32, allow_fp16_reduced_precision_reduction, allow_bf16_reduced_precision_reduction = False, True, True
        is_built = staticmethod(lambda: False)

    class mps:
        is_available = staticmethod(lambda: is_metal_available())
        is_built = staticmethod(lambda: False)


# ── Compilation and mixed precision ──────────────────────────────────────────
def compile(model, backend: str = 'vp', fullgraph=False, dynamic=False, example_inputs=None, fuse: _b.bool = True, **options):
    """The model with neighbouring operations fused (Linear and activation, for example), traced by vectorphile.fx.

    A model that cannot be traced is returned as it is, and so is every model for backend 'eager'."""
    if backend == 'eager': return model
    if backend != 'vp': raise ValueError(f"compile: unknown backend {backend!r}; there are 'vp' and 'eager'")
    from vectorphile.fx import compile as _compile
    try: return _compile(model, example_inputs=example_inputs, fuse=fuse)
    except Exception:
        if fullgraph: raise
        return model


def autocast(device_type='cpu', dtype=None, enabled=True, cache_enabled=None):
    """Runs matrix products and convolutions inside the block in half precision; see vectorphile.amp."""
    from vectorphile.amp import autocast as _autocast
    return _autocast(device_type=device_type, dtype=dtype, enabled=enabled)


def GradScaler(*args, **options):
    """Scales the loss so that small float16 gradients do not vanish; see vectorphile.amp.GradScaler"""
    from vectorphile.amp import GradScaler as _GradScaler
    return _GradScaler(*args, **options)


# ── Types ────────────────────────────────────────────────────────────────────
float64 = double = 'float64'
float32 = 'float32'
float16 = half = 'float16'
bfloat16 = 'bfloat16'
int64 = long = 'int64'
int32 = 'int32'
int16 = short = 'int16'
int8 = char = 'int8'
uint64, uint32, uint16, uint8 = 'uint64', 'uint32', 'uint16', 'uint8'
complex64 = cfloat = 'complex64'
complex128 = cdouble = 'complex128'
bool_ = 'bool'                 # also vp.bool

version = __version__

__all__ = [
    'Tensor', '__version__',
    'tensor', 'zeros', 'ones', 'eye', 'arange', 'linspace', 'full', 'empty',
    'rand', 'randn', 'randint', 'from_numpy',
    'zeros_like', 'ones_like', 'empty_like',
    'cat', 'stack', 'split', 'chunk', 'squeeze', 'unsqueeze', 'flatten',
    'transpose', 'permute', 'matmul', 'dot', 'where', 'sum', 'mean', 'max', 'min',
    'exp', 'log', 'sqrt', 'abs', 'clamp', 'softmax', 'log_softmax', 'sigmoid', 'relu', 'tanh', 'einsum',
    'autograd', 'no_grad', 'enable_grad', 'set_grad_enabled', 'is_grad_enabled', 'manual_seed', 'save', 'load',
    'nn', 'optim', 'linalg', 'stats', 'random', 'fft', 'signal', 'sparse', 'optimize', 'amp',
    'data', 'ml', 'utils',
    'integrate', 'interpolate', 'spatial', 'ndimage', 'transforms',
    'polynomial', 'io', 'ma', 'viz', 'hub', 'quantization',
    'backend', 'tokenizers', 'distributed', 'export', 'rl', 'pretrained', 'fx',
    'metrics', 'callbacks', 'trainer', 'text', 'vision', 'datasets',
    'Dataset', 'TensorDataset', 'DataLoader',
    'DataFrame', 'Series', 'read_csv', 'read_json',
    'LinearRegression', 'Ridge', 'Lasso', 'ElasticNet', 'LogisticRegression',
    'DecisionTreeClassifier', 'DecisionTreeRegressor',
    'RandomForestClassifier', 'RandomForestRegressor',
    'KMeans', 'PCA', 'StandardScaler', 'MinMaxScaler',
    'train_test_split', 'accuracy_score',
    'cuda', 'device', 'is_available', 'GradScaler', 'autocast',
    'distributions',
    'unique', 'broadcast_tensors', 'atleast_1d', 'atleast_2d', 'atleast_3d',
    'SAM', 'Lookahead',
    'PagedKVCache', 'KVCacheQuantized', 'ContinuousBatcher',
    'float32', 'float64', 'float16', 'bfloat16', 'int32', 'int64', 'int8', 'uint8', 'bool_', 'half', 'double', 'long',
    'profiler', 'profile', 'OpTimer', 'MemoryTracker',
    'compile', 'inference_mode',
    'fx', 'jit', 'script', 'trace', 'ScriptModule',
]
