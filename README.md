<div align="center">

# vectorphile

**The unified ML/DL/AI library for Python — built entirely from scratch.**

[![version](https://img.shields.io/badge/version-0.0.1-blue)](https://github.com/vectorphile/vectorphile/releases)
[![python](https://img.shields.io/badge/python-3.9%2B-blue)](https://www.python.org)
[![license](https://img.shields.io/badge/license-Apache--2.0-green)](LICENSE)
[![tests](https://img.shields.io/badge/tests-4%2C258%20passing-brightgreen)](#testing)

*One import. The entire ML stack — from raw tensor arithmetic to Transformers, from DataFrames to diffusion models — implemented from first principles, with its own native kernels.*

```python
import vectorphile as vp
```

</div>

---

## What is vectorphile?

vectorphile is a **single, coherent library** that replaces the entire modern ML ecosystem:

| Instead of... | Use... |
|---|---|
| `torch`, `torch.nn`, `torch.optim` | `vectorphile`, `vectorphile.nn`, `vectorphile.optim` |
| `numpy` | `vectorphile.numpy` (NumPy's names and rules) or `Tensor` operations |
| `scipy` | `vectorphile.scipy` (SciPy's names) |
| `pandas` | `vectorphile.pandas` (pandas' names) or `vectorphile.data` |
| `scikit-learn`, `xgboost`, `lightgbm` | `vectorphile.ml` |
| `transformers`, `peft`, `tokenizers`, `datasets` | `vectorphile.transformers`, `.peft`, `.tokenizers.hf`, `.hub` |
| `torchvision` | `vectorphile.vision`, `vectorphile.transforms` |
| `onnx`, `onnxruntime` | `vectorphile.onnx` (exporter and runner), `vectorphile.onnxruntime` (ONNX Runtime's Python interface) |
| `optax` | `vectorphile.optax` (Optax's interface on vectorphile arrays) |
| `statsmodels` | `vectorphile.statsmodels` (statsmodels' module paths) |
| `Pillow`, `opencv` | `vectorphile.PIL`, `vectorphile.cv` |
| `pyarrow` (Parquet), `safetensors` | `vectorphile.io`, `vectorphile.safetensors` |
| `torchaudio` | `vectorphile.audio` |
| `jax.grad`, `jax.vmap` | `vectorphile.autograd` |

**The arrays, autograd, networks, classical models and the NumPy, pandas and SciPy layers run on vectorphile's own `NDArray`/`Tensor` engine.** They load and compute with NumPy, SciPy, PyTorch, pandas and scikit-learn all blocked. Your NumPy arrays are still accepted wherever an array is expected.

---|---|
| `torch` + `torch.nn` | `vectorphile` + `vectorphile.nn` |
| `numpy` | `vectorphile` (Tensor ops) |
| `pandas` | `vectorphile.data` |
| `scikit-learn` | `vectorphile.ml` |
| `scipy` | `vectorphile.linalg`, `.stats`, `.signal`, `.optimize`, `.integrate` |
| `torchvision.transforms` | `vectorphile.transforms` |
| `torchaudio` | `vectorphile.audio` |
| `transformers` (tokenizers) | `vectorphile.tokenizers` |
| `jax.grad` / `jax.vmap` | `vectorphile.autograd` |

**Every internal operation runs on vectorphile's own `NDArray`/`Tensor` engine. No numpy, no torch, no jax under the hood.**

---

## Philosophy

Most ML workflows require assembling a fragmented ecosystem that was never designed to interoperate. Each package carries its own type system, memory model, and API conventions. The cognitive overhead is real, and the hidden incompatibilities are a persistent source of bugs.

vectorphile is built on a single premise: **the entire computational stack required for modern ML research should be expressible through one coherent API**, rooted in a single tensor primitive, backed by a single autodiff engine, and extended consistently across every subdomain.

This is not a wrapper. The modules are ground-up implementations, designed with a research environment in mind: readable internals, stable gradients, and an architecture that exposes rather than hides the mathematics.

---

## Installation

```bash
git clone https://github.com/vectorphile/vectorphile
cd vectorphile
pip install -e ".[dev]"
```

**With optional extras:**
```bash
pip install -e ".[viz]"    # matplotlib
pip install -e ".[io]"     # pyarrow, h5py, netCDF4
```

Version 0.0.1 is installed from source. The packages on PyPI numbered 0.1.0 to 0.5.0 are older uploads and do not contain this release.

**Requirements:** Python ≥ 3.9. The native kernels in the repository are built for Python 3.14 on 64-bit Windows; [Building the native kernels](#building-the-native-kernels) explains other setups.

---

## Quick Start

```python
import vectorphile as vp
import vectorphile.nn as nn
import vectorphile.optim as optim

# --- Tensors ---
x = vp.randn(32, 784)
y = vp.randint(0, 10, (32,))

# --- Model ---
model = nn.Sequential(
    nn.Linear(784, 256), nn.BatchNorm1d(256), nn.GELU(), nn.Dropout(0.3),
    nn.Linear(256, 128), nn.LayerNorm(128), nn.SiLU(),
    nn.Linear(128, 10),
)

# --- Training ---
criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
scheduler = optim.CosineAnnealingLR(optimizer, T_max=100)

logits = model(x)
loss   = criterion(logits, y)
loss.backward()
optimizer.step()
scheduler.step()
```

---

## Module Reference

### Core

| Module | Description |
|---|---|
| `vp` | `Tensor`, all ndarray ops, broadcasting, slicing, reshaping, type casting, 300+ functions |
| `vp.autograd` | Reverse-mode AD, `no_grad`, `grad`, `jacobian`, `hessian`, `vmap`, `jvp`, `vjp`, `gradcheck`, `checkpoint` |
| `vp.linalg` | `det`, `inv`, `svd`, `eig`, `eigh`, `qr`, `cholesky`, `solve`, `lstsq`, `norm`, `matrix_exp`, `pinv`, `lu_factor`, `slogdet` |
| `vp.random` | `rand`, `randn`, `randint`, `normal`, `uniform`, `binomial`, `multinomial`, `gamma`, `beta`, `dirichlet`, `cauchy`, `gumbel` |
| `vp.fft` | 16 functions: `fft`/`ifft`, `rfft`/`irfft`, `fft2`/`ifft2`, `fftn`/`ifftn`, `rfftn`/`irfftn`, `hfft`/`ihfft`, `fftshift`, `ifftshift`, `fftfreq`, `rfftfreq` |

### Neural Networks

| Module | Description |
|---|---|
| `vp.nn` | 250+ exports — every layer, activation, loss, normalisation, attention, recurrent, and container class |
| `vp.nn.F` | Full functional API: activations, conv, pool, norm, dropout, embedding, all losses, `pad`, `interpolate`, `grid_sample`, `scaled_dot_product_attention` |
| `vp.nn.init` | `xavier_uniform_`, `xavier_normal_`, `kaiming_uniform_`, `kaiming_normal_`, `orthogonal_`, `trunc_normal_`, `dirac_`, `lecun_normal_` |
| `vp.optim` | SGD, Adam, AdamW, Adamax, RMSprop, Adagrad, Adadelta, Adafactor, NAdam, RAdam, LAMB, LARS, LBFGS, Lion, Muon, SOAP, Prodigy, Sophia, Adan, SAM, Lookahead, ScheduleFreeAdamW, AdamMini and more, with 15+ learning-rate schedules |
| `vp.amp` | `autocast`, `GradScaler`, `BF16Tensor`, `BF16Linear` |

**Layer categories:**

```
Layers:    Linear, Conv1d/2d/3d, ConvTranspose1d/2d/3d, Embedding, EmbeddingBag
Recurrent: RNN, LSTM, GRU, RNNCell, LSTMCell, GRUCell
Attention: MultiheadAttention, TransformerEncoder/Decoder, Transformer, FlashDecodeAttention, RingAttention
Norms:     BatchNorm1d/2d/3d, LayerNorm, GroupNorm, InstanceNorm1d/2d, RMSNorm
Pooling:   MaxPool1d/2d/3d, AvgPool1d/2d/3d, AdaptiveAvgPool1d/2d/3d, AdaptiveMaxPool1d/2d/3d, GlobalAvgPool2d
Padding:   ZeroPad2d, ReflectionPad1d/2d, ReplicationPad1d/2d, ConstantPad1d/2d/3d
Dropout:   Dropout, Dropout2d, AlphaDropout
Upsampling:Upsample, UpsamplingNearest2d, UpsamplingBilinear2d, PixelShuffle, PixelUnshuffle
Activations (Module): ReLU, ReLU6, LeakyReLU, ELU, SELU, GELU, SiLU, Mish, Hardswish,
           Sigmoid, Tanh, Softmax, LogSoftmax, Softsign, Hardsigmoid, Softmin, Softmax2d,
           PReLU, GLU, CELU, LogSigmoid, Tanhshrink, Softshrink, Hardshrink, Swish, Snake,
           Hardtanh, Softplus, Threshold, Identity
Losses:    MSELoss, L1Loss, MAELoss, SmoothL1Loss, HuberLoss, CrossEntropyLoss, NLLLoss,
           BCELoss, BCEWithLogitsLoss, KLDivLoss, CosineSimilarityLoss, TripletMarginLoss,
           FocalLoss, CTCLoss, PoissonNLLLoss, MultiLabelMarginLoss
Containers:Sequential, ModuleList, ModuleDict, ParameterList, ParameterDict
Advanced:  Mamba, S4Block, MoE, GCNConv, GATConv, SAGEConv, EdgeConv, CausalConv1d
Utilities: pad_sequence, pack_padded_sequence, pad_packed_sequence, PackedSequence,
           clip_grad_norm_, spectral_norm, weight_norm, model_summary
```

### Machine Learning

| Module | Description |
|---|---|
| `vp.ml` | Full scikit-learn-compatible API |
| `vp.preprocessing` | `StandardScaler`, `MinMaxScaler`, `RobustScaler`, `LabelEncoder`, `OneHotEncoder`, `PolynomialFeatures`, `PowerTransformer`, `KBinsDiscretizer` |
| `vp.model_selection` | `cross_val_score`, `GridSearchCV`, `RandomizedSearchCV`, `StratifiedKFold`, `train_test_split` |
| `vp.metrics` | 30+ metrics: accuracy, precision, recall, F1, ROC-AUC, BLEU, ROUGE, WER, ECE, NDCG, silhouette |
| `vp.decomposition` | PCA, TruncatedSVD, NMF, FastICA, FactorAnalysis |
| `vp.cluster` | KMeans, DBSCAN, AgglomerativeClustering, MeanShift, SpectralClustering |
| `vp.neighbors` | KNeighborsClassifier, KNeighborsRegressor, BallTree |
| `vp.svm` | SVC, SVR, LinearSVC |
| `vp.ensemble` | RandomForest, ExtraTrees, GradientBoosting, Bagging, Voting, Stacking |
| `vp.manifold` | t-SNE, UMAP, MDS, Isomap, LocallyLinearEmbedding, SpectralEmbedding |
| `vp.gaussian_process` | `GaussianProcessRegressor`, kernels (RBF, Matern, DotProduct, etc.) |

### Data

| Module | Description |
|---|---|
| `vp.pandas` | pandas' API: `DataFrame`, `Series`, `Index`, group-by, merge, pivot, CSV/JSON/Excel/Parquet, dates and time zones, `resample`, `asfreq`, `infer_freq`, rolling, expanding and exponentially weighted windows |
| `vp.data` | `DataFrame` (60+ methods), `Series` (50+ methods), `read_csv`, `read_json`, GroupBy, merge, pivot, melt |
| `vp.data.datasets` | MNIST, CIFAR-10, TinyShakespeare, IMDb, `DataLoader`, `TensorDataset`, samplers |
| `vp.timeseries` | ARIMA, SARIMA, HoltWinters, GARCH, VAR, KalmanFilter |
| `vp.statsmodels` | statsmodels' module paths and results: `OLS`, `WLS`, `GLS`, `GLSAR`, `GLM` with its families and links, `Logit`, `Probit`, `Poisson`, `NegativeBinomial`, `MNLogit`, `RLM`, `QuantReg`, `AutoReg`, `ARIMA` and `SARIMAX` (Kalman filter), unit-root and other time-series tests, regression diagnostics, proportions, power, ANOVA, contingency tables, multiple testing, formulas (`y ~ x1 + C(g)`), lowess, kernel density. 991 of statsmodels' 4,582 names; 325 cases are compared with statsmodels 0.15.0 |

**DataFrame highlights:**
```text
df.value_counts(col)        df.nunique()           df.duplicated()
df.drop_duplicates()        df.clip(lower, upper)  df.nlargest(n, col)
df.rolling(window).mean()   df.shift(periods)      df.corr()
df.groupby(col).agg(...)    df.merge(right, on=…)  df.pivot(…)
```

**Series highlights:**
```text
s.shift(n)    s.diff(n)    s.pct_change()  s.rank()
s.skew()      s.kurt()     s.autocorr(lag) s.rolling(w).std()
s.isin(vals)  s.between(l, r)              s.rolling(w).mean()
```

### Scientific Computing

`vectorphile.numpy` and `vectorphile.scipy` carry the original names, arguments and results, so existing code usually needs only a different import:

```python
import vectorphile.numpy as np
from vectorphile.scipy import optimize, interpolate, stats

x = np.linspace(0, 10, 50)
y = 2.5 * np.exp(-0.6 * x) + 0.3
(a, b, c), _ = optimize.curve_fit(lambda x, a, b, c: a * np.exp(-b * x) + c, x, y, p0=(1, 1, 0))
smooth = interpolate.CubicSpline(x, y)
print(a, smooth(2.5), smooth.integrate(0, 10), stats.pearsonr(x, y).statistic)
```

How much of SciPy's public API is there, by name:

| Module | Names | What it covers |
|---|---|---|
| `scipy.signal` | 158 of 158 | FIR and IIR design, `lfilter`, `sosfilt`, `filtfilt`, LTI systems, STFT and spectra, convolution, peaks, resampling, windows, splines |
| `scipy.ndimage` | 75 of 75 | Filters, morphology, labelling, measurements, interpolation, distance transforms, any number of dimensions |
| `scipy.fft` | 41 of 41 | Complex, real and Hermitian FFTs in 1, 2 and n dimensions, DCT and DST types 1 to 4, Hankel transform |
| `scipy.cluster` | `hierarchy`, `vq` | Linkage, cutting trees, dendrogram data, k-means and vector quantization |
| `scipy.linalg` | 95 of 98 | Solvers, decompositions, matrix functions, structured matrices |
| `scipy.interpolate` | 53 of 56 | Piecewise polynomials, B-splines, smoothing splines, FITPACK's functions, rational (AAA), scattered data, RBF, regular grids. Missing: three splines on the sphere |
| `scipy.integrate` | 27 of 33 | `quad` and relatives, `solve_ivp` (RK23, RK45, DOP853, Radau, BDF, LSODA), `solve_bvp`, sampled data |
| `scipy.stats` | 243 of 304 | All distributions, hypothesis tests, descriptive statistics, resampling, multivariate normal and t, KDE |
| `scipy.optimize` | 56 of 71 | `minimize`, least squares, root finding, linear and mixed-integer programs, assignment, global search |
| `scipy.spatial` | 14 of 18 | k-d trees, every distance metric, Delaunay, Voronoi and convex hulls |
| `scipy.special` | 302 of 359 | Gamma, beta, error, Bessel, Kelvin, Struve and elliptic functions with their zeros and derivatives, statistical functions and their inverses, orthogonal polynomials. Bessel functions take real numbers only. Missing: Mathieu, spheroidal, parabolic cylinder and ellipsoidal functions |
| `scipy.constants` | all | CODATA 2022 constants, units, temperature and wavelength conversions |
| `scipy.sparse` | 54 of 54 | Seven formats as arrays and as matrices, indexing, stacking, random matrices, files |
| `scipy.sparse.linalg` | 38 of 38 | Sparse LU, triangular solves, 12 iterative solvers, `lsqr`, `lsmr`, `eigsh`, `eigs`, `svds`, `lobpcg`, matrix exponentials, linear operators |
| `scipy.sparse.csgraph` | 26 of 26 | Shortest paths, components, spanning trees, maximum flow, matchings, orderings |

The same modules are also reachable directly (`vp.signal`, `vp.ndimage`, `vp.optimize`, `vp.integrate`, `vp.interpolate`, `vp.spatial`, `vp.special`, `vp.stats`, `vp.sparse`), and `vp.polynomial` holds polynomials. NumPy's `np.polynomial` (six families of series, as functions and as classes), `np.strings`, `np.char` and `np.ma` are there under their own names.

Sparse matrices against SciPy, in milliseconds (one 16-thread laptop; lower is better). Products, conjugate gradients and graph searches are faster; factorizations, eigenvalues and picking rows or columns are still slower:

| Operation | vectorphile | SciPy |
|---|---|---|
| Build CSR from 2 million coordinates | 85 | 94 |
| Matrix times vector, 2 million entries | 1.5 | 4.2 |
| Matrix times 8 vectors | 9 | 29 |
| Sparse times sparse, 400,000 entries each | 60 | 70 |
| Conjugate gradients, 90,000 unknowns | 395 | 714 |
| Dijkstra from 20 of 20,000 nodes | 15 | 112 |
| Minimum spanning tree | 9 | 18 |
| Adding two matrices | 28 | 20 |
| Sparse LU, 90,000 unknowns | 683 | 441 |
| 6 eigenvalues near a shift (`eigsh`) | 1,584 | 1,052 |
| 50,000 rows by number | 24 | 6 |
| 6 largest eigenvalues, unsymmetric (`eigs`, 3,000 unknowns) | 655 | 82 |

### Masked arrays

`vp.ma`, also reachable as `vectorphile.numpy.ma`, has all the names of `numpy.ma`. Values under the mask take part in nothing, and operations mask what they cannot compute:

```python
import vectorphile.numpy as np

m = np.ma.array([[1., 2., 3.], [4., 5., 6.]], mask=[[0, 1, 0], [0, 0, 1]])
assert m.sum() == 13 and m.mean(axis=0).tolist() == [2.5, 5.0, 3.0]
assert (m / 0).count() == 0                     # all masked, no infinities
```

Functions about arrays with named fields (`mvoid`, `fromflex`, `flatten_structured_array`) raise `NotImplementedError`, because vectorphile has no such arrays. `cov` and `trace` keep imaginary parts, which `numpy.ma` drops.

**Known differences.** `trust-constr`, `COBYLA` and `COBYQA` reach the same kind of answer with other algorithms, `linprog` always uses the simplex method, and `LSODA` is a Runge-Kutta method that changes to BDF. Smoothing splines in two dimensions meet the requested residual but may place their knots differently.

### Domain-Specific

| Module | Description |
|---|---|
| `vp.transforms` | 22 image transforms: `Compose`, `Resize`, `RandomCrop`, `RandomHorizontalFlip`, `ColorJitter`, `GaussianBlur`, `RandomErasing`, `FiveCrop`, `TenCrop`, `Normalize`, `AugMix`-compatible pipeline |
| `vp.audio` | `stft`, `istft`, `mel_spectrogram`, `mfcc`, `yin_pitch`, `resample`, `MelSpectrogram`, `MFCC`, `Spectrogram` |
| `vp.vision` | `vision.models`: the 80 torchvision classifiers with the same weight names and outputs, able to load torchvision's checkpoints; vision transforms, `make_grid`, `load_image`, `save_image`, `extract_features`, ImageNet defaults |
| `vp.cv` | OpenCV-style API: `imread`, `imwrite`, `GaussianBlur`, `Canny`, `Sobel`, `threshold`, `erode`, `dilate`, `resize`, `cvtColor`, `calcHist` |
| `vp.image` | PIL-style `Image` class with `.crop`, `.resize`, `.rotate`, `.filter`, `.save`, `.convert` |
| `vp.nlp` | `Tokenizer`, `Vocabulary`, `TFIDFVectorizer`, `BM25`, `NGramModel`, `SkipGram` |
| `vp.transformers` | Hugging Face's API for GPT-2, Llama, Mistral, Qwen2, GPT-NeoX, BERT, RoBERTa, XLM-R, ELECTRA and DistilBERT: `from_pretrained`, `generate`, chat templates |
| `vp.tokenizers` | BPE, WordPiece, SentencePiece, GPT-2 BPE, Llama, ByteLevelBPE, TikToken-compatible; `tokenizers.hf` reads and trains Hugging Face `tokenizer.json` files |
| `vp.generation` | `GreedySearchDecoder`, `SamplingDecoder`, `BeamSearchDecoder`, `SpeculativeDecoder`, `generate`, top-k/top-p/min-p/typical filtering, repetition penalty |
| `vp.rl` | DQN, DoubleDQN, DuelingDQN, REINFORCE, A2C, PPO, SAC, TD3, PER, environments (CartPole, MountainCar, Pendulum, GridWorld) |
| `vp.diffusion` | `DDPMScheduler`, `DDIMScheduler`, `FlowMatchingScheduler`, `DPMSolverScheduler` |
| `vp.graph` | `Graph`, `GraphData`, `batch_graphs`, `negative_sampling`, `add_self_loops` |
| `vp.causal` | `CausalGraph`, `PropensityScoreMatching`, `IPWEstimator`, `DifferenceInDifferences`, `DoubleML`, `InstrumentalVariable`, `RegressionDiscontinuity` |

### Production & Infrastructure

| Module | Description |
|---|---|
| `vp.quantization` | INT8/INT4/FP8/FP16 quantization, `QuantizedModel`, `MinMaxCalibrator`, `HistogramCalibrator`, `FP8Linear`, magnitude pruning |
| `vp.peft` | 17 methods with Hugging Face PEFT's API and interchangeable adapters: LoRA, DoRA, rsLoRA, PiSSA, OLoRA, AdaLoRA, LoHa, LoKr, VeRA, (IA)³, OFT, BOFT, FourierFT, LayerNorm tuning, prefix, prompt and P-tuning |
| `vp.onnx` | `onnx.export` with PyTorch's arguments (dynamic axes, files past 2 GiB) and `onnx.InferenceSession`, a runner for the exported files |
| `vp.onnxruntime` | ONNX Runtime's Python interface on that runner: `InferenceSession`, `SessionOptions`, `RunOptions`, `OrtValue`, `IOBinding`, `SparseTensor`, the backend interface. All 144 names of ONNX Runtime's index; 53 facts about its behaviour are compared with ONNX Runtime 1.32.0. CPU only |
| `vp.optax` | Optax's interface: gradient transformations, `chain`, the optimizers (`adamw`, `lion`, `lamb`, `adabelief`, `yogi`, `lbfgs`, ...), schedules, losses, projections, `contrib` (`schedule_free`, `prodigy`, `sophia`, `muon`, ...). 307 of Optax's 308 names; 429 expressions are compared with Optax 0.2.9. `optim.Optax` runs any of them as a `vp.optim` optimizer |
| `vp.distributed` | `DataParallel`, `DDP`, `GradientAccumulator`, `MixedPrecisionTrainer` |
| `vp.export` | ONNX, TorchScript, CoreML, SavedModel, GGUF (Q4_0/Q8_0), `TensorRTExporter`, `compile` (eager/inductor) |
| `vp.inference` | `PagedKVCache`, `GenerationPipeline`, `BatchedInference`, `speculative_decode`, samplers |
| `vp.trainer` | PyTorch Lightning-style `Trainer` + `TrainableModel` |
| `vp.checkpoint` | `save`, `load`, `ModelCheckpoint`, `EarlyStopping`, `LRSchedulerCallback` |
| `vp.callbacks` | EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, TensorBoardLogger, WandBLogger, LRFinder |
| `vp.automl` | `AutoClassifier`, `AutoRegressor`, `MicroNAS`, `create_study`, hyperparameter search |
| `vp.privacy` | `GaussianMechanism`, `LaplaceMechanism`, `DPSGDOptimizer`, `PrivacyAccountant`, `RandomizedResponse` |
| `vp.federated` | Federated averaging, differential privacy integration |
| `vp.uncertainty` | `MCDropout`, `DeepEnsemble`, `SplitConformalPredictor`, `TemperatureScaling`, `PlattScaling`, ECE |
| `vp.pretrained` | HuggingFace Hub download, safetensors parser, weight mappers for GPT-2/BERT/ViT/LLaMA |
| `vp.hub` | `save_model`, `load_model`, `Checkpointer`, model cards |
| `vp.profiler` | Model profiling, FLOPs counter, memory tracker |

---

## Usage Examples

### Autograd

```python
import vectorphile as vp

x = vp.tensor([2.0, 3.0], requires_grad=True)
y = (x ** 2 + 3 * x - vp.log(x + 1)).sum()
y.backward()
print(x.grad)   # [2x + 3 - 1/(x+1)] at [2, 3]

# Higher-order: Jacobian and Hessian
from vectorphile.autograd import jacobian, hessian
J = jacobian(lambda x: x ** 2, x)
H = hessian(lambda x: (x ** 2).sum(), x)
```

### Transformers

```python
import vectorphile as vp
import vectorphile.nn as nn

encoder_layer = nn.TransformerEncoderLayer(d_model=512, nhead=8, dim_feedforward=2048, dropout=0.1)
encoder = nn.TransformerEncoder(encoder_layer, num_layers=6)
decoder_layer = nn.TransformerDecoderLayer(d_model=512, nhead=8)
decoder = nn.TransformerDecoder(decoder_layer, num_layers=6)
model   = nn.Transformer(d_model=512, nhead=8, num_encoder_layers=6, num_decoder_layers=6)

src = vp.randn(10, 32, 512)   # (seq_len, batch, d_model)
tgt = vp.randn(20, 32, 512)
out = model(src, tgt)         # (20, 32, 512)
```

### RNNs with Packed Sequences

```python
import vectorphile as vp
import vectorphile.nn as nn
from vectorphile.nn import pad_sequence, pack_padded_sequence, pad_packed_sequence

seqs    = [vp.randn(5, 16), vp.randn(3, 16), vp.randn(2, 16)]
padded  = pad_sequence(seqs, batch_first=True)
packed  = pack_padded_sequence(padded, lengths=[5, 3, 2], batch_first=True)

lstm = nn.LSTM(input_size=16, hidden_size=64, num_layers=2, batch_first=True)
out, (h_n, c_n) = lstm(packed)
output, lengths = pad_packed_sequence(out, batch_first=True)
```

### DataFrame & Series

```python
import vectorphile.data as vpd

df = vpd.read_csv('sales.csv')      # columns: revenue, cost, region
df['margin'] = (df['revenue'] - df['cost']) / df['revenue']

print(df.nlargest(5, 'revenue'))
print(df.nunique())
print(df['revenue'].rolling(7).mean())
print(df['region'].value_counts(normalize=True))

s = df['revenue']
print(s.pct_change())
print(s.autocorr(lag=1))
print(f"skew={s.skew():.3f}  kurt={s.kurt():.3f}")
```

### Classical ML Pipeline

```python
import vectorphile.numpy as np
from vectorphile import ml
from vectorphile.preprocessing import StandardScaler, PolynomialFeatures
from vectorphile.model_selection import cross_val_score, GridSearchCV

X = np.random.randn(300, 5)
y = (X[:, 0] + X[:, 1] ** 2 > 0.5).astype(int)
X_train, y_train = X[:200], y[:200]

# Pipeline
pipeline = ml.Pipeline([
    ('poly', PolynomialFeatures(degree=2)),
    ('scaler', StandardScaler()),
    ('clf', ml.LogisticRegression(C=1.0, max_iter=1000)),
])
scores = cross_val_score(pipeline, X, y, cv=5, scoring='f1_weighted')
print(f"CV F1: {scores.mean():.4f} ± {scores.std():.4f}")

# Hyperparameter search
grid = GridSearchCV(ml.RandomForestClassifier(), {
    'n_estimators': [100, 200], 'max_depth': [None, 10, 20]
}, cv=3, scoring='accuracy')
grid.fit(X_train, y_train)
print(grid.best_params_)
```

### FFT & Signal Processing

```python
import vectorphile as vp
import vectorphile.fft as vfft
import vectorphile.numpy as np
import vectorphile.signal as sig

noisy = np.sin(np.linspace(0, 60, 4000)) + 0.3 * np.random.randn(4000)

# N-dimensional FFT
X3d = vfft.fftn(vp.randn(8, 8, 8))
X_shifted = vfft.fftshift(X3d)

# Filtering
b, a = sig.butter(N=4, Wn=0.1, btype='low')
clean = sig.filtfilt(b, a, noisy)
f, t, Zxx = sig.stft(noisy, fs=1000, nperseg=512, noverlap=384)   # SciPy's arguments
S = vp.stft(vp.tensor(noisy), n_fft=512, hop_length=128)          # PyTorch's arguments
```

### Quantization & Export

```python
import vectorphile as vp
import vectorphile.nn as nn
from vectorphile import onnx
from vectorphile.quantization import quantize

model = nn.Sequential(nn.Linear(16, 32), nn.GELU(), nn.Linear(32, 4)).eval()
x = vp.randn(2, 16)

# Post-training quantization
q_model = quantize(model, scheme='int8', symmetric=True)

# Export to ONNX, with a batch of any size, and run the file
onnx.export(model, x, 'model.onnx', input_names=['x'], output_names=['y'], dynamic_axes={'x': {0: 'batch'}})
session = onnx.InferenceSession('model.onnx')
y, = session.run(None, {'x': vp.randn(5, 16).numpy()})
print(y.shape)   # (5, 4)
```

### Time Series Tables

```python
import vectorphile.numpy as np
import vectorphile.pandas as pd

hours = pd.date_range('2026-01-01', periods=24 * 14, freq='h')
df = pd.DataFrame({'sales': 80 + 15 * np.sin(np.arange(len(hours)) * np.pi / 12)}, index=hours)

print(df.resample('D').mean().head())
print(df['sales'].rolling(24).median().iloc[-1], df['sales'].ewm(span=12).mean().iloc[-1])
```

### Statistics and time series

```python
import vectorphile.numpy as np
import vectorphile.statsmodels.api as sm

x = np.linspace(0, 10, 60)
y = 1.5 + 0.8 * x + np.sin(3 * x)
fit = sm.OLS(y, sm.add_constant(x)).fit()
print(fit.params, fit.rsquared)                       # fit.summary() prints statsmodels' table
print(sm.RLM(y, sm.add_constant(x)).fit().params)     # the same line, with outliers downweighted
print(sm.tsa.ARIMA(y, order=(1, 1, 0)).fit().forecast(3))
print(sm.stats.acorr_ljungbox(fit.resid, lags=[5]))   # is there a pattern left in the residuals?
```

### Optax optimizers

```python
import vectorphile as vp
from vectorphile import nn, optax, optim

model = nn.Linear(3, 1)
opt = optim.Optax(model.parameters(), optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(1e-2, weight_decay=1e-4)))
x, y = vp.randn(32, 3), vp.randn(32, 1)
for step in range(20):
    loss = ((model(x) - y) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
```

### Distributions & Sampling

```python
import vectorphile as vp
from vectorphile.distributions import Normal, Beta, StudentT, Categorical

n = Normal(loc=0.0, scale=1.0)
print(n.sample((100,)).shape)   # (100,)
print(n.log_prob(vp.zeros(5)))
print(n.entropy())

b = Beta(concentration1=2.0, concentration0=5.0)
print(b.mean, b.variance)
```

---

## Architecture

```
vectorphile/
├── core/tensor.py           Tensor class — 300+ ops, operator overloads, broadcasting
├── _core/
│   ├── ndarray.py           NDArray primitive (no numpy dependency)
│   └── csrc/                Native kernels in C, listed below
├── numpy/ pandas/ scipy/    The original names on vectorphile's own engine
├── autograd/
│   ├── engine.py            Reverse-mode AD, computation graph, Node
│   └── functional.py        grad, jacobian, hessian, vmap, jvp, vjp, checkpoint
├── nn/
│   ├── module.py            Module base, parameter registration, state_dict
│   ├── layers.py            Linear, Conv1d/2d/3d, ConvTranspose, Embedding, Norm, Dropout
│   ├── activations.py       ReLU, GELU, SiLU, Mish, Swish, Snake, Identity...
│   ├── extra_layers.py      PReLU, GLU, Softsign, Hardsigmoid, Softmax2d, Mamba, S4, GNN...
│   ├── attention.py         MultiheadAttention, Transformer, Flash/Ring/Decode attention
│   ├── recurrent.py         RNN, LSTM, GRU, cell variants
│   ├── losses.py            All loss functions incl. L1Loss, SmoothL1Loss, FocalLoss
│   ├── functional.py        100+ functional ops
│   ├── utils.py             clip_grad_norm_, pad_sequence, pack_padded_sequence
│   ├── pooling.py           All pool variants incl. adaptive
│   ├── init.py              Weight initializers
│   └── ...
├── optim/                   15+ optimizers + 10 LR schedulers
├── data/                    DataFrame, Series, GroupBy, read_csv, read_json
├── ml/                      Full sklearn-compatible API
├── linalg/                  LAPACK-equivalent from scratch
├── fft/                     16-function FFT suite
├── distributions/           15+ probability distributions
├── transforms/              22 image/tensor transforms
├── audio/ cv/ image/ vision/ nlp/ tokenizers/ generation/
├── transformers/ onnx/ PIL/ io/
├── rl/ diffusion/ causal/ graph/ manifold/ gaussian_process/
├── quantization/ peft/ distributed/ export/ inference/
├── trainer/ checkpoint/ callbacks/ automl/ privacy/ federated/
├── stats/ signal/ cluster/ optimize/ integrate/ interpolate/ spatial/ ndimage/
├── special/ polynomial/ sparse/ ma/ symbolic/ uncertainty/
└── timeseries/ random/ amp/ profiler/ pretrained/ hub/
```

---

### Native kernels

| Module | Source | What it computes |
|---|---|---|
| `_vp_core` | `vp_core.c`, `vp_*.h` | Arrays, arithmetic, matrix products, convolution, attention, pooling, FFT, optimizers, random numbers |
| `_vp_ml`, `_vp_lin`, `_vp_nn` | `vp_ml.c`, `vp_lin.c`, `vp_nn.c` | Logistic regression, linear models, multi-layer perceptrons |
| `_vp_tree`, `_vp_hgb` | `vp_tree.c`, `vp_hgb.c` | Decision trees and forests; histogram gradient boosting |
| `_vp_kern`, `_vp_clu`, `_vp_prep` | `vp_kern.c`, `vp_clu.c`, `vp_prep.c` | Neighbours and kernel matrices; clustering; preprocessing |
| `_vp_spm` | `vp_spm.c` | Sparse matrices: building, products, merging, LU in blocks, triangular solves, orthogonalization; graph algorithms; `repeat` and `reduceat` |
| `_vp_sci`, `_vp_spa` | `vp_sci.c`, `vp_spa.c` | Special functions, filters, images, splines, moving windows; distances, k-d trees, triangulations |
| `_vp_img` | `vp_img.c` | JPEG, PNG, WebP and other image decoding, resampling |
| `_vp_gpu` | `vp_gpu.c`, `vp_gpu_kernels.cu` | NVIDIA GPUs through the driver |

### Building the native kernels

`scripts/build_vp_core_win.bat` (Visual Studio Build Tools), `scripts/build_vp_core_linux.sh` for Linux, and `scripts/build_vp_gpu_win.bat` for the GPU kernels (needs `nvcc`). The scripts hold fixed paths to the compiler and to Python near the top; change them to match your machine.

### GPU

The GPU backend talks to the NVIDIA driver directly, so it runs without the CUDA toolkit. It is at its first stage and **off by default**: with `VECTORPHILE_GPU=1`, float32 arithmetic, matrix products, activations and reductions on GPU arrays run on the card. Networks and optimizers still compute on the CPU, so training does not use the GPU yet.

---

## Speed

Milliseconds, vectorphile against the original library, measured side by side on one laptop (Intel Core i5-13450HX, Windows 11, CPU only). Lower is better. Timings on this machine vary from run to run, so read small differences as a tie.

| Task | vectorphile | Original |
|---|---|---|
| Rolling mean, 1 million rows | 64 | 75 (pandas) |
| Rolling standard deviation, 1 million rows | 62 | 68 (pandas) |
| Rolling maximum, 1 million rows | 42 | 78 (pandas) |
| Rolling median, 200,000 rows | 35 | 81 (pandas) |
| Exponentially weighted mean, 1 million rows | 11 | 28 (pandas) |
| `PchipInterpolator`, building | 6.5 | 51 (SciPy) |
| `interp1d` | 232 | 555 (SciPy) |
| B-spline at 20,000 unsorted points | 12 | 967 (SciPy) |
| `LinearNDInterpolator` | 437 | 3,720 (SciPy) |
| `CloughTocher2DInterpolator` | 455 | 5,271 (SciPy) |
| `CubicSpline`, building | 28 | 25 (SciPy) |
| `make_interp_spline` | 254 | 187 (SciPy), slower |
| `splrep` with smoothing | 2.9 | 1.0 (SciPy), slower |

---

## Critical rating

**About 18 out of 100** as a replacement for all 17 libraries (1 January 2027). This is a judgement, not a measurement: would you swap the original for vectorphile in serious work today? It is stricter than the [scorecard](#scorecard), which counts names and gives, for example, RAPIDS 29 points for names alone.

| Library | Rating | Main criticism |
|---|---|---|
| NumPy | **60** | Dates, structured arrays, `matrix`, NumPy's random streams and its type promotion are there now; a quarter of the names is not, and 488 type combinations still differ (`tests/numpy_result_type_gaps.json`) |
| Optax | **55** | 307 of 308 names and every comparison agrees, but there is no compiler under it, its speed is not measured, and nobody has trained anything real with it |
| SciPy | **50** | Some solvers use another method than their name says; `eigs` is about 13 times slower |
| scikit-learn | **30** | Under half of the names, little real-world use |
| ONNX Runtime | **30** | The whole Python interface by name, 73 more operators; CPU only, speed not measured, and proven only on the models tested |
| Pandas | **15** | Under a quarter of the names |
| Statsmodels | **15** | The core models and tests agree with statsmodels, but that is 22% of the names: no vector autoregression, mixed or survival models, GEE, exponential smoothing, multivariate analysis or plots |
| PyTorch | **10** | Trains on the CPU only; ZeRO, FSDP and pipeline training are simulations |
| JAX | **5** | No real equivalent to its compiler |
| TensorFlow/Keras | **5** | A thin layer of similar names |
| Flax/Equinox | **5** | 12% of the names |
| OpenCV | **5** | Basics only; a rough guess, not measured |
| scikit-image | **5** | Basics only |
| FAISS | **5** | Small searches only; a rough guess, not measured |
| axolotl | **5** | Small fine-tuning only; a rough guess, not measured |
| Polars | **2** | No comparable query engine |
| RAPIDS (cuDF/cuML) | **1** | It exists for graphics card speed, which vectorphile barely has |
| **Average** | **18** | |

What holds it back:

- **Unproven:** no known users. Nothing depends on vectorphile at present: it is developed and tested against the original libraries, on one Windows laptop
- **Tests share the author's blind spots:** the comparison cases were written for what vectorphile has. The scorecard's first run found faults in `cov` and `svd` that about 1,900 passing tests had missed
- **Open problem:** two Gemma-style language models trained to much worse losses than before, and the cause is not known
- **Too broad:** aiming at 17 libraries at once leaves most of them shallow. Polars, pandas, scikit-learn and the deep-learning frameworks did not move in this release

The NumPy and SciPy layers, Optax's interface and the core of statsmodels are the solid part, and some operations are faster than the originals. As a general replacement for these libraries, vectorphile is not ready.

---

## Scorecard

How close is vectorphile to replacing each of the 17 libraries it aims at? `scripts/scorecard/scorecard.py` answers with fixed rules, so anyone who runs it on the same code gets the same score (speed can move it by a point or so). The score only rises when the library improves.

Each library gets up to 100 points:

| Points | For | Measured by |
|---|---|---|
| 60 | Coverage | The share of the library's public functions, classes and methods that vectorphile has under the same name. The lists come from the libraries' own documentation indexes; TensorFlow's is a community copy for version 2.4 |
| 20 | Correctness | The share of the expressions in `cases.py` that give the original's result. For Optax, statsmodels and ONNX Runtime: the share of the comparisons under `tests/` that agree with what the original itself returned |
| 20 | Speed | Original time divided by vectorphile's, at most 1 for each benchmark |

Whatever is not measured yet counts as 0. The total is the plain mean of the 17. The result on 1 January 2027, by rubric 2:

| Library | Names covered | Correct | Speed | Score |
|---|---|---|---|---|
| NumPy | 1,323 of 1,777 (74%) | 71 of 71 | 100% | **85** |
| PyTorch | 1,519 of 7,635 (20%) | not measured | not measured | **12** |
| JAX | 681 of 1,714 (40%) | not measured | not measured | **24** |
| SciPy | 2,074 of 2,754 (75%) | 63 of 67 | 85% | **81** |
| TensorFlow/Keras | 391 of 1,797 (22%) | not measured | not measured | **13** |
| Flax/Equinox | 56 of 476 (12%) | not measured | not measured | **7** |
| Optax | 307 of 308 (100%) | 429 of 429 | not measured | **80** |
| scikit-learn | 1,235 of 2,855 (43%) | not measured | not measured | **26** |
| Statsmodels | 991 of 4,582 (22%) | 325 of 325 | not measured | **33** |
| Pandas | 297 of 1,268 (23%) | not measured | not measured | **14** |
| Polars | 42 of 1,526 (3%) | not measured | not measured | **2** |
| ONNX Runtime | 144 of 144 (100%) | 53 of 53 | not measured | **80** |
| RAPIDS (cuDF/cuML) | 765 of 1,596 (48%) | not measured | not measured | **29** |
| OpenCV | not measured | not measured | not measured | **0** |
| scikit-image | 20 of 583 (3%) | not measured | not measured | **2** |
| FAISS | not measured | not measured | not measured | **0** |
| axolotl | not measured | not measured | not measured | **0** |
| **All 17** | | | | **28.6** |

Rubric 1 gave 17.3 on 31 December 2026. Rubric 2 looks the names of Optax, statsmodels and ONNX Runtime up in `vectorphile.optax`, `vectorphile.statsmodels` and `vectorphile.onnxruntime`, which follow those libraries' own module paths, and counts their recorded comparisons as correctness; nothing else changed.

Read it with care: a name that exists can still behave differently, many names in the large lists are rarely used, and "not measured" says nothing about quality. The comparison cases were written for what vectorphile has, so "325 of 325" says that what exists agrees with statsmodels, not that everything exists: the coverage column says that. Only NumPy and SciPy have speed cases so far; SciPy's four wrong results are `mathieu_a`, `pro_cv`, `quadratic_assignment` and `tanhsinh`, and its slow cases are `eigs` (7% of SciPy's speed) and sparse LU (49%).

```bash
python scripts/scorecard/scorecard.py --details          # failed cases and all timings too
python scripts/scorecard/scorecard.py --missing pandas   # what is missing, by name
```

---

## Testing

```bash
pip install -e ".[dev]" scipy
pytest tests/                       # everything
pytest tests/test_interpolate.py    # one part
```

The suite has 4,258 passing tests and 14 skipped ones. Where an original library exists, results are compared with it rather than with stored guesses:

| Area | Test files |
|---|---|
| Tensors, autograd, gradients | `test_tensor`, `test_autograd`, `test_gradients`, `test_elementwise_precision`, `test_layers_autograd` |
| Networks and architectures | `test_nn`, `test_layers_extra`, `test_architectures`, `test_attention_exact`, `test_rnn_checkpoints`, `test_whisper` |
| Hugging Face layers | `test_hf_transformers`, `test_hf_tokenizers`, `test_peft` |
| ONNX | `test_onnx`, `test_onnx_runtime`, `test_onnx_reference` (operators against ONNX Runtime's results), `test_onnxruntime_api` (53 facts about ONNX Runtime 1.32.0's interface) |
| Optax | `test_optax`: 429 expressions against Optax 0.2.9, and training with vectorphile's autograd |
| statsmodels | `test_statsmodels`: 325 cases against statsmodels 0.15.0 |
| Classical models | `test_ml`, `test_framework`, `test_hgb`, `test_svm_extra`, `test_linear_da`, `test_cluster_mixture`, `test_neighbors_gp`, `test_manifold`, `test_native_arrays` |
| NumPy and pandas layers | `test_numpy_compat`, `test_numpy_extra`, `test_numpy_ufuncs`, `test_numpy_complex_cuts`, `test_masked`, `test_printing`, `test_polynomial`, `test_numpy_text`, `test_numpy_random` (NumPy's own random streams), `test_pandas_compat`, `test_pandas_time`, `test_parquet` |
| SciPy layer | `test_scipy_*`, `test_special_more`, `test_signal`, `test_ndimage`, `test_optimize`, `test_integrate`, `test_interpolate`, `test_spatial`, `test_sparse` |
| GPU | `test_gpu`, `test_gpu_arrays` (skipped without a suitable card) |
| This page | `test_readme` runs every Python example above |

The results of Optax, statsmodels and ONNX Runtime are stored next to the tests (`tests/optax_reference.json`, `tests/statsmodels_reference.json`, `tests/onnxruntime_api_reference.json.gz`); the scripts `scripts/make_*_reference.py` write them again in an environment that has the original. The expected values for dates and moving windows (`tests/pandas_time.json`) were written by pandas itself. Running `tests/test_pandas_time.py` as a script, in an environment that has pandas, writes them again.

---

## Changelog

### v0.0.1

The first and only release. Everything vectorphile has is in it; earlier version numbers were working labels and were never releases.

- **`vectorphile.optax`:** Optax's interface on vectorphile arrays: gradient transformations, optimizers, schedules, losses, projections, `contrib`. 307 of 308 names, 429 expressions compared with Optax 0.2.9. `optim.Optax` runs any transformation as an optimizer with schedulers and checkpoints
- **`vectorphile.onnxruntime`:** ONNX Runtime's Python interface (all 144 names) on vectorphile's runner, and 73 more operators checked against ONNX Runtime's results
- **`vectorphile.statsmodels`:** linear, generalized, discrete, robust and quantile regression, autoregression, ARIMA and SARIMAX by Kalman filter, time-series and regression tests, proportions, power, ANOVA, contingency tables, formulas, lowess and kernel density, under statsmodels' module paths. 991 of 4,582 names, 325 cases compared with statsmodels 0.15.0
- **NumPy layer:** NumPy's own random streams (`Generator`, `RandomState`, PCG64, MT19937, Philox, SFC64: the same numbers for the same seed), `datetime64` and `timedelta64` with business days, structured and record arrays, `np.matrix`, and result types by NumPy's promotion rules
- **Scorecard:** fixed rules that score vectorphile against 17 libraries, with one command
- **`scipy.special`:** 177 more functions: Carlson's and incomplete elliptic integrals, Fresnel, sine and cosine integrals, Struve and Kelvin functions, the Faddeeva function and complex error functions, noncentral distributions, inverses of distribution functions, zeros and derivatives of Bessel functions, orthogonal polynomial objects, `errstate`
- **`scipy.constants`**, **`numpy.polynomial`**, **`numpy.strings`** and **`numpy.char`** are new; `import vectorphile.numpy.ma` works on its own
- **NumPy fixes:** `np.sort` is about 3.5 times as fast on a million numbers; `np.cov` takes a second variable, weights and `bias`; `np.linalg.svd(compute_uv=False)` works; numbers are written as text to NumPy's rules; text arrays join along any axis
- **SciPy layer:** `vectorphile.scipy` with SciPy's names. `signal`, `ndimage`, `optimize`, `integrate`, `interpolate`, `fft` and `cluster` were written again from the ground up and are checked against SciPy
- **Sparse matrices:** `sparse`, `sparse.linalg` and `sparse.csgraph` written again with all of SciPy's names, on native kernels; Matrix Market files may be complex, Hermitian or integer
- **Masked arrays:** `ma` written again. The old module kept a flat list, and `sum()` of a two-dimensional masked array returned 0
- **NumPy layer:** `array2string`, `array_repr` and `array_str` print as NumPy does; `repeat` with counts and `reduceat` are native
- **NumPy layer:** every elementwise function is a full ufunc (`out`, `where`, `reduce`, `accumulate`, `at`); all 13 quantile methods; arrays have `flags`
- **pandas layer:** dates, time zones, `resample`, `asfreq`, `infer_freq`, and native moving windows, with `rank`, `nunique`, `first` and `last`
- **Hugging Face layers:** `transformers`, `peft` and `tokenizers.hf`
- **ONNX:** native exporter and runner
- **Vision:** the 80 torchvision classifiers, native image decoding
- **Classical models:** native trees, histogram boosting, linear solvers and clustering; t-SNE, UMAP, Isomap, MDS and LLE written again
- **GPU:** first stage of a backend that needs only the NVIDIA driver, off by default
- **Fixed:** whole numbers to a negative whole power gave 0 instead of an error; `logical_and`, `logical_or` and `logical_not` ignored imaginary parts; `arcsin`, `arccos`, `arcsinh` and `arctan` of complex numbers took the wrong side of their branch cuts; `any` and `all` ignored `keepdims`; `vander` turned whole numbers into floats
- **Fixed:** scalers and pipelines refused vectorphile's own float64 arrays, so a cross-validation over them returned NaN with only a warning; `interpolate` returned made-up numbers for many functions
- **nn (250+ exports):** Softsign, Hardsigmoid, Softmin, Softmax2d activations; L1Loss, SmoothL1Loss; ConstantPad1d/3d, ReflectionPad1d, ReplicationPad1d/2d, UpsamplingNearest2d/Bilinear2d, ConvTranspose3d, AdaptiveMaxPool1d/3d; PackedSequence + RNN sequence utilities (pad_sequence, pack_padded_sequence, pad_packed_sequence)
- **nn.functional:** softmin, softmax2d, lp_pool1d/2d, adaptive_max/avg_pool3d, local_response_norm + 6 more
- **Tensor (14 new functions):** fliplr, flipud, vstack, hstack, dstack, column_stack, row_stack, addr, index_copy, block_diag, diag_embed, scatter_add, index_select, bucketize — all with instance method equivalents
- **FFT (16 total):** fftn, ifftn, rfftn, irfftn, hfft, ihfft added
- **Data:** 9 new DataFrame methods, 10 new Series methods including rolling, rank, skew, kurt, autocorr
- **Transforms:** GaussianBlur, RandomErasing, FiveCrop, TenCrop
- **Bug fixes:** distributions `_math` alias, fft namespace collision, shadowed builtins in tensor ops
- GGUF binary format (Q4_0, Q8_0), 25+ evaluation metrics, 10 training callbacks
- Keras/Lightning-style Trainer, 11 LR schedulers, einops rearrange/reduce
- Forward/backward hooks, text generation suite, vision transforms, datasets
- 5-tier CUDA backend, BPE/WordPiece/SentencePiece tokenizers from scratch
- Distributed training (DataParallel, DDP), ONNX/TorchScript/CoreML export
- RL suite (DQN → TD3), pretrained weights hub, Flash Attention, QAT
- Advanced optimizers: Lion, Sophia, Adan, SAM, Lookahead
- Full Tensor API with reverse-mode autograd
- Complete nn layer set, all classical ML algorithms, DataFrame, linalg, stats, FFT, signal

---

## Roadmap

- **Polars:** a lazy query engine (`LazyFrame`, expressions, predicate and projection pushdown); today there is none
- **pandas and scikit-learn layers:** the missing three quarters and half of the names, with correctness and speed cases in the scorecard
- **statsmodels:** vector autoregression, exponential smoothing, seasonal decomposition, mixed models, GEE
- **SciPy layer:** the four wrong results, faster `eigs` and sparse LU, the rest of `stats`, `optimize`, `integrate` and `special`
- **Deep learning:** honest replacements for the simulated ZeRO, FSDP and pipeline training; `vectorphile.jax.grad` fails on scalar losses
- **GPU:** networks and optimizers on the card
- **Scorecard:** speed cases for Optax, statsmodels and ONNX Runtime; cases for the libraries that have none

---

## Contributing

Issues, proposals, and pull requests are welcome at [github.com/vectorphile/vectorphile](https://github.com/vectorphile/vectorphile).

---

## License

Apache-2.0 © vectorphile
