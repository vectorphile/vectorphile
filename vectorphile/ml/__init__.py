from vectorphile.ml import linear, tree, ensemble, cluster, mixture, neural_network, decomposition, neighbors, naive_bayes, preprocessing, metrics, model_selection, svm, impute, compose, pipeline, text, inspection, distributions, datasets
from vectorphile.ml.linear import LinearRegression, Ridge, Lasso, ElasticNet, LogisticRegression, Perceptron
from vectorphile.ml.linear_model import (
    RidgeClassifier, SGDClassifier, SGDRegressor, PassiveAggressiveClassifier, PassiveAggressiveRegressor,
    BayesianRidge, ARDRegression, HuberRegressor, RANSACRegressor, TheilSenRegressor, KernelRidge,
)
from vectorphile.ml.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from vectorphile.ml.tree import DecisionTreeClassifier, DecisionTreeRegressor
from vectorphile.ml.forest import RandomTreesEmbedding
from vectorphile.ml.image import PatchExtractor, extract_patches_2d, grid_to_graph, img_to_graph, reconstruct_from_patches_2d
from vectorphile.ml.tree_export import export_graphviz, export_text
from vectorphile.ml.ensemble import (
    RandomForestClassifier, RandomForestRegressor,
    GradientBoostingClassifier, GradientBoostingRegressor,
    HistGradientBoostingClassifier, HistGradientBoostingRegressor,
)
from vectorphile.ml.cluster import (
    KMeans, MiniBatchKMeans, BisectingKMeans, DBSCAN, HDBSCAN, OPTICS, AgglomerativeClustering, Birch,
    AffinityPropagation, MeanShift, SpectralClustering,
)
from vectorphile.ml.mixture import GaussianMixture
from vectorphile.ml.neural_network import MLPClassifier, MLPRegressor
from vectorphile.ml.decomposition import PCA, IncrementalPCA, TruncatedSVD, NMF, FastICA, FactorAnalysis, KernelPCA
from vectorphile.ml.neighbors import (
    KNeighborsClassifier, KNeighborsRegressor, NearestNeighbors,
    RadiusNeighborsClassifier, RadiusNeighborsRegressor, NearestCentroid,
)
from vectorphile.ml.naive_bayes import GaussianNB, MultinomialNB, ComplementNB, BernoulliNB, CategoricalNB
from vectorphile.ml.svm import SVC, SVR, NuSVC, NuSVR, LinearSVC, LinearSVR, l1_min_c
from vectorphile.ml.preprocessing import (
    StandardScaler, MinMaxScaler, MaxAbsScaler, RobustScaler, Normalizer, Binarizer, LabelEncoder, LabelBinarizer,
    MultiLabelBinarizer, OneHotEncoder, OrdinalEncoder, TargetEncoder, FunctionTransformer, PolynomialFeatures,
    KBinsDiscretizer, PowerTransformer, QuantileTransformer,
)
from vectorphile.ml.impute import SimpleImputer, MissingIndicator, KNNImputer, IterativeImputer
from vectorphile.ml.compose import ColumnTransformer, make_column_transformer, make_column_selector, TransformedTargetRegressor
from vectorphile.ml.text import CountVectorizer, TfidfVectorizer, TfidfTransformer, HashingVectorizer, DictVectorizer, FeatureHasher
from vectorphile.ml.inspection import permutation_importance, partial_dependence
from vectorphile.ml._sparse import CSR
from vectorphile.ml.tree import Matrix
from vectorphile.ml._base import BaseEstimator, clone, is_classifier, is_regressor
from vectorphile.ml.metrics import (
    accuracy_score, f1_score, precision_score, recall_score, roc_auc_score,
    confusion_matrix, mse, rmse, mae, r2_score, silhouette_score, log_loss,
)
from vectorphile.ml.model_selection import (
    train_test_split, KFold, StratifiedKFold, GroupKFold, ShuffleSplit, StratifiedShuffleSplit, RepeatedKFold,
    RepeatedStratifiedKFold, LeaveOneOut, TimeSeriesSplit, PredefinedSplit, ParameterGrid, ParameterSampler,
    cross_val_score, cross_validate, cross_val_predict, learning_curve, validation_curve, GridSearchCV, RandomizedSearchCV,
)
from vectorphile.ml.boost import XGBClassifier, XGBRegressor, XGBRanker
from vectorphile.ml.lgbm import LGBMClassifier, LGBMRegressor, LGBMRanker
from vectorphile.ml.catboost_impl import CatBoostClassifier, CatBoostRegressor, CatBoostRanker
from vectorphile.ml.anomaly import IsolationForest, LocalOutlierFactor, EllipticEnvelope, OneClassSVM
from vectorphile.ml.ensemble_extra import (
    BaggingClassifier, BaggingRegressor,
    AdaBoostClassifier, AdaBoostRegressor,
    ExtraTreesClassifier, ExtraTreesRegressor,
    VotingClassifier, VotingRegressor,
    StackingClassifier, StackingRegressor,
)
from vectorphile.ml.pipeline import Pipeline, FeatureUnion, make_pipeline, make_union
from vectorphile.ml.feature_selection import (
    VarianceThreshold, SelectKBest, SelectPercentile, GenericUnivariateSelect,
    SelectFpr, SelectFdr, SelectFwe, SelectFromModel, RFE, RFECV,
    chi2, f_classif, f_regression, mutual_info_classif, mutual_info_regression,
)
from vectorphile.ml.manifold import TSNE, MDS, Isomap, LocallyLinearEmbedding, SpectralEmbedding, UMAP
from vectorphile.ml.gaussian_process import (
    GaussianProcessRegressor, GaussianProcessClassifier, BayesianOptimization,
    RBFKernel, MaternKernel, PeriodicKernel, LinearKernel, PolynomialKernel,
)
from vectorphile.ml.semi_supervised import (
    LabelPropagation, LabelSpreading, SelfTrainingClassifier, CoTraining,
)

# the rest of scikit-learn's families, tested against it in tests/test_sklearn_api.py
from vectorphile.ml import (calibration, covariance, cross_decomposition, dummy, exceptions, extras, frozen, isotonic, kernel_approximation, linear_path, multiclass, multioutput, neighbors_extra, pairwise,
                            random_projection, utils)
from vectorphile.ml._arr import (BaseEstimator, ClassifierMixin, ClassNamePrefixFeaturesOutMixin, ClusterMixin, DensityMixin, MetaEstimatorMixin, OneToOneFeatureMixin, OutlierMixin, RegressorMixin, TransformerMixin,
                                 is_clusterer, is_outlier_detector)
_more = {}
for _m in (calibration, covariance, cross_decomposition, dummy, exceptions, extras, frozen, isotonic, kernel_approximation, feature_selection, linear_path, multiclass, multioutput, neighbors_extra, pairwise, random_projection, utils,
           model_selection, metrics):
    for _n in getattr(_m, '__all__', None) or [k for k, v in vars(_m).items() if not k.startswith('_') and getattr(v, '__module__', None) == _m.__name__]:
        if _n not in globals(): _more[_n] = globals()[_n] = getattr(_m, _n)
del _m, _n

__all__ = [
    # Linear
    'LinearRegression', 'Ridge', 'Lasso', 'ElasticNet', 'LogisticRegression', 'Perceptron',
    'RidgeClassifier', 'SGDClassifier', 'SGDRegressor', 'PassiveAggressiveClassifier', 'PassiveAggressiveRegressor',
    'BayesianRidge', 'ARDRegression', 'HuberRegressor', 'RANSACRegressor', 'TheilSenRegressor', 'KernelRidge',
    'LinearDiscriminantAnalysis', 'QuadraticDiscriminantAnalysis', 'NuSVC', 'NuSVR', 'LinearSVC', 'LinearSVR',
    # Trees
    'DecisionTreeClassifier', 'DecisionTreeRegressor',
    # Ensembles
    'RandomForestClassifier', 'RandomForestRegressor',
    'GradientBoostingClassifier', 'GradientBoostingRegressor',
    'HistGradientBoostingClassifier', 'HistGradientBoostingRegressor',
    'XGBClassifier', 'XGBRegressor', 'XGBRanker',
    'LGBMClassifier', 'LGBMRegressor', 'LGBMRanker',
    'CatBoostClassifier', 'CatBoostRegressor', 'CatBoostRanker',
    'BaggingClassifier', 'BaggingRegressor',
    'AdaBoostClassifier', 'AdaBoostRegressor',
    'ExtraTreesClassifier', 'ExtraTreesRegressor',
    'VotingClassifier', 'VotingRegressor',
    'StackingClassifier', 'StackingRegressor',
    # Clustering
    'KMeans', 'MiniBatchKMeans', 'BisectingKMeans', 'DBSCAN', 'HDBSCAN', 'OPTICS', 'AgglomerativeClustering', 'Birch',
    'AffinityPropagation', 'MeanShift', 'SpectralClustering', 'GaussianMixture',
    # Neural networks
    'MLPClassifier', 'MLPRegressor',
    # Decomposition
    'PCA', 'IncrementalPCA', 'TruncatedSVD', 'NMF', 'FastICA', 'FactorAnalysis', 'KernelPCA',
    # Neighbors
    'KNeighborsClassifier', 'KNeighborsRegressor',
    # Naive Bayes
    'GaussianNB', 'MultinomialNB', 'ComplementNB', 'BernoulliNB', 'CategoricalNB',
    # SVM
    'SVC', 'SVR',
    # Anomaly detection
    'IsolationForest', 'LocalOutlierFactor', 'EllipticEnvelope', 'OneClassSVM',
    # Manifold
    'TSNE', 'MDS', 'Isomap', 'LocallyLinearEmbedding', 'SpectralEmbedding', 'UMAP',
    # Pipeline
    'Pipeline', 'ColumnTransformer', 'FeatureUnion', 'make_pipeline', 'make_union',
    # Feature selection
    'VarianceThreshold', 'SelectKBest', 'SelectPercentile', 'GenericUnivariateSelect',
    'SelectFpr', 'SelectFdr', 'SelectFwe', 'SelectFromModel', 'RFE', 'RFECV',
    'chi2', 'f_classif', 'f_regression', 'mutual_info_classif', 'mutual_info_regression',
    # Preprocessing
    'StandardScaler', 'MinMaxScaler', 'MaxAbsScaler', 'RobustScaler', 'Normalizer', 'Binarizer', 'LabelEncoder',
    'LabelBinarizer', 'MultiLabelBinarizer', 'OneHotEncoder', 'OrdinalEncoder', 'TargetEncoder', 'FunctionTransformer',
    'PolynomialFeatures', 'KBinsDiscretizer', 'PowerTransformer', 'QuantileTransformer',
    'SimpleImputer', 'MissingIndicator', 'KNNImputer', 'IterativeImputer',
    'make_column_transformer', 'make_column_selector', 'TransformedTargetRegressor',
    'CountVectorizer', 'TfidfVectorizer', 'TfidfTransformer', 'HashingVectorizer', 'DictVectorizer',
    'permutation_importance', 'partial_dependence', 'CSR', 'Matrix', 'BaseEstimator', 'clone', 'is_classifier', 'is_regressor',
    # Metrics
    'accuracy_score', 'f1_score', 'precision_score', 'recall_score', 'roc_auc_score',
    'confusion_matrix', 'mse', 'rmse', 'mae', 'r2_score', 'silhouette_score', 'log_loss',
    # Model selection
    'train_test_split', 'KFold', 'StratifiedKFold', 'GroupKFold', 'ShuffleSplit', 'StratifiedShuffleSplit', 'RepeatedKFold',
    'RepeatedStratifiedKFold', 'LeaveOneOut', 'TimeSeriesSplit', 'PredefinedSplit', 'ParameterGrid', 'ParameterSampler',
    'cross_val_score', 'cross_validate', 'cross_val_predict', 'learning_curve', 'validation_curve', 'GridSearchCV', 'RandomizedSearchCV',
    # Gaussian Processes
    'NearestNeighbors', 'RadiusNeighborsClassifier', 'RadiusNeighborsRegressor', 'NearestCentroid',
    'GaussianProcessRegressor', 'GaussianProcessClassifier', 'BayesianOptimization',
    'RBFKernel', 'MaternKernel', 'PeriodicKernel', 'LinearKernel', 'PolynomialKernel',
    # Semi-supervised
    'LabelPropagation', 'LabelSpreading', 'SelfTrainingClassifier', 'CoTraining',
]
__all__ += sorted(_more) + ['l1_min_c', 'RandomTreesEmbedding', 'PatchExtractor', 'extract_patches_2d', 'grid_to_graph', 'img_to_graph', 'reconstruct_from_patches_2d', 'export_graphviz', 'export_text', 'FeatureHasher',
                          'ClassifierMixin', 'ClassNamePrefixFeaturesOutMixin', 'ClusterMixin', 'DensityMixin', 'MetaEstimatorMixin', 'OneToOneFeatureMixin', 'OutlierMixin', 'RegressorMixin', 'TransformerMixin',
                          'is_clusterer', 'is_outlier_detector']
