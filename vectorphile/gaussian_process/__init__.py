"""scikit-learn style Gaussian-process namespace, served by the native implementation in vectorphile.ml.gaussian_process."""
from vectorphile.ml.gaussian_process import (  # noqa: F401
    GaussianProcessRegressor, GaussianProcessClassifier, BayesianOptimization, kernels, Kernel,
    RBF, Matern, RationalQuadratic, ExpSineSquared, DotProduct, ConstantKernel, WhiteKernel, PolynomialKernel,
    Sum, Product,
)

__all__ = [
    'GaussianProcessRegressor', 'GaussianProcessClassifier', 'BayesianOptimization',
    'kernels', 'Kernel',
    'RBF', 'Matern', 'RationalQuadratic', 'ExpSineSquared', 'DotProduct', 'WhiteKernel', 'ConstantKernel',
    'PolynomialKernel', 'Sum', 'Product',
]
