"""vectorphile.svm: support vector machines (scikit-learn compatible) on vectorphile's native libsvm / liblinear solvers."""
from vectorphile.ml.svm import SVC, SVR, NuSVC, NuSVR, LinearSVC, LinearSVR, OneClassSVM  # noqa: F401

__all__ = ['SVC', 'SVR', 'NuSVC', 'NuSVR', 'LinearSVC', 'LinearSVR', 'OneClassSVM']
