"""vectorphile.base: Estimator base class, clone and type checks (scikit-learn compatible)."""
from vectorphile.ml._base import *  # noqa: F401,F403
from vectorphile.ml._base import BaseEstimator, clone, is_classifier, is_regressor  # noqa: F401
