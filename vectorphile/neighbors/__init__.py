"""scikit-learn style neighbours namespace, served by the native implementation in vectorphile.ml.neighbors."""
from vectorphile.ml.neighbors import (  # noqa: F401
    NearestNeighbors, KNeighborsClassifier, KNeighborsRegressor,
    RadiusNeighborsClassifier, RadiusNeighborsRegressor, NearestCentroid,
)

__all__ = [
    'NearestNeighbors',
    'KNeighborsClassifier', 'KNeighborsRegressor',
    'RadiusNeighborsClassifier', 'RadiusNeighborsRegressor',
    'NearestCentroid',
]
