"""XGBoost-style estimators, served by the native histogram engine in vectorphile.ml.hgb."""
from vectorphile.ml.hgb import XGBClassifier, XGBRegressor, XGBRanker  # noqa: F401

__all__ = ['XGBClassifier', 'XGBRegressor', 'XGBRanker']
