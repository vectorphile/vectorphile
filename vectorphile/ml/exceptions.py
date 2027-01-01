"""The warnings and errors of the machine learning estimators."""
from vectorphile.ml._arr import ConvergenceWarning, NotFittedError
from vectorphile.ml.metrics import UndefinedMetricWarning


class DataConversionWarning(UserWarning): """The data was converted to another type or shape"""
class DataDimensionalityWarning(UserWarning): """The dimensions of the data do not suit the method"""
class EfficiencyWarning(UserWarning): """The computation is slower than it could be"""
class FitFailedWarning(RuntimeWarning): """A fit failed inside a cross-validation"""


__all__ = ['ConvergenceWarning', 'DataConversionWarning', 'DataDimensionalityWarning', 'EfficiencyWarning', 'FitFailedWarning', 'NotFittedError', 'UndefinedMetricWarning']
