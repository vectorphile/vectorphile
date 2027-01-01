"""The errors and warnings of statsmodels, under its names"""


class ModelWarning(UserWarning): pass
class ConvergenceWarning(ModelWarning): pass
class CacheWriteWarning(ModelWarning): pass
class IterationLimitWarning(ModelWarning): pass
class InvalidTestWarning(ModelWarning): pass
class NotImplementedWarning(ModelWarning): pass
class OutputWarning(ModelWarning): pass
class DomainWarning(ModelWarning): pass
class ValueWarning(ModelWarning): pass
class EstimationWarning(ModelWarning): pass
class SingularMatrixWarning(ModelWarning): pass
class HypothesisTestWarning(ModelWarning): pass
class InterpolationWarning(ModelWarning): pass
class PrecisionWarning(ModelWarning): pass
class SpecificationWarning(ModelWarning): pass
class HessianInversionWarning(ModelWarning): pass
class CollinearityWarning(ModelWarning): pass
class PerfectSeparationWarning(ModelWarning): pass
class InfeasibleTestError(RuntimeError): pass
class PerfectSeparationError(Exception): pass
class MissingDataError(Exception): pass
class X13NotFoundError(Exception): pass
class X13Error(Exception): pass
class ParseError(Exception): pass
class X13Warning(Warning): pass
class IOWarning(RuntimeWarning): pass
class ModuleUnavailableWarning(Warning): pass
class ParameterConvergenceWarning(ModelWarning): pass
class ConvergenceError(Exception): pass


recarray_exception = 'recarray support has been removed from statsmodels. Use pandas DataFrames for structured data.'
