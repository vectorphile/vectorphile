"""vectorphile.model_selection: Splitters, cross-validation and hyperparameter search (scikit-learn compatible).

The implementations live in vectorphile.ml.model_selection; names only the earlier pure-Python
module had are kept from vectorphile.model_selection._legacy.
"""
# vectorphile namespace
from vectorphile.model_selection._legacy import *  # noqa: F401,F403
from vectorphile.ml.model_selection import *  # noqa: F401,F403,E402
