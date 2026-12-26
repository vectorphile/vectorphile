"""vectorphile.metrics: Metrics and scorers (scikit-learn compatible).

The implementations live in vectorphile.ml.metrics; names only the earlier pure-Python
module had are kept from vectorphile.metrics._legacy.
"""
# vectorphile namespace
from vectorphile.metrics._legacy import *  # noqa: F401,F403
from vectorphile.ml.metrics import *  # noqa: F401,F403,E402
