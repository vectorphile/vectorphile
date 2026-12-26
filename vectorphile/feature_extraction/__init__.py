"""vectorphile.feature_extraction: Feature extraction from text and dicts (scikit-learn compatible).

The implementations live in vectorphile.ml.text; names only the earlier pure-Python
module had are kept from vectorphile.feature_extraction._legacy.
"""
# vectorphile namespace
from vectorphile.feature_extraction._legacy import *  # noqa: F401,F403
from vectorphile.ml.text import *  # noqa: F401,F403,E402
