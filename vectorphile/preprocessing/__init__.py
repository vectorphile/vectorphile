"""vectorphile.preprocessing: Data preprocessing (scikit-learn compatible).

The implementations live in vectorphile.ml.preprocessing, vectorphile.ml.impute; names only the earlier pure-Python
module had are kept from vectorphile.preprocessing._legacy.
"""
# vectorphile namespace
from vectorphile.preprocessing._legacy import *  # noqa: F401,F403
from vectorphile.ml.preprocessing import *  # noqa: F401,F403,E402
from vectorphile.ml.impute import *  # noqa: F401,F403,E402
