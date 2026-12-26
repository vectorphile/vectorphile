"""vectorphile.pipeline: Pipelines, column transformers and model search (scikit-learn compatible).

The implementations live in vectorphile.ml.pipeline, vectorphile.ml.compose, vectorphile.ml.model_selection; names only the earlier pure-Python
module had are kept from vectorphile.pipeline._legacy.
"""
# vectorphile namespace
from vectorphile.pipeline._legacy import *  # noqa: F401,F403
from vectorphile.ml.pipeline import *  # noqa: F401,F403,E402
from vectorphile.ml.compose import *  # noqa: F401,F403,E402
from vectorphile.ml.model_selection import *  # noqa: F401,F403,E402
