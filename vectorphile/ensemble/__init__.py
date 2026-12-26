"""vectorphile.ensemble: Ensembles: forests, boosting, bagging, AdaBoost, voting and stacking (scikit-learn compatible).

The implementations live in vectorphile.ml.ensemble_extra, vectorphile.ml.hgb, vectorphile.ml.forest; names only the earlier pure-Python
module had are kept from vectorphile.ensemble._legacy.
"""
# vectorphile namespace
from vectorphile.ensemble._legacy import *  # noqa: F401,F403
from vectorphile.ml.ensemble_extra import *  # noqa: F401,F403,E402
from vectorphile.ml.hgb import *  # noqa: F401,F403,E402
from vectorphile.ml.forest import *  # noqa: F401,F403,E402
