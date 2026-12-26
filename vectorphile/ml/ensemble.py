"""Random forests and gradient boosting, on vectorphile's native tree engines."""
import math
import random as _random
from typing import Optional

from vectorphile.ml.tree import DecisionTreeClassifier, DecisionTreeRegressor
from vectorphile.ml.forest import RandomForestClassifier, RandomForestRegressor  # noqa: F401  (native forests)


from vectorphile.ml.hgb import (  # noqa: F401,E402  (native histogram boosting)
    GradientBoostingClassifier, GradientBoostingRegressor,
    HistGradientBoostingClassifier, HistGradientBoostingRegressor,
)
