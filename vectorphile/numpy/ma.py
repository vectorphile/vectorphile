"""numpy.ma lives in vectorphile.ma; importing this name gives that same module."""
import sys

import vectorphile.ma as _ma

sys.modules[__name__] = _ma
