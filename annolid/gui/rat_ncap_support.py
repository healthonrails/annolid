"""Compatibility alias for ``annolid.simulation.rat_ncap_support``."""

import sys

from annolid.simulation import rat_ncap_support as _rat_ncap_support

sys.modules[__name__] = _rat_ncap_support
