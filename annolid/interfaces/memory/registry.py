"""Compatibility alias for ``annolid.services.memory.registry``."""

import sys

from annolid.services.memory import registry as _registry

sys.modules[__name__] = _registry
