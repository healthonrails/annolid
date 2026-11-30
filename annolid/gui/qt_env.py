"""Compatibility alias for ``annolid.infrastructure.qt_env``."""

import sys

from annolid.infrastructure import qt_env as _qt_env

sys.modules[__name__] = _qt_env
