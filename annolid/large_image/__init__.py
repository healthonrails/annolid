"""Deprecated compatibility shim namespace for large-image modules.

All internal runtime imports have been migrated to the canonical modules:
- ``annolid.io.large_image`` (backends, probing, caching, tiling)
- ``annolid.gui.large_image_document`` (document/selection/viewport models)
- ``annolid.gui.viewer_layers`` (tiled viewer layers)
- ``annolid.gui.widgets.large_image_status_overlay`` (status overlay widget)

This package is retained solely for backward-compatible external imports and
will be removed in a future major release.
"""

from annolid.gui.large_image_document import (
    LargeImageDocument as LargeImageDocument,
    LargeImageSelectionState as LargeImageSelectionState,
    LargeImageViewport as LargeImageViewport,
)
from annolid.gui.viewer_layers import *  # noqa: F403
from annolid.io.large_image import *  # noqa: F403
