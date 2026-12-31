from __future__ import annotations


class ImageEditingError(RuntimeError):
    """Base exception for image editing failures."""


class InvalidRequestError(ImageEditingError):
    """Raised when an ImageEditRequest is inconsistent or missing required data."""


class BackendNotAvailableError(ImageEditingError):
    """Raised when required DreamLite2 runtime dependencies are unavailable."""


class EditCancelledError(ImageEditingError):
    """Raised when a DreamLite2 generation or edit run is cooperatively cancelled."""
