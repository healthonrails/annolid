"""Backward-compatible re-export of shared Google OAuth/ADC helpers.

Canonical implementation lives in :mod:`annolid.infrastructure.google_auth` so
non-agent layers (such as :mod:`annolid.colab` and GUI dialogs) can use shared
Google OAuth helpers without importing :mod:`annolid.core.agent`.
"""

from __future__ import annotations

from annolid.infrastructure.google_auth import (
    _ADC_CREDENTIALS_LOCK,
    GoogleOAuthHelper,
)

__all__ = ["GoogleOAuthHelper", "_ADC_CREDENTIALS_LOCK"]
