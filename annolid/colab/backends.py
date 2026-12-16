"""Google Colab execution backends (CLI, REST API, and Drive notebook).

Each backend implementation lives in its own focused module
(``cli_backend.py``, ``api_backend.py``, ``notebook_backend.py``) and is
re-exported here for full backward compatibility.
"""

from __future__ import annotations

# Kept bound on this facade so callers/tests monkeypatching stdlib hooks on
# ``annolid.colab.backends`` continue to work identically across backends.
import subprocess  # noqa: F401
import time  # noqa: F401
import urllib.request  # noqa: F401

from .api_backend import (
    COLAB_API_BASE as COLAB_API_BASE,
    ColabApiBackend as ColabApiBackend,
)
from .cli_backend import (
    ColabCliBackend as ColabCliBackend,
    LogCallback as LogCallback,
    _emit_log as _emit_log,
)
from .notebook_backend import (
    ColabDriveNotebookBackend as ColabDriveNotebookBackend,
)

__all__ = [
    "COLAB_API_BASE",
    "ColabApiBackend",
    "ColabCliBackend",
    "ColabDriveNotebookBackend",
    "LogCallback",
    "_emit_log",
]
