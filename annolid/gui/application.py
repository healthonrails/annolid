from typing import Optional, Sequence

from annolid.infrastructure.runtime import configure_qt_runtime


def create_qapp(argv: Optional[Sequence[str]] = None):
    """Create (or return) the singleton QApplication instance after Qt runtime setup."""
    configure_qt_runtime()
    from qtpy import QtWidgets

    existing_app = QtWidgets.QApplication.instance()
    if existing_app is not None:
        return existing_app
    return QtWidgets.QApplication(list(argv) if argv is not None else None)
