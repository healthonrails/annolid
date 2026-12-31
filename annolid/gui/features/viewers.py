"""Viewer stack and related manager setup for main window."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

from qtpy.QtCore import Qt
from qtpy import QtWidgets

from annolid.gui.features.container import GuiFeatureDeps

if TYPE_CHECKING:
    from annolid.gui.widgets.depth_manager import DepthManager
    from annolid.gui.widgets.tiled_image_view import TiledImageView
    from annolid.gui.widgets.optical_flow_manager import OpticalFlowManager
    from annolid.gui.widgets.pdf_manager import PdfManager
    from annolid.gui.widgets.realtime_manager import RealtimeManager
    from annolid.gui.widgets.sam2_manager import Sam2Manager
    from annolid.gui.widgets.sam3_manager import Sam3Manager
    from annolid.gui.widgets.sam3d_manager import Sam3DManager
    from annolid.gui.widgets.threejs_manager import ThreeJsManager
    from annolid.gui.widgets.web_manager import WebManager


@dataclass(frozen=True)
class ViewersFeatureState:
    viewer_stack: QtWidgets.QStackedWidget
    main_scroll_area: QtWidgets.QScrollArea
    large_image_view: TiledImageView
    pdf_manager: Optional[PdfManager]
    web_manager: Optional[WebManager]
    threejs_manager: Optional[ThreeJsManager]
    depth_manager: Optional[DepthManager]
    optical_flow_manager: OpticalFlowManager
    sam3d_manager: Optional[Sam3DManager]
    sam2_manager: Sam2Manager
    sam3_manager: Sam3Manager
    realtime_manager: Optional[RealtimeManager]
    ai_chat_manager: object


class _LazyAIChatManager:
    """Stable ai_chat_manager facade that instantiates the heavy manager on demand."""

    def __init__(self, window) -> None:
        self._window = window
        self._manager = None

    def _resolve(self):
        if self._manager is None:
            from annolid.gui.widgets.ai_chat_manager import AIChatManager

            self._manager = AIChatManager(self._window)
        return self._manager

    def initialize_annolid_bot(self, *args, **kwargs):
        return self._resolve().initialize_annolid_bot(*args, **kwargs)

    def show_chat_dock(self, *args, **kwargs):
        return self._resolve().show_chat_dock(*args, **kwargs)

    def cleanup(self):
        if self._manager is None:
            return None
        return self._manager.cleanup()

    @property
    def ai_chat_widget(self):
        if self._manager is None:
            return None
        return getattr(self._manager, "ai_chat_widget", None)

    @property
    def ai_chat_dock(self):
        if self._manager is None:
            return None
        return getattr(self._manager, "ai_chat_dock", None)

    @property
    def _task_scheduler(self):
        if self._manager is None:
            return None
        return getattr(self._manager, "_task_scheduler", None)

    @property
    def _cron_service(self):
        if self._manager is None:
            return None
        return getattr(self._manager, "_cron_service", None)

    def __getattr__(self, name: str):
        if self._manager is None:
            raise AttributeError(name)
        return getattr(self._manager, name)


class _LazySam2Manager:
    """SAM2 manager facade that keeps SAM2 setup off the GUI startup path."""

    def __init__(self, window) -> None:
        self._window = window
        self._manager = None

    def _resolve(self):
        if self._manager is None:
            from annolid.gui.widgets.sam2_manager import Sam2Manager

            self._manager = Sam2Manager(self._window)
        return self._manager

    @staticmethod
    def is_sam2_model(identifier: str, weight: str) -> bool:
        from annolid.segmentation.SAM.common import is_sam2_model

        return is_sam2_model(identifier, weight)

    def build_video_processor(self, *args, **kwargs):
        return self._resolve().build_video_processor(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._resolve(), name)


class _LazySam3Manager:
    """SAM3 manager facade that loads SAM3 support only on first use."""

    def __init__(self, window) -> None:
        self._window = window
        self._manager = None

    def _resolve(self):
        if self._manager is None:
            from annolid.gui.widgets.sam3_manager import Sam3Manager

            self._manager = Sam3Manager(self._window)
        return self._manager

    @staticmethod
    def is_sam3_model(identifier: str, weight: str) -> bool:
        from annolid.segmentation.SAM.common import is_sam3_model

        return is_sam3_model(identifier, weight)

    def close_session(self):
        if self._manager is None:
            return None
        return self._manager.close_session()

    @property
    def sam3_session(self):
        if self._manager is None:
            return None
        return getattr(self._manager, "sam3_session", None)

    def build_video_processor(self, *args, **kwargs):
        return self._resolve().build_video_processor(*args, **kwargs)

    def dialog_defaults(self, *args, **kwargs):
        return self._resolve().dialog_defaults(*args, **kwargs)

    def apply_dialog_results(self, *args, **kwargs):
        return self._resolve().apply_dialog_results(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._resolve(), name)


def ensure_pdf_manager(window):
    from annolid.gui.runtime_installer import ensure_gui_capability
    from annolid.gui.widgets.pdf_web_bridge import _ensure_webengine_loaded

    parent = window if isinstance(window, QtWidgets.QWidget) else None
    if not _ensure_webengine_loaded():
        if ensure_gui_capability(
            parent, "webengine", feature_title="Embedded PDF Viewer"
        ):
            _ensure_webengine_loaded()
    manager = getattr(window, "pdf_manager", None)
    if manager is None:
        from annolid.gui.widgets.pdf_manager import PdfManager

        manager = PdfManager(window, window._viewer_stack)
        window.pdf_manager = manager
    return manager


def ensure_web_manager(window):
    from annolid.gui.runtime_installer import ensure_gui_capability
    from annolid.gui.widgets.web_manager import WebManager
    from annolid.gui.widgets.web_viewer import _ensure_webengine_loaded

    parent = window if isinstance(window, QtWidgets.QWidget) else None
    if not _ensure_webengine_loaded():
        if ensure_gui_capability(
            parent, "webengine", feature_title="Embedded Web Viewer"
        ):
            _ensure_webengine_loaded()
    manager = getattr(window, "web_manager", None)
    if manager is None:
        manager = WebManager(window, window._viewer_stack)
        window.web_manager = manager
    return manager


def ensure_threejs_manager(window):
    from annolid.gui.runtime_installer import ensure_gui_capability
    from annolid.gui.widgets.threejs_manager import ThreeJsManager
    from annolid.gui.widgets.threejs_viewer import _ensure_webengine_loaded

    parent = window if isinstance(window, QtWidgets.QWidget) else None
    if not _ensure_webengine_loaded():
        if ensure_gui_capability(
            parent, "webengine", feature_title="Three.js 3D Viewer"
        ):
            _ensure_webengine_loaded()
    manager = getattr(window, "threejs_manager", None)
    if manager is None:
        manager = ThreeJsManager(window, window._viewer_stack)
        window.threejs_manager = manager
    return manager


def ensure_depth_manager(window):
    manager = getattr(window, "depth_manager", None)
    if manager is not None:
        return manager
    from annolid.gui.widgets.depth_manager import DepthManager

    manager = DepthManager(window)
    window.depth_manager = manager
    return manager


def ensure_sam3d_manager(window):
    manager = getattr(window, "sam3d_manager", None)
    if manager is not None:
        return manager
    from annolid.gui.widgets.sam3d_manager import Sam3DManager

    manager = Sam3DManager(window)
    window.sam3d_manager = manager
    return manager


def ensure_realtime_manager(window):
    manager = getattr(window, "realtime_manager", None)
    if manager is not None:
        return manager
    from annolid.gui.widgets.realtime_manager import RealtimeManager

    manager = RealtimeManager(window)
    window.realtime_manager = manager
    return manager


def ensure_ai_chat_manager(window):
    manager = getattr(window, "ai_chat_manager", None)
    if manager is not None:
        return manager
    from annolid.gui.widgets.ai_chat_manager import AIChatManager

    manager = AIChatManager(window)
    window.ai_chat_manager = manager
    return manager


def setup_viewers_feature(deps: GuiFeatureDeps) -> ViewersFeatureState:
    """Create the canvas viewer stack and viewer managers."""
    from annolid.gui.widgets.tiled_image_view import TiledImageView
    from annolid.gui.widgets.optical_flow_manager import OpticalFlowManager

    window = deps.window
    window._viewer_stack = QtWidgets.QStackedWidget()
    window._viewer_stack.setContentsMargins(0, 0, 0, 0)
    window._viewer_stack.addWidget(window.canvas)
    window.large_image_view = TiledImageView(window)
    window.large_image_view.set_host_window(window)
    window._viewer_stack.addWidget(window.large_image_view)

    # Keep heavy managers lazy so app startup remains responsive.
    window.pdf_manager = None
    window.web_manager = None
    window.threejs_manager = None
    window.depth_manager = None
    window.optical_flow_manager = OpticalFlowManager(window)
    window.sam3d_manager = None
    window.sam2_manager = _LazySam2Manager(window)
    window.sam3_manager = _LazySam3Manager(window)
    window.realtime_manager = None
    window.ai_chat_manager = _LazyAIChatManager(window)

    scroll_area = QtWidgets.QScrollArea()
    scroll_area.setWidget(window._viewer_stack)
    scroll_area.setWidgetResizable(True)
    scroll_area.setAlignment(Qt.AlignCenter)

    def _repaint_behavior_overlay_on_scroll(_value: int) -> None:
        canvas = getattr(window, "canvas", None)
        if canvas is not None and callable(getattr(canvas, "hasBehaviorOverlay", None)):
            if canvas.hasBehaviorOverlay():
                canvas.update()

    scroll_area.horizontalScrollBar().valueChanged.connect(
        _repaint_behavior_overlay_on_scroll
    )
    scroll_area.verticalScrollBar().valueChanged.connect(
        _repaint_behavior_overlay_on_scroll
    )
    window.scrollBars = {
        Qt.Vertical: scroll_area.verticalScrollBar(),
        Qt.Horizontal: scroll_area.horizontalScrollBar(),
    }
    window._main_scroll_area = scroll_area
    return ViewersFeatureState(
        viewer_stack=window._viewer_stack,
        main_scroll_area=window._main_scroll_area,
        large_image_view=window.large_image_view,
        pdf_manager=window.pdf_manager,
        web_manager=window.web_manager,
        threejs_manager=window.threejs_manager,
        depth_manager=window.depth_manager,
        optical_flow_manager=window.optical_flow_manager,
        sam3d_manager=window.sam3d_manager,
        sam2_manager=window.sam2_manager,
        sam3_manager=window.sam3_manager,
        realtime_manager=window.realtime_manager,
        ai_chat_manager=window.ai_chat_manager,
    )
