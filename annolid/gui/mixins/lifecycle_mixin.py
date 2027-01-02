from __future__ import annotations

import atexit
import logging
import time
from qtpy import QtCore

from annolid.utils.logger import logger


def _iter_effective_handlers(log: logging.Logger):
    cur: logging.Logger | None = log
    while cur is not None:
        yield from cur.handlers
        if not cur.propagate:
            break
        cur = cur.parent  # type: ignore[assignment]


def _has_closed_stream_handler(log: logging.Logger) -> bool:
    for handler in _iter_effective_handlers(log):
        stream = getattr(handler, "stream", None)
        if stream is not None and bool(getattr(stream, "closed", False)):
            return True
    return False


def _safe_info(message: str, *args) -> None:
    """Best-effort logging that tolerates interpreter/shutdown stream teardown."""
    if _has_closed_stream_handler(logger):
        return
    try:
        logger.info(message, *args)
    except (ValueError, RuntimeError):
        # Logging handlers/streams may already be closed during late shutdown.
        return


class LifecycleMixin:
    """App lifecycle and teardown helpers."""

    def _ensure_cleanup_once(self) -> bool:
        if bool(getattr(self, "_cleanup_done", False)):
            return False
        self._cleanup_done = True
        return True

    def _stop_frame_loader(self):
        """Tear down the frame loader safely from its owning thread."""
        loader = getattr(self, "frame_loader", None)
        if loader is None:
            return
        stop_start = time.perf_counter()

        old_loader = loader
        try:
            target_thread = old_loader.thread()
            current_thread = QtCore.QThread.currentThread()
            if target_thread is None or not target_thread.isRunning():
                if target_thread is not current_thread:
                    try:
                        old_loader.moveToThread(current_thread)
                    except RuntimeError:
                        logger.debug(
                            "Unable to move frame loader to current thread during shutdown.",
                            exc_info=True,
                        )
                old_loader.shutdown()
            elif target_thread is current_thread:
                old_loader.shutdown()
            else:
                request_stop = getattr(old_loader, "request_stop", None)
                if callable(request_stop):
                    request_stop()
                QtCore.QMetaObject.invokeMethod(
                    old_loader,
                    "shutdown",
                    QtCore.Qt.BlockingQueuedConnection,
                )
        except RuntimeError:
            logger.debug("Frame loader already cleaned up.", exc_info=True)
        finally:
            if self.frame_loader is old_loader:
                self.frame_loader = None
            elapsed_ms = (time.perf_counter() - stop_start) * 1000.0
            _safe_info("Frame loader stop completed in %.1fms.", elapsed_ms)

    def clean_up(self):
        if not self._ensure_cleanup_once():
            return

        atexit_cb = getattr(self, "_atexit_cleanup_callback", None)
        if callable(atexit_cb):
            try:
                atexit.unregister(atexit_cb)
            except (RuntimeError, TypeError, ValueError):
                logger.debug(
                    "Failed unregistering atexit cleanup callback",
                    exc_info=True,
                )
        find_children = getattr(self, "findChildren", None)
        if callable(find_children):
            try:
                for timer in find_children(QtCore.QTimer):
                    timer.stop()
            except RuntimeError:
                pass

        def quit_and_wait(thread, message):
            if thread is not None:
                try:
                    thread.quit()
                    try:
                        exited = thread.wait(5000)
                    except TypeError:
                        exited = thread.wait()
                    if exited is False:
                        logger.warning(
                            "%s (timed out waiting 5s for thread exit)", message
                        )
                except RuntimeError:
                    logger.info(message)

        cancel_open_sidecars = getattr(self, "_cancel_video_open_sidecar_worker", None)
        if callable(cancel_open_sidecars):
            try:
                cancel_open_sidecars()
            except (AttributeError, RuntimeError, TypeError) as exc:
                logger.debug(
                    "Failed stopping video-open sidecar worker during cleanup: %s",
                    exc,
                )

        cancel_seek_proxy = getattr(self, "_cancel_seek_proxy_worker", None)
        if callable(cancel_seek_proxy):
            try:
                cancel_seek_proxy()
            except (AttributeError, RuntimeError, TypeError) as exc:
                logger.debug(
                    "Failed stopping seek-proxy worker during cleanup: %s",
                    exc,
                )

        tracking_data_ctrl = getattr(self, "tracking_data_controller", None)
        if tracking_data_ctrl is not None:
            try:
                tracking_data_ctrl.shutdown()
            except (AttributeError, RuntimeError, TypeError) as exc:
                logger.debug(
                    "Failed stopping tracking sidecar worker during cleanup: %s", exc
                )

        tracking_job_ctrl = getattr(self, "tracking_controller", None)
        if tracking_job_ctrl is not None:
            for worker_attr in ("_active_worker", "_track_all_worker"):
                worker = getattr(tracking_job_ctrl, worker_attr, None)
                if worker is None:
                    continue
                try:
                    if callable(getattr(worker, "stop", None)):
                        worker.stop()
                    if (
                        callable(getattr(worker, "isRunning", None))
                        and worker.isRunning()
                    ):
                        if callable(getattr(worker, "wait", None)):
                            worker.wait(3000)
                except (AttributeError, RuntimeError, TypeError) as exc:
                    logger.debug(
                        "Failed stopping %s during cleanup: %s", worker_attr, exc
                    )

        dino_controller = getattr(self, "dino_controller", None)
        if dino_controller is not None and callable(
            getattr(dino_controller, "close", None)
        ):
            try:
                dino_controller.close()
            except (AttributeError, RuntimeError, TypeError) as exc:
                logger.debug(
                    "Failed stopping DINO background workers during cleanup: %s", exc
                )

        bg_tasks = getattr(self, "_background_task_manager", None)
        if bg_tasks is not None and callable(getattr(bg_tasks, "shutdown", None)):
            try:
                bg_tasks.shutdown(wait_ms=1000)
            except (AttributeError, RuntimeError, TypeError) as exc:
                logger.debug(
                    "Failed stopping background task manager during cleanup: %s", exc
                )

        release_audio_loader = getattr(self, "_release_audio_loader", None)
        if callable(release_audio_loader):
            try:
                release_audio_loader()
            except (AttributeError, RuntimeError, TypeError) as exc:
                logger.debug("Failed releasing audio loader during cleanup: %s", exc)

        boris_sync = getattr(self, "boris_sync_widget", None)
        if boris_sync is not None and hasattr(boris_sync, "shutdown"):
            try:
                boris_sync.shutdown()
            except (AttributeError, RuntimeError, TypeError) as exc:
                logger.debug(
                    "Failed releasing synchronized media readers during cleanup: %s",
                    exc,
                )

        self._stop_frame_loader()
        stop_csv_worker = getattr(self, "_stop_csv_worker", None)
        if callable(stop_csv_worker):
            try:
                stop_csv_worker()
            except (AttributeError, RuntimeError, TypeError) as exc:
                logger.debug("Failed stopping CSV worker during cleanup: %s", exc)
        cancel_dir_scan = getattr(self, "_cancel_import_dir_scan", None)
        if callable(cancel_dir_scan):
            try:
                cancel_dir_scan()
            except (AttributeError, RuntimeError, TypeError) as exc:
                logger.debug(
                    "Failed stopping directory scan worker during cleanup: %s", exc
                )
        if hasattr(self, "realtime_manager") and self.realtime_manager:
            try:
                self.realtime_manager.stop_realtime_inference()
            except (AttributeError, RuntimeError, TypeError) as exc:
                logger.debug(
                    "Failed stopping realtime inference during cleanup: %s", exc
                )
        cancel_large_img = getattr(self, "_cancelLargeImageOptimization", None)
        if callable(cancel_large_img):
            try:
                cancel_large_img(wait_ms=200)
            except (AttributeError, RuntimeError, TypeError) as exc:
                logger.debug(
                    "Failed cancelling large-image optimization during cleanup: %s",
                    exc,
                )
        large_view = getattr(self, "large_image_view", None)
        if large_view is not None:
            shutdown_fn = getattr(large_view, "shutdown", None)
            if callable(shutdown_fn):
                try:
                    shutdown_fn()
                except Exception as exc:
                    logger.debug(
                        "Failed shutting down large_image_view during cleanup: %s",
                        exc,
                    )
            overlay_backends = []
            label_backend_fn = getattr(large_view, "label_layer_backend", None)
            if callable(label_backend_fn):
                try:
                    lbl_b = label_backend_fn()
                    if lbl_b is not None:
                        overlay_backends.append(lbl_b)
                except Exception as exc:
                    logger.debug(
                        "Failed reading label layer backend on cleanup: %s", exc
                    )
            for runtime in list(
                (getattr(large_view, "_raster_overlay_layers", None) or {}).values()
            ):
                ov_b = getattr(runtime, "backend", None)
                if ov_b is not None:
                    overlay_backends.append(ov_b)
            for ov_b in overlay_backends:
                close_fn = getattr(ov_b, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except Exception as exc:
                        logger.debug(
                            "Failed closing overlay backend during cleanup: %s", exc
                        )
        large_backend = getattr(self, "large_image_backend", None)
        if large_backend is not None:
            self.large_image_backend = None
            close_fn = getattr(large_backend, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception as exc:
                    logger.debug(
                        "Failed closing large_image_backend during cleanup: %s", exc
                    )
        cancel_agent = getattr(self, "_cancel_agent_analysis", None)
        if callable(cancel_agent):
            try:
                cancel_agent(wait_ms=200)
            except (AttributeError, RuntimeError, TypeError) as exc:
                logger.debug(
                    "Failed cancelling agent analysis during cleanup: %s",
                    exc,
                )
        quit_and_wait(getattr(self, "frame_worker", None), "Thank you!")
        quit_and_wait(getattr(self, "seg_train_thread", None), "See you next time!")
        startup_update_worker = getattr(self, "_startup_update_worker", None)
        if startup_update_worker is not None:
            try:
                if startup_update_worker.isRunning():
                    startup_update_worker.wait(2000)
            except RuntimeError:
                pass
        pred_worker = getattr(self, "pred_worker", None)
        if pred_worker is not None:
            stop_fn = getattr(pred_worker, "request_stop", None)
            if callable(stop_fn):
                try:
                    stop_fn()
                except (AttributeError, RuntimeError, TypeError) as exc:
                    logger.debug(
                        "Failed requesting prediction worker stop during cleanup: %s",
                        exc,
                    )
        if getattr(self, "seg_pred_thread", None) is not None:
            req_interrupt = getattr(self.seg_pred_thread, "requestInterruption", None)
            if callable(req_interrupt):
                try:
                    req_interrupt()
                except RuntimeError:
                    pass
        quit_and_wait(getattr(self, "seg_pred_thread", None), "Bye!")
        if hasattr(self, "yolo_training_manager") and self.yolo_training_manager:
            self.yolo_training_manager.cleanup()
        if (
            hasattr(self, "dino_kpseg_training_manager")
            and self.dino_kpseg_training_manager
        ):
            self.dino_kpseg_training_manager.cleanup()
        if hasattr(self, "ai_chat_manager") and self.ai_chat_manager:
            try:
                self.ai_chat_manager.cleanup()
            except (AttributeError, RuntimeError, TypeError) as exc:
                logger.debug("Failed cleaning up AI chat manager: %s", exc)
        export_ctrl = getattr(self, "_export_workflow_controller", None)
        if export_ctrl is not None and callable(getattr(export_ctrl, "cleanup", None)):
            try:
                export_ctrl.cleanup()
            except (AttributeError, RuntimeError, TypeError) as exc:
                logger.debug("Failed cleaning up export workflow controller: %s", exc)
        sim_ctrl = getattr(self, "_simulation_viewer_controller", None)
        if sim_ctrl is not None and callable(getattr(sim_ctrl, "shutdown", None)):
            try:
                sim_ctrl.shutdown()
            except (AttributeError, RuntimeError, TypeError) as exc:
                logger.debug(
                    "Failed shutting down simulation viewer controller during cleanup: %s",
                    exc,
                )
        elif sim_ctrl is not None and callable(
            getattr(sim_ctrl, "_teardown_live_flybody_process", None)
        ):
            try:
                sim_ctrl._teardown_live_flybody_process(announce=False)
            except (AttributeError, RuntimeError, TypeError) as exc:
                logger.debug(
                    "Failed stopping live FlyBody process during cleanup: %s", exc
                )
        elif getattr(self, "_flybody_live_process", None) is not None:
            stop_flybody = getattr(self, "_stop_live_flybody_example", None)
            if callable(stop_flybody):
                try:
                    stop_flybody()
                except (AttributeError, RuntimeError, TypeError) as exc:
                    logger.debug(
                        "Failed stopping live FlyBody example during cleanup: %s", exc
                    )
        closed_dialog_ids: set[int] = set()
        for dialog_attr in (
            "_training_dashboard_dialog",
            "_analysis_studio_dialog",
            "_annotation_diff_dialog",
            "_annotation_storage_tools_dialog",
            *[
                attr
                for attr in list(getattr(self, "__dict__", {}).keys())
                if attr.endswith("_dialog")
            ],
        ):
            try:
                dialog = getattr(self, dialog_attr, None)
                if dialog is not None and id(dialog) not in closed_dialog_ids:
                    closed_dialog_ids.add(id(dialog))
                    if callable(getattr(dialog, "close", None)):
                        dialog.close()
            except (AttributeError, RuntimeError, TypeError) as exc:
                logger.debug("Failed closing %s during cleanup: %s", dialog_attr, exc)
        self._active_diff_ghost_overlay = None
        try:
            from annolid.gui.tensorboard import stop_tensorboard

            stop_tensorboard()
        except (ImportError, AttributeError, RuntimeError, TypeError) as exc:
            logger.debug("Failed stopping tensorboard during cleanup: %s", exc)
        for manager_attr, viewer_attr in (
            ("pdf_manager", "pdf_viewer"),
            ("web_manager", "web_viewer"),
            ("threejs_manager", "threejs_viewer"),
        ):
            manager = getattr(self, manager_attr, None)
            if manager is None:
                continue
            shutdown_fn = getattr(manager, "shutdown", None)
            if callable(shutdown_fn):
                try:
                    shutdown_fn()
                    continue
                except (AttributeError, RuntimeError, TypeError) as exc:
                    logger.debug(
                        "Failed shutting down %s during cleanup: %s",
                        manager_attr,
                        exc,
                    )
            viewer = getattr(manager, viewer_attr, None)
            if viewer is not None:
                try:
                    viewer.close()
                except (AttributeError, RuntimeError, TypeError) as exc:
                    logger.debug(
                        "Failed closing %s.%s during cleanup: %s",
                        manager_attr,
                        viewer_attr,
                        exc,
                    )
        try:
            from annolid.utils.audio_playback import stop_audio_playback

            stop_audio_playback()
        except Exception as exc:
            logger.debug("Failed stopping audio playback during cleanup: %s", exc)
        screenshot_widget = getattr(self, "canvas_screenshot_widget", None)
        if screenshot_widget is not None:
            try:
                if screenshot_widget.parent() is None:
                    screenshot_widget.close()
                    screenshot_widget.deleteLater()
            except RuntimeError:
                pass
