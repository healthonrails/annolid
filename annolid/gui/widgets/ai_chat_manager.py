from __future__ import annotations

import asyncio
import importlib
import importlib.util
import threading
from annolid.utils.logger import logger
from typing import Any, Optional

from qtpy import QtCore, QtWidgets
from annolid.gui.qt_threads import safe_single_shot

from annolid.infrastructure.agent_config import load_agent_config as load_config
from annolid.infrastructure.agent_workspace import get_agent_workspace_path
from annolid.services.chat_bus import InboundMessage, MessageBus
from annolid.services.chat_dreaming import run_chat_dream_run_for_workspace
from annolid.services.chat_manager_runtime import (
    AgentBusService,
    AgentLoop,
    AgentSessionManager,
    ChannelManager,
    CronJob,
    CronPayload,
    CronSchedule,
    CronService,
    FunctionToolRegistry,
    PersistentSessionStore,
    ScheduledTask,
    TaskScheduler,
    WhatsAppChannel,
    WhatsAppPythonBridge,
    WhatsAppWebhookServer,
    build_tool_permission_context,
    default_cron_store_path,
    register_nanobot_style_tools,
    resolve_allowed_tools,
)
from annolid.gui.widgets.ai_chat_widget import AIChatWidget
from annolid.gui.widgets.ai_chat_zulip import missing_zulip_config_fields


def _missing_whatsapp_python_bridge_deps() -> list[str]:
    """Return missing optional dependencies required by embedded WhatsApp bridge."""
    missing: list[str] = []
    if importlib.util.find_spec("websockets") is None:
        missing.append("websockets")
        return missing
    try:
        websockets = importlib.import_module("websockets")
        version = str(getattr(websockets, "__version__", "") or "").strip()
        major_text = version.split(".", 1)[0]
        major = int(major_text)
        if major < 12:
            missing.append(f"websockets>=12 (detected {version or 'unknown'})")
    except Exception:
        missing.append("websockets>=12")
    return missing


def _resolve_zulip_background_runtime(
    zulip_config: dict,
) -> tuple[bool, list[str]]:
    missing = missing_zulip_config_fields(zulip_config)
    enabled = bool(zulip_config.get("enabled", False))
    return enabled and not bool(missing), missing


async def _execute_cron_job_payload(
    job: CronJob,
    *,
    tools: FunctionToolRegistry | None,
    background_bus: Optional[MessageBus],
    dream_workspace: Optional[str] = None,
    dream_max_batch_entries: int = 50,
    dream_initialize_cursor_to_end: bool = True,
) -> Optional[str]:
    if str(job.payload.kind or "") == "send_email":
        if tools is None:
            return "Error: tool registry unavailable"
        email_to = str(job.payload.email_to or "").strip()
        email_content = str(job.payload.email_content or "").strip()
        if not email_to or not email_content:
            return "Error: scheduled email payload is missing recipient or content"
        return await tools.execute(
            "email",
            {
                "to": email_to,
                "subject": str(job.payload.email_subject or "").strip()
                or "Scheduled message from Annolid Bot",
                "content": email_content,
                "attachment_paths": list(job.payload.attachment_paths or []),
            },
        )
    if str(job.payload.kind or "") == "dream_run":
        workspace_text = str(dream_workspace or "").strip()
        if not workspace_text:
            return "Error: dream workspace unavailable"
        return run_chat_dream_run_for_workspace(
            workspace=workspace_text,
            max_batch_entries=max(1, int(dream_max_batch_entries)),
            initialize_cursor_to_end=bool(dream_initialize_cursor_to_end),
        )
    if background_bus is None:
        return "Error: background bus unavailable"
    channel = str(job.payload.channel or "cli")
    chat_id = str(job.payload.to or "direct")
    msg = str(job.payload.message or "").strip()
    if msg:
        await background_bus.publish_inbound(
            InboundMessage(
                channel=channel,
                sender_id="cron_scheduler",
                chat_id=chat_id,
                content=msg,
                metadata={
                    "cron_job_id": str(job.id),
                    "cron_job_name": str(job.name or ""),
                    "cron_schedule_kind": str(job.schedule.kind or ""),
                    "cron_next_run_at_ms": job.state.next_run_at_ms,
                },
            )
        )
    return "Inbound generated"


def _sync_dream_cron_job(
    *,
    cron_service: CronService,
    enabled: bool,
    interval_hours: int,
    channel: str = "gui",
    chat_id: str = "annolid_bot",
) -> Optional[str]:
    jobs = cron_service.list_jobs(include_disabled=True)
    dream_jobs = [
        job
        for job in jobs
        if str(job.payload.kind or "") == "dream_run"
        or str(job.name or "").strip().lower() == "dream"
    ]
    if not enabled:
        for job in dream_jobs:
            if bool(job.enabled):
                cron_service.enable_job(job.id, enabled=False)
        return None

    every_ms = max(1, int(interval_hours)) * 3600 * 1000
    if dream_jobs:
        first = dream_jobs[0]
        current_every_ms = getattr(getattr(first, "schedule", None), "every_ms", None)
        if current_every_ms != every_ms and hasattr(cron_service, "remove_job"):
            cron_service.remove_job(first.id)
        else:
            if not bool(first.enabled):
                cron_service.enable_job(first.id, enabled=True)
            return str(first.id)

    job = cron_service.add_job(
        name="dream",
        schedule=CronSchedule(kind="every", every_ms=every_ms),
        payload=CronPayload(
            kind="dream_run",
            message="dream",
            deliver=False,
            channel=channel,
            to=chat_id,
        ),
    )
    return str(job.id)


class AIChatManager(QtCore.QObject):
    """Manage the dedicated right-side Annolid Bot dock."""

    def __init__(self, window) -> None:
        super().__init__(window)
        self.window = window
        self.ai_chat_dock: Optional[QtWidgets.QDockWidget] = None
        self.ai_chat_widget: Optional[AIChatWidget] = None
        self._background_bus: Optional[MessageBus] = None
        self._channel_manager: Optional[ChannelManager] = None
        self._bus_service: Optional[AgentBusService] = None
        self._background_thread: Optional[threading.Thread] = None
        self._background_loop: Optional[asyncio.AbstractEventLoop] = None
        self._whatsapp_webhook_server: Optional[WhatsAppWebhookServer] = None
        self._whatsapp_python_bridge: Optional[WhatsAppPythonBridge] = None
        self._channel_start_task: Optional[asyncio.Task[None]] = None
        self._cron_service: Optional[CronService] = None
        self._task_scheduler: Optional[TaskScheduler] = None
        self._background_start_lock = threading.Lock()
        self._dock_added = False
        self._hid_unrelated_docks = False

    def _on_dock_visibility_changed(self, visible: bool) -> None:
        if not visible and self._hid_unrelated_docks:
            dock = self.ai_chat_dock
            if dock is not None and not dock.isHidden():
                return
            self._hid_unrelated_docks = False
            self.window.set_unrelated_docks_visible(True)

    def _ensure_dock(self) -> tuple[QtWidgets.QDockWidget, AIChatWidget]:
        if self.ai_chat_dock is not None and self.ai_chat_widget is not None:
            return self.ai_chat_dock, self.ai_chat_widget

        dock = QtWidgets.QDockWidget(self.window.tr("Annolid Bot"), self.window)
        dock.setObjectName("aiChatDock")
        dock.setFeatures(
            QtWidgets.QDockWidget.DockWidgetMovable
            | QtWidgets.QDockWidget.DockWidgetClosable
            | QtWidgets.QDockWidget.DockWidgetFloatable
        )
        widget = AIChatWidget(dock)
        widget.set_canvas(getattr(self.window, "canvas", None))
        widget.set_host_window(self.window)
        widget.set_default_visual_share_mode(attach_canvas=True, attach_window=False)

        dock.setWidget(widget)
        dock.setMinimumWidth(240)
        dock.visibilityChanged.connect(self._on_dock_visibility_changed)

        self.ai_chat_dock = dock
        self.ai_chat_widget = widget
        return dock, widget

    def show_chat_dock(
        self,
        *,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        hide_other_docks: bool = True,
    ) -> None:
        dock, widget = self._ensure_dock()
        if not self._dock_added:
            self.window.addDockWidget(QtCore.Qt.RightDockWidgetArea, dock)
            self._dock_added = True

        widget.set_canvas(getattr(self.window, "canvas", None))
        widget.set_host_window(self.window)
        image_path = getattr(self.window, "filename", None)
        if image_path:
            suffix = str(image_path).lower()
            if suffix.endswith(
                (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff")
            ):
                widget.set_image_path(image_path)
        if provider:
            widget.set_provider_and_model(provider, model or "")
        elif model:
            widget.set_provider_and_model(widget.selected_provider, model)

        if not dock.isVisible():
            if hide_other_docks:
                self._hid_unrelated_docks = True
                self.window.set_unrelated_docks_visible(False, exclude=[dock])
            dock.show()

        dock.raise_()
        try:
            target_chat_w = min(350, max(280, int(self.window.width() * 0.24)))
            self.window.resizeDocks([dock], [target_chat_w], QtCore.Qt.Horizontal)
        except (AttributeError, RuntimeError, TypeError, ValueError):
            logger.debug("Could not resize AI chat dock on show", exc_info=True)
        widget.prompt_text_edit.setFocus()

    def initialize_annolid_bot(self, *, start_visible: bool = True) -> None:
        """Start bot session resources when the app launches."""
        if start_visible:
            dock, widget = self._ensure_dock()
            if not self._dock_added:
                self.window.addDockWidget(QtCore.Qt.RightDockWidgetArea, dock)
                self._dock_added = True
            widget.set_canvas(getattr(self.window, "canvas", None))
            widget.set_host_window(self.window)
            if not dock.isVisible():
                self.show_chat_dock(hide_other_docks=False)
        else:
            # Keep startup responsive: defer heavy dock/widget creation until
            # user explicitly opens the chat panel.
            dock = getattr(self, "ai_chat_dock", None)
            if dock is not None:
                dock.hide()
                safe_single_shot(dock, 0, dock.hide)

        # Start background automation services (Email polling, etc.)
        self._start_background_services()

    def _start_background_services(self) -> None:
        """Initialize and start background messaging services in a separate thread."""
        with self._background_start_lock:
            existing = self._background_thread
            if existing is not None and existing.is_alive():
                return

            def _run_background_loop():
                # Create a new event loop for this thread
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                self._background_loop = loop

                async def _async_start():
                    try:
                        config = load_config()
                        whatsapp_enabled = bool(config.tools.whatsapp.enabled)
                        whatsapp_auto_start = bool(config.tools.whatsapp.auto_start)
                        whatsapp_start_runtime = (
                            whatsapp_enabled and whatsapp_auto_start
                        )
                        zulip_cfg = config.tools.zulip.to_dict()
                        zulip_enabled = bool(config.tools.zulip.enabled)
                        zulip_start_runtime, zulip_missing = (
                            _resolve_zulip_background_runtime(zulip_cfg)
                        )
                        logger.info(
                            "Background services config: email_enabled=%s whatsapp_enabled=%s whatsapp_auto_start=%s zulip_enabled=%s zulip_start_runtime=%s bridge_mode=%s webhook_enabled=%s max_parallel_sessions=%s max_pending_messages=%s collapse_superseded_pending=%s transient_retry_attempts=%s",
                            bool(config.tools.email.enabled),
                            whatsapp_enabled,
                            whatsapp_auto_start,
                            zulip_enabled,
                            zulip_start_runtime,
                            str(config.tools.whatsapp.bridge_mode or "python"),
                            bool(config.tools.whatsapp.webhook_enabled),
                            int(
                                getattr(
                                    config.agents.defaults, "max_parallel_sessions", 1
                                )
                            ),
                            int(
                                getattr(
                                    config.agents.defaults, "max_pending_messages", 2048
                                )
                            ),
                            bool(
                                getattr(
                                    config.agents.defaults,
                                    "collapse_superseded_pending",
                                    True,
                                )
                            ),
                            int(
                                getattr(
                                    config.agents.defaults,
                                    "transient_retry_attempts",
                                    2,
                                )
                            ),
                        )
                        dream_cfg = getattr(config.agents.defaults, "dream", None)
                        if zulip_enabled and zulip_missing:
                            logger.info(
                                "Zulip background polling disabled until config is complete. Missing: %s",
                                ", ".join(zulip_missing),
                            )
                        if not (
                            config.tools.email.enabled
                            or whatsapp_start_runtime
                            or zulip_start_runtime
                        ):
                            logger.info(
                                "Email/WhatsApp/Zulip channels disabled by config; starting core bot services for local automation scheduler."
                            )

                        self._background_bus = MessageBus()
                        workspace = get_agent_workspace_path()
                        whatsapp_cfg = config.tools.whatsapp.to_dict()
                        whatsapp_cfg["enabled"] = bool(whatsapp_start_runtime)
                        bridge_mode = (
                            str(config.tools.whatsapp.bridge_mode or "python")
                            .strip()
                            .lower()
                        )
                        if whatsapp_start_runtime and bridge_mode == "python":
                            missing_deps = _missing_whatsapp_python_bridge_deps()
                            if missing_deps:
                                whatsapp_start_runtime = False
                                whatsapp_cfg["enabled"] = False
                                logger.warning(
                                    "WhatsApp auto-start disabled: missing optional dependencies (%s). "
                                    'Install with: pip install "annolid[bot]" (or pip install "websockets>=12")',
                                    ", ".join(missing_deps),
                                )
                            else:
                                whatsapp_media_roots = [str(workspace)]
                                for root in config.tools.allowed_read_roots or []:
                                    if str(root).strip():
                                        whatsapp_media_roots.append(str(root).strip())
                                bridge = WhatsAppPythonBridge(
                                    host=config.tools.whatsapp.bridge_host,
                                    port=int(config.tools.whatsapp.bridge_port),
                                    token=config.tools.whatsapp.bridge_token,
                                    session_dir=config.tools.whatsapp.bridge_session_dir,
                                    headless=bool(
                                        config.tools.whatsapp.bridge_headless
                                    ),
                                    allowed_media_roots=whatsapp_media_roots,
                                )
                                try:
                                    await bridge.start()
                                except RuntimeError as exc:
                                    whatsapp_start_runtime = False
                                    whatsapp_cfg["enabled"] = False
                                    logger.warning(
                                        "WhatsApp Python bridge failed to start (%s). "
                                        "Continuing without WhatsApp bridge.",
                                        exc,
                                    )
                                else:
                                    self._whatsapp_python_bridge = bridge
                                    whatsapp_cfg["bridge_url"] = bridge.bridge_url
                                    logger.info(
                                        "Embedded WhatsApp Python bridge started at %s",
                                        bridge.bridge_url,
                                    )

                        # Setup Agent Loop for background replies
                        tools = FunctionToolRegistry()
                        calendar_cfg = getattr(config.tools, "calendar", None)
                        box_cfg = getattr(config.tools, "box", None)
                        self._task_scheduler = TaskScheduler(
                            on_run=self._on_automation_task_run,
                            tick_seconds=0.25,
                        )
                        await self._task_scheduler.start()
                        cron_store_path = default_cron_store_path()
                        await register_nanobot_style_tools(
                            tools,
                            allowed_dir=workspace,
                            allowed_read_roots=config.tools.allowed_read_roots,
                            restrict_runtime_to_workspace=bool(
                                config.tools.restrict_to_workspace
                            ),
                            exec_cfg=config.tools.exec,
                            cron_store_path=cron_store_path,
                            email_cfg=config.tools.email,
                            calendar_cfg=calendar_cfg,
                            box_cfg=box_cfg,
                            external_agents_cfg=getattr(
                                config.tools, "external_agents", None
                            ),
                            task_scheduler=self._task_scheduler,
                        )
                        # Enforce configured tool policy on background channels as well.
                        default_model = str(
                            getattr(config.agents.defaults, "model", "") or ""
                        )
                        all_bg_tool_names = list(tools.tool_names)
                        resolved_policy = resolve_allowed_tools(
                            all_tool_names=all_bg_tool_names,
                            tools_cfg=config.tools,
                            provider="",
                            model=default_model,
                        )
                        permission_ctx = build_tool_permission_context(
                            all_tool_names=all_bg_tool_names,
                            resolved_policy=resolved_policy,
                        )
                        for tool_name in all_bg_tool_names:
                            if tool_name not in resolved_policy.allowed_tools:
                                tools.unregister(tool_name)

                        # In background mode, persist sessions and apply bounded timeouts.
                        loop_instance = AgentLoop(
                            tools=tools,
                            memory_store=PersistentSessionStore(AgentSessionManager()),
                            workspace=workspace,
                            llm_timeout_seconds=120.0,
                            tool_timeout_seconds=max(
                                30.0, float(int(config.tools.exec.timeout or 60))
                            ),
                            strict_runtime_tool_guard=bool(
                                getattr(
                                    config.agents.defaults,
                                    "strict_runtime_tool_guard",
                                    True,
                                )
                            ),
                            tool_permission_context=permission_ctx,
                        )
                        logger.info(
                            "AgentLoop initialized with workspace: %s", workspace
                        )

                        self._bus_service = AgentBusService.from_agent_config(
                            bus=self._background_bus,
                            loop=loop_instance,
                            agent_config=config,
                        )

                        self._channel_manager = ChannelManager(
                            bus=self._background_bus,
                            channels_config={
                                "email": config.tools.email.to_dict(),
                                "whatsapp": whatsapp_cfg,
                                "zulip": {
                                    **zulip_cfg,
                                    "enabled": bool(zulip_start_runtime),
                                },
                            },
                        )

                        async def _on_cron_job(job: CronJob) -> Optional[str]:
                            return await _execute_cron_job_payload(
                                job,
                                tools=tools,
                                background_bus=self._background_bus,
                                dream_workspace=str(workspace),
                                dream_max_batch_entries=int(
                                    max(
                                        1,
                                        int(
                                            getattr(
                                                dream_cfg,
                                                "max_batch_entries",
                                                50,
                                            )
                                        ),
                                    )
                                ),
                                dream_initialize_cursor_to_end=bool(
                                    getattr(
                                        dream_cfg,
                                        "initialize_cursor_to_end",
                                        True,
                                    )
                                ),
                            )

                        self._cron_service = CronService(
                            store_path=cron_store_path,
                            on_job=_on_cron_job,
                            logger=logger,
                        )

                        await self._bus_service.start()
                        await self._cron_service.start()
                        if dream_cfg is not None:
                            dream_job_id = _sync_dream_cron_job(
                                cron_service=self._cron_service,
                                enabled=bool(getattr(dream_cfg, "enabled", False)),
                                interval_hours=max(
                                    1,
                                    int(getattr(dream_cfg, "interval_hours", 6)),
                                ),
                            )
                            if dream_job_id:
                                logger.info(
                                    "Dream cron enabled id=%s interval_hours=%s",
                                    dream_job_id,
                                    int(getattr(dream_cfg, "interval_hours", 6)),
                                )
                            else:
                                logger.info("Dream cron disabled")
                        if (
                            config.tools.whatsapp.webhook_enabled
                            and whatsapp_start_runtime
                            and bridge_mode != "python"
                            and not str(whatsapp_cfg.get("bridge_url", "")).strip()
                        ):
                            channel = self._channel_manager.get_channel("whatsapp")
                            if isinstance(channel, WhatsAppChannel):
                                self._whatsapp_webhook_server = WhatsAppWebhookServer(
                                    channel=channel,
                                    host=config.tools.whatsapp.webhook_host,
                                    port=int(config.tools.whatsapp.webhook_port),
                                    webhook_path=config.tools.whatsapp.webhook_path,
                                    ingest_loop=loop,
                                )
                                try:
                                    webhook_url = self._whatsapp_webhook_server.start()
                                except RuntimeError as exc:
                                    self._whatsapp_webhook_server = None
                                    logger.error(
                                        "WhatsApp webhook server was not started: %s",
                                        exc,
                                    )
                                else:
                                    logger.info(
                                        "WhatsApp webhook server enabled at %s",
                                        webhook_url,
                                    )
                                    host = (
                                        str(config.tools.whatsapp.webhook_host or "")
                                        .strip()
                                        .lower()
                                    )
                                    if host in {"127.0.0.1", "localhost"}:
                                        logger.warning(
                                            "WhatsApp webhook server is bound to %s. Meta cannot reach localhost directly. Use a public HTTPS URL/tunnel that forwards to %s",
                                            host or "localhost",
                                            webhook_url,
                                        )
                                    elif host == "0.0.0.0":
                                        logger.warning(
                                            "WhatsApp webhook server is exposed on all interfaces. Put it behind HTTPS and restrict network access."
                                        )
                            else:
                                logger.warning(
                                    "WhatsApp webhook requested but whatsapp channel is not initialized"
                                )
                        elif whatsapp_start_runtime and bridge_mode != "python":
                            logger.info(
                                "WhatsApp webhook server not started (webhook_enabled=%s bridge_url=%s)",
                                bool(config.tools.whatsapp.webhook_enabled),
                                str(whatsapp_cfg.get("bridge_url", "")),
                            )
                        elif whatsapp_enabled and not whatsapp_auto_start:
                            logger.info(
                                "WhatsApp is configured but auto_start=false; skipping WhatsApp startup"
                            )

                        self._channel_start_task = asyncio.create_task(
                            self._channel_manager.start_all()
                        )

                        logger.info(
                            "Annolid Bot background services started (%s)",
                            ", ".join(self._channel_manager.enabled_channels) or "none",
                        )
                    except Exception as exc:
                        logger.exception("Failed to start background services: %s", exc)

                # Keep a strong reference to the startup task so Python 3.10+ GC
                # cannot prematurely collect it before completion.
                self._background_start_task = loop.create_task(_async_start())

                # Run the loop forever until stopped
                try:
                    loop.run_forever()
                finally:
                    loop.close()
                    self._background_loop = None
                    self._background_thread = None

            self._background_thread = threading.Thread(
                target=_run_background_loop, name="AnnolidBotBackground", daemon=True
            )
            self._background_thread.start()

    def cleanup(self) -> None:
        """Stop chat widget workers, background services, and the event loop."""
        shutdown_wait_s = 8.0
        widget = self.ai_chat_widget
        if widget is not None and hasattr(widget, "shutdown"):
            try:
                widget.shutdown(wait_ms=2000)
            except Exception:
                logger.exception("Failed shutting down Annolid Bot chat widget")

        with self._background_start_lock:
            loop = self._background_loop
            start_task = self._channel_start_task
            self._channel_start_task = None
            server = self._whatsapp_webhook_server
            self._whatsapp_webhook_server = None
            bridge = self._whatsapp_python_bridge
            self._whatsapp_python_bridge = None
            channel_manager = self._channel_manager
            self._channel_manager = None
            cron_service = self._cron_service
            self._cron_service = None
            task_scheduler = self._task_scheduler
            self._task_scheduler = None
            bus_service = self._bus_service
            self._bus_service = None
            bg_thread = self._background_thread

        def _stop_async_service(coro: Any, label: str) -> None:
            if loop is None or loop.is_closed():
                return
            fut = None
            try:
                fut = asyncio.run_coroutine_threadsafe(coro, loop)
                fut.result(timeout=shutdown_wait_s)
            except TimeoutError:
                if fut is not None:
                    fut.cancel()
                logger.exception(
                    "Timed out stopping %s; cancelled pending stop",
                    label,
                )
            except Exception:
                logger.exception("Failed stopping %s", label)

        if start_task is not None:
            if loop is not None and not loop.is_closed():
                try:
                    loop.call_soon_threadsafe(start_task.cancel)
                except RuntimeError:
                    pass
            else:
                try:
                    start_task.cancel()
                except (AttributeError, RuntimeError):
                    logger.debug(
                        "Could not cancel AI chat startup task during shutdown",
                        exc_info=True,
                    )
        if server is not None:
            try:
                server.stop()
            except Exception:
                logger.exception("Failed stopping WhatsApp webhook server")
        if bridge is not None:
            _stop_async_service(bridge.stop(), "WhatsApp Python bridge")
        if channel_manager is not None:
            _stop_async_service(channel_manager.stop_all(), "channel manager")
        if cron_service is not None:
            _stop_async_service(cron_service.stop(), "cron service")
        if task_scheduler is not None:
            _stop_async_service(task_scheduler.stop(), "task scheduler")
        if bus_service is not None:
            _stop_async_service(bus_service.stop(), "bus service")

        if loop is not None and not loop.is_closed():
            try:
                # Thread-safe way to stop the loop from another thread (main Qt thread)
                loop.call_soon_threadsafe(loop.stop)
            except RuntimeError:
                pass

        if bg_thread is not None:
            # We use daemon=True, but joining ensures it stops gracefully if possible.
            # Don't block for too long during GUI shutdown.
            bg_thread.join(timeout=3.0)
            self._background_thread = None

    async def _on_automation_task_run(self, task: ScheduledTask) -> Optional[str]:
        bus = self._background_bus
        if bus is None:
            return "Error: background bus unavailable"
        prompt = str(task.prompt or "").strip()
        if not prompt:
            return "Error: empty task prompt"
        channel = str(task.channel or "automation")
        chat_id = str(task.chat_id or "automation")
        await bus.publish_inbound(
            InboundMessage(
                channel=channel,
                sender_id="automation_scheduler",
                chat_id=chat_id,
                content=prompt,
                metadata={
                    "automation_task_id": task.id,
                    "automation_task_name": task.name,
                    "automation_task_runs": int(task.runs),
                },
            )
        )
        return "Inbound generated"
