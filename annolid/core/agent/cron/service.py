from __future__ import annotations

import asyncio
import contextlib
import importlib.util
import json
import logging
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional

from annolid.core.agent.utils import get_agent_workspace_path

from .types import CronJob, CronJobState, CronPayload, CronSchedule, CronStore

CronJobHandler = Callable[[CronJob], Awaitable[Optional[str]]]
_POLL_INTERVAL_SECONDS = 5.0
_MAX_TIMER_SLEEP_SECONDS = 60.0
_AT_ERROR_RETRY_MS = 60_000


def _now_ms() -> int:
    return int(time.time() * 1000)


def default_cron_store_path() -> Path:
    """Return the canonical cron store path under agent workspace."""
    return get_agent_workspace_path() / "cron" / "jobs.json"


def compute_next_run(schedule: CronSchedule, now_ms: int) -> Optional[int]:
    if schedule.kind == "at":
        if schedule.at_ms and schedule.at_ms > now_ms:
            return int(schedule.at_ms)
        return None
    if schedule.kind == "every":
        if not schedule.every_ms or int(schedule.every_ms) <= 0:
            return None
        return int(now_ms + int(schedule.every_ms))
    if schedule.kind == "cron" and schedule.expr:
        try:
            from zoneinfo import ZoneInfo

            from croniter import croniter  # type: ignore

            tz = (
                ZoneInfo(str(schedule.tz))
                if str(schedule.tz or "").strip()
                else datetime.now().astimezone().tzinfo
            )
            base_dt = datetime.fromtimestamp(now_ms / 1000.0, tz=tz)
            itr = croniter(schedule.expr, base_dt)
            next_dt = itr.get_next(datetime)
            return int(float(next_dt.timestamp()) * 1000.0)
        except Exception:
            return None
    return None


def _validate_schedule_for_add(schedule: CronSchedule, *, now_ms: int) -> None:
    kind = str(schedule.kind or "").strip()
    if kind not in {"at", "every", "cron"}:
        raise ValueError("schedule kind must be one of: at, every, cron")
    if schedule.tz and schedule.kind != "cron":
        raise ValueError("tz can only be used with cron schedules")
    if schedule.kind == "at":
        if schedule.at_ms is None:
            raise ValueError("at schedule requires at_ms")
        if int(schedule.at_ms) <= int(now_ms):
            raise ValueError("at schedule must be in the future")
        return
    if schedule.kind == "every":
        if schedule.every_ms is None or int(schedule.every_ms) <= 0:
            raise ValueError("every schedule requires every_ms > 0")
        return
    expr = str(schedule.expr or "").strip()
    if not expr:
        raise ValueError("cron schedule requires expr")
    if schedule.kind == "cron" and schedule.tz:
        try:
            from zoneinfo import ZoneInfo

            ZoneInfo(str(schedule.tz))
        except Exception:
            raise ValueError(f"unknown timezone '{schedule.tz}'") from None
    if compute_next_run(schedule, int(now_ms)) is None:
        if importlib.util.find_spec("croniter") is None:
            if not _is_basic_cron_expr(expr):
                raise ValueError("invalid cron schedule")
            return
        raise ValueError("invalid cron schedule")


def _is_basic_cron_expr(expr: str) -> bool:
    text = str(expr or "").strip()
    if not text:
        return False
    parts = text.split()
    if len(parts) not in {5, 6}:
        return False
    allowed = set("0123456789*,-/LW?#")
    for part in parts:
        if not part:
            return False
        for ch in part:
            if ch.isalpha():
                if ch.upper() not in {"L", "W"}:
                    return False
                continue
            if ch not in allowed:
                return False
    return True


class CronService:
    """Persistent cron scheduler for scheduled agent jobs."""

    def __init__(
        self,
        store_path: Path,
        *,
        on_job: Optional[CronJobHandler] = None,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.store_path = Path(store_path).expanduser()
        self.on_job = on_job
        self._store: Optional[CronStore] = None
        self._running = False
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._async_lock: Optional[asyncio.Lock] = None
        self._async_lock_loop: Optional[asyncio.AbstractEventLoop] = None
        self._store_lock = threading.RLock()
        self._timer_task: Optional[asyncio.Task[Any]] = None
        self._exec_task: Optional[asyncio.Task[Any]] = None
        self._logger = logger or logging.getLogger("annolid.agent.cron")
        self._persistence_error: Optional[str] = None
        self._load_failed: bool = False
        self._last_store_mtime: float = 0.0

    def _get_async_lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        if self._async_lock is None or self._async_lock_loop is not loop:
            self._async_lock = asyncio.Lock()
            self._async_lock_loop = loop
        return self._async_lock

    def _load_store(self, force: bool = False) -> CronStore:
        if self._store is not None and not force:
            return self._store
        if not self.store_path.exists():
            self._load_failed = False
            self._store = CronStore()
            return self._store
        try:
            mtime = self.store_path.stat().st_mtime
            payload = json.loads(self.store_path.read_text(encoding="utf-8"))
            self._last_store_mtime = mtime
            self._load_failed = False
        except Exception as exc:
            self._load_failed = True
            self._persistence_error = f"Failed to load cron store: {exc}"
            self._logger.error(
                "Cron store load failed (preserving existing file without overwrite) path=%s error=%s",
                self.store_path,
                exc,
            )
            self._store = CronStore()
            return self._store
        jobs: list[CronJob] = []
        for row in list(payload.get("jobs") or []):
            try:
                job = CronJob(
                    id=str(row["id"]),
                    name=str(row.get("name") or ""),
                    enabled=bool(row.get("enabled", True)),
                    schedule=CronSchedule(
                        kind=str(row.get("schedule", {}).get("kind") or "every"),  # type: ignore[arg-type]
                        at_ms=row.get("schedule", {}).get("atMs"),
                        every_ms=row.get("schedule", {}).get("everyMs"),
                        expr=row.get("schedule", {}).get("expr"),
                        tz=row.get("schedule", {}).get("tz"),
                    ),
                    payload=CronPayload(
                        kind=str(row.get("payload", {}).get("kind") or "agent_turn"),  # type: ignore[arg-type]
                        message=str(row.get("payload", {}).get("message") or ""),
                        deliver=bool(row.get("payload", {}).get("deliver", False)),
                        channel=row.get("payload", {}).get("channel"),
                        to=row.get("payload", {}).get("to"),
                        email_to=row.get("payload", {}).get("emailTo"),
                        email_subject=row.get("payload", {}).get("emailSubject"),
                        email_content=row.get("payload", {}).get("emailContent"),
                        attachment_paths=[
                            str(item)
                            for item in list(
                                row.get("payload", {}).get("attachmentPaths") or []
                            )
                            if str(item or "").strip()
                        ],
                    ),
                    state=CronJobState(
                        next_run_at_ms=row.get("state", {}).get("nextRunAtMs"),
                        last_run_at_ms=row.get("state", {}).get("lastRunAtMs"),
                        last_status=row.get("state", {}).get("lastStatus"),
                        last_error=row.get("state", {}).get("lastError"),
                    ),
                    created_at_ms=int(row.get("createdAtMs") or 0),
                    updated_at_ms=int(row.get("updatedAtMs") or 0),
                    delete_after_run=bool(row.get("deleteAfterRun", False)),
                )
            except Exception:
                continue
            jobs.append(job)
        self._store = CronStore(version=int(payload.get("version") or 1), jobs=jobs)
        return self._store

    def _save_store(self) -> None:
        if self._store is None:
            return
        if self._load_failed:
            self._logger.warning(
                "Skipping cron store save because initial load failed for %s; refusing to overwrite existing file.",
                self.store_path,
            )
            return
        try:
            self.store_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "version": self._store.version,
                "jobs": [
                    {
                        "id": j.id,
                        "name": j.name,
                        "enabled": j.enabled,
                        "schedule": {
                            "kind": j.schedule.kind,
                            "atMs": j.schedule.at_ms,
                            "everyMs": j.schedule.every_ms,
                            "expr": j.schedule.expr,
                            "tz": j.schedule.tz,
                        },
                        "payload": {
                            "kind": j.payload.kind,
                            "message": j.payload.message,
                            "deliver": j.payload.deliver,
                            "channel": j.payload.channel,
                            "to": j.payload.to,
                            "emailTo": j.payload.email_to,
                            "emailSubject": j.payload.email_subject,
                            "emailContent": j.payload.email_content,
                            "attachmentPaths": list(j.payload.attachment_paths or []),
                        },
                        "state": {
                            "nextRunAtMs": j.state.next_run_at_ms,
                            "lastRunAtMs": j.state.last_run_at_ms,
                            "lastStatus": j.state.last_status,
                            "lastError": j.state.last_error,
                        },
                        "createdAtMs": j.created_at_ms,
                        "updatedAtMs": j.updated_at_ms,
                        "deleteAfterRun": j.delete_after_run,
                    }
                    for j in self._store.jobs
                ],
            }
            from annolid.utils.atomic_io import atomic_write_json

            atomic_write_json(self.store_path, payload, indent=2)
            try:
                self._last_store_mtime = self.store_path.stat().st_mtime
            except OSError:
                pass
            self._persistence_error = None
        except OSError as exc:
            self._persistence_error = str(exc)
            self._logger.warning(
                "Cron store persistence failed path=%s error=%s",
                self.store_path,
                exc,
            )

    def _recompute_next_runs(self) -> None:
        store = self._load_store()
        now = _now_ms()
        for job in store.jobs:
            if not job.enabled:
                job.state.next_run_at_ms = None
                continue
            if job.schedule.kind == "at":
                if job.state.last_run_at_ms is None:
                    target_ms = job.state.next_run_at_ms or job.schedule.at_ms
                    if target_ms is not None:
                        job.state.next_run_at_ms = int(target_ms)
                        continue
                elif (
                    job.state.last_status == "error"
                    and job.state.next_run_at_ms is not None
                ):
                    job.state.next_run_at_ms = int(job.state.next_run_at_ms)
                    continue
            job.state.next_run_at_ms = compute_next_run(job.schedule, now)

    def _next_wake_ms(self) -> Optional[int]:
        store = self._load_store()
        next_values = [
            int(j.state.next_run_at_ms)
            for j in store.jobs
            if j.enabled and j.state.next_run_at_ms
        ]
        if not next_values:
            return None
        return min(next_values)

    def _refresh_from_disk_if_modified(self) -> bool:
        try:
            if not self.store_path.exists():
                return False
            current_mtime = self.store_path.stat().st_mtime
            if current_mtime <= self._last_store_mtime:
                return False
        except OSError:
            return False
        self._store = None
        self._recompute_next_runs()
        return True

    def _compute_timer_delay_seconds(self) -> float:
        wake = self._next_wake_ms()
        if wake is None:
            return _POLL_INTERVAL_SECONDS
        return max(
            0.0,
            min(_MAX_TIMER_SLEEP_SECONDS, (wake - _now_ms()) / 1000.0),
        )

    def _arm_timer(self) -> None:
        try:
            running_loop: Optional[asyncio.AbstractEventLoop] = (
                asyncio.get_running_loop()
            )
        except RuntimeError:
            running_loop = None
        if self._loop is not None and running_loop is not self._loop:
            if not self._loop.is_closed():
                with contextlib.suppress(RuntimeError):
                    self._loop.call_soon_threadsafe(self._arm_timer)
            return
        current_task: Optional[asyncio.Task[Any]] = None
        try:
            current_task = asyncio.current_task()
        except RuntimeError:
            current_task = None
        if self._timer_task is not None:
            if self._timer_task is not current_task:
                self._timer_task.cancel()
            self._timer_task = None
        if not self._running or running_loop is None:
            return
        with self._store_lock:
            delay = self._compute_timer_delay_seconds()

        async def _tick() -> None:
            await asyncio.sleep(delay)
            if not self._running:
                return
            if self._exec_task is not None and not self._exec_task.done():
                return
            self._exec_task = asyncio.create_task(self._run_timer_cycle())

        self._timer_task = asyncio.create_task(_tick())

    async def _run_timer_cycle(self) -> None:
        try:
            await self.on_timer()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._logger.error("Cron timer cycle failed: %s", exc)
        finally:
            if self._exec_task is asyncio.current_task():
                self._exec_task = None

    async def start(self) -> None:
        if self._running:
            return
        self._loop = asyncio.get_running_loop()
        self._running = True
        async with self._get_async_lock():
            with self._store_lock:
                self._recompute_next_runs()
                self._save_store()
        self._arm_timer()

    async def stop(self) -> None:
        self._running = False
        if self._timer_task is not None:
            self._timer_task.cancel()
            self._timer_task = None
        if self._exec_task is not None:
            self._exec_task.cancel()
            self._exec_task = None
        self._loop = None

    async def on_timer(self) -> None:
        try:
            async with self._get_async_lock():
                with self._store_lock:
                    self._refresh_from_disk_if_modified()
            await self.run_due_jobs()
            async with self._get_async_lock():
                with self._store_lock:
                    self._save_store()
        finally:
            if self._running:
                self._arm_timer()

    async def run_due_jobs(self) -> int:
        async with self._get_async_lock():
            with self._store_lock:
                store = self._load_store()
                now = _now_ms()
                due_ids = [
                    job.id
                    for job in store.jobs
                    if job.enabled
                    and job.state.next_run_at_ms
                    and now >= job.state.next_run_at_ms
                ]
        ran = 0
        for job_id in due_ids:
            async with self._get_async_lock():
                with self._store_lock:
                    store = self._load_store()
                    job = next((row for row in store.jobs if row.id == job_id), None)
                    if (
                        job is None
                        or not job.enabled
                        or not job.state.next_run_at_ms
                        or _now_ms() < job.state.next_run_at_ms
                    ):
                        continue
            await self.execute_job(job)
            ran += 1
        if ran:
            async with self._get_async_lock():
                with self._store_lock:
                    self._save_store()
        return ran

    async def execute_job(self, job: CronJob) -> None:
        scheduled_for_ms = job.state.next_run_at_ms
        started = _now_ms()
        terminal_run = False
        last_status: str
        last_error: Optional[str]
        try:
            if self.on_job is not None:
                outcome = await self.on_job(job)
                if str(outcome or "").strip().lower().startswith("error:"):
                    raise RuntimeError(str(outcome))
                last_status = "ok"
                last_error = None
                terminal_run = True
            else:
                last_status = "skipped"
                last_error = "No on_job handler configured."
                terminal_run = True
        except Exception as exc:
            last_status = "error"
            last_error = str(exc)
            self._logger.error("Cron job failed id=%s err=%s", job.id, exc)

        async with self._get_async_lock():
            with self._store_lock:
                store = self._load_store()
                live_job = next(
                    (row for row in store.jobs if row.id == job.id),
                    None,
                )
                targets = (
                    [job] if (live_job is None or live_job is job) else [live_job, job]
                )
                finished_ms = _now_ms()
                for target in targets:
                    target.state.last_status = last_status
                    target.state.last_error = last_error
                    target.state.last_run_at_ms = started
                    target.updated_at_ms = finished_ms
                    if target.schedule.kind == "at":
                        if terminal_run:
                            if not target.delete_after_run:
                                target.enabled = False
                                target.state.next_run_at_ms = None
                        else:
                            # Preserve one-time jobs on failure and retry shortly.
                            target.enabled = True
                            target.state.next_run_at_ms = (
                                finished_ms + _AT_ERROR_RETRY_MS
                            )
                    else:
                        target.state.next_run_at_ms = compute_next_run(
                            target.schedule, finished_ms
                        )
                if (
                    live_job is not None
                    and live_job.schedule.kind == "at"
                    and terminal_run
                    and live_job.delete_after_run
                ):
                    store.jobs = [row for row in store.jobs if row.id != job.id]
                audit_job = live_job if live_job is not None else job
        self._log_job_audit(
            audit_job,
            scheduled_for_ms=scheduled_for_ms,
            started_ms=started,
        )

    def _log_job_audit(
        self,
        job: CronJob,
        *,
        scheduled_for_ms: int | None,
        started_ms: int,
    ) -> None:
        finished_ms = _now_ms()
        elapsed_ms = max(0, int(finished_ms - started_ms))
        self._logger.info(
            (
                "Cron job audit id=%s name=%r kind=%s "
                "scheduled_for_ms=%s started_ms=%s finished_ms=%s elapsed_ms=%s "
                "status=%s error=%r enabled=%s next_run_at_ms=%s store_path=%s"
            ),
            job.id,
            job.name,
            job.schedule.kind,
            scheduled_for_ms,
            started_ms,
            finished_ms,
            elapsed_ms,
            job.state.last_status,
            job.state.last_error,
            job.enabled,
            job.state.next_run_at_ms,
            self.store_path,
        )

    def list_jobs(self, *, include_disabled: bool = False) -> list[CronJob]:
        with self._store_lock:
            store = self._load_store()
            rows = (
                list(store.jobs)
                if include_disabled
                else [j for j in store.jobs if j.enabled]
            )
        return sorted(rows, key=lambda j: j.state.next_run_at_ms or 2**63 - 1)

    def add_job(
        self,
        *,
        name: str,
        schedule: CronSchedule,
        payload: CronPayload,
        delete_after_run: bool = False,
    ) -> CronJob:
        with self._store_lock:
            self._refresh_from_disk_if_modified()
            store = self._load_store()
            now = _now_ms()
            _validate_schedule_for_add(schedule, now_ms=now)
            job = CronJob(
                id=str(uuid.uuid4())[:12],
                name=str(name or payload.message[:30] or "job"),
                enabled=True,
                schedule=schedule,
                payload=payload,
                state=CronJobState(next_run_at_ms=compute_next_run(schedule, now)),
                created_at_ms=now,
                updated_at_ms=now,
                delete_after_run=bool(delete_after_run),
            )
            store.jobs.append(job)
            self._save_store()
        self._arm_timer()
        return job

    def remove_job(self, job_id: str) -> bool:
        with self._store_lock:
            self._refresh_from_disk_if_modified()
            store = self._load_store()
            before = len(store.jobs)
            store.jobs = [j for j in store.jobs if j.id != str(job_id)]
            removed = len(store.jobs) != before
            if removed:
                self._save_store()
        if removed:
            self._arm_timer()
        return removed

    def enable_job(self, job_id: str, enabled: bool = True) -> Optional[CronJob]:
        updated: Optional[CronJob] = None
        with self._store_lock:
            self._refresh_from_disk_if_modified()
            store = self._load_store()
            for job in store.jobs:
                if job.id != str(job_id):
                    continue
                job.enabled = bool(enabled)
                job.updated_at_ms = _now_ms()
                if job.enabled:
                    job.state.next_run_at_ms = compute_next_run(job.schedule, _now_ms())
                else:
                    job.state.next_run_at_ms = None
                self._save_store()
                updated = job
                break
        if updated is not None:
            self._arm_timer()
        return updated

    async def run_job(self, job_id: str, *, force: bool = False) -> bool:
        target: Optional[CronJob] = None
        async with self._get_async_lock():
            with self._store_lock:
                self._refresh_from_disk_if_modified()
                store = self._load_store()
                for job in store.jobs:
                    if job.id != str(job_id):
                        continue
                    if not force and not job.enabled:
                        return False
                    target = job
                    break
        if target is None:
            return False
        await self.execute_job(target)
        async with self._get_async_lock():
            with self._store_lock:
                self._save_store()
        self._arm_timer()
        return True

    def status(self) -> dict[str, Any]:
        with self._store_lock:
            store = self._load_store()
            job_count = len(store.jobs)
            next_wake = self._next_wake_ms()
        return {
            "enabled": self._running,
            "jobs": job_count,
            "next_wake_at_ms": next_wake,
            "persistence_error": self._persistence_error,
            "timer_armed": self._timer_task is not None,
            "store_path": str(self.store_path),
        }
