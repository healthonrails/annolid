import asyncio
import contextlib
import email
import imaplib
import os
import smtplib
import ssl
from email.utils import parseaddr
from email.message import EmailMessage
from typing import Any, Awaitable, Callable, Optional

from annolid.core.agent.bus import OutboundMessage
from annolid.utils.logger import logger

from .base import BaseChannel

_EMAIL_NETWORK_TIMEOUT_SECONDS = 30.0
_MAX_INGEST_EMAIL_BODY_CHARS = 32_000
_MAX_INGEST_EMAIL_HEADER_CHARS = 512
_MAX_POLL_BATCH_SIZE = 50


def _sanitize_email_header(
    value: Any, *, max_chars: int = _MAX_INGEST_EMAIL_HEADER_CHARS
) -> str:
    text = str(value or "").replace("\r", " ").replace("\n", " ").strip()
    if len(text) > max_chars:
        text = text[:max_chars] + "..."
    return text


SendCallback = Callable[[OutboundMessage], Awaitable[None] | None]


class EmailChannel(BaseChannel):
    """Email adapter for bus integration with SMTP and IMAP support."""

    name = "email"

    def __init__(
        self,
        config: Any,
        bus,
        *,
        send_callback: Optional[SendCallback] = None,
    ):
        super().__init__(config, bus)
        self._send_callback = send_callback
        self._stop_event = asyncio.Event()
        self._poll_task: Optional[asyncio.Task[None]] = None

    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._stop_event.clear()
        self._poll_task = asyncio.create_task(self._poll_loop())

    async def stop(self) -> None:
        self._running = False
        self._stop_event.set()
        if self._poll_task:
            self._poll_task.cancel()
            try:
                await self._poll_task
            except asyncio.CancelledError:
                pass
            self._poll_task = None

    async def _poll_loop(self) -> None:
        last_interval: Optional[int] = None
        while self._running:
            interval = self._resolve_poll_interval_seconds()
            if last_interval != interval:
                logger.info("Email IMAP poll interval set to %ss", interval)
                last_interval = interval
            try:
                await self._poll_imap()
            except Exception as exc:
                logger.error("IMAP polling failure: %s", exc)

            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=interval)
                break
            except asyncio.TimeoutError:
                continue

    def _cfg(self, key: str, default: Any = None) -> Any:
        cfg = self.config
        if isinstance(cfg, dict):
            if key in cfg and cfg[key] is not None:
                return cfg[key]
            parts = key.split("_")
            camel = parts[0] + "".join(p.capitalize() for p in parts[1:])
            if camel in cfg and cfg[camel] is not None:
                return cfg[camel]
            return default
        val = getattr(cfg, key, None)
        if val is not None:
            return val
        parts = key.split("_")
        camel = parts[0] + "".join(p.capitalize() for p in parts[1:])
        val = getattr(cfg, camel, None)
        if val is not None:
            return val
        return default

    def _resolve_poll_interval_seconds(self) -> int:
        raw_cfg = self._cfg("polling_interval", 300)
        env_raw = (
            os.getenv("ANNOLID_EMAIL_POLL_INTERVAL_SECONDS")
            or os.getenv("NANOBOT_EMAIL_POLL_INTERVAL_SECONDS")
            or ""
        ).strip()
        raw = env_raw if env_raw else raw_cfg
        try:
            seconds = int(raw)
        except (TypeError, ValueError):
            seconds = 300
        # Keep a sane lower bound to avoid hammering IMAP servers.
        return max(10, seconds)

    async def _poll_imap(self) -> None:
        imap_host = str(self._cfg("imap_host", "") or "").strip()
        imap_port = int(self._cfg("imap_port", 993) or 993)
        user = str(self._cfg("user", "") or "").strip()
        password = str(self._cfg("password", "") or "").replace(" ", "").strip()

        if not all([imap_host, user, password]):
            logger.warning("IMAP not configured for background polling.")
            return

        logger.info("Polling IMAP for %s...", user)

        def _sync_poll():
            messages = []
            mail = None
            try:
                mail = imaplib.IMAP4_SSL(
                    imap_host,
                    imap_port,
                    ssl_context=ssl.create_default_context(),
                    timeout=_EMAIL_NETWORK_TIMEOUT_SECONDS,
                )
                mail.login(user, password)
                mail.select("inbox")
                status, response = mail.search(None, "UNSEEN")
                if status != "OK":
                    return []

                message_nums = response[0].split()
                if len(message_nums) > _MAX_POLL_BATCH_SIZE:
                    message_nums = message_nums[-_MAX_POLL_BATCH_SIZE:]

                for num in message_nums:
                    status, msg_data = mail.fetch(num, "(BODY.PEEK[])")
                    if (
                        status != "OK"
                        or not msg_data
                        or not isinstance(msg_data[0], tuple)
                    ):
                        continue

                    raw_email = msg_data[0][1]
                    msg = email.message_from_bytes(raw_email)

                    sender = _sanitize_email_header(msg.get("From"))
                    normalized_sender = self._normalize_sender_email(sender)
                    if not self.is_allowed(normalized_sender):
                        logger.info(
                            "Skipping unseen email from disallowed sender %s without marking Seen.",
                            normalized_sender,
                        )
                        continue
                    subject = _sanitize_email_header(msg.get("Subject"))
                    body = ""
                    if msg.is_multipart():
                        for part in msg.walk():
                            if part.get_content_type() == "text/plain":
                                decoded = part.get_payload(decode=True)
                                if decoded is not None:
                                    body = decoded.decode(errors="replace")
                                    break
                    else:
                        decoded = msg.get_payload(decode=True)
                        body = (
                            decoded.decode(errors="replace")
                            if decoded is not None
                            else ""
                        )
                    if len(body) > _MAX_INGEST_EMAIL_BODY_CHARS:
                        body = (
                            body[:_MAX_INGEST_EMAIL_BODY_CHARS]
                            + "\n... [email body truncated]"
                        )

                    messages.append(
                        {"sender": sender, "subject": subject, "body": body, "num": num}
                    )
                    # Mark as seen only for allowed senders.
                    mail.store(num, "+FLAGS", "\\Seen")
            except Exception as e:
                logger.error("IMAP sync poll exception: %s", e)
            finally:
                if mail is not None:
                    with contextlib.suppress(Exception):
                        mail.close()
                    with contextlib.suppress(Exception):
                        mail.logout()
            return messages

        new_emails = await asyncio.to_thread(_sync_poll)
        if new_emails:
            logger.info("Found %d new email(s).", len(new_emails))

        for em in new_emails:
            logger.info("Ingesting email from %s: %s", em["sender"], em["subject"])
            await self.ingest(
                sender_email=em["sender"], subject=em["subject"], body=em["body"]
            )

    async def send(self, msg: OutboundMessage) -> None:
        content = str(msg.content or "").strip()
        if not content:
            logger.warning("Skipping empty email reply to %s", msg.chat_id)
            return
        if self._send_callback:
            ret = self._send_callback(msg)
            if asyncio.iscoroutine(ret):
                await ret
            return

        smtp_host = str(self._cfg("smtp_host", "") or "").strip()
        smtp_port = int(self._cfg("smtp_port", 587) or 587)
        user = str(self._cfg("user", "") or "").strip()
        password = str(self._cfg("password", "") or "").replace(" ", "").strip()

        if not all([smtp_host, user, password]):
            logger.warning("SMTP not configured, cannot send email")
            return

        async def _async_send():
            email_msg = EmailMessage()
            email_msg.set_content(content)

            orig_subject = msg.metadata.get("subject")
            if not orig_subject:
                subject = "Message from Annolid"
            elif not str(orig_subject).lower().startswith("re:"):
                subject = f"Re: {orig_subject}"
            else:
                subject = str(orig_subject)

            subject = subject.replace("\r", " ").replace("\n", " ").strip()
            recipient = (
                str(msg.chat_id or "").replace("\r", "").replace("\n", "").strip()
            )
            email_msg["Subject"] = subject
            email_msg["From"] = user
            email_msg["To"] = recipient

            def _sync_send():
                tls_context = ssl.create_default_context()
                with smtplib.SMTP(
                    smtp_host,
                    smtp_port,
                    timeout=_EMAIL_NETWORK_TIMEOUT_SECONDS,
                ) as server:
                    server.starttls(context=tls_context)
                    server.login(user, password)
                    server.send_message(email_msg)

            await asyncio.to_thread(_sync_send)

        try:
            await _async_send()
        except Exception as exc:
            logger.error("SMTP send failure: %s", exc)

    async def ingest(
        self,
        *,
        sender_email: str,
        subject: str,
        body: str,
        metadata: Optional[dict[str, Any]] = None,
    ) -> bool:
        raw_from = _sanitize_email_header(sender_email)
        clean_subject = _sanitize_email_header(subject)
        clean_body = str(body or "")
        if len(clean_body) > _MAX_INGEST_EMAIL_BODY_CHARS:
            clean_body = (
                clean_body[:_MAX_INGEST_EMAIL_BODY_CHARS]
                + "\n... [email body truncated]"
            )
        normalized_sender = self._normalize_sender_email(raw_from)
        content = f"Email received.\nFrom: {raw_from}\nSubject: {clean_subject}\n\n{clean_body}"
        merged = dict(metadata or {})
        merged.setdefault("subject", clean_subject)
        merged.setdefault("sender_email", normalized_sender)
        merged.setdefault("raw_from", raw_from)
        return await self._handle_message(
            sender_id=normalized_sender,
            chat_id=normalized_sender,
            content=content,
            metadata=merged,
        )

    def _normalize_sender_email(self, raw_from: str) -> str:
        _, addr = parseaddr(str(raw_from or ""))
        normalized = str(addr or "").strip().lower()
        if normalized:
            return normalized
        return str(raw_from or "").strip().lower()
