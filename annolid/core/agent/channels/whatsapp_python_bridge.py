from __future__ import annotations

import asyncio
import json
import os
import re
from pathlib import Path
from typing import Any, ClassVar, Optional
from urllib.parse import quote

from annolid.utils.logger import logger
from annolid.utils.safe_http import is_loopback_host

_INDIVIDUAL_JID_DOMAINS = frozenset(
    {"c.us", "s.us", "c.whatsapp.net", "s.whatsapp.net"}
)
_PHONE_TARGET_RE = re.compile(r"^[\d\s+\-().]+$")


def _playwright_close_errors() -> tuple[type[BaseException], ...]:
    errors: list[type[BaseException]] = [
        OSError,
        RuntimeError,
        TimeoutError,
        asyncio.TimeoutError,
        AttributeError,
    ]
    try:
        from playwright.async_api import Error as PlaywrightError

        errors.append(PlaywrightError)
    except ImportError:
        pass
    return tuple(errors)


def _websocket_close_errors() -> tuple[type[BaseException], ...]:
    errors: list[type[BaseException]] = [
        OSError,
        RuntimeError,
        TimeoutError,
        asyncio.TimeoutError,
        AttributeError,
    ]
    try:
        from websockets.exceptions import WebSocketException

        errors.append(WebSocketException)
    except ImportError:
        pass
    return tuple(errors)


class _PlaywrightWhatsAppProvider:
    """Experimental WhatsApp Web provider backed by Playwright."""

    def __init__(
        self,
        *,
        session_dir: str,
        headless: bool,
        on_event,
    ) -> None:
        self._session_dir = str(session_dir or "~/.annolid/whatsapp-web-session")
        self._headless = bool(headless)
        self._on_event = on_event
        self._page = None
        self._context = None
        self._playwright = None
        self._poll_task: Optional[asyncio.Task[None]] = None
        self._last_seen_id = ""
        self._last_qr_ref = ""
        self._recent_bot_messages: list[tuple[float, str]] = []
        self._last_activity_ts = 0.0

    async def start(self) -> None:
        try:
            from playwright.async_api import async_playwright
        except Exception as exc:
            await self._on_event(
                {
                    "type": "error",
                    "error": (
                        "Playwright is required for embedded WhatsApp bridge. "
                        f"Install Playwright and browser runtime. ({exc})"
                    ),
                }
            )
            return

        logger.info("WhatsApp Playwright provider starting")
        await self._on_event({"type": "status", "status": "starting"})
        self._playwright = await async_playwright().start()
        user_data_path = Path(self._session_dir).expanduser()
        user_data_path.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(user_data_path, 0o700)
        except OSError:
            pass
        user_data_dir = str(user_data_path)
        self._context = await self._playwright.chromium.launch_persistent_context(
            user_data_dir=user_data_dir,
            headless=self._headless,
        )
        page = (
            self._context.pages[0]
            if self._context.pages
            else await self._context.new_page()
        )
        self._page = page
        await page.goto("https://web.whatsapp.com", wait_until="domcontentloaded")
        await self._emit_qr_if_available(force=True)
        await self._on_event({"type": "status", "status": "awaiting_qr_scan"})
        # Wait for UI to become available after scan.
        for _ in range(180):
            if await self._is_ready():
                await self._on_event({"type": "status", "status": "connected"})
                logger.info("WhatsApp Playwright provider connected")
                self._poll_task = asyncio.create_task(self._poll_incoming())
                return
            await self._emit_qr_if_available(force=False)
            await asyncio.sleep(1.0)
        await self._on_event(
            {"type": "error", "error": "Timed out waiting for QR login"}
        )

    async def stop(self) -> None:
        poll = self._poll_task
        self._poll_task = None
        if poll is not None:
            poll.cancel()
            try:
                await poll
            except asyncio.CancelledError:
                pass
        if self._context is not None:
            try:
                await self._context.close()
            except _playwright_close_errors():
                logger.debug(
                    "Failed closing Playwright WhatsApp browser context",
                    exc_info=True,
                )
            self._context = None
        if self._playwright is not None:
            try:
                await self._playwright.stop()
            except _playwright_close_errors():
                logger.debug(
                    "Failed stopping Playwright WhatsApp runtime",
                    exc_info=True,
                )
            self._playwright = None

    # Centralized selectors for WhatsApp Web UI
    SELECTORS: ClassVar[dict[str, Any]] = {
        "compose_box": 'div[contenteditable="true"][data-tab]',
        "footer_composer": 'footer div[contenteditable="true"][data-tab]',
        "chat_header": "header span[title]",
        "main_header": "#main header",
        "attach_btn": (
            'button[aria-label="Attach"], '
            '[title="Attach"], '
            'span[data-icon="plus"], '
            'span[data-icon="add"], '
            'span[data-icon="plus-alt"], '
            'span[data-icon="clip"]'
        ),
        "file_input": 'input[type="file"][accept*="image"], input[type="file"][accept*="video"], input[type="file"]',
        "caption_box": (
            'div[role="dialog"] div[contenteditable="true"][data-tab], '
            'div[role="dialog"] div[contenteditable="true"][role="textbox"]'
        ),
        "send_btn": (
            'span[data-icon="send"], '
            'span[data-icon="send-light"], '
            'span[data-icon^="send"], '
            'button[aria-label="Send"], '
            'button[data-testid*="send"], '
            'div[role="button"] span[data-icon="send"], '
            '[data-testid="send"]'
        ),
        "qr_node": "div[data-ref]",
        "app_root": "#app",
        "sidebar": "aside",
        "media_preview": 'div[role="dialog"], div[style*="background-image"], canvas',
    }

    def _normalize_content(self, text: str) -> str:
        """Utility for consistent text normalization (strip, lower, whitespace)."""
        return " ".join(str(text or "").strip().lower().split())

    async def _click_with_fallback(self, element: Any, *, label: str) -> None:
        """Click helper resilient to transient overlay/pointer intercept issues."""
        last_exc: Optional[Exception] = None
        try:
            await element.click(timeout=3000)
            return
        except Exception as exc:
            last_exc = exc
            logger.debug("WhatsApp bridge %s click failed (normal): %s", label, exc)
        try:
            await element.click(timeout=3000, force=True)
            return
        except Exception as exc:
            last_exc = exc
            logger.debug("WhatsApp bridge %s click failed (force): %s", label, exc)
        try:
            await element.evaluate("el => el && el.click()")
            return
        except Exception as exc:
            last_exc = exc
            logger.debug("WhatsApp bridge %s click failed (js): %s", label, exc)
        if last_exc is not None:
            raise last_exc

    async def _is_media_preview_active(self) -> bool:
        if self._page is None:
            return False
        try:
            preview_caption = await self._page.query_selector(
                self.SELECTORS["caption_box"]
            )
            if preview_caption is not None:
                return True
            preview_container = await self._page.query_selector(
                self.SELECTORS["media_preview"]
            )
            return preview_container is not None
        except Exception:
            return False

    async def _dispatch_media_send(self, to: str) -> None:
        """Send media preview with low-latency retries and bounded total time."""
        if self._page is None:
            raise RuntimeError("WhatsApp Web is not initialized")

        deadline = asyncio.get_running_loop().time() + 6.0
        last_exc: Optional[Exception] = None

        while asyncio.get_running_loop().time() < deadline:
            # If preview is already gone and footer composer is back, send succeeded.
            if not await self._is_media_preview_active():
                footer = await self._page.query_selector(
                    self.SELECTORS["footer_composer"]
                )
                if footer is not None:
                    logger.info("WhatsApp bridge media sent to %s", to)
                    return

            caption_box = await self._page.query_selector(self.SELECTORS["caption_box"])
            if caption_box is not None:
                try:
                    await caption_box.press("Enter")
                    await asyncio.sleep(0.12)
                    continue
                except Exception as exc:
                    last_exc = exc
                    logger.debug("WhatsApp bridge: caption Enter send failed: %s", exc)

            try:
                await self._page.keyboard.press("Enter")
                await asyncio.sleep(0.12)
                continue
            except Exception as exc:
                last_exc = exc
                logger.debug("WhatsApp bridge: global Enter send failed: %s", exc)

            try:
                send_btn = await self._page.wait_for_selector(
                    self.SELECTORS["send_btn"], timeout=1200
                )
                await self._click_with_fallback(send_btn, label="send button")
                await asyncio.sleep(0.12)
                continue
            except Exception as exc:
                last_exc = exc
                logger.debug("WhatsApp bridge: send button click failed: %s", exc)

            await asyncio.sleep(0.15)

        if last_exc is not None:
            raise RuntimeError(
                f"Timed out sending media preview for {to}; last error: {last_exc}"
            ) from last_exc
        raise RuntimeError(f"Timed out sending media preview for {to}")

    async def _ensure_chat_open(self, to: str) -> Optional[Any]:
        """Ensures the chat with 'to' is open. Returns the composer if successful."""
        raw_target = str(to or "").strip()
        if not raw_target:
            raise ValueError("WhatsApp recipient must not be empty")

        if "@" in raw_target:
            user_part, _, domain_part = raw_target.partition("@")
            domain = domain_part.strip().lower()
            if domain == "g.us":
                # WhatsApp Web does not support opening group JIDs via send?phone=...;
                # only send if the matching group chat is already open.
                active_group_match = False
                try:
                    eval_res = await self._page.evaluate(
                        """(groupJid) => {
                          const nodes = document.querySelectorAll('#main [data-id]');
                          for (const el of nodes) {
                            const id = String(el.getAttribute('data-id') || '');
                            if (id.includes(groupJid)) return true;
                          }
                          return false;
                        }""",
                        raw_target,
                    )
                    active_group_match = eval_res is True
                except Exception:
                    active_group_match = False
                if not active_group_match:
                    raise ValueError(
                        f"WhatsApp Web bridge cannot navigate directly to group JID {raw_target!r}; "
                        "open the target group chat in WhatsApp Web first."
                    )
                logger.info(
                    "WhatsApp bridge: confirmed active group chat %r",
                    raw_target,
                )
            elif domain in _INDIVIDUAL_JID_DOMAINS:
                if not _PHONE_TARGET_RE.fullmatch(user_part):
                    raise ValueError(f"Invalid WhatsApp JID recipient: {raw_target!r}")
                target_num = "".join(ch for ch in user_part if ch.isdigit())
                if not target_num:
                    raise ValueError(f"Invalid WhatsApp JID recipient: {raw_target!r}")
                send_url = f"https://web.whatsapp.com/send?phone={quote(target_num)}"
                logger.debug(
                    "WhatsApp bridge navigating to individual JID target: %s",
                    target_num,
                )
                await self._page.goto(send_url, wait_until="domcontentloaded")
            else:
                raise ValueError(f"Unsupported WhatsApp JID recipient: {raw_target!r}")
        else:
            if not _PHONE_TARGET_RE.fullmatch(raw_target):
                raise ValueError(
                    f"Unsupported non-numeric WhatsApp recipient: {raw_target!r}. "
                    "Provide a numeric phone number or WhatsApp JID."
                )
            target_num = "".join(ch for ch in raw_target if ch.isdigit())
            if not target_num:
                raise ValueError(
                    f"Unsupported non-numeric WhatsApp recipient: {raw_target!r}. "
                    "Provide a numeric phone number or WhatsApp JID."
                )
            send_url = f"https://web.whatsapp.com/send?phone={quote(target_num)}"
            logger.debug("WhatsApp bridge navigating to numeric target: %s", target_num)
            await self._page.goto(send_url, wait_until="domcontentloaded")

        try:
            # Wait for chat UI elements
            await self._page.wait_for_selector(
                f"{self.SELECTORS['footer_composer']}, {self.SELECTORS['main_header']}",
                timeout=15000,
            )

            # Log current active chat for debugging
            current_active = await self._page.evaluate(
                f"() => {{ const h = document.querySelector('{self.SELECTORS['chat_header']}'); return h ? h.getAttribute('title') : 'Unknown'; }}"
            )
            logger.info(
                "WhatsApp bridge: active chat identified as %r (requested: %r)",
                current_active,
                raw_target,
            )

            return await self._page.wait_for_selector(
                self.SELECTORS["footer_composer"], timeout=5000
            )
        except Exception as exc:
            logger.warning(
                "WhatsApp bridge failed to confirm open chat for %r: %s",
                raw_target,
                exc,
            )
            return None

    async def send_text(self, to: str, text: str) -> None:
        if self._page is None:
            raise RuntimeError("WhatsApp Web is not initialized")

        message = str(text or "")
        composer = await self._ensure_chat_open(to)

        if not composer:
            raise RuntimeError(f"Could not open or find chat for {to}")

        try:
            # If we navigated via URL with &text=, it might be filled, but ensure_chat_open
            # currently uses base URL. We fill manually for robustness.
            await composer.click()
            await composer.fill("")
            await composer.type(message)

            # Remember for echo cancellation BEFORE we send
            self._remember_bot_message(message)
            await composer.press("Enter")
            logger.info("WhatsApp bridge text sent to %s", to)
        except Exception as exc:
            logger.error("WhatsApp bridge send_text failed: %s", exc)
            raise

    async def send_media(
        self, to: str, media_paths: list[str], caption: str = ""
    ) -> None:
        if self._page is None:
            raise RuntimeError("WhatsApp Web is not initialized")
        if not media_paths:
            return

        composer = await self._ensure_chat_open(to)
        if not composer:
            raise RuntimeError(
                f"Could not open or find chat for {to} for media delivery"
            )

        try:
            # 1. Click Attach
            attach_btn = await self._page.wait_for_selector(
                self.SELECTORS["attach_btn"], timeout=15000
            )
            await self._click_with_fallback(attach_btn, label="attach button")

            # 2. Set files on the hidden input
            file_input = await self._page.wait_for_selector(
                self.SELECTORS["file_input"], timeout=5000, state="attached"
            )

            resolved_paths = []
            for p in media_paths:
                abs_p = str(Path(p).expanduser().resolve())
                if Path(abs_p).exists():
                    resolved_paths.append(abs_p)
                else:
                    logger.warning(
                        "WhatsApp bridge media path does not exist: %s", abs_p
                    )

            if not resolved_paths:
                raise FileNotFoundError(
                    "None of the provided media paths exist locally"
                )

            await file_input.set_input_files(resolved_paths)
            logger.info(
                "WhatsApp bridge: files attached, waiting for preview/caption box"
            )

            # 3. Handle caption and wait for preview
            # We wait for the caption box OR the preview container to ensure UI has switched
            try:
                await self._page.wait_for_selector(
                    f"{self.SELECTORS['caption_box']}, {self.SELECTORS['media_preview']}",
                    timeout=15000,
                )
                logger.info("WhatsApp bridge: media preview/caption box appeared")
            except Exception:
                logger.warning(
                    "WhatsApp bridge: media preview did not appear within 15s, proceeding anyway"
                )

            if caption:
                caption_box = await self._page.wait_for_selector(
                    self.SELECTORS["caption_box"], timeout=5000
                )
                await caption_box.fill(str(caption))
            if caption:
                self._remember_bot_message(caption)

            # 4. Send media immediately with bounded retries and completion checks.
            await self._dispatch_media_send(to)

        except Exception as exc:
            logger.error("WhatsApp bridge send_media failed: %s", exc)
            raise

    async def _is_ready(self) -> bool:
        if self._page is None:
            return False
        script = """
        () => {
          const app = document.querySelector('#app');
          if (!app) return false;
          const hasSearch = !!document.querySelector('div[contenteditable="true"][data-tab]');
          const hasSidebar = !!document.querySelector('aside');
          return hasSearch || hasSidebar;
        }
        """
        try:
            return bool(await self._page.evaluate(script))
        except Exception:
            return False

    async def _poll_incoming(self) -> None:
        while True:
            try:
                if self._page is None:
                    await asyncio.sleep(2.0)
                    continue
                payload = await self._page.evaluate(
                    """
                    () => {
                      const titleNode = document.querySelector('header span[title]');
                      const sender = titleNode ? titleNode.getAttribute('title') : '';
                      const wraps = [...document.querySelectorAll('div.copyable-text[data-pre-plain-text], div[data-id] div.copyable-text')];
                      const lastWrap = wraps[wraps.length - 1];
                      if (!lastWrap) return null;
                      const bubble = lastWrap.closest('div.message-in, div.message-out');
                      const wrapWithId = lastWrap.closest('div[data-id]');
                      const id = (wrapWithId && wrapWithId.getAttribute('data-id')) || lastWrap.getAttribute('data-id') || '';
                      let jid = '';
                      if (id) {
                        const m = id.match(/(\\d+@(?:c\\.us|s\\.us|c\\.whatsapp\\.net|s\\.whatsapp\\.net))/);
                        if (m && m[1]) jid = m[1];
                      }
                      let pn = '';
                      if (jid) {
                        pn = jid.split('@')[0].replace(/\\D+/g, '');
                      }
                      const textNode =
                        lastWrap.querySelector('span.selectable-text') ||
                        lastWrap.querySelector('span[dir="ltr"]') ||
                        lastWrap.querySelector('span[dir="auto"]');
                      let text = (textNode ? textNode.innerText : lastWrap.innerText || '').trim();
                      const videoNode = lastWrap.querySelector('video');
                      const imageNode = lastWrap.querySelector('img[src], canvas');
                      const mediaType = videoNode ? 'video' : (imageNode ? 'image' : '');
                      const mediaRefs = [];
                      if (mediaType && id) {
                        mediaRefs.push(`wa-bridge-media:${mediaType}:${id}`);
                      }
                      if (!text && mediaType) {
                        text = `[${mediaType} message]`;
                      }
                      if (!text) return null;
                      const direction = bubble && bubble.classList.contains('message-out') ? 'out' : 'in';
                      return { id, text, sender, jid, pn, direction, mediaType, media: mediaRefs };
                    }
                    """
                )
                if isinstance(payload, dict):
                    msg_id = str(payload.get("id", "") or "")
                    text = str(payload.get("text", "") or "")
                    sender_title = str(payload.get("sender", "") or "")
                    sender_jid = str(payload.get("jid", "") or "")
                    sender_pn = str(payload.get("pn", "") or "")
                    direction = (
                        str(payload.get("direction", "in") or "in").strip().lower()
                    )
                    media_type = str(payload.get("mediaType", "") or "").strip().lower()
                    media = payload.get("media")
                    if isinstance(media, str):
                        media = [media]
                    if not isinstance(media, list):
                        media = []

                    key = msg_id or f"{sender_jid or sender_pn or sender_title}:{text}"
                    is_new = key and key != self._last_seen_id

                    if direction == "out" and self._is_recent_bot_message(text):
                        if is_new:
                            self._last_seen_id = key
                        await asyncio.sleep(1.0)
                        continue

                    sender = sender_jid or sender_pn or sender_title
                    chat_id = sender_pn or sender_jid or sender_title

                    if is_new:
                        self._last_seen_id = key
                        self._last_activity_ts = asyncio.get_running_loop().time()
                        logger.info(
                            "WhatsApp Playwright detected message direction=%s sender=%s chat_id=%s",
                            direction,
                            sender or sender_title,
                            chat_id,
                        )
                        await self._on_event(
                            {
                                "type": "message",
                                "id": key,
                                "sender": sender,
                                "chat_id": chat_id,
                                "pn": sender_pn,
                                "content": text,
                                "media_type": media_type,
                                "media": media,
                                "timestamp": int(asyncio.get_running_loop().time()),
                                "isGroup": False,
                                "direction": direction,
                            }
                        )
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.debug("WhatsApp Playwright poll error: %s", exc)
            now = asyncio.get_running_loop().time()
            if now - self._last_activity_ts > 60.0:
                self._last_activity_ts = now
                logger.info(
                    "WhatsApp Playwright polling active; no new messages detected in the last 60s"
                )
            await asyncio.sleep(2.0)

    def _remember_bot_message(self, text: str) -> None:
        content = self._normalize_content(text)
        if not content:
            return
        now = asyncio.get_running_loop().time()
        self._recent_bot_messages.append((now, content))
        cutoff = now - 60.0  # Keep for 60s
        self._recent_bot_messages = [
            (ts, body) for ts, body in self._recent_bot_messages if ts >= cutoff
        ]

    def _is_recent_bot_message(self, text: str) -> bool:
        content = self._normalize_content(text)
        if not content:
            return False
        now = asyncio.get_running_loop().time()
        keep: list[tuple[float, str]] = []
        matched = False

        logger.debug(
            "WhatsApp bridge checking echo content=%r cache_size=%d",
            content[:50],
            len(self._recent_bot_messages),
        )
        for ts, body in self._recent_bot_messages:
            if not matched and body == content and now - ts <= 30.0:
                logger.debug("WhatsApp bridge echo match found for %r", content[:50])
                matched = True
                continue
            if now - ts <= 60.0:
                keep.append((ts, body))

        self._recent_bot_messages = keep
        return matched

    async def _emit_qr_if_available(self, *, force: bool) -> None:
        if self._page is None:
            return
        try:
            qr_ref = await self._page.evaluate(
                """
                () => {
                  const node = document.querySelector('div[data-ref]');
                  if (!node) return '';
                  return String(node.getAttribute('data-ref') || '');
                }
                """
            )
        except Exception:
            qr_ref = ""
        qr_ref = str(qr_ref or "").strip()
        if not qr_ref:
            if force:
                await self._on_event({"type": "qr", "qr": "open_browser_and_scan"})
            return
        if not force and qr_ref == self._last_qr_ref:
            return
        self._last_qr_ref = qr_ref
        logger.info("WhatsApp Playwright QR payload refreshed")
        await self._on_event({"type": "qr", "qr": qr_ref})


class WhatsAppPythonBridge:
    """Embedded Python WebSocket bridge for WhatsAppChannel bridge mode."""

    _AUTH_TIMEOUT_SECONDS: float = 10.0

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 3001,
        token: str = "",
        session_dir: str = "~/.annolid/whatsapp-web-session",
        headless: bool = False,
        allowed_media_roots: Optional[list[str | Path]] = None,
        auth_timeout_s: Optional[float] = None,
    ) -> None:
        self.host = str(host or "127.0.0.1")
        self.port = int(port or 3001)
        self.token = str(token or "")
        self.session_dir = str(session_dir or "~/.annolid/whatsapp-web-session")
        self.headless = bool(headless)
        self._auth_timeout_s = (
            max(0.05, float(auth_timeout_s))
            if auth_timeout_s is not None
            else float(self._AUTH_TIMEOUT_SECONDS)
        )
        self._allowed_media_roots: tuple[Path, ...] = tuple(
            Path(r).expanduser().resolve() for r in (allowed_media_roots or [])
        )
        self._clients: set[Any] = set()
        self._server = None
        self._provider_task: Optional[asyncio.Task[None]] = None
        self._provider_started = False
        self._recent_events: list[dict[str, Any]] = []
        self._provider = _PlaywrightWhatsAppProvider(
            session_dir=self.session_dir,
            headless=self.headless,
            on_event=self._broadcast,
        )

    @staticmethod
    def _validate_websockets_compat(websockets_module: Any) -> None:
        version = str(getattr(websockets_module, "__version__", "") or "").strip()
        major_text = version.split(".", 1)[0]
        try:
            major = int(major_text)
        except (TypeError, ValueError):
            major = 0
        if major < 12:
            raise RuntimeError(
                "Embedded WhatsApp bridge requires websockets>=12 on Python 3.13+. "
                f"Detected websockets {version or 'unknown'}. "
                'Upgrade with: pip install "websockets>=12,<16"'
            )

    @property
    def bridge_url(self) -> str:
        return f"ws://{self.host}:{self.port}"

    def _validate_media_paths(self, media_paths: list[str]) -> list[str]:
        roots = self._allowed_media_roots
        if not roots:
            raise PermissionError(
                "WhatsApp bridge refused media delivery: no allowed_media_roots configured."
            )
        validated: list[str] = []
        for raw in media_paths:
            resolved = Path(str(raw)).expanduser().resolve()
            if not any(
                resolved == root or resolved.is_relative_to(root) for root in roots
            ):
                raise PermissionError(
                    f"WhatsApp bridge refused media path outside allowed roots: {resolved}"
                )
            if not resolved.is_file():
                raise FileNotFoundError(
                    f"WhatsApp bridge media path is not an existing file: {resolved}"
                )
            validated.append(str(resolved))
        return validated

    @staticmethod
    def _reject_browser_origin(connection, request):  # type: ignore[no-untyped-def]
        """Reject cross-site browser WebSocket connections carrying an Origin header."""
        headers = getattr(request, "headers", None)
        origin = ""
        if headers is not None and hasattr(headers, "get"):
            origin = str(headers.get("Origin") or "").strip()
        if origin:
            from http import HTTPStatus

            return connection.respond(
                HTTPStatus.FORBIDDEN, "Browser Origin not permitted on local bridge.\n"
            )
        return None

    async def start(self) -> str:
        if not is_loopback_host(self.host) and not self.token.strip():
            raise RuntimeError(
                f"Refusing to bind WhatsApp Python bridge on non-loopback host {self.host!r} "
                "without an authentication token (set tools.whatsapp.bridge_token)."
            )
        try:
            import websockets
        except Exception as exc:
            raise RuntimeError(
                f"websockets package is required for bridge mode: {exc}"
            ) from exc
        self._validate_websockets_compat(websockets)
        try:
            self._server = await websockets.serve(
                self._on_client,
                self.host,
                self.port,
                process_request=self._reject_browser_origin,
            )
        except TypeError as exc:
            raise RuntimeError(
                "websockets.serve must support process_request for browser Origin CSRF protection."
            ) from exc
        logger.info("Embedded WhatsApp Python bridge started on %s", self.bridge_url)
        return self.bridge_url

    async def stop(self) -> None:
        self._provider_started = False
        task = self._provider_task
        self._provider_task = None
        if task is not None:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        await self._provider.stop()
        server = self._server
        self._server = None
        if server is not None:
            server.close()
            await server.wait_closed()
        for client in list(self._clients):
            try:
                await client.close()
            except _websocket_close_errors():
                logger.debug(
                    "Failed closing WhatsApp bridge websocket client during stop",
                    exc_info=True,
                )
        self._clients.clear()

    async def _replay_recent_events_to(self, websocket) -> None:
        if not self._recent_events:
            return
        for event in self._recent_events[-5:]:
            payload = json.dumps(event)
            try:
                await websocket.send(payload)
            except Exception:
                self._clients.discard(websocket)
                return

    async def _on_client(self, websocket) -> None:
        import hmac

        authed = not self.token
        if authed:
            self._clients.add(websocket)
        try:
            ws_iter = websocket.__aiter__()
            if authed:
                await self._ensure_provider_started()
                await self._replay_recent_events_to(websocket)
            else:
                deadline = asyncio.get_running_loop().time() + self._auth_timeout_s
                while not authed:
                    remaining = deadline - asyncio.get_running_loop().time()
                    if remaining <= 0:
                        try:
                            await websocket.close(code=4008, reason="Auth timeout")
                        except _websocket_close_errors():
                            logger.debug(
                                "Failed closing unauthenticated WhatsApp bridge client on deadline",
                                exc_info=True,
                            )
                        return
                    try:
                        raw = await asyncio.wait_for(
                            ws_iter.__anext__(),
                            timeout=remaining,
                        )
                    except StopAsyncIteration:
                        return
                    except asyncio.TimeoutError:
                        try:
                            await websocket.close(code=4008, reason="Auth timeout")
                        except _websocket_close_errors():
                            logger.debug(
                                "Failed closing unauthenticated WhatsApp bridge client on auth timeout",
                                exc_info=True,
                            )
                        return
                    data = self._parse_json(raw)
                    if data is None:
                        continue
                    msg_type = str(data.get("type", "") or "").strip().lower()
                    token_value = str(data.get("token", ""))
                    if msg_type == "auth" and hmac.compare_digest(
                        token_value, str(self.token)
                    ):
                        authed = True
                        self._clients.add(websocket)
                        await self._ensure_provider_started()
                        await self._replay_recent_events_to(websocket)
                    else:
                        try:
                            await websocket.close(
                                code=4003, reason="Invalid bridge token"
                            )
                        except _websocket_close_errors():
                            logger.debug(
                                "Failed closing WhatsApp bridge client after invalid token",
                                exc_info=True,
                            )
                        return

            while True:
                try:
                    raw = await ws_iter.__anext__()
                except StopAsyncIteration:
                    break
                data = self._parse_json(raw)
                if data is None:
                    continue
                msg_type = str(data.get("type", "") or "").strip().lower()
                if msg_type == "send":
                    to = str(data.get("to", "") or "")
                    text = str(data.get("text", "") or "")
                    try:
                        await self._provider.send_text(to, text)
                        await websocket.send(json.dumps({"type": "sent", "to": to}))
                    except Exception as exc:
                        await websocket.send(
                            json.dumps({"type": "error", "error": str(exc)})
                        )
                elif msg_type == "send_media":
                    to = str(data.get("to", "") or "")
                    caption = str(data.get("caption", "") or "")
                    media = data.get("media", []) or []
                    if isinstance(media, str):
                        media = [media]
                    try:
                        safe_media = self._validate_media_paths(
                            [str(item) for item in media]
                        )
                        await self._provider.send_media(to, safe_media, caption)
                        await websocket.send(
                            json.dumps({"type": "sent_media", "to": to})
                        )
                    except Exception as exc:
                        await websocket.send(
                            json.dumps({"type": "error", "error": str(exc)})
                        )
        finally:
            self._clients.discard(websocket)

    async def _broadcast(self, event: dict[str, Any]) -> None:
        if isinstance(event, dict):
            self._recent_events.append(dict(event))
            self._recent_events = self._recent_events[-20:]
        if not self._clients:
            return
        payload = json.dumps(event)
        dead = []
        for client in list(self._clients):
            try:
                await client.send(payload)
            except Exception:
                dead.append(client)
        for client in dead:
            self._clients.discard(client)

    async def _ensure_provider_started(self) -> None:
        if self._provider_started:
            return
        self._provider_started = True

        async def _runner() -> None:
            try:
                await self._provider.start()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                await self._broadcast({"type": "error", "error": str(exc)})

        self._provider_task = asyncio.create_task(_runner())

    def _parse_json(self, raw: Any) -> Optional[dict[str, Any]]:
        try:
            payload = json.loads(raw if isinstance(raw, str) else raw.decode("utf-8"))
        except Exception:
            return None
        if not isinstance(payload, dict):
            return None
        return payload


__all__ = ["WhatsAppPythonBridge"]
