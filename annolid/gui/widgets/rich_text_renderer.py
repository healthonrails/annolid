from __future__ import annotations

import base64
from collections import OrderedDict
import html
from html.parser import HTMLParser
import io
import logging
import re
import threading
from typing import Any, ClassVar, Dict, List, Match, Optional, Tuple
from urllib.parse import urlparse

from qtpy import QtGui

logger = logging.getLogger(__name__)

try:
    from markdown_it import MarkdownIt  # type: ignore

    try:
        from markdown_it.extensions.tasklists import tasklists  # type: ignore
    except ImportError:  # pragma: no cover - optional dependency
        tasklists = None  # type: ignore
except ImportError:  # pragma: no cover - optional dependency
    MarkdownIt = None  # type: ignore
    tasklists = None  # type: ignore

try:
    import markdown  # type: ignore
except ImportError:  # pragma: no cover - optional dependency
    markdown = None  # type: ignore

try:
    import bleach  # type: ignore
    from bleach.sanitizer import CSSSanitizer  # type: ignore
except ImportError:  # pragma: no cover - optional dependency
    bleach = None  # type: ignore
    CSSSanitizer = None  # type: ignore


_FENCED_CODE_RE = re.compile(
    r"(^```[^\n]*\n[\s\S]*?^```[ \t]*$|^~~~[^\n]*\n[\s\S]*?^~~~[ \t]*$)",
    re.MULTILINE,
)
_INLINE_CODE_RE = re.compile(r"(`+)([^`\n]+?)\1")
_BLOCK_DOLLAR_MATH_RE = re.compile(r"(?<!\\)\$\$(.+?)(?<!\\)\$\$", re.DOTALL)
_BLOCK_BRACKET_MATH_RE = re.compile(r"(?<!\\)\\\[(.+?)(?<!\\)\\\]", re.DOTALL)
_INLINE_DOLLAR_MATH_RE = re.compile(r"(?<!\\)\$(?!\$)(?!\s)([^\n$]+?)(?<!\s)(?<!\\)\$")
_INLINE_PAREN_MATH_RE = re.compile(r"(?<!\\)\\\((.+?)(?<!\\)\\\)", re.DOTALL)
_PRE_TAG_RE = re.compile(r"<pre(?![^>]*style=)([^>]*)>")
_CODE_TAG_RE = re.compile(r"<code(?![^>]*style=)([^>]*)>")
_BLOCKQUOTE_TAG_RE = re.compile(r"<blockquote(?![^>]*style=)([^>]*)>")
_LIST_TAG_RE = re.compile(r"<(ul|ol)(?![^>]*style=)([^>]*)>")
_PAREN_STAR_RE = re.compile(r"(?<!\\)\((\s*)\*(?!\*)")
_PAREN_BOLD_STAR_RE = re.compile(r"(?<=\()\*(?=\s*\*\*)")
_EXCESS_NEWLINES_RE = re.compile(r"\n{3,}")
_MULTILINE_GROUP_RE = re.compile(r"^\(\s*(.+?)\s*\)\s*$", re.DOTALL)
_THINK_TAG_RE = re.compile(r"</?think[^>]*>", re.IGNORECASE)

_LATEX_CACHE_LIMIT = 256
_RENDER_CACHE_LIMIT = 128
_LATEX_IMAGE_CACHE: "OrderedDict[Tuple[str, int, int, bool, str], Optional[str]]" = (
    OrderedDict()
)
_LATEX_CACHE_LOCK = threading.Lock()


class RichTextRenderer:
    """Convert Markdown (with cached LaTeX support) into sanitized styled HTML."""

    _LIGHT_TEXT_COLOR = "#1f2328"
    _DARK_TEXT_COLOR = "#e7e8ea"

    _SAFE_HTML_TAGS = frozenset(
        {
            "a",
            "abbr",
            "acronym",
            "b",
            "blockquote",
            "br",
            "code",
            "del",
            "div",
            "em",
            "h1",
            "h2",
            "h3",
            "h4",
            "h5",
            "h6",
            "hr",
            "i",
            "img",
            "input",
            "li",
            "ol",
            "p",
            "pre",
            "s",
            "span",
            "strong",
            "table",
            "tbody",
            "td",
            "th",
            "thead",
            "tr",
            "u",
            "ul",
        }
    )
    _DROP_CONTENT_TAGS = frozenset(
        {"script", "style", "iframe", "object", "embed", "applet", "svg", "math"}
    )
    _VOID_HTML_TAGS = frozenset({"br", "hr", "img", "input"})
    _SAFE_HTML_ATTRS: ClassVar[Dict[str, frozenset[str]]] = {
        "a": frozenset({"href", "title", "rel", "class", "style"}),
        "img": frozenset({"src", "alt", "style", "class"}),
        "input": frozenset({"type", "checked", "disabled", "class"}),
        "div": frozenset({"class", "style"}),
        "span": frozenset({"class", "style"}),
        "p": frozenset({"class", "style"}),
        "code": frozenset({"class", "style"}),
        "pre": frozenset({"class", "style"}),
        "td": frozenset({"align", "class", "style"}),
        "th": frozenset({"align", "class", "style"}),
        "ul": frozenset({"class", "style"}),
        "ol": frozenset({"class", "style"}),
        "li": frozenset({"class", "style"}),
        "blockquote": frozenset({"class", "style"}),
        "table": frozenset({"class", "style"}),
    }
    _SAFE_CSS_PROPERTIES = frozenset(
        {
            "color",
            "background-color",
            "font-family",
            "font-size",
            "font-weight",
            "font-style",
            "text-align",
            "margin",
            "padding",
            "border",
            "border-radius",
            "line-height",
            "border-collapse",
            "border-spacing",
            "width",
            "max-width",
            "height",
            "max-height",
            "overflow",
            "overflow-x",
            "display",
            "flex-direction",
            "gap",
            "align-self",
            "justify-content",
            "white-space",
        }
    )

    def __init__(self) -> None:
        self._list_style = "margin: 6px 0 6px 18px;"
        self._code_style = (
            "background-color:#f0f0f0; border-radius:4px; padding:2px 4px; "
            "font-family:'JetBrains Mono','Consolas','Courier New',monospace;"
        )
        self._pre_style = (
            "background-color:#f5f5f5; border-radius:8px; padding:12px; "
            "font-family:'JetBrains Mono','Consolas','Courier New',monospace; "
            "font-size:13px; overflow-x:auto;"
        )
        self._blockquote_style = (
            "margin: 8px 0; padding: 6px 12px; border-left: 4px solid #d0d7de; "
            "color:#57606a; background-color:#f6f8fa; border-radius: 0 6px 6px 0;"
        )
        self._dark_code_style = (
            "background-color:#262a33; color:#e7e8ea; border-radius:4px; padding:2px 4px; "
            "font-family:'JetBrains Mono','Consolas','Courier New',monospace;"
        )
        self._dark_pre_style = (
            "background-color:#1a1d23; color:#e7e8ea; border-radius:8px; padding:12px; "
            "font-family:'JetBrains Mono','Consolas','Courier New',monospace; "
            "font-size:13px; overflow-x:auto;"
        )
        self._dark_blockquote_style = (
            "margin: 8px 0; padding: 6px 12px; border-left: 4px solid #444c56; "
            "color:#9ea4af; background-color:#1a1d23; border-radius: 0 6px 6px 0;"
        )
        self._md = self._build_markdown_engine()
        self._css_sanitizer = (
            CSSSanitizer(
                allowed_css_properties=set(self._SAFE_CSS_PROPERTIES),
                allow_hyphenated_properties=True,
            )
            if CSSSanitizer is not None
            else None
        )
        self._bleach_allowed_tags, self._bleach_allowed_attrs = (
            self._build_bleach_allowlists()
        )
        self._render_cache: "OrderedDict[Tuple[str, bool, str], str]" = OrderedDict()

    # ------------------------------------------------------------------ public
    def clear_cache(self) -> None:
        """Clear the instance-level rendered HTML cache."""
        self._render_cache.clear()

    def render(
        self,
        text: str,
        *,
        dark_mode: bool = False,
        text_color: Optional[str] = None,
    ) -> str:
        """Render Markdown text (with optional LaTeX) into sanitized styled HTML."""
        if not text:
            return ""

        resolved_color = (
            text_color
            if text_color
            else (self._DARK_TEXT_COLOR if dark_mode else self._LIGHT_TEXT_COLOR)
        )
        cache_key = (text, bool(dark_mode), resolved_color)
        cached = self._render_cache.get(cache_key)
        if cached is not None:
            self._render_cache.move_to_end(cache_key)
            return cached

        sanitized_text, literal_tokens = self._preprocess(text)
        sanitized_text, special_tokens = self._extract_special_tags(sanitized_text)
        processed_text, placeholders = self._extract_math_placeholders(
            sanitized_text, text_color=resolved_color
        )
        html_content = self._convert_markdown_to_html(
            processed_text, raw_text=sanitized_text
        )

        for token, data in placeholders.items():
            if data["block"]:
                pattern = re.compile(
                    rf"<p[^>]*>\s*{re.escape(token)}\s*</p>", re.IGNORECASE
                )
                html_content, replaced = pattern.subn(
                    lambda _match, replacement=data["html"]: replacement, html_content
                )
                if not replaced:
                    html_content = html_content.replace(token, data["html"])
            else:
                html_content = html_content.replace(token, data["html"])

        html_content = self._style_rich_html(html_content, dark_mode=dark_mode)

        for token, value in literal_tokens.items():
            html_content = html_content.replace(token, value)
            html_content = html_content.replace(html.escape(token, quote=False), value)

        for token, value in special_tokens.items():
            html_content = html_content.replace(token, value)
            html_content = html_content.replace(html.escape(token, quote=False), value)

        self._render_cache[cache_key] = html_content
        if len(self._render_cache) > _RENDER_CACHE_LIMIT:
            self._render_cache.popitem(last=False)
        return html_content

    # ------------------------------------------------------------ helpers
    @staticmethod
    def escape_html(text: Optional[str]) -> str:
        if text is None:
            return ""
        return html.escape(text, quote=True)

    def _build_markdown_engine(self) -> Optional["MarkdownIt"]:
        if MarkdownIt is None:
            return None

        md = MarkdownIt(
            "commonmark", {"html": False, "typographer": True, "linkify": True}
        )
        md = md.enable("table").enable("strikethrough")
        if tasklists is not None:
            md = md.use(tasklists, clickable_checkbox=False)
        return md

    @staticmethod
    def _build_bleach_allowlists() -> Tuple[
        Optional[set[str]], Optional[Dict[str, Any]]
    ]:
        if bleach is None:
            return None, None
        allowed_tags = set(bleach.sanitizer.ALLOWED_TAGS).union(
            {
                "p",
                "pre",
                "code",
                "img",
                "h1",
                "h2",
                "h3",
                "h4",
                "h5",
                "h6",
                "table",
                "thead",
                "tbody",
                "tr",
                "th",
                "td",
                "blockquote",
                "div",
                "span",
                "del",
                "hr",
                "br",
            }
        )
        base_attrs: Dict[str, Any] = dict(bleach.sanitizer.ALLOWED_ATTRIBUTES)

        def _extend(tag: str, attrs: List[str]) -> None:
            base_attrs[tag] = sorted(set(list(base_attrs.get(tag, [])) + attrs))

        for tag in (
            "div",
            "span",
            "p",
            "code",
            "pre",
            "ul",
            "ol",
            "li",
            "blockquote",
            "table",
        ):
            _extend(tag, ["class", "style"])
        _extend("img", ["src", "alt", "style", "class"])
        _extend("a", ["href", "title", "rel", "class", "style"])
        _extend("td", ["align", "class", "style"])
        _extend("th", ["align", "class", "style"])
        return allowed_tags, base_attrs

    @classmethod
    def _sanitize_url_attr(cls, raw_url: str, *, allow_data_image: bool) -> str:
        candidate = str(raw_url or "").strip()
        if not candidate:
            return "#"
        if candidate.startswith("#"):
            return candidate
        lowered = candidate.lower()
        if allow_data_image and lowered.startswith("data:image/png;base64,"):
            return candidate
        parsed = urlparse(candidate)
        if parsed.scheme.lower() in {"http", "https", "mailto"}:
            return candidate
        return "#"

    @classmethod
    def _sanitize_style_attr(cls, raw_style: str) -> str:
        safe_decls: list[str] = []
        for decl in str(raw_style or "").split(";"):
            if ":" not in decl:
                continue
            prop, val = decl.split(":", 1)
            prop_name = prop.strip().lower()
            val_text = val.strip()
            if not prop_name or not val_text:
                continue
            if prop_name not in cls._SAFE_CSS_PROPERTIES:
                continue
            lowered_val = val_text.lower()
            if any(
                token in lowered_val
                for token in (
                    "url(",
                    "expression(",
                    "javascript:",
                    "vbscript:",
                    "@import",
                )
            ):
                continue
            safe_decls.append(f"{prop_name}:{val_text}")
        return "; ".join(safe_decls)

    @classmethod
    def _fallback_sanitize_html(cls, html_content: str) -> str:
        """Stdlib HTML allowlist sanitizer used when optional ``bleach`` is absent."""

        class _SafeHtmlSanitizer(HTMLParser):
            def __init__(self) -> None:
                super().__init__(convert_charrefs=False)
                self.parts: list[str] = []
                self._skip_depth = 0

            def handle_starttag(
                self, tag: str, attrs: list[tuple[str, Optional[str]]]
            ) -> None:
                tag_low = tag.lower()
                if tag_low in cls._DROP_CONTENT_TAGS:
                    self._skip_depth += 1
                    return
                if self._skip_depth > 0 or tag_low not in cls._SAFE_HTML_TAGS:
                    return
                allowed = cls._SAFE_HTML_ATTRS.get(tag_low, frozenset())
                rendered_attrs: list[str] = []
                if tag_low == "input":
                    attr_map = {k.lower(): (v or "") for k, v in attrs}
                    if attr_map.get("type", "").strip().lower() != "checkbox":
                        return
                for raw_name, raw_val in attrs:
                    attr_name = raw_name.lower()
                    if attr_name not in allowed:
                        continue
                    val = "" if raw_val is None else str(raw_val)
                    if attr_name == "href":
                        val = cls._sanitize_url_attr(val, allow_data_image=False)
                    elif attr_name == "src":
                        val = cls._sanitize_url_attr(val, allow_data_image=True)
                    elif attr_name == "style":
                        val = cls._sanitize_style_attr(val)
                        if not val:
                            continue
                    if raw_val is None and attr_name in {"checked", "disabled"}:
                        rendered_attrs.append(f" {attr_name}")
                    else:
                        rendered_attrs.append(
                            f' {attr_name}="{html.escape(val, quote=True)}"'
                        )
                self.parts.append(f"<{tag_low}{''.join(rendered_attrs)}>")

            def handle_startendtag(
                self, tag: str, attrs: list[tuple[str, Optional[str]]]
            ) -> None:
                self.handle_starttag(tag, attrs)

            def handle_endtag(self, tag: str) -> None:
                tag_low = tag.lower()
                if tag_low in cls._DROP_CONTENT_TAGS:
                    if self._skip_depth > 0:
                        self._skip_depth -= 1
                    return
                if (
                    self._skip_depth > 0
                    or tag_low not in cls._SAFE_HTML_TAGS
                    or tag_low in cls._VOID_HTML_TAGS
                ):
                    return
                self.parts.append(f"</{tag_low}>")

            def handle_data(self, data: str) -> None:
                if self._skip_depth == 0:
                    self.parts.append(html.escape(data, quote=False))

            def handle_entityref(self, name: str) -> None:
                if self._skip_depth == 0:
                    self.parts.append(f"&{name};")

            def handle_charref(self, name: str) -> None:
                if self._skip_depth == 0:
                    self.parts.append(f"&#{name};")

        parser = _SafeHtmlSanitizer()
        parser.feed(str(html_content or ""))
        parser.close()
        return "".join(parser.parts)

    def _sanitize_rendered_html(self, html_content: str) -> str:
        if bleach is None:
            return self._fallback_sanitize_html(html_content)

        if self._bleach_allowed_tags is None or self._bleach_allowed_attrs is None:
            self._bleach_allowed_tags, self._bleach_allowed_attrs = (
                self._build_bleach_allowlists()
            )
        return bleach.clean(
            html_content,
            tags=self._bleach_allowed_tags,
            attributes=self._bleach_allowed_attrs,
            css_sanitizer=self._css_sanitizer,
        )

    # ----------------------------------------------------------- latex helpers
    def _latex_to_image_base64(
        self,
        latex_string: str,
        *,
        fontsize: int,
        dpi: int,
        inline: bool,
        text_color: str = _LIGHT_TEXT_COLOR,
    ) -> Optional[str]:
        cache_key = (latex_string, int(fontsize), int(dpi), bool(inline), text_color)
        with _LATEX_CACHE_LOCK:
            if cache_key in _LATEX_IMAGE_CACHE:
                _LATEX_IMAGE_CACHE.move_to_end(cache_key)
                return _LATEX_IMAGE_CACHE[cache_key]

        try:
            from matplotlib.backends.backend_agg import FigureCanvasAgg
            from matplotlib.figure import Figure
        except ImportError:
            return None

        result: Optional[str] = None
        fig = None
        try:
            if inline:
                width = max(1.6, 0.085 * len(latex_string) + 0.6)
                height = 0.8
            else:
                width = max(2.8, 0.12 * len(latex_string) + 1.2)
                line_breaks = latex_string.count("\\\\") + latex_string.count("\n")
                height = max(1.2, 0.9 + 0.25 * line_breaks)

            fig = Figure(figsize=(width, height), dpi=dpi)
            FigureCanvasAgg(fig)
            fig.patch.set_alpha(0.0)
            fig.text(
                0.5,
                0.5,
                rf"${latex_string}$",
                fontsize=fontsize,
                color=text_color,
                ha="center",
                va="center",
            )

            buf = io.BytesIO()
            fig.savefig(
                buf,
                format="png",
                bbox_inches="tight",
                pad_inches=0.1,
                transparent=True,
            )
            result = base64.b64encode(buf.getvalue()).decode("utf-8")
        except Exception as exc:  # pragma: no cover - rendering failure path
            logger.debug("Error rendering LaTeX %r: %s", latex_string, exc)
            result = None
        finally:
            if fig is not None:
                fig.clear()

        with _LATEX_CACHE_LOCK:
            _LATEX_IMAGE_CACHE[cache_key] = result
            if len(_LATEX_IMAGE_CACHE) > _LATEX_CACHE_LIMIT:
                _LATEX_IMAGE_CACHE.popitem(last=False)
        return result

    def _render_latex_html(
        self,
        latex_string: str,
        inline: bool,
        *,
        text_color: str = _LIGHT_TEXT_COLOR,
    ) -> str:
        base64_data = self._latex_to_image_base64(
            latex_string,
            fontsize=14 if inline else 20,
            dpi=220,
            inline=inline,
            text_color=text_color,
        )
        if base64_data:
            alt_text = self.escape_html(latex_string)
            if inline:
                return (
                    '<span class="math-inline">'
                    f'<img class="math-img" alt="{alt_text}" '
                    f'src="data:image/png;base64,{base64_data}"/>'
                    "</span>"
                )
            return (
                '<div class="math-block">'
                f'<img class="math-img" alt="{alt_text}" '
                f'src="data:image/png;base64,{base64_data}"/>'
                "</div>"
            )

        return (
            '<span class="math-error">'
            f"⚠ Unable to render LaTeX: {self.escape_html(latex_string)}"
            "</span>"
        )

    def _extract_math_placeholders(
        self,
        text: str,
        *,
        text_color: str = _LIGHT_TEXT_COLOR,
    ) -> Tuple[str, Dict[str, Dict[str, Any]]]:
        placeholders: Dict[str, Dict[str, Any]] = {}
        counter = 0

        # Protect fenced and inline code spans so '$' in code is never treated as LaTeX.
        protected_code: Dict[str, str] = {}

        def stash_code(match: Match[str]) -> str:
            token = f"__ANNOLID_CODE_GUARD_{len(protected_code)}__"
            protected_code[token] = match.group(0)
            return token

        working = _FENCED_CODE_RE.sub(stash_code, text)
        working = _INLINE_CODE_RE.sub(stash_code, working)

        def store(expr: str, inline: bool) -> str:
            nonlocal counter
            token = f"__MATH_{counter}__"
            counter += 1
            placeholders[token] = {
                "html": self._render_latex_html(
                    expr, inline=inline, text_color=text_color
                ),
                "block": not inline,
            }
            return token

        def replace_block(match: Match[str]) -> str:
            return store(match.group(1).strip(), inline=False)

        def replace_inline(match: Match[str]) -> str:
            return store(match.group(1).strip(), inline=True)

        working = _BLOCK_DOLLAR_MATH_RE.sub(replace_block, working)
        working = _BLOCK_BRACKET_MATH_RE.sub(replace_block, working)
        working = _INLINE_DOLLAR_MATH_RE.sub(replace_inline, working)
        working = _INLINE_PAREN_MATH_RE.sub(replace_inline, working)

        for token, original in reversed(list(protected_code.items())):
            working = working.replace(token, original)

        return working, placeholders

    # ------------------------------------------------------------ markdown core
    def _basic_markdown_to_html(self, text: str) -> str:
        def escape_segment(segment: str) -> str:
            return html.escape(segment, quote=False)

        token_map: Dict[str, str] = {}

        def add_token(snippet: str, kind: str) -> str:
            token = f"<<ANNOLID{kind}{len(token_map)}>>"
            token_map[token] = snippet
            return token

        def replace_code(match: Match[str]) -> str:
            return add_token(
                f"<code>{escape_segment(match.group(1))}</code>",
                "CODE",
            )

        protected = re.sub(r"`([^`]+)`", replace_code, text)

        def sanitize_url(url: str) -> str:
            url = url.strip()
            if url.startswith("http://") or url.startswith("https://"):
                return html.escape(url, quote=True)
            return "#"

        def replace_image(match: Match[str]) -> str:
            alt = html.escape(match.group(1), quote=True)
            url = sanitize_url(match.group(2))
            return add_token(f'<img alt="{alt}" src="{url}"/>', "IMG")

        protected = re.sub(r"!\[([^\]]*)\]\(([^)]+)\)", replace_image, protected)

        def replace_bold(match: Match[str]) -> str:
            return add_token(
                f"<strong>{escape_segment(match.group(1))}</strong>",
                "BOLD",
            )

        def replace_strong_em(match: Match[str]) -> str:
            return add_token(
                f"<strong><em>{escape_segment(match.group(1))}</em></strong>",
                "SMEM",
            )

        protected = re.sub(r"\*\*\*(.+?)\*\*\*", replace_strong_em, protected)
        protected = re.sub(r"___(.+?)___", replace_strong_em, protected)
        protected = re.sub(r"\*\*(.+?)\*\*", replace_bold, protected)
        protected = re.sub(r"__(.+?)__", replace_bold, protected)

        def replace_italic(match: Match[str]) -> str:
            return add_token(
                f"<em>{escape_segment(match.group(1))}</em>",
                "EM",
            )

        protected = re.sub(
            r"(?<!\*)\*(?!\*)([^\n*][\s\S]*?[^\n*])\*(?!\*)",
            replace_italic,
            protected,
        )
        protected = re.sub(
            r"(?<!_)_(?!_)([^\n_][\s\S]*?[^\n_])_(?!_)",
            replace_italic,
            protected,
        )

        protected = re.sub(
            r"~~(.+?)~~",
            lambda m: f"<del>{escape_segment(m.group(1))}</del>",
            protected,
        )

        def replace_link(match: Match[str]) -> str:
            label = escape_segment(match.group(1))
            url = sanitize_url(match.group(2))
            return f'<a href="{url}">{label}</a>'

        protected = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", replace_link, protected)

        protected = re.sub(
            r"(?P<url>https?://[\w\-._~:/?#\[\]@!$&'()*+,;=%]+)",
            lambda m: f'<a href="{sanitize_url(m.group("url"))}">'
            f"{escape_segment(m.group('url'))}</a>",
            protected,
        )

        def replace_heading(match: Match[str]) -> str:
            level = len(match.group(1))
            content = escape_segment(match.group(2).strip())
            return f"<h{level}>{content}</h{level}>"

        protected = re.sub(
            r"^(#{1,6})\s+(.+)$", replace_heading, protected, flags=re.MULTILINE
        )

        blocks: List[str] = []
        buf: List[str] = []
        list_items: List[str] = []
        list_type: Optional[str] = None

        def flush_buf() -> None:
            if not buf:
                return
            paragraph = "<br/>".join(escape_segment(x) for x in buf)
            blocks.append(f"<p>{paragraph}</p>")
            buf.clear()

        def flush_list() -> None:
            nonlocal list_type
            if not list_items:
                list_type = None
                return
            tag = "ol" if list_type == "ordered" else "ul"
            blocks.append(f"<{tag}>" + "".join(list_items) + f"</{tag}>")
            list_items.clear()
            list_type = None

        for line in protected.splitlines():
            stripped = line.strip()
            if not stripped:
                flush_buf()
                flush_list()
                continue

            if stripped.startswith(">"):
                flush_buf()
                flush_list()
                content = stripped[1:].lstrip()
                blocks.append(f"<blockquote>{escape_segment(content)}</blockquote>")
                continue

            unordered = re.match(r"^[-*+]\s+(.*)$", stripped)
            ordered = re.match(r"^\d+[.)]\s+(.*)$", stripped)
            if unordered or ordered:
                flush_buf()
                desired_type = "ordered" if ordered else "unordered"
                if list_type and list_type != desired_type:
                    flush_list()
                if not list_type:
                    list_type = desired_type
                content = unordered.group(1) if unordered else ordered.group(1)
                list_items.append(f"<li>{escape_segment(content)}</li>")
                continue

            if list_type:
                flush_list()

            buf.append(line)

        flush_buf()
        flush_list()

        html_out = "".join(blocks) if blocks else escape_segment(protected)

        for token, html_snippet in token_map.items():
            html_out = html_out.replace(html.escape(token, quote=False), html_snippet)
            html_out = html_out.replace(token, html_snippet)

        return html_out

    def _convert_markdown_to_html(self, text: str, raw_text: str) -> str:
        if self._md is not None:
            try:
                rendered = self._md.render(text)
                if rendered:
                    return self._sanitize_rendered_html(rendered)
            except (ValueError, TypeError, RuntimeError, AttributeError):
                logger.debug(
                    "markdown-it render failed; trying Qt markdown fallback",
                    exc_info=True,
                )

        doc_cls = getattr(QtGui, "QTextDocument", None)
        if doc_cls is not None:
            document = doc_cls()
            set_markdown = getattr(document, "setMarkdown", None)
            if callable(set_markdown):
                try:
                    set_markdown(text)
                    html_content = document.toHtml()
                    if html_content:
                        return html_content
                except (RuntimeError, TypeError, ValueError, AttributeError):
                    logger.debug(
                        "QTextDocument.setMarkdown failed; trying fragment fallback",
                        exc_info=True,
                    )

            fragment_ctor = getattr(QtGui.QTextDocumentFragment, "fromMarkdown", None)
            if fragment_ctor is not None:
                try:
                    fragment = fragment_ctor(text)
                    html_content = fragment.toHtml()
                    if html_content:
                        return html_content
                except (RuntimeError, TypeError, ValueError, AttributeError):
                    logger.debug(
                        "QTextDocumentFragment.fromMarkdown failed; trying python-markdown fallback",
                        exc_info=True,
                    )

        if markdown is not None:
            try:
                rendered = markdown.markdown(
                    text,
                    extensions=["extra", "sane_lists", "tables", "fenced_code"],
                    output_format="html5",
                )
                if rendered:
                    return self._sanitize_rendered_html(rendered)
            except (ImportError, ValueError, TypeError, RuntimeError, AttributeError):
                logger.debug(
                    "python-markdown render failed; falling back to basic HTML converter",
                    exc_info=True,
                )

        return self._basic_markdown_to_html(raw_text)

    # ------------------------------------------------------------- styling/pre
    def _style_rich_html(self, html_content: str, *, dark_mode: bool = False) -> str:
        pre_style = self._dark_pre_style if dark_mode else self._pre_style
        code_style = self._dark_code_style if dark_mode else self._code_style
        blockquote_style = (
            self._dark_blockquote_style if dark_mode else self._blockquote_style
        )
        html_content = _PRE_TAG_RE.sub(
            lambda match: f'<pre{match.group(1)} style="{pre_style}">',
            html_content,
        )
        html_content = _CODE_TAG_RE.sub(
            lambda match: f'<code{match.group(1)} style="{code_style}">',
            html_content,
        )
        html_content = _BLOCKQUOTE_TAG_RE.sub(
            lambda match: f'<blockquote{match.group(1)} style="{blockquote_style}">',
            html_content,
        )
        html_content = _LIST_TAG_RE.sub(
            lambda match: f'<{match.group(1)}{match.group(2)} style="{self._list_style}">',
            html_content,
        )
        return html_content

    # ------------------------------------------------------------- preprocess
    def _preprocess(self, text: str) -> Tuple[str, Dict[str, str]]:
        if not text:
            return "", {}

        replacements: Dict[str, str] = {}

        def replace_parenthesized_star(match: Match[str]) -> str:
            spacing = match.group(1) or ""
            return f"({spacing}•"

        sanitized = _PAREN_STAR_RE.sub(replace_parenthesized_star, text)
        sanitized = _PAREN_BOLD_STAR_RE.sub("•", sanitized)

        if "```" not in sanitized and "~~~" not in sanitized:
            sanitized = _EXCESS_NEWLINES_RE.sub("\n\n", sanitized)

        stripped = sanitized.strip()
        multiline_group = _MULTILINE_GROUP_RE.match(stripped)
        if multiline_group and "\n" in multiline_group.group(1):
            sanitized = multiline_group.group(1).strip()

        return sanitized, replacements

    def _extract_special_tags(self, text: str) -> Tuple[str, Dict[str, str]]:
        if not text:
            return "", {}
        # Drop non-HTML tags leaked by some models (e.g., <think> ... </think>)
        text = _THINK_TAG_RE.sub("", text)
        return text, {}
