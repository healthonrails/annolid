"""Pure JavaScript snippet builders for WebViewerWidget DOM automation."""

from __future__ import annotations

import json


def build_page_text_script(limit: int) -> str:
    """Build JS to extract visible page text and tag interactive elements.

    Reads the DOM in a single pass and batches ``annolid-idx`` attribute writes
    afterward to avoid forced synchronous layout thrashing on complex pages.
    Stops descending once sufficient text beyond ``limit`` has been collected
    so huge pages remain responsive.
    """
    max_chars = max(200, min(int(limit or 8000), 200000))
    # Leave a generous buffer beyond `max_chars` so collapsing whitespace /
    # newlines does not under-fill the requested slice while still bounding
    # traversal time on massive DOM trees.
    scan_budget = max_chars + 8192
    return f"""
(() => {{
  try {{
    const interactiveTags = new Set(["A", "BUTTON", "INPUT", "TEXTAREA", "SELECT"]);
    const interactiveRoles = new Set([
      "button", "link", "menuitem", "textbox", "searchbox",
      "combobox", "checkbox", "radio", "tab", "option", "switch"
    ]);
    const skipTags = new Set(["SCRIPT", "STYLE", "NOSCRIPT", "SVG", "TEMPLATE"]);
    const blockTags = new Set([
      "DIV", "P", "H1", "H2", "H3", "H4", "H5", "H6", "LI", "TR",
      "ARTICLE", "SECTION", "NAV", "HEADER", "FOOTER", "MAIN", "ASIDE", "PRE"
    ]);
    const isInteractive = (el) => {{
      const tag = el.tagName;
      if (interactiveTags.has(tag)) return true;
      const role = (el.getAttribute("role") || "").toLowerCase();
      if (role && interactiveRoles.has(role)) return true;
      if (el.isContentEditable || el.getAttribute("contenteditable") === "true") return true;
      if (el.onclick != null || el.getAttribute("tabindex") != null) return true;
      return false;
    }};

    let nextId = 1;
    let accChars = 0;
    let hitBudget = false;
    const parts = [];
    const pendingIdx = [];

    const pushPart = (chunk) => {{
      if (!chunk) return;
      parts.push(chunk);
      accChars += chunk.length;
      if (accChars >= {scan_budget}) hitBudget = true;
    }};

    const isVisible = (el) => {{
      const style = window.getComputedStyle(el);
      if (style.display === "none" || style.visibility === "hidden" || style.opacity === "0") return false;
      if (style.display !== "contents" && el.offsetWidth === 0 && el.offsetHeight === 0) return false;
      return true;
    }};

    const traverse = (node) => {{
      if (hitBudget) return;
      if (node.nodeType === Node.TEXT_NODE) {{
        const val = node.textContent.replace(/\\s+/g, " ").trim();
        if (val) pushPart(val + " ");
        return;
      }}
      if (node.nodeType !== Node.ELEMENT_NODE) return;

      const tag = node.tagName;
      if (skipTags.has(tag)) return;
      if (!isVisible(node)) return;

      const interactive = isInteractive(node);
      let startPartsLen = parts.length;
      if (interactive) {{
        const idx = nextId++;
        pendingIdx.push([node, String(idx)]);
        let roleDesc = tag.toLowerCase();
        if (tag === "INPUT" || tag === "BUTTON") {{
          const type = node.getAttribute("type");
          if (type) roleDesc += ` type=${{type}}`;
        }} else {{
          const role = node.getAttribute("role");
          if (role) roleDesc += ` role=${{role}}`;
        }}
        pushPart(`\\n[${{idx}}: ${{roleDesc}}] `);
        startPartsLen = parts.length;
      }} else if (blockTags.has(tag)) {{
        pushPart("\\n");
      }}

      for (let child = node.firstChild; child && !hitBudget; child = child.nextSibling) {{
        traverse(child);
      }}

      if (interactive) {{
        if (parts.length === startPartsLen) {{
          const label = (
            node.getAttribute("aria-label") ||
            node.getAttribute("title") ||
            ""
          ).trim();
          if (label) pushPart(label + " ");
        }}
        if (tag === "SELECT") {{
          const opt = node.selectedOptions && node.selectedOptions[0];
          const optText = opt ? String(opt.textContent || opt.value || "").trim() : String(node.value || "");
          if (optText) pushPart(` (selected: "${{optText}}")`);
        }} else if (tag === "INPUT" || tag === "TEXTAREA") {{
          const val = node.value || "";
          const ph = node.getAttribute("placeholder") || "";
          if (val) pushPart(` (value: "${{val}}")`);
          else if (ph) pushPart(` (placeholder: "${{ph}}")`);
        }}
        pushPart("\\n");
      }} else if (blockTags.has(tag)) {{
        pushPart("\\n");
      }}
    }};

    if (document.body) traverse(document.body);

    for (let i = 0; i < pendingIdx.length; i++) {{
      const [el, idxStr] = pendingIdx[i];
      if (el.getAttribute("annolid-idx") !== idxStr) {{
        el.setAttribute("annolid-idx", idxStr);
      }}
    }}

    const rawText = parts.join("").replace(/\\n{{3,}}/g, "\\n\\n").trim();
    const title = String((document && document.title) || "");
    const href = String((window && window.location && window.location.href) || "");
    const truncated = hitBudget || rawText.length > {max_chars};
    const part = rawText.length > {max_chars} ? rawText.slice(0, {max_chars}) : rawText;

    return {{
      ok: true,
      text: part,
      title,
      url: href,
      length: rawText.length,
      truncated,
      interactiveCount: pendingIdx.length
    }};
  }} catch (e) {{
    return {{ ok: false, error: String(e) }};
  }}
}})()
    """.strip()


def build_click_script(selector: str) -> str:
    """Build JS to click an element by CSS selector or numeric ``annolid-idx``."""
    selector_js = json.dumps(str(selector or "").strip())
    return f"""
(() => {{
  let selector = {selector_js};
  if (/^\\d+$/.test(selector)) {{
    selector = `[annolid-idx="${{selector}}"]`;
  }}
  let el = null;
  try {{
    el = document.querySelector(selector);
  }} catch (err) {{
    return {{ ok: false, error: "Invalid selector: " + String(err), selector }};
  }}
  if (!el) return {{ ok: false, error: "Element not found", selector }};
  if (el.disabled || el.getAttribute("aria-disabled") === "true") {{
    return {{ ok: false, error: "Element is disabled", selector }};
  }}
  try {{ el.scrollIntoView({{ behavior: "instant", block: "center" }}); }} catch (e) {{}}
  try {{ if (typeof el.focus === "function") el.focus(); }} catch (e) {{}}
  try {{
    if (typeof el.click === "function") {{
      el.click();
    }} else {{
      el.dispatchEvent(new MouseEvent("click", {{ bubbles: true, cancelable: true, view: window }}));
    }}
  }} catch (err) {{
    return {{ ok: false, error: String(err), selector }};
  }}
  const tag = String(el.tagName || "").toLowerCase();
  const text = String(el.innerText || el.textContent || el.getAttribute("aria-label") || "").trim();
  return {{ ok: true, selector, tag, text: text.slice(0, 200) }};
}})()
    """.strip()


def build_type_script(selector: str, text: str, submit: bool = False) -> str:
    """Build JS to type text into an input/textarea/contentEditable or select an option."""
    selector_js = json.dumps(str(selector or "").strip())
    text_js = json.dumps(str(text or ""))
    submit_js = "true" if bool(submit) else "false"
    return f"""
(() => {{
  let selector = {selector_js};
  if (/^\\d+$/.test(selector)) {{
    selector = `[annolid-idx="${{selector}}"]`;
  }}
  const value = {text_js};
  const submit = {submit_js};
  let el = null;
  try {{
    el = document.querySelector(selector);
  }} catch (err) {{
    return {{ ok: false, error: "Invalid selector: " + String(err), selector }};
  }}
  if (!el) return {{ ok: false, error: "Element not found", selector }};
  if (el.disabled || el.getAttribute("aria-disabled") === "true") {{
    return {{ ok: false, error: "Element is disabled", selector }};
  }}
  try {{ el.scrollIntoView({{ behavior: "instant", block: "center" }}); }} catch (e) {{}}
  try {{ el.focus(); }} catch (e) {{}}

  if (el instanceof HTMLSelectElement) {{
    const needle = value.trim().toLowerCase();
    let matched = false;
    for (const opt of Array.from(el.options || [])) {{
      if (String(opt.value) === value || String(opt.textContent || "").trim().toLowerCase() === needle) {{
        el.value = opt.value;
        matched = true;
        break;
      }}
    }}
    if (!matched) {{
      return {{ ok: false, error: "Option not found in select element", selector }};
    }}
    el.dispatchEvent(new Event("input", {{ bubbles: true }}));
    el.dispatchEvent(new Event("change", {{ bubbles: true }}));
    return {{ ok: true, selector, typedChars: value.length, submitted: false }};
  }}

  const isInputLike = (
    el instanceof HTMLInputElement ||
    el instanceof HTMLTextAreaElement ||
    el.isContentEditable
  );
  if (!isInputLike) {{
    return {{ ok: false, error: "Element is not input-like", selector }};
  }}

  if (el instanceof HTMLInputElement) {{
    const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")?.set;
    if (setter) setter.call(el, value);
    else el.value = value;
  }} else if (el instanceof HTMLTextAreaElement) {{
    const setter = Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, "value")?.set;
    if (setter) setter.call(el, value);
    else el.value = value;
  }} else if (el.isContentEditable) {{
    el.textContent = value;
  }}
  el.dispatchEvent(new Event("input", {{ bubbles: true }}));
  el.dispatchEvent(new Event("change", {{ bubbles: true }}));

  let submitted = false;
  if (submit) {{
    const form = (el.form || el.closest("form"));
    if (form) {{
      try {{ form.requestSubmit ? form.requestSubmit() : form.submit(); submitted = true; }} catch (e) {{}}
    }} else {{
      try {{
        el.dispatchEvent(new KeyboardEvent("keydown", {{ key: "Enter", bubbles: true }}));
        el.dispatchEvent(new KeyboardEvent("keyup", {{ key: "Enter", bubbles: true }}));
      }} catch (e) {{}}
    }}
  }}
  return {{ ok: true, selector, typedChars: value.length, submitted }};
}})()
    """.strip()


def build_scroll_script(delta_y: int) -> str:
    """Build JS to scroll the page vertically by ``delta_y`` pixels."""
    amount = int(delta_y or 0)
    return f"""
(() => {{
  const deltaY = {amount};
  window.scrollBy(0, deltaY);
  const y = Number(window.scrollY || window.pageYOffset || 0);
  const total = Number(
    (document && document.documentElement && document.documentElement.scrollHeight) ||
    (document && document.body && document.body.scrollHeight) || 0
  );
  return {{ ok: true, deltaY, scrollY: y, scrollHeight: total }};
}})()
    """.strip()


def build_find_forms_script() -> str:
    """Build JS to enumerate visible forms and their fields."""
    return """
(() => {
  const forms = Array.from(document.forms || []).slice(0, 50).map((form, i) => {
    const fields = Array.from(form.elements || []).slice(0, 200).map((el) => ({
      name: String(el.name || ""),
      id: String(el.id || ""),
      type: String(el.type || el.tagName || "").toLowerCase(),
      placeholder: String(el.placeholder || ""),
      required: !!el.required
    }));
    return {
      index: i,
      id: String(form.id || ""),
      name: String(form.name || ""),
      method: String(form.method || "get").toLowerCase(),
      action: String(form.action || ""),
      fieldCount: fields.length,
      fields
    };
  });
  return { ok: true, count: forms.length, forms };
})()
    """.strip()


def build_context_menu_hit_test_script(
    x: int,
    y: int,
    *,
    max_image_pixels: int,
    max_data_url_chars: int,
) -> str:
    """Build JS to capture selected text and clicked ``<img>`` details for context menu."""
    return f"""(() => {{
  const x = {int(x)};
  const y = {int(y)};
  const sel = window.getSelection ? window.getSelection() : null;
  const selectedText = (!sel || sel.isCollapsed) ? '' : String(sel.toString() || '');
  let imageSrc = '';
  let imageDataUrl = '';
  try {{
    let el = document.elementFromPoint(x, y);
    if (el) {{
      if (el.tagName !== 'IMG' && typeof el.closest === 'function') {{
        el = el.closest('img');
      }}
      if (el && el.tagName === 'IMG') {{
        const img = el;
        imageSrc = String(img.currentSrc || img.src || '').trim();
        try {{
          const w = Number(img.naturalWidth || img.width || 0);
          const h = Number(img.naturalHeight || img.height || 0);
          if (w > 0 && h > 0) {{
            if ((w * h) > {int(max_image_pixels)}) {{
              return {{ selectedText, imageSrc, imageDataUrl }};
            }}
            const canvas = document.createElement('canvas');
            canvas.width = w;
            canvas.height = h;
            const ctx = canvas.getContext('2d');
            if (ctx) {{
              ctx.drawImage(img, 0, 0, w, h);
              imageDataUrl = String(canvas.toDataURL('image/png') || '');
              if (imageDataUrl.length > {int(max_data_url_chars)}) {{
                imageDataUrl = '';
              }}
            }}
          }}
        }} catch (e) {{}}
      }}
    }}
  }} catch (e) {{}}
  return {{ selectedText, imageSrc, imageDataUrl }};
}})()"""


__all__ = [
    "build_click_script",
    "build_context_menu_hit_test_script",
    "build_find_forms_script",
    "build_page_text_script",
    "build_scroll_script",
    "build_type_script",
]
