from __future__ import annotations

from annolid.gui.widgets.webengine_lifecycle import (
    _JS_JSON_ENVELOPE_PREFIX,
    decode_js_json_result,
    release_webengine_view,
    run_javascript_json,
    wrap_js_expression_as_json,
)


class _DummySignal:
    def __init__(self) -> None:
        self._callbacks = []

    def connect(self, callback) -> None:
        self._callbacks.append(callback)

    def emit(self) -> None:
        for callback in list(self._callbacks):
            callback()


class _DummyPage:
    def __init__(self, events: list[str]) -> None:
        self.events = events
        self.destroyed = _DummySignal()

    def setWebChannel(self, channel) -> None:  # noqa: N802
        self.events.append(f"setWebChannel:{channel}")

    def setUrl(self, url) -> None:  # noqa: N802
        self.events.append(f"page.setUrl:{url.toString()}")

    def deleteLater(self) -> None:
        self.events.append("page.deleteLater")
        self.destroyed.emit()


class _DummyView:
    def __init__(self, page: _DummyPage, events: list[str]) -> None:
        self._page = page
        self.events = events

    def stop(self) -> None:
        self.events.append("view.stop")

    def setUrl(self, url) -> None:  # noqa: N802
        self.events.append(f"view.setUrl:{url.toString()}")

    def page(self) -> _DummyPage:
        return self._page

    def setPage(self, page) -> None:  # noqa: N802
        self.events.append(f"view.setPage:{page}")

    def deleteLater(self) -> None:
        self.events.append("view.deleteLater")


class _DummyProfile:
    def __init__(self, events: list[str]) -> None:
        self.events = events

    def setParent(self, value) -> None:  # noqa: N802
        self.events.append(f"profile.setParent:{value}")

    def deleteLater(self) -> None:
        self.events.append("profile.deleteLater")


def test_release_webengine_view_deletes_profile_after_page() -> None:
    events: list[str] = []
    page = _DummyPage(events)
    view = _DummyView(page, events)
    profile = _DummyProfile(events)

    release_webengine_view(
        view,
        profile,
        before_page_delete=lambda value: value.setWebChannel(None),
    )

    assert events == [
        "view.stop",
        "view.setUrl:about:blank",
        "setWebChannel:None",
        "profile.setParent:None",
        "view.setPage:None",
        "page.deleteLater",
        "profile.deleteLater",
        "view.deleteLater",
    ]


def test_release_webengine_view_deletes_profile_immediately_without_page() -> None:
    events: list[str] = []
    profile = _DummyProfile(events)

    release_webengine_view(None, profile)

    assert events == ["profile.deleteLater"]


def test_release_webengine_view_supports_standalone_page() -> None:
    events: list[str] = []
    page = _DummyPage(events)
    profile = _DummyProfile(events)

    release_webengine_view(None, profile, page=page)

    assert events == [
        "page.setUrl:about:blank",
        "profile.setParent:None",
        "page.deleteLater",
        "profile.deleteLater",
    ]


def test_run_javascript_json_round_trips_tagged_strings_and_raw_stubs() -> None:
    wrapped = wrap_js_expression_as_json("({ok: true, count: 2}); // trailing comment")
    assert _JS_JSON_ENVELOPE_PREFIX in wrapped
    assert "JSON.stringify" in wrapped
    assert "({ok: true, count: 2}); // trailing comment" in wrapped

    assert decode_js_json_result(f'{_JS_JSON_ENVELOPE_PREFIX}{{"ready": true}}') == {
        "ready": True
    }
    assert decode_js_json_result(f"{_JS_JSON_ENVELOPE_PREFIX}[1, 2]") == [1, 2]
    assert decode_js_json_result(f"{_JS_JSON_ENVELOPE_PREFIX}null") is None
    assert decode_js_json_result(f"{_JS_JSON_ENVELOPE_PREFIX}{{broken") is None
    # Raw values from test stubs or non-JSON callers pass through intact.
    assert decode_js_json_result({"ready": True}) == {"ready": True}
    assert decode_js_json_result("") == ""
    assert decode_js_json_result(None) is None

    seen_scripts: list[str] = []
    seen_results: list[object] = []

    class _JsonStubPage:
        def runJavaScript(self, script: str, callback) -> None:  # noqa: N802
            seen_scripts.append(script)
            callback(f'{_JS_JSON_ENVELOPE_PREFIX}{{"ok": true, "pages": 4}}')

    run_javascript_json(
        _JsonStubPage(),
        "(() => ({ok: true, pages: 4}))()",
        seen_results.append,
    )
    assert len(seen_scripts) == 1
    assert _JS_JSON_ENVELOPE_PREFIX in seen_scripts[0]
    assert seen_results == [{"ok": True, "pages": 4}]
