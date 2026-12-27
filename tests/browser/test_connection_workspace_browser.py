"""Issue and hand off a simulator credential with the shipped Connections tab."""

from typing import Any
from urllib.parse import urlsplit
from uuid import UUID

import pytest
from support.browser import browser as browser
from support.workspace import ORIGIN, LiveWorkspace, TrainingAPI
from support.workspace import live_workspace as live_workspace


def market_connection(connection_id: str) -> dict[str, Any]:
    return {
        "integration_id": connection_id,
        "display_name": "Morning market",
        "source_namespace": "market",
        "owner_id": "desk",
        "enabled": True,
        "revision": 0,
    }


@pytest.mark.parametrize("width", [320, 1280])
def test_jump_to_connection_list_controls_from_details(browser: Any, width: int) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    connection_id = str(UUID(int=85))
    connection = market_connection(connection_id)
    api = ORIGIN + "/api/v1/admin/integrations"
    detail = f"{api}/{connection_id}"
    catalog = ORIGIN + "/connections"
    bookmark = f"{catalog}/{connection_id}"
    page = browser.new_page(viewport={"width": width, "height": 720})
    page.route(ORIGIN + "/**", TrainingAPI().dispatch)
    page.route(api + "?*", lambda route: route.fulfill(json={"items": [connection]}))
    page.route(detail, lambda route: route.fulfill(json=connection))
    page.route(detail + "/*?*", lambda route: route.fulfill(json={"items": []}))
    usage = {"used_bytes": 0, "reserved_bytes": 0, "limit_bytes": 1024, "available_bytes": 1024}
    page.route(detail + "/storage", lambda route: route.fulfill(json=usage))
    try:
        page.goto(bookmark)
        title = page.get_by_role("heading", name="Morning market")
        menu = page.get_by_role("dialog", name="Go to")
        for label, target in [
            ("Add connection", page.locator("#connection-create-details-label")),
            ("Search connections", page.get_by_role("searchbox", name="Search connections")),
        ]:
            expect(title).to_be_focused()
            page.keyboard.press("Control+k")
            search = menu.get_by_role("searchbox")
            search.fill(label)
            expect(menu.get_by_role("button", name=label)).to_be_visible()
            search.press("Enter")
            expect(target).to_be_focused()
            expect(page).to_have_url(catalog if width == 320 else bookmark)
            if label == "Add connection":
                expect(page.locator("#connection-create-details")).to_have_attribute("open", "")
            if width == 320:
                page.go_back()
                expect(page).to_have_url(bookmark)
            else:
                title.focus()
    finally:
        page.close()


@pytest.mark.parametrize("width", [320, 1280])
def test_unavailable_connection_keeps_focus_in_search(browser: Any, width: int) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    connection_id = str(UUID(int=86))
    api = ORIGIN + "/api/v1/admin/integrations"
    detail = f"{api}/{connection_id}"
    pending: list[Any] = []
    page = browser.new_page(viewport={"width": width, "height": 720})
    page.route(ORIGIN + "/**", TrainingAPI().dispatch)
    page.route(api + "?*", lambda route: route.fulfill(json={"items": []}))
    page.route(detail, lambda route: pending.append(route))
    try:
        with page.expect_request(detail):
            page.goto(f"{ORIGIN}/connections/{connection_id}")
        search = page.get_by_role("searchbox", name="Search connections")
        search.fill("Morning")
        search.press("Enter")
        pending.pop().fulfill(status=404, json={"error": {"message": "Connection unavailable."}})
        expect(page.locator("#connection-notice")).to_contain_text("Connection unavailable.")
        expect(search).to_be_focused()
        page.keyboard.type(" market")
        expect(search).to_have_value("Morning market")
    finally:
        page.close()


def test_refresh_during_pointer_click_keeps_the_same_connection_link(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    connection_id = str(UUID(int=80))
    connection = market_connection(connection_id)
    api = ORIGIN + "/api/v1/admin/integrations"
    page = browser.new_page(viewport={"width": 320, "height": 720})
    page.route(ORIGIN + "/**", TrainingAPI().dispatch)
    page.route(api + "?*", lambda route: route.fulfill(json={"items": [connection]}))
    page.route(f"{api}/{connection_id}", lambda route: route.fulfill(status=404, json={}))
    try:
        page.goto(ORIGIN + "/connections")
        link = page.get_by_role("link", name="Morning market")
        link.hover()
        page.mouse.down()
        with page.expect_response(api + "?*"):
            page.evaluate("window.dispatchEvent(new Event('focus'))")
        expect(page.locator("#connection-list")).to_have_attribute("aria-busy", "false")
        page.mouse.up()
        expect(page).to_have_url(f"{ORIGIN}/connections/{connection_id}")
    finally:
        page.close()


def test_back_during_connection_load_leaves_the_create_form_usable(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    connection_id = str(UUID(int=81))
    connection = market_connection(connection_id)
    api = ORIGIN + "/api/v1/admin/integrations"
    detail = f"{api}/{connection_id}"
    pending: list[Any] = []
    page = browser.new_page(viewport={"width": 320, "height": 640})
    page.route(ORIGIN + "/**", TrainingAPI().dispatch)
    page.route(api + "?*", lambda route: route.fulfill(json={"items": [connection]}))
    page.route(detail, lambda route: pending.append(route))
    try:
        page.goto(ORIGIN + "/connections")
        link = page.get_by_role("link", name="Morning market")
        with page.expect_request(detail):
            link.press("Enter")
        expect(page.locator("#connection-notice")).to_have_text("Loading connection…")
        page.go_back()
        expect(link).to_be_focused()
        page.locator("#connection-create-details > summary").press("Enter")
        name = page.get_by_role("textbox", name="Name", exact=True)
        expect(name).to_be_enabled()
        name.fill("Evening market")
        with page.expect_request_finished(lambda request: request.url == detail):
            pending.pop().fulfill(json=connection)
        expect(name).to_have_value("Evening market")
        expect(name).to_be_focused()
        expect(page.locator("#connection-detail")).to_be_hidden()
        expect(page.get_by_role("button", name="Add connection")).to_be_enabled()
    finally:
        page.close()


@pytest.mark.parametrize("width", [320, 1280])
def test_same_connection_link_retries_failed_read_and_focuses_details(
    browser: Any, width: int
) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    connection_id = str(UUID(int=82))
    connection = market_connection(connection_id)
    api = ORIGIN + "/api/v1/admin/integrations"
    detail = f"{api}/{connection_id}"
    reads: list[Any] = []

    def read(route: Any) -> None:
        reads.append(route)
        if len(reads) == 1:
            route.fulfill(status=404, json={"error": {"message": "Connection unavailable."}})

    page = browser.new_page(viewport={"width": width, "height": 720})
    page.route(ORIGIN + "/**", TrainingAPI().dispatch)
    page.route(api + "?*", lambda route: route.fulfill(json={"items": [connection]}))
    page.route(detail, read)
    page.route(detail + "/*?*", lambda route: route.fulfill(json={"items": []}))
    usage = {"used_bytes": 0, "reserved_bytes": 0, "limit_bytes": 1024, "available_bytes": 1024}
    page.route(detail + "/storage", lambda route: route.fulfill(json=usage))
    try:
        url = f"{ORIGIN}/connections/{connection_id}"
        page.goto(url)
        notice = page.locator("#connection-notice")
        expect(notice).to_contain_text("Connection unavailable.")
        link = page.get_by_role("link", name="Morning market")
        for _ in range(2):
            link.press("Enter")
            expect(notice).to_have_text("Loading connection…")
            expect(page.locator("#connections-title")).to_be_focused()
        reads[1].fulfill(json=connection)
        title = page.get_by_role("heading", name="Morning market")
        expect(title).to_be_focused()
        expect(notice).to_be_hidden()
        editor = page.get_by_role("form", name="Rename connection")
        rename = page.get_by_role("button", name="Rename", exact=True)
        expect(editor).to_be_hidden()
        pause = page.get_by_role("button", name="Pause connection")
        before = pause.bounding_box()
        assert before and before["y"] == rename.evaluate("node => node.getBoundingClientRect().y")
        rename.press("Enter")
        expect(rename).to_be_disabled()
        assert pause.bounding_box() == before
        draft = editor.get_by_role("textbox", name="Name", exact=True)
        expect(draft).to_be_focused()
        draft.fill("Discarded")
        draft.press("Escape")
        expect(rename).to_be_focused()
        expect(editor).to_be_hidden()
        rename.click()
        expect(draft).to_have_value("Morning market")
        assert page.evaluate("document.body.scrollWidth <= innerWidth")
        editor.get_by_role("button", name="Cancel").click()
        expect(rename).to_be_focused()
        if width == 1280:
            rename.click()
            draft.fill("Unsaved connection name")
            link.press("Enter")
            expect(title).to_be_focused()
            expect(draft).to_have_value("Unsaved connection name")
        expect(page).to_have_url(url)
        assert [route.request.method for route in reads] == ["GET", "GET"]
    finally:
        page.close()


def test_connection_source_id_preserves_unicode_at_the_api_limit(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    page = browser.new_page()
    page.route(ORIGIN + "/**", TrainingAPI().dispatch)
    page.route("**/api/v1/admin/integrations?*", lambda route: route.fulfill(json={"items": []}))
    try:
        page.goto(ORIGIN + "/connections")
        page.locator("#connection-create-details summary").click()
        form = page.locator("#connection-create")
        form.get_by_label("Name", exact=True).fill("e\u0301" * 120)
        form.get_by_label("Integration account").fill("desk")
        source = form.get_by_label("Export source ID")
        identifier = "𠀋" * 128
        source.focus()
        page.keyboard.insert_text(identifier + "x")
        expect(source).to_have_value(identifier + "x")
        assert not source.evaluate("input => input.checkValidity()")
        source.press("Backspace")
        expect(source).to_have_value(identifier)
        assert source.evaluate("input => input.checkValidity()")
        page.route("**/api/v1/admin/integrations", lambda route: route.fulfill(status=409, json={}))
        with page.expect_request(ORIGIN + "/api/v1/admin/integrations") as sent:
            form.get_by_role("button", name="Add connection").click()
        assert sent.value.post_data_json["source_namespace"] == identifier
        assert sent.value.post_data_json["display_name"] == "é" * 120
    finally:
        page.close()


def test_service_key_permissions_align_and_have_separate_touch_targets(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    connection_id = str(UUID(int=83))
    connection = market_connection(connection_id)
    api = ORIGIN + "/api/v1/admin/integrations"
    detail = f"{api}/{connection_id}"
    page = browser.new_page(viewport={"width": 821, "height": 720}, has_touch=True)
    page.route(ORIGIN + "/**", TrainingAPI().dispatch)
    page.route(api + "?*", lambda route: route.fulfill(json={"items": [connection]}))
    page.route(detail, lambda route: route.fulfill(json=connection))
    page.route(detail + "/*?*", lambda route: route.fulfill(json={"items": []}))
    usage = {"used_bytes": 0, "reserved_bytes": 0, "limit_bytes": 1024, "available_bytes": 1024}
    page.route(detail + "/storage", lambda route: route.fulfill(json=usage))
    try:
        page.goto(ORIGIN + "/connections/" + connection_id)
        page.get_by_text("Create service key", exact=True).tap()
        permissions = page.get_by_role("group", name="Permissions")
        labels = permissions.locator("label")
        expect(labels).to_have_count(4)
        for width, columns in [(821, 2), (1024, 2), (1280, 4), (320, 1)]:
            page.set_viewport_size({"width": width, "height": 720})
            boxes = labels.evaluate_all("labels => labels.map(el => el.getBoundingClientRect())")
            assert len({box["left"] for box in boxes}) == columns
            assert all(box["height"] >= 32 and box["right"] <= width for box in boxes)
        labels.last.tap(position={"x": 40, "y": 2})
        expect(permissions.get_by_role("checkbox", name="Delete saved data")).to_be_checked()
        expect(permissions.locator("input:checked")).to_have_count(4)
    finally:
        page.close()


@pytest.mark.parametrize("width", [320, 1280])
def test_keyboard_key_handoff_and_backend_setup(
    browser: Any, width: int, live_workspace: LiveWorkspace
) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    origin = live_workspace.origin
    connection_id, key_id = (str(UUID(int=i)) for i in (100, 101))
    connection = {
        "integration_id": connection_id,
        "display_name": "Market simulator",
        "source_namespace": "market",
        "owner_id": "desk",
        "enabled": True,
        "revision": 0,
    }
    key: dict[str, Any] = {
        "integration_id": connection_id,
        "token_id": key_id,
        "name": "Overnight backend",
        "scopes": ["read", "upload", "analyze"],
        "expires_at": "2099-01-02T00:00:00Z",
        "created_at": "2026-01-02T00:00:00Z",
        "last_used_at": None,
        "revoked_at": None,
    }
    issued: list[dict[str, Any]] = []
    token = "rgx_test_once"
    api = "/api/v1/admin/integrations"
    detail = f"{api}/{connection_id}"

    def dispatch(route: Any) -> None:
        path = urlsplit(route.request.url).path
        if path == detail + "/keys" and route.request.method == "POST":
            assert route.request.headers["x-csrf-token"] == "test"
            issued.append(route.request.post_data_json)
            live_workspace.responses[path] = {"items": [key]}
            route.fulfill(status=201, json={"key": key, "token": token})
            return
        if path == f"{detail}/keys/{key_id}/revoke":
            assert route.request.method == "POST"
            assert route.request.headers["x-csrf-token"] == "test"
            key["revoked_at"] = "2026-03-01T00:00:00Z"
            route.fulfill(status=204)
            return
        route.continue_()

    live_workspace.responses.update(
        {
            api: {"items": [connection]},
            detail: connection,
            detail + "/keys": {"items": []},
            detail + "/events": {"items": []},
            detail + "/storage": {
                "used_bytes": 0,
                "reserved_bytes": 0,
                "limit_bytes": 1024,
                "available_bytes": 1024,
            },
        }
    )

    page = browser.new_page(viewport={"width": width, "height": 720})
    page.route(origin + detail + "/keys**", dispatch)
    page.add_init_script("Object.defineProperty(navigator, 'clipboard', {value: undefined});")
    try:
        page.goto(origin + "/connections")
        link = page.get_by_role("link", name="Market simulator")
        expect(link).to_have_attribute("href", f"/connections/{connection_id}")
        with page.context.expect_page() as opened:
            link.click(modifiers=["ControlOrMeta"])
        popup = opened.value
        popup.bring_to_front()
        expect(popup).to_have_url(origin + "/connections/" + connection_id)
        expect(popup.get_by_role("heading", name="Market simulator")).to_be_visible()
        popup.close()
        expect(page).to_have_url(origin + "/connections")
        link.press("Enter")
        expect(page).to_have_url(f"{origin}/connections/{connection_id}")
        if width == 320:
            expect(link).to_be_hidden()
            page.get_by_role("link", name="All connections").press("Enter")
            expect(page).to_have_url(origin + "/connections")
            expect(link).to_be_focused()
            link.press("Enter")
        else:
            expect(link).to_have_attribute("aria-current", "page")
        page.get_by_text("Backend setup", exact=True).press("Enter")
        expect(page.locator("#connection-verify-url")).to_have_text(origin + "/api/v1/connection")
        expect(page.locator("#connection-id")).to_have_text(connection_id)
        if width == 320:
            for value in ("#connection-id", "#connection-verify-url"):
                assert page.locator(value).evaluate(
                    """el => el.clientHeight <= 2 * parseFloat(getComputedStyle(el).lineHeight)
                        && el.scrollWidth <= el.clientWidth"""
                )
        summary = page.get_by_text("Create service key", exact=True)
        summary.press("Enter")
        page.get_by_label("Key name").fill(str(key["name"]))
        page.get_by_role("button", name="Create key", exact=True).press("Enter")
        copy = page.get_by_role("button", name="Copy key")
        expect(copy).to_be_focused()
        expect(summary).to_be_hidden()
        secret = page.get_by_label("New service key · Overnight backend")
        expect(secret).to_have_attribute("type", "password")
        expect(page.locator("#connection-issued-id")).to_contain_text(key_id)
        copy.press("Enter")
        expect(page.locator("#connection-copy-status")).to_contain_text("Choose Show key")
        page.get_by_role("button", name="Show key").press("Enter")
        expect(secret).to_be_focused()
        assert (
            secret.evaluate("(el) => el.value.slice(el.selectionStart, el.selectionEnd)") == token
        )
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        done = page.get_by_role("button", name="Done", exact=True)
        if width == 320:
            connection.update(enabled=False, revision=1)
            page.evaluate("window.dispatchEvent(new Event('focus'))")
            resume = page.get_by_role("button", name="Resume connection")
            expect(resume).to_be_visible()
            expect(summary).to_be_hidden()
            done.press("Enter")
            expect(resume).to_be_focused()
        else:
            done.press("Enter")
            expect(summary).to_be_focused()
        expect(page.locator("#connection-secret-value")).to_have_value("")
        expect(page.locator("#connection-keys")).to_contain_text(key_id)
        assert issued == [{"name": key["name"], "lifetime_days": 30, "scopes": key["scopes"]}]
        dialogs: list[str] = []

        def confirm(dialog: Any) -> None:
            dialogs.append(dialog.message)
            dialog.accept()

        revoke = page.get_by_role("button", name=f"Revoke {key['name']} ({key_id})", exact=True)
        revoke.focus()
        with page.expect_response(
            lambda response: response.url.startswith(origin + detail + "/keys?")
        ):
            page.evaluate("window.dispatchEvent(new Event('focus'))")
        expect(page.locator("#connection-keys")).to_have_attribute("aria-busy", "false")
        expect(revoke).to_be_focused()
        page.once("dialog", confirm)
        revoke.press("Enter")
        expect(page.locator("#connection-keys")).to_contain_text("Revoked")
        expect(page.locator("#connection-keys li")).to_be_focused()
        assert len(dialogs) == 1 and key_id in dialogs[0]
        page.go_back()
        expect(link).to_be_focused()
        with page.expect_response(lambda response: response.url.startswith(origin + api + "?")):
            page.evaluate("window.dispatchEvent(new Event('focus'))")
        expect(page.locator("#connection-list")).to_have_attribute("aria-busy", "false")
        expect(link).to_be_focused()
    finally:
        page.close()


def test_concurrent_edits_keep_the_name_and_require_a_fresh_decision(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    connection_id = str(UUID(int=84))
    api = "/api/v1/admin/integrations"
    detail = f"{api}/{connection_id}"
    connection: dict[str, Any] = {
        "integration_id": connection_id,
        "display_name": "Simulator",
        "source_namespace": "market",
        "owner_id": "desk",
        "revision": 0,
        "enabled": True,
    }
    requests: list[dict[str, Any]] = []

    def dispatch(route: Any) -> None:
        path = urlsplit(route.request.url).path
        if route.request.method == "PATCH":
            assert path == detail
            assert route.request.headers["x-csrf-token"] == "test"
            fields = route.request.post_data_json
            requests.append(fields.copy())
            if fields.pop("expected_revision") != connection["revision"]:
                route.fulfill(status=409, json={"error": {"message": "Stale revision."}})
                return
            connection.update(fields)
            connection["revision"] += 1
        responses = {
            api: {"items": [connection]},
            detail: connection,
            detail + "/keys": {"items": []},
            detail + "/events": {"items": []},
            detail + "/storage": {
                "used_bytes": 0,
                "reserved_bytes": 0,
                "limit_bytes": 1024,
                "available_bytes": 1024,
            },
        }
        route.fulfill(json=responses[path])

    context = browser.new_context()
    context.route(ORIGIN + "/**", TrainingAPI().dispatch)
    context.route(ORIGIN + api + "**", dispatch)
    first, second = context.new_page(), context.new_page()
    try:
        for page in (first, second):
            page.goto(f"{ORIGIN}/connections/{connection_id}")
            page.get_by_role("button", name="Rename", exact=True).click()
            expect(page.get_by_role("textbox", name="Name", exact=True)).to_have_value("Simulator")
        draft = second.get_by_role("textbox", name="Name", exact=True)
        draft.fill("Closing session")
        first.get_by_role("textbox", name="Name", exact=True).fill("Opening session")
        first.get_by_role("button", name="Save name").click()
        expect(first.get_by_role("heading", name="Opening session")).to_be_visible()
        save = second.get_by_role("button", name="Save name")
        save.click()
        expect(second.locator("#connection-edit-status")).to_contain_text("Opening session")
        expect(draft).to_have_value("Closing session")
        expect(second.get_by_role("button", name="Use saved name")).to_be_visible()
        second.get_by_role("button", name="Refresh connection").click()
        expect(save).to_be_enabled()
        expect(draft).to_have_value("Closing session")
        assert [req["expected_revision"] for req in requests] == [0, 0]
        save.click()
        expect(second.get_by_role("heading", name="Closing session")).to_be_visible()
        expect(second.locator("#connection-edit-status")).to_be_hidden()
        expect(draft).to_be_hidden()
        first.get_by_role("button", name="Rename", exact=True).click()
        first.get_by_role("textbox", name="Name", exact=True).fill("Unsent draft")
        first.once("dialog", lambda dialog: dialog.accept())
        pause = first.get_by_role("button", name="Pause connection")
        pause.click()
        expect(first.locator("#connection-edit-status")).to_contain_text("again to confirm")
        assert connection["enabled"]
        first.get_by_role("button", name="Use saved name").click()
        expect(first.get_by_role("textbox", name="Name", exact=True)).to_have_value(
            "Closing session"
        )
        first.once("dialog", lambda dialog: dialog.accept())
        pause.click()
        expect(first.get_by_role("button", name="Resume connection")).to_be_visible()
        second.get_by_role("button", name="Rename", exact=True).click()
        draft.fill("Unsaved connection name")
        second.bring_to_front()
        second.evaluate("window.dispatchEvent(new Event('focus'))")
        expect(second.get_by_role("button", name="Resume connection")).to_be_visible()
        expect(second.locator("#connection-key-details")).to_be_hidden()
        expect(draft).to_have_value("Unsaved connection name")
        assert [req["expected_revision"] for req in requests] == [0, 0, 1, 1, 2]
    finally:
        context.close()


def test_connection_bookmark_reloads_and_preserves_browser_history(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    connection_id = str(UUID(int=81))
    connection = {
        "integration_id": connection_id,
        "display_name": "Market simulator",
        "source_namespace": "market",
        "owner_id": "desk",
        "enabled": True,
        "revision": 0,
    }
    api_path = "/api/v1/admin/integrations"
    detail = f"{api_path}/{connection_id}"
    responses = {
        api_path: {"items": [connection]},
        detail: connection,
        f"{detail}/keys": {"items": []},
        f"{detail}/events": {"items": []},
        f"{detail}/storage": {"used_bytes": 0, "reserved_bytes": 0, "limit_bytes": 1024},
    }
    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)
    page.route(
        ORIGIN + api_path + "**",
        lambda route: route.fulfill(json=responses[urlsplit(route.request.url).path]),
    )
    try:
        catalog = ORIGIN + "/connections"
        bookmark = f"{catalog}/{connection_id}"
        page.goto(catalog)
        expect(page.get_by_role("link", name="Connections")).to_have_attribute(
            "href", "/connections"
        )
        page.get_by_role("link", name="Market simulator").click()
        heading = page.get_by_role("heading", name="Market simulator")
        expect(page).to_have_url(bookmark)
        expect(heading).to_be_visible()
        page.reload()
        expect(heading).to_be_visible()
        page.go_back()
        expect(page).to_have_url(catalog)
        expect(heading).to_be_hidden()
        page.go_forward()
        expect(page).to_have_url(bookmark)
        expect(heading).to_be_visible()
    finally:
        page.close()
