"""Workspace startup, navigation and session recovery in Chromium."""

from typing import Any

import pytest
from support.browser import allow_late_response
from support.browser import browser as browser
from support.workspace import BUNDLE, ORIGIN, LiveWorkspace, TrainingAPI, browser_session
from support.workspace import live_workspace as live_workspace


def test_idle_workspace_expires_even_if_the_browser_clock_is_wrong(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    page = browser.new_page()
    api = TrainingAPI()
    checks = 0

    def session(route: Any) -> None:
        nonlocal checks
        checks += 1
        if checks > 1:
            route.fulfill(status=401, json={})
            return
        route.fulfill(
            headers={"Date": "Wed, 01 Jan 2025 00:00:00 GMT"},
            json={
                "principal": {"owner_id": "operator", "role": "admin"},
                "csrf_token": "test",
                "expires_at": "2025-01-01T00:01:00Z",
            },
        )

    page.route(ORIGIN + "/**", api.dispatch)
    page.route("**/api/v1/session*", session)
    try:
        page.clock.install()
        page.goto(ORIGIN)
        expect(page.locator("#owner")).to_have_text("operator")
        expect(page.locator("#workspace")).to_be_visible()
        page.clock.fast_forward(30_000)
        expect(page.locator("#workspace")).to_be_visible()
        assert checks == 1
        page.clock.fast_forward(31_000)
        expect(page.locator("#login-panel")).to_be_visible()
        expect(page.locator("#owner")).to_have_text("")
        expect(page.locator("#workspace")).to_be_hidden()
        assert checks == 2
    finally:
        page.close()


def test_navigating_empty_sections_keeps_filters_on_their_own_pages(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    page = browser.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.route(ORIGIN + "/**", TrainingAPI().dispatch)
    page.route("**/api/v1/admin/integrations?*", lambda route: route.fulfill(json={"items": []}))
    try:
        page.goto(ORIGIN)
        expect(page.locator("#history-empty")).to_be_visible()
        expect(page.locator("#history-filters")).to_be_hidden()
        page.evaluate("window.originalDocument = document")
        page.get_by_role("link", name="Training", exact=True).click()
        expect(page.get_by_text("No current runs.", exact=True)).to_be_visible()
        expect(page.get_by_role("searchbox", name="Search runs")).to_be_editable()
        page.get_by_role("link", name="Connections", exact=True).click()
        expect(page.locator("#connections-status")).to_have_text("No connections yet.")
        expect(page.get_by_role("searchbox", name="Search connections")).to_be_editable()
        page.get_by_role("link", name="Analyses", exact=True).click()
        expect(page.locator("#history-empty")).to_be_visible()
        expect(page.locator("#history-filters")).to_be_hidden()
        assert page.evaluate("document === window.originalDocument")
        assert errors == []
    finally:
        page.close()


@pytest.mark.parametrize(("width", "theme"), [(320, "dark"), (1280, "light")])
def test_workspace_navigation_identifies_the_current_page(
    browser: Any, width: int, theme: str
) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    page = browser.new_page(viewport={"width": width, "height": 800}, color_scheme=theme)
    page.route(ORIGIN + "/**", TrainingAPI().dispatch)
    page.route("**/api/v1/admin/integrations?*", lambda route: route.fulfill(json={"items": []}))
    owner = "desk-" + "a" * 123
    page.route(
        "**/api/v1/session",
        lambda route: route.fulfill(json=browser_session(owner)),
    )
    nav = page.get_by_role("navigation", name="Workspace")

    def check_page(name: str) -> None:
        expect(page).to_have_title(f"{name} · Regimex")
        expect(nav.locator('[aria-current="page"]')).to_have_text(name)
        expect(page.get_by_role("heading", level=1, name=name, exact=True)).to_be_focused()
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")

    try:
        page.goto(ORIGIN + "/training")
        check_page("Training")
        account = page.locator("#owner")
        expect(account).to_have_attribute("title", owner)
        if width == 320:
            assert account.evaluate("node => node.scrollWidth <= node.clientWidth")
        nav.get_by_text("Connections").press("Enter")
        check_page("Connections")
        nav.get_by_text("Analyses").press("Enter")
        check_page("Analyses")
        page.go_back()
        check_page("Connections")
        page.go_forward()
        check_page("Analyses")
        page.route("**/api/v1/experiments?*", lambda route: route.fulfill(status=401, json={}))
        page.get_by_role("button", name="Refresh", exact=True).click()
        expect(page.get_by_role("heading", level=1, name="Sign in")).to_be_focused()
        expect(page).to_have_title("Sign in · Regimex")
        expect(page.locator("#notice")).to_contain_text("Your session has expired.")
        expect(nav).to_be_hidden()
    finally:
        page.close()


def test_returning_visitor_fetches_the_destination_module_during_session_restore(
    browser: Any, live_workspace: LiveWorkspace
) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    origin = live_workspace.origin
    page = browser.new_page()
    page.context.add_cookies([{"name": "test_session", "value": "test", "url": origin}])
    pending: list[Any] = []

    def hold_until_both_requests_arrive(route: Any) -> None:
        pending.append(route)
        if len(pending) == 2:
            for request in pending:
                request.continue_()

    page.route("**/api/v1/session", hold_until_both_requests_arrive)
    page.route("**/assets/training.js", hold_until_both_requests_arrive)
    try:
        page.goto(origin + "/training/new", wait_until="domcontentloaded")
        expect(page.get_by_role("heading", name="New training run")).to_be_visible()
        scripts = page.evaluate(
            """() => performance.getEntriesByType("resource")
                .map(entry => new URL(entry.name).pathname)"""
        )
        assert scripts.count("/assets/training.js") == scripts.count("/assets/ui.js") == 1
        assert "/assets/analysis-workspace.js" not in scripts
        assert "/assets/integrations.js" not in scripts
    finally:
        page.close()


def test_new_run_link_keeps_the_view_and_supports_native_tabs(
    browser: Any, live_workspace: LiveWorkspace
) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    context = browser.new_context()
    origin = live_workspace.origin
    page = context.new_page()
    try:
        page.goto(origin + "/training")
        new = page.get_by_role("link", name="New run", exact=True)
        expect(new).to_have_attribute("href", "/training/new")
        view = page.get_by_role("combobox", name="Run history view")
        view.select_option("archived")
        url = "/training/new?view=archived"
        expect(new).to_have_attribute("href", url)
        with context.expect_page() as tab:
            new.click(modifiers=["ControlOrMeta"])
        expect(tab.value).to_have_url(origin + url)
        tab.value.bring_to_front()
        expect(tab.value.get_by_role("heading", name="New training run")).to_be_visible()
        tab.value.close()
        expect(page).to_have_url(origin + "/training?view=archived")
        new.press("Enter")
        expect(page).to_have_url(origin + url)
        expect(page.get_by_role("heading", name="New training run")).to_be_focused()
        page.go_back()
        expect(new).to_be_visible()
        expect(view).to_have_value("archived")
    finally:
        context.close()


def test_rolling_update_keeps_shared_exports_and_the_inline_connection_editor(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    page = browser.new_page()
    page.route(ORIGIN + "/**", TrainingAPI().dispatch)
    # A previous replica can serve a lazy section after this replica served the shell.
    # Its editor is always visible and its section imports these shared UI helpers.
    section = """
        import {$, analysisStateLabel, launchSourceLabel} from "./ui.js";
        export function createIntegrations() {
          return {
            show() {
              $("connections").hidden = $("connection-detail").hidden = false;
              $("connection-title").textContent = launchSourceLabel({channel:"web"});
              $("connection-state").textContent = analysisStateLabel("succeeded");
            },
            refreshAfterReturn() {}
          };
        }
    """
    page.route(
        "**/assets/integrations.js",
        lambda route: route.fulfill(content_type="text/javascript", body=section),
    )
    if BUNDLE:
        # The previous replica does not have the new internal state module.
        page.route("**/assets/job-state.js", lambda route: route.fulfill(status=404))
    try:
        page.goto(ORIGIN + "/connections")
        expect(page.locator("#connection-title")).to_have_text("Web interface")
        expect(page.locator("#connection-state")).to_have_text("Complete")
        expect(page.locator("#connection-rename")).to_be_hidden()
        expect(page.locator("#connection-cancel-name")).to_be_hidden()
        page.locator("#connection-name").fill("Trading desk")
        expect(page.get_by_role("button", name="Save name", exact=True)).to_be_visible()
    finally:
        page.close()


def test_reload_recovers_a_deep_link_after_a_module_fails(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    page = browser.new_page()
    missing_module = f"{ORIGIN}/assets/ui.js"
    page.route(f"{ORIGIN}/**", TrainingAPI().dispatch)
    page.route(missing_module, lambda route: route.fulfill(status=404))
    try:
        url = f"{ORIGIN}/training?view=archived"
        page.goto(url)
        reload = page.get_by_role("link", name="Reload page")
        expect(reload).to_be_visible()
        assert reload.evaluate("(link) => link.href") == url

        page.unroute(missing_module)
        reload.press("Enter")
        expect(page.get_by_role("combobox", name="Run history view")).to_have_value("archived")
        expect(reload).to_be_hidden()
        assert page.url == url
    finally:
        page.close()


@pytest.mark.parametrize("opening", ["ordinary", "change_report", "stale"])
def test_analyses_restores_all_panels_with_the_session(browser: Any, opening: str) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI(role="user")
    page = browser.new_page()
    requests: list[str] = []
    page.on("request", lambda request: requests.append(request.url))
    page.route(ORIGIN + "/**", api.dispatch)
    path = ORIGIN + "/api/v1/session?include=workspace"
    try:
        expected = [path]
        if opening != "ordinary":
            page.clock.install()
            pending: list[Any] = []
            page.route("**/assets/analysis-workspace.js", lambda route: pending.append(route))
            with page.expect_request("**/assets/analysis-workspace.js"):
                page.goto(
                    ORIGIN + "/?analysis=00000000-0000-0000-0000-000000000001",
                    wait_until="domcontentloaded",
                )
            # Switch to the list while the lazy module is still in flight.
            page.get_by_role("link", name="Regimex home").click()
            expect(page).to_have_url(ORIGIN + "/")
            if opening == "stale":
                page.clock.fast_forward(5100)
                expected.append(ORIGIN + "/api/v1/workspace")
            api.dispatch(pending.pop())
        else:
            page.goto(ORIGIN)
        expect(page.locator("#upload-model")).to_be_enabled()
        expect(page.locator("#history-empty")).to_be_visible()
        expect(page.locator("#storage-usage")).to_contain_text("0 B")
        expect(page.locator("#pending-deletions")).to_be_hidden()
        assert [url for url in requests if "/api/v1/" in url] == expected
        assert ORIGIN + "/assets/training.js" not in requests
        assert ORIGIN + "/assets/integrations.js" not in requests
    finally:
        page.close()


@pytest.mark.parametrize("entry", ["/connections", "/#connections"])
def test_workspace_loads_only_the_section_being_used(browser: Any, entry: str) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    page = browser.new_page()
    requests: list[str] = []
    page.on("request", lambda request: requests.append(request.url))
    page.route(ORIGIN + "/**", TrainingAPI().dispatch)
    page.route("**/api/v1/admin/integrations?*", lambda route: route.fulfill(json={"items": []}))
    try:
        page.goto(ORIGIN + entry)
        expect(page.get_by_text("No connections yet.")).to_be_visible()
        assert ORIGIN + "/api/v1/session" in requests
        assert ORIGIN + "/api/v1/session?include=workspace" not in requests
        assert ORIGIN + "/assets/analysis-workspace.js" not in requests
        assert ORIGIN + "/assets/training.js" not in requests

        page.get_by_role("link", name="Analyses", exact=True).click()
        expect(page.locator("#upload-model")).to_be_enabled()
        assert ORIGIN + "/assets/analysis-workspace.js" in requests
        assert ORIGIN + "/assets/training.js" not in requests

        page.get_by_role("link", name="Training", exact=True).click()
        expect(page.get_by_role("link", name="New run", exact=True)).to_be_visible()
        assert requests.count(ORIGIN + "/assets/training.js") == 1
        page.go_back()
        expect(page.locator("#upload-model")).to_be_enabled()
        assert requests.count(ORIGIN + "/assets/analysis-workspace.js") == 1
        if BUNDLE is not None:
            scripts = [url.rsplit("/", 1)[1] for url in requests if url.endswith(".js")]
            assert sorted(scripts) == [
                "analysis-workspace.js",
                "app.js",
                "integrations.js",
                "theme.js",
                "training.js",
                "ui.js",
            ]
    finally:
        page.close()


def test_section_load_error_keeps_other_sections_usable(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    page = browser.new_page()
    page.route(ORIGIN + "/**", TrainingAPI().dispatch)
    page.route("**/assets/training.js", lambda route: route.fulfill(status=503))
    try:
        page.goto(ORIGIN + "/training/new")
        retry = page.get_by_role("alert").get_by_role("link", name="Reload page")
        expect(retry).to_be_visible()
        page.get_by_role("link", name="Analyses", exact=True).click()
        expect(page.locator("#upload-model")).to_be_enabled()
        expect(retry).to_be_hidden()
        page.go_back()
        expect(retry).to_be_visible()
        page.unroute("**/assets/training.js")
        retry.click()
        expect(page.locator("#training-architecture")).to_be_enabled()
        expect(page).to_have_url(ORIGIN + "/training/new")
    finally:
        page.close()


def test_returning_to_a_still_loading_section_opens_it_once(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    page = browser.new_page()
    api = TrainingAPI()
    pending: list[Any] = []
    list_requests: list[str] = []

    def connections(route: Any) -> None:
        list_requests.append(route.request.url)
        route.fulfill(json={"items": []})

    page.route(ORIGIN + "/**", api.dispatch)
    page.route("**/assets/integrations.js", lambda route: pending.append(route))
    page.route("**/api/v1/admin/integrations?*", connections)
    try:
        page.goto(ORIGIN + "/")
        expect(page.locator("#upload-model")).to_be_enabled()
        with page.expect_request("**/assets/integrations.js"):
            page.get_by_role("link", name="Connections", exact=True).click()
        expect(page.locator("#workspace-loading")).to_be_visible()
        page.go_back()
        expect(page.locator("#workspace-loading")).to_be_hidden()
        page.go_forward()
        expect(page.locator("#workspace-loading")).to_be_visible()
        api.dispatch(pending.pop())
        expect(page.get_by_text("No connections yet.", exact=True)).to_be_visible()
        assert len(list_requests) == 1
    finally:
        page.close()


def test_skip_navigation_preserves_a_connection_draft(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    page = browser.new_page()
    page.route(ORIGIN + "/**", TrainingAPI().dispatch)
    page.route("**/api/v1/admin/integrations?*", lambda route: route.fulfill(json={"items": []}))
    try:
        page.goto(ORIGIN + "/connections")
        page.locator("#connection-create-details > summary").click()
        name = page.locator("#connection-new-name")
        name.fill("Market feed")
        skip = page.get_by_role("link", name="Skip to content")
        skip.focus()
        skip.press("Enter")
        expect(page.locator("main")).to_be_focused()
        expect(page).to_have_url(ORIGIN + "/connections")
        expect(name).to_be_visible()
        expect(name).to_have_value("Market feed")
    finally:
        page.close()


def test_switching_sections_remembers_the_open_training_run_and_clears_it_on_logout(
    browser: Any,
) -> None:
    from support.workspace import RUN_ID

    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    api.run["display_name"] = "Mixed prices"
    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)
    page.route("**/api/v1/admin/integrations?*", lambda r: r.fulfill(json={"items": []}))
    page.route(
        "**/api/v1/session",
        lambda r: (
            r.fulfill(status=204)
            if r.request.method == "DELETE"
            else r.fulfill(json=browser_session())
        ),
    )
    try:
        run = f"/training/{RUN_ID}?view=all"
        page.goto(ORIGIN + run)
        expect(page).to_have_title("Mixed prices · Training · Regimex")
        page.get_by_role("link", name="Connections", exact=True).click()
        training = page.get_by_role("link", name="Training", exact=True)
        expect(training).to_have_attribute("href", run)
        training.click()
        expect(page).to_have_url(ORIGIN + run)
        expect(page).to_have_title("Mixed prices · Training · Regimex")
        expect(training).to_have_attribute("href", "/training")
        page.get_by_role("link", name="Connections", exact=True).click()
        page.get_by_role("button", name="Sign out").click()
        expect(page).to_have_title("Sign in · Regimex")
        expect(page.locator("#open-training")).to_have_attribute("href", "/training")
    finally:
        page.close()


@pytest.mark.parametrize("lost_reply", ["empty", "disconnected", "logout"])
def test_missing_session_confirmation_rechecks_without_repeating_the_change(
    browser: Any, lost_reply: str
) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    page = browser.new_page()
    methods = []
    signed_in = lost_reply == "logout"

    def session(route: Any) -> None:
        nonlocal signed_in
        method = route.request.method
        methods.append(method)
        if method != "GET":
            signed_in = method == "POST"
            if lost_reply == "empty":
                route.fulfill(json={})
            else:
                route.abort()
            return
        if signed_in:
            route.fulfill(json=browser_session(role="user"))
        else:
            route.fulfill(status=401, json={})

    page.route(ORIGIN + "/**", TrainingAPI(role="user").dispatch)
    page.route("**/api/v1/session*", session)
    try:
        page.goto(ORIGIN)
        token = page.get_by_label("Access token")
        if signed_in:
            page.get_by_role("button", name="Sign out").click()
            expect(token).to_be_visible()
            expect(page.locator("#workspace")).to_be_hidden()
            assert methods == ["GET", "DELETE", "GET"]
        else:
            token.fill("test-login")
            token.press("Enter")
            expect(page.locator("#owner")).to_have_text("operator")
            expect(token).to_have_value("")
            assert methods == ["GET", "POST", "GET"]
    finally:
        page.close()


def test_session_changes_reach_another_tab_when_storage_is_full(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    context = browser.new_context()
    context.add_init_script(
        """Storage.prototype.setItem = () => {
            throw new DOMException("Full", "QuotaExceededError");
        };"""
    )
    signed_in = True

    def session(route: Any) -> None:
        nonlocal signed_in
        if route.request.method == "DELETE":
            signed_in = False
            route.fulfill(status=204)
        elif signed_in:
            route.fulfill(json=browser_session(role="user"))
        else:
            route.fulfill(status=401, json={})

    context.route(ORIGIN + "/**", TrainingAPI(role="user").dispatch)
    context.route("**/api/v1/session*", session)
    first, second = context.new_page(), context.new_page()
    try:
        for page in (first, second):
            page.goto(ORIGIN)
            expect(page.locator("#owner")).to_have_text("operator")
        second.get_by_role("button", name="Sign out").click()
        expect(second.locator("#workspace")).to_be_hidden()
        expect(first.locator("#workspace")).to_be_hidden()
        expect(first.get_by_label("Access token")).to_be_visible()
    finally:
        context.close()


def test_session_check_hides_both_the_previous_account_and_sign_in(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    page = browser.new_page()
    page.route(ORIGIN + "/**", TrainingAPI(role="user").dispatch)
    pending: list[Any] = []
    try:
        page.goto(ORIGIN)
        expect(page.locator("#owner")).to_have_text("operator")
        page.route("**/api/v1/session*", lambda route: pending.append(route))
        with page.expect_request("**/api/v1/session*"):
            page.evaluate(
                """window.dispatchEvent(new StorageEvent("storage", {
                    key: "regimex.session-change",
                }))"""
            )
        expect(page.locator("#workspace")).to_be_hidden()
        expect(page.locator("#owner")).to_have_text("")
        expect(page.locator("#login-panel")).to_be_hidden()
        pending[0].fulfill(json=browser_session("new-owner", "user", csrf_token="new"))
        expect(page.locator("#owner")).to_have_text("new-owner")
        expect(page.locator("#workspace")).to_be_visible()
    finally:
        page.close()


def test_unreadable_session_cannot_leave_the_workspace_reconnecting_forever(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    page = browser.new_page()
    page.route(ORIGIN + "/**", TrainingAPI(role="user").dispatch)
    attempts: list[str] = []

    def broken(route: Any) -> None:
        attempts.append(route.request.method)
        route.fulfill(status=200, content_type="text/html", body="<p>Service restarting</p>")

    page.route("**/api/v1/session*", broken)
    try:
        page.clock.install()
        page.goto(ORIGIN)
        expect(page.locator("#notice")).to_contain_text("Reconnecting")
        page.clock.fast_forward(1100)
        expect(page.get_by_label("Access token")).to_be_visible()
        expect(page.locator("#notice")).to_contain_text("unreadable")
        assert attempts == ["GET", "GET"]
    finally:
        page.close()


def test_rejected_token_explains_the_error_at_the_field(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    page = browser.new_page()
    pending: list[Any] = []
    page.route(ORIGIN + "/**", TrainingAPI().dispatch)

    def session(route: Any) -> None:
        if route.request.method == "POST":
            pending.append(route)
        else:
            route.fulfill(status=401, json={})

    page.route("**/api/v1/session*", session)
    try:
        page.goto(ORIGIN)
        token = page.get_by_label("Access token")
        token.fill("test-invalid")
        with page.expect_request(lambda r: r.method == "POST"):
            token.press("Enter")
        expect(page.get_by_role("button", name="Signing in…")).to_be_disabled()
        pending[0].fulfill(status=401, json={})
        expect(token).to_be_focused()
        expect(token).to_have_attribute("aria-invalid", "true")
        expect(token).to_have_value("")
        expect(page.get_by_role("alert")).to_have_text(
            "This token was not accepted. Enter a valid access token to sign in."
        )
        token.fill("new-test-token")
        expect(page.locator("#login-error")).to_be_hidden()
        expect(token).not_to_have_attribute("aria-invalid", "true")
        with page.expect_request(lambda r: r.method == "POST"):
            token.press("Enter")
        token.fill("replacement")
        pending[1].fulfill(status=401, json={})
        expect(page.get_by_role("button", name="Sign in", exact=True)).to_be_enabled()
        expect(token).to_have_value("replacement")
        expect(token).not_to_have_attribute("aria-invalid", "true")
    finally:
        page.close()


def test_sign_in_again_while_the_previous_workspace_is_still_opening(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    page = browser.new_page()
    allow_late_response(page, "/admin/integrations?")
    second_sign_in: list[Any] = []
    connection_reads: list[Any] = []
    page.route(ORIGIN + "/**", TrainingAPI().dispatch)

    def session(route: Any) -> None:
        if route.request.method == "POST":
            if route.request.post_data_json["token"] == "first-token":
                accept(route, "first-owner")
            else:
                # The request event can precede this callback. Release the old
                # response only once the next sign-in has been intercepted.
                second_sign_in.append(route)
                connection_reads.pop().fulfill(status=401, json={})
        elif route.request.method == "DELETE":
            route.fulfill(status=204)
        else:
            route.fulfill(status=401, json={})

    def accept(route: Any, owner: str) -> None:
        route.fulfill(json=browser_session(owner))

    page.route("**/api/v1/session", session)
    page.route("**/api/v1/admin/integrations?*", lambda route: connection_reads.append(route))
    try:
        page.goto(ORIGIN + "/connections")
        token = page.get_by_label("Access token")
        token.fill("first-token")
        with page.expect_request("**/api/v1/admin/integrations?*"):
            token.press("Enter")

        page.get_by_role("button", name="Sign out").click()
        expect(page.get_by_role("button", name="Sign in", exact=True)).to_be_enabled()
        assert page.evaluate("window.lateRequestSignal.aborted")
        token.fill("second-token")
        with page.expect_request_finished(lambda request: "/admin/integrations?" in request.url):
            token.press("Enter")
        expect(page.get_by_role("button", name="Signing in…")).to_be_disabled()
        accept(second_sign_in.pop(), "second-owner")
        expect(page.locator("#owner")).to_have_text("second-owner")
        expect(page.get_by_role("heading", name="Analyses", exact=True)).to_be_focused()
        expect(page.locator("#notice")).to_be_hidden()
    finally:
        page.close()
