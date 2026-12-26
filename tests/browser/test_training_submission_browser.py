"""Recover unconfirmed training requests without duplicating runs or losing edits."""

from typing import Any

import pytest
from support.browser import browser as browser
from support.workspace import (
    ORIGIN,
    RUN_ID,
    TrainingAPI,
)


@pytest.mark.parametrize(
    "return_before_ack", [False, True], ids=["submitted-draft", "edited-draft"]
)
def test_training_acknowledgement_after_navigation(browser: Any, return_before_ack: bool) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    held: list[Any] = []
    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)
    page.route(ORIGIN + "/api/v1/training-runs", lambda route: held.append(route))
    try:
        url = ORIGIN + "/training/new"
        page.goto(url)
        name = page.get_by_label("Run name (optional)")
        name.fill("Submitted draft")
        with page.expect_request(lambda r: r.method == "POST"):
            page.get_by_role("button", name="Start training").click()
        status = page.locator("#training-submit-status")
        expect(status).to_have_text("Submitting training run…")
        expect(page.get_by_role("button", name="Start training")).to_be_disabled()
        page.locator("#open-analyses").click()
        expect(page).to_have_url(ORIGIN + "/")
        if return_before_ack:
            page.go_back()
            expect(name).to_have_value("Submitted draft")
            expect(status).to_be_visible()
            name.fill("Next draft")
            expect(status).to_be_hidden()
        with page.expect_response(lambda r: r.request.method == "POST"):
            api.post(held.pop(), "training-runs")
        assert len(api.posts) == 1
        if return_before_ack:
            expect(page.locator("#training-runs")).to_contain_text("Submitted draft")
            expect(page).to_have_url(url)
            expect(name).to_have_value("Next draft")
            # Reverting that edit still refers to the accepted submission.
            name.fill("Submitted draft")
            with page.expect_request(lambda r: r.method == "POST"):
                page.get_by_role("button", name="Start training").click()
            api.post(held.pop(), "training-runs")
            assert api.posts[0] == api.posts[1]
            expect(page).to_have_url(ORIGIN + "/training/" + RUN_ID)
        else:
            page.go_back()
            expect(page).to_have_url(ORIGIN + "/training/" + RUN_ID)
            expect(page.get_by_role("heading", name="Submitted draft")).to_be_visible()
            page.get_by_role("link", name="New run", exact=True).click()
            expect(name).to_have_value("")
    finally:
        page.close()


def test_reload_recovers_exact_unconfirmed_training_request(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    api.drop_first_training_response = True
    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)
    bodies: list[str] = []
    page.on("request", lambda r: bodies.append(r.post_data) if r.method == "POST" else None)
    try:
        page.goto(ORIGIN + "/training/new")
        page.locator("#training-name").fill("Interrupted fit")
        page.locator("#training-advanced-settings > summary").click()
        page.locator("#training-parameters").fill('{"coefficient":1.00}')
        page.get_by_role("button", name="Start training").click()
        expect(page.locator("#training-submit-status")).to_contain_text("Could not connect")
        page.reload()
        resume = page.get_by_role("button", name="Resume submission · Interrupted fit")
        expect(resume).to_be_visible()
        assert len(api.posts) == 1
        resume.click()
        expect(page).to_have_url(ORIGIN + "/training/" + RUN_ID)
        assert len(api.runs) == 1 and api.posts[0] == api.posts[1]
        assert len(bodies) == 2 and bodies[0] == bodies[1] and "1.00" in bodies[0]
        page.goto(ORIGIN + "/training/new")
        expect(resume).to_have_count(0)
    finally:
        page.close()


@pytest.mark.parametrize("status", [429, 503])
def test_training_retries_respect_the_server_delay_across_reload(browser: Any, status: int) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    requests: list[tuple[str, str]] = []

    def submit(route: Any) -> None:
        requests.append((route.request.headers["idempotency-key"], route.request.post_data))
        if len(requests) == 1:
            route.fulfill(
                status=status,
                headers={"Retry-After": "120"},
                json={"error": {"message": "Please wait."}},
            )
        else:
            api.post(route, "training-runs")

    page = browser.new_page()
    page.clock.set_fixed_time("2027-01-01T12:00:00Z")
    page.route(ORIGIN + "/**", api.dispatch)
    page.route(ORIGIN + "/api/v1/training-runs", submit)
    try:
        page.goto(ORIGIN + "/training/new")
        page.locator("#training-name").fill("Deferred fit")
        start = page.get_by_role("button", name="Start training")
        feedback = page.locator("#training-submit-status")
        # Enter can reach the name field while the benchmark and labels are still loading.
        expect(start).to_be_enabled()
        with page.expect_request(lambda r: r.method == "POST" and r.url.endswith("/training-runs")):
            start.press("Enter")
        expect(feedback).to_contain_text("Retry in 120 seconds")
        page.clock.set_fixed_time("2027-01-01T12:01:00Z")
        start.press("Enter")
        expect(feedback).to_contain_text("Retry in 60 seconds")
        assert len(requests) == 1
        page.reload()
        page.clock.set_fixed_time("2027-01-01T12:01:59Z")
        resume = page.get_by_role("button", name="Resume submission · Deferred fit")
        resume.press("Enter")
        expect(feedback).to_contain_text("Retry in 1 second")
        assert len(requests) == 1
        page.clock.set_fixed_time("2027-01-01T12:02:00Z")
        resume.press("Enter")
        expect(page).to_have_url(ORIGIN + "/training/" + RUN_ID)
        assert len(requests) == 2 and requests[0] == requests[1]
    finally:
        page.close()


def test_unconfirmed_training_requests_with_the_same_name_replay_the_selected_settings(
    browser: Any,
) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    requests: list[tuple[str, str]] = []

    def submit(route: Any) -> None:
        requests.append((route.request.headers["idempotency-key"], route.request.post_data))
        if len(requests) <= 2:
            route.abort()
        else:
            api.post(route, "training-runs")

    page = browser.new_page(viewport={"width": 320, "height": 720})
    page.route(ORIGIN + "/**", api.dispatch)
    page.route(ORIGIN + "/api/v1/training-runs", submit)
    try:
        page.goto(ORIGIN + "/training/new")
        page.locator("#training-name").fill("Morning fit")
        page.locator("#training-advanced-settings > summary").press("Enter")
        start = page.get_by_role("button", name="Start training")
        for value in ("1.00", "2.00"):
            page.locator("#training-parameters").fill('{"coefficient":' + value + "}")
            expect(start).to_be_enabled()
            start.press("Enter")
            expect(page.locator("#training-submit-status")).to_contain_text("Could not connect")
        page.reload()
        resume = page.get_by_role("button", name="Resume submission · Morning fit")
        expect(resume).to_have_count(2)
        assert len(set(resume.all_inner_texts())) == 2
        review = page.locator("#training-unconfirmed details").last
        review.locator("summary").press("Enter")
        expect(review.locator("pre")).to_be_visible()
        assert review.locator("pre").text_content() == requests[1][1]
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        resume.last.press("Enter")
        expect(page).to_have_url(ORIGIN + "/training/" + RUN_ID)
        assert len(requests) == 3 and requests[0] != requests[1] == requests[2]
        assert "2.00" in requests[2][1]
    finally:
        page.close()


def test_sign_in_can_resume_training_before_the_old_request_finishes(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    page = browser.new_page()
    held: list[Any] = []
    account = {"principal": {"owner_id": "operator", "role": "admin"}, "csrf_token": "test"}
    page.route(ORIGIN + "/**", api.dispatch)
    page.route(
        "**/api/v1/session",
        lambda r: (
            r.fulfill(status=204) if r.request.method == "DELETE" else r.fulfill(json=account)
        ),
    )
    page.route(ORIGIN + "/api/v1/training-runs", lambda route: held.append(route))
    try:
        page.goto(ORIGIN + "/training/new")
        page.get_by_label("Run name (optional)").fill("Slow acknowledgement")
        with page.expect_request(lambda r: r.method == "POST"):
            page.get_by_role("button", name="Start training").click()
        page.get_by_role("button", name="Sign out").click()
        page.get_by_label("Access token").fill("replacement-token")
        page.get_by_role("button", name="Sign in", exact=True).click()
        page.get_by_role("link", name="Training", exact=True).click()
        page.get_by_role("link", name="New run", exact=True).click()

        resume = page.get_by_role("button", name="Resume submission · Slow acknowledgement")
        expect(resume).to_be_visible()
        with page.expect_request(lambda r: r.method == "POST"):
            resume.click()
        first, retry = held
        assert first.request.post_data == retry.request.post_data
        assert first.request.headers["idempotency-key"] == retry.request.headers["idempotency-key"]
        api.post(first, "training-runs")
        expect(page.get_by_role("button", name="Start training")).to_be_disabled()
        expect(page.locator("#training-submit-status")).to_have_text("Submitting training run…")
        api.post(retry, "training-runs")
        expect(page).to_have_url(ORIGIN + "/training/" + RUN_ID)
    finally:
        page.close()


def test_back_to_a_pending_draft_locks_start_and_resume_together(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    api.drop_first_training_response = True
    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)
    held: list[Any] = []
    try:
        page.goto(ORIGIN + "/training/new")
        name = page.locator("#training-name")
        start = page.get_by_role("button", name="Start training")
        name.fill("Unconfirmed")
        start.click()
        resume = page.get_by_role("button", name="Resume submission · Unconfirmed")
        expect(resume).to_be_enabled()

        page.route(ORIGIN + "/api/v1/training-runs", lambda r: held.append(r), times=1)
        name.fill("Pending")
        with page.expect_request(lambda r: r.method == "POST"):
            start.click()
        page.locator("#open-analyses").click()
        expect(page).to_have_url(ORIGIN + "/")
        page.go_back()
        expect(name).to_have_value("Pending")
        expect(start).to_be_disabled()
        expect(resume).to_be_disabled()

        name.fill("Separate draft")
        expect(start).to_be_enabled()
        expect(resume).to_be_enabled()
        held.pop().abort("connectionreset")
        expect(page.get_by_role("button", name="Resume submission · Pending")).to_be_enabled()
        expect(name).to_have_value("Separate draft")
        resume.click()
        expect(page).to_have_url(ORIGIN + "/training/" + RUN_ID)
        assert len(api.posts) == 2 and api.posts[0] == api.posts[1]
    finally:
        page.close()


def test_resuming_previous_request_leaves_an_edited_draft_independent(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    api.drop_first_training_response = True
    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)
    try:
        page.goto(ORIGIN + "/training/new")
        name = page.locator("#training-name")
        start = page.get_by_role("button", name="Start training")
        name.fill("Original settings")
        start.click()
        expect(page.locator("#training-submit-status")).to_contain_text("Could not connect")
        page.reload()
        name.fill("Next draft")
        page.get_by_role("button", name="Resume submission · Original settings").click()
        expect(page).to_have_url(ORIGIN + "/training/" + RUN_ID)
        page.get_by_role("link", name="New run", exact=True).click()
        expect(name).to_have_value("Next draft")
        name.fill("Original settings")
        start.click()
        expect(page).to_have_url(ORIGIN + "/training/" + RUN_ID)
        assert len(api.posts) == 3 and api.posts[0] == api.posts[1]
        assert api.posts[2][:2] == api.posts[0][:2] and api.posts[2][2] != api.posts[0][2]
    finally:
        page.close()


def test_explicit_new_run_can_use_the_same_settings_as_a_pending_submission(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    held: list[Any] = []
    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)
    page.route(ORIGIN + "/api/v1/training-runs", lambda route: held.append(route))
    try:
        url = ORIGIN + "/training/new"
        page.goto(url)
        start = page.get_by_role("button", name="Start training")
        with page.expect_request(lambda r: r.method == "POST"):
            start.click()
        page.locator("#open-analyses").click()
        page.locator("#open-training").click()
        page.get_by_role("link", name="New run", exact=True).click()
        with page.expect_request(lambda r: r.method == "POST"):
            start.click()
        first, second = held
        assert first.request.post_data == second.request.post_data
        assert first.request.headers["idempotency-key"] != second.request.headers["idempotency-key"]
        with page.expect_response(lambda r: r.request.method == "POST"):
            api.post(first, "training-runs")
        expect(page.locator("#training-runs li")).to_have_count(1)
        expect(page).to_have_url(url)
        expect(start).to_be_disabled()
        api.post(second, "training-runs")
        expect(page).to_have_url(ORIGIN + "/training/" + RUN_ID)
    finally:
        page.close()


def test_signout_clears_the_previous_owners_unconfirmed_training_controls(browser: Any) -> None:
    expect = pytest.importorskip("playwright.sync_api").expect
    api = TrainingAPI()
    api.drop_first_training_response = True
    page = browser.new_page()
    page.route(ORIGIN + "/**", api.dispatch)
    try:
        page.goto(ORIGIN + "/training/new")
        page.locator("#training-name").fill("Operator private draft")
        page.get_by_role("button", name="Start training").click()
        pending = page.locator("#training-unconfirmed")
        expect(pending).to_contain_text("Operator private draft")
        page.get_by_role("button", name="Sign out").click()
        expect(page.get_by_label("Access token")).to_be_visible()
        expect(pending).to_be_empty()
    finally:
        page.close()
