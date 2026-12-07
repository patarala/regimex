"""Exercise the component-update entry point without a Docker daemon."""

import json
import os
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "deploy/update_components.py"
ROLES = ["api", "analysis-worker", "admin-worker", "maintenance-worker"]


def rollout(
    tmp_path: Path,
    roles: list[str],
    *,
    states: str,
    fail: str = "",
    standby: bool = False,
    next_states: str = "",
    states_after_up: str = "",
    project: Mapping[str, object] | None = None,
    image_after_up: str = "",
) -> tuple[subprocess.CompletedProcess[str], list[list[str]]]:
    docker = tmp_path / "docker"
    docker.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "args = sys.argv[1:]\n"
        "assert os.environ['COMPOSE_FILE'] == 'compose.yaml:compose.s3.yaml'\n"
        "assert os.environ['COMPOSE_PROJECT_NAME'] == 'lab'\n"
        "if args[:2] == ['image', 'inspect']:\n"
        "    print('sha256:' + '1' * 64)\n"
        "elif args[:2] == ['image', 'pull']:\n"
        "    pass\n"
        "elif args[0] == 'inspect':\n"
        "    prior = open('calls.jsonl').read()\n"
        "    changed = os.environ['NEXT_STATES'] if '\"inspect\"' in prior else ''\n"
        "    if '\"up\"' in prior: changed = os.environ['STATES_AFTER_UP'] or changed\n"
        "    for index, state in enumerate((changed or os.environ['STATES']).splitlines()):\n"
        "        identity, sep, state = state.rpartition('|')\n"
        "        health = state if len(state.split()) == 4 else state + ' healthy'\n"
        "        image = os.environ['IMAGE_AFTER_UP'] if '\"up\"' in prior else ''\n"
        "        print(identity or str(index), health, image or ('sha256:' + '1' * 64))\n"
        "else:\n"
        "    assert args[:3] == ['compose', '--profile', 'service']\n"
        "    args = args[3:]\n"
        "    if args[:2] == ['--profile', 'standby']: args = args[2:]\n"
        "    if args[:2] == ['-f', '-']:\n"
        "        args = args[2:]\n"
        "        with open('probe-project.json', 'w') as f: json.dump(json.load(sys.stdin), f)\n"
        "    if args[0] == 'config': print(os.environ['PROJECT_CONFIG'])\n"
        "    if '--services' in args and os.environ['HAS_STANDBY'] == '1': print('api-standby')\n"
        "    if args[0] == 'ps': print('existing-container')\n"
        "with open('calls.jsonl', 'a') as out: print(json.dumps(args), file=out)\n"
        "if ' '.join(args).startswith(os.environ['FAIL'] or 'unused'):\n"
        "    sys.exit('compose failed')\n"
    )
    docker.chmod(0o700)
    env = dict(
        os.environ,
        PATH=f"{tmp_path}:{os.environ['PATH']}",
        COMPOSE_FILE="compose.yaml:compose.s3.yaml",
        COMPOSE_PROJECT_NAME="lab",
        STATES=states,
        NEXT_STATES=next_states,
        STATES_AFTER_UP=states_after_up,
        HAS_STANDBY=str(int(standby)),
        REGIMEX_HAPROXY_SOCKET="",
        FAIL=fail,
        IMAGE_AFTER_UP=image_after_up,
        PROJECT_CONFIG=json.dumps(
            project
            or {
                "name": "lab",
                "services": {name: {"image": "example/" + name + ":local"} for name in ROLES},
            }
        ),
        DOCKER_DEFAULT_PLATFORM="",
    )
    result = subprocess.run(
        [sys.executable, str(SCRIPT), *roles], cwd=tmp_path, env=env, capture_output=True, text=True
    )
    log = tmp_path / "calls.jsonl"
    return result, [
        json.loads(line) for line in log.read_text().splitlines()
    ] if log.exists() else []


def test_update_checks_new_images_then_replaces_requested_roles_in_reader_order(
    tmp_path: Path,
) -> None:
    states = "\n".join(
        [
            *(f"{role} False running" for role in ROLES),
            "analysis-worker False running",
            "api True exited",
        ]
    )
    result, calls = rollout(tmp_path, [*reversed(ROLES), "api"], states=states)
    assert result.returncode == 0, result.stderr
    changes = [args for args in calls if args[0] not in {"ps", "inspect", "image", "config"}]
    ordered = ["api", "maintenance-worker", "analysis-worker", "admin-worker"]
    assert changes[0] == ["build", "api", "analysis-worker"]
    assert changes[1:5] == [
        [
            "run",
            "--rm",
            "--no-deps",
            "--pull",
            "never",
            "-T",
            role,
            "service",
            "health",
            "--component",
            "database",
        ]
        for role in ordered
    ]
    assert [args[-1] for args in changes[5:]] == ordered
    for args in changes[5:]:
        assert args[:7] == [
            "up",
            "--no-deps",
            "--no-build",
            "--pull",
            "never",
            "--wait",
            "--wait-timeout",
        ]
        assert args[-3:-1] == ["--scale", f"{args[-1]}={2 if args[-1] == 'analysis-worker' else 1}"]


@pytest.mark.parametrize("fail", ["build", "run --rm"])
def test_failed_build_or_schema_probe_keeps_running_services(tmp_path: Path, fail: str) -> None:
    result, calls = rollout(
        tmp_path, ["analysis-worker"], states="analysis-worker False running", fail=fail
    )
    assert result.returncode and "compose failed" in result.stderr
    assert ["build", "analysis-worker"] in calls
    assert all(args[0] != "up" for args in calls)


@pytest.mark.parametrize("source", ["--no-build", "--pull"])
def test_prebuilt_rollout_checks_only_selected_images_before_schema_probes(
    tmp_path: Path, source: str
) -> None:
    cpu_ref = "example/cpu:release-2"
    api_ref = "example/web:release-2"
    cpu = {
        "image": cpu_ref,
        "build": {"target": "worker"},
        "platform": "linux/amd64",
    }
    api = {"image": api_ref, "build": {"target": "api"}}
    project = {
        "name": "lab",
        "services": {
            "api": api,
            "analysis-worker": cpu,
            "admin-worker": cpu,
            "migrate": {"image": "example/migrate:release-2"},
            "postgres": {"image": "postgres:16"},
        },
        "secrets": {"dsn": {"file": "/deployment/secrets/dsn"}},
    }
    roles = ["api", "analysis-worker", "admin-worker"]
    result, calls = rollout(
        tmp_path,
        [source, *roles],
        states="\n".join(f"{r} False running" for r in roles),
        project=project,
    )
    assert result.returncode == 0, result.stderr
    actions = [c for c in calls if c[0] not in {"ps", "inspect"}]
    preflight = [["config", "--format", "json", *roles]]
    for image, platform in ((api_ref, []), (cpu_ref, ["--platform", "linux/amd64"])):
        if source == "--pull":
            preflight.append(["image", "pull", *platform, image])
        preflight.append(["image", "inspect", *platform, "--format", "{{.Id}}", image])
    assert actions[: len(preflight)] == preflight
    rollout_actions = actions[len(preflight) :]
    assert [a[0] for a in rollout_actions] == ["run"] * 3 + ["up"] * 3
    for action in rollout_actions:
        assert action[action.index("--pull") + 1] == "never"
    probes = json.loads((tmp_path / "probe-project.json").read_text())
    assert probes["name"] == project["name"] and probes["secrets"] == project["secrets"]
    assert probes["services"]["api"] == {"image": "sha256:" + "1" * 64}
    assert probes["services"]["admin-worker"] == {
        "image": "sha256:" + "1" * 64,
        "platform": "linux/amd64",
    }


def test_failed_registry_fetch_keeps_all_running_containers(tmp_path: Path) -> None:
    result, calls = rollout(
        tmp_path,
        ["--pull", "api", "analysis-worker"],
        states="api False running\nanalysis-worker False running",
        fail="image pull example/analysis-worker:local",
    )
    assert result.returncode and "compose failed" in result.stderr
    assert [call[-1] for call in calls if call[:2] == ["image", "pull"]] == [
        "example/api:local",
        "example/analysis-worker:local",
    ]
    assert all(call[0] not in {"build", "run", "up"} for call in calls)


def test_registry_and_local_only_modes_are_exclusive(tmp_path: Path) -> None:
    result, calls = rollout(tmp_path, ["--pull", "--no-build", "api"], states="")
    assert result.returncode and "not allowed" in result.stderr
    assert not calls


@pytest.mark.parametrize("reason", ["missing", "no_tag", "probe_failed"])
def test_prebuilt_rollout_never_replaces_after_a_failed_preflight(
    tmp_path: Path, reason: str
) -> None:
    service = {"build": {"context": "."}} if reason == "no_tag" else {"image": "new:cpu"}
    project = {"services": {"api": {"image": "new:api"}, "analysis-worker": service}, "name": "lab"}
    failure = {
        "missing": "image inspect --format {{.Id}} new:cpu",
        "no_tag": "",
        "probe_failed": "run --rm",
    }[reason]
    result, calls = rollout(
        tmp_path,
        ["--no-build", "api", "analysis-worker"],
        states="api False running\nanalysis-worker False running",
        project=project,
        fail=failure,
    )
    assert result.returncode != 0
    assert not any(c[0] in {"build", "up"} for c in calls)
    assert any(c[0] == "run" for c in calls) == (reason == "probe_failed")


def test_failed_api_update_stops_before_writer(tmp_path: Path) -> None:
    result, calls = rollout(
        tmp_path,
        ["analysis-worker", "api"],
        states="api False running\nanalysis-worker False running",
        fail="up",
    )
    assert result.returncode and "compose failed" in result.stderr
    assert [args[-1] for args in calls if args[0] == "up"] == ["api"]


@pytest.mark.parametrize("states", ["api False exited", "api True running"])
def test_offline_role_is_not_started(tmp_path: Path, states: str) -> None:
    result, calls = rollout(tmp_path, ["api"], states=states)
    assert result.returncode
    assert [args[0] for args in calls] == ["ps", "inspect"]


def test_stateful_services_and_one_offs_cannot_be_selected(tmp_path: Path) -> None:
    result, calls = rollout(tmp_path, ["postgres", "migrate"], states="")
    assert result.returncode and "invalid choice" in result.stderr
    assert calls == []


def test_concurrent_resize_stops_before_replacement(tmp_path: Path) -> None:
    worker = "analysis-worker False running"
    result, calls = rollout(
        tmp_path, ["analysis-worker"], states=worker, next_states=f"{worker}\n{worker}"
    )
    assert result.returncode and "Replica counts changed" in result.stderr
    assert all(args[0] != "up" for args in calls)


def test_scale_change_while_waiting_for_api_health_keeps_new_worker_count(tmp_path: Path) -> None:
    worker = "analysis-worker False running"
    initial = f"api False running\n{worker}"
    result, calls = rollout(
        tmp_path, ["api", "analysis-worker"], states=initial, states_after_up=f"{initial}\n{worker}"
    )
    assert result.returncode and "Replica counts changed" in result.stderr
    assert [args[-1] for args in calls if args[0] == "up"] == ["api"]


def test_repaired_image_can_replace_a_restart_looping_worker(tmp_path: Path) -> None:
    result, calls = rollout(
        tmp_path,
        ["admin-worker"],
        states="admin-worker False restarting",
        states_after_up="admin-worker False running healthy",
    )
    assert result.returncode == 0, result.stderr
    assert [args[-3:] for args in calls if args[0] == "up"] == [
        ["--scale", "admin-worker=1", "admin-worker"]
    ]


def test_api_losing_readiness_stops_the_report_writer_update(tmp_path: Path) -> None:
    worker = "analysis-worker False running"
    result, calls = rollout(
        tmp_path,
        ["api", "analysis-worker"],
        states=f"api False running\n{worker}",
        states_after_up=f"api False running unhealthy\n{worker}",
    )
    assert result.returncode and "api is no longer healthy" in result.stderr
    assert [args[-1] for args in calls if args[0] == "up"] == ["api"]


@pytest.mark.parametrize(
    ("final_state", "message"),
    [
        ("api False running unhealthy", "no longer healthy"),
        ("api False running healthy\napi False running healthy", "Replica counts changed"),
    ],
)
def test_update_rechecks_health_and_scale_after_the_last_replacement(
    tmp_path: Path, final_state: str, message: str
) -> None:
    result, calls = rollout(
        tmp_path, ["api"], states="api False running", states_after_up=final_state
    )
    assert result.returncode and message in result.stderr
    assert [args[-1] for args in calls if args[0] == "up"] == ["api"]


@pytest.mark.parametrize(
    ("role", "builder"), [("admin-worker", "analysis-worker"), ("maintenance-worker", "api")]
)
def test_shared_image_update_only_applies_to_the_selected_role(
    tmp_path: Path, role: str, builder: str
) -> None:
    result, calls = rollout(tmp_path, [role], states=f"{role} False running")
    assert result.returncode == 0, result.stderr
    assert [args for args in calls if args[0] == "build"] == [["build", builder]]
    updates = [args for args in calls if args[0] == "up"]
    assert len(updates) == 1 and updates[0][-1] == role
    assert "--force-recreate" not in updates[0]


def test_replacement_at_unchanged_scale_stops_a_stale_rollout(tmp_path: Path) -> None:
    result, calls = rollout(
        tmp_path,
        ["analysis-worker"],
        states="old|analysis-worker False running",
        next_states="new|analysis-worker False running",
    )
    assert result.returncode and "replaced concurrently" in result.stderr
    assert all(args[0] != "up" for args in calls)


def test_haproxy_waits_for_a_completed_readiness_check(monkeypatch: pytest.MonkeyPatch) -> None:
    import runpy

    module = runpy.run_path(str(SCRIPT.with_name("haproxy_rollout.py")))
    balancer = module["Balancer"](Path("admin.sock"), 1)
    header = "# pxname,svname,status,weight,scur,qcur,check_status,check_code,addr\n"
    primary = "regimex_api,api-a,UP,1,1,0,L7OK,200,127.0.0.1:8443\n"
    standby = "regimex_api,api-b,UP,1,0,0,{},{}," + "127.0.0.1:8444\n"
    responses = iter(
        header + primary + standby.format(s, c) for s, c in [("* L7OK", 0), ("L7OK", 200)]
    )
    monkeypatch.setattr(balancer, "command", lambda _: next(responses))
    balancer.verify_listeners({"api": "[::]:8443\n0.0.0.0:8443", "api-standby": "127.0.0.1:8444"})


def test_haproxy_rejects_a_truncated_server_row_before_draining(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import runpy

    balancer = runpy.run_path(str(SCRIPT.with_name("haproxy_rollout.py")))["Balancer"](Path("s"), 1)
    stats = (
        "# pxname,svname,status,weight,scur,qcur,check_status,check_code,addr\n"
        "regimex_api,api-a,UP,1,1,0,L7OK,200\n"
        "regimex_api,api-b,UP,1,1,0,L7OK,200,127.0.0.1:8444\n"
    )
    monkeypatch.setattr(balancer, "command", lambda _: stats)
    with pytest.raises(ValueError, match=r"Incomplete.*api-a"):
        balancer.servers()


@pytest.mark.parametrize("failure", ["peer", "drain", "replace"])
def test_failed_rollout_preserves_healthy_capacity(
    monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    import runpy

    balancer = runpy.run_path(str(SCRIPT.with_name("haproxy_rollout.py")))["Balancer"](
        Path("socket"), 1
    )
    primary = {
        "svname": "api-a",
        "status": "DOWN" if failure == "peer" else "UP",
        "weight": "1",
        "check_status": "L7OK",
        "check_code": "200",
    }
    changes = []
    monkeypatch.setattr(
        balancer, "servers", lambda: {"api-a": primary, "api-b": {"status": "UP", "weight": "1"}}
    )
    monkeypatch.setattr(balancer, "set_server", lambda name, field, value: changes.append(value))

    def wait(*args: object) -> None:
        if failure == "drain":
            raise ValueError("Timed out")

    def replace() -> None:
        changes.append("replace")
        raise ValueError("Failed")

    monkeypatch.setattr(balancer, "wait", wait)
    with pytest.raises(ValueError):
        balancer.replace("api-standby", replace)
    assert (
        changes
        == {"peer": [], "drain": ["drain", "ready"], "replace": ["drain", "replace"]}[failure]
    )


def test_running_standby_requires_a_balanced_api_rollout(tmp_path: Path) -> None:
    result, calls = rollout(tmp_path, ["api"], states="api False running", standby=True)
    assert result.returncode and "REGIMEX_HAPROXY_SOCKET" in result.stderr
    assert all(call[0] not in {"build", "up"} for call in calls)


def test_replacement_needs_a_new_balancer_readiness_check(monkeypatch: pytest.MonkeyPatch) -> None:
    import runpy

    balancer = runpy.run_path(str(SCRIPT.with_name("haproxy_rollout.py")))["Balancer"](
        Path("socket"), 1
    )
    row = {
        "status": "UP",
        "weight": "1",
        "check_status": "L7OK",
        "check_code": "200",
        "scur": "0",
        "qcur": "0",
    }
    rows = {"api-a": row.copy(), "api-b": row.copy()}
    commands = []
    monkeypatch.setattr(balancer, "servers", lambda: rows)

    def set_server(name: str, field: str, value: str) -> None:
        commands.append((field, value))
        rows[name]["status"] = "DRAIN" if field == "state" and value == "drain" else "DOWN"

    monkeypatch.setattr(balancer, "set_server", set_server)
    with pytest.raises(ValueError, match="become ready"):
        balancer.replace("api-standby", lambda: commands.append(("replace", "")))
    assert commands == [("state", "drain"), ("replace", ""), ("health", "down")]


def test_prebuilt_probe_preserves_resolved_compose_literals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import runpy
    import shutil
    from typing import Any

    compose = ["docker", "compose", "--profile", "service"]
    if (
        not shutil.which("docker")
        or subprocess.run(
            ["docker", "compose", "version"], capture_output=True, timeout=30
        ).returncode
    ):
        pytest.skip("The Docker Compose plugin is required to resolve the deployment")

    literal = "literal-$-${TRAP}-$$"
    escaped = literal.replace("$", "$$")
    (tmp_path / f"{literal}.env").write_text(f"FROM_FILE='{literal}'\n")
    (tmp_path / literal).write_text("fixture")
    project = {
        "name": "probe-fixture",
        "services": {
            "api": {
                "profiles": ["service"],
                "image": "example/probe:local",
                "build": ".",
                "env_file": [f"./{escaped}.env"],
                "environment": {literal: escaped},
                "labels": {literal: escaped},
                "command": ["sh", "-c", f"echo '{escaped}'"],
                "volumes": [f"./{escaped}:/fixture/{escaped}:ro"],
                "secrets": ["input"],
            }
        },
        "secrets": {"input": {"file": f"./{escaped}"}},
    }
    source = tmp_path / "compose.json"
    source.write_text(json.dumps(project))
    for key in os.environ.copy():
        if key.startswith("COMPOSE_"):
            monkeypatch.delenv(key)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("COMPOSE_FILE", str(source))
    monkeypatch.setenv("TRAP", "unexpected-interpolation")
    config = ["config", "--format", "json", "api"]
    expected = json.loads(subprocess.check_output([*compose, *config], timeout=30))
    service = expected["services"]["api"]
    del service["build"]
    service["image"] = "sha256:" + "1" * 64
    assert service["environment"] == {escaped: escaped, "FROM_FILE": escaped}
    assert service["labels"] == {escaped: escaped}
    assert service["command"] == ["sh", "-c", f"echo '{escaped}'"]
    assert Path(service["volumes"][0]["source"]).name == escaped
    assert service["volumes"][0]["target"] == f"/fixture/{escaped}"
    assert Path(expected["secrets"]["input"]["file"]).name == escaped

    run = subprocess.run

    def run_without_daemon(args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[Any]:
        if args[:2] == ["docker", "image"]:
            assert args == [
                "docker",
                "image",
                "inspect",
                "--format",
                "{{.Id}}",
                "example/probe:local",
            ]
            return subprocess.CompletedProcess(args, 0, stdout="sha256:" + "1" * 64)
        kwargs["timeout"] = 30
        return run(args, **kwargs)

    monkeypatch.delenv("DOCKER_DEFAULT_PLATFORM", raising=False)
    with monkeypatch.context() as scoped:
        scoped.setattr(subprocess, "run", run_without_daemon)
        probe, _ = runpy.run_path(str(SCRIPT))["probe_project"](["api"], image_source="local")
    actual = json.loads(
        subprocess.check_output([*compose, "-f", "-", *config], input=probe, timeout=30)
    )
    assert actual == expected


def test_replacement_waits_for_queued_work_and_confirmed_routing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import runpy
    from collections.abc import Callable

    balancer = runpy.run_path(str(SCRIPT.with_name("haproxy_rollout.py")))["Balancer"](Path("s"), 1)
    row = {
        "status": "UP",
        "weight": "1",
        "check_status": "L7OK",
        "check_code": "200",
        "scur": "0",
        "qcur": "0",
    }
    monkeypatch.setattr(balancer, "servers", lambda: {"api-a": row, "api-b": row})
    changes = []
    monkeypatch.setattr(balancer, "set_server", lambda name, field, value: changes.append(value))

    def wait(name: str, predicate: Callable[[dict[str, str]], bool], description: str) -> None:
        if description == "to drain":
            assert not predicate({**row, "status": "DRAIN", "qcur": "1"})
            assert predicate({**row, "status": "DRAIN"})
        if description == "to receive traffic":
            assert not predicate({**row, "weight": "0"})
            raise ValueError("routing check failed")

    monkeypatch.setattr(balancer, "wait", wait)
    with pytest.raises(ValueError, match="routing check failed"):
        balancer.replace("api", lambda: changes.append("replace"))
    assert changes == ["drain", "replace", "down", "ready", "drain"]


def test_changed_image_tag_stops_rollout_before_another_role(tmp_path: Path) -> None:
    result, calls = rollout(
        tmp_path,
        ["api", "analysis-worker"],
        states="api False running\nanalysis-worker False running",
        image_after_up="sha256:" + "9" * 64,
    )
    assert result.returncode and "different image from its schema probe" in result.stderr
    assert [args[-1] for args in calls if args[0] == "up"] == ["api"]


def test_disabled_weight_is_preserved_before_any_rollout(monkeypatch: pytest.MonkeyPatch) -> None:
    import runpy
    from unittest.mock import Mock

    balancer = runpy.run_path(str(SCRIPT.with_name("haproxy_rollout.py")))["Balancer"](
        Path("socket"), 1
    )
    peer = {"status": "UP", "weight": "1", "check_status": "L7OK", "check_code": "200"}
    monkeypatch.setattr(
        balancer, "servers", lambda: {"api-a": peer, "api-b": {**peer, "weight": "0"}}
    )
    change = Mock()
    monkeypatch.setattr(balancer, "set_server", change)
    with pytest.raises(ValueError, match="positive weight"):
        balancer.replace("api-standby", change)
    change.assert_not_called()
