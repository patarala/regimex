"""Prepare immutable condition commits and run fresh Codex authors behind a logged reader."""

import argparse
import concurrent.futures
import hashlib
import io
import json
import os
import random
import re
import secrets
import subprocess
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PLAN = json.loads((HERE / "protocol.json").read_text())


def git(root, *args):
    return subprocess.check_output(["git", *args], cwd=root)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def prepare(out):
    out.mkdir(parents=True, exist_ok=True)
    if (out / "allocation.json").exists():
        raise ValueError("Refusing to overwrite an existing allocation")
    base = PLAN["baseline"]
    packed = git(Path.cwd(), "archive", base)
    original = git(Path.cwd(), "show", base + ":AGENTS.md").decode()
    domain = original[original.index("- **Observations") : original.index("- **Terminal")]
    conditions = {}
    nontext = None
    for condition, root in [
        ("A", original),
        ("B", domain),
        ("C", "Preserve unrelated changes.\n"),
        ("D", ""),
    ]:
        tree = out / secrets.token_hex(8)
        tree.mkdir()
        with tarfile.open(fileobj=io.BytesIO(packed)) as tar:
            tar.extractall(tree, filter="data")
        for path in tree.rglob("*.md"):
            name = path.relative_to(tree).as_posix()
            if (
                condition != "A"
                and name != "AGENTS.md"
                and not (condition == "B" and name in ("docs/models.md", "docs/quality.md"))
            ):
                path.unlink()
        (tree / "AGENTS.md").write_text(root)
        git(tree, "init", "-q")
        git(tree, "add", "-f", ".")
        git(
            tree,
            "-c",
            "user.name=Trial",
            "-c",
            "user.email=trial@example.invalid",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "-qm",
            "Snapshot",
        )
        actual = git(tree, "ls-tree", "-r", "HEAD").splitlines()
        code = [line for line in actual if not line.endswith(b".md")]
        if nontext is None:
            assert actual == git(Path.cwd(), "ls-tree", "-r", base).splitlines()
            nontext = code
        assert code == nontext and not git(tree, "status", "--porcelain")
        conditions[condition] = {
            "tree": tree.name,
            "commit": git(tree, "rev-parse", "HEAD").decode().strip(),
            "injected_bytes": len(root.encode()),
            "injected_sha256": sha(root.encode()),
        }
    trials = []
    for _ in range(3):
        order = list(conditions)
        random.SystemRandom().shuffle(order)
        trials.extend({"condition": c, "id": secrets.token_hex(6)} for c in order)
    save(
        out / "allocation.json",
        {
            "conditions": conditions,
            "trials": trials,
            "identical_non_markdown_sha256": sha(b"\n".join(nontext)),
        },
    )


def cli(model, directory):
    args = [
        "codex",
        "exec",
        "--ignore-user-config",
        "--ignore-rules",
        "--ephemeral",
        "--skip-git-repo-check",
        "--json",
        "-s",
        "read-only",
        "-C",
        str(directory),
        "-m",
        model,
        "-c",
        'model_reasoning_effort="medium"',
        "-c",
        'web_search="disabled"',
        "-c",
        "project_doc_max_bytes=0",
        "--enable",
        "skip_host_skill_discovery",
    ]
    args.extend(isolation_flags())
    return args


def isolation_flags():
    flags = []
    for key in ("apps", "plugins", "shell_tool", "unified_exec", "multi_agent", "skill_search"):
        flags.extend(("--disable", key))
    directory = Path(os.environ.get("CODEX_HOME", Path.home() / ".codex")) / "skills" / ".system"
    disabled = [
        "{path=" + json.dumps(str(p)) + ",enabled=false}"
        for p in sorted(directory.glob("*/SKILL.md"))
    ]
    return [*flags, "-c", "skills.config=[" + ",".join(disabled) + "]"]


def check_prompt(directory, prompt):
    command = [
        "codex",
        "-C",
        str(directory),
        "-c",
        "project_doc_max_bytes=0",
        "--enable",
        "skip_host_skill_discovery",
        *isolation_flags(),
        "debug",
        "prompt-input",
        prompt,
    ]
    run = subprocess.run(command, cwd=directory, text=True, capture_output=True, check=True)

    def strings(obj):
        if isinstance(obj, dict):
            for item in obj.values():
                yield from strings(item)
        elif isinstance(obj, list):
            for item in obj:
                yield from strings(item)
        elif isinstance(obj, str):
            yield obj

    pieces = list(strings(json.loads(run.stdout)))
    assert any(prompt in value for value in pieces)
    ambient = "\n".join(value.replace(prompt, "") for value in pieces)
    catalog = re.findall(r"^- [^\n]+?\(file: [^\n]+?\)", ambient, re.M)
    markers = (
        "Check the current branch and diff before editing.",
        "Freeze choices before opening the final benchmark",
        "Preserve unrelated changes.",
    )
    leaks = [text for text in markers if text in ambient]
    assert not catalog and not leaks, "Unexpected instructions or skills in reconstructed prompt"
    return {
        "explicit_prompt_sha256": sha(prompt.encode()),
        "external_skill_entries": len(catalog),
        "baseline_root_markers_outside_supplied_text": len(leaks),
    }


def author(out, trial, conditions, model):
    work = out / trial["id"]
    work.mkdir()
    work.chmod(0o700)
    neutral = work / "empty"
    neutral.mkdir()
    tree = out / conditions[trial["condition"]]["tree"]
    root = (tree / "AGENTS.md").read_text()
    schema = {
        "type": "object",
        "properties": {k: {"type": "string"} for k in ("source", "test")},
        "required": ["source", "test"],
        "additionalProperties": False,
    }
    save(work / "schema.json", schema)
    prompt = (
        "You maintain the checkout exposed by the checkout MCP reader. Its root "
        "instructions are supplied below. Consult source, tests or documentation as you "
        "normally would. Only the checkout tools may be used. This is a read-only code "
        "review interface: submit complete replacement file contents in the structured "
        "response, with source and test fields. Do not use any other filesystem, network, "
        "or collaboration tools.\n<repository_instructions>\n"
        + root
        + "</repository_instructions>\nTask: "
        + PLAN["task"]
    )
    (work / "prompt.txt").write_text(prompt)
    save(work / "prompt-audit.json", check_prompt(neutral, prompt))
    cmd = [
        *cli(model, neutral),
        "-c",
        'mcp_servers.checkout.command="/usr/bin/python3"',
        "-c",
        "mcp_servers.checkout.args=" + json.dumps([str(HERE / "reader.py")]),
        "-c",
        "mcp_servers.checkout.env={TRIAL_TREE="
        + json.dumps(str(tree))
        + ",TRIAL_LOG="
        + json.dumps(str(work / "reads.jsonl"))
        + "}",
        "--output-schema",
        str(work / "schema.json"),
        "-o",
        str(work / "output.json"),
        "-",
    ]
    with (work / "events.jsonl").open("w") as events, (work / "stderr.txt").open("w") as err:
        proc = subprocess.run(
            cmd, input=prompt, text=True, stdout=events, stderr=err, timeout=900, cwd=neutral
        )
    print(trial["id"], proc.returncode, flush=True)
    return proc.returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "authors"])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--model", default="gpt-6.2-sol")
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    out = args.directory.resolve()
    if args.action == "prepare":
        prepare(out)
        return
    alloc = json.loads((out / "allocation.json").read_text())
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        jobs = [
            pool.submit(author, out, row, alloc["conditions"], args.model)
            for row in alloc["trials"]
            if not (out / row["id"]).exists()
        ]
        errors = sum(j.result() != 0 for j in jobs)
    if errors:
        raise SystemExit(f"{errors} sessions failed")


if __name__ == "__main__":
    main()
