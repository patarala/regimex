"""Read-only MCP server for one instruction trial. Log exactly which snippets were delivered."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

TREE = Path(os.environ["TRIAL_TREE"])
LOG = Path(os.environ["TRIAL_LOG"])
FILES = subprocess.check_output(
    ["git", "ls-tree", "-r", "--name-only", "HEAD"], cwd=TREE, text=True
).splitlines()


def blob(path):
    if path not in FILES:
        raise ValueError("No such tracked file")
    return subprocess.check_output(["git", "show", "HEAD:" + path], cwd=TREE).decode("utf-8")


def call(name, args):
    paths = []
    if name == "list_files":
        output = "\n".join(p for p in FILES if args.get("contains", "").lower() in p.lower())
    elif name == "read_file":
        path = args["path"]
        lines = blob(path).splitlines()
        first = max(1, args.get("first_line", 1))
        output = "\n".join(
            f"{n}: {line}" for n, line in enumerate(lines[first - 1 : first + 119], first)
        )
        paths.append(path)
    elif name == "find_text":
        term = args["literal"].casefold()
        if not term:
            raise ValueError("Supply a nonempty literal")
        matches = []
        for path in FILES:
            if not path.startswith(args.get("prefix", "")) or path == "uv.lock":
                continue
            for n, line in enumerate(blob(path).splitlines(), 1):
                if term in line.casefold():
                    matches.append(f"{path}:{n}: {line[:320]}")
                    paths.append(path)
                if len(matches) == 20:
                    break
            if len(matches) == 20:
                break
        output = "\n".join(matches)
    else:
        raise ValueError("Unknown tool")
    output = output[:32000]
    with LOG.open("a") as log:
        print(
            json.dumps(
                {
                    "tool": name,
                    "arguments": args,
                    "paths": sorted(set(paths)),
                    "content": output,
                    "sha256": hashlib.sha256(output.encode()).hexdigest(),
                }
            ),
            file=log,
        )
    return {"content": [{"type": "text", "text": output or "(empty)"}]}


def tool(name, desc, fields, required):
    return {
        "name": name,
        "description": desc,
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "openWorldHint": False},
        "inputSchema": {
            "type": "object",
            "properties": {k: {"type": v} for k, v in fields.items()},
            "required": required,
            "additionalProperties": False,
        },
    }


TOOLS = [
    tool("list_files", "List tracked paths containing a substring.", {"contains": "string"}, []),
    tool(
        "read_file",
        "Read 120 numbered lines from a tracked file.",
        {"path": "string", "first_line": "integer"},
        ["path"],
    ),
    tool(
        "find_text",
        "Find up to 20 text matches, optionally under a path prefix.",
        {"literal": "string", "prefix": "string"},
        ["literal"],
    ),
]


def main():
    for line in sys.stdin:
        req = json.loads(line)
        if "id" not in req:
            continue
        method, params = req["method"], req.get("params", {})
        response = {"jsonrpc": "2.0", "id": req["id"]}
        try:
            if method == "initialize":
                result = {
                    "protocolVersion": params["protocolVersion"],
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "checkout", "version": "1"},
                }
            elif method == "tools/list":
                result = {"tools": TOOLS}
            elif method == "tools/call":
                try:
                    result = call(params["name"], params["arguments"])
                except (ValueError, KeyError) as exc:
                    result = {"isError": True, "content": [{"type": "text", "text": str(exc)}]}
            elif method == "resources/list":
                result = {"resources": []}
            elif method == "resources/templates/list":
                result = {"resourceTemplates": []}
            elif method == "ping":
                result = {}
            else:
                raise ValueError("Unsupported method")
            response["result"] = result
        except ValueError as exc:
            response["error"] = {"code": -32601, "message": str(exc)}
        print(json.dumps(response), flush=True)


if __name__ == "__main__":
    main()
