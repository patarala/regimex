"""Find a Regimex handler or model in the checkout without running it."""

import argparse
import ast
import inspect
import textwrap
import tomllib
from collections.abc import Callable, Iterator
from difflib import get_close_matches
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]


def location(target: Callable[..., object]) -> str:
    source = inspect.unwrap(target)
    path = Path(inspect.getfile(source)).resolve().relative_to(ROOT)
    return f"{path.as_posix()}:{inspect.getsourcelines(source)[1]}"


def missing(kind: str, name: str, choices: list[str]) -> str:
    nearby = get_close_matches(name, choices) or sorted(choices)
    return f"Unknown {kind}. Try one of {', '.join(nearby)}."


def command(words: list[str]) -> None:
    from typer.core import TyperGroup
    from typer.main import get_command

    from regimex.cli import app

    cmd = get_command(app)
    for word in words:
        if not isinstance(cmd, TyperGroup):
            raise ValueError("Only pass the command name, without options or arguments.")
        if word not in cmd.commands:
            raise ValueError(missing("command", word, list(cmd.commands)))
        cmd = cmd.commands[word]
    if isinstance(cmd, TyperGroup):
        print("Commands", *sorted(cmd.commands))
    elif cmd.callback:
        print("regimex", *words, location(cmd.callback))


def model(name: str | None) -> None:
    from regimex.model_registry import ENTRY_POINT_GROUP, ArchitectureDescriptor

    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    models = project["entry-points"][ENTRY_POINT_GROUP]
    if name is None:
        print("Models", *sorted(models))
        return
    if name not in models:
        raise ValueError(missing("model", name, list(models)))
    module, provider = models[name].split(":")
    descriptor = getattr(import_module(module), provider)
    spec: ArchitectureDescriptor = descriptor()
    print(name, location(descriptor), provider)
    print("Parameters", location(spec.parameters_model), spec.parameters_model.__name__)

    # An implementation can import Torch or sklearn. Read its syntax without importing it.
    if spec.backend_factory is None:
        return
    backend, factory = spec.backend_factory.split(":")
    path = Path("src", *backend.split(".")).with_suffix(".py")
    for node in ast.parse((ROOT / path).read_bytes()).body:
        if isinstance(node, ast.FunctionDef) and node.name == factory:
            print("Backend", f"{path.as_posix()}:{node.lineno}", factory)
            return
    raise ValueError(f"Cannot find {factory} in {path}.")


def direct_calls(endpoint: object) -> Iterator[str]:
    """Follow direct calls on captured services, including those in delegated routes."""
    if not inspect.isfunction(endpoint):
        return
    bindings = inspect.getclosurevars(endpoint).nonlocals
    tree = ast.parse(textwrap.dedent(inspect.getsource(endpoint)))
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        receiver = node.func.value
        if not isinstance(receiver, ast.Name) or receiver.id not in bindings:
            continue
        method = inspect.getattr_static(type(bindings[receiver.id]), node.func.attr, None)
        if inspect.isfunction(method):
            yield f"  {location(method)} {method.__qualname__}"


def http(method: str, path: str) -> None:
    from pydantic import SecretStr
    from starlette.routing import Route

    from regimex.service_bootstrap import create_app
    from regimex.service_settings import ServiceSettings

    # Assemble the real route table, including hidden previews and simulator aliases.
    # Do not read deployment settings, start the HTTP lifespan or dispatch any request.
    with TemporaryDirectory() as work:
        settings = ServiceSettings(
            database_dsn=SecretStr("dbname=unused"),
            object_root=Path(work) / "objects",
            work_root=Path(work) / "work",
        )
        app = create_app(settings=settings)
        for route in app.routes:
            if not isinstance(route, Route) or method not in (route.methods or ()):
                continue
            if path not in (route.path, route.path_format) and not route.path_regex.fullmatch(path):
                continue
            if not route.endpoint.__module__.startswith("regimex."):
                break
            print(method, route.path, location(route.endpoint), route.endpoint.__name__)
            for call in dict.fromkeys(direct_calls(route.endpoint)):
                print(call)
            return
    raise ValueError("No matching Regimex route. Check the HTTP method and path.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        usage="%(prog)s METHOD /path | regimex [COMMAND ...] | model [NAME]",
        epilog="HTTP lookup needs the service extra. Omit a command or model name to list choices.",
    )
    parser.add_argument("query", nargs="+")
    first, *args = parser.parse_args().query
    try:
        if first == "regimex":
            command(args)
        elif first == "model" and len(args) <= 1:
            model(args[0] if args else None)
        elif len(args) == 1 and args[0].startswith("/"):
            http(first.upper(), args[0].partition("?")[0].partition("#")[0])
        else:
            parser.error("Pass a method and path, CLI command or model name.")
    except ModuleNotFoundError as exc:
        if exc.name not in {"fastapi", "starlette", "psycopg", "procrastinate", "sqlalchemy"}:
            raise
        parser.error("Use uv run --locked --extra service python scripts/locate.py METHOD /path")
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
