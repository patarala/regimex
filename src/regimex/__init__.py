"""Tools for reproducible analysis of virtual market experiments."""

from pathlib import Path


def _package_version() -> str:
    # An editable install can keep the previous branch's distribution metadata.
    # Record the version of the code that actually runs the worker or CLI.
    source = Path(__file__).parent.parent
    if source.name == "src" and (project := source.parent / "pyproject.toml").is_file():
        import tomllib

        with project.open("rb") as stream:
            metadata = tomllib.load(stream).get("project", {})
        if metadata.get("name") == "regimex" and isinstance(value := metadata.get("version"), str):
            return value

    from importlib.metadata import version

    return version("regimex")


__version__ = _package_version()
