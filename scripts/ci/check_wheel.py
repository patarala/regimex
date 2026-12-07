"""Check packaged browser assets in an installed wheel from outside the source checkout."""

from importlib.resources import files
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    package = files("regimex")
    if Path(str(package)).resolve().is_relative_to(ROOT / "src"):
        raise SystemExit("The wheel check imported the source checkout")
    templates = package.joinpath("templates")
    reports = ("direction-report", "analysis-report", "analysis-comparison", "model-comparison")
    for report in reports:
        for suffix in ("html", "css", "js"):
            asset = templates.joinpath(f"{report}.{suffix}")
            if not asset.read_text(encoding="utf-8").strip():
                raise SystemExit(f"The packaged report asset {asset.name} is empty")
    for folder in ("templates", "web"):
        source = ROOT / "src" / "regimex" / folder
        for path in source.rglob("*"):
            if path.suffix in {".js", ".css", ".html"}:
                asset = package.joinpath(folder, *path.relative_to(source).parts)
                if asset.read_bytes() != path.read_bytes():
                    raise SystemExit(f"The wheel contains different bytes for {asset.name}")


if __name__ == "__main__":
    main()
