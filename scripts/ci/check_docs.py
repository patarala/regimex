"""Check repository Markdown links and heading anchors without accessing the network."""

import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from urllib.parse import unquote, urlsplit

from markdown_it import MarkdownIt

MARKDOWN = MarkdownIt("commonmark").enable("table")


@dataclass
class Document:
    anchors: set[str] = field(default_factory=set)
    links: list[tuple[int, str]] = field(default_factory=list)


@cache
def parse(path: Path) -> Document:
    doc = Document()
    tokens = MARKDOWN.parse(path.read_text(encoding="utf-8"))
    for i, token in enumerate(tokens):
        children = token.children or []
        if token.type == "inline" and i and tokens[i - 1].type == "heading_open":
            title = "".join(
                t.content for t in children if t.type in {"text", "code_inline", "image"}
            )
            slug = re.sub(r"[^\w -]", "", title.lower()).replace(" ", "-")
            anchor, suffix = slug, 0
            while anchor in doc.anchors:
                suffix += 1
                anchor = f"{slug}-{suffix}"
            doc.anchors.add(anchor)
        for part in [token, *children]:
            if part.type in {"html_inline", "html_block"}:
                doc.anchors.update(re.findall(r'<a\s+(?:id|name)="([^"]+)"', part.content))
            elif part.type in {"link_open", "image"}:
                link = part.attrGet("src" if part.type == "image" else "href")
                if isinstance(link, str):
                    doc.links.append((1 + (token.map or [0])[0], link))
    return doc


def check(root: Path) -> int:
    listed = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=root
    )
    paths = {root / os.fsdecode(s) for s in listed.split(b"\0") if s}
    files = {path for path in paths if path.is_file() and path.resolve().is_relative_to(root)}
    directories = {
        parent for path in files for parent in path.parents if parent.is_relative_to(root)
    }
    errors = 0
    if root / "README.md" not in files:
        print("Missing project README.md", file=sys.stderr)
        errors += 1
    for path in sorted(p for p in files if p.suffix == ".md"):
        for line, link in parse(path).links:
            url = urlsplit(link)
            if url.scheme or url.netloc:
                continue
            target = path if not url.path else (path.parent / unquote(url.path)).resolve()
            if target in directories and url.fragment:
                target = target / "README.md"
            if (target in files or target in directories) and (
                target.suffix != ".md"
                or not url.fragment
                or unquote(url.fragment) in parse(target).anchors
            ):
                continue
            print(f"{path.relative_to(root)}:{line}: unresolved link {link!r}", file=sys.stderr)
            errors += 1
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(check(Path(__file__).resolve().parents[2]))
