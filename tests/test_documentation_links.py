"""Follow local Markdown links and heading fragments in the published project guides."""

import re
from pathlib import Path
from urllib.parse import unquote, urlsplit

from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parents[1]


def headings_and_links(source: str) -> tuple[set[str], list[tuple[int, str]]]:
    tokens = MarkdownIt("commonmark").enable("table").parse(source)
    anchors: set[str] = set()
    links: list[tuple[int, str]] = []
    for index, token in enumerate(tokens):
        if token.type != "inline":
            continue
        inline = token.children or []
        if index and tokens[index - 1].type == "heading_open":
            title = "".join(t.content for t in inline if t.type in {"text", "code_inline"})
            base = re.sub(r"[^\w -]", "", title.lower()).replace(" ", "-")
            anchor = base
            number = 0
            while anchor in anchors:
                number += 1
                anchor = f"{base}-{number}"
            anchors.add(anchor)
        line = token.map[0] + 1 if token.map else 1
        for item in inline:
            if item.type in {"link_open", "image"}:
                url = item.attrGet("src" if item.type == "image" else "href")
                if isinstance(url, str):
                    links.append((line, url))
    return anchors, links


def test_heading_and_link_syntax_used_in_the_guides() -> None:
    source = (
        "# **Routed TCN** + Segment MoE\n"
        "# Profile `3.2/2.1`\n"
        "# Profile 32/21\n"
        "\n[comparison][guide] and `[example](missing.md)`\n"
        "\n[guide]: report.md#profile-3221\n"
        "\n```md\n# example\n[example](missing.md)\n```\n"
    )
    anchors, links = headings_and_links(source)
    assert anchors == {"routed-tcn--segment-moe", "profile-3221", "profile-3221-1"}
    assert [url for _, url in links] == ["report.md#profile-3221"]


def test_local_documentation_links_resolve() -> None:
    sources = [ROOT / "README.md", *(ROOT / "docs").rglob("*.md"), *ROOT.glob("AGENTS.md")]
    documents = {
        path: headings_and_links(path.read_text(encoding="utf-8")) for path in sorted(sources)
    }
    broken = []
    for path, (_, links) in documents.items():
        for line, url in links:
            parts = urlsplit(url)
            if parts.scheme or parts.netloc:
                continue
            target = path
            if parts.path:
                relative = unquote(parts.path)
                base = ROOT if relative.startswith("/") else path.parent
                target = (base / relative.lstrip("/")).resolve()
            fragment = unquote(parts.fragment)
            if not target.is_relative_to(ROOT) or not target.exists():
                broken.append(f"{path.relative_to(ROOT)}:{line}: missing file {url}")
            elif fragment and target in documents and fragment not in documents[target][0]:
                broken.append(f"{path.relative_to(ROOT)}:{line}: missing heading {url}")
    assert not broken, "\n" + "\n".join(broken)
