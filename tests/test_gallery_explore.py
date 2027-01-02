"""Lab guide entries stay attached to all reviewed gallery pages in either layout."""

from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

from scripts import build_gallery as site


def targets(body):
    return Counter(link for anchor, link in site.links(body) if anchor and link.endswith(".html"))


def test_lab_guide():
    guide = "site/explore.html"
    body = site.source(guide).decode()
    assert body.count("<li ") == 88
    assert body.count("<section data-topic=") == 8
    assert body.count("<canvas ") == 3
    pages = set(site.PAGES) - {guide}
    assert len(pages) == 88 and guide in site.PAGES
    assert targets(body) == Counter(
        [
            "index.html",
            *(site.destination(p) if p.startswith("site/") else "../" + p for p in pages),
        ]
    )
    assert b'href="explore.html"' in site.source(site.LANDING)
    data, linked = site.page(guide, "7" * 40)
    assert linked == pages | {
        "site/machines.js",
        "site/style.css",
        "site/explore.js",
        "site/explore.css",
    }
    assert targets(data.decode()) == Counter(["index.html", *(site.destination(p) for p in pages)])
    assert b"blob/" + b"7" * 40 + b"/NOTICE.md" in data
    for anchor, link in site.links(data.decode()):
        url = urlsplit(link)
        if url.scheme or url.netloc:
            assert anchor and url.scheme == "https" and url.netloc == "github.com"
        else:
            assert ".." not in Path(url.path).parts


def test_local_examples():
    examples = {p for p in site.PAGES if p.startswith("examples/")}
    assert len(examples) == 70 and all((site.ROOT / f).is_file() for f in examples)
    assert {
        "examples/armchair-8/bearing.html",
        "examples/large/reducer.html",
        "examples/retrofit/h16-s16/comparison.html",
        "examples/assembly/flex.html",
    } <= examples
    assert "examples/assembly/flex.png" in site.ASSETS
