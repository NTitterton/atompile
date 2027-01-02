"""Optional offline Chromium checks for the guide in the actual distribution layout."""

from __future__ import annotations

import io
import re
import tempfile
import zipfile
from pathlib import Path

from playwright.sync_api import sync_playwright

if __package__:
    from . import build_gallery as site
else:
    import build_gallery as site


def session(browser, root):
    problems = []
    ctx = browser.new_context(offline=True, has_touch=True, reduced_motion="reduce")
    page = ctx.new_page()
    page.set_default_timeout(15000)
    page.on("pageerror", lambda error: problems.append(str(error)))
    page.on("console", lambda line: problems.append(line.text) if line.type == "error" else None)

    def reject(route):
        problems.append(route.request.url)
        route.abort()

    page.route(re.compile(r"^https?://"), reject)
    guide = (root / "explore.html").as_uri()
    try:
        page.goto(guide)
        page.locator("#count:not(:empty)").wait_for()
        links = page.locator("#results li a")
        total = links.count()
        assert total == 88
        assert all(links.evaluate_all("els=>els.map(a=>a.href.startsWith('file:'))"))
        assert page.locator(".portrait small").all_inner_texts() == [
            "6,633 carbons",
            "6,839 carbons",
            "6,543 carbons",
        ]
        assert page.locator(".portrait canvas").evaluate_all("""
            els=>els.every(el=>{
              const p=el.getContext("2d").getImageData(0,0,el.width,el.height).data;
              let painted=0;
              for(let k=3;k<p.length;k+=4)painted+=p[k]!==0;
              return painted>20000 && painted<p.length/4;
            })
        """)
        choice = page.locator("#choose")
        search = page.locator("#search")
        clear = page.locator("#resetSearch")
        counts = page.locator("#count")
        for width in (1360, 1050, 801, 800, 580, 390, 320):
            page.set_viewport_size(dict(width=width, height=860))
            assert page.evaluate("document.documentElement.scrollWidth===innerWidth"), width
            assert choice.is_visible() == (width <= 800)
            assert page.locator("#topics").is_visible() == (width > 800)
            assert clear.is_disabled()
            if width > 800:
                page.locator("#topics button[data-id=drives]").click()
            else:
                choice.select_option("drives")
            assert choice.input_value() == "drives"
            assert counts.inner_text() == "14 pages"
            assert (
                page.locator("#topics button[aria-pressed=true]").get_attribute("data-id")
                == "drives"
            )
            assert page.locator("#results li:visible").count() == 14
            search.fill("bevel")
            assert counts.inner_text() == "5 pages"
            assert page.locator("#results li:visible").count() == 5
            assert page.url.endswith("#topic=drives&q=bevel")
            page.reload()
            page.locator("#count:not(:empty)").wait_for()
            assert search.input_value() == "bevel" and choice.input_value() == "drives"
            assert counts.inner_text() == "5 pages"
            search.fill("MOTOR  bével")
            assert counts.inner_text() == "1 page"
            search.press("Enter")
            assert page.locator("a:focus").get_attribute("href").endswith("bevel/motor.html")
            search.fill("no such machine 987654")
            assert counts.inner_text() == "0 pages"
            assert page.locator(".no-results").is_visible()
            assert not page.locator("#results li:visible").count()
            clear.click()
            assert (
                counts.inner_text() == f"{total} pages"
                and not page.locator(".no-results").is_visible()
            )
            assert page.locator("#search:focus").count() == 1
            assert choice.input_value() == "all"
            assert page.url.rstrip("#") == guide
        page.goto(guide + "#topic=not-a-topic&q=bevel")
        page.wait_for_function("()=>document.getElementById('search').value==='bevel'")
        assert choice.input_value() == "all"
        clear.click()
        search.fill("bevel")
        search.press("Enter")
        page.keyboard.press("Enter")
        page.wait_for_url("**/bevel/drive.html")
        page.go_back()
        page.locator("#count:not(:empty)").wait_for()
        assert search.input_value() == "bevel"
        assert page.locator("#results li:visible").count() == 5
        page.set_viewport_size(dict(width=1260, height=870))
        for name in ("free-92", "fork.000", "spring-ring"):
            page.goto(guide)
            page.locator(f'.portrait[data-part="{name}"]').click()
            page.locator("#drawing").wait_for(state="visible")
            assert page.locator("#drawing").input_value() == name
        assert not problems, problems[:4]
        print(
            "Checked lab guide navigation, search, history, narrow screens and all three portraits",
            flush=True,
        )
    finally:
        ctx.close()


def run(root):
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=True,
            args=[
                "--disable-dev-shm-usage",
                "--disable-background-networking",
                "--disable-gpu",
                "--no-first-run",
                "--disable-extensions",
                "--disable-sync",
                "--enable-unsafe-swiftshader",
                "--use-angle=swiftshader",
            ],
        )
        try:
            session(browser, root)
        finally:
            browser.close()


def main():
    if not __debug__:
        raise RuntimeError("Run without -O for checks")
    with tempfile.TemporaryDirectory() as scratch:
        with zipfile.ZipFile(io.BytesIO(site.build())) as archive:
            archive.extractall(scratch)
        run(Path(scratch).resolve())


if __name__ == "__main__":
    main()
