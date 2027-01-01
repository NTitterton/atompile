"""Open the file picker offline and pass its downloads to the v1 command line.

Run from the checkout with PYTHONPATH=.:src and Playwright's Chromium.
"""

from __future__ import annotations

import argparse
import io
import json
import shlex
from contextlib import redirect_stdout
from pathlib import Path

from playwright.sync_api import sync_playwright

from atompile import cli, selection
from atompile.fetch import digest
from scripts import input_guide as guide

WIDTHS = (320, 357, 390, 480, 540, 665, 666, 768, 840, 954, 955, 1000, 1110, 1111, 1360, 1600)
OVERFLOW = """() => {
 const sel="body,header,.brand,.line,.tool,.side,.code,dd,p,section,th,td,button,h1,h2,h3,summary,.grid,span";
 return [document.documentElement.scrollWidth-innerWidth,...[...document.querySelectorAll(sel)]
   .filter(el=>el.clientWidth&&el.scrollWidth-el.clientWidth>1)
   .map(el=>[el.tagName,el.className,el.textContent.slice(0,48),el.scrollWidth-el.clientWidth])];
}"""


def sweep(page):
    for width in WIDTHS:
        page.set_viewport_size(dict(width=width, height=961))
        page.evaluate(
            "()=>new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(()=>done(true))))"
        )
        errors = page.evaluate(OVERFLOW)
        assert errors == [0], (width, errors)


def download(page, button, name):
    with page.expect_download(timeout=12000) as box:
        page.click("#" + button)
    received = box.value
    assert received.suggested_filename == name
    path = received.path()
    assert path and path.stat().st_size < 8_000_000
    return path


def replay(page, book, inputs, keys, credit=False):
    entries = [v for v in inputs["objects"] if v[0] in keys]
    assert len(entries) == len(keys) and all(len(v) == 13 for v in entries)
    page.wait_for_function("!document.querySelector('#save').disabled")
    target = download(page, "save", "inputs.json")
    expected = selection.manifest(book, [v[1] for v in entries])
    actual = json.loads(target.read_bytes())
    assert actual == expected, (len(keys), actual["selection_sha256"], expected["selection_sha256"])
    assert page.locator("#fingerprint").text_content() == actual["selection_sha256"]
    assert selection.read(book, target).shards == [book.by_key[v[0]] for v in entries]
    cmds = [
        page.locator("#list").text_content(),
        *page.locator("#fetch").text_content().split("\n\n"),
    ]
    assert len(cmds) == 3
    for cmd, verb in zip(cmds, ["list", "fetch", "status"], strict=True):
        argv = shlex.split(cmd)
        assert argv[:4] == ["atompile", verb, "--selection", "inputs.json"]
        obj = cli.parser().parse_args(argv[1:])
        obj.selection = target
        if verb == "list":
            with redirect_stdout(io.StringIO()) as out:
                cli.run(obj)
            assert out.getvalue().endswith(
                f"{len(keys)} remote objects. {actual['bytes']:,} source bytes.\n"
            )
        elif verb == "fetch":
            assert actual["bytes"] <= obj.max_gb <= actual["bytes"] + 1_000_000
            assert obj.reserve_gb == 40_000_000_000 and obj.jobs == 1
        else:
            assert obj.verify is True
    assert page.locator("#bytes").text_content() == f"{actual['bytes']:,} bytes"
    assert page.locator("#kept").text_content() == f"{sum(v[9] for v in entries):,}"
    if credit:
        file = download(page, "ledger", "input-credits.jsonl")
        sources = {s["id"]: s for s in inputs["sources"]}
        for line, v in zip(file.read_bytes().splitlines(), entries, strict=True):
            source = sources[v[0].split("/")[0]]
            assert json.loads(line) == dict(
                key=v[0],
                lock_id=v[1],
                bytes=v[2],
                url=v[3],
                checksum=v[4],
                sha256=v[5],
                frames=v[9],
                source=source["id"],
                license=source["license"],
                credit=source["credit"],
                origin=source["origin"],
                revision=source["version"],
                selection_sha256=actual["selection_sha256"],
            )
    print("Verified", len(keys), actual["mode"], actual["bytes"], "bytes", flush=True)


def exercise(page, book, doc):
    presets = doc["presets"]
    all_files = {v[0] for v in doc["objects"] if len(v) == 13}
    replay(page, book, doc, all_files, True)
    page.fill("#available", "2000")
    assert "Short by 308.44 GB" in page.locator("#space").text_content()
    page.fill("#available", "4000")
    assert "beyond" in page.locator("#space").text_content()
    page.fill("#available", "-1")
    assert "nonnegative" in page.locator("#space").text_content()
    page.fill("#available", "")
    page.click("#instructions summary")
    sweep(page)
    for name in ("machine", "partial", "carbon", "demo"):
        page.click(f'[data-pick="{name}"]')
        replay(page, book, doc, set(presets[name]), True)
    page.click('[data-pick="none"]')
    assert page.locator("#save").is_disabled() and page.locator("#ledger").is_disabled()
    assert page.locator("#commands").is_hidden()
    page.select_option("#family", "carbon")
    page.click("#add")
    replay(page, book, doc, set(presets["carbon"]))
    page.click("#next")
    assert "11–14" in page.locator("#page").text_content()
    page.click("#remove")
    assert page.locator("#save").is_disabled()
    page.fill("#search", "xxxx-no-such-thing")
    assert page.locator("#reset").is_visible()
    page.click("#reset")
    page.fill("#search", "mp-phonons")
    page.locator("#body button[data-key='mp-phonons']").click()
    assert "20 of 90" in page.locator("#source-info").text_content()
    page.click("#source-info summary")
    page.select_option("#sort", "name")
    names = sorted(k for k in all_files if k.startswith("mp-phonons/"))
    page.locator("#body input").first.check()
    replay(page, book, doc, {names[0]}, True)
    page.locator("#body button").first.click()
    first = next(v for v in doc["objects"] if v[0] == names[0])
    assert first[5] in page.locator("#file-info").text_content()
    page.emulate_media(color_scheme="dark")
    sweep(page)
    page.fill("#search", first[5])
    assert page.locator("#body input").count() == 1
    page.click("#back")
    assert page.locator("#search").input_value() == "mp-phonons"
    assert page.locator("#body input").first.evaluate("e=>e.indeterminate")
    page.fill("#search", "")
    page.check("#picked")
    assert page.locator("#body button").count() == 1
    page.click("#add")
    replay(page, book, doc, set(names))
    page.click('[data-pick="all"]')
    page.fill("#search", "mp-phonons")
    page.click("#remove")
    replay(page, book, doc, all_files - set(names))
    page.evaluate("""()=>{for(const name of ["carbon","partial","all","demo","machine"]){
     document.querySelector('[data-pick="'+name+'"]').click()
    }}""")
    replay(page, book, doc, set(presets["machine"]))
    page.fill("#search", "moore")
    page.locator("#body button").first.click()
    assert "Moore" in page.locator("#source-info").text_content()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--page", type=Path, default=guide.PAGE)
    parser.add_argument("--sha256")
    args = parser.parse_args()
    pin = args.sha256 or json.loads(guide.REPORT.read_bytes())["sha256"]
    if args.page.is_symlink() or digest(args.page) != pin:
        parser.error("Use the validated guide")
    doc = guide.payload(args.page.read_bytes())
    records = guide.lock()
    guide.verify(doc, *records)
    errors, urls = [], []
    with sync_playwright() as web:
        browser = web.chromium.launch(
            headless=True,
            args=[
                "--disable-gpu",
                "--disable-background-networking",
                "--no-first-run",
                "--disable-dev-shm-usage",
                "--renderer-process-limit=1",
            ],
        )
        ctx = browser.new_context(
            viewport={"width": 1360, "height": 900},
            offline=True,
            accept_downloads=True,
            color_scheme="light",
        )
        page = ctx.new_page()
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on("request", lambda req: urls.append(req.url))
        url = args.page.resolve().as_uri()
        page.set_default_timeout(8600)
        page.goto(url)
        exercise(page, records[0], doc)
        assert urls == [url] and not errors, (urls, errors)
        ctx.close()
        browser.close()
    print(
        "Local file only, no network requests. Checked",
        len(WIDTHS),
        "widths in light and dark modes.",
    )


if __name__ == "__main__":
    main()
