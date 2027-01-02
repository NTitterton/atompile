"""Check all shaft starts, controller choices and interval downloads offline."""

from __future__ import annotations

import csv
import io
import json
import re
import tempfile
import zipfile
from pathlib import Path

from playwright.sync_api import sync_playwright

if __package__:
    from . import build_gallery
else:
    import build_gallery

PREFIX = b"window.nanoShaftMap = "
ARM = (80.25, 80.5, 80.75, 80.5)


def csv_rows(board):
    for case in board["cases"]:
        for a, condition in enumerate(case["conditions"]):
            for i, seq in enumerate(condition):
                for j, (passed, credit, windows) in enumerate(seq):
                    for k, w in enumerate(windows, 1):
                        yield [
                            board["wheels"][i],
                            case["opening"],
                            case["sign"],
                            ARM[a],
                            "step" if a == 3 else "every2",
                            float(board["steps"][j][:-2]),
                            k,
                            *w[:4],
                            "|".join(w[4]),
                            int(passed),
                            credit,
                        ]


def layout(page):
    return page.evaluate("""() => {
       const e=document.querySelector("#shaftMap");
       return Array.from(e.querySelectorAll("button,td,th,select,table,.shaftNumber,h2,h3,p"))
       .filter(n=>n.getBoundingClientRect().right>innerWidth+1||n.scrollWidth>n.clientWidth+2)
       .slice(0,4).map(el=>[el.tagName,el.id,el.textContent.slice(0,35),el.scrollWidth,el.clientWidth]);
    }""")


def verify(page, root, screen=None):
    blob = (root / "shaft-samples.js").read_bytes()
    assert blob.startswith(PREFIX) and blob.endswith(b";\n")
    board = json.loads(blob[len(PREFIX) : -2])
    page.goto((root / "splits.html").as_uri())
    page.wait_for_selector("#shaftMap #mountChart tbody")
    assert page.locator("#shaftMap").is_visible()
    assert page.locator(".shaftCells button").count() == 32
    assert (
        page.locator(".shaftCells button[aria-pressed=true]")
        .get_attribute("aria-label")
        .startswith("Reverse 0 ")
    )
    assert "89.976" in page.locator("#mountChart").inner_text()
    assert "90.995" in page.locator("#mountChart").inner_text()
    n = len(board["steps"])
    groups = [list(range(n))] + ([[0, 1], [1, 2]] if n == 3 else []) + [[i] for i in range(n)]
    for index, steps in enumerate(groups):
        page.select_option("#mountRule", str(index))
        truth = []
        for item in board["cases"]:
            p, c = [
                all(q[i][s][0] for q in item["conditions"][:3] for s in steps) for i in range(2)
            ]
            truth.append(("both" if p else "gain") if c else ("loss" if p else "none"))
        assert (
            page.locator(".shaftCells button").evaluate_all("es=>es.map(e=>e.dataset.hit)") == truth
        )
        counts = [truth.count("both") + truth.count(k) for k in ("gain", "loss")]
        assert [
            int(i) for i in re.findall(r"(\d+) of 32", page.inner_text("#mountTally"))
        ] == counts
    page.select_option("#mountRule", "0")
    for width in [1350, 1024, 840, 412, 360, 320]:
        page.set_viewport_size(dict(width=width, height=980))
        page.select_option("#mountMetric", "2")
        assert not (bad := layout(page)), (width, bad)
        page.select_option("#mountMetric", "0")
        assert not (bad := layout(page)), (width, bad)
        if screen and width in (1350, 360):
            page.locator("#shaftMap").screenshot(
                path=screen / f"map-{width}.png", animations="disabled"
            )
    page.set_viewport_size(dict(width=1200, height=932))
    page.click("#mountNext")
    assert page.locator("#mountCase").inner_text() != "Opening 0 · reverse"
    page.locator(".shaftCells button").first.press("ArrowRight")
    assert page.locator("#mountCase").inner_text() == "Opening 1 · forward"
    page.locator("#mountArms button").last.click()
    assert page.locator("#mountChart tbody tr").count() == 4
    page.select_option("#mountMetric", "1")
    assert "8 nN" in page.inner_text("#mountScale")
    hits = page.evaluate("""() => {
        const q=s=>document.querySelector(s), qa=s=>Array.from(document.querySelectorAll(s));
        const e=q("#mountMetric");
        let samples=0, windows=0;
        const labels=["Parent","Split"];
        for(const [i,button] of qa(".shaftCells button").entries()) {
          button.click();
          const entry=window.nanoShaftMap.cases[i];
          for(const [a,arm] of qa("#mountArms button").entries()) {
            arm.click();
            for(let k=0;k<4;k++){
              e.value=String(k);e.dispatchEvent(new Event("change"));
              const compare=entry.conditions[a].flat();
              const lines=qa("#mountChart tbody tr");
              if(lines.length!==compare.length)throw Error("Changed line count");
              for(const [j,line] of lines.entries()){
                const [pass,credit,measurements]=compare[j];
                const [name,...td]=Array.from(line.cells);
                if(line.dataset.wheel!==labels[Number(j>=lines.length/2)] || td[3].dataset.pass!==String(pass))throw Error("Wrong verdict");
                if(k===0)samples++;
                for(let w=0;w<3;w++){
                    if(!measurements[w]){
                      if(td[w].innerText!=="—")throw Error("Missing readings");
                      continue;
                    }
                    const expected=(measurements[w][k]*(k===0?100:1)).toFixed([3,2,4,3][k]);
                    if(td[w].firstChild.textContent!==expected)throw Error("Wrong interval "+i+" "+j+" "+w);
                    if(k===0)windows++;
                }
              }
            }
          }
        }
        return [samples,windows];
    }""")
    assert hits == [board["launches"], board["intervals"]]
    with page.expect_download() as download:
        page.click("#mountSave")
    file = download.value
    assert file.suggested_filename == "split-wheel-intervals.csv"
    with file.path().open(newline="") as stream:
        rows = csv.reader(stream)
        columns = next(rows)
        assert len(columns) == 14 and columns[:3] == ["drawing", "opening", "direction"]
        for actual, reference in zip(rows, csv_rows(board), strict=True):
            for a, b in zip(actual, reference, strict=True):
                if isinstance(b, str):
                    assert a == b
                else:
                    assert float(a) == b
    return hits


def inspect(root, screen=None):
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=True,
            args=[
                "--disable-dev-shm-usage",
                "--disable-background-networking",
                "--no-first-run",
                "--disable-breakpad",
                "--disable-gpu",
                "--disable-extensions",
                "--disable-sync",
                "--enable-unsafe-swiftshader",
                "--use-angle=swiftshader",
                "--renderer-process-limit=1",
            ],
        )
        try:
            for software in (True, False):
                page = browser.new_page(
                    offline=True, has_touch=software, reduced_motion="reduce", accept_downloads=True
                )
                page.set_default_timeout(18000)
                errors = []
                page.on("pageerror", lambda e, errors=errors: errors.append(str(e)))
                page.on(
                    "console",
                    lambda e, errors=errors: errors.append(e.text) if e.type == "error" else None,
                )
                page.route(re.compile("^https?://"), lambda route: route.abort())
                if software:
                    page.add_init_script("""{
                    const get=HTMLCanvasElement.prototype.getContext;
                    HTMLCanvasElement.prototype.getContext=function(k,...a){return k==="webgl2"?null:get.call(this,k,...a);};
                    }""")
                try:
                    counts = verify(page, root, screen if software else None)
                    assert not errors, errors
                    print(
                        "Canvas" if software else "WebGL",
                        *counts,
                        "measurements verified",
                        flush=True,
                    )
                finally:
                    if errors:
                        print(errors[:2], flush=True)
                    page.close()
        finally:
            browser.close()


def main():
    if not __debug__:
        raise RuntimeError("Run without -O for checks")
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        with zipfile.ZipFile(io.BytesIO(build_gallery.build())) as z:
            z.extractall(root)
        inspect(root)


if __name__ == "__main__":
    main()
