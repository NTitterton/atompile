"""Check a simulated example, custom files and gear exports in both gallery renderers."""

from __future__ import annotations

import csv
import io
import json
import re
import tempfile
import zipfile
from copy import deepcopy
from pathlib import Path

import numpy as np
from playwright.sync_api import sync_playwright

from atompile import play_brakes as game
from atompile import tooth_recipe as recipe
from scripts import build_gallery
from scripts import check_gallery_two_cuts as viewer
from scripts import check_gallery_two_cuts_scores as scores
from scripts.workshop import gallery_brake_example as case
from scripts.workshop import gallery_two_cuts as table


def verify_csv(page, report, mode):
    name, raw = viewer.download(page, "csv")
    assert name == "cuts-" + report["proposal"]["drawing"] + "-" + mode + ".csv"
    rows = iter(csv.DictReader(io.StringIO(raw.decode())))
    steps = game.STEPS[:1] if mode == "screen" else game.STEPS[1:]
    for code in game.d.ACTIONS:
        choice = report["choices"][code]
        wheel = choice["wheel"]
        starts = [scores.unpack(report["records"][wheel][key]) for key in steps]
        paid = 0
        for i in range(128):
            valid = all(table[i][0] == 31 for table in starts)
            cost = sum(table[i][1] for table in starts) if valid else 0
            paid += cost
            for j, step in enumerate(steps):
                flags, amount, supply, work, uniform = starts[j][i]
                row = next(rows)
                assert row["pair"] == code and row["drawing"] == report["proposal"]["drawing"]
                assert row["wheel"] == wheel and row["step_fs"] + "fs" == step
                assert int(row["start"]) == i and int(row["opening"]) == i // 8
                assert row["motor"] == ("speed" if i % 8 < 4 else "torque")
                assert (
                    row["motion"]
                    == ("moving_forward", "moving_reverse", "cold_forward", "cold_reverse")[i % 4]
                )
                assert int(row["all_five"]) == (flags == 31)
                assert (
                    sum(
                        int(row[f"load_{load:g}_pN_nm"]) << n
                        for n, load in enumerate(game.d.loads.LOADS)
                    )
                    == flags
                )
                sums = [row[k + "_u_eV"] for k in ["input", "work", "uniform"]]
                assert sums == ([str(supply), str(work), str(uniform)] if flags == 31 else [""] * 3)
                assert int(row["credit_millionths"]) == amount
                assert int(row["all_steps"]) == valid
                assert int(row["combined_credit_numerator"]) == cost
                assert int(row["combined_credit_denominator"]) == len(steps) * 10**6
        assert paid == choice[mode]["credit"]
    assert next(rows, None) is None
    return len(steps) * 128 * 16


def load(page, raw, hint):
    page.evaluate("document.getElementById('fileStatus').textContent='loading'")
    page.set_input_files(
        "#local", dict(name="comparison.json", mimeType="application/json", buffer=raw)
    )
    page.wait_for_function(
        "(t)=>document.getElementById('fileStatus').textContent.includes(t)", arg=hint
    )


def local_records(page, report):
    # Change the proposal and remove the finer records, keeping the real measurements.
    record = {w: {game.STEPS[0]: r[game.STEPS[0]]} for w, r in report["records"].items()}
    question = game.ballot(report["proposal"]["drawing"], "32")
    short = game.report(question, record, report["source"], False)
    load(page, game.d.encode(short), "Local file open")
    assert page.is_disabled("#fine") and not page.is_visible("#reply")
    assert "rank 2 of 16" in page.text_content("#decision") and "78 / 128" in page.text_content(
        "#decision"
    )
    assert page.locator("#value option[value=prob]").is_disabled()
    assert page.get_attribute("#opening-0", "aria-pressed") == "true"
    assert viewer.download(page, "evidence")[1] == game.d.encode(short)
    assert verify_csv(page, short, "screen") == 2048

    error = "Open the unmodified"
    malformed = deepcopy(report)
    malformed["choices"]["13"]["screen"]["robust"] += 1
    load(page, game.d.encode(malformed), error)
    bad = deepcopy(report)
    bad["summary"]["fine"]["rank"] = 1
    load(page, game.d.encode(bad), error)
    bad = deepcopy(report)
    bad["proposal"]["drawing"] = "X0Y<script>x</script>"
    load(page, game.d.encode(bad), error)
    bad = deepcopy(report)
    bad["records"][report["proposal"]["completed"]]["5fs"][1] = "AQAA"
    bad["digest"] = game.d.stamp(bad["records"])
    load(page, game.d.encode(bad), error)
    load(page, b'{"fine":true,' + game.d.encode(report)[1:], error)
    load(page, b" " * 300001, "between 1 and 300,000 bytes")
    assert "rank 2 of 16" in page.text_content("#decision") and page.is_disabled("#fine")
    assert viewer.download(page, "evidence")[1] == game.d.encode(short)
    load(page, game.d.encode(report), "Local file open")
    assert page.is_enabled("#fine") and page.is_visible("#reply")
    assert "Submitted 11" in page.text_content("#reply")
    assert page.locator("#value option[value=prob]").is_disabled()
    page.click("#restore")
    assert "Restored" in page.text_content("#fileStatus")
    assert page.locator("#value option[value=prob]").is_enabled()
    assert "GPT-OSS" in page.text_content("#original")


def inspect(page, root, software):
    blob = (root / "blanks.js").read_bytes()
    data = json.loads(blob.removeprefix(b"window.nanoBlanks = ").removesuffix(b";\n"))
    lab = recipe.Library(
        table.unpack(data["driver"]),
        table.unpack(data["stock"]),
        np.asarray(data["ring"]),
        np.asarray(data["core"]),
        recipe.load()["references"],
    )
    assert (root / "brake-example-data.js").read_bytes() == case.payload()
    report = game.replay(json.loads(game.EXAMPLE.read_bytes()))
    row = dict(id="brake-example", drawing=report["proposal"]["drawing"])
    assert page.text_content("#strip") == row["drawing"]
    assert "rank 3 of 16" in page.text_content("#decision") and "69 / 128" in page.text_content(
        "#decision"
    )
    assert page.locator("#matrix button").count() == 16
    assert page.locator("#opportunities button").count() == 16
    assert page.locator(".trial").count() == 8
    assert page.locator(".level").count() == 16
    assert page.get_attribute("#opening-11", "aria-pressed") == "true"
    assert "0.228717" in page.text_content("#gain")
    viewer.layout(page)
    mark = viewer.check_files(page, data, lab, row, "11", 11)
    viewer.check_image(page)
    assert json.loads(viewer.download(page, "evidence")[1]) == report
    counts = [verify_csv(page, report, "fine")]
    page.select_option("#value", "prob")
    assert "36.01%" in page.text_content("#pair-11")
    page.select_option("#value", "opening")
    assert "0.2793" in page.text_content("#pair-11")
    page.click("#better")
    assert "Pair 20" in page.text_content("#decision") and "66 / 128" in page.text_content(
        "#decision"
    )
    page.click("#original")
    page.click("#room")
    assert page.get_attribute("#opening-9", "aria-pressed") == "true"
    assert "0.341644" in page.text_content("#gain")
    page.click("#winner")
    assert "rank 1 of 16" in page.text_content("#decision") and "75 / 128" in page.text_content(
        "#decision"
    )
    assert "No other pair" in page.text_content("#gain")
    winner = viewer.check_files(page, data, lab, row, "00", 9)
    assert mark != winner
    page.click("#reply")
    page.click("#original")
    page.click("#screen")
    assert "rank 10 of 16" in page.text_content("#decision")
    assert "0.344471" in page.text_content("#gain")
    assert page.locator(".level").count() == 8
    counts.append(verify_csv(page, report, "screen"))
    page.select_option("#value", "robust")
    for k in game.d.ACTIONS:
        assert page.text_content("#pair-" + k + " span") == str(
            report["choices"][k]["screen"]["robust"]
        )
    page.click("#pair-00")
    page.keyboard.press("ArrowDown")
    assert page.get_attribute("#pair-10", "aria-pressed") == "true"
    page.click("#opening-0")
    page.keyboard.press("ArrowLeft")
    assert page.get_attribute("#opening-15", "aria-pressed") == "true"
    page.click("#focusX")
    assert "Tip X" in page.text_content("#caption")
    page.click("#mesh")
    assert "Nominal" in page.text_content("#caption")
    page.click("#face")
    page.click("#reset")
    page.locator(".trial").nth(7).click()
    assert "Torque from rest reverse" in page.text_content("#energy")
    local_records(page, report)
    for w in [1440, 1160, 1001, 961, 896, 792, 561, 431, 390, 360, 320]:
        page.set_viewport_size({"width": w, "height": 870})
        viewer.shared.refresh(page)
        viewer.layout(page)
        assert page.evaluate("""()=>[...document.querySelectorAll('.reading span,#opportunities small,#matrix span')]
          .every(n=>!n.clientWidth||n.scrollWidth<=n.clientWidth+1)"""), w
    if software:
        page.tap("#opening-4")
        page.tap("#pair-32")
        assert "Opening 4" in page.text_content("#at") and "pair 32" in page.text_content("#at")
    print("canvas" if software else "webgl", sum(counts), "measurements", flush=True)
    return mark, winner, counts


def exercise(browser, root, software=False, linked=True):
    page = browser.new_page(
        offline=True,
        viewport={"width": 1300, "height": 1050},
        has_touch=software,
        reduced_motion="reduce",
    )
    problems = []
    page.on("pageerror", lambda x: problems.append(str(x)))
    page.on("console", lambda x: problems.append(x.text[:180]) if x.type == "error" else None)

    def offline(route):
        problems.append(route.request.url[:120])
        route.abort()

    page.route(re.compile(r"^https?://"), offline)
    if software:
        page.add_init_script("""{
          const get=HTMLCanvasElement.prototype.getContext;
          HTMLCanvasElement.prototype.getContext=function(type,...args) {
            return type==="webgl2"?null:get.call(this,type,...args);
          }
        }""")
    try:
        page.set_default_timeout(25000)
        if linked:
            page.goto((root / "cut-results.html").as_uri())
            assert page.evaluate("typeof window.brakeExample==='undefined'")
            page.click('a[href="brake-example.html"]')
        else:
            page.goto((root / "brake-example.html").as_uri())
        page.wait_for_selector("#toothScale[style]")
        assert (
            page.evaluate("!!document.querySelector('#wheel canvas').getContext('webgl2')")
            != software
        )
        marks = inspect(page, root, software)
        assert not problems, problems[:6]
        return marks
    finally:
        page.close()


def main():
    if not __debug__:
        raise RuntimeError("Run without -O for checks")
    with tempfile.TemporaryDirectory() as d, sync_playwright() as pw:
        root = Path(d)
        with zipfile.ZipFile(io.BytesIO(build_gallery.build())) as z:
            z.extractall(root)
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
            full = exercise(browser, root, False)
            assert full == exercise(browser, root, True)
        finally:
            browser.close()


if __name__ == "__main__":
    main()
