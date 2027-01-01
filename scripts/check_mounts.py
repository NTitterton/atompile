"""Check the shared mounting grid, XYZ files and all four drawings in an offline build."""

from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
import math
import re
import struct
import tempfile
import zipfile
from pathlib import Path

from playwright.sync_api import sync_playwright

if __package__:
    from . import build_gallery
else:
    import build_gallery


def document(root):
    raw = (root / "fixtures.js").read_bytes()
    out = build_gallery.ROOT / "reports/gallery-mounts.json"
    assert hashlib.sha256(raw).hexdigest() == json.loads(out.read_bytes())["sha256"]
    return json.loads(raw[len(b"window.nanoFixtures = ") : -2])


def download(page, selector):
    with page.expect_download() as waiting:
        page.click(selector)
    return waiting.value.path().read_bytes()


def grid(page, doc):
    raw = download(page, "#save-grid")
    records = list(csv.DictReader(io.StringIO(raw.decode("ascii"), newline="")))
    assert len(records) == 2496
    for i, r in enumerate(records):
        wheel = doc["drawings"][i // 624]
        mount = (i % 624) // 16
        where = wheel["groups"][mount][(i // 2) % 8]
        trial = where["starts"][i % 2]
        assert r["drawing"] == wheel["key"] and int(r["mass_mDa"]) == wheel["mass"]
        assert [float(r[k]) for k in ("span_A", "axial_A")] == doc["rigs"][mount]
        assert int(r["position"]) == where["position"]
        assert r["direction"] == ("forward", "reverse")[i % 2]
        assert r["passed"] == str(trial["passed"]).lower() and r["status"] == trial["status"]
        assert r["selected"] == str(wheel["selected"] == mount).lower()
        assert r["faults"].split() == trial["faults"]
        for field, key in zip(
            (
                "credited_eV",
                "brake_eV",
                "duration_ps",
                "output_turns",
                "speed_ratio",
                "second_half_ratio",
                "peak_nN",
                "min_clearance_ratio",
                "peak_phase_teeth",
            ),
            ("credit", "work", "ps", "turns", "speed", "late", "peak", "clearance", "phase"),
            strict=True,
        ):
            value = float(r[field]) if r[field] else None
            assert value == trial.get(key)
        assert r["startup_sha256"] == trial.get("trace", "")
    return hashlib.sha256(raw).hexdigest()


def check_xyz(page, doc, who, mount, position):
    data = download(page, "#xyz")
    lines = data.decode().splitlines()
    assert int(lines[0]) == len(lines) - 2
    assert "Tom Moore" in lines[1] and doc["source"] in lines[1]
    row = doc["drawings"][who]["groups"][mount][position]
    steps = iter(lines[2:])
    for i in (0, who + 1):
        atom = doc["parts"][i]
        xy = struct.iter_unpack("<3d", base64.b64decode(atom["xyz"], validate=True))
        elements = base64.b64decode(atom["z"], validate=True)
        angle = row["output" if i else "driver"]
        c, s = math.cos(angle), math.sin(angle)
        span, h = doc["rigs"][mount] if i else (0.0, 0.0)
        for (x, y, z), kind in zip(xy, elements, strict=True):
            label, *xyz = next(steps).split()
            assert label == ("H" if kind == 1 else "C")
            assert (
                math.dist(list(map(float, xyz)), (c * x - s * y + span, s * x + c * y, z + h))
                < 1e-10
            )
    assert next(steps, None) is None
    return hashlib.sha256(data).hexdigest()


def set_mount(page, mount):
    page.locator("#span").evaluate(
        "(node,v)=>{node.value=v;node.dispatchEvent(new Event('input'))}", mount // 3
    )
    page.locator("[data-zone]").nth(mount % 3).click()


def exercise(browser, root, software=False):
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
        page.set_default_timeout(12000)
        page.goto((root / "index.html").as_uri())
        assert page.evaluate("typeof window.nanoFixtures==='undefined'")
        page.click('a[href="mounts.html"]')
        page.wait_for_selector("#ruler[style]")
        doc = document(root)
        marks = [grid(page, doc)]
        for w in (
            320,
            350,
            360,
            375,
            390,
            430,
            460,
            461,
            540,
            600,
            720,
            768,
            800,
            801,
            870,
            950,
            1024,
            1200,
            1366,
            1680,
        ):
            page.set_viewport_size(dict(width=w, height=1080))
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth"), w
            assert page.locator("#choices button").count() == 16
            assert page.locator("#lineup button").count() == 4
        page.set_viewport_size(dict(width=390 if software else 1320, height=1100))
        for n, wheel in enumerate(doc["drawings"]):
            page.locator("#lineup button").nth(n).click()
            assert page.inner_text("#caption").startswith(wheel["label"])
            if page.is_enabled("#selected"):
                page.click("#selected")
            reference = wheel["selected"]
            best = wheel["groups"][reference]
            total = sum(v["passed"] for p in best for v in p["starts"])
            assert page.inner_text("#score") == f"{total} / 16 pass"
            assert page.input_value("#span") == str(reference // 3)
            for p in range(8):
                for d in (0, 1):
                    page.locator("#choices button").nth(d * 8 + p).click()
                    assert page.is_disabled("#xyz") == (best[p]["output"] is None)
                    assert (page.inner_text("#judgement") == "Passed") == best[p]["starts"][d][
                        "passed"
                    ]
            for k in ("pair", "face", "teeth"):
                page.click("[data-view=" + k + "]")
                page.press("#scene", "ArrowLeft")
                page.press("#scene", "+")
                page.click("#recenter")
            available = next(
                (
                    (i, j)
                    for i, h in enumerate(wheel["groups"])
                    for j, row in enumerate(h)
                    if row["output"] is not None and i % 3 == (n + 1) % 3 and j > 1
                )
            )
            i, j = available
            set_mount(page, i)
            page.locator("#choices button").nth(j).click()
            marks.append(check_xyz(page, doc, n, i, j))
            if page.is_enabled("#original"):
                page.click("#original")
            assert page.input_value("#span") == str(doc["original"] // 3)
        assert not problems, problems[:4]
        print(
            "20 sizes, 4 pairs, 64 selected starts, 4 XYZ exports, 2496 CSV rows",
            "fallback" if software else "WebGL",
            flush=True,
        )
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
