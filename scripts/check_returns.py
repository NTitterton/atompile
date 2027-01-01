"""Check the five load paths, atom picks and whole-wheel CSVs in an offline build."""

from __future__ import annotations

import base64
import csv
import gzip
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
    from . import build_gallery, check_gallery
else:
    import build_gallery
    import check_gallery


def binary_data():
    source = build_gallery.ROOT / "reports/released-shape.json.gz"
    assert (
        hashlib.sha256(source.read_bytes()).hexdigest()
        == "f8f986ad132d6eb11d37e2a5238ab1bf7e95d69a9f8777d70e7fa8d9f06bfc6d"
    )
    with gzip.open(source) as file:
        raw = json.load(file)
    states = {key: base64.b64decode(value, validate=True) for key, value in raw["states"].items()}
    edges = [[] for _ in range(10095)]
    for i, j in struct.iter_unpack("<HH", base64.b64decode(raw["drawing"]["bonds"], validate=True)):
        edges[i].append(j)
        edges[j].append(i)
    return states, base64.b64decode(raw["drawing"]["numbers"], validate=True), edges


def check_csv(page, source, k):
    states, z, edges = source
    with page.expect_download() as waiting:
        page.click("#download")
    dl = waiting.value
    name = k.replace("+", "plus").replace("-", "minus")
    assert dl.suggested_filename == f"four-04-07-14-15-{name}.csv"
    raw = dl.path().read_bytes()
    lines = csv.DictReader(io.StringIO(raw.decode("ascii"), newline=""))
    h = hashlib.sha256(states[k]).hexdigest()
    level = 0
    if k.endswith(".on"):
        level = 1070 if "+" in k else -1070
    total = 0
    packed = bytearray()
    for i, (row, start) in enumerate(
        zip(lines, struct.iter_unpack("<3d24x", states["zero"]), strict=True)
    ):
        assert row["drawing"] == "four-04-07-14-15"
        assert row["state"] == k and row["state_sha256"] == h
        assert int(row["site"]) == i and int(row["load_pN_nm"]) == level
        assert row["element"] == ("H" if z[i] == 1 else "C")
        assert list(map(int, row["neighbors"].split())) == edges[i]
        pos = [float(row[d + "_A"]) for d in "xyz"]
        forces = [float(row["bare_f" + d + "_eV_A"]) for d in "xyz"]
        packed.extend(struct.pack("<6d", *pos, *forces))
        for d, a, b in zip("xyz", pos, start, strict=True):
            assert float(row["d" + d + "_A"]) == a - b
        shift = math.dist(pos, start)
        assert abs(float(row["shift_A"]) - shift) < 1e-15
        total += shift >= 0.05
    assert packed == states[k]
    assert total == int(page.inner_text("#total").replace(",", ""))
    return hashlib.sha256(raw).hexdigest()


def layout(page):
    for width in (
        1512,
        1340,
        1125,
        1100,
        1000,
        901,
        900,
        768,
        600,
        541,
        540,
        442,
        414,
        400,
        399,
        398,
        390,
        375,
        360,
        345,
        320,
    ):
        page.set_viewport_size({"width": width, "height": 925})
        page.evaluate("()=>new Promise(ok=>requestAnimationFrame(()=>requestAnimationFrame(ok)))")
        problems = page.evaluate("""()=>{
          const boxes=[...document.querySelectorAll(
            'button,input,summary,select,.bench,#stage,#metrics,#key,dt,td,dd,table,figcaption,.settings,.annotation'
          )];
          const spill=boxes.filter(x=>x.clientWidth && x.scrollWidth>x.clientWidth+2)
              .map(x=>[x.id||x.tagName,x.clientWidth,x.scrollWidth]);
          const r=[...document.querySelectorAll('#stage button,#ruler,#atoms')].map(n=>n.getBoundingClientRect());
          for(const [j,a] of r.entries()) for(const b of r.slice(j+1)) {
              if(Math.min(a.right,b.right)-Math.max(a.left,b.left)>.01 &&
                  Math.min(a.bottom,b.bottom)-Math.max(a.top,b.top)>.01) spill.push(["overlap",j]);
          }
          if(document.documentElement.scrollWidth>innerWidth) spill.push(["page",document.documentElement.scrollWidth]);
          if(matchMedia("(pointer:coarse)").matches) {
              for(const el of document.querySelectorAll("button,select,input,summary")) {
                const t=el.getBoundingClientRect();
                if(t.width && (t.width<43.99 || t.height<43.99)) spill.push(["hit",el.id||el.innerText,t.width,t.height]);
              }
          }
          return spill;
        }""")
        assert not problems, (width, problems)
    page.set_viewport_size(dict(width=1300, height=1050))


def scene(page):
    page.mouse.move(2, 2)
    page.focus("#path")
    page.evaluate("()=>new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(done)))")
    return base64.b64encode(page.locator("#scene").screenshot()).decode()


def every_view(page, source, software):
    states, _, edges = source
    cases = ["half.26+", "fifth.26+", "half.37+", "half.26-", "half.37-"]
    exports = {}
    page.evaluate("""()=>{
        const viewer=window.nanoView.Viewer.prototype, pose=viewer.pose;
        viewer.pose=function(...args){window.viewer=this;pose.call(this,...args)};
    }""")
    for ix, path in enumerate(cases):
        page.select_option("#path", path)
        assert page.evaluate("!!window.viewer.gl") == (not software)
        assert page.locator("#cases tr.active").count() == 1
        assert page.locator("#cases button").nth(ix).get_attribute("aria-pressed") == "true"
        assert page.locator("#verdict").get_attribute("data-return") == ("no" if ix < 3 else "yes")
        assert (
            page.inner_text("#twist")
            == ["48.602", "48.602", "56.979", "40.954", "40.211"][ix] + " mdeg"
        )
        assert page.inner_text("#energy") == ("−0.01837 eV" if ix < 3 else "|ΔE| <0.00001 eV")
        for state in ("zero", "on", "off"):
            key = {"zero": "zero", "on": path + ".on", "off": path}[state]
            page.click("[data-state=" + state + "]")
            assert (
                page.locator("[data-state=" + state + "]").get_attribute("aria-pressed") == "true"
            )
            for view, n in zip(("wheel", "patch", "site"), (10095, 169, 5), strict=True):
                page.click("[data-view=" + view + "]")
                assert (
                    page.locator("[data-view=" + view + "]").get_attribute("aria-pressed") == "true"
                )
                assert page.inner_text("#atoms") == f"{n:,} atoms"
                assert page.url.endswith(f"#{path}/{state}/{view}/6046")
                assert page.evaluate("viewer.atoms.length/7") == n
                if view == "wheel":
                    pos = page.evaluate("""()=>{
                        let a=viewer.atoms;
                        return [0,3498,6046,10094].map(i=>Array.from(a.slice(7*i,7*i+7)));
                    }""")
                    for i, r in zip((0, 3498, 6046, 10094), pos, strict=True):
                        p = struct.unpack_from("<3d", states[key], 48 * i)
                        init = struct.unpack_from("<3d", states["zero"], 48 * i)
                        assert math.dist(p, (r[0] - 81.5, r[1], r[2] + 5.75)) < 1e-5
                        value = sum(math.dist(p, init) >= t for t in (0.01, 0.05, 0.1))
                        assert abs(r[4] - (0.5, 0.12, 0.97, 0.84)[value]) < 1e-6
            if key not in exports or not software:
                sha = check_csv(page, source, key)
                assert exports.setdefault(key, sha) == sha
    assert set(exports) == set(states) and len(set(exports.values())) == 11
    page.click("#cases button")
    assert page.url.endswith("#half.26+/off/site/6046")
    assert check_csv(page, source, "half.26+") == exports["half.26+"]
    page.click("#bonds summary")
    assert page.locator("#nearby button").all_inner_texts() == ["C3465"]
    page.click("#nearby button")
    assert page.input_value("#index") == "3465"
    assert [int(w[1:]) for w in page.locator("#nearby button").all_inner_texts()] == edges[3465]
    assert (
        page.locator("#nearby tr").filter(has_text="C3463").locator("td").last.inner_text()
        == "+0.03274"
    )
    page.click("#nearby button:has-text('C3463')")
    assert page.input_value("#index") == "3463"
    layout(page)
    page.click("[data-atom='3498']")
    assert "0.10993 Å" in page.inner_text("#identity")
    page.fill("#index", "10095")
    page.click("#pick button")
    assert not page.evaluate("document.getElementById('index').validity.valid")
    assert page.url.endswith("/site/3498")
    page.fill("#index", "0")
    page.press("#index", "Enter")
    assert page.url.endswith("/site/0")
    page.click("[data-view=patch]")
    page.wait_for_selector("#marker", state="hidden")
    assert "outside" in page.inner_text("#caption")
    page.click("[data-atom='6046']")
    page.click("[data-view=patch]")
    page.wait_for_selector("#marker")
    assert page.url.endswith("/patch/6046")
    layout(page)
    return exports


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
        assert page.evaluate("typeof window.nanoReturns==='undefined'")
        page.click('a[href="returns.html"]')
        page.wait_for_selector("#ruler[style]")
        assert page.url.endswith("#half.26+/off/wheel/6046")
        assert page.inner_text("#atoms") == "10,095 atoms"
        assert "0.16861 Å" in page.inner_text("#identity")
        assert page.inner_text("#total") == "86"
        layout(page)
        results = every_view(page, binary_data(), software)
        page.click("[data-state=zero]")
        initial = scene(page)
        page.click("[data-state=off]")
        end = scene(page)
        page.press("#scene", "Shift+ArrowDown")
        page.click("#closer")
        after = scene(page)
        assert min(check_gallery.pixel_difference(page, [end, initial, after])) > 0.1
        page.press("#scene", "Home")
        assert check_gallery.pixel_difference(page, [end, scene(page)])[0] < 0.06
        page.click("[data-view=site]")
        page.wait_for_selector("#marker")
        current = scene(page)
        page.click("#wider")
        assert check_gallery.pixel_difference(page, [current, scene(page)])[0] > 0.1
        page.click("#recenter")
        assert check_gallery.pixel_difference(page, [current, scene(page)])[0] < 0.06
        box = page.locator("#marker").bounding_box()
        x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
        page.mouse.move(x, y)
        page.mouse.down()
        page.mouse.move(x + 56, y + 24, steps=5)
        page.mouse.up()
        assert page.url.endswith("/site/6046")
        page.click("[data-view=patch]")
        page.wait_for_selector("#marker")
        scene(page)
        box = page.locator("#marker").bounding_box()
        page.mouse.click(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
        assert "/site/" in page.url
        page.goto((root / "returns.html").as_uri() + "#half.37-/off/patch/3498")
        page.wait_for_selector("#verdict[data-return=yes]")
        assert page.input_value("#index") == "3498"
        assert page.inner_text("#total") == "0"
        page.goto((root / "returns.html").as_uri() + "#garbage/onx/test/99999")
        page.wait_for_selector("#verdict[data-return=no]")
        assert page.url.endswith("#half.26+/off/wheel/6046")
        page.click("#movie")
        page.wait_for_selector("#tokens button")
        assert page.url.endswith("#cuts-4-7-14-15")
        assert page.locator("#tokens button").count() == 4
        assert not problems, problems[:4]
        print(
            "45 view combinations, 11 binary states and CSV exports, 21 widths, picks, bonds, controls and link",
            "fallback" if software else "WebGL",
            flush=True,
        )
        return results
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
