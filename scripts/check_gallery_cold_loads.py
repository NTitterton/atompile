"""Exercise the offline Cold Loads comparisons with GPU and software rendering."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
import tempfile
import zipfile
from pathlib import Path

import numpy as np
from playwright.sync_api import sync_playwright

from atompile import tooth_recipe as recipe

if __package__:
    from . import build_gallery
    from . import check_gallery_two_cuts as cuts
    from .workshop import gallery_cold_loads as card
    from .workshop import gallery_two_cuts as geometry
else:
    import build_gallery
    import check_gallery_two_cuts as cuts
    from workshop import gallery_cold_loads as card
    from workshop import gallery_two_cuts as geometry

TITLES = ("Cold", "Previous", "Equal", "Uniform")
ORDER = (6, 7, 4, 5, 2, 3, 0, 1)
CLASS = {
    (True, True): "shared",
    (True, False): "gain",
    (False, True): "loss",
    (False, False): "miss",
}


def read_data(root):
    blob = (root / "braking.js").read_bytes()
    assert blob.startswith(card.PREFIX) and blob.endswith(b";\n")
    data = json.loads(blob[len(card.PREFIX) : -2])
    assert tuple(w["pattern"] for w in data["wheels"]) == card.WHEELS
    assert [len(w["throughout"]) for w in data["wheels"]][1::2] == [71, 81]
    assert tuple(w["counts"][2] for w in data["wheels"]) == card.NOMINAL
    assert data["sources"]["reports/cold-loads.json"] == card.digest(card.g.OUT)
    assert data["sources"]["site/blanks.js"] == card.digest(root / "blanks.js")
    assert data["sources"]["site/carve.js"] == card.digest(root / "carve.js")
    assert data["sources"]["site/renderer.js"] == card.digest(root / "renderer.js")
    return data


def csv_check(page, data):
    name, blob = cuts.download(page, "csv")
    assert name == "cold-loads.csv"
    rows = list(csv.DictReader(io.StringIO(blob.decode("utf8"))))
    assert len(rows) == 5120
    ix = iter(rows)
    for title, w in zip(TITLES, data["wheels"], strict=True):
        for i, (setting, band) in enumerate(zip(data["starts"], w["starts"], strict=True)):
            opening, drive, condition = setting
            initial, direction = condition.split("_")
            for load, pair in zip(data["loads_pN_nm"], band, strict=True):
                for dt, r in zip(data["steps_fs"], pair, strict=True):
                    row = next(ix)
                    assert row["wheel"] == title and row["tooth_pattern"] == "cut-" + w["pattern"]
                    assert (
                        int(row["opening"]),
                        row["motor"],
                        row["initial"],
                        row["direction"],
                    ) == (opening, drive, initial, direction)
                    assert (float(row["brake_pN_nm"]), float(row["step_fs"])) == (load, dt)
                    assert row["ok"] == str(r[0]).lower() and row["status"] == r[1]
                    assert row["rejected"].split() == r[2]
                    assert [(float(row[q]) if row[q] else None) for q in card.METRICS] == r[3:]
                    assert row["all_five_pass"] == str(i in w["throughout"]).lower()
                    assert row["load_pass"] == str(all(x[0] for x in pair)).lower()
                    assert row["source_sha256"] == data["sources"]["reports/cold-loads.json"]
                    assert "CC BY 4.0" in row["credit"] and row["license"].endswith("/by/4.0/")
    return hashlib.sha256(blob).hexdigest()


def geometry_check(page, data, index, opening):
    wheel = data["wheels"][index]
    base = (
        "cold-loads-" + TITLES[index].lower() + "-" + wheel["pattern"] + "-opening-" + str(opening)
    )
    name, raw = cuts.download(page, "json")
    assert name == base + ".json"
    info = json.loads(raw)
    assert info["wheel"] == TITLES[index] and info["pattern"] == wheel["pattern"]
    assert info["pair_mDa"] == recipe.MASS and info["sources"] == data["sources"]
    assert info["nominal"] == dict(
        **geometry.orientation(opening), translation_A=[[0, 0, 0], [81.5, 0, -5.75]]
    )
    assert (
        info["cad_notice"] == Path(geometry.NOTICE).read_text()
        and "CC BY 4.0" in info["attribution"]
    )
    for side in ("driver", "follower"):
        part = info[side]
        cuts.shared.part(part, driver=side == "driver")
        assert recipe.Structure.read(part).signature() == part["sha256"] == wheel[side]
    name, raw = cuts.download(page, "xyz")
    rows = raw.decode().splitlines()
    assert name == base + ".xyz" and int(rows[0]) == len(rows) - 2 == 13880
    assert " ".join(info["cad_notice"].split()) in rows[1] and "before seating" in rows[1]
    for j, side in enumerate(("driver", "follower")):
        p = recipe.Structure.read(info[side])
        lines = rows[4520:] if j else rows[2:4520]
        assert [s.split()[0] for s in lines] == ["C" if k == 6 else "H" for k in p.numbers]
        xyz = np.array([s.split()[1:] for s in lines], dtype=np.float64)
        theta = np.pi + (0.5 + (5 - opening) % 16) * np.pi / 8 if j else (opening % 8) * np.pi / 4
        c, s = np.cos(theta), np.sin(theta)
        ref = p.xyz @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) + j * np.array([81.5, 0, -5.75])
        np.testing.assert_allclose(xyz, ref, rtol=0, atol=2e-13)
    return wheel["follower"]


def layout(page):
    page.evaluate("()=>new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(done)))")
    defects = page.evaluate("""()=>{
      const size=n=>n.getBoundingClientRect();
      const over=Array.from(document.querySelectorAll('button:not(#grid button),select,.bench,.plate,.row,.mapKey,.notes,.files, #stepTable td, #stepTable th'))
        .filter(n=>n.offsetWidth && (n.scrollWidth>n.clientWidth+2 || size(n).right>innerWidth+1))
        .map(n=>[n.id,n.className,n.textContent.slice(0,30),n.scrollWidth,n.clientWidth]);
      const rect=size(document.querySelector('#grid [aria-pressed=true]'));
      const left=size(document.querySelector('#grid .corner')).right;
      const right=size(document.querySelector('.gridWrap')).right;
      if(rect.right>right+2 || rect.left<left-2) over.push(["Selected outside grid",left,rect.x,rect.right,right]);
      const th=size(document.querySelector('#stepTable thead'));
      const first=size(document.querySelector('#stepTable td'));
      if(first.top<th.bottom-1 || th.width<.95*size(document.querySelector('#stepTable')).width)over.push(["Broken table"]);
      if(document.documentElement.scrollWidth>innerWidth)over.push(["Bad page width"]);
      return over;
    }""")
    assert not defects, (page.viewport_size, defects)


def matrices(page, data):
    # Compare all 12 ordered pairs at each brake and at their intersection.
    trace = page.evaluate("""()=>{
      const q=s=>document.querySelector(s),buttons=[...document.querySelectorAll('#fleet button')];
      const choose=(s,v)=>{q(s).value=String(v);q(s).dispatchEvent(new Event("change"));};
      const logs=[];
      for(let m=0;m<4;m++){
        buttons[m].click();
        for(let n=0;n<4;n++){
          if(m===n)continue;
          choose("#compare",n);
          for(const load of ["all",0,1,2,3,4]){
            choose("#scope",load);
            logs.push([m,n,load,[...document.querySelectorAll('#grid button')].map(x=>x.className),
               [...document.querySelectorAll('#ledger strong')].map(x=>x.textContent)]);
          }
        }
      }
      return logs;
    }""")
    assert len(trace) == 72
    assert len({(m, n, level) for m, n, level, *_ in trace}) == 72
    count = 0
    for i, j, load, classes, measures in trace:
        wheels = [data["wheels"][k] for k in [i, j]]
        levels = range(5) if load == "all" else (load,)
        passed = [
            {
                k
                for k, band in enumerate(w["starts"])
                if all(all(r[0] for r in band[level]) for level in levels)
            }
            for w in wheels
        ]
        common = passed[0] & passed[1]
        assert classes == [
            CLASS[(m + 8 * k in passed[0], m + 8 * k in passed[1])]
            for m in ORDER
            for k in range(16)
        ]
        count += len(classes)
        for slot, w in enumerate(wheels):
            r = [w["starts"][idx][level][1] for idx in sorted(common) for level in levels]
            assert r
            true = (math.fsum(y[c] for y in r) / len(r) for c in (3, 4))
            expected = [*true, 100 * math.fsum(y[6] for y in r) / math.fsum(y[5] for y in r)]
            got = [float(q.replace(",", "").split(" / ")[slot]) for q in measures]
            np.testing.assert_allclose(got, expected, rtol=0, atol=0.005001)
    return count


def wire(page, data, software):
    assert page.evaluate(
        "Array.from(document.querySelectorAll('[id]'),n=>n.id).every((v,i,a)=>a.indexOf(v)===i)"
    )
    assert (
        page.locator("#fleet button").count() == 4 and page.locator("#grid button").count() == 128
    )
    assert (
        page.evaluate("!!document.querySelector('#wheel canvas').getContext('webgl2')") != software
    )
    assert page.inner_text("#number") == "7"
    assert page.input_value("#direction") == "reverse" and page.input_value("#motor") == "torque"
    assert page.input_value("#initial") == "cold"
    assert page.locator("#grid button[tabindex='0']").count() == 1
    shots = []
    for width in [1300, 1150, 1024, 921, 920, 800, 630, 600, 430, 390, 375, 360, 320]:
        page.set_viewport_size(dict(width=width, height=980))
        layout(page)
    page.locator("#grid button[tabindex='0']").press("End")
    layout(page)
    assert page.inner_text("#number") == "15"
    page.keyboard.press("ArrowRight")
    assert page.inner_text("#number") == "0"
    layout(page)
    page.keyboard.press("ArrowUp")
    assert page.input_value("#direction") == "forward"
    page.click("#back")
    assert page.inner_text("#number") == "15"
    page.click("#next")
    assert page.inner_text("#number") == "0"
    page.set_viewport_size(dict(width=1200, height=1000))
    layout(page)
    for k in ["pair", "face", "mesh", "tip"]:
        page.click("#" + k)
        assert page.get_attribute("#" + k, "aria-pressed") == "true"
        shots.append(hashlib.sha256(cuts.check_image(page)).hexdigest())
    assert len(set(shots)) == 4
    page.locator("#pattern button").nth(11).click()
    assert "Tooth 11" in page.inner_text("#caption")
    page.locator("#wheel").press("ArrowRight")
    page.click("#in")
    page.click("#out")
    page.click("#home")
    page.click("#pair")
    for k, j, q in (("three", 3, "reverse"), ("loss", 3, "forward"), ("seven", 7, "reverse")):
        page.click("#" + k)
        assert page.inner_text("#number") == str(j) and page.input_value("#direction") == q
        assert page.input_value("#scope") == "2"
        assert page.input_value("#compare") == "1"
        assert page.get_attribute("#pair", "aria-pressed") == "true"
        assert "925 pN nm" in page.inner_text("#reading")
        program = 6 + (q == "reverse")
        for col, w in enumerate(data["wheels"][:2]):
            pair = w["starts"][j * 8 + program][2]
            for step, r in enumerate(pair):
                label = page.locator("#detailRows tr").nth(step).locator("td span").nth(col)
                assert (label.inner_text() == "Pass") == r[0]
    page.select_option("#motor", "speed")
    page.select_option("#initial", "moving")
    page.select_option("#direction", "forward")
    assert "Speed · rolling · forward" in page.inner_text("#selected")
    for j, n in enumerate(data["loads_pN_nm"]):
        page.locator("#loadSet button").nth(j).click()
        assert str(n) + " pN nm" in page.inner_text("#reading")
    proof = csv_check(page, data)
    pairs = []
    for i, opening in enumerate([7, 0, 3, 15]):
        page.locator("#fleet button").nth(i).click()
        assert page.input_value("#compare") != str(i)
        page.eval_on_selector(
            "#opening", "(n,j)=>{n.value=String(j);n.dispatchEvent(new Event('input'))}", opening
        )
        pairs.append(geometry_check(page, data, i, opening))
    assert len(set(pairs)) == 4
    count = matrices(page, data)
    assert count == 9216
    print("software" if software else "WebGL", len(pairs), count, proof, flush=True)
    return dict(pairs=pairs, matrices=count, csv_sha256=proof)


def exercise(browser, root, data, software=False):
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
        page.goto((root / "index.html").as_uri())
        assert page.evaluate("typeof window.nanoBrakes==='undefined'")
        page.click('a[href="cold-loads.html"]')
        page.wait_for_selector("#brakeRuler[style]")
        marks = wire(page, data, software)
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
            data = read_data(root)
            full = exercise(browser, root, data, False)
            assert full == exercise(browser, root, data, True)
        finally:
            browser.close()


if __name__ == "__main__":
    main()
