"""Verify Eight Moves scores, edit sequences, nominal poses and gallery downloads."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import tempfile
import zipfile
from pathlib import Path

import numpy as np
from playwright.sync_api import sync_playwright

from atompile import tooth_recipe as recipe
from examples.benchmark import eight_moves as demo
from scripts import build_gallery
from scripts import check_gallery_two_cuts as blind
from scripts.workshop import gallery_eight_moves as gallery
from scripts.workshop import gallery_two_cuts as stock


def decode(path):
    raw = path.read_bytes()
    assert raw.startswith(gallery.PREFIX) and raw.endswith(b";\n") and len(raw) <= gallery.LIMIT
    return json.loads(raw[len(gallery.PREFIX) : -2])


def publication(root):
    receipt = json.loads(gallery.NOTE.read_bytes())
    payload = (root / gallery.OUT.name).read_bytes()
    book = decode(root / gallery.OUT.name)
    assert "fixture" not in book
    assert hashlib.sha256(payload).hexdigest() == receipt["sha256"]
    actual, record = gallery.build(book["result"])
    assert actual == payload and record == gallery.NOTE.read_bytes()
    return book


def trace(book):
    # Use only the standard Python example and the recorded pairs for each step.
    frames = {}
    wheels = demo.drawings()
    totals = {}
    for arm, orders in book["actions"].items():
        panel = []
        for i, codes in enumerate(orders):
            seq = [codes[j : j + 2] for j in range(0, 16, 2)]
            path = []
            for j in range(9):
                word = demo.frame(wheels[i], seq[:j])
                assert wheels[i]["initial"] == book["initial"][i]
                coarse = book["coarse"][word]
                joint = book["fine"].get(word)
                mask = joint[1] if joint else "0" * 32
                path.append(
                    (
                        word,
                        coarse is not None,
                        coarse[0] if coarse else 0,
                        coarse[1] if coarse else 0,
                        joint[0] if joint else 0,
                        int(mask, 16).bit_count(),
                        mask,
                    )
                )
            panel.append(path)
        frames[arm] = panel
    for arm in ("initial", *frames):
        group = frames["league"] if arm == "initial" else frames[arm]
        values = [r[0 if arm == "initial" else -1] for r in group]
        totals[arm] = [
            sum(v[4] for v in values),
            sum(v[5] for v in values),
            len({v[0] for v in values}),
            sum(not v[1] for v in values),
        ]
    assert totals == book["totals"]
    return frames


def check_csv(page, book, paths, index):
    name, body = blind.download(page, "trace")
    assert name == f"wheel-{index:03d}-eight-moves.csv"
    table = list(csv.DictReader(io.StringIO(body.decode("utf8"))))
    assert len(table) == 72
    assert {(r["policy"], int(r["step"])) for r in table} == {
        (k, j) for k in paths for j in range(9)
    }
    row = demo.drawings()[index]
    for r in table:
        k = r["policy"]
        t = int(r["step"])
        w, ok, c, n, value, passed, mask = paths[k][index][t]
        assert r["drawing"] == "rim-" + w and int(r["index"]) == index
        assert [
            int(r[key]) for key in ("balanced", "coarse_credit", "coarse_divisor", "coarse_passes")
        ] == [ok, c, 128000000, n]
        if t:
            a = book["actions"][k][index]
            answers = [a[i : i + 2] for i in range(0, 2 * (t - 1), 2)]
            assert r["question"] == demo.query(row, answers, k == "simultaneous")["drawing"]
            assert r["x_cut"] + r["y_cut"] == a[2 * t - 2 : 2 * t]
            assert list(map(int, (r["x_site"], r["y_site"]))) == row["sites"][t - 1]
        if t in (0, 8):
            assert int(r["fine_credit"]) == value and int(r["joint_passes"]) == passed
            assert r["joint_mask_hex"] == "mask-" + mask and int(r["fine_divisor"]) == 256000000
        else:
            assert not any(
                r[key] for key in ("fine_credit", "fine_divisor", "joint_passes", "joint_mask_hex")
            )
    name, payload = blind.download(page, "sheet")
    assert name == "eight-moves-final.csv"
    data = list(csv.DictReader(io.StringIO(payload.decode("utf8"))))
    assert {(r["policy"], int(r["index"])) for r in data} == {
        (a, i) for a in ("initial", *paths) for i in range(120)
    }
    assert len(data) == 1080
    for r in data:
        i, k = int(r["index"]), r["policy"]
        w, ok, _, _, credit, n, mask = paths[k][i][-1] if k != "initial" else paths["league"][i][0]
        assert r["initial"] == "rim-" + book["initial"][i] and r["terminal"] == "rim-" + w
        assert int(r["joint_passes"]) == n and r["joint_mask_hex"] == "mask-" + mask
        assert int(r["balanced"]) == ok and int(r["joint_credit"]) == credit
        assert int(r["divisor"]) == 256000000 and float(r["score"]) == credit / 256000000
    return hashlib.sha256(body + payload).hexdigest()


def browser_frames(page, paths):
    # Compare every intermediate wheel, terminal mask and grade, including invalid slots.
    result = page.evaluate("""()=>{
      const game=window.eightFrames(window.eightRecords);
      return Object.fromEntries(game.arms.map(k=>[k,game.boards[k].map(path=>path.map(({word,quick,fine})=>
        [word,quick.valid,quick.credit,quick.count,fine?.credit??0,fine?.count??0,fine?.mask??"0".repeat(32)]))]));
    }""")
    assert result == json.loads(json.dumps(paths))
    assert page.evaluate("""()=>{
      const test=window.eightFrames;
      const cases=[
        a=>a.initial[0]=a.initial[1],
        a=>a.actions.constant[0]="13".repeat(8),
        a=>a.totals.league[0]++,
        a=>a.main.credit++,
        a=>a.coarse[a.initial[1]][1]=129,
        a=>a.fine[a.initial[0]][1]="00"
      ];
      return cases.every(func=>{
        const copy=structuredClone(window.eightRecords);func(copy);
        try{test(copy);return false;}catch{return true;}
      });
    }""")


def layout(page):
    page.evaluate(
        "()=>new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(()=>requestAnimationFrame(done))))"
    )
    overflow = page.evaluate("""()=>[...document.querySelectorAll('body *')]
        .filter(n=>n.clientWidth>3&&n.scrollWidth>n.clientWidth+1&&n.tagName!=="SELECT")
        .map(n=>[n.tagName,n.id||n.className,n.scrollWidth-n.clientWidth]).slice(0,8)""")
    assert not overflow, (page.viewport_size, overflow)
    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
    assert page.locator("#wheel").bounding_box()["width"] >= 270
    assert page.evaluate("""()=>[...document.querySelectorAll('#graphSteps button')].every((n,i)=>{
       const r=n.getBoundingClientRect(), parent=document.querySelector('#plot').getBoundingClientRect();
       return Math.abs(r.x+r.width/2-parent.x-43-i*(parent.width-58)/8)<1;
    })""")


def session(browser, root, book, paths, software=False):
    page = browser.new_page(
        offline=True,
        viewport=dict(width=1350, height=970),
        has_touch=software,
        reduced_motion="reduce",
    )
    problems = []
    page.on("pageerror", lambda error: problems.append(str(error)))
    page.on("console", lambda m: problems.append(m.text[:190]) if m.type == "error" else None)

    def reject(route):
        problems.append(route.request.url[:105])
        route.abort()

    page.route(re.compile(r"^https?://"), reject)
    if software:
        page.add_init_script("""{
          const get=HTMLCanvasElement.prototype.getContext;
          HTMLCanvasElement.prototype.getContext=function(type,...args){
              return type==="webgl2"?null:get.call(this,type,...args);
          };
        }""")
    try:
        page.set_default_timeout(25000)
        page.goto((root / "eight-moves.html").as_uri())
        assert not problems, problems
        page.wait_for_selector("#toothScale[style]")
        assert (
            page.evaluate("!!document.querySelector('#wheel canvas').getContext('webgl2')")
            != software
        )
        assert not page.locator("#problem").is_visible()
        assert page.evaluate("!window.cutTrials && !window.cutCredit")
        browser_frames(page, paths)
        for width in (320, 390, 560, 768, 920, 921, 1000, 1230, 1620, 1350):
            page.set_viewport_size(dict(width=width, height=1100))
            layout(page)
        assert page.locator("#turn1").get_attribute("aria-pressed") == "true"
        page.click("#turn0")
        assert page.is_disabled("#prev")
        page.press("#turn0", "End")
        assert page.is_disabled("#next")
        for selector in ("focusX", "focusY", "both", "mesh", "face"):
            page.click("#" + selector)
            assert page.locator("#" + selector).get_attribute("aria-pressed") == "true"
        blind.check_image(page)
        page.select_option("#jump", "119")
        assert page.is_disabled("#forward")
        page.click("#back")
        page.click("#forward")
        page.click("#at15")
        assert page.inner_text("#selected").startswith("Opening 15")
        page.click("#toGear")
        assert page.locator("#both").get_attribute("aria-pressed") == "true"
        blank = page.evaluate("window.nanoBlanks")
        lab = recipe.Library(
            stock.unpack(blank["driver"]),
            stock.unpack(blank["stock"]),
            np.asarray(blank["ring"]),
            np.asarray(blank["core"]),
            recipe.load()["references"],
        )
        marks = [check_csv(page, book, paths, 119)]
        for side, key in (("showA", "league"), ("showB", "local"), ("showBefore", "initial")):
            page.click("#" + side)
            word = book["initial"][119] if key == "initial" else paths[key][119][8][0]
            assert word in page.inner_text("#notice")
            i, j = demo.drawings()[119]["sites"][7]
            x = list(word)
            x[i] = "X"
            x[j] = "Y"
            tag = "rim-119-" + key + "-" + ("0" if key == "initial" else "8")
            row = dict(id=tag, drawing="".join(x))
            marks.append(blind.check_files(page, blank, lab, row, word[i] + word[j], 15))
        page.select_option("#a", "local")
        assert page.input_value("#b") == "league"
        for key in paths:
            page.select_option("#b", key)
            assert page.input_value("#a") != key
            page.click("#showB")
            assert paths[key][119][8][0] in page.inner_text("#notice")
            assert page.locator("#openings i").count() == 128
            assert page.locator("#map button").count() == 120
            layout(page)
        page.click("#cell0")
        page.press("#cell0", "ArrowRight")
        page.keyboard.press("Enter")
        assert page.input_value("#jump") == "8"
        assert not problems, problems
        print(
            "Canvas" if software else "WebGL",
            "checked",
            len(paths) * 120 * 9,
            "frames",
            len(marks),
            "exports",
            flush=True,
        )
        return marks
    finally:
        page.close()


def run(root, book):
    paths = trace(book)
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
            marks = session(browser, root, book, paths)
            assert session(browser, root, book, paths, True) == marks
        finally:
            browser.close()


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions for gallery checks")
    with (
        tempfile.TemporaryDirectory() as temp,
        zipfile.ZipFile(io.BytesIO(build_gallery.build())) as z,
    ):
        z.extractall(temp)
        root = Path(temp)
        run(root, publication(root))


if __name__ == "__main__":
    main()
