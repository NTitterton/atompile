"""Play both roles offline, export the gear and validate complete Two Cuts submissions."""

from __future__ import annotations

import base64
import io
import json
import re
import runpy
import tempfile
import zipfile
from pathlib import Path

import numpy as np
from playwright.sync_api import sync_playwright

from atompile import tooth_recipe as recipe

if __package__:
    from . import build_gallery
    from . import check_repair_pairs as shared
    from .workshop import gallery_two_cuts as table
else:
    import build_gallery
    import check_repair_pairs as shared
    from workshop import gallery_two_cuts as table


def check_image(page):
    with page.expect_download() as item:
        page.click("#png")
    file = item.value
    assert file.suggested_filename.endswith(".png")
    raw = file.path().read_bytes()
    file.delete()
    assert raw.startswith(b"\x89PNG")
    # Decode the downloaded pixels. A WebGL buffer read too late can give a blank image.
    ratio = page.evaluate(
        """async (data)=>{
        const pixels=Uint8Array.from(atob(data),ch=>ch.charCodeAt(0));
        const image=await createImageBitmap(new Blob([pixels],{type:'image/png'}));
        const canvas=document.createElement('canvas');
        const w=canvas.width=image.width,h=canvas.height=image.height;
        if(w<400||h<400)throw Error("Image too small");
        const c=canvas.getContext('2d');
        c.drawImage(image,0,0);image.close();
        const bits=c.getImageData(0,0,w,h).data;
        let n=0;
        for(let i=0;i<bits.length;i+=4)n+=Number(bits[i]>bits[i+2]+30 && bits[i+3]===255);
        return n/(w*h);
    }""",
        base64.b64encode(raw).decode(),
    )
    assert ratio > 0.03, ratio
    return raw


def download(page, key):
    with page.expect_download() as event:
        page.click("#" + key)
    obj = event.value
    try:
        assert obj.failure() is None
        return obj.suggested_filename, Path(obj.path()).read_bytes()
    finally:
        obj.delete()


def check_files(page, data, lab, row, answer, opening):
    expected = row["drawing"].replace("X", answer[0]).replace("Y", answer[1])
    label = row["id"] + "-" + answer + "-opening-" + str(opening)
    name, raw = download(page, "json")
    assert name == label + ".json"
    j = json.loads(raw)
    assert j["id"] == row["id"] and j["completed"] == expected and j["answer"] == answer
    assert j["recipe_sha256"] == recipe.PIN and j["source_sha256"] == table.PINS[str(table.b.PLAN)]
    assert j["pair_mDa"] == recipe.MASS
    assert j["cad_notice"] == data["cad_notice"] and "CC BY 4.0" in j["attribution"]
    assert j["nominal"] == dict(
        **table.orientation(opening), translation_A=[[0, 0, 0], [81.5, 0, -5.75]]
    )
    for word in ["driver", "follower"]:
        shared.part(j[word], driver=word == "driver")
    driver = recipe.Structure.read(j["driver"])
    follower = recipe.Structure.read(j["follower"])
    assert driver.signature() == recipe.S8
    assert follower.signature() == lab.follower(expected).signature()
    assert j["tips_intact_h16"] == [data["tips"][k][int(v)] for k, v in enumerate(expected)]
    name, raw = download(page, "xyz")
    lines = raw.decode().splitlines()
    assert name == label + ".xyz" and int(lines[0]) == len(lines) - 2 == 13880
    assert label in lines[1] and "before seating" in lines[1] and "CC BY 4.0" in lines[1]
    assert " ".join(j["cad_notice"].split()) in lines[1]
    z = [s.split()[0] for s in lines[2:]]
    assert z == ["C" if v == 6 else "H" for v in np.r_[driver.numbers, follower.numbers]]
    pos = np.array([x.split()[1:] for x in lines[2:]], dtype=np.float64)
    assert pos.shape == (13880, 3) and np.isfinite(pos).all()
    # Derive independently from driver register and nominal follower clock.
    for i, (part, xyz) in enumerate(((driver, pos[:4518]), (follower, pos[4518:]))):
        angle = (
            np.pi + (0.5 + (5 - opening) % 16) * (np.pi / 8) if i else (opening % 8) * (np.pi / 4)
        )
        cs, sn = np.cos(angle), np.sin(angle)
        ref = part.xyz @ np.array([[cs, sn, 0], [-sn, cs, 0], [0, 0, 1]]) + i * np.array(
            [81.5, 0, -5.75]
        )
        np.testing.assert_allclose(xyz, ref, rtol=0, atol=2e-13)
    return follower.signature()


def layout(page):
    overflow = page.evaluate("""()=>[...document.querySelectorAll('button,.queries,.workspace,.task,.bar,.commit,.downloads,#strip,.explain')]
      .filter(n=>n.offsetWidth && (n.scrollWidth>n.clientWidth+2||n.getBoundingClientRect().right>innerWidth+1)).map(n=>[n.id,n.className,n.clientWidth,n.scrollWidth])""")
    assert not overflow, (page.viewport_size, overflow)
    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
    assert page.evaluate("""()=>{
        const area=document.querySelector('.studio').getBoundingClientRect();
        const optics=document.querySelector('.zoomControls').getBoundingClientRect();
        const row=document.querySelector('.presets .switch').getBoundingClientRect();
        return optics.height<60 && optics.top>area.top+.75*area.height && optics.right<=area.right &&
          row.left>=area.left && row.right<=area.right && row.height<60
    }""")


def restore(page, raw, needle):
    page.set_input_files(
        "#picker", dict(name="answers.json", mimeType="application/json", buffer=raw)
    )
    page.wait_for_function(
        "needle=>document.getElementById('saved').textContent.includes(needle)", arg=needle
    )


def fill(page):
    if not page.locator("#fill").is_visible():
        page.click("#notebook summary")
    page.click("#fill")


def first_turn(page):
    assert page.is_disabled("#prev") and page.is_disabled("#submit")
    page.click("#apply")
    assert page.is_disabled("#apply")
    page.click("#advance")
    assert page.input_value("#entry") == "1"
    page.locator("#cutY button").last.click()
    assert page.inner_text("#choice") == "Answer 03"
    page.click("#apply")
    name, raw = download(page, "draft")
    assert name == "test-designer-draft.json"
    d = json.loads(raw)
    assert d["rows"] == ["00", "03"] + [None] * 478
    page.click("#erase")
    page.locator("#cutX button").last.click()
    page.click("#apply")
    restore(page, raw, "differs")
    assert "33" in page.inner_text("#notice")
    page.click("#erase")
    restore(page, raw, "Recovered 1")
    assert "03" in page.inner_text("#notice")
    restore(page, b"x" * 32001, "unedited")
    d["rows"][3] = "04"
    restore(page, json.dumps(d, separators=(",", ":")).encode(), "Invalid answer")
    fill(page)
    page.click("#next")
    page.locator("#cutY button").first.click()
    page.click("#apply")
    page.click("#undo")
    assert page.is_disabled("#submit")
    assert "3 of 480" in page.inner_text("#counter")
    page.click("#inspector")
    restore(page, raw, "same role")
    assert "0 of 480" in page.inner_text("#counter")
    page.click("#designer")
    assert "3 of 480" in page.inner_text("#counter")


def ballots(page, demo, split, inspector):
    role = "inspector" if inspector else "designer"
    page.select_option("#panel", split)
    page.click("#" + role)
    page.select_option("#entry", "0")
    count = demo["SIZES"][split]
    assert page.locator("#entry option").count() == count
    if inspector:
        assert page.is_disabled("#xyz") and page.is_disabled("#json") and page.is_hidden("#cuts")
        page.locator("#angles button").last.click()
        assert page.input_value("#opening") == "15"
        baseline = 15
        first = 0
    else:
        page.locator("#cutX button").nth(1).click()
        page.locator("#cutY button").nth(2).click()
        baseline = "12"
        first = "01"
    fill(page)
    assert page.is_enabled("#submit")
    if inspector:
        page.locator("#angles button").first.click()
    else:
        page.locator("#cutX button").nth(0).click()
        page.locator("#cutY button").nth(1).click()
    page.click("#apply")
    name, raw = download(page, "submit")
    assert name == split + "-" + role + ".jsonl"
    answers = [first] + [baseline] * (count - 1)
    if split == "test" and not inspector:
        answers[1:3] = ["03", "00"]
    assert demo["decode"](raw, split, inspector) == answers
    assert raw == demo["submission"](split, answers, inspector)
    page.select_option("#entry", str(count - 1))
    assert page.is_disabled("#next")
    assert str(baseline) in page.inner_text("#notice")
    return raw


def wire(page, data, demo, software):
    lab = recipe.Library(
        table.unpack(data["driver"]),
        table.unpack(data["stock"]),
        np.asarray(data["ring"]),
        np.asarray(data["core"]),
        recipe.load()["references"],
    )
    assert data["panels"] == table.questions(table.b.read(table.b.PLAN, data["source"]))
    layout(page)
    row = data["panels"]["test"][0]
    assert page.text_content("#strip") == row["drawing"]
    first = check_files(page, data, lab, row, "00", 0)
    assert page.locator(".pin:visible").count() == 2
    check_image(page)
    page.focus("#wheel")
    page.keyboard.press("ArrowRight")
    page.keyboard.press("+")
    shared.refresh(page)
    page.keyboard.press("Home")
    page.click("#focusX")
    shared.refresh(page)
    assert page.locator(".pin:visible").count() == 0
    page.locator("#cutX button").last.click()
    page.click("#focusY")
    page.locator("#cutY button").nth(2).click()
    assert page.inner_text("#choice") == "Answer 32"
    page.click("#mesh")
    page.focus("#opening")
    page.keyboard.press("End")
    assert page.input_value("#opening") == "15"
    last = check_files(page, data, lab, row, "32", 15)
    assert first != last
    page.click("#reset")
    page.click("#face")
    page.locator("#cutX button").first.click()
    page.locator("#cutY button").first.click()
    first_turn(page)
    receipts = []
    for split in ("test", "repeat"):
        for inspector in (False, True):
            receipts.append(ballots(page, demo, split, inspector))
    for width in [320, 360, 390, 455, 456, 560, 768, 896, 960, 1150, 1440]:
        page.set_viewport_size(dict(width=width, height=932))
        layout(page)
        page.click("#designer")
        layout(page)
        if width == 390 and software:
            page.tap("#focusX")
            page.tap("#out")
            page.tap("#in")
            page.tap("#reset")
        page.click("#inspector")
    assert page.is_visible("#starts")
    page.click("#designer")
    page.click("#both")
    page.focus("#opening")
    page.keyboard.press("Home")
    for _ in range(8):
        page.keyboard.press("ArrowRight")
    stamp = check_files(page, data, lab, data["panels"]["repeat"][-1], "12", 8)
    print(
        "2D" if software else "WebGL",
        "·",
        sum(len(body.splitlines()) for body in receipts),
        "blind answers and three assemblies",
        flush=True,
    )
    return [first, last, stamp, *receipts]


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
        page.set_default_timeout(25000)
        page.goto((root / "index.html").as_uri())
        assert page.evaluate("typeof window.nanoBlanks==='undefined'")
        page.click('a[href="two-cuts.html"]')
        page.wait_for_selector("#toothScale[style]")
        assert page.evaluate(
            "Array.from(document.querySelectorAll('[id]'),n=>n.id).every((v,i,a)=>a.indexOf(v)===i)"
        )
        stock = runpy.run_path(str(build_gallery.ROOT / "examples/benchmark/two_cuts.py"))
        blob = (root / "blanks.js").read_bytes()
        assert blob.startswith(b"window.nanoBlanks = ") and blob.endswith(b";\n")
        data = json.loads(blob[len(b"window.nanoBlanks = ") : -2])
        assert (
            page.evaluate("!!document.querySelector('#wheel canvas').getContext('webgl2')")
            != software
        )
        marks = wire(page, data, stock, software)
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
