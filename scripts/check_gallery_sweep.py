"""Play One more start in the portable gallery and check all archived launch calls."""

from __future__ import annotations

import base64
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
from examples.benchmark import one_sweep

if __package__:
    from . import build_gallery
    from . import check_gallery_two_cuts as cuts
    from .workshop import gallery_sweep as card
    from .workshop import gallery_two_cuts as geometry
else:
    import build_gallery
    import check_gallery_two_cuts as cuts
    from workshop import gallery_sweep as card
    from workshop import gallery_two_cuts as geometry


def read_data(root):
    blob = (root / "sweeps.js").read_bytes()
    receipt = json.loads(Path("reports/gallery-sweep.json").read_bytes())
    assert hashlib.sha256(blob).hexdigest() == receipt["sha256"]
    prefix = b"window.nanoSweeps="
    assert blob.startswith(prefix) and blob.endswith(b";\n")
    data = json.loads(blob[len(prefix) : -2])
    assert data["pins"] == card.PINS == receipt["sources"]
    for file in ("blanks.js", "carve.js", "renderer.js"):
        assert card.digest(root / file) == data["pins"]["site/" + file]
    assert receipt["matchups"] == 22528 and receipt["calls"] == 2734624
    assert len(data["drafts"]) == 2048 and len(data["fine"]) == 32
    stock = (root / "blanks.js").read_bytes()
    assert stock.startswith(b"window.nanoBlanks = ") and stock.endswith(b";\n")
    model = json.loads(stock[len(b"window.nanoBlanks = ") : -2])
    lab = recipe.Library(
        geometry.unpack(model["driver"]),
        geometry.unpack(model["stock"]),
        np.asarray(model["ring"]),
        np.asarray(model["core"]),
        recipe.load()["references"],
    )
    return data, lab, geometry.unpack(model["driver"])


def all_calls(page, data):
    # The tape has no outcome bits. Recover them independently in the browser.
    # Write explicit little-endian uint16s, including unspent padding.
    got = page.evaluate("""async()=>{
      const x=window.nanoSweeps, all={};
      const changes=x.drafts.map(row=>atob(row[3]));
      for(const team of x.order){
        const trace=x.tracks[team],buf=new Uint8Array(2*2048*128);
        buf.fill(255);
        let total=0,attempts=0;
        for(let j=0;j<2048;j++){
          const turns=atob(trace.turns[j]),after=changes[j];
          let edit=-1,used=0;
          for(let k=0;k<turns.length;k++){
            const item=turns.charCodeAt(k);
            if(item>=128){edit=item-128;attempts++;continue}
            if(edit<0||edit>=48||used===128)throw Error("Invalid call");
            const ix=edit*128+item, bit=(after.charCodeAt(ix>>3)>>(ix%8))&1;
            const n=2*(128*j+used),val=2*ix+bit;
            buf[n]=val&255;buf[n+1]=val>>8;used++;total++;
          }
        }
        const hash=await crypto.subtle.digest('SHA-256',buf);
        const hex=Array.from(new Uint8Array(hash),v=>v.toString(16).padStart(2,'0')).join('');
        all[team]=[total,attempts,hex];
      }
      return all;
    }""")
    assert len(got) == 11 and sum(z[0] for z in got.values()) == 2734624
    assert got == {
        key: [t["calls"], t["attempts"], t["sha256"]] for key, t in data["tracks"].items()
    }
    return got


def layout(page):
    page.evaluate("()=>new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(done)))")
    errors = page.evaluate("""()=>{
      const bad=[];
      for(const n of document.querySelectorAll('button,#grid,#verdict,.trail,#scores,#word,#checkpoint,.bar,select,#manual,.save')){
        if(!n.offsetWidth)continue;
        const b=n.getBoundingClientRect();
        if(b.right>innerWidth+1||b.left<-1||n.scrollWidth>n.clientWidth+2)bad.push([n.id,n.className,n.clientWidth,n.scrollWidth,b.right]);
      }
      if(document.documentElement.scrollWidth>innerWidth)bad.push("wide");
      const ids=[...document.querySelectorAll("[id]")].map(n=>n.id);
      if(new Set(ids).size!==ids.length)bad.push("duplicate ids");
      const cells=[...document.querySelectorAll("#grid button")];
      if(cells.length!==128||cells.filter(x=>x.tabIndex===0).length!==1)bad.push("focus");
      if(cells.some(n=>n.clientWidth<24||n.clientHeight<24))bad.push("small targets");
      return bad;
    }""")
    assert not errors, (page.viewport_size, errors[:6])


def pose(page, lab, driver, word, opening):
    name, raw = cuts.download(page, "xyz")
    lines = raw.decode().splitlines()
    assert name.endswith("-opening-" + str(opening) + ".xyz")
    assert len(lines) == 13882 and int(lines[0]) == 13880
    assert word in lines[1] and "CC BY 4.0" in lines[1] and "before seating" in lines[1]
    assert " ".join(Path(geometry.NOTICE).read_text().split()) in lines[1]
    follower = lab.follower(word)
    z = [s.split()[0] for s in lines[2:]]
    assert z == ["C" if v == 6 else "H" for v in np.r_[driver.numbers, follower.numbers]]
    xyz = np.array([s.split()[1:] for s in lines[2:]], dtype=np.float64)
    for i, (part, pos) in enumerate(((driver, xyz[:4518]), (follower, xyz[4518:]))):
        a = np.pi + (0.5 + (5 - opening) % 16) * np.pi / 8 if i else opening % 8 * np.pi / 4
        c, s = np.cos(a), np.sin(a)
        ref = part.xyz @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) + i * np.array(
            [81.5, 0, -5.75]
        )
        np.testing.assert_allclose(pos, ref, rtol=0, atol=2e-13)
    return follower.signature()


def check_log(page, data, bidder, length, edit=None, gain=None):
    filename, payload = cuts.download(page, "log")
    item = json.loads(payload)
    recovered = one_sweep.validate(data, payload)
    expected = None if edit is None else (edit, gain)
    assert (len(recovered.calls), recovered.proof) == (length, expected)
    draft = item["draft"]
    word, before, reserve, after = data["drafts"][draft]
    assert filename == f"repair-{draft}-{bidder}-{length}.json"
    assert item["word"] == word and item["team"] == bidder and item["evidence"] == data["pins"]
    assert item["budget"] == 128 and item["step_fs"] == 20 and item["brake_pN_nm"] == 925
    assert item["confirmed"] == (edit is not None) and len(item["calls"]) == length
    masks = [int.from_bytes(base64.b64decode(d), "little") for d in (before, reserve, after)]
    assert item["working"] == [j for j in range(128) if masks[0] >> j & 1]
    assert item["reserve"] == [j for j in range(128) if masks[1] >> j & 1]
    seen = set()
    for i, row in enumerate(item["calls"]):
        m, s = row["edit"], row["start"]
        assert 0 <= m < 48 and 0 <= s < 128 and (m, s) not in seen
        seen.add((m, s))
        t, k = divmod(m, 3)
        candidate = word[:t] + "0123".replace(word[t], "")[k] + word[t + 1 :]
        assert row == {
            "edit": m,
            "start": s,
            "number": i + 1,
            "setting": data["starts"][s],
            "word": candidate,
            "original": bool(masks[0] >> s & 1),
            "pass": bool(masks[2] >> (128 * m + s) & 1),
        }
    if edit is None:
        assert item["solution"] is None
    else:
        selected = {r["start"] for r in item["calls"] if r["edit"] == edit and r["pass"]}
        assert selected == set(item["working"]) | {gain}
        assert item["solution"] == dict(edit=edit, start=gain, word=item["calls"][-1]["word"])
    return item


def wire(page, source, software):
    data, lab, driver = source
    assert page.is_visible("#lab") and page.input_value("#draft") == "421"
    assert page.inner_text("#summary") == "Repair verified"
    assert page.locator("#grid .held").count() == 112 and page.locator("#grid .new").count() == 1
    assert page.locator("#grid button[data-start='125']").get_attribute("class") == "new"
    assert page.input_value("#time") == "128"
    trace = all_calls(page, data)
    log = check_log(page, data, "league", 128, 30, 125)
    assert [
        (log["calls"][i - 1]["start"], log["calls"][i - 1]["pass"]) for i in [14, 15, 16, 47, 128]
    ] == [(116, False), (21, False), (21, True), (125, True), (64, True)]
    after = pose(page, lab, driver, "3122111001012221", 8)
    shot = cuts.check_image(page)
    page.click("#before")
    assert pose(page, lab, driver, "3122111001112221", 8) != after
    assert cuts.check_image(page) != shot
    page.click("#after")
    page.click("#tip")
    page.click("#in")
    page.click("#home")
    page.click("#face")
    page.click("#pair")
    page.click("#history .trail:first-child")
    assert page.input_value("#time") == "14" and "Lost start 116" in page.inner_text("#verdict")
    page.click("#more")
    assert "Lost start 21" in page.inner_text("#verdict")
    page.click("#more")
    assert page.locator("#grid .held").count() == 1 and page.locator("#grid .lost").count() == 0
    page.eval_on_selector("#time", "n=>{n.value='47';n.dispatchEvent(new Event('input'))}")
    assert page.locator("#grid .new").count() == 1
    check_log(page, data, "league", 47)
    page.click("#begin")
    assert page.locator("#grid .old").count() == 112 and page.is_disabled("#less")
    check_log(page, data, "league", 0)
    page.click("#end")
    for n, key in enumerate(data["order"]):
        if n % 2:
            page.select_option("#team", key)
        else:
            page.click(f'#scores button[data-team="{key}"]')
        assert page.input_value("#team") == key
        assert page.input_value("#time") == page.get_attribute("#time", "max")
        t = data["tracks"][key]
        record = page.locator(f'#scores button[data-team="{key}"]')
        assert int(record.locator("b").inner_text().replace(",", "")) == t["verified"]
        assert record.get_attribute("aria-pressed") == "true"
    page.click("#example")
    for w in (320, 360, 390, 421, 520, 600, 601, 768, 900, 975, 1024, 1150, 1280, 1512):
        page.set_viewport_size(dict(width=w, height=970))
        layout(page)
        page.click("#solo")
        layout(page)
        page.click("#replay")
    page.click("#solo")
    page.click('#grid button[data-start="0"]')
    page.keyboard.press("ArrowLeft")
    page.keyboard.press("ArrowUp")
    assert "Start 127 " in page.inner_text("#selection")
    page.keyboard.press("ArrowDown")
    page.keyboard.press("ArrowRight")
    assert "Start 0 " in page.inner_text("#selection")

    def choose(edit):
        page.select_option("#tooth", str(edit // 3))
        page.select_option("#cut", str(edit))

    def test(j):
        page.click(f'#grid button[data-start="{j}"]')
        page.click("#spend")
        assert page.is_disabled("#spend")

    for move, launch in [(27, 116), (21, 21)]:
        choose(move)
        test(launch)
        assert page.inner_text("#summary") == "Edit rejected"
        assert page.is_enabled("#tooth")
    choose(30)
    test(125)
    assert page.is_disabled("#tooth") and page.is_disabled("#findGain")
    page.click("#replay")
    page.click("#solo")
    assert page.input_value("#cut") == "30" and page.inner_text("#cost") == "3 / 128 calls"
    page.click("#saveOld")
    check_log(page, data, "manual", 115, 30, 125)
    page.click("#restart")
    assert page.inner_text("#cost") == "0 / 128 calls"
    choose(30)
    test(125)
    page.click("#saveOld")
    personal = check_log(page, data, "manual", 113, 30, 125)
    assert page.is_disabled("#saveOld") and personal["solution"] == log["solution"]
    page.click("#replay")
    page.click("#solo")
    assert check_log(page, data, "manual", 113, 30, 125) == personal
    page.click("#restart")
    choose(30)
    page.click("#findGain")
    assert page.is_disabled("#findGain") and page.is_enabled("#saveOld")
    page.click("#saveOld")
    assert page.inner_text("#summary") == "Repair verified"
    # A successful coarse move may recover a different start on a finer grid.
    for draft, edit, gain, holds in [(1, 36, 93, True), (2, 21, 109, False), (24, 12, 125, True)]:
        page.fill("#draft", str(draft))
        page.press("#draft", "Enter")
        choose(edit)
        test(gain)
        page.click("#saveOld")
        length = int(page.inner_text("#cost").split()[0])
        check_log(page, data, "manual", length, edit, gain)
        detail = page.inner_text("#checkpoint")
        assert ("holds at both shorter" if holds else "did not survive") in detail
        assert "5 fs" in detail and "1.25 fs" in detail
    page.fill("#draft", "2047")
    page.press("#draft", "Enter")
    page.click("#next")
    assert page.input_value("#draft") == "0"
    page.click("#back")
    assert page.input_value("#draft") == "2047"
    page.click("#example")
    assert page.input_value("#draft") == "421" and page.input_value("#team") == "league"
    assert not page.is_visible("#problem") and page.is_visible("#playback")
    print(
        "software" if software else "WebGL",
        len(trace),
        sum(t[0] for t in trace.values()),
        after,
        flush=True,
    )
    return trace, log, personal, after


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
        assert page.evaluate("typeof window.nanoSweeps==='undefined'")
        page.click('a[href="one-sweep.html"]')
        page.wait_for_selector("#grid .new")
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
