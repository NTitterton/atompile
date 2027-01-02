"""Check every additional repeat-panel mask, score, nomination and ranking offline."""

from __future__ import annotations

import csv
import hashlib
import io
import re
import struct
import tempfile
import zipfile
from pathlib import Path

from playwright.sync_api import sync_playwright

from scripts import build_gallery
from scripts.check_gallery_two_cuts_scores import unpack
from scripts.workshop import gallery_rim_order as pack

SCAN = """async()=>{
  const C=window.cutCredit,R=window.rimOrder;
  const panel=C.panel("repeat",window.nanoBlanks,window.cutTrials);
  const ok=R.load(panel,window.rimFields);
  const data=new DataView(new ArrayBuffer(1129*128*2*5));
  let p=0;
  for(const word of [...ok.wheels.keys()].sort()){
    const r=ok.wheels.get(word);
    for(const g of [r.short,r.fine]){
      for(let i=0;i<128;i++){
        data.setUint8(p++,g.pass[i]);data.setUint32(p,g.credit[i],true);p+=4;
      }
    }
  }
  const link=await crypto.subtle.digest("SHA-256",data.buffer);
  const n=23000000000;
  if(!R.efficiency([n-1,n,n,n+1]).better||R.efficiency([n,n+1,n-1,n]).better)
    throw Error("Decision rounded before comparison");
  for(const patch of [d=>d.rows.pop(),d=>d.rows[1]=d.rows[2],
    d=>d.rows[0][3][0]=2**54,d=>d.rows[0][1]="",d=>d.limits["1"]=d.limits["24"],
    d=>d.labels.learned=d.labels.full]){
    const d=structuredClone(window.rimFields);
    patch(d);
    let valid=true;
    try{R.load(panel,d);}catch{valid=false;}
    if(valid)throw Error("Accepted invalid record");
  }
  return {digest:Array.from(new Uint8Array(link),v=>v.toString(16).padStart(2,"0")).join(""),
    order:ok.field.map(r=>r.word),leaders:ok.best.map(r=>r.word)};
}"""


def samples():
    d = pack.sources()
    coarse = dict(d["brake-rims.json.gz"])
    fine = d["brake-refined.json.gz"] | d["rim-survey.json.gz"]
    report = d["rim-survey.json"]
    entries = {w: k for k, w in (report["nominations"] | report["prior"]).items()}
    entries["0" * 16] = "uniform"
    rows = {}
    digest = hashlib.sha256()
    first = {}
    last = {}
    for word in sorted(coarse):
        x = report["tables"][word]
        for key in ("5fs", "1.25fs"):
            for flag, credit, *_ in unpack(fine[word][key]):
                digest.update(struct.pack("<BI", flag, credit))
        total = sum(r[1] for r in unpack(coarse[word]))
        first[word] = (-x["coarse"], -total, word)
        last[word] = (-x["robust"], -x["credit"], word)
        work = []
        for key in ("5fs", "1.25fs"):
            for who in ("reference", "candidate"):
                work += x["work"][key][who]
        rows[word] = [
            16 - word.count("0"),
            entries.get(word, ""),
            "",
            "",
            x["coarse"],
            x["steps"]["5fs"],
            x["steps"]["1.25fs"],
            x["robust"],
            total,
            x["credit"],
            x["shared"],
            x["gained"],
            x["lost"],
            int(x["qualified"]),
            *work,
        ]
    for i in (1, 2):
        gears = [w for w, r in rows.items() if r[0] == i]
        for j, t in enumerate((first, last)):
            for k, w in enumerate(sorted(gears, key=t.__getitem__), 1):
                rows[w][2 + j] = k
    order = sorted(gears, key=first.__getitem__)
    assert len(order) == 1080
    leaders = []
    for w in order:
        leaders.append(min([w, *leaders[-1:]], key=last.__getitem__))
    return {"digest": digest.hexdigest(), "order": order, "leaders": leaders}, rows


def export_check(page, rows):
    with page.expect_download() as down:
        page.click("#rimCsv")
    assert down.value.suggested_filename == "two-cuts-shortlist.csv"
    with down.value.path().open(newline="") as f:
        title, *records = csv.reader(f)
    assert title[:5] == ["wheel", "edits", "entry", "rank_20fs_in_class", "rank_joint_in_class"]
    assert title[-1] == "candidate_input_1.25fs_u_eV"
    assert len(title) == len(set(title)) == 23
    assert len(records) == len(rows) == 1129
    seen = set()
    for block in records:
        word = block[0].removeprefix("w")
        assert word not in seen and block[0].startswith("w")
        seen.add(word)
        assert block[1:] == list(map(str, rows[word]))


def review(page, word, rows):
    line = rows[word]
    assert word == page.inner_text("#rimWord") == page.inner_text("#carving").replace("\n", "")
    assert list(map(int, page.locator(".rimCard td").all_text_contents())) == line[4:8]
    assert list(map(int, page.locator("#startRows td:last-child").all_text_contents())) == line[4:8]
    assert page.input_value("#rimRank") == str(line[2] if line[0] == 2 else "")
    if line[0]:
        assert page.inner_text("#rimRanks") == f"#{line[2]} → #{line[3]}"
    else:
        assert page.inner_text("#rimRanks") == "Unranked"
    assert page.is_visible("#stepDetail")


def exercise(browser, root, samples, software=False):
    page = browser.new_page(
        offline=True,
        viewport={"width": 1360, "height": 1050},
        has_touch=software,
        reduced_motion="reduce",
    )
    errors = []
    page.on("pageerror", lambda x: errors.append(str(x)[:180]))
    page.on("console", lambda x: errors.append(x.text[:180]) if x.type == "error" else None)

    def offline(route):
        errors.append(route.request.url[:150])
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
        page.set_default_timeout(20000)
        page.goto((root / "cut-results.html").as_uri())
        assert not errors, errors[:3]
        fields, rows = samples
        assert not page.is_visible("#shortlist")
        page.click("#rimLink")
        page.wait_for_selector("#rimPlot")
        assert (
            page.evaluate("!!document.querySelector('#wheel canvas').getContext('webgl2')")
            != software
        )
        assert page.evaluate(SCAN) == fields
        order = fields["order"]
        review(page, order[394], rows)
        assert page.input_value("#rimLimit") == "395"
        assert "+0.00824" in page.inner_text("#rimEffect")
        export_check(page, rows)
        page.select_option("#filter", "different")
        for k, n in [(1, 74), (24, 82), (96, 82), (192, 83), (384, 84), (1080, 85)]:
            page.click(f'[data-rim-size="{k}"]')
            assert page.inner_text("#rimRecord") == f"{n} / 128"
            assert page.input_value("#rimLimit") == str(k)
            page.click("#rimLeader")
            assert page.input_value("#filter") == "all"
            review(page, fields["leaders"][k - 1], rows)
        page.focus("#rimLimit")
        page.keyboard.press("Home")
        page.keyboard.press("ArrowRight")
        assert page.input_value("#rimLimit") == "2"
        assert page.inner_text("#rimSize") == "2"
        for k in [1, 18, 117, 215, 394, 1080]:
            page.fill("#rimRank", str(k))
            page.press("#rimRank", "Enter")
            review(page, order[k - 1], rows)
        for k in ("0", "1081", "4.5", ""):
            page.fill("#rimRank", k)
            page.click("#rimGo")
            assert page.inner_text("#rimWord") == order[1079]
        for s, k in (("learned", 508), ("search", 18), ("matched", 215), ("full", 395)):
            page.click(f'[data-rim-entry="{s}"]')
            review(page, order[k - 1], rows)
        page.click("#cut0")
        review(page, "0" * 16, rows)
        page.click("#cut1")
        single = page.inner_text("#rimWord")
        assert single.count("0") == 15
        review(page, single, rows)
        for width in (1360, 990, 768, 560, 390, 320):
            page.set_viewport_size({"width": width, "height": 1050})
            page.evaluate("()=>new Promise(f=>requestAnimationFrame(()=>requestAnimationFrame(f)))")
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
            assert page.evaluate("""()=>[...document.querySelectorAll('#shortlist *')].every(
                n=>!n.clientWidth||n.scrollWidth<=n.clientWidth+1||n.classList.contains('screenReader'))""")
            assert page.locator("#rimPlot #rimDesc").count() == 1
        page.locator("#rimPlot").scroll_into_view_if_needed()
        box = page.locator("#rimPlot").bounding_box()
        x = 31 + (box["width"] - 48) * 394 / 1079
        if software:
            page.touchscreen.tap(box["x"] + x, box["y"] + 22)
        else:
            page.mouse.click(box["x"] + x, box["y"] + 22)
        review(page, order[394], rows)
        page.click("#rimInspect")
        assert page.evaluate("document.activeElement.id") == "jump"
        first = page.inner_text("#stepScope")
        page.click("#nextChange")
        assert first != page.inner_text("#stepScope")
        assert re.match("Gained|Lost", page.inner_text("#startDifference"))
        page.click("#test")
        assert not page.is_visible("#shortlist") and page.is_visible("#refinement")
        page.click("#rimLink")
        review(page, order[394], rows)
        page.goto((root / "cut-results.html").as_uri() + "#rim-18")
        review(page, order[17], rows)
        page.reload()
        review(page, order[17], rows)
        assert not errors, errors[:3]
        print(
            "Canvas" if software else "WebGL",
            "1129 wheels, 289024 starts, 1080 leaders and CSV verified",
            flush=True,
        )
    finally:
        page.close()


def run(root, refs):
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
            for software in (False, True):
                exercise(browser, root, refs, software)
        finally:
            browser.close()


def main():
    if not __debug__:
        raise RuntimeError("Run with checks enabled")
    refs = samples()
    with (
        tempfile.TemporaryDirectory() as temp,
        zipfile.ZipFile(io.BytesIO(build_gallery.build())) as z,
    ):
        z.extractall(temp)
        run(Path(temp), refs)


if __name__ == "__main__":
    main()
