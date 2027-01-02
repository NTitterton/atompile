"""Check all extra work and pass measurements plus the finer-step controls offline."""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import re
import struct
import tempfile
import zipfile
from pathlib import Path

from playwright.sync_api import sync_playwright

from examples.benchmark import two_cuts as game
from scripts import build_gallery
from scripts import check_gallery_two_cuts as blind
from scripts.check_gallery_two_cuts_scores import unpack
from scripts.workshop import gallery_fine_cuts as builder

# Write one byte for the five brake flags and four for credit. Check every
# submitted wheel at both step sizes, independently of any aggregation.
HASH = r"""async ()=>{
 const c=window.cutCredit,f=window.cutSteps;
 const panel=c.panel("test",window.nanoBlanks,window.cutTrials);
 const obj=f.load(panel,window.fineTrials);
 const data=new DataView(new ArrayBuffer(1092*128*5*2));
 let off=0;
 for(const id of [...obj.wheels.keys()].sort()){
   const rec=obj.wheels.get(id);
   for(const t of [rec.short,rec.fine]){
     for(let i=0;i<128;i++){
       data.setUint8(off++,t.pass[i]);data.setUint32(off,t.credit[i],true);off+=4;
     }
   }
 }
 if(off!==data.byteLength)throw Error("Incomplete set");
 for(const arg of ["!","",btoa("a".repeat(81)),btoa(String.fromCharCode(255).repeat(80))]){
   let ok=false;
   try{f.unpack(arg);}catch{ok=true;}
   if(!ok)throw Error("Invalid record accepted");
 }
 const digest=await crypto.subtle.digest("SHA-256",data.buffer);
 return Array.from(new Uint8Array(digest),v=>v.toString(16).padStart(2,"0")).join("");
}"""

STEPS = ("20fs", "5fs", "1.25fs", "joint")


def samples():
    drafts = game.drawings()["test"]
    players = game.read("brake-players.json")["votes"]["test"]
    choices = {
        k: [game.fill(w, c) for w, c in zip(drafts, players[k], strict=True)] for k in builder.ROLES
    }
    base = dict(game.read("brake-test.json.gz"))
    path = Path("reports/fine-cuts.json.gz")
    assert builder.signature(path) == builder.SOURCES[str(path)]
    fine = json.loads(gzip.decompress(path.read_bytes()))
    del fine["0" * 16]
    assert len(fine) == 1092 and set(fine) == {w for a in choices.values() for w in a}
    digest = hashlib.sha256()
    totals = {}
    for w in sorted(fine):
        raw = {t: unpack(fine[w][t]) for t in STEPS[1:3]}
        for vals in raw.values():
            for flag, credit, *_ in vals:
                digest.update(struct.pack("<BI", flag, credit))
        hits = {
            key: {j: q * 2 for j, (m, q, *_) in enumerate(row) if m == 31}
            for key, row in {"20fs": unpack(base[w]), **raw}.items()
        }
        a, b = hits["5fs"], hits["1.25fs"]
        hits["joint"] = {j: (a[j] + b[j]) // 2 for j in a.keys() & b.keys()}
        totals[w] = {}
        for step, records in hits.items():
            for drive in ("all", "speed", "torque"):
                values = [
                    q
                    for j, q in records.items()
                    if drive == "all" or (j // 4 % 2 == 0) == (drive == "speed")
                ]
                totals[w][step, drive] = [
                    len(values),
                    sum(values),
                    2_000_000 * (128 if drive == "all" else 64),
                ]
    return digest.hexdigest(), choices, totals


def table(page, samples, a, b, motor):
    _, choices, totals = samples
    name, raw = blind.download(page, "stepsCsv")
    assert name == f"two-cuts-refinement-{a}-{b}-{motor}.csv"
    file = list(csv.DictReader(io.StringIO(raw.decode())))
    assert len(file) == 480 and len(file[0]) == 31
    switches = []
    for i, row in enumerate(file):
        left, right = choices[a][i], choices[b][i]
        assert [
            row[key] for key in ("id", "drive", "designer_a", "designer_b", "wheel_a", "wheel_b")
        ] == [game.ident("test", i), motor, a, b, left, right]
        delta = []
        for step in STEPS:
            x, y = (totals[w][step, motor] for w in (left, right))
            for letter, expect in zip("ab", (x, y), strict=True):
                assert [
                    int(row[step + "_" + letter + "_" + key])
                    for key in ("passes", "credit", "divisor")
                ] == expect
            delta.append(x[1] - y[1])
        changed = delta[0] * delta[-1] < 0
        assert row["switched"] == str(int(changed))
        if changed:
            switches.append(str(i))
    assert page.inner_text("#flipCount").split()[0] == str(len(switches))
    return switches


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
        assert page.evaluate(
            "Array.from(document.querySelectorAll('[id]'),n=>n.id).every((v,i,a)=>a.indexOf(v)===i)"
        )
        page.wait_for_selector("#toothScale[style]")
        assert (
            page.evaluate("!!document.querySelector('#wheel canvas').getContext('webgl2')")
            != software
        )
        assert page.evaluate(HASH) == samples[0]
        assert page.locator("#stepDrawing").is_hidden()
        page.click("#refinement summary")
        assert "107 of 234" in page.inner_text("#stepVerdict")
        assert page.locator("#stepTotals td:last-child").all_text_contents() == [
            "+103",
            "+36",
            "+32",
            "+9",
        ]
        page.click("#flips")
        assert page.locator("#jump").evaluate("el=>el===document.activeElement")
        assert page.input_value("#jump") == "3"
        assert page.inner_text("#stepShift") == "Winner switched"
        assert page.locator("#stepDrawRows td:last-child").all_text_contents() == ["B", "A"]
        for w in (1360, 990, 768, 390, 320):
            page.set_viewport_size(dict(width=w, height=1100))
            blind.layout(page)
            assert not page.evaluate(
                """()=>Array.from(document.querySelectorAll('#stepMatch table,#stepStart table,#stepDrawing table')).some(e=>e.scrollWidth>e.parentElement.clientWidth+2)"""
            )
        page.click("#launch0")
        page.click("#nextChange")
        assert "Lost this start" in page.inner_text("#startDifference")
        assert "Start 85 " in page.inner_text("#stepScope")
        assert (
            page.locator("#startRows td:nth-child(2)").all_text_contents()
            == ["✓ ✓ ✓ ✓ ✓"] + ["× ✓ ✓ ✓ ✓"] * 3
        )
        page.click("#pickB")
        assert "01" in page.inner_text("#stepChosen")
        page.click("#cut15")
        assert not page.is_visible("#stepDetail") and not page.is_visible("#nextChange")
        assert "no finer measurements" in page.inner_text("#stepScope")
        for a, b in (("league", "supervised"), ("fixed", "local"), ("local", "league")):
            page.select_option("#playerA", a)
            page.select_option("#playerB", b)
            for drive in ("all", "speed", "torque"):
                page.select_option("#driveCheck", drive)
                expected = table(page, samples, a, b, drive)
                assert (
                    page.locator("#jump option").evaluate_all("opts=>opts.map(x=>x.value)")
                    == expected
                )
                if a == "league":
                    values = page.locator("#stepTotals td:last-child").all_text_contents()
                    assert (values[0], values[-1]) == {
                        "all": ("+103", "+9"),
                        "torque": ("+96", "+2"),
                        "speed": ("+7", "+7"),
                    }[drive]
        page.select_option("#playerA", "league")
        assert not page.is_enabled("#flips") and page.is_visible("#none")
        page.select_option("#playerA", "oracle")
        assert page.is_visible("#noPair") and page.input_value("#filter") == "all"
        assert not page.is_visible("#stepDrawing")
        page.click("#defaultCheck")
        assert page.input_value("#driveCheck") == "all" and page.is_visible("#stepDrawing")
        page.click("#repeat")
        assert not page.is_visible("#refinement") and page.is_visible("#stepStart")
        assert page.is_visible("#shortlist") and page.is_visible("#stepDetail")
        assert page.locator("#switched").is_disabled()
        page.click("#test")
        assert "107 switches" in page.inner_text("#flipCount")
        assert not errors, errors[:3]
        print(
            "Canvas" if software else "WebGL",
            "1092 × 2 × 128 records and 9 × 480 comparisons verified",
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
