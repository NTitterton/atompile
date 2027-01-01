"""Offline browser checks for the 453 cutting plans and all exported wheel coordinates."""

from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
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


def drawing(body):
    z = body["atomic_numbers"]
    xyz = body["positions_angstrom"]
    bonds = body["bond_index"]
    assert set(z) == {1, 6} and len(z) == len(xyz)
    h = hashlib.sha256(bytes(z))
    for row in xyz:
        h.update(struct.pack("<ddd", *row))
    degrees = [0] * len(z)
    for a, b in bonds:
        assert 0 <= a < len(z) and 0 <= b < len(z) and a != b
        h.update(struct.pack("<HH", a, b))
        degrees[a] += 1
        degrees[b] += 1
    assert all(n == (4 if t == 6 else 1) for n, t in zip(degrees, z, strict=True))
    return h.hexdigest()


def download(page):
    with page.expect_download() as saved:
        page.click("#save-drawing")
    item = saved.value
    data = json.loads(item.path().read_bytes())
    assert item.suggested_filename == data["name"] + ".json"
    assert drawing(data["follower"]) == data["follower_sha256"]
    return data


def settled(page):
    page.evaluate("()=>new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(done)))")


def snapshot(page):
    page.mouse.move(3, 3)
    page.focus("#source")
    settled(page)
    return base64.b64encode(page.locator("#gear").screenshot()).decode()


def widths(page):
    for width in (
        320,
        345,
        360,
        375,
        393,
        396,
        412,
        444,
        498,
        506,
        530,
        567,
        720,
        890,
        945,
        946,
        951,
        990,
        1010,
        1060,
        1080,
        1081,
        1160,
        1380,
        1560,
    ):
        page.set_viewport_size(dict(width=width, height=910))
        settled(page)
        problems = page.evaluate("""()=>{
          const box=document.getElementById("workbench").getBoundingClientRect();
          const hits=[...document.querySelectorAll("[data-path]")];
          const errors=[];
          if(document.body.scrollWidth>innerWidth+1 || hits.length!==20) errors.push("viewport");
          for(const e of document.querySelectorAll("button,figure,select,.lab,.end,td,th,dd,.topline,.rule,.controls,table,#action,#massLabel")){
            if(e.clientWidth && e.scrollWidth>e.clientWidth+2) errors.push([e.id||e.tagName,e.clientWidth,e.scrollWidth]);
            if(e.tagName==="BUTTON" && e.clientWidth && (e.clientHeight<44||e.clientWidth<44)) errors.push(["target",e.innerText]);
          }
          hits.forEach((e,i)=>{
            const b=e.getBoundingClientRect();
            if(b.left<box.left||b.right>box.right||b.top<box.top||b.bottom>box.bottom) errors.push(["outside",i]);
            for(let j=0;j<i;j++){
              const a=hits[j].getBoundingClientRect();
              if(Math.min(b.bottom,a.bottom)-Math.max(b.top,a.top)>.5 &&
                 Math.min(b.right,a.right)-Math.max(b.left,a.left)>.5) errors.push([i,j]);
            }
          });
          return errors;
        }""")
        assert not problems, (width, problems[:5])
    page.set_viewport_size(dict(width=1280, height=1010))
    settled(page)


def every_cut(page):
    """Use the public controls, capturing JSON before it reaches the download manager."""
    counts = page.evaluate("""async()=>{
      const $=id=>document.getElementById(id), data=window.nanoCuts;
      const counts={nominated:0,fresh:0,rejected:0};
      let pending=null, driver=null;
      async function sha(body){
        const atoms=Uint8Array.from(body.atomic_numbers),
              xyz=Float64Array.from(body.positions_angstrom.flat()),
              bonds=Uint16Array.from(body.bond_index.flat());
        const bytes=new Uint8Array(atoms.byteLength+xyz.byteLength+bonds.byteLength);
        bytes.set(atoms);
        bytes.set(new Uint8Array(xyz.buffer),atoms.length);
        bytes.set(new Uint8Array(bonds.buffer),atoms.length+xyz.byteLength);
        const raw=await crypto.subtle.digest("SHA-256",bytes);
        return Array.from(new Uint8Array(raw),v=>v.toString(16).padStart(2,"0")).join("");
      }
      function expect(ok,caseName){if(!ok) throw Error(caseName)}
      const save=URL.createObjectURL, click=HTMLAnchorElement.prototype.click;
      try {
        URL.createObjectURL=blob=>{pending=blob.text();return "blob:recorded";};
        HTMLAnchorElement.prototype.click=()=>{};
        for(const trial of data.candidates){
          const key=trial.paths.join("-");
          $("clear").click();
          for(const id of trial.paths) {
            const b=document.querySelector('[data-path="'+id+'"]');
            expect(b.getAttribute("aria-disabled")==="false","disabled "+key);
            b.click();
          }
          const chosen=[...document.querySelectorAll('[data-path][aria-pressed="true"]')];
          expect(chosen.map(a=>a.dataset.path).join("-")===key,"controls "+key);
          expect(Number($("weight").innerText.replaceAll(",",""))===trial.mass/1000,"mass "+key);
          const shift=Number($("balance").innerText.split(" ")[0]);
          expect(Math.abs(shift-trial.shift)<.0000051,"shift "+key);
          pending=null;
          $("save-drawing").click();
          if(!trial.change) {
            expect(!pending&&$("save-drawing").disabled&&$("compare").disabled,"rejected "+key);
            expect($("predicted").textContent==="—"&&$("passed").textContent==="Untested","evidence "+key);
            counts.rejected++;
            continue;
          }
          expect(pending,"missing "+key);
          const file=JSON.parse(await pending);
          expect((await sha(file.follower))===trial.change.digest,"drawing "+key);
          const input=await sha(file.driver);
          if(!driver) driver=input;
          expect(driver===input,"driver "+key);
          expect(file.follower_sha256===trial.change.digest&&file.paths.join("-")===key,"identity "+key);
          expect(file.shift_A===trial.shift&&file.mass_mDa===trial.mass,"physical data "+key);
          expect(JSON.stringify(trial.forecast)===JSON.stringify(file.forecast_mdeg),"estimate "+key);
          const selected=trial.group+"-"+trial.paths.map(i=>String(i).padStart(2,"0")).join("-");
          const extra=window.nanoCutLoads.fresh[selected], panel=extra?"fresh":"nominated";
          const test=extra?.test||data.tests[selected];
          expect(test&&JSON.stringify(test)===JSON.stringify(file.static),"test "+key);
          expect($("passed").textContent===test.successes+" / 8","verdict "+key);
          expect(file.nominated_by.join("-")===(data.players[selected]?.players||[]).join("-"),"owners "+key);
          expect(file.measurement.drawing===selected && file.measurement.panel===panel,"panel "+key);
          expect($("alternatives").value===selected,"selected "+key);
          const orders=window.nanoCutLoads.groups[trial.group].orders;
          for(const [who,order] of Object.entries(orders)) {
            expect(order[file.measurement.ranks[who]-1]===selected,"rank "+who+" "+key);
          }
          counts[panel]++;
          for(const tr of $("rows").rows){
            const id=tr.cells[0].textContent.replace("–","").replace(" ","").replace("−","-");
            const read=file.static?.cases[id];
            expect(Math.abs(Number(tr.cells[1].textContent)-trial.forecast[id])<.000501,"estimate row "+key);
            const measurement=tr.cells[2].textContent;
            expect(read?.valid?Math.abs(Number(measurement)-read.along_mdeg)<.000501:measurement==="—","load "+key);
            expect(read?read.passed===(tr.cells[3].textContent==="Pass"):tr.cells[3].textContent==="—","status "+key);
          }
        }
        return counts;
      } finally {
        URL.createObjectURL=save;
        HTMLAnchorElement.prototype.click=click;
      }
    }""")
    assert counts == dict(nominated=11, fresh=196, rejected=246), counts


def catalog(page, loads):
    with page.expect_download() as event:
        page.click("#save-results")
    item = event.value
    assert item.suggested_filename == "move42-all-cuts.csv"
    records = list(csv.DictReader(io.StringIO(item.path().read_text())))
    assert len(records) == 1656 and len({(r["drawing"], r["sign"]) for r in records}) == 1656

    def read(path):
        raw = Path(path).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == loads["sources"][path]
        return json.loads(raw)

    report = read("reports/all-cuts.json")
    ranks = read("reports/all-cuts-ranks.json")
    for row in records:
        name = row["drawing"]
        job = ranks["jobs"][name]
        label = report["results"][name]
        s = label["directions"][row["sign"]]
        assert row["panel"] == ("nominated" if job["nominated"] else "fresh")
        assert row["carbon_sha256"] == job["carbon_sha256"]
        assert int(row["mass_mDa"]) == label["mass_mDa"]
        assert float(row["spring_mdeg"]) == s["estimate_mdeg"]
        assert row["status_zero"] == label["zero"] and row["status_load"] == s["status"]
        assert int(row["valid"]) == s["valid"] and int(row["passed"]) == s["passed"]
        assert (
            int(row["returned"]) == s["returns"] and int(row["wheel_passes"]) == label["successes"]
        )
        if s["valid"]:
            assert float(row["twist_mdeg"]) == s["along_mdeg"]
            assert float(row["actual_pN_nm"]) == s["actual_pN_nm"]
        else:
            assert row["twist_mdeg"] == row["actual_pN_nm"] == ""
        for player in ("league", "springs", "prior", "base"):
            expected = ranks["ranks"][job["group"]][player]["order"]
            assert expected.index(name) + 1 == int(row["rank_" + player])

    def available():
        return page.locator("#alternatives").evaluate("(el)=>Array.from(el.options,o=>o.value)")

    for k, row in loads["groups"].items():
        page.select_option("#mass-group", k)
        for player, order in row["orders"].items():
            page.select_option("#ordering", player)
            assert order == available()
            assert page.input_value("#alternatives") == order[0]
        for level, num in enumerate(row["counts"]):
            action = page.locator(f'[data-score="{level}"]')
            if not num:
                assert not action.count()
                continue
            action.click()
            items = available()
            assert len(items) == num and all(
                report["results"][i]["successes"] == level for i in items
            )
            assert action.get_attribute("aria-pressed") == "true"
            page.click("#reset-score")
            assert len(available()) == sum(row["counts"])
        page.select_option("#ordering", "score")
        scores = [report["results"][n]["successes"] for n in available()]
        assert scores == sorted(scores, reverse=True)
    page.select_option("#mass-group", "three")
    page.select_option("#alternatives", "three-03-13-15")
    page.click("#try")
    assert "did not settle" in page.inner_text("#meaning")
    assert page.inner_text("#rows").count("No rest") == 8
    assert page.url.endswith("#cuts-3-13-15")
    page.click("#only")
    assert page.url.endswith("#cuts-2")
    assert page.inner_text("#passed") == "8 / 8" and page.inner_text("#weight") == "122,196.375"
    assert page.input_value("#source") == "custom" and page.input_value("#mass-group") == "one"
    assert page.input_value("#alternatives") == "one-02"
    assert "ranked it #4" in page.inner_text("#places")
    expected = download(page)
    assert expected["nominated_by"] == [] and expected["static"]["successes"] == 8
    page.reload()
    assert download(page) == expected
    print(
        "Checked all 207 wheels, score filters, four orders, 1,656 CSV rows and the unique 8/8 drawing",
        flush=True,
    )


def measured(page, data):
    masses = {
        "one": "122,196.375",
        "two": "122,098.271",
        "three": "122,000.167",
        "four": "121,998.151",
    }
    for player in ("springs", "league", "base", "unrounded"):
        page.select_option("#source", player)
        for group, mass in masses.items():
            page.click(f'[data-count="{group}"]')
            k = next(
                k
                for k, v in data["players"].items()
                if v["group"] == group and player in v["players"]
            )
            assert page.input_value("#alternatives") == k
            assert page.inner_text("#weight") == mass
            assert page.inner_text("#passed") == str(data["tests"][k]["successes"]) + " / 8"
    for name, trial in data["players"].items():
        page.select_option("#mass-group", trial["group"])
        page.select_option("#alternatives", name)
        page.click("#try")
        assert page.locator("#tokens button").all_inner_texts() == [str(x) for x in trial["paths"]]
        assert page.locator("#rows td.yes").count() == data["tests"][name]["successes"]
        if name == "one-15":
            assert "Unsolved" in page.inner_text("#rows")
            assert "did not converge" in page.inner_text("#meaning")
        if name == "four-04-07-14-15":
            assert "Stopped" in page.inner_text("#rows") and "Both" in page.inner_text("#rows")
            assert "no release" in page.inner_text("#explain")


def exercise(browser, root, software=False, exhaustive=True):
    loads = json.loads((root / "cut-loads.js").read_text().split(" = ", 1)[1][:-2])
    raw = (root / "chains.js").read_text()
    assert raw.startswith("window.nanoCuts = ") and raw.endswith(";\n")
    data = json.loads(raw.split(" = ", 1)[1][:-2])
    page = browser.new_page(
        offline=True, viewport=dict(width=1280, height=1010), reduced_motion="reduce"
    )
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda m: errors.append(m.text[:160]) if m.type == "error" else None)

    def offline(route):
        errors.append(route.request.url[:150])
        route.abort()

    page.route(re.compile(r"^https?://"), offline)
    if software:
        page.add_init_script("""{
            const get=HTMLCanvasElement.prototype.getContext;
            HTMLCanvasElement.prototype.getContext=function(type,...args){
              return type==="webgl2"?null:get.call(this,type,...args);
            };
        }""")
    try:
        page.goto((root / "index.html").as_uri())
        page.click('a[href="cuts.html"]')
        page.wait_for_selector("#scale[style]")
        assert page.evaluate("typeof window.nanoAlignment==='undefined'")
        assert page.input_value("#source") == "league"
        assert page.inner_text("#weight") == "121,998.151"
        assert page.inner_text("#difference") == "1.849 Da below budget"
        assert "10,095 atoms" in page.inner_text("#pose")
        widths(page)
        chosen = download(page)
        assert chosen["paths"] == [9, 10, 15, 19]
        assert chosen["sources"] == {**data["sources"], **loads["sources"]}
        assert chosen["cad_notice"].startswith("MIT License")
        assert "Tom Moore" in chosen["cad_notice"]
        assert chosen["static"] == data["tests"][page.input_value("#alternatives")]
        assert "league" in chosen["nominated_by"] and "prior" in chosen["nominated_by"]
        assert chosen["mass_mDa"] == 121998151
        page.click("#compare")
        assert "10,127 atoms" in page.inner_text("#pose")
        assert download(page) == chosen
        page.click("#compare")
        page.click("#spin")
        assert page.locator("#paths").is_hidden() and page.locator("#tools").is_visible()
        page.click("#home")
        face = snapshot(page)
        page.press("#gear", "ArrowRight")
        page.click("#closer")
        bent = snapshot(page)
        page.press("#gear", "Home")
        home = snapshot(page)
        moved, restored = check_gallery.pixel_difference(page, [face, bent, home])
        assert moved > 1 and restored < 0.06, (moved, restored)
        assert page.evaluate("!!document.querySelector('#gear canvas').getContext('webgl2')") == (
            not software
        )
        page.click("#plan")
        locked = page.locator('#paths [aria-disabled="true"]').first
        assert locked.is_disabled()
        locked.press("Space")
        assert "Restore" in page.inner_text("#action")
        assert page.inner_text("#weight") == "121,998.151"
        page.press('[data-path="19"]', "Space")
        assert "part of a larger cut" in page.inner_text("#meaning")
        assert page.locator("#save-drawing").is_disabled()
        assert page.input_value("#source") == "custom"
        page.click("#clear")
        baseline = download(page)
        assert baseline["follower_sha256"] == data["geometry"]
        assert baseline["driver"] == chosen["driver"]
        assert page.inner_text("#passed") == "8 / 8" and page.inner_text("#weight") == "122,294.479"
        for i, chain in enumerate(data["chains"]):
            page.select_option("#inspect", str(i))
            assert page.locator('#chain circle[fill="url(#orb-c)"]').count() == len(
                chain["original"]
            )
            assert (
                page.text_content("#numbers")
                == "H16 carbon indices " + ", ".join(map(str, chain["original"])) + "."
            )
        page.click('[data-path="15"]')
        assert page.url.endswith("#cuts-15")
        page.reload()
        assert page.inner_text("#weight") == "122,196.375"
        page.click("#tokens button")
        assert page.inner_text("#weight") == "122,294.479"
        measured(page, data)
        catalog(page, loads)
        if exhaustive:
            every_cut(page)
        assert not errors, errors[:4]
        print(
            "Checked all nominees, chain closeups, keyboard, camera, exports and",
            "453 combinations" if exhaustive else "the original drawing",
            "software" if software else "WebGL",
            flush=True,
        )
    finally:
        page.close()


def main():
    if not __debug__:
        raise RuntimeError("Use Python without -O for the browser checks")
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
            for fallback in (False, True):
                exercise(browser, root, fallback)
        finally:
            browser.close()


if __name__ == "__main__":
    main()
