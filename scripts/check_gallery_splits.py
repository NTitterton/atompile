"""Run the Split Paths gallery from an unpacked archive in two offline renderers."""

from __future__ import annotations

import io
import json
import re
import tempfile
import zipfile
from pathlib import Path

import numpy as np
from playwright.sync_api import sync_playwright

if __package__:
    from . import build_gallery
    from . import check_gallery_lineages as earlier
    from . import check_repair_pairs as shared
else:
    import build_gallery
    import check_gallery_lineages as earlier
    import check_repair_pairs as shared


def exported(page, d, results, stock, search, slot):
    parent = search["root"]
    before = set(d["parents"][parent]["absent"])
    i = slot
    route = []
    while i:
        item = search["rows"][i - 1]
        route.append(item)
        i = item[0]
    route.reverse()
    for item in route:
        before.difference_update(item[3])
        for chain in item[2]:
            before.update(chain)
    row = d["shapes"][route[-1][1] if route else d["parents"][parent]["index"]]
    key = row[0]
    formula = d["formulas"][row[5] + 1]
    name = "split-" + key[:12] if slot else parent
    files = {}
    for kind in ("json", "xyz"):
        with page.expect_download() as got:
            page.click("#" + kind)
        download = got.value
        assert download.suggested_filename == name + "." + kind
        files[kind] = download.path().read_bytes()
        download.delete()
    obj = json.loads(files["json"])
    assert obj["name"] == name

    assert obj["geometry_sources"] == d["sources"]
    assert obj["measurement_sources"] == results["sources"]
    assert obj["start"] == parent and obj["step"] == len(route)
    assert obj["search_carbon_loss"] == search["loss"]
    assert obj["carbon_sha256"] == key and obj["visit"] == slot
    assert obj["absent_carbon_sites"] == sorted(before)
    assert obj["start_absent_carbon_sites"] == d["parents"][parent]["absent"]
    assert [x["carbon_sha256"] for x in obj["route"]] == [d["shapes"][q[1]][0] for q in route]
    assert [x["remove"] for x in obj["route"]] == [q[2] for q in route]
    assert obj["follower_sha256"] == row[1] and obj["mass_mDa"] == formula[3]
    assert obj["removed_h16"] == ([k for path in route[-1][2] for k in path] if route else [])
    assert obj["restored_h16"] == (route[-1][3] if route else [])
    r = results["wheels"].get(name)
    assert obj["loads"] == (r["levels"] if r else None)
    assert obj["launches"] == (r["motion"] if r else None)
    assert obj["measured_name"] == (name if r else None)
    assert obj["model"]["k_A2"] == row[4]
    assert obj["model"]["signed_loads"] == d["tags"]
    if route:
        which = 4 if page.input_value("#source") == "parent" else 5
        assert abs(obj["model"]["margin_mdeg"] - route[-1][which] / d["scale"]) < 1e-10
    assert "Moore" in obj["attribution"] and obj["cad_notice"] == stock["cad_notice"]
    z, x, driver = shared.part(obj["driver"], driver=True)
    q, y, body = shared.part(obj["follower"])
    assert driver == d["driver"] == obj["driver_sha256"]
    assert body == row[1] and len(q) == sum(formula[:2]) and len(z) == 4518
    assert len(obj["follower"]["bond_index"]) == sum(formula[1:3])
    lines = files["xyz"].decode().splitlines()
    assert name in lines[1] and "Moore" in lines[1] and "CC BY" in lines[1]
    assert int(lines[0]) == len(z) + len(q) == len(lines) - 2
    xyz = [line.split() for line in lines[2:]]
    assert [v[0] for v in xyz] == ["C" if n == 6 else "H" for n in np.concatenate([z, q])]
    assert np.array_equal(np.array([v[1:] for v in xyz], float), np.vstack([x, y]))
    return body


def verify_shapes(page):
    """Compare browser atom and bond order for all visits, even duplicate drawings."""
    return page.evaluate("""async()=>{
      const d=window.nanoSplits, s=window.nanoSupports, api=window.nanoCarbon(s,window.nanoView,d.extra);
      const digest=async arrays=>{
        const blob=new Blob(arrays);
        const result=await crypto.subtle.digest("SHA-256",await blob.arrayBuffer());
        return Array.from(new Uint8Array(result),n=>n.toString(16).padStart(2,"0")).join("");
      };
      const checked=new Set();
      let seen=0;
      for(const group of d.branches){
        const root=d.parents[group.root];
        const sites=[root.absent];
        for(let i=0;i<=group.rows.length;i++){
          const [before,index,cuts,fill]=i?group.rows[i-1]:[null,root.index,[],[]];
          if(i){
            const gone=new Set(sites[before]);
            for(const k of fill)if(!gone.delete(k))throw Error("Missing site");
            for(const k of cuts.flat())if(gone.has(k))throw Error("Repeated site");else gone.add(k);
            sites.push([...gone].sort((a,b)=>a-b));
            seen++;
          }
          const [key,sha]=d.shapes[index];
          const wheel=i?api.split(sites[i],cuts,fill,group.loss):api.lineage(sites[i],[],[]);
          if(await digest([wheel.z,wheel.xyz,wheel.bonds])!==sha)throw Error("Changed follower");
          if(await digest([BigInt64Array.from(sites[i],n=>BigInt(n))])!==key)throw Error("Changed carbon sites");
          checked.add(key);
        }
      }
      let rejected=0;
      for (const args of [[[],[[1,2]],[3,4],2],[d.parents["grown-032"].absent,[],[],0],[[],[],[],4]]) {
        try{api.split(...args);}catch(e){rejected++;}
      }
      return [seen,checked.size,rejected];
    }""")


def wire(page, d, results, stock, software):
    if not software:
        assert verify_shapes(page) == [4760, 3868, 3]
    page.wait_for_selector("#scale[style]")
    assert page.locator("#directions tr").count() == 8 and page.locator(".weak").count() == 2
    assert page.locator("#players button").count() == 12
    assert page.locator("#dynamic").is_visible()
    assert page.inner_text("#velocities tr:first-child td:last-child") == "89.919 ×"
    assert page.inner_text("#velocities tr:last-child td:last-child") == "92.618"
    assert page.locator('#runs td[data-active="true"]').count() == 1
    assert "0.0000 and 38.3403" in page.inner_text("#workReadout")
    for width in (320, 390, 510, 768, 980, 1360):
        page.set_viewport_size({"width": width, "height": 920})
        earlier.after(page)
        assert page.evaluate("""()=>document.documentElement.scrollWidth<=innerWidth &&
        [...document.querySelectorAll('#dynamic select,#dynamic table,#velocities td')].every(n=>n.getBoundingClientRect().right<=innerWidth+1&&n.scrollWidth<=n.clientWidth+2)"""), (
            width
        )
        assert page.evaluate("""()=>{
            const header=document.querySelector('#runs tr').getBoundingClientRect();
            const grid=document.querySelector('.launchMatrix').getBoundingClientRect();
            const title=document.querySelector('.launchMatrix caption').getBoundingClientRect();
            return header.width>.97*grid.width && header.y>=title.bottom-1;
        }"""), width
    matrix = page.evaluate("""()=>{
      const e=id=>document.getElementById(id),all=[];
      for(let j=0;j<16;j++)for(let s=0;s<2;s++)for(let g=0;g<2;g++){
        e("launchPosition").value=String(j);e("launchSign").value=String(s);e("launchGrid").value=String(g);
        e("launchGrid").dispatchEvent(new Event("change"));
        all.push([j,s,g,[...e("velocities").querySelectorAll("td")].map(n=>n.textContent),
            e("runs").querySelector("[data-active=true]").dataset.index]);
      }
      return all;
    }""")
    assert len(matrix) == 64
    for j, s, h, series, idx in matrix:
        assert int(idx) == 16 * s + j
        expected = []
        for key in ("grown-032", results["selected"]):
            for v in results["wheels"][key]["motion"]["intervals"][s][j][h]:
                expected.append(f"{v[0] * 100:.3f}" + ("" if 0.9 <= v[0] <= 1.1 else " ×"))
        assert series == expected
    page.click("#recovered")
    assert page.is_hidden("#recovered") and page.input_value("#launchPosition") == "1"
    assert page.input_value("#launchSign") == "0"
    earlier.after(page)
    original = earlier.screen(page)
    assert original[0] > 0
    earlier.check_image(page)
    page.select_option("#root", "grown-032")
    page.select_option("#arm", "0")
    page.select_option("#target", "1")
    assert not page.is_disabled("#second")
    page.click("#second")
    assert page.get_attribute("#second", "aria-pressed") == "true"
    page.click("#last")
    earlier.after(page)
    assert earlier.screen(page) != original
    page.locator("#wheel").press("Home")
    page.select_option("#marks", "none")
    earlier.after(page)
    assert not page.locator("#projection").is_visible()
    page.select_option("#marks", "one")
    earlier.after(page)
    assert page.locator("#projection").is_visible()
    target = next(x for x in d["branches"] if x["root"] == "grown-032" and x["loss"] == 0)
    if not software:
        exported(page, d, results, stock, target, 1)
    page.click("#back")
    assert page.is_disabled("#back") and page.is_disabled("#first")
    if not software:
        exported(page, d, results, stock, target, 0)
    for control in ("low", "high", "middle"):
        page.click("#" + control)
        assert page.get_attribute("#" + control, "aria-pressed") == "true"
        if control != "middle":
            assert page.locator("#directions td:nth-child(2)").all_text_contents() == ["—"] * 8
    page.click("#next")
    page.select_option("#source", "reference")
    assert page.inner_text("#estimator") == "Reference" and page.input_value("#target") == "1"
    page.select_option("#source", "parent")
    page.select_option("#marks", "since")
    for width in (320, 350, 390, 620, 850, 960, 1120, 1280):
        page.set_viewport_size({"width": width, "height": 850})
        earlier.after(page)
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth"), width
        assert page.evaluate("""()=>[...document.querySelectorAll('button,select,table,#graph')].filter(n=>n.offsetWidth).every(n=>{
         const r=n.getBoundingClientRect();return r.x>=0 && r.right<=innerWidth+1;
        })"""), width
    tried = set()
    for method in ("parent", "initial", "reference"):
        page.select_option("#method", method)
        for i, search in enumerate(d["branches"]):
            visit, name = search["nominations"][method]
            page.locator("#players button").nth(i).click()
            assert page.input_value("#root") == search["root"]
            assert int(page.input_value("#arm")) == search["loss"]
            assert int(page.input_value("#target")) == visit
            assert page.locator("#target option").count() == len(search["rows"])
            assert page.input_value("#source") == (
                "reference" if method == "reference" else "parent"
            )
            x = results["wheels"][name]
            n = sum(v["passed"] for v in x["levels"]["middle"])
            assert page.locator('#directions td[data-ok="true"]').count() == n
            assert page.inner_text("#pass") == f"{n}/8 at 1,070 pN nm"
            assert page.locator("#dynamic").is_visible() == bool(x["motion"])
            if x["motion"]:
                assert page.locator('#runs td[data-ok="true"]').count() == x["motion"]["passing"]
            assert page.is_enabled("#low") == ("low" in x["levels"])
            if name not in tried and not software:
                exported(page, d, results, stock, search, visit)
            tried.add(name)
    assert len(tried) == 17
    page.goto(page.url.split("#")[0] + "#033-2-001")
    page.reload()
    page.wait_for_selector("#scale[style]")
    assert page.input_value("#root") == "grown-033" and page.input_value("#arm") == "2"
    assert int(page.input_value("#target")) == 1
    print(
        "Canvas" if software else "WebGL", d["visits"], "visits", len(tried), "nominees", flush=True
    )
    return original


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
        assert page.evaluate("typeof window.nanoSplits==='undefined'")
        page.click('a[href="splits.html"]')
        page.wait_for_selector("#scale[style]")
        stock = shared.doc(root)
        blob = (root / "splits.js").read_bytes()
        assert blob.startswith(b"window.nanoSplits = ") and blob.endswith(b";\n")
        data = json.loads(blob[len(b"window.nanoSplits = ") : -2])
        assert (
            page.evaluate("!!document.querySelector('#wheel canvas').getContext('webgl2')")
            != software
        )
        blob = (root / "split-results.js").read_bytes()
        prefix = b"window.nanoSplitGrades = "
        assert blob.startswith(prefix) and blob.endswith(b";\n")
        marks = wire(page, data, json.loads(blob[len(prefix) : -2]), stock, software)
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
