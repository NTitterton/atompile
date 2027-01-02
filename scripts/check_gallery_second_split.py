"""Run the Second Split gallery from an unpacked archive in two offline renderers."""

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
    from . import check_repair_pairs as shared
else:
    import build_gallery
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
    formula = d["formulas"][1 + d["losses"].index(row[5]) if slot else 0]
    name = "second-" + key[:12] if slot else parent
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
        value = route[-1][4]
        if value is None:
            assert obj["model"]["margin_mdeg"] is None
        else:
            assert abs(obj["model"]["margin_mdeg"] - value / d["scale"]) < 1e-10
    assert obj["ballot"] == results["cases"].get(name)
    assert obj["motion_candidate"] == results["selected"]
    assert set(obj["chosen_by"]) == {
        m for b in d["branches"] for m, (_, k) in b["nominations"].items() if k == name
    }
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
      const d=window.nanoSecond.board, s=window.nanoSupports, api=window.nanoCarbon(s,window.nanoView,d.extra);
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
          const wheel=i?api.descendant(sites[i],cuts,fill,group.loss):api.descendant(sites[i],[],[],-1);
          if(await digest([wheel.z,wheel.xyz,wheel.bonds])!==sha)throw Error("Changed follower");
          if(await digest([BigInt64Array.from(sites[i],n=>BigInt(n))])!==key)throw Error("Changed carbon sites");
          checked.add(key);
        }
      }
      let rejected=0;
      for (const args of [[[],[[1,2]],[3,4],2],[d.parents["split-e5fe5d9e31f1"].absent,[],[],0],[[],[],[],4]]) {
        try{api.descendant(...args);}catch(e){rejected++;}
      }
      return [seen,checked.size,rejected];
    }""")


def wire(p, d, results, stock, software):
    actual = verify_shapes(p)
    assert actual == [d["visits"], d["visits"] + 1, 3], actual
    results_seen = []
    selected = results["selected"]
    first = p.locator("#players button")
    assert first.count() == 18 and p.locator("#identified").text_content().startswith(selected)
    for group in d["branches"]:
        n = group["loss"]
        for method, (visit, design) in group["nominations"].items():
            button = p.locator(f'#players button[data-arm="{n}"][data-method="{method}"]')
            button.click()
            key = results["wheels"][design]["carbon_sha256"]
            assert button.get_attribute("aria-pressed") == "true"
            assert p.input_value("#source") == method and int(p.input_value("#target")) == visit
            passed = sum(t["passed"] for t in results["wheels"][design]["levels"]["middle"])
            assert p.locator("#pass").inner_text().startswith(f"{passed}/8")
            assert p.locator("#directions tr").count() == 8
            assert p.locator("#dynamic").is_visible() == (design == selected)
            assert p.locator("#beliefs").is_visible() == (design in results["cases"])
            assert set(
                p.locator('#players [aria-pressed="true"]').evaluate_all(
                    "b=>b.map(x=>x.dataset.key)"
                )
            ) == {key}
        for name in group["candidates"]:
            entry = results["cases"][name]
            p.select_option("#short", name)
            assert int(p.input_value("#target")) == entry["visit"]
            assert p.locator("#probRows tr").count() == 9
            positions = [entry["orders"][k] for k in ("base", "supervised", "fixed", "league")]
            assert (
                list(map(int, p.locator("#probRows tr:last-child td").all_inner_texts()))
                == positions
            )
            assert p.locator("#probRows td.lowest").count() >= 4
            measured = name in results["wheels"]
            assert (p.locator("#pass").inner_text() == "No force test") == (not measured)
        p.select_option("#source", "league")
        address, design = group["nominations"]["league"]
        results_seen.append(exported(p, d, results, stock, group, address))
        p.eval_on_selector("#seek", "el=>{el.value='0';el.dispatchEvent(new Event('input'))}")
        assert p.is_disabled("#back") and p.locator("#dynamic").is_visible()
        if n == 7:
            results_seen.append(exported(p, d, results, stock, group, 0))
        p.click("#next")
        assert p.is_enabled("#second")
        p.click("#second")
        p.select_option("#marks", "one")
        assert p.get_attribute("#second", "aria-pressed") == "true"
        p.click("#home")
        p.select_option("#marks", "since")
    p.click("#proceed")
    assert p.locator("#identified").inner_text().lower().startswith(selected)
    assert p.locator("#runs td").count() == 32
    p.select_option("#launchGrid", "0")
    p.select_option("#launchSign", "1")
    p.select_option("#launchPosition", "15")
    assert "15 reverse" in p.locator("#driveDetail").inner_text()
    listed = p.locator("#velocities tr:nth-child(2) td").all_inner_texts()
    steps = results["wheels"][selected]["motion"]["intervals"][1][15][0]
    assert all(
        abs(float(label.split()[0]) - 100 * v[0]) <= 0.000501
        for label, v in zip(listed, steps, strict=True)
    )
    with p.expect_download() as got:
        p.click("#png")
    download = got.value
    assert download.suggested_filename == selected + ".png"
    content = download.path().read_bytes()
    assert content.startswith(b"\x89PNG") and len(content) > 12000
    download.delete()
    for width in (1410, 1024, 968, 768, 390, 320):
        p.set_viewport_size(dict(width=width, height=1100))
        p.evaluate("()=>new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)))")
        assert p.evaluate("document.documentElement.scrollWidth <= innerWidth")
        assert p.evaluate("""()=>!Array.from(document.querySelectorAll("button,#directions td,#probRows td,#players th"))
            .some(n=>n.clientWidth>3&&n.scrollWidth>n.clientWidth+1)""")
    active = next(
        b for b in d["branches"] if any(k == selected for _, k in b["nominations"].values())
    )
    p.goto(p.url.split("#")[0] + "#" + str(active["loss"]) + "-league-0")
    p.reload()
    p.wait_for_selector("#scale[style]")
    assert (
        p.is_disabled("#back")
        and p.input_value("#source") == "league"
        and int(p.input_value("#arm")) == active["loss"]
    )
    print(
        "software" if software else "webgl",
        actual,
        len(results["cases"]),
        results_seen[0],
        flush=True,
    )
    return results_seen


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
        assert page.evaluate("typeof window.nanoSecond==='undefined'")
        page.click('a[href="second-split.html"]')
        page.wait_for_selector("#scale[style]")
        stock = shared.doc(root)
        blob = (root / "second-records.js").read_bytes()
        assert blob.startswith(b"window.nanoSecond = ") and blob.endswith(b";\n")
        data = json.loads(blob[len(b"window.nanoSecond = ") : -2])
        assert (
            page.evaluate("!!document.querySelector('#wheel canvas').getContext('webgl2')")
            != software
        )
        assert "fixture" not in data and not data["grades"].get("synthetic")
        marks = wire(page, data["board"], data["grades"], stock, software)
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
