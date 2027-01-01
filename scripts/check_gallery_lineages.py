"""Open the downloadable gallery offline. Check the recorded lineages and signed nominations in the browser."""

from __future__ import annotations

import base64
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


def screen(page):
    return page.evaluate("""()=>{
       const c=document.querySelector('#projection');
       const a=c.getContext('2d').getImageData(0,0,c.width,c.height).data;
       let count=0,s=0;
       for(let j=3;j<a.length;j+=4){if(a[j])count++;s=(s+j*a[j])%2147483647;}
       return [count,s];
    }""")


def exported(page, d, stock, start, arm, slot):
    parent = d["roots"][start]
    before = set(stock["old"])
    for path in parent["paths"]:
        before.update(stock["cut"][path])
    visits = parent["arms"][arm]
    route = []
    index = slot
    while index:
        v = visits[index - 1]
        route.append(v)
        index = v["parent"]
    route.reverse()
    for item in route:
        before.difference_update(item["fill"])
        before.update(item["cut"])
    key = route[-1]["id"] if route else parent["id"]
    row = d["shapes"][key]
    name = f"{start[5:]}-{arm}-{slot:03d}"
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
    assert obj["sources"] == d["sources"] and obj["geometry_sources"] == stock["sources"]
    assert obj["start"] == start and obj["step"] == len(route) and obj["arm"] == arm
    assert obj["carbon_sha256"] == key and obj["visit"] == slot
    assert obj["absent_carbon_sites"] == sorted(before)
    assert [x["carbon_sha256"] for x in obj["route"]] == [x["id"] for x in route]
    assert obj["follower_sha256"] == row["sha"] and obj["center_change_angstrom"] == row["drift"]
    assert obj["mass_mDa"] == 121998151
    assert obj["removed_h16"] == (route[-1]["cut"] if route else [])
    assert obj["restored_h16"] == (route[-1]["fill"] if route else [])
    trial = d["measured"].get(key)
    expected = trial["tests"] if trial else None
    assert obj["measurements"]["tests"] == expected
    assert (
        obj["measurements"]["signs"] == d["signs"]
        and obj["measurements"]["loaded_carbons_h16"] == stock["rim"]
    )
    assert obj["measurements"]["torque_pN_nm"] == 1070
    if row["k_A2"] is None:
        assert obj["measurements"]["spring_mdeg"] == [None] * 8
    elif expected and not d["sources"].get("synthetic"):
        assert np.allclose(
            obj["measurements"]["spring_mdeg"],
            [x["spring"] for x in expected],
            rtol=1e-13,
            atol=1e-12,
        )
    assert "Moore" in obj["attribution"] and obj["cad_notice"] == stock["cad_notice"]
    z, x, driver = shared.part(obj["driver"], driver=True)
    q, y, body = shared.part(obj["follower"])
    assert driver == d["driver"] == obj["driver_sha256"]
    assert body == row["sha"] and len(q) == stock["atoms"] and len(z) == 4518
    assert len(obj["follower"]["bond_index"]) == row["bonds"]
    lines = files["xyz"].decode().splitlines()
    assert name in lines[1] and "Moore" in lines[1] and "CC BY" in lines[1]
    assert int(lines[0]) == len(z) + len(q) == len(lines) - 2
    xyz = [line.split() for line in lines[2:]]
    assert [v[0] for v in xyz] == ["C" if n == 6 else "H" for n in np.concatenate([z, q])]
    assert np.array_equal(np.array([v[1:] for v in xyz], float), np.vstack([x, y]))
    return body


def verify_shapes(page):
    # Digest the exact typed arrays used by the export path. This verifies
    # even visits outside the seven visible nominations for each start.
    return page.evaluate("""async()=>{
      const d=window.nanoLineages, s=window.nanoSupports, api=window.nanoCarbon(s,window.nanoView,d.extra);
      const digest=async arrays=>{
        const blob=new Blob(arrays);
        const result=await crypto.subtle.digest("SHA-256",await blob.arrayBuffer());
        return Array.from(new Uint8Array(result),n=>n.toString(16).padStart(2,"0")).join("");
      };
      let count=0;
      const seen=new Set();
      for (const root of Object.values(d.roots)){
        const start=[...s.old,...root.paths.flatMap(k=>s.cut[k])].sort((a,b)=>a-b);
        for(const visits of Object.values(root.arms)){
          const sites=[start];
          for (let i=0;i<=visits.length;i++){
            const item=i===0?{id:root.id,cut:[],fill:[]}:visits[i-1];
            if(i){
              const absent=new Set(sites[item.parent]);
              for(const k of item.fill)if(!absent.delete(k))throw Error("Bad fill");
              for(const k of item.cut)absent.add(k);
              sites.push(Array.from(absent).sort((a,b)=>a-b));
              count++;
            }
            const p=api.lineage(sites[i],item.cut,item.fill);
            if((await digest([p.z,p.xyz,p.bonds]))!==d.shapes[item.id].sha)throw Error("Changed follower");
            if((await digest([BigInt64Array.from(sites[i],x=>BigInt(x))]))!==item.id)throw Error("Changed site set");
            seen.add(item.id);
          }
        }
      }
      return [count,seen.size];
    }""")


def after(page):
    page.evaluate("()=>new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(done)))")


def wire(page, d, stock, software):
    assert len(d["roots"]) == 4 and len(d["measured"]) >= 5
    assert page.evaluate("""()=>{const ids=Array.from(document.querySelectorAll('[id]'),n=>n.id);
        return new Set(ids).size===ids.length;}""")
    assert (
        page.locator("#directions tr").count() == 8 and page.locator("#players button").count() == 7
    )
    for w in (
        320,
        340,
        359,
        360,
        375,
        390,
        414,
        480,
        540,
        599,
        600,
        601,
        720,
        760,
        761,
        768,
        800,
        855,
        880,
        899,
        900,
        901,
        920,
        960,
        1024,
        1100,
        1101,
        1152,
        1256,
        1360,
        1600,
    ):
        page.set_viewport_size(dict(width=w, height=1000))
        assert page.evaluate("""()=>{
            const r=k=>document.querySelector(k).getBoundingClientRect();
            const x=r('#marks'),y=r('#scale'),a=r('#wheelName'),b=r('.optics');
            return document.documentElement.scrollWidth<=innerWidth &&
              x.left>=y.right && (a.right<=b.left || a.bottom<=b.top) &&
              [...document.querySelectorAll('button,select')].every(n=>n.clientHeight>=42);
        }"""), w
    page.set_viewport_size(dict(width=1300, height=1030))
    after(page)
    original = screen(page)
    assert original[0] > 0
    page.select_option("#marks", value="none")
    after(page)
    assert page.is_hidden("#projection")
    page.select_option("#marks", value="one")
    page.click("#first")
    after(page)
    assert screen(page)[0] > 0
    page.click("#last")
    after(page)
    assert screen(page)[0] > 0
    page.click("#home")
    page.select_option("#marks", value="since")
    after(page)
    assert screen(page) == original
    photo = check_image(page)
    page.click("#back")
    assert not page.is_disabled("#next")
    page.click("#next")
    page.locator("#seek").press("Home")
    assert page.is_disabled("#first") and page.is_disabled("#back")
    root = list(d["roots"])[0]
    exported(page, d, stock, root, "field", 0)
    page.locator("#seek").press("End")
    assert page.is_disabled("#next")
    page.click("#out")
    page.click("#wheel")
    page.locator("#wheel").press("ArrowLeft")
    assert photo != check_image(page)
    page.click("#home")
    if not software:
        assert verify_shapes(page) == [d["visits"], len(d["shapes"])]
    tried = set()
    for j, (start, g) in enumerate(d["roots"].items()):
        page.select_option("#root", start)
        for arm, rows in g["arms"].items():
            page.select_option("#arm", arm)
            assert page.locator("#target option").count() == len(rows)
            slot = len(rows)
            page.select_option("#target", str(slot))
            v = rows[-1]
            assert int(page.input_value("#seek")) == v["depth"]
            if not software or not j:
                exported(page, d, stock, start, arm, slot)
            page.click("#back")
            assert int(page.input_value("#seek")) == v["depth"] - 1
            if v["parent"] and not j:
                exported(page, d, stock, start, arm, v["parent"])
            page.click("#next")
            assert page.is_disabled("#next")
        for i, k in enumerate(
            ("field", "shuffle", "margin", "base", "supervised", "fixed", "league")
        ):
            page.locator("#players button").nth(i).click()
            arm = page.input_value("#arm")
            slot = int(page.input_value("#target"))
            assert [arm, slot] in g["tickets"][k]
            key = g["arms"][arm][slot - 1]["id"]
            score = sum(z["passed"] for z in d["measured"][key]["tests"])
            assert page.inner_text("#pass") == f"{score}/8 force tests passed"
            assert page.locator("#directions .hit").count() == score
            if key not in tried and not software:
                exported(page, d, stock, start, arm, slot)
            tried.add(key)
    assert len(tried) == len(d["measured"]) - 4
    page.goto(page.url.split("#")[0] + f"#{root[5:]}-shuffle-001")
    page.reload()
    page.wait_for_selector("#scale[style]")
    assert page.input_value("#root") == root and page.input_value("#arm") == "shuffle"
    assert int(page.input_value("#target")) == 1
    print(
        "canvas" if software else "WebGL",
        d["visits"],
        "visits",
        len(tried),
        "tested wheels",
        flush=True,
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
        assert page.evaluate("typeof window.nanoLineages==='undefined'")
        page.click('a[href="lineages.html"]')
        page.wait_for_selector("#scale[style]")
        stock = shared.doc(root)
        blob = (root / "lineages.js").read_bytes()
        assert blob.startswith(b"window.nanoLineages = ") and blob.endswith(b";\n")
        data = json.loads(blob[len(b"window.nanoLineages = ") : -2])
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
