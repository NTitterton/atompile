"""Open the downloadable gallery offline. Check selected bridge drawings and every nomination in the browser."""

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


def exported(page, name, d, stock):
    row = d["entries"][name]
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
    assert obj["cut"] + obj["restore"] == row["paths"]
    assert obj["removed_h16"] == [n for j in obj["cut"] for n in stock["cut"][j]]
    assert obj["restored_h16"] == [n for j in obj["restore"] for n in stock["fill"][j]]
    assert obj["follower_sha256"] == row["sha256"]
    assert obj["carbon_sha256"] == row["carbon_sha256"]
    assert obj["center_change_angstrom"] == row["drift_A"]
    assert obj["mass_mDa"] == row["mass_mDa"]
    assert sorted(obj["methods"]) == sorted(
        k for k, v in d["ballots"][str(row["level"])].items() if v == name
    )
    scores = obj["measurements"]
    assert scores["signs"] == d["signs"] and scores["loaded_carbons_h16"] == stock["rim"]
    assert scores["torque_pN_nm"] == 1070 and scores["tests"] == row["tests"]
    assert scores["single_mdeg"] == row["single"] and scores["pair_mdeg"] == row["pair"]
    assert (
        scores["compliance_single"] == row["single_terms"]
        and scores["compliance_pair"] == row["pair_terms"]
    )
    assert scores["rest"] == row["zero"] and scores["parent_mdeg"] == d["parent"]
    assert scores["unit_scale"] == d["scale"]
    assert "Moore" in obj["attribution"] and obj["cad_notice"] == stock["cad_notice"]
    z, x, driver = shared.part(obj["driver"], driver=True)
    q, y, body = shared.part(obj["follower"])
    assert driver == d["driver"] == obj["driver_sha256"]
    assert body == row["sha256"] and len(q) == row["atoms"] and len(z) == 4518
    assert len(obj["follower"]["bond_index"]) == row["bonds"]
    lines = files["xyz"].decode().splitlines()
    assert name in lines[1] and "Moore" in lines[1] and "CC BY" in lines[1]
    assert int(lines[0]) == len(z) + len(q) == len(lines) - 2
    xyz = [line.split() for line in lines[2:]]
    assert [v[0] for v in xyz] == ["C" if n == 6 else "H" for n in np.concatenate([z, q])]
    assert np.array_equal(np.array([v[1:] for v in xyz], float), np.vstack([x, y]))
    return body


def screen(page):
    return page.evaluate("""()=>{
       const c=document.querySelector('#projection');
       const a=c.getContext('2d').getImageData(0,0,c.width,c.height).data;
       let count=0,s=0;
       for(let j=3;j<a.length;j+=4){if(a[j])count++;s=(s+j*a[j])%2147483647;}
       return [count,s];
    }""")


def wire(page, d, stock, software):
    assert len(d["entries"]) >= 3
    assert page.evaluate("""()=>{const ids=Array.from(document.querySelectorAll('[id]'),n=>n.id);
        return new Set(ids).size===ids.length;}""")
    assert page.locator("#directions button").count() == 8
    assert page.locator("#players button").count() == 10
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
            const x=r('.masses span'),y=r('#mass');
            return document.documentElement.scrollWidth<=innerWidth &&
              (x.right<=y.left+.01 || x.bottom<=y.top+.01) &&
              [...document.querySelectorAll('button,td,th,select')].every(b=>
                !b.clientWidth||b.scrollWidth<=b.clientWidth+1);
        }"""), w
    page.set_viewport_size(dict(width=1200, height=1120))
    shared.refresh(page)
    first = screen(page)
    assert first[0] > 200
    image = check_image(page)
    page.press("#wheel", "ArrowRight")
    shared.refresh(page)
    assert screen(page) != first and check_image(page) != image
    page.press("#wheel", "Home")
    shared.refresh(page)
    assert screen(page) == first
    for k in ("first", "last", "whole"):
        page.click("#" + k)
        shared.refresh(page)
        assert page.inner_text("#scale") == ("1 nm" if k == "whole" else "2 Å")
        assert page.get_attribute("#" + k, "aria-pressed") == "true"
    page.click("#marks")
    assert page.is_hidden("#projection")
    page.click("#marks")
    page.click("#focus")
    shared.refresh(page)
    assert page.is_visible("#projection") and screen(page) != first
    page.click("#home")
    shared.refresh(page)
    assert screen(page) == first
    page.click("#in")
    page.click("#out")
    page.locator("#players button").last.click()
    assert page.input_value("#method") == "pair-eight"
    page.select_option("#method", value="league")
    assert page.inner_text("#wheelName") == d["ballots"]["24"]["league"]
    seen = {}
    for j, k in enumerate((24, 20, 16)):
        page.locator("#mass button").nth(j).click()
        panel = d["ballots"][str(k)]
        assert len(panel) == 10
        for method, name in panel.items():
            page.select_option("#method", value=method)
            record = d["entries"][name]
            assert page.inner_text("#wheelName") == name
            n = sum(t["passed"] for t in record["tests"])
            assert page.inner_text("#outcome") == f"{n} of 8 passed"
            if name not in seen and (not software or name == panel["league"]):
                seen[name] = exported(page, name, d, stock)
            checks = page.evaluate("""()=>{
                const read=id=>document.getElementById(id);
                return Array.from(read('directions').querySelectorAll('button'),b=>{
                    b.click();
                    if(b.getAttribute('aria-pressed')!=='true') throw Error('direction');
                    return [b.innerText,read('chosen').textContent,
                        [...read('estimates').querySelectorAll('dd')].map(x=>x.textContent)];
                });
            }""")
            for i, (text, caption, values) in enumerate(checks):
                t = record["tests"][i]
                tag = d["signs"][i]
                label = tag[0] + "–" + tag[1] + " " + tag[2].replace("-", "−")
                assert label in caption and label in text
                assert ("Pass" in text) == t["passed"]
                for v, raw in zip(
                    (
                        d["parent"][i],
                        record["single"][i],
                        record["pair"][i],
                        t["spring"],
                        t["force"],
                    ),
                    values,
                    strict=True,
                ):
                    assert (
                        raw == "—" if v is None else abs(float(raw.replace(",", "")) - v) < 5.1e-5
                    )
    assert len(seen) == (3 if software else len(d["entries"]))
    assert len(set(seen.values())) == len(seen)
    print(
        "31 widths, 30 picks, 240 direction views, 2 PNGs,",
        len(seen),
        "JSON and XYZ pairs",
        flush=True,
    )
    return [seen[d["ballots"][str(k)]["league"]] for k in (24, 20, 16)]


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
        assert page.evaluate("typeof window.nanoBridges==='undefined'")
        page.click('a[href="bridges.html"]')
        page.wait_for_selector("#scale[style]")
        stock = shared.doc(root)
        blob = (root / "bridges.js").read_bytes()
        assert blob.startswith(b"window.nanoBridges = ") and blob.endswith(b";\n")
        data = json.loads(blob[len(b"window.nanoBridges = ") : -2])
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
