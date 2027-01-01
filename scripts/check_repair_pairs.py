"""Open the downloadable gallery offline. Check every repair export in the browser."""

from __future__ import annotations

import hashlib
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
else:
    import build_gallery

# Single-file downloads are checked separately on both renderer paths. This
# second test captures the strings given to Blob before a filesystem write.
EXPORTS = r"""
/* Exercise every choice through the ordinary controls. Capture the JSON and
   XYZ passed to Blob in memory so 1,280 temporary files never touch disk. */
async ([begin,end])=>{
  const require=(x,why)=>{if(!x) throw Error(why)};
  const $=id=>document.getElementById(id);
  const data=window.nanoSupports;
  const OldBlob=window.Blob, create=URL.createObjectURL, revoke=URL.revokeObjectURL;
  const oldClick=HTMLAnchorElement.prototype.click;
  let output, mime, filename;
  const capture=(side,format)=>{
    output=mime=filename=null;
    $("wheel"+side).querySelector('[data-type="'+format+'"]').click();
    require(output && filename && filename.endsWith("."+format),"missing export");
    require(mime===(format==="xyz" ? "text/plain" : "application/json"),"bad format");
    return output;
  };
  const physical=async obj=>{
    const nums=Uint8Array.from(obj.atomic_numbers), points=Float64Array.from(obj.positions_angstrom.flat());
    const bonds=Uint16Array.from(obj.bond_index.flat());
    require(points.length===3*nums.length && bonds.length%2===0,"shape");
    require(points.every(Number.isFinite) && nums.every(k=>k===1 || k===6),"element");
    const bytes=new Uint8Array(nums.length+points.byteLength+bonds.byteLength);
    bytes.set(nums);
    bytes.set(new Uint8Array(points.buffer),nums.length);
    bytes.set(new Uint8Array(bonds.buffer),nums.length+points.byteLength);
    const hash=await crypto.subtle.digest("SHA-256",bytes);
    return [...new Uint8Array(hash)].map(x=>x.toString(16).padStart(2,"0")).join("");
  };
  const results=[];
  const same=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
  try {
    window.Blob=class {
      constructor(parts,spec) {
        require(parts.length===1 && typeof parts[0]==="string","export body");
        output=parts[0];
        mime=spec.type;
      }
    };
    URL.createObjectURL=()=>"blob:null/offline-test";
    URL.revokeObjectURL=()=>{};
    HTMLAnchorElement.prototype.click=function(){filename=this.download};
    for(let pair=begin;pair<end;pair++) {
      $("pair").value=String(pair);
      $("pair").dispatchEvent(new Event("change"));
      require($("answer").hidden,"premature answers");
      require([...document.querySelectorAll(".choices small")].every(x=>x.textContent.startsWith("Site ")),"premature score");
      const pick=[pair%4,(pair+1)%4];
      pick.forEach((j,i)=>$("wheel"+i).querySelectorAll(".choices button")[j].click());
      $("submit").click();
      require(!$("answer").hidden && !$("loads").hidden,"missing answer");
      const players=[...$("players").rows];
      require(players.length===9 && players[0].classList.contains("active"),"missing players");
      const source=["league","supervised","fixed","native","ridge","gain","train-mean"];
      for(const [k,name] of source.entries()) {
        const actual=players[k+1];
        for(const i of [0,1]) {
          const code="ABCD"[data.players[name][2*pair+i]];
          require(actual.cells[i+1].querySelector("strong").textContent===code,"wrong player "+name);
        }
      }
      for(const i of [0,1]) {
        const q=data.layouts[pair*2+i], figure=$("wheel"+i);
        const values=q.margins.map(m=>Math.min(...m)), high=Math.max(...values);
        for(let j=0;j<4;j++) {
          const button=figure.querySelectorAll(".choices button")[j];
          button.click();
          require(button.getAttribute("aria-pressed")==="true","wrong choice");
          require(button.classList.contains("ideal")===(values[j]===high),"wrong best");
          const out=JSON.parse(capture(i,"json"));
          const name=q.id+"-site-"+q.menu[j];
          require(out.name===name && name+".json"===filename,"wrong name");
          require(out.question===q.id && same(out.cut,q.cut) && out.restore===q.menu[j],"wrong site");
          require(out.sources && same(out.sources,data.sources),"missing provenance");
          require(out.mass_mDa===121998151 && out.center_change_angstrom===q.drift[j],"mass or drift");
          require(out.cad_notice===data.cad_notice && out.data_license.endsWith("/by/4.0/"),"missing credit");
          require(same(out.restored_h16,data.fill[q.menu[j]]) && same(out.removed_h16,q.cut.flatMap(k=>data.cut[k])),"wrong atoms");
          const rating=out.spring;
          require(same(rating.margin_units,q.margins[j]) && rating.units_per_mdeg===data.scale,"wrong margins");
          require(same(rating.axes,data.axes) && rating.self_play_axis===data.axes[q.challenge[j]],"wrong diameter");
          require(rating.solved===!q.missing[j] && same(rating.twist_mdeg_by_axis,q.angles[j]),"wrong angles");
          require(same(rating.loaded_carbons_h16,data.rim),"wrong rim");
          const xyz=capture(i,"xyz").trimEnd().split("\n");
          require(name+".xyz"===filename && xyz.length===14615 && xyz[0]==="14613","wrong XYZ dimensions");
          require(xyz[1].startsWith(name+" | angstrom | driver first 4518") && xyz[1].includes("Tom Moore"),"wrong comment");
          let offset=2;
          for (const part of [out.driver,out.follower]) {
            const tags=part.atomic_numbers;
            for(let m=0;m<tags.length;m++) {
              const s=(tags[m]===1 ? "H " : "C ")+part.positions_angstrom[m].join(" ");
              require(s===xyz[offset++],"wrong XYZ row");
            }
          }
          require(offset===xyz.length,"bad XYZ count");
          const fixed=await physical(out.driver);
          const moving=await physical(out.follower);
          require(fixed===data.driver_sha256 && fixed===out.driver_sha256,"changed S8");
          require(moving===q.sha256[j] && moving===out.follower_sha256,"changed H16");
          results.push(moving);
        }
      }
    }
  } finally {
    window.Blob=OldBlob;
    URL.createObjectURL=create;
    URL.revokeObjectURL=revoke;
    HTMLAnchorElement.prototype.click=oldClick;
  }
  return results;
}
"""


def doc(root):
    blob = (root / "supports.js").read_bytes()
    a = b"window.nanoSupports = "
    receipt = json.loads((build_gallery.ROOT / "reports/gallery-pairs.json").read_bytes())
    assert hashlib.sha256(blob).hexdigest() == receipt["sha256"]
    assert blob.startswith(a) and blob.endswith(b";\n")
    return json.loads(blob[len(a) : -2])


def changed_at(page, selector):
    return page.locator(selector).evaluate(
        "n=>[n.offsetWidth,n.offsetHeight,n.scrollWidth,n.scrollHeight]"
    )


def raw_download(page, i, j, format_):
    section = page.locator(f"#wheel{i}")
    section.locator(".choices button").nth(j).click()
    with page.expect_download() as event:
        section.locator(f"[data-type={format_}]").click()
    download = event.value
    try:
        assert download.failure() is None
        return download.suggested_filename, Path(download.path()).read_bytes()
    finally:
        download.delete()


def part(x, *, driver=False):
    z = np.array(x["atomic_numbers"], "u1")
    xyz = np.asarray(x["positions_angstrom"], "<f8")
    bonds = np.asarray(x["bond_index"], "<u2")
    assert len(z) == len(xyz) and xyz.shape[1] == 3 and bonds.max() < len(z)
    # The unchanged S8 shaft includes 864 three-coordinate carbon sites.
    degree = np.bincount(bonds.ravel(), minlength=len(z))
    assert set(z.tolist()) == {1, 6}
    assert (degree[z == 1] == 1).all()
    carbon = degree[z == 6]
    assert ((carbon == 3) | (carbon == 4)).all()
    assert int((carbon == 3).sum()) == (864 if driver else 0)
    return z, xyz, hashlib.sha256(z.tobytes() + xyz.tobytes() + bonds.tobytes()).hexdigest()


def verify_download(page, d, pair, i, j, seen):
    r = d["layouts"][2 * pair + i]
    name = r["id"] + "-site-" + str(r["menu"][j])
    file, a = raw_download(page, i, j, "json")
    assert file == name + ".json"
    obj = json.loads(a)
    assert obj["cad_notice"] == d["cad_notice"] and obj["sources"] == d["sources"]
    assert obj["restore"] == r["menu"][j] and obj["cut"] == r["cut"]
    assert ("spring" in obj) == seen
    if seen:
        assert obj["spring"]["margin_units"] == r["margins"][j]
        assert obj["spring"]["twist_mdeg_by_axis"] == r["angles"][j]
    z1, x1, left = part(obj["driver"], driver=True)
    z2, x2, right = part(obj["follower"])
    assert len(z1) == 4518 and len(z2) == 10095
    assert left == d["driver_sha256"] == obj["driver_sha256"]
    assert right == r["sha256"][j] == obj["follower_sha256"]
    file, b = raw_download(page, i, j, "xyz")
    assert file == name + ".xyz"
    lines = b.decode().splitlines()
    assert len(lines) == 14615 and lines[0] == "14613"
    assert "Tom Moore" in lines[1] and "MIT License" in lines[1]
    assert lines[1].startswith(name + " | angstrom | driver first 4518")
    z = np.array([{"C": 6, "H": 1}[s.split()[0]] for s in lines[2:]])
    xyz = np.array([list(map(float, s.split()[1:])) for s in lines[2:]], "<f8")
    assert np.array_equal(z, np.r_[z1, z2])
    assert xyz.tobytes() == np.vstack([x1, x2]).tobytes()
    return hashlib.sha256(a + b).hexdigest()


def no_overflow(page):
    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
    for key in ("#lab", ".wheels", ".choices", ".loads", ".charts", ".compare"):
        obj = page.locator(key).first
        if obj.is_visible():
            w, _, size, _ = changed_at(page, key if key != ".choices" else "#wheel0 .choices")
            assert w + 1 >= size, (key, w, size)
    assert page.evaluate("""()=>[...document.querySelectorAll('button')].every(
        b=>!b.clientWidth || b.scrollWidth<=b.clientWidth+1)""")


def refresh(page):
    page.evaluate(
        "()=>new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(()=>requestAnimationFrame(r))))"
    )


def canvas(page, side):
    # Transparent canvases must not be blank, even with WebGL disabled.
    return page.locator(f"#wheel{side} .edits").evaluate(
        """c=>{const data=c.getContext('2d').getImageData(0,0,c.width,c.height).data
        let n=0,sx=0,sy=0
        for(let i=3;i<data.length;i+=4) if(data[i]) {
          n++
          sx+=((i-3)/4)%c.width
          sy+=Math.floor((i-3)/(c.width*4))
        } return [n,sx,sy]}"""
    )


def wire(page, d):
    assert page.locator("#pair option").count() == 80
    assert page.locator(".choices button").count() == 8
    assert page.is_hidden("#answer") and page.is_hidden("#weak") and page.is_hidden("#loads")
    assert page.is_disabled("#back") and not page.is_disabled("#forward")
    controls = page.locator("#axis button")
    for size in (
        320,
        350,
        360,
        375,
        390,
        410,
        411,
        460,
        540,
        680,
        681,
        720,
        768,
        800,
        850,
        855,
        900,
        901,
        960,
        1024,
        1100,
        1101,
        1200,
        1320,
        1600,
    ):
        page.set_viewport_size(dict(width=size, height=1040))
        no_overflow(page)
        if size in (320, 768, 1320):
            page.click("#submit")
            assert page.is_visible("#answer")
            no_overflow(page)
            page.click("#forward")
            assert page.is_hidden("#answer") and page.is_hidden("#loads")
    page.set_viewport_size(dict(width=1270, height=1000))
    page.select_option("#pair", value="32")
    refresh(page)
    origin = [canvas(page, i) for i in [0, 1]]
    assert all(x[0] > 200 for x in origin)
    page.press("#scene0", "ArrowRight")
    refresh(page)
    assert all(canvas(page, i) != origin[i] for i in [0, 1])
    page.press("#scene1", "Home")
    refresh(page)
    assert [canvas(page, i) for i in [0, 1]] == origin
    page.click("#local")
    refresh(page)
    assert page.get_attribute("#local", "aria-pressed") == "true"
    assert page.inner_text("#wheel0 .rule") == "2 Å"
    page.click("#xray")
    assert page.locator("canvas.edits:visible").count() == 0
    page.click("#home")
    page.click("#xray")
    refresh(page)
    assert [canvas(page, i) for i in [0, 1]] == origin
    page.click("#closer")
    page.click("#wider")
    refresh(page)
    assert page.inner_text("#wheel0 .rule") == "1 nm"
    page.click("#home")
    marks = [verify_download(page, d, 32, 1, 3, False)]
    page.locator("#wheel0 .choices button").nth(2).click()
    page.click("#submit")
    assert page.is_visible("#loads") and controls.count() == 5
    assert page.locator("#players tr").count() == 9
    for a in range(4):
        controls.nth(a + 1).click()
        assert page.locator(".rim:visible").count() == 2
        assert all(
            t == "Load " + str(a) + "–" + str(a + 4) for t in page.locator(".rim").all_inner_texts()
        )
        assert controls.nth(a + 1).get_attribute("aria-pressed") == "true"
    page.locator("#players button").nth(1).click()
    for i in (0, 1):
        idx = d["players"]["league"][64 + i]
        assert (
            page.locator(f"#wheel{i} .choices button").nth(idx).get_attribute("aria-pressed")
            == "true"
        )
    page.locator("#players button").first.click()
    for i, j in [(0, 2), (1, 3)]:
        assert (
            page.locator(f"#wheel{i} .choices button").nth(j).get_attribute("aria-pressed")
            == "true"
        )
    page.locator(".chart").nth(1).locator("tbody button").nth(0).click()
    assert page.locator("#wheel1 .choices button").first.get_attribute("aria-pressed") == "true"
    marks.append(verify_download(page, d, 32, 0, 2, True))
    page.select_option("#pair", value="79")
    assert page.is_disabled("#forward") and page.is_hidden("#answer")
    marks.append(verify_download(page, d, 79, 1, 1, False))
    page.click("#submit")
    marks.append(verify_download(page, d, 79, 1, 0, True))
    page.click("#back")
    page.select_option("#pair", value="32")
    assert page.is_visible("#answer")
    assert page.locator("#players tr").first.locator("strong").all_inner_texts() == ["C", "D"]
    page.click("#submit")
    assert page.input_value("#pair") == "33" and page.is_hidden("#answer")
    return marks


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
        page.set_default_timeout(12000)
        page.goto((root / "index.html").as_uri())
        assert page.evaluate("typeof window.nanoSupports==='undefined'")
        page.click('a[href="repairs.html"]')
        page.wait_for_selector("#wheel0 .rule[style]")
        d = doc(root)
        assert (
            page.evaluate("!!document.querySelector('#scene0 canvas').getContext('webgl2')")
            != software
        )
        marks = wire(page, d)
        print(
            "25 sizes, 2 wheels, 4 diameters, 8 downloads",
            "fallback" if software else "WebGL",
            flush=True,
        )
        if not software:
            page.reload()
            page.wait_for_selector("#wheel0 .rule[style]")
            page.set_viewport_size(dict(width=768, height=900))
            results = []
            for i in range(0, 80, 4):
                results.extend(page.evaluate(EXPORTS, [i, i + 4]))
                if len(results) % 128 == 0:
                    print(
                        "Verified", len(results), "of 640 pairs of XYZ and JSON exports", flush=True
                    )
            assert results == [h for row in d["layouts"] for h in row["sha256"]]
            assert len(results) == len(set(results)) == 640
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
