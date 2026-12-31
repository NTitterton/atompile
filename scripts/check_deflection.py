"""Verify the two static poses, camera, forces and exports from an offline build."""

from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
import math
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


def packets(root):
    raw = (root / "shifts.js").read_bytes()
    frozen = (root / "prepared.js").read_bytes()
    assert raw.startswith(b"window.nanoBending = ") and raw.endswith(b";\n")
    assert frozen.startswith(b"window.nanoPrepared = ") and frozen.endswith(b";\n")
    probes = json.loads(raw.split(b" = ", 1)[1][:-2])
    forces = json.loads(frozen.split(b" = ", 1)[1][:-2])
    assert forces["shifts"] == hashlib.sha256(raw).hexdigest()
    assert len(probes["trials"]) == len(forces["rows"]) == 256
    assert probes["launches"] == hashlib.sha256((root / "launches.js").read_bytes()).hexdigest()
    return probes, forces


def vectors(raw):
    stream = io.BytesIO(base64.b64decode(raw, validate=True))
    while chunk := stream.read(1):
        v = struct.unpack("b", chunk)[0]
        if v == -128:
            v = struct.unpack("<h", stream.read(2))[0]
            assert abs(v) >= 128
        yield v / 10000


def check_csv(page, data, i):
    item = data["trials"][i]
    shape = data["shapes"][item["drawing"]]
    obs = item["observed"]
    with page.expect_download() as pending:
        page.click("#download")
    download = pending.value
    assert download.suggested_filename.startswith(f"contact-{i}-")
    raw = download.path().read_text()
    rows = list(csv.DictReader(io.StringIO(raw)))
    assert len(rows) == shape["atoms"]
    assert (
        hashlib.sha256(bytes(6 if r["element"] == "C" else 1 for r in rows)).hexdigest()
        == shape["elements"]
    )
    xyz = struct.iter_unpack("<3d", base64.b64decode(shape["xyz"], validate=True))
    shifts = iter(vectors(obs["shift"]))
    roles = set()
    peak = 0
    for j, ((x, y, z), r) in enumerate(zip(xyz, rows, strict=True)):
        driver = j < shape["driver"]
        role = "driver" if driver else "follower"
        roles.add(role)
        assert r["gear"] == role and int(r["contact"]) == i and r["element"] in ("C", "H")
        assert int(r["site"]) == (j if driver else j - shape["driver"])
        assert int(r["position"]) == item["position"] and float(r["time_ps"]) == item["time_ps"]
        assert all(item[k] == r[k] for k in ("direction", "source", "drawing", "alignment"))
        theta = item[role + "_rad"]
        c, s = math.cos(theta), math.sin(theta)
        origin = (0.0, 0.0, 0.0) if driver else data["axis_A"]
        delta = [next(shifts) for _ in range(3)]
        for k, t, a, b in zip("xyz", (x * c - y * s, y * c + x * s, z), origin, delta, strict=True):
            assert abs(float(r["reference_" + k + "_A"]) - t - a) < 1e-10
            assert float(r["d" + k + "_A"]) == b
        dist = math.hypot(*delta)
        assert abs(float(r["shift_A"]) - dist) < 5.1e-9
        if role == "follower" and r["element"] == "C":
            peak = max(peak, dist)
    assert roles == {"driver", "follower"} and next(shifts, None) is None
    assert abs(peak - obs["follower"]["max_carbon_A"]) < 0.000087
    return raw


def widths(page):
    for w in (1380, 1130, 990, 901, 900, 768, 630, 540, 414, 390, 383, 382, 375, 345, 320):
        page.set_viewport_size(dict(width=w, height=910))
        page.evaluate("()=>new Promise(ok=>requestAnimationFrame(()=>requestAnimationFrame(ok)))")
        problems = page.evaluate("""()=>{
          const all=[...document.querySelectorAll(
              'main,button,input,select,.bench,.settings,.underlay,#stage,#states,#compare,table,dd,#warning,.annotation,figcaption'
          )];
          const spill=all.filter(e=>e.clientWidth && e.scrollWidth>e.clientWidth+2)
                         .map(e=>[e.id||e.tagName,e.clientWidth,e.scrollWidth]);
          const rects=[...document.querySelectorAll("#stage button,#ruler,#atoms")].map(e=>e.getBoundingClientRect());
          for(const [j,r] of rects.entries()) for(const q of rects.slice(j+1)) {
             if(Math.min(r.right,q.right)>Math.max(r.left,q.left)+.01 &&
                Math.min(r.bottom,q.bottom)>Math.max(r.top,q.top)+.01) spill.push(["collision",j]);
          }
          return spill;
        }""")
        assert not problems and page.evaluate(
            "document.documentElement.scrollWidth===innerWidth"
        ), (w, problems)
    page.set_viewport_size(dict(width=1320, height=1020))


def all_contacts(page):
    # A synchronous visit to each selection can check the data without rendering
    # 256 intermediate frames. The separate visual checks exercise both renderers.
    counts = page.evaluate("""()=>{
      const $=id=>document.getElementById(id);
      const button=(k,v)=>document.querySelector('[data-'+k+'="'+v+'"]');
      const click=(k,v)=>{ const b=button(k,v); if(b.getAttribute("aria-pressed")!=="true") b.click(); };
      const set=(k,v,event)=>{ if($(k).value!==String(v)){
          $(k).value=v; $(k).dispatchEvent(new Event(event)); }};
      const val=(s,v)=>s==="—"? v===null : v!==null && Math.abs(Number(s.replace("−","-"))-v)<=.000501;
      const view=window.nanoView.Viewer.prototype, pose=view.pose;
      view.pose=function(p,...args){ window.staticView=this; pose.call(this,p,...args); };
      const data=window.nanoBending, contacts=window.nanoPrepared.rows;
      let pairs=0, points=0, count=0, eligible=0;
      for(const q of data.trials){
        set("source",q.source,"change");
        click("side",q.direction);
        click("phase",q.alignment);
        set("position",q.position,"input");
        click("target",q.drawing);
        const o=q.observed, b=contacts[q.id], v=window.staticView;
        const path=[q.source,q.position,q.direction,q.alignment,"first-peak"].join("/");
        if(!v || v.angles || !$("movie").href.endsWith("#"+path) ||
            !!o===$("metrics").hidden || !!o===$("legend").hidden ||
            !!o===$("download").hidden || !o===$("unavailable").hidden ||
            !!o===button("camera","section").disabled || !!o===button("state","held").disabled ||
            $("warning").hidden!==(b.support!==null)) throw Error("Wrong controls "+q.id);
        const col=q.drawing==="ring-94"?2:1;
        const readings=Array.from($("measures").rows,r=>r.cells[col].textContent);
        if(!val(readings[0],q.rigid_nN)||!val(readings[1],b.support)||!val(readings[2],o?.held_nN??null)
            ||!val(readings[3],o?.follower.max_carbon_A??null)
            ||!val(readings[4],o?.follower.rms_carbon_A??null)||!val(readings[5],o?.excess_eV??null))
          throw Error("Wrong measurements "+q.id);
        const part=data.shapes[q.drawing];
        if(v.atoms.length!==7*part.atoms || v.driverCount!==part.driver) throw Error("Different gear");
        if(o){
          click("state","separate");
          const before=v.atoms;
          click("state","held");
          const after=v.atoms;
          if(before===after || v.angles) throw Error("Stale view");
          const raw=atob(o.shift);
          let p=0;
          for(let i=0;i<before.length;i+=7){
            for(let k=0;k<3;k++){
               let x=raw.charCodeAt(p++);
               if(x===128) {
                 x=raw.charCodeAt(p)+raw.charCodeAt(p+1)*256;
                 p+=2;
                 if(x>32767)x-=65536;
               } else if(x>127)x-=256;
               if(!(Math.abs(after[i+k]-before[i+k]-x*.0001)<.000016))throw Error("Vector mismatch");
            }
            for(let k=3;k<7;k++) if(before[i+k]!==after[i+k]) throw Error("Color or radius changed");
          }
          if(p!==raw.length)throw Error("Extra vector");
          points+=part.atoms;
          count++;
        }
        if(b.support!==null)eligible++;
        pairs++;
      }
      return [pairs,points,count,eligible];
    }""")
    assert counts == [256, 3377412, 227, 238]


def picture(page):
    # Keep the keyboard focus outline and hover state outside the scene.
    page.focus("#position")
    page.mouse.move(2, 2)
    page.evaluate("()=>new Promise(ok=>requestAnimationFrame(()=>requestAnimationFrame(ok)))")
    return base64.b64encode(page.locator("#scene").screenshot()).decode()


def exercise(browser, root, software=False):
    data, forces = packets(root)
    page = browser.new_page(
        offline=True, viewport=dict(width=1360, height=1010), reduced_motion="reduce"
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
        page.click('a[href="deflection.html"]')
        page.wait_for_selector("#ruler[style]")
        assert page.evaluate("typeof window.nanoAlignment === 'undefined'")
        assert page.inner_text("#shift") == "1.389 Å"
        assert page.inner_text("#force") == "0.191 nN"
        assert page.inner_text("#frozen") == "0.137 nN"
        widths(page)
        first = check_csv(page, data, 95)
        page.click("[data-camera=section]")
        before = picture(page)
        assert page.inner_text("#atoms") == "37 atoms"
        page.click("[data-state=separate]")
        apart = picture(page)
        assert page.inner_text("#atoms") == "37 atoms"
        assert check_csv(page, data, 95) == first
        page.press("#scene", "ArrowLeft")
        page.click("#closer")
        turned = picture(page)
        assert all(v > 0.06 for v in check_gallery.pixel_difference(page, [before, apart, turned]))
        page.press("#scene", "Home")
        restored = check_gallery.pixel_difference(page, [apart, picture(page)])[0]
        assert restored < 0.06, restored
        page.click("[data-camera=pair]")
        page.click("[data-target=both-34-042]")
        assert page.inner_text("#shift") == "0.206 Å"
        check_csv(page, data, 94)
        page.click("#next")
        assert page.input_value("#position") == "12"
        page.click("#prev")
        page.click("[data-target=ring-94]")
        page.click("#movie")
        page.wait_for_selector("#ruler[style]")
        assert page.url.endswith("#both-34-042/11/cold_reverse/middle/first-peak")
        assert int(page.input_value("#sample")) == data["trials"][95]["frame"]
        assert page.evaluate("typeof window.nanoBending === 'undefined'")
        page.click("[data-error=minus]")
        assert page.locator("#hold").is_hidden()
        page.click("[data-phase=unloaded]")
        assert page.locator("#hold").is_visible()
        page.click("[data-phase=middle]")
        page.click("#hold")
        page.wait_for_selector("#ruler[style]")
        assert page.url.endswith("#both-34-042/11/cold_reverse/middle/both-34-042")
        assert page.inner_text("#shift") == "0.206 Å"
        page.click("[data-side=cold_forward]")
        page.press("#position", "Home")
        assert page.locator("#warning").is_visible()
        assert page.inner_text("#frozen") == "—" and page.inner_text("#shift") == "1.190 Å"
        assert forces["rows"][2]["support"] is None
        page.click("[data-phase=unloaded]")
        page.click("[data-side=cold_reverse]")
        assert page.locator("#unavailable").is_visible() and page.locator("#download").is_hidden()
        assert page.locator("[data-camera=section]").is_disabled()
        assert page.locator("[data-state=held]").is_disabled()
        assert page.locator("#prev").is_disabled()
        widths(page)
        all_contacts(page)
        picture(page)
        assert page.evaluate("!!window.staticView.gl") == (not software)
        assert not errors, errors[:4]
        print(
            "Verified 256 poses, 3,377,412 vectors, two CSV exports and the rigid replay link",
            "fallback" if software else "default",
            flush=True,
        )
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
            for fallback in (False, True):
                exercise(browser, root, fallback)
        finally:
            browser.close()


if __name__ == "__main__":
    main()
