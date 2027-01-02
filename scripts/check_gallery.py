"""Optional browser checks for the standalone gallery. Use with Playwright and Chromium."""

from __future__ import annotations

import base64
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
    from . import build_gallery
else:
    import build_gallery


def decode(raw, fmt):
    return [row[0] for row in struct.iter_unpack("<" + fmt, base64.b64decode(raw, validate=True))]


def check_download(raw, key, data, xyz, numbers, film):
    shape = data["designs"][key]
    parts = (data["driver"], shape["follower"])
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        assert z.testzip() is None
        assert sorted(z.namelist()) == ["NOTICE.txt", "assembly.xyz", "bonds.tsv", "machine.json"]
        assert data["notice"] in z.read("NOTICE.txt").decode()
        info = json.loads(z.read("machine.json"))
        assert info["id"] == key and info["pose"] == data["pose"]
        extra = data["repairs"]
        own = extra if key in extra["designs"] else data
        assert info["sources"] == own["sources"]
        if key in film["designs"]:
            export = info["rigid_motion"]
            for k, v in film["designs"][key].items():
                assert export[k] == v
            pins = extra["motion"] if own is extra else film
            assert all(export[k] == v for k, v in pins.items() if k != "designs")
            assert export["trace_step_fs"] == 1.25
        else:
            assert "rigid_motion" not in info
        for field, value in shape.items():
            if field != "follower":
                assert info[field] == value
        atom_rows = z.read("assembly.xyz").decode().splitlines()
        bond_rows = z.read("bonds.tsv").decode().splitlines()
        n = sum(p["atoms"] for p in parts)
        assert int(atom_rows[0]) == len(atom_rows) - 2 == n
        assert bond_rows[0] == "i\tj" and len(bond_rows) == 1 + sum(p["edges"] for p in parts)
        i = j = 0
        for part in parts:
            offset = i
            for idx in decode(part["indices"], "H"):
                sym, *point = atom_rows[2 + i].split()
                assert sym == {1: "H", 6: "C"}[numbers[idx]]
                assert [float(x) for x in point] == xyz[3 * idx : 3 * idx + 3]
                i += 1
            bonds = decode(part["bonds"], "H")
            for a, b in zip(bonds[::2], bonds[1::2], strict=True):
                assert bond_rows[1 + j] == f"{a + offset}\t{b + offset}"
                j += 1


def geometry(page, data, film):
    xyz = decode(data["xyz"], "d")
    z = decode(data["z"], "B")
    page.locator("#intro .primary").click()
    page.locator("#drawing").wait_for(state="visible")
    assert page.locator("#drawing option").count() == len(data["designs"])
    for key in sorted(data["designs"]):
        page.select_option("#drawing", key)
        assert page.locator("#atoms").inner_text().replace(",", "") == str(
            data["driver"]["atoms"] + data["designs"][key]["follower"]["atoms"]
        )
        with page.expect_download() as request:
            page.locator("#download").click()
        download = request.value
        assert download.suggested_filename == f"nanollm-{key}.zip"
        check_download(download.path().read_bytes(), key, data, xyz, z, film)
        download.delete()
    print("Recovered all atoms and bonds from", len(data["designs"]), "ZIP downloads", flush=True)


def grading(page, data):
    locator = page.locator("#subject")
    starts = 0
    labels = 0
    for key, design in data["designs"].items():
        if not design["static"]:
            assert not locator.locator(f'option[value="{key}"]').count()
            continue
        locator.select_option(key)
        for trial in design["static"]:
            selector = f'button[data-load="{trial["nominal_pN_nm"]}"]'
            page.locator(selector).click()
            assert page.locator(selector).get_attribute("aria-pressed") == "true"
            assert page.locator("#forces .pass").count() == trial["successes"]
            assert page.locator("#forces i").count() == sum(
                r["valid"] for r in trial["cases"].values()
            )
            values = page.locator("#forces .measure").all_text_contents()
            for shown, case in zip(values, trial["cases"].values(), strict=True):
                if case["valid"]:
                    assert math.isclose(float(shown), case["along_mdeg"], abs_tol=0.005)
                else:
                    assert shown == "—"
                labels += 1
            starts += 1
    assert starts == 49 and labels == 392
    locator.select_option("ring-92")
    page.locator('[data-load="1070"]').click()
    page.locator("#lightest").click()
    assert locator.input_value() == "free-92"
    page.locator("#subject-link").click()
    page.wait_for_function(
        "location.hash === '#gear-free-92' && document.querySelector('#drawing').value === 'free-92'"
    )
    assert page.locator("#inspector").is_visible()
    for idx, hits in enumerate(([42, 86, 175], [267, 196, 245], [501, 504, 491])):
        page.select_option("#task", index=idx)
        assert [int(k.split()[0]) for k in page.locator("#bars span").all_text_contents()] == hits
    print("Checked", labels, "static grades on", starts, "panels and all model tasks", flush=True)


def trades(page, data, film):
    """Locate every edit from its own XYZ indices and compare the control in both modes."""
    parent = "both-34"
    designs = data["designs"]
    numbers = decode(data["z"], "B")
    xyz = decode(data["xyz"], "d")
    frames = set()
    for move, expected in (("042", 6), ("123", 8), ("163", 6)):
        key = parent + "-" + move
        selector = page.locator(f'[data-exchange="{key}"]')
        selector.click()
        assert selector.get_attribute("aria-pressed") == "true"
        assert page.locator("#move-label").text_content() == f"Move {int(move)}"
        assert page.locator("#open-repair").get_attribute("href") == f"#gear-{key}"
        rows = page.locator("#repair-results tr")
        for i, k in enumerate((parent, key)):
            v = film["designs"][k]
            assert designs[k]["mass_mDa"] == 122294479
            labels = [
                f"{designs[k]['static'][0]['successes']} / 8",
                f"{v['speed']} / 64",
                f"{v['torque']} / 64",
            ]
            assert [rows.nth(j).locator("td").nth(i).text_content() for j in range(3)] == labels
        record = designs[key]["edit"]
        assert record["parent"] == parent
        sites = {k: decode(designs[k]["follower"]["indices"], "H") for k in [key, parent]}
        chart = page.locator("#cut-map")
        for field, source, other, channel in [
            ("removed", parent, key, 0),
            ("restored", key, parent, 2),
        ]:
            panel = page.locator("#" + field)
            names = ", ".join(str(v["carbon"]) for v in record[field])
            assert names in panel.get_attribute("aria-label")
            assert names in page.locator("#site-list").text_content()
            edited = {sites[source][x["index"]] for x in record[field]}
            assert len(edited) == len(record[field]) == expected
            assert edited == {i for i in set(sites[source]) - set(sites[other]) if numbers[i] == 6}
            x = sum(xyz[i * 3] for i in edited) / expected - data["pose"]["span_A"]
            y = sum(xyz[i * 3 + 1] for i in edited) / expected
            hits = chart.evaluate(
                """(el,[x,y,k])=>{
              const X=Math.round(el.width*(.5+x/113)),Y=Math.round(el.height*(.5-y/113));
              const p=el.getContext('2d').getImageData(X-25,Y-25,50,50).data;
              let n=0;
              for(let i=0;i<p.length;i+=4) if(p[i+k]-p[i+2-k]>80) n++;
              return n;
            }""",
                [x, y, channel],
            )
            assert hits > 200
        frames.add(chart.evaluate("el=>el.toDataURL()"))
    assert len(frames) == 3
    page.locator("#open-repair").click()
    page.wait_for_function("document.querySelector('#drawing').value==='both-34-163'")
    page.locator("#inspect-result").click()
    assert page.locator("#subject").input_value() == "both-34-163"
    assert page.locator("#forces .pass").count() == 6
    assert page.locator('[data-load="1265"]').is_disabled()
    page.locator(".back").click()
    page.locator("#intro").wait_for(state="visible")
    print("Matched the three edits, carbon sites and results", flush=True)


def controls(page, software):
    page.wait_for_selector("#bar-length[style]")
    for width in (320, 375, 540, 541, 640, 800, 801, 1024, 1366, 1700):
        page.set_viewport_size({"width": width, "height": 850})
        assert page.evaluate("document.documentElement.scrollWidth===innerWidth"), width
    page.set_viewport_size({"width": 1120, "height": 840})
    page.locator('[data-section="fork.000"]').click()
    page.wait_for_function("document.querySelector('#drawing').value==='fork.000'")
    assert page.locator('[data-view="slice"]').get_attribute("aria-pressed") == "true"
    page.locator("#prev").click()
    assert page.locator("#drawing").input_value() == "vault.000"
    page.locator("#next").click()
    page.locator("#next").click()
    assert page.locator("#drawing").input_value() == "free-92"
    frames = set()
    screen = page.locator("#viewport canvas")
    for mode in ("slice", "face", "teeth", "pair"):
        page.locator(f'[data-view="{mode}"]').click()
        frames.add(screen.screenshot())
    assert len(frames) == 4 and min(map(len, frames)) > 4500
    page.locator("#elements").check()
    assert "hydrogen" in page.locator("#legend").inner_text()
    assert screen.screenshot() not in frames
    label = page.locator("#bar-length")
    last = label.get_attribute("style")
    page.locator("#zoom-in").click()
    page.wait_for_function(
        "saved => document.querySelector('#bar-length').getAttribute('style')!==saved", arg=last
    )
    page.locator("#reset-view").click()
    page.wait_for_function(
        "saved => document.querySelector('#bar-length').getAttribute('style')===saved", arg=last
    )
    # Compare the exact camera inputs. GPU compositing can round individual channels
    # differently on repeated draws. Check the rendered pixels separately.
    page.evaluate("""() => {
      const api=window.nanoView.Viewer.prototype, redraw=api.redraw;
      api.redraw=function(...args) {
        window.cameraState=[this.turn,this.tilt,this.zoom,this.view,!!this.gl];
        return redraw.apply(this,args);
      };
    }""")
    page.locator("#reset-view").click()
    field = page.locator("#viewport")

    def snapshot():
        page.evaluate(
            "() => new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(()=>r())))"
        )
        return page.evaluate("window.cameraState"), base64.b64encode(screen.screenshot()).decode()

    field.focus()
    first, start = snapshot()
    field.press("ArrowRight")
    after, turned = snapshot()
    field.press("Home")
    last, restored = snapshot()
    assert first == last and first[1:] == after[1:] and math.isclose(after[0] - first[0], 0.12)
    assert first[-1] == (not software)
    changed, error = pixel_difference(page, [start, turned, restored])
    print("Mean absolute channel change for turn and reset", changed, error, flush=True)
    assert changed > 1 and error < 0.01
    page.locator(".back").click()
    page.locator("#intro").wait_for(state="visible")


def pixel_difference(page, shots):
    return page.evaluate(
        """async shots => {
      const pixels=await Promise.all(shots.map(async encoded => {
        const im=new Image();
        im.src="data:image/png;base64,"+encoded;
        await im.decode();
        const c=document.createElement("canvas");
        c.width=im.width; c.height=im.height;
        const ctx=c.getContext("2d");
        ctx.drawImage(im,0,0);
        return ctx.getImageData(0,0,c.width,c.height).data;
      }));
      const reference=pixels[0];
      return pixels.slice(1).map(p=>{
        if(p.length!==reference.length) throw Error("Changed dimensions");
        let delta=0;
        for(let i=0;i<p.length;i++) delta+=Math.abs(p[i]-reference[i]);
        return delta/p.length;
      });
    }""",
        shots,
    )


def motion(page, data, film, software):
    """Check both measured starts and compare independent, pre-rotated placements."""
    page.goto(page.url.split("#")[0] + "#gear-free-92")
    page.locator("#motion").wait_for(state="visible")
    page.locator("#protocol summary").click()
    page.evaluate("""() => {
      const v=window.nanoView.Viewer.prototype, set=v.pose;
      v.pose=function(sample,...rest) {
        window.replaying=this;
        window.sample=sample;
        return set.call(this,sample,...rest);
      };
    }""")
    for width in (320, 375, 540, 660, 801, 960, 1200, 1500):
        page.set_viewport_size({"width": width, "height": 920})
        assert page.evaluate("document.documentElement.scrollWidth===innerWidth"), width
    page.set_viewport_size({"width": 1190, "height": 980})
    tested = 0
    for key in data["designs"]:
        page.select_option("#drawing", key)
        if key not in film["designs"]:
            assert page.locator("#motion").is_hidden()
            assert page.evaluate("window.sample") is None
            continue
        assert page.locator("#motion").is_visible()
        spec = film["designs"][key]
        assert spec["torque"] + spec["speed"] == spec["passing"]
        assert page.locator("#passes").inner_text() == f"{spec['passing']} of 128 starts pass."
        for label, trial in spec["trials"].items():
            control = page.locator(f'[data-start="{label}"]')
            control.click()
            assert control.get_attribute("aria-pressed") == "true"
            passed = trial["passed_5fs"] and trial["passed_1_25fs"]
            assert page.locator("#drive-grade").inner_text() == (
                "This start passes." if passed else "This start fails."
            )
            samples = trial["samples"]
            if not samples:
                assert page.locator("#play").is_disabled()
                assert page.evaluate("window.sample") is None
                continue
            verdict = page.locator("#example-grade").text_content()
            if "settled" in trial["failures_5fs"] + trial["failures_1_25fs"]:
                assert "90–110%" in verdict
            detail = page.locator("#example-results").text_content()
            for key_name, unit in (
                ("mean_torque_pN_nm", "pN nm"),
                ("supply_eV", "eV"),
                ("peak_nN", "nN"),
            ):
                assert f"{trial[key_name]:,.2f} {unit}" in detail
            assert page.evaluate("window.sample") == samples[0]
            assert int(page.locator("#frame").get_attribute("max")) == len(samples) - 1
            page.locator("#frame").press("End")
            assert page.evaluate("window.sample") == samples[-1]
            assert f"{samples[-1][3]:,.2f} eV" in page.locator("#travel").inner_text()
            page.locator("#home-pose").click()
            assert page.evaluate("window.sample") is None
            tested += 1
    assert tested == 50
    page.select_option("#drawing", "free-92")
    page.locator("#protocol summary").click()
    page.locator('[data-view="pair"]').click()
    page.locator("#elements").uncheck()
    page.locator("#reset-view").click()
    page.locator('[data-start="cold_forward"]').click()
    page.locator("#play").click()
    page.wait_for_function('document.querySelector("#frame").valueAsNumber>2')
    page.locator("#play").click()
    assert page.locator("#control-name").inner_text() == "Play"
    page.locator("#frame").press("End")
    assert page.locator("#control-name").inner_text() == "Replay"
    page.locator("#frame").press("ArrowLeft")
    page.locator("#play").click()
    page.wait_for_function('document.querySelector("#control-name").textContent==="Replay"')

    def shot():
        page.evaluate(
            "() => new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(()=>r())))"
        )
        return base64.b64encode(page.locator("#viewport canvas").screenshot()).decode()

    page.locator("#home-pose").click()
    ref = shot()
    for camera in ("pair", "slice"):
        page.locator(f'[data-view="{camera}"]').click()
        page.locator("#frame").evaluate("""bar=>{
          bar.value="187";
          bar.dispatchEvent(new Event("input",{bubbles:true}));
        }""")
        sample = film["designs"]["free-92"]["trials"]["cold_forward"]["samples"][187]
        assert page.evaluate("window.sample") == sample
        observed = shot()
        # Rotate the binary64 coordinates on the CPU in row order. This bypasses
        # both renderer rotation paths, checks handedness and preserves seating.
        page.evaluate(
            """(s) => {
          const v=window.replaying,g=window.nanoGallery,d=window.nanoView;
          const points=new Float32Array(v.atoms);
          let j=0;
          for (const input of [true,false]) {
            if (input && v.view==="slice") continue;
            const rows=d.ids(input ? g.driver : g.designs[v.key].follower);
            const pivot=input?0:g.pose.span_A;
            const angle=s[input?1:2];
            for (const i of rows) {
              if (v.view==="slice" && Math.abs(d.xyz[i*3+2]-g.pose.axial_A)>3.5) continue;
              const x=d.xyz[3*i]-pivot, y=d.xyz[3*i+1];
              points[j]=pivot+Math.cos(angle)*x-Math.sin(angle)*y;
              points[j+1]=Math.sin(angle)*x+Math.cos(angle)*y;
              j+=7;
            }
          }
          if (j!==points.length) throw Error("Wrong visible atoms");
          v.atoms=points;
          v.pose(null);
        }""",
            sample,
        )
        (error,) = pixel_difference(page, [observed, shot()])
        assert error < 0.20, (camera, error)
        if camera == "pair":
            (delta,) = pixel_difference(page, [ref, observed])
            assert delta > 1
        print(camera, "rotation discrepancy", error, flush=True)
        page.locator("#drawing").select_option("free-94")
        page.locator("#drawing").select_option("free-92")
        assert page.evaluate("window.sample") is None
    assert page.evaluate("!!window.replaying.gl") == (not software)
    page.locator(".back").click()
    print("Replayed", tested, "stored launches", flush=True)


def exercises(page, root):
    """Follow the actual installed links with no network, then make a choice on each."""
    for key in (
        "cut-walk",
        "cut-walk-measured",
        "first-miss",
        "first-miss-measured",
        "models",
        "guess-torque",
        "six-orders",
    ):
        page.goto((root / "index.html").as_uri() + "#benchmark")
        link = page.locator(f'nav.trials a[href="examples/benchmark/{key}.html"]')
        link.click()
        page.wait_for_url(re.compile(rf"/{key}[.]html(?:#.*)?$"))
        if key == "cut-walk":
            assert page.locator("#start").input_value() == "four-02-05-10-19"
            page.locator('[data-gear="four-02-10-18-19"]').click()
            page.locator("#test").click()
            assert page.locator("#best").inner_text() == "Best 6/8"
        elif key == "cut-walk-measured":
            assert page.locator("#start").input_value() == "four-02-05-10-19"
            assert page.locator("#best").inner_text() == "Best 2/8"
            page.locator('[data-gear="four-02-10-11-19"]').click()
            page.locator("#test").click()
            assert page.locator("#best").inner_text() == "Best 6/8"
        elif key.startswith("first-miss"):
            page.select_option("#wheel", "1")
            page.select_option("#preset", "league")
            page.click("#differ")
            assert page.locator("#wheel").input_value() == "51"
            answers = page.evaluate(
                "() => Boolean(JSON.parse(document.querySelector('#source').textContent).answers)"
            )
            assert answers == key.endswith("-measured")
        elif key == "models":
            page.click("#clear")
            assert page.locator("#draft option").count() == 2048
            page.select_option("#draft", "2047")
            page.click("#next")
            assert page.locator("#draft").input_value() == "0"
            with page.expect_download() as export:
                page.click("#exportDraft")
            row = json.loads(export.value.path().read_bytes())
            assert row["id"] and row["before"]
        elif key == "guess-torque":
            page.locator("#pos").click()
            assert page.locator("#unloaded").is_visible()
            page.locator("#next").click()
            assert page.locator("#guess").is_visible()
        else:
            assert page.locator("#player option").count() == 28
            page.locator("#next").click()
            assert page.locator("#questionTitle").text_content() == "forecast.006"
    print("All seven benchmark links worked offline", flush=True)
    page.goto((root / "index.html").as_uri() + "#data")
    page.locator('#data a[href="examples/data/inputs.html"]').click()
    page.wait_for_url(re.compile(r"/inputs[.]html$"))
    assert page.locator("#kept").text_content() == "36,028,913"
    page.click('[data-pick="demo"]')
    with page.expect_download() as export:
        page.click("#save")
    saved = export.value
    assert saved.suggested_filename == "inputs.json"
    example = json.loads(saved.path().read_bytes())
    assert example["mode"] == "include" and example["objects"] == 4
    assert example["bytes"] == 62_323_454
    assert [s.split("/")[0] for s in example["keys"]] == [
        "carbon-gap",
        "graphene-adatoms",
        "graphene-qmc",
        "jarvis-layers",
    ]
    print("Exported the four original input names offline", flush=True)


def test_offline(browser, root, data, film, software):
    page = browser.new_page(
        viewport=dict(width=1366, height=900), offline=True, reduced_motion="reduce"
    )
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("console", lambda msg: errors.append(msg.text[:160]) if msg.type == "error" else None)

    def outside(route):
        errors.append(route.request.url[:160])
        route.abort()

    page.route(re.compile(r"^https?://"), outside)
    if software:
        page.add_init_script("""{
          const get=HTMLCanvasElement.prototype.getContext;
          HTMLCanvasElement.prototype.getContext=function(name,...rest) {
            return name==="webgl2" ? null : get.call(this,name,...rest);
          };
        }""")
    try:
        page.goto((root / "index.html").as_uri())
        page.wait_for_selector("#bar-length[style]")
        assert page.evaluate("typeof window.nanoAlignment === 'undefined'")
        assert page.locator('a[href="alignment.html"]').count() == 1
        assert page.evaluate("typeof window.nanoBending === 'undefined'")
        assert page.locator('a[href="deflection.html"]').count() == 1
        assert page.evaluate("typeof window.nanoReturns === 'undefined'")
        assert page.locator('a[href="returns.html"]').count() == 1
        assert page.locator('a[href="mounts.html"]').count() == 1
        assert page.locator('a[href="two-cuts.html"]').count() == 1
        assert page.locator('a[href="cut-results.html"]').count() == 1
        assert page.locator('a[href="eight-moves.html"]').count() == 1
        assert page.locator('a[href="six-teeth.html"]').count() == 1
        assert page.locator('a[href="explore.html"]').count() == 1
        assert page.locator('a[href="brake-example.html"]').count() == 1
        assert page.locator('a[href="one-sweep.html"]').count() == 1
        assert page.locator('a[href="repairs.html"]').count() == 1
        assert page.locator('a[href="bridges.html"]').count() == 1
        assert page.locator('a[href="lineages.html"]').count() == 1
        assert page.locator('a[href="cold-loads.html"]').count() == 1
        assert page.locator('a[href="splits.html"]').count() == 1
        assert page.locator('a[href="second-split.html"]').count() == 1
        if not software:
            geometry(page, data, film)
            grading(page, data)
        trades(page, data, film)
        controls(page, software)
        motion(page, data, film, software)
        assert not errors, errors[:4]
        print(
            "Camera, menus and layout verified", ("fallback" if software else "default"), flush=True
        )
        if not software:
            for key in build_gallery.PAGES:
                if key == build_gallery.LANDING:
                    continue
                page.goto((root / build_gallery.destination(key)).as_uri())
                assert page.title() and page.locator("body").inner_text().strip(), key
                assert not errors, (key, errors[:4])
            print("Loaded", len(build_gallery.PAGES), "pages offline", flush=True)
            exercises(page, root)
            assert not errors, errors[:4]
    finally:
        page.close()


def main():
    if not __debug__:
        raise RuntimeError("Run without -O for checks")
    data = json.loads(
        build_gallery.source("site/machines.js")
        .removeprefix(b"window.nanoGallery = ")
        .removesuffix(b";\n")
    )
    film = json.loads(
        build_gallery.source("site/motion.js")
        .removeprefix(b"window.nanoMotion = ")
        .removesuffix(b";\n")
    )
    extra = json.loads(
        build_gallery.source("site/repairs.js")
        .removeprefix(b"window.nanoRepairs = ")
        .removesuffix(b";\n")
    )
    assert len(decode(data["z"], "B")) == extra["base"] == 18910
    for arr in ("z", "xyz"):
        data[arr] = base64.b64encode(
            base64.b64decode(data[arr], validate=True) + base64.b64decode(extra[arr], validate=True)
        ).decode()
    assert len(decode(data["z"], "B")) == 19067
    assert not data["designs"].keys() & extra["designs"].keys()
    assert extra["motion"]["designs"].keys() == extra["designs"].keys()
    data["designs"].update(extra["designs"])
    data["repairs"] = extra
    film["designs"].update(extra["motion"]["designs"])
    assert len(data["designs"]) == 28 and len(film["designs"]) == 25
    with tempfile.TemporaryDirectory() as folder, sync_playwright() as pw:
        root = Path(folder)
        # Only unpack a freshly generated archive made from the explicit source list.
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
                test_offline(browser, root, data, film, fallback)
        finally:
            browser.close()


if __name__ == "__main__":
    main()
