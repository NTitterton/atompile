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


def check_download(raw, key, data, xyz, numbers):
    shape = data["designs"][key]
    parts = (data["driver"], shape["follower"])
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        assert z.testzip() is None
        assert sorted(z.namelist()) == ["NOTICE.txt", "assembly.xyz", "bonds.tsv", "machine.json"]
        assert data["notice"] in z.read("NOTICE.txt").decode()
        info = json.loads(z.read("machine.json"))
        assert info["id"] == key and info["pose"] == data["pose"]
        assert info["sources"] == data["sources"]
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


def geometry(page, data):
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
        check_download(download.path().read_bytes(), key, data, xyz, z)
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
    assert starts == 42 and labels == 336
    locator.select_option("ring-92")
    page.locator('[data-load="1070"]').click()
    page.locator("#lightest").click()
    assert locator.input_value() == "free-92"
    page.locator("#subject-link").click()
    assert page.locator("#drawing").input_value() == "free-92"
    for idx, hits in enumerate(([42, 86, 175], [267, 196, 245], [501, 504, 491])):
        page.select_option("#task", index=idx)
        assert [int(k.split()[0]) for k in page.locator("#bars span").all_text_contents()] == hits
    print("Checked", labels, "static grades on", starts, "panels and all model tasks", flush=True)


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
    changed, error = page.evaluate(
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
        [start, turned, restored],
    )
    print("Mean absolute channel change for turn and reset", changed, error, flush=True)
    assert changed > 1 and error < 0.01
    page.locator(".back").click()
    page.locator("#intro").wait_for(state="visible")


def test_offline(browser, root, data, software):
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
        if not software:
            geometry(page, data)
            grading(page, data)
        controls(page, software)
        assert not errors, errors[:4]
        print(
            "Camera, menus and layout verified", ("fallback" if software else "default"), flush=True
        )
        if not software:
            for key in build_gallery.PAGES:
                if key == build_gallery.LANDING:
                    continue
                page.goto((root / key).as_uri())
                assert page.title() and page.locator("body").inner_text().strip(), key
                assert not errors, (key, errors[:4])
            print("Loaded", len(build_gallery.PAGES), "pages offline", flush=True)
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
                test_offline(browser, root, data, fallback)
        finally:
            browser.close()


if __name__ == "__main__":
    main()
