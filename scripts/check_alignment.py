"""Open the portable site offline. Compare the controls and exports with all 448 records."""

from __future__ import annotations

import base64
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


def records(root):
    raw = (root / "launches.js").read_bytes()
    assert raw.startswith(b"window.nanoAlignment = ") and raw.endswith(b";\n")
    data = json.loads(raw.split(b" = ", 1)[1][:-2])
    trials = {(r["drawing"], r["position"], r["direction"], r["setting"]): r for r in data["runs"]}
    assert len(trials) == len(data["runs"]) == 448
    return data, trials


def listed_width(page, width, height=880):
    page.set_viewport_size(dict(width=width, height=height))
    page.evaluate("()=>new Promise(ok=>requestAnimationFrame(()=>requestAnimationFrame(ok)))")
    assert page.evaluate("document.documentElement.scrollWidth===innerWidth")
    gaps = page.evaluate("""() => [...document.querySelectorAll(
        'button,select,output,summary,#verdict,#intervals,.measurement,.grid-key'
        )].filter(e=>e.clientWidth && e.scrollWidth>e.clientWidth+2).map(e=>[e.id||e.textContent,e.clientWidth,e.scrollWidth])""")
    assert not gaps, (width, gaps[:4])
    points = page.locator("#series").evaluate("""e=>{
      const box=e.getBoundingClientRect();
      return [...e.querySelectorAll("text")].map(node=>{
        const p=node.getBoundingClientRect();
        return [p.left-box.left,p.right-box.right,p.top-box.top,p.bottom-box.bottom];
      });
    }""")
    assert all(x >= -1 and right <= 1 and y >= -1 and bot <= 1 for x, right, y, bot in points), (
        points
    )


def controls(page, book):
    # Exercise every phase and error by clicking the same controls. Read the whole
    # position grid and its selected result at each step. Keep camera work batched.
    expected = []
    for design in ("both-34-042", "ring-94"):
        for side in ("cold_forward", "cold_reverse"):
            for phase in ("middle", "nominal", "unloaded"):
                for error in ["exact"] if phase == "unloaded" else ["minus", "exact", "plus"]:
                    m = phase if error == "exact" else phase + "-" + error
                    runs = [book[design, j, side, m] for j in range(16)]
                    totals = sum(
                        book[design, j, d, m]["passed"]
                        for j in range(16)
                        for d in ("cold_forward", "cold_reverse")
                    )
                    expected.append(
                        [design, side, phase, error, [bool(r["passed"]) for r in runs], totals]
                    )
    checked = page.evaluate(
        """groups=>{
        const by=id=>document.getElementById(id);
        const set=(name,val)=>document.querySelector('[data-'+name+'="'+val+'"]').click();
        const choice=by("drawing");
        let count=0;
        for(const [name,side,phase,error,flags,total] of groups){
            choice.value=name;
            choice.dispatchEvent(new Event("change"));
            set("side",side);
            set("phase",phase);
            if(phase!=="unloaded")set("error",error);
            const buttons=Array.from(by("positions-grid").children);
            if (buttons.length!==16 || by("passes").textContent!==flags.filter(Boolean).length+
                 "/16 here · "+total+"/32 overall")throw Error("Different aggregate");
            for(const [index,b] of buttons.entries()){
              if (Number(b.textContent)!==index || b.classList.contains("ok")!==flags[index])throw Error("Grid grade");
              b.click();
              if(b.getAttribute("aria-pressed")!=="true" ||
                 by("judgement").classList.contains("ok")!==flags[index] ||
                 by("intervals").children.length!==3)throw Error("Changed position");
              count++;
            }
        }
        return count
    }""",
        expected,
    )
    assert checked == 448


def archive(page, data, trial):
    expected = base64.b64decode(trial["frames"], validate=True)
    samples = [list(v) for v in struct.iter_unpack("<4d", expected)]
    with page.expect_download() as pending:
        page.click("#download")
    download = pending.value
    assert download.suggested_filename.endswith(".json")
    record = json.loads(download.path().read_bytes())
    for k, v in trial.items():
        if k != "frames":
            assert record[k] == v, k
    assert record["frames"] == samples
    assert record["columns"] == data["columns"]
    assert record["measurements_sha256"] == data["source"]
    assert record["sampling_script_sha256"] == data["script"]
    assert record["archive_sha256"] == data["archive"]
    return samples


def jump(page, trial, samples):
    peaks = trial["grades"]["1.25fs"]["windows"]
    assert page.locator(".jump").count() == len(peaks)
    for i, p in enumerate(peaks):
        page.locator(".jump").nth(i).click()
        j = int(page.locator("#sample").input_value())
        assert [samples[j][0], samples[j][3]] == [p["peak_ps"], p["peak_nN"]]
        assert page.locator("#sample").evaluate("e=>e===document.activeElement")
    page.click("#peak")
    i = int(page.locator("#sample").input_value())
    assert samples[i][3] == max(r[3] for r in samples)


def exercise(browser, root, software=False):
    data, book = records(root)
    page = browser.new_page(
        offline=True, viewport=dict(width=1380, height=968), reduced_motion="reduce"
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
                return type==="webgl2"?null:get.call(this,type,...args)
            };
        }""")
    try:
        page.goto((root / "index.html").as_uri())
        page.locator('a[href^="alignment.html#"]').click()
        page.wait_for_selector("#ruler[style]")
        assert page.url.endswith("#both-34-042/4/cold_forward/middle-minus")
        assert page.locator("#judgement").inner_text() == "Interval 1 fails."
        assert "88.69% of target" in page.locator("#intervals").inner_text()
        assert "too little clearance" in page.locator("#reason").inner_text()
        page.click("[data-error=exact]")
        assert page.locator("#judgement").inner_text() == "All three intervals pass."
        page.select_option("#drawing", "ring-94")
        page.click("[data-phase=nominal]")
        page.click("[data-error=plus]")
        page.click("[data-side=cold_reverse]")
        page.click('[data-position="10"]')
        page.click("#peak")
        assert page.inner_text("#instant") == "8.001 nN"
        assert "above 8 nN" in page.inner_text("#reason")
        page.goto((root / "alignment.html").as_uri())
        page.wait_for_selector("#ruler[style]")
        assert not errors, errors
        assert page.locator("#scene canvas").count() == 1
        if not software:
            controls(page, book)
        page.select_option("#drawing", "both-34-042")
        page.click("[data-phase=unloaded]")
        assert page.is_disabled("[data-error=minus]")
        page.click("[data-phase=middle]")
        page.click("[data-error=plus]")
        page.click("[data-side=cold_reverse]")
        page.click('[data-position="15"]')
        current = book["both-34-042", 15, "cold_reverse", "middle-plus"]
        reference = page.url
        assert reference.endswith("#both-34-042/15/cold_reverse/middle-plus")
        page.reload()
        page.wait_for_selector("#ruler[style]")
        assert page.locator("[data-position='15']").get_attribute("aria-pressed") == "true"
        assert page.locator("[data-error=plus]").get_attribute("aria-pressed") == "true"
        samples = archive(page, data, current)
        jump(page, current, samples)
        for w in [1360, 1040, 901, 900, 700, 541, 421, 390, 360, 320]:
            listed_width(page, w)
        page.click("#see-start")
        assert page.locator("#sample").evaluate("e=>e===document.activeElement")
        listed_width(page, 1260, 954)
        page.click("[data-camera=teeth]")
        assert page.get_attribute("[data-camera=teeth]", "aria-pressed") == "true"
        page.click("#closer")
        page.click("#wider")
        page.click("#recenter")
        page.click("[data-camera=pair]")
        page.press("#sample", "Home")
        assert page.input_value("#sample") == "0"

        def picture():
            page.evaluate(
                "()=>new Promise(ok=>requestAnimationFrame(()=>requestAnimationFrame(ok)))"
            )
            return base64.b64encode(page.locator("#scene").screenshot()).decode()

        first = picture()
        page.press("#sample", "ArrowRight")
        assert page.input_value("#sample") == "1"
        page.press("#scene", "ArrowRight")
        moved = picture()
        page.press("#scene", "Home")
        page.click("#run")
        page.wait_for_function("Number(document.getElementById('sample').value)>4")
        page.click("#run")
        assert page.locator("#action").inner_text() == "Play"
        playing = picture()
        assert all(v > 0.5 for v in check_gallery.pixel_difference(page, [first, moved, playing]))
        page.press("#sample", "End")
        assert int(page.input_value("#sample")) == len(samples) - 1
        assert page.locator("#action").inner_text() == "Replay"
        page.select_option("#drawing", "ring-94")
        page.click("[data-phase=nominal]")
        page.click("[data-error=minus]")
        page.click("[data-side=cold_forward]")
        page.click('[data-position="1"]')
        other = book["ring-94", 1, "cold_forward", "nominal-minus"]
        jump(page, other, archive(page, data, other))
        assert not errors, errors[:4]
        print(
            "Verified alignment controls, both exports, camera, playback, peak frames and ten widths",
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
