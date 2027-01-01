"""Exercise Cut Walk in an offline Chromium tab, then check its exports with AtomBench.

Install Playwright and its Chromium browser separately. Run from the repository root
with PYTHONPATH=.:src. The main test needs no training or simulation environment.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from playwright.sync_api import sync_playwright

from examples.benchmark import cut_walk as game

DEFAULT = Path("examples/benchmark/cut-walk.html")
TRAP = ["four-06-09-17-18", "four-06-11-17-18", "four-06-09-11-17"]
WIDTHS = (
    320,
    352,
    371,
    390,
    414,
    541,
    620,
    621,
    720,
    721,
    768,
    820,
    821,
    901,
    980,
    981,
    1024,
    1120,
    1360,
)

# Run a complete game for every starting wheel. Capture actual blobs produced by
# the page for all these paths without keeping 196 files in the downloads folder.
TRIALS = r"""
async () => {
 const $=id=>document.getElementById(id);
 const data=JSON.parse($("source").textContent);
 const {gears}=data.board;
 const chosen=sel=>[...document.querySelectorAll(sel)];
 const set=(id,name)=>{$(id).value=name; $(id).dispatchEvent(new Event("change"));};
 const require=(condition,msg)=>{if(!condition)throw Error(msg);};
 const downloads=[], trails=[], views=[], matches=[];
 const save=URL.createObjectURL, click=HTMLAnchorElement.prototype.click;
 URL.createObjectURL=function(blob){downloads.push(blob);return save.call(URL,blob);};
 HTMLAnchorElement.prototype.click=function(){require(this.download.startsWith("cut-walk-"),"Unknown export");};
 const starts=Object.keys(gears);
 try{
  for(const [i,k] of starts.entries()){
   if(gears[k].group!==$("group").value)set("group",gears[k].group);
   set("start",k);
   const route=[k];
   for(let n=0;n<4;n++){
    const choices=chosen("#choices button");
    const history=chosen("#journey .entry");
    require(history.length===route.length,"Lost a swap");
    const bits=history.map(e=>[...e.querySelectorAll(".ticks span")].map(span=>span.classList.contains("fault")?"0":"1").join(""));
    const names=choices.map(x=>x.dataset.gear);
    views.push([route.slice(),bits,names,$("best").textContent]);
    if(choices.length===0)break;
    const choice=choices[(i+n)%choices.length];
    choice.click();
    require(choice.getAttribute("aria-pressed")==="true" && chosen("#choices button[aria-pressed=true]").length===1,"Preview unselected");
    const read=chosen(".measure").map(row=>[row.children[0].textContent,row.children[2].textContent,row.classList.contains("out")]);
    const gear=choice.dataset.gear;
    trails.push([gear,read,$("return").textContent,$("remove").textContent,route.at(-1)]);
    route.push(gear);
    $("test").click();
   }
   require(!$("finish").hidden && $("pickers").hidden && $("legend").hidden,"Missing final screen");
   require($("test").innerText.includes("Next start"),"Wrong action");
   matches.push([k,chosen("#compare strong").map(e=>e.textContent)]);
   $("download").click();
  }
 }finally{URL.createObjectURL=save; HTMLAnchorElement.prototype.click=click;}
 return {lines:await Promise.all(downloads.map(x=>x.text())),views,trails,matches};
}
"""
LAYOUT = r"""
() => {
 const selector = "h1,h2,h3,.axis,.entry,.value,.measure,.pickTitle,button,.inline,footer,summary,.toolbar,p:not(#notice),label,pre,.cap,.panel,body,figcaption,.turns,.ticks,.stage,.region,.keyline";
 const elements = [...document.querySelectorAll(selector)].filter(e=>e.clientWidth&&e.scrollWidth>e.clientWidth+1);
 const errors=elements.map(e=>[e.tagName,e.className,e.textContent.slice(0,12),e.scrollWidth-e.clientWidth]);
 if(document.documentElement.scrollWidth>innerWidth)errors.push("window");
 return errors;
}
"""
FRAME = "()=>new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(()=>done(true))))"


def verify_exports(board, data, batch):
    gears = board["gears"]
    raw = "".join(batch["lines"]).encode()
    routes = game.responses(board, raw)
    answers = data["results"]["answers"]
    assert board == data["board"]
    if not data["measured"]:
        assert not data["results"]["players"]
        assert answers == {
            k: "".join("1" if 20_000 <= x <= 40_000 else "0" for x in row["estimate_udeg"])
            for k, row in gears.items()
        }
    for route, bits, choices, best in batch["views"]:
        expected = game.turn(board, route, [answers[k] for k in route])
        assert route == routes[route[0]][: len(route)]
        assert choices == [m["gear"] for m in expected["actions"]]
        assert bits == [m["passes"] for m in expected["history"]]
        assert best == f"Best {expected['best']}/8"
    for gear, readings, restore, cut, current in batch["trails"]:
        before, after = [set(gears[k]["paths"]) for k in (current, gear)]
        assert (
            restore == f"Restore {min(before - after):02d}"
            and cut == f"Cut {min(after - before):02d}"
        )
        values = dict(zip(game.LABELS, gears[gear]["estimate_udeg"], strict=True))
        assert set(values) == {q[0] for q in readings} and len(readings) == 8
        for label, text, outside in readings:
            v = values[label]
            assert text == f"{v / 1000:.3f}" and outside == (v < 20_000 or v > 40_000)
    assert len(batch["matches"]) == len(routes) == 196
    for k, shown in batch["matches"]:
        if data["measured"]:
            results = data["results"]
            roster = ("league-static", "league-feedback", "logistic-feedback")
            counts = [
                max(answers[g].count("1") for g in [k, *results["players"][p][k]]) for p in roster
            ]
            n, d = results["averages"][k]
            assert len(shown) == 5 and [int(v.split("/")[0]) for v in shown[:3]] == counts
            assert abs(float(shown[3].split("/")[0]) - n / d) <= 0.005001
            assert shown[4] == f"{results['ceilings'][k]}/8"
        else:
            assert not shown
    totals = game.score(board, answers, raw)
    assert sum(row["episodes"] for row in totals.values()) == 196
    print(
        "Exports",
        len(routes),
        "turns",
        len(batch["views"]),
        "previews",
        len(batch["trails"]),
        "measured",
        data["measured"],
    )


def canvas_id(page):
    page.evaluate(FRAME)
    return page.evaluate("""() => {
       const canvas=document.getElementById("rotor");
       const ctx=canvas.getContext("2d");
       const values=ctx.getImageData(0,0,canvas.width,canvas.height).data;
       let hash=0,painted=0;
       for(let i=0;i<values.length;i+=148){hash=Math.imul(hash^values[i+2],65599);painted+=values[i+3]>0;}
       if(painted<100)throw Error("Blank canvas");
       return hash;
    }""")


def controls(page, board):
    rotor = page.locator("#rotor")
    origin = canvas_id(page)
    page.click("#hold")
    assert page.locator("#status").inner_text() == "Current wheel" and canvas_id(page) != origin
    page.click("#hold")
    assert canvas_id(page) == origin
    rotor.press("ArrowRight")
    assert canvas_id(page) != origin
    rotor.press("Home")
    assert canvas_id(page) == origin
    rotor.press("+")
    assert canvas_id(page) != origin
    page.click("#home")
    assert canvas_id(page) == origin
    area = rotor.bounding_box()
    x, y = area["x"] + 0.5 * area["width"], area["y"] + 0.5 * area["height"]
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x + 50, y + 75, steps=3)
    page.mouse.up()
    assert canvas_id(page) != origin
    page.click("#reset")
    assert canvas_id(page) == origin
    page.select_option("#start", TRAP[0])
    for k in TRAP[1:]:
        page.locator(f'#choices button[data-gear="{k}"]').click()
        page.click("#test")
    assert not game.legal(board, TRAP)
    assert page.locator("#finish").is_visible()
    assert "no untried" in page.locator("#explain").text_content()
    assert page.locator("#journey .entry").count() == 3
    with page.expect_download() as info:
        page.click("#download")
    file = info.value
    assert file.suggested_filename == f"cut-walk-{TRAP[0]}.jsonl"
    assert json.loads(file.path().read_text()) == dict(start=TRAP[0], moves=TRAP[1:])
    page.click("#test")
    assert page.locator("#start").input_value() != TRAP[0]
    assert page.locator("#journey .entry").count() == 1
    print("Camera, pointer, keyboard and short route download OK")


def layouts(page):
    page.locator("details summary").click()
    for w in WIDTHS:
        page.set_viewport_size(dict(width=w, height=920))
        page.evaluate(FRAME)
        # Check the dense four-cut toolbar, the highest branching classes,
        # the smallest group and the end screen in both document states.
        for group in ("four", "three", "two", "one"):
            page.select_option("#group", group)
            for j in range(2):
                failures = page.evaluate(LAYOUT)
                assert not failures, (w, group, j, failures)
                if j == 0:
                    page.evaluate(
                        """()=>{for(let i=0; i<3 && document.getElementById("finish").hidden; i++)document.getElementById("test").click();}"""
                    )
        assert page.locator("#finish").is_visible()
    print("Widths", len(WIDTHS), "across all four mass classes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--page", type=Path, default=DEFAULT)
    parser.add_argument("--sha256", help="Check the page digest before opening it")
    args = parser.parse_args()
    if args.page.is_symlink() or args.page.stat().st_size > 2_000_000:
        parser.error("Use a local Cut Walk exercise")
    sha = hashlib.sha256(args.page.read_bytes()).hexdigest()
    if args.sha256 and sha != args.sha256:
        parser.error("Unexpected page digest")
    url = args.page.resolve().as_uri()
    board = game.catalog()
    traffic = []
    errors = []
    with sync_playwright() as w:
        browser = w.chromium.launch(
            headless=True,
            args=[
                "--disable-gpu",
                "--disable-background-networking",
                "--no-first-run",
                "--disable-dev-shm-usage",
                "--renderer-process-limit=1",
            ],
        )
        context = browser.new_context(
            viewport={"width": 1360, "height": 920},
            color_scheme="light",
            accept_downloads=True,
            offline=True,
        )
        page = context.new_page()
        page.on("pageerror", lambda e: errors.append(str(e)[:120]))
        page.on("request", lambda req: traffic.append(req.url))
        page.set_default_timeout(12000)
        page.goto(url)
        assert not errors and page.locator("#game").is_visible()
        data = page.evaluate(
            """()=>{const {board,results,measured}=JSON.parse(document.getElementById("source").textContent);return {board,results,measured}}"""
        )
        controls(page, board)
        verify_exports(board, data, page.evaluate(TRIALS))
        layouts(page)
        browser.close()
    assert not errors, errors
    assert traffic == [url], traffic
    print("Offline browser verified", sha)


if __name__ == "__main__":
    main()
