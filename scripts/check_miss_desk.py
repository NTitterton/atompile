"""Run the First Miss exercise offline and replay each saved order in AtomBench.

Install Playwright and Chromium separately. Use PYTHONPATH=.:src from the root.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from playwright.sync_api import sync_playwright

from examples.benchmark import first_miss as game

DEFAULT = Path("examples/benchmark/first-miss.html")
WIDTHS = (
    320,
    339,
    350,
    351,
    365,
    390,
    414,
    480,
    481,
    541,
    660,
    730,
    731,
    768,
    820,
    925,
    926,
    965,
    1024,
    1120,
    1121,
    1360,
    1728,
)
FRAME = "()=>new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(()=>done(true))))"
SCAN = """()=>{
 const $=id=>document.getElementById(id);
 const rows=()=>[...$("rows").children];
 const schedule=()=>rows().map(el=>+el.dataset.sign);
 const choose=i=>{$("wheel").value=i;$("wheel").dispatchEvent(new Event("change"));};
 const result=[];
 for(let i=0;i<196;i++){
    choose(i);
    const initial=schedule(), active=rows();
    const read=active.map(row=>[
         row.querySelector(".reading").textContent,
         row.querySelector(".chance").textContent,
         row.querySelector(".reading").classList.contains("out")
    ]);
    const entry=$("position").textContent;
    for(let k=0;k<8;k++){
       active[k].querySelector(".pick").click();
       if(!active[k].classList.contains("active")||!active[k].querySelector(".pick[aria-pressed=true]"))
          throw Error("Wrong test selection");
    }
    $("top").click();
    const after=schedule();
    rows()[0].querySelector(".down").click();
    const down=schedule();
    rows()[1].querySelector(".up").click();
    if(schedule().join("")!==after.join(""))throw Error("Nonreversible move");
    $("reset").click();
    if(schedule().join("")!==initial.join(""))throw Error("Did not restore");
    result.push({initial,read,entry,after,down});
 }
 choose(1);
 return result;
}"""
CHECK = """()=>{
 const sel="body,.switch,header,main,figure,.boxhead,.button,.list,.reading,.motion,.real,.chance,h1,h2,h3,button,p,details,pre,td,th";
 const over=[...document.querySelectorAll(sel)].filter(x=>x.clientWidth&&x.scrollWidth>x.clientWidth+1)
   .map(x=>[x.tagName,x.className,x.textContent.slice(0,18),x.scrollWidth-x.clientWidth]);
 if(document.documentElement.scrollWidth>innerWidth)over.push("horizontal overflow");
 const row=document.querySelector("#rows li");
 const cells=[...row.children].filter(x=>x.clientWidth).map(x=>x.getBoundingClientRect());
 for(let i=1;i<cells.length;i++)if(cells[i].x<cells[i-1].right-1)over.push("cell collision");
 return over.slice(0,4);
}"""


def made_up(panel):
    cases = []
    readings = []
    states = {
        "pass": ("resolved", True, 32.0, True, True),
        "invalid": ("stopped", False, None, False, False),
        "low": ("resolved", True, 18.5, True, False),
        "high": ("resolved", True, 40.00001, True, False),
        "return": ("resolved", True, 26.0, False, False),
    }
    for i in range(game.N):
        y = ["pass"] * 8
        if i % 6:
            y[(i + 1) % 8] = list(states)[i % 5]
        if i % 9 == 0:
            y[0] = "invalid"
        if i == 1:
            y = ["pass"] * 7 + ["return"]
        cases.append(y)
        readings.append(
            [
                dict(
                    zip(
                        ("status", "valid", "along_mdeg", "returns", "passed"),
                        states[s],
                        strict=True,
                    )
                )
                for s in y
            ]
        )
    return dict(**panel, answers=dict(reasons=cases, readings=readings))


def evaluate(page, data):
    expected = data["answers"]["reasons"]
    assert page.locator("#replay").is_hidden()
    for mode in (False, True):
        observations = page.evaluate(
            """skip=>{
            const $=id=>document.getElementById(id);
            const select=(key,v)=>{$(key).value=v;$(key).dispatchEvent(new Event("change"));};
            const results={};
            if($("skip").checked!==skip)$("skip").click();
            for(const key of ["canonical","margin","league","inspect-league"]){
                select("preset",key);
                const scores=[];
                for(let i=0;i<196;i++){
                    select("wheel",i);
                    if(!$("replay").hidden)throw Error("Outcome visible early");
                    $("apply").click();
                    if($("replay").hidden)throw Error("No outcomes");
                    const row=$("totals").tBodies[0].rows[0];
                    const cost=+row.cells[1].textContent;
                    const all=+row.cells[2].textContent.replace(",","");
                    const reasons=Array(8);
                    for(const cell of $("rows").children)
                        reasons[+cell.dataset.sign]=cell.querySelector(".real").textContent;
                    scores.push([cost,all,reasons]);
                }
                results[key]=scores;
            }
            return results;
        }""",
            mode,
        )
        for key, values in observations.items():
            truth = game.trace(data["orders"][key], expected, mode)
            assert [row[0] for row in values] == truth["tests"]
            assert {row[1] for row in values} == {sum(truth["tests"])}
            assert [[item.lower() for item in row[2]] for row in values] == expected
    print("Replayed all wheels with both invalid-result rules for four policies")


def download(page):
    with page.expect_download() as event:
        page.locator("#download").click()
    doc = event.value
    raw = doc.path().read_bytes()
    doc.delete()
    return raw


def exports(page, policies):
    for key, orders in policies.items():
        page.select_option("#preset", key)
        raw = download(page)
        assert game.decode(raw) == orders
        assert game.replay(orders) == raw
    page.select_option("#preset", "league")
    page.select_option("#wheel", "1")
    page.locator(".pick").last.click()
    page.click("#top")
    own = download(page)
    parsed = game.decode(own)
    assert parsed[1] == policies["league"][1][-1:] + policies["league"][1][:-1]
    assert [
        i for i, (x, y) in enumerate(zip(parsed, policies["league"], strict=True)) if x != y
    ] == [1]
    page.select_option("#preset", "base")
    page.select_option("#preset", "league")
    assert own == download(page)

    def submit(payload):
        page.locator("#upload").set_input_files(
            dict(name="copy.jsonl", mimeType="application/x-ndjson", buffer=payload)
        )

    submit(own)
    page.wait_for_function("()=>document.getElementById('preset').value==='file-1'")
    assert download(page) == own
    lines = own.splitlines(keepends=True)
    for invalid in (
        b"".join(lines[1:]),
        lines[1] + b"".join(lines[1:]),
        own.replace(b'"order":[', b'"order":[7,', 1),
        own.replace(b'"id":', b'"id":"miss-000","id":', 1),
        own.replace(b'"order":[', b'"order":[1.0,', 1),
    ):
        page.evaluate("()=>{document.getElementById('io').className='fine'}")
        submit(invalid)
        page.wait_for_selector("#io.bad")
        assert download(page) == own
    print("Exact JSON Lines exports for 35 policies, one edited submission and a round trip")


def layouts(page):
    page.locator("summary").click()
    for width in WIDTHS:
        page.set_viewport_size(dict(width=width, height=960))
        page.evaluate(FRAME)
        errors = page.evaluate(CHECK)
        assert not errors, (width, errors)
    print("Checked", len(WIDTHS), "widths")


def touch(browser, html):
    context = browser.new_context(
        offline=True, viewport=dict(width=320, height=800), has_touch=True, is_mobile=True
    )
    page = context.new_page()
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("request", lambda r: errors.append(r.url))
    page.set_content(html)
    assert page.evaluate("matchMedia('(pointer:coarse)').matches")
    page.locator(".pick").last.tap()
    page.locator("#top").tap()
    page.locator("#apply").tap()
    for width in (320, 338, 350, 351, 365, 390, 414, 452, 480, 481, 726, 926):
        page.set_viewport_size(dict(width=width, height=800))
        page.evaluate(FRAME)
        assert page.evaluate(CHECK) == [], (width, page.evaluate(CHECK))
        bounds = page.evaluate("""()=>[...document.querySelectorAll(".motion button,.pick")].every(x=>
                x.getBoundingClientRect().height>=44 && x.getBoundingClientRect().width>=44)""")
        assert bounds, width
    assert not errors, errors
    context.close()
    print("Tested tap controls and 44-pixel targets at 12 widths")


def check(page, data, policies):
    assert page.locator("#wheel").input_value() == "1"
    entries = page.evaluate(SCAN)
    for i, x in enumerate(entries):
        expected = policies["margin"][i]
        assert x["initial"] == expected
        assert x["after"] == expected[-1:] + expected[:-1]
        assert x["down"] == expected[:1] + expected[-1:] + expected[1:-1]
        assert game.ident(i) in x["entry"]
        for j, (s, prob, out) in zip(expected, x["read"], strict=True):
            q = data["cases"][i]
            assert round(float(s) * 1000) == q["estimate"][j]
            assert out == (not 20000 <= q["estimate"][j] <= 40000)
            assert abs(float(prob[:-1]) - q["prob"][j] * 100) <= 0.00500001
    for i in (51, 195, 1):
        page.click("#differ")
        assert page.locator("#wheel").input_value() == str(i)
    page.select_option("#preset", "canonical")
    shadows = []
    for n in range(8):
        page.locator(".pick").nth(n).click()
        page.evaluate(FRAME)
        indicator = page.locator("#rotor").get_attribute("aria-label")
        assert "clockwise" in indicator
        sectors = {n // 2, 4 + n // 2}
        count = sum(a[4] in sectors for a in data["rotor"]["parent"])
        assert f"{count} loaded" in indicator
        shadows.append(hashlib.sha256(page.locator("#rotor").screenshot()).hexdigest())
    assert len(set(shadows)) == 8
    print("196 drawings, 1,568 estimates and eight signed views")
    if "answers" in data:
        evaluate(page, data)
    else:
        assert page.locator("#replay").is_hidden()
    exports(page, policies)
    layouts(page)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--page", type=Path, default=DEFAULT)
    parser.add_argument("--sha256", help="Check the page digest before opening it")
    args = parser.parse_args()
    if args.page.is_symlink() or args.page.stat().st_size > 2_000_000:
        parser.error("Use a local First Miss exercise")
    sha = hashlib.sha256(args.page.read_bytes()).hexdigest()
    if args.sha256 and sha != args.sha256:
        parser.error("Unexpected page digest")
    url = args.page.resolve().as_uri()
    _, cases = game.inputs()
    policies = game.plans(cases)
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
        data = json.loads(page.locator("#source").text_content())
        assert data["orders"] == policies and data["signs"] == list(game.LABELS)
        assert [(r["id"], r["name"]) for r in data["cases"]] == [
            (game.ident(i), q["name"]) for i, q in enumerate(cases)
        ]
        if "answers" in data:
            assert data["answers"]["reasons"] == game.truth(cases)
        check(page, data, policies)
        text = args.page.read_text()
        if "answers" not in data:
            # Offline practice fixture only. Never read a force report here.
            fake = made_up(data)
            text = args.page.read_text().replace(
                page.locator("#source").text_content(),
                game.files.encode(fake).decode().replace("<", "\\u003c"),
            )
            tab = context.new_page()
            tab.on("pageerror", lambda e: errors.append(str(e)[:120]))
            tab.on("request", lambda req: traffic.append(req.url))
            tab.set_content(text)
            assert tab.locator("#game").is_visible()
            evaluate(tab, fake)
            layouts(tab)
            tab.close()
            print("Verified deliberate stops, clean passes and an eighth-test miss in memory")
        touch(browser, text)
        browser.close()
    assert not errors, errors
    assert traffic == [url], traffic
    print("Offline browser verified", sha)


if __name__ == "__main__":
    main()
