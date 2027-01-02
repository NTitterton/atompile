"""Verify all four Six Teeth families, every edit order and offline exports."""

from __future__ import annotations

import csv
import hashlib
import io
import itertools
import json
import re
import tempfile
import zipfile
from pathlib import Path

import numpy as np
from playwright.sync_api import sync_playwright

from atompile import tooth_recipe as recipe
from scripts import build_gallery
from scripts import check_gallery_two_cuts as blind
from scripts.workshop import gallery_six_teeth as gallery
from scripts.workshop import gallery_two_cuts as stock


def decode(path):
    raw = path.read_bytes()
    assert raw.startswith(gallery.PREFIX) and raw.endswith(b";\n") and len(raw) <= gallery.LIMIT
    return json.loads(raw[len(gallery.PREFIX) : -2])


def publication(root):
    receipt = json.loads(gallery.NOTE.read_bytes())
    payload = (root / gallery.OUT.name).read_bytes()
    book = decode(root / gallery.OUT.name)
    assert "fixture" not in book
    assert hashlib.sha256(payload).hexdigest() == receipt["sha256"]
    actual, record = gallery.build(book["result"])
    assert actual == payload and record == gallery.NOTE.read_bytes()
    return book


def grade(v, w):
    q = v["scores"][w]
    mask = int(q["mask"], 16)
    assert mask.bit_count() == q["robust"]
    return mask, q["credit"]


def delta(v, a, b):
    am, ac = grade(v, a)
    bm, bc = grade(v, b)
    return (
        (bm & ~am).bit_count(),
        (am & ~bm).bit_count(),
        bm.bit_count() - am.bit_count(),
        bc - ac,
    )


def csv_file(page, key, filename):
    name, body = blind.download(page, key)
    assert name == filename + ".csv"
    return list(csv.DictReader(io.StringIO(body.decode("utf8")))), hashlib.sha256(body).hexdigest()


def all_wheels(page, book):
    table, stamp = csv_file(page, "allCsv", "six-teeth-wheels")
    assert len(table) == 76 and len({r["wheel"] for r in table}) == 69
    assert len({(r["role"], r["subset"]) for r in table}) == 76
    for row in table:
        g = book["groups"][row["role"]]
        mask = int(row["subset"])
        sites = g["sites"]
        assert 0 <= mask < 2 ** len(sites)
        word = ["0"] * 16
        for i, s in enumerate(sites):
            if mask & (1 << i):
                word[s["site"]] = s["cut"]
        w = "".join(word)
        assert row["wheel"] == "rim-" + w and int(row["edits"]) == mask.bit_count()
        gain, loss, _, _ = delta(book, g["full"], w)
        m, c = grade(book, w)
        assert [
            (int(row[k])) for k in ("passed", "work_credit", "score_divisor", "gain", "loss")
        ] == [m.bit_count(), c, 256000000, gain, loss]
        assert int(row["fewest"]) == (g["chosen"] == w)
        assert int(row["matched"]) == (w in g["matched"])
        assert int(row["count_only_test"]) == (w in g["count_only"])
        for step in ("1.25fs", "5fs"):
            assert int(row["passes_" + step]) == book["separate"][w][step]["robust"]
    return stamp


def orders(page, book, role):
    table, stamp = csv_file(page, "pathCsv", "six-teeth-" + role + "-orders")
    g = book["groups"][role]
    sites = [v["site"] for v in g["sites"]]
    n = len(sites)
    assert len(table) == n * g["paths"]["orders"]
    for i, seq in enumerate(itertools.permutations(sites)):
        arc = table[n * i : n * (i + 1)]
        passed = kept = True
        w = "0" * 16
        for j, (r, pos) in enumerate(zip(arc, seq, strict=True)):
            nxt = w[:pos] + g["full"][pos] + w[pos + 1 :]
            assert (r["role"], r["wheel"]) == (role, "rim-" + nxt)
            assert [int(r[k]) for k in ("order_index", "move", "site")] == [i, j + 1, pos]
            d = delta(book, w, nxt)
            assert (
                tuple(int(r[k]) for k in ("gain", "loss", "change_in_passes", "change_in_credit"))
                == d
            )
            assert int(r["score_divisor"]) == 256000000
            passed = passed and d[2] >= 0 and d[3] >= 0
            kept = kept and passed and d[1] == 0
            w = nxt
        assert w == g["full"]
        assert all(int(row["path_retains_count_and_credit"]) == passed for row in arc)
        assert all(int(row["path_retains_starts_and_credit"]) == kept for row in arc)
    return stamp


def readings(page, book, role, bits, w):
    table, stamp = csv_file(page, "launchCsv", f"six-teeth-{role}-{bits}-starts")
    assert len(table) == 512 and len({(r["gear"], r["start"], r["step"]) for r in table}) == 512
    for name, word in [("full", book["groups"][role]["full"]), ("selected", w)]:
        mask, joint = grade(book, word)
        part = [r for r in table if r["gear"] == name]
        assert len(part) == 256
        assert sum(int(r["joint_credit"]) for r in part) == 2 * joint
        joint_per = [0] * 128
        for step in ("5fs", "1.25fs"):
            raw = gallery.study.f.score.Result.unpack(book["drawings"][word][step])
            ok = raw.robust
            scores = raw.rewards()
            assert len(scores) == 128
            sums = iter(raw.sums)
            block = [r for r in part if r["step"] == step]
            assert len(block) == 128
            for j, row in enumerate(block):
                assert row["role"] == role and row["wheel"] == "rim-" + word
                assert int(row["start"]) == j and int(row["opening"]) == j // 8
                assert row["motor"] == ("speed" if j % 8 < 4 else "torque")
                assert (
                    row["motion"]
                    == ("moving_forward", "moving_reverse", "cold_forward", "cold_reverse")[j % 4]
                )
                assert (
                    int(row["joint_pass"]) == (mask >> j) & 1
                    and int(row["step_credit"]) == scores[j]
                )
                if mask >> j & 1:
                    joint_per[j] += int(scores[j])
                assert [int(row["pass_" + str(k)]) for k in (650, 787.5, 925, 1062.5, 1200)] == [
                    (m >> j) & 1 for m in raw.masks
                ]
                expected = [str(v) for v in next(sums)] if ok >> j & 1 else [""] * 3
                assert [
                    row[k] for k in ("input_microeV", "work_microeV", "useful_microeV")
                ] == expected
        assert all(int(r["joint_credit"]) == joint_per[int(r["start"])] for r in part)
    return stamp


def validate_book(page, book):
    actual = page.evaluate("""()=>{
      const result=toothEffects(toothRecords), rows={};
      for(const [key,group] of Object.entries(result.families)){
        rows[key]=group.wheels.map(w=>{
          const r=result.scores[w];
          return [w,r.credit,r.robust,r.mask];
        });
      }
      for(const mutation of [
        b=>delete b.drawings['0'.repeat(16)],
        b=>b.drawings['0'.repeat(16)]['5fs'][0].pop(),
        b=>b.drawings['0'.repeat(16)]['5fs'][1]+='!',
        b=>b.decision=!b.decision,
        b=>b.scores['0'.repeat(16)].credit+=1,
        b=>b.separate['0'.repeat(16)]['5fs'].credit+=1,
        b=>b.groups.league.matched.push('0'.repeat(16)),
        b=>b.groups.league.sites[2].sums.credit+=1,
        b=>b.groups.league.paths.orders-=1
      ]){
        const copy=structuredClone(toothRecords);
        mutation(copy);
        let ok=false;
        try{toothEffects(copy);}catch{ok=true;}
        if(!ok)throw Error("Accepted inconsistent wheel");
      }
      return rows;
    }""")
    assert set(actual) == set(book["groups"])
    for name, table in actual.items():
        full = book["groups"][name]["full"]
        opts = (("0", digit) if digit != "0" else ("0",) for digit in full[::-1])
        words = ["".join(reversed(tup)) for tup in itertools.product(*opts)]
        assert len(words) == len(set(words)) == len(table)
        for word, (reported, credit, count, mask) in zip(words, table, strict=True):
            assert (
                word == reported
                and grade(book, word) == (int(mask, 16), credit)
                and int(mask, 16).bit_count() == count
            )


def wheel(page, book, word):
    label = " ".join(word[j : j + 4] for j in range(0, 16, 4))
    assert label in page.inner_text("#notice"), word
    count, credit = grade(book, word)
    assert int(page.inner_text("#passTotal").split()[0]) == count.bit_count()
    assert abs(float(page.inner_text("#credit")) - credit / 256000000) <= 0.0000005001
    assert page.locator("#map .flag").count() == 128
    assert page.locator("#map .kept,#map .gain").count() == count.bit_count()


def layout(page):
    page.evaluate(
        "()=>new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(()=>requestAnimationFrame(done))))"
    )
    overflow = page.evaluate("""()=>[...document.querySelectorAll('body *')]
        .filter(n=>n.clientWidth>3&&n.scrollWidth>n.clientWidth+1&&n.tagName!=="SELECT")
        .map(n=>[n.tagName,n.id||n.className,n.scrollWidth-n.clientWidth]).slice(0,8)""")
    assert not overflow, (page.viewport_size, overflow)
    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
    assert page.locator("#wheel").bounding_box()["width"] >= 270
    assert page.evaluate("""()=>[...document.querySelectorAll('#bars button')].every((n,i)=>{
       const line=n.children[1].getBoundingClientRect();
       const marker=n.children[1].lastChild, r=marker.getBoundingClientRect();
       const edge=marker.classList.contains("neg")?r.right:r.left;
       return Math.abs(edge-line.x-line.width/2)<.2 && r.height>=12;
    })""")
    assert page.evaluate("""()=>[...document.querySelectorAll('#teeth button')].every(b=>{
      const s=getComputedStyle(b.firstChild);
      return (s.color==='rgb(255, 255, 255)')===(b.getAttribute('aria-pressed')==='true');
    })""")


def session(browser, root, book, software=False):
    page = browser.new_page(
        offline=True,
        viewport=dict(width=1350, height=970),
        has_touch=software,
        reduced_motion="reduce",
    )
    problems = []
    page.on("pageerror", lambda error: problems.append(str(error)))
    page.on("console", lambda m: problems.append(m.text[:190]) if m.type == "error" else None)

    def reject(route):
        problems.append(route.request.url[:105])
        route.abort()

    page.route(re.compile(r"^https?://"), reject)
    if software:
        page.add_init_script("""{
          const get=HTMLCanvasElement.prototype.getContext;
          HTMLCanvasElement.prototype.getContext=function(type,...args){
              return type==="webgl2"?null:get.call(this,type,...args);
          };
        }""")
    try:
        page.set_default_timeout(25000)
        page.goto((root / "six-teeth.html").as_uri())
        assert not problems, problems
        page.wait_for_selector("#toothScale[style]")
        assert (
            page.evaluate("!!document.querySelector('#wheel canvas').getContext('webgl2')")
            != software
        )
        assert not page.locator("#problem").is_visible()
        assert page.evaluate("!window.cutTrials && !window.eightRecords")
        validate_book(page, book)
        for width in (320, 390, 560, 768, 940, 941, 1000, 1230, 1620, 1350):
            page.set_viewport_size(dict(width=width, height=1120))
            layout(page)
        marks = [all_wheels(page, book)]
        page.press("#toggle0", "End")
        assert page.evaluate("document.activeElement.id") == "toggle5"
        page.keyboard.press("Enter")
        page.press("#column0", "End")
        page.keyboard.press("Space")
        assert page.input_value("#position") == "15"
        page.select_option("#motor", "7")
        assert "Start 127" in page.inner_text("#startTitle")
        assert page.locator("#loads .ok,#loads .miss").count() == 20
        assert page.get_attribute("#permalink", "href") == "#gear-league-31-15-7-5-0"
        url = page.url
        page.goto(url + "#gear-league-31-15-7-5-719")
        page.wait_for_function("document.querySelector('#sequence').value==='719'")
        assert page.is_disabled("#next")
        assert page.get_attribute("#column15", "aria-pressed") == "true"
        page.click("#previous")
        assert page.input_value("#sequence") == "718"
        page.click("#inspect")
        assert page.get_attribute("#both", "aria-pressed") == "true"
        page.click("#showScore")
        page.click("#bar3")
        assert "site 11" in page.inner_text("#effectTitle")
        page.click("#without")
        assert page.get_attribute("#toggle3", "aria-pressed") == "false"
        page.click("#face")
        page.click("#stage0")
        wheel(page, book, "0" * 16)
        page.click("#stage6")
        wheel(page, book, book["groups"]["league"]["full"])
        page.click("#uniform")
        wheel(page, book, "0" * 16)
        page.click("#restore")
        assert page.is_disabled("#restore")
        blank = page.evaluate("window.nanoBlanks")
        lab = recipe.Library(
            stock.unpack(blank["driver"]),
            stock.unpack(blank["stock"]),
            np.asarray(blank["ring"]),
            np.asarray(blank["core"]),
            recipe.load()["references"],
        )
        for role in ("learned", "search", "local", "league"):
            page.select_option("#family", role)
            g = book["groups"][role]
            n = len(g["sites"])
            wheel(page, book, g["full"])
            assert page.locator("#sequence option").count() == g["paths"]["orders"]
            assert page.locator("#toggle" + str(n - 1)).get_attribute("aria-pressed") == "true"
            assert page.is_disabled("#simple") == (g["chosen"] is None)
            if g["chosen"] is not None:
                page.click("#simple")
                wheel(page, book, g["chosen"])
            page.click("#best")
            wheel(page, book, g["best"])
            page.click("#uniform")
            page.click("#toggle1")
            i, j = g["sites"][1]["site"], g["sites"][2 % n]["site"]
            w = "0" * i + g["full"][i] + "0" * (15 - i)
            wheel(page, book, w)
            page.click("#column15")
            page.click("#showFull")
            assert page.get_attribute("#showNow", "aria-pressed") == "false"
            page.click("#showNow")
            page.click("#focusX")
            wheel(page, book, w)
            flags = page.eval_on_selector_all("#map .flag", "cells=>cells.map(v=>v.classList[1])")
            wm = grade(book, w)[0]
            gm = grade(book, g["full"])[0]
            for m, v in enumerate(flags):
                assert v == (("fail", "loss"), ("gain", "kept"))[(wm >> m) & 1][(gm >> m) & 1]
            marks.append(readings(page, book, role, 2, w))
            marks.append(orders(page, book, role))
            chars = list(w)
            chars[i] = "X"
            chars[j] = "Y"
            row = dict(id=f"six-{role}-2-sites-{i}-{j}", drawing="".join(chars))
            marks.append(blind.check_files(page, blank, lab, row, w[i] + w[j], 15))
            layout(page)
        assert not problems, problems
        print(
            "Canvas" if software else "WebGL",
            "verified 69 wheels, 726 orders, 4 geometry exports",
            flush=True,
        )
        return marks
    finally:
        page.close()


def run(root, book):
    with sync_playwright() as pw:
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
            marks = session(browser, root, book)
            assert session(browser, root, book, True) == marks
        finally:
            browser.close()


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions for gallery checks")
    with (
        tempfile.TemporaryDirectory() as temp,
        zipfile.ZipFile(io.BytesIO(build_gallery.build())) as z,
    ):
        z.extractall(temp)
        root = Path(temp)
        run(root, publication(root))


if __name__ == "__main__":
    main()
