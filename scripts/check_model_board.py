"""Check the offline comparison, pairing, keyboard controls and downloads in Chromium."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from playwright.sync_api import sync_playwright

PAGE = Path("examples/benchmark/models.html")
REPORT = Path("reports/model-board.json")
DESIGN = ("inspect_design", "preserve")


def read(page, report):
    raw = page.read_bytes()
    meta = json.loads(report.read_bytes())
    assert len(raw) == meta["bytes"] and hashlib.sha256(raw).hexdigest() == meta["page"]
    content = raw.split(b'<script type="application/json" id="source">', 1)[1].split(
        b"</script>", 1
    )[0]
    assert hashlib.sha256(content).hexdigest() == meta["packed"]
    d = json.loads(content)
    assert len(d["panels"]) == 9 and d["report"] == meta["report"]
    assert sum(e["prompts"] for e in d["panels"].values()) == 9024
    return d


def action(row, i):
    hit = row["choices"][i]
    old = int(row["initial"], 16)
    final = int(row["final"][str(hit)], 16)
    more = (~old & final).bit_count()
    less = (old & ~final).bit_count()
    tooth = hit // 3
    before = row["word"]
    other = [d for d in "0123" if d != before[tooth]][hit % 3]
    word = before[:tooth] + other + before[tooth + 1 :]
    return dict(move=hit, word=word, gained=more, lost=less, win=not less and more > 0)


def checked_download(page, control):
    with page.expect_download() as pending:
        page.locator("#" + control).click()
    obj = pending.value
    assert obj.failure() is None
    with obj.path().open(encoding="utf-8", newline="") as data:
        if obj.suggested_filename.endswith(".json"):
            return json.load(data)
        return list(csv.DictReader(data))


def verify_choices(browser, rows):
    """Independently compare all 14 x 14 player pairs on every question."""

    def bits(r):
        old = int(r["initial"], 16)
        out = {}
        for k, v in r["final"].items():
            new = int(v, 16)
            out[int(k)] = old != new and old & new == old
        return [out[k] for k in r["choices"]]

    wins = list(zip(*(bits(r) for r in rows), strict=True))
    choices = list(zip(*(r["choices"] for r in rows), strict=True))
    assert len(wins) == len(choices) == 14
    truth = []
    for i, a in enumerate(wins):
        for j, b in enumerate(wins):
            common = sum(x and y for x, y in zip(a, b, strict=True))
            changed = sum(x != y for x, y in zip(choices[i], choices[j], strict=True))
            truth.append(
                [
                    sum(a) - common,
                    sum(b) - common,
                    common,
                    len(rows) - sum(a) - sum(b) + common,
                    changed,
                ]
            )
    observed = browser.evaluate("""() => {
      const out=[]
      for(let i=0;i<14;i++)for(let j=0;j<14;j++){
        const {counts:t,moved}=sweep(events[state.task].drafts,i,j)
        out.push([t.a,t.b,t.c,t.n,moved])
      }
      return out
    }""")
    assert truth == observed


def track(page, doc, name):
    group = doc["panels"][name]
    rows = group["drafts"]
    assert len(rows) == 2048
    page.locator(f'button[data-task="{name}"]').click()
    verify_choices(page, rows)
    page.select_option("#left", "0")
    page.select_option("#right", "12")
    details = checked_download(page, "exportPair")
    assert len(details) == len(rows)
    hits = []
    for item, row in zip(details, rows, strict=True):
        assert (item["task"], item["draft"], item["word"]) == (name, row["id"], row["word"])
        assert int(item["working_before"]) == int(row["initial"], 16).bit_count()
        assert item["report_sha256"] == doc["report"]
        part = []
        for letter, i in [("A", 0), ("B", 12)]:
            answer = action(row, i)
            assert item[letter + "_player"] == group["rows"][i][0]
            for column, k in (
                ("proposal", "move"),
                ("drawing", "word"),
                ("gained", "gained"),
                ("lost", "lost"),
            ):
                assert item[letter + "_" + column] == str(answer[k])
            assert int(item[letter + "_win"]) == int(answer["win"])
            part.append(answer["win"])
        hits.append(("n", "b", "a", "c")[2 * part[0] + part[1]])
    counts = Counter(hits)
    for k in "abcn":
        selector = page.locator(f'button[data-filter="{k}"]')
        assert int(selector.locator("strong").inner_text().replace(",", "")) == counts[k]
        if not counts[k]:
            assert selector.is_disabled()
            continue
        selector.click()
        assert page.locator("#draft option").count() == counts[k]
        assert page.locator("#draft").input_value() == str(hits.index(k))
    page.click("#clear")
    page.select_option("#draft", "2047")
    page.click("#next")
    assert page.locator("#draft").input_value() == "0"
    page.click("#prev")
    assert page.locator("#draft").input_value() == "2047"
    row = rows[-1]
    choice = checked_download(page, "exportDraft")
    assert choice["id"] == row["id"] and choice["before"] == row["initial"]
    assert (
        choice["questions_sha256"] == group["source"] and choice["report_sha256"] == doc["report"]
    )
    for i, v in zip([0, 12], choice["players"], strict=True):
        assert all(v[k] == value for k, value in action(row, i).items())
        assert v["player"] == group["rows"][i][0] and row["final"][str(v["move"])] == v["after"]
    page.click("#swap")
    assert page.locator("#left").input_value() == "12"
    assert page.locator("#draft").input_value() == "2047"
    page.click("#swap")
    for grid, p in [("A", 0), ("B", 12)]:
        values = page.locator("#grid" + grid).evaluate(
            """e=>Object.fromEntries(Array.from(e.querySelectorAll("button"),b=>[b.dataset.pos,b.dataset.value]))"""
        )
        before = int(row["initial"], 16)
        after = int(row["final"][str(row["choices"][p])], 16)
        assert len(values) == 128
        for i in range(128):
            old = before >> i & 1
            new = after >> i & 1
            assert values[str(i)] == ("0", "+", "−", "1")[2 * old + new]
    page.locator('#gridA button[data-pos="0"]').focus()
    page.keyboard.press("ArrowRight")
    page.keyboard.press("ArrowDown")
    assert page.locator("#startNote").inner_text().startswith("Start 9 ")
    assert page.locator('.hot[data-pos="9"]').count() == 2
    page.select_option("#left", "12")
    assert page.locator('[data-filter="a"]').is_disabled()
    assert page.locator('[data-filter="b"]').is_disabled()
    page.select_option("#left", "0")
    print(name, len(details), counts)


def check(target, receipt):
    doc = read(target, receipt)
    source = target.resolve().as_uri()
    with sync_playwright() as play:
        browser = play.chromium.launch(
            headless=True,
            args=[
                "--disable-background-networking",
                "--disable-gpu",
                "--disable-dev-shm-usage",
                "--no-first-run",
            ],
        )
        context = browser.new_context(
            accept_downloads=True, offline=True, viewport={"width": 1360, "height": 920}
        )
        page = context.new_page()
        page.set_default_timeout(15000)
        traffic = []
        errors = []
        page.on("request", lambda req: traffic.append(req.url))
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.goto(source)
        assert not errors, errors
        assert page.locator("#left option").count() == page.locator("#right option").count() == 14
        assert page.locator("#scores tr").count() == 9
        assert page.locator("#previewNote").is_visible() == bool(doc.get("fixture"))
        all_scores = checked_download(page, "exportScores")
        assert len(all_scores) == 126
        for k, info in doc["panels"].items():
            batch = [x for x in all_scores if x["event"] == k]
            assert len(batch) == 14
            for saved, row in zip(batch, info["rows"], strict=True):
                assert (saved["player"], float(saved["score"]), saved["answers_sha256"]) == tuple(
                    row
                )
                assert saved["questions_sha256"] == info["source"]
                assert saved["higher_is_better"] == str(info["higher"]).lower()
                assert int(saved["groups"]) == info["groups"]
            x = info["rows"][0][1]
            y = info["rows"][12][1]
            better = "tie" if x == y else ("a" if (x > y) == info["higher"] else "b")
            assert (
                page.locator(f'tr[data-event="{k}"] td:last-child').get_attribute("data-won")
                == better
            )
        for k in DESIGN:
            track(page, doc, k)
        page.select_option("#left", "5")
        page.select_option("#right", "13")
        page.locator("#method details summary").last.click()
        for width in (1440, 1160, 1024, 861, 820, 768, 641, 560, 412, 390, 360, 320):
            page.set_viewport_size({"width": width, "height": 970})
            issues = page.evaluate("""() => {
              const list=[...document.querySelectorAll("main,button,h1,h2,h3,p,th,td,span,figcaption,pre,section,#scores")].filter(e=>e.clientWidth&&e.scrollWidth>e.clientWidth+1)
              return [document.documentElement.scrollWidth-innerWidth,list.slice(0,4).map(e=>[e.tagName,e.id,e.className,e.scrollWidth-e.clientWidth])]
            }""")
            assert issues == [0, []], (width, issues)
        page.locator("#map").click(position={"x": 2, "y": 2})
        assert page.locator("#draft").input_value() == "0"
        browser.close()
        assert not errors, errors
        assert traffic == [source], traffic
        print("126 scores, 392 matched comparisons, two draft tables, 12 widths, offline")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--page", type=Path, default=PAGE)
    p.add_argument("--receipt", type=Path, default=REPORT)
    args = p.parse_args()
    check(args.page, args.receipt)


if __name__ == "__main__":
    main()
