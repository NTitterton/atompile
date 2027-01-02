"""Verify every Two Cuts outcome and model match in the offline gallery using Chromium."""

from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
import re
import struct
import tempfile
import zipfile
from pathlib import Path

import numpy as np
from playwright.sync_api import sync_playwright

from atompile import tooth_recipe as recipe
from examples.benchmark import two_cuts as game
from scripts import build_gallery
from scripts import check_gallery_two_cuts as blind
from scripts.workshop import gallery_two_cuts as stock

# Fixed-width audit image of all 128 starts for every unique drawing.
# JS reads through the same interface as the controls. Python uses the raw records.
HASH = r"""async key=>{
  const c=window.cutCredit,p=c.panel(key,window.nanoBlanks,window.cutTrials);
  const unique=new Map();
  for(const row of p.groups)for(const gear of row.gears)unique.set(gear.word,gear);
  const image=new DataView(new ArrayBuffer(17*128*unique.size));
  let offset=0;
  for(const gear of unique.values())for(let i=0;i<128;i++){
    image.setUint8(offset++,gear.pass[i]);
    const amounts=gear.energy(i);
    if((amounts!==null)!==(gear.pass[i]===31))throw Error("Missing sum");
    for(const v of [gear.credit[i],...(amounts??[0,0,0])]){
      image.setUint32(offset,v,true);offset+=4;
    }
  }
  const digest=new Uint8Array(await crypto.subtle.digest("SHA-256",image.buffer));
  const scores={};
  for(const [d,answers] of Object.entries(p.players)){
    for(const [j,openings] of Object.entries(p.inspectors)){
      const {rows,...result}=c.match(p.groups,answers,openings);
      scores[d+"/"+j]=result;
    }
  }
  return {digest:Array.from(digest,v=>v.toString(16).padStart(2,"0")).join(""),scores};
}"""


def unpack(record):
    masks = [int(v, 16) for v in record[0]]
    triples = iter(struct.iter_unpack("<III", base64.b64decode(record[1], validate=True)))
    result = []
    for i in range(128):
        flag = sum(((mask >> i) & 1) << j for j, mask in enumerate(masks))
        if flag == 31:
            s, w, u = next(triples)
            result.append((flag, min(1_000_000, (2_000_000 * u + s) // (2 * s)), s, w, u))
        else:
            result.append((flag, 0, 0, 0, 0))
    assert next(triples, None) is None
    return result


def reference(split, records, table, designers, inspectors):
    oracle = [game.CODES[max(range(16), key=lambda k: sum(row[k][0]))] for row in table]
    scores = {
        d + "/" + i: game.score(table, a, o)
        for d, a in (designers | {"oracle": oracle}).items()
        for i, o in inspectors.items()
    }
    h = hashlib.sha256()
    for _, r in records:
        h.update(b"".join(struct.pack("<BIIII", *t) for t in unpack(r)))
    return dict(
        split=split,
        table=table,
        records=dict(records),
        designers=designers,
        inspectors=inspectors,
        audit=dict(digest=h.hexdigest(), scores=scores),
    )


def published():
    drafts = game.drawings()
    choices = game.read("brake-players.json")
    report = game.read("brake-results.json")
    refs = {}
    for split, name in (("test", "test"), ("repeat", "rims")):
        table = game.truth(split, drafts[split])
        game.verify(split, table, choices, report)
        refs[split] = reference(
            split,
            game.read("brake-" + name + ".json.gz"),
            table,
            choices["votes"][split],
            choices["challenges"][split],
        )
    return refs


def upload(page, raw, role, success):
    with page.expect_file_chooser() as chooser:
        page.click("#readChallenge" if role else "#readDesign")
    chooser.value.set_files(dict(name="mine.jsonl", mimeType="application/x-ndjson", buffer=raw))
    page.wait_for_function("""()=>!document.querySelector('#readDesign').disabled""")
    assert page.locator("#message.error").count() == int(not success), page.inner_text("#message")


def launch_file(page, draft, code, ref):
    expected = game.fill(draft["drawing"], code)
    name, raw = blind.download(page, "trialsCsv")
    assert name == draft["id"] + "-" + code + "-starts.csv"
    lines = list(csv.reader(io.StringIO(raw.decode())))
    assert lines[0][8:13] == ["pass_" + str(v) + "_pN_nm" for v in [650, 787.5, 925, 1062.5, 1200]]
    assert len(lines) == 129
    for i, (row, reference) in enumerate(
        zip(lines[1:], unpack(ref["records"][expected]), strict=True)
    ):
        flag, value, s, w, u = reference
        assert row[:5] == [draft["id"], draft["drawing"], *code, str(i)]
        assert row[5:8] == [
            str(i // 8),
            ("speed", "torque")[(i % 8) // 4],
            ("moving_forward", "moving_reverse", "cold_forward", "cold_reverse")[i % 4],
        ]
        assert row[8:14] == [str(flag >> k & 1) for k in range(5)] + [str(int(flag == 31))]
        assert row[14:17] == ([str(s), str(w), str(u)] if flag == 31 else ["", "", ""])
        assert row[17:] == [str(value), "1000000"]


def summary_file(page, ref, drafts, actions, other, inspect, mine):
    name, raw = blind.download(page, "scoresCsv")
    assert name == "two-cuts-" + ref["split"] + "-panel.csv"
    lines = list(csv.DictReader(io.StringIO(raw.decode())))
    assert len(lines) == len(drafts)
    for i, (line, draft, a, b, k, row) in enumerate(
        zip(lines, drafts, actions, other, inspect, ref["table"], strict=True)
    ):
        assert (
            line["id"] == draft["id"] == game.ident(ref["split"], i)
            and line["drawing"] == draft["drawing"]
        )
        assert line["designer_a"] == line["inspector"] == ("mine" if mine else "league")
        assert int(line["opening"]) == k and line["designer_b"] == (
            "league" if mine else "supervised"
        )
        assert (
            int(line["score_divisor"]) == game.UNIT and int(line["opening_divisor"]) == game.OPENING
        )
        assert int(line["best_credit"]) == max(sum(v) for v, _ in row)
        for player, choice in (("a_", a), ("b_", b)):
            assert line[player + "X"] + line[player + "Y"] == choice
            score = game.score([row], [choice], [k])
            assert int(line[player + "credit"]) == score["credit"]
            assert int(line[player + "robust"]) == score["robust"]
            assert int(line[player + "rank"]) == score["rank"]
            assert int(line[player + "loss_found"]) == score["inspection"]["total"]
            assert int(line[player + "max_loss"]) == round(
                score["inspection"]["worst"] * game.OPENING
            )
            assert int(line[player + "opening_credit"]) == row[game.CODES.index(choice)][0][k]


def import_files(page, ref, drafts):
    split = ref["split"]
    n = len(drafts)
    actions = [game.CODES[(j * 7 + 3) % 16] for j in range(n)]
    openings = [(i + 1) % 16 for i in range(n)]
    answers = game.submission(split, actions).splitlines()
    # Valid JSONL may use a different line order, escaped field names and CRLF.
    raw = b"\r\n".join(reversed(answers)).replace(b'"id"', b'"\\u0069d"', 1)
    assert game.decode(raw, split) == actions
    upload(page, raw, False, True)
    assert page.input_value("#playerA") == "mine"
    assert page.input_value("#playerB") == "league"
    upload(page, game.submission(split, openings, True), True, True)
    assert page.input_value("#opponent") == "mine"
    score = game.score(ref["table"], actions, openings)
    assert abs(float(page.inner_text("#AScore")) - score["mean"]) <= 0.00000051
    assert abs(float(page.inner_text("#ALoss")) - score["inspection"]["regret"]) <= 0.0000051
    name, before = blind.download(page, "scoresCsv")
    first = answers[0]
    bads = [
        answers[:-1],
        [answers[1], *answers[1:]],
        [b'{"\\u0069d":"duplicate",' + first[1:], *answers[1:]],
        [b'{"extra":0,' + first[1:], *answers[1:]],
        [first.replace(b'"03"', b"3"), *answers[1:]],
        [b" " * 4097 + first, *answers[1:]],
        [b"\xef\xbb\xbf" + first, *answers[1:]],
        [b"\xff" + first, *answers[1:]],
    ]
    for bad in bads:
        upload(page, b"\n".join(bad), False, False)
    ins = game.submission(split, openings, True)
    for x in (b"1.0", b"1e0", b"true", b'"1"', b"16"):
        malformed = ins.replace(b'"answer":1,', b'"answer":' + x + b",", 1)
        assert malformed != ins
        upload(page, malformed, True, False)
    assert blind.download(page, "scoresCsv") == (name, before)
    summary_file(page, ref, drafts, actions, ref["designers"]["league"], openings, True)
    page.click("#forget")
    assert not page.locator('option[value="mine"]').count()


def exercise(browser, root, refs, software=False):
    page = browser.new_page(
        offline=True,
        viewport={"width": 1360, "height": 1050},
        has_touch=software,
        reduced_motion="reduce",
    )
    errors = []
    page.on("pageerror", lambda x: errors.append(str(x)[:180]))
    page.on("console", lambda x: errors.append(x.text[:180]) if x.type == "error" else None)

    def offline(route):
        errors.append(route.request.url[:150])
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
        page.set_default_timeout(20000)
        page.goto((root / "cut-results.html").as_uri())
        assert not errors, errors[:3]
        assert page.evaluate(
            "Array.from(document.querySelectorAll('[id]'),n=>n.id).every((v,i,a)=>a.indexOf(v)===i)"
        )
        page.wait_for_selector("#toothScale[style]")
        assert (
            page.evaluate("!!document.querySelector('#wheel canvas').getContext('webgl2')")
            != software
        )
        data = json.loads((root / "blanks.js").read_bytes()[len(stock.PREFIX) : -2])
        lab = recipe.Library(
            stock.unpack(data["driver"]),
            stock.unpack(data["stock"]),
            np.asarray(data["ring"]),
            np.asarray(data["core"]),
            recipe.load()["references"],
        )
        marker = []
        for split in game.SPLITS:
            ref = refs[split]
            page.click("#" + split)
            assert page.evaluate(HASH, split) == ref["audit"]
            drafts = data["panels"][split]
            actions = ref["designers"]["league"]
            inspected = ref["inspectors"]["league"]
            summary_file(
                page, ref, drafts, actions, ref["designers"]["supervised"], inspected, False
            )
            assert page.inner_text("#drawingId") == drafts[0]["id"]
            page.select_option("#metric", "open")
            for j in range(16):
                expected = ref["table"][0][j][0][inspected[0]] / game.OPENING
                assert abs(float(page.inner_text(f"#cut{j} strong")) - expected) < 0.000051
            page.select_option("#metric", "success")
            for j in range(16):
                assert int(page.inner_text(f"#cut{j} strong")) == ref["table"][0][j][1]
            page.select_option("#metric", "score")
            page.click("#pickA")
            marker.append(blind.check_files(page, data, lab, drafts[0], actions[0], inspected[0]))
            launch_file(page, drafts[0], actions[0], ref)
            page.click("#face")
            blind.check_image(page)
            page.click("#next")
            page.click("#cut15")
            page.click("#start14")
            page.click("#launch6")
            assert page.inner_text("#energy").startswith("Start 118 ")
            launch_file(page, drafts[1], "33", ref)
            marker.append(blind.check_files(page, data, lab, drafts[1], "33", 14))
            if split == "test":
                page.locator("#siblings button").last.click()
                assert page.inner_text("#drawingId") != drafts[1]["id"]
            else:
                assert page.locator("#siblings button").count() == 0
            page.select_option("#filter", "plus")
            scores = [
                sum(row[game.CODES.index(a)][0]) - sum(row[game.CODES.index(b)][0])
                for row, a, b in zip(
                    ref["table"], actions, ref["designers"]["supervised"], strict=True
                )
            ]
            assert int(page.input_value("#jump")) == scores.index(max(scores))
            page.select_option("#playerB", "league")
            assert float(page.inner_text("#difference")) == 0
            page.select_option("#filter", "different")
            assert page.is_visible("#none") and page.is_hidden("#worktop")
            page.click("#restore")
            page.select_option("#playerB", "oracle")
            assert int(page.inner_text("#BBest")) == len(drafts)
            page.select_option("#playerB", "supervised")
            import_files(page, ref, drafts)
            for w in (320, 390, 550, 768, 895, 980, 1024, 1360):
                page.set_viewport_size(dict(width=w, height=1050))
                blind.layout(page)
            print(
                "2D" if software else "WebGL",
                split,
                len(ref["records"]),
                "gears",
                len(ref["audit"]["scores"]),
                "matches",
                flush=True,
            )
        assert not errors, errors[:4]
        return marker
    finally:
        page.close()


def run(root, refs):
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
            marks = exercise(browser, root, refs)
            assert exercise(browser, root, refs, True) == marks
        finally:
            browser.close()


def main():
    if not __debug__:
        raise RuntimeError("Run with checks enabled")
    refs = published()
    with (
        tempfile.TemporaryDirectory() as temp,
        zipfile.ZipFile(io.BytesIO(build_gallery.build())) as z,
    ):
        z.extractall(temp)
        run(Path(temp), refs)


if __name__ == "__main__":
    main()
