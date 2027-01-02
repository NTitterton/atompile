"""Pack the scored Two Cuts browser. The editor uses only the separate blind drawing file.

The payload preserves every pass bit and every rounded supply, work and uniform-work
sum in the public release. Its ordering matches the first occurrence of each wheel.
Run from the repository root with python -m scripts.workshop.gallery_two_cuts_scores.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path

from examples.benchmark import two_cuts as game

OUTPUT = Path("site/cut-trials.js")
REPORT = Path("reports/gallery-two-cuts-scores.json")
STOCK = Path("site/blanks.js")
APP = Path("site/cut-credit.js")
PREFIX = b"window.cutTrials = "
BRACKETS = (b"window.nanoBlanks = ", b";\n")
LIMIT = 19_500_000
LOADS = [650, 787.5, 925, 1062.5, 1200]
SIZES = {"test": 7680, "repeat": 1129}


def encode(obj):
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode()


def signature(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > game.MAX:
        raise ValueError("Missing or excessive input")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pack(records, words):
    """Five 16-byte little-endian masks and a stream of three uint32 fields per shared start."""
    if not words or len(set(words)) != len(words) or len(records) != len(words):
        raise ValueError("Wrong number of distinct wheels")
    data = bytearray()
    credit = robust = passes = 0
    for word, (name, record) in zip(words, records, strict=True):
        if name != word:
            raise ValueError("Wrong wheel order")
        columns, count = game.outcome(record)
        credit += sum(columns)
        robust += count
        for mask in record[0]:
            bits = int(mask, 16)
            passes += bits.bit_count()
            data.extend(bits.to_bytes(16, "little"))
        data.extend(base64.b64decode(record[1], validate=True))
    if len(data) != 80 * len(words) + 12 * robust:
        raise ValueError("Missing energy or flag")
    return dict(
        records=base64.b64encode(data).decode(), credit=credit, robust=robust, passes=passes
    )


def summary(table, answers, inspections):
    scores = game.score(table, answers, inspections)
    return [scores[k] for k in ("credit", "robust", "best", "sole_best")] + [
        scores["inspection"]["total"]
    ]


def bundle(drafts, records, designers, inspectors, table):
    words = list(dict.fromkeys(game.fill(w, k) for w in drafts for k in game.CODES))
    body = pack(records, words)
    oracle = [game.CODES[max(range(16), key=lambda i: sum(row[i][0]))] for row in table]
    expected = {
        k: summary(table, a, inspectors["league"])
        for k, a in (designers | {"oracle": oracle}).items()
    }
    return dict(
        **body, drawings="".join(drafts), designers=designers, inspectors=inspectors, check=expected
    )


def build():
    # All scientific inputs are pinned by the independent public grader.
    required = {
        "brake-drawings.json",
        "brake-tasks.json",
        "brake-players.json",
        "brake-results.json",
        "brake-test.json",
        "brake-rims.json",
        "brake-test.json.gz",
        "brake-rims.json.gz",
    }
    if set(game.PINS) != required:
        raise ValueError("Wait for the scored public panel")
    pinned = {"reports/" + f: v for f, v in game.PINS.items() if f != "brake-tasks.json"}
    pinned["configs/five-brake-design.json"] = game.PIN
    for path, pin in pinned.items():
        if signature(Path(path)) != pin:
            raise ValueError("Changed measurement " + path)
    for src in (
        STOCK,
        APP,
        Path("examples/benchmark/two_cuts.py"),
        Path("src/atompile/cut_prompt.py"),
    ):
        pinned[str(src)] = signature(src)
    raw = STOCK.read_bytes()
    a, z = BRACKETS
    if len(raw) > 980000 or not raw.startswith(a) or not raw.endswith(z):
        raise ValueError("Unknown stock file")
    stock = json.loads(raw[len(a) : -len(z)])
    draws = game.drawings()
    report = game.read("brake-results.json")
    choices = game.read("brake-players.json")
    panels = {}
    stats = {}
    for split, label in (("test", "test"), ("repeat", "rims")):
        drafts = draws[split]
        if stock["panels"][split] != [
            dict(id=game.ident(split, j), drawing=w) for j, w in enumerate(drafts)
        ]:
            raise ValueError("Wrong blank gears")
        table = game.truth(split, drafts)
        audit = game.verify(split, table, choices, report)
        records = game.read("brake-" + label + ".json.gz")
        panel = bundle(
            drafts, records, choices["votes"][split], choices["challenges"][split], table
        )
        if len(records) != SIZES[split]:
            raise ValueError("Wrong wheel count")
        stats[split] = dict(
            **audit, wheels=len(records), **{k: panel[k] for k in ("passes", "robust", "credit")}
        )
        panels[split] = panel
    data = dict(version=1, step_fs=20, sources=pinned, loads=LOADS, panels=panels)
    payload = PREFIX + encode(data) + b";\n"
    if b"<" in payload or len(payload) > LIMIT:
        raise ValueError("Invalid data file")
    receipt = dict(
        version=1,
        sources=pinned,
        program=signature(Path(__file__)),
        bytes=len(payload),
        sha256=hashlib.sha256(payload).hexdigest(),
        panels=stats,
        starts=sum(SIZES.values()) * 128,
        launches=sum(SIZES.values()) * 640,
    )
    return payload, encode(receipt) + b"\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    raw, receipt = build()
    for path, data in ((OUTPUT, raw), (REPORT, receipt)):
        if args.verify:
            if signature(path) != hashlib.sha256(data).hexdigest():
                raise ValueError("Changed " + path.name)
        else:
            with path.open("xb") as f:
                f.write(data)
    print(len(raw), "bytes", json.loads(receipt)["panels"])


if __name__ == "__main__":
    main()
