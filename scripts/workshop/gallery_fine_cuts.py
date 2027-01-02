"""Export only the measured refinements for the Two Cuts results viewer.

The blind game has no dependency on this module or its data. The two records
per gear each store five little-endian masks and one 24-bit credit for each
start passing all five loads. A zero credit can still be a successful start.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
import struct
from pathlib import Path

OUTPUT = Path("site/fine-trials.js")
REPORT = Path("reports/gallery-fine-cuts.json")
PREFIX = b"window.fineTrials = "
SOURCES = {
    "reports/fine-cuts.json": "7adb738c3a446ab77e0ebe1247c85bc720976392865b7ee600e5c53777dff930",
    "reports/fine-cuts.json.gz": "2035cab69f3b2f6421f67650737cc8e45fe242d18155cea1a6ac027059d305c3",
    "reports/fine-cuts-choices.json": "25c66ee51b23a93cfc2286d294a93a966017ddd8e7ab403ac85f9f9f2c830168",
    "reports/drive-modes.json": "5dfb19e4b28aa5a42af78579ccdd76150a12ee9ba39b140dcebe0d0e6bff18f6",
    "reports/brake-players.json": "954a92be442b81e804bd49c01774dfdd88cd82371687886675954d2636936caa",
    "reports/brake-drawings.json": "61abe7ecb644efef9c8f6e20e9394f69a83baaeb1a47bfbc1ad191f671ee479d",
    "reports/gallery-two-cuts-scores.json": "7bd1d96bd924ff126651fbb94f51706e5500ff71094ecba49f259f4659d71a6c",
}
ROLES = ("league", "supervised", "fixed", "local")
STEPS = ("5fs", "1.25fs")
LIMIT = 1_280_000
INPUT = 24_000_000
UNIT = 1_000_000


def encode(obj):
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode()


def signature(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > INPUT:
        raise ValueError("Missing or excessive input")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(raw):
    masks, codes, trace = raw
    if len(masks) != 5 or len(trace) != 64 or len(bytes.fromhex(trace)) != 32:
        raise ValueError("Incomplete fine record")
    live = (1 << 128) - 1
    data = bytearray()
    for text in masks:
        if len(text) != 32 or set(text) - set("0123456789abcdef"):
            raise ValueError("Invalid pass mask")
        bits = int(text, 16)
        live &= bits
        data.extend(bits.to_bytes(16, "little"))
    values = base64.b64decode(codes, validate=True)
    if len(values) != 12 * live.bit_count():
        raise ValueError("Missing work measurements")
    scores = {}
    for i in range(128):
        if live >> i & 1:
            a, b, c = struct.unpack_from("<III", values, len(scores) * 12)
            if not (0 < a <= 400 * UNIT and 0 <= c <= b and b * 1000 <= a * 1011 + 2011):
                raise ValueError("Invalid supply or work")
            scores[i] = min(UNIT, (c * UNIT + a // 2) // a)
            data.extend(scores[i].to_bytes(3, "little"))
    return bytes(data), scores


def pack(raw, words):
    if len(words) != len(set(words)) or set(raw) != set(words) | {"0" * 16} or "0" * 16 in words:
        raise ValueError("Different collection of submitted wheels")
    totals = {}
    body = []
    for word in words:
        if len(word) != 16 or set(word) - set("0123") or set(raw[word]) != set(STEPS):
            raise ValueError("Incomplete steps or invalid wheel")
        chunks = []
        a, b = (record(raw[word][t]) for t in STEPS)
        for data, _ in (a, b):
            chunks.append(base64.b64encode(data).decode("ascii"))
        body.append([word, *chunks])
        first, last = a[1], b[1]
        joint = {i: first[i] + last[i] for i in first.keys() & last.keys()}
        totals[word] = {STEPS[0]: first, STEPS[1]: last, "joint": joint}
    return body, totals


def total(credits, drive="all"):
    if drive not in ("speed", "torque", "all"):
        raise ValueError("Motor")
    hits = [
        q
        for row in credits
        for j, q in row.items()
        if drive == "all" or (j % 8 < 4) == (drive == "speed")
    ]
    return [len(hits), sum(hits)]


def rollup(totals, answers, scores, modes):
    check = {}
    for key, wheels in answers.items():
        check[key] = {}
        for step in ("20fs", *STEPS, "joint"):
            z = scores[step]["players"][key]
            expected = [z["robust"], z["credit"]]
            check[key][step] = expected
            if step != "20fs":
                rows = [totals[w][step] for w in wheels]
                if expected != total(rows):
                    raise ValueError("Changed start totals")
            if step in ("joint", "20fs"):
                for drive in ("speed", "torque"):
                    v = modes[step][drive]["actors"][key]
                    stats = [v["robust"], v["credit"]]
                    if step == "joint" and stats != total(rows, drive):
                        raise ValueError("Wrong motor credit")
                    check[key][step + "-" + drive] = stats
    return check


def build():
    docs = {}
    for name, stamp in SOURCES.items():
        path = Path(name)
        if signature(path) != stamp:
            raise ValueError("Different source " + name)
        if name.endswith(".gz"):
            with gzip.open(path, "rb") as stream:
                data = stream.read(INPUT + 1)
            if len(data) > INPUT:
                raise ValueError("Excessive record")
            docs[path.name] = json.loads(data)
        else:
            docs[path.name] = json.loads(path.read_bytes())
    grades = docs["fine-cuts.json"]
    drives = docs["drive-modes.json"]
    earlier = docs["gallery-two-cuts-scores.json"]
    ballots = docs["brake-players.json"]["votes"]["test"]
    drafts = docs["brake-drawings.json"]["drafts"]["test"]
    plan = docs["fine-cuts-choices.json"]
    if (
        grades["archive"] != SOURCES["reports/fine-cuts.json.gz"]
        or grades["choices"] != SOURCES["reports/fine-cuts-choices.json"]
        or drives["refinement"] != SOURCES["reports/fine-cuts.json"]
        or signature(Path("site/cut-trials.js")) != earlier["sha256"]
        or len(drafts) != 480
        or len(set(drafts)) != 480
    ):
        raise ValueError("Mismatched screen and refinement")
    answers = {
        key: [
            q.replace("X", v[0]).replace("Y", v[1])
            for q, v in zip(drafts, ballots[key], strict=True)
        ]
        for key in ROLES
    }
    words = sorted({w for rows in answers.values() for w in rows})
    if len(words) != 1092 or set(words) | {"0" * 16} != set(plan["measure"]):
        raise ValueError("Wrong candidate list")
    raw = docs["fine-cuts.json.gz"]
    body, totals = pack(raw, words)
    check = rollup(totals, answers, grades["scores"], drives["fields"])
    summary = dict(
        wheels=len(words),
        starts=len(words) * 128,
        launches=len(words) * 1280,
        robust=sum(len(z["joint"]) for z in totals.values()),
        compared=480,
    )
    packed = dict(version=1, order=list(ROLES), check=check, rows=body)
    payload = PREFIX + encode(packed) + b";\n"
    if len(payload) > LIMIT or b"<" in payload:
        raise ValueError("Invalid refinement bundle")
    receipt = dict(
        version=1,
        sources=SOURCES,
        program=signature(Path(__file__)),
        bytes=len(payload),
        sha256=hashlib.sha256(payload).hexdigest(),
        panels=summary,
        check=check,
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
