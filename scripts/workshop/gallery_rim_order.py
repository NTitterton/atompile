"""Export the two finer resolutions of all 1,129 orientations in the repeating panel."""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
import struct
from pathlib import Path

from scripts.workshop import gallery_fine_cuts as fine

OUTPUT = Path("site/rim-fields.js")
REPORT = Path("reports/gallery-rim-order.json")
PREFIX = b"window.rimFields = "
SOURCES = {
    "reports/rim-survey-plan.json": "977b41a00f0f513fdcf8295d9af03e30722e147fd2078e155960541ff3898048",
    "reports/rim-survey.json": "05c17d7d922c795b2164af18ca26508b4938378bb62532885561106ddc9656a2",
    "reports/rim-survey.json.gz": "aa8aa84b7b14db7ecc0a83ce2cbdd4ec8ef163db1405bf4ab98f70da1706c04c",
    "reports/brake-refined.json": "f673520ba47deedb7740276dd8bd09928446d25f369e7c200ac41eb5d55108d1",
    "reports/brake-refined.json.gz": "2ffe09d369a8fc19017e542d64caa4568c87fd0ed82edebbefe9fbad54ec6e45",
    "reports/brake-rims.json": "91806afdd368a3e5bba3ab821509654ebc3c5169e9de48161e4bd898d3adeab0",
    "reports/brake-rims.json.gz": "40af926ea1bc91544809b2d2f2f7f7289c6d0f2e67f027d93afa03aa46b7bbc6",
    "reports/gallery-fine-cuts.json": "eb43e04e7c06340c8779832f94fd0d7080703ce45e1d99be7ab35d94b5db05be",
}
STEPS = fine.STEPS
REF = "0" * 16
LIMIT = 1_300_000
INPUT = fine.INPUT
signature = fine.signature
encode = fine.encode


def sources():
    docs = {}
    for name, expected in SOURCES.items():
        path = Path(name)
        if signature(path) != expected:
            raise ValueError("Changed source " + name)
        if name.endswith(".gz"):
            with gzip.open(path, "rb") as stream:
                raw = stream.read(INPUT + 1)
            if len(raw) > INPUT:
                raise ValueError("Excessive record")
        else:
            raw = path.read_bytes()
        docs[path.name] = json.loads(raw)
    if signature(Path(fine.__file__)) != docs["gallery-fine-cuts.json"]["program"]:
        raise ValueError("Different pass encoding")
    return docs


def inventory(docs):
    plan = docs["rim-survey-plan.json"]
    report = docs["rim-survey.json"]
    first = docs["brake-refined.json.gz"]
    final = docs["rim-survey.json.gz"]
    coarse = dict(docs["brake-rims.json.gz"])
    words = set(coarse)
    if (
        len(words) != 1129
        or len(docs["brake-rims.json.gz"]) != 1129
        or words != set(first) | set(final)
        or set(report["tables"]) != words
        or set(first) != set(plan["known"])
        or set(final) != set(plan["measure"])
        or len(first) != 26
        or len(final) != 1104
        or set(first) & set(final) != {REF}
        or first[REF] != final[REF]
        or docs["brake-refined.json"]["nominations"] != report["prior"]
        or report["plan"] != SOURCES["reports/rim-survey-plan.json"]
        or plan["refined"] != SOURCES["reports/brake-refined.json"]
        or plan["coarse"] != SOURCES["reports/brake-rims.json"]
        or report["repeated"] != report["recorded"]
        or report["recorded"] != len(final) * 1280
    ):
        raise ValueError("Two disjoint measurement sets with one shared control required")
    for k in ("brake-rims", "brake-refined", "rim-survey"):
        if docs[k + ".json"]["archive"] != SOURCES["reports/" + k + ".json.gz"]:
            raise ValueError("Changed raw measurements")
    return coarse, first | final


def amounts(row):
    data, credits = fine.record(row)
    values = struct.iter_unpack("<III", base64.b64decode(row[1], validate=True))
    pairs = {i: (w, s) for i, (s, _, w) in zip(credits, values, strict=True)}
    return base64.b64encode(data).decode(), credits, pairs


def shared(ref, new, common):
    if not common:
        raise ValueError("Expected starts shared with Uniform")

    def add(record):
        return [sum(record[j][i] for j in common) for i in (0, 1)]

    first, pair = add(ref), add(new)
    return first + pair, pair[0] * first[1] > pair[1] * first[0]


def ratings(words, stats):
    def key(w):
        good, credit = stats[w]
        return -good, -credit, w

    return sorted(words, key=key)


def build():
    docs = sources()
    plan = docs["rim-survey-plan.json"]
    study = docs["rim-survey.json"]
    old, raw = inventory(docs)
    base = {t: amounts(raw[REF][t]) for t in STEPS}
    uniform = base[STEPS[0]][1].keys() & base[STEPS[1]][1].keys()
    first, last = {}, {}
    fields = []
    edits = {1: [], 2: []}
    qualified = []
    for word in sorted(old):
        if len(word) != 16 or set(word) - set("0123") or set(raw[word]) != set(STEPS):
            raise ValueError("Unexpected drawing")
        if word != REF:
            n = 16 - word.count("0")
            if n not in edits:
                raise ValueError("Too many edits")
            edits[n].append(word)
        coarse = fine.record(old[word])[1]
        left, right = pair = [amounts(raw[word][k]) for k in STEPS]
        first[word] = len(coarse), sum(coarse.values())
        live = left[1].keys() & right[1].keys()
        common = live & uniform
        total = sum(left[1][j] + right[1][j] for j in live)
        last[word] = len(live), total
        recorded = study["tables"][word]
        eligible = len(live) > len(uniform)
        work = []
        for t, (_, credits, energies) in zip(STEPS, pair, strict=True):
            sums, better = shared(base[t][2], energies, common)
            expected = recorded["work"][t]
            if (
                sums != expected["reference"] + expected["candidate"]
                or better != expected["better"]
                or len(credits) != recorded["steps"][t]
            ):
                raise ValueError("Different energy or success totals")
            work.extend(sums)
            eligible &= better and len(credits) > len(base[t][1])
        if eligible:
            qualified.append(word)
        if (
            (len(live), total) != (recorded["robust"], recorded["credit"])
            or len(coarse) != recorded["coarse"]
            or sum(1 << j for j in live) != int(recorded["mask"], 16)
            or len(live - uniform) != recorded["gained"]
            or len(uniform - live) != recorded["lost"]
            or eligible != recorded["qualified"]
            or recorded["shared"] != len(common)
        ):
            raise ValueError("Inconsistent fine record")
        fields.append([word, left[0], right[0], work])
    if (len(edits[1]), len(edits[2])) != (48, 1080) or qualified != [
        study["nominations"]["matched"]
    ]:
        raise ValueError("Different selections")
    order = ratings(edits[2], first)
    finish = ratings(edits[2], last)
    winners = {k: ratings(order[: int(k)], last)[0] for k in study["limits"]}
    if (
        plan["order"] != dict(double=order, single=ratings(edits[1], first))
        or winners != study["limits"]
        or winners["24"] != study["prior"]["search"]
        or finish[0] != study["nominations"]["full"]
        or order.index(finish[0]) != 394
        or len(set(order[:24]) & set(finish[:24])) != study["top24_overlap"]
    ):
        raise ValueError("Different rank order")
    panels = dict(
        wheels=len(fields),
        starts=len(fields) * 128,
        launches=len(fields) * 1280,
        robust=sum(r[0] for r in last.values()),
        coarse=sum(r[0] for r in first.values()),
    )
    labels = {**study["prior"], **study["nominations"]}
    report = dict(
        version=1,
        labels=labels,
        limits=winners,
        overlap=study["top24_overlap"],
        outside=study["strict_outside"],
    )
    body = PREFIX + encode(dict(**report, rows=fields)) + b";\n"
    if len(body) > LIMIT or b"<" in body:
        raise ValueError("Excessive rim data")
    receipt = dict(
        **report,
        panels=panels,
        program=signature(Path(__file__)),
        sources=SOURCES,
        bytes=len(body),
        sha256=hashlib.sha256(body).hexdigest(),
    )
    return body, encode(receipt) + b"\n"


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
