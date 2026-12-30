"""Inspect the five edits on actual atomic geometry and both stationary torque grids."""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

import numpy as np

from atompile.fetch import digest
from nanollm.workshop import fixed_rim_scores as scores

if __package__:
    from . import pattern_view as drawing
else:
    import pattern_view as drawing

m, study, c = scores.measure, scores.study, scores.c
SEAL = "442c3c99f540640d6d5f4c052923bafd53b7a5f24808ad100078d400ff89e28b"
TRAINING = Path("reports/fixed-rim-training.json")
OUTPUT = Path("examples/assembly/five-teeth.html")


def roster():
    fixed = study.locked(m.WINNER)["designs"]["fixed"]
    info = study.sweep.verify_file(m.PLAN, SEAL)
    if (
        info["designs"] != m.WINNER
        or info["source"] != m.identity()
        or info["assignments"]["fixed"] != m.program(fixed)
        or m.restorations(m.program(fixed)) != (info["positions"], info["subsets"])
    ):
        raise ValueError("Different five-tooth plan")
    return info, fixed


def summary(table, misses, clipped, loads):
    """Use Python integers to accumulate the total over all conditions."""
    if table.shape != (64, 38) or len(loads) != 38 or table.dtype != np.int64:
        raise ValueError("Expected signed training costs at every installation")
    i, k = divmod(int(table.argmax()), len(loads))
    span, axial, register, _ = study.g.placement("train", i)
    largest = int(table[i, k])
    total = sum(map(int, table.flat))
    return dict(
        worst_ticks=largest,
        worst=largest / c.DENOM,
        mean=total / (table.size * c.DENOM),
        mean_ticks_sum=total,
        missed=misses,
        clipped=clipped,
        witness=dict(site=i, span_mA=span, axial_mA=axial, register=register, torque=loads[k]),
    )


def training(root, verify):
    info, fixed = roster()
    db = study.tables.evidence(root, sha256=study.ARCHIVE)
    lines, excluded = study.inventory(db)
    words = info["subsets"]
    loads = c.torques("train")
    totals = {w: np.empty((64, 38), dtype=np.int64) for w in words}
    missed = dict.fromkeys(words, 0)
    clipped = dict.fromkeys(words, 0)
    for i in study.sites("fixed"):
        sample = study.tables.panel(db, "train", i)
        for word in words:
            ticks = sample.at(word)
            cost = c.square(ticks).sum(0)
            if (
                study.g.read(word) in excluded
                or ticks.shape != (256, 38)
                or not np.array_equal(cost, study.search.costs(lines[i], word))
            ):
                raise ValueError("Different placement or angular cost")
            totals[word][i] = cost
            missing = ticks < -c.MAX
            clipped[word] += int(((np.abs(ticks.astype(np.int64)) > c.CLIP) & ~missing).sum())
            missed[word] += int(missing.sum())
    doc = dict(
        version="fixed-rim-training-1",
        archive=study.ARCHIVE,
        plan=SEAL,
        conditions=64 * len(loads),
        readings=64 * len(loads) * len(words) * c.ANGLES,
        subsets={w: summary(totals[w], missed[w], clipped[w], loads) for w in words},
    )
    endpoints(doc, info, fixed)
    study.sweep.record(TRAINING, doc, verify)
    return doc


def endpoints(doc, info, fixed):
    if (
        doc["version"] != "fixed-rim-training-1"
        or doc["archive"] != study.ARCHIVE
        or doc["plan"] != SEAL
        or doc["conditions"] != 2432
        or doc["readings"] != 19_922_944
        or sorted(doc["subsets"]) != sorted(info["subsets"])
        or min(x["worst_ticks"] for x in doc["subsets"].values()) != fixed["16"]["cost"]
    ):
        raise ValueError("Different training conditions or endpoint")
    for row in fixed.values():
        saved = doc["subsets"][row["word"]]
        if (
            saved["worst_ticks"] != row["cost"]
            or saved["witness"]["site"] != row["site"]
            or saved["witness"]["torque"] != row["torque"]
        ):
            raise ValueError("Training result disagrees with committed search")


def compact(row):
    w = row["witness"]
    return dict(
        high=row["worst"],
        mean=row["mean"],
        missed=row["missed"],
        clipped=row["clipped"],
        span=w["span_mA"] - 81500,
        axial=w["axial_mA"] + 5750,
        register=w["register"],
        load=w["torque"],
    )


def payload(pin, result):
    info, fixed = roster()
    doc = study.sweep.verify_file(TRAINING, pin)
    endpoints(doc, info, fixed)
    parts = drawing.geometry()
    body, groups, bonds, edges, *_ = parts
    names = info["subsets"]
    choices = []
    for word in names:
        geometry = info["geometries"][word]
        shift = drawing.verify_drawing(parts, word, geometry)
        choices.append(
            dict(
                word=word,
                shift=round(shift, 9),
                training=compact(doc["subsets"][word]),
            )
        )
    sources = {m.PLAN.name: SEAL, TRAINING.name: pin, study.PICKS.name: m.WINNER}
    if result is not None:
        if digest(scores.REPORT) != result:
            raise ValueError("Different test result")
        checked = scores.check(m.WINNER, SEAL)
        for item, row in zip(choices, checked["subsets"], strict=True):
            if row["witness"]["word"] != item["word"]:
                raise ValueError("Different test drawing")
            item["test"] = compact(row)
        sources[scores.REPORT.name] = result
    options = []
    for j, band in enumerate(groups):
        options.append({str(k): dict(x=drawing.points(band[k]), edges=edges[j][k]) for k in (0, 3)})
    return dict(
        positions=info["positions"],
        choices=choices,
        scale=drawing.SCALE,
        fixed=drawing.points(body),
        bonds=drawing.encode(bonds, "<u2"),
        options=options,
        mass=drawing.m.MASS,
        sources=sources,
    )


def build(pin, result):
    src = Path(__file__).with_suffix(".html").read_text()
    raw = json.dumps(payload(pin, result), separators=(",", ":"), allow_nan=False)
    if "<" in raw or src.count("{{FIVE}}") != 1 or src.count("{{CREDIT}}") != 1:
        raise ValueError("Unexpected payload")
    return src.replace("{{FIVE}}", raw).replace(
        "{{CREDIT}}", html.escape(drawing.resources.MOORE_NOTICE.read_text())
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    phase = parser.add_mutually_exclusive_group(required=True)
    phase.add_argument("--archive", type=Path)
    phase.add_argument("--training-sha256")
    parser.add_argument("--result-sha256")
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.archive:
        if args.result_sha256 or args.out != OUTPUT:
            parser.error("Use only training data when checking the initial comparison")
        doc = training(args.archive, args.verify)
        print(doc["readings"], digest(TRAINING))
        return
    page = build(args.training_sha256, args.result_sha256).encode()
    if args.verify:
        if args.out.read_bytes() != page:
            raise ValueError("Different fixed-rim page")
    else:
        with args.out.open("xb") as f:
            f.write(page)
    print(len(page), digest(args.out))


if __name__ == "__main__":
    main()
