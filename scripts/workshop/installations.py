"""Recover each held-out installation, including the losing starts, from two public tables."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from atompile.fetch import digest
from atompile.snapshot import Snapshot
from nanollm.gears import joint_archive
from nanollm.gears.mount_report import compare_lock
from nanollm.rival import archive, bench, game, package, results
from nanollm.workshop import fixed_gears, permanent, permanent_results

DIGEST = "3bff1d69ab5944846ec898f96f02fbcd9d6b7f488caf629fc7291c4c931e796c"
PAGE = Path("examples/assembly/installations.html")
TEMPLATE = Path(__file__).with_suffix(".html")

NAMES = {
    "trained": "Self-play",
    "original": "Original",
    "rule": "Rule",
    "trained_adjusted": "Adjusted self-play",
    "original_adjusted": "Adjusted original",
    "rule_adjusted": "Adjusted rule",
    "trained_intact": "Intact teeth",
    "trained_adjusted_intact": "Adjusted, intact teeth",
}


def indexed(db, config, fields):
    rows = {}
    for batch in db.batches(config, "test"):
        for item in batch.to_pylist():
            key = tuple(item[f] for f in fields)
            if key in rows:
                raise ValueError(f"Duplicate {config} record")
            rows[key] = item
    return rows


def compact(launch):
    if not launch["admissible"]:
        if not launch["failed"] or launch["credit"] != 0.0:
            raise ValueError("A failure earns zero credit and must give a reason")
        return " + ".join(launch["failed"])
    supply = launch["positive_work_ev"] + max(0.0, -launch["delta_energy_ev"])
    return [round(launch["credit"], 6), round(launch["load_work_ev"], 4), round(supply, 4)]


def read_pair(conditions, measurements, key, index, j, build, labels, stress, mode):
    row = conditions.pop((key, j))
    if (
        row["labels"] != labels
        or row["installation"] != asdict(stress)
        or row["index"] != index
        or row["build"] != asdict(build)
    ):
        raise ValueError("Installation or physical machine changed")
    saved = [measurements.pop((key, j, c)) for c in archive.CASES]
    trials = [joint_archive.measure(r) for r in saved]
    if list(archive.launches(key, j, build, stress, trials, mode)) != saved:
        raise ValueError("Different launch inputs")
    report = game.report(trials)
    # Fixed Gears was written with Python 3.11. Preserve its left-to-right addition
    # even on hosts that use a compensated built-in sum.
    total = 0.0
    for trial in trials:
        total += trial["credit"]
    if (
        row["passed"] != report["passed"]
        or row["score"] != report["grade"]
        or row["mean_credit"] != total / 4
    ):
        raise ValueError("Different four-start scores")
    brief = bench.brief(build, stress)
    machine, restored = bench.request(brief)
    if machine != build or restored.trials() != stress.trials():
        raise ValueError("Installation changed when expressed in physical units")
    return [row["score"], *[compact(v) for v in trials]], trials, brief["installation"]


def panel(stage, plan, conditions, measurements, record, pairs):
    design, machines, installations = plan
    groups = design["groups"]
    labels = [[k for k, v in groups.items() if j in v] for j in range(len(machines))]
    mode = game.settings()[stage]
    cases = []
    raw = []
    indices = {k: v[0] for k, v in groups.items() if k in NAMES}
    if len(set(indices.values())) != len(machines) or set(indices) != set(NAMES):
        raise ValueError("Not all physical machines have a label")
    for i, stress in enumerate(installations):
        key = fixed_gears.key(stage, i)
        builds = []
        trials = []
        controls = None
        for j, build in enumerate(machines):
            point, group, request = read_pair(
                conditions, measurements, key, i, j, build, labels[j], stress, mode
            )
            if controls is not None and controls != request:
                raise ValueError("Unmatched conditions")
            controls = request
            builds.append(point)
            trials.append(group)
        cases.append([controls, builds])
        raw.append(trials)
    scores = {k: results.scores([[r[j]] for r in raw]) for k, j in indices.items()}
    for k, z in scores.items():
        compare_lock(record["averages"][k], results.summarize(z))
    cfg = permanent.settings()["analysis"]
    draws = results.draw(len(cases), cfg)
    summaries = {}
    for a, b in pairs:
        pair = a + "-" + b
        verified = permanent_results.paired_performance(
            scores[a], scores[b], draws, cfg["percentiles"]
        )
        expected = record["paired"][pair]
        compare_lock(expected, verified)
        # Retain the exact original intervals, including the summation convention.
        t = expected["score"]
        common = expected["common"]
        summaries[pair] = dict(
            score=[t["left"], t["right"]],
            delta=t["delta"],
            interval=t["interval"],
            higher=t["higher"],
            lower=t["lower"],
            complete=[record["averages"][k]["complete"] for k in (a, b)],
            count=common["observations"],
            fraction=[common[k]["fraction"] for k in ("left", "right")],
        )
    return dict(index=indices, items=cases, pairs=summaries)


def data(path):
    db = Snapshot(path, sha256=DIGEST)
    record = package.read(permanent_results.REPORT)
    book = permanent.locked(permanent.SEAL, record["selection"])
    if book["deployments"] != record["deployments"]:
        raise ValueError("Different validation winners")
    builds = {k: asdict(game.Build(*book["deployments"][k])) for k in NAMES}
    conditions = indexed(db, "panels", ["id", "candidate"])
    readings = indexed(db, "measurements", ["id", "candidate", "case"])
    pairs = [(a, b) for a, b in permanent_results.PAIRS if a in builds and b in builds]
    panels = {
        s: panel(s, permanent.panel(s, book), conditions, readings, record["panels"][s], pairs)
        for s in permanent.PANELS
    }
    if conditions or readings:
        raise ValueError("Unrecognized records")
    return dict(sha256=DIGEST, roles=NAMES, builds=builds, pairs=pairs, panels=panels)


def render(doc):
    template = TEMPLATE.read_text()
    if template.count("{{MEASUREMENTS}}") != 1:
        raise ValueError("Expected one data block")
    raw = json.dumps(doc, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    return template.replace("{{MEASUREMENTS}}", raw).encode()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=fixed_gears.FOLDER)
    p.add_argument("--out", type=Path, default=PAGE)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    page = render(data(a.folder))
    if a.verify:
        if a.out.read_bytes() != page:
            raise ValueError("Installation explorer differs from the two tables")
    else:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        with a.out.open("xb") as f:
            f.write(page)
    print(digest(a.out), len(page), "bytes")


if __name__ == "__main__":
    main()
