"""Put four gear pairs on the same shafts and check the short runs without a solver."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import sys
from collections import Counter
from itertools import product
from pathlib import Path

BASE = Path(__file__).resolve().parents[2]
SCORES = BASE / "reports/common-drive-mounts.json"
PLAN = BASE / "configs/common-drive.json"
RULE = "559a5d95c638b7039147ed65c728d21f32e7abed31c3e0964d7ed8c1945b4726"
PIN = "ae0df81acdfdbf331b2f38bbdae7c53dd8479af8dd4500d9a53385a7ca3a1197"
LABELS = {"intact": "Intact H16", "shims": "Shims", "ring-94": "Ring 94", "both-34-042": "Move 42"}
DIRECTIONS = ("cold_forward", "cold_reverse")


def read(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Changed file {path.name}")
    return json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)


def seat(release):
    field = release["field"]
    angle = release["angle"]
    if angle is None:
        if field is not None or not release["error"]:
            raise ValueError("Unexplained missing seat")
        return ["unseated"]
    if (
        release["error"] is not None
        or not math.isfinite(angle)
        or not all(map(math.isfinite, field))
    ):
        raise ValueError("Unexpected seating record")
    faults = []
    if math.hypot(*field[1:4]) * 1.602176634 > 8:
        faults.append("setup_support")
    if field[7] < 0.68:
        faults.append("setup_clearance")
    if abs(angle) > 0.3:
        faults.append("setup_phase")
    return faults


def motion(m):
    """Reapply the limits using the recorded scalar measurements."""
    complete = m["status"] == "completed"
    change = m["delta_energy_ev"]
    out = m["load_work_ev"]
    supply = m["positive_work_ev"] + max(0.0, -change)
    error = abs(m["net_work_ev"] - out - change) / max(
        1e-8, m["positive_work_ev"], out, abs(change)
    )
    ratio = m["ratio_fraction"]
    speed = m["throughput"]
    late = m["late_throughput"]
    passed = dict(
        completed=complete,
        ratio=ratio is not None and abs(ratio - 1) <= 0.05,
        throughput=speed is not None and 0.8 <= speed <= 1.2,
        settled=late is not None and 0.9 <= late <= 1.1,
        support=m["peak_reaction_nn"] <= 8,
        clearance=m["min_r_over_sigma"] >= 0.68,
        phase=m["peak_phase_teeth"] <= 0.30,
        energy=complete
        and supply > 1e-10
        and error <= 0.005
        and 0 <= out / supply <= 1 + 2 * error + 1e-8,
    )
    missed = [k for k, v in passed.items() if not v]
    if (
        complete
        and m["elapsed_ps"] != 672
        or missed != m["failures"]
        or m["admissible"] is not (not missed)
        or not math.isclose(m["energy_error_fraction"], error, abs_tol=1e-10, rel_tol=1e-10)
    ):
        raise ValueError("Inconsistent motion grade or energy")
    return missed, supply


def launch(release, row):
    prep = seat(release)
    if row is None:
        if prep != ["unseated"]:
            raise ValueError("Missing seated launch")
        return dict(status="unseated", work_eV=0.0, steps=0, faults=prep)
    if "unseated" in prep:
        raise ValueError("Moved without a seat")
    if "intervals" in row:
        if row["intervals"] or "setup_clearance" not in prep or row["initial"][12] >= 0.62:
            raise ValueError("Unexplained stop on release")
        return dict(status="collision", work_eV=0.0, steps=0, faults=["collision", *prep])
    if row["later"]:
        raise ValueError("Calibration should last one interval")
    m = row["startup"]["result"]
    missed, supply = motion(m)
    faults = missed + prep
    if not missed and supply > 80:
        faults.append("supply")
    return dict(
        status=m["status"],
        work_eV=m["load_work_ev"] if not faults else 0.0,
        steps=m["steps"],
        faults=faults,
    )


def rank(placements, launches):
    ranking = []
    for i, (span, shift) in enumerate(placements):
        grid = launches[i]
        hits = {k for k, r in grid.items() if not r["faults"]}
        pairs = sum(all((j, d) in hits for d in DIRECTIONS) for j in range(0, 16, 2))
        faults = Counter(x for r in grid.values() for x in r["faults"])
        work = math.fsum(x["work_eV"] for x in grid.values())
        ranking.append(
            dict(
                index=i,
                placement_A=[span, shift],
                passing=len(hits),
                two_way=pairs,
                work_eV=work,
                failed_checks=dict(faults),
            )
        )

    def priority(r):
        s, z = r["placement_A"]
        return (
            -r["passing"],
            -r["two_way"],
            -r["work_eV"],
            (s - 81.5) ** 2 + (z + 5.75) ** 2,
            s,
            z,
        )

    return sorted(ranking, key=priority)


def check(report, records, cfg):
    if (
        report["stage"] != "calibrate"
        or report["protocol"] != RULE
        or set(report["selection"]) != set(LABELS)
        or set(report["rankings"]) != set(LABELS)
    ):
        raise ValueError("Expected the four-drawing mount search")
    placements = list(product(cfg["spans_A"], cfg["axial_A"]))
    expected = set(product(LABELS, range(len(placements)), cfg["calibration"], ("5fs",)))
    launches = {name: {i: {} for i in range(len(placements))} for name in LABELS}
    steps = controller = attempts = 0
    for item in records:
        key = tuple(item["key"])
        if key not in expected or set(item["rows"]) != set(DIRECTIONS):
            raise ValueError("Unexpected or repeated launch")
        expected.remove(key)
        name, i, j, _ = key
        for d in DIRECTIONS:
            trial = launch(item["release"], item["rows"][d])
            launches[name][i][j, d] = trial
            attempts += 1
            steps += trial["steps"]
            controller += min(16800, trial["steps"])
    if (
        expected
        or attempts != 2496
        or attempts != report["attempts"]
        or steps != report["steps"]
        or controller != report["controller_steps"]
    ):
        raise ValueError("Missing launches or changed integration counts")
    for name in LABELS:
        ranked = rank(placements, launches[name])
        if ranked != report["rankings"][name] or ranked[0]["index"] != report["selection"][name]:
            raise ValueError(f"Cannot reproduce the search for {name}")
    return placements, launches


def search(path=SCORES):
    cfg = read(PLAN, RULE)
    report = read(path, PIN)
    records = read(path.with_suffix(".json.gz"), report["archive"])
    placements, launches = check(report, records, cfg)
    return report, placements, launches


def cells(placements, launches):
    """One wide row per matched placement, position and direction."""
    for i, (span, shift) in enumerate(placements):
        for j, d in product(range(0, 16, 2), DIRECTIONS):
            row = dict(span_A=span, axial_A=shift, position=j, direction=d)
            for name in LABELS:
                trial = launches[name][i][j, d]
                row[name + "_passes"] = int(not trial["faults"])
                row[name + "_credit_eV"] = trial["work_eV"]
                row[name + "_faults"] = " ".join(trial["faults"])
            yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    args = parser.add_mutually_exclusive_group()
    args.add_argument(
        "--at",
        nargs=2,
        type=float,
        metavar=("SPAN", "AXIAL"),
        help="show both directions on the same installation, in angstroms",
    )
    args.add_argument("--csv", action="store_true", help="export all 624 matched starts to stdout")
    opt = parser.parse_args()
    report, placements, launches = search()
    if opt.csv:
        rows = list(cells(placements, launches))
        writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        return
    print("One 672 ps interval at 5 fs. Columns give successful starts.")
    labels = "".join(f"{s:>12}" for s in LABELS.values())
    if opt.at:
        if tuple(opt.at) not in placements:
            parser.error("choose a measured span and axial displacement")
        i = placements.index(tuple(opt.at))
        print("Position                   " + labels)
        for j in range(0, 16, 2):
            flags = []
            for name in LABELS:
                grid = launches[name][i]
                slot = "".join(
                    c if not grid[j, d]["faults"] else "."
                    for d, c in zip(DIRECTIONS, "FR", strict=True)
                )
                flags.append(f"{slot:>12}")
            print(f"{j:<27}" + "".join(flags))
        print("F passes forward, R passes reverse, . fails")
        return
    print("Chosen by      Span   Axial" + labels)
    for name in (*LABELS, "reference"):
        i = placements.index((81.5, -5.75)) if name == "reference" else report["selection"][name]
        s, z = placements[i]
        counts = [sum(not v["faults"] for v in launches[n][i].values()) for n in LABELS]
        print(
            f"{LABELS.get(name, 'Original'):<11}{s:8.1f}{z:8.2f}"
            + "".join(f"{x:>12}" for x in counts)
        )
    print("16 starts per entry. Each row holds span and axial displacement fixed (angstroms).")


if __name__ == "__main__":
    main()
