"""Check policy grades on the published build and fresh step refinements."""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import math
from collections import Counter
from pathlib import Path

import joint_records as rec
import turn_resolution as experiment

from atompile.fetch import digest
from nanollm.gears import turn_live

OUT = Path("reports/turn-resolution.json")
TABLE = OUT.with_suffix(".csv.gz")
CASES = experiment.tv.ta.CASES
WHEEL = {10: Path("reports/turn-live-10.json"), 14: Path("reports/turn-live-14.json")}


def mean(seq):
    values = list(seq)
    return math.fsum(values) / len(values) if values else None


def grade(p, i, m, dt, x):
    b = experiment.rt.MovingBrief(**json.loads(p.rows[i]["details"]))
    row = experiment.rt.regrade(x, p.jobs[m, dt][0], b, p.mesh)
    failure = turn_live.failures(row, b)
    passed = row["admissible"]
    if passed == bool(failure):
        raise ValueError("Inconsistent full-turn grade")
    return dict(
        passed=passed,
        failure="+".join(failure),
        credit=row["delivery_fraction"] if passed else 0.0,
        work=row.get("delivery_fraction"),
        reaction_nn=row.get("peak_reaction_nn"),
        clearance=row.get("min_r_over_sigma"),
        relative_error=row.get("energy_error_fraction"),
        phase_teeth=row.get("peak_phase_teeth"),
        steps=row["steps"],
    )


def live(p):
    result = []
    for number, path in WHEEL.items():
        i = number - 1
        data = rec.load(path)
        if (
            data["id"] != p.rows[i]["id"]
            or data["prompt"] != p.rows[i]["prompt"]
            or data["stress_sha256"] != turn_live.TESTS
            or data["index"] != number
            or data["trajectories"] != 16
            or data["short_trials"] != 1
            or [v["dt_ps"] for v in data["measurements"]] != [0.005, 0.0025]
        ):
            raise ValueError("Unexpected wheel run")
        for entry, side in zip(p.config["examples"]["programs"], ("right", "left"), strict=True):
            code = p.entries[entry][i]
            if data[side]["code"] != code:
                raise ValueError("Changed replay placement")
            for j, m in enumerate(p.links[i, entry]):
                published = grade(p, i, m, 5, p.original[m])
                values = []
                for block in data["measurements"]:
                    z = block["placements"][code]["trials"][CASES[j]]
                    value = grade(p, i, m, block["dt_ps"] * 1000, z)
                    if (
                        value["credit"] != z["credit"]
                        or value["passed"] != z["admissible"]
                        or value["failure"] != "+".join(z["failed"])
                    ):
                        raise ValueError("Regrading failed on the independent run")
                    values.append(value)
                result.append((number, entry, m, published, *values))
    return result


def compare(rows, ref):
    """Paired differences over the same ordered physical references and support limits."""
    if len(rows) % 4 or not rows:
        raise ValueError("Missing conditions")
    matched = list(zip(rows, ref, strict=True))
    if any((a["index"], a["motion"]) != (b["index"], b["motion"]) for a, b in matched):
        raise ValueError("Changed pairing or order")
    passing = [(a, b) for a, b in matched if a["passed"] and b["passed"]]

    def differences(key, pairs):
        seq = [abs(a[key] - b[key]) for a, b in pairs if a[key] is not None and b[key] is not None]
        return dict(n=len(seq), mean=mean(seq), largest=max(seq, default=None))

    def all_four(rs):
        return [all(r["passed"] for r in rs[j : j + 4]) for j in range(0, len(rs), 4)]

    common = list(zip(all_four(rows), all_four(ref), strict=True))
    delta = [a["credit"] - b["credit"] for a, b in matched]
    return dict(
        requests=len(rows) // 4,
        launches=len(rows),
        passed=sum(a["passed"] for a in rows),
        complete=sum(a for a, b in common),
        delivery=mean(a["credit"] for a in rows),
        change=mean(delta),
        gained=sum(v and not u for v, u in common),
        lost=sum(u and not v for v, u in common),
        gained_grades=sum(a["passed"] and not b["passed"] for a, b in matched),
        lost_grades=sum(b["passed"] and not a["passed"] for a, b in matched),
        changed_failures=sum(a["failure"] != b["failure"] for a, b in matched),
        worst_energy_error=max(
            (a["relative_error"] for a in rows if a["relative_error"] is not None), default=None
        ),
        shared_work=differences("work", passing),
        credit=differences("credit", matched),
        force=differences("reaction_nn", matched),
        cases={
            c: sum(a["passed"] != b["passed"] for a, b in matched if a["case"] == c) for c in CASES
        },
    )


def group(p, new, rows, name, indices, times):
    by_step = {}
    for label, dt in [("published", None), *((str(t), t) for t in times)]:
        data = []
        for i in indices:
            for j, m in enumerate(p.links[i, name]):
                x = p.original[m] if dt is None else new[m, dt]
                data.append(
                    dict(
                        index=i + 1,
                        program=name,
                        code=p.entries[name][i],
                        step=label,
                        motion=m,
                        case=CASES[j],
                        **grade(p, i, m, dt or 5, x),
                    )
                )
        by_step[label] = data
        rows.extend(data)
    out = {}
    last = by_step["published"]
    for label, data in by_step.items():
        out[label] = compare(data, last)
        last = data
    return out


def panels_for(p):
    """Apply the pinned positional rule even when one operating group ends early."""
    eligible = [
        i
        for i, row in enumerate(p.rows)
        if row["mesh"] == p.config["mesh"] and row["cohort"] == p.config["cohort"]
    ]
    small = [i for i in eligible if p.rows[i]["position"] in p.config["quarter"]["positions"]]
    if (
        len(eligible) != 112
        or Counter(p.rows[i]["position"] for i in small) != {27: 8, 28: 7}
        or any((i, k) not in p.links for i in eligible for k in p.config["programs"])
    ):
        raise ValueError("Wrong repeated requests")
    return eligible, small


def build(p):
    solver, new = experiment.read(p)
    eligible, small = panels_for(p)
    live_runs = live(p)
    drift = Counter()
    for n, _, m, _, coarse, fine in live_runs:
        i = n - 1
        for dt, r in ((5, coarse), (2.5, fine)):
            drift[dt] += int(grade(p, i, m, dt, new[m, dt]) != r)
    rows = []
    panels = {}
    for label, idx, steps, programs in (
        ("full", eligible, [5, 2.5], p.config["programs"]),
        ("subset", small, [5, 2.5, 1.25], p.config["programs"]),
        *(
            (str(n), [n - 1], p.config["examples"]["steps_fs"], p.config["examples"]["programs"])
            for n in WHEEL
        ),
    ):
        panels[label] = {}
        for name in programs:
            temp = []
            panels[label][name] = group(p, new, temp, name, idx, steps)
            for r in temp:
                rows.append(dict(panel=label, **r))
    fp = io.StringIO()
    w = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    metadata = dict(
        protocol=experiment.PIN,
        study=digest(experiment.OUT),
        script=digest(Path(__file__)),
        solver=solver,
        steps=sum(x["steps"] for x in new.values()),
        wheel_differences={str(k): v for k, v in drift.items()},
        wheel={str(k): digest(v) for k, v in WHEEL.items()},
        unique={str(k): v for k, v in Counter(t for _, t in new).items()},
        results=panels,
    )
    return metadata, fp.getvalue().encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=experiment.DATA)
    parser.add_argument("--examples", action="store_true")
    parser.add_argument("--verify", action="store_true")
    a = parser.parse_args()
    p = experiment.Plan.load(a.dataset)
    if a.examples:
        rows = live(p)
        print(len(rows), "paired cases")
        for i, k in sorted({(i, k) for i, k, *_ in rows}):
            selected = [r for r in rows if r[:2] == (i, k)]
            print(
                i,
                k,
                [
                    (sum(r[j]["passed"] for r in selected), mean(r[j]["credit"] for r in selected))
                    for j in (3, 4, 5)
                ],
            )
        return
    report, text = build(p)
    if not a.verify and not TABLE.exists():
        with (
            TABLE.open("xb") as stream,
            gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0) as fp,
        ):
            fp.write(text)
    if gzip.decompress(TABLE.read_bytes()) != text:
        raise ValueError("Different replay table")
    report["csv"] = digest(TABLE)
    rec.ensure(OUT, report, not a.verify)
    print(digest(OUT), report["unique"])


if __name__ == "__main__":
    main()
